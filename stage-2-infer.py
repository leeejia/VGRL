import os
import re
import gc
import json
import sys
import importlib.util
from typing import Any, Dict, List, Optional, Tuple

import torch

_TRANSFORMERS_IMPORT_ERROR = None
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception as exc:
    AutoModelForCausalLM = Any
    AutoTokenizer = Any
    _TRANSFORMERS_IMPORT_ERROR = exc

_PEFT_IMPORT_ERROR = None
try:
    from peft import PeftModel
except Exception as exc:
    PeftModel = Any
    _PEFT_IMPORT_ERROR = exc

from tqdm import tqdm

# Reuse the training-side STL converter + geometry/mask helpers to keep semantics aligned.
# NOTE: the training script filename starts with a digit, so it cannot be imported normally.


def _load_module_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from: {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_HERE = os.path.dirname(os.path.abspath(__file__))
_TRAIN_CANDIDATES = [
    os.path.join(_HERE, "stage-1.py"),
]
_TRAIN_FILE = None
for _cand in _TRAIN_CANDIDATES:
    if os.path.exists(_cand):
        _TRAIN_FILE = _cand
        break
if _TRAIN_FILE is None:
    raise FileNotFoundError(f"Missing training script for symbols: {_TRAIN_CANDIDATES}")

train_v13 = _load_module_from_path("train_v13", _TRAIN_FILE)

# v14: Stage1 is expected to output XY targets in <result>; time is assigned later.
PROMPT_TEMPLATE = """I will provide the position and size of each box in the environment, a natural language instruction to enter or avoid boxes.

The position and size of each box are described by the coordinates: (x_start, x_end, y_start, y_end).

The size of the environmental site is (0,10,0,10).
Scene objects:
['name': 'RestRoom', 'color': 'yellow', 'position and size': (0, 3, 7.5, 10.0)]
['name': 'MasterBedroom', 'color': 'green', 'position and size': (7, 10, 5.5, 10.0)]
['name': 'RestRoom2', 'color': 'pink', 'position and size': (7, 10, 2, 4)]
['name': 'ExerciseRoom', 'color': 'deepblue', 'position and size': (4, 6, 8, 10)]
['name': 'LivingRoom', 'color': 'blue', 'position and size': (2, 5, 3, 6)]
['name': 'Kitchen', 'color': 'cyan', 'position and size': (0, 1, 0, 2)]
['name': 'DiningRoom', 'color': 'purple', 'position and size': (2, 4, 0, 1)]
['name': 'Bedroom', 'color': 'red', 'position and size': (5, 10, 0, 2)]

The output target sequence is represented in format:
[[x1,y1],[x2,y2],...]
Here, [x, y] indicates the target position the robot should visit in order.

Output format:
<result>[[x1,y1],[x2,y2],...]</result>
<reasoning>Your step-by-step reasoning</reasoning>

Input:
The initial position of the robot is [1,3].
instruction: {instruction}
"""
DifferentiableSTLConverter = train_v13.DifferentiableSTLConverter
TransformerRefineHyperDecoder = getattr(train_v13, "TransformerRefineHyperDecoder", None)
build_stage2_geometry_features = getattr(train_v13, "build_stage2_geometry_features", None)
build_violation_step_mask_dense = getattr(train_v13, "build_violation_step_mask_dense", None)

from stl_unrolled_refine_1120_v13 import (
    UnrolledRefineConfig,
    penetration_depth_always_avoid,
    robustness_with_soft_avoid,
    unrolled_refine_trajectory,
)

# Keep consistent env behavior with training.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"


def _require_stage1_model_imports() -> None:
    missing = []
    if _TRANSFORMERS_IMPORT_ERROR is not None:
        missing.append(f"transformers: {_TRANSFORMERS_IMPORT_ERROR}")
    if _PEFT_IMPORT_ERROR is not None:
        missing.append(f"peft: {_PEFT_IMPORT_ERROR}")
    if missing:
        raise ModuleNotFoundError(
            "Stage1 model loading dependencies are unavailable; baseline STL utilities can still be imported, "
            "but LLM loading requires optional packages to import cleanly. Details: " + " | ".join(missing)
        )


def _apply_chat_template_safe(
    tokenizer: AutoTokenizer,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool,
    disable_thinking: bool,
) -> str:
    kwargs = {
        "conversation": messages,
        "tokenize": False,
        "add_generation_prompt": bool(add_generation_prompt),
    }
    if bool(disable_thinking):
        kwargs["enable_thinking"] = False

    try:
        return tokenizer.apply_chat_template(**kwargs)
    except TypeError:
        # Older tokenizers may not support enable_thinking.
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(**kwargs)


# =============================================================================
# 1) Parsing + robustness utilities
# =============================================================================


def extract_result_block(text: str) -> Optional[str]:
    if not isinstance(text, str) or len(text) == 0:
        return None
    m = re.search(r"<result>(.*?)</result>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def _looks_degenerate_generation(text: str) -> bool:
    """Heuristic for collapsed decoding like repeated punctuation."""
    if not isinstance(text, str):
        return True
    s = text.strip()
    if len(s) == 0:
        return True
    if len(s) < 24:
        return False

    # Typical failure observed in this project: very long '!!!!...'.
    excl_ratio = s.count("!") / float(max(1, len(s)))
    if excl_ratio >= 0.6:
        return True

    # Extremely low diversity also indicates collapsed decoding.
    uniq = len(set(s))
    if uniq <= 3 and len(s) >= 48:
        return True

    return False


def parse_trajectory_from_text(result_block: str) -> List[List[float]]:
    if not isinstance(result_block, str) or len(result_block) == 0:
        return []

    pattern = re.compile(
        r"\[\s*([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*,\s*"
        r"([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*,\s*"
        r"([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*\]"
    )

    out: List[List[float]] = []
    for m in pattern.finditer(result_block):
        try:
            out.append([float(m.group(1)), float(m.group(2)), float(m.group(3))])
        except Exception:
            continue
    return out


def parse_targets_from_text(result_block: str) -> List[List[float]]:
    """Parse [[x,y], ...] from result text; fallback to dropping t from [[x,y,t], ...]."""
    if not isinstance(result_block, str) or len(result_block) == 0:
        return []

    pair_pattern = re.compile(
        r"\[\s*([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*,\s*"
        r"([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*\]"
    )
    out: List[List[float]] = []
    for m in pair_pattern.finditer(result_block):
        try:
            out.append([float(m.group(1)), float(m.group(2))])
        except Exception:
            continue

    if len(out) >= 2:
        return out

    traj = parse_trajectory_from_text(result_block)
    return [[float(p[0]), float(p[1])] for p in traj if isinstance(p, list) and len(p) >= 2]


def _clean_stl_json(stl_json) -> Dict:
    if isinstance(stl_json, dict):
        return stl_json
    if isinstance(stl_json, str):
        s = re.sub(r"^```json\s*", "", stl_json)
        s = re.sub(r"\s*```$", "", s)
        try:
            return json.loads(s)
        except Exception:
            return {}
    return {}


def _get_total_time_bound(stl_json: Dict) -> Optional[float]:
    tb = stl_json.get("time_bounds") if isinstance(stl_json, dict) else None
    if isinstance(tb, dict):
        v = tb.get("total")
        try:
            if v is None:
                return None
            return float(v)
        except Exception:
            return None
    return None


def assign_time_to_targets_fixed_speed(
    targets_xy: List[List[float]],
    stl_json: Dict,
    fixed_speed: float,
    initial_pos: Optional[List[float]] = None,
) -> List[List[float]]:
    pts: List[List[float]] = []
    for p in (targets_xy or []):
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                pts.append([float(p[0]), float(p[1])])
            except Exception:
                continue

    if len(pts) == 0:
        return []

    if initial_pos is not None and len(initial_pos) >= 2:
        try:
            sx, sy = float(initial_pos[0]), float(initial_pos[1])
            if abs(pts[0][0] - sx) > 1e-6 or abs(pts[0][1] - sy) > 1e-6:
                pts = [[sx, sy]] + pts
        except Exception:
            pass

    speed = max(1e-6, float(fixed_speed))
    timed: List[List[float]] = [[pts[0][0], pts[0][1], 0.0]]
    t_cum = 0.0
    for i in range(1, len(pts)):
        dx = float(pts[i][0] - pts[i - 1][0])
        dy = float(pts[i][1] - pts[i - 1][1])
        dist = float((dx * dx + dy * dy) ** 0.5)
        t_cum += dist / speed
        timed.append([pts[i][0], pts[i][1], t_cum])

    total_bound = _get_total_time_bound(stl_json)
    if total_bound is not None and total_bound > 0.0 and len(timed) > 1:
        end_t = float(timed[-1][2])
        if end_t > 1e-8:
            scale = float(total_bound) / end_t
            for p in timed:
                p[2] = float(p[2]) * scale
        else:
            for i, p in enumerate(timed):
                p[2] = float(total_bound) * (float(i) / float(max(1, len(timed) - 1)))

    return timed


def canonicalize_traj_time(
    traj: Optional[List[List[float]]],
    stl_json: Dict,
    keep_total_bound: bool = True,
) -> List[List[float]]:
    """Make traj time non-negative, monotonic, and optionally align to STL total bound."""
    pts: List[List[float]] = []
    for p in (traj or []):
        if isinstance(p, (list, tuple)) and len(p) >= 3:
            try:
                pts.append([float(p[0]), float(p[1]), float(p[2])])
            except Exception:
                continue

    if len(pts) == 0:
        return []

    # Keep keypoint order but sanitize t to be non-negative and monotonic.
    t_prev = 0.0
    for i in range(len(pts)):
        t_cur = max(0.0, float(pts[i][2]))
        if i > 0:
            t_cur = max(t_cur, t_prev)
        pts[i][2] = t_cur
        t_prev = t_cur

    if bool(keep_total_bound):
        total_bound = _get_total_time_bound(stl_json)
        if total_bound is not None and float(total_bound) > 0.0 and len(pts) > 1:
            end_t = float(pts[-1][2])
            if end_t > 1e-8:
                scale = float(total_bound) / end_t
                for p in pts:
                    p[2] = float(p[2]) * scale
            else:
                for i, p in enumerate(pts):
                    p[2] = float(total_bound) * (float(i) / float(max(1, len(pts) - 1)))

    return pts


def compute_robustness_from_traj(
    traj: List[List[float]],
    stl_json: Dict,
    stl_converter: DifferentiableSTLConverter,
    device: torch.device,
    num_time_samples: int = 40,
    avoid_samples_per_segment: int = 8,
    avoid_softmin_tau: float = 0.05,
    merge_tau: float = 0.05,
) -> Optional[float]:
    if not isinstance(traj, list) or len(traj) < 2:
        return None
    stl_json = _clean_stl_json(stl_json)
    if not isinstance(stl_json, dict) or len(stl_json) == 0:
        return None

    try:
        kp = torch.tensor(traj, dtype=torch.float32, device=device).unsqueeze(0)  # [1,T,3]
    except Exception:
        return None

    # Keep (x,y,t) alignment; only enforce non-negative and monotonic t.
    t = torch.relu(kp[:, :, 2])
    t = torch.cummax(t, dim=1).values
    kp_proc = torch.cat([kp[:, :, :2], t.unsqueeze(-1)], dim=-1)

    try:
        r = robustness_with_soft_avoid(
            kp=kp_proc,
            stl_json=stl_json,
            stl_converter=stl_converter,
            rooms=stl_converter.rooms,
            num_time_samples=int(num_time_samples),
            avoid_samples_per_segment=int(avoid_samples_per_segment),
            avoid_softmin_tau=float(avoid_softmin_tau),
            merge_tau=float(merge_tau),
        )
        if r is None:
            return None
        if torch.isnan(r) or torch.isinf(r):
            return None
        return float(r.detach().float().cpu().item())
    except Exception:
        return None


def resample_pwl_to_fixed_len(pwl: List[List[float]], target_len: int) -> List[List[float]]:
    if target_len <= 0:
        return []
    if not pwl:
        return [[1.0, 3.0, float(i) / max(1, target_len - 1)] for i in range(target_len)]

    import numpy as np

    arr = np.asarray(pwl, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return [[1.0, 3.0, float(i) / max(1, target_len - 1)] for i in range(target_len)]

    order = np.argsort(arr[:, 2])
    arr = arr[order]

    t = arr[:, 2]
    x = arr[:, 0]
    y = arr[:, 1]

    finite = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    arr = arr[finite]
    if arr.shape[0] == 0:
        return [[1.0, 3.0, float(i) / max(1, target_len - 1)] for i in range(target_len)]

    t = arr[:, 2]
    x = arr[:, 0]
    y = arr[:, 1]

    t_unique, unique_idx = np.unique(t, return_index=True)
    x_unique = x[unique_idx]
    y_unique = y[unique_idx]

    if t_unique.shape[0] == 1:
        t_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        x_new = np.full((target_len,), float(x_unique[0]), dtype=np.float32)
        y_new = np.full((target_len,), float(y_unique[0]), dtype=np.float32)
    else:
        t_new = np.linspace(float(t_unique[0]), float(t_unique[-1]), target_len, dtype=np.float32)
        x_new = np.interp(t_new, t_unique, x_unique).astype(np.float32)
        y_new = np.interp(t_new, t_unique, y_unique).astype(np.float32)

    return np.stack([x_new, y_new, t_new], axis=-1).astype(np.float32).tolist()


def build_result_keep_mask(tokenizer: AutoTokenizer, input_ids: torch.Tensor) -> torch.Tensor:
    """Return mask for <result>...</result> region. Fallback: last 20%."""

    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    B, L = input_ids.shape
    keep = torch.zeros((B, L), dtype=torch.bool, device=input_ids.device)

    start_tok = tokenizer.encode("<result>", add_special_tokens=False)
    end_tok = tokenizer.encode("</result>", add_special_tokens=False)

    for b in range(B):
        ids = input_ids[b].tolist()
        start_pos = None
        end_pos = None

        for i in range(0, len(ids) - len(start_tok) + 1):
            if ids[i : i + len(start_tok)] == start_tok:
                start_pos = i + len(start_tok)
                break

        if start_pos is not None:
            for j in range(start_pos, len(ids) - len(end_tok) + 1):
                if ids[j : j + len(end_tok)] == end_tok:
                    end_pos = j
                    break

        if start_pos is not None and end_pos is not None and start_pos < end_pos:
            keep[b, start_pos:end_pos] = True
        else:
            tail = max(1, int(L * 0.2))
            keep[b, L - tail : L] = True

    return keep


# =============================================================================
# 2) Model loading (Stage1 LLM + Stage2 HyperDecoder)
# =============================================================================


def _load_stage1_llm_for_infer(
    base_model_path: str,
    stage1_ckpt_dir: str,
    torch_dtype: torch.dtype,
    device_map: str = "balanced",
):
    _require_stage1_model_imports()
    adapter_cfg = os.path.join(stage1_ckpt_dir, "adapter_config.json")
    if os.path.exists(adapter_cfg):
        base = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            device_map=device_map,
        )
        llm = PeftModel.from_pretrained(base, stage1_ckpt_dir)
        try:
            llm = llm.merge_and_unload()
        except Exception:
            pass
    else:
        llm = AutoModelForCausalLM.from_pretrained(
            stage1_ckpt_dir,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            device_map=device_map,
        )

    llm.eval()
    return llm


def _check_model_weight_finite(model: torch.nn.Module, max_report: int = 5) -> List[Tuple[str, int, Tuple[int, ...]]]:
    """Return non-finite parameter stats: (name, bad_count, shape)."""
    bad: List[Tuple[str, int, Tuple[int, ...]]] = []
    try:
        for n, p in model.named_parameters():
            t = p.detach()
            finite = torch.isfinite(t)
            if bool(finite.all()):
                continue
            c = int((~finite).sum().item())
            bad.append((str(n), c, tuple(int(x) for x in t.shape)))
            if len(bad) >= int(max_report):
                break
    except Exception:
        return [("<weight_scan_failed>", -1, tuple())]
    return bad


def load_models_and_tokenizer(
    base_model_path: str,
    stage1_dir: str,
    stage2_ckpt_path: str,
    max_traj_len: int = 30,
    stage2_mode: str = "hyper",
    device_map: str = "balanced",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = _load_stage1_llm_for_infer(
        base_model_path=base_model_path,
        stage1_ckpt_dir=stage1_dir,
        torch_dtype=torch_dtype,
        device_map=str(device_map or "balanced"),
    )

    bad_weights = _check_model_weight_finite(llm, max_report=8)
    if len(bad_weights) > 0:
        msg = "; ".join([f"{n}: bad={c}, shape={s}" for (n, c, s) in bad_weights])
        raise ValueError(
            "Detected non-finite parameters (NaN/Inf) in Stage1 LLM weights. "
            f"This model is numerically corrupted and can generate garbage symbols. Details: {msg}"
        )

    stage2_mode = (stage2_mode or "hyper").strip().lower()

    # Backward-compatible naming: "transformer" in v13 refers to the hyper-parameter decoder.
    if stage2_mode in {"hyper", "transformer"}:
        if TransformerRefineHyperDecoder is None:
            raise ValueError(
                f"stage2_mode={stage2_mode} requires TransformerRefineHyperDecoder in {_TRAIN_FILE}, "
                "but current training script does not provide it. Use --stage2_mode unrolled_refine or switch to a v13/v14 training file."
            )
        if (not stage2_ckpt_path) or (not os.path.exists(stage2_ckpt_path)):
            raise FileNotFoundError(
                f"stage2_mode=hyper requires existing --ckpt_path, got: {stage2_ckpt_path}"
            )

        hidden_size = llm.config.hidden_size
        hyper_decoder = TransformerRefineHyperDecoder(
            hidden_size=hidden_size,
            max_traj_len=int(max_traj_len),
            geom_feat_dim=8 * 3,
        )

        ckpt = torch.load(stage2_ckpt_path, map_location="cpu")
        state = ckpt.get("trajectory_decoder", ckpt)
        hyper_decoder.load_state_dict(state, strict=False)

        # Follow the LLM main device; keep decoder in float32 for stability.
        try:
            decoder_device = next(llm.parameters()).device
        except Exception:
            decoder_device = device
        hyper_decoder.to(device=decoder_device, dtype=torch.float32)
        hyper_decoder.eval()
        for p in hyper_decoder.parameters():
            p.requires_grad_(False)

        return llm, hyper_decoder, tokenizer, decoder_device

    try:
        decoder_device = next(llm.parameters()).device
    except Exception:
        decoder_device = device
    return llm, None, tokenizer, decoder_device


# =============================================================================
# 3) Cascade inference
# =============================================================================


def _format_result_traj(traj: List[List[float]]) -> str:
    chunks = []
    for p in traj:
        if not isinstance(p, list) or len(p) < 3:
            continue
        x, y, t = float(p[0]), float(p[1]), float(p[2])
        chunks.append(f"[{x:.4g},{y:.4g},{t:.4g}]")
    return "[" + ",".join(chunks) + "]"


def run_single_cascade(
    llm: torch.nn.Module,
    hyper_decoder: Optional[torch.nn.Module],
    tokenizer: AutoTokenizer,
    stl_converter: DifferentiableSTLConverter,
    device: torch.device,
    instruction: str,
    stl_json: Dict,
    target_speed: float = 1.0,
    max_traj_len: int = 30,
    max_length: int = 1500,
    gen_max_new_tokens: int = 512,
    auto_max_new_tokens_cap: int = 2048,
    gen_temperature: float = 0.0,
    gen_top_p: float = 0.95,
    refine_iters: int = 1,
    violation_num_steps: int = 40,
    violation_top_k: int = 6,
    violation_window: int = 1,
    provided_init_traj: Optional[List[List[float]]] = None,
    stage1_mode: str = "generate",
    stage1_output_text: Optional[str] = None,
    stage1_traj: Optional[List[List[float]]] = None,
    force_stage2: bool = False,
    stage2_mode: str = "hyper",
    refine_steps: int = 16,
    refine_lr: float = 0.7,
    refine_num_time_samples: int = 40,
    refine_grad_clip: float = 5.0,
    refine_grad_normalize: bool = True,
    refine_stay_close_weight: float = 0.05,
    refine_use_violation_mask: bool = True,
    refine_optimize_t: bool = True,
    refine_keep_total_bound: bool = True,
    avoid_samples_per_segment: int = 8,
    avoid_softmin_tau: float = 0.05,
    avoid_merge_tau: float = 0.05,
    use_chat_template: bool = True,
    disable_thinking: bool = False,
):
    prompt = PROMPT_TEMPLATE.format(instruction=instruction)
    stl_json_parsed = _clean_stl_json(stl_json)

    stage1_mode = (stage1_mode or "generate").strip().lower()
    gen_text = ""
    traj_from_llm: List[List[float]] = []
    targets_from_llm: List[List[float]] = []

    messages = [{"role": "user", "content": prompt}]
    if bool(use_chat_template):
        prompt_text = _apply_chat_template_safe(
            tokenizer=tokenizer,
            messages=messages,
            add_generation_prompt=True,
            disable_thinking=bool(disable_thinking),
        )
    else:
        prompt_text = prompt

    if stage1_mode == "generate":
        enc = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        do_sample = bool(gen_temperature is not None and float(gen_temperature) > 1e-6)
        eos_id = tokenizer.eos_token_id
        if eos_id is None and hasattr(llm, "config"):
            eos_id = getattr(llm.config, "eos_token_id", None)

        req_new_tokens = int(gen_max_new_tokens)
        if req_new_tokens <= 0:
            max_ctx = None
            if hasattr(llm, "config"):
                max_ctx = getattr(llm.config, "max_position_embeddings", None)
            if isinstance(max_ctx, int) and max_ctx > int(input_ids.shape[1]):
                req_new_tokens = int(max_ctx - int(input_ids.shape[1]))
            else:
                req_new_tokens = 2048

            # Safety: do NOT try to fill huge context windows (e.g. 16k/32k),
            # otherwise KV cache easily OOMs. Cap the auto value.
            cap = int(auto_max_new_tokens_cap) if auto_max_new_tokens_cap is not None else 2048
            if cap > 0:
                req_new_tokens = int(min(req_new_tokens, cap))

        gen_kwargs = {
            "max_new_tokens": int(req_new_tokens),
            "do_sample": do_sample,
            "temperature": float(gen_temperature) if do_sample else None,
            "top_p": float(gen_top_p) if do_sample else None,
            "remove_invalid_values": True,
            "renormalize_logits": True,
            "eos_token_id": eos_id,
            "pad_token_id": tokenizer.pad_token_id,
        }
        gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

        with torch.no_grad():
            gen_ids = llm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )

        new_tokens = gen_ids[0, input_ids.shape[1] :]
        gen_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        result_block = extract_result_block(gen_text)
        targets_from_llm = parse_targets_from_text(result_block or "")

        # Retry once with anti-repetition decoding if the first pass collapses or
        # fails to emit a parsable <result> block.
        # IMPORTANT: avoid sampling on CUDA here, because multinomial on invalid
        # probabilities can trigger a device-side assert that poisons the process.
        if _looks_degenerate_generation(gen_text) or len(targets_from_llm) < 2:
            retry_do_sample = bool(device.type == "cpu")

            # NOTE: if user passes --gen_max_new_tokens<=0 (auto mode), the first
            # pass uses req_new_tokens (auto + cap). The retry must NOT fall back
            # to a tiny constant due to the raw negative value.
            retry_max_new = int(req_new_tokens)
            retry_max_new = max(2048, retry_max_new)  #1024
            retry_max_new = min(retry_max_new, 2048)

            retry_kwargs = {
                "max_new_tokens": int(retry_max_new),
                "do_sample": retry_do_sample,
                "temperature": 0.7 if retry_do_sample else None,
                "top_p": 0.9 if retry_do_sample else None,
                "repetition_penalty": 1.12,
                "no_repeat_ngram_size": 3,
                "remove_invalid_values": True,
                "renormalize_logits": True,
                "eos_token_id": eos_id,
                "pad_token_id": tokenizer.pad_token_id,
            }
            retry_kwargs = {k: v for k, v in retry_kwargs.items() if v is not None}
            try:
                with torch.no_grad():
                    retry_ids = llm.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        **retry_kwargs,
                    )
                retry_tokens = retry_ids[0, input_ids.shape[1] :]
                retry_text = tokenizer.decode(retry_tokens, skip_special_tokens=True).strip()
                retry_block = extract_result_block(retry_text)
                retry_targets = parse_targets_from_text(retry_block or "")

                # Only accept retry when it is meaningfully better.
                # - Prefer any output that successfully emits >=2 targets.
                # - Otherwise, do not replace a longer (but unparsed) output with a shorter one.
                retry_ok = (not _looks_degenerate_generation(retry_text))
                if retry_ok:
                    if (len(targets_from_llm) < 2 and len(retry_targets) >= 2) or (len(retry_targets) > len(targets_from_llm)):
                        gen_text = retry_text
                        targets_from_llm = retry_targets
                        result_block = retry_block
            except Exception:
                pass

        traj_from_llm = assign_time_to_targets_fixed_speed(
            targets_xy=targets_from_llm,
            stl_json=stl_json_parsed,
            fixed_speed=float(target_speed),
            initial_pos=[1.0, 3.0],
        )
        if len(traj_from_llm) == 0:
            traj_from_llm = parse_trajectory_from_text(result_block or "")

    elif stage1_mode == "from_input":
        gen_text = (stage1_output_text or "").strip()
        if stage1_traj is not None and isinstance(stage1_traj, list):
            if len(stage1_traj) > 0 and isinstance(stage1_traj[0], list) and len(stage1_traj[0]) >= 3:
                traj_from_llm = stage1_traj
                targets_from_llm = [[float(p[0]), float(p[1])] for p in stage1_traj if isinstance(p, list) and len(p) >= 2]
            else:
                targets_from_llm = [
                    [float(p[0]), float(p[1])]
                    for p in stage1_traj
                    if isinstance(p, list) and len(p) >= 2
                ]
                traj_from_llm = assign_time_to_targets_fixed_speed(
                    targets_xy=targets_from_llm,
                    stl_json=stl_json_parsed,
                    fixed_speed=float(target_speed),
                    initial_pos=[1.0, 3.0],
                )
        else:
            result_block = extract_result_block(gen_text)
            targets_from_llm = parse_targets_from_text(result_block or "")
            traj_from_llm = assign_time_to_targets_fixed_speed(
                targets_xy=targets_from_llm,
                stl_json=stl_json_parsed,
                fixed_speed=float(target_speed),
                initial_pos=[1.0, 3.0],
            )
            if len(traj_from_llm) == 0:
                traj_from_llm = parse_trajectory_from_text(result_block or "")

    elif stage1_mode == "skip":
        gen_text = ""
        traj_from_llm = []

    else:
        stage1_mode = "generate"
        return run_single_cascade(
            llm=llm,
            hyper_decoder=hyper_decoder,
            tokenizer=tokenizer,
            stl_converter=stl_converter,
            device=device,
            instruction=instruction,
            stl_json=stl_json,
            target_speed=target_speed,
            max_traj_len=max_traj_len,
            max_length=max_length,
            gen_max_new_tokens=gen_max_new_tokens,
            gen_temperature=gen_temperature,
            gen_top_p=gen_top_p,
            refine_iters=refine_iters,
            violation_num_steps=violation_num_steps,
            violation_top_k=violation_top_k,
            violation_window=violation_window,
            provided_init_traj=provided_init_traj,
            stage1_mode="generate",
            stage2_mode=stage2_mode,
            refine_steps=refine_steps,
            refine_lr=refine_lr,
            refine_num_time_samples=refine_num_time_samples,
            refine_grad_clip=refine_grad_clip,
            refine_grad_normalize=refine_grad_normalize,
            refine_stay_close_weight=refine_stay_close_weight,
            refine_use_violation_mask=refine_use_violation_mask,
            refine_optimize_t=refine_optimize_t,
            refine_keep_total_bound=refine_keep_total_bound,
            avoid_samples_per_segment=avoid_samples_per_segment,
            avoid_softmin_tau=avoid_softmin_tau,
            avoid_merge_tau=avoid_merge_tau,
        )

    # Decide the base trajectory for correction.
    provided_init_traj_used = None
    if provided_init_traj is not None and isinstance(provided_init_traj, list) and len(provided_init_traj) >= 2:
        try:
            if isinstance(provided_init_traj[0], list) and len(provided_init_traj[0]) >= 3:
                provided_init_traj_used = resample_pwl_to_fixed_len(provided_init_traj, int(max_traj_len))
            else:
                targets = [
                    [float(p[0]), float(p[1])]
                    for p in provided_init_traj
                    if isinstance(p, list) and len(p) >= 2
                ]
                timed = assign_time_to_targets_fixed_speed(
                    targets_xy=targets,
                    stl_json=stl_json_parsed,
                    fixed_speed=float(target_speed),
                    initial_pos=[1.0, 3.0],
                )
                provided_init_traj_used = resample_pwl_to_fixed_len(timed, int(max_traj_len)) if len(timed) >= 2 else None
        except Exception:
            provided_init_traj_used = None

    base_for_eval = provided_init_traj_used if provided_init_traj_used is not None else traj_from_llm
    if isinstance(base_for_eval, list) and len(base_for_eval) >= 2:
        base_for_eval = resample_pwl_to_fixed_len(base_for_eval, int(max_traj_len))
        base_for_eval = canonicalize_traj_time(
            base_for_eval,
            stl_json_parsed,
            keep_total_bound=bool(refine_keep_total_bound),
        )

    robustness_base = compute_robustness_from_traj(
        base_for_eval,
        stl_json_parsed,
        stl_converter,
        device,
        num_time_samples=int(refine_num_time_samples),
        avoid_samples_per_segment=int(avoid_samples_per_segment),
        avoid_softmin_tau=float(avoid_softmin_tau),
        merge_tau=float(avoid_merge_tau),
    )

    need_correction = bool(force_stage2) or (robustness_base is None) or (float(robustness_base) < 0.0)

    corrected_traj = None
    robustness_corrected = None
    correction_method = None

    # penetration depth for always_avoid (diagnostic)
    penetration_depth = None
    try:
        if isinstance(base_for_eval, list) and len(base_for_eval) >= 2:
            penetration_depth = penetration_depth_always_avoid(
                traj=base_for_eval,
                stl_json=stl_json_parsed,
                rooms=stl_converter.rooms,
                num_steps=80,
            )
    except Exception:
        penetration_depth = None

    stage2_mode = (stage2_mode or "hyper").strip().lower()

    predicted_hypers: List[Dict[str, float]] = []
    robustness_each_iter: List[Optional[float]] = []

    if need_correction and stage2_mode == "unrolled_refine":
        if not isinstance(base_for_eval, list) or len(base_for_eval) < 2:
            corrected_traj = None
            robustness_corrected = None
            correction_method = "unrolled_refine_failed_parse"
        else:
            kp_init = torch.tensor(base_for_eval, dtype=torch.float32, device=device).unsqueeze(0)

            step_mask = None
            if bool(refine_use_violation_mask):
                if callable(build_violation_step_mask_dense):
                    try:
                        # Use training-aligned dense violation localization.
                        traj_t = torch.tensor(base_for_eval, dtype=torch.float32, device=device)
                        m = build_violation_step_mask_dense(
                            traj=traj_t,
                            stl_json=stl_json_parsed,
                            stl_converter=stl_converter,
                            num_steps=int(violation_num_steps),
                            top_k=int(violation_top_k),
                            window=int(violation_window),
                        )
                        if m is not None:
                            step_mask = m.unsqueeze(0)
                    except Exception:
                        step_mask = None

            refine_cfg = UnrolledRefineConfig(
                steps=int(refine_steps),
                lr=float(refine_lr),
                num_time_samples=int(refine_num_time_samples),
                optimize_xy=True,
                optimize_t=bool(refine_optimize_t),
                grad_clip=float(refine_grad_clip),
                grad_normalize=bool(refine_grad_normalize),
                stay_close_weight=float(refine_stay_close_weight),
                avoid_samples_per_segment=int(avoid_samples_per_segment),
                avoid_softmin_tau=float(avoid_softmin_tau),
                robust_merge_tau=float(avoid_merge_tau),
                differentiable=False,
            )

            kp_final, curve = unrolled_refine_trajectory(
                kp_init=kp_init,
                stl_json=stl_json_parsed,
                stl_converter=stl_converter,
                cfg=refine_cfg,
                step_update_mask=step_mask,
                rooms=stl_converter.rooms,
            )

            corrected_traj = kp_final.squeeze(0).detach().cpu().tolist()
            corrected_traj = canonicalize_traj_time(
                corrected_traj,
                stl_json_parsed,
                keep_total_bound=bool(refine_keep_total_bound),
            )
            robustness_each_iter = curve
            robustness_corrected = compute_robustness_from_traj(
                corrected_traj,
                stl_json_parsed,
                stl_converter,
                device,
                num_time_samples=int(refine_num_time_samples),
                avoid_samples_per_segment=int(avoid_samples_per_segment),
                avoid_softmin_tau=float(avoid_softmin_tau),
                merge_tau=float(avoid_merge_tau),
            )
            correction_method = "unrolled_refine"

    # Backward-compatible naming: "transformer" in v13 refers to the hyper-parameter decoder.
    if need_correction and stage2_mode in {"hyper", "transformer"}:
        if hyper_decoder is None:
            raise ValueError("stage2_mode=hyper requires --ckpt_path and a loaded hyper_decoder")

        # Build Stage2 input text so hidden_states and init_traj are aligned.
        if not isinstance(base_for_eval, list) or len(base_for_eval) < 2:
            corrected_traj = None
            robustness_corrected = None
            correction_method = "hyper_failed_parse"
        else:
            assistant_text_for_stage2 = f"<result>{_format_result_traj(base_for_eval)}</result>"

            messages_full = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": assistant_text_for_stage2},
            ]
            if bool(use_chat_template):
                text_full = _apply_chat_template_safe(
                    tokenizer=tokenizer,
                    messages=messages_full,
                    add_generation_prompt=False,
                    disable_thinking=bool(disable_thinking),
                )
            else:
                text_full = prompt + "\n\n" + assistant_text_for_stage2
            enc_full = tokenizer(
                text_full,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding="max_length",
            )

            input_ids_full = enc_full["input_ids"].to(device)
            attention_mask_full = enc_full["attention_mask"].to(device)

            with torch.no_grad():
                outputs = llm(
                    input_ids=input_ids_full,
                    attention_mask=attention_mask_full,
                    output_hidden_states=True,
                    return_dict=True,
                )

            hidden_states = outputs.hidden_states[-1]

            decoder_device = next(hyper_decoder.parameters()).device
            hidden_states = hidden_states.to(device=decoder_device, dtype=torch.float32)
            attention_mask_full = attention_mask_full.to(device=decoder_device)

            # Keep mask: <result> region + user prompt.
            keep_mask = build_result_keep_mask(tokenizer, input_ids_full).to(decoder_device)
            try:
                if bool(use_chat_template):
                    user_text = _apply_chat_template_safe(
                        tokenizer=tokenizer,
                        messages=[{"role": "user", "content": prompt}],
                        add_generation_prompt=True,
                        disable_thinking=bool(disable_thinking),
                    )
                else:
                    user_text = prompt
                user_enc = tokenizer(
                    user_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding=False,
                )
                user_len = int(user_enc["input_ids"].shape[1])
                L = int(keep_mask.shape[1])
                keep_mask[:, : min(user_len, L)] = True
            except Exception:
                L = int(keep_mask.shape[1])
                keep_mask[:, : max(1, int(L * 0.6))] = True

            # Time end: prefer total bound.
            total_bound = _get_total_time_bound(stl_json_parsed)
            if total_bound is not None and total_bound > 0:
                t_end_val = float(total_bound)
            else:
                t_end_val = float(base_for_eval[-1][2]) if len(base_for_eval) > 0 else 10.0
                t_end_val = max(t_end_val, 1.0)
            t_end = torch.tensor(t_end_val, device=decoder_device, dtype=torch.float32)

            curr_traj_list = base_for_eval
            curr_traj_tensor = torch.tensor(curr_traj_list, device=decoder_device, dtype=torch.float32).unsqueeze(0)

            best_traj = curr_traj_list
            best_rob = robustness_base

            max_iters = int(refine_iters) if refine_iters is not None else 1
            max_iters = max(1, min(max_iters, 10))

            for it in range(max_iters):
                # geom feats depend on current trajectory
                if callable(build_stage2_geometry_features):
                    try:
                        geom_feats = build_stage2_geometry_features(
                            traj_xy_t=curr_traj_tensor,
                            stl_jsons=[stl_json_parsed],
                            rooms=stl_converter.rooms,
                        ).to(device=decoder_device, dtype=torch.float32)
                    except Exception:
                        geom_feats = torch.zeros((1, int(max_traj_len), 8 * 3), device=decoder_device, dtype=torch.float32)
                else:
                    geom_feats = torch.zeros((1, int(max_traj_len), 8 * 3), device=decoder_device, dtype=torch.float32)

                # localization -> step_update_mask
                step_update_mask = None
                if bool(refine_use_violation_mask):
                    if callable(build_violation_step_mask_dense):
                        try:
                            m = build_violation_step_mask_dense(
                                traj=curr_traj_tensor[0].detach(),
                                stl_json=stl_json_parsed,
                                stl_converter=stl_converter,
                                num_steps=int(violation_num_steps),
                                top_k=int(violation_top_k),
                                window=int(violation_window),
                            )
                            if m is not None:
                                step_update_mask = m.unsqueeze(0)
                        except Exception:
                            step_update_mask = None

                if step_update_mask is None:
                    Tm = int(curr_traj_tensor.shape[1])
                    step_update_mask = torch.ones((1, Tm), dtype=torch.bool, device=decoder_device)
                    if Tm > 0:
                        step_update_mask[:, 0] = False

                # Configure unrolled refinement (hyper overrides will be used)
                refine_cfg = UnrolledRefineConfig(
                    steps=int(refine_steps),
                    lr=0.5,
                    num_time_samples=int(refine_num_time_samples),
                    optimize_xy=True,
                    optimize_t=bool(refine_optimize_t),
                    xy_min=0.0,
                    xy_max=10.0,
                    grad_clip=float(refine_grad_clip),
                    grad_normalize=bool(refine_grad_normalize),
                    stay_close_weight=float(refine_stay_close_weight),
                    avoid_samples_per_segment=int(avoid_samples_per_segment),
                    avoid_softmin_tau=float(avoid_softmin_tau),
                    robust_merge_tau=float(avoid_merge_tau),
                    differentiable=False,
                )

                # IMPORTANT: unrolled_refine_trajectory uses torch.autograd.grad even in inference.
                # Therefore we must run this forward under enable_grad (not no_grad), while keeping
                # model weights frozen (requires_grad=False) to avoid weight gradients.
                with torch.enable_grad():
                    traj_pred, hyper = hyper_decoder(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask_full,
                        init_traj=curr_traj_tensor,
                        geom_feats=geom_feats,
                        stl_jsons=[stl_json_parsed],
                        stl_converter=stl_converter,
                        refine_cfg=refine_cfg,
                        memory_keep_mask=keep_mask,
                        step_update_mask=step_update_mask,
                        t_end=t_end,
                    )

                hyp_rec = {
                    "lr": float(hyper["lr"].detach().float().cpu().item()),
                    "stay_close_weight": float(hyper["stay_close_weight"].detach().float().cpu().item()),
                    "avoid_softmin_tau": float(hyper["avoid_softmin_tau"].detach().float().cpu().item()),
                }
                predicted_hypers.append(hyp_rec)

                traj_list = traj_pred[0].detach().cpu().float().tolist()
                traj_list = canonicalize_traj_time(
                    traj_list,
                    stl_json_parsed,
                    keep_total_bound=bool(refine_keep_total_bound),
                )
                rob = compute_robustness_from_traj(
                    traj_list,
                    stl_json_parsed,
                    stl_converter,
                    device,
                    num_time_samples=int(refine_num_time_samples),
                    avoid_samples_per_segment=int(avoid_samples_per_segment),
                    avoid_softmin_tau=float(hyp_rec["avoid_softmin_tau"]),
                    merge_tau=float(avoid_merge_tau),
                )
                robustness_each_iter.append(rob)

                if best_rob is None:
                    best_traj, best_rob = traj_list, rob
                else:
                    try:
                        if rob is not None and float(rob) >= float(best_rob):
                            best_traj, best_rob = traj_list, rob
                    except Exception:
                        pass

                if rob is not None and float(rob) >= 0.0 and (not force_stage2):
                    break

                # next iter uses refined trajectory
                curr_traj_list = traj_list
                curr_traj_tensor = torch.tensor(
                    curr_traj_list,
                    device=decoder_device,
                    dtype=torch.float32,
                ).unsqueeze(0)

            corrected_traj = best_traj
            robustness_corrected = best_rob
            correction_method = f"hyper_refine_iters{len(predicted_hypers)}"

    return {
        "prompt": prompt,
        "stage1_mode": stage1_mode,
        "llm_output": gen_text,
        "targets_from_llm": targets_from_llm,
        "traj_from_llm": traj_from_llm,
        "provided_init_traj": provided_init_traj_used,
        "base_traj": base_for_eval,
        "robustness_base": robustness_base,
        "need_correction": need_correction,
        "corrected_traj": corrected_traj,
        "robustness_corrected": robustness_corrected,
        "correction_method": correction_method,
        "predicted_hypers": predicted_hypers,
        "robustness_each_iter": robustness_each_iter,
        "penetration_depth": penetration_depth,
    }


def run_batch_infer(
    base_model_path: str,
    stage1_dir: str,
    stage2_ckpt_path: str,
    input_path: str,
    output_path: str,
    target_speed: float = 1.0,
    max_traj_len: int = 30,
    max_length: int = 1500,
    gen_max_new_tokens: int = 512,
    auto_max_new_tokens_cap: int = 2048,
    device_map: str = "balanced",
    gen_temperature: float = 0.0,
    gen_top_p: float = 0.95,
    refine_iters: int = 1,
    violation_num_steps: int = 40,
    violation_top_k: int = 6,
    violation_window: int = 1,
    stage1_mode: str = "generate",
    force_stage2: bool = False,
    stage2_mode: str = "hyper",
    refine_steps: int = 16,
    refine_lr: float = 0.7,
    refine_num_time_samples: int = 40,
    refine_grad_clip: float = 5.0,
    refine_grad_normalize: bool = True,
    refine_stay_close_weight: float = 0.05,
    refine_use_violation_mask: bool = True,
    refine_optimize_t: bool = True,
    refine_keep_total_bound: bool = True,
    avoid_samples_per_segment: int = 8,
    avoid_softmin_tau: float = 0.05,
    avoid_merge_tau: float = 0.05,
    dump_hyperparams_jsonl: str = "",
    use_chat_template: bool = True,
    disable_thinking: bool = False,
):
    def _derive_stream_jsonl_path(out_path: str) -> str:
        s = str(out_path or "").strip()
        if s.lower().endswith(".json"):
            return s[:-5] + ".jsonl"
        return s + ".jsonl"

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Stream output: write one record per line to a JSONL file so partial results
    # are preserved even if the process is interrupted.
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    stream_jsonl_path = _derive_stream_jsonl_path(output_path)

    # Resume support: if JSONL exists, load finished idx to avoid recompute.
    out_by_idx: List[Optional[Dict]] = [None for _ in range(len(data))]
    if os.path.exists(stream_jsonl_path):
        try:
            with open(stream_jsonl_path, "r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec0 = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(rec0, dict):
                        continue
                    idx0 = rec0.get("idx")
                    if isinstance(idx0, int) and 0 <= idx0 < len(out_by_idx):
                        out_by_idx[idx0] = rec0
        except Exception:
            pass

    stream_fp = open(stream_jsonl_path, "a", encoding="utf-8")

    llm, hyper_decoder, tokenizer, device = load_models_and_tokenizer(
        base_model_path=base_model_path,
        stage1_dir=stage1_dir,
        stage2_ckpt_path=stage2_ckpt_path,
        max_traj_len=max_traj_len,
        stage2_mode=stage2_mode,
        device_map=str(device_map or "balanced"),
    )

    ROOMS = {
        "RestRoom": (0, 3, 7.5, 10.0),
        "MasterBedroom": (7, 10, 5.5, 10.0),
        "RestRoom2": (7, 10, 2, 4),
        "ExerciseRoom": (4, 6, 8, 10),
        "LivingRoom": (2, 5, 3, 6),
        "Kitchen": (0, 1, 0, 2),
        "DiningRoom": (2, 4, 0, 1),
        "Bedroom": (5, 10, 0, 2),
    }
    stl_converter = DifferentiableSTLConverter(ROOMS)

    out: List[Dict] = []

    jsonl_fp = None
    if dump_hyperparams_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(dump_hyperparams_jsonl)), exist_ok=True)
        jsonl_fp = open(dump_hyperparams_jsonl, "a", encoding="utf-8")

    progress = tqdm(list(enumerate(data)), desc=f"infer(stage2_mode={stage2_mode})")
    for idx, item in progress:
        # Skip already finished samples when resuming.
        if idx < len(out_by_idx) and out_by_idx[idx] is not None:
            continue

        instruction = item.get("instruction") or ""
        stl_json = item.get("stl_json") or {}

        provided_init_traj = item.get("init_traj") or item.get("provided_init_traj")

        stage1_output_text = item.get("llm_output")
        stage1_traj = item.get("traj_from_llm")

        rec = run_single_cascade(
            llm=llm,
            hyper_decoder=hyper_decoder,
            tokenizer=tokenizer,
            stl_converter=stl_converter,
            device=device,
            instruction=instruction,
            stl_json=stl_json,
            target_speed=target_speed,
            max_traj_len=max_traj_len,
            max_length=max_length,
            gen_max_new_tokens=gen_max_new_tokens,
            auto_max_new_tokens_cap=int(auto_max_new_tokens_cap),
            gen_temperature=gen_temperature,
            gen_top_p=gen_top_p,
            refine_iters=refine_iters,
            violation_num_steps=violation_num_steps,
            violation_top_k=violation_top_k,
            violation_window=violation_window,
            provided_init_traj=provided_init_traj,
            stage1_mode=stage1_mode,
            stage1_output_text=stage1_output_text,
            stage1_traj=stage1_traj,
            force_stage2=force_stage2,
            stage2_mode=stage2_mode,
            refine_steps=refine_steps,
            refine_lr=refine_lr,
            refine_num_time_samples=refine_num_time_samples,
            refine_grad_clip=refine_grad_clip,
            refine_grad_normalize=refine_grad_normalize,
            refine_stay_close_weight=refine_stay_close_weight,
            refine_use_violation_mask=refine_use_violation_mask,
            refine_optimize_t=refine_optimize_t,
            refine_keep_total_bound=refine_keep_total_bound,
            avoid_samples_per_segment=avoid_samples_per_segment,
            avoid_softmin_tau=avoid_softmin_tau,
            avoid_merge_tau=avoid_merge_tau,
            use_chat_template=bool(use_chat_template),
            disable_thinking=bool(disable_thinking),
        )

        rec["idx"] = int(idx)
        out.append(rec)
        if idx < len(out_by_idx):
            out_by_idx[idx] = rec

        # Stream-save this record immediately.
        try:
            stream_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stream_fp.flush()
            os.fsync(stream_fp.fileno())
        except Exception:
            pass

        if jsonl_fp is not None and rec.get("predicted_hypers"):
            try:
                for it, h in enumerate(rec["predicted_hypers"]):
                    jsonl_fp.write(
                        json.dumps(
                            {
                                "sample_idx": int(idx),
                                "iter": int(it),
                                "lr": float(h.get("lr")),
                                "stay_close_weight": float(h.get("stay_close_weight")),
                                "avoid_softmin_tau": float(h.get("avoid_softmin_tau")),
                                "robustness": rec.get("robustness_each_iter")[it]
                                if rec.get("robustness_each_iter") and it < len(rec.get("robustness_each_iter"))
                                else None,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            except Exception:
                pass

        progress.set_postfix(
            {
                "rob_base": None if rec.get("robustness_base") is None else f"{rec.get('robustness_base'):.3f}",
                "rob_corr": None
                if rec.get("robustness_corrected") is None
                else f"{rec.get('robustness_corrected'):.3f}",
            }
        )

    if jsonl_fp is not None:
        jsonl_fp.close()

    try:
        stream_fp.close()
    except Exception:
        pass

    # Write consolidated JSON array for convenience. Prefer the resumed+new results
    # collected in out_by_idx when available.
    merged: List[Dict] = [r for r in out_by_idx if isinstance(r, dict)]
    if len(merged) == 0:
        merged = out
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    torch.cuda.empty_cache()
    gc.collect()


# =============================================================================
# 4) CLI
# =============================================================================


def _build_argparser():
    import argparse

    p = argparse.ArgumentParser(
        description="Cascade inference v13-aligned: Stage1 LLM + Stage2 HyperDecoder predicts unrolled-refine hyperparams.",
    )
    p.add_argument(
        "--llm_path",
        type=str,
        default="",
        help="Optional unified path for full merged/fine-tuned LLM. If set, it overrides --model_path and --stage1_dir.",
    )
    p.add_argument(
        "--model_path",
        type=str,
        default="/home/lijia/code/merged_0908_household_4B_2",
        help="Base LLM model path (same as training).",
    )
    p.add_argument(
        "--stage1_dir",
        type=str,
        default="",
        help="Stage1 checkpoint dir (LoRA adapter dir or full-finetune dir).",
    )
    p.add_argument(
        "--ckpt_path",
        type=str,
        default="",
        help="Stage2 checkpoint path (stage2_last.pt / stage2_transformer_best.pt). Required for stage2_mode=hyper.",
    )
    p.add_argument(
        "--input_path",
        type=str,
        default="/home/lijia/code/1208_CLHS/test_dataset/testdata_stljson_p123_457_0125.json",
        help="JSON list with fields: instruction, stl_json. Optional: init_traj/provided_init_traj; llm_output/traj_from_llm.",
    )
    p.add_argument(
        "--output_path",
        type=str,
        default="/home/lijia/code/0316_CLHS/infer_outputs/testdata_stljson_p123_457_0125_infer_v14.json",
        help="Where to save inference results.",
    )

    p.add_argument("--max_traj_len", type=int, default=30)
    p.add_argument("--max_length", type=int, default=512) ## 输入给模型之前，先把提示词（prompt）分词后的长度上限截断到这个值。在你这个脚本里，它主要作用在 tokenizer 阶段，也就是“模型看到的输入上下文最多多长”。
    p.add_argument("--target_speed", type=float, default=1.0)

    p.add_argument(
        "--gen_max_new_tokens",
        type=int,
        default=2048,
        help="Generation cap. Set <=0 to auto-use remaining context window.",
    )
    p.add_argument(
        "--auto_max_new_tokens_cap",
        type=int,
        default=2048,
        help=(
            "When --gen_max_new_tokens<=0, cap the auto value to avoid OOM (KV cache). "
            "Default 2048. Set smaller (e.g. 512/1024) if you still hit OOM."
        ),
    )
    p.add_argument(
        "--device_map",
        type=str,
        default="balanced",
        help="Transformers device_map for Stage1 LLM loading (e.g. balanced/auto/cuda:0).",
    )
    p.add_argument("--gen_temperature", type=float, default=0.0)
    p.add_argument("--gen_top_p", type=float, default=0.95)
    p.add_argument(
        "--disable_thinking",
        action="store_true",
        default=False,
        help="If tokenizer supports it, disable Qwen chat-template thinking mode.",
    )
    p.add_argument(
        "--allow_thinking",
        action="store_false",
        dest="disable_thinking",
    )
    p.add_argument(
        "--use_chat_template",
        action="store_true",
        default=True,
        help="Use tokenizer chat template for prompt formatting.",
    )
    p.add_argument(
        "--no_chat_template",
        action="store_false",
        dest="use_chat_template",
        help="Bypass chat template and feed plain prompt directly.",
    )

    p.add_argument(
        "--refine_iters",
        type=int,
        default=1,
        help="How many times to apply Stage2 (hyper or unrolled_refine) on the current trajectory.",
    )
    p.add_argument("--violation_num_steps", type=int, default=40)
    p.add_argument("--violation_top_k", type=int, default=6)
    p.add_argument("--violation_window", type=int, default=1)

    p.add_argument(
        "--stage1_mode",
        type=str,
        default="generate",
        choices=["generate", "from_input", "skip"],
        help=(
            "How to obtain Stage1 trajectory: "
            "generate=run llm.generate; from_input=read llm_output/traj_from_llm from input JSON; "
            "skip=do not run Stage1 (requires init_traj/provided_init_traj for Stage2 test)."
        ),
    )
    p.add_argument(
        "--force_stage2",
        action="store_true",
        help="Always run Stage2 regardless of robustness (useful for testing hyper decoder effect).",
    )

    p.add_argument(
        "--stage2_mode",
        type=str,
        default="unrolled_refine",
        choices=["transformer", "hyper", "unrolled_refine"],
        help=(
            "Stage2 type: transformer/hyper (learned v13 hyperparam-decoder + unrolled refine) "
            "or unrolled_refine (fixed hyperparams baseline)."
        ),
    )

    p.add_argument("--refine_steps", type=int, default=16)
    p.add_argument("--refine_lr", type=float, default=0.7)
    p.add_argument("--refine_num_time_samples", type=int, default=40)
    p.add_argument("--refine_grad_clip", type=float, default=5.0)
    p.add_argument("--refine_grad_normalize", action="store_true", default=True)
    p.add_argument("--no_refine_grad_normalize", action="store_false", dest="refine_grad_normalize")
    p.add_argument("--refine_stay_close_weight", type=float, default=0.05)
    p.add_argument(
        "--refine_optimize_t",
        action="store_true",
        default=True,
        help="Allow Stage2 refinement to update time coordinates t in addition to x/y.",
    )
    p.add_argument("--no_refine_optimize_t", action="store_false", dest="refine_optimize_t")
    p.add_argument(
        "--refine_keep_total_bound",
        action="store_true",
        default=True,
        help="After refinement, re-align trajectory time axis to STL total bound when available.",
    )
    p.add_argument(
        "--no_refine_keep_total_bound",
        action="store_false",
        dest="refine_keep_total_bound",
    )
    p.add_argument(
        "--refine_use_violation_mask",
        action="store_true",
        default=True,
        help="Use violation localization mask.",
    )
    p.add_argument(
        "--no_refine_use_violation_mask",
        action="store_false",
        dest="refine_use_violation_mask",
    )

    # always-avoid robustness smoothing params (also used by hyper decoder)
    p.add_argument("--avoid_samples_per_segment", type=int, default=8)
    p.add_argument("--avoid_softmin_tau", type=float, default=0.05)
    p.add_argument("--avoid_merge_tau", type=float, default=0.05)

    p.add_argument(
        "--dump_hyperparams_jsonl",
        type=str,
        default="",
        help="Optional: dump predicted hyperparams per sample/iter into a JSONL file.",
    )

    return p


if __name__ == "__main__":
    args = _build_argparser().parse_args()

    llm_path = (args.llm_path or "").strip()
    model_path = llm_path if llm_path else str(args.model_path)
    stage1_dir = llm_path if llm_path else (str(args.stage1_dir) if str(args.stage1_dir).strip() else str(args.model_path))

    run_batch_infer(
        base_model_path=model_path,
        stage1_dir=stage1_dir,
        stage2_ckpt_path=args.ckpt_path,
        input_path=args.input_path,
        output_path=args.output_path,
        target_speed=float(args.target_speed),
        max_traj_len=args.max_traj_len,
        max_length=args.max_length,
        gen_max_new_tokens=args.gen_max_new_tokens,
        auto_max_new_tokens_cap=int(args.auto_max_new_tokens_cap),
        gen_temperature=args.gen_temperature,
        gen_top_p=args.gen_top_p,
        refine_iters=args.refine_iters,
        violation_num_steps=args.violation_num_steps,
        violation_top_k=args.violation_top_k,
        violation_window=args.violation_window,
        stage1_mode=args.stage1_mode,
        force_stage2=bool(args.force_stage2),
        stage2_mode=str(args.stage2_mode),
        device_map=str(args.device_map),
        refine_steps=int(args.refine_steps),
        refine_lr=float(args.refine_lr),
        refine_num_time_samples=int(args.refine_num_time_samples),
        refine_grad_clip=float(args.refine_grad_clip),
        refine_grad_normalize=bool(args.refine_grad_normalize),
        refine_stay_close_weight=float(args.refine_stay_close_weight),
        refine_use_violation_mask=bool(args.refine_use_violation_mask),
        refine_optimize_t=bool(args.refine_optimize_t),
        refine_keep_total_bound=bool(args.refine_keep_total_bound),
        avoid_samples_per_segment=int(args.avoid_samples_per_segment),
        avoid_softmin_tau=float(args.avoid_softmin_tau),
        avoid_merge_tau=float(args.avoid_merge_tau),
        dump_hyperparams_jsonl=str(args.dump_hyperparams_jsonl),
        use_chat_template=bool(args.use_chat_template),
        disable_thinking=bool(args.disable_thinking),
    )
