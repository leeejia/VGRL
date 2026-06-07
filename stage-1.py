import os
import gc
import re
import json
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:
    AutoModelForCausalLM = Any
    AutoTokenizer = Any

try:
    from peft import LoraConfig, PeftModel, get_peft_model
except Exception:
    LoraConfig = Any
    PeftModel = Any
    get_peft_model = Any

from stlcgpp.formula import *

from stl_unrolled_refine import (
    UnrolledRefineConfig,
    penetration_depth_always_avoid,
    robustness_with_soft_avoid,
    unrolled_refine_trajectory,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

"""
v15 精简结构说明（0314）：
1) Stage1: 仅 LoRA/LLM SFT（CE loss）。
2) Stage2: 仅 unrolled_refine 评估（非学习，不再训练 Transformer 超参预测头）。

保留 --prepare_stage1_init_traj 数据准备流程，用 Stage1 生成写回 init_traj_stage1。
"""

# =============================================================================
# 1. STL 工具与插值函数（参考 6_sft_121522 / 6_sft_stage2_122511_v4）
# =============================================================================


def differentiable_interpolate(keypoints: torch.Tensor, t_query: torch.Tensor) -> torch.Tensor:
    """可微线性插值：keypoints: [B, N, 3], t_query: [M] or [B, M]."""
    B, N, _ = keypoints.shape
    t = keypoints[:, :, 2]
    sorted_indices = torch.argsort(t, dim=1)
    gather_indices = sorted_indices.unsqueeze(-1).expand(-1, -1, 3)
    keypoints_sorted = torch.gather(keypoints, 1, gather_indices)

    x = keypoints_sorted[:, :, 0]
    y = keypoints_sorted[:, :, 1]
    t = keypoints_sorted[:, :, 2]

    if t_query.dim() == 1:
        t_query = t_query.unsqueeze(0).expand(B, -1)

    M = t_query.shape[1]
    indices = torch.searchsorted(t, t_query, right=True) - 1
    indices = indices.clamp(0, N - 2)

    def gather_val(input_tensor, idx):
        return torch.gather(input_tensor, 1, idx)

    t0 = gather_val(t, indices)
    t1 = gather_val(t, indices + 1)
    x0 = gather_val(x, indices)
    x1 = gather_val(x, indices + 1)
    y0 = gather_val(y, indices)
    y1 = gather_val(y, indices + 1)

    dt = t1 - t0
    eps = 1e-8
    dt = torch.where(dt.abs() < eps, torch.ones_like(dt) * eps, dt)
    w = ((t_query - t0) / dt).clamp(0.0, 1.0)

    x_interp = x0 + w * (x1 - x0)
    y_interp = y0 + w * (y1 - y0)

    return torch.stack([x_interp, y_interp], dim=-1)


def _room_signed_distance_xy(x: torch.Tensor, y: torch.Tensor, room_bounds) -> torch.Tensor:
    """房间边界 signed distance（正=在房间内，负=在房间外）。"""
    try:
        x_min, x_max, y_min, y_max = room_bounds
        dx_min = x - float(x_min)
        dx_max = float(x_max) - x
        dy_min = y - float(y_min)
        dy_max = float(y_max) - y
        return torch.min(torch.min(dx_min, dx_max), torch.min(dy_min, dy_max))
    except Exception:
        return torch.zeros_like(x)


def build_violation_step_mask_dense(
    traj: torch.Tensor,
    stl_json: Dict,
    stl_converter: "DifferentiableSTLConverter",
    num_steps: int = 40,
    top_k: int = 6,
    window: int = 1,
) -> Optional[torch.Tensor]:
    """dense 采样 global_constraints（always_avoid/always_in）→ top-k → step mask。

    traj: [T,3] (torch)
    return: [T] bool or None
    """

    if traj is None or traj.ndim != 2 or traj.shape[1] != 3:
        return None
    if not isinstance(stl_json, dict):
        return None
    gcs = stl_json.get("global_constraints")
    if not isinstance(gcs, list) or len(gcs) == 0:
        return None

    T = int(traj.shape[0])
    if T <= 1:
        return None

    # sort by time for interpolation
    order = torch.argsort(traj[:, 2])
    kp = traj[order]
    t_max = torch.clamp(kp[:, 2].max(), min=1.0)
    ns = int(num_steps) if num_steps is not None else 40
    ns = max(5, ns)
    t_query = torch.linspace(
        0.0,
        float(t_max.item()),
        ns,
        device=traj.device,
        dtype=traj.dtype,
    )
    states_xy = differentiable_interpolate(kp.unsqueeze(0), t_query).squeeze(0)  # [ns,2]
    xs = states_xy[:, 0]
    ys = states_xy[:, 1]

    scores = torch.zeros((ns,), device=traj.device, dtype=torch.float32)
    for c in gcs:
        if not isinstance(c, dict):
            continue
        ctype = (c.get("type") or "").strip()
        if ctype not in {"always_avoid", "always_in"}:
            continue
        room_name = stl_converter.get_room_name(c) or c.get("room")
        if room_name is None or room_name not in stl_converter.rooms:
            continue
        bounds = stl_converter.rooms[room_name]
        sd = _room_signed_distance_xy(xs, ys, bounds).to(dtype=torch.float32)
        sev = torch.relu(sd) if ctype == "always_avoid" else torch.relu(-sd)
        scores = torch.maximum(scores, sev)

    if float(scores.max().item()) <= 0.0:
        return None

    k = int(top_k) if top_k is not None else 6
    k = max(1, min(k, ns))
    top_vals, top_idx = torch.topk(scores, k=k, largest=True)
    if float(top_vals.max().item()) <= 0.0:
        return None

    base_t = kp[:, 2].to(dtype=torch.float32)
    mask_sorted = torch.zeros((T,), device=traj.device, dtype=torch.bool)
    w = int(window) if window is not None else 1
    w = max(0, w)
    for qi in top_idx.tolist():
        tq = t_query[int(qi)].to(dtype=torch.float32)
        j = int(torch.argmin((base_t - tq).abs()).item())
        lo = max(0, j - w)
        hi = min(T, j + w + 1)
        mask_sorted[lo:hi] = True

    if not bool(mask_sorted.any().item()):
        return None
    # 映射回原轨迹顺序
    mask = torch.zeros((T,), device=traj.device, dtype=torch.bool)
    mask[order] = mask_sorted
    # 起点不可变：避免 Stage2 学会“移动初始点”
    if T > 0:
        mask[0] = False
    return mask


class DifferentiableSTLConverter:
    """与 6_sft_stage2_122511_v4 中保持一致的 STL 公式构造。"""

    def __init__(self, rooms_dict: Dict):
        self.rooms = rooms_dict

    def get_room_name(self, item: Dict) -> Optional[str]:
        if not isinstance(item, dict):
            return None
        for key in ["target", "room", "area", "location", "nearest_room"]:
            if key in item and item[key] is not None:
                return item[key]
        cond = item.get("condition")
        if isinstance(cond, dict):
            for key in ["target", "room", "area", "location", "nearest_room"]:
                if key in cond and cond[key] is not None:
                    return cond[key]
        return None

    def create_room_predicate(self, room_name: str):
        if room_name not in self.rooms:
            return None
        x_min, x_max, y_min, y_max = self.rooms[room_name]

        def in_room(states):
            x, y = states[..., 0], states[..., 1]
            dx_min = x - x_min
            dx_max = x_max - x
            dy_min = y - y_min
            dy_max = y_max - y
            robustness = torch.min(torch.min(dx_min, dx_max), torch.min(dy_min, dy_max))
            return robustness + 1e-6

        return Predicate(f"in_{room_name}", predicate_function=in_room)

    def time_to_steps(self, time_bound, dt: float = 0.1):
        if time_bound is None:
            return None
        if isinstance(time_bound, list):
            return [int(t / dt) for t in time_bound]
        return int(time_bound / dt)

    def build_stl_formula(
        self,
        stl_json: Dict,
        dt: float = 0.1,
        exclude_global_types: Optional[set] = None,
    ):
        formulas = []
        if "temporal_constraints" in stl_json:
            for constraint in stl_json["temporal_constraints"]:
                try:
                    formula = self._build_constraint(constraint, dt)
                    if formula:
                        formulas.append(formula)
                except Exception:
                    pass

        if "global_constraints" in stl_json:
            for constraint in stl_json["global_constraints"]:
                try:
                    formula = self._build_global_constraint(
                        constraint,
                        dt,
                        exclude_types=(exclude_global_types or set()),
                    )
                    if formula:
                        formulas.append(formula)
                except Exception:
                    pass

        if len(formulas) == 0:
            return None
        if len(formulas) == 1:
            return formulas[0]

        combined = formulas[0]
        for f in formulas[1:]:
            combined = combined & f
        return combined

    def _build_constraint(self, constraint: Dict, dt: float):
        if constraint["type"] == "sequence":
            return self._build_sequence(constraint, dt)
        if constraint["type"] == "choice":
            return self._build_choice(constraint, dt)
        return None

    def _build_sequence(self, constraint: Dict, dt: float):
        tasks = constraint["tasks"]
        absolute_constraints = []

        for task in tasks:
            room_name = self.get_room_name(task)
            if not room_name:
                continue
            room_pred = self.create_room_predicate(room_name)
            if room_pred is None:
                continue

            base_pred = room_pred > 0

            if "actions" in task:
                for action in task["actions"]:
                    if "wait" in action or action.get("type") == "wait":
                        wait_time = action.get("wait", action.get("duration", 0))
                        if wait_time and wait_time > 0:
                            wait_steps = self.time_to_steps(wait_time, dt)
                            base_pred = base_pred & Always(room_pred > 0, interval=[0, wait_steps])

            if "time_bound" in task and task["time_bound"]:
                time_bound = task["time_bound"]
                if isinstance(time_bound, list):
                    interval = self.time_to_steps(time_bound, dt)
                    absolute_constraints.append(Eventually(base_pred, interval=interval))
                else:
                    steps = self.time_to_steps(time_bound, dt)
                    absolute_constraints.append(Eventually(base_pred, interval=[0, steps + 1]))
            else:
                absolute_constraints.append(Eventually(base_pred))

        ordering_formula = None
        for i in range(len(tasks) - 1, -1, -1):
            task = tasks[i]
            room_name = self.get_room_name(task)
            if not room_name:
                continue
            room_pred = self.create_room_predicate(room_name)
            if room_pred is None:
                continue

            base_pred = room_pred > 0

            if "actions" in task:
                for action in task["actions"]:
                    if "wait" in action or action.get("type") == "wait":
                        wait_time = action.get("wait", action.get("duration", 0))
                        if wait_time and wait_time > 0:
                            wait_steps = self.time_to_steps(wait_time, dt)
                            base_pred = base_pred & Always(room_pred > 0, interval=[0, wait_steps])

            if ordering_formula is None:
                ordering_formula = Eventually(base_pred)
            else:
                ordering_formula = Eventually(base_pred & ordering_formula)

        if ordering_formula is None:
            return None

        final_formula = ordering_formula
        for c in absolute_constraints:
            final_formula = final_formula & c
        return final_formula

    def _build_choice(self, constraint: Dict, dt: float):
        options = constraint["options"]
        formulas = []

        for option in options:
            room_name = self.get_room_name(option)
            if not room_name:
                continue
            room_pred = self.create_room_predicate(room_name)
            if room_pred is None:
                continue

            base_pred = room_pred > 0

            if "actions" in option:
                for action in option["actions"]:
                    if "wait" in action or action.get("type") == "wait":
                        wait_time = action.get("wait", action.get("duration", 0))
                        if wait_time and wait_time > 0:
                            wait_steps = self.time_to_steps(wait_time, dt)
                            base_pred = base_pred & Always(room_pred > 0, interval=[0, wait_steps])

            if "time_bound" in option and option["time_bound"]:
                time_bound = option["time_bound"]
                if isinstance(time_bound, list):
                    interval = self.time_to_steps(time_bound, dt)
                    reach_room = Eventually(base_pred, interval=interval)
                else:
                    steps = self.time_to_steps(time_bound, dt)
                    reach_room = Eventually(base_pred, interval=[0, steps])
            else:
                reach_room = Eventually(base_pred)
            formulas.append(reach_room)

        if len(formulas) == 0:
            return None
        if len(formulas) == 1:
            return formulas[0]

        combined = formulas[0]
        for f in formulas[1:]:
            combined = combined | f
        return combined

    def _build_global_constraint(self, constraint: Dict, dt: float, exclude_types: Optional[set] = None):
        ctype = (constraint.get("type") or "").strip()
        if exclude_types and ctype in exclude_types:
            return None
        cond = constraint.get("condition") if isinstance(constraint.get("condition"), dict) else None

        # helper: support condition with room/target/area keys
        room_name = self.get_room_name(cond or constraint)
        if not room_name:
            return None
        room_pred = self.create_room_predicate(room_name)
        if room_pred is None:
            return None

        interval = None
        # optional bounded interval in seconds
        if constraint.get("time_bound") is not None:
            steps = self.time_to_steps(constraint.get("time_bound"), dt)
            if steps is not None:
                interval = [0, int(steps)]

        if ctype in ["always_avoid", "avoid", "stay_out", "always_not_enter"]:
            base_pred = room_pred <= 0
            return Always(base_pred, interval=interval) if interval is not None else Always(base_pred)

        if ctype in ["always_in", "always_stay", "always_enter"]:
            base_pred = room_pred > 0
            return Always(base_pred, interval=interval) if interval is not None else Always(base_pred)

        return None


# =============================================================================
# 2. Dataset（基于 6_sft_121522 的更健壮实现）
# =============================================================================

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


def _clean_stl_json(stl_json_obj) -> Dict:
    if isinstance(stl_json_obj, dict):
        return stl_json_obj
    if isinstance(stl_json_obj, str):
        s = re.sub(r"^```json\s*", "", stl_json_obj)
        s = re.sub(r"\s*```$", "", s)
        try:
            return json.loads(s)
        except Exception:
            return {}
    return {}


def _get_total_time_bound(stl_json: Dict) -> Optional[float]:
    if not isinstance(stl_json, dict):
        return None

    tb = stl_json.get("time_bounds")
    if isinstance(tb, dict):
        v = tb.get("total")
        try:
            if v is not None:
                fv = float(v)
                if fv > 0:
                    return fv
        except Exception:
            pass

    max_upper = None
    tcs = stl_json.get("temporal_constraints")
    if isinstance(tcs, list):
        for c in tcs:
            if not isinstance(c, dict):
                continue

            tasks = c.get("tasks") or c.get("options")
            if not isinstance(tasks, list):
                continue

            for t in tasks:
                if not isinstance(t, dict):
                    continue
                tbv = t.get("time_bound")
                upper = None
                if isinstance(tbv, list) and len(tbv) >= 2:
                    upper = tbv[1]
                elif isinstance(tbv, (int, float)):
                    upper = tbv
                if upper is None:
                    continue
                try:
                    fu = float(upper)
                    if fu > 0:
                        max_upper = fu if max_upper is None else max(max_upper, fu)
                except Exception:
                    continue
    return max_upper


def assign_time_to_targets_fixed_speed(
    targets_xy: List[List[float]],
    stl_json: Dict,
    fixed_speed: float,
    initial_pos: Optional[List[float]] = None,
) -> List[List[float]]:
    """Assign time to XY targets with fixed speed, then align to STL total time if available."""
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


class RobotTrajectoryDataset(Dataset):
    def __init__(
        self,
        json_path: str,
        tokenizer,
        max_length: int = 1024,
        max_traj_len: int = 30,
        target_speed: float = 1.0,
        use_stage1_assistant_text: bool = False,
        log_path: Optional[str] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_traj_len = max_traj_len
        self.target_speed = float(target_speed)
        self._debug_printed_sample0 = False
        self.use_stage1_assistant_text = bool(use_stage1_assistant_text)
        self.log_path = log_path

        with open(json_path, "r") as f:
            self.data = json.load(f)

        self._clean_data()

    def _clean_data(self):
        """简单清洗：去掉 <think> 等冗余标记。"""
        for item in self.data:
            output = item["output"]
            output = re.sub(r"<think>.*?</think>", "", output, flags=re.DOTALL)
            output = re.sub(r"\s+", " ", output).strip()
            item["output"] = output

            # 若存在 Stage1 生成的完整 assistant 文本，也做同样清洗（避免 token 匹配/长度问题）
            if "stage1_assistant_text" in item and isinstance(item.get("stage1_assistant_text"), str):
                s1 = item.get("stage1_assistant_text") or ""
                s1 = re.sub(r"<think>.*?</think>", "", s1, flags=re.DOTALL)
                s1 = re.sub(r"\s+", " ", s1).strip()
                item["stage1_assistant_text"] = s1

    @staticmethod
    def _extract_result_content(text: str) -> Optional[str]:
        match = re.search(r"<result>(.*?)</result>", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    @staticmethod
    def _parse_trajectory_from_result_text(result_block: str) -> List[List[float]]:
        """从 <result> 内部文本解析 [[x,y,t],...]，尽量鲁棒。"""

        if not result_block:
            return []

        pattern = re.compile(
            r"\[\s*([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*,\s*"
            r"([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*,\s*"
            r"([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*\]"
        )
        traj: List[List[float]] = []
        for m in pattern.finditer(result_block):
            x, y, t = m.groups()
            try:
                traj.append([float(x), float(y), float(t)])
            except ValueError:
                continue
        return traj

    @staticmethod
    def _parse_targets_from_result_text(result_block: str) -> List[List[float]]:
        """Parse [[x,y], ...] targets from <result>. Also supports [[x,y,t], ...] by dropping t."""
        if not result_block:
            return []

        pair_pattern = re.compile(
            r"\[\s*([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*,\s*"
            r"([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*\]"
        )

        targets: List[List[float]] = []
        for m in pair_pattern.finditer(result_block):
            try:
                targets.append([float(m.group(1)), float(m.group(2))])
            except Exception:
                continue

        if len(targets) >= 2:
            return targets

        traj = RobotTrajectoryDataset._parse_trajectory_from_result_text(result_block)
        return [[float(p[0]), float(p[1])] for p in traj if isinstance(p, list) and len(p) >= 2]

    def _find_result_token_positions(self, input_ids: torch.Tensor,
                                     result_text: str) -> Tuple[int, int]:
        """找到 <result> 内部内容在 token 序列中的位置，失败时退化到末段。"""
        result_tokens = self.tokenizer.encode(result_text, add_special_tokens=False)
        input_list = input_ids.tolist()

        # 精确匹配
        for i in range(len(input_list) - len(result_tokens) + 1):
            if input_list[i : i + len(result_tokens)] == result_tokens:
                return i, i + len(result_tokens)

        # 使用 <result> / </result> 标签匹配
        result_start_token = self.tokenizer.encode("<result>", add_special_tokens=False)
        result_end_token = self.tokenizer.encode("</result>", add_special_tokens=False)

        start_pos: Optional[int] = None
        end_pos: Optional[int] = None
        for i in range(len(input_list)):
            if input_list[i : i + len(result_start_token)] == result_start_token:
                start_pos = i + len(result_start_token)
            if input_list[i : i + len(result_end_token)] == result_end_token:
                end_pos = i
                break

        if start_pos is not None and end_pos is not None and start_pos < end_pos:
            return start_pos, end_pos

        seq_len = len(input_list)
        return int(seq_len * 0.8), seq_len

    def __len__(self):
        return len(self.data)

    @staticmethod
    def _resample_pwl_to_fixed_len(pwl: List[List[float]], target_len: int) -> torch.Tensor:
        """将任意长度的 PWL 轨迹重采样到固定长度 target_len。

        关键点：Stage2 若仅监督少量非零点，其余点无监督会导致退化解（后半段重复/时间爆炸）。
        这里按时间线性插值，把每个 step 都有监督信号。
        """

        if target_len <= 0:
            return torch.zeros(0, 3, dtype=torch.float32)

        if not pwl:
            # 兜底：用默认起点 [1,3]，时间 0..1
            t_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            x_new = np.full((target_len,), 1.0, dtype=np.float32)
            y_new = np.full((target_len,), 3.0, dtype=np.float32)
            return torch.from_numpy(np.stack([x_new, y_new, t_new], axis=-1))

        arr = np.asarray(pwl, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3:
            # 形状异常兜底
            t_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            x_new = np.full((target_len,), 1.0, dtype=np.float32)
            y_new = np.full((target_len,), 3.0, dtype=np.float32)
            return torch.from_numpy(np.stack([x_new, y_new, t_new], axis=-1))

        # 按时间排序，并去除重复时间点（np.interp 要求 x 单调）
        t = arr[:, 2]
        order = np.argsort(t)
        arr = arr[order]

        t = arr[:, 2]
        x = arr[:, 0]
        y = arr[:, 1]

        # 过滤 NaN/Inf
        finite = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
        arr = arr[finite]
        if arr.shape[0] == 0:
            t_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            x_new = np.full((target_len,), 1.0, dtype=np.float32)
            y_new = np.full((target_len,), 3.0, dtype=np.float32)
            return torch.from_numpy(np.stack([x_new, y_new, t_new], axis=-1))

        t = arr[:, 2]
        x = arr[:, 0]
        y = arr[:, 1]

        # 确保时间非降且有跨度
        t0 = float(t[0])
        t1 = float(t[-1])
        if not np.isfinite(t0) or not np.isfinite(t1) or abs(t1 - t0) < 1e-6:
            # 只有一个点或时间无变化：复制空间点，线性时间
            t_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            x_new = np.full((target_len,), float(x[0]), dtype=np.float32)
            y_new = np.full((target_len,), float(y[0]), dtype=np.float32)
            return torch.from_numpy(np.stack([x_new, y_new, t_new], axis=-1))

        # 去重时间
        t_unique, unique_idx = np.unique(t, return_index=True)
        x_unique = x[unique_idx]
        y_unique = y[unique_idx]

        if t_unique.shape[0] == 1:
            t_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            x_new = np.full((target_len,), float(x_unique[0]), dtype=np.float32)
            y_new = np.full((target_len,), float(y_unique[0]), dtype=np.float32)
            return torch.from_numpy(np.stack([x_new, y_new, t_new], axis=-1))

        t_new = np.linspace(float(t_unique[0]), float(t_unique[-1]), target_len, dtype=np.float32)
        x_new = np.interp(t_new, t_unique, x_unique).astype(np.float32)
        y_new = np.interp(t_new, t_unique, y_unique).astype(np.float32)

        return torch.from_numpy(np.stack([x_new, y_new, t_new], axis=-1))

    def __getitem__(self, idx):
        item = self.data[idx]

        # 数值轨迹 pwl：重采样到固定长度，避免 Stage2 只监督少量点导致退化
        pwl = item.get("pwl", [])
        pwl_tensor = self._resample_pwl_to_fixed_len(pwl, self.max_traj_len)

        # 初始位置
        if len(pwl) > 0:
            init_x, init_y = pwl[0][0], pwl[0][1]
            initial_pos_str = f"[{init_x},{init_y}]"
        else:
            initial_pos_str = "[1,3]"

        instruction_raw = item["instruction"]
        output_raw = item["output"]

        stl_json = _clean_stl_json(item.get("stl_json", "{}"))

        # Stage2 对齐推理分布：优先使用 Stage1 生成的完整 assistant 文本（reasoning+result）
        assistant_output_raw = output_raw
        if self.use_stage1_assistant_text and isinstance(item.get("stage1_assistant_text"), str):
            s1_assistant = (item.get("stage1_assistant_text") or "").strip()
            if len(s1_assistant) > 0:
                assistant_output_raw = s1_assistant

        instruction = PROMPT_TEMPLATE.format(
            instruction=instruction_raw,
        )

        # <result> 内容：对齐推理分布时，优先使用 Stage1 解析出的 result 文本（更稳定），否则从文本里抽取
        result_content: Optional[str] = None
        if self.use_stage1_assistant_text and isinstance(item.get("stage1_result_text"), str):
            s1_result = (item.get("stage1_result_text") or "").strip()
            if len(s1_result) > 0:
                result_content = s1_result

        if result_content is None:
            result_content = self._extract_result_content(assistant_output_raw)
        if result_content is None:
            result_content = self._extract_result_content(output_raw)
        if result_content is None:
            # 若缺失 <result>，退化为使用数值 pwl 序列
            result_content = str(pwl)

        # LLM 初始轨迹：优先使用 Stage1 生成并写回的数据字段（包含失败样本），否则回退到数据集 <result>
        if "init_traj_stage1" in item and isinstance(item.get("init_traj_stage1"), list):
            init_traj_tensor = self._resample_pwl_to_fixed_len(
                item.get("init_traj_stage1") or [], self.max_traj_len
            )
        else:
            init_targets = self._parse_targets_from_result_text(result_content)
            init_traj_list = assign_time_to_targets_fixed_speed(
                targets_xy=init_targets,
                stl_json=stl_json,
                fixed_speed=self.target_speed,
                initial_pos=[float(pwl[0][0]), float(pwl[0][1])] if len(pwl) > 0 else [1.0, 3.0],
            )

            # 兼容旧数据：若 result 本身是 [x,y,t]，优先沿用原时间。
            if len(init_traj_list) == 0:
                init_traj_list = self._parse_trajectory_from_result_text(result_content)
            if len(init_traj_list) == 0:
                init_traj_list = pwl
            init_traj_tensor = self._resample_pwl_to_fixed_len(init_traj_list, self.max_traj_len)

        # 先构造完整 chat 模板，若长度超限再做智能截断
        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": assistant_output_raw},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        full_tokens = self.tokenizer.encode(text, add_special_tokens=False)

        if len(full_tokens) > self.max_length:
            # 重点保留 <result>，压缩 <reasoning>
            reasoning_match = re.search(
                r"<reasoning>(.*?)</reasoning>", assistant_output_raw, re.DOTALL
            )
            if reasoning_match:
                reasoning_content = reasoning_match.group(1)
                placeholder = " ... truncated ... "
                skeleton_output = assistant_output_raw.replace(reasoning_content, placeholder)

                skeleton_messages = [
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": skeleton_output},
                ]
                skeleton_text = self.tokenizer.apply_chat_template(
                    skeleton_messages, tokenize=False, add_generation_prompt=False
                )
                skeleton_tokens = self.tokenizer.encode(
                    skeleton_text, add_special_tokens=False
                )

                available_tokens = self.max_length - len(skeleton_tokens)
                if available_tokens > 0:
                    reasoning_tokens = self.tokenizer.encode(
                        reasoning_content, add_special_tokens=False
                    )
                    if len(reasoning_tokens) > available_tokens:
                        keep_len = max(1, available_tokens // 2)
                        start_tokens = reasoning_tokens[:keep_len]
                        end_tokens = reasoning_tokens[-keep_len:]
                        new_reasoning = (
                            self.tokenizer.decode(start_tokens)
                            + " ... [truncated] ... "
                            + self.tokenizer.decode(end_tokens)
                        )
                        assistant_output_raw = assistant_output_raw.replace(
                            reasoning_content, new_reasoning
                        )
                    else:
                        assistant_output_raw = skeleton_output
                else:
                    assistant_output_raw = skeleton_output

            messages = [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": assistant_output_raw},
            ]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )

        encodings = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].squeeze(0)
        attention_mask = encodings["attention_mask"].squeeze(0)

        labels = input_ids.clone()

        # 屏蔽 user 部分的 labels
        user_messages = [{"role": "user", "content": instruction}]
        user_text = self.tokenizer.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True
        )
        user_enc = self.tokenizer(user_text, return_tensors="pt")
        instr_len = user_enc["input_ids"].shape[1]
        if instr_len < self.max_length:
            labels[:instr_len] = -100
        labels[attention_mask == 0] = -100

        # <result> 的 token 区间
        result_start, result_end = self._find_result_token_positions(
            input_ids, result_content
        )
        result_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        result_mask[result_start:result_end] = True

        # Stage2 对齐推理分布：memory_keep_mask 需要包含 user prompt（含约束语义）+ <result>。
        keep_mask = result_mask.clone()
        try:
            L = int(keep_mask.shape[0])
            keep_mask[: min(int(instr_len), L)] = True
            keep_mask[attention_mask == 0] = False
        except Exception:
            keep_mask = result_mask

        # Dataset 侧验证 result_masks 是否合理（仅打印一次，避免日志刷屏）
        # 注意：若 num_workers>0，会在 worker 进程里跑 __getitem__，这里避免多进程争用日志文件。
        worker_info = torch.utils.data.get_worker_info()
        if (worker_info is None) and (not self._debug_printed_sample0) and idx == 0:
            try:
                result_tokens_len = len(
                    self.tokenizer.encode(result_content, add_special_tokens=False)
                )
            except Exception:
                result_tokens_len = -1
            log_print(self.log_path, "\n[Dataset Debug] Sample 0:")
            log_print(
                self.log_path,
                f"result_text length: {len(result_content) if result_content is not None else 0}",
            )
            log_print(self.log_path, f"result_tokens length: {result_tokens_len}")
            log_print(self.log_path, f"result_mask sum: {int(result_mask.sum().item())}")
            self._debug_printed_sample0 = True

        return {
            "idx": int(idx),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pwl": pwl_tensor,
            "init_traj": init_traj_tensor,
            "result_mask": result_mask,
            "keep_mask": keep_mask,
            "stl_json": stl_json,
            "result_text": result_content,
        }


def collate_fn(batch):
    return {
        "idxs": torch.tensor([int(item["idx"]) for item in batch], dtype=torch.long),
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
        "pwl": torch.stack([item["pwl"] for item in batch]),
        "init_traj": torch.stack([item["init_traj"] for item in batch]),
        "result_masks": torch.stack([item["result_mask"] for item in batch]),
        "keep_masks": torch.stack([item["keep_mask"] for item in batch]),
        "stl_jsons": [item["stl_json"] for item in batch],
        "result_texts": [item["result_text"] for item in batch],
    }


class MultimodalRobotModel(nn.Module):
    def __init__(
        self,
        model_path: str,
        max_traj_len: int = 30,
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        gradient_checkpointing: bool = False,
        device_map: Optional[str] = None,
        preloaded_llm: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.use_lora = use_lora

        # 如果传入了已经加载好的 LLM（例如 Stage1 微调好的权重），直接使用
        if preloaded_llm is not None:
            self.llm = preloaded_llm
        else:
            # 否则从 base model 加载，并按需挂 LoRA
            self.llm = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                device_map=device_map,
            )

            if gradient_checkpointing:
                self.llm.gradient_checkpointing_enable()
                self.llm.config.use_cache = False
                if hasattr(self.llm, "enable_input_require_grads"):
                    self.llm.enable_input_require_grads()

            if self.use_lora:
                target_modules = lora_target_modules or [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ]
                lora_config = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=target_modules,
                )
                self.llm = get_peft_model(self.llm, lora_config)

        self.max_traj_len = max_traj_len

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_hidden_states: bool = True,
    ):
        outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=return_hidden_states,
            return_dict=True,
        )

        loss_ce = outputs.loss if labels is not None else None
        hidden_states = outputs.hidden_states[-1] if return_hidden_states else None

        return {
            "loss_ce": loss_ce,
            "logits": outputs.logits,
            "hidden_states": hidden_states,
        }



# =============================================================================
# 4. 训练工具
# =============================================================================


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _append_log(log_path: Optional[str], text: str) -> None:
    if not log_path:
        return
    try:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        # 日志写入失败不应中断训练
        pass


def log_print(
    log_path: Optional[str],
    *args,
    sep: str = " ",
    end: str = "\n",
    also_print: bool = True,
) -> None:
    msg = sep.join(str(a) for a in args) + end
    if also_print:
        try:
            print(*args, sep=sep, end=end)
        except Exception:
            pass
    _append_log(log_path, msg)


def train_stage1_llm(
    model: MultimodalRobotModel,
    dataloader: DataLoader,
    optimizer,
    device: torch.device,
    epoch: int,
):
    """阶段 1：只训练 LLM（LoRA 或全参数）。"""

    model.train()

    for p in model.llm.parameters():
        p.requires_grad = True

    total_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(dataloader, desc=f"Stage1 LLM SFT Epoch {epoch}")

    for batch in progress_bar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_hidden_states=False,
        )

        loss = outputs["loss_ce"]
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(1, num_batches)


def _bin_success_by_depth(
    depths: List[Optional[float]],
    success: List[bool],
    bin_edges: List[float],
) -> List[Dict]:
    """Compute success rate grouped by penetration depth bins.

    bin_edges: monotonically increasing list, e.g. [0, 0.05, 0.1, 0.2, 0.5, 1.0]
    last bin is [bin_edges[-1], +inf).
    """

    edges = [float(x) for x in (bin_edges or [])]
    if len(edges) == 0:
        edges = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]

    # ensure sorted unique
    edges = sorted(set(edges))
    if edges[0] > 0.0:
        edges = [0.0] + edges

    # bins: [e0,e1), [e1,e2), ..., [elast, +inf)
    bins = []
    for i in range(len(edges) - 1):
        bins.append((edges[i], edges[i + 1]))
    bins.append((edges[-1], float("inf")))

    out = []
    for lo, hi in bins:
        total = 0
        ok = 0
        for d, s in zip(depths, success):
            if d is None:
                continue
            dv = float(d)
            if (dv >= lo) and (dv < hi):
                total += 1
                ok += 1 if bool(s) else 0

        rate = (ok / total) if total > 0 else None
        out.append(
            {
                "bin": [lo, hi if hi != float("inf") else None],
                "count": total,
                "success": ok,
                "success_rate": rate,
            }
        )
    return out


def eval_stage2_unrolled_refine(
    dataloader: DataLoader,
    stl_converter: DifferentiableSTLConverter,
    device: torch.device,
    rooms: Dict,
    refine_cfg: UnrolledRefineConfig,
    use_violation_mask: bool = True,
    local_edit_top_k: int = 6,
    local_edit_window: int = 1,
    local_edit_num_steps: int = 40,
    depth_bins: Optional[List[float]] = None,
    limit_batches: int = -1,
) -> Dict:
    """Evaluate unrolled refinement as a non-learning Stage2.

    Outputs:
    - robustness_mean_curve: mean robustness over (0..steps)
    - success_rate: final robustness >= 0
    - success_by_penetration_depth: success rate vs avoid-room penetration depth
    """

    steps = max(0, int(refine_cfg.steps))
    curve_sum = [0.0 for _ in range(steps + 1)]
    curve_cnt = [0 for _ in range(steps + 1)]

    n_total = 0
    n_success = 0

    depths: List[Optional[float]] = []
    succ_flags: List[bool] = []

    progress_bar = tqdm(dataloader, desc=f"Stage2 UnrolledRefine Eval (steps={steps})")
    for bi, batch in enumerate(progress_bar):
        if limit_batches is not None and int(limit_batches) >= 0 and bi >= int(limit_batches):
            break

        init_traj = batch["init_traj"].to(device)
        stl_jsons = batch["stl_jsons"]
        B = int(init_traj.shape[0])

        for i in range(B):
            stl_json = stl_jsons[i] if i < len(stl_jsons) else {}
            if not isinstance(stl_json, dict) or len(stl_json) == 0:
                continue

            kp_init = init_traj[i : i + 1].float()

            step_mask = None
            if use_violation_mask:
                try:
                    m = build_violation_step_mask_dense(
                        traj=kp_init[0],
                        stl_json=stl_json,
                        stl_converter=stl_converter,
                        num_steps=int(local_edit_num_steps),
                        top_k=int(local_edit_top_k),
                        window=int(local_edit_window),
                    )
                    if m is not None:
                        step_mask = m.unsqueeze(0)
                except Exception:
                    step_mask = None

            kp_final, curve = unrolled_refine_trajectory(
                kp_init=kp_init,
                stl_json=stl_json,
                stl_converter=stl_converter,
                cfg=refine_cfg,
                step_update_mask=step_mask,
            )

            # update robustness curve stats
            for j in range(min(len(curve), steps + 1)):
                if curve[j] is None:
                    continue
                curve_sum[j] += float(curve[j])
                curve_cnt[j] += 1

            rob_final = curve[-1] if len(curve) > 0 else None
            ok = bool(rob_final is not None and float(rob_final) >= 0.0)

            # penetration depth only meaningful for always_avoid
            depth = None
            try:
                depth = penetration_depth_always_avoid(
                    traj=kp_init[0].detach().cpu().tolist(),
                    stl_json=stl_json,
                    rooms=rooms,
                    num_steps=80,
                )
            except Exception:
                depth = None

            depths.append(depth)
            succ_flags.append(ok)

            n_total += 1
            n_success += 1 if ok else 0

        progress_bar.set_postfix({"n": n_total, "succ": n_success})

    curve_mean = []
    for s, c in zip(curve_sum, curve_cnt):
        curve_mean.append((s / c) if c > 0 else None)

    return {
        "n": n_total,
        "success": n_success,
        "success_rate": (n_success / n_total) if n_total > 0 else None,
        "robustness_mean_curve": curve_mean,
        "robustness_curve_count": curve_cnt,
        "success_by_penetration_depth": _bin_success_by_depth(
            depths=depths,
            success=succ_flags,
            bin_edges=(depth_bins or [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]),
        ),
    }


# =============================================================================
# 6. 总训练入口：train_two_stage
# =============================================================================


def train_two_stage(
    model_path: str,
    data_path: str,
    output_dir: str,
    stage1_epochs: int = 3,
    stage2_epochs: int = 5,
    batch_size: int = 1,
    max_length: int = 1500,
    max_traj_len: int = 30,
    target_speed: float = 1.0,
    lr_stage1: float = 1e-4,
    seed: int = 42,
    use_lora: bool = True,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: Optional[List[str]] = None,
    gradient_checkpointing: bool = False,
    num_workers: int = 0,
    # ----- 数据准备：Stage1 生成 init_traj 写回 json -----
    prepare_stage1_init_traj: bool = False,
    stage1_ckpt_dir: Optional[str] = None,
    prepared_data_out: Optional[str] = None,
    prepare_limit: int = -1,
    gen_max_new_tokens: int = 512,
    gen_temperature: float = 0.0,
    gen_top_p: float = 0.95,
    from_sample: int = 0,
    end_sample: int = -1,
    save_every: int = 5,
    # ----- Stage2：纯 unrolled_refine 评估 -----
    refine_steps: int = 16,
    refine_lr: float = 0.7,
    refine_num_time_samples: int = 40,
    refine_grad_clip: float = 5.0,
    refine_grad_normalize: bool = True,
    refine_stay_close_weight: float = 0.05,
    avoid_samples_per_segment: int = 8,
    avoid_softmin_tau: float = 0.05,
    avoid_merge_tau: float = 0.05,
    local_edit_top_k: int = 6,
    local_edit_window: int = 1,
    local_edit_num_steps: int = 40,
    refine_use_violation_mask: bool = True,
    refine_eval_limit_batches: int = -1,
):
    os.makedirs(output_dir, exist_ok=True)
    _set_seed(seed)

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 记录配置（以及后续 debug 打印）到同一个日志文件，便于回看
    config_log_path = os.path.join(output_dir, "experiment_log_0316_v16.txt")
    with open(config_log_path, "w", encoding="utf-8") as f:
        f.write("=== Experiment Configuration (0316_v16) ===\n")
        f.write(f"Model Path: {model_path}\n")
        f.write(f"Data Path: {data_path}\n")
        f.write(f"Output Dir: {output_dir}\n")
        f.write(f"Stage1 Epochs: {stage1_epochs}\n")
        f.write(f"Stage2 Epochs: {stage2_epochs}\n")
        f.write(f"Batch Size: {batch_size}\n")
        f.write(f"Max Length: {max_length}\n")
        f.write(f"Max Traj Len: {max_traj_len}\n")
        f.write(f"Target Speed: {target_speed}\n")
        f.write(f"LR Stage1: {lr_stage1}\n")
        f.write(f"Use LoRA: {use_lora}\n")
        if use_lora:
            f.write(f"LoRA r: {lora_r}, alpha: {lora_alpha}, dropout: {lora_dropout}\n")
            f.write(f"LoRA target modules: {lora_target_modules}\n")
        f.write(f"Gradient Checkpointing: {gradient_checkpointing}\n")
        f.write(f"Seed: {seed}\n")
        if stage1_ckpt_dir:
            f.write(f"Stage1 Ckpt Dir: {stage1_ckpt_dir}\n")
        f.write("Stage1 Output Mode: targets_xy (time assigned by fixed speed + STL bound)\n")
        f.write("Stage2 Mode: unrolled_refine (fixed)\n")
        f.write("===========================================\n\n")

    # -------------------------
    # 可选：先用 Stage1 模型为训练集生成 init_traj_stage1 写回 JSON
    # -------------------------
    if prepare_stage1_init_traj:
        if stage1_ckpt_dir is None or len(stage1_ckpt_dir) == 0:
            raise ValueError("prepare_stage1_init_traj=True 需要提供 --stage1_ckpt_dir")

        if prepared_data_out is None or len(prepared_data_out) == 0:
            base, ext = os.path.splitext(data_path)
            prepared_data_out = base + "_with_stage1_init" + (ext if ext else ".json")

        print("Preparing Stage1 init trajectories and writing back to JSON...")
        _prepare_stage1_init_traj_json(
            model_path=model_path,
            stage1_ckpt_dir=stage1_ckpt_dir,
            data_in_path=data_path,
            data_out_path=prepared_data_out,
            tokenizer=tokenizer,
            max_traj_len=max_traj_len,
            max_new_tokens=gen_max_new_tokens,
            temperature=gen_temperature,
            top_p=gen_top_p,
            target_speed=target_speed,
            limit=prepare_limit,
            from_sample=from_sample,
            end_sample=end_sample,
            save_every=save_every,
        )
        print(f"Prepared data written to: {prepared_data_out}")
        print("Done. Please rerun training with --data_path pointing to the prepared JSON.")
        return

    dataset = RobotTrajectoryDataset(
        json_path=data_path,
        tokenizer=tokenizer,
        max_length=max_length,
        max_traj_len=max_traj_len,
        target_speed=target_speed,
        # Stage2 评估时（通常 stage1_epochs==0），优先使用 Stage1 生成文本对齐真实误差分布
        use_stage1_assistant_text=(stage1_epochs == 0),
        log_path=config_log_path,
    )

    train_dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    eval_dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    stl_converter = DifferentiableSTLConverter(ROOMS)

    # -------------------------
    # Stage 1: LLM SFT
    # -------------------------
    if stage1_epochs > 0:
        model = MultimodalRobotModel(
            model_path=model_path,
            max_traj_len=max_traj_len,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=lora_target_modules,
            gradient_checkpointing=gradient_checkpointing,
            device_map="balanced",
            preloaded_llm=None,
        )
        if hasattr(model.llm, "device"):
            device = model.llm.device
        else:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        print("Starting Stage 1: LLM SFT (CE only)...")
        optimizer1 = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.llm.parameters()),
            lr=lr_stage1,
        )

        for epoch in range(1, stage1_epochs + 1):
            avg_loss = train_stage1_llm(
                model=model,
                dataloader=train_dataloader,
                optimizer=optimizer1,
                device=device,
                epoch=epoch,
            )
            print(f"Stage1 Epoch {epoch} - CE Loss: {avg_loss:.4f}")

            with open(config_log_path, "a") as f:
                f.write(f"Stage1 Epoch {epoch}: CE={avg_loss:.4f}\n")

            # 保存 LoRA/LLM 权重方便后续单独使用
            save_dir = os.path.join(output_dir, f"stage1_llm_epoch_{epoch}")
            os.makedirs(save_dir, exist_ok=True)
            model.llm.save_pretrained(save_dir)

    torch.cuda.empty_cache()
    gc.collect()

    # -------------------------
    # Stage 2: 纯 unrolled_refine 评估（非学习）
    # -------------------------
    if stage2_epochs > 0:
        print("Starting Stage 2: Unrolled STL refinement (non-learning) evaluation...")

        refine_cfg = UnrolledRefineConfig(
            steps=int(refine_steps),
            lr=float(refine_lr),
            num_time_samples=int(refine_num_time_samples),
            optimize_xy=True,
            optimize_t=False,
            grad_clip=float(refine_grad_clip),
            grad_normalize=bool(refine_grad_normalize),
            stay_close_weight=float(refine_stay_close_weight),
            avoid_samples_per_segment=int(avoid_samples_per_segment),
            avoid_softmin_tau=float(avoid_softmin_tau),
            robust_merge_tau=float(avoid_merge_tau),
        )

        metrics = eval_stage2_unrolled_refine(
            dataloader=eval_dataloader,
            stl_converter=stl_converter,
            device=device,
            rooms=ROOMS,
            refine_cfg=refine_cfg,
            use_violation_mask=bool(refine_use_violation_mask),
            local_edit_top_k=int(local_edit_top_k),
            local_edit_window=int(local_edit_window),
            local_edit_num_steps=int(local_edit_num_steps),
            depth_bins=[0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
            limit_batches=int(refine_eval_limit_batches),
        )

        metrics_path = os.path.join(output_dir, "stage2_unrolled_refine_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "stage2_mode": "unrolled_refine",
                    "refine_cfg": {
                        "steps": refine_cfg.steps,
                        "lr": refine_cfg.lr,
                        "num_time_samples": refine_cfg.num_time_samples,
                        "grad_clip": refine_cfg.grad_clip,
                        "grad_normalize": refine_cfg.grad_normalize,
                        "stay_close_weight": refine_cfg.stay_close_weight,
                    },
                    "metrics": metrics,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        log_print(config_log_path, f"[Stage2 UnrolledRefine] metrics saved: {metrics_path}")

    torch.cuda.empty_cache()
    gc.collect()


# =============================================================================
# 7. CLI
# =============================================================================


def _build_argparser():
    import argparse

    p = argparse.ArgumentParser(
        description="Two-stage pipeline (0314_v15): Stage1 LLM SFT + Stage2 unrolled_refine eval."
    )
    p.add_argument(
        "--model_path",
        type=str,
        default="/home/lijia/code/LLaMA-Factory/models/Qwen/Qwen3-1.7B",
    )
    p.add_argument(
        "--data_path",
        type=str,
        default="/home/lijia/code/1208_CLHS/output_6_sft_122417/5-6_positive_v2.json",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="/home/lijia/code/1208_CLHS/outputs_new_pipeline_010922_v6",
    )

    p.add_argument("--stage1_epochs", type=int, default=3)
    p.add_argument("--stage2_epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_length", type=int, default=1500)
    p.add_argument("--max_traj_len", type=int, default=30)
    p.add_argument("--target_speed", type=float, default=1.0)

    p.add_argument("--lr_stage1", type=float, default=1e-4)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)

    # -------------------------
    # 数据准备：用 Stage1 批量生成 init_traj_stage1
    # -------------------------
    p.add_argument(
        "--prepare_stage1_init_traj",
        action="store_true",
        default=False,
        help="Only prepare init_traj_stage1 by running Stage1 generation and writing to a new JSON, then exit.",
    )
    p.add_argument(
        "--stage1_ckpt_dir",
        type=str,
        default=None,
        help="Path to Stage1 checkpoint dir (e.g. output_dir/stage1_llm_epoch_3).",
    )
    p.add_argument(
        "--prepared_data_out",
        type=str,
        default=None,
        help="Output JSON path for prepared dataset. Default: <data_path>_with_stage1_init.json",
    )
    p.add_argument(
        "--prepare_limit",
        type=int,
        default=-1,
        help="Limit number of samples to prepare (for debugging). -1 means all.",
    )
    p.add_argument(
        "--from_sample",
        type=int,
        default=0,
        help="Start sample index (0-based, inclusive) for preparing init_traj_stage1.",
    )
    p.add_argument(
        "--end_sample",
        type=int,
        default=-1,
        help="End sample index (0-based, inclusive). -1 means last sample.",
    )
    p.add_argument("--gen_max_new_tokens", type=int, default=512)
    p.add_argument("--gen_temperature", type=float, default=0.0)
    p.add_argument("--gen_top_p", type=float, default=0.95)
    p.add_argument(
        "--save_every",
        type=int,
        default=5,
        help="During --prepare_stage1_init_traj, save JSON to --prepared_data_out every N processed samples (default: 5).",
    )

    p.add_argument("--use_lora", action="store_true", default=True)
    p.add_argument("--no_lora", action="store_false", dest="use_lora")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--lora_target_modules",
        type=str,
        nargs="+",
        default=None,
        help="Target module names for LoRA.",
    )
    p.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        default=True,
        help="Enable gradient checkpointing for LLM.",
    )

    p.add_argument("--refine_steps", type=int, default=16)
    p.add_argument("--refine_lr", type=float, default=0.7)
    p.add_argument("--refine_num_time_samples", type=int, default=40)
    p.add_argument("--refine_grad_clip", type=float, default=5.0)
    p.add_argument("--refine_grad_normalize", action="store_true", default=True)
    p.add_argument("--no_refine_grad_normalize", action="store_false", dest="refine_grad_normalize")
    p.add_argument("--refine_stay_close_weight", type=float, default=0.05)

    # always-avoid: segment dense sampling + softmin
    p.add_argument("--avoid_samples_per_segment", type=int, default=8)
    p.add_argument("--avoid_softmin_tau", type=float, default=0.05)
    p.add_argument("--avoid_merge_tau", type=float, default=0.05)
    p.add_argument("--local_edit_top_k", type=int, default=6)
    p.add_argument("--local_edit_window", type=int, default=1)
    p.add_argument("--local_edit_num_steps", type=int, default=40)
    p.add_argument(
        "--refine_use_violation_mask",
        action="store_true",
        default=True,
        help="Use violation localization mask during unrolled refinement.",
    )
    p.add_argument(
        "--no_refine_use_violation_mask",
        action="store_false",
        dest="refine_use_violation_mask",
    )
    p.add_argument(
        "--refine_eval_limit_batches",
        type=int,
        default=-1,
        help="For quick debug: limit eval batches during unrolled refinement (-1 means no limit).",
    )

    return p


def _sanitize_argv(argv: List[str]) -> List[str]:
    """Sanitize CLI argv tokens.

    终端里从网页/文档复制命令时，容易混入 NBSP(\u00A0)、全角空格(\u3000)、零宽空格(\u200B)、BOM(\ufeff) 等。
    这些字符会导致 argparse 报 `unrecognized arguments:`（有时显示为空）。

    这里做两件事：
    1) 统一替换/移除不可见字符；
    2) 如果某个 token 内部包含空白（比如 '--prepare_limit\u00A02'），则 split 成多个 token。
    """

    cleaned: List[str] = []
    for arg in argv:
        if arg is None:
            continue

        # Normalize common invisible / non-standard whitespace.
        a = str(arg)
        a = a.replace("\ufeff", "")  # BOM
        a = a.replace("\u200b", "")  # zero-width space
        a = a.replace("\r", "")
        a = a.replace("\u00a0", " ")  # NBSP
        a = a.replace("\u3000", " ")  # full-width space

        a = a.strip()
        if not a:
            continue

        # If the shell passed a token containing whitespace, split it.
        if any(ch.isspace() for ch in a):
            parts = a.split()
            cleaned.extend(parts)
        else:
            cleaned.append(a)

    return cleaned


def _load_stage1_llm_for_generation(
    base_model_path: str,
    stage1_ckpt_dir: str,
    device: torch.device,
):
    """加载 Stage1 模型用于生成。

    - 若 stage1_ckpt_dir 是 LoRA adapter（含 adapter_config.json），则 base + adapter 组合。
    - 否则认为 stage1_ckpt_dir 是完整模型权重目录。
    """

    adapter_cfg = os.path.join(stage1_ckpt_dir, "adapter_config.json")
    if os.path.exists(adapter_cfg):
        base = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if (device.type == "cuda") else torch.float32,
        )
        model = PeftModel.from_pretrained(base, stage1_ckpt_dir)
        try:
            model = model.merge_and_unload()
        except Exception:
            pass
    else:
        model = AutoModelForCausalLM.from_pretrained(
            stage1_ckpt_dir,
            trust_remote_code=True,
            torch_dtype=torch.float16 if (device.type == "cuda") else torch.float32,
        )

    model.eval()
    model.to(device)
    return model


def _prepare_stage1_init_traj_json(
    model_path: str,
    stage1_ckpt_dir: str,
    data_in_path: str,
    data_out_path: str,
    tokenizer,
    max_traj_len: int,
    target_speed: float = 1.0,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95,
    limit: int = -1,
    from_sample: int = 0,
    end_sample: int = -1,
    save_every: int = 5,
):
    """对每条 instruction 跑 Stage1 生成，解析 target 并按固定速度赋时后写回字段。

    写回字段：
    - init_traj_stage1: 从 Stage1 生成的 <result> target 赋时后的轨迹（重采样到固定长度）。
    - stage1_result_text: Stage1 生成文本中 <result> 内部内容（字符串或 None）。
    - stage1_assistant_text: Stage1 完整生成的 assistant 文本（包含 reasoning+result 等），用于 Stage2 训练对齐推理分布。
    """

    def _atomic_write_json(obj, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

    with open(data_in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("data_in_path JSON 必须是 list[dict] 格式")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_stage1_llm_for_generation(
        base_model_path=model_path,
        stage1_ckpt_dir=stage1_ckpt_dir,
        device=device,
    )

    n = len(data)

    start_idx = int(from_sample) if from_sample is not None else 0
    start_idx = max(0, start_idx)

    if end_sample is None or int(end_sample) < 0:
        end_exclusive = n
    else:
        # end_sample is inclusive by CLI design
        end_exclusive = min(n, int(end_sample) + 1)

    if start_idx >= end_exclusive:
        raise ValueError(
            f"Invalid range: from_sample={from_sample} must be <= end_sample={end_sample} (and within [0, {n-1}])."
        )

    if limit is not None and int(limit) >= 0:
        end_exclusive = min(end_exclusive, start_idx + int(limit))

    total = max(0, end_exclusive - start_idx)
    ok = 0
    fail = 0

    if total == 0:
        print("Nothing to do: selected range is empty.")
        _atomic_write_json(data, data_out_path)
        return

    save_every_eff = int(save_every) if save_every is not None else 0
    if save_every_eff < 0:
        save_every_eff = 0

    processed = 0

    for i in tqdm(range(start_idx, end_exclusive), desc="Preparing init_traj_stage1"):
        item = data[i]
        instruction_raw = item.get("instruction", "")
        if not isinstance(instruction_raw, str):
            instruction_raw = str(instruction_raw)

        prompt = PROMPT_TEMPLATE.format(instruction=instruction_raw)
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        do_sample = bool(temperature is not None and float(temperature) > 1e-6)
        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "temperature": float(temperature) if do_sample else None,
            "top_p": float(top_p) if do_sample else None,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        }
        gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )

        gen_text = tokenizer.decode(
            out[0][input_ids.shape[1] :], skip_special_tokens=True
        )
        # 保存完整生成（assistant 侧），用于 Stage2 训练时复现推理分布。
        item["stage1_assistant_text"] = gen_text.strip()

        result_text = RobotTrajectoryDataset._extract_result_content(gen_text)

        init_traj_list: List[List[float]] = []
        if result_text is not None:
            targets = RobotTrajectoryDataset._parse_targets_from_result_text(result_text)
            stl_json = _clean_stl_json(item.get("stl_json", {}))

            init_pos = [1.0, 3.0]
            pwl_raw = item.get("pwl")
            if isinstance(pwl_raw, list) and len(pwl_raw) > 0 and isinstance(pwl_raw[0], list) and len(pwl_raw[0]) >= 2:
                try:
                    init_pos = [float(pwl_raw[0][0]), float(pwl_raw[0][1])]
                except Exception:
                    init_pos = [1.0, 3.0]

            init_traj_list = assign_time_to_targets_fixed_speed(
                targets_xy=targets,
                stl_json=stl_json,
                fixed_speed=float(target_speed),
                initial_pos=init_pos,
            )

            if len(init_traj_list) == 0:
                init_traj_list = RobotTrajectoryDataset._parse_trajectory_from_result_text(result_text)

        if len(init_traj_list) == 0:
            fail += 1
            # 兜底：若生成失败，仍写入空列表，让 Dataset 回退到 pwl/gt
            item["init_traj_stage1"] = []
        else:
            ok += 1
            init_traj_tensor = RobotTrajectoryDataset._resample_pwl_to_fixed_len(
                init_traj_list, target_len=max_traj_len
            )
            item["init_traj_stage1"] = init_traj_tensor.tolist()

        # 额外写回可读字段，方便排查/训练（不影响旧逻辑）
        item["stage1_result_text"] = result_text

        processed += 1

        # Periodic checkpoint save: avoid losing progress on long runs.
        if save_every_eff > 0 and (processed % save_every_eff == 0):
            _atomic_write_json(data, data_out_path)
            print(
                f"[checkpoint] saved after {processed}/{total} samples "
                f"(last_idx={i}) -> {data_out_path}"
            )

    _atomic_write_json(data, data_out_path)

    print(
        f"init_traj_stage1 parse ok={ok}, fail={fail}, total={total}, "
        f"range=[{start_idx}, {end_exclusive - 1}]"
    )


if __name__ == "__main__":
    args = _build_argparser().parse_args(args=_sanitize_argv(sys.argv[1:]))

    train_two_stage(
        model_path=args.model_path,
        data_path=args.data_path,
        output_dir=args.output_dir,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_traj_len=args.max_traj_len,
        target_speed=args.target_speed,
        lr_stage1=args.lr_stage1,
        seed=args.seed,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        gradient_checkpointing=args.gradient_checkpointing,
        num_workers=args.num_workers,

        prepare_stage1_init_traj=args.prepare_stage1_init_traj,
        stage1_ckpt_dir=args.stage1_ckpt_dir,
        prepared_data_out=args.prepared_data_out,
        prepare_limit=args.prepare_limit,
        gen_max_new_tokens=args.gen_max_new_tokens,
        gen_temperature=args.gen_temperature,
        gen_top_p=args.gen_top_p,
        from_sample=args.from_sample,
        end_sample=args.end_sample,
        save_every=args.save_every,

        refine_steps=args.refine_steps,
        refine_lr=args.refine_lr,
        refine_num_time_samples=args.refine_num_time_samples,
        refine_grad_clip=args.refine_grad_clip,
        refine_grad_normalize=bool(args.refine_grad_normalize),
        refine_stay_close_weight=args.refine_stay_close_weight,
        avoid_samples_per_segment=args.avoid_samples_per_segment,
        avoid_softmin_tau=args.avoid_softmin_tau,
        avoid_merge_tau=args.avoid_merge_tau,
        local_edit_top_k=args.local_edit_top_k,
        local_edit_window=args.local_edit_window,
        local_edit_num_steps=args.local_edit_num_steps,
        refine_use_violation_mask=bool(args.refine_use_violation_mask),
        refine_eval_limit_batches=args.refine_eval_limit_batches,
    )
