import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x


def _load_module_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _derive_stream_jsonl_path(out_path: str) -> str:
    base, ext = os.path.splitext(out_path)
    if ext.lower() != ".json":
        return out_path + ".jsonl"
    return base + ".jsonl"


def _safe_float(x: Any) -> Optional[float]:
    try:
        if isinstance(x, bool):
            return None
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None


def _is_xy_list(x: Any) -> bool:
    return (
        isinstance(x, list)
        and len(x) >= 2
        and all(isinstance(p, list) and len(p) >= 2 for p in x)
    )


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not (
        isinstance(x, float) and (math.isnan(x) or math.isinf(x))
    )


def _build_selected_indices_by_pd(
    recs: List[Any],
    pd_gt: float,
    idx_field: str = "idx",
    pd_field: str = "penetration_depth",
) -> List[int]:
    out: List[int] = []
    for i, r in enumerate(recs):
        if not isinstance(r, dict):
            continue
        idx = r.get(idx_field, i)
        if not isinstance(idx, int):
            continue
        pd = r.get(pd_field)
        if _is_num(pd) and float(pd) > float(pd_gt):
            out.append(int(idx))
    out = sorted(set(out))
    return out


def _extract_initial_pos(stl_json: Dict[str, Any], default_pos: List[float]) -> List[float]:
    try:
        ic = stl_json.get("initial_condition")
        if isinstance(ic, dict):
            pos = ic.get("position")
            if isinstance(pos, list) and len(pos) >= 2:
                return [float(pos[0]), float(pos[1])]
    except Exception:
        pass
    return [float(default_pos[0]), float(default_pos[1])]


def _maybe_seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _perturb_traj_xy(
    traj: List[List[float]],
    sigma: float,
    step_mask: Optional[torch.Tensor],
    clamp_lo: float = 0.0,
    clamp_hi: float = 10.0,
) -> List[List[float]]:
    if not (isinstance(traj, list) and len(traj) >= 2):
        return traj

    arr = np.asarray(traj, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return traj

    T = int(arr.shape[0])
    upd = np.ones((T,), dtype=np.bool_)
    upd[0] = False
    if step_mask is not None:
        try:
            m = step_mask.detach().cpu().numpy().astype(np.bool_).reshape(-1)
            if m.shape[0] == T:
                upd = m
                upd[0] = False
        except Exception:
            pass

    noise = np.random.randn(T, 2).astype(np.float32) * float(sigma)
    noise[~upd] = 0.0
    arr[:, 0:2] = np.clip(arr[:, 0:2] + noise, clamp_lo, clamp_hi)
    return arr[:, :3].astype(np.float32).tolist()


def _get_total_time_bound(stl_json: Dict[str, Any]) -> Optional[float]:
    tb = stl_json.get("time_bounds") if isinstance(stl_json, dict) else None
    if isinstance(tb, dict):
        total = tb.get("total")
        try:
            if total is not None:
                return float(total)
        except Exception:
            return None
    return None


def _point_in_room_xy(x: float, y: float, room_bounds: Tuple[float, float, float, float]) -> bool:
    try:
        x_min, x_max, y_min, y_max = room_bounds
        return (x >= x_min) and (x <= x_max) and (y >= y_min) and (y <= y_max)
    except Exception:
        return False


def _extract_sequence_deadlines(stl_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(stl_json, dict):
        return out
    tcs = stl_json.get("temporal_constraints")
    if not isinstance(tcs, list):
        return out

    for c in tcs:
        if not isinstance(c, dict) or c.get("type") != "sequence":
            continue
        tasks = c.get("tasks")
        if not isinstance(tasks, list):
            continue

        for task in tasks:
            if not isinstance(task, dict):
                continue
            tb = task.get("time_bound")
            if tb is None or isinstance(tb, list):
                continue

            room = None
            for k in ["target", "room", "area", "location", "nearest_room"]:
                if task.get(k) is not None:
                    room = task.get(k)
                    break
            if room is None:
                continue

            try:
                out.append({"room": str(room), "deadline": float(tb)})
            except Exception:
                continue
    return out


def time_only_retime_trajectory(
    traj: List[List[float]],
    stl_json: Dict[str, Any],
    rooms: Dict[str, Tuple[float, float, float, float]],
) -> Optional[List[List[float]]]:
    # Only retime t: first satisfy per-task sequence deadlines, then total bound.
    if not traj or len(traj) < 2:
        return None
    if not isinstance(rooms, dict) or len(rooms) == 0:
        return None

    xs = [float(p[0]) for p in traj]
    ys = [float(p[1]) for p in traj]
    ts = [float(p[2]) for p in traj]

    ts = [max(0.0, t) for t in ts]
    for i in range(1, len(ts)):
        if ts[i] < ts[i - 1]:
            ts[i] = ts[i - 1]

    changed = False
    deadlines = _extract_sequence_deadlines(stl_json)
    for d in deadlines:
        room = d.get("room")
        deadline = d.get("deadline")
        if room not in rooms or deadline is None:
            continue

        first_idx = None
        for i in range(len(xs)):
            if _point_in_room_xy(xs[i], ys[i], rooms[str(room)]):
                first_idx = i
                break
        if first_idx is None:
            continue

        if ts[first_idx] > float(deadline) and ts[first_idx] > 1e-6:
            scale = float(deadline) / ts[first_idx]
            for i in range(first_idx + 1):
                ts[i] *= scale
            for i in range(1, len(ts)):
                if ts[i] < ts[i - 1]:
                    ts[i] = ts[i - 1]
            changed = True

    total = _get_total_time_bound(stl_json)
    if total is not None and total > 0.0 and ts[-1] > 1e-6:
        scale_all = float(total) / ts[-1]
        ts = [t * scale_all for t in ts]
        for i in range(1, len(ts)):
            if ts[i] < ts[i - 1]:
                ts[i] = ts[i - 1]
        changed = True

    if not changed:
        return None
    return [[xs[i], ys[i], ts[i]] for i in range(len(ts))]


def main():
    ap = argparse.ArgumentParser(
        description="Stage2-only STL refine using existing targets_from_llm (no LLM generation)."
    )
    ap.add_argument("--input_json", type=str, required=True, help="Original dataset JSON (has stl_json).")
    ap.add_argument("--result_json", type=str, required=True, help="Existing inference JSON (has targets_from_llm).")
    ap.add_argument("--output_json", type=str, required=True)

    ap.add_argument(
        "--subset_filter_json",
        type=str,
        default="",
        help="If set, select subset indices from this JSON (expects penetration_depth field).",
    )
    ap.add_argument(
        "--subset_pd_gt",
        type=float,
        default=None,
        help="If set, only run refinement for indices with penetration_depth > this threshold.",
    )
    ap.add_argument(
        "--copy_nonselected_from_json",
        type=str,
        default="",
        help="If set, for non-selected indices copy records from this JSON into final output.",
    )

    ap.add_argument("--start_idx", type=int, default=0)
    ap.add_argument(
        "--max_items",
        type=int,
        default=-1,
        help="If >0, only process at most this many items starting from start_idx.",
    )

    ap.add_argument("--max_traj_len", type=int, default=30)
    ap.add_argument("--target_speed", type=float, default=1.0)

    ap.add_argument("--refine_steps", type=int, default=64)
    ap.add_argument("--refine_lr", type=float, default=0.7)
    ap.add_argument("--refine_num_time_samples", type=int, default=40)
    ap.add_argument("--refine_grad_clip", type=float, default=5.0)
    ap.add_argument("--refine_grad_normalize", action="store_true")
    ap.add_argument("--refine_stay_close_weight", type=float, default=0.01)
    ap.add_argument("--refine_use_violation_mask", action="store_true")
    ap.add_argument("--refine_optimize_t", action="store_true")
    ap.add_argument("--refine_keep_total_bound", action="store_true")

    ap.add_argument("--avoid_samples_per_segment", type=int, default=8)
    ap.add_argument("--avoid_softmin_tau", type=float, default=0.05)
    ap.add_argument("--avoid_merge_tau", type=float, default=0.05)

    ap.add_argument("--violation_num_steps", type=int, default=40)
    ap.add_argument("--violation_top_k", type=int, default=10)
    ap.add_argument("--violation_window", type=int, default=2)

    ap.add_argument("--random_restarts", type=int, default=3, help="Number of noisy restarts (in addition to the unperturbed run).")
    ap.add_argument("--restart_sigma", type=float, default=0.05)

    ap.add_argument(
        "--deep_violation_threshold",
        type=float,
        default=0.2,
        help="If penetration_depth exceeds this, optionally disable mask + larger restart noise.",
    )
    ap.add_argument("--restart_sigma_deep", type=float, default=0.2)
    ap.add_argument("--disable_mask_when_deep", action="store_true")
    ap.add_argument(
        "--deep_refine_stay_close_weight",
        type=float,
        default=0.0,
        help="Override stay_close_weight when penetration_depth is large.",
    )

    ap.add_argument("--force_refine", action="store_true", help="Refine even if robustness_base>=0.")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    _maybe_seed_everything(int(args.seed))

    here = os.path.dirname(os.path.abspath(__file__))
    infer_mod_path = os.path.join(here, "stage-2-infer.py")
    if not os.path.exists(infer_mod_path):
        raise FileNotFoundError(infer_mod_path)

    infer_mod = _load_module_from_path("infer_v14", infer_mod_path)

    # Pull helpers from existing code to keep semantics aligned.
    _clean_stl_json = getattr(infer_mod, "_clean_stl_json")
    assign_time_to_targets_fixed_speed = getattr(infer_mod, "assign_time_to_targets_fixed_speed")
    canonicalize_traj_time = getattr(infer_mod, "canonicalize_traj_time")
    compute_robustness_from_traj = getattr(infer_mod, "compute_robustness_from_traj")
    resample_pwl_to_fixed_len = getattr(infer_mod, "resample_pwl_to_fixed_len")
    penetration_depth_always_avoid = getattr(infer_mod, "penetration_depth_always_avoid")

    DifferentiableSTLConverter = getattr(infer_mod, "DifferentiableSTLConverter")
    UnrolledRefineConfig = getattr(infer_mod, "UnrolledRefineConfig")
    unrolled_refine_trajectory = getattr(infer_mod, "unrolled_refine_trajectory")

    build_violation_step_mask_dense = getattr(infer_mod, "build_violation_step_mask_dense", None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    data_inp = _read_json(args.input_json)
    data_res = _read_json(args.result_json)

    subset_filter_recs: Optional[List[Any]] = None
    if args.subset_filter_json:
        subset_filter_recs = _read_json(args.subset_filter_json)

    copy_nonselected_recs: Optional[List[Any]] = None
    if args.copy_nonselected_from_json:
        copy_nonselected_recs = _read_json(args.copy_nonselected_from_json)

    if not isinstance(data_inp, list) or not isinstance(data_res, list):
        raise ValueError("Both input_json and result_json must be JSON lists.")
    if len(data_inp) != len(data_res):
        print(f"WARN: input_json N={len(data_inp)} != result_json N={len(data_res)}")

    N_full = min(len(data_inp), len(data_res))
    if subset_filter_recs is not None and isinstance(subset_filter_recs, list):
        if len(subset_filter_recs) != N_full:
            print(
                f"WARN: subset_filter_json length={len(subset_filter_recs)} != N_full={N_full}; will still try to use its idx fields."
            )
    if copy_nonselected_recs is not None and isinstance(copy_nonselected_recs, list):
        if len(copy_nonselected_recs) != N_full:
            print(
                f"WARN: copy_nonselected_from_json length={len(copy_nonselected_recs)} != N_full={N_full}; copy may be partial."
            )
    start_idx = max(0, int(args.start_idx))
    if start_idx >= N_full:
        raise ValueError(f"start_idx={start_idx} out of range for N={N_full}")

    if int(args.max_items) > 0:
        N = min(N_full, start_idx + int(args.max_items))
    else:
        N = N_full

    stream_jsonl_path = _derive_stream_jsonl_path(args.output_json)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)

    out_by_idx: List[Optional[Dict[str, Any]]] = [None for _ in range(N_full)]

    # Optionally prefill output with existing full results for non-selected items.
    if copy_nonselected_recs is not None and isinstance(copy_nonselected_recs, list):
        for i in range(min(N_full, len(copy_nonselected_recs))):
            r = copy_nonselected_recs[i]
            if isinstance(r, dict):
                out_by_idx[i] = r
    finished = set()

    if bool(args.resume) and os.path.exists(stream_jsonl_path):
        with open(stream_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                idx = rec.get("idx")
                if isinstance(idx, int) and 0 <= idx < N_full:
                    out_by_idx[idx] = rec
                    finished.add(idx)
        print(f"Resume: loaded {len(finished)} finished records from {stream_jsonl_path}")

    stream_fp = open(stream_jsonl_path, "a", encoding="utf-8")

    def _compute_pd(traj: List[List[float]], stl_json_parsed: Dict[str, Any]) -> Optional[float]:
        try:
            return float(
                penetration_depth_always_avoid(
                    traj=traj,
                    stl_json=stl_json_parsed,
                    rooms=stl_converter.rooms,
                    num_steps=80,
                )
            )
        except Exception:
            return None

    selected_idxs: Optional[List[int]] = None
    if args.subset_pd_gt is not None:
        thr = float(args.subset_pd_gt)
        if subset_filter_recs is None:
            raise ValueError("subset_pd_gt requires --subset_filter_json")
        if not isinstance(subset_filter_recs, list):
            raise ValueError("subset_filter_json must be a JSON list")
        selected_idxs = _build_selected_indices_by_pd(subset_filter_recs, pd_gt=thr)
        # Apply start/max slicing on selected indices for debug runs.
        selected_idxs = [i for i in selected_idxs if i >= start_idx]
        if int(args.max_items) > 0:
            selected_idxs = selected_idxs[: int(args.max_items)]
        print(f"Subset mode: selected {len(selected_idxs)} indices with penetration_depth > {thr}")

    iter_indices: List[int]
    if selected_idxs is not None:
        iter_indices = selected_idxs
    else:
        iter_indices = list(range(start_idx, N))

    progress = tqdm(iter_indices, desc="stage2_only_unrolled_refine")
    for idx in progress:
        if idx in finished:
            continue

        inp = data_inp[idx]
        rec0 = data_res[idx]

        stl_json_raw = inp.get("stl_json") if isinstance(inp, dict) else None
        stl_json_parsed = _clean_stl_json(stl_json_raw)

        initial_pos = _extract_initial_pos(stl_json_parsed, [1.0, 3.0])

        targets_xy = rec0.get("targets_from_llm") if isinstance(rec0, dict) else None
        if not _is_xy_list(targets_xy):
            targets_xy = []

        base_traj: Optional[List[List[float]]] = None
        timed_before_retime: Optional[List[List[float]]] = None
        timed_after_retime: Optional[List[List[float]]] = None
        time_retime_applied = False
        try:
            timed = assign_time_to_targets_fixed_speed(
                targets_xy=targets_xy,
                stl_json=stl_json_parsed,
                fixed_speed=float(args.target_speed),
                initial_pos=initial_pos,
            )
            if isinstance(timed, list) and len(timed) >= 2:
                timed_before_retime = timed
                retimed = time_only_retime_trajectory(timed, stl_json_parsed, stl_converter.rooms)
                if isinstance(retimed, list) and len(retimed) >= 2:
                    timed = retimed
                    timed_after_retime = retimed
                    time_retime_applied = True
                else:
                    timed_after_retime = timed
            if isinstance(timed, list) and len(timed) >= 2:
                base_traj = resample_pwl_to_fixed_len(timed, int(args.max_traj_len))
        except Exception:
            base_traj = None

        if isinstance(base_traj, list) and len(base_traj) >= 2:
            base_traj = canonicalize_traj_time(
                base_traj,
                stl_json_parsed,
                keep_total_bound=bool(args.refine_keep_total_bound),
            )

        robustness_base = None
        if isinstance(base_traj, list) and len(base_traj) >= 2:
            robustness_base = compute_robustness_from_traj(
                base_traj,
                stl_json_parsed,
                stl_converter,
                device,
                num_time_samples=int(args.refine_num_time_samples),
                avoid_samples_per_segment=int(args.avoid_samples_per_segment),
                avoid_softmin_tau=float(args.avoid_softmin_tau),
                merge_tau=float(args.avoid_merge_tau),
            )

        pd = _compute_pd(base_traj, stl_json_parsed) if base_traj is not None else None
        need_correction = (
            bool(args.force_refine)
            or (robustness_base is None)
            or (float(robustness_base) < 0.0)
        )

        corrected_traj = None
        robustness_corrected = None
        correction_method = "none"
        robustness_each_iter: List[Optional[float]] = []

        # Build mask once (from base) unless overridden.
        step_mask = None
        if (
            bool(args.refine_use_violation_mask)
            and callable(build_violation_step_mask_dense)
            and isinstance(base_traj, list)
            and len(base_traj) >= 2
        ):
            try:
                traj_t = torch.tensor(base_traj, dtype=torch.float32, device=device)
                m = build_violation_step_mask_dense(
                    traj=traj_t,
                    stl_json=stl_json_parsed,
                    stl_converter=stl_converter,
                    num_steps=int(args.violation_num_steps),
                    top_k=int(args.violation_top_k),
                    window=int(args.violation_window),
                )
                if m is not None:
                    step_mask = m
            except Exception:
                step_mask = None

        if bool(args.disable_mask_when_deep) and (pd is not None) and (pd > float(args.deep_violation_threshold)):
            step_mask = None

        best = {
            "rob": None,
            "traj": None,
            "curve": None,
            "restart_id": None,
        }

        if need_correction and isinstance(base_traj, list) and len(base_traj) >= 2:
            # Decide restart sigma (bigger for deep violations)
            restart_sigma = float(args.restart_sigma)
            if (pd is not None) and (pd > float(args.deep_violation_threshold)):
                restart_sigma = float(args.restart_sigma_deep)

            stay_close_w = float(args.refine_stay_close_weight)
            if (pd is not None) and (pd > float(args.deep_violation_threshold)):
                stay_close_w = float(args.deep_refine_stay_close_weight)

            refine_cfg = UnrolledRefineConfig(
                steps=int(args.refine_steps),
                lr=float(args.refine_lr),
                num_time_samples=int(args.refine_num_time_samples),
                optimize_xy=True,
                optimize_t=bool(args.refine_optimize_t),
                grad_clip=float(args.refine_grad_clip),
                grad_normalize=bool(args.refine_grad_normalize),
                stay_close_weight=float(stay_close_w),
                avoid_samples_per_segment=int(args.avoid_samples_per_segment),
                avoid_softmin_tau=float(args.avoid_softmin_tau),
                robust_merge_tau=float(args.avoid_merge_tau),
                differentiable=False,
            )

            # Prepare candidate initializations: unperturbed + N noisy
            init_trajs: List[Tuple[int, List[List[float]]]] = [(0, base_traj)]
            for r_id in range(1, 1 + max(0, int(args.random_restarts))):
                pert = _perturb_traj_xy(base_traj, sigma=restart_sigma, step_mask=step_mask)
                init_trajs.append((r_id, pert))

            for r_id, init_traj in init_trajs:
                try:
                    kp_init = torch.tensor(init_traj, dtype=torch.float32, device=device).unsqueeze(0)
                    mask_b = step_mask.unsqueeze(0) if step_mask is not None else None

                    kp_final, curve = unrolled_refine_trajectory(
                        kp_init=kp_init,
                        stl_json=stl_json_parsed,
                        stl_converter=stl_converter,
                        cfg=refine_cfg,
                        step_update_mask=mask_b,
                        rooms=stl_converter.rooms,
                    )

                    traj = kp_final.squeeze(0).detach().cpu().tolist()
                    traj = canonicalize_traj_time(
                        traj,
                        stl_json_parsed,
                        keep_total_bound=bool(args.refine_keep_total_bound),
                    )

                    rob = compute_robustness_from_traj(
                        traj,
                        stl_json_parsed,
                        stl_converter,
                        device,
                        num_time_samples=int(args.refine_num_time_samples),
                        avoid_samples_per_segment=int(args.avoid_samples_per_segment),
                        avoid_softmin_tau=float(args.avoid_softmin_tau),
                        merge_tau=float(args.avoid_merge_tau),
                    )

                    brob = _safe_float(rob)
                    if brob is None:
                        continue

                    if best["rob"] is None or brob > float(best["rob"]):
                        best["rob"] = brob
                        best["traj"] = traj
                        best["curve"] = curve
                        best["restart_id"] = r_id

                    # Early stop if already clearly positive.
                    if brob >= 0.0 and (pd is None or pd <= float(args.deep_violation_threshold)):
                        # For non-deep violations, positive is usually good enough.
                        pass
                except Exception:
                    continue

            corrected_traj = best["traj"]
            robustness_corrected = best["rob"]
            robustness_each_iter = best["curve"] or []
            correction_method = f"unrolled_refine_bestof{len(init_trajs)}"

        # Merge output record, preserving original fields for traceability.
        out_rec: Dict[str, Any] = {}
        if isinstance(rec0, dict):
            out_rec.update(rec0)
        out_rec["idx"] = int(idx)
        out_rec["stage1_mode"] = "skip"  # Explicitly: no generation in this script.
        out_rec["stage2_only"] = True
        out_rec["stage2_mode"] = "unrolled_refine"

        out_rec["base_traj"] = base_traj
        out_rec["timed_traj_before_retime"] = timed_before_retime
        out_rec["timed_traj_after_retime"] = timed_after_retime
        out_rec["time_only_retime_applied"] = bool(time_retime_applied)
        out_rec["robustness_base"] = robustness_base
        out_rec["need_correction"] = bool(need_correction)
        out_rec["corrected_traj"] = corrected_traj
        out_rec["robustness_corrected"] = robustness_corrected
        out_rec["correction_method"] = correction_method
        out_rec["robustness_each_iter"] = robustness_each_iter
        out_rec["penetration_depth"] = pd

        out_rec["stage2_params"] = {
            "refine_steps": int(args.refine_steps),
            "refine_lr": float(args.refine_lr),
            "refine_num_time_samples": int(args.refine_num_time_samples),
            "refine_grad_clip": float(args.refine_grad_clip),
            "refine_grad_normalize": bool(args.refine_grad_normalize),
            "refine_stay_close_weight": float(args.refine_stay_close_weight),
            "refine_use_violation_mask": bool(args.refine_use_violation_mask),
            "refine_optimize_t": bool(args.refine_optimize_t),
            "refine_keep_total_bound": bool(args.refine_keep_total_bound),
            "violation_num_steps": int(args.violation_num_steps),
            "violation_top_k": int(args.violation_top_k),
            "violation_window": int(args.violation_window),
            "random_restarts": int(args.random_restarts),
            "restart_sigma": float(args.restart_sigma),
            "deep_violation_threshold": float(args.deep_violation_threshold),
            "restart_sigma_deep": float(args.restart_sigma_deep),
            "disable_mask_when_deep": bool(args.disable_mask_when_deep),
            "deep_refine_stay_close_weight": float(args.deep_refine_stay_close_weight),
            "seed": int(args.seed),
        }

        out_by_idx[idx] = out_rec
        stream_fp.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
        stream_fp.flush()

        # Update progress bar
        fr = _safe_float(out_rec.get("robustness_corrected"))
        if hasattr(progress, "set_postfix"):
            progress.set_postfix({
                "rb": None if robustness_base is None else round(float(robustness_base), 3),
                "rc": None if fr is None else round(float(fr), 3),
                "pd": None if pd is None else round(float(pd), 3),
            })

    stream_fp.close()

    # Finalize list output
    out_list: List[Dict[str, Any]] = []
    missing = 0
    for i in range(N_full):
        if out_by_idx[i] is None:
            missing += 1
            # Fill a minimal placeholder to keep length aligned.
            out_list.append({"idx": i, "stage2_only": True, "error": "missing"})
        else:
            out_list.append(out_by_idx[i])

    if missing:
        print(f"WARN: {missing} missing records in final JSON (check stream jsonl).")

    _write_json(args.output_json, out_list)
    print(f"Wrote: {args.output_json}")
    print(f"Stream: {stream_jsonl_path}")


if __name__ == "__main__":
    main()
