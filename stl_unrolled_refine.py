from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


# NOTE:
# This file provides a paper-style "unrolled" refinement layer: perform a few steps
# of gradient ascent on differentiable STL robustness.
# It is intentionally self-contained so both training/inference scripts can import it.


def _softmin(values: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Smooth approximation of min(values).

    softmin_tau(x) = -tau * logsumexp(-x/tau)
    tau can be a python float or a torch scalar.
    """

    if not torch.is_tensor(values):
        raise TypeError("values must be a torch.Tensor")
    if values.numel() == 0:
        return torch.tensor(0.0, device=values.device, dtype=values.dtype)

    if not torch.is_tensor(tau):
        tau_t = torch.tensor(float(tau), device=values.device, dtype=values.dtype)
    else:
        tau_t = tau.to(device=values.device, dtype=values.dtype)

    # Keep tau strictly positive with non-zero gradient everywhere.
    # (Hard clamp can create a dead-zone when tau hits the boundary.)
    tau_t = torch.nan_to_num(tau_t, nan=1e-2, posinf=1e-2, neginf=1e-2)
    tau_t = F.softplus(tau_t) + 1e-6
    return -tau_t * torch.logsumexp(-values / tau_t, dim=0)


def differentiable_interpolate(keypoints: torch.Tensor, t_query: torch.Tensor) -> torch.Tensor:
    """Differentiable linear interpolation.

    keypoints: [B, N, 3] with columns (x, y, t)
    t_query:   [M] or [B, M]

    Returns: [B, M, 2] (x,y) at query times.
    """

    B, N, _ = keypoints.shape

    t = keypoints[:, :, 2]
    sorted_indices = torch.argsort(t, dim=1)
    gather_indices = sorted_indices.unsqueeze(-1).expand(-1, -1, 3)
    keypoints_sorted = torch.gather(keypoints, 1, gather_indices)

    x = keypoints_sorted[:, :, 0]
    y = keypoints_sorted[:, :, 1]
    # Make boundary contiguous for torch.searchsorted performance.
    t = keypoints_sorted[:, :, 2].contiguous()

    if t_query.dim() == 1:
        t_query = t_query.unsqueeze(0).expand(B, -1)

    # searchsorted expects sorted t
    indices = torch.searchsorted(t, t_query, right=True) - 1
    indices = indices.clamp(0, N - 2)

    def _gather_val(input_tensor: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return torch.gather(input_tensor, 1, idx)

    t0 = _gather_val(t, indices)
    t1 = _gather_val(t, indices + 1)
    x0 = _gather_val(x, indices)
    x1 = _gather_val(x, indices + 1)
    y0 = _gather_val(y, indices)
    y1 = _gather_val(y, indices + 1)

    dt = t1 - t0
    eps = 1e-8
    dt = torch.where(dt.abs() < eps, torch.ones_like(dt) * eps, dt)
    w = ((t_query - t0) / dt).clamp(0.0, 1.0)

    x_interp = x0 + w * (x1 - x0)
    y_interp = y0 + w * (y1 - y0)

    return torch.stack([x_interp, y_interp], dim=-1)


def _extract_global_rooms_by_type(stl_json: Dict, types: Sequence[str]) -> List[str]:
    if not isinstance(stl_json, dict):
        return []
    gcs = stl_json.get("global_constraints")
    if not isinstance(gcs, list):
        return []

    want = {str(t).strip() for t in (types or [])}
    out: List[str] = []

    for c in gcs:
        if not isinstance(c, dict):
            continue
        ctype = (c.get("type") or "").strip()
        if ctype not in want:
            continue

        cond = c.get("condition") if isinstance(c.get("condition"), dict) else None
        room = None
        for k in ["target", "room", "area", "location", "nearest_room"]:
            if room is None and isinstance(cond, dict) and cond.get(k) is not None:
                room = cond.get(k)
            if room is None and c.get(k) is not None:
                room = c.get(k)
        if room is None:
            continue
        out.append(str(room))

    return out


def _room_signed_distance_xy(x: torch.Tensor, y: torch.Tensor, room_bounds) -> torch.Tensor:
    """Signed distance to axis-aligned rectangle boundary.

    Positive => inside; negative => outside.
    sd = min(x-x_min, x_max-x, y-y_min, y_max-y)
    """

    try:
        x_min, x_max, y_min, y_max = room_bounds
        dx_min = x - float(x_min)
        dx_max = float(x_max) - x
        dy_min = y - float(y_min)
        dy_max = float(y_max) - y
        return torch.min(torch.min(dx_min, dx_max), torch.min(dy_min, dy_max))
    except Exception:
        return torch.zeros_like(x)


def _always_avoid_softmin_from_kp_segments(
    kp: torch.Tensor,
    stl_json: Dict,
    rooms: Dict,
    samples_per_segment: int = 8,
    tau: Union[float, torch.Tensor] = 0.05,
) -> Optional[torch.Tensor]:
    """Differentiable robustness for always-avoid via per-segment dense sampling + softmin.

    We define predicate for avoiding a room as v = -sd(x,y) where sd>0 means inside.
    For always-avoid, robustness is min_t v(t). We approximate this min with softmin.

    kp: [1, T, 3]
    returns: torch scalar robustness (higher is better), or None if no avoid constraints.
    """

    if kp.ndim != 3 or kp.shape[0] != 1 or kp.shape[2] != 3 or kp.shape[1] < 2:
        return None
    if not isinstance(stl_json, dict) or not isinstance(rooms, dict) or len(rooms) == 0:
        return None

    avoid_rooms = _extract_global_rooms_by_type(
        stl_json,
        ["always_avoid", "avoid", "stay_out", "always_not_enter"],
    )
    avoid_rooms = [r for r in avoid_rooms if r in rooms]
    if len(avoid_rooms) == 0:
        return None

    K = max(2, int(samples_per_segment))
    s = torch.linspace(0.0, 1.0, K, device=kp.device, dtype=kp.dtype).view(1, K, 1)  # [1,K,1]

    pts_all: List[torch.Tensor] = []
    xy = kp[:, :, :2]  # [1,T,2]
    for j in range(int(kp.shape[1]) - 1):
        p0 = xy[:, j : j + 1, :]  # [1,1,2]
        p1 = xy[:, j + 1 : j + 2, :]  # [1,1,2]
        pts = (1.0 - s) * p0.unsqueeze(1) + s * p1.unsqueeze(1)  # [1,K,1,2]
        pts_all.append(pts.squeeze(2))  # [1,K,2]

    if len(pts_all) == 0:
        return None
    pts_xy = torch.cat(pts_all, dim=1).squeeze(0)  # [S,2]
    x = pts_xy[:, 0]
    y = pts_xy[:, 1]

    # Combine rooms by softmin (conjunction) as well.
    room_robs: List[torch.Tensor] = []
    for r in avoid_rooms:
        sd = _room_signed_distance_xy(x, y, rooms[r])  # [S]
        v = -sd  # outside => positive; inside => negative
        room_robs.append(_softmin(v, tau=tau))
    if len(room_robs) == 1:
        return room_robs[0]
    return _softmin(torch.stack(room_robs, dim=0), tau=tau)


def robustness_with_soft_avoid(
    kp: torch.Tensor,
    stl_json: Dict,
    stl_converter,
    rooms: Optional[Dict] = None,
    num_time_samples: int = 40,
    avoid_samples_per_segment: int = 8,
    avoid_softmin_tau: Union[float, torch.Tensor] = 0.05,
    merge_tau: Union[float, torch.Tensor] = 0.05,
) -> Optional[torch.Tensor]:
    """Differentiable robustness scalar that replaces always-avoid by segment-softmin.

    Returns a torch scalar (higher is better). If both components exist, we combine by
    softmin to approximate conjunction.
    """

    if rooms is None:
        rooms = getattr(stl_converter, "rooms", None)

    if not isinstance(stl_json, dict) or len(stl_json) == 0:
        return None
    if kp.ndim != 3 or kp.shape[0] != 1 or kp.shape[2] != 3:
        return None

    # keep (x,y,t) alignment; only enforce monotonic non-negative t
    t_processed = torch.relu(kp[:, :, 2])
    t_processed = torch.cummax(t_processed, dim=1).values
    kp_proc = torch.cat([kp[:, :, :2], t_processed.unsqueeze(-1)], dim=-1)

    # ---- part A: other STL constraints (excluding always-avoid global) ----
    rob_other: Optional[torch.Tensor] = None

    def _to_scalar_robustness(r: torch.Tensor) -> Optional[torch.Tensor]:
        """Convert robustness output to a scalar.

        Some backends may return a vector/trace. We use the worst-case (min) to obtain
        a single scalar objective with stable gradients.
        """

        if not torch.is_tensor(r):
            return None
        if r.numel() == 0:
            return None
        if torch.isnan(r).any() or torch.isinf(r).any():
            return None
        if r.numel() == 1:
            return r.reshape(())
        return r.reshape(-1).min()

    try:
        t_max = torch.clamp(kp_proc[0, :, 2].max(), min=1.0)
        ns = max(10, int(num_time_samples) if num_time_samples is not None else 40)
        t_query = torch.linspace(0.0, float(t_max.detach().item()), ns, device=kp.device, dtype=kp.dtype)
        actual_dt = float(t_max.detach().item()) / float(max(1, ns - 1))

        try:
            phi = stl_converter.build_stl_formula(
                stl_json,
                dt=actual_dt,
                exclude_global_types={"always_avoid", "avoid", "stay_out", "always_not_enter"},
            )
        except TypeError:
            phi = stl_converter.build_stl_formula(stl_json, dt=actual_dt)

        if phi is not None:
            states = differentiable_interpolate(kp_proc, t_query).squeeze(0)  # [ns,2]
            r = phi.robustness(states)
            rob_other = _to_scalar_robustness(r)
    except Exception:
        rob_other = None

    # ---- part B: always-avoid via segment sampling ----
    rob_avoid = None
    try:
        if isinstance(rooms, dict) and len(rooms) > 0:
            rob_avoid = _always_avoid_softmin_from_kp_segments(
                kp=kp_proc,
                stl_json=stl_json,
                rooms=rooms,
                samples_per_segment=avoid_samples_per_segment,
                tau=avoid_softmin_tau,
            )
            if torch.is_tensor(rob_avoid):
                rob_avoid = _to_scalar_robustness(rob_avoid)
    except Exception:
        rob_avoid = None

    if rob_other is None and rob_avoid is None:
        return None
    if rob_other is None:
        return rob_avoid
    if rob_avoid is None:
        return rob_other

    # Ensure both are scalar tensors before merging.
    rob_other = _to_scalar_robustness(rob_other) if torch.is_tensor(rob_other) else None
    rob_avoid = _to_scalar_robustness(rob_avoid) if torch.is_tensor(rob_avoid) else None
    if rob_other is None and rob_avoid is None:
        return None
    if rob_other is None:
        return rob_avoid
    if rob_avoid is None:
        return rob_other

    return _softmin(torch.stack([rob_other.reshape(()), rob_avoid.reshape(())], dim=0), tau=merge_tau)


@torch.no_grad()
def penetration_depth_always_avoid(
    traj: List[List[float]],
    stl_json: Dict,
    rooms: Dict,
    num_steps: int = 80,
) -> Optional[float]:
    """Compute penetration depth (max inside-distance) for always_avoid constraints.

    Returns None if there is no always_avoid constraint or inputs invalid.
    """

    if not traj or not isinstance(stl_json, dict) or not isinstance(rooms, dict) or len(rooms) == 0:
        return None

    avoid_rooms = _extract_global_rooms_by_type(
        stl_json,
        ["always_avoid", "avoid", "stay_out", "always_not_enter"],
    )
    avoid_rooms = [r for r in avoid_rooms if r in rooms]
    if len(avoid_rooms) == 0:
        return None

    try:
        kp = torch.tensor(traj, dtype=torch.float32)
    except Exception:
        return None
    if kp.ndim != 2 or kp.shape[1] != 3 or kp.shape[0] < 2:
        return None

    order = torch.argsort(kp[:, 2])
    kp = kp[order]

    t_max = float(max(kp[:, 2].max().item(), 1.0))
    ns = max(10, int(num_steps))
    t_query = torch.linspace(0.0, t_max, ns)

    states_xy = differentiable_interpolate(kp.unsqueeze(0), t_query).squeeze(0)  # [ns,2]
    x = states_xy[:, 0]
    y = states_xy[:, 1]

    best = 0.0
    for r in avoid_rooms:
        sd = _room_signed_distance_xy(x, y, rooms[r])
        best = max(best, float(torch.relu(sd).max().item()))

    return float(best)


def _robustness_scalar_from_kp(
    kp: torch.Tensor,
    stl_json: Dict,
    stl_converter,
    num_steps: int = 40,
) -> Optional[torch.Tensor]:
    """Compute differentiable robustness scalar (torch scalar) from keypoints.

    kp: [1, T, 3]
    """

    # Backward compatible wrapper: old behavior == robustness_with_soft_avoid
    return robustness_with_soft_avoid(
        kp=kp,
        stl_json=stl_json,
        stl_converter=stl_converter,
        rooms=getattr(stl_converter, "rooms", None),
        num_time_samples=int(num_steps) if num_steps is not None else 40,
        avoid_samples_per_segment=8,
        avoid_softmin_tau=0.05,
        merge_tau=0.05,
    )


@dataclass
class UnrolledRefineConfig:
    steps: int = 16
    lr: float = 0.5
    num_time_samples: int = 40

    optimize_xy: bool = True
    optimize_t: bool = False

    xy_min: float = 0.0
    xy_max: float = 10.0

    grad_clip: float = 5.0
    grad_normalize: bool = True

    stay_close_weight: float = 0.05

    # always-avoid robustness smoothing (segment dense sampling + softmin)
    avoid_samples_per_segment: int = 8
    avoid_softmin_tau: float = 0.05
    robust_merge_tau: float = 0.05

    # if True, keep graph through unrolled steps (for training hyperparams)
    differentiable: bool = False


def unrolled_refine_trajectory(
    kp_init: torch.Tensor,
    stl_json: Dict,
    stl_converter,
    cfg: UnrolledRefineConfig,
    step_update_mask: Optional[torch.Tensor] = None,
    rooms: Optional[Dict] = None,
    lr_override: Optional[torch.Tensor] = None,
    stay_close_weight_override: Optional[torch.Tensor] = None,
    avoid_softmin_tau_override: Optional[torch.Tensor] = None,
    return_tensor_curve: bool = False,
) -> Tuple[torch.Tensor, List[Optional[float]]]:
    """Unrolled gradient ascent on robustness.

    kp_init: [1, T, 3]
    step_update_mask: [1, T] bool, True means the step can be updated

    Returns: (kp_final, robustness_curve)
    robustness_curve includes initial robustness and then after each step.

    If return_tensor_curve=True, this function returns an extra third value:
    a list of per-step robustness tensors (same length as robustness_curve),
    keeping the computation graph when cfg.differentiable=True.
    """

    if kp_init.ndim != 3 or kp_init.shape[0] != 1 or kp_init.shape[2] != 3:
        if bool(return_tensor_curve):
            return kp_init, [None], [None]
        return kp_init, [None]

    steps = max(0, int(cfg.steps))

    kp0 = kp_init.detach()
    kp_var = kp_init.detach().clone().requires_grad_(True)

    # mask processing
    if step_update_mask is not None:
        m = step_update_mask.to(device=kp_var.device)
        if m.dtype != torch.bool:
            m = m > 0
        # enforce start point frozen
        if m.shape[1] > 0:
            m = m.clone()
            m[:, 0] = False
        step_update_mask = m

    curve: List[Optional[float]] = []

    def _postprocess(kp: torch.Tensor) -> torch.Tensor:
        xy = kp[:, :, :2]
        t = kp[:, :, 2:3]

        xy = xy.clamp(float(cfg.xy_min), float(cfg.xy_max))

        if not cfg.optimize_t:
            t = kp0[:, :, 2:3]
        else:
            t = torch.relu(t)
            t = torch.cummax(t.squeeze(-1), dim=1).values.unsqueeze(-1)

        out = torch.cat([xy, t], dim=-1)
        if out.shape[1] > 0:
            out = out.clone()
            out[:, 0, :2] = kp0[:, 0, :2]
            out[:, 0, 2] = kp0[:, 0, 2]
        return out

    if rooms is None:
        rooms = getattr(stl_converter, "rooms", None)

    curve_tensor: Optional[List[Optional[torch.Tensor]]] = [] if bool(return_tensor_curve) else None

    # record initial
    rob0 = robustness_with_soft_avoid(
        kp=kp_var,
        stl_json=stl_json,
        stl_converter=stl_converter,
        rooms=rooms,
        num_time_samples=cfg.num_time_samples,
        avoid_samples_per_segment=cfg.avoid_samples_per_segment,
        avoid_softmin_tau=(avoid_softmin_tau_override if avoid_softmin_tau_override is not None else cfg.avoid_softmin_tau),
        merge_tau=cfg.robust_merge_tau,
    )
    curve.append(float(rob0.detach().item()) if rob0 is not None else None)
    if curve_tensor is not None:
        curve_tensor.append(rob0 if rob0 is not None else None)

    for _ in range(steps):
        # Sanitize overrides (defensive): keep refinement numerically stable even when
        # predicted hyperparameters go non-finite.
        if avoid_softmin_tau_override is not None:
            try:
                if torch.is_tensor(avoid_softmin_tau_override):
                    avoid_softmin_tau_override = torch.nan_to_num(
                        avoid_softmin_tau_override,
                        nan=float(cfg.avoid_softmin_tau),
                        posinf=float(cfg.avoid_softmin_tau),
                        neginf=float(cfg.avoid_softmin_tau),
                    )
                    avoid_softmin_tau_override = torch.clamp(avoid_softmin_tau_override, min=1e-3, max=1.0)
                else:
                    v = float(avoid_softmin_tau_override)
                    if not math.isfinite(v):
                        v = float(cfg.avoid_softmin_tau)
                    v = max(1e-3, min(1.0, v))
                    avoid_softmin_tau_override = v
            except Exception:
                avoid_softmin_tau_override = float(cfg.avoid_softmin_tau)

        if stay_close_weight_override is not None:
            try:
                if torch.is_tensor(stay_close_weight_override):
                    stay_close_weight_override = torch.nan_to_num(
                        stay_close_weight_override,
                        nan=float(cfg.stay_close_weight),
                        posinf=float(cfg.stay_close_weight),
                        neginf=float(cfg.stay_close_weight),
                    )
                    stay_close_weight_override = torch.clamp(stay_close_weight_override, min=0.0, max=10.0)
                else:
                    v = float(stay_close_weight_override)
                    if not math.isfinite(v):
                        v = float(cfg.stay_close_weight)
                    v = max(0.0, min(10.0, v))
                    stay_close_weight_override = v
            except Exception:
                stay_close_weight_override = float(cfg.stay_close_weight)

        if lr_override is not None:
            try:
                if torch.is_tensor(lr_override):
                    lr_override = torch.nan_to_num(
                        lr_override,
                        nan=float(cfg.lr),
                        posinf=float(cfg.lr),
                        neginf=float(cfg.lr),
                    )
                    lr_override = torch.clamp(lr_override, min=1e-4, max=2.0)
                else:
                    v = float(lr_override)
                    if not math.isfinite(v):
                        v = float(cfg.lr)
                    v = max(1e-4, min(2.0, v))
                    lr_override = v
            except Exception:
                lr_override = float(cfg.lr)

        rob = robustness_with_soft_avoid(
            kp=kp_var,
            stl_json=stl_json,
            stl_converter=stl_converter,
            rooms=rooms,
            num_time_samples=cfg.num_time_samples,
            avoid_samples_per_segment=cfg.avoid_samples_per_segment,
            avoid_softmin_tau=(avoid_softmin_tau_override if avoid_softmin_tau_override is not None else cfg.avoid_softmin_tau),
            merge_tau=cfg.robust_merge_tau,
        )
        if rob is None:
            kp_var = _postprocess(kp_var)
            if not bool(cfg.differentiable):
                kp_var = kp_var.detach().clone().requires_grad_(True)
            curve.append(None)
            if curve_tensor is not None:
                curve_tensor.append(None)
            continue

        # objective: maximize robustness while staying close to initial
        obj = rob
        w_close = stay_close_weight_override if stay_close_weight_override is not None else cfg.stay_close_weight
        if w_close is not None:
            try:
                wv = float(w_close) if not torch.is_tensor(w_close) else None
            except Exception:
                wv = None
            if (wv is None) or (wv > 0.0):
                dxy2 = (kp_var[:, :, :2] - kp0[:, :, :2]).pow(2).mean()
                if torch.is_tensor(w_close):
                    obj = obj - w_close.to(device=kp_var.device, dtype=kp_var.dtype) * dxy2
                else:
                    obj = obj - float(w_close) * dxy2

        grad = torch.autograd.grad(
            obj,
            kp_var,
            retain_graph=bool(cfg.differentiable),
            create_graph=bool(cfg.differentiable),
            allow_unused=True,
        )[0]
        if grad is None:
            kp_var = _postprocess(kp_var)
            if not bool(cfg.differentiable):
                kp_var = kp_var.detach().clone().requires_grad_(True)
            curve.append(float(rob.detach().item()))
            if curve_tensor is not None:
                curve_tensor.append(rob)
            continue

        # apply update controls
        if not cfg.optimize_xy:
            grad = grad.clone()
            grad[:, :, :2] = 0
        if not cfg.optimize_t:
            grad = grad.clone()
            grad[:, :, 2] = 0

        if step_update_mask is not None:
            g = grad
            g = g * step_update_mask.to(dtype=g.dtype).unsqueeze(-1)
            grad = g

        # clip / normalize
        if cfg.grad_clip is not None and float(cfg.grad_clip) > 0:
            gn = grad.pow(2).sum().sqrt().detach()
            clip = float(cfg.grad_clip)
            if float(gn.detach().item()) > clip:
                grad = grad * (clip / (gn + 1e-8))

        if bool(cfg.grad_normalize):
            gn = grad.pow(2).sum().sqrt().detach()
            grad = grad / (gn + 1e-6)

        lr = lr_override if lr_override is not None else cfg.lr
        if torch.is_tensor(lr):
            lr_v = lr.to(device=kp_var.device, dtype=kp_var.dtype)
        else:
            lr_v = torch.tensor(float(lr), device=kp_var.device, dtype=kp_var.dtype)

        # Final scalar safety: clamp to a sane range and keep finite.
        lr_v = torch.nan_to_num(lr_v, nan=float(cfg.lr), posinf=float(cfg.lr), neginf=float(cfg.lr))
        lr_v = torch.clamp(lr_v, min=1e-4, max=2.0)

        kp_next = kp_var + lr_v * grad
        kp_next = _postprocess(kp_next)

        kp_var = kp_next
        if not bool(cfg.differentiable):
            kp_var = kp_var.detach().clone().requires_grad_(True)

        rob_next = robustness_with_soft_avoid(
            kp=kp_var,
            stl_json=stl_json,
            stl_converter=stl_converter,
            rooms=rooms,
            num_time_samples=cfg.num_time_samples,
            avoid_samples_per_segment=cfg.avoid_samples_per_segment,
            avoid_softmin_tau=(avoid_softmin_tau_override if avoid_softmin_tau_override is not None else cfg.avoid_softmin_tau),
            merge_tau=cfg.robust_merge_tau,
        )
        curve.append(float(rob_next.detach().item()) if rob_next is not None else None)
        if curve_tensor is not None:
            curve_tensor.append(rob_next if rob_next is not None else None)

    # IMPORTANT:
    # - When cfg.differentiable=True, keep the computation graph so gradients can flow
    #   back to predicted hyperparameters (lr / stay_close_weight / avoid_softmin_tau).
    # - Otherwise detach to reduce graph/memory.
    kp_out = (kp_var if bool(cfg.differentiable) else kp_var.detach())
    if curve_tensor is not None:
        return kp_out, curve, curve_tensor
    return kp_out, curve
