"""Complete v0.2 Loss Suite: Split+Composite Log-Charbonnier, Silhouette Spatial Gradient,
Ground-Truth Temporal Derivative Loss, and Tile-Wise Linear-HDR Energy Conservation."""

import torch
import torch.nn.functional as F

from reconstructor import warp_bilinear_px_delta


def charbonnier(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = a - b
    return torch.sqrt(diff * diff + eps * eps) - eps


def log_hdr_exp(x: torch.Tensor, exp_s: float) -> torch.Tensor:
    return torch.log1p(x.clamp_min(0.0) * exp_s)


def spatial_grad(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = img[:, :, :, 1:] - img[:, :, :, :-1]
    dy = img[:, :, 1:, :] - img[:, :, :-1, :]
    return dx, dy


def compute_clip_frame_losses(
    pred_diff: torch.Tensor,
    pred_spec: torch.Tensor,
    pred_comp: torch.Tensor,
    ref_diff: torch.Tensor,
    ref_spec: torch.Tensor,
    ref_comp: torch.Tensor,
    prev_pred_comp: torch.Tensor | None,
    prev_ref_comp: torch.Tensor | None,
    mv_backward: torch.Tensor,
    depth_linear: torch.Tensor,
    entity_id: torch.Tensor,
    valid_mask: torch.Tensor,
    exp_s: float,
    halo_margin: int = 8,
    prev_pred_spec: torch.Tensor | None = None,
    prev_ref_spec: torch.Tensor | None = None,
    mv_virtual_spec_conf: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluates all 4 loss terms over the interior region excluding border halo."""
    m = halo_margin
    sl = (slice(None), slice(None), slice(m, -m), slice(m, -m)) if m > 0 else (slice(None),) * 4

    lp_d = log_hdr_exp(pred_diff, exp_s)
    lp_s = log_hdr_exp(pred_spec, exp_s)
    lp_c = log_hdr_exp(pred_comp, exp_s)
    lr_d = log_hdr_exp(ref_diff, exp_s)
    lr_s = log_hdr_exp(ref_spec, exp_s)
    lr_c = log_hdr_exp(ref_comp, exp_s)

    if mv_virtual_spec_conf is not None:
        c_sp = mv_virtual_spec_conf[:, 2:3]
        spec_w = 1.0 + 2.5 * c_sp
    else:
        c_sp = None
        spec_w = 1.0

    # 1. Split-Lobe + Composite Log-Charbonnier
    l_rec = (
        charbonnier(lp_d[sl], lr_d[sl]).mean()
        + (spec_w[sl] * charbonnier(lp_s[sl], lr_s[sl]) if isinstance(spec_w, torch.Tensor) else charbonnier(lp_s[sl], lr_s[sl])).mean()
        + 1.5 * charbonnier(lp_c[sl], lr_c[sl]).mean()
    )

    # 2. Silhouette-Weighted Multi-Scale Spatial Gradient Loss
    dz_x = (depth_linear[:, :, :, 1:] - depth_linear[:, :, :, :-1]).abs()
    dz_y = (depth_linear[:, :, 1:, :] - depth_linear[:, :, :-1, :]).abs()
    id_x = (entity_id[:, :, :, 1:] != entity_id[:, :, :, :-1]).float()
    id_y = (entity_id[:, :, 1:, :] != entity_id[:, :, :-1, :]).float()
    w_x = 1.0 + 2.0 * torch.clamp(id_x + (dz_x > 0.08).float(), 0.0, 1.0)
    w_y = 1.0 + 2.0 * torch.clamp(id_y + (dz_y > 0.08).float(), 0.0, 1.0)

    px, py = spatial_grad(lp_c)
    rx, ry = spatial_grad(lr_c)
    l_grad = (w_x * charbonnier(px, rx)).mean() + (w_y * charbonnier(py, ry)).mean()

    # 3. Ground-Truth Temporal Derivative Loss (anti-smearing!) + Specular Virtual-MV term
    if prev_pred_comp is not None and prev_ref_comp is not None:
        prev_lp = log_hdr_exp(prev_pred_comp, exp_s)
        prev_lr = log_hdr_exp(prev_ref_comp, exp_s)
        w_pred = warp_bilinear_px_delta(prev_lp, mv_backward)
        w_ref = warp_bilinear_px_delta(prev_lr, mv_backward)
        dt_pred = lp_c - w_pred
        dt_ref = lr_c - w_ref
        l_temp = (valid_mask[sl] * (dt_pred[sl] - dt_ref[sl]).abs()).mean()

        if prev_pred_spec is not None and prev_ref_spec is not None and mv_virtual_spec_conf is not None:
            mv_spec_eff = mv_backward + (mv_virtual_spec_conf[:, 0:2] - mv_backward) * c_sp
            w_ps = warp_bilinear_px_delta(log_hdr_exp(prev_pred_spec, exp_s), mv_spec_eff)
            w_rs = warp_bilinear_px_delta(log_hdr_exp(prev_ref_spec, exp_s), mv_spec_eff)
            temp_sw = valid_mask * (0.2 + 2.0 * c_sp)
            l_temp = l_temp + (temp_sw[sl] * ((lp_s - w_ps)[sl] - (lr_s - w_rs)[sl]).abs()).mean()
    else:
        l_temp = torch.zeros((), device=pred_comp.device)

    # 4. Tile-Wise + Symmetric Split-Lobe Linear-HDR Energy Conservation Regularizer
    tile_pred = F.avg_pool2d((pred_comp * exp_s).clamp_min(0.0)[sl], kernel_size=16, stride=16)
    tile_ref = F.avg_pool2d((ref_comp * exp_s).clamp_min(0.0)[sl], kernel_size=16, stride=16)
    diff_pred_m = (pred_diff * exp_s).clamp_min(0.0)[sl].mean()
    diff_ref_m = (ref_diff * exp_s).clamp_min(0.0)[sl].mean()
    spec_pred_m = (pred_spec * exp_s).clamp_min(0.0)[sl].mean()
    spec_ref_m = (ref_spec * exp_s).clamp_min(0.0)[sl].mean()
    l_energy = (
        ((tile_pred - tile_ref).abs() / (tile_ref + 0.05)).mean()
        + 8.0 * ((tile_pred.mean() - tile_ref.mean()).abs() / (tile_ref.mean() + 0.05))
        + 4.5 * ((diff_pred_m - diff_ref_m).abs() / (diff_ref_m + 0.03))
        + 4.5 * ((spec_pred_m - spec_ref_m).abs() / (spec_ref_m + 0.03))
    )

    total = l_rec + 0.5 * l_grad + 0.8 * l_temp + 0.95 * l_energy
    return {
        "total": total,
        "rec": l_rec,
        "grad": l_grad,
        "temp": l_temp,
        "energy": l_energy,
    }
