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


def pu21_encode(x: torch.Tensor, exp_s: float) -> torch.Tensor:
    """Differentiable PU21-style perceptually uniform HDR encoding (normalized for training)."""
    # Map linear HDR exposure-scaled luminance into approximate cd/m^2 range [0.005, 4000]
    lum = (x.clamp_min(0.0) * exp_s * 100.0).clamp_min(1e-5)
    # Compact monotonic rational-power PU21 surrogate (strictly smooth & finite everywhere)
    p = 0.25
    num = torch.pow(lum + 0.015, p) - 0.015 ** p
    den = 1.0 + 0.12 * torch.pow(lum + 0.015, p)
    return num / den


def haar_hf_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """E14: 1-level 2D Haar wavelet high-frequency sub-band loss (LH, HL, HH)."""
    h = (a.shape[2] // 2) * 2
    w = (a.shape[3] // 2) * 2
    if h < 4 or w < 4:
        return torch.zeros((), device=a.device)
    a00 = a[:, :, 0:h:2, 0:w:2]
    a01 = a[:, :, 0:h:2, 1:w:2]
    a10 = a[:, :, 1:h:2, 0:w:2]
    a11 = a[:, :, 1:h:2, 1:w:2]
    b00 = b[:, :, 0:h:2, 0:w:2]
    b01 = b[:, :, 0:h:2, 1:w:2]
    b10 = b[:, :, 1:h:2, 0:w:2]
    b11 = b[:, :, 1:h:2, 1:w:2]

    lh_a, lh_b = 0.5 * ((a00 + a01) - (a10 + a11)), 0.5 * ((b00 + b01) - (b10 + b11))
    hl_a, hl_b = 0.5 * ((a00 + a10) - (a01 + a11)), 0.5 * ((b00 + b10) - (b01 + b11))
    hh_a, hh_b = 0.5 * ((a00 + a11) - (a01 + a10)), 0.5 * ((b00 + b11) - (b01 + b10))
    return (
        charbonnier(lh_a, lh_b).mean()
        + charbonnier(hl_a, hl_b).mean()
        + charbonnier(hh_a, hh_b).mean()
    ) / 3.0


def nonlinear_n2n_loss(
    pred_lin: torch.Tensor,
    ref_lin: torch.Tensor,
    exp_s: float,
    eps: float = 0.02,
) -> torch.Tensor:
    """E02: Nonlinear Noise2Noise (GI 2026, arXiv 2512.24794) loss.
    Combines log-HDR supervision with a variance-normalized linear-HDR residual term
    (stop-gradient denominator) to cancel Jensen's inequality darkening bias under noisy targets.
    """
    p = (pred_lin * exp_s).clamp_min(0.0)
    r = (ref_lin * exp_s).clamp_min(0.0)
    denom = r.detach() + eps
    # Relative unbiased L2 (equivalent to Noise2Noise unbiased gradient on E[r] = gt)
    rel_err = (p - r) / denom
    # Soft Huber-like clamp protects against extreme 1-spp firefly spikes
    return (rel_err * rel_err / (1.0 + 0.08 * rel_err * rel_err)).mean()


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
    use_n2n: bool = False,
    use_pu21: bool = False,
    use_wavelet: bool = False,
) -> dict[str, torch.Tensor]:
    """Evaluates v0.2 + Sprint 1 loss terms over the interior region excluding border halo."""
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

    # Optional Sprint 1/2 terms (off by default to keep exact baseline reproducibility)
    l_n2n = torch.zeros((), device=pred_comp.device)
    if use_n2n:
        l_n2n = (
            nonlinear_n2n_loss(pred_diff[sl], ref_diff[sl], exp_s)
            + nonlinear_n2n_loss(pred_spec[sl], ref_spec[sl], exp_s)
            + 1.5 * nonlinear_n2n_loss(pred_comp[sl], ref_comp[sl], exp_s)
        )
        total = total + 0.35 * l_n2n

    l_pu21 = torch.zeros((), device=pred_comp.device)
    if use_pu21:
        pu_p = pu21_encode(pred_comp[sl], exp_s)
        pu_r = pu21_encode(ref_comp[sl], exp_s)
        l_pu21 = charbonnier(pu_p, pu_r).mean()
        total = total + 0.6 * l_pu21

    l_wav = torch.zeros((), device=pred_comp.device)
    if use_wavelet:
        l_wav = haar_hf_loss(lp_c[sl], lr_c[sl])
        total = total + 0.35 * l_wav

    return {
        "total": total,
        "rec": l_rec,
        "grad": l_grad,
        "temp": l_temp,
        "energy": l_energy,
        "n2n": l_n2n,
        "pu21": l_pu21,
        "wavelet": l_wav,
    }
