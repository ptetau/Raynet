"""E100 Closed-Loop Evaluation Harness for DCNRTReconstructorV02.
Computes Section 6.2 gates plus PU21-PSNR, HDR-FLIP opponent proxy, Log-HDR SSIM,
Silhouette Edge MAE, tOF warped photometric error, high-frequency boiling error,
per-frame CPU inference latency, and optional A/B delta comparison against a baseline JSON."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from losses import log_hdr_exp, pu21_encode
from reconstructor import DCNRTReconstructorV02, warp_bilinear_px_delta
from shard_dataset import clip_to_tensors, load_shard_clip


def load_weights_into_model(model: DCNRTReconstructorV02, bin_path: Path) -> None:
    import numpy as np

    flat = np.fromfile(bin_path, dtype=np.float32)
    off = 0
    for param in [
        model.mlp1.weight,
        model.mlp1.bias,
        model.mlp2.weight,
        model.mlp2.bias,
        model.stem.weight,
        model.stem.bias,
        model.block1.weight,
        model.block1.bias,
        model.block2.weight,
        model.block2.bias,
        model.block3.weight,
        model.block3.bias,
        model.head.weight,
        model.head.bias,
    ]:
        n = param.numel()
        with torch.no_grad():
            param.copy_(torch.from_numpy(flat[off : off + n].reshape(param.shape)))
        off += n


def compute_ssim_simple(a: torch.Tensor, b: torch.Tensor, win: int = 7) -> float:
    """Fast box-windowed SSIM on log-HDR images (higher is better, max 1.0)."""
    pad = win // 2
    mu_a = F.avg_pool2d(a, win, stride=1, padding=pad)
    mu_b = F.avg_pool2d(b, win, stride=1, padding=pad)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = F.avg_pool2d(a * a, win, stride=1, padding=pad) - mu_a2
    sig_b2 = F.avg_pool2d(b * b, win, stride=1, padding=pad) - mu_b2
    sig_ab = F.avg_pool2d(a * b, win, stride=1, padding=pad) - mu_ab
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)) / ((mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2))
    return float(ssim.mean())


def compute_hdr_flip_proxy(pred_lin: torch.Tensor, ref_lin: torch.Tensor, exp_s: float) -> float:
    """Fast opponent-color + local-contrast HDR-FLIP-style perceptual error proxy (lower is better)."""
    p = pu21_encode(pred_lin, exp_s)
    r = pu21_encode(ref_lin, exp_s)
    # Approximate YCxCz / opponent separation (achromatic + red-green + blue-yellow)
    def to_opp(img: torch.Tensor) -> torch.Tensor:
        rr, gg, bb = img[:, 0:1], img[:, 1:2], img[:, 2:3]
        ach = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
        rg = rr - gg
        by = 0.5 * (rr + gg) - bb
        return torch.cat([ach, rg, by], dim=1)

    op = to_opp(p)
    or_ = to_opp(r)
    # Color difference (smoothly pooled) + high-frequency edge feature difference
    col_diff = torch.sqrt(((op - or_) ** 2).sum(dim=1, keepdim=True) + 1e-8)
    op_blur = F.avg_pool2d(op, 5, stride=1, padding=2)
    or_blur = F.avg_pool2d(or_, 5, stride=1, padding=2)
    feat_diff = ((op - op_blur) - (or_ - or_blur)).abs().mean(dim=1, keepdim=True)
    return float((0.7 * col_diff + 0.3 * feat_diff).clamp(0.0, 1.0).mean())


def compute_edge_mask(depth_linear: torch.Tensor, entity_id: torch.Tensor) -> torch.Tensor:
    dz_x = F.pad((depth_linear[:, :, :, 1:] - depth_linear[:, :, :, :-1]).abs(), (0, 1, 0, 0))
    dz_y = F.pad((depth_linear[:, :, 1:, :] - depth_linear[:, :, :-1, :]).abs(), (0, 0, 0, 1))
    id_x = F.pad((entity_id[:, :, :, 1:] != entity_id[:, :, :, :-1]).float(), (0, 1, 0, 0))
    id_y = F.pad((entity_id[:, :, 1:, :] != entity_id[:, :, :-1, :]).float(), (0, 0, 0, 1))
    return torch.clamp(id_x + id_y + (dz_x > 0.08).float() + (dz_y > 0.08).float(), 0.0, 1.0)


def eval_clip(
    model: DCNRTReconstructorV02,
    frames: list,
    ablate_mv_backward: bool = False,
    ablate_mv_spec: bool = False,
    ablate_step_score: bool = False,
) -> dict:
    hist_d = None
    hist_s = None
    prev_pred = None
    prev_ref = None

    mae_pred_list, mae_raw_list = [], []
    psnr_pred_list, psnr_raw_list = [], []
    pu21_psnr_pred_list, pu21_psnr_raw_list = [], []
    flip_pred_list, flip_raw_list = [], []
    ssim_pred_list, ssim_raw_list = [], []
    edge_mae_pred_list, edge_mae_raw_list = [], []
    tile_signed_biases = []
    temp_err_list = []
    tof_mae_list = []
    hf_boil_list = []
    frame_lum_errors = []
    latencies_ms = []

    with torch.no_grad():
        for idx, fr in enumerate(frames):
            t0 = time.perf_counter()
            out = model.forward_frame(
                fr,
                hist_d,
                hist_s,
                scale=2,
                ablate_mv_backward=ablate_mv_backward,
                ablate_mv_spec=ablate_mv_spec,
                ablate_step_score=ablate_step_score,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            pred = out["hdr_comp"]
            ref = (fr["rgb_diff_high"] + fr["rgb_spec_high"]).unsqueeze(0)
            raw_up = F.interpolate(
                (fr["rgb_diff_low"] + fr["rgb_spec_low"]).unsqueeze(0),
                size=ref.shape[2:],
                mode="nearest",
            )
            exp_s = fr["exposure_scale"]

            lp = log_hdr_exp(pred, exp_s)
            lr = log_hdr_exp(ref, exp_s)
            lraw = log_hdr_exp(raw_up, exp_s)

            if idx >= 3:
                mae_p = float((lp - lr).abs().mean())
                mae_r = float((lraw - lr).abs().mean())
                mse_p = float(((lp - lr) ** 2).mean())
                mse_r = float(((lraw - lr) ** 2).mean())
                peak = float(lr.max().clamp_min(1.0))
                psnr_p = 10.0 * float(torch.log10(torch.tensor((peak * peak) / max(mse_p, 1e-8))))
                psnr_r = 10.0 * float(torch.log10(torch.tensor((peak * peak) / max(mse_r, 1e-8))))
                mae_pred_list.append(mae_p)
                mae_raw_list.append(mae_r)
                psnr_pred_list.append(psnr_p)
                psnr_raw_list.append(psnr_r)

                # PU21 PSNR
                pup = pu21_encode(pred, exp_s)
                pur = pu21_encode(ref, exp_s)
                puraw = pu21_encode(raw_up, exp_s)
                pu_peak = float(pur.max().clamp_min(1e-2))
                pu_mse_p = float(((pup - pur) ** 2).mean())
                pu_mse_r = float(((puraw - pur) ** 2).mean())
                pu21_psnr_pred_list.append(10.0 * float(torch.log10(torch.tensor((pu_peak * pu_peak) / max(pu_mse_p, 1e-10)))))
                pu21_psnr_raw_list.append(10.0 * float(torch.log10(torch.tensor((pu_peak * pu_peak) / max(pu_mse_r, 1e-10)))))

                # HDR-FLIP proxy & SSIM
                flip_pred_list.append(compute_hdr_flip_proxy(pred, ref, exp_s))
                flip_raw_list.append(compute_hdr_flip_proxy(raw_up, ref, exp_s))
                ssim_pred_list.append(compute_ssim_simple(lp, lr))
                ssim_raw_list.append(compute_ssim_simple(lraw, lr))

                # Silhouette Edge MAE
                emask = compute_edge_mask(
                    fr["depth_linear_grad"][0:1].unsqueeze(0),
                    fr["entity_id"].unsqueeze(0).unsqueeze(1),
                )
                esum = float(emask.sum().clamp_min(1.0))
                edge_mae_pred_list.append(float((emask * (lp - lr).abs()).sum() / (esum * 3.0)))
                edge_mae_raw_list.append(float((emask * (lraw - lr).abs()).sum() / (esum * 3.0)))

                # Tile-wise signed radiometric bias (mean across spatial 16x16 tiles)
                tp = F.avg_pool2d(pred * exp_s, kernel_size=16, stride=16)
                tr = F.avg_pool2d(ref * exp_s, kernel_size=16, stride=16)
                signed_bias = float(((tp - tr).mean() / (tr.mean() + 0.05)).abs())
                tile_signed_biases.append(signed_bias)

                if prev_pred is not None and not fr["hard_cut"]:
                    mv_b = fr["mv_backward"].unsqueeze(0)
                    wp = warp_bilinear_px_delta(log_hdr_exp(prev_pred, exp_s), mv_b)
                    wr = warp_bilinear_px_delta(log_hdr_exp(prev_ref, exp_s), mv_b)
                    dt_p = lp - wp
                    dt_r = lr - wr
                    valid = fr["disocc_conf"].unsqueeze(0).unsqueeze(1)
                    temp_err_list.append(float((valid * (dt_p - dt_r).abs()).mean()))
                    # Raw tOF warped photometric difference
                    tof_mae_list.append(float((valid * dt_p.abs()).mean()))
                    # High-frequency temporal boiling error (difference of high-pass residuals)
                    hp_p = lp - F.avg_pool2d(lp, 3, stride=1, padding=1)
                    hp_wp = wp - F.avg_pool2d(wp, 3, stride=1, padding=1)
                    hp_r = lr - F.avg_pool2d(lr, 3, stride=1, padding=1)
                    hp_wr = wr - F.avg_pool2d(wr, 3, stride=1, padding=1)
                    hf_boil_list.append(float((valid * ((hp_p - hp_wp) - (hp_r - hp_wr)).abs()).mean()))

            rel_lum_err = float((pred.mean() - ref.mean()).abs() / (ref.mean() + 1e-4))
            frame_lum_errors.append(rel_lum_err)

            hist_d = out["fin_d_log"]
            hist_s = out["fin_s_log"]
            prev_pred = pred
            prev_ref = ref

    n = max(1, len(mae_pred_list))
    return {
        "log_mae_pred": sum(mae_pred_list) / n,
        "log_mae_raw_low": sum(mae_raw_list) / n,
        "log_psnr_pred": sum(psnr_pred_list) / n,
        "log_psnr_raw_low": sum(psnr_raw_list) / n,
        "pu21_psnr_pred": sum(pu21_psnr_pred_list) / n,
        "pu21_psnr_raw_low": sum(pu21_psnr_raw_list) / n,
        "hdr_flip_proxy_pred": sum(flip_pred_list) / n,
        "hdr_flip_proxy_raw_low": sum(flip_raw_list) / n,
        "ssim_log_pred": sum(ssim_pred_list) / n,
        "ssim_log_raw_low": sum(ssim_raw_list) / n,
        "edge_mae_pred": sum(edge_mae_pred_list) / n,
        "edge_mae_raw_low": sum(edge_mae_raw_list) / n,
        "tile_signed_bias_pct": 100.0 * (sum(tile_signed_biases) / n),
        "gt_deriv_temp_err": sum(temp_err_list) / max(1, len(temp_err_list)),
        "tof_warped_mae": sum(tof_mae_list) / max(1, len(tof_mae_list)),
        "hf_boil_err": sum(hf_boil_list) / max(1, len(hf_boil_list)),
        "eval_wall_ms_per_frame": sum(latencies_ms) / max(1, len(latencies_ms)),
        "frame_lum_errors": frame_lum_errors,
    }


def print_ab_diff(base: dict, cand: dict) -> None:
    keys = [
        ("log_mae_pred", "down"),
        ("log_psnr_pred", "up"),
        ("pu21_psnr_pred", "up"),
        ("hdr_flip_proxy_pred", "down"),
        ("ssim_log_pred", "up"),
        ("edge_mae_pred", "down"),
        ("tile_signed_bias_pct", "down"),
        ("gt_deriv_temp_err", "down"),
        ("hf_boil_err", "down"),
    ]
    print("\n=== E100 A/B Comparison (Candidate - Baseline) ===")
    for scene in ("scene1_juggling", "scene2_rube_shutter", "scene3_zero_shot_holdout"):
        print(f"\n[{scene}]")
        for k, direction in keys:
            b = base[scene][k]
            c = cand[scene][k]
            d = c - b
            better = (d < 0) if direction == "down" else (d > 0)
            tag = "BETTER" if better and abs(d) > 1e-6 else ("SAME" if abs(d) <= 1e-6 else "WORSE")
            print(f"  {k:24s}: base={b:8.4f} -> cand={c:8.4f} (delta={d:+8.4f}) [{tag}]")
    print(
        f"\nShutter settling: base={base['shutter_settling_frames']} -> cand={cand['shutter_settling_frames']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="E100 DCNRT Evaluation Harness")
    parser.add_argument("--model-bin", type=str, default="/home/antigravity/models/reconstructor_v02.bin")
    parser.add_argument("--out", type=str, default="/home/antigravity/outputs/eval_report.json")
    parser.add_argument("--compare", type=str, default=None, help="Baseline JSON path for A/B diff")
    parser.add_argument("--quiet-json", action="store_true")
    args = parser.parse_args()

    model = DCNRTReconstructorV02().eval()
    load_weights_into_model(model, Path(args.model_bin))

    shard_dir = Path("/home/antigravity/data/shards")
    val_holdout = clip_to_tensors(load_shard_clip(shard_dir / "scene3_hybrid_holdout_val.dcnrt"))
    val_shutter = clip_to_tensors(load_shard_clip(shard_dir / "scene2_rube_shutter.dcnrt"))
    val_juggle = clip_to_tensors(load_shard_clip(shard_dir / "scene1_juggling_b.dcnrt"))

    m_holdout = eval_clip(model, val_holdout)
    m_shutter = eval_clip(model, val_shutter)
    m_juggle = eval_clip(model, val_juggle)

    settling_frames = 0
    for err in m_shutter["frame_lum_errors"][8:]:
        if err <= 0.05:
            break
        settling_frames += 1

    abl_mv = eval_clip(model, val_juggle, ablate_mv_backward=True)
    abl_spec = eval_clip(model, val_holdout, ablate_mv_spec=True)
    abl_step = eval_clip(model, val_shutter, ablate_step_score=True)

    report = {
        "model_bin": args.model_bin,
        "scene1_juggling": m_juggle,
        "scene2_rube_shutter": m_shutter,
        "scene3_zero_shot_holdout": m_holdout,
        "shutter_settling_frames": settling_frames,
        "ablation_deltas": {
            "zero_mv_backward_mae_delta": abl_mv["log_mae_pred"] - m_juggle["log_mae_pred"],
            "zero_mv_virtual_spec_mae_delta": abl_spec["log_mae_pred"] - m_holdout["log_mae_pred"],
            "zero_step_score_shutter_err_f8_delta": abl_step["frame_lum_errors"][8] - m_shutter["frame_lum_errors"][8],
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not args.quiet_json:
        print(json.dumps(report, indent=2))
    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as f:
            base = json.load(f)
        print_ab_diff(base, report)


if __name__ == "__main__":
    main()
