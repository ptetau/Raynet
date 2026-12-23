"""Evaluates trained DCNRTReconstructorV02 against Section 6.2 gates:
Log-HDR MAE / PSNR improvement, GT-Derivative Temporal Error, Tile-Wise Signed Bias (<= 1.5%),
Shutter-Flip Settling Frames (<= 2), and Feature Ablation Delta."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from losses import log_hdr_exp, spatial_grad
from reconstructor import DCNRTReconstructorV02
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

    mae_pred_list = []
    mae_raw_list = []
    psnr_pred_list = []
    psnr_raw_list = []
    tile_signed_biases = []
    temp_err_list = []
    frame_lum_errors = []

    with torch.no_grad():
        for idx, fr in enumerate(frames):
            out = model.forward_frame(
                fr,
                hist_d,
                hist_s,
                scale=2,
                ablate_mv_backward=ablate_mv_backward,
                ablate_mv_spec=ablate_mv_spec,
                ablate_step_score=ablate_step_score,
            )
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

                # Tile-wise signed radiometric bias (mean across spatial 16x16 tiles)
                tp = F.avg_pool2d(pred * exp_s, kernel_size=16, stride=16)
                tr = F.avg_pool2d(ref * exp_s, kernel_size=16, stride=16)
                signed_bias = float(((tp - tr).mean() / (tr.mean() + 0.05)).abs())
                tile_signed_biases.append(signed_bias)

                if prev_pred is not None and not fr["hard_cut"]:
                    from reconstructor import warp_bilinear_px_delta

                    mv_b = fr["mv_backward"].unsqueeze(0)
                    dt_p = lp - warp_bilinear_px_delta(log_hdr_exp(prev_pred, exp_s), mv_b)
                    dt_r = lr - warp_bilinear_px_delta(log_hdr_exp(prev_ref, exp_s), mv_b)
                    valid = fr["disocc_conf"].unsqueeze(0).unsqueeze(1)
                    temp_err_list.append(float((valid * (dt_p - dt_r).abs()).mean()))

            rel_lum_err = float((pred.mean() - ref.mean()).abs() / (ref.mean() + 1e-4))
            frame_lum_errors.append(rel_lum_err)

            hist_d = out["fin_d_log"]
            hist_s = out["fin_s_log"]
            prev_pred = pred
            prev_ref = ref

    return {
        "log_mae_pred": sum(mae_pred_list) / len(mae_pred_list),
        "log_mae_raw_low": sum(mae_raw_list) / len(mae_raw_list),
        "log_psnr_pred": sum(psnr_pred_list) / len(psnr_pred_list),
        "log_psnr_raw_low": sum(psnr_raw_list) / len(psnr_raw_list),
        "tile_signed_bias_pct": 100.0 * (sum(tile_signed_biases) / len(tile_signed_biases)),
        "gt_deriv_temp_err": sum(temp_err_list) / max(1, len(temp_err_list)),
        "frame_lum_errors": frame_lum_errors,
    }


def main() -> None:
    model = DCNRTReconstructorV02().eval()
    load_weights_into_model(model, Path("/home/antigravity/models/reconstructor_v02.bin"))

    shard_dir = Path("/home/antigravity/data/shards")
    val_holdout = clip_to_tensors(load_shard_clip(shard_dir / "scene3_hybrid_holdout_val.dcnrt"))
    val_shutter = clip_to_tensors(load_shard_clip(shard_dir / "scene2_rube_shutter.dcnrt"))
    val_juggle = clip_to_tensors(load_shard_clip(shard_dir / "scene1_juggling_b.dcnrt"))

    m_holdout = eval_clip(model, val_holdout)
    m_shutter = eval_clip(model, val_shutter)
    m_juggle = eval_clip(model, val_juggle)

    # Shutter flip happens at frame 8 in scene2_rube_shutter: count frames >= 8 until lum err <= 5%
    settling_frames = 0
    for err in m_shutter["frame_lum_errors"][8:]:
        if err <= 0.05:
            break
        settling_frames += 1

    # Feature Ablations (verify measurable degradation when conditioning is zeroed)
    abl_mv = eval_clip(model, val_juggle, ablate_mv_backward=True)
    abl_spec = eval_clip(model, val_holdout, ablate_mv_spec=True)
    abl_step = eval_clip(model, val_shutter, ablate_step_score=True)

    report = {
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

    out_path = Path("/home/antigravity/outputs/eval_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
