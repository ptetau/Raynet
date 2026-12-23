"""Trains DCNRTReconstructorV02 across coupled multi-frame shards using warmup + truncated BPTT.
Supports Sprint 1/2 ablation flags: --n2n (E02), --pu21 (E11), --wavelet (E14)."""

import argparse
import random
from pathlib import Path

import torch
import onnxruntime as ort

from losses import compute_clip_frame_losses
from reconstructor import DCNRTReconstructorV02
from shard_dataset import clip_to_tensors, load_shard_clip


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DCNRTReconstructorV02")
    parser.add_argument("--epochs", type=int, default=52)
    parser.add_argument("--lr", type=float, default=4.0e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n2n", action="store_true", help="Enable E02 Nonlinear Noise2Noise loss")
    parser.add_argument("--pu21", action="store_true", help="Enable E11 PU21 perceptual HDR loss")
    parser.add_argument("--wavelet", action="store_true", help="Enable E14 Haar wavelet HF loss")
    parser.add_argument("--out-dir", type=str, default="/home/antigravity/models")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    shard_dir = Path("/home/antigravity/data/shards")
    train_names = [
        "scene1_juggling_a.dcnrt",
        "scene1_juggling_b.dcnrt",
        "scene2_rube_shutter.dcnrt",
        "scene2_rube_cascade.dcnrt",
        "scene3_hybrid_train.dcnrt",
    ]
    clips = []
    for name in train_names:
        p = shard_dir / name
        raw = load_shard_clip(p)
        clips.append((name, clip_to_tensors(raw)))
        print(f"Loaded {name}: {len(clips[-1][1])} frames @ {raw['width_t']}x{raw['height_t']}")

    model = DCNRTReconstructorV02()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    epochs = args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(clips))

    print(
        f"Config: epochs={epochs}, lr={args.lr}, seed={args.seed}, "
        f"n2n={args.n2n}, pu21={args.pu21}, wavelet={args.wavelet}, out_dir={args.out_dir}"
    )

    warmup_frames = 3
    for epoch in range(1, epochs + 1):
        random.shuffle(clips)
        ep_loss = 0.0
        ep_temp = 0.0
        ep_energy = 0.0
        for _name, frames in clips:
            optimizer.zero_grad()
            hist_d = None
            hist_s = None
            prev_pred_c = None
            prev_ref_c = None
            prev_pred_s = None
            prev_ref_s = None

            clip_loss = torch.zeros(())
            clip_temp = 0.0
            clip_energy = 0.0
            n_loss_frames = 0

            for f_idx, fr in enumerate(frames):
                is_warmup = f_idx < warmup_frames
                with torch.set_grad_enabled(not is_warmup):
                    out = model.forward_frame(fr, hist_d, hist_s, scale=2)

                ref_d = fr["rgb_diff_high"].unsqueeze(0)
                ref_s = fr["rgb_spec_high"].unsqueeze(0)
                ref_c = ref_d + ref_s

                if not is_warmup:
                    valid = (
                        torch.zeros_like(fr["disocc_conf"].unsqueeze(0).unsqueeze(1))
                        if fr["hard_cut"]
                        else fr["disocc_conf"].unsqueeze(0).unsqueeze(1)
                    )
                    ldict = compute_clip_frame_losses(
                        out["hdr_diff"],
                        out["hdr_spec"],
                        out["hdr_comp"],
                        ref_d,
                        ref_s,
                        ref_c,
                        prev_pred_c,
                        prev_ref_c,
                        fr["mv_backward"].unsqueeze(0),
                        fr["depth_linear_grad"][0:1].unsqueeze(0),
                        fr["entity_id"].unsqueeze(0).unsqueeze(1),
                        valid,
                        fr["exposure_scale"],
                        halo_margin=8,
                        prev_pred_spec=prev_pred_s,
                        prev_ref_spec=prev_ref_s,
                        mv_virtual_spec_conf=fr["mv_virtual_spec_conf"].unsqueeze(0),
                        use_n2n=args.n2n,
                        use_pu21=args.pu21,
                        use_wavelet=args.wavelet,
                    )
                    # Temporal gradient attenuation across BPTT window
                    weight_t = 0.92 ** max(0, len(frames) - 1 - f_idx)
                    clip_loss = clip_loss + ldict["total"] * weight_t
                    clip_temp += float(ldict["temp"].detach())
                    clip_energy += float(ldict["energy"].detach())
                    n_loss_frames += 1

                # Truncated BPTT state handoff (detach after warmup boundary to stabilize gradients)
                if is_warmup:
                    hist_d = out["fin_d_log"].detach()
                    hist_s = out["fin_s_log"].detach()
                    prev_pred_c = out["hdr_comp"].detach()
                    prev_pred_s = out["hdr_spec"].detach()
                else:
                    # Semi-detached truncated BPTT (0.7 gradient carry)
                    hist_d = 0.7 * out["fin_d_log"] + 0.3 * out["fin_d_log"].detach()
                    hist_s = 0.7 * out["fin_s_log"] + 0.3 * out["fin_s_log"].detach()
                    prev_pred_c = out["hdr_comp"].detach()
                    prev_pred_s = out["hdr_spec"].detach()
                prev_ref_c = ref_c
                prev_ref_s = ref_s

            loss_mean = clip_loss / max(1, n_loss_frames)
            loss_mean.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss_mean.detach())
            ep_temp += clip_temp / max(1, n_loss_frames)
            ep_energy += clip_energy / max(1, n_loss_frames)

        if epoch in (1, 5, 10, 15, 20, 25, 35, epochs):
            n = len(clips)
            print(
                f"Epoch {epoch:2d}/{epochs} | Loss={ep_loss/n:.4f} | Temp={ep_temp/n:.4f} | Energy={ep_energy/n:.4f}"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.export_artifacts(out_dir)

    # Verify ONNX export numerically against PyTorch
    sess = ort.InferenceSession(str(out_dir / "reconstructor_v02.onnx"), providers=["CPUExecutionProvider"])
    test_f = torch.randn(1, 16, 72, 128)
    test_c = torch.tensor([[0.5, 1.0, 0.0, 0.25, 0.1, -0.1]], dtype=torch.float32)
    with torch.no_grad():
        pt_h, pt_bd, pt_bs = model.forward_internal_net(test_f, test_c)
    ort_h, ort_bd, ort_bs = sess.run(None, {"feat_in": test_f.numpy(), "cond": test_c.numpy()})
    max_diff = float((pt_h.numpy() - ort_h).__abs__().max())
    print(f"Exported reconstructor_v02.onnx / .bin / webgl_weights.json to {out_dir} (ONNX max diff={max_diff:.2e})")
    assert max_diff < 1e-4, f"ONNX mismatch: {max_diff}"


if __name__ == "__main__":
    main()
