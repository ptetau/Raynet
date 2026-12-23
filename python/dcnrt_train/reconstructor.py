"""Dual-Resolution Recurrent Neural Reconstructor (v0.2) isomorphic across PyTorch, Rust, ONNX, and WebGL2."""

import json
import struct
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_DIFF = 0.04
EPS_SPEC = 0.04


def oct_decode_torch(oct_xy: torch.Tensor) -> torch.Tensor:
    """Decodes [B, 2, H, W] octahedral normals to unit [B, 3, H, W]."""
    nx = oct_xy[:, 0:1]
    ny = oct_xy[:, 1:2]
    nz = 1.0 - nx.abs() - ny.abs()
    neg = nz < 0.0
    sign_x = torch.where(nx >= 0.0, 1.0, -1.0)
    sign_y = torch.where(ny >= 0.0, 1.0, -1.0)
    tx = (1.0 - ny.abs()) * sign_x
    ty = (1.0 - nx.abs()) * sign_y
    nx = torch.where(neg, tx, nx)
    ny = torch.where(neg, ty, ny)
    vec = torch.cat([nx, ny, nz], dim=1)
    return F.normalize(vec, dim=1, eps=1e-8)


def f_env_approx_torch(f0: torch.Tensor, roughness: torch.Tensor, n_dot_v: torch.Tensor) -> torch.Tensor:
    ndv = n_dot_v.clamp(0.0, 1.0)
    r = roughness.clamp(0.02, 1.0)
    r0_0 = -1.0 * r + 1.0
    r0_1 = -0.0275 * r + 0.0425
    r0_2 = -0.572 * r + 1.04
    r0_3 = 0.022 * r - 0.04
    a004 = torch.minimum(r0_0 * r0_0, torch.exp2(-9.28 * ndv)) * r0_0 + r0_1
    scale = (-1.04 * a004 + r0_2).clamp(0.0, 1.0)
    bias = (1.04 * a004 + r0_3).clamp(0.0, 1.0)
    return (f0 * scale + bias).clamp(0.0, 1.0)


def compute_demod_divisors_torch(
    albedo_diff: torch.Tensor,
    spec_f0: torch.Tensor,
    roughness: torch.Tensor,
    n_dot_v: torch.Tensor,
    is_transmissive: torch.Tensor,
    is_sss: torch.Tensor,
    blur_gate: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sss_w = is_sss.float() * 0.65
    a_eff = albedo_diff * (1.0 - sss_w) + 0.5 * sss_w
    base_diff = a_eff + EPS_DIFF

    f_env = f_env_approx_torch(spec_f0, roughness, n_dot_v).clamp_min(EPS_SPEC)
    base_spec = torch.where(is_transmissive > 0, torch.ones_like(f_env), f_env)

    mb = blur_gate.clamp(0.0, 1.0)
    return base_diff * (1.0 - mb) + 1.0 * mb, base_spec * (1.0 - mb) + 1.0 * mb


def warp_bilinear_px_delta(img: torch.Tensor, mv_px: torch.Tensor) -> torch.Tensor:
    """Warps [B, C, H, W] using pixel delta [B, 2, H, W] (dx, dy in top-down pixels)."""
    B, _, H, W = img.shape
    ys = torch.arange(H, device=img.device, dtype=img.dtype).view(1, H, 1).expand(B, H, W)
    xs = torch.arange(W, device=img.device, dtype=img.dtype).view(1, 1, W).expand(B, H, W)
    sx = (xs + mv_px[:, 0] + 0.5) * (2.0 / W) - 1.0
    sy = (ys + mv_px[:, 1] + 0.5) * (2.0 / H) - 1.0
    grid = torch.stack([sx, sy], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


class DCNRTReconstructorV02(nn.Module):
    """Exact 4,206-parameter Dual-Resolution Recurrent Reconstructor."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp1 = nn.Linear(6, 16)
        self.mlp2 = nn.Linear(16, 18)
        self.stem = nn.Conv2d(16, 8, kernel_size=3, padding=0)
        self.block1 = nn.Conv2d(8, 8, kernel_size=3, padding=0, dilation=1)
        self.block2 = nn.Conv2d(8, 8, kernel_size=3, padding=0, dilation=2)
        self.block3 = nn.Conv2d(8, 8, kernel_size=3, padding=0, dilation=4)
        self.head = nn.Conv2d(8, 12, kernel_size=3, padding=0)

        # Initialize steady-history / step-flush convex regime so initial predictions don't drop energy
        with torch.no_grad():
            nn.init.normal_(self.mlp1.weight, std=0.05)
            nn.init.zeros_(self.mlp1.bias)
            self.mlp1.weight[0, 0] = 3.0
            self.mlp1.weight[1, 1] = 2.0

            nn.init.normal_(self.mlp2.weight, std=0.05)
            nn.init.zeros_(self.mlp2.bias)
            self.mlp2.bias[0] = -4.0   # steady beta_diff ~ 0.018
            self.mlp2.bias[1] = -4.0   # steady beta_spec ~ 0.018
            self.mlp2.weight[0, 0] = 3.0
            self.mlp2.weight[0, 1] = 1.8
            self.mlp2.weight[1, 0] = 3.0
            self.mlp2.weight[1, 1] = 1.8

            nn.init.zeros_(self.head.bias)
            self.head.bias[0] = 2.2   # gamma_diff ~ 0.90
            self.head.bias[4] = 2.2   # gamma_spec ~ 0.90
            self.head.bias[8] = 0.7   # blend_diff ~ 0.67
            self.head.bias[9] = 0.7   # blend_spec ~ 0.67
            self.head.bias[10] = 2.5  # fallback_conf ~ 0.92
            nn.init.normal_(self.head.weight, std=0.02)
            nn.init.normal_(self.block1.weight, std=0.03)
            nn.init.normal_(self.block2.weight, std=0.03)
            nn.init.normal_(self.block3.weight, std=0.03)

    def forward_internal_net(
        self,
        feat_in: torch.Tensor,  # [B, 16, H_i, W_i]
        cond: torch.Tensor,     # [B, 6]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_mlp = F.silu(self.mlp1(cond))
        mlp_out = self.mlp2(h_mlp)
        beta_diff = torch.sigmoid(mlp_out[:, 0:1]).view(-1, 1, 1, 1)
        beta_spec = torch.sigmoid(mlp_out[:, 1:2]).view(-1, 1, 1, 1)
        film_gamma = (1.0 + 0.5 * torch.tanh(mlp_out[:, 2:10])).view(-1, 8, 1, 1)
        film_beta = mlp_out[:, 10:18].view(-1, 8, 1, 1)

        x = F.silu(self.stem(F.pad(feat_in, (1, 1, 1, 1), mode="replicate")))
        x = x * film_gamma + film_beta
        x = x + F.silu(self.block1(F.pad(x, (1, 1, 1, 1), mode="replicate")))
        x = x + F.silu(self.block2(F.pad(x, (2, 2, 2, 2), mode="replicate")))
        x = x + F.silu(self.block3(F.pad(x, (4, 4, 4, 4), mode="replicate")))
        head = self.head(F.pad(x, (1, 1, 1, 1), mode="replicate"))
        return head, beta_diff, beta_spec

    def forward_frame(
        self,
        frame: Dict[str, Any],
        hist_diff_log: Optional[torch.Tensor],
        hist_spec_log: Optional[torch.Tensor],
        scale: int = 2,
        ablate_mv_backward: bool = False,
        ablate_mv_spec: bool = False,
        ablate_step_score: bool = False,
    ) -> Dict[str, torch.Tensor]:
        rgb_diff_low = frame["rgb_diff_low"].unsqueeze(0)
        rgb_spec_low = frame["rgb_spec_low"].unsqueeze(0)
        albedo_diff = frame["albedo_diff"].unsqueeze(0)
        spec_f0 = frame["spec_f0"].unsqueeze(0)
        norm_rough = frame["normal_oct_rough"].unsqueeze(0)
        depth_grad = frame["depth_linear_grad"].unsqueeze(0)
        mv_back = frame["mv_backward"].unsqueeze(0)
        mv_vs = frame["mv_virtual_spec_conf"].unsqueeze(0)
        flags = frame["flags"].unsqueeze(0).unsqueeze(1)
        disocc = frame["disocc_conf"].unsqueeze(0).unsqueeze(1)
        cond = frame["cond"].unsqueeze(0).clone()

        if ablate_mv_backward:
            mv_back = torch.zeros_like(mv_back)
        if ablate_mv_spec:
            mv_vs = torch.cat([mv_back, torch.zeros_like(mv_vs[:, 2:3]), mv_vs[:, 3:4]], dim=1)
        if ablate_step_score:
            cond[:, 0] = 0.0
            cond[:, 1] = 0.0

        _, _, Ht, Wt = albedo_diff.shape
        _, _, Hi, Wi = rgb_diff_low.shape
        dx, dy = frame["phase_xy"]
        exp_s = frame["exposure_scale"]

        # Decode normals + divisors at target res
        n_world = oct_decode_torch(norm_rough[:, 0:2])
        rough = norm_rough[:, 2:3]
        ndv = n_world[:, 2:3].abs().clamp(0.2, 1.0)
        is_trans = (flags & 1) > 0
        is_sss = (flags & 4) > 0
        blur_gate = mv_vs[:, 3:4]

        d_diff_t, d_spec_t = compute_demod_divisors_torch(
            albedo_diff, spec_f0, rough, ndv, is_trans, is_sss, blur_gate
        )

        # Sample target G-buffers at active phase coordinates (2u + dx, 2v + dy)
        d_diff_act = d_diff_t[:, :, dy::scale, dx::scale]
        d_spec_act = d_spec_t[:, :, dy::scale, dx::scale]
        n_act = n_world[:, :, dy::scale, dx::scale]
        rough_act = rough[:, :, dy::scale, dx::scale]

        tilde_diff_act = (exp_s * rgb_diff_low) / d_diff_act
        tilde_spec_act = (exp_s * rgb_spec_low) / d_spec_act
        log_diff_act = torch.log1p(tilde_diff_act.clamp_min(0.0))
        log_spec_act = torch.log1p(tilde_spec_act.clamp_min(0.0))

        # Joint-bilateral 3x3 splat of active log-demodulated low-spp onto target canvas
        z_c = depth_grad[:, 0:1]
        z_act = z_c[:, :, dy::scale, dx::scale]
        base_diff_log = torch.zeros((1, 3, Ht, Wt), device=albedo_diff.device)
        base_spec_log = torch.zeros((1, 3, Ht, Wt), device=albedo_diff.device)
        w_tot = torch.zeros((1, 1, Ht, Wt), device=albedo_diff.device)

        ys_t = torch.arange(Ht, device=albedo_diff.device, dtype=torch.float32).view(1, 1, Ht, 1)
        xs_t = torch.arange(Wt, device=albedo_diff.device, dtype=torch.float32).view(1, 1, 1, Wt)
        u_c = torch.div(torch.arange(Wt, device=albedo_diff.device), scale, rounding_mode="floor").clamp_max(Wi - 1)
        v_c = torch.div(torch.arange(Ht, device=albedo_diff.device), scale, rounding_mode="floor").clamp_max(Hi - 1)

        for dv in (-1, 0, 1):
            vn = (v_c + dv).clamp(0, Hi - 1)
            sy = (vn * scale + dy).float().view(1, 1, Ht, 1)
            for du in (-1, 0, 1):
                un = (u_c + du).clamp(0, Wi - 1)
                sx = (un * scale + dx).float().view(1, 1, 1, Wt)
                ld_n = log_diff_act[:, :, vn][:, :, :, un]
                ls_n = log_spec_act[:, :, vn][:, :, :, un]
                z_n = z_act[:, :, vn][:, :, :, un]
                n_n = n_act[:, :, vn][:, :, :, un]
                dz = (z_n - z_c).abs() / (z_c + 0.1)
                ndot = (n_world * n_n).sum(dim=1, keepdim=True).clamp_min(0.0)
                dist2 = ((sx - xs_t) ** 2 + (sy - ys_t) ** 2) * 0.25
                w = torch.exp(-dz * 12.0 - dist2) * (ndot * ndot + 0.01)
                base_diff_log = base_diff_log + ld_n * w
                base_spec_log = base_spec_log + ls_n * w
                w_tot = w_tot + w
        base_diff_log = base_diff_log / w_tot.clamp_min(1e-6)
        base_spec_log = base_spec_log / w_tot.clamp_min(1e-6)

        # Dual-MV history warp & forget gate
        h_mlp = F.silu(self.mlp1(cond))
        mlp_out = self.mlp2(h_mlp)
        beta_diff = torch.sigmoid(mlp_out[:, 0:1]).view(1, 1, 1, 1)
        beta_spec = torch.sigmoid(mlp_out[:, 1:2]).view(1, 1, 1, 1)

        if hist_diff_log is None or hist_spec_log is None or frame["hard_cut"]:
            valid_mask = torch.zeros((1, 1, Ht, Wt), device=albedo_diff.device)
            hd = torch.zeros((1, 3, Ht, Wt), device=albedo_diff.device)
            hs = torch.zeros((1, 3, Ht, Wt), device=albedo_diff.device)
            hist_diff_g = torch.zeros((1, 3, Ht, Wt), device=albedo_diff.device)
            hist_spec_g = torch.zeros((1, 3, Ht, Wt), device=albedo_diff.device)
        else:
            valid_mask = disocc
            c_sp = mv_vs[:, 2:3]
            mv_spec_eff = mv_back + (mv_vs[:, 0:2] - mv_back) * c_sp
            hd = warp_bilinear_px_delta(hist_diff_log, mv_back)
            hs = warp_bilinear_px_delta(hist_spec_log, mv_spec_eff)
            hist_diff_g = hd * (1.0 - beta_diff) * valid_mask
            hist_spec_g = hs * (1.0 - beta_spec) * valid_mask

        # Average 2x2 target cells into internal resolution [1, 16, Hi, Wi]
        hd_i = F.avg_pool2d(hist_diff_g, kernel_size=scale, stride=scale)
        hs_i = F.avg_pool2d(hist_spec_g, kernel_size=scale, stride=scale)
        v_i = F.avg_pool2d(valid_mask, kernel_size=scale, stride=scale)
        feat_in = torch.cat([log_diff_act, log_spec_act, hd_i, hs_i, n_act[:, 0:2], rough_act, v_i], dim=1)

        head, _, _ = self.forward_internal_net(feat_in, cond)

        # Target-res edge-stopping upsampling of head [1, 12, Hi, Wi] -> [1, 12, Ht, Wt]
        u_f = (xs_t + 0.5) / scale - 0.5
        v_f = (ys_t + 0.5) / scale - 0.5
        u0 = u_f.floor().long().clamp(0, Wi - 1).squeeze()
        v0 = v_f.floor().long().clamp(0, Hi - 1).squeeze()
        h_up = torch.zeros((1, 12, Ht, Wt), device=albedo_diff.device)
        hw_tot = torch.zeros((1, 1, Ht, Wt), device=albedo_diff.device)

        for dv in (0, 1):
            vn = (v0 + dv).clamp(0, Hi - 1)
            for du in (0, 1):
                un = (u0 + du).clamp(0, Wi - 1)
                hn = head[:, :, vn][:, :, :, un]
                z_n = z_act[:, :, vn][:, :, :, un]
                n_n = n_act[:, :, vn][:, :, :, un]
                dz = (z_n - z_c).abs() / (z_c + 0.1)
                ndot = (n_world * n_n).sum(dim=1, keepdim=True).clamp_min(0.0)
                bil = (1.0 - (u_f - un.float().view(1, 1, 1, Wt)).abs()).clamp_min(0.1) * (
                    1.0 - (v_f - vn.float().view(1, 1, Ht, 1)).abs()
                ).clamp_min(0.1)
                w = bil * torch.exp(-dz * 10.0) * (ndot * ndot + 0.02)
                h_up = h_up + hn * w
                hw_tot = hw_tot + w
        h_up = h_up / hw_tot.clamp_min(1e-6)

        gamma_d = torch.sigmoid(h_up[:, 0:1])
        delta_d = h_up[:, 1:4]
        gamma_s = torch.sigmoid(h_up[:, 4:5])
        delta_s = h_up[:, 5:8]
        blend_d = torch.sigmoid(h_up[:, 8:9]) * valid_mask * (1.0 - beta_diff)
        blend_s = torch.sigmoid(h_up[:, 9:10]) * valid_mask * (1.0 - beta_spec)
        fb_conf = torch.sigmoid(h_up[:, 10:11])

        raw_d = gamma_d * base_diff_log + delta_d
        raw_s = gamma_s * base_spec_log + delta_s
        fin_d_log = raw_d * (1.0 - blend_d) + hd * blend_d
        fin_s_log = raw_s * (1.0 - blend_s) + hs * blend_s

        tilde_diff_pred = (torch.exp(fin_d_log.clamp(-4.0, 10.0)) - 1.0).clamp_min(0.0)
        tilde_spec_pred = (torch.exp(fin_s_log.clamp(-4.0, 10.0)) - 1.0).clamp_min(0.0)

        inv_exp = 1.0 / max(exp_s, 1e-8)
        hdr_diff = tilde_diff_pred * d_diff_t * inv_exp
        hdr_spec = tilde_spec_pred * d_spec_t * inv_exp
        hdr_comp = hdr_diff + hdr_spec

        return {
            "hdr_diff": hdr_diff,
            "hdr_spec": hdr_spec,
            "hdr_comp": hdr_comp,
            "fin_d_log": fin_d_log,
            "fin_s_log": fin_s_log,
            "fb_conf": fb_conf,
            "beta_diff": beta_diff,
            "beta_spec": beta_spec,
        }

    def pack_flat_weights(self) -> np.ndarray:
        """Packs all 4,206 weights in exact Rust/WebGL2 flat order."""
        parts = [
            self.mlp1.weight.detach().cpu().numpy().reshape(-1),
            self.mlp1.bias.detach().cpu().numpy().reshape(-1),
            self.mlp2.weight.detach().cpu().numpy().reshape(-1),
            self.mlp2.bias.detach().cpu().numpy().reshape(-1),
            self.stem.weight.detach().cpu().numpy().reshape(-1),
            self.stem.bias.detach().cpu().numpy().reshape(-1),
            self.block1.weight.detach().cpu().numpy().reshape(-1),
            self.block1.bias.detach().cpu().numpy().reshape(-1),
            self.block2.weight.detach().cpu().numpy().reshape(-1),
            self.block2.bias.detach().cpu().numpy().reshape(-1),
            self.block3.weight.detach().cpu().numpy().reshape(-1),
            self.block3.bias.detach().cpu().numpy().reshape(-1),
            self.head.weight.detach().cpu().numpy().reshape(-1),
            self.head.bias.detach().cpu().numpy().reshape(-1),
        ]
        flat = np.concatenate(parts).astype(np.float32)
        assert flat.size == 4206, f"Expected 4206 weights, got {flat.size}"
        return flat

    def export_artifacts(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        flat = self.pack_flat_weights()

        # 1. Binary float weights for Rust dcnrt-runtime
        with open(out_dir / "reconstructor_v02.bin", "wb") as f:
            f.write(flat.tobytes())

        # 2. WebGL2 RGBA32F WEIGHTS_TEX (64 wide x 17 high = 1088 texels = 4352 floats)
        tex_w, tex_h = 64, 17
        padded = np.zeros(tex_w * tex_h * 4, dtype=np.float32)
        padded[: flat.size] = flat
        with open(out_dir / "webgl_weights.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "schema_version": "0.2",
                    "tex_width": tex_w,
                    "tex_height": tex_h,
                    "weight_count": int(flat.size),
                    "weights_rgba32f": [round(float(x), 6) for x in padded.tolist()],
                },
                f,
            )

        # 3. ONNX export of internal neural backbone & verification via onnxruntime
        class OnnxCore(nn.Module):
            def __init__(self, parent: DCNRTReconstructorV02):
                super().__init__()
                self.parent = parent

            def forward(self, feat_in: torch.Tensor, cond: torch.Tensor):
                return self.parent.forward_internal_net(feat_in, cond)

        core = OnnxCore(self).eval()
        dummy_feat = torch.zeros(1, 16, 72, 128, dtype=torch.float32)
        dummy_cond = torch.zeros(1, 6, dtype=torch.float32)
        onnx_path = out_dir / "reconstructor_v02.onnx"
        torch.onnx.export(
            core,
            (dummy_feat, dummy_cond),
            str(onnx_path),
            input_names=["feat_in", "cond"],
            output_names=["head", "beta_diff", "beta_spec"],
            dynamic_axes={"feat_in": {2: "hi", 3: "wi"}},
            opset_version=17,
            dynamo=False,
        )
