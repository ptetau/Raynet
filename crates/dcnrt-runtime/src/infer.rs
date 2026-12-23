//! Stage 5: Pure-Rust Dual-Resolution Recurrent Neural Reconstructor + Fallback Guard.
//! Exact mathematical match to Python DCNRTReconstructorV02 and WebGL2 GPU shaders.

use dcnrt_math::{clamp_f32, oct_decode, remodulate_split, demodulate_split, subpixel_phase_offset, Vec3};
use dcnrt_pack::FrameManifestV02;
use dcnrt_ray::FrameBuffers;
use dcnrt_sim::{FLAG_SSS, FLAG_TRANSMISSIVE};
use libm::{expf, fabsf, logf, sqrtf, tanhf};
use rayon::prelude::*;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const WEIGHT_COUNT: usize = 4206;

#[derive(Clone)]
pub struct ReconstructorWeights {
    pub data: Vec<f32>,
}

impl ReconstructorWeights {
    pub fn load_bin<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let mut f = File::open(path)?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;
        if bytes.len() < WEIGHT_COUNT * 4 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Weights file shorter than expected",
            ));
        }
        let mut data = Vec::with_capacity(WEIGHT_COUNT);
        for ch in bytes[..WEIGHT_COUNT * 4].chunks_exact(4) {
            data.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Ok(Self { data })
    }

    /// Sensible identity-like fallback initialization if weights haven't been loaded yet.
    pub fn default_identity() -> Self {
        Self {
            data: vec![0.0; WEIGHT_COUNT],
        }
    }
}

pub struct RuntimeHistory {
    pub width_t: usize,
    pub height_t: usize,
    pub diff_log: Vec<[f32; 3]>,
    pub spec_log: Vec<[f32; 3]>,
    pub valid: bool,
}

impl RuntimeHistory {
    pub fn new(width_t: usize, height_t: usize) -> Self {
        let n = width_t * height_t;
        Self {
            width_t,
            height_t,
            diff_log: vec![[0.0; 3]; n],
            spec_log: vec![[0.0; 3]; n],
            valid: false,
        }
    }
}

pub struct ReconstructedOutput {
    pub hdr_composite: Vec<[f32; 3]>,
    pub hdr_low_nearest: Vec<[f32; 3]>,
    pub fallback_mask: Vec<u8>,
}

pub struct RuntimeReconstructor {
    weights: ReconstructorWeights,
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + expf(-clamp_f32(x, -20.0, 20.0)))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-clamp_f32(x, -20.0, 20.0)))
}

impl RuntimeReconstructor {
    pub fn new(weights: ReconstructorWeights) -> Self {
        Self { weights }
    }

    pub fn reconstruct_frame(
        &self,
        buf: &FrameBuffers,
        manifest: &FrameManifestV02,
        hist: &mut RuntimeHistory,
    ) -> ReconstructedOutput {
        let wt = buf.width_t;
        let ht = buf.height_t;
        let wi = buf.width_i;
        let hi = buf.height_i;
        let s = buf.scale;
        let exp_s = manifest.exposure.exposure_scale;
        let exp_prev = manifest.exposure.prev_exposure_scale;
        let (dx, dy) = subpixel_phase_offset(manifest.timing.frame_index, s as u32);

        // 1. FiLM + Forget Gate MLP (6 -> 16 -> 18)
        let mut max_flux_delta = 0.0f32;
        for l in &manifest.lights {
            let d = fabsf(l.flux_delta_ratio);
            if d > max_flux_delta {
                max_flux_delta = d;
            }
        }
        let exp_ratio_diff = if exp_prev > 1e-6 {
            clamp_f32((exp_s - exp_prev) / exp_prev, -2.0, 2.0)
        } else {
            0.0
        };
        let cond = [
            manifest.illumination_step_score,
            clamp_f32(max_flux_delta, 0.0, 2.0),
            exp_ratio_diff,
            manifest.timing.shutter_open_ratio,
            manifest.camera.jitter_px[0],
            manifest.camera.jitter_px[1],
        ];
        let w = &self.weights.data;
        let mut h_mlp = [0.0f32; 16];
        for i in 0..16 {
            let mut acc = w[96 + i];
            for j in 0..6 {
                acc += w[i * 6 + j] * cond[j];
            }
            h_mlp[i] = silu(acc);
        }
        let mut mlp_out = [0.0f32; 18];
        let off_m2 = 112;
        for i in 0..18 {
            let mut acc = w[off_m2 + 18 * 16 + i];
            for j in 0..16 {
                acc += w[off_m2 + i * 16 + j] * h_mlp[j];
            }
            mlp_out[i] = acc;
        }
        let beta_diff = sigmoid(mlp_out[0]);
        let beta_spec = sigmoid(mlp_out[1]);
        let mut film_gamma = [1.0f32; 8];
        let mut film_beta = [0.0f32; 8];
        for c in 0..8 {
            film_gamma[c] = 1.0 + 0.5 * tanhf(mlp_out[2 + c]);
            film_beta[c] = mlp_out[10 + c];
        }

        // 2. Target-res demodulate scattered low-spp + warp diffuse & specular history
        let np_t = wt * ht;
        let mut base_diff_log = vec![[0.0f32; 3]; np_t];
        let mut base_spec_log = vec![[0.0f32; 3]; np_t];
        let mut hdr_low_nearest = vec![[0.0f32; 3]; np_t];
        let mut hist_diff_g = vec![[0.0f32; 3]; np_t];
        let mut hist_spec_g = vec![[0.0f32; 3]; np_t];
        let mut hist_diff_w = vec![[0.0f32; 3]; np_t];
        let mut hist_spec_w = vec![[0.0f32; 3]; np_t];
        let mut valid_mask = vec![0.0f32; np_t];

        // 1. Row-parallel demodulated active pixels at internal resolution
        let mut active_demod_diff = vec![[0.0f32; 3]; wi * hi];
        let mut active_demod_spec = vec![[0.0f32; 3]; wi * hi];
        active_demod_diff
            .par_chunks_mut(wi)
            .zip(active_demod_spec.par_chunks_mut(wi))
            .enumerate()
            .for_each(|(v, (row_d, row_s))| {
                let yt = v * s + dy as usize;
                let row_off_i = v * wi;
                let row_off_t = yt * wt;
                for u in 0..wi {
                    let xt = u * s + dx as usize;
                    let idx_t = row_off_t + xt;
                    let idx_i = row_off_i + u;
                    let ld = Vec3::from_array(buf.rgb_diff_low[idx_i]);
                    let ls = Vec3::from_array(buf.rgb_spec_low[idx_i]);
                    let norm_r = buf.normal_oct_rough[idx_t];
                    let n = oct_decode([norm_r[0], norm_r[1]]);
                    let flags = buf.material_entity_id[idx_t] & 0xF;
                    let (td, ts) = demodulate_split(
                        ld,
                        ls,
                        exp_s,
                        Vec3::from_array(buf.albedo_diff[idx_t]),
                        Vec3::from_array(buf.spec_f0[idx_t]),
                        norm_r[2],
                        clamp_f32(n.z.abs(), 0.2, 1.0),
                        (flags & FLAG_TRANSMISSIVE) != 0,
                        (flags & FLAG_SSS) != 0,
                        buf.mv_virtual_spec_conf[idx_t][3],
                    );
                    row_d[u] = [
                        logf(1.0 + td.x.max(0.0)),
                        logf(1.0 + td.y.max(0.0)),
                        logf(1.0 + td.z.max(0.0)),
                    ];
                    row_s[u] = [
                        logf(1.0 + ts.x.max(0.0)),
                        logf(1.0 + ts.y.max(0.0)),
                        logf(1.0 + ts.z.max(0.0)),
                    ];
                }
            });

        // 2. Row-parallel edge-aware joint-bilateral splat of low-spp + dual-MV history warp
        let active_diff_ref = &active_demod_diff;
        let active_spec_ref = &active_demod_spec;
        let hist_valid = hist.valid && !manifest.hard_cut_reset;
        let hist_diff_ref = &hist.diff_log;
        let hist_spec_ref = &hist.spec_log;

        base_diff_log
            .par_chunks_mut(wt)
            .zip(base_spec_log.par_chunks_mut(wt))
            .zip(hdr_low_nearest.par_chunks_mut(wt))
            .zip(hist_diff_g.par_chunks_mut(wt))
            .zip(hist_spec_g.par_chunks_mut(wt))
            .zip(hist_diff_w.par_chunks_mut(wt))
            .zip(hist_spec_w.par_chunks_mut(wt))
            .zip(valid_mask.par_chunks_mut(wt))
            .enumerate()
            .for_each(|(yt, (((((((r_bd, r_bs), r_low), r_hdg), r_hsg), r_hdw), r_hsw), r_val))| {
                let v_c = (yt / s).min(hi - 1);
                let row_off_t = yt * wt;
                for xt in 0..wt {
                    let idx_t = row_off_t + xt;
                    let u_c = (xt / s).min(wi - 1);
                    let low_idx_c = v_c * wi + u_c;
                    let ld_c = buf.rgb_diff_low[low_idx_c];
                    let ls_c = buf.rgb_spec_low[low_idx_c];
                    r_low[xt] = [ld_c[0] + ls_c[0], ld_c[1] + ls_c[1], ld_c[2] + ls_c[2]];

                    let z_c = buf.depth_linear_grad[idx_t][0];
                    let inv_z = 1.0 / (z_c + 0.1);
                    let n_c = oct_decode([buf.normal_oct_rough[idx_t][0], buf.normal_oct_rough[idx_t][1]]);
                    let mut w_sum = 0.0f32;
                    let mut acc_d = [0.0f32; 3];
                    let mut acc_s = [0.0f32; 3];
                    for dv in -1isize..=1 {
                        let vn = (v_c as isize + dv).clamp(0, hi as isize - 1) as usize;
                        let sy = vn * s + dy as usize;
                        let dyp = sy as f32 - yt as f32;
                        let dyp2 = dyp * dyp;
                        let vn_off_t = sy * wt;
                        let vn_off_i = vn * wi;
                        for du in -1isize..=1 {
                            let un = (u_c as isize + du).clamp(0, wi as isize - 1) as usize;
                            let sx = un * s + dx as usize;
                            let sidx_t = vn_off_t + sx;
                            let sidx_i = vn_off_i + un;
                            let z_n = buf.depth_linear_grad[sidx_t][0];
                            let n_n = oct_decode([buf.normal_oct_rough[sidx_t][0], buf.normal_oct_rough[sidx_t][1]]);
                            let dz = fabsf(z_n - z_c) * inv_z;
                            let ndot = n_c.dot(n_n).max(0.0);
                            let dxp = sx as f32 - xt as f32;
                            let dist2 = (dxp * dxp + dyp2) * 0.25;
                            let weight = expf(-dz * 12.0 - dist2) * (ndot * ndot + 0.01);
                            w_sum += weight;
                            let ad = active_diff_ref[sidx_i];
                            let as_ = active_spec_ref[sidx_i];
                            acc_d[0] += ad[0] * weight;
                            acc_d[1] += ad[1] * weight;
                            acc_d[2] += ad[2] * weight;
                            acc_s[0] += as_[0] * weight;
                            acc_s[1] += as_[1] * weight;
                            acc_s[2] += as_[2] * weight;
                        }
                    }
                    let inv_w = if w_sum > 1e-6 { 1.0 / w_sum } else { 1.0 };
                    r_bd[xt] = [acc_d[0] * inv_w, acc_d[1] * inv_w, acc_d[2] * inv_w];
                    r_bs[xt] = [acc_s[0] * inv_w, acc_s[1] * inv_w, acc_s[2] * inv_w];

                    let dis_conf = ((buf.disocclusion_flags_mask[idx_t] >> 8) as f32) * (1.0 / 255.0);
                    let v_ok = if hist_valid { dis_conf } else { 0.0 };
                    r_val[xt] = v_ok;

                    if v_ok > 0.01 {
                        let mv_b = buf.mv_backward[idx_t];
                        let mv_vs = buf.mv_virtual_spec_conf[idx_t];
                        let c_sp = mv_vs[2];
                        let mvs_x = mv_b[0] + (mv_vs[0] - mv_b[0]) * c_sp;
                        let mvs_y = mv_b[1] + (mv_vs[1] - mv_b[1]) * c_sp;

                        let hd = sample_bilinear(hist_diff_ref, wt, ht, xt as f32 + mv_b[0], yt as f32 + mv_b[1]);
                        let hs = sample_bilinear(hist_spec_ref, wt, ht, xt as f32 + mvs_x, yt as f32 + mvs_y);
                        r_hdw[xt] = hd;
                        r_hsw[xt] = hs;
                        let keep_d = 1.0 - beta_diff;
                        let keep_s = 1.0 - beta_spec;
                        r_hdg[xt] = [hd[0] * keep_d, hd[1] * keep_d, hd[2] * keep_d];
                        r_hsg[xt] = [hs[0] * keep_s, hs[1] * keep_s, hs[2] * keep_s];
                    }
                }
            });

        // 3. Row-parallel 16-ch internal tensor build at W_I x H_I
        let np_i = wi * hi;
        let mut feat_in = vec![[0.0f32; 16]; np_i];
        let hdg_ref = &hist_diff_g;
        let hsg_ref = &hist_spec_g;
        let val_ref = &valid_mask;
        let inv_s2 = 1.0 / ((s * s) as f32);
        feat_in
            .par_chunks_mut(wi)
            .enumerate()
            .for_each(|(v, row_f)| {
                let yt = v * s + dy as usize;
                let y_base = (yt.min(ht - s) / s) * s;
                let row_off_i = v * wi;
                let row_off_t = yt * wt;
                for u in 0..wi {
                    let idx_i = row_off_i + u;
                    let xt = u * s + dx as usize;
                    let idx_t = row_off_t + xt;
                    let x_base = (xt.min(wt - s) / s) * s;
                    let mut f = [0.0f32; 16];
                    f[0..3].copy_from_slice(&active_diff_ref[idx_i]);
                    f[3..6].copy_from_slice(&active_spec_ref[idx_i]);

                    let mut hd_avg = [0.0f32; 3];
                    let mut hs_avg = [0.0f32; 3];
                    let mut v_avg = 0.0f32;
                    for sy in 0..s {
                        let py_off = (y_base + sy) * wt;
                        for sx in 0..s {
                            let p = py_off + (x_base + sx);
                            let hg = hdg_ref[p];
                            let sg = hsg_ref[p];
                            hd_avg[0] += hg[0];
                            hd_avg[1] += hg[1];
                            hd_avg[2] += hg[2];
                            hs_avg[0] += sg[0];
                            hs_avg[1] += sg[1];
                            hs_avg[2] += sg[2];
                            v_avg += val_ref[p];
                        }
                    }
                    f[6] = hd_avg[0] * inv_s2;
                    f[7] = hd_avg[1] * inv_s2;
                    f[8] = hd_avg[2] * inv_s2;
                    f[9] = hs_avg[0] * inv_s2;
                    f[10] = hs_avg[1] * inv_s2;
                    f[11] = hs_avg[2] * inv_s2;
                    let nr = buf.normal_oct_rough[idx_t];
                    let nw = oct_decode([nr[0], nr[1]]);
                    f[12] = nw.x;
                    f[13] = nw.y;
                    f[14] = nr[2];
                    f[15] = v_avg * inv_s2;
                    row_f[u] = f;
                }
            });

        // 4. Stem (16 -> 8, k=3, d=1) + FiLM
        let off_stem = 418;
        let mut z0 = conv2d_16_to_8(&feat_in, wi, hi, &w[off_stem..off_stem + 1160], &film_gamma, &film_beta);

        // 5. Three Dilated Residual Blocks (d=1, d=2, d=4; 8 -> 8)
        let off_b1 = off_stem + 1160;
        let z1 = conv2d_8_to_8_res(&z0, wi, hi, 1, &w[off_b1..off_b1 + 584]);
        let off_b2 = off_b1 + 584;
        let z2 = conv2d_8_to_8_res(&z1, wi, hi, 2, &w[off_b2..off_b2 + 584]);
        let off_b3 = off_b2 + 584;
        let z3 = conv2d_8_to_8_res(&z2, wi, hi, 4, &w[off_b3..off_b3 + 584]);
        z0.clear();

        // 6. Head (8 -> 12, k=3, d=1)
        let off_head = off_b3 + 584;
        let head = conv2d_8_to_12(&z3, wi, hi, &w[off_head..off_head + 876]);

        // 7. Row-parallel target-res joint-bilateral upsampling + convex blend + fallback_mask + remodulation
        let mut hdr_composite = vec![[0.0f32; 3]; np_t];
        let mut fallback_mask = vec![0u8; np_t];
        let mut next_diff_log = vec![[0.0f32; 3]; np_t];
        let mut next_spec_log = vec![[0.0f32; 3]; np_t];

        let bd_ref = &base_diff_log;
        let bs_ref = &base_spec_log;
        let hdw_ref = &hist_diff_w;
        let hsw_ref = &hist_spec_w;
        let head_ref = &head;
        let inv_s = 1.0 / (s as f32);
        let max_mv_fb = 0.20 * (wt as f32);

        hdr_composite
            .par_chunks_mut(wt)
            .zip(fallback_mask.par_chunks_mut(wt))
            .zip(next_diff_log.par_chunks_mut(wt))
            .zip(next_spec_log.par_chunks_mut(wt))
            .enumerate()
            .for_each(|(yt, (((r_hdr, r_fb), r_nd), r_ns))| {
                let v_f = (yt as f32 + 0.5) * inv_s - 0.5;
                let v0 = (v_f.floor() as isize).clamp(0, hi as isize - 1) as usize;
                let row_off_t = yt * wt;
                for xt in 0..wt {
                    let idx_t = row_off_t + xt;
                    let u_f = (xt as f32 + 0.5) * inv_s - 0.5;
                    let u0 = (u_f.floor() as isize).clamp(0, wi as isize - 1) as usize;

                    let z_c = buf.depth_linear_grad[idx_t][0];
                    let inv_z = 1.0 / (z_c + 0.1);
                    let n_c = oct_decode([buf.normal_oct_rough[idx_t][0], buf.normal_oct_rough[idx_t][1]]);
                    let mut h_pred = [0.0f32; 12];
                    let mut w_sum = 0.0f32;
                    for dv in 0..=1usize {
                        let vn = (v0 + dv).min(hi - 1);
                        let sy = (vn * s + dy as usize).min(ht - 1);
                        let bil_v = (1.0 - fabsf(v_f - vn as f32)).max(0.1);
                        let vn_off_t = sy * wt;
                        let vn_off_i = vn * wi;
                        for du in 0..=1usize {
                            let un = (u0 + du).min(wi - 1);
                            let sx = (un * s + dx as usize).min(wt - 1);
                            let sidx_t = vn_off_t + sx;
                            let z_n = buf.depth_linear_grad[sidx_t][0];
                            let n_n = oct_decode([buf.normal_oct_rough[sidx_t][0], buf.normal_oct_rough[sidx_t][1]]);
                            let dz = fabsf(z_n - z_c) * inv_z;
                            let ndot = n_c.dot(n_n).max(0.0);
                            let bil = (1.0 - fabsf(u_f - un as f32)).max(0.1) * bil_v;
                            let weight = bil * expf(-dz * 10.0) * (ndot * ndot + 0.02);
                            w_sum += weight;
                            let hv = head_ref[vn_off_i + un];
                            for c in 0..12 {
                                h_pred[c] += hv[c] * weight;
                            }
                        }
                    }
                    let inv_w = if w_sum > 1e-6 { 1.0 / w_sum } else { 1.0 };
                    for c in 0..12 {
                        h_pred[c] *= inv_w;
                    }

                    let gamma_d = sigmoid(h_pred[0]);
                    let gamma_s = sigmoid(h_pred[4]);
                    let v_m = val_ref[idx_t];
                    let blend_d = sigmoid(h_pred[8]) * v_m * (1.0 - beta_diff);
                    let blend_s = sigmoid(h_pred[9]) * v_m * (1.0 - beta_spec);
                    let fb_conf = sigmoid(h_pred[10]);

                    let mv_b = buf.mv_backward[idx_t];
                    let mv_len = sqrtf(mv_b[0] * mv_b[0] + mv_b[1] * mv_b[1]);

                    let bdl = bd_ref[idx_t];
                    let bsl = bs_ref[idx_t];
                    let hdw = hdw_ref[idx_t];
                    let hsw = hsw_ref[idx_t];
                    let mut fin_d = [0.0f32; 3];
                    let mut fin_s = [0.0f32; 3];
                    for c in 0..3 {
                        let raw_d = gamma_d * bdl[c] + h_pred[1 + c];
                        let raw_s = gamma_s * bsl[c] + h_pred[5 + c];
                        fin_d[c] = raw_d * (1.0 - blend_d) + hdw[c] * blend_d;
                        fin_s[c] = raw_s * (1.0 - blend_s) + hsw[c] * blend_s;
                    }

                    let bad_num = !fin_d.iter().all(|v| v.is_finite()) || !fin_s.iter().all(|v| v.is_finite());
                    if mv_len > max_mv_fb || bad_num || fb_conf < 0.05 {
                        r_fb[xt] = 1;
                        fin_d = atrous_fallback(bd_ref, buf, xt, yt, wt, ht);
                        fin_s = atrous_fallback(bs_ref, buf, xt, yt, wt, ht);
                    }

                    r_nd[xt] = fin_d;
                    r_ns[xt] = fin_s;

                    let td = Vec3::new(
                        (expf(clamp_f32(fin_d[0], -4.0, 10.0)) - 1.0).max(0.0),
                        (expf(clamp_f32(fin_d[1], -4.0, 10.0)) - 1.0).max(0.0),
                        (expf(clamp_f32(fin_d[2], -4.0, 10.0)) - 1.0).max(0.0),
                    );
                    let ts = Vec3::new(
                        (expf(clamp_f32(fin_s[0], -4.0, 10.0)) - 1.0).max(0.0),
                        (expf(clamp_f32(fin_s[1], -4.0, 10.0)) - 1.0).max(0.0),
                        (expf(clamp_f32(fin_s[2], -4.0, 10.0)) - 1.0).max(0.0),
                    );

                    let flags = buf.material_entity_id[idx_t] & 0xF;
                    let nr = buf.normal_oct_rough[idx_t];
                    let hdr = remodulate_split(
                        td,
                        ts,
                        exp_s,
                        Vec3::from_array(buf.albedo_diff[idx_t]),
                        Vec3::from_array(buf.spec_f0[idx_t]),
                        nr[2],
                        clamp_f32(n_c.z.abs(), 0.2, 1.0),
                        (flags & FLAG_TRANSMISSIVE) != 0,
                        (flags & FLAG_SSS) != 0,
                        buf.mv_virtual_spec_conf[idx_t][3],
                    );
                    r_hdr[xt] = hdr.to_array();
                }
            });

        hist.diff_log = next_diff_log;
        hist.spec_log = next_spec_log;
        hist.valid = true;

        ReconstructedOutput {
            hdr_composite,
            hdr_low_nearest,
            fallback_mask,
        }
    }
}

fn atrous_fallback(buf_log: &[[f32; 3]], gbuf: &FrameBuffers, x: usize, y: usize, w: usize, h: usize) -> [f32; 3] {
    let idx_c = y * w + x;
    let z_c = gbuf.depth_linear_grad[idx_c][0];
    let mut acc = [0.0f32; 3];
    let mut ws = 0.0f32;
    let taps: [(isize, isize, f32); 5] = [(0, 0, 0.4), (-2, 0, 0.15), (2, 0, 0.15), (0, -2, 0.15), (0, 2, 0.15)];
    for &(dx, dy, kw) in &taps {
        let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
        let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
        let idx_n = ny * w + nx;
        let dz = fabsf(gbuf.depth_linear_grad[idx_n][0] - z_c) / (z_c + 0.1);
        let weight = kw * expf(-dz * 10.0);
        ws += weight;
        for c in 0..3 {
            acc[c] += buf_log[idx_n][c] * weight;
        }
    }
    let inv = if ws > 1e-6 { 1.0 / ws } else { 1.0 };
    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
}

fn sample_bilinear(img: &[[f32; 3]], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let xc = clamp_f32(x, 0.0, (w - 1) as f32);
    let yc = clamp_f32(y, 0.0, (h - 1) as f32);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = xc - (x0 as f32);
    let fy = yc - (y0 as f32);
    let p00 = img[y0 * w + x0];
    let p10 = img[y0 * w + x1];
    let p01 = img[y1 * w + x0];
    let p11 = img[y1 * w + x1];
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let a = p00[c] + (p10[c] - p00[c]) * fx;
        let b = p01[c] + (p11[c] - p01[c]) * fx;
        out[c] = a + (b - a) * fy;
    }
    out
}

fn conv2d_16_to_8(
    inp: &[[f32; 16]],
    w_dim: usize,
    h_dim: usize,
    weights: &[f32],
    film_gamma: &[f32; 8],
    film_beta: &[f32; 8],
) -> Vec<[f32; 8]> {
    let b_off = 8 * 16 * 9;
    let mut bias = [0.0f32; 8];
    bias.copy_from_slice(&weights[b_off..b_off + 8]);

    // Pack weights into L1-resident [k][ic][oc] so inner oc=0..8 maps to one AVX2 ymm vector.
    let mut wt = [[[0.0f32; 8]; 16]; 9];
    for oc in 0..8 {
        let wb = oc * 16 * 9;
        for ic in 0..16 {
            for k in 0..9 {
                wt[k][ic][oc] = weights[wb + ic * 9 + k];
            }
        }
    }

    let mut out = vec![[0.0f32; 8]; w_dim * h_dim];
    out.par_chunks_mut(w_dim).enumerate().for_each(|(y, row)| {
        for x in 0..w_dim {
            let mut acc = bias;
            for ky in 0..3usize {
                let sy = (y as isize + ky as isize - 1).clamp(0, h_dim as isize - 1) as usize;
                let row_off = sy * w_dim;
                for kx in 0..3usize {
                    let sx = (x as isize + kx as isize - 1).clamp(0, w_dim as isize - 1) as usize;
                    let pix = &inp[row_off + sx];
                    let wk = &wt[ky * 3 + kx];
                    for ic in 0..16 {
                        let p = pix[ic];
                        let wr = &wk[ic];
                        for oc in 0..8 {
                            acc[oc] += p * wr[oc];
                        }
                    }
                }
            }
            for oc in 0..8 {
                acc[oc] = silu(acc[oc]) * film_gamma[oc] + film_beta[oc];
            }
            row[x] = acc;
        }
    });
    out
}

fn conv2d_8_to_8_res(
    inp: &[[f32; 8]],
    w_dim: usize,
    h_dim: usize,
    dilation: isize,
    weights: &[f32],
) -> Vec<[f32; 8]> {
    let b_off = 8 * 8 * 9;
    let mut bias = [0.0f32; 8];
    bias.copy_from_slice(&weights[b_off..b_off + 8]);

    let mut wt = [[[0.0f32; 8]; 8]; 9];
    for oc in 0..8 {
        let wb = oc * 8 * 9;
        for ic in 0..8 {
            for k in 0..9 {
                wt[k][ic][oc] = weights[wb + ic * 9 + k];
            }
        }
    }

    let mut out = vec![[0.0f32; 8]; w_dim * h_dim];
    out.par_chunks_mut(w_dim).enumerate().for_each(|(y, row)| {
        let y_off = y * w_dim;
        for x in 0..w_dim {
            let mut acc = bias;
            for ky in 0..3isize {
                let sy = (y as isize + (ky - 1) * dilation).clamp(0, h_dim as isize - 1) as usize;
                let row_off = sy * w_dim;
                for kx in 0..3isize {
                    let sx = (x as isize + (kx - 1) * dilation).clamp(0, w_dim as isize - 1) as usize;
                    let pix = &inp[row_off + sx];
                    let wk = &wt[(ky * 3 + kx) as usize];
                    for ic in 0..8 {
                        let p = pix[ic];
                        let wr = &wk[ic];
                        for oc in 0..8 {
                            acc[oc] += p * wr[oc];
                        }
                    }
                }
            }
            let center = &inp[y_off + x];
            for oc in 0..8 {
                acc[oc] = center[oc] + silu(acc[oc]);
            }
            row[x] = acc;
        }
    });
    out
}

fn conv2d_8_to_12(inp: &[[f32; 8]], w_dim: usize, h_dim: usize, weights: &[f32]) -> Vec<[f32; 12]> {
    let b_off = 12 * 8 * 9;
    let mut bias = [0.0f32; 12];
    bias.copy_from_slice(&weights[b_off..b_off + 12]);

    let mut wt = [[[0.0f32; 12]; 8]; 9];
    for oc in 0..12 {
        let wb = oc * 8 * 9;
        for ic in 0..8 {
            for k in 0..9 {
                wt[k][ic][oc] = weights[wb + ic * 9 + k];
            }
        }
    }

    let mut out = vec![[0.0f32; 12]; w_dim * h_dim];
    out.par_chunks_mut(w_dim).enumerate().for_each(|(y, row)| {
        for x in 0..w_dim {
            let mut acc = bias;
            for ky in 0..3usize {
                let sy = (y as isize + ky as isize - 1).clamp(0, h_dim as isize - 1) as usize;
                let row_off = sy * w_dim;
                for kx in 0..3usize {
                    let sx = (x as isize + kx as isize - 1).clamp(0, w_dim as isize - 1) as usize;
                    let pix = &inp[row_off + sx];
                    let wk = &wt[ky * 3 + kx];
                    for ic in 0..8 {
                        let p = pix[ic];
                        let wr = &wk[ic];
                        for oc in 0..12 {
                            acc[oc] += p * wr[oc];
                        }
                    }
                }
            }
            row[x] = acc;
        }
    });
    out
}
