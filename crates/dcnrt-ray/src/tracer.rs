//! Stage 2b: Target-Subpixel Phase-Coupled Split-Lobe Unbiased Gather Path Tracer.
//! - Zero cross-thread atomicAdd operations: strict sequential per-pixel sample accumulation.
//! - Bit-exact online/offline prefix snapshot at sample_idx = low_spp - 1 on active phase pixels.
//! - Roughness- & transmissive-aware unbiased Russian roulette matching v0.2 Section 2.4.

use crate::bvh::DeterministicBvh;
use crate::gbuffer::{camera_ray_at_target_px, extract_gbuffers, FrameBuffers};
use crate::material::{
    build_onb, eval_ggx_brdf_pdf, eval_pattern_albedo, fresnel_dielectric, fresnel_schlick,
    refract_dir, sample_cosine_hemisphere, sample_ggx_vndf,
};
use dcnrt_math::{
    clamp_f32, philox4x32_10, subpixel_phase_offset, Vec3, DIM_BSDF_DIR, DIM_BSDF_LOBE,
    DIM_FILTER_X, DIM_NEE_LIGHT, DIM_NEE_U, DIM_RR, DIM_SHUTTER,
};
use dcnrt_sim::{
    LightState, SimWorld, SubstepWindow, FLAG_CONDUCTOR, FLAG_SSS, FLAG_TRANSMISSIVE,
};
use libm::{cosf, fabsf, sinf, sqrtf};
use rayon::prelude::*;

const PI: f32 = core::f32::consts::PI;

#[derive(Copy, Clone, Debug)]
pub struct RenderConfig {
    pub width_t: usize,
    pub height_t: usize,
    pub scale: usize,
    pub low_spp: u32,
    pub high_spp: u32,
    pub shutter_ratio: f32,
    pub max_bounces: u32,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            width_t: 640,
            height_t: 360,
            scale: 2,
            low_spp: 2,
            high_spp: 128,
            shutter_ratio: 0.0,
            max_bounces: 10,
        }
    }
}

pub fn render_online_low(
    world: &SimWorld,
    window: &SubstepWindow,
    cfg: &RenderConfig,
) -> FrameBuffers {
    let bvh = DeterministicBvh::build(&world.bodies, if cfg.shutter_ratio > 0.0 { Some(window) } else { None });
    let mut buf = FrameBuffers::allocate(cfg.width_t, cfg.height_t, cfg.scale, false);
    extract_gbuffers(world, &bvh, window, cfg.shutter_ratio, cfg.width_t, cfg.height_t, &mut buf);

    let (dx, dy) = subpixel_phase_offset(world.frame_index, cfg.scale as u32);
    let w_i = buf.width_i;
    let h_i = buf.height_i;
    let low_spp = cfg.low_spp.max(1);

    let rows: Vec<usize> = (0..h_i).collect();
    let rendered_rows: Vec<Vec<([f32; 3], [f32; 3])>> = rows
        .par_iter()
        .map(|&v| {
            let mut row = Vec::with_capacity(w_i);
            for u in 0..w_i {
                let x_t = u * cfg.scale + dx as usize;
                let y_t = v * cfg.scale + dy as usize;
                let mut sum_diff = Vec3::ZERO;
                let mut sum_spec = Vec3::ZERO;
                for s in 0..low_spp {
                    let (ld, ls) = trace_pixel_sample(world, &bvh, window, cfg, x_t as u32, y_t as u32, s);
                    sum_diff += ld;
                    sum_spec += ls;
                }
                let inv = 1.0 / (low_spp as f32);
                row.push(((sum_diff * inv).to_array(), (sum_spec * inv).to_array()));
            }
            row
        })
        .collect();

    for (v, row) in rendered_rows.into_iter().enumerate() {
        for (u, (ld, ls)) in row.into_iter().enumerate() {
            let idx_i = v * w_i + u;
            buf.rgb_diff_low[idx_i] = ld;
            buf.rgb_spec_low[idx_i] = ls;
        }
    }
    buf
}

pub fn render_offline_coupled(
    world: &SimWorld,
    window: &SubstepWindow,
    cfg: &RenderConfig,
) -> FrameBuffers {
    let bvh = DeterministicBvh::build(&world.bodies, if cfg.shutter_ratio > 0.0 { Some(window) } else { None });
    let mut buf = FrameBuffers::allocate(cfg.width_t, cfg.height_t, cfg.scale, true);
    extract_gbuffers(world, &bvh, window, cfg.shutter_ratio, cfg.width_t, cfg.height_t, &mut buf);

    let (dx, dy) = subpixel_phase_offset(world.frame_index, cfg.scale as u32);
    let low_spp = cfg.low_spp.max(1);
    let high_spp = cfg.high_spp.max(low_spp);

    let rows: Vec<usize> = (0..cfg.height_t).collect();
    let rendered_rows: Vec<Vec<([f32; 3], [f32; 3], Option<([f32; 3], [f32; 3])>)>> = rows
        .par_iter()
        .map(|&y_t| {
            let mut row = Vec::with_capacity(cfg.width_t);
            let active_y = (y_t % cfg.scale) == dy as usize;
            for x_t in 0..cfg.width_t {
                let active = active_y && ((x_t % cfg.scale) == dx as usize);
                let mut sum_diff = Vec3::ZERO;
                let mut sum_spec = Vec3::ZERO;
                let mut low_snap: Option<([f32; 3], [f32; 3])> = None;

                for s in 0..high_spp {
                    let (ld, ls) = trace_pixel_sample(world, &bvh, window, cfg, x_t as u32, y_t as u32, s);
                    sum_diff += ld;
                    sum_spec += ls;
                    if active && (s + 1 == low_spp) {
                        let inv_low = 1.0 / (low_spp as f32);
                        low_snap = Some(((sum_diff * inv_low).to_array(), (sum_spec * inv_low).to_array()));
                    }
                }
                let inv_high = 1.0 / (high_spp as f32);
                row.push(((sum_diff * inv_high).to_array(), (sum_spec * inv_high).to_array(), low_snap));
            }
            row
        })
        .collect();

    let w_i = buf.width_i;
    for (y_t, row) in rendered_rows.into_iter().enumerate() {
        for (x_t, (hd, hs, low_snap)) in row.into_iter().enumerate() {
            let idx_t = y_t * cfg.width_t + x_t;
            buf.rgb_diff_high[idx_t] = hd;
            buf.rgb_spec_high[idx_t] = hs;
            if let Some((ld, ls)) = low_snap {
                let u = x_t / cfg.scale;
                let v = y_t / cfg.scale;
                let idx_i = v * w_i + u;
                buf.rgb_diff_low[idx_i] = ld;
                buf.rgb_spec_low[idx_i] = ls;
            }
        }
    }
    buf
}

fn trace_pixel_sample(
    world: &SimWorld,
    bvh: &DeterministicBvh,
    window: &SubstepWindow,
    cfg: &RenderConfig,
    x_t: u32,
    y_t: u32,
    sample_idx: u32,
) -> (Vec3, Vec3) {
    let w_t = cfg.width_t as u32;
    let pix_lin = y_t * w_t + x_t;
    let frame_idx = world.frame_index;
    let seed = world.seed;

    // Sample 0 with shutter_ratio == 0 matches primary visibility jitter; sample >= 1 adds stratified tent/box jitter
    let (jx, jy) = if sample_idx == 0 && cfg.shutter_ratio <= 0.0 {
        (world.camera.jitter_px[0], world.camera.jitter_px[1])
    } else {
        let u_filt = philox4x32_10(frame_idx, pix_lin, sample_idx, 0, DIM_FILTER_X, seed);
        (u_filt[0] - 0.5, u_filt[1] - 0.5)
    };

    let tau_norm = if cfg.shutter_ratio > 0.0 {
        let u_sh = philox4x32_10(frame_idx, pix_lin, sample_idx, 0, DIM_SHUTTER, seed)[0];
        1.0 - (1.0 - u_sh) * cfg.shutter_ratio
    } else {
        1.0
    };

    let cam_pose_pos = world.prev_camera.pos_world.lerp(world.camera.pos_world, tau_norm);
    let (ro_base, rd) = camera_ray_at_target_px(
        world.camera.inv_view_proj,
        world.camera.pos_world,
        (x_t as f32) + 0.5 + jx,
        (y_t as f32) + 0.5 + jy,
        cfg.width_t as f32,
        cfg.height_t as f32,
    );
    let ro = cam_pose_pos + (ro_base - world.camera.pos_world);

    let mut rad_diff = Vec3::ZERO;
    let mut rad_spec = Vec3::ZERO;
    let mut throughput = Vec3::ONE;
    let mut cur_ro = ro;
    let mut cur_rd = rd;
    let mut is_primary_spec_route: Option<bool> = None; // None before primary hit, Some(true)=spec, Some(false)=diff
    let mut prev_was_delta = true; // camera ray behaves like delta for area light visibility
    let mut prev_bsdf_pdf = 1.0f32;
    let win_opt = if cfg.shutter_ratio > 0.0 { Some(window) } else { None };

    for bounce in 0..cfg.max_bounces {
        let scene_hit = bvh.trace_closest(&world.bodies, win_opt, tau_norm, cur_ro, cur_rd, world.camera.far_z);
        let t_scene = scene_hit.as_ref().map(|h| h.t).unwrap_or(world.camera.far_z);

        // Intersect analytical area light discs (type 0 & 2) so reflections & MIS are exact!
        if let Some((_t_l, le, l_pdf)) = intersect_area_lights(&world.lights, cur_ro, cur_rd, t_scene) {
            let mis = if prev_was_delta {
                1.0
            } else {
                power_mis(prev_bsdf_pdf, l_pdf)
            };
            let contrib = throughput.hadamard(le) * mis;
            match is_primary_spec_route {
                None | Some(true) => rad_spec += contrib,
                Some(false) => rad_diff += contrib,
            }
            break;
        }

        let Some(hit) = scene_hit else {
            let sky = eval_sky(world, cur_rd);
            let contrib = throughput.hadamard(sky);
            match is_primary_spec_route {
                None | Some(true) => rad_spec += contrib,
                Some(false) => rad_diff += contrib,
            }
            break;
        };

        let body = &world.bodies[hit.body_idx];
        let mat = &body.material;
        let wo = -cur_rd;
        let front_face = cur_rd.dot(hit.normal_world) < 0.0;
        let n = if front_face { hit.normal_world } else { -hit.normal_world };

        let is_transmissive = (mat.flags & FLAG_TRANSMISSIVE) != 0;
        let is_conductor = (mat.flags & FLAG_CONDUCTOR) != 0;
        let is_sss = (mat.flags & FLAG_SSS) != 0;

        let u_lobe = philox4x32_10(frame_idx, pix_lin, sample_idx, bounce, DIM_BSDF_LOBE, seed)[0];
        let u_dir = philox4x32_10(frame_idx, pix_lin, sample_idx, bounce, DIM_BSDF_DIR, seed);

        if is_transmissive {
            if bounce == 0 {
                is_primary_spec_route = Some(true);
            }
            let eta = if front_face { 1.0 / mat.ior } else { mat.ior };
            let cos_i = clamp_f32(wo.dot(n), 0.0, 1.0);
            let fr = fresnel_dielectric(cos_i, if front_face { 1.0 } else { mat.ior }, if front_face { mat.ior } else { 1.0 });
            // Beer-Lambert subtle acrylic absorption inside dielectric
            if !front_face {
                let tint = Vec3::new(
                    libm::expf(-0.04 * hit.t),
                    libm::expf(-0.015 * hit.t),
                    libm::expf(-0.01 * hit.t),
                );
                throughput = throughput.hadamard(tint);
            }
            if u_lobe < fr {
                // Reflection
                cur_rd = (cur_rd - n * (2.0 * cur_rd.dot(n))).normalize_or(n);
                cur_ro = hit.hit_world + n * 1e-3;
            } else if let Some(refr) = refract_dir(cur_rd, n, eta) {
                // Perturb slightly for frosted acrylic if roughness > 0.03
                cur_rd = if mat.roughness > 0.035 {
                    let jit = sample_cosine_hemisphere(refr, u_dir[0], u_dir[1]);
                    refr.lerp(jit, mat.roughness * 0.5).normalize_or(refr)
                } else {
                    refr
                };
                cur_ro = hit.hit_world - n * 1e-3;
            } else {
                // Total Internal Reflection
                cur_rd = (cur_rd - n * (2.0 * cur_rd.dot(n))).normalize_or(n);
                cur_ro = hit.hit_world + n * 1e-3;
            }
            prev_was_delta = mat.roughness <= 0.035;
            prev_bsdf_pdf = 1.0;

            if bounce >= 2 {
                if !russian_roulette(frame_idx, pix_lin, sample_idx, bounce, seed, &mut throughput, mat.roughness, true) {
                    break;
                }
            }
            continue;
        }

        if is_conductor {
            if bounce == 0 {
                is_primary_spec_route = Some(true);
            }
            // Conductors: evaluate NEE for glossy metals + GGX VNDF reflection bounce
            if mat.roughness > 0.025 {
                let nee = sample_nee_conductor(
                    world, bvh, win_opt, tau_norm, hit.hit_world, n, wo, mat.spec_f0, mat.roughness,
                    frame_idx, pix_lin, sample_idx, bounce, seed,
                );
                let contrib = throughput.hadamard(nee);
                if bounce == 0 || matches!(is_primary_spec_route, Some(true)) {
                    rad_spec += contrib;
                } else {
                    rad_diff += contrib;
                }
            }
            let (wi, pdf, g_ratio, h_world) = sample_ggx_vndf(n, wo, mat.roughness, u_dir[0], u_dir[1]);
            if pdf <= 1e-6 || g_ratio <= 0.0 {
                break;
            }
            let f = fresnel_schlick(mat.spec_f0, clamp_f32(wo.dot(h_world), 0.0, 1.0));
            throughput = throughput.hadamard(f * g_ratio);
            cur_ro = hit.hit_world + n * 1e-3;
            cur_rd = wi;
            prev_was_delta = mat.roughness <= 0.025;
            prev_bsdf_pdf = pdf;

            if bounce >= 2 {
                if !russian_roulette(frame_idx, pix_lin, sample_idx, bounce, seed, &mut throughput, mat.roughness, false) {
                    break;
                }
            }
            continue;
        }

        // Dielectric coated diffuse / ceramic / domino wood / SSS silicone
        let albedo_raw = eval_pattern_albedo(mat, hit.hit_local, hit.hit_world, body.entity_id);
        let albedo = if is_sss {
            albedo_raw * 0.90 + Vec3::new(0.08, 0.02, 0.015)
        } else {
            albedo_raw
        };
        let ndv = clamp_f32(wo.dot(n), 1e-4, 1.0);
        let f_coat = fresnel_schlick(mat.spec_f0, ndv);
        let spec_prob = clamp_f32(f_coat.max_component(), 0.04, 0.60);

        // NEE direct lighting separated into diffuse vs specular coat!
        let (nee_diff, nee_spec) = sample_nee_coated_diffuse(
            world, bvh, win_opt, tau_norm, hit.hit_world, n, wo, albedo, mat.spec_f0, mat.roughness,
            frame_idx, pix_lin, sample_idx, bounce, seed,
        );
        if bounce == 0 {
            rad_diff += throughput.hadamard(nee_diff);
            rad_spec += throughput.hadamard(nee_spec);
        } else if matches!(is_primary_spec_route, Some(true)) {
            rad_spec += throughput.hadamard(nee_diff + nee_spec);
        } else {
            rad_diff += throughput.hadamard(nee_diff + nee_spec);
        }

        // Sample indirect BSDF lobe
        if u_lobe < spec_prob {
            if bounce == 0 {
                is_primary_spec_route = Some(true);
            }
            let (wi, pdf, g_ratio, h_world) = sample_ggx_vndf(n, wo, mat.roughness, u_dir[0], u_dir[1]);
            if pdf <= 1e-6 || g_ratio <= 0.0 {
                break;
            }
            let f = fresnel_schlick(mat.spec_f0, clamp_f32(wo.dot(h_world), 0.0, 1.0));
            throughput = throughput.hadamard(f * (g_ratio / spec_prob));
            cur_ro = hit.hit_world + n * 1e-3;
            cur_rd = wi;
            prev_was_delta = mat.roughness <= 0.025;
            let ndl = clamp_f32(wi.dot(n), 0.0, 1.0);
            let pdf_diff = (ndl / PI) * (1.0 - spec_prob);
            prev_bsdf_pdf = pdf * spec_prob + pdf_diff;
            if bounce >= 2 {
                if !russian_roulette(frame_idx, pix_lin, sample_idx, bounce, seed, &mut throughput, mat.roughness, false) {
                    break;
                }
            }
        } else {
            if bounce == 0 {
                is_primary_spec_route = Some(false);
            }
            let wi = sample_cosine_hemisphere(n, u_dir[0], u_dir[1]);
            let ndl = clamp_f32(wi.dot(n), 0.0, 1.0);
            if ndl <= 1e-5 {
                break;
            }
            let pdf_diff = (ndl / PI) * (1.0 - spec_prob);
            let (_, pdf_spec_raw) = eval_ggx_brdf_pdf(n, wo, wi, mat.spec_f0, mat.roughness);
            // Energy conserving diffuse weight weighted by (1 - f_coat) / (1 - spec_prob)
            let kd = Vec3::ONE - f_coat;
            throughput = throughput.hadamard(albedo.hadamard(kd) * (1.0 / (1.0 - spec_prob)));
            cur_ro = hit.hit_world + n * 1e-3;
            cur_rd = wi;
            prev_was_delta = false;
            prev_bsdf_pdf = pdf_diff + pdf_spec_raw * spec_prob;
            if bounce >= 2 {
                if !russian_roulette(frame_idx, pix_lin, sample_idx, bounce, seed, &mut throughput, 0.9, false) {
                    break;
                }
            }
        }
    }

    (rad_diff, rad_spec)
}

#[inline]
fn russian_roulette(
    frame_idx: u32,
    pix_lin: u32,
    sample_idx: u32,
    bounce: u32,
    seed: u64,
    throughput: &mut Vec3,
    alpha_eff: f32,
    is_transmissive: bool,
) -> bool {
    let p_base = clamp_f32(throughput.max_component(), 0.05, 0.95);
    let p_rr = if bounce < 10 && (is_transmissive || alpha_eff < 0.15) {
        if p_base > 0.95 { p_base } else { 0.95 }
    } else {
        p_base
    };
    let u_rr = philox4x32_10(frame_idx, pix_lin, sample_idx, bounce, DIM_RR, seed)[0];
    if u_rr >= p_rr {
        false
    } else {
        *throughput = *throughput * (1.0 / p_rr);
        true
    }
}

#[inline]
fn power_mis(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let denom = a2 + b2;
    if denom > 1e-12 { a2 / denom } else { 0.0 }
}

fn eval_sky(world: &SimWorld, rd: Vec3) -> Vec3 {
    let t = clamp_f32(rd.y * 0.5 + 0.5, 0.0, 1.0);
    world.ambient_rgb * (world.sky_intensity * (0.6 + 0.8 * t))
}

fn intersect_area_lights(lights: &[LightState], ro: Vec3, rd: Vec3, t_max: f32) -> Option<(f32, Vec3, f32)> {
    let mut best_t = t_max;
    let mut best: Option<(f32, Vec3, f32)> = None;
    let total_enabled = lights.iter().filter(|l| l.enabled && l.effective_flux() > 1e-4).count().max(1) as f32;

    for l in lights {
        if !l.enabled || l.light_type == 1 || l.effective_flux() <= 1e-4 {
            continue;
        }
        let n_l = l.dir.normalize_or(Vec3::new(0.0, -1.0, 0.0));
        let denom = rd.dot(n_l);
        if denom >= -1e-5 {
            continue; // single-sided emitting face
        }
        let t = (l.pos - ro).dot(n_l) / denom;
        if t <= 1e-4 || t >= best_t {
            continue;
        }
        let hit_p = ro + rd * t;
        let rad = l.size_or_cone.max(0.10);
        if (hit_p - l.pos).length_sq() <= rad * rad {
            let area = PI * rad * rad;
            let le = l.color_rgb * (l.effective_flux() / area);
            let pdf_area = 1.0 / area;
            let pdf_solid = ((t * t) / (fabsf(denom) + 1e-6)) * pdf_area / total_enabled;
            best_t = t;
            best = Some((t, le, pdf_solid));
        }
    }
    best
}

fn sample_nee_conductor(
    world: &SimWorld,
    bvh: &DeterministicBvh,
    win_opt: Option<&SubstepWindow>,
    tau_norm: f32,
    p: Vec3,
    n: Vec3,
    wo: Vec3,
    f0: Vec3,
    roughness: f32,
    frame_idx: u32,
    pix_lin: u32,
    sample_idx: u32,
    bounce: u32,
    seed: u64,
) -> Vec3 {
    let Some((l_idx, sel_prob)) = pick_enabled_light(&world.lights, frame_idx, pix_lin, sample_idx, bounce, seed) else {
        return Vec3::ZERO;
    };
    let l = &world.lights[l_idx];
    let (lp, le, pdf_l, is_delta, wi, dist) = sample_light_point(l, p, frame_idx, pix_lin, sample_idx, bounce, seed);
    let _ = lp;
    let ndl = wi.dot(n);
    if ndl <= 1e-5 || pdf_l <= 1e-8 {
        return Vec3::ZERO;
    }
    if bvh.occluded(&world.bodies, win_opt, tau_norm, p + n * 1e-3, wi, dist - 2e-3, true) {
        return Vec3::ZERO;
    }
    let (brdf, pdf_bsdf) = eval_ggx_brdf_pdf(n, wo, wi, f0, roughness);
    let mis = if is_delta { 1.0 } else { power_mis(pdf_l * sel_prob, pdf_bsdf) };
    brdf.hadamard(le) * ((ndl * mis) / (pdf_l * sel_prob))
}

fn sample_nee_coated_diffuse(
    world: &SimWorld,
    bvh: &DeterministicBvh,
    win_opt: Option<&SubstepWindow>,
    tau_norm: f32,
    p: Vec3,
    n: Vec3,
    wo: Vec3,
    albedo: Vec3,
    f0: Vec3,
    roughness: f32,
    frame_idx: u32,
    pix_lin: u32,
    sample_idx: u32,
    bounce: u32,
    seed: u64,
) -> (Vec3, Vec3) {
    let Some((l_idx, sel_prob)) = pick_enabled_light(&world.lights, frame_idx, pix_lin, sample_idx, bounce, seed) else {
        return (Vec3::ZERO, Vec3::ZERO);
    };
    let l = &world.lights[l_idx];
    let (_lp, le, pdf_l, is_delta, wi, dist) = sample_light_point(l, p, frame_idx, pix_lin, sample_idx, bounce, seed);
    let ndl = wi.dot(n);
    if ndl <= 1e-5 || pdf_l <= 1e-8 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    if bvh.occluded(&world.bodies, win_opt, tau_norm, p + n * 1e-3, wi, dist - 2e-3, true) {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let ndv = clamp_f32(wo.dot(n), 1e-4, 1.0);
    let f_coat = fresnel_schlick(f0, ndv);
    let spec_prob = clamp_f32(f_coat.max_component(), 0.04, 0.60);
    let kd = Vec3::ONE - f_coat;
    let brdf_diff = albedo.hadamard(kd) * (1.0 / PI);
    let pdf_diff = (ndl / PI) * (1.0 - spec_prob);

    let (brdf_spec, pdf_spec_raw) = eval_ggx_brdf_pdf(n, wo, wi, f0, roughness);
    let pdf_bsdf_total = pdf_diff + pdf_spec_raw * spec_prob;
    let mis = if is_delta { 1.0 } else { power_mis(pdf_l * sel_prob, pdf_bsdf_total) };
    let scale = (ndl * mis) / (pdf_l * sel_prob);
    (brdf_diff.hadamard(le) * scale, brdf_spec.hadamard(le) * scale)
}

fn pick_enabled_light(
    lights: &[LightState],
    frame_idx: u32,
    pix_lin: u32,
    sample_idx: u32,
    bounce: u32,
    seed: u64,
) -> Option<(usize, f32)> {
    let mut active_indices = [0usize; 8];
    let mut count = 0usize;
    for (i, l) in lights.iter().enumerate() {
        if l.enabled && l.effective_flux() > 1e-4 && count < 8 {
            active_indices[count] = i;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let u = philox4x32_10(frame_idx, pix_lin, sample_idx, bounce, DIM_NEE_LIGHT, seed)[0];
    let pick = ((u * (count as f32)) as usize).min(count - 1);
    Some((active_indices[pick], 1.0 / (count as f32)))
}

fn sample_light_point(
    l: &LightState,
    p: Vec3,
    frame_idx: u32,
    pix_lin: u32,
    sample_idx: u32,
    bounce: u32,
    seed: u64,
) -> (Vec3, Vec3, f32, bool, Vec3, f32) {
    if l.light_type == 1 {
        // Spotlight (delta point with smooth cosine cone falloff)
        let to_l = l.pos - p;
        let dist = to_l.length().max(1e-4);
        let wi = to_l / dist;
        let spot_cos = (-wi).dot(l.dir.normalize_or(Vec3::new(0.0, -1.0, 0.0)));
        let cutoff = l.size_or_cone;
        let falloff = clamp_f32((spot_cos - cutoff) / (1.0 - cutoff + 1e-4), 0.0, 1.0);
        let le = l.color_rgb * ((l.effective_flux() * falloff * falloff) / (dist * dist + 0.05));
        (l.pos, le, 1.0, true, wi, dist)
    } else {
        // Area disc emitter
        let u = philox4x32_10(frame_idx, pix_lin, sample_idx, bounce, DIM_NEE_U, seed);
        let rad = l.size_or_cone.max(0.10);
        let r = rad * sqrtf(u[0]);
        let phi = 2.0 * PI * u[1];
        let n_l = l.dir.normalize_or(Vec3::new(0.0, -1.0, 0.0));
        let (t, b) = build_onb(n_l);
        let lp = l.pos + t * (r * cosf(phi)) + b * (r * sinf(phi));
        let to_l = lp - p;
        let dist = to_l.length().max(1e-4);
        let wi = to_l / dist;
        let cos_l = (-wi).dot(n_l);
        if cos_l <= 1e-5 {
            return (lp, Vec3::ZERO, 0.0, false, wi, dist);
        }
        let area = PI * rad * rad;
        let le = l.color_rgb * (l.effective_flux() / area);
        let pdf_solid = (dist * dist) / (area * cos_l);
        (lp, le, pdf_solid, false, wi, dist)
    }
}
