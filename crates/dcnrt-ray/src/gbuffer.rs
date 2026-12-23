//! Stage 2a & Stage 3: Target-resolution primary visibility, Pose-Pair RG32F MVs,
//! curvature-adjusted paraxial mv_virtual_spec, and motion_blur_footprint_gate.

use crate::bvh::DeterministicBvh;
use crate::material::eval_pattern_albedo;
use dcnrt_math::{clamp_f32, oct_encode, smoothstep, Mat4, Vec3};
use dcnrt_sim::{SimWorld, SubstepWindow, FLAG_NEWLY_SPAWNED, FLAG_TRANSMISSIVE};
use libm::{expf, fabsf, sqrtf};
use rayon::prelude::*;

#[derive(Clone)]
pub struct FrameBuffers {
    pub width_t: usize,
    pub height_t: usize,
    pub width_i: usize,
    pub height_i: usize,
    pub scale: usize,
    // Internal resolution split-lobe low-spp buffers
    pub rgb_diff_low: Vec<[f32; 3]>,
    pub rgb_spec_low: Vec<[f32; 3]>,
    // Offline target resolution split-lobe high-spp buffers (empty when online-only)
    pub rgb_diff_high: Vec<[f32; 3]>,
    pub rgb_spec_high: Vec<[f32; 3]>,
    // Target resolution G-buffers & MVs
    pub albedo_diff: Vec<[f32; 3]>,
    pub spec_f0: Vec<[f32; 3]>,
    pub normal_oct_rough: Vec<[f32; 3]>,
    pub depth_linear_grad: Vec<[f32; 3]>,
    pub material_entity_id: Vec<u32>,
    pub mv_backward: Vec<[f32; 2]>,
    pub mv_forward: Vec<[f32; 2]>,
    pub mv_virtual_spec_conf: Vec<[f32; 4]>, // (mvx, mvy, spec_conf, motion_blur_gate)
    pub disocclusion_flags_mask: Vec<u16>,
}

impl FrameBuffers {
    pub fn allocate(width_t: usize, height_t: usize, scale: usize, with_high: bool) -> Self {
        let width_i = width_t / scale;
        let height_i = height_t / scale;
        let np_t = width_t * height_t;
        let np_i = width_i * height_i;
        Self {
            width_t,
            height_t,
            width_i,
            height_i,
            scale,
            rgb_diff_low: vec![[0.0; 3]; np_i],
            rgb_spec_low: vec![[0.0; 3]; np_i],
            rgb_diff_high: if with_high { vec![[0.0; 3]; np_t] } else { Vec::new() },
            rgb_spec_high: if with_high { vec![[0.0; 3]; np_t] } else { Vec::new() },
            albedo_diff: vec![[0.0; 3]; np_t],
            spec_f0: vec![[0.0; 3]; np_t],
            normal_oct_rough: vec![[0.0; 3]; np_t],
            depth_linear_grad: vec![[0.0; 3]; np_t],
            material_entity_id: vec![0; np_t],
            mv_backward: vec![[0.0; 2]; np_t],
            mv_forward: vec![[0.0; 2]; np_t],
            mv_virtual_spec_conf: vec![[0.0; 4]; np_t],
            disocclusion_flags_mask: vec![0; np_t],
        }
    }
}

#[inline]
pub fn camera_ray_at_target_px(
    inv_vp: Mat4,
    cam_pos: Vec3,
    x_px: f32,
    y_px: f32,
    w_t: f32,
    h_t: f32,
) -> (Vec3, Vec3) {
    // Top-down image convention: y=0 at top -> ndc_y = +1, y=h_t at bottom -> ndc_y = -1.
    let ndc_x = (x_px / w_t) * 2.0 - 1.0;
    let ndc_y = 1.0 - (y_px / h_t) * 2.0;
    let clip_far = inv_vp.transform_vec4(dcnrt_math::Vec4::new(ndc_x, ndc_y, 1.0, 1.0));
    let inv_w = if fabsf(clip_far.w) > 1e-8 { 1.0 / clip_far.w } else { 1.0 };
    let world_far = Vec3::new(clip_far.x * inv_w, clip_far.y * inv_w, clip_far.z * inv_w);
    let rd = (world_far - cam_pos).normalize_or(Vec3::new(0.0, 0.0, -1.0));
    (cam_pos, rd)
}

#[inline]
fn project_to_topdown_px(vp: Mat4, p_world: Vec3, w_t: f32, h_t: f32) -> (f32, f32, f32) {
    let (ndc_x, ndc_y, _, w) = vp.project_ndc(p_world);
    let px = (ndc_x * 0.5 + 0.5) * w_t;
    let py = (0.5 - ndc_y * 0.5) * h_t;
    (px, py, w)
}

pub fn extract_gbuffers(
    world: &SimWorld,
    bvh: &DeterministicBvh,
    window: &SubstepWindow,
    shutter_ratio: f32,
    width_t: usize,
    height_t: usize,
    buf: &mut FrameBuffers,
) {
    let w_f = width_t as f32;
    let h_f = height_t as f32;
    let tau_ref = if shutter_ratio > 0.0 { 1.0 - 0.5 * shutter_ratio } else { 1.0 };
    let is_paused = world.sim_tick == world.prev_rendered_sim_tick;
    let cam_curr = &world.camera;
    let cam_prev = &world.prev_camera;
    let jitter = cam_curr.jitter_px;

    let mut depth_raw = vec![100.0f32; width_t * height_t];

    // Row-parallel deterministic primary visibility pass (each pixel writes disjoint slot)
    let bodies = &world.bodies;
    let prev_snap = &window.snapshots[0];
    let curr_snap = &window.snapshots[4];

    depth_raw
        .par_chunks_mut(width_t)
        .zip(buf.albedo_diff.par_chunks_mut(width_t))
        .zip(buf.spec_f0.par_chunks_mut(width_t))
        .zip(buf.normal_oct_rough.par_chunks_mut(width_t))
        .zip(buf.material_entity_id.par_chunks_mut(width_t))
        .zip(buf.mv_backward.par_chunks_mut(width_t))
        .zip(buf.mv_forward.par_chunks_mut(width_t))
        .zip(buf.mv_virtual_spec_conf.par_chunks_mut(width_t))
        .zip(buf.disocclusion_flags_mask.par_chunks_mut(width_t))
        .enumerate()
        .for_each(|(y, ((((((((r_depth, r_alb), r_f0), r_nr), r_id), r_mvb), r_mvf), r_mvs), r_dis))| {
            let y_jit = (y as f32) + 0.5 + jitter[1];
            for x in 0..width_t {
                let x_jit = (x as f32) + 0.5 + jitter[0];
                let (ro, rd) = camera_ray_at_target_px(cam_curr.inv_view_proj, cam_curr.pos_world, x_jit, y_jit, w_f, h_f);
                if let Some(hit) = bvh.trace_closest(bodies, Some(window), tau_ref, ro, rd, cam_curr.far_z) {
                    let b = &bodies[hit.body_idx];
                    let albedo = eval_pattern_albedo(&b.material, hit.hit_local, hit.hit_world, b.entity_id);
                    let oct = oct_encode(hit.normal_world);
                    let norm_rough = [oct[0], oct[1], b.material.roughness];
                    let packed_id = ((b.entity_id & 0xF_FFFF) << 12)
                        | ((b.material.pattern_id & 0xFF) << 4)
                        | (b.material.flags & 0xF);

                    // Strict Rendered Pose-Pair Motion Rule (un-jittered screen delta)
                    let static_pause = is_paused
                        && cam_curr.pos_world == cam_prev.pos_world
                        && cam_curr.rot_quat_xyzw == cam_prev.rot_quat_xyzw;
                    let p_curr_pose = curr_snap.pose_for(b.entity_id).unwrap_or(b.pose);
                    let p_prev_pose = prev_snap.pose_for(b.entity_id).unwrap_or(p_curr_pose);
                    let w_curr = p_curr_pose.transform_point(hit.hit_local);
                    let w_prev = if is_paused { w_curr } else { p_prev_pose.transform_point(hit.hit_local) };
                    let dx1 = w_prev - w_curr;

                    let mv_back = if static_pause {
                        [0.0, 0.0]
                    } else {
                        let (cx, cy, cw) = project_to_topdown_px(cam_curr.view_proj, w_curr, w_f, h_f);
                        let (px, py, pw) = project_to_topdown_px(cam_prev.view_proj, w_prev, w_f, h_f);
                        let dx = px - cx;
                        let dy = py - cy;
                        if cw > 0.05 && pw > 0.05 && dx.is_finite() && dy.is_finite() {
                            [clamp_f32(dx, -2.0 * w_f, 2.0 * w_f), clamp_f32(dy, -2.0 * h_f, 2.0 * h_f)]
                        } else {
                            [0.0, 0.0]
                        }
                    };

                    // Curvature-Adjusted Paraxial + Householder Virtual Specular Motion
                    let mut mv_spec = [mv_back[0], mv_back[1], 0.0, 0.0];
                    let is_trans = (b.material.flags & FLAG_TRANSMISSIVE) != 0;
                    let cos_theta_i = clamp_f32((-rd).dot(hit.normal_world), 0.05, 1.0);
                    if b.material.roughness < 0.35 && !is_trans && !static_pause {
                        let n1 = hit.normal_world;
                        let r_dir = (rd - n1 * (2.0 * rd.dot(n1))).normalize_or(n1);
                        let (t2, dx2) = if let Some(hit2) = bvh.trace_closest(bodies, Some(window), tau_ref, hit.hit_world + n1 * 1e-3, r_dir, cam_curr.far_z) {
                            let b2 = &bodies[hit2.body_idx];
                            let p2_curr = curr_snap.pose_for(b2.entity_id).unwrap_or(b2.pose);
                            let p2_prev = prev_snap.pose_for(b2.entity_id).unwrap_or(p2_curr);
                            let w2_prev = if is_paused {
                                hit2.hit_world
                            } else {
                                p2_prev.transform_point(p2_curr.inv_transform_point(hit2.hit_world))
                            };
                            (hit2.t, w2_prev - hit2.hit_world)
                        } else {
                            (6.0, Vec3::ZERO)
                        };
                        let kappa = b.shape.curvature_kappa();
                        let s_ratio = 1.0 / (1.0 + (2.0 * t2 * kappa) / cos_theta_i);
                        let d_virt = hit.t + s_ratio * t2;
                        let p_virt_curr = ro + rd * d_virt;
                        let rel = dx2 - dx1;
                        let rel_refl = rel - n1 * (2.0 * rel.dot(n1));
                        let p_virt_prev = p_virt_curr + dx1 + rel_refl * s_ratio;
                        let (vcx, vcy, vcw) = project_to_topdown_px(cam_curr.view_proj, p_virt_curr, w_f, h_f);
                        let (vpx, vpy, vpw) = project_to_topdown_px(cam_prev.view_proj, p_virt_prev, w_f, h_f);
                        let dvx = vpx - vcx;
                        let dvy = vpy - vcy;
                        if vcw > 0.05 && vpw > 0.05 && dvx.is_finite() && dvy.is_finite()
                            && fabsf(dvx) <= w_f && fabsf(dvy) <= h_f
                        {
                            let conf = expf(-8.0 * b.material.roughness * b.material.roughness)
                                * smoothstep(0.05, 0.30, cos_theta_i);
                            mv_spec[0] = dvx;
                            mv_spec[1] = dvy;
                            mv_spec[2] = conf;
                        }
                    }

                    // Motion blur footprint gate: relaxes demodulation across fast smeared silhouettes
                    let mv_len = sqrtf(mv_back[0] * mv_back[0] + mv_back[1] * mv_back[1]);
                    let mb_gate = if shutter_ratio > 0.0 && b.is_dynamic() {
                        smoothstep(1.5, 10.0, mv_len * shutter_ratio) * 0.85
                    } else {
                        0.0
                    };
                    mv_spec[3] = mb_gate;

                    // Disocclusion flags (screen bounds + max velocity + 3D geometric occlusion in t-1)
                    let mut disocc_conf = 255u8;
                    if world.hard_cut_reset || (b.material.flags & FLAG_NEWLY_SPAWNED) != 0 {
                        disocc_conf = 0;
                    } else if !static_pause {
                        let prev_x = (x as f32) + mv_back[0];
                        let prev_y = (y as f32) + mv_back[1];
                        if prev_x < 0.0 || prev_x >= w_f || prev_y < 0.0 || prev_y >= h_f {
                            disocc_conf = 0;
                        } else if mv_len > 0.20 * w_f {
                            disocc_conf = 0;
                        } else {
                            let to_prev = w_prev - cam_prev.pos_world;
                            let dist_prev = to_prev.length();
                            if dist_prev > 1e-4 {
                                let dir_prev = to_prev * (1.0 / dist_prev);
                                if let Some(phit) = bvh.trace_closest(bodies, Some(window), 0.0, cam_prev.pos_world, dir_prev, dist_prev + 0.06) {
                                    if bodies[phit.body_idx].entity_id != b.entity_id || fabsf(phit.t - dist_prev) > 0.06 {
                                        disocc_conf = 0;
                                    }
                                } else {
                                    disocc_conf = 0;
                                }
                            }
                        }
                    }
                    let mask_u16 = ((disocc_conf as u16) << 8) | ((b.material.flags & 0xFF) as u16);

                    r_depth[x] = hit.t;
                    r_alb[x] = albedo.to_array();
                    r_f0[x] = b.material.spec_f0.to_array();
                    r_nr[x] = norm_rough;
                    r_id[x] = packed_id;
                    r_mvb[x] = mv_back;
                    r_mvf[x] = [-mv_back[0], -mv_back[1]];
                    r_mvs[x] = mv_spec;
                    r_dis[x] = mask_u16;
                } else {
                    r_depth[x] = cam_curr.far_z;
                    r_alb[x] = [0.0; 3];
                    r_f0[x] = [0.0; 3];
                    r_nr[x] = [0.0, 1.0, 1.0];
                    r_id[x] = 0;
                    r_mvb[x] = [0.0, 0.0];
                    r_mvf[x] = [0.0, 0.0];
                    r_mvs[x] = [0.0, 0.0, 0.0, 0.0];
                    r_dis[x] = 0;
                }
            }
        });

    // Row-parallel screen-space depth derivatives dz/dx, dz/dy + 4-tap reflector-footprint silhouette guard
    let mat_ids = &buf.material_entity_id;
    let mvb_ref = &buf.mv_backward;
    buf.depth_linear_grad
        .par_chunks_mut(width_t)
        .zip(buf.mv_virtual_spec_conf.par_chunks_mut(width_t))
        .enumerate()
        .for_each(|(y, (r_grad, r_mvs))| {
            let row_off = y * width_t;
            let yd_off = (y + 1).min(height_t - 1) * width_t;
            let yu_off = y.saturating_sub(1) * width_t;
            for x in 0..width_t {
                let idx = row_off + x;
                let xr = (x + 1).min(width_t - 1);
                let xl = x.saturating_sub(1);
                let dzdx = 0.5 * (depth_raw[row_off + xr] - depth_raw[row_off + xl]);
                let dzdy = 0.5 * (depth_raw[yd_off + x] - depth_raw[yu_off + x]);
                r_grad[x] = [depth_raw[idx], dzdx, dzdy];

                let c_sp = r_mvs[x][2];
                if c_sp > 0.01 {
                    let mv_b = mvb_ref[idx];
                    let dmv_x = r_mvs[x][0] - mv_b[0];
                    let dmv_y = r_mvs[x][1] - mv_b[1];
                    let sx = (x as f32) + dmv_x;
                    let sy = (y as f32) + dmv_y;
                    let eid_self = mat_ids[idx] >> 12;
                    let x0 = libm::floorf(sx) as isize;
                    let y0 = libm::floorf(sy) as isize;
                    let mut same_reflector = true;
                    for oy in 0..=1isize {
                        for ox in 0..=1isize {
                            let nx = x0 + ox;
                            let ny = y0 + oy;
                            if nx < 0 || nx >= width_t as isize || ny < 0 || ny >= height_t as isize {
                                same_reflector = false;
                            } else {
                                let n_eid = mat_ids[(ny as usize) * width_t + (nx as usize)] >> 12;
                                if n_eid != eid_self {
                                    same_reflector = false;
                                }
                            }
                        }
                    }
                    if !same_reflector {
                        r_mvs[x][0] = mv_b[0];
                        r_mvs[x][1] = mv_b[1];
                        r_mvs[x][2] = 0.0;
                    }
                }
            }
        });
}
