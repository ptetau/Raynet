//! Safe exposure-anchored split-lobe demodulation & remodulation per v0.2 Section 2.5.

use crate::vec::{clamp_f32, lerpf, Vec3};

pub const EPS_DIFF_DEMOD: f32 = 0.04;
pub const EPS_SPEC_DEMOD: f32 = 0.04;

/// Karis / Lazarov pre-integrated GGX directional albedo F_env approximation.
/// Maps (F0, roughness, n_dot_v) -> expected directional specular reflectance in [0, 1]^3.
#[inline]
pub fn f_env_approx(f0: Vec3, roughness: f32, n_dot_v: f32) -> Vec3 {
    let ndv = clamp_f32(n_dot_v, 0.0, 1.0);
    let r = clamp_f32(roughness, 0.02, 1.0);
    let c0 = [-1.0f32, -0.0275, -0.572, 0.022];
    let c1 = [1.0f32, 0.0425, 1.04, -0.04];
    let r0 = [c0[0] * r + c1[0], c0[1] * r + c1[1], c0[2] * r + c1[2], c0[3] * r + c1[3]];
    let a004 = {
        let t = r0[0] * r0[0];
        let v = libm::exp2f((-9.28) * ndv);
        (if t < v { t } else { v }) * r0[0] + r0[1]
    };
    let scale = clamp_f32(-1.04 * a004 + r0[2], 0.0, 1.0);
    let bias = clamp_f32(1.04 * a004 + r0[3], 0.0, 1.0);
    Vec3::new(
        clamp_f32(f0.x * scale + bias, 0.0, 1.0),
        clamp_f32(f0.y * scale + bias, 0.0, 1.0),
        clamp_f32(f0.z * scale + bias, 0.0, 1.0),
    )
}

#[inline]
pub fn compute_demod_divisors(
    albedo_diff: Vec3,
    spec_f0: Vec3,
    roughness: f32,
    n_dot_v: f32,
    is_transmissive: bool,
    is_sss: bool,
    motion_blur_gate: f32,
) -> (Vec3, Vec3) {
    let sss_weight = if is_sss { 0.65 } else { 0.0 };
    let a_eff = albedo_diff.lerp(Vec3::splat(0.5), sss_weight);
    let base_diff = a_eff + Vec3::splat(EPS_DIFF_DEMOD);

    let base_spec = if is_transmissive {
        Vec3::ONE
    } else {
        let f_env = f_env_approx(spec_f0, roughness, n_dot_v);
        f_env.max(Vec3::splat(EPS_SPEC_DEMOD))
    };

    let mb = clamp_f32(motion_blur_gate, 0.0, 1.0);
    (
        base_diff.lerp(Vec3::ONE, mb),
        base_spec.lerp(Vec3::ONE, mb),
    )
}

#[inline]
pub fn demodulate_split(
    l_diff: Vec3,
    l_spec: Vec3,
    exposure_scale: f32,
    albedo_diff: Vec3,
    spec_f0: Vec3,
    roughness: f32,
    n_dot_v: f32,
    is_transmissive: bool,
    is_sss: bool,
    motion_blur_gate: f32,
) -> (Vec3, Vec3) {
    let (d_diff, d_spec) = compute_demod_divisors(
        albedo_diff,
        spec_f0,
        roughness,
        n_dot_v,
        is_transmissive,
        is_sss,
        motion_blur_gate,
    );
    (
        Vec3::new(
            (exposure_scale * l_diff.x) / d_diff.x,
            (exposure_scale * l_diff.y) / d_diff.y,
            (exposure_scale * l_diff.z) / d_diff.z,
        ),
        Vec3::new(
            (exposure_scale * l_spec.x) / d_spec.x,
            (exposure_scale * l_spec.y) / d_spec.y,
            (exposure_scale * l_spec.z) / d_spec.z,
        ),
    )
}

#[inline]
pub fn remodulate_split(
    tilde_diff: Vec3,
    tilde_spec: Vec3,
    exposure_scale: f32,
    albedo_diff: Vec3,
    spec_f0: Vec3,
    roughness: f32,
    n_dot_v: f32,
    is_transmissive: bool,
    is_sss: bool,
    motion_blur_gate: f32,
) -> Vec3 {
    let (d_diff, d_spec) = compute_demod_divisors(
        albedo_diff,
        spec_f0,
        roughness,
        n_dot_v,
        is_transmissive,
        is_sss,
        motion_blur_gate,
    );
    let inv_exp = if exposure_scale > 1e-8 { 1.0 / exposure_scale } else { 1.0 };
    let l_d = tilde_diff.hadamard(d_diff);
    let l_s = tilde_spec.hadamard(d_spec);
    Vec3::new(
        lerpf(0.0, l_d.x + l_s.x, inv_exp),
        lerpf(0.0, l_d.y + l_s.y, inv_exp),
        lerpf(0.0, l_d.z + l_s.z, inv_exp),
    )
}
