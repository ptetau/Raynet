//! Procedural surface patterns, GGX VNDF microfacet BRDF, dielectric Fresnel/Snell, and SSS.

use dcnrt_math::{clamp_f32, Vec3};
use dcnrt_sim::{
    MaterialSpec, PATTERN_CERAMIC_STRIPE, PATTERN_DOMINO_PIP, PATTERN_FLOOR_GRID,
    PATTERN_HYBRID_DECK,
};
use libm::{atan2f, cosf, fabsf, floorf, sinf, sqrtf};

const PI: f32 = core::f32::consts::PI;

pub fn eval_pattern_albedo(mat: &MaterialSpec, hit_local: Vec3, hit_world: Vec3, entity_id: u32) -> Vec3 {
    match mat.pattern_id {
        PATTERN_FLOOR_GRID => {
            let gx = floorf(hit_world.x * 2.0);
            let gz = floorf(hit_world.z * 2.0);
            let checker = ((gx as i32 + gz as i32) & 1) == 0;
            let fx = fabsf(hit_world.x * 2.0 - floorf(hit_world.x * 2.0 + 0.5));
            let fz = fabsf(hit_world.z * 2.0 - floorf(hit_world.z * 2.0 + 0.5));
            let line = fx < 0.024 || fz < 0.024;
            let sub_x = fabsf(hit_world.x * 10.0 - floorf(hit_world.x * 10.0 + 0.5));
            let sub_z = fabsf(hit_world.z * 10.0 - floorf(hit_world.z * 10.0 + 0.5));
            let sub_line = sub_x < 0.035 || sub_z < 0.035;
            if line {
                Vec3::new(0.14, 0.15, 0.17)
            } else if sub_line {
                Vec3::new(0.46, 0.47, 0.48)
            } else if checker {
                mat.albedo_diff
            } else {
                mat.albedo_diff * 0.80
            }
        }
        PATTERN_HYBRID_DECK => {
            let gx = floorf(hit_world.x * 2.5);
            let gz = floorf(hit_world.z * 2.5);
            let checker = ((gx as i32 + gz as i32) & 1) == 0;
            let fx = fabsf(hit_world.x * 2.5 - floorf(hit_world.x * 2.5 + 0.5));
            let fz = fabsf(hit_world.z * 2.5 - floorf(hit_world.z * 2.5 + 0.5));
            if fx < 0.03 || fz < 0.03 {
                Vec3::new(0.12, 0.18, 0.20)
            } else if checker {
                mat.albedo_diff
            } else {
                mat.albedo_diff * 0.72
            }
        }
        PATTERN_CERAMIC_STRIPE => {
            let p = hit_local.normalize_or(Vec3::Y);
            let phi = atan2f(p.z, p.x);
            let theta = libm::acosf(clamp_f32(p.y, -1.0, 1.0));
            let swirl = sinf(phi * 4.0 + theta * 5.0);
            let ring = cosf(theta * 10.0);
            if swirl > 0.15 {
                Vec3::new(0.10, 0.28, 0.68)
            } else if ring > 0.65 {
                Vec3::new(0.86, 0.34, 0.14)
            } else {
                mat.albedo_diff
            }
        }
        PATTERN_DOMINO_PIP => {
            // Crisp pip circles + divider groove on +X/-X faces of domino or dice
            let ny = clamp_f32(hit_local.y / 0.06, -1.0, 1.0);
            let nz = clamp_f32(hit_local.z / 0.028, -1.0, 1.0);
            if fabsf(ny) < 0.06 {
                return Vec3::new(0.10, 0.08, 0.07);
            }
            let pip_count = ((entity_id % 5) + 1) as i32;
            let py = fabsf(ny) - 0.5;
            let d0 = sqrtf(py * py + nz * nz);
            let d1 = sqrtf((py - 0.24) * (py - 0.24) + (nz - 0.35) * (nz - 0.35));
            let d2 = sqrtf((py + 0.24) * (py + 0.24) + (nz + 0.35) * (nz + 0.35));
            let hit_pip = match pip_count {
                1 => d0 < 0.16,
                2 => d1 < 0.14 || d2 < 0.14,
                3 => d0 < 0.13 || d1 < 0.13 || d2 < 0.13,
                _ => d1 < 0.13 || d2 < 0.13 || sqrtf((py - 0.24) * (py - 0.24) + (nz + 0.35) * (nz + 0.35)) < 0.13,
            };
            if hit_pip && fabsf(hit_local.x) > 0.008 {
                Vec3::new(0.08, 0.07, 0.07)
            } else {
                mat.albedo_diff
            }
        }
        _ => mat.albedo_diff,
    }
}

#[inline]
pub fn fresnel_schlick(f0: Vec3, cos_theta: f32) -> Vec3 {
    let m = clamp_f32(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    let m5 = m2 * m2 * m;
    Vec3::new(
        f0.x + (1.0 - f0.x) * m5,
        f0.y + (1.0 - f0.y) * m5,
        f0.z + (1.0 - f0.z) * m5,
    )
}

#[inline]
pub fn fresnel_dielectric(cos_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    let sin_t2 = (eta_i / eta_t) * (eta_i / eta_t) * clamp_f32(1.0 - cos_i * cos_i, 0.0, 1.0);
    if sin_t2 >= 1.0 {
        return 1.0; // Total internal reflection
    }
    let cos_t = sqrtf(1.0 - sin_t2);
    let r_par = ((eta_t * cos_i) - (eta_i * cos_t)) / ((eta_t * cos_i) + (eta_i * cos_t) + 1e-8);
    let r_perp = ((eta_i * cos_i) - (eta_t * cos_t)) / ((eta_i * cos_i) + (eta_t * cos_t) + 1e-8);
    0.5 * (r_par * r_par + r_perp * r_perp)
}

#[inline]
pub fn refract_dir(v_in: Vec3, n: Vec3, eta: f32) -> Option<Vec3> {
    let cos_i = clamp_f32(-v_in.dot(n), -1.0, 1.0);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if k < 0.0 {
        None
    } else {
        Some((v_in * eta + n * (eta * cos_i - sqrtf(k))).normalize_or(v_in))
    }
}

pub fn build_onb(n: Vec3) -> (Vec3, Vec3) {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let bt = Vec3::new(b, sign + n.y * n.y * a, -n.y);
    (t, bt)
}

pub fn sample_cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = sqrtf(clamp_f32(u1, 0.0, 1.0));
    let phi = 2.0 * PI * u2;
    let x = r * cosf(phi);
    let y = r * sinf(phi);
    let z = sqrtf(clamp_f32(1.0 - u1, 0.0, 1.0));
    let (t, b) = build_onb(n);
    (t * x + b * y + n * z).normalize_or(n)
}

#[inline]
pub fn ggx_d(ndh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d + 1e-8)
}

#[inline]
pub fn ggx_g1(ndv: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndv + sqrtf(a2 + (1.0 - a2) * ndv * ndv);
    (2.0 * ndv) / (denom + 1e-8)
}

#[inline]
pub fn ggx_g2(ndv: f32, ndl: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let gv = ndl * sqrtf(a2 + (1.0 - a2) * ndv * ndv);
    let gl = ndv * sqrtf(a2 + (1.0 - a2) * ndl * ndl);
    (2.0 * ndv * ndl) / (gv + gl + 1e-8)
}

/// Spherical-cap GGX VNDF sampling (Dupuy & Benyoub 2023) -> returns (wi, pdf, weight_f_div_pdf_without_fresnel).
pub fn sample_ggx_vndf(n: Vec3, wo: Vec3, roughness: f32, u1: f32, u2: f32) -> (Vec3, f32, f32, Vec3) {
    let alpha = clamp_f32(roughness * roughness, 0.002, 1.0);
    let (t, b) = build_onb(n);
    let vo = Vec3::new(wo.dot(t), wo.dot(b), clamp_f32(wo.dot(n), 1e-4, 1.0));
    let vh = Vec3::new(alpha * vo.x, alpha * vo.y, vo.z).normalize_or(Vec3::Z);

    let phi = 2.0 * PI * u1;
    let z = (1.0 - u2) * (1.0 + vh.z) - vh.z;
    let sin_theta = sqrtf(clamp_f32(1.0 - z * z, 0.0, 1.0));
    let c_dir = Vec3::new(sin_theta * cosf(phi), sin_theta * sinf(phi), z);
    let h_hemi = vh + c_dir;
    let h_local = Vec3::new(alpha * h_hemi.x, alpha * h_hemi.y, clamp_f32(h_hemi.z, 1e-4, 1.0)).normalize_or(Vec3::Z);
    let h_world = (t * h_local.x + b * h_local.y + n * h_local.z).normalize_or(n);
    let wi = (h_world * (2.0 * wo.dot(h_world)) - wo).normalize_or(n);

    let ndl = wi.dot(n);
    if ndl <= 0.0 {
        return (wi, 0.0, 0.0, h_world);
    }
    let ndv = clamp_f32(wo.dot(n), 1e-4, 1.0);
    let ndh = clamp_f32(h_world.dot(n), 1e-4, 1.0);
    let pdf = (ggx_d(ndh, alpha) * ggx_g1(ndv, alpha)) / (4.0 * ndv + 1e-8);
    let g1v = ggx_g1(ndv, alpha);
    let g2 = ggx_g2(ndv, ndl, alpha);
    let throughput_no_fresnel = if g1v > 1e-6 { g2 / g1v } else { 0.0 };
    (wi, pdf, throughput_no_fresnel, h_world)
}

#[inline]
pub fn eval_ggx_brdf_pdf(n: Vec3, wo: Vec3, wi: Vec3, f0: Vec3, roughness: f32) -> (Vec3, f32) {
    let ndl = wi.dot(n);
    let ndv = wo.dot(n);
    if ndl <= 1e-5 || ndv <= 1e-5 {
        return (Vec3::ZERO, 0.0);
    }
    let h = (wo + wi).normalize_or(n);
    let ndh = clamp_f32(h.dot(n), 1e-4, 1.0);
    let vdh = clamp_f32(wo.dot(h), 0.0, 1.0);
    let alpha = clamp_f32(roughness * roughness, 0.002, 1.0);
    let d = ggx_d(ndh, alpha);
    let g2 = ggx_g2(ndv, ndl, alpha);
    let g1 = ggx_g1(ndv, alpha);
    let f = fresnel_schlick(f0, vdh);
    let brdf = f * ((d * g2) / (4.0 * ndv * ndl + 1e-8));
    let pdf = (d * g1) / (4.0 * ndv + 1e-8);
    (brdf, pdf)
}
