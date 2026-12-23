//! Stateless Philox-4x32-10 counter-based PRNG and target-subpixel phase offsets.

pub const DIM_FILTER_X: u32 = 0;
pub const DIM_FILTER_Y: u32 = 1;
pub const DIM_SHUTTER: u32 = 2;
pub const DIM_LENS_U: u32 = 3;
pub const DIM_LENS_V: u32 = 4;
pub const DIM_BSDF_LOBE: u32 = 5;
pub const DIM_BSDF_DIR: u32 = 6; // uses 6 & 7
pub const DIM_NEE_LIGHT: u32 = 8;
pub const DIM_NEE_U: u32 = 9;
pub const DIM_NEE_V: u32 = 10;
pub const DIM_RR: u32 = 11;

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// Exact 32x32 -> (hi32, lo32) unsigned multiplication using 16-bit splits.
/// Bitwise identical to GLSL ES 3.00 implementation without native 64-bit integers.
#[inline(always)]
pub const fn umul32_hi_lo_split(a: u32, b: u32) -> (u32, u32) {
    let a0 = a & 0xFFFF;
    let a1 = a >> 16;
    let b0 = b & 0xFFFF;
    let b1 = b >> 16;

    let p00 = a0.wrapping_mul(b0);
    let p01 = a0.wrapping_mul(b1);
    let p10 = a1.wrapping_mul(b0);
    let p11 = a1.wrapping_mul(b1);

    let mid = (p00 >> 16).wrapping_add(p01 & 0xFFFF).wrapping_add(p10 & 0xFFFF);
    let lo = (p00 & 0xFFFF) | ((mid & 0xFFFF) << 16);
    let hi = p11
        .wrapping_add(p01 >> 16)
        .wrapping_add(p10 >> 16)
        .wrapping_add(mid >> 16);
    (hi, lo)
}

#[inline(always)]
const fn philox_round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (hi0, lo0) = umul32_hi_lo_split(PHILOX_M0, ctr[0]);
    let (hi1, lo1) = umul32_hi_lo_split(PHILOX_M1, ctr[2]);
    [
        hi1 ^ ctr[1] ^ key[0],
        lo1,
        hi0 ^ ctr[3] ^ key[1],
        lo0,
    ]
}

/// Evaluates 10 rounds of Philox-4x32 for a 128-bit counter and 64-bit seed key.
/// Counter layout per v0.2 spec:
///   c0 = frame_index
///   c1 = y_t * w_t + x_t
///   c2 = sample_idx
///   c3 = (bounce << 8) | dim_tag
#[inline]
pub fn philox4x32_10(
    frame_index: u32,
    pixel_linear_t: u32,
    sample_idx: u32,
    bounce: u32,
    dim_tag: u32,
    seed: u64,
) -> [f32; 4] {
    let mut ctr = [
        frame_index,
        pixel_linear_t,
        sample_idx,
        (bounce << 8) | (dim_tag & 0xFF),
    ];
    let mut key = [seed as u32, (seed >> 32) as u32];

    let mut r = 0;
    while r < 10 {
        ctr = philox_round(ctr, key);
        key[0] = key[0].wrapping_add(PHILOX_W0);
        key[1] = key[1].wrapping_add(PHILOX_W1);
        r += 1;
    }

    const INV_2_24: f32 = 1.0 / 16_777_216.0;
    [
        ((ctr[0] >> 8) as f32) * INV_2_24,
        ((ctr[1] >> 8) as f32) * INV_2_24,
        ((ctr[2] >> 8) as f32) * INV_2_24,
        ((ctr[3] >> 8) as f32) * INV_2_24,
    ]
}

/// Raw integer output of Philox-4x32-10 (useful for cross-language test vectors).
pub fn philox4x32_10_u32(ctr_in: [u32; 4], key_in: [u32; 2]) -> [u32; 4] {
    let mut ctr = ctr_in;
    let mut key = key_in;
    let mut r = 0;
    while r < 10 {
        ctr = philox_round(ctr, key);
        key[0] = key[0].wrapping_add(PHILOX_W0);
        key[1] = key[1].wrapping_add(PHILOX_W1);
        r += 1;
    }
    ctr
}

/// Target-subpixel low-discrepancy phase offset (delta_x, delta_y) for scale factor s in {1, 2, 3}.
#[inline]
pub const fn subpixel_phase_offset(frame_index: u32, scale: u32) -> (u32, u32) {
    match scale {
        1 => (0, 0),
        2 => match frame_index & 3 {
            0 => (0, 0),
            1 => (1, 1),
            2 => (1, 0),
            _ => (0, 1),
        },
        3 => match frame_index % 9 {
            0 => (0, 0),
            1 => (1, 2),
            2 => (2, 1),
            3 => (1, 0),
            4 => (2, 2),
            5 => (0, 1),
            6 => (2, 0),
            7 => (0, 2),
            _ => (1, 1),
        },
        _ => (frame_index % scale, (frame_index / scale) % scale),
    }
}

/// Plastic-constant R2 quasi-random 2D low-discrepancy sequence (Martin Roberts).
/// Strictly prefix-coupled: `sample_idx` in `0..low_spp` is always an exact prefix of `0..high_spp`.
#[inline]
pub fn r2_sample_2d(sample_idx: u32) -> [f32; 2] {
    // Fract(n * alpha_i) in fixed-point u32 (exact wrap mod 2^32, zero precision loss for large n):
    // alpha1 = 1 / phi_2   = 0.7548776662466927 -> 0xC13FA9A9
    // alpha2 = 1 / phi_2^2 = 0.5698402909980532 -> 0x91E10DA5
    const A1: u32 = 0xC13F_A9A9;
    const A2: u32 = 0x91E1_0DA5;
    const INV_2_24: f32 = 1.0 / 16_777_216.0;
    let u = sample_idx.wrapping_mul(A1).wrapping_add(0x8000_0000);
    let v = sample_idx.wrapping_mul(A2).wrapping_add(0x8000_0000);
    [
        ((u >> 8) as f32) * INV_2_24,
        ((v >> 8) as f32) * INV_2_24,
    ]
}

#[inline(always)]
fn fract01(x: f32) -> f32 {
    x - libm::floorf(x)
}

/// Deterministic 2D blue-noise-like screen-space shift using an interleaved gradient
/// / golden-ratio lattice rank combined with per-frame Philox key decorrelation.
/// Stateless, `no_std`, zero lookup tables, and bitwise-identical across CPU/WASM/GLSL.
#[inline]
pub fn blue_noise_shift_2d(x_t: u32, y_t: u32, frame_index: u32, seed: u64) -> [f32; 2] {
    // 16x16 Bayer/interleaved rank distributes neighboring pixels uniformly across [0, 1)
    let bx = x_t & 15;
    let by = y_t & 15;
    let mut rank: u32 = 0;
    let mut i = 0;
    while i < 4 {
        let bit_x = (bx >> i) & 1;
        let bit_y = (by >> i) & 1;
        let shift = (3 - i) * 2;
        rank |= ((bit_x ^ bit_y) << 1 | bit_y) << shift;
        i += 1;
    }
    let tile_base = (rank as f32) * (1.0 / 256.0);

    // Tile-level + temporal Cranley-Patterson rotation keyed by (tile_id, frame_index, seed)
    let tile_id = ((y_t >> 4) << 16) | (x_t >> 4);
    let rot = philox4x32_10(frame_index, tile_id, 0, 0xFF, 0xFE, seed);
    let s0 = fract01(tile_base + rot[0]);
    let s1 = fract01(((rank.wrapping_mul(167) & 255) as f32) * (1.0 / 256.0) + rot[1]);
    [s0, s1]
}

/// E59: Cranley-Patterson rotated R2 blue-noise 2D sample keyed by `(frame, pixel, sample, bounce, dim, seed)`.
/// Guarantees high-frequency screen-space error distribution (easier for KPCN/Transformers to fuse)
/// while preserving strict exact prefix coupling (`low_spp` subset of `high_spp`).
#[inline]
pub fn philox4x32_10_bn(
    frame_index: u32,
    x_t: u32,
    y_t: u32,
    sample_idx: u32,
    bounce: u32,
    dim_tag: u32,
    seed: u64,
) -> [f32; 2] {
    let base = r2_sample_2d(sample_idx);
    let bn = blue_noise_shift_2d(x_t, y_t, frame_index, seed);
    let dim_rot = philox4x32_10(frame_index, 0, bounce, dim_tag, 0xFD, seed);
    [
        fract01(base[0] + bn[0] + dim_rot[0]),
        fract01(base[1] + bn[1] + dim_rot[1]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e59_blue_noise_range_and_neighbor_spread() {
        let mut min_dist_sum = 0.0f32;
        let mut pairs = 0u32;
        for y in 0..16u32 {
            for x in 0..16u32 {
                let s = philox4x32_10_bn(7, x, y, 0, 0, DIM_FILTER_X, 918273645);
                assert!(s[0] >= 0.0 && s[0] < 1.0);
                assert!(s[1] >= 0.0 && s[1] < 1.0);
                // Prefix coupling determinism check
                let s_rep = philox4x32_10_bn(7, x, y, 0, 0, DIM_FILTER_X, 918273645);
                assert_eq!(s[0].to_bits(), s_rep[0].to_bits());
                assert_eq!(s[1].to_bits(), s_rep[1].to_bits());

                if x + 1 < 16 {
                    let s2 = philox4x32_10_bn(7, x + 1, y, 0, 0, DIM_FILTER_X, 918273645);
                    let mut dx = (s[0] - s2[0]).abs();
                    if dx > 0.5 {
                        dx = 1.0 - dx;
                    }
                    min_dist_sum += dx;
                    pairs += 1;
                }
            }
        }
        // Expected mean toroidal 1D distance for uniform random is 0.25; Bayer/R2 blue-noise should exceed 0.30
        let mean_dx = min_dist_sum / (pairs as f32);
        assert!(mean_dx > 0.30, "expected high-frequency neighbor spread, got {}", mean_dx);
    }
}

