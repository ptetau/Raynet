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
