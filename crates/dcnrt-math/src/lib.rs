#![no_std]

pub mod demod;
pub mod prng;
pub mod vec;

pub use demod::{demodulate_split, f_env_approx, remodulate_split};
pub use prng::{
    blue_noise_shift_2d, philox4x32_10, philox4x32_10_bn, philox4x32_10_u32, r2_sample_2d,
    subpixel_phase_offset, umul32_hi_lo_split, DIM_BSDF_DIR, DIM_BSDF_LOBE, DIM_FILTER_X,
    DIM_FILTER_Y, DIM_LENS_U, DIM_LENS_V, DIM_NEE_LIGHT, DIM_NEE_U, DIM_NEE_V, DIM_RR,
    DIM_SHUTTER,
};
pub use vec::{
    clamp_f32, lerpf, oct_decode, oct_encode, smoothstep, Mat4, Quat, RigidPose, Vec2, Vec3, Vec4,
};
