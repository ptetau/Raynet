//! Deterministic IEEE-754 vector, quaternion, matrix, and octahedral normal math via libm.

use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};
use libm::{acosf, copysignf, fabsf, sinf, sqrtf, tanf};

#[inline(always)]
pub fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
pub fn lerpf(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline(always)]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if fabsf(denom) < 1e-8 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = clamp_f32((x - edge0) / denom, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    #[inline(always)]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    #[inline(always)]
    pub fn length(self) -> f32 {
        sqrtf(self.x * self.x + self.y * self.y)
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    #[inline(always)]
    pub fn from_array(a: [f32; 3]) -> Self {
        Self { x: a[0], y: a[1], z: a[2] }
    }

    #[inline(always)]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline(always)]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline(always)]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline(always)]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline(always)]
    pub fn length(self) -> f32 {
        sqrtf(self.length_sq())
    }

    #[inline(always)]
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 1e-12 {
            let inv = 1.0 / len;
            Self::new(self.x * inv, self.y * inv, self.z * inv)
        } else {
            Self::ZERO
        }
    }

    #[inline(always)]
    pub fn normalize_or(self, fallback: Self) -> Self {
        let len = self.length();
        if len > 1e-12 {
            let inv = 1.0 / len;
            Self::new(self.x * inv, self.y * inv, self.z * inv)
        } else {
            fallback
        }
    }

    #[inline(always)]
    pub fn min(self, o: Self) -> Self {
        Self::new(
            if self.x < o.x { self.x } else { o.x },
            if self.y < o.y { self.y } else { o.y },
            if self.z < o.z { self.z } else { o.z },
        )
    }

    #[inline(always)]
    pub fn max(self, o: Self) -> Self {
        Self::new(
            if self.x > o.x { self.x } else { o.x },
            if self.y > o.y { self.y } else { o.y },
            if self.z > o.z { self.z } else { o.z },
        )
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        Self::new(fabsf(self.x), fabsf(self.y), fabsf(self.z))
    }

    #[inline(always)]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Self::new(
            lerpf(self.x, o.x, t),
            lerpf(self.y, o.y, t),
            lerpf(self.z, o.z, t),
        )
    }

    #[inline(always)]
    pub fn hadamard(self, o: Self) -> Self {
        Self::new(self.x * o.x, self.y * o.y, self.z * o.z)
    }

    #[inline(always)]
    pub fn max_component(self) -> f32 {
        let m = if self.x > self.y { self.x } else { self.y };
        if m > self.z { m } else { self.z }
    }

    #[inline(always)]
    pub fn clamp(self, lo: f32, hi: f32) -> Self {
        Self::new(
            clamp_f32(self.x, lo, hi),
            clamp_f32(self.y, lo, hi),
            clamp_f32(self.z, lo, hi),
        )
    }

    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl AddAssign for Vec3 {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl SubAssign for Vec3 {
    #[inline(always)]
    fn sub_assign(&mut self, o: Self) {
        self.x -= o.x;
        self.y -= o.y;
        self.z -= o.z;
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Mul<Vec3> for f32 {
    type Output = Vec3;
    #[inline(always)]
    fn mul(self, v: Vec3) -> Vec3 {
        Vec3::new(self * v.x, self * v.y, self * v.z)
    }
}

impl MulAssign<f32> for Vec3 {
    #[inline(always)]
    fn mul_assign(&mut self, s: f32) {
        self.x *= s;
        self.y *= s;
        self.z *= s;
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn div(self, s: f32) -> Self {
        let inv = 1.0 / s;
        Self::new(self.x * inv, self.y * inv, self.z * inv)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    #[inline(always)]
    pub const fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[inline(always)]
    pub const fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    #[inline(always)]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let len = sqrtf(self.dot(self));
        if len > 1e-12 {
            let inv = 1.0 / len;
            Self::from_xyzw(self.x * inv, self.y * inv, self.z * inv, self.w * inv)
        } else {
            Self::IDENTITY
        }
    }

    #[inline]
    pub fn conjugate(self) -> Self {
        Self::from_xyzw(-self.x, -self.y, -self.z, self.w)
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::from_xyzw(
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
        )
    }

    #[inline]
    pub fn rotate_vec3(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v) * 2.0;
        v + t * self.w + qv.cross(t)
    }

    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        let half = angle_rad * 0.5;
        let s = sinf(half);
        let c = libm::cosf(half);
        let a = axis.normalize_or(Vec3::Y);
        Self::from_xyzw(a.x * s, a.y * s, a.z * s, c).normalize()
    }

    #[inline]
    pub fn integrate_ang_vel(self, ang_vel: Vec3, dt: f32) -> Self {
        let speed = ang_vel.length();
        if speed * dt < 1e-8 {
            return self;
        }
        let dq = Self::from_axis_angle(ang_vel, speed * dt);
        dq.mul(self).normalize()
    }

    /// Shortest-arc spherical linear interpolation.
    pub fn slerp(self, mut other: Self, t: f32) -> Self {
        let mut d = self.dot(other);
        if d < 0.0 {
            other = Self::from_xyzw(-other.x, -other.y, -other.z, -other.w);
            d = -d;
        }
        d = clamp_f32(d, 0.0, 1.0);
        if d > 0.9995 {
            return Self::from_xyzw(
                lerpf(self.x, other.x, t),
                lerpf(self.y, other.y, t),
                lerpf(self.z, other.z, t),
                lerpf(self.w, other.w, t),
            )
            .normalize();
        }
        let theta_0 = acosf(d);
        let theta = theta_0 * t;
        let sin_theta = sinf(theta);
        let sin_theta_0 = sinf(theta_0);
        let s0 = libm::cosf(theta) - d * sin_theta / sin_theta_0;
        let s1 = sin_theta / sin_theta_0;
        Self::from_xyzw(
            self.x * s0 + other.x * s1,
            self.y * s0 + other.y * s1,
            self.z * s0 + other.z * s1,
            self.w * s0 + other.w * s1,
        )
        .normalize()
    }

    /// Extracts unit quaternion from an orthonormal 3x3 basis (right, up, forward_neg_z).
    pub fn from_basis(right: Vec3, up: Vec3, back: Vec3) -> Self {
        let m00 = right.x;
        let m01 = up.x;
        let m02 = back.x;
        let m10 = right.y;
        let m11 = up.y;
        let m12 = back.y;
        let m20 = right.z;
        let m21 = up.z;
        let m22 = back.z;
        let trace = m00 + m11 + m22;
        if trace > 0.0 {
            let s = sqrtf(trace + 1.0) * 2.0;
            Self::from_xyzw((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
                .normalize()
        } else if m00 > m11 && m00 > m22 {
            let s = sqrtf(1.0 + m00 - m11 - m22) * 2.0;
            Self::from_xyzw(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
                .normalize()
        } else if m11 > m22 {
            let s = sqrtf(1.0 + m11 - m00 - m22) * 2.0;
            Self::from_xyzw((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
                .normalize()
        } else {
            let s = sqrtf(1.0 + m22 - m00 - m11) * 2.0;
            Self::from_xyzw((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
                .normalize()
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RigidPose {
    pub pos: Vec3,
    pub rot: Quat,
}

impl RigidPose {
    pub const IDENTITY: Self = Self { pos: Vec3::ZERO, rot: Quat::IDENTITY };

    #[inline]
    pub const fn new(pos: Vec3, rot: Quat) -> Self {
        Self { pos, rot }
    }

    #[inline]
    pub fn lerp_slerp(&self, other: &Self, t: f32) -> Self {
        Self {
            pos: self.pos.lerp(other.pos, t),
            rot: self.rot.slerp(other.rot, t),
        }
    }

    #[inline]
    pub fn transform_point(&self, local: Vec3) -> Vec3 {
        self.pos + self.rot.rotate_vec3(local)
    }

    #[inline]
    pub fn inv_transform_point(&self, world: Vec3) -> Vec3 {
        self.rot.conjugate().rotate_vec3(world - self.pos)
    }

    #[inline]
    pub fn inv_transform_dir(&self, world_dir: Vec3) -> Vec3 {
        self.rot.conjugate().rotate_vec3(world_dir)
    }

    #[inline]
    pub fn transform_dir(&self, local_dir: Vec3) -> Vec3 {
        self.rot.rotate_vec3(local_dir)
    }
}

/// Column-major 4x4 matrix matching GLSL `mat4` and `frame_manifest.json` `view_proj_col_major`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Mat4 {
    pub cols: [f32; 16],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ],
    };

    pub fn perspective_rh_gl(vfov_rad: f32, aspect: f32, near_z: f32, far_z: f32) -> Self {
        let f = 1.0 / tanf(vfov_rad * 0.5);
        let nf = 1.0 / (near_z - far_z);
        Self {
            cols: [
                f / aspect, 0.0, 0.0, 0.0,
                0.0, f, 0.0, 0.0,
                0.0, 0.0, (far_z + near_z) * nf, -1.0,
                0.0, 0.0, (2.0 * far_z * near_z) * nf, 0.0,
            ],
        }
    }

    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalize_or(Vec3::new(0.0, 0.0, -1.0));
        let s = f.cross(up).normalize_or(Vec3::X);
        let u = s.cross(f);
        Self {
            cols: [
                s.x, u.x, -f.x, 0.0,
                s.y, u.y, -f.y, 0.0,
                s.z, u.z, -f.z, 0.0,
                -s.dot(eye), -u.dot(eye), f.dot(eye), 1.0,
            ],
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        let mut out = [0.0f32; 16];
        let a = &self.cols;
        let b = &rhs.cols;
        let mut col = 0;
        while col < 4 {
            let mut row = 0;
            while row < 4 {
                out[col * 4 + row] = a[0 * 4 + row] * b[col * 4 + 0]
                    + a[1 * 4 + row] * b[col * 4 + 1]
                    + a[2 * 4 + row] * b[col * 4 + 2]
                    + a[3 * 4 + row] * b[col * 4 + 3];
                row += 1;
            }
            col += 1;
        }
        Self { cols: out }
    }

    pub fn transform_vec4(self, v: Vec4) -> Vec4 {
        let c = &self.cols;
        Vec4::new(
            c[0] * v.x + c[4] * v.y + c[8] * v.z + c[12] * v.w,
            c[1] * v.x + c[5] * v.y + c[9] * v.z + c[13] * v.w,
            c[2] * v.x + c[6] * v.y + c[10] * v.z + c[14] * v.w,
            c[3] * v.x + c[7] * v.y + c[11] * v.z + c[15] * v.w,
        )
    }

    /// Projects a world point to NDC [-1, 1]^3; returns (ndc_x, ndc_y, ndc_z, clip_w).
    pub fn project_ndc(self, p: Vec3) -> (f32, f32, f32, f32) {
        let v = self.transform_vec4(Vec4::new(p.x, p.y, p.z, 1.0));
        let inv_w = if fabsf(v.w) > 1e-8 { 1.0 / v.w } else { 1.0 };
        (v.x * inv_w, v.y * inv_w, v.z * inv_w, v.w)
    }
}

/// Octahedral unit normal encoding to [-1, 1]^2.
#[inline]
pub fn oct_encode(n: Vec3) -> [f32; 2] {
    let l1 = fabsf(n.x) + fabsf(n.y) + fabsf(n.z);
    if l1 < 1e-12 {
        return [0.0, 0.0];
    }
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let tx = (1.0 - fabsf(oy)) * copysignf(1.0, ox);
        let ty = (1.0 - fabsf(ox)) * copysignf(1.0, oy);
        ox = tx;
        oy = ty;
    }
    [ox, oy]
}

/// Octahedral normal decoding from [-1, 1]^2 to unit Vec3.
#[inline]
pub fn oct_decode(o: [f32; 2]) -> Vec3 {
    let mut nx = o[0];
    let mut ny = o[1];
    let nz = 1.0 - fabsf(nx) - fabsf(ny);
    if nz < 0.0 {
        let tx = (1.0 - fabsf(ny)) * copysignf(1.0, nx);
        let ty = (1.0 - fabsf(nx)) * copysignf(1.0, ny);
        nx = tx;
        ny = ty;
    }
    Vec3::new(nx, ny, nz).normalize_or(Vec3::Y)
}
