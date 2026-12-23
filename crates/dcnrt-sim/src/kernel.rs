//! Deterministic 240 Hz sorted-ID rigid-body kernel, hinge constraints, pose history,
//! and GPU SCENE_TEX packer.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;
use dcnrt_math::{
    clamp_f32, subpixel_phase_offset, Mat4, Quat, RigidPose, Vec3,
};
use libm::{cosf, fabsf, powf, sinf, sqrtf};

pub const SIM_DT: f32 = 1.0 / 240.0;
pub const SUBSTEPS_PER_FRAME: u32 = 4;
pub const MAX_CLUSTERS: usize = 12;
pub const GPU_MAX_BODIES: usize = 96;
pub const GPU_TEX_WIDTH: usize = 64;
pub const GPU_TEX_HEIGHT: usize = 16;
pub const MAX_HISTORY_FRAMES: usize = 256;

pub const FLAG_TRANSMISSIVE: u32 = 1 << 0;
pub const FLAG_CONDUCTOR: u32 = 1 << 1;
pub const FLAG_SSS: u32 = 1 << 2;
pub const FLAG_NEWLY_SPAWNED: u32 = 1 << 3;

pub const PATTERN_SOLID: u32 = 0;
pub const PATTERN_FLOOR_GRID: u32 = 1;
pub const PATTERN_CERAMIC_STRIPE: u32 = 2;
pub const PATTERN_DOMINO_PIP: u32 = 3;
pub const PATTERN_HYBRID_DECK: u32 = 4;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ShapeKind {
    Sphere { radius: f32 },
    Box { half_extents: Vec3, chamfer: f32 },
    Cylinder { radius: f32, half_height: f32 },
}

impl ShapeKind {
    pub fn bounding_radius(self) -> f32 {
        match self {
            ShapeKind::Sphere { radius } => radius,
            ShapeKind::Box { half_extents, .. } => half_extents.length(),
            ShapeKind::Cylinder { radius, half_height } => {
                sqrtf(radius * radius + half_height * half_height)
            }
        }
    }

    pub fn local_half_extents(self) -> (Vec3, f32, u32) {
        match self {
            ShapeKind::Sphere { radius } => (Vec3::splat(radius), radius, 0),
            ShapeKind::Box { half_extents, chamfer } => (half_extents, chamfer, 1),
            ShapeKind::Cylinder { radius, half_height } => {
                (Vec3::new(radius, half_height, radius), radius, 2)
            }
        }
    }

    pub fn curvature_kappa(self) -> f32 {
        match self {
            ShapeKind::Sphere { radius } => {
                if radius > 1e-4 { 1.0 / radius } else { 0.0 }
            }
            ShapeKind::Cylinder { radius, .. } => {
                if radius > 1e-4 { 0.5 / radius } else { 0.0 }
            }
            ShapeKind::Box { .. } => 0.0,
        }
    }

    pub fn inv_inertia_local(self, inv_mass: f32) -> Vec3 {
        if inv_mass <= 0.0 {
            return Vec3::ZERO;
        }
        let mass = 1.0 / inv_mass;
        match self {
            ShapeKind::Sphere { radius } => {
                let i = 0.4 * mass * radius * radius;
                Vec3::splat(if i > 1e-9 { 1.0 / i } else { 0.0 })
            }
            ShapeKind::Box { half_extents, .. } => {
                let hx = half_extents.x * 2.0;
                let hy = half_extents.y * 2.0;
                let hz = half_extents.z * 2.0;
                let ix = (mass / 12.0) * (hy * hy + hz * hz);
                let iy = (mass / 12.0) * (hx * hx + hz * hz);
                let iz = (mass / 12.0) * (hx * hx + hy * hy);
                Vec3::new(
                    if ix > 1e-9 { 1.0 / ix } else { 0.0 },
                    if iy > 1e-9 { 1.0 / iy } else { 0.0 },
                    if iz > 1e-9 { 1.0 / iz } else { 0.0 },
                )
            }
            ShapeKind::Cylinder { radius, half_height } => {
                let h = half_height * 2.0;
                let iy = 0.5 * mass * radius * radius;
                let ixz = (mass / 12.0) * (3.0 * radius * radius + h * h);
                Vec3::new(
                    if ixz > 1e-9 { 1.0 / ixz } else { 0.0 },
                    if iy > 1e-9 { 1.0 / iy } else { 0.0 },
                    if ixz > 1e-9 { 1.0 / ixz } else { 0.0 },
                )
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MaterialSpec {
    pub albedo_diff: Vec3,
    pub spec_f0: Vec3,
    pub roughness: f32,
    pub ior: f32,
    pub flags: u32,
    pub pattern_id: u32,
}

impl Default for MaterialSpec {
    fn default() -> Self {
        Self {
            albedo_diff: Vec3::splat(0.65),
            spec_f0: Vec3::splat(0.04),
            roughness: 0.6,
            ior: 1.5,
            flags: 0,
            pattern_id: PATTERN_SOLID,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HingeSpec {
    pub pivot_world: Vec3,
    pub axis_world: Vec3,
    pub arm_local: Vec3,
    pub base_rot: Quat,
    pub angle: f32,
    pub ang_vel: f32,
    pub min_angle: f32,
    pub max_angle: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub rest_angle: f32,
    pub inertia: f32,
    pub released: bool,
}

impl HingeSpec {
    pub fn pose(&self) -> RigidPose {
        let q_hinge = Quat::from_axis_angle(self.axis_world, self.angle);
        let rot = q_hinge.mul(self.base_rot).normalize();
        let pos = self.pivot_world + q_hinge.rotate_vec3(self.arm_local);
        RigidPose { pos, rot }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BodyRole {
    Normal,
    JuggleBall { phase: f32, pair_side: f32, manual_perturbed: bool },
    JugglePaddle { base_x: f32, phase: f32 },
    MalletArm,
    Domino { index: u32 },
    Seesaw,
    Pendulum,
    Gong,
    ShutterBaffle,
    Dice,
    Flipper,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RigidBody {
    pub entity_id: u32,
    pub cluster_hint: u8,
    pub shape: ShapeKind,
    pub material: MaterialSpec,
    pub inv_mass: f32,
    pub inv_inertia_local: Vec3,
    pub restitution: f32,
    pub friction: f32,
    pub pose: RigidPose,
    pub lin_vel: Vec3,
    pub ang_vel: Vec3,
    pub hinge: Option<HingeSpec>,
    pub role: BodyRole,
    pub spawn_age_frames: u32,
}

impl RigidBody {
    pub fn is_dynamic(&self) -> bool {
        self.inv_mass > 0.0 || self.hinge.is_some()
    }

    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let r = match self.shape {
            ShapeKind::Sphere { radius } => Vec3::splat(radius),
            ShapeKind::Box { half_extents, .. } => {
                // Tight OBB projection onto world axes
                let rx = self.pose.rot.rotate_vec3(Vec3::X).abs() * half_extents.x;
                let ry = self.pose.rot.rotate_vec3(Vec3::Y).abs() * half_extents.y;
                let rz = self.pose.rot.rotate_vec3(Vec3::Z).abs() * half_extents.z;
                rx + ry + rz
            }
            ShapeKind::Cylinder { radius, half_height } => {
                let ax = self.pose.rot.rotate_vec3(Vec3::Y).abs();
                let disc = Vec3::new(
                    sqrtf(clamp_f32(1.0 - ax.x * ax.x, 0.0, 1.0)) * radius,
                    sqrtf(clamp_f32(1.0 - ax.y * ax.y, 0.0, 1.0)) * radius,
                    sqrtf(clamp_f32(1.0 - ax.z * ax.z, 0.0, 1.0)) * radius,
                );
                ax * half_height + disc
            }
        };
        (self.pose.pos - r, self.pose.pos + r)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LightState {
    pub id: u32,
    pub light_type: u32, // 0=area_rect, 1=spot_track, 2=slit_area
    pub pos: Vec3,
    pub dir: Vec3,
    pub color_rgb: Vec3,
    pub intensity: f32,
    pub size_or_cone: f32,
    pub enabled: bool,
    pub shutter_open: f32,
    pub prev_effective_flux: f32,
    pub just_toggled: bool,
}

impl LightState {
    pub fn effective_flux(&self) -> f32 {
        if self.enabled {
            self.intensity * clamp_f32(self.shutter_open, 0.0, 1.0)
        } else {
            0.0
        }
    }

    pub fn flux_delta_ratio(&self) -> f32 {
        let curr = self.effective_flux();
        let prev = self.prev_effective_flux;
        let denom = if prev > 1e-3 { prev } else if curr > 1e-3 { curr } else { 1.0 };
        (curr - prev) / denom
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ActiveEvent {
    ImpulseContact { tick: u32, entity_a: u32, entity_b: u32, magnitude_ns: f32 },
    UserPoke { tick: u32, entity: u32, force_vec: Vec3 },
    ShutterTrip { tick: u32, open: bool },
    EntitySpawn { tick: u32, entity: u32 },
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum InputEvent {
    PokeBody { entity_id: u32, impulse: Vec3 },
    SetGravity { scale: f32 },
    ToggleShutter,
    SpawnExtraBall,
    SetCursorWorld { x: f32, z: f32 },
    CameraWhip { yaw_delta: f32, pitch_delta: f32 },
    TriggerHardCut,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ContactPairKey {
    pub a: u32,
    pub b: u32,
}

#[derive(Copy, Clone, Debug)]
struct ContactManifold {
    idx_a: usize,
    idx_b: usize,
    key: ContactPairKey,
    normal_a_to_b: Vec3,
    point_world: Vec3,
    penetration: f32,
}

#[derive(Clone, Debug)]
pub struct WorldSnapshot {
    pub tick: u32,
    pub poses: Vec<(u32, RigidPose)>,
    pub lights: Vec<LightState>,
}

impl WorldSnapshot {
    pub fn pose_for(&self, entity_id: u32) -> Option<RigidPose> {
        // Binary search since poses are strictly sorted by entity_id.
        self.poses
            .binary_search_by_key(&entity_id, |&(id, _)| id)
            .ok()
            .map(|i| self.poses[i].1)
    }
}

#[derive(Clone, Debug)]
pub struct SubstepWindow {
    pub snapshots: [WorldSnapshot; 5],
}

impl SubstepWindow {
    pub fn sample_pose(&self, entity_id: u32, tau_norm: f32) -> RigidPose {
        let t_scaled = clamp_f32(tau_norm, 0.0, 1.0) * 4.0;
        let idx = clamp_f32(libm::floorf(t_scaled), 0.0, 3.0) as usize;
        let frac = t_scaled - (idx as f32);
        let p0 = self.snapshots[idx].pose_for(entity_id).unwrap_or(RigidPose::IDENTITY);
        let p1 = self.snapshots[idx + 1].pose_for(entity_id).unwrap_or(p0);
        p0.lerp_slerp(&p1, frac)
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct ClusterAabb {
    pub min: Vec3,
    pub max: Vec3,
    pub start_idx: u32,
    pub end_idx: u32,
}

#[repr(C)]
#[derive(Clone)]
pub struct PackedSceneGpu {
    pub data: [f32; GPU_TEX_WIDTH * GPU_TEX_HEIGHT * 4],
}

impl Default for PackedSceneGpu {
    fn default() -> Self {
        Self {
            data: [0.0; GPU_TEX_WIDTH * GPU_TEX_HEIGHT * 4],
        }
    }
}

impl PackedSceneGpu {
    #[inline]
    pub fn set_texel(&mut self, x: usize, y: usize, v: [f32; 4]) {
        let idx = (y * GPU_TEX_WIDTH + x) * 4;
        self.data[idx] = v[0];
        self.data[idx + 1] = v[1];
        self.data[idx + 2] = v[2];
        self.data[idx + 3] = v[3];
    }
}

#[derive(Clone, Debug)]
pub struct CameraState {
    pub pos_world: Vec3,
    pub target_world: Vec3,
    pub rot_quat_xyzw: Quat,
    pub vfov_deg: f32,
    pub near_z: f32,
    pub far_z: f32,
    pub jitter_px: [f32; 2],
    pub view_proj: Mat4,
    pub inv_view_proj: Mat4,
}

impl CameraState {
    pub fn from_look_at(
        pos: Vec3,
        target: Vec3,
        vfov_deg: f32,
        aspect: f32,
        near_z: f32,
        far_z: f32,
        jitter_px: [f32; 2],
    ) -> Self {
        let f = (target - pos).normalize_or(Vec3::new(0.0, 0.0, -1.0));
        let world_up = if fabsf(f.y) > 0.98 { Vec3::Z } else { Vec3::Y };
        let r = f.cross(world_up).normalize_or(Vec3::X);
        let u = r.cross(f).normalize_or(Vec3::Y);
        let rot = Quat::from_basis(r, u, -f);
        let proj = Mat4::perspective_rh_gl(
            vfov_deg * (core::f32::consts::PI / 180.0),
            aspect,
            near_z,
            far_z,
        );
        let view = Mat4::look_at_rh(pos, target, u);
        let view_proj = proj.mul(view);
        let inv_view_proj = invert_mat4(view_proj);
        Self {
            pos_world: pos,
            target_world: target,
            rot_quat_xyzw: rot,
            vfov_deg,
            near_z,
            far_z,
            jitter_px,
            view_proj,
            inv_view_proj,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SimTelemetry {
    pub scene_id: u32,
    pub scene_name: &'static str,
    pub frame_index: u32,
    pub curr_sim_tick: u32,
    pub prev_rendered_sim_tick: u32,
    pub illumination_step_score: f32,
    pub hard_cut_reset: bool,
    pub gong_hit: bool,
    pub shutter_tripped: bool,
    pub domino_toppled_count: u32,
}

#[derive(Clone, Debug)]
pub struct HistoryFrame {
    pub frame_index: u32,
    pub sim_tick: u32,
    pub snapshot: WorldSnapshot,
    pub substeps: [WorldSnapshot; 5],
    pub camera: CameraState,
    pub shutter_tripped: bool,
    pub gong_hit: bool,
}

pub struct SimWorld {
    pub scene_id: u32,
    pub scene_name: &'static str,
    pub variant_holdout: bool,
    pub seed: u64,
    pub sim_tick: u32,
    pub frame_index: u32,
    pub prev_rendered_sim_tick: u32,
    pub gravity_scale: f32,
    pub paused: bool,
    pub bodies: Vec<RigidBody>,
    pub lights: Vec<LightState>,
    pub events: Vec<ActiveEvent>,
    pub pending_events: Vec<ActiveEvent>,
    pub ambient_rgb: Vec3,
    pub sky_intensity: f32,
    pub ev100: f32,
    pub exposure_scale: f32,
    pub prev_exposure_scale: f32,
    pub illumination_step_score: f32,
    pub hard_cut_reset: bool,
    pub pending_cut: bool,
    pub cursor_xz: [f32; 2],
    pub gong_hit: bool,
    pub shutter_tripped: bool,
    pub extra_spawn_counter: u32,
    pub camera: CameraState,
    pub prev_camera: CameraState,
    pub substep_ring: [WorldSnapshot; 5],
    pub history: Vec<HistoryFrame>,
    pub scrub_cursor: Option<usize>,
    pub gpu_buf: PackedSceneGpu,
}

impl SimWorld {
    pub fn new(scene_id: u32, scene_name: &'static str, seed: u64, variant_holdout: bool) -> Self {
        let cam = CameraState::from_look_at(
            Vec3::new(0.0, 1.05, 1.85),
            Vec3::new(0.0, 0.55, 0.0),
            46.0,
            16.0 / 9.0,
            0.05,
            50.0,
            [0.0, 0.0],
        );
        let empty_snap = WorldSnapshot { tick: 0, poses: Vec::new(), lights: Vec::new() };
        Self {
            scene_id,
            scene_name,
            variant_holdout,
            seed,
            sim_tick: 0,
            frame_index: 0,
            prev_rendered_sim_tick: 0,
            gravity_scale: 1.0,
            paused: false,
            bodies: Vec::new(),
            lights: Vec::new(),
            events: Vec::new(),
            pending_events: Vec::new(),
            ambient_rgb: Vec3::new(0.04, 0.045, 0.05),
            sky_intensity: 0.12,
            ev100: 1.0,
            exposure_scale: 0.5,
            prev_exposure_scale: 0.5,
            illumination_step_score: 0.0,
            hard_cut_reset: true,
            pending_cut: false,
            cursor_xz: [0.0, 0.0],
            gong_hit: false,
            shutter_tripped: false,
            extra_spawn_counter: 0,
            camera: cam.clone(),
            prev_camera: cam,
            substep_ring: [
                empty_snap.clone(),
                empty_snap.clone(),
                empty_snap.clone(),
                empty_snap.clone(),
                empty_snap,
            ],
            history: Vec::new(),
            scrub_cursor: None,
            gpu_buf: PackedSceneGpu::default(),
        }
    }

    pub fn finalize_init(&mut self) {
        self.bodies.sort_by_key(|b| b.entity_id);
        for l in &mut self.lights {
            l.prev_effective_flux = l.effective_flux();
            l.just_toggled = false;
        }
        let snap = self.capture_snapshot();
        self.substep_ring = [snap.clone(), snap.clone(), snap.clone(), snap.clone(), snap];
        self.push_history_frame();
    }

    pub fn capture_snapshot(&self) -> WorldSnapshot {
        let mut poses = Vec::with_capacity(self.bodies.len());
        for b in &self.bodies {
            poses.push((b.entity_id, b.pose));
        }
        poses.sort_by_key(|&(id, _)| id);
        WorldSnapshot {
            tick: self.sim_tick,
            poses,
            lights: self.lights.clone(),
        }
    }

    fn push_history_frame(&mut self) {
        if self.history.len() >= MAX_HISTORY_FRAMES {
            self.history.remove(0);
        }
        self.history.push(HistoryFrame {
            frame_index: self.frame_index,
            sim_tick: self.sim_tick,
            snapshot: self.capture_snapshot(),
            substeps: self.substep_ring.clone(),
            camera: self.camera.clone(),
            shutter_tripped: self.shutter_tripped,
            gong_hit: self.gong_hit,
        });
    }

    pub fn apply_input(&mut self, ev: InputEvent) {
        match ev {
            InputEvent::PokeBody { entity_id, impulse } => {
                if let Some(b) = self.bodies.iter_mut().find(|b| b.entity_id == entity_id) {
                    let max_imp = 2.5;
                    let len = impulse.length();
                    let clamped = if len > max_imp { impulse * (max_imp / len) } else { impulse };
                    if let Some(ref mut h) = b.hinge {
                        h.released = true;
                        let r = b.pose.pos - h.pivot_world;
                        let tau = r.cross(clamped).dot(h.axis_world);
                        h.ang_vel = clamp_f32(h.ang_vel + tau / h.inertia, -18.0, 18.0);
                    } else if b.inv_mass > 0.0 {
                        b.lin_vel = clamp_vec_speed(b.lin_vel + clamped * b.inv_mass, 18.0);
                        if let BodyRole::JuggleBall { ref mut manual_perturbed, .. } = b.role {
                            *manual_perturbed = true;
                        }
                    }
                    self.pending_events.push(ActiveEvent::UserPoke {
                        tick: self.sim_tick,
                        entity: entity_id,
                        force_vec: clamped,
                    });
                }
            }
            InputEvent::SetGravity { scale } => {
                self.gravity_scale = clamp_f32(scale, 0.2, 2.5);
            }
            InputEvent::ToggleShutter => {
                self.set_shutter_tripped(!self.shutter_tripped);
            }
            InputEvent::SpawnExtraBall => {
                self.spawn_extra_ball();
            }
            InputEvent::SetCursorWorld { x, z } => {
                self.cursor_xz = [clamp_f32(x, -3.5, 3.5), clamp_f32(z, -3.5, 3.5)];
                for l in &mut self.lights {
                    if l.light_type == 1 && self.scene_id == 3 {
                        let target = Vec3::new(self.cursor_xz[0], 0.0, self.cursor_xz[1]);
                        l.dir = (target - l.pos).normalize_or(Vec3::new(0.0, -1.0, 0.0));
                    }
                }
            }
            InputEvent::CameraWhip { .. } => {}
            InputEvent::TriggerHardCut => {
                self.pending_cut = true;
            }
        }
    }

    pub fn set_shutter_tripped(&mut self, tripped: bool) {
        self.shutter_tripped = tripped;
        for b in &mut self.bodies {
            if let BodyRole::ShutterBaffle = b.role {
                if let Some(ref mut h) = b.hinge {
                    h.released = true;
                    h.rest_angle = if tripped { h.max_angle } else { h.min_angle };
                }
            }
        }
        // Toggle warm slit / cool fill lights for Scene 2, or rim light for Scene 1/3
        if self.scene_id == 2 {
            for l in &mut self.lights {
                if l.id == 20 {
                    l.enabled = !tripped;
                    l.shutter_open = if tripped { 0.0 } else { 1.0 };
                    l.just_toggled = true;
                } else if l.id == 21 {
                    l.enabled = tripped;
                    l.shutter_open = if tripped { 1.0 } else { 0.0 };
                    l.just_toggled = true;
                }
            }
        } else if let Some(l) = self.lights.iter_mut().find(|l| l.light_type == 1) {
            l.enabled = !tripped;
            l.shutter_open = if l.enabled { 1.0 } else { 0.0 };
            l.just_toggled = true;
        }
        self.pending_events.push(ActiveEvent::ShutterTrip {
            tick: self.sim_tick,
            open: !tripped,
        });
    }

    pub fn spawn_extra_ball(&mut self) {
        if self.bodies.len() >= GPU_MAX_BODIES {
            return;
        }
        self.extra_spawn_counter += 1;
        let n = self.extra_spawn_counter;
        let eid = 900 + n;
        let u0 = (n as f32) * 0.37;
        let u1 = (n as f32) * 0.61;
        let mut spawn_pos = Vec3::new(
            ((u0 - libm::floorf(u0)) - 0.5) * 0.55,
            1.42,
            ((u1 - libm::floorf(u1)) - 0.5) * 0.40,
        );
        // Spawn clearance safeguard: nudge upward until no overlap with existing dynamic bodies.
        let r = 0.055;
        let mut guard = 0;
        while guard < 12 {
            let mut clear = true;
            for b in &self.bodies {
                if (b.pose.pos - spawn_pos).length() < (b.shape.bounding_radius() + r + 0.02) {
                    clear = false;
                    break;
                }
            }
            if clear {
                break;
            }
            spawn_pos.y += 0.12;
            guard += 1;
        }

        let mat = match n % 3 {
            0 => MaterialSpec {
                albedo_diff: Vec3::ZERO,
                spec_f0: Vec3::new(0.95, 0.96, 0.97),
                roughness: 0.04,
                ior: 1.49,
                flags: FLAG_TRANSMISSIVE | FLAG_NEWLY_SPAWNED,
                pattern_id: PATTERN_SOLID,
            },
            1 => MaterialSpec {
                albedo_diff: Vec3::ZERO,
                spec_f0: Vec3::new(0.92, 0.78, 0.46),
                roughness: 0.14,
                ior: 1.5,
                flags: FLAG_CONDUCTOR | FLAG_NEWLY_SPAWNED,
                pattern_id: PATTERN_SOLID,
            },
            _ => MaterialSpec {
                albedo_diff: Vec3::new(0.90, 0.88, 0.82),
                spec_f0: Vec3::splat(0.045),
                roughness: 0.25,
                ior: 1.5,
                flags: FLAG_NEWLY_SPAWNED,
                pattern_id: PATTERN_CERAMIC_STRIPE,
            },
        };
        let shape = ShapeKind::Sphere { radius: r };
        let inv_mass = 1.0 / 0.28;
        self.bodies.push(RigidBody {
            entity_id: eid,
            cluster_hint: 2,
            shape,
            material: mat,
            inv_mass,
            inv_inertia_local: shape.inv_inertia_local(inv_mass),
            restitution: 0.76,
            friction: 0.32,
            pose: RigidPose::new(spawn_pos, Quat::IDENTITY),
            lin_vel: Vec3::new(((n % 3) as f32 - 1.0) * 0.45, -0.35, 0.12),
            ang_vel: Vec3::new(2.0, 3.5, -1.5),
            hinge: None,
            role: BodyRole::Normal,
            spawn_age_frames: 0,
        });
        self.bodies.sort_by_key(|b| b.entity_id);
        self.pending_events.push(ActiveEvent::EntitySpawn {
            tick: self.sim_tick,
            entity: eid,
        });
    }

    pub fn step_frame(
        &mut self,
        substeps: u32,
        new_camera: CameraState,
        width_t: u32,
        height_t: u32,
        low_spp: u32,
        shutter_ratio: f32,
    ) {
        self.events = core::mem::take(&mut self.pending_events);
        self.prev_camera = self.camera.clone();
        self.camera = new_camera;
        self.prev_exposure_scale = self.exposure_scale;
        self.exposure_scale = powf(2.0, -self.ev100);
        self.prev_rendered_sim_tick = self.sim_tick;

        for (i, l) in self.lights.iter_mut().enumerate() {
            let prev_f = self.substep_ring[4]
                .lights
                .get(i)
                .map(|pl| pl.effective_flux())
                .unwrap_or_else(|| l.effective_flux());
            l.prev_effective_flux = prev_f;
            l.just_toggled = false;
        }
        for b in &mut self.bodies {
            b.spawn_age_frames = b.spawn_age_frames.saturating_add(1);
            if b.spawn_age_frames > 1 {
                b.material.flags &= !FLAG_NEWLY_SPAWNED;
            }
        }

        if self.paused || substeps == 0 {
            let snap = self.capture_snapshot();
            self.substep_ring = [snap.clone(), snap.clone(), snap.clone(), snap.clone(), snap];
        } else {
            self.scrub_cursor = None;
            let n_steps = if substeps > 4 { 4 } else { substeps };
            self.substep_ring[0] = self.capture_snapshot();
            let mut s = 0;
            while s < n_steps {
                self.step_substep();
                let snap = self.capture_snapshot();
                self.substep_ring[(s + 1) as usize] = snap;
                s += 1;
            }
            let last = self.substep_ring[n_steps as usize].clone();
            let mut fill = n_steps + 1;
            while fill < 5 {
                self.substep_ring[fill as usize] = last.clone();
                fill += 1;
            }
        }
        self.events.append(&mut self.pending_events);

        // Update orbiting rim light in Scene 1
        if self.scene_id == 1 && !self.paused {
            let t = (self.sim_tick as f32) * SIM_DT;
            if let Some(l) = self.lights.iter_mut().find(|l| l.light_type == 1) {
                let ang = t * 0.85;
                l.pos = Vec3::new(cosf(ang) * 2.1, 1.85, sinf(ang) * 2.1);
                l.dir = (Vec3::new(0.0, 0.55, 0.0) - l.pos).normalize_or(Vec3::new(0.0, -1.0, 0.0));
            }
        }

        // Compute continuous illumination_step_score from light flux changes
        let mut max_delta = 0.0f32;
        let mut total_flux = 0.0f32;
        for l in &mut self.lights {
            let c = l.effective_flux();
            let p = l.prev_effective_flux;
            let d = fabsf(c - p);
            l.just_toggled = d > 1e-3;
            if d > max_delta {
                max_delta = d;
            }
            total_flux += if c > p { c } else { p };
        }
        self.illumination_step_score = clamp_f32(
            max_delta / (if total_flux > 1e-3 { total_flux } else { 1.0 }),
            0.0,
            1.0,
        );

        self.hard_cut_reset = self.pending_cut || self.frame_index == 0;
        self.pending_cut = false;
        self.frame_index += 1;

        if !self.paused {
            self.push_history_frame();
        }
        self.pack_gpu_scene(width_t, height_t, low_spp, shutter_ratio);
    }

    pub fn scrub_history(&mut self, frames_back: u32, width_t: u32, height_t: u32, low_spp: u32, shutter_ratio: f32) {
        if self.history.is_empty() {
            return;
        }
        let max_idx = self.history.len() - 1;
        let target_idx = max_idx.saturating_sub(frames_back as usize);
        let hf = self.history[target_idx].clone();
        self.paused = true;
        self.scrub_cursor = Some(target_idx);
        self.prev_rendered_sim_tick = self.sim_tick;
        self.sim_tick = hf.sim_tick;
        for (id, pose) in &hf.snapshot.poses {
            if let Some(b) = self.bodies.iter_mut().find(|b| b.entity_id == *id) {
                b.pose = *pose;
            }
        }
        self.lights = hf.snapshot.lights.clone();
        self.substep_ring = hf.substeps;
        self.shutter_tripped = hf.shutter_tripped;
        self.gong_hit = hf.gong_hit;
        self.hard_cut_reset = true;
        self.illumination_step_score = 1.0;
        self.pack_gpu_scene(width_t, height_t, low_spp, shutter_ratio);
    }

    fn step_substep(&mut self) {
        self.sim_tick += 1;
        let dt = SIM_DT;
        let g = Vec3::new(0.0, -9.81 * self.gravity_scale, 0.0);
        let t_now = (self.sim_tick as f32) * dt;

        // 1. Role-specific drivers & gravity integration (sorted entity order)
        let mut auto_trip_shutter = false;
        let mut release_pendulum = false;
        let mut seesaw_tipped = false;

        for b in &mut self.bodies {
            match b.role {
                BodyRole::JugglePaddle { base_x, phase } => {
                    let y = 0.20 + 0.03 * sinf(t_now * 4.2 + phase);
                    let target_p = Vec3::new(base_x, y, 0.0);
                    b.lin_vel = (target_p - b.pose.pos) * (1.0 / dt);
                    b.pose.pos = target_p;
                }
                BodyRole::JuggleBall { phase, mut pair_side, manual_perturbed } => {
                    b.lin_vel += g * dt;
                    // Self-sustaining juggling arc when unperturbed
                    if !manual_perturbed && b.pose.pos.y <= 0.28 && b.lin_vel.y < 0.0 {
                        // Launch cleanly to the opposite paddle with slight staggered phase
                        let target_x = -pair_side * 0.42;
                        let target_z = 0.10 * sinf(phase * 2.1 + t_now * 0.7);
                        let flight_t = 0.86 / sqrtf(clamp_f32(self.gravity_scale, 0.3, 2.5));
                        let vy = 0.5 * 9.81 * self.gravity_scale * flight_t;
                        let vx = (target_x - b.pose.pos.x) / flight_t;
                        let vz = (target_z - b.pose.pos.z) / flight_t;
                        b.lin_vel = Vec3::new(vx, vy, vz);
                        b.ang_vel = Vec3::new(1.8 * pair_side, 3.2, -2.5 * pair_side);
                        pair_side = -pair_side;
                        b.role = BodyRole::JuggleBall { phase, pair_side, manual_perturbed: false };
                    }
                    b.pose.pos += b.lin_vel * dt;
                    b.pose.rot = b.pose.rot.integrate_ang_vel(b.ang_vel, dt);
                }
                BodyRole::MalletArm => {
                    if let Some(ref mut h) = b.hinge {
                        if self.sim_tick == 30 {
                            h.released = true;
                        }
                        if h.released {
                            let torque = -h.stiffness * (h.angle - h.rest_angle) - h.damping * h.ang_vel;
                            h.ang_vel += (torque / h.inertia) * dt;
                            h.angle += h.ang_vel * dt;
                            if h.angle < h.min_angle {
                                h.angle = h.min_angle;
                                h.ang_vel = -h.ang_vel * 0.2;
                            } else if h.angle > h.max_angle {
                                h.angle = h.max_angle;
                                h.ang_vel = -h.ang_vel * 0.2;
                            }
                            b.pose = h.pose();
                            b.ang_vel = h.axis_world * h.ang_vel;
                            let r = b.pose.pos - h.pivot_world;
                            b.lin_vel = (h.axis_world * h.ang_vel).cross(r);
                        }
                    }
                }
                BodyRole::Seesaw => {
                    if let Some(ref mut h) = b.hinge {
                        let torque = -h.stiffness * (h.angle - h.rest_angle) - h.damping * h.ang_vel;
                        h.ang_vel += (torque / h.inertia) * dt;
                        h.angle += h.ang_vel * dt;
                        if h.angle < h.min_angle {
                            h.angle = h.min_angle;
                            h.ang_vel = 0.0;
                        } else if h.angle > h.max_angle {
                            h.angle = h.max_angle;
                            h.ang_vel = 0.0;
                        }
                        if fabsf(h.angle) > 0.10 {
                            seesaw_tipped = true;
                        }
                        b.pose = h.pose();
                        b.ang_vel = h.axis_world * h.ang_vel;
                    }
                }
                BodyRole::Pendulum | BodyRole::Gong | BodyRole::ShutterBaffle | BodyRole::Flipper => {
                    if let Some(ref mut h) = b.hinge {
                        if h.released {
                            let grav_torque = if matches!(b.role, BodyRole::Pendulum) {
                                // Gravity torque on pendulum bob around Z pivot
                                let r = b.pose.pos - h.pivot_world;
                                r.cross(Vec3::new(0.0, -9.81 * self.gravity_scale * 0.5, 0.0)).dot(h.axis_world)
                            } else {
                                0.0
                            };
                            let spring = -h.stiffness * (h.angle - h.rest_angle) - h.damping * h.ang_vel;
                            h.ang_vel += ((spring + grav_torque) / h.inertia) * dt;
                            h.angle += h.ang_vel * dt;
                            if h.angle < h.min_angle {
                                h.angle = h.min_angle;
                                h.ang_vel = -h.ang_vel * 0.35;
                            } else if h.angle > h.max_angle {
                                h.angle = h.max_angle;
                                h.ang_vel = -h.ang_vel * 0.35;
                            }
                            b.pose = h.pose();
                            b.ang_vel = h.axis_world * h.ang_vel;
                            let r = b.pose.pos - h.pivot_world;
                            b.lin_vel = (h.axis_world * h.ang_vel).cross(r);
                        }
                    }
                }
                BodyRole::Normal | BodyRole::Domino { .. } | BodyRole::Dice => {
                    if b.inv_mass > 0.0 {
                        b.lin_vel += g * dt;
                        b.lin_vel *= 1.0 - 0.08 * dt;
                        b.ang_vel *= 1.0 - 0.12 * dt;
                        b.lin_vel = clamp_vec_speed(b.lin_vel, 18.0);
                        b.pose.pos += b.lin_vel * dt;
                        b.pose.rot = b.pose.rot.integrate_ang_vel(b.ang_vel, dt);
                    }
                }
            }
        }

        if seesaw_tipped {
            release_pendulum = true;
        }
        if release_pendulum {
            for b in &mut self.bodies {
                if matches!(b.role, BodyRole::Pendulum) {
                    if let Some(ref mut h) = b.hinge {
                        h.released = true;
                    }
                }
            }
        }

        // 2. Deterministic Contact Detection (sorted i < j)
        let n_bodies = self.bodies.len();
        let mut manifolds: Vec<ContactManifold> = Vec::new();
        for i in 0..n_bodies {
            let (min_a, max_a) = self.bodies[i].world_aabb();
            for j in (i + 1)..n_bodies {
                let a = &self.bodies[i];
                let b = &self.bodies[j];
                if !a.is_dynamic() && !b.is_dynamic() {
                    continue;
                }
                let pg_pair = (matches!(a.role, BodyRole::Pendulum) && matches!(b.role, BodyRole::Gong))
                    || (matches!(b.role, BodyRole::Pendulum) && matches!(a.role, BodyRole::Gong));
                if a.hinge.is_some() && b.hinge.is_some() && !pg_pair {
                    continue;
                }
                let (min_b, max_b) = b.world_aabb();
                if max_a.x < min_b.x || min_a.x > max_b.x
                    || max_a.y < min_b.y || min_a.y > max_b.y
                    || max_a.z < min_b.z || min_a.z > max_b.z
                {
                    continue;
                }
                if let Some((normal, point, pen)) = detect_contact(a, b) {
                    manifolds.push(ContactManifold {
                        idx_a: i,
                        idx_b: j,
                        key: ContactPairKey { a: a.entity_id, b: b.entity_id },
                        normal_a_to_b: normal,
                        point_world: point,
                        penetration: pen,
                    });
                }
            }
        }

        manifolds.sort_by_key(|m| m.key);

        // 3. Sequential PGS Impulse Solve (10 iterations) + Position Stabilization
        for iter in 0..10 {
            for m in &manifolds {
                let (a_ptr, b_ptr) = if m.idx_a < m.idx_b {
                    let (left, right) = self.bodies.split_at_mut(m.idx_b);
                    (&mut left[m.idx_a], &mut right[0])
                } else {
                    continue;
                };
                let j_mag = solve_contact_impulse(a_ptr, b_ptr, m.normal_a_to_b, m.point_world, m.penetration, iter == 0);
                if iter == 0 && j_mag > 0.04 {
                    self.events.push(ActiveEvent::ImpulseContact {
                        tick: self.sim_tick,
                        entity_a: m.key.a,
                        entity_b: m.key.b,
                        magnitude_ns: j_mag,
                    });
                    if (matches!(a_ptr.role, BodyRole::Gong) && matches!(b_ptr.role, BodyRole::Pendulum))
                        || (matches!(b_ptr.role, BodyRole::Gong) && matches!(a_ptr.role, BodyRole::Pendulum))
                    {
                        if !self.gong_hit {
                            self.gong_hit = true;
                            auto_trip_shutter = true;
                        }
                    }
                }
            }
        }

        // Positional projection to avoid sinking
        for m in &manifolds {
            let (left, right) = self.bodies.split_at_mut(m.idx_b);
            let a = &mut left[m.idx_a];
            let b = &mut right[0];
            let inv_m_a = if a.hinge.is_some() { 0.0 } else { a.inv_mass };
            let inv_m_b = if b.hinge.is_some() { 0.0 } else { b.inv_mass };
            let inv_sum = inv_m_a + inv_m_b;
            if inv_sum <= 1e-8 || m.penetration <= 0.0004 {
                continue;
            }
            let corr = ((m.penetration - 0.0004) * 0.65) / inv_sum;
            let shift = m.normal_a_to_b * corr;
            if inv_m_a > 0.0 {
                a.pose.pos -= shift * inv_m_a;
            }
            if inv_m_b > 0.0 {
                b.pose.pos += shift * inv_m_b;
            }
        }

        if auto_trip_shutter && !self.shutter_tripped {
            self.set_shutter_tripped(true);
        }
    }

    /// Ray-pick dynamic body for interactive click-to-poke.
    pub fn pick_body(&self, ray_origin: Vec3, ray_dir: Vec3) -> Option<(u32, f32, Vec3)> {
        let mut best_t = f32::MAX;
        let mut best: Option<(u32, f32, Vec3)> = None;
        for b in &self.bodies {
            if !b.is_dynamic() {
                continue;
            }
            if let Some((t, n)) = intersect_body(b, &b.pose, ray_origin, ray_dir) {
                if t > 0.02 && t < best_t {
                    best_t = t;
                    best = Some((b.entity_id, t, n));
                }
            }
        }
        best
    }

    pub fn telemetry(&self) -> SimTelemetry {
        let mut toppled = 0u32;
        for b in &self.bodies {
            if matches!(b.role, BodyRole::Domino { .. }) {
                let up = b.pose.rot.rotate_vec3(Vec3::Y);
                if up.y < 0.88 {
                    toppled += 1;
                }
            }
        }
        SimTelemetry {
            scene_id: self.scene_id,
            scene_name: self.scene_name,
            frame_index: self.frame_index,
            curr_sim_tick: self.sim_tick,
            prev_rendered_sim_tick: self.prev_rendered_sim_tick,
            illumination_step_score: self.illumination_step_score,
            hard_cut_reset: self.hard_cut_reset,
            gong_hit: self.gong_hit,
            shutter_tripped: self.shutter_tripped,
            domino_toppled_count: toppled,
        }
    }

    /// Packs current simulation + camera + 12 cluster AABBs into `gpu_buf` (`64 x 16 RGBA32F`).
    pub fn pack_gpu_scene(&mut self, width_t: u32, height_t: u32, low_spp: u32, shutter_ratio: f32) {
        let (dx, dy) = subpixel_phase_offset(self.frame_index, 2);
        let n_bodies = self.bodies.len().min(GPU_MAX_BODIES);
        let n_lights = self.lights.len().min(4);

        // Group bodies by cluster_hint (0..MAX_CLUSTERS) into contiguous slots
        let mut order: Vec<usize> = (0..n_bodies).collect();
        order.sort_by_key(|&i| (self.bodies[i].cluster_hint as usize % MAX_CLUSTERS, self.bodies[i].entity_id));

        let mut clusters = [ClusterAabb::default(); MAX_CLUSTERS];
        for c in &mut clusters {
            c.min = Vec3::splat(1e6);
            c.max = Vec3::splat(-1e6);
            c.start_idx = 0;
            c.end_idx = 0;
        }

        let mut slot = 0usize;
        for c_id in 0..MAX_CLUSTERS {
            clusters[c_id].start_idx = slot as u32;
            while slot < order.len() {
                let b_idx = order[slot];
                let ch = (self.bodies[b_idx].cluster_hint as usize) % MAX_CLUSTERS;
                if ch != c_id {
                    break;
                }
                let (bmin, bmax) = self.bodies[b_idx].world_aabb();
                clusters[c_id].min = clusters[c_id].min.min(bmin - Vec3::splat(0.02));
                clusters[c_id].max = clusters[c_id].max.max(bmax + Vec3::splat(0.02));
                slot += 1;
            }
            clusters[c_id].end_idx = slot as u32;
        }

        // Row 0: Header, Cameras
        self.gpu_buf.set_texel(0, 0, [width_t as f32, height_t as f32, 2.0, self.frame_index as f32]);
        self.gpu_buf.set_texel(1, 0, [dx as f32, dy as f32, low_spp as f32, shutter_ratio]);
        self.gpu_buf.set_texel(2, 0, [self.sim_tick as f32, self.prev_rendered_sim_tick as f32, self.exposure_scale, self.prev_exposure_scale]);
        self.gpu_buf.set_texel(3, 0, [if self.hard_cut_reset { 1.0 } else { 0.0 }, self.illumination_step_score, n_bodies as f32, n_lights as f32]);
        self.gpu_buf.set_texel(4, 0, [self.camera.pos_world.x, self.camera.pos_world.y, self.camera.pos_world.z, self.camera.vfov_deg]);
        self.gpu_buf.set_texel(5, 0, [self.camera.jitter_px[0], self.camera.jitter_px[1], self.prev_camera.jitter_px[0], self.prev_camera.jitter_px[1]]);
        self.gpu_buf.set_texel(6, 0, [self.cursor_xz[0], self.cursor_xz[1], self.scene_id as f32, if self.variant_holdout { 1.0 } else { 0.0 }]);
        self.gpu_buf.set_texel(7, 0, [self.ambient_rgb.x, self.ambient_rgb.y, self.ambient_rgb.z, self.sky_intensity]);

        for c in 0..4 {
            let m = &self.camera.view_proj.cols;
            self.gpu_buf.set_texel(8 + c, 0, [m[c * 4], m[c * 4 + 1], m[c * 4 + 2], m[c * 4 + 3]]);
            let pm = &self.prev_camera.view_proj.cols;
            self.gpu_buf.set_texel(12 + c, 0, [pm[c * 4], pm[c * 4 + 1], pm[c * 4 + 2], pm[c * 4 + 3]]);
            let im = &self.camera.inv_view_proj.cols;
            self.gpu_buf.set_texel(16 + c, 0, [im[c * 4], im[c * 4 + 1], im[c * 4 + 2], im[c * 4 + 3]]);
        }
        self.gpu_buf.set_texel(20, 0, [self.prev_camera.pos_world.x, self.prev_camera.pos_world.y, self.prev_camera.pos_world.z, self.camera.near_z]);
        let fwd = (self.camera.target_world - self.camera.pos_world).normalize_or(Vec3::new(0.0, 0.0, -1.0));
        self.gpu_buf.set_texel(21, 0, [fwd.x, fwd.y, fwd.z, self.camera.far_z]);
        let mut max_flux_delta = 0.0f32;
        for l in &self.lights {
            let d = fabsf(l.flux_delta_ratio());
            if d > max_flux_delta {
                max_flux_delta = d;
            }
        }
        self.gpu_buf.set_texel(22, 0, [clamp_f32(max_flux_delta, 0.0, 2.0), 0.0, 0.0, 0.0]);

        // Row 1: Lights (4 lights x 3 texels)
        for l_idx in 0..n_lights {
            let l = &self.lights[l_idx];
            let flux = l.effective_flux();
            self.gpu_buf.set_texel(l_idx * 3, 1, [l.pos.x, l.pos.y, l.pos.z, if l.enabled { 1.0 } else { 0.0 }]);
            self.gpu_buf.set_texel(l_idx * 3 + 1, 1, [l.color_rgb.x * flux, l.color_rgb.y * flux, l.color_rgb.z * flux, l.size_or_cone]);
            self.gpu_buf.set_texel(l_idx * 3 + 2, 1, [l.dir.x, l.dir.y, l.dir.z, l.light_type as f32]);
        }

        // Row 2: 12 Cluster AABBs (2 texels per cluster)
        for c_id in 0..MAX_CLUSTERS {
            let cl = clusters[c_id];
            self.gpu_buf.set_texel(c_id * 2, 2, [cl.min.x, cl.min.y, cl.min.z, cl.start_idx as f32]);
            self.gpu_buf.set_texel(c_id * 2 + 1, 2, [cl.max.x, cl.max.y, cl.max.z, cl.end_idx as f32]);
        }

        // Rows 4..15: Up to 96 Rigid Bodies (8 bodies per row x 8 texels per body)
        for (gpu_idx, &b_idx) in order.iter().enumerate() {
            let b = &self.bodies[b_idx];
            let prev_pose = self.substep_ring[0].pose_for(b.entity_id).unwrap_or(b.pose);
            let (he, chamfer_or_r, shape_code) = b.shape.local_half_extents();
            let row = 4 + (gpu_idx >> 3);
            let col = (gpu_idx & 7) * 8;
            self.gpu_buf.set_texel(col, row, [b.pose.pos.x, b.pose.pos.y, b.pose.pos.z, b.entity_id as f32]);
            self.gpu_buf.set_texel(col + 1, row, b.pose.rot.to_array());
            self.gpu_buf.set_texel(col + 2, row, [prev_pose.pos.x, prev_pose.pos.y, prev_pose.pos.z, shape_code as f32]);
            self.gpu_buf.set_texel(col + 3, row, prev_pose.rot.to_array());
            self.gpu_buf.set_texel(col + 4, row, [he.x, he.y, he.z, chamfer_or_r]);
            self.gpu_buf.set_texel(col + 5, row, [b.material.albedo_diff.x, b.material.albedo_diff.y, b.material.albedo_diff.z, b.material.roughness]);
            self.gpu_buf.set_texel(col + 6, row, [b.material.spec_f0.x, b.material.spec_f0.y, b.material.spec_f0.z, b.material.ior]);
            self.gpu_buf.set_texel(col + 7, row, [b.material.flags as f32, b.material.pattern_id as f32, b.shape.curvature_kappa(), if b.is_dynamic() { 1.0 } else { 0.0 }]);
        }
    }

    pub fn format_manifest_json(&self, width_t: u32, height_t: u32, low_spp: u32, high_spp: u32, shutter_ratio: f32) -> String {
        let (dx, dy) = subpixel_phase_offset(self.frame_index, 2);
        let mut s = String::with_capacity(2048);
        let _ = write!(
            s,
            "{{\"schema_version\":\"0.2\",\"scene_id\":\"{}\",\"resolution\":{{\"internal\":[{},{}],\"target\":[{},{}],\"upscale_factor\":2,\"subpixel_phase_xy\":[{},{}]}},\"timing\":{{\"frame_index\":{},\"curr_sim_tick\":{},\"prev_rendered_sim_tick\":{},\"sim_dt_sec\":0.0041666667,\"shutter_open_ratio\":{:.4}}},\"rng_seed\":{},\"low_spp\":{},\"high_spp\":{},\"exposure\":{{\"ev100\":{:.3},\"exposure_scale\":{:.6},\"prev_exposure_scale\":{:.6}}},\"camera\":{{\"pos_world\":[{:.4},{:.4},{:.4}],\"rot_quat_xyzw\":[{:.6},{:.6},{:.6},{:.6}],\"vfov_deg\":{:.2},\"near_z\":{:.3},\"far_z\":{:.2},\"jitter_px\":[{:.4},{:.4}]}},\"hard_cut_reset\":{},\"illumination_step_score\":{:.4},\"lights\":[",
            self.scene_name,
            width_t / 2,
            height_t / 2,
            width_t,
            height_t,
            dx,
            dy,
            self.frame_index,
            self.sim_tick,
            self.prev_rendered_sim_tick,
            shutter_ratio,
            self.seed,
            low_spp,
            high_spp,
            self.ev100,
            self.exposure_scale,
            self.prev_exposure_scale,
            self.camera.pos_world.x,
            self.camera.pos_world.y,
            self.camera.pos_world.z,
            self.camera.rot_quat_xyzw.x,
            self.camera.rot_quat_xyzw.y,
            self.camera.rot_quat_xyzw.z,
            self.camera.rot_quat_xyzw.w,
            self.camera.vfov_deg,
            self.camera.near_z,
            self.camera.far_z,
            self.camera.jitter_px[0],
            self.camera.jitter_px[1],
            self.hard_cut_reset,
            self.illumination_step_score,
        );
        for (i, l) in self.lights.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"id\":{},\"effective_flux\":{:.2},\"prev_effective_flux\":{:.2},\"flux_delta_ratio\":{:.3},\"enabled\":{},\"just_toggled\":{},\"shutter_open\":{:.2}}}",
                l.id,
                l.effective_flux(),
                l.prev_effective_flux,
                l.flux_delta_ratio(),
                l.enabled,
                l.just_toggled,
                l.shutter_open
            );
        }
        s.push_str("],\"active_events\":");
        let _ = write!(s, "{}", self.events.len());
        s.push_str(",\"gong_hit\":");
        let _ = write!(s, "{}", self.gong_hit);
        s.push_str(",\"shutter_tripped\":");
        let _ = write!(s, "{}", self.shutter_tripped);
        s.push('}');
        s
    }
}

#[inline]
fn clamp_vec_speed(v: Vec3, max_speed: f32) -> Vec3 {
    let l = v.length();
    if l > max_speed { v * (max_speed / l) } else { v }
}

fn solve_contact_impulse(
    a: &mut RigidBody,
    b: &mut RigidBody,
    normal: Vec3,
    point: Vec3,
    penetration: f32,
    first_iter: bool,
) -> f32 {
    let ra = point - a.pose.pos;
    let rb = point - b.pose.pos;
    let va = a.lin_vel + a.ang_vel.cross(ra);
    let vb = b.lin_vel + b.ang_vel.cross(rb);
    let rv = vb - va;
    let vel_along_n = rv.dot(normal);

    let inv_ma = if a.hinge.is_some() { 0.0 } else { a.inv_mass };
    let inv_mb = if b.hinge.is_some() { 0.0 } else { b.inv_mass };
    let ia_term = if let Some(h) = a.hinge {
        let k = ra.cross(normal).dot(h.axis_world);
        (k * k) / h.inertia
    } else if a.inv_mass > 0.0 {
        let raxn = a.pose.inv_transform_dir(ra.cross(normal));
        raxn.hadamard(a.inv_inertia_local).dot(raxn)
    } else {
        0.0
    };
    let ib_term = if let Some(h) = b.hinge {
        let k = rb.cross(normal).dot(h.axis_world);
        (k * k) / h.inertia
    } else if b.inv_mass > 0.0 {
        let rbxn = b.pose.inv_transform_dir(rb.cross(normal));
        rbxn.hadamard(b.inv_inertia_local).dot(rbxn)
    } else {
        0.0
    };
    let eff_inv_mass = inv_ma + inv_mb + ia_term + ib_term;
    if eff_inv_mass <= 1e-8 {
        return 0.0;
    }

    let rest = if vel_along_n < -0.5 {
        if a.restitution < b.restitution { a.restitution } else { b.restitution }
    } else {
        0.0
    };
    let bias = if penetration > 0.001 {
        0.12 * (penetration - 0.001) / SIM_DT
    } else {
        0.0
    };
    let mut j = (-(1.0 + rest) * vel_along_n + bias) / eff_inv_mass;
    if j < 0.0 {
        return 0.0;
    }
    if first_iter && j > 10.0 {
        j = 10.0;
    }
    let impulse = normal * j;
    apply_body_impulse(a, -impulse, ra);
    apply_body_impulse(b, impulse, rb);

    // Tangential Coulomb friction
    let tangent = (rv - normal * vel_along_n).normalize_or_zero();
    if tangent.length_sq() > 0.5 {
        let mu = sqrtf(a.friction * b.friction);
        let jt = clamp_f32(-rv.dot(tangent) / eff_inv_mass, -j * mu, j * mu);
        let f_imp = tangent * jt;
        apply_body_impulse(a, -f_imp, ra);
        apply_body_impulse(b, f_imp, rb);
    }
    j
}

fn apply_body_impulse(b: &mut RigidBody, imp: Vec3, r: Vec3) {
    if let Some(ref mut h) = b.hinge {
        h.released = true;
        let tau = r.cross(imp).dot(h.axis_world);
        h.ang_vel = clamp_f32(h.ang_vel + tau / h.inertia, -22.0, 22.0);
        b.ang_vel = h.axis_world * h.ang_vel;
    } else if b.inv_mass > 0.0 {
        b.lin_vel = clamp_vec_speed(b.lin_vel + imp * b.inv_mass, 18.0);
        let dw_local = b.pose.inv_transform_dir(r.cross(imp)).hadamard(b.inv_inertia_local);
        b.ang_vel = clamp_vec_speed(b.ang_vel + b.pose.transform_dir(dw_local), 35.0);
    }
}

fn detect_contact(a: &RigidBody, b: &RigidBody) -> Option<(Vec3, Vec3, f32)> {
    match (a.shape, b.shape) {
        (ShapeKind::Sphere { radius: ra }, ShapeKind::Sphere { radius: rb }) => {
            let d = b.pose.pos - a.pose.pos;
            let dist = d.length();
            let sum = ra + rb;
            if dist < sum {
                let n = if dist > 1e-6 { d / dist } else { Vec3::Y };
                let p = a.pose.pos + n * (ra - 0.5 * (sum - dist));
                Some((n, p, sum - dist))
            } else {
                None
            }
        }
        (ShapeKind::Sphere { radius }, ShapeKind::Box { half_extents, .. }) => {
            sphere_vs_box(a.pose.pos, radius, &b.pose, half_extents)
        }
        (ShapeKind::Box { half_extents, .. }, ShapeKind::Sphere { radius }) => {
            sphere_vs_box(b.pose.pos, radius, &a.pose, half_extents).map(|(n, p, pen)| (-n, p, pen))
        }
        (ShapeKind::Sphere { radius: rs }, ShapeKind::Cylinder { radius: rc, half_height }) => {
            sphere_vs_cylinder(a.pose.pos, rs, &b.pose, rc, half_height)
        }
        (ShapeKind::Cylinder { radius: rc, half_height }, ShapeKind::Sphere { radius: rs }) => {
            sphere_vs_cylinder(b.pose.pos, rs, &a.pose, rc, half_height).map(|(n, p, pen)| (-n, p, pen))
        }
        (ShapeKind::Box { half_extents: ha, .. }, ShapeKind::Box { half_extents: hb, .. }) => {
            box_vs_box(&a.pose, ha, &b.pose, hb)
        }
        _ => None,
    }
}

fn sphere_vs_box(s_pos: Vec3, radius: f32, box_pose: &RigidPose, half: Vec3) -> Option<(Vec3, Vec3, f32)> {
    let local = box_pose.inv_transform_point(s_pos);
    let clamped = Vec3::new(
        clamp_f32(local.x, -half.x, half.x),
        clamp_f32(local.y, -half.y, half.y),
        clamp_f32(local.z, -half.z, half.z),
    );
    let diff = local - clamped;
    let d2 = diff.length_sq();
    if d2 < radius * radius {
        if d2 > 1e-10 {
            let d = sqrtf(d2);
            let n_local = diff / d;
            let n_world = box_pose.transform_dir(-n_local);
            let pt = box_pose.transform_point(clamped);
            Some((n_world, pt, radius - d))
        } else {
            // Sphere center inside box: push out closest face
            let dx = half.x - fabsf(local.x);
            let dy = half.y - fabsf(local.y);
            let dz = half.z - fabsf(local.z);
            let (n_local, pen) = if dy <= dx && dy <= dz {
                (Vec3::new(0.0, if local.y >= 0.0 { -1.0 } else { 1.0 }, 0.0), dy + radius)
            } else if dx <= dz {
                (Vec3::new(if local.x >= 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0), dx + radius)
            } else {
                (Vec3::new(0.0, 0.0, if local.z >= 0.0 { -1.0 } else { 1.0 }), dz + radius)
            };
            Some((box_pose.transform_dir(n_local), s_pos, pen))
        }
    } else {
        None
    }
}

fn sphere_vs_cylinder(s_pos: Vec3, rs: f32, c_pose: &RigidPose, rc: f32, hh: f32) -> Option<(Vec3, Vec3, f32)> {
    let local = c_pose.inv_transform_point(s_pos);
    let y_clamped = clamp_f32(local.y, -hh, hh);
    let r_xz = sqrtf(local.x * local.x + local.z * local.z);
    let (cx, cz) = if r_xz > rc && r_xz > 1e-6 {
        (local.x * rc / r_xz, local.z * rc / r_xz)
    } else {
        (local.x, local.z)
    };
    let closest = Vec3::new(cx, y_clamped, cz);
    let diff = local - closest;
    let d2 = diff.length_sq();
    if d2 < rs * rs && d2 > 1e-10 {
        let d = sqrtf(d2);
        let n_world = c_pose.transform_dir(-(diff / d));
        Some((n_world, c_pose.transform_point(closest), rs - d))
    } else {
        None
    }
}

/// Deterministic SAT Box-vs-Box contact detector (6 face axes + 9 edge cross axes).
fn box_vs_box(pa: &RigidPose, ha: Vec3, pb: &RigidPose, hb: Vec3) -> Option<(Vec3, Vec3, f32)> {
    let axes_a = [
        pa.rot.rotate_vec3(Vec3::X),
        pa.rot.rotate_vec3(Vec3::Y),
        pa.rot.rotate_vec3(Vec3::Z),
    ];
    let axes_b = [
        pb.rot.rotate_vec3(Vec3::X),
        pb.rot.rotate_vec3(Vec3::Y),
        pb.rot.rotate_vec3(Vec3::Z),
    ];
    let d = pb.pos - pa.pos;

    let mut min_pen = f32::MAX;
    let mut best_axis = Vec3::Y;
    let mut best_is_face_a = true;

    let proj_radius = |axis: Vec3, axes: &[Vec3; 3], h: Vec3| -> f32 {
        fabsf(axis.dot(axes[0])) * h.x
            + fabsf(axis.dot(axes[1])) * h.y
            + fabsf(axis.dot(axes[2])) * h.z
    };

    for i in 0..3 {
        let axis = axes_a[i];
        let dist = fabsf(d.dot(axis));
        let ra = match i { 0 => ha.x, 1 => ha.y, _ => ha.z };
        let rb = proj_radius(axis, &axes_b, hb);
        let pen = ra + rb - dist;
        if pen <= 0.0 {
            return None;
        }
        if pen < min_pen {
            min_pen = pen;
            best_axis = if d.dot(axis) >= 0.0 { axis } else { -axis };
            best_is_face_a = true;
        }
    }
    for i in 0..3 {
        let axis = axes_b[i];
        let dist = fabsf(d.dot(axis));
        let ra = proj_radius(axis, &axes_a, ha);
        let rb = match i { 0 => hb.x, 1 => hb.y, _ => hb.z };
        let pen = ra + rb - dist;
        if pen <= 0.0 {
            return None;
        }
        if pen < min_pen * 0.98 {
            min_pen = pen;
            best_axis = if d.dot(axis) >= 0.0 { axis } else { -axis };
            best_is_face_a = false;
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let c = axes_a[i].cross(axes_b[j]);
            let len = c.length();
            if len < 1e-4 {
                continue;
            }
            let axis = c / len;
            let dist = fabsf(d.dot(axis));
            let ra = proj_radius(axis, &axes_a, ha);
            let rb = proj_radius(axis, &axes_b, hb);
            let pen = ra + rb - dist;
            if pen <= 0.0 {
                return None;
            }
            if pen < min_pen * 0.92 {
                min_pen = pen;
                best_axis = if d.dot(axis) >= 0.0 { axis } else { -axis };
                best_is_face_a = false;
            }
        }
    }

    // Contact point approximation: support vertex on incident box into reference face
    let pt = if best_is_face_a {
        let local_n = pb.inv_transform_dir(-best_axis);
        let sv = Vec3::new(
            if local_n.x >= 0.0 { hb.x } else { -hb.x },
            if local_n.y >= 0.0 { hb.y } else { -hb.y },
            if local_n.z >= 0.0 { hb.z } else { -hb.z },
        );
        pb.transform_point(sv) + best_axis * (0.5 * min_pen)
    } else {
        let local_n = pa.inv_transform_dir(best_axis);
        let sv = Vec3::new(
            if local_n.x >= 0.0 { ha.x } else { -ha.x },
            if local_n.y >= 0.0 { ha.y } else { -ha.y },
            if local_n.z >= 0.0 { ha.z } else { -ha.z },
        );
        pa.transform_point(sv) - best_axis * (0.5 * min_pen)
    };
    Some((best_axis, pt, min_pen))
}

pub fn intersect_body(b: &RigidBody, pose: &RigidPose, ro: Vec3, rd: Vec3) -> Option<(f32, Vec3)> {
    let ro_l = pose.inv_transform_point(ro);
    let rd_l = pose.inv_transform_dir(rd);
    let res = match b.shape {
        ShapeKind::Sphere { radius } => {
            let b_dot = ro_l.dot(rd_l);
            let c = ro_l.length_sq() - radius * radius;
            let disc = b_dot * b_dot - c;
            if disc < 0.0 {
                None
            } else {
                let sq = sqrtf(disc);
                let mut t = -b_dot - sq;
                if t <= 1e-4 {
                    t = -b_dot + sq;
                }
                if t > 1e-4 {
                    let hit = ro_l + rd_l * t;
                    Some((t, (hit / radius).normalize_or(Vec3::Y)))
                } else {
                    None
                }
            }
        }
        ShapeKind::Box { half_extents, .. } => {
            let inv_x = if fabsf(rd_l.x) > 1e-8 { 1.0 / rd_l.x } else { 1e8 };
            let inv_y = if fabsf(rd_l.y) > 1e-8 { 1.0 / rd_l.y } else { 1e8 };
            let inv_z = if fabsf(rd_l.z) > 1e-8 { 1.0 / rd_l.z } else { 1e8 };
            let tx0 = (-half_extents.x - ro_l.x) * inv_x;
            let tx1 = (half_extents.x - ro_l.x) * inv_x;
            let ty0 = (-half_extents.y - ro_l.y) * inv_y;
            let ty1 = (half_extents.y - ro_l.y) * inv_y;
            let tz0 = (-half_extents.z - ro_l.z) * inv_z;
            let tz1 = (half_extents.z - ro_l.z) * inv_z;

            let (tmin_x, tmax_x) = if tx0 < tx1 { (tx0, tx1) } else { (tx1, tx0) };
            let (tmin_y, tmax_y) = if ty0 < ty1 { (ty0, ty1) } else { (ty1, ty0) };
            let (tmin_z, tmax_z) = if tz0 < tz1 { (tz0, tz1) } else { (tz1, tz0) };

            let t_near = tmin_x.max(tmin_y).max(tmin_z);
            let t_far = tmax_x.min(tmax_y).min(tmax_z);
            if t_near > t_far || t_far <= 1e-4 {
                None
            } else {
                let t = if t_near > 1e-4 { t_near } else { t_far };
                let p = ro_l + rd_l * t;
                let dx = fabsf(fabsf(p.x) - half_extents.x);
                let dy = fabsf(fabsf(p.y) - half_extents.y);
                let dz = fabsf(fabsf(p.z) - half_extents.z);
                let nl = if dx <= dy && dx <= dz {
                    Vec3::new(if p.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0)
                } else if dy <= dz {
                    Vec3::new(0.0, if p.y >= 0.0 { 1.0 } else { -1.0 }, 0.0)
                } else {
                    Vec3::new(0.0, 0.0, if p.z >= 0.0 { 1.0 } else { -1.0 })
                };
                Some((t, nl))
            }
        }
        ShapeKind::Cylinder { radius, half_height } => {
            let a = rd_l.x * rd_l.x + rd_l.z * rd_l.z;
            let b_c = ro_l.x * rd_l.x + ro_l.z * rd_l.z;
            let c = ro_l.x * ro_l.x + ro_l.z * ro_l.z - radius * radius;
            let mut best_t = f32::MAX;
            let mut best_n = Vec3::Y;
            if a > 1e-8 {
                let disc = b_c * b_c - a * c;
                if disc >= 0.0 {
                    let sq = sqrtf(disc);
                    for &cand in &[(-b_c - sq) / a, (-b_c + sq) / a] {
                        if cand > 1e-4 && cand < best_t {
                            let y = ro_l.y + rd_l.y * cand;
                            if fabsf(y) <= half_height {
                                best_t = cand;
                                let hx = ro_l.x + rd_l.x * cand;
                                let hz = ro_l.z + rd_l.z * cand;
                                best_n = Vec3::new(hx, 0.0, hz).normalize_or(Vec3::X);
                            }
                        }
                    }
                }
            }
            if fabsf(rd_l.y) > 1e-6 {
                for &cap_y in &[-half_height, half_height] {
                    let tc = (cap_y - ro_l.y) / rd_l.y;
                    if tc > 1e-4 && tc < best_t {
                        let hx = ro_l.x + rd_l.x * tc;
                        let hz = ro_l.z + rd_l.z * tc;
                        if hx * hx + hz * hz <= radius * radius {
                            best_t = tc;
                            best_n = Vec3::new(0.0, if cap_y > 0.0 { 1.0 } else { -1.0 }, 0.0);
                        }
                    }
                }
            }
            if best_t < f32::MAX { Some((best_t, best_n)) } else { None }
        }
    };
    res.map(|(t, n_l)| (t, pose.transform_dir(n_l).normalize_or(Vec3::Y)))
}

fn invert_mat4(m: Mat4) -> Mat4 {
    let a = &m.cols;
    let mut inv = [0.0f32; 16];

    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];

    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];

    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];

    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if fabsf(det) < 1e-12 {
        return Mat4::IDENTITY;
    }
    let inv_det = 1.0 / det;
    let mut i = 0;
    while i < 16 {
        inv[i] *= inv_det;
        i += 1;
    }
    Mat4 { cols: inv }
}
