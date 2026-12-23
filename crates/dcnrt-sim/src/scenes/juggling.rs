//! Scene 1: Multi-Ball Juggling Rig (High-Velocity Kinematics, Curved Specular & Motion Blur).

use crate::kernel::{
    BodyRole, CameraState, LightState, MaterialSpec, RigidBody, ShapeKind, SimWorld,
    FLAG_CONDUCTOR, FLAG_SSS, FLAG_TRANSMISSIVE, PATTERN_CERAMIC_STRIPE, PATTERN_FLOOR_GRID,
    PATTERN_SOLID,
};
use dcnrt_math::{Quat, RigidPose, Vec3};
use libm::{cosf, sinf};

pub fn build_juggling_scene(seed: u64, ball_count: usize) -> SimWorld {
    let mut w = SimWorld::new(1, "juggling_rig_v2", seed, false);
    w.ev100 = 1.1;
    w.exposure_scale = libm::powf(2.0, -w.ev100);
    w.prev_exposure_scale = w.exposure_scale;
    w.ambient_rgb = Vec3::new(0.05, 0.055, 0.062);
    w.sky_intensity = 0.14;

    w.camera = CameraState::from_look_at(
        Vec3::new(0.0, 0.92, 1.85),
        Vec3::new(0.0, 0.62, 0.0),
        44.0,
        16.0 / 9.0,
        0.05,
        40.0,
        [0.0, 0.0],
    );
    w.prev_camera = w.camera.clone();

    // Stage Enclosure (Cluster 0: floor + cyclorama walls)
    let floor_mat = MaterialSpec {
        albedo_diff: Vec3::new(0.76, 0.75, 0.72),
        spec_f0: Vec3::splat(0.03),
        roughness: 0.72,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_FLOOR_GRID,
    };
    w.bodies.push(static_box(1, 0, Vec3::new(0.0, -0.10, 0.0), Vec3::new(4.5, 0.10, 4.5), Quat::IDENTITY, floor_mat));

    let wall_mat = MaterialSpec {
        albedo_diff: Vec3::new(0.62, 0.61, 0.59),
        spec_f0: Vec3::splat(0.025),
        roughness: 0.88,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_SOLID,
    };
    w.bodies.push(static_box(2, 0, Vec3::new(0.0, 2.2, -2.1), Vec3::new(4.5, 2.4, 0.10), Quat::IDENTITY, wall_mat));
    w.bodies.push(static_box(3, 0, Vec3::new(-3.2, 2.2, 0.0), Vec3::new(0.10, 2.4, 4.5), Quat::IDENTITY, wall_mat));
    w.bodies.push(static_box(4, 0, Vec3::new(3.2, 2.2, 0.0), Vec3::new(0.10, 2.4, 4.5), Quat::IDENTITY, wall_mat));

    // Pedestal base under juggling zone (Cluster 1)
    let ped_mat = MaterialSpec {
        albedo_diff: Vec3::new(0.16, 0.17, 0.19),
        spec_f0: Vec3::splat(0.045),
        roughness: 0.35,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_SOLID,
    };
    w.bodies.push(static_box(5, 1, Vec3::new(0.0, 0.04, 0.0), Vec3::new(0.85, 0.04, 0.42), Quat::IDENTITY, ped_mat));

    // 2 Articulated Emitter Paddles (Cluster 1)
    let paddle_mat = MaterialSpec {
        albedo_diff: Vec3::ZERO,
        spec_f0: Vec3::new(0.82, 0.84, 0.87),
        roughness: 0.22,
        ior: 1.5,
        flags: FLAG_CONDUCTOR,
        pattern_id: PATTERN_SOLID,
    };
    for (idx, side) in [-1.0f32, 1.0f32].iter().enumerate() {
        let bx = side * 0.42;
        let shape = ShapeKind::Cylinder { radius: 0.13, half_height: 0.022 };
        w.bodies.push(RigidBody {
            entity_id: 20 + idx as u32,
            cluster_hint: 1,
            shape,
            material: paddle_mat,
            inv_mass: 0.0,
            inv_inertia_local: Vec3::ZERO,
            restitution: 0.8,
            friction: 0.3,
            pose: RigidPose::new(Vec3::new(bx, 0.20, 0.0), Quat::IDENTITY),
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            hinge: None,
            role: BodyRole::JugglePaddle { base_x: bx, phase: idx as f32 * 3.14159 },
            spawn_age_frames: 10,
        });
    }

    // 3..7 Juggling Spheres (R = 0.06 m = 6 cm, mixed BRDFs, Cluster 2)
    let count = ball_count.clamp(3, 7);
    let mats = [
        // 0: Brushed anodized aluminum (curved conductor)
        MaterialSpec {
            albedo_diff: Vec3::ZERO,
            spec_f0: Vec3::new(0.91, 0.92, 0.94),
            roughness: 0.12,
            ior: 1.5,
            flags: FLAG_CONDUCTOR,
            pattern_id: PATTERN_SOLID,
        },
        // 1: Clear dielectric acrylic (n = 1.49 refractive caustic ball)
        MaterialSpec {
            albedo_diff: Vec3::ZERO,
            spec_f0: Vec3::new(0.04, 0.04, 0.04),
            roughness: 0.02,
            ior: 1.49,
            flags: FLAG_TRANSMISSIVE,
            pattern_id: PATTERN_SOLID,
        },
        // 2: Patterned ceramic decal (high-frequency texture test)
        MaterialSpec {
            albedo_diff: Vec3::new(0.92, 0.90, 0.84),
            spec_f0: Vec3::splat(0.045),
            roughness: 0.20,
            ior: 1.5,
            flags: 0,
            pattern_id: PATTERN_CERAMIC_STRIPE,
        },
        // 3: Matte crimson silicone with wrap-diffuse SSS
        MaterialSpec {
            albedo_diff: Vec3::new(0.84, 0.14, 0.12),
            spec_f0: Vec3::splat(0.035),
            roughness: 0.56,
            ior: 1.4,
            flags: FLAG_SSS,
            pattern_id: PATTERN_SOLID,
        },
        // 4: Brushed copper/gold aluminum
        MaterialSpec {
            albedo_diff: Vec3::ZERO,
            spec_f0: Vec3::new(0.95, 0.72, 0.40),
            roughness: 0.16,
            ior: 1.5,
            flags: FLAG_CONDUCTOR,
            pattern_id: PATTERN_SOLID,
        },
    ];

    let radius = 0.062;
    let shape = ShapeKind::Sphere { radius };
    let inv_mass = 1.0 / 0.25;
    let inv_i = shape.inv_inertia_local(inv_mass);

    for i in 0..count {
        let phase = (i as f32) / (count as f32);
        // Distribute along cascade parabola so frame 0 already looks dynamic
        let pair_side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let u = phase; // 0..1 through arc
        let start_x = pair_side * 0.42;
        let end_x = -pair_side * 0.42;
        let flight_t = 0.86;
        let t_arc = u * flight_t;
        let x = start_x + (end_x - start_x) * u;
        let vy0 = 0.5 * 9.81 * flight_t;
        let y = 0.29 + vy0 * t_arc - 0.5 * 9.81 * t_arc * t_arc;
        let z = 0.08 * sinf(phase * 6.28318);
        let vx = (end_x - start_x) / flight_t;
        let vy = vy0 - 9.81 * t_arc;

        w.bodies.push(RigidBody {
            entity_id: 100 + i as u32,
            cluster_hint: 2,
            shape,
            material: mats[i % mats.len()],
            inv_mass,
            inv_inertia_local: inv_i,
            restitution: 0.78,
            friction: 0.28,
            pose: RigidPose::new(Vec3::new(x, y, z), Quat::IDENTITY),
            lin_vel: Vec3::new(vx, vy, 0.0),
            ang_vel: Vec3::new(2.2 * pair_side, 3.0, -1.8 * pair_side),
            hinge: None,
            role: BodyRole::JuggleBall {
                phase: phase * 6.28318,
                pair_side: -pair_side,
                manual_perturbed: false,
            },
            spawn_age_frames: 10,
        });
    }

    // Two fixed area key lights + 1 orbiting rim spotlight
    w.lights.push(LightState {
        id: 10,
        light_type: 0,
        pos: Vec3::new(-1.3, 2.7, 1.4),
        dir: Vec3::new(0.4, -0.8, -0.4),
        color_rgb: Vec3::new(1.0, 0.94, 0.86),
        intensity: 44.0,
        size_or_cone: 0.45,
        enabled: true,
        shutter_open: 1.0,
        prev_effective_flux: 44.0,
        just_toggled: false,
    });
    w.lights.push(LightState {
        id: 11,
        light_type: 0,
        pos: Vec3::new(1.6, 2.5, 0.9),
        dir: Vec3::new(-0.5, -0.8, -0.3),
        color_rgb: Vec3::new(0.84, 0.92, 1.0),
        intensity: 28.0,
        size_or_cone: 0.55,
        enabled: true,
        shutter_open: 1.0,
        prev_effective_flux: 28.0,
        just_toggled: false,
    });
    w.lights.push(LightState {
        id: 12,
        light_type: 1,
        pos: Vec3::new(cosf(0.4) * 2.1, 1.85, sinf(0.4) * 2.1),
        dir: Vec3::new(-0.6, -0.5, -0.2),
        color_rgb: Vec3::new(1.0, 0.82, 0.58),
        intensity: 34.0,
        size_or_cone: 0.88, // cosine cutoff
        enabled: true,
        shutter_open: 1.0,
        prev_effective_flux: 34.0,
        just_toggled: false,
    });

    w.finalize_init();
    w
}

pub(crate) fn static_box(
    entity_id: u32,
    cluster_hint: u8,
    pos: Vec3,
    half_extents: Vec3,
    rot: Quat,
    material: MaterialSpec,
) -> RigidBody {
    RigidBody {
        entity_id,
        cluster_hint,
        shape: ShapeKind::Box { half_extents, chamfer: 0.002 },
        material,
        inv_mass: 0.0,
        inv_inertia_local: Vec3::ZERO,
        restitution: 0.45,
        friction: 0.55,
        pose: RigidPose::new(pos, rot),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: None,
        role: BodyRole::Normal,
        spawn_age_frames: 10,
    }
}
