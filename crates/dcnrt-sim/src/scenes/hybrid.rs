//! Scene 3: Hybrid Juggle-to-Rube Perturbation Arena (Multi-Mirror Reflections, Baffles & Zero-Shot Hold-Out).

use crate::kernel::{
    BodyRole, CameraState, HingeSpec, LightState, MaterialSpec, RigidBody, ShapeKind, SimWorld,
    FLAG_CONDUCTOR, FLAG_SSS, FLAG_TRANSMISSIVE, PATTERN_CERAMIC_STRIPE, PATTERN_DOMINO_PIP,
    PATTERN_FLOOR_GRID, PATTERN_HYBRID_DECK, PATTERN_SOLID,
};
use crate::scenes::juggling::static_box;
use dcnrt_math::{Quat, RigidPose, Vec3};
use libm::sinf;

pub fn build_hybrid_scene(seed: u64, variant_holdout: bool) -> SimWorld {
    let name = if variant_holdout { "hybrid_arena_holdout_v2" } else { "hybrid_arena_v2" };
    let mut w = SimWorld::new(3, name, seed, variant_holdout);
    w.ev100 = 1.05;
    w.exposure_scale = libm::powf(2.0, -w.ev100);
    w.prev_exposure_scale = w.exposure_scale;
    w.ambient_rgb = Vec3::new(0.04, 0.046, 0.055);
    w.sky_intensity = 0.12;

    w.camera = CameraState::from_look_at(
        Vec3::new(0.0, 1.42, 2.55),
        Vec3::new(0.0, 0.62, -0.05),
        45.0,
        16.0 / 9.0,
        0.05,
        40.0,
        [0.0, 0.0],
    );
    w.prev_camera = w.camera.clone();

    let floor_mat = MaterialSpec {
        albedo_diff: if variant_holdout { Vec3::new(0.65, 0.72, 0.70) } else { Vec3::new(0.75, 0.74, 0.71) },
        spec_f0: Vec3::splat(0.03),
        roughness: 0.70,
        ior: 1.5,
        flags: 0,
        pattern_id: if variant_holdout { PATTERN_HYBRID_DECK } else { PATTERN_FLOOR_GRID },
    };
    w.bodies.push(static_box(1, 0, Vec3::new(0.0, -0.10, 0.0), Vec3::new(4.5, 0.10, 4.5), Quat::IDENTITY, floor_mat));

    let wall_mat = MaterialSpec {
        albedo_diff: if variant_holdout { Vec3::new(0.24, 0.36, 0.38) } else { Vec3::new(0.58, 0.58, 0.56) },
        spec_f0: Vec3::splat(0.02),
        roughness: 0.85,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_SOLID,
    };
    w.bodies.push(static_box(2, 0, Vec3::new(0.0, 2.2, -2.0), Vec3::new(4.5, 2.4, 0.10), Quat::IDENTITY, wall_mat));

    // Tilted Mirror Walls (mirror-of-a-mirror reflections!) - Cluster 1
    let mirror_mat = MaterialSpec {
        albedo_diff: Vec3::ZERO,
        spec_f0: Vec3::new(0.95, 0.96, 0.96),
        roughness: 0.015,
        ior: 1.5,
        flags: FLAG_CONDUCTOR,
        pattern_id: PATTERN_SOLID,
    };
    let ang_l = if variant_holdout { 0.52 } else { 0.36 };
    let ang_r = if variant_holdout { -0.52 } else { -0.36 };
    w.bodies.push(static_box(
        10, 1,
        Vec3::new(-1.02, 0.72, -0.78),
        Vec3::new(0.62, 0.72, 0.025),
        Quat::from_axis_angle(Vec3::Y, ang_l),
        mirror_mat,
    ));
    w.bodies.push(static_box(
        11, 1,
        Vec3::new(1.02, 0.72, -0.78),
        Vec3::new(0.62, 0.72, 0.025),
        Quat::from_axis_angle(Vec3::Y, ang_r),
        mirror_mat,
    ));

    // Translucent Polycarbonate Baffles (n = 1.58) - Cluster 2
    let poly_mat = MaterialSpec {
        albedo_diff: Vec3::ZERO,
        spec_f0: Vec3::splat(0.05),
        roughness: 0.07,
        ior: 1.58,
        flags: FLAG_TRANSMISSIVE,
        pattern_id: PATTERN_SOLID,
    };
    w.bodies.push(static_box(
        20, 2,
        Vec3::new(-0.44, 0.32, 0.44),
        Vec3::new(0.32, 0.32, 0.018),
        Quat::from_axis_angle(Vec3::Y, if variant_holdout { -0.35 } else { 0.25 }),
        poly_mat,
    ));
    w.bodies.push(static_box(
        21, 2,
        Vec3::new(0.44, 0.32, 0.44),
        Vec3::new(0.32, 0.32, 0.018),
        Quat::from_axis_angle(Vec3::Y, if variant_holdout { 0.35 } else { -0.25 }),
        poly_mat,
    ));

    // Elevated Juggling Deck & 4 Perturbable Juggling Balls - Cluster 3
    let deck_mat = MaterialSpec {
        albedo_diff: if variant_holdout { Vec3::new(0.66, 0.34, 0.24) } else { Vec3::new(0.22, 0.24, 0.27) },
        spec_f0: Vec3::splat(0.045),
        roughness: 0.36,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_SOLID,
    };
    w.bodies.push(static_box(30, 3, Vec3::new(0.0, 0.72, -0.15), Vec3::new(0.55, 0.025, 0.28), Quat::IDENTITY, deck_mat));

    let paddle_mat = MaterialSpec {
        albedo_diff: Vec3::ZERO,
        spec_f0: Vec3::new(0.86, 0.87, 0.90),
        roughness: 0.20,
        ior: 1.5,
        flags: FLAG_CONDUCTOR,
        pattern_id: PATTERN_SOLID,
    };
    for (idx, side) in [-1.0f32, 1.0f32].iter().enumerate() {
        w.bodies.push(RigidBody {
            entity_id: 35 + idx as u32,
            cluster_hint: 3,
            shape: ShapeKind::Cylinder { radius: 0.11, half_height: 0.02 },
            material: paddle_mat,
            inv_mass: 0.0,
            inv_inertia_local: Vec3::ZERO,
            restitution: 0.8,
            friction: 0.3,
            pose: RigidPose::new(Vec3::new(side * 0.40, 0.82, -0.15), Quat::IDENTITY),
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            hinge: None,
            role: BodyRole::JugglePaddle { base_x: side * 0.40, phase: idx as f32 * 3.14159 },
            spawn_age_frames: 10,
        });
    }

    let ball_mats = [
        MaterialSpec { albedo_diff: Vec3::ZERO, spec_f0: Vec3::new(0.92, 0.93, 0.94), roughness: 0.10, ior: 1.5, flags: FLAG_CONDUCTOR, pattern_id: PATTERN_SOLID },
        MaterialSpec { albedo_diff: Vec3::ZERO, spec_f0: Vec3::splat(0.04), roughness: 0.02, ior: 1.49, flags: FLAG_TRANSMISSIVE, pattern_id: PATTERN_SOLID },
        MaterialSpec { albedo_diff: Vec3::new(0.92, 0.89, 0.83), spec_f0: Vec3::splat(0.045), roughness: 0.22, ior: 1.5, flags: 0, pattern_id: PATTERN_CERAMIC_STRIPE },
        MaterialSpec { albedo_diff: Vec3::new(0.18, 0.62, 0.56), spec_f0: Vec3::splat(0.035), roughness: 0.54, ior: 1.4, flags: FLAG_SSS, pattern_id: PATTERN_SOLID },
    ];
    let ball_shape = ShapeKind::Sphere { radius: 0.055 };
    let ball_im = 1.0 / 0.24;
    let ball_ii = ball_shape.inv_inertia_local(ball_im);
    for i in 0..4usize {
        let phase = (i as f32) / 4.0;
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let t_arc = phase * 0.78;
        let x = side * 0.40 * (1.0 - 2.0 * phase);
        let vy0 = 0.5 * 9.81 * 0.78;
        let y = 0.88 + vy0 * t_arc - 0.5 * 9.81 * t_arc * t_arc;
        w.bodies.push(RigidBody {
            entity_id: 100 + i as u32,
            cluster_hint: 3,
            shape: ball_shape,
            material: ball_mats[i],
            inv_mass: ball_im,
            inv_inertia_local: ball_ii,
            restitution: 0.76,
            friction: 0.25,
            pose: RigidPose::new(Vec3::new(x, y, -0.15 + 0.06 * sinf(phase * 6.28)), Quat::IDENTITY),
            lin_vel: Vec3::new(-side * 0.80 / 0.78, vy0 - 9.81 * t_arc, 0.0),
            ang_vel: Vec3::new(2.0, 2.5, -2.0),
            hinge: None,
            role: BodyRole::JuggleBall { phase: phase * 6.28, pair_side: -side, manual_perturbed: false },
            spawn_age_frames: 10,
        });
    }

    // Lower Deck Branching Dominoes & Hinged Flipper Paddles - Cluster 4 & 5
    let dom_mat = MaterialSpec {
        albedo_diff: if variant_holdout { Vec3::new(0.84, 0.74, 0.62) } else { Vec3::new(0.90, 0.85, 0.74) },
        spec_f0: Vec3::splat(0.045),
        roughness: 0.28,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_DOMINO_PIP,
    };
    let dom_shape = ShapeKind::Box { half_extents: Vec3::new(0.012, 0.062, 0.030), chamfer: 0.002 };
    let dom_im = 1.0 / 0.14;
    let dom_ii = dom_shape.inv_inertia_local(dom_im);

    for branch in 0..2usize {
        let sign = if branch == 0 { -1.0 } else { 1.0 };
        for k in 0..7usize {
            let x = sign * (0.20 + (k as f32) * 0.072);
            let z = 0.08 + sign * (k as f32) * 0.025;
            w.bodies.push(RigidBody {
                entity_id: 200 + (branch * 10 + k) as u32,
                cluster_hint: 4 + branch as u8,
                shape: dom_shape,
                material: dom_mat,
                inv_mass: dom_im,
                inv_inertia_local: dom_ii,
                restitution: 0.35,
                friction: 0.48,
                pose: RigidPose::new(Vec3::new(x, 0.062, z), Quat::from_axis_angle(Vec3::Y, -sign * 0.32)),
                lin_vel: Vec3::ZERO,
                ang_vel: Vec3::ZERO,
                hinge: None,
                role: BodyRole::Domino { index: (branch * 10 + k) as u32 },
                spawn_age_frames: 10,
            });
        }

        // Hinged flipper paddle near branch head
        let flip_hinge = HingeSpec {
            pivot_world: Vec3::new(sign * 0.12, 0.06, 0.12),
            axis_world: Vec3::Y,
            arm_local: Vec3::new(sign * 0.09, 0.0, 0.0),
            base_rot: Quat::IDENTITY,
            angle: 0.0,
            ang_vel: 0.0,
            min_angle: -0.9,
            max_angle: 0.9,
            stiffness: 6.0,
            damping: 0.3,
            rest_angle: 0.0,
            inertia: 0.02,
            released: true,
        };
        w.bodies.push(RigidBody {
            entity_id: 300 + branch as u32,
            cluster_hint: 4 + branch as u8,
            shape: ShapeKind::Box { half_extents: Vec3::new(0.09, 0.04, 0.015), chamfer: 0.002 },
            material: paddle_mat,
            inv_mass: 0.0,
            inv_inertia_local: Vec3::ZERO,
            restitution: 0.85,
            friction: 0.2,
            pose: flip_hinge.pose(),
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            hinge: Some(flip_hinge),
            role: BodyRole::Flipper,
            spawn_age_frames: 10,
        });
    }

    // Area key + Cursor-Tracking Narrow Spotlight
    w.lights.push(LightState {
        id: 30,
        light_type: 0,
        pos: Vec3::new(-1.1, 2.6, 1.3),
        dir: Vec3::new(0.3, -0.8, -0.4),
        color_rgb: Vec3::new(0.95, 0.95, 1.0),
        intensity: 34.0,
        size_or_cone: 0.55,
        enabled: true,
        shutter_open: 1.0,
        prev_effective_flux: 34.0,
        just_toggled: false,
    });
    w.lights.push(LightState {
        id: 31,
        light_type: 1, // cursor-tracking narrow spotlight
        pos: Vec3::new(0.4, 2.3, 1.2),
        dir: Vec3::new(-0.16, -0.90, -0.40),
        color_rgb: Vec3::new(1.0, 0.86, 0.62),
        intensity: 46.0,
        size_or_cone: 0.92,
        enabled: true,
        shutter_open: 1.0,
        prev_effective_flux: 46.0,
        just_toggled: false,
    });

    w.finalize_init();
    w
}
