//! Scene 2: Interactive 7-Stage Rube Goldberg Contraption (Contact GI, Acrylic Caustics & Shutter Gate).

use crate::kernel::{
    BodyRole, CameraState, HingeSpec, LightState, MaterialSpec, RigidBody, ShapeKind, SimWorld,
    FLAG_CONDUCTOR, FLAG_TRANSMISSIVE, PATTERN_DOMINO_PIP, PATTERN_FLOOR_GRID, PATTERN_SOLID,
};
use crate::scenes::juggling::static_box;
use dcnrt_math::{Quat, RigidPose, Vec3};
use libm::{cosf, sinf};

pub fn build_rube_scene(seed: u64) -> SimWorld {
    let mut w = SimWorld::new(2, "rube_contraption_v2", seed, false);
    w.ev100 = 1.05;
    w.exposure_scale = libm::powf(2.0, -w.ev100);
    w.prev_exposure_scale = w.exposure_scale;
    w.ambient_rgb = Vec3::new(0.035, 0.038, 0.044);
    w.sky_intensity = 0.09;

    w.camera = CameraState::from_look_at(
        Vec3::new(0.05, 1.38, 2.55),
        Vec3::new(-0.05, 0.58, 0.05),
        43.0,
        16.0 / 9.0,
        0.05,
        40.0,
        [0.0, 0.0],
    );
    w.prev_camera = w.camera.clone();

    // Cluster 0: Stage Floor + Cyclorama Wall
    let floor_mat = MaterialSpec {
        albedo_diff: Vec3::new(0.74, 0.72, 0.68),
        spec_f0: Vec3::splat(0.03),
        roughness: 0.74,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_FLOOR_GRID,
    };
    w.bodies.push(static_box(1, 0, Vec3::new(0.0, -0.10, 0.0), Vec3::new(4.5, 0.10, 4.5), Quat::IDENTITY, floor_mat));
    let wall_mat = MaterialSpec {
        albedo_diff: Vec3::new(0.58, 0.57, 0.55),
        spec_f0: Vec3::splat(0.02),
        roughness: 0.88,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_SOLID,
    };
    w.bodies.push(static_box(2, 0, Vec3::new(0.0, 2.2, -2.0), Vec3::new(4.5, 2.4, 0.10), Quat::IDENTITY, wall_mat));

    let wood_shelf = MaterialSpec {
        albedo_diff: Vec3::new(0.52, 0.36, 0.22),
        spec_f0: Vec3::splat(0.04),
        roughness: 0.45,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_SOLID,
    };
    let acrylic = MaterialSpec {
        albedo_diff: Vec3::ZERO,
        spec_f0: Vec3::splat(0.04),
        roughness: 0.03,
        ior: 1.49,
        flags: FLAG_TRANSMISSIVE,
        pattern_id: PATTERN_SOLID,
    };
    let steel = MaterialSpec {
        albedo_diff: Vec3::ZERO,
        spec_f0: Vec3::new(0.88, 0.90, 0.92),
        roughness: 0.10,
        ior: 1.5,
        flags: FLAG_CONDUCTOR,
        pattern_id: PATTERN_SOLID,
    };
    let brass = MaterialSpec {
        albedo_diff: Vec3::ZERO,
        spec_f0: Vec3::new(0.95, 0.78, 0.38),
        roughness: 0.15,
        ior: 1.5,
        flags: FLAG_CONDUCTOR,
        pattern_id: PATTERN_SOLID,
    };
    let domino_mat = MaterialSpec {
        albedo_diff: Vec3::new(0.90, 0.84, 0.72),
        spec_f0: Vec3::splat(0.045),
        roughness: 0.28,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_DOMINO_PIP,
    };

    // STAGE 1 (Cluster 1): Launcher Shelf + Spring-Loaded Mallet + Steel Ball Bearing (all z = 0.06)
    w.bodies.push(static_box(10, 1, Vec3::new(-1.24, 1.05, 0.06), Vec3::new(0.22, 0.025, 0.12), Quat::IDENTITY, wood_shelf));
    let mallet_hinge = HingeSpec {
        pivot_world: Vec3::new(-1.40, 1.32, 0.06),
        axis_world: Vec3::Z,
        arm_local: Vec3::new(0.0, -0.195, 0.0),
        base_rot: Quat::IDENTITY,
        angle: -0.78,
        ang_vel: 0.0,
        min_angle: -1.0,
        max_angle: 0.65,
        stiffness: 28.0,
        damping: 0.45,
        rest_angle: 0.50,
        inertia: 0.032,
        released: false,
    };
    let mallet_shape = ShapeKind::Box { half_extents: Vec3::new(0.045, 0.050, 0.040), chamfer: 0.004 };
    w.bodies.push(RigidBody {
        entity_id: 11,
        cluster_hint: 1,
        shape: mallet_shape,
        material: brass,
        inv_mass: 0.0,
        inv_inertia_local: Vec3::ZERO,
        restitution: 0.94,
        friction: 0.12,
        pose: mallet_hinge.pose(),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: Some(mallet_hinge),
        role: BodyRole::MalletArm,
        spawn_age_frames: 10,
    });

    let ball_r = 0.045;
    let ball_shape = ShapeKind::Sphere { radius: ball_r };
    let ball_im = 1.0 / 0.35;
    w.bodies.push(RigidBody {
        entity_id: 12,
        cluster_hint: 1,
        shape: ball_shape,
        material: steel,
        inv_mass: ball_im,
        inv_inertia_local: ball_shape.inv_inertia_local(ball_im),
        restitution: 0.72,
        friction: 0.10,
        pose: RigidPose::new(Vec3::new(-1.14, 1.120, 0.06), Quat::IDENTITY),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: None,
        role: BodyRole::Normal,
        spawn_age_frames: 10,
    });

    // STAGE 2 (Cluster 2): Tilted Acrylic Chute + Clear Acrylic Marble (centered z = 0.06)
    let tilt1 = Quat::from_axis_angle(Vec3::Z, -0.44);
    w.bodies.push(static_box(20, 2, Vec3::new(-0.64, 0.83, 0.06), Vec3::new(0.45, 0.018, 0.075), tilt1, acrylic));
    w.bodies.push(static_box(21, 2, Vec3::new(-0.64, 0.88, -0.012), Vec3::new(0.45, 0.042, 0.012), tilt1, acrylic));
    w.bodies.push(static_box(22, 2, Vec3::new(-0.64, 0.88, 0.132), Vec3::new(0.45, 0.042, 0.012), tilt1, acrylic));

    let marble_im = 1.0 / 0.22;
    w.bodies.push(RigidBody {
        entity_id: 23,
        cluster_hint: 2,
        shape: ball_shape,
        material: acrylic,
        inv_mass: marble_im,
        inv_inertia_local: ball_shape.inv_inertia_local(marble_im),
        restitution: 0.80,
        friction: 0.08,
        pose: RigidPose::new(Vec3::new(-0.46, 0.785, 0.06), Quat::IDENTITY),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: None,
        role: BodyRole::Normal,
        spawn_age_frames: 10,
    });

    // Ramp 2 bridges cleanly onto oak plinth (top y = 0.485) exiting at x = +0.04, z = 0.06
    let tilt2 = Quat::from_axis_angle(Vec3::Z, -0.25);
    w.bodies.push(static_box(24, 2, Vec3::new(-0.14, 0.56, 0.06), Vec3::new(0.20, 0.016, 0.075), tilt2, acrylic));
    w.bodies.push(static_box(25, 2, Vec3::new(-0.14, 0.60, -0.012), Vec3::new(0.20, 0.038, 0.012), tilt2, acrylic));
    w.bodies.push(static_box(26, 2, Vec3::new(-0.14, 0.60, 0.132), Vec3::new(0.20, 0.038, 0.012), tilt2, acrylic));

    // STAGE 3 (Cluster 3): Oak Plinth + 15 Chamfered Wooden Dominoes curving from (0.10, 0.06) to (0.37, 0.0)
    w.bodies.push(static_box(30, 3, Vec3::new(0.16, 0.460, 0.02), Vec3::new(0.32, 0.025, 0.34), Quat::IDENTITY, wood_shelf));
    w.bodies.push(static_box(31, 3, Vec3::new(-0.10, 0.22, -0.24), Vec3::new(0.04, 0.22, 0.04), Quat::IDENTITY, wood_shelf));
    w.bodies.push(static_box(32, 3, Vec3::new(0.42, 0.22, 0.28), Vec3::new(0.04, 0.22, 0.04), Quat::IDENTITY, wood_shelf));

    // Smooth curved spiral centered at (0.20, -0.22), R = 0.285:
    // theta = 1.90 -> pos = (0.108, 0.050), tangent (+0.95, +0.32)
    // theta = 0.85 -> pos = (0.388, -0.006), tangent (+0.75, -0.66) aiming right onto seesaw left arm!
    let dom_shape = ShapeKind::Box { half_extents: Vec3::new(0.011, 0.065, 0.030), chamfer: 0.002 };
    let dom_im = 1.0 / 0.14;
    let dom_inv_i = dom_shape.inv_inertia_local(dom_im);
    let n_dom = 15usize;
    let r_arc = 0.285f32;
    let center_x = 0.20f32;
    let center_z = -0.22f32;

    for k in 0..n_dom {
        let u = (k as f32) / ((n_dom - 1) as f32);
        let theta = 1.90 - u * 1.15;
        let x = center_x + r_arc * cosf(theta);
        let z = center_z + r_arc * sinf(theta);
        let tx = sinf(theta);
        let tz = -cosf(theta);
        let yaw = libm::atan2f(-tz, tx);
        let rot = Quat::from_axis_angle(Vec3::Y, yaw);
        w.bodies.push(RigidBody {
            entity_id: 100 + k as u32,
            cluster_hint: 3,
            shape: dom_shape,
            material: domino_mat,
            inv_mass: dom_im,
            inv_inertia_local: dom_inv_i,
            restitution: 0.30,
            friction: 0.55,
            pose: RigidPose::new(Vec3::new(x, 0.485 + 0.065, z), rot),
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            hinge: None,
            role: BodyRole::Domino { index: k as u32 },
            spawn_age_frames: 10,
        });
    }

    // STAGE 4 (Cluster 4): Counterweight Seesaw + Trigger Ball (centered at z = -0.02)
    let seesaw_hinge = HingeSpec {
        pivot_world: Vec3::new(0.56, 0.495, -0.02),
        axis_world: Vec3::Z,
        arm_local: Vec3::ZERO,
        base_rot: Quat::IDENTITY,
        angle: -0.04,
        ang_vel: 0.0,
        min_angle: -0.48,
        max_angle: 0.48,
        stiffness: 0.35,
        damping: 0.18,
        rest_angle: 0.0,
        inertia: 0.018,
        released: true,
    };
    let seesaw_shape = ShapeKind::Box { half_extents: Vec3::new(0.15, 0.012, 0.065), chamfer: 0.002 };
    w.bodies.push(RigidBody {
        entity_id: 40,
        cluster_hint: 4,
        shape: seesaw_shape,
        material: brass,
        inv_mass: 0.0,
        inv_inertia_local: Vec3::ZERO,
        restitution: 0.45,
        friction: 0.25,
        pose: seesaw_hinge.pose(),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: Some(seesaw_hinge),
        role: BodyRole::Seesaw,
        spawn_age_frames: 10,
    });

    // Steel ball perched on right arm of seesaw: rolls off into dice collector bin below when seesaw tips!
    w.bodies.push(RigidBody {
        entity_id: 41,
        cluster_hint: 4,
        shape: ball_shape,
        material: steel,
        inv_mass: ball_im,
        inv_inertia_local: ball_shape.inv_inertia_local(ball_im),
        restitution: 0.68,
        friction: 0.12,
        pose: RigidPose::new(Vec3::new(0.64, 0.555, -0.02), Quat::IDENTITY),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: None,
        role: BodyRole::Normal,
        spawn_age_frames: 10,
    });

    // STAGE 5 (Cluster 5): Brass Pendulum & Metallic Gong
    let pend_hinge = HingeSpec {
        pivot_world: Vec3::new(0.86, 1.06, -0.02),
        axis_world: Vec3::Z,
        arm_local: Vec3::new(0.0, -0.50, 0.0),
        base_rot: Quat::IDENTITY,
        angle: -0.68,
        ang_vel: 0.0,
        min_angle: -1.1,
        max_angle: 0.85,
        stiffness: 0.0,
        damping: 0.02,
        rest_angle: 0.0,
        inertia: 0.10,
        released: false,
    };
    w.bodies.push(RigidBody {
        entity_id: 50,
        cluster_hint: 5,
        shape: ShapeKind::Sphere { radius: 0.055 },
        material: brass,
        inv_mass: 0.0,
        inv_inertia_local: Vec3::ZERO,
        restitution: 0.90,
        friction: 0.12,
        pose: pend_hinge.pose(),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: Some(pend_hinge),
        role: BodyRole::Pendulum,
        spawn_age_frames: 10,
    });

    let gong_hinge = HingeSpec {
        pivot_world: Vec3::new(0.96, 0.78, -0.02),
        axis_world: Vec3::Z,
        arm_local: Vec3::new(0.0, -0.22, 0.0),
        base_rot: Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2),
        angle: 0.0,
        ang_vel: 0.0,
        min_angle: -0.6,
        max_angle: 0.6,
        stiffness: 14.0,
        damping: 0.45,
        rest_angle: 0.0,
        inertia: 0.06,
        released: true,
    };
    w.bodies.push(RigidBody {
        entity_id: 51,
        cluster_hint: 5,
        shape: ShapeKind::Cylinder { radius: 0.135, half_height: 0.016 },
        material: brass,
        inv_mass: 0.0,
        inv_inertia_local: Vec3::ZERO,
        restitution: 0.85,
        friction: 0.15,
        pose: gong_hinge.pose(),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: Some(gong_hinge),
        role: BodyRole::Gong,
        spawn_age_frames: 10,
    });

    // STAGE 6 (Cluster 6): Optical Shutter Gate Baffle
    let baffle_mat = MaterialSpec {
        albedo_diff: Vec3::new(0.06, 0.06, 0.07),
        spec_f0: Vec3::splat(0.03),
        roughness: 0.78,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_SOLID,
    };
    let baffle_hinge = HingeSpec {
        pivot_world: Vec3::new(-0.35, 1.85, -0.45),
        axis_world: Vec3::X,
        arm_local: Vec3::new(0.0, 0.0, 0.18),
        base_rot: Quat::IDENTITY,
        angle: -1.1,
        ang_vel: 0.0,
        min_angle: -1.1,
        max_angle: 0.05,
        stiffness: 35.0,
        damping: 2.2,
        rest_angle: -1.1,
        inertia: 0.04,
        released: true,
    };
    w.bodies.push(RigidBody {
        entity_id: 60,
        cluster_hint: 6,
        shape: ShapeKind::Box { half_extents: Vec3::new(0.45, 0.016, 0.18), chamfer: 0.002 },
        material: baffle_mat,
        inv_mass: 0.0,
        inv_inertia_local: Vec3::ZERO,
        restitution: 0.2,
        friction: 0.5,
        pose: baffle_hinge.pose(),
        lin_vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        hinge: Some(baffle_hinge),
        role: BodyRole::ShutterBaffle,
        spawn_age_frames: 10,
    });

    // STAGE 7 (Cluster 7): Recessed Target Collector Bin & 6 Painted Dice right beneath right seesaw lip!
    let bin_mat = MaterialSpec {
        albedo_diff: Vec3::new(0.72, 0.26, 0.20),
        spec_f0: Vec3::splat(0.04),
        roughness: 0.65,
        ior: 1.5,
        flags: 0,
        pattern_id: PATTERN_SOLID,
    };
    let bx = 0.72f32;
    let bz = -0.02f32;
    w.bodies.push(static_box(70, 7, Vec3::new(bx, 0.015, bz), Vec3::new(0.24, 0.015, 0.24), Quat::IDENTITY, bin_mat));
    w.bodies.push(static_box(71, 7, Vec3::new(bx - 0.23, 0.09, bz), Vec3::new(0.015, 0.09, 0.24), Quat::IDENTITY, bin_mat));
    w.bodies.push(static_box(72, 7, Vec3::new(bx + 0.23, 0.09, bz), Vec3::new(0.015, 0.09, 0.24), Quat::IDENTITY, bin_mat));
    w.bodies.push(static_box(73, 7, Vec3::new(bx, 0.09, bz - 0.23), Vec3::new(0.24, 0.09, 0.015), Quat::IDENTITY, bin_mat));
    w.bodies.push(static_box(74, 7, Vec3::new(bx, 0.09, bz + 0.23), Vec3::new(0.24, 0.09, 0.015), Quat::IDENTITY, bin_mat));

    let dice_shape = ShapeKind::Box { half_extents: Vec3::splat(0.028), chamfer: 0.004 };
    let dice_im = 1.0 / 0.08;
    let dice_ii = dice_shape.inv_inertia_local(dice_im);
    for d in 0..6usize {
        let row = d / 3;
        let col = d % 3;
        let dx = bx - 0.08 + (col as f32) * 0.065;
        let dz = bz - 0.04 + (row as f32) * 0.075;
        w.bodies.push(RigidBody {
            entity_id: 200 + d as u32,
            cluster_hint: 7,
            shape: dice_shape,
            material: domino_mat,
            inv_mass: dice_im,
            inv_inertia_local: dice_ii,
            restitution: 0.45,
            friction: 0.38,
            pose: RigidPose::new(Vec3::new(dx, 0.062, dz), Quat::from_axis_angle(Vec3::Y, (d as f32) * 0.4)),
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            hinge: None,
            role: BodyRole::Dice,
            spawn_age_frames: 10,
        });
    }

    // Lighting: Warm Slit Light (ID 20, initially ON) + Cool Overhead Fill (ID 21, initially OFF) + Subtle Accent Fill (ID 22)
    w.lights.push(LightState {
        id: 20,
        light_type: 2,
        pos: Vec3::new(-0.35, 2.35, -0.45),
        dir: Vec3::new(0.2, -0.95, 0.2),
        color_rgb: Vec3::new(1.0, 0.78, 0.46),
        intensity: 62.0,
        size_or_cone: 0.30,
        enabled: true,
        shutter_open: 1.0,
        prev_effective_flux: 62.0,
        just_toggled: false,
    });
    w.lights.push(LightState {
        id: 21,
        light_type: 0,
        pos: Vec3::new(0.45, 2.65, 1.15),
        dir: Vec3::new(-0.2, -0.9, -0.35),
        color_rgb: Vec3::new(0.68, 0.88, 1.0),
        intensity: 58.0,
        size_or_cone: 0.58,
        enabled: false,
        shutter_open: 0.0,
        prev_effective_flux: 0.0,
        just_toggled: false,
    });
    w.lights.push(LightState {
        id: 22,
        light_type: 0,
        pos: Vec3::new(1.5, 2.0, 1.8),
        dir: Vec3::new(-0.5, -0.6, -0.6),
        color_rgb: Vec3::new(0.95, 0.96, 1.0),
        intensity: 14.0,
        size_or_cone: 0.70,
        enabled: true,
        shutter_open: 1.0,
        prev_effective_flux: 14.0,
        just_toggled: false,
    });

    w.finalize_init();
    w
}
