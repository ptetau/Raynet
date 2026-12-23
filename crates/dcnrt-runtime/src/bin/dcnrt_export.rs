//! Offline coupled dataset exporter generating multi-frame .dcnrt shards across Scenes 1, 2, and 3.

use dcnrt_pack::{build_manifest_v02, write_shard_file, ShardClip, ShardFrame};
use dcnrt_ray::{render_offline_coupled, RenderConfig};
use dcnrt_runtime::{init_rayon_pool, ThreadMode};
use dcnrt_sim::kernel::CameraState;
use dcnrt_sim::{build_scene, InputEvent, SceneId, SubstepWindow, SUBSTEPS_PER_FRAME};
use dcnrt_math::Vec3;
use libm::{cosf, sinf};

fn main() {
    let topo = init_rayon_pool(ThreadMode::AllCores);
    println!("Topology: {}", topo.summary());
    let out_dir = std::path::Path::new("/home/antigravity/data/shards");
    std::fs::create_dir_all(out_dir).expect("create shard dir");

    let cfg_train = RenderConfig {
        width_t: 256,
        height_t: 144,
        scale: 2,
        low_spp: 2,
        high_spp: 64,
        shutter_ratio: 0.25,
        max_bounces: 8,
        blue_noise: std::env::var("DCNRT_BLUE_NOISE").ok().as_deref() == Some("1"),
    };

    let jobs: Vec<(&str, SceneId, u64, bool, usize, f32, bool)> = vec![
        ("scene1_juggling_a", SceneId::Juggling, 918273645, false, 16, 0.25, false),
        ("scene1_juggling_b", SceneId::Juggling, 112233445, false, 16, 0.50, true),
        ("scene2_rube_shutter", SceneId::RubeContraption, 556677889, false, 16, 0.0, false),
        ("scene2_rube_cascade", SceneId::RubeContraption, 778899001, false, 16, 0.15, false),
        ("scene3_hybrid_train", SceneId::HybridArena, 314159265, false, 16, 0.20, true),
        ("scene3_hybrid_holdout_val", SceneId::HybridArena, 271828182, true, 16, 0.0, true),
    ];

    for (name, scene_id, seed, holdout, n_frames, shutter_ratio, orbit_fast) in jobs {
        let t0 = std::time::Instant::now();
        let mut world = build_scene(scene_id, seed, holdout);
        let mut cfg = cfg_train;
        cfg.shutter_ratio = shutter_ratio;

        // Pre-advance Scene 2 slightly into active cascade so the 16-frame clip captures chute/domino/shutter flip!
        if matches!(scene_id, SceneId::RubeContraption) && name == "scene2_rube_shutter" {
            for f in 0..40 {
                let cam = world.camera.clone();
                world.step_frame(SUBSTEPS_PER_FRAME, cam, cfg.width_t as u32, cfg.height_t as u32, cfg.low_spp, cfg.shutter_ratio);
                if f == 20 {
                    world.apply_input(InputEvent::ToggleShutter);
                }
            }
        } else if matches!(scene_id, SceneId::RubeContraption) {
            for _ in 0..18 {
                let cam = world.camera.clone();
                world.step_frame(SUBSTEPS_PER_FRAME, cam, cfg.width_t as u32, cfg.height_t as u32, cfg.low_spp, cfg.shutter_ratio);
            }
        }

        let mut frames = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            if (name == "scene2_rube_shutter" && f == 8)
                || (name == "scene1_juggling_a" && f == 9)
                || (name == "scene2_rube_cascade" && (f == 5 || f == 11))
                || (name == "scene3_hybrid_train" && f == 10)
            {
                world.apply_input(InputEvent::ToggleShutter);
            }
            if matches!(scene_id, SceneId::HybridArena) && f == 6 {
                world.apply_input(InputEvent::PokeBody {
                    entity_id: 100,
                    impulse: Vec3::new(0.45, -0.35, 0.55),
                });
                world.apply_input(InputEvent::SetCursorWorld { x: 0.35, z: 0.15 });
            }

            let ang = if orbit_fast { (f as f32) * 0.08 } else { (f as f32) * 0.025 };
            let base_pos = match scene_id {
                SceneId::Juggling => Vec3::new(sinf(ang) * 1.85, 0.92 + 0.08 * cosf(ang), cosf(ang) * 1.85),
                SceneId::RubeContraption => Vec3::new(0.05 + sinf(ang) * 0.45, 1.38, 2.55),
                SceneId::HybridArena => if orbit_fast {
                    let sweep = sinf((f as f32) * 0.24) * 0.36;
                    Vec3::new(sinf(sweep) * 2.45, 1.38 + 0.04 * cosf((f as f32) * 0.30), cosf(sweep) * 2.45)
                } else {
                    Vec3::new(sinf(ang) * 0.75, 1.42, 2.45)
                },
            };
            let target = match scene_id {
                SceneId::Juggling => Vec3::new(0.0, 0.62, 0.0),
                SceneId::RubeContraption => Vec3::new(-0.05, 0.58, 0.05),
                SceneId::HybridArena => Vec3::new(0.0, 0.62, -0.05),
            };
            let jitter = [
                (((f * 7) % 11) as f32 / 11.0 - 0.5) * 0.8,
                (((f * 13) % 17) as f32 / 17.0 - 0.5) * 0.8,
            ];
            let cam = CameraState::from_look_at(
                base_pos,
                target,
                44.0,
                (cfg.width_t as f32) / (cfg.height_t as f32),
                0.05,
                40.0,
                jitter,
            );
            world.step_frame(SUBSTEPS_PER_FRAME, cam, cfg.width_t as u32, cfg.height_t as u32, cfg.low_spp, cfg.shutter_ratio);
            let win = SubstepWindow { snapshots: world.substep_ring.clone() };
            let buffers = render_offline_coupled(&world, &win, &cfg);
            let manifest = build_manifest_v02(
                &world,
                name,
                cfg.width_t as u32,
                cfg.height_t as u32,
                cfg.scale as u32,
                cfg.low_spp,
                cfg.high_spp,
                cfg.shutter_ratio,
            );
            frames.push(ShardFrame { manifest, buffers });
        }

        let clip = ShardClip {
            width_t: cfg.width_t as u32,
            height_t: cfg.height_t as u32,
            scale: cfg.scale as u32,
            low_spp: cfg.low_spp,
            high_spp: cfg.high_spp,
            frames,
        };
        let shard_path = out_dir.join(format!("{name}.dcnrt"));
        write_shard_file(&shard_path, &clip).expect("write shard");
        let bytes = std::fs::metadata(&shard_path).unwrap().len();
        println!(
            "Exported {:25} ({} frames {}x{}, {:.2} KB) in {:.2}s",
            name,
            n_frames,
            cfg.width_t,
            cfg.height_t,
            bytes as f64 / 1024.0,
            t0.elapsed().as_secs_f64()
        );
    }
}
