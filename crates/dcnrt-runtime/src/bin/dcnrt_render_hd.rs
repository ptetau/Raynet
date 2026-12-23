//! High-Definition 1920x1080 showcase renderer & benchmark using trained PyTorch weights.

use dcnrt_math::Vec3;
use dcnrt_pack::{agx_tonemap_rgb, build_manifest_v02, save_hdr_png, save_srgb_png};
use dcnrt_ray::{render_online_low, RenderConfig};
use dcnrt_runtime::{init_rayon_pool, ReconstructorWeights, RuntimeHistory, RuntimeReconstructor, ThreadMode};
use dcnrt_sim::kernel::CameraState;
use dcnrt_sim::{build_scene, InputEvent, SceneId, SubstepWindow, SUBSTEPS_PER_FRAME};
use std::path::Path;

fn main() {
    let topo = init_rayon_pool(ThreadMode::VCachePhysical);
    println!("Topology: {}", topo.summary());
    let weights_path = Path::new("/home/antigravity/models/reconstructor_v02.bin");
    let weights = if weights_path.exists() {
        ReconstructorWeights::load_bin(weights_path).expect("load trained weights")
    } else {
        eprintln!("Warning: trained weights missing, using identity initialization.");
        ReconstructorWeights::default_identity()
    };
    let recon = RuntimeReconstructor::new(weights);
    let out_dir = Path::new("/home/antigravity/outputs");
    std::fs::create_dir_all(out_dir).expect("create outputs dir");

    let cfg = RenderConfig {
        width_t: 1920,
        height_t: 1080,
        scale: 2,
        low_spp: 2,
        high_spp: 1024,
        shutter_ratio: 0.0,
        max_bounces: 8,
        blue_noise: std::env::var("DCNRT_BLUE_NOISE").ok().as_deref() == Some("1"),
    };

    let targets = [
        ("scene1_hd_1080p", SceneId::Juggling, 918273645u64, false, 12usize, false),
        ("scene2_shutter_hd_1080p", SceneId::RubeContraption, 556677889u64, false, 48usize, true),
        ("scene3_hybrid_hd_1080p", SceneId::HybridArena, 271828182u64, true, 14usize, false),
    ];

    for (name, scene_id, seed, holdout, warm_frames, trip_shutter) in targets {
        let mut world = build_scene(scene_id, seed, holdout);
        let mut hist = RuntimeHistory::new(cfg.width_t, cfg.height_t);
        let mut last_out = None;
        let mut last_exp = world.exposure_scale;
        let mut t_trace = 0.0f64;
        let mut t_infer = 0.0f64;

        for f in 0..warm_frames {
            if trip_shutter && f == warm_frames - 2 {
                world.apply_input(InputEvent::ToggleShutter);
            }
            if matches!(scene_id, SceneId::HybridArena) && f == 6 {
                world.apply_input(InputEvent::PokeBody {
                    entity_id: 100,
                    impulse: Vec3::new(0.45, -0.35, 0.55),
                });
            }
            let cam = world.camera.clone();
            let cam_upd = CameraState::from_look_at(
                cam.pos_world,
                cam.target_world,
                cam.vfov_deg,
                16.0 / 9.0,
                cam.near_z,
                cam.far_z,
                [(((f * 5) % 9) as f32 / 9.0 - 0.5) * 0.5, (((f * 7) % 11) as f32 / 11.0 - 0.5) * 0.5],
            );
            world.step_frame(SUBSTEPS_PER_FRAME, cam_upd, cfg.width_t as u32, cfg.height_t as u32, cfg.low_spp, cfg.shutter_ratio);
            if f + 4 >= warm_frames {
                let win = SubstepWindow { snapshots: world.substep_ring.clone() };
                let t0 = std::time::Instant::now();
                let buf = render_online_low(&world, &win, &cfg);
                t_trace = t0.elapsed().as_secs_f64() * 1000.0;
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
                let t1 = std::time::Instant::now();
                let out = recon.reconstruct_frame(&buf, &manifest, &mut hist);
                t_infer = t1.elapsed().as_secs_f64() * 1000.0;
                last_exp = manifest.exposure.exposure_scale;
                last_out = Some(out);
            }
        }

        if let Some(out) = last_out {
            let hd_path = out_dir.join(format!("{name}.png"));
            save_hdr_png(&hd_path, cfg.width_t, cfg.height_t, &out.hdr_composite, last_exp).expect("save hd png");

            // Side-by-side 1920x1080 split comparison (Left: Raw 540p 2-spp, Right: Neural 1080p Reconstructed)
            let mut split_rgb = vec![0u8; cfg.width_t * cfg.height_t * 3];
            for y in 0..cfg.height_t {
                for x in 0..cfg.width_t {
                    let idx = y * cfg.width_t + x;
                    let rgb = if x + 2 == cfg.width_t / 2 || x == cfg.width_t / 2 {
                        [240, 240, 245]
                    } else if x < cfg.width_t / 2 {
                        agx_tonemap_rgb(out.hdr_low_nearest[idx], last_exp)
                    } else {
                        agx_tonemap_rgb(out.hdr_composite[idx], last_exp)
                    };
                    split_rgb[idx * 3] = rgb[0];
                    split_rgb[idx * 3 + 1] = rgb[1];
                    split_rgb[idx * 3 + 2] = rgb[2];
                }
            }
            let split_path = out_dir.join(format!("{name}_split.png"));
            save_srgb_png(&split_path, cfg.width_t, cfg.height_t, &split_rgb).expect("save split png");
            let fb_count: usize = out.fallback_mask.iter().map(|&v| v as usize).sum();
            println!(
                "Rendered 1920x1080 {} | CPU Trace: {:.1} ms | CPU Infer: {:.1} ms | Fallback px: {}",
                hd_path.display(),
                t_trace,
                t_infer,
                fb_count
            );
        }
    }
}
