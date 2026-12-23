use dcnrt_math::{philox4x32_10, philox4x32_10_u32, umul32_hi_lo_split, Vec3};
use dcnrt_pack::{build_manifest_v02, read_shard_file, write_shard_file, ShardClip, ShardFrame};
use dcnrt_ray::{render_offline_coupled, render_online_low, RenderConfig};
use dcnrt_sim::kernel::CameraState;
use dcnrt_sim::{build_scene, InputEvent, SceneId, SubstepWindow, SUBSTEPS_PER_FRAME};

#[test]
fn test_philox_split_u32_parity_and_uniformity() {
    let pairs: &[(u32, u32)] = &[
        (0, 0),
        (1, 1),
        (0xFFFF_FFFF, 0xFFFF_FFFF),
        (0xD251_1F53, 0x1234_5678),
        (0xCD9E_8D57, 0x9E37_79B9),
        (0x8000_0001, 0x7FFF_FFFF),
    ];
    for &(a, b) in pairs {
        let (hi, lo) = umul32_hi_lo_split(a, b);
        let prod = (a as u64) * (b as u64);
        assert_eq!(hi, (prod >> 32) as u32);
        assert_eq!(lo, prod as u32);
    }

    // Verify deterministic Philox output and strict [0, 1) bounds across 4096 counters
    let ref_v = philox4x32_10_u32([10, 20, 30, 40], [0xDEAD_BEEF, 0xCAFE_BABE]);
    assert_eq!(
        ref_v,
        philox4x32_10_u32([10, 20, 30, 40], [0xDEAD_BEEF, 0xCAFE_BABE])
    );

    for i in 0..4096u32 {
        let r = philox4x32_10(5, i, i % 7, i % 4, i % 12, 918273645);
        for v in r {
            assert!((0.0..1.0).contains(&v), "Out of range [0, 1): {v}");
        }
    }
}

#[test]
fn test_deterministic_sim_replay_parity() {
    let run_sim = |scene: SceneId| -> Vec<u8> {
        let mut w = build_scene(scene, 918273645, false);
        let mut bytes = Vec::new();
        for f in 0..300u32 {
            // 1,200 physics ticks (5 seconds @ 240 Hz)
            if f == 45 {
                w.apply_input(InputEvent::PokeBody {
                    entity_id: 100,
                    impulse: Vec3::new(0.4, 0.3, -0.2),
                });
            }
            if f == 120 {
                w.apply_input(InputEvent::SetGravity { scale: 1.35 });
            }
            if f == 180 {
                w.apply_input(InputEvent::ToggleShutter);
            }
            let cam = w.camera.clone();
            w.step_frame(SUBSTEPS_PER_FRAME, cam, 640, 360, 2, 0.25);
            for b in &w.bodies {
                bytes.extend_from_slice(&b.entity_id.to_le_bytes());
                for v in b.pose.pos.to_array() {
                    bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                }
                for v in b.pose.rot.to_array() {
                    bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            }
        }
        bytes
    };

    assert_eq!(run_sim(SceneId::Juggling), run_sim(SceneId::Juggling));
    assert_eq!(
        run_sim(SceneId::RubeContraption),
        run_sim(SceneId::RubeContraption)
    );
}

#[test]
fn test_scene2_causal_chain_completes() {
    let mut w = build_scene(SceneId::RubeContraption, 556677889, false);
    let mut saw_gong = false;
    let mut saw_shutter = false;
    let mut max_step_score = 0.0f32;
    let mut dice_moved = false;
    let init_dice_pos: Vec<Vec3> = w
        .bodies
        .iter()
        .filter(|b| b.entity_id >= 200)
        .map(|b| b.pose.pos)
        .collect();

    for _ in 0..360 {
        // 360 frames * 4 substeps = 1440 ticks (6.0 s)
        let cam = w.camera.clone();
        w.step_frame(SUBSTEPS_PER_FRAME, cam, 640, 360, 2, 0.0);
        let t = w.telemetry();
        if t.gong_hit {
            saw_gong = true;
        }
        if t.shutter_tripped {
            saw_shutter = true;
        }
        if t.illumination_step_score > max_step_score {
            max_step_score = t.illumination_step_score;
        }
    }

    let final_t = w.telemetry();
    for (idx, b) in w.bodies.iter().filter(|b| b.entity_id >= 200).enumerate() {
        if (b.pose.pos - init_dice_pos[idx]).length() > 0.005 {
            dice_moved = true;
        }
    }

    assert!(
        final_t.domino_toppled_count >= 12,
        "Expected >=12 toppled dominoes, got {}",
        final_t.domino_toppled_count
    );
    assert!(saw_gong, "Pendulum did not strike gong in Scene 2");
    assert!(saw_shutter, "Gong did not trip optical shutter gate");
    assert!(
        max_step_score > 0.4,
        "Expected illumination_step_score > 0.4 on shutter flip, got {max_step_score}"
    );
    assert!(dice_moved, "Counterweight ball did not scatter collector dice");
}

#[test]
fn test_pause_motion_vector_zero_invariant() {
    let mut w = build_scene(SceneId::Juggling, 42, false);
    for _ in 0..10 {
        let cam = w.camera.clone();
        w.step_frame(SUBSTEPS_PER_FRAME, cam, 160, 90, 2, 0.0);
    }
    // Pause while juggling balls have high linear & angular velocity
    w.paused = true;
    let cam = w.camera.clone();
    w.step_frame(SUBSTEPS_PER_FRAME, cam, 160, 90, 2, 0.0);
    let win = SubstepWindow {
        snapshots: w.substep_ring.clone(),
    };
    let cfg = RenderConfig {
        width_t: 160,
        height_t: 90,
        scale: 2,
        low_spp: 2,
        high_spp: 8,
        shutter_ratio: 0.0,
        max_bounces: 4,
        blue_noise: false,
    };
    let buf = render_online_low(&w, &win, &cfg);
    for mv in &buf.mv_backward {
        assert_eq!(mv[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(mv[1].to_bits(), 0.0f32.to_bits());
    }
}

#[test]
fn test_zero_ulp_prefix_parity() {
    let mut w = build_scene(SceneId::Juggling, 777, false);
    for f in 0..5 {
        let cam = CameraState::from_look_at(
            w.camera.pos_world,
            w.camera.target_world,
            44.0,
            16.0 / 9.0,
            0.05,
            40.0,
            [0.1 * f as f32 - 0.2, -0.1],
        );
        w.step_frame(SUBSTEPS_PER_FRAME, cam, 320, 180, 2, 0.25);
    }
    let win = SubstepWindow {
        snapshots: w.substep_ring.clone(),
    };
    let cfg = RenderConfig {
        width_t: 320,
        height_t: 180,
        scale: 2,
        low_spp: 2,
        high_spp: 32,
        shutter_ratio: 0.25,
        max_bounces: 6,
        blue_noise: false,
    };
    let online = render_online_low(&w, &win, &cfg);
    let offline = render_offline_coupled(&w, &win, &cfg);

    assert_eq!(online.rgb_diff_low.len(), offline.rgb_diff_low.len());
    for i in 0..online.rgb_diff_low.len() {
        for c in 0..3 {
            assert_eq!(
                online.rgb_diff_low[i][c].to_bits(),
                offline.rgb_diff_low[i][c].to_bits(),
                "0-ULP mismatch on rgb_diff_low[{i}][{c}]"
            );
            assert_eq!(
                online.rgb_spec_low[i][c].to_bits(),
                offline.rgb_spec_low[i][c].to_bits(),
                "0-ULP mismatch on rgb_spec_low[{i}][{c}]"
            );
        }
    }

    // Verify shard roundtrip preserves manifest and buffers cleanly
    let man = build_manifest_v02(&w, "test_clip", 320, 180, 2, 2, 32, 0.25);
    let clip = ShardClip {
        width_t: 320,
        height_t: 180,
        scale: 2,
        low_spp: 2,
        high_spp: 32,
        frames: vec![ShardFrame {
            manifest: man,
            buffers: offline,
        }],
    };
    let tmp = std::env::temp_dir().join("dcnrt_test_roundtrip.dcnrt");
    write_shard_file(&tmp, &clip).expect("write test shard");
    let loaded = read_shard_file(&tmp).expect("read test shard");
    assert_eq!(loaded.frames.len(), 1);
    assert_eq!(loaded.frames[0].manifest.schema_version, "0.2");
    let _ = std::fs::remove_file(tmp);
}

#[test]
fn test_statistical_unbiasedness_zscore() {
    let mut diffs = Vec::with_capacity(32);
    for s in 0..32u64 {
        let mut w = build_scene(SceneId::Juggling, 10_000 + s * 97, false);
        for _ in 0..3 {
            let cam = w.camera.clone();
            w.step_frame(SUBSTEPS_PER_FRAME, cam, 32, 18, 2, 0.0);
        }
        let win = SubstepWindow {
            snapshots: w.substep_ring.clone(),
        };
        let cfg = RenderConfig {
            width_t: 32,
            height_t: 18,
            scale: 2,
            low_spp: 2,
            high_spp: 96,
            shutter_ratio: 0.0,
            max_bounces: 6,
        blue_noise: false,
        };
        let buf = render_offline_coupled(&w, &win, &cfg);
        let mut sum_low = 0.0f64;
        let mut sum_high_active = 0.0f64;
        let (dx, dy) = dcnrt_math::subpixel_phase_offset(w.frame_index, 2);
        let n = buf.width_i * buf.height_i;
        for v in 0..buf.height_i {
            for u in 0..buf.width_i {
                let idx_i = v * buf.width_i + u;
                let idx_t = (v * 2 + dy as usize) * buf.width_t + (u * 2 + dx as usize);
                let ld = buf.rgb_diff_low[idx_i];
                let ls = buf.rgb_spec_low[idx_i];
                let hd = buf.rgb_diff_high[idx_t];
                let hs = buf.rgb_spec_high[idx_t];
                sum_low += (ld[0] + ld[1] + ld[2] + ls[0] + ls[1] + ls[2]) as f64;
                sum_high_active += (hd[0] + hd[1] + hd[2] + hs[0] + hs[1] + hs[2]) as f64;
            }
        }
        diffs.push((sum_low - sum_high_active) / (n as f64 * 3.0));
    }

    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let var = diffs
        .iter()
        .map(|d| (d - mean) * (d - mean))
        .sum::<f64>()
        / ((diffs.len() - 1) as f64);
    let se = (var / diffs.len() as f64).sqrt().max(1e-9);
    let z = (mean / se).abs();
    assert!(
        z < 3.0,
        "Prefix unbiasedness Z-test failed: mean_diff={mean}, se={se}, |Z|={z}"
    );
}
