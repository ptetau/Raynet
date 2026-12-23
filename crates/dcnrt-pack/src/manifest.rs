use dcnrt_math::subpixel_phase_offset;
use dcnrt_sim::{ActiveEvent, SimWorld};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ResolutionMeta {
    pub internal: [u32; 2],
    pub target: [u32; 2],
    pub upscale_factor: u32,
    pub subpixel_phase_xy: [u32; 2],
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TimingMeta {
    pub frame_index: u32,
    pub curr_sim_tick: u32,
    pub prev_rendered_sim_tick: u32,
    pub sim_dt_sec: f32,
    pub shutter_open_ratio: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ExposureMeta {
    pub ev100: f32,
    pub exposure_scale: f32,
    pub prev_exposure_scale: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CameraManifest {
    pub pos_world: [f32; 3],
    pub rot_quat_xyzw: [f32; 4],
    pub vfov_deg: f32,
    pub near_z: f32,
    pub far_z: f32,
    pub jitter_px: [f32; 2],
    pub view_proj_col_major: [f32; 16],
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LightManifest {
    pub id: u32,
    pub r#type: String,
    pub color_rgb: [f32; 3],
    pub effective_flux: f32,
    pub prev_effective_flux: f32,
    pub flux_delta_ratio: f32,
    pub enabled: bool,
    pub just_toggled: bool,
    pub shutter_open: f32,
    pub pos: [f32; 3],
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "type")]
pub enum EventManifest {
    #[serde(rename = "impulse_contact")]
    ImpulseContact {
        tick: u32,
        entity_a: u32,
        entity_b: u32,
        magnitude_ns: f32,
    },
    #[serde(rename = "user_poke")]
    UserPoke {
        tick: u32,
        entity: u32,
        force_vec: [f32; 3],
    },
    #[serde(rename = "shutter_trip")]
    ShutterTrip { tick: u32, open: bool },
    #[serde(rename = "entity_spawn")]
    EntitySpawn { tick: u32, entity: u32 },
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FrameManifestV02 {
    pub schema_version: String,
    pub scene_id: String,
    pub clip_id: String,
    pub resolution: ResolutionMeta,
    pub timing: TimingMeta,
    pub rng_seed: u64,
    pub low_spp: u32,
    pub high_spp: u32,
    pub exposure: ExposureMeta,
    pub camera: CameraManifest,
    pub prev_camera: CameraManifest,
    pub lights: Vec<LightManifest>,
    pub active_events: Vec<EventManifest>,
    pub hard_cut_reset: bool,
    pub illumination_step_score: f32,
}

pub fn build_manifest_v02(
    world: &SimWorld,
    clip_id: &str,
    width_t: u32,
    height_t: u32,
    scale: u32,
    low_spp: u32,
    high_spp: u32,
    shutter_ratio: f32,
) -> FrameManifestV02 {
    let (dx, dy) = subpixel_phase_offset(world.frame_index, scale);
    let lights = world
        .lights
        .iter()
        .map(|l| LightManifest {
            id: l.id,
            r#type: match l.light_type {
                0 => "area_rect".to_string(),
                1 => "spot_track".to_string(),
                _ => "slit_area".to_string(),
            },
            color_rgb: l.color_rgb.to_array(),
            effective_flux: l.effective_flux(),
            prev_effective_flux: l.prev_effective_flux,
            flux_delta_ratio: l.flux_delta_ratio(),
            enabled: l.enabled,
            just_toggled: l.just_toggled,
            shutter_open: l.shutter_open,
            pos: l.pos.to_array(),
        })
        .collect();

    let active_events = world
        .events
        .iter()
        .take(32)
        .map(|e| match *e {
            ActiveEvent::ImpulseContact { tick, entity_a, entity_b, magnitude_ns } => {
                EventManifest::ImpulseContact { tick, entity_a, entity_b, magnitude_ns }
            }
            ActiveEvent::UserPoke { tick, entity, force_vec } => {
                EventManifest::UserPoke { tick, entity, force_vec: force_vec.to_array() }
            }
            ActiveEvent::ShutterTrip { tick, open } => EventManifest::ShutterTrip { tick, open },
            ActiveEvent::EntitySpawn { tick, entity } => EventManifest::EntitySpawn { tick, entity },
        })
        .collect();

    FrameManifestV02 {
        schema_version: "0.2".to_string(),
        scene_id: world.scene_name.to_string(),
        clip_id: clip_id.to_string(),
        resolution: ResolutionMeta {
            internal: [width_t / scale, height_t / scale],
            target: [width_t, height_t],
            upscale_factor: scale,
            subpixel_phase_xy: [dx, dy],
        },
        timing: TimingMeta {
            frame_index: world.frame_index,
            curr_sim_tick: world.sim_tick,
            prev_rendered_sim_tick: world.prev_rendered_sim_tick,
            sim_dt_sec: dcnrt_sim::SIM_DT,
            shutter_open_ratio: shutter_ratio,
        },
        rng_seed: world.seed,
        low_spp,
        high_spp,
        exposure: ExposureMeta {
            ev100: world.ev100,
            exposure_scale: world.exposure_scale,
            prev_exposure_scale: world.prev_exposure_scale,
        },
        camera: CameraManifest {
            pos_world: world.camera.pos_world.to_array(),
            rot_quat_xyzw: world.camera.rot_quat_xyzw.to_array(),
            vfov_deg: world.camera.vfov_deg,
            near_z: world.camera.near_z,
            far_z: world.camera.far_z,
            jitter_px: world.camera.jitter_px,
            view_proj_col_major: world.camera.view_proj.cols,
        },
        prev_camera: CameraManifest {
            pos_world: world.prev_camera.pos_world.to_array(),
            rot_quat_xyzw: world.prev_camera.rot_quat_xyzw.to_array(),
            vfov_deg: world.prev_camera.vfov_deg,
            near_z: world.prev_camera.near_z,
            far_z: world.prev_camera.far_z,
            jitter_px: world.prev_camera.jitter_px,
            view_proj_col_major: world.prev_camera.view_proj.cols,
        },
        lights,
        active_events,
        hard_cut_reset: world.hard_cut_reset,
        illumination_step_score: world.illumination_step_score,
    }
}
