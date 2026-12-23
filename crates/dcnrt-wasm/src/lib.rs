#![cfg_attr(target_arch = "wasm32", no_std)]

extern crate alloc;

use alloc::string::String;
use dcnrt_math::Vec3;
use dcnrt_sim::kernel::CameraState;
use dcnrt_sim::{build_scene, InputEvent, SceneId, SimWorld, SUBSTEPS_PER_FRAME};
use libm::{cosf, sinf};

#[cfg(target_arch = "wasm32")]
#[global_allocator]
static ALLOC: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

struct WasmState {
    world: SimWorld,
    manifest_json: String,
}

struct SyncStateCell(core::cell::UnsafeCell<Option<WasmState>>);
unsafe impl Sync for SyncStateCell {}

static STATE: SyncStateCell = SyncStateCell(core::cell::UnsafeCell::new(None));

fn state_mut() -> &'static mut WasmState {
    unsafe {
        let ptr = STATE.0.get();
        if (*ptr).is_none() {
            let world = build_scene(SceneId::Juggling, 918273645, false);
            let manifest_json = world.format_manifest_json(1920, 1080, 2, 1024, 0.0);
            *ptr = Some(WasmState { world, manifest_json });
        }
        (*ptr).as_mut().unwrap()
    }
}

#[no_mangle]
pub extern "C" fn wasm_init(scene_id: u32, seed_lo: u32, seed_hi: u32, holdout: u32) {
    let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);
    let sid = SceneId::from_u32(scene_id);
    let mut world = build_scene(sid, seed, holdout != 0);
    world.pack_gpu_scene(1920, 1080, 2, 0.0);
    let manifest_json = world.format_manifest_json(1920, 1080, 2, 1024, 0.0);
    unsafe {
        *STATE.0.get() = Some(WasmState { world, manifest_json });
    }
}

#[no_mangle]
pub extern "C" fn wasm_step_frame(
    substeps: u32,
    cam_yaw: f32,
    cam_pitch: f32,
    cam_dist: f32,
    target_x: f32,
    target_y: f32,
    target_z: f32,
    width_t: u32,
    height_t: u32,
    low_spp: u32,
    shutter_ratio: f32,
    cursor_x: f32,
    cursor_z: f32,
) {
    let st = state_mut();
    st.world.apply_input(InputEvent::SetCursorWorld {
        x: cursor_x,
        z: cursor_z,
    });
    let cp = cosf(cam_pitch);
    let eye = Vec3::new(
        target_x + cam_dist * cp * sinf(cam_yaw),
        (target_y + cam_dist * sinf(cam_pitch)).max(0.14),
        target_z + cam_dist * cp * cosf(cam_yaw),
    );
    let target = Vec3::new(target_x, target_y, target_z);
    let f = st.world.frame_index;
    let jx = (((f * 7) % 13) as f32 / 13.0 - 0.5) * 0.85;
    let jy = (((f * 11) % 17) as f32 / 17.0 - 0.5) * 0.85;
    let aspect = (width_t.max(1) as f32) / (height_t.max(1) as f32);
    let cam = CameraState::from_look_at(eye, target, 44.0, aspect, 0.05, 45.0, [jx, jy]);

    st.world.step_frame(
        substeps.min(SUBSTEPS_PER_FRAME),
        cam,
        width_t,
        height_t,
        low_spp.clamp(1, 4),
        shutter_ratio,
    );
    st.manifest_json = st
        .world
        .format_manifest_json(width_t, height_t, low_spp, 1024, shutter_ratio);
}

#[no_mangle]
pub extern "C" fn wasm_poke_ray(
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    impulse_scale: f32,
) -> i32 {
    let st = state_mut();
    let ro = Vec3::new(ox, oy, oz);
    let rd = Vec3::new(dx, dy, dz).normalize_or(Vec3::new(0.0, 0.0, -1.0));
    if let Some((eid, _t, _n)) = st.world.pick_body(ro, rd) {
        let imp = rd * impulse_scale + Vec3::new(0.0, 0.65 * impulse_scale, 0.0);
        st.world.apply_input(InputEvent::PokeBody {
            entity_id: eid,
            impulse: imp,
        });
        eid as i32
    } else {
        -1
    }
}

#[no_mangle]
pub extern "C" fn wasm_toggle_shutter() {
    let st = state_mut();
    st.world.apply_input(InputEvent::ToggleShutter);
}

#[no_mangle]
pub extern "C" fn wasm_spawn_extra() {
    let st = state_mut();
    st.world.apply_input(InputEvent::SpawnExtraBall);
}

#[no_mangle]
pub extern "C" fn wasm_set_gravity(scale: f32) {
    let st = state_mut();
    st.world.apply_input(InputEvent::SetGravity { scale });
}

#[no_mangle]
pub extern "C" fn wasm_set_paused(paused: u32) {
    let st = state_mut();
    st.world.paused = paused != 0;
}

#[no_mangle]
pub extern "C" fn wasm_scrub_history(
    frames_back: u32,
    width_t: u32,
    height_t: u32,
    low_spp: u32,
    shutter_ratio: f32,
) {
    let st = state_mut();
    st.world
        .scrub_history(frames_back, width_t, height_t, low_spp, shutter_ratio);
    st.manifest_json = st
        .world
        .format_manifest_json(width_t, height_t, low_spp, 1024, shutter_ratio);
}

#[no_mangle]
pub extern "C" fn wasm_trigger_cut() {
    let st = state_mut();
    st.world.apply_input(InputEvent::TriggerHardCut);
}

#[no_mangle]
pub extern "C" fn wasm_history_len() -> u32 {
    state_mut().world.history.len() as u32
}

#[no_mangle]
pub extern "C" fn wasm_scene_tex_ptr() -> *const f32 {
    state_mut().world.gpu_buf.data.as_ptr()
}

#[no_mangle]
pub extern "C" fn wasm_manifest_ptr() -> *const u8 {
    state_mut().manifest_json.as_ptr()
}

#[no_mangle]
pub extern "C" fn wasm_manifest_len() -> usize {
    state_mut().manifest_json.len()
}
