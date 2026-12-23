pub mod hybrid;
pub mod juggling;
pub mod rube;

use crate::kernel::SimWorld;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SceneId {
    Juggling = 1,
    RubeContraption = 2,
    HybridArena = 3,
}

impl SceneId {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => SceneId::Juggling,
            2 => SceneId::RubeContraption,
            _ => SceneId::HybridArena,
        }
    }
}

pub fn build_scene(scene_id: SceneId, seed: u64, variant_holdout: bool) -> SimWorld {
    match scene_id {
        SceneId::Juggling => juggling::build_juggling_scene(seed, 5),
        SceneId::RubeContraption => rube::build_rube_scene(seed),
        SceneId::HybridArena => hybrid::build_hybrid_scene(seed, variant_holdout),
    }
}
