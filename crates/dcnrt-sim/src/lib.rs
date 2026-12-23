#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod kernel;
pub mod scenes;

pub use kernel::{
    ActiveEvent, ClusterAabb, ContactPairKey, HingeSpec, InputEvent, LightState, MaterialSpec,
    PackedSceneGpu, RigidBody, ShapeKind, SimTelemetry, SimWorld, SubstepWindow,
    FLAG_CONDUCTOR, FLAG_NEWLY_SPAWNED, FLAG_SSS, FLAG_TRANSMISSIVE, GPU_MAX_BODIES,
    GPU_TEX_HEIGHT, GPU_TEX_WIDTH, MAX_CLUSTERS, PATTERN_CERAMIC_STRIPE, PATTERN_DOMINO_PIP,
    PATTERN_FLOOR_GRID, PATTERN_HYBRID_DECK, PATTERN_SOLID, SIM_DT, SUBSTEPS_PER_FRAME,
};
pub use scenes::{build_scene, SceneId};
