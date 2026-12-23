# Deterministic Coupled Neural Ray-Tracing Pipeline (DCNRT v0.2)

Hybrid real-time High-Definition (`1920×1080` default, `2560×1440` switchable) rendering pipeline coupling a deterministic 240 Hz Rust physics kernel, an unbiased split-lobe Philox path tracer, a 4,206-parameter dual-resolution recurrent neural reconstructor (isomorphic across PyTorch, ONNX, Rust, and WebGL2), and a self-contained WebGL2 + Rust-WASM interactive studio.

## Workspace Layout

- `Cargo.toml` — Rust workspace (`resolver = "2"`, release & `wasm-release` profiles)
- `crates/dcnrt-math` — `#![no_std]` `libm` math, `Philox4x32_10`, `subpixel_phase_offset`, octahedral normals, split-lobe demodulation/remodulation
- `crates/dcnrt-sim` — Deterministic 240 Hz sorted-ID rigid-body + hinge kernel, Scenes 1–3, 256-frame scrub history, `pack_gpu_scene` (`64×16 RGBA32F`)
- `crates/dcnrt-ray` — Morton+EntityId BVH, Pose-Pair `RG32F` MVs, Householder paraxial `mv_virtual_spec` with 4-tap reflector silhouette guard, 3D disocclusion check, unbiased MIS split-lobe path tracer
- `crates/dcnrt-pack` — `FrameManifestV02`, byte-shuffled `zstd` `.dcnrt` shards, AgX HDR-to-PNG writer
- `crates/dcnrt-runtime` — Pure-Rust 4,206-weight reconstructor, À-Trous `fallback_mask`, `dcnrt_export` and `dcnrt_render_hd` CLIs, integration tests
- `crates/dcnrt-wasm` — Compact `wasm32-unknown-unknown` `cdylib` (`dcnrt_wasm.wasm`)
- `python/dcnrt_train` — PyTorch `DCNRTReconstructorV02`, `.dcnrt` shard loader, v0.2 loss suite, training/export (`train.py`), and Section 6.2 evaluator (`evaluate.py`)
- `verus/dcnrt_verified.rs` — Formally verified Verus Rust core (46 verified, 0 errors, zero admits/assumes) proving `umul32_hi_lo_split`, `subpixel_phase_offset`, lock-free multi-core `row_range` partitioning, canonical `contact_pair_key` ordering, lossless G-buffer bitfield packing, convex forget-gate energy conservation, and prefix coupling
- `scripts/assemble_web.py` — Embeds gzipped `dcnrt_wasm.wasm` and padded `models/reconstructor_v02.bin` into `web/index.html`
- `web/` — `template.html` and assembled standalone `index.html`
- `models/` — Exported `reconstructor_v02.{bin,onnx}` and `webgl_weights.json`
- `outputs/` — `eval_report.json` and `1920×1080` renders (`scene{1,2_shutter,3_hybrid}_hd_1080p{,_split}.png`)
- `docs/` — `spec_v0.1_review.md` and `spec_v0.2.md`

## Build, Test, Verify, Train & Render

```bash
# Run formal Verus proofs (requires Verus + Rust 1.100.1)
verus verus/dcnrt_verified.rs

# Run Rust tests (all 6 deterministic & unbiasedness gates)
cargo test --release --workspace

# Build compact WASM physics kernel
cargo build -p dcnrt-wasm --target wasm32-unknown-unknown --profile wasm-release

# Export coupled .dcnrt datasets (Scenes 1–3 + zero-shot holdout)
cargo run --release --bin dcnrt_export

# Train, export ONNX/bin/WebGL2 weights, and evaluate Section 6.2 gates
PYTHONPATH=python/dcnrt_train python3 python/dcnrt_train/train.py
PYTHONPATH=python/dcnrt_train python3 python/dcnrt_train/evaluate.py

# Render 1920x1080 showcase PNGs and split comparisons
cargo run --release --bin dcnrt_render_hd

# Assemble standalone WebGL2 + Rust-WASM studio (web/index.html)
python3 scripts/assemble_web.py
```
