# System Specification: Deterministic Coupled Neural Ray-Tracing Pipeline (v0.2)

**Implementation Stack:** Rust Core (`dcnrt-math`, `dcnrt-sim`, `dcnrt-ray`, `dcnrt-pack`, `dcnrt-runtime`) + Python/PyTorch (`dcnrt_train`)  
**Supersedes:** v0.1 Draft (see [spec_v0.1_review.md](file:///home/antigravity/docs/spec_v0.1_review.md) for the complete gap audit)

---

## 1. Overview, Design Goals & Determinism Contract

### 1.1 Core Premise & Scope
This specification defines a hybrid deterministic rendering pipeline that moves expensive unbiased multi-bounce path tracing into offline synthetic dataset generation while keeping real-time interactive execution inside a 60 Hz frame budget. At runtime, a lightweight **target-subpixel phase-coupled path tracer** evaluates a low sample-per-pixel (`1–4 spp`) unbiased prefix at internal resolution ($W_I \times H_I$) paired with a fast 0-bounce primary visibility pass generating target-resolution ($W_T \times H_T$) geometry, motion, and material buffers. A dual-resolution recurrent neural reconstructor recovers missing global illumination, high-frequency shading, caustics, and full display resolution.

Rather than treating camera whips, rigid-body collisions, shutter motion blur, or lighting toggles as uncontrolled input noise, both the offline ground-truth renderer and the online low-spp renderer execute against the **identical deterministic Rust simulation kernel** and share a **single counter-based Philox-4x32-10 ray stream**. Low-spp samples form a mathematically strict prefix subset of the offline high-spp ground-truth integral.

### 1.2 Proposed Milestone Targets & Frame Budget
Target interactive performance is **p95 $\le 16.7\text{ ms}$ per frame (60 fps)** on modern desktop hardware (e.g., 1080p–1440p or 4K target via integer scale factor $s \in \{2, 3\}$ from 540p–720p internal tracing):

| Stage | Runtime Budget (p95 @ 1080p, $s=2$) | Offline Reference Role |
|---|---:|---|
| 1. Physics & Input Kernel (`240 Hz`, 4 sub-steps) | $\le 0.3\text{ ms}$ | Replay logged inputs tick-by-tick; export 5-substep pose window |
| 2a. Target-Res Primary Visibility Pass (`1 ray/px`, 0 bounce) | $\le 1.5\text{ ms}$ | Same pass at target res $W_T \times H_T$ (reference time $\tau_{\text{ref}}$) |
| 2b. Internal-Res Coupled Path Trace (`1–4 spp`, phase-coupled) | $\le 6.5\text{ ms}$ | Single-pass `512–4096 spp` trace; snapshots `L_low` at $i = N_{\text{low}}-1$ |
| 3. Feature, Motion & Conditioning Extraction | $\le 0.8\text{ ms}$ | Full G-buffer + `mv_backward`/`mv_forward`/`mv_virtual_spec` + manifest |
| 5a. Neural Reconstructor (`FP16` TensorRT / ORT) | $\le 5.5\text{ ms}$ | Trained offline in PyTorch (Stage 4) across Phase A + Phase B |
| 5b. Remodulation, Fallback Blend & Tone-Map Post | $\le 0.6\text{ ms}$ | Applies `fallback_mask` À-Trous fallback & ACES/AgX display map |
| **Total Frame Time (with `~1.5 ms` slack)** | **$\le 15.2\text{ ms}$ (target $\le 16.7\text{ ms}$)** | Offline throughput unconstrained (sharded into `zstd` containers) |

### 1.3 Two-Tier Determinism Contract
Unidirectional gather path tracing accumulates sample contributions sequentially per pixel (`for sample_idx in 0..N_spp`) in local registers and performs **zero cross-thread floating-point `atomicAdd` operations**. Consequently, parallel execution across image tiles introduces no non-associative reduction drift. Determinism is divided into two explicit tiers:

1. **Tier 1 — Strict Bitwise Parity (`0 ULP` across runs, thread counts, and CPUs):**  
   Guaranteed across the Rust core (`dcnrt-math`, `dcnrt-sim`, `dcnrt-ray`, `dcnrt-pack`) for identical build flags and seed across any `rayon` worker thread count (`1..N`) and across `x86_64` and `aarch64` targets. Enforced via:
   - Pure-Rust software transcendental functions (`libm` crate) replacing platform-dependent `std::f32` intrinsics.
   - Strict prohibition of compiler FMA contraction inside physics and BVH traversal; explicit IEEE-754 rounding boundaries.
   - Canonical entity/constraint sorting by persistent `EntityId` prior to sequential physics integration.
   - Deterministic Morton-code + `EntityId`/`PrimId` lexicographic BVH tie-breaking.
2. **Tier 2 — GPU Hardware-Matched Parity:**  
   Online GPU compute shaders (`wgpu` / Vulkan / CUDA) and TensorRT `FP16` inference guarantee exact bitwise parity across repeated replays on identical GPU hardware/driver versions via per-pixel sequential gather loops, and match Tier-1 CPU reference outputs within bounded IEEE-754 tolerances validated by automated statistical unbiasedness tests ([Section 6.2](#62-quantitative-evaluation-matrix)).

### 1.4 Explicit Non-Goals (v0.2)
- Open-world asset streaming or unbounded world partitioning.
- Arbitrary user-authored shader graphs or dynamic third-party runtime plugins.
- Unbounded multi-user rollback networking.
- Volumetric heterogeneous participating media (fog/smoke). *Note on Scene 1 silicone SSS:* subtle subsurface scattering is modeled via dual-lobe wrap-diffuse / thin-slab approximation tagged with the `sss_translucent` surface flag rather than random-walk volumetric transport.

---

## 2. Five-Stage Pipeline Architecture & Mathematical Foundations

### 2.1 Stage Contracts & Data Flow

```mermaid
flowchart LR
    S1["Stage 1: Deterministic Sim Kernel (240 Hz, Sorted IDs)"] -->|"5-Tick Pose Window + Events"| S2A["Stage 2a: Target-Res Primary Visibility (0-Bounce)"]
    S1 -->|"5-Tick Pose Window"| S2B["Stage 2b: Subpixel Phase-Coupled Tracer (L_low / L_high)"]
    S2A -->|"Hit Vertices + Normals + IDs"| S3["Stage 3: Feature & Pose-Pair MV Extractor"]
    S2B -->|"L_diff, L_spec Split Radiance"| S3
    S3 -->|"Tier A Patch Shards + Tier B Full Clips (Offline)"| S4["Stage 4: PyTorch Two-Phase Recurrent Trainer"]
    S4 -->|"FP16 ONNX / TensorRT Weights"| S5["Stage 5: Runtime Reconstructor + Fallback Post"]
    S3 -->|"Live Low-SPP + G-Buffers + Manifest (Online)"| S5
```

| Stage | Execution Mode | Primary Inputs | Primary Outputs | Determinism Contract |
|---|---|---|---|---|
| **1. Simulation & Input Kernel** | Offline + Online | Scene config, `u64` RNG seed, scripts, recorded input log | Fixed-tick world state + 5-substep pose window $[S_{4k-4} \dots S_{4k}]$ | Fixed $\Delta t_{\text{sim}} = 1/240\text{ s}$, sequential sorted-ID solver, recorded input log |
| **2a. Target Primary Visibility** | Offline + Online | 5-substep pose window, `Cam_curr` at $\tau_{\text{ref}}$, deterministic BVH | Target-res primary hit points, `albedo_diff`, `spec_f0`, `normal_oct_rough`, `depth_linear_grad`, `material_entity_id` | 1 ray/px at $W_T \times H_T$ sharing exact jitter on active phase pixels; lexicographic `(EntityId, PrimId)` hit tie-break |
| **2b. Coupled Dual-Path Tracer** | Offline (both) / Online (`L_low` only) | 5-substep pose window, camera pair, BVH, shared emitter/BSDF evaluator | Split-lobe `rgb_diff_low`, `rgb_spec_low` (internal res) + offline `rgb_diff_high`, `rgb_spec_high` (target res) | Philox-4x32-10 keyed by target `(x_T, y_T)`, identical bounce limit & RR schedule |
| **3. Feature & Conditioning Extractor** | Offline + Online | Stage 2a hits, `prev_rendered_snapshot` ($S_{\text{prev}}$), `curr_rendered_snapshot` ($S_{\text{curr}}$), contact log | `mv_backward` (`FP32`), `mv_forward` (`FP32`), paraxial `mv_virtual_spec_conf`, `disocclusion_flags_mask`, `frame_manifest.json` v0.2 | Strictly un-jittered pose-pair screen deltas between `prev_rendered` and `curr_rendered` snapshots |
| **4. Two-Phase Neural Trainer** | Offline | Tier A $320\times 320$ halo-patch shards + Tier B full validation sequences | Compiled `FP16` TensorRT/ONNX model (optional interior QAT `INT8`) | Seeded PyTorch/CUDA deterministic dataloading, fixed augmentation schedules |
| **5. Runtime Reconstructor** | Online | Live demodulated split-lobe `L_low`, target G-buffers, manifest tokens, warped prior latent banks | Reconstructed HDR frame, tone-mapped display output, `fallback_mask` | Exact history gating via `hard_cut_reset` + learned `illumination_step_score` forget gate |

---

### 2.2 Target-Subpixel Phase-Coupled Sampling
To reconcile **internal-resolution runtime tracing** ($W_I \times H_I$) with **target-resolution ground truth and G-buffers** ($W_T \times H_T$) without breaking per-pixel `(px, py)` RNG prefix coupling:

1. Require an integer spatial scale factor $s = W_T / W_I = H_T / H_I \in \{1, 2, 3\}$ (e.g., $s=2$ for $960\times 540 \to 1920\times 1080$ or $1280\times 720 \to 2560\times 1440$; $s=3$ for $1280\times 720 \to 3840\times 2160$).
2. Define a deterministic $s \times s$ low-discrepancy phase permutation $\mathcal{P}_s$:
   - For $s = 2$: $\mathcal{P}_2 = [(0, 0), (1, 1), (1, 0), (0, 1)]$.
   - For $s = 3$: $\mathcal{P}_3 = [(0,0), (1,2), (2,1), (1,0), (2,2), (0,1), (2,0), (0,2), (1,1)]$.
3. At frame index $t$, set active sub-pixel offset $(\delta_x(t), \delta_y(t)) = \mathcal{P}_s[t \bmod s^2]$.
4. Each internal-resolution pixel $(u, v) \in [0, W_I) \times [0, H_I)$ maps bijectively to one **active target pixel**:
   $$(x_T, y_T) = \big(s u + \delta_x(t),\; s v + \delta_y(t)\big)$$
5. Stage 2b evaluates samples $i \in [0, N_{\text{low}} - 1]$ at $(x_T, y_T)$ using **target-resolution pixel coordinates** in the PRNG key. Stage 2a traces primary visibility across all $W_T \times H_T$ pixels at reference time $\tau_{\text{ref}}$; on active pixels $(x_T, y_T)$ when $\rho_{\text{shutter}} = 0$, Stage 2a and Stage 2b sample $i=0$ share the exact same primary ray.
6. During **offline dataset export**, Stage 2b traces $i \in [0, N_{\text{high}} - 1]$ across all $W_T \times H_T$ pixels in a single pass, snapshotting the partial sum at $i = N_{\text{low}} - 1$ on active phase pixels $(x_T, y_T)$ to emit `L_low(u, v, t)` alongside `L_high(x_T, y_T, t)`.

---

### 2.3 Stateless Philox-4x32-10 PRNG & Coupled Estimators

#### Philox-4x32-10 Counter & Key Layout
All Monte Carlo random numbers are generated via **Philox-4x32-10** (10 rounds, zero mutable state across pixels or samples):
- **64-bit Key:** `k0 = seed as u32`, `k1 = (seed >> 32) as u32`.
- **128-bit Counter `(c0, c1, c2, c3)`:**
  - `c0 = frame_index` (`u32`)
  - `c1 = y_T * W_T + x_T` (`u32`, linear target pixel index)
  - `c2 = sample_idx` (`u32`, $0 \le i < N_{\text{high}}$)
  - `c3 = (bounce << 8) | dim_tag` (`u32`, supporting 256 independent dimensions per bounce)
- Each call returns four `u32` words converted to IEEE-754 uniform floats $u \in [0, 1)$ via `(word >> 8) as f32 * 2^-24` (strictly $< 1.0$).

| `dim_tag` Range | Bounce | Assigned Stochastic Dimension |
|---:|---:|---|
| `0..=1` | `0` | Sub-pixel tent/box filter jitter $(\xi_x, \xi_y)$; sample $i=0$ uses manifest `jitter_px` when $\rho_{\text{shutter}} = 0$ |
| `2` | `0` | Camera shutter timestamp $\xi_{\tau} \to \tau_i = t_k - (1 - \xi_{\tau}) \rho_{\text{shutter}} \Delta t_{\text{frame}}$ |
| `3..=4` | `0` | Thin-lens aperture sample (reserved; `0.5, 0.5` for pinhole) |
| `5` | `b` | BSDF lobe selection (diffuse/SSS vs. specular/transmission) |
| `6..=7` | `b` | BSDF outgoing direction $(\xi_{\theta}, \xi_{\phi})$ |
| `8` | `b` | Next-Event Estimation (NEE) emitter selection |
| `9..=10` | `b` | NEE emitter surface point $(\xi_u, \xi_v)$ |
| `11` | `b` | Russian roulette termination draw $u_{\text{rr}}$ |

#### Coupled Estimators, Tail Decomposition & Variance Identity
For any target pixel $(x_T, y_T)$ at frame $t$, let $f(\omega_i)$ denote the unbiased path-contribution functional evaluated on the sample stream $\omega_i$ with $\mathbb{E}[f(\omega_i)] = I$ and finite per-sample variance $\sigma_f^2$:

$$L_{\text{low}}(x_T, y_T, t) = \frac{1}{N_{\text{low}}} \sum_{i=0}^{N_{\text{low}}-1} f(\omega_i), \qquad L_{\text{high}}(x_T, y_T, t) = \frac{1}{N_{\text{high}}} \sum_{i=0}^{N_{\text{high}}-1} f(\omega_i)$$

Decomposing $L_{\text{high}}$ into the coupled prefix and the disjoint tail estimator $L_{\text{tail}} = \frac{1}{N_{\text{high}} - N_{\text{low}}} \sum_{i=N_{\text{low}}}^{N_{\text{high}}-1} f(\omega_i)$ yields:

$$L_{\text{high}} = \frac{N_{\text{low}}}{N_{\text{high}}} L_{\text{low}} + \left(1 - \frac{N_{\text{low}}}{N_{\text{high}}}\right) L_{\text{tail}}$$

Because the disjoint tail $\omega_{N_{\text{low}} \dots N_{\text{high}}-1}$ is uncorrelated with the prefix $\omega_{0 \dots N_{\text{low}}-1}$, the exact prefix-reference covariance and residual variance are:

$$\operatorname{Cov}(L_{\text{low}}, L_{\text{high}}) = \frac{\sigma_f^2}{N_{\text{high}}}, \qquad \operatorname{Var}(L_{\text{low}} - L_{\text{high}}) = \left(1 - \frac{N_{\text{low}}}{N_{\text{high}}}\right) \frac{\sigma_f^2}{N_{\text{low}}}$$

> [!NOTE]
> When $N_{\text{high}} = 512$ and $N_{\text{low}} = 2$, an extreme $500\times$ caustic firefly in $L_{\text{low}}$ shifts $L_{\text{high}}$ upward by $\approx 2\times$ through the $N_{\text{low}}/N_{\text{high}}$ prefix term. In Stage 4 training, **disjoint-tail supervision** ($L_{\text{ref}} = L_{\text{tail}}$ when $N_{\text{high}} - N_{\text{low}} \ge 512$) can be enabled without changing the dataset container because $L_{\text{tail}} = \frac{N_{\text{high}} L_{\text{high}} - N_{\text{low}} L_{\text{low}}}{N_{\text{high}} - N_{\text{low}}}$ is exact on all active phase pixels, while final evaluation always compares against full $L_{\text{high}}$.

---

### 2.4 Roughness- & Transmissive-Aware Unbiased Russian Roulette
To preserve unbiasedness ($\mathbb{E}[L_{\text{low}}] = \mathbb{E}[L_{\text{high}}]$) while preventing premature path termination inside Scene 2's helical acrylic chute ($n \approx 1.49$) and Scene 3's mirror walls:
- Both `L_low` and `L_high` enforce identical `max_bounces = 12` and `rr_start_bounce = 2`.
- At bounce $b \ge 2$, let $\boldsymbol{\beta}$ be the current RGB path throughput before sampling bounce $b+1$, let $\alpha_{\text{eff}}$ be the selected BSDF lobe's roughness, and let $\text{is\_transmissive}$ indicate dielectric refraction/TIR:

$$p_{\text{base}} = \operatorname{clamp}\big(\max(\beta_R, \beta_G, \beta_B),\; 0.05,\; 0.95\big)$$

$$p_{\text{rr}} = \begin{cases} \max(p_{\text{base}}, 0.95) & \text{if } (b < 10) \land (\text{is\_transmissive} \lor \alpha_{\text{eff}} < 0.15) \\ p_{\text{base}} & \text{otherwise} \end{cases}$$

- If $u_{\text{rr}} \ge p_{\text{rr}}$, terminate the path; otherwise scale throughput by $1 / p_{\text{rr}}$.

---

### 2.5 Split-Lobe Radiance Classification & Safe Demodulation

At primary hit $b = 0$, every path contribution is routed into one of two additive radiance accumulators based on the primary BSDF interaction sampled (with NEE direct lighting classified by the BRDF lobe of the NEE shadow evaluation, and primary-ray miss / emitter hit assigned to `L_spec` for crisp reflection/emitter edges):
- **`L_diff` (`rgb_diff`)**: Lambertian diffuse, Oren-Nayar, and wrap-diffuse `sss_translucent` base scattering.
- **`L_spec` (`rgb_spec`)**: GGX microfacet specular, conductor reflections (aluminum, steel, brass, mirror), and dielectric glass/acrylic transmission/reflection.

By linearity, $L = L_{\text{diff}} + L_{\text{spec}}$ holds identically for `L_low` and `L_high`.

Let $E_t = 2^{-\text{EV}_{100}(t)}$ denote the frame's linear exposure scalar from `frame_manifest.json`. Before entering the neural reconstructor, Stage 3 applies **exposure-anchored regularized demodulation**:

$$\tilde{L}_{\text{diff}} = \frac{E_t \cdot L_{\text{diff}}}{a_{\text{diff}}^{\text{eff}} + \epsilon_d}, \qquad \tilde{L}_{\text{spec}} = \frac{E_t \cdot L_{\text{spec}}}{D_{\text{spec}}}$$

where $\epsilon_d = 0.04$, $\epsilon_s = 0.04$, and:

$$a_{\text{diff}}^{\text{eff}} = \operatorname{lerp}\big(a_{\text{diff}},\; \mathbf{0.5},\; g_{\text{sss}} \cdot 0.65\big), \qquad D_{\text{spec}} = \begin{cases} 1.0 & \text{if } \text{transmissive} \\ \max\big(F_{\text{env}}(F_0, \alpha, \mathbf{n}\cdot\mathbf{v}),\; \epsilon_s\big) & \text{otherwise} \end{cases}$$

Here $F_{\text{env}}(F_0, \alpha, \mathbf{n}\cdot\mathbf{v})$ is a compact pre-integrated GGX directional albedo approximation (analytic polynomial or $32\times 32$ LUT) and $g_{\text{sss}} \in \{0, 1\}$ marks `sss_translucent` silicone surfaces so subsurface color softness is not artificially over-sharpened.

When `shutter_open_ratio > 0`, moving edges where primary ray `entity_id` disagrees across sub-frame shutter times carry a non-zero `motion_blur_footprint_gate` $\eta_{\text{mb}} \in [0, 1]$ (derived from $\|\mathbf{m}_{\text{backward}}\| \cdot \rho_{\text{shutter}}$ over foreground/background boundaries). Both demodulation and remodulation smoothly blend the divisor toward `1.0` across smeared edges:
- $d_{\text{diff}} = \operatorname{lerp}(a_{\text{diff}}^{\text{eff}} + \epsilon_d,\; 1.0,\; \eta_{\text{mb}})$
- $d_{\text{spec}} = \operatorname{lerp}(D_{\text{spec}},\; 1.0,\; \eta_{\text{mb}})$
- **Exact Inverse Remodulation:** $\hat{L} = E_t^{-1}\big(d_{\text{diff}} \odot \hat{\tilde{L}}_{\text{diff}} + d_{\text{spec}} \odot \hat{\tilde{L}}_{\text{spec}}\big)$.

---

### 2.6 Physics Kernel & 5-Substep Motion Interpolation
- **Fixed Internal Tick:** $\Delta t_{\text{sim}} = 1/240\text{ s}$ (4 physics sub-steps per nominal 60 Hz frame).
- **Deterministic Constraint Ordering:** Prior to every PGS/TGS velocity & position solve iteration, all dynamic rigid bodies, triggers, and contact manifolds are sorted lexicographically by `(EntityId_A, EntityId_B, ContactFeatureHash)` and integrated sequentially with software `libm` math.
- **5-Tick Pose Ring Buffer:** Stage 1 supplies Stage 2 with the 5 consecutive snapshots $[S_{4k-4}, S_{4k-3}, S_{4k-2}, S_{4k-1}, S_{4k}]$ spanning the shutter window. For any continuous sample timestamp $\tau_i$, Stage 2 identifies bracketing ticks $(S_m, S_{m+1})$ and computes rigid-body transforms via exact `LERP` (translation) and shortest-arc `SLERP` (unit quaternion rotation). When paused (`curr_sim_tick == prev_rendered_sim_tick`), all 5 pose slots collapse to $S_{\text{curr}}$.

---

## 3. Buffers, Motion Vectors & v0.2 Conditioning Schema

### 3.1 Per-Frame Spatial Buffers
All spatial tensors are stored as planar Structure-of-Arrays (SoA) blocks. Byte sizes below are exact for **$1920\times 1080$ target resolution** ($2,073,600$ px) paired with **$960\times 540$ internal resolution** ($s = 2$, $518,400$ px):

| Buffer Name | Res | Channels & Format | Bytes/Px (Target Equiv) | Raw Size (1080p / 540p) | Purpose |
|---|---|---|---:|---:|---|
| `rgb_diff_low` | Internal | `RGB16F` linear HDR | `1.5 B` (`6 B` int) | `3.11 MB` | Unbiased diffuse/SSS low-spp prefix (`L_diff_low`) |
| `rgb_spec_low` | Internal | `RGB16F` linear HDR | `1.5 B` (`6 B` int) | `3.11 MB` | Unbiased specular/glass low-spp prefix (`L_spec_low`) |
| `rgb_diff_high` *(offline)* | Target | `RGB16F` linear HDR | `6.0 B` | `12.44 MB` | High-spp diffuse ground-truth radiance (`L_diff_high`) |
| `rgb_spec_high` *(offline)* | Target | `RGB16F` linear HDR | `6.0 B` | `12.44 MB` | High-spp specular/transmissive ground truth (`L_spec_high`) |
| `albedo_diff` | Target | `RGB16F` linear | `6.0 B` | `12.44 MB` | Diffuse demodulation/remodulation anchor |
| `spec_f0` | Target | `RGB16F` linear | `6.0 B` | `12.44 MB` | Specular Fresnel base reflectance $F_0$ (dielectric or conductor) |
| `normal_oct_rough` | Target | `3×FP16` (`oct_nx, oct_ny, alpha`) | `6.0 B` | `12.44 MB` | Octahedral unit world normal + GGX roughness $\alpha$ |
| `depth_linear_grad` | Target | `R32F` depth + `RG16F` `dz/dx, dz/dy` | `8.0 B` | `16.59 MB` | View-space linear depth + screen derivatives for silhouettes |
| `material_entity_id` | Target | `Uint32` (`entity_20 \| mat_8 \| flags_4`) | `4.0 B` | `8.29 MB` | Bit-packed entity ID, material ID, and `flags` (see below) |
| `mv_backward` | Target | `RG32F` target-px delta | `8.0 B` | `16.59 MB` | Un-jittered pose-pair backward motion ($t \to t-1$) |
| `mv_forward` *(offline)* | Target | `RG32F` target-px delta | `8.0 B` | `16.59 MB` | Un-jittered pose-pair forward motion ($t \to t+1$) |
| `mv_virtual_spec_conf` | Target | `RG32F` delta + `RG16F` `(conf, blur_gate)` | `12.0 B` | `24.88 MB` | Paraxial reflected motion + confidence + motion-blur gate |
| `disocclusion_flags_mask` | Target | `Uint16` (`disocc_conf_u8 \| flags_u8`) | `2.0 B` | `4.15 MB` | Disocclusion confidence `[0..255]` + per-pixel event/spawn flags |
| **Total (Offline Full Frame)** | | | **75.0 B/px** | **155.52 MB** | (`148.32 MiB`; compressed ~36–43 MB via byte-shuffle `zstd`) |
| **Total (Online Runtime)** | | | **55.0 B/px** | **114.05 MB** | (`108.76 MiB` resident in GPU/shared buffers) |

**Packed `flags_4` bits in `material_entity_id`:**  
- Bit 0: `is_transmissive` (glass, acrylic, polycarbonate)  
- Bit 1: `is_mirror_or_conductor` (low-roughness reflector where `mv_virtual_spec` dominates)  
- Bit 2: `sss_translucent` (Scene 1 silicone spheres using relaxed demodulation)  
- Bit 3: `is_newly_spawned` (object first appeared since `prev_rendered_sim_tick`)

---

### 3.2 Motion Vector Invariants & Curved-Reflector Paraxial Formula

#### Rendered Pose-Pair Motion Rule (Pause, Frame-Drop & Scrub Safety)
`mv_backward` MUST NEVER be estimated from instantaneous physics velocities $(\mathbf{v}_{\text{lin}}, \mathbf{v}_{\text{ang}})$. For each target pixel $(x_T, y_T)$ hitting local surface point $\mathbf{p}_{\text{local}}$ on entity $e$ at reference time $\tau_{\text{ref}}$:
1. Compute world point in the **previous rendered frame's** snapshot $S_{\text{prev}}$: $\mathbf{p}_{t-1}^{\text{world}} = T_e(S_{\text{prev}})\,\mathbf{p}_{\text{local}}$.
2. Project $\mathbf{p}_{t-1}^{\text{world}}$ through **un-jittered** `prev_camera.view_proj` to target-pixel coordinates $(x_{t-1}, y_{t-1})$, and compute current un-jittered screen coordinate $(x_t^{\text{unjit}}, y_t^{\text{unjit}})$ from $\mathbf{p}_t^{\text{world}} = T_e(S_{\text{curr}})\,\mathbf{p}_{\text{local}}$ and **un-jittered** `camera.view_proj`:
   $$\mathbf{m}_{\text{backward}}(x_T, y_T) = (x_{t-1} - x_t^{\text{unjit}},\; y_{t-1} - y_t^{\text{unjit}}) \in \mathbb{R}^2$$
3. **Invariant Check:** When simulation is paused (`curr_sim_tick == prev_rendered_sim_tick`) and camera is stationary, $\mathbf{m}_{\text{backward}} = (0.0, 0.0)$ bit-for-bit. Storing `RG32F` guarantees sub-pixel precision even during 4K camera whips exceeding 500 px/frame.

#### Curved-Reflector Paraxial Virtual Specular Motion
For reflective pixels ($\alpha < 0.35$ and not `is_transmissive`), Stage 2a traces a single deterministic mirror-reflection ray $\hat{\mathbf{r}}$ from primary hit $\mathbf{p}_1$ (distance $t_1$ from camera) to secondary hit $\mathbf{p}_2$ (distance $t_2$ along $\hat{\mathbf{r}}$ on entity $e_2$). Let $\kappa_{\text{eff}}$ denote the primary surface's effective curvature along the incidence plane ($\kappa_{\text{eff}} = 1/R$ for convex spheres, $0$ for planar mirrors) and $\theta_i$ the incidence angle ($\cos\theta_i = \max(\mathbf{n}\cdot\mathbf{v}, 0.05)$). The **paraxial virtual image distance** along the camera ray $\hat{\mathbf{d}}$ is:

$$d_{\text{virt}} = t_1 + \frac{t_2}{1 + \dfrac{2 t_2 \kappa_{\text{eff}}}{\cos\theta_i}}$$

Stage 3 computes $\mathbf{p}_{\text{virt}, t}^{\text{world}} = \mathbf{o}_{\text{cam}, t} + d_{\text{virt}} \hat{\mathbf{d}}$, reconstructs its rigid motion $\mathbf{p}_{\text{virt}, t-1}^{\text{world}}$ by tracking secondary entity $e_2$'s delta $T_{e_2}(S_{\text{prev}}) T_{e_2}(S_{\text{curr}})^{-1}$ composed with primary surface normal rotation, projects through `prev_camera.view_proj`, and outputs `mv_virtual_spec` paired with:

$$c_{\text{spec}} = \exp\left(-8 \alpha^2\right) \cdot \operatorname{smoothstep}(0.05,\; 0.30,\; \cos\theta_i) \cdot \mathbb{I}[e_2 \text{ valid}]$$

---

### 3.3 Sidecar Frame Manifest (`frame_manifest.json`, `schema_version: "0.2"`)

Every frame emits a compact JSON sidecar (and binary fixed-size struct in runtime memory) exposing full precision matrices, exposure normalization, sub-pixel phase, and continuous lighting deltas:

```json
{
  "schema_version": "0.2",
  "scene_id": "rube_contraption_v2",
  "clip_id": "run_000412",
  "resolution": {
    "internal": [960, 540],
    "target": [1920, 1080],
    "upscale_factor": 2,
    "subpixel_phase_xy": [0, 0]
  },
  "timing": {
    "frame_index": 148,
    "curr_sim_tick": 592,
    "prev_rendered_sim_tick": 588,
    "sim_dt_sec": 0.0041666667,
    "shutter_open_ratio": 0.5
  },
  "rng_seed": 918273645,
  "low_spp": 2,
  "high_spp": 1024,
  "exposure": {
    "ev100": 1.5,
    "exposure_scale": 0.35355339,
    "prev_exposure_scale": 0.35355339
  },
  "camera": {
    "pos_world": [2.41, 1.35, -3.12],
    "rot_quat_xyzw": [0.02, -0.34, 0.01, 0.94015956],
    "vfov_deg": 48.0,
    "near_z": 0.05,
    "far_z": 100.0,
    "jitter_px": [-0.18, 0.31],
    "view_proj_col_major": [
      1.734753, 0.036518, 0.630522, 0.629892,
      0.0, 2.244909, -0.053751, -0.053697,
      0.996366, -0.063574, -0.777983, -0.777205,
      -1.089412, -3.112867, 3.854911, 3.901059
    ]
  },
  "prev_camera": {
    "pos_world": [2.39, 1.35, -3.10],
    "rot_quat_xyzw": [0.02, -0.33, 0.01, 0.94371606],
    "vfov_deg": 48.0,
    "near_z": 0.05,
    "far_z": 100.0,
    "jitter_px": [0.24, -0.19],
    "view_proj_col_major": [
      1.751012, 0.035821, 0.614301, 0.613687,
      0.0, 2.244909, -0.053751, -0.053697,
      0.971019, -0.064201, -0.790512, -0.789722,
      -1.158302, -3.111204, 3.829118, 3.875288
    ]
  },
  "lights": [
    {
      "id": 10,
      "type": "area_rect",
      "color_rgb": [1.0, 0.94, 0.86],
      "effective_flux": 120.0,
      "prev_effective_flux": 120.0,
      "flux_delta_ratio": 0.0,
      "enabled": true,
      "just_toggled": false,
      "shutter_open": 1.0,
      "pos": [0.0, 3.8, 1.2]
    },
    {
      "id": 11,
      "type": "spot_track",
      "color_rgb": [0.85, 0.95, 1.0],
      "effective_flux": 0.0,
      "prev_effective_flux": 85.0,
      "flux_delta_ratio": -1.0,
      "enabled": false,
      "just_toggled": true,
      "shutter_open": 0.0,
      "pos": [1.8, 2.9, -0.5]
    }
  ],
  "active_events": [
    {
      "tick": 591,
      "type": "impulse_contact",
      "entity_a": 204,
      "entity_b": 311,
      "magnitude_ns": 0.42
    },
    {
      "tick": 592,
      "type": "user_poke",
      "entity": 204,
      "force_vec": [0.0, 1.5, -0.8]
    }
  ],
  "hard_cut_reset": false,
  "illumination_step_score": 0.415
}
```

- **`hard_cut_reset` (`bool`)**: Fires exclusively on camera teleportation/cuts, timeline rewinds/scrubs, or full scene resets—wiping **both** geometric anti-aliasing history and lighting history.
- **`illumination_step_score` (`f32` $\in [0, 1]$)**: Computed deterministically from $\max_l |\text{flux}_l(t) - \text{flux}_l(t-1)| / \sum_l \max(\text{flux}_l(t), \text{flux}_l(t-1), \epsilon)$, driving a learned recurrent forget gate so shutter-gate flips purge stale indirect bounce in 1 frame without losing edge anti-aliasing.

---

## 4. Dual-Resolution Neural Reconstructor & Two-Phase Training Strategy

### 4.1 Dual-Resolution Space-to-Depth Recurrent Architecture

```mermaid
flowchart LR
    LOW["Demodulated Split L_low (W_I x H_I)"] --> SCAT["Phase Scatter to Target Canvas + Mask"]
    GBUF["Target G-Buffers (W_T x H_T)"] --> UNSHUF["PixelUnshuffle(s) to W_I x H_I"]
    HIST["Warped Dual History (Diff via mv_backward, Spec via mv_virtual_spec)"] --> UNSHUF
    SCAT --> UNSHUF
    MAN["Manifest Control Vector + illumination_step_score"] --> FILM["FiLM Conditioning + Forget Gate beta_t"]
    UNSHUF --> UNET["Internal-Res ConvNeXt / Residual U-Net Backbone"]
    FILM --> UNET
    UNET --> SHUF["PixelShuffle(s) Target Synthesis Head"]
    SHUF --> OUT["Confidence Shrinkage + Remodulation + fallback_mask"]
```

1. **Target-Res Scatter & Dual History Warping ($W_T \times H_T$):**
   - Scatter internal-res demodulated $\tilde{L}_{\text{diff, low}}$ and $\tilde{L}_{\text{spec, low}}$ onto sparse target pixels $(x_T, y_T)$ paired with a binary active-sample mask.
   - Warp prior diffuse recurrent state & reconstructed diffuse HDR (`h_diff_{t-1}`, $\hat{\tilde{L}}_{\text{diff}, t-1}$) via bilinear/Catmull-Rom sampling along `mv_backward`, gated by `disocclusion_flags_mask`.
   - Warp prior specular recurrent state & reconstructed specular HDR (`h_spec_{t-1}`, $\hat{\tilde{L}}_{\text{spec}, t-1}$) along $\mathbf{m}_{\text{spec}} = \operatorname{lerp}(\mathbf{m}_{\text{backward}},\; \mathbf{m}_{\text{virtual\_spec}},\; c_{\text{spec}})$.
   - Apply **`illumination_step_score` Forget Gate**: $\mathbf{h}_{t-1}^{\text{gated}} = \big(1 - \beta_\theta(\text{illumination\_step\_score}, \text{flux\_delta})\big) \odot \mathbf{h}_{t-1}^{\text{warped}}$ when `hard_cut_reset == false` (or `0` when `true`).
   - Compress target-resolution features (`scatter`, `warped_history`, `albedo_diff`, `spec_f0`, `normal_oct_rough`, `depth_linear_grad`, `disocclusion_flags_mask`, `jitter_px` maps) into internal resolution $W_I \times H_I$ via `PixelUnshuffle(s)`—eliminating redundant $s^2\times$ convolution flops at 1080p–4K.
2. **Internal-Res ConvNeXt / Residual U-Net Backbone ($W_I \times H_I$):**
   - 4-scale U-Net with depthwise-separable ConvNeXt blocks (`7×7` depthwise + `1×1` inverted bottleneck), modulated at every encoder/decoder stage via FiLM $(\gamma, \beta)$ vectors derived from the frame manifest (`lights`, `exposure`, `jitter_px`, `shutter_open_ratio`, `active_events` summary).
   - Emits updated recurrent latent states `(h_diff_t, h_spec_t)` and internal-resolution decoded features.
3. **Target-Res `PixelShuffle(s)` Synthesis Head ($W_T \times H_T$):**
   - Upsamples via `PixelShuffle(s)` fused with a lightweight `3×3` target-res skip from `normal_oct_rough`, `depth_linear_grad`, and `material_entity_id` boundary edges.
   - Predicts per-lobe **confidence-gated shrinkage weights** $\gamma_{\text{diff}}, \gamma_{\text{spec}} \in [0, 1]^3$ and log-space residuals $\Delta \tilde{L}_{\text{diff}}, \Delta \tilde{L}_{\text{spec}}$, plus scalar `fallback_confidence` $\in [0, 1]$:
     $$\hat{\tilde{L}}_{\text{diff}, t}^{\log} = \gamma_{\text{diff}} \odot \phi(\tilde{L}_{\text{diff, low}}^{\uparrow}) + \Delta \tilde{L}_{\text{diff}}, \qquad \hat{\tilde{L}}_{\text{spec}, t}^{\log} = \gamma_{\text{spec}} \odot \phi(\tilde{L}_{\text{spec, low}}^{\uparrow}) + \Delta \tilde{L}_{\text{spec}}$$
     where $\phi(x) = \log(1 + \max(x, 0))$ and $\tilde{L}_{\text{low}}^{\uparrow}$ is edge-aware splatted internal input across each $s \times s$ cell.
   - Exponentiates $\hat{\tilde{L}} = \exp(\hat{\tilde{L}}^{\log}) - 1$ and applies exact safe remodulation ([Section 2.5](#25-split-lobe-radiance-classification--safe-demodulation)) to produce $\hat{L}_t = \hat{L}_{\text{diff}, t} + \hat{L}_{\text{spec}, t}$.

---

### 4.2 Complete Training Loss Formulation
Training operates over recurrent clips in exposure-normalized log-HDR space $\phi_E(L) = \log\big(1 + E_t \max(L, 0)\big)$:

1. **Split-Lobe + Composite Log-Charbonnier Reconstruction Loss** ($\varepsilon_{\text{charb}} = 10^{-3}$):
   $$\mathcal{L}_{\text{rec}} = \rho_c(\phi_E(\hat{L}_{\text{diff}}), \phi_E(L_{\text{diff}}^{\text{ref}})) + \rho_c(\phi_E(\hat{L}_{\text{spec}}), \phi_E(L_{\text{spec}}^{\text{ref}})) + \lambda_{\text{comp}}\,\rho_c(\phi_E(\hat{L}), \phi_E(L^{\text{ref}}))$$
   where $\rho_c(a, b) = \sqrt{(a - b)^2 + \varepsilon_{\text{charb}}^2} - \varepsilon_{\text{charb}}$.
2. **Silhouette-Weighted Multi-Scale Spatial Gradient & Perceptual Loss:**
   - Edge weight $W_{\text{edge}} = 1 + 2.0 \cdot \mathbb{I}[\text{depth or entity boundary}]$, weighting 3-level Haar/Sobel spatial gradients $\nabla \phi_E(\hat{L})$ vs. $\nabla \phi_E(L^{\text{ref}})$ to lock domino rims and shadow penumbrae, paired with tone-mapped `1 - MS-SSIM` and `LPIPS` on $256\times 256$ inner crops.
3. **Ground-Truth Temporal Derivative Loss (Anti-Smearing Temporal Stability):**
   $$\mathcal{L}_{\text{temp}} = \left\| M_{\text{valid}} \odot \Big( \big(\phi_E(\hat{L}_t) - \mathcal{W}_t(\phi_E(\hat{L}_{t-1}))\big) - \big(\phi_E(L_t^{\text{ref}}) - \mathcal{W}_t(\phi_E(L_{t-1}^{\text{ref}}))\big) \Big) \right\|_1$$
   where $M_{\text{valid}}$ masks disoccluded pixels (`disocc_conf < 128`) and hard cuts (`hard_cut_reset`). Because moving shadows and caustics evolve identically on both sides of the inner difference, accurate dynamic lighting incurs zero temporal penalty while Monte Carlo flicker is heavily penalized.
4. **Tile-Wise Linear-HDR Energy Conservation Regularizer:**
   - Average linear exposure-normalized luminance over non-overlapping $16\times 16$ tiles $\mathcal{T}_k$:
     $$\mathcal{L}_{\text{energy}} = \frac{1}{K} \sum_{k=1}^{K} \frac{\left|\operatorname{mean}_{p \in \mathcal{T}_k}(E_t \hat{L}_p) - \operatorname{mean}_{p \in \mathcal{T}_k}(E_t L_p^{\text{ref}})\right|}{\operatorname{mean}_{p \in \mathcal{T}_k}(E_t L_p^{\text{ref}}) + 0.05}$$
     preventing systematic brightness drift across low-spp dark corners.

Total objective: $\mathcal{L} = \mathcal{L}_{\text{rec}} + 0.5\,\mathcal{L}_{\text{grad+percept}} + 0.8\,\mathcal{L}_{\text{temp}} + 0.15\,\mathcal{L}_{\text{energy}}$.

---

### 4.3 Two-Phase Training & Halo-Patch Truncated BPTT Protocol
- **Halo-Patch Unrolling ($320\times 320 \to 256\times 256$):** Training loads 16-frame sequences of $320\times 320$ target-res patches (Tier A). Backward warping and spatial ops execute across the full $320\times 320$ patch, while all losses are evaluated strictly over the centered $256\times 256$ core—leaving a $32\text{ px}$ spatial halo so fast motion vectors do not sample out-of-bounds zeros.
- **Truncated BPTT Schedule:** Frames `0..3` run in recurrent `no_grad` warmup so hidden states reach steady state; frames `4..15` unroll with full recurrent gradient propagation (with temporal gradient attenuation `0.9` per backward step to stabilize long clips) so the network observes its own realistic prior predictions instead of teacher-forced ground truth.
- **Phase A — Deterministic Synthetic Pre-Training:** Latin hypercube / Sobol parameter sweeps across Scene 1 and Scene 2. Curriculum starts at 4 spp input and 8-frame clips, annealing down to 1–2 spp and 16-frame clips once validation `HDR-FLIP` plateaus.
- **Phase B — Human Playtrace Fine-Tuning:** Record live interactive user sessions (camera whips, mid-air ball grabs, domino pokes, pause/scrub jumps, spotlight cursor sweeps), deterministically replay the exact input log through the offline high-spp tracer, and fine-tune using a **75% Phase B / 25% Phase A mixed replay buffer** to eliminate catastrophic forgetting.

---

### 4.4 Mixed-Precision & Deployment Quantization Policy
To prevent recurrent limit-cycle quantization shimmer on flat cyclorama walls:
- **Mandatory `FP16` Layers:** Input scatter/unshuffle stem, all U-Net skip connections, recurrent hidden state buffers (`h_diff`, `h_spec`), `PixelShuffle` synthesis head, and remodulation arithmetic MUST execute in **`FP16`** (or `FP32` accumulation for remodulation).
- **Optional `INT8` (QAT Only):** Quantization-Aware Training `INT8` is restricted exclusively to interior encoder/decoder bottleneck residual blocks (`scale 2` and `scale 3` convolutions) and may only be enabled if the compiled TensorRT engine passes all Section 6.2 gates (`Tile-Wise Bias ≤ 1.5%` and `tLPIPS` regression `< 3%`).

---

## 5. Dynamic Benchmark & Training Scenes (Scenes 1–3)

### 5.1 Scene 1: Multi-Ball Juggling Rig (Kinematics, Curved Specular & Motion Blur)
- **Primary Purpose:** Validate curved-reflector paraxial `mv_virtual_spec`, motion-blur footprint gating (`shutter_open_ratio`), texture demodulation, and SSS relaxation.
- **Composition:** 3–7 juggling spheres ($R \in [4, 6]\text{ cm}$) in cascade, fountain, or shower trajectories driven by articulated emitter paddles inside a matte cyclorama enclosure with a high-contrast calibrated floor grid, two fixed area key lights, and one orbiting rim spotlight.
- **Material Set:** Brushed anodized aluminum (`is_mirror_or_conductor`), matte silicone with wrap-diffuse SSS (`sss_translucent`), clear dielectric acrylic ($n = 1.49$, `is_transmissive`), and patterned ceramic decals (high-frequency diffuse albedo).
- **Phase A Sweeps:** Ball count (`3–7`), apex height, angular spin rate, material permutations, shutter open ratio (`0.0–0.75`), light azimuth/elevation, and smooth orbit/dolly camera tracks.
- **Phase B / Eval Controls:** Mid-air grab/impulse throw, live gravity scaling ($0.3\,g$ to $2.0\,g$), rapid camera whip, rim light toggle, and mid-cycle sphere spawn (`is_newly_spawned = 1`).

### 5.2 Scene 2: Interactive Rube Goldberg Contraption (Contact GI & Shutter Step)
- **Primary Purpose:** Validate multi-bounce indirect lighting, tight domino contact shadows, TIR caustics inside acrylic chutes, and immediate illumination recovery via `illumination_step_score`.
- **7 Causal Stages:**
  1. **Spring-loaded mallet launcher:** Fires on user trigger or preset delay, striking a steel ball bearing.
  2. **Helical acrylic chute:** Transmissive curved ramp ($n = 1.49$) carrying a glass marble and steel bearing downward; exercises 6–10 bounce TIR caustics under roughness/transmissive-aware RR.
  3. **Wooden domino spiral:** 60–120 chamfered tiles with printed pip textures toppling along a curved shelf—stress-tests thin-edge temporal boiling and sequential shadow waves.
  4. **Counterweight seesaw & cup drop:** Falling marbles tip a brass lever, releasing a suspended pendulum.
  5. **Brass pendulum & gong:** Swinging mass strikes a metallic gong on an elastic hinge, tripping a mechanical latch.
  6. **Optical shutter gate:** Triggered latch drops a hinged blackout baffle across a bright slit light (or toggles warm slit off / cool overhead fill on), producing a sharp global illumination step change (`illumination_step_score > 0.4`).
  7. **Final target bin:** Confetti and painted dice scatter into a recessed matte collector box with rich colored indirect bounce.
- **Phase A Sweeps:** Ramp inclinations ($\pm 8^\circ$), domino spacing/friction, lacquered vs. matte finishes, clean vs. frosted acrylic ($\alpha \in [0.02, 0.25]$), slit positions, and macro camera pans.
- **Phase B / Eval Controls:** Click-to-poke arbitrary rigid bodies, drop spare blocks/marbles, dynamic ramp tilt, pause/scrub/rewind of the 240 Hz tick log (validating pose-pair MVs), and manual shutter trip.

### 5.3 Scene 3: Hybrid Juggle-to-Rube Perturbation Arena (Zero-Shot OOD Test)
- **Primary Purpose:** Evaluate generalization when periodic juggling degenerates into branching multi-body collisions, mirror-of-a-mirror reflections, and cursor-driven lighting.
- **Composition:** Elevated juggling rig above a modular deck of domino branches, hinged flipper paddles, angled planar mirrors, and translucent polycarbonate baffles. Perturbed or dropped balls ricochet off mirrors and trigger Rube branches while a narrow spotlight tracks the user's cursor across the floor.
- **Strict Hold-Out Protocol:** Hold out at least one geometric/material variant (flipped mirror orientations, unseen cyclorama paint colors, novel ceramic decal textures, and altered domino spiral radius) strictly from both Phase A and Phase B training to measure true zero-shot light-transport generalization.

---

## 6. Storage Packaging, Validation Matrix & Failure Mitigation

### 6.1 Two-Tier Dataset Packaging & Storage Budget
All offline exports use Rust `dcnrt-pack` writing planar SoA tensors with **4-byte/2-byte lane byte-shuffling + `zstd` (level 3)** inside indexed chunk containers (`.dcnrt` shard archives with `safetensors`-compatible headers):

| Storage Tier | Spatial Granularity | Raw / Frame | Compressed / Frame (`zstd -3`) | Target Dataset Scale | Total Disk Footprint |
|---|---|---:|---:|---:|---:|
| **Tier A: Training Patch Shards** | 16-frame synchronized $320\times 320$ halo patches ($256\times 256$ inner core) | `7.68 MB` | `~2.1 MB` | 100,000 patch-frames (6,250 clips) | **~210 GB** |
| **Tier B: Full-Res Val & Playtrace Archives** | Full $1920\times 1080$ frames + $960\times 540$ low-spp | `155.52 MB` | `~36–43 MB` | 5,000 full eval/playtrace frames | **~180–215 GB** |
| **Combined Project Footprint** | | | | **100k train + 5k full eval** | **~390–425 GB** |

**Patch Selection Strategy (Tier A):** Rather than pure uniform cropping, `dcnrt-pack` samples 16-frame tracklets using stratified importance weights: 40% high gradient/specular/caustic energy tiles, 30% dynamic silhouette/contact-shadow tiles, 15% lighting-step transition windows, and 15% flat cyclorama/floor stability regions.

---

### 6.2 Quantitative Evaluation Matrix

| Metric Category | Metric | Pass Gate / Target Method |
|---|---|---|
| **Spatial Perceptual Fidelity** | `HDR-FLIP` & tone-mapped `LPIPS` | Evaluated on held-out Scene 1, Scene 2, and zero-shot Scene 3 variants (`PSNR`/`SSIM` secondary) |
| **Temporal Stability** | `tOF` & warped `tLPIPS` | Evaluated over non-disoccluded pixels during fast juggling, shutter sweeps, and domino topple waves |
| **Radiometric Unbiasedness (Neural)** | **Tile-Wise Signed Bias** ($\frac{\operatorname{mean}(\hat{L}) - \operatorname{mean}(L_{\text{high}})}{\operatorname{mean}(L_{\text{high}}) + \epsilon}$) | **$\le 1.5\%$** across $16\times 16$ tiles on held-out Scenes 1–3 |
| **Coupling Verification (Tracer)** | **0-ULP Prefix Parity & Prefix Z-Test** | `L_low` online == `L_low` offline snapshot at `0 ULP`; independent-seed Welch $|Z| < 3.0$ across $\mathbb{E}[L_{\text{low}}] - \mathbb{E}[L_{\text{high}}]$ |
| **Lighting Responsiveness** | Settling Frames after Shutter Gate Flip | **$\le 2$ frames** to return within $5\%$ of $L_{\text{high}}$ global luminance post-cut |
| **Conditioning Integrity** | Feature Ablation Delta | Zeroing `mv_backward`, `mv_virtual_spec`, `illumination_step_score`, or `jitter_px` degrades target metric measurably |
| **Runtime Performance** | Per-Stage p50 / p95 / p99 Latency | End-to-end p95 **$\le 16.7\text{ ms}$** at target 1080p/60 fps (`dcnrt-runtime` profiler) |

---

### 6.3 Runtime `fallback_mask` Contract
Stage 5 computes a binary per-pixel `fallback_mask` whenever any of three safety conditions triggers at pixel $p$:
1. **Extreme Motion / Spawn Outlier:** $\|\mathbf{m}_{\text{backward}}(p)\| > 0.20 \cdot W_T$ or entity interpenetration clamp active.
2. **Numerical Fault:** `NaN` or `Inf` detected in network output $\hat{L}(p)$.
3. **Low Network Confidence:** Predicted `fallback_confidence(p) < 0.25` (e.g., unseen OOD geometric glitch).

**Fallback Operator:** For pixels where `fallback_mask(p) == 1`, Stage 5 suppresses recurrent history (`h_diff = 0, h_spec = 0`), evaluates a fast **3-tap edge-stopping À-Trous spatial filter** over demodulated $\tilde{L}_{\text{low}}$ guided by `normal_oct_rough` and `depth_linear_grad`, and remodulates cleanly—guaranteeing bounded, artifact-free display output without NaN propagation into subsequent frames.

---

### 6.4 Anticipated Failure Modes & Mitigations

| Failure Mode | Root Cause | v0.2 Mitigation |
|---|---|---|
| Ghosting on chrome spheres & mirrors | Planar reflection depth explodes on convex $4–6\text{ cm}$ spheres | Split `L_spec` buffer + paraxial curved-mirror `d_virt` + `mv_spec_confidence` blending |
| Albedo ringing on fast motion-blurred balls | Dividing blurred `L_high` by sharp midpoint `albedo_diff` | `motion_blur_footprint_gate` relaxes demodulation to `1.0` across moving edge uncertainty bands |
| Moving shadow / caustic smearing | Naive warped-L1 temporal loss penalizes real light motion | **Ground-Truth Temporal Derivative Loss** $\mathcal{L}_{\text{temp}}$ matches reference temporal change |
| Firefly leakage / dark bias on caustics | Pure additive residual passes through $50\times$ 1-spp spikes | Confidence-gated shrinkage ($\gamma_\theta \in [0,1]^3$) + optional disjoint-tail $L_{\text{tail}}$ training |
| Lagged GI after shutter gate flip | Recurrent network clings to stale bounce illumination | `illumination_step_score` + `flux_delta_ratio` drives learned temporal forget gate $\beta_t$ |
| Cyclorama banding / limit-cycle flicker | `INT8` quantization rounding inside recurrent hidden states | Mandatory `FP16` on stem, skips, recurrent states, and heads; `INT8` QAT bottleneck-only |
| Pause / scrub / frame-drop smear | Velocity-based motion vectors ignore discrete rendered ticks | Strict **Rendered Pose-Pair Motion Rule** in `RG32F` between $S_{\text{prev}}$ and $S_{\text{curr}}$ |
| Spawn interpenetration / velocity spikes | User drops a block inside an active domino cluster | Spawn clearance rejection + linear/angular impulse clamp + `fallback_mask` automatic recovery |

---

## 7. Rust + PyTorch Workspace Architecture & Module Boundaries

```text
dcnrt/
├── Cargo.toml                        # Workspace root (resolver = "2")
├── docs/
│   ├── spec_v0.1_review.md           # Audit of v0.1 draft
│   └── spec_v0.2.md                  # This specification
├── crates/
│   ├── dcnrt-math/                   # Pure-Rust IEEE-754 deterministic math (libm, no FMA)
│   │   ├── src/prng.rs               # Philox-4x32-10 + canonical counter/key tests
│   │   ├── src/vec.rs                # Vec3, Quat, Mat4, octahedral normal pack/unpack
│   │   └── src/demod.rs              # F_env LUT + safe split-lobe demodulation math
│   ├── dcnrt-sim/                    # Stage 1: 240 Hz deterministic physics & scenes
│   │   ├── src/kernel.rs             # Fixed-tick solver, sorted EntityId contacts, 5-tick ring
│   │   ├── src/log.rs                # Binary/JSON input recorder, replayer, pause/scrub state
│   │   └── src/scenes/               # Procedural builders: juggling.rs, rube.rs, hybrid.rs
│   ├── dcnrt-ray/                    # Stages 2 & 3: BVH, G-buffer pass, coupled path tracer
│   │   ├── src/bvh.rs                # Deterministic Morton+EntityId SAH BVH
│   │   ├── src/gbuffer.rs            # Stage 2a 0-bounce target-res visibility & Pose-Pair MVs
│   │   └── src/tracer.rs             # Stage 2b phase-coupled split-lobe tracer + RR schedule
│   ├── dcnrt-pack/                   # Dataset & manifest serialization
│   │   ├── src/manifest.rs           # frame_manifest.json (v0.2) serde schema
│   │   ├── src/shard.rs              # Byte-shuffled zstd Tier A/B shard writer & checksums
│   │   └── src/patcher.rs            # Stratified 320x320x16 halo-patch tracklet extractor
│   └── dcnrt-runtime/                # Stage 5: Live inference host + viewer/CLI
│       ├── src/session.rs            # ort (ONNX Runtime / TensorRT FP16) + recurrent buffers
│       ├── src/fallback.rs           # fallback_mask detector + 3-tap À-Trous spatial filter
│       └── src/bin/                  # dcnrt-export (offline CLI), dcnrt-play (interactive)
└── python/
    └── dcnrt_train/                  # Stage 4: PyTorch training, ablation & ONNX export
        ├── pyproject.toml
        ├── data/shard_dataset.py     # Zero-copy zstd Tier A/B DataLoader + 320->256 cropping
        ├── models/reconstructor.py   # PixelUnshuffle -> ConvNeXt U-Net (FiLM) -> PixelShuffle
        ├── losses/suite.py           # Log-Charbonnier, Grad+LPIPS, GT-Deriv Temp, Energy
        ├── train_phase_a.py          # Synthetic sweep trainer (4->2->1 spp curriculum)
        ├── train_phase_b.py          # 75/25 mixed replay fine-tuner + TBPTT
        └── eval/benchmark.py         # HDR-FLIP, tLPIPS, Bias, Settling, Feature Ablation
```

---

## 8. Phased Implementation Roadmap & Acceptance Gates

### Phase 0 — Deterministic Core & Scene 1 Juggling Rig
- **Deliverables:** `dcnrt-math` (Philox-4x32-10 with official test vectors, `libm` math, `Quat`/`Mat4`) + `dcnrt-sim` (240 Hz sorted-ID solver, 5-substep pose window, input logger/replayer, Scene 1 juggling rig) + `frame_manifest.json` v0.2 export.
- **Automated Gate (CPU-Runnable):**
  - Replay 10,000 ticks of Scene 1 with recorded pokes/gravity changes across single-thread vs. 4-thread builds (`x86_64`) and verify **0-byte diff** across serialized pose windows and manifests.
  - Verify `mv_backward == 0.0` everywhere under simulated pause with non-zero ball velocity.

### Phase 1 — Coupled Dual-Path Tracer, G-Buffers & Tier A/B Packager
- **Deliverables:** `dcnrt-ray` (deterministic BVH, Stage 2a target-res G-buffers + Pose-Pair `FP32` MVs + paraxial `mv_virtual_spec`, Stage 2b phase-coupled split-lobe tracer with roughness/transmissive-aware RR) + `dcnrt-pack` (`zstd` byte-shuffled Tier A/B shard exporter).
- **Automated Gate (CPU-Runnable):**
  - **0-ULP Prefix Parity:** Render a $320\times 180 \to 640\times 360$ Scene 1 sequence online (`2 spp`) and offline (`512 spp`); verify online `L_diff_low` and `L_spec_low` equal offline snapshots bit-for-bit (`0 ULP`) across every active phase pixel.
  - **Statistical Unbiasedness:** Across 32 independent seeds on Scene 1 (with acrylic + aluminum + ceramic balls), verify Welch/Z-test $|Z| < 3.0$ between mean `L_low` and mean `L_high`.
  - Generate an initial `~5k`-frame Tier A pilot dataset and verify PyTorch `shard_dataset.py` load throughput.

### Phase 2 — Dual-Res Reconstructor, Phase A Pre-Training & Scene 2 Contraption
- **Deliverables:** Scene 2 (7-stage Rube Goldberg contraption with helical acrylic chute + optical shutter gate) in `dcnrt-sim` + complete PyTorch `reconstructor.py` / `suite.py` + Phase A sweeps (`4 -> 2 -> 1 spp`) + ONNX/TensorRT `FP16` export into `dcnrt-runtime`.
- **Automated Gate:**
  - Confirm **$\le 2$ settling frames** post-optical-shutter flip on Scene 2.
  - Confirm **Tile-Wise Signed Radiometric Bias $\le 1.5\%$**.
  - Execute feature ablation suite (`mv_backward`, `mv_virtual_spec`, `illumination_step_score`, `jitter_px`) and verify each causes measurable degradation when zeroed.
  - Pass CPU miniature end-to-end smoke test (`cargo test` + PyTorch 1-epoch ONNX roundtrip) and GPU TensorRT `FP16` latency profiling.

### Phase 3 — Phase B Human Fine-Tuning, Scene 3 Arena & 60 Hz Runtime Gate
- **Deliverables:** Scene 3 hybrid arena + strict zero-shot held-out split + interactive playtrace recorder (`dcnrt-play`) + Phase B mixed-buffer fine-tuning (75% playtraces / 25% Phase A) + `fallback_mask` À-Trous filter integration.
- **Automated Gate:**
  - Meet zero-shot generalization thresholds on held-out Scene 3 variants (mirror flips, unseen colors/decals).
  - Verify `fallback_mask` activates cleanly on synthetic spawn-impulse spikes without NaN propagation.
  - Measure end-to-end `dcnrt-runtime` p95 frame latency **$\le 16.7\text{ ms}$** at target display resolution (`1080p` / `60 fps`).
