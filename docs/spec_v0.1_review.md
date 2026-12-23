# Technical Review & Gap Analysis: Deterministic Coupled Neural Ray-Tracing Pipeline (v0.1 Draft)

**Target Stack:** Rust Core (Simulation, Coupled Path Tracer, Feature Extractor, Shard Packager, Runtime Host) + Python/PyTorch (Two-Phase Neural Trainer & ONNX/TensorRT Export)  
**Companion Specification:** [spec_v0.2.md](file:///home/antigravity/docs/spec_v0.2.md)

> [!IMPORTANT]
> The v0.1 draft establishes a sound central thesis—converting uncontrolled denoising into **prefix-coupled, physics-conditioned reconstruction**—but contains four critical architectural contradictions, several omitted mathematical equations, and a ~2.5×–4× storage underestimate that will cause silent data corruption or divergence if Phase 0/1 code is written before fixing them.

---

## Executive Summary of Audit Findings

| Tier | Category | Count | Impact if Unfixed | Status in v0.2 |
|---|---|---:|---|---|
| **Tier 1** | Critical Architectural Contradictions | 4 | Broken prefix coupling, NaN/Inf on metals & glass, silhouette halos under motion blur, ghosting on pause/scrub | **Resolved** |
| **Tier 2** | Missing Equations & Loss/Estimator Bugs | 4 | Firefly self-correlation leakage, moving shadow smearing, curved-mirror explosion, `FP16` MV stepping | **Resolved** |
| **Tier 3** | Determinism, Storage Math & Systems | 3 | 109–155.5 MB/frame raw budget shock, 97% wasted NVMe I/O during patch training, recurrent `INT8` limit-cycle flicker | **Resolved** |
| **Tier 4** | Schema, SSS, Fallback & Eval Completeness | 1 (4 sub-items) | Missing projection/exposure fields, undefined `fallback_mask`, silicone SSS over-sharpening, undetected bias | **Resolved** |

---

## Tier 1 — Critical Architectural Contradictions (Must-Fix Before Phase 0/1)

### 1. Internal-Res `rgb_low` vs. Target-Res `L_high` & G-Buffers Breaks `(px, py)` Prefix Coupling

**v0.1 Gap:**  
Section 1 targets rendering `rgb_low` at **540p–720p internal resolution** and reconstructing to **1080p–1440p or 4K** target resolution, while Section 3 specifies `albedo_diff`, `spec_f0`, `normal_rough`, `depth_linear`, and `material_instance_id` at **target resolution**. However, Section 2 keys the stateless counter PRNG by `(seed, frame, px, py, sample_idx, bounce)` and requires low-spp rays to be a *strict subset* of the high-spp ground-truth ray stream.

At a $2\times$ upscale factor ($960\times 540 \to 1920\times 1080$), one internal pixel $(u, v)$ spans a $2\times 2$ block of target pixels. Three things break immediately:
1. `(px, py)` does not share the same coordinate space or pixel-filter footprint between internal and target resolution, so `(seed, frame, px, py, sample_idx, bounce)` produces *different* ray streams rather than a strict prefix.
2. When `low_spp = 1` at 540p, there are $0.25\text{ spp}$ per target pixel, yet `L_high` integrates $1024\text{ spp}$ per target pixel. An internal-res sample averaged across a $2\times 2$ target pixel footprint cannot be a strict subset of a single target pixel's `L_high` estimator without changing the pixel reconstruction filter.
3. v0.1 never specifies how target-resolution G-buffers (`albedo_diff`, `depth_linear`, `material_instance_id`) are generated at runtime within the 16.7 ms budget if the primary path tracer only runs at 540p–720p.

**v0.2 Resolution ([`spec_v0.2.md` §2.2](file:///home/antigravity/docs/spec_v0.2.md)):**  
Adopt **Target-Subpixel Phase-Coupled Tracing** paired with a **Two-Pass Visibility + Shading Split**:
- Fix an integer spatial scale factor $s = W_T / W_I = H_T / H_I \in \{1, 2, 3\}$ (e.g., $s=2$ for $540\text{p} \to 1080\text{p}$ or $s=3$ for $720\text{p} \to 2160\text{p}$).
- At frame $t$, each internal pixel $(u, v)$ traces full multi-bounce paths **exclusively through one deterministic active target sub-pixel** $(x_T, y_T) = (s u + \delta_x(t), s v + \delta_y(t))$, where $(\delta_x(t), \delta_y(t))$ cycles through an $s \times s$ low-discrepancy permutation (`frame_index % s^2`).
- Philox-4x32-10 is keyed strictly by **target-resolution coordinates `(x_T, y_T)`**, restoring exact 1-to-1 sample prefix coupling: $L_{\text{low}}(u, v, t) \equiv L_{\text{low}}(x_T, y_T, t)$ is the exact prefix of $L_{\text{high}}(x_T, y_T, t)$.
- Target-resolution G-buffers and motion vectors are produced by a fast **0-bounce primary visibility pass** ($1\text{ ray/pixel}$ at $W_T \times H_T$, BVH traversal + surface attribute evaluation only, no shadow or bounce rays), which aligns the exact active sub-pixel jitter with Stage 2.

---

### 2. Summed Single-Buffer Radiance Cannot Be Demodulated or Warped by Dual Motion Vectors

**v0.1 Gap:**  
Section 2 recommends predicting in *"demodulated irradiance space (dividing out diffuse albedo prior to reconstruction, then re-multiplying)"*, while Section 3 stores a single combined `rgb_low` buffer alongside both `mv_backward` (surface motion) and `mv_virtual_spec` (reflected-ray motion). Across Scenes 1–3, this fails on three fundamental material classes:
1. **Conductors / Metals** (anodized aluminum juggling balls, steel ball bearings, brass seesaw/pendulum/gong, tilted mirrors): diffuse albedo $a_{\text{diff}} = 0$. Dividing `rgb_low` by `albedo_diff` yields division by zero / `Inf`/`NaN` or extreme noise amplification if clamped tiny without separating lobes.
2. **Dielectrics / Transmissive Glass & Acrylic** (Scene 1 clear acrylic balls $n \approx 1.49$, Scene 2 helical acrylic chute, Scene 3 polycarbonate baffles): `albedo_diff = 0`, and the outgoing pixel radiance originates from refracted background surfaces that follow neither `mv_backward` nor planar reflection motion.
3. **Mixed Glossy-Diffuse Surfaces** (lacquered wooden dominoes with printed pips in Scene 2, ceramic decals in Scene 1): a single summed `rgb_low` mixes crisp textured diffuse reflection (moving with `mv_backward`) and view-dependent specular highlights (moving with `mv_virtual_spec`). Dividing the specular highlight by diffuse pip albedo imprints false inverted pip patterns onto reflections, and warping a composite buffer smears either the texture or the reflection.

**v0.2 Resolution ([`spec_v0.2.md` §2.5 & §3.1](file:///home/antigravity/docs/spec_v0.2.md)):**  
Split radiance at the **first surface interaction** into two strictly additive HDR channels:
- `rgb_diff` ($L_{\text{diff}}$): paths whose primary interaction vertex selects the diffuse/subsurface BSDF lobe (or direct emission/diffuse NEE).
- `rgb_spec` ($L_{\text{spec}}$): paths whose primary interaction vertex selects a specular, glossy microfacet, conductor, or dielectric transmission/reflection lobe.
- By linearity of expectation, $L = L_{\text{diff}} + L_{\text{spec}}$ holds identically for both `L_low` and `L_high`.
- **Safe Exposure-Anchored Demodulation**:
  - `L_diff` is divided by $(a_{\text{diff}} + \epsilon_d)$ ($\epsilon_d = 0.04$), clamped softly for `sss_translucent` pixels.
  - `L_spec` on opaque surfaces is divided by $D_{\text{spec}} = \max(F_{\text{env}}(F_0, \alpha, \mathbf{n} \cdot \mathbf{v}), \epsilon_s)$ ($\epsilon_s = 0.04$), where $F_{\text{env}}$ is a pre-integrated directional albedo LUT, while transmissive pixels use $D_{\text{spec}} = 1.0$.
  - **Dual History Warping**: the neural reconstructor maintains independent diffuse and specular recurrent history streams, warping diffuse features with `mv_backward` and specular features with a confidence-weighted blend of `mv_virtual_spec` and `mv_backward`.

---

### 3. Stochastic Motion Blur (`shutter_open_ratio > 0`) Contradicts Single-Snapshot Stage 2 & Sharp G-Buffers

**v0.1 Gap:**  
Section 3's `frame_manifest.json` specifies `shutter_open_ratio: 0.5` and Scene 1 explicitly sweeps shutter duration from `0.0` to `0.75` frames. Yet Stage 2 in Section 2 lists *"World-state snapshot"* (singular) as its primary input, and Stage 3 extracts single-instant sharp G-buffers (`albedo_diff`, `depth_linear`). Two inconsistencies arise:
1. A ray tracer given a single world-state snapshot cannot integrate sub-frame rigid-body trajectories across the 4 physics sub-steps (`sim_dt_sec = 1/240 s`) spanning a `0.5–0.75` frame shutter window.
2. When a fast-moving patterned ceramic ball streaks across a matte cyclorama floor during a `0.5` frame shutter, `L_high` records a soft, motion-blurred composite across the background grid, whereas the single-instant `albedo_diff` buffer is razor-sharp at the instantaneous pose. Dividing blurred `L_high` by sharp background `albedo_diff` (or vice versa at the ball silhouette) and then remodulating produces severe bright/dark ringing halos around fast balls.

**v0.2 Resolution ([`spec_v0.2.md` §2.6](file:///home/antigravity/docs/spec_v0.2.md)):**  
- **5-Tick Sub-Step Pose Window**: Stage 2 receives the ring buffer of the 5 physics snapshots $[S_{4k-4}, S_{4k-3}, S_{4k-2}, S_{4k-1}, S_{4k}]$ covering the frame interval $[t_{k-1}, t_k]$ (4 sub-ticks per 60 Hz frame) plus `(Cam_prev, Cam_curr)`. For sample $i$, shutter time $\tau_i = t_k - (1 - u_{\text{shutter}}) \rho_{\text{shutter}} \Delta t_{\text{frame}}$ interpolates entity transforms via exact `LERP` (translation) and shortest-arc `SLERP` (rotation) across the bracketing physics sub-ticks.
- **Canonical G-Buffer Reference Time & Motion-Blur Footprint Gate**: Target-res G-buffers are evaluated at canonical reference time $\tau_{\text{ref}} = t_k - 0.5\,\rho_{\text{shutter}}\Delta t_{\text{frame}}$ (shutter midpoint when $\rho > 0$, or shutter close $t_k$ when $\rho = 0$). Whenever a pixel's swept screen-space motion magnitude $\|\mathbf{m}\|$ exceeds $1.5\text{ px}$ and $\rho_{\text{shutter}} > 0$, a scalar `motion_blur_footprint_gate` $\in [0, 1]$ smoothly relaxes demodulation/remodulation toward `1.0` across silhouette uncertainty bands (preventing high-contrast albedo halos on smeared edges).

---

### 4. Pause, Frame-Drop, and Timeline-Scrub Motion Vector Bug

**v0.1 Gap:**  
Section 2 notes that *"Runtime execution may drop frames if overloaded, but each rendered frame still binds to a discrete snapshot index so motion vectors remain exact"*, and Scene 2 Phase B supports *"pause/scrub/rewind the deterministic tick log"*. However, Section 3 also proposes embedding object velocities `(v_lin, v_ang)` without defining the invariant rule for computing `mv_backward` and `mv_forward`. If an implementer computes `mv_backward` from instantaneous physics velocity $\mathbf{v}_{\text{lin}} \Delta t_{\text{frame}}$ rather than discrete rendered poses, three failure modes occur:
- **Pause**: Ball velocity is non-zero in physics state while `curr_sim_tick == prev_rendered_sim_tick`, producing non-zero motion vectors over an identical image and smearing stationary edges.
- **Frame Drops**: When runtime drops 1 frame, the snapshot gap doubles from 4 sub-ticks to 8 sub-ticks; instantaneous velocity produces $0.5\times$ under-warped motion vectors.
- **Scrub / Rewind**: Jumping backward in the tick log creates arbitrary non-linear pose deltas that instantaneous velocity cannot represent.

**v0.2 Resolution ([`spec_v0.2.md` §3.2](file:///home/antigravity/docs/spec_v0.2.md)):**  
Enforce the **Strict Rendered Pose-Pair Motion Rule**: `mv_backward` is computed *exclusively* by projecting each primary hit point's object-local vertex $\mathbf{p}_{\text{local}}$ through the exact prior rendered entity transform $T_{\text{entity}}(S_{\text{prev}})$ and un-jittered prior camera matrix $P_{\text{prev}} V_{\text{prev}}$, subtracting the un-jittered current pixel coordinate. `curr_sim_tick == prev_rendered_sim_tick` guarantees $\mathbf{m}_{\text{backward}} = \mathbf{0}$ (assuming stationary camera), while scrub/rewind jumps exceeding temporal displacement thresholds automatically raise `hard_cut_reset = true` or per-pixel `disocclusion_flags_mask`.

---

## Tier 2 — Missing Equations & Statistical / Loss Formulation Fixes

### 5. Omitted Prefix-Coupling Math & Additive Residual Firefly Pass-Through Trap

**v0.1 Gap:**  
Section 2's Key Architectural Decisions contains a missing blank equation block after *"predict either full irradiance or a variance-reduced residual:"*. More critically, training a naive additive residual network $\hat{L} = L_{\text{low}} + \hat{R}_\theta$ on 1–2 spp input creates a severe firefly trap: when a 1 spp caustic ray hits a bright area light, $L_{\text{low}}$ spikes to $50\times$ the true radiance. To predict the correct mean, $\hat{R}_\theta$ must output $-49\times$ exact negative fireflies—forcing the network to memorize high-amplitude cancellation spikes and causing residual fireflies to leak directly into the output.

**v0.2 Resolution ([`spec_v0.2.md` §2.3 & §4.2](file:///home/antigravity/docs/spec_v0.2.md)):**  
1. **Restore exact prefix-coupled equations**:
   $$L_{\text{low}} = \frac{1}{N_{\text{low}}} \sum_{i=0}^{N_{\text{low}}-1} f(\omega_i), \qquad L_{\text{high}} = \frac{N_{\text{low}}}{N_{\text{high}}} L_{\text{low}} + \left(1 - \frac{N_{\text{low}}}{N_{\text{high}}}\right) L_{\text{tail}}$$
   with exact prefix covariance $\operatorname{Cov}(L_{\text{low}}, L_{\text{high}}) = \sigma_f^2 / N_{\text{high}}$ and residual variance $\operatorname{Var}(L_{\text{low}} - L_{\text{high}}) = (1 - N_{\text{low}}/N_{\text{high}})\sigma_f^2 / N_{\text{low}}$.
2. **Confidence-Gated Shrinkage Residual**: Replace direct additive residual with per-channel learned input trust weight $\gamma_\theta \in [0, 1]^3$ in log-demodulated space:
   $$\hat{\tilde{L}}_{\text{pred}} = \gamma_\theta \odot \phi(\tilde{L}_{\text{low}}^{\uparrow}) + \Delta \tilde{L}_\theta, \qquad \phi(x) = \log(1 + x)$$
   allowing the network to smoothly suppress isolated 1-spp fireflies ($\gamma_\theta \to 0$) while trusting low-noise pixels ($\gamma_\theta \to 1$).
3. **Disjoint-Tail Training Option**: Expose $L_{\text{tail}}$ ($N_{\text{high}} - N_{\text{low}} \ge 512$) as an optional unbiased training target so extreme firefly spikes in $L_{\text{low}}$ do not correlate with the ground-truth label by $N_{\text{low}} / N_{\text{high}}$ (especially valuable at $N_{\text{low}}=2, N_{\text{high}}=512$, where correlation is non-negligible for 1000-nit caustics).

---

### 6. Temporal Consistency Loss Causes Moving Shadow & Caustic Ghosting

**v0.1 Gap:**  
Section 4 defines the temporal consistency loss as *"Warped-frame L1 error between predicted frame $t$ and forward/backward-warped prediction $t-1$, masked by `disocclusion_mask` and dynamic lighting event flags."* On a static floor receiving a fast-moving shadow from a juggling ball (Scene 1) or a sweeping refractive caustic under the helical acrylic chute (Scene 2), `disocclusion_mask = 0` (the floor itself did not disocclude) and no lamp toggled. Minimizing $\|\hat{L}_t - \mathcal{W}(\hat{L}_{t-1})\|_1$ actively penalizes the correct temporal evolution of moving shadows and caustics, training the network to produce trailing ghost shadows.

**v0.2 Resolution ([`spec_v0.2.md` §4.2](file:///home/antigravity/docs/spec_v0.2.md)):**  
Replace absolute warped difference with **Ground-Truth Temporal Derivative Matching**:
$$\mathcal{L}_{\text{temp}} = \left\| M_{\text{valid}} \odot \Big( \big(\phi(\hat{L}_t) - \mathcal{W}(\phi(\hat{L}_{t-1}))\big) - \big(\phi(L_{\text{ref}, t}) - \mathcal{W}(\phi(L_{\text{ref}, t-1}))\big) \Big) \right\|_1$$
Because both the prediction and the high-spp reference share identical motion vectors $\mathcal{W}$, any physically accurate moving shadow or caustic produces zero penalty when the prediction matches the reference's temporal change, while pure Monte Carlo flicker is strongly penalized.

---

### 7. Curved-Reflector Virtual Specular Motion Breakdown & `FP16` MV Quantization

**v0.1 Gap:**  
1. Section 3 computes `mv_virtual_spec` *"from the first specular bounce hit point"*. Reprojecting the reflected hit point at total path length $t_1 + t_2$ assumes a **planar** mirror. On Scene 1's convex $4–6\text{ cm}$ brushed aluminum juggling spheres (surface curvature $\kappa = 1/R \approx 16.7–25\text{ m}^{-1}$), the virtual image shrinks toward the sphere's focal plane at $R/2$; planar reprojection places the virtual point far behind the sphere, causing `mv_virtual_spec` to overshoot wildly as the ball translates or rotates.
2. Section 3 specifies `mv_backward / mv_forward` in **`FP16` screen-space pixel deltas**. At 1080p–4K, `FP16` (10-bit significand) only has `1.0 px` ULP precision between $1024$ and $2048$, `0.5 px` between $512$ and $1024$, and `0.25 px` between $256$ and $512$. During Scene 1/3 rapid camera whips (easily 300–600 px/frame at 4K), `FP16` delta quantization causes sub-pixel shimmering on static grid lines and domino edges.

**v0.2 Resolution ([`spec_v0.2.md` §3.1 & §3.2](file:///home/antigravity/docs/spec_v0.2.md)):**  
- Upgrade `mv_backward` and `mv_forward` to **`FP32` (`RG32F`, un-jittered target-pixel delta)**.
- Compute `mv_virtual_spec` using the **curvature-adjusted paraxial virtual image distance** along the reflection ray $\hat{\mathbf{r}}$:
  $$d_{\text{virt}} = t_1 + \frac{t_2}{1 + \frac{2 t_2 \kappa_{\text{eff}}}{\cos\theta_i}}$$
  where $\kappa_{\text{eff}}$ is the local surface curvature along the plane of incidence ($\kappa = 1/R$ for spheres/cylinders, $0$ for planes) and $t_2$ is the specular bounce hit distance, paired with an explicit `mv_spec_confidence` scalar that decays smoothly with roughness $\alpha$ and grazing angle $(1 - \cos\theta_i)$.

---

### 8. Missing Russian Roulette Coupling & Acrylic Chute TIR Bias Hazard

**v0.1 Gap:**  
Section 1 mentions *"Russian roulette cutoff tuned for low residual bias"* without specifying the exact survival schedule or requiring identical termination logic between `L_low` and `L_high`. If `L_low` uses aggressive termination ($p_{\text{rr}}$ uncapped or starting at bounce 1) while `L_high` uses conservative termination—or if standard albedo-based RR kills paths early inside Scene 2's clear helical acrylic chute ($n = 1.49$, where throughput remains near $1.0$ across 6–10 total-internal-reflection bounces)—either $\mathbb{E}[L_{\text{low}}] \neq \mathbb{E}[L_{\text{high}}]$ or extreme variance spikes appear in `L_low`.

**v0.2 Resolution ([`spec_v0.2.md` §2.4](file:///home/antigravity/docs/spec_v0.2.md)):**  
Mandate **identical `max_bounces = 12`, `rr_start_bounce = 2`, and roughness/transmissive-aware RR survival probability** across both `L_low` and `L_high`:
- Standard rough/diffuse interactions: $p_{\text{rr}} = \operatorname{clamp}(\max(\beta_R, \beta_G, \beta_B), 0.05, 0.95)$.
- Low-roughness specular ($\alpha < 0.15$) or dielectric transmission/TIR bounces (`bounce < 10`): floor $p_{\text{rr}} \ge 0.95$ so acrylic/glass paths preserve unbiased multi-bounce caustics without stalling diffuse path termination.

---

## Tier 3 — Determinism, Storage Math & Systems Corrections (Rust + PyTorch)

### 9. Per-Frame Storage Underestimate ($2.5\times–4\times$) & Patch-Shard I/O Bottleneck

**v0.1 Gap:**  
Section 6 estimates *"25–60 MB uncompressed (typically ~6–15 MB compressed)"* per 1080p frame pair, implying 0.6–1.5 TB for 100k frames. Exact byte accounting at $1920 \times 1080 = 2,073,600$ pixels proves this is off by $2.5\times–4\times$:

| Buffer (v0.1 Target Res) | Channels × Precision | Bytes/px | Raw 1080p Size |
|---|---|---:|---:|
| `L_high` (target res) + `rgb_low` (540p = 0.25× px) | 3×FP16 + 0.25×(3×FP16) | 6 + 1.5 | 15.55 MB |
| `albedo_diff` + `spec_f0` | 3×FP16 + 3×FP16 | 12 | 24.88 MB |
| `normal_rough` | 4×FP16 | 8 | 16.59 MB |
| `depth_linear` + depth deriv | 2×FP32 (or FP32+FP16) | 6–8 | 12.44–16.59 MB |
| `material_instance_id` | 1×Uint32 | 4 | 8.29 MB |
| `mv_backward` + `mv_forward` + `mv_virtual_spec` | 3 × (2×FP16) | 12 | 24.88 MB |
| `disocclusion_mask` + `transmissive_flags` | Uint8 + Uint8 | 2 | 4.15 MB |
| **v0.1 Actual Raw Total** | | **~52.5–54.5 B/px** | **~108.8–115.4 MB/frame** |

At **~115 MB/frame raw** (and **155.52 MB/frame** raw offline / **114.05 MB/frame** online in v0.2 with split-lobe `L_diff`/`L_spec` and `FP32` MVs), 100,000 full 1080p frames consume **~15.6 TB raw / ~3.6–4.3 TB compressed**. Worse, Section 6 recommends training on $256\times 256$ crops: reading compressed 1080p frames in PyTorch only to discard ~97% of decoded pixels saturates NVMe bandwidth and CPU decompression.

**v0.2 Resolution ([`spec_v0.2.md` §6.1](file:///home/antigravity/docs/spec_v0.2.md)):**  
Adopt a **Two-Tier Rust Shard Packaging Architecture** using byte-shuffled `zstd` (level 3) inside chunked binary containers:
- **Tier A — Training Halo-Patch Shards**: Pre-extract synchronized 16-frame sequences of **$320 \times 320$ halo patches** ($256 \times 256$ inner loss region + $32\text{ px}$ border halo so motion warping at 16-frame clip edges stays in-bounds). Each $320 \times 320$ patch-frame takes `7.68 MB` raw / **~2.1 MB compressed**—**100,000 patch-frames fit in ~210 GB** with zero wasted decompression bandwidth in PyTorch `DataLoader`s.
- **Tier B — Full-Resolution Evaluation & Playtrace Archives**: Store full $1920 \times 1080$ sequences (`~36–43 MB/frame` compressed) selectively for Scene 1–3 benchmark clips, ablation tests, and Phase B human playtrace replay buffers (`~180–215 GB` per 5,000 full frames).

---

### 10. Gather Path Tracing Determinism Clarification & Rust IEEE-754 Contract

**v0.1 Gap:**  
Section 1 notes *"exact cross-GPU bitwise parity usually requires software or constrained integer/fixed-point accumulation because parallel floating-point atomic adds are non-associative."* While true for light-tracing / splatting pipelines, **unidirectional gather path tracing** (`for sample_idx in 0..N_spp`) accumulates radiance **sequentially in per-pixel registers**, performing zero cross-thread floating-point `atomicAdd` operations. Conversely, the real cross-platform pitfalls in a Rust + PyTorch codebase are hardware FMA contraction (`mul_add` vs. separate `mul + add`), platform-dependent `std::f32` transcendental `libm` implementations, and non-deterministic BVH build tie-breaking.

**v0.2 Resolution ([`spec_v0.2.md` §1.3 & §7](file:///home/antigravity/docs/spec_v0.2.md)):**  
Define a clean **Two-Tier Determinism Contract**:
- **Tier 1 (0-ULP Bitwise Parity in Rust CPU Core)**: Guaranteed across thread counts (`1..N` threads in `rayon`) and across x86_64/ARM64 by using pure-Rust deterministic `libm` transcendentals, forbidding implicit FMA contraction, enforcing lexicographic `(EntityId, PrimId)` BVH intersection tie-breaking, and computing physics in sorted-ID sequential order.
- **Tier 2 (GPU Compute Parity)**: Identical GPU/driver runs achieve exact bitwise parity via per-pixel sequential gather accumulation; CPU vs. GPU parity is bounded within tight IEEE-754 tolerances and verified by statistical unbiasedness checks.

---

### 11. `INT8` Quantization Hazard on Recurrent Latent States

**v0.1 Gap:**  
Section 4 lists *"Quantized/compiled inference weights (FP16/INT8/TensorRT-class)"* globally without separating network layers. Aggressive `INT8` post-training quantization on a **recurrent** denoiser's hidden state or input/output stems creates persistent fixed-point quantization rounding traps: static cyclorama pixels in Scene 1 lock into visible luminance banding or 2-frame limit-cycle shimmer.

**v0.2 Resolution ([`spec_v0.2.md` §4.4](file:///home/antigravity/docs/spec_v0.2.md)):**  
Keep the input stem, skip projections, recurrent hidden state buffers (`h_{t-1} -> h_t`), and final synthesis heads strictly in **`FP16`**; restrict optional `INT8` **Quantization-Aware Training (QAT)** solely to interior bottleneck encoder/decoder convolutions, gated by passing the `≤ 1.5%` tile-wise bias and tLPIPS gates.

---

## Tier 4 — Schema, SSS, Fallback & Evaluation Matrix Completeness

### 12. Consolidated Schema, `fallback_mask`, SSS, and Evaluation Gaps

1. **Missing `frame_manifest.json` Fields**: v0.1 omits `internal_res`, `target_res`, `upscale_factor`, `subpixel_phase_xy`, `prev_sim_tick` (needed to detect frame drops vs. pauses), full camera projection/depth range (`view_proj`, `prev_view_proj`, `near_z`, `far_z`), `exposure_ev100` / `exposure_scale` (needed for stable demodulation across shutter flips), light `color_rgb`, `prev_effective_flux`, and `flux_delta_ratio`, and uses a single boolean `history_reset` that conflates hard camera cuts (geometry + lighting invalid) with shutter gate flips (geometry valid, lighting invalid).  
   - **v0.2 fix**: Upgrade to `schema_version: "0.2"` separating `hard_cut_reset` (bool) from continuous `illumination_step_score` $\in [0, 1]$, driving a learned temporal forget gate so geometry anti-aliasing survives Scene 2's optical shutter flip without stale indirect lighting lag.
2. **Orphaned `fallback_mask`**: Stage 5 lists `fallback mask` as an output, but neither Section 4 nor Section 6 defines when it triggers or what the fallback output is.  
   - **v0.2 fix**: Specify exact runtime trigger criteria (`motion > 20%` frame width, NaN/Inf detection, or network `fallback_confidence < tau_fb`) and a deterministic 3-tap target-resolution **edge-stopping À-Trous spatial filter** over demodulated `rgb_low` as the safe fallback path.
3. **Scene 1 Silicone Subsurface Scattering (SSS)**: v0.1 lists *"matte silicone with subtle subsurface scattering"* alongside *"dividing out diffuse albedo"*, yet random-walk volumetric SSS is omitted from path-tracer scope and breaks crisp albedo remodulation.  
   - **v0.2 fix**: Model Scene 1 silicone via fast dual-lobe **wrap-diffuse / thin-slab pseudo-SSS** flagged by `sss_translucent` in `material_entity_id` flags, relaxing diffuse albedo modulation sharpness on tagged surfaces while leaving volumetric heterogeneous media explicitly out of scope for v0.2.
4. **Missing Quantitative Bias & Coupling Verification Metrics**: Section 6 evaluates perceptual/temporal error (`HDR-FLIP`, `LPIPS`, `tOF`) and runtime latency, but lacks a direct **radiometric bias metric** and an **automated prefix-coupling parity/unbiasedness test**.  
   - **v0.2 fix**: Add **Tile-Wise Signed Radiometric Bias (`≤ 1.5%`)**, **0-ULP Prefix Snapshot Parity** ($L_{\text{low}}$ generated online equals offline prefix snapshot bit-for-bit), and a **Welch/Z-Score Prefix Unbiasedness Test** ($|Z| < 3.0$ across independent seeds).
