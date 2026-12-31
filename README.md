# gpu3d

Use when a Blood program on macOS wants **Metal-backed 3D rendering without a
window framework**: offscreen render targets (RGBA8 sRGB or HDR RGBA16F, 1× or
4× MSAA with resolve and optional readable depth), additive/lit point clouds
(per-draw model transform and optional cylindrical differential spin for
animated point patterns without re-uploading), lit textured meshes (with alpha-tested cutout + alpha-to-coverage and double-sided material for
foliage/cards, mipmapped + anisotropic textures, and the v0.12.0 material model v2: normal maps,
GGX specular, analytic sky environment reflection, metallic and foliage translucency; v0.13.0: ORM maps,
2D six-face environment reflections, detail overlay, aerial perspective, wind sway, backlight floor and
full-res contact-shadow AO; v0.13.1: detail-texture normal-perturbation mode;
v0.14.0: SSR scene-post pass, detail layer B + parallax, foliage
ORM-alpha transmission + wind flutter/normal rotation, shadow cutout LOD
clamp; v0.15.0: 256² env face-set default + deferred capture state + O(1)
per-face box blur, depth-aware bilateral full-res SSR upsample + normalised
Fresnel weight + `Ssr.mode` (`Add` / `ReplaceEnv`), `ShadowConfig.softness`,
post-ACES `PostSettings.look` grade (`Look`), `CustomShader` texture bindings
+ appended uniform block; v0.16.0: one-command-buffer `FrameBatch` +
`PassTimings` stage-boundary timestamps, irradiance probe atlas (`ProbeAtlas`,
texture slot 10, 192-float uniform tail), sky-sampled `Aerial`, `RtScene`
multi-geometry BLAS capability in a separate RT MSL library,
`MeshOpts.alpha_from_orm` discard; v0.17.0: `MeshOpts.depth_write` + cached
LessEqual/no-write depth state, `MeshOpts.pane_sheen` (Fresnel env reflection
x ORM-alpha pane mask, params in `mat_params8.zw`, 0.80 headroom guard), point
sprite size clamp + non-finite sanitiser (KI-71), `ShadowConfig` extent
helpers 280 -> 560 m; v0.18.0: 1× depth-only target + working
`DepthFunc.EqualNoWrite` front-most gate, ray-hit material sampling
(`RtMaterial`/`UvMap`, material-array texels, `rt_scene_hits` + `rt_trace`,
shadow/probe/roughness-cone shading), deferred release queue
(`retire_*`), linear-HDR `process_downsample` Box2x2/Lanczos2 for SSAA);
v0.19.0: opt-in MRT **velocity** (`TargetOpts.velocity`, RG16F attachment,
per-vertex previous-VP/previous-wind velocity, jitter subtraction, 4× MSAA
resolve, packed uniform block), **TAA v3 plumbing** (`Taa`/`TaaCam`,
`PostChain.process_taa` with velocity reprojection + depth sky fallback,
neighbourhood clip, Catmull-Rom history, reset rules; display-only
`process_sharpen`), and the **planar reflection hook**
(`MeshOpts.planar_reflect` extra-flag bit 32768, `GpuContext.set_planar`,
`oblique_clip` Lengyel near-plane); v0.20.0: offline compile — classic
`MTLBinaryArchive` pipeline cache (`archive_enable`/`archive_save`/
`archive_info`, `G3D_SHADER_CACHE_DIR` auto-cache) and async RT MSL prewarm
(`rt_warm_begin`/`rt_warm_poll`); v0.21.0: MetalFX
Spatial/Temporal upscaler wrappers (`metalfx_target`, `process_metalfx_spatial`,
`process_metalfx_temporal`, `metalfx_*_supported`, `TemporalOpts`); v0.22.0:
tier-2 argument-buffer bindless texture/sampler table (`bindless_init`/
`bindless_set_texture`, `MeshOpts.bindless_textures`/`bindless_slot`),
`MTLTextureViewPool` wrapper, and 512² RT material slices
(`RtMaterialOpts`, `rt_scene_hits_opts`); instanced
mesh draws with per-instance tint/mirroring, affine
textured quads (normal or screen blend), HDR post-processing (UnrealBloom
pyramid + exposure + three-r160 ACES into a Srgba8 output), screen-space
ambient occlusion from a depth pre-pass (half-res hemisphere AO + bilateral
blur, sampled by lit meshes for ambient/hemisphere only; optional full-res
contact-shadow mode), runtime-compiled
custom fullscreen MSL shaders, pixel readback to PNG, and an optional bridge
that presents a target's texture inside a `pkg/ui` window.

Status: **v0.37.0** (pre-1.0, API may change). Blood 0.0.19, macOS arm64.
One ObjC/Metal bridge (`src/gpu3d_metal.m`, compiled by Blood FFI, ARC) behind
Blood handles; pure camera/packing/transform math lives in separate,
service-free modules.

v0.37.0 adds the **Wave 17 P5 T5.3 generic streak-trail + box-instance CPU builders** (`src/streak.blood`; purely additive — no existing code path touched, every pinned hash unchanged):
- **Instanced box / car records.** `instance_batch_add_box(mut b, cx, cy, cz, sx, sy, sz, yaw_rad, tint)` and `instance_batch_add_car(mut b, x, z, y0, length_m, width_m, height_m, heading_rad, tint)` append exactly one 20-float `INSTANCE_FLOATS` record (column-major `Translate * RotY * Scale`, linear tint RGB, `uv_flip = false`) to an `instance_batch_new()` builder, so the existing `GpuContext.instance_batch` + `draw_mesh_instanced` path carries boxes/cars without new GPU state. The angle is an XZ-plane yaw: local `+X` → `(cos a, 0, sin a)` (`heading 0 = +X`, `π/2` = `+Z`, i.e. `atan2(dz, dx)`), implemented as `geom.Mat4.rotation_y(-a)`. The car body is centered at `y0 + height_m / 2`.
- **Streak ribbon quads.** `StreakMesh { positions, normals, uvs, indices, tris }` + `streak_ribbon(pts_xz, widths_m, y_m)` build a flat ribbon along a newest-first polyline: `2n` vertices, `u = i / (n - 1)` (0 newest → 1 oldest), `v = 0/1` across, every vertex at `y = y_m`, every normal `(0, 1, 0)`, quads wound so every triangle normal is `+Y`. Widths are per sample (`widths_m[i]`, clamped `>= 0`; a shorter array falls back to its last value); coincident consecutive samples emit no zero-area triangles; `n < 2` or zero total length returns `streak_mesh_empty()` (`tris == 0`) instead of trapping. Plus `streak_mesh_empty()` and `streak_build_checked(...) -> Option<StreakMesh>`. Upload with `pack_mesh` + `GpuContext.mesh`, draw with `blend_alpha`, `emissive`, `depth_write = false`.
- Verification: `tests/streak_tests.blood` (15, pure CPU, no GPU): box record shape (20/40 floats, `instance_data_valid`), yaw-0 translation/scale/affine lanes, a hand-computed 90° yaw matrix `[0,0,2,0, 0,1,0,0, -3,0,0,0, 10,-1,4,1]` with local `+X` → `+Z`, car center `y0 + h/2` and heading-90° length/width axes; ribbon 2 samples → 4 verts / 2 tris, 3 samples → 6 verts / 4 tris, `u` 0 → 0.5 → 1 monotone, `v` exactly 0/1, all `y == y_m`, all normals `(0, 1, 0)`, all 6 triangle normals `+Y`, left-right span = `widths_m[i]` ±1e-3 on a straight east-west polyline, widths fallback + negative clamp, coincident samples → 4 tris and no zero-area triangle, empty/single/odd/zero-length → `tris == 0` with empty arrays, determinism (byte-equal buffers), `streak_build_checked` `.Some`/`.None`, and `pack_mesh` interleave 8 floats per vertex. No new bench row (pure CPU builders, no GPU path).

v0.35.0 fixes the **planar mirror math** (every default path untouched → byte-identical to v0.34.0; all 225 prior tests and pinned hashes green; 232 tests):
- **Correct oblique near-plane row (`oblique_clip`).** The Metal clip row is now `plane · (1 / M)` where `M` is the largest `(plane·v) / w` over the four far-plane clip corners `(±1, ±1, 1, 1)` (view-space points `inverse(proj) · corner`, `w = row3·v`), with the plane first oriented so its kept half-space is the side **away from the view-space eye** (`plane[3] > 0` is negated; `plane·v > 0` kept, origin `<= 0`). `z_ndc = (plane·v) / (M · w)` is `0` on the clip plane, `1` at the farthest far-plane corner, and in `[0, 1]` over the whole visible frustum for any eye-to-plane distance (0.5–50 m tested) and far (1000 m tested), monotone along each view ray. The v0.33.0 Lengyel form `row2 = plane · 2 / dot(plane, q)` sampled a single far corner `q = inverse(proj) · (sign(a), sign(b), 1, 1)`: on an oblique plane that corner is not the extreme, so `dot(plane, q)` could be small (huge `z_ndc`, so everything beyond ~2× the eye-to-plane distance was clipped) or of the wrong sign (wrong half-space kept); both broke the planar mirror pass.
- **`plane_in_view` sign fixed.** The view-space plane is oriented with the **kept half-space positive**: the view-space eye (origin) is on the clipped side `c[3] <= 0`, world geometry on the main camera's side of the mirror (the reflected world) evaluates `> 0`, and geometry below/behind the mirror evaluates `< 0`. v0.33.0 flipped the sign the other way (view-space eye positive).
- **`Camera.mirrored` / `Camera.mirror_matrix` keep their shape:** `view = look_at · mirror_matrix(plane)` (det −1, screen-aligned reflected image), `projection = oblique_clip(perspective, plane_in_view(view, plane))`, and `set_reflect_pass(true)` still flips front-face winding for the mirrored pass. With the fixed row and sign the mirror camera renders the reflected world: a world point `p` on the eye side projects to exactly the plain-camera pixel of its reflection `M·p` (0 px error at 640×480), geometry below/behind the mirror is clipped, and the `PlanarRefl { plane: .Some, epsilon_m }` fragment gate works unchanged with `vp_mirror = Camera.view_projection(Camera.mirrored(cam, plane), aspect)` (`.None` additive path byte-identical).
- Verification (`tests/wave35_tests.blood`, 7): reflected-projection identity over 146 visible points (max err 0.0 px; tilted plane 6/6 points, 0.0 px); `z_ndc` range sweep over eye-to-plane 0.5/1/2/5/10/20/50 m × far 1000 (1,225 samples, bad 0, range [0.0113, 0.9466]; pure oblique far 1.000 vs old Lengyel 2.000); clip quad counts above 92 / below 0 / both 92 px; reflected cube at the expected pixel (probe (51,50) rgb 1.0/0.20/0.10, uv err 0.0 px, mirror target mean luma 0.0619 vs clear 0.0207 = 2.98×, bright px 831, below cube 0 px, mean 0.0207); handedness det +1 / −1, `plane_in_view` eye −16.5 with 4/4 same-side positive and 4/4 opposite-side negative, `reflect_pass` mirror winding 0 → 12 px (control 18 px); planar gate env 0 / additive 0.03998 / gated 0.01999 / off-plane 0 / ε 0.5 0.01999 with the fixed `vp_mirror`, and a real mirror target sampling yellow at the gated receiver pixel (0.01999, 0.01999, 0.0) vs env blue 0.0079. Limits/KI: KI-119 (mirror clip / row fixed). No new bench row (default path and pixel shaders untouched; pure CPU camera math only — the caller's mirror pass becomes valid, its cost is unchanged).

v0.34.0 adds the **Wave 16 Phase L34 renderer-v2 data contracts** (every default path untouched → byte-identical to v0.33.0; all 214 prior tests and pinned hashes green — the two `wave12` slot-count expectations were updated 2 → 4 for the mandated `CUSTOM_SHADER_TEXTURE_SLOTS = 4`; 225 tests):
- **Deferred ambient `AoPass.compute_gb(pass, rt, cam, ao, gb: GbAoOpts)`** (`src/ao.blood`, separate lazy MSL module `kG3DGbAoSource`): half-res G-buffer AO from `rt.gb_normal()` + depth with an internal half-res history target and a full-res `Rgba16f` record (`r` = AO factor, `gba` = GI radiance) bound like `AoPass.compute` (`MeshOpts.ao` scales ambient + hemisphere only). **Tangent-plane occluder rule baked in**: a tap only counts when the depth surface `Q` satisfies `dot(Q - P, N) > AO_GB_TANGENT_BIAS_M = 0.02 m` and `|Q - P| < radius - bias_m` (the naive sphere rule darkened 26.5 % of res_street in the 0X1 spike; 12.5 → 2.1 DN). `GbAoOpts { ssgi, gi_intensity, radius_m, history }` (defaults `false, 0.22, 2.0, false`; `radius_m ∈ (0, 16]`). **Facade/glazing strength guard**: applied AO strength is `clamp(ao.strength · min(1, 2.0 / radius_m), 0, 1)` (`ao_gb_effective_strength` pure). `history = true` reprojects the half-res history through `rt`'s velocity attachment (`uv_prev = uv - velocity`, 3×3 clamp, current weight 0.30); `AoPass.reset_gb` clears it on cuts. Fails `.UnsupportedFormat` for non-G-buffer / non-`depth_readable` / `history` without velocity targets, `.BadInput` for invalid `ao`/`gb`, `.FrameState` before a completed frame.
- **`RenderTarget.gb_texture(which) -> Texture`**: wraps G-buffer attachment 0..4 (normal / rough / diffuse / specular / ray) or colour 0 (`5`); shares, never frees; `.BadInput` `> 5`, `.UnsupportedFormat` no G-buffer (`≤ 4`) or `depth_only` (`5`).
- **`RenderTarget.set_ao_texture(tex, strength, gi_k)` / `clear_ao_texture()`**: binds an external `Rgba16f` AO/GI record (`r` = AO, `g`/`b`/`a` = GI.r/GI.g/GI.b) for `MeshOpts.ao` draws (`strength ∈ [0, 1]`), replacing the `AoPass` result; `gi_k >= 0` is the GI weight. **`GpuContext.set_gi(Option<Texture>)`** binds a context-wide GI `.rgb` texture sampled in place of the record's GI on `MeshOpts.gi = true` draws; **`MeshOpts.gi`** (extra-flag 1048576) adds `GI · gi_k` to ambient + hemisphere only. GI is **inert** at `gi_k = 0` (byte-identical; SSGI is NO-GO for the 1.6.0 default). Custom-shader texture slots raised 2 → **4** (`CUSTOM_SHADER_TEXTURE_SLOTS = 4`: `texture(2)/(3)`, `sampler(2)/(3)`).
- **RT glass opt-in**: `RtReflect { tex, strength }`, `GpuContext.set_rt_reflect(Option<RtReflect>)`, `MeshOpts.rt_sample` (extra-flag 524288: screen-UV Fresnel-weighted add `rc · tint · (0.04 + 0.96·(1−N·V)⁵) · strength`). `MeshOpts.rt_reflect` (draw flag **4096**) draws with the separate RT-library fragment **`g3d_mesh_refl_fs`** (512² argument-buffer material slices from a `rt_scene_hits_opts(..., hi_res())` scene with the KL1 depth gate `|z_f − z_s| > 0.02 m`, one ray per front-most receiver fragment, analytic env miss); `GpuContext.rt_refl_begin(bias_m, cone_rad, max_m)` / `rt_refl_stats() -> [rays, hits, receiver_draws]`; `GpuContext.rt_blend(dst, src, hist, alpha, reset)` (bilinear upsample or temporal mix). **`RtAccumOpts.use_velocity` is honoured** (KI-111 closed): velocity wins when true + attachment available, `use_velocity = false` no longer silently takes the velocity path, and neither source → `.BadInput`. **RGBA8 slice-source prep**: `RtSliceSource`, `rt_slice_source_from_png`, `from_rgba8`, `from_bcn` / `from_bcn_bytes` (BC7 via `texbake.decode_bc7`; BC5/BC4 typed `.UnsupportedFormat`), `GpuContext.rt_slice_texture`.
- **TAA on velocity targets**: end-to-end library test on a single-sample combined gb+velocity target across 6 jittered pan frames + cut reset (cut output equals a fresh chain frame, max diff 0 DN) — the 0G3 spike's "dome-only/capture failure" was **not** reproducible in the library (`process_taa` on the combined target already worked, wave30); no gpu3d-side bug found.
- Verification: `tests/wave34_tests.blood` (11): AO corner min 0.51 / flat plane 1.0 / background 1.0, history pan-lag 2334 px (max 0.154), reset diff 0, tangent-rule + strength-guard pure checks, set_ao_texture AO ratio 0.5 + GI `gba` 0.5 + GI texture 1.0, set/clear/inert paths byte-equal, `rt_sample` Δ0.16 red, `rt_blend` reset 0.80 / mix 0.20+0.45, receiver rays = hits = 900, draws 1, `use_velocity` depth-vs-velocity 0.114 and both-true == velocity-only exactly, slice-source PNG == raw == BC7 trace twins identical, TAA 6 frames mean 191.3. Limits/KIs: KI-115 (AO G-buffer limits), KI-116 (AO/GI lane + channel contract, 4 custom slots), KI-117 (RT receiver limits), KI-118 (slice-source prep). No new bench scene.

v0.33.0 adds the **Wave 16 Phase 0 KL renderer-prelude fixes** (every default path untouched → byte-identical to v0.32.0, all 206 prior tests and pinned hashes unchanged; 214 tests):
- **Decal plane-clip fix (KI-W15-2).** The depth-equal decal fragment no longer reads `view_proj[2][2]`/`view_proj[3][2]` directly (correct only for a camera looking straight down −Z). It derives the effective projection row-2 from the bound matrices — `vp_r2 = row2(view_proj)`, `v_r2 = row2(view)`, `A = dot(vp_r2.xyz, v_r2.xyz)`, `B = vp_r2.w − A·v_r2.w`, `z_scene = −B/(depth + A)` — so the gate is correct for pitched/yawed cameras at ε 0.02 m / 50 m. Pure mirror: `decal_view_z(depth, view_proj, view) -> f64` (`src/draw.blood`). Decal draws are now also accepted on `velocity` and combined `gbuffer + velocity` targets through colour-only fragment variants (`g3d_mesh_decal_vel_fs`, `g3d_mesh_decal_gb_vel_fs`) whose extra attachments are declared with `MTLColorWriteMaskNone`: the receiving surface's velocity/G-buffer values are preserved, and the decal draw always runs with the velocity flag off (KI-113).
- **`RenderTarget.color_texture() -> Texture`** (KL2): wraps colour attachment 0 (the resolve texture on 4× MSAA) as a `Texture` that shares the attachment and never frees it; `.UnsupportedFormat` on a `depth_only` target, `.BadHandle` on a released target. Required by `PlanarRefl.tex` / G-buffer consumers.
- **Planar fragment gate + mirror-pass support (KL3).** `PlanarRefl { vp_mirror, tex, strength, plane: Option<[f32;4]>, epsilon_m }`: `plane = .None` keeps the v0.32 additive hook byte-identical; `plane = .Some` replaces the env term on fragments with `dot(N, n) > 0.6` and `|plane·wpos| < epsilon_m` (the restored 0P prototype semantics, weighted by the same Fresnel term). `GpuContext.set_reflect_pass(true/false)` flips the lit-mesh front-face winding for a mirrored pass; `Camera.mirrored(cam, plane)` renders the reflected world screen-aligned (`view = look_at · mirror_matrix(plane)`, projection oblique-clipped at the plane), with `Camera.mirror_matrix(plane)`, `mirror_plane_norm(plane)` and `plane_in_view(view, plane)` helpers. `Camera` gained a consumer-visible `mirror: Option<[f32;4]>` field (`Camera.new` sets `.None`).
- Verification: pitched/yawed camera (yaw 47°, 30° down, 50 m) coplanar decal passes, 2ε in front/behind discard, ε 0.5 passes, ungated control draws; decal on velocity/combined targets keeps the receiver's velocity and G-buffer bytes; `color_texture` round trip (124,170,203 → 124,170,203); planar gate (coplanar 0.01999 = env replacement, additive 0.03998, off-plane/60° keep env 0, ε 0.5 admits 0.3 m); mirror matrix involutive, `view(mirrored) = view · R`, plane maps to clip z 0; `set_reflect_pass` flips exactly one winding. Limits/KIs: KI-111 (`RtAccumOpts.use_velocity` no-op), KI-112 (MetalFX scaler history), KI-113 (decal on velocity/combined targets), KI-114 (planar gate limits). No new bench scene (defaults byte-identical; decal draw cost unchanged from v0.30 0.34 ms).

v0.32.0 adds the **Wave 15 Phase L3 shadow cascades + tone controls** (opt-in; every default path untouched → byte-identical to v0.31.0, all 203 prior tests and pinned hashes unchanged; 206 tests):
- **Two-cascade shadows**: `ShadowConfig.cascades: u64` (1 = default/exact v0.31, 2 = near + far, else `.BadInput`) and `cascade_split_m: f64` (near orthographic half-extent in metres, required finite `> 0` when `cascades = 2`). A 2-cascade map allocates a second `Depth32Float` map (+16 MiB at 2048²), exposed as `ShadowMap.near: Option<Texture>` (shared wrapper; wrapping needs `gpu3d_shadow_near_tex`), renders the same casters into both in one shadow pass (near with `diag(k, k, 1, 1)·light_view_proj`, `k = far_half_extent / cascade_split_m` from the VP row-0 norm), and the lit shader selects per receiver: inside the near footprint it samples the near map, outside the far map, **blended over a 5 % band at the near border** (`mix(far, near, clamp(min(near_uv, 1-near_uv)/0.05))`). `ShadowMap.gpu_ms` sums both passes. The near map is not consumed by the half-res AO/SSGI pass.
- **`ToneCurve { AcesR160, Agx }`** on `PostSettings` (default `.AcesR160`, byte-identical): `.Agx` replaces the ACES block with a log2/tanh base s-curve around middle grey 0.18 (`0.5 + 0.5·tanh(0.55·log2(x/0.18))`, 0.98 display ceiling, back to linear display before the Look grade). Monotone, never 255 DN on finite input, no crush; a minimal fit, not the full AgX pipeline.
- **`ToneLook { toe_lift, highlight_desat, saturation }`** + `ToneLook.identity()` on `PostSettings.tone_look` (default `.None`): display-space shadow toe lift `+= toe_lift·(1−luma)²`, highlight desaturation `mix(rgb, luma, highlight_desat·smoothstep(0.5, 1, luma))`, saturation `mix(luma, rgb, saturation)`; applied after the tone curve and before `Look`. `Some(ToneLook.identity())` is bit-identical to `.None` in the ramp test.
- Composite uniform block grew 16 → 24 floats (lanes 0–15 unchanged; 7 = curve, 14 = look on, 15/16/17 = toe/highlight-desat/saturation) and the three post FFI calls append `tone: [f32]` (8 floats).
- Verification: cascade selection (inside near == near-only map, outside == far-only map, maps differ by 16 px around the caster, shadow DN 137), config validation (`cascades = 3` / `split = 0` → `.BadInput`), ACES default byte-identical (`aces_identical=1`), AgX ramp monotone 16 → 243 DN, `Some(identity)` == `.None` (max diff 0), look max diff 54 DN. KIs: KI-108 (AgX fit), KI-109 (cascade selection/blend/limits), KI-110 (ToneLook ordering). No new bench row (shadow cost is the +1 depth pass; measured in the app pass).

v0.31.0 adds the **Wave 15 Phase L2 compressed-texture pipeline** (opt-in; every default path untouched → byte-identical to v0.30.0, all 199 prior tests and pinned hashes unchanged; 203 tests):
- **`TexFormat { Rgba8, Bc7, Bc5, Bc4 }`** (`src/buffers.blood`): `TextureOpts.format` (default `.Rgba8`; the RGBA8 upload paths reject a compressed format `.BadInput`), and `Texture` gains `format`, `block_bytes` (16 BC7/BC5, 8 BC4) and `level_bytes` (sum over stored levels; `Texture.bytes(tex)` returns it). Pure helpers `texture_level_bytes(w, h, format, level)` and `tex_format_block_bytes(format)`. This is a **consumer-visible struct-literal change** (every `Texture { … }` literal must add the three fields).
- **`.bcn` container** (`src/bcn.blood`, pure): `BcnImage { w, h, format, srgb, wrap, levels, data }`, `BcnLevel { w, h, offset, size }`, `bcn_parse(bytes)` / `bcn_build(img)` with typed `BcnError` (magic, format, size, truncation, level layout) and magic `BCN1`, format codes 1 BC7 / 2 BC5 / 3 BC4, little-endian header + per-level table + block-padded payload (partial trailing block allowed, exact mip-chain dimensions enforced). Helpers `bcn_level_size`, `bcn_level_count`, `bcn_chain_bytes`, `bcn_level_dim`.
- **`GpuContext.texture_from_bcn(img, opts)`**: uploads `BC7_RGBAUnorm(_sRGB)` / `BC5_RGUnorm` / `BC4_RUnorm` with **one `replaceRegion` per pre-baked level** (`bytesPerRow = ceil(w/4)·block_bytes`), no `generateMipmaps`; the sampler follows `opts.mip` (`.None`/`.Linear`/`.Aniso4/8`) and `opts.wrap`; sRGB only for BC7. Bindless accepts BCn (fixed-bind and bindless BC7 draws are byte-identical). RT material slices reject a BCn source with typed `.UnsupportedFormat` (no GPU BC7 decode in v0.31 — Wave 16 item).
- **`MeshOpts.normal_xy_only`** (extra-flag 262144, default off): the lit shader reconstructs `nz = sqrt(max(0, 1 − nx² − ny²))` from a BC5 normal map's XY before `normal_strength`; the default path keeps the stored z (byte-identical). Available for the Wave 16 A/B, unused by Wave 15 content.
- Verification: BC7/BC5/BC4 solid-block textures render **PSNR 99.0 dB / max diff 0** against their RGBA8 twins (BC7 mode-6 solid block, BC4 `r0 = r1` blocks); container round trip 107 B / deterministic; bindless BCn max diff 0; RT slice `.UnsupportedFormat`; `normal_xy_only` on-vs-off 0 → 192 DN under a +Z sun. Limits/KIs: KI-105 (BCn format limits), KI-106 (RT slices), KI-107 (`normal_xy_only` semantics). No bench row (upload-only feature; first-frame delta is measured in the app pass).

v0.30.0 adds the **Wave 15 Phase L1 renderer-v2 foundation** (opt-in; every default path is untouched → byte-identical to v0.29.0, all 194 prior tests and pinned hashes unchanged; 199 tests):
- **Single-pass G-buffer + velocity target**: `TargetOpts { gbuffer: true, velocity: true }` is allowed at 1× (was `.BadInput`) — the five G-buffer-lite attachments stay at `colorAttachments[1..5]` and the `RG16F` velocity moves to **`colorAttachments[6]`**. Lit/instanced draws into it use the new `g3d_mesh_gb_vel_fs` fragment (separate base+velocity MSL module) writing the same G-buffer values and the per-vertex velocity in one pass. New accessors: `RenderTarget.mrt_bytes()` (`velocity_bytes + gb_bytes`, `w*h*44`), `RenderTarget.gb_with_velocity()`, `RenderTarget.velocity_texture() -> Texture`, `RenderTarget.depth_texture() -> Texture`. `RenderTarget.readback_velocity` / `readback_gb(0..4)` work unchanged; memory 45 MiB @1280×880 (40 G-buffer + 4.3 velocity).
- **Consumers accept the combined target**: `process_metalfx_temporal_denoised(color, depth, motion, gbuffer, spec_hit_distance, …)` runs with all of them on the same combined target (KI-96 relaxation: motion need not be a separate target); `process_rt_accumulate(use_velocity = true)` reads the combined velocity (already generic — now tested); `process_taa` output on a combined target is **byte-identical** to the separate velocity path on a static frame (tested, 12,288 bytes equal).
- **Depth-equal decal draw** (`MeshOpts.decal_depth_equal`, extra-flag 131072 / draw flag 2048): the decal fragment (`g3d_mesh_decal_fs`, separate MSL module) samples a bound 1× scene-depth texture at its screen position, reconstructs the scene view-space z from the effective projection row (`A = dot(VP_row2.xyz, V_row2.xyz)`, `B = VP_row2.w − A·V_row2.w`, `z = -B/(depth+A)` — **v0.33.0 fix**; v0.30 used `VP[2][2]`/`VP[3][2]` directly and was correct only for a camera looking straight down −Z, KI-W15-2) and **discards** when `|z_frag − z_scene| > ε` metres, so a marking decal coplanar within ε draws while one 2·ε behind is rejected; depth compare stays `less_equal` with no depth write (works on 4× MSAA colour targets where hardware `Equal` is unreliable — 0R3). `GpuContext.set_decal_depth(tex, ε_m)` / `clear_decal_depth()` / `decal_depth_on()`; `ε = 0` = exact match only; the decal depth comes from `RenderTarget.depth_texture()` of a `depth_only` prepass. **v0.33.0:** also accepted on `velocity` and combined `gbuffer+velocity` targets (colour-only variants, extra attachments write-masked off — KI-113) and mirrored by the pure `decal_view_z(depth, view_proj, view)`.
- **Bindless G-buffer variant deferred** (plan cut item): tier-2 bindless draws still fall back to the fixed albedo pipeline on a G-buffer target and are rejected on a combined target (KI-104).
- Bench (load 78, host shared, min/avg of 5 frames @1280×880, 6 draws): plain 0.78 / 1.24 ms, G-buffer-only 1.35 / 3.32 ms, **G-buffer+velocity 1.55 / 2.42 ms (+0.20 ms vs G-buffer-only, +0.77 vs plain)**, depth-equal decal pass 0.34 ms. Limits/KIs: KI-102 (combined-target limits), KI-103 (decal ε semantics), KI-104 (bindless GB status). Release bench test passes standalone under load 78 with a raised per-case timeout.

v0.29.0 adds the **Wave 15 batch 4 A9 MTLTensor data path** (`src/tensor.blood`) (research-grade, opt-in; no classic path is touched → byte-identical to v0.28.0, all 192 prior tests and pinned hashes unchanged; 194 tests):
- **`Tensor2d` wrapper** over `MTLTensor` + `MTLTensorDescriptor`: `ctx.tensor_supported()` (Metal 4 family; true on this M4), `ctx.tensor2d(w, h, .F32 | .F16)` (2-D, default row-major strides `{1, w}`, `MTLTensorUsageCompute`, shared storage), `info()` → `TensorInfo { w, h, rank 2, elem_bytes 4/2, kind, supported }`, `write(bytes)` / `read() -> Vec<u8>` (`replaceSliceOrigin:sliceDimensions:withBytes:strides:` / `getBytes:strides:fromSliceOrigin:sliceDimensions:` — CPU memcpy, no blit), `release()`. f32 and f16 host round trips are byte-exact; typed errors for a length mismatch, zero/oversize dims and stale handles.
- **MSL `tensor<>` kernel proof**: `Mtl4Cmd.blur_tensor3x3(src, dst)` compiles the MSL 4.0 kernel `g3d_tensor_blur3x3(tensor<device float, dextents<int,2>> tin [[buffer(0)]], tensor<device float, dextents<int,2>> tout [[buffer(1)]], constant int *dims [[buffer(2)]])` with the MTL4 compiler, builds a compute PSO (`maxTotalThreadsPerThreadgroup` 256), binds both tensors through `MTL4ArgumentTable setResource:tensor.gpuResourceID atBufferIndex:0/1` plus the `int dims[2]` shared buffer at index 2 (`setAddress`), dispatches `(w, h)` threads of 16×16 through `MTL4ComputeCommandEncoder`, and reads back with `Tensor2d.read()`. The kernel is a 3×3 edge-clamped box blur (`tout[x,y] = Σ tin[clamp(x+dx), clamp(y+dy)] / 9`, `tin[array<int,2>{x, y}]`). **Verified against a CPU reference: maxerr 0.0 at 64×48 and 256×256 (≤ 1e-4 asserted), byte-identical repeat**; the compute pass joins the command buffer's per-pass timings (mixed render+compute commit = 2 passes, both timed).
- **Residency finding (KI-100):** MTLTensor argument-table bindings larger than **16 KiB** (4096 f32) silently read/write zeros unless the tensors are made resident — a committed `MTLResidencySet` attached with `useResidencySet:` (or `requestResidency`, or queue `addResidencySet`) fixes it; ≤ 16 KiB works without, and a set missing either tensor fails. The bridge keeps a queue-owned residency set and attaches it on every `blur_tensor3x3`, so small and 256×256 tensors are both correct (test pins 256×256).
- **ML pipeline research probe** (`MlPipelineProbe`): `ctx.ml_pipeline_probe()` instantiates `MTL4MachineLearningPipelineDescriptor`, sets an input-dimension `MTLTensorExtents` rank 4 `{1, 16, 64, 64}` at buffer 0 and reads it back (`descriptor_ok`, `input_rank 4`, dims, `pso_built` always false). API-only: an `MTL4MachineLearningPipelineState` needs an ML function/model/converter this repo does not have — what a shipped denoiser/upscaler needs is in README §MTLTensor and ML (KI-101).
- Bench (load 2.65): 256×256 f32 tensor 3×3 blur through MTL4 compute — **0.0175 ms GPU min / 0.0185 ms avg** (16 iters; counter-heap pass 0.0158 ms; first call 0.019 ms), host write 0.146 ms, host read 0.212 ms, CPU-reference maxerr 0.0; queue creation 0.25 ms. Limits/KIs: KI-100, KI-101.

v0.28.0 adds the **Wave 15 batch 4 A8 Metal 4 command path** (`src/mtl4.blood`) (opt-in; no classic path is touched → byte-identical to v0.27.0, all 188 prior tests and pinned hashes unchanged; 192 tests):
- **MTL4 command path** (`Mtl4Queue` / `Mtl4Cmd`): `ctx.mtl4_supported()` (Metal 4 family; true on this M4), `ctx.mtl4_queue()` wraps `MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4Compiler`, its own `MTL4ArgumentTable` (4 buffer / 2 texture / 2 sampler binds), a 4-view `MTLTextureViewPool`, a linear-clamp sampler + 1×1 white texture and a 17-mark timestamp `MTL4CounterHeap`; `q.info()` → `Mtl4Info { supported, max_buffer_binds 31, max_texture_binds 128, max_sampler_binds 16, timestamp_hz, heap_capacity 17 }`. `q.begin()` → `Mtl4Cmd` (`beginCommandBufferWithAllocator` + start mark); `cmd.render_gradient(rt, tex, u, clear)` encodes the deterministic gradient scene as one MTL4 render pass (`MTL4RenderPassDescriptor` + `MTL4RenderCommandEncoder`: fullscreen triangle, 16-float `float4 U[4]` block in a persistent shared `MTLBuffer` bound with `setAddress` — no blit — texture 0 via the view pool `MTLResourceID` (`setTexture:atIndex:`), sampler 0 via `sampler.gpuResourceID` (`setSamplerState:atIndex:`), `setArgumentTable:atStages:`); `cmd.end()`; `q.commit(cmd)` commits through `MTL4CommitOptions` with a feedback handler and waits, marking the target `has_frame` (`gpu_ms_last` = feedback ms). **Byte-identity proof**: the MSL source is exported as `mtl4_gradient_msl()`; a classic `CustomShader` compiled from that exact string is the reference — the MTL4 render matches it **byte-identically (maxdiff 0, ndiff 0 over 64×48)**; `Rgba16f` targets render too and read back non-zero.
- **MTL4 timings** (`Mtl4Commit { gpu_ms, heap_ms, passes, pass_ms }`): `gpu_ms` = `MTL4CommitFeedback` `GPUEndTime − GPUStartTime`; `heap_ms` = first→last `MTL4CounterHeap` timestamp span and `pass_ms[i]` per-pass boundary spans (one mark at begin + one after each encoder via `writeTimestampIntoHeap:`, scaled by `device.queryTimestampFrequency` = **24,000,000 Hz** on M4). Up to `MTL4_MAX_PASSES` = 16 passes per command buffer. Measured (640×480 fullscreen): feedback 0.32 ms, heap 0.31 ms, pass 0.31 ms; a two-pass commit 0.49 ms with pass spans 0.19 + 0.29 = 0.48 ms ≤ feedback; 5 repeats all non-zero; 16-pass cap commit 1.39 ms. Classic `PassTimings` unchanged.
- **Residency sets** (`ResidencySet`): `ctx.residency_set(capacity 1..256)` → `add_texture` / `add_target` / `add_buffer(SharedBuffer)`, `commit`, `attach_cmd` (`useResidencySet:`), `attach_queue` / `detach_queue` (`addResidencySet:` / `removeResidencySet:`), `info` → `ResidencyInfo { count, allocated_bytes, committed, ended }`, `end_residency`, `release`. Test: texture + target + shared buffer (count 3), commit, attach to cmd and queue, render through the set, detach + end.
- **Pacing wrapper** (`DisplayLink`): `ctx.display_link(w, h, min_fps, max_fps, preferred_fps)` builds a headless `CAMetalLayer` (BGRA8Unorm, `maximumDrawableCount = 3`, `displaySyncEnabled = true`) + paused `CAMetalDisplayLink` with `preferredFrameRateRange`; `info` → `DisplayLinkInfo`, `set_paused`, `set_rate`, `release`. Headless creation verified (never added to a run loop; no drawable presentation — API/config only). **Threading & pacing audit** in README §M4 notes.
- Bench (load 2.65): MTL4 vs classic CustomShader at 640×480 — classic encode 0.009 ms + end 0.253 ms (GPU 0.017 ms min) vs MTL4 encode 0.011 ms + commit 0.271 ms (GPU 0.030 ms min; heap pass 0.013 ms); queue creation 0.78 ms (compiler + gradient library + PSO). Limits/KIs: KI-99.

v0.27.0 adds the **Wave 15 A7 memory toolbox** (`src/memory.blood`) (opt-in; existing paths untouched → byte-identical to v0.26.0, all 184 prior tests and pinned hashes unchanged):
- **Placement-heap aliasing** (`HeapAlias`): `ctx.heap_alias(w, h, format, count)` creates `count` transient textures at offset 0 of one `MTLHeapTypePlacement` heap (`RenderTarget` views via `use(index)` with an active-use guard, `end_use`, `info` → `HeapAliasInfo`, `release`). 4 × 256×256 `Rgba16f` aliases: 540,672-byte heap vs 2,097,152 unaliased (saves 1,556,480 B). 64×48 `Srgba8` ×3 test: heap 32768 B vs 36864 B unaliased; red/green alias draws verified; `use` while active → `.FrameState`, bad index → `.BadInput`, stale handle → `.BadHandle`.
- **Placement-sparse textures** (`SparseTexture`): `ctx.sparse_supported()` (true), `ctx.sparse_texture(w, h)` (RGBA8Unorm, 16 KiB pages, tier 2, 8-page placement heap), `info` → `SparseInfo` (2048²: 1024 total pages, 16 KiB, tier 2), `map_region`/`unmap_region` (64×64-aligned) issue `MTL4CommandQueue updateTextureMappings`, page accounting, `readback_region`. **KI-97: mapped pages still read back zero on this M4 / macOS 27.2.1** (debug layer rejects placement-sparse mapping on the legacy encoder; MTL4 path accepts without data) — wrapper is creation/accounting only.
- **MTLIOCommandQueue uploads** (`IoQueue`, `IoUpload`): `ctx.io_queue(.Concurrent|.Serial, depth)`, `load_file(path, bytes)` → shared `MTLBuffer` via `MTLIOCommandBuffer loadBuffer`, `poll` → `IoStatus { Pending, Complete, Failed, Cancelled }`, `bytes`, `release_upload`, `release`. Test: 4 KiB temp file round-trips byte-identical on concurrent and serial queues, typed errors; bench: 64 KiB file → 0.43 ms wall, 146 MB/s.
- **Shared-memory dynamic buffer + storage audit**: `ctx.buf_new_shared(bytes)` (`MTLStorageModeShared`), `write(offset, data)`, `read`, `storage_mode`, `gpu_probe` (1×1 fragment shader reads the buffer directly as `device const float*`; returns `[1.5, -2.25, 0.75, 0.5]` for CPU-written values — CPU write → GPU read without any blit; bench probe 0.075 ms GPU). README §Storage modes audits every buffer/texture class.

v0.26.0 adds the **Wave 15 A5 MetalFX TemporalDenoised wrapper** over the v0.25 G-buffer (opt-in; defaults off → byte-identical to v0.25.0, all 182 prior tests and pinned hashes unchanged):
- **MetalFX TemporalDenoised** (`src/metalfx.blood`, `src/gpu3d_metal.m`): `metalfx_denoised_supported` (YES on this M4), `metalfx_denoised_scale_range` (1.0–3.0), `DenoisedOpts { reset, jitter_x/y, motion_scale_x/y, pre_exposure, depth_reversed, reactive_mask, strength, content_w/h, world_to_view, view_to_clip }` + `DenoisedOpts.default()`, `denoised_opts_valid`, and `process_metalfx_temporal_denoised(ctx, color, depth, motion, gbuffer, spec_hit_distance, dst, opts) -> f64` (GPU ms). Wraps `MTLFXTemporalDenoisedScalerDescriptor` (color RGBA16F + Depth32Float + motion RG16F + diffuseAlbedo/specularAlbedo/normal/roughness/specularHitDistance RGBA16F, output `metalfx_target` `Srgba8`/`Rgba16f`, `specularHitDistanceTextureEnabled`, optional reactive mask flag) over a `TargetOpts.gbuffer` target; `spec_hit_distance` may be the G-buffer target itself (uses `gb_ray`) or another `Rgba16f` target. Scaler cached per context config. 16-frame jitter+velocity+depth+G-buffer sequence is byte-identical across two runs (FNV `8243954438025201965`, centre sum 633, non-black). Bench (min-of-5, loaded): **2.86 ms GPU** 640×440 → 1280×880 (first 8.01 ms). Limits/KI: KI-96.

v0.25.0 adds **G-buffer-lite MRT targets + depth-reprojected RT accumulation** (opt-in; defaults off → byte-identical to v0.24.0, all 178 prior tests and pinned hashes unchanged):
- **G-buffer-lite** (`src/context.blood`, `src/gpu3d_metal.m`): `TargetOpts.gbuffer = true` allocates five `RGBA16F` attachments beside the colour target (`colorAttachments[1..5]`: normal world xyz, roughness r, diffuse albedo linear rgb, specular albedo / F0 rgb, ray aux r=specular hit distance / g=hit flag) — 5 × `w*h*8` bytes (`RenderTarget.gb_bytes`, `gb_info` → `GbufferInfo`). Lit mesh/instanced draws into such a target use the separate `g3d_mesh_gb_fs` module (`g3d_mesh_pso` cache key gains the gbuffer bit) and write the lit colour plus all five G-buffers; points/quads/custom/meshlet draws clear them to 0; bindless falls back to the fixed path, `gbuffer` is rejected with `samples = 4` / `depth_only` / `velocity` (`.BadInput`). Readback accessors `RenderTarget.gb_normal/gb_rough/gb_diffuse/gb_specular/gb_ray` (4·w·h f32) and `readback_rgba16f`. Known-material quad test: normal z 1.0, roughness 0.2998, diffuse 0.502/0.251/0.125, specular 0.020 within tolerance, byte-identical repeat. Bench (load 1.5–2): +0.027 ms for 6 overdraw draws at 1280×880. Limits/KI: KI-95.
- **RT depth-reprojected accumulation** (`src/rt_accum.blood`, `src/gpu3d_metal.m`): `RtAccumOpts { blend_min 0.1, blend_max 0.9, clamp_gamma 1.0, reset, frame_index, vp_prev, inv_vp_cur, use_depth, use_velocity }` + `process_rt_accumulate(history, current, depth_or_motion, out, opts)` — depth reprojection through `vp_prev` from the current depth (sky far-plane camera-only fallback) or the velocity attachment (**`use_velocity` honoured since v0.34.0**: velocity wins when true + available, false never takes it, neither `.BadInput` — KI-111 closed), 3×3 neighbourhood clamp (`mean ± gamma·sigma`), reset on `reset` / `frame_index == 0` / fresh history. Ping-pong targets stay caller-owned. Tests: static 16-frame convergence 0.02 DN (≤1.5), byte-identical repeats, 0.1°/frame pan ghost 1.50 DN mean (≤3 vs 0R3's 24.4 DN screen-space blend), hard-cut reset 0.0 DN. Bench: 0.050 ms GPU at 1280×880.

v0.24.0 adds the **Wave 15 A6 variable-rate rasterization (VRS) wrapper** (opt-in; defaults off → byte-identical to v0.23.0, all 176 prior tests and pinned hashes unchanged):
- **RateMap** (`src/vrs.blood`, `src/gpu3d_metal.m`): `ctx.rate_map(horizontal, vertical, layers, screen_w, screen_h) -> RateMap` wraps `MTLRasterizationRateMap` (layers 1 or 2; per-layer piecewise-linear quality samples 0..=1; 32×32 physical granularity on M4); `rate_map_supported(layers)` (1/2 yes, 4 no), `RateMap.info(layer)` → `RateMapInfo` (`physical_w/h`, `screen_w/h`, `layers`, `granularity_w/h`, `parameter_bytes`), `RateMap.size(layer)`, coordinate mapping `map_screen_to_physical` / `map_physical_to_screen` (Metal's mapping functions), `RateMap.release`, and `ctx.set_rate_map(Some(map))` / `set_rate_map(None)`. Attached frames render into a target of the map's layer-0 physical size (1280×880 with centre 1.0 / edge 0.5 → **994×696**); a mismatched target fails `.BadInput` at `begin_frame`. Correctness: a full-screen gradient rendered through the map matches the full-rate render at mapped screen coordinates (max 1 DN, mean 0.09 DN over 177,800 physical pixels); detaching restores the byte-identical default frame. Bench (loaded): 16-draw fullscreen quad frame 1280×880 GPU 0.512 → 0.327 ms (1.57×). 2 new tests in `tests/wave24_tests.blood` (178 total). Limits/KIs: KI-94.
- **TBDR/M4 probe** (scratch `TBDR_PROBE.md`; summary in README "M4 / TBDR note"): memoryless storage, tile render pipelines, imageblocks, raster order groups, framebuffer fetch, custom sample positions, VRS layers/granularity.

v0.23.0 adds the **Wave 15 A4 mesh/object shader pipeline + RT alpha-cutout
intersection functions** (opt-in; defaults untouched, all 172 prior tests and
pinned hashes unchanged):
- **Mesh/object shader pipeline** (`src/draw.blood`, `src/gpu3d_metal.m`):
  `MeshPipelineOpts { samples, format, payload_floats, object_fn, mesh_fn,
  fragment_fn }` + `ctx.mesh_pipeline(opts) -> MeshPipeline` wrap
  `MTLMeshRenderPipelineDescriptor` over a separate mesh MSL module (base +
  `[[object]] g3d_mesh_obj` / `[[mesh]] g3d_mesh_main`, compiled lazily; the
  shared module is untouched). `rt.draw_mesh_threadgroups(pipe, cam, opts,
  grid: MeshletGrid, gx, gy, gz)` dispatches `gx×gy×gz` mesh threadgroups;
  the built-in trio renders `nx×ny` flat +Z quad meshlets generated in the
  object/mesh stages through the standard lit-mesh fragment shader
  (`g3d_mesh_fs`) with the full `MeshOpts` material/shadow/AO/env path. The
  8×8 meshlet grid renders **byte-identical** to a classic `draw_mesh` of the
  CPU-built same geometry (max byte diff 0, FNV equal). Mesh PSOs join the
  binary archive via `addMeshRenderPipelineFunctionsWithDescriptor:`.
- **RT intersection functions / alpha cutout** (`src/rt.blood`,
  `g3d_rt_isect` / `g3d_rt_isect_bl`): `RtMaterial.alpha_cut_per_mille: u32`
  (0 = off; 1..=1000; `RtMaterial.with_alpha_cut`), `RtMaterialOpts`
  + `intersection_functions: bool`, `rt_alpha_cut_passes` (CPU mirror). A
  triangle intersection function in a separate RT-IF MSL library samples the
  material slice **alpha** at the hit UV (mesh/planar/flat UVs) and returns
  miss below the threshold. Verified on a two-triangle card: transparent
  texels MISS, opaque texels HIT (512/1024 hits at 32²), the default/off
  path stays opaque, threshold 0 stays opaque, and the 512² per-slice
  argument-buffer path matches (512/1024 hits). Flat fallback unchanged.
- Bench (loaded): mesh shader 1024 one-quad meshlets 20.37 ms vs classic
  indexed draw 0.37 ms (per-threadgroup launch overhead dominates one-quad
  meshlets); RT trace 320×220 256² plain 0.266 vs IF 0.296 ms (0.264 M vs
  0.238 M rays/ms), 512² plain 0.267 vs IF 0.316 ms (0.264 M vs 0.223 M
  rays/ms), hits 66,440 → 33,220 with cutout. 4 new tests in
  `tests/wave23_tests.blood` (176 total). Limits/KIs: KI-92, KI-93.

v0.22.0 adds the **Wave 15 A3 bindless + 512² RT material slices** (opt-in;
defaults untouched, all 168 prior tests and pinned hashes unchanged):
- **Tier-2 argument-buffer bindless table** (`src/bindless.blood`):
  `ctx.bindless_init(capacity)` (1–64 slots; texture + sampler argument buffers
  via `MTLArgumentEncoder`), `ctx.bindless_set_texture(slot, tex, sampler)`,
  `ctx.bindless_clear()`, `ctx.bindless_capacity()`. `MeshOpts` gains
  `bindless_textures: bool` (default `false`) and `bindless_slot: u64`
  (default 0; uniform lane 184, extra-flag 65536, draw flag 1024): when on, the
  draw uses the separate `g3d_mesh_bindless_fs` MSL module and samples the
  albedo (and slot sampler) from `textures[slot]` instead of texture(0); the
  fixed albedo bind is skipped and the table's textures are registered with
  `useResource` once per table epoch per frame. The bindless result with the
  same atlas is **byte-identical** to the fixed albedo path; changing slots
  swaps the texture; `bindless_clear` resets to white.
- **512² RT material slices** (`rt_scene_hits_opts(ctx, parts,
  RtMaterialOpts{slice_px, max_slices, max_bytes})`, `RtMaterialOpts.default()`
  = 256²/64/16 MiB byte-identical to `rt_scene_hits`, `RtMaterialOpts.hi_res()`
  = 512²/64/64 MiB): 512² builds one 512×512 RGBA8 sRGB texture per slice in a
  tier-2 argument buffer and traces with the bindless `g3d_rt_trace_fs_bl`
  variant (separate `G3DRtMatTable` at fragment buffer 6); `material_bytes`
  reports slices × 1 MiB (cap 64 MiB by default, hard ceiling 256 MiB).
  Default 256² texture-array path and trace shader unchanged.
- **MTLTextureViewPool wrapper** (`view_pool_init(capacity)`,
  `view_pool_set(index, tex) -> u64` resource ID, `view_pool_info() ->
  ViewPoolInfo { supported, capacity }`): macOS 26+ / Metal 4 family gated
  (`.UnsupportedFormat` otherwise); documented as the MTL4 bindless path that
  A8 will wire into MTL4 argument tables.
- Bench (loaded): 256-draw encode bindless 6.18 ms vs fixed 5.60 ms (slightly
  slower at this scale); RT 512² 0.079 ms vs 256² 0.063 ms (0.90 M vs 1.12 M
  rays/ms; +1 MiB slice memory). 4 new tests in `tests/wave22_tests.blood`
  (172 total). Limits/KIs: KI-90, KI-91.

v0.21.0 adds the **Wave 15 A2 MetalFX wrappers** (opt-in; defaults untouched,
all 165 prior tests and pinned hashes unchanged):
- **Spatial scaler** (`process_metalfx_spatial(ctx, src, dst, opts)`): colour-only
  upscale of a 1× `Srgba8` or `Rgba16f` target to a `metalfx_target` output,
  scale 1.0–2.0 per axis, `SpatialOpts { processing: Perceptual|Linear,
  content_w, content_h }`. Input/output formats must match (MetalFX rejects
  mixed sRGB/linear).
- **Temporal scaler** (`process_metalfx_temporal(ctx, color, motion, dst, opts)`):
  colour `Rgba16f` 1× with `depth_readable = true` + its depth texture + a
  `TargetOpts.velocity = true` target's `RG16F` velocity texture (may be the
  colour target itself) → `metalfx_target` (`Rgba16f` or `Srgba8`), scale
  1.0–3.0. `TemporalOpts { reset, jitter_x, jitter_y, motion_scale_x/y,
  pre_exposure, depth_reversed, content_w, content_h }`; default motion scale
  `-input_w, -input_h` converts gpu3d `(cur - prev)` UV velocity to MetalFX's
  previous-minus-current pixel displacement. MetalFX does not jitter the frame
  itself: the caller renders with `jitter_x/y` (e.g. `Camera.projection_jitter`
  + `ctx.set_jitter`) and passes the matching jitter to the scaler.
- **Output targets** `ctx.metalfx_target(w, h, format)` are 1× private
  `ShaderRead|ShaderWrite|RenderTarget` targets (plain `ctx.target(...)` is
  rejected as a MetalFX destination); they read back (`readback_rgba8` after a
  scaler run) and can be presented. `metalfx_spatial_supported` /
  `metalfx_temporal_supported` / `metalfx_temporal_scale_range` probe the device
  (YES / YES / 1.0–3.0 on this M4). Each call returns the pass's GPU ms.
- Bench: spatial 0.25 ms, temporal 0.29 ms at 1280×880 output from 640×440 input
  (BENCH.md). Limits (no reactive mask / exposure texture / MTL4FX variants) in
  README Limits + KI-89. 3 new tests in `tests/wave21_tests.blood` (168 total).

v0.20.0 adds the **Wave 15 A1 offline compile + shader cache** (all opt-in;
archive off = exact v0.19.0 pipeline path, all 161 prior tests unchanged):
- **Classic `MTLBinaryArchive` pipeline cache** (`src/cache.blood`,
  `GpuContext.archive_enable(path)`, `archive_save() -> bytes`,
  `archive_info() -> ArchiveInfo { enabled, entries, bytes }`). When enabled,
  every built-in render PSO (mesh/instanced/points/quads/shadow/post/AO/SSR/
  TAA/downsample plus the separate RT library's slice-copy and trace PSOs) is
  created with `MTLRenderPipelineDescriptor.binaryArchives = [archive]` and
  added to the archive once (`addRenderPipelineFunctionsWithDescriptor:`);
  `archive_save` serializes via `serializeToURL:`. A saved archive reloads in a
  fresh context (`MTLBinaryArchiveDescriptor.url`) and the identical mesh and
  RT-trace renders come back byte-identical. Missing/corrupt archive files fall
  back silently to a fresh compile + new archive (never an error). The env var
  `G3D_SHADER_CACHE_DIR` enables `<dir>/gpu3d.archive` automatically on
  `GpuContext.new` and auto-saves a dirty archive on drop.
- **Async RT MSL prewarm** (`GpuContext.rt_warm_begin()`,
  `rt_warm_poll() -> RtWarmState { Idle, Compiling, Building, Ready, Failed }`,
  `rt_warm_ms()`): the separate RT MSL library compiles through
  `newLibraryWithSource:options:completionHandler:` and the RT PSOs (slice
  copy + trace for `Srgba8`/`Rgba16f`) are built in the completion handler, so
  the ~0.25–0.8 s cold compile moves off the first frame. The sync RT path is
  still the default (calling `rt_trace`/`rt_scene` without warming compiles
  synchronously as before; a sync call during an in-flight warm waits for it).
  After `Ready`, `rt_trace` uses the prewarmed library + PSOs and matches the
  sync output byte-for-byte.
- `MTL4CommitFeedback`-style GPU timings were **not** added here — the classic
  `MTLCommandBuffer.GPUStartTime` path is unchanged; commit-feedback timings
  belong to the MTL4 encoder work (A8).
- 4 new tests in `tests/wave20_tests.blood` (165 total), `bench_v20` archive
  scene; KI-87, KI-88.

v0.19.0 adds the **Wave 14B Phase P2 plumbing** (MRT velocity, TAA v3,
planar-reflection hook); every default path is byte-identical to v0.18.0 (all
150 prior tests unchanged and all pinned hashes pass):
- **Velocity MRT (P2.1).** `TargetOpts.velocity: bool` allocates a
  single-sample **`RG16F`** texture as `colorAttachments[1]` (+ a 4× MSAA
  `vel_msaa` resolved into it when `samples = 4`; `velocity_bytes() == w*h*4`).
  `ctx.set_velocity(params, on)` takes the **packed 24-float block**
  (`velocity_uniform_floats`: previous **un-jittered** VP, previous/current wind
  time, jitter px, `1/w`, `1/h`, enabled) — one float array, never a long scalar
  FFI list (0AA2 finding 1). Mesh, instanced-mesh and point vertex shaders write
  `[[color(1)]]` velocity in UV units: current clip is the jittered
  `u.view_proj` with the jitter **subtracted** (`clip.x -= 2·jx/w·clip.w`,
  `clip.y += 2·jy/h·clip.w`), previous clip projects the previous world position
  (wind evaluated at `wind_prev`) with the un-jittered previous VP. The off path
  binds one colour attachment exactly as v0.18.0.
- **TAA v3 (P2.2).** `Taa { blend_min, blend_max, clip_gamma, history_filter,
  lod_bias, resolve_taps, sharpen, enabled }`, `TaaCam { vp_cur, vp_prev,
  jitter_px, frame_index, reset }`, `PostChain.process_taa(hdr, vel, out,
  settings, taa, cam)`: velocity reprojection (`uv_prev = uv - velocity`), depth
  fallback for sky through `inverse(vp_cur)` when the target is
  `depth_readable`, 3×3 min/max + `mean ± γ·σ` neighbourhood clip, Catmull-Rom
  (16-tap) or nearest history reconstruction (5-tap cross for `T5`), `cur_w =
  clamp(1 - blend_max, blend_min, 1)`, reset on `reset` / `frame_index == 0` /
  no valid history, then the normal ACES chain from the resolved history.
  `PostChain.process_sharpen(src, dst, amount)` is a **display-only** 5-tap
  unsharp (never fed back into history — 0AA2 finding 3); `amount = 0` is
  byte-identical.
- **Planar reflection hook (P2.3).** `MeshOpts.planar_reflect` (**extra-flag bit
  32768**) + `GpuContext.set_planar(.Some(PlanarRefl { vp_mirror, tex,
  strength }))`: the lit/glass path samples the bound mirrored-scene texture at
  the fragment's screen UV and adds `tex.rgb * (0.04 + 0.96·(1 - N·V)^5) *
  strength` (strength stamped into the spare `probe_pad0.x` lane). `oblique_clip(proj, plane)`
  builds the Lengyel oblique near-plane matrix for the mirror pass (Metal clip
  z in `[0, w]`: row 2 = `c`). Default off is byte-identical.
- `Camera.projection_jitter` / `view_projection_jitter` apply the sub-pixel TAA
  jitter to every main mesh/point draw (jitter `(0, 0)` returns the exact
  un-jittered projection).
- 11 new tests in `tests/wave14b_p2_tests.blood` (161 total), `bench_v18`
  scenes `--aa off|taa|ssaa --rt off --planar off`; KI-83..86.

v0.18.0 adds the **Wave 14B Phase P1 engine plumbing**; every default path is
byte-identical to v0.17.0 (all 144 prior tests unchanged and all pinned hashes
pass; every new field defaults to the v0.17 behaviour, no uniform lane is added):
- **1× depth-only target** (`TargetOpts.depth_only`, `ctx.depth_target(w, h)`):
  a single-sample `Depth32Float` texture (`ShaderRead`) and **no colour
  allocation** — `colorAttachments[0].pixelFormat = MTLPixelFormatInvalid`
  (**4.3 MiB** at 1280×880 instead of 12.9 MiB colour+depth). Draw opaque
  occluders/receivers into it with `draw_mesh_depth` (the pass writes depth only),
  read it with `readback_depth_f32`, or use it as the front-most gate for the RT
  work in P2/0R3. `readback_rgba8`/presentation on it fail `.UnsupportedFormat`;
  `samples = 4` is `.BadInput`. Proved equal to a colour target's 1× pre-pass
  depth (byte-identical depth arrays).
- **`DepthFunc` / `MeshOpts.depth_func`** (default `.LessEqualWrite`): the lit-mesh
  PSO now declares `depthAttachmentPixelFormat = Depth32Float` (KI-72 / 0R2
  finding 1 — a pipeline that omits it silently ignored the compare function) and
  the bridge caches an `MTLCompareFunctionEqual` / no-write state. `.EqualNoWrite`
  (draw flags bit **256**, requires `depth_write = false`) shades **only the
  fragment whose depth matches a 1× pre-pass written by the same raster**; the
  test proves an occluded fragment is rejected and the front-most one passes
  (`.Always` / bit 512 and the default path paint the same quad, so the rejection
  is the EQUAL state). MSAA-resolved depth is still not equality-comparable.
- **Ray-hit material sampling** (`RtPart.material: RtMaterial`): `RtMaterial
  { texture, uv: UvMap { Mesh, Planar { axis, scale_m, offset }, Flat }, roughness,
  emissive, facade_grid }`; `ctx.rt_scene_hits(parts)` builds the same identity
  BLAS **plus** a flat pos+normal+uv vertex copy, the flat index copy, a 48 B
  per-geometry record table and one 256² RGBA8 sRGB **material-array slice per
  textured part** (`≤ 64` slices = **16 MiB** ceiling). `ctx.rt_trace(out, cam,
  scene, opts)` is one fullscreen trace pass: primary-hit shading
  (`RtTraceMode.Shade`: barycentric-interpolated normal + UV, real texel lookup,
  sun shadow 1-tap, probe-atlas fill, emissive, optional facade window grid) or a
  **roughness-coned reflection** hit (`RtTraceMode.Reflect`, env-gradient miss),
  with live `RtTraceStats { rays, hits, ms }`. `rt_scene` (v0.16) stays the
  capability-only build; measured 640×440: shade **0.58 ms**, reflect **0.65 ms**
  for 281,600 rays on a 6-tri ray hit-data scene (BENCH.md).
- **Deferred release queue** (`retire_mesh/retire_point_cloud/retire_texture/
  retire_target`, `retire_pending`, `retire_drain`): inside a `FrameBatch` the
  handle is stamped with the batch index, stays drawable for the rest of that
  batch and is freed by `batch_end` (after commit+wait) / `batch_abort` /
  `retire_drain`; **outside a batch it frees immediately** (the v0.17 contract).
  This supersedes the "no library-side deferred release yet" note: the
  release-and-reupload pattern no longer needs app-side deferral.
- **`PostChain.process_downsample(src, dst, Downsampler)`** (`Box2x2` /
  `Lanczos2`, linear HDR, any integer factor 1..=8): the SSAA flow — render the
  HDR target at 2× pixel size with `samples = 1`, downsample to 1× and run
  bloom/tonemap at 1×. Measured 1280×880 → 640×440: box **0.58 ms**, Lanczos2
  **3.24 ms**, byte-deterministic.
- **Tests**: 6 new tests in `tests/wave14b_p1_tests.blood` (**150 total**); 2 new
  bench scenes (`src/bench_v18.blood`).
- **Known issues**: KI-77..KI-82 in [docs/known-issues.md](docs/known-issues.md).
- **Migration (struct literals):** `TargetOpts` +`depth_only`, `MeshOpts`
  +`depth_func`, `RtPart` +`material`, `RtScene` +`material_bytes`/`hit_bytes`,
  `ProbesInfo` +`texture_id`, `RenderTarget` +`depth_only` (consumers that build
  these literals must add the fields; `TargetOpts.new`, `MeshOpts.default()`,
  `rt_part`, `RtMaterial.flat()` fill them). No FFI signature changes to existing
  entry points; the uniform block stays **192 floats**.

v0.15.0 adds the **Wave 12 Phase 1 engine surface**; every default path is
byte-identical to v0.14.0 wherever the new feature is off (all pinned
v0.11–v0.14 hashes unchanged; `PostSettings.look = .None` and
`ShadowConfig.softness = 1.0` reproduce v0.14 output byte-for-byte, pinned in
`tests/wave12_tests.blood`):
- **Env face-set 256² default + deferred capture state + O(1) blur**:
  `ENV_FACE_PX_DEFAULT = 256` (two 768×512 atlases = **3.0 MiB** pair;
  `ENV_FACE_PX_FALLBACK = 128` = v0.14 size/bytes, `env_faces_pair_bytes(px)`).
  `env_atlas_blur_face(a, face)` blurs one face with a **sliding-window box
  blur, O(1) per pixel in the radius**, two iterations (byte-identical to the
  v0.14 blur, so the 128² override reproduces v0.14 output exactly);
  `env_atlas_blur` loops it. `env_faces_info(ctx) -> EnvFacesInfo` (bound,
  face_px, sharp_id, rough_id, capture_active, capture_done, capture_complete),
  `env_capture_active(ctx)` / `env_captured(ctx)` expose pending/complete
  capture state — callers must keep rendering while `capture_active` is true
  (the 0G bug: a static-view dirty-key skip that waited for `capture_done == 6`
  never started a capture). `EnvCapture` (`ctx.env_capture_begin(face_px)` →
  `step(ctx, zenith, horizon, ground, sun_dir)` one face per call →
  `upload(ctx)` / `cancel(ctx)`; `remaining`, `status: EnvCaptureStatus`) is a
  reusable deferred 6-face analytic-dome capture that publishes that state.
- **SSR**: `Ssr { steps, max_distance_m, thickness_m, strength,
  full_res_upsample: bool, mode: SsrMode }` — defaults **12 steps / 30 m /
  0.8 m / strength 0.5** (recommended app loc: 30 m, 0.5, 0.8, 12),
  `full_res_upsample = true` runs a **depth-aware bilateral full-res
  upsample** (3×3 half-res gather weighted `exp(-|Δz|/thickness)` + spatial
  weights, rejects non-hit taps and sky depth; full-res blur target so the
  composite is 1:1), `false` keeps the v0.14 half-res 8-tap blur. The SSR
  Fresnel weight is **normalised** (Add mode packs `clamp(max(Fenv),0,1)` — no
  `env_reflect` boost; ReplaceEnv packs `clamp(max(Fenv)*env_reflect,0,1)`).
  `SsrMode.Add` (default, v0.14 delta) vs `SsrMode.ReplaceEnv`
  (`Ssr.new_mode(...)` + `GpuContext.set_ssr_mode(.ReplaceEnv)`): SSR-flagged
  meshes omit their env term (extra-flag bit **512**) and the SSR pass emits
  the whole reflection (scene colour on a hit, env colour on a miss).
- **`ShadowConfig.softness: f32`** (default `1.0`, `0.25..=4.0`, `.BadInput`
  outside/NaN): scales `Pcf.Wide` 5×5 tap offsets in texels (1.0 at high sun →
  ~1.8 at low sun; caller computes `1 + k*(30-alt)/25`). Uniform-neutral: the
  spread rides the existing `params.w` lane (0 = Normal/off), block stays
  **168 floats**; `gpu3d_target_shadow_info` now returns 22 floats (out[21]).
- **Post-ACES grade**: `PostSettings.look: Option<Look>` (`None` default =
  exact v0.14 three-r160 parity). `Look { contrast, saturation, split_tone,
  vignette, shoulder }`, `Look.identity()` (1.0, 1.0, 0, 0, 1.0) and
  `Look.wave12()` (1.12, 1.06, 1.0, 0.0, 0.96). Applied after ACES + saturate
  in display space: shadow-protected S-curve contrast (`smoothstep(0.08, 0.35,
  luma)`), Rec.709 saturation, ±2 % split-tone, radial vignette, sRGB→linear
  round trip; composite uniform 8 → 16 floats.
- **`CustomShader` texture bindings + appended uniform block** (cloud path A
  prerequisite): `CustomShader.set_texture(ctx, slot, Option<Texture>,
  SamplerKind)` binds up to 2 slots (`CUSTOM_SHADER_TEXTURE_SLOTS = 2`) to
  `texture(0..1)` / `sampler(0..1)`; `SamplerKind { Clamp, Repeat, Nearest }`;
  unbound slot = 1×1 white + linear clamp. The custom pipeline's slots are
  independent of the lit-mesh sampler table. An appended uniform block needs no
  API change: raise `uniform_floats` (e.g. 56 = existing 32-float dome prefix
  `U[0..8]` unchanged + 24 appended `U[8..14]` cloud floats; limit 128).
- **Tests**: 7 new tests in `tests/wave12_tests.blood` (**132 total**).
- **Migration (struct literals):** `ShadowConfig` +`softness`; `PostSettings`
  +`look`; `Ssr` +`full_res_upsample`, +`mode` (`Ssr.new` fills them).
- 4 new bench scenes (`src/bench_v15.blood`): SSR bilateral-vs-half-res and
  custom-shader 0/1/2 texture slots — see [BENCH.md](BENCH.md) and the full
  contract in `### v0.15.0` below.

v0.16.0 adds the **Wave 13 Phase 1a engine surface**; every default path is
byte-identical to v0.15.0 (all 132 pinned/behavioural tests unchanged apart
from the 168 → 192 uniform-length assertions, and all pinned hashes pass;
`MeshOpts.probes`, `alpha_from_orm`, `Aerial.sky_sample` and `FrameBatch` are
default off/unused):
- **FrameBatch + PassTimings** (`src/batch.blood`): `ctx.batch_begin() ->
  FrameBatch` (or `FrameBatch.begin(ctx)`) opens ONE `MTLCommandBuffer` for
  the frame; every pass (shadow, depth pre-pass, AO, SSR, scene, post)
  encodes into it and nothing commits/waits until `FrameBatch.end()` (or
  `ctx.batch_end()`; `FrameBatch.abort()` cancels without committing).
  `FrameBatch.tag(kind: PassKind)` (`.Shadow`, `.Prepass`, `.Ao`, `.Scene`,
  `.Ssr`, `.Post`, `.Rt`) tags encoder boundaries; `ctx.pass_timings()` returns
  `PassTimings { counters_ok, spans_ok, total_ms, shadow_ms, prepass_ms,
  ao_ms, scene_ms, ssr_ms, post_ms, rt_ms, unnamed_ms, spans, ns_per_unit,
  wait_ms }` with `sum_gpu_ms` and `bubble_ms = wait_ms - total_ms`.
  Timestamps come from an `MTLCounterSampleBuffer` sampled at **stage
  boundaries** — one end-of-fragment sample per pass, previous pass's end
  reused as the next pass's start (additive by construction); fallback
  `GPUStartTime`/`GPUEndTime` for `total_ms` only when the device lacks
  stage-boundary counter sampling. `G3D_MAX_SPANS = 64`. Readbacks,
  `EnvCapture.step` and `present_to_window` fail `.FrameState` while a batch
  is open. `RenderTarget.gpu_ms_last()` stays 0.0 for a frame ended inside a
  batch until `batch_end` publishes the batch total on `ctx.gpu_ms_last()`.
  Measured loaded: 1280×880 scene+post wall 3.27 → 1.85 ms (one commit+wait
  vs two), total = sum of passes = 1.251 ms, wait 1.628 ms, bubble 0.457 ms,
  13 spans (BENCH.md).
- **ProbeAtlas** (`src/probes.blood`): 64×64 RGBA16F L1 SH atlas uploaded
  with `ctx.texture_f16(bytes, w, h)`; `Probes { texture, origin, cell, dims,
  intensity }`, `probes_new(...)`, `ctx.set_probes(Option<Probes>)`,
  `ctx.clear_probes()`, `ctx.probes_info() -> ProbesInfo`. Uniform tail grows
  **168 → 192 floats (768 B)**: lanes 168..192 carry origin/intensity, cell/
  bound, dims (`probe_origin`, `probe_cell`, `probe_dims`, 3 pads). The atlas
  is bound at fragment **texture slot 10 / sampler slot 8** (slot 11 reserved
  unused); `MeshOpts.probes: bool` (extra-flag bit **1024**) opt-in per draw
  applies ratio modulation `amb *= mix(1, clamp(probe/max(amb,1e-4), 0.30,
  1.70), w)` with `w = validity * edge_fade * clamp(intensity,0,1)`, so w = 0
  (no atlas, flag off, invalid probe, intensity 0) is exactly identity. 4-tap
  L1 evaluation (`0.282095` + up-normal-calibrated `0.325736`); measured
  +0.125 ms GPU at 1280×880 one full-screen mesh (`v16_probe`).
- **Aerial.sky_sample** (`src/draw.blood`, flag **8192**): `Aerial.new_sky(...)`
  sets `sky_sample = true`; the in-scatter colour is sampled along the view
  direction from the bound env face-set (`set_env_faces`) or the analytic
  `set_env` gradient instead of the constant `colour`. `Aerial.new` (default)
  is unchanged. Reuses existing slots/samplers (6/7/5) and lanes — no uniform
  growth beyond the probe tail. Measured GPU on the full-screen ground bench
  (`v16_aerial`): const 0.499 ms, analytic sky +0.001 ms, env face-set
  0.551 ms.
- **RtScene** (`src/rt.blood`): `ctx.rt_supports()`,
  `ctx.rt_render_supports()`, `ctx.rt_msl_available()`,
  `ctx.rt_msl_compile_ms()`, `ctx.rt_scene(parts: [RtPart]) -> RtScene { tris,
  parts, bytes, build_ms }` (one multi-geometry primitive BLAS over existing
  mesh vertex/index buffers; identity model only — non-identity `.BadInput`),
  `RtScene.refit(ctx)`, `RtScene.stats(ctx) -> RtStats` (`refit_ms/refits/
  rays/hits` — rays/hits are 0 placeholders), `RtScene.release(ctx)`,
  `ctx.set_rt_scene(Option<RtScene>)`, `ctx.rt_scene_info()`. The RT MSL is a
  **separate library** compiled lazily on first RT use (never linked into
  the shared module; default renders byte-identical before/after compile).
  No rendering effect in v0.16.0 (reflections/AO deferred to Wave 14).
  Measured 51,202 tris / 2 parts: 4,798,976 B (≈ 93.7 B/tri), build 6.15 ms,
  refit min 1.32 ms, separate MSL compile 456.5 ms once.
- **MeshOpts.alpha_from_orm** (`src/draw.blood`, flag **4096**): the
  alpha-test discard threshold reads ORM alpha instead of albedo alpha
  (albedo alpha untouched; shadow/AO depth passes still test albedo alpha).
  Default `false` keeps v0.15 output exact; measured +0.0075 ms GPU
  (`v16_alpha_orm`).
- **Tests**: 8 new tests in `tests/wave13_tests.blood` (**140 total**); 5 new
  bench scenes (`src/bench_v16.blood`).
- **Known issues**: KI-65..KI-70 in [docs/known-issues.md](docs/known-issues.md).
- **Migration (struct literals):** `MeshOpts` +2 fields (`probes`,
  `alpha_from_orm`), `Aerial` +1 field (`sky_sample`; `Aerial.new` fills it
  `false`, new `Aerial.new_sky` sets it `true`); `MESH_UNIFORM_FLOATS` 168 →
  192 (tail zero unless probes bound); FFI `gpu3d_draw_mesh`/`_inst` and
  `gpu3d_draw_mesh_depth` unchanged (u_n now 192); new `gpu3d_batch_*`,
  `gpu3d_ctx_set_probes`/`_probes_info`, `gpu3d_tex_new_f16`, `gpu3d_rt_*`.

v0.17.0 adds the **Wave 14 Phase 1a engine surface**; every default path is
byte-identical to v0.16.0 (all 140 prior tests unchanged and all pinned hashes
pass; every new field defaults to the v0.16 behaviour, and the new uniform
lanes are 0 unless the feature is on):
- **`MeshOpts.depth_write: bool`** (default `true`; draw `flags` bit **128** =
  no depth write). With `depth_test = true` and `depth_write = false` fragments
  test `less_equal` against the current depth buffer but do **not** write
  depth — the overlay/transparent-mesh case (a sky line ribbon drawn before
  the ground pass must not occlude farther terrain: the Wave 14 KI-37 seam).
  Backed by a cached `MTLDepthStencilState` (`LessEqual`, write off) in the
  bridge; ignored when `depth_test = false` and by the depth-only shadow/AO
  passes. Both `draw_mesh` and `draw_mesh_instanced` pass the bit.
- **`MeshOpts.pane_sheen: bool`** (default `false`; extra-flag bit **16384**)
  + `pane_sheen_strength: f32` (`[0, 4]`, default `0.0`, recommended `0.8`) +
  `pane_sheen_power: f32` (`[0.5, 32]`, default `5.0`), packed into the spare
  `mat_params8.zw` lanes (floats 166/167; block stays **192 floats**, lanes 0
  when off). When on and an ORM map is bound, the main lit-mesh fragment adds
  `env(R) * pow(1 - N·V, power) * strength * pm` where the pane mask is
  `pm = 1 - smoothstep(0.34, 0.66, orm.a)` (pane where `orm.a < 0.5`) and the
  environment is the bound face-set (else analytic gradient); a max-channel
  headroom guard at **0.80** bounds the addition (never darkens the base).
  No geometry, no refraction, no extra draw call; not shadowed/AO-scaled.
- **Point sprite size clamp + non-finite sanitiser (KI-71):**
  `g3d_points_vs` sets a non-finite resolved `size_px` (NaN/±Inf) to 0 and
  clamps the result to `[0, POINT_SIZE_MAX_PX]` (2048 px) **after** the
  `size_scale` and optional `ref_dist / clip_w` attenuation. Combined with the
  documented immediate `PointCloud.release` contract (keep handles alive until
  the last referencing command buffer completed; no library-side deferred
  release yet) this closes the Wave 14 night-flash defect.
- **Shadow extent helpers (pure):** `SHADOW_HALF_EXTENT_M` 280,
  `SHADOW_HALF_EXTENT_LOW_M` 560, `SHADOW_EXTENT_HIGH_SUN_DEG` 15,
  `SHADOW_EXTENT_LOW_SUN_DEG` 8, `shadow_half_extent_for(sun_alt_deg)`
  (280 m at >= 15 deg, linear to 560 m at <= 8 deg, NaN -> 280) and
  `shadow_config_extent(sun_dir, half_extent_m, light_dist_m, near_m, far_m)`
  (ortho light view-proj around the origin; `ShadowConfig.new` metadata
  defaults). Defaults unchanged (280 m) — callers opt in.
- **Closure KIs recorded:** RT reflections v2 NO-GO (0R2: depth-EQUAL is a
  no-op on 4x MSAA depth -> a 1x depth target would be needed; ideal 3.7/2.3 ms;
  Sobel 1.06x; vision 3 strict vs SSR 2) — `RtScene` stays identity-only, no
  `rt_reflect`/`RtPass`; velocity TAA NO-GO (0AA2: mullion sharpness 10.41 vs
  11.5, reference diff 6.82 DB vs 1.5, cost +1.67 ms 1x / +3.29 ms 2x) — no
  MRT/velocity in v0.17; cloud deck v0.2 stays app/weather side.
- **Tests**: 4 new tests in `tests/wave14_tests.blood` (**144 total**);
  `wave14 pure` (flags 128/16384, `mat_params8.zw`, validation, shadow extent
  helpers), `wave14 depth_write` (mesh + instanced), `wave14 pane_sheen`
  (angle response, wall mask zero, 0.80 guard, BadInput), `wave14 points`
  (2048 px clamp, NaN/Inf draw nothing).
- **Known issues**: KI-71..KI-76 in [docs/known-issues.md](docs/known-issues.md).
- **Migration (struct literals):** `MeshOpts` +5 fields (`depth_write`,
  `pane_sheen`, `pane_sheen_strength`, `pane_sheen_power`) — struct-literal
  consumers must add them (`MeshOpts.default()` updated). No FFI signature
  change (draw flags gain bit 128; extra-flags gain bit 16384); uniform stays
  192 floats.

v0.14.0 adds the **Wave 11 engine surface**, with every default path
byte-identical to v0.13.1 (all pinned v0.11/v0.12/v0.13 hashes unchanged; the
new uniform tail 160..168 is zero when off):
- **SSR scene-post pass**: `Ssr { steps, max_distance_m, thickness_m, strength }`
  (`Ssr.new`, `Ssr.default()` = 24 steps / 30 m / 0.5 m / 1.0 in v0.14.0 — v0.15.0 defaults to 12 steps / 30 m / 0.8 m / 0.5; `SSR_STEPS_MIN`
  1, `SSR_STEPS_MAX` 64), `GpuContext.ssr_pass() -> SsrPass`,
  `SsrPass.compute(pass, rt, cam, ssr)`, `SsrPass.gpu_ms_last`, `SsrPass.release`
  and `PostChain.process_ssr(chain, hdr, out, settings, ssr)`; receivers opt in
  with `MeshOpts.ssr: bool` (flag bit **64**). Half-res raw + blur RGBA16F
  targets (640×440 at 1280×880 = **4.30 MiB**), depth-buffer ray march in view
  space with 6 binary-refine iterations, roughness blur from ORM G, Fresnel
  weight, env face-set (or analytic gradient) as the miss colour. `SsrPass`
  requires an `Rgba16f` target with `depth_readable = true` and a completed
  frame; `process_ssr` adds the blurred delta inside the composite before
  exposure/ACES via `texture(6)` + `u[6]` (AA/tone mapping untouched).
- **Detail layer B at slot 8** (re-assigned from the reserved interior slot —
  KI-46 interior mapping stays NO-GO) / sampler 6:
  `MeshOpts.detail2_texture: Option<Texture>`, `detail2_scale` (default 1.0),
  `detail2_strength` (default 0.0, `[0,1]`), flag bit **256**; tangent-normal
  XY blended into the detail-normal mode by `detail2_strength * d2.xy * mask`,
  mask = ORM alpha when an ORM map is bound else 1. **Parallax**:
  `detail_parallax` (default 0.0, `[0, 0.5]`) and `detail_parallax_steps`
  (default 8, `1..=32`; 8 recommended) march slot-9 alpha as a height field on
  mesh-UV facades (normal mode only; `detail_world_uv` disables it).
- **Foliage transmission + wind flutter/normals**:
  `MeshOpts.leaf_transmission: bool` (flag bit **128**) masks `translucency`
  transmission by ORM alpha and adds the view-dependent forward-scatter term
  `0.5 * pow(max(dot(-V, L), 0), 4)`; default false keeps the exact v0.13
  formula. `Wind` gains `flutter_amp: f32` (`>= 0`) and `flutter_freq: f32`
  with `Wind.new_flutter(amp, freq, height, dir, flutter_amp, flutter_freq)`;
  flutter displaces under the same `h²` bend envelope and the displacement
  derivative shears vertex normals in both forward mesh vertex shaders, and
  all six VS (main, instanced, shadow, instanced shadow, AO depth, instanced
  AO depth) evaluate `amp != 0 || flutter_amp != 0` — deterministic at fixed
  `GpuContext.set_time(t)`, shadows/AO follow.
- **Shadow cutout LOD clamp**: `ShadowConfig.cutout_lod_max: f32` (default
  `-1.0` = shipped sampler; `>= 0` clamps the shadow-pass cutout albedo
  sampler's `lodMaxClamp`, validated finite and `<= 8`, else `.BadInput`).
  Only the shadow pass cutout sampler changes; **1.0 recommended** for crown
  dapple (clamp 0 crispest but aliases at 512²).
- **Uniform 160 → 168 floats (672 B)**: lanes 160–163 `mat_params7 =
  (detail2_scale, detail2_strength, parallax_scale, parallax_steps)`, 164–167
  `mat_params8 = (flutter_amp, flutter_freq, 0, 0)`; `MESH_UNIFORM_FLOATS = 168`.
  `extra_flags` (lane 155) bits: 1 ORM, 2 detail, 4 detail world-UV, 8 aerial,
  16 ao_sun, 32 detail_normal, **64 ssr**, **128 leaf_transmission**,
  **256 detail2**. Delta GPU median +0.13–0.23 ms at 12/24/48 steps (gate
  ≤ +0.7 ms), pane luma variance 50.9× vs env-only, off byte-identical
  (max diff 0); detail layer B/parallax ≤ +0.015 ms/draw; flutter below
  measurement noise — see [BENCH.md](BENCH.md) and the full contract in
  `### v0.14.0: SSR, detail layer B, transmission, cutout clamp` below.
- **Migration (struct literals):** `MeshOpts` +7 fields (`detail2_texture`,
  `detail2_scale`, `detail2_strength`, `detail_parallax`,
  `detail_parallax_steps`, `leaf_transmission`, `ssr`), `Wind` +2 fields
  (`flutter_amp`, `flutter_freq` — `Wind.new` and `Wind.new_flutter` fill
  them), `ShadowConfig` +1 field (`cutout_lod_max` — every literal call site
  must add it; 30 updated in this repo and tests), uniform block 160 → 168
  floats (`gpu3d_draw_mesh`/`_inst` insert `detail2` after `detail`;
  `gpu3d_shadow_new` gains a final `cutout_lod_max` arg; `gpu3d_draw_mesh_depth`
  and `gpu3d_ao_compute` are unchanged). Defaults are byte-identical to
  v0.13.1 (all pinned hashes unchanged).
- 6 new headless Metal tests in `tests/wave11_tests.blood` (125 total; 132 with
  v0.15.0's 7 in `tests/wave12_tests.blood`):
  SSR A/B (50.9× variance, off identity, 12/24/48 GPU timing), detail layer
  B + parallax A/B pixels + GPU, foliage transmission A/B + flutter/wind
  determinism + shadow/AO depth following, shadow cutout clamp dapple table
  (± `Ao.full_res`), uniform 168 layout + `Ssr` validation, and typed
  `BadInput`/`UnsupportedFormat`/`FrameState`/`BadHandle` cases for the new
  fields/pass.
- Known issues **KI-54..KI-60** in [docs/known-issues.md](docs/known-issues.md).

v0.13.1 adds a **detail-texture normal-perturbation mode** (KI-53), with every
default path byte-identical to v0.13.0 (all pinned hashes unchanged):
- **Flag** `MeshOpts.detail_normal: bool` (default `false`; struct-literal
  consumers must add it — `MeshOpts.default()` is updated). Packed into
  `mat_params5.w` extra-flags **bit 5 (32)** alongside detail bit 1 / world-UV
  bit 2; set only when `detail_texture` is `.Some` and `detail_normal` is
  `true` (no texture ⇒ no bit, no effect).
- **Shader** (`g3d_mesh_fs`): with bit 5 set the slot-9 sample is decoded as a
  linear tangent-space normal `n = rgb*2 - 1` instead of a luma overlay (the
  luma albedo modulation is **not** applied). `nm.xy += detail_strength *
  n.xy` blends the perturbed slope onto the base tangent normal (flat
  `(0,0,1)`, or the `normal_texture` result when that is also bound), `nm` is
  renormalized, and `n_shade = normalize(T*nm.x + B*nm.y + N*nm.z)` using the
  Mikkelsen derivative cotangent frame of the detail UVs (mesh `uv *
  detail_scale`, or `(world.x, world.z) * detail_scale` when
  `detail_world_uv`; world-UV normals use the world XZ frame). Takes the
  material-v2 shading branch even without a `normal_texture`; `detail_strength
  = 0` is flat (matches no detail within 1 LSB), `detail_normal = false`
  keeps the exact v0.13.0 luma overlay.
- **Recipe — façade brick relief from `facade` v0.5.0's 512² detail tile:**
  upload `facade.detail_normal_texture(style)` as linear RGBA8 repeat+mip
  (`texture_mip(rgba, w, h, false, true)`), then set
  `detail_texture = .Some(tile)`, `detail_normal = true`,
  `detail_world_uv = false`, `detail_strength ≈ 0.6–0.9` (0.8 reads brick
  relief at raking light without crunching the 1024² wall albedo),
  `detail_scale ≈ 4 * facade_floor_h_m / 2.4` (= **5.0** for 3 m floors; ≈
  `wall_height_m / 2.4` when the upper band is ~4 floors / ~12 m). `facade`
  `wall_fit` UVs span `u ∈ [0, bays/4]`, `v ∈ [-upper_floors/4, 0]` (4 bays ×
  4 floors per UV unit), so the vertical tile repeat is `4·floor_h /
  detail_scale` metres (2.4 m at scale 5.0 for 3 m floors) and the horizontal
  repeat is `4·bay_w / detail_scale` metres (≈ 2.0–2.9 m for 2.4–3.5 m bays —
  slightly anisotropic when `bay_w ≠ floor_h`). `detail_scale = 1/2.4` is the
  **world-UV** value for horizontal ground (vertical faces degenerate with
  world UV — use mesh UV for walls). Combine with `normal_texture` +
  `normal_strength` on the wall's own normal map for macro + micro relief.
  For terrain/ground the same flag works with `detail_world_uv = true` and
  `detail_scale = 1/tile_m`.
- 1 new headless Metal test in `tests/material3_tests.blood` (10 tests in that
  file; **119 total**): raking-light A/B (tilt toward/away), strength 0 flat,
  luma skipped (symmetric ±X tilt under a straight-on sun), neutral-normal
  identity, world-UV path, flag bit for normal mode, `BadInput` for
  `detail_strength` out of range in normal mode, plus bench delta in
  `mat3_orm_env`.
- Known issues **KI-53** (and updated KI-50/KI-51) in
  [docs/known-issues.md](docs/known-issues.md).

v0.13.0 adds **Wave 10 Phase 1 material/lighting v3**, with every default path
byte-identical to v0.12.0 (all existing pinned hashes unchanged; all new
uniform lanes are zero when off):
- **ORM map** `MeshOpts.orm_texture: Option<Texture>` (linear RGBA8, slot 5 /
  sampler 4, mesh UV): R AO multiplies **ambient + hemisphere only** (never
  sun/specular/env/translucency/emissive), G multiplies `opts.roughness`, B
  adds to `opts.metallic` (clamped), A spare. Activating ORM takes the
  material-v2 path; neutral ORM (255,255,0) renders within 1 LSB of no-ORM.
- **2D face-set environment** (reflections): `EnvAtlas` ← `env_atlas_new` /
  `env_atlas_add` / `env_atlas_blur`, `GpuContext.env_faces_upload(atlas) ->
  EnvFaceSet`, `set_env_faces(set)` / `clear_env_faces()` /
  `env_faces_enabled()`. Two `3*face_px × 2*face_px` atlases: sharp (sRGB) +
  pre-blurred rough (sRGB), face order 0 +X, 1 −X, 2 +Y, 3 −Y, 4 +Z, 5 −Z.
  Face chosen in MSL by the dominant reflection axis; roughness blends
  sharp → rough; Fresnel F0 from `specular`/`metallic`; env mode 2 overrides
  the analytic gradient context-wide. Capture helper `capture_env_faces(ctx,
  zenith, horizon, ground, sun_dir, face_px) -> (EnvFaceSet, ms)` (6 cube-face
  renders of the analytic dome → Srgba8 readback → upload) and
  `capture_env_atlas(...) -> (EnvAtlas, ms)` reuse a runtime custom shader;
  measured 2.8–3.4 ms wall for 6×128² dome-only capture (5–8 ms with app
  ground/horizon draws; spread 1 face/frame in the app).
- **Detail overlay** `MeshOpts.detail_texture: Option<Texture>` at texture
  slot 9 / sampler 7 (linear, mip/aniso capable), `detail_scale: f32` (> 0;
  default 1), `detail_strength: f32` in `[0,1]` (default 0.25),
  `detail_world_uv: bool` (default false): scalar luminance `dl = dot(sample,
  Rec.709)` modulates albedo by `max(1 + detail_strength * (2*dl - 1), 0)`
  (±`detail_strength`); world-UV samples `(world.x, world.z) * detail_scale`,
  else `mesh.uv * detail_scale`.
- **Aerial perspective** `MeshOpts.aerial: Option<Aerial>` (added in
  `g3d_mesh_fs` only; eye-distance fog is unchanged): `Aerial { colour,
  density, strength, height_scale, base_y, sun_hint }`; `od = density *
  strength * 0.5*(exp(-max(frag.y-base_y,0)/height_scale) +
  exp(-max(eye.y-base_y,0)/height_scale)) * eye_dist` (height factor 1 when
  `height_scale = 0`), `af = 1 - exp(-od)`, `inscatter = colour *
  (1 + sun_hint * max(dot(view_dir, sun_dir),0)^4)`, `outc =
  mix(outc, inscatter, af)` after post-light fog. `strength = 0` or density 0
  is byte-identical to off.
- **Wind sway** `MeshOpts.wind: Option<Wind>` `Wind { amp, freq, height, dir
  }` in all six vertex shaders (main, instanced, shadow depth, instanced
  shadow, AO depth, instanced AO depth) with one context time
  `GpuContext.set_time(t)` / `time()` (finite; default 0):
  `bend = clamp(local.y/height,0,1)^2`; phase = VS hash of the instance/model
  world translation (20-float instance record unchanged); `gust = sin(t*freq
  + phase) + 0.35*sin(t*freq*2.3 + phase*1.7 + 1)`; world XZ displacement
  `normalize(dir) * amp * bend * gust`. Shadow map and AO depth pre-pass use
  the same `opts.wind` + context time, so they follow automatically.
- **Backlight floor** `MeshOpts.backlight_floor: f32` (default 0, valid
  `[0,1]`): translucency transmission uses `trans_vis = max(sun_vis, floor)`
  (unshadowed fragments unchanged; shadowed foliage keeps a warm minimum).
- **Contact shadows** `Ao.full_res: bool` (default `false`, on `Ao`): full-res
  AO raw + blur textures and the AO factor also multiplies the **sun** term in
  both shading paths (ambient/hemi scaled as before), giving short-range
  contact shadows; recommended `radius_m ≈ 0.5`, `bias_m ≈ 0.01–0.02`,
  `samples 8–12`, `strength ≈ 0.35`, day-only. Half-res mode is byte-identical
  to v0.12.
- **Unified 160-float mesh uniform block** (`MESH_UNIFORM_FLOATS = 160`, 640
  bytes; `mesh_uniform_floats` gained trailing `time_s: f32`): 148..152
  `mat_params4 = (wind amp, freq, height, time)`, 152..156 `mat_params5 =
  (wind dir x, y, backlight_floor, extra flags bits 1 orm / 2 detail /
  4 detail_world_uv / 8 aerial / 16 ao_sun)`, 156..160 `mat_params6 = (aerial
  colour rgb, density*strength)`. Reclaimed always-zero `.w` lanes:
  75 `aerial_base_y`, 79 `detail_strength`, 87 `aerial_height_scale`, 95
  `aerial_sun_hint`, 103 `detail_scale`. `G3DDepthU` (AO/shadow depth) is 160
  bytes: model 16 + view_proj 16 + wind 8 floats. FFI: `gpu3d_draw_mesh`/`_inst`
  gained `orm_id, detail_id`; `gpu3d_draw_mesh_depth`/`_inst` gained
  `wind: [f32]`; `gpu3d_ao_compute` gained `full_res` before `strength`; new
  `gpu3d_ctx_set_env_faces`, `gpu3d_ctx_env_faces_info`, `gpu3d_ctx_set_time`,
  `gpu3d_ctx_time`. Texture slots: 0 albedo, 1 emissive, 2 shadow, 3 AO,
  4 normal, 5 ORM, 6 env sharp, 7 env rough, 8 reserved (interior mapping
  NO-GO, not implemented), 9 detail; samplers 0..7 (8 total; MSL budget is
  16).
- **Interior mapping is NOT implemented** (spike 0b NO-GO; slot 8 stays
  reserved; windows use the app mask fallback). **KI-27 note:** AO is
  density-limited for tiny mesh detail — add a 512² detail-normal tile (via
  `normal_texture` + `normal_strength`) for façade/terrain surface detail.
- 9 new tests in `tests/material3_tests.blood` (1 pure + 8 headless Metal):
  uniform layout/validation, ORM semantics, env face selection/Fresnel/
  roughness blend/capture/atlas, wind all-VS/determinism/shadow+AO follow,
  backlight floor, aerial perspective, detail overlay world-UV vs mesh-UV,
  `Ao.full_res` contact shadows, typed validation. Bench: new `mat3_*` scenes
  at 1280×880 (ORM+env, wind, full-res AO, Pcf.Wide; see BENCH.md).
- Known issues **KI-46..KI-52** in [docs/known-issues.md](docs/known-issues.md).

v0.12.0 adds **material model v2 + instanced draws** (Wave 9 Phase 1b), with
every default path byte-identical to v0.11.0 (three v0.10 hashes plus the
cutout and mip scene hashes re-pinned in `tests/material_tests.blood`):
- **MeshOpts material v2 fields** appended with neutral defaults:
  `normal_texture: Option<Texture>` (`.None`), `normal_strength: f32` (0),
  `roughness: f32` (1.0), `specular: f32` (0.0), `metallic: f32` (0.0),
  `env_reflect: f32` (0.0), `translucency: f32` (0.0). Validation
  (`mat_params_valid`) rejects non-finite/out-of-range values with `.BadInput`
  before GPU work on all lit draws.
- **Derivative cotangent normal maps:** the fragment shader builds a
  per-fragment TBN from `dfdx`/`dfdy` of world position and UV (Mikkelsen), no
  vertex tangents or mesh changes. `normal_texture` (RGB = `n*0.5+0.5` linear,
  sampled with its own mip/wrap sampler at `sampler(3)`, texture slot 4) is
  decoded to a tangent-space normal, XY scaled by `normal_strength`, and the
  shading normal is `normalize(geometric_normal + T*n.x + B*n.y)`.
- **GGX sun specular + metallic:** Trowbridge–Reitz NDF `D`, Smith/GGX
  geometry `G`, Schlick `F`, with `F0 = mix(0.04 * specular, albedo, metallic)`;
  diffuse is energy-conserving-ish `albedo * (1 - metallic) * Lambert`. Shadow
  visibility scales both the sun diffuse and sun specular.
- **Analytic sky environment reflection:** `GpuContext.set_env(zenith, horizon,
  ground, sun_dir)` stores linear-HDR sky bands + sun lobe context-wide;
  `R = reflect(-V, N)` samples `zenith→horizon→ground` plus a soft sun lobe,
  multiplied by `env_reflect` and Schlick Fresnel (grazing boost). Roughness
  blends toward the band average. `GpuContext.clear_env()` / `env()` round-trip
  the state; default is off (no cubemap/SSR/bounce).
- **Foliage translucency:** wrapped sun diffuse `max((N·L + 0.5*t)/(1 + 0.5*t),
  0)` plus back-lit transmission `albedo * sun * max(dot(-N, L), 0) * t`
  (`double_sided` keeps the back-face normal flip consistent).
- **Mesh uniform block 124 → 152 floats (608 bytes):** 7 appended float4s —
  `env_zenith+sun.x`, `env_horizon+sun.y`, `env_ground+sun.z`, `mat_params`
  (roughness, specular, metallic, translucency), `mat_params2` (normal_strength,
  env_reflect, env-enabled flag, instanced flag), `mat_params3` (camera xyz,
  has_normal_map), spare. **AO stays slot 82** (scales ambient+hemi only).
  `MESH_UNIFORM_FLOATS = 152`; `mesh_uniform_floats` gained `env`, `mat`,
  `cam_pos` (xyz), `instanced` parameters.
- **Instanced draws:** `InstanceBatch { id, count }` + `instance_batch_new()` /
  `instance_batch_add(mut b, model, tint, uv_flip)` builders (20 floats per
  instance: column-major Mat4 + linear tint RGB + uv_flip), `GpuContext.
  instance_batch(data)`, `InstanceBatch.release`. `RenderTarget.
  draw_mesh_instanced` (vertex shader `g3d_mesh_inst_vs` reads buffer(3),
  inverse-transpose cofactor normal transform for non-uniform scale, per-
  instance tint on top of `MeshOpts.tint`, `uv_flip` mirrors U before cutout
  sampling). Instanced shadow depth pass `ShadowMap.draw_mesh_instanced` and
  instanced AO pre-pass `RenderTarget.draw_mesh_depth_instanced` (depth
  passes ignore tint/material v2 and keep binary cutout). Pipeline cache keys
  gained an `instanced` variant so instanced and per-draw draws share one
  frame. Parity is byte-identical in the test scenes (0 differing pixels in
  all parity probes).
- 14 new tests: `tests/material_tests.blood` (10, 1 pure + 9 headless Metal)
  and `tests/instancing_tests.blood` (4 headless Metal); bench adds a material
  v2 studio comparison and a 200-tree instanced vs per-tree scene (both gated
  ≥ 30 fps; see BENCH.md). Probe sheet (scratch staged render, not in repo):
  backlit/ front-lit leaves, raking brick flat vs normal, sky-gradient glass
  tower + roughness spheres, day/dusk flat vs v2.

v0.11.0 adds **texture quality** (mipmaps + anisotropic filtering + 4× MSAA
alpha-to-coverage):
- **Mipmapped + anisotropic textures:** `MipMode { None, Linear, Aniso4,
  Aniso8 }`, `TextureOpts { w, h, srgb, wrap, mip }` / `TextureOpts.new(w, h)`
  (`srgb = true`, `wrap = false`, `mip = .None`), `GpuContext.texture_opts(rgba,
  opts)` and the shorthand `GpuContext.texture_mip(rgba, w, h, srgb, wrap)`
  (Aniso8). A mip upload allocates `mip_levels_for(w, h) =
  floor(log2(max(w, h))) + 1` levels (`+≈33 %` memory), uploads level 0, then
  generates the full chain on the GPU with a blit encoder
  (`generateMipmapsForTexture`); draws select a per-texture trilinear sampler
  with `maxAnisotropy` 1 (`Linear`) / 4 (`Aniso4`) / 8 (`Aniso8`) and the
  texture's clamp/repeat addressing. `Texture` gained `mip_levels` and
  `mip_mode` fields for inspection. Existing `texture` / `texture_wrapped` /
  `texture_from_png` stay `MipMode.None` with 1 level and identical sampling —
  defaults are byte-identical to v0.10.0 (three pinned hashes + a `MipMode.None`
  `texture_opts` scene equals the v0.10 `texture` hash byte for byte).
- **Alpha-to-coverage:** `MeshOpts.alpha_to_coverage: bool` (default `false`).
  On a 4× MSAA target (`TargetOpts.samples = 4`, `Rgba16f`) the mesh pipeline
  sets `MTLRenderPipelineDescriptor.alphaToCoverageEnabled = YES`, the fragment
  shader suppresses the alpha-test discard and writes `alpha = albedo.a *
  MeshOpts.alpha`, and hardware turns that alpha into per-sample coverage
  (resolved pixels hold intermediate coverage instead of binary cut edges). On
  a 1× target the request degrades to the v0.10 `alpha_test`/`alpha_cutoff`
  cutoff (forces `alpha_test` on; byte-identical to cutoff); shadow and AO
  depth passes always keep the binary cutoff. Pipeline cache keys include the
  effective A2C flag + sample count; per-draw flags still ride the v0.10
  `float4` at fragment buffer 2 (`mf = [alpha_test, alpha_cutoff, double_sided,
  a2c]`) — the 124-float uniform block and v0.10 `MeshOpts` layouts are
  untouched (struct-literal consumers must add `alpha_to_coverage`).
- 10 new tests in `tests/mip_tests.blood` (1 pure + 9 headless Metal); the
  release bench gate adds a 576-card cutout field comparing no-mip vs
  mip+Aniso8 vs mip+Aniso8+A2C (all ≥ 30 fps; see BENCH.md).

v0.10.0 adds an **alpha-tested cutout + double-sided lit-mesh material**
(needed for textured foliage cards and bark): `MeshOpts.alpha_test` (default
`false`), `MeshOpts.alpha_cutoff` (default `0.5`, valid finite `[0,1]`, else
`.BadInput` before any GPU work in all three draw paths) and
`MeshOpts.double_sided` (default `false`). With `alpha_test` the mesh fragment
shader samples the albedo texture (RGBA, sRGB decode on RGB only; alpha is
straight linear) and calls `discard_fragment()` when the sampled **texture
alpha** `< alpha_cutoff` (raw `albedo.a`; independent of `MeshOpts.alpha` and
`tint`). Blending stays disabled unless `blend_alpha` is also set —
opaque-with-cutout. With `double_sided` the draw is not back-face culled
(`cullMode = none`, overriding `cull_back`) and back-facing fragments negate
their shading normal via `[[front_facing]]`, so cards light correctly from both
sides. The same flags apply in the **shadow depth pass** (`ShadowMap.draw_mesh`
samples albedo + discards below the same cutoff, and casts from both faces when
`double_sided`) and in the **AO depth pre-pass** (`RenderTarget.draw_mesh_depth`
discards cutout texels and disables culling for `double_sided`). The 124-float
mesh uniform block is unchanged: per-draw flags/cutoff travel as a separate
`float4` (`[alpha_test, alpha_cutoff, double_sided, 0]`) via `setFragmentBytes`
at fragment buffer 2; pipeline cache keys include `alpha_test` and
`double_sided` for the mesh, shadow and depth pipelines. Defaults leave every
v0.1–v0.9 output byte-identical (three pre-change v0.9.0 scene hashes asserted
exactly; existing tests pass unmodified). Cutout cards vs opaque release probe:
within run-to-run noise (576-card 50 %-cutout scene 1280×880, both >500 fps; see
BENCH.md).

v0.9.0 adds **point-cloud motion** (per-frame animation of static point clouds
without rebuilding buffers): `PointOpts.model: geom.Mat4` (identity default,
same semantics as `MeshOpts.model`: `clip = view_proj * model * float4(pos,1)`)
and `PointOpts.cyl_spin: Option<CylSpin>` — a cylindrical differential spin
evaluated in the point vertex shader on the local XZ plane: `r = sqrt(x²+z²)`,
`omega_r = v_flat*r/sqrt(r²+r_core²)/max(r, r_floor)`,
`ang = theta_scale_rad * mix(omega_p, omega_r, diff)`,
`(x', z') = (cos·x − sin·z, sin·x + cos·z)`, `y' = y`; the spin applies to
local coordinates **before** `model`. `diff = 0` is a rigid Y rotation (same
point map as `geom.Mat4.rotation_y(-ang)` on the positions); `diff` mixes
rigid → differential. So a rotating baked galaxy/pattern and the Milky Way
DIFFERENTIAL toggle both need only uniform updates, never a point re-upload.
`CylSpin { theta_scale_rad, omega_p, v_flat, r_core, r_floor, diff }`
(`@derive(Copy)`), `CylSpin.new(...)`, `CylSpin.default()` (theta 0, omega_p 1,
v_flat 1, r_core 1, r_floor 0.08, diff 0), `cyl_spin_valid`, `cyl_spin_omega_of`,
`cyl_spin_angle`, `cyl_spin_apply`, and `point_uniform_floats` (the 32-float /
128-byte point uniform block at buffer 2: v0.1 slots 0..8 unchanged, model
8..24, spin 24..30, flags `spin_on` 30 / `model_identity` 31). Draw validation
rejects non-finite model entries and invalid `CylSpin` settings (`r_core > 0`,
`r_floor > 0`, `diff` in `[0, 1]`, all fields finite) with `.BadInput` before
any GPU work. Defaults take the v0.8 arithmetic path literally unchanged
(`PointOpts.default()` renders byte-identical to v0.8; existing tests pass
unmodified) and the mesh 124-float uniform block is untouched. Bench unchanged
(see BENCH.md).

v0.8.0 adds **SSAO** (generic; no post multiply on the lit colour): a depth
pre-pass (`RenderTarget.draw_mesh_depth`: mesh depth-only draw with colour
writes masked), `GpuContext.ao_pass()` → `AoPass.compute(pass, rt, cam, ao)`
(half-res 12-sample Hammersley hemisphere AO from depth, depth-derived normals
with edge guard, hard radius cutoff + 0.8·r fade, 4×4 depth-aware bilateral
blur, full-res apply with background → AO 1), `Ao { radius_m = 2.0, strength =
0.6, bias_m = 0.03, samples = 12, edge_guard = true }` and `MeshOpts.ao =
false` — when `true`, the forward lit-mesh fragment shader samples the
target's bound full-res AO texture at its pixel UV and multiplies **only the
ambient + hemisphere terms** by `mix(1, ao, strength)` (sun, shadows and
emissive are untouched; the AO-off path `params.z = 0` is byte-identical to
v0.7). `AoPass.compute` requires a `depth_readable` target with a completed
frame (`.UnsupportedFormat` / `.FrameState` otherwise), validates settings
(`.BadInput` for samples outside 1..=16, radius ≤ 0, bias < 0, strength outside
[0,1] or NaN), and binds the AO result to the target; `RenderTarget.set_ao`
clears/restores it. `AoPass.release`, `AoPass.gpu_ms_last`. AO is half-res
(640×440 at 1280×880; raw 2.25 MB + blur 2.25 MB + full-res 9 MB RGBA16F) and
measured **0.37–0.42 ms GPU** for compute (+ ~0.07 ms pre-pass, ~0.08–0.10 ms
forward mesh pass; combined 0.46–0.58 ms GPU / 1.38–1.72 ms wall at
1280×880 on the M4, see BENCH.md). Limits: AO does not apply to `CustomShader` fullscreen output,
textured quads or point sprites; no G-buffer normals (depth-derived normals +
edge guard; thin-geometry halos remain a documented KI); AO needs the
pre-pass to include every forward mesh that writes depth; one `AoPass` per
target size.

v0.7.0 adds the **HDR image-quality pass** (whole-scene HDR is the planned
consumer flow; the library stays generic):

- **Targets and 4× MSAA:** `TargetOpts { w, h, format, samples, depth_readable }`
  and `ctx.target_opts(opts) -> RenderTarget fails { GpuError }`. `samples` is
  1 or 4 (4× only on `Rgba16f`): the frame renders into multisample colour +
  `Depth32Float` textures and resolves (`MTLStoreActionMultisampleResolve`)
  into single-sample textures exposed as the target's colour texture (post
  input / `texture_ptr`). `depth_readable = true` keeps depth (`Store` at 1×;
  resolves depth at 4×) and enables `rt.readback_depth_f32() -> Vec<f32>`.
  Pipeline cache keys include the sample count; `target`/`target_with_format`
  keep their single-sample, non-readable-depth behaviour byte-identically.
- **`PostChain`** (`ctx.post_chain()`, `chain.process(hdr, out, settings)`,
  `PostSettings { exposure = 1.0, bloom_enabled = true, bloom_strength = 0.55,
  bloom_radius = 0.8, bloom_threshold = 0.85, alpha_mode = .SceneAlpha }`,
  `AlphaMode { SceneAlpha, HaloDilate }`): reads an `Rgba16f` target (1× or 4×
  MSAA resolved colour) and writes an `Srgba8` target of the same size in one
  command buffer — UnrealBloom (three r160) structure: half-res bright pass
  with Rec.601 luma and `smoothstep(threshold, threshold + 0.01, luma)` knee,
  5 mip levels (sizes `ceil(prev/2)`) with separable Gaussian blur `K = [3, 5,
  7, 9, 11]` and coefficients `0.39894·exp(-0.5 i²/K²)/K`, composite
  `scene + strength · Σ_i mix(f_i, 1.2 − f_i, radius) · V_i` with `f = {1.0,
  0.8, 0.6, 0.4, 0.2}`, then `exposure / 0.6`, the exact three-r160
  `ACESInputMat` / `RRTAndODTFit` / `ACESOutputMat` and `saturate` — written as
  **linear ACES into `Srgba8`** (hardware sRGB encode). `bloom_enabled = false`
  skips the bright/blur passes (ACES-only). `HaloDilate` writes
  `max(scene.a, saturate(luma(bloom) · bloom_strength))` with
  `bloom = Σ_i mix(f_i, 1.2 − f_i, radius) · V_i` (Rec.601 luma, gain `k = 1.0`;
  equals `SceneAlpha` when bloom is disabled). The `Srgba8` output reads back
  and presents through `pkg/ui` like any other target (closes the old
  "Rgba16f has no readback/presentation" limit; present the post output, not
  the HDR scene target).
- **`CustomShader`:** `ctx.custom_shader(msl_source, uniform_floats)` compiles
  a runtime MSL string (fixed `vertex_main` / `fragment_main` for a fullscreen
  triangle; `MTLMathModeSafe`, fast math off) once per context;
  `rt.draw_custom_fullscreen(shader, uniforms)` draws it inside the open frame
  into the active colour attachment (Srgba8, Rgba16f or 4× MSAA Rgba16f) with
  the float4 uniform block bound via `setFragmentBytes` at fragment buffer 0 —
  no depth test/write, culling off, blending off, alpha written. Compile and
  pipeline failures are typed: `GpuError.Shader { stage: ShaderStage, message }`
  with `.Input` / `.Vertex` / `.Fragment` / `.Pipeline` and Metal's diagnostic
  text; `uniform_floats` must be a multiple of 4 and ≤ 128 floats, and
  `uniforms.len()` must equal it (validated before any GPU call).
- **Shadow `Pcf` option:** `ShadowConfig.pcf: Pcf = .Normal` with
  `Pcf { Normal, Wide }`. `.Normal` is the v0.6 3×3 axis-aligned kernel
  (bit-identical default, flag 0 in `params.w`); `.Wide` is a 5×5 rotated-tap
  kernel (25 taps on a 45°-rotated grid with 1/√2 per-axis spacing, up to
  2√2 texels from centre; 26 shadow levels) with the same bias / normal-bias /
  slope-bias logic — a wider, softer penumbra (measured 520 vs 274 penumbra
  pixels at 128×128).

v0.6.0 adds **directional shadow mapping**: `ShadowConfig { light_view_proj,
map_size, bias, normal_bias, slope_bias }`, a context-owned square `Depth32Float`
`ShadowMap` (`ctx.shadow_map(cfg)`, depth-only pass `begin` / `draw_mesh` /
`end`), `RenderTarget.set_shadow(Option<ShadowMap>)` and per-mesh
`MeshOpts.cast_shadow` / `MeshOpts.receive_shadow` flags. Main-pass lit meshes
project the receiver (normal-biased) through the orthographic light matrix,
sample the shadow map with a 3×3 manual PCF comparison (bias + a slope-scaled
bias term that pulls grazing receivers toward the light), and multiply **only**
the directional sun term by the visibility factor (ambient, hemisphere and
emissive untouched; outside the light frustum stays lit). The lit-mesh uniform
block grew from 104 to 124 floats (adds `light_view_proj` + `shadow_params`);
`ortho_projection(half_w, half_h, near, far)` builds the orthographic light
projection. Defaults (no `set_shadow`) leave every v0.1–v0.5 draw byte-identical.

v0.5.0 adds a **hemisphere ambient** term (`Hemi { sky, ground }`,
`MeshOpts.hemi: Option<Hemi>`; the light sum gains
`mix(ground, sky, n.y * 0.5 + 0.5)` from the fragment normal, like a Three.js
`HemisphereLight`) and a **pre-light aerial fade** (`Fog.pre_light`,
`Fog.new_pre_light`: `albedo = mix(albedo, fog.colour, factor)` before `tint`
and lighting, with emissive scaled by `1 - factor` — the Three.js
`applyAerialFade` order; the v0.4 post-light mix stays the default). The
lit-mesh uniform block grew from 96 to 104 floats (`hemi_sky`, `hemi_ground`,
`fog_params.z` = pre-light flag) and `mesh_uniform_floats` takes `hemi`.
Existing behaviour is unchanged with the default options (`hemi = .None`,
`Fog.new`).

v0.4.0 adds **per-mesh tint** (`MeshOpts.tint`, a linear albedo multiplier like
Three.js `material.color`), **aerial fog** (`Fog { colour, near, far }`,
`MeshOpts.fog: Option<Fog>`; `smoothstep(near, far, eye_dist)` mixing the
shaded colour toward `colour`) and **repeat-addressed textures**
(`GpuContext.texture_wrapped`; the mesh sampler wraps instead of clamping so
UVs tile). The lit-mesh uniform block grew from 68 to 96 floats (adds `view`,
`tint`, `fog_color`, `fog_params`) and `mesh_uniform_floats` takes `view`,
`tint` and `fog`. Existing behaviour is unchanged with the default options
(`tint = [1,1,1]`, `fog = .None`, clamp textures).

v0.3.0 adds **UV sub-rect quads** (`UvRect`, `QuadOpts.uv`; sample one cell of
a texture/atlas without re-uploading), **free-corner quads**
(`draw_textured_quad_corners`: four explicit corner pixels, so textured cell
grids share exact corners and tile without affine-parallelogram seams) and
fixes **premultiplied Screen** (the screen source is now
`rgb * texture_alpha * opacity`, so alpha-keyed textures screen over a
transparent target exactly like a canvas overlay; opaque textures are
unchanged).

v0.2.0 adds **round soft point sprites** (radial falloff, transparent quad
corners; additive and over modes) and pins the **point alpha contract**
(`colors[3]` is the composited alpha; `alphas` is a length-validated,
value-ignored companion). Sprite quads keep their v0.1 size/apparent diameter;
centres keep their exact v0.1 colour.

- Bench numbers: [BENCH.md](BENCH.md) — 200k points 2.2–2.9 ms/frame (342–453
  fps wall), 280k points 2.95–3.15 ms/frame (317–339 fps wall), 51,200-triangle
  textured sphere 0.30–0.38 ms/frame (2.6–3.4k fps wall) at 1280×880 on Apple
  M4. v0.7.0 HDR bench: 4× MSAA RGBA16F post-only 0.92–1.23 ms frame
  (0.49–0.70 ms GPU, ~810–1080 fps wall) and scene (sphere + bright points) +
  post 1.28–2.70 ms frame (0.56–1.32 ms GPU, ~371–778 fps wall). v0.8.0 SSAO
  bench: pre-pass 0.31–0.35 ms frame (0.07 ms GPU), AO compute 0.75–0.82 ms
  frame (0.37–0.42 ms GPU), forward AO mesh pass 0.39–0.43 ms frame
  (0.08–0.10 ms GPU), combined pre-pass + AO + forward 1.38–1.72 ms frame
  (0.46–0.58 ms GPU, ~580–726 fps wall; AO changed 13,177 pixels at
  1280×880). Gate: ≥ 30 fps. v0.9.0 point model + cylindrical spin (identity
  default skips both blocks) leaves the bench unchanged: fresh-copy release
  200k points 2.34 ms (427 fps), 280k points 3.23 ms (309 fps), mesh 0.33 ms,
  AO combined 1.52 ms — gate PASS. v0.10.0 cutout probe (576 overlapping
  50 %-cutout cards, 1280×880, 30 frames, scratch release probe not in the
  gate): opaque vs alpha-tested differs within run-to-run noise (0.42–1.05 vs
  0.31–0.67 ms GPU across five runs, both >540 fps wall; see BENCH.md).
  v0.11.0 mip/aniso/A2C bench (576-card leaf cutout field, 4× MSAA Rgba16f +
  PostChain ACES-only, 1280×880, release, 30 frames + 3 warm-up, fresh
  workspace copy): no-mip cutoff 0.88 ms wall / 0.37 ms GPU (1,139 fps),
  mip+Aniso8 cutoff 0.90 ms / 0.37 ms GPU (1,115 fps), mip+Aniso8+A2C 1.00 ms
  / 0.48 ms GPU (1,000 fps) — gate PASS (see BENCH.md for the full run).
  v0.12.0 material v2 studio (10 draws: brick wall + normal, ground, 4
  roughness spheres, glass sphere, 5 leaf cards; 1280×880, 30 frames): Lambert
  baseline 0.405 ms wall / 0.120 ms GPU (2,470 fps) vs material v2 0.630 ms
  wall / 0.310 ms GPU (1,588 fps), delta +0.225 ms wall / +0.190 ms GPU;
  200-tree instanced bench (4 variants × 50, 1008 tris/tree, 201,600 tris,
  400 per-tree draws vs 8 instanced draws): per-tree 2.389 ms wall / 1.485 ms
  GPU (419 fps), instanced 1.482 ms wall / 1.156 ms GPU (675 fps), speedup
  1.61× wall / 1.28× GPU — both ≥ 30 fps (fresh workspace copy; see BENCH.md).
  v0.14.0 bench scenes (release, 1280×880; host load 2.87–3.13, GPU in-buffer
  numbers are the stable signal — see BENCH.md for both runs): SSR scene-post
  delta GPU median 0.13–0.16 ms (12 steps), 0.15–0.17 ms (24), 0.23–0.32 ms
  (48) vs the base scene+post frame (gate ≤ +0.7 ms PASS; off max diff 0);
  parallax layer B +0.010 ms/draw, 8-tap parallax −0.003..+0.000 ms/draw,
  16-tap +0.011–0.015 ms/draw (8 full-screen draws); flutter +0.009–0.016
  ms/draw sway, +0.014–0.037 ms/draw flutter (576 cards, 4 draws); all scenes
  ≥ 30 fps wall (gate PASS).
- Known limits and the defect ledger: [docs/known-issues.md](docs/known-issues.md).

## Consumer requirements (FFI + providers)

`gpu3d` ships C/ObjC code, so its consumers opt in:

```blood
// consumer package.blood
Package {
    ...
    deps: [
        Dep { name: "gpu3d", allow_ffi: true }            // plus "geom", "png", ... as used
        // for ui_bridge / golden captures also: ui (.Blood, allow_ffi, allow_callbacks), golden
    ]
    ffi: Ffi { symbols: ["gpu3d_*"] }
}
```

App/test roots that touch the GPU list the extern services in `provide`:

```blood
provide { std.sys.Host, gpu3d.GpuMetal } { ... }                     // offscreen only
provide { std.sys.Host, ui.WindowHost, ui.MacUnsafeHost, gpu3d.GpuMetal } { ... }   // + ui_bridge
```

- Every GPU function in the API declares `needs { gpu3d.GpuMetal }`.
- `ui_bridge.blood` additionally declares `needs { ui.WindowHost, ui.MacUnsafeHost }`
  (the verified grant recipe; no workspace `Grant` is needed — the app root
  provides `ui.MacUnsafeHost` alongside `ui.WindowHost`). The `ui` dep needs
  `allow_ffi: true, allow_callbacks: ["blood_ui_live_relayout_cb"]`.
- Pure modules (`camera.blood`, `pack.blood`) have **no** `needs` — they compile
  and test without Metal, and `grep -rn "needs" src/camera.blood src/pack.blood`
  is empty.

## API

All items live in `namespace gpu3d`. Handles (`GpuContext`, `RenderTarget`,
`PointCloud`, `Mesh`, `Texture`) are small values; the context owns the Metal
objects.

### Context, targets, frames (`src/context.blood`, `src/metal_ffi.blood`)

| Signature | Meaning |
| --- | --- |
| `GpuContext.new() -> GpuContext fails { GpuError }` | Create a Metal context (`MTLCreateSystemDefaultDevice()` + command queue). No shader compile until first draw. |
| `GpuContext.drop(mut ctx: GpuContext)` | Release the context and all objects still in it. |
| `GpuContext.target(ctx, w: u64, h: u64) -> RenderTarget fails { GpuError }` | `RGBA8Unorm_sRGB` colour target + `Depth32Float` depth. `.BadInput` for zero size, `.TooLarge { w, h }` past limits. |
| `GpuContext.target_with_format(ctx, w, h, format: TargetFormat) -> RenderTarget fails { GpuError }` | Same with `TargetFormat.Srgba8` or `TargetFormat.Rgba16f` (linear half-float HDR scene target for `PostChain`). |
| `TargetOpts { w, h, format, samples, depth_readable, depth_only, velocity }` (`@derive(Copy)`), `TargetOpts.new(w, h)` (v0.7.0; `depth_only` v0.18.0; `velocity` v0.19.0) | Target creation options: `TargetOpts.new(w, h)` = `Srgba8`, `samples` 1 (`TARGET_SAMPLES_1X`), `depth_readable` false, `depth_only` false, `velocity` false. `depth_only = true` allocates a 1× `Depth32Float` with **no colour texture** (see `GpuContext.depth_target`). `velocity = true` adds the `RG16F` MRT attachment (`RenderTarget.velocity_bytes() == w*h*4`; `depth_only` + `velocity` is `.BadInput`). `samples` accepts `1` or `4` (`TARGET_SAMPLES_4X`); `depth_readable` enables depth sampling/readback. |
| `GpuContext.target_opts(ctx, opts: TargetOpts) -> RenderTarget fails { GpuError }` (v0.7.0) | Creates a target from `TargetOpts`: 4× MSAA (Rgba16f only) renders into multisample colour + `Depth32Float` and resolves into single-sample textures (colour always; depth when `depth_readable`); `depth_readable` sets `Depth32Float` ShaderRead and `Store` at 1×. Fails `.BadInput` (zero size, sample count not 1/4), `.UnsupportedFormat` (4× on `Srgba8` or no 4× support), `.TooLarge { w, h }`. `RenderTarget` exposes `samples: u64` and `depth_readable: bool`. |
| `RenderTarget.readback_depth_f32(rt) -> Vec<f32> fails { GpuError }` (v0.7.0) | Reads `w * h` f32 NDC depths (0 near .. 1 far, row-major top-to-bottom) from a target created with `depth_readable = true` (4× reads the resolved depth). `.UnsupportedFormat` when depth is not readable, `.FrameState` while open / before the first frame. |
| `RenderTarget.release(rt) fails { GpuError }` | Free the target textures (fails `.FrameState` while a frame is open, `.BadHandle` on double release). |
| `RenderTarget.begin_frame(rt, clear: [f32; 4], clear_depth: f32) fails { GpuError }` | Clear colour (linear RGBA) and depth (1.0 = far) and open the frame. |
| `RenderTarget.end_frame(rt) fails { GpuError }` | Close the encoder, commit one command buffer, **wait until the GPU completes**, record GPU time. |
| `RenderTarget.gpu_ms_last(rt) -> f64` | GPU time of the last completed frame (ms) from `MTLCommandBuffer.GPUStartTime`/`GPUEndTime` (0.0 when unavailable). |
| `GpuContext.gpu_ms_last(ctx) -> f64` | Same value at context level. |
| `RenderTarget.texture_ptr(rt) -> u64` | Raw `MTLTexture` pointer for the presentation bridge; 0 for a bad handle. |
| `TargetFormat { Srgba8, Rgba16f }` | Target colour formats. |
| `GpuError` | Typed failures: `NoDevice`, `BadInput`, `TooLarge { w, h }`, `OutOfMemory`, `BadHandle`, `UnsupportedFormat`, `ShaderCompile` (built-in library), `Shader { stage: ShaderStage, message }` (custom shader compile/pipeline, v0.7.0), `Pipeline`, `ReadbackFailed`, `FrameState`, `GpuFailure`. `GpuError` is `Eq`/`Show` (not `Copy` since v0.7.0 because of the `str` message). `ShaderStage { Input, Vertex, Fragment, Pipeline }`. |
| `MAX_TARGET_DIM: u64 = 16384`, `MAX_TARGET_PIXELS: u64 = 67_108_864`, `MAX_POINTS: u64 = 20_000_000`, `TARGET_SAMPLES_1X = 1`, `TARGET_SAMPLES_4X = 4` | Limits (see Limits). |

### Buffers and textures (`src/buffers.blood`)

| Signature | Meaning |
| --- | --- |
| `GpuContext.point_cloud(ctx, positions: [f32], colors: [f32], sizes: [f32], alphas: [f32]) -> PointCloud fails { GpuError }` | Upload `n` points: `positions` = `3n` `(x,y,z)`, `colors` = `4n` linear `(r,g,b,a)` straight alpha, `sizes` = `n` pixel diameters, `alphas` = `n`. **Composited per-point alpha is `colors[3]`**; `alphas` is a length-validated companion only (values ignored; never multiplied into `colors[3]`). |
| `GpuContext.point_cloud_uniform(ctx, positions: [f32], colors: [f32], size: f32, alpha: f32) -> PointCloud fails { GpuError }` | Same with shared size/alpha; `colors` = `3n` linear RGB. |
| `PointCloud.release(cloud, ctx) fails { GpuError }` | Free the point buffer **immediately** (v0.17.0 contract): the handle leaves the context registry at once and does not defer to the GPU. Keep the handle alive until the last command buffer referencing it has completed (`end_frame`/`ShadowMap.end` return after waiting; with an open `FrameBatch`, only after `batch_end`) — releasing mid-frame/mid-batch can let a queued draw read a freed/recycled buffer (Wave 14 night-flash root cause; the size clamp is the other half, KI-71). No library-side deferred release yet. |
| `GpuContext.mesh(ctx, positions: [f32], normals: [f32], uvs: [f32], indices: [u32]) -> Mesh fails { GpuError }` | Upload an indexed triangle mesh: `positions`/`normals` `3n`, `uvs` `2n`, `indices` non-empty multiple of 3, all `< n`. |
| `Mesh.release(mesh, ctx) fails { GpuError }` | Free vertex + index buffers. |
| `GpuContext.texture(ctx, rgba: [u8], w: u64, h: u64, srgb: bool) -> Texture fails { GpuError }` | Upload row-major RGBA8 (`w*h*4` bytes) as 2D texture. `srgb = true` → `RGBA8Unorm_sRGB` (samples decode to linear); `false` → `RGBA8Unorm` (raw). |
| `GpuContext.texture_from_png(ctx, img: png.Image, srgb: bool) -> Texture fails { GpuError }` | Upload a decoded RGBA8 image. |
| `GpuContext.texture_wrapped(ctx, rgba: [u8], w: u64, h: u64, srgb: bool) -> Texture fails { GpuError }` (v0.4) | Same as `texture` but the mesh sampler uses **repeat** addressing on both axes (UVs beyond `[0,1]` tile the texture). Used as albedo or emissive map; mesh draws pick the repeat sampler when either bound map is wrapped. |
| `MipMode { None, Linear, Aniso4, Aniso8 }` (`@derive(Copy, Eq, Show)`, v0.11.0) | Texture filtering mode: `None` = 1 level + v0.10 linear clamp/repeat sampler (default, byte-identical); `Linear` = full mip chain + trilinear (`maxAnisotropy` 1); `Aniso4` / `Aniso8` = full mip chain + anisotropic filtering 4× / 8×. |
| `mip_levels_for(w: u64, h: u64) -> u64` (v0.11.0, pure) | `floor(log2(max(w, h))) + 1` mip levels for a `w × h` texture (1×1 → 1, 4×4 → 3, 16×16 → 5, 64×16 → 7, 1024² → 11); returns 1 for a zero dimension. Matches the upload path (`mip_levels` on `Texture`). |
| `TextureOpts { w, h, srgb, wrap, mip: MipMode }` (`@derive(Copy)`), `TextureOpts.new(w, h)` (v0.11.0) | Upload options for `texture_opts`. `TextureOpts.new(w, h)` = `srgb = true`, `wrap = false`, `mip = .None` (same as `texture(rgba, w, h, true)`). |
| `GpuContext.texture_opts(ctx, rgba: [u8], opts: TextureOpts) -> Texture fails { GpuError }` (v0.11.0) | Upload from `TextureOpts`: same validation as `texture` (`.BadInput` zero dims / wrong byte count, `.TooLarge { w, h }`). `mip = .None` routes to the v0.10 upload unchanged; a mip mode allocates `mip_levels_for(w, h)` levels (`OGpu3d` bridge `gpu3d_tex_new_mip`, `+≈33 %` memory), uploads level 0, then generates the chain with a blit encoder (`generateMipmapsForTexture`, committed + waited). |
| `GpuContext.texture_mip(ctx, rgba: [u8], w: u64, h: u64, srgb: bool, wrap: bool) -> Texture fails { GpuError }` (v0.11.0) | Shorthand for `texture_opts` with `mip = .Aniso8` (full mip chain + trilinear + 8× anisotropy, `wrap` selects repeat vs clamp). |
| `Texture.release(tex, ctx) fails { GpuError }` | Free the texture. |
| `PointCloud { id, count }`, `Mesh { id, vertex_count, index_count }`, `Texture { id, w, h, srgb, mip_levels, mip_mode }` | Handle structs (`@derive(Copy, Eq, Show)`). `Texture` gained `mip_levels: u64` (1 for non-mip textures) and `mip_mode: MipMode` in v0.11.0 (struct-literal consumers must add both). |

### Camera and orbit (pure; `src/camera.blood`)

Right-handed, Y up, Metal clip space (NDC x/y in `[-1, 1]`, z in `[0, 1]`,
near → 0, far → 1) via `geom.Mat4.look_at` + `geom.Mat4.perspective`. No
services, no allocation.

| Signature | Meaning |
| --- | --- |
| `Orbit { yaw, pitch, dist, target }` (`@derive(Copy)`) | Orbit state: radians, distance, `geom.Vec3` target. `yaw = 0, pitch = 0` puts the eye at `target + (0,0,dist)`; positive `yaw` swings toward +X, positive `pitch` raises toward +Y. |
| `Orbit.new(yaw, pitch, dist, target) -> Orbit`, `Orbit.default() -> Orbit` | Constructors (default: yaw 0, pitch 0.35, dist 4, origin). |
| `Orbit.eye(o) -> geom.Vec3` | Eye position `target + dist*(cos(pitch)sin(yaw), sin(pitch), cos(pitch)cos(yaw))`; pitch clamped to ±`MAX_PITCH_RAD` (1.5 rad), dist at least 0.001, NaN angles → 0. |
| `Camera { eye, target, up, fov_y_rad, near, far }` | Perspective camera. |
| `Camera.new(eye, target, up, fov_y_rad, near, far) -> Camera` | Struct constructor. |
| `orbit_camera(o: Orbit, fov_y_rad, near, far) -> Camera` | Camera from an orbit (up `(0,1,0)`). |
| `Camera.view(cam) -> geom.Mat4` | `look_at(eye, target, up)`. |
| `Camera.projection(cam, aspect: f32) -> geom.Mat4` | Metal-convention `perspective`. |
| `Camera.view_projection(cam, aspect: f32) -> geom.Mat4` | `projection * view`. |
| `Camera.project(cam, aspect, w, h, p: geom.Vec3) -> Option<(f32, f32)>` | World point → viewport pixels `(x, y)` (top-left origin, y down). `.None` when behind the eye or non-finite. |
| `Camera.screen_ray(cam, px, py, w, h) -> (geom.Vec3, geom.Vec3)` | Picking ray `(origin = eye, unit direction)` through a pixel. |
| `MAX_PITCH_RAD: f32 = 1.5` | Orbit pitch clamp. |

### Drawing (`src/draw.blood`)

Draw calls encode into the frame opened by `rt.begin_frame` and require
`rt.end_frame`. Draw order is submission order.

| Signature | Meaning |
| --- | --- |
| `PointOpts { additive, size_scale, fade, attenuate, ref_dist, model, cyl_spin }`, `PointOpts.default()` | Defaults: additive true, size_scale 1, fade 1, attenuate false, ref_dist 1, **model identity** (v0.9.0), **cyl_spin `.None`** (v0.9.0). `model` is the per-draw column-major `geom.Mat4` applied before view-projection (`clip = view_proj * model * float4(local, 1)`; same semantics as `MeshOpts.model`; every entry must be finite or `.BadInput`). `cyl_spin` is an optional `CylSpin` evaluated in the point vertex shader on local `(x, z)` **before** `model` (see Point motion). |
| `RenderTarget.draw_points(rt, cloud, cam, opts: PointOpts) fails { GpuError }` | Instanced screen-facing quads: one quad per point, `size * size_scale` pixels wide and tall (times `ref_dist / clip_w` when `attenuate`; clamped at `clip_w = 1e-4`), centred on the projected point. **v0.17.0 (KI-71):** after scale/attenuation a non-finite `size_px` (NaN/±Inf) becomes 0 and the result is clamped to `[0, POINT_SIZE_MAX_PX]` (2048 px) in `g3d_points_vs`; size 0 draws nothing. **v0.2 round soft sprite:** quad-local radius `r = length(corner)` (`corner` in `[-1,1]^2`) drives `intensity = 1 - smoothstep(0.55, 1.0, r)` (`1.0` for `r <= 0.55`, `0` at `r = 1`); `r > 1` is discarded so quad corners are transparent. Premultiplied output `(rgb * a, a) * intensity` with `a = colors[3] * fade`. Additive: `rgb*a*intensity + dst`; non-additive: straight-alpha over with coverage `a*intensity`. No depth test/write. |
| `Fog { colour: [f32; 3], near: f32, far: f32, pre_light: bool }` (`@derive(Copy)`), `Fog.new(colour, near, far)` (v0.4), `Fog.new_pre_light(colour, near, far)` (v0.5) | Linear aerial fog for lit meshes: factor `smoothstep(near, far, eye_dist)` where `eye_dist = length((view * model * position).xyz)`. `pre_light = false` (`Fog.new`): the shaded colour mixes toward `colour` after lighting. `pre_light = true` (`Fog.new_pre_light`, v0.5, Three.js `applyAerialFade`): the sampled albedo mixes toward `colour` **before** `tint` and lighting and emissive is scaled by `1 - factor`. `colour` is linear RGB; eye distance <= near has factor 0, >= far factor 1. |
| `Hemi { sky: [f32; 3], ground: [f32; 3] }` (`@derive(Copy)`), `Hemi.new(sky, ground)` (v0.5) | Hemisphere ambient for lit meshes (Three.js `HemisphereLight`): the light sum gains `mix(ground, sky, n.y * 0.5 + 0.5)` from the normalized fragment normal. Both triples are linear RGB already scaled by the caller's intensity (scale by `intensity / π` to match physically-based shading). |
| `MeshOpts { model, albedo, emissive_map, sun_dir, sun_color, ambient, emissive, tint, fog, hemi, emissive_strength, alpha, blend_alpha, cull_back, depth_test, cast_shadow, receive_shadow, ao, alpha_test, alpha_cutoff, double_sided, alpha_to_coverage, normal_texture, normal_strength, roughness, specular, metallic, env_reflect, translucency, orm_texture, detail_texture, detail_scale, detail_strength, detail_world_uv, detail_normal, aerial, wind, backlight_floor, detail2_texture, detail2_scale, detail2_strength, detail_parallax, detail_parallax_steps, leaf_transmission, ssr, probes, alpha_from_orm, depth_write, pane_sheen, pane_sheen_strength, pane_sheen_power }`, `MeshOpts.default()` | Defaults: identity model, no textures, sun_dir `(0,1,0)`, sun_color `[1,1,1]`, ambient `[0.1,0.1,0.1]`, emissive `[0,0,0]`, tint `[1,1,1]`, fog `.None`, hemi `.None`, emissive_strength 1, alpha 1, blend_alpha false, cull_back true, depth_test true, cast_shadow **false**, receive_shadow **true** (v0.6.0; receive has no effect unless a shadow map is bound), **ao false** (v0.8.0; `true` multiplies only the ambient + hemisphere terms by the target's bound AO result, no effect unless `AoPass.compute`/`set_ao` bound one), **alpha_test false / alpha_cutoff 0.5 / double_sided false** (v0.10.0 cutout material; see the v0.10.0 section), **alpha_to_coverage false** (v0.11.0 A2C; see the v0.11.0 section — active only on 4× MSAA targets, degrades to cutoff at 1×), **material v2 (v0.12.0): normal_texture `.None`, normal_strength 0, roughness 1.0, specular 0.0, metallic 0.0, env_reflect 0.0, translucency 0.0**; **material v3 (v0.13.0): orm_texture `.None`, detail_texture `.None`, detail_scale 1.0, detail_strength 0.25, detail_world_uv false, detail_normal false (v0.13.1), aerial `.None`, wind `.None`, backlight_floor 0.0**; **v0.14.0: detail2_texture `.None`, detail2_scale 1.0, detail2_strength 0.0, detail_parallax 0.0, detail_parallax_steps 8, leaf_transmission false, ssr false**; **v0.16.0: probes false, alpha_from_orm false**; **v0.17.0: depth_write true, pane_sheen false, pane_sheen_strength 0.0, pane_sheen_power 5.0**; **v0.34.0: rt_reflect false, rt_sample false, gi false** (all-neutral defaults keep the v0.11..v0.16 paths byte-identical; see the v0.13.0/v0.13.1/v0.14.0/v0.16.0/v0.17.0 API sections). |
| `alpha_cutoff_valid(cutoff: f32) -> bool` (v0.10.0, pure) | True when `cutoff` is finite and in `[0, 1]` (NaN/±Inf/out-of-range false). `draw_mesh`, `ShadowMap.draw_mesh` and `draw_mesh_depth` fail `.BadInput` for an invalid `alpha_cutoff` before any GPU work. |
| `RenderTarget.draw_mesh(rt, mesh, cam, opts: MeshOpts) fails { GpuError }` | Indexed lit triangles: `light = ambient + sun_color * max(dot(N, sun_dir), 0) * shadow_vis` (v0.6.0; `shadow_vis` = 3×3 PCF visibility from the target's bound shadow map when `opts.receive_shadow` is true and its uniform enabled flag is set, else 1) plus `mix(hemi.ground, hemi.sky, N.y * 0.5 + 0.5)` when `hemi` is `.Some`; `result = albedo.rgb * tint * light + emissive + emissive_map.rgb * emissive_strength`. With `fog` `.Some`: `Fog.pre_light = false` mixes the result toward `fog.colour` after lighting (v0.4); `pre_light = true` mixes `albedo.rgb` toward `fog.colour` before `tint`/lighting and scales emissive by `1 - factor` (v0.5). Alpha `albedo.a * alpha`. **v0.10.0:** when `alpha_test` is true the fragment is discarded if sampled texture alpha `< alpha_cutoff` (raw straight alpha; before lighting); when `double_sided` is true back-face culling is disabled and back-facing fragments negate the shading normal (`[[front_facing]]`). `albedo` `.None` binds 1×1 white; `emissive_map` `.None` adds nothing. Normals via `geom.Mat4.normal_matrix(model)` (singular model → `.BadInput`). `cull_back` drops clockwise (back) faces unless `double_sided`; `depth_test` = `less_equal` + writes unless `depth_write = false` (v0.17.0: tests `less_equal` without writing depth; draw flags bit 128; ignored when `depth_test = false` and by shadow/AO depth passes). `blend_alpha` = straight-alpha over (premultiplied result in the target); otherwise opaque write (stored alpha is `albedo.a * alpha`, so an alpha-0 texel with `alpha_test = false` writes RGB with alpha 0). |
**Depth function (v0.18.0).** `MeshOpts.depth_func` selects the compare function for a
depth-tested lit draw: `.LessEqualWrite` (default — `less_equal`, writes follow
`depth_write`, byte-identical to v0.1–v0.17), `.Always` (`always`, no write; same
state as `depth_test = false`), `.EqualNoWrite` (`equal`, no write). Use the 1×
depth-only target (`ctx.depth_target`) or a `depth_readable` 1× target to write a
front-most pre-pass with `draw_mesh_depth` (the receiver included), then shade only
those fragments with `depth_func = .EqualNoWrite` and `depth_write = false` — the
receiver pass costs exactly the front-most covered pixels (0R2's requirement for
textured RT reflections). The pair is validated: `.Always`/`.EqualNoWrite` with
`depth_write = true` fails `.BadInput` at `draw_mesh`. EQUAL is exact only against a
single-sample depth buffer written by the same raster; MSAA-resolved depth is not
equality-comparable (KI-77).

| `QuadBlend { Normal, Screen }` | `Normal`: straight-alpha over. `Screen`: `src*(1-dst) + dst` (RGB factors source `oneMinusDestinationColor`, destination `one`). |
| `QuadOpts { alpha, blend, clip: Option<geom.Rect>, uv: UvRect }`, `QuadOpts.default()` | Defaults: alpha 1, `Normal`, no clip, `UvRect.full()` (whole texture). `UvRect { u0, v0, u1, v1 }` (`@derive(Copy)`, `UvRect.full()`) restricts sampling to a texture sub-rectangle: local quad `(u,v)` in `[0,1]^2` maps to `(u0 + u*(u1-u0), v0 + v*(v1-v0))`. |
| `RenderTarget.draw_textured_quad(rt, tex, transform: QuadTransform, opts: QuadOpts) fails { GpuError }` | One textured quad in viewport pixels (top-left origin, y down): unit `(u,v)` → pixel `(a*u + b*v + tx, c*u + d*v + ty)`; texture UV `(0,0)` is the top-left texel; `opts.uv` samples a sub-rectangle; linear filtering, clamp-to-edge. `clip` is an integer scissor rect (outward-rounded, clamped to the target). No depth test/write. `Normal` α=1: straight-alpha over; `Screen` (v0.3): source premultiplied `rgb*texture_alpha*alpha` then `src*(1-dst)+dst`, alpha `a + dst.a*(1-a)` (canvas/WebGL screen over transparent). |
| `RenderTarget.draw_textured_quad_corners(rt, tex, corners: [f32; 8], opts: QuadOpts) fails { GpuError }` (v0.3) | One textured quad from four explicit viewport-pixel corners `TL, TR, BL, BR` (`[TLx,TLy,TRx,TRy,BLx,BLy,BRx,BRy]`). UV corners `(u0,v0)`, `(u1,v0)`, `(u0,v1)`, `(u1,v1)` from `opts.uv` are interpolated across the two triangles; same alpha/blend/clip semantics as `draw_textured_quad`. The fourth corner is exact, so adjacent quads sharing corners (a projected cell grid) tile with no affine parallelogram gaps. |
| `CylSpin { theta_scale_rad, omega_p, v_flat, r_core, r_floor, diff }` (`@derive(Copy)`), `CylSpin.new(...)`, `CylSpin.default()` (v0.9.0) | Cylindrical differential spin for `PointOpts.cyl_spin`. Defaults: theta 0, omega_p 1, v_flat 1, r_core 1, r_floor 0.08, diff 0 (rigid, zero angle → identity). See Point motion for the formula and validation. |
| `cyl_spin_valid(s) -> bool`, `cyl_spin_omega_of(s, r) -> f32`, `cyl_spin_angle(s, x, z) -> f32`, `cyl_spin_apply(s, x, z) -> (f32, f32)` (v0.9.0, pure) | CPU mirror of the point-spin math: validation (finite fields, `r_core > 0`, `r_floor > 0`, `diff` in `[0,1]`), `omega_r(r)`, the mixed angle at local `(x, z)`, and the `(x', z')` rotation. |
| `point_uniform_floats(w, h, size_scale, fade, attenuate, ref_dist, model, spin) -> Vec<f32>` (v0.9.0, pure) | Packs the 32-float (128-byte) point uniform block consumed by `g3d_points_vs` at vertex buffer 2: `[w, h, size_scale, fade]` (0..4), `[attenuate, ref_dist, 0, 0]` (4..8), `model` columns (8..24), `theta_scale_rad, omega_p, v_flat, r_core` (24..28), `r_floor, diff, spin_on` (28..31), `model_identity` (31). `POINT_UNIFORM_FLOATS = 32`. Shader skips the spin block when `spin_on <= 0.5` and the model multiply when `model_identity > 0.5` (default `PointOpts` takes the v0.8 arithmetic path). |

### Point motion: model and cylindrical spin (v0.9.0; `src/pack.blood`, `src/draw.blood`)

Static point clouds can be animated per frame **without re-uploading their
buffer**: one per-draw model matrix and/or one cylindrical differential spin
evaluated per point in `g3d_points_vs`.

Order in the vertex shader for a packed local point `p = (x, y, z)`:

```text
1. optional cylindrical spin (local XZ plane, about local +Y):
     r       = sqrt(x*x + z*z)
     omega_r = v_flat * r / sqrt(r*r + r_core*r_core) / max(r, r_floor)
     ang     = theta_scale_rad * mix(omega_p, omega_r, diff)
     (x, z)  = (cos(ang)*x - sin(ang)*z, sin(ang)*x + cos(ang)*z)
     y       = y
2. clip = view_proj * (model * float4(local, 1))
```

- **`diff = 0`** collapses `mix` to `omega_p`: `ang = theta_scale_rad *
  omega_p`, a rigid rotation of the local XZ plane. `geom.Mat4.rotation_y`
  maps `+Z` toward `+X` (θ → θ − α), so the same point map is
  `PointOpts.model = geom.Mat4.rotation_y(-ang)` — verified by a Metal
  readback parity test. `diff = 1` is the pure differential profile
  `omega_r(r)` (inner points rotate faster, bounded by `r_floor`). Intermediate
  `diff` mixes the two.
- **`theta_scale_rad`** folds time and units into one factor (for a Milky Way
  web-style shader `time_myr * K_ROT`, `K_ROT = 0.0010227` rad/Myr per
  km/s/kpc; `omega_p`, `v_flat` in km/s/kpc; `r_core`, `r_floor` and the point
  coordinates in kpc). `omega_r(0) = 0` and the `max(r, r_floor)` denominator
  keeps the rate finite at the centre.
- **Order:** `cyl_spin` acts on the cloud's **local** coordinates and `model`
  is applied after it (rotate the pattern, then place the cloud). The default
  `model = identity` / `cyl_spin = .None` skips both blocks, taking the
  v0.8 arithmetic path unchanged.
- **Validation (before any GPU work):** every `model.m[i]` finite; `CylSpin`
  all six fields finite, `r_core > 0`, `r_floor > 0`, `diff` in `[0, 1]`.
  Otherwise `.BadInput`. (No invertibility requirement on `model`: points
  carry no normals.)

```blood
// Rigid pattern rotation by alpha about +Y (theta -> theta + alpha):
let opts = PointOpts.default()
opts.model = geom.Mat4.rotation_y(-alpha)          // or use rotation_y for the
rt.draw_points(cloud, cam, opts)?                   // opposite handedness

// Milky Way-style differential toggle with NO point re-upload:
let spin = CylSpin.new(time_myr * 0.0010227, 25.0, 229.0, 1.5, 0.08, diff_mix)
let o2 = PointOpts.default()
o2.cyl_spin = .Some(spin)                           // diff_mix 0 -> rigid omega_p,
rt.draw_points(cloud, cam, o2)?                     // 1 -> omega_r(r) profile

// Both together: spin locally, then translate/rotate the whole cloud.
let o3 = PointOpts.default()
o3.cyl_spin = .Some(spin)
o3.model = geom.Mat4.translation(geom.Vec3.new(0.5, -0.25, 0.1))
rt.draw_points(cloud, cam, o3)?
```

Uniform/FFI plumbing: the point vertex shader keeps its v0.1 buffer 0
(packed points) and buffer 1 (`vp`, 64 bytes), and buffer 2 grows from 32 to
128 bytes (8 float4s, `point_uniform_floats`): `up[0] = [w, h, size_scale,
fade]`, `up[1] = [attenuate, ref_dist, 0, 0]`, `up[2..5]` = `model` columns,
`up[6] = [theta_scale_rad, omega_p, v_flat, r_core]`, `up[7] = [r_floor, diff,
spin_on, model_identity]`. The point pipeline cache key is unchanged
(`points:<fmt>:<additive>:<samples>`); spin/model are uniform-branch flags, so
there is no extra pipeline variant. The lit-mesh 124-float uniform block and
`gpu3d_draw_points`'s additive flag are untouched.

### Alpha-tested cutout and double-sided meshes (v0.10.0; `src/draw.blood`, `src/gpu3d_metal.m`)

Foliage cards and bark textures use the lit-mesh pipeline with a cutout hole
pattern in the albedo alpha channel. Three new `MeshOpts` fields (defaults keep
v0.1–v0.9 byte-identical):

| Field | Default | Behaviour |
| --- | --- | --- |
| `MeshOpts.alpha_test: bool` | `false` | Fragment shader samples the albedo texture (`texture(0)`), and when `alpha_test` is true calls `discard_fragment()` if the sampled **texture alpha** (`albedo.a`) is `< alpha_cutoff`. Raw straight linear alpha; **not** multiplied by `MeshOpts.alpha` or `tint`. Blending stays disabled unless `blend_alpha` is also true (opaque-with-cutout). `.None` albedo binds 1×1 white (alpha 1) → never discards. |
| `MeshOpts.alpha_cutoff: f32` | `0.5` | Threshold in `[0,1]`, strict `<`: alpha 0.302 with cutoff 0.5 discards; with cutoff 0.2 draws; alpha 1.0 at cutoff 1.0 draws. Must be finite and in `[0,1]`; `-0.01`, `1.01`, `NaN`, `±Inf` fail `.BadInput` before any GPU work in `draw_mesh`, `ShadowMap.draw_mesh` (after its existing `cast_shadow = false` no-op gate) and `RenderTarget.draw_mesh_depth`. `alpha_cutoff_valid(cutoff)` is the pure predicate. |
| `MeshOpts.double_sided: bool` | `false` | Encoder cull mode is `none` (overrides `cull_back`), and back-facing fragments negate the shading normal using `[[front_facing]]` (`if (mf.z > 0.5 && !is_front) n = -n;`), so a flat card is visible and lit from both sides. The flip is gated on this flag, so `double_sided = false` keeps v0.9 back-face shading byte-identical (including `cull_back = false` draws). |

Shader/uniform plumbing: the documented **124-float mesh uniform block is
unchanged** (`MESH_UNIFORM_FLOATS = 124`; `mesh_uniform_floats` signature
unchanged). Per-draw flags travel in a separate `float4` bound with
`setFragmentBytes` at fragment **buffer 2**:

```text
mf = [ alpha_test (0/1), alpha_cutoff, double_sided (0/1), 0 ]
```

`g3d_mesh_fs` reads `mf` plus `bool is_front [[front_facing]]`; it discards
after sampling `albedo` and before lighting. Pipeline cache keys include both
flags: `mesh:<fmt>:<blend_alpha>:<alpha_test>:<double_sided>:<samples>` (cull
mode itself is encoder state, but the flags are keyed so variants never reuse a
stale pipeline — verified by drawing the same mesh with `alpha_test` on/off and
`double_sided` on/off in one frame in both orders). `gpu3d_draw_mesh` gained a
trailing `alpha_cutoff: f32` and uses flags bits `16` (`alpha_test`) and `32`
(`double_sided`); FFI names/symbols are unchanged (internal service signature
only).

Shadow and AO depth passes honor the same material:

- **Shadow depth pass (`ShadowMap.draw_mesh`, v0.10.0):** the shadow fragment
  stage (`g3d_shadow_fs`) samples `opts.albedo` (1×1 white if `.None`, same
  repeat/clamp sampler selection as the main draw) and discards texels with
  alpha `< opts.alpha_cutoff` when `alpha_test` is true, so a half-cutout card
  casts a shadow only under its opaque texels (cutout shadow). `double_sided`
  sets cull `none`, so a back-facing card casts from both faces. Cache keys
  `shadow:<alpha_test>:<double_sided>`. The shadow vertex shader now forwards
  UV; depth values are unchanged for default flags.
- **AO depth pre-pass (`RenderTarget.draw_mesh_depth`, v0.10.0):** the depth
  fragment stage (`g3d_depth_fs`) performs the identical albedo-alpha discard
  and uses the same cutoff/sampler, so cutout meshes occlude the AO depth
  buffer only where opaque and match the forward pass; `double_sided` disables
  culling in the pre-pass too. Cache keys
  `depth:<fmt>:<samples>:<alpha_test>:<double_sided>`. Colour writes stay
  masked; the v0.8 depth output is byte-identical with default flags.

Texturing coexistence (alpha convention): albedo textures are uploaded RGBA8
(`RGBA8Unorm_sRGB` when `srgb = true`); Metal's sRGB decode applies to **RGB
only** — the alpha channel is linear 0..255/255, straight (not premultiplied).
Author cutout textures with meaningful alpha (0 = hole, 1 = surface) and
sRGB-compatible RGB. The cutoff compares the filtered linear alpha; there are
no mipmaps (see limits/KI for minification aliasing).

```blood
let leaf = ctx.texture(rgba_leaf.view_of(), 256u64, 256u64, true)?  // RGBA8 sRGB RGB + linear A
let card_mesh = ctx.mesh(pos.view_of(), nrm.view_of(), uv.view_of(), idx.view_of())?
let o = MeshOpts.default()
o.albedo = .Some(leaf)
o.alpha_test = true          // discard texels with alpha < 0.5
o.alpha_cutoff = 0.5
o.double_sided = true        // visible + lit from both sides, cull none
o.cast_shadow = true         // ShadowMap.draw_mesh now casts the cutout shape
rt.draw_mesh(card_mesh, cam, o)?
// AO pre-pass: rt.draw_mesh_depth(card_mesh, cam, o)? matches the same cutout
```

Limits: `alpha_test` is a binary cutout (no blend, no SSAA; **v0.11.0 adds
mipmapped/anisotropic textures and `alpha_to_coverage`** — see the v0.11.0
section); `double_sided` flips the shading normal only (no separate back-face
material); `alpha_cutoff` is one per draw; the alpha test reads only the albedo
texture, not `emissive_map` or `MeshOpts.alpha`; shadow and AO passes ignore
`MeshOpts.alpha` (cutout is purely texture alpha).

### Texture quality: mips, anisotropy and alpha-to-coverage (v0.11.0; `src/buffers.blood`, `src/draw.blood`, `src/gpu3d_metal.m`)

**Mipmapped + anisotropic textures.** Existing `GpuContext.texture`,
`texture_wrapped` and `texture_from_png` are unchanged (`MipMode.None`, one
level, v0.10 linear clamp/repeat sampler, byte-identical output). New upload
options:

| Item | Meaning |
| --- | --- |
| `MipMode { None, Linear, Aniso4, Aniso8 }` | `None` = v0.10 path; `Linear` = full mip chain + trilinear (`minFilter`/`magFilter`/`mipFilter` linear, `maxAnisotropy` 1); `Aniso4` / `Aniso8` = same with `maxAnisotropy` 4 / 8. |
| `TextureOpts { w, h, srgb, wrap, mip }`, `TextureOpts.new(w, h)` | Upload options; new defaults `srgb = true`, `wrap = false`, `mip = .None`. |
| `GpuContext.texture_opts(rgba, opts)` | Same validation as `texture` (`.BadInput` zero dims / wrong byte count, `.TooLarge { w, h }`). `mip = .None` calls the v0.10 upload path; a mip mode calls the bridge `gpu3d_tex_new_mip` (mode 1/2/3). |
| `GpuContext.texture_mip(rgba, w, h, srgb, wrap)` | Shorthand for `texture_opts` with `mip = .Aniso8` (the Wave 9 spike's `texture_mip`). |
| `mip_levels_for(w, h)` (pure), `Texture.mip_levels`, `Texture.mip_mode` | Levels = `floor(log2(max(w, h))) + 1`; the handle records the uploaded mode and level count for tests/diagnostics. |

Upload path: the bridge allocates a mipmapped `MTLTextureDescriptor`
(`mipmapped:YES`, `mipmapLevelCount = levels`, `usage = ShaderRead |
RenderTarget`, `storageMode = Shared`), uploads level 0 with `replaceRegion`,
then for `levels > 1` commits a blit encoder with
`generateMipmapsForTexture:` and waits. Memory overhead is the geometric chain
sum `≈ +33 %` (e.g. 256² RGBA8 256 KiB → 341 KiB; 1024² 4 MiB → 5.33 MiB).
Sampling: the context lazily caches six sampler states keyed by `(mip_mode,
wrap)` — trilinear, `maxAnisotropy` 1/4/8, clamp or repeat — and each draw
picks the sampler from the texture handle. The lit-mesh pipeline has one
sampler at `sampler(0)` shared by albedo + emissive: the albedo's mip mode wins
when it has mips, else the emissive's, else the v0.10 clamp/repeat sampler.
Cutout shadow and AO depth passes sample a mipmapped albedo with the same mip
sampler (so cutout masks match the forward pass at minification). Textured
quads always use the linear clamp sampler and ignore mip levels. `MipMode` is
sampler/encoder state, not a pipeline variant (no new pipeline cache entry);
`RenderTarget.draw_mesh` selects it per draw, so mixed mip/non-mip draws in one
frame and either order produce identical pixels (tested).

**Alpha-to-coverage.** `MeshOpts.alpha_to_coverage: bool` (default `false`):
- On a 4× MSAA target (`TargetOpts { format: .Rgba16f, samples: 4 }`) the mesh
  pipeline is built with `MTLRenderPipelineDescriptor.alphaToCoverageEnabled =
  YES`; the fragment shader suppresses `alpha_test` discard and writes
  `alpha = albedo.a * MeshOpts.alpha`. Hardware uses that alpha as per-sample
  coverage, so the MSAA resolve (or `PostChain.process`) yields intermediate
  pixel values instead of binary cut edges (probe: alpha 0.251/0.502/0.753 →
  resolved green 152/197/216 against full 226, all 256 pixels intermediate at
  alpha 128 vs 0 intermediate for cutoff).
- On a single-sample target (`samples == 1`) the request **degrades to the
  v0.10 cutoff**: `alpha_test` is forced on and the shader discards sampled
  albedo alpha `< alpha_cutoff` (default 0.5) — byte-identical to
  `alpha_test = true, alpha_to_coverage = false` (tested with alpha
  0.251/0.502/1.0 and with `alpha_test` false).
- Shadow depth pass (`ShadowMap.draw_mesh`) and AO depth pre-pass
  (`RenderTarget.draw_mesh_depth`) **ignore `alpha_to_coverage`** and keep the
  binary `alpha_test` cutoff, so cutout shadows/AO stay binary depth.
- Pipeline cache key: `mesh:<fmt>:<blend_alpha>:<alpha_test>:<double_sided>:<a2c_effective>:<samples>`
  (a2c effective = requested && samples > 1). Per-draw flags stay in the v0.10
  `float4 mf` at fragment buffer 2: `[alpha_test, alpha_cutoff, double_sided,
  a2c]`; `MeshOpts.alpha_to_coverage` is flags bit 64 from Blood. The 124-float
  uniform block is unchanged. Same-frame A2C-on/off draws in both orders
  produce identical pixels (tested).

```blood
// Anisotropic minified card atlas (clamp) + 4x MSAA alpha-to-coverage:
let leaf = ctx.texture_mip(rgba_leaf.view_of(), 256u64, 256u64, true, false)?  // MipMode.Aniso8
let o = MeshOpts.default()
o.albedo = .Some(leaf)
o.double_sided = true
o.alpha_to_coverage = true       // needs 4x MSAA target; 1x falls back to cutoff
o.alpha_cutoff = 0.5             // cutoff used by the 1x fallback and shadow/AO passes
rt_msaa.draw_mesh(card_mesh, cam, o)?   // rt_msaa: TargetOpts { format: .Rgba16f, samples: 4 }
// 4x MSAA targets are Rgba16f; route through PostChain.process to read back/present.
```

Limits (see also `docs/known-issues.md` KI-38..KI-41): mip chains add ~33 %
texture memory and upload costs one synchronous blit per mipmapped texture;
mipmapping is only applied to textures uploaded with a mip mode (not
`texture()`), and querying/reading back a texture is not supported — only
`Texture.mip_levels`/`mip_mode` metadata; sRGB mip generation filters in linear
light (RGB decode/encode, alpha linear), but atlases still bleed across cells
under mips — inset UVs and dilate alpha/colour into padding (KI-39); A2C
requires 4× MSAA (`Rgba16f` in gpu3d), is sample-count limited to 4 samples (no
supersampling, no 8×/16× MSAA, no temporal AA), only exists on the lit-mesh
pipeline (not quads/points/CustomShader), and its `alpha_test` cutoff is not
applied while A2C is active; shadow/AO depth passes stay binary cutoff.

### Directional shadows (v0.6.0; `src/shadow.blood`)

An explicit two-stage flow: render the shadow map depth-only for the casters,
then bind it to the target and draw the main frame. The map persists across
frames until re-rendered (update it when the light or the caster set changes).

```blood
let cfg = ShadowConfig {
    light_view_proj: geom.Mat4.mul(
        ortho_projection(450.0, 450.0, 1.0, 1600.0),
        geom.Mat4.look_at(sun_dir.scale(1000.0), geom.Vec3.new(0.0, 0.0, 0.0), geom.Vec3.new(0.0, 0.0, -1.0))),
    map_size: 2048, bias: -0.0004, normal_bias: 0.06, slope_bias: 0.00033,
    pcf: .Normal, cutout_lod_max: -1.0, softness: 1.0    // v0.14.0 + v0.15.0 (required fields)
}
let sm = ctx.shadow_map(cfg)?
sm.begin(ctx)?
for each caster:  { let o = opts; o.cast_shadow = true; sm.draw_mesh(ctx, mesh, o)? }
sm.end(ctx)?                       // commits + waits; sm.gpu_ms_last(ctx)
rt.set_shadow(.Some(sm))?
rt.begin_frame(clear, 1.0)?        // main frame samples the bound map
rt.draw_mesh(mesh, cam, opts)?     // opts.receive_shadow = true (default)
rt.end_frame()?
```

| Signature | Meaning |
| --- | --- |
| `ShadowConfig { light_view_proj: geom.Mat4, map_size: u64, bias: f32, normal_bias: f32, slope_bias: f32, pcf: Pcf, cutout_lod_max: f32 }` (`@derive(Copy)`), `ShadowConfig.new(light_view_proj)`, `Pcf { Normal, Wide }` (v0.7.0) | Orthographic directional-light settings. `light_view_proj` maps world → light clip (Metal: NDC x/y `[-1,1]`, depth 0 near → 1 far). `map_size` texels per side (`SHADOW_MAP_MIN` 16 .. `SHADOW_MAP_MAX` 4096; default `SHADOW_MAP_DEFAULT` 2048). `bias` is a signed depth-compare bias in light-space depth units added to the receiver (`negative` pulls toward the light; same sign as Three.js `shadow.bias`). `normal_bias` is a world-space offset along the receiver's shading normal before projection. `slope_bias` (default 0) adds `-slope_bias * slope`, `slope = sqrt(1 - ndl²) / max(ndl, 0.05)`, to the comparison bias: grazing receivers (small ndl) pull much further toward the light so the 3×3 nearest-texel taps cannot self-shadow a flat surface (acne), while flat sun-facing receivers add almost nothing (no peter-panning). Typical `0.0003..0.0005` for a 2048² map spanning ±450 m. `pcf` selects the filter kernel: `.Normal` (default, v0.6 3×3 axis-aligned, 9 taps / 10 levels, bit-identical output) or `.Wide` (v0.7 5×5 rotated-tap grid at 45° with 1/√2 per-axis spacing, 25 taps / 26 levels, up to 2√2 texels from centre — wider softer penumbra, same comparison/bias logic; written to mesh uniform `params.w`). **v0.14.0:** `cutout_lod_max` (default `-1.0` = off, shipped sampler) clamps the shadow-pass cutout albedo sampler to mip level `cutout_lod_max` when `>= 0` (validated finite and `<= 8`, else `.BadInput`; recommended `1.0` for crown dapple). **v0.15.0:** `softness` (default `1.0`, valid `0.25..=4.0`, else `.BadInput`) scales the `Pcf.Wide` tap offsets in texels (stored in the `params.w` lane, 168-float uniform unchanged). `new` defaults: 2048, bias 0, normal_bias 0, slope_bias 0, `pcf = .Normal`, `cutout_lod_max = -1.0`, `softness = 1.0`. |
| `SHADOW_HALF_EXTENT_M = 280.0`, `SHADOW_HALF_EXTENT_LOW_M = 560.0`, `SHADOW_EXTENT_HIGH_SUN_DEG = 15.0`, `SHADOW_EXTENT_LOW_SUN_DEG = 8.0`, `shadow_half_extent_for(sun_alt_deg: f64) -> f64` (v0.17.0, pure) | Elevation-scaled orthographic half-extent in metres: 280 m at sun altitude `>= 15°`, linear down to 560 m at `<= 8°`, clamped outside (NaN -> 280). Defaults stay 280 m — feed the result to `shadow_config_extent`. At 4096² over ±560 m the texel density halves (7.3 -> 3.7 px/m). |
| `shadow_config_extent(sun_dir: geom.Vec3, half_extent_m: f64, light_dist_m: f64, near_m: f32, far_m: f32) -> ShadowConfig` (v0.17.0, pure) | Orthographic light box spanning `±half_extent_m` around the origin: light eye at `sun_dir * light_dist_m` (toward-sun direction; non-unit normalised, zero/NaN -> `(0,1,0)`), ortho depth `near_m..=far_m`. Non-finite/non-positive `half_extent_m` -> 280 m, `light_dist_m` -> 1000 m. Returns `ShadowConfig.new(...)` metadata defaults (2048 map, zero biases, `.Normal`, `cutout_lod_max -1`, `softness 1.0`); mutate fields to match the rig. |
| `ortho_projection(half_w: f32, half_h: f32, near: f32, far: f32) -> geom.Mat4` | Pure Metal-convention orthographic projection: view-space x/y in `±half` → NDC `[-1,1]`, view depth `near → 0`, `far → 1`, `w = 1`. Use `Mat4.mul(ortho_projection(...), Mat4.look_at(light_eye, target, up))` for `ShadowConfig.light_view_proj`. |
| `GpuContext.shadow_map(ctx, cfg: ShadowConfig) -> ShadowMap fails { GpuError }` | Allocates a square `Depth32Float` shadow texture (`RenderTarget | ShaderRead`, private). `.BadInput` for a size outside 16..=4096. |
| `ShadowMap { map_size: u64, cfg: ShadowConfig }` (`@derive(Copy)`) | Context-owned shadow-map handle. |
| `ShadowMap.begin(sm, ctx) fails { GpuError }` | Opens the depth-only shadow pass (clears depth to `1.0`, far). `.FrameState` if already open. |
| `ShadowMap.draw_mesh(sm, ctx, mesh, opts: MeshOpts) fails { GpuError }` | Depth-only caster draw using `opts.model` and `opts.cull_back` (front faces CCW; depth `less_equal` + write). Skipped (no-op) unless `opts.cast_shadow` is `true`. Lighting fields are ignored; **v0.10.0:** when `opts.alpha_test` is true the shadow fragment samples `opts.albedo` and discards below `opts.alpha_cutoff` (cutout shadows), and `opts.double_sided` disables culling (casts from both faces); invalid `alpha_cutoff` → `.BadInput`. `.FrameState` without an open pass, `.BadInput` for a singular model, `.BadHandle` for a stale mesh/map/albedo texture. |
| `ShadowMap.end(sm, ctx) fails { GpuError }` | Ends the pass, commits its command buffer and waits (like `end_frame`); records GPU time. `.FrameState` when not open. |
| `ShadowMap.gpu_ms_last(sm, ctx) -> f64` | GPU time (ms) of the last completed shadow pass (0.0 before the first). |
| `ShadowMap.release(sm, ctx) fails { GpuError }` | Frees the shadow map (`.FrameState` while its pass is open, `.BadHandle` if already released). A target that still has it bound keeps its own reference until `set_shadow(.None)` / `ctx.drop()`. |
| `RenderTarget.set_shadow(rt, shadow: Option<ShadowMap>) fails { GpuError }` | Binds / clears the shadow map sampled by this target's main-pass `draw_mesh` calls (outside a frame; `.FrameState` while open, `.BadHandle` for stale handles). Persists across frames. |
| `MeshOpts.cast_shadow: bool` (default `false`) | Marks the mesh as a caster for `ShadowMap.draw_mesh`; ignored in `RenderTarget.draw_mesh`. |
| `MeshOpts.receive_shadow: bool` (default `true`) | Samples the target's bound shadow map (when set) and scales only the sun term by the 3×3 PCF visibility. No effect when no shadow map is bound. |

Shadow math: each caster vertex goes through `light_view_proj * model`; the
receiver samples the map at the light-NDC-mapped UV (row 0 = light NDC y +1)
of its normal-offset world position, comparing
`stored_depth >= receiver_depth + bias - slope_bias * slope` at 9 taps (±1
texel, clamp-to-edge) and averaging them (10 shadow levels — a soft PCF edge,
never binary). Receivers
whose light-space UV or depth fall outside `[0,1]` stay fully lit. Only
`ambient + hemi + sun_color * max(dot(N, sun_dir), 0) * visibility` feeds the
light; emissive is untouched.

### HDR post chain (v0.7.0; `src/post.blood`)

An HDR scene target (`Rgba16f`, single-sample or 4× MSAA) is tonemapped into an
`Srgba8` output target in one command buffer (commit + wait; updates
`out.gpu_ms_last()` and `ctx.gpu_ms_last()`). The output is a normal `Srgba8`
target: `readback_rgba8`, `readback_png` and `present_to_window` work on it.

```blood
let hdr = ctx.target_opts(TargetOpts { w: 1280, h: 880, format: .Rgba16f, samples: TARGET_SAMPLES_4X, depth_readable: true })?;
let out = ctx.target(1280, 880)?;                  // Srgba8 display target
let chain = ctx.post_chain()?;
hdr.begin_frame([0.0, 0.0, 0.0, 1.0], 1.0)?;
// rt.draw_mesh(...) / rt.draw_points(...) / rt.draw_custom_fullscreen(...)
hdr.end_frame()?;
chain.process(hdr, out, PostSettings.web_defaults())?;   // bloom + exposure + ACES -> Srgba8
// out.readback_rgba8()? / readback_png(out)? / present_to_window(ctx, mut win, out, slot, false)?
chain.release(ctx)?; out.release()?; hdr.release()?;
```

| Signature | Meaning |
| --- | --- |
| `AlphaMode { SceneAlpha, HaloDilate }` (`@derive(Copy, Eq, Show)`) | Output alpha policy: `SceneAlpha` copies the scene alpha; `HaloDilate` writes `max(scene.a, saturate(luma(bloom) * bloom_strength))` where `bloom = Σ_i mix(f_i, 1.2 − f_i, radius) · V_i` and `luma` is Rec.601 (gain `k = 1.0`). With `bloom_enabled = false`, `HaloDilate` equals `SceneAlpha`. |
| `PostSettings { exposure: f32, bloom_enabled: bool, bloom_strength: f32, bloom_radius: f32, bloom_threshold: f32, alpha_mode: AlphaMode, look: Option<Look> }` (`@derive(Copy)`), `PostSettings.new()` / `.default()` / `.web_defaults()` | Web-parity defaults: exposure 1.0, bloom enabled, strength 0.55, radius 0.8, threshold 0.85, `alpha_mode = .SceneAlpha`, `look = .None` (v0.15.0; `.None` is byte-identical v0.14 output). `Look { contrast, saturation, split_tone, vignette, shoulder }` with `Look.identity()` / `Look.wave12()`; applied **after** ACES in the composite fragment (display-space S-curve contrast protected at luma < 0.35, Rec.709 saturation, ±2 % split-tone, vignette, shoulder ceiling; composite uniform 16 floats). Constants: `BLOOM_SMOOTH_WIDTH = 0.01`, `POST_DEFAULT_*`, `POST_HALO_ALPHA_K = 1.0`. |
| `PostChain` (`@derive(Copy)`) | Context-owned post-processor (lazily sized bloom pyramid: bright at `ceil(w/2) × ceil(h/2)` + 5 H/V mip pairs; re-allocated when the source size changes). |
| `GpuContext.post_chain(ctx) -> PostChain fails { GpuError }` | Create a post chain. `.BadHandle` on a stale context. |
| `PostChain.process(chain, hdr: RenderTarget, out: RenderTarget, settings: PostSettings) fails { GpuError }` | `hdr` must be `Rgba16f` with a completed frame; `out` must be `Srgba8` of the same `w`/`h`; neither may have an open frame. Bright pass `smoothstep(threshold, threshold + 0.01, dot(rgb, (0.299, 0.587, 0.114))) * texel`; 5 mips at `ceil(prev/2)` with `K = [3, 5, 7, 9, 11]` Gaussian coefficients `0.39894 * exp(-0.5 i² / K²) / K` normalized by `c0 + 2·Σc_i`; composite `scene + strength · Σ_i mix(f_i, 1.2 − f_i, radius) · V_i` (`f = {1.0, 0.8, 0.6, 0.4, 0.2}`); `exposure / 0.6`; exact three-r160 `ACESInputMat` + `RRTAndODTFit` + `ACESOutputMat` + `saturate`; written as linear ACES into `Srgba8` (hardware sRGB encode). `bloom_enabled = false` encodes only the composite pass. Fails `.UnsupportedFormat` (formats), `.BadInput` (size mismatch), `.FrameState` (open frame / source without a completed frame), `.BadHandle` (stale target/chain). |
| `PostChain.process_ssr(chain, hdr: RenderTarget, out: RenderTarget, settings: PostSettings, ssr: SsrPass) fails { GpuError }` (v0.14.0) | Same chain with the `SsrPass.compute` blurred reflection delta added to the scene colour inside the composite before bloom/exposure/ACES (`texture(6)`, enabled by composite `u[6]`; composite alpha clamped to 1 first). Requires `ssr` computed on the same `hdr` (matching size, completed frame; `.BadInput`/`.FrameState` otherwise); `.UnsupportedFormat` when `hdr` is `Srgba8` or `out` is `Rgba16f`; `.BadInput` on size mismatch or pass/size mismatch; `.BadHandle` for stale handles. With no SSR result the image equals `PostChain.process` byte for byte (max diff 0). |
| `PostChain.release(chain, ctx: GpuContext) fails { GpuError }` | Free the pyramid textures (`.BadHandle` on double release / foreign handle). |
| `Downsampler { Box2x2, Lanczos2 }`, `PostChain.process_downsample(chain, src, dst, d) fails { GpuError }` (v0.18.0), `lanczos2_weight(t)` | Linear-HDR downsample for SSAA: render the scene into an `Rgba16f` target at 2× the display pixel size (`samples = 1`), downsample to 1×, then bloom/tonemap at 1× (`chain.process(downsampled, out, …)`). `src` must be `Rgba16f` (1× or 4× resolved) with a completed frame; `dst` is `Rgba16f` or `Srgba8` with `src = dst × (kx, ky)`, factors 1..=8; no open frames. `Box2x2` is the exact `kx × ky` mean (identical block values stay identical), `Lanczos2` the scaled separable `sinc(t)·sinc(t/2)` kernel (half-width `2k` source texels, normalised). Fails `.UnsupportedFormat` (src not `Rgba16f`, dst depth-only), `.BadInput` (non-integer factor / out of 1..=8), `.FrameState`, `.BadHandle`. Measured 1280×880 → 640×440: box 0.58 ms, Lanczos2 3.24 ms. |
| `VELOCITY_UNIFORM_FLOATS` (24), `velocity_uniform_floats(vp_prev, wind_prev, wind_cur, jx, jy, inv_w, inv_h, on) -> Vec<f32>`, `GpuContext.set_velocity(params, on) fails { GpuError }`, `velocity_on()`, `RenderTarget.velocity_bytes()`, `RenderTarget.readback_velocity() fails { GpuError }` (v0.19.0) | Velocity MRT plumbing. The packed block is `vp_prev` (16, **un-jittered** previous camera VP), `wind_prev`, `wind_cur`, `jx`, `jy`, `1/w`, `1/h`, reserved, enabled. `set_velocity(..., on = true)` makes every mesh/instanced/points draw into a `TargetOpts.velocity` target write `[[color(1)]]` UV-space velocity (`cur_ndc - prev_ndc`) with the current jitter subtracted; `on = false` is the exact v0.18 draw path. `readback_velocity()` returns `2*w*h` floats decoded from `RG16F` (`.BadInput` without the attachment). Skip velocity on env-face/QA capture frames. |
| `Taa`, `TaaCam`, `HistoryFilter { Nearest, CatmullRom }`, `ResolveTaps { T5, T16 }`, `taa_valid`, `taa_history_bytes(w,h)`, `PostChain.process_taa(hdr, vel, out, settings, taa, cam) fails { GpuError }`, `PostChain.process_sharpen(src, dst, amount) fails { GpuError }` (v0.19.0) | TAA v3: velocity reprojection (depth fallback for sky), 3×3 neighbourhood clip (`mean ± clip_gamma·σ`), Catmull-Rom / nearest history, `cur_w = clamp(1 - blend_max, blend_min, 1)`, reset on first frame/`reset`/no history, then the normal ACES chain from the ping-pong `RGBA16F` history (`taa_history_bytes(1280,880) == 17.19 MiB` per texture). `hdr` must be `Rgba16f`; `vel` a same-size velocity target; `out` `Srgba8`. `Taa.lod_bias` is validated `[-4, 0]` and stored (the caller applies it to its samplers). `process_sharpen` is a separate display-only 5-tap unsharp (`amount 0` byte-identical, never in history). |
| `MeshOpts.planar_reflect` (bit 32768), `PlanarRefl { vp_mirror, tex, strength, plane: Option<[f32;4]>, epsilon_m }`, `GpuContext.set_planar(Option<PlanarRefl>) fails { GpuError }`, `clear_planar()`, `planar_on()`, `set_reflect_pass(on) fails { GpuError }`, `reflect_pass_on()`, `Camera.mirrored(cam, plane) -> Camera`, `Camera.mirror_matrix(plane) -> geom.Mat4`, `mirror_plane_norm(plane) -> [f32;4]`, `plane_in_view(view, plane) -> [f32;4]`, `oblique_clip(proj, plane) -> geom.Mat4` (v0.19.0; gate + mirror helpers v0.33.0) | Planar reflection hook: meshes with `planar_reflect` sample the bound mirrored-scene texture by screen UV. `plane = .None` adds `tex.rgb * (0.04 + 0.96·(1 - N·V)^5) * strength` (v0.32); `plane = .Some([a,b,c,d])` (world plane, unit normal) **replaces the env term** on fragments with `dot(N, n) > 0.6` and `|plane·wpos| < epsilon_m`, and leaves every other fragment's env term unchanged. `set_reflect_pass(true)` flips the lit-mesh front-face winding for the mirrored pass (a reflection reverses projected orientation). gpu3d does not render the mirror pass — the caller draws it (e.g. `Camera.mirrored(cam, plane)`, whose view is `look_at·mirror_matrix` and whose projection is oblique-clipped at the plane) and binds the result (`RenderTarget.color_texture()`). `strength >= 0` finite; defaults (off / `.None`) are byte-identical. |

### Ambient occlusion (v0.8.0; `src/ao.blood`)

SSAO scales **only the ambient + hemisphere terms** of the lit-mesh shader, so
it cannot be a post multiply on the finished HDR colour. The flow is depth
pre-pass → AO compute → forward lit pass sampling the AO texture:

```blood
let hdr = ctx.target_opts(TargetOpts { w: 1280, h: 880, format: .Rgba16f, samples: TARGET_SAMPLES_4X, depth_readable: true })?;
let ao_pass = ctx.ao_pass()?;
// 1. depth pre-pass: every mesh that writes depth in the forward pass
hdr.begin_frame([0.0, 0.0, 0.0, 1.0], 1.0)?;
hdr.draw_mesh_depth(ground_mesh, cam, ground_opts)?;
hdr.draw_mesh_depth(box_mesh, cam, box_opts)?;
hdr.end_frame()?;
// 2. half-res SSAO from that depth + 4x4 bilateral blur + full-res apply
let ao = Ao.new()                  // radius 2.0, strength 0.6, bias 0.03, 12 samples, edge guard
ao_pass.compute(hdr, cam, ao)?     // binds the AO result to hdr
// 3. forward frame: opts.ao = true samples AO for ambient + hemisphere only
let fwd = MeshOpts.default()
fwd.sun_dir = ...; fwd.sun_color = ...; fwd.ambient = ...; fwd.hemi = ...
fwd.ao = true
hdr.begin_frame([0.0, 0.0, 0.0, 1.0], 1.0)?;
hdr.draw_mesh(ground_mesh, cam, fwd)?;
hdr.draw_mesh(box_mesh, cam, fwd)?;
hdr.end_frame()?;
chain.process(hdr, out, PostSettings.web_defaults())?;
```

AO is generic (no app constants): `AoPass.compute` reconstructs view-space
positions from depth with `geom.Mat4.inverse(cam.projection(aspect))`,
derives normals from depth-neighbour taps (optional edge guard clamps
neighbour view-z to ±`max(0.10, 0.02·|z|)` m), samples `samples`
cosine-weighted Hammersley hemisphere points rotated per half-res pixel by
interleaved-gradient noise with kernel length `L = radius_m·(0.15 + 0.85·u1²)`,
re-projects each sample through `proj` for the depth compare (`sp.z < sc.z −
bias_m`, hard `radius_m` cutoff, `smoothstep(0.8·radius_m, radius_m, Δz)`
range fade), writes half-res AO (raw → 4×4 depth-aware bilateral blur with
weight `1/(1 + |Δz|/0.05)` and centre-sample fallback → full-res apply with
background depth `>= 0.99999` forced to AO 1). The forward fragment shader
samples the full-res AO texture at `in.pos.xy / full_res` and scales
`ambient + hemi` by `mix(1, ao, strength)`; the sun, shadow and emissive terms
are byte-identical to AO-off.

| Signature | Meaning |
| --- | --- |
| `Ao { radius_m: f32, strength: f32, bias_m: f32, samples: u64, edge_guard: bool, full_res: bool }` (`@derive(Copy)`), `Ao.new()` / `.default()` | Settings: default radius 2.0 world units, strength 0.6, bias 0.03, samples 12, edge guard `true`, `full_res = false` (v0.13.0). `samples` must be 1..=16 (`AO_SAMPLES_MIN`/`AO_SAMPLES_MAX`), `radius_m > 0`, `bias_m >= 0`, `strength` in `[0,1]`, all finite. Constants: `AO_DEFAULT_RADIUS_M = 2.0`, `AO_DEFAULT_STRENGTH = 0.6`, `AO_DEFAULT_BIAS_M = 0.03`, `AO_DEFAULT_SAMPLES = 12`, `AO_SAMPLES_MIN = 1`, `AO_SAMPLES_MAX = 16`, `AO_BLUR_SIGMA_M = 0.05`, `AO_RANGE_FADE_START = 0.8`. `strength` is snapshotted by `compute`. **v0.13.0:** `full_res = true` allocates full-res raw/blur AO textures and also multiplies the sun term (contact shadows; `radius_m ≈ 0.5`, `bias_m ≈ 0.01–0.02`, `strength ≈ 0.35`; default false = v0.12 half-res ambient-only). |
| `AoPass` (`@derive(Copy, Eq, Show)`, `priv id`) | Context-owned AO pass: owns half-res raw/blur (`ceil(w/2) × ceil(h/2)`) and full-res `RGBA16Float` AO textures, lazily sized per target (re-allocated when dimensions change; one pass per target size). |
| `GpuContext.ao_pass(ctx) -> AoPass fails { GpuError }` | Create a pass (`.BadHandle` on a stale context). |
| `AoPass.compute(pass, rt, cam: Camera, ao: Ao) fails { GpuError }` | Runs the 3 passes (half-res AO, blur, full-res apply) in one command buffer (commit + wait; updates `pass.gpu_ms_last()`), requires `rt.depth_readable` (else `.UnsupportedFormat`) and a completed frame (`rt` prepass; else `.FrameState`), validates `ao` (`.BadInput`), and binds the result to `rt` (also stores `ao.strength`). `cam` must match the camera/aspect used for the depth pre-pass. `.BadHandle` for stale target/pass. |
| `AoPass.compute_gb(pass, rt, cam, ao, gb: GbAoOpts) fails { GpuError }` (v0.34.0) | Half-res deferred AO/GI from `rt.gb_normal()` + depth, tangent-plane rule `dot(Q-P,N) > 0.02 m`, facade strength guard `ao_gb_effective_strength`, optional velocity-reprojected history; writes the full-res record (`r` = AO, `g`/`b`/`a` = GI.r/GI.b/GI.b) and binds it to `rt`. `.UnsupportedFormat` non-G-buffer / non-depth-readable / history without velocity; `.BadInput` bad `ao`/`gb`; `.FrameState` before a frame. Pure helpers `gb_ao_opts_valid`, `ao_gb_effective_strength`, `ao_gb_sample_occludes`. |
| `AoPass.reset_gb(pass, ctx) fails { GpuError }` (v0.34.0) | Clears `compute_gb` temporal history (next `history = true` call starts fresh). `.BadHandle` stale. |
| `RenderTarget.gb_texture(rt, which) -> Texture fails { GpuError }` (v0.34.0) | Wraps G-buffer attachment 0..4 (normal/rough/diffuse/specular/ray) or colour 0 (`5`, same texture as `color_texture`); shares and never frees. `.BadInput` `which > 5`; `.UnsupportedFormat` no G-buffer (`≤ 4`) / `depth_only` (`5`). |
| `RenderTarget.set_ao_texture(rt, Option<Texture>, strength, gi_k) fails { GpuError }` / `clear_ao_texture()` (v0.34.0) | Binds an external `Rgba16f` AO/GI record (`r` = AO, `g`/`b`/`a` = GI.r/GI.g/GI.b) for `MeshOpts.ao` draws, replacing the `AoPass` result (`strength ∈ [0,1]`; `gi_k >= 0` GI weight). `tex = None` or `strength = 0` clears. `.BadInput` out-of-range strength / negative or NaN `gi_k`; `.FrameState` open frame; `.BadHandle` stale. |
| `GpuContext.set_gi(ctx, Option<Texture>)` (v0.34.0) | Context-wide GI `.rgb` texture sampled instead of the record's GI on `MeshOpts.gi = true` draws with `gi_k > 0`; inert at `gi_k = 0` (byte-identical). `.BadHandle` stale texture. |
| `MeshOpts.rt_reflect` / `MeshOpts.rt_sample` / `MeshOpts.gi`, `RtReflect { tex, strength }`, `GpuContext.set_rt_reflect(Option<RtReflect>)`, `rt_refl_begin(bias_m, cone_rad, max_m)`, `rt_refl_stats() -> Vec<f32>`, `rt_blend(dst, src, hist, alpha, reset)` (v0.34.0) | Opt-in RT glass: receiver draw flag **4096** through `g3d_mesh_refl_fs` (512² slice scene via `hi_res()`; requires a depth pre-pass; incompatible with decal/bindless/instance/mesh pipes/GB-velocity MRT); stats `[rays, hits, receiver_draws]`; `rt_blend` bilinear upsample (`reset = true`) or `mix(hist, src, alpha)` of `Rgba16f` targets; `rt_sample` adds the bound reflection texture by screen UV with Fresnel weight; `rt_reflect`/`rt_sample`/`gi` + planar plane binding or bindless → `.BadInput`. |
| `RtSliceSource { w, h, rgba }`, `rt_slice_source_from_png(bytes)`, `rt_slice_source_from_rgba8(rgba, w, h)`, `rt_slice_source_from_bcn(img)`, `rt_slice_source_from_bcn_bytes(bytes)`, `GpuContext.rt_slice_texture(src) -> Texture` (v0.34.0) | RGBA8 sRGB material-source prep for RT slices: PNG decode, raw twin, BC7 decode via `texbake.decode_bc7`; BC5/BC4 containers fail typed `.UnsupportedFormat`; `.BadInput` malformed/truncated; upload returns a no-mip sRGB RGBA8 texture. |
| `RenderTarget.set_ao(rt, ao: Option<AoPass>) fails { GpuError }` | Bind or clear the AO result sampled by `draw_mesh` with `MeshOpts.ao = true`. `.FrameState` while a frame is open; `.BadHandle` for a stale target/pass. `AoPass.compute` binds automatically. |
| `RenderTarget.draw_mesh_depth(rt, mesh, cam, opts: MeshOpts) fails { GpuError }` | Depth-only mesh draw into the open frame's depth buffer with colour writes masked (`writeMask = none`), same vertex layout/model/view-projection/CCW winding/`cull_back`/`depth_test` (less_equal + write when true) as `draw_mesh`. **v0.10.0:** the depth fragment stage performs the same albedo alpha discard when `opts.alpha_test` is true (same `alpha_cutoff`/sampler), and `opts.double_sided` disables culling, so cutout/double-sided meshes match the forward pass in the AO depth buffer. Fails `.BadInput` (singular model or invalid `alpha_cutoff`), `.FrameState` (no open frame), `.BadHandle` (stale mesh/target/albedo texture). |
| `AoPass.release(pass, ctx) fails { GpuError }` | Free the pass's textures (`.BadHandle` on double release). A target still bound keeps its own reference until `set_ao(.None)` / recompute / drop. |
| `AoPass.gpu_ms_last(pass, ctx) -> f64` | GPU ms of the last compute (`0.0` before the first). |
| `MeshOpts.ao: bool` (default `false`) | Forward `draw_mesh`: `true` multiplies only `ambient + hemisphere` by `mix(1, ao, strength)` from the target's bound full-res AO texture. No effect when no AO is bound, when `strength == 0`, or when the bound pass's size differs from the target; AO-off is byte-identical to v0.7. Custom fullscreen shaders, quads and points are unaffected. |

AO is half-res (`ceil(w/2) × ceil(h/2)`; e.g. 640×440 at 1280×880): the finest
crease feature is ~2 full-res pixels. `edge_guard` clamps stale neighbour
depths before the normal cross product (recommended; protects thin geometry
silhouettes). The forward apply uses the target depth at full res only through
the pre-computed full-res AO texture's background guard, so AO is sampled in
the forward pass without binding depth as a texture there.

### Custom fullscreen shaders (v0.7.0; `src/custom_shader.blood`)

Compile one MSL string once per context and draw it as a fullscreen triangle
inside a frame. The source must define `vertex_main` and `fragment_main`;
`vertex_main(uint vid [[vertex_id]])` builds the triangle from `vertex_id`
(`(-1,-1) (3,-1) (-1,3)`) and `fragment_main` returns `float4`. Fragments see
`in.pos.xy` = framebuffer pixel centre (origin top-left, y down). The uniform
block is `constant float4 *U [[buffer(0)]]` of `uniform_floats / 4` entries
bound with `setFragmentBytes` (`uniform_floats` must be a multiple of 4 and
≤ 128; it must cover the highest `U[i]` the shader reads). Compiled with
`MTLMathModeSafe` and fast math off; pipelines are built lazily per target
format and sample count. No depth test/write, culling off, blending off; alpha
is written as returned. Fullscreen only — geometry uses the mesh/point/quad
pipelines.

```blood
let src = "#include <metal_stdlib>\nusing namespace metal;\n"
    ... // vertex_main + fragment_main as documented in src/custom_shader.blood
let sh = ctx.custom_shader(src, 4)?;               // 4 floats = one float4 U[0]
rt.begin_frame([0.0, 0.0, 0.0, 1.0], 1.0)?;
rt.draw_custom_fullscreen(sh, [0.25, 0.5, 0.75, 1.0])?;   // validated len == uniform_floats
rt.end_frame()?;
sh.release(ctx)?;
```

| Signature | Meaning |
| --- | --- |
| `CustomShader { id: u64, uniform_floats: u64 }` (`@derive(Copy, Eq, Show)`) | Compiled shader handle owned by the context. |
| `GpuContext.custom_shader(ctx, msl_source: str, uniform_floats: u64) -> CustomShader fails { GpuError }` | Validates `uniform_floats` (multiple of 4, ≤ `CUSTOM_SHADER_MAX_UNIFORM_FLOATS` = 128) and non-empty source (`.BadInput`), then compiles once with `newLibraryWithSource` and resolves `vertex_main` / `fragment_main`. Failures are `GpuError.Shader { stage, message }`: `.Input` (missing entry point / bad input), `.Vertex` or `.Fragment` (Metal compile diagnostic with the `vertex:` / `fragment:` prefix). `.BadHandle` on a stale context. |
| `RenderTarget.draw_custom_fullscreen(rt, shader: CustomShader, uniforms: [f32]) fails { GpuError }` | Requires `uniforms.len() == shader.uniform_floats` (checked before any GPU call → `.BadInput`); draws the fullscreen triangle into the open frame's colour attachment (`Srgba8`, `Rgba16f`, or 4× MSAA `Rgba16f`); `.FrameState` without an open frame, `.BadHandle` for a stale shader/target, `GpuError.Shader { stage: .Pipeline, message }` when the pipeline state cannot be built (e.g. `[[stage_in]]` layout mismatch). |
| `CustomShader.release(shader, ctx) fails { GpuError }` | Release the library and cached pipelines (`.BadHandle` on double release). |
| `CustomShader.set_texture(shader, ctx, slot: u64, tex: Option<Texture>, sampler: SamplerKind) fails { GpuError }` (v0.15.0) | Binds (or clears with `.None`) one optional texture slot: slot 0/1 → fragment `texture(0/1)` + `sampler(0/1)` (declare `texture2d<float> u_tex0 [[texture(0)]]`, `sampler u_samp0 [[sampler(0)]]`, likewise 1). `SamplerKind { Clamp, Repeat, Nearest }` = linear clamp / linear repeat / nearest clamp. Unbound slot = 1×1 white + linear clamp. Independent of the lit-mesh texture/sampler table (its own fullscreen pipeline). `.BadInput` for `slot >= 2`; `.BadHandle` for a stale shader/texture. |
| `CUSTOM_SHADER_MAX_UNIFORM_FLOATS = 128`, `CUSTOM_SHADER_MESSAGE_BYTES = 2048`, `CUSTOM_SHADER_TEXTURE_SLOTS = 2`, `SamplerKind { Clamp, Repeat, Nearest }` | Constants + sampler kind enum (v0.15.0). Appended uniform blocks need no new API: raise `uniform_floats` (e.g. 56 = existing 32-float dome prefix `U[0..8]` + 24 appended floats `U[8..14]` for `u_cloud_*`; max 128 = 32 float4). |

### Packing, quad transforms, colour helpers (pure; `src/pack.blood`)

| Signature | Meaning |
| --- | --- |
| `pack_points(positions, colors, sizes, alphas) -> Option<Vec<f32>>` | `8n` floats `[x,y,z, r,g,b,a, size]`; the packed alpha is **`colors[3]`**; `alphas` is length-validated only (values ignored, never multiplied). `.None` on length mismatch or `n == 0`. |
| `pack_points_uniform(positions, colors, size, alpha) -> Option<Vec<f32>>` | Same with `colors` = `3n` and shared size/alpha. |
| `pack_mesh(positions, normals, uvs) -> Option<Vec<f32>>` | `8n` floats `[px,py,pz, nx,ny,nz, u,v]`. |
| `mesh_uniform_floats(model, view, view_proj, normal_mat, sun_dir, sun_color, ambient, emissive, tint, fog, hemi, emissive_map_strength, alpha, shadow, env, mat, cam_pos, instanced, time_s) -> Vec<f32>` | The 168-float lit-mesh uniform block (v0.14.0; 672 bytes; layout documented on the function and in the v0.14.0 API section: v0.4 adds `view`/`tint`/fog, v0.5 `fog_params.z` + `hemi`, v0.6 `light_view_proj` 104..120 + `shadow_params` 120..124, v0.7.0 pcf wide at index 83, v0.12.0 env/mat/cam_pos/instanced 124..152, **v0.13.0 `mat_params4` wind 148..152, `mat_params5` dir+floor+flags 152..156, `mat_params6` aerial colour+density 156..160, plus reclaimed lanes 75/79/87/95/103**, **v0.14.0 `mat_params7` detail2/parallax 160..164, `mat_params8` flutter 164..168**; `mat` supplies the v0.13/v0.14 fields, `time_s` = `GpuContext.time()`). Default tail 160..168 is zero. |
| `QuadTransform { a, b, c, d, tx, ty }` (`@derive(Copy)`) | 2×3 affine map from unit-quad `(u,v)` to viewport pixels. |
| `QuadTransform.new(a,b,c,d,tx,ty)`, `.identity()`, `.translate(tx,ty)`, `.from_rect(x,y,w,h)`, `.rotate(rad)`, `.compose(outer, inner)` | Constructors and composition (`outer(inner(u,v))`). |
| `QuadTransform.apply(t, u, v) -> (f32, f32)`, `.inverse(t, x, y) -> Option<(f32, f32)>` | Forward map, and pixel → unit-quad inverse (`.None` when singular). |
| `pixels_to_ndc(x, y, w, h) -> (f32, f32)` | Pixel → Metal NDC (y flips). |
| `quad_uv(index: u64) -> (f32, f32)` | Corner UVs of the quad's six vertices (`(0,0),(1,0),(0,1)` and `(0,1),(1,0),(1,1)`). |
| `srgb8_from_linear(v: f32) -> u8` | Linear light → sRGB byte (clamped, NaN → 0, rounded). |
| `linear_from_srgb8(b: u8) -> f32` | sRGB byte → linear light (exact inverse at byte granularity). |
| `POINT_FLOATS = 8`, `MESH_VERTEX_FLOATS = 8`, `MESH_UNIFORM_FLOATS = 168`, `SHADOW_MAP_MIN = 16`, `SHADOW_MAP_DEFAULT = 2048`, `SHADOW_MAP_MAX = 4096` | Packing and shadow-map constants (v0.13.0: 152 → 160; v0.14.0: 160 → 168; `ENV_FACE_COUNT = 6`). |

### Readback (`src/readback.blood`)

| Signature | Meaning |
| --- | --- |
| `RenderTarget.readback_rgba8(rt) -> png.Image fails { GpuError }` | Read back an `Srgba8` target: `png.Image { w, h, rgba }` tightly packed row-major top-to-bottom (`w*h*4` bytes), sRGB-encoded as stored. `.UnsupportedFormat` for `Rgba16f`, `.FrameState` while open / before the first completed frame. |
| `readback_png(rt) -> Vec<u8> fails { GpuError }` | `readback_rgba8` + `png.encode` (deterministic PNG bytes: filter 0, one IDAT). |
| `readback_image(rt) -> png.Image fails { GpuError }` | Convenience alias for `rt.readback_rgba8()`. |

### Presentation bridge (`src/ui_bridge.blood`)

| Signature | Meaning |
| --- | --- |
| `image_id(slot: ui.ExternalSlot) -> ui.ImageId` | `ui.ImageId.external(slot)` — pass to `View.image(key, size, id)`. |
| `present_to_window(ctx, mut window, rt, slot, premultiplied: bool) -> bool needs { gpu3d.GpuMetal, ui.WindowHost, ui.MacUnsafeHost } fails { GpuError }` | Bind `rt`'s colour texture to `window`'s external image `slot` via `ui.Window.bind_external(..., .MetalTexture, ptr, premultiplied)`. Fails `.UnsupportedFormat` for `Rgba16f` targets, `.BadHandle` for a stale target. |
| `unbind_window(mut window, slot) needs { ui.WindowHost }` | `ui.Window.clear_external` — pkg/ui drops its retain; the context still owns the texture. |

### Bench (`src/bench.blood`, `tests/bench_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `bench() -> u8 needs { std.sys.Stdio, gpu3d.GpuMetal } fails { GpuError }` | Run clear + 200k points + 280k points + 51k-triangle sphere + HDR post (4× MSAA `Rgba16f` 1280×880, UnrealBloom 0.55/0.8/0.85 + ACES: post-only, and scene [32768 tris + 1024 additive points] + post) + SSAO scene + v0.11.0 card field (576 overlapping leaf cutout cards 4× MSAA `Rgba16f` + PostChain ACES-only, no-mip cutoff vs mip+Aniso8 cutoff vs mip+Aniso8+A2C) + v0.12.0 material/instancing + v0.13.x scenes (`bench_v13`) + v0.14.0 SSR 12/24/48, parallax 8/16, flutter scenes (`bench_v14`) + v0.15.0 SSR bilateral-vs-half-res upsample and CustomShader 0/1/2 texture-slot scenes (`bench_v15`) for 30 frames each; prints the report; returns 0 when all hold ≥ 30 fps wall, 1 otherwise. Roots: `blood run --release gpu3d.main -- --bench` and `blood test . --release -k "release bench" --show-output`. |

### Material v3: ORM, face-set env, detail, aerial, wind, backlight, contact AO (v0.13.0; `src/draw.blood`, `src/env_faces.blood`, `src/context.blood`, `src/ao.blood`, `src/shadow.blood`, `src/pack.blood`, `src/gpu3d_metal.m`)

| Signature | Meaning |
| --- | --- |
| `MeshOpts.orm_texture: Option<Texture>` | ORM map (linear RGBA8, slot 5 / sampler 4, sampled with mesh UV through the texture's own mip/wrap sampler): R AO multiplies ambient + hemisphere only (never sun/specular/env/translucency/emissive); G multiplies `opts.roughness`; B adds to `opts.metallic` (clamped 0..1); A spare. `.None` (default) binds 1×1 white. Default `opts.roughness = 1.0`, `opts.metallic = 0.0` for mapped draws. |
| `MeshOpts.detail_texture: Option<Texture>`, `detail_scale: f32`, `detail_strength: f32`, `detail_world_uv: bool`, `detail_normal: bool` | Detail overlay at slot 9 / sampler 7 (default `.None`, 1.0, 0.25, false, `detail_normal false` v0.13.1). `detail_scale` must be finite `> 0`; `detail_strength` in `[0,1]`; `dl = dot(sample.rgb, (0.2126,0.7152,0.0722))`, factor `max(1 + detail_strength*(2*dl - 1), 0)` multiplies albedo after tint/inst_tint and pre-light fog; UVs = `(world.x, world.z)*detail_scale` when `detail_world_uv`, else `in.uv*detail_scale`. Strength 0 or `.None` leaves albedo untouched (byte-identical). **v0.13.1:** `detail_normal = true` (with a texture; extra-flag bit 32) decodes RGB as a tangent-space normal `n = rgb*2 - 1` instead, skips the luma modulation, adds `detail_strength * n.xy` to the base tangent normal (flat or `normal_texture`), renormalizes, and shades through the derivative cotangent frame of the detail UVs (world XZ frame when `detail_world_uv`); takes the material-v2 branch; `detail_strength = 0` is flat; `detail_normal = false` is byte-identical to v0.13.0. Never applied in shadow/AO depth passes, points, quads or CustomShader. |
| `Aerial { colour: [f32;3], density: f32, strength: f32, height_scale: f32, base_y: f32, sun_hint: f32 }` (`@derive(Copy)`), `Aerial.new(colour, density, strength, height_scale, base_y, sun_hint)` | Per-mesh aerial perspective in `g3d_mesh_fs` only (eye-distance `Fog` unchanged). Validation: finite colour ≥ 0, density ≥ 0, strength in `[0,1]`, height_scale ≥ 0 (0 disables height falloff), finite base_y, sun_hint in `[0,1]`. Shader: `hf = exp(-max(y - base_y, 0)/height_scale)` (1 if height_scale 0), `od = density*strength*0.5*(hf_frag + hf_eye)*eye_dist`, `af = 1 - exp(-od)`, `inscatter = colour*(1 + sun_hint*max(dot(normalize(wpos-eye), sun_dir),0)^4)`, `outc = mix(outc, inscatter, af)` after post-light fog; strength 0 or density 0 is byte-identical. |
| `Wind { amp: f32, freq: f32, height: f32, dir: [f32;2] }` (`@derive(Copy)`), `Wind.new(amp, freq, height, dir)`, `wind_valid(w) -> bool` | Wind sway in all six vertex shaders (main, instanced, shadow, instanced shadow, AO depth, instanced AO depth): `amp >= 0`, `height > 0`, `freq` finite, `dir` finite non-zero XZ, all finite. `bend = clamp(local.y/height, 0, 1)^2`; `ph = fract(sin(dot(seed.xz, (12.9898, 78.233)))*43758.5453)*(2π)` where `seed = (u.model * im)(0,0,0,1)` (rigid uses `u.model` origin; instanced uses `u.model*im` so the 20-float instance record is unchanged); `gust = sin(t*freq + ph) + 0.35*sin(t*freq*2.3 + ph*1.7 + 1)`; world XZ displacement `normalize(dir) * (amp * bend * gust)`. `amp = 0` or `.None` takes the v0.12 path (byte-identical). Invalid wind fails `.BadInput` in draw_mesh, draw_mesh_instanced, ShadowMap.draw_mesh/_instanced (after `cast_shadow` gate) and draw_mesh_depth/_instanced. Backlight is unaffected; normals are not rotated. |
| `MeshOpts.backlight_floor: f32` | Default 0.0, valid `[0,1]` (invalid `.BadInput` via `mat_params_valid`). In translucency only: `trans_vis = max(sun_vis, floor)`; unshadowed fragments unchanged, shadowed canopy keeps a warm minimum transmission. |
| `GpuContext.set_time(ctx, t: f32) -> () fails { GpuError }`, `GpuContext.time(ctx) -> f32` | Context-wide wind time (default 0, finite only else `.BadInput`; stale context → `.BadHandle` / `time()` 0). Read by every draw wrapper for `mesh_uniform_floats` and by the AO depth wind array; one value per frame keeps main, shadow and AO attached. |
| `EnvFaceSet { sharp: Texture, rough: Texture, face_px: u64 }` (`@derive(Copy)`), `EnvAtlas { w, h, face_px, blur, sharp: Vec<u8>, rough: Vec<u8> }`, `env_atlas_new(face_px, blur)`, `env_atlas_add(mut a, face, img: png.Image) -> ()`, `env_atlas_blur(mut a) -> ()` | Six-face 2D reflection atlas pair (sharp sRGB + box-blurred rough sRGB; `3*face_px × 2*face_px`, face order 0 +X, 1 −X, 2 +Y, 3 −Y, 4 +Z, 5 −Z). `ENV_FACE_COUNT = 6`. `env_atlas_add` ignores out-of-range faces / size mismatch; `env_atlas_blur` blurs each face cell in place (`blur` texels, two separable passes, clamp-to-cell-edge; `blur = 0` copies sharp to rough). |
| `GpuContext.env_faces_upload(ctx, a: EnvAtlas) -> EnvFaceSet`, `set_env_faces(ctx, set)`, `clear_env_faces(ctx)`, `env_faces_enabled(ctx) -> bool` | Uploads both sRGB textures (clamp, no mips) and binds the face set context-wide (`env mode 2`, overrides analytic `set_env` gradient for all lit draws on every target). `.BadInput` for `face_px == 0` or atlas dims ≠ `(3*face_px, 2*face_px)`; `.BadHandle` on stale context/textures. Textures must stay alive while bound. In MSL: dominant reflection axis selects face; roughness linearly blends sharp → rough; Fresnel `F0 + (max(1 - roughness, F0) - F0)*(1-ndv)^5`, `F0 = mix(0.04*specular, albedo, metallic)`. |
| `capture_env_atlas(ctx, zenith, horizon, ground, sun_dir, face_px) -> (EnvAtlas, f64) fails { GpuError }`, `capture_env_faces(...) -> (EnvFaceSet, f64) fails { GpuError }`, `env_face_basis(face) -> (Vec3, Vec3, Vec3)` | Reference capture helper: 6 face renders of the analytic dome via a runtime `CustomShader` into an `Srgba8` render target, readback, CPU atlas assembly, box blur (`blur = max(1, face_px/8)`) and upload (`capture_env_faces`). `face_px` 1..2048 (`.BadInput` outside); `ms` is wall ms of render+readback+atlas build (`capture_env_atlas`) or including the two texture uploads (`capture_env_faces`); 6×128² measured 2.8–3.4 ms dome-only; app ground/horizon adds ~5–8 ms one-time. `env_face_basis` returns (normal, U, V) for face 0..5. |
| `Ao.full_res: bool` (v0.13.0; default `false`) | On `Ao`: full-resolution raw + blur AO textures (`w × h` instead of half) and the AO factor also multiplies the **sun** term (diffuse, sun specular, back-lit translucency) through extra flag bit 16; ambient/hemisphere scaling as before. Recommended `radius_m ≈ 0.5`, `bias_m ≈ 0.01–0.02`, `samples 8–12`, `strength ≈ 0.35`, day-only. Cost at 1280×880 (12 samples, crease bench): full pass 0.64–0.85 ms GPU / 1.01–1.22 ms wall vs half 0.21–0.38 ms GPU; +13.5 MB RGBA16F (`Rgba16f` raw+blur full res). Switching reallocates the pass's textures; half-res mode is byte-identical to v0.12. |
| Texture slots (lit-mesh fragment; v0.13.0 — final table superseded by the v0.14.0 slot/sampler table above) | 0 albedo, 1 emissive, 2 shadow, 3 AO, 4 normal, 5 ORM, 6 env sharp, 7 env rough, **8 reserved in v0.13 (interior mapping; NOT implemented — reassigned to detail layer B in v0.14.0)**, 9 detail. Samplers 0 albedo, 1 emissive/shadow, 2 AO, 3 normal, 4 ORM, 5 env faces (linear clamp), 6 unused in v0.13 (detail2 in v0.14.0), 7 detail; 8 samplers total (Metal allows 16 per stage). |
| Mesh uniform block 152 → 160 floats (640 B; v0.13.0 — v0.14.0 extends to 168, see above) | `MESH_UNIFORM_FLOATS = 160` in v0.13.0 (168 in v0.14.0). 148..152 `mat_params4 = (wind amp, freq, height, time_s)`; 152..156 `mat_params5 = (wind dir x, y, backlight_floor, extra_flags)`; 156..160 `mat_params6 = (aerial r, g, b, density*strength)`. `extra_flags` bits: 1 ORM, 2 detail, 4 detail world-UV, 8 aerial, 16 ao_sun (staged by the C bridge from the bound `Ao.full_res`), 32 detail_normal (v0.13.1, set only with a detail texture). Reclaimed v0.12 `.w` lanes: 75 `ambient.w = aerial_base_y`, 79 `emissive.w = detail_strength`, 87 `tint.w = aerial_height_scale`, 95 `fog_params.w = aerial_sun_hint`, 103 `hemi_ground.w = detail_scale` (0 when the feature is off; `mat_params2.z` is env mode 0/1/2). `mesh_uniform_floats` gained trailing `time_s: f32` and packs all v0.13 terms from `mat`. |
| FFI (C bridge) changes (v0.13.0; v0.14.0 changes in the table above) | `gpu3d_draw_mesh(ch, tid, mid, albedo_id, emissive_id, normal_id, orm_id, detail_id, u, u_n, flags, alpha_cutoff)` and `gpu3d_draw_mesh_inst(..., inst_id, albedo_id, emissive_id, normal_id, orm_id, detail_id, u, u_n, flags, alpha_cutoff)` gained the two texture ids; `gpu3d_draw_mesh_depth` / `_inst` gained `const float *wind, size_t wind_n` (8 floats: amp, freq, height, time, dir.x, dir.y, 0, 0) and `G3DDepthU` is now 160 bytes (model 16 + view_proj 16 + wind 8 floats); `gpu3d_ao_compute` gained `uint64_t full_res` before `strength`; new `gpu3d_ctx_set_env_faces(ch, sharp_id, rough_id, face_px)`, `gpu3d_ctx_env_faces_info(ch, out4)`, `gpu3d_ctx_set_time(ch, t)`, `gpu3d_ctx_time(ch) -> f64`. Shadow depth draws use the same 160-float block (640 bytes) and `u_n >= 160`. |
| Consumer-visible (KI-51) | `MeshOpts` +8 fields (struct literals must add them), `Ao` +`full_res` (struct literals must add it), `MESH_UNIFORM_FLOATS` 152 → 160, `mesh_uniform_floats` +`time_s`, new public types/functions above (plus `bench_v13`). Defaults are byte-identical to v0.12.0 (all existing pinned hashes unchanged; tail and reclaimed lanes are 0). |
| Consumer-visible (KI-53, v0.13.1) | `MeshOpts` +1 field `detail_normal: bool` (struct literals must add it; `MeshOpts.default()` updated with `false`); `extra_flags` bit 5 (32) now means detail-normal mode. No uniform size, FFI, function-signature or type changes; defaults byte-identical to v0.13.0 (all pinned hashes unchanged). |

### v0.17.0: depth_write, pane_sheen, point size clamp, shadow extent helpers (`src/draw.blood`, `src/pack.blood`, `src/shadow.blood`, `src/buffers.blood`, `src/gpu3d_metal.m`, `tests/wave14_tests.blood`)

**v0.17.0 API**

| Signature | Meaning |
| --- | --- |
| `MeshOpts.depth_write: bool` (default `true`) | Depth write for a depth-tested draw. With `depth_test = true` and `depth_write = false` fragments test `less_equal` against the current depth but do not write it (cached `MTLDepthStencilState` in the bridge: `LessEqual`, `depthWriteEnabled = NO`). Draw `flags` bit **128** = no write (sent by `draw_mesh` and `draw_mesh_instanced`; add-on bits 1 cull, 2 depth_test, 4 blend_alpha, 8 ao, 16 alpha_test, 32 double_sided, 64 a2c). Ignored when `depth_test = false` (already `Always`/no-write) and by the depth-only shadow/AO passes. Default `true` is byte-identical to v0.16.0. |
| `MeshOpts.pane_sheen: bool` (default `false`) | Extra-flag bit **16384** (`mat_params5.w` / uniform lane 155). Enables the pane-sheen block in `g3d_mesh_fs` (only when an ORM map is bound): `pa = orm.a`, `pm = 1 - smoothstep(0.34, 0.66, pa)` (pane where `orm.a < 0.5`), `V = normalize(cam - wpos)`, `R = reflect(-V, n)`, env = face-set sample (`env_faces`, roughness = material roughness) when bound else `g3d_env_gradient(R)`, `F = pow(1 - clamp(N·V), max(power, 1))`, term `= env * F * strength * pm`; max-channel headroom guard: if `max(outc) + max(term) > 0.80` scale the term by `(0.80 - max(outc)) / max(term)` clamped to `[0, 1]` (bounds the addition, never darkens the base). Added before fog/aerial. No geometry, refraction, blur, parallax, shadow or AO scaling; `mat2` branch is forced so the sheen takes the material-v2 arithmetic path. Note the mask is ORM alpha (facade keeps the pane mask there; the opening mask lives in a separate texture, facade v0.9). |
| `MeshOpts.pane_sheen_strength: f32`, `MeshOpts.pane_sheen_power: f32` | Strength in `[0, 4]` (default `0.0`, recommended `0.8`), Fresnel exponent in `[0.5, 32]` (default `5.0`). Packed into the previously-zero `mat_params8.zw` lanes (uniform floats 166/167) only when `pane_sheen` is `true`; both lanes are 0 when off, so the default uniform is byte-identical to v0.16.0. Validated finite in `mat_params_valid` (`.BadInput` on the lit-mesh paths). At 0.8 / 5: 0° ~0 DN, 45° ~1 DN, 70° ~19 DN, 85° grazing ~77 DN on the 12 m probe wall; ORM alpha 255 changes nothing; strength 1.6 on a near-clipped bright pane stays < 235 DN. |
| `POINT_SIZE_MAX_PX: f32 = 2048.0` (const, `src/pack.blood`) | Cap mirrored by `g3d_points_vs`: `size_px = size * size_scale` (then `* ref_dist / max(clip.w, 1e-4)` when `attenuate`); a non-finite value (`!(size_px > -1e30 && size_px < 1e30)`, i.e. NaN/±Inf) becomes 0, then `size_px = clamp(size_px, 0.0, 2048.0)` (negatives also 0). Applied before the corner offset; defaults/ordinary sizes are unchanged. KI-71. |
| `PointCloud.release` immediate contract | See Lifetime rule 5a: release removes the handle at once; callers keep handles alive until the last referencing command buffer completed (after `batch_end` inside a `FrameBatch`). No library-side deferred release yet (future KI note). |
| `SHADOW_HALF_EXTENT_M = 280.0`, `SHADOW_HALF_EXTENT_LOW_M = 560.0`, `SHADOW_EXTENT_HIGH_SUN_DEG = 15.0`, `SHADOW_EXTENT_LOW_SUN_DEG = 8.0`, `shadow_half_extent_for(sun_alt_deg: f64) -> f64` | `w = clamp((15 - alt) / 7, 0, 1)`, result `280 + 280 * w`; NaN altitude -> 280. Pure; library defaults unchanged. |
| `shadow_config_extent(sun_dir: geom.Vec3, half_extent_m: f64, light_dist_m: f64, near_m: f32, far_m: f32) -> ShadowConfig` | Builds `look_at(sun_dir_norm * light_dist_m, origin, up)` (`up = (0,0,-1)` when `|sun_dir.y| > 0.99` else `(0,1,0)`) × `ortho_projection(half, half, near_m, far_m)` and wraps it in `ShadowConfig.new(...)`. Non-unit sun dirs normalise; zero/NaN dir -> `(0,1,0)`; non-finite/non-positive `half_extent_m` -> `SHADOW_HALF_EXTENT_M`; `light_dist_m` -> 1000. Metadata stays `ShadowConfig.new` defaults — set `map_size`/`pcf`/`bias`/`cutout_lod_max`/`softness` on the returned value. |

**Uniform / flag map (v0.17.0)**

- Mesh uniform block stays **192 floats / 768 B**. `mat_params8` (floats
  164..168) = `(flutter_amp, flutter_freq, pane_sheen_strength,
  pane_sheen_power)`; `.zw` were spare zeros in v0.14–v0.16 and stay 0 unless
  `pane_sheen` is on. No slot/sampler changes (texture 0..10, sampler 0..8).
- `extra_flags` (lane 155) bits: 1 ORM, 2 detail, 4 detail world-UV, 8 aerial,
  16 ao_sun, 32 detail_normal, 64 ssr, 128 leaf_transmission, 256 detail2,
  512 SSR ReplaceEnv (context-staged), **1024 probes**, **4096 alpha_from_orm**,
  **8192 aerial sky_sample**, **16384 pane_sheen**.
- Draw-call `flags` argument bits (separate from `extra_flags`): 1 `cull_back`,
  2 `depth_test`, 4 `blend_alpha`, 8 `ao`, 16 `alpha_test`, 32 `double_sided`,
  64 `alpha_to_coverage`, **128 `!depth_write`** (v0.17.0). Shadow/AO depth
  passes use their own flags (cull/alpha_test/double_sided only).
- MeshOpts: see the Drawing table and v0.17.0 header; `depth_write` defaults
  `true`, `pane_sheen` `false`, `pane_sheen_strength` `0.0`, `pane_sheen_power`
  `5.0`.

**Tests / bench v0.17.0**

- `tests/wave14_tests.blood` (4 tests, 144 total): pure flags/layout/validation
  + shadow extent helper geometry; depth_write mesh + instanced occlusion;
  pane_sheen angle response / wall mask / 0.80 guard / BadInput; point clamp +
  non-finite sanitiser.
- No new bench scene: all features are default-off/byte-identical and the
  spike measurements were made on a loaded host (0K depth_write state no cost /
  defaults byte-identical; 0G pane_sheen +~0.1 ms loaded at 1280x880, 0 extra
  tris; 0S2 extent-only day+night byte-identical, +0.0035 ms) — see
  [BENCH.md](BENCH.md) §v0.17.0 (loaded, annotated).

### v0.35.0: planar mirror clip / projection-row fix (`src/camera.blood`, `tests/wave35_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `oblique_clip(proj, plane) -> geom.Mat4` (fixed v0.35.0) | View-space near-plane replacement: orients `plane` so the kept half-space (away from the view-space eye) is positive (`plane[3] > 0` negated), maps the plane to `z_ndc = 0`, and scales row 2 by `1 / M` where `M` is the max `(plane·v)/w` over the four far-plane clip corners `(±1, ±1, 1, 1)` → `z_ndc ∈ [0, 1]` over the whole visible frustum (0 at the plane, 1 at the farthest far corner, monotone along each ray). Replaces the v0.33.0 Lengyel single-corner `plane·2/dot` row, which clipped past ~2× the eye-to-plane distance and could keep the wrong half-space on oblique planes. Returns `proj` unchanged for singular/non-finite/degenerate (`M <= 1e-12`) input. |
| `plane_in_view(view, plane) -> [f32;4]` (sign fixed v0.35.0) | Transforms the world plane by `(view⁻¹)ᵀ` and orients it so the kept half-space is positive and the view-space eye is on the clipped side (`c[3] <= 0`). For `Camera.mirrored` the positive side is the world geometry on the main camera's side of the mirror (the reflected world); below-mirror geometry is negative. |
| `Camera.mirrored(cam, plane)`, `Camera.mirror_matrix(plane)`, `Camera.view`, `Camera.projection` | Unchanged API. `view = look_at · mirror_matrix(plane)` (det −1); `projection = oblique_clip(perspective, plane_in_view(view, plane))`; `Camera.mirrored` normalises the plane via `mirror_plane_norm` (a zero normal leaves an ordinary camera). Mirror pass = reflected world on the eye side; `set_reflect_pass(true)` still flips winding. |

### v0.33.0: decal plane-clip fix, `RenderTarget.color_texture`, planar fragment gate + mirror pass (`src/camera.blood`, `src/context.blood`, `src/draw.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `tests/wave33_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `decal_view_z(depth: f64, view_proj: geom.Mat4, view: geom.Mat4) -> f64` | Pure mirror of the depth-equal decal gate (KI-W15-2 fix): `A = dot(VP_row2.xyz, V_row2.xyz)`, `B = VP_row2.w − A·V_row2.w`, `z = −B/(depth + A)`; correct for pitched/yawed cameras and (approximately) oblique-clipped projections, unlike the v0.30 `VP[2][2]`/`VP[3][2]` form. Row 2 is `m[2], m[6], m[10], m[14]`. |
| Decal draw variants (internal): `g3d_mesh_decal_fs`, `g3d_mesh_decal_vel_fs`, `g3d_mesh_decal_gb_vel_fs` | A `MeshOpts.decal_depth_equal` draw is now accepted on `velocity` and combined `gbuffer+velocity` targets: the extra attachments are declared with `MTLColorWriteMaskNone` and the fragment returns zeros, so velocity/G-buffer keep the receiver's values; the draw always runs with the velocity flag off. Decal on a G-buffer-only target stays `.BadInput`; decal + bindless is still rejected. |
| `RenderTarget.color_texture() -> Texture` | Wraps colour attachment 0 (single-sample colour, or the resolve texture at 4× MSAA) as a shared `Texture` that never frees it; `.UnsupportedFormat` on `depth_only`, `.BadHandle` on a released target. `Rgba16f` targets report `.Rgba8`/`w*h*4` as the texture-format placeholder (the attachment keeps its HDR format). |
| `PlanarRefl { vp_mirror, tex, strength, plane: Option<[f32;4]>, epsilon_m: f32 }` | `.None` = v0.32 additive hook (byte-identical). `.Some([a,b,c,d])` (world plane, unit normal) enables the per-fragment gate: `dot(N, n) > 0.6 && |plane·wpos| < epsilon_m` replaces the env term with `mirror · Fresnel(F0, roughness) · env_reflect` mixed by `strength`; all other fragments keep the env term. |
| `GpuContext.set_reflect_pass(on: bool) fails { GpuError }`, `reflect_pass_on() -> bool` | Mirrored-pass front-face winding flip (context state, lit mesh/instanced draws): a reflection view reverses projected winding, so the mirror pass declares clockwise front faces. |
| `Camera.mirrored(cam, plane) -> Camera`, `Camera.mirror_matrix(plane) -> geom.Mat4`, `mirror_plane_norm(plane)`, `plane_in_view(view, plane)` | Mirror camera: `Camera` gained `mirror: Option<[f32;4]>` (default `.None`; consumer-visible field), `view()` becomes `look_at · mirror_matrix(plane)` (screen-aligned reflection) and `projection()` oblique-clips at the plane. `mirror_matrix` is the plane reflection (`I − 2nn^T`, translation `−2dn`, det −1); a degenerate normal is the identity. |

FFI: `gpu3d_target_color_texture`, `gpu3d_ctx_set_reflect_pass`, `gpu3d_ctx_reflect_pass`; `gpu3d_ctx_set_planar` params grew to 23 floats (`[strength, vp_mirror×16, plane_on, epsilon_m, plane×4]`).

### v0.32.0: two-cascade shadows, `ToneCurve`/`ToneLook` (`src/shadow.blood`, `src/post.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `tests/wave32_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `ShadowConfig.cascades: u64`, `ShadowConfig.cascade_split_m: f64`, `ShadowMap.near: Option<Texture>` | 1 (default) or 2 cascades; near orthographic half-extent in metres (finite `> 0` at 2). The near map is shared (`Texture` wrapper, not owned) and the lit shader blends far→near over a 5 % band at its border. FFI: `gpu3d_shadow_new(..., softness, cascades, cascade_split_m)`, `gpu3d_shadow_near_tex(ctx, id)`. |
| `ToneCurve { AcesR160, Agx }`, `ToneLook { toe_lift, highlight_desat, saturation }`, `ToneLook.identity()`, `PostSettings.tone_curve`, `PostSettings.tone_look` | `.AcesR160` default (byte-identical); `.Agx` = monotone log2/tanh base s-curve (0.98 ceiling). Tone look applies display-space toe lift / highlight desaturation / saturation after the curve, before `Look`; `.None` default. FFI: `gpu3d_post_process(..., shoulder, tone)`, `gpu3d_post_process_ssr(..., ssr, tone)`, `gpu3d_post_process_taa(..., params, tone)` with `tone = [curve, look_on, toe, highlight_desat, saturation, 0, 0, 0]`. |

### v0.31.0: compressed texture formats, `.bcn` container, BCn upload, `normal_xy_only` (`src/buffers.blood`, `src/bcn.blood`, `src/draw.blood`, `src/pack.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/rt.blood` via the bridge, `tests/wave31_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `TexFormat { Rgba8, Bc7, Bc5, Bc4 }`, `TextureOpts.format`, `Texture { …, format, block_bytes, level_bytes }`, `Texture.bytes(tex) -> u64` | Storage format (default RGBA8), per-block bytes (16 BC7/BC5, 8 BC4) and total level bytes; `texture_level_bytes(w, h, format, level)` / `tex_format_block_bytes(format)` pure helpers. |
| `BcnImage { w, h, format, srgb, wrap, levels, data }`, `BcnLevel { w, h, offset, size }`, `bcn_parse(bytes) -> BcnImage`, `bcn_build(img) -> Vec<u8>`, `BcnError { BadMagic, BadFormat, BadSize, Truncated, BadLevel, SizeMismatch }` | Pure `.bcn` container (`BCN1`): header 19 B + 24 B per level + block-padded payload, little-endian; exact mip-chain dims and level sizes validated; `BCN_HEADER_BYTES`, `BCN_LEVEL_ENTRY_BYTES`, `BCN_MAX_LEVELS` 16. |
| `GpuContext.texture_from_bcn(ctx, img, opts) -> Texture` | BC7/BC5/BC4 upload with pre-baked levels (one `replaceRegion` per level, no GPU mip generation), sampler from `opts.mip`/`opts.wrap`, sRGB only BC7. Bindless accepts the texture; RT material slices reject it `.UnsupportedFormat`. |
| `MeshOpts.normal_xy_only: bool` | BC5 normal-map reconstruction (`nz` from XY) before `normal_strength`; extra-flag 262144; default off. |

FFI: `gpu3d_tex_new_bcn(ctx, data, level_info, n_levels, fmt, srgb, wrap, mip_mode)` (level_info = 4 u64 per level: w, h, offset, size).

### v0.30.0: combined G-buffer + velocity target, depth-equal decal draw (`src/context.blood`, `src/draw.blood`, `src/pack.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v30.blood`, `tests/wave30_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `TargetOpts { …, velocity: true, gbuffer: true }` | Single-sample combined target: `colorAttachments[0]` colour, `[1..5]` the five G-buffer-lite `RGBA16F` attachments, `[6]` the `RG16F` velocity. Lit/instanced draws use `g3d_mesh_gb_vel_fs` (velocity VS + G-buffer+velocity FS, separate MSL module) while `GpuContext.set_velocity(..., on = true)`; other draws clear `[6]` only. Still `.BadInput` with `samples = 4` or `depth_only`. |
| `RenderTarget.mrt_bytes() -> u64`, `RenderTarget.gb_with_velocity() -> bool`, `RenderTarget.velocity_texture() -> Texture`, `RenderTarget.depth_texture() -> Texture` | Attachment accounting (`velocity_bytes + gb_bytes`; `w*h*44` combined); combined-target predicate; `Texture` wrappers sharing the target's velocity / readable depth (`depth_res` at 4× MSAA) that never free the attachment. `velocity_texture` fails `.UnsupportedFormat` without velocity; `depth_texture` without readable depth. |
| `MeshOpts.decal_depth_equal: bool`, `GpuContext.set_decal_depth(ctx, Option<Texture>, epsilon_m)`, `clear_decal_depth(ctx)`, `decal_depth_on(ctx) -> bool` | Depth-equal decal draw: `g3d_mesh_decal_fs` samples the bound 1× depth at the fragment's screen position, reconstructs the scene view z and discards when `|z_frag − z_scene| > epsilon_m`; depth test `less_equal`, no write. Requires `depth_test = true`, `depth_write = false`, `depth_func = .LessEqualWrite` and a bound depth (`.BadInput` otherwise); not combined with bindless/velocity/G-buffer. Extra-flag 131072, draw flag 2048. |
| `PostChain.process_taa`, `process_rt_accumulate`, `process_metalfx_temporal_denoised` | Unchanged signatures; all accept a combined target for `hdr`/`velocity`/`motion`/`gbuffer`/`depth_or_motion`. TAA on combined vs separate velocity is byte-identical on a static frame. |

FFI: `gpu3d_target_velocity_texture`, `gpu3d_target_depth_texture`, `gpu3d_ctx_set_decal_depth`, `gpu3d_ctx_decal_on`.

### v0.29.0: MTLTensor wrapper, tensor<> compute kernel, ML pipeline probe (`src/tensor.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v29.blood`, `tests/wave29_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `TensorDtype { F32, F16 }`, `GpuContext.tensor_supported() -> bool` | Element type; Metal 4 / MTLTensor availability (macOS 26+). |
| `GpuContext.tensor2d(w, h, dtype) -> Tensor2d`, `Tensor2d { w, h, dtype }`, `TensorInfo { w, h, rank, elem_bytes, kind, supported }` | 2-D `MTLTensor` (`dimensions {w, h}`, default row-major strides, `MTLTensorUsageCompute`, shared storage); `info()`, `write(bytes)` (`w*h*elem_bytes`), `read() -> Vec<u8>`, `release()`. |
| `Mtl4Cmd.blur_tensor3x3(src, dst)` | Encodes the MSL `tensor<device float, dextents<int,2>>` 3×3 edge-clamped box-blur kernel as an MTL4 compute pass: lazy MSL 4.0 library + compute PSO, argument-table `setResource:tensor.gpuResourceID` (buffer 0/1) + `int dims[2]` shared buffer (buffer 2), residency set attach, one pass mark. F32 same-shape tensors only. |
| `GpuContext.ml_pipeline_probe() -> MlPipelineProbe { descriptor_ok, input_rank, input_d0..d3, pso_built }` | API-only `MTL4MachineLearningPipelineDescriptor` input-dimension round trip (rank-4 `{1, 16, 64, 64}` at buffer 0); `pso_built` always false (no model/converter in repo). |

FFI: `gpu3d_tensor_supported/new/info/write/read/free`, `gpu3d_mtl4_blur_tensor`, `gpu3d_ml_probe`.

### v0.28.0: Metal 4 command path, residency sets, MTL4 timings, display-link pacing (`src/mtl4.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v28.blood`, `tests/wave28_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `GpuContext.mtl4_supported() -> bool` | `MTLGPUFamilyMetal4` + macOS 26 check (true on this M4). |
| `GpuContext.mtl4_queue() -> Mtl4Queue`, `Mtl4Info { supported, max_buffer_binds, max_texture_binds, max_sampler_binds, timestamp_hz, heap_capacity }` | Creates the MTL4 queue + allocator + compiler + argument table (4/2/2 bind slots) + 4-view `MTLTextureViewPool` + linear-clamp sampler + 1×1 white texture + 17-mark timestamp `MTL4CounterHeap`; `info()`; `q.begin() -> Mtl4Cmd`; `q.commit(cmd) -> Mtl4Commit`; `q.release()`. |
| `Mtl4Cmd.render_gradient(rt, tex: Option<Texture>, u: [f32; 16], clear: [f32; 4])`, `Mtl4Cmd.end()`, `Mtl4Cmd.release()`, `mtl4_gradient_msl() -> str` | One MTL4 render pass (`MTL4RenderPassDescriptor` + `MTL4RenderCommandEncoder`) of the deterministic gradient scene into `rt`'s colour texture; `mtl4_gradient_msl()` is the identical MSL source a classic `CustomShader` compiles as the byte-identity reference. `MTL4_GRADIENT_UNIFORMS = 16`, `MTL4_MAX_PASSES = 16`. |
| `Mtl4Commit { gpu_ms, heap_ms, passes, pass_ms }` | `gpu_ms` from `MTL4CommitFeedback`; `heap_ms` counter-heap span; `pass_ms[i]` per-pass boundary spans (length == `passes`). |
| `GpuContext.residency_set(capacity) -> ResidencySet`, `ResidencyInfo { count, allocated_bytes, committed, ended }` | `add_texture(tex)`, `add_target(rt)`, `add_buffer(SharedBuffer)`, `commit()`, `attach_cmd(Mtl4Cmd)` (`useResidencySet:`), `attach_queue(q)` / `detach_queue(q)`, `info()`, `end_residency()`, `release()`. |
| `GpuContext.display_link(w, h, min_fps, max_fps, preferred_fps) -> DisplayLink`, `DisplayLinkInfo { paused, min_fps, max_fps, preferred_fps, max_drawable_count, display_sync, preferred_frame_latency, width, height }` | Headless `CAMetalLayer` (BGRA8Unorm, 3 drawables, display sync on) + paused `CAMetalDisplayLink`; `info()`, `set_paused(bool)`, `set_rate(min, max, pref)`, `release()`. |

FFI: `gpu3d_mtl4_available/queue_new/queue_free/info/ts_freq/begin/cmd_free/render_gradient/end/commit`, `gpu3d_rs_new/add_texture/add_target/add_buffer/commit/attach_cmd/attach_queue/detach_queue/info/end_residency/free`, `gpu3d_display_link_new/info/pause/set_rate/free`.

### v0.27.0: memory toolbox — heap aliasing, sparse textures, MTLIO uploads, shared buffers (`src/memory.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v27.blood`, `tests/wave27_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `GpuContext.heap_alias(w, h, format, count) -> HeapAlias`, `HeapAlias { w, h, format }`, `HeapAliasInfo { heap_bytes, texture_bytes, count, active }` | One `MTLHeapTypePlacement` heap, `count` (1–16) textures at offset 0; `heap.info()`, `heap.use(index) -> RenderTarget` (`.FrameState` if already active), `heap.end_use()`, `heap.release()`. |
| `GpuContext.sparse_supported() -> bool`, `GpuContext.sparse_texture(w, h) -> SparseTexture`, `SparseInfo { supported, w, h, page_bytes, total_pages, mapped_pages, tier }` | Placement-sparse RGBA8Unorm texture (16 KiB pages, 64×64-aligned dims/regions); `info`, `map_region(x,y,w,h)`, `unmap_region`, `readback_region(x,y,w,h) -> Vec<u8>`, `release`. |
| `GpuContext.io_queue(mode: IoMode, queue_depth) -> IoQueue`, `IoMode { Concurrent, Serial }`, `IoUpload { id, bytes }`, `IoStatus { Pending, Complete, Failed, Cancelled }` | `MTLIOCommandQueue` (depth 1–64); `io.load_file(path, bytes) -> IoUpload` into a shared buffer; `io.poll(upload)`, `io.bytes(upload) -> Vec<u8>` (`.FrameState` until complete), `io.release_upload(upload)`, `io.release()`. |
| `GpuContext.buf_new_shared(bytes) -> SharedBuffer`, `SharedBuffer { id, bytes }` | `MTLStorageModeShared` dynamic buffer; `write(offset, data)`, `read() -> Vec<u8>`, `storage_mode()` (0 = shared), `gpu_probe() -> Vec<f32>` (fragment reads 4 floats directly), `release()`. |

FFI: `gpu3d_heap_alias_new/info/use/end/free`, `gpu3d_sparse_supported/new/info/map/unmap/readback/free`, `gpu3d_io_queue_new/free`, `gpu3d_io_load_file/poll/upload_read/upload_free`, `gpu3d_buf_new_shared/write/read/info/gpu_probe/free`.

### Storage modes (v0.27.0 audit)

| gpu3d resource / class | `MTLStorageMode` today | CPU→GPU / GPU→CPU path |
| --- | --- | --- |
| Render target colour, single-sample (`Srgba8`, `Rgba16f`) | **Shared** | CPU clear params inline; GPU renders; readback still blits to a Shared staging buffer (see below) |
| Render target colour, MSAA 4× (`msaa_tex`), resolve `tex` | Private (msaa) / Shared (single-sample `tex`) / Private (`velocity`, `gb_*`, `fx_output`) | GPU-internal resolve; readback blits |
| Depth (`depth`, `depth_res`), `depth_only` target | **Private** | GPU only; `readback_depth_f32` blits to Shared staging |
| Velocity / G-buffer attachments (`velocity`, `gb_normal/rough/diffuse/specular/ray`) | **Private** | GPU writes; `readback_velocity`/`readback_gb` blit to Shared staging |
| `metalfx_target` outputs (`fx_output`) | **Private** | MetalFX writes; `readback_rgba8` blits |
| Texture uploads, RGBA8 (`ctx.texture(..., srgb=false/true)`) | **Shared** | one-way CPU bytes → GPU sample; **no blit** |
| RGBA16F texture (`texture_f16`) | **Private** | CPU upload staging + blit (GPU-only thereafter) |
| Mesh/point/instance buffers (`ctx.mesh`, `point_cloud`, `instance_batch`) | **Shared** | one-way `newBufferWithBytes`; **no blit** |
| Shadow map texture | **Private** | GPU only |
| Post FX textures (bloom, TAA history, AO, SSR, RT accumulation ping-pong) | **Private** | GPU only; post passes read/write In-place via post chain |
| RT scene buffers (triangles, primitives, materials) | **Shared** (geometry/primitive index upload) | uploaded once; GPU builds intersection data |
| RT material/primitive array buffers | **Private** | GPU built, GPU read |
| RT hit/scratch buffers | **Shared** (hit buffer uploads, stats) / **Private** (build scratch) | hit records written GPU, read CPU `readback_rt_*` (blit-free memcpy from Shared) |
| Bindless argument buffers (`ctx.bindless_init`) | **Shared** | CPU encodes `MTLArgumentEncoder` output once, GPU reads; **no blit** |
| Target readback staging (`rbuf`) | **Shared** | blit Private→Shared, or CPU memcpy for `readback_rt_*` |
| `buf_new_shared` (v0.27.0) | **Shared** | CPU memcpy write → GPU fragment buffer read; **no blit** |
| MTL4 gradient uniform block (`Mtl4Queue`, v0.28.0) | **Shared** (persistent 64-byte `MTLBuffer`) | CPU memcpy per draw → `MTL4ArgumentTable setAddress` (buffer 0); **no blit** |
| MTL4 view-pool texture binding (v0.28.0) | texture's own storage (`Shared`/`Private`) | bound by `MTLResourceID` from a 4-view `MTLTextureViewPool` (`setTexture:atIndex:`) — no `useResource` call |
| MTLTensor (`Tensor2d`, v0.29.0) | **Shared** | CPU `replaceSliceOrigin`/`getBytes` slice copy (memcpy, no blit); GPU compute via `MTL4ArgumentTable setResource:` with `gpuResourceID` — **needs residency for tensors > 16 KiB (KI-100)** |

**Blit round-trips called out:** (1) `RenderTarget.readback_rgba8` on a **single-sample Shared colour target** still runs a texture→buffer blit into a Shared staging buffer even though the colour texture is itself Shared and CPU-visible — a direct `getBytes` copy could avoid the blit (left unchanged in v0.27.0 to keep every existing readback byte-identical; candidate for a later opt-in `readback_shared_direct`). (2) MSAA resolve, depth/velocity/G-buffer/fx readbacks and RGBA16F texture uploads require blits because those resources are Private (necessary). (3) Mesh/point/instance/texture uploads and bindless argument buffers are Shared one-way (no CPU readback blit). (4) Uniform blocks are passed inline via `setVertexBytes`/`setFragmentBytes` (no buffer object, no blit). (5) `readback_rt_hits`/`rt_stats` read Shared buffers directly by memcpy. Limits/KI: KI-97, KI-98.

### v0.26.0: MetalFX TemporalDenoised wrapper over the G-buffer-lite (`src/metalfx.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v26.blood`, `tests/wave26_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `DenoisedOpts { reset, jitter_x, jitter_y, motion_scale_x, motion_scale_y, pre_exposure, depth_reversed, reactive_mask, strength, content_w, content_h, world_to_view, view_to_clip }`, `DenoisedOpts.default()` | Options for the denoised scaler: history reset, sub-pixel jitter (pixels), motion scale (`0` = auto `-input_w/-input_h`), pre-exposure > 0, reversed-depth flag, reactive-mask enable flag, denoise strength in `[0, 1]` (validated only — no mask texture bound), input content rect, scaler matrices (identity defaults). |
| `denoised_opts_valid(opts) -> bool` | Pure validation; invalid opts fail `.BadInput` in `process_metalfx_temporal_denoised`. |
| `metalfx_denoised_supported(ctx) -> bool`, `metalfx_denoised_scale_range(ctx) -> (f32, f32)` | Device probe (`supportsDevice`; YES on this M4) and content-scale range (1.0 / 3.0). |
| `process_metalfx_temporal_denoised(ctx, color, depth, motion, gbuffer, spec_hit_distance, dst, opts) -> f64 fails { GpuError }` | Runs `MTLFXTemporalDenoisedScaler`: `color` 1× `Rgba16f`; `depth` readable-depth target (may be `color`); `motion` velocity target; `gbuffer` a `TargetOpts.gbuffer` target supplying diffuse/specular/normal/roughness (and ray aux); `spec_hit_distance` = `gbuffer` (uses `gb_ray`) or another `Rgba16f` target; `dst` a `metalfx_target` `Rgba16f`/`Srgba8` at 1.0–3.0× proportional scale. Returns GPU ms. `.BadInput` for size/format/scale/content/open-frame/opts errors; `.UnsupportedFormat` for missing G-buffer/depth/velocity/scale support; `.FrameState` for a missing input frame. |

FFI: `gpu3d_mfx_denoised_supported`, `gpu3d_mfx_denoised_scale_range`, `gpu3d_mfx_denoised_run` (`params` 42 floats: reset, jx, jy, motion_scale_x/y, pre_exposure, depth_reversed, reactive_mask, content_w, content_h, world_to_view[16], view_to_clip[16]).

### v0.25.0: G-buffer-lite MRT + depth-reprojected RT accumulation (`src/context.blood`, `src/rt_accum.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v25.blood`, `tests/wave25_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `TargetOpts.gbuffer: bool` (default `false`), `RenderTarget.gbuffer: bool` | Opt-in G-buffer-lite MRT: 5 `RGBA16F` attachments (`colorAttachments[1..5]`) written by lit mesh/instanced draws; requires `samples = 1`, incompatible with `depth_only`/`velocity` (`.BadInput`). Full-res only. |
| `RenderTarget.gb_bytes(rt) -> u64`, `RenderTarget.gb_info(rt) -> GbufferInfo` | `GbufferInfo { enabled, w, h, bytes }`; bytes = `w*h*8*5` when enabled, 0 otherwise. |
| `RenderTarget.readback_rgba16f(rt) -> Vec<f32>` | 4·w·h linear f32 RGBA readback of an `Rgba16f` colour target (blit + CPU half decode). `.UnsupportedFormat` for non-`Rgba16f`/depth-only. |
| `RenderTarget.readback_gb(rt, which) -> Vec<f32>`, `gb_normal`/`gb_rough`/`gb_diffuse`/`gb_specular`/`gb_ray` | Channel 0 normal (xyz, a=1), 1 roughness (r), 2 diffuse albedo (rgb), 3 specular albedo / F0 (rgb), 4 ray aux (r = specular hit distance, g = hit flag). `.UnsupportedFormat` when no G-buffer or `which > 4`. |
| `RtAccumOpts { blend_min, blend_max, clamp_gamma, reset, frame_index, vp_prev, inv_vp_cur, use_depth, use_velocity }`, `RtAccumOpts.default()` | Defaults 0.1/0.9, clamp 1.0, reset true, frame 0, identity matrices, depth on, velocity off. **v0.34.0:** `use_velocity = true` uses the velocity attachment when available (wins over `use_depth`; falls back to depth when absent); `false` never takes the velocity path; neither source → `.BadInput`. |
| `rt_accum_opts_valid(opts) -> bool`, `rt_accum_target_bytes(w, h) -> u64` | Pure validation and `w*h*8` ping-pong target size. |
| `process_rt_accumulate(history, current, depth_or_motion, out, opts) fails { GpuError }` | Depth-reprojected temporal accumulation into `out` (ping-pong caller-owned): `uv_prev` from depth world reconstruction (`inv_vp_cur` then `vp_prev`; sky = far plane) or velocity (`uv - vel`), 3×3 neighbourhood clamp `mean ± gamma·sigma` inside min/max, reset returns current. `.BadInput` for size mismatch / same targets / invalid opts / no depth-or-velocity source; `.UnsupportedFormat` for non-`Rgba16f`; `.FrameState` for open frame or missing current frame. |

FFI: `gpu3d_target_new` gains trailing `gbuffer`; `gpu3d_target_readback_f32`, `gpu3d_target_readback_gb`, `gpu3d_rt_accumulate` (`params` 40 floats: vp_prev[16], inv_vp_cur[16], blend_min, blend_max, clamp_gamma, reset, use_depth, use_velocity, frame_index, pad).

### v0.24.0: variable-rate rasterization wrapper (`src/vrs.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v24.blood`, `tests/wave24_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `GpuContext.rate_map_supported(layers) -> bool` | True when the device supports VRS maps with `layers` layers (`1`/`2` yes, `4` no on M4). |
| `GpuContext.rate_map(horizontal, vertical, layers, screen_w, screen_h) -> RateMap` | Builds an `MTLRasterizationRateMap` (`layers` 1/2; arrays hold layers concatenated of equal per-layer sample counts, values 0..=1, left→right / top→bottom). `.BadInput` bad args; `.UnsupportedFormat` device cannot build. |
| `RateMapInfo { physical_w, physical_h, screen_w, screen_h, layers, granularity_w, granularity_h, parameter_bytes }`, `RateMap.info(ctx, layer)` | Compiled map properties. |
| `RateMap.size(ctx, layer) -> (u64, u64)` | Layer physical size; attached targets must equal it. |
| `RateMap.map_screen_to_physical(ctx, layer, x, y) -> (f32, f32)` | Screen px → physical framebuffer position. |
| `RateMap.map_physical_to_screen(ctx, layer, x, y) -> (f32, f32)` | Physical px → screen px. |
| `RateMap.release(ctx)` | Frees the map and clears the attachment if attached. |
| `GpuContext.set_rate_map(map: Option<RateMap>)` | Attaches (`Some`, layer 0 used) or detaches (`None`, default) VRS for following target frames. Attached `begin_frame` requires target size == layer-0 physical size (`.BadInput`). |

FFI: `gpu3d_ctx_rate_map_supported(ctx, layers)`, `gpu3d_rate_map_new(ctx, screen_w, screen_h, layers, h[f32], v[f32])`, `gpu3d_rate_map_free`, `gpu3d_rate_map_info(ctx, id, layer, mut out[8])` (`[physical_w, physical_h, screen_w, screen_h, layer_count, gran_w, gran_h, param_bytes]`), `gpu3d_rate_map_screen_to_physical` / `gpu3d_rate_map_physical_to_screen` (`out[2]`), `gpu3d_ctx_set_rate_map(ctx, id, layer)`.

### v0.23.0: mesh/object shader pipeline + RT alpha-cutout intersection functions (`src/draw.blood`, `src/rt.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v23.blood`, `tests/wave23_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `MeshPipelineOpts { samples, format, payload_floats, object_fn, mesh_fn, fragment_fn }`, `MeshPipelineOpts.default()` | Mesh pipeline options (v0.23.0): `samples` 1/4 (4 only `Rgba16f`), `format` target colour format, `payload_floats` 1..=32 (built-in payload = 4 floats = `float4 cell`), and the object/mesh/fragment MSL function names in the separate mesh module (empty = built-in `g3d_mesh_obj` / `g3d_mesh_main` / `g3d_mesh_fs`). `default()` = 1× `Srgba8`, 4-float payload, built-ins. |
| `MeshPipeline` | Opaque cached pipeline handle (`@derive(Copy)`). Pass to `draw_mesh_threadgroups`. |
| `GpuContext.mesh_supported() -> bool` | True when the device supports mesh/object shader pipelines (macOS 13+ Apple family; true on this M4). |
| `GpuContext.mesh_pipeline(opts) -> MeshPipeline fails { GpuError }` | Builds/caches an `MTLMeshRenderPipelineDescriptor` pipeline (object + mesh + fragment). Mesh MSL module compiled lazily (separate library, base + object/mesh functions). When a binary archive is enabled the descriptor is added with `addMeshRenderPipelineFunctionsWithDescriptor:` (counted in `archive_entries`). `.BadInput` for bad samples/payload; `.UnsupportedFormat` for 4× on `Srgba8`; `.Pipeline` for an unknown function name or PSO failure. |
| `MeshletGrid { nx, ny, half_x, half_y, z }`, `MeshletGrid.new(nx, ny, half_x, half_y, z)` | Built-in meshlet generator: `nx × ny` flat +Z quads tiling `[-half_x, half_x] × [-half_y, half_y]` at `z` (4 verts / 2 CCW triangles each, normal `(0,0,1)`, UV 0..1 v-down, cell centres `((i+0.5)/nx*2-1)*half_x`, same for y). |
| `RenderTarget.draw_mesh_threadgroups(pipe, cam, opts, grid, groups_x, groups_y, groups_z) fails { GpuError }` | Dispatches `groups_x × groups_y × groups_z` mesh threadgroups with `pipe` and shades through `g3d_mesh_fs` with the full `MeshOpts` path (uniform/shadows/AO/env/cutout flags; no bindless, no vertex/index buffers, no instancing/wind). `grid` drives the built-in generator; `groups` must match `(grid.nx, grid.ny, 1)` for the full grid (out-of-range meshlets emit nothing). `.BadInput` for invalid cutoff/material fields, bindless, non-finite grid, zero/oversize groups, or a target format/sample mismatch; `.FrameState` without an open frame. |
| `RtMaterial.alpha_cut_per_mille: u32`, `RtMaterial.with_alpha_cut(m, per_mille) -> RtMaterial` | Per-part alpha-cutout threshold in per-mille (0 = off, 1..=1000; 500 = 0.5). Samples the material texture alpha at the hit UV through a triangle intersection function; below threshold the ray misses. Struct-literal consumers must add the field; `flat()`/`mesh_uv()`/`planar()` fill 0. `rt_material_valid` rejects > 1000. |
| `RtMaterialOpts.intersection_functions: bool` (default `false`) | Opts-in alpha-cutout intersection functions for `rt_scene_hits_opts` (requires ≥ 1 part with `alpha_cut_per_mille > 0` to take effect). Struct-literal consumers must add the field (`default()`/`hi_res()` fill false). |
| `rt_alpha_cut_passes(alpha_byte: u8, per_mille: u32) -> bool` | CPU mirror of the intersection-function rule (`alpha_byte/255*1000 >= per_mille`; 0 = pass). |
| `RtScene.intersection_functions: bool` | True when the scene will trace with the IF path (option on + at least one part has a cutout). Struct-literal consumers must add the field. |
| `rt_material_records` lane 10 | `alpha_cut_per_mille` (was 0). |

FFI: `gpu3d_ctx_mesh_supported`, `gpu3d_ctx_mesh_pipeline(ctx, fmt, samples, payload_floats, object_fn[u8], mesh_fn[u8], frag_fn[u8])`, `gpu3d_draw_mesh_threadgroups(ctx, target, pipe, gen[f32;8], groups[u64;3], uniforms, flags, alpha_cutoff, albedo, emissive, normal)`; `gpu3d_rt_scene_new_hits_opts` takes a 4th u64 (`intersection_functions`); `gpu3d_rt_info` fills `out[11]` = effective IF flag.

### v0.22.0: bindless table + MTLTextureViewPool + 512² RT slices (`src/bindless.blood`, `src/rt.blood`, `src/draw.blood`, `src/pack.blood`, `src/gpu3d_metal.m`, `tests/wave22_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `BINDLESS_MAX_TEXTURES: u64 = 64` | Maximum bindless table capacity. |
| `GpuContext.bindless_init(capacity) fails { GpuError }` | Creates the tier-2 argument-buffer table (textures + samplers, 1–64 slots, all white/clamp initially). `.BadInput` for 0 or >64; `.UnsupportedFormat` below argument-buffer tier 2. |
| `GpuContext.bindless_set_texture(slot, tex, sampler) fails { GpuError }` | Binds `tex` (sRGB or linear) and a `SamplerKind` (`Clamp`/`Repeat`/`Nearest`) at `slot`; the context retains the texture until replaced/cleared. `.BadInput` without an initialized table or slot ≥ capacity; `.BadHandle` for a stale texture. |
| `GpuContext.bindless_clear() fails { GpuError }` | Resets every slot to the 1×1 white texture + clamp sampler (capacity kept). |
| `GpuContext.bindless_capacity() -> u64` | Current table capacity (`0` = not initialized). |
| `MeshOpts.bindless_textures: bool`, `MeshOpts.bindless_slot: u64` | Opt-in bindless albedo draw (default `false` / `0`): samples `textures[slot]` + its sampler instead of texture(0); extra-flag bit 65536 (uniform lane 155), slot lane 184, draw flag 1024. `bindless_slot ≥ 64` fails `.BadInput` in Blood; FFI returns `.BadInput` for slot ≥ capacity or an uninitialized table. Works for `draw_mesh` and `draw_mesh_instanced`; not combined with the velocity MRT. |
| `RtMaterialOpts { slice_px, max_slices, max_bytes }`, `RtMaterialOpts.default()` (256/64/16 MiB), `RtMaterialOpts.hi_res()` (512/64/64 MiB) | RT material-slice options (v0.22.0). |
| `GpuContext.rt_scene_hits_opts(parts, opts) -> RtScene fails { GpuError }` | `rt_scene_hits` with options: `slice_px = 256` keeps the texture2d_array path; `slice_px = 512` builds one 512×512 RGBA8 sRGB texture per slice in a tier-2 argument buffer and traces with `g3d_rt_trace_fs_bl`. Budget: `textured × slice_px² × 4 ≤ max_bytes`, `textured ≤ max_slices`; `material_bytes` reports slice bytes. |
| `ViewPoolInfo { supported, capacity }`, `GpuContext.view_pool_init(capacity)`, `view_pool_set(index, tex) -> u64`, `view_pool_info()` | `MTLTextureViewPool` wrapper (macOS 26+, `MTLGPUFamilyMetal4`; `.UnsupportedFormat` otherwise). `view_pool_set` returns the opaque `MTLResourceID` for MTL4 argument tables (A8). |

FFI: `gpu3d_ctx_bindless_capacity/init/set/clear`, `gpu3d_ctx_view_pool_init/set/info`, `gpu3d_rt_scene_new_hits_opts(ctx, meshes, recs, texs, opts_u64[3])`.

### v0.21.0: MetalFX Spatial / Temporal wrappers (`src/metalfx.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `tests/wave21_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `MfxProcessing { Perceptual, Linear }`, `SpatialOpts { processing, content_w, content_h }`, `SpatialOpts.default()` | Spatial scaler options: colour processing space (default perceptual), input content rect (`0` = full input). |
| `TemporalOpts { reset, jitter_x, jitter_y, motion_scale_x, motion_scale_y, pre_exposure, depth_reversed, content_w, content_h }`, `TemporalOpts.default()` | Temporal scaler options: history reset, sub-pixel jitter passed to the scaler in input pixels (match the jitter used to render `color`), motion scale in px per motion unit (`0` = auto `-input_w/-input_h`), pre-exposure (`> 0`), reversed-depth flag, input content rect. |
| `metalfx_spatial_supported(ctx) -> bool`, `metalfx_temporal_supported(ctx) -> bool`, `metalfx_temporal_scale_range(ctx) -> (f32, f32)` | Device capability probes (`supportsDevice`; scale range 1.0/3.0 on this M4). |
| `GpuContext.metalfx_target(ctx, w, h, format) -> RenderTarget fails { GpuError }` | 1× single-sample private MetalFX **output** target (`Srgba8` or `Rgba16f`, usage `RenderTarget|ShaderRead|ShaderWrite`). Required as the `dst` of both scalers; readable (`readback_rgba8`, needs a completed scaler run) and drawable. |
| `process_metalfx_spatial(ctx, src, dst, opts) -> f64 fails { GpuError }` | Colour-only upscale of a 1× `Srgba8`/`Rgba16f` target into a same-format `metalfx_target`, 1.0–2.0× proportional. Returns GPU ms. `.BadInput` for format mismatch, non-fx dst, scale out of range, non-proportional output, content outside input, open frames; `.UnsupportedFormat` without a spatial scaler. |
| `process_metalfx_temporal(ctx, color, motion, dst, opts) -> f64 fails { GpuError }` | Temporal upscale of `color` (1× `Rgba16f`, `depth_readable = true`) using its depth texture and `motion`'s velocity texture (1× velocity target, same size as `color`; passing `color` itself works when it carries `TargetOpts.velocity`) into a `metalfx_target` (`Rgba16f`/`Srgba8`), 1.0–3.0× proportional. Returns GPU ms. `.BadInput`/`.UnsupportedFormat` for the cases listed in Limits. |

FFI: `gpu3d_target_new_fx`, `gpu3d_mfx_spatial_supported`, `gpu3d_mfx_temporal_supported`, `gpu3d_mfx_temporal_scale_range`, `gpu3d_mfx_spatial_run` (`params = [processing, content_w, content_h]`), `gpu3d_mfx_temporal_run` (`params = [reset, jitter_x, jitter_y, motion_scale_x, motion_scale_y, pre_exposure, depth_reversed, content_w, content_h]`); both run calls write GPU ms to `out[0]`.

### v0.20.0: binary pipeline archive + async RT prewarm (`src/cache.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `tests/wave20_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `ArchiveInfo { enabled: bool, entries: u64, bytes: u64 }` (`@derive(Copy)`) | Snapshot of the context's binary pipeline cache. `entries` counts successful `addRenderPipelineFunctionsWithDescriptor:` calls; `bytes` is the serialized file size after a load/save. |
| `GpuContext.archive_enable(ctx, path: str) fails { GpuError }` | Opt-in (off by default). Loads the archive file at `path` when it exists and is valid; a missing or corrupt file silently falls back to a fresh archive (compiles normally; `archive_save` writes a new file). Idempotent once enabled; empty path is `.BadInput`. |
| `GpuContext.archive_save(ctx) -> u64 fails { GpuError }` | Serializes the archive to its path, returns file size in bytes; `.BadInput` when no archive is enabled, `.GpuFailure` on a write failure. |
| `GpuContext.archive_info(ctx) -> ArchiveInfo` | `enabled` false with zero counts when never enabled. |
| `RtWarmState { Idle, Compiling, Building, Ready, Failed }` | Async RT prewarm state (`@derive(Copy, Eq, Show)`). |
| `GpuContext.rt_warm_begin(ctx) fails { GpuError }` | Starts compiling the separate RT MSL library and building the RT PSOs on Metal's background compiler queue; non-blocking, no-op when already compiling/building/ready; `.UnsupportedFormat` without ray tracing. |
| `GpuContext.rt_warm_poll(ctx) -> RtWarmState` | Polls the warm state (`Failed` on a compile/PSO failure). |
| `GpuContext.rt_warm_ms(ctx) -> f64` | Wall ms of the last completed warm (library compile + RT PSO builds). |

Env: `G3D_SHADER_CACHE_DIR` (unset by default) — when set, `GpuContext.new`
opens/creates `<dir>/gpu3d.archive` and auto-saves a dirty archive on drop.
Archive contents are per-device/per-OS; a stale entry is skipped by Metal and
recompiled (never a mismatch). FFI: `gpu3d_ctx_archive_enable`,
`gpu3d_ctx_archive_save`, `gpu3d_ctx_archive_info`, `gpu3d_rt_warm_begin`,
`gpu3d_rt_warm_poll`, `gpu3d_rt_warm_ms`.

### v0.19.0: MRT velocity + TAA v3 + planar hook (`src/context.blood`, `src/camera.blood`, `src/draw.blood`, `src/pack.blood`, `src/post.blood`, `src/gpu3d_metal.m`, `tests/wave14b_p2_tests.blood`)

Extra-flag bits (the `mat_params5.w` float-encoded mask, stamped by
`mesh_uniform_floats`): **32768** = `MeshOpts.planar_reflect` (all lower bits
unchanged: 1 ORM, 2 detail, 4 detail_world_uv, 8 aerial, 16 ao_sun, 32
detail_normal, 64 SSR, 128 leaf_transmission, 256 detail2, 512 SSR ReplaceEnv
at draw time, 1024 probes, 4096 alpha_from_orm, 8192 aerial sky, 16384 pane
sheen). The planar-strength value rides `probe_pad0.x` (uniform float 180),
stamped by the bridge from the context; the pure packer and the 192-float block
are unchanged.

Velocity uniform block (`VELOCITY_UNIFORM_FLOATS = 24`): `0..16` previous
un-jittered VP (column-major), `16` wind_prev, `17` wind_cur, `18` jx, `19` jy,
`20` 1/w, `21` 1/h, `22` reserved, `23` enabled. It is passed as one float array
(`set_velocity`) and bound at vertex `buffer(2)` (mesh/instanced) or
`buffer(3)` (points); velocity draws come from the separate base+velocity MSL
module (`g3d_vel_library`, compiled lazily on first use) so the shared module
and every default render stay byte-identical.

TAA packed params (`process_taa`, 64 floats): `0..16` vp_prev, `16..32`
inverse(vp_cur), `32` jx, `33` jy, `34` 1/w, `35` 1/h, `36` blend_min, `37`
blend_max, `38` clip_gamma, `39` lod_bias, `40` sharpen, `41` frame_index,
`42` reset, `43` taps (4 or 16), `44` history filter (0 nearest, 1 Catmull-Rom),
`45` enabled, `46` depth_available, `47` spare, `48..60` the normal post
settings (exposure, bloom strength/radius/threshold, bloom, halo, look_on,
contrast, saturation, split_tone, vignette, shoulder), `60..64` pad. History is
two `RGBA16F` textures owned by the post chain (17.19 MiB each at 1280×880),
ping-ponged per call; a size change (post-chain rebuild) resets it.

Velocity memory / cost (planned from 0AA2): velocity 4.30 MiB at 1280×880;
TAA history 2 × 17.19 MiB; the 0AA2 prototype measured +1.67 ms for the
16-tap resolve + chain at 1× (cost gate for enabling it as a default lives in
0AA3b, not here).

### v0.18.0: 1× depth-only target + `DepthFunc`, ray-hit material sampling + trace, deferred release, downsample (`src/context.blood`, `src/draw.blood`, `src/rt.blood`, `src/post.blood`, `src/probes.blood`, `src/readback.blood`, `src/gpu3d_metal.m`, `tests/wave14b_p1_tests.blood`)

| Signature | Meaning |
| --- | --- |
| `TargetOpts.depth_only: bool` (default `false`) | Depth-only target: single-sample `Depth32Float` (`ShaderRead`) and **no colour texture** (`colorAttachments[0].pixelFormat = Invalid`). `samples` must be `1`; `depth_readable` is forced on. 4.3 MiB at 1280×880. |
| `GpuContext.depth_target(ctx, w, h) -> RenderTarget` | Convenience for `TargetOpts { depth_only: true }`. Draw into it with `draw_mesh_depth`, read it with `readback_depth_f32`; `readback_rgba8`/`png`/presentation fail `.UnsupportedFormat`. |
| `RenderTarget.depth_only: bool` | True for a depth-only target (mirrors `TargetOpts.depth_only`). |
| `DepthFunc { LessEqualWrite, Always, EqualNoWrite }` (`@derive(Copy, Eq, Show)`) | Depth compare function: `LessEqualWrite` (default; `less_equal`, writes follow `depth_write`), `Always` (`always`, no write), `EqualNoWrite` (`equal`, no write — only fragments whose depth matches a pre-pass written by the same 1× raster). |
| `MeshOpts.depth_func: DepthFunc` | Per-draw depth function. Draw flags bit **256** = `EqualNoWrite`, bit **512** = `Always`; the pair is validated (`mat_params_valid`: `.Always`/`.EqualNoWrite` require `depth_write = false`, else `.BadInput`). The lit-mesh PSO now declares `depthAttachmentPixelFormat` (KI-72 / 0R2 finding 1). |
| `UvMap { Mesh, Planar { axis: u64, scale_m: f32, offset: [f32; 2] }, Flat }` | Ray-hit UV source: mesh vertex UVs interpolated at the barycentric coordinate, planar world projection (axis 0 → `(z, y)`, 1 → `(x, z)`, 2 → `(x, y)`; `u = proj/scale + offset`), or flat (tile centre texel). |
| `RtMaterial { texture: Option<Texture>, uv: UvMap, roughness: f32, emissive: f32, facade_grid: bool }` | Ray-hit material. `RtMaterial.flat()` (no texture, `Flat`, roughness 1), `RtMaterial.mesh_uv(tex, rough)`, `RtMaterial.planar(tex, axis, scale_m, offset, rough)`; `rt_material_valid(m)`. Textures must be uploaded `srgb = true` (the array is `RGBA8Unorm_sRGB`). |
| `RtPart.material: RtMaterial` | New field; `rt_part(mesh)` = flat material, `rt_part_material(mesh, mat)` = explicit. |
| `GpuContext.rt_scene_hits(ctx, parts) -> RtScene` | Identity BLAS + hit data: flat pos+normal+uv vertex copy (8 floats/vertex, base-indexed per part), flat index copy, 48 B per-geometry record (`vbase, ibase, flags, slice, (scale_m, off_u, off_v, roughness), (emissive, uv_scale_u, uv_scale_v, 0)`), one 256² RGBA8 sRGB material-array slice per textured part (≤ 64 slices = 16 MiB). Validates materials, identity models, ≤ 4096 parts, ≤ 64 textured parts. |
| `RtScene.material_bytes(s) -> u64`, `RtScene.hit_data_bytes(s) -> u64` | Bytes of the material array (0 when no part has a texture) and of the hit side buffers. Also carried in `RtScene.material_bytes`/`hit_bytes`. |
| `RtTraceMode { Shade, Reflect }`, `RtTraceOpts { mode, rig: MeshOpts, clear: [f32; 4], max_distance_m: f32, cone_rough_scale: f32, shadow: Option<ShadowMap>, hemi: Option<Hemi> }`, `RtTraceOpts.default()` | Trace pass options. `rig` fills the 192-float mesh uniform block (sun/ambient/emissive/env bands/shadow config); the probe tail is stamped from the context probe state. |
| `GpuContext.rt_trace(ctx, out, cam, scene, opts) -> RtTraceStats` | One fullscreen trace pass into `out` (`Srgba8` or `Rgba16f`, no open frame): `Shade` shades the primary hit (barycentric normal+UV, real texel lookup, 1-tap sun shadow, probe-atlas fill, emissive, optional facade grid); `Reflect` traces a roughness-coned reflection ray and shades that hit (env-gradient on a miss). Camera basis / `tan(fov/2)` / aspect (`out.w/out.h`) are computed on the CPU. Fails `.UnsupportedFormat` for a `rt_scene` (capability-only, no hit data) or a depth-only `out`. |
| `RtTraceStats { rays: u64, hits: u64, ms: f64 }` | Rays traced, rays that hit, pass wall ms. `RtStats.rays`/`hits` (`RtScene.stats`) report the same live counters. |
| `rt_planar_uv(m, p) -> (f32, f32)`, `rt_bary_uv(uv0, uv1, uv2, bx, by) -> (f32, f32)`, `rt_material_records(parts) -> Vec<f32>`, `RT_MATERIAL_FLOATS = 12`, `RT_FLAT_ALBEDO = 0.5`, `RT_MATERIAL_PX = 256`, `RT_MATERIAL_MAX_SLICES = 64` | Pure helpers: the CPU mirrors of the trace kernel's planar UV, barycentric UV and record packing (used by the tests and callers that mirror the shading). |
| `RetireKind { PointCloud, Mesh, Texture, Target }`, `ctx.retire_point_cloud/retire_mesh/retire_texture/retire_target(handle)`, `ctx.retire_pending() -> u64`, `ctx.retire_drain() -> u64` | Deferred release queue: inside a batch the handle is stamped with the batch index and freed by `batch_end`/`batch_abort`/`retire_drain`; outside a batch it frees immediately. |
| `Downsampler { Box2x2, Lanczos2 }`, `PostChain.process_downsample(chain, src, dst, d)`, `lanczos2_weight(t) -> f32` | Linear-HDR downsample (SSAA support): `src` `Rgba16f` (1× or 4× resolved), `dst` `Rgba16f` or `Srgba8`, `src = dst * (kx, ky)`, integer factors 1..=8. `Box2x2` = exact `kx×ky` mean; `Lanczos2` = scaled separable `sinc(t)·sinc(t/2)` kernel (half-width `2k` texels), weights via `lanczos2_weight`. |
| `ProbesInfo.texture_id: u64` | New field: the bound probe atlas' context-local texture id (0 unbound) — `rt_trace` binds the same atlas to the hit shade. |

### v0.16.0: FrameBatch + PassTimings, ProbeAtlas, Aerial.sky_sample, RtScene, alpha_from_orm (`src/batch.blood`, `src/probes.blood`, `src/rt.blood`, `src/draw.blood`, `src/pack.blood`, `src/buffers.blood`, `src/ui_bridge.blood`, `src/env_faces.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`, `src/bench_v16.blood`)

**v0.16.0 API**

| Signature | Meaning |
| --- | --- |
| `PassKind { Shadow, Prepass, Ao, Scene, Ssr, Post, Rt }`, `PassKind.tag(k) -> u64` | Pass tag (1..7; 0 untagged). Tagged at encoder boundaries via `FrameBatch.tag`; each tag owns one additive field of `PassTimings` (`Rt` reserved — no RT render pass in v0.16.0, always 0). |
| `GpuContext.batch_begin(ctx) -> FrameBatch fails { GpuError }`, `FrameBatch.begin(ctx)`, `GpuContext.batch_end(ctx)`, `GpuContext.batch_abort(ctx)`, `GpuContext.batch_open(ctx) -> bool` | Opens/closes/cancels a frame batch. `batch_begin` fails `.FrameState` when already open; `batch_end` fails `.FrameState` when none open and `.GpuFailure` if the batched command buffer fails; `batch_abort` is a no-op when closed. `batch_open` is true between begin and end/abort. |
| `FrameBatch.tag(b, kind: PassKind)`, `GpuContext.batch_tag(ctx, kind)` | Sets the tag for encoders opened from now on; fails `.FrameState` outside a batch. |
| `FrameBatch.end(b)`, `FrameBatch.abort(b)` | Closes (one `commit`, one `waitUntilCompleted`, resolves timestamps) or cancels without committing (ends any still-open target/shadow encoders and discards the command buffer). |
| `PassTimings { counters_ok, spans_ok, total_ms, shadow_ms, prepass_ms, ao_ms, scene_ms, ssr_ms, post_ms, rt_ms, unnamed_ms, spans, ns_per_unit, wait_ms }`, `PassTimings.none()`, `PassTimings.sum_gpu_ms(t)`, `PassTimings.bubble_ms(t)` | Additive per-pass GPU ms of the last closed batch; `sum_gpu_ms` sums the 7 pass fields + `unnamed_ms`; `bubble_ms = wait_ms - total_ms`; `counters_ok` = timestamp counter sample buffer created; `spans_ok` = samples resolved/scaled; `spans` = encoder spans recorded (≤ `G3D_MAX_SPANS` 64); `ns_per_unit` = calibrated ns/counter unit. `GpuContext.pass_timings(ctx)` reads it; `GpuContext.support_pass_timings(ctx) -> bool` probes stage-boundary counter sampling. |
| `GLOBAL G3D_MAX_SPANS = 64`, `G3D_MAX_PASS_TAGS = 8`, `G3D_TS_SAMPLES = 256` | C-side batch capacities (spans per frame; tag table; timestamp sample buffer). Spans past 64 are silently untimed. |
| `GpuContext.texture_f16(ctx, data: [u8], w: u64, h: u64) -> Texture fails { GpuError }` | Uploads `w*h*8` bytes of little-endian half floats as `RGBA16Float` (shared, linear clamp, 1 level). `.BadInput` on zero dims/wrong length, `.TooLarge { w, h }` past limits. |
| `Probes { texture: Texture, origin: [f32;3], cell: [f32;3], dims: [u32;3], intensity: f32 }`, `probes_new(texture, origin, cell, dims, intensity)`, `GpuContext.set_probes(ctx, Option<Probes>)`, `GpuContext.clear_probes(ctx)`, `GpuContext.probes_info(ctx) -> ProbesInfo { bound, intensity, origin, cell, dims }` | Context-wide 64×64 RGBA16F L1 SH probe atlas; layout: texel x = `band*16+ix` (0 = L00 c0, 1 = L1 y, 2 = L1 z, 3 = L1 x), texel y = `level*16+iz` (4 vertical levels); band-0 alpha = probe validity; hardware bilinear within a band (vertical level nearest). `set_probes` fails `.BadInput` for non-finite fields, `cell <= 0`, `dims < 1`; `.BadHandle` for stale context/texture. Shader: 4-tap `E(n) = c0*0.282095 + (c1*n.y + c2*n.z + c3*n.x)*0.325736`; ratio modulation `amb *= mix(1, clamp(E/max(amb,1e-4), 0.30, 1.70), w)`, `w = clamp(c0.a,0,1) * edge_fade(xz) * clamp(intensity,0,1)`; w = 0 is exactly identity. Constants `PROBE_ATLAS_W/H = 64`, `PROBE_ATLAS_BYTES = 32768`, `PROBE_GRID_NX/NY/NZ = 16/4/16`. |
| `Aerial.new_sky(colour, strength, density, height_scale, base_y, sun_hint) -> Aerial`, `Aerial.sky_sample: bool` | `sky_sample = true` (flag **8192**) samples in-scatter colour from the bound env face-set (roughness 1.0) or analytic `set_env` gradient along the view direction; with no env bound the in-scatter is black. `Aerial.new` sets `sky_sample = false` (exact v0.15 formula). Same validation as `Aerial.new`. |
| `RtPart { mesh: Mesh, model: Option<geom.Mat4> }`, `rt_part(mesh)`, `RtScene { tris, parts, bytes, build_ms }`, `RtScene.bytes(s)`, `GpuContext.rt_supports(ctx) -> bool`, `rt_render_supports(ctx) -> bool`, `rt_msl_available(ctx) -> bool`, `rt_msl_compile_ms(ctx) -> f64` | RT capability queries. `rt_scene(ctx, parts: [RtPart]) -> RtScene` builds one multi-geometry primitive BLAS over existing mesh vertex/index buffers (1 geometry per part, 32-byte vertex stride at offset 0, uint32 indices, `MTLAccelerationStructureUsageRefit`); parts 1..=4096, model `.None` or exactly identity else `.BadInput`, stale mesh `.BadHandle`, no device/RT MSL `.UnsupportedFormat`. Retains the meshes until release. |
| `RtScene.refit(s, ctx)`, `RtScene.stats(s, ctx) -> RtStats { bound, tris, parts, bytes, build_ms, refit_ms, refits, rays, hits }`, `RtScene.release(s, ctx)`, `GpuContext.set_rt_scene(ctx, Option<RtScene>)`, `GpuContext.rt_scene_info(ctx) -> RtSceneInfo { bound, tris, parts, bytes, build_ms, device_supports }` | Refit in place (same topology; commit+wait, records `refit_ms`/`refits`); stats snapshot (`rays`/`hits` are 0 placeholders — no RT render pass in v0.16.0); bind/clear the context scene for QA wiring; release clears the binding if bound. |

**FrameBatch contract (v0.16.0)**

- One `MTLCommandBuffer` per frame while a batch is open: `ShadowMap.begin/end`,
  `RenderTarget.begin_frame/end_frame`, `AoPass.compute`, `SsrPass.compute`,
  `PostChain.process/process_ssr` all encode into the same command buffer; no
  pass commits or waits. `FrameBatch.end` is the single `commit` +
  `waitUntilCompleted`.
- Boundary sampling: one pass descriptor gets one `endOfFragment` timestamp
  sample; the previous pass's end sample index is reused as the next pass's
  start (no start-of-vertex sample after the first), so per-pass deltas are
  additive by construction: `sum_gpu_ms == total_ms` up to measurement noise
  and untimed gaps. The first span reserves two samples (start/end).
  Timestamps are scaled by the batch's own `GPUStartTime..GPUEndTime` span so
  they are milliseconds on any driver (`ns_per_unit = scale`).
- `RenderTarget.gpu_ms_last()` and `ctx.gpu_ms_last()` stay 0.0 / the previous
  value for frames ended inside a batch; `batch_end` publishes the batch total
  on `ctx.gpu_ms_last()`. `PassTimings.wait_ms` is CPU wall ms inside
  `batch_end`'s commit+wait; **bubble = `wait_ms - total_ms`**
  (`PassTimings.bubble_ms`) — CPU wait overhead not covered by counted GPU
  work.
- While a batch is open, `readback_rgba8`, `readback_depth_f32`,
  `readback_png`, `EnvCapture.step` (renders + reads back) and
  `present_to_window` fail `.FrameState` (typed; the context-level guard runs
  before target-state checks). Close (`end`) or cancel (`abort`) first.
- Unbatched path is untouched: every pass still creates its own command
  buffer, commits and waits (byte-identical v0.15.0 timing/pixels).
- Fallback: on a device without stage-boundary counter sampling
  `support_pass_timings()` is false, `batch_begin/end` still works and fills
  only `total_ms`/`wait_ms`; per-pass fields stay 0 and `spans_ok = false`.
  `G3D_MAX_SPANS = 64` spans per frame (AO 3 + SSR 2 + post up to 11 + shadow
  + prepass + scene = 19 encoders typical; spans beyond 64 are untimed).

**Lit-mesh slot / sampler map (v0.16.0)**

| Resource | Slot | Notes |
| --- | --- | --- |
| Texture 0..9 | albedo, emissive, shadow, AO, normal, ORM, env sharp, env rough, detail2, detail | Unchanged from v0.15.0 |
| **Texture 10** | **probe atlas** (RGBA16F, 64×64) | Bound when `ctx.set_probes` bound one; 1×1 white otherwise (unused unless flag 1024 + bound) |
| Texture 11 | reserved | Not bound/read in v0.16.0 |
| **Sampler 8** | probe sampler | Linear clamp (`g3d_sampler`) |

**Lit-mesh uniform layout (v0.16.0, 192 floats / 768 B)**

Lanes 0..168 are the v0.15.0 layout unchanged (see the v0.13/v0.14 tables
above). New tail (zero unless a probe atlas is bound; stamping happens in
`g3d_draw_mesh_common` from context state, not by `mesh_uniform_floats`):

| Lanes | MSL field | Contents |
| --- | --- | --- |
| 168..172 | `float4 probe_origin` | `xyz` = probe grid origin (world), `w` = intensity `0..1` (0 when unbound) |
| 172..176 | `float4 probe_cell` | `xyz` = probe spacing (m), `w` = 1.0 when an atlas is bound else 0 |
| 176..180 | `float4 probe_dims` | `x/y/z` = probe counts (16/4/16), `w` = 0 |
| 180..192 | `float4 probe_pad0..2` | zero (reclaimed headroom for later waves) |

`MESH_UNIFORM_FLOATS = 192`; `mesh_uniform_floats` appends 24 zeros so pure
callers see the full block. `extra_flags` (lane 155) new bits: **1024** probes,
**4096** `alpha_from_orm`, **8192** `Aerial.sky_sample` (512 SSR ReplaceEnv
unchanged).

**RtScene notes (v0.16.0)**

- Ray tracing MSL is a separate library: base `kG3DMslSource` + 
  `<metal_raytracing>` + a compile-only probe kernel, built lazily by
  `g3d_rt_library` only when `rt_msl_available` / `rt_scene` is called. Never
  in the shared module (0R measured 1–4 DN off-path drift when RT was added to
  the shared module); tests hash the frame before/after RT build to prove it.
- No rendering effect in v0.16.0: no `rt_reflect`, no `RtPass` AO/GI, no ray
  traced in any pass; `RtStats.rays/hits` stay 0. Deferred to Wave 14.
- Static topology only: `RtScene.refit` updates vertex positions in place for
  unchanged index/triangle counts; rebuild via `rt_scene` for topology edits.
- Bytes ≈ 93.7 B/tri measured (`v16_rt`, 51,202 tris = 4,798,976 B; 0R:
  95.2 B/tri, 12–15.5 MiB at 134–174k tris). Keep parts ≤ ~200k tris
  (0R budget/memory); a TLAS/instanced scene is not built in v0.16.0.
- Device without `supportsRaytracing` (or macOS < 13): `rt_supports()` false,
  `rt_scene` fails `.UnsupportedFormat`; the rest of gpu3d is unaffected.

**Tests / bench v0.16.0**

- `tests/wave13_tests.blood` (8 tests, 140 total): pure 192/flag layout +
  `Aerial.new_sky`; batch byte-identical pixels + timings + readback/end/tag
  `.FrameState` + abort; all-tag fold (shadow/prepass/ao/scene/ssr/post);
  probe atlas upload/modulation/default identity/validation; sky-sample
  analytic + env-face + no-env black; alpha_from_orm channel swap; RtScene
  BLAS/refit/stats/bound/validation/byte-neutral render; present + env step
  refused inside a batch.
- `src/bench_v16.blood` (`v16_batch`, `v16_probe`, `v16_aerial`,
  `v16_alpha_orm`, `v16_rt`) — loaded host numbers in [BENCH.md](BENCH.md).

### v0.15.0: env face-set 256² + capture state + O(1) blur, SSR bilateral upsample + ReplaceEnv, ShadowConfig.softness, PostSettings.look, CustomShader textures (`src/env_faces.blood`, `src/ssr.blood`, `src/post.blood`, `src/shadow.blood`, `src/custom_shader.blood`, `src/draw.blood`, `src/pack.blood`, `src/gpu3d_metal.m`, `src/metal_ffi.blood`)

**Env face-set defaults and helpers (`src/env_faces.blood`)**

| Item | Contract |
|---|---|
| `ENV_FACE_PX_DEFAULT = 256`, `ENV_FACE_PX_FALLBACK = 128` | New captures default to 256² faces: two `768×512` atlases (sharp + rough) = **3,145,728 B (3.0 MiB)** pair (`env_faces_pair_bytes(px) = 48·px²`). 128² = 786,432 B (0.75 MiB) and is the fallback / v0.14-compatible override. |
| `env_atlas_blur_face(a: EnvAtlas, face: u64)` | Blurs ONE face cell radius `a.blur` from `sharp` into `rough` (copies sharp→rough first; radius 0 = copy only). Sliding-window separable box blur, **two iterations** — O(1) per pixel in the radius and byte-identical to the v0.14 O(r) blur. Call right after `env_atlas_add` per face to spread the CPU cost across frames (measured 256²: ≈ 4.2 ms/face render+readback+blur in the headless test; 128² 6-face sync capture ≈ 8.2 ms). |
| `env_atlas_blur(a: EnvAtlas)` | Calls `env_atlas_blur_face` for faces 0..6 (same bytes as v0.14). |
| `EnvFacesInfo { bound, face_px, sharp_id, rough_id, capture_active, capture_done, capture_complete }`, `GpuContext.env_faces_info(ctx)` | Context face-set + deferred capture state. `env_faces_enabled(ctx)` = `info.bound` (unchanged semantics). `env_capture_active(ctx)` = `info.capture_active` (capture pending — keep pumping frames); `env_captured(ctx)` = `capture_complete \|\| bound`. The FFI `gpu3d_ctx_env_faces_info` returns 7 floats (4 old + active, done, complete); `gpu3d_ctx_env_capture_state(ch, active, faces_done, complete)` publishes state. |
| `EnvCapture` (`env_capture_begin(ctx, face_px) -> EnvCapture`, `EnvCapture.step(mut cap, ctx, zenith, horizon, ground, sun_dir) -> EnvCaptureStatus`, `EnvCapture.upload(mut cap, ctx) -> EnvFaceSet`, `EnvCapture.cancel(mut cap, ctx)`, `remaining`, fields `face_px/blur/faces_done/status/atlas`) | Deferred 6-face analytic-dome capture: `begin` allocates the atlas, internal `CustomShader` + `Rgba8` target and marks the context capture active (done 0); each `step` renders ONE face, reads it back, adds + blurs it (O(1) per face), advances `faces_done` and publishes `(active, done, complete)`; the 6th step returns `.Complete` and sets `capture_complete`. `upload` (requires `.Complete`, else `.BadInput`) frees the internal resources and uploads the atlas pair (does NOT bind: call `set_env_faces`). `cancel` frees resources, clears active, no complete flag. Callers driving a frame loop must keep rendering while `capture_active` (a `key_same` skip that needs `capture_done == 6` first never starts — Wave 12 spike 0G bug). |

**SSR v0.15 (`src/ssr.blood`, `src/gpu3d_metal.m`)**

| Item | Contract |
|---|---|
| `Ssr { steps, max_distance_m, thickness_m, strength, full_res_upsample: bool, mode: SsrMode }` | `Ssr.new(...)` sets `full_res_upsample = true`, `mode = .Add`; `Ssr.new_mode(..., mode)`; `Ssr.default()` = **12 steps / 30 m / 0.8 m / strength 0.5**, full-res upsample, `.Add` (`SSR_DEFAULT_*`). Recommended app scene-post settings: 30 m, strength 0.5, thickness 0.8, 12 steps. |
| `SsrMode { Add, ReplaceEnv }` | `.Add` (default): v0.14 delta `(scene_hit - env_miss) * weight * strength` added to the mesh's env reflection; mesh packs the **normalised** Fresnel weight `clamp(max(Fenv), 0, 1)` (no `env_reflect` boost) and the SSR pass applies the weight once (raw carries it; the blur no longer re-multiplies it). `.ReplaceEnv`: call `GpuContext.set_ssr_mode(.ReplaceEnv)` before scene draws — SSR-flagged meshes get extra-flag bit **512** (lane 155 + 512), omit their env term and pack `clamp(max(Fenv)*env_reflect, 0, 1)`; the SSR raw pass emits the whole reflection (`scene_hit` on a hit, env face colour on a miss) so the composite's `col += ssr` is an env replacement. Reset with `.Add`. |
| `full_res_upsample = true` (default) | Depth-aware **bilateral full-res upsample**: raw stays `ceil(w/2)×ceil(h/2)` RGBA16F; blur target is full-res (`w×h` RGBA16F, +3.4 MiB at 1280×880 vs half) and the composite is 1:1. 3×3 half-res gather: spatial weights (1 / 0.6 / 0.35) × depth weight `exp(-|Δz| / max(thickness_m, 0.05))` using full-res depth (`inv_proj` + thickness in a 24-float `G3DSsrBlurU`); rejects non-hit taps (raw alpha 0) and sky depth. `false` keeps the v0.14 half-res 8-tap blur (`g3d_ssr_blur_v14_fs`, half-res blur target). |
| FFI | `gpu3d_ssr_compute(..., strength, full_res: u64, replace_env: u64)`. Mesh shader: `ssr_w` normalised in Add mode, boosted in ReplaceEnv; bit 512 skips env in output. |

**Post-ACES grade (`src/post.blood`, `gpu3d_metal.m`)** — `Look { contrast,
saturation, split_tone, vignette, shoulder }`; `Look.identity()`,
`Look.wave12()`; `PostSettings.look: Option<Look>`; composite uniform grows
8 → 16 floats (`cu[8] = look_on, cu[9..14] = contrast, saturation,
split_tone, vignette, shoulder`). With `.None` the block is skipped
(byte-identical v0.14, pinned hash `191192862188001080` in wave12 tests).
`Look.wave12` caps display at shoulder 0.96 = 245 DN (measured max 245 vs 252
look-off on the test gradient). FFI `gpu3d_post_process` / `_ssr` gain
`look_on, contrast, saturation, split_tone, vignette, shoulder` before `ssr`.

**Shadow softness** — `ShadowConfig.softness: f32` (default 1.0, valid
`0.25..=4.0`, `.BadInput` outside/NaN); `pack.blood` writes it into the
`params.w` lane (Pcf.Wide only; 0 = Normal/off), shader multiplies Pcf.Wide
tap offsets by `u.params.w` (×1.0 exact → v0.14 hash `6017973870074192951`
unchanged); `gpu3d_shadow_new` gains final `softness`; shadow info 22 floats.
Measured on the 128² PCF ground test: softness 2.0 vs 1.0 max diff 64 DN,
107 px changed (95 > 8 DN).

**CustomShader texture bindings + appended uniforms** — see the
`### Custom fullscreen shaders` section; FFI `gpu3d_custom_set_texture(ctx,
shader, slot, tex_id, sampler_kind)`; textures bound per shader object at
`texture(0..1)` / `sampler(0..1)` on every custom draw; pipeline cache
unchanged (no texture dependence). Appended block: `uniform_floats` up to
128 floats (`U[0..32]`); a 56-float dome+cloud block keeps the existing
32-float `U[0..8]` prefix stable and appends `U[8..14]` (24 floats) for
`u_cloud_*`. Header changes: none required for `GPU3D_METAL_HEADER` unless a
consumer wraps the bridge (the `gpu3d_*` C signatures added are in the FFI
table above).

**Uniform / sampler tables (v0.15.0):** lit-mesh uniform stays **168 floats**
(no new lanes; bit 512 lives in `extra_flags` lane 155; softness in lane 83);
lit-mesh textures 0..9 / samplers 0..7 unchanged; custom fullscreen shader
pipeline has its own texture(0..1) / sampler(0..1) slots (independent table);
composite uniform 16 floats. Defaults byte-identical to v0.14.0 (SSR off,
look `.None`, softness 1.0, non-SSR meshes).

### v0.14.0: SSR scene-post pass, detail layer B + parallax, foliage transmission + flutter, cutout LOD clamp (`src/ssr.blood`, `src/post.blood`, `src/draw.blood`, `src/pack.blood`, `src/shadow.blood`, `src/gpu3d_metal.m`)

**SSR flow** (requires an `Rgba16f` target with `depth_readable = true`, e.g.
`TargetOpts { w: 1280, h: 880, format: .Rgba16f, samples: 4, depth_readable: true }`):

```blood
let sp = ctx.ssr_pass()?;                       // once per context (lazily sized per target)
// scene frame: mark reflection receivers with MeshOpts.ssr = true and tune
// env_reflect (~6–8 for glass towers; env face-set is the miss colour)
let glass = MeshOpts.default(); glass.ssr = true; glass.env_reflect = 8.0; /* orm/roughness/specular... */
hdr.begin_frame(clear, 1.0)?; hdr.draw_mesh(tower, cam, glass)?; hdr.end_frame()?;
sp.compute(hdr, cam, Ssr.new(12, 30.0, 0.5, 1.0))?;   // 12-step default (gate ≤ +0.7 ms)
chain.process_ssr(hdr, out, settings, sp)?;      // composite adds the blurred delta pre-exposure/ACES
// sp.gpu_ms_last(ctx) -> ms; sp.release(ctx)? at teardown
```

| Signature | Meaning |
| --- | --- |
| `Ssr { steps: u64, max_distance_m: f32, thickness_m: f32, strength: f32, full_res_upsample: bool, mode: SsrMode }` (`@derive(Copy)`), `Ssr.new(steps, max_distance_m, thickness_m, strength)`, `Ssr.new_mode(..., mode)`, `Ssr.default()`, `SsrMode { Add, ReplaceEnv }` | Settings for `SsrPass.compute`. Range: `steps` `1..=64` (`SSR_STEPS_MIN`/`SSR_STEPS_MAX`; 12/24/48 measured), `max_distance_m > 0`, `thickness_m > 0`, `strength` in `[0,1]`, all finite (`SSR_DEFAULT_STEPS = 12`, `SSR_DEFAULT_MAX_DISTANCE_M = 30.0`, `SSR_DEFAULT_THICKNESS_M = 0.8`, `SSR_DEFAULT_STRENGTH = 0.5`; v0.15.0). `Ssr.new` sets `full_res_upsample = true`, `mode = .Add`; `mode = .ReplaceEnv` needs `GpuContext.set_ssr_mode(.ReplaceEnv)` before the scene draws (extra-flag bit 512 on SSR-flagged meshes, env omitted + boosted weight, SSR pass emits the whole reflection). Invalid settings fail `.BadInput`. |
| `SsrPass` (`@derive(Copy, Eq, Show)`, `priv id`), `GpuContext.ssr_pass(ctx) -> SsrPass fails { GpuError }` | Context-owned pass: half-res raw + blur `RGBA16Float` textures (`ceil(w/2) × ceil(h/2)`; 640×440 × 8 B × 2 = 4,505,600 B = **4.30 MiB** at 1280×880; v0.15.0 default `full_res_upsample = true` makes the blur target full-res `w×h` RGBA16F → +3.4 MiB; lazily (re)allocated when the target size or `full_res_upsample` changes). `.BadHandle` on a stale context. |
| `SsrPass.compute(pass, rt: RenderTarget, cam: Camera, ssr: Ssr) fails { GpuError }` | One command buffer (raw pass + upsample/blur pass, commit + wait; updates `pass.gpu_ms_last()`). Raw pass reconstructs view-space position from the resolved depth (`Depth32Float`, 4× MSAA uses `depth_res`), derives normals from depth derivatives (neighbour view z clamped to ±`max(0.10, 0.02·|z|)`), decodes the 5+5-bit Fresnel weight / roughness packed in scene alpha (`1 + (qw·32 + qr)/1024`), ray-marches `steps` in view space (`t` 0.05 → `max_distance_m`, 6 binary-refine iterations, hit thickness check), samples scene colour at the hit and subtracts the env face-set (or analytic gradient) colour along the same world reflection vector, multiplies by the packed weight once; blur pass is the v0.15 **depth-aware bilateral full-res upsample** (3×3 half-res gather, spatial × `exp(-|Δz|/thickness)` depth weights, rejects non-hit/sky taps, full-res target, applies `ssr.strength`) or the v0.14 half-res 8-tap blur when `full_res_upsample = false`. Fails `.BadInput` (settings), `.UnsupportedFormat` (`Srgba8` target or `depth_readable = false`), `.FrameState` (open/no completed frame), `.BadHandle` (stale pass/target, double release), `.Pipeline`/`.OutOfMemory`/`.GpuFailure`. |
| `SsrPass.gpu_ms_last(pass, ctx) -> f64`, `SsrPass.release(pass, ctx) fails { GpuError }` | GPU ms of the last SSR compute (raw + blur command buffer); release (`.BadHandle` on double release). |
| `PostChain.process_ssr(chain, hdr, out, settings, ssr)` | See the HDR post table: adds the SSR delta inside the composite (`texture(6)`, `u[6]`), alpha clamped to 1, bloom/exposure/ACES unchanged. |
| `MeshOpts.ssr: bool` (default `false`) | Flags the mesh as an SSR receiver: `g3d_mesh_fs` packs `ssr_w = clamp(max(Fenv) * env_reflect, 0, 1)` and `roughness` into the scene alpha as `1 + (qw·32 + qr)/1024` (5+5 bits, half-exact; scene alpha ≥ 1 for flagged pixels) and sets extra flag bit **64**. Needs `env_reflect > 0` and `env_on` to compute a non-zero weight — the Fresnel weight is dielectric Fresnel × `env_reflect`, so at `env_reflect 2.4` the delta is subtle (~5 DN); tune ~6–8 or metallic F0 for glass towers. |
| `Ssr` quality probes (test `wave11 SSR scene-post…`, 1280×880) | Tower pane luma variance env-only **0.457** → SSR **23.25** (**50.9×**), mean 150.56 → 148.10, max diff 24 DN, 28,647 px > 8 DN; off path (`MeshOpts.ssr = false` + `process` vs `process_ssr`) **max diff 0**. GPU delta median (bench `v14_ssr`, 3×20-frame interleaved blocks): +0.13–0.16 ms (12 steps), +0.15–0.17 ms (24), +0.23–0.32 ms (48) vs base scene+post at load 2.9–3.1; SSR pass alone ~0.09–0.29 ms GPU. Gate ≤ +0.7 ms PASS. |

**Detail layer B + parallax** (`g3d_mesh_fs`, detail-normal mode only):

| Signature | Meaning |
| --- | --- |
| `MeshOpts.detail2_texture: Option<Texture>` (slot 8 / sampler 6), `detail2_scale: f32` (default 1.0), `detail2_strength: f32` (default 0.0) | Layer B tangent-space normal tile (linear, mip/aniso capable via its own sampler). Active when `detail_texture` is `.Some`, `detail_normal = true`, `detail2_texture` is `.Some` and `detail2_strength > 0` (extra flag bit **256**); sampled at `in.uv * detail2_scale`, decoded `d2 = rgb*2 - 1`, added as `detail_dn.xy += detail2_strength * d2.xy * dm` where `dm = clamp(orm.a,0,1)` when an ORM map is bound else `1.0`. Validation: `detail2_scale` finite `> 0`, `detail2_strength` finite in `[0,1]` (`.BadInput` in `mat_params_valid` on main/instanced draws). |
| `MeshOpts.detail_parallax: f32` (default 0.0), `detail_parallax_steps: u64` (default 8) | Steep-parallax UV offset in UV units (`[0, 0.5]`, finite; steps `1..=32`). Active only when detail-normal mode is on, `detail_parallax > 0`, and `detail_world_uv` is false (mesh-UV facade walls). Height comes from the slot-9 detail tile's **alpha** channel (1 = top; depth map = `1 - a`; alpha 1.0 / opaque means flat). Tangent frame from `dfdx/dfdy(wpos/uv)` + face-flipped normal; `P = (Vt.xy / max(Vt.z, 0.2)) * detail_parallax`; a `steps`-iteration layer march moves the layer-A UV by `-P/steps` while `curLayer < depthMap` (max loop bound 32). Layer-A RGB still samples the shifted UV as its normal. 8 taps recommended (16 differs by up to 90 DN and costs ~2× taps; cap `detail_parallax ≈ 0.06` on facades). |
| `mesh_uniform_floats` v0.14 tail | 160..164 `mat_params7 = (detail2_scale, detail2_strength, parallax_scale, parallax_steps)`; 164..168 `mat_params8 = (flutter_amp, flutter_freq, 0, 0)` — all zero when inactive. |

**Foliage transmission + wind flutter** (`g3d_mesh_fs`, all six VS):

| Signature | Meaning |
| --- | --- |
| `MeshOpts.leaf_transmission: bool` (default `false`) | Extra flag bit **128**. When set and `translucency > 0`: `tm = orm.a` (1 when no ORM), `vterm = pow(max(dot(-V, L), 0), 4)`, `trans_c = albedo * trans_sun * ((back + 0.5*vterm) * translucency * tm)`; otherwise the exact v0.13 formula (`albedo * trans_sun * back * translucency`). `backlight_floor` unchanged. Probe: backlit leaf luma ratio ON/OFF **1.132** (mask 200/255, 149,865 px), ORM A = 0 → **0.025**, sun in front → **1.000**. |
| `Wind { amp, freq, height, dir, flutter_amp: f32, flutter_freq: f32 }`, `Wind.new_flutter(amp, freq, height, dir, flutter_amp, flutter_freq)`, `wind_valid(w)` | `flutter_amp >= 0` metres, `flutter_freq` rad/s (finite; both 0 = v0.13 sway only). Displacement adds `ŵ * flutter_amp * bend * sin(t*flutter_freq + ph*2.3 + dot(local_p, (1.7, 3.1, 2.3)))` under the same `bend = h²`; the y-derivative `fprime = (amp*gust + flutter_amp*fl)*dbend` (`dbend = 2h/height` for `0 < h < 1`, 0 outside) shears the vertex normal `n' = n - ŷ (n·ŵ) fprime` in both forward mesh VS (main + instanced). All six VS (main, instanced, shadow, instanced shadow, AO depth, instanced AO depth) take the wind branch when `amp != 0 || flutter_amp != 0`; depth passes read `mat_params8.xy` as `wind_extra.zw` (the 160-byte `G3DDepthU` is unchanged). Deterministic at fixed `set_time(t)` (same-t FNV identical; t 1.25 vs 1.9 max diff 127 DN; flutter vs sway 127 DN; shadow pass attach/detach 103 DN; AO depth 64×64 487 px move). |
| Wind change note (KI-60) | Wind-on pixels differ from v0.13.1 because normals are now sheared by the sway derivative as well (KI-48 fix). Wind-off / default paths are byte-identical (all pinned hashes unchanged). Flutter is part of the same shear term; `flutter_amp = 0` keeps `fprime` from sway only. |

**Shadow cutout LOD clamp** (`ShadowConfig.cutout_lod_max`, default `-1.0`):

| Observation (512² map, 90-card crown, 256² cutout ~56 % coverage, ground-only 761,887 neutral px) | clamp −1 | clamp 0 | clamp 1 | clamp 2 |
| --- | --- | --- | --- | --- |
| shadow footprint mean luma (DN) | 140.39 | **153.86** | 153.89 | 148.53 |
| footprint variance | 373.0 | 393.5 | 384.6 | 392.1 |
| footprint px | 27,647 | 25,971 | 26,191 | 26,684 |
| `Ao.full_res` contact delta on footprint | — | +0.20 var / +2 px | +0.18 var / +1 px | +0.05 var / 0 px |

Only the shadow-pass alpha-cutout sampler is clamped
(`g3d_sampler_mip_lodmax`, cached per `mip:wrap:lod`; AO depth pre-pass and the
main pass keep their samplers). Clamp 0 is crispest (coarser grain at 512²),
clamp 1 is nearly identical with less aliasing — **recommended 1.0** when
enabled; default `-1.0` is the shipped sampler (byte-identical to v0.13.1).

**Final mesh slot / sampler table (v0.14.0):**

| Slot | Texture | Sampler | Notes |
| --- | --- | --- | --- |
| 0 | albedo (sRGB/RGBA) | 0 | cutout alpha |
| 1 | emissive | 1 | |
| 2 | shadow map | 1 | depth compare sampler mode |
| 3 | AO (full/half-res) | 2 | |
| 4 | normal map | 3 | |
| 5 | ORM (R=AO, G=roughness, B=metallic, **A=detail-B mask + leaf transmission mask**) | 4 | A doubles as the layer-B mask and ORM-alpha transmission mask |
| 6 | env face sharp | 5 | |
| 7 | env face rough | 5 | |
| **8** | **detail layer B normal** (RGB tangent normal; v0.14.0) | **6** | re-assigned from the reserved interior slot (KI-46 NO-GO) |
| 9 | detail layer A: RGB modulation (default) or tangent normal (bit 32); **A = parallax height** (normal mode) | 7 | alpha ignored unless `detail_parallax > 0` |

10 textures / 8 samplers (slots 0–7 of Metal's 16), all bound per draw with
white 1×1 stand-ins for unset textures. Post-chain local bindings (separate
pass): composite samples scene `texture(0)`, bloom mips `1–5`, **SSR blurred
delta `texture(6)`** with `u[6]` enable; SSR raw binds depth `0` (Depth32Float
resolved), scene `1` (RGBA16F resolved), env sharp `2`, env rough `3` with
samplers near-depth `0`, linear `1`, env `2`; SSR blur binds raw `0`, scene
`1`, sampler linear `0`. No sampler conflicts with the mesh table.

**Uniform block 160 → 168 floats (640 → 672 B):**

| Lanes | Field | v0.14.0 content |
| --- | --- | --- |
| 0–147 | (unchanged) | model/view/view_proj/normal_mat, sun, ambient, …, mat_params3, mat_params4/5/6 |
| 148–151 | `mat_params4` | wind amp, freq, height, time_s (unchanged) |
| 152–155 | `mat_params5` | wind_dir.xy, backlight_floor, **extra_flags** (+64 SSR, +128 leaf_transmission, +256 detail2) |
| 156–159 | `mat_params6` | aerial rgb + density (unchanged) |
| **160–163** | **`mat_params7`** | detail2_scale, detail2_strength, parallax_scale, parallax_steps (all 0 when inactive) |
| **164–167** | **`mat_params8`** | wind flutter_amp, flutter_freq, 0, 0 (both 0 when inactive) |

`MESH_UNIFORM_FLOATS = 168`; budget target ≤ 176 → 8 floats headroom (spares
`mat_params8.zw`). ObjC copies `uu[168]`, uploads 672 bytes, and mesh/shadow
paths reject `u_n < 168` (`G3D_E_INPUT`). `G3DDepthU` stays 160 bytes (wind
8 floats: amp, freq, height, time, dir.x, dir.y, flutter_amp, flutter_freq).

**FFI signature changes (v0.14.0, `src/metal_ffi.blood` / `src/gpu3d_metal.m`):**

| Function | Change |
| --- | --- |
| `gpu3d_draw_mesh(ctx, target, mesh, albedo, emissive, normal, orm, detail, detail2, uniforms, flags, alpha_cutoff)` | **new `detail2` arg after `detail`** (0 = white 1×1) |
| `gpu3d_draw_mesh_inst(ctx, target, mesh, inst, albedo, emissive, normal, orm, detail, detail2, uniforms, flags, alpha_cutoff)` | same insertion |
| `gpu3d_shadow_new(ctx, lvp, size, bias, normal_bias, slope_bias, pcf_wide, cutout_lod_max: f32)` | **new final arg** (`< 0` = off) |
| `gpu3d_post_process(...)` | unchanged (calls the shared impl with `ssr_id = 0`) |
| `gpu3d_post_process_ssr(ctx, id, hdr, out, exposure, strength, radius, threshold, bloom, halo, ssr)` | **new**; requires matching target size and a computed pass (`G3D_E_HANDLE`/`G3D_E_INPUT`/`G3D_E_FORMAT`) |
| `gpu3d_ssr_new(ctx) -> i64`, `gpu3d_ssr_free(ctx, id)`, `gpu3d_ssr_ms(ctx, id) -> f64`, `gpu3d_ssr_compute(ctx, id, target, proj[16], inv_proj[16], view[16], steps, max_dist, thickness, strength) -> i64` | **new** SSR pass entry points (`G3D_E_INPUT/FRAME/FORMAT/HANDLE/PIPELINE/ALLOC/GPU`) |
| `gpu3d_draw_mesh_depth` / `_inst`, `gpu3d_ao_compute`, `gpu3d_draw_quad*`, `gpu3d_draw_points` | unchanged |

**Consumer-visible (KI-59):** `MeshOpts` +7 fields, `Wind` +2 fields,
`ShadowConfig` +1 field (`cutout_lod_max` required in every struct literal),
`MESH_UNIFORM_FLOATS` 160 → 168, `mesh_uniform_floats` result length 168 (same
signature), `gpu3d_draw_mesh`/`_inst` +1 arg, `gpu3d_shadow_new` +1 arg, new
`Ssr`/`SsrPass`/`PostChain.process_ssr` FFI; `MeshOpts.default()` /
`ShadowConfig.new()` / `Wind.new()` are updated. Defaults are byte-identical to
v0.13.1 (all pinned v0.11/v0.12/v0.13 hashes unchanged).

### Material model v2 and instancing (v0.12.0; `src/draw.blood`, `src/context.blood`, `src/buffers.blood`, `src/pack.blood`, `src/gpu3d_metal.m`)

| Signature / type | Meaning |
| --- | --- |
| `EnvSky { zenith, horizon, ground, sun_dir: [f32; 3], enabled: bool }` (`@derive(Copy)`), `EnvSky.new(...)`, `EnvSky.off()` | Context sky state (linear HDR radiance RGB bands; `sun_dir` = direction toward the sun, zero = no lobe; default `off()`). |
| `GpuContext.set_env(ctx, zenith, horizon, ground, sun_dir) fails { GpuError }` | Sets the context-wide analytic sky. Validation: all values finite, colour components `>= 0`, else `.BadInput` before GPU work; `sun_dir` normalized when `|d|² > 1e-12` else stored zero; stale context `.BadHandle`. Applies to every later lit-mesh draw on every target of the context (including instanced). |
| `GpuContext.clear_env(ctx)`, `GpuContext.env(ctx) -> EnvSky` | Clear to `EnvSky.off()` / read back the stored state. |
| `MeshOpts.normal_texture: Option<Texture>`, `normal_strength`, `roughness`, `specular`, `metallic`, `env_reflect`, `translucency` | Material v2 fields, defaults neutral (`.None`, 0, 1.0, 0, 0, 0, 0). `mat_params_valid(opts)` requires finite `normal_strength >= 0`, `roughness/specular/metallic/translucency` finite in `[0,1]`, `env_reflect` finite `>= 0`; invalid values fail `.BadInput` in `draw_mesh`, `draw_mesh_instanced`, `ShadowMap.draw_mesh_instanced`, `draw_mesh_depth_instanced`. |
| `INSTANCE_FLOATS = 20`, `instance_batch_new() -> Vec<f32>`, `instance_batch_add(mut b, model: geom.Mat4, tint: [f32; 3], uv_flip: bool)`, `instance_data_valid(data) -> bool` | CPU instance-builder and pure validation (non-empty, multiple of 20, ≤ 1,000,000 instances, finite floats, upper-left 3×3 `|det| > 1e-12`). Record layout: column-major Mat4 (16) + linear tint RGB (3) + `uv_flip` (1). |
| `InstanceBatch { id: u64, count: u64 }` (`@derive(Copy, Eq, Show)`), `GpuContext.instance_batch(data) fails { GpuError }`, `InstanceBatch.release(ctx)` | Upload/release one shared instance buffer (`.BadInput` from `instance_data_valid`, `.OutOfMemory`, `.BadHandle`). |
| `RenderTarget.draw_mesh_instanced(rt, mesh, cam, batch, opts: MeshOpts)` | Forward instanced draw; vertex shader `g3d_mesh_inst_vs` on `buffer(3)` computes `model = opts.model * instMat`, transformed position and inverse-transpose normal (cofactor determinant, works for non-uniform scale), `clamp(u + flip*(1 - 2u), 0, 1)`, `albedo *= opts.tint * inst.tint`. All v0.12 material, cutout, A2C, fog, shadow, AO and emissive options apply per instance. |
| `ShadowMap.draw_mesh_instanced(ctx, mesh, batch, opts)` | Instanced shadow depth pass; same `cast_shadow` gate, per-instance matrix + `uv_flip` cutout alpha (tint and material v2 ignored). Casts from both faces when `double_sided`. |
| `RenderTarget.draw_mesh_depth_instanced(rt, mesh, cam, batch, opts)` | Instanced AO depth pre-pass (same cutout/`uv_flip`/double-sided rules); use with `draw_mesh_instanced` + `AoPass.compute` for matching AO. |

Shading contract (linear light; `albedo` = sampled texture RGB × `tint` × instance tint in linear space):

- **Normal map:** RGB `n*0.5+0.5` → `n = normalize(rgb*2-1)`, `n.xy *= normal_strength`; derivative cotangent frame (Mikkelsen) from `dfdx`/`dfdy` of world position + UV: `dp2perp = cross(dpdy, N)`, `dp1perp = cross(N, dpdx)`, `T = dp2perp*duvdx.x + dp1perp*duvdx.y`, `B = dp2perp*duvdy.x + dp1perp*duvdy.y`, normalize; final normal `normalize(N + T*n.x + B*n.y)`. On a front-facing `+Z` quad with image-style (v-down) UVs this yields `T = -X`, `B = +Y`; author normal maps for that handedness (tests pin left/right lit delta).
- **Diffuse + translucency:** `ndl_raw = dot(N, L)`, `ndl = max((ndl_raw + 0.5*t)/(1 + 0.5*t), 0)` with `t = translucency`; `diffuse = albedo * (1 - metallic) * (ambient*ao + hemi*ao + sun_color * ndl * shadow_vis)`, `back = albedo * sun_color * max(dot(-N, L), 0) * t * shadow_vis` (back-lit transmission; `double_sided` flips `N` on back faces as in v0.10). AO scales ambient + hemisphere only; shadow scales sun diffuse, sun specular, and the back-lit term (documented limitation: no unshadowed translucency).
- **GGX specular:** `F0 = mix(0.04 * specular, albedo, metallic)`; `H = normalize(L + V)`, `a = max(roughness², 0.002)`; `D = a² / (π * ((N·H)²*(a²-1)+1)²)`; `G = G1(N·L) * G1(N·V)` with `G1(x) = 2x / (x + sqrt(a² + (1-a²)x²))` (or equivalent Schlick-GGX `k = (r+1)²/8`); `F = F0 + (1-F0)*(1 - V·H)^5`; `spec = sun_color * F * D * G / (4 * max(N·L,1e-4) * max(N·V,1e-4)) * shadow_vis`.
- **Sky environment:** `R = reflect(-V, N)`, `sky = g3d_env_gradient(R)`: `t = R.y`; `t>=0 → mix(horizon, zenith, pow(t,0.5))`, `t<0 → mix(horizon, ground, pow(-t,0.6))`; plus sun lobe `zenith*0.5*pow(max(dot(R, sun_dir),0),64)`. Roughness mixes `mix(sky, env_avg, roughness)` with `env_avg = (zenith + 2*horizon + ground)*0.25`. `Fenv = F0 + (max(1 - roughness, F0) - F0)*(1 - N·V)^5`; `env = sky * Fenv * env_reflect` (skipped when `EnvSky.enabled` false or `env_reflect <= 0`). No cubemap, SSR, occlusion, or inter-object reflection.
- **Final colour:** `diffuse + back + spec + env + emissive + emissive_map*emissive_strength`, then fog as v0.11. When all v2 fields are at defaults (and env disabled) the fragment shader takes the exact v0.11 Lambert branch (byte-identical output).

Uniform block tail (floats 124..152, 7 float4s): `124..127` env_zenith.rgb + sun.x; `128..131` env_horizon.rgb + sun.y; `132..135` env_ground.rgb + sun.z; `136..139` mat_params (roughness, specular, metallic, translucency); `140..143` mat_params2 (normal_strength, env_reflect, env_enabled flag, instanced flag); `144..147` mat_params3 (camera eye xyz, has_normal_map); `148..151` spare zeros. `MESH_UNIFORM_FLOATS = 152` (608 bytes); the v0.11 prefix 0..124 including AO at slot 82 and shadow params at 120..124 is unchanged.

## Streaks & box instances (v0.37.0; `src/streak.blood`)

Pure CPU, service-free builders for the night light trails and car/boat boxes the
P5 app draws. Nothing here touches Metal: upload the ribbon with `pack_mesh` +
`GpuContext.mesh` and draw it with `blend_alpha`, `emissive`,
`depth_write = false` (`cull_back = false` recommended), and upload box batches
with `GpuContext.instance_batch`.

| Signature / type | Meaning |
| --- | --- |
| `instance_batch_add_box(mut b: Vec<f32>, cx: f64, cy: f64, cz: f64, sx: f64, sy: f64, sz: f64, yaw_rad: f64, tint: [f32; 3]) -> ()` | Appends exactly one 20-float `INSTANCE_FLOATS` record to an `instance_batch_new()` builder: column-major `Translate(cx, cy, cz) * RotY(yaw_rad) * Scale(sx, sy, sz)` (the box spans ±0.5·size in local space), linear RGB `tint`, `uv_flip = false`. |
| `instance_batch_add_car(mut b: Vec<f32>, x: f64, z: f64, y0: f64, length_m: f64, width_m: f64, height_m: f64, heading_rad: f64, tint: [f32; 3]) -> ()` | Same record for a grounded car/boat body: center `(x, y0 + height_m/2, z)`, `length_m` along the heading, `height_m` up, `width_m` across. |
| `StreakMesh { positions, normals, uvs: Vec<f32>, indices: Vec<u32>, tris: u64 }` | Flat +Y ribbon mesh: `2n` vertices for `n` samples, `2` triangles per non-degenerate segment (`tris == indices.len() / 3`). |
| `streak_ribbon(pts_xz: [f64], widths_m: [f64], y_m: f64) -> StreakMesh` | Builds the ribbon along `pts_xz = [x0, z0, x1, z1, …]` (newest sample first) at height `y_m`. |
| `streak_mesh_empty() -> StreakMesh`, `streak_build_checked(pts_xz, widths_m, y_m) -> Option<StreakMesh>` | The degenerate result (all arrays length 0, `tris == 0`) and an `Option` wrapper returning `.None` when the ribbon would be empty. |

Yaw / heading convention (both helpers): the angle is an **XZ-plane yaw** — the
box's local `+X` axis maps to `(cos a, 0, sin a)`, so `a = 0` points along `+X`
(`heading 0 = +X`) and `π/2` along `+Z`; it is the `atan2(dz, dx)` heading of a
velocity. Internally `geom.Mat4.rotation_y(-a)`, because `geom`'s `rotation_y`
is right-handed about `+Y` (`+Z → +X`). `instance_data_valid` accepts every
record the two helpers write (finite floats, `|det| > 1e-12`); a non-positive
size is passed through and fails that check.

Ribbon contract:

- `pts_xz` holds `n = pts_xz.len() / 2` samples (a trailing odd coordinate is
  ignored), newest first. `widths_m[i]` is the ribbon width at sample `i`
  (clamped `>= 0`, non-finite → `0`); an array shorter than the samples falls
  back to its last value (`0` when empty).
- Vertices are `(left, right)` per sample: `left_i = p_i + perp_i·w_i/2` with
  `v = 0`, `right_i = p_i − perp_i·w_i/2` with `v = 1`, where
  `perp_i = (−tz, tx)` is the sample tangent turned a quarter turn in the XZ
  plane (the tangent is the normalized sum of the nearest non-coincident newer
  and older unit directions). Every vertex sits at `y = y_m` and every normal is
  `(0, 1, 0)`.
- UVs: `u = i / (n − 1)` — `0` at the newest sample, `1` at the oldest,
  monotone — so a shader/app can fade or taper along `u`; `v = 0 / 1` across the
  ribbon.
- Winding: `(left_i, left_{i+1}, right_i)` + `(right_i, left_{i+1}, right_{i+1})`,
  whose triangle normal is `+Y` for a positively wide, non-degenerate segment.
- Degenerate handling: a segment whose two samples coincide (`<= 1e-9` apart)
  emits no triangles (its two vertices stay in the buffers, unreferenced);
  `n < 2` (including an empty array) or zero total polyline length returns
  `streak_mesh_empty()` — never a trap. f64 in → f32 out, deterministic.

## Colour-space and format contract (verified end to end)

- **Pipeline is linear.** Shader math, clear values, point colours, `sun_color`,
  `ambient`, `emissive`, `QuadTransform` opacity and `alpha` are **linear**
  light. Vertex/instance colours in the packed buffers are linear RGB with
  straight alpha.
- **`Srgba8` targets:** `MTLPixelFormatRGBA8Unorm_sRGB` (`MTLTextureUsageShaderRead | RenderTarget`,
  shared storage, 2D) + a private `Depth32Float`. Shader output and `clear`
  values are linear; Metal encodes to sRGB on store (blending happens in
  linear light). `readback_rgba8` returns the stored sRGB bytes: a clear of
  `(0.25, 0.5, 0.75, 1.0)` reads back **exactly** `(137, 188, 225, 255)`;
  additive sums accumulate in linear light before encoding (tests pin
  `0.25+0.5*0.5 → 0.5` etc. with `srgb8_from_linear`).
- **`Rgba16f` targets:** `MTLPixelFormatRGBA16Float`, linear half-float values,
  no sRGB encode; usable for all draws (pipelines build for both formats and
  both sample counts) and as the `PostChain.process` source. **Direct RGBA8
  readback and direct external presentation remain `.UnsupportedFormat`**
  (the type has no sRGB encoding for pkg/ui) — route through `PostChain` into
  an `Srgba8` target, which reads back and presents normally (v0.7.0 closes the
  old v0.2 "Rgba16f reserved / no readback / no presentation" limit that way;
  `tests/bridge_tests.blood` proves post output readback + capture).
  **RGBA16F store precision:** this Apple GPU truncates half-float stores
  toward zero rather than round-to-nearest (≈50–58 % of halves equal RNE, the
  rest −1 ULP; ×0.18 → 0.179931640625). After exposure + ACES + sRGB the
  effect is ≤ 1 byte, so HDR fixtures are computed on half-truncated inputs
  and compared with ±1–2/255 tolerance (flat ACES table measured 0/255;
  bloom spectra ≤ 2/255).
- **`Srgba8` post output:** `PostChain.process` writes linear ACES into an
  `Srgba8` target (hardware sRGB encode) with alpha = `scene.a` or the
  `HaloDilate` formula (`max(scene.a, saturate(Rec.601 luma(bloom) * strength))`
  with `bloom` the radius-weighted blurred bright field, gain `k = 1.0`);
  `bloom_enabled = false` skips bright/blur and gives the ACES-only image.
- **MSAA (v0.7.0):** `samples = 4` on an `Rgba16f` target (`TargetOpts`):
  `MTLTextureType2DMultisample` colour + `Depth32Float` render targets with
  `sampleCount = 4`, resolved at end of pass into single-sample
  `RGBA16Float` (and `Depth32Float` when `depth_readable`) textures; scene
  pipelines and `CustomShader` pipelines include the sample count in their
  cache keys. 4× only changes geometric coverage (diagonal edges gain
  intermediate pixels; interior pixels match 1× bit-for-bit); fragment shaders
  still evaluate once per pixel. `depth_readable` sets `Depth32Float`
  `ShaderRead` and `Store` at 1× (resolve at 4×); `readback_depth_f32` returns
  NDC depths (verified exact 0.97876 front quad / 0.98098 ground / 1.0 clear).
- **Textures:** `srgb = true` uploads `RGBA8Unorm_sRGB` → sampling returns
  linear light for RGB; **alpha is linear in both modes** (sRGB decode never
  applies to alpha, and alpha is straight/not premultiplied). Albedo, emissive
  maps and UI art are sRGB textures; `srgb = false` uploads `RGBA8Unorm` raw
  (masks/linear data). A lit mesh with `sun_color = ambient = white` and a
  full-facing normal therefore reproduces the source sRGB texel bytes through
  sample→light→store (tests pin all 16 texels of a 4×4 texture to ±1).
  **Cutout alpha convention (v0.10.0):** author cutout/foliage textures as RGBA8
  sRGB with meaningful alpha bytes (`0` = hole, `255` = surface; linear value
  `byte/255`, straight). `alpha_test` compares the sampled linear alpha
  directly with `alpha_cutoff` (strict `<`); `tint` has no alpha, `MeshOpts.alpha`
  is not part of the comparison, and shadow/AO depth passes read the same
  albedo alpha and cutoff. **Mipmaps (v0.11.0):** `generateMipmapsForTexture`
  filters sRGB textures in linear light for RGB (decode/encode) and linearly for
  the straight alpha channel; minified cutout alpha is therefore averaged, so
  thin leaves soften and a 50 % cutoff shrinks edges — dilate alpha/colour into
  transparent atlas padding and inset card UVs (~0.3 %) to avoid cell bleed
  (KI-39). Mip levels are generated on upload only; a texture is immutable after
  upload like v0.10.
- **Alpha:** texture alpha and point alpha are straight (0..1 = a/255 for
  bytes). With `alpha_test = false` an unblended mesh write stores
  `albedo.a * MeshOpts.alpha` in the target alpha (so an alpha-0 texel drawn
  with `alpha_test = false` writes RGB with alpha 0); with `alpha_test = true`
  texels below the cutoff are discarded before any output and surviving texels
  keep the same unblended alpha write. **Point alpha contract (v0.2):** the per-point alpha composited is
  `colors[3]` from `point_cloud`'s `colors` array (or the shared `alpha` for
  `point_cloud_uniform`, and `pack_points_uniform`). `point_cloud`'s `alphas`
  array is a length-validated companion field only: its values are **ignored**
  and never multiplied into `colors[3]` (multiplying would square the alpha
  for callers — such as the Milky Way consumer — that write the same value to
  both). Additive points emit premultiplied `rgb * a * intensity` (with
  `a = colors[3] * PointOpts.fade`) and accumulate that plus alpha with factor
  one (with an opaque clear the target alpha stays 1). Normal-over point draws
  emit premultiplied `(rgb * a * intensity, a * intensity)` and blend RGB
  `one, oneMinusSourceAlpha` and alpha `one, oneMinusSourceAlpha` → **the
  target stores premultiplied alpha**. Normal-over mesh/quad blends
  (`draw_mesh` with `blend_alpha`, `draw_quad` with `QuadBlend.Normal`) use RGB
  `srcAlpha, oneMinusSrcAlpha` and alpha `one, oneMinusSrcAlpha`. `Screen`
  quads multiply the fragment RGB by `alpha` and blend RGB with
  `oneMinusDestinationColor, one`.
- **External presentation (`premultiplied` flag):** pkg/ui's image shader
  samples the bound `MTLTexture` as linear and either multiplies by alpha
  (`premultiplied = false`, straight texels) or not (`premultiplied = true`,
  premultiplied texels). Bind with `true` when the frame holds premultiplied
  alpha (e.g. `blend_alpha`/normal-over draws over a transparent clear), with
  `false` when the frame is opaque (clear alpha 1.0) or holds straight-alpha
  content. **Opaque frames give identical results for both flags.** Verified
  with a half-alpha target: clear `(0.75, 0.25, 0.5, 0.5)` → `capture_png`
  `(225, 137, 189, 128)` with `false`, `(255, 187, 255, 128)` with `true`
  (`tests/fixtures/bridge_alpha_straight.png`, `bridge_alpha_premul.png`).
- **sRGB blending caveat:** Metal performs blending in linear light for
  `*_sRGB` targets (matches WebGL's sRGB framebuffer behaviour and Three.js
  additive/screen math up to 8-bit rounding). Tests assert blended/textured
  pixels with tolerance 1–2; unblended clear bytes are exact.

### AO contract (v0.8.0)

- AO runs entirely in linear light on `RGBA16Float` textures (half-res raw +
  blurred, full-res applied); the forward fragment multiplies only the
  ambient + hemisphere light sum by `mix(1, ao, strength)` before the target
  store. Half-float store truncation (KI-21) applies to AO intermediates
  (≤ 1 ULP of half ≈ 0.0005 near 1); probe values (strength 1, ambient-only,
  sRGB output) are ground contact 0.768 / wall 0.718 against a 0.5 ambient
  base, with far ground / open ground / unoccluded box top = 1.0 (spike
  0b measured ground 0.706–0.777, wall 0.675–0.752, flat ground mean
  0.9963). Tests assert pixel ratios in linear light with ±2/255-equivalent
  tolerances.
- Depth pre-pass depth values are raw Metal NDC depth in `[0,1]` (`1.0` =
  background); AO reconstructs view-space with `inv(proj)` and re-projects
  through `proj`; distances are world units (metres) because the view matrix
  is rigid.
- AO texture sampling in the forward pass is linear clamp at full-res
  `in.pos.xy / full_res`; sky/background pixels never reach the mesh shader
  (AO is not a post multiply) and the full-res apply forces AO 1 wherever the
  pre-pass depth is background.

### Round soft point sprites (v0.2)

Point sprites keep the v0.1 instanced screen-facing quad geometry, size
(`size * size_scale`, optionally `ref_dist / clip_w` attenuated) and projected
centre, so apparent point diameter is unchanged. The fragment shader passes a
quad-local coordinate `local` in `[-1, 1]²` (the interpolated corner offset)
from vertex to fragment and computes:

```
r         = length(local)                      // 0 at centre, 1 at rim, sqrt(2) at corners
discard   if r > 1                             // quad corners are transparent
intensity = 1 - smoothstep(0.55, 1.0, r)       // 1 for r <= 0.55, 0 at r = 1
output    = (rgb * a, a) * intensity           // premultiplied; a = colors[3] * fade
```

What this means for consumers:

- **Centre pixels are unchanged from v0.1:** inside `r <= 0.55` the intensity is
  exactly 1.0, so a point at a pixel centre yields the same colour/math as
  before (additive `rgb*a + dst`, over `rgb*a + dst*(1-a)`).
- **Corners are transparent, edges fade smoothly:** the square quad corners
  (`r > 1`) are discarded and the rim fades through a C¹ smoothstep with no hard
  ring. This applies to both additive and over (`additive = false`) point
  draws, so dust points drawn with over blending become soft round blobs
  instead of hard square blocks.
- **Dense overlap reads softer:** where v0.1 summed hard squares, overlapping
  soft sprites now weight their outer area by `intensity`, so dense galaxy
  cores read smoother with a softer falloff; at exact sprite centres the
  additive sum is identical to v0.1.
- The falloff is fixed (no per-point softness parameter in v0.2; API unchanged
  apart from this documented behaviour and the alpha contract above).

## Coordinates, winding and sizes

- View space looks down **-Z**, +X right, +Y up (`geom.Mat4.look_at`);
  projection is Metal clip space (z 0..1).
- Viewport pixels: top-left origin, +Y down (`Camera.project`,
  `Camera.screen_ray`, `QuadTransform`, `Rect` clips). Texture UV `(0,0)` is
  the top-left texel. Target row 0 in `readback_rgba8` is the top row.
- **Mesh winding:** front faces are **counter-clockwise in world space as seen
  from the camera** (right-handed; equivalently CCW in Metal NDC with +Y up).
  The bridge sets `MTLWindingCounterClockwise`; `cull_back = true` drops
  clockwise (back) faces. A mirrored model matrix (negative determinant) flips
  the facing; disable `cull_back` or fix the model.
- **Point size:** `size` is the full quad edge length in pixels at
  `size_scale = 1`; the quad is `size * size_scale` pixels wide and tall,
  centred on the projected point. `attenuate` multiplies it by
  `ref_dist / clip_w` (clip `w` = distance along the view axis, clamped at
  `1e-4`), so a point at distance `ref_dist` keeps its size and farther points
  shrink. Points behind the eye are clipped by hardware.
- **Quad transform:** `QuadTransform.from_rect(x, y, w, h)` maps the whole
  unit quad to the pixel rect; `compose(outer, inner)` applies `inner` first;
  `rotate(rad)` rotates in the y-down pixel frame (`[cos -sin; sin cos]`).

## Lifetime and synchronization rules

1. **One thread per context.** A `GpuContext` and its objects must be used
   from one thread at a time (no internal locking in v0.2).
2. **Frames are synchronous.** `rt.begin_frame(...)` clears colour + depth and
   opens one render encoder; draws encode into it; `rt.end_frame()` commits
   **one** command buffer and waits (`waitUntilCompleted`). After `end_frame`
   returns, the texture holds finished pixels: `readback_rgba8`, `readback_png`
   and external presentation are safe. There is no in-flight frame in v0.2.
3. **Strict sequencing.** `draw_*`/`end_frame` without `begin_frame`,
   `begin_frame` twice, `readback_*` while open or before the first completed
   frame, `release`/`drop` while a frame is open → typed `.FrameState`
   (`drop` itself does not fail; it releases objects). A failed draw leaves the
   frame open — call `end_frame` or drop the context to recover.
4. **Handles are context-local.** A handle from another context, or a released
   handle, fails `.BadHandle` (release twice → `.BadHandle`). `GpuContext.drop`
   releases every remaining object; using the dropped handle afterwards fails
   `.BadHandle` (the local `GpuContext` value's handle is zeroed by the `mut`
   receiver).
5. **Uploads copy.** `point_cloud`, `mesh` and `texture` copy their input
   slices into Metal buffers (`MTLStorageModeShared`); the Blood Vec can be
   dropped/reused immediately. Textures are never mutated after upload; to
   change a texture, upload a new one (no mipmaps in v0.2).
5a. **Release is immediate (v0.17.0 contract) — superseded by the v0.18.0
   deferred queue.** `PointCloud.release` (and the other `*.release` methods)
   remove the handle from the context registry at once — they do not wait for
   the GPU and do not defer while a frame or `FrameBatch` is open. Callers must
   keep a handle alive until the last command buffer that references it has
   completed: after `end_frame` / `ShadowMap.end` returns (they wait), or only
   after `batch_end` with an open batch. Releasing/re-uploading mid-batch can
   make a queued draw read a freed or recycled buffer (the Wave 14 night-flash
   root cause — also bounded by the point-sprite size clamp in `g3d_points_vs`,
   KI-71).
5b. **Deferred release (v0.18.0).** `ctx.retire_point_cloud` / `retire_mesh` /
   `retire_texture` / `retire_target` are the safe release path for the
   release-and-reupload pattern: **inside a `FrameBatch`** the handle is queued
   and stamped with that batch's index, stays drawable for the rest of the
   batch, and is freed by `batch_end` (after its commit + wait), `batch_abort`
   (the aborted batch never executed) or an explicit `retire_drain`; **outside a
   batch** it frees immediately (identical to `*.release`). `retire_pending`
   reports the queue depth, so a QA hook can assert it drains. The queued handle
   is invalid only after the batch completes — a draw that still references it
   later in the same batch is safe, which is exactly the contract the Wave 14
   night-flash needed.
6. **External presentation retains.** `present_to_window` hands the target's
   `MTLTexture` pointer to pkg/ui, which retains it only while bound (rebind or
   `Window.clear_external` releases pkg/ui's reference). gpu3d keeps its own
   strong reference in the context registry until `rt.release()` /
   `ctx.drop()`. Do not release the target while it is the only reference —
   it is not the only reference until pkg/ui unbinds, but keep the order
   `unbind_window` → `rt.release()` as in the tests for clarity.
7. **`scene.invalidate()` before every GPU-driven frame.** pkg/ui's
   `Scene.step_with` only calls `draw` when the scene is dirty. Without
   `scene.invalidate()` it skips `draw` and replays the previous frame's
   `ImageId`s, so new slots/textures never appear (the Phase-0 spike's #1
   presentation bug; verified again here — two frames + slot rebind in
   `bridge_tests.blood`).
8. **Present before capturing.** In a headless window `Window.present` waits
   for the GPU and marks the offscreen frame fresh; `golden.capture_frame` /
   `golden.capture_png` read the last presented frame. Never capture between
   `invalidate` and `present` (the skill recipe: render → present → capture).
9. **Live (windowed, non-headless) windows are async.** Headless tests wait,
   so mutating the bound texture in place is race-free there. A live window's
   pkg/ui render may still be sampling the texture while gpu3d rewrites it;
   v0.1/v0.2 has not been tested against a live window's present cadence. If you
   animate in a live window, double-buffer: keep 2–3 targets bound to separate
   slots and draw into the one not currently presented (or present a fresh
   target per frame); headless capture and modal cards (render → present →
   capture) need none of this.

### Exact app usage pattern (verified in `tests/bridge_tests.blood`)

```blood
// package.blood of the app: Dep { name: "gpu3d", allow_ffi: true }, ffi symbols ["gpu3d_*"], ui + ui.app + golden deps
@derive(Copy)
struct Paint { slot: u32, w: f32, h: f32 }

fn draw_view(p: Paint, mut v: ui.View<u32>) {
    v.image("gpu", ui.Size { w: p.w, h: p.h }, gpu3d.image_id(ui.ExternalSlot { raw: p.slot }))
}

fn frame(ctx: gpu3d.GpuContext, mut sh: ui.Window, mut scene: ui.Scene<u32>, rt: gpu3d.RenderTarget, slot: ui.ExternalSlot) -> () {
    let paint = Paint { slot: 1u32, w: 320.0, h: 220.0 }
    rt.begin_frame([0.25, 0.5, 0.75, 1.0], 1.0)?
    // rt.draw_points(...) / rt.draw_mesh(...) / rt.draw_textured_quad(...)
    rt.end_frame()?
    let _ = gpu3d.present_to_window(ctx, mut sh, rt, slot, false)?   // bind once per target/slot, or rebind when switching targets
    scene.invalidate()                                              // REQUIRED every GPU-driven frame
    let kind = scene.step_with(paint, mut sh, ui.OutlineText {}, draw_view)
    let _ = ui.Window.present(mut sh, mut scene, kind, true)        // present before capture
}

// app root:
pub fn main() -> u8 {
    provide { std.sys.Host, ui.WindowHost, ui.MacUnsafeHost, gpu3d.GpuMetal, /* … app services */ } { ... }
}
```

The runnable proof is `tests/bridge_tests.blood`: a headless 320×220 pkg/ui
window (`SurfaceMode.Headless { scale: ui.BackingScale.Scale1x }`),
`present_to_window` → `scene.invalidate()` → `step_with` → `present` →
`golden.capture_frame` (pixels compared to `rt.readback_rgba8()`, max diff ≤ 1)
and `golden.capture_png` (PNG decoded and compared byte-for-byte against the
frame). It also mutates the texture in place (frame 2), proves the old quad
disappeared, rebinds the slot to another target, and checks both `premultiplied`
interpretations of a half-alpha target.

Note on `golden.capture_frame` vs `golden.capture_png`: for a frame with
alpha < 1, `capture_frame` returns the raw window pixels (premultiplied frame),
while `capture_png` un-premultiplies for the PNG file (the spike's measured
values). Opaque frames are identical; the bridge test compares opaque frames
with `capture_frame` and half-alpha frames via `capture_png`.

### MTLTensor and ML (v0.29.0 A9, research note)

**What is verified (executes on this M4 / macOS 27.2.1):** `MTLTensor` creation for 2-D `float32` / `float16` (`MTLTensorUsageCompute`, shared storage, `newTensorWithDescriptor:error:` — `strides` must be nil there; strides are only accepted for buffer-backed creation), host slice copy (`replaceSliceOrigin:sliceDimensions:withBytes:strides:` / `getBytes:strides:fromSliceOrigin:sliceDimensions:`), MSL 4.0 `tensor<device float, dextents<int,2>>` kernel arguments, `MTL4ArgumentTable setResource:atBufferIndex:` with `MTLTensor.gpuResourceID`, dynamic-extent subscripts `tin[array<int,2>{x, y}]`, dispatch via the MTL4 compute encoder, and readback — a 3×3 box blur matches a CPU reference exactly (maxerr 0.0 at 64×48 and 256×256).

**Platform finding — 16 KiB residency threshold (KI-100):** tensors whose total size exceeds 16 KiB (4096 float32 = 16,384 B) are silently non-functional through the argument table unless they are resident. Probed on 256×256: without residency the kernel's reads and writes are dropped (output stays zero, no error, feedback ms normal); a committed `MTLResidencySet` containing **both** tensors attached with `useResidencySet:` on the command buffer fixes it, as do `requestResidency` after commit or `MTL4CommandQueue addResidencySet:`; a set missing either tensor still yields zeros; ≤ 16 KiB (e.g. 64×48 = 12 KiB, 64×60 = 15 KiB) works without any residency, 64×64 (16 KiB) already needs it. `gpu3d`'s bridge handles this itself: `Mtl4Queue` keeps a tensor residency set (adds unseen tensors with `containsAllocation:` guard, commits on change) and attaches it on every `blur_tensor3x3`.

**ML pipeline (`MTL4MachineLearningPipelineDescriptor` / `MTL4MachineLearningCommandEncoder.dispatchNetworkWithIntermediatesHeap:`) — API-only.** The descriptor instantiates and accepts `setInputDimensions:atBufferIndex:` (rank-4 `MTLTensorExtents` read back; `ctx.ml_pipeline_probe()`), but `newMachineLearningPipelineStateWithDescriptor:error:` returns nil (`Function (null) not found in library`) without an ML function — there is no ML model, converter or weights-packaging tooling in this repo, and no ML command encoder is wired. **What a shipped ML denoiser / learned upscaler would need (Wave 16+ research):**
1. a trained network exported in CoreML (`.mlpackage`/`.mlmodel`) or a Metal-ML-compatible graph, plus a converter/tooling step that produces an ML function library the MTL4 compiler can resolve (nothing in the repo does this today);
2. a weights-packaging and residency plan: weights as `MTLTensor`/`MTLBuffer` allocations in the queue's residency set (the same > 16 KiB residency rule applies to weight tensors), loaded at launch via MTLIO or `newBufferWithBytes`;
3. `MTL4MachineLearningPipelineDescriptor` configured per input (`setInputDimensions:atBufferIndex:` — e.g. rank-4 `{1, C, H, W}` colour/depth/G-buffer tensors) plus `MTL4MachineLearningCommandEncoder.dispatchNetworkWithIntermediatesHeap:` with an intermediates heap sized from `intermediatesHeapSize`;
4. frame-graph integration: MetalFX TemporalDenoised (v0.26.0) already covers the near-term denoise need; an in-house network would run as its own MTL4 command buffer/pass after the RT or G-buffer pass and feed history — no quality or cost claim here.

`tensor<>` kernels currently see only 2-D float32 (`Tensor2d` F32 compute; F16 host round trip only), shared storage, one kernel in one queue-owned pipeline; no bf16/fp8/int8, no rank 1/3/4 wrappers, no tensors in classic render shaders, no tensor-to-texture bridge. Limits/KIs: KI-100, KI-101.

## Limits

- **Compressed textures (v0.31.0):** BC7/BC5/BC4 are upload-only from a `.bcn` image — no GPU `generateMipmaps` (the chain must be pre-baked; a partial chain is sampled over its stored levels), no BC1/2/3/6, no RGBA16F BCn, sRGB only for BC7, `bytesPerRow` = `ceil(w/4)·block_bytes` with a partial trailing block allowed. The `.bcn` container carries one image per file (no arrays/cubes/KTX2, no metadata), enforces the exact mip-chain dimensions and block-padded level sizes, and `bcn_parse` copies the whole file (~2× transient memory). Bindless samples BCn normally, but RT material slices **cannot** transcode a BCn source (`.UnsupportedFormat`) — a GPU BC7 decode kernel is a Wave 16 item for RT glass. `Texture` gained three fields (consumer-visible struct literals). See KI-105/KI-106.
- **`normal_xy_only` (v0.31.0):** reconstructs z from the sampled XY before `normal_strength`; useful with BC5 maps only (an RGBA8 map loses its authored z), and the detail-normal addend still runs after it. Not used by Wave 15 content. See KI-107.
- **Two-cascade shadows (v0.32.0):** exactly 1 or 2 cascades; `cascade_split_m` is the near **orthographic half-extent in metres** (not a camera split, not a λ ratio) and must be finite `> 0` when `cascades = 2`; `k = far_half/split` is clamped to `>= 1`. Selection is by the receiver's **light-space footprint** (inside the near map's UV box), not by camera view depth; the 5 % band is a fraction of the near map's UV extent. Both maps share the light view's depth range, so a near-only depth range is not available. `ShadowMap.gpu_ms` sums both passes. The near map is not consumed by the half-res AO/SSGI pass, and the near pass doubles shadow draw calls (one extra encoder + command buffer per shadow pass). At 2048² the second map adds 16 MiB. See KI-109.
- **Tone curves (v0.32.0):** `.Agx` is a **minimal** base s-curve fit (log2 around 0.18, tanh slope 0.55, 0.98 ceiling), not the full AgX pipeline (no inset/outset matrices, no per-channel look, no gamut compression); monotone and clip-free, but not reference-parity with Blender AgX (KI-108). `ToneLook` is display-space, applied after the curve and before `Look`; `Some(ToneLook.identity())` is bit-identical to `.None` on the tested ramp but not guaranteed bit-exact in general (l2s/s2l round trip). The composite uniform block is 24 floats; the three post FFI calls append a `tone` array (8 floats). See KI-108/KI-110.
- **G-buffer deferred ambient (v0.34.0):** `AoPass.compute_gb` reconstructs world position from depth with `inverse(cam.view_projection(w/h))` (Metal `[0,1]` depth, right-handed camera), samples `rt.gb_normal()` (falls back to a depth-derived normal when the G-buffer normal is ~0), and counts a tap only when `dot(Q−P, N) > 0.02 m`, `|Q−P| < radius − bias_m`, and the surface is closer to the camera than the tap; 8–16 fixed rotated hemisphere taps per half-res pixel (IGN rotation), one range fade `smoothstep(0.8r, r)`. GI (`ssgi = true`) is a one-bounce screen-space colour gather (8 taps, `1/(1+d²)` weights, albedo × mean colour × `gi_intensity`) stored in `g`/`b`/`a` and added only on `MeshOpts.gi = true` with `gi_k > 0`; no sun/shadow/specular occlusion, no multi-bounce, no denoise. History (`history = true`) reprojects via `rt`'s velocity attachment with a 3×3 clamp (0.30 current weight; caller must call `AoPass.reset_gb` on cuts/target rebuilds); `AoPass` keeps one history set and one record (an `AoPass` reused across two targets restarts history). Apply pass forces background (`depth ≥ 0.99999`) to `r = 1, gba = 0`. `age_guard` and `ao.edge_guard` are accepted in `Ao` but `compute_gb` uses `edge_guard` only as a bound-noted flag (no edge blur). `ao.radius_m` is ignored — `GbAoOpts.radius_m` drives the kernel. See KI-115/KI-116.
- **G-buffer AO/GI lane contract (v0.34.0):** the external record is `Rgba16f`: `r` = AO factor (0 = occluded, 1 = open), `g` = GI.r, `b` = GI.g, `a` = GI.b. `set_ao_texture` `strength` mixes `1 → AO` (`mix(1, ao, strength)`), `gi_k` multiplies GI; `MeshOpts.gi` + `gi_k > 0` shares uniform lanes with the planar gate (bound planar plane + `gi`/`rt_sample` or bindless draws → `.BadInput`), and `set_gi` is context-wide (one GI texture per context). With no AO bound, GI is inert. See KI-116.
- **RT reflection receiver (v0.34.0):** opt-in only (`MeshOpts.rt_reflect`, draw flag 4096). The RT library must be a 512²-slice `rt_scene_hits_opts(..., RtMaterialOpts.hi_res())` build with hit data (identity models only, one BLAS); the caller must draw a **depth pre-pass of the receiver** before the `rt_reflect` draw — the KL1 gate discards fragments whose view z differs from the bound depth by more than 0.02 m (`uu[181]`), so front-most receiver pixels trace exactly one ray each. One ray, no bounces/shadows/transmission; hit shade uses the receiver's `MeshOpts` ambient/sun/shadow/probe uniforms at receiver lighting; misses return the analytic env (or bound env face set); `cone_rad < 0` returns magenta coverage. The receiver draw is incompatible with decals, bindless, instancing, meshlet pipelines, and G-buffer/velocity MRT targets (`.BadInput`); it writes colour only into `Rgba16f` targets (typically half-res). `rt_refl_stats` returns `[rays, hits, receiver_draws]` (draws since `rt_refl_begin`). `rt_blend(dst, src, hist, alpha, reset)` upsamples half-res `src`/`hist` to `dst` (`reset = true`: `dst = bilinear(src)`; else `mix(hist, src, alpha)` — `hist` must have a frame; no jitter/velocity). See KI-117.
- **Custom shader texture slots (v0.15 → v0.34.0):** `CUSTOM_SHADER_TEXTURE_SLOTS` is 4 — slots 0..3 bind `texture(0..3)`/`sampler(0..3)`; slot ≥ 4 is `.BadInput`; unbound slots draw as 1×1 white. Existing shaders declaring only 2 slots keep working.



- **Combined G-buffer + velocity (v0.30.0):** 1× single-sample only (`samples = 4` / `depth_only` → `.BadInput`); full-res (MetalFX inputs are source-scale; the half-res AO/SSGI pass is the consumer's); 7 colour attachments (0 colour, 1–5 G-buffer, 6 velocity); the G-buffer values are written only by lit mesh/instanced draws (`g3d_mesh_gb_vel_fs`), points/quads/custom/meshlet draws leave them cleared, and a depth-equal decal draw (v0.33.0) write-masks them off so the receiver's values survive; velocity requires `GpuContext.set_velocity(..., on = true)` and the velocity-enabled PSOs. The tier-2 bindless G-buffer variant is **not implemented** — bindless draws on a G-buffer target fall back to the fixed albedo path (their G-buffer stays 0) and are rejected on a combined target (KI-104). No MetalFX/RT consumer decodes the combined target's G-buffer at half-res.
- **Depth-equal decal (v0.30.0; plane-clip fixed v0.33.0):** view-space metres compared against a 1× depth texture sampled at the pixel centre (nearest sampler); a per-fragment discard under 4× MSAA, so decal edges can fringe where a sloped receiver's per-sample depth differs by more than ε (ε 0.02 m default recommendation; raise, do not lift geometry). Depth reconstruction assumes the gpu3d perspective camera (`w = −z_view`, Metal `[0, 1]` depth) and derives the projection row from `view_proj`/`view` (correct for pitched/yawed cameras — v0.33.0; v0.30's direct `VP[2][2]` form was not); the bound depth must come from a `depth_readable`/`depth_only` target that already has a completed frame. `ε = 0` matches only bit-identical reconstruction. Allowed on plain, velocity and combined G-buffer+velocity targets (colour-only: velocity/G-buffer keep the receiver's values); decal + bindless and decal on a G-buffer-only target are `.BadInput`, and the decal draw is not a shadow caster. See KI-102/KI-103/KI-113.

- **MTLTensor / tensor<> kernel (v0.29.0):** opt-in research path; no classic code reads it (defaults byte-identical to v0.28.0, all 192 prior tests green). `Tensor2d` is 2-D only, `float32` or `float16` (host round trip for f16; GPU compute only for f32), `MTLTensorUsageCompute` + shared storage, default row-major strides (no explicit strides, no buffer-backed tensors, no auxiliary/multi-plane tensors), dimensions bounded by `MAX_TARGET_DIM` / `MAX_TARGET_PIXELS`; host `write`/`read` copy the whole tensor (`w*h*elem` bytes; `.BadInput` on a length mismatch). `Mtl4Cmd.blur_tensor3x3` is the only tensor kernel (3×3 edge-clamped box blur, one fixed MSL library, `maxTotalThreadsPerThreadgroup` 256, 16×16 threadgroups, f32 same-shape tensors only; `.UnsupportedFormat` for f16, `.BadInput` on a shape mismatch, `.FrameState` on a non-recording or committed command). **Residency rule (KI-100):** `MTLTensor` argument-table bindings over 16 KiB (4096 f32) are silently dropped (zero reads/writes) unless the tensors are in a committed `MTLResidencySet` attached to the command buffer; the bridge keeps a queue-owned set and attaches it per blur encode — the set only grows (no eviction, freed with the queue) and the per-call attach cost is not measured. The ML probe is descriptor-only (`pso_built` always false; no ML function/model/converter and no ML command encoder). Limits/KIs: KI-100, KI-101.
- **Metal 4 command path (v0.28.0):** opt-in; no classic path is touched (defaults byte-identical to v0.27.0). `Mtl4Queue` supports one render scene only — the fixed gradient fullscreen triangle (`mtl4_gradient_msl()`): no meshes/points/quads/custom MSL through MTL4, no depth attachment, no blending, single-sample plain targets only (4× MSAA / depth-only / G-buffer / velocity targets → `.UnsupportedFormat`; an open classic frame or open `FrameBatch` → `.FrameState`). One queue is single-threaded and synchronous (commit waits; 5 s feedback timeout → `.GpuFailure`), one command buffer per commit (no `commit:count:N`), at most `MTL4_MAX_PASSES` = 16 passes per command buffer; `render_gradient` reuses the queue's single 16-float shared uniform buffer and view-pool slot 0, and the queue owns its own view pool (the context `view_pool` stays app-owned). Each pass clears its whole target (`loadAction` Clear only) and stores; no suspending/resuming pass split (`MTL4RenderEncoderOptionSuspending/Resuming` not wired), no render-pipeline archive for MTL4 PSOs. After an MTL4 commit the target reports `has_frame` and `gpu_ms_last` = feedback ms; the classic `PassTimings` are unaffected. Timings: `gpu_ms` from commit feedback, `heap_ms`/`pass_ms` from `writeTimestampIntoHeap:` boundary marks (relaxed granularity) resolved on the CPU after the wait at `queryTimestampFrequency` (24 MHz on this M4) — boundary spans are approximate (single-pass 640×480 commits read 0.013–0.03 ms), a 0-pass command may report 0 ms, and no per-encoder `afterStage:` sampling is used. Residency sets: allocations are textures (via `add_texture`/`add_target`) or `SharedBuffer`s (`add_buffer`) only; `attach_cmd`/`attach_queue` require `commit` first (`.FrameState`) and any later `add_*` re-marks the set uncommitted; `allocated_bytes` is `MTLResidencySet.allocatedSize` reported verbatim; `end_residency` only sets the `ended` flag. `DisplayLink`: headless `CAMetalLayer` only — paused, never added to a run loop, no delegate/`update` callbacks, no drawable acquisition and no `presentedTime`/`targetTimestamp`; `set_paused(false)` toggles the flag only; `maximumDrawableCount` 3, `displaySyncEnabled` true, `framebufferOnly` true. Limits/KI: KI-99.
- **Memory toolbox (v0.27.0):** every sub-feature opt-in, existing paths untouched. `HeapAlias`: placement heap textures share offset 0; only one heap texture may be in use at a time (guard `.FrameState`), the heap itself rounds 12,288 B textures to 32,768 B, `use` returns targets with a non-readable depth texture owned by the alias object and `end_use` only clears the guard (rendering after `end_use` or into two aliases concurrently is not prevented at the Metal level), views released with `RenderTarget.release` do not free heap textures. `SparseTexture`: RGBA8Unorm only, mip 0, 64×64 page assumption (16 KiB / 4 B = 4096 px), heap capped at 8 pages, no heap growth/reuse after `unmap`; **mapping is not visible**: mapped pages read back zero on this M4 / macOS 27.2.1 (legacy `MTLResourceStateCommandEncoder` debug-asserts "Placement sparse textures are not supported", `MTL4CommandQueue updateTextureMappings` completes without error but tiles stay empty) — creation/tier/page accounting/readback plumbing only (KI-97). `IoQueue`: file uploads only (`loadBuffer` into Shared `MTLBuffer`); no texture upload path, no `loadTexture`/compressed-file support, `poll` is a synchronous status query (callers spin), `bytes` requires Complete, max queue depth 64, each upload held in the queue dictionary until `release_upload`/`release`. `SharedBuffer`: Shared storage only, f32 GPU probe limited to the first four floats, no Private/shared switching. Storage audit: single-sample Shared colour readback still blits (unchanged for byte identity) (KI-98).
- **MetalFX TemporalDenoised (v0.26.0):** opt-in, no existing path changes. Requires a `TargetOpts.gbuffer` target (`color`, `motion`, `gbuffer` must be separate targets — `gbuffer` and `velocity` cannot share one target), a readable-depth `color`/`depth` target, and a `metalfx_target` output at 1.0–3.0× proportional scale; all inputs 1× single-sample. Denoiser texture formats are fixed to our G-buffer: colour/diffuse/specular/normal/roughness/specularHitDistance `RGBA16Float`, depth `Depth32Float`, motion `RG16Float`; `spec_hit_distance` uses the G-buffer's zero `gb_ray` attachment unless another `Rgba16f` target is passed, so the hit-distance term is constant 0 today. `reactive_mask` and `strength` are validated but no reactive-mask or denoise-strength-mask texture is bound; auto exposure and transparency overlay are off; `worldToViewMatrix`/`viewToClipMatrix` come from `DenoisedOpts` (identity if the caller leaves defaults). One scaler is cached per context configuration and never evicted; `requiresSynchronousInitialization = YES` makes the first call pay the denoiser compile (bench first 8.01 ms vs 2.86 ms steady). The scaler runs on its own command buffer outside a `FrameBatch` (0 ms inside a batch). Limits/KI: KI-96.
- **G-buffer-lite MRT (v0.25.0):** opt-in, off by default (`TargetOpts.gbuffer` false allocates no attachments and keeps every prior render byte-identical). Five `RGBA16F` attachments at full resolution (no half-res `gb_scale`; 5 × `w*h*8` bytes = 45 MB at 1280×880), single-sample only, incompatible with `depth_only`, `velocity` and 4× MSAA (`.BadInput`). Written only by the fixed lit mesh/instanced fragment variant (`g3d_mesh_gb_fs`); bindless requests fall back to the fixed albedo path, meshlet pipelines are rejected, and points/quads/custom/unknown draws leave the attachments cleared to 0. Normal is world-space (back faces negated for `double_sided`), roughness is the material scalar after ORM G (taps can be cached only for the roughness channel: the standalone roughness attachment mirrors `orm.g`), diffuse is `albedo*tint*(1-metallic)` with no ambient occlusion/transmission, specular is the F0 `mix(0.04*spec, albedo, metallic)`, and ray aux is all-zero (no RT pass writes specular hit distance yet; the G-buffer is a `MetalFX` input and RT-future hook, not a deferred lighting path). The `gb_rough` attachment's RGB is unused outside R. No PNG/float dump shortcut beyond the f32 readbacks. Limits/KI: KI-95.
- **RT accumulation (v0.25.0):** opt-in helper, no implicit history ownership (caller allocates and ping-pongs two `Rgba16f` targets; `rt_accum_target_bytes(w,h) = w*h*8` each). Reprojection is single-sample, no motion-vector dilation, no YCoCg, no Catmull-Rom history filter (nearest tap through the linear sampler), no auto camera-jump detection (caller sets `reset` or `frame_index = 0`), and resolution change requires fresh targets (`.BadInput` on mismatch). Depth reprojection uses `vp_prev`/`inv_vp_cur` with no jitter term (un-jittered VPs), sky/distant uses the far plane, velocity path has no depth fallback. History is clamped to the 3×3 current min/max box inside `mean ± clamp_gamma·sigma`. Tested: static 16-frame convergence 0.02 DN, pan ghost 1.50 DN mean at 0.1°/frame, hard-cut reset 0.0 DN, byte-identical determinism; bench 0.050 ms GPU at 1280×880.
- **Variable-rate rasterization (v0.24.0):** opt-in, off by default (`set_rate_map(None)` early-returns to the exact full-rate pass). `RateMap` supports layers 1–2 (4 unsupported on M4); quality samples are piecewise linear per axis on the device's **32×32 physical granularity** (rounded up towards higher quality, never > 1:1). Classic `MTLRenderPassDescriptor` has **no `rasterizationRateMapLayer` field in this SDK**, so the pass always uses **layer 0**; `set_rate_map` accepts only the map, and `info`/`size`/mapping accept any valid layer, but layer 1 cannot be selected for rendering here. On M4 a 2-layer map's layer-1 horizontal rate shrinks width (1280 → 656 at 0.5) while its vertical rate did **not** shrink physical height (reported 880 for constant 0.5; single-layer 0.5 → 656×448) — a device quirk reported verbatim by `RateMap.info` (KI-94). The attached map applies to every target `begin_frame` in the context until detached; the target must be the layer-0 physical size (`.BadInput` otherwise) and depth shares that size. `RenderTarget.w/h` (and camera aspect uniforms built from them) are physical while logical screen coordinates are the map's `screenSize`; interpolation stays in screen space (parity: max 1 DN, mean 0.09 DN over 177,800 physical px). No MSAA+VRS test, no shader-side parameter-buffer sampling, no per-primitive `render_target_layer_index` selection.
- **Mesh/object shaders (v0.23.0):** one built-in generator trio only —
  `g3d_mesh_obj` / `g3d_mesh_main` / `g3d_mesh_fs` with a fixed 4-float
  payload (`float4 cell`) and 1 object thread + 4 mesh threads per mesh
  threadgroup; each meshlet is **one quad** (4 verts / 2 tris). The
  `object_fn`/`mesh_fn`/`fragment_fn` names select functions in the
  context's separate mesh MSL module (base + built-in trio; there is no
  custom mesh MSL upload and no way to add functions), so unknown names fail
  `.Pipeline`. `payload_floats` other than 4 passes validation but the
  built-in payload layout is 4 floats (a larger value only inflates
  `payloadMemoryLength`). No instancing, wind, velocity MRT, bindless table
  or depth-only target path on mesh draws (those draw flags are ignored /
  rejected; shading is the standard lit-mesh fragment path including shadow,
  AO, env, cutout flags). `MeshOpts.model`/`normal_mat` transform the
  generated vertices. Bench: 1024 one-quad meshlets 20.4 ms vs classic 0.37
  ms — per-threadgroup launch overhead dominates; cluster larger meshlets
  before using mesh shaders for throughput (KI-92).
- **RT alpha-cutout intersection functions (v0.23.0):** opt-in via
  `RtMaterialOpts.intersection_functions` and per-part
  `RtMaterial.alpha_cut_per_mille > 0`; with the option off, or with no part
  above 0, the exact v0.18/v0.22 trace path runs (byte-identical). The
  cutout source is the material texture's **alpha** channel resampled into
  the material slice (the slice copy now preserves RGBA; hit shading still
  reads RGB only) — there is no separate cutout texture, and a part with no
  material texture never culls. Only mesh/planar/flat UVs as in the hit
  shader; threshold is per-part (`rt_material_valid` rejects > 1000), the
  sampled alpha is linear (sRGB alpha is linear) and clamped by the linear
  clamp sampler; slice resampling blurs the mask at 256²/512² (as with
  albedo). One triangle intersection function per material-table layout
  (`g3d_rt_isect` for 256² array, `g3d_rt_isect_bl` for 512² per-slice
  argument buffer); all geometries use function-table index 0 (no per-part
  function; no instancing tag / TLAS); the function reads the material table
  through an argument buffer at `buffer(3)` because
  `MTLIntersectionFunctionTable` has no `setTexture`/`setSampler`. The IF MSL
  module is a separate lazily compiled RT library (not warmed by
  `rt_warm_begin`, not cached by the binary archive); the IF trace pipelines
  join the archive when enabled. Function table + cutout argument buffer are
  cached per scene and rebuilt on format/mode change. Reflected (`Reflect`)
  mode uses the same IF path on both rays. Measured +11% (256², 0.296 vs
  0.266 ms) / +18% (512², 0.316 vs 0.267 ms) per 320×220 trace with 512 of
  1024 rays culled (KI-93).
- **M4 / TBDR note (v0.23.0 probe, scratch `TBDR_PROBE.md`):** memoryless
  storage works for 1×/4× colour and depth attachments (`allocatedSize` 0;
  4× MSAA colour + memoryless depth resolved to a 1× target with correct
  pixels; `MultisampleResolve`/`DontCare` only — a memoryless target cannot
  be stored). Tile render pipelines run only with
  `threadgroupSizeMatchesTileSize = YES` and `maxTotalThreadsPerThreadgroup
  ≥ tile pixels` (1024 on the observed 32×32 tile); smaller dispatches are
  silent no-ops. Tile fragments can read + rewrite the tile colour through
  `[[color(0)]]` (same framebuffer-fetch path as normal fragments), and
  raster order groups compile and run. Explicit `[[imageblock_data]]` structs
  (fields require `[[raster_order_group(n)]]`) compile, size as
  `16 + 16·N` B per sample (`imageblockMemoryLengthForDimensions = px ×
  sampleLength`), and run, but in the probed syntax are not aliased to the
  colour attachment. Programmable 4× sample positions work with memoryless
  depth (changed 1024 edge pixels). Budget for v0.25's on-chip G-buffer:
  ~32 B/px per 32 KB tile-memory limit (fits one float4 + overhead), so plan
  around `[[color(0)]]` fetch + memoryless attachments rather than one big
  imageblock. VRS: maps compile with 1–2 layers (4 unsupported), 32×32
  granularity, 1280×880 centre-1.0/edge-0.5 → 994×696; custom 4× sample
  positions changed coverage (1024 differing edge pixels) but no visual
  reference was validated; programmable blending equals plain `[[color(0)]]`
  fetch. Depth-resolve probe returned 1.0 where 0.875 was expected (also with
  private depth — unresolved, not used); threadgroup memory writes beyond the
  reported `maxThreadgroupMemoryLength` (32 KB) completed `status=4` without
  validation (not relied on). **v0.28.0 A8 — Metal 4 render path, timings, threading &
  pacing audit (executed on M4, macOS 27.2.1):** *MTL4 render encoding works*: a
  library compiled with the MTL4 compiler (`MTLLanguageVersion4_0`, `MTLMathModeSafe`)
  builds a `MTL4RenderPipelineDescriptor` PSO; `MTL4RenderPassDescriptor` (colour
  attachment, clear/store, `renderTargetWidth/Height`, `defaultRasterSampleCount` 1)
  drives an `MTL4RenderCommandEncoder` (`setRenderPipelineState`,
  `setViewport`, `setCullMode`, `setFrontFacingWinding`, `setArgumentTable:atStages:`
  — note the render encoder takes a `MTLRenderStages` mask, unlike the compute
  encoder's `setArgumentTable:` — `drawPrimitives:MTLPrimitiveTypeTriangle`). Argument
  table bindings verified: buffer 0 `setAddress` (shared uniform `MTLBuffer`, CPU
  memcpy, no blit), texture 0 `setTexture:atIndex:` with the `MTLResourceID` returned
  by `MTLTextureViewPool setTextureView:atIndex:` (the v0.22 view-pool mechanism),
  sampler 0 `setSamplerState:atIndex:` with `MTLSamplerState.gpuResourceID`. The MTL4
  gradient render matched a classic `CustomShader` compiled from the same MSL string
  **byte-identically** (64×48, maxdiff 0). *Timings*: `MTL4CommitOptions
  addFeedbackHandler:` delivers `GPUEndTime − GPUStartTime` (sync with a semaphore);
  `MTL4CounterHeap` of type timestamp (entry 8 B, 17 entries) written with
  `MTL4CommandBuffer writeTimestampIntoHeap:atIndex:` at command-buffer boundaries
  (start + after each encoder), resolved with `resolveCounterRange:` after the wait;
  timestamp frequency `device.queryTimestampFrequency` = 24,000,000 Hz. Measured:
  heap span == sum of consecutive pass spans (0.48 vs 0.48 ms), feedback total ≥ sum
  (0.49 vs 0.48; 0.32 vs 0.31), 5 repeats non-zero, 16-pass cap commit 1.39 ms.
  *Threading & parallel-encode opportunities (not wired; single-threaded per context
  stays the contract):* (i) record each pass in its own `MTL4CommandBuffer` with its
  own `MTL4CommandAllocator` on separate threads, then `commit:count:N options:` in
  order (ordering is meaningful; an `MTL4RenderPassDescriptor` + `MTL4RenderCommandEncoder`
  pair can suspend/resume across command buffers via
  `MTL4RenderEncoderOptionSuspending/Resuming`, which pairs with MetalFX); (ii) the
  `MTL4Compiler` async task API (`newLibraryWithDescriptor:completionHandler:` /
  `MTL4CompilerTask` for libraries, compute/render PSOs and ML pipeline states) to
  move cold compiles off the frame (`rt_warm_begin` still uses the classic completion
  handler); (iii) `MTL4PipelineDataSetSerializer` / MTL4 binary function linking and
  archives to cut launch stalls (classic `MTLBinaryArchive` archive holds render PSOs
  only; the MTL4 compiler does not consume it yet); (iv) `MTL4CommandBufferOptions.logState`
  (`makeLogState`) for shader logging. Measured CPU cost at 640×480 (load 2.65):
  classic `begin_frame`+`draw_custom_fullscreen` 0.009 ms vs MTL4 `begin`+`render_gradient`+`end`
  0.011 ms; commit+wait 0.253 vs 0.271 ms — no CPU win claimed; the MTL4 path is the
  substrate for argument tables, residency and feedback timings. *Pacing*: the panel
  is 60 Hz (30/33 ms gates unchanged); `CAMetalDisplayLink` creates on a headless
  `CAMetalLayer` (paused, `preferredFrameRateRange` 30–120/60, `maximumDrawableCount`
  3, `displaySyncEnabled` true, `framebufferOnly` true, `preferredFrameLatency`
  readable). `presentedTime`/`targetTimestamp` exist only on a live
  `CAMetalDisplayLinkUpdate` driven by a run loop + delegate, so they are API-only
  here (pkg/ui owns the presented drawable). *Shared vs private policy*: the MTL4
  uniform block is a persistent Shared buffer (`setAddress`, no blit) and the tensor
  wrapper uses MTLTensor Shared storage — consistent with the v0.27 storage audit;
  no MTL4 private buffers or heap-backed MTL4 resources are created yet. DisplayLink
  test status: creation/info/pause/rate/typed errors covered headless; no update
  callbacks are delivered (never scheduled). Details/KI: KI-99.

- **Bindless (v0.22.0):** argument-buffer/table path is **albedo only** (the
  separate `g3d_mesh_bindless_fs` module still takes the fixed texture/sampler
  slots for emissive, shadow, AO, normal, ORM, env, detail, probe and planar;
  the bound slot's sampler also serves the fixed emissive map in this path).
  Capacity is fixed at `init` time (1–64, one table per context) and cannot be
  resized without re-initializing (which resets all slots to white); the table
  is not combined with the velocity MRT (draws with both take the velocity
  pipeline and sample the fixed albedo), `CustomShader` is unaffected, and
  `useResource` for the table's textures runs once per table epoch per frame
  (changing a slot bumps the epoch; textures retained by the context until
  replaced/cleared). The bindless draw path measured slightly slower than the
  fixed-slot path at 256 draws in this build (6.18 vs 5.60 ms, within host
  noise — no win claimed). The tier-2 path requires Metal argument-buffer
  tier 2 (`UnsupportedFormat` on tier-1 devices; none supported here).
- **MTLTextureViewPool (v0.22.0):** macOS 26+ / `MTLGPUFamilyMetal4` only
  (`UnsupportedFormat` otherwise); the pool holds up to 4096 texture views and
  is **not yet consumed by classic draws** — `view_pool_set` returns the opaque
  `MTLResourceID` for the upcoming MTL4 argument-table work (A8). No view pool
  info on the base ID; pool lifetime is the context (not freeable early), one
  pool per context (re-init replaces it).
- **512² RT material slices (v0.22.0):** 512² slices only via
  `rt_scene_hits_opts(..., RtMaterialOpts.hi_res())` or a custom opts with
  `slice_px = 512`; `slice_px` is only 256 or 512 (no arbitrary sizes), the
  slice count is capped at `max_slices` (default 64 even for 512²; at 512² that
  is **64 MiB**, the documented cap — `max_bytes` default stays 16 MiB so a
  512² opts needs `hi_res()` or a raised budget, hard ceiling 256 MiB). The
  512² path allocates one private 1 MiB texture per textured part and an
  argument buffer with 64 texture slots (only `textured` bound); tracing adds
  a fragment-buffer bind + per-slice `useResource`. It measured ~25% slower per
  ray than the 256² array at 320×220 (0.079 vs 0.063 ms, 0.90 M vs 1.12 M
  rays/ms, loaded) — a memory/fidelity trade, not a speed win. `RtScene` does
  not publicly report its slice resolution; use `material_bytes / slices` or
  the opts you passed. No mipmaps/anisotropy on slices (same as 256²), max 64
  slices covers 64 textured parts (same cap), 512² slices are not compatible
  with the `rt_warm_begin` PSO cache (the bindless trace PSO builds lazily on
  first trace; it still joins the binary archive when enabled).
- **MetalFX (v0.21.0):** only the classic `MTLFXSpatialScaler` and
  `MTLFXTemporalScaler` (no `MTL4FX` variants, frame interpolator or temporal
  denoised scaler). No reactive mask input (`reactiveMaskTexture` stays nil),
  no exposure texture / auto exposure (`pre_exposure` fixed), no output colour
  offset, no dynamic content properties (the scale is fixed per scaler object,
  cached per dimensions/formats/processing). Spatial requires matching
  input/output colour formats (`Srgba8`↔`Srgba8` or `Rgba16f`↔`Rgba16f`;
  linear processing mode only on linear formats) and scale 1.0–2.0; temporal
  requires an `Rgba16f` colour target with `depth_readable = true` (depth is
  taken from that target — no separate depth target, MSAA targets, or
  `depth_only` target), a same-size velocity target for motion (`motion` may be
  `color` itself), scale 1.0–3.0, and inputs/outputs with no open frame. MetalFX
  performs its own internal jitter handling via the `jitterOffsetX/Y` you pass —
  it does not jitter the rendered colour texture, so the caller must render
  with the same jitter (there is no automatic link to `TaaCam`). The colour
  target's depth must be a 1× `Depth32Float` written in the same frame as the
  colour; velocity must be the v0.19 `RG16F` per-vertex velocity (no
  per-object CPU motion in either the velocity buffer or the scaler). Output is
  read back only after the scaler's `commit+wait`; inside a `FrameBatch` the
  call encodes into the open buffer and returns 0 ms. Scaler objects are cached
  per context configuration and never evicted; the run calls use their own
  command buffer when no batch is open, so they serialise (not overlap) with
  surrounding frames.
- **Binary archive (v0.20.0):** caches **render pipeline states** only — not
  compute/mesh pipelines, not the base/velocity/RT MSL libraries (those are
  compiled from source per context; macOS's system shader cache makes repeat
  source compiles fast across processes on this machine, so the archive's
  measured win is pipeline setup, not library compile) and not custom-shader
  pipelines (`CustomShader` builds its PSO from a runtime library and bypasses
  the archive). `archive_entries` counts successful add calls (duplicates after
  an archive hit still count); a corrupt archive prints one stderr line and
  falls back to a fresh archive — `archive_bytes` is then 0 until saved. The
  archive is not validated against one specific device/OS: Metal ignores
  incompatible entries and recompiles them. Saving requires the parent directory
  to exist. `G3D_SHADER_CACHE_DIR` auto-save is best-effort (a write failure at
  drop is logged to stderr, not returned). `archive_enable` is one archive per
  context (calling it a second time is a no-op).
- **Async RT prewarm (v0.20.0):** warms the one separate RT library and its
  three PSOs (slice copy + trace `Srgba8`/`Rgba16f`); it does not warm the base
  or velocity module or any `CustomShader`. `rt_warm_begin` still uses classic
  `newLibraryWithSource:completionHandler:` (not the MTL4 compiler task API);
  while a warm is in flight a synchronous RT call blocks until it finishes.
  Once failed, a later `rt_warm_begin` retries; `rt_msl_compile_ms` reports the
  async library compile time after it completes. GPU timings remain
  `MTLCommandBuffer.GPUStartTime`-based — `MTL4CommitFeedback` is deferred to
  the MTL4 encoder work.
- **Velocity MRT (v0.19.0):** per-vertex screen-space velocity only — the
  previous world position uses the previous **un-jittered** camera VP and the
  previous wind time; there is no per-object CPU motion channel, so a moving
  model/instance matrix, a spin whose `theta_scale_rad` changed between frames
  (points/sprites), or shadowed motion from another pass is not represented.
  Points/cyl-spin velocity is camera reprojection of the current spun position
  (spin frozen between frames), and the sprite corner offset never contributes.
  Velocity is written in UV units into one `RG16F` attachment (no 32-bit, no
  alpha mask, no reactive mask); the attachment is cleared to 0 each frame and
  only velocity PSOs write it, so `set_velocity(..., on = false)` leaves it 0.
  `depth_only` + `velocity` is `.BadInput`; `readback_velocity` is a CPU
  half-float decode of a full blit. Velocity is skipped on env-face/QA capture
  frames only if the caller disables it (no automatic guard). Extra flag bit
  32768 is the planar hook, not a velocity flag.
- **TAA v3 (v0.19.0):** a plumbing resolve, not a quality default — 16-tap
  Catmull-Rom or a 5-tap cross, 3×3 min/max + `mean ± γ·σ` clip, `cur_w =
  clamp(1 - blend_max, blend_min, 1)`; no motion-vector dilation, no reactive
  mask, no YCoCg, no mip bias application (lod_bias is stored/validated only),
  no multi-frame reprojection refinement. History is half-float `RGBA16F`
  (Apple truncates toward zero — KI-21), owned by the post chain (not the
  retire queue), reset on `reset`/`frame_index == 0`/size change; silhouette
  pixels can mix background through the Catmull history at a hard geometry edge.
  The depth sky fallback needs `hdr.depth_readable` (otherwise velocity-only).
  Display-only sharpen is a separate pass over `Srgba8` (`amount 0` exact copy)
  and is never fed back into history. Cost and quality gates live in 0AA3b; do
  not enable it by default here.
- **Planar reflection (v0.19.0; gated + mirror helpers v0.33.0; mirror math fixed v0.35.0):** a *hook* — gpu3d samples a caller-bound
  mirrored-scene texture at the fragment's **screen UV** with a Schlick Fresnel
  weight, so it is correct only for a flat mirror plane roughly facing the
  camera; there is no reflection-matrix ray, no parallax, no roughness blur, no
  occlusion, no refraction and no per-plane selection. With
  `plane = .Some` (v0.33.0) a per-fragment plane/normal gate replaces the env
  term; one plane binding is context-wide (one active plane per draw batch) and
  the sky can only appear if the caller renders the dome into the mirror. The
  caller must render the mirrored scene itself (`Camera.mirrored(cam, plane)`
  and/or `oblique_clip(proj, plane)`), call `set_reflect_pass(true)` around the
  mirror draws and keep `tex` alive while bound. **v0.35.0** fixes that mirror
  camera: `oblique_clip` keeps the half-space away from the view-space eye
  (the reflected world for a mirrored view) and scales its row by the far-corner
  maximum so `z_ndc ∈ [0, 1]` over the whole visible range, and `plane_in_view`
  puts the view-space eye on the clipped side (kept half-space positive).
  `vp_mirror` is stored for inspection only (the shader samples screen UV).
  Strength rides `probe_pad0.x` (0 when unbound); the gate plane/ε ride
  `probe_pad2` / `probe_pad0.w` / `probe_pad1.w`, so the pure uniform packer is
  unchanged (KI-85 / KI-114 / KI-119).
- **FrameBatch (v0.16.0):** while a batch is open all passes of a frame share
  ONE `MTLCommandBuffer` (one commit + one `waitUntilCompleted` in
  `FrameBatch.end`); per-pass GPU ms come from up to `G3D_MAX_SPANS = 64`
  encoder spans sampled at stage boundaries (one end-of-fragment sample per
  pass, previous end reused as start; additive); spans beyond 64 are untimed,
  and without stage-boundary counter sampling only `total_ms`/`wait_ms` are
  filled. Readbacks (`readback_rgba8`/`readback_depth_f32`/`readback_png`),
  `EnvCapture.step` and `present_to_window` fail `.FrameState` while a batch is
  open (close or `abort` first); `RenderTarget.gpu_ms_last()` is 0.0 for a
  frame ended inside a batch. `PassTimings` is per encoder, not per draw
  (AO = 3 encoders, SSR = 2, post = up to 11). No async multi-buffered frames
  (one batch is committed and waited before the next begins).
- **Probes (v0.16.0):** one context-wide 64×64 RGBA16F L1 SH atlas
  (`PROBE_ATLAS_BYTES` 32 KiB) sampled by the lit-mesh fragment shader only
  (not shadows/AO depth/points/quads/custom shaders); 16×16×4 grid, hardware
  bilinear in xz inside a 16×16 band, nearest vertical level; band-0 alpha is
  the only validity channel; ratio modulation clamps to `0.30..1.70` and is a
  no-op for `w = 0`; the atlas must stay alive while bound; baking and
  footprint invalidation are caller-side; default off (`MeshOpts.probes`).
- **RT (v0.16.0):** `RtScene` is capability only — one static multi-geometry
  primitive BLAS over existing mesh buffers (identity models only, no TLAS /
  instances), refit for unchanged topology only, no `rt_reflect` / `RtPass`
  AO / GI / soft shadows / inline ray tracing in any shader in v0.16.0
  (deferred to Wave 14); rays/hits stats are 0 placeholders. The RT MSL is a
  separate lazily compiled library (not in the shared module); devices without
  `supportsRaytracing` get `.UnsupportedFormat`; keep parts ≤ ~200k tris
  (~95 B/tri, 0R budget).
- **Alpha-from-ORM (v0.16.0):** `MeshOpts.alpha_from_orm` changes only the
  main lit-mesh fragment discard channel (ORM alpha instead of albedo alpha);
  shadow and AO depth passes still test albedo alpha; cutoff/A2C rules
  unchanged.
- Targets: each side ≤ `MAX_TARGET_DIM` (16,384) and `w*h` ≤
  `MAX_TARGET_PIXELS` (67,108,864 ≈ 256 MiB RGBA8). Textures share the same
  limits. Point clouds ≤ `MAX_POINTS` (20,000,000). Mesh indices are `u32`.
- One render pass per frame (clear colour + depth, then draws, store; 4× MSAA
  resolves colour and readable depth at end of pass) plus an optional separate
  depth-only shadow pass (`ShadowMap.begin/end`, its own command buffer) and a
  post-process command buffer (`PostChain.process`). No compute,
  no instanced mesh draws (the point cloud is the only instanced path), no
  arbitrary vertex/fragment shader pair (CustomShader is fullscreen-only,
  vertex-id triangle, no buffers/textures), no render-to-texture sampling of
  one target inside another, no MSAA sample-count control beyond 1×/4× (and
  4× is `Rgba16f` only).
- Sampler: linear min/mag without mips for `MipMode.None` textures (clamp-to-edge
  by default, repeat-addressed when uploaded with `texture_wrapped` or
  `TextureOpts.wrap`), or trilinear with `maxAnisotropy` 1/4/8 for textures
  uploaded with `.Linear` / `.Aniso4` / `.Aniso8` (clamp or repeat per
  `wrap`). One sampler per draw at `sampler(0)` is shared by albedo + emissive
  maps (albedo's mip mode wins, else emissive's); textured quads always sample
  with the linear clamp sampler and ignore mip levels; shadow/AO depth passes
  sample a mipmapped albedo with its mip sampler. Mip chains are GPU-generated
  at upload (`+≈33 %` memory, synchronous blit); no manual mip data, no
  compressed formats, no texture readback/update. Textures are 2D
  `RGBA8Unorm`/`RGBA8Unorm_sRGB`, uploaded once; no render-to-texture other
  than the target itself (a target cannot be sampled by a mesh/quad).
- `Rgba16f` targets cannot be read back or presented directly (v0.7.0:
  `PostChain.process` converts one into an `Srgba8` target that can; direct
  `readback_rgba8`/`present_to_window` on the HDR target is still
  `.UnsupportedFormat`).
- `draw_mesh` has one directional sun (Lambert) + ambient + optional hemisphere
  ambient (`MeshOpts.hemi`, v0.5) + additive emissive + per-mesh linear tint +
  optional smoothstep aerial fog (post-light v0.4 default, or pre-light
  `Fog.new_pre_light` v0.5); no specular/normal maps/point lights/exp2 fog.
  Shadow mapping (v0.6.0, extended v0.7.0) is one orthographic directional
  depth map, fixed 3×3 nearest-texel PCF (`Pcf.Normal`, 9 manual comparisons,
  10 shadow levels) or a 5×5 rotated-tap PCF (`Pcf.Wide`, 25 taps, 26 levels);
  no rotated disc/PCSS/soft-area lights, `Depth32Float` ≤ 4096² per map, any
  number of shadow maps per context (one bound per target), constant bias +
  normal offset + a linear slope-scaled bias term (no derivative-based
  per-pixel slope bias, no cascade/atlas), and it scales only the sun term of
  lit meshes (points and textured quads never shadow or receive). Shadow maps are
  written by `ShadowMap.*` and sampled by main-pass `draw_mesh`; a target
  cannot sample a target.
  `emissive_map` is a plain RGB map scaled by `emissive_strength`, not a mask.
  Fog exists only on the lit-mesh pipeline: screen-space textured quads have no
  view-space position (no fog parameter).
- Post (v0.7.0) is one fixed UnrealBloom + exposure + three-r160 ACES chain
  (`PostChain`): 5 mip levels, fixed smoothWidth 0.01, no custom bloom kernels,
  no DOF/lens flare/volumetric/temporal AA, no HDR display output (output
  is 8-bit sRGB). `HaloDilate` alpha is a fixed formula (`k = 1.0`). SSR is a
  separate optional scene-post pass (`SsrPass.compute` + `PostChain.process_ssr`,
  v0.14.0) added before exposure/ACES, not part of the bloom filter.
- Ambient occlusion (v0.8.0) is one fixed screen-space AO pass on the lit-mesh
  pipeline: the depth pre-pass (`draw_mesh_depth`) must list every forward mesh
  that writes depth; `AoPass.compute` needs `depth_readable = true` and a
  completed prepass frame (depth read as `Depth32Float`, 1× stored / 4×
  resolved); half-res `ceil(w/2) × ceil(h/2)` AO (RGBA16Float raw/blur plus a
  full-res RGBA16Float apply) with 1..=16 cosine-weighted Hammersley samples,
  IGN rotation, depth-derived normals (+ optional edge guard), hard radius
  cutoff + 0.8·r fade, 4×4 bilateral blur (σ 0.05 m, centre fallback) and
  background → AO 1. `MeshOpts.ao = true` scales only the `ambient +
  hemisphere` terms in `g3d_mesh_fs` — the sun, shadow visibility and emissive
  terms are never affected. No G-buffer normals (thin-geometry halos remain,
  KI-27), no bent normals/specular occlusion, no AO on `CustomShader`
  fullscreen output, textured quads or point sprites, linear (not bilateral)
  upsample with the full-res background guard, one `AoPass` per target size,
  and `strength` is snapshotted at `compute`.
- `CustomShader` (v0.7.0) compiles MSL at runtime from a string with fixed
  entry point names `vertex_main`/`fragment_main`, a fullscreen triangle only
  (no vertex buffers/attributes, no textures/samplers, no MRT/depth access),
  one `float4` uniform block ≤ 128 floats at fragment buffer 0, no depth
  test/write and no blending; geometry shading stays on the mesh/point/quad
  pipelines. Compile is ~39 ms cold / ~0.2–1.1 ms warm per shader (compile
  once per context, never per frame).
- `draw_points` has no per-point texture and no per-point softness: v0.2 round
  soft sprites use the fixed radial falloff
  `1 - smoothstep(0.55, 1.0, r)` (corners discarded at `r > 1`), and there is
  no fade-by-distance; `attenuate` is a single `ref_dist` factor. Additive
  points accumulate alpha with factor one (opaque clears keep alpha 1).
- Point motion (v0.9.0) is one per-draw `model: geom.Mat4` plus one optional
  `cyl_spin: Option<CylSpin>` per cloud: the spin's rotation plane is the
  cloud's local **XZ** plane with `y` as height (no arbitrary axis, no
  per-point spin parameters, no per-point model), `cyl_spin` applies to local
  coordinates **before** `model`, and both are evaluated in f32 in the vertex
  shader (fast-math MSL; CPU mirror `cyl_spin_*` matches the formula within
  ±1 LSB pixels, not bit-exact). `theta_scale_rad` is unclamped (no angle
  wrap). `PointOpts` gained two fields (v0.9.0) — struct-literal consumers
  must add them (`PointOpts.default()` callers are unaffected).
- The per-point alpha composited is `colors[3]`; `point_cloud`'s `alphas` array
  is length-validated only and its values are ignored (see the Alpha contract).
- `draw_textured_quad` is a single quad per call; `Screen` is src*(1-dst)+dst
  on RGB with alpha over; no destination-alpha blending mode.
- **Cutout/double-sided material (v0.10.0)** is a binary alpha test (hard
  `discard_fragment` at one `alpha_cutoff` per draw) on the lit-mesh pipeline
  and its shadow/AO depth stages only: no SSAA; **v0.11.0 adds mipmapped
  textures (alpha-test mask smoothed by trilinear/anisotropic filtering) and
  `alpha_to_coverage` on 4× MSAA targets** (distant/minified cutout cards
  still alias without SSAA; A2C is limited to 4 samples, only on the lit-mesh
  pipeline, and shadow/AO depth passes keep the binary cutoff — KI-35/40). No
  per-texel soft edges/opacity blending unless `blend_alpha` is also set (which
  keeps the cutout discard and then straight-alpha blends surviving fragments);
  `double_sided` flips the shading normal on back faces (no separate back-face
  material/transmission) and disables culling in the main, shadow and AO depth
  draws; `alpha_test` samples only the albedo texture (not emissive maps) and
  compares raw straight linear alpha (independent of `MeshOpts.alpha` and
  `tint`); shadow/AO passes ignore `MeshOpts.alpha`. Cutout meshes are not
  supported by `CustomShader` (fullscreen only), `draw_textured_quad`, or
  `draw_points`. Cutout shadows and AO pre-pass use the same geometric
  resolution as the pass (shadow map texels / half-res AO), so sub-texel leaf
  detail is only as fine as the map; shadow depth and AO are sampled with the
  same repeat/clamp sampler choice as the forward albedo.
- **Texture quality (v0.11.0):** mip chains are GPU-generated on upload only
  (`MipMode.Linear/Aniso4/Aniso8`; `texture`/`texture_wrapped` remain
  `MipMode.None`) and cost `≈ +33 %` texture memory plus one synchronous blit
  per upload; sampling is trilinear + `maxAnisotropy` 1/4/8, capped at 8× by
  gpu3d's modes; one sampler at `sampler(0)` is shared by albedo + emissive
  maps (albedo's mip mode wins); quads ignore mip levels; no manual mip data,
  texture readback, texture update, or compressed/16-bit texture formats; no
  sRGB-correct per-level prefilter control beyond Metal's
  `generateMipmapsForTexture` (dilate atlas padding; KI-39).
  **Alpha-to-coverage** (`MeshOpts.alpha_to_coverage`) only works on 4× MSAA
  `Rgba16f` targets (Apple GPU here supports 4×; gpu3d exposes no other sample
  count), is sample-count limited to 4 samples with no supersampling, no
  temporal AA, no 8×/16× MSAA; on 1× targets it degrades to the
  `alpha_test`/`alpha_cutoff` cutoff; `alpha_test` discard is suppressed while
  A2C is active; shadow and AO depth passes always keep the binary cutoff;
  A2C only exists on the lit-mesh pipeline (not `CustomShader`, quads, or
  points). `MeshOpts` gained `alpha_to_coverage` and `Texture` gained
  `mip_levels`/`mip_mode` — struct-literal consumers must add them (defaults
  keep v0.1–v0.10 output byte-identical; KI-38..KI-41).
- **Material v2 and instancing (v0.12.0):** sky environment is an analytic
  gradient (zenith/horizon/ground bands + soft sun lobe) — **no cubemap, SSR,
  planar reflection, analytic occlusion or light bounce**; glass is reflection
  only, no refraction/transmission. Translucency is a wrap-diffuse + back-lit
  albedo transmission approximation (no real thin-surface scattering, no
  thickness, shadowed by the single shadow map; foliage self-shadowing can
  suppress back-light — disable `receive_shadow` on cards when authoring a
  backlit hero look). Instanced normal transform uses a per-instance
  inverse-transpose cofactor (non-uniform scale supported; mirrored/negative-
  determinant instances are allowed by validation but flip winding and should
  be avoided or paired with `cull_back = false`). Instanced shadow depth pass
  applies cast shadows per instance with cutout/`uv_flip`; instanced AO depth
  pre-pass exists and must be called explicitly (`draw_mesh_depth_instanced`)
  to match instanced forward geometry. `MeshOpts` gained seven fields and
  `mesh_uniform_floats`/`MESH_UNIFORM_FLOATS` changed (124 → 152) — struct-
  literal consumers and direct `mesh_uniform_floats` callers must update
  (`MeshOpts.default()` is unaffected; defaults are byte-identical to v0.11).
  Normal maps use the Mikkelsen derivative frame with a fixed handedness
  (`+Z` face, v-down UVs → `T = -X`, `B = +Y`); one normal sampler at
  `sampler(3)`; normal maps only on the lit-mesh pipeline (ignored by shadow/
  AO depth passes). `alpha_to_coverage` and cutout still interact as v0.11.
  Instance tint is multiplied into albedo before lighting; depth passes ignore
  tint and material v2.
- **Material v3 and contact AO (v0.13.0):** ORM is a linear RGBA8 map sampled in
  mesh UV (R AO ambient+hemi only, G roughness multiplier, B metalness add, A
  spare; neutral identity `(255,255,0)`); **no interior mapping / window
  parallax** (spike 0b NO-GO; slot 8 stays reserved; app mask fallback). **AO
  is density-limited for tiny mesh detail (KI-27)** — add a 512² detail-normal
  tile via `normal_texture` + `normal_strength` for façade/terrain micro
  detail. Face-set env is a two-texture 3×2 atlas pair (sharp + box-blurred
  rough at `face_px/8`), face selection by dominant reflection axis (no
  cross-face filtering/edge blending, no prefiltered GGX roughness levels, no
  refraction/occlusion/bounce; roughness linearly blends sharp→rough); the
  capture helper renders the analytic dome only (not the scene), 6×`face_px`
  Srgba8 readbacks + upload (~2.8–3.4 ms wall at 128² dome-only, 5–8 ms with
  app ground/horizon — spread 1 face/frame in the app). Detail overlay is a
  scalar-luminance modulation ±`detail_strength` (after tint/inst_tint;
  world-UV uses world x,z only — vertical faces should use mesh UV), no colour
  detail; **v0.13.1** adds an optional normal-perturbation mode
  (`detail_normal = true`) that decodes slot-9 RGB as a tangent-space normal
  and blends its xy slope by `detail_strength` into the derivative-frame
  shading normal (albedo luma is then not modulated; no parallax/height,
  tangent-space perturb only, one perturb per fragment, no normal output in
  the shadow/AO depth passes). Aerial perspective is per-fragment post-light
  in-scatter in `g3d_mesh_fs` only (no points/quads/custom shaders, no
  volumetric/crepuscular rays/sky occlusion; `strength=0`/`density=0` is
  byte-identical). Wind is vertex-stage sway with `bend = (y/height)²` and a
  single context `set_time`; normals are not rotated, no branch/twist, phase
  comes from the model/instance world translation hash only (constant per
  mesh; no seed override), and shadow/AO depth passes follow only when drawn
  with the same `opts.wind` and context time. Backlight floor raises only the
  shadowed translucency transmission (`max(sun_vis, floor)`), unshadowed
  fragments unchanged. `Ao.full_res` contact shadows double the AO raw/blur
  textures (~+13.5 MB RGBA16F at 1280×880), multiply sun diffuse, sun specular
  and back-lit transmission by the AO factor (ambient/hemi scaled as before),
  and cost ~0.64–0.85 ms GPU full pass / +0.42–0.64 ms delta at 12 samples in
  the 1280×880 crease bench (day-only recommendation; the toggle reallocates
  the pass textures). Texture/sampler budget: slots 0–9, samplers 0–7 (8 of
  Metal's 16) — slot 8 reserved, sampler 6 unused; all slots bound per draw
  (white 1×1 stand-ins when unset). `MeshOpts` +8 fields (v0.13.0) + `detail_normal` (v0.13.1), `Ao` +`full_res`,
  `MESH_UNIFORM_FLOATS` 152 → 160, `mesh_uniform_floats` +`time_s`; struct-
  literal consumers and direct callers must update (`MeshOpts.default()`
  unaffected; defaults byte-identical to v0.12.0). All limits are chronicled in
  KI-46..KI-53. **v0.13.1 detail-normal limits (KI-53):** tangent-space
  perturb only (no parallax/height/displacement, no self-shadowing of the
  perturbed normal by the shadow map normal-term beyond the existing bias);
  the derivative cotangent frame is degenerate/soft at extreme minification or
  sub-pixel view width (same KI as normal maps); `detail_normal` mode does not
  apply the luma overlay and has no separate colour contribution; works only
  in `g3d_mesh_fs` (not points/quads/CustomShader or depth passes); facade
  wall mesh UVs are bay/floor-tiled (`wall_fit`), so pick `detail_scale`
  from `floor_h` when square brick courses matter (see the v0.13.1 recipe
  above).
- **v0.14.0 limits (KI-54..KI-60):** SSR is **half-res** (`ceil(w/2) ×
  ceil(h/2)` raw + blur, 4.30 MiB at 1280×880), so reflections smear/block at
  near-mirror edges; reflections include only **on-screen** geometry (a ray
  miss falls back to the env face-set / analytic gradient "miss colour" —
  correct by construction, no offscreen/behind-camera reflection); normals are
  depth-derived (guarded ±`max(0.10, 0.02·|z|)`) and can distort at silhouette
  edges/thin frames; requires an `Rgba16f` target with `depth_readable = true`
  and a completed frame; SSR weight is dielectric Fresnel × `env_reflect`, so
  `env_reflect ≈ 2.4` yields only ~5 DN — glass needs ~6–8 or metallic F0; the
  mesh shader packs 5-bit Fresnel weight + 5-bit roughness into the scene
  target alpha (`1 + (qw·32 + qr)/1024`) for SSR-flagged pixels and
  `process_ssr` clamps composite alpha to 1, so `SceneAlpha` output alpha is 1
  when SSR is on (do not mix SSR-flagged draws with SceneAlpha compositing);
  `PostChain.process` remains byte-identical when SSR is unused. **Detail
  layer B** is tangent-normal XY only (masked by ORM alpha when bound; shares
  the ORM-A channel with leaf transmission, KI-56); **parallax** is a
  texture-space layer march (no binary refinement → ghosting at steepest
  angles), mesh-UV walls only, height in slot-9 alpha (alpha 1.0 = flat; the
  alpha channel is no longer spare in detail-normal mode), 8 taps recommended
  (16 costs ~2× taps and differs up to 90 DN), cap ~0.06. **Foliage
  transmission** is ORM-alpha masked + `0.5·(-V·L)^4` forward scatter (no
  thickness/phase/blur; can exceed the v0.13 back-lit value and is still
  shadow-gated — author `translucency`/`backlight_floor`); flutter's normal
  shear is first-order (`large flutter_amp` skews normals) and wind-on pixels
  differ from v0.13.1 (normals now rotate). **Cutout LOD clamp** affects only
  the shadow-pass cutout albedo sampler (clamp 0 crispest but aliases at 512²;
  clamp 1 recommended; temporal shimmer possible on moving crowns; AO depth
  and main pass unchanged). **Uniform 168 floats** leaves 8 floats headroom
  (`mat_params8.zw` spare); `MeshOpts` +7, `Wind` +2 and `ShadowConfig` +1
  required struct-literal fields; `gpu3d_draw_mesh`/`_inst` +`detail2`,
  `gpu3d_shadow_new` +`cutout_lod_max`.
- **v0.17.0 limits (KI-71..KI-76):** `MeshOpts.depth_write = false` only
  switches the **lit-mesh** depth state to `LessEqual` + no write — there is
  still **no `MTLCompareFunctionEqual`** state, so front-most gating over a 4x
  MSAA depth buffer is a no-op (0R2: RT reflections v2 NO-GO; needs a 1x depth
  target in a future wave). Shadow/AO depth passes and the point/quad/custom
  pipelines ignore `depth_write`. **`pane_sheen`** keys off ORM alpha `< 0.5`
  (facade pane mask; ORM alpha 255 changes nothing), adds only the env
  reflection (`set_env` analytic gradient or face-set) with no refraction,
  thickness, blur, parallax or shadow/AO attenuation, and its 0.80 max-channel
  guard only bounds the *addition* (it never darkens an already-bright base);
  at golden hour a tower that already has hot pixels gains more inside that
  band (0G measured +~2.4k hot px at strength 0.8 inside an existing 3,750-px
  band, peak unchanged) — gate low-sun sheen app-side if that matters.
  **Point sprites** clamp the resolved diameter to 2048 px and turn NaN/Inf
  sizes into 0 (negative sizes clamp to 0); point colours/alpha/positions are
  not sanitised. **Shadow extent** is a pure helper only — the library default
  stays ±280 m and no cascade/second map is added; the app owns the altitude
  rule and the `SKY_SHADOW_EXTENT` escape. **No TAA/MRT/velocity** buffers exist
  (0AA2 NO-GO; `RtScene` remains a capability with no render pass). Cloud deck
  v0.2 stays app/weather side. Full closure evidence: KI-72..KI-76.
- No BGRA upload (use `draw_textured_quad` presentation through the bridge for
  UI composition; `readback_rgba8` is RGBA).
- No cross-machine golden bit-exactness guarantee: same device + same input is
  deterministic (tested: two fresh targets, identical FNV-1a of the readback),
  but drivers may round blends differently — tests use ±1/±2 tolerances except
  for clears, which are asserted exact.
- MSL compiles at runtime (`newLibraryWithSource:`) lazily on the first draw:
  the Phase-0 spike measured 28–35 ms cold (incl. device/queue) and ~0.8–1.0 ms
  warm, with pipeline builds 0.16–0.67 ms warm (first PSO up to ~15 ms). The
  bench warms 3 frames before timing; a modal card pays this once. A precompiled
  metallib remains a future option.
- Single-threaded per context; no async frame pipeline in v0.2 (`end_frame`
  waits). GPU timestamps need macOS 10.15+ (returns 0.0 if the driver reports no
  span).

## Non-goals

Window creation, event loops, UI layout, image decoding (use `png` or
`imaging` and `texture_from_png`), text, compute shaders, video, offscreen
audio, WebGL/WebGPU portability (Metal on macOS only; the `ffi.macos` link
section is the only compiled bridge), DOF, volumetric fog,
temporal AA, HDR-display output, skeletal animation, scene graphs, and asset
loading. (Screen-space reflections are no longer a non-goal: v0.14.0 adds the
optional half-res SSR scene-post pass; deferred here: TAA, ray tracing, 8×/16×
MSAA, full-res SSR, offscreen reflections, interior mapping/rooms atlas
(KI-46 NO-GO).)

## Named second consumer

The Skies Above Blood app (Wave 5, packages `sky.gpu` / `sky.views`) is the
named consumer: galaxy-atlas and Milky Way cards built from 184k–280k additive
points, the Solar System card from lit textured sphere/ring meshes with
emissive sun, and on-sky constellation plates as affine textured quads with
screen blend — all presented through the pkg/ui external-slot bridge in modal
cards. Any other Blood app with offscreen Metal needs (a chart/terrain
thumbnail renderer, a headless snapshot tool) uses the same offscreen +
`readback_png` path without pkg/ui.

## Runnable example

`examples/render_points.blood` is the package entry (`gpu3d.main`): it renders
600 additive points into a 320×200 target and writes
`examples/out/points_320x200.png` (4591 bytes, FNV-1a of the RGBA readback
`11055441112470911195`; committed copy
`tests/fixtures/example_points_320x200.png`).

```sh
blood run --release gpu3d.main              # example → examples/out/points_320x200.png
blood run --release gpu3d.main -- --bench   # release bench report + 30 fps gate
```

The same entry dispatches to `gpu3d.bench()` when `--bench` follows `--`
(`std.os.args()` holds only the arguments after `--`, starting at index 0).

## Testing

```sh
blood check .                                               # ok: check
blood test tests --release                                  # 248 tests: 248 passed (package root)
cd tests && blood test . --release                          # 248 tests: 247 passed, 1 failed (release bench, KI-121)
blood test tests --release -k "release bench" --show-output  # bench gate in release
blood run --release gpu3d.main                              # example PNG
blood run --release gpu3d.main -- --bench                   # bench report + gate
```

248 tests (15 new in v0.37.0: `tests/streak_tests.blood`), all headless (no
window except the bridge tests' headless pkg/ui
window):

- `tests/streak_tests.blood` (15, v0.37.0, pure CPU, no GPU): `instance_batch_add_box`
  appends 20 floats per call (40 for two) with the tint/`uv_flip` lanes and
  `instance_data_valid` accepting the batch; yaw-0 record translation `(cx, cy, cz)`,
  diagonal `(sx, sy, sz)` and affine bottom row; a hand-computed 90° yaw matrix
  `[0,0,2,0, 0,1,0,0, -3,0,0,0, 10,-1,4,1]` with local `+X` → `+Z`;
  `instance_batch_add_car` centered at `y0 + height/2` with length on X at
  heading 0 and length along `+Z` / width along X at heading 90°;
  `streak_ribbon` 2 samples → 4 verts / 2 tris, 3 samples → 6 verts / 4 tris,
  `u` 0 → 0.5 → 1 monotone, `v` exactly 0/1 per edge, every vertex at `y == y_m`,
  every normal `(0, 1, 0)`, all 6 triangle normals `+Y` (normalize to `(0,1,0)`),
  left-right span = `widths_m[i]` ±1e-3 on a straight east-west polyline,
  shorter widths array falls back to its last value and a negative width clamps
  to 0, coincident consecutive samples → 4 tris and no zero-area triangle,
  empty/single-sample/odd-coordinate/zero-length input → `tris == 0` with empty
  arrays, determinism (two calls byte-equal), `streak_build_checked` `.Some`/`.None`,
  and the output interleaves through `pack_mesh` at 8 floats per vertex.

- `tests/pure_tests.blood` (16, no GPU): `srgb8_from_linear`/`linear_from_srgb8`
  curve and every-byte round trip, point/mesh/uniform packing layouts and
  rejections, the `colors[3]`-is-alpha / `alphas`-ignored pack contract,
  `QuadTransform` apply/inverse/rotate/compose/singular, pixel→NDC
  and quad UV tables, orbit eye placement/clamping/NaN, camera view/projection
  (near→0, far→1), `Camera.project` and `Camera.screen_ray`, option defaults
  (incl. `cast_shadow` false / `receive_shadow` true, `ShadowConfig.new`), the
  124-float uniform layout with shadow slots and `ortho_projection`; v0.7.0:
  option defaults/constants (`TargetOpts`, `PostSettings`, `Pcf`, `AlphaMode`,
  `ShaderStage`, `CUSTOM_SHADER_MAX_UNIFORM_FLOATS`, `CUSTOM_SHADER_MESSAGE_BYTES`,
  sample/limit constants) and `Pcf.Wide` writing only mesh uniform `params.w`
  (index 83) with the shadow block (104..123) intact.
- `tests/metal_tests.blood` (16, Metal headless): exact clear sRGB bytes;
  frame/argument typed errors (zero-size, too large, begin twice, draw/end
  without begin, readback before/while frame, release while open, double
  release, dropped context, `Rgba16f` readback, bad texture length, bad cloud
  lengths, bad mesh index, singular model, stale mesh); additive points at
  projected positions, additive accumulation math, alpha and fade scaling,
  additive vs normal over, attenuation; v0.2 round soft sprites (quad corners
  transparent, mid-radius partial attenuation, smooth monotonic radial falloff
  matched to `1 - smoothstep(0.55, 1.0, r)`), over-blend dust soft alpha edge,
  `colors[3]`-drives-composite / mismatching `alphas` identical pixels /
  `alphas` length rejection; lit mesh texel fidelity (all 16 texels
  through sRGB sample→encode), half sun, ambient, ndl clamp, emissive colour,
  emissive map + strength, model scale, rotated normal matrix, alpha blend to
  premultiplied target, texture-alpha over opaque clear; depth ordering both
  ways + `depth_test` off, back-face culling (front survives, reversed winding
  dropped, cull off survives); affine quad texel-exact sampling, rotated +
  scaled transform against a hand-derived bilinear reference, screen vs normal
  blend, clip rect scissor and empty clip, opacity, texture alpha over; row
  order, PNG signature/round-trip byte equality, determinism of a mixed
  points+mesh+quad scene across two fresh targets; `Rgba16f` draws all three
  pipelines and rejects readback; v0.5 hemisphere ambient by normal up-axis
  (sky `/` horizontal mix `/` ground strips, `.None` = no light, adds to
  sun+ambient) and pre-light vs post-light fog (albedo fade + emissive
  attenuation vs shaded mix, beyond-far = fog colour lit by ambient);
  v0.6 directional shadows (`directional shadow darkens the ground under a
  caster and moves with the light`: overhead shadow under a floating box,
  3×3 PCF intermediate edge pixel, persistence across frames, light azimuth
  rotated 90°/180° moves the shadow to the away-from-sun side, `cast_shadow`
  false / `receive_shadow` false / no shadow / `set_shadow(.None)` identical
  to baseline, ambient-only no effect, ambient+hemi+sun shadowed pixel equals
  the sun-off render, outside-frustum receiver lit, bias sign wiring, normal
  bias wiring, flat plane no acne, slope-bias grazing plane (0.342 ndl tilted
  quad: acne pixels > 200 at slope_bias 0, 0 at 0.008, centre reads full lit);
  `shadow map lifecycle, binding and errors
  are typed`: bad map sizes BadInput, draw/end without begin, begin twice,
  release while open, `set_shadow` while frame open, stale shadow handle,
  bound-map retention after `ShadowMap.release`, double release BadHandle).
- `tests/post_tests.blood` (19, Metal headless, v0.7.0): ACES reference table
  (HDR greys {0, 0.18, 0.5, 1, 4} × exposures {0.5, 1, 2}, RGBA16F-truncation
  reference, all 15 bytes exact); end-to-end known colours
  `(0.18,0.5,0.75)→(149,197,215)` / `(1,0,0)→(250,16,20)` / `(0,1,0.2)→(147,228,160)`
  / grey `0.25→152` / `(2,1.5,0.5)→(243,237,210)`; bright-pass threshold + 0.01
  knee table (0.80→219, 0.85→221, 0.855→238, 0.86→244, 0.95→245, 1.0→246) and
  sub-threshold bloom-on == bloom-off; monotone halo falloff from one bright
  texel; two bloom blobs add linearly (inverse-ACES recovered bloom, |A+B−AB| ≤
  0.01); radius/strength probe ordering; `HaloDilate` alpha formula (uniform
  `(1,0.5,0.25)` strength 0.2 → alpha byte 95; scene alpha 0.5 dominates; blob
  centre/ring/corner; `bloom_enabled=false` equals `SceneAlpha`); 4× MSAA
  slanted-edge coverage (1× intermediate pixels 0, 4× 318 [75/167/76] at
  320×220; interior pixels equal; alpha 255); 4× MSAA resolved depth
  readback (`0.97876/0.98098/1.0`, region counts 462/2610/1024, 0 other, 22
  edge pixels differ from 1×, interior equal; `.UnsupportedFormat` when
  `depth_readable` false); `CustomShader` solid/uniform forwarding/alpha/
  overwrite/zero-uniform/`Rgba16f` path, 4× MSAA custom draw vs 1× identical;
  compile errors typed (`Shader { stage: .Vertex/.Fragment/.Input, message }`
  with Metal diagnostic text), `uniform_floats` validation (3, 132, empty
  source), pipeline `[[stage_in]]` mismatch typed `.Pipeline`; draw validation
  (wrong uniform length before GPU, no frame, stale shader/target, dropped
  context); `Pcf.Wide` wider penumbra and `Pcf.Normal` == default (two runs
  byte-equal); determinism across fresh targets/contexts; default
  `target`/`target_opts` + `target_with_format`/`target_opts` byte-identical;
  `target_opts`/post typed errors (samples 2, 4× Srgba8, zero size, too large,
  wrong formats, no frame, size mismatch, open frames, stale handles, double
  release, dropped chain); bloom pyramid re-sizing across source sizes; 4× MSAA
  quad and point pipelines.
- `tests/ao_tests.blood` (12, v0.8.0; 2 pure + 10 headless Metal): `Ao`
  defaults/constants and `MeshOpts.ao` false; perspective inverse
  reconstruction round-trip (`geom.Mat4.inverse(Camera.projection)` recovers
  view-space positions within 1e-3); flat open ground AO ≈ 1 (mean within
  ±0.02, every pixel in [0.97, 1.03], centre byte-identical); wall-ground
  crease darkens at contact (measured ground 0.768 / wall 0.718 at strength 1,
  box top / far / open ground ≈ 1, sky untouched); AO scales ambient and
  hemisphere only (sun-only and emissive-only byte-identical with AO on/off,
  hemi-only darkened at contact, mixed ambient+sun ratio = (1 + AO)/2 ± 0.035);
  `MeshOpts.ao = false` byte-identical to a no-AO target (hemi+sun+ambient+fog
  scene), `ao = true` differs, `strength = 0` byte-identical, quad/point draws
  ignore AO state; depth pre-pass writes no colour (readback equals a
  clear-only frame), writes depth, is occluder-order independent
  (ground→box == box→ground depth and AO image), `depth_test = false` writes
  nothing (AO = 1); radius 1 vs 2 contact darkening ordering, samples 8 vs 16
  finite and spatially close (mean |Δlinear| ≤ 0.05), edge guard off valid and
  ≤ 1, strength 0.5 halfway; thin 10 cm pole silhouette stays finite (AO ≤ 1,
  never brightens, no NaN/zero collapse, background pixels untouched, pole
  base darkened); determinism (recompute + fresh pass byte-identical); typed
  errors (no scene FrameState, open frame FrameState, missing `depth_readable`
  UnsupportedFormat, invalid samples 0/17, radius 0/-1/NaN, bias −0.01,
  strength 1.5/NaN BadInput, stale target/pass/mesh BadHandle, `set_ao(.None)`
  clears, `set_ao(.Some)` restores, `set_ao` while open FrameState,
  `draw_mesh_depth` no-frame FrameState / singular model BadInput / stale mesh
  BadHandle, double release, dropped context); 4× MSAA `Rgba16f` +
  `readback_depth_f32` + `PostChain` end-to-end (contact darkens ≥ 4 bytes
  through ACES, far ground within 2 bytes, no-AO post output identical).
- `tests/mip_tests.blood` (10, v0.11.0; 1 pure + 9 headless Metal):
  `v0.11.0 MipMode, TextureOpts and alpha_to_coverage defaults` (TextureOpts.new
  srgb true / wrap false / mip `.None`, `mip_levels_for` table, MeshOpts
  `alpha_to_coverage` false);
  `mipmapped upload builds the full mip chain and records mode and levels`
  (Linear/Aniso4/Aniso8 at 64×64 → 7 levels, 64×16 → 7, 1×1 → 1, `texture_mip`
  → Aniso8, existing `texture`/`texture_wrapped` stay `.None`/1, zero-dim and
  wrong-length `.BadInput`, too-large `.TooLarge`); `mipmapping reduces
  minified checker high-frequency energy` (64-texel checker minified on ~30 px:
  HF 17.8 no-mip vs 0.0 mip Linear/Aniso8, deterministic, and 1:1 4×4 mag is
  byte-identical to the no-mip pinned hash `12066949743100275125`);
  `anisotropic filtering preserves grazing-angle detail better than trilinear`
  (grazing plane with repeat tiled checker: Linear HF 0.0 vs Aniso4 9.0 /
  Aniso8 10.0, distinct hashes, deterministic); `A2C at 4x MSAA resolves
  intermediate coverage, monotonic and deterministic` (4× MSAA Rgba16f +
  PostChain ACES-only: alpha 0.251/0.502/0.753 → 152/197/216 vs full 226,
  all 256 pixels intermediate at alpha 128 vs 0 for cutoff, repeated render
  identical); `A2C at samples=1 falls back to the v0.10 cutoff byte for byte`
  (alpha 0.251/0.502/1.0 on 1×: a2c+alpha_test, a2c-only and cutoff hashes all
  equal; on 4× a2c+alpha_test equals a2c-only — discard suppressed);
  `pipeline cache separates A2C variants within one frame at 4x MSAA`
  (same mesh/texture a2c off left / on right in one frame both orders →
  identical frame hashes, left full vs right intermediate);
  `shadow and AO depth passes keep the binary cutoff when alpha_to_coverage is
  set` (4× depth pre-pass resolves identical depth arrays with/without A2C;
  shadow ground frame hash identical); `v0.10.0 default scenes keep their
  pinned FNV-1a hashes and MipMode.None equals texture()` (three v0.10 hashes
  9517241556650670885 / 12066949743100275125 / 2795121053291852358 with
  `texture_opts` `.None` clamp/wrap); `per-draw mip sampler selection within
  one frame is order independent` (left no-mip HF > 8, right mip Aniso8 HF < 3,
  reversed draw order identical hash).
- `tests/material_tests.blood` (10, v0.12.0; 1 pure + 9 headless Metal):
  `v0.12.0 material v2 uniform tail packing, material validation and instance
  builder` (tail slots 124..152, `mat_params_valid` rules, `instance_batch_*`,
  `instance_data_valid`, singular-det rejection); `v0.12.0 default mesh draws
  keep the v0.11 pinned hashes including cutout and mip scenes` (FNV-1a
  9517241556650670885 / 12066949743100275125 / 2795121053291852358 /
  7868928273931660430 cutout / 11370451671007380261 mip); `normal map bends
  shading left vs right of a tilted ramp and strength 0 is neutral` (ramp
  left/right luma delta > 100, swapped ramp reverses, strength 0 byte-equal to
  flat, determinism); `GGX roughness sweep spreads the sun specular lobe and
  lowers its peak` (counts above luma 120 strictly increase 11→69→273→627 over
  roughness 0.1/0.25/0.5/0.85, peak non-increasing and ≥15 % lower at 0.85;
  metallic 1 removes diffuse); `Schlick Fresnel boosts grazing env reflection
  over normal incidence` (rim/centre luma ratio > 1.8, max > 2.5; clear_env
  kills the term); `analytic sky env gradient shows zenith on an up-facing
  mirror and warm horizon on a wall` (floor vs wall luma ratio > 1.25, blue vs
  warm channel checks; env_reflect 0 equals env-off hash); `translucency adds
  back-lit transmission and wraps the diffuse lobe` (back-lit luma ratio 3.76×
  vs translucency 0; side-lit wrap > 1.5×); `GpuContext.set_env validation,
  normalization, defaults and env() round-trip` (BadInput on negative/NaN,
  (3,0,4)→(0.6,0,0.8), zero sun allowed, clear_env); `invalid material v2
  settings fail BadInput before GPU work on mesh and instanced draws` (6 bad
  field values × both paths, empty/singular batch upload); `material v2
  combined scene (cutout + normal + spec + env + translucency) is
  deterministic` (repeat hash equal, roughness change differs).
- `tests/instancing_tests.blood` (4, v0.12.0; headless Metal): `instanced
  draws match per-instance draws (default, material v2 combined, non-uniform
  scale)` (64×64: default 4 instances, cutout+normal+spec+env+translucency with
  per-instance tints, non-uniform scale normal transform, `uv_flip` equals a
  CPU u-mirrored mesh, tint equals per-draw `opts.tint`; all diffs 0 pixels,
  thresholds ≤ 2 LSB); `instanced shadow depth pass matches per-instance
  shadow casters and cast_shadow gates both` (shadow map parity 0 diff,
  shadows under both casters, `cast_shadow = false` keeps shadow map clear for
  both paths); `instanced AO depth pre-pass matches per-instance depth
  pre-pass` (depth arrays max abs diff < 5e-3, ≤ 4 px > 1e-4; AO compute +
  instanced forward works); `instanced draw validation, handle lifecycle and
  error typing` (singular model and invalid cutoff BadInput on forward/depth/
  shadow, double release and stale batch BadHandle).
- `tests/material3_tests.blood` (10, v0.13.1; 1 pure + 9 headless Metal):
  `v0.13.0 uniform 160 floats: wind/backlight/flags/aerial/detail lanes and
  validation` (pure: default tail/reclaimed lanes zero, all-active wind/dir/
  floor/flags=15/aerial/detail slots, mesh-UV flag, `mat_params_valid` and
  `wind_valid` reject bad values; `Ao.full_res` default false); `ORM map: R AO
  scales ambient and hemisphere only, G multiplies roughness, B adds
  metalness` (ambient/hemi exact ratios, sun-only R=0 vs 255 byte-identical,
  GGX roughness peak brighter, identity ORM ≤1 LSB, metallic blackout + add
  clamp); `env face set: face selection, Fresnel, roughness blend, capture
  and atlas size` (all 6 reflection axes × F0, 78° tilt Fresnel ≈ 0.339, sharp
  red → rough blue blend, `capture_env_atlas` dimensions/length/blur/bytes and
  determinism, `capture_env_faces` upload + clear); `wind sway: all VS paths,
  t determinism, shadow and AO depth follow` (main/instanced frames at t=0 vs
  1.5 differ, same-t byte-identical, None == amp 0, rigid vs instanced ≤1 LSB,
  shadow attached vs detached differs, instanced shadow parity, AO depth
  readback rigid+instanced moves with t and matches rigid); `backlight floor
  keeps shadowed translucency above the floor and is a no-op unshadowed`
  (shadowed floor 0 vs 0.35 luma +40, unshadowed byte-identical);
  `aerial perspective: distance and height in-scatter toward horizon colour
  with sun hint` (off/strength0/density0 byte-identical, distance formula,
  exp(-2) height falloff, sun-side doubling, opposite sun = hint 0);
  `detail overlay: world-UV and mesh-UV modulation, +-strength range, off
  byte-identical` (dark/bright split at x=∓1 with ±0.25, UV mode reversed,
  strength 0 byte-identical); `Ao.full_res contact shadows: full-res AO
  multiplies the sun term; default is half-res ambient-only` (half-res
  sun-only AO on/off byte-identical; recommended 0.5 m/0.35 visible; strong
  params min ratio < 0.92/mean > 0.98; material v2 same; ambient-only still
  scaled); `v0.13 validation: invalid wind/aerial/detail/backlight/time fail
  typed errors` (BadInput for all invalid MeshOpts on main+instanced, wind on
  shadow ×2 after cast_shadow gate and depth ×2, `set_time` NaN BadInput,
  zero-px env atlas BadInput, stale `time()` 0 and `set_time` BadHandle).
  **v0.13.1:** uniform test also covers flag bit 32 for `detail_normal` +
  texture (34 with mesh UV), no bit without a texture, default false; a new
  test `detail normal: tangent-space perturb under raking light, strength
  blend, luma skipped, off identical` (raking +X sun: left tile n.x=-1
  brightens / right tile darkens, strength 0 matches off ≤1 LSB, straight-on
  sun gives symmetric ±X tilt proving albedo luma is skipped, luma mode A/B
  differs, neutral (128,128,255) identity ≤2 LSB, world-UV perturb path,
  `detail_normal=true` + `detail_strength=1.5` fails `BadInput` on main and
  instanced draws).
- `tests/wave11_tests.blood` (6, v0.14.0; headless Metal): `uniform 168
  floats: detail2/parallax/flutter lanes and validation` (pure: `MESH_UNIFORM_FLOATS
  == 168`, defaults off, all-active flags 482 = detail|normal|ssr|leaf|detail2,
  `mat_params7/8` lanes, `mat_params_valid` rejects detail2_scale 0 /
  detail2_strength 1.5 / parallax 0.9 / steps 64, `wind_valid` rejects
  negative flutter_amp, `Ssr.default().steps == 24`); `SSR scene-post:
  quality vs env, steps 12/24/48 GPU ms, off byte-identical` (1280×880 4× MSAA
  Rgba16f depth_readable: tower pane variance 0.457 → 23.25 = **50.9×**, max
  diff 24 DN, 28,647 px > 8 DN; no-SSR scene `process` vs `process_ssr` max
  diff **0**; interleaved A/B GPU medians at 12/24/48 steps; writes
  `tests/out/wave11_ssr_{off,on}.png`); `detail layer B + parallax: A/B
  pixels, vision sheet, GPU ms per draw` (V0→V1 max diff 43, V1→V2 105,
  V2→V3 90 DN; mean |Δ| V0→V3 6.82; 8-draw timing; writes
  `wave11_detail_v{0..3}_*.png`); `foliage transmission + wind flutter/normals:
  A/B ratio, determinism, GPU ms` (transmission ratio 1.132, ORM A=0 → 0.025,
  sun-in-front 1.000; same-t FNV identical, t 1.25 vs 1.9 127 DN, flutter vs
  sway 127 DN, shadow attach/detach 103 DN, AO depth 487 px; 576-card timing);
  `shadow cutout LOD clamp: dapple variance under crowns with/without
  Ao.full_res` (clamp −1/0/1/2 × contact: footprint mean 140.39 → 153.86
  (+13.5 DN), footprint variance 373.0 → 393.5 (+5.5 %), contact adds +0.20
  var / +2 px; writes `wave11_dapple_*.png`); `validation: SSR/detail2/
  parallax/flutter/cutout clamp fail typed errors` (tail zero; `ShadowConfig`
  cutout_lod_max NaN/9.0 BadInput, 1.0 accepted; 6 invalid MeshOpts × main +
  instanced BadInput, flutter shadow draw BadInput; `SsrPass.compute` Srgba8 /
  non-readable UnsupportedFormat, no frame FrameState, 5 bad `Ssr` settings
  BadInput; `process_ssr` size mismatch / different-size hdr BadInput, Rgba16f
  out UnsupportedFormat, valid round trip, double release BadHandle).
- `tests/wave13_tests.blood` (8, v0.16.0; 1 pure + 7 headless Metal):
  `wave13 pure: 192-float tail, extra flags 1024/4096/8192, Aerial.new_sky`
  (192-float block, tail zero on defaults, flag bits 1024/4096/8192/8200/
  13320, `Aerial.new` vs `new_sky`, `PassKind.tag`, `PassTimings.none`);
  `wave13 frame batch: one command buffer byte-identical, timings, readback
  refused` (unbatched vs batched FNV-1a equal, one commit+wait, `total_ms`/
  `wait_ms`/`sum_gpu_ms`/`ns_per_unit`, `hdr.gpu_ms_last()==0` inside batch,
  `ctx.gpu_ms_last()` ≈ total, tag/end/double-begin `.FrameState`, readback
  rgba/depth refused `.FrameState`, `abort()` closes + normal render equal,
  `FrameBatch.begin`/`ctx.batch_end` static forms); `wave13 frame batch: pass
  tags fold shadow, prepass, ao, scene, ssr, post` (all six pass fields > 0,
  `rt_ms`/`unnamed_ms` 0, spans ≥ 14); `wave13 probes: atlas upload, ratio
  modulation, defaults identical` (64×64 `texture_f16`, `probes_info`,
  probes=true without atlas byte-identical, low/high atlas clamp 0.30/1.70
  pixel ranges, flag off with atlas bound byte-identical, invalid validity /
  intensity 0 byte-identical, BadInput cell/dims/NaN, BadHandle stale texture,
  clear); `wave13 aerial: sky_sample samples env along the view, default
  identical` (const red-dominant vs analytic blue-dominant, deterministic,
  no-env black in-scatter, env-face capture green-dominant); `wave13
  alpha_from_orm: ORM alpha drives discard, defaults unchanged` (albedo 255 +
  ORM half 0/255 draws left / discards right with flag; albedo 0 + ORM 255
  discards without flag / draws with flag; alpha_test gate; no ORM = white
  draws); `wave13 rt scene: multi-geometry BLAS, refit, stats, separate RT
  MSL, no render effect` (supports/msl compile/compile_ms, empty/non-identity/
  stale BadInput/BadInput/BadHandle, 2 parts 4 tris, bytes/build_ms, bind
  info + stats, refit refits=1, frame hash equal before/after RT build,
  unbind, double release BadHandle); `wave13 frame batch: present and env
  capture step refused inside open batch` (headless ui window: both
  `.FrameState` while open, work after abort).
- `tests/wave14_tests.blood` (4, v0.17.0; 1 pure + 3 headless Metal):
  `wave14 pure: depth_write default, pane_sheen bit 16384 in mat_params8.zw,
  validation, shadow extent helpers` (`depth_write` true, `pane_sheen` false,
  strength 0 / power 5; uniform lanes 166/167 zero off, bit 16384 + 0.8/5 when
  on, combined 29704 with bits 8/1024/4096/8192; `mat_params_valid` ranges
  0..4 / 0.5..32 + NaN/Inf rejection; `shadow_half_extent_for` 280 at >= 15°,
  560 at <= 8°, linear 11.5° = 420, NaN -> 280, monotone sweep; `shadow_config_extent`
  origin NDC depth, ±half NDC edge, 560 m box holds 400 m offsets in a tilted
  sun, helper 8° value keeps 546 m inside / 570 m outside, zero sun / negative
  half fallbacks); `wave14 depth_write: no-write overlay leaves later farther
  geometry visible (mesh + instanced)` (near red `depth_write=false` then far
  blue -> blue; default -> red; instanced path -> blue);
  `wave14 pane_sheen: Fresnel env sheen masked by ORM alpha, 0.80 guard,
  defaults off` (angle response 0/45/70/85°: normal < 4 DN, grazing >= 12 DN,
  monotone; ORM alpha 255 wall max diff 0; bright near-clipped pane strength
  1.6 at 85°: zero px >= 235, max < 235; `BadInput` on strength 4.5 / power
  0.2); `wave14 points: size clamped to 2048 px after attenuation, NaN/Inf draw
  nothing (KI-71)` (5000 px point at a known offset on a 2048x8 target: centre
  painted, x=1400 dark though an unclamped 5000 px sprite would cover it,
  byte-identical to an explicit 2048 px point; NaN/±Inf zero painted pixels;
  8 px control still paints its centre).
- `tests/bridge_tests.blood` (2, headless pkg/ui window): bind, paint,
  invalidate, present, `golden.capture_frame` pixel comparison, `capture_png`
  file + decode, in-place mutation on the next frame, `Rgba16f` presentation
  rejection, slot rebind, straight vs premultiplied alpha flag, unbind;
  v0.7.0: post-chain `Srgba8` output reads back and presents through the
  bridge identically to its readback (captures to `tests/out/bridge_post.png`),
  while the `Rgba16f` source remains rejected.
- `tests/bench_tests.blood` (1, runs the bench in release): gate ≥ 30 fps.
- `tests/point_motion_tests.blood` (10, v0.9.0; 2 pure + 8 headless Metal):
  `v0.9.0 point uniform block layout and PointOpts/CylSpin defaults`
  (32-float block offsets, default identity/None, explicit model+spin slots,
  `CylSpin.new`/default), `CylSpin formula: omega_of, angle, apply, r_floor
  clamp and validation` (analytic ω/angle/apply values at r=2/5, rigid vs
  diff=0.5 mix, `r_floor=0.08` clamp at r=0.04 = half the unclamped rate, r=0
  → 0, valid/invalid fields); `v0.9.0 PointOpts defaults are byte-identical to
  explicit identity options` (default vs explicit identity literal vs
  theta=0 CylSpin, plus the v0.8 single-point reference bytes);
  `PointOpts.model translation and rotation match CPU-transformed positions`
  (combined t·R, rotation-only and translation-only vs CPU-transformed cloud
  ±1 LSB, differs from unspun); `cyl_spin diff=0 matches a rigid
  rotation_y(-alpha) model` (vs model and CPU-rotated cloud ±1 LSB);
  `cyl_spin differential rotates points by theta_scale * mix(omega_p, omega_r,
  diff)` (two radii r=2/r=5, analytic landing pixels ±1 LSB and CPU cloud
  parity); `cyl_spin r_floor clamp bounds the inner rotation rate` (r=0.04
  matches clamped CPU prediction, differs from unclamped prediction, r=0
  stays at origin); `cyl_spin applies to local xz before the model matrix (y
  is height)` (y=2 point, spin-then-translate parity, model-first order guard);
  `draw_points rejects non-finite model entries and invalid CylSpin settings`
  (NaN/±Inf model, r_core/r_floor 0, diff −0.001/1.001, NaN/Inf spin fields →
  `.BadInput`; boundary-valid spin/model draws; stale cloud `.BadHandle`);
  `v0.9.0 point model and spin draws are deterministic across targets and
  contexts` (byte-identical across two targets and fresh contexts).
- `tests/cutout_tests.blood` (9, v0.10.0; 1 pure + 8 headless Metal):
  `v0.10.0 MeshOpts cutout defaults and alpha_cutoff validation` (alpha_test
  false, cutoff 0.5, double_sided false; `alpha_cutoff_valid` accepts 0..1 and
  rejects −0.001, 1.001, NaN, ±Inf); `cutout alpha_test discards transparent
  texels and draws lit opaque texels` (half-alpha-0 albedo: alpha-0 region
  equals the clear background exactly, alpha-1 region draws albedo × sun 0.5 =
  188; alpha_test off draws both halves with stored alpha 0/255);
  `alpha cutoff sweep: below cutoff discards, at or above cutoff draws`
  (alpha 77/255 = 0.302: cutoff 0.5 discarded, 0.2 drawn, strict `<` boundary
  0.30 kept vs 0.31 discarded, alpha 1.0 at cutoff 1.0 kept);
  `double_sided renders back faces and flips the shading normal` (front and
  back views; single-sided culled from behind; double_sided lit from the sun
  side and black on the wrong side, proving normal flip rather than just
  visibility); `cutout shadow casts only where the caster texture is opaque`
  (overhead ortho shadow on a ground quad: opaque caster shadows both halves;
  half-cutout caster shadows only the opaque half and leaves the transparent
  half sunlit; shadow cutoff sweep alpha 0.302 cutoff 0.5 no shadow vs 0.2 full
  shadow; flipped back-facing caster culled with single-sided and casts with
  double_sided; cutout + double_sided together) and `AO depth pre-pass honors
  alpha cutout and double-sided flags` (depth pre-pass front cutout plane over
  opaque back plane: transparent half exposes the back depth, opaque half
  writes front depth; cutoff 0.5 vs 0.2; reversed-winding plane writes nothing
  single-sided and writes front depth double_sided);
  `pipeline cache separates alpha_test and double_sided variants within one
  frame` (same mesh drawn on/off in one frame both orders -> alpha_test on
  shows background through the alpha-0 region; reverse-order frames
  byte-identical; double_sided vs single-sided same-frame from behind both
  orders); `v0.9.0 default scenes match their pre-change FNV-1a hashes byte for
  byte` (three exact v0.9.0 pre-change readback hashes:
  `MeshOpts.default()` plane 16×16 = `9517241556650670885`, lit textured 4×4
  `pattern4` = `12066949743100275125`, rich wrapped/tint/pre-light-fog/hemi/
  emissive-map 16×16 = `2795121053291852358`); `invalid alpha_cutoff fails
  `BadInput` on mesh, shadow and depth draws` (NaN, −0.01, 1.01 rejected before
  GPU work on all three paths; cutoffs 0.0 and 1.0 accepted).
- `tests/wave28_tests.blood` (4, v0.28.0, headless Metal): `wave28 mtl4 gradient
  matches the classic CustomShader path, timings non-zero, typed errors` (MTL4
  render pass vs classic `CustomShader` from `mtl4_gradient_msl()`: maxdiff 0 / ndiff
  0; `Mtl4Commit` gpu/heap/pass ms non-zero; `.UnsupportedFormat` on a 4× MSAA target,
  `.FrameState` for commit-while-recording, double end, double commit, open classic
  frame and release-while-recording; `.BadHandle` double release), `wave28 mtl4
  timings: two passes per commit, per-pass spans sum to <= total, repeatable, pass
  cap` (passes 2, `heap_ms == pass_ms[0] + pass_ms[1]` ±1e-4, sum ≤ 1.25·gpu_ms + 0.02
  ms over 5 repeats, 17th pass `.BadInput`, 16-pass cap commit, `Rgba16f` target
  gradient readback non-zero), `wave28 residency set: add texture/target/buffer,
  commit, attach cmd+queue, render, end_residency, typed errors` (count 3, attach
  before commit `.FrameState`, render with the set, detach + end, capacity bounds,
  stale handle) and `wave28 display link: headless CAMetalDisplayLink paused, rate
  range, 3 drawables, display sync, typed errors` (paused true, 30–120/60,
  `max_drawable_count` 3, `display_sync` true, 640×480, pause/rate setters, `.BadInput`
  validation).
- `tests/wave33_tests.blood` (8, v0.33.0, headless Metal): `wave33 pure:
  decal_view_z recovers the effective projection row on a pitched/yawed camera`
  (yaw 47° / 30° down / 50 m: max err 0.00055 m; the v0.30 form errs 3.52 m;
  axis-aligned camera agrees with both); `wave33 decal pitched camera: coplanar
  passes, 2*epsilon front/behind discard, epsilon 0.5 passes` (coplanar 1.0,
  ±0.04 m 0.0, ε 0.5 1.0, ungated control 1.0); `wave33 decal on velocity and
  combined gbuffer+velocity targets writes colour only` (colour 1.0, receiver
  velocity 0.05008 preserved bit-equal, G-buffer values preserved);
  `wave33 color_texture: round trip, depth_only typed error, released target
  typed error` (124,170,203 sampled back 124,170,203; `.UnsupportedFormat` /
  `.BadHandle`); `wave33 planar gate: coplanar replaces env, off-plane and
  60-degree normals keep env, plane .None additive` (env 0, additive 0.03998,
  gated 0.01999, off-plane/tilt 0, ε 0.5 admits 0.3 m; NaN plane / negative ε
  `.BadInput`); `wave33 planar + velocity / gb_vel draws render the planar
  term` (0.01999 on both); `wave33 mirror camera:` (R² = I, view(mirrored) =
  view·R, plane → clip z 0, degenerate plane = ordinary camera);
  `wave33 set_reflect_pass flips front-face winding` (exactly one of the two
  renders draws).
- `tests/wave32_tests.blood` (3, v0.32.0, headless Metal): `wave32 shadows:
  cascade config/near texture, typed validation` (near present only at 2,
  256², `Texture.bytes` 262144, `cascades = 3` / `split = 0` → `.BadInput`);
  `wave32 cascade selection: inside the near footprint matches the near map,
  outside matches the far map` (two-cascade image equals near-only at the near
  caster and far-only at the far caster, maps differ by 16 px, shadow 137 DN);
  `wave32 tone curve: ACES default byte-identical, AgX monotone with no 255 /
  no crush at exposure 1` (aces_identical=1, ramp 16→243 monotone,
  `Some(identity)` diff 0, look diff 54).
- `tests/wave31_tests.blood` (4, v0.31.0, headless Metal): `wave31 bcn
  container: magic/layout round trip, level sizes, typed errors` (107-byte
  8×8 BC7 file, deterministic rebuild, level-size/chain helpers, `.BadMagic` /
  `.Truncated` / `.BadFormat` sRGB-BC5 / `.BadLevel`); `wave31 BC7/BC5/BC4
  upload renders within PSNR 40 dB of the RGBA8 source and reports level bytes`
  (PSNR 99.0 dB / max diff 0 for all three; `Texture.bytes` 64/64/32 B; the
  RGBA8 path rejects `.Bc7` with `.BadInput`); `wave31 bindless BCn draw is
  byte-identical to the fixed-bind BCn draw; RT slices reject BCn` (max diff 0;
  sRGB BC7 material slice → `.UnsupportedFormat`); `wave31 normal_xy_only
  reconstructs z from a BC5 normal map` (+Z sun: off 0 DN → on 192 DN).
- `tests/wave30_tests.blood` (5, v0.30.0, headless Metal): `wave30 combined
  gbuffer+velocity: layout, bytes, attachment accessors, typed errors` (mrt bytes
  `w*h*44`, `velocity_texture`/`depth_texture` wrappers, `.UnsupportedFormat` on a
  plain target, `depth_only + velocity` and combined + MSAA `.BadInput`, decal
  ε validation); `wave30 combined quad: 5 G-buffer values + nonzero velocity in
  one pass` (normal z 1.0, roughness 0.4, diffuse/spec/ray within tolerance,
  `readback_velocity` non-zero under motion); `wave30 process_taa on the combined
  target is byte-identical to the separate velocity path (static frame)`
  (two-frame warm-up, 12,288 output bytes equal); `wave30 decal depth-equal:
  coplanar within epsilon draws, 2*epsilon behind discarded, epsilon 0 exact
  only` (4× MSAA target; red 1.0 / 0.0 / 1.0 ungated / 0.0 at ε 0; `.BadInput`
  for `depth_write = true`); `wave30 combined target feeds RT accumulation and
  MetalFX TemporalDenoised` (`process_rt_accumulate(use_velocity)` + denoised
  scaler with motion/gbuffer/depth/spec all on the combined target, 0.34 ms).
- `tests/wave29_tests.blood` (2, v0.29.0, headless Metal): `wave29 tensor:
  create f32/f16, shape/rank, host write/read round trip, ML descriptor probe,
  typed errors` (TensorInfo w/h/rank 2/elem 4 & 2/kind 0 & 1; 64×48 f32 and 16×8 f16
  byte-exact host round trips; `ml_pipeline_probe` descriptor ok, rank 4, dims
  1×16×64×64, `pso_built` false; `.BadInput` short write / zero / oversize dims;
  `.BadHandle` double release and stale read) and `wave29 tensor blur: tensor<>
  3x3 box blur via MTL4 compute matches CPU reference <= 1e-4, deterministic,
  typed errors` (64×48 maxerr 0.0; 256×256 maxerr 0.0 pinning the > 16 KiB
  residency fix; byte-identical repeat; mixed render+compute command = 2 passes
  both timed and summing to the heap span; `.BadInput` shape mismatch,
  `.UnsupportedFormat` f16, `.FrameState` committed command).
- Recent wave suites: `tests/wave20_tests.blood` (4, archive + RT warm) …
  `tests/wave27_tests.blood` (4, memory toolbox); `tests/wave28_tests.blood` (4, MTL4
  path, residency, timings, display link); `tests/wave29_tests.blood` (2, MTLTensor
  wrapper + tensor<> kernel + ML probe). Each verified in a fresh workspace copy.

Fixtures/evidence: `tests/fixtures/` holds the captured PNGs with provenance in
`tests/fixtures/NOTES.md`; `tests/out/` is written by the bridge test
(gitignored).

- `tests/wave34_tests.blood` (11, v0.34.0, headless Metal): `wave34 pure` (GbAoOpts defaults/validation, tangent rule, strength guard, slice-source raw validation); `wave34 gb_texture`; `wave34 custom textures` (4 slots); `wave34 set_ao_texture` (AO ratio 0.5, GI `gba` 0.5, GI texture 1.0, sun untouched); `wave34 compute_gb` (corner min 0.515, flat 1.0, background 1.0); `wave34 compute_gb history` (pan lag 2334 px, reset 0, convergence); `wave34 rt opt-in` (typed errors, rt_sample Δ0.16, rt_blend 0.80 / 0.20+0.45); `wave34 rt slice source` (PNG == raw, BC7 max diff 1, trace twins identical); `wave34 rt receiver draw` (rays = hits = 900, draws 1, rt_sample Δ0.063); `wave34 use_velocity honoured` (depth vs velocity 0.114, both-true == velocity-only exact); `wave34 TAA on combined gb+velocity target` (6 frames, cut reset max diff 0).

- `tests/wave35_tests.blood` (7, v0.35.0, headless Metal): `wave35 mirror math: reflected projection equals the mirror image of the normal projection (<= 1 px at 640x480)` (146 visible points max err 0.0 px, ndc [0.0808, 0.7271]; tilted plane 6/6 0.0 px); `wave35 mirror clip: z_ndc in [0,1] for eye-to-plane 0.5..50 m and far 1000 m` (1225 samples, 0 bad, range [0.0113, 0.9466], pure oblique far 1.000, old Lengyel far 2.000); `wave35 mirror clip: above-plane quad renders, below-plane quad is clipped` (92 / 0 / 92 px); `wave35 mirror render: reflected cube at expected pixel, below cube absent, mirror target non-empty` (probe (51,50) rgb 1.0, 0.20, 0.10; uv err 0.0 px; mean luma 0.0619 vs clear 0.0207; bright 831 px; below 0 px, mean 0.0207); `wave35 mirror camera: mirrored view det -1, plane_in_view keeps eye-side world positive, away half-space kept` (det +1 / −1, pv eye −16.5, 4/4 + 4/4, away ndc 0.1675, between −0.2513); `wave35 mirror winding: reflect pass flips the reflected camera's winding` (control 18, mirror no-flip 0, flip 12 px); `wave35 planar gate: fixed mirror vp_mirror keeps the env replacement gate; real mirror target sampled` (env 0, additive 0.03998, gated 0.01999, off 0, ε 0.5 0.01999, vp diff 3.90, mirror bright 64 px, real rgb 0.01999, 0.01999, 0.0 vs env blue 0.0079).

## File tree

```
gpu3d/
  package.blood            name "gpu3d", version 0.37.0, entry "gpu3d.main",
                           deps geom/png/golden/texbake/ui, ffi gpu3d_* + ObjC bridge
  src/
    gpu3d_metal.m          ObjC/Metal bridge (ARC): context/device/queue, runtime
                           MSL (points, mesh with shadows/Pcf.Wide/SSAO/cutout
                           + double-sided + A2C + material v2 normal/GGX/env/
                           translucency + instanced vertex shader, shadow depth
                           pass with cutout/instancing, depth pre-pass with
                           cutout/instancing, AO raw/blur/apply,
                           quad, post bright/blur/composite, custom MSL library),
                           MSAA targets + resolve, pipelines (sample-count +
                           A2C cache keys), depth states, samplers (mipanis),
                           mip-chain texture uploads (generateMipmaps blit),
                           buffers, textures, draws, depth readback, custom
                           shader compile, post chain, AO pass, readback
    metal_ffi.blood        extern service GpuMetal (gpu3d_* C entry points)
    batch.blood            FrameBatch, PassKind, PassTimings, batch_begin/end/abort/tag/open, pass_timings, support_pass_timings (v0.16.0)
    probes.blood           Probes, ProbesInfo, PROBE_ATLAS_*/PROBE_GRID_*, probes_new, set_probes/clear_probes/probes_info (v0.16.0)
    rt.blood               RtPart, RtScene, RtStats, RtSceneInfo, RtSliceSource, rt_part, rt_scene/refit/stats/release, set_rt_scene, rt_supports/msl (v0.16.0; slice-source prep v0.34)
    context.blood          GpuContext, RenderTarget, TargetFormat, TargetOpts, EnvSky/set_env, ShaderStage, GpuError, frame lifecycle
    buffers.blood          PointCloud, Mesh, Texture, InstanceBatch, MipMode, TextureOpts upload/release
    camera.blood           Orbit, Camera (mirror plane v0.33.0, mirror math fixed v0.35.0), orbit_camera, mirror_plane_norm/mirror_matrix/Camera.mirrored/plane_in_view/oblique_clip, project, screen_ray (pure)
    pack.blood             pack_points/mesh, mesh_uniform_floats (192), point_uniform_floats, instance_batch_new/add/data_valid, CylSpin + cyl_spin_*, ortho_projection, QuadTransform, sRGB helpers (pure)
    draw.blood             PointOpts (model, cyl_spin), MeshOpts (cutout, double_sided, alpha_to_coverage, material v2/v3: ORM, detail, aerial, wind, backlight_floor; v0.14.0: detail2/parallax, leaf_transmission, ssr; v0.16.0: probes, alpha_from_orm; v0.17.0: depth_write, pane_sheen + params), Aerial.new/new_sky, QuadOpts, QuadBlend, draw_points/mesh/mesh_instanced/textured_quad
    ssr.blood              Ssr, SsrPass, ssr_pass/compute/release/gpu_ms_last, SSR defaults (v0.14.0 scene-post SSR)
    env_faces.blood        EnvFaceSet, EnvAtlas, env_atlas_new/add/blur/blur_face, env_faces_upload, set_env_faces/clear_env_faces/env_faces_enabled/info, EnvFacesInfo, env_capture_active/env_captured, capture_env_atlas/capture_env_faces, EnvCapture (deferred one-face-per-step capture), env_face_basis, ENV_FACE_PX_DEFAULT/FALLBACK (v0.13 / v0.15)
    shadow.blood           ShadowConfig (cutout_lod_max v0.14), Pcf, ShadowMap, set_shadow (directional shadows, v0.6/v0.7; wind/flutter in shadow depth; v0.17.0 shadow_half_extent_for / shadow_config_extent helpers)
    post.blood             PostSettings, AlphaMode, PostChain.process (HDR bloom + ACES, v0.7), PostChain.process_ssr (v0.14)
    ao.blood               Ao (full_res), AoPass, GbAoOpts, ao_pass/compute/reset_gb/compute_gb/release/gpu_ms_last, ao_gb_effective_strength/gb_ao_opts_valid/ao_gb_sample_occludes, AO_GB_* constants, set_ao, draw_mesh_depth (SSAO, v0.8; G-buffer deferred AO v0.34)
    custom_shader.blood    CustomShader, custom_shader, draw_custom_fullscreen (v0.7; CUSTOM_SHADER_TEXTURE_SLOTS 4 in v0.34)
    readback.blood         readback_rgba8, readback_depth_f32, readback_png, readback_image
    ui_bridge.blood        image_id, present_to_window, unbind_window
    bench.blood            bench() + 1280x880 scenes (incl. HDR post+MSAA, SSAO) and 30 fps gate
    bench_material.blood   v0.12.0 material v2 studio vs Lambert and 200-tree instanced vs per-tree scenes
    bench_v13.blood        v0.13.0 ORM+env/detail, v0.13.1 detail-normal, wind, full-res AO, Pcf.Wide bench scenes (called by bench())
    bench_v14.blood        v0.14.0 SSR 12/24/48-step, detail layer B + parallax 8/16, wind flutter bench scenes (called by bench())
    bench_v15.blood        v0.15.0 SSR bilateral full-res vs half-res upsample, CustomShader 0/1/2 texture-slot cost bench scenes (called by bench())
    bench_v16.blood        v0.16.0 FrameBatch one-command-buffer vs unbatched, probe atlas, sky-sampled aerial, ORM-alpha discard, RtScene BLAS build/refit bench scenes (called by bench())
    mtl4.blood             v0.28.0 MTL4 command path: Mtl4Queue/Mtl4Cmd/Mtl4Commit, mtl4_gradient_msl, ResidencySet/ResidencyInfo, DisplayLink/DisplayLinkInfo (called by tests)
    tensor.blood           v0.29.0 MTLTensor wrapper: TensorDtype, Tensor2d/TensorInfo, Mtl4Cmd.blur_tensor3x3, MlPipelineProbe/ml_pipeline_probe (called by tests)
    bench_v28.blood        v0.28.0 MTL4 vs classic CustomShader encode/commit/GPU cost bench scene (called by bench())
    bench_v29.blood        v0.29.0 tensor<> 3x3 box blur 256x256 GPU ms + CPU-reference error bench scene (called by bench())
    streak.blood           v0.37.0 pure CPU builders: instance_batch_add_box/add_car, StreakMesh, streak_ribbon/streak_mesh_empty/streak_build_checked (no GPU, no services)
  examples/
    render_points.blood    entry main: offscreen 600-point render → PNG (+ --bench dispatch)
  tests/
    pure_tests.blood       16 pure tests
    metal_tests.blood      16 headless Metal tests
    post_tests.blood       19 headless Metal tests (v0.7 HDR/post/MSAA/custom shader/PCF.Wide)
    ao_tests.blood         12 SSAO tests (2 pure + 10 headless Metal, v0.8)
    point_motion_tests.blood 10 point model + CylSpin tests (2 pure + 8 headless Metal, v0.9)
    cutout_tests.blood     9 cutout/double-sided tests (1 pure + 8 headless Metal, v0.10)
    mip_tests.blood        10 mip/aniso/A2C tests (1 pure + 9 headless Metal, v0.11)
    material_tests.blood   10 material v2 tests (1 pure + 9 headless Metal, v0.12)
    instancing_tests.blood 4 instanced draw/shadow/AO parity tests (headless Metal, v0.12)
    material3_tests.blood  10 material v3 tests (1 pure + 9 headless Metal, v0.13: ORM, env faces, wind, backlight, aerial, detail, detail-normal v0.13.1, Ao.full_res, validation)
    wave11_tests.blood     6 v0.14.0 tests (SSR A/B + timing, detail2/parallax, foliage transmission + flutter, cutout clamp dapple, uniform layout + validation)
    wave12_tests.blood     7 v0.15.0 tests (env capture/blur, SSR upsample/ReplaceEnv, Look, CustomShader textures, uniform layout)
    wave13_tests.blood     8 v0.16.0 tests (FrameBatch/PassTimings, probes, Aerial sky, alpha_from_orm, RtScene, batch refusals)
    wave14_tests.blood     4 v0.17.0 tests (depth_write, pane_sheen, point clamp/sanitise, shadow extent helpers)
    wave27_tests.blood     2 v0.27.0 tests (heap alias, sparse, MTLIO, SharedBuffer)
    wave28_tests.blood     4 v0.28.0 tests (MTL4 render vs classic byte identity, timings, residency set, display link)
    wave29_tests.blood     2 v0.29.0 tests (Tensor2d f32/f16 + ML probe, tensor<> 3x3 blur vs CPU reference + residency)
    wave33_tests.blood     8 v0.33.0 tests (decal_view_z pure, pitched decal gate, decal on velocity/combined targets, color_texture, planar gate, planar+velocity, mirror camera, reflect-pass winding)
    wave34_tests.blood     11 v0.34.0 tests (G-buffer AO/GI, gb_texture, 4 custom slots, RT receiver/rt_sample/rt_blend, slice source, use_velocity, TAA combined)
    wave34_tests.blood     11 v0.34.0 tests (compute_gb corner/flat/background + history/reset, set_ao_texture GI/AO, gb_texture, 4 custom slots, rt_sample/rt_blend, receiver draw + stats, RT slice source twins, use_velocity honoured, TAA on combined target)
    wave35_tests.blood     7 v0.35.0 tests (reflected projection 0 px, z_ndc range 0.5..50 m / far 1000, clip above/below quad, reflected cube render + mirror mean luma, mirror camera det/plane side, reflect-pass winding, planar gate with fixed vp_mirror + real mirror target)
    streak_tests.blood     15 v0.37.0 pure CPU tests (box/car instance records + yaw convention, ribbon vertex/uv/winding/width/degenerate/determinism contract, pack_mesh interleave)
    bridge_tests.blood     2 headless pkg/ui bridge tests
    bench_tests.blood      release bench gate test
    fixtures/              evidence PNGs + NOTES.md
  README.md, BENCH.md, docs/known-issues.md, .gitignore
```
