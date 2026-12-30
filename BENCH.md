# gpu3d bench

Date: 2026-12-25. Release build (`blood run`/`blood test --release`), offscreen
headless Metal, no window present. Every figure below is a real run output;
raw lines are quoted verbatim.

## Machine and toolchain

| | |
| --- | --- |
| Host | macOS 27.2.1 (build 26B131), arm64 (Apple silicon, unified memory) |
| Chip | Apple M4 |
| Memory | 16 GB (`hw.memsize` 17,179,869,184) |
| Blood | `blood 0.0.19 (#54f5e63e, store vintage #c0ae8ad1)` |
| GPU API | Metal via `MTLCreateSystemDefaultDevice()`, runtime-compiled MSL, synchronous `end_frame` (`commit` + `waitUntilCompleted`) |
| Target | 1280 × 880 `RGBA8Unorm_sRGB` + `Depth32Float` |
| Frames | 3 warm-up frames, 30 measured frames per scene |
| Clock | `std.perf.now_ns()` around `begin_frame` + draw + `end_frame` (wall includes the GPU wait) |
| GPU ms | `MTLCommandBuffer.GPUStartTime` → `GPUEndTime` of the completed frame (`rt.gpu_ms_last()`) |
| fps | `1000 / wall_avg_ms` |

## Scenes

- **clear** — `begin_frame([0.01, 0.012, 0.02, 1.0], 1.0)` + `end_frame`; baseline
  for the synchronous pass cost.
- **points 200k / 280k** — spiral-disk cloud generated in Blood with a
  Park–Miller LCG (seed 987654321): `r = sqrt(u1) * 3`,
  `ang = 2π u2`, `arm = 3*ang + 1.8r`, small spiral-arm jitter, thickness
  `±0.11*(1 - r/3)`; linear RGB from warm core to cool edge. Uploaded via
  `point_cloud_uniform(size = 2.0, alpha = 1.0)`; drawn with default
  `PointOpts` (additive, `size_scale` 1, `fade` 1, no attenuation) through
  `orbit_camera(Orbit { yaw: 0.5, pitch: 0.4, dist: 8.0, target: origin },
  fov 1.0, near 0.1, far 100)`.
- **mesh** — UV sphere 160 × 160 (51,200 triangles, 25,921 vertices), radius
  1.2, 256×256 procedural sRGB texture (gradient + checker), `MeshOpts`:
  sun_dir `(0.4, 0.6, 0.7)`, sun_color `(1.0, 0.95, 0.9)`, ambient
  `(0.12, 0.12, 0.15)`, `cull_back = true`, `depth_test = true`,
  `orbit_camera(Orbit { yaw: 0.6, pitch: 0.35, dist: 4.2, target: origin },
  fov 0.9, near 0.1, far 100)`. `lit_pixels` counts pixels in one warm-up
  readback differing from the clear colour by > 2/255 — 231,635 of 1,126,400
  (20.6 %), proving the sphere drew (not culled).
- **ao (v0.8.0)** — 1280×880 `Srgba8` target with `depth_readable = true`,
  ground quad (160 m square at y=0) + box (centre `(0, 0.8, -2.0)`, half
  `0.8`), camera eye `(0, 2.4, 3.8)` → target `(0, 0.4, -1.2)`, fov 0.959931
  rad, near 0.1, far 100. Measured components: `ao_prepass` = depth pre-pass
  frame (`draw_mesh_depth` ×2), `ao_pass` = `AoPass.compute` (half-res
  640×440 12-sample hemisphere AO + 4×4 bilateral blur + full-res apply,
  3 passes in one command buffer), `ao_forward` = lit-mesh frame with
  `MeshOpts.ao = true` (ambient `(0.15,0.16,0.18)`, hemi
  `([0.3,0.32,0.36],[0.08,0.08,0.09])`, sun `(0.8,0.75,0.7)`), and
  `ao_scene` = pre-pass + AO + forward in one measured span. `ao_diff_px`
  counts pixels differing from the same forward frame with `ao = false` by
  > 2/255 in any channel (13,177 px — AO visibly darkens creases/contact).

## Commands

```sh
export PATH="$HOME/.blood/bin:$PATH"
cd ~/Projects/plasma/gpu3d

# release bench report + gate (exit 0 = PASS), run inside the Plasma workspace
blood run --release gpu3d.main -- --bench

# the same bench as a gated release test
blood test . --release -k "release bench" --show-output
```

## v0.11.0 results — mipmaps + anisotropic + alpha-to-coverage (card field)

v0.11.0 adds `MipMode`/`TextureOpts`/`texture_opts`/`texture_mip` (GPU mip
chains + trilinear/anisotropic samplers) and `MeshOpts.alpha_to_coverage`
(4× MSAA coverage; `alpha_test` discard suppressed while active, 1× falls back
to cutoff). The gated bench gains a card-field scene: 576 overlapping
procedural cutout leaf cards (1,152 tris, 256×256 sRGB leaf atlas with a soft
alpha edge, deterministic LCG positions, axis-aligned XY cards facing a camera
at `(0,0,4.2)`), drawn into a 1280×880 4× MSAA `Rgba16f` target and resolved
through `PostChain.process` (exposure 1.0, bloom off, ACES, `SceneAlpha`). Three
variants measured with 30 frames + 3 warm-up in a fresh workspace copy (Apple
M4 / macOS 27.2.1 / Blood 0.0.19, 2026-12-26):

| Variant | wall ms avg | GPU ms avg | fps (wall) | Gate ≥ 30 fps |
| --- | --- | --- | --- | --- |
| cards no-mip cutoff 0.5 | 0.878 | 0.368 | 1139 | PASS |
| cards mip + Aniso8 cutoff 0.5 | 0.897 | 0.375 | 1115 | PASS |
| cards mip + Aniso8 + A2C | 1.000 | 0.482 | 1000 | PASS |

Mipmapping adds ~0.02 ms wall here (small texture; upload/chain is one-time),
A2C adds ~0.1 ms wall (the 4× MSAA resolve + partial-coverage writes). All
other gated scenes hold ≥ 30 fps (fresh-copy release run): clear 0.70 ms,
points 200k 2.87 ms, points 280k 3.00 ms, mesh 0.41 ms, hdr_post post-only
0.98 ms, hdr_post scene+post 1.33 ms, ao_prepass 0.25 ms, ao_pass 0.69 ms,
ao_forward 0.35 ms, ao_scene 1.26 ms; `blood test . --release -k "release
bench" --show-output` gate PASS.

### Raw output (v0.11.0, fresh workspace copy)

```text
gpu3d bench (release) — offscreen headless Metal, target 1280x880
clear target=1280x880 frames=30 wall_ms avg=0.7047431 gpu_ms avg=0.3290458368913581 fps=1418.9567801373296
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.8709333333333333 min=2.422334 max=6.410333 gpu_ms avg=2.4329902798247836 fps=348.3187813486903 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.0043194666666664 min=2.630958 max=5.276375 gpu_ms avg=2.6294833320813873 fps=332.8540826284076 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.4117042 min=0.305083 max=2.785125 gpu_ms avg=0.1602666724162797 fps=2428.9283422418325 gate_30fps=true
hdr_post post_only hdr=1280x880 msaa=4 bloom=0.55/0.8/0.85 frames=30 wall_ms avg=0.9755056333333333 gpu_ms avg=0.5757486059640845 fps=1025.1094056555764 gate_30fps=true
hdr_post scene+post hdr=1280x880 msaa=4 tris=32768 points=1024 frames=30 wall_ms avg=1.3256542 gpu_ms avg=0.6802347120052824 fps=754.3445341930045 gate_30fps=true
ao_prepass target=1280x880 meshes=2 frames=30 wall_ms avg=0.2545988 gpu_ms avg=0.03264166686373452 fps=3927.748284752324 gate_30fps=true
ao_pass target=1280x880 ao=640x440 samples=12 frames=30 wall_ms avg=0.6898194666666666 gpu_ms avg=0.4083597237089028 fps=1449.6546536040541 gate_30fps=true
ao_forward target=1280x880 meshes=2 frames=30 wall_ms avg=0.3450403 gpu_ms avg=0.08559027143443625 fps=2898.212179852614 gate_30fps=true
ao_scene prepass+ao+forward target=1280x880 frames=30 ao_diff_px=13177 wall_ms avg=1.2598889333333332 gpu_ms avg=0.4150402790401131 fps=793.7207586658169 gate_30fps=true
cards nomip cards=576 tris=1152 tex=256x256 msaa=4 target=1280x880 frames=30 wall_ms avg=0.8780514 min=0.847917 max=0.922792 gpu_ms avg=0.3680555537963907 fps=1138.88549121384 gate_30fps=true
cards mip_aniso cards=576 tris=1152 tex=256x256 msaa=4 target=1280x880 frames=30 wall_ms avg=0.8971874666666667 min=0.857166 max=1.033042 gpu_ms avg=0.374741656317686 fps=1114.5942594531712 gate_30fps=true
cards mip_aniso_a2c cards=576 tris=1152 tex=256x256 msaa=4 target=1280x880 frames=30 wall_ms avg=1.0001861333333333 min=0.887667 max=3.344583 gpu_ms avg=0.481934721271197 fps=999.813901305837 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

A second run of the same gate inside the **fresh workspace copy** (verification
copy, host also running the 150-test suite just before; loaded) read lower for the
downsample and higher for the trace, which is the load sensitivity recorded above:

```text
v18_downsample src=1280x880 dst=640x440 box_ms=0.45553340000000003 lanczos2_ms=2.9461834 repeat_diffs=0 gate_30fps=true
v18_rt_trace target=640x440 parts=3 tris=6 material_bytes=786432 hit_bytes=600 shade_ms=1.2320248 reflect_ms=1.4611 rays=281600 hits=281600 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

## v0.10.0 results — cutout + double-sided material (gate bench unchanged; cutout card probe)

v0.10.0 adds `MeshOpts.alpha_test`/`alpha_cutoff`/`double_sided` (per-draw
float4 at fragment buffer 2; no change to the 124-float uniform block, the
bench scenes' textures are opaque with `alpha_test = false`, so the shader
takes the same path plus one uniform branch skip). The gated bench scenes are
unchanged; fresh workspace copy, release build, 30 frames + 3 warm-up, Apple M4
/ macOS 27.2.1 / Blood 0.0.19, run 2026-12-26:

| Scene | wall ms avg | GPU ms avg | fps (wall) | Gate ≥ 30 fps |
| --- | --- | --- | --- | --- |
| clear | 0.36 | 0.11 | 2746 | PASS |
| points 200k | 2.50 | 2.10 | 401 | PASS |
| points 280k | 3.07 | 2.67 | 326 | PASS |
| mesh (51,200 tris) | 0.33 | 0.09 | 3020 | PASS |
| hdr_post post_only (4× MSAA) | 0.94 | 0.56 | 1063 | PASS |
| hdr_post scene+post | 1.48 | 0.78 | 678 | PASS |
| ao_prepass | 0.32 | 0.04 | 3146 | PASS |
| ao_pass | 0.84 | 0.40 | 1197 | PASS |
| ao_forward | 0.40 | 0.09 | 2480 | PASS |
| ao_scene prepass+ao+forward | 1.42 | 0.48 | 704 | PASS |

### Raw output (v0.10.0, fresh workspace copy)

```text
gpu3d bench (release) — offscreen headless Metal, target 1280x880
clear target=1280x880 frames=30 wall_ms avg=0.36410406666666667 gpu_ms avg=0.10743471599804859 fps=2746.467539225507
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.49605 min=1.9325 max=5.856125 gpu_ms avg=2.1000430531178913 fps=400.63300014022155 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.0653346333333333 min=2.633375 max=4.526416 gpu_ms avg=2.6654444402083755 fps=326.22865677558053 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.3311722666666667 min=0.298875 max=0.602208 gpu_ms avg=0.08684860658831894 fps=3019.576518484639 gate_30fps=true
hdr_post post_only hdr=1280x880 msaa=4 bloom=0.55/0.8/0.85 frames=30 wall_ms avg=0.9408387666666667 gpu_ms avg=0.5601388887347033 fps=1062.8813729082804 gate_30fps=true
hdr_post scene+post hdr=1280x880 msaa=4 tris=32768 points=1024 frames=30 wall_ms avg=1.4759528000000002 gpu_ms avg=0.7838055627265325 fps=677.5284412889083 gate_30fps=true
ao_prepass target=1280x880 meshes=2 frames=30 wall_ms avg=0.3178153333333333 gpu_ms avg=0.038606947055086493 fps=3146.4812899734234 gate_30fps=true
ao_pass target=1280x880 ao=640x440 samples=12 frames=30 wall_ms avg=0.8356805333333334 gpu_ms avg=0.39941805686491233 fps=1196.629525413539 gate_30fps=true
ao_forward target=1280x880 meshes=2 frames=30 wall_ms avg=0.4032889333333333 gpu_ms avg=0.08888889569789171 fps=2479.6118052003744 gate_30fps=true
ao_scene prepass+ao+forward target=1280x880 frames=30 ao_diff_px=13177 wall_ms avg=1.4195263 gpu_ms avg=0.47624167636968195 fps=704.4603541336289 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

### Cutout cards vs opaque cost (scratch release probe, not in the gate)

Probe (temporary `tests/tmp_cutout_bench.blood`, removed after recording): one
mesh of 576 overlapping world-space card quads (1,152 tris, 0.9-unit cards
spread over x ±3.5, y ±2.3, z ±1.5), drawn from `Camera (0,0,4.2) → origin`,
fov 0.9, into 1280×880 with a 256×256 sRGB albedo whose alpha is an 8 px
checker (50 % discard), sun `(0.4,0.6,0.7)` white, ambient `(0.12,0.12,0.15)`;
30 measured frames + 3 warm-up, release build. Same mesh/texture with
`alpha_test = false` (opaque) vs `alpha_test = true, alpha_cutoff = 0.5`
(cutout). Raw lines from two of five runs:

```text
TMPCUTOUT opaque cards=576 tris=1152 target=1280x880 frames=30 wall_ms avg=1.6319236666666666 min=1.295375 max=7.005042 gpu_ms avg=1.0549513875351597 fps=612.7737592301601
TMPCUTOUT cutout cards=576 tris=1152 target=1280x880 frames=30 wall_ms avg=1.828375 min=1.011958 max=5.66125 gpu_ms avg=1.0568041606650997 fps=546.9337526492103
TMPCUTOUT opaque cards=576 tris=1152 target=1280x880 frames=30 wall_ms avg=0.8651027333333333 min=0.598959 max=1.831083 gpu_ms avg=0.4163861138901363 fps=1155.9320777393607
TMPCUTOUT cutout cards=576 tris=1152 target=1280x880 frames=30 wall_ms avg=1.0592833333333334 min=0.762917 max=3.134291 gpu_ms avg=0.6699083372950554 fps=944.0344887266548
```

Across five runs: opaque GPU 0.42–1.05 ms / wall 0.87–1.63 ms, cutout GPU
0.31–0.67 ms / wall 0.72–1.83 ms (all >540 fps wall). The difference is within
this machine's run-to-run noise — alpha-tested cards pay one sampled-alpha
compare + discard branch (and skip lighting for discarded fragments) but the
scene is fill/overdraw bound; budget cutout cards like opaque textured meshes
at the same fill rate (per-draw cost is one extra `setFragmentBytes` float4 and
a distinct cached pipeline per flag combination).

## v0.9.0 results — point model + cylindrical spin (bench unchanged)

v0.9.0 adds `PointOpts.model` and `PointOpts.cyl_spin` to the point vertex
shader (point uniform block buffer 2 grows 32 → 128 bytes). The bench scenes
draw with `PointOpts.default()` (identity model, `.None` spin → both shader
blocks skipped), so the harness, scenes and gate are unchanged. Measured
2026-12-26 on a fresh workspace copy, release build, 30 frames + 3 warm-up,
Apple M4 / macOS 27.2.1 / Blood 0.0.19:

| Scene | wall ms avg | GPU ms avg | fps (wall) | Gate ≥ 30 fps |
| --- | --- | --- | --- | --- |
| clear | 0.33 | 0.01 | 3060 | PASS |
| points 200k | 2.34 | 1.82 | 427 | PASS |
| points 280k | 3.23 | 2.62 | 309 | PASS |
| mesh (51,200 tris) | 0.33 | 0.07 | 3064 | PASS |
| hdr_post post_only (4× MSAA) | 1.08 | 0.60 | 929 | PASS |
| hdr_post scene+post | 1.40 | 0.69 | 712 | PASS |
| ao_prepass | 0.33 | 0.06 | 3017 | PASS |
| ao_pass | 0.77 | 0.38 | 1296 | PASS |
| ao_forward | 0.43 | 0.11 | 2302 | PASS |
| ao_scene prepass+ao+forward | 1.52 | 0.52 | 656 | PASS |

In-place run the same day was 200k 4.40 ms avg (one 12.5 ms outlier; min
2.92) / 280k 3.10 ms avg, gate PASS as well — point ~2–4 ms spread is the
usual machine noise (see "Reading and limits of these numbers").

### Raw output (v0.9.0, fresh workspace copy)

```text
gpu3d bench (release) — offscreen headless Metal, target 1280x880
clear target=1280x880 frames=30 wall_ms avg=0.32681663333333333 gpu_ms avg=0.01018750675333043 fps=3059.8197827344366
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.343136133333333 min=1.925333 max=4.826875 gpu_ms avg=1.8150527806331713 fps=426.77844696006 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.2312527333333336 min=2.650458 max=5.195917 gpu_ms avg=2.6187638907382884 fps=309.47749449743856 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.3264166 min=0.251458 max=0.8795 gpu_ms avg=0.0714180467184633 fps=3063.5696836496672 gate_30fps=true
hdr_post post_only hdr=1280x880 msaa=4 bloom=0.55/0.8/0.85 frames=30 wall_ms avg=1.0761263333333335 gpu_ms avg=0.6026152851215253 fps=929.2589252996626 gate_30fps=true
hdr_post scene+post hdr=1280x880 msaa=4 tris=32768 points=1024 frames=30 wall_ms avg=1.4036527666666667 gpu_ms avg=0.6859097222331911 fps=712.4269076708739 gate_30fps=true
ao_prepass target=1280x880 meshes=2 frames=30 wall_ms avg=0.3314806 gpu_ms avg=0.05891110631637275 fps=3016.7677987791744 gate_30fps=true
ao_pass target=1280x880 ao=640x440 samples=12 frames=30 wall_ms avg=0.7713777333333333 gpu_ms avg=0.37884999765083194 fps=1296.3817294527387 gate_30fps=true
ao_forward target=1280x880 meshes=2 frames=30 wall_ms avg=0.43446799999999997 gpu_ms avg=0.10555278471050163 fps=2301.665485145051 gate_30fps=true
ao_scene prepass+ao+forward target=1280x880 frames=30 ao_diff_px=13177 wall_ms avg=1.5246610666666667 gpu_ms avg=0.5156027715808401 fps=655.8834759165709 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

## v0.7.0 results — HDR post chain + 4× MSAA at 1280×880

v0.7.0 adds two scenes to the same bench harness: `hdr_post post_only` and
`hdr_post scene+post` (see Scenes). Measured 2026-12-26 on the same Apple M4 /
macOS 27.2.1 / Blood 0.0.19 (release build, 30 frames, 3 warm-up):

| Scene | wall ms avg | GPU ms avg | fps (wall) | Gate ≥ 30 fps |
| --- | --- | --- | --- | --- |
| hdr_post post_only (4× MSAA → bloom+ACES) | 0.92 – 1.23 | 0.49 – 0.70 | 810 – 1,084 | PASS (~27–36×) |
| hdr_post scene+post (32k tris + 1024 pts + 4× MSAA → bloom+ACES) | 1.28 – 1.36 (2.70 in the gated test run) | 0.56 – 0.67 (1.32) | 737 – 778 (371) | PASS (~25–26×) |
| clear (baseline) | 0.31 – 0.68 | 0.007 – 0.017 | 1,476 – 3,211 | — |
| points 200,000 | 2.17 – 2.22 | 1.76 – 1.79 | 450 – 460 | PASS (~15×) |
| points 280,000 | 2.97 | 2.54 – 2.60 | 335 – 337 | PASS (~11×) |
| mesh 51,200 tris + 256² tex | 0.30 – 0.32 | 0.070 – 0.085 | 2,863 – 3,123 | PASS (~95–104×) |

Post-only stays ≈ 1 ms wall (≈ 0.5 ms GPU) for a full 1280×880 4× MSAA HDR pass
plus bloom pyramid and ACES; adding a 32k-triangle lit sphere + 1k points
keeps the combined frame around 1.3 ms wall in the report runs. All runs:
`gate: PASS (all scenes >= 30 fps wall at 1280x880)`.

### Raw output (v0.7.0)

Report run (`blood run --release gpu3d.main -- --bench`):

```text
hdr_post post_only hdr=1280x880 msaa=4 bloom=0.55/0.8/0.85 frames=30 wall_ms avg=0.9225027333333333 gpu_ms avg=0.49092500121332705 fps=1084.0076282339471 gate_30fps=true
hdr_post scene+post hdr=1280x880 msaa=4 tris=32768 points=1024 frames=30 wall_ms avg=1.3564083666666666 gpu_ms avg=0.6671986057578275 fps=737.2411027347689 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Second report run:

```text
hdr_post post_only hdr=1280x880 msaa=4 bloom=0.55/0.8/0.85 frames=30 wall_ms avg=0.9599125999999999 gpu_ms avg=0.5067319376394153 fps=1041.7615103708401 gate_30fps=true
hdr_post scene+post hdr=1280x880 msaa=4 tris=32768 points=1024 frames=30 wall_ms avg=1.2845611333333333 gpu_ms avg=0.5576097193018844 fps=778.4759900099733 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Release gate test (`blood test . --release -k "release bench" --show-output`):

```text
gpu3d.release bench: 200k/280k points and a 51k-triangle textured mesh hold 30 fps (depth 0, Direct) release
  pass cases=1
hdr_post post_only hdr=1280x880 msaa=4 bloom=0.55/0.8/0.85 frames=30 wall_ms avg=1.2340694333333333 gpu_ms avg=0.6960152706597 fps=810.3271768906142 gate_30fps=true
hdr_post scene+post hdr=1280x880 msaa=4 tris=32768 points=1024 frames=30 wall_ms avg=2.6965249666666664 gpu_ms avg=1.3189124855368088 fps=370.84766963465535 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)

ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0
```

## v0.8.0 results — SSAO at 1280×880

v0.8.0 adds the `ao_*` lines to the same bench harness (see Scenes). Measured
2026-12-26 on the same Apple M4 / macOS 27.2.1 / Blood 0.0.19 (release build,
30 frames, 3 warm-up; three runs — the gated release bench test and two
`blood run --release gpu3d.main -- --bench` reports):

| Scene | wall ms avg | GPU ms avg | fps (wall) | Gate ≥ 30 fps |
| --- | --- | --- | --- | --- |
| ao_prepass (depth pre-pass, 2 meshes) | 0.308 – 0.345 | 0.068 – 0.070 | 2,898 – 3,246 | PASS |
| ao_pass (640×440 AO 12 samples + blur + full-res apply) | 0.746 – 0.821 | 0.369 – 0.421 | 1,218 – 1,341 | PASS |
| ao_forward (lit meshes sampling AO) | 0.387 – 0.435 | 0.075 – 0.103 | 2,301 – 2,586 | PASS |
| ao_scene (pre-pass + AO + forward; ao_diff_px=13,177) | 1.368 – 1.723 | 0.457 – 0.581 | 580 – 731 | PASS |
| clear (baseline) | 0.312 – 0.336 | 0.014 – 0.017 | 2,977 – 3,207 | — |
| points 200,000 | 2.735 – 2.917 | 2.321 – 2.492 | 343 – 366 | PASS |
| points 280,000 | 3.003 – 3.023 | 2.628 – 2.630 | 331 – 333 | PASS |
| mesh 51,200 tris + 256² tex | 0.323 – 0.364 | 0.067 – 0.100 | 2,746 – 3,095 | PASS |
| hdr_post post_only (4× MSAA → bloom+ACES) | 0.911 – 1.014 | 0.491 – 0.573 | 986 – 1,098 | PASS |
| hdr_post scene+post | 1.281 – 1.381 | 0.644 – 0.648 | 724 – 781 | PASS |

All runs: `gate: PASS (all scenes >= 30 fps wall at 1280x880)`. AO compute
matches the Phase 0b spike (AO + blur 0.29 ms GPU isolated; v0.8 adds the
full-res apply pass inside the same 3-pass command buffer → 0.37–0.42 ms GPU
including prepare/commit). Combined pre-pass + AO + forward is ~0.5 ms GPU
(~1.4–1.7 ms wall), far inside the plan's ≤ 3.5 ms GPU gate.

### Raw output (v0.8.0)

Report run (`blood run --release gpu3d.main -- --bench`):

```text
ao_prepass target=1280x880 meshes=2 frames=30 wall_ms avg=0.31177920000000003 gpu_ms avg=0.06812360952608287 fps=3207.398056060186 gate_30fps=true
ao_pass target=1280x880 ao=640x440 samples=12 frames=30 wall_ms avg=0.7459848333333333 gpu_ms avg=0.3697027762730916 fps=1340.5098271658337 gate_30fps=true
ao_forward target=1280x880 meshes=2 frames=30 wall_ms avg=0.39125836666666663 gpu_ms avg=0.10191111165719728 fps=2555.855887554609 gate_30fps=true
ao_scene prepass+ao+forward target=1280x880 frames=30 ao_diff_px=13177 wall_ms avg=1.3684319333333332 gpu_ms avg=0.4736930539365858 fps=730.7634202631635 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Gated release bench test (`blood test . --release -k "release bench" --show-output`):

```text
ao_prepass target=1280x880 meshes=2 frames=30 wall_ms avg=0.34507506666666665 gpu_ms avg=0.06990555169371267 fps=2897.920182004843 gate_30fps=true
ao_pass target=1280x880 ao=640x440 samples=12 frames=30 wall_ms avg=0.8207763666666666 gpu_ms avg=0.4211736163900544 fps=1218.3586670035293 gate_30fps=true
ao_forward target=1280x880 meshes=2 frames=30 wall_ms avg=0.4345194666666667 gpu_ms avg=0.07548333184483151 fps=2301.39286433197 gate_30fps=true
ao_scene prepass+ao+forward target=1280x880 frames=30 ao_diff_px=13177 wall_ms avg=1.7229777666666666 gpu_ms avg=0.5805152643006295 fps=580.3905420872813 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

## v0.2.0 results — round soft point sprites (four release runs)

v0.2.0 changes only the point fragment shader (radial falloff + corner
discard) and the point blend factors (premultiplied output); scenes, sizes and
bench code are unchanged. Re-measured 2026-12-25 on the same Apple M4 /
macOS 27.2.1 / Blood 0.0.19:

| Scene | wall ms avg (min–max) | GPU ms avg | fps (wall) | Gate ≥ 30 fps |
| --- | --- | --- | --- | --- |
| clear (baseline) | 0.28 – 0.60 | 0.007 – 0.22 | 1,662 – 3,635 | — |
| points 200,000 | 2.21 – 2.93 (1.89 – 5.40) | 1.82 – 2.56 | 342 – 453 | PASS (~11–15×) |
| points 280,000 | 2.95 – 3.15 (2.63 – 5.85) | 2.60 – 2.80 | 317 – 339 | PASS (~11×) |
| mesh 51,200 tris + 256² tex | 0.30 – 0.38 (0.26 – 2.35) | 0.061 – 0.113 | 2,648 – 3,367 | PASS (~88–112×) |

All runs: `gate: PASS (all scenes >= 30 fps wall at 1280x880)`. 200k / 280k
wall averages stay in the same band as v0.1.0 (2.22–2.81 / 2.95–3.19 ms); the
extra radius/falloff math is not measurable above run-to-run spread at these
sprite sizes.

### Raw output (v0.2.0)

Run 1 (`blood run --release gpu3d.main -- --bench`):

```text
gpu3d bench (release) — offscreen headless Metal, target 1280x880
clear target=1280x880 frames=30 wall_ms avg=0.3363055 gpu_ms avg=0.06651388830505311 fps=2973.486904020303
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.927608333333333 min=2.362625 max=5.398958 gpu_ms avg=2.5588152736114957 fps=341.5757458448734 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.149295866666667 min=2.653666 max=5.851333 gpu_ms avg=2.796283335192129 fps=317.53129662550174 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.3776319 min=0.293416 max=2.35375 gpu_ms avg=0.10802499406660597 fps=2648.081372362875 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Run 2:

```text
clear target=1280x880 frames=30 wall_ms avg=0.6015083333333333 gpu_ms avg=0.221483325973774 fps=1662.4873581690474
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.2080014 min=1.906333 max=3.353916 gpu_ms avg=1.8352527811657637 fps=452.8982635608836 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=2.9614402333333336 min=2.640584 max=4.285875 gpu_ms avg=2.6069694470303753 fps=337.6735376065386 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.31536673333333337 min=0.289125 max=0.45425 gpu_ms avg=0.06189999597457548 fps=3170.9114954208862 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Run 3:

```text
clear target=1280x880 frames=30 wall_ms avg=0.31142773333333335 gpu_ms avg=0.007254166606192787 fps=3211.017815583112
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.2080013 min=1.891041 max=3.430833 gpu_ms avg=1.8185166700277478 fps=452.8982840725683 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=2.9511042 min=2.625 max=4.18575 gpu_ms avg=2.6021027782311044 fps=338.8562152430944 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.29696796666666664 min=0.276083 max=0.473416 gpu_ms avg=0.06066111188071469 fps=3367.366558839848 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Run 4:

```text
clear target=1280x880 frames=30 wall_ms avg=0.27513883333333333 gpu_ms avg=0.007354171248152852 fps=3634.528750031045
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.3268818999999996 min=1.918209 max=3.9995 gpu_ms avg=1.9015569453282903 fps=429.75967108601435 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.0222763 min=2.656042 max=4.437667 gpu_ms avg=2.626693060544009 fps=330.87643244265917 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.37109729999999996 min=0.280875 max=2.188417 gpu_ms avg=0.11322222417220473 fps=2694.711063648267 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Release gate test (`blood test . --release -k "release bench" --show-output`):

```text
gpu3d.release bench: 200k/280k points and a 51k-triangle textured mesh hold 30 fps (depth 0, Direct) release
  pass cases=1
gpu3d bench (release) — offscreen headless Metal, target 1280x880
clear target=1280x880 frames=30 wall_ms avg=0.39940406666666667 gpu_ms avg=0.06939027613649766 fps=2503.7301406211686
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.2958847666666666 min=1.928625 max=4.026625 gpu_ms avg=1.8307902830808114 fps=435.561929988269 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.0189236 min=2.633375 max=4.66675 gpu_ms avg=2.6489250032075993 fps=331.2438910345396 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.30564583333333334 min=0.255583 max=0.483375 gpu_ms avg=0.06110000152451297 fps=3271.7606161815825 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)

ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0
```

## v0.1.0 results (four release runs — retained for comparison)

| Scene | wall ms avg (min–max) | GPU ms avg | fps (wall) | Gate ≥ 30 fps |
| --- | --- | --- | --- | --- |
| clear (baseline) | 0.35 – 0.55 | 0.06 – 0.15 | 1,826 – 2,864 | — |
| points 200,000 | 2.22 – 2.81 (1.95 – 4.18) | 1.80 – 2.38 | 356 – 451 | PASS (~12–15×) |
| points 280,000 | 2.95 – 3.19 (2.67 – 5.74) | 2.54 – 2.78 | 313 – 339 | PASS (~10–11×) |
| mesh 51,200 tris + 256² tex | 0.31 – 0.37 (0.22 – 2.10) | 0.061 – 0.096 | 2,675 – 3,220 | PASS (~89–107×) |

All runs: `gate: PASS (all scenes >= 30 fps wall at 1280x880)`.

### Raw output (v0.1.0)

Run 1 (`blood run --release gpu3d.main -- --bench`):

```text
gpu3d bench (release) — offscreen headless Metal, target 1280x880
clear target=1280x880 frames=30 wall_ms avg=0.34915006666666665 gpu_ms avg=0.0564166655143102 fps=2864.0979781186734
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.810686066666667 min=2.432625 max=4.183958 gpu_ms avg=2.380963876688232 fps=355.7850205540564 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.1548458333333333 min=2.677583 max=4.166375 gpu_ms avg=2.7837083286916218 fps=316.9726994055441 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.31056116666666667 min=0.282167 max=0.346375 gpu_ms avg=0.06107361405156553 fps=3219.977599689165 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Run 2:

```text
clear target=1280x880 frames=30 wall_ms avg=0.40341806666666663 gpu_ms avg=0.09665555941561858 fps=2478.8180863160815
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.21975 min=1.951709 max=2.868125 gpu_ms avg=1.8037347258844723 fps=450.50118256560427 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=2.9464208666666667 min=2.665292 max=3.953292 gpu_ms avg=2.544316672720015 fps=339.3948268942706 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.3737638 min=0.221208 max=2.100208 gpu_ms avg=0.09641943809886773 fps=2675.486497087198 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Run 3:

```text
clear target=1280x880 frames=30 wall_ms avg=0.4973305333333334 gpu_ms avg=0.1422694360371679 fps=2010.7351810827888
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.4041610666666666 min=1.966042 max=4.038458 gpu_ms avg=1.90087222144939 fps=415.9455095853811 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.1923764 min=2.674 max=5.736583 gpu_ms avg=2.7254624971343824 fps=313.2462700826882 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.30842496666666663 min=0.237792 max=0.573958 gpu_ms avg=0.06179028229477505 fps=3242.2796727761665 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Release test (`blood test . --release -k "release bench" --show-output`):

```text
gpu3d.release bench: 200k/280k points and a 51k-triangle textured mesh hold 30 fps (depth 0, Direct) release
  pass cases=1
gpu3d bench (release) — offscreen headless Metal, target 1280x880
clear target=1280x880 frames=30 wall_ms avg=0.5476236666666666 gpu_ms avg=0.14764445562226078 fps=1826.0715540051533
points n=200000 points=200000 target=1280x880 frames=30 wall_ms avg=2.2996264 min=1.974125 max=3.761125 gpu_ms avg=1.9196833328654368 fps=434.85324398780597 gate_30fps=true
points n=280000 points=280000 target=1280x880 frames=30 wall_ms avg=3.053712433333333 min=2.70925 max=4.554416 gpu_ms avg=2.640945833021154 fps=327.47025852346957 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 target=1280x880 frames=30 lit_pixels=231635 wall_ms avg=0.33832083333333335 min=0.278583 max=1.345833 gpu_ms avg=0.08057916420511901 fps=2955.774228111876 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)

ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0
```

## Reading and limits of these numbers

- The 280k additive cloud is the GPU heaviest scene: ~2.5–2.8 ms GPU time for
  280,000 × 2 px quads (fill + buffer fetch), 3.0–3.2 ms wall including
  command-buffer submission and the synchronous wait. That is ~10× the 30 fps
  (33.3 ms) gate.
- The 51,200-tri textured sphere is fill/lighting bound at ~0.06–0.10 ms GPU
  and ~0.3–0.4 ms wall; the wall time is dominated by the per-frame
  synchronous command-buffer handshake (the clear-only baseline is ~0.35–0.55
  ms).
- Run-to-run spread comes from the display/GPU DVFS and OS scheduling; the
  min/max columns show single-frame outliers up to ~2 ms (and ~5.7 ms on the
  largest cloud) that do not repeat consistently.
- Not included: window presentation and pkg/ui compositing (Phase-0 spike:
  external-texture present encode 9–33 µs at 1280×880, pkg/ui image draw +
  present adds ~0.5–0.9 ms), readback (~0.4–1.0 ms for a 1280×880 blit), PNG
  encoding/capture (7.5–7.8 ms, evidence only), and MSL compile
  (28–35 ms once cold, ~1 ms warm — before the measured frames).
- These are offscreen synchronous frames with no vsync; a live window caps at
  the display refresh rate regardless.

## Gate

**PASS** — v0.2.0 (round soft point sprites): 200k points ≈ 342–453 fps, 280k
points ≈ 317–339 fps, 51.2k-tri textured mesh ≈ 2.65–3.37k fps wall at
1280×880; all well above the 30 fps interactive target. v0.1.0 baseline was
356–451 / 313–339 fps (same band).

## v0.6.0 (directional shadow mapping) — bench unchanged

The v0.6.0 shadow pass is opt-in (`ShadowMap.begin/draw_mesh/end` + `set_shadow`)
and adds one uniform matrix + 9 texture taps to the lit-mesh fragment shader;
the three bench scenes never bind a shadow map, so their figures are unchanged.
Re-run of `blood run --release gpu3d.main -- --bench` at v0.6.0 (same M4
1280×880, 30 frames after 3 warm-up):

```
clear  target=1280x880 frames=30 wall_ms avg=0.386979... gpu_ms avg=0.019868... fps=2584.12
points n=200000 ... wall_ms avg=2.973 min=2.569 max=5.970 gpu_ms avg=2.501 fps=336.36 gate_30fps=true
points n=280000 ... wall_ms avg=2.785 min=2.640 max=3.600 gpu_ms avg=2.432 fps=359.01 gate_30fps=true
mesh tris=51200 verts=25921 tex=256x256 ... lit_pixels=231635 wall_ms avg=0.3465 min=0.2905 max=1.2625 gpu_ms avg=0.0980 fps=2885.83 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Example render `blood run --release gpu3d.main` is byte-identical (4,591 bytes,
FNV-1a `11055441112470911195`). The consumer-side shadow-pass cost (2048² map,
~500 caster triangles) is measured in the app's `BENCH-VIEWS.md` (Wave 6b.2).

## v0.12.0 results — material v2 + instancing (fresh workspace copy)

v0.12.0 adds the material model v2 (derivative-TBN normal maps, GGX sun
specular + metallic, analytic sky environment + Fresnel, foliage translucency)
and instanced draws (`InstanceBatch`, `draw_mesh_instanced`, instanced shadow
and AO depth passes). Two new gated scenes were added; all earlier scenes are
unchanged in code and still pass.

- **material studio** — 10 draws at 1280×880 `Srgba8` (brick wall with
  generated normal map, ground, 4 roughness spheres 0.08/0.25/0.5/0.85, one
  mirror-ish glass sphere, 5 cutout leaf cards; sun + hemi + analytic sky env).
  The same geometry/albedo/look is drawn twice: **v0.11 Lambert baseline**
  (`MeshOpts.default()` + albedo/tint only) and **material v2** (normal map,
  GGX specular, env reflection, translucency). 30 frames + 3 warm-up.
- **instancing** — 4 procedural tree variants × 50 instances = 200 trees,
  1,008 tris per tree (201,600 tris total; 8-sided trunk 48 tris + 240 crossed
  leaf-card clusters 960 tris), 1280×880, material v2 bark + leaf-card
  materials, camera eye `(0,3.2,9)` → target `(0,3.4,-22)`. **per-tree mode**
  issues 400 draw calls (2 per tree: bark + cards) with `opts.model`; **instanced
  mode** uploads one 20-float record per tree into 4 `InstanceBatch`es and
  issues 8 draw calls (4 bark + 4 cards). 30 frames + 3 warm-up; GPU ms from
  `rt.gpu_ms_last()`, wall from `std.perf.now_ns()` around the frame.

Fresh workspace copy (`rsync` of plasma excl. `.git`/`.blood`, fresh `gpu3d/`),
release build, Apple M4 / macOS 27.2.1 / Blood 0.0.19, 2026-12-26:

### Raw output (v0.12.0, fresh workspace copy)

```
material studio draws=10 target=1280x880 frames=30 v0.11_lambert_wall_ms=0.4048986 v0.11_lambert_gpu_ms=0.12030416401103139 material_v2_wall_ms=0.6298388666666667 material_v2_gpu_ms=0.3101291658822447 delta_wall_ms=0.22494026666666667 delta_gpu_ms=0.18982500187121332 lambert_fps=2469.75415573183 v2_fps=1587.7076708402562 gate_30fps=true
instancing trees=200 variants=4 tris_per_tree=1008 total_tris=201600 per_tree_draws=400 instanced_draws=8 target=1280x880 frames=30 per_tree_wall_ms=2.3890472666666667 per_tree_gpu_ms=1.4846777737451096 instanced_wall_ms=1.4816751 instanced_gpu_ms=1.1555000014292698 speedup_gpu=1.2848790756457558 per_tree_fps=418.57690048772304 instanced_fps=674.9117940903509 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

### Reading (v0.12.0)

- Material v2 costs **+0.190 ms GPU / +0.225 ms wall** over the v0.11 Lambert
  baseline on this 10-draw studio (0.120 → 0.310 ms GPU; 2,470 → 1,588 fps), all
  far above the 30 fps gate. The extra cost is the normal-map sample, GGX
  specular, env gradient/Fresnel and translucency terms; draws with neutral
  defaults stay on the exact v0.11 Lambert branch (byte-identical hashes).
- Instancing 200 trees (201,600 tris) cuts 400 draws → 8 draws: **1.28× GPU
  (1.485 → 1.156 ms) and 1.61× wall (2.389 → 1.482 ms; 419 → 675 fps)**. The
  per-tree mode is draw-call bound; at 4 variants × 50 instances the CPU-side
  submission overhead is ~0.9 ms/frame. Both modes are well above 30 fps.
- Parity (tests, 64×64): instanced vs per-instance draws are **0 pixels
  different** for default Lambert, combined material v2 + per-instance tint,
  non-uniform scale, `uv_flip`, and instanced vs per-draw shadow map frames;
  AO depth arrays max abs diff 0.0 (< 1e-4). Thresholds assert ≤ 2 LSB / ≤ 4 px
  headroom for driver rounding.

## v0.13.0 results — material/lighting v3 (material 3 bench scenes)

v0.13.0 adds four bench scenes in `src/bench_v13.blood` (called from
`bench()`), 1280×880 `Srgba8`, 30 frames + 3 warm-ups, Apple M4 / macOS 27.2.1 /
Blood 0.0.19 (2026-12-27):

- **ORM + face-set env + detail overlay** (`mat3_orm_env`) — one full-screen
  lit textured quad (2 tris, 1.13 M fragments; sun + hemi + ambient, specular
  0.6, roughness 0.45, env_reflect 0.8, albedo 64²): v0.12 material v2 with
  analytic env gradient vs v0.13 + ORM 64² + 6×64² face-set atlas vs + detail
  overlay 64² (mesh UV, scale 8, strength 0.2).
- **Wind sway** (`mat3_wind`) — 320,000-triangle / 160,801-vertex UV sphere
  (r 1.6), material v2 lit, `set_time(1.25)`, wind off vs `Wind.new(0.35, 1.4,
  3.0, [1.0, 0.2])`.
- **Full-res contact AO** (`mat3_ao_fullres`) — crease scene (ground + box at
  1280×880 `depth_readable`, `samples = 12`, `radius_m = 0.5`, `strength =
  0.35`, `bias_m = 0.02`), `AoPass.compute` only (no prepass/forward), half-res
  vs `full_res = true`.
- **Pcf.Wide** (`mat3_pcf`) — full-screen lit quad + 1024² shadow map, 9-tap
  `Pcf.Normal` vs 25-tap `Pcf.Wide` (shader shadow visibility lookup).

### Raw output (v0.13.0, canonical gpu3d, release, 120 frames)

```
mat3_orm_env target=1280x880 frames=120 draws_per_frame=8 v012_wall_ms=0.6066965083333333 v012_gpu_ms=0.3037791611859575 ormenv_wall_ms=0.6482445 ormenv_gpu_ms=0.33672986707339686 detail_wall_ms=0.6653795250000001 detail_gpu_ms=0.35408159407476586 delta_ormenv_gpu_ms_per_draw=0.004118838235929921 delta_detail_gpu_ms_per_draw=0.002168965875171125 fps=1648.2705706467927 gate_30fps=true
mat3_wind tris=320000 verts=160801 target=1280x880 frames=120 off_wall_ms=0.98399925 off_gpu_ms=0.6182649231050164 on_wall_ms=0.950962525 on_gpu_ms=0.5916802076778064 delta_wall_ms=-0.03303672499999999 delta_gpu_ms=-0.02658471542720997 fps_off=1016.2609371907549 gate_30fps=true
mat3_ao_fullres target=1280x880 frames=120 samples=12 half_wall_ms=0.5429416416666667 half_gpu_ms=0.2756951376795769 full_wall_ms=1.1543138083333335 full_gpu_ms=0.7924885401735082 delta_wall_ms=0.6113721666666668 delta_gpu_ms=0.5167934024939314 full_fps=866.3155484935756 gate_30fps=true
mat3_pcf target=1280x880 frames=120 draws_per_frame=4 map=1024 normal_wall_ms=0.5427639000000001 normal_gpu_ms=0.2581888916514193 wide_wall_ms=0.6543298416666666 wide_gpu_ms=0.3615927154896781 delta_gpu_ms_per_draw=0.0258509559595647 delta_wall_ms_per_draw=0.02789148541666664 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

### Reading (v0.13.0; 3 repeated release runs at 120 frames, plus earlier 30-frame runs)

- **ORM + face-set env + detail overlay** (8 full-screen draws/frame, 1.13 M
  fragments each): per-draw GPU deltas across the 3 stable runs —
  ORM+face-set **−0.0002 / +0.0038 / +0.0041 ms** (≈ **+0.004 ms per draw**,
  +0.03 ms per 8-draw frame), detail overlay **+0.0058 / +0.0026 / +0.0022 ms**
  per draw (≈ **+0.003–0.006 ms**). Far under the ≤ ~0.05 ms target; wall
  frame totals 0.60–0.65 ms (v0.12) vs 0.61–0.65 ms (+env/ORM) vs 0.67 ms
  (+detail), 1,640–1,660 fps. (The earlier 30-frame runs at 0.16–0.25 ms GPU
  were near the timer/DVFS noise floor; 120 frames + 30 warm-ups stabilise the
  measurement.)
- **Wind sway** on 320k tris / 160k verts: repeated `delta_gpu` −0.036 /
  −0.003 / −0.027 ms (30-frame earlier runs: −0.005 / +0.045 / 0.000 / −0.014
  ms) — **within noise at this geometry**; spike 0d measured ≈ **+0.03–0.04 ms
  GPU at ~1M tris** (SE 0.14–0.18), and the app's ~145k-tri tree batch scales
  to ~0.005–0.06 ms. Host was otherwise idle. Gate PASS (~1,000 fps).
- **`Ao.full_res`** at 1280×880, 12 samples, `AoPass.compute` only, 120 frames:
  half-res **0.266–0.276 ms GPU** / 0.530–0.543 ms wall; full-res
  **0.792–0.795 ms GPU** / 1.152–1.160 ms wall; delta **+0.517–0.529 ms GPU /
  +0.611–0.630 ms wall** (full pass range across all runs 0.64–0.85 ms GPU).
  The spike's 0.8–2.8 ms + headroom estimate covered app-scale geometry; this
  isolated crease pass sits at the low end. Memory: full-res raw+blur RGBA16F
  at 1280×880 adds ~13.5 MB (total ~27 MB). Day-only use keeps the app's ~5 ms
  day GPU headroom comfortable (full chain = prepass + AO + forward).
- **Pcf.Wide** full-screen lit quad, 1024² shadow map, 4 draws/frame: per-draw
  GPU delta **+0.016 / +0.026 / +0.027 ms** (≈ **+0.023 ms/draw**, +0.09 ms
  for the 4-draw frame; wall +0.018–0.029 ms/draw). The spike's app-scale
  measurement (4096² map, real shadowed geometry, day scene 2.6 → 2.9 ms GPU)
  measured **+0.3 ms GPU**; dusk/night are 0 because the shadow pass and
  shader lookup are gated off. Gate PASS.
- All four scenes gate PASS (≥ 30 fps wall); the complete bench (v0.1–v0.13)
  ends `gate: PASS (all scenes >= 30 fps wall at 1280x880)`.
- Synthetic caveat: these micro-scenes isolate shader/compute cost; the app's
  day/dusk/night wall times are dominated by scene geometry, CPU sky/terrain
  build and sync overhead (Wave 10 spike 0e), not by these deltas.

## v0.13.1 results — detail-texture normal-perturbation mode

v0.13.1 extends the `mat3_orm_env` scene (`src/bench_v13.blood`) with a fifth
timed draw group: the same 64² detail tile bound with `detail_normal = true`,
`detail_scale = 8`, `detail_strength = 0.6` (8 full-screen draws/frame,
1280×880, 120 frames + 30 warm-ups, Apple M4 / macOS 27.2.1 / Blood 0.0.19,
2026-12-27). Release bench gate PASS.

Raw output (canonical gpu3d, release, 120 frames):

```
mat3_orm_env target=1280x880 frames=120 draws_per_frame=8 v012_wall_ms=0.7030705166666666 v012_gpu_ms=0.3968006979751711 ormenv_wall_ms=0.6578844 ormenv_gpu_ms=0.35191736921357614 detail_wall_ms=0.7091312583333333 detail_gpu_ms=0.3944590241493036 detail_norm_wall_ms=0.72810735 detail_norm_gpu_ms=0.4363020814101522 delta_ormenv_gpu_ms_per_draw=-0.005610416095199369 delta_detail_gpu_ms_per_draw=0.005317706866965935 delta_detail_norm_gpu_ms_per_draw=0.005230382157606073 fps=1422.3324350750877 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Reading: the detail-normal draw costs **≈ +0.005 ms GPU per draw** over the
luma-overlay draw in this run (`delta_detail_norm_gpu_ms_per_draw=+0.0052`;
the luma-overlay delta vs ORM+env was `+0.0053`), i.e. within the same
shader-cost band as the luma overlay and far below the 30 fps gate (~1,420 fps
for 8 full-screen draws). The extra work is one `dfdx/dfdy` pair (world XZ
frame only in world-UV mode) and a normalize; the material-v2 branch is
already taken with ORM/normal/env enabled in this scene. Repeated runs are
timer-noise-bound; direction and magnitude match the luma overlay. Defaults
(`detail_normal = false`) take the exact v0.13.0 path (pinned hashes intact).

## v0.14.0 results — SSR scene-post, detail layer B + parallax, wind flutter

`src/bench_v14.blood` (wired into `bench()`): `b4_ssr` renders the spike-0a
scene (1280×880, RGBA16f 4× MSAA `depth_readable`, ground + glass tower
`ssr = true` + 4 colored blocks + 6-face 64² env atlas, 6 draws/frame) and
times interleaved A (scene + `PostChain.process`) / B (scene + `SsrPass.compute`
+ `PostChain.process_ssr`) blocks (3 blocks × 20 frames, 8 warm pairs, median
of blocks) for `steps` 12, 24, 48. `b4_parallax` times V0 (detail A normal),
V1 (+layer B scale 6 strength 0.6), V2 (V1 + parallax 0.06 @ 8 taps), V3
(V1 + parallax 0.06 @ 16 taps) at 8 full-screen draws/frame (25 frames × 3
blocks). `b4_flutter` times 576 instanced cutout leaf cards (4 instanced
draws/frame) plain / sway / sway+flutter at fixed `t = 1.25`.

Host: macOS arm64 (Apple M4), Blood 0.0.19, 2026-12-27, **load1 3.13 (run 1)
and 2.87 (run 2)** — the quiet-host threshold (< 2.0) was not met because
sibling work was running; gpu3d's GPU in-buffer ms (MTLCommandBuffer
GPUStartTime/EndTime) is the stable signal (0.01–0.02 ms repeats), wall/fps
is reported with that caveat. Release bench gate PASS in both runs
(every scene ≥ 30 fps wall).

Raw v0.14 lines (run 1, load 3.13):

```
v14_ssr target=1280x880 frames=20 blocks=3 steps=12 base_frame_gpu_ms=0.8642854518257082 base_frame_wall_ms=1.654200049999999 ssr_frame_gpu_ms=1.0257250047288835 ssr_frame_wall_ms=2.0191939999999997 ssr_pass_gpu_ms=0.10027293465100229 post_ssr_gpu_ms=0.552014575805515 delta_gpu_ms=0.16143955290317535 delta_wall_ms=0.3649939500000008 ssr_frame_fps=495.2471134521993 gate_30fps=true
v14_ssr target=1280x880 frames=20 blocks=3 steps=24 base_frame_gpu_ms=0.8371499774511904 base_frame_wall_ms=1.5584207500000007 ssr_frame_gpu_ms=1.00223544286564 ssr_frame_wall_ms=1.9956895500000007 ssr_pass_gpu_ms=0.20565418526530266 post_ssr_gpu_ms=0.5084479169454426 delta_gpu_ms=0.16508546541444957 delta_wall_ms=0.4372688 ssr_frame_fps=501.0799400137159 gate_30fps=true
v14_ssr target=1280x880 frames=20 blocks=3 steps=48 base_frame_gpu_ms=0.8417541743256152 base_frame_wall_ms=1.5676521500000002 ssr_frame_gpu_ms=1.067635416984558 ssr_frame_wall_ms=2.0575249499999995 ssr_pass_gpu_ms=0.1931645965669304 post_ssr_gpu_ms=0.5920833325944841 delta_gpu_ms=0.22588124265894294 delta_wall_ms=0.4898727999999992 ssr_frame_fps=486.02083780320635 gate_30fps=true
v14_parallax target=1280x880 frames=25 draws=8 v0_gpu_ms=0.35874000284820795 v1_layerB_gpu_ms=0.44191332068294287 v2_par8_gpu_ms=0.420415005646646 v3_par16_gpu_ms=0.5652933148667216 delta_layerB_gpu_ms_per_draw=0.010396664729341865 delta_par8_over_v1_gpu_ms_per_draw=-0.0026872893795371056 delta_par16_over_v1_gpu_ms_per_draw=0.015422499272972345 v3_wall_ms=0.9230666800000005 v3_fps=1083.3453548556206 gate_30fps=true
v14_flutter target=1280x880 frames=25 cards=576 draws=4 plain_gpu_ms=0.28223499190062284 sway_gpu_ms=0.31790165696293116 flutter_gpu_ms=0.3392566740512848 delta_sway_gpu_ms_per_draw=0.008916666265577078 delta_flutter_gpu_ms_per_draw=0.014255420537665486 flutter_wall_ms=0.6485117200000001 flutter_fps=1541.9921786455916 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Raw v0.14 lines (run 2, load 2.87):

```
v14_ssr ... steps=12 delta_gpu_ms=0.1252542424481362 delta_wall_ms=0.3638372999999999 ssr_pass_gpu_ms=0.09353749337606132 post_ssr_gpu_ms=0.5460458225570619 ssr_frame_fps=512.3689318642316
v14_ssr ... steps=24 delta_gpu_ms=0.14769999543204904 delta_wall_ms=0.39532700000000065 ssr_pass_gpu_ms=0.234181247651577 post_ssr_gpu_ms=0.49844375462271273 ssr_frame_fps=498.9548268503259
v14_ssr ... steps=48 delta_gpu_ms=0.3208895504940301 delta_wall_ms=0.7256333499999994 ssr_pass_gpu_ms=0.24417498498223722 post_ssr_gpu_ms=0.6374812393914908 ssr_frame_fps=404.78216941020264
v14_parallax v0_gpu_ms=0.6652583368122578 v1_layerB_gpu_ms=0.5144116561859846 v2_par8_gpu_ms=0.5155233293771744 v3_par16_gpu_ms=0.6020799838006496 delta_layerB_gpu_ms_per_draw=-0.018855835078284144 delta_par8_over_v1_gpu_ms_per_draw=0.00013895914889872074 delta_par16_over_v1_gpu_ms_per_draw=0.010958540951833129 v3_wall_ms=0.9584215600000001 v3_fps=1043.382204381963
v14_flutter plain_gpu_ms=0.24574167095124722 sway_gpu_ms=0.3091549826785922 flutter_gpu_ms=0.3935150010511279 delta_sway_gpu_ms_per_draw=0.015853327931836247 delta_flutter_gpu_ms_per_draw=0.036943332524970174 flutter_wall_ms=0.7110483200000001 flutter_fps=1406.3741828403447
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Reading (v0.14.0):

- **SSR** delta GPU median **+0.13–0.16 ms (12 steps)**, **+0.15–0.17 ms (24)**,
  **+0.22–0.32 ms (48)** vs the base scene+post frame at 1280×880; SSR pass
  alone 0.09–0.24 ms GPU, post_ssr 0.50–0.64 ms (vs post 0.55–0.59 ms — the
  extra composite sample is noise). Gate ≤ **+0.7 ms** day GPU PASS with
  headroom; step count is not the bottleneck (early-out/binary refine; 12
  steps is the Phase 1 default). Off path max diff 0 (test).
- **Detail layer B** ≈ **+0.010 ms GPU per draw** (run 1; run 2 −0.019 within
  noise), **8-tap parallax** −0.003 / +0.000 ms per draw (≈ free), **16-tap**
  +0.011–0.015 ms per draw; 8 full-screen draws/frame → +0.01–0.12 ms/frame
  (spike 0a: worst block +0.029 ms/draw = +0.23 ms/frame at 8 draws). Vision
  sheet (`tests/out/wave11_detail_*.png`): deeper brick/mortar relief at ~43°
  oblique; some ghosting at the steepest tilt; 8 taps recommended.
- **Flutter** sway +0.009–0.016 ms/draw, flutter +0.014–0.037 ms/draw on 576
  instanced cards (4 draws/frame) — within spike measurement noise; per-draw
  GPU cost is effectively zero.
- **Contact shadows** (`Ao.full_res`) are not a v0.14 bench scene; spike 0a's
  dapple probe shows contact adds only +0.20 footprint variance / +2 px under
  crowns (the dapple comes from the cutout LOD clamp, not contact) — see the
  `wave11_dapple` test output and KI-58. Bench contact **N/A** in v0.14.
- Quality probes live in `tests/wave11_tests.blood` (printed with
  `blood test . -k wave11 --show-output`): SSR pane luma variance 0.457 → 23.25
  = **50.9×**, max diff 24 DN, 28,647 px > 8 DN, off identical 0; detail A/B
  43/105/90 DN; foliage transmission ON/OFF **1.132** (mask 0 → 0.025, front
  1.000); dapple clamp −1 → 0/1 footprint mean 140.39 → 153.86/153.89 DN, var
  373.0 → 393.5/384.6; `Ao.full_res` +0.20 var / +2 px.
- Caveat: host was loaded (load1 2.87–3.13, not < 2.0), so wall/fps numbers
  carry load noise; GPU in-buffer deltas are stable across runs and are the
  gate evidence. Quiet-host re-run in Phase 5 app integration.


## v0.15.0 results — SSR bilateral full-res upsample, CustomShader texture slots, env capture, softness/look

Host note: the Phase 4.5 child was building the app during these runs (host
busy); the minimal v0.15 scenes below gate on 30 fps wall and report min-of-5
blocks (custom shader) / median-of-3 (SSR) so load noise is bounded. Quiet-host
re-run in Phase 5 app integration.

Raw v0.15 lines (canonical gpu3d v0.15.0, release, 1280×880):

```
v15_ssr_upsample target=1280x880 frames=15 full_res_wall_ms=1.7968667333333335 half_res_wall_ms=1.8184581999999998 full_res_ssr_gpu_ms=0.18424168229103088 half_res_ssr_gpu_ms=0.06736108722786109 delta_ssr_gpu_ms=0.11688059506316979 fps=549.9164072069406 gate_30fps=true
v15_custom_tex target=1280x880 frames=15 plain_gpu_ms=0.04213332819441954 bound_only_gpu_ms=0.042994460090994835 tex1_gpu_ms=0.04933611489832401 tex2_gpu_ms=0.053205566170314945 delta_bind_gpu_ms=0.0008611318965752943 delta_tex1_gpu_ms=0.007202786703904472 delta_tex2_gpu_ms=0.011072237975895405 tex2_wall_ms=0.26798900000000003 fps=3731.4964420181423 gate_30fps=true bind_delta_gate_0p1ms=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Reading (v0.15.0):

- **SSR bilateral full-res upsample** (`full_res_upsample = true`, default) adds
  **+0.117 ms SSR GPU** over the half-res 8-tap fallback at 1280×880 / 12
  steps (`0.184` vs `0.067 ms` for raw+upsample in one command buffer);
  full-res frame wall 1.80 ms vs 1.82 ms (within noise — 550 fps). Cost is
  the full-res blur target (4× the half-res texel count, +3.4 MiB at
  1280×880). **Quality**: test `wave12 SSR` — upsample on vs off max diff
  11 DN / 901 px changed; deterministic (repeat max 0); ReplaceEnv vs Add
  max diff 69 DN / 931 px > 8 DN; un-SSR'd ReplaceEnv scene differs 38 DN
  from Add scene (env omitted on flagged meshes).
- **CustomShader texture slots**: binding 2 textures to a shader that does
  not sample them costs **+0.0009 ms GPU** (within noise; gate ≤ 0.1 ms
  PASS); one sample **+0.007 ms**, two samples **+0.011 ms** at 1280×880
  (1.13 Mpx, 2× 256² clamp textures) — far under the 0.1 ms idle budget.
  One earlier loaded run showed +0.36 ms for the 2-sample shader; the
  min-of-5 re-measure above is the gate figure (that run's `plain` block was
  also 3.6× slower: host contention). **Pixels**: unit test `wave12 custom
  shader` — unbound = white, slot0 red/blue texture → left 164,0,0 / right
  0,0,164, slot1 grey checker darkens bottom half, clearing slot 1 restores,
  appended `U[8]` cloud block changes pixels, Nearest vs Clamp differ at the
  boundary.
- **Env capture 256²** (headless test, `wave12 env capture`): deferred 6-face
  capture **≈ 4.2 ms per face avg, 5.4 ms max** including render + readback
  + `env_atlas_add` + O(1) per-face blur (spike 0G expected 6–7 ms); 128²
  synchronous 6-face capture + blur = **8.2 ms total** (was 118–132 ms
  for the one-frame 128² blur in v0.14). Blur face 64²: radius 8 / 32 =
  **0.18 / 0.23 ms** (O(1) ratio 1.3× for 4× radius; O(r) would be ~4×).
- **Shadow softness**: default 1.0 hash `6017973870074192951` pinned, 2.0 vs
  1.0 max diff 64 DN on 107 px (95 px > 8 DN) — penumbra widens without
  touching lit/shadow interiors.
- **Look grade**: `.None` hash `191192862188001080` pinned (identical to v0.14
  via all 125 prior tests still passing); `.Some(Look.wave12())` vs `.None`
  max diff 10 DN, 4045 px > 2 DN; highlight ceiling 252 → **245 DN** (0.96
  shoulder); `Look.identity()` max diff 0 DN.

## v0.16.0 results — FrameBatch/PassTimings, ProbeAtlas, sky-sampled aerial, ORM-alpha discard, RtScene

Date: 2026-12-28. Release build, offscreen headless Metal, Apple M4, 1280×880,
`src/bench_v16.blood` scenes (10 measured frames per block, 3 warm-up, 3 blocks,
every frame scene reports the **min** across blocks or median-of-3; host was
**loaded by peer agents** at measurement time — numbers below are loaded, not
an idle-host floor). RT scene: 160×160 XZ grid (51,200 tris) + wall (2 tris) =
51,202 tris, 2 parts; 3 refits, min reported; `msl_ms` is the first-call lazy
compile of the separate RT MSL library (cached afterwards). The numbers are a
single loaded run; treat the deltas as upper bounds.

```text
v16_batch target=1280x880 frames=10 unbatched_wall_ms=3.2719291999999998 batched_wall_ms=1.8497042000000001 total_gpu_ms=1.2509791553020477 sum_passes_ms=1.2509791672229766 wait_ms=1.6275665760040283 bubble_ms=0.45741593837738037 supports_ts=true counters_ok=true spans_ok=true spans=13 fps=540.6269824115661 gate_30fps=true
v16_probe target=1280x880 frames=10 off_gpu_ms=0.6726249819621444 on_gpu_ms=0.7976416731253266 delta_gpu_ms=0.12501669116318226 on_wall_ms=1.1280041 fps=886.5216004090764 gate_30fps=true
v16_aerial target=1280x880 frames=10 const_gpu_ms=0.4988166852854192 sky_analytic_gpu_ms=0.4998499993234873 sky_faces_gpu_ms=0.5508958594873548 delta_sky_gpu_ms=0.001033314038068056 sky_analytic_wall_ms=0.8099333 fps=1234.6695709387427 gate_30fps=true
v16_alpha_orm target=1280x880 frames=10 albedo_alpha_gpu_ms=0.5872041801922023 orm_alpha_gpu_ms=0.5947333527728915 delta_gpu_ms=0.007529172580689192 orm_wall_ms=0.8951708999999999 fps=1117.105124842642 gate_30fps=true
v16_rt support=true render_support=true msl_ok=true msl_ms=456.51254200935364 tris=51202 parts=2 as_bytes=4798976 build_ms=6.147791862487793 refit_min_ms=1.32375 refits=3 bound_ok=true rays=0 hits=0
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

Reading (v0.16.0, loaded host — annotated):

- **FrameBatch** (scene + post, 1280×880): unbatched (two commit+wait: target
  end + post end) wall **3.27 ms** → batched (one commit+wait) wall **1.85 ms**
  (≈ −1.42 ms/frame, 1.77× wall); 13 encoder spans. `total_gpu_ms` 1.2510 ms
  = `sum_passes_ms` 1.2510 ms (boundary sampling is additive to 1e-8 ms);
  `wait_ms` 1.628 ms → **bubble = wait − total = 0.457 ms**; supports/counters/
  spans_ok all true. The unbatched column replaces v0.15 per-pass commit+wait
  pairs with one batch; pixel output is byte-identical (test `wave13 frame
  batch…` FNV-1a equal).
- **ProbeAtlas**: off 0.673 ms → on 0.798 ms GPU (**+0.125 ms**, within the
  0B ≤ +0.15 ms gate) on one full-screen lit mesh; 886 fps wall. Atlas is
  32 KiB (`texture_f16` 64×64 RGBA16F).
- **Aerial.sky_sample**: const 0.499 ms; analytic sky **+0.001 ms** (0.500 ms);
  env face-set sky 0.551 ms (**+0.052 ms** vs const, 64² captured faces).
  The face path samples the existing env textures (slots 6/7, sampler 5).
- **alpha_from_orm**: albedo-alpha 0.587 ms → ORM-alpha 0.595 ms GPU
  (**+0.0075 ms**, one ORM fetch replacing the albedo-alpha read for the
  discard test; second sample of the ORM already existed in material v3).
- **RtScene** (loaded): RT support + render support true; separate RT MSL
  library compiles once in **456.5 ms** (lazy, cached); 51,202 tris / 2 parts
  = **4,798,976 B** (93.7 B/tri) BLAS build **6.15 ms**, refit min **1.32 ms**
  (stick to 0R's larger figures for planning: 12–15.5 MiB / 17–37 ms at
  134–174k tris; refit 2.2 ms at 400k); rays/hits 0 (no RT render pass).
  Frame hash before/after RT build is equal (no default-path effect).

## v0.17.0 results — depth_write, pane_sheen, point clamp, shadow extent helpers (loaded, annotated)

Date: 2026-12-29. **Loaded host — annotated, not a quiet-host floor.** These
numbers come from the Wave 14 Phase 0 spikes (0K / 0G / 0S2) on a host shared
with sibling agents (0G host load1 8.6–10.7); v0.17.0 Phase 1a adds **no new
`bench_v17` scene** because every new feature is default-off / byte-identical
to v0.16.0 (144/144 tests pass, all pinned hashes unchanged) and the spikes
already measured the surface. A quiet-host re-measure is owed in the app Phase
3 integration (D2 waiver context). Treat the deltas as upper bounds.

- **`MeshOpts.depth_write` (0K, KI-37 fix):** one cached
  `MTLDepthStencilState` (`LessEqual`, write off) selected per draw from flags
  bit 128 — no per-frame state allocation; default path byte-identical
  (141/141 gpu3d tests at spike time, 0 px on the 134-px seam at the committed
  JD and across 17 JDs, ridge luma std ratios 0.999–1.000 in the app capture).
- **`MeshOpts.pane_sheen` (0G, loaded):** day steady `scene_gpu_ms` min over 5
  ABBA pairs **off 3.1 / on 3.2 ms → ≈ +0.1 ms** at 1280×880 (within noise;
  0 extra triangles, 423,965 both). Angle probe (12×12 m wall, uniform env,
  ORM alpha pane), mean |Δ| DN at strength 1.0: 0° 0.00004 (max 0.33), 45°
  1.26, 70° 23.4, 85° 96.7; ORM alpha 255 (wall) 0.0 DN. Room guard: base max
  207.8 DN → strength 1.6 at 85° max 231.6 DN, px ≥ 235 = 0 (before the guard
  the same case hit 8,096 px). In-app region stats at strength 0.8
  (`glass_closeup` day): grazing slab mean **+16.4 DN** (59.5 % ≥ 12 DN),
  near-normal face **+3.4 DN**, right-tower px ≥ 235 **10 → 10** (max 227 →
  231); off captures byte-identical (hash `23d4ae7f…` etc.).
- **Point size clamp / sanitise (KI-71):** shader-only (two scalar compares +
  one clamp in `g3d_points_vs`), no separate bench scene; measured behaviour
  in `wave14 points` (2048 px cap and NaN/±Inf → 0). Default sizes unchanged.
- **Shadow extent helpers (0S2, loaded):** extent-only path (half-extent
  scaled to ≤ 560 m at ≤ 8°) day + night captures **byte-identical** to HEAD,
  shadow-pass cost **+0.0035 ms**; coverage gate ≥ 2× not met (best 1.65×),
  sun/fill/aureole tuning opt-in app-side. Helpers only — v0.17 defaults stay
  ±280 m.
- **Closure numbers (no code shipped, 0R2 / 0AA2):** RT reflections v2
  NO-GO (Sobel 1.055×/1.062×, vision 3 strict vs SSR 2, depth-EQUAL no-op on
  4× MSAA depth, ideal 3.7/2.3 ms); velocity TAA NO-GO (mullion sharpness
  10.41 vs 11.5, ref diff 6.82 vs 1.5 DN, cost +1.67/+3.29 ms). Recorded as
  KI-74 / KI-75; see the plan rev 3 outcome table.

## v0.18.0 (Wave 14B Phase P1; two new scenes in `src/bench_v18.blood`)

Raw lines from a fresh `BLOOD_NO_VERDICT_CACHE=1 blood test . --release -k "release bench" --show-output`
run on the machine above (host otherwise idle, load1 < 1.5; the bench harness
prints min-of-blocks, so loaded runs read a little higher):

```text
v18_downsample src=1280x880 dst=640x440 box_ms=0.5804832 lanczos2_ms=3.2370668 repeat_diffs=0 gate_30fps=true
v18_rt_trace target=640x440 parts=3 tris=6 material_bytes=786432 hit_bytes=600 shade_ms=0.5824420000000001 reflect_ms=0.6504664 rays=281600 hits=281600 gate_30fps=true
gate: PASS (all scenes >= 30 fps wall at 1280x880)
```

- **`v18_downsample`** — linear-HDR `PostChain.process_downsample` (the SSAA
  path): render 1280×880 `Rgba16f`, downsample to 640×440. **Box2x2 0.58 ms**
  wall (GPU time inside the pass), **Lanczos2 3.24 ms** (the scaled 8-tap-per-axis
  kernel: ~4× the box cost), `repeat_diffs=0` (two consecutive runs of the same
  source are byte-identical through the `Srgba8` readback). For contrast, the
  0AA spike measured SSAA 2× rendering at **+6.6 ms (1× display) / +11.1 ms (2×)**
  before the downsample, so a 1×-display SSAA frame costs ≈ +7.2 ms with the box
  filter.
- **`v18_rt_trace`** — `rt_scene_hits` + `rt_trace` at 640×440 on a 3-part
  (6-triangle) ray-hit scene with 3 textured materials (2× 256² + 1× 256²
  material-array slices = 786,432 B, hit side buffers 600 B):
  **`RtTraceMode.Shade` 0.58 ms**, **`Reflect` 0.65 ms** for 281,600 rays
  (1 ray/pixel + 1 reflection ray/pixel), all hits (the quads fill the frame —
  the ray cost, not the hit rate). Per-ray ≈ 2.1 ns / 2.3 ns on this 6-triangle
  scene — a throughput floor, not a scene-budget number: 0R2 measured
  7.9–10.2 ns/ray on a 161–187k-triangle BVH.
- The **depth-only target** (4.3 MiB at 1280×880) and the **EQUAL depth state**
  cost nothing measurable beyond the depth-only prepass that already exists
  (`v0.8.0` pre-pass ≈ 0.07 ms GPU at 1280×880); the retire queue is a CPU-side
  list (no GPU work).

## v0.19.0 — MRT velocity / TAA v3 / planar hook (loaded, annotated)

Host: Apple M4, 1280×880, `blood run --release gpu3d.main -- --bench`,
**host load average 16.66 / 15.91 / 14.01** (shared machine, min-of-2 blocks ×
5 frames per scene; these are loaded numbers, not a quiet window).

- `v18_downsample` box 0.704 ms, Lanczos2 3.619 ms (repeat_diffs 0).
- `v18_rt_trace` shade 1.193 ms, reflect 1.460 ms (281,600 rays, hits 281,600).
- **`v18_taa` 16-tap Catmull-Rom resolve + ACES chain: 2.282 ms** per frame
  (1280×880, 1×, HDR + velocity target, one mesh; matches the 0AA2 prototype's
  2.26 ms and its +1.67 ms-over-off figure — the resolve is bandwidth-bound).
- **`v18_planar` glass quad: off 1.612 ms, on 1.424 ms (delta −0.187 ms)** —
  the added screen-UV sample + Fresnel is inside the loaded-run noise (one
  texture fetch, no geometry, no extra pass); planar correctness/visuals are a
  Phase S (0P) question, not a cost question.
- Velocity memory: `RG16F` attachment 4.30 MiB at 1280×880. TAA history: two
  `RGBA16F` textures, 17.19 MiB each (34.4 MiB per chain at 1×).

## v0.20.0 — offline compile: binary archive + async RT prewarm (loaded, annotated)

Host: Apple M4, `blood run --release gpu3d.main -- --bench` / fresh release
test, **host load average 3.25 / 3.09 / 3.45** (shared machine, min-of-3).

```text
v020 archive entries=2 archive_bytes=92432 seed_first_rt_ms=1.648 fresh_first_rt_min3_ms=0.874292 loaded_first_rt_min3_ms=0.932209 rays=1024 hits=1024 gate_ok=true
```

- **Archive setup (32×32 RT trace scene, 2 RT PSOs + slice-copy PSO cached):**
  with the macOS system shader cache warm, first-RT setup is ~0.9 ms both with
  and without the archive — the archive's hit is inside that noise at this
  scene size (2 PSOs, 92,432 B archive).
- **Test-host fresh-vs-loaded (wave20 archive test, mesh + RT scenes):** fresh
  context (corrupt archive → compile → save) **116 ms** vs archive-loaded
  context **12 ms**; saved archive **229,056 B**, 3 entries (mesh, RT slice
  copy, RT trace); renders byte-identical (`mesh_hash=12781582643354478725`,
  `rt_hash=10090080778212372813`). The RT MSL library compile itself is
  system-cached after the first run (`rt_msl_compile_ms` 0.17–0.23 ms here;
  0R2's first-ever cold compile measured 252–835 ms).
- **Async RT prewarm (`wave20 async warm`):** sync-path `rt_msl_compile_ms`
  0.69 ms / total warm 0.37 ms on the warm system cache; `rt_warm_begin` →
  poll `Ready` → `rt_trace` hash `10090080778212372813`, identical to the sync
  path. On a cold compile the same path moves the 252–835 ms library compile
  off the first frame by construction (`newLibraryWithSource:completionHandler:`).

## v0.21.0 — MetalFX Spatial / Temporal scalers (loaded, annotated)

Host: Apple M4, `blood run --release gpu3d.main -- --bench`, **host load
average 3.06 / 3.14 / 3.39** (shared machine, min-of-5 after 2 warmups, GPU ms
from each scaler encode's command buffer):

```text
v021 metalfx src=640x440 dst=1280x880 spatial_ms=0.24975 temporal_ms=0.29175 spatial_supported=true temporal_supported=true gate_ok=true
```

- **Spatial 2× upscale** (640×440 Srgba8 → 1280×880): **0.25 ms** GPU.
- **Temporal 2× upscale** (640×440 Rgba16f + depth + RG16F velocity →
  1280×880 Srgba8): **0.29 ms** GPU per frame (no reactive mask; auto-exposure
  off). Both are an order of magnitude under the 16.7 ms 1× gate.
- Memory: inputs are the existing scene targets; the output `metalfx_target` is
  1280×880 RGBA8 sRGB ≈ 4.3 MiB (+ 4.3 MiB private Depth32Float, unused by the
  scalers — allocation kept uniform with other targets).

## v0.22.0 — bindless table + 512² RT material slices (loaded, annotated)

Host: Apple M4, `blood run --release gpu3d.main -- --bench`, **host load
average 3.18 / 3.03 / 3.23** (shared machine, min-of-5 after 2 warmups):

```text
v022 bindless 256_draws_ms fixed=5.59625 bindless=6.177125 rt256_ms=0.06287498772144318 rt512_ms=0.07850001752376556 rays=70400 hits=66440 rays_per_ms_256=1119682.1272060536 rays_per_ms_512=896815.0864257665 mat_bytes_256=262144 mat_bytes_512=1048576 gate_ok=true
```

- **Bindless albedo vs fixed albedo (256 draws of one lit textured quad into
  640×440, one frame):** fixed 5.60 ms, bindless 6.18 ms wall — the bindless
  path does not remove enough fixed-slot binds to win here (albedo is 1 of 12
  texture bindings; argument-buffer + two buffer binds cost more than the one
  skipped `setFragmentTexture` at this scale). Reported as measured; no speed
  win claimed (KI-90).
- **RT material slices, 320×220 Shade pass (70,400 rays):** 256² 0.063 ms
  (**1.12 M rays/ms**, 262,144 B material array) vs 512² 0.079 ms (**0.90 M
  rays/ms**, 1,048,576 B argument-buffer table) — 512² costs ~25% more time
  per ray for 4× the slice resolution (KI-91).
- **View pool:** `MTLTextureViewPool` + view slot → `MTLResourceID` verified on
  this M4 (Metal 4 family, macOS 27.2.1); no classic-draw cost (not used by
  draws yet — hookup lands with the MTL4 encoder work A8).


## v0.23.0 — mesh/object shaders + RT alpha-cutout intersection functions (loaded, annotated)

Host: Apple M4, `blood test . --release -k "release bench" --show-output`, **host
load average 3.75 / 2.97 / 2.94** (shared machine, single bench run; mesh scene
and RT scenes min-of-5 after 2 warmups; RT timings are wall around the
trace pass's commit+wait, matching the v0.18/v0.22 RT lines):

```text
v023 mesh meshlets=1024 classic_ms=0.370084 meshsh_ms=20.372833 rt256_plain_ms=0.266208 rt256_if_ms=0.296125 rt512_plain_ms=0.266583 rt512_if_ms=0.31575 rays=70400 hits_plain=66440 hits_if=33220 rays_per_ms_256_plain=264454.86236326484 rays_per_ms_256_if=237737.44195863232 rays_per_ms_512_plain=264082.85599606874 rays_per_ms_512_if=222961.20348376883 gate_ok=true
```

- **Mesh vs classic (1024 one-quad meshlets, 640×440):** classic indexed
  draw 0.37 ms vs mesh pipeline 20.37 ms wall. The built-in meshlet is a
  single quad per threadgroup (1 object thread + 4 mesh threads), so 1024
  threadgroups pay per-group launch overhead rather than doing work — this is
  an honest negative for one-quad meshlets; use cluster-sized meshlets before
  expects throughput (KI-92). Correctness parity is byte-identical (max diff
  0, same FNV) in `tests/wave23_tests.blood`.
- **RT intersection functions vs plain (320×220, 70,400 rays, 8×8 alpha
  cutout card; 512 of 1024 32² test rays culled by the mask):** 256² plain
  0.266 ms vs IF 0.296 ms (0.264 M vs 0.238 M rays/ms, +11%), 512² plain
  0.267 ms vs IF 0.316 ms (0.264 M vs 0.223 M rays/ms, +18%); hit counter
  drops 66,440 → 33,220 (cutout rays become misses and fall through to the
  clear/env). IF cost is per-trace overhead (function-table + argument-buffer
  setup cached per scene, 2× intersection calls per ray) (KI-93).


## v0.27.0 — memory toolbox (loaded, annotated)

Host: Apple M4, `blood run --release gpu3d.main -- --bench`, **host load average ~1.5–2.5** (shared machine; wall ms for MTLIO, GPU ms for the shared probe):

```text
v027 heap_alias tex=256x256xRGBA16F count=4 heap_bytes=540672 unaliased_bytes=2097152 saved_bytes=1556480
v027 sparse 2048x2048 page_bytes=16384 total_pages=1024 tier=2 heap_pages=8
v027 io_upload bytes=65536 wall_ms=0.427667 spins=3329 match=true throughput_mb_s=146.14174112101236
v027 shared_probe gpu_ms=0.07491663563996553 vals=[1.5,-2.25,0.75,0.5]
```

- **Heap aliasing:** 4 aliased 256×256 RGBA16F targets (512 KiB each = 2,097,152 B unaliased) in one placement heap of 540,672 B → **1,556,480 B saved** (heap allocation granularity: 4 × 512 KiB becomes ~528 KiB).
- **Sparse:** creation/tier/page accounting only — 2048² RGBA8 = 1024 × 16 KiB pages, tier 2, 8-page placement heap; mapped-page data reads zero (KI-97).
- **MTLIO async upload:** 64 KiB README slice → Shared buffer in **0.43 ms wall** from `load_file` to complete (`poll` spins), **146 MB/s**, contents match. Test file (4 KiB) round-trips byte-identical on concurrent and serial queues.
- **Shared buffer:** CPU-written `[1.5, -2.25, 0.75, 0.5]` read directly by a fragment shader as a buffer argument (no blit of the input): GPU probe **0.075 ms**.

## v0.26.0 — MetalFX TemporalDenoised over the G-buffer-lite (loaded, annotated)

Host: Apple M4, `blood run --release gpu3d.main -- --bench`, **host load average ~1.5–2.5** (shared machine; min-of-5 returned GPU ms after a synchronous first call):

```text
v026 mfx_denoised in=640x440 out=1280x880 frames=5 first_gpu_ms=8.014875411987305 min_gpu_ms=2.861999988555908 gate_ok=true
```

- **Denoised scaler cost:** 640×440 → 1280×880 (2× content scale) over the five-attachment G-buffer: **2.86 ms GPU min-of-5**; the first call with `requiresSynchronousInitialization = YES` costs **8.01 ms** (denoiser compile). A 16-frame jitter+velocity+depth+G-buffer sequence is deterministic byte-identical across runs (FNV `8243954438025201965`, centre pixel sum 633 of 765 — non-black).
- Correctness/limits: `tests/wave26_tests.blood` (format/target/size/scale/opts/open-frame typed errors, support + scale-range probes); denoise quality is not judged by this bench — it is plumbing for the RT reflection pass (KI-96).

## v0.25.0 — G-buffer-lite MRT + depth-reprojected RT accumulation (loaded, annotated)

Host: Apple M4, `blood run --release gpu3d.main -- --bench`, **host load average ~1.5–2.5** (shared machine; 1–2 warm-ups + min-of-5 GPU ms via `RenderTarget.gpu_ms_last()`):

```text
v025 gbuffer screen=1280x880 draws=6 off_gpu_ms=0.3751249751076102 on_gpu_ms=0.40241668466478586 delta_ms=0.027291709557175636
v025 rt_accum screen=1280x880 iters=6 accum_gpu_ms=0.04991667810827494
```

- **G-buffer-lite overhead:** 6 overdraw draws of a full-screen textured lit quad into 1280×880 `Rgba16f`: 0.375 ms without G-buffer → 0.402 ms with all five `RGBA16F` attachments (**+0.027 ms**, ~7% on this overdraw-heavy micro-scene; the attachments are 45 MB of private memory).
- **RT accumulation:** one 1280×880 `Rgba16f` depth-reprojected accumulate pass (9-tap neighbourhood statistics + history resample + clamp) **0.050 ms GPU**.
- Correctness numbers (tests): G-buffer quad normal z 1.0 / roughness 0.2998 / diffuse 0.502,0.251,0.125 / specular 0.020; RT accum static 16-frame converged diff 0.022 DN, 0.1°/frame 8-frame pan ghost **1.50 DN** mean (0R3's screen-space blend measured 24.4 DN), hard-cut reset 0.0 DN.

## v0.24.0 — variable-rate rasterization (loaded, annotated)

Host: Apple M4, `blood test . --release -k "release bench" --show-output`, **host load average 3.07 / 3.15 / 3.05** (shared machine; 2 warm-ups + min-of-5 GPU ms from `RenderTarget.gpu_ms_last()`):

```text
v024 vrs screen=1280x880 physical=994x696 overdraw=16 full_gpu_ms=0.5119999404996634 vrs_gpu_ms=0.32683333847671747 ratio=1.5665474730514266 centre_rate=1.0 edge_rate=0.5 gate_ok=true
```

- Rate map `[0.5, 1.0, 0.5]` on both axes over 1280×880 (centre full rate, periphery half rate) → physical **994×696**; 16 overdraw draws of a full-screen textured quad through `g3d_mesh_fs`: full-rate GPU **0.512 ms** vs VRS **0.327 ms** (**1.57×**). The win is fewer fragment invocations in the half-rate periphery — a fragment-bound frame is what VRS targets (without overdraw the frame is ~0.03 ms and ratio noise).
- Correctness is not claimed by this bench: `tests/wave24_tests.blood` shows gradient parity (max 1 DN, mean 0.09 DN at mapped screen coordinates) and byte-identical detach. Same-run `v023` line (load 3.1): `classic_ms=0.371 meshsh_ms=20.496 rt256 0.265→0.304 rt512 0.270→0.313`.

## v0.28.0 — MTL4 command path vs classic CustomShader (loaded, annotated)

Host: Apple M4, `blood test . --release -k "release bench" --show-output`, **host load average 2.65 2.92 2.99** (shared machine; 640×480 fullscreen gradient, 24 timed iterations after 1 warm-up each; wall ms per iteration for encode and commit phases, GPU ms min-of-24):

```text
v028 mtl4_vs_classic size=640x480 iters=24 queue_create_ms=0.781625 shader_compile_ms=87.502958 classic_encode_ms=0.009014041666666667 classic_end_ms=0.2530658333333333 classic_gpu_min_ms=0.017000013031065464 mtl4_encode_ms=0.011383708333333334 mtl4_commit_ms=0.27149825 mtl4_gpu_min_ms=0.029999995604157448 mtl4_pass_min_ms=0.012583333067595959 mtl4_heap_avg_ms=0.02886284717048208 ts_hz=24000000.0
```

- **Queue creation:** 0.78 ms once per queue for `MTL4CommandQueue` + allocator + `MTL4Compiler` + gradient MSL 4.0 library + default `Srgba8` PSO + argument table + 4-view `MTLTextureViewPool` + sampler/white texture + 17-entry timestamp `MTL4CounterHeap`. `shader_compile_ms` is the *classic* `CustomShader` reference compile: 0.15 ms in one run and 87.5 ms in this run (system shader-cache cold/warm variance) — not a comparable metric.
- **Encode (CPU, wall):** classic `begin_frame` + `draw_custom_fullscreen` 0.0090 ms vs MTL4 `begin` + `render_gradient` + `end` 0.0114 ms — no CPU encode win claimed at this size; the value of the MTL4 path is argument tables, residency and commit feedback, not encode throughput.
- **Commit + wait (wall):** classic `end_frame` 0.253 ms vs MTL4 commit with feedback handler 0.271 ms (one semaphore round-trip). **GPU ms (min):** classic 0.017 ms, MTL4 feedback 0.030 ms, counter-heap pass span 0.0126 ms (boundary sampling at relaxed granularity; the heap span is smaller than the feedback window, which includes launch overhead).
- **Timings cross-check** (`tests/wave28_tests.blood`): one command buffer with two 640×480 render passes — feedback 0.49 ms, heap span 0.48 ms, pass spans 0.19 + 0.29 ms (= heap span); 5 repeats all non-zero and sum ≤ total each time; 16-pass cap commit 1.39 ms; 64×48 single pass 0.32 / 0.31 ms; timestamp frequency 24 MHz.
- Correctness: the MTL4 gradient is byte-identical to the classic `CustomShader` (maxdiff 0, ndiff 0 over 64×48, `Rgba16f` target non-zero). Limits: KI-99.

## v0.29.0 — MSL tensor<> 3×3 box blur through the MTL4 compute encoder (loaded, annotated)

Host: Apple M4, `blood test . --release -k "release bench" --show-output`, **host load average 2.65 2.92 2.99** (shared machine; 256×256 float32 tensors, 1 warm-up + 16 timed commit+wait iterations; GPU ms from `MTL4CommitFeedback` and the counter-heap pass mark):

```text
v029 tensor_blur size=256x256 iters=16 queue_ms=0.251625 warm_gpu_ms=0.01900002732872963 gpu_min_ms=0.01754169352352619 gpu_avg_ms=0.018505219602957368 pass_min_ms=0.01575000025331974 host_write_ms=0.145959 host_read_ms=0.21225 maxerr=0.0
```

- **Tensor op cost:** 3×3 edge-clamped box blur over a 256×256 float32 `MTLTensor` (65,536 elements, 256 KiB per tensor, 2 tensors bound through `MTL4ArgumentTable setResource:`): **0.0175 ms GPU min / 0.0185 ms avg** (feedback); first call 0.019 ms after the 0.25 ms queue + tensor-`<>`-library/PSO build; counter-heap pass mark 0.0158 ms. Host copies of the same tensor: write 0.146 ms, read 0.212 ms (CPU memcpy through `replaceSliceOrigin:` / `getBytes:`).
- **Correctness:** output matches the CPU reference exactly (maxerr **0.0**; `tests/wave29_tests.blood` asserts ≤ 1e-4 at 64×48 and at 256×256); byte-identical repeat; a 64×48 run costs 0.021 ms.
- **Residency note:** without the queue's tensor residency set, 256×256 output is all zeros (silent) — the bench and tests run through the bridge, which attaches the committed residency set each blur (KI-100).

## v0.30.0 — combined G-buffer + velocity target and the depth-equal decal pass (loaded, annotated)

Host: Apple M4, `blood run --release gpu3d.main -- --bench` (only the `bench_v30` scene; the full bench was not re-run this round), **host load average 78.56 42.69 23.57** (shared machine, other agents active — treat these as an upper bound). 1280×880 `Rgba16f`, 1 warm-up + 5 frames, 6 overdraw draws per frame; GPU ms from `RenderTarget.gpu_ms_last()` (`GPUStartTime → GPUEndTime`); decal = 1× depth prepass (outside the measured frame) + one depth-equal decal draw into a 4× MSAA `Rgba16f` target:

```text
v030 gb_vel plain=0.7787500508129597/1.2443166924640536 gb=1.3511666329577565/3.322241664864123 gb_vel=1.5529165975749493/2.4234249722212553 delta_vs_gb=0.20174996461719275 delta_vs_plain=0.7741665467619896 decal=0.3375833621248603/0.35051668528467417 draws=6 size=1280x880
```

- **Combined target cost:** G-buffer + velocity in one pass is **+0.20 ms min vs the G-buffer-only target** (+0.77 ms vs the plain colour target) at 6 overdraw draws; the v0.25 G-buffer baseline row measured +0.027 ms for the five attachments alone on its lighter scene, so the extra `RG16F` attachment plus the velocity vertex path is the +0.2 ms. Absolute minima (1.55 ms) move with host load (avg columns are 1.6–2.5× the minima under load 78).
- **Decal pass:** one depth-equal decal draw = **0.34 ms min / 0.35 ms avg** at 1280×880 into a 4× MSAA target, including the per-fragment depth sample + view-z reconstruction (the 1× prepass that produces the gate depth is not counted).
- Determinism: the decal test draws the same frame twice and reads identical RGBA16F; combined-target TAA output is byte-identical to the separate velocity path (12,288 bytes) in `tests/wave30_tests.blood`.

## v0.31.0 — compressed textures (no new scene; opt-in, defaults byte-identical)

No bench scene was added: BC7/BC5/BC4 upload is a first-frame/upload-path
feature whose cost is texture decode + `replaceRegion` per pre-baked level
(measured in the app pass), and every default render path is byte-identical to
v0.30.0 (all 199 prior tests and pinned hashes unchanged). Evidence is the
correctness row instead: BC7/BC5/BC4 solid-block textures render at **PSNR 99.0
dB / max diff 0** against their RGBA8 twins; `.bcn` container round trip 107 B
deterministic; bindless BCn draw max diff 0; RT material slices reject a BCn
source `.UnsupportedFormat`; `normal_xy_only` on-vs-off 0 → 192 DN under a +Z
sun. 203/203 tests. Limits: KI-105..107.

## v0.32.0 — two-cascade shadows + `ToneCurve`/`ToneLook` (no new scene; opt-in, defaults byte-identical)

No new bench scene: both features are opt-in and the default `.AcesR160` /
`cascades = 1` paths are byte-identical to v0.31.0 (all 203 prior tests and
pinned hashes unchanged; 206/206). The cost of a second cascade is one extra
depth encoder + command buffer per shadow pass and +16 MiB at 2048² (KI-109);
the shadow-map GPU time is reported by `ShadowMap.gpu_ms` (sums both passes)
and measured in the app pass, where the cascade A/B lives. Correctness rows:
cascade selection (inside near == near-only map, outside == far-only map, maps
differ by 16 px, shadow 137 DN), config validation, ACES default byte-identical,
AgX ramp monotone 16 → 243 DN, `Some(identity)` == `.None` (diff 0), look diff
54 DN.

## v0.33.0 — decal plane-clip fix, `color_texture`, planar gate (no new scene; defaults byte-identical)

No new bench scene: every default render path is byte-identical to v0.32.0
(all 206 prior tests and pinned hashes unchanged; 214/214). The decal draw cost
is unchanged from v0.30 (0.34 ms min for one depth-equal decal draw at
1280×880, measured on a loaded host — BENCH §v0.30.0); the v0.33 change is the
view-z reconstruction (two row dots instead of two scalar reads, immeasurable)
and an added PSO variant only for decal draws into velocity/combined targets.
The planar gate is three extra comparisons + one texture sample inside the env
branch only when `plane = .Some` and the draw has bit 32768; `plane = .None`
takes the exact v0.32 additive path (no new instructions on non-planar draws).

Correctness rows (`tests/wave33_tests.blood`, 8 tests, release):
`decal_view_z` max err 0.00055 m on a yaw 47° / 30°-down / 50 m camera (the
v0.30 form errs 3.52 m); coplanar decal 1.0, 2ε front/behind 0.0, ε 0.5 1.0;
decal on a velocity target keeps the receiver's velocity (0.05008 bit-equal)
and on a combined target keeps the G-buffer; `color_texture` round trip
124,170,203; planar coplanar 0.01999 (env replacement) vs additive 0.03998,
off-plane 0.3 m / 60° normal 0.0, ε 0.5 admits 0.3 m; mirror matrix involutive,
plane → clip z 0; `set_reflect_pass` flips exactly one winding.

## v0.34.0 — G-buffer deferred ambient / RT glass opt-in / TAA-on-combined verification (no new scene; defaults byte-identical)

No new bench scene: v0.34.0 adds opt-in items only and every default path is byte-identical to v0.33.0 (all 214 prior tests + pinned hashes green). Measured in the headless tests (host shared, Metal M4, release):
- `AoPass.compute_gb` 128×96 (12 hemisphere taps, tangent-plane rule, apply): **warm 0.116 ms**, first call 1.87 ms including the lazy separate-MSL compile; two additional fullscreen passes (gather half-res + apply full-res), history on adds the half-res temporal pass.
- RT reflection receiver (`g3d_mesh_refl_fs`, 48×36 half-res target against a 512²-slice `hi_res` scene): 900 receiver fragments → 900 rays, 900 hits, 1 draw; first call includes the RT-library recompile (signature change in `g3d_rt_shade_hit_bl`), no standalone GPU-ms claim in this wave.
- `use_velocity` honoured (KI-111): velocity-path vs depth-path history max diff 0.114 linear, both-true == velocity-only byte-exact.
- TAA on a single-sample combined G-buffer+velocity target: 6 jittered pan frames mean 191.3 DN, per-frame mean drift < 20 DN, cut reset output == fresh chain frame (max diff 0 DN).
- Slice-source prep: PNG/raw/BC7 decode round trip max diff 1 DN (BC7), identical RT trace output for PNG/raw twins.

## v0.35.0 — planar mirror clip / projection-row fix (no new bench rows)

No new bench scene: v0.35.0 changes only the CPU-side mirror camera math (`oblique_clip` row scale and `plane_in_view` orientation in `src/camera.blood`); every default (`Camera.mirror = .None`) path and every pixel shader is unchanged, so v0.34.0 defaults stay byte-identical and all 225 prior tests and pinned hashes remain green. The caller-side mirror pass renders the same draws with the same textures (its cost is set by the app pass, not by the fixed math); the fixed row adds four `transform_homogeneous` + one division to `Camera.view_projection` per mirror camera. Correctness numbers live in `tests/wave35_tests.blood` and README v0.35.0.
