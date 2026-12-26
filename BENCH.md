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

## Commands

```sh
export PATH="$HOME/.blood/bin:$PATH"
cd ~/Projects/plasma/gpu3d

# release bench report + gate (exit 0 = PASS), run inside the Plasma workspace
blood run --release gpu3d.main -- --bench

# the same bench as a gated release test
blood test . --release -k "release bench" --show-output
```

## Results (four release runs)

| Scene | wall ms avg (min–max) | GPU ms avg | fps (wall) | Gate ≥ 30 fps |
| --- | --- | --- | --- | --- |
| clear (baseline) | 0.35 – 0.55 | 0.06 – 0.15 | 1,826 – 2,864 | — |
| points 200,000 | 2.22 – 2.81 (1.95 – 4.18) | 1.80 – 2.38 | 356 – 451 | PASS (~12–15×) |
| points 280,000 | 2.95 – 3.19 (2.67 – 5.74) | 2.54 – 2.78 | 313 – 339 | PASS (~10–11×) |
| mesh 51,200 tris + 256² tex | 0.31 – 0.37 (0.22 – 2.10) | 0.061 – 0.096 | 2,675 – 3,220 | PASS (~89–107×) |

All runs: `gate: PASS (all scenes >= 30 fps wall at 1280x880)`.

### Raw output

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

**PASS** — 200k points ≈ 356–451 fps, 280k points ≈ 313–339 fps, 51.2k-tri
textured mesh ≈ 2.7–3.2k fps wall at 1280×880; all well above the 30 fps
interactive target.
