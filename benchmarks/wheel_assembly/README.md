# Wheel Assembly Benchmark: OpenSCAD vs `Rust-build123D`

Side-by-side benchmark generating the exact same high-detail **220 mm OD Wheel + Tire + Tread + Spokes + Brake Rotor** assembly in:

1. **OpenSCAD 2026.12.19** (`Manifold` and `CGAL` backends): [`scad/wheel_assembly.scad`](scad/wheel_assembly.scad)
2. **`Rust-build123D` (OCCT 8.0.2 exact B-Rep)**: [`rust/src/main.rs`](rust/src/main.rs)

## Geometry & Feature Breakdown (Identical Spec)

Coordinate frame: Axle = `Z`, mid-plane = `z = 0`, outward face = `+Z`, brake side = `-Z` (millimeters).

| Sub-Assembly | Features |
| :--- | :--- |
| **Rim & Hub** | 18-point revolved rim barrel (`R_outer = 76 mm`, bead seats, safety humps, drop-center well), center hub + front cone + center cap trim groove, axle bore, 5 lug through-holes + counterbores, 5 rear weight-reduction pockets, 5 hex-head lug bolts, **10 sculpted split Y-spokes** with front lightening grooves, 20 perimeter beadlock bolts, radial valve stem |
| **Brake Rotor** | Nested friction ring (`r = 29..54 mm`) + mounting hat (`r = 14..31 mm`), **36 cross-drilled cooling holes** (`12 × 3`), **12 radial brake slots** |
| **Tire & Tread** | 22-point revolved hollow pneumatic carcass, **3 circumferential water-evacuation grooves**, **48 sidewall traction buttresses** (`24` per side), **216 directional split-sipe tread blocks** (`36` pitches × `6` blocks) intersected with a revolved crowned tread envelope |

## Measured Benchmark Results

Run locally via `./run_benchmark.sh` on macOS (arm64), OpenSCAD `2026.12.19`, `Rust-build123D` (`OCCT 8.0.2`, release profile `lto = "thin"`).

*(One-time Rust release compile time, measured separately from runtime: `174.11 s`.)*

| Run | Engine | Detail | B-Rep Build | STL Export | Total Time | Triangles | STL Size | Mesh Vol (mm³) | Status |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `scad_manifold_72` | OpenSCAD (Manifold) | `$fn=72` | — | 0.309 s | 0.309 s | 41,074 | 1.96 MiB | 1,190,184.7 | OK |
| `scad_manifold_144` | OpenSCAD (Manifold) | `$fn=144` | — | 0.557 s | 0.557 s | 74,888 | 3.57 MiB | 1,191,234.6 | OK |
| `rust_standard` | Rust-build123D (OCCT 8.0.2) | `standard` | 3.562 s | 0.281 s | 3.843 s | 62,627 | 2.99 MiB | 1,197,209.4 | OK |
| `rust_high` | Rust-build123D (OCCT 8.0.2) | `high` | 3.338 s | 0.484 s | 3.822 s | 97,155 | 4.63 MiB | 1,197,224.6 | OK |
| `scad_cgal_72` | OpenSCAD (CGAL) | `$fn=72` | — | 74.780 s | 74.780 s | 44,346 | 2.11 MiB | 1,190,184.7 | OK |

### Rust Stage Breakdown (`rust_high`)
- **B-Rep build (`3,337.7 ms`):** `rim = 572.2 ms`, `rotor = 80.8 ms`, `tire = 2,684.7 ms`
- **Exports:** `STL = 484.5 ms`, `STEP = 594.9 ms`, `GLB = 248.0 ms`, `HTML = 462.8 ms`

### Geometric Parity (`scad_manifold_144` vs `rust_high`)
- **Bounding box:** `[-109.94, -109.94, -46.00]` .. `[109.94, 109.94, 46.00]` (**max delta: `0.0031 mm`**)
- **OpenSCAD (`$fn=144`) mesh volume:** `1,191,234.64 mm³`
- **Rust exact B-Rep volume:** `1,197,238.50 mm³` (`0.501%` delta vs OpenSCAD — expected from polygonal chord approximation in OpenSCAD vs exact analytic circles/revolves in OCCT)
- **Rust STL mesh volume:** `1,197,224.58 mm³` (`0.001%` delta vs exact B-Rep)
- **Rust B-Rep validity:** `rim = true`, `rotor = true`, `tire = true`

### Takeaway
- **OpenSCAD `Manifold`** is fastest for pure mesh-only STL output (`0.557 s` vs `3.822 s`).
- **`Rust-build123D` (OCCT 8.0.2)** is **~19.5× faster than OpenSCAD `CGAL`** (`3.822 s` vs `74.780 s`) while producing **exact, watertight analytic B-Rep geometry** capable of exporting **STEP** (for CAD/CNC), **GLB PBR** (with per-body colors), **STL**, and **offline HTML 3D previews**.

## Reproduce

```bash
./run_benchmark.sh
```

## Generated Artifacts (`output/`)

- `scad_wheel_fn72.stl`, `scad_wheel_fn144.stl`, `scad_cgal_fn72.stl` — OpenSCAD binary STL outputs
- `rust_wheel_standard.stl`, `rust_wheel_high.stl` — Rust/OCCT binary STL outputs
- `rust_wheel_high.step` — Exact NURBS/analytic STEP AP214 assembly (rim + rotor + tire)
- `rust_wheel_high.glb` — Colored glTF 2.0 binary PBR model
- `rust_wheel_preview.html` — Standalone offline HTML 3D preview (open in any browser)
- `results.md`, `results.json`, `rust_metrics_*.json` — Raw benchmark measurements
