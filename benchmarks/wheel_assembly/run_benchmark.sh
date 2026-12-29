#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCAD_FILE="$SCRIPT_DIR/scad/wheel_assembly.scad"
RUST_MANIFEST="$SCRIPT_DIR/rust/Cargo.toml"
RUST_BIN="$SCRIPT_DIR/rust/target/release/wheel-benchmark"
OUT_DIR="$SCRIPT_DIR/output"

mkdir -p "$OUT_DIR"

echo "=== 1. Building Rust benchmark binary (release) ==="
t0=$(python3 -c 'import time; print(time.perf_counter())')
cargo build --release --manifest-path "$RUST_MANIFEST"
t1=$(python3 -c 'import time; print(time.perf_counter())')
RUST_BUILD_S=$(python3 -c "print(f'{$t1 - $t0:.2f}')")
echo "Rust release compile time (separate from runtime): ${RUST_BUILD_S}s"

echo ""
echo "=== 2. Running OpenSCAD & Rust benchmarks + STL analysis ==="
python3 - "$SCAD_FILE" "$RUST_BIN" "$OUT_DIR" "$RUST_BUILD_S" <<'PY'
import json
import math
import pathlib
import struct
import subprocess
import sys
import time

scad_file = sys.argv[1]
rust_bin = sys.argv[2]
out_dir = pathlib.Path(sys.argv[3])
rust_build_s = float(sys.argv[4])

def analyze_binary_stl(path: pathlib.Path) -> dict:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL too small: {path}")
    tri_count = struct.unpack_from("<I", data, 80)[0]
    expected_len = 84 + tri_count * 50
    if len(data) != expected_len:
        raise ValueError(f"STL size mismatch for {path}: got {len(data)}, expected {expected_len}")

    xmin = ymin = zmin = float("inf")
    xmax = ymax = zmax = float("-inf")
    vol6 = 0.0

    # Parse 50-byte records: 12B normal + 36B vertices + 2B attr
    for off in range(84, expected_len, 50):
        x0, y0, z0, x1, y1, z1, x2, y2, z2 = struct.unpack_from("<9f", data, off + 12)
        if x0 < xmin: xmin = x0
        if x1 < xmin: xmin = x1
        if x2 < xmin: xmin = x2
        if x0 > xmax: xmax = x0
        if x1 > xmax: xmax = x1
        if x2 > xmax: xmax = x2
        if y0 < ymin: ymin = y0
        if y1 < ymin: ymin = y1
        if y2 < ymin: ymin = y2
        if y0 > ymax: ymax = y0
        if y1 > ymax: ymax = y1
        if y2 > ymax: ymax = y2
        if z0 < zmin: zmin = z0
        if z1 < zmin: zmin = z1
        if z2 < zmin: zmin = z2
        if z0 > zmax: zmax = z0
        if z1 > zmax: zmax = z1
        if z2 > zmax: zmax = z2
        # Signed volume of tetrahedron (0, v0, v1, v2) * 6
        cx = y1 * z2 - z1 * y2
        cy = z1 * x2 - x1 * z2
        cz = x1 * y2 - y1 * x2
        vol6 += x0 * cx + y0 * cy + z0 * cz

    return {
        "triangles": tri_count,
        "bytes": len(data),
        "volume_mm3": vol6 / 6.0,
        "bbox_min": [xmin, ymin, zmin],
        "bbox_max": [xmax, ymax, zmax],
    }

rows = []

def run_openscad(name: str, backend: str, detail_fn: int, out_stl: pathlib.Path, timeout_s: int = 90):
    cmd = [
        "openscad",
        f"--backend={backend}",
        "--export-format", "binstl",
        "-D", f"DETAIL_FN={detail_fn}",
        "-o", str(out_stl),
        scad_file,
    ]
    print(f"--> Running {name}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        print(f"    TIMEOUT after {timeout_s}s", flush=True)
        rows.append({
            "name": name,
            "engine": f"OpenSCAD ({backend})",
            "detail": f"$fn={detail_fn}",
            "status": f"TIMEOUT (>{timeout_s}s)",
            "total_ms": timeout_s * 1000.0,
            "brep_ms": None,
            "stl_ms": None,
            "stl": None,
        })
        return
    if proc.returncode != 0:
        print(f"    FAILED ({proc.returncode}): {proc.stderr[-500:]}", flush=True)
        rows.append({
            "name": name,
            "engine": f"OpenSCAD ({backend})",
            "detail": f"$fn={detail_fn}",
            "status": f"ERROR ({proc.returncode})",
            "total_ms": elapsed_ms,
            "brep_ms": None,
            "stl_ms": None,
            "stl": None,
        })
        return
    stl = analyze_binary_stl(out_stl)
    print(
        f"    {elapsed_ms:.1f} ms | {stl['triangles']:,} tris | {stl['bytes']/1024:.1f} KiB | "
        f"vol={stl['volume_mm3']:.1f} mm^3 | bbox={[round(v,2) for v in stl['bbox_min']]}..{[round(v,2) for v in stl['bbox_max']]}",
        flush=True,
    )
    rows.append({
        "name": name,
        "engine": f"OpenSCAD ({backend})",
        "detail": f"$fn={detail_fn}",
        "status": "OK",
        "total_ms": elapsed_ms,
        "brep_ms": None,
        "stl_ms": elapsed_ms,
        "stl": stl,
    })

def run_rust(name: str, detail: str, skip_extra: bool):
    cmd = [rust_bin, "--detail", detail, "--out-dir", str(out_dir)]
    if skip_extra:
        cmd.append("--skip-extra")
    print(f"--> Running {name}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        print(f"    FAILED ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}", flush=True)
        sys.exit(1)
    for line in proc.stdout.strip().splitlines():
        print(f"    {line}", flush=True)
    m = json.loads((out_dir / f"rust_metrics_{detail}.json").read_text())
    stl = analyze_binary_stl(out_dir / m["stl_path"])
    print(
        f"    STL mesh check: {stl['triangles']:,} tris | {stl['bytes']/1024:.1f} KiB | "
        f"mesh_vol={stl['volume_mm3']:.1f} mm^3 (B-Rep vol={m['total_volume_mm3']:.1f} mm^3)",
        flush=True,
    )
    rows.append({
        "name": name,
        "engine": "Rust-build123D (OCCT 8.0.2)",
        "detail": detail,
        "status": "OK",
        "total_ms": m["brep_total_ms"] + m["stl_export_ms"],
        "wall_ms": wall_ms,
        "brep_ms": m["brep_total_ms"],
        "stl_ms": m["stl_export_ms"],
        "rust_metrics": m,
        "stl": stl,
    })

# Run OpenSCAD Manifold (standard & high)
run_openscad("scad_manifold_72", "Manifold", 72, out_dir / "scad_wheel_fn72.stl", timeout_s=90)
run_openscad("scad_manifold_144", "Manifold", 144, out_dir / "scad_wheel_fn144.stl", timeout_s=90)

# Run Rust (standard STL-only timing, high with STEP/GLB/HTML exports)
run_rust("rust_standard", "standard", skip_extra=True)
run_rust("rust_high", "high", skip_extra=False)

# Run OpenSCAD CGAL (standard, capped at 90s)
run_openscad("scad_cgal_72", "CGAL", 72, out_dir / "scad_cgal_fn72.stl", timeout_s=90)

# Geometric parity check between scad_manifold_144 and rust_high
scad_ref = next(r for r in rows if r["name"] == "scad_manifold_144" and r["stl"])
rust_ref = next(r for r in rows if r["name"] == "rust_high" and r["stl"])

bbox_deltas = [
    abs(scad_ref["stl"]["bbox_min"][i] - rust_ref["stl"]["bbox_min"][i]) for i in range(3)
] + [
    abs(scad_ref["stl"]["bbox_max"][i] - rust_ref["stl"]["bbox_max"][i]) for i in range(3)
]
max_bbox_delta = max(bbox_deltas)
vol_scad = scad_ref["stl"]["volume_mm3"]
vol_rust_mesh = rust_ref["stl"]["volume_mm3"]
vol_rust_brep = rust_ref["rust_metrics"]["total_volume_mm3"]
vol_pct_diff = abs(vol_scad - vol_rust_brep) / vol_rust_brep * 100.0
mesh_pct_diff = abs(vol_rust_mesh - vol_rust_brep) / vol_rust_brep * 100.0

print("")
print("=== 3. Geometric Parity Check (scad_manifold_144 vs rust_high) ===")
print(f"Max BBox delta:           {max_bbox_delta:.4f} mm (limit 1.0 mm)")
print(f"OpenSCAD ($fn=144) vol:   {vol_scad:.2f} mm^3")
print(f"Rust STL mesh vol:        {vol_rust_mesh:.2f} mm^3 ({mesh_pct_diff:.3f}% vs B-Rep)")
print(f"Rust exact B-Rep vol:     {vol_rust_brep:.2f} mm^3 ({vol_pct_diff:.3f}% vs OpenSCAD)")
print(f"Rust B-Rep valid flags:   rim={rust_ref['rust_metrics']['rim_valid']}, rotor={rust_ref['rust_metrics']['rotor_valid']}, tire={rust_ref['rust_metrics']['tire_valid']}")

# Save JSON + Markdown summary
results = {
    "rust_release_build_s": rust_build_s,
    "rows": rows,
    "parity": {
        "max_bbox_delta_mm": max_bbox_delta,
        "openscad_fn144_vol_mm3": vol_scad,
        "rust_mesh_vol_mm3": vol_rust_mesh,
        "rust_brep_vol_mm3": vol_rust_brep,
        "scad_vs_rust_brep_pct": vol_pct_diff,
        "rust_mesh_vs_brep_pct": mesh_pct_diff,
    },
}
(out_dir / "results.json").write_text(json.dumps(results, indent=2))

lines = [
    "| Run | Engine | Detail | B-Rep Build | STL Export | Total Time | Triangles | STL Size | Mesh Vol (mm³) | Status |",
    "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
]
for r in rows:
    if r["stl"]:
        brep_str = f"{r['brep_ms']/1000:.3f} s" if r["brep_ms"] is not None else "—"
        stl_str = f"{r['stl_ms']/1000:.3f} s" if r["stl_ms"] is not None else "—"
        tot_str = f"{r['total_ms']/1000:.3f} s"
        tris_str = f"{r['stl']['triangles']:,}"
        size_str = f"{r['stl']['bytes']/(1024*1024):.2f} MiB"
        vol_str = f"{r['stl']['volume_mm3']:,.1f}"
    else:
        brep_str = stl_str = tris_str = size_str = vol_str = "—"
        tot_str = f">{r['total_ms']/1000:.0f} s" if "TIMEOUT" in r["status"] else f"{r['total_ms']/1000:.2f} s"
    lines.append(f"| `{r['name']}` | {r['engine']} | `{r['detail']}` | {brep_str} | {stl_str} | {tot_str} | {tris_str} | {size_str} | {vol_str} | {r['status']} |")

(out_dir / "results.md").write_text("\n".join(lines) + "\n")
print("")
print("\n".join(lines))
print(f"\nSaved full results to {out_dir / 'results.md'} and {out_dir / 'results.json'}")
PY
