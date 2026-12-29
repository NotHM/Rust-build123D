# Rust-build123D

> [!WARNING]
> **Experimental & Unmaintained**
>
> `Rust-build123D` is an experimental Rust port of Python [`build123d`](https://github.com/gumyr/build123d) backed by a `cxx` C++17 bridge to OpenCASCADE Technology (OCCT 8.0.2).
>
> **Active maintenance is NOT planned for this repository.** Expect rough edges, breaking API gaps, and kernel quirks (see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)).
>
> You are warmly encouraged to:
> - **Fork this repository** to build your own maintained version or experiment with ideas.
> - **Open issues** to report bugs, crashes, or OCCT parity discrepancies.
> - **Submit pull requests** for fixes, docs, examples, or demo project links.
> - **Post feature requests** to help guide community forks.

## Documentation & Method Lookup

- **Documentation Portal (searchable method lookup + cheatsheet + project showcase):**
  https://nothm.github.io/Rust-build123D/
- **Full Rustdoc API Reference:**
  https://nothm.github.io/Rust-build123D/api/build123d/index.html

## Prerequisites

`Rust-build123D` links dynamically against a system installation of **OpenCASCADE Technology (OCCT) 8.0.2** and builds 10 `cxx` C++17 bridge files at compile time.

### macOS (Homebrew)

```bash
brew install opencascade
```

The build script (`crates/b123d-occt-sys/build.rs`) checks `OCCT_PREFIX`, then `/opt/homebrew/opt/opencascade`, `/usr/local/opt/opencascade`, and `/usr`.

### Linux / Custom Prefix

Install OCCT 8.0.2 headers (`include/opencascade/Standard_Version.hxx`) and libraries, then set:

```bash
export OCCT_PREFIX=/path/to/opencascade
```

### Docs-Only Build (No OCCT Required)

```bash
B123D_OCCT_SKIP_CPP_BUILD=1 cargo doc --workspace --no-deps --exclude build123d-parity-harness
```

## Using as a Library

Add the facade crate to your `Cargo.toml`:

```toml
[dependencies]
build123d = { git = "https://github.com/NotHM/Rust-build123D", branch = "main" }
```

### Direct / Algebra Style

```rust
use build123d::prelude::*;

fn main() -> Result<()> {
    let base = Solid::make_box_centered(60.0, 40.0, 6.0)?;
    let flange = Solid::make_box(60.0, 6.0, 30.0)?
        .as_shape()
        .translated((-30.0, 14.0, 3.0))?;
    let joined = base.as_shape().fuse(&flange)?;

    let hole = Solid::make_cylinder(4.0, 20.0, 360.0)?
        .as_shape()
        .translated((0.0, -5.0, -10.0))?;
    let drilled = joined.cut(&hole)?;

    let solid = drilled.solids().first_or_err()?.clone();
    let corners = solid
        .as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Line)
        .filter_by_axis(Axis::Z, 1.0)
        .filter_by_position(Axis::Y, -25.0, -15.0, (true, true))
        .into_vec();

    let bracket = solid.fillet(3.0, &corners)?;
    println!("Volume: {:.4} mm³", bracket.as_shape().volume());
    Ok(())
}
```

### Scoped Builder Style

```rust
use build123d::prelude::*;

fn main() -> Result<()> {
    let bracket = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(60.0, 40.0, 6.0))?;
        p.with_locations(vec![Location::from_position((0.0, 17.0, 18.0))], |p| {
            p.add_object(&BoxObj::new(60.0, 6.0, 30.0))
        })?;
        p.with_locations(vec![Location::from_position((0.0, -5.0, 3.0))], |p| {
            p.add_object_with_mode(&HoleObj::new(4.0, Some(10.0)), Mode::Subtract)
        })?;

        let corners: Vec<Shape> = p
            .edges(Select::All)?
            .filter_by_geom_type(GeomType::Line)
            .filter_by_axis(Axis::Z, 1.0)
            .filter_by_position(Axis::Y, -25.0, -15.0, (true, true))
            .into_vec()
            .into_iter()
            .map(Shape::from)
            .collect();

        fillet(p, &corners, 3.0)?;
        Ok(())
    })?;

    println!("Volume: {:.4} mm³", bracket.as_shape().volume());
    Ok(())
}
```

## Running Tests & Examples

```bash
# Run workspace tests
cargo test --workspace -- --test-threads=8

# Run included examples
cargo run -p build123d --example filleted_bracket
cargo run -p build123d --example sheet_metal_bracket

# Run analytical golden parity harness (16 scenes)
cargo run -p build123d-parity-harness

# Run OpenSCAD vs Rust high-detail wheel assembly benchmark (requires OpenSCAD)
./benchmarks/wheel_assembly/run_benchmark.sh
```

See [`benchmarks/wheel_assembly`](benchmarks/wheel_assembly/README.md) for the measured OpenSCAD (Manifold/CGAL) vs `Rust-build123D` (OCCT 8.0.2) comparison and feature breakdown.

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| [`build123d`](crates/build123d) | Top-level facade crate and `prelude` re-export |
| [`b123d-occt-sys`](crates/b123d-occt-sys) | Type-safe `cxx` C++17 bridge to OpenCASCADE Technology 8.0.2 |
| [`b123d-core`](crates/b123d-core) | Enums, constants, SE(3) geometry, materials, colors, errors, bin packing |
| [`b123d-text`](crates/b123d-text) | Font discovery (`fontdb`), shaping (`rustybuzz`), glyph outlines, bundled single-line font |
| [`b123d-topology`](crates/b123d-topology) | B-Rep topology kernel (`Vertex`, `Edge`, `Wire`, `Face`, `Shell`, `Solid`, `Compound`, UV offset/write) |
| [`b123d-builder`](crates/b123d-builder) | Scoped builders (`BuildPart`, `BuildSketch`, `BuildLine`, `BuildSheet`), objects, ops, sheet metal, joints, drafting |
| [`b123d-io`](crates/b123d-io) | STEP, IGES, BREP, STL, glTF/GLB PBR, pure-Rust 3MF (`Mesher`), DXF, SVG, `brep_from_stl` |
| [`b123d-viz`](crates/b123d-viz) | VTK XML PolyData (`.vtp`) and offline HTML 3D preview export |
| [`build123d-parity-harness`](crates/build123d-parity-harness) | Analytical golden differential test scenes |

## Known Limitations

See [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) for open parity gaps, ignored test categories, and OCCT kernel caveats.

## Contributing & Demo Projects

See [`CONTRIBUTING.md`](CONTRIBUTING.md). To add your project to the [Demo Projects Showcase](https://nothm.github.io/Rust-build123D/#showcase), open an issue using the **Showcase Project** template or submit a PR editing [`docs/projects.json`](docs/projects.json).

## License & Attribution

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

- Ported from [`build123d`](https://github.com/gumyr/build123d) (Apache-2.0, Roger Maitland and contributors), originally derived in part from [CadQuery](https://github.com/CadQuery/cadquery) (Apache-2.0).
- Dynamically links against [OpenCASCADE Technology (OCCT)](https://dev.opencascade.org) (LGPL-2.1 with OCCT Exception 1.0).
- Bundles `ReliefSingleLineClean-Regular.otf` under the SIL Open Font License 1.1 (see `crates/b123d-text/assets/fonts/OFL.txt`).
