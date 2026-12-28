# Known Issues & Parity Gaps

`Rust-build123D` is an **experimental, unmaintained** port of `build123d`. Most core direct/algebra, builder, sheet-metal, I/O, and visualization workflows pass, but the following gaps remain open. Forks and PRs addressing any item below are welcome.

## Open Bugs & Behavioral Gaps

1. **Located assembly children dropped on transform/copy**
   - `Shape::with_meta_from` (`crates/b123d-topology/src/types.rs`) and `apply_located_raw` (`crates/b123d-topology/src/shape_core/transforms.rs`) do not propagate `shape.children` across located STEP assembly imports and transforms.

2. **Joint placement & reparenting edge cases**
   - `BuildPart::part()` (`crates/b123d-builder/src/build_part.rs`) can double-apply `placements[0]` to attached joints.
   - `RevoluteJoint::reparent` does not rotate `angle_reference`.
   - Baked-geometry operations copy `JointData::relative_location` without rebasing to the new frame.

3. **Unbounded curve sampling for oriented bounding boxes**
   - `collect_sample_points` (`crates/b123d-topology/src/shape_core/queries.rs`) samples underlying `Geom_Curve` objects without clipping to parameter bounds, affecting OBB results on line segments and planar faces.

4. **Fixed Gauss-Legendre quadrature for BSpline arc length**
   - `curve_arc_length_between` (`crates/b123d-topology/src/one_d/mixin_1d.rs`) uses fixed 4-subinterval Gauss-Legendre quadrature, which can lose precision on long or high-curvature BSplines.

5. **Curve/Face equality and 2D fillet edge cases**
   - `Edge::geom_equal` (`crates/b123d-topology/src/one_d/edge.rs`) omits orientation checks for circles and ellipses.
   - `Face::make_from_wires` does not automatically reverse inner-hole winding or reject all open-wire inputs.
   - Some `Face::fillet_2d` cases fail inside OCCT `ChFi2d`.

## Unported APIs & Ignored Tests

Several integration tests are currently marked `#[ignore]` to document unported APIs, external fixture dependencies, or upstream OCCT 8.0.2 kernel defects:

- Unported APIs: `Wire::geom_equal`, partial-arc `SphereObj`, `Until::{Next, Last, Previous, First}`, `project_to_shape`, `patch_surface`, `curvature_comb`, and related helper methods.
- Pure-Rust `Mesher` intentionally replaces `lib3mf` and therefore omits `lib3mf` library-version reporting.
- External issue `#1621` B-Rep asset (`fillet_vertex_tolerance_1621.brep.gz`) is not bundled in this repository; its test is ignored.
- Upstream OCCT 8.0.2 kernel defects (e.g., seam/boolean issues such as `#1597`) remain ignored where OCCT itself still reproduces them.

## Recently Fixed (Before Initial Release)

- Added contour-index bounds guard (`ic >= 1 && ic <= builder.NbContours()`) in `format_fillet_failure` (`crates/b123d-occt-sys/cpp/b123d_occt/fillet_offset.cc`) to prevent a SIGSEGV when reporting certain failed fillets (notably on notched boxes).
- Fixed all 53 rustdoc intra-doc link warnings across `b123d-core`, `b123d-topology`, `b123d-io`, and `b123d-builder`.
- Bundled `ReliefSingleLineClean-Regular.otf` inside `crates/b123d-text/assets/fonts/` and replaced external test fixture references with inline synthetic fixtures.
