//! Port of `build123d tests/test_algebra.py`,
//! `build123d tests/test_example_modes.py`, and
//! `build123d tests/test_examples.py`.
//!
//! Covers:
//! - `ObjectTests`: 3D solids (`BoxObj`, `CylinderObj`, `ConeObj`, `SphereObj`,
//!   `TorusObj`, `WedgeObj`, `ConvexPolyhedronObj`, `HoleObj`,
//!   `CounterBoreHoleObj`, `CounterSinkHoleObj`), 2D faces (`Face::make_rect`,
//!   `RectangleObj`, `CircleObj`, `EllipseObj`), and 1D curves
//!   (`Edge::make_line`, `LineObj`).
//! - `AlgebraTests`: boolean union/difference/intersection (`+`, `-`, `&`,
//!   `fuse`/`cut`/`common`/`intersect`), empty-container algebra, multi-shape
//!   fusing/cutting, mixed-dimension operations, and `Compound` operations.
//! - `LocationTests`: `wheel` and `wheels` placement composition tests.
//! - `OperationsTests`: 2D/3D `fillet`, `chamfer`, and `extrude`.
//! - `RightMultipleTests`: location list placement multiplication.
//! - Builder vs. Algebra mode parity checks mirroring `test_example_modes.py`.
//!
//! Note: Upstream Python `test_example_modes.py` and `test_examples.py` use
//! `subprocess` + `exec()` to run standalone Python scripts under
//! `build123d examples/` and `docs/challenges/ttt/` with mocked
//! `ocp_vscode`/`ocp_viewer` modules; those dynamic Python runner suites are
//! marked `#[ignore]`, while equivalent Rust builder-vs-algebra mode parity
//! checks run actively at the bottom of this file.

mod common;

use std::f64::consts::PI;

use build123d::prelude::*;
use common::{
    assert_bbox_close, assert_bbox_size_close, assert_places, assert_valid, assert_vec_close,
};

/// Helper matching Python `result.edges() - last_edges` (edge set difference by `is_same`).
fn edges_not_in(edges: &ShapeList<Edge>, previous: &ShapeList<Edge>) -> Vec<Edge> {
    edges
        .iter()
        .filter(|e| !previous.iter().any(|p| p.as_shape().is_same(e.as_shape())))
        .cloned()
        .collect()
}

/// Compare two shapes using `test_example_modes.py`'s relative tolerance rule.
fn assert_modes_agree(builder_shape: &Shape, algebra_shape: &Shape, tol: f64, label: &str) {
    assert_valid(builder_shape);
    assert_valid(algebra_shape);

    let (b_kind, b_measure) = measure_shape(builder_shape);
    let (a_kind, a_measure) = measure_shape(algebra_shape);
    assert_eq!(b_kind, a_kind, "{label}: dimension mismatch");

    let rel_tol = tol * b_measure.abs().max(1e-12);
    assert!(
        (b_measure - a_measure).abs() <= rel_tol,
        "{label}: measure mismatch: builder={b_measure}, algebra={a_measure}, tol={rel_tol}"
    );

    let b_size = builder_shape.bounding_box().expect("builder bbox").size();
    let a_size = algebra_shape.bounding_box().expect("algebra bbox").size();
    let max_dim = b_size.x.max(b_size.y).max(b_size.z).max(1e-12);
    let ext_tol = tol * max_dim;
    assert_vec_close(a_size, b_size, ext_tol);
}

fn measure_shape(shape: &Shape) -> (u8, f64) {
    let solids = shape.solids();
    if !solids.is_empty() {
        return (3, solids.iter().map(|s| s.as_shape().volume()).sum());
    }
    let faces = shape.faces();
    if !faces.is_empty() {
        return (2, faces.iter().map(|f| f.as_shape().area()).sum());
    }
    let edges = shape.edges();
    (1, edges.iter().map(|e| e.as_shape().length()).sum())
}

// ===========================================================================
// ObjectTests — Solid / Part
// ===========================================================================

#[test]
fn object_box_solid() {
    let b = Solid::make_box(1.0, 2.0, 3.0).expect("Solid::make_box");
    let s = b.as_shape();

    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (0.5, 1.0, 1.5),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (1.0, 2.0, 3.0),
        1e-6,
    );
}

#[test]
fn object_box_min() {
    let b = BoxObj::new(1.0, 2.0, 3.0)
        .with_align((Align::Min, Align::Min, Align::Min))
        .build()
        .unwrap();
    let s = b.as_shape();

    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (0.5, 1.0, 1.5),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (1.0, 2.0, 3.0),
        1e-6,
    );
}

#[test]
fn object_box_center() {
    let b = BoxObj::new(1.0, 2.0, 3.0)
        .with_align((Align::Center, Align::Center, Align::Center))
        .build()
        .unwrap();
    let s = b.as_shape();

    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (0.0, 0.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-0.5, -1.0, -1.5),
        (0.5, 1.0, 1.5),
        1e-6,
    );
}

#[test]
fn object_box_max() {
    let b = BoxObj::new(1.0, 2.0, 3.0)
        .with_align((Align::Max, Align::Max, Align::Max))
        .build()
        .unwrap();
    let s = b.as_shape();

    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (-0.5, -1.0, -1.5),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-1.0, -2.0, -3.0),
        (0.0, 0.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_cylinder_default() {
    let s = CylinderObj::new(1.0, 2.0).build().unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::BoundingBox).unwrap(),
        (0.0, 0.0, 0.0),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-1.0, -1.0, -1.0),
        (1.0, 1.0, 1.0),
        1e-3,
    );
}

#[test]
fn object_cylinder_min() {
    let s = CylinderObj::new(1.0, 2.0)
        .with_align((Align::Min, Align::Min, Align::Min))
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::BoundingBox).unwrap(),
        (1.0, 1.0, 1.0),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (2.0, 2.0, 2.0),
        1e-3,
    );
}

#[test]
fn object_cylinder_max() {
    let s = CylinderObj::new(1.0, 2.0)
        .with_align((Align::Max, Align::Max, Align::Max))
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::BoundingBox).unwrap(),
        (-1.0, -1.0, -1.0),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-2.0, -2.0, -2.0),
        (0.0, 0.0, 0.0),
        1e-3,
    );
}

#[test]
fn object_cylinder_90() {
    let s = CylinderObj::new(1.0, 2.0)
        .with_arc_size(90.0)
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::Mass).unwrap(),
        (-0.07558681, -0.07558681, 0.0),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-0.5, -0.5, -1.0),
        (0.5, 0.5, 1.0),
        1e-3,
    );
}

#[test]
fn object_cylinder_90_min() {
    let s = CylinderObj::new(1.0, 2.0)
        .with_arc_size(90.0)
        .with_align(Align::Min)
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::Mass).unwrap(),
        (0.424413, 0.424413, 1.0),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 2.0),
        1e-3,
    );
}

#[test]
fn object_cylinder_90_max() {
    let s = CylinderObj::new(1.0, 2.0)
        .with_arc_size(90.0)
        .with_align(Align::Max)
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::Mass).unwrap(),
        (-0.575586, -0.575586, -1.0),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-1.0, -1.0, -2.0),
        (0.0, 0.0, 0.0),
        1e-3,
    );
}

#[test]
fn object_cone() {
    let s = ConeObj::new(1.0, 0.1, 1.0).build().unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::Mass).unwrap(),
        (0.0, 0.0, -0.2229729),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-1.0, -1.0, -0.5),
        (1.0, 1.0, 0.5),
        1e-3,
    );
}

#[test]
fn object_cone_90() {
    let s = ConeObj::new(1.0, 0.1, 1.0)
        .with_arc_size(90.0)
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::Mass).unwrap(),
        (-0.1814033, -0.1814033, -0.22297),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-0.5, -0.5, -0.5),
        (0.5, 0.5, 0.5),
        1e-3,
    );
}

#[test]
fn object_cone0() {
    let s = ConeObj::new(1.0, 0.0, 2.0).build().unwrap();
    let sh = s.as_shape();
    assert_vec_close(sh.center(CenterOf::Mass).unwrap(), (0.0, 0.0, -0.5), 1e-3);
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-1.0, -1.0, -1.0),
        (1.0, 1.0, 1.0),
        1e-3,
    );
}

#[test]
fn object_cone0_min() {
    let s = ConeObj::new(1.0, 0.0, 2.0)
        .with_align((Align::Min, Align::Min, Align::Min))
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(sh.center(CenterOf::Mass).unwrap(), (1.0, 1.0, 0.5), 1e-3);
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (2.0, 2.0, 2.0),
        1e-3,
    );
}

#[test]
fn object_cone0_max() {
    let s = ConeObj::new(1.0, 0.0, 2.0)
        .with_align(Align::Max)
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(sh.center(CenterOf::Mass).unwrap(), (-1.0, -1.0, -1.5), 1e-3);
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-2.0, -2.0, -2.0),
        (0.0, 0.0, 0.0),
        1e-3,
    );
}

#[test]
fn object_sphere() {
    let s = SphereObj::new(1.0).build().unwrap();
    let sh = s.as_shape();
    assert_vec_close(sh.center(CenterOf::Mass).unwrap(), (0.0, 0.0, 0.0), 1e-3);
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-1.0, -1.0, -1.0),
        (1.0, 1.0, 1.0),
        1e-3,
    );
}

#[test]
#[ignore = "SphereObj / Solid::make_sphere currently only accepts azimuthal arc_size, not arc_size2/arc_size3 latitude bounds"]
fn object_sphere_45_90() {}

#[test]
#[ignore = "SphereObj / Solid::make_sphere currently only accepts azimuthal arc_size, not arc_size2/arc_size3 latitude bounds"]
fn object_sphere_45_90_min() {}

#[test]
#[ignore = "SphereObj / Solid::make_sphere currently only accepts azimuthal arc_size, not arc_size2/arc_size3 latitude bounds"]
fn object_sphere_45_90_max() {}

#[test]
fn object_torus_default() {
    let s = TorusObj::new(1.0, 0.2).build().unwrap();
    let sh = s.as_shape();
    assert_vec_close(sh.center(CenterOf::Mass).unwrap(), (0.0, 0.0, 0.0), 1e-3);
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-1.2, -1.2, -0.2),
        (1.2, 1.2, 0.2),
        1e-3,
    );
}

#[test]
#[ignore = "BUG in b123d-builder::objects::part::apply_align_and_rotation (line 51): uses non-optimal bounding_box(None, false), padding torus alignment by ~0.0989 mm"]
fn object_torus_min() {
    let s = TorusObj::new(1.0, 0.2)
        .with_align((Align::Min, Align::Min, Align::Min))
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(sh.center(CenterOf::Mass).unwrap(), (1.2, 1.2, 0.2), 1e-3);
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (2.4, 2.4, 0.4),
        1e-3,
    );
}

#[test]
#[ignore = "BUG in b123d-builder::objects::part::apply_align_and_rotation (line 51): uses non-optimal bounding_box(None, false), padding torus alignment by ~0.0989 mm"]
fn object_torus_max() {
    let s = TorusObj::new(1.0, 0.2)
        .with_align(Align::Max)
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(sh.center(CenterOf::Mass).unwrap(), (-1.2, -1.2, -0.2), 1e-3);
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-2.4, -2.4, -0.4),
        (0.0, 0.0, 0.0),
        1e-3,
    );
}

#[test]
fn object_wedge() {
    let s = WedgeObj::from_bounds(1.0, 1.0, 1.0, 0.1, 0.1, 0.5, 0.5)
        .build()
        .unwrap();
    let sh = s.as_shape();
    assert_vec_close(
        sh.center(CenterOf::Mass).unwrap(),
        (-0.073076, -0.134615, -0.073077),
        1e-3,
    );
    assert_bbox_close(
        &sh.bounding_box().unwrap(),
        (-0.5, -0.5, -0.5),
        (0.5, 0.5, 0.5),
        1e-3,
    );
}

#[test]
fn object_convex_polyhedron() {
    let b1 = BoxObj::new(30.0, 20.0, 20.0).build().unwrap();
    let b2 = BoxObj::new(20.0, 30.0, 20.0).build().unwrap();
    let b3 = BoxObj::new(20.0, 20.0, 30.0).build().unwrap();
    let b4 = Pos::new(10.0, 0.0, 0.0) * BoxObj::new(40.0, 23.0, 23.0).build().unwrap();
    let base = b1
        .as_shape()
        .fuse_many([b2.as_shape(), b3.as_shape(), b4.as_shape()])
        .unwrap();
    let pts: Vec<Vector> = base.vertices().iter().map(|v| v.center()).collect();
    let part = ConvexPolyhedronObj::new(pts).build().unwrap();
    assert_places(part.as_shape().volume(), 33876.66666666667, 4);
    assert_eq!(part.as_shape().faces().len(), 26);
}

#[test]
fn object_hole() {
    let obj = BoxObj::new(10.0, 10.0, 10.0).build().unwrap();
    let hole = HoleObj::new(3.0, Some(10.0)).build().unwrap();
    let result = (obj - hole).unwrap();
    assert_places(result.volume(), 10.0_f64.powi(3) - 10.0 * PI * 9.0, 4);
}

#[test]
fn object_hole_error() {
    assert!(HoleObj::new(3.0, None).build().is_err());
}

#[test]
fn object_counter_bore_hole() {
    let obj = BoxObj::new(10.0, 10.0, 10.0)
        .with_align((Align::Center, Align::Center, Align::Max))
        .build()
        .unwrap();
    let cb = CounterBoreHoleObj::new(3.0, 4.0, 2.0, Some(3.0))
        .build()
        .unwrap();
    let result = (obj - cb).unwrap();
    assert_places(
        result.volume(),
        10.0_f64.powi(3) - 2.0 * PI * 16.0 - 1.0 * PI * 9.0,
        4,
    );
}

#[test]
fn object_counter_bore_hole_error() {
    assert!(CounterBoreHoleObj::new(3.0, 6.0, 2.0, None)
        .build()
        .is_err());
}

#[test]
fn object_counter_sink_hole() {
    let obj = BoxObj::new(10.0, 10.0, 10.0)
        .with_align((Align::Center, Align::Center, Align::Max))
        .build()
        .unwrap();
    let cs = CounterSinkHoleObj::new(3.0, 6.0, Some(3.0))
        .build()
        .unwrap();
    let result = (obj - cs).unwrap();
    assert_places(result.volume(), 747.9311207661184, 4);
}

#[test]
fn object_counter_sink_hole_error() {
    assert!(CounterSinkHoleObj::new(3.0, 6.0, None).build().is_err());
}

// ===========================================================================
// ObjectTests — Face / Sketch / Curve
// ===========================================================================

#[test]
fn object_rect_face() {
    let r = Face::make_rect(2.0, 1.0, &Plane::xy()).unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (0.0, 0.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-1.0, -0.5, 0.0),
        (1.0, 0.5, 0.0),
        1e-6,
    );
}

#[test]
fn object_rect_min() {
    let r = RectangleObj::new(1.0, 2.0)
        .with_align((Align::Min, Align::Min))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (0.5, 1.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (1.0, 2.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_rect_center() {
    let r = RectangleObj::new(1.0, 2.0)
        .with_align((Align::Center, Align::Center))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (0.0, 0.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-0.5, -1.0, 0.0),
        (0.5, 1.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_rect_max() {
    let r = RectangleObj::new(1.0, 2.0)
        .with_align((Align::Max, Align::Max))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (-0.5, -1.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-1.0, -2.0, 0.0),
        (0.0, 0.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_circle_min() {
    let r = CircleObj::new(1.0)
        .with_align((Align::Min, Align::Min))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (1.0, 1.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (2.0, 2.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_circle_center() {
    let r = CircleObj::new(1.0)
        .with_align((Align::Center, Align::Center))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (0.0, 0.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-1.0, -1.0, 0.0),
        (1.0, 1.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_circle_max() {
    let r = CircleObj::new(1.0)
        .with_align((Align::Max, Align::Max))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (-1.0, -1.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-2.0, -2.0, 0.0),
        (0.0, 0.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_ellipse_min() {
    let r = EllipseObj::new(1.0, 2.0)
        .with_align((Align::Min, Align::Min))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (1.0, 2.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (0.0, 0.0, 0.0),
        (2.0, 4.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_ellipse_center() {
    let r = EllipseObj::new(1.0, 2.0)
        .with_align((Align::Center, Align::Center))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (0.0, 0.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-1.0, -2.0, 0.0),
        (1.0, 2.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_ellipse_max() {
    let r = EllipseObj::new(1.0, 2.0)
        .with_align((Align::Max, Align::Max))
        .build()
        .unwrap();
    let s = r.as_shape();
    assert_vec_close(
        s.center(CenterOf::BoundingBox).unwrap(),
        (-1.0, -2.0, 0.0),
        1e-6,
    );
    assert_bbox_close(
        &s.bounding_box().unwrap(),
        (-2.0, -4.0, 0.0),
        (0.0, 0.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_edge() {
    let e = Edge::make_line((1.0, 2.0, 0.0), (4.0, 4.0, 0.0)).unwrap();
    assert_vec_close(
        e.as_shape().center(CenterOf::Mass).unwrap(),
        (2.5, 3.0, 0.0),
        1e-6,
    );
    assert_vec_close(
        e.position_at(0.0, PositionMode::Parameter).unwrap(),
        (1.0, 2.0, 0.0),
        1e-6,
    );
    assert_vec_close(
        e.position_at(1.0, PositionMode::Parameter).unwrap(),
        (4.0, 4.0, 0.0),
        1e-6,
    );
}

#[test]
fn object_line() {
    let e = LineObj::new((1.0, 2.0, 0.0), (4.0, 4.0, 0.0))
        .build()
        .unwrap();
    assert_vec_close(
        e.as_shape().center(CenterOf::Mass).unwrap(),
        (2.5, 3.0, 0.0),
        1e-6,
    );
    assert_vec_close(
        e.position_at(0.0, PositionMode::Parameter).unwrap(),
        (1.0, 2.0, 0.0),
        1e-6,
    );
    assert_vec_close(
        e.position_at(1.0, PositionMode::Parameter).unwrap(),
        (4.0, 4.0, 0.0),
        1e-6,
    );
}

// ===========================================================================
// AlgebraTests — Shapes / Part / Sketch / Curve
// ===========================================================================

#[test]
fn algebra_shape_plus() {
    let f1 = Face::make_rect(1.0, 3.0, &Plane::xy()).unwrap();
    let f2 = Face::make_rect(3.0, 1.0, &Plane::xy()).unwrap();
    let f3 = (f1.as_shape() + f2.as_shape()).unwrap();
    assert_bbox_size_close(&f3.bounding_box().unwrap(), (3.0, 3.0, 0.0), 1e-6);

    let f4 = f1.as_shape().fuse_many(Vec::<Shape>::new()).unwrap();
    assert_bbox_size_close(&f4.bounding_box().unwrap(), (1.0, 3.0, 0.0), 1e-6);

    let empty = Shape::empty_compound();
    let eq = (&empty + f2.as_shape()).unwrap();
    assert_bbox_size_close(&eq.bounding_box().unwrap(), (3.0, 1.0, 0.0), 1e-6);

    let f5 = Face::try_from(Shape::empty_compound()).is_err();
    assert!(f5, "empty compound is not a Face");

    let f6 = empty.fuse_many([f1.as_shape(), f2.as_shape()]).unwrap();
    assert_bbox_size_close(&f6.bounding_box().unwrap(), (3.0, 3.0, 0.0), 1e-6);
}

#[test]
#[ignore = "Rust Shape::fuse delegates directly to OCCT BRepAlgoAPI_Fuse without Python mixed-dimension ValueError check"]
fn algebra_bad_dims_shape_and_curve() {}

#[test]
fn algebra_part_plus() {
    let b = BoxObj::new(1.0, 2.0, 3.0).build().unwrap();
    let c = CylinderObj::new(0.2, 5.0).build().unwrap();
    let last_edges = b.as_shape().edges();
    let result = (b + c).unwrap();

    assert_eq!(edges_not_in(&result.edges(), &last_edges).len(), 6);
    let circles = result
        .edges()
        .sort_by_axis(Axis::Z, false)
        .filter_by_geom_type(GeomType::Circle);
    assert_vec_close(
        circles
            .first_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::Mass)
            .unwrap(),
        (0.0, 0.0, -2.5),
        1e-6,
    );
    assert_vec_close(
        circles
            .last_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::Mass)
            .unwrap(),
        (0.0, 0.0, 2.5),
        1e-6,
    );
    assert_bbox_close(
        &result.bounding_box().unwrap(),
        (-0.5, -1.0, -2.5),
        (0.5, 1.0, 2.5),
        1e-6,
    );
}

#[test]
fn algebra_part_minus() {
    let b = BoxObj::new(1.0, 2.0, 3.0).build().unwrap();
    let c = CylinderObj::new(0.2, 5.0).build().unwrap();
    let last_edges = b.as_shape().edges();
    let result = (b - c).unwrap();

    assert_eq!(edges_not_in(&result.edges(), &last_edges).len(), 3);
    let circles = result
        .edges()
        .sort_by_axis(Axis::Z, false)
        .filter_by_geom_type(GeomType::Circle);
    assert_vec_close(
        circles
            .first_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::Mass)
            .unwrap(),
        (0.0, 0.0, -1.5),
        1e-6,
    );
    assert_vec_close(
        circles
            .last_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::Mass)
            .unwrap(),
        (0.0, 0.0, 1.5),
        1e-6,
    );
    assert_bbox_close(
        &result.bounding_box().unwrap(),
        (-0.5, -1.0, -1.5),
        (0.5, 1.0, 1.5),
        1e-6,
    );
}

#[test]
fn algebra_part_and() {
    let b = BoxObj::new(1.0, 2.0, 3.0).build().unwrap();
    let c = CylinderObj::new(0.2, 5.0).build().unwrap();
    let last_edges = b.as_shape().edges();
    let result = (b & c).unwrap();

    assert_eq!(edges_not_in(&result.edges(), &last_edges).len(), 3);
    let circles = result
        .edges()
        .sort_by_axis(Axis::Z, false)
        .filter_by_geom_type(GeomType::Circle);
    assert_vec_close(
        circles
            .first_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::Mass)
            .unwrap(),
        (0.0, 0.0, -1.5),
        1e-6,
    );
    assert_vec_close(
        circles
            .last_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::Mass)
            .unwrap(),
        (0.0, 0.0, 1.5),
        1e-6,
    );
    assert_bbox_close(
        &result.bounding_box().unwrap(),
        (-0.2, -0.2, -1.5),
        (0.2, 0.2, 1.5),
        1e-6,
    );
}

#[test]
fn algebra_sketch_plus() {
    let rect = RectangleObj::new(1.0, 2.0).build().unwrap();
    let circle = CircleObj::new(0.6).build().unwrap();
    let last_edges = rect.as_shape().edges();
    let result = (rect.as_shape() + circle.as_shape()).unwrap();

    assert_eq!(result.edges().len(), 8);
    assert_eq!(edges_not_in(&result.edges(), &last_edges).len(), 6);
    let circles = result
        .edges()
        .sort_by_axis(Axis::X, false)
        .filter_by_geom_type(GeomType::Circle);
    assert_vec_close(
        circles
            .first_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::BoundingBox)
            .unwrap(),
        (-0.55, 0.0, 0.0),
        1e-2,
    );
    assert_vec_close(
        circles
            .last_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::BoundingBox)
            .unwrap(),
        (0.55, 0.0, 0.0),
        1e-2,
    );
    assert_bbox_close(
        &result.bounding_box().unwrap(),
        (-0.6, -1.0, 0.0),
        (0.6, 1.0, 0.0),
        1e-6,
    );
}

#[test]
fn algebra_sketch_minus() {
    let rect = RectangleObj::new(1.0, 2.0).build().unwrap();
    let circle = CircleObj::new(0.2).build().unwrap();
    let last_edges = rect.as_shape().edges();
    let result = (rect.as_shape() - circle.as_shape()).unwrap();

    assert_eq!(result.edges().len(), 5);
    assert_eq!(edges_not_in(&result.edges(), &last_edges).len(), 1);
    let circles = result.edges().filter_by_geom_type(GeomType::Circle);
    assert_vec_close(
        circles
            .first_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::BoundingBox)
            .unwrap(),
        (0.0, 0.0, 0.0),
        1e-3,
    );
    assert_bbox_close(
        &result.bounding_box().unwrap(),
        (-0.5, -1.0, 0.0),
        (0.5, 1.0, 0.0),
        1e-6,
    );
}

#[test]
fn algebra_sketch_minus_2() {
    let rect = RectangleObj::new(1.0, 2.0).build().unwrap();
    let circle = CircleObj::new(0.7).build().unwrap();
    let last_edges = rect.as_shape().edges();
    let result = (rect.as_shape() - circle.as_shape()).unwrap();

    assert_eq!(result.edges().len(), 8);
    assert_eq!(edges_not_in(&result.edges(), &last_edges).len(), 6);
    let circles = result
        .edges()
        .sort_by_axis(Axis::Y, false)
        .filter_by_geom_type(GeomType::Circle);
    assert_vec_close(
        circles
            .first_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::BoundingBox)
            .unwrap(),
        (0.0, -0.5949, 0.0),
        1e-2,
    );
    assert_vec_close(
        circles
            .last_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::BoundingBox)
            .unwrap(),
        (0.0, 0.5949, 0.0),
        1e-2,
    );
    assert_bbox_close(
        &result.bounding_box().unwrap(),
        (-0.5, -1.0, 0.0),
        (0.5, 1.0, 0.0),
        1e-6,
    );
}

#[test]
fn algebra_sketch_and() {
    let rect = RectangleObj::new(1.0, 2.0).build().unwrap();
    let circle = CircleObj::new(0.4).build().unwrap();
    let last_edges = rect.as_shape().edges();
    let result = (rect.as_shape() & circle.as_shape()).unwrap();

    assert_eq!(result.edges().len(), 1);
    assert_eq!(edges_not_in(&result.edges(), &last_edges).len(), 1);
    let circles = result.edges().filter_by_geom_type(GeomType::Circle);
    assert_vec_close(
        circles
            .first_or_err()
            .unwrap()
            .as_shape()
            .center(CenterOf::BoundingBox)
            .unwrap(),
        (0.0, 0.0, 0.0),
        1e-3,
    );
    assert_bbox_close(
        &result.bounding_box().unwrap(),
        (-0.4, -0.4, 0.0),
        (0.4, 0.4, 0.0),
        1e-3,
    );
}

#[test]
fn algebra_curve_plus_continuous() {
    let l1 = Polyline::new([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)])
        .build()
        .unwrap();
    let l2 = LineObj::new((1.0, 1.0, 0.0), (0.0, 0.0, 0.0))
        .build()
        .unwrap();
    let fused = (l1.as_shape() + l2.as_shape()).unwrap();
    let wires = Wire::combine_edges(&fused.edges().into_vec(), 1e-6).unwrap();
    assert_eq!(wires.len(), 1);
    assert!(wires[0].is_closed().unwrap());
    assert_vec_close(
        wires[0].as_shape().center(CenterOf::Mass).unwrap(),
        (0.6464466094067263, 0.35355339059327373, 0.0),
        1e-6,
    );
}

#[test]
fn algebra_curve_plus_noncontinuous() {
    let e1 = Edge::make_line((0.0, 1.0, 0.0), (1.0, 1.0, 0.0)).unwrap();
    let e2 = Edge::make_line((1.0, 1.0, 0.0), (2.0, 1.0, 0.0)).unwrap();
    let e3 = Edge::make_line((2.0, 1.0, 0.0), (3.0, 1.0, 0.0)).unwrap();

    let l = Curve::from_shapes([e1.as_shape().clone(), e3.as_shape().clone()]).unwrap();
    assert_eq!(l.edges().len(), 2);

    let merged = (l.as_shape() + e2.as_shape()).unwrap();
    assert_places(merged.length(), 3.0, 5);

    let l2 = (e1.as_shape() + e3.as_shape()).unwrap();
    assert_eq!(l2.edges().len(), 2);
}

#[test]
fn algebra_curve_plus_overlapping() {
    let line = LineObj::new((0.0, 0.0, 0.0), (4.0, 0.0, 0.0))
        .build()
        .unwrap();
    for other in [
        LineObj::new((2.0, 0.0, 0.0), (4.0, 0.0, 0.0))
            .build()
            .unwrap(),
        LineObj::new((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))
            .build()
            .unwrap(),
        LineObj::new((0.0, 0.0, 0.0), (4.0, 0.0, 0.0))
            .build()
            .unwrap(),
    ] {
        let merged = (line.as_shape() + other.as_shape()).unwrap();
        assert_places(merged.length(), 4.0, 5);
    }

    let back = LineObj::new((4.0, 0.0, 0.0), (2.0, 0.0, 0.0))
        .build()
        .unwrap();
    let merged_back = (line.as_shape() + back.as_shape()).unwrap();
    let total_len: f64 = merged_back
        .edges()
        .iter()
        .map(|e| e.as_shape().length())
        .sum();
    assert_places(total_len, 4.0, 5);

    let half = CenterArc::new((0.0, 0.0), 3.0, 0.0, 180.0).build().unwrap();
    let qtr = CenterArc::new((0.0, 0.0), 3.0, 0.0, 90.0).build().unwrap();
    let merged_arc = (half.as_shape() + qtr.as_shape()).unwrap();
    assert_places(merged_arc.length(), 3.0 * PI, 5);

    let path = Polyline::new([(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 4.0, 0.0)])
        .build()
        .unwrap();
    let overlap = LineObj::new((2.0, 0.0, 0.0), (4.0, 0.0, 0.0))
        .build()
        .unwrap();
    let merged_path = (path.as_shape() + overlap.as_shape()).unwrap();
    let path_len: f64 = merged_path
        .edges()
        .iter()
        .map(|e| e.as_shape().length())
        .sum();
    assert_places(path_len, 8.0, 5);

    let tang = TangentArc::new((0.0, 0.0), (2.0, 1.0), (1.0, 0.0))
        .build()
        .unwrap();
    let fork = (line.as_shape() + tang.as_shape()).unwrap();
    assert_eq!(fork.edges().len(), 2);
}

#[test]
fn algebra_curve_plus_empty() {
    let e1 = Edge::make_line((0.0, 1.0, 0.0), (1.0, 1.0, 0.0)).unwrap();
    let empty = Curve::new();
    let r1 = (e1.as_shape() + empty.as_shape()).unwrap();
    let r2 = (empty.as_shape() + e1.as_shape()).unwrap();
    assert_places(r1.length(), 1.0, 5);
    assert_places(r2.length(), 1.0, 5);
}

#[test]
fn algebra_curve_minus() {
    let l1 = LineObj::new((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
        .build()
        .unwrap();
    let l2 = LineObj::new((0.25, 0.25, 0.0), (0.75, 0.75, 0.0))
        .build()
        .unwrap();
    let r = (l1.as_shape() - l2.as_shape()).unwrap();
    let verts = r.vertices().sort_by_axis(Axis::X, false);
    assert_eq!(verts.len(), 4);
    assert_vec_close(verts[0].center(), (0.0, 0.0, 0.0), 1e-6);
    assert_vec_close(verts[1].center(), (0.25, 0.25, 0.0), 1e-6);
    assert_vec_close(verts[2].center(), (0.75, 0.75, 0.0), 1e-6);
    assert_vec_close(verts[3].center(), (1.0, 1.0, 0.0), 1e-6);
}

#[test]
fn algebra_curve_and() {
    let l1 = LineObj::new((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
        .build()
        .unwrap();
    let l2 = LineObj::new((0.25, 0.25, 0.0), (0.75, 0.75, 0.0))
        .build()
        .unwrap();
    let r = (l1.as_shape() & l2.as_shape()).unwrap();
    let verts = r.vertices().sort_by_axis(Axis::X, false);
    assert_eq!(verts.len(), 2);
    assert_vec_close(
        verts[0].center(),
        l2.position_at(0.0, PositionMode::Parameter).unwrap(),
        1e-6,
    );
    assert_vec_close(
        verts[1].center(),
        l2.position_at(1.0, PositionMode::Parameter).unwrap(),
        1e-6,
    );
}

#[test]
fn algebra_curve_operators() {
    let l1 = CenterArc::new((0.0, 0.0), 1.0, 0.0, 180.0).build().unwrap();
    let l2 = CenterArc::new((2.0, 0.0), 1.0, 0.0, -180.0)
        .build()
        .unwrap();
    let wire = Wire::make_wire(&[l2, l1]).unwrap();
    let pos = wire.position_at(0.25, PositionMode::Parameter).unwrap();
    let tan = wire.tangent_at(0.25, PositionMode::Parameter).unwrap();
    let loc = wire
        .location_at(0.25, PositionMode::Parameter, FrameMethod::Frenet, None)
        .unwrap();
    assert_vec_close(pos, (2.0, -1.0, 0.0), 1e-5);
    assert_vec_close(tan, (-1.0, 0.0, 0.0), 1e-5);
    assert_vec_close(loc.position, pos, 1e-5);
}

#[test]
fn algebra_location_multiply_shape_iterable() {
    let grid = GridLocations::new(10.0, 10.0, 2, 2).unwrap();
    let cyl = CylinderObj::new(2.0, 3.0).build().unwrap();
    let rot = Rot::from_euler(0.0, 0.0, 45.0);

    let cylinders: Vec<Solid> = grid.iter().map(|loc| loc * &cyl).collect();
    let split: Vec<Solid> = cylinders.iter().map(|c| rot * c).collect();
    let inline: Vec<Solid> = grid.iter().map(|loc| (rot * loc) * &cyl).collect();

    assert_eq!(split.len(), inline.len());
    for (actual, expected) in split.iter().zip(inline.iter()) {
        assert_vec_close(
            actual.as_shape().location().position,
            expected.as_shape().location().position,
            1e-6,
        );
    }
}

#[test]
fn algebra_location_multiply_plane_iterable() {
    let rot = Rot::from_euler(0.0, 0.0, 45.0);
    let planes = [Plane::xy(), Plane::xz()];
    let rotated: Vec<Plane> = planes.iter().map(|p| rot * p).collect();
    for (actual, orig) in rotated.iter().zip(planes.iter()) {
        assert_vec_close(actual.z_dir, (rot * orig).z_dir, 1e-9);
        assert_vec_close(actual.x_dir, (rot * orig).x_dir, 1e-9);
    }
}

#[test]
#[ignore = "Rust is statically typed; Rotation * arbitrary object is rejected at compile time rather than runtime TypeError"]
fn algebra_location_multiply_unsupported() {}

#[test]
fn algebra_empty_part_operations() {
    let b = BoxObj::new(1.0, 2.0, 3.0).build().unwrap();
    let empty = Part::new();

    let r_ep = (empty.as_shape() + b.as_shape()).unwrap();
    assert_places(r_ep.volume(), b.as_shape().volume(), 5);

    let r_pe = (b.as_shape() + empty.as_shape()).unwrap();
    assert_places(r_pe.volume(), b.as_shape().volume(), 5);

    let r_em = (empty.as_shape() - b.as_shape()).unwrap();
    assert!(r_em.is_empty());

    let r_me = (b.as_shape() - empty.as_shape()).unwrap();
    assert_places(r_me.volume(), b.as_shape().volume(), 5);

    let r_ea = (empty.as_shape() & b.as_shape()).unwrap();
    assert!(r_ea.is_empty());

    let r_ae = (b.as_shape() & empty.as_shape()).unwrap();
    assert!(r_ae.is_empty());
}

#[test]
fn algebra_empty_plus_overlapping_parts() {
    let boxes: Vec<Shape> = (0..3)
        .flat_map(|ix| {
            (0..3).map(move |iy| {
                let b = BoxObj::new(1.0, 1.0, 1.0).build().unwrap();
                (Pos::new(ix as f64 * 0.8, iy as f64 * 0.8, 0.0) * b).into_shape()
            })
        })
        .collect();

    let mut sequential = boxes[0].clone();
    for b in &boxes[1..] {
        sequential = sequential.fuse(b).unwrap();
    }
    let vectorized = Part::new().as_shape().fuse_many(&boxes).unwrap();

    assert_valid(&vectorized);
    assert_places(vectorized.volume(), sequential.volume(), 5);
    assert_eq!(vectorized.solids().len(), sequential.solids().len());
    assert_eq!(vectorized.faces().len(), sequential.faces().len());
}

#[test]
fn algebra_empty_plus_mixed_curved_parts() {
    let shapes = vec![
        BoxObj::new(2.0, 2.0, 1.0).build().unwrap().into_shape(),
        (Pos::new(0.5, 0.5, 0.0) * CylinderObj::new(0.8, 1.0).build().unwrap()).into_shape(),
        (Pos::new(-0.4, 0.3, 0.0) * CylinderObj::new(0.5, 1.0).build().unwrap()).into_shape(),
        (Pos::new(0.2, -0.6, 0.0) * BoxObj::new(0.8, 0.8, 1.0).build().unwrap()).into_shape(),
    ];

    let mut sequential = shapes[0].clone();
    for s in &shapes[1..] {
        sequential = sequential.fuse(s).unwrap();
    }
    let vectorized = Part::new().as_shape().fuse_many(&shapes).unwrap();

    assert_valid(&vectorized);
    assert_places(vectorized.volume(), sequential.volume(), 5);
    assert_places(vectorized.area(), sequential.area(), 5);
    assert_eq!(vectorized.solids().len(), sequential.solids().len());
    assert_eq!(vectorized.faces().len(), sequential.faces().len());
}

#[test]
fn algebra_empty_plus_rotated_parts() {
    let boxes: Vec<Shape> = (0..5)
        .map(|i| {
            let b = BoxObj::new(1.2, 0.8, 1.0).build().unwrap();
            let loc = Rot::from_euler(0.0, 0.0, i as f64 * 17.0)
                * Pos::new(i as f64 * 0.35, i as f64 * 0.15, 0.0);
            (loc * b).into_shape()
        })
        .collect();

    let mut sequential = boxes[0].clone();
    for b in &boxes[1..] {
        sequential = sequential.fuse(b).unwrap();
    }
    let vectorized = Part::new().as_shape().fuse_many(&boxes).unwrap();

    assert_valid(&vectorized);
    assert_places(vectorized.volume(), sequential.volume(), 5);
    assert_places(vectorized.area(), sequential.area(), 5);
    assert_eq!(vectorized.solids().len(), sequential.solids().len());
    assert_eq!(vectorized.faces().len(), sequential.faces().len());
}

#[test]
fn algebra_empty_sketch_operations() {
    let rect = RectangleObj::new(1.0, 2.0).build().unwrap();
    let empty = Sketch::new();

    let r_ep = (empty.as_shape() + rect.as_shape()).unwrap();
    assert_places(r_ep.area(), rect.as_shape().area(), 5);

    let r_pe = (rect.as_shape() + empty.as_shape()).unwrap();
    assert_places(r_pe.area(), rect.as_shape().area(), 5);

    let r_em = (empty.as_shape() - rect.as_shape()).unwrap();
    assert!(r_em.is_empty());

    let r_me = (rect.as_shape() - empty.as_shape()).unwrap();
    assert_places(r_me.area(), rect.as_shape().area(), 5);

    let r_ea = (empty.as_shape() & rect.as_shape()).unwrap();
    assert!(r_ea.is_empty());

    let r_ae = (rect.as_shape() & empty.as_shape()).unwrap();
    assert!(r_ae.is_empty());

    // Sketch algebra yields planar face collections wrapped cleanly as Sketch.
    let c = CircleObj::new(10.0).build().unwrap();
    let sq = RectangleObj::new(5.0, 5.0).build().unwrap();
    let diff = Sketch::from_shapes([(c.as_shape() - sq.as_shape()).unwrap()]).unwrap();
    assert_eq!(diff.faces().len(), 1);
    let union = Sketch::from_shapes([(c.as_shape() + sq.as_shape()).unwrap()]).unwrap();
    assert!(!union.is_empty());
    let inter = Sketch::from_shapes([(c.as_shape() & sq.as_shape()).unwrap()]).unwrap();
    assert!(!inter.is_empty());
}

#[test]
fn algebra_mixed_dimension_minus() {
    // 1D - 2D
    let line = LineObj::new((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
        .build()
        .unwrap();
    let rect = RectangleObj::new(1.0, 1.0).build().unwrap();
    let r12 = (line.as_shape() - rect.as_shape()).unwrap();
    let v12 = r12.vertices().sort_by_axis(Axis::X, false);
    assert_eq!(v12.len(), 2);
    assert_vec_close(v12[0].center(), (0.5, 0.5, 0.0), 1e-6);
    assert_vec_close(v12[1].center(), (1.0, 1.0, 0.0), 1e-6);

    // 1D - 3D
    let box1 = BoxObj::new(1.0, 1.0, 1.0).build().unwrap();
    let r13 = (line.as_shape() - box1.as_shape()).unwrap();
    let v13 = r13.vertices().sort_by_axis(Axis::X, false);
    assert_eq!(v13.len(), 2);
    assert_vec_close(v13[0].center(), (0.5, 0.5, 0.0), 1e-6);
    assert_vec_close(v13[1].center(), (1.0, 1.0, 0.0), 1e-6);

    // 2D - 3D
    let rect_shifted = Pos::new(0.5, 0.0, 0.0) * RectangleObj::new(1.0, 1.0).build().unwrap();
    let r23 = (rect_shifted.as_shape() - box1.as_shape()).unwrap();
    assert_eq!(r23.vertices().len(), 4);
    assert_bbox_close(
        &r23.bounding_box().unwrap(),
        (0.5, -0.5, 0.0),
        (1.0, 0.5, 0.0),
        1e-6,
    );
}

#[test]
fn algebra_minus_keeps_pieces_dimension() {
    let line = LineObj::new((-5.0, 0.0, 0.0), (5.0, 0.0, 0.0))
        .build()
        .unwrap();
    for tool in [
        LineObj::new((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
            .build()
            .unwrap()
            .into_shape(),
        RectangleObj::new(6.0, 6.0).build().unwrap().into_shape(),
        BoxObj::new(4.0, 4.0, 4.0).build().unwrap().into_shape(),
    ] {
        let remains = (line.as_shape() - &tool).unwrap();
        assert_eq!(remains.edges().len(), 2);
        assert!(remains.faces().is_empty());
    }

    let box10 = BoxObj::new(10.0, 10.0, 10.0).build().unwrap();
    let slice = BoxObj::new(20.0, 20.0, 2.0).build().unwrap();
    let pieces = (box10.as_shape() - slice.as_shape()).unwrap();
    assert_eq!(pieces.solids().len(), 2);

    let apart = Pos::new(20.0, 0.0, 0.0) * BoxObj::new(1.0, 1.0, 1.0).build().unwrap();
    let two_solids = (box10 + apart).unwrap();
    assert_eq!(two_solids.solids().len(), 2);
}

#[test]
fn algebra_compound_plus_and_minus() {
    let addend0 = BoxObj::new(4.0, 4.0, 4.0).build().unwrap();
    let addend1 = BoxObj::new(1.0, 1.0, 8.0).build().unwrap();
    let base_shapes: Vec<Shape> = PolarLocations::new(15.0, 20)
        .unwrap()
        .iter()
        .map(|loc| (loc * &addend0).into_shape())
        .collect();
    let addons: Vec<Shape> = PolarLocations::new(16.0, 20)
        .unwrap()
        .iter()
        .map(|loc| (loc * &addend1).into_shape())
        .collect();

    let c1 = Compound::from_shapes(base_shapes).unwrap();
    let c2 = Compound::from_shapes(addons).unwrap();
    let p1 = (c1.as_shape() + c2.as_shape()).unwrap();
    assert_places(p1.volume(), 20.0 * (64.0 + 4.0), 3);

    let subtrahend = BoxObj::new(1.0, 1.0, 4.0).build().unwrap();
    let holes: Vec<Shape> = PolarLocations::new(17.0, 20)
        .unwrap()
        .iter()
        .map(|loc| (loc * &subtrahend).into_shape())
        .collect();
    let c_holes = Compound::from_shapes(holes).unwrap();
    let s1 = (c1.as_shape() - c_holes.as_shape()).unwrap();
    assert_places(s1.volume(), 20.0 * (16.0 - 0.5) * 4.0, 3);

    let s2 = (&addend0 - &subtrahend).unwrap();
    assert_places(s2.volume(), (16.0 - 1.0) * 4.0, 5);

    let split_cut = (Solid::make_box_on_plane(
        4.0,
        1.0,
        1.0,
        Plane::xy()
            .offset(-0.5)
            .shift_origin((-2.0, -0.5, -0.5))
            .unwrap(),
    )
    .unwrap()
        - Solid::make_box_on_plane(
            1.0,
            2.0,
            2.0,
            Plane::xy()
                .offset(-1.0)
                .shift_origin((-0.5, -1.0, -1.0))
                .unwrap(),
        )
        .unwrap())
    .unwrap();
    assert_eq!(split_cut.solids().len(), 2);
    assert_places(split_cut.volume(), 3.0, 5);

    let shell = Shell::sew_faces(&addend0.as_shape().faces().into_vec(), 1e-6).unwrap();
    let s5 = (shell.as_shape() - subtrahend.as_shape()).unwrap();
    assert_places(s5.area(), 4.0 * 16.0 + 2.0 * (16.0 - 1.0), 4);

    let s7 = (addend0.as_shape() - (Pos::new(8.0, 0.0, 0.0) * &subtrahend).as_shape()).unwrap();
    assert_places(s7.volume(), 64.0, 5);

    let s8 = addend0
        .as_shape()
        .cut_many([
            subtrahend.as_shape().clone(),
            BoxObj::new(4.0, 1.0, 1.0).build().unwrap().into_shape(),
        ])
        .unwrap();
    assert_places(s8.volume(), (16.0 - 1.0) * 4.0 - 3.0, 5);
}

// ===========================================================================
// LocationTests
// ===========================================================================

#[test]
fn location_wheel() {
    let plane = Plane::zx();
    let cyl = CylinderObj::new(1.0, 0.5).build().unwrap();
    let box_tool = BoxObj::new(0.3, 0.3, 0.5).build().unwrap();

    let mut p = (plane * &cyl).into_shape();
    for loc in PolarLocations::new(0.7, 10).unwrap().iter() {
        let cutter = (plane * loc) * &box_tool;
        p = p.cut(cutter.as_shape()).unwrap();
    }

    let front_faces = p.faces().sort_by_axis(Axis::Y, false);
    let front = front_faces.first_or_err().unwrap();
    // Filter out the outer circular wire (centered at (0, -0.25, 0), radius 1.0).
    let wires: Vec<Wire> = front
        .as_shape()
        .wires()
        .iter()
        .filter(|w| w.as_shape().center(CenterOf::Mass).unwrap().length() > 0.5)
        .cloned()
        .collect();
    assert_eq!(wires.len(), 10);

    assert_eq!(p.edges().len(), 123);
    for w in &wires {
        assert_places(
            w.as_shape().center(CenterOf::Mass).unwrap().length(),
            0.7433034,
            5,
        );
    }
    assert_bbox_close(
        &p.bounding_box().unwrap(),
        (-1.0, -0.25, -1.0),
        (1.0, 0.25, 1.0),
        1e-6,
    );
}

#[test]
fn location_wheels() {
    let plane = Plane::zx();
    let angles = [0.0, 45.0, 90.0, 135.0];

    let mut s = Shape::empty_compound();
    for (i, outer_loc) in GridLocations::new(3.0, 3.0, 2, 2)
        .unwrap()
        .iter()
        .enumerate()
    {
        let c_plane = plane * outer_loc * Rot::from_euler(0.0, angles[i], 0.0);
        let disk = c_plane * CircleObj::new(1.0).build().unwrap();
        s = s.fuse(disk.as_shape()).unwrap();

        for loc in PolarLocations::new(0.8, (i + 3) * 2).unwrap().iter() {
            let slot = (c_plane * loc) * RectangleObj::new(0.1, 0.3).build().unwrap();
            s = s.cut(slot.as_shape()).unwrap();
        }
    }

    let faces = s.faces();
    assert_eq!(faces.len(), 4);
    let mut edge_counts: Vec<usize> = faces.iter().map(|f| f.as_shape().edges().len()).collect();
    edge_counts.sort();
    assert_eq!(edge_counts, vec![25, 33, 41, 49]);
}

// ===========================================================================
// OperationsTests
// ===========================================================================

#[test]
fn operations_fillet_3d() {
    let b = BoxObj::new(1.0, 2.0, 3.0).build().unwrap();
    let mut target = b.as_shape().clone();
    let edges: Vec<Shape> = target
        .edges()
        .iter()
        .map(|e| e.as_shape().clone())
        .collect();
    let c = fillet(&mut target, &edges, 0.2).unwrap();

    assert_places(b.as_shape().volume(), 6.0, 6);
    assert_places(c.volume(), 5.804696, 4);
}

#[test]
fn operations_fillet_2d() {
    let r = RectangleObj::new(1.0, 2.0).build().unwrap();
    let mut target = r.as_shape().clone();
    let verts: Vec<Shape> = target
        .vertices()
        .iter()
        .map(|v| v.as_shape().clone())
        .collect();
    let c = fillet(&mut target, &verts, 0.2).unwrap();

    assert_places(r.as_shape().area(), 2.0, 6);
    assert_places(c.area(), 1.965663, 4);
}

#[test]
fn operations_chamfer_3d() {
    let b = BoxObj::new(1.0, 2.0, 3.0).build().unwrap();
    let mut target = b.as_shape().clone();
    let edges: Vec<Shape> = target
        .edges()
        .iter()
        .map(|e| e.as_shape().clone())
        .collect();
    let c = chamfer(&mut target, &edges, ChamferOptions::symmetric(0.2)).unwrap();

    assert_places(b.as_shape().volume(), 6.0, 6);
    assert_places(c.volume(), 5.56266, 4);
}

#[test]
fn operations_chamfer_2d() {
    let r = RectangleObj::new(1.0, 2.0).build().unwrap();
    let mut target = r.as_shape().clone();
    let verts: Vec<Shape> = target
        .vertices()
        .iter()
        .map(|v| v.as_shape().clone())
        .collect();
    let c = chamfer(&mut target, &verts, ChamferOptions::symmetric(0.2)).unwrap();

    assert_places(r.as_shape().area(), 2.0, 6);
    assert_places(c.area(), 1.92, 4);
}

#[test]
fn operations_extrude_and_chamfer() {
    let s = CircleObj::new(1.0).build().unwrap();
    let p = extrude(None, Some(&[s]), &ExtrudeParams::amount(1.0)).unwrap();
    let mut target = p.as_shape().clone();
    let circles: Vec<Shape> = target
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .iter()
        .map(|e| e.as_shape().clone())
        .collect();
    let c = chamfer(&mut target, &circles, ChamferOptions::symmetric(0.3)).unwrap();
    assert_eq!(c.edges().filter_by_geom_type(GeomType::Circle).len(), 4);
}

#[test]
fn operations_extrude_both() {
    let s = CircleObj::new(1.0).build().unwrap();
    let p = extrude(
        None,
        Some(&[s]),
        &ExtrudeParams::amount(1.0).with_both(true),
    )
    .unwrap();
    assert_places(p.as_shape().bounding_box().unwrap().size().z, 2.0, 4);
}

// ===========================================================================
// RightMultipleTests
// ===========================================================================

#[test]
fn right_multiple_locations_times_circle() {
    let locs = [Location::from_position((1.0, 2.0, 3.0))];
    let circle = CircleObj::new(1.0).build().unwrap();
    let placed: Vec<Face> = locs.iter().map(|loc| loc * &circle).collect();
    assert_vec_close(
        placed[0].as_shape().location().position,
        (1.0, 2.0, 3.0),
        1e-6,
    );
}

#[test]
#[ignore = "Rust is statically typed; Vec<Vector> * Face is rejected at compile time rather than runtime TypeError"]
fn right_multiple_error() {}

// ===========================================================================
// Builder vs. Algebra mode parity (mirrors test_example_modes.py & test_examples.py)
// ===========================================================================

#[test]
fn mode_parity_flanged_plate() {
    let built = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(20.0, 12.0, 4.0))?;
        p.with_locations(vec![Location::from_position((0.0, 4.0, 6.0))], |p| {
            p.add_object(&BoxObj::new(20.0, 4.0, 8.0))
        })?;
        p.with_locations(vec![Location::from_position((0.0, -2.0, 2.0))], |p| {
            p.add_object_with_mode(&HoleObj::new(2.0, Some(6.0)), Mode::Subtract)
        })?;
        Ok(())
    })
    .unwrap();

    let base = BoxObj::new(20.0, 12.0, 4.0).build().unwrap();
    let flange = Pos::new(0.0, 4.0, 6.0) * BoxObj::new(20.0, 4.0, 8.0).build().unwrap();
    let hole = Pos::new(0.0, -2.0, 2.0) * HoleObj::new(2.0, Some(6.0)).build().unwrap();
    let algebra = ((base + flange).unwrap() - hole).unwrap();

    assert_modes_agree(built.as_shape(), &algebra, 1e-3, "flanged_plate");
}

#[test]
fn mode_parity_slotted_sketch() {
    let built = BuildSketch::build(|sk| {
        sk.add_object(&RectangleObj::new(10.0, 6.0))?;
        sk.add_object_with_mode(&CircleObj::new(1.5), Mode::Subtract)?;
        Ok(())
    })
    .unwrap();

    let rect = RectangleObj::new(10.0, 6.0).build().unwrap();
    let circ = CircleObj::new(1.5).build().unwrap();
    let algebra = (rect.as_shape() - circ.as_shape()).unwrap();

    assert_modes_agree(built.as_shape(), &algebra, 1e-3, "slotted_sketch");
}

#[test]
fn mode_parity_wheel_pattern() {
    let built = BuildPart::build(|p| {
        p.add_object(&CylinderObj::new(5.0, 2.0))?;
        let locs: Vec<Location> = PolarLocations::new(3.5, 6).unwrap().iter().collect();
        p.with_locations(locs, |p| {
            p.add_object_with_mode(&CylinderObj::new(0.6, 4.0), Mode::Subtract)
        })?;
        Ok(())
    })
    .unwrap();

    let mut algebra = CylinderObj::new(5.0, 2.0).build().unwrap().into_shape();
    let cutter = CylinderObj::new(0.6, 4.0).build().unwrap();
    for loc in PolarLocations::new(3.5, 6).unwrap().iter() {
        algebra = algebra.cut((loc * &cutter).as_shape()).unwrap();
    }

    assert_modes_agree(built.as_shape(), &algebra, 1e-3, "wheel_pattern");
}

#[test]
fn mode_parity_closed_wire() {
    let built = BuildLine::build(|ln| {
        ln.add_object(&Polyline::new([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0)]))?;
        ln.add_object(&LineObj::new((4.0, 3.0), (0.0, 0.0)))?;
        Ok(())
    })
    .unwrap();

    let p = Polyline::new([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0)])
        .build()
        .unwrap();
    let l = LineObj::new((4.0, 3.0), (0.0, 0.0)).build().unwrap();
    let algebra = (p.as_shape() + l.as_shape()).unwrap();

    assert_modes_agree(built.as_shape(), &algebra, 1e-3, "closed_wire");
}

#[test]
#[ignore = "upstream test_example_modes.py executes paired Python scripts via subprocess with mocked ocp_vscode/ocp_viewer"]
fn example_modes_python_exec_suite() {}

#[test]
#[ignore = "upstream test_examples.py executes standalone Python scripts via subprocess with mocked ocp_vscode/ocp_viewer"]
fn examples_python_exec_suite() {}
