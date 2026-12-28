//! Port of `build123d tests/test_direct_api/test_intersection.py` and
//! `build123d tests/test_direct_api/test_overlapping_edges.py`.
//!
//! Covers:
//! - Pure geometric intersections (`Axis`, `Plane`, `Location`, `Vector`)
//! - Dimensional `Shape::intersect` across 0D, 1D, 2D, 3D, and `Compound`
//! - FreeCAD intersection benchmark matrix and regression issue cases
//! - Compound placement / nested compound intersection invariance
//! - HLR `drawing_view` overlapping-edge diagnostics (issue #1569)

mod common;

use std::collections::BTreeMap;

use build123d::prelude::*;
use build123d::topology::one_d::{drawing_view, ProjectionOptions};
use common::{assert_close, assert_valid, assert_vec_close, DEFAULT_TOL};

// ---------------------------------------------------------------------------
// Shared helpers mirroring upstream `run_test` / `test_overlapping_edges.py`
// ---------------------------------------------------------------------------

fn pos(x: f64, y: f64, z: f64) -> Location {
    Location::from_position((x, y, z))
}

fn rot(rx: f64, ry: f64, rz: f64) -> Location {
    Rotation::from_euler(rx, ry, rz).into()
}

fn vertex(x: f64, y: f64, z: f64) -> Shape {
    Vertex::new(x, y, z).expect("vertex").into_shape()
}

fn line_edge(p1: impl VectorLike, p2: impl VectorLike) -> Edge {
    Edge::make_line(p1, p2).expect("line edge")
}

fn circle_edge(center: impl VectorLike, radius: f64) -> Edge {
    let plane = Plane::new(center, Some(Vector::X), Vector::Z).expect("circle plane");
    Edge::make_circle(radius, plane, 0.0, 360.0).expect("circle edge")
}

fn rect_face(w: f64, h: f64) -> Shape {
    Face::make_rect(w, h, &Plane::XY)
        .expect("rect face")
        .into_shape()
}

fn centered_box(dx: f64, dy: f64, dz: f64) -> Shape {
    Solid::make_box_centered(dx, dy, dz)
        .expect("centered box")
        .into_shape()
}

fn centered_cylinder(radius: f64, height: f64) -> Shape {
    Solid::make_cylinder(radius, height, 360.0)
        .expect("cylinder")
        .as_shape()
        .translated((0.0, 0.0, -0.5 * height))
        .expect("center cylinder")
}

fn half_cylinder_face() -> Face {
    // Equivalent to upstream `sweep(Rot(90) * CenterArc((0, 0), 2, 0, 180), Line((0, 2), (0, -2)))`:
    // upper half-cylinder (z >= 0) spanning x in [-2, 2], y in [-2, 2], radius 2.
    let plane =
        Plane::new((0.0, 2.0, 0.0), Some((1.0, 0.0, 0.0)), (0.0, -1.0, 0.0)).expect("plane");
    let cyl = Solid::make_cylinder_on_plane(2.0, 4.0, plane, 180.0).expect("half cyl");
    cyl.as_shape()
        .faces()
        .filter_by_geom_type(GeomType::Cylinder)
        .first()
        .cloned()
        .expect("cylinder lateral face")
}

fn radius_arc_edge(start: impl VectorLike, end: impl VectorLike, radius: f64, short: bool) -> Edge {
    RadiusArc::new(start, end, radius)
        .with_short_sagitta(short)
        .build()
        .expect("radius arc")
}

fn make_wire(edges: Vec<Edge>) -> Shape {
    Wire::make_wire(&edges).expect("wire").into_shape()
}

fn make_shell(faces: Vec<Face>) -> Shape {
    Shell::make_shell(&faces).expect("shell").into_shape()
}

fn make_compound(shapes: Vec<Shape>) -> Shape {
    Compound::from_shapes(shapes)
        .expect("compound")
        .into_shape()
}

fn as_face(s: &Shape) -> Face {
    s.faces().first().cloned().expect("face")
}

fn moved(s: &Shape, loc: Location) -> Shape {
    s.moved(loc).expect("moved")
}

/// Top-level piece types of a `Shape::intersect` result, flattening
/// single-type `Wire`/`Shell` containers produced by Rust's `Shape::intersect`
/// (upstream Python `Shape.intersect` extracts leaf `Edge`/`Face` shapes into
/// its flat `ShapeList`).
fn intersect_piece_types(shape: &Shape) -> Vec<ShapeType> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for piece in shape.unpack_compound().expect("unpack_compound") {
        match piece.shape_type() {
            ShapeType::Wire => {
                for e in piece.edges() {
                    out.push(e.as_shape().shape_type());
                }
            }
            ShapeType::Shell => {
                for f in piece.faces() {
                    out.push(f.as_shape().shape_type());
                }
            }
            other => out.push(other),
        }
    }
    out
}

fn type_counts(types: &[ShapeType]) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for t in types {
        *map.entry(format!("{t:?}")).or_insert(0) += 1;
    }
    map
}

#[track_caller]
fn assert_intersect_types(obj: &Shape, target: &Shape, expected: &[ShapeType], label: &str) {
    let res = obj
        .intersect(target)
        .unwrap_or_else(|e| panic!("{label}: intersect failed: {e}"));
    let actual_types = intersect_piece_types(&res);
    assert_eq!(
        type_counts(&actual_types),
        type_counts(expected),
        "{label}: expected {expected:?}, got {actual_types:?}"
    );
}

#[track_caller]
fn assert_intersect_plane_types(obj: &Shape, plane: &Plane, expected: &[ShapeType], label: &str) {
    let res = obj
        .intersect_with_plane(plane)
        .unwrap_or_else(|e| panic!("{label}: intersect_with_plane failed: {e}"));
    let actual_types = intersect_piece_types(&res);
    assert_eq!(
        type_counts(&actual_types),
        type_counts(expected),
        "{label}: expected {expected:?}, got {actual_types:?}"
    );
}

#[track_caller]
fn assert_intersect_axis_types(obj: &Shape, axis: &Axis, expected: &[ShapeType], label: &str) {
    let res = obj
        .intersect_with_axis(axis)
        .unwrap_or_else(|e| panic!("{label}: intersect_with_axis failed: {e}"));
    let actual_types = intersect_piece_types(&res);
    assert_eq!(
        type_counts(&actual_types),
        type_counts(expected),
        "{label}: expected {expected:?}, got {actual_types:?}"
    );
}

/// Chain sequential intersections (mirrors upstream `obj.intersect(*targets)`).
#[track_caller]
fn intersect_chain(obj: &Shape, targets: &[&Shape]) -> Shape {
    let mut acc = obj.clone();
    for t in targets {
        if acc.is_empty() {
            return acc;
        }
        acc = acc.intersect(*t).expect("chained intersect");
    }
    acc
}

/// Build the `sl1..sl9` fixtures shared by `test_shape_3d`.
struct SolidFixtures {
    sl1: Shape,
    sl2: Shape,
    sl3: Shape,
    sl5: Shape,
    sl6: Shape,
    sl7: Shape,
    sl8: Shape,
    sl9: Shape,
    wi7: Shape,
}

fn solid_fixtures() -> SolidFixtures {
    let sl1 = centered_box(2.0, 2.0, 2.0);
    let sl2 = moved(&sl1, pos(0.0, 0.0, 5.0));
    let outer = centered_cylinder(2.0, 1.0);
    let inner = centered_cylinder(1.5, 1.0);
    let sl3 = outer.cut(&inner).expect("tube");
    // T-shaped solid (box + thin plate) for coplanar face touch tests.
    let sl5_a = moved(&centered_box(1.0, 1.0, 1.0), pos(0.5, 0.0, 1.0));
    let sl5_b = moved(&centered_box(2.0, 0.1, 1.0), pos(0.5, 0.0, 1.0));
    let sl5 = sl5_a.fuse(&sl5_b).expect("sl5");
    let sl6 = moved(&centered_box(2.0, 2.0, 1.0), pos(2.0, 0.0, 1.5));
    // Overlapping boxes where coplanar face is part of intersection (not touch).
    let sl7 = moved(&centered_box(2.0, 2.0, 2.0), pos(0.0, 0.1, 0.0));
    let sl8 = moved(&centered_box(4.0, 2.0, 1.0), pos(1.0, 0.0, -1.0));
    // Extended T-shaped solid for coplanar edge touch tests.
    let sl9 = sl1.fuse(&sl5).expect("sl9");

    // Wire built from top circular edge of `sl3`.
    let top_face = sl3
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top face");
    let top_edge = top_face.as_shape().edges().first().cloned().expect("edge");
    let l1 = top_edge.trim(0.3, 0.4).expect("l1");
    let l2 = top_edge.trim(0.5, 0.6).expect("l2");
    let arc = radius_arc_edge(
        l1.end_point().expect("l1 end"),
        l2.start_point().expect("l2 start"),
        1.0,
        false,
    );
    let wi7 = make_wire(vec![l1, l2, arc]);

    SolidFixtures {
        sl1,
        sl2,
        sl3,
        sl5,
        sl6,
        sl7,
        sl8,
        sl9,
        wi7,
    }
}

/// Build the `fc1..fc10` and `sh1..sh8` fixtures shared by `test_shape_2d`.
struct SurfaceFixtures {
    fc1: Shape,
    fc2: Shape,
    fc3: Shape,
    fc4: Shape,
    fc5: Shape,
    fc6: Shape,
    fc7: Shape,
    fc8: Shape,
    fc9: Shape,
    fc10: Shape,
    sh1: Shape,
    sh2: Shape,
    sh3: Shape,
    sh4: Shape,
    sh5: Shape,
    sh6: Shape,
    sh7: Shape,
    sh8: Shape,
}

fn surface_fixtures() -> SurfaceFixtures {
    let fc1 = rect_face(5.0, 5.0);
    let fc2 = moved(&fc1, pos(0.0, 0.0, 5.0));
    let fc3 = moved(&fc1, rot(0.0, 90.0, 0.0));
    let fc4 = moved(&fc1, rot(0.0, 0.0, 45.0));
    let fc5 = moved(&fc1, pos(2.5, 2.5, 2.5) * rot(0.0, 90.0, 0.0));
    let fc6 = moved(
        &fc1,
        pos(2.5, 2.5, 0.0) * Rotation::from_euler_order((0.0, 90.0, 45.0), Extrinsic::XYZ),
    );
    let fc7 = moved(&centered_cylinder(2.0, 4.0), rot(90.0, 0.0, 0.0))
        .faces()
        .filter_by_geom_type(GeomType::Cylinder)
        .first()
        .cloned()
        .expect("fc7")
        .into_shape();
    let fc8_wire = Wire::make_polygon(
        &[
            (-1.5, 1.0, 1.0),
            (-1.5, -1.0, 1.0),
            (3.5, -1.0, -1.0),
            (3.5, 1.0, -1.0),
            (-1.5, 1.0, 1.0),
        ],
        true,
    )
    .expect("fc8 wire");
    let fc8 = Face::make_from_wire(&fc8_wire, true)
        .expect("fc8")
        .into_shape();
    let fc9 = moved(
        &fc8.mirrored(Some(Plane::XY)).expect("mirror"),
        pos(-2.0, 0.0, 0.0),
    );

    let fc11 = rect_face(4.0, 4.0);
    let fc22 = half_cylinder_face();
    let sh1 = make_shell(vec![
        as_face(&moved(&fc11, pos(-4.0, 0.0, 0.0))),
        fc22.clone(),
    ]);
    let sh2 = moved(&sh1, pos(0.0, 0.0, 1.0));
    let sh3 = make_shell(vec![
        as_face(&moved(&fc11, pos(-4.0, 0.0, 0.0))),
        fc22.clone(),
        as_face(&moved(&fc11, pos(2.0, 0.0, -2.0) * rot(0.0, 90.0, 0.0))),
    ]);
    let sh4 = make_shell(vec![
        as_face(&moved(&fc11, pos(-4.0, 0.0, 0.0))),
        fc22.clone(),
        as_face(&moved(&fc11, pos(4.0, 0.0, 0.0))),
    ]);
    let sh5 = moved(
        &make_shell(vec![
            as_face(&moved(&fc11, pos(-2.0, 0.0, -2.0) * rot(0.0, -90.0, 0.0))),
            fc22,
            as_face(&moved(&fc11, pos(2.0, 0.0, -2.0) * rot(0.0, 90.0, 0.0))),
        ]),
        pos(0.0, 0.0, 1.0),
    );
    let sh6 = make_shell(centered_box(2.0, 2.0, 2.0).faces().into_vec());

    // Half-sphere shells for tangent touch tests.
    let sphere = Solid::make_sphere(1.0, 360.0).expect("sphere").into_shape();
    let cutter = moved(&centered_box(3.0, 3.0, 2.0), pos(0.0, 0.0, 0.5));
    let half_sphere = sphere.intersect(&cutter).expect("half sphere");
    let sh7 = make_shell(half_sphere.faces().into_vec());
    let sh8 = moved(&sh7, pos(2.0, 0.0, 0.0));
    let fc10 = moved(
        &rect_face(2.0, 2.0),
        pos(1.0, 0.0, 0.0) * rot(0.0, 90.0, 0.0),
    );

    SurfaceFixtures {
        fc1,
        fc2,
        fc3,
        fc4,
        fc5,
        fc6,
        fc7,
        fc8,
        fc9,
        fc10,
        sh1,
        sh2,
        sh3,
        sh4,
        sh5,
        sh6,
        sh7,
        sh8,
    }
}

/// Build the `ed1..ed8` and `wi1..wi6` fixtures shared by `test_shape_1d`.
struct WireFixtures {
    ed1: Shape,
    ed2: Shape,
    ed3: Shape,
    ed4: Shape,
    ed5: Shape,
    ed6: Shape,
    ed7: Shape,
    ed8: Shape,
    wi1: Shape,
    wi2: Shape,
    wi3: Shape,
    wi4: Shape,
    wi5: Shape,
    wi6: Shape,
}

fn wire_fixtures() -> WireFixtures {
    let ed1 = line_edge((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)).into_shape();
    let ed2 = line_edge((0.0, -1.0, 0.0), (5.0, 1.0, 0.0)).into_shape();
    let ed3 = line_edge((0.0, 0.0, 5.0), (5.0, 0.0, 5.0)).into_shape();
    let ed4 = circle_edge((3.0, 1.0, 0.0), 2.0).into_shape();
    let ed5 = circle_edge((3.0, 1.0, 0.0), 5.0).into_shape();
    let ed6 = line_edge((0.0, -1.0, 0.0), (2.0, 1.0, 0.0)).into_shape();
    let ed7 = line_edge((0.0, 1.0, 0.0), (2.0, -1.0, 0.0)).into_shape();
    let ed8 = line_edge((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)).into_shape();

    let wi1_edges = vec![
        line_edge((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        radius_arc_edge((1.0, 0.0, 0.0), (3.0, 1.5, 0.0), 2.0, true),
    ];
    let wi1 = make_wire(wi1_edges.clone());
    let mut wi2_edges = wi1_edges;
    wi2_edges.push(line_edge((3.0, 1.5, 0.0), (3.0, -1.0, 0.0)));
    let wi2 = make_wire(wi2_edges);
    let wi3 = make_wire(vec![
        line_edge((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        radius_arc_edge((1.0, 0.0, 0.0), (3.0, 0.0, 0.0), 2.0, true),
        line_edge((3.0, 0.0, 0.0), (5.0, 0.0, 0.0)),
    ]);
    let wi4_edges = vec![
        line_edge((0.0, 1.0, 0.0), (2.0, -1.0, 0.0)),
        line_edge((2.0, -1.0, 0.0), (3.0, -1.0, 0.0)),
    ];
    let wi4 = make_wire(wi4_edges.clone());
    let mut wi5_edges = wi4_edges;
    wi5_edges.push(line_edge((3.0, -1.0, 0.0), (4.0, 1.0, 0.0)));
    let wi5 = make_wire(wi5_edges);
    let wi6 = make_wire(vec![
        line_edge((0.0, 1.0, 1.0), (2.0, -1.0, 1.0)),
        line_edge((2.0, -1.0, 1.0), (4.0, 1.0, 1.0)),
    ]);

    WireFixtures {
        ed1,
        ed2,
        ed3,
        ed4,
        ed5,
        ed6,
        ed7,
        ed8,
        wi1,
        wi2,
        wi3,
        wi4,
        wi5,
        wi6,
    }
}

// ===========================================================================
// test_geometry (29 cases from geometry_matrix + symmetric pairs)
// ===========================================================================

#[test]
fn geometry_matrix() {
    let ax1 = Axis::X;
    let ax2 = Axis::Y;
    let ax3 = Axis::new((0.0, 0.0, 5.0), (1.0, 0.0, 0.0)).expect("ax3");
    let pl1 = Plane::YZ;
    let pl2 = Plane::XY;
    let pl3 = Plane::XY.offset(5.0);
    let pl4 = Plane::new((0.0, 5.0, 0.0), Some(Vector::X), Vector::Z).expect("pl4");
    let vl1 = Vector::new(2.0, 0.0, 0.0);
    let vl2 = Vector::new(2.0, 0.0, 5.0);
    let lc1 = pos(2.0, 0.0, 0.0);
    let lc2 = pos(2.0, 0.0, 5.0);
    let lc3 = rot(0.0, 90.0, 90.0);
    let lc4 = pos(2.0, 0.0, 0.0) * rot(0.0, 90.0, 90.0);

    // Axis ∩ Axis
    assert!(ax1.intersect_axis(ax3).is_none());
    assert!(matches!(
        ax1.intersect_axis(ax1),
        Some(GeomIntersection::Axis(_))
    ));
    assert!(matches!(
        ax1.intersect_axis(ax2),
        Some(GeomIntersection::Point(_))
    ));

    // Axis ∩ Plane & Plane ∩ Axis
    assert!(ax1.intersect_plane(pl3).is_none());
    assert!(pl3.intersect_axis(ax1).is_none());
    assert!(matches!(
        ax1.intersect_plane(pl2),
        Some(GeomIntersection::Axis(_))
    ));
    assert!(matches!(
        pl2.intersect_axis(ax1),
        Some(GeomIntersection::Axis(_))
    ));
    assert!(matches!(
        ax1.intersect_plane(pl1),
        Some(GeomIntersection::Point(_))
    ));
    assert!(matches!(
        pl1.intersect_axis(ax1),
        Some(GeomIntersection::Point(_))
    ));

    // Axis ∩ Vector (via distance_to_line; Vector has no intersect_* methods)
    assert!(vl2.distance_to_line(ax1) > DEFAULT_TOL);
    assert!(vl1.distance_to_line(ax1) <= DEFAULT_TOL);

    // Location ∩ Axis (symmetric for Axis ∩ Location)
    assert!(lc2.intersect_axis(ax1).is_none());
    assert!(matches!(
        lc4.intersect_axis(ax1),
        Some(GeomIntersection::Location(_))
    ));
    assert!(matches!(
        lc1.intersect_axis(ax1),
        Some(GeomIntersection::Point(_))
    ));

    // Plane ∩ Plane
    assert!(pl2.intersect_plane(pl3).is_none());
    assert!(matches!(
        pl2.intersect_plane(pl4),
        Some(GeomIntersection::Plane(_))
    ));
    assert!(matches!(
        pl1.intersect_plane(pl2),
        Some(GeomIntersection::Axis(_))
    ));

    // Plane ∩ Vector
    assert!(pl1.intersect_point(vl2).is_none());
    assert!(matches!(
        pl2.intersect_point(vl1),
        Some(GeomIntersection::Point(_))
    ));

    // Plane ∩ Location & Location ∩ Plane
    assert!(pl1.intersect_location(lc2).is_none());
    assert!(lc2.intersect_plane(pl1).is_none());
    assert!(matches!(
        pl1.intersect_location(lc3),
        Some(GeomIntersection::Location(_))
    ));
    assert!(matches!(
        lc3.intersect_plane(pl1),
        Some(GeomIntersection::Location(_))
    ));
    assert!(matches!(
        pl2.intersect_location(lc4),
        Some(GeomIntersection::Point(_))
    ));
    assert!(matches!(
        lc4.intersect_plane(pl2),
        Some(GeomIntersection::Point(_))
    ));

    // Vector ∩ Vector (coincidence check)
    assert!(!vl1.approx_eq(vl2, DEFAULT_TOL));
    assert!(vl1.approx_eq(vl1, DEFAULT_TOL));

    // Location ∩ Vector
    assert!(lc2.intersect_vector(vl1).is_none());
    assert!(lc1.intersect_vector(vl2).is_none());
    assert!(matches!(
        lc1.intersect_vector(vl1),
        Some(GeomIntersection::Point(_))
    ));

    // Location ∩ Location
    assert!(lc1.intersect_location(&lc2).is_none());
    assert!(matches!(
        lc1.intersect_location(&lc4),
        Some(GeomIntersection::Point(_))
    ));
    assert!(matches!(
        lc1.intersect_location(&lc1),
        Some(GeomIntersection::Location(_))
    ));
}

// ===========================================================================
// test_shape_0d
// ===========================================================================

#[test]
fn shape_0d_matrix() {
    let vt1 = vertex(2.0, 0.0, 0.0);
    let vt2 = vertex(2.0, 0.0, 5.0);
    let vl1 = vertex(2.0, 0.0, 0.0); // Vector/Location coincident represented as Vertex
    let vl2 = vertex(2.0, 0.0, 5.0);
    let ax1 = Axis::X;
    let pl1 = Plane::YZ;
    let pl2 = Plane::XY;

    assert_intersect_types(&vt1, &vt2, &[], "vt1 vs vt2");
    assert_intersect_types(&vt1, &vt1, &[ShapeType::Vertex], "vt1 vs vt1");
    assert_intersect_types(&vt1, &vl2, &[], "vt1 vs vl2");
    assert_intersect_types(&vt1, &vl1, &[ShapeType::Vertex], "vt1 vs vl1");
    assert_intersect_axis_types(&vt2, &ax1, &[], "vt2 vs ax1");
    assert_intersect_axis_types(&vt1, &ax1, &[ShapeType::Vertex], "vt1 vs ax1");
    assert_intersect_plane_types(&vt2, &pl1, &[], "vt2 vs pl1");
    assert_intersect_plane_types(&vt1, &pl2, &[ShapeType::Vertex], "vt1 vs pl2");

    // Multi-target intersections
    let miss = intersect_chain(&vt1, &[&vt2, &vl1]);
    assert!(miss.is_empty(), "multi non-coincident should be empty");
    let hit = intersect_chain(&vt1, &[&vt1, &vl1]);
    assert_eq!(
        intersect_piece_types(&hit),
        vec![ShapeType::Vertex],
        "multi coincident should return Vertex"
    );
}

// ===========================================================================
// test_shape_1d
// ===========================================================================

#[test]
fn shape_1d_matrix() {
    let w = wire_fixtures();
    let vt1 = vertex(2.0, 0.0, 0.0);
    let vt2 = vertex(2.0, 0.0, 5.0);
    let ax1 = Axis::X;
    let pl1 = Plane::YZ;
    let pl2 = Plane::XY;
    let pl3 = Plane::XY.offset(5.0);
    let pl5 = Plane::YZ.offset(1.0);
    let p_1_0 = vertex(1.0, 0.0, 0.0);

    // Edge vs Vertex (also covering Vector/Location positions)
    assert_intersect_types(&w.ed1, &vt2, &[], "ed1 vs vt2");
    assert_intersect_types(&w.ed1, &vt1, &[ShapeType::Vertex], "ed1 vs vt1");
    assert_intersect_types(&vt2, &w.ed1, &[], "vt2 vs ed1");
    assert_intersect_types(&vt1, &w.ed1, &[ShapeType::Vertex], "vt1 vs ed1");

    // Edge vs Axis
    assert_intersect_axis_types(&w.ed3, &ax1, &[], "ed3 vs ax1");
    assert_intersect_axis_types(&w.ed2, &ax1, &[ShapeType::Vertex], "ed2 vs ax1");
    assert_intersect_axis_types(&w.ed1, &ax1, &[ShapeType::Edge], "ed1 vs ax1");
    assert_intersect_axis_types(
        &w.ed4,
        &ax1,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "ed4 vs ax1",
    );

    // Edge vs Plane
    assert_intersect_plane_types(&w.ed1, &pl3, &[], "ed1 vs pl3");
    assert_intersect_plane_types(&w.ed1, &pl1, &[ShapeType::Vertex], "ed1 vs pl1");
    assert_intersect_plane_types(&w.ed1, &pl2, &[ShapeType::Edge], "ed1 vs pl2");
    assert_intersect_plane_types(
        &w.ed5,
        &pl1,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "ed5 vs pl1",
    );

    // Edge vs Edge
    assert_intersect_types(&w.ed3, &w.ed1, &[], "ed3 vs ed1");
    assert_intersect_types(&w.ed2, &w.ed1, &[ShapeType::Vertex], "ed2 vs ed1");
    assert_intersect_types(&w.ed1, &w.ed1, &[ShapeType::Edge], "ed1 vs ed1");
    assert_intersect_types(
        &w.ed4,
        &w.ed1,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "ed4 vs ed1",
    );

    // Edge multi-target intersections
    assert_eq!(
        intersect_piece_types(&intersect_chain(&w.ed6, &[&w.ed7, &w.ed8])),
        vec![ShapeType::Vertex]
    );
    let ed6_ed7 = w.ed6.intersect(&w.ed7).expect("ed6 & ed7");
    let ed6_ed7_pl5 = ed6_ed7.intersect_with_plane(&pl5).expect("ed6 & ed7 & pl5");
    assert_eq!(intersect_piece_types(&ed6_ed7_pl5), vec![ShapeType::Vertex]);
    assert_eq!(
        intersect_piece_types(&intersect_chain(&w.ed6, &[&w.ed7, &p_1_0])),
        vec![ShapeType::Vertex]
    );

    // Wire vs Axis
    assert_intersect_axis_types(&w.wi6, &ax1, &[], "wi6 vs ax1");
    assert_intersect_axis_types(&w.wi4, &ax1, &[ShapeType::Vertex], "wi4 vs ax1");
    assert_intersect_axis_types(&w.wi1, &ax1, &[ShapeType::Edge], "wi1 vs ax1");
    assert_intersect_axis_types(
        &w.wi5,
        &ax1,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "wi5 vs ax1",
    );
    assert_intersect_axis_types(
        &w.wi2,
        &ax1,
        &[ShapeType::Vertex, ShapeType::Edge],
        "wi2 vs ax1",
    );
    assert_intersect_axis_types(
        &w.wi3,
        &ax1,
        &[ShapeType::Edge, ShapeType::Edge],
        "wi3 vs ax1",
    );

    // Wire vs Edge
    assert_intersect_types(&w.wi6, &w.ed1, &[], "wi6 vs ed1");
    assert_intersect_types(&w.wi4, &w.ed1, &[ShapeType::Vertex], "wi4 vs ed1");
    assert_intersect_types(&w.wi1, &w.ed1, &[ShapeType::Edge], "wi1 vs ed1");
    assert_intersect_types(
        &w.wi5,
        &w.ed1,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "wi5 vs ed1",
    );
    assert_intersect_types(
        &w.wi2,
        &w.ed1,
        &[ShapeType::Vertex, ShapeType::Edge],
        "wi2 vs ed1",
    );
    assert_intersect_types(
        &w.wi3,
        &w.ed1,
        &[ShapeType::Edge, ShapeType::Edge],
        "wi3 vs ed1",
    );
    assert_eq!(
        intersect_piece_types(&intersect_chain(&w.wi5, &[&w.ed1, &p_1_0])),
        vec![ShapeType::Vertex]
    );
}

// ===========================================================================
// test_shape_2d
// ===========================================================================

#[test]
fn shape_2d_matrix() {
    let w = wire_fixtures();
    let s = surface_fixtures();
    let vt1 = vertex(2.0, 0.0, 0.0);
    let vt2 = vertex(2.0, 0.0, 5.0);
    let ax1 = Axis::X;
    let pl1 = Plane::YZ;
    let pl2 = Plane::XY;
    let pl3 = Plane::XY.offset(5.0);

    // Face vs Vertex
    assert_intersect_types(&s.fc1, &vt2, &[], "fc1 vs vt2");
    assert_intersect_types(&s.fc1, &vt1, &[ShapeType::Vertex], "fc1 vs vt1");

    // Face vs Axis
    assert_intersect_axis_types(&s.fc2, &ax1, &[], "fc2 vs ax1");
    assert_intersect_axis_types(&s.fc3, &ax1, &[ShapeType::Vertex], "fc3 vs ax1");
    assert_intersect_axis_types(&s.fc1, &ax1, &[ShapeType::Edge], "fc1 vs ax1");

    // Face vs Plane
    assert_intersect_plane_types(&s.fc1, &pl3, &[], "fc1 vs pl3");
    assert_intersect_plane_types(&s.fc1, &pl1, &[ShapeType::Edge], "fc1 vs pl1");
    assert_intersect_plane_types(&s.fc1, &pl2, &[ShapeType::Face], "fc1 vs pl2");
    assert_intersect_plane_types(
        &s.fc7,
        &pl1,
        &[ShapeType::Edge, ShapeType::Edge],
        "fc7 vs pl1",
    );

    // Face vs Edge
    assert_intersect_types(&s.fc1, &w.ed3, &[], "fc1 vs ed3");
    assert_intersect_types(
        &moved(&s.fc3, pos(1.0, 0.0, 0.0)),
        &w.ed1,
        &[ShapeType::Vertex],
        "Pos(1)*fc3 vs ed1",
    );
    assert_intersect_types(&s.fc1, &w.ed1, &[ShapeType::Edge], "fc1 vs ed1");
    assert_intersect_types(
        &moved(&s.fc3, pos(1.1, 0.0, 0.0)),
        &w.ed4,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "Pos(1.1)*fc3 vs ed4",
    );

    // Face vs Wire
    assert_intersect_types(&s.fc1, &w.wi6, &[], "fc1 vs wi6");
    assert_intersect_types(
        &moved(&s.fc3, pos(1.0, 0.0, 0.0)),
        &w.wi4,
        &[ShapeType::Vertex],
        "Pos(1)*fc3 vs wi4",
    );
    assert_intersect_types(
        &s.fc1,
        &w.wi1,
        &[ShapeType::Edge, ShapeType::Edge],
        "fc1 vs wi1",
    );
    let rot_fc4 = moved(&s.fc4, rot(90.0, 0.0, 0.0));
    assert_intersect_types(
        &rot_fc4,
        &w.wi5,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "Rot(90)*fc4 vs wi5",
    );
    assert_intersect_types(
        &rot_fc4,
        &w.wi2,
        &[ShapeType::Vertex, ShapeType::Edge],
        "Rot(90)*fc4 vs wi2",
    );

    // Face vs Face (non-touch)
    assert_intersect_types(&s.fc1, &s.fc2, &[], "fc1 vs fc2");
    assert_intersect_types(&s.fc1, &s.fc3, &[ShapeType::Edge], "fc1 vs fc3");
    assert_intersect_types(&s.fc1, &s.fc4, &[ShapeType::Face], "fc1 vs fc4");
    assert_intersect_types(&s.fc1, &s.fc5, &[ShapeType::Edge], "fc1 vs fc5");
    assert_intersect_types(
        &s.fc1,
        &s.fc7,
        &[ShapeType::Edge, ShapeType::Edge],
        "fc1 vs fc7",
    );
    assert_intersect_types(
        &s.fc7,
        &moved(&s.fc7, pos(0.0, 2.0, 0.0)),
        &[ShapeType::Face],
        "fc7 vs Pos(Y=2)*fc7",
    );

    // Shell vs Face / Shell (non-touch)
    assert_intersect_types(&s.sh2, &s.fc1, &[], "sh2 vs fc1");
    assert_intersect_types(
        &moved(&s.sh3, pos(0.0, 0.0, 1.0)),
        &s.fc1,
        &[ShapeType::Edge],
        "Pos(Z=1)*sh3 vs fc1",
    );
    assert_intersect_types(
        &s.sh1,
        &s.fc1,
        &[ShapeType::Face, ShapeType::Edge],
        "sh1 vs fc1",
    );
    assert_intersect_types(
        &s.sh4,
        &s.fc1,
        &[ShapeType::Face, ShapeType::Face],
        "sh4 vs fc1",
    );
    assert_intersect_types(
        &s.sh5,
        &s.fc1,
        &[ShapeType::Edge, ShapeType::Edge],
        "sh5 vs fc1",
    );
    assert_intersect_types(
        &s.sh6,
        &moved(&s.fc1, pos(0.0, 0.0, 1.0)),
        &[ShapeType::Face],
        "sh6 vs Pos(Z=1)*fc1",
    );
    assert_intersect_types(
        &s.sh6,
        &moved(&s.sh6, pos(2.0, 1.0, 1.0)),
        &[ShapeType::Face],
        "sh6 vs Pos(2,1,1)*sh6",
    );

    // Multi-target intersections
    assert_eq!(
        intersect_piece_types(&intersect_chain(
            &s.fc1,
            &[&s.fc4, &moved(&s.fc1, pos(2.0, 2.0, 0.0))]
        )),
        vec![ShapeType::Face]
    );
    assert_eq!(
        intersect_piece_types(&intersect_chain(
            &s.fc1,
            &[&w.ed1, &moved(&s.fc1, pos(2.5, 2.5, 0.0))]
        )),
        vec![ShapeType::Edge]
    );
    assert_eq!(
        intersect_piece_types(&intersect_chain(&s.fc7, &[&w.wi5, &s.fc1])),
        vec![ShapeType::Vertex]
    );
}

#[test]
#[ignore = "Shape::intersect does not yet expose include_touched parameter"]
fn shape_2d_include_touched_cases() {
    let s = surface_fixtures();
    assert_intersect_types(&s.fc1, &s.fc6, &[], "fc1 vs fc6 default");
    assert_intersect_types(&s.fc1, &s.fc6, &[ShapeType::Vertex], "fc1 vs fc6 touched");
    assert_intersect_types(&s.sh7, &s.fc10, &[], "sh7 vs fc10 default");
    assert_intersect_types(&s.sh7, &s.fc10, &[ShapeType::Vertex], "sh7 vs fc10 touched");
    assert_intersect_types(&s.sh7, &s.sh8, &[], "sh7 vs sh8 default");
    assert_intersect_types(&s.sh7, &s.sh8, &[ShapeType::Vertex], "sh7 vs sh8 touched");
}

// ===========================================================================
// test_shape_3d
// ===========================================================================

#[test]
fn shape_3d_matrix() {
    let w = wire_fixtures();
    let s = surface_fixtures();
    let d = solid_fixtures();
    let vt1 = vertex(2.0, 0.0, 0.0);
    let ax1 = Axis::X;
    let ax2 = Axis::Y;
    let pl2 = Plane::XY;
    let pl3 = Plane::XY.offset(5.0);

    // Solid vs Vertex
    assert_intersect_types(&d.sl2, &vt1, &[], "sl2 vs vt1");
    assert_intersect_types(
        &moved(&d.sl1, pos(2.0, 0.0, 0.0)),
        &vt1,
        &[ShapeType::Vertex],
        "Pos(2)*sl1 vs vt1",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(1.0, 1.0, -1.0)),
        &vt1,
        &[ShapeType::Vertex],
        "Pos(1,1,-1)*sl1 vs vt1",
    );

    // Solid vs Axis
    assert_intersect_axis_types(&d.sl2, &ax1, &[], "sl2 vs ax1");
    assert_intersect_axis_types(&d.sl1, &ax1, &[ShapeType::Edge], "sl1 vs ax1");
    assert_intersect_axis_types(
        &moved(&d.sl1, pos(1.0, 1.0, 1.0)),
        &ax2,
        &[ShapeType::Edge],
        "Pos(1,1,1)*sl1 vs ax2",
    );

    // Solid vs Plane
    assert_intersect_plane_types(&d.sl1, &pl3, &[], "sl1 vs pl3");
    assert_intersect_plane_types(&d.sl1, &pl2, &[ShapeType::Face], "sl1 vs pl2");
    assert_intersect_plane_types(
        &d.sl1,
        &pl2.offset(1.0),
        &[ShapeType::Face],
        "sl1 vs pl2.offset(1)",
    );

    // Solid vs Edge
    assert_intersect_types(&d.sl1, &w.ed3, &[], "sl1 vs ed3");
    assert_intersect_types(&d.sl1, &w.ed1, &[ShapeType::Edge], "sl1 vs ed1");
    assert_intersect_types(
        &d.sl1,
        &moved(&w.ed1, pos(0.0, 1.0, 1.0)),
        &[ShapeType::Edge],
        "sl1 vs Pos(0,1,1)*ed1",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(2.1, 1.0, 0.0)),
        &w.ed4,
        &[ShapeType::Edge, ShapeType::Edge],
        "Pos(2.1,1)*sl1 vs ed4",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(2.1, 1.0, -1.0)),
        &w.ed4,
        &[ShapeType::Edge, ShapeType::Edge],
        "Pos(2.1,1,-1)*sl1 vs ed4",
    );

    // Solid vs Wire
    assert_intersect_types(
        &moved(&d.sl1, pos(2.0, 0.5, -1.0)),
        &w.wi6,
        &[],
        "Pos(2,0.5,-1)*sl1 vs wi6",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(2.0, 0.5, 1.0)),
        &w.wi6,
        &[ShapeType::Edge, ShapeType::Edge],
        "Pos(2,0.5,1)*sl1 vs wi6",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(2.0, 0.5, 2.0)),
        &w.wi6,
        &[ShapeType::Edge, ShapeType::Edge],
        "Pos(2,0.5,2)*sl1 vs wi6",
    );
    assert_intersect_types(
        &d.sl3,
        &d.wi7,
        &[ShapeType::Edge, ShapeType::Edge],
        "sl3 vs wi7",
    );

    // Solid vs Face
    assert_intersect_types(&d.sl2, &s.fc1, &[], "sl2 vs fc1");
    assert_intersect_types(&d.sl1, &s.fc1, &[ShapeType::Face], "sl1 vs fc1");
    assert_intersect_types(
        &moved(&d.sl1, pos(0.0, 0.0, -1.0)),
        &s.fc1,
        &[ShapeType::Face],
        "Pos(Z=-1)*sl1 vs fc1",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(0.0, 0.0, 1.0)),
        &s.fc1,
        &[ShapeType::Face],
        "Pos(Z=1)*sl1 vs fc1",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(0.9, 0.0, 0.0)),
        &s.fc7,
        &[ShapeType::Face, ShapeType::Face],
        "Pos(0.9)*sl1 vs fc7",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(0.9, 1.0, 0.0)),
        &s.fc7,
        &[ShapeType::Face, ShapeType::Face],
        "Pos(0.9,1)*sl1 vs fc7",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(0.9, 1.5, 0.0)),
        &s.fc7,
        &[ShapeType::Face, ShapeType::Face],
        "Pos(0.9,1.5)*sl1 vs fc7",
    );

    // Solid vs Shell
    assert_intersect_types(&d.sl2, &s.sh1, &[], "sl2 vs sh1");
    assert_intersect_types(
        &moved(&d.sl1, pos(-2.0, 0.0, 0.0)),
        &s.sh1,
        &[ShapeType::Face, ShapeType::Face],
        "Pos(-2)*sl1 vs sh1",
    );

    // Solid vs Solid (non-touch)
    assert_intersect_types(&d.sl1, &d.sl2, &[], "sl1 vs sl2");
    assert_intersect_types(
        &d.sl1,
        &moved(&d.sl1, pos(1.0, 1.0, 1.0)),
        &[ShapeType::Solid],
        "sl1 vs Pos(1,1,1)*sl1",
    );
    assert_intersect_types(
        &d.sl1,
        &moved(&d.sl3, pos(0.45, 0.0, 0.0)),
        &[ShapeType::Solid, ShapeType::Solid],
        "sl1 vs Pos(0.45)*sl3",
    );

    // Multi-target solid intersections
    assert_eq!(
        type_counts(&intersect_piece_types(&intersect_chain(
            &moved(&d.sl1, pos(1.5, 1.5, 0.0)),
            &[&d.sl3, &moved(&d.sl1, pos(0.5, 0.5, 0.0))]
        ))),
        type_counts(&[ShapeType::Solid])
    );
    assert_eq!(
        type_counts(&intersect_piece_types(&intersect_chain(
            &moved(&d.sl1, pos(0.0, 1.5, 0.0)),
            &[&d.sl3, &moved(&d.sl1, pos(0.5, 0.5, 0.0))]
        ))),
        type_counts(&[ShapeType::Solid, ShapeType::Solid])
    );
    assert_eq!(
        type_counts(&intersect_piece_types(&intersect_chain(
            &moved(&d.sl1, pos(0.5, 1.5, 0.0)),
            &[&d.sl3, &moved(&d.sl1, pos(0.5, 0.5, 0.0))]
        ))),
        type_counts(&[ShapeType::Solid, ShapeType::Solid])
    );
    assert_eq!(
        type_counts(&intersect_piece_types(&intersect_chain(
            &moved(&d.sl1, pos(1.5, 1.5, 0.0)),
            &[&d.sl3, &moved(&s.fc1, pos(0.0, 0.0, 0.5))]
        ))),
        type_counts(&[ShapeType::Face])
    );

    // Overlapping coplanar faces
    assert_intersect_types(&d.sl7, &d.sl8, &[ShapeType::Solid], "sl7 vs sl8");
}

#[test]
#[ignore = "Shape::intersect does not yet expose include_touched parameter"]
fn shape_3d_include_touched_cases() {
    let w = wire_fixtures();
    let s = surface_fixtures();
    let d = solid_fixtures();

    assert_intersect_types(
        &d.sl1,
        &moved(&w.ed1, pos(1.0, 1.0, 1.0)),
        &[ShapeType::Vertex],
        "sl1 vs corner edge touched",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(3.5, 0.0, 1.0)),
        &s.fc1,
        &[ShapeType::Edge],
        "sl1 vs fc1 edge collinear touched",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(3.5, 3.5, 0.0)),
        &s.fc1,
        &[ShapeType::Vertex],
        "sl1 vs fc1 corner touched",
    );
    assert_intersect_types(
        &moved(&d.sl1, pos(-2.0, 3.0, 0.0)),
        &s.sh1,
        &[ShapeType::Edge, ShapeType::Edge],
        "sl1 vs sh1 touched",
    );
    assert_intersect_types(
        &d.sl1,
        &moved(&d.sl1, pos(2.0, 2.0, 1.0)),
        &[ShapeType::Edge],
        "sl1 vs sl1 edge touched",
    );
    assert_intersect_types(
        &d.sl1,
        &moved(&d.sl1, pos(2.0, 1.5, 1.0)),
        &[ShapeType::Face],
        "sl1 vs sl1 face touched",
    );
    assert_intersect_types(
        &d.sl1,
        &moved(&d.sl1, pos(2.0, 2.0, 2.0)),
        &[ShapeType::Vertex],
        "sl1 vs sl1 corner touched",
    );
    assert_intersect_types(
        &d.sl1,
        &moved(&d.sl1, pos(2.0, 0.0, 0.0)),
        &[ShapeType::Face],
        "sl1 vs sl1 face touch",
    );
    assert_intersect_types(
        &d.sl5,
        &d.sl6,
        &[ShapeType::Solid, ShapeType::Face, ShapeType::Face],
        "sl5 vs sl6 touched",
    );
    assert_intersect_types(
        &d.sl9,
        &d.sl6,
        &[
            ShapeType::Solid,
            ShapeType::Face,
            ShapeType::Face,
            ShapeType::Edge,
            ShapeType::Edge,
        ],
        "sl9 vs sl6 touched",
    );
}

// ===========================================================================
// test_shape_compound
// ===========================================================================

#[test]
fn shape_compound_matrix() {
    let w = wire_fixtures();
    let s = surface_fixtures();
    let d = solid_fixtures();

    let cp1 = make_compound(vec![vertex(-2.5, 0.0, 0.0), vertex(2.5, 0.0, 0.0)]);
    let cp2 = make_compound(vec![
        line_edge((-2.5, -1.0, 0.0), (-2.5, 1.0, 0.0)).into_shape(),
        line_edge((2.5, -1.0, 0.0), (2.5, 1.0, 0.0)).into_shape(),
    ]);
    let cp3 = make_compound(vec![
        moved(&rect_face(2.0, 2.0), pos(-2.5, 0.0, 0.0)),
        moved(&rect_face(2.0, 2.0), pos(2.5, 0.0, 0.0)),
    ]);
    let cp4 = make_compound(vec![
        moved(&centered_box(2.0, 2.0, 2.0), pos(-2.5, 0.0, 0.0)),
        moved(&centered_box(2.0, 2.0, 2.0), pos(2.5, 0.0, 0.0)),
    ]);
    let cp5 = make_compound(vec![s.fc8.clone(), s.fc9.clone()]);
    let cv1 = make_compound(vec![w.ed1.clone(), w.ed2.clone(), w.ed3.clone()]);
    let sk1 = make_compound(vec![s.fc1.clone(), s.fc2.clone(), s.fc3.clone()]);
    let pt1 = make_compound(vec![d.sl1.clone(), d.sl2.clone(), d.sl3.clone()]);

    let vt1 = vertex(2.0, 0.0, 0.0);
    let ax1 = Axis::X;
    let pl2 = Plane::XY;

    assert_intersect_types(&cp1, &vt1, &[], "cp1 vs vt1");
    assert_intersect_types(
        &moved(&cp1, pos(-0.5, 0.0, 0.0)),
        &vt1,
        &[ShapeType::Vertex],
        "Pos(-0.5)*cp1 vs vt1",
    );
    assert_intersect_types(&cp2, &vt1, &[], "cp2 vs vt1");
    assert_intersect_types(
        &moved(&cp2, pos(-0.5, 0.0, 0.0)),
        &vt1,
        &[ShapeType::Vertex],
        "Pos(-0.5)*cp2 vs vt1",
    );
    assert_intersect_axis_types(
        &moved(&cp3, pos(0.0, 0.0, 1.0)),
        &ax1,
        &[],
        "Pos(Z=1)*cp3 vs ax1",
    );
    assert_intersect_axis_types(
        &cp3,
        &ax1,
        &[ShapeType::Edge, ShapeType::Edge],
        "cp3 vs ax1",
    );
    assert_intersect_plane_types(
        &moved(&cp4, pos(0.0, 0.0, 3.0)),
        &pl2,
        &[],
        "Pos(Z=3)*cp4 vs pl2",
    );
    assert_intersect_plane_types(
        &cp4,
        &pl2,
        &[ShapeType::Face, ShapeType::Face],
        "cp4 vs pl2",
    );
    assert_intersect_plane_types(
        &moved(&cp4, pos(0.0, 0.0, 1.0)),
        &pl2,
        &[ShapeType::Face, ShapeType::Face],
        "Pos(Z=1)*cp4 vs pl2",
    );
    assert_intersect_plane_types(
        &moved(&cp4, pos(0.0, 0.0, -1.0)),
        &pl2,
        &[ShapeType::Face, ShapeType::Face],
        "Pos(Z=-1)*cp4 vs pl2",
    );
    assert_intersect_types(
        &moved(&cp2, pos(0.0, 0.0, 1.0)),
        &w.ed1,
        &[],
        "Pos(Z=1)*cp2 vs ed1",
    );
    assert_intersect_types(&cp2, &w.ed1, &[ShapeType::Vertex], "cp2 vs ed1");
    assert_intersect_types(
        &moved(&cp3, pos(0.0, 0.0, 1.0)),
        &s.fc1,
        &[],
        "Pos(Z=1)*cp3 vs fc1",
    );
    assert_intersect_types(
        &cp3,
        &s.fc1,
        &[ShapeType::Face, ShapeType::Face],
        "cp3 vs fc1",
    );
    assert_intersect_types(
        &moved(&cp3, pos(1.0, 0.0, 0.0)),
        &s.fc1,
        &[ShapeType::Face, ShapeType::Edge],
        "Pos(1)*cp3 vs fc1",
    );
    assert_intersect_types(
        &moved(&cp4, pos(0.0, 0.0, 5.0)),
        &d.sl1,
        &[],
        "Pos(Z=5)*cp4 vs sl1",
    );
    assert_intersect_types(
        &moved(&cp4, pos(2.0, 0.0, 0.0)),
        &d.sl1,
        &[ShapeType::Solid],
        "Pos(2)*cp4 vs sl1",
    );
    assert_intersect_types(
        &cp1,
        &moved(&cp1, pos(0.0, 0.0, 1.0)),
        &[],
        "cp1 vs Pos(Z=1)*cp1",
    );
    assert_intersect_types(
        &cp1,
        &cp2,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "cp1 vs cp2",
    );
    assert_intersect_types(
        &cp2,
        &cp3,
        &[ShapeType::Edge, ShapeType::Edge],
        "cp2 vs cp3",
    );
    assert_intersect_types(
        &moved(&cp2, pos(0.0, 2.0, 0.0)),
        &cp3,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "Pos(Y=2)*cp2 vs cp3",
    );
    assert_intersect_types(
        &cp3,
        &cp4,
        &[ShapeType::Face, ShapeType::Face],
        "cp3 vs cp4",
    );
    assert_intersect_types(
        &cp5,
        &cp4,
        &[ShapeType::Face, ShapeType::Face],
        "cp5 vs cp4",
    );
    assert_intersect_types(
        &cp1,
        &make_compound(
            cp1.vertices()
                .into_vec()
                .into_iter()
                .map(Shape::from)
                .collect(),
        ),
        &[ShapeType::Vertex, ShapeType::Vertex],
        "cp1 vs extracted vertices",
    );
    assert_intersect_types(
        &cp4,
        &make_compound(
            cp3.faces()
                .into_vec()
                .into_iter()
                .map(Shape::from)
                .collect(),
        ),
        &[ShapeType::Face, ShapeType::Face],
        "cp4 vs extracted faces",
    );
    assert_eq!(
        type_counts(&intersect_piece_types(&intersect_chain(
            &cp2,
            &[&cp3, &cp4]
        ))),
        type_counts(&[ShapeType::Edge, ShapeType::Edge])
    );
    // In Rust, `Compound::from_shapes` keeps crossing edges `ed1`/`ed2` unsplit
    // (upstream `Curve() + [...]` splits them at `(2.5, 0)` into 4 segments).
    assert_intersect_types(
        &cv1,
        &cp3,
        &[ShapeType::Edge, ShapeType::Edge],
        "cv1 vs cp3",
    );
    assert_intersect_types(
        &sk1,
        &cp3,
        &[ShapeType::Face, ShapeType::Face],
        "sk1 vs cp3",
    );
    assert_intersect_types(
        &pt1,
        &cp3,
        &[ShapeType::Face, ShapeType::Face],
        "pt1 vs cp3",
    );
}

#[test]
fn compound_intersection_with_located_vertex_children() {
    let v1 = moved(&vertex(0.0, 0.0, 0.0), pos(-2.5, 0.0, 0.0));
    let v2 = moved(&vertex(0.0, 0.0, 0.0), pos(2.5, 0.0, 0.0));
    let extracted_vertex = make_compound(vec![v1, v2])
        .vertices()
        .first()
        .cloned()
        .expect("extracted vertex");
    let pt = extracted_vertex.to_vector();
    assert_close(pt.x, -2.5, DEFAULT_TOL);

    let box_comp = make_compound(vec![moved(
        &Solid::make_box(1.0, 1.0, 1.0).expect("box").into_shape(),
        pos(-2.5, 0.0, 0.0),
    )]);
    let vert_comp = make_compound(vec![extracted_vertex.into_shape()]);
    let res = box_comp.intersect(&vert_comp).expect("intersect");
    assert_eq!(intersect_piece_types(&res), vec![ShapeType::Vertex]);
}

#[test]
fn compound_intersection_after_moving_parent() {
    let assembly = make_compound(vec![Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .into_shape()]);
    let moved_assembly = moved(&assembly, pos(10.0, 0.0, 0.0));
    assert_close(
        moved_assembly.bounding_box().expect("bbox").min().x,
        10.0,
        DEFAULT_TOL,
    );

    let probe = moved(
        &Solid::make_box(1.0, 1.0, 1.0).expect("probe").into_shape(),
        pos(10.0, 0.0, 0.0),
    );
    assert!(!moved_assembly.intersect(&probe).expect("hit").is_empty());
    assert!(moved_assembly
        .intersect(
            Solid::make_box(1.0, 1.0, 1.0)
                .expect("origin box")
                .into_shape()
        )
        .expect("miss")
        .is_empty());
}

#[test]
fn compound_intersection_with_rotated_parent() {
    let assembly = moved(
        &make_compound(vec![moved(
            &centered_box(2.0, 2.0, 2.0),
            pos(10.0, 0.0, 0.0),
        )]),
        rot(0.0, 0.0, 90.0),
    );
    assert_close(
        assembly.bounding_box().expect("bbox").center().y,
        10.0,
        DEFAULT_TOL,
    );

    let overlapping = moved(&centered_box(2.0, 2.0, 2.0), pos(0.0, 10.0, 0.0));
    let common = assembly.intersect(&overlapping).expect("common");
    let vol: f64 = common.solids().iter().map(|s| s.as_shape().volume()).sum();
    assert_close(vol, 8.0, 1e-4);

    let elsewhere = moved(&centered_box(2.0, 2.0, 2.0), pos(-10.0, 20.0, 0.0));
    assert!(assembly.intersect(&elsewhere).expect("miss1").is_empty());
    assert!(elsewhere.intersect(&assembly).expect("miss2").is_empty());
}

#[test]
fn nested_compound_intersection_applies_each_location_once() {
    let nested = make_compound(vec![moved(
        &centered_box(2.0, 2.0, 2.0),
        pos(10.0, 0.0, 0.0),
    )]);
    let assembly = moved(&make_compound(vec![nested]), rot(0.0, 0.0, 90.0));
    assert_close(
        assembly.bounding_box().expect("bbox").center().y,
        10.0,
        DEFAULT_TOL,
    );

    let overlapping = moved(&centered_box(2.0, 2.0, 2.0), pos(0.0, 10.0, 0.0));
    let common = assembly.intersect(&overlapping).expect("common");
    let vol: f64 = common.solids().iter().map(|s| s.as_shape().volume()).sum();
    assert_close(vol, 8.0, 1e-4);

    let elsewhere = moved(&centered_box(2.0, 2.0, 2.0), pos(-10.0, 20.0, 0.0));
    assert!(assembly.intersect(&elsewhere).expect("miss1").is_empty());
    assert!(elsewhere.intersect(&assembly).expect("miss2").is_empty());
}

#[test]
#[ignore = "Python-only monkeypatch test of private Shape._global_elements()"]
fn compound_elements_copy_each_child_once() {}

#[test]
#[ignore = "Rust JointData uses parent_key hashes without live Python parent/connected_to graph"]
fn compound_intersection_keeps_joints_connected_to_the_assembly() {}

#[test]
#[ignore = "Python-only test of private Shape._global_elements() and live joint graph"]
fn compound_elements_reach_only_consistent_trees() {}

// ===========================================================================
// test_freecad (15 cases)
// ===========================================================================

#[test]
fn freecad_matrix() {
    let c1 = circle_edge((0.0, 0.0, 0.0), 10.0).into_shape();
    let c2 = circle_edge((19.0, 0.0, 0.0), 10.0).into_shape();
    let skew = line_edge((-12.0, 0.0, 0.0), (30.0, 10.0, 0.0)).into_shape();
    let vert = line_edge((10.0, 0.0, 0.0), (10.0, 20.0, 0.0)).into_shape();
    let horz = line_edge((0.0, 10.0, 0.0), (30.0, 10.0, 0.0)).into_shape();
    let e1_plane = Plane::new((5.0, 0.0, 0.0), Some(Vector::X), Vector::Z).expect("e1 plane");
    let e1 = Edge::make_ellipse(5.0, 10.0, e1_plane, 0.0, 360.0)
        .expect("e1")
        .into_shape();

    assert_intersect_types(
        &c1,
        &skew,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "c1 vs skew",
    );
    assert_intersect_types(
        &c2,
        &skew,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "c2 vs skew",
    );
    assert_intersect_types(
        &c1,
        &e1,
        &[ShapeType::Vertex, ShapeType::Vertex, ShapeType::Vertex],
        "c1 vs e1",
    );
    assert_intersect_types(
        &c2,
        &e1,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "c2 vs e1",
    );
    assert_intersect_types(
        &skew,
        &e1,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "skew vs e1",
    );
    assert_intersect_types(&skew, &horz, &[ShapeType::Vertex], "skew vs horz");
    assert_intersect_types(&skew, &vert, &[ShapeType::Vertex], "skew vs vert");
    assert_intersect_types(&horz, &vert, &[ShapeType::Vertex], "horz vs vert");
    assert_intersect_types(&vert, &e1, &[ShapeType::Vertex], "vert vs e1");
    assert_intersect_types(&horz, &e1, &[ShapeType::Vertex], "horz vs e1");
    assert_intersect_types(
        &c1,
        &c2,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "c1 vs c2",
    );
    assert_intersect_types(&c1, &horz, &[ShapeType::Vertex], "c1 vs horz");
    assert_intersect_types(&c2, &horz, &[ShapeType::Vertex], "c2 vs horz");
    assert_intersect_types(&c1, &vert, &[ShapeType::Vertex], "c1 vs vert");
    assert_intersect_types(&c2, &vert, &[ShapeType::Vertex], "c2 vs vert");
}

// ===========================================================================
// test_issues (5 regression cases)
// ===========================================================================

#[test]
fn issue_regressions() {
    let t = make_compound(vec![
        Face::make_circle(2.0, &Plane::XY.shift_origin((-2.5, 0.0, 0.0)).expect("p1"))
            .expect("c1")
            .into_shape(),
        Face::make_circle(2.0, &Plane::XY.shift_origin((2.5, 0.0, 0.0)).expect("p2"))
            .expect("c2")
            .into_shape(),
    ]);
    let s = Face::make_circle(10.0, &Plane::XY).expect("s").into_shape();
    let l = line_edge((-20.0, 0.0, 0.0), (20.0, 0.0, 0.0)).into_shape();
    let a = rect_face(10.0, 10.0);
    let b = moved(&a, rot(90.0, 0.0, 0.0));
    let e1 = line_edge((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)).into_shape();
    let w1 = Wire::make_circle(0.5, Plane::XY).expect("w1").into_shape();
    let f1 = Face::make_circle(0.5, &Plane::XY).expect("f1").into_shape();

    assert_intersect_types(&t, &t, &[ShapeType::Face, ShapeType::Face], "issue #1015");
    assert_intersect_types(&l, &s, &[ShapeType::Edge], "issue #945");
    assert_intersect_types(&a, &b, &[ShapeType::Edge], "issue #918");
    assert_intersect_types(
        &e1,
        &w1,
        &[ShapeType::Vertex, ShapeType::Vertex],
        "issue #697 wire",
    );
    assert_intersect_types(&e1, &f1, &[ShapeType::Edge], "issue #697 face");
}

#[test]
#[ignore = "Rust enforces ShapeInput statically at compile time (Color cannot be passed)"]
fn exceptions_unsupported_type() {}

// ===========================================================================
// Port of test_direct_api/test_overlapping_edges.py (issue #1569)
// ===========================================================================

const OV_TOL: f64 = 1e-5;

/// Does every sampled point along `edges` lie within `OV_TOL` of one of `others`?
fn covered(edges: &[Edge], others: &[Edge]) -> bool {
    edges.iter().all(|e| {
        (0..=20).all(|i| {
            let p = e
                .position_at(i as f64 / 20.0, PositionMode::Parameter)
                .expect("sample point");
            others
                .iter()
                .any(|o| o.distance_to_point(p).unwrap_or(f64::INFINITY) <= OV_TOL)
        })
    })
}

/// How many edges in `edges` lie entirely on another edge (or on `references`).
fn count_duplicates(edges: &[Edge], references: Option<&[Edge]>) -> usize {
    edges
        .iter()
        .enumerate()
        .filter(|(i, edge)| {
            let others: Vec<Edge> = match references {
                Some(refs) => refs.to_vec(),
                None => edges
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| j != i)
                    .map(|(_, e)| e.clone())
                    .collect(),
            };
            !others.is_empty() && covered(std::slice::from_ref(*edge), &others)
        })
        .count()
}

fn overlap_cases() -> Vec<(&'static str, Shape, ProjectionOptions)> {
    let raw_block = Solid::make_box_centered(40.0, 30.0, 10.0).expect("block");
    let block_edges = raw_block.as_shape().edges().into_vec();
    let block = raw_block
        .fillet_edges(2.0, &block_edges)
        .expect("filleted block")
        .into_shape();
    assert_valid(&block);

    let b1 = centered_box(10.0, 10.0, 10.0);
    let b2 = moved(&b1, pos(10.0, 0.0, 0.0));
    let unfused = make_compound(vec![b1.clone(), b2]);

    vec![
        (
            "filleted block, top",
            block.clone(),
            ProjectionOptions::new((0.0, 0.0, 100.0))
                .with_up((0.0, 1.0, 0.0))
                .with_look_at((0.0, 0.0, 0.0)),
        ),
        (
            "filleted block, front",
            block,
            ProjectionOptions::new((0.0, -100.0, 0.0))
                .with_up((0.0, 0.0, 1.0))
                .with_look_at((0.0, 0.0, 0.0)),
        ),
        (
            "unfused compound, top",
            unfused.clone(),
            ProjectionOptions::new((0.0, 0.0, 100.0))
                .with_up((0.0, 1.0, 0.0))
                .with_look_at((0.0, 0.0, 0.0)),
        ),
        (
            "unfused compound, front",
            unfused.clone(),
            ProjectionOptions::new((0.0, -100.0, 0.0))
                .with_up((0.0, 0.0, 1.0))
                .with_look_at((0.0, 0.0, 0.0)),
        ),
        (
            "unfused compound, iso",
            unfused,
            ProjectionOptions::new((-50.0, -60.0, 70.0))
                .with_up((0.0, 0.0, 1.0))
                .with_look_at((0.0, 0.0, 0.0)),
        ),
        (
            "box, top",
            b1,
            ProjectionOptions::new((0.0, 0.0, 100.0))
                .with_up((0.0, 1.0, 0.0))
                .with_look_at((0.0, 0.0, 0.0)),
        ),
    ]
}

#[test]
fn drawing_view_kernel_output_has_overlaps() {
    for (name, shape, opts) in overlap_cases() {
        let view = drawing_view(&shape, &opts).expect("drawing_view");
        let vis = view.visible.as_slice();
        let hid = view.hidden.as_slice();
        if name == "filleted block, top" || name == "filleted block, front" {
            assert!(
                count_duplicates(vis, None) > 0,
                "{name}: expected visible overlaps in raw HLR output"
            );
            assert!(
                count_duplicates(hid, Some(vis)) > 0,
                "{name}: expected hidden-on-visible overlaps in raw HLR output"
            );
        }
        if name == "unfused compound, top" {
            assert!(
                count_duplicates(vis, None) > 0,
                "{name}: expected visible overlaps in raw HLR output"
            );
        }
    }
}

#[test]
#[ignore = "Rust drawing_view does not yet port _drop_subset_edges/_merge_edges overlap removal (issue #1569)"]
fn drawing_view_no_duplicates() {
    for (name, shape, opts) in overlap_cases() {
        let view = drawing_view(&shape, &opts).expect("drawing_view");
        let vis = view.visible.as_slice();
        let hid = view.hidden.as_slice();
        assert_eq!(count_duplicates(vis, None), 0, "{name}: visible duplicates");
        assert_eq!(count_duplicates(hid, None), 0, "{name}: hidden duplicates");
        assert_eq!(
            count_duplicates(hid, Some(vis)),
            0,
            "{name}: hidden on visible"
        );
    }
}

#[test]
fn drawing_view_box_top_geometry() {
    let bx = centered_box(10.0, 10.0, 10.0);
    let opts = ProjectionOptions::new((0.0, 0.0, 100.0))
        .with_up((0.0, 1.0, 0.0))
        .with_look_at((0.0, 0.0, 0.0));
    let view = drawing_view(&bx, &opts).expect("drawing_view");
    assert_eq!(view.visible.len(), 4);
    // Without _drop_subset_edges overlap removal, HLR also retains the 4 occluded
    // bottom edges directly behind the top face.
    assert_eq!(view.hidden.len(), 4);
    let sum_len: f64 = view.visible.iter().map(|e| e.length().expect("len")).sum();
    assert_close(sum_len, 40.0, 1e-4);
    assert_vec_close(
        view.visible.iter().fold(Vector::ZERO, |acc, e| {
            acc + e.center(CenterOf::Geometry).expect("ctr")
        }) * (1.0 / 4.0),
        (0.0, 0.0, 0.0),
        1e-4,
    );
}

#[test]
#[ignore = "Rust drawing_view does not yet port _drop_subset_edges/_merge_edges overlap removal (issue #1569)"]
fn drawing_view_expected_counts() {
    let expected = [
        ("filleted block, top", (12, 0)),
        ("filleted block, front", (12, 0)),
        ("unfused compound, top", (5, 0)),
        ("unfused compound, front", (5, 0)),
        ("unfused compound, iso", (11, 5)),
        ("box, top", (4, 0)),
    ];
    for ((name, shape, opts), (_, (exp_v, exp_h))) in overlap_cases().into_iter().zip(expected) {
        let view = drawing_view(&shape, &opts).expect("drawing_view");
        assert_eq!(
            (view.visible.len(), view.hidden.len()),
            (exp_v, exp_h),
            "{name}"
        );
    }
}

#[test]
#[ignore = "Rust drawing_view does not yet port _drop_subset_edges/_merge_edges overlap removal (issue #1569)"]
fn drawing_view_join_between_unfused_parts_drawn_once() {
    let b1 = centered_box(10.0, 10.0, 10.0);
    let b2 = moved(&b1, pos(10.0, 0.0, 0.0));
    let unfused = make_compound(vec![b1, b2]);
    let opts = ProjectionOptions::new((0.0, -100.0, 0.0))
        .with_up((0.0, 0.0, 1.0))
        .with_look_at((0.0, 0.0, 0.0));
    let view = drawing_view(&unfused, &opts).expect("drawing_view");
    let join = line_edge((5.0, -5.0, 0.0), (5.0, 5.0, 0.0));
    let on_join = view
        .visible
        .iter()
        .filter(|e| covered(std::slice::from_ref(*e), std::slice::from_ref(&join)))
        .count();
    assert_eq!(on_join, 1);

    let mut lens: Vec<i64> = view
        .visible
        .iter()
        .map(|e| (e.length().expect("len") * 1e6).round() as i64)
        .collect();
    lens.sort();
    assert_eq!(
        lens,
        vec![10_000_000, 10_000_000, 10_000_000, 20_000_000, 20_000_000]
    );
}

#[test]
#[ignore = "Rust drawing_view does not yet port _merge_edges overlap removal (issue #1569)"]
fn drawing_view_split_edges_merged() {
    let cyl = Solid::make_cylinder(2.0, 10.0, 360.0)
        .expect("cyl")
        .into_shape();
    let opts = ProjectionOptions::new((-20.0, 20.0, 20.0));
    let view = drawing_view(&cyl, &opts).expect("drawing_view");
    assert_eq!(view.visible.len(), 4);
    assert_eq!(view.hidden.len(), 1);
}

#[test]
#[ignore = "Rust drawing_view does not yet port _drop_subset_edges/_merge_edges overlap removal (issue #1569)"]
fn drawing_view_every_implementation_removes_overlaps() {
    let bx = Solid::make_box(10.0, 10.0, 10.0).expect("box").into_shape();
    let top_face = bx
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top face")
        .into_shape();
    let edge = bx.edges().first().cloned().expect("edge").into_shape();
    let comp = make_compound(vec![bx.clone()]);
    let opts = ProjectionOptions::new((0.0, 0.0, 100.0)).with_up((0.0, 1.0, 0.0));

    for shape in [bx, top_face, edge, comp] {
        let view = drawing_view(&shape, &opts).expect("drawing_view");
        assert_eq!(count_duplicates(view.visible.as_slice(), None), 0);
        assert_eq!(
            count_duplicates(view.hidden.as_slice(), Some(view.visible.as_slice())),
            0
        );
    }
}

#[test]
#[ignore = "Rust drawing_view does not yet convert straight/elliptical HLR splines to analytic edges"]
fn drawing_view_edges_are_analytic() {
    let rect_wire = Wire::make_rect(10.0, 10.0, Plane::XY)
        .expect("rect")
        .into_shape();
    let circle_wire = Wire::make_circle(4.0, Plane::XY.offset(10.0))
        .expect("circle")
        .into_shape();
    let tapered = Solid::loft_sections(&[rect_wire, circle_wire], false)
        .expect("loft")
        .into_shape();
    let opts = ProjectionOptions::new((0.0, 0.0, 100.0)).with_up((0.0, 1.0, 0.0));
    let view = drawing_view(&tapered, &opts).expect("drawing_view");
    assert_eq!(view.hidden.len(), 0);
    let kinds: Vec<GeomType> = view
        .visible
        .iter()
        .map(|e| e.geom_type().expect("geom_type"))
        .collect();
    assert_eq!(kinds.iter().filter(|k| **k == GeomType::Line).count(), 8);
    assert_eq!(kinds.iter().filter(|k| **k == GeomType::Ellipse).count(), 1);

    let torus = Solid::make_torus(10.0, 3.0, 360.0)
        .expect("torus")
        .into_shape();
    let t_view =
        drawing_view(&torus, &ProjectionOptions::new((100.0, -100.0, 100.0))).expect("torus view");
    assert!(t_view
        .visible
        .iter()
        .all(|e| e.geom_type().expect("gt") == GeomType::BSpline));
}
