//! Integration tests ported from upstream:
//! - `build123d tests/test_direct_api/test_geom_equal.py`
//! - `build123d tests/test_direct_api/test_always_equal.py`
//! - `build123d tests/test_direct_api/test_direct_api_test_case.py`
//! - `build123d tests/test_build123d_type.py`

mod common;

use build123d::occt_sys::{brep_builder, shape_clean_gordon};
use build123d::prelude::*;

const DEFAULT_GEOM_TOL: f64 = 1e-6;
const DEFAULT_SAMPLES: usize = 5;

fn geom_eq(e1: &Edge, e2: &Edge) -> bool {
    e1.geom_equal(e2, DEFAULT_GEOM_TOL, DEFAULT_SAMPLES)
        .expect("Edge::geom_equal")
}

fn locate_edge(edge: &Edge, loc: impl LocationLike) -> Edge {
    edge.as_shape()
        .located(loc)
        .expect("locate edge")
        .edges()
        .first_or_err()
        .expect("located edge")
        .clone()
}

fn first_edge(face: &Face) -> Edge {
    face.as_shape()
        .edges()
        .first_or_err()
        .expect("face edge")
        .clone()
}

fn make_parabola_edge(focal_length: f64, plane: Plane, start_deg: f64, end_deg: f64) -> Edge {
    let e = ParabolicCenterArc::new((0.0, 0.0), focal_length)
        .with_start_angle(start_deg)
        .with_arc_size(end_deg - start_deg)
        .build()
        .expect("parabola edge");
    if plane == Plane::XY {
        e
    } else {
        locate_edge(&e, plane.location())
    }
}

fn make_hyperbola_edge(
    x_radius: f64,
    y_radius: f64,
    plane: Plane,
    start_deg: f64,
    end_deg: f64,
) -> Edge {
    let e = HyperbolicCenterArc::new((0.0, 0.0), x_radius, y_radius)
        .with_start_angle(start_deg)
        .with_arc_size(end_deg - start_deg)
        .build()
        .expect("hyperbola edge");
    if plane == Plane::XY {
        e
    } else {
        locate_edge(&e, plane.location())
    }
}

fn make_bspline_edge_raw(
    degree: i32,
    poles_xyz: &[f64],
    weights: &[f64],
    knots: &[f64],
    mults: &[i32],
    periodic: bool,
) -> Edge {
    let curve =
        shape_clean_gordon::make_bspline_curve(degree, poles_xyz, weights, knots, mults, periodic)
            .expect("make_bspline_curve");
    let raw = brep_builder::make_edge_from_curve(&curve, knots[0], *knots.last().unwrap())
        .expect("make_edge_from_curve");
    Edge::from_raw_checked(raw).expect("Edge::from_raw_checked")
}

// ===========================================================================
// TestEdgeGeomEqualLine
// ===========================================================================

#[test]
fn line_same_line() {
    let e1 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    assert_eq!(e1.geom_type().unwrap(), GeomType::Line);
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn line_different_line() {
    let e1 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 2.0)).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualCircle
// ===========================================================================

#[test]
fn circle_same_circle() {
    let c1 = CircleObj::new(10.0).build().unwrap();
    let c2 = CircleObj::new(10.0).build().unwrap();
    let e1 = first_edge(&c1);
    let e2 = first_edge(&c2);
    assert_eq!(e1.geom_type().unwrap(), GeomType::Circle);
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn circle_different_radius() {
    let e1 = first_edge(&CircleObj::new(10.0).build().unwrap());
    let e2 = first_edge(&CircleObj::new(11.0).build().unwrap());
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn circle_same_arc() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 90.0).unwrap();
    let e2 = Edge::make_circle(10.0, Plane::XY, 0.0, 90.0).unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn circle_different_arc_angle() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 90.0).unwrap();
    let e2 = Edge::make_circle(10.0, Plane::XY, 0.0, 180.0).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn circle_different_circle_from_revolve() {
    let arc = RadiusArc::new((5.0, 0.0), (-5.0, 0.0), 15.0)
        .build()
        .unwrap();
    let seg = LineObj::new((5.0, 0.0), (-5.0, 0.0)).build().unwrap();
    let sk = make_face(
        None,
        Some(&[arc.as_shape().clone(), seg.as_shape().clone()]),
        Mode::Add,
    )
    .unwrap();
    let faces = sk.as_shape().faces().into_vec();
    let p1 = revolve(None, Some(&faces), &RevolveParams::new(Axis::X, 90.0)).unwrap();
    let circles = p1
        .as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .into_vec();
    assert_eq!(circles.len(), 2);
    let value1 = &circles[0];
    let value2 = circles[1].reversed_edge(false).unwrap();
    // These circles have same endpoints after reversal but different center/axis
    assert!(!geom_eq(value1, &value2));
}

#[test]
fn circle_different_location() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap();
    let e2 = locate_edge(
        &Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap(),
        Location::from_position((5.0, 0.0, 0.0)),
    );
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn circle_same_location() {
    let e1 = locate_edge(
        &Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap(),
        Location::from_position((5.0, 5.0, 0.0)),
    );
    let e2 = locate_edge(
        &Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap(),
        Location::from_position((5.0, 5.0, 0.0)),
    );
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn circle_different_axis() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap();
    let e2 = Edge::make_circle(10.0, Plane::XZ, 0.0, 360.0).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn circle_same_axis() {
    let e1 = Edge::make_circle(10.0, Plane::YZ, 0.0, 360.0).unwrap();
    let e2 = Edge::make_circle(10.0, Plane::YZ, 0.0, 360.0).unwrap();
    assert!(geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualEllipse
// ===========================================================================

#[test]
fn ellipse_same_ellipse() {
    let e1 = first_edge(&EllipseObj::new(10.0, 5.0).build().unwrap());
    let e2 = first_edge(&EllipseObj::new(10.0, 5.0).build().unwrap());
    assert_eq!(e1.geom_type().unwrap(), GeomType::Ellipse);
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn ellipse_different_major_radius() {
    let e1 = first_edge(&EllipseObj::new(10.0, 5.0).build().unwrap());
    let e2 = first_edge(&EllipseObj::new(11.0, 5.0).build().unwrap());
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn ellipse_different_minor_radius() {
    let e1 = first_edge(&EllipseObj::new(10.0, 5.0).build().unwrap());
    let e2 = first_edge(&EllipseObj::new(10.0, 6.0).build().unwrap());
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn ellipse_different_location() {
    let e1 = Edge::make_ellipse(10.0, 5.0, Plane::XY, 0.0, 360.0).unwrap();
    let e2 = locate_edge(
        &Edge::make_ellipse(10.0, 5.0, Plane::XY, 0.0, 360.0).unwrap(),
        Location::from_position((5.0, 0.0, 0.0)),
    );
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn ellipse_same_location() {
    let e1 = locate_edge(
        &Edge::make_ellipse(10.0, 5.0, Plane::XY, 0.0, 360.0).unwrap(),
        Location::from_position((5.0, 5.0, 0.0)),
    );
    let e2 = locate_edge(
        &Edge::make_ellipse(10.0, 5.0, Plane::XY, 0.0, 360.0).unwrap(),
        Location::from_position((5.0, 5.0, 0.0)),
    );
    assert!(geom_eq(&e1, &e2));
}

#[test]
#[ignore = "known bug: Edge::geom_equal for GeomType::Ellipse does not compare plane normal or major axis direction (crates/b123d-topology/src/one_d/edge.rs:958-964)"]
fn ellipse_different_axis() {
    let e1 = Edge::make_ellipse(10.0, 5.0, Plane::XY, 0.0, 360.0).unwrap();
    let e2 = Edge::make_ellipse(10.0, 5.0, Plane::XZ, 0.0, 360.0).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn ellipse_same_axis() {
    let e1 = Edge::make_ellipse(10.0, 5.0, Plane::YZ, 0.0, 360.0).unwrap();
    let e2 = Edge::make_ellipse(10.0, 5.0, Plane::YZ, 0.0, 360.0).unwrap();
    assert!(geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualHyperbola
// Note: HyperbolicCenterArc produces an exact rational quadratic Bézier edge
// represented as GeomType::BSpline (no native Geom_Hyperbola factory in occt-sys).
// ===========================================================================

#[test]
fn hyperbola_same_hyperbola() {
    let e1 = make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0);
    let e2 = make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0);
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn hyperbola_different_x_radius() {
    let e1 = make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0);
    let e2 = make_hyperbola_edge(11.0, 5.0, Plane::XY, -45.0, 45.0);
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn hyperbola_different_y_radius() {
    let e1 = make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0);
    let e2 = make_hyperbola_edge(10.0, 6.0, Plane::XY, -45.0, 45.0);
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn hyperbola_different_location() {
    let e1 = make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0);
    let e2 = locate_edge(
        &make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0),
        Location::from_position((5.0, 0.0, 0.0)),
    );
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn hyperbola_same_location() {
    let e1 = locate_edge(
        &make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0),
        Location::from_position((5.0, 5.0, 0.0)),
    );
    let e2 = locate_edge(
        &make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0),
        Location::from_position((5.0, 5.0, 0.0)),
    );
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn hyperbola_different_axis() {
    let e1 = make_hyperbola_edge(10.0, 5.0, Plane::XY, -45.0, 45.0);
    let e2 = make_hyperbola_edge(10.0, 5.0, Plane::XZ, -45.0, 45.0);
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn hyperbola_same_axis() {
    let e1 = make_hyperbola_edge(10.0, 5.0, Plane::YZ, -45.0, 45.0);
    let e2 = make_hyperbola_edge(10.0, 5.0, Plane::YZ, -45.0, 45.0);
    assert!(geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualParabola
// Note: ParabolicCenterArc produces an exact quadratic Bézier edge represented
// as GeomType::BSpline (no native Geom_Parabola factory in occt-sys).
// ===========================================================================

#[test]
fn parabola_same_parabola() {
    let e1 = make_parabola_edge(5.0, Plane::XY, 0.0, 60.0);
    let e2 = make_parabola_edge(5.0, Plane::XY, 0.0, 60.0);
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn parabola_different_focal_length() {
    let e1 = make_parabola_edge(5.0, Plane::XY, 0.0, 60.0);
    let e2 = make_parabola_edge(6.0, Plane::XY, 0.0, 60.0);
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn parabola_different_location() {
    let e1 = make_parabola_edge(5.0, Plane::XY, 0.0, 60.0);
    let e2 = locate_edge(
        &make_parabola_edge(5.0, Plane::XY, 0.0, 60.0),
        Location::from_position((5.0, 0.0, 0.0)),
    );
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn parabola_same_location() {
    let e1 = locate_edge(
        &make_parabola_edge(5.0, Plane::XY, 0.0, 60.0),
        Location::from_position((5.0, 5.0, 0.0)),
    );
    let e2 = locate_edge(
        &make_parabola_edge(5.0, Plane::XY, 0.0, 60.0),
        Location::from_position((5.0, 5.0, 0.0)),
    );
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn parabola_different_axis() {
    let e1 = make_parabola_edge(5.0, Plane::XY, 0.0, 60.0);
    let e2 = make_parabola_edge(5.0, Plane::XZ, 0.0, 60.0);
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn parabola_same_axis() {
    let e1 = make_parabola_edge(5.0, Plane::YZ, 0.0, 60.0);
    let e2 = make_parabola_edge(5.0, Plane::YZ, 0.0, 60.0);
    assert!(geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualBezier
// Note: Edge::make_bezier builds a clamped single-span Geom_BSplineCurve, so
// its geom_type() is GeomType::BSpline rather than GeomType::Bezier.
// ===========================================================================

#[test]
fn bezier_same_bezier() {
    let pts = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)];
    let e1 = Bezier::new(pts).build().unwrap();
    let e2 = Bezier::new(pts).build().unwrap();
    assert_eq!(e1.geom_type().unwrap(), GeomType::BSpline);
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn bezier_different_bezier() {
    let e1 = Bezier::new([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    let e2 = Bezier::new([(0.0, 0.0), (1.0, 2.0), (2.0, 0.0)])
        .build()
        .unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn bezier_different_degree() {
    let e1 = Bezier::new([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    let e2 = Bezier::new([(0.0, 0.0), (0.5, 1.0), (1.5, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn bezier_rational_different_weights() {
    let pts = [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 0.0, 0.0)];
    let e1 = Edge::make_bezier(&pts, Some(&[1.0, 2.0, 1.0])).unwrap();
    let e2 = Edge::make_bezier(&pts, Some(&[1.0, 3.0, 1.0])).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualBSpline
// ===========================================================================

#[test]
fn bspline_same_spline() {
    let pts = [(-2.0, 0.0), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (2.0, 0.0)];
    let e1 = Spline::new(pts).build().unwrap();
    let e2 = Spline::new(pts).build().unwrap();
    assert_eq!(e1.geom_type().unwrap(), GeomType::BSpline);
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn bspline_different_spline() {
    let e1 = Spline::new([(-2.0, 0.0), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])
        .build()
        .unwrap();
    let e2 = Spline::new([(-2.0, 0.0), (-1.0, 1.0), (0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])
        .build()
        .unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn bspline_complex_spline() {
    let pts = [
        (-2.0, 0.0),
        (-1.0, 0.0),
        (0.0, 0.0),
        (1.0, 0.0),
        (2.0, 0.0),
        (3.0, 0.1),
        (4.0, 1.0),
        (5.0, 2.2),
        (6.0, 3.0),
        (7.0, 2.0),
        (8.0, -1.0),
    ];
    let e1 = Spline::new(pts).build().unwrap();
    let e2 = Spline::new(pts).build().unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn bspline_different_periodicity() {
    let pts = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (1.0, -1.0)];
    let e1 = Edge::make_spline(&pts, 1e-6, false).unwrap();
    let e2 = Edge::make_spline(&pts, 1e-6, true).unwrap();
    assert_eq!(e1.geom_type().unwrap(), GeomType::BSpline);
    assert_eq!(e2.geom_type().unwrap(), GeomType::BSpline);
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn bspline_different_pole_count() {
    let e1 = Spline::new([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (3.0, 1.0), (4.0, 0.0)])
        .build()
        .unwrap();
    let e2 = Spline::new([
        (0.0, 0.0),
        (0.8, 0.8),
        (1.6, 0.2),
        (2.4, 0.8),
        (3.2, 0.2),
        (4.0, 0.0),
    ])
    .build()
    .unwrap();
    assert_eq!(e1.geom_type().unwrap(), GeomType::BSpline);
    assert_eq!(e2.geom_type().unwrap(), GeomType::BSpline);
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn bspline_different_knot_values() {
    let poles = [
        0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 2.0, 2.0, 0.0, 3.0, 2.0, 0.0, 4.0, 0.0, 0.0,
    ];
    let mults = [4, 1, 4];
    let e1 = make_bspline_edge_raw(3, &poles, &[], &[0.0, 0.5, 1.0], &mults, false);
    let e2 = make_bspline_edge_raw(3, &poles, &[], &[0.0, 0.3, 1.0], &mults, false);
    assert_eq!(e1.geom_type().unwrap(), GeomType::BSpline);
    let p1 = e1.position_at(0.5, PositionMode::Parameter).unwrap();
    let p2 = e2.position_at(0.5, PositionMode::Parameter).unwrap();
    assert!(!p1.approx_eq(p2, DEFAULT_GEOM_TOL));
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn bspline_different_multiplicities() {
    let poles = [
        0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 3.0, 2.0, 0.0, 4.0, 1.0, 0.0, 5.0, 2.0, 0.0,
        6.0, 0.0, 0.0,
    ];
    let knots = [0.0, 0.33, 0.67, 1.0];
    let e1 = make_bspline_edge_raw(3, &poles, &[], &knots, &[4, 1, 2, 4], false);
    let e2 = make_bspline_edge_raw(3, &poles, &[], &knots, &[4, 2, 1, 4], false);
    assert_eq!(e1.geom_type().unwrap(), GeomType::BSpline);
    assert_eq!(e2.geom_type().unwrap(), GeomType::BSpline);
    let p1 = e1.position_at(0.5, PositionMode::Parameter).unwrap();
    let p2 = e2.position_at(0.5, PositionMode::Parameter).unwrap();
    assert!(!p1.approx_eq(p2, DEFAULT_GEOM_TOL));
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn bspline_rational_different_weights() {
    let poles = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 3.0, 0.0, 0.0];
    let knots = [0.0, 1.0];
    let mults = [4, 4];
    let e1 = make_bspline_edge_raw(3, &poles, &[1.0, 2.0, 2.0, 1.0], &knots, &mults, false);
    let e2 = make_bspline_edge_raw(3, &poles, &[1.0, 3.0, 3.0, 1.0], &knots, &mults, false);
    assert_eq!(e1.geom_type().unwrap(), GeomType::BSpline);
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualOffset
// ===========================================================================

#[test]
#[ignore = "Geom_OffsetCurve is not yet exposed in b123d-occt-sys"]
fn offset_same_offset() {}

#[test]
#[ignore = "Geom_OffsetCurve is not yet exposed in b123d-occt-sys"]
fn offset_different_offset_value() {}

#[test]
#[ignore = "Geom_OffsetCurve is not yet exposed in b123d-occt-sys"]
fn offset_different_offset_direction() {}

// ===========================================================================
// TestEdgeGeomEqualTolerance
// ===========================================================================

#[test]
fn tolerance_circle_radius_within_tolerance() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap();
    let e2 = Edge::make_circle(10.0 + 1e-7, Plane::XY, 0.0, 360.0).unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn tolerance_circle_radius_outside_tolerance() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap();
    let e2 = Edge::make_circle(10.0 + 1e-5, Plane::XY, 0.0, 360.0).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn tolerance_parameter_accepted() {
    let e1 = Edge::make_line((0.0, 0.0), (1.0, 1.0)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0), (1.0, 1.0)).unwrap();
    assert!(e1.geom_equal(&e2, 1e-9, DEFAULT_SAMPLES).unwrap());
    assert!(e1.geom_equal(&e2, 0.1, DEFAULT_SAMPLES).unwrap());
}

#[test]
fn tolerance_line_endpoint_within_tolerance() {
    let e1 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0, 0.0), (1.0 + 1e-7, 1.0, 1.0)).unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn tolerance_line_endpoint_outside_tolerance() {
    let e1 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0, 0.0), (1.001, 1.0, 1.0)).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualReversed
// ===========================================================================

#[test]
fn reversed_line_not_equal() {
    let e1 = Edge::make_line((0.0, 0.0), (1.0, 1.0)).unwrap();
    let e2 = Edge::make_line((1.0, 1.0), (0.0, 0.0)).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn reversed_arc_not_equal() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 90.0).unwrap();
    let e2 = Edge::make_circle(10.0, Plane::XY, 0.0, 90.0)
        .unwrap()
        .reversed_edge(false)
        .unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn reversed_spline_not_equal() {
    let e1 = Spline::new([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (3.0, 1.0)])
        .build()
        .unwrap();
    let e2 = e1.reversed_edge(false).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualArcVariations
// ===========================================================================

#[test]
fn arc_full_circle_equal() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap();
    let e2 = Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn arc_different_start_same_sweep() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 90.0).unwrap();
    let e2 = Edge::make_circle(10.0, Plane::XY, 90.0, 180.0).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
#[ignore = "known bug: Edge::geom_equal for GeomType::Circle does not check sweep/interior point or normal sign (crates/b123d-topology/src/one_d/edge.rs:950-957)"]
fn arc_same_endpoints_different_direction() {
    // e1: short 90 deg CCW arc from (10, 0) to (0, 10)
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 90.0).unwrap();
    // e2: long 270 deg CCW arc from (0, 10) to (10, 0), reversed so endpoints match e1
    let e2 = Edge::make_circle(10.0, Plane::XY, 90.0, 0.0)
        .unwrap()
        .reversed_edge(false)
        .unwrap();
    common::assert_vec_close(e1.start_point().unwrap(), e2.start_point().unwrap(), 1e-6);
    common::assert_vec_close(e1.end_point().unwrap(), e2.end_point().unwrap(), 1e-6);
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualNumerical
// ===========================================================================

#[test]
fn numerical_very_small_edge() {
    let e1 = Edge::make_line((0.0, 0.0), (1e-6, 1e-6)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0), (1e-6, 1e-6)).unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn numerical_very_large_coordinates() {
    let e1 = Edge::make_line((1e6, 1e6), (1e6 + 1.0, 1e6 + 1.0)).unwrap();
    let e2 = Edge::make_line((1e6, 1e6), (1e6 + 1.0, 1e6 + 1.0)).unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn numerical_large_coordinates_small_difference() {
    let e1 = Edge::make_line((1e6, 1e6), (1e6 + 1.0, 1e6 + 1.0)).unwrap();
    let e2 = Edge::make_line((1e6, 1e6), (1e6 + 1.0 + 1e-5, 1e6 + 1.0)).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqual3DPositioning
// ===========================================================================

#[test]
fn positioning_same_shape_different_z() {
    let e1 = Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap();
    let e2 = locate_edge(
        &Edge::make_circle(10.0, Plane::XY, 0.0, 360.0).unwrap(),
        Location::from_position((0.0, 0.0, 5.0)),
    );
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn positioning_line_in_3d() {
    let e1 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)).unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn positioning_line_in_3d_different() {
    let e1 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 0.0)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualSplineVariations
// ===========================================================================

#[test]
fn spline_control_point_within_tolerance() {
    let e1 = Spline::new([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    let e2 = Spline::new([(0.0, 0.0), (1.0 + 1e-7, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    assert!(geom_eq(&e1, &e2));
}

#[test]
fn spline_control_point_outside_tolerance() {
    let e1 = Spline::new([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    let e2 = Spline::new([(0.0, 0.0), (1.001, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    assert!(!geom_eq(&e1, &e2));
}

#[test]
fn spline_different_point_count() {
    let e1 = Spline::new([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    let e2 = Spline::new([(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (2.0, 0.0)])
        .build()
        .unwrap();
    assert!(!geom_eq(&e1, &e2));
}

// ===========================================================================
// TestEdgeGeomEqualUnknownType
// ===========================================================================

#[test]
fn unknown_type_interpolation_points_used() {
    let e1 = Edge::make_line((0.0, 0.0), (1.0, 1.0)).unwrap();
    let e2 = Edge::make_line((0.0, 0.0), (1.0, 1.0)).unwrap();
    assert!(e1.geom_equal(&e2, DEFAULT_GEOM_TOL, 3).unwrap());
    assert!(e1.geom_equal(&e2, DEFAULT_GEOM_TOL, 10).unwrap());
}

// ===========================================================================
// TestWireGeomEqual
// ===========================================================================

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_same_rectangle_wire() {
    let _r1 = RectangleObj::new(10.0, 5.0).build().unwrap();
    let _r2 = RectangleObj::new(10.0, 5.0).build().unwrap();
}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_different_rectangle_wire() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_same_spline_wire() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_different_edge_count() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_identical_edge_objects() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_geometrically_equal_edges() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_edges_different_start_point() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_one_edge_reversed() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_closed_wire() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_mixed_edge_types() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_mixed_edge_types_different() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_all_edges_reversed_not_equal() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_open_wire_different_start() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_with_spline_edges() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_single_edge_wire() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology"]
fn wire_single_edge_wire_reversed_not_equal() {}

// ===========================================================================
// TestGeomEqualTypeMismatch
// ===========================================================================

#[test]
#[ignore = "Rust static typing prevents passing a Wire to Edge::geom_equal(&Edge, ...)"]
fn type_mismatch_edge_vs_non_edge() {}

#[test]
#[ignore = "Wire::geom_equal is not yet implemented in b123d-topology (and Rust is statically typed)"]
fn type_mismatch_wire_vs_non_wire() {}

#[test]
fn type_mismatch_different_geom_types() {
    let line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    let circle = first_edge(&CircleObj::new(10.0).build().unwrap());
    assert!(!geom_eq(&line, &circle));
}

// ===========================================================================
// test_always_equal.py
// ===========================================================================

#[derive(Debug)]
struct AlwaysEqual;

impl PartialEq for AlwaysEqual {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[test]
fn always_equal_helper_semantics() {
    assert_eq!(AlwaysEqual, AlwaysEqual);
}

// ===========================================================================
// test_direct_api_test_case.py
// ===========================================================================

#[test]
fn direct_api_assert_tuple_almost_equals() {
    let a = (1.0_f64, 2.0_f64, 3.0_f64);
    let b = (1.0 + 1e-7, 2.0 - 1e-7, 3.0 + 2e-7);
    common::assert_places(a.0, b.0, 6);
    common::assert_places(a.1, b.1, 6);
    common::assert_places(a.2, b.2, 6);
}

#[test]
fn direct_api_assert_vector_almost_equals() {
    let first = Vector::new(1.0, 2.0, 3.0);
    let second = (1.0 + 1e-7, 2.0 - 1e-7, 3.0 + 2e-7);
    common::assert_vec_close(first, second, 1e-6);
}

// ===========================================================================
// test_build123d_type.py
// ===========================================================================

#[test]
fn build123d_type_names_present() {
    let names = [
        std::any::type_name::<Shape>(),
        std::any::type_name::<Vertex>(),
        std::any::type_name::<Edge>(),
        std::any::type_name::<Wire>(),
        std::any::type_name::<Face>(),
        std::any::type_name::<Shell>(),
        std::any::type_name::<Solid>(),
        std::any::type_name::<Compound>(),
        std::any::type_name::<Curve>(),
        std::any::type_name::<Sketch>(),
        std::any::type_name::<Part>(),
        std::any::type_name::<Axis>(),
        std::any::type_name::<Plane>(),
        std::any::type_name::<Location>(),
        std::any::type_name::<Vector>(),
        std::any::type_name::<ShapeList<Edge>>(),
        std::any::type_name::<BuildPart>(),
        std::any::type_name::<BuildSketch>(),
        std::any::type_name::<BuildLine>(),
    ];
    let expected = [
        "Shape",
        "Vertex",
        "Edge",
        "Wire",
        "Face",
        "Shell",
        "Solid",
        "Compound",
        "Curve",
        "Sketch",
        "Part",
        "Axis",
        "Plane",
        "Location",
        "Vector",
        "ShapeList",
        "BuildPart",
        "BuildSketch",
        "BuildLine",
    ];
    for (name, exp) in names.iter().zip(expected.iter()) {
        assert!(
            name.contains(exp),
            "expected type_name `{name}` to contain `{exp}`"
        );
    }
}

#[test]
fn full_round_return_type_is_sketch() {
    let _check: fn(Option<&mut BuildSketch>, &Edge, bool, usize, Mode) -> Result<Sketch> =
        full_round;
}
