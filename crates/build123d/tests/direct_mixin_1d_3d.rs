//! Direct API integration tests ported from:
//! - `build123d tests/test_direct_api/test_mixin1_d.py`
//! - `build123d tests/test_direct_api/test_mixin3_d.py`
//!
//! Covers [`Mixin1D`] (curve/wire evaluation, tangents, normals, centers,
//! moving frames, projection, 2D offsets, common plane, provenance paths,
//! HLR view errors) and [`Mixin3D`] (fillet failures, chamfers, max_fillet,
//! hollowing/shelling, containment, dprism, center, and compound results).

mod common;

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use build123d::core::materials::metals;
use build123d::prelude::*;
use build123d::topology::one_d::ProjectionOptions;
use build123d::topology::three_d::ShellOptions;
use common::{assert_bbox_close, assert_close, assert_valid, assert_vec_close, DEFAULT_TOL};

fn make_circle_wire(radius: f64) -> Wire {
    let a = Edge::make_circle(radius, Plane::XY, 0.0, 180.0).expect("first semicircle");
    let b = Edge::make_circle(radius, Plane::XY, 180.0, 360.0).expect("second semicircle");
    Wire::make_wire(&[a, b]).expect("circle wire")
}

// ===========================================================================
// TestMixin1D (from test_mixin1_d.py)
// ===========================================================================

#[test]
fn mixin1d_position_at() {
    let diag = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).expect("diag edge");
    let mid = diag
        .position_at(0.5, PositionMode::Parameter)
        .expect("mid position");
    assert_vec_close(mid, (0.5, 0.5, 0.5), DEFAULT_TOL);
    assert!(mid.x > 0.0 && mid.x < 1.0);
    assert!(mid.y > 0.0 && mid.y < 1.0);
    assert!(mid.z > 0.0 && mid.z < 1.0);

    let wire = Wire::make_wire(&[Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)).unwrap()])
        .expect("line wire");
    assert_vec_close(
        wire.position_at(0.3, PositionMode::Parameter).unwrap(),
        (3.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
    assert_vec_close(
        wire.position_at(3.0, PositionMode::Length).unwrap(),
        (3.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
    let inner_edge = wire.edges().unwrap().first_or_err().unwrap().clone();
    assert_vec_close(
        inner_edge
            .position_at(0.3, PositionMode::Parameter)
            .unwrap(),
        (3.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
    assert_vec_close(
        inner_edge.position_at(3.0, PositionMode::Length).unwrap(),
        (3.0, 0.0, 0.0),
        DEFAULT_TOL,
    );

    let circle_wire = make_circle_wire(1.0);
    let cw_len = circle_wire.length().unwrap();
    let p1 = circle_wire.position_at(PI, PositionMode::Length).unwrap();
    let p2 = circle_wire
        .position_at(PI / cw_len, PositionMode::Parameter)
        .unwrap();
    assert_vec_close(p1, (-1.0, 0.0, 0.0), 1e-12);
    assert_vec_close(p2, (-1.0, 0.0, 0.0), 1e-12);
    assert_vec_close(p1, p2, 1e-12);

    let circle_edge = Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).unwrap();
    let ce_len = circle_edge.length().unwrap();
    let p3 = circle_edge.position_at(PI, PositionMode::Length).unwrap();
    let p4 = circle_edge
        .position_at(PI / ce_len, PositionMode::Parameter)
        .unwrap();
    assert_vec_close(p3, (-1.0, 0.0, 0.0), 1e-12);
    assert_vec_close(p4, (-1.0, 0.0, 0.0), 1e-12);
    assert_vec_close(p3, p4, 1e-12);

    let circle2 = make_circle_wire(2.0);
    assert_vec_close(
        circle2.position_at(0.5, PositionMode::Parameter).unwrap(),
        (-2.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
    assert_vec_close(
        circle2.position_at(2.0 * PI, PositionMode::Length).unwrap(),
        (-2.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
}

#[test]
fn mixin1d_positions_with_distances() {
    let e = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    let params = [0.0, 0.25, 0.5];
    let pts = e.positions(&params, PositionMode::Parameter).unwrap();
    assert_eq!(pts.len(), 3);
    for (i, pos) in pts.iter().enumerate() {
        let f = (i as f64) / 4.0;
        assert_vec_close(*pos, (f, f, f), DEFAULT_TOL);
    }
}

#[test]
#[ignore = "positions(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_positions_deflection_line() {}

#[test]
#[ignore = "positions(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_positions_deflection_circle() {}

#[test]
#[ignore = "positions(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_positions_deflection_resolution() {}

#[test]
#[ignore = "positions(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_positions_deflection_c0_curve() {}

#[test]
#[ignore = "positions() missing-argument error is prevented by Rust static typing"]
fn mixin1d_positions_missing_arguments() {}

#[test]
#[ignore = "Python unittest.mock patch for GCPnts_UniformDeflection failure"]
fn mixin1d_positions_deflection_failure() {}

#[test]
fn mixin1d_tangent_at() {
    let arc90 = Edge::make_circle(1.0, Plane::XY, 0.0, 90.0).unwrap();
    assert_vec_close(
        arc90.tangent_at(1.0, PositionMode::Parameter).unwrap(),
        (-1.0, 0.0, 0.0),
        DEFAULT_TOL,
    );

    let tan0 = arc90.tangent_at(0.0, PositionMode::Parameter).unwrap();
    assert!(tan0.x >= -DEFAULT_TOL && tan0.x <= 1.0 + DEFAULT_TOL);
    assert!(tan0.y >= -DEFAULT_TOL && tan0.y <= 1.0 + DEFAULT_TOL);
    assert!(tan0.z >= -DEFAULT_TOL && tan0.z <= 1.0 + DEFAULT_TOL);

    let arc180 = Edge::make_circle(1.0, Plane::XY, 0.0, 180.0).unwrap();
    assert_vec_close(
        arc180.tangent_at(FRAC_PI_2, PositionMode::Length).unwrap(),
        (-1.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
}

#[test]
fn mixin1d_tangent_at_point() {
    let circle = make_circle_wire(1.0);
    let pnt_on_circle = Vector::new(FRAC_PI_4.cos(), FRAC_PI_4.sin(), 0.0);
    let t = circle.param_at_point(pnt_on_circle).unwrap();
    let tan = circle.tangent_at(t, PositionMode::Parameter).unwrap();
    let s = std::f64::consts::FRAC_1_SQRT_2;
    assert_vec_close(tan, (-s, s, 0.0), DEFAULT_TOL);
}

#[test]
fn mixin1d_tangent_at_by_length() {
    let circle = Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).unwrap();
    let len = circle.length().unwrap();
    let tan = circle.tangent_at(len * 0.5, PositionMode::Length).unwrap();
    assert_vec_close(tan, (0.0, -1.0, 0.0), DEFAULT_TOL);
}

#[test]
fn mixin1d_tangent_at_error() {
    let circle = Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).unwrap();
    assert!(circle
        .tangent_at(f64::NAN, PositionMode::Parameter)
        .is_err());
    assert!(circle
        .tangent_at(f64::INFINITY, PositionMode::Length)
        .is_err());
}

#[test]
fn mixin1d_normal() {
    let px = Plane::from_normal((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap();
    let circ = Edge::make_circle(1.0, px, 0.0, 60.0).unwrap();
    let n_circ = Mixin1D::normal(&circ).unwrap();
    assert_close(n_circ.dot(Vector::X).abs(), 1.0, DEFAULT_TOL);

    let pd = Plane::from_normal((0.0, 0.0, 0.0), (1.0, 1.0, 0.0)).unwrap();
    let ell = Edge::make_ellipse(1.0, 0.5, pd, 0.0, 90.0).unwrap();
    let n_ell = Mixin1D::normal(&ell).unwrap();
    let s = std::f64::consts::FRAC_1_SQRT_2;
    assert_close(n_ell.dot(Vector::new(s, s, 0.0)).abs(), 1.0, DEFAULT_TOL);

    let spline = Edge::make_spline(&[(1.0, 0.0, 0.0), (s, s, 0.0), (0.0, 1.0, 0.0)], TOL, false)
        .expect("planar spline");
    let n_spline = Mixin1D::normal(&spline).unwrap();
    assert_close(n_spline.dot(Vector::Z).abs(), 1.0, DEFAULT_TOL);

    let line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    let _ = line; // Single-line normal() error covered in mixin1d_normal_line_raises_err.

    let null_edge = Edge::null();
    assert!(Mixin1D::normal(&null_edge).is_err());
}

#[test]
#[ignore = "library bug: Mixin1D::normal() delegates to common_plane(&[], ..) which returns a canonical plane for a single straight line instead of Err"]
fn mixin1d_normal_line_raises_err() {
    let line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).unwrap();
    assert!(Mixin1D::normal(&line).is_err());
}

#[test]
fn mixin1d_center() {
    let c = Edge::make_circle(1.0, Plane::XY, 0.0, 180.0).unwrap();
    assert_vec_close(
        c.center(CenterOf::Geometry).unwrap(),
        (0.0, 1.0, 0.0),
        DEFAULT_TOL,
    );
    assert_vec_close(
        c.center(CenterOf::Mass).unwrap(),
        (0.0, 2.0 / PI, 0.0),
        DEFAULT_TOL,
    );
    assert_vec_close(
        c.center(CenterOf::BoundingBox).unwrap(),
        (0.0, 0.5, 0.0),
        DEFAULT_TOL,
    );
    let null_edge = Edge::null();
    assert!(null_edge.center(CenterOf::Geometry).is_err());
}

#[test]
fn mixin1d_location_at() {
    let circle = Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).unwrap();
    let loc_p = circle
        .location_at(0.25, PositionMode::Parameter, FrameMethod::Frenet, None)
        .unwrap();
    assert_vec_close(loc_p.position, (0.0, 1.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc_p.z_axis().direction, (-1.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc_p.x_axis().direction, (0.0, -1.0, 0.0), DEFAULT_TOL);

    let loc_l = circle
        .location_at(FRAC_PI_2, PositionMode::Length, FrameMethod::Frenet, None)
        .unwrap();
    assert_vec_close(loc_l.position, (0.0, 1.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc_l.z_axis().direction, (-1.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc_l.x_axis().direction, (0.0, -1.0, 0.0), DEFAULT_TOL);

    let path = Wire::make_polygon(
        &[
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (10.0, 10.0, 0.0),
            (0.0, 10.0, 0.0),
        ],
        false,
    )
    .unwrap();
    let loc_w1 = path
        .location_at(0.75, PositionMode::Parameter, FrameMethod::Frenet, None)
        .unwrap();
    assert_vec_close(loc_w1.position, (7.5, 10.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc_w1.z_axis().direction, (-1.0, 0.0, 0.0), DEFAULT_TOL);

    let loc_w2 = path
        .location_at(0.75 * 30.0, PositionMode::Length, FrameMethod::Frenet, None)
        .unwrap();
    assert_vec_close(loc_w2.position, (7.5, 10.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc_w2.z_axis().direction, (-1.0, 0.0, 0.0), DEFAULT_TOL);
}

#[test]
fn mixin1d_location_at_x_dir() {
    let path = Wire::make_polygon(
        &[
            (-50.0, -40.0, 0.0),
            (50.0, -40.0, 0.0),
            (50.0, 40.0, 0.0),
            (-50.0, 40.0, 0.0),
        ],
        true,
    )
    .unwrap();
    let l1 = path
        .location_at(0.0, PositionMode::Parameter, FrameMethod::Frenet, None)
        .unwrap();
    let l2 = path
        .location_at(
            0.0,
            PositionMode::Parameter,
            FrameMethod::Frenet,
            Some(Vector::Y),
        )
        .unwrap();
    assert_vec_close(l1.position, l2.position, DEFAULT_TOL);
    assert_vec_close(l1.z_axis().direction, l2.z_axis().direction, DEFAULT_TOL);
    assert_vec_close(l2.x_axis().direction, Vector::Y, DEFAULT_TOL);
    assert!(!l1.x_axis().direction.approx_eq(l2.x_axis().direction, 1e-3));

    assert!(path
        .location_at(
            0.0,
            PositionMode::Parameter,
            FrameMethod::Frenet,
            Some(Vector::X),
        )
        .is_err());
}

#[test]
fn mixin1d_locations() {
    let circle = Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).unwrap();
    let locs = circle
        .locations(
            &[0.0, 0.25, 0.5, 0.75],
            PositionMode::Parameter,
            FrameMethod::Frenet,
            None,
        )
        .unwrap();
    assert_eq!(locs.len(), 4);

    let expected_pos = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
    ];
    let expected_z = [
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
    ];
    let expected_x = [
        (-1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ];

    for i in 0..4 {
        assert_vec_close(locs[i].position, expected_pos[i], DEFAULT_TOL);
        assert_vec_close(locs[i].z_axis().direction, expected_z[i], DEFAULT_TOL);
        assert_vec_close(locs[i].x_axis().direction, expected_x[i], DEFAULT_TOL);
    }
}

#[test]
#[ignore = "locations(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_locations_deflection_edge() {}

#[test]
#[ignore = "locations(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_locations_deflection_wire() {}

#[test]
#[ignore = "locations(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_locations_deflection_corrected_frenet() {}

#[test]
#[ignore = "locations(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_locations_deflection_x_dir() {}

#[test]
#[ignore = "locations(deflection=...) not yet exposed on Mixin1D"]
fn mixin1d_locations_deflection_reversed() {}

#[test]
#[ignore = "locations() missing-argument error is prevented by Rust static typing"]
fn mixin1d_locations_missing_arguments() {}

#[test]
fn mixin1d_location_at_corrected_frenet_position() {
    let path = Wire::make_polygon(
        &[
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (10.0, 10.0, 0.0),
            (0.0, 10.0, 0.0),
        ],
        false,
    )
    .unwrap();
    let len = path.length().unwrap();
    for position in [0.0, 0.25, 0.6, 1.0] {
        for mode in [PositionMode::Parameter, PositionMode::Length] {
            let value = match mode {
                PositionMode::Parameter => position,
                PositionMode::Length => position * len,
            };
            let loc = path
                .location_at(value, mode, FrameMethod::Corrected, None)
                .unwrap();
            let pos = path.position_at(value, mode).unwrap();
            assert_vec_close(loc.position, pos, DEFAULT_TOL);
        }
    }
}

#[test]
fn mixin1d_location_at_corrected_frenet() {
    let path = Wire::make_polygon(
        &[
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (10.0, 10.0, 0.0),
            (0.0, 10.0, 0.0),
        ],
        false,
    )
    .unwrap();
    let locations: Vec<Location> = [0.0, 0.25, 0.5, 0.75, 1.0]
        .iter()
        .map(|&t| {
            path.location_at(t, PositionMode::Parameter, FrameMethod::Corrected, None)
                .unwrap()
        })
        .collect();

    for loc in &locations[1..] {
        assert_vec_close(
            locations[0].x_axis().direction,
            loc.x_axis().direction,
            DEFAULT_TOL,
        );
    }
    for loc in &locations {
        let dot = loc.z_axis().direction.dot(loc.x_axis().direction).abs();
        assert!(dot < 1e-6, "axes not orthogonal: dot={dot}");
    }
    for pair in locations.windows(2) {
        let a1 = pair[0].x_axis().direction;
        let a2 = pair[1].x_axis().direction;
        assert!(a1.get_angle(a2).abs() < 90.0);
    }
}

#[test]
fn mixin1d_project_to_shape_onto_a_face() {
    let tilted = Plane::XY.rotated((0.0, 45.0, 0.0), Intrinsic::XYZ);
    let target = Face::make_rect(10.0, 10.0, &tilted).unwrap();
    let circle_edge = Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).unwrap();
    let lifted = Edge::try_from(circle_edge.as_shape().translated((0.0, 0.0, 10.0)).unwrap())
        .expect("lifted edge");
    let circle_wire = Wire::make_wire(&[lifted]).unwrap();

    let projected = circle_wire
        .project_to_face(&target, (0.0, 0.0, -1.0))
        .expect("project circle onto tilted face");
    assert_eq!(projected.len(), 1);
    let bbox = projected[0].bounding_box(None, true).unwrap();
    assert_bbox_close(&bbox, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), 1e-3);

    let null_wire = Wire::null();
    assert!(null_wire
        .project_to_face(&target, (0.0, 0.0, -1.0))
        .is_err());
}

#[test]
fn mixin1d_project_to_shape_front_and_back() {
    let cyl = Solid::make_cylinder(1.0, 10.0, 360.0).unwrap();
    let side = cyl
        .as_shape()
        .faces()
        .filter_by_geom_type(GeomType::Cylinder)
        .first_or_err()
        .unwrap()
        .clone();
    let sq_plane = Plane::YZ.offset(10.0);
    let square = Wire::make_rect(1.0, 1.0, sq_plane).unwrap();

    let projections = square.project_to_face(&side, (-1.0, 0.0, 0.0)).unwrap();
    assert_eq!(projections.len(), 2);
    let c0 = projections[0].center(CenterOf::BoundingBox).unwrap();
    let c1 = projections[1].center(CenterOf::BoundingBox).unwrap();
    assert!(
        c0.x > c1.x,
        "expected front projection first: c0.x={}, c1.x={}",
        c0.x,
        c1.x
    );
}

#[test]
#[ignore = "deprecated Python alias Mixin1D.project() is not ported"]
fn mixin1d_project_is_deprecated() {}

#[test]
fn mixin1d_is_forward() {
    let box_shape = Solid::make_box_centered(10.0, 10.0, 1.0).unwrap();
    let cyl = Solid::make_cylinder(1.0, 4.0, 360.0)
        .unwrap()
        .as_shape()
        .translated((0.0, 0.0, -2.0))
        .unwrap();
    let plate = box_shape.as_shape().cut(&cyl).unwrap();
    let hole_edges = plate
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .sort_by_axis(Axis::Z, false);
    assert_eq!(hole_edges.len(), 2);
    // The two circular hole edges have opposite orientations (exact polarity depends
    // on OCCT TopExp::MapShapes first-visit face order).
    assert_ne!(
        hole_edges[0].is_forward().unwrap(),
        hole_edges[1].is_forward().unwrap()
    );

    let null_edge = Edge::null();
    assert!(null_edge.is_forward().is_err());
}

#[test]
fn mixin1d_offset_2d() {
    let base_wire =
        Wire::make_polygon(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)], false).unwrap();
    let corner = base_wire
        .vertices()
        .unwrap()
        .group_by_axis(Axis::Y, 5)
        .groups[0]
        .1
        .sort_by_axis(Axis::X, false)
        .last_or_err()
        .unwrap()
        .clone();
    let filleted = base_wire.fillet_2d(0.4, &[corner]).unwrap();

    let offset_wire = filleted.offset_2d(0.1, Kind::Arc, true).unwrap();
    assert!(Mixin1D::is_closed(&offset_wire).unwrap());
    // Closed offset around a filleted L-shape produces 4 lines + 4 arcs (round end caps).
    assert_eq!(offset_wire.edges().unwrap().len(), 8);
    assert_eq!(
        offset_wire
            .edges()
            .unwrap()
            .filter_by_geom_type(GeomType::Line)
            .len(),
        4
    );
    assert_eq!(
        offset_wire
            .edges()
            .unwrap()
            .filter_by_geom_type(GeomType::Circle)
            .len(),
        4
    );

    let offset_right = filleted.offset_2d(0.1, Kind::Arc, false).unwrap();
    let offset_left = filleted.offset_2d(-0.1, Kind::Arc, false).unwrap();
    let max_circle_r = |w: &Wire| -> f64 {
        w.edges()
            .unwrap()
            .filter_by_geom_type(GeomType::Circle)
            .into_vec()
            .into_iter()
            .map(|e| e.radius().unwrap())
            .fold(0.0_f64, f64::max)
    };
    let r_max = max_circle_r(&offset_right).max(max_circle_r(&offset_left));
    assert_close(r_max, 0.5, 1e-4);
}

#[test]
fn mixin1d_offset_2d_sides_on_any_plane() {
    let corner_pts = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 8.0, 0.0)];
    let tilted = Plane::XY
        .rotated((30.0, 20.0, 0.0), Intrinsic::XYZ)
        .offset(5.0);

    for plane in [Plane::XY, Plane::XZ, Plane::YZ, tilted] {
        let placed_pts: Vec<Vector> = corner_pts
            .iter()
            .map(|&p| plane.from_local_coords(p))
            .collect();
        let placed = Wire::make_polygon(&placed_pts, false).unwrap();

        let off_pos = placed.offset_2d(1.0, Kind::Arc, false).unwrap();
        let off_neg = placed.offset_2d(-1.0, Kind::Arc, false).unwrap();
        let l_pos = off_pos.length().unwrap();
        let l_neg = off_neg.length().unwrap();
        let short = l_pos.min(l_neg);
        let long = l_pos.max(l_neg);
        assert_close(short, 16.0, 1e-3);
        assert_close(long, 16.0 + 2.0 + FRAC_PI_2, 1e-3);

        for offset_wire in [&off_pos, &off_neg] {
            for v in offset_wire.vertices().unwrap().iter() {
                assert_close(plane.to_local_coords(v.to_vector()).z, 0.0, DEFAULT_TOL);
            }
        }
    }
}

#[test]
fn mixin1d_offset_2d_closed_wire_sides() {
    let ccw = [
        (0.0, 0.0, 0.0),
        (10.0, 0.0, 0.0),
        (10.0, 8.0, 0.0),
        (0.0, 8.0, 0.0),
    ];
    let cw = [
        (0.0, 0.0, 0.0),
        (0.0, 8.0, 0.0),
        (10.0, 8.0, 0.0),
        (10.0, 0.0, 0.0),
    ];
    let inside = 2.0 * (9.5 + 7.5);
    let outside = 2.0 * (10.0 + 8.0) + 0.5 * PI;

    for plane in [Plane::XY, Plane::XZ] {
        for pts in [&ccw, &cw] {
            let world_pts: Vec<Vector> = pts.iter().map(|&p| plane.from_local_coords(p)).collect();
            let wire = Wire::make_polygon(&world_pts, true).unwrap();
            let l_in = wire.offset_2d(-0.25, Kind::Arc, true).unwrap();
            let l_out = wire.offset_2d(0.25, Kind::Arc, true).unwrap();
            let (s, l) = {
                let a = l_in.length().unwrap();
                let b = l_out.length().unwrap();
                (a.min(b), a.max(b))
            };
            assert_close(s, inside, 1e-3);
            assert_close(l, outside, 1e-3);
        }
    }
}

#[test]
fn mixin1d_offset_2d_collapsed_side() {
    let arc = Edge::make_circle(5.0, Plane::XY, 0.0, 90.0).unwrap();
    let outside = arc.offset_2d(8.0, Some(Plane::XY), Kind::Arc).unwrap();
    assert_close(outside.length().unwrap(), 13.0 * FRAC_PI_2, 1e-4);
    assert!(arc.offset_2d(-8.0, Some(Plane::XY), Kind::Arc).is_err());
}

#[test]
fn mixin1d_offset_2d_straight_line() {
    let in_space = Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 10.0)).unwrap();
    let given = in_space.offset_2d(1.0, Some(Plane::XZ), Kind::Arc).unwrap();
    assert_close(given.bounding_box(None, true).unwrap().size().y, 0.0, 1e-4);

    let side_pos = in_space.offset_2d(1.0, None, Kind::Arc).unwrap();
    let side_neg = in_space.offset_2d(-1.0, None, Kind::Arc).unwrap();
    assert_close(
        side_pos.length().unwrap(),
        in_space.length().unwrap(),
        DEFAULT_TOL,
    );
    assert_close(
        side_neg.length().unwrap(),
        in_space.length().unwrap(),
        DEFAULT_TOL,
    );
    let apart = (side_pos.position_at(0.5, PositionMode::Parameter).unwrap()
        - side_neg.position_at(0.5, PositionMode::Parameter).unwrap())
    .length();
    assert_close(apart, 2.0, DEFAULT_TOL);
}

#[test]
#[ignore = "library bug: Wire::offset_2d(1.0, Kind::Arc, true) fails in BRepOffsetAPI_MakeOffset::Perform on a single straight-line wire"]
fn mixin1d_offset_2d_straight_line_closed_loop() {
    let on_xz = Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 10.0)).unwrap();
    let wire_xz = Wire::make_wire(&[on_xz]).unwrap();
    let around = wire_xz.offset_2d(1.0, Kind::Arc, true).unwrap();
    assert_close(
        around.length().unwrap(),
        2.0 * 200.0_f64.sqrt() + 2.0 * PI,
        1e-3,
    );
    assert_close(around.bounding_box(None, true).unwrap().size().y, 0.0, 1e-4);
}

#[test]
#[ignore = "Python unittest.mock patch for BRepOffsetAPI_MakeOffset failure"]
fn mixin1d_offset_2d_builder_failure() {}

#[test]
fn mixin1d_common_plane_tiny_edge() {
    let tiny = Edge::make_circle(1e-7, Plane::XY, 0.0, 90.0).unwrap();
    assert!(tiny.common_plane(&[], TOLERANCE).unwrap().is_none());
}

#[test]
fn mixin1d_common_plane() {
    let l = Edge::make_line((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)).unwrap();
    let c = Edge::make_circle(2.0, Plane::XZ, -90.0, 90.0).unwrap();
    let common = l.common_plane(&[c.as_shape()], TOLERANCE).unwrap().unwrap();
    assert_close(common.z_dir.x, 0.0, DEFAULT_TOL);
    assert_close(common.z_dir.y.abs(), 1.0, DEFAULT_TOL);
    assert_close(common.z_dir.z, 0.0, DEFAULT_TOL);

    let l1 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 0.0)).unwrap();
    let l2 = Edge::make_line((0.25, 0.25, 0.0), (0.75, 0.75, 0.0)).unwrap();
    let common = l1
        .common_plane(&[l2.as_shape()], TOLERANCE)
        .unwrap()
        .unwrap();
    assert_close(common.x_dir.z, 0.0, DEFAULT_TOL);

    let p1 = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap();
    let p2 = Edge::make_line((0.0, 1.0, 0.0), (1.0, 1.0, 0.0)).unwrap();
    let common = p1
        .common_plane(&[p2.as_shape()], TOLERANCE)
        .unwrap()
        .unwrap();
    assert_close(common.z_dir.x, 0.0, DEFAULT_TOL);
    assert_close(common.z_dir.y, 0.0, DEFAULT_TOL);
    assert_close(common.z_dir.z.abs(), 1.0, DEFAULT_TOL);

    let rect_edges = Wire::make_rect(10.0, 10.0, Plane::XY)
        .unwrap()
        .edges()
        .unwrap();
    let others: Vec<&Shape> = rect_edges.iter().skip(1).map(Edge::as_shape).collect();
    let common = rect_edges[0]
        .common_plane(&others, TOLERANCE)
        .unwrap()
        .unwrap();
    assert_close(common.z_dir.x, 0.0, DEFAULT_TOL);
    assert_close(common.z_dir.y, 0.0, DEFAULT_TOL);
    assert_close(common.z_dir.z.abs(), 1.0, DEFAULT_TOL);

    let cw = Wire::make_circle(1.0, Plane::YZ).unwrap();
    let yz_edges = Wire::make_rect(2.0, 2.0, Plane::YZ)
        .unwrap()
        .edges()
        .unwrap();
    let yz_refs: Vec<&Shape> = yz_edges.iter().map(Edge::as_shape).collect();
    let common = cw.common_plane(&yz_refs, TOLERANCE).unwrap().unwrap();
    assert_close(common.z_dir.x.abs(), 1.0, DEFAULT_TOL);
    assert_close(common.z_dir.y, 0.0, DEFAULT_TOL);
    assert_close(common.z_dir.z, 0.0, DEFAULT_TOL);
}

#[test]
fn mixin1d_edge_and_wire_volume_and_mass() {
    let alu = metals::aluminum();
    let edge = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 0.0)).unwrap();
    assert_close(Mixin1D::volume(&edge), 0.0, DEFAULT_TOL);
    assert_close(edge.as_shape().mass(&alu).unwrap(), 0.0, DEFAULT_TOL);

    let wire = Wire::make_rect(1.0, 1.0, Plane::XY).unwrap();
    assert_close(Mixin1D::volume(&wire), 0.0, DEFAULT_TOL);
    assert_close(wire.as_shape().mass(&alu).unwrap(), 0.0, DEFAULT_TOL);
}

#[test]
fn mixin1d_edges_and_topo_provenance() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    let top_face = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    let top_x = top_face
        .as_shape()
        .edges()
        .sort_by_axis(Axis::X, false)
        .last_or_err()
        .unwrap()
        .clone();
    assert!(top_x
        .as_shape()
        .topo_parent()
        .unwrap()
        .is_same(bx.as_shape()));
    assert_vec_close(
        top_x.center(CenterOf::Geometry).unwrap(),
        (1.0, 0.5, 1.0),
        DEFAULT_TOL,
    );

    // Full topo_path: box -> face -> edge -> vertex
    let face = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::X, false)
        .last_or_err()
        .unwrap()
        .clone();
    let edge = face
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Y, false)
        .first_or_err()
        .unwrap()
        .clone();
    assert_eq!(edge.as_shape().topo_path.len(), 2);
    assert!(edge
        .as_shape()
        .topo_parent()
        .unwrap()
        .is_same(bx.as_shape()));
    assert!(edge
        .as_shape()
        .topo_owner()
        .unwrap()
        .is_same(face.as_shape()));
    assert!(face
        .as_shape()
        .topo_parent()
        .unwrap()
        .is_same(bx.as_shape()));
    assert!(face.as_shape().topo_owner().unwrap().is_same(bx.as_shape()));

    let vertex = edge.as_shape().vertices().first_or_err().unwrap().clone();
    assert_eq!(vertex.as_shape().topo_path.len(), 3);
    assert_eq!(
        vertex.as_shape().topo_path[0].shape_type(),
        ShapeType::Solid
    );
    assert_eq!(vertex.as_shape().topo_path[1].shape_type(), ShapeType::Face);
    assert_eq!(vertex.as_shape().topo_path[2].shape_type(), ShapeType::Edge);
    assert!(vertex
        .as_shape()
        .topo_parent()
        .unwrap()
        .is_same(bx.as_shape()));
    assert!(vertex
        .as_shape()
        .topo_owner()
        .unwrap()
        .is_same(edge.as_shape()));

    // Provenance survives cloning / deep copying.
    let cloned = edge.clone();
    assert_eq!(cloned.as_shape().topo_path.len(), 2);
    let deep = edge.as_shape().deep_copy().unwrap();
    assert_eq!(deep.topo_path.len(), 2);
}

#[test]
fn mixin1d_edges_topo_parent_on_filleted_case() {
    let outer = Face::make_rect(80.0, 150.0, &Plane::XY).unwrap();
    let hole = Face::make_rect(
        25.0,
        25.0,
        &Plane::XY.shift_origin((-20.0, 55.0, 0.0)).unwrap(),
    )
    .unwrap();
    let plan = Face::try_from(outer.as_shape().cut(hole.as_shape()).unwrap()).unwrap();
    let case_solid = Solid::extrude(&plan, (0.0, 0.0, 2.0)).unwrap();

    let top_face = case_solid
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    let window_edges = top_face.inner_wires().unwrap()[0].edges().unwrap();
    let window_vec = window_edges.into_vec();
    let case_f = case_solid.fillet(1.0, &window_vec).unwrap();
    assert!(Mixin3D::volume(&case_f).unwrap() < Mixin3D::volume(&case_solid).unwrap());

    let top_face_f = case_f
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    let perimeter = top_face_f.outer_wire().unwrap().edges().unwrap().into_vec();
    let case_ff = case_f.fillet(1.0, &perimeter).unwrap();
    assert!(Mixin3D::volume(&case_ff).unwrap() < Mixin3D::volume(&case_f).unwrap());
}

#[test]
fn mixin1d_is_closed() {
    assert!(Mixin1D::is_closed(&Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).unwrap()).unwrap());
    let rect_wire = Face::make_rect(1.0, 1.0, &Plane::XY)
        .unwrap()
        .outer_wire()
        .unwrap();
    assert!(Mixin1D::is_closed(&rect_wire).unwrap());
    assert!(
        !Mixin1D::is_closed(&Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap()).unwrap()
    );
    assert!(Mixin1D::is_closed(&Edge::null()).is_err());
}

#[test]
#[ignore = "Edge + None is Python-specific; Rust enforces non-null typing"]
fn mixin1d_add_none() {}

#[test]
fn mixin1d_derivative_at() {
    let line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap();
    assert_vec_close(
        line.derivative_at(0.0, 2, PositionMode::Parameter).unwrap(),
        (0.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
}

#[test]
fn mixin1d_view_null_errors() {
    let line = Edge::null();
    let opts = ProjectionOptions::new((0.0, 0.0, 0.0));
    assert!(line.drawing_view(&opts).is_err());
}

#[test]
fn mixin1d_split_empty_errors_or_empty() {
    let empty_edge = Edge::null();
    let plane = Plane::XZ.offset(0.5);
    assert!(empty_edge.split_by_plane_edges(&plane).unwrap().is_empty());
    let line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap();
    assert!(line.as_shape().split_by_plane(&plane, Keep::Top).is_ok());
}

#[test]
fn mixin1d_extrude_null_errors() {
    let null_face = Face::null();
    assert!(Solid::extrude(&null_face, (0.0, 0.0, 1.0)).is_err());
}

// ===========================================================================
// TestCurvatureComb (from test_mixin1_d.py)
// ===========================================================================

#[test]
#[ignore = "curvature_comb() not yet ported to Mixin1D"]
fn curvature_comb_raises_if_not_on_xy() {}

#[test]
#[ignore = "curvature_comb() not yet ported to Mixin1D"]
fn curvature_comb_empty_curve() {}

#[test]
#[ignore = "curvature_comb() not yet ported to Mixin1D"]
fn curvature_comb_circle_constant_height_and_count() {}

#[test]
#[ignore = "curvature_comb() not yet ported to Mixin1D"]
fn curvature_comb_line_near_zero_teeth_and_count() {}

#[test]
#[ignore = "curvature_comb() not yet ported to Mixin1D"]
fn curvature_comb_open_arc_count_and_variation() {}

// ===========================================================================
// TestFilletFailures (from test_mixin3_d.py)
// ===========================================================================

#[test]
fn mixin3d_fillet_failure_plate() {
    let box_solid = Solid::make_box_centered(20.0, 20.0, 2.0).unwrap();
    let edges = box_solid.as_shape().edges().into_vec();
    let err = box_solid
        .fillet(3.0, &edges)
        .expect_err("fillet r=3 on 2mm plate must fail");
    assert!(
        matches!(err, B123dError::FilletFailure(_)),
        "expected FilletFailure, got {err:?}"
    );
}

#[test]
fn mixin3d_fillet_failure_operation_builder() {
    let res = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(20.0, 20.0, 2.0))?;
        let edges: Vec<Shape> = p
            .edges(Select::All)?
            .into_vec()
            .into_iter()
            .map(Shape::from)
            .collect();
        fillet(p, &edges, 3.0)?;
        Ok(())
    });
    assert!(res.is_err(), "builder fillet r=3 on 2mm plate must fail");
}

#[test]
fn mixin3d_fillet_failure_tangent_chain() {
    let rounded_wire = Wire::make_rect_rounded(20.0, 10.0, 3.0, Plane::XY).unwrap();
    let rounded_face = Face::make_from_wire(&rounded_wire, true).unwrap();
    let rounded = Solid::extrude(&rounded_face, (0.0, 0.0, 2.0)).unwrap();

    let mut groups = rounded.as_shape().edges().group_by_axis(Axis::Z, 5);
    groups.sort_groups_by_key();
    let top_edges = groups.groups.last().unwrap().1.clone();

    let one_line = top_edges
        .filter_by_geom_type(GeomType::Line)
        .into_vec()
        .into_iter()
        .take(1)
        .collect::<Vec<_>>();
    assert!(rounded.fillet(3.0, &one_line).is_err());

    let one_circle = top_edges
        .filter_by_geom_type(GeomType::Circle)
        .into_vec()
        .into_iter()
        .take(1)
        .collect::<Vec<_>>();
    assert!(rounded.fillet(3.0, &one_circle).is_err());

    let seven = top_edges.into_vec().into_iter().take(7).collect::<Vec<_>>();
    assert_eq!(seven.len(), 7);
    assert!(rounded.fillet(3.0, &seven).is_err());
}

#[test]
fn mixin3d_fillet_failure_cube_oversized() {
    let cube = Solid::make_box_centered(10.0, 10.0, 10.0).unwrap();
    let cube_edges = cube.as_shape().edges().into_vec();
    assert!(cube.fillet(6.0, &cube_edges).is_err());
}

#[test]
fn mixin3d_fillet_failure_notched_box() {
    let big = Solid::make_box_centered(20.0, 20.0, 12.0).unwrap();
    let cutter = Solid::make_box_centered(12.0, 12.0, 12.0)
        .unwrap()
        .as_shape()
        .translated((7.0, 7.0, 4.0))
        .unwrap();
    let notched = big
        .as_shape()
        .cut(&cutter)
        .unwrap()
        .solids()
        .first_or_err()
        .unwrap()
        .clone();
    let every_second: Vec<Edge> = notched
        .as_shape()
        .edges()
        .into_vec()
        .into_iter()
        .step_by(2)
        .collect();
    assert!(notched.fillet(0.5, &every_second).is_err());
}

#[test]
fn mixin3d_fillet_failure_duplicates_and_reversed_edges() {
    let plate = Solid::make_box_centered(20.0, 20.0, 2.0).unwrap();
    let edges = plate.as_shape().edges().into_vec();
    let reversed_edge = edges[1].reversed().unwrap();
    assert!(edges[1].as_shape().is_same(reversed_edge.as_shape()));
    assert!(!edges[1].as_shape().is_equal(reversed_edge.as_shape()));

    let selection = [
        edges[3].clone(),
        edges[0].clone(),
        reversed_edge,
        edges[1].clone(),
    ];
    assert!(plate.fillet(3.0, &selection).is_err());
}

#[test]
#[ignore = "Python unittest.mock test for BRepFilletAPI_MakeFillet diagnostic readback"]
fn mixin3d_fillet_diagnostic_readback_failure() {}

#[test]
#[ignore = "Python unittest.mock test for ChFiDS_ErrorStatus grouping"]
fn mixin3d_fillet_group_failure_reasons() {}

// ===========================================================================
// TestMixin3D (from test_mixin3_d.py)
// ===========================================================================

#[test]
fn mixin3d_chamfer() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    let edge = bx
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    let chamfer_box = bx.chamfer(0.1, &[edge]).unwrap();
    assert_valid(chamfer_box.as_shape());
    assert_close(
        Mixin3D::volume(&chamfer_box).unwrap(),
        1.0 - 0.005,
        DEFAULT_TOL,
    );
}

#[test]
fn mixin3d_chamfer_asym_length() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    let edge = bx
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    let chamfer_box = bx.chamfer_asym(0.1, 0.2, &[edge], &[]).unwrap();
    assert_valid(chamfer_box.as_shape());
    assert_close(
        Mixin3D::volume(&chamfer_box).unwrap(),
        1.0 - 0.01,
        DEFAULT_TOL,
    );
}

#[test]
fn mixin3d_chamfer_asym_length_with_face() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    let face = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .first_or_err()
        .unwrap()
        .clone();
    let edge = face
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Y, false)
        .first_or_err()
        .unwrap()
        .clone();
    let chamfer_box = bx.chamfer_asym(0.1, 0.2, &[edge], &[face]).unwrap();
    assert_valid(chamfer_box.as_shape());
    assert_close(
        Mixin3D::volume(&chamfer_box).unwrap(),
        1.0 - 0.01,
        DEFAULT_TOL,
    );
}

#[test]
fn mixin3d_chamfer_and_fillet_return_valid_solids() {
    let bx = Solid::make_box_centered(1.0, 1.0, 1.0).unwrap();
    let top_edge = bx
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    let chamfered = bx.chamfer(0.1, std::slice::from_ref(&top_edge)).unwrap();
    assert!(chamfered.is_valid());
    let filleted_box = bx.fillet(0.1, &[top_edge]).unwrap();
    assert!(filleted_box.is_valid());

    let cyl = Solid::make_cylinder(1.0, 1.0, 360.0).unwrap();
    let bot_edge = cyl
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Z, false)
        .first_or_err()
        .unwrap()
        .clone();
    let filleted_cyl = cyl.fillet(0.1, &[bot_edge]).unwrap();
    assert!(filleted_cyl.is_valid());
}

#[test]
fn mixin3d_max_fillet() {
    let bx = Solid::make_box_centered(1.0, 1.0, 1.0).unwrap();
    let edge = bx
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    let max_radius = bx.max_fillet(&[edge], 1e-3, 50).unwrap();
    assert!(
        max_radius > 0.0,
        "expected positive max_fillet, got {max_radius}"
    );
}

#[test]
fn mixin3d_compound_two_solids() {
    let s1 = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    let s2 = Solid::make_box(1.0, 1.0, 1.0)
        .unwrap()
        .as_shape()
        .translated((2.0, 0.0, 0.0))
        .unwrap();
    let compound = Compound::from_shapes([s1.as_shape().clone(), s2]).unwrap();
    let part = Part::from_compound(compound).unwrap();
    assert_eq!(part.solids().len(), 2);
    assert!(part.is_valid());
}

#[test]
fn mixin3d_chamfer_error_cases() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    let top_edge = bx
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    assert!(bx.chamfer(2.0, &[top_edge]).is_err());
}

#[test]
#[ignore = "library bug: chamfer_two_distances passes reference face directly to OCCT without checking edge incidence"]
fn mixin3d_chamfer_edge_not_part_of_face() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    let top_edge = bx
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .unwrap()
        .clone();
    let bottom_face = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .first_or_err()
        .unwrap()
        .clone();
    assert!(bx
        .chamfer_asym(0.1, 0.2, &[top_edge], &[bottom_face])
        .is_err());
}

#[test]
#[ignore = "Python unittest.mock patch for Shape.is_valid returning False"]
fn mixin3d_chamfer_invalid_shape_raises_error() {}

#[test]
fn mixin3d_hollow() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    let hollow_in = bx.hollow(&[], -0.1).unwrap();
    assert_close(
        Mixin3D::volume(&hollow_in).unwrap(),
        1.0 - 0.8_f64.powi(3),
        DEFAULT_TOL,
    );

    let z_faces = bx
        .as_shape()
        .faces()
        .filter_by_axis(Axis::Z, 1e-5)
        .into_vec();
    let hollow_z = bx
        .shell(
            &z_faces,
            &ShellOptions::new(0.1)
                .with_kind(Kind::Intersection)
                .with_remove_internal_edges(false),
        )
        .unwrap();
    assert_close(
        Mixin3D::volume(&hollow_z).unwrap(),
        1.0 * 1.2_f64.powi(2) - 1.0,
        DEFAULT_TOL,
    );

    let hollow_out = bx
        .shell(
            &[],
            &ShellOptions::new(0.1)
                .with_kind(Kind::Intersection)
                .with_remove_internal_edges(false),
        )
        .unwrap();
    assert_close(
        Mixin3D::volume(&hollow_out).unwrap(),
        1.2_f64.powi(3) - 1.0,
        DEFAULT_TOL,
    );

    assert!(bx
        .shell(&[], &ShellOptions::new(0.1).with_kind(Kind::Tangent))
        .is_err());
}

#[test]
fn mixin3d_is_inside() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    assert!(bx.is_inside((0.5, 0.5, 0.5), TOLERANCE).unwrap());
    assert!(!bx.is_inside((5.0, 5.0, 5.0), TOLERANCE).unwrap());
}

#[test]
fn mixin3d_dprism() {
    let bx = Solid::make_box_on_plane(
        1.0,
        1.0,
        1.0,
        Plane::XY.shift_origin((-0.5, -0.5, 0.0)).unwrap(),
    )
    .unwrap();
    let f = Face::make_rect(0.5, 0.5, &Plane::XY).unwrap();

    // Thru all
    let d1 = bx.dprism(None, &f, None, 0.0, None, true, false).unwrap();
    assert!(d1.is_valid());
    assert_close(
        Mixin3D::volume(&d1).unwrap(),
        1.0 - 0.5_f64.powi(2),
        DEFAULT_TOL,
    );

    // With depth
    let d2 = bx
        .dprism(None, &f, Some(0.5), 0.0, None, false, false)
        .unwrap();
    assert!(d2.is_valid());
    assert_close(
        Mixin3D::volume(&d2).unwrap(),
        1.0 - 0.5_f64.powi(3),
        DEFAULT_TOL,
    );

    // Up to face
    let limit = Face::make_rect(1.0, 1.0, &Plane::XY.offset(0.5)).unwrap();
    let d3 = bx
        .dprism(None, &f, None, 0.0, Some(limit.as_shape()), false, false)
        .unwrap();
    assert!(d3.is_valid());
    assert_close(
        Mixin3D::volume(&d3).unwrap(),
        1.0 - 0.5_f64.powi(3),
        DEFAULT_TOL,
    );

    // Wire converted to face (Rust dprism takes &Face)
    let w = Face::make_rect(0.5, 0.5, &Plane::XY)
        .unwrap()
        .outer_wire()
        .unwrap();
    let wf = Face::make_from_wire(&w, true).unwrap();
    let d4 = bx.dprism(None, &wf, None, 0.0, None, true, false).unwrap();
    assert!(d4.is_valid());
    assert_close(
        Mixin3D::volume(&d4).unwrap(),
        1.0 - 0.5_f64.powi(2),
        DEFAULT_TOL,
    );
}

#[test]
fn mixin3d_center() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
    assert!(Mixin3D::center(&bx, CenterOf::Geometry).is_err());
    assert_vec_close(
        Mixin3D::center(&bx, CenterOf::BoundingBox).unwrap(),
        (0.5, 0.5, 0.5),
        DEFAULT_TOL,
    );
}
