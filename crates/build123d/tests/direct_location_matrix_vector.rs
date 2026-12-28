//! Integration tests ported from:
//! - `build123d tests/test_direct_api/test_location.py`
//! - `build123d tests/test_direct_api/test_matrix.py`
//! - `build123d tests/test_direct_api/test_vector.py`
//! - `build123d tests/test_direct_api/test_vector_like.py`
//! - `build123d tests/test_direct_api/test_rotation.py`

mod common;

use std::collections::HashSet;

use build123d::occt_sys::gp::{
    gp_trsf_from_axis_angle, gp_trsf_from_euler_xyz, gp_trsf_from_mirror_plane, gp_trsf_from_scale,
    gp_trsf_from_translation, gp_trsf_multiply, Trsf4x4,
};
use build123d::prelude::*;

use common::{assert_close, assert_places, assert_vec_close, DEFAULT_TOL};

fn matrix_vals(m: &Matrix) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = m[(r, c)];
        }
    }
    out
}

fn assert_matrix_places(actual: &Matrix, expected: &[[f64; 4]; 4], places: i32) {
    let tol = 0.5 * 10_f64.powi(-places);
    for (r, row) in expected.iter().enumerate() {
        for (c, &target) in row.iter().enumerate() {
            let diff = (actual[(r, c)] - target).abs();
            assert!(
                diff <= tol,
                "matrix mismatch at ({r}, {c}): actual={}, expected={target}, tol={tol} (diff={diff:.3e})",
                actual[(r, c)]
            );
        }
    }
}

// ===========================================================================
// test_location.py
// ===========================================================================

#[test]
fn location_constructors_and_composition() {
    let loc0 = Location::identity();
    assert_vec_close(loc0.position, (0.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc0.orientation(), (0.0, 0.0, 0.0), DEFAULT_TOL);
    assert_close(loc0.rotation.angle().to_degrees(), 0.0, 1e-12);

    // Tuple and array
    let loc_tuple = Location::from_position((0.0, 0.0, 1.0));
    assert_vec_close(loc_tuple.position, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let loc_arr = Location::from_position([0.0, 0.0, 1.0]);
    assert_vec_close(loc_arr.position, (0.0, 0.0, 1.0), DEFAULT_TOL);

    // Vector
    let loc1 = Location::from_position(Vector::new(0.0, 0.0, 1.0));
    assert_vec_close(loc1.position, (0.0, 0.0, 1.0), DEFAULT_TOL);

    // Rotation + translation
    let loc2 = Location::from_position_direction_angle(Vector::new(0.0, 0.0, 1.0), Vector::Z, 45.0)
        .expect("loc2");
    assert_close(loc2.rotation.angle().to_degrees(), 45.0, 1e-9);

    // gp_Trsf translation
    let t = gp_trsf_from_translation(0.0, 0.0, 1.0);
    let loc3 = Location::from_trsf4x4(t).expect("loc3");
    assert_close(loc1.position.z, loc3.position.z, 1e-12);

    // Identity Trsf4x4
    let loc_id = Location::from_trsf4x4(Trsf4x4::identity()).expect("loc_id");
    assert_vec_close(loc_id.position, (0.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc_id.orientation(), (0.0, 0.0, 0.0), DEFAULT_TOL);

    // Composition and integer power
    let loc4 =
        Location::from_position_direction_angle((0.0, 0.0, 0.0), Vector::Z, 15.0).expect("loc4");
    let loc5 = loc1 * loc4;
    let loc6 = loc4 * loc4;
    let loc7 = loc4.pow(2);

    assert_vec_close(loc5.position, (0.0, 0.0, 1.0), DEFAULT_TOL);
    assert_close(loc5.rotation.angle().to_degrees(), 15.0, 1e-9);
    assert_close(loc6.rotation.angle().to_degrees(), 30.0, 1e-9);
    assert_close(loc7.rotation.angle().to_degrees(), 30.0, 1e-9);

    // OCCT rotation matrix product Rx * Ry * Rz matches Intrinsic XYZ Euler angles.
    let euler_samples = [
        (0.7, -1.1, 2.3),
        (-2.5, 0.4, -0.8),
        (1.5, -0.6, 3.1),
        (-0.3, 1.0, -2.9),
    ];
    for (about_x, about_y, about_z) in euler_samples {
        let rx = gp_trsf_from_axis_angle(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, about_x).expect("rx");
        let ry = gp_trsf_from_axis_angle(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, about_y).expect("ry");
        let rz = gp_trsf_from_axis_angle(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, about_z).expect("rz");
        let rxy = gp_trsf_multiply(&rx, &ry).expect("rxy");
        let rxyz = gp_trsf_multiply(&rxy, &rz).expect("rxyz");
        let loc_mat = Location::from_trsf4x4(rxyz).expect("loc_mat");

        let euler_trsf = gp_trsf_from_euler_xyz(about_x, about_y, about_z).expect("euler_trsf");
        let loc_euler = Location::from_trsf4x4(euler_trsf).expect("loc_euler");

        assert!(loc_mat.approx_eq(&loc_euler, 1e-9));
        assert_vec_close(loc_mat.position, loc_euler.position, DEFAULT_TOL);
        assert_vec_close(loc_mat.orientation(), loc_euler.orientation(), DEFAULT_TOL);
    }

    // 2D position + Z angle
    let loc_2d = Location::from_position_and_angle((1.0, 2.0), 34.0);
    assert_vec_close(loc_2d.position, (1.0, 2.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc_2d.orientation(), (0.0, 0.0, 34.0), DEFAULT_TOL);

    // 3D position + Intrinsic XYZ orientation
    let rot_angles = (-115.0, 35.0, -135.0);
    let loc_full =
        Location::from_position_and_orientation((1.0, 2.0, 3.0), rot_angles, Intrinsic::XYZ);
    assert_vec_close(loc_full.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(loc_full.orientation(), rot_angles, DEFAULT_TOL);

    // Copy semantics
    let loc_copy = loc_full;
    assert_vec_close(loc_copy.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(loc_copy.orientation(), rot_angles, DEFAULT_TOL);
}

#[test]
fn location_parameters_and_validation() {
    let loc = Location::from_position((10.0, 20.0, 30.0));
    assert_vec_close(loc.position, (10.0, 20.0, 30.0), DEFAULT_TOL);

    let loc = Location::from_position_and_orientation(
        (10.0, 20.0, 30.0),
        (10.0, 20.0, 30.0),
        Intrinsic::XYZ,
    );
    assert_vec_close(loc.position, (10.0, 20.0, 30.0), DEFAULT_TOL);
    assert_vec_close(loc.orientation(), (10.0, 20.0, 30.0), DEFAULT_TOL);

    let loc = Location::from_position_and_orientation(
        (10.0, 20.0, 30.0),
        (90.0, 0.0, 90.0),
        Extrinsic::XYZ,
    );
    assert_vec_close(loc.position, (10.0, 20.0, 30.0), DEFAULT_TOL);
    assert_vec_close(loc.orientation(), (0.0, 90.0, 90.0), DEFAULT_TOL);

    let loc = Location::from_position_and_orientation(
        (10.0, 20.0, 30.0),
        (30.0, 20.0, 10.0),
        Extrinsic::ZYX,
    );
    assert_vec_close(loc.position, (10.0, 20.0, 30.0), DEFAULT_TOL);
    assert_vec_close(loc.orientation(), (10.0, 20.0, 30.0), DEFAULT_TOL);

    let iso = Location::from_plane(Plane::isometric());
    assert_vec_close(iso.position, (0.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(iso.orientation(), (45.0, 35.26, 30.0), 0.01);

    let off = Location::from_plane_offset(Plane::XZ, (2.0, 3.0, 4.0));
    assert_vec_close(off.position, (2.0, -4.0, 3.0), DEFAULT_TOL);
    assert_vec_close(off.orientation(), (90.0, 0.0, 0.0), DEFAULT_TOL);

    // Runtime validation (invalid types/kwargs from Python are compile-time errors in Rust).
    assert!(Location::from_position_direction_angle((0.0, 0.0, 0.0), Vector::ZERO, 45.0).is_err());
    assert!(
        Location::from_position_direction_angle((f64::NAN, 0.0, 0.0), Vector::Z, 45.0).is_err()
    );
    assert!(
        Location::from_position_direction_angle((0.0, 0.0, 0.0), Vector::Z, f64::INFINITY).is_err()
    );

    let scale_trsf = gp_trsf_from_scale(0.0, 0.0, 0.0, 2.0).expect("scale");
    assert!(Location::from_trsf4x4(scale_trsf).is_err());
    let mirror_trsf = gp_trsf_from_mirror_plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("mirror");
    assert!(Location::from_trsf4x4(mirror_trsf).is_err());
    let mut bad_row = Trsf4x4::identity();
    bad_row.m[15] = 2.0;
    assert!(Location::from_trsf4x4(bad_row).is_err());
}

#[test]
fn location_display() {
    assert_eq!(
        format!("{}", Location::identity()),
        "Location: (position=(0, 0, 0), orientation=(0, 0, 0))"
    );
    let loc = Location::from_position_and_orientation(
        (1.0, 2.0, 3.0),
        (33.0, 45.0, 67.0),
        Intrinsic::XYZ,
    );
    assert_eq!(
        format!("{loc}"),
        "Location: (position=(1, 2, 3), orientation=(33, 45, 67))"
    );
}

#[test]
fn location_inverted_setters_copy_eq_and_hash_keys() {
    let mut loc = Location::from_plane(Plane::XZ);
    assert_vec_close(loc.inverse().orientation(), (-90.0, 0.0, 0.0), 1e-6);

    loc.set_position((1.0, 2.0, 3.0));
    assert_vec_close(loc.position, (1.0, 2.0, 3.0), 1e-6);
    assert_vec_close(loc.orientation(), (90.0, 0.0, 0.0), 1e-6);

    loc.set_orientation((-90.0, 0.0, 0.0));
    assert_vec_close(loc.position, (1.0, 2.0, 3.0), 1e-6);
    assert_vec_close(loc.orientation(), (-90.0, 0.0, 0.0), 1e-6);

    loc.set_orientation_with_order((30.0, 20.0, 10.0), Extrinsic::ZYX);
    assert_vec_close(loc.orientation(), (10.0, 20.0, 30.0), 1e-6);

    // Clone / copy equality
    let loc1 = Location::from_position_and_orientation(
        (1.0, 2.0, 3.0),
        (90.0, 45.0, 22.5),
        Intrinsic::XYZ,
    );
    let loc2 = loc1;
    assert_vec_close(loc1.position, loc2.position, 1e-6);
    assert_vec_close(loc1.orientation(), loc2.orientation(), 1e-6);

    // Equality & inequality
    let a =
        Location::from_position_and_orientation((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), Intrinsic::XYZ);
    let same =
        Location::from_position_and_orientation((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), Intrinsic::XYZ);
    assert_eq!(a, same);

    let b = Location::from_position_and_orientation(
        (1.0, 2.0, 3.0),
        (40.0, 50.0, 60.0),
        Intrinsic::XYZ,
    );
    let diff_pos = Location::from_position_and_orientation(
        (3.0, 2.0, 1.0),
        (40.0, 50.0, 60.0),
        Intrinsic::XYZ,
    );
    let diff_ori = Location::from_position_and_orientation(
        (1.0, 2.0, 3.0),
        (60.0, 50.0, 40.0),
        Intrinsic::XYZ,
    );
    assert_ne!(b, diff_pos);
    assert_ne!(b, diff_ori);

    // Hash key consistency across perturbations (mirrors test_location.py::test_set)
    let l0 =
        Location::from_position_and_orientation((0.0, 1.0, 2.0), (3.0, 4.0, 5.0), Intrinsic::XYZ);
    for i in 1..8_i32 {
        for j in 1..8_i32 {
            let l1 = Location::from_position_and_orientation(
                (
                    l0.position.x + 1.0 / 10_f64.powi(i),
                    l0.position.y,
                    l0.position.z,
                ),
                (
                    l0.orientation().x + 1.0 / 10_f64.powi(j),
                    l0.orientation().y,
                    l0.orientation().z,
                ),
                Intrinsic::XYZ,
            );
            let mut set = HashSet::new();
            set.insert(l0.geom_key());
            set.insert(l1.geom_key());
            if l0.geom_key() == l1.geom_key() {
                assert_eq!(set.len(), 1);
            } else {
                assert_eq!(set.len(), 2);
            }
        }
    }
}

#[test]
fn location_neg_and_mult_grid() {
    let loc = Location::from_position_and_orientation(
        (1.0, 2.0, 3.0),
        (0.0, 35.0, 127.0),
        Intrinsic::XYZ,
    );
    let n_loc = -loc;
    assert_vec_close(n_loc.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_close(n_loc.orientation().x.abs(), 180.0, DEFAULT_TOL);
    assert_close(n_loc.orientation().y, -35.0, DEFAULT_TOL);
    assert_close(n_loc.orientation().z, -127.0, DEFAULT_TOL);

    let grid = GridLocations::new(4.0, 4.0, 2, 1).expect("grid");
    let locs = Location::from_position((1.0, 2.0, 0.0)) * grid.as_list();
    assert_eq!(locs.len(), 2);
    assert_vec_close(locs.locations()[0].position, (-1.0, 2.0, 0.0), DEFAULT_TOL);
    assert_vec_close(locs.locations()[1].position, (3.0, 2.0, 0.0), DEFAULT_TOL);
}

#[test]
fn location_intersection() {
    let e = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).expect("edge");
    let l0 = e
        .location_at(0.0, PositionMode::Parameter, FrameMethod::Corrected, None)
        .expect("l0");
    let l1 = e
        .location_at(1.0, PositionMode::Parameter, FrameMethod::Corrected, None)
        .expect("l1");

    assert!(l0.intersect_location(&l1).is_none());
    assert_eq!(
        l1.intersect_location(&l1),
        Some(GeomIntersection::Location(l1))
    );

    match l1.intersect_vector(Vector::new(1.0, 1.0, 1.0)) {
        Some(GeomIntersection::Point(p)) => {
            assert_vec_close(p, (1.0, 1.0, 1.0), DEFAULT_TOL);
        }
        other => panic!("expected Point intersection, got {other:?}"),
    }

    let ax = Axis::new((0.5, 0.5, 0.5), (1.0, 1.0, 1.0)).expect("axis");
    assert_eq!(l1.intersect_axis(ax), Some(GeomIntersection::Location(l1)));

    let p = Plane::XY
        .rotated((45.0, 0.0, 0.0), Intrinsic::XYZ)
        .shift_origin((1.0, 0.0, 0.0))
        .expect("shifted plane");
    let l = Location::from_position_direction_angle((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), 45.0)
        .expect("loc");
    match l.intersect_plane(p) {
        Some(GeomIntersection::Location(i)) => {
            assert_vec_close(i.position, (1.0, 0.0, 0.0), DEFAULT_TOL);
            assert_vec_close(i.orientation(), l.orientation(), DEFAULT_TOL);
        }
        other => panic!("expected Location intersection, got {other:?}"),
    }

    // Location (point) inside solid box via Vertex intersection
    let b = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let l_in = Location::from_position_direction_angle((0.5, 0.5, 0.5), (1.0, 0.0, 0.0), 45.0)
        .expect("l_in");
    let v_in = Vertex::from_vector(l_in.position).expect("v_in");
    let hit = v_in.as_shape().intersect(b.as_shape()).expect("intersect");
    assert_vec_close(
        hit.vertex().expect("vertex").to_vector(),
        (0.5, 0.5, 0.5),
        DEFAULT_TOL,
    );

    // Pairwise edge intersections
    let e1 = Edge::make_line((0.0, -1.0), (2.0, 1.0)).expect("e1");
    let e2 = Edge::make_line((0.0, 1.0), (2.0, -1.0)).expect("e2");
    let e3 = Edge::make_line((0.0, 0.0), (2.0, 0.0)).expect("e3");
    let pts_12 = e1.intersect_edge(&e2).expect("e1∩e2");
    let pts_13 = e1.intersect_edge(&e3).expect("e1∩e3");
    assert!(!pts_12.is_empty());
    assert!(!pts_13.is_empty());
    assert_vec_close(pts_12[0], (1.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(pts_13[0], (1.0, 0.0, 0.0), DEFAULT_TOL);

    // Disjoint parallel edges
    let e4 = Edge::make_line((1.0, -1.0), (1.0, 1.0)).expect("e4");
    let e5 = Edge::make_line((2.0, -1.0), (2.0, 1.0)).expect("e5");
    assert!(!e3.intersect_edge(&e4).expect("e3∩e4").is_empty());
    assert!(!e3.intersect_edge(&e5).expect("e3∩e5").is_empty());
    assert!(e4.intersect_edge(&e5).expect("e4∩e5").is_empty());

    // Disjoint boxes
    let moved_box = b.as_shape().moved(Pos::new(10.0, 0.0, 0.0)).expect("moved");
    let disjoint = b.as_shape().intersect(&moved_box).expect("disjoint");
    assert!(disjoint.is_empty());

    // Intersect edge with plane
    let e_x = Edge::make_line((0.0, 0.0), (2.0, 0.0)).expect("e_x");
    let p1 = Plane::YZ.offset(1.0);
    let i_pt = e_x.as_shape().intersect_with_plane(&p1).expect("e_x∩p1");
    assert_eq!(i_pt.vertices().len(), 1);
    assert_vec_close(
        i_pt.vertex().expect("vertex").to_vector(),
        (1.0, 0.0, 0.0),
        DEFAULT_TOL,
    );

    let e_in_plane = Edge::make_line(p1.origin, p1.origin + 2.0 * p1.x_dir).expect("e_in_plane");
    let i_edge = e_in_plane
        .as_shape()
        .intersect_with_plane(&p1)
        .expect("e_in_plane∩p1");
    assert_eq!(i_edge.vertices().len(), 2);
    assert_eq!(i_edge.edges().len(), 1);
    assert_close(
        i_edge.edge().expect("edge").length().expect("length"),
        2.0,
        DEFAULT_TOL,
    );
}

#[test]
fn location_pos_center_and_mirror() {
    assert_eq!(Pos::new(1.0, 2.0, 3.0).position, Vector::new(1.0, 2.0, 3.0));
    assert_eq!(
        Pos::from_vector((1.0, 2.0, 3.0)).position,
        Vector::new(1.0, 2.0, 3.0)
    );
    assert_eq!(
        Pos::from_vector([1.0, 2.0, 3.0]).position,
        Vector::new(1.0, 2.0, 3.0)
    );
    assert_eq!(
        Pos::from_vector(Vector::new(1.0, 2.0, 3.0)).position,
        Vector::new(1.0, 2.0, 3.0)
    );

    let loc_c =
        Location::from_position_and_orientation((2.0, 4.0, 8.0), (1.0, 2.0, 3.0), Intrinsic::XYZ);
    assert_eq!(loc_c.center(), Vector::new(2.0, 4.0, 8.0));

    // Mirror across YZ plane (X-flip)
    let loc = Location::from_position_and_orientation(
        (10.0, 0.0, 5.0),
        (30.0, 45.0, 60.0),
        Intrinsic::XYZ,
    );
    let mirrored = loc.mirror(Plane::YZ);
    assert_vec_close(mirrored.position, (-10.0, 0.0, 5.0), 1e-12);

    // Orientation remains right-handed
    let plane = Plane::from_location(mirrored);
    let dot = plane.x_dir.cross(plane.y_dir).dot(plane.z_dir);
    assert!(dot > 0.999, "orientation is not right-handed: dot={dot}");

    // Double mirror recovers original location
    assert!(mirrored.mirror(Plane::YZ).approx_eq(&loc, 1e-12));
}

// ===========================================================================
// test_matrix.py
// ===========================================================================

#[test]
fn matrix_creation_access_and_display() {
    let m = Matrix::identity();
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    assert_eq!(matrix_vals(&m), identity);
    assert_eq!(m, Matrix::default());

    let vals4x4 = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let m4 = Matrix::from_rows(vals4x4).expect("from_rows");
    assert_eq!(matrix_vals(&m4), vals4x4);

    let m3 = Matrix::from_rows_3x4([vals4x4[0], vals4x4[1], vals4x4[2]]);
    assert_eq!(matrix_vals(&m3), vals4x4);

    // Invalid bottom row
    let invalid = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 3.0],
        [1.0, 2.0, 3.0, 4.0],
    ];
    assert!(Matrix::from_rows(invalid).is_err());

    // Non-finite entry
    let mut nan_rows = vals4x4;
    nan_rows[1][2] = f64::NAN;
    assert!(Matrix::from_rows(nan_rows).is_err());

    // Display matches upstream __repr__
    let expected_repr = "Matrix([[1.0, 0.0, 0.0, 1.0],\n        [0.0, 1.0, 0.0, 2.0],\n        [0.0, 0.0, 1.0, 3.0],\n        [0.0, 0.0, 0.0, 1.0]])";
    assert_eq!(format!("{m4}"), expected_repr);

    // Column-major transposed list (glTF layout)
    assert_eq!(
        m4.transposed_list(),
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 1.0]
    );
}

#[test]
#[should_panic(expected = "out of bounds")]
fn matrix_out_of_bounds_col_panics() {
    let m = Matrix::identity();
    let _ = m[(0, 4)];
}

#[test]
#[should_panic(expected = "out of bounds")]
fn matrix_out_of_bounds_row_panics() {
    let m = Matrix::identity();
    let _ = m[(4, 0)];
}

#[test]
fn matrix_functionality() {
    let root3_over_2 = 3.0_f64.sqrt() / 2.0;

    let m_rotate_x_30 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, root3_over_2, -0.5, 0.0],
        [0.0, 0.5, root3_over_2, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut mx = Matrix::identity();
    mx.rotate(Axis::X, 30.0);
    assert_matrix_places(&mx, &m_rotate_x_30, 7);

    let m_rotate_y_30 = [
        [root3_over_2, 0.0, 0.5, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-0.5, 0.0, root3_over_2, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut my = Matrix::identity();
    my.rotate(Axis::Y, 30.0);
    assert_matrix_places(&my, &m_rotate_y_30, 7);

    let m_rotate_z_30 = [
        [root3_over_2, -0.5, 0.0, 0.0],
        [0.5, root3_over_2, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut mz = Matrix::identity();
    mz.rotate(Axis::Z, 30.0);
    assert_matrix_places(&mz, &m_rotate_z_30, 7);

    // Multiply vector
    let v = Vector::new(1.0, 0.0, 0.0);
    assert_vec_close(mz * v, (root3_over_2, 0.5, 0.0), 1e-7);

    let mz_rows = Matrix::from_rows(m_rotate_z_30).expect("mz_rows");
    assert_vec_close(mz_rows.transform_point(v), (root3_over_2, 0.5, 0.0), 1e-7);

    let mut m_id = Matrix::from_rows_3x4([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);
    m_id.rotate(Axis::Z, 30.0);
    assert_vec_close(m_id * v, (root3_over_2, 0.5, 0.0), 1e-7);

    // Multiply matrix
    let m_rotate_xy_30 = [
        [root3_over_2, 0.0, 0.5, 0.0],
        [0.25, root3_over_2, -root3_over_2 / 2.0, 0.0],
        [-root3_over_2 / 2.0, 0.5, 0.75, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mxy = mx.multiply(my);
    assert_matrix_places(&mxy, &m_rotate_xy_30, 7);

    // Matrix inverse
    let vals4x4 = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 1.0, 6.0, 7.0],
        [8.0, 9.0, 1.0, 10.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let vals4x4_inv = [
        [-53.0 / 144.0, 25.0 / 144.0, 1.0 / 16.0, -53.0 / 144.0],
        [43.0 / 144.0, -23.0 / 144.0, 1.0 / 16.0, -101.0 / 144.0],
        [37.0 / 144.0, 7.0 / 144.0, -1.0 / 16.0, -107.0 / 144.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let m = Matrix::from_rows(vals4x4).expect("vals4x4");
    let inv = m.inverse().expect("inverse");
    assert_matrix_places(&inv, &vals4x4_inv, 7);
    assert!((m * inv).approx_eq(&Matrix::identity(), 1e-12));

    // From OCCT gp_Trsf
    let theta = std::f64::consts::PI;
    let rot_x = gp_trsf_from_axis_angle(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, theta).expect("rot_x");
    let m_trsf = Matrix::from_trsf4x4(rot_x).expect("from_trsf4x4");
    let expected_rot_x = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, theta.cos(), -theta.sin(), 0.0],
        [0.0, theta.sin(), theta.cos(), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    assert_matrix_places(&m_trsf, &expected_rot_x, 7);
    assert_eq!(
        Matrix::from_trsf4x4(m_trsf.to_trsf4x4()).expect("roundtrip"),
        m_trsf
    );

    // Clone independence
    let m_copy = m_trsf;
    assert_matrix_places(&m_copy, &expected_rot_x, 7);
}

#[test]
fn matrix_similarity_general_affine_and_svd() {
    let translation = Matrix::from_rows([
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    .expect("translation");
    assert!(translation.is_similarity());
    assert_vec_close(
        translation.multiply(Matrix::identity()) * Vector::new(10.0, 20.0, 30.0),
        (11.0, 22.0, 33.0),
        1e-7,
    );
    assert_eq!(translation[(0, 0)], 1.0);
    assert_eq!(translation[(1, 3)], 2.0);

    let (s, c) = 30.0_f64.to_radians().sin_cos();
    let rot_scale_mirror = Matrix::from_rows_3x4([
        [-2.0 * c, 2.0 * s, 0.0, 5.0],
        [2.0 * s, 2.0 * c, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
    ]);
    assert!(rot_scale_mirror.is_similarity());
    assert_vec_close(
        rot_scale_mirror * Vector::new(1.0, 0.0, 0.0),
        (5.0 - 2.0 * c, 2.0 * s, 0.0),
        1e-7,
    );

    // General affine transforms
    let non_uniform = Matrix::from_rows_3x4([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);
    assert!(!non_uniform.is_similarity());
    assert_vec_close(
        non_uniform * Vector::new(1.0, 1.0, 1.0),
        (2.0, 1.0, 1.0),
        1e-7,
    );

    let shear = Matrix::from_rows_3x4([
        [1.0, 0.5, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);
    assert!(!shear.is_similarity());
    assert_vec_close(
        shear * Vector::new(10.0, 20.0, 30.0),
        (20.0, 20.0, 30.0),
        1e-7,
    );

    let projection = Matrix::from_rows_3x4([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]);
    assert!(!projection.is_similarity());
    assert_vec_close(
        projection * Vector::new(10.0, 20.0, 30.0),
        (10.0, 20.0, 0.0),
        1e-7,
    );
    assert!(projection.inverse().is_err());
    assert!(projection.transform_direction(Vector::Z).is_err());

    // SVD reconstruction & proper rotation verification
    let reconstruct = |matrix: Matrix| -> Vector {
        let (left, scales, right) = matrix.svd();
        let diag = Matrix::from_rows_3x4([
            [scales.x, 0.0, 0.0, 0.0],
            [0.0, scales.y, 0.0, 0.0],
            [0.0, 0.0, scales.z, 0.0],
        ]);
        let product = left.multiply(diag).multiply(right);
        for r in 0..3 {
            for col in 0..3 {
                assert_close(product[(r, col)], matrix[(r, col)], 1e-9);
            }
        }
        for factor in [left, right] {
            let det = (factor * Vector::X)
                .cross(factor * Vector::Y)
                .dot(factor * Vector::Z);
            assert_close(det, 1.0, 1e-9);
        }
        scales
    };

    let rotation =
        Matrix::from_rows_3x4([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]);
    assert_vec_close(reconstruct(rotation), (1.0, 1.0, 1.0), 1e-9);

    let uniform = Matrix::from_rows_3x4([
        [2.0, 0.0, 0.0, 5.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
    ]);
    assert_vec_close(reconstruct(uniform), (2.0, 2.0, 2.0), 1e-9);

    let stretch = Matrix::from_rows_3x4([
        [3.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
    ]);
    assert_vec_close(reconstruct(stretch), (3.0, 2.0, 1.0), 1e-9);

    let mirror = Matrix::from_rows_3x4([
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);
    assert_vec_close(reconstruct(mirror), (1.0, 1.0, -1.0), 1e-9);

    // Planar transform sorts zero singular value last
    let planar = Matrix::from_rows_3x4([
        [0.2, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]);
    let (left, scales, _right) = planar.svd();
    assert_vec_close(scales, (1.0, 0.2, 0.0), 1e-9);
    assert_close(left[(2, 0)], 0.0, 1e-9);
    assert_close(left[(2, 1)], 0.0, 1e-9);
    assert_close(left[(2, 2)].abs(), 1.0, 1e-9);
}

#[test]
fn matrix_copies_independent_and_similarity_products() {
    let cases = [
        [
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
        ],
        [
            [1.0, 0.5, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        [
            [2.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
    ];
    for rows in cases {
        let original = Matrix::from_rows_3x4(rows);
        let mut copied = original;
        for r in 0..3 {
            for col in 0..4 {
                assert_close(copied[(r, col)], original[(r, col)], 1e-9);
            }
        }
        copied.rotate(Axis::Z, 90.0);
        assert_close(original[(0, 0)], rows[0][0], 1e-9);
    }

    let mirror = Matrix::from_rows_3x4([
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);
    let scale = Matrix::from_rows_3x4([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
    ]);
    let general = Matrix::from_rows_3x4([
        [2.0, 0.0, 0.0, 1.0],
        [0.0, 3.0, 0.0, 2.0],
        [0.0, 0.0, 0.0, 3.0],
    ]);
    let swap = Matrix::from_rows_3x4([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);
    let pt = Vector::new(1.0, 2.0, 3.0);

    for (left, right) in [
        (mirror, general),
        (general, mirror),
        (scale, general),
        (swap, general),
        (swap, scale),
    ] {
        let product = left.multiply(right);
        for row in 0..3 {
            for col in 0..4 {
                let mut expected = (0..3)
                    .map(|k| left[(row, k)] * right[(k, col)])
                    .sum::<f64>();
                if col == 3 {
                    expected += left[(row, 3)];
                }
                assert_close(product[(row, col)], expected, 1e-12);
            }
        }
        assert_vec_close(product * pt, left * (right * pt), 1e-12);
    }
}

// ===========================================================================
// test_vector.py
// ===========================================================================

#[test]
fn vector_constructors_and_conversions() {
    let v1 = Vector::new(1.0, 2.0, 3.0);
    let v2 = Vector::from((1.0, 2.0, 3.0));
    let v3 = Vector::from([1.0, 2.0, 3.0]);
    for v in [v1, v2, v3] {
        assert_vec_close(v, (1.0, 2.0, 3.0), 1e-4);
    }

    let v4 = Vector::from((1.0, 2.0));
    let v5 = Vector::from([1.0, 2.0]);
    let v6 = Vector::from_vec2(1.0, 2.0);
    for v in [v4, v5, v6] {
        assert_vec_close(v, (1.0, 2.0, 0.0), 1e-4);
    }

    let mut v9 = Vector::default();
    assert_vec_close(v9, (0.0, 0.0, 0.0), 1e-4);
    v9.x = 1.0;
    v9.y = 2.0;
    v9.z = 3.0;
    assert_vec_close(v9, (1.0, 2.0, 3.0), 1e-4);

    let polar = Vector::from_polar(2.0_f64.sqrt(), 45.0);
    assert_vec_close(polar, (1.0, 1.0, 0.0), 1e-9);

    let vertex = Vertex::new(0.0, 0.0, 0.0)
        .expect("vertex")
        .moved(Pos::new(0.0, 0.0, 10.0).to_location());
    assert_vec_close(vertex.to_vector(), (0.0, 0.0, 10.0), 1e-4);

    assert!(Vector::ZERO.try_normalized().is_err());
    assert!(Vector::new(f64::NAN, 0.0, 0.0).try_normalized().is_err());
}

#[test]
fn vector_rotate_and_signed_angle() {
    let s2_2 = 2.0_f64.sqrt() / 2.0;
    assert_vec_close(
        Vector::new(1.0, 0.0, 1.0).rotate(Axis::X, 45.0),
        (1.0, -s2_2, s2_2),
        1e-7,
    );
    assert_vec_close(
        Vector::new(1.0, 2.0, 1.0).rotate(Axis::Y, 45.0),
        (2.0_f64.sqrt(), 2.0, 0.0),
        1e-7,
    );
    assert_vec_close(
        Vector::new(-1.0, -1.0, 3.0).rotate(Axis::Z, 45.0),
        (0.0, -2.0_f64.sqrt(), 3.0),
        1e-7,
    );

    let a = std::f64::consts::FRAC_PI_3;
    let v1 = Vector::new(1.0, 0.0, 0.0);
    let v2 = Vector::new(a.cos(), -a.sin(), 0.0);
    let d1 = v1.get_signed_angle(v2, None);
    let d2 = v1.get_signed_angle(v2, Some(Vector::Z));
    assert_places(d1, a.to_degrees(), 7);
    assert_places(d2, -a.to_degrees(), 7);
}

#[test]
fn vector_parallel_normal_opposite_and_tolerance() {
    let v = Vector::new(1.0, 2.0, 3.0);
    assert!(v.is_parallel(Vector::new(2.0, 4.0, 6.0), DEFAULT_TOL));
    assert!(v.is_parallel(Vector::new(-0.5, -1.0, -1.5), DEFAULT_TOL));
    assert!(Vector::new(1e-9, 0.0, 0.0).is_parallel(Vector::new(1e9, 0.0, 0.0), DEFAULT_TOL));
    assert!(!v.is_parallel(Vector::new(3.0, 2.0, 1.0), DEFAULT_TOL));
    assert!(!v.is_parallel(Vector::new(3.0, 0.0, -1.0), DEFAULT_TOL));

    assert!(v.is_normal(Vector::new(3.0, 0.0, -1.0), DEFAULT_TOL));
    assert!(v.is_normal(Vector::new(0.0, -3.0, 2.0), DEFAULT_TOL));
    assert!(Vector::from_vec2(1.0, 1.0).is_normal(Vector::from_vec2(-1.0, 1.0), DEFAULT_TOL));
    assert!(!v.is_normal(v, DEFAULT_TOL));
    assert!(!v.is_normal(Vector::new(3.0, 2.0, 1.0), DEFAULT_TOL));

    assert!(v.is_opposite(Vector::new(-0.5, -1.0, -1.5), DEFAULT_TOL));
    assert!(v.is_opposite(v * -4.0, DEFAULT_TOL));
    assert!(!v.is_opposite(Vector::new(2.0, 4.0, 6.0), DEFAULT_TOL));
    assert!(!v.is_opposite(Vector::new(3.0, 0.0, -1.0), DEFAULT_TOL));

    // Angular tolerance is in degrees.
    let x_dir = Vector::X;
    type VecCheck = fn(Vector, Vector, f64) -> bool;
    let checks: [(VecCheck, Vector); 3] = [
        (Vector::is_parallel, Vector::X),
        (Vector::is_normal, Vector::Y),
        (Vector::is_opposite, -Vector::X),
    ];
    for (check, target) in checks {
        assert!(check(x_dir, target.rotate(Axis::Z, 1e-6), DEFAULT_TOL));
        assert!(!check(x_dir, target.rotate(Axis::Z, 1e-4), DEFAULT_TOL));
        assert!(check(x_dir, target.rotate(Axis::Z, 1.0), 1.1));
        assert!(!check(x_dir, target.rotate(Axis::Z, 1.0), 0.9));
    }

    // Intentional Rust contract: zero-length operands return `false` instead of raising ValueError.
    assert!(!Vector::ZERO.is_normal(Vector::X, DEFAULT_TOL));
    assert!(!Vector::X.is_normal(Vector::ZERO, DEFAULT_TOL));
    assert!(!Vector::ZERO.is_opposite(Vector::X, DEFAULT_TOL));
    assert!(!Vector::X.is_opposite(Vector::ZERO, DEFAULT_TOL));
    assert!(!Vector::ZERO.is_parallel(Vector::X, DEFAULT_TOL));
    assert!(!Vector::X.is_parallel(Vector::ZERO, DEFAULT_TOL));
}

#[test]
fn vector_operators_equality_and_sets() {
    let v = Vector::new(1.0, 1.0, 1.0);
    assert_vec_close(v, v.center(), DEFAULT_TOL);
    assert_eq!(
        Vector::new(2.0, 2.0, 2.0).dot(Vector::new(1.0, -1.0, 1.0)),
        2.0
    );
    assert_vec_close(
        Vector::new(1.0, 2.0, 0.0) + Vector::new(0.0, 0.0, 3.0),
        (1.0, 2.0, 3.0),
        1e-3,
    );
    assert_eq!(
        Vector::new(1.0, 1.0, 1.0) + Vector::new(2.0, 2.0, 2.0),
        Vector::new(3.0, 3.0, 3.0)
    );
    assert_eq!(
        Vector::new(1.0, 2.0, 3.0) - Vector::new(3.0, 2.0, 1.0),
        Vector::new(-2.0, 0.0, 2.0)
    );
    assert_eq!(Vector::new(1.0, 2.0, 3.0) * 2.0, Vector::new(2.0, 4.0, 6.0));
    assert_eq!(3.0 * Vector::new(1.0, 2.0, 3.0), Vector::new(3.0, 6.0, 9.0));
    assert_eq!(Vector::new(2.0, 4.0, 6.0) / 2.0, Vector::new(1.0, 2.0, 3.0));
    assert_eq!(-Vector::new(1.0, 1.0, 1.0), Vector::new(-1.0, -1.0, -1.0));
    assert_eq!(
        Vector::new(1.0, 2.0, 3.0).reverse(),
        Vector::new(-1.0, -2.0, -3.0)
    );

    assert_eq!(Vector::ZERO.length(), 0.0);
    assert_eq!(Vector::X.length(), 1.0);
    assert_close(Vector::new(1.0, 2.0, 3.0).length(), 14.0_f64.sqrt(), 1e-12);

    // Tolerance-aware equality via approx_eq / geom_key
    let a = Vector::new(1.0, 2.0, 3.0);
    let b = Vector::new(1.0, 2.0, 3.0);
    let c = Vector::new(1.0, 2.0, 3.000001);
    assert_eq!(a, b);
    assert!(a.approx_eq(c, 2e-6));
    assert_ne!(a, Vector::new(3.0, 2.0, 1.0));

    for i in 1..8_i32 {
        let pert = Vector::new(a.x + 1.0 / 10_f64.powi(i), a.y, a.z);
        let mut set = HashSet::new();
        set.insert(a.geom_key());
        set.insert(pert.geom_key());
        if a.geom_key() == pert.geom_key() {
            assert_eq!(set.len(), 1);
        } else {
            assert_eq!(set.len(), 2);
        }
    }

    // Sum and unique hash keys
    let vectors = [
        Vector::new(1.0, 2.0, 3.0),
        Vector::new(4.0, 5.0, 6.0),
        Vector::new(7.0, 8.0, 9.0),
        Vector::new(1.0, 2.0, 3.0),
    ];
    let sum = vectors[..3]
        .iter()
        .copied()
        .fold(Vector::ZERO, |acc, x| acc + x);
    assert_vec_close(sum, (12.0, 15.0, 18.0), DEFAULT_TOL);
    let unique: HashSet<_> = vectors.iter().map(|v| v.geom_key()).collect();
    assert_eq!(unique.len(), 3);
}

#[test]
fn vector_distance_project_display_transform_and_intersect() {
    let v = Vector::new(1.0, 2.0, 3.0);
    assert_places(v.signed_distance_from_plane(Plane::YZ), 1.0, 7);
    assert_places(v.signed_distance_from_plane(Plane::ZX), 2.0, 7);
    assert_places(v.signed_distance_from_plane(Plane::XY), 3.0, 7);
    assert_places(v.signed_distance_from_plane(Plane::ZY), -1.0, 7);
    assert_places(v.signed_distance_from_plane(Plane::XZ), -2.0, 7);
    assert_places(v.signed_distance_from_plane(Plane::YX), -3.0, 7);

    assert_places(v.distance_to_plane(Plane::YZ), 1.0, 7);
    assert_places(v.distance_to_plane(Plane::ZX), 2.0, 7);
    assert_places(v.distance_to_plane(Plane::XY), 3.0, 7);
    assert_places(v.distance_to_plane(Plane::ZY), 1.0, 7);
    assert_places(v.distance_to_plane(Plane::XZ), 2.0, 7);
    assert_places(v.distance_to_plane(Plane::YX), 3.0, 7);

    // Plane projection
    let plane = Plane::new(
        Vector::new(5.0, 7.0, 9.0),
        Some(Vector::X),
        Vector::new(1.0, 2.0, 3.0),
    )
    .expect("plane");
    let projected = Vector::new(10.0, 11.0, 12.0).project_to_plane(plane);
    assert_vec_close(projected, (59.0 / 7.0, 55.0 / 7.0, 51.0 / 7.0), 1e-9);

    // Line projection
    let vec = Vector::new(10.0, 10.0, 10.0);
    let line = Vector::new(3.0, 4.0, 5.0);
    let angle = vec.get_angle(line).to_radians();
    let line_proj = vec.project_to_line(line);
    assert_vec_close(line_proj.normalized(), line.normalized(), 1e-9);
    assert_close(vec.length() * angle.cos(), line_proj.length(), 1e-9);

    // Display & component iteration
    assert_eq!(format!("{v}"), "Vector: (X=1, Y=2, Z=3)");
    assert_eq!(
        format!(
            "{}",
            Vector::new(9.99999999999999, -23.649999999999995, -7.37188088351e-15)
        ),
        "Vector: (X=10, Y=-23.65, Z=0)"
    );
    assert_eq!(v.to_array().iter().sum::<f64>(), 6.0);

    // Transform with plane forward/reverse and non-uniform stretch
    let a = Vector::new(1.0, 2.0, 3.0);
    let pxy = Plane::XY;
    let pxy_o1 = Plane::XY.offset(1.0);
    assert_eq!(a.transform(&pxy.forward_transform(), false), a);
    assert_vec_close(
        a.transform(&pxy.forward_transform(), true),
        a.normalized(),
        1e-9,
    );
    assert_eq!(
        a.transform(&pxy_o1.forward_transform(), false),
        Vector::new(1.0, 2.0, 2.0)
    );
    assert_vec_close(
        a.transform(&pxy_o1.forward_transform(), true),
        a.normalized(),
        1e-9,
    );
    let stretch = Matrix::from_rows_3x4([
        [2.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);
    assert_vec_close(a.transform(&stretch, false), (3.0, 2.0, 3.0), 1e-7);
    assert_vec_close(
        a.transform(&stretch, true),
        Vector::new(2.0, 2.0, 3.0).normalized(),
        1e-7,
    );
    assert_eq!(
        a.transform(&pxy_o1.reverse_transform(), false),
        Vector::new(1.0, 2.0, 4.0)
    );
    assert_vec_close(
        a.transform(&pxy_o1.reverse_transform(), true),
        a.normalized(),
        1e-9,
    );

    // Intersections
    assert_eq!(
        Location::from_position((1.0, 2.0, 3.0)).intersect_vector(v),
        Some(GeomIntersection::Point(v))
    );
    assert!(Location::identity().intersect_vector(v).is_none());

    assert_eq!(
        Plane::from_location(Location::from_position((1.0, 2.0, 3.0))).intersect_point(v),
        Some(GeomIntersection::Point(v))
    );
    assert!(Plane::XY.intersect_point(v).is_none());

    let v_vertex = Vertex::from_vector(v).expect("v_vertex");
    let big_box = Solid::make_box(2.0, 4.0, 5.0).expect("big_box");
    let small_box = Solid::make_box(0.5, 0.5, 0.5).expect("small_box");
    let hit = v_vertex
        .as_shape()
        .intersect(big_box.as_shape())
        .expect("hit");
    assert_vec_close(
        hit.vertex().expect("vertex").to_vector(),
        (1.0, 2.0, 3.0),
        DEFAULT_TOL,
    );
    assert!(v_vertex
        .as_shape()
        .intersect(small_box.as_shape())
        .expect("miss")
        .is_empty());
    let far = Vertex::new(-10.0, -10.0, -10.0).expect("far");
    assert!(far
        .as_shape()
        .intersect(small_box.as_shape())
        .expect("far miss")
        .is_empty());
}

// ===========================================================================
// test_vector_like.py
// ===========================================================================

#[test]
fn vector_like_axis_constructors() {
    let v_pos = Vertex::new(1.0, 2.0, 3.0).expect("v_pos");
    let v_dir = Vertex::new(0.0, 0.0, 1.0).expect("v_dir");
    let ax_vertex = Axis::new(v_pos, v_dir).expect("ax_vertex");
    assert_vec_close(ax_vertex.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(ax_vertex.direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let ax_vec = Axis::new(Vector::new(1.0, 2.0, 3.0), Vector::Z).expect("ax_vec");
    assert_vec_close(ax_vec.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(ax_vec.direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let ax_tuple = Axis::new((1.0, 2.0, 3.0), (0.0, 0.0, 1.0)).expect("ax_tuple");
    assert_vec_close(ax_tuple.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(ax_tuple.direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let ax_arr = Axis::new([1.0, 2.0, 3.0], [0.0, 0.0, 1.0]).expect("ax_arr");
    assert_vec_close(ax_arr.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(ax_arr.direction, (0.0, 0.0, 1.0), DEFAULT_TOL);
}

// ===========================================================================
// test_rotation.py
// ===========================================================================

#[test]
fn rotation_parameters_and_validation() {
    let r = Rotation::from_euler(10.0, 20.0, 30.0);
    assert_vec_close(r.orientation(), (10.0, 20.0, 30.0), DEFAULT_TOL);

    let r = Rotation::from_euler_order((10.0, 20.0, 30.0), Intrinsic::XYZ);
    assert_vec_close(r.orientation(), (10.0, 20.0, 30.0), DEFAULT_TOL);

    let r = Rotation::from_euler_order((30.0, 20.0, 10.0), Extrinsic::ZYX);
    assert_vec_close(r.orientation(), (10.0, 20.0, 30.0), DEFAULT_TOL);

    let r_axis = Rotation::from_axis_angle(Axis::Z, 45.0);
    assert_vec_close(r_axis.orientation(), (0.0, 0.0, 45.0), DEFAULT_TOL);
    assert_vec_close(r_axis.position, (0.0, 0.0, 0.0), DEFAULT_TOL);

    // Off-origin axis-angle matches OCCT gp_Trsf
    let off_axis = Axis::new((2.0, -3.0, 1.0), Vector::Z).expect("off_axis");
    let off_rot = Rotation::from_axis_angle(off_axis, 90.0);
    let occt_off = gp_trsf_from_axis_angle(2.0, -3.0, 1.0, 0.0, 0.0, 1.0, 90.0_f64.to_radians())
        .expect("occt_off");
    let loc_occt = Location::from_trsf4x4(occt_off).expect("loc_occt");
    assert!(off_rot.approx_eq(&loc_occt, 1e-12));

    // Rot alias and from_location wrapper
    let loc = Location::from_position_and_orientation(
        (1.0, 2.0, 3.0),
        (15.0, -25.0, 35.0),
        Intrinsic::XYZ,
    );
    let wrapped = Rot::from_location(loc);
    assert!(wrapped.approx_eq(&loc, 1e-12));
    assert_eq!(
        format!("{}", Rotation::from_euler(10.0, 20.0, 30.0)),
        "Rotation: (position=(0, 0, 0), orientation=(10, 20, 30))"
    );

    // Zero angle or degenerate axis safely yields identity.
    // (Python TypeError checks for bad types/extra args/kwargs are compile-time enforced in Rust.)
    assert_eq!(Rotation::from_axis_angle(Axis::Z, 0.0), Rotation::default());
    let zero_axis = Axis {
        position: Vector::ZERO,
        direction: Vector::ZERO,
    };
    assert_eq!(
        Rotation::from_axis_angle(zero_axis, 45.0),
        Rotation::default()
    );
}
