//! Integration tests ported from upstream:
//! - `build123d tests/test_direct_api/test_plane.py`
//! - `build123d tests/test_direct_api/test_axis.py`
//! - `build123d tests/test_align.py`

mod common;

use std::collections::HashSet;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

use build123d::builder::InsertRotation;
use build123d::core::geometry::bbox::to_align_offset;
use build123d::occt_sys::gp::Ax3Data;
use build123d::prelude::*;
use common::{
    assert_bbox_close, assert_close, assert_places, assert_valid, assert_vec_close,
    assert_volume_close, DEFAULT_TOL,
};

fn assert_right_handed_orthonormal(p: &Plane, tol: f64) {
    assert_close(p.x_dir.length(), 1.0, tol);
    assert_close(p.y_dir.length(), 1.0, tol);
    assert_close(p.z_dir.length(), 1.0, tol);
    assert_close(p.x_dir.dot(p.y_dir), 0.0, tol);
    assert_close(p.y_dir.dot(p.z_dir), 0.0, tol);
    assert_close(p.z_dir.dot(p.x_dir), 0.0, tol);
    assert_vec_close(p.x_dir.cross(p.y_dir), p.z_dir, tol);
    assert_vec_close(p.z_dir.cross(p.x_dir), p.y_dir, tol);
}

// ===========================================================================
// test_plane.py — TestPlane
// ===========================================================================

#[test]
fn plane_class_properties() {
    let s2 = 1.0 / 2.0_f64.sqrt();
    let s3 = 1.0 / 3.0_f64.sqrt();
    let planes = [
        (Plane::XY, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        (Plane::YZ, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
        (Plane::ZX, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
        (Plane::XZ, (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        (Plane::YX, (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        (Plane::ZY, (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
        (Plane::FRONT, (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        (Plane::BACK, (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        (Plane::LEFT, (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)),
        (Plane::RIGHT, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
        (Plane::TOP, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        (Plane::BOTTOM, (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        (Plane::isometric(), (s2, s2, 0.0), (s3, -s3, s3)),
    ];
    for (plane, x_dir, z_dir) in planes {
        assert_vec_close(plane.x_dir, x_dir, DEFAULT_TOL);
        assert_vec_close(plane.z_dir, z_dir, DEFAULT_TOL);
        assert_right_handed_orthonormal(&plane, 1e-12);
    }
}

#[test]
fn plane_init() {
    let o = (0.0, 0.0, 0.0);
    let x = (1.0, 0.0, 0.0);
    let y = (0.0, 1.0, 0.0);
    let z = (0.0, 0.0, 1.0);

    let planes = [
        Plane::from_normal(o, z).expect("from_normal"),
        Plane::new(o, Some(x), z).expect("new with x and z"),
        Plane::new(o, None::<Vector>, z).expect("new with z only"),
    ];
    for p in planes {
        assert_vec_close(p.origin, o, 1e-6);
        assert_vec_close(p.x_dir, x, 1e-6);
        assert_vec_close(p.y_dir, y, 1e-6);
        assert_vec_close(p.z_dir, z, 1e-6);
    }

    // Rotated location around Z
    let loc_z =
        Location::from_position_and_orientation((0.0, 0.0, 0.0), (0.0, 0.0, 45.0), Intrinsic::XYZ);
    let pz = Plane::from_location(loc_z);
    assert_vec_close(pz.origin, (0.0, 0.0, 0.0), 1e-6);
    assert_vec_close(pz.x_dir, (FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0), 1e-6);
    assert_vec_close(pz.y_dir, (-FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0), 1e-6);
    assert_vec_close(pz.z_dir, (0.0, 0.0, 1.0), 1e-6);
    assert_vec_close(pz.location().position, loc_z.position, 1e-6);
    assert_vec_close(pz.location().orientation(), loc_z.orientation(), 1e-6);

    // Rotated location around X with non-zero origin
    let loc_x =
        Location::from_position_and_orientation((0.0, 2.0, -1.0), (45.0, 0.0, 0.0), Intrinsic::XYZ);
    let px = Plane::from_location(loc_x);
    assert_vec_close(px.origin, (0.0, 2.0, -1.0), 1e-6);
    assert_vec_close(px.x_dir, (1.0, 0.0, 0.0), 1e-6);
    assert_vec_close(px.y_dir, (0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2), 1e-6);
    assert_vec_close(px.z_dir, (0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2), 1e-6);
    assert_vec_close(px.location().position, loc_x.position, 1e-6);
    assert_vec_close(px.location().orientation(), loc_x.orientation(), 1e-6);

    // From a planar face located at Location((1, 2, 3), (45, 0, 45))
    let face_loc =
        Location::from_position_and_orientation((1.0, 2.0, 3.0), (45.0, 0.0, 45.0), Intrinsic::XYZ);
    let face = Face::make_rect(1.0, 2.0, &Plane::XY)
        .expect("rect face")
        .as_shape()
        .located(face_loc)
        .expect("locate face")
        .faces()
        .first_or_err()
        .expect("located face")
        .clone();
    let p_from_face = face.geom_plane().expect("plane from face");
    let p_from_ax3 = Plane::from_ax3_data(p_from_face.to_ax3_data()).expect("from_ax3_data");
    let p_copy = p_from_face;
    let expected_z = Vector::new(0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    for p in [p_from_face, p_from_ax3, p_copy] {
        assert_vec_close(p.origin, (1.0, 2.0, 3.0), 1e-6);
        assert_vec_close(p.z_dir, expected_z, 1e-6);
        assert_right_handed_orthonormal(&p, 1e-9);
    }

    // Rebuilding with explicit x_dir matches upstream Plane(f, x_dir)
    let x_dir_in = Vector::new(1.0, 1.0, 0.0);
    let y_dir_exp = Vector::new(-1.0, 1.0, 0.0)
        .try_normalized()
        .expect("norm y");
    let p_rect = Face::make_rect(1.0, 2.0, &Plane::XY)
        .expect("rect")
        .geom_plane()
        .expect("rect plane");
    let p_with_x = Plane::new(p_rect.origin, Some(x_dir_in), p_rect.z_dir).expect("plane with x");
    assert_vec_close(p_with_x.origin, (0.0, 0.0, 0.0), 1e-6);
    assert_vec_close(
        p_with_x.x_dir,
        x_dir_in.try_normalized().expect("norm x"),
        1e-6,
    );
    assert_vec_close(p_with_x.y_dir, y_dir_exp, 1e-6);
    assert_vec_close(p_with_x.z_dir, (0.0, 0.0, 1.0), 1e-6);

    // From three non-collinear points
    let point_plane = Plane::from_three_points((0.0, 1.0, 2.0), (-3.0, 4.0, 5.0), (6.0, 7.0, -8.0))
        .expect("from_three_points");
    assert_vec_close(point_plane.origin, (0.0, 1.0, 2.0), 1e-6);
    assert_vec_close(
        point_plane.x_dir,
        Vector::new(-3.0, 3.0, 3.0).try_normalized().expect("norm"),
        1e-6,
    );
    assert_vec_close(
        point_plane.z_dir,
        Vector::new(-3.0, 3.0, 3.0)
            .cross(Vector::new(6.0, 6.0, -10.0))
            .try_normalized()
            .expect("norm"),
        1e-6,
    );

    // Collinear points must error
    assert!(Plane::from_three_points((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)).is_err());

    // Planar faces of surface type other than Geom_Plane (lofted BSpline trapezoids)
    let w1 = Wire::make_rect(3.0, 1.0, Plane::XY).expect("bottom rect wire");
    let w2 = Wire::make_rect(1.0, 1.0, Plane::XY.offset(1.0)).expect("top rect wire");
    let lofted = Solid::loft_sections(&[w1.as_shape(), w2.as_shape()], true).expect("lofted solid");
    assert_valid(lofted.as_shape());
    let xz_faces = lofted
        .as_shape()
        .faces()
        .filter_by_fn(|f| {
            f.geom_plane()
                .is_ok_and(|fp| fp.z_dir.is_parallel(Plane::XZ.z_dir, 1e-4))
        })
        .sort_by_axis(Axis::Y, false);
    assert_eq!(xz_faces.len(), 2);
    let expected_normals = [-Axis::Y.direction, Axis::Y.direction];
    for (i, face) in xz_faces.iter().enumerate() {
        let p = face.geom_plane().expect("trapezoid plane");
        let com = face.center_of_mass().expect("face com");
        assert_vec_close(p.origin, com, 1e-5);
        assert_vec_close(p.z_dir, expected_normals[i], 1e-5);
        assert_right_handed_orthonormal(&p, 1e-9);
    }
}

#[test]
#[ignore = "Python-specific kwargs warning (origin ignored alongside face); Rust API has distinct typed constructors"]
fn plane_from_face_with_origin_warns() {}

#[test]
fn plane_from_axis() {
    let origin = Vector::new(1.0, 2.0, 3.0);
    let direction = Vector::new(0.0, 0.0, 1.0);
    let axis = Axis::new(origin, direction).expect("axis");
    let plane = Plane::from_axis(axis, None::<Vector>).expect("plane from axis");

    assert_vec_close(plane.origin, origin, 1e-12);
    assert_vec_close(
        plane.z_dir,
        direction.try_normalized().expect("norm"),
        1e-12,
    );
    assert_places(plane.x_dir.length(), 1.0, 12);
    assert_places(plane.y_dir.length(), 1.0, 12);
    assert_places(plane.z_dir.length(), 1.0, 12);
}

#[test]
fn plane_from_axis_with_x_dir() {
    let origin = Vector::new(0.0, 0.0, 0.0);
    let z_dir = Vector::new(0.0, 0.0, 1.0);
    let x_dir = Vector::new(1.0, 0.0, 0.0);
    let axis = Axis::new(origin, z_dir).expect("axis");
    let plane = Plane::from_axis(axis, Some(x_dir)).expect("plane");

    assert_vec_close(plane.origin, origin, 1e-12);
    assert_vec_close(plane.z_dir, z_dir, 1e-12);
    assert_vec_close(plane.x_dir, x_dir, 1e-12);
    assert_vec_close(plane.y_dir, z_dir.cross(x_dir), 1e-12);
}

#[test]
fn plane_from_axis_with_y_normal() {
    let axis = Axis::new((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)).expect("axis");
    let x_dir = Vector::new(1.0, 0.0, 0.0);
    let plane = Plane::from_axis(axis, Some(x_dir)).expect("plane");

    assert_vec_close(plane.z_dir, Vector::new(0.0, 1.0, 0.0), 1e-12);
    assert_vec_close(plane.x_dir, x_dir, 1e-12);
    assert_right_handed_orthonormal(&plane, 1e-12);
}

#[test]
fn plane_from_axis_without_x_dir() {
    let axis = Axis::new((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).expect("axis");
    let plane = Plane::from_axis(axis, None::<Vector>).expect("plane");

    assert_vec_close(plane.z_dir, Vector::new(1.0, 0.0, 0.0), 1e-12);
    assert_places(plane.x_dir.length(), 1.0, 12);
    assert_places(plane.y_dir.length(), 1.0, 12);
    assert!(plane.z_dir.cross(plane.x_dir).dot(plane.y_dir) > 0.99);
}

#[test]
fn plane_from_axis_invalid_x_dir() {
    let axis = Axis::new((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)).expect("axis");
    assert!(Plane::from_axis(axis, Some((0.0, 0.0, 0.0))).is_err());
    assert!(Plane::from_axis(axis, Some((0.0, 0.0, 2.0))).is_err());
}

#[test]
fn plane_not_left_handed() {
    // Pass Ax3Data with flipped Z; Plane always produces a right-handed orthonormal frame.
    let lh_ax3 = Ax3Data {
        origin: [0.0, 0.0, 0.0],
        x_dir: [1.0, 0.0, 0.0],
        z_dir: [0.0, 0.0, -1.0],
    };
    let p = Plane::from_ax3_data(lh_ax3).expect("from_ax3_data enforces right-handed");
    assert_right_handed_orthonormal(&p, 1e-12);
    assert_vec_close(p.z_dir, (0.0, 0.0, -1.0), 1e-12);
    assert_vec_close(p.x_dir, (1.0, 0.0, 0.0), 1e-12);
    assert_vec_close(p.y_dir, (0.0, -1.0, 0.0), 1e-12);
}

#[test]
fn plane_set_origin() {
    let mut p = Plane::new((1.0, 2.0, 3.0), Some((4.0, 5.0, 6.0)), (7.0, 8.0, 9.0)).expect("plane");
    let p0 = p;
    p.set_origin((10.0, 11.0, 12.0)).expect("set_origin");
    assert_vec_close(p.origin, (10.0, 11.0, 12.0), 1e-6);
    assert_vec_close(p.z_dir, p0.z_dir, 1e-6);
    assert_vec_close(p.x_dir, p0.x_dir, 1e-6);
}

#[test]
fn plane_set_x_dir() {
    let mut p = Plane::XY.offset(-1.0);
    let p0 = p;
    p.set_x_dir((1.0, 2.0, 0.0)).expect("set_x_dir");
    assert_vec_close(
        p.x_dir,
        Vector::new(1.0, 2.0, 0.0).try_normalized().expect("norm"),
        1e-6,
    );
    assert_vec_close(p.origin, p0.origin, 1e-6);
    assert_vec_close(p.z_dir, p0.z_dir, 1e-6);
    assert_right_handed_orthonormal(&p, 1e-12);
}

#[test]
fn plane_set_y_dir() {
    let mut p = Plane::XY.offset(-1.0);
    let p0 = p;
    p.set_y_dir((-2.0, 1.0, 0.0)).expect("set_y_dir");
    assert_vec_close(
        p.y_dir,
        Vector::new(-2.0, 1.0, 0.0).try_normalized().expect("norm"),
        1e-6,
    );
    assert_vec_close(p.origin, p0.origin, 1e-6);
    assert_vec_close(p.z_dir, p0.z_dir, 1e-6);
    assert_right_handed_orthonormal(&p, 1e-12);
}

#[test]
fn plane_neg() {
    let p = Plane::new(
        (1.0, 2.0, 3.0),
        Some(Vector::new(1.0, 2.0, 3.0).try_normalized().expect("x")),
        Vector::new(4.0, 5.0, 6.0).try_normalized().expect("z"),
    )
    .expect("plane");
    let p2 = -p;
    assert_vec_close(p2.origin, p.origin, 1e-6);
    assert_vec_close(p2.x_dir, p.x_dir, 1e-6);
    assert_vec_close(p2.z_dir, -p.z_dir, 1e-6);
    assert_vec_close(
        p2.y_dir,
        (-p.z_dir).cross(p.x_dir).try_normalized().expect("y"),
        1e-6,
    );
    let p3 = p.reverse();
    assert_vec_close(p3.origin, p.origin, 1e-6);
    assert_vec_close(p3.x_dir, p.x_dir, 1e-6);
    assert_vec_close(p3.z_dir, -p.z_dir, 1e-6);
    assert_vec_close(
        p3.y_dir,
        (-p.z_dir).cross(p.x_dir).try_normalized().expect("y"),
        1e-6,
    );
}

#[test]
fn plane_mul_location() {
    let p = Plane::new((1.0, 2.0, 3.0), Some((1.0, 0.0, 0.0)), (0.0, 0.0, 1.0)).expect("plane");

    let l_z =
        Location::from_position_and_orientation((1.0, 2.0, -1.0), (0.0, 0.0, 45.0), Intrinsic::XYZ);
    let p2 = p.moved_plane(l_z);
    assert_vec_close(p2.origin, (2.0, 4.0, 2.0), 1e-6);
    assert_vec_close(p2.x_dir, (FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0), 1e-6);
    assert_vec_close(p2.y_dir, (-FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0), 1e-6);
    assert_vec_close(p2.z_dir, (0.0, 0.0, 1.0), 1e-6);

    let l_y =
        Location::from_position_and_orientation((1.0, 2.0, -1.0), (0.0, 45.0, 0.0), Intrinsic::XYZ);
    let p3 = p.moved_plane(l_y);
    assert_vec_close(p3.origin, (2.0, 4.0, 2.0), 1e-6);
    assert_vec_close(p3.x_dir, (FRAC_1_SQRT_2, 0.0, -FRAC_1_SQRT_2), 1e-6);
    assert_vec_close(p3.y_dir, (0.0, 1.0, 0.0), 1e-6);
    assert_vec_close(p3.z_dir, (FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2), 1e-6);

    let l_x =
        Location::from_position_and_orientation((1.0, 2.0, -1.0), (45.0, 0.0, 0.0), Intrinsic::XYZ);
    let p4 = p.moved_plane(l_x);
    assert_vec_close(p4.origin, (2.0, 4.0, 2.0), 1e-6);
    assert_vec_close(p4.x_dir, (1.0, 0.0, 0.0), 1e-6);
    assert_vec_close(p4.y_dir, (0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2), 1e-6);
    assert_vec_close(p4.z_dir, (0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2), 1e-6);
}

#[test]
fn plane_mul_locations_and_planes() {
    let p = Plane::XY;
    let l1 = Pos::new(1.0, 2.0, 3.0).to_location();
    let l2 = Pos::new(4.0, 5.0, 6.0).to_location();
    assert_eq!(vec![p * l1, p * l2], vec![l1, l2]);

    let p1 = Plane::XZ.offset(1.0);
    let p2 = Plane::ZY.offset(-2.0);
    assert_eq!(p * p1, p * p1.location());
    assert_eq!(p * p2, p * p2.location());
    assert_eq!(p1.location() * p.location(), p1.location());
    assert_eq!(p2.location() * p.location(), p2.location());
}

#[test]
fn plane_mul_shape() {
    let p = Plane::XY.offset(2.0);
    let b1 = Solid::make_box_on_plane(1.0, 2.0, 3.0, p).expect("box on plane");
    let b2 = Solid::make_box(1.0, 2.0, 3.0)
        .expect("box")
        .as_shape()
        .translated((0.0, 0.0, 2.0))
        .expect("translated");
    let bb1 = b1.as_shape().bounding_box().expect("bb1");
    let bb2 = b2.bounding_box().expect("bb2");
    assert_bbox_close(&bb1, bb2.min(), bb2.max(), DEFAULT_TOL);
}

#[test]
fn plane_to_local_coords_box() {
    let p = Plane::new((0.0, 0.0, 0.0), Some((1.0, 0.0, 0.0)), (0.0, 1.0, 0.0)).expect("plane");
    let box_shape = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let local_box = box_shape
        .as_shape()
        .transformed(&p.forward_transform())
        .expect("local box");
    let target_vertices = [
        (0.0, -1.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, -1.0, 1.0),
        (0.0, 0.0, 1.0),
        (1.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, -1.0, 1.0),
        (1.0, 0.0, 1.0),
    ];
    let verts = local_box.vertices();
    assert_eq!(verts.len(), 8);
    for target in target_vertices {
        let found = verts
            .iter()
            .any(|v| (v.to_vector() - Vector::from(target)).length() < 1e-7);
        assert!(found, "expected local box vertex {target:?} not found");
    }
}

#[test]
fn plane_localize_vertex() {
    let v_x = 0.37;
    let v_y = 0.61;
    let v_z = 0.83;
    let vertex = Vertex::new(v_x, v_y, v_z).expect("vertex");
    assert_vec_close(
        Plane::YZ.to_local_coords(vertex.to_vector()),
        (v_y, v_z, v_x),
        DEFAULT_TOL,
    );
}

#[test]
fn plane_localize_bound_box() {
    let bx = Solid::make_box(1.0, 2.0, 3.0).expect("box");
    let bx_bb = bx.as_shape().bounding_box().expect("bb");
    let planes = [
        Plane::XZ,
        Plane::new((1.0, 2.0, 3.0), Some((1.0, 1.0, 0.0)), (1.0, -1.0, 1.0)).expect("tilted"),
    ];
    for plane in planes {
        let local = plane.to_local_bbox(bx_bb);
        let expected = bx
            .as_shape()
            .transformed(&plane.forward_transform())
            .expect("transformed")
            .bounding_box()
            .expect("expected bb");
        assert_bbox_close(&local, expected.min(), expected.max(), DEFAULT_TOL);
        assert!(plane.to_local_bbox(BoundBox::empty()).is_empty());
    }
}

#[test]
fn plane_display_repr() {
    let p = Plane::new((1.0, 2.0, 3.0), Some((4.0, 5.0, 6.0)), (7.0, 8.0, 9.0)).expect("plane");
    assert_vec_close(p.origin, (1.0, 2.0, 3.0), 1e-6);
    assert_vec_close(p.x_dir, (-0.76, -0.06, 0.64), 0.01);
    assert_vec_close(p.z_dir, (0.50, 0.57, 0.65), 0.01);
    assert_eq!(
        format!("{}", Plane::XY),
        "Plane: (origin=(0, 0, 0), x_dir=(1, 0, 0), z_dir=(0, 0, 1))"
    );
}

#[test]
fn plane_shift_origin_axis() {
    let cyl = BuildPart::build(|p| {
        p.add_object(&CylinderObj::new(1.0, 2.0).with_align(Align::Min))?;
        Ok(())
    })
    .expect("cyl part");
    let top = cyl
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .expect("top face")
        .clone();
    let pln = top
        .geom_plane()
        .expect("top plane")
        .shift_origin(Axis::Z)
        .expect("shift to Z axis");

    let part = BuildPart::build(|p| {
        insert(
            p,
            &[cyl.as_shape().clone()],
            InsertRotation::None,
            true,
            Mode::Add,
        )?;
        p.with_sketch_on(pln, |s| {
            s.with_locations(vec![Location::from_position((1.0, 1.0, 0.0))], |s| {
                s.add_object(&CircleObj::new(0.5))?;
                Ok(())
            })
        })?;
        extrude(
            Some(p),
            None,
            &ExtrudeParams::amount(-2.0).with_mode(Mode::Subtract),
        )?;
        Ok(())
    })
    .expect("drilled cyl");

    assert_volume_close(part.as_shape(), PI * (1.0 - 0.25) * 2.0, DEFAULT_TOL);
}

#[test]
fn plane_shift_origin_vertex() {
    let bx = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(1.0, 1.0, 1.0).with_align(Align::Min))?;
        Ok(())
    })
    .expect("unit box");
    let front = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::X, false)
        .last_or_err()
        .expect("front face")
        .clone();
    let mut z_groups = front.as_shape().vertices().group_by_axis(Axis::Z, 5);
    z_groups.sort_groups_by_key();
    let corner = z_groups
        .last()
        .expect("top z group")
        .sort_by_axis(Axis::Y, false)
        .last_or_err()
        .expect("corner vertex")
        .to_vector();
    let pln = front
        .geom_plane()
        .expect("front plane")
        .shift_origin(corner)
        .expect("shift to vertex");

    let part = BuildPart::build(|p| {
        insert(
            p,
            &[bx.as_shape().clone()],
            InsertRotation::None,
            true,
            Mode::Add,
        )?;
        p.with_sketch_on(pln, |s| {
            s.with_locations(vec![Location::from_position((-0.5, 0.5, 0.0))], |s| {
                s.add_object(&CircleObj::new(0.5))?;
                Ok(())
            })
        })?;
        extrude(
            Some(p),
            None,
            &ExtrudeParams::amount(-1.0).with_mode(Mode::Subtract),
        )?;
        Ok(())
    })
    .expect("cut box");

    assert_volume_close(part.as_shape(), 1.0 - PI * 0.25, DEFAULT_TOL);
}

#[test]
fn plane_shift_origin_vector() {
    let mut filleted_vol = 0.0;
    let part = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(4.0, 4.0, 2.0))?;
        let z_edges: Vec<Shape> = p
            .edges(Select::All)?
            .filter_by_axis(Axis::Z, 1.0)
            .into_vec()
            .into_iter()
            .map(Shape::from)
            .collect();
        let filleted = fillet(p, &z_edges, 0.5)?;
        filleted_vol = filleted.as_shape().volume();

        let top = p
            .faces(Select::All)?
            .sort_by_axis(Axis::Z, false)
            .last_or_err()?
            .clone();
        let mut x_groups = top
            .as_shape()
            .edges()
            .filter_by_geom_type(GeomType::Circle)
            .group_by_axis(Axis::X, 5);
        x_groups.sort_groups_by_key();
        let ref_pt = x_groups
            .last()
            .expect("max x group")
            .sort_by_axis(Axis::Y, false)
            .first_or_err()?
            .arc_center()?;

        let top_pln = top.geom_plane()?;
        let pln = Plane::new(top_pln.origin, Some((0.0, 1.0, 0.0)), top_pln.z_dir)?
            .shift_origin(ref_pt)?;

        p.with_sketch_on(pln, |s| {
            s.with_locations(vec![Location::from_position((0.5, 0.5, 0.0))], |s| {
                s.add_object(&RectangleObj::new(2.0, 2.0).with_align((Align::Min, Align::Min)))?;
                Ok(())
            })
        })?;
        extrude(
            Some(p),
            None,
            &ExtrudeParams::amount(-1.0).with_mode(Mode::Subtract),
        )?;
        Ok(())
    })
    .expect("plane_shift_origin_vector failed");
    assert_volume_close(part.as_shape(), filleted_vol - 4.0, DEFAULT_TOL);
}

#[test]
fn plane_shift_origin_local_tuple() {
    let plane =
        Plane::new((10.0, 20.0, 30.0), Some((0.0, 1.0, 0.0)), (1.0, 0.0, 0.0)).expect("plane");
    for (point, expected) in [
        ((0.0, 0.0), (10.0, 20.0, 30.0)),
        ((1.0, 2.0), (10.0, 21.0, 32.0)),
        ((-2.0, 3.0), (10.0, 18.0, 33.0)),
    ] {
        let shifted = plane.shift_origin(point).expect("shift");
        assert_vec_close(shifted.origin, expected, 1e-12);
        assert_eq!(shifted.x_dir, plane.x_dir);
        assert_eq!(shifted.z_dir, plane.z_dir);
    }
    assert_vec_close(plane.origin, (10.0, 20.0, 30.0), 1e-12);
}

#[test]
fn plane_shift_origin_local_tuple_isometric() {
    let plane = Plane::isometric().offset(10.0);
    let shifted = plane.shift_origin((1.0, 2.0)).expect("shift");
    assert_vec_close(
        shifted.origin,
        plane.origin + plane.x_dir + plane.y_dir * 2.0,
        1e-12,
    );
    assert_eq!(shifted.x_dir, plane.x_dir);
    assert_eq!(shifted.z_dir, plane.z_dir);
}

#[test]
fn plane_shift_origin_global_points_and_errors() {
    let plane =
        Plane::new((10.0, 20.0, 30.0), Some((0.0, 1.0, 0.0)), (1.0, 0.0, 0.0)).expect("plane");
    assert_vec_close(
        plane.shift_origin((10.0, 1.0, 2.0)).expect("shift").origin,
        (10.0, 1.0, 2.0),
        1e-12,
    );
    assert_vec_close(
        plane
            .shift_origin(Vector::new(10.0, 1.0, 2.0))
            .expect("shift")
            .origin,
        (10.0, 1.0, 2.0),
        1e-12,
    );
    assert!(plane.shift_origin((1.0, 2.0, 0.0)).is_err());

    // Off-plane point / vertex / parallel axis errors
    assert!(Plane::XY
        .shift_origin(Vertex::new(1.0, 1.0, 1.0).expect("v").to_vector())
        .is_err());
    assert!(Plane::XY.shift_origin((1.0, 1.0, 1.0)).is_err());
    assert!(Plane::XY
        .shift_origin(Axis::new((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)).expect("ax"))
        .is_err());
}

#[test]
fn plane_moved_and_move() {
    let original = Plane::XY;
    let moved = original.moved_plane(Location::from_position((1.0, 2.0, 3.0)));
    assert_vec_close(moved.origin, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(original.origin, (0.0, 0.0, 0.0), DEFAULT_TOL);

    let mut pln = Plane::XY;
    let loc =
        Location::from_position_and_orientation((1.0, 2.0, 3.0), (0.0, 45.0, 0.0), Intrinsic::XYZ);
    pln.move_in_place_plane(loc);
    let expected = Plane::XY.moved_plane(loc);
    assert_vec_close(pln.origin, expected.origin, DEFAULT_TOL);
    assert_vec_close(pln.x_dir, expected.x_dir, DEFAULT_TOL);
    assert_vec_close(pln.y_dir, expected.y_dir, DEFAULT_TOL);
    assert_vec_close(pln.z_dir, expected.z_dir, DEFAULT_TOL);

    let mut pln2 = Plane::XY;
    let target = Plane::XZ.offset(1.0);
    pln2.move_in_place_plane(target);
    assert!(pln2.approx_eq(Plane::XY.moved_plane(target), 1e-12));
}

#[test]
fn plane_rotated_and_own_axes() {
    let rotated = Plane::XY
        .offset(2.0)
        .rotated((45.0, 0.0, 0.0), Intrinsic::XYZ);
    assert_vec_close(rotated.x_dir, (1.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(
        rotated.z_dir,
        (0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        DEFAULT_TOL,
    );
    assert_vec_close(rotated.origin, (0.0, 0.0, 2.0), DEFAULT_TOL);

    // Issue #1166: rotated about the plane's own axes
    let turned = Plane::XZ.rotated((0.0, 0.0, 90.0), Intrinsic::XYZ);
    assert_vec_close(turned.z_dir, Plane::XZ.z_dir, DEFAULT_TOL);
    assert_vec_close(turned.x_dir, (0.0, 0.0, 1.0), DEFAULT_TOL);
    assert_vec_close(turned.y_dir, (-1.0, 0.0, 0.0), DEFAULT_TOL);

    let tipped = Plane::YZ.rotated((90.0, 0.0, 0.0), Intrinsic::XYZ);
    assert_vec_close(tipped.x_dir, Plane::YZ.x_dir, DEFAULT_TOL);
    assert_vec_close(tipped.z_dir, (0.0, 0.0, -1.0), DEFAULT_TOL);

    let elsewhere = Plane::XZ
        .offset(5.0)
        .rotated((0.0, 0.0, 90.0), Intrinsic::XYZ);
    assert_vec_close(elsewhere.origin, Plane::XZ.offset(5.0).origin, DEFAULT_TOL);
    assert_vec_close(elsewhere.x_dir, (0.0, 0.0, 1.0), DEFAULT_TOL);

    assert!(Plane::XZ
        .rotated((0.0, 0.0, 90.0), Intrinsic::ZYX)
        .approx_eq(Plane::XZ.rotated((90.0, 0.0, 0.0), Intrinsic::XYZ), 1e-12));

    for ordering in [
        RotationOrder::Intrinsic(Intrinsic::XYZ),
        RotationOrder::Extrinsic(Extrinsic::XYZ),
        RotationOrder::Intrinsic(Intrinsic::ZYX),
    ] {
        let lhs = Plane::YZ.rotated((30.0, 20.0, 10.0), ordering);
        let rot = Rotation::from_euler_order((30.0, 20.0, 10.0), ordering).to_location();
        let rhs = Plane::from_location(Plane::YZ.location() * rot);
        assert!(lhs.approx_eq(rhs, 1e-12), "mismatch for {ordering:?}");
    }
}

#[test]
fn plane_invalid_equal_not_equal_and_set() {
    assert!(Plane::new((0.0, 0.0, 0.0), Some((0.0, 0.0, 0.0)), (0.0, 1.0, 1.0)).is_err());
    assert!(Plane::new((0.0, 0.0, 0.0), Some((1.0, 0.0, 0.0)), (0.0, 0.0, 0.0)).is_err());

    assert_eq!(
        Plane::new((0.0, 0.0, 0.0), Some((1.0, 0.0, 0.0)), (0.0, 0.0, 1.0)).unwrap(),
        Plane::new((0.0, 0.0, 0.0), Some((1.0, 0.0, 0.0)), (0.0, 0.0, 1.0)).unwrap()
    );
    assert_ne!(
        Plane::XY,
        Plane::new((0.0, 0.0, 1.0), Some((1.0, 0.0, 0.0)), (0.0, 0.0, 1.0)).unwrap()
    );
    assert_ne!(
        Plane::XY,
        Plane::new((0.0, 0.0, 0.0), Some((1.0, 1.0, 0.0)), (0.0, 0.0, 1.0)).unwrap()
    );
    assert_ne!(
        Plane::XY,
        Plane::new((0.0, 0.0, 0.0), Some((1.0, 0.0, 0.0)), (0.0, 1.0, 1.0)).unwrap()
    );

    let plane = Plane::new((0.0, 1.0, 2.0), Some((1.0, 1.0, 0.0)), (0.0, 0.0, 1.0)).unwrap();
    let equal_plane = Plane::new(
        (plane.origin.x + 1e-7, plane.origin.y, plane.origin.z),
        Some((plane.x_dir.x + 1e-7, plane.x_dir.y, plane.x_dir.z)),
        (plane.z_dir.x + 1e-7, plane.z_dir.y, plane.z_dir.z),
    )
    .unwrap();
    let mut set = HashSet::new();
    set.insert(plane.geom_key());
    set.insert(equal_plane.geom_key());
    assert_eq!(set.len(), 1);

    let unequal_plane = Plane::new(
        (plane.origin.x + 1e-4, plane.origin.y, plane.origin.z),
        Some((plane.x_dir.x + 1e-4, plane.x_dir.y, plane.x_dir.z)),
        (plane.z_dir.x + 1e-4, plane.z_dir.y, plane.z_dir.z),
    )
    .unwrap();
    set.insert(unequal_plane.geom_key());
    assert_eq!(set.len(), 2);
}

#[test]
fn plane_to_location_and_intersections() {
    let loc = Plane::new((1.0, 2.0, 3.0), Some((0.0, 1.0, 0.0)), (0.0, 0.0, 1.0))
        .unwrap()
        .location();
    assert_vec_close(loc.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(loc.orientation(), (0.0, 0.0, 90.0), DEFAULT_TOL);

    // Axis intersection
    match Plane::XY.intersect_axis(Axis::new((1.0, 2.0, 3.0), (0.0, 0.0, -1.0)).unwrap()) {
        Some(GeomIntersection::Point(pt)) => assert_vec_close(pt, (1.0, 2.0, 0.0), DEFAULT_TOL),
        other => panic!("expected Point, got {other:?}"),
    }
    assert!(Plane::XY
        .intersect_axis(Axis::new((1.0, 2.0, 3.0), (0.0, 1.0, 0.0)).unwrap())
        .is_none());

    // Plane-plane intersection
    assert_eq!(
        Plane::XY.intersect_plane(Plane::XZ),
        Some(GeomIntersection::Axis(Axis::X))
    );
    assert!(Plane::XY.intersect_plane(Plane::XY.offset(1.0)).is_none());

    // Non-planar face errors
    let cyl_face = Solid::make_cylinder(1.0, 4.0, 360.0)
        .expect("cyl")
        .as_shape()
        .faces()
        .filter_by_geom_type(GeomType::Cylinder)
        .first_or_err()
        .expect("cyl face")
        .clone();
    assert!(cyl_face.geom_plane().is_err());

    // Solid section by plane
    let bx = Solid::make_box_on_plane(1.0, 2.0, 3.0, Plane::XY.offset(-1.5)).expect("box");
    let section = bx
        .as_shape()
        .intersect_with_plane(&Plane::XY)
        .expect("section");
    assert_eq!(section.solids().len(), 0);
    assert_eq!(section.faces().len(), 1);
    assert_close(
        section.faces().first_or_err().unwrap().area().unwrap(),
        2.0,
        DEFAULT_TOL,
    );

    // Point and in-plane axis intersections
    assert_eq!(
        Plane::XY.intersect_point(Vector::new(1.0, 2.0, 0.0)),
        Some(GeomIntersection::Point(Vector::new(1.0, 2.0, 0.0)))
    );
    let in_plane = Axis::new((0.0, 0.0, 0.0), (1.0, 1.0, 0.0)).unwrap();
    assert_eq!(
        Plane::XY.intersect_axis(in_plane),
        Some(GeomIntersection::Axis(in_plane))
    );
    match Plane::XY.intersect_axis(Axis::new((1.0, 2.0, -1.0), (0.0, 0.0, 1.0)).unwrap()) {
        Some(GeomIntersection::Point(pt)) => assert_vec_close(pt, (1.0, 2.0, 0.0), DEFAULT_TOL),
        other => panic!("expected Point, got {other:?}"),
    }
}

#[test]
fn plane_origin_setter_and_init_with_y_dir() {
    let mut pln = Plane::XY;
    pln.set_origin((1.0, 2.0, 3.0)).expect("set_origin");
    assert_vec_close(pln.to_ax3_data().origin, (1.0, 2.0, 3.0), DEFAULT_TOL);

    let o = (1.0, 2.0, 3.0);
    let p = Plane::from_origin_x_y(o, (2.0, 0.0, 0.0), (0.0, 3.0, 0.0)).expect("from_origin_x_y");
    assert_vec_close(p.origin, o, 1e-6);
    assert_vec_close(p.x_dir, (1.0, 0.0, 0.0), 1e-6);
    assert_vec_close(p.y_dir, (0.0, 1.0, 0.0), 1e-6);
    assert_vec_close(p.z_dir, (0.0, 0.0, 1.0), 1e-6);
    assert_right_handed_orthonormal(&p, 1e-6);

    // y_dir errors
    assert!(Plane::from_origin_x_y((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)).is_err());
    assert!(Plane::from_origin_x_y((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)).is_err());
    assert!(Plane::from_origin_x_y((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)).is_err());
}

#[test]
fn plane_validation_errors() {
    assert!(Plane::new((0.0, 0.0, 0.0), None::<Vector>, (0.0, 0.0, 0.0)).is_err());
}

// ===========================================================================
// test_axis.py — TestAxis
// ===========================================================================

#[test]
fn axis_init() {
    let a1 = Axis::new((1.0, 2.0, 3.0), (0.0, 0.0, 1.0)).expect("new");
    assert_vec_close(a1.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(a1.direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let a2 = Axis::from_origin_and_direction((1.0, 2.0, 3.0), (0.0, 0.0, 1.0)).expect("from_o_d");
    assert_vec_close(a2.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(a2.direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let a3 = Axis::from_two_points((1.0, 2.0, 3.0), (1.0, 2.0, 4.0)).expect("from_two_points");
    assert_vec_close(a3.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(a3.direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let a4 = Axis::from_two_points((1.0, 2.0, 3.0), (2.0, 3.0, 3.0)).expect("diag");
    assert_vec_close(a4.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(
        a4.direction,
        Vector::new(1.0, 1.0, 0.0).try_normalized().expect("norm"),
        DEFAULT_TOL,
    );

    let edge = Edge::make_line((1.0, 2.0, 3.0), (1.0, 2.0, 4.0)).expect("line edge");
    let a5 = Axis::from_two_points(edge.start_point().unwrap(), edge.end_point().unwrap())
        .expect("axis from edge endpoints");
    assert_vec_close(a5.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    assert_vec_close(a5.direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    // Invalid axes
    assert!(Axis::new((1.0, 2.0, 3.0), (0.0, 0.0, 0.0)).is_err());
    assert!(Axis::from_two_points((1.0, 2.0, 3.0), (1.0, 2.0, 3.0)).is_err());
}

#[test]
fn axis_display_copy_location_and_located() {
    assert_eq!(
        format!("{}", Axis::Y),
        "Axis: (position=(0, 0, 0), direction=(0, 1, 0))"
    );

    let x_copy = Axis::X;
    assert_vec_close(x_copy.position, (0.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(x_copy.direction, (1.0, 0.0, 0.0), DEFAULT_TOL);

    let x_loc = Axis::X.location();
    assert_vec_close(x_loc.position, (0.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(x_loc.orientation(), (0.0, 90.0, 180.0), DEFAULT_TOL);

    let y_axis = Axis::Z.located(Location::from_position_and_orientation(
        (0.0, 0.0, 1.0),
        (-90.0, 0.0, 0.0),
        Intrinsic::XYZ,
    ));
    assert_vec_close(y_axis.position, (0.0, 0.0, 1.0), DEFAULT_TOL);
    assert_vec_close(y_axis.direction, (0.0, 1.0, 0.0), DEFAULT_TOL);

    let from_loc = Axis::from_location(Location::from_position_and_orientation(
        (1.0, 2.0, 3.0),
        (-90.0, 0.0, 0.0),
        Intrinsic::XYZ,
    ));
    assert_vec_close(from_loc.position, (1.0, 2.0, 3.0), 1e-6);
    assert_vec_close(from_loc.direction, (0.0, 1.0, 0.0), 1e-6);
}

#[test]
fn axis_predicates() {
    let ang_tol = 1e-5;
    let lin_tol = 1e-5;

    assert!(Axis::X.is_coaxial(
        Axis::new((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap(),
        ang_tol,
        lin_tol,
        false
    ));
    assert!(!Axis::X.is_coaxial(
        Axis::new((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)).unwrap(),
        ang_tol,
        lin_tol,
        false
    ));
    assert!(!Axis::X.is_coaxial(
        Axis::new((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)).unwrap(),
        ang_tol,
        lin_tol,
        false
    ));

    let opposite = Axis::new((2.0, 0.0, 0.0), (-1.0, 0.0, 0.0)).unwrap();
    assert!(!Axis::X.is_coaxial(opposite, ang_tol, lin_tol, false));
    assert!(Axis::X.is_coaxial(opposite, ang_tol, lin_tol, true));
    let beside = Axis::new((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)).unwrap();
    assert!(!Axis::X.is_coaxial(beside, ang_tol, lin_tol, true));

    assert!(Axis::X.is_normal(Axis::Y, ang_tol));
    assert!(!Axis::X.is_normal(Axis::X, ang_tol));

    assert!(Axis::X.is_opposite(
        Axis::new((1.0, 1.0, 1.0), (-1.0, 0.0, 0.0)).unwrap(),
        ang_tol
    ));
    assert!(!Axis::X.is_opposite(Axis::X, ang_tol));

    assert!(Axis::X.is_parallel(
        Axis::new((1.0, 1.0, 1.0), (1.0, 0.0, 0.0)).unwrap(),
        ang_tol
    ));
    assert!(!Axis::X.is_parallel(Axis::Y, ang_tol));

    // Skew checks
    assert!(Axis::X.is_skew(
        Axis::new((0.0, 1.0, 1.0), (0.0, 0.0, 1.0)).unwrap(),
        lin_tol
    ));
    assert!(!Axis::X.is_skew(Axis::Y, lin_tol));
    assert!(!Axis::X.is_skew(Axis::X, lin_tol));
    assert!(Axis::X.is_skew(
        Axis::new((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)).unwrap(),
        lin_tol
    ));
    assert!(Axis::new((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
        .unwrap()
        .is_skew(
            Axis::new((0.0, 1.0, 0.0), (1.0, 1.0, 0.0)).unwrap(),
            lin_tol
        ));

    // Angles and reverse
    assert_close(Axis::X.angle_between(Axis::Y), 90.0, DEFAULT_TOL);
    assert_close(
        Axis::X.angle_between(Axis::new((1.0, 1.0, 1.0), (-1.0, 0.0, 0.0)).unwrap()),
        180.0,
        DEFAULT_TOL,
    );
    assert_vec_close(Axis::X.reverse().direction, (-1.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close((-Axis::X).direction, (-1.0, 0.0, 0.0), DEFAULT_TOL);
}

#[test]
fn axis_as_edge_and_intersect() {
    let edge = Edge::line_from_axis(Axis::X, 2.0).expect("line from axis");
    let seg = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).expect("unit line");
    let common = edge.as_shape().intersect(seg.as_shape()).expect("common");
    assert_close(
        common.edges().first_or_err().unwrap().length().unwrap(),
        1.0,
        DEFAULT_TOL,
    );

    let common_ax = seg
        .as_shape()
        .intersect_with_axis(&Axis::X)
        .expect("axis & line");
    assert_close(
        common_ax.edges().first_or_err().unwrap().length().unwrap(),
        1.0,
        DEFAULT_TOL,
    );

    match Axis::X.intersect_axis(Axis::new((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)).unwrap()) {
        Some(GeomIntersection::Point(pt)) => assert_vec_close(pt, (1.0, 0.0, 0.0), DEFAULT_TOL),
        other => panic!("expected Point, got {other:?}"),
    }
    assert_eq!(
        Axis::X.intersect_axis(Axis::new((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap()),
        Some(GeomIntersection::Axis(Axis::X))
    );
    assert!(Axis::X
        .intersect_axis(Axis::new((0.0, 1.0, 1.0), (0.0, 0.0, 1.0)).unwrap())
        .is_none());

    match Axis::new((1.0, 2.0, 3.0), (0.0, 0.0, 1.0))
        .unwrap()
        .intersect_plane(Plane::XY)
    {
        Some(GeomIntersection::Point(pt)) => assert_vec_close(pt, (1.0, 2.0, 0.0), DEFAULT_TOL),
        other => panic!("expected Point, got {other:?}"),
    }

    // Arc intersection with axis
    let arc = Edge::make_circle(20.0, Plane::XY, 0.0, 180.0).expect("arc");
    let ax0 = Axis::new((-20.0, 30.0, 0.0), (4.0, -3.0, 0.0)).unwrap();
    let hits = arc
        .as_shape()
        .intersect_with_axis(&ax0)
        .expect("arc intersect axis")
        .vertices()
        .sort_by_axis(Axis::X, false);
    assert_eq!(hits.len(), 2);
    assert_vec_close(hits[0].to_vector(), (-5.6, 19.2, 0.0), DEFAULT_TOL);
    assert_vec_close(hits[1].to_vector(), (20.0, 0.0, 0.0), DEFAULT_TOL);

    // Location & axis intersections
    let l = Edge::make_line((0.0, 0.0, 1.0), (0.0, 0.0, 2.0))
        .unwrap()
        .location_at(1.0, PositionMode::Parameter, FrameMethod::Corrected, None)
        .unwrap();
    match l.intersect_axis(Axis::Z) {
        Some(GeomIntersection::Location(hit_loc)) => {
            assert_vec_close(hit_loc.position, l.position, DEFAULT_TOL);
            assert_vec_close(hit_loc.orientation(), l.orientation(), DEFAULT_TOL);
        }
        other => panic!("expected Location, got {other:?}"),
    }
    assert!(Edge::make_line((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        .unwrap()
        .location_at(1.0, PositionMode::Parameter, FrameMethod::Corrected, None)
        .unwrap()
        .intersect_axis(Axis::Z)
        .is_none());
    assert!(Edge::make_line((1.0, 0.0, 1.0), (1.0, 0.0, 2.0))
        .unwrap()
        .location_at(1.0, PositionMode::Parameter, FrameMethod::Corrected, None)
        .unwrap()
        .intersect_axis(Axis::Z)
        .is_none());
}

#[test]
fn axis_equal_set_and_mutation() {
    assert_eq!(Axis::X, Axis::X);
    assert_eq!(Axis::Y, Axis::Y);
    assert_eq!(Axis::Z, Axis::Z);
    assert_ne!(Axis::X, Axis::Y);

    let a0 = Axis::new((0.0, 1.0, 2.0), (3.0, 4.0, 5.0)).unwrap();
    for i in 1..=7 {
        for j in 1..=7 {
            let a1 = Axis::new(
                (
                    a0.position.x + 10.0_f64.powi(-i),
                    a0.position.y,
                    a0.position.z,
                ),
                (
                    a0.direction.x + 10.0_f64.powi(-j),
                    a0.direction.y,
                    a0.direction.z,
                ),
            )
            .unwrap();
            let mut set = HashSet::new();
            set.insert(a0.geom_key());
            set.insert(a1.geom_key());
            if a0.geom_key() == a1.geom_key() {
                assert_eq!(set.len(), 1);
            } else {
                assert_eq!(set.len(), 2);
            }
        }
    }

    let mut axis = Axis::X;
    axis.position = Vector::new(1.0, 2.0, 3.0);
    assert_vec_close(axis.position, (1.0, 2.0, 3.0), DEFAULT_TOL);
    axis.position += Vector::new(1.0, 2.0, 3.0);
    assert_vec_close(axis.position, (2.0, 4.0, 6.0), DEFAULT_TOL);

    axis.direction = Vector::new(1.0, 2.0, 3.0).try_normalized().unwrap();
    let expected = (Vector::new(1.0, 2.0, 3.0).try_normalized().unwrap()
        + Vector::new(5.0, 3.0, 1.0))
    .try_normalized()
    .unwrap();
    axis.direction = (axis.direction + Vector::new(5.0, 3.0, 1.0))
        .try_normalized()
        .unwrap();
    assert_vec_close(axis.direction, expected, DEFAULT_TOL);
}

// ===========================================================================
// test_align.py — Align / to_align_offset
// ===========================================================================

#[test]
fn align_all_combinations() {
    let x_cases = [
        (Align::Max, -0.5),
        (Align::Center, 0.25),
        (Align::Min, 1.0),
        (Align::None, 0.0),
    ];
    let y_cases = [
        (Align::Max, -1.0),
        (Align::Center, 0.25),
        (Align::Min, 1.5),
        (Align::None, 0.0),
    ];
    let z_cases = [
        (Align::Max, -1.0),
        (Align::Center, -0.75),
        (Align::Min, -0.5),
        (Align::None, 0.0),
    ];

    for (x_align, x_expect) in x_cases {
        for (y_align, y_expect) in y_cases {
            for (z_align, z_expect) in z_cases {
                let offset = to_align_offset(
                    (-1.0, -1.5, 0.5),
                    (0.5, 1.0, 1.0),
                    (x_align, y_align, z_align),
                    None,
                );
                assert_close(offset.x, x_expect, 1e-12);
                assert_close(offset.y, y_expect, 1e-12);
                assert_close(offset.z, z_expect, 1e-12);
            }
        }
    }
}

#[test]
fn align_single_and_center() {
    let min_point = (-1.0, -1.5, 0.5);
    let max_point = (0.5, 1.0, 1.0);
    for alignment in [Align::Min, Align::Center, Align::Max, Align::None] {
        let expected = to_align_offset(
            min_point,
            max_point,
            (alignment, alignment, alignment),
            None,
        );
        let actual = to_align_offset(min_point, max_point, alignment, None);
        assert_eq!(actual, expected);
    }

    let center = Vector::new(4.0, 2.0, 6.0);
    let offset = to_align_offset(min_point, max_point, Align::Center, Some(center));
    assert_eq!(offset, -center);
}
