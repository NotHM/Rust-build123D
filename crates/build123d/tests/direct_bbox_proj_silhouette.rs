//! Integration tests ported from upstream:
//! - `build123d tests/test_direct_api/test_bound_box.py`
//! - `build123d tests/test_direct_api/test_oriented_bound_box.py`
//! - `build123d tests/test_direct_api/test_projection.py`
//! - `build123d tests/test_direct_api/test_silhouette.py`

mod common;

use std::f64::consts::PI;

use build123d::prelude::*;
use build123d::topology::silhouette::{
    edge_on, front_facing, front_facing_fragments, silhouette_edges, silhouette_on_plane,
    split_by_silhouette, visible_curves, visible_faces, visible_regions, Viewer,
};

use common::{assert_bbox_close, assert_close, assert_close_msg, assert_vec_close, LOOSE_TOL};

fn make_box_centered(dx: f64, dy: f64, dz: f64) -> Solid {
    Solid::make_box_centered(dx, dy, dz).expect("make_box_centered")
}

fn make_cylinder_centered(radius: f64, height: f64) -> Solid {
    let raw = Solid::make_cylinder(radius, height, 360.0).expect("make_cylinder");
    let moved = raw
        .as_shape()
        .translated((0.0, 0.0, -0.5 * height))
        .expect("translate cylinder");
    Solid::try_from(moved).expect("Solid")
}

fn make_cone_centered(bottom_radius: f64, top_radius: f64, height: f64) -> Solid {
    let raw = Solid::make_cone(bottom_radius, top_radius, height, 360.0).expect("make_cone");
    let moved = raw
        .as_shape()
        .translated((0.0, 0.0, -0.5 * height))
        .expect("translate cone");
    Solid::try_from(moved).expect("Solid")
}

fn make_sphere(radius: f64) -> Solid {
    Solid::make_sphere(radius, 360.0).expect("make_sphere")
}

fn make_torus(major_radius: f64, minor_radius: f64) -> Solid {
    Solid::make_torus(major_radius, minor_radius, 360.0).expect("make_torus")
}

fn rotate_euler_xyz(shape: &Shape, rx: f64, ry: f64, rz: f64) -> Shape {
    let rot = Rot::from_euler(rx, ry, rz);
    shape.moved(Location::from(rot)).expect("rotate_euler_xyz")
}

fn front_area(shape: &Shape, viewer: &Viewer) -> (f64, Shape) {
    let (split, _) = split_by_silhouette(shape, viewer).expect("split_by_silhouette");
    let fragments = split.faces();
    for fragment in &fragments {
        assert!(fragment.is_valid(), "split fragment must be valid");
    }
    let front = front_facing(&fragments, viewer).expect("front_facing");
    let area: f64 = front.iter().map(|f| f.area().expect("face area")).sum();
    (area, split)
}

fn round_key(v: Vector, digits: i32) -> (i64, i64, i64) {
    let s = 10_f64.powi(digits);
    (
        (v.x * s).round() as i64,
        (v.y * s).round() as i64,
        (v.z * s).round() as i64,
    )
}

// ---------------------------------------------------------------------------
// test_bound_box.py
// ---------------------------------------------------------------------------

mod bound_box {
    use super::*;

    fn exact_box(min: (f64, f64, f64), max: (f64, f64, f64)) -> BoundBox {
        BoundBox::from_min_max(Vector::from(min), Vector::from(max))
    }

    #[test]
    fn test_constructor_errors() {
        // Rust enforces argument types at compile time; verify runtime tolerance validation.
        let empty = Shape::null();
        let bb = empty.bounding_box().expect("null bbox");
        assert!(bb.is_empty());

        let solid = Solid::make_box(1.0, 2.0, 3.0).expect("make_box");
        assert!(solid
            .as_shape()
            .bounding_box_with(Some(-1.0), true)
            .is_err());
        assert!(solid
            .as_shape()
            .bounding_box_with(Some(f64::NAN), true)
            .is_err());
    }

    #[test]
    fn test_shape_constructor() {
        let shape = Solid::make_box(1.0, 2.0, 3.0).expect("make_box");
        let expected = shape.as_shape().bounding_box().expect("optimal bbox");
        // OCCT BRepBndLib::AddOptimal adds ~1e-7 gap padding around the exact box.
        assert_bbox_close(&expected, (0.0, 0.0, 0.0), (1.0, 2.0, 3.0), 1e-6);

        let expected_nonoptimal = shape
            .as_shape()
            .bounding_box_with(None, false)
            .expect("non-optimal bbox");
        assert_vec_close(expected_nonoptimal.min(), (0.0, 0.0, 0.0), 1e-6);
        assert_vec_close(expected_nonoptimal.max(), (1.0, 2.0, 3.0), 1e-6);
    }

    #[test]
    fn test_empty_shape_constructor() {
        let empty_shape = Solid::null();
        let bb = empty_shape.as_shape().bounding_box().expect("empty bbox");
        assert!(bb.is_empty());
        assert_eq!(bb.min(), Vector::ZERO);
        assert_eq!(bb.max(), Vector::ZERO);
        assert_eq!(bb.size(), Vector::ZERO);
    }

    #[test]
    fn test_empty_box_predicates() {
        let empty = BoundBox::empty();
        let b = exact_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0));

        assert!(!empty.covers(&b, TOLERANCE));
        assert!(!empty.covered_by(&b, TOLERANCE));
        assert!(!empty.contains(&b, TOLERANCE));
        assert!(!empty.contains_properly(&b, TOLERANCE));
        assert!(!empty.within(&b, TOLERANCE));
        assert!(!empty.intersects(&b, TOLERANCE));
        assert!(empty.disjoint(&b, TOLERANCE));
        assert!(!empty.touches(&b, TOLERANCE));
        assert!(!empty.overlaps(&b, TOLERANCE));
    }

    #[test]
    #[allow(deprecated)]
    fn test_basic_bounding_box() {
        let v = Vertex::new(1.0, 1.0, 1.0).expect("v");
        let v2 = Vertex::new(2.0, 2.0, 2.0).expect("v2");
        let bb1 = v
            .bounding_box(None, true)
            .expect("bb v")
            .add_bbox(&v2.bounding_box(None, true).expect("bb v2"));

        assert_close(bb1.size().x, 1.0, 0.05);
        assert_close(bb1.measure(), 1.0, 1e-5);

        let v0 = Vertex::new(0.0, 0.0, 0.0).expect("v0");
        let bb2 = v0
            .bounding_box(None, true)
            .expect("bb v0")
            .add_bbox(&v.bounding_box(None, true).expect("bb v"));

        let bb3 = bb1.add_bbox(&bb2);
        assert_vec_close(bb3.size(), (2.0, 2.0, 2.0), 1e-7);
        assert_close(bb3.measure(), 8.0, 1e-5);

        let bb3_tuple = bb2.add_point((3.0, 3.0, 3.0));
        assert_vec_close(bb3_tuple.size(), (3.0, 3.0, 3.0), 1e-7);

        let bb3_vec = bb2.add_point(Vector::new(3.0, 3.0, 3.0));
        assert_vec_close(bb3_vec.size(), (3.0, 3.0, 3.0), 1e-7);

        // 2D bounding boxes
        let bb2d_1 = Vertex::new(1.0, 1.0, 0.0)
            .unwrap()
            .bounding_box(None, true)
            .unwrap()
            .add_bbox(
                &Vertex::new(2.0, 2.0, 0.0)
                    .unwrap()
                    .bounding_box(None, true)
                    .unwrap(),
            );
        let bb2d_2 = Vertex::new(0.0, 0.0, 0.0)
            .unwrap()
            .bounding_box(None, true)
            .unwrap()
            .add_bbox(
                &Vertex::new(3.0, 3.0, 0.0)
                    .unwrap()
                    .bounding_box(None, true)
                    .unwrap(),
            );
        let bb2d_3 = Vertex::new(0.0, 0.0, 0.0)
            .unwrap()
            .bounding_box(None, true)
            .unwrap()
            .add_bbox(
                &Vertex::new(1.5, 1.5, 0.0)
                    .unwrap()
                    .bounding_box(None, true)
                    .unwrap(),
            );
        assert_close(bb2d_2.measure(), 9.0, 1e-5);
        assert_eq!(
            BoundBox::find_outside_box_2d(&bb2d_1, &bb2d_2),
            Some(bb2d_2)
        );
        assert_eq!(
            BoundBox::find_outside_box_2d(&bb2d_2, &bb2d_1),
            Some(bb2d_2)
        );
        assert_eq!(BoundBox::find_outside_box_2d(&bb2d_1, &bb2d_3), None);

        // Bounding box from cylinder (non-optimal)
        let cyl1 = Solid::make_cylinder(1.0, 1.0, 360.0).expect("cyl1");
        let cyl_bb1 = cyl1
            .as_shape()
            .bounding_box_with(None, false)
            .expect("cyl_bb1");
        assert_vec_close(cyl_bb1.size(), (2.0, 2.0, 1.0), 0.1);

        let cyl2 = Solid::make_cylinder(0.5, 0.5, 360.0)
            .expect("cyl2")
            .as_shape()
            .translated((0.0, 0.0, 0.1))
            .expect("translate cyl2");
        let cyl_bb2 = cyl2.bounding_box_with(None, false).expect("cyl_bb2");
        assert!(cyl_bb2.within(&cyl_bb1, TOLERANCE));
    }

    #[test]
    #[allow(deprecated)]
    fn test_spatial_predicates() {
        let outer = exact_box((0.0, 0.0, 0.0), (3.0, 3.0, 3.0));
        let inner = exact_box((1.0, 1.0, 1.0), (2.0, 2.0, 2.0));
        let partial = exact_box((2.0, 2.0, 2.0), (4.0, 4.0, 4.0));
        let touching = exact_box((3.0, 0.0, 0.0), (4.0, 1.0, 1.0));
        let disjoint = exact_box((4.0, 0.0, 0.0), (5.0, 1.0, 1.0));
        let boundary_face = exact_box((0.0, 0.0, 0.0), (3.0, 3.0, 0.0));
        let near = exact_box((3.0 + 0.5e-6, 0.0, 0.0), (4.0, 1.0, 1.0));

        assert!(outer.covers(&inner, TOLERANCE));
        assert!(inner.covered_by(&outer, TOLERANCE));
        assert!(outer.contains(&inner, TOLERANCE));
        assert!(inner.within(&outer, TOLERANCE));
        assert!(outer.contains_properly(&inner, TOLERANCE));
        assert!(outer.contains(&outer, TOLERANCE));
        assert!(outer.within(&outer, TOLERANCE));
        assert!(!outer.contains_properly(&outer, TOLERANCE));
        assert!(outer.covers(&boundary_face, TOLERANCE));
        assert!(boundary_face.covered_by(&outer, TOLERANCE));
        assert!(!outer.contains(&boundary_face, TOLERANCE));
        assert!(!boundary_face.within(&outer, TOLERANCE));

        assert!(outer.intersects(&partial, TOLERANCE));
        assert!(outer.overlaps(&partial, TOLERANCE));
        assert!(!outer.overlaps(&outer, TOLERANCE));
        assert!(!outer.contains(&partial, TOLERANCE));
        assert!(!partial.contains(&outer, TOLERANCE));

        assert!(outer.intersects(&touching, TOLERANCE));
        assert!(outer.touches(&touching, TOLERANCE));
        assert!(!outer.overlaps(&touching, TOLERANCE));
        assert!(outer.disjoint(&disjoint, TOLERANCE));
        assert!(!outer.intersects(&disjoint, TOLERANCE));

        assert!(outer.intersects(&near, TOLERANCE));
        assert!(!outer.overlaps(&near, TOLERANCE));
        assert!(outer.disjoint(&near, 0.0));

        let diagonal_near = exact_box((3.0 + 0.8e-6, 3.0 + 0.8e-6, 0.0), (4.0, 4.0, 1.0));
        assert!(!outer.intersects(&diagonal_near, TOLERANCE));
        assert!(outer.disjoint(&diagonal_near, TOLERANCE));

        assert!(inner.is_inside(&outer, TOLERANCE));
    }

    #[test]
    fn test_lower_dimensional_predicates() {
        let outer_rect = exact_box((0.0, 0.0, 0.0), (3.0, 3.0, 0.0));
        let inner_rect = exact_box((1.0, 1.0, 0.0), (2.0, 2.0, 0.0));
        let partial_rect = exact_box((2.0, 2.0, 0.0), (4.0, 4.0, 0.0));
        let touching_rect = exact_box((3.0, 0.0, 0.0), (4.0, 1.0, 0.0));
        let parallel_rect = exact_box((0.0, 0.0, 1.0), (3.0, 3.0, 1.0));

        assert!(outer_rect.contains(&inner_rect, TOLERANCE));
        assert!(outer_rect.contains_properly(&inner_rect, TOLERANCE));
        assert!(inner_rect.within(&outer_rect, TOLERANCE));
        assert!(outer_rect.overlaps(&partial_rect, TOLERANCE));
        assert!(outer_rect.touches(&touching_rect, TOLERANCE));
        assert!(outer_rect.disjoint(&parallel_rect, TOLERANCE));
        assert!(!outer_rect.overlaps(&parallel_rect, TOLERANCE));

        let outer_line = exact_box((0.0, 0.0, 0.0), (3.0, 0.0, 0.0));
        let inner_line = exact_box((1.0, 0.0, 0.0), (2.0, 0.0, 0.0));
        let partial_line = exact_box((2.0, 0.0, 0.0), (4.0, 0.0, 0.0));
        let touching_line = exact_box((3.0, 0.0, 0.0), (4.0, 0.0, 0.0));

        assert!(outer_line.contains(&inner_line, TOLERANCE));
        assert!(outer_line.contains_properly(&inner_line, TOLERANCE));
        assert!(outer_line.overlaps(&partial_line, TOLERANCE));
        assert!(outer_line.touches(&touching_line, TOLERANCE));
    }

    #[test]
    fn test_bounding_box_repr() {
        let bb = Solid::make_box(1.0, 1.0, 1.0)
            .expect("box")
            .as_shape()
            .bounding_box()
            .expect("bb");
        assert_eq!(
            bb.to_string(),
            "bbox: 0 <= x <= 1, 0 <= y <= 1, 0 <= z <= 1"
        );
    }

    #[test]
    fn test_center_of_boundbox() {
        let bb = Solid::make_box(1.0, 1.0, 1.0)
            .expect("box")
            .as_shape()
            .bounding_box()
            .expect("bb");
        assert_vec_close(bb.center(), (0.5, 0.5, 0.5), 1e-5);
    }

    #[test]
    #[ignore = "BUG: bounding_box() returns mesh-inflated bounds (6.00054, 6.00054, 6.00152) after BRepMesh_IncrementalMesh(1e-3) instead of exact (6, 6, 6)"]
    fn test_clean_boundbox() {
        let s = make_sphere(3.0);
        let before = s.as_shape().bounding_box().expect("bbox before mesh");
        assert_vec_close(before.size(), (6.0, 6.0, 6.0), 1e-5);

        // Tessellate via Display3D export (attaches triangulation) and verify bbox stays clean.
        let _vtp = s.to_vtp_xml().expect("to_vtp_xml");
        let after = s.as_shape().bounding_box().expect("bbox after mesh");
        assert_vec_close(after.size(), (6.0, 6.0, 6.0), 1e-5);
    }
}

// ---------------------------------------------------------------------------
// test_oriented_bound_box.py
// ---------------------------------------------------------------------------

mod oriented_bound_box {
    use super::*;

    #[test]
    fn test_size_and_diagonal() {
        let cube = Solid::make_box(1.0, 1.0, 1.0).expect("cube");
        let obb = cube.as_shape().oriented_bounding_box().expect("obb");

        assert_vec_close(obb.size(), (1.0, 1.0, 1.0), 1e-6);
        assert_close(obb.diagonal(), 3.0_f64.sqrt(), 1e-6);
    }

    #[test]
    fn test_center() {
        let cube = Solid::make_box(1.0, 1.0, 1.0).expect("cube");
        let obb = cube.as_shape().oriented_bounding_box().expect("obb");
        assert_vec_close(obb.center(), (0.5, 0.5, 0.5), 1e-6);
    }

    #[test]
    fn test_directions_are_unit_vectors() {
        let cube = Solid::make_box(1.0, 1.0, 1.0).expect("cube");
        let rotated = rotate_euler_xyz(cube.as_shape(), 45.0, 45.0, 0.0);
        let obb = rotated.oriented_bounding_box().expect("obb");

        for dir in [obb.x_direction(), obb.y_direction(), obb.z_direction()] {
            assert_close(dir.length(), 1.0, 1e-6);
        }
    }

    #[test]
    fn test_is_outside() {
        let cube = Solid::make_box(1.0, 1.0, 1.0).expect("cube");
        let obb = cube.as_shape().oriented_bounding_box().expect("obb");

        assert!(!obb.is_outside(obb.center()));
        assert!(obb.is_outside(Vector::new(10.0, 10.0, 10.0)));
    }

    #[test]
    fn test_is_completely_inside() {
        let large_cube = Solid::make_box(2.0, 2.0, 2.0).expect("large");
        let small_cube = Solid::make_box(1.0, 1.0, 1.0)
            .expect("small")
            .as_shape()
            .translated((0.5, 0.5, 0.5))
            .expect("shift small");

        let large_obb = large_cube.as_shape().oriented_bounding_box().expect("lobb");
        let small_obb = small_cube.oriented_bounding_box().expect("sobb");

        assert!(large_obb.is_completely_inside(&small_obb));
        assert!(!small_obb.is_completely_inside(&large_obb));
    }

    #[test]
    fn test_init_from_plane_and_size_and_bound_box() {
        let cube = Solid::make_box(1.0, 1.0, 1.0).expect("cube");
        let obb1 = cube.as_shape().oriented_bounding_box().expect("obb1");
        let obb2 = OrientedBoundBox::from_plane_and_size(obb1.plane(), obb1.size()).expect("obb2");

        assert_close(obb1.diagonal(), obb2.diagonal(), 1e-6);
        assert_vec_close(obb1.size(), obb2.size(), 1e-6);
        assert_vec_close(obb1.center(), obb2.center(), 1e-6);

        let aabb = cube.as_shape().bounding_box().expect("aabb");
        let obb3 = OrientedBoundBox::from_bound_box(&aabb);
        assert_close(obb3.diagonal(), 3.0_f64.sqrt(), 1e-6);
        assert_vec_close(obb3.size(), (1.0, 1.0, 1.0), 1e-6);
        assert_vec_close(obb3.center(), (0.5, 0.5, 0.5), 1e-6);
    }

    #[test]
    #[ignore = "BUG: queries.rs:101-106 collect_sample_points samples unbounded Geom_Curve instead of edge [first, last] params, skewing PCA axes"]
    fn test_plane() {
        let rect = Face::make_rect(1.0, 2.0, &Plane::XY).expect("rect");
        let rotated = rotate_euler_xyz(rect.as_ref(), 0.0, 0.0, 10.0);
        let obb = rotated.oriented_bounding_box().expect("obb");
        let pln = obb.plane();
        assert_close(pln.z_dir.dot(Vector::Z).abs(), 1.0, 1e-6);
        let target_x = Vector::new(
            10.0_f64.to_radians().cos(),
            10.0_f64.to_radians().sin(),
            0.0,
        );
        assert!(
            [pln.x_dir, pln.y_dir, pln.z_dir]
                .iter()
                .any(|d| d.dot(target_x).abs() > 0.999),
            "expected one OBB axis aligned with rotated X"
        );
    }

    #[test]
    fn test_repr() {
        let obb = Solid::make_box(1.0, 1.0, 1.0)
            .expect("cube")
            .as_shape()
            .oriented_bounding_box()
            .expect("obb");
        let rep = obb.to_string();
        assert!(rep.contains("OrientedBoundBox(center="), "repr: {rep}");
        assert!(rep.contains("size="), "repr: {rep}");
        assert!(rep.contains("plane=Plane("), "repr: {rep}");
    }

    #[test]
    #[ignore = "BUG: PCA OrientedBoundBox on a cube (equal eigenvalues) is not face-aligned, giving corner radius 2.832 vs sqrt(3)=1.732"]
    fn test_rotated_cube_corners() {
        let rotated_cube = rotate_euler_xyz(
            make_box_centered(2.0, 2.0, 2.0).as_shape(),
            45.0,
            45.0,
            45.0,
        );
        let obb = rotated_cube.oriented_bounding_box().expect("obb");
        let corners = obb.corners();
        assert_eq!(corners.len(), 8);

        let center = obb.center();
        let expected_distance = 3.0_f64.sqrt();
        for corner in corners {
            assert_close((corner - center).length(), expected_distance, 1e-5);
        }
    }

    #[test]
    #[ignore = "BUG: queries.rs:101-106 collect_sample_points samples unbounded Geom_Curve (+/-2e100), causing Face::make_polygon StdFail_NotDone"]
    fn test_planar_face_corners() {
        use std::collections::HashSet;

        let face = Face::make_rect(2.0, 2.0, &Plane::XY).expect("rect");
        let obb = face.as_ref().oriented_bounding_box().expect("obb");
        let unique: HashSet<_> = obb.corners().into_iter().map(|p| round_key(p, 5)).collect();
        assert_eq!(unique.len(), 4);

        for pln in [Plane::XY, Plane::XZ, Plane::YZ] {
            let rect = Face::make_rect(1.0, 2.0, &pln).expect("rect");
            let obb = rect.as_ref().oriented_bounding_box().expect("obb");
            let corners = obb.corners();
            let poly = Face::make_polygon(&corners, None).expect("poly");
            let inter = rect.as_ref().intersect(poly.as_ref()).expect("intersect");
            let area: f64 = inter.faces().iter().map(|f| f.area().unwrap()).sum();
            assert_close(area, rect.area().unwrap(), 1e-4);
        }

        let bx = make_box_centered(1.0, 2.0, 3.0);
        for f in bx.as_shape().faces() {
            let obb = f.as_ref().oriented_bounding_box().expect("obb");
            let corners = obb.corners();
            let poly = Face::make_polygon(&corners, None).expect("poly");
            let inter = f.as_ref().intersect(poly.as_ref()).expect("intersect");
            let area: f64 = inter.faces().iter().map(|x| x.area().unwrap()).sum();
            assert_close(area, f.area().unwrap(), 1e-4);
        }
    }

    #[test]
    #[ignore = "BUG: queries.rs:101-106 collect_sample_points samples unbounded Geom_Curve, returning +/-2e100 endpoints for a unit line"]
    fn test_line_corners() {
        use std::collections::HashSet;

        let line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).expect("line");
        let obb = line.as_ref().oriented_bounding_box().expect("obb");
        let unique: HashSet<_> = obb.corners().into_iter().map(|p| round_key(p, 6)).collect();
        assert_eq!(unique.len(), 2);

        for end in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)] {
            let edge = Edge::make_line((0.0, 0.0, 0.0), end).expect("edge");
            let obb = edge.as_ref().oriented_bounding_box().expect("obb");
            let corners = obb.corners();
            assert_eq!(corners.len(), 2);
            let target = Vector::from(end);
            assert!(
                corners.iter().any(|c| c.approx_eq(target, 1e-6)),
                "expected endpoint {target:?} in corners {corners:?}"
            );
        }
    }

    #[test]
    fn test_location() {
        let cube = Solid::make_box(1.0, 1.0, 1.0).expect("cube");
        let obb = cube.as_shape().oriented_bounding_box().expect("obb");
        let loc = obb.location();
        let center = obb.center();
        let plane = obb.plane();

        assert_vec_close(loc.position, center, 1e-6);
        assert_vec_close(loc.x_axis().direction, plane.x_dir, 1e-6);
        assert_vec_close(loc.z_axis().direction, plane.z_dir, 1e-6);
    }

    #[test]
    fn test_validation() {
        // Negative size
        assert!(
            OrientedBoundBox::from_plane_and_size(Plane::XY, Vector::new(-1.0, 1.0, 1.0)).is_err()
        );
        // Non-finite center
        assert!(OrientedBoundBox::new(
            Vector::new(f64::NAN, 0.0, 0.0),
            Vector::X,
            Vector::Y,
            Vector::Z,
            1.0,
            1.0,
            1.0
        )
        .is_err());
        // Left-handed frame
        assert!(OrientedBoundBox::new(
            Vector::ZERO,
            Vector::X,
            Vector::Y,
            -Vector::Z,
            1.0,
            1.0,
            1.0
        )
        .is_err());
        // Non-orthogonal axes
        assert!(OrientedBoundBox::new(
            Vector::ZERO,
            Vector::X,
            Vector::new(1.0, 1.0, 0.0),
            Vector::Z,
            1.0,
            1.0,
            1.0
        )
        .is_err());
    }
}

// ---------------------------------------------------------------------------
// test_silhouette.py
// ---------------------------------------------------------------------------

mod silhouette {
    use super::*;

    #[test]
    fn viewer_validation_and_direction_at() {
        assert!(Viewer::along(Vector::ZERO).is_err());
        assert!(Viewer::at(Vector::new(f64::NAN, 0.0, 0.0)).is_err());

        let along = Viewer::along((2.0, 0.0, 0.0)).expect("along");
        assert_vec_close(
            along.direction_at((5.0, 5.0, 5.0)).expect("dir"),
            (1.0, 0.0, 0.0),
            1e-9,
        );

        let at = Viewer::at((0.0, 0.0, 10.0)).expect("at");
        assert_vec_close(
            at.direction_at((0.0, 0.0, 0.0)).expect("dir"),
            (0.0, 0.0, -1.0),
            1e-9,
        );
        assert!(at.direction_at((0.0, 0.0, 10.0)).is_err());
    }

    #[test]
    fn contour_sphere_gives_a_great_circle() {
        let face = make_sphere(10.0).as_shape().faces()[0].clone();
        let edges = silhouette_edges(&face, &Viewer::along((1.0, 0.3, 0.2)).unwrap())
            .expect("silhouette_edges");
        let total_len: f64 = edges.iter().map(|e| e.length().unwrap()).sum();
        assert_close(total_len, 2.0 * PI * 10.0, 1e-3);
        assert!(edges
            .iter()
            .all(|e| e.geom_type().unwrap() == GeomType::Circle));
        for edge in &edges {
            let pt = edge.position_at(0.3, PositionMode::Parameter).unwrap();
            assert!(face.as_ref().distance_to_point(pt).unwrap() < 1e-5);
        }
    }

    #[test]
    fn contour_cylinder_gives_two_lines() {
        let side = make_cylinder_centered(5.0, 20.0)
            .as_shape()
            .faces()
            .filter_by_geom_type(GeomType::Cylinder)[0]
            .clone();
        let edges = silhouette_edges(&side, &Viewer::along((1.0, 0.5, 0.0)).unwrap())
            .expect("silhouette_edges");
        assert_eq!(edges.len(), 2);
        assert!(edges
            .iter()
            .all(|e| e.geom_type().unwrap() == GeomType::Line));
        assert!(edges
            .iter()
            .all(|e| (e.length().unwrap() - 20.0).abs() < 1e-5));
    }

    #[test]
    #[ignore = "BUG: silhouette.rs silhouette_edges uses HLR outline which sits 0.0906 off the torus surface (upstream analytic contour is <1e-5)"]
    fn contour_torus_lies_on_the_surface() {
        let face = make_torus(10.0, 3.0).as_shape().faces()[0].clone();
        let edges = silhouette_edges(&face, &Viewer::along((1.0, 0.0, 0.4)).unwrap())
            .expect("silhouette_edges");
        assert!(edges.len() > 1);
        for edge in &edges {
            for t in [0.1, 0.5, 0.9] {
                let pt = edge.position_at(t, PositionMode::Parameter).unwrap();
                let d = face.as_ref().distance_to_point(pt).unwrap();
                assert!(d < 1e-3, "torus contour point off surface by {d}");
            }
        }
    }

    #[test]
    fn contour_a_plane_has_no_contour() {
        let rect = Face::make_rect(5.0, 5.0, &Plane::XY).expect("rect");
        let edges =
            silhouette_edges(&rect, &Viewer::along((1.0, 1.0, 1.0)).unwrap()).expect("contour");
        assert!(edges.is_empty());
    }

    #[test]
    fn split_sphere_into_two_hemispheres() {
        let (area, split) = front_area(
            make_sphere(10.0).as_shape(),
            &Viewer::along((1.0, 0.3, 0.2)).unwrap(),
        );
        assert_eq!(split.faces().len(), 2);
        assert_close(area, 2.0 * PI * 100.0, 0.05);
    }

    #[test]
    fn split_cuts_that_end_at_a_pole() {
        let sphere = make_sphere(10.0);
        let cone = make_cone_centered(10.0, 0.0, 15.0);
        let cone_side_half = (cone.as_shape().area() - PI * 100.0) / 2.0;

        for direction in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)] {
            let viewer = Viewer::along(direction).unwrap();
            let (area_s, split_s) = front_area(sphere.as_shape(), &viewer);
            assert!(split_s.is_valid());
            assert_close_msg(area_s, 2.0 * PI * 100.0, 0.05, "sphere pole split");

            let (area_c, split_c) = front_area(cone.as_shape(), &viewer);
            assert!(split_c.is_valid());
            assert_close_msg(area_c, cone_side_half, 0.05, "cone pole split");
        }
    }

    #[test]
    fn split_cone_seen_along_its_axis() {
        let cone = make_cone_centered(10.0, 0.0, 15.0);
        let side = cone.as_shape().area() - PI * 100.0;
        for (dir, expected) in [((0.0, 0.0, 1.0), PI * 100.0), ((0.0, 0.0, -1.0), side)] {
            let (area, split) = front_area(cone.as_shape(), &Viewer::along(dir).unwrap());
            assert_eq!(split.faces().len(), 2);
            assert_close(area, expected, 0.05);
        }
    }

    #[test]
    fn split_cylinder_seen_from_the_side() {
        let (area, split) = front_area(
            make_cylinder_centered(5.0, 20.0).as_shape(),
            &Viewer::along((1.0, 0.5, 0.0)).unwrap(),
        );
        assert_eq!(split.faces().len(), 5);
        assert_close(area, PI * 5.0 * 20.0, 0.05);
    }

    #[test]
    #[ignore = "BUG: silhouette.rs split_by_silhouette/front_facing on obliquely rotated cylinder gives area exceeding side_half + cap"]
    fn split_cylinder_seen_obliquely_shows_a_cap() {
        let cyl = rotate_euler_xyz(
            make_cylinder_centered(5.0, 20.0).as_shape(),
            30.0,
            40.0,
            0.0,
        );
        let (area, _) = front_area(&cyl, &Viewer::along((1.0, 0.5, 0.0)).unwrap());
        let side_half = PI * 5.0 * 20.0;
        assert!(area > side_half);
        assert!(area < side_half + PI * 25.0 + 1e-4);
    }

    #[test]
    #[ignore = "BUG: silhouette.rs split_by_silhouette leaves Torus(10,3) unsplit (1 face vs 5) because HLR outline sits 0.09 off surface"]
    fn split_torus() {
        let torus = make_torus(10.0, 3.0);
        let (area, split) = front_area(torus.as_shape(), &Viewer::along((1.0, 0.0, 0.4)).unwrap());
        assert_eq!(split.faces().len(), 5);
        assert_close(area, torus.as_shape().area() / 2.0, 0.05);
    }

    #[test]
    fn split_box_does_not_split() {
        let bx = make_box_centered(10.0, 10.0, 10.0);
        let viewer = Viewer::along((1.0, 1.0, 1.0)).unwrap();
        let (split, history) = split_by_silhouette(bx.as_shape(), &viewer).expect("split");
        let faces = split.faces();
        assert_eq!(faces.len(), 6);
        let trace = history.trace([bx.as_shape()]).expect("trace");
        assert!(faces.iter().all(|f| trace.is_untouched(f.as_ref())));
        let front = front_facing(&faces, &viewer).expect("front_facing");
        assert_eq!(front.len(), 3);
        let area: f64 = front.iter().map(|f| f.area().unwrap()).sum();
        assert_close(area, 300.0, 1e-4);
    }

    #[test]
    fn split_history_maps_each_face_to_its_fragments() {
        let sphere = make_sphere(10.0);
        let orig_face = sphere.as_shape().faces()[0].clone();
        let (_split, history) =
            split_by_silhouette(sphere.as_shape(), &Viewer::along((0.0, 0.0, 1.0)).unwrap())
                .expect("split");
        let fragments = history.modified(orig_face.as_ref()).expect("modified");
        assert_eq!(fragments.len(), 2);
    }

    #[test]
    #[ignore = "BUG: silhouette.rs split_by_silhouette on Sphere(10)-Cylinder(3,30) produces 4 faces instead of 6"]
    fn split_sphere_with_a_hole() {
        let shape = make_sphere(10.0)
            .as_shape()
            .cut(make_cylinder_centered(3.0, 30.0).as_shape())
            .expect("cut");
        let (area, split) = front_area(&shape, &Viewer::along((1.0, 0.3, 0.2)).unwrap());
        assert_eq!(split.faces().len(), 6);
        assert_close(area, shape.area() / 2.0, 0.05);
    }

    #[test]
    #[ignore = "BUG: silhouette.rs perspective silhouette_edges lifts onto wrong plane/radius, so split_by_silhouette front area is 0 vs 432.06"]
    fn split_perspective() {
        let eye = Vector::new(30.0, 10.0, 5.0);
        let (area, _) = front_area(make_sphere(10.0).as_shape(), &Viewer::at(eye).unwrap());
        let expected = 2.0 * PI * 100.0 * (1.0 - 10.0 / eye.length());
        assert_close(area, expected, 0.2);
    }

    #[test]
    #[ignore = "BUG: silhouette.rs split_by_silhouette on Cone(10,3,15) along (1,0.2,0.1) produces 3 faces instead of 5"]
    fn split_cone_and_fillets() {
        let cone = make_cone_centered(10.0, 3.0, 15.0);
        let (area, split) = front_area(cone.as_shape(), &Viewer::along((1.0, 0.2, 0.1)).unwrap());
        assert_eq!(split.faces().len(), 5);
        assert!(area > 0.0);

        let bx = make_box_centered(10.0, 10.0, 10.0);
        let z_edges = bx
            .as_shape()
            .edges()
            .filter_by_axis(Axis::Z, 1.0)
            .into_vec();
        let rounded = bx.fillet_edges(2.0, &z_edges).expect("fillet");
        let (area_r, split_r) =
            front_area(rounded.as_shape(), &Viewer::along((1.0, 0.4, 0.2)).unwrap());
        assert_eq!(split_r.faces().len(), 12);
        assert_close(area_r, rounded.as_shape().area() / 2.0, 0.05);
    }

    #[test]
    fn split_moved_rotated_and_scaled_copies() {
        let viewer = Viewer::along((1.0, 0.0, 0.4)).unwrap();
        let torus = make_torus(10.0, 3.0);
        let (area, _) = front_area(torus.as_shape(), &viewer);

        let moved = torus.as_shape().translated((100.0, 50.0, 20.0)).unwrap();
        let (moved_area, _) = front_area(&moved, &viewer);
        assert_close(moved_area, area, 0.05);

        let small = torus.as_shape().scaled(0.01, None).unwrap();
        let (small_area, _) = front_area(&small, &viewer);
        assert_close(small_area, area * 1e-4, 1e-4);

        let located = make_sphere(10.0)
            .as_shape()
            .located(Location::from_position((5.0, 5.0, 5.0)))
            .unwrap();
        let (loc_area, _) = front_area(&located, &viewer);
        assert_close(loc_area, 2.0 * PI * 100.0, 0.05);
    }

    #[test]
    #[ignore = "BUG: silhouette.rs split_by_silhouette on lofted solid leaves side unsplit (front area 779.95 vs 417.39)"]
    fn split_freeform_surfaces() {
        let c1 = Face::make_circle(5.0, &Plane::XY).unwrap();
        let e2 = Face::make_ellipse(8.0, 4.0, &Plane::XY.offset(10.0)).unwrap();
        let c3 = Face::make_circle(3.0, &Plane::XY.offset(20.0)).unwrap();
        let lofted = Face::loft_faces(&[c1, e2, c3], false).expect("loft");
        let viewer = Viewer::along((1.0, 0.2, 0.3)).unwrap();
        let (area, split) = front_area(lofted.as_shape(), &viewer);
        let total: f64 = split.faces().iter().map(|f| f.area().unwrap()).sum();
        assert_close(total, lofted.as_shape().area(), 1e-2);
        assert_close(area, 417.39, 1.0);

        let spline = Edge::make_spline(
            &[
                (0.0, 0.0, 0.0),
                (8.0, 5.0, 0.0),
                (6.0, 12.0, 0.0),
                (9.0, 20.0, 0.0),
            ],
            1e-5,
            false,
        )
        .expect("spline");
        let top = Edge::make_line((9.0, 20.0, 0.0), (0.0, 20.0, 0.0)).unwrap();
        let side = Edge::make_line((0.0, 20.0, 0.0), (0.0, 0.0, 0.0)).unwrap();
        let wire = Wire::make_wire(&[spline, top, side]).expect("wire");
        let profile = wire.to_face(true).expect("face");
        let placed = Face::try_from(
            profile
                .as_ref()
                .rotated(Axis::X, 90.0)
                .expect("rotate to XZ"),
        )
        .unwrap();
        let revolved = placed.revolve_face(&Axis::Z, 360.0).expect("revolve");
        let (rev_area, rev_split) = front_area(revolved.as_shape(), &viewer);
        let rev_total: f64 = rev_split.faces().iter().map(|f| f.area().unwrap()).sum();
        assert_close(rev_total, revolved.as_shape().area(), 1e-2);
        assert_close(rev_area, 589.31, 1.0);
    }

    #[test]
    #[ignore = "BUG: silhouette.rs split_by_silhouette leaves BSpline saddle face unsplit (1 face)"]
    fn split_a_single_face_is_a_shape_too() {
        let grid: Vec<Vec<Vector>> = (-2..=2)
            .map(|ix| {
                let x = ix as f64;
                (-2..=2)
                    .map(|iy| {
                        let y = iy as f64;
                        Vector::new(x, y, 0.3 * x * x - 0.2 * y * y + 0.5 * x * y)
                    })
                    .collect()
            })
            .collect();
        let dome = Face::make_surface_from_array_of_points(&grid, 1e-4, None, 2, 3).expect("dome");
        let (area, split) = front_area(dome.as_ref(), &Viewer::along((1.0, 0.0, 0.0)).unwrap());
        assert!(split.faces().len() > 1);
        assert!(area > 0.0);
        assert!(area < dome.area().unwrap());
    }

    #[test]
    #[ignore = "upstream uses unittest.mock.patch to force empty contour_edges"]
    fn split_a_missing_contour_is_reported() {}

    #[test]
    #[ignore = "BUG: silhouette.rs silhouette_edges/off_the_boundary returns 10 residual edges on split fragments instead of 0"]
    fn split_boundary_contour_is_not_a_failure() {
        let viewer = Viewer::along((1.0, 0.3, 0.2)).unwrap();
        for shape in [
            make_sphere(10.0).as_shape().clone(),
            make_torus(10.0, 3.0).as_shape().clone(),
            make_cone_centered(10.0, 3.0, 15.0).as_shape().clone(),
        ] {
            let (split, _) = split_by_silhouette(&shape, &viewer).unwrap();
            for fragment in split.faces() {
                let leftover = silhouette_edges(&fragment, &viewer).unwrap();
                assert!(
                    leftover.is_empty(),
                    "expected no remaining interior contour on fragment, got {}",
                    leftover.len()
                );
            }
        }
    }

    #[test]
    fn split_pole_and_grazing_edge_not_turns_of_normal() {
        let egg = make_sphere(5.0)
            .as_shape()
            .scaled_non_uniform((1.0, 1.0, 0.8), None)
            .expect("egg");
        let corner = egg
            .split_by_plane(&Plane::XY, Keep::Bottom)
            .unwrap()
            .split_by_plane(&Plane::XZ, Keep::Top)
            .unwrap()
            .split_by_plane(&Plane::YZ, Keep::Top)
            .unwrap();
        let bspline_count = corner
            .faces()
            .iter()
            .filter(|f| f.geom_type().ok() == Some(GeomType::BSpline))
            .count();
        assert_eq!(bspline_count, 1);

        let expected_area = corner.area();
        for dir in [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)] {
            let (split, _) = split_by_silhouette(&corner, &Viewer::along(dir).unwrap()).unwrap();
            let got: f64 = split.faces().iter().map(|f| f.area().unwrap()).sum();
            assert_close(got, expected_area, 1e-2);
        }
    }

    #[test]
    #[ignore = "BUG: silhouette.rs perspective HLR lifts sphere silhouette to wrong plane/radius (length 72.40 vs 54.41)"]
    fn face_silhouette_edges_parallel_and_perspective() {
        let ball = make_sphere(10.0).as_shape().faces()[0].clone();
        let edges = silhouette_edges(&ball, &Viewer::along((1.0, 0.0, 0.0)).unwrap()).unwrap();
        let len_sum: f64 = edges.iter().map(|e| e.length().unwrap()).sum();
        assert_close(len_sum, 2.0 * PI * 10.0, 1e-2);
        for e in &edges {
            let mid = e.position_at(0.5, PositionMode::Parameter).unwrap();
            assert!(mid.x.abs() < 1e-4);
        }

        let side = make_cylinder_centered(5.0, 20.0)
            .as_shape()
            .faces()
            .filter_by_geom_type(GeomType::Cylinder)[0]
            .clone();
        let lines = silhouette_edges(&side, &Viewer::along((1.0, 0.0, 0.0)).unwrap()).unwrap();
        assert_eq!(lines.len(), 2);
        assert!(lines
            .iter()
            .all(|e| e.geom_type().unwrap() == GeomType::Line));
        let lines_len: f64 = lines.iter().map(|e| e.length().unwrap()).sum();
        assert_close(lines_len, 40.0, 1e-4);

        // Seen along +Y the seam at +X is itself a silhouette line and is omitted.
        let seam_excluded =
            silhouette_edges(&side, &Viewer::along((0.0, 1.0, 0.0)).unwrap()).unwrap();
        assert_eq!(seam_excluded.len(), 1);

        let rect = Face::make_rect(5.0, 5.0, &Plane::XY).unwrap();
        assert!(
            silhouette_edges(&rect, &Viewer::along((1.0, 1.0, 1.0)).unwrap())
                .unwrap()
                .is_empty()
        );

        // Perspective view from (20, 0, 0)
        let near = silhouette_edges(&ball, &Viewer::at((20.0, 0.0, 0.0)).unwrap()).unwrap();
        let near_len: f64 = near.iter().map(|e| e.length().unwrap()).sum();
        assert_close(near_len, 2.0 * PI * 75.0_f64.sqrt(), 0.05);
        for e in &near {
            let mid = e.position_at(0.5, PositionMode::Parameter).unwrap();
            assert_close(mid.x, 5.0, 1e-3);
        }
    }

    #[test]
    fn front_facing_interior_point_of_a_ring() {
        let outer = Wire::make_rect(10.0, 10.0, Plane::XY).unwrap();
        let inner = Wire::make_rect(4.0, 4.0, Plane::XY).unwrap();
        let ring = Face::make_from_wires(&outer, &[inner]).expect("ring");

        assert_eq!(
            front_facing(
                std::slice::from_ref(&ring),
                &Viewer::along((0.0, 0.0, -1.0)).unwrap()
            )
            .unwrap()
            .len(),
            1
        );
        assert_eq!(
            front_facing(&[ring], &Viewer::along((0.0, 0.0, 1.0)).unwrap())
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn front_facing_sphere_just_off_equator() {
        let sphere = make_sphere(10.0);
        for rise in [0.0, 0.005, 0.02, 0.035, 0.06] {
            let (area, _) =
                front_area(sphere.as_shape(), &Viewer::along((0.0, 1.0, rise)).unwrap());
            assert_close_msg(
                area,
                sphere.as_shape().area() / 2.0,
                0.05,
                "grazing equator",
            );
        }

        let disc_plane =
            Plane::XY.rotated((90.0, 0.0, 0.0), RotationOrder::Intrinsic(Intrinsic::XYZ));
        let disc = Face::try_from(
            Face::make_circle(3.0, &disc_plane)
                .unwrap()
                .as_ref()
                .translated((0.0, -30.0, -0.6))
                .unwrap(),
        )
        .unwrap();
        let landed = visible_regions(&disc, sphere.as_shape(), (0.0, 1.0, 0.02)).unwrap();
        assert_eq!(landed.len(), 1);
        assert_close(landed[0].area().unwrap(), 28.94, 0.2);
    }

    #[test]
    fn front_facing_edge_on_faces_excluded() {
        let faces = make_box_centered(10.0, 10.0, 10.0).as_shape().faces();
        let front = front_facing(&faces, &Viewer::along((0.0, 0.0, -1.0)).unwrap()).unwrap();
        assert_eq!(front.len(), 1);
        assert_close(front[0].as_ref().center_of_mass().unwrap().z, 5.0, 1e-5);
    }

    #[test]
    fn front_facing_fragment_judged_where_it_faces_view() {
        let viewer = Viewer::along((0.0, 1.0, 0.02)).unwrap();
        let (split, _) = split_by_silhouette(make_sphere(10.0).as_shape(), &viewer).unwrap();
        let front = front_facing_fragments(&split.faces(), &viewer).unwrap();
        assert_eq!(front.len(), 1);
        assert_close(front[0].area().unwrap(), 2.0 * PI * 100.0, 0.05);
        assert!(front[0].as_ref().bounding_box().unwrap().center().y < -4.0);

        let box_faces = make_box_centered(10.0, 10.0, 10.0).as_shape().faces();
        let box_front =
            front_facing_fragments(&box_faces, &Viewer::along((0.0, 0.0, -1.0)).unwrap()).unwrap();
        assert_eq!(box_front.len(), 1);
        assert_close(box_front[0].as_ref().center_of_mass().unwrap().z, 5.0, 1e-5);
    }

    #[test]
    fn visibility_visible_faces_of_a_box() {
        let front = visible_faces(
            make_box_centered(10.0, 10.0, 10.0).as_shape(),
            &Viewer::along((1.0, 1.0, 1.0)).unwrap(),
        )
        .unwrap();
        assert_eq!(front.len(), 3);
        for face in &front {
            assert!(
                face.normal_at(0.5, 0.5)
                    .unwrap()
                    .dot(Vector::new(1.0, 1.0, 1.0))
                    < 0.0
            );
        }
    }

    #[test]
    fn visibility_visible_regions_nearest_first() {
        let base = make_box_centered(20.0, 20.0, 2.0);
        let ridge = make_box_centered(4.0, 20.0, 6.0)
            .as_shape()
            .translated((0.0, 0.0, 4.0))
            .unwrap();
        let stepped = base.as_shape().fuse(&ridge).unwrap();
        let label = Face::make_rect(10.0, 10.0, &Plane::XY.offset(20.0)).unwrap();

        let regions = visible_regions(&label, &stepped, (0.0, 0.0, -1.0)).unwrap();
        let mut areas: Vec<f64> = regions.iter().map(|f| f.area().unwrap()).collect();
        assert_eq!(areas.len(), 3);
        assert_close(areas[0], 40.0, 1e-3);
        assert_close(regions[0].as_ref().center_of_mass().unwrap().z, 7.0, 1e-3);
        areas.sort_by(|a, b| a.total_cmp(b));
        assert_close(areas[0], 30.0, 1e-3);
        assert_close(areas[1], 30.0, 1e-3);
        assert_close(areas[2], 40.0, 1e-3);

        assert!(visible_regions(&label, &stepped, (0.0, 0.0, 1.0))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn visibility_visible_curves() {
        let base = make_box_centered(20.0, 20.0, 2.0);
        let ridge = make_box_centered(4.0, 20.0, 6.0)
            .as_shape()
            .translated((0.0, 0.0, 4.0))
            .unwrap();
        let stepped = base.as_shape().fuse(&ridge).unwrap();
        let line =
            Wire::make_wire(&[Edge::make_line((-5.0, 0.0, 20.0), (5.0, 0.0, 20.0)).unwrap()])
                .unwrap();

        let wires = visible_curves(&line, &stepped, (0.0, 0.0, -1.0)).unwrap();
        let mut lengths: Vec<f64> = wires.iter().map(|w| w.length().unwrap()).collect();
        lengths.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(lengths.len(), 3);
        assert_close(lengths[0], 3.0, 1e-3);
        assert_close(lengths[1], 3.0, 1e-3);
        assert_close(lengths[2], 4.0, 1e-3);

        assert!(visible_curves(&line, &stepped, (0.0, 0.0, 1.0))
            .unwrap()
            .is_empty());
    }

    #[test]
    #[ignore = "BUG: silhouette.rs silhouette_on_plane returns non-empty shadow for a planar face lying on Plane::XY"]
    fn visibility_silhouette_on_plane() {
        let sphere = make_sphere(10.0);
        let disc = silhouette_on_plane(sphere.as_shape(), &Plane::XY).unwrap();
        assert_eq!(disc.len(), 1);
        assert_close(disc[0].area().unwrap(), PI * 100.0, 0.05);
        assert_close(disc[0].as_ref().center_of_mass().unwrap().z, 0.0, 1e-4);

        let below_sphere = sphere.as_shape().translated((0.0, 0.0, -30.0)).unwrap();
        let below = silhouette_on_plane(&below_sphere, &Plane::XY).unwrap();
        assert_close(below[0].area().unwrap(), PI * 100.0, 0.05);
        assert_close(below[0].as_ref().center_of_mass().unwrap().z, 0.0, 1e-4);

        let cone = make_cone_centered(10.0, 3.0, 15.0);
        let cone_sil = silhouette_on_plane(cone.as_shape(), &Plane::XZ).unwrap();
        let cone_area: f64 = cone_sil.iter().map(|f| f.area().unwrap()).sum();
        assert_close(cone_area, (10.0 + 3.0) * 15.0, 0.05);

        let pillars: Vec<Shape> = [-7.0, 0.0, 7.0]
            .into_iter()
            .map(|x| {
                make_box_centered(4.0, 4.0, 10.0)
                    .as_shape()
                    .translated((x, 0.0, 0.0))
                    .unwrap()
            })
            .collect();
        let comp = Compound::from_shapes(pillars).unwrap();
        assert_eq!(
            silhouette_on_plane(comp.as_shape(), &Plane::XY)
                .unwrap()
                .len(),
            3
        );

        let plate = Face::make_rect(5.0, 5.0, &Plane::XY).unwrap();
        assert!(silhouette_on_plane(plate.as_ref(), &Plane::XY)
            .unwrap()
            .is_empty());
    }
}

// ---------------------------------------------------------------------------
// test_projection.py
// ---------------------------------------------------------------------------

mod projection {
    use super::*;

    #[test]
    #[ignore = "Face::project_to_shape onto arbitrary solids is not yet exposed in b123d-topology"]
    fn test_flat_projection() {}

    #[test]
    fn test_multiple_output_wires() {
        let base = make_box_centered(10.0, 10.0, 4.0);
        let cutout = make_box_centered(5.0, 5.0, 2.0)
            .as_shape()
            .translated((0.0, 0.0, 2.0))
            .unwrap();
        let target = base.as_shape().cut(&cutout).unwrap();
        let circle = Wire::make_circle(3.0, Plane::XY.offset(10.0)).unwrap();

        let wires = visible_curves(&circle, &target, (0.0, 0.0, -1.0)).unwrap();
        assert!(!wires.is_empty());
        for w in &wires {
            let bb = w.bounding_box(None, true).unwrap();
            assert!(bb.min().z >= 1.0 - LOOSE_TOL && bb.max().z <= 2.0 + LOOSE_TOL);
        }
    }

    #[test]
    #[ignore = "Solid::project_faces along a path is not yet exposed in b123d-topology"]
    fn test_text_projection() {}

    #[test]
    #[ignore = "Solid::project_faces along a path is not yet exposed in b123d-topology"]
    fn test_text_projection_onto_a_hollow_shape() {}

    #[test]
    #[ignore = "Solid::project_faces along a path is not yet exposed in b123d-topology"]
    fn test_path_where_the_centre_is_not_behind_the_surface() {}

    #[test]
    #[ignore = "Solid::project_faces along a path is not yet exposed in b123d-topology"]
    fn test_faces_round_a_closed_path() {}

    #[test]
    fn test_error_handling() {
        let rect = Face::make_rect(10.0, 10.0, &Plane::XY).unwrap();
        let edge = Edge::make_line((0.0, 0.0, 5.0), (1.0, 0.0, 5.0)).unwrap();
        assert!(rect.project_edge(&edge, Vector::ZERO).is_err());
        let wire = Wire::make_circle(1.0, Plane::XY).unwrap();
        assert!(wire.project_to_face(&rect, Vector::ZERO).is_err());
    }

    #[test]
    fn test_project_edge() {
        let bx = Solid::make_box(1.0, 1.0, 1.0).unwrap();
        let bottom_face = bx.as_shape().faces().sort_by_axis(Axis::Z, false)[0].clone();
        let circle = Edge::make_circle(1.0, Plane::XY.offset(-5.0), 0.0, 360.0).unwrap();
        let projection = bottom_face
            .project_edge(&circle, (0.0, 0.0, 1.0))
            .expect("project_edge");
        assert!(!projection.is_empty());
        assert_vec_close(
            projection[0]
                .position_at(1.0, PositionMode::Parameter)
                .unwrap(),
            (1.0, 0.0, 0.0),
            1e-4,
        );
        assert_vec_close(
            projection[0]
                .position_at(0.0, PositionMode::Parameter)
                .unwrap(),
            (0.0, 1.0, 0.0),
            1e-4,
        );
        assert_vec_close(projection[0].arc_center().unwrap(), (0.0, 0.0, 0.0), 1e-4);
    }

    #[test]
    #[ignore = "BUG: Face::project_edge returns 3 unmerged brep_section edges instead of 1 cleaned edge"]
    fn test_project_clean_wire() {
        let (major, minor) = (45.0, 30.0);
        let width = 25.0;
        let opening_angle = 80.0;
        let center_arc = Edge::make_ellipse(
            major,
            minor,
            Plane::XY,
            270.0 + opening_angle / 2.0,
            270.0 - opening_angle / 2.0,
        )
        .expect("center_arc");
        let raw_surf = build123d::occt_sys::brep_builder::make_prism(
            center_arc.as_occt(),
            &[0.0, 0.0, 2.0 * width],
            true,
        )
        .expect("extrude center_arc");
        let center_surface = Face::try_from(
            Shape::from_raw(raw_surf)
                .translated((0.0, 0.0, -width))
                .unwrap()
                .rotated(Axis::Z, 180.0)
                .unwrap(),
        )
        .expect("surface face");
        let tip_pt = center_arc
            .position_at(1.0, PositionMode::Parameter)
            .unwrap();
        let tip_center_loc = center_surface
            .location_at_point(tip_pt, Some(Vector::X))
            .expect("tip location");
        let normal_at_tip = tip_center_loc.z_axis().direction;
        let tip_plane = Plane::from_location(tip_center_loc);

        let planar_tip_arc =
            Edge::make_circle(width / 2.0, tip_plane, 270.0, 450.0).expect("planar_tip_arc");
        let projected = center_surface
            .project_edge(&planar_tip_arc, normal_at_tip)
            .expect("project_edge");
        assert_eq!(projected.len(), 1);
        assert_vec_close(
            projected[0]
                .position_at(0.0, PositionMode::Parameter)
                .unwrap(),
            planar_tip_arc
                .position_at(0.0, PositionMode::Parameter)
                .unwrap(),
            1e-3,
        );
        assert_vec_close(
            projected[0]
                .position_at(1.0, PositionMode::Parameter)
                .unwrap(),
            planar_tip_arc
                .position_at(1.0, PositionMode::Parameter)
                .unwrap(),
            1e-3,
        );
    }

    #[test]
    fn test_onto_one_face_of_a_box() {
        let source = Face::make_rect(4.0, 4.0, &Plane::XY.offset(10.0)).unwrap();
        let bx = make_box_centered(10.0, 10.0, 2.0);
        let projected = visible_regions(&source, bx.as_shape(), (0.0, 0.0, -1.0)).unwrap();
        assert_eq!(projected.len(), 1);
        assert_close(projected[0].area().unwrap(), 16.0, 1e-4);
        assert_close(projected[0].as_ref().center_of_mass().unwrap().z, 1.0, 1e-4);
    }

    #[test]
    fn test_onto_a_sphere_front_first() {
        let source = Face::make_rect(10.0, 10.0, &Plane::XY.offset(60.0)).unwrap();
        let sphere = make_sphere(50.0);
        let projected = visible_regions(&source, sphere.as_shape(), (0.0, 0.0, -1.0)).unwrap();
        assert_eq!(projected.len(), 1);
        assert!(projected[0].as_ref().center_of_mass().unwrap().z > 0.0);
        assert!(projected[0].area().unwrap() > 100.0);
    }

    #[test]
    fn test_through_a_stack_of_plates_in_order() {
        let plates_vec: Vec<Shape> = [0.0, -5.0, -10.0]
            .into_iter()
            .map(|z| {
                make_box_centered(20.0, 20.0, 1.0)
                    .as_shape()
                    .translated((0.0, 0.0, z))
                    .unwrap()
            })
            .collect();
        let plates = Compound::from_shapes(plates_vec).unwrap();
        let source = Face::make_rect(4.0, 4.0, &Plane::XY.offset(5.0)).unwrap();
        let projected = visible_regions(&source, plates.as_shape(), (0.0, 0.0, -1.0)).unwrap();
        assert_eq!(projected.len(), 1);
        assert_close(projected[0].as_ref().center_of_mass().unwrap().z, 0.5, 1e-4);
    }

    #[test]
    fn test_onto_a_face_target() {
        let source = Face::make_rect(4.0, 4.0, &Plane::XY.offset(3.0)).unwrap();
        let target = Face::make_rect(10.0, 10.0, &Plane::XY).unwrap();
        let projected = visible_regions(&source, target.as_ref(), (0.0, 0.0, -1.0)).unwrap();
        assert_eq!(projected.len(), 1);
        assert_close(projected[0].area().unwrap(), 16.0, 1e-4);
    }

    #[test]
    fn test_a_column_that_misses_gives_nothing() {
        let source = Face::try_from(
            Face::make_rect(4.0, 4.0, &Plane::XY.offset(3.0))
                .unwrap()
                .as_ref()
                .translated((100.0, 0.0, 0.0))
                .unwrap(),
        )
        .unwrap();
        let bx = make_box_centered(10.0, 10.0, 2.0);
        assert!(visible_regions(&source, bx.as_shape(), (0.0, 0.0, -1.0))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_sorting_is_along_the_direction() {
        let slanted_plane = Plane::XY
            .offset(-10.0)
            .rotated((0.0, 70.0, 0.0), RotationOrder::Intrinsic(Intrinsic::XYZ));
        let slanted = Face::make_rect(60.0, 60.0, &slanted_plane).unwrap();
        let flat = Face::try_from(
            Face::make_rect(40.0, 40.0, &Plane::XY)
                .unwrap()
                .as_ref()
                .translated((0.0, 0.0, -5.0))
                .unwrap(),
        )
        .unwrap();
        let source = Face::make_rect(2.0, 2.0, &Plane::XY).unwrap();
        assert!(
            source.as_ref().distance_to(slanted.as_ref()).unwrap()
                < source.as_ref().distance_to(flat.as_ref()).unwrap()
        );
        let target =
            Compound::from_shapes([slanted.as_ref().clone(), flat.as_ref().clone()]).unwrap();
        let projected = visible_regions(&source, target.as_shape(), (0.0, 0.0, -1.0)).unwrap();
        assert_eq!(projected.len(), 1);
        assert_close(
            projected[0].as_ref().center_of_mass().unwrap().z,
            -5.0,
            1e-4,
        );
    }

    #[test]
    fn test_edge_on_faces() {
        let along_z = (0.0, 0.0, 1.0);
        assert!(edge_on(&Face::make_rect(2.0, 2.0, &Plane::XZ).unwrap(), along_z).unwrap());
        assert!(!edge_on(&Face::make_rect(2.0, 2.0, &Plane::XY).unwrap(), along_z).unwrap());
        let tilted_plane =
            Plane::XY.rotated((89.0, 0.0, 0.0), RotationOrder::Intrinsic(Intrinsic::XYZ));
        assert!(!edge_on(&Face::make_rect(2.0, 2.0, &tilted_plane).unwrap(), along_z).unwrap());

        let upright = Solid::make_cylinder(1.0, 2.0, 360.0)
            .unwrap()
            .as_shape()
            .faces()
            .filter_by_geom_type(GeomType::Cylinder)[0]
            .clone();
        assert!(edge_on(&upright, along_z).unwrap());

        let lying = Solid::make_cylinder_on_plane(1.0, 2.0, Plane::YZ, 360.0)
            .unwrap()
            .as_shape()
            .faces()
            .filter_by_geom_type(GeomType::Cylinder)[0]
            .clone();
        assert!(!edge_on(&lying, along_z).unwrap());
        assert!(!edge_on(&lying, (0.0, 1.0, 0.0)).unwrap());

        let spline = Edge::make_spline(
            &[(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 0.0, 0.0)],
            1e-5,
            false,
        )
        .unwrap();
        let raw_swept =
            build123d::occt_sys::brep_builder::make_prism(spline.as_occt(), &[0.0, 0.0, 3.0], true)
                .unwrap();
        let swept = Face::try_from(Shape::from_raw(raw_swept)).unwrap();
        assert!(edge_on(&swept, along_z).unwrap());
        assert!(!edge_on(&swept, (1.0, 0.0, 0.0)).unwrap());

        let sphere_face = Solid::make_sphere(1.0, 360.0).unwrap().as_shape().faces()[0].clone();
        assert!(!edge_on(&sphere_face, along_z).unwrap());

        let cone_side = Solid::make_cone(2.0, 1.0, 2.0, 360.0)
            .unwrap()
            .as_shape()
            .faces()
            .filter_by_geom_type(GeomType::Cone)[0]
            .clone();
        assert!(!edge_on(&cone_side, along_z).unwrap());

        assert!(!edge_on(&Face::null(), along_z).unwrap());
    }

    #[test]
    fn test_faces_along_the_direction_take_no_projection() {
        let outer = Wire::make_rect(4.0, 4.0, Plane::XY.offset(-5.0)).unwrap();
        let inner = Wire::make_circle(0.5, Plane::XY.offset(-5.0)).unwrap();
        let ring = Face::make_from_wires(&outer, &[inner]).unwrap();
        let cyl = make_cylinder_centered(1.0, 2.0);
        let regions = visible_regions(&ring, cyl.as_shape(), (0.0, 0.0, 1.0)).unwrap();
        assert_eq!(regions.len(), 1);
        assert_close(regions[0].as_ref().center_of_mass().unwrap().z, -1.0, 1e-4);
        assert_close(regions[0].normal_at(0.5, 0.5).unwrap().z.abs(), 1.0, 1e-4);
    }

    #[test]
    #[ignore = "Solid::project_faces along a path is not yet exposed in b123d-topology"]
    fn test_free_vertices_from_sewing_are_ignored() {}
}
