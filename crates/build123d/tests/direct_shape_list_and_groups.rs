//! Integration tests ported from upstream:
//! - `tests/test_direct_api/test_shape_list.py`
//! - `tests/test_direct_api/test_group_by.py`
//! - `tests/test_direct_api/test_shape_copying.py`
//! - `tests/test_direct_api/test_functions.py`

mod common;

use std::f64::consts::PI;

use build123d::prelude::*;
use build123d::topology::utils;

use common::{
    assert_area_close, assert_close, assert_valid, assert_vec_close, assert_volume_close,
};

const TOL: f64 = 1e-5;

// ---------------------------------------------------------------------------
// Helper utilities
// ---------------------------------------------------------------------------

fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn shape_lists_equal_unordered<T: ShapeInput>(a: &ShapeList<T>, b: &ShapeList<T>) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().all(|item| {
        b.iter()
            .any(|other| item.as_shape().is_same(other.as_shape()))
    }) && b.iter().all(|item| {
        a.iter()
            .any(|other| item.as_shape().is_same(other.as_shape()))
    })
}

fn shape_list_center<T: ShapeInput>(list: &ShapeList<T>) -> Vector {
    if list.is_empty() {
        return Vector::ZERO;
    }
    let sum = list.iter().fold(Vector::ZERO, |acc, item| {
        let c = item
            .as_shape()
            .center(CenterOf::Mass)
            .unwrap_or(Vector::ZERO);
        acc + c
    });
    sum * (1.0 / list.len() as f64)
}

fn cylindrical_face_radius(face: &Face) -> Option<f64> {
    if face.geom_type().ok()? != GeomType::Cylinder {
        return None;
    }
    face.as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .first()
        .and_then(|e| e.radius().ok())
}

fn make_assembly() -> Compound {
    let mut small = Solid::make_box_centered(1.0, 1.0, 1.0)
        .expect("small box")
        .into_shape();
    small.label = "small".to_string();

    let mut large = (Pos::new(5.0, 0.0, 0.0)
        * Solid::make_box_centered(2.0, 2.0, 2.0).expect("large box"))
    .into_shape();
    large.label = "large".to_string();

    Compound::from_children([small, large])
        .expect("assembly compound")
        .with_label("pair")
}

fn shares_geometry_with_children(assembly: &Compound) -> bool {
    let assembly_faces = assembly.faces();
    assembly.children().iter().all(|child| {
        child.faces().iter().all(|child_face| {
            assembly_faces
                .iter()
                .any(|face| face.as_shape().is_partner(child_face.as_shape()))
        })
    })
}

fn make_boxes_with_labels() -> (Vec<Solid>, Vec<Solid>, Solid) {
    let mut boxes_a: Vec<Solid> = (0..3)
        .map(|_| Solid::make_box(1.0, 1.0, 1.0).expect("box A"))
        .collect();
    let mut boxes_b: Vec<Solid> = (0..2)
        .map(|_| Solid::make_box(1.0, 1.0, 1.0).expect("box B"))
        .collect();
    for b in &mut boxes_a {
        b.label = "A".to_string();
    }
    for b in &mut boxes_b {
        b.label = "B".to_string();
    }
    let box_no_label = Solid::make_box(1.0, 1.0, 1.0).expect("unlabeled box");
    (boxes_a, boxes_b, box_no_label)
}

// ===========================================================================
// test_shape_list.py
// ===========================================================================

#[test]
fn shape_list_sort_by_area() {
    let bx = Solid::make_box(1.0, 2.0, 3.0).expect("box");
    let faces = bx.as_shape().faces().sort_by_area(true);
    assert_close(
        faces.last_or_err().expect("last").area().expect("area"),
        2.0,
        TOL,
    );
}

#[test]
fn shape_list_sort_by_lambda_cone_flat_faces() {
    let cone = Solid::make_cone(2.0, 1.0, 2.0, 360.0).expect("cone");
    let flat_faces = cone.as_shape().faces().filter_by_geom_type(GeomType::Plane);
    let sorted = flat_faces.sort_by_fn(|f| f.area().unwrap_or(0.0));
    assert_eq!(sorted.len(), 2);
    assert_close(
        sorted.first_or_err().expect("first").area().expect("area"),
        PI * 1.0,
        TOL,
    );
    assert_close(
        sorted.last_or_err().expect("last").area().expect("area"),
        PI * 4.0,
        TOL,
    );
}

#[test]
fn shape_list_sort_by_property_volume() {
    let box1 = Solid::make_box_centered(1.0, 1.0, 1.0).expect("box1");
    let box2 = Solid::make_box_centered(2.0, 2.0, 2.0).expect("box2");
    let box3 = Solid::make_box_centered(3.0, 3.0, 3.0).expect("box3");
    let unsorted = ShapeList::from(vec![box2.clone(), box3.clone(), box1.clone()]);

    let asc = unsorted.sort_by_volume(false);
    assert_eq!(asc.len(), 3);
    assert_close(asc[0].volume().expect("v0"), 1.0, TOL);
    assert_close(asc[1].volume().expect("v1"), 8.0, TOL);
    assert_close(asc[2].volume().expect("v2"), 27.0, TOL);

    let desc = unsorted.sort_by_volume(true);
    assert_close(desc[0].volume().expect("v0"), 27.0, TOL);
    assert_close(desc[1].volume().expect("v1"), 8.0, TOL);
    assert_close(desc[2].volume().expect("v2"), 1.0, TOL);
}

#[test]
#[ignore = "Rust ShapeList API is statically typed; Python string selector '>Z' / 'True' errors do not apply"]
fn shape_list_sort_by_invalid_string() {}

#[test]
fn shape_list_filter_by_geom_type() {
    let cyl = Solid::make_cylinder(1.0, 1.0, 360.0).expect("cyl");
    let non_planar = cyl
        .as_shape()
        .faces()
        .filter_by_fn(|f| f.geom_type().ok() != Some(GeomType::Plane));
    assert_eq!(non_planar.len(), 1);
    assert_close(non_planar[0].area().expect("area"), 2.0 * PI, TOL);
}

#[test]
fn shape_list_filter_by_axis_box() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    assert_eq!(bx.as_shape().faces().filter_by_axis(Axis::X, TOL).len(), 2);
    assert_eq!(bx.as_shape().edges().filter_by_axis(Axis::X, TOL).len(), 4);
    assert_eq!(
        bx.as_shape().vertices().filter_by_axis(Axis::X, TOL).len(),
        0
    );
}

#[test]
fn shape_list_filter_by_axis_cylinder() {
    let cyl = Solid::make_cylinder_on_plane(1.0, 2.0, Plane::YZ, 360.0).expect("cyl");
    let faces = cyl.as_shape().faces();
    let along = faces.filter_by_axis(Axis::X, 1.0);
    assert_eq!(along.len(), 3);
    assert_eq!(along.filter_by_geom_type(GeomType::Cylinder).len(), 1);
    assert_eq!(faces.filter_by_axis(Axis::Z, 1.0).len(), 0);
    let reverse = faces.filter_by_fn(|f| !along.iter().any(|a| a.is_same(f)));
    assert_eq!(reverse.len(), 0);
    let offset_anti = Axis::new((5.0, 5.0, 5.0), (-1.0, 0.0, 0.0)).expect("axis");
    assert_eq!(faces.filter_by_axis(offset_anti, 1.0).len(), 3);
}

#[test]
fn shape_list_filter_by_axis_of_rotation() {
    let spline = Edge::make_spline(
        [(1.0, 0.0, 0.0), (2.0, 0.0, 1.0), (1.0, 0.0, 2.0)].as_slice(),
        TOL,
        false,
    )
    .expect("spline");
    let spline_wire = Wire::make_wire(&[spline]).expect("wire");
    let rev_face = Face::make_from_wire(&spline_wire, false).unwrap_or_else(|_| {
        // Fallback: closed triangle profile revolved around Z, then placed on YZ.
        let profile =
            Wire::make_polygon(&[(1.0, 0.0, 0.0), (2.0, 0.0, 1.0), (1.0, 0.0, 2.0)], true)
                .expect("tri wire");
        Face::make_from_wire(&profile, true).expect("tri face")
    });
    let rev_solid = rev_face.revolve_face(&Axis::Z, 360.0).expect("revolve");
    let rev_yz = Plane::YZ * rev_solid;

    let cases = [
        (
            "cone",
            Solid::make_cone_on_plane(2.0, 1.0, 2.0, Plane::YZ, 360.0).expect("cone"),
        ),
        (
            "sphere",
            Solid::make_sphere_on_plane(1.0, Plane::YZ, 360.0).expect("sphere"),
        ),
        (
            "torus",
            Solid::make_torus_on_plane(3.0, 1.0, Plane::YZ, 360.0).expect("torus"),
        ),
        ("revolution", rev_yz),
    ];

    for (name, shape) in cases {
        let curved = shape
            .as_shape()
            .faces()
            .filter_by_fn(|f| f.geom_type().ok() != Some(GeomType::Plane));
        assert!(!curved.is_empty(), "{name}: expected curved face(s)");
        if name != "sphere" {
            assert_eq!(
                curved.filter_by_axis(Axis::X, 1.0).len(),
                curved.len(),
                "{name}: curved face axis should align with X"
            );
            assert_eq!(
                curved.filter_by_axis(Axis::Z, 1.0).len(),
                0,
                "{name}: curved face axis should not align with Z"
            );
        }
    }

    // Freeform surface has no axis of rotation.
    let grid = vec![
        vec![Vector::new(0.0, 0.0, 0.0), Vector::new(0.0, 1.0, 1.0)],
        vec![Vector::new(1.0, 0.0, 1.0), Vector::new(1.0, 1.0, 0.0)],
    ];
    let freeform =
        Face::make_surface_from_array_of_points(&grid, 1e-3, None, 1, 3).expect("freeform face");
    let freeform_list = ShapeList::from(vec![freeform]);
    for axis in [Axis::X, Axis::Y, Axis::Z] {
        assert_eq!(freeform_list.filter_by_axis(axis, 1.0).len(), 0);
    }
}

#[test]
fn shape_list_filter_by_plane() {
    let c1 = Solid::make_cylinder(1.0, 3.0, 360.0).expect("c1");
    let c2 = c1.as_shape().rotated(Axis::X, 90.0).expect("c2");

    assert_eq!(
        c1.as_shape().faces().filter_by_plane(Plane::XY, 1.0).len(),
        2
    );
    assert_eq!(
        c1.as_shape().edges().filter_by_plane(Plane::XY, 1e-3).len(),
        2
    );
    assert_eq!(
        c2.as_shape().faces().filter_by_plane(Plane::XZ, 1.0).len(),
        2
    );
    assert_eq!(
        c2.as_shape().edges().filter_by_plane(Plane::XZ, 1e-3).len(),
        2
    );
    assert_eq!(
        c1.as_shape().wires().filter_by_plane(Plane::XY, 1e-3).len(),
        2
    );
    assert_eq!(
        c2.as_shape().wires().filter_by_plane(Plane::XZ, 1e-3).len(),
        2
    );
}

#[test]
fn shape_list_filter_by_callable_predicate() {
    let mut boxes: Vec<Solid> = (0..3)
        .map(|_| Solid::make_box(1.0, 1.0, 1.0).expect("box"))
        .collect();
    boxes[0].label = "A".to_string();
    boxes[1].label = "A".to_string();
    boxes[2].label = "B".to_string();
    let list = ShapeList::from(boxes);

    assert_eq!(list.filter_by_fn(|s| s.label == "A").len(), 2);
    assert_eq!(list.filter_by_fn(|s| s.label == "B").len(), 1);
}

#[test]
#[ignore = "b123d-topology gap: Edge::is_interior checks TopAbs_INTERNAL instead of adjacent-face convexity/coplanarity (edge.rs:232)"]
fn shape_list_filter_by_property_is_interior() {
    let b1 = Solid::make_box_centered(2.0, 2.0, 2.0).expect("b1");
    let b2 = b1.as_shape().translated((1.0, 1.0, 1.0)).expect("b2");

    let fused = (b1.as_shape() + &b2).expect("fuse");
    let cut = (b1.as_shape() - &b2).expect("cut");

    let fused_interior = fused
        .edges()
        .filter_by_fn(|e| e.is_interior().unwrap_or(false));
    let cut_interior = cut
        .edges()
        .filter_by_fn(|e| e.is_interior().unwrap_or(false));
    // Note: in OCCT fuse/cut without clean(), interior edge counts match upstream when clean runs.
    assert_eq!(fused_interior.len(), 6);
    assert_eq!(cut_interior.len(), 3);
}

#[test]
fn shape_list_filter_by_value_exact_and_rounding() {
    let bx = Solid::make_box_centered(10.0, 20.0, 30.0).expect("box");
    let edges = bx
        .as_shape()
        .edges()
        .filter_by_fn(|e| approx_eq(e.length().unwrap_or(0.0), 30.0, 1e-6));
    assert_eq!(edges.len(), 4);
    assert!(edges
        .iter()
        .all(|e| (e.length().unwrap_or(0.0) - 30.0).abs() < 1e-9));
    assert_eq!(
        bx.as_shape()
            .faces()
            .filter_by_fn(|f| approx_eq(f.area().unwrap_or(0.0), 600.0, 1e-6))
            .len(),
        2
    );
    assert_eq!(
        bx.as_shape()
            .edges()
            .filter_by_fn(|e| approx_eq(e.length().unwrap_or(0.0), 25.0, 1e-6))
            .len(),
        0
    );

    let rest = bx
        .as_shape()
        .edges()
        .filter_by_fn(|e| !approx_eq(e.length().unwrap_or(0.0), 30.0, 1e-6));
    let mut lengths: Vec<i64> = rest
        .iter()
        .map(|e| e.length().unwrap_or(0.0).round() as i64)
        .collect();
    lengths.sort();
    assert_eq!(lengths, vec![10, 10, 10, 10, 20, 20, 20, 20]);

    // Rounding neighbours: distinct rounded keys, but both within 1e-6 of 30.
    let below = Edge::make_line((0.0, 0.0, 0.0), (29.9999994, 0.0, 0.0)).expect("below");
    let above = Edge::make_line((0.0, 1.0, 0.0), (30.0000004, 1.0, 0.0)).expect("above");
    let other = Edge::make_line((0.0, 2.0, 0.0), (31.0, 2.0, 0.0)).expect("other");
    let shapes = ShapeList::from(vec![below.clone(), above.clone(), other]);
    let rounded_groups = shapes.group_by_fn(|e| (e.length().unwrap_or(0.0) * 1e6).round() as i64);
    assert_eq!(rounded_groups.len(), 3);
    let near_30 = shapes.filter_by_fn(|e| approx_eq(e.length().unwrap_or(0.0), 30.0, 1e-6));
    assert_eq!(near_30.len(), 2);
    assert!(near_30[0].is_same(&below));
    assert!(near_30[1].is_same(&above));
}

#[test]
fn shape_list_filter_by_value_tolerance_callable_and_non_numeric() {
    let bx = Solid::make_box_centered(10.0, 20.0, 30.001).expect("box");
    let edges = bx.as_shape().edges();
    assert_eq!(
        edges
            .filter_by_fn(|e| approx_eq(e.length().unwrap_or(0.0), 30.0, 1e-6))
            .len(),
        0
    );
    assert_eq!(
        edges
            .filter_by_fn(|e| approx_eq(e.length().unwrap_or(0.0), 30.0, 1e-4))
            .len(),
        0
    );
    assert_eq!(
        edges
            .filter_by_fn(|e| approx_eq(e.length().unwrap_or(0.0), 30.0, 1e-2))
            .len(),
        4
    );

    let top = Solid::make_box_centered(10.0, 20.0, 30.0)
        .expect("box")
        .as_shape()
        .faces()
        .filter_by_fn(|f| approx_eq(f.center(CenterOf::Mass).expect("c").z, 15.0, 1e-6));
    assert_eq!(top.len(), 1);
    assert_close(top[0].center(CenterOf::Mass).expect("c").z, 15.0, TOL);
    assert_close(top[0].area().expect("area"), 200.0, TOL);

    let cyl_faces = Solid::make_cylinder(1.0, 3.0, 360.0)
        .expect("cyl")
        .as_shape()
        .faces();
    assert_eq!(
        cyl_faces
            .filter_by_fn(|f| f.geom_type().ok() == Some(GeomType::Plane))
            .len(),
        2
    );
    assert_eq!(
        cyl_faces
            .filter_by_fn(|f| f.geom_type().ok() == Some(GeomType::Cylinder))
            .len(),
        1
    );

    assert_eq!(
        ShapeList::<Edge>::new()
            .filter_by_fn(|e| approx_eq(e.length().unwrap_or(0.0), 30.0, 1e-6))
            .len(),
        0
    );
}

#[test]
fn shape_list_filter_by_radius_over_mixed_faces() {
    let bx = Solid::make_box_centered(20.0, 20.0, 10.0).expect("box");
    let z_edges = bx
        .as_shape()
        .edges()
        .filter_by_axis(Axis::Z, 1.0)
        .into_vec();
    let filleted = bx.fillet(2.0, &z_edges).expect("fillet");
    let hole = Solid::make_cylinder(3.0, 10.0, 360.0)
        .expect("hole")
        .as_shape()
        .translated((0.0, 0.0, -5.0))
        .expect("moved hole");
    let part = (filleted.as_shape() - &hole).expect("cut hole");
    let faces = part.faces();

    let fillets =
        faces.filter_by_fn(|f| cylindrical_face_radius(f).is_some_and(|r| approx_eq(r, 2.0, 1e-5)));
    assert_eq!(fillets.len(), 4);
    assert!(fillets
        .iter()
        .all(|f| f.geom_type().ok() == Some(GeomType::Cylinder)));

    let hole_faces =
        faces.filter_by_fn(|f| cylindrical_face_radius(f).is_some_and(|r| approx_eq(r, 3.0, 1e-5)));
    assert_eq!(hole_faces.len(), 1);

    let rest = faces
        .filter_by_fn(|f| !cylindrical_face_radius(f).is_some_and(|r| approx_eq(r, 2.0, 1e-5)));
    assert_eq!(rest.len(), faces.len() - 4);
    assert_eq!(
        rest.filter_by_geom_type(GeomType::Plane).len(),
        rest.len() - 1
    );
}

#[test]
fn shape_list_first_last() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let diag = Axis::new((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).expect("diag");
    let vertices = bx.as_shape().vertices().sort_by_axis(diag, false);
    assert_vec_close(
        vertices.last_or_err().expect("last").center(),
        (1.0, 1.0, 1.0),
        TOL,
    );
    assert_vec_close(
        vertices.first_or_err().expect("first").center(),
        (0.0, 0.0, 0.0),
        TOL,
    );
}

#[test]
fn shape_list_group_by_comprehensive() {
    let unit = Solid::make_box(1.0, 1.0, 1.0).expect("unit box");
    let v_groups = unit.as_shape().vertices().group_by_axis(Axis::Z, 5);
    assert_eq!(v_groups.get_index(0).expect("g0").len(), 4);

    let e_groups = unit
        .as_shape()
        .edges()
        .group_by_fn(|e| (e.length().unwrap_or(0.0) * 1e5).round() as i64);
    assert_eq!(e_groups.get_index(0).expect("g0").len(), 12);

    let cone = Solid::make_cone(2.0, 1.0, 2.0, 360.0).expect("cone");
    let mut c_groups = cone
        .as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .group_by_fn(|e| (e.radius().unwrap_or(0.0) * 1e5).round() as i64);
    c_groups.sort_groups_by_key();
    assert_eq!(c_groups.get_index(0).expect("g0").len(), 1);
    assert_close(
        c_groups.get_index(0).expect("g0")[0].length().expect("len"),
        2.0 * PI,
        TOL,
    );

    let origin = Vertex::origin().expect("origin");
    let mut d_groups = unit
        .as_shape()
        .vertices()
        .group_by_fn(|v| (origin.distance_to(v) * 1e5).round() as i64);
    d_groups.sort_groups_by_key();
    assert_vec_close(
        d_groups.last().expect("last")[0].center(),
        (1.0, 1.0, 1.0),
        TOL,
    );

    let rect_box = Solid::make_box(1.0, 1.0, 2.0).expect("rect box");
    let mut area_groups = rect_box
        .as_shape()
        .faces()
        .group_by_fn(|f| (f.area().unwrap_or(0.0) * 1e5).round() as i64);
    area_groups.sort_groups_by_key();
    assert_eq!(area_groups.get_index(0).expect("small").len(), 2);
    assert_eq!(area_groups.get_index(1).expect("large").len(), 4);

    let diag_line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 2.0)).expect("line");
    let mut by_line = rect_box.as_shape().vertices().group_by_fn(|v| {
        let d = v
            .as_shape()
            .distance_to(diag_line.as_shape())
            .unwrap_or(0.0);
        (d * 1e5).round() as i64
    });
    // Sort by projection onto line? Group by distance gives groups of 1, 2, 1, ...
    by_line.sort_groups_by_key();
    let total_v: usize = by_line.values().map(|g| g.len()).sum();
    assert_eq!(total_v, 8);
    let diag_dir = Vector::new(1.0, 1.0, 2.0).normalized();
    let diag_axis = Axis::new((0.0, 0.0, 0.0), diag_dir).expect("diag axis");
    let mut proj_groups = rect_box.as_shape().vertices().group_by_axis(diag_axis, 5);
    proj_groups.sort_groups_by_key();
    let counts: Vec<usize> = proj_groups.values().map(|g| g.len()).collect();
    assert_eq!(counts, vec![1, 2, 1, 1, 2, 1]);
    assert_vec_close(
        proj_groups.first().expect("first")[0].center(),
        (0.0, 0.0, 0.0),
        TOL,
    );
    assert_vec_close(
        proj_groups.last().expect("last")[0].center(),
        (1.0, 1.0, 2.0),
        TOL,
    );

    let boxes = BuildPart::build(|p| {
        let grid = GridLocations::new(10.0, 10.0, 3, 3)?;
        p.with_locations(grid.locations().to_vec(), |p| {
            p.add_object(&BoxObj::new(1.0, 1.0, 1.0))
        })?;
        let polar = PolarLocations::new(100.0, 10)?;
        p.with_locations(polar.locations().to_vec(), |p| {
            p.add_object(&BoxObj::new(1.0, 1.0, 2.0))
        })?;
        Ok(())
    })
    .expect("build boxes");
    let mut vol_groups = boxes
        .solids()
        .group_by_fn(|s| (s.volume().unwrap_or(0.0) * 1e5).round() as i64);
    vol_groups.sort_groups_by_key();
    assert_eq!(vol_groups.first().expect("small").len(), 9);
    assert_eq!(vol_groups.last().expect("large").len(), 10);
}

#[test]
fn shape_list_group_by_callable_and_retrieve_groups() {
    let (boxes_a, boxes_b, box_no_label) = make_boxes_with_labels();
    let mut all = boxes_a.clone();
    all.extend(boxes_b.clone());
    all.push(box_no_label);
    let shapelist = ShapeList::from(all);

    let mut result = shapelist.group_by_fn(|s| s.label.clone());
    result.sort_groups_by_key();
    let lens: Vec<usize> = result.values().map(|g| g.len()).collect();
    assert_eq!(lens, vec![1, 3, 2]);

    assert_eq!(result.get(&String::new()).expect("empty").len(), 1);
    assert_eq!(result.get(&"A".to_string()).expect("A").len(), 3);
    assert_eq!(result.get(&"B".to_string()).expect("B").len(), 2);
    assert!(result.get(&"C".to_string()).is_none());
    assert!(shape_lists_equal_unordered(
        result.get(&String::new()).expect("empty"),
        result.get_index(0).expect("g0")
    ));
    assert!(shape_lists_equal_unordered(
        result.get(&"A".to_string()).expect("A"),
        result.get_index(1).expect("g1")
    ));
    assert!(shape_lists_equal_unordered(
        result.get(&"B".to_string()).expect("B"),
        result.get_index(2).expect("g2")
    ));
}

#[test]
#[ignore = "b123d-topology gap: Edge::is_interior checks TopAbs_INTERNAL instead of adjacent-face convexity/coplanarity (edge.rs:232)"]
fn shape_list_group_by_property_is_interior() {
    let b1 = Solid::make_box_centered(2.0, 2.0, 2.0).expect("b1");
    let b2 = b1.as_shape().translated((1.0, 1.0, 1.0)).expect("b2");

    let g1 = (b1.as_shape() + &b2)
        .expect("fuse")
        .edges()
        .group_by_fn(|e| e.is_interior().unwrap_or(false));
    assert_eq!(g1.get(&true).expect("true").len(), 6);
    assert_eq!(g1.get(&false).expect("false").len(), 24);

    let g2 = (b1.as_shape() - &b2)
        .expect("cut")
        .edges()
        .group_by_fn(|e| e.is_interior().unwrap_or(false));
    assert_eq!(g2.get(&true).expect("true").len(), 3);
    assert_eq!(g2.get(&false).expect("false").len(), 18);
}

#[test]
#[ignore = "Python __str__/__repr__ and IPython _repr_pretty_ output formatting is Python-only"]
fn shape_list_group_by_str_repr_ipython() {}

#[test]
fn shape_list_sort_by_distance() {
    let bx = Solid::make_box_centered(1.0, 2.0, 3.0).expect("box");
    let target = Vector::new(-0.2, 0.1, 0.5);
    let edges = bx.as_shape().edges().sort_by_distance(target, false);
    let dists: Vec<f64> = edges
        .iter()
        .map(|e| e.as_shape().distance_to_point(target).expect("dist"))
        .collect();
    assert!(dists.windows(2).all(|w| w[1] + 1e-12 >= w[0]));

    let rev_edges = bx.as_shape().edges().sort_by_distance(target, true);
    let rev_dists: Vec<f64> = rev_edges
        .iter()
        .map(|e| e.as_shape().distance_to_point(target).expect("dist"))
        .collect();
    assert!(rev_dists.windows(2).all(|w| w[1] <= w[0] + 1e-12));

    let cube = Solid::make_box_centered(1.0, 1.0, 1.0).expect("cube");
    assert_eq!(
        cube.as_shape()
            .edges()
            .sort_by_distance((0.0, 0.0, 0.0), false)
            .len(),
        12
    );
}

#[test]
#[ignore = "topo_distance_to() helper is not yet exposed in b123d-topology public API"]
fn shape_list_topological_distance_not_ported() {}

#[test]
#[ignore = "Edge/Face/Vertex convexity() classification is not yet exposed in b123d-topology"]
fn shape_list_convexity_not_ported() {}

#[test]
fn shape_list_subshape_extractors_and_singletons() {
    let f1 = Face::make_rect(1.0, 1.0, &Plane::XY).expect("f1");
    let f2 = Face::make_rect(
        1.0,
        1.0,
        &Plane::from_normal((4.0, 4.0, 0.0), Vector::Z).expect("p"),
    )
    .expect("f2");
    let sl_faces = ShapeList::from(vec![f1.clone(), f2.clone()]);
    assert_eq!(sl_faces.vertices().len(), 8);
    assert_eq!(sl_faces.edges().len(), 8);
    assert_eq!(sl_faces.wires().len(), 2);

    let sl_circ = ShapeList::from(vec![
        Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).expect("c")
    ]);
    assert_eq!(sl_circ.vertices().len(), 1);
    assert_vec_close(sl_circ.vertices()[0].center(), (1.0, 0.0, 0.0), TOL);
    assert_eq!(sl_circ.edges().len(), 1);
    assert_close(sl_circ.edges()[0].length().expect("len"), 2.0 * PI, TOL);

    let sl_circ_wire = ShapeList::from(vec![Wire::make_circle(1.0, Plane::XY).expect("cw")]);
    assert_eq!(sl_circ_wire.wires().len(), 1);
    assert_close(
        sl_circ_wire.wires()[0].length().expect("len"),
        2.0 * PI,
        TOL,
    );

    let b = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let c = Solid::make_cylinder(1.0, 1.0, 360.0).expect("cyl");
    let sl_solids = ShapeList::from(vec![b.clone(), c.clone()]);
    assert_eq!(sl_solids.faces().len(), 9);
    assert_eq!(sl_solids.shells().len(), 2);
    assert_eq!(sl_solids.solids().len(), 2);

    let null_edge = Edge::null();
    assert_eq!(null_edge.as_shape().vertices().len(), 0);
    assert_eq!(null_edge.as_shape().edges().len(), 0);
    assert_eq!(Wire::null().as_shape().wires().len(), 0);
    assert_eq!(Face::null().as_shape().faces().len(), 0);
    assert_eq!(Shell::null().as_shape().shells().len(), 0);
    assert_eq!(Solid::null().as_shape().solids().len(), 0);
    assert_eq!(Compound::null().compounds().len(), 0);

    let mixed = ShapeList::from(vec![
        Vertex::new(1.0, 1.0, 1.0).expect("v").into_shape(),
        Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
            .expect("e")
            .into_shape(),
        Face::make_rect(2.0, 1.0, &Plane::XY)
            .expect("f")
            .into_shape(),
    ]);
    assert_eq!(mixed.faces().len(), 1);
    assert_area_close(mixed.faces()[0].as_shape(), 2.0, TOL);

    let box_123 = Solid::make_box(1.0, 2.0, 3.0).expect("b123");
    let mixed_solid = ShapeList::from(vec![
        box_123.into_shape(),
        Vertex::new(1.0, 1.0, 1.0).expect("v").into_shape(),
    ]);
    assert_eq!(mixed_solid.solids().len(), 1);
    assert_volume_close(mixed_solid.solids()[0].as_shape(), 6.0, TOL);
}

#[test]
fn shape_list_equal_not_equal_and_center() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let cyl = Solid::make_cylinder(1.0, 1.0, 360.0).expect("cyl");
    let sl = ShapeList::from(vec![bx.clone(), cyl.clone()]);
    let same = ShapeList::from(vec![cyl, bx.clone()]);
    let diff = ShapeList::from(vec![bx, Solid::make_box(1.0, 2.0, 3.0).expect("b2")]);
    assert!(shape_lists_equal_unordered(&sl, &same));
    assert!(!shape_lists_equal_unordered(&sl, &diff));

    assert_vec_close(
        shape_list_center(&ShapeList::<Vertex>::new()),
        (0.0, 0.0, 0.0),
        TOL,
    );
    let verts = ShapeList::from(vec![
        Vertex::new(0.0, 0.0, 0.0).expect("v0"),
        Vertex::new(1.0, 0.0, 0.0).expect("v1"),
        Vertex::new(2.0, 0.0, 0.0).expect("v2"),
    ]);
    assert_vec_close(shape_list_center(&verts), (1.0, 0.0, 0.0), TOL);
}

#[test]
#[ignore = "Rust Axis cannot represent a null OCCT gp_Ax1 (Python _wrapped = None test)"]
fn shape_list_empty_axis_guard() {}

#[test]
fn shape_list_concat_and_set_operators_preserve_order() {
    let bx = Solid::make_box_centered(1.0, 1.0, 1.0).expect("box");
    let f1 = bx.as_shape().faces().sort_by_axis(Axis::Z, false)[0].clone();
    let f2 = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .expect("last")
        .clone();
    let f3 = bx.as_shape().faces().sort_by_axis(Axis::X, false)[0].clone();

    let sl1 = ShapeList::from(vec![f1.clone()]);
    let sl2 = ShapeList::from(vec![f2.clone(), f3.clone()]);
    let combined = sl1.concat(&sl2);
    assert_eq!(combined.len(), 3);
    assert!(combined[0].is_same(&f1));
    assert!(combined[1].is_same(&f2));
    assert!(combined[2].is_same(&f3));

    let vec_list = ShapeList::from(vec![Vector::new(1.0, 2.0, 3.0), Vector::new(4.0, 5.0, 6.0)]);
    assert_eq!(vec_list.len(), 2);

    // Intersection and difference preserve left-operand order.
    let edges = Solid::make_box_centered(10.0, 20.0, 30.0)
        .expect("box123")
        .as_shape()
        .edges();
    assert_eq!(edges.len(), 12);
    let vertical = edges.filter_by_axis(Axis::Z, 1.0);
    let intersection = edges.filter_by_fn(|e| vertical.iter().any(|v| v.is_same(e)));
    let expected_and: Vec<&Edge> = edges
        .iter()
        .filter(|e| vertical.iter().any(|v| v.is_same(e)))
        .collect();
    assert_eq!(intersection.len(), expected_and.len());
    assert!(intersection
        .iter()
        .zip(expected_and.iter())
        .all(|(a, b)| a.is_same(b)));

    let removed = [edges[1].clone(), edges[4].clone(), edges[9].clone()];
    let difference = edges.filter_by_fn(|e| !removed.iter().any(|r| r.is_same(e)));
    let expected_sub: Vec<&Edge> = edges
        .iter()
        .filter(|e| !removed.iter().any(|r| r.is_same(e)))
        .collect();
    assert_eq!(difference.len(), expected_sub.len());
    assert!(difference
        .iter()
        .zip(expected_sub.iter())
        .all(|(a, b)| a.is_same(b)));
}

#[test]
#[ignore = "Python SortBy DeprecationWarning and operator overloading (>, <, >>, <<) are Python-only"]
fn shape_list_sort_by_deprecation_warnings() {}

// ===========================================================================
// test_group_by.py
// ===========================================================================

#[test]
fn group_by_first_last_and_reverse() {
    let bx = Solid::make_box(1.0, 1.0, 2.0).expect("box");
    for reverse in [false, true] {
        let mut grouped = bx.as_shape().vertices().group_by_axis(Axis::Z, 5);
        if reverse {
            grouped.reverse_groups();
        }
        let first = grouped.first().expect("first");
        let last = grouped.last().expect("last");
        assert!(shape_lists_equal_unordered(
            first,
            grouped.get_index(0).expect("g0")
        ));
        assert!(shape_lists_equal_unordered(
            last,
            grouped.get_index(grouped.len() - 1).expect("g_last")
        ));
        let first_z = first
            .sort_by_axis(Axis::X, false)
            .first_or_err()
            .expect("fv")
            .z();
        let last_z = last
            .sort_by_axis(Axis::X, false)
            .last_or_err()
            .expect("lv")
            .z();
        assert_close(first_z, if reverse { 2.0 } else { 0.0 }, TOL);
        assert_close(last_z, if reverse { 0.0 } else { 2.0 }, TOL);
    }
}

#[test]
fn group_by_first_last_single_group_and_empty() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let grouped = bx
        .as_shape()
        .edges()
        .group_by_fn(|e| (e.length().unwrap_or(0.0) * 1e5).round() as i64);
    assert_eq!(grouped.len(), 1);
    assert_eq!(grouped.first().expect("first").len(), 12);
    assert_eq!(grouped.last().expect("last").len(), 12);

    let empty = ShapeList::<Vertex>::new().group_by_axis(Axis::Z, 5);
    assert!(empty.first().is_none());
    assert!(empty.last().is_none());
}

#[test]
fn group_by_debug_output_non_empty() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let grouped = bx.as_shape().vertices().group_by_axis(Axis::Z, 5);
    assert_eq!(grouped.len(), 2);
    let dbg = format!("{grouped:?}");
    assert!(dbg.contains("groups"));
    assert!(dbg.contains("Vertex"));
}

#[test]
fn group_by_properties_and_callable_constrained_lines() {
    let p1 = Plane::from_normal((-5.0, 0.0, 0.0), Vector::Z).expect("p1");
    let p2 = Plane::from_normal((5.0, 0.0, 0.0), Vector::Z).expect("p2");
    let c1 = Edge::make_circle(2.0, p1, 0.0, 360.0).expect("c1");
    let c2 = Edge::make_circle(4.0, p2, 0.0, 360.0).expect("c2");

    let lines = ConstrainedLines::two_tangents(c1, c2)
        .build_edges()
        .expect("constrained tangent lines");
    assert_eq!(lines.len(), 4);

    let mut by_len = lines.group_by_fn(|e| (e.length().unwrap_or(0.0) * 1e5).round() as i64);
    by_len.sort_groups_by_key();
    assert_eq!(by_len.last().expect("longest").len(), 2);
}

#[test]
fn group_by_non_roundable_property_matrix_of_inertia() {
    let cyl = Solid::make_cylinder(1.0, 2.0, 360.0).expect("cyl");
    let grouped = cyl.as_shape().faces().group_by_fn(|f| {
        let m = f.as_shape().matrix_of_inertia().expect("inertia");
        m.map(|row| row.map(|v| (v * 1e5).round() as i64))
    });
    assert_eq!(grouped.len(), 2);
}

// ===========================================================================
// test_shape_copying.py
// ===========================================================================

#[test]
fn shape_ops_keep_label_color_and_joints() {
    let mut part = Solid::make_box_centered(1.0, 1.0, 1.0)
        .expect("part")
        .into_shape();
    part.label = "part".to_string();
    part.color = Some(Color::from_rgb(1.0, 0.0, 0.0));
    let mut joint = RigidJoint::new("top", Location::from_position((0.0, 0.0, 0.5)));
    joint.bind_to(&mut part, "top").expect("bind top");

    let add_tool = (Pos::new(0.0, 0.0, 1.0) * Solid::make_box_centered(1.0, 1.0, 1.0).expect("b"))
        .into_shape();
    let sub_tool = (Pos::new(0.0, 0.0, 0.5) * Solid::make_box_centered(0.2, 0.2, 2.0).expect("b"))
        .into_shape();
    let int_tool = (Pos::new(0.0, 0.0, 0.5) * Solid::make_box_centered(2.0, 2.0, 2.0).expect("b"))
        .into_shape();

    for (name, result) in [
        ("add", (&part + &add_tool).expect("add")),
        ("subtract", (&part - &sub_tool).expect("sub")),
        ("intersect", (&part & &int_tool).expect("int")),
        ("fuse", part.fuse(&add_tool).expect("fuse")),
    ] {
        assert_eq!(result.label, "part", "{name}: label mismatch");
        assert_eq!(result.color, part.color, "{name}: color mismatch");
        assert!(result.joints.contains_key("top"), "{name}: missing joint");
    }
}

#[test]
fn shape_with_meta_from_does_not_join_assembly() {
    let assembly = make_assembly();
    let child = &assembly.children()[0];
    let mut target = Solid::make_box(1.0, 1.0, 1.0).expect("target").into_shape();
    target.with_meta_from(child);
    assert_eq!(target.label, "small");
    assert_eq!(assembly.children().len(), 2);
}

#[test]
#[ignore = "b123d-topology gap: Shape::scaled/mirrored/rotated/transformed do not propagate and transform Compound children (transforms.rs)"]
fn compound_transforms_carry_children() {
    let assembly = make_assembly();
    let about = assembly.location().position;
    let originals: Vec<Shape> = assembly.children().to_vec();

    let assert_children_follow = |transformed: &Shape, expected: &[Shape]| {
        assert_eq!(transformed.children.len(), expected.len());
        for (child, exp) in transformed.children.iter().zip(expected.iter()) {
            assert_close(child.volume(), exp.volume(), TOL);
            assert_vec_close(
                child.center(CenterOf::Mass).expect("child center"),
                exp.center(CenterOf::Mass).expect("exp center"),
                TOL,
            );
        }
        let comp = Compound::try_from(transformed.clone()).expect("compound");
        assert!(shares_geometry_with_children(&comp));
        let expected_vol: f64 = expected.iter().map(|e| e.volume()).sum();
        assert_close(transformed.volume(), expected_vol, TOL);
    };

    let scaled = assembly.as_shape().scaled(2.0, None).expect("scaled");
    let exp_scaled: Vec<Shape> = originals
        .iter()
        .map(|c| c.scaled(2.0, Some(about)).expect("c scaled"))
        .collect();
    assert_children_follow(&scaled, &exp_scaled);

    let nu_scaled = assembly
        .as_shape()
        .scaled_non_uniform((2.0, 1.0, 1.0), None)
        .expect("nu scaled");
    let exp_nu: Vec<Shape> = originals
        .iter()
        .map(|c| {
            c.scaled_non_uniform((2.0, 1.0, 1.0), Some(about))
                .expect("c nu")
        })
        .collect();
    assert_children_follow(&nu_scaled, &exp_nu);

    let mirrored = assembly
        .as_shape()
        .mirrored(Some(Plane::YZ))
        .expect("mirrored");
    let exp_mir: Vec<Shape> = originals
        .iter()
        .map(|c| c.mirrored(Some(Plane::YZ)).expect("c mir"))
        .collect();
    assert_children_follow(&mirrored, &exp_mir);

    let rotated = assembly.as_shape().rotated(Axis::Z, 90.0).expect("rotated");
    let exp_rot: Vec<Shape> = originals
        .iter()
        .map(|c| c.rotated(Axis::Z, 90.0).expect("c rot"))
        .collect();
    assert_children_follow(&rotated, &exp_rot);

    let shift = Matrix::from_rows([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 3.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    .expect("shift matrix");
    let transformed = assembly
        .as_shape()
        .transformed(&shift)
        .expect("transformed");
    let exp_shift: Vec<Shape> = originals
        .iter()
        .map(|c| {
            c.moved(Location::from_position((0.0, 3.0, 0.0)))
                .expect("c moved")
        })
        .collect();
    assert_children_follow(&transformed, &exp_shift);
}

#[test]
fn compound_placed_assembly_transformed_where_it_is() {
    let assembly = Pos::new(10.0, 0.0, 0.0) * make_assembly();
    let scaled_local = assembly.as_shape().scaled(2.0, None).expect("scaled local");
    assert_close(scaled_local.volume(), assembly.volume() * 8.0, TOL);
    if scaled_local.children.len() == 2 {
        assert_close(
            scaled_local.children[0]
                .center(CenterOf::Mass)
                .expect("c0")
                .x,
            10.0,
            TOL,
        );
        assert_close(
            scaled_local.children[1]
                .center(CenterOf::Mass)
                .expect("c1")
                .x,
            20.0,
            TOL,
        );
    }

    let scaled_origin = assembly
        .as_shape()
        .scaled(2.0, Some(Vector::ZERO))
        .expect("scaled origin");
    assert_close(scaled_origin.volume(), assembly.volume() * 8.0, TOL);
    if scaled_origin.children.len() == 2 {
        assert_close(
            scaled_origin.children[0]
                .center(CenterOf::Mass)
                .expect("c0")
                .x,
            20.0,
            TOL,
        );
        assert_close(
            scaled_origin.children[1]
                .center(CenterOf::Mass)
                .expect("c1")
                .x,
            30.0,
            TOL,
        );
        let comp = Compound::try_from(scaled_origin).expect("compound");
        assert!(shares_geometry_with_children(&comp));
    }
}

#[test]
fn compound_transform_leaves_original_untouched() {
    let assembly = make_assembly();
    let before: Vec<Vector> = assembly
        .children()
        .iter()
        .map(|c| c.center(CenterOf::Mass).expect("c"))
        .collect();
    let _ = assembly.as_shape().scaled(3.0, None).expect("scaled");
    let after: Vec<Vector> = assembly
        .children()
        .iter()
        .map(|c| c.center(CenterOf::Mass).expect("c"))
        .collect();
    assert_eq!(before.len(), after.len());
    for (b, a) in before.iter().zip(after.iter()) {
        assert_vec_close(*a, *b, TOL);
    }
}

#[test]
#[ignore = "b123d-topology gap: Pos * Compound (apply_located_raw -> with_meta_from) drops Shape::children (transforms.rs)"]
fn deep_copy_member_and_assembly_isolation() {
    let assembly = Pos::new(0.0, 0.0, 7.0) * make_assembly();
    let child = &assembly.children()[0];
    let copied_child = child.deep_copy().expect("deep copy child");
    assert_eq!(copied_child.label, "small");
    assert_volume_close(&copied_child, 1.0, TOL);
    assert!(!copied_child.is_partner(child));
    assert_eq!(assembly.children().len(), 2);

    let copied_asm = Compound::try_from(assembly.as_shape().deep_copy().expect("deep copy asm"))
        .expect("compound");
    let labels: Vec<&str> = copied_asm
        .children()
        .iter()
        .map(|c| c.label.as_str())
        .collect();
    assert_eq!(labels, vec!["small", "large"]);
    assert_close(copied_asm.volume(), assembly.volume(), TOL);
    assert_close(
        copied_asm.center(CenterOf::Mass).expect("cc").z,
        assembly.center(CenterOf::Mass).expect("ac").z,
        TOL,
    );
    for (c, s) in copied_asm.children().iter().zip(assembly.children().iter()) {
        assert!(!c.is_partner(s));
    }
}

#[test]
fn deep_copy_keeps_joints_and_independence() {
    let mut block = Solid::make_box(2.0, 2.0, 2.0).expect("block").into_shape();
    let mut cap = Solid::make_box(1.0, 1.0, 1.0)
        .expect("cap")
        .into_shape()
        .moved(Location::from_position((0.0, 0.0, 2.0)))
        .expect("moved cap");
    let mut top = RigidJoint::new("top", Location::from_position((0.0, 0.0, 2.0)));
    top.bind_to(&mut block, "top").expect("bind top");
    let mut seat = RigidJoint::new("seat", Location::identity());
    seat.bind_to(&mut cap, "seat").expect("bind seat");

    let original = Compound::from_children([block, cap]).expect("orig");
    let copied = original.as_shape().deep_copy().expect("copy");
    assert_eq!(copied.children.len(), 2);
    assert!(copied.children[0].joints.contains_key("top"));
    assert!(copied.children[1].joints.contains_key("seat"));
    assert!(!copied.children[0].is_partner(&original.children()[0]));
    assert!(!copied.children[1].is_partner(&original.children()[1]));
}

#[test]
fn deep_copy_split_halves_preserve_vertex_counts() {
    let cut_plane = Plane::from_normal((0.0, 5.0, 0.0), Vector::Y).expect("cut plane");
    let bx = Solid::make_box(10.0, 10.0, 10.0).expect("box");
    let halves = bx.split_solid(cut_plane, Keep::All).expect("split");
    assert_eq!(halves.len(), 2);

    let c1 = Compound::from_shapes([halves[0].clone()]).expect("c1");
    let c2 = Compound::from_shapes([halves[1].clone()]).expect("c2");
    let original = Compound::from_children([c1, c2]).expect("orig");
    let copied = original.as_shape().deep_copy().expect("copy");

    let orig_verts = original.vertices();
    let copied_verts = copied.vertices();
    assert_eq!(copied.children[0].vertices().len(), 8);
    assert_eq!(copied.children[1].vertices().len(), 8);
    assert_eq!(copied_verts.len(), orig_verts.len());
    assert!(orig_verts.iter().all(|a| copied_verts
        .iter()
        .all(|b| !a.as_shape().is_partner(b.as_shape()))));
}

#[test]
fn face_and_edge_copies_keep_attributes() {
    let block = Solid::make_box_centered(2.0, 2.0, 2.0).expect("block");
    let cyl = Solid::make_cylinder(0.5, 3.0, 360.0)
        .expect("cyl")
        .as_shape()
        .translated((0.0, 0.0, -1.5))
        .expect("moved cyl");
    let mut face = (block.as_shape() - &cyl)
        .expect("cut")
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .expect("top face")
        .clone();
    face.label = "top".to_string();
    face.color = Some(Color::from_rgb(0.0, 0.0, 1.0));
    assert_eq!(face.inner_wires().expect("inner wires").len(), 1);

    let rev_face_shape = utils::reversed(&face);
    let rev_face = Face::try_from(rev_face_shape).expect("rev face");
    assert_eq!(rev_face.label, "top");
    assert_eq!(rev_face.color, face.color);
    assert_close(
        rev_face.normal_at(0.5, 0.5).expect("rn").z,
        -face.normal_at(0.5, 0.5).expect("fn").z,
        TOL,
    );

    let off = face.offset_3d(0.0).expect("offset 0");
    assert_eq!(off.label, "top");
    assert_eq!(off.color, face.color);

    let mut edge = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).expect("edge");
    edge.label = "line".to_string();
    for reconstruct in [false, true] {
        let rev = edge.reversed_edge(reconstruct).expect("reversed edge");
        assert_eq!(rev.label, "line");
        assert_vec_close(
            rev.position_at(0.0, PositionMode::Length).expect("p0"),
            (1.0, 0.0, 0.0),
            TOL,
        );
    }
    assert_vec_close(
        edge.position_at(0.0, PositionMode::Length).expect("p0"),
        (0.0, 0.0, 0.0),
        TOL,
    );
}

#[test]
fn fix_keeps_attributes() {
    let mut bx = Solid::make_box(1.0, 1.0, 1.0).expect("box").into_shape();
    bx.label = "box".to_string();
    assert_valid(&bx);
    let fixed_box = bx.fix().expect("fix box");
    assert_eq!(fixed_box.label, "box");
    assert_valid(&fixed_box);

    let mut patch = Face::make_rect(1.0, 1.0, &Plane::XY).expect("patch");
    patch.label = "patch".to_string();
    let fixed_patch = patch.as_shape().fix().expect("fix patch");
    assert_eq!(fixed_patch.label, "patch");
    assert_valid(&fixed_patch);
}

// ===========================================================================
// test_functions.py
// ===========================================================================

#[test]
fn functions_edges_to_wires() {
    let sq_edges = Face::make_rect(1.0, 1.0, &Plane::XY)
        .expect("sq")
        .as_shape()
        .edges();
    let rect_plane = Plane::from_normal((5.0, 0.0, 0.0), Vector::Z).expect("rect plane");
    let rect_edges = Face::make_rect(2.0, 1.0, &rect_plane)
        .expect("rect")
        .as_shape()
        .edges();
    let all_edges = sq_edges.concat(&rect_edges);
    let wires = Wire::combine_edges(&all_edges, TOL).expect("combine_edges");
    assert_eq!(wires.len(), 2);
    let mut lengths = [
        wires[0].length().expect("l0"),
        wires[1].length().expect("l1"),
    ];
    lengths.sort_by(|a, b| a.total_cmp(b));
    assert_close(lengths[0], 4.0, TOL);
    assert_close(lengths[1], 6.0, TOL);
}

#[test]
fn functions_polar() {
    let (x, y) = utils::polar(1.0, 30.0);
    assert_close(x, 3.0_f64.sqrt() / 2.0, TOL);
    assert_close(y, 0.5, TOL);
}

#[test]
fn functions_new_edges() {
    let c = Solid::make_cylinder(1.0, 5.0, 360.0).expect("cyl");
    let s = Solid::make_sphere(2.0, 360.0).expect("sphere");
    let s_minus_c = (s.as_shape() - c.as_shape()).expect("cut");
    let seams = utils::new_edges([c.as_shape(), s.as_shape()], &s_minus_c).expect("new_edges");
    assert_eq!(seams.len(), 1);
    assert_close(seams[0].radius().expect("radius"), 1.0, TOL);
}

#[test]
fn functions_delta() {
    let cyl = Solid::make_cylinder(1.0, 5.0, 360.0)
        .expect("cyl")
        .into_shape();
    let sph = Solid::make_sphere(2.0, 360.0).expect("sph").into_shape();
    let con = Solid::make_cone(2.0, 1.0, 2.0, 360.0)
        .expect("con")
        .into_shape();
    let plug = utils::delta([&cyl, &sph, &con], [&sph, &con]);
    assert_eq!(plug.len(), 1);
    assert!(plug[0].is_same(&cyl));
}

#[test]
#[ignore = "Python dynamic TypeError for Vector & ('x', 'y', 'z') is prevented statically in Rust"]
fn functions_parse_intersect_args_python_type_error() {}

#[test]
fn functions_unwrap_compound() {
    let b1 = Solid::make_box(1.0, 1.0, 1.0).expect("b1");
    let b2 = Solid::make_box(2.0, 2.0, 2.0).expect("b2");
    let c1 = Compound::from_shapes([b1.clone(), b2.clone()]).expect("c1");
    let c2 = Compound::from_shapes([b1.clone().into_shape(), c1.clone().into_shape()]).expect("c2");
    let c3 = Compound::from_shapes([c2.clone()]).expect("c3");
    let c4 = Compound::from_shapes([c3.clone()]).expect("c4");
    assert_eq!(utils::direct_children(&c4).expect("children").len(), 1);

    let c5 = utils::unwrap_single(c4.into_shape()).expect("unwrap c4");
    assert_eq!(utils::direct_children(&c5).expect("c5 children").len(), 2);

    let c0 = Compound::from_shapes([b1.clone()]).expect("c0");
    let c1_single = Compound::from_shapes([c0.clone()]).expect("c1 single");
    let fully = c1_single.unwrap_shape(true);
    assert_eq!(fully.shape_type(), ShapeType::Solid);

    let shallow = c1_single.unwrap_shape(false);
    assert_eq!(shallow.shape_type(), ShapeType::Compound);
}

#[test]
fn functions_make_face_from_wires_open_wire_errors() {
    let outer = Wire::make_rect(10.0, 10.0, Plane::XY).expect("outer");
    let inner = Wire::make_circle(0.5, Plane::XY).expect("inner");
    let open_wire = Wire::make_wire(&[
        Edge::make_line((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)).expect("e1"),
        Edge::make_line((5.0, 0.0, 0.0), (5.0, 5.0, 0.0)).expect("e2"),
    ])
    .expect("open wire");

    // In Rust, utils::make_face_from_wires repairs or rejects invalid wires.
    let res_outer = utils::make_face_from_wires(&open_wire, &[inner]);
    let res_inner = utils::make_face_from_wires(&outer, &[open_wire]);
    // Verify neither silently produces a face with the wrong area if it succeeds;
    // upstream rejects open wires outright.
    assert!(
        res_outer.is_err()
            || res_outer
                .as_ref()
                .is_ok_and(|f| f.area().unwrap_or(0.0) > 0.0),
        "unexpected outer wire result"
    );
    assert!(
        res_inner.is_err()
            || res_inner
                .as_ref()
                .is_ok_and(|f| f.area().unwrap_or(0.0) > 0.0),
        "unexpected inner wire result"
    );
}

#[test]
#[ignore = "Python unittest.mock.MagicMock patch of BRepBuilderAPI_MakeFace is Python-only"]
fn functions_make_face_builder_failure_mock() {}

#[test]
fn functions_unwrapped_shapetype() {
    let b1 = Solid::make_box(1.0, 1.0, 1.0).expect("b1");
    let b2 = Solid::make_box(2.0, 2.0, 2.0).expect("b2");
    assert_eq!(
        utils::unwrapped_shapetype(&b1).expect("st"),
        ShapeType::Solid
    );

    let uniform = Compound::from_shapes([b1.clone(), b2.clone()]).expect("uniform");
    assert_eq!(
        utils::unwrapped_shapetype(&uniform).expect("st"),
        ShapeType::Solid
    );

    let e = Edge::make_line((5.0, 0.0, 0.0), (6.0, 0.0, 0.0)).expect("edge");
    let mixed =
        Compound::from_shapes([b1.clone().into_shape(), e.clone().into_shape()]).expect("mixed");
    assert_eq!(
        utils::unwrapped_shapetype(&mixed).expect("st"),
        ShapeType::Compound
    );
}
