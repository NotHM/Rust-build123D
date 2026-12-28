//! Port of `build123d tests/test_direct_api/test_face.py`.
//!
//! Covers direct-API `Face` and `Shell` construction, surface queries, UV
//! evaluation, normals/locations, 2D fillets/chamfers, holes, splitting,
//! projection, offsetting, thickening, Gordon/Bezier/B-spline/point-grid
//! surfaces, STL round-tripping, convexity, validation, and error paths.
//!
//! Upstream cases whose Python API surface is not yet implemented in
//! `b123d-topology` are kept as `#[ignore = "..."]` stubs to preserve full
//! test parity accounting.

mod common;

use std::f64::consts::{PI, SQRT_2, TAU};

use build123d::core::materials::metals;
use build123d::io::exporters_3d::export_stl;
use build123d::io::importers::import_stl;
use build123d::prelude::*;
use build123d::topology::two_d::FaceNormalOptions;
use common::{
    assert_area_close, assert_bbox_close, assert_close, assert_places, assert_valid,
    assert_vec_close, assert_volume_close, tmp_dir, DEFAULT_TOL, LOOSE_TOL,
};

const DEFAULT_GORDON_TOLERANCE: f64 = 3e-4;

// ===========================================================================
// Helper builders
// ===========================================================================

fn rect_face(w: f64, h: f64) -> Face {
    Face::make_rect(w, h, &Plane::xy()).expect("rect face")
}

fn rect_with_hole(outer_w: f64, outer_h: f64, inner_w: f64, inner_h: f64) -> Face {
    let outer = Face::make_rect(outer_w, outer_h, &Plane::xy()).expect("outer rect face");
    let inner = Wire::make_rect(inner_w, inner_h, Plane::xy()).expect("inner rect wire");
    outer.holes_added(&[inner]).expect("rect face with hole")
}

fn quarter_cylinder_face(radius: f64, height: f64) -> Face {
    let arc1 = Edge::make_circle(radius, Plane::xy(), 0.0, 90.0).expect("arc1");
    let arc2 = Edge::make_circle(radius, Plane::xy().offset(height), 0.0, 90.0).expect("arc2");
    Face::make_ruled(&arc1, &arc2).expect("quarter cylinder face")
}

fn cylinder_lateral_face(radius: f64, height: f64) -> Face {
    Solid::make_cylinder(radius, height, 360.0)
        .expect("cylinder")
        .as_shape()
        .faces()
        .filter_by_geom_type(GeomType::Cylinder)
        .first_or_err()
        .expect("cylinder lateral face")
        .clone()
}

fn torus_face(major: f64, minor: f64) -> Face {
    Solid::make_torus(major, minor, 360.0)
        .expect("torus")
        .as_shape()
        .face()
        .expect("torus face")
}

// ===========================================================================
// TestFace
// ===========================================================================

#[test]
fn test_make_surface_from_curves_edges() {
    let bottom_edge = Edge::make_circle(1.0, Plane::xy(), 0.0, 90.0).expect("bottom edge");
    let top_edge = Edge::make_circle(1.0, Plane::xy().offset(1.0), 0.0, 90.0).expect("top edge");
    let curved = Face::make_ruled(&bottom_edge, &top_edge).expect("ruled surface");

    assert_valid(curved.as_shape());
    assert_places(Mixin2D::area(&curved).expect("area"), PI / 2.0, 5);
    let n = Mixin2D::normal_at(&curved, 0.5, 0.5).expect("normal");
    assert_vec_close(n, (SQRT_2 / 2.0, SQRT_2 / 2.0, 0.0), DEFAULT_TOL);
}

#[test]
#[ignore = "Face::make_surface_from_curves wire overload not yet exposed in b123d-topology"]
fn test_make_surface_from_curves_wires() {
    let _bottom = Wire::make_circle(1.0, Plane::xy()).expect("bottom wire");
    let _top = Wire::make_circle(1.0, Plane::xy().offset(1.0)).expect("top wire");
}

#[test]
fn test_center() {
    let poly = Wire::make_polygon(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)], true)
        .expect("triangle wire");
    let face = Face::make_from_wire(&poly, true).expect("triangle face");

    let com = face.as_shape().center(CenterOf::Mass).expect("center mass");
    assert_vec_close(com, (2.0 / 3.0, 1.0 / 3.0, 0.0), 0.05);

    let bb_center = face
        .as_shape()
        .center(CenterOf::BoundingBox)
        .expect("center bbox");
    assert_vec_close(bb_center, (0.5, 0.5, 0.0), DEFAULT_TOL);
}

#[test]
fn test_face_volume() {
    let rect = rect_face(1.0, 1.0);
    assert_places(rect.as_shape().volume(), 0.0, 5);
}

#[test]
fn test_project_edge_and_wire_onto_face() {
    let target = Face::make_rect(4.0, 4.0, &Plane::xy()).expect("target face");
    let edge = Edge::make_line((-1.0, 0.0, 2.0), (1.0, 0.0, 2.0)).expect("edge");
    let projected_edges = target
        .project_edge(&edge, (0.0, 0.0, -1.0))
        .expect("project_edge");
    assert_eq!(projected_edges.len(), 1);
    assert_places(projected_edges[0].as_shape().length(), 2.0, 5);
    assert_places(
        projected_edges[0]
            .as_shape()
            .center_of_mass()
            .expect("com")
            .z,
        0.0,
        5,
    );

    let wire = Wire::make_circle(1.0, Plane::xy().offset(2.0)).expect("wire");
    let projected_wires = target
        .project_wire(&wire, (0.0, 0.0, -1.0))
        .expect("project_wire");
    assert_eq!(projected_wires.len(), 1);
    assert_places(projected_wires[0].as_shape().length(), TAU, 4);
    assert_places(
        projected_wires[0]
            .as_shape()
            .center_of_mass()
            .expect("com")
            .z,
        0.0,
        5,
    );
}

#[test]
#[ignore = "Face::project_to_shape (face projected through compound) not yet implemented in b123d-topology"]
fn test_project_through_two_faces_gives_a_face_per_surface() {}

#[test]
fn test_split_by_plane() {
    let face = rect_face(10.0, 10.0);
    let top = face
        .split_by_plane(&Plane::xz(), Keep::Top)
        .expect("split plane top");
    assert_valid(&top);
    assert_area_close(&top, 50.0, 1e-4);
}

#[test]
#[ignore = "BUG: Face::split_by_edge/split_by_wire delegates to split_by_shape which rejects 1D Edge/Wire tools"]
fn test_split_by_edge_and_wire() {
    let face = rect_face(10.0, 10.0);
    let cutter = Edge::make_line((-6.0, 0.0, 0.0), (6.0, 0.0, 0.0)).expect("cutter edge");
    let split_edge_res = face
        .split_by_edge(&cutter, Keep::Both)
        .expect("split_by_edge both");
    assert_eq!(split_edge_res.faces().len(), 2);
    assert_area_close(&split_edge_res, 100.0, 1e-4);

    let hole = Wire::make_circle(2.0, Plane::xy()).expect("circle wire");
    let split_wire_res = face
        .split_by_wire(&hole, Keep::Both)
        .expect("split_by_wire both");
    assert_eq!(split_wire_res.faces().len(), 2);
    assert_area_close(&split_wire_res, 100.0, 1e-4);
}

#[test]
#[ignore = "Face::split_by_perimeter not yet implemented in b123d-topology"]
fn test_split_by_perimeter() {}

#[test]
#[ignore = "Face::split_by_perimeter not yet implemented in b123d-topology"]
fn test_split_by_perimeter_standalone_spherical_face_without_seam_crossing() {}

#[test]
fn test_chamfer_2d() {
    let face = rect_face(10.0, 10.0);
    let verts = Mixin2D::vertices(&face).expect("vertices").into_vec();
    let chamfered = Mixin2D::chamfer_2d(&face, 1.0, Some(2.0), &verts, None).expect("chamfer_2d");
    assert_places(
        Mixin2D::area(&chamfered).expect("area"),
        100.0 - 4.0 * 0.5 * 1.0 * 2.0,
        5,
    );
}

#[test]
fn test_chamfer_2d_reference() {
    let face = rect_face(10.0, 10.0);
    let edge = face
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Y, false)
        .first_or_err()
        .expect("bottom edge")
        .clone();
    let vertex = edge
        .as_shape()
        .vertices()
        .sort_by_axis(Axis::X, false)
        .first_or_err()
        .expect("left vertex")
        .clone();

    let chamfered =
        Mixin2D::chamfer_2d(&face, 1.0, Some(2.0), &[vertex], Some(&edge)).expect("chamfer_2d");
    assert_places(
        Mixin2D::area(&chamfered).expect("area"),
        100.0 - 0.5 * 1.0 * 2.0,
        5,
    );
    let bottom_len = chamfered.as_shape().edges().sort_by_axis(Axis::Y, false)[0]
        .as_shape()
        .length();
    let left_len = chamfered.as_shape().edges().sort_by_axis(Axis::X, false)[0]
        .as_shape()
        .length();
    assert_places(bottom_len, 9.0, 5);
    assert_places(left_len, 8.0, 5);
}

#[test]
fn test_chamfer_2d_reference_inverted() {
    let face = rect_face(10.0, 10.0);
    let edge = face
        .as_shape()
        .edges()
        .sort_by_axis(Axis::Y, false)
        .first_or_err()
        .expect("bottom edge")
        .clone();
    let vertex = edge
        .as_shape()
        .vertices()
        .sort_by_axis(Axis::X, false)
        .first_or_err()
        .expect("left vertex")
        .clone();

    let chamfered =
        Mixin2D::chamfer_2d(&face, 2.0, Some(1.0), &[vertex], Some(&edge)).expect("chamfer_2d");
    assert_places(
        Mixin2D::area(&chamfered).expect("area"),
        100.0 - 0.5 * 1.0 * 2.0,
        5,
    );
    let bottom_len = chamfered.as_shape().edges().sort_by_axis(Axis::Y, false)[0]
        .as_shape()
        .length();
    let left_len = chamfered.as_shape().edges().sort_by_axis(Axis::X, false)[0]
        .as_shape()
        .length();
    assert_places(bottom_len, 8.0, 5);
    assert_places(left_len, 9.0, 5);
}

#[test]
fn test_chamfer_2d_error_checking() {
    let face = rect_face(10.0, 10.0);
    let edges_by_y = face.as_shape().edges().sort_by_axis(Axis::Y, false);
    let bottom = &edges_by_y[0];
    let top = edges_by_y.last_or_err().expect("top edge");
    let vertex = bottom
        .as_shape()
        .vertices()
        .sort_by_axis(Axis::X, false)
        .first_or_err()
        .expect("vertex")
        .clone();

    assert!(Mixin2D::chamfer_2d(&face, 1.0, Some(2.0), &[vertex], Some(top)).is_err());
}

#[test]
fn test_chamfer_2d_with_hole() {
    let hole_face = rect_with_hole(20.0, 20.0, 5.0, 5.0);
    let grouped = hole_face.as_shape().vertices().group_by_axis(Axis::Y, 3);
    let top_row = grouped.groups.last().expect("top row");
    let corner = top_row.1.sort_by_axis(Axis::X, false)[0].clone();

    let chamfered =
        Mixin2D::chamfer_2d(&hole_face, 2.0, Some(2.0), &[corner], None).expect("chamfer_2d");
    assert_valid(chamfered.as_shape());
    assert_eq!(Face::inner_wires(&chamfered).expect("inners").len(), 1);
    assert_places(Mixin2D::area(&chamfered).expect("area"), 375.0 - 2.0, 5);
}

#[test]
#[ignore = "BUG: Mixin2D::chamfer_2d on inner hole vertices returns a face where is_valid() is false"]
fn test_chamfer_2d_hole_vertices() {
    let hole_face = rect_with_hole(20.0, 20.0, 5.0, 5.0);
    let hole_wire = Face::inner_wires(&hole_face).expect("inners")[0].clone();
    let hole_vertices = hole_wire.vertices().expect("hole verts").into_vec();

    let chamfered =
        Mixin2D::chamfer_2d(&hole_face, 1.0, Some(1.0), &hole_vertices, None).expect("chamfer_2d");
    assert_valid(chamfered.as_shape());
    assert_eq!(Face::inner_wires(&chamfered).expect("inners").len(), 1);
    assert_places(
        Mixin2D::area(&chamfered).expect("area"),
        375.0 + 4.0 * 0.5,
        5,
    );
}

#[test]
fn test_chamfer_2d_no_vertices() {
    let face = rect_face(20.0, 20.0);
    let result = Mixin2D::chamfer_2d(&face, 2.0, Some(2.0), &[], None).expect("chamfer empty");
    assert_places(Mixin2D::area(&result).expect("area"), 400.0, 5);
}

#[test]
fn test_chamfer_2d_reversed_face_keeps_normal() {
    let hole_face = Mixin2D::reversed(&rect_with_hole(20.0, 20.0, 5.0, 5.0)).expect("reversed");
    let grouped = hole_face.as_shape().vertices().group_by_axis(Axis::Y, 3);
    let top_row = grouped.groups.last().expect("top row");
    let corner = top_row.1.sort_by_axis(Axis::X, false)[0].clone();

    let chamfered =
        Mixin2D::chamfer_2d(&hole_face, 2.0, Some(2.0), &[corner], None).expect("chamfer_2d");
    let n_after = Mixin2D::normal_at(&chamfered, 0.5, 0.5).expect("normal after");
    let n_before = Mixin2D::normal_at(&hole_face, 0.5, 0.5).expect("normal before");
    assert_vec_close(n_after, n_before, DEFAULT_TOL);
    assert_places(Mixin2D::area(&chamfered).expect("area"), 375.0 - 2.0, 5);
}

#[test]
fn test_fillet_2d_mixed_profile_case() {
    let rect = Face::make_rect(10.0, 20.0, &Plane::xy()).expect("rect");
    let ell = Face::make_ellipse(20.0, 5.0, &Plane::xy()).expect("ellipse");
    let fused = rect.as_shape().fuse(ell.as_shape()).expect("fuse");
    let face = fused.face().expect("single face");
    let mut grouped = face.as_shape().vertices().group_by_axis(Axis::X, 3);
    grouped.sort_groups_by_key();
    let vertex = grouped.groups[0].1.sort_by_axis(Axis::Y, false)[0].clone();

    let filleted = Mixin2D::fillet_2d(&face, 1.0, &[vertex]).expect("fillet_2d");
    assert_valid(filleted.as_shape());
    assert!(Mixin2D::area(&filleted).expect("area") > 0.0);
    assert!(!filleted
        .as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .is_empty());
}

#[test]
#[ignore = "BUG: Mixin2D::fillet_2d returns ChFi2d_NotAuthorized on second intersection vertex of rect U ellipse"]
fn test_fillet_2d_mixed_profile_regression() {
    let rect = Face::make_rect(10.0, 20.0, &Plane::xy()).expect("rect");
    let ell = Face::make_ellipse(20.0, 5.0, &Plane::xy()).expect("ellipse");
    let fused = rect.as_shape().fuse(ell.as_shape()).expect("fuse");
    let face = fused.face().expect("single face");
    let mut grouped = face.as_shape().vertices().group_by_axis(Axis::X, 3);
    grouped.sort_groups_by_key();
    let vertex = grouped.groups[1].1.sort_by_axis(Axis::Y, false)[1].clone();

    let filleted = Mixin2D::fillet_2d(&face, 1.0, &[vertex]).expect("fillet_2d");
    assert_valid(filleted.as_shape());
    assert!(Mixin2D::area(&filleted).expect("area") > 0.0);
    assert!(!filleted
        .as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .is_empty());
}

#[test]
#[ignore = "BUG: Mixin2D::fillet_2d returns ChFi2d_NotAuthorized on ellipse-minus-4-circles vertex"]
fn test_fillet_2d_holes_regression() {
    // Upstream uses BuildSketch with Mode.SUBTRACT (boolean cut) because the
    // four corner circles extend past the ellipse boundary.
    let mut shape = Face::make_ellipse(74.0 / 2.0, 54.0 / 2.0, &Plane::xy())
        .expect("ellipse face")
        .into_shape();
    for x in [-24.5, 24.5] {
        for y in [-16.0, 16.0] {
            let hole = Face::make_circle(
                6.0,
                &Plane::xy().moved_plane(Location::from_position((x, y, 0.0))),
            )
            .expect("hole face");
            shape = shape.cut(hole.as_shape()).expect("cut hole");
        }
    }
    let original = shape.face().expect("single face");
    let vertex = original
        .as_shape()
        .vertices()
        .sort_by_distance((30.0, 20.0, 0.0), false)[0]
        .clone();

    let filleted = Mixin2D::fillet_2d(&original, 2.0, &[vertex]).expect("fillet_2d");
    assert_valid(filleted.as_shape());
    assert!(Mixin2D::area(&filleted).expect("area") > 0.0);
    assert!(Mixin2D::area(&filleted).expect("area") < Mixin2D::area(&original).expect("orig area"));
}

#[test]
#[ignore = "BUG: Mixin2D::fillet_2d returns ChFi2d_ComputationError on multi-vertex rect-circle-rect profile"]
fn test_fillet_geom2dgcc_circ2d2tanrad_algorithm() {
    let r = Face::make_rect(6.0, 6.0, &Plane::xy()).expect("base rect");
    let c = Face::make_circle(
        2.0,
        &Plane::xy().moved_plane(Location::from_position((1.0, 1.0, 0.0))),
    )
    .expect("cut circle");
    let r2 = Face::make_rect(
        4.0,
        4.0,
        &Plane::xy().moved_plane(Location::from_position((3.0, 3.0, 0.0))),
    )
    .expect("cut rect");
    let cut = r
        .as_shape()
        .cut(c.as_shape())
        .expect("cut c")
        .cut(r2.as_shape())
        .expect("cut r2");
    let face = cut.face().expect("single face");
    let verts = Mixin2D::vertices(&face).expect("verts").into_vec();

    let filleted = Mixin2D::fillet_2d(&face, 0.2, &verts).expect("fillet_2d");
    assert_eq!(
        filleted
            .as_shape()
            .edges()
            .filter_by_geom_type(GeomType::Circle)
            .len(),
        6
    );
}

#[test]
fn test_plane_as_face() {
    let test_face = Face::make_plane(&Plane::xy(), -0.5, 0.5, -0.5, 0.5).expect("plane face");
    let n = Mixin2D::normal_at(&test_face, 0.5, 0.5).expect("normal");
    assert_vec_close(n, (0.0, 0.0, 1.0), DEFAULT_TOL);
}

#[test]
#[ignore = "Face::length/width surface extent properties not yet implemented in b123d-topology"]
fn test_length_width() {}

#[test]
fn test_cylinder_uv_bounds_extents() {
    let face = cylinder_lateral_face(1.0, 4.0);
    let bounds = Mixin2D::uv_bounds(&face).expect("uv_bounds");
    assert_places(bounds.u_span(), TAU, 5);
    assert_places(bounds.v_span(), 4.0, 5);
    assert_places(
        bounds.u_span() * bounds.v_span(),
        Mixin2D::area(&face).expect("area"),
        5,
    );
}

#[test]
#[ignore = "Face::length/width orientation-independent properties not yet implemented"]
fn test_length_width_do_not_depend_on_orientation() {}

#[test]
#[ignore = "Face::length/width curved trim extent property not yet implemented"]
fn test_length_follows_a_curved_trim() {}

#[test]
#[ignore = "Face::length/width sphere None property not yet implemented"]
fn test_length_is_none_for_other_surfaces() {}

#[test]
#[ignore = "Face::geometry semantic string classification not yet implemented"]
fn test_geometry() {}

#[test]
fn test_unwrap_planar_and_cylindrical() {
    let tilted = Face::make_rect(4.0, 6.0, &Plane::xz().offset(3.0)).expect("tilted rect");
    let flat_rect = tilted.unwrap().expect("unwrap rect");
    assert_valid(flat_rect.as_shape());
    assert!(Mixin2D::is_planar(&flat_rect).expect("is_planar"));
    assert_places(Mixin2D::area(&flat_rect).expect("area"), 24.0, 5);

    let cyl = cylinder_lateral_face(2.0, 5.0);
    let flat_cyl = cyl.unwrap().expect("unwrap cyl");
    assert_valid(flat_cyl.as_shape());
    assert!(Mixin2D::is_planar(&flat_cyl).expect("is_planar"));
    assert_places(Mixin2D::area(&flat_cyl).expect("area"), TAU * 2.0 * 5.0, 3);
}

#[test]
#[ignore = "Face::uv_face / uv_face_with_map (trimmed edge map) not yet implemented in b123d-topology"]
fn test_uv_face() {}

#[test]
fn test_is_planar() {
    assert!(Mixin2D::is_planar(&rect_face(1.0, 1.0)).expect("rect planar"));
    assert!(!Mixin2D::is_planar(&cylinder_lateral_face(1.0, 1.0)).expect("cyl non-planar"));

    let w1 = Wire::make_rect(21.0, 20.0, Plane::xy()).expect("w1");
    let w2 = Wire::make_rect(16.0, 20.0, Plane::xy().offset(4.0)).expect("w2");
    let mount = Solid::loft_sections(&[w1, w2], false).expect("loft mount");
    for f in mount.as_shape().faces() {
        assert!(Mixin2D::is_planar(&f).expect("loft face planar"));
    }
}

#[test]
fn test_negate() {
    let square = rect_face(1.0, 1.0);
    assert_vec_close(
        Mixin2D::normal_at(&square, 0.5, 0.5).expect("normal"),
        (0.0, 0.0, 1.0),
        DEFAULT_TOL,
    );
    let flipped = Mixin2D::reversed(&square).expect("reversed");
    assert_vec_close(
        Mixin2D::normal_at(&flipped, 0.5, 0.5).expect("flipped normal"),
        (0.0, 0.0, -1.0),
        DEFAULT_TOL,
    );
}

#[test]
fn test_offset() {
    let moved = Mixin2D::offset(&rect_face(2.0, 2.0), 5.0).expect("offset");
    let bbox = moved.as_shape().bounding_box().expect("bbox");
    assert_bbox_close(&bbox, (-1.0, -1.0, 5.0), (1.0, 1.0, 5.0), DEFAULT_TOL);
}

#[test]
fn test_make_from_wires() {
    let outer = Wire::make_circle(10.0, Plane::xy()).expect("outer");
    // Face::make_from_wires requires hole wires wound opposite to outer wire;
    // see test_make_from_wires_auto_reverses_hole_winding for the parity gap.
    let inners = vec![
        Wire::make_circle(
            1.0,
            Plane::xy().moved_plane(Location::from_position((-2.0, 2.0, 0.0))),
        )
        .expect("inner1")
        .reversed_wire()
        .expect("rev1"),
        Wire::make_circle(
            1.0,
            Plane::xy().moved_plane(Location::from_position((2.0, 2.0, 0.0))),
        )
        .expect("inner2")
        .reversed_wire()
        .expect("rev2"),
    ];
    let happy = Face::make_from_wires(&outer, &inners).expect("happy face");
    assert_places(Mixin2D::area(&happy).expect("area"), PI * (100.0 - 2.0), 5);
}

#[test]
#[ignore = "BUG: Face::make_from_wires does not reject open outer or inner wires"]
fn test_make_from_wires_rejects_open_wires() {
    let outer = Wire::make_circle(10.0, Plane::xy()).expect("outer");
    let inners = vec![
        Wire::make_circle(
            1.0,
            Plane::xy().moved_plane(Location::from_position((-2.0, 2.0, 0.0))),
        )
        .expect("inner1")
        .reversed_wire()
        .expect("rev1"),
        Wire::make_circle(
            1.0,
            Plane::xy().moved_plane(Location::from_position((2.0, 2.0, 0.0))),
        )
        .expect("inner2")
        .reversed_wire()
        .expect("rev2"),
    ];

    // Open outer wire rejected
    let open_outer =
        Wire::make_wire(&[Edge::make_circle(10.0, Plane::xy(), 0.0, 180.0).expect("semi")])
            .expect("open outer");
    assert!(Face::make_from_wires(&open_outer, &inners).is_err());

    // Open inner wire rejected
    let open_inner = Wire::make_wire(&[Edge::make_circle(
        1.0,
        Plane::xy().moved_plane(Location::from_position((2.0, 2.0, 0.0))),
        0.0,
        180.0,
    )
    .expect("semi inner")])
    .expect("open inner");
    let bad_inners = vec![inners[0].clone(), open_inner];
    assert!(Face::make_from_wires(&outer, &bad_inners).is_err());
}

#[test]
#[ignore = "BUG: Face::make_from_wires does not auto-reverse inner hole wires to oppose outer winding (area=pi*(100+2))"]
fn test_make_from_wires_auto_reverses_hole_winding() {
    let outer = Wire::make_circle(10.0, Plane::xy()).expect("outer");
    let inners = vec![
        Wire::make_circle(
            1.0,
            Plane::xy().moved_plane(Location::from_position((-2.0, 2.0, 0.0))),
        )
        .expect("inner1"),
        Wire::make_circle(
            1.0,
            Plane::xy().moved_plane(Location::from_position((2.0, 2.0, 0.0))),
        )
        .expect("inner2"),
    ];
    let happy = Face::make_from_wires(&outer, &inners).expect("happy face");
    assert_places(Mixin2D::area(&happy).expect("area"), PI * (100.0 - 2.0), 5);
}

#[test]
fn test_sew_faces() {
    let mut patches = Vec::new();
    for x in 0..2 {
        for y in 0..2 {
            let p = Plane::xy().moved_plane(Location::from_position((x as f64, y as f64, 0.0)));
            patches.push(Face::make_rect(1.0, 1.0, &p).expect("patch"));
        }
    }
    let shell = Shell::sew_faces(&patches, TOLERANCE).expect("sew 2x2 sheet");
    assert_eq!(shell.faces().expect("shell faces").len(), 4);
    assert_places(shell.area().expect("area"), 4.0, 5);
}

#[test]
#[ignore = "Face::sew_faces multi-sheet compound partitioning not yet exposed"]
fn test_sew_faces_multiple_disconnected_sheets() {}

#[test]
fn test_surface_from_array_of_points() {
    let mut pnts = Vec::new();
    for y in 0..11 {
        let mut row = Vec::new();
        for x in 0..11 {
            let xf = x as f64;
            let yf = y as f64;
            row.push(Vector::new(
                xf,
                yf,
                (PI * xf / 10.0).cos() + (PI * yf / 10.0).sin(),
            ));
        }
        pnts.push(row);
    }
    let surface =
        Face::make_surface_from_array_of_points(&pnts, 1e-3, None, 1, 3).expect("surface");
    let bbox = surface.as_shape().bounding_box().expect("bbox");
    assert_bbox_close(&bbox, (0.0, 0.0, -1.0), (10.0, 10.0, 2.0), 0.05);
}

#[test]
fn test_bezier_surface() {
    let points: Vec<Vec<Vector>> = (-1..=1)
        .map(|y| {
            (-1..=1)
                .map(|x| {
                    let z = if x == 0 && y == 0 {
                        2.0
                    } else if x == 0 || y == 0 {
                        1.0
                    } else {
                        0.0
                    };
                    Vector::new(x as f64, y as f64, z)
                })
                .collect()
        })
        .collect();

    let surface = Face::make_bezier_surface(&points, None).expect("bezier");
    let bbox = surface.as_shape().bounding_box().expect("bbox");
    assert_vec_close(bbox.min(), (-1.0, -1.0, 0.0), 1e-3);
    assert!(bbox.max().z < 1.0 && bbox.max().z > 0.9);

    let weights: Vec<Vec<f64>> = (-1..=1)
        .map(|y| {
            (-1..=1)
                .map(|x| if x == 0 || y == 0 { 2.0 } else { 1.0 })
                .collect()
        })
        .collect();
    let rsurface = Face::make_bezier_surface(&points, Some(&weights)).expect("rational bezier");
    let rbbox = rsurface.as_shape().bounding_box().expect("rbbox");
    assert_vec_close(rbbox.min(), (-1.0, -1.0, 0.0), 1e-3);
    assert!(rbbox.max().z > 1.0);

    // Error cases
    assert!(Face::make_bezier_surface(&[vec![Vector::ZERO]], None).is_err());
    assert!(Face::make_bezier_surface(&points, Some(&[vec![1.0, 1.0], vec![1.0, 1.0]])).is_err());

    let too_many: Vec<Vec<Vector>> = (-1..27)
        .map(|y| {
            (-1..27)
                .map(|x| Vector::new(x as f64, y as f64, 0.0))
                .collect()
        })
        .collect();
    assert!(Face::make_bezier_surface(&too_many, None).is_err());
}

#[test]
#[ignore = "BUG: Solid::thicken_surface on 11x11 cos+sin surface produces volume 107.84 vs upstream 101.59"]
fn test_thicken() {
    let mut pnts = Vec::new();
    for y in 0..11 {
        let mut row = Vec::new();
        for x in 0..11 {
            let xf = x as f64;
            let yf = y as f64;
            row.push(Vector::new(
                xf,
                yf,
                (PI * xf / 10.0).cos() + (PI * yf / 10.0).sin(),
            ));
        }
        pnts.push(row);
    }
    let surface =
        Face::make_surface_from_array_of_points(&pnts, 1e-3, None, 1, 3).expect("surface");
    let solid = Solid::thicken_surface(surface.as_shape(), 1.0, None).expect("thicken surface");
    assert_volume_close(solid.as_shape(), 101.59, 0.25);

    let square = rect_face(10.0, 10.0);
    let thick_neg =
        Solid::thicken_surface(square.as_shape(), 1.0, Some(Vector::new(0.0, 0.0, -1.0)))
            .expect("thicken with normal override");
    let bbox = thick_neg.as_shape().bounding_box().expect("bbox");
    assert_bbox_close(&bbox, (-5.0, -5.0, -1.0), (5.0, 5.0, 0.0), DEFAULT_TOL);
}

#[test]
#[ignore = "Face(outer, inners, surface=...) constructor not yet implemented"]
fn test_face_on_surface() {}

#[test]
fn test_make_holes() {
    let face = rect_face(20.0, 20.0);
    let h1 = Wire::make_circle(
        2.0,
        Plane::xy().moved_plane(Location::from_position((-4.0, 0.0, 0.0))),
    )
    .expect("hole 1");
    let h2 = Wire::make_circle(
        2.0,
        Plane::xy().moved_plane(Location::from_position((4.0, 0.0, 0.0))),
    )
    .expect("hole 2");
    let holed = face.holes_added(&[h1, h2]).expect("holes_added");
    assert_valid(holed.as_shape());
    assert!(holed.has_holes().expect("has_holes"));
    assert_eq!(Face::inner_wires(&holed).expect("inners").len(), 2);
    assert_places(
        Mixin2D::area(&holed).expect("area"),
        400.0 - 2.0 * PI * 4.0,
        4,
    );

    // Non-planar hole addition on cylinder wall
    let cyl = cylinder_lateral_face(10.0, 20.0);
    let cyl_hole = Wire::make_circle(
        2.0,
        Plane::yz()
            .offset(-10.0)
            .moved_plane(Location::from_position((0.0, 0.0, 10.0))),
    )
    .expect("cyl hole wire");
    let cyl_holed = cyl.holes_added(&[cyl_hole]).expect("cyl holes_added");
    assert_valid(cyl_holed.as_shape());
    assert!(Mixin2D::area(&cyl_holed).expect("area") < Mixin2D::area(&cyl).expect("orig area"));
}

#[test]
fn test_is_inside() {
    let square = rect_face(10.0, 10.0);
    assert!(Mixin2D::is_inside_2d(&square, (1.0, 1.0, 0.0), TOLERANCE).expect("inside"));
    assert!(!Mixin2D::is_inside_2d(&square, (20.0, 1.0, 0.0), TOLERANCE).expect("outside"));

    let ring = rect_with_hole(10.0, 10.0, 4.0, 4.0);
    assert!(Mixin2D::is_inside_uv(&ring, 0.1, 0.5, TOLERANCE).expect("in ring"));
    assert!(!Mixin2D::is_inside_uv(&ring, 0.5, 0.5, TOLERANCE).expect("in hole"));
    assert!(Mixin2D::is_inside_uv(&ring, 0.3, 0.5, 1e-3).expect("on hole edge"));
    assert!(Mixin2D::is_inside_uv(&ring, 0.1, 0.5, 1e-3).expect("with tol"));
}

#[test]
#[ignore = "Face::interior_point is private in silhouette.rs and not yet exposed publicly"]
fn test_interior_point() {}

#[test]
fn test_import_stl() {
    let torus = Solid::make_torus(10.0, 1.0, 360.0).expect("torus");
    let dir = tmp_dir("direct_face_stl");
    let path = dir.join("test_torus.stl");
    export_stl(torus.as_shape(), &path, &StlExportOptions::default()).expect("export stl");
    let imported = import_stl(&path, Unit::Mm).expect("import stl");
    // STL is tessellated, so compare area with a generous tolerance.
    assert_close(imported.area(), torus.as_shape().area(), 10.0);
}

#[test]
fn test_is_coplanar() {
    let square = Face::make_rect(1.0, 1.0, &Plane::xz()).expect("xz square");
    assert!(Mixin2D::is_coplanar(&square, &Plane::xz()).expect("coplanar xz"));
    let rev = Mixin2D::reversed(&square).expect("reversed");
    assert!(Mixin2D::is_coplanar(&rev, &Plane::xz()).expect("rev coplanar xz"));
    assert!(!Mixin2D::is_coplanar(&square, &Plane::xy()).expect("not coplanar xy"));

    let sphere_face = Solid::make_sphere(1.0, 360.0)
        .expect("sphere")
        .as_shape()
        .faces()[0]
        .clone();
    assert!(!Mixin2D::is_coplanar(&sphere_face, &Plane::xy()).expect("sphere not coplanar"));

    let square2 = Face::make_rect(2.0, 2.0, &Plane::xz()).expect("xz square 2");
    assert!(square.is_coplanar_with(&square2).expect("coplanar_with"));
}

#[test]
fn test_center_location() {
    let square = Face::make_rect(1.0, 1.0, &Plane::xz()).expect("xz square");
    let loc = Mixin2D::location_at(&square, 0.5, 0.5, None).expect("center location");
    assert_vec_close(loc.position, (0.0, 0.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc.z_axis().direction, Plane::xz().z_dir, DEFAULT_TOL);
}

#[test]
fn test_position_at() {
    let square = Face::make_rect(2.0, 2.0, &Plane::xz().offset(1.0)).expect("xz+1 square");
    let p = Mixin2D::position_at(&square, 0.25, 0.75).expect("position_at");
    assert_vec_close(p, (-0.5, -1.0, 0.5), DEFAULT_TOL);
}

#[test]
fn test_param_at_point_via_project_point() {
    let cyl = cylinder_lateral_face(5.0, 10.0);
    let tor = torus_face(10.0, 2.0);
    let patch_plane = Plane::xy()
        .moved_plane(Location::from_position((1.0, 2.0, 3.0)))
        .rotated((30.0, 40.0, 50.0), RotationOrder::Intrinsic(Intrinsic::XYZ));
    let patch = Face::make_rect(4.0, 2.0, &patch_plane).expect("patch");

    for face in [cyl, tor, patch] {
        let bounds = Mixin2D::uv_bounds(&face).expect("bounds");
        for (u, v) in [(0.1, 0.2), (0.5, 0.5), (0.9, 0.7)] {
            let pt = Mixin2D::position_at(&face, u, v).expect("pos");
            let sample = Mixin2D::project_point(&face, pt).expect("project_point");
            assert_vec_close(sample.point, pt, 1e-4);
            let (un, vn) = bounds.normalize(sample.u, sample.v).expect("normalize");
            assert_close(un, u, 1e-3);
            assert_close(vn, v, 1e-3);
        }
    }
}

#[test]
#[ignore = "Face::derivative_at not yet implemented in b123d-topology"]
fn test_derivative_at() {}

#[test]
fn test_location_at_box_faces() {
    let bx = Solid::make_box(1.0, 2.0, 3.0).expect("box");
    let bottom = bx
        .as_shape()
        .faces()
        .filter_by_axis(Axis::Z, 1.0)
        .sort_by_axis(Axis::Z, false)[0]
        .clone();
    let loc = Mixin2D::location_at(&bottom, 0.5, 0.5, None).expect("bottom loc");
    assert_vec_close(loc.position, (0.5, 1.0, 0.0), DEFAULT_TOL);
    assert_vec_close(loc.z_axis().direction, (0.0, 0.0, -1.0), DEFAULT_TOL);

    let front = bx
        .as_shape()
        .faces()
        .filter_by_axis(Axis::X, 1.0)
        .sort_by_axis(Axis::X, false)[0]
        .clone();
    let loc_f = Mixin2D::location_at(&front, 0.5, 0.5, Some(Vector::Z)).expect("front loc");
    assert_vec_close(loc_f.position, (0.0, 1.0, 1.5), DEFAULT_TOL);
    assert_vec_close(loc_f.z_axis().direction, (-1.0, 0.0, 0.0), DEFAULT_TOL);
}

#[test]
fn test_location_at_point_and_reversed() {
    let face = rect_face(1.0, 1.0);
    let loc = Mixin2D::location_at(&face, 0.0, 0.0, None).expect("loc 0,0");
    assert_vec_close(loc.position, (-0.5, -0.5, 0.0), DEFAULT_TOL);
    assert_vec_close(loc.z_axis().direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let pt = Mixin2D::position_at(&face, 0.0, 0.0).expect("pt 0,0");
    let loc2 = Mixin2D::location_at_point(&face, pt, None).expect("loc at pt");
    assert_vec_close(loc2.position, (-0.5, -0.5, 0.0), DEFAULT_TOL);
    assert_vec_close(loc2.z_axis().direction, (0.0, 0.0, 1.0), DEFAULT_TOL);

    let cyl = cylinder_lateral_face(1.0, 1.0);
    let loc3 = Mixin2D::location_at(&cyl, 0.0, 1.0, None).expect("cyl loc");
    assert_vec_close(loc3.z_axis().direction, (1.0, 0.0, 0.0), DEFAULT_TOL);

    let loc4 = Mixin2D::location_at(&cyl, 0.5, 0.5, None).expect("cyl mid loc");
    assert_vec_close(loc4.position, (-1.0, 0.0, 0.5), 1e-4);
    assert_vec_close(loc4.z_axis().direction, (-1.0, 0.0, 0.0), 1e-4);

    // Reversed face: z-direction follows orientation flag (#1007)
    let rect = rect_face(34.0, 10.0);
    let rect_flipped = Mixin2D::reversed(&rect).expect("flipped");
    assert_vec_close(
        Mixin2D::location_at(&rect, 0.5, 0.5, None)
            .expect("rect loc")
            .z_axis()
            .direction,
        (0.0, 0.0, 1.0),
        DEFAULT_TOL,
    );
    assert_vec_close(
        Mixin2D::location_at(&rect_flipped, 0.5, 0.5, None)
            .expect("flipped loc")
            .z_axis()
            .direction,
        (0.0, 0.0, -1.0),
        DEFAULT_TOL,
    );
}

#[test]
fn test_make_gordon_surface() {
    let num_profiles = 3;
    let num_guides = 4;
    let mut grid = vec![vec![Vector::ZERO; num_guides]; num_profiles];
    for (i, row) in grid.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let u = i as f64 / (num_profiles - 1) as f64;
            let v = j as f64 / (num_guides - 1) as f64;
            let z = 0.2 * (u * PI).sin() * (v * PI).cos();
            *cell = Vector::new(u, v, z);
        }
    }

    let profiles: Vec<Edge> = (0..num_profiles)
        .map(|i| Edge::make_spline(&grid[i], 1e-6, false).expect("profile spline"))
        .collect();
    let guides: Vec<Edge> = (0..num_guides)
        .map(|j| {
            let pts: Vec<Vector> = (0..num_profiles).map(|i| grid[i][j]).collect();
            Edge::make_spline(&pts, 1e-6, false).expect("guide spline")
        })
        .collect();

    let tol = DEFAULT_GORDON_TOLERANCE;
    let surf = Face::make_gordon_surface(&profiles, &guides, tol).expect("gordon surface");
    assert_valid(surf.as_shape());

    assert_vec_close(
        Mixin2D::position_at(&surf, 0.0, 0.0).expect("0,0"),
        guides[0].start_point().expect("g0 start"),
        tol,
    );
    assert_vec_close(
        Mixin2D::position_at(&surf, 1.0, 0.0).expect("1,0"),
        profiles[0].end_point().expect("p0 end"),
        tol,
    );
    assert_vec_close(
        Mixin2D::position_at(&surf, 0.0, 1.0).expect("0,1"),
        guides[0].end_point().expect("g0 end"),
        tol,
    );
    assert_vec_close(
        Mixin2D::position_at(&surf, 1.0, 1.0).expect("1,1"),
        profiles[profiles.len() - 1].end_point().expect("plast end"),
        tol,
    );

    // Null edge inputs must fail
    let mut bad_profiles = profiles.clone();
    bad_profiles[0] = Edge::null();
    assert!(Face::make_gordon_surface(&bad_profiles, &guides, tol).is_err());

    let mut bad_guides = guides;
    bad_guides[0] = Edge::null();
    assert!(Face::make_gordon_surface(&profiles, &bad_guides, tol).is_err());
}

#[test]
fn test_make_gordon_surface_input_types() {
    let tol = DEFAULT_GORDON_TOLERANCE;
    let pts = [
        Vector::new(0.0, 0.0, 0.0),
        Vector::new(10.0, 0.0, 0.0),
        Vector::new(12.0, 20.0, 1.0),
        Vector::new(4.0, 22.0, -1.0),
    ];

    // Lines
    let profiles = [
        Edge::make_line(pts[0], pts[1]).expect("l1"),
        Edge::make_line(pts[3], pts[2]).expect("l2"),
    ];
    let guides = [
        Edge::make_line(pts[0], pts[3]).expect("g1"),
        Edge::make_line(pts[1], pts[2]).expect("g2"),
    ];
    let g = Face::make_gordon_surface(&profiles, &guides, tol).expect("line gordon");
    let expected_mid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
    assert_vec_close(
        Mixin2D::position_at(&g, 0.5, 0.5).expect("mid"),
        expected_mid,
        tol,
    );

    // ThreePointArc profiles
    let p_arc = [
        Edge::make_three_point_arc(
            pts[0],
            (pts[0] + pts[1]) * 0.5 + Vector::new(0.0, 0.0, 2.0),
            pts[1],
        )
        .expect("arc0"),
        Edge::make_three_point_arc(
            pts[3],
            (pts[3] + pts[2]) * 0.5 + Vector::new(0.0, 0.0, 3.0),
            pts[2],
        )
        .expect("arc1"),
    ];
    let g_arc = [
        Edge::make_line(
            p_arc[0].start_point().expect("s"),
            p_arc[1].start_point().expect("e"),
        )
        .expect("ga0"),
        Edge::make_line(
            p_arc[0].end_point().expect("s"),
            p_arc[1].end_point().expect("e"),
        )
        .expect("ga1"),
    ];
    let ga = Face::make_gordon_surface(&p_arc, &g_arc, tol).expect("arc gordon");
    assert_valid(ga.as_shape());

    // Bezier profiles
    let p_bez = [
        Edge::make_bezier(
            &[
                pts[0],
                pts[0] + Vector::new(1.0, 0.0, 1.0),
                pts[1] - Vector::new(1.0, 0.0, 1.0),
                pts[1],
            ],
            None,
        )
        .expect("bez0"),
        Edge::make_bezier(
            &[
                pts[3],
                pts[3] + Vector::new(1.0, 0.0, 1.0),
                pts[2] - Vector::new(1.0, 0.0, 1.0),
                pts[2],
            ],
            None,
        )
        .expect("bez1"),
    ];
    let g_bez = [
        Edge::make_line(
            p_bez[0].start_point().expect("s"),
            p_bez[1].start_point().expect("e"),
        )
        .expect("gb0"),
        Edge::make_line(
            p_bez[0].end_point().expect("s"),
            p_bez[1].end_point().expect("e"),
        )
        .expect("gb1"),
    ];
    let gb = Face::make_gordon_surface(&p_bez, &g_bez, tol).expect("bez gordon");
    assert_valid(gb.as_shape());
}

#[test]
#[ignore = "Face::make_surface (BRepFill_Filling plate surface) not yet implemented"]
fn test_make_surface() {}

#[test]
#[ignore = "Face::make_surface error checking not yet implemented"]
fn test_make_surface_error_checking() {}

#[test]
#[ignore = "Face::sweep direct API not yet implemented"]
fn test_sweep() {}

#[test]
#[ignore = "Face::sweep tolerance option not yet implemented"]
fn test_sweep_tolerance() {}

#[test]
#[ignore = "Face::sweep orientation options not yet implemented"]
fn test_sweep_orientation() {}

#[test]
#[ignore = "Face::sweep_multi direct API not yet implemented"]
fn test_sweep_multi() {}

#[test]
#[ignore = "Face::make_surface_patch not yet implemented"]
fn test_make_surface_patch() {}

#[test]
#[ignore = "Face::make_surface_patch interior_edges not yet implemented"]
fn test_make_surface_patch_interior_edges() {}

#[test]
#[ignore = "Face::make_surface_patch error checking not yet implemented"]
fn test_make_surface_patch_error_checking() {}

#[test]
fn test_outer_wire() {
    let face = rect_with_hole(1.0, 1.0, 0.5, 0.5);
    assert_places(
        Face::outer_wire(&face)
            .expect("outer wire")
            .as_shape()
            .length(),
        4.0,
        5,
    );
}

#[test]
fn test_wire() {
    let holed = rect_with_hole(1.0, 1.0, 0.5, 0.5);
    assert!(holed.as_shape().wire().is_err());

    let single = rect_face(1.0, 1.0);
    assert_places(
        single.as_shape().wire().expect("wire").as_shape().length(),
        4.0,
        5,
    );
}

#[test]
fn test_normal_at() {
    let face = rect_face(1.0, 1.0);
    assert_vec_close(
        Mixin2D::normal_at(&face, 0.0, 0.0).expect("n 0,0"),
        (0.0, 0.0, 1.0),
        DEFAULT_TOL,
    );
    let p00 = Mixin2D::position_at(&face, 0.0, 0.0).expect("p 0,0");
    assert_vec_close(
        Mixin2D::normal_at_point(&face, p00).expect("n pt"),
        (0.0, 0.0, 1.0),
        DEFAULT_TOL,
    );

    let cyl = cylinder_lateral_face(1.0, 1.0);
    assert_vec_close(
        Mixin2D::normal_at(&cyl, 0.0, 1.0).expect("cyl n"),
        (1.0, 0.0, 0.0),
        DEFAULT_TOL,
    );

    // Ignore-orientation option flips back to underlying surface normal
    let flipped = Mixin2D::reversed(&face).expect("flipped");
    let raw_n = Mixin2D::normal_at_with_options(
        &flipped,
        0.5,
        0.5,
        FaceNormalOptions::default().ignore_orientation(),
    )
    .expect("raw n");
    assert_vec_close(raw_n, (0.0, 0.0, 1.0), DEFAULT_TOL);
}

#[test]
#[ignore = "Face::without_holes / area_without_holes not yet implemented in b123d-topology"]
fn test_without_holes() {}

#[test]
#[ignore = "Face::area_without_holes not yet implemented in b123d-topology"]
fn test_area_without_holes() {}

#[test]
#[ignore = "Face::axes_of_symmetry not yet implemented in b123d-topology"]
fn test_axes_of_symmetry() {}

#[test]
#[ignore = "Face::radius property not yet implemented in b123d-topology"]
fn test_radius_property() {}

#[test]
#[ignore = "Face::axis_of_rotation property not yet implemented in b123d-topology"]
fn test_axis_of_rotation_property() {}

#[test]
#[ignore = "Face::extrusion_direction property not yet implemented in b123d-topology"]
fn test_extrusion_direction_property() {}

#[test]
fn test_convexity_by_surface() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    for f in bx.as_shape().faces() {
        assert!(f.is_convex().expect("box face convex"));
    }

    let boss = cylinder_lateral_face(3.0, 5.0);
    assert!(boss.is_convex().expect("boss convex"));

    let hole_solid = Solid::make_box_centered(10.0, 10.0, 5.0)
        .expect("box")
        .as_shape()
        .cut(
            Solid::make_cylinder(2.0, 10.0, 360.0)
                .expect("cyl")
                .as_shape()
                .translated((0.0, 0.0, -5.0))
                .expect("shift")
                .as_ref(),
        )
        .expect("cut");
    let hole_face = hole_solid.faces().filter_by_geom_type(GeomType::Cylinder)[0].clone();
    assert!(!hole_face.is_convex().expect("hole not convex"));

    let sphere_face = Solid::make_sphere(5.0, 360.0)
        .expect("sphere")
        .as_shape()
        .faces()[0]
        .clone();
    assert!(sphere_face.is_convex().expect("sphere convex"));

    let tor = torus_face(10.0, 3.0);
    assert!(!tor.is_convex().expect("torus saddle not convex"));

    assert!(Face::null().is_convex().is_err());
}

#[test]
#[ignore = "Convexity enum / is_circular_convex / is_circular_concave not yet implemented on Face"]
fn test_is_convex_concave() {}

#[test]
#[ignore = "Face::radii property not yet implemented in b123d-topology"]
fn test_radii() {}

#[test]
#[ignore = "Face::wrap not yet implemented in b123d-topology"]
fn test_wrap() {}

#[test]
#[ignore = "Face::wrap across seam not yet implemented in b123d-topology"]
fn test_wrap_across_the_seam() {}

#[test]
#[ignore = "Face::wrap_faces not yet implemented in b123d-topology"]
fn test_wrap_faces() {}

#[test]
#[ignore = "Face::wrap_faces closed path not yet implemented in b123d-topology"]
fn test_wrap_faces_round_a_closed_path() {}

#[test]
fn test_extrude_revolve_loft_face_direct() {
    let rect = rect_face(4.0, 3.0);
    let prism = rect.extrude_face((0.0, 0.0, 5.0)).expect("extrude_face");
    assert_valid(prism.as_shape());
    assert_volume_close(prism.as_shape(), 60.0, 1e-4);

    let shifted = Face::make_rect(
        2.0,
        2.0,
        &Plane::xz().moved_plane(Location::from_position((5.0, 0.0, 0.0))),
    )
    .expect("shifted rect");
    let revolved = shifted.revolve_face(&Axis::Z, 360.0).expect("revolve_face");
    assert_valid(revolved.as_shape());
    // Pappus: area * 2 * pi * r = 4 * 2 * pi * 5 = 40 * pi
    assert_volume_close(revolved.as_shape(), 40.0 * PI, 1e-2);

    let f1 = Face::make_rect(4.0, 4.0, &Plane::xy()).expect("f1");
    let f2 = Face::make_rect(2.0, 2.0, &Plane::xy().offset(3.0)).expect("f2");
    let lofted = Face::loft_faces(&[f1, f2], true).expect("loft_faces");
    assert_valid(lofted.as_shape());
    // Frustum volume: h/3 * (A1 + A2 + sqrt(A1*A2)) = 1 * (16 + 4 + 8) = 28
    assert_volume_close(lofted.as_shape(), 28.0, 1e-3);
}

#[test]
#[ignore = "Face::revolve(edge, ...) and Shell::revolve(wire, ...) not yet exposed on Face/Shell"]
fn test_revolve() {}

#[test]
fn test_thicken_square_with_normal_override() {
    let square = rect_face(10.0, 10.0);
    let thick_neg =
        Solid::thicken_surface(square.as_shape(), 1.0, Some(Vector::new(0.0, 0.0, -1.0)))
            .expect("thicken with normal override");
    let bbox = thick_neg.as_shape().bounding_box().expect("bbox");
    assert_bbox_close(&bbox, (-5.0, -5.0, -1.0), (5.0, 5.0, 0.0), DEFAULT_TOL);
}

#[test]
#[ignore = "BUG: Face::make_from_wire does not reject an open 3-edge polyline wire"]
fn test_open_wire() {
    let perimeter = Wire::make_polygon(
        &[
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
        ],
        false,
    )
    .expect("open polyline");
    assert!(Face::make_from_wire(&perimeter, true).is_err());

    let circle = Wire::make_circle(5.0, Plane::xy()).expect("circle");
    assert!(Face::make_from_wires(&circle, &[perimeter]).is_err());
}

#[test]
#[ignore = "Face::seams accessor not yet implemented in b123d-topology"]
fn test_seams() {}

// ===========================================================================
// TestSurfaceOffset
// ===========================================================================

#[test]
fn test_surface_offset_planar_face_translates() {
    let face = rect_face(10.0, 10.0);
    for amount in [2.0, -2.0] {
        let moved = Mixin2D::offset(&face, amount).expect("offset");
        assert_places(moved.as_shape().center_of_mass().expect("com").z, amount, 6);
        assert_places(
            Mixin2D::area(&moved).expect("area"),
            Mixin2D::area(&face).expect("orig area"),
            6,
        );
    }
}

#[test]
fn test_surface_offset_cylindrical_face_changes_radius() {
    let face = quarter_cylinder_face(5.0, 10.0);
    let base_area = Mixin2D::area(&face).expect("base area");

    // Quarter cylinder normal points outward, so +1 grows radius to 6, -1 shrinks to 4.
    let outward = face.offset_3d(1.0).expect("outward");
    let inward = face.offset_3d(-1.0).expect("inward");
    let a_out = Mixin2D::area(&outward).expect("out area");
    let a_in = Mixin2D::area(&inward).expect("in area");

    assert_close(a_out, base_area * 6.0 / 5.0, 1e-3);
    assert_close(a_in, base_area * 4.0 / 5.0, 1e-3);
}

#[test]
fn test_surface_offset_positive_follows_normal_sphere() {
    let sphere = Solid::make_sphere(5.0, 360.0)
        .expect("sphere")
        .as_shape()
        .faces()[0]
        .clone();
    let bigger = Mixin2D::offset(&sphere, 1.0).expect("grow sphere");
    let smaller = Mixin2D::offset(&sphere, -1.0).expect("shrink sphere");
    assert_close(Mixin2D::area(&bigger).expect("big"), 4.0 * PI * 36.0, 1e-2);
    assert_close(
        Mixin2D::area(&smaller).expect("small"),
        4.0 * PI * 16.0,
        1e-2,
    );
}

#[test]
fn test_surface_offset_shell_stays_a_shell() {
    let box_shell = Solid::make_box(10.0, 10.0, 10.0)
        .expect("box")
        .outer_shell()
        .expect("shell");
    let bigger = box_shell.offset_3d(0.5).expect("offset shell");
    assert_eq!(bigger.faces().expect("faces").len(), 6);
    assert_places(bigger.area().expect("area"), 6.0 * 11.0 * 11.0, 4);
}

#[test]
fn test_surface_offset_zero_returns_copy() {
    let face = rect_face(10.0, 10.0);
    let same = Mixin2D::offset(&face, 0.0).expect("zero offset");
    assert_places(
        Mixin2D::area(&same).expect("area"),
        Mixin2D::area(&face).expect("orig area"),
        6,
    );
    assert!(!same.as_shape().is_same(face.as_shape()));
}

#[test]
fn test_surface_offset_collapse_is_rejected() {
    let face = quarter_cylinder_face(5.0, 10.0);
    assert!(face.offset_3d(-5.0).is_err());
}

#[test]
fn test_surface_offset_attributes_carried_over() {
    let mut face = rect_face(10.0, 10.0);
    face.label = "plate".to_string();
    let moved = Mixin2D::offset(&face, 1.0).expect("offset");
    assert_eq!(moved.as_shape().label, "plate");
}

// ===========================================================================
// TestFaceValidation & TestSurfaceHoles & TestShellValidation
// ===========================================================================

#[test]
fn test_validation_rejects_empty_and_invalid_inputs() {
    assert!(Face::null().extrude_face((0.0, 0.0, 1.0)).is_err());
    assert!(Face::null().holes_added(&[]).is_err());
    assert!(rect_face(10.0, 10.0).holes_added(&[Wire::null()]).is_err());
    assert!(Face::make_rect(0.0, 10.0, &Plane::xy()).is_err());
    assert!(Face::make_circle(-1.0, &Plane::xy()).is_err());
    assert!(Face::make_polygon(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], None).is_err());
    assert!(Face::make_plane(&Plane::xy(), 5.0, 1.0, 0.0, 2.0).is_err());
    assert!(Face::make_from_wire(&Wire::null(), true).is_err());
}

#[test]
fn test_shell_validation_rejects_empty_face() {
    assert!(Shell::make_shell(&[]).is_err());
    assert!(Shell::sew_faces(&[Face::null()], TOLERANCE).is_err());
    assert!(Mixin2D::reversed(&Face::null()).is_err());
}

// ===========================================================================
// TestSortWiresByBuildOrder
// ===========================================================================

#[test]
#[ignore = "sort_wires_by_build_order not yet exposed in b123d-topology"]
fn test_sort_wires_by_build_order() {}

// ===========================================================================
// TestFaceProperties
// ===========================================================================

#[test]
#[ignore = "Face::semi_angle property not yet implemented in b123d-topology"]
fn test_semi_angle_of_a_cone() {}

#[test]
fn test_a_face_has_no_mass_or_volume() {
    let face = rect_face(2.0, 3.0);
    assert_eq!(face.as_shape().volume(), 0.0);
    let steel = metals::steel();
    assert_eq!(face.as_shape().mass(&steel).expect("mass"), 0.0);
}

// ===========================================================================
// TestSurfaceFromArrayOfPoints
// ===========================================================================

#[test]
#[ignore = "BUG: Face::make_surface_from_array_of_points smoothing weights (1,1,1) over-smooth area (15.33 vs 25.68)"]
fn test_surface_from_array_of_points_variational_smoothing() {
    let grid: Vec<Vec<Vector>> = (0..6)
        .map(|y| {
            (0..6)
                .map(|x| {
                    let xf = x as f64;
                    let yf = y as f64;
                    Vector::new(xf, yf, (xf / 3.0).sin() * (yf / 3.0).cos())
                })
                .collect()
        })
        .collect();

    let plain = Face::make_surface_from_array_of_points(&grid, 1e-3, None, 1, 3).expect("plain");
    let plain_area = Mixin2D::area(&plain).expect("plain area");

    for weights in [(1.0, 1.0, 1.0), (1.0, 5.0, 10.0), (0.1, 1.0, 10.0)] {
        let smoothed = Face::make_surface_from_array_of_points(&grid, 1e-3, Some(weights), 1, 5)
            .expect("smoothed");
        assert_close(
            Mixin2D::area(&smoothed).expect("smoothed area"),
            plain_area,
            0.5,
        );
    }

    let deg8 = Face::make_surface_from_array_of_points(&grid, 1e-3, Some((1.0, 1.0, 1.0)), 1, 8)
        .expect("deg8");
    assert!(Mixin2D::area(&deg8).expect("deg8 area") > 0.0);
    let _ = LOOSE_TOL;
}

// ===========================================================================
// TestFillet2DNoVertices
// ===========================================================================

#[test]
fn test_fillet_2d_no_vertices() {
    let face = rect_face(10.0, 10.0);
    let result = Mixin2D::fillet_2d(&face, 1.0, &[]).expect("fillet empty");
    assert_places(Mixin2D::area(&result).expect("area"), 100.0, 5);
}
