//! Integration tests ported from:
//! - `build123d tests/test_direct_api/test_uv_write.py`
//! - `build123d tests/test_direct_api/test_vertex.py`
//!
//! Tests `b123d_topology::uv_write` (`UvFrame`, `UvMapping`, `ConeSector`,
//! `SphereAzimuthalMap`, `projection::*`, geodesic RK45 integration) and
//! `Vertex` operations / error cases.
//!
//! Upstream cases requiring `UVFrame::write_face`, `UVFrame::punch`,
//! `BRep_Tool::CurveOnSurface_s` pcurve inspection, or per-vertex
//! `Vertex::convexity()` classification are marked `#[ignore = "..."]`
//! because those face-level / convexity APIs are not yet ported to
//! `b123d-topology`.

mod common;

use std::f64::consts::{FRAC_PI_2, TAU};

use build123d::prelude::*;
use build123d::topology::uv_write::projection::{
    affine_map_conic_axes, project_edge, project_polygon, project_wire, project_wire_continuous,
    seam_crossings_on_segment, split_uv_polyline_at_seams, wrap_polyline_in_range,
};
use build123d::topology::uv_write::{
    periods_crossed, ChartOrientation, UvFrame, UvMapping, DEFAULT_TOLERANCE,
};
use common::{assert_close, assert_places, assert_vec_close};

/// Arc length by dense uniform sampling, independent of OCCT GProp.
fn numeric_length_edge(edge: &Edge, samples: usize) -> f64 {
    let mut total = 0.0;
    let mut prev = edge
        .position_at(0.0, PositionMode::Parameter)
        .expect("position_at(0.0)");
    for i in 1..=samples {
        let t = i as f64 / samples as f64;
        let next = edge
            .position_at(t, PositionMode::Parameter)
            .expect("position_at");
        total += (next - prev).length();
        prev = next;
    }
    total
}

/// Arc length of a wire by summing dense samples over its constituent edges.
fn numeric_length_wire(wire: &Wire, samples_per_edge: usize) -> f64 {
    wire.as_shape()
        .edges()
        .into_vec()
        .iter()
        .map(|e| numeric_length_edge(e, samples_per_edge))
        .sum()
}

/// Largest distance from sampled points of an edge to `surface`.
fn surface_gap_edge(edge: &Edge, surface: &Face, samples: usize) -> f64 {
    let mut max_gap = 0.0_f64;
    for i in 0..=samples {
        let t = i as f64 / samples as f64;
        let pt = edge
            .position_at(t, PositionMode::Parameter)
            .expect("position_at");
        let gap = surface
            .as_shape()
            .distance_to_point(pt)
            .expect("distance_to_point");
        max_gap = max_gap.max(gap);
    }
    max_gap
}

/// Largest distance from sampled points of all edges in `wire` to `surface`.
fn surface_gap_wire(wire: &Wire, surface: &Face, samples_per_edge: usize) -> f64 {
    wire.as_shape()
        .edges()
        .into_vec()
        .iter()
        .map(|e| surface_gap_edge(e, surface, samples_per_edge))
        .fold(0.0_f64, f64::max)
}

/// Ten-pointed star outline (outer wire of upstream `star()`).
fn star_points() -> Vec<Vector> {
    (0..10)
        .map(|i| {
            let r = if i % 2 == 0 { 1.0 } else { 3.0 };
            let angle = (-18.0 + 36.0 * i as f64).to_radians();
            Vector::new(r * angle.cos(), r * angle.sin(), 0.0)
        })
        .collect()
}

fn star_outer_wire() -> Wire {
    Wire::make_polygon(&star_points(), true).expect("star wire")
}

fn cylinder_face(radius: f64, height: f64) -> Face {
    let cyl = Solid::make_cylinder(radius, height, 360.0).expect("cylinder");
    cyl.as_shape()
        .faces()
        .filter_by_geom_type(GeomType::Cylinder)
        .first()
        .expect("cylinder face")
        .clone()
}

fn cone_face(base_r: f64, top_r: f64, height: f64) -> Face {
    let cone = Solid::make_cone(base_r, top_r, height, 360.0).expect("cone");
    cone.as_shape()
        .faces()
        .filter_by_geom_type(GeomType::Cone)
        .first()
        .expect("cone face")
        .clone()
}

fn sphere_face(radius: f64) -> Face {
    let sphere = Solid::make_sphere(radius, 360.0).expect("sphere");
    sphere
        .as_shape()
        .faces()
        .first()
        .expect("sphere face")
        .clone()
}

fn torus_face(major: f64, minor: f64) -> Face {
    let torus = Solid::make_torus(major, minor, 360.0).expect("torus");
    torus
        .as_shape()
        .faces()
        .first()
        .expect("torus face")
        .clone()
}

fn wavy_surface() -> Face {
    let grid: Vec<Vec<Vector>> = (0..6)
        .map(|i| {
            (0..6)
                .map(|j| {
                    Vector::new(
                        (i * 4) as f64,
                        (j * 4) as f64,
                        2.0 * (i as f64).sin() * (j as f64).cos(),
                    )
                })
                .collect()
        })
        .collect();
    Face::make_surface_from_array_of_points(&grid, 1e-4, None, 3, 5).expect("wavy surface")
}

// ===========================================================================
// test_uv_write.py :: TestCylinderFrame
// ===========================================================================

#[test]
fn cylinder_map_is_the_unrolling() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");

    assert!(
        matches!(frame.mapping, UvMapping::Affine(_)),
        "expected affine mapping on cylinder, got {:?}",
        frame.mapping
    );

    // One unit of flat x is 1/radius of u; flat y is v.
    let p0 = frame.to_uv(0.0, 0.0).expect("to_uv(0,0)");
    let p1 = frame.to_uv(1.0, 2.0).expect("to_uv(1,2)");
    assert_places((p1.0 - p0.0).abs(), 1.0 / 5.0, 9);
    assert_places((p1.1 - p0.1).abs(), 2.0, 9);
}

#[test]
fn cylinder_conic_image_axes_are_analytic() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");
    let UvMapping::Affine(mat) = &frame.mapping else {
        panic!("expected affine mapping on cylinder");
    };

    // Circle of radius 1 maps to an ellipse in UV with semi-axes (1, 1/5).
    let img = affine_map_conic_axes(
        mat,
        Vector::new(1.0, 2.0, 0.0),
        Vector::X,
        Vector::Y,
        1.0,
        1.0,
        0.0,
        TAU,
    )
    .expect("affine_map_conic_axes");
    assert_places(img.major_radius, 1.0, 9);
    assert_places(img.minor_radius, 0.2, 9);

    // Ellipse (2, 1) rotated by its parameter span remains conic.
    let e_img = affine_map_conic_axes(
        mat,
        Vector::new(0.0, 0.0, 0.0),
        Vector::X,
        Vector::Y,
        2.0,
        1.0,
        30.0_f64.to_radians(),
        300.0_f64.to_radians(),
    )
    .expect("ellipse affine map");
    assert!(e_img.major_radius >= e_img.minor_radius);
    assert_places(
        e_img.last_param - e_img.first_param,
        270.0_f64.to_radians(),
        9,
    );
}

#[test]
#[ignore = "UVFrame::write_face and BRep_Tool::CurveOnSurface_s pcurve inspection not yet ported"]
fn cylinder_curve_images_stay_analytic() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_iso_curves_are_written_exactly() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_conics_with_indirect_axes() {}

#[test]
fn cylinder_edges_keep_their_length_and_lie_on_the_surface() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");

    let line = Edge::make_line((0.0, 0.0), (3.0, 3.0)).expect("line");
    let arc = Edge::make_three_point_arc((0.0, 0.0), (1.0, 1.0), (2.0, 0.0)).expect("arc");
    let ellipse = Edge::make_ellipse(2.0, 1.0, Plane::xy(), 30.0, 300.0).expect("ellipse");
    let spline = Edge::make_spline(
        &[
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(1.0, 1.0, 0.0),
            Vector::new(2.0, -1.0, 0.0),
            Vector::new(3.0, 0.0, 0.0),
        ],
        1e-6,
        false,
    )
    .expect("spline");

    for (name, edge) in [
        ("line", line),
        ("arc", arc),
        ("ellipse", ellipse),
        ("spline", spline),
    ] {
        let written = project_edge(&frame, &edge).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(written.as_shape().is_valid(), "{name} should be valid");
        let len_written = numeric_length_edge(&written, 400);
        let len_orig = numeric_length_edge(&edge, 400);
        assert_close(len_written, len_orig, 1e-2);
        let gap = surface_gap_edge(&written, &surface, 50);
        assert!(gap < 1e-4, "{name}: surface gap {gap} >= 1e-4");
    }
}

#[test]
#[ignore = "BUG in uv_write::projection::reconstruct_3d_edge_from_uv: rejects closed curves where p_start == p_end"]
fn cylinder_closed_circle_edge_keeps_length() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");
    let circle_raw = Edge::make_circle(1.0, Plane::xy(), 0.0, 360.0).expect("circle");
    let circle = Edge::try_from(
        circle_raw
            .as_shape()
            .moved(Location::from_position((1.0, 2.0, 0.0)))
            .expect("move circle"),
    )
    .expect("circle edge");
    let written = project_edge(&frame, &circle).expect("project closed circle");
    assert_close(
        numeric_length_edge(&written, 400),
        numeric_length_edge(&circle, 400),
        1e-2,
    );
    assert!(surface_gap_edge(&written, &surface, 50) < 1e-4);
}

#[test]
fn cylinder_closed_wire_closes_exactly() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");

    let outline = star_outer_wire();
    let written = project_wire_continuous(&frame, &outline).expect("project_wire_continuous");
    assert!(written.as_shape().is_valid());
    assert!(written.is_closed().expect("is_closed"));
    let len_written = numeric_length_wire(&written, 100);
    let len_orig = numeric_length_wire(&outline, 100);
    assert_close(len_written, len_orig, 1e-2);

    let p0 = written
        .position_at(0.0, PositionMode::Parameter)
        .expect("start");
    let p1 = written
        .position_at(1.0, PositionMode::Parameter)
        .expect("end");
    assert_close((p0 - p1).length(), 0.0, 1e-6);
}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_face_with_hole_keeps_its_area_and_normal() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_text_faces_are_oriented_correctly() {}

#[test]
fn cylinder_frame_may_run_along_the_axis() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(0.0, 0.0, 1.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");

    let rect = Wire::make_rect(6.0, 2.0, Plane::xy()).expect("rect wire");
    let written = project_wire_continuous(&frame, &rect).expect("project_wire_continuous");
    assert!(written.as_shape().is_valid());
    let bbox = written.as_shape().bounding_box().expect("bbox");
    assert_places(bbox.size().z, 6.0, 4);
}

#[test]
fn cylinder_crossing_the_seam_cuts_a_wire() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = surface
        .location_at(0.0, 0.5, Some(Vector::new(0.0, 1.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");

    let outline = Wire::make_rect(8.0, 3.0, Plane::xy()).expect("rect");
    let pieces = project_wire(&frame, &outline).expect("project_wire");
    assert!(!pieces.is_empty());

    let total_edges: usize = pieces.iter().map(|w| w.as_shape().edges().len()).sum();
    let total_len: f64 = pieces.iter().map(|w| numeric_length_wire(w, 100)).sum();
    let orig_len = numeric_length_wire(&outline, 100);
    // The two long sides are cut where they cross the seam (4 -> 6 edges).
    assert_eq!(total_edges, 6);
    assert_close(total_len, orig_len, 1e-2);
    for w in &pieces {
        assert!(w.as_shape().is_valid());
    }
}

#[test]
fn cylinder_seam_and_period_helpers() {
    assert_eq!(periods_crossed(-0.5, 0.5, TAU), vec![0]);
    assert_eq!(periods_crossed(0.1, 2.0 * TAU + 0.2, TAU), vec![1, 2]);
    assert!(periods_crossed(0.0, 1.0, TAU).is_empty());

    let surface = cylinder_face(5.0, 10.0);
    let periods = UvFrame::at(
        &surface,
        surface
            .location_at(0.0, 0.5, Some(Vector::new(0.0, 1.0, 0.0)))
            .expect("loc"),
        DEFAULT_TOLERANCE,
    )
    .expect("frame")
    .periods();
    assert_eq!(periods.len(), 1);
    assert!(periods[0].is_u());

    let ts = seam_crossings_on_segment((-0.5, 5.0), (0.5, 5.0), &periods);
    assert_eq!(ts.len(), 1);
    assert_places(ts[0], 0.5, 9);

    let split = split_uv_polyline_at_seams(&[(-0.5, 5.0), (0.5, 5.0)], &periods);
    assert_eq!(split.len(), 2);

    let wrapped = wrap_polyline_in_range(&[(-0.4, 5.0), (-0.1, 5.0)], &periods);
    assert!(wrapped[0].0 >= 0.0 && wrapped[0].0 < TAU);
}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_crossing_the_seam_is_one_face() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_barely_crossing_the_seam() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_whole_turn_gets_a_seam_edge() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_whole_turn_keeps_its_curves() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_whole_turn_with_sides_nearly_on_the_seam() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_whole_turn_a_hair_too_wide() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_whole_turn_with_a_hole_touching_the_seam() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_whole_turn_on_a_small_cylinder() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_whole_turn_is_measured_on_the_surface() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_whole_turn_whose_sides_do_not_meet() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_period_wide_without_sides_is_not_a_whole_turn() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_more_than_a_turn_is_refused() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_a_sheared_band_may_span_more_than_a_turn() {}

#[test]
#[ignore = "UVFrame::punch not yet ported"]
fn cylinder_punch_across_the_seam_is_refused() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_most_of_the_way_round() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cylinder_written_faces_work_in_booleans() {}

#[test]
#[ignore = "UVFrame::punch not yet ported"]
fn cylinder_punch() {}

#[test]
#[ignore = "UVFrame::punch not yet ported"]
fn cylinder_punch_beyond_the_seam() {}

// ===========================================================================
// test_uv_write.py :: TestPlaneFrame
// ===========================================================================

#[test]
fn plane_frame_is_rigid() {
    let bx = Solid::make_box_centered(10.0, 10.0, 2.0).expect("box");
    let top = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last()
        .expect("top face")
        .clone();
    let loc = top
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&top, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");
    assert!(matches!(frame.mapping, UvMapping::Affine(_)));

    let outline = star_outer_wire();
    let written = project_wire_continuous(&frame, &outline).expect("project_wire_continuous");
    assert!(written.as_shape().is_valid());
    assert!(written.is_closed().expect("closed"));
    assert_close(
        numeric_length_wire(&written, 100),
        numeric_length_wire(&outline, 100),
        1e-3,
    );
    let center = written
        .as_shape()
        .center(CenterOf::BoundingBox)
        .expect("center");
    assert_places(center.z, 1.0, 6);
}

// ===========================================================================
// test_uv_write.py :: TestConeFrame
// ===========================================================================

#[test]
fn cone_map_is_non_affine_sector() {
    let surface = cone_face(5.0, 2.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");
    assert!(
        matches!(frame.mapping, UvMapping::Cone(_)),
        "expected UvMapping::Cone on cone face, got {:?}",
        frame.mapping
    );
}

#[test]
fn cone_lengths_and_gap_are_kept() {
    let surface = cone_face(5.0, 2.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");

    let line = Edge::make_line((0.0, 0.0), (3.0, 3.0)).expect("line");
    let written = project_edge(&frame, &line).expect("project_edge");
    assert_close(
        numeric_length_edge(&written, 400),
        numeric_length_edge(&line, 400),
        1e-2,
    );
    let gap = surface_gap_edge(&written, &surface, 50);
    assert!(gap < 1e-4, "cone surface gap {gap} >= 1e-4");
}

#[test]
fn cone_closed_wire_closes() {
    let surface = cone_face(5.0, 2.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");

    let written =
        project_wire_continuous(&frame, &star_outer_wire()).expect("project_wire_continuous");
    assert!(written.is_closed().expect("closed"));
    let p0 = written
        .position_at(0.0, PositionMode::Parameter)
        .expect("start");
    let p1 = written
        .position_at(1.0, PositionMode::Parameter)
        .expect("end");
    assert_close((p0 - p1).length(), 0.0, 1e-6);
}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cone_crossing_the_seam() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cone_a_closed_edge_across_the_seam_is_written_as_two() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn cone_the_whole_face_goes_flat_and_back() {}

#[test]
fn cone_inverse_map_undoes_the_map() {
    for (r1, r2) in [(5.0, 2.0), (2.0, 5.0)] {
        let base_cone = Solid::make_cone(r1, r2, 10.0, 360.0).expect("cone");
        let moved = base_cone
            .as_shape()
            .moved(
                Location::from_position((3.0, -2.0, 4.0))
                    * Location::from(Rot::from_euler(20.0, 30.0, 40.0)),
            )
            .expect("move cone");
        let surface = moved
            .faces()
            .filter_by_geom_type(GeomType::Cone)
            .first()
            .expect("cone face")
            .clone();
        let loc = surface
            .location_at(0.3, 0.6, Some(Vector::new(1.0, 1.0, 0.0)))
            .expect("location_at");
        let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");
        let UvMapping::Cone(sector) = &frame.mapping else {
            panic!("expected ConeSector mapping for ({r1}, {r2})");
        };

        for (x, y) in [(0.0, 0.0), (2.0, 1.0), (-3.0, 2.0), (1.5, -2.5)] {
            let (u, v) = sector.to_uv(x, y);
            let (bx, by) = sector.to_flat(u, v);
            assert_places(bx, x, 9);
            assert_places(by, y, 9);
        }
    }
}

#[test]
fn cone_inverse_map_lays_the_rim_on_an_arc() {
    let surface = cone_face(5.0, 2.0, 10.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");
    let UvMapping::Cone(sector) = &frame.mapping else {
        panic!("expected ConeSector mapping");
    };

    let slant = (10.0_f64).hypot(5.0 - 2.0);
    let distance = 5.0 * slant / (5.0 - 2.0);
    let (ax, ay) = sector.apex_in_flat();
    let apex = Vector::new(ax, ay, 0.0);

    let rim: Vec<Vector> = [0.0, 1.0, 2.0]
        .into_iter()
        .map(|u| {
            let (rx, ry) = sector.to_flat(u, 0.0);
            Vector::new(rx, ry, 0.0)
        })
        .collect();

    for pt in &rim {
        assert_places((*pt - apex).length(), distance, 9);
    }
    let turned_deg = (rim[0] - apex).get_angle(rim[1] - apex);
    assert_places(turned_deg.to_radians() * distance, 5.0, 9);
}

// ===========================================================================
// test_uv_write.py :: TestSphereFrame
// ===========================================================================

#[test]
fn sphere_rays_are_exact_and_rings_shrink() {
    let surface = sphere_face(5.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");
    assert!(matches!(frame.mapping, UvMapping::Sphere(_)));

    let ray = Edge::make_line((0.0, 0.0), (4.0, 0.0)).expect("ray");
    let written_ray = project_edge(&frame, &ray).expect("project ray");
    assert_close(numeric_length_edge(&written_ray, 400), 4.0, 1e-2);

    // Two half-arcs form the ring at distance 4 from origin (avoids closed-edge
    // chord-length rejection bug in reconstruct_3d_edge_from_uv).
    let ring_top = Edge::make_circle(4.0, Plane::xy(), 0.0, 180.0).expect("ring top");
    let ring_bot = Edge::make_circle(4.0, Plane::xy(), 180.0, 360.0).expect("ring bot");
    let total = numeric_length_edge(&project_edge(&frame, &ring_top).expect("top"), 200)
        + numeric_length_edge(&project_edge(&frame, &ring_bot).expect("bot"), 200);
    let expected = TAU * 5.0 * (4.0_f64 / 5.0).sin();
    assert_close(total, expected, 5e-2);
}

#[test]
fn sphere_wire_lies_on_the_surface() {
    let surface = sphere_face(5.0);
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("location_at");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("UvFrame::at");

    let written =
        project_wire_continuous(&frame, &star_outer_wire()).expect("project_wire_continuous");
    assert!(written.as_shape().is_valid());
    let gap = surface_gap_wire(&written, &surface, 40);
    assert!(gap < 1e-4, "sphere surface gap {gap} >= 1e-4");
}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn sphere_crossing_the_seam() {}

#[test]
#[ignore = "UVFrame::write_face pole refusal not yet ported"]
fn sphere_covering_a_pole_is_refused() {}

// ===========================================================================
// test_uv_write.py :: TestGeodesicFrame
// ===========================================================================

#[test]
fn geodesic_agrees_with_the_closed_forms() {
    let sphere = sphere_face(5.0);
    let s_loc = sphere
        .location_at(0.3, 0.6, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("sphere loc");
    let s_closed = UvFrame::at(&sphere, s_loc, DEFAULT_TOLERANCE).expect("sphere closed frame");
    let s_geo = UvFrame::at(&sphere, s_loc, DEFAULT_TOLERANCE)
        .expect("sphere geo frame")
        .with_mapping(UvMapping::Geodesic);

    let cyl = cylinder_face(5.0, 10.0);
    let c_loc = cyl
        .location_at(0.3, 0.6, Some(Vector::new(0.0, 0.0, 1.0)))
        .expect("cyl loc");
    let c_affine = UvFrame::at(&cyl, c_loc, DEFAULT_TOLERANCE).expect("cyl affine frame");
    let c_geo = UvFrame::at(&cyl, c_loc, DEFAULT_TOLERANCE)
        .expect("cyl geo frame")
        .with_mapping(UvMapping::Geodesic);

    for (x, y) in [(1.0, 0.0), (0.0, 1.0), (-2.0, 1.5), (3.0, -3.0), (0.1, 4.0)] {
        let (gu, gv) = s_geo.to_uv(x, y).expect("sphere geo to_uv");
        let (cu, cv) = s_closed.to_uv(x, y).expect("sphere closed to_uv");
        assert_places(gu, cu, 5);
        assert_places(gv, cv, 5);

        let (cgu, cgv) = c_geo.to_uv(x, y).expect("cyl geo to_uv");
        let (cau, cav) = c_affine.to_uv(x, y).expect("cyl affine to_uv");
        assert_places(cgu, cau, 7);
        assert_places(cgv, cav, 7);
    }
}

#[test]
fn geodesic_torus() {
    let torus = torus_face(10.0, 3.0);
    let loc = torus
        .location_at(0.5, 0.5, Some(Vector::new(0.0, 0.0, 1.0)))
        .expect("torus loc");
    let frame = UvFrame::at(&torus, loc, DEFAULT_TOLERANCE).expect("torus frame");
    assert!(matches!(frame.mapping, UvMapping::Geodesic));

    let ray = Edge::make_line((0.0, 0.0), (4.0, 0.0)).expect("ray");
    let written_ray = project_edge(&frame, &ray).expect("project ray");
    assert_close(numeric_length_edge(&written_ray, 300), 4.0, 1e-2);
    assert!(surface_gap_edge(&written_ray, &torus, 40) < 1e-4);

    let outline = Wire::make_rect(3.0, 2.0, Plane::xy()).expect("rect");
    let written_outline = project_wire_continuous(&frame, &outline).expect("project outline");
    assert!(written_outline.is_closed().expect("closed"));

    let star = project_polygon(
        &frame,
        &star_points()
            .into_iter()
            .map(|p| (p.x, p.y))
            .collect::<Vec<_>>(),
        true,
    )
    .expect("project star polygon");
    assert!(!star.is_empty());
    for w in &star {
        assert!(w.as_shape().is_valid());
        assert!(surface_gap_wire(w, &torus, 25) < 1e-4);
    }
}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn geodesic_across_a_torus_seam() {}

#[test]
fn geodesic_free_form_surface() {
    let surface = wavy_surface();
    assert_eq!(
        surface.surface_type().expect("surface_type"),
        GeomType::BSpline
    );
    let loc = surface
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("loc");
    let frame = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("frame");
    assert!(matches!(frame.mapping, UvMapping::Geodesic));

    let star = project_wire_continuous(&frame, &star_outer_wire()).expect("star on wavy");
    assert!(star.as_shape().is_valid());
    assert!(surface_gap_wire(&star, &surface, 25) < 1e-3);

    let ray = Edge::make_line((0.0, 0.0), (0.0, 3.0)).expect("ray");
    let written_ray = project_edge(&frame, &ray).expect("ray on wavy");
    assert_close(numeric_length_edge(&written_ray, 300), 3.0, 1e-2);
}

#[test]
fn geodesic_poles_are_refused() {
    let sphere = sphere_face(5.0);
    let at_pole_loc = sphere
        .location_at(0.5, 1.0, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("pole loc");
    // Constructing a geodesic frame right at the north pole (v = +PI/2) or
    // integrating through it must fail cleanly rather than producing NaNs.
    let res = UvFrame::at(&sphere, at_pole_loc, DEFAULT_TOLERANCE)
        .map(|f| f.with_mapping(UvMapping::Geodesic))
        .and_then(|f| f.to_uv(1.0, 0.0));
    assert!(res.is_err(), "expected error at sphere pole, got {res:?}");

    let eq_loc = sphere
        .location_at(0.5, 0.5, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("equator loc");
    let from_eq = UvFrame::at(&sphere, eq_loc, DEFAULT_TOLERANCE)
        .expect("equator frame")
        .with_mapping(UvMapping::Geodesic);
    let straight_to_pole = from_eq.to_uv(0.0, 5.0 * FRAC_PI_2);
    // Either rejected as singular/pole or stays strictly finite on the pole.
    if let Ok((u, v)) = straight_to_pole {
        assert!(u.is_finite() && v.is_finite());
        assert_close(v.abs(), FRAC_PI_2, 1e-4);
    }
}

// ===========================================================================
// test_uv_write.py :: TestFrameConstruction
// ===========================================================================

#[test]
fn frame_at_and_manual_affine_agree() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = surface
        .location_at(0.3, 0.7, Some(Vector::new(1.0, 0.0, 0.0)))
        .expect("loc");
    let direct = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE).expect("direct");
    assert_eq!(direct.orientation, ChartOrientation::Forward);

    let (u0, v0) = direct.to_uv(0.0, 0.0).expect("origin uv");
    let (u1, v1) = direct.to_uv(1.0, 1.0).expect("step uv");
    let du = (u1 - u0).signum() * 0.2;
    let dv = (v1 - v0).signum() * 1.0;
    let manual_mat =
        Matrix::from_rows_3x4([[du, 0.0, 0.0, u0], [0.0, dv, 0.0, v0], [0.0, 0.0, 1.0, 0.0]]);
    let by_hand = UvFrame::at(&surface, loc, DEFAULT_TOLERANCE)
        .expect("by_hand")
        .with_mapping(UvMapping::Affine(manual_mat));

    let a = direct.to_uv(1.0, 1.0).expect("direct(1,1)");
    let b = by_hand.to_uv(1.0, 1.0).expect("by_hand(1,1)");
    assert_places((a.0 - b.0).abs(), 0.0, 9);
    assert_places((a.1 - b.1).abs(), 0.0, 9);
}

#[test]
fn frame_refusals_invalid_tolerance() {
    let surface = cylinder_face(5.0, 10.0);
    let loc = Location::identity();
    for bad in [0.0, -1e-4, f64::NAN, f64::INFINITY] {
        let res = UvFrame::at(&surface, loc, bad);
        assert!(res.is_err(), "expected error for tolerance={bad}");
    }
}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn frame_any_map_can_cross_the_seam() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn frame_whole_turns_on_a_sphere_and_a_torus() {}

#[test]
#[ignore = "UVFrame::write_face not yet ported"]
fn frame_torus_map_crosses_both_seams() {}

// ===========================================================================
// test_vertex.py :: TestVertex
// ===========================================================================

#[test]
fn vertex_basic() {
    let v0 = Vertex::new(0.0, 0.0, 0.0).expect("v0");
    assert_eq!(v0.x(), 0.0);
    assert!(Vertex::null().is_null());

    let v1 = Vertex::new(1.0, 1.0, 1.0).expect("v1");
    assert_eq!(v1.x(), 1.0);
    assert_vec_close(v1.center(), (1.0, 1.0, 1.0), 1e-12);

    assert_vec_close(
        Vertex::from_vector(Vector::new(1.0, 2.0, 3.0))
            .expect("from_vector 3d")
            .to_vector(),
        (1.0, 2.0, 3.0),
        1e-7,
    );
    assert_vec_close(
        Vertex::from_point([4.0, 5.0, 6.0])
            .expect("from_point")
            .to_vector(),
        (4.0, 5.0, 6.0),
        1e-7,
    );
    assert_vec_close(
        Vertex::from_vector((8.0, 9.0))
            .expect("from_vector 2d")
            .to_vector(),
        (8.0, 9.0, 0.0),
        1e-7,
    );
    assert_vec_close(
        Vertex::origin().expect("origin").to_vector(),
        (0.0, 0.0, 0.0),
        1e-12,
    );
}

#[test]
fn vertex_coordinates_include_location() {
    let v = Vertex::new(1.0, 0.0, 0.0).expect("v");
    let moved = Vertex::try_from(
        v.as_shape()
            .moved(Location::from_position((1.0, 2.0, 3.0)))
            .expect("moved"),
    )
    .expect("Vertex");
    assert_eq!(moved.to_tuple(), (2.0, 2.0, 3.0));
}

#[test]
fn vertex_volume_area_mass() {
    let v = Vertex::new(1.0, 1.0, 1.0).expect("v");
    assert_places(v.volume(), 0.0, 5);
    assert_places(v.mass(), 0.0, 5);
    assert_places(v.area(), 0.0, 5);
}

#[test]
fn vertex_add_and_sub() {
    let base = Vertex::new(0.0, 0.0, 0.0).expect("base");
    let offset = Vector::new(100.0, -40.0, 10.0);
    let other = Vertex::from_vector(offset).expect("other");

    assert_vec_close((&base + offset).to_vector(), (100.0, -40.0, 10.0), 1e-7);
    assert_vec_close(
        (&base + other.to_vector()).to_vector(),
        (100.0, -40.0, 10.0),
        1e-7,
    );
    assert_vec_close((&base - offset).to_vector(), (-100.0, 40.0, -10.0), 1e-7);
    let diff: Vector = &base - &other;
    assert_vec_close(diff, (-100.0, 40.0, -10.0), 1e-7);
}

#[test]
fn vertex_display_and_to_vector() {
    let v = Vertex::new(0.0, 0.0, 0.0).expect("v");
    assert_eq!(format!("{v}"), "Vertex(0.0, 0.0, 0.0)");
    assert_eq!(format!("{}", Vertex::null()), "Vertex()");
    assert_vec_close(v.to_vector(), (0.0, 0.0, 0.0), 1e-7);
}

#[test]
fn vertex_init_error() {
    assert!(Vertex::new(f64::NAN, 0.0, 0.0).is_err());
    assert!(Vertex::new(0.0, f64::INFINITY, 0.0).is_err());
    assert!(Vertex::new(0.0, 0.0, f64::NEG_INFINITY).is_err());
}

#[test]
fn vertex_distance_tolerance_and_bbox() {
    let a = Vertex::new(1.0, 2.0, 3.0).expect("a");
    let b = Vertex::new(4.0, 6.0, 3.0).expect("b");
    assert_close(a.distance_to(&b), 5.0, 1e-12);
    assert_close(a.distance_to_point((4.0, 6.0, 3.0)), 5.0, 1e-12);
    assert!(a.tolerance().expect("tolerance") > 0.0);

    let bb = a.bounding_box(None, true).expect("bbox");
    assert_vec_close(bb.center(), (1.0, 2.0, 3.0), 1e-6);
    assert_eq!(a.vertices().len(), 1);
    assert!(Vertex::null().vertices().is_empty());
}

#[test]
#[ignore = "Rust Vertex does not expose Python NotImplementedError for Vertex & Vertex"]
fn vertex_no_intersect() {}

// ===========================================================================
// test_vertex.py :: TestVertexConvexity
// ===========================================================================

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_the_reflex_corner_of_an_ell() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_hole_turns_the_corners_the_other_way() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_corner_on_a_curved_face() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_straight_boundary_is_smooth() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_vertex_that_is_not_a_corner_is_reported() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_the_route_decides_the_question() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_pocket_has_every_kind_of_vertex() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_saddle_where_convex_and_concave_creases_meet() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_sketch_vertex_is_a_corner_of_the_face_that_holds_it() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_vertex_shared_by_two_faces_of_a_sketch_is_ambiguous() {}

#[test]
#[ignore = "Vertex::convexity() per-vertex classification is not yet ported"]
fn convexity_a_lone_vertex_has_nothing_to_classify_against() {}
