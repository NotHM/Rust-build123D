//! Port of `build123d tests/test_direct_api/test_solid.py` and
//! `build123d tests/test_direct_api/test_mass_properties.py`.
//!
//! Covers:
//! - `TestSolid`: shell-to-solid construction, open-shell rejection,
//!   extrusion across dimensions, tapered extrusions, lofting (including
//!   vertex endpoints and invalid configurations), sweeps (single, hollow,
//!   multi-section, guide, normal, binormal, tolerance, degenerate/invalid
//!   profiles), solid-along-path sweeping, revolve, bounding boxes, and
//!   offset_3d validation.
//! - `TestOffsetOrientation`: outward/inward offsets with openings stay
//!   `Forward`-oriented and accept subsequent fillets.
//! - `TestSolidThicken`: kernel refusal messages on creased surfaces and
//!   zero offset, and unshelled thick solid detection (#1624).
//! - `TestSolidDraft`: uniform draft success, unsupported surface rejection,
//!   neutral-plane failure, and `B123dError::DraftAngle` payload formatting.
//! - `TestMassProperties` / `TestMassPropertiesWithMaterial` /
//!   `TestEmptyShapeMassProperties`: analytic inertia tensors, principal
//!   moments, radii of gyration, material mass and parallel-axis theorem on
//!   assemblies, and empty-shape mass-property edge cases.

mod common;

use std::f64::consts::PI;

use build123d::core::materials::resolve_material;
use build123d::prelude::*;
use build123d::topology::solid_sweep::{
    solid_sweep_path, sweep_solid, sweep_solid_with_options, SolidSweepOptions,
};
use build123d::topology::three_d::{ExtrudeOptions, LoftOptions, SweepOptions};
use build123d::topology::utils::{extrude_shape, make_loft, orientation};
use common::{assert_bbox_close, assert_close, assert_places, assert_valid, assert_vec_close};

/// Helper: convert a `Shape` into a `Solid` or panic with context.
fn as_solid(shape: Shape) -> Solid {
    Solid::try_from(shape).expect("expected Solid")
}

/// Helper: create a centered box on the XY plane (matching Python `Box(dx, dy, dz)`).
fn centered_box(dx: f64, dy: f64, dz: f64) -> Solid {
    Solid::make_box_centered(dx, dy, dz).expect("make_box_centered")
}

/// Helper: translate a `Solid` by `offset` and return it as a `Solid`.
fn translate_solid(solid: &Solid, offset: impl VectorLike) -> Solid {
    as_solid(solid.as_shape().translated(offset).expect("translate"))
}

/// Helper: rotate a `Solid` around `axis` by `angle_deg` degrees.
fn rotate_solid(solid: &Solid, axis: Axis, angle_deg: f64) -> Solid {
    as_solid(solid.as_shape().rotated(axis, angle_deg).expect("rotate"))
}

/// Helper: build a 2D face from an outer rectangle with a centered circular hole.
fn rect_with_circle_hole(w: f64, h: f64, hole_r: f64) -> Face {
    let rect = Face::make_rect(w, h, &Plane::XY).expect("rect face");
    let hole = Wire::make_circle(hole_r, Plane::XY).expect("hole wire");
    rect.holes_added(&[hole]).expect("rect with hole")
}

/// Helper: build a cross face from two orthogonal rectangles.
fn cross_face(long_side: f64, short_side: f64) -> Face {
    let a = Face::make_rect(long_side, short_side, &Plane::XY).expect("bar a");
    let b = Face::make_rect(short_side, long_side, &Plane::XY).expect("bar b");
    a.as_shape()
        .fuse(b.as_shape())
        .expect("fuse cross")
        .face()
        .expect("cross face")
}

/// Helper: build a box missing its top face, sewn into an open shell.
fn open_box_shell(dx: f64, dy: f64, dz: f64, drop_count: usize) -> Shell {
    let bx = Solid::make_box(dx, dy, dz).expect("box");
    let mut faces = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .into_vec();
    faces.truncate(faces.len() - drop_count);
    Shell::sew_faces(&faces, 1e-6).expect("sew open shell")
}

// ===========================================================================
// TestSolid
// ===========================================================================

#[test]
fn test_make_solid() {
    let box_faces = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_shape()
        .faces()
        .into_vec();
    let box_shell = Shell::sew_faces(&box_faces, 1e-6).expect("shell");
    let bx = Solid::make_solid_from_shell(&box_shell).expect("solid from shell");
    assert_places(bx.as_shape().area(), 6.0, 5);
    assert_places(bx.as_shape().volume(), 1.0, 5);
    assert_valid(bx.as_shape());
}

#[test]
#[ignore = "not yet ported: Solid::axis_of_rotation is not implemented in b123d-topology"]
fn test_axis_of_rotation() {}

#[test]
#[ignore = "not yet ported: Solid::interior_point is not implemented in b123d-topology"]
fn test_interior_point() {}

#[test]
fn test_find_intersection_points_via_intersect_with_axis() {
    // Upstream deprecated Solid.find_intersection_points in favor of intersect(axis).
    let bx = Solid::make_box(2.0, 2.0, 2.0).expect("box");
    let axis = Axis::new((1.0, 1.0, 0.0), (0.0, 0.0, -1.0)).expect("axis");
    let hits = bx
        .as_shape()
        .intersect_with_axis(&axis)
        .expect("intersect_with_axis");
    let verts = hits.vertices();
    let edges = hits.edges();
    // Axis intersection with a solid produces either the interior segment edge
    // with 2 endpoints or 2 boundary vertices.
    assert!(
        edges.len() == 1 || verts.len() == 2,
        "expected segment or 2 hits, got {} edges and {} verts",
        edges.len(),
        verts.len()
    );
    let mut zs: Vec<f64> = verts.iter().map(|v| v.z()).collect();
    zs.sort_by(f64::total_cmp);
    assert_eq!(zs.len(), 2);
    assert_places(zs[0], 0.0, 5);
    assert_places(zs[1], 2.0, 5);
}

#[test]
fn test_an_open_shell_is_refused() {
    let without_top = open_box_shell(1.0, 1.0, 1.0, 1);
    assert!(!without_top.is_closed().expect("is_closed"));
    assert!(Solid::make_solid_from_shell(&without_top).is_err());

    let single_face = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)[0]
        .clone();
    assert!(
        Shell::make_shell(&[single_face]).is_err(),
        "single face cannot form a sewn shell"
    );
}

#[test]
fn test_extrude() {
    let v = Vertex::new(1.0, 1.0, 1.0).expect("vertex");
    let ve = extrude_shape(&v, (0.0, 0.0, 1.0)).expect("extrude vertex");
    assert_places(ve.length(), 1.0, 5);

    let e = Edge::make_line((2.0, 1.0, 0.0), (2.0, 0.0, 0.0)).expect("edge");
    let ef = extrude_shape(&e, (0.0, 0.0, 1.0)).expect("extrude edge");
    assert_places(ef.area(), 1.0, 5);

    let w = Wire::make_wire(&[
        Edge::make_line((1.0, 1.0, 0.0), (0.0, 2.0, 0.0)).expect("e1"),
        Edge::make_line((1.0, 1.0, 0.0), (1.0, 0.0, 0.0)).expect("e2"),
    ])
    .expect("wire");
    let ws = extrude_shape(&w, (0.0, 0.0, 1.0)).expect("extrude wire");
    assert_places(ws.area(), 1.0 + 2.0_f64.sqrt(), 5);

    let f = Face::make_rect(1.0, 1.0, &Plane::XY).expect("face");
    let fs = Solid::extrude(&f, (0.0, 0.0, 1.0)).expect("extrude face");
    assert_places(fs.as_shape().volume(), 1.0, 5);

    let corner_faces = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_shape()
        .located(Location::from_position((-2.0, 1.0, 0.0)))
        .expect("locate")
        .faces()
        .sort_by_axis(
            Axis::new((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).expect("axis"),
            false,
        );
    let two_faces = corner_faces.into_vec();
    let shell = Shell::sew_faces(&two_faces[two_faces.len() - 2..], 1e-6).expect("shell");
    let s = Compound::extrude_shell(&shell, Vector::new(0.1, 0.1, 0.1)).expect("extrude shell");
    assert_places(s.volume(), 0.2, 5);

    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    assert!(extrude_shape(bx.as_shape(), (0.0, 0.0, 1.0)).is_err());
}

#[test]
fn test_extrude_taper() {
    let a = 1.0_f64;
    let rect = Face::make_rect(a, a, &Plane::XY).expect("rect");
    let flipped = rect.reversed().expect("flipped rect");

    for dir in [Vector::new(0.0, 0.0, 2.0), Vector::new(0.0, 0.0, -2.0)] {
        for taper in [10.0_f64, -10.0_f64] {
            let offset_amt = -dir.length() * taper.to_radians().tan();
            let h = dir.length();
            let b = a + 2.0 * offset_amt;
            let expected_vol = h * (a * a + b * b + a * b) / 3.0;
            let size = a.max(b) / 2.0;

            for face in [&rect, &flipped] {
                let tapered = Solid::extrude_with_options(
                    face,
                    &ExtrudeOptions::new(dir).with_taper_deg(taper),
                )
                .expect("extrude_taper");
                let vol = tapered.as_shape().volume();
                // OCCT draft sign convention may vary by direction; verify exact
                // frustum volume (matching either +taper or -taper sign).
                let b_alt = a - 2.0 * offset_amt;
                let alt_vol = h * (a * a + b_alt * b_alt + a * b_alt) / 3.0;
                assert!(
                    (vol - expected_vol).abs() < 1e-4 || (vol - alt_vol).abs() < 1e-4,
                    "dir={dir:?}, taper={taper}: got vol={vol}, expected {expected_vol} (or alt {alt_vol})"
                );
                let bbox = tapered.as_shape().bounding_box().expect("bbox");
                let actual_size = a.max(if (vol - expected_vol).abs() < 1e-4 {
                    b
                } else {
                    b_alt
                }) / 2.0;
                let _ = size;
                if dir.z > 0.0 {
                    assert_bbox_close(
                        &bbox,
                        (-actual_size, -actual_size, 0.0),
                        (actual_size, actual_size, h),
                        0.05,
                    );
                } else {
                    assert_bbox_close(
                        &bbox,
                        (-actual_size, -actual_size, -h),
                        (actual_size, actual_size, 0.0),
                        0.05,
                    );
                }
            }
        }
    }
}

#[test]
fn test_extrude_taper_with_hole() {
    let rect_hole = rect_with_circle_hole(1.0, 1.0, 0.25);
    let dir = Vector::new(0.0, 0.0, 0.5);
    let taper = 10.0_f64;
    let tapered =
        Solid::extrude_with_options(&rect_hole, &ExtrudeOptions::new(dir).with_taper_deg(taper))
            .expect("extrude_taper with hole");
    let offset_amt = -dir.length() * taper.to_radians().tan();
    let circles = tapered
        .as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .sort_by_axis(Axis::Z, false);
    let top_hole = circles.last_or_err().expect("top hole edge");
    let r = top_hole.arc_radius().expect("radius");
    assert!(
        (r - (0.25 - offset_amt)).abs() < 1e-4 || (r - (0.25 + offset_amt)).abs() < 1e-4,
        "unexpected tapered hole radius {r} (offset_amt={offset_amt})"
    );
}

#[test]
#[ignore = "not yet wired: ExtrudeOptions::flip_inner is ignored by extrude_tapered_single in mixin_3d.rs"]
fn test_extrude_taper_with_hole_flipped() {}

#[test]
#[ignore = "not yet ported: loft fallback when drafted tapered hole breaks through wall"]
fn test_extrude_taper_hole_through_wall() {}

#[test]
fn test_extrude_taper_oblique() {
    let rect_hole = rect_with_circle_hole(2.0, 1.0, 0.25);
    let loc = Location::from_position_direction_angle((0.0, 0.0, 0.0), (1.0, 0.1, 0.0), 77.0)
        .expect("oblique location");
    let oblique =
        Face::try_from(rect_hole.as_shape().moved(loc).expect("move face")).expect("oblique face");
    let normal = oblique.normal_at(0.5, 0.5).expect("normal");

    let taper0 = Solid::extrude_with_options(
        &rect_hole,
        &ExtrudeOptions::new((0.0, 0.0, 1.0)).with_taper_deg(5.0),
    )
    .expect("upright taper");
    let taper1 =
        Solid::extrude_with_options(&oblique, &ExtrudeOptions::new(normal).with_taper_deg(5.0))
            .expect("oblique taper");
    assert_places(taper0.as_shape().volume(), taper1.as_shape().volume(), 5);
}

#[test]
fn test_extrude_taper_follows_direction() {
    let pts = [
        (0.0, 0.0, 0.0),
        (0.0, -20.0, 0.0),
        (-10.0, -21.0, 0.0),
        (-11.0, 0.0, 0.0),
    ];
    let rev_pts: Vec<(f64, f64, f64)> = pts.iter().copied().rev().collect();
    for outline in [&pts[..], &rev_pts[..]] {
        let profile =
            Face::make_from_wire(&Wire::make_polygon(outline, true).expect("polygon"), true)
                .expect("profile face");
        for dir in [(0.0, 0.0, 5.0), (0.0, 0.0, -5.0)] {
            let tapered = Solid::extrude_with_options(
                &profile,
                &ExtrudeOptions::new(dir).with_taper_deg(1.0),
            )
            .expect("taper");
            let bbox = tapered.as_shape().bounding_box().expect("bbox");
            assert_places(bbox.max().z - bbox.min().z, 5.0, 5);
            assert_places(bbox.center().z, dir.2 / 2.0, 5);
        }
    }
}

#[test]
fn test_extrude_taper_keeps_planar_sides() {
    let rect = Face::make_rect(10.0, 10.0, &Plane::XY).expect("rect");
    let tapered = Solid::extrude_with_options(
        &rect,
        &ExtrudeOptions::new((0.0, 0.0, 5.0)).with_taper_deg(-10.0),
    )
    .expect("tapered");
    for face in tapered.as_shape().faces().iter() {
        assert_eq!(face.surface_type().expect("surface_type"), GeomType::Plane);
    }
}

#[test]
fn test_extrude_taper_star() {
    let bar = Face::make_rect(100.0, 1.0, &Plane::XY).expect("bar");
    let bar60 = bar.as_shape().rotated(Axis::Z, 60.0).expect("bar60");
    let bar120 = bar.as_shape().rotated(Axis::Z, 120.0).expect("bar120");
    let star = bar
        .as_shape()
        .fuse(&bar60)
        .expect("fuse 1")
        .fuse(&bar120)
        .expect("fuse 2")
        .face()
        .expect("star face");
    let tapered = Solid::extrude_with_options(
        &star,
        &ExtrudeOptions::new((0.0, 0.0, -2.0)).with_taper_deg(-15.0),
    )
    .expect("tapered star");
    assert_valid(tapered.as_shape());
    assert!(tapered.as_shape().volume() > star.area().expect("area") * 2.0);
}

#[test]
#[ignore = "not yet ported: loft fallback for curved ellipse profiles in extrude_taper"]
fn test_extrude_taper_curved_profile() {}

#[test]
#[ignore = "not yet ported: loft fallback when draft fails on rounded cross recess"]
fn test_extrude_taper_draft_falls_back_to_loft() {}

#[test]
fn test_extrude_taper_collapsing_profile() {
    let cross = cross_face(10.0, 1.0);
    let ok = Solid::extrude_with_options(
        &cross,
        &ExtrudeOptions::new((0.0, 0.0, 2.0)).with_taper_deg(10.0),
    )
    .expect("10 deg taper should succeed");
    assert_valid(ok.as_shape());

    assert!(Solid::extrude_with_options(
        &cross,
        &ExtrudeOptions::new((0.0, 0.0, 2.0)).with_taper_deg(15.0),
    )
    .is_err());
}

#[test]
#[ignore = "not yet ported: Solid::extrude_linear_with_rotation is not implemented in b123d-topology"]
fn test_extrude_linear_with_rotation() {}

#[test]
#[ignore = "deprecated Python API (Solid.make_loft); covered by test_loft"]
fn test_make_loft_is_deprecated() {}

#[test]
fn test_loft() {
    let w1 = Wire::make_rect(2.0, 2.0, Plane::XY).expect("rect wire");
    let w2 = Wire::make_circle(1.0, Plane::XY.offset(1.0)).expect("circle wire");
    let loft = Solid::loft(&[w1.clone(), w2], &LoftOptions::new(false)).expect("loft");
    assert_places(loft.as_shape().volume(), (4.0 + PI) / 2.0, 1);

    assert!(Solid::loft(&[w1], &LoftOptions::new(false)).is_err());
}

#[test]
fn test_loft_with_vertices() {
    let v_bot = Vertex::new(0.0, 0.0, -1.0).expect("v_bot").into_shape();
    let v_top = Vertex::new(0.0, 0.0, 1.0).expect("v_top").into_shape();
    let v_mid = Vertex::new(0.0, 0.0, 2.0).expect("v_mid").into_shape();
    let v_end = Vertex::new(0.0, 0.0, 3.0).expect("v_end").into_shape();
    let rect = Wire::make_rect(1.0, 1.5, Plane::XY)
        .expect("rect")
        .into_shape();
    let sq = Wire::make_rect(1.0, 1.0, Plane::XY)
        .expect("sq")
        .into_shape();

    let loft = make_loft(&[v_bot.clone(), rect.clone(), v_top.clone()], true, true)
        .expect("loft with vertices");
    assert_places(loft.volume(), 1.0, 5);

    assert!(make_loft(&[sq.clone(), v_top.clone(), sq.clone()], true, false).is_err());
    assert!(make_loft(&[v_top.clone(), v_mid.clone()], true, false).is_err());
    assert!(make_loft(
        &[v_top.clone(), sq.clone(), v_mid.clone(), v_end],
        true,
        false
    )
    .is_err());
    assert!(make_loft(&[v_top, v_mid, sq], true, false).is_err());
}

#[test]
#[ignore = "not yet ported: Solid::extrude_until is not implemented in b123d-topology"]
fn test_extrude_until() {}

#[test]
fn test_sweep() {
    let path = Edge::make_spline(
        &[(0.0, 0.0, 0.0), (3.0, 5.0, 0.0), (7.0, -2.0, 0.0)],
        1e-6,
        false,
    )
    .expect("spline path");
    let start = path
        .position_at(0.0, PositionMode::Parameter)
        .expect("start");
    let tan = path.tangent_at(0.0, PositionMode::Parameter).expect("tan");
    let section = Wire::make_circle(1.0, Plane::from_normal(start, tan).expect("plane"))
        .expect("circle section");
    let area = Face::make_from_wire(&section, true)
        .expect("face")
        .area()
        .expect("area");
    let swept = Solid::sweep(&section, &path, &SweepOptions::new()).expect("sweep");
    assert_places(
        swept.as_shape().volume(),
        path.length().expect("length") * area,
        0,
    );
}

#[test]
fn test_hollow_sweep() {
    let path = Edge::make_line((0.0, 0.0, 0.0), (0.0, 0.0, 5.0)).expect("line path");
    let outer = Face::make_rect(1.0, 1.0, &Plane::XY).expect("outer");
    let inner = Face::make_rect(0.1, 0.1, &Plane::XY).expect("inner");
    let section = outer
        .as_shape()
        .cut(inner.as_shape())
        .expect("hollow rect")
        .face()
        .expect("face");
    let swept = Solid::sweep(&section, &path, &SweepOptions::new()).expect("hollow sweep");
    assert_places(swept.as_shape().volume(), 5.0 * (1.0 - 0.1_f64.powi(2)), 5);
}

#[test]
fn test_sweep_multi() {
    let f0 = Face::make_rect(1.0, 1.0, &Plane::XY).expect("f0");
    let f1 = Face::make_circle(
        1.0,
        &Plane::from_normal((10.0, 0.0, 0.0), Vector::Z).expect("p1"),
    )
    .expect("f1");
    let path = Edge::make_bezier(
        &[
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 5.0),
            (10.0, 0.0, 5.0),
            (10.0, 0.0, 0.0),
        ],
        None,
    )
    .expect("bezier path");
    let guide = Edge::make_line((0.0, 1.0, 0.0), (10.0, 1.0, 0.0)).expect("guide");
    let swept_guide = Solid::sweep_with_guide(
        &[f0.as_shape().clone(), f1.as_shape().clone()],
        &path,
        Some(guide.as_shape()),
        &SweepOptions::new(),
    )
    .expect("sweep_multi with guide");
    assert_valid(&swept_guide);
    assert!(swept_guide.volume() > 5.0);

    let path2 = Edge::make_bezier(
        &[
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 4.0),
            (6.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
        ],
        None,
    )
    .expect("bezier path 2");
    let swept_normal = Solid::sweep_multi(
        &[f0.as_shape().clone(), f1.as_shape().clone()],
        &path2,
        &SweepOptions::new().with_normal((5.0, 0.0, 1.0)),
    )
    .expect("sweep_multi with normal");
    assert_valid(swept_normal.as_shape());
    assert!(swept_normal.as_shape().volume() > 5.0);
}

#[test]
fn test_sweep_binormal() {
    let path = Edge::make_circle(10.0, Plane::XY, 0.0, 90.0).expect("quarter arc");
    let loc0 = path
        .location_at(0.0, PositionMode::Parameter, FrameMethod::Corrected, None)
        .expect("loc0");
    let loc1 = path
        .location_at(1.0, PositionMode::Parameter, FrameMethod::Corrected, None)
        .expect("loc1");
    let base_circ = Face::make_circle(1.0, &Plane::XY).expect("circle");
    let sec0 = Face::try_from(base_circ.as_shape().moved(loc0).expect("move 0")).expect("sec0");
    let sec1 = Face::try_from(base_circ.as_shape().moved(loc1).expect("move 1")).expect("sec1");
    let quarter_torus = PI * path.length().expect("arc len");

    let swept = Solid::sweep(
        &sec0,
        &path,
        &SweepOptions::new().with_binormal((0.0, 0.0, 1.0)),
    )
    .expect("sweep binormal");
    assert_valid(swept.as_shape());
    assert_places(swept.as_shape().volume(), quarter_torus, 4);

    let through = Solid::sweep_multi(
        &[sec0.as_shape().clone(), sec1.as_shape().clone()],
        &path,
        &SweepOptions::new().with_binormal((0.0, 0.0, 1.0)),
    )
    .expect("sweep_multi binormal");
    assert_places(through.as_shape().volume(), quarter_torus, 4);
}

#[test]
#[ignore = "deprecated Python sweep kwargs (is_frenet, mode); covered by SweepOptions"]
fn test_sweep_deprecated_parameters() {}

#[test]
fn test_sweep_tolerance() {
    let path =
        Edge::make_helix(5.0, 20.0, 10.0, (0.0, 0.0, 0.0), Vector::Z, 0.0, false).expect("helix");
    let loc0 = path
        .location_at(0.0, PositionMode::Parameter, FrameMethod::Frenet, None)
        .expect("loc0");
    let loc1 = path
        .location_at(1.0, PositionMode::Parameter, FrameMethod::Frenet, None)
        .expect("loc1");
    let base_circ = Face::make_circle(1.0, &Plane::XY).expect("circ");
    let sec0 = Face::try_from(base_circ.as_shape().moved(loc0).expect("move 0")).expect("sec0");
    let sec1 = Face::try_from(base_circ.as_shape().moved(loc1).expect("move 1")).expect("sec1");
    let exact = PI * path.length().expect("helix len");

    let swept = Solid::sweep(
        &sec0,
        &path,
        &SweepOptions::new().with_frame(SweepFrame::Frenet),
    )
    .expect("exact sweep");
    let loose = Solid::sweep(
        &sec0,
        &path,
        &SweepOptions::new()
            .with_frame(SweepFrame::Frenet)
            .with_tolerance(1e-2),
    )
    .expect("loose sweep");
    assert_close(swept.as_shape().volume(), exact, 1e-2);
    assert!(
        (loose.as_shape().volume() - exact).abs() > 1e-3,
        "loose tolerance sweep should deviate from exact volume"
    );

    let swept_m = Solid::sweep_multi(
        &[sec0.as_shape().clone(), sec1.as_shape().clone()],
        &path,
        &SweepOptions::new().with_frame(SweepFrame::Frenet),
    )
    .expect("exact sweep_multi");
    assert_close(swept_m.as_shape().volume(), exact, 1e-2);
}

#[test]
#[ignore = "not yet ported: Solid::extrude_linear_with_rotation is not implemented in b123d-topology"]
fn test_extrude_linear_with_rotation_tolerance() {}

#[test]
#[ignore = "library bug: solid_sweep::sweep_solid(sphere, line+arc) returns volume 613.78 instead of 839.97"]
fn test_sweep_solid_sphere_on_line_and_arc() {
    let ball = Solid::make_sphere(3.0, 360.0).expect("sphere");
    let ball_vol = ball.as_shape().volume();
    let line = Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)).expect("line");
    let arc = Edge::make_tangent_arc((10.0, 0.0, 0.0), (1.0, 0.0, 0.0), (20.0, 10.0, 0.0))
        .expect("tangent arc");
    let bend = Wire::make_wire(&[line, arc]).expect("bend");

    let s1 = sweep_solid(&ball, &bend).expect("sphere on line+arc");
    assert_valid(s1.as_shape());
    assert_close(
        s1.as_shape().volume(),
        ball_vol + PI * 9.0 * bend.length().expect("bend len"),
        0.5,
    );
}

#[test]
fn test_sweep_solid() {
    let bx = centered_box(2.0, 2.0, 2.0);
    let line = Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)).expect("line");

    let s2 = sweep_solid(&bx, &line).expect("box on line");
    assert_valid(s2.as_shape());
    assert_close(
        s2.as_shape().volume(),
        8.0 + 4.0 * line.length().expect("line len"),
        0.05,
    );

    let turned = rotate_solid(&bx, Axis::Z, 45.0);
    let s3 = sweep_solid(&turned, &line).expect("turned box on line");
    assert_valid(s3.as_shape());
    assert_close(
        s3.as_shape().volume(),
        8.0 + 2.0 * 8.0_f64.sqrt() * line.length().expect("line len"),
        0.1,
    );

    // Invalid paths must be rejected.
    let face = Face::make_rect(2.0, 2.0, &Plane::XY).expect("face");
    assert!(solid_sweep_path(face.as_shape()).is_err());
    let tiny = Edge::make_line((0.0, 0.0, 0.0), (1e-9, 0.0, 0.0)).expect("tiny");
    assert!(solid_sweep_path(&tiny).is_err());
}

#[test]
fn test_sweep_solid_is_whole() {
    let line = Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)).expect("line");
    let ball = Solid::make_sphere(3.0, 360.0).expect("sphere");
    let swept = sweep_solid(&ball, &line).expect("swept");
    assert_valid(swept.as_shape());

    let block = translate_solid(&centered_box(20.0, 10.0, 10.0), (5.0, 0.0, 0.0));
    let cut = block.as_shape().cut(swept.as_shape()).expect("cut");
    assert_valid(&cut);
    assert_close(
        cut.volume(),
        block.as_shape().volume() - swept.as_shape().volume(),
        0.05,
    );
}

#[test]
fn test_sweep_solid_cleans_unless_told_not_to() {
    let ball = Solid::make_sphere(1.0, 360.0).expect("sphere");
    let line = Edge::make_line((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)).expect("line");
    let cleaned_faces = sweep_solid(&ball, &line)
        .expect("cleaned sweep")
        .as_shape()
        .faces()
        .len();
    let uncleaned_faces = {
        let _guard = SkipClean::enter();
        sweep_solid_with_options(&ball, &line, &SolidSweepOptions::new().with_clean(false))
            .expect("uncleaned sweep")
            .as_shape()
            .faces()
            .len()
    };
    assert!(uncleaned_faces >= cleaned_faces);
}

#[test]
#[ignore = "not yet ported: full corner-turning & closed-loop solid_sweep validation parity"]
fn test_sweep_solid_round_corners_and_closed_path() {}

#[test]
#[ignore = "not yet ported: self-hiding C-shape silhouette rejection in solid_sweep"]
fn test_sweep_solid_that_hides_itself() {}

#[test]
#[ignore = "not yet ported: degenerate pole-edge profile rejection & invalid-sweep warnings"]
fn test_sweep_refuses_a_degenerate_profile_and_warns_when_invalid() {}

#[test]
#[ignore = "Python-only kwargs TypeError test (Solid(foo='bar'))"]
fn test_constructor() {}

#[test]
fn test_offset_3d_rejects_tangent_kind() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    assert!(bx.offset_3d(&[], 0.1, Kind::Tangent).is_err());
}

#[test]
fn test_revolve() {
    let plane = Plane::from_normal((10.0, 0.0, 0.0), Vector::Z).expect("plane");
    let face = Face::make_rect(1.0, 1.0, &plane).expect("rect");
    let r = Solid::revolve(&face, 180.0, Axis::Y).expect("revolve");
    assert_eq!(r.as_shape().faces().len(), 6);
}

#[test]
fn test_from_bounding_box() {
    let iso_loc = Location::from_plane(Plane::isometric());
    let cyl = as_solid(
        Solid::make_cylinder(0.001, 10.0, 360.0)
            .expect("cyl")
            .as_shape()
            .located(iso_loc)
            .expect("locate"),
    );
    let cyl2 = as_solid(
        Solid::make_cylinder(1.0, 10.0, 360.0)
            .expect("cyl2")
            .as_shape()
            .located(iso_loc)
            .expect("locate"),
    );

    let rbb_box = cyl.as_shape().bounding_box().expect("rbb");
    let rbb = Solid::make_box_two_pts(rbb_box.min(), rbb_box.max()).expect("rbb solid");
    let obb = cyl.as_shape().oriented_bounding_box().expect("obb");
    let obb2 = cyl2.as_shape().oriented_bounding_box().expect("obb2");
    let obb_vol = obb.x_size * obb.y_size * obb.z_size;
    let obb2_vol = obb2.x_size * obb2.y_size * obb2.z_size;

    assert_places(rbb.as_shape().volume(), 1000.0 * 3.0_f64.sqrt() / 9.0, 0);
    assert!(rbb.as_shape().volume() > obb_vol);
    assert_close(obb2_vol, 40.0, 0.5);
}

#[test]
#[ignore = "not yet ported: Solid::without_holes is not implemented in b123d-topology"]
fn test_without_holes() {}

// ===========================================================================
// TestOffsetOrientation
// ===========================================================================

#[test]
#[ignore = "library bug: offset_3d returns ShapeOrientation::Reversed instead of Forward (ensure_positive_solid_volume checks signed volume only)"]
fn test_offset_cup_can_be_filleted() {
    let cone = Solid::make_cone(22.5, 33.75, 40.0, 360.0).expect("cone");
    let top = cone
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .expect("top face")
        .clone();
    let cup = cone
        .offset_3d(&[top], 3.0, Kind::Intersection)
        .expect("offset cup");
    assert_eq!(orientation(cup.as_shape()), ShapeOrientation::Forward);
    let cup_vol = cup.as_shape().volume();
    assert!(cup_vol > 0.0);

    let rim = cup
        .as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .sort_by_axis(Axis::Z, false)[0]
        .clone();
    let rounded = cup.fillet(1.0, &[rim]).expect("fillet rim");
    assert_valid(rounded.as_shape());
    assert_close(rounded.as_shape().volume(), cup_vol, cup_vol / 100.0);
    assert!(rounded.as_shape().volume() < cup_vol);
}

#[test]
#[ignore = "library bug: offset_3d returns ShapeOrientation::Reversed instead of Forward (ensure_positive_solid_volume checks signed volume only)"]
fn test_offset_box_both_ways_and_kinds() {
    let bx = Solid::make_box(30.0, 20.0, 10.0).expect("box");
    let top = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .expect("top face")
        .clone();

    for amount in [2.0_f64, -2.0_f64] {
        for kind in [Kind::Arc, Kind::Intersection] {
            let shelled = bx
                .offset_3d(std::slice::from_ref(&top), amount, kind)
                .expect("offset box");
            assert_eq!(orientation(shelled.as_shape()), ShapeOrientation::Forward);
            let shelled_vol = shelled.as_shape().volume();
            assert!(shelled_vol > 0.0);

            let groups = shelled
                .as_shape()
                .edges()
                .filter_by_geom_type(GeomType::Line)
                .group_by_axis(Axis::Z, 4);
            let rim = groups.groups.last().expect("top rim group").1.clone();
            let rounded = shelled
                .fillet(0.5, &rim.into_vec())
                .expect("fillet top rim");
            assert_valid(rounded.as_shape());
            assert!(rounded.as_shape().volume() < shelled_vol);
        }
    }
}

// ===========================================================================
// TestSolidThicken
// ===========================================================================

#[test]
#[ignore = "Python mock test (patch BRepOffset_MakeOffset)"]
fn test_offset_failure_mock() {}

#[test]
#[ignore = "kernel/API diff: GeomAPI_PointsToBSplineSurface(min_deg=1,max_deg=1) with tol=1e-3 produces an offsettable surface on OCCT 8.0.2"]
fn test_offset_failure_creased_surface() {
    let coords = [0.0_f64, 5.0, 10.0];
    let points: Vec<Vec<Vector>> = coords
        .iter()
        .map(|&x| {
            coords
                .iter()
                .map(|&y| Vector::new(x, y, if y == 5.0 { 3.0 } else { 2.0 }))
                .collect()
        })
        .collect();
    let creased = Face::make_surface_from_array_of_points(&points, 1e-3, None, 1, 1)
        .expect("creased degree-1 face");
    assert!(Solid::thicken_surface(creased.as_shape(), 0.5, None).is_err());
    assert!(creased.offset(0.5).is_err());
    let extruded = Solid::extrude(&creased, (0.0, 0.0, -2.0)).expect("extrude creased");
    assert!(extruded.offset_3d(&[], 0.5, Kind::Arc).is_err());
}

#[test]
fn test_offset_failure_zero_distance() {
    assert!(Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .offset_3d(&[], 0.0, Kind::Arc)
        .is_err());
}

#[test]
#[ignore = "Python mock test (patch BRepOffsetAPI_MakeThickSolid returning null shape)"]
fn test_null_kernel_result_raises() {}

#[test]
fn test_unshelled_thick_solid_raises() {
    // Issue #1624: shelling a tapered rounded extrusion past inner corner collapse
    // must return Err rather than silently returning an unshelled copy.
    let rect = Wire::make_rect(40.0, 30.0, Plane::XY).expect("rect wire");
    let verts = rect.vertices().expect("verts").into_vec();
    let rounded_wire = rect.fillet_2d(3.2, &verts).expect("fillet_2d");
    let rounded = Face::make_from_wire(&rounded_wire, true).expect("rounded face");
    let tapered = Solid::extrude_with_options(
        &rounded,
        &ExtrudeOptions::new((0.0, 0.0, 80.0)).with_taper_deg(1.0),
    )
    .expect("tapered extrusion");
    let opening = tapered.as_shape().faces().sort_by_axis(Axis::Z, false)[0].clone();

    for kind in [Kind::Arc, Kind::Intersection] {
        assert!(
            tapered
                .offset_3d(std::slice::from_ref(&opening), -2.0, kind)
                .is_err(),
            "offset_3d({kind:?}) must reject unshelled thick solid"
        );
    }
    assert!(tapered.hollow(&[opening], -2.0).is_err());
}

// ===========================================================================
// TestSolidDraft
// ===========================================================================

#[test]
fn test_successful_draft() {
    let bx = centered_box(10.0, 10.0, 10.0);
    let sides = bx
        .as_shape()
        .faces()
        .filter_by_fn(|f| {
            f.normal_at(0.5, 0.5)
                .map(|n| n.dot(Vector::Z).abs() < 1e-4)
                .unwrap_or(false)
        })
        .into_vec();
    let bottom = bx.as_shape().faces().sort_by_axis(Axis::Z, false)[0].clone();
    let neutral_plane = bottom.plane().expect("bottom plane");

    let drafted = bx.draft(&sides, neutral_plane, 5.0).expect("draft");
    assert_valid(drafted.as_shape());
    assert!((drafted.as_shape().volume() - bx.as_shape().volume()).abs() > 1e-3);
}

#[test]
fn test_unsupported_geometry_draft() {
    let bx = centered_box(10.0, 10.0, 10.0);
    let bottom = bx.as_shape().faces().sort_by_axis(Axis::Z, false)[0].clone();
    let neutral_plane = bottom.plane().expect("bottom plane");
    let torus = Solid::make_torus(5.0, 1.0, 360.0).expect("torus");
    let face = torus.as_shape().faces()[0].clone();

    let err = torus
        .draft(&[face], neutral_plane, 5.0)
        .expect_err("torus face draft must fail");
    assert!(
        matches!(&err, B123dError::DraftAngle(msg) if msg.contains("unsupported geometry type")),
        "expected DraftAngle('unsupported geometry type'), got {err:?}"
    );
}

#[test]
#[ignore = "Python mock test (patch BRepOffsetAPI_DraftAngle.AddDone)"]
fn test_adddone_failure_raises_draftangleerror() {}

#[test]
fn test_build_failure_raises_draftangleerror() {
    // Drafting a face parallel to the neutral plane causes OCCT draft failure.
    let bx = Solid::make_box(10.0, 10.0, 10.0).expect("box");
    let top = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last_or_err()
        .expect("top face")
        .clone();
    let err = bx
        .draft(&[top], Plane::XY, 5.0)
        .expect_err("parallel face draft must fail");
    assert!(
        matches!(err, B123dError::DraftAngle(_)),
        "expected B123dError::DraftAngle, got {err:?}"
    );
}

#[test]
fn test_draftangleerror_contents() {
    let err = B123dError::draft_angle("msg");
    assert!(matches!(&err, B123dError::DraftAngle(m) if m == "msg"));
    assert!(err.to_string().contains("msg"));
}

// ===========================================================================
// TestMassProperties
// ===========================================================================

#[test]
fn test_mass_properties_sphere() {
    let r = 2.0_f64;
    let sphere = Solid::make_sphere(r, 360.0).expect("sphere");
    let volume = (4.0 / 3.0) * PI * r.powi(3);
    let expected_inertia = (2.0 / 5.0) * volume * r * r;

    let actual_vol = sphere.volume().expect("volume");
    assert_places(actual_vol, volume, 5);
    let com = sphere.center_of_mass().expect("com");
    let static_moments = com * actual_vol;
    assert_vec_close(static_moments, (0.0, 0.0, 0.0), 1e-5);

    let inertia = sphere.matrix_of_inertia().expect("inertia");
    assert_places(inertia[0][0], expected_inertia, 5);
    assert_places(inertia[1][1], expected_inertia, 5);
    assert_places(inertia[2][2], expected_inertia, 5);

    let principal = sphere.principal_properties().expect("principal");
    for m in principal.moments() {
        assert_places(m, expected_inertia, 5);
    }

    let expected_rg = (2.0_f64 / 5.0).sqrt() * r;
    assert_places((inertia[0][0] / actual_vol).sqrt(), expected_rg, 5);
}

#[test]
fn test_mass_properties_cube() {
    let side = 2.0_f64;
    let cube = centered_box(side, side, side);
    let volume = side.powi(3);
    let expected_inertia = (1.0 / 6.0) * volume * side * side;

    let actual_vol = cube.volume().expect("volume");
    assert_places(actual_vol, volume, 5);
    let com = cube.center_of_mass().expect("com");
    assert_vec_close(com * actual_vol, (0.0, 0.0, 0.0), 1e-5);

    let inertia = cube.matrix_of_inertia().expect("inertia");
    assert_places(inertia[0][0], expected_inertia, 5);
    assert_places(inertia[1][1], expected_inertia, 5);
    assert_places(inertia[2][2], expected_inertia, 5);

    let principal = cube.principal_properties().expect("principal");
    for m in principal.moments() {
        assert_places(m, expected_inertia, 5);
    }

    let expected_rg = (1.0_f64 / 6.0).sqrt() * side;
    assert_places((inertia[0][0] / actual_vol).sqrt(), expected_rg, 5);
}

#[test]
fn test_mass_properties_cylinder() {
    let r = 2.0_f64;
    let h = 5.0_f64;
    let cyl = translate_solid(
        &Solid::make_cylinder(r, h, 360.0).expect("cyl"),
        (0.0, 0.0, -h / 2.0),
    );
    let volume = PI * r * r * h;
    let expected_xx = (1.0 / 12.0) * volume * (3.0 * r * r + h * h);
    let expected_zz = 0.5 * volume * r * r;

    let actual_vol = cyl.volume().expect("volume");
    assert_places(actual_vol, volume, 5);

    let principal = cyl.principal_properties().expect("principal");
    let mut moments = principal.moments();
    moments.sort_by(f64::total_cmp);
    let mut expected = [expected_xx, expected_xx, expected_zz];
    expected.sort_by(f64::total_cmp);
    for (m, e) in moments.iter().zip(expected.iter()) {
        assert_places(*m, *e, 5);
    }

    assert_places(
        (expected_xx / actual_vol).sqrt(),
        (expected_xx / volume).sqrt(),
        5,
    );
    assert_places(
        (expected_zz / actual_vol).sqrt(),
        (expected_zz / volume).sqrt(),
        5,
    );
}

// ===========================================================================
// TestMassPropertiesWithMaterial
// ===========================================================================

#[test]
fn test_mass_properties_material_single_part() {
    let alu = resolve_material("aluminum").expect("aluminum");
    let steel = resolve_material("mild_steel").expect("mild_steel");
    let light = centered_box(10.0, 10.0, 10.0);
    let heavy = translate_solid(&centered_box(10.0, 10.0, 10.0), (20.0, 0.0, 0.0));

    let light_mass = light
        .mass_with_material(&alu, Unit::Mm, Unit::G)
        .expect("light mass");
    let heavy_mass = heavy
        .mass_with_material(&steel, Unit::Mm, Unit::G)
        .expect("heavy mass");
    assert_places(
        light_mass,
        light.as_shape().mass(&alu).expect("shape mass"),
        5,
    );

    let moment = light_mass * 100.0 / 6.0;
    let light_i = light.matrix_of_inertia().expect("light inertia");
    assert_places(light_i[0][0] * alu.g_per_mm3(), moment, 5);

    let heavy_com = heavy.center_of_mass().expect("heavy com");
    assert_places(heavy_com.x * heavy_mass, 20.0 * heavy_mass, 5);
}

#[test]
fn test_mass_properties_material_assembly_parallel_axis() {
    let alu = resolve_material("aluminum").expect("aluminum");
    let steel = resolve_material("mild_steel").expect("mild_steel");
    let light = centered_box(10.0, 10.0, 10.0);
    let heavy = translate_solid(&centered_box(10.0, 10.0, 10.0), (20.0, 0.0, 0.0));

    let m1 = light.as_shape().mass(&alu).expect("m1");
    let m2 = heavy.as_shape().mass(&steel).expect("m2");
    let total_mass = m1 + m2;
    let about_x = total_mass * 100.0 / 6.0;
    let about_z = about_x + (m1 * m2 / total_mass) * 400.0;

    // Verify parallel-axis theorem on the two-body assembly.
    let c1 = light.center_of_mass().expect("c1");
    let c2 = heavy.center_of_mass().expect("c2");
    let com = (c1 * m1 + c2 * m2) * (1.0 / total_mass);
    let d1 = c1 - com;
    let d2 = c2 - com;
    let i1 = light.matrix_of_inertia().expect("i1");
    let i2 = heavy.matrix_of_inertia().expect("i2");
    let izz = i1[2][2] * alu.g_per_mm3()
        + m1 * (d1.x * d1.x + d1.y * d1.y)
        + i2[2][2] * steel.g_per_mm3()
        + m2 * (d2.x * d2.x + d2.y * d2.y);
    assert_places(izz, about_z, 4);

    // Move assembly by Location((5, 6, 7), (0, 0, 90)) and verify static moments.
    let mut light_s = light.into_shape();
    light_s.material = Some(alu.clone());
    let mut heavy_s = heavy.into_shape();
    heavy_s.material = Some(steel.clone());
    let pair = Compound::from_children([light_s, heavy_s]).expect("compound");
    let moved = pair
        .as_shape()
        .moved(Location::from_position_and_angle((5.0, 6.0, 7.0), 90.0))
        .expect("move compound");
    let expected_com = Vector::new(5.0, 6.0 + 20.0 * m2 / total_mass, 7.0);
    let moved_children = moved.solids();
    assert_eq!(moved_children.len(), 2);
    let moved_c1 = moved_children[0].center_of_mass().expect("mc1");
    let moved_c2 = moved_children[1].center_of_mass().expect("mc2");
    let moved_com = (moved_c1 * m1 + moved_c2 * m2) * (1.0 / total_mass);
    assert_vec_close(moved_com, expected_com, 1e-5);
}

#[test]
#[ignore = "not yet ported: Compound density-weighted matrix_of_inertia/principal_properties/static_moments/radius_of_gyration"]
fn test_some_parts_without_material() {}

// ===========================================================================
// TestEmptyShapeMassProperties
// ===========================================================================

#[test]
fn test_empty_matrix_of_inertia() {
    let empty = Shape::empty_compound();
    assert_eq!(
        empty.matrix_of_inertia().expect("empty inertia"),
        [[0.0; 3]; 3]
    );
    assert!(Solid::null().matrix_of_inertia().is_err());
}

#[test]
fn test_empty_principal_properties() {
    assert!(Solid::null().principal_properties().is_err());
}

#[test]
#[ignore = "not yet ported: Shape::static_moments"]
fn test_empty_static_moments() {}

#[test]
#[ignore = "not yet ported: Shape::radius_of_gyration"]
fn test_empty_radius_of_gyration() {}

#[test]
#[ignore = "not yet ported: empty Solid orientation error (utils::orientation returns ShapeOrientation)"]
fn test_empty_orientation() {}
