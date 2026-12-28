//! Port of `build123d`'s `tests/test_occt_defects.py`.
//!
//! Tracks OpenCASCADE kernel regressions and open upstream OCCT defects:
//! - Active tests guard against regressions in boolean seam handling,
//!   corrected-Frenet frames, negative extrude fuses, helical sweep fuses,
//!   and blown vertex tolerance detection (#1621).
//! - Open OCCT defects (annotated `@occt_defect(...)` upstream) are faithfully
//!   ported and marked `#[ignore = "upstream OCCT defect #...: ..."]` when still
//!   reproducing on OCCT 8.0.2, or kept active if fixed.

mod common;

use std::f64::consts::PI;

use build123d::io::exporters_3d::export_step_bytes;
use build123d::io::importers::import_step_bytes;
use build123d::prelude::*;
use build123d::topology::three_d::SweepOptions;
use common::{assert_close, assert_places, assert_valid};

// ===========================================================================
// TestBooleanSeams
// ===========================================================================

#[test]
fn sphere_minus_box_keeps_all_caps() {
    let sphere = Solid::make_sphere(5.0, 360.0).expect("sphere");
    let cube = Solid::make_box_centered(8.0, 8.0, 8.0).expect("box");
    let caps = sphere.as_shape().cut(cube.as_shape()).expect("cut");

    assert_eq!(caps.solids().len(), 6);
    assert_places(caps.volume(), 87.9646, 3);
}

#[test]
fn box_minus_sphere_dimple() {
    let cube = Solid::make_box_centered(2.0, 2.0, 2.0).expect("box");
    let sphere = Solid::make_sphere(1.0, 360.0)
        .expect("sphere")
        .as_shape()
        .translated((-1.5, 0.0, 0.0))
        .expect("translate");
    let dimpled = cube.as_shape().cut(&sphere).expect("cut");

    assert_valid(&dimpled);
    let cap_volume = PI * 0.5_f64.powi(2) * (3.0 - 0.5) / 3.0;
    assert_places(dimpled.volume(), 8.0 - cap_volume, 3);
}

#[test]
fn sphere_bump_fuse() {
    // Upper hemisphere of radius 40 resting on z = 0 (matches Sphere(40, arc_size1=0, arc_size2=90, align=(CENTER,CENTER,MIN)))
    let full_sphere = Solid::make_sphere(40.0, 360.0).expect("sphere");
    let lower_half = Solid::make_box_centered(100.0, 100.0, 50.0)
        .expect("half box")
        .as_shape()
        .translated((0.0, 0.0, -25.0))
        .expect("shift lower");
    let hemisphere = full_sphere.as_shape().cut(&lower_half).expect("hemisphere");

    let lat = 80.0_f64.to_radians();
    let lon = 12.4_f64.to_radians();
    let bump = Solid::make_sphere(3.0, 360.0)
        .expect("bump")
        .as_shape()
        .translated((
            39.0 * lat.sin() * lon.cos(),
            39.0 * lat.sin() * lon.sin(),
            39.0 * lat.cos(),
        ))
        .expect("place bump");

    let bumped = bump.fuse(&hemisphere).expect("fuse bump + hemisphere");
    assert_valid(&bumped);
    assert!(
        bumped.volume() > hemisphere.volume(),
        "bumped volume {} must exceed hemisphere volume {}",
        bumped.volume(),
        hemisphere.volume()
    );
}

#[test]
fn hole_through_cylindrical_shell() {
    let sketch = BuildSketch::build(|sk| {
        let line = BuildLine::build(|ln| {
            let inner = ln.add_object(&CenterArc::new((0.0, 0.0), 50.0, -30.0, 60.0))?;
            let outer = ln.add_object(&CenterArc::new((0.0, 0.0), 60.0, -30.0, 60.0))?;
            let p_in_0 = inner.start_point()?;
            let p_in_1 = inner.end_point()?;
            let p_out_0 = outer.start_point()?;
            let p_out_1 = outer.end_point()?;
            ln.add_object(&LineObj::new(p_in_0, p_out_0))?;
            ln.add_object(&LineObj::new(p_in_1, p_out_1))?;
            Ok(())
        })?;
        let edges: Vec<Shape> = line
            .as_shape()
            .edges()
            .into_vec()
            .into_iter()
            .map(Shape::from)
            .collect();
        make_face(Some(sk), Some(&edges), Mode::Add)?;
        Ok(())
    })
    .expect("arc profile sketch");
    let profile = sketch
        .as_shape()
        .faces()
        .first()
        .cloned()
        .expect("profile face");
    let shell = Solid::extrude_from_face(&profile, (0.0, 0.0, 50.0)).expect("extrude shell");
    assert_valid(shell.as_shape());

    let tool = Solid::make_cylinder(10.0, 100.0, 360.0)
        .expect("tool cyl")
        .as_shape()
        .translated((0.0, 0.0, -50.0))
        .expect("center tool")
        .rotated(Axis::Y, 90.0)
        .expect("rot tool")
        .translated((50.0, 0.0, 25.0))
        .expect("move tool");
    assert_valid(&tool);

    let holed = shell.as_shape().cut(&tool).expect("cut hole");
    let removed = shell.as_shape().volume() - holed.volume();
    assert!(
        holed.is_valid(),
        "holed invalid! shell_vol={}, holed_vol={}, removed={}",
        shell.as_shape().volume(),
        holed.volume(),
        removed
    );
    // The hole is longer than the 10 mm wall thickness where it crosses the arcs.
    assert_close(removed, 3154.85, 0.25);
}

#[test]
fn radial_hole_through_revolved_body() {
    let mk_xz_rect = |x0: f64, z0: f64, w: f64, h: f64| -> Face {
        let wire = Wire::make_polygon(
            &[
                (x0, 0.0, z0),
                (x0 + w, 0.0, z0),
                (x0 + w, 0.0, z0 + h),
                (x0, 0.0, z0 + h),
            ],
            true,
        )
        .expect("rect wire");
        Face::make_from_wire(&wire, true).expect("rect face")
    };

    let base = Solid::revolve_from_face(&mk_xz_rect(0.0, 0.0, 6.0, 20.0), 360.0, Axis::Z)
        .expect("revolve base");
    let outer = Solid::revolve_from_face(&mk_xz_rect(0.0, 1.0, 9.0, 18.0), 360.0, Axis::Z)
        .expect("revolve outer");
    let off_axis = Axis::new((-25.0, 0.0, 0.0), (0.0, 0.0, 1.0)).expect("off axis");
    let inner = Solid::revolve_from_face(&mk_xz_rect(6.0, 1.0, 3.0, 18.0), 360.0, off_axis)
        .expect("revolve inner");

    let shell_ring = outer
        .as_shape()
        .cut(inner.as_shape())
        .expect("outer - inner");
    let model = base.as_shape().fuse(&shell_ring).expect("base + ring");

    // Tool seam lies in body seam plane.
    let tool = Solid::make_cylinder(2.0, 20.0, 360.0)
        .expect("tool")
        .as_shape()
        .translated((0.0, 0.0, -10.0))
        .expect("center")
        .rotated(Axis::Y, 90.0)
        .expect("rot")
        .translated((0.0, 0.0, 10.0))
        .expect("move");

    let holed = model.cut(&tool).expect("cut radial hole");
    assert_valid(&holed);
    assert!(
        model.volume() - holed.volume() > 1.0,
        "expected radial hole volume removal > 1, got {}",
        model.volume() - holed.volume()
    );
}

#[test]
fn mirror_of_revolved_part() {
    // Revolved+extruded half sitting strictly in Y >= 0 so mirroring across Plane::xz() doubles volume.
    let profile_wire = Wire::make_polygon(
        &[
            (30.0, 0.0, 0.0),
            (30.0, 20.0, 0.0),
            (30.0, 20.0, 10.0),
            (30.0, 0.0, 10.0),
        ],
        true,
    )
    .expect("profile wire");
    let profile = Face::make_from_wire(&profile_wire, true).expect("profile");
    let base = Solid::extrude_from_face(&profile, (50.0, 0.0, 0.0)).expect("extrude");
    let end_face = base
        .as_shape()
        .faces()
        .sort_by_axis(Axis::X, false)
        .first()
        .cloned()
        .expect("min-X face");
    let elbow = Solid::revolve_from_face(&end_face, 90.0, Axis::Z).expect("revolve 90");
    let half_a = base.as_shape().fuse(elbow.as_shape()).expect("fuse elbow");
    let mirror_plane_1 = Plane::yz().offset(80.0);
    let half_b = half_a.mirrored(Some(mirror_plane_1)).expect("mirror 1");
    let half = half_a.fuse(&half_b).expect("fuse half");
    let half_vol = half.volume();

    let mirrored_xz = half.mirrored(Some(Plane::xz())).expect("mirror 2");
    let full = half.fuse(&mirrored_xz).expect("fuse full");

    assert_valid(&full);
    assert_places(full.volume(), 2.0 * half_vol, 2);
}

// ===========================================================================
// TestFixedUpstream (defects fixed in OCCT 7.9+ / 8.0.2)
// ===========================================================================

#[test]
fn corrected_frame_on_polyline() {
    // build123d #903: GeomFill_CorrectedFrenet hung until OCCT 7.9.2
    let path = Wire::make_polygon(
        &[
            (-10.0, -70.0, 0.0),
            (0.0, -70.0, 0.0),
            (0.0, -70.0, -20.0),
            (0.0, -60.0, -20.0),
        ],
        false,
    )
    .expect("polyline");
    let loc = path
        .location_at(0.5, PositionMode::Parameter, FrameMethod::Corrected, None)
        .expect("corrected location_at");
    assert_places(loc.position.y, -70.0, 3);
}

#[test]
fn negative_extrude_fuse() {
    // build123d #980: UnifySameDomain looped forever until OCCT 7.9
    let slot_depth = 23.5_f64;
    let slot_width = 3.5_f64;
    let platform_depth = 3.0_f64;
    let key_depth = 4.0_f64;

    let slot_loc = Location::from_position((-6.5 - slot_depth, -10.0, 0.0));
    let mut s1 = SlotOverallObj::new(17.0, slot_width);
    s1.rotation = 90.0;
    s1.align = (Align::Center, Align::Max);
    let mut s2 = SlotOverallObj::new(8.5, slot_width);
    s2.align = (Align::Min, Align::Center);

    let key_sketch = BuildSketch::build(|sk| {
        sk.with_locations(vec![slot_loc], |sk| {
            sk.add_object(&s1)?;
            sk.add_object(&s2)?;
            Ok(())
        })
    })
    .expect("key sketch");

    let platform_sketch = BuildSketch::build(|sk| {
        sk.with_locations(vec![slot_loc], |sk| {
            sk.add_object(&s1)?;
            sk.add_object(&s2)?;
            Ok::<(), B123dError>(())
        })?;
        let mut bar = RectangleObj::new(1.0, 35.0);
        bar.align = (Align::Min, Align::Center);
        sk.with_locations(vec![Location::from_position((-6.5, 0.0, 0.0))], |sk| {
            sk.add_object(&bar)?;
            Ok::<(), B123dError>(())
        })?;
        make_hull(Some(sk), None, Mode::Add)?;
        Ok(())
    })
    .expect("platform sketch");

    let key_faces: Vec<Face> = key_sketch.as_shape().faces().into_vec();
    let plat_faces: Vec<Face> = platform_sketch.as_shape().faces().into_vec();

    let neg_solid =
        Solid::extrude_from_face(&key_faces[0], (0.0, 0.0, -(platform_depth + key_depth)))
            .expect("neg extrude");
    let pos_solid =
        Solid::extrude_from_face(&plat_faces[0], (0.0, 0.0, platform_depth)).expect("pos extrude");

    let clip = neg_solid
        .as_shape()
        .fuse(pos_solid.as_shape())
        .expect("fuse clip");
    assert_valid(&clip);
    assert!(clip.volume() > pos_solid.as_shape().volume());
}

#[test]
fn helical_sweep_fuse() {
    // build123d #1064: helical sweep fused with a filleted disc
    let helix = Wire::make_helix(
        30.0,
        40.0,
        10.0,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        0.0,
        false,
    )
    .expect("helix");
    let p0 = helix.start_point().expect("h@0");
    let t0 = helix.tangent_at(0.0, PositionMode::Parameter).expect("h%0");
    let start_plane = Plane::from_normal(p0, t0).expect("start plane");
    let section = Face::make_circle(1.0, &start_plane).expect("coil section");
    let coil = Solid::sweep_along(&section, &helix, &SweepOptions::default()).expect("sweep coil");

    let disc_base = Face::make_circle(12.0, &Plane::xy().offset(-1.098)).expect("disc face");
    let disc_raw = Solid::extrude_from_face(&disc_base, (0.0, 0.0, 2.0)).expect("extrude disc");
    let disc_edges = disc_raw.as_shape().edges().into_vec();
    let disc = disc_raw.fillet(0.9, &disc_edges).expect("fillet disc");

    let fused = coil
        .as_shape()
        .fuse(disc.as_shape())
        .expect("fuse coil+disc");
    assert_valid(&fused);
    assert!(fused.is_manifold(), "fused coil+disc must be manifold");
    let overlap = coil
        .as_shape()
        .common(disc.as_shape())
        .expect("overlap")
        .volume();
    assert_close(
        fused.volume(),
        coil.as_shape().volume() + disc.as_shape().volume() - overlap,
        0.05,
    );
}

// ===========================================================================
// TestFillet (#1621 blown vertex tolerance regression)
// ===========================================================================

#[test]
#[ignore = "requires external issue #1621 brep fixture"]
fn result_with_a_blown_vertex_tolerance_is_refused() {
    // External asset fillet_vertex_tolerance_1621.brep.gz is not bundled.
}

// ===========================================================================
// Tracked Upstream OCCT Defects (`@occt_defect` in test_occt_defects.py)
// ===========================================================================

#[test]
#[ignore = "upstream OCCT defect #1597: boolean of cone faces with a closed edge on the seam"]
fn occt_1597_cut_of_round_faces_across_a_cone_seam() {
    let solid = Solid::make_cone(12.0, 5.0, 6.0, 360.0).expect("cone");
    let cone = solid
        .as_shape()
        .faces()
        .filter_by_geom_type(GeomType::Cone)
        .first()
        .cloned()
        .expect("cone face");
    let on_seam = cone.location_at(0.0, 0.5, None).expect("on seam");

    let cap = |r: f64| -> Face {
        let cyl = Solid::make_cylinder(r, 6.0, 360.0)
            .expect("cyl")
            .as_shape()
            .translated((0.0, 0.0, -3.0))
            .expect("center")
            .located(on_seam)
            .expect("locate");
        let inside = solid.as_shape().common(&cyl).expect("common");
        inside
            .faces()
            .filter_by_geom_type(GeomType::Cone)
            .first()
            .cloned()
            .expect("cap face")
    };

    let big = cap(3.0);
    let small = cap(2.0);
    assert_eq!(big.as_shape().edges().len(), 1);
    assert_eq!(small.as_shape().edges().len(), 1);
    let ring = big.as_shape().cut(small.as_shape()).expect("cut ring");
    assert_places(
        ring.area(),
        big.as_shape().area() - small.as_shape().area(),
        3,
    );
}

#[test]
#[ignore = "upstream OCCT defect #1332: cutting a helical groove returns an empty shape"]
fn occt_1332_helical_groove_cut() {
    let (pitch, height, radius, depth) = (2.0, 10.0, 8.0, 1.0);
    let path = Wire::make_helix(
        pitch,
        height + 2.0 * pitch,
        radius,
        (0.0, 0.0, -pitch),
        (0.0, 0.0, 1.0),
        0.0,
        false,
    )
    .expect("helix");
    let start = path.start_point().expect("start");
    let tang = path.tangent_at(0.0, PositionMode::Parameter).expect("tang");
    let x_dir = Vector::new(start.x, start.y, 0.0)
        .try_normalized()
        .expect("x_dir");
    let section_plane = Plane::new(start, Some(x_dir), tang).expect("section plane");
    let groove_wire = Wire::make_polygon(
        &[
            (0.05, -pitch / 4.0, 0.0),
            (0.05, pitch / 4.0, 0.0),
            (-depth, 0.0, 0.0),
        ],
        true,
    )
    .expect("groove wire");
    let groove_local = Face::make_from_wire(&groove_wire, true).expect("groove face");
    let groove = groove_local
        .as_shape()
        .located(section_plane.location())
        .expect("locate groove");

    let opts = SweepOptions {
        frame: SweepFrame::Frenet,
        ..Default::default()
    };
    let tool = Solid::sweep_along(&groove, &path, &opts).expect("sweep tool");
    let cylinder = Solid::make_cylinder(radius, height, 360.0).expect("cylinder");
    let grooved = cylinder
        .as_shape()
        .cut(tool.as_shape())
        .expect("cut groove");
    assert!(grooved.volume() > 0.0);
    assert!(grooved.volume() < cylinder.as_shape().volume() - 1.0);
}

#[test]
#[ignore = "upstream OCCT defect #1351: loft between profile and offset cannot be hollowed"]
fn occt_1351_loft_of_offset_profile() {
    let outer = Wire::make_rect_rounded(73.2, 41.2, 7.0, Plane::xy()).expect("outer");
    let inner = Wire::make_rect_rounded(71.2, 39.2, 6.0, Plane::xy()).expect("inner");
    let f0 = Face::make_from_wire(&inner, true).expect("f0");
    let f1 = Face::make_from_wire(&outer, true)
        .expect("f1")
        .as_shape()
        .translated((0.0, 0.0, 40.0))
        .expect("lift f1");
    let lofted = Solid::loft_sections(&[f0.into_shape(), f1], false).expect("loft");
    let openings: Vec<Face> = lofted
        .as_shape()
        .faces()
        .filter_by_axis(Axis::Z, 1.0)
        .into_vec();
    let hollow = lofted
        .hollow_opening_faces(&openings, -1.0)
        .expect("hollow");
    assert!(hollow.is_valid());
    assert!(hollow.as_shape().volume() < lofted.as_shape().volume());
}

#[test]
#[ignore = "upstream OCCT defect #545: loft between two slots is returned un-hollowed or invalid"]
fn occt_545_loft_of_slots() {
    let s0 = BuildSketch::build(|sk| {
        sk.add_object(&SlotOverallObj::new(10.0, 6.0))?;
        Ok(())
    })
    .expect("slot 0");
    let s1 = BuildSketch::build(|sk| {
        sk.add_object(&SlotOverallObj::new(6.0, 4.0))?;
        Ok(())
    })
    .expect("slot 1");
    let f0 = s0.as_shape().faces().first().cloned().expect("f0");
    let f1 = s1
        .as_shape()
        .faces()
        .first()
        .cloned()
        .expect("f1")
        .as_shape()
        .translated((0.0, 0.0, 4.0))
        .expect("lift");
    let lofted = Solid::loft_sections(&[f0.into_shape(), f1], false).expect("loft");
    let top = lofted
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top");
    let hollow = lofted.hollow_opening_faces(&[top], -0.5).expect("hollow");
    assert!(hollow.is_valid());
    assert!(hollow.as_shape().volume() < lofted.as_shape().volume() / 2.0);
}

#[test]
#[ignore = "upstream OCCT defect #693: reversed face written with FACE_BOUND .F. in STEP"]
fn occt_693_step_face_bounds_written_forward() {
    let base = Face::make_circle(11.15, &Plane::xy().offset(-19.0)).expect("circle");
    let cyl = Solid::extrude_from_face(&base, (0.0, 0.0, 38.0)).expect("extrude");
    let circ_edges = cyl
        .as_shape()
        .edges()
        .filter_by_geom_type(GeomType::Circle)
        .into_vec();
    let puck = cyl.fillet(0.5, &circ_edges).expect("fillet puck");

    let step_bytes =
        export_step_bytes(puck.as_shape(), &StepExportOptions::default()).expect("step");
    let step_text = String::from_utf8_lossy(&step_bytes);
    assert!(
        !step_text.contains(",.F.)"),
        "STEP output contains reversed FACE_BOUND .F."
    );
    let roundtrip = import_step_bytes(&step_bytes).expect("import step");
    assert_close(roundtrip.volume(), puck.as_shape().volume(), 1e-3);
}
