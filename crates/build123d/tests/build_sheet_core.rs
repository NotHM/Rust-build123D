//! Core regression suite ported from `build123d tests/test_build_sheet.py`.
//!
//! Exercises the surface-native [`BuildSheet`] builder and every sheet-metal
//! operation family:
//! - [`SheetMetalParameters`] defaults & validation
//! - Base blanks, sketch cutouts, coplanar merges, atomic disconnect rejection,
//!   workplane placement, and reference surface offsets (`Inside`/`Outside`/`Mid`/`Neutral`)
//! - Sheet selectors (`bends`, `flats`, `rims`, `fold_lines`)
//! - `edge_flange` / `flange` (+90°/-90°, reference radii, positive/negative gaps,
//!   multi-edge tray, `BendPosition`, `LengthFrom`, `LengthMode`, algebra mode)
//! - `jog` (split fold line + free edge stepped flange + blank area roundtrip)
//! - `hem` (`Flat`, `Open`, `Teardrop`, `Rolled` + validation)
//! - `miter_flange`, `corner_relief`, `corner_close`, `bend_relief`
//! - `fold`, `unfold` (alignment + neutral-axis area), `refold` (L/U/Z-bend + partial factor),
//!   and `sheet_shells` solid skin extraction

mod common;

use std::f64::consts::{FRAC_PI_2, PI};

use build123d::builder::ops::sheet::{
    bend_relief_in, corner_close_in, corner_relief_in, edge_flange_algebra, edge_flange_in,
    fold_in, hem_algebra, hem_in, jog_in, miter_flange_in, refold, sheet_shells, unfold_in,
    BendReliefOptions, CornerCloseOptions, CornerReliefOptions, EdgeFlangeOptions, FoldOptions,
    HemOptions, JogOptions, MiterOptions, RefoldOptions, UnfoldOptions,
};
use build123d::prelude::*;
use build123d::topology::sheet_utils::cylinder_info;
use common::{assert_close, assert_places, assert_valid, LOOSE_TOL};

fn right_edge(sheet: &Shell) -> Edge {
    sheet
        .as_shape()
        .edges()
        .filter_by_axis(Axis::Y, 1.0)
        .sort_by_axis(Axis::X, false)
        .last()
        .cloned()
        .expect("expected +X edge on XY rectangular sheet")
}

fn new_rect_sheet(width: f64, height: f64, params: SheetMetalParameters) -> BuildSheet {
    let mut bs = BuildSheet::new(params).expect("BuildSheet::new");
    bs.with_sketch(Mode::Add, |s| {
        s.add(Face::make_rect(width, height, &Plane::xy())?)?;
        Ok(())
    })
    .expect("base rect sketch");
    bs
}

// ===========================================================================
// TestSheetMetalParameters
// ===========================================================================

#[test]
fn sheet_metal_parameters_defaults_and_validation() {
    let p = SheetMetalParameters::from_thickness(1.0).expect("valid thickness=1");
    assert_eq!(p.bend_radius, None);
    assert_close(p.resolved_bend_radius(), 1.0, 1e-12);
    assert_close(p.k_factor, 0.5, 1e-12);
    assert_eq!(p.sheet_surface, SheetSurface::Inside);

    let p2 = SheetMetalParameters::new(1.0, Some(2.0), 0.4, SheetSurface::Mid).expect("custom");
    assert_close(p2.resolved_bend_radius(), 2.0, 1e-12);

    assert!(SheetMetalParameters::from_thickness(0.0).is_err());
    assert!(SheetMetalParameters::from_thickness(-1.0).is_err());
    assert!(SheetMetalParameters::new(1.0, Some(-1.0), 0.5, SheetSurface::Inside).is_err());
    assert!(SheetMetalParameters::new(1.0, None, 1.5, SheetSurface::Inside).is_err());
    assert!(SheetMetalParameters::new(1.0, None, -0.1, SheetSurface::Inside).is_err());
}

// ===========================================================================
// TestBuildSheetBase
// ===========================================================================

#[test]
fn base_blank_hole_coplanar_merge_and_atomic_disconnect() {
    let params = SheetMetalParameters::from_thickness(1.0).expect("params");
    let mut bs = new_rect_sheet(100.0, 60.0, params);
    assert_eq!(bs.faces(Select::All).expect("faces").len(), 1);
    assert_places(bs.area().expect("area"), 6000.0, 4);

    // Cut a R=10 circular hole out of the blank
    bs.with_sketch(Mode::Subtract, |s| {
        s.add(Face::make_circle(10.0, &Plane::xy())?)?;
        Ok(())
    })
    .expect("cut circle");
    let expected_area = 6000.0 - PI * 100.0;
    assert_places(bs.area().expect("area after hole"), expected_area, 3);
    let solid = bs.to_solid().expect("to_solid");
    assert_valid(solid.as_shape());
    assert_close(solid.as_shape().volume(), expected_area, 0.25);

    // Touching coplanar sketches merge cleanly into one sheet
    let params2 = SheetMetalParameters::from_thickness(2.0).expect("params2");
    let mut merged = new_rect_sheet(10.0, 10.0, params2);
    let adjacent = Face::make_rect(10.0, 10.0, &Plane::xy())
        .expect("adj")
        .as_shape()
        .translated((10.0, 0.0, 0.0))
        .expect("shift");
    merged.add(adjacent).expect("add touching");
    assert_places(merged.area().expect("merged area"), 200.0, 3);
    assert_close(
        merged.to_solid().expect("solid").as_shape().volume(),
        400.0,
        0.25,
    );

    // Disconnected addition must fail atomically leaving sheet_local intact
    let area_before = merged.area().expect("area before");
    let disconnected = Face::make_rect(10.0, 10.0, &Plane::xy())
        .expect("disc")
        .as_shape()
        .translated((50.0, 0.0, 0.0))
        .expect("shift far");
    assert!(merged.add(disconnected).is_err());
    assert_places(
        merged.area().expect("area after failed add"),
        area_before,
        5,
    );
}

#[test]
fn reference_surface_offsets_and_workplane_placement() {
    let cases = [
        (SheetSurface::Inside, -2.0_f64, 0.0_f64),
        (SheetSurface::Outside, 0.0, 2.0),
        (SheetSurface::Mid, -1.0, 1.0),
        (SheetSurface::Neutral, -1.5, 0.5),
    ];
    for (surf, exp_min_z, exp_max_z) in cases {
        let params = SheetMetalParameters::new(2.0, None, 0.25, surf).expect("params");
        let bs = new_rect_sheet(10.0, 10.0, params);
        let solid = bs.to_solid().expect("to_solid");
        let bb = solid.as_shape().bounding_box().expect("bbox");
        assert_close(bb.min().z, exp_min_z, 1e-4);
        assert_close(bb.max().z, exp_max_z, 1e-4);
        assert_close(solid.as_shape().volume(), 200.0, 0.05);
    }

    // Workplane placement on Plane::xz()
    let params = SheetMetalParameters::from_thickness(1.0).expect("params");
    let mut xz = BuildSheet::on(Plane::xz(), params).expect("BuildSheet::on(XZ)");
    xz.with_sketch(Mode::Add, |s| {
        s.add(Face::make_rect(10.0, 10.0, &Plane::xy())?)?;
        Ok(())
    })
    .expect("rect");
    let placed = xz.sheet().expect("placed sheet");
    let bb = placed.bounding_box().expect("bb");
    assert_close(bb.size().y, 0.0, 1e-5);
    assert_close(bb.size().x, 10.0, 1e-4);
    assert_close(bb.size().z, 10.0, 1e-4);
}

#[test]
fn sheet_selectors_bends_flats_and_rims() {
    let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).expect("p");
    let mut bs = new_rect_sheet(100.0, 60.0, params);
    let x_edges = bs
        .edges(Select::All)
        .expect("edges")
        .filter_by_axis(Axis::X, 1.0)
        .into_vec();
    edge_flange_in(&mut bs, &x_edges, EdgeFlangeOptions::new(20.0)).expect("2 flanges");

    let bends = bs.bends(Select::All).expect("bends");
    let flats = bs.flats(Select::All).expect("flats");
    let all_faces = bs.faces(Select::All).expect("faces");
    assert_eq!(bends.len(), 2);
    assert_eq!(flats.len(), 3);
    assert_eq!(bends.len() + flats.len(), all_faces.len());
    assert!(!bs.rims(Select::All).expect("rims").is_empty());
}

// ===========================================================================
// TestFlange (flanges, reference radii, gaps, multi-edge, BendPosition, Algebra)
// ===========================================================================

#[test]
fn flange_surface_material_and_positive_negative_angles() {
    let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).expect("p");
    let mut bs = new_rect_sheet(100.0, 60.0, params);
    let edge = right_edge(bs.sheet_local());
    let shell = edge_flange_in(&mut bs, &[edge], EdgeFlangeOptions::new(10.0)).expect("flange");

    assert_eq!(
        shell
            .as_shape()
            .faces()
            .filter_by_geom_type(GeomType::Plane)
            .len(),
        2
    );
    assert_eq!(
        shell
            .as_shape()
            .faces()
            .filter_by_geom_type(GeomType::Cylinder)
            .len(),
        1
    );
    assert_valid(shell.as_shape());

    let solid = bs.to_solid().expect("solid");
    assert_valid(solid.as_shape());
    let sector = (PI / 4.0) * (3.0_f64.powi(2) - 2.0_f64.powi(2)) * 60.0;
    assert_close(solid.as_shape().volume(), 6000.0 + sector + 600.0, 0.5);
    let bb = solid.as_shape().bounding_box().expect("bb");
    assert_close(bb.max().z, 12.0, 1e-2);
    assert_close(bb.max().x, 53.0, 1e-2);

    // Positive vs negative bend direction
    for angle in [90.0_f64, -90.0] {
        let mut s = new_rect_sheet(20.0, 10.0, params);
        let e = right_edge(s.sheet_local());
        edge_flange_in(&mut s, &[e], EdgeFlangeOptions::new(5.0).with_angle(angle))
            .expect("flange");
        let bb = s.sheet().expect("sh").bounding_box().expect("bb");
        if angle > 0.0 {
            assert!(bb.max().z > 0.0);
            assert_close(bb.min().z, 0.0, 1e-4);
        } else {
            assert!(bb.min().z < 0.0);
            assert_close(bb.max().z, 0.0, 1e-4);
        }
    }
}

#[test]
fn flange_reference_surface_bend_radius_matrix() {
    let pos_cases = [
        (SheetSurface::Inside, 2.0_f64),
        (SheetSurface::Outside, 3.0),
        (SheetSurface::Mid, 2.5),
        (SheetSurface::Neutral, 2.25),
    ];
    let neg_cases = [
        (SheetSurface::Inside, 3.0_f64),
        (SheetSurface::Outside, 2.0),
        (SheetSurface::Mid, 2.5),
        (SheetSurface::Neutral, 2.75),
    ];

    for (angle, cases) in [(90.0_f64, pos_cases), (-90.0, neg_cases)] {
        for (surface, expected_r) in cases {
            let params = SheetMetalParameters::new(1.0, Some(2.0), 0.25, surface).expect("p");
            let mut bs = new_rect_sheet(20.0, 10.0, params);
            let e = right_edge(bs.sheet_local());
            edge_flange_in(&mut bs, &[e], EdgeFlangeOptions::new(5.0).with_angle(angle))
                .expect("flange");
            let bend = bs
                .bends(Select::All)
                .expect("bends")
                .first()
                .cloned()
                .expect("1 bend");
            let info = cylinder_info(&bend).expect("cyl info");
            assert_close(info.source_radius, expected_r, 1e-4);
            assert_valid(bs.to_solid().expect("solid").as_shape());
        }
    }
}

#[test]
fn flange_gaps_multi_edge_positions_and_algebra_mode() {
    let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).expect("p");

    // Asymmetric gaps (5, 10) trim 60 mm edge down to 45 mm
    let mut gapped = new_rect_sheet(100.0, 60.0, params);
    let e = right_edge(gapped.sheet_local());
    edge_flange_in(
        &mut gapped,
        &[e],
        EdgeFlangeOptions::new(10.0).with_gaps(5.0, 10.0),
    )
    .expect("gapped flange");
    let trimmed = 45.0;
    let sector = (PI / 4.0) * (9.0 - 4.0) * trimmed;
    assert_close(
        gapped.to_solid().expect("solid").as_shape().volume(),
        6000.0 + sector + 10.0 * trimmed,
        0.5,
    );

    // 4-sided tray with uniform gap
    let mut tray = new_rect_sheet(100.0, 60.0, params);
    let all_edges = tray
        .edges(Select::All)
        .expect("edges")
        .filter_by_geom_type(GeomType::Line)
        .into_vec();
    edge_flange_in(
        &mut tray,
        &all_edges,
        EdgeFlangeOptions::new(10.0).with_gap(3.1),
    )
    .expect("4-sided tray");
    assert_eq!(tray.bends(Select::All).expect("bends").len(), 4);
    assert_eq!(tray.flats(Select::All).expect("flats").len(), 5);
    assert_valid(tray.to_solid().expect("tray solid").as_shape());

    // BendPosition variants (`BendOutside`, `MaterialInside`, `MaterialOutside`)
    for (pos, expected_max_x) in [
        (BendPosition::BendOutside, 52.0_f64),
        (BendPosition::MaterialInside, 50.0),
        (BendPosition::MaterialOutside, 49.0),
    ] {
        let mut bs = new_rect_sheet(100.0, 40.0, params);
        let e = right_edge(bs.sheet_local());
        edge_flange_in(
            &mut bs,
            &[e],
            EdgeFlangeOptions::new(10.0).with_position(pos),
        )
        .expect("positioned flange");
        let bb = bs.sheet().expect("sh").bounding_box().expect("bb");
        assert!(
            bb.max().x <= expected_max_x + 2.0 && bb.max().x >= expected_max_x - 2.0,
            "position {pos:?}: max.x={}",
            bb.max().x
        );
    }

    // LengthFrom & LengthMode variants
    for lf in [
        LengthFrom::Tangent,
        LengthFrom::InnerSharp,
        LengthFrom::OuterSharp,
    ] {
        let mut bs = new_rect_sheet(40.0, 20.0, params);
        let e = right_edge(bs.sheet_local());
        edge_flange_in(
            &mut bs,
            &[e],
            EdgeFlangeOptions::new(12.0).with_length_from(lf),
        )
        .expect("length_from");
        assert_eq!(bs.bends(Select::All).expect("bends").len(), 1);
    }
    for lm in [
        LengthMode::Diagonal,
        LengthMode::Vertical,
        LengthMode::Horizontal,
    ] {
        let mut bs = new_rect_sheet(40.0, 20.0, params);
        let e = right_edge(bs.sheet_local());
        edge_flange_in(
            &mut bs,
            &[e],
            EdgeFlangeOptions::new(12.0)
                .with_angle(60.0)
                .with_length_mode(lm),
        )
        .expect("length_mode");
        assert_eq!(bs.bends(Select::All).expect("bends").len(), 1);
    }

    // Algebra mode `edge_flange_algebra`
    let alg_params =
        SheetMetalParameters::new(1.0, Some(2.0), 0.4, SheetSurface::Outside).expect("p");
    let base_shell = base_flange(
        &Face::make_rect(100.0, 60.0, &Plane::xy()).expect("rect"),
        alg_params,
    )
    .expect("base_flange");
    let alg_edge = right_edge(&base_shell);
    let alg_result = edge_flange_algebra(&[alg_edge], EdgeFlangeOptions::new(10.0), alg_params)
        .expect("algebra flange");
    assert_valid(alg_result.as_shape());
    let cyl = alg_result
        .as_shape()
        .faces()
        .filter_by_geom_type(GeomType::Cylinder)
        .first()
        .cloned()
        .expect("cyl");
    let info = cylinder_info(&cyl).expect("cyl info");
    assert_close(info.source_radius, 3.0, 1e-4);

    // Invalid flange option rejections
    let mut err_bs = new_rect_sheet(20.0, 20.0, params);
    let e = right_edge(err_bs.sheet_local());
    assert!(edge_flange_in(
        &mut err_bs,
        std::slice::from_ref(&e),
        EdgeFlangeOptions::new(0.0)
    )
    .is_err());
    assert!(edge_flange_in(
        &mut err_bs,
        std::slice::from_ref(&e),
        EdgeFlangeOptions::new(5.0).with_angle(0.0)
    )
    .is_err());
    assert!(edge_flange_in(
        &mut err_bs,
        std::slice::from_ref(&e),
        EdgeFlangeOptions::new(5.0).with_radius(-1.0)
    )
    .is_err());
    assert!(edge_flange_in(
        &mut err_bs,
        &[e],
        EdgeFlangeOptions::new(5.0).with_gap(15.0)
    )
    .is_err());
}

// ===========================================================================
// TestJog
// ===========================================================================

#[test]
fn jog_stepped_flange_and_unfold_area_roundtrip() {
    let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).expect("p");
    let allowance = (2.0 + 0.5 * 1.0) * FRAC_PI_2;

    let mut bs = new_rect_sheet(100.0, 60.0, params);
    let rim = right_edge(bs.sheet_local());
    jog_in(
        &mut bs,
        &[rim],
        JogOptions::new(10.0).with_length(15.0).with_gap(5.0),
    )
    .expect("stepped jog");

    assert_eq!(bs.bends(Select::All).expect("bends").len(), 2);
    assert_eq!(bs.flats(Select::All).expect("flats").len(), 3);
    assert_valid(bs.to_solid().expect("jog solid").as_shape());

    let unfolded = unfold_in(&bs, UnfoldOptions::new()).expect("unfold jog");
    let expected_area = 6000.0 + 50.0 * (2.0 * allowance + 5.0 + 15.0);
    assert_close(unfolded.flat.area().expect("flat area"), expected_area, 0.1);

    // Invalid jog options
    let mut bad = new_rect_sheet(100.0, 60.0, params);
    let bad_rim = right_edge(bad.sheet_local());
    assert!(jog_in(
        &mut bad,
        std::slice::from_ref(&bad_rim),
        JogOptions::new(0.0).with_length(10.0)
    )
    .is_err());
    assert!(jog_in(&mut bad, &[bad_rim], JogOptions::new(1.0).with_length(10.0)).is_err());
}

// ===========================================================================
// TestHem
// ===========================================================================

#[test]
fn hem_types_material_volumes_and_validation() {
    let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).expect("p");

    let cases: &[(&str, HemOptions, usize)] = &[
        ("flat", HemOptions::flat(8.0), 3),
        ("open", HemOptions::open(8.0, 2.0), 3),
        ("rolled", HemOptions::rolled(Some(3.0), Some(270.0)), 2),
        ("teardrop", HemOptions::teardrop(12.0, Some(3.0), None), 3),
    ];

    for (label, opts, expected_faces) in cases {
        let mut bs = new_rect_sheet(100.0, 60.0, params);
        let e = right_edge(bs.sheet_local());
        hem_in(&mut bs, &[e], *opts).unwrap_or_else(|err| panic!("hem {label} failed: {err}"));
        assert_eq!(
            bs.faces(Select::All).expect("faces").len(),
            *expected_faces,
            "hem {label} face count"
        );
        assert_eq!(bs.bends(Select::All).expect("bends").len(), 1);
        let solid = bs.to_solid().expect("hem solid");
        assert_valid(solid.as_shape());
        assert!(solid.as_shape().volume() > 6000.0);
    }

    // Exact material volume check for open hem (width=8, opening=2, t=1 -> r_in=1, leg=6)
    let p_open = SheetMetalParameters::from_thickness(1.0).expect("p");
    let mut open_hem = new_rect_sheet(100.0, 60.0, p_open);
    let e = right_edge(open_hem.sheet_local());
    hem_in(&mut open_hem, &[e], HemOptions::open(8.0, 2.0)).expect("open hem");
    let open_sector = (PI / 2.0) * (2.0_f64.powi(2) - 1.0_f64.powi(2)) * 60.0;
    assert_close(
        open_hem.to_solid().expect("solid").as_shape().volume(),
        6000.0 + open_sector + 360.0,
        0.5,
    );

    // Exact material volume check for rolled hem (r=3, roll_angle=270, t=1)
    let p_roll = SheetMetalParameters::new(1.0, Some(3.0), 0.5, SheetSurface::Inside).expect("p");
    let mut rolled_hem = new_rect_sheet(100.0, 60.0, p_roll);
    let e = right_edge(rolled_hem.sheet_local());
    hem_in(&mut rolled_hem, &[e], HemOptions::rolled(None, Some(270.0))).expect("rolled hem");
    let rolled_sector = (270.0_f64.to_radians() / 2.0) * (4.0_f64.powi(2) - 3.0_f64.powi(2)) * 60.0;
    assert_close(
        rolled_hem.to_solid().expect("solid").as_shape().volume(),
        6000.0 + rolled_sector,
        0.5,
    );

    // Algebra mode hem
    let base_shell = base_flange(
        &Face::make_rect(100.0, 60.0, &Plane::xy()).expect("rect"),
        p_open,
    )
    .expect("base_flange");
    let alg = hem_algebra(
        &[right_edge(&base_shell)],
        HemOptions::open(8.0, 2.0),
        p_open,
    )
    .expect("algebra hem");
    assert_eq!(alg.as_shape().faces().len(), 3);

    // Validation errors
    let mut bad = new_rect_sheet(100.0, 60.0, p_open);
    let bad_e = right_edge(bad.sheet_local());
    assert!(hem_in(&mut bad, &[bad_e], HemOptions::open(8.0, 0.0)).is_err());
    assert!(hem_in(&mut bad, &[], HemOptions::flat(8.0)).is_err());
}

// ===========================================================================
// TestMiter, TestCornerRelief, TestCornerClose, TestBendRelief
// ===========================================================================

#[test]
fn miter_flange_and_bend_relief_and_corner_ops() {
    let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).expect("p");

    // Miter a flange corner vertex by 45 degrees
    let mut bs = new_rect_sheet(60.0, 40.0, params);
    let e = right_edge(bs.sheet_local());
    edge_flange_in(&mut bs, &[e], EdgeFlangeOptions::new(15.0)).expect("flange");
    let area_before = bs.area().expect("area before miter");

    let top_vertex = bs
        .vertices(Select::All)
        .expect("verts")
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top vertex");
    miter_flange_in(&mut bs, &[top_vertex], MiterOptions::new(30.0)).expect("miter 30");
    assert!(
        bs.area().expect("area after miter") < area_before,
        "positive miter angle must trim flange area"
    );
    assert_valid(bs.sheet_local().as_shape());

    // Bend relief on a partial flange
    let mut relieved = new_rect_sheet(80.0, 50.0, params);
    let re = right_edge(relieved.sheet_local());
    edge_flange_in(
        &mut relieved,
        &[re],
        EdgeFlangeOptions::new(15.0).with_gap(10.0),
    )
    .expect("partial flange");
    let area_before_relief = relieved.area().expect("area before relief");
    let bend_face = relieved
        .bends(Select::All)
        .expect("bends")
        .first()
        .cloned()
        .expect("bend face");
    bend_relief_in(
        &mut relieved,
        &[bend_face],
        BendReliefOptions::rect(Some(3.0), Some(2.0)),
    )
    .expect("bend_relief");
    assert!(relieved.area().expect("area after relief") < area_before_relief);

    // Corner relief at the (+X, +Y, 0) base corner vertex
    let mut corner_bs = new_rect_sheet(60.0, 60.0, params);
    let adj_edges = vec![
        corner_bs
            .edges(Select::All)
            .expect("e")
            .filter_by_axis(Axis::Y, 1.0)
            .sort_by_axis(Axis::X, false)
            .last()
            .cloned()
            .expect("+X"),
        corner_bs
            .edges(Select::All)
            .expect("e")
            .filter_by_axis(Axis::X, 1.0)
            .sort_by_axis(Axis::Y, false)
            .last()
            .cloned()
            .expect("+Y"),
    ];
    edge_flange_in(
        &mut corner_bs,
        &adj_edges,
        EdgeFlangeOptions::new(15.0).with_gap(2.5),
    )
    .expect("2 adjacent flanges");
    assert_eq!(corner_bs.bends(Select::All).expect("2 bends").len(), 2);

    let corner_vertex = corner_bs
        .vertices(Select::All)
        .expect("verts")
        .into_vec()
        .into_iter()
        .min_by(|a, b| {
            let da = (a.to_vector() - Vector::new(30.0, 30.0, 0.0)).length();
            let db = (b.to_vector() - Vector::new(30.0, 30.0, 0.0)).length();
            da.total_cmp(&db)
        })
        .expect("corner vertex");
    let area_before_cr = corner_bs.area().expect("area");
    corner_relief_in(
        &mut corner_bs,
        &[corner_vertex],
        CornerReliefOptions::round(2.5),
    )
    .expect("corner_relief");
    assert!(corner_bs.area().expect("area after corner relief") < area_before_cr);

    // Corner close on two vertical free edges facing each other across the (+X,+Y) corner
    let mut close_bs = new_rect_sheet(60.0, 60.0, params);
    let adj2 = vec![
        close_bs
            .edges(Select::All)
            .expect("e")
            .filter_by_axis(Axis::Y, 1.0)
            .sort_by_axis(Axis::X, false)
            .last()
            .cloned()
            .expect("+X"),
        close_bs
            .edges(Select::All)
            .expect("e")
            .filter_by_axis(Axis::X, 1.0)
            .sort_by_axis(Axis::Y, false)
            .last()
            .cloned()
            .expect("+Y"),
    ];
    edge_flange_in(
        &mut close_bs,
        &adj2,
        EdgeFlangeOptions::new(15.0).with_gap(3.0),
    )
    .expect("2 flanges for close");
    let mut vertical_rims: Vec<Edge> = close_bs
        .rims(Select::All)
        .expect("rims")
        .filter_by_axis(Axis::Z, 1.0)
        .into_vec();
    vertical_rims.sort_by(|a, b| {
        let pa = a
            .position_at(0.5, PositionMode::Parameter)
            .unwrap_or(Vector::ZERO);
        let pb = b
            .position_at(0.5, PositionMode::Parameter)
            .unwrap_or(Vector::ZERO);
        let da = (pa - Vector::new(32.0, 32.0, 7.5)).length();
        let db = (pb - Vector::new(32.0, 32.0, 7.5)).length();
        da.total_cmp(&db)
    });
    assert!(vertical_rims.len() >= 2, "expected >= 2 vertical rims");
    corner_close_in(
        &mut close_bs,
        &vertical_rims[..2],
        CornerCloseOptions::new(0.5),
    )
    .expect("corner_close");
    assert_valid(close_bs.sheet_local().as_shape());
}

// ===========================================================================
// TestFold, TestUnfold, TestRefold, TestSheetShells
// ===========================================================================

#[test]
fn fold_unfold_refold_l_u_z_bends_and_sheet_shells() {
    let params = SheetMetalParameters::new(2.0, Some(3.0), 0.5, SheetSurface::Inside).expect("p");

    // 1. Fold along a split fold line on a 2-face blank
    let left = Face::make_rect(20.0, 15.0, &Plane::xy()).expect("left");
    let right = Face::try_from(
        Face::make_rect(20.0, 15.0, &Plane::xy())
            .expect("right")
            .as_shape()
            .translated((20.0, 0.0, 0.0))
            .expect("shift"),
    )
    .expect("face");
    let mut split_bs = BuildSheet::new(params).expect("bs");
    split_bs.add(left).expect("add left");
    split_bs.add(right).expect("add right");
    let fold_edges = split_bs.fold_lines(Select::All).expect("fold_lines");
    assert_eq!(fold_edges.len(), 1);
    let mut fold_edge = fold_edges[0].clone();
    let left_face = split_bs
        .flats(Select::All)
        .expect("flats")
        .sort_by_axis(Axis::X, false)
        .first()
        .cloned()
        .expect("left face");
    fold_edge.topo_path.push(left_face.as_shape().clone());
    fold_in(&mut split_bs, &fold_edge, FoldOptions::new(90.0)).expect("fold 90");
    assert_eq!(split_bs.bends(Select::All).expect("bends").len(), 1);
    let unfolded_fold = unfold_in(
        &split_bs,
        UnfoldOptions::new().with_align(Align::Min, Align::Min),
    )
    .expect("unfold folded");
    assert_close(unfolded_fold.flat.area().expect("flat area"), 600.0, 0.1);
    let ubb = unfolded_fold.flat.as_shape().bounding_box().expect("ubb");
    assert_close(ubb.min().x, 0.0, LOOSE_TOL);
    assert_close(ubb.min().y, 0.0, LOOSE_TOL);

    // 2. Z-bend unfold + full refold + partial 50% refold
    let mut z_bs = new_rect_sheet(60.0, 40.0, params);
    let r_edge = right_edge(z_bs.sheet_local());
    edge_flange_in(&mut z_bs, &[r_edge], EdgeFlangeOptions::new(20.0)).expect("bend 1");
    let top_edge = z_bs
        .edges(Select::All)
        .expect("edges")
        .filter_by_axis(Axis::Y, 1.0)
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top edge");
    edge_flange_in(
        &mut z_bs,
        &[top_edge],
        EdgeFlangeOptions::new(15.0).with_angle(-90.0),
    )
    .expect("bend 2");

    let orig_area = z_bs.area().expect("orig z area");
    let z_unfolded = unfold_in(&z_bs, UnfoldOptions::new()).expect("unfold z");
    let expected_z_flat = 40.0 * (60.0 + 20.0 + 15.0 + 2.0 * FRAC_PI_2 * (3.0 + 0.5 * 2.0));
    assert_close(
        z_unfolded.flat.area().expect("z flat area"),
        expected_z_flat,
        0.1,
    );

    let z_refolded = refold(&z_unfolded, params, RefoldOptions::new()).expect("refold z");
    assert_eq!(z_refolded.as_shape().faces().len(), 5);
    assert_close(z_refolded.area().expect("refolded z area"), orig_area, 1e-2);

    let z_partial = refold(
        &z_unfolded,
        params,
        RefoldOptions::new().with_bend_factor(0.5),
    )
    .expect("partial refold z");
    assert_eq!(z_partial.as_shape().faces().len(), 5);

    // 3. `sheet_shells` extracts opposing skins and thickness from a thickened L-bracket
    let l_solid = split_bs.to_solid().expect("L solid");
    let (outer_skin, inner_skin, thickness) =
        sheet_shells(&l_solid, Some(2.0), 1e-4).expect("sheet_shells");
    assert_close(thickness, 2.0, 1e-5);
    assert!(outer_skin.area().expect("outer") >= inner_skin.area().expect("inner"));
}
