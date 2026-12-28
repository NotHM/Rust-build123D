//! Canonical CAD scenes for the `build123d-parity-harness`.
//!
//! Each scene constructs geometry in `build123d-rs`, runs any scene-specific
//! structural invariants (such as sheet-metal unfold/refold roundtrips or
//! primitive detection counts), and carries a matching Python `build123d`
//! script for live side-by-side comparison when Python `build123d` is present.

use std::f64::consts::FRAC_PI_2;

use build123d::builder::ops::sheet::{
    edge_flange_in, refold, unfold_in, EdgeFlangeOptions, RefoldOptions, UnfoldOptions,
};
use build123d::io::brep_from_stl::{detect_primitives_from_stl_bytes, solid_from_stl_bytes};
use build123d::io::exporters_2d::{ExportDXF, ExportSVG};
use build123d::io::exporters_3d::{export_brep_bytes, export_step_bytes, export_stl_bytes};
use build123d::io::import_dxf::import_dxf_str;
use build123d::io::importers::{import_brep_bytes, import_step_bytes, import_svg_str};
use build123d::io::mesher::Mesher;
use build123d::prelude::*;
use build123d::topology::one_d::wire_fillet::fillet_wire_vertices;
use build123d::topology::three_d::SweepOptions;

/// Result of building a single canonical scene in Rust.
pub struct BuiltScene {
    /// Primary shape whose geometric invariants are checked by the harness.
    pub shape: Shape,
    /// Optional extra invariant note emitted in the summary table.
    pub note: String,
    /// Optional Python script returning `shape` in `build123d` for `live-python` mode.
    pub python_script: Option<&'static str>,
}

/// Definition of a canonical parity scene.
pub struct SceneDef {
    pub name: &'static str,
    pub build: fn() -> Result<BuiltScene>,
}

/// Ordered registry of all 16 canonical parity scenes.
pub const SCENES: &[SceneDef] = &[
    SceneDef {
        name: "box_hole_fillet",
        build: scene_box_hole_fillet,
    },
    SceneDef {
        name: "loft_frustum",
        build: scene_loft_frustum,
    },
    SceneDef {
        name: "revolve_ring",
        build: scene_revolve_ring,
    },
    SceneDef {
        name: "sweep_elbow",
        build: scene_sweep_elbow,
    },
    SceneDef {
        name: "sheet_l_bend_unfold_refold",
        build: scene_sheet_l_bend,
    },
    SceneDef {
        name: "sheet_u_bend_unfold_refold",
        build: scene_sheet_u_bend,
    },
    SceneDef {
        name: "sheet_z_bend_unfold_refold",
        build: scene_sheet_z_bend,
    },
    SceneDef {
        name: "step_roundtrip",
        build: scene_step_roundtrip,
    },
    SceneDef {
        name: "brep_roundtrip",
        build: scene_brep_roundtrip,
    },
    SceneDef {
        name: "threemf_roundtrip",
        build: scene_threemf_roundtrip,
    },
    SceneDef {
        name: "dxf_roundtrip",
        build: scene_dxf_roundtrip,
    },
    SceneDef {
        name: "svg_roundtrip",
        build: scene_svg_roundtrip,
    },
    SceneDef {
        name: "gordon_patch",
        build: scene_gordon_patch,
    },
    SceneDef {
        name: "wire_fillet",
        build: scene_wire_fillet,
    },
    SceneDef {
        name: "text_face",
        build: scene_text_face,
    },
    SceneDef {
        name: "brep_from_stl",
        build: scene_brep_from_stl,
    },
];

fn scene_box_hole_fillet() -> Result<BuiltScene> {
    let part = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(60.0, 40.0, 6.0))?;
        p.with_locations(vec![Location::from_position((0.0, 17.0, 18.0))], |p| {
            p.add_object(&BoxObj::new(60.0, 6.0, 30.0))
        })?;
        p.with_locations(vec![Location::from_position((0.0, -5.0, 3.0))], |p| {
            p.add_object_with_mode(&HoleObj::new(4.0, Some(10.0)), Mode::Subtract)
        })?;
        let front_corners: Vec<Shape> = p
            .edges(Select::All)?
            .filter_by_geom_type(GeomType::Line)
            .filter_by_axis(Axis::Z, 1.0)
            .filter_by_position(Axis::Y, -25.0, -15.0, (true, true))
            .into_vec()
            .into_iter()
            .map(Shape::from)
            .collect();
        fillet(p, &front_corners, 3.0)?;
        Ok(())
    })?;

    Ok(BuiltScene {
        shape: part.into_shape(),
        note: "60x40x6 + flange + D8 hole + 2xR3".to_owned(),
        python_script: Some(
            r#"
with BuildPart() as p:
    Box(60, 40, 6)
    with Locations((0, 17, 18)):
        Box(60, 6, 30)
    with Locations((0, -5, 3)):
        Hole(4, depth=10)
    front = p.edges().filter_by(GeomType.LINE).filter_by(Axis.Z).filter_by_position(Axis.Y, -25, -15)
    fillet(front, 3)
shape = p.part
"#,
        ),
    })
}

fn scene_loft_frustum() -> Result<BuiltScene> {
    let bottom = Face::make_rect(20.0, 20.0, &Plane::xy())?;
    let top = Face::make_rect(10.0, 10.0, &Plane::xy().offset(30.0))?;
    let solid = Solid::loft_sections(&[bottom.into_shape(), top.into_shape()], true)?;
    Ok(BuiltScene {
        shape: solid.into_shape(),
        note: "20x20 -> 10x10 h=30 ruled frustum".to_owned(),
        python_script: Some(
            r#"
bottom = Face.make_rect(20, 20)
top = Face.make_rect(10, 10, Plane.XY.offset(30))
shape = loft([bottom, top], ruled=True)
"#,
        ),
    })
}

fn scene_revolve_ring() -> Result<BuiltScene> {
    let w = Wire::make_polygon(
        &[
            (10.0, 0.0, 0.0),
            (14.0, 0.0, 0.0),
            (14.0, 0.0, 10.0),
            (10.0, 0.0, 10.0),
        ],
        true,
    )?;
    let profile = Face::make_from_wire(&w, true)?;
    let solid = Solid::revolve_from_face(&profile, 360.0, Axis::Z)?;
    Ok(BuiltScene {
        shape: solid.into_shape(),
        note: "R10..R14 h=10 360deg ring".to_owned(),
        python_script: Some(
            r#"
w = Wire.make_polygon([(10, 0, 0), (14, 0, 0), (14, 0, 10), (10, 0, 10)], close=True)
shape = revolve(Face(w), axis=Axis.Z, revolution_arc=360)
"#,
        ),
    })
}

fn scene_sweep_elbow() -> Result<BuiltScene> {
    // Quarter-circle spine of radius 25 in XZ plane from (0,0,0) curving to (25,0,25)
    // Center at (25, 0, 0), starting at (0, 0, 0) with tangent +Z, ending at (25, 0, 25) with tangent +X.
    let arc_mid = (
        25.0 - 25.0 * FRAC_PI_2.mul_add(0.5, 0.0).cos(),
        0.0,
        25.0 * FRAC_PI_2.mul_add(0.5, 0.0).sin(),
    );
    let path = Edge::make_three_point_arc((0.0, 0.0, 0.0), arc_mid, (25.0, 0.0, 25.0))?;
    let profile = Face::make_circle(5.0, &Plane::xy())?;
    let solid = Solid::sweep_along(&profile, &path, &SweepOptions::default())?;
    Ok(BuiltScene {
        shape: solid.into_shape(),
        note: "R5 circle swept along R25 90deg arc".to_owned(),
        python_script: Some(
            r#"
import math
mid = (25 - 25 * math.cos(math.pi / 4), 0, 25 * math.sin(math.pi / 4))
path = Edge.make_three_point_arc((0, 0, 0), mid, (25, 0, 25))
profile = Face.make_circle(5, Plane.XY)
shape = sweep(profile, path=path)
"#,
        ),
    })
}

fn scene_sheet_l_bend() -> Result<BuiltScene> {
    let params = SheetMetalParameters::new(2.0, Some(3.0), 0.5, SheetSurface::Inside)?;
    let mut bs = BuildSheet::new(params)?;
    bs.with_sketch(Mode::Add, |s| {
        s.add(Face::make_rect(60.0, 40.0, &Plane::xy())?)?;
        Ok(())
    })?;

    let right_edge = bs
        .edges(Select::All)?
        .filter_by_axis(Axis::Y, 1.0)
        .sort_by_axis(Axis::X, false)
        .last()
        .cloned()
        .ok_or_else(|| B123dError::builder_state("missing +X edge for L-bend"))?;

    edge_flange_in(&mut bs, &[right_edge], EdgeFlangeOptions::new(20.0))?;

    let folded_shell = bs.sheet_local().clone();
    let unfolded = unfold_in(&bs, UnfoldOptions::new())?;
    let expected_flat_area = 40.0 * (60.0 + 20.0 + FRAC_PI_2 * (3.0 + 0.5 * 2.0));
    let flat_area = unfolded.flat.area()?;
    if (flat_area - expected_flat_area).abs() > 1e-2 {
        return Err(B123dError::invalid_geometry(format!(
            "L-bend unfold flat area mismatch: got {flat_area:.4}, expected {expected_flat_area:.4}"
        )));
    }
    let refolded = refold(&unfolded, params, RefoldOptions::new())?;
    let refold_area = refolded.area()?;
    let folded_area = folded_shell.area()?;
    if (refold_area - folded_area).abs() > 0.25 {
        return Err(B123dError::invalid_geometry(format!(
            "L-bend refold area mismatch: got {refold_area:.4}, original {folded_area:.4}"
        )));
    }

    Ok(BuiltScene {
        shape: folded_shell.into_shape(),
        note: format!("unfold={flat_area:.2}, refold={refold_area:.2}"),
        python_script: Some(
            r#"
with BuildSheet(thickness=2.0, bend_radius=3.0, k_factor=0.5) as bs:
    with BuildSketch():
        Rectangle(60, 40)
    flange(bs.edges().filter_by(Axis.Y).sort_by(Axis.X)[-1], length=20)
shape = bs.sheet
"#,
        ),
    })
}

fn scene_sheet_u_bend() -> Result<BuiltScene> {
    let params = SheetMetalParameters::new(1.5, Some(2.0), 0.5, SheetSurface::Inside)?;
    let mut bs = BuildSheet::new(params)?;
    bs.with_sketch(Mode::Add, |s| {
        s.add(Face::make_rect(80.0, 40.0, &Plane::xy())?)?;
        Ok(())
    })?;

    let side_edges: Vec<Edge> = bs
        .edges(Select::All)?
        .filter_by_axis(Axis::Y, 1.0)
        .into_vec();
    edge_flange_in(&mut bs, &side_edges, EdgeFlangeOptions::new(18.0))?;

    let folded_shell = bs.sheet_local().clone();
    let unfolded = unfold_in(&bs, UnfoldOptions::new())?;
    let expected_flat_area = 40.0 * (80.0 + 2.0 * (18.0 + FRAC_PI_2 * (2.0 + 0.5 * 1.5)));
    let flat_area = unfolded.flat.area()?;
    if (flat_area - expected_flat_area).abs() > 1e-2 {
        return Err(B123dError::invalid_geometry(format!(
            "U-bend unfold flat area mismatch: got {flat_area:.4}, expected {expected_flat_area:.4}"
        )));
    }
    let refolded = refold(&unfolded, params, RefoldOptions::new())?;
    let refold_area = refolded.area()?;
    let folded_area = folded_shell.area()?;
    if (refold_area - folded_area).abs() > 0.5 {
        return Err(B123dError::invalid_geometry(format!(
            "U-bend refold area mismatch: got {refold_area:.4}, original {folded_area:.4}"
        )));
    }

    Ok(BuiltScene {
        shape: folded_shell.into_shape(),
        note: format!("unfold={flat_area:.2}, refold={refold_area:.2}"),
        python_script: Some(
            r#"
with BuildSheet(thickness=1.5, bend_radius=2.0, k_factor=0.5) as bs:
    with BuildSketch():
        Rectangle(80, 40)
    flange(bs.edges().filter_by(Axis.Y), length=18)
shape = bs.sheet
"#,
        ),
    })
}

fn scene_sheet_z_bend() -> Result<BuiltScene> {
    let params = SheetMetalParameters::new(2.0, Some(2.0), 0.5, SheetSurface::Inside)?;
    let mut bs = BuildSheet::new(params)?;
    bs.with_sketch(Mode::Add, |s| {
        s.add(Face::make_rect(60.0, 40.0, &Plane::xy())?)?;
        Ok(())
    })?;

    let right_edge = bs
        .edges(Select::All)?
        .filter_by_axis(Axis::Y, 1.0)
        .sort_by_axis(Axis::X, false)
        .last()
        .cloned()
        .ok_or_else(|| B123dError::builder_state("missing +X edge for Z-bend"))?;
    edge_flange_in(&mut bs, &[right_edge], EdgeFlangeOptions::new(20.0))?;

    let top_edge = bs
        .edges(Select::All)?
        .filter_by_axis(Axis::Y, 1.0)
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .ok_or_else(|| B123dError::builder_state("missing +Z edge for Z-bend"))?;
    edge_flange_in(
        &mut bs,
        &[top_edge],
        EdgeFlangeOptions::new(15.0).with_angle(-90.0),
    )?;

    let folded_shell = bs.sheet_local().clone();
    let unfolded = unfold_in(&bs, UnfoldOptions::new())?;
    let flat_area = unfolded.flat.area()?;
    let expected_flat_area = 40.0 * (60.0 + 20.0 + 15.0 + 2.0 * FRAC_PI_2 * (2.0 + 0.5 * 2.0));
    if (flat_area - expected_flat_area).abs() > 0.5 {
        return Err(B123dError::invalid_geometry(format!(
            "Z-bend unfold flat area mismatch: got {flat_area:.4}, expected {expected_flat_area:.4}"
        )));
    }
    let refolded = refold(&unfolded, params, RefoldOptions::new())?;
    let refold_area = refolded.area()?;
    let folded_area = folded_shell.area()?;
    if (refold_area - folded_area).abs() > 1.0 {
        return Err(B123dError::invalid_geometry(format!(
            "Z-bend refold area mismatch: got {refold_area:.4}, original {folded_area:.4}"
        )));
    }

    Ok(BuiltScene {
        shape: folded_shell.into_shape(),
        note: format!("unfold={flat_area:.2}, refold={refold_area:.2}"),
        python_script: Some(
            r#"
with BuildSheet(thickness=2.0, bend_radius=2.0, k_factor=0.5) as bs:
    with BuildSketch():
        Rectangle(60, 40)
    flange(bs.edges().filter_by(Axis.Y).sort_by(Axis.X)[-1], length=20)
    flange(bs.edges().filter_by(Axis.Y).sort_by(Axis.Z)[-1], length=15, angle=-90)
shape = bs.sheet
"#,
        ),
    })
}

fn scene_step_roundtrip() -> Result<BuiltScene> {
    let base = Solid::make_box_centered(20.0, 15.0, 10.0)?;
    let hole = Solid::make_cylinder(3.0, 20.0, 360.0)?
        .as_shape()
        .translated((0.0, 0.0, -10.0))?;
    let original = base.as_shape().cut(&hole)?;

    let bytes = export_step_bytes(&original, &StepExportOptions::default())?;
    let imported = import_step_bytes(&bytes)?;
    Ok(BuiltScene {
        shape: imported,
        note: format!("{} bytes STEP AP214", bytes.len()),
        python_script: Some(
            r#"
import tempfile, pathlib
orig = Box(20, 15, 10) - Cylinder(3, 20)
with tempfile.TemporaryDirectory() as td:
    p = pathlib.Path(td) / "rt.step"
    export_step(orig, p)
    shape = import_step(p)
"#,
        ),
    })
}

fn scene_brep_roundtrip() -> Result<BuiltScene> {
    let base = Solid::make_box_centered(20.0, 15.0, 10.0)?;
    let vertical_edges = base
        .as_shape()
        .edges()
        .filter_by_axis(Axis::Z, 1.0)
        .into_vec();
    let filleted = base.fillet(2.0, &vertical_edges)?;

    let opts = BrepFormatOptions::default();
    let bytes = export_brep_bytes(filleted.as_shape(), &opts)?;
    let imported = import_brep_bytes(&bytes, opts.binary)?;
    Ok(BuiltScene {
        shape: imported,
        note: format!("{} bytes BREP", bytes.len()),
        python_script: Some(
            r#"
import tempfile, pathlib
b = Box(20, 15, 10)
orig = fillet(b.edges().filter_by(Axis.Z), 2)
with tempfile.TemporaryDirectory() as td:
    p = pathlib.Path(td) / "rt.brep"
    export_brep(orig, p)
    shape = import_brep(p)
"#,
        ),
    })
}

fn scene_threemf_roundtrip() -> Result<BuiltScene> {
    let solid = Solid::make_box_centered(20.0, 15.0, 10.0)?;
    let mut writer = Mesher::new(Unit::Mm)?;
    writer.add_shape(solid.as_shape(), &ThreeMfOptions::default())?;
    let bytes = writer.write_3mf_bytes()?;

    let mut reader = Mesher::new(Unit::Mm)?;
    let shapes = reader.read_3mf_bytes(&bytes)?;
    let shape = shapes
        .into_iter()
        .next()
        .ok_or_else(|| B123dError::invalid_geometry("3MF roundtrip returned 0 shapes"))?;
    Ok(BuiltScene {
        shape,
        note: format!("{} bytes 3MF", bytes.len()),
        python_script: None,
    })
}

fn scene_dxf_roundtrip() -> Result<BuiltScene> {
    let rect = Wire::make_rect(40.0, 25.0, Plane::xy())?;
    let mut exporter = ExportDXF::default_mm()?;
    exporter.add_shape(rect.as_shape(), "")?;
    let dxf_text = exporter.to_dxf_string()?;

    let imported = import_dxf_str(&dxf_text)?;
    let shapes = imported.into_vec();
    if shapes.is_empty() {
        return Err(B123dError::invalid_geometry(
            "DXF roundtrip returned 0 shapes",
        ));
    }
    let compound = Shape::make_compound_from_shapes(shapes)?;
    Ok(BuiltScene {
        shape: compound,
        note: format!("{} bytes DXF", dxf_text.len()),
        python_script: None,
    })
}

fn scene_svg_roundtrip() -> Result<BuiltScene> {
    let rect = Wire::make_rect(40.0, 25.0, Plane::xy())?;
    let mut exporter = ExportSVG::default_mm()?;
    exporter.add_shape(rect.as_shape(), "", false)?;
    let svg_text = exporter.to_svg_string()?;

    let imported = import_svg_str(&svg_text)?;
    let shapes = imported.into_vec();
    if shapes.is_empty() {
        return Err(B123dError::invalid_geometry(
            "SVG roundtrip returned 0 shapes",
        ));
    }
    let compound = Shape::make_compound_from_shapes(shapes)?;
    Ok(BuiltScene {
        shape: compound,
        note: format!("{} bytes SVG", svg_text.len()),
        python_script: None,
    })
}

fn scene_gordon_patch() -> Result<BuiltScene> {
    // 3x3 intersecting straight/spline grid spanning [0, 10] x [0, 10] on z = 0
    let u0 = Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0))?;
    let u1 = Edge::make_line((0.0, 5.0, 0.0), (10.0, 5.0, 0.0))?;
    let u2 = Edge::make_line((0.0, 10.0, 0.0), (10.0, 10.0, 0.0))?;

    let v0 = Edge::make_line((0.0, 0.0, 0.0), (0.0, 10.0, 0.0))?;
    let v1 = Edge::make_line((5.0, 0.0, 0.0), (5.0, 10.0, 0.0))?;
    let v2 = Edge::make_line((10.0, 0.0, 0.0), (10.0, 10.0, 0.0))?;

    let face = Face::make_gordon_surface(&[u0, u1, u2], &[v0, v1, v2], 3e-4)?;
    Ok(BuiltScene {
        shape: face.into_shape(),
        note: "3x3 Gordon transfinite B-spline patch".to_owned(),
        python_script: Some(
            r#"
u = [Edge.make_line((0, y, 0), (10, y, 0)) for y in (0, 5, 10)]
v = [Edge.make_line((x, 0, 0), (x, 10, 0)) for x in (0, 5, 10)]
shape = Face.make_gordon_surface(u, v)
"#,
        ),
    })
}

fn scene_wire_fillet() -> Result<BuiltScene> {
    let rect = Wire::make_rect(20.0, 10.0, Plane::xy())?;
    let verts = rect.as_shape().vertices().into_vec();
    let filleted_wire = fillet_wire_vertices(&rect, &verts, 2.0)?;
    let face = Face::make_from_wire(&filleted_wire, true)?;
    Ok(BuiltScene {
        shape: face.into_shape(),
        note: "20x10 wire filleted at 4 corners R2".to_owned(),
        python_script: Some(
            r#"
rect = Wire.make_rect(20, 10)
shape = Face(fillet(rect.vertices(), 2))
"#,
        ),
    })
}

fn scene_text_face() -> Result<BuiltScene> {
    let font_name = available_fonts()
        .into_iter()
        .find(|f| f.name.eq_ignore_ascii_case("Arial") || f.name.contains("Helvetica"))
        .or_else(|| available_fonts().into_iter().next())
        .map(|f| f.name)
        .unwrap_or_else(|| "Arial".to_owned());

    let sketch = BuildSketch::build(|s| {
        let mut t = TextObj::new("A", 12.0);
        t.font = font_name.clone();
        s.add_object(&t)?;
        Ok(())
    })?;

    let shape = sketch.into_shape();
    let faces = shape.faces();
    if faces.is_empty() {
        return Err(B123dError::invalid_geometry(
            "text_face produced 0 planar faces",
        ));
    }
    let area = shape.area();
    if area <= 1.0 {
        return Err(B123dError::invalid_geometry(format!(
            "text_face area too small: {area}"
        )));
    }
    let bb = shape.bounding_box()?;
    if bb.size().z.abs() > 1e-4 {
        return Err(B123dError::invalid_geometry(format!(
            "text_face not planar in Z: size.z={}",
            bb.size().z
        )));
    }

    Ok(BuiltScene {
        shape,
        note: format!("font='{font_name}', faces={}, area={area:.2}", faces.len()),
        python_script: None,
    })
}

fn scene_brep_from_stl() -> Result<BuiltScene> {
    let original = Solid::make_box_centered(30.0, 20.0, 10.0)?;
    let stl_bytes = export_stl_bytes(original.as_shape(), &StlExportOptions::default())?;

    let cfg = DetectPrimitivesConfig::default();
    let detected = detect_primitives_from_stl_bytes(&stl_bytes, &cfg)?;
    if detected.primitives.len() != 6 {
        return Err(B123dError::invalid_geometry(format!(
            "expected 6 planar primitives from box STL, detected {}",
            detected.primitives.len()
        )));
    }

    let reconstructed = solid_from_stl_bytes(&stl_bytes, &cfg)?;
    Ok(BuiltScene {
        shape: reconstructed,
        note: format!(
            "{} bytes STL -> {} analytic faces",
            stl_bytes.len(),
            detected.primitives.len()
        ),
        python_script: None,
    })
}
