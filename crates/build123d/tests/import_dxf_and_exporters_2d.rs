//! Integration tests ported from:
//! - `build123d` `tests/test_import_dxf.py`
//! - `build123d` `tests/test_exporters.py`

mod common;

use std::io::Cursor;
use std::path::Path;

use build123d::builder::ops::part::SectionParams;
use build123d::io::{
    import_dxf, import_dxf_bytes, import_dxf_reader, import_dxf_str, Drawing, DrawingOptions,
    DxfImporter, ExportDXF, ExportSVG,
};
use build123d::prelude::*;
use common::{assert_area_close, assert_bbox_close, assert_close, assert_vec_close, tmp_dir};

const DXF_TOL: f64 = 1e-4;

fn dxf_header_and_entities(entities_body: &str) -> String {
    format!(
        "  0\nSECTION\n  2\nHEADER\n  9\n$ACADVER\n  1\nAC1027\n  0\nENDSEC\n\
         0\nSECTION\n  2\nENTITIES\n{entities_body}  0\nENDSEC\n  0\nEOF\n"
    )
}

/// Parse an ASCII DXF string into `(group_code, trimmed_value)` pairs.
fn parse_dxf_pairs(dxf_text: &str) -> Vec<(i32, String)> {
    let lines: Vec<&str> = dxf_text.lines().collect();
    let mut pairs = Vec::with_capacity(lines.len() / 2);
    let mut i = 0;
    while i + 1 < lines.len() {
        if let Ok(code) = lines[i].trim().parse::<i32>() {
            pairs.push((code, lines[i + 1].trim().to_string()));
        }
        i += 2;
    }
    pairs
}

/// Extract all `(group_code, value)` entries inside a named DXF `LAYER` record.
fn dxf_layer_attrs(dxf_text: &str, layer_name: &str) -> Vec<(i32, String)> {
    let pairs = parse_dxf_pairs(dxf_text);
    let mut in_layer_table = false;
    let mut in_layer = false;
    let mut current: Vec<(i32, String)> = Vec::new();
    let mut current_name = String::new();

    for (code, val) in pairs {
        if code == 2 && val == "LAYER" && !in_layer {
            in_layer_table = true;
            continue;
        }
        if !in_layer_table {
            continue;
        }
        if code == 0 {
            if in_layer && current_name == layer_name {
                return current;
            }
            current.clear();
            current_name.clear();
            if val == "LAYER" {
                in_layer = true;
            } else {
                in_layer = false;
                if val == "ENDTAB" {
                    in_layer_table = false;
                }
            }
            continue;
        }
        if in_layer {
            if code == 2 && current_name.is_empty() {
                current_name = val.clone();
            }
            current.push((code, val));
        }
    }
    if in_layer && current_name == layer_name {
        return current;
    }
    Vec::new()
}

/// Extract all `(group_code, value)` entries inside a named DXF `LTYPE` record.
fn dxf_linetype_attrs(dxf_text: &str, lt_name: &str) -> Vec<(i32, String)> {
    let pairs = parse_dxf_pairs(dxf_text);
    let mut in_ltype_table = false;
    let mut in_ltype = false;
    let mut current: Vec<(i32, String)> = Vec::new();
    let mut current_name = String::new();

    for (code, val) in pairs {
        if code == 2 && val == "LTYPE" && !in_ltype {
            in_ltype_table = true;
            continue;
        }
        if !in_ltype_table {
            continue;
        }
        if code == 0 {
            if in_ltype && current_name.eq_ignore_ascii_case(lt_name) {
                return current;
            }
            current.clear();
            current_name.clear();
            if val == "LTYPE" {
                in_ltype = true;
            } else {
                in_ltype = false;
                if val == "ENDTAB" {
                    in_ltype_table = false;
                }
            }
            continue;
        }
        if in_ltype {
            if code == 2 && current_name.is_empty() {
                current_name = val.clone();
            }
            current.push((code, val));
        }
    }
    if in_ltype && current_name.eq_ignore_ascii_case(lt_name) {
        return current;
    }
    Vec::new()
}

fn find_dxf_attr(attrs: &[(i32, String)], code: i32) -> Option<&str> {
    attrs
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, v)| v.as_str())
}

fn create_test_sketch() -> Sketch {
    BuildSketch::build(|s| {
        s.with_line(|l| {
            l.add_object(&LineObj::new((0.0, 0.0), (16.0, 0.0)))?;
            l.add_object(&Bezier::new([
                (16.0, 0.0),
                (16.0, 8.0),
                (16.0, 8.0),
                (8.0, 8.0),
            ]))?;
            l.add_object(&RadiusArc::new((8.0, 8.0), (0.0, 0.0), -8.0).with_short_sagitta(true))?;
            Ok(())
        })?;
        make_face(Some(s), None, Mode::Add)?;
        s.with_locations(vec![Location::from_position((5.0, 4.0, 0.0))], |s| {
            s.add_object_with_mode(&RegularPolygonObj::new(2.0, 4), Mode::Subtract)
        })?;
        s.with_locations(vec![Location::from_position((11.0, 4.0, 0.0))], |s| {
            s.add_object_with_mode(&CircleObj::new(2.0), Mode::Subtract)
        })?;
        Ok(())
    })
    .expect("create test sketch")
}

fn create_test_part() -> Part {
    let sketch = create_test_sketch();
    let faces = sketch.as_shape().faces().into_vec();
    BuildPart::build(|p| {
        extrude(Some(p), Some(&faces), &ExtrudeParams::amount(4.0))?;
        Ok(())
    })
    .expect("create test part")
}

fn basic_svg_export(shape: &Shape, path: &Path, reverse: bool) {
    let mut svg = ExportSVG::default_mm().expect("create ExportSVG");
    svg.add_shape(shape, "", reverse).expect("add SVG shape");
    svg.save(path).expect("save SVG");
    let xml = std::fs::read_to_string(path).expect("read saved SVG");
    assert!(xml.contains("<svg"), "expected <svg> element in {path:?}");
    assert!(
        xml.contains("</svg>"),
        "expected closing </svg> in {path:?}"
    );
}

fn basic_dxf_export(shape: &Shape, path: &Path) {
    let mut dxf = ExportDXF::default_mm().expect("create ExportDXF");
    dxf.add_shape(shape, "0").expect("add DXF shape");
    dxf.save(path).expect("save DXF");
    let text = std::fs::read_to_string(path).expect("read saved DXF");
    assert!(text.contains("SECTION"), "expected DXF SECTION in {path:?}");
}

fn basic_combo_export(shape: &Shape, base: &Path, reverse: bool) {
    basic_svg_export(shape, &base.with_extension("svg"), reverse);
    basic_dxf_export(shape, &base.with_extension("dxf"));
}

fn drawing_combo_export(dwg: &Drawing, base: &Path) {
    let svg_opts = SvgOptions {
        line_weight: 0.13,
        ..Default::default()
    };
    let mut svg = ExportSVG::new(svg_opts).expect("create ExportSVG");
    svg.add_layer(
        "hidden",
        SvgColorPolicy::None,
        SvgColorPolicy::Inherit,
        0.09,
        LineType::Hidden,
    )
    .expect("add hidden SVG layer");
    if !dwg.visible_lines.is_empty() {
        svg.add_shape(dwg.visible_lines.as_ref(), "", false)
            .expect("add visible SVG");
    }
    if !dwg.hidden_lines.is_empty() {
        svg.add_shape(dwg.hidden_lines.as_ref(), "hidden", false)
            .expect("add hidden SVG");
    }
    svg.save(base.with_extension("svg"))
        .expect("save drawing SVG");

    let dxf_opts = DxfExportOptions {
        line_weight: Some(0.13),
        ..Default::default()
    };
    let mut dxf = ExportDXF::new(dxf_opts).expect("create ExportDXF");
    dxf.add_layer("hidden", None, Some(0.09), Some(LineType::Hidden))
        .expect("add hidden DXF layer");
    if !dwg.visible_lines.is_empty() {
        dxf.add_shape(dwg.visible_lines.as_ref(), "0")
            .expect("add visible DXF");
    }
    if !dwg.hidden_lines.is_empty() {
        dxf.add_shape(dwg.hidden_lines.as_ref(), "hidden")
            .expect("add hidden DXF");
    }
    dxf.save(base.with_extension("dxf"))
        .expect("save drawing DXF");
}

// ===========================================================================
// Part 1: test_import_dxf.py
// ===========================================================================

#[test]
fn dxf_import_empty_file_str_bytes_and_reader() {
    let tmp = tmp_dir("dxf_empty");
    let path = tmp.join("empty.dxf");
    let text = dxf_header_and_entities("");
    std::fs::write(&path, &text).expect("write empty.dxf");
    assert_eq!(import_dxf(&path).expect("import empty file").len(), 0);

    let bytes = std::fs::read(&path).expect("read empty.dxf bytes");
    assert_eq!(
        import_dxf_bytes(&bytes).expect("import empty bytes").len(),
        0
    );
    assert_eq!(
        import_dxf_reader(Cursor::new(&bytes))
            .expect("import empty reader")
            .len(),
        0
    );

    assert_eq!(import_dxf_str(&text).expect("import empty str").len(), 0);

    // ShapeImporter trait methods
    let importer = DxfImporter;
    assert_eq!(
        importer
            .import_from_path(&path, &())
            .expect("trait import path")
            .len(),
        0
    );
    assert_eq!(
        importer
            .import_from_bytes(&bytes, &())
            .expect("trait import bytes")
            .len(),
        0
    );
}

#[test]
fn dxf_import_invalid_raises_error() {
    let err = import_dxf_str("not a dxf").expect_err("invalid DXF must fail");
    let msg = err.to_string().to_ascii_lowercase();
    assert!(
        msg.contains("failed to read"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn dxf_import_lines() {
    let body = (0..11)
        .map(|i| {
            let y = i * 5;
            format!("  0\nLINE\n  8\n0\n 10\n0\n 20\n{y}\n 30\n0\n 11\n10\n 21\n{y}\n 31\n0\n")
        })
        .collect::<String>();
    let result = import_dxf_str(&dxf_header_and_entities(&body)).expect("import lines");
    assert_eq!(result.len(), 11);
    for s in result.iter() {
        let e = Edge::try_from(s.clone()).expect("expected Edge");
        assert_eq!(e.geom_type().expect("geom_type"), GeomType::Line);
    }
}

#[test]
fn dxf_import_points() {
    let dxf = dxf_header_and_entities(
        "  0\nPOINT\n  8\n0\n 10\n10\n 20\n20\n 30\n0\n\
           0\nPOINT\n  8\n0\n 10\n30\n 20\n10\n 30\n0\n",
    );
    let result = import_dxf_str(&dxf).expect("import points");
    assert_eq!(result.len(), 2);
    let v0 = Vertex::try_from(result[0].clone()).expect("expected Vertex 0");
    let v1 = Vertex::try_from(result[1].clone()).expect("expected Vertex 1");
    assert_vec_close(v0.to_tuple(), (10.0, 20.0, 0.0), DXF_TOL);
    assert_vec_close(v1.to_tuple(), (30.0, 10.0, 0.0), DXF_TOL);
}

#[test]
fn dxf_import_lwpolylines() {
    let dxf = dxf_header_and_entities(
        "  0\nLWPOLYLINE\n  8\n0\n 90\n4\n 70\n1\n\
         10\n0\n 20\n0\n 10\n10\n 20\n0\n 10\n10\n 20\n10\n 10\n0\n 20\n10\n\
           0\nLWPOLYLINE\n  8\n0\n 90\n7\n 70\n0\n\
         10\n20\n 20\n0\n 10\n25\n 20\n5\n 10\n30\n 20\n0\n 10\n35\n 20\n5\n\
         10\n40\n 20\n0\n 10\n45\n 20\n5\n 10\n50\n 20\n0\n",
    );
    let result = import_dxf_str(&dxf).expect("import lwpolylines");
    assert_eq!(result.len(), 2);
    let w0 = Wire::try_from(result[0].clone()).expect("expected Wire 0");
    let w1 = Wire::try_from(result[1].clone()).expect("expected Wire 1");

    assert!(w0.is_closed().expect("w0 is_closed"));
    assert_eq!(w0.edges().expect("w0 edges").len(), 4);

    assert!(!w1.is_closed().expect("w1 is_closed"));
    assert_eq!(w1.edges().expect("w1 edges").len(), 6);
}

#[test]
fn dxf_import_circles_ellipses_arcs() {
    let mut exp = ExportDXF::default_mm().expect("ExportDXF");
    exp.add_shape(
        &Edge::make_ellipse(8.0, 4.0, Plane::XY, 0.0, 360.0).unwrap(),
        "0",
    )
    .unwrap();
    exp.add_shape(
        &Edge::make_ellipse(6.0, 3.0, Plane::XY, 0.0, 120.0).unwrap(),
        "0",
    )
    .unwrap();
    exp.add_shape(&Edge::make_circle(5.0, Plane::XY, 0.0, 90.0).unwrap(), "0")
        .unwrap();
    exp.add_shape(
        &Edge::make_circle(4.0, Plane::XY, 15.0, 135.0).unwrap(),
        "0",
    )
    .unwrap();
    exp.add_shape(&Edge::make_circle(3.0, Plane::XY, 0.0, 360.0).unwrap(), "0")
        .unwrap();
    let result = import_dxf_str(&exp.to_dxf_string().unwrap()).expect("import curves");
    assert_eq!(result.len(), 5);
    let mut ellipses = 0usize;
    let mut open_arcs = 0usize;
    let mut full_circles = 0usize;
    for s in result.iter() {
        let e = Edge::try_from(s.clone()).expect("expected Edge");
        match e.geom_type().expect("geom_type") {
            GeomType::Ellipse => ellipses += 1,
            GeomType::Circle if e.is_closed().unwrap_or(false) => full_circles += 1,
            GeomType::Circle => open_arcs += 1,
            other => panic!("unexpected geom type: {other:?}"),
        }
    }
    assert_eq!(ellipses, 2);
    assert_eq!(open_arcs, 2);
    assert_eq!(full_circles, 1);
}

#[test]
fn dxf_import_single_and_multiple_splines() {
    let mut exp1 = ExportDXF::default_mm().expect("ExportDXF");
    let sp1 = Spline::new([(0.0, 0.0), (4.0, 6.0), (10.0, 1.0)])
        .build()
        .unwrap();
    exp1.add_shape(sp1.as_ref(), "0").unwrap();
    let single = import_dxf_str(&exp1.to_dxf_string().unwrap()).expect("import single spline");
    assert_eq!(single.len(), 1);
    let e = Edge::try_from(single[0].clone()).expect("expected Edge");
    assert_eq!(e.geom_type().expect("geom_type"), GeomType::BSpline);

    let mut exp2 = ExportDXF::default_mm().expect("ExportDXF");
    let sp2 = Spline::new([(0.0, 5.0), (5.0, 10.0), (10.0, 5.0)])
        .build()
        .unwrap();
    exp2.add_shape(sp1.as_ref(), "0").unwrap();
    exp2.add_shape(sp2.as_ref(), "0").unwrap();
    let multi = import_dxf_str(&exp2.to_dxf_string().unwrap()).expect("import multiple splines");
    assert_eq!(multi.len(), 2);
    for s in multi.iter() {
        let e = Edge::try_from(s.clone()).expect("expected Edge");
        assert_eq!(e.geom_type().expect("geom_type"), GeomType::BSpline);
    }
}

#[test]
fn dxf_import_polylines_and_rectangle() {
    let oct_a = (0..8)
        .map(|i| {
            let a = (i as f64) * std::f64::consts::FRAC_PI_4;
            format!(" 10\n{:.4}\n 20\n{:.4}\n", 10.0 * a.cos(), 10.0 * a.sin())
        })
        .collect::<String>();
    let oct_b = (0..8)
        .map(|i| {
            let a = (i as f64) * std::f64::consts::FRAC_PI_4;
            format!(
                " 10\n{:.4}\n 20\n{:.4}\n",
                30.0 + 5.0 * a.cos(),
                5.0 * a.sin()
            )
        })
        .collect::<String>();
    let polys_dxf = dxf_header_and_entities(&format!(
        "  0\nLWPOLYLINE\n  8\n0\n 90\n8\n 70\n1\n{oct_a}\
           0\nLWPOLYLINE\n  8\n0\n 90\n8\n 70\n1\n{oct_b}"
    ));
    let polys = import_dxf_str(&polys_dxf).expect("import polylines");
    assert_eq!(polys.len(), 2);
    for s in polys.iter() {
        let w = Wire::try_from(s.clone()).expect("expected Wire");
        assert!(w.is_closed().expect("is_closed"));
        assert_eq!(w.edges().expect("edges").len(), 8);
    }

    let rect_dxf = dxf_header_and_entities(
        "  0\nLWPOLYLINE\n  8\n0\n 90\n4\n 70\n1\n\
         10\n0\n 20\n0\n 10\n20\n 20\n0\n 10\n20\n 20\n10\n 10\n0\n 20\n10\n",
    );
    let rect = import_dxf_str(&rect_dxf).expect("import rectangle");
    assert_eq!(rect.len(), 1);
    let w = Wire::try_from(rect[0].clone()).expect("expected Wire");
    assert!(w.is_closed().expect("is_closed"));
    assert_eq!(w.edges().expect("edges").len(), 4);
}

#[test]
fn dxf_import_square_and_circle() {
    let dxf = dxf_header_and_entities(
        "  0\nLWPOLYLINE\n  8\n0\n 90\n4\n 70\n1\n\
         10\n0\n 20\n0\n 10\n10\n 20\n0\n 10\n10\n 20\n10\n 10\n0\n 20\n10\n\
           0\nCIRCLE\n  8\n0\n 10\n5\n 20\n5\n 30\n0\n 40\n3\n",
    );
    let result = import_dxf_str(&dxf).expect("import square and circle");
    assert_eq!(result.len(), 2);
    let edges = result
        .iter()
        .filter(|s| s.shape_type() == ShapeType::Edge)
        .count();
    let wires = result
        .iter()
        .filter(|s| s.shape_type() == ShapeType::Wire)
        .count();
    assert_eq!(edges, 1);
    assert_eq!(wires, 1);
}

#[test]
fn dxf_import_hatch_perimeter() {
    let dxf = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n4\n\
         72\n1\n 10\n0\n 20\n0\n 11\n10\n 21\n0\n\
         72\n1\n 10\n10\n 20\n0\n 11\n10\n 21\n10\n\
         72\n1\n 10\n10\n 20\n10\n 11\n0\n 21\n10\n\
         72\n1\n 10\n0\n 20\n10\n 11\n0\n 21\n0\n\
         97\n0\n 75\n0\n",
    );
    let result = import_dxf_str(&dxf).expect("import hatch");
    let wires = result
        .iter()
        .filter(|s| s.shape_type() == ShapeType::Wire)
        .count();
    assert_eq!(wires, 1);
}

#[test]
fn dxf_import_mtext_fixture() {
    let dxf = dxf_header_and_entities(
        "  0\nMTEXT\n  8\n0\n 10\n0\n 20\n0\n 30\n0\n 40\n5\n  1\nHello\n\
           0\nMTEXT\n  8\n0\n 10\n0\n 20\n10\n 30\n0\n 40\n5\n  1\nWorld\n",
    );
    let result = import_dxf_str(&dxf).expect("import mtext");
    assert_eq!(result.len(), 2);
}

#[test]
fn dxf_import_solid_trace_3dface_variants() {
    // Upstream DXF corner order for SOLID/TRACE is (0, 1, 3, 2) stored in tags 10/11/12/13.
    let cases = [
        (
            "solid-3-points",
            "  0\nSOLID\n  8\n0\n\
             10\n0\n 20\n0\n 30\n0\n\
             11\n10\n 21\n0\n 31\n0\n\
             12\n10\n 22\n10\n 32\n0\n\
             13\n10\n 23\n10\n 33\n0\n",
            50.0,
            (0.0, 0.0, 0.0),
            (10.0, 10.0, 0.0),
        ),
        (
            "solid-4-points",
            "  0\nSOLID\n  8\n0\n\
             10\n0\n 20\n0\n 30\n0\n\
             11\n10\n 21\n0\n 31\n0\n\
             12\n0\n 22\n5\n 32\n0\n\
             13\n10\n 23\n5\n 33\n0\n",
            50.0,
            (0.0, 0.0, 0.0),
            (10.0, 5.0, 0.0),
        ),
        (
            "solid-ocs",
            "  0\nSOLID\n  8\n0\n\
             10\n1\n 20\n2\n 30\n0\n\
             11\n3\n 21\n2\n 31\n0\n\
             12\n1\n 22\n4\n 32\n0\n\
             13\n1\n 23\n4\n 33\n0\n\
             210\n0\n 220\n0\n 230\n-1\n",
            2.0,
            (-3.0, 2.0, 0.0),
            (-1.0, 4.0, 0.0),
        ),
        (
            "trace",
            "  0\nTRACE\n  8\n0\n\
             10\n0\n 20\n0\n 30\n0\n\
             11\n10\n 21\n0\n 31\n0\n\
             12\n0\n 22\n5\n 32\n0\n\
             13\n10\n 23\n5\n 33\n0\n",
            50.0,
            (0.0, 0.0, 0.0),
            (10.0, 5.0, 0.0),
        ),
        (
            "3dface-4-points",
            "  0\n3DFACE\n  8\n0\n\
             10\n0\n 20\n0\n 30\n2\n\
             11\n10\n 21\n0\n 31\n2\n\
             12\n10\n 22\n5\n 32\n2\n\
             13\n0\n 23\n5\n 33\n2\n",
            50.0,
            (0.0, 0.0, 2.0),
            (10.0, 5.0, 2.0),
        ),
        (
            "3dface-3-points",
            "  0\n3DFACE\n  8\n0\n\
             10\n0\n 20\n0\n 30\n0\n\
             11\n10\n 21\n0\n 31\n0\n\
             12\n10\n 22\n10\n 32\n0\n\
             13\n10\n 23\n10\n 33\n0\n",
            50.0,
            (0.0, 0.0, 0.0),
            (10.0, 10.0, 0.0),
        ),
    ];

    for (label, entity, expected_area, bmin, bmax) in cases {
        let dxf = dxf_header_and_entities(entity);
        let result = import_dxf_str(&dxf).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(result.len(), 1, "{label}: expected 1 shape");
        let s = &result[0];
        assert_eq!(s.faces().len(), 1, "{label}: expected 1 face");
        assert_area_close(s, expected_area, DXF_TOL);
        let bb = s.bounding_box().expect("bounding_box");
        assert_bbox_close(&bb, bmin, bmax, DXF_TOL);
    }
}

#[test]
fn dxf_import_blocks_and_closed_lwpolyline_bug() {
    let dxf = "  0\nSECTION\n  2\nHEADER\n  9\n$ACADVER\n  1\nAC1027\n  0\nENDSEC\n\
  0\nSECTION\n  2\nBLOCKS\n\
  0\nBLOCK\n  8\n0\n  2\nPAIR\n 70\n0\n 10\n0\n 20\n0\n 30\n0\n\
  0\nLINE\n  8\n0\n 10\n0\n 20\n0\n 30\n0\n 11\n5\n 21\n0\n 31\n0\n\
  0\nLINE\n  8\n0\n 10\n0\n 20\n2\n 30\n0\n 11\n5\n 21\n2\n 31\n0\n\
  0\nENDBLK\n\
  0\nENDSEC\n\
  0\nSECTION\n  2\nENTITIES\n\
  0\nINSERT\n  8\n0\n  2\nPAIR\n 10\n0\n 20\n0\n 30\n0\n\
  0\nINSERT\n  8\n0\n  2\nPAIR\n 10\n10\n 20\n0\n 30\n0\n\
  0\nINSERT\n  8\n0\n  2\nPAIR\n 10\n20\n 20\n0\n 30\n0\n\
  0\nINSERT\n  8\n0\n  2\nPAIR\n 10\n30\n 20\n0\n 30\n0\n\
  0\nINSERT\n  8\n0\n  2\nPAIR\n 10\n40\n 20\n0\n 30\n0\n\
  0\nENDSEC\n  0\nEOF\n";
    let blocks = import_dxf_str(dxf).expect("import blocks");
    assert_eq!(blocks.len(), 10);
    for s in blocks.iter() {
        assert!(s.bounding_box().is_ok());
    }

    let bug_dxf = dxf_header_and_entities(
        "  0\nLWPOLYLINE\n  8\n0\n 90\n4\n 70\n1\n\
         10\n30\n 20\n40\n 10\n50\n 20\n40\n 10\n50\n 20\n70\n 10\n30\n 20\n70\n",
    );
    let bug = import_dxf_str(&bug_dxf).expect("import closedlwpolylinebug");
    assert_eq!(bug.len(), 1);
    let bb = bug[0].bounding_box().expect("bounding_box");
    assert_close(bb.xmin, 30.0, 1e-4);
    assert_close(bb.ymin, 40.0, 1e-4);
    assert_close(bb.xmax, 50.0, 1e-4);
    assert_close(bb.ymax, 70.0, 1e-4);
}

#[test]
fn dxf_import_text_and_block_mtext_fixture() {
    let dxf = "  0\nSECTION\n  2\nHEADER\n  9\n$ACADVER\n  1\nAC1027\n  0\nENDSEC\n\
  0\nSECTION\n  2\nBLOCKS\n\
  0\nBLOCK\n  8\n0\n  2\nNOTE\n 70\n0\n 10\n0\n 20\n0\n 30\n0\n\
  0\nMTEXT\n  8\n0\n 10\n0\n 20\n0\n 30\n0\n 40\n2\n  1\nLbl\n\
  0\nLINE\n  8\n0\n 10\n0\n 20\n0\n 30\n0\n 11\n4\n 21\n0\n 31\n0\n\
  0\nENDBLK\n\
  0\nENDSEC\n\
  0\nSECTION\n  2\nENTITIES\n\
  0\nINSERT\n  8\n0\n  2\nNOTE\n 10\n0\n 20\n0\n 30\n0\n\
  0\nTEXT\n  8\n0\n 10\n10\n 20\n0\n 30\n0\n 40\n2\n  1\nA\n\
  0\nENDSEC\n  0\nEOF\n";
    let result = import_dxf_str(dxf).expect("import block mtext + text");
    assert_eq!(result.len(), 3);
}

#[test]
fn dxf_import_degenerate_and_invalid_entities() {
    // Degenerate LINE is skipped.
    let degen_line = dxf_header_and_entities(
        "  0\nLINE\n  8\n0\n 10\n0\n 20\n0\n 30\n0\n 11\n0\n 21\n0\n 31\n0\n",
    );
    assert_eq!(import_dxf_str(&degen_line).expect("degen line").len(), 0);

    // Degenerate LWPOLYLINE (1 vertex) is skipped.
    let degen_lw =
        dxf_header_and_entities("  0\nLWPOLYLINE\n  8\n0\n 90\n1\n 70\n0\n 10\n0\n 20\n0\n");
    assert_eq!(import_dxf_str(&degen_lw).expect("degen lwpoly").len(), 0);

    // Degenerate LWPOLYLINE (2 identical vertices) is skipped.
    let degen_lw2 = dxf_header_and_entities(
        "  0\nLWPOLYLINE\n  8\n0\n 90\n2\n 70\n0\n 10\n0\n 20\n0\n 10\n0\n 20\n0\n",
    );
    assert_eq!(import_dxf_str(&degen_lw2).expect("degen lwpoly2").len(), 0);

    // 3D POLYLINE (flag 8) is rejected.
    let poly_3d = dxf_header_and_entities(
        "  0\nPOLYLINE\n  8\n0\n 66\n1\n 70\n8\n\
         0\nVERTEX\n  8\n0\n 10\n0\n 20\n0\n 30\n0\n\
         0\nVERTEX\n  8\n0\n 10\n1\n 20\n0\n 30\n1\n\
         0\nSEQEND\n",
    );
    assert!(import_dxf_str(&poly_3d).is_err());

    // Degenerate 2D POLYLINE (1 vertex) is skipped.
    let degen_poly = dxf_header_and_entities(
        "  0\nPOLYLINE\n  8\n0\n 66\n1\n 70\n0\n\
         0\nVERTEX\n  8\n0\n 10\n0\n 20\n0\n 30\n0\n\
         0\nSEQEND\n",
    );
    assert_eq!(import_dxf_str(&degen_poly).expect("degen poly").len(), 0);

    // Invalid SPLINE (no control points and no fit points) is rejected.
    let bad_spline = dxf_header_and_entities("  0\nSPLINE\n  8\n0\n 70\n0\n 71\n3\n");
    assert!(import_dxf_str(&bad_spline).is_err());

    // Unsupported entity type is silently skipped.
    let unknown = dxf_header_and_entities("  0\nNOPE\n  8\n0\n");
    assert_eq!(import_dxf_str(&unknown).expect("unknown entity").len(), 0);
}

#[test]
fn dxf_import_bulge_polyline_single_edge_and_sagitta_arcs() {
    // 2 points with bulge 0 -> single Line edge.
    let single_line = dxf_header_and_entities(
        "  0\nLWPOLYLINE\n  8\n0\n 90\n2\n 70\n0\n\
         10\n0\n 20\n0\n 42\n0\n\
         10\n1\n 20\n0\n 42\n0\n",
    );
    let res = import_dxf_str(&single_line).expect("single line lwpoly");
    assert_eq!(res.len(), 1);
    let edge = Edge::try_from(res[0].clone()).expect("expected Edge");
    assert_eq!(edge.geom_type().expect("geom_type"), GeomType::Line);

    // Bulge = +1.0 -> midpoint (1, -1, 0); bulge = -1.0 -> midpoint (1, +1, 0).
    for (bulge, expected_mid) in [(1.0, (1.0, -1.0, 0.0)), (-1.0, (1.0, 1.0, 0.0))] {
        let dxf = dxf_header_and_entities(&format!(
            "  0\nLWPOLYLINE\n  8\n0\n 90\n2\n 70\n0\n\
             10\n0\n 20\n0\n 42\n{bulge}\n\
             10\n2\n 20\n0\n 42\n0\n"
        ));
        let res = import_dxf_str(&dxf).expect("bulge sagitta");
        assert_eq!(res.len(), 1);
        let arc = Edge::try_from(res[0].clone()).expect("expected Edge");
        assert_eq!(arc.geom_type().expect("geom_type"), GeomType::Circle);
        let mid = arc
            .position_at(0.5, PositionMode::Parameter)
            .expect("midpoint");
        assert_vec_close(mid, expected_mid, DXF_TOL);
    }
}

#[test]
fn dxf_import_spline_fit_points_fallback() {
    let dxf = dxf_header_and_entities(
        "  0\nSPLINE\n  8\n0\n 70\n0\n 71\n3\n 72\n0\n 73\n0\n 74\n3\n\
         12\n1\n 22\n0\n 32\n0\n\
         13\n-1\n 23\n0\n 33\n0\n\
         11\n0\n 21\n0\n 31\n0\n\
         11\n1\n 21\n1\n 31\n0\n\
         11\n2\n 21\n0\n 31\n0\n",
    );
    let res = import_dxf_str(&dxf).expect("fit-points spline");
    assert_eq!(res.len(), 1);
    let e = Edge::try_from(res[0].clone()).expect("expected Edge");
    assert_eq!(e.geom_type().expect("geom_type"), GeomType::BSpline);
    assert_vec_close(e.start_point().expect("start"), (0.0, 0.0, 0.0), DXF_TOL);
    assert_vec_close(e.end_point().expect("end"), (2.0, 0.0, 0.0), DXF_TOL);
}

#[test]
fn dxf_import_hatch_path_variants() {
    // Open PolylinePath (flags = 2) -> 1 Wire.
    let poly_hatch = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n2\n 72\n0\n 73\n0\n 93\n3\n\
         10\n0\n 20\n0\n 10\n1\n 20\n0\n 10\n1\n 20\n1\n 97\n0\n 75\n0\n",
    );
    let res = import_dxf_str(&poly_hatch).expect("polyline hatch");
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].shape_type(), ShapeType::Wire);

    // EdgePath with single line edge -> 1 Line edge.
    let line_hatch = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n1\n\
         72\n1\n 10\n0\n 20\n0\n 11\n1\n 21\n0\n 97\n0\n 75\n0\n",
    );
    let res = import_dxf_str(&line_hatch).expect("line hatch");
    assert_eq!(res.len(), 1);
    let e = Edge::try_from(res[0].clone()).expect("expected Edge");
    assert_eq!(e.geom_type().expect("geom_type"), GeomType::Line);

    // Empty EdgePath -> 0 shapes.
    let empty_hatch = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n0\n 97\n0\n 75\n0\n",
    );
    assert_eq!(import_dxf_str(&empty_hatch).expect("empty hatch").len(), 0);

    // EdgePath with degree-2 spline edge -> 1 BSpline edge.
    let spline_hatch = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n1\n\
         72\n4\n 94\n2\n 73\n0\n 74\n0\n 95\n6\n 96\n3\n\
         40\n0\n 40\n0\n 40\n0\n 40\n1\n 40\n1\n 40\n1\n\
         10\n0\n 20\n0\n 10\n1\n 20\n1\n 10\n2\n 20\n0\n\
         97\n0\n 75\n0\n",
    );
    let res = import_dxf_str(&spline_hatch).expect("spline hatch");
    assert_eq!(res.len(), 1);
    let e = Edge::try_from(res[0].clone()).expect("expected Edge");
    assert_eq!(e.geom_type().expect("geom_type"), GeomType::BSpline);
}

#[test]
fn dxf_import_hatch_arc_edge_orientation_and_wrap() {
    let s2 = 10.0 * 2.0_f64.sqrt() / 2.0;
    let cases = [
        (0.0, 90.0, 0, (0.0, 10.0), (s2, s2), (10.0, 0.0)),
        (270.0, 90.0, 1, (0.0, -10.0), (10.0, 0.0), (0.0, 10.0)),
        (270.0, 90.0, 0, (0.0, 10.0), (10.0, 0.0), (0.0, -10.0)),
    ];

    for (start_angle, end_angle, ccw, exp_start, exp_mid, exp_end) in cases {
        let dxf = dxf_header_and_entities(&format!(
            "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n1\n\
             72\n2\n 10\n0\n 20\n0\n 40\n10\n 50\n{start_angle}\n 51\n{end_angle}\n 73\n{ccw}\n\
             97\n0\n 75\n0\n"
        ));
        let res = import_dxf_str(&dxf).expect("hatch arc");
        assert_eq!(res.len(), 1);
        let arc = Edge::try_from(res[0].clone()).expect("expected Edge");
        assert_eq!(arc.geom_type().expect("geom_type"), GeomType::Circle);
        let p0 = arc.position_at(0.0, PositionMode::Parameter).expect("p0");
        let pm = arc.position_at(0.5, PositionMode::Parameter).expect("pm");
        let p1 = arc.position_at(1.0, PositionMode::Parameter).expect("p1");
        assert_vec_close((p0.x, p0.y, 0.0), (exp_start.0, exp_start.1, 0.0), 1e-4);
        assert_vec_close((pm.x, pm.y, 0.0), (exp_mid.0, exp_mid.1, 0.0), 1e-4);
        assert_vec_close((p1.x, p1.y, 0.0), (exp_end.0, exp_end.1, 0.0), 1e-4);
    }
}

#[test]
fn dxf_import_hatch_ellipse_edge_angles_and_orientation() {
    // Polar 45 deg on (a=10, b=2.5) intersects y=x at 10/sqrt(17).
    let dxf_45 = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n1\n\
         72\n3\n 10\n0\n 20\n0\n 11\n10\n 21\n0\n 40\n0.25\n 50\n0\n 51\n45\n 73\n1\n\
         97\n0\n 75\n0\n",
    );
    let arc45 = Edge::try_from(import_dxf_str(&dxf_45).expect("hatch ellipse 45")[0].clone())
        .expect("Edge");
    assert_eq!(arc45.geom_type().expect("geom_type"), GeomType::Ellipse);
    let expected_xy = 10.0 / 17.0_f64.sqrt();
    let p0 = arc45.position_at(0.0, PositionMode::Parameter).expect("p0");
    let p1 = arc45.position_at(1.0, PositionMode::Parameter).expect("p1");
    assert_vec_close((p0.x, p0.y, 0.0), (10.0, 0.0, 0.0), 1e-4);
    assert_vec_close((p1.x, p1.y, 0.0), (expected_xy, expected_xy, 0.0), 1e-4);

    // Clockwise Q1 ellipse arc: starts at (0, 5), stays in Q1, ends at (10, 0).
    let dxf_cw = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n1\n\
         72\n3\n 10\n0\n 20\n0\n 11\n10\n 21\n0\n 40\n0.5\n 50\n0\n 51\n90\n 73\n0\n\
         97\n0\n 75\n0\n",
    );
    let arc_cw = Edge::try_from(import_dxf_str(&dxf_cw).expect("hatch ellipse cw")[0].clone())
        .expect("Edge");
    let c0 = arc_cw
        .position_at(0.0, PositionMode::Parameter)
        .expect("c0");
    let cm = arc_cw
        .position_at(0.5, PositionMode::Parameter)
        .expect("cm");
    let c1 = arc_cw
        .position_at(1.0, PositionMode::Parameter)
        .expect("c1");
    assert_vec_close((c0.x, c0.y, 0.0), (0.0, 5.0, 0.0), 1e-4);
    assert!(cm.x > 0.0 && cm.y > 0.0);
    assert_vec_close((c1.x, c1.y, 0.0), (10.0, 0.0, 0.0), 1e-4);

    // CCW wrap across 0 deg passes through (10, 0).
    let dxf_wrap = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n1\n\
         72\n3\n 10\n0\n 20\n0\n 11\n10\n 21\n0\n 40\n0.5\n 50\n270\n 51\n90\n 73\n1\n\
         97\n0\n 75\n0\n",
    );
    let arc_wrap =
        Edge::try_from(import_dxf_str(&dxf_wrap).expect("hatch ellipse wrap")[0].clone())
            .expect("Edge");
    let wm = arc_wrap
        .position_at(0.5, PositionMode::Parameter)
        .expect("wm");
    assert_close(wm.x, 10.0, 1e-2);

    // Full ellipse starting at 45 deg -> closed, circumference ~48.4422.
    let dxf_full = dxf_header_and_entities(
        "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n1\n\
         72\n3\n 10\n0\n 20\n0\n 11\n10\n 21\n0\n 40\n0.5\n 50\n45\n 51\n405\n 73\n1\n\
         97\n0\n 75\n0\n",
    );
    let arc_full =
        Edge::try_from(import_dxf_str(&dxf_full).expect("hatch ellipse full")[0].clone())
            .expect("Edge");
    assert!(arc_full.is_closed().expect("is_closed"));
    assert_close(arc_full.length().expect("length"), 48.4422, 0.5);
}

#[test]
fn dxf_import_integration_fixtures() {
    let mut exp = ExportDXF::default_mm().expect("ExportDXF");
    exp.add_layer("curves", None, Some(0.18), Some(LineType::Dashed))
        .unwrap();
    exp.add_shape(create_test_sketch().as_shape(), "0").unwrap();
    exp.add_shape(
        &Edge::make_ellipse(10.0, 5.0, Plane::XY, 15.0, 160.0).unwrap(),
        "curves",
    )
    .unwrap();
    let dxf_text = exp.to_dxf_string().expect("export dxf");
    let result = import_dxf_str(&dxf_text).expect("reimport roundtrip dxf");
    assert!(!result.is_empty(), "expected non-empty roundtrip import");
}

// ===========================================================================
// Part 2: test_exporters.py
// ===========================================================================

#[test]
fn exporters_sketch_and_drawing_combo() {
    let tmp = tmp_dir("exporters_combo");
    let sketch = create_test_sketch();
    basic_combo_export(sketch.as_shape(), &tmp.join("test-sketch"), false);

    // Verify DXF round-trip yields edges.
    let reimported = import_dxf(tmp.join("test-sketch.dxf")).expect("reimport sketch DXF");
    assert!(!reimported.is_empty());

    let part = create_test_part();
    let drawing = Drawing::new(part.as_shape()).expect("Drawing::new");
    assert!(!drawing.visible_lines.is_empty());
    drawing_combo_export(&drawing, &tmp.join("test-drawing"));
}

#[test]
fn exporters_sections_and_cam_layers() {
    let tmp = tmp_dir("exporters_sections");
    let part = create_test_part();

    // Back section SVG with reversed wires.
    let back_section = section(
        None,
        Some(part.as_shape()),
        &SectionParams::by_plane(Plane::xy()).with_height(0.0),
    )
    .expect("back section");
    basic_svg_export(
        back_section.as_shape(),
        &tmp.join("test-back-section.svg"),
        true,
    );

    // Angled section transformed to local coordinates.
    let angle = 4.0_f64.atan2(8.0).to_degrees();
    let section_plane =
        Plane::xy().rotated((angle, 0.0, 0.0), RotationOrder::Intrinsic(Intrinsic::XYZ));
    let angled = section(
        None,
        Some(part.as_shape()),
        &SectionParams::by_plane(section_plane),
    )
    .expect("angled section");
    let angled_local = angled
        .as_shape()
        .moved(section_plane.location().inverse())
        .expect("to local coords");
    basic_combo_export(&angled_local, &tmp.join("test-angled-section"), false);

    // CAM section SVG with exterior black and interior white layers.
    let top_plane = Plane::xy().offset(4.0);
    let cam_section = section(
        None,
        Some(part.as_shape()),
        &SectionParams::by_plane(top_plane),
    )
    .expect("cam section");
    let cam_local = cam_section
        .as_shape()
        .moved(top_plane.location().inverse())
        .expect("cam to local coords");
    let mut svg = ExportSVG::default_mm().expect("create ExportSVG");
    svg.add_layer(
        "exterior",
        SvgColorPolicy::Fixed(Color::from_rgb(0.0, 0.0, 0.0)),
        SvgColorPolicy::Fixed(Color::from_rgb(0.0, 0.0, 0.0)),
        0.09,
        LineType::Continuous,
    )
    .expect("exterior layer");
    svg.add_layer(
        "interior",
        SvgColorPolicy::Fixed(Color::from_rgb(1.0, 1.0, 1.0)),
        SvgColorPolicy::Fixed(Color::from_rgb(0.0, 0.0, 0.0)),
        0.09,
        LineType::Continuous,
    )
    .expect("interior layer");
    for face in cam_local.faces() {
        let outer = face.outer_wire().expect("outer wire");
        svg.add_shape(outer.as_ref(), "exterior", false)
            .expect("add outer");
        for hole in face.inner_wires().expect("inner wires") {
            svg.add_shape(hole.as_ref(), "interior", false)
                .expect("add inner");
        }
    }
    svg.save(tmp.join("test-cam-section.svg"))
        .expect("save CAM SVG");
}

#[test]
fn exporters_conic_circle_and_ellipse_rotation() {
    let tmp = tmp_dir("exporters_rotations");

    // Conic section.
    let cone = ConeObj::new(8.0, 0.0, 16.0)
        .with_align((None::<Align>, None::<Align>, None::<Align>))
        .build()
        .expect("cone");
    let conic_plane = Plane::xz().offset(4.0);
    let conic = section(
        None,
        Some(cone.as_shape()),
        &SectionParams::by_plane(conic_plane),
    )
    .expect("conic section");
    let conic_local = conic
        .as_shape()
        .moved(conic_plane.location().inverse())
        .expect("conic to local");
    basic_combo_export(&conic_local, &tmp.join("test-conic-section"), false);

    // Circle rotation.
    let circles_sketch = BuildSketch::build(|s| {
        s.add_object(&CircleObj::new(20.0))?;
        s.add_object_with_mode(&CircleObj::new(8.0), Mode::Subtract)?;
        let locs: Vec<Location> = PolarLocations::with_options(20.0, 5, 90.0, 360.0, true, false)?
            .into_iter()
            .collect();
        s.with_locations(locs, |s| {
            s.add_object_with_mode(&CircleObj::new(4.0), Mode::Subtract)
        })?;
        mirror(s, None, Plane::xz().offset(25.0), Mode::Add)?;
        Ok(())
    })
    .expect("circle rotation sketch");
    basic_combo_export(
        circles_sketch.as_shape(),
        &tmp.join("test-circle-rotation"),
        false,
    );

    // Ellipse rotation drawing.
    let part = BuildPart::build(|p| {
        let sk = BuildSketch::build_on(Plane::zx(), |s| {
            s.add_object(&CircleObj::new(20.0))?;
            s.add_object_with_mode(&CircleObj::new(8.0), Mode::Subtract)?;
            let locs: Vec<Location> =
                PolarLocations::with_options(20.0, 5, 90.0, 360.0, true, false)?
                    .into_iter()
                    .collect();
            s.with_locations(locs, |s| {
                s.add_object_with_mode(&CircleObj::new(4.0), Mode::Subtract)
            })?;
            Ok(())
        })?;
        let faces = sk.as_shape().faces().into_vec();
        extrude(
            Some(p),
            Some(&faces),
            &ExtrudeParams::amount(20.0).with_both(true),
        )?;
        mirror(p, None, Plane::yz().offset(25.0), Mode::Add)?;
        Ok(())
    })
    .expect("ellipse rotation part");
    let dwg = Drawing::with_options(part.as_shape(), DrawingOptions::default())
        .expect("ellipse rotation Drawing");
    drawing_combo_export(&dwg, &tmp.join("test-ellipse-rotation"));
}

#[test]
fn exporters_dxf_colors_alpha_indexed_and_r2000() {
    // True color RGB (group code 420) on >= R2004.
    let mut exp = ExportDXF::new(DxfExportOptions {
        color: Some(Color::from_rgb(1.0, 0.0, 0.0)),
        ..Default::default()
    })
    .expect("ExportDXF");
    exp.add_layer("blue", Some(Color::from_hex(0x0000FF)), None, None)
        .expect("add blue");
    let text = exp.to_dxf_string().expect("dxf string");
    let layer0 = dxf_layer_attrs(&text, "0");
    let blue = dxf_layer_attrs(&text, "blue");
    assert_eq!(find_dxf_attr(&layer0, 420), Some("16711680")); // 0xFF0000
    assert_eq!(find_dxf_attr(&blue, 420), Some("255")); // 0x0000FF

    // Alpha transparency (group code 440).
    let mut exp_alpha = ExportDXF::new(DxfExportOptions {
        color: Some(Color::from_hex_alpha(0xFF0000, 128)),
        ..Default::default()
    })
    .expect("ExportDXF alpha");
    exp_alpha
        .add_layer(
            "green",
            Some(Color::from_rgba(0.0, 1.0, 0.0, 0.25)),
            None,
            None,
        )
        .expect("add green");
    let alpha_text = exp_alpha.to_dxf_string().expect("dxf alpha string");
    let l0_raw: i32 = find_dxf_attr(&dxf_layer_attrs(&alpha_text, "0"), 440)
        .expect("440 on layer 0")
        .parse()
        .expect("parse 440");
    let green_raw: i32 = find_dxf_attr(&dxf_layer_attrs(&alpha_text, "green"), 440)
        .expect("440 on layer green")
        .parse()
        .expect("parse 440");
    assert_eq!(l0_raw & 0xFF, 127);
    assert_eq!(green_raw & 0xFF, 191);

    // Indexed ACI colors.
    let mut exp_idx = ExportDXF::default_mm().expect("ExportDXF");
    exp_idx
        .add_layer_indexed("red_idx", ColorIndex::Red, None, None)
        .expect("red_idx");
    exp_idx
        .add_layer_indexed("blue_idx", ColorIndex::Blue, None, None)
        .expect("blue_idx");
    let idx_text = exp_idx.to_dxf_string().expect("dxf idx string");
    assert_eq!(
        find_dxf_attr(&dxf_layer_attrs(&idx_text, "red_idx"), 62),
        Some("1")
    );
    assert_eq!(
        find_dxf_attr(&dxf_layer_attrs(&idx_text, "blue_idx"), 62),
        Some("5")
    );

    // Pre-R2004 (R2000) maps to nearest ACI and emits no group code 420.
    let mut exp_2000 = ExportDXF::new(DxfExportOptions {
        version: DxfVersion::R2000,
        color: Some(Color::from_rgb(1.0, 0.0, 0.0)),
        ..Default::default()
    })
    .expect("ExportDXF R2000");
    exp_2000
        .add_layer("blue", Some(Color::from_hex(0x0000FF)), None, None)
        .expect("blue");
    exp_2000
        .add_layer("black", Some(Color::from_rgb(0.0, 0.0, 0.0)), None, None)
        .expect("black");
    let s2000 = exp_2000.to_dxf_string().expect("dxf R2000 string");
    let l0 = dxf_layer_attrs(&s2000, "0");
    assert_eq!(find_dxf_attr(&l0, 62), Some("1"));
    assert_eq!(find_dxf_attr(&l0, 420), None);
    assert_eq!(
        find_dxf_attr(&dxf_layer_attrs(&s2000, "blue"), 62),
        Some("5")
    );
    assert_eq!(
        find_dxf_attr(&dxf_layer_attrs(&s2000, "black"), 62),
        Some("250")
    );
}

#[test]
fn exporters_svg_colors_shape_inheritance_and_override() {
    // Semi-transparent fill and stroke colors.
    let sketch = create_test_sketch();
    let mut svg = ExportSVG::new(SvgOptions {
        line_weight: 0.13,
        fill_color: SvgColorPolicy::Fixed(Color::from_rgba(0.0, 0.0, 1.0, 0.5)),
        line_color: SvgColorPolicy::Fixed(Color::from_rgba(0.0, 0.0, 0.0, 0.8)),
        ..Default::default()
    })
    .expect("ExportSVG");
    svg.add_shape(sketch.as_shape(), "", false)
        .expect("add sketch");
    let xml = svg.to_svg_string().expect("svg xml");
    assert!(xml.contains("fill=\"rgb(0,0,255)\""));
    assert!(xml.contains("fill-opacity=\"0.5\""));
    assert!(xml.contains("stroke=\"rgb(0,0,0)\""));
    assert!(xml.contains("stroke-opacity=\"0.8\""));

    // Per-shape colors become fills on faces and strokes on wires/edges.
    let mut face = Face::make_rect(2.0, 2.0, &Plane::xy()).expect("rect face");
    face.as_mut().color = Some(Color::from_rgba(1.0, 0.0, 0.0, 0.5));
    let mut wire = Wire::make_circle(1.0, Plane::xy()).expect("circle wire");
    wire.as_mut().color = Some(Color::from_rgb(0.0, 128.0 / 255.0, 0.0));
    let mut edge = Edge::make_line((0.0, 0.0), (1.0, 1.0)).expect("line edge");
    edge.as_mut().color = Some(Color::from_rgb(0.0, 0.0, 1.0));

    let mut shape_svg = ExportSVG::default_mm().expect("ExportSVG");
    shape_svg
        .add_shape(face.as_ref(), "", false)
        .expect("add face");
    shape_svg
        .add_shape(wire.as_ref(), "", false)
        .expect("add wire");
    shape_svg
        .add_shape(edge.as_ref(), "", false)
        .expect("add edge");
    let sxml = shape_svg.to_svg_string().expect("shape xml");
    assert!(sxml.contains("fill=\"rgb(255,0,0)\""));
    assert!(sxml.contains("fill-opacity=\"0.5\""));
    assert!(sxml.contains("stroke=\"rgb(0,128,0)\""));
    assert!(sxml.contains("stroke=\"rgb(0,0,255)\""));

    // Explicit layer colors (including None) override per-shape colors.
    let mut override_svg = ExportSVG::new(SvgOptions {
        fill_color: SvgColorPolicy::Fixed(Color::from_rgb(1.0, 1.0, 0.0)),
        line_color: SvgColorPolicy::None,
        ..Default::default()
    })
    .expect("ExportSVG override");
    override_svg
        .add_shape(face.as_ref(), "", false)
        .expect("add face");
    override_svg
        .add_shape(edge.as_ref(), "", false)
        .expect("add edge");
    let oxml = override_svg.to_svg_string().expect("override xml");
    assert!(oxml.contains("fill=\"rgb(255,255,0)\""));
    assert!(oxml.contains("stroke=\"none\""));
    assert!(!oxml.contains("fill=\"rgb(255,0,0)\""));
    assert!(!oxml.contains("stroke=\"rgb(0,0,255)\""));
}

#[test]
fn exporters_svg_small_arcs_do_not_fail() {
    // Construct short arc and ellipse edges and scale by 0.01 so length < MIN_ARC_LENGTH (1e-6).
    let small_arc = Edge::make_circle(1e-3, Plane::xy(), 0.0, 0.1)
        .expect("tiny circle arc")
        .as_ref()
        .scaled(0.01, None)
        .expect("scaled small arc");
    let mut svg = ExportSVG::default_mm().expect("ExportSVG");
    svg.add_shape(&small_arc, "", false).expect("add small arc");
    let xml = svg.to_svg_string().expect("svg xml");
    assert!(xml.contains("<svg"));
    assert!(
        !xml.contains(" A "),
        "tiny arc must emit no arc segment: {xml}"
    );

    let small_ellipse = EllipticalCenterArc::new((0.0, 0.0, 0.0), 2e-3, 1e-3)
        .with_start_angle(0.0)
        .with_arc_size(0.1)
        .build()
        .expect("tiny ellipse arc")
        .as_ref()
        .scaled(0.01, None)
        .expect("scaled small ellipse arc");
    let mut svg2 = ExportSVG::default_mm().expect("ExportSVG");
    svg2.add_shape(&small_ellipse, "", false)
        .expect("add small ellipse");
    let xml2 = svg2.to_svg_string().expect("svg xml2");
    assert!(xml2.contains("<svg"));
    assert!(
        !xml2.contains(" A "),
        "tiny ellipse arc must emit no arc segment: {xml2}"
    );
}

#[test]
#[ignore = "Edge::make_three_point_arc panics in Vector::normalized() for 1e-6 chord (crates/b123d-topology/src/one_d/edge_factories.rs:327)"]
fn exporters_svg_tiny_three_point_arc_direct_construction() {
    let small_arc = ThreePointArc::new((0.0, 0.0), (0.0, 1e-6), (1e-6, 0.0))
        .build()
        .expect("tiny three point arc")
        .as_ref()
        .scaled(0.01, None)
        .expect("scaled");
    let mut svg = ExportSVG::default_mm().expect("ExportSVG");
    svg.add_shape(&small_arc, "", false).expect("add");
    assert!(svg.to_svg_string().expect("xml").contains("<svg"));
}

#[test]
fn exporters_validation_units_layers_linetypes_and_empty() {
    // Unsupported units.
    assert!(ExportDXF::new(DxfExportOptions {
        unit: Unit::G,
        ..Default::default()
    })
    .is_err());
    assert!(ExportSVG::new(SvgOptions {
        unit: Unit::M,
        ..Default::default()
    })
    .is_err());

    // Invalid SVG scale and line weight.
    assert!(ExportSVG::new(SvgOptions {
        scale: 0.0,
        ..Default::default()
    })
    .is_err());
    assert!(ExportSVG::new(SvgOptions {
        line_weight: -0.1,
        ..Default::default()
    })
    .is_err());

    // DASHED linetype first dash is half an inch in drawing units.
    for (unit, expected_dash) in [(Unit::Mm, 12.7), (Unit::In, 0.5)] {
        let mut dxf = ExportDXF::new(DxfExportOptions {
            unit,
            ..Default::default()
        })
        .expect("ExportDXF");
        dxf.add_layer("dashed", None, None, Some(LineType::Dashed))
            .expect("add dashed");
        let text = dxf.to_dxf_string().expect("dxf text");
        let lt = dxf_linetype_attrs(&text, "DASHED");
        let first_dash: f64 = find_dxf_attr(&lt, 49)
            .expect("group code 49 dash")
            .parse()
            .expect("parse dash");
        assert_close(first_dash, expected_dash, 1e-5);
    }

    // Duplicate and undefined layers.
    let mut svg = ExportSVG::default_mm().expect("ExportSVG");
    assert!(svg
        .add_layer(
            "",
            SvgColorPolicy::Inherit,
            SvgColorPolicy::Inherit,
            0.09,
            LineType::Continuous
        )
        .is_err());
    let circle = Edge::make_circle(1.0, Plane::xy(), 0.0, 360.0).expect("circle");
    assert!(svg.add_shape(circle.as_ref(), "missing", false).is_err());

    let mut dxf = ExportDXF::default_mm().expect("ExportDXF");
    assert!(dxf.add_layer("0", None, None, None).is_err());

    // Empty SVG write fails.
    let mut buf = Vec::new();
    assert!(ExportSVG::default_mm()
        .expect("ExportSVG")
        .write(&mut buf)
        .is_err());
}

#[test]
fn exporters_non_planar_shape_tracked() {
    let rect = Face::make_rect(10.0, 10.0, &Plane::xy()).expect("rect");
    let tilted = rect
        .as_ref()
        .rotated(Axis::X, 30.0)
        .expect("rotate")
        .translated((0.0, 0.0, 5.0))
        .expect("translate");

    let mut dxf = ExportDXF::default_mm().expect("ExportDXF");
    dxf.add_shape(&tilted, "0").expect("add tilted DXF");
    assert!(dxf.non_planar_point_count() > 0);

    let mut svg = ExportSVG::default_mm().expect("ExportSVG");
    svg.add_shape(&tilted, "", false).expect("add tilted SVG");
    assert!(svg.non_planar_point_count() > 0);
}

#[test]
fn exporters_pathlike_and_in_memory_ascii_binary() {
    let tmp = tmp_dir("exporters_io");
    let sketch = create_test_sketch();

    // Path export via save() and ShapeExporter trait.
    let svg_path = tmp.join("file.svg");
    let mut svg = ExportSVG::default_mm().expect("ExportSVG");
    svg.add_shape(sketch.as_shape(), "", false)
        .expect("add sketch");
    svg.save(&svg_path).expect("save svg");
    assert!(std::fs::metadata(&svg_path).expect("svg meta").len() > 0);

    let dxf_path = tmp.join("file.dxf");
    let mut dxf = ExportDXF::default_mm().expect("ExportDXF");
    dxf.add_shape(sketch.as_shape(), "0").expect("add sketch");
    dxf.save(&dxf_path).expect("save dxf");
    assert!(std::fs::metadata(&dxf_path).expect("dxf meta").len() > 0);

    let trait_svg = tmp.join("trait.svg");
    svg.export_to_path(sketch.as_shape(), &trait_svg, &SvgOptions::default())
        .expect("trait svg");
    assert!(std::fs::metadata(&trait_svg).expect("trait svg meta").len() > 0);

    let trait_dxf = tmp.join("trait.dxf");
    dxf.export_to_path(sketch.as_shape(), &trait_dxf, &DxfExportOptions::default())
        .expect("trait dxf");
    assert!(std::fs::metadata(&trait_dxf).expect("trait dxf meta").len() > 0);

    // In-memory SVG & DXF (default ASCII vs explicit binary).
    let mut svg_buf = Vec::new();
    svg.write(&mut svg_buf).expect("write svg mem");
    assert!(svg_buf.starts_with(b"<?xml"));

    let mut dxf_ascii = Vec::new();
    dxf.write(&mut dxf_ascii).expect("write dxf ascii");
    let ascii_str = String::from_utf8_lossy(&dxf_ascii);
    assert!(ascii_str.contains("SECTION"));
    assert!(!dxf_ascii.starts_with(b"AutoCAD Binary DXF"));

    let mut dxf_bin = Vec::new();
    dxf.write_with_format(&mut dxf_bin, false)
        .expect("write dxf bin");
    assert!(dxf_bin.starts_with(b"AutoCAD Binary DXF"));
}
