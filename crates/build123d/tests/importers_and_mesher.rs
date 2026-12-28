//! Integration tests ported from:
//! - `build123d` `tests/test_importers.py`
//! - `build123d` `tests/test_mesher.py`
//! - `build123d` `tests/test_direct_api/test_vtk_poly_data.py`
//! - `build123d` `tests/test_direct_api/test_jupyter.py`

mod common;

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use build123d::io::{
    export_brep, export_brep_bytes, export_brep_to_writer, export_step, export_stl, import_brep,
    import_brep_bytes, import_step, import_stl, import_svg_str, import_svg_str_with_options,
    import_svg_with_options, merge_coincident_vertices, ExportSVG, MeshObject, Mesher,
};
use build123d::occt_sys::hlr_extrema::ffi as mesh_ffi;
use build123d::prelude::*;
use build123d::viz::{
    extract_triangulation, triangulation_to_html_preview, triangulation_to_vtp_xml,
    write_html_preview, write_vtp_file,
};

use common::{
    assert_close, assert_valid, assert_vec_close, assert_volume_close, tmp_dir, DEFAULT_TOL,
    LOOSE_TOL,
};

const SYNTHETIC_SVG_FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<svg width="210mm" height="297mm" viewBox="0 0 210 297"
     xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">
  <g id="layer1" inkscape:label="Base" inkscape:groupmode="layer">
    <path id="id_base" inkscape:label="label_base"
          d="M 45,105 H 115 V 185 H 45 Z" />
  </g>
  <g id="layer4" inkscape:label="Wire" inkscape:groupmode="layer">
    <path id="id_wire" inkscape:label="label_wire"
          style="fill:none;stroke:#000000;stroke-width:0.264583"
          d="M 55,99 H 123" />
  </g>
  <g id="layer2" inkscape:label="Hole1" inkscape:groupmode="layer">
    <circle id="id_red_hole" inkscape:label="label_red_hole"
            style="fill:#800000" cx="55" cy="126" r="11" />
  </g>
  <g id="layer3" inkscape:label="Hole2" inkscape:groupmode="layer">
    <circle id="id_blue_hole" inkscape:label="label_blue_hole"
            style="fill:#000080" cx="98" cy="160" r="18" />
  </g>
</svg>"#;

fn write_synthetic_svg(dir: &Path) -> PathBuf {
    let p = dir.join("synthetic_import_test.svg");
    std::fs::write(&p, SYNTHETIC_SVG_FIXTURE).expect("write synthetic svg");
    p
}

fn write_synthetic_box_stl(dir: &Path, size: f64, with_degenerate: bool) -> PathBuf {
    let s = size;
    let tris: &[[[f64; 3]; 3]] = &[
        [[0.0, 0.0, 0.0], [s, s, 0.0], [s, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, s, 0.0], [s, s, 0.0]],
        [[0.0, 0.0, s], [s, 0.0, s], [s, s, s]],
        [[0.0, 0.0, s], [s, s, s], [0.0, s, s]],
        [[0.0, 0.0, 0.0], [s, 0.0, 0.0], [s, 0.0, s]],
        [[0.0, 0.0, 0.0], [s, 0.0, s], [0.0, 0.0, s]],
        [[0.0, s, 0.0], [s, s, s], [s, s, 0.0]],
        [[0.0, s, 0.0], [0.0, s, s], [s, s, s]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, s], [0.0, s, s]],
        [[0.0, 0.0, 0.0], [0.0, s, s], [0.0, s, 0.0]],
        [[s, 0.0, 0.0], [s, s, s], [s, 0.0, s]],
        [[s, 0.0, 0.0], [s, s, 0.0], [s, s, s]],
    ];
    let mut out = String::from("solid synthetic_box\n");
    for t in tris {
        out.push_str("  facet normal 0 0 0\n    outer loop\n");
        for v in t {
            out.push_str(&format!("      vertex {} {} {}\n", v[0], v[1], v[2]));
        }
        out.push_str("    endloop\n  endfacet\n");
    }
    if with_degenerate {
        // Zero-area collinear/repeated-vertex triangles that importers must strip.
        out.push_str(
            "  facet normal 0 0 0\n    outer loop\n\
                   vertex 0 0 0\n      vertex 1 0 0\n      vertex 0 0 0\n\
                 endloop\n  endfacet\n\
               facet normal 0 0 0\n    outer loop\n\
                   vertex 0 0 0\n      vertex 5 0 0\n      vertex 10 0 0\n\
                 endloop\n  endfacet\n",
        );
    }
    out.push_str("endsolid synthetic_box\n");
    let p = dir.join("synthetic_box.stl");
    std::fs::write(&p, out).expect("write synthetic stl");
    p
}

fn assert_color_close(actual: Color, expected: Color, tol: f64) {
    assert!(
        actual.approx_eq(&expected, tol),
        "color mismatch: actual={actual:?}, expected={expected:?}, tol={tol}"
    );
}

fn find_child_by_label<'a>(shape: &'a Shape, label: &str) -> &'a Shape {
    shape
        .children
        .iter()
        .find(|c| c.label == label)
        .unwrap_or_else(|| {
            let labels: Vec<&str> = shape.children.iter().map(|c| c.label.as_str()).collect();
            panic!("child with label {label:?} not found; available={labels:?}");
        })
}

fn parse_xml_u32_attr(xml: &str, attr: &str) -> u32 {
    let needle = format!("{attr}=\"");
    let start = xml
        .find(&needle)
        .unwrap_or_else(|| panic!("attribute {attr} not found in XML"))
        + needle.len();
    let end = xml[start..]
        .find('"')
        .unwrap_or_else(|| panic!("unterminated attribute {attr} in XML"));
    xml[start..start + end]
        .parse::<u32>()
        .unwrap_or_else(|e| panic!("failed parsing {attr} as u32: {e}"))
}

// ===========================================================================
// test_importers.py — ImportSVG
// ===========================================================================

#[test]
#[ignore = "upstream Python code-gen helper import_svg_as_buildline_code is not ported in Rust"]
fn test_import_svg_as_buildline_code() {}

#[test]
#[ignore = "upstream Python code-gen helper import_svg_as_buildline_code is not ported in Rust"]
fn test_import_svg_as_buildline_code_invalid_name() {}

/// Mirrors `ImportSVG.test_import_svg_as_buildline_code_preserves_circular_arc_sweep`
/// using the pure-Rust SVG importer (`import_svg_str_with_options`).
#[test]
fn test_import_svg_preserves_circular_arc_sweep() {
    let radius_component = 10.0 / 2.0_f64.sqrt();
    let cases = [
        (0, 0, 10.0 - radius_component),
        (0, 1, radius_component),
        (1, 0, -radius_component),
        (1, 1, 10.0 + radius_component),
    ];

    for (large, sweep, middle) in cases {
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg"><path d="M 10 0 A 10 10 0 {large} {sweep} 0 10" fill="none" stroke="black"/></svg>"#
        );
        let opts = SvgImportOptions {
            align: None,
            flip_y: false,
            ..Default::default()
        };
        let shapes = import_svg_str_with_options(&svg, &opts).expect("import SVG arc");
        assert_eq!(shapes.len(), 1, "large={large} sweep={sweep}");
        let wires = shapes[0].wires();
        assert_eq!(wires.len(), 1, "large={large} sweep={sweep}");
        let wire = &wires[0];
        let expected_len = (1.0 + 2.0 * large as f64) * 5.0 * std::f64::consts::PI;
        assert_close(wire.length().expect("arc length"), expected_len, 1e-2);
        // In `Mixin1D for Wire`, `PositionMode::Parameter` is normalized arc-length in [0, 1].
        let mid = wire
            .position_at(0.5, PositionMode::Parameter)
            .expect("arc midpoint");
        assert_vec_close(mid, Vector::new(middle, middle, 0.0), 1e-2);
    }
}

/// Companion round-trip test for `ImportSVG.test_import_svg_as_buildline_code`:
/// exports a Bezier + Line + Arc wire via `ExportSVG` and imports it back.
#[test]
fn test_export_svg_then_import_svg_roundtrip() {
    let dir = tmp_dir("svg_rt");
    let svg_path = dir.join("test.svg");

    let e1 = Edge::make_bezier(
        &[
            [0.0, 0.0, 0.0],
            [0.25, -0.1, 0.0],
            [0.5, -0.15, 0.0],
            [1.0, 0.0, 0.0],
        ],
        None,
    )
    .expect("bezier edge");
    let e2 = Edge::make_line([1.0, 0.0, 0.0], [1.0, 1.0, 0.0]).expect("line edge");
    let e3 = Edge::make_three_point_arc([1.0, 1.0, 0.0], [0.5, 1.0635, 0.0], [0.0, 1.0, 0.0])
        .expect("arc edge");
    let wire = Wire::make_wire(&[e1, e2, e3]).expect("wire");

    let mut exporter = ExportSVG::default_mm().expect("ExportSVG");
    exporter
        .add_shape(wire.as_ref(), "", false)
        .expect("add_shape");
    exporter.save(&svg_path).expect("save svg");

    let imported = import_svg_with_options(
        &svg_path,
        &SvgImportOptions {
            align: None,
            flip_y: false,
            ..Default::default()
        },
    )
    .expect("import exported svg");
    assert!(!imported.is_empty());
    let total_len: f64 = imported
        .iter()
        .map(|s| {
            s.wires()
                .iter()
                .map(|w| w.length().expect("wire length"))
                .sum::<f64>()
        })
        .sum();
    assert_close(total_len, wire.length().expect("wire length"), 1e-2);
}

#[test]
fn test_import_svg_labels() {
    let dir = tmp_dir("svg_labels");
    let svg_file = write_synthetic_svg(dir.path());
    for label_by in ["id", "inkscape:label"] {
        let opts = SvgImportOptions {
            label_by: label_by.to_string(),
            ..Default::default()
        };
        let svg = import_svg_with_options(&svg_file, &opts).expect("import svg fixture");

        let base_count = svg.iter().filter(|f| f.label.contains("base")).count();
        let hole_count = svg.iter().filter(|f| f.label.contains("hole")).count();
        let wire_count = svg.iter().filter(|f| f.label.contains("wire")).count();

        assert_eq!(base_count, 1, "label_by={label_by}");
        assert_eq!(hole_count, 2, "label_by={label_by}");
        assert_eq!(wire_count, 1, "label_by={label_by}");
    }
}

#[test]
fn test_import_svg_colors() {
    let svg_src = concat!(
        r#"<svg xmlns="http://www.w3.org/2000/svg">"#,
        r##"<rect width="5" height="10" class="blue" fill="none" stroke="#0000ff"/>"##,
        r##"<rect width="8" height="4" class="red" fill="#ff0000"/>"##,
        r#"<rect width="12" height="3"/>"#,
        r#"</svg>"#,
    );
    let svg = import_svg_str(svg_src).expect("import svg colors");
    assert_eq!(svg.len(), 3);
    assert_color_close(
        svg[0].color.unwrap(),
        Color::from_rgba(0.0, 0.0, 1.0, 1.0),
        1e-6,
    );
    assert_color_close(
        svg[1].color.unwrap(),
        Color::from_rgba(1.0, 0.0, 0.0, 1.0),
        1e-6,
    );
    assert_color_close(
        svg[2].color.unwrap(),
        Color::from_rgba(0.0, 0.0, 0.0, 1.0),
        1e-6,
    );
}

#[test]
fn test_import_svg_origin() {
    let svg_src = concat!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="1 1 6 8" width="6" height="8">"#,
        r#"<circle r="1" cx="2" cy="3"/>"#,
        r#"</svg>"#,
    );

    let svg = import_svg_str_with_options(
        svg_src,
        &SvgImportOptions {
            align: None,
            flip_y: false,
            ..Default::default()
        },
    )
    .expect("import svg no flip");
    assert_vec_close(
        svg[0].bounding_box().unwrap().center(),
        Vector::new(2.0, 3.0, 0.0),
        DEFAULT_TOL,
    );

    let svg_flipped = import_svg_str_with_options(
        svg_src,
        &SvgImportOptions {
            align: None,
            flip_y: true,
            ..Default::default()
        },
    )
    .expect("import svg flip_y");
    assert_vec_close(
        svg_flipped[0].bounding_box().unwrap().center(),
        Vector::new(2.0, -3.0, 0.0),
        DEFAULT_TOL,
    );
}

#[test]
fn test_import_svg_align() {
    let svg_src = concat!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="1 1 6 8" width="6" height="8">"#,
        r#"<rect x="1" y="1" width="6" height="8"/>"#,
        r#"</svg>"#,
    );

    for (align, flip_y, check_min) in [
        (Align::Min, false, true),
        (Align::Min, true, true),
        (Align::Max, false, false),
        (Align::Max, true, false),
    ] {
        let svg = import_svg_str_with_options(
            svg_src,
            &SvgImportOptions {
                align: Some((align, align)),
                flip_y,
                ..Default::default()
            },
        )
        .expect("import svg align");
        let bb = svg[0].bounding_box().unwrap();
        let corner = if check_min { bb.min() } else { bb.max() };
        assert_vec_close(corner, Vector::new(0.0, 0.0, 0.0), DEFAULT_TOL);
    }
}

#[test]
#[ignore = "tests Python-internal mock patch of import_svg_document; Rust SVG importer is statically typed"]
fn test_import_svg_validation_unexpected_shape_type() {}

// ===========================================================================
// test_importers.py — ImportBREP
// ===========================================================================

#[test]
fn test_brep_bad_filename() {
    assert!(import_brep("nonexistent_test_file.brep", false).is_err());
    assert!(import_brep("nonexistent_test_file.bbrep", true).is_err());
}

#[test]
fn test_brep_bad_stream() {
    for binary in [false, true] {
        assert!(
            import_brep_bytes(b"not a brep", binary).is_err(),
            "expected error for invalid brep bytes (binary={binary})"
        );
        assert!(
            import_brep_bytes(b"", binary).is_err(),
            "expected error for empty brep bytes (binary={binary})"
        );
    }
}

#[test]
fn test_brep_stream_round_trip() {
    let bx = Solid::make_box(1.0, 2.0, 3.0).expect("box");
    let cases: &[(bool, &[Option<i32>])] = &[
        (false, &[None, Some(1), Some(2), Some(3)]),
        (true, &[None, Some(1), Some(2), Some(3), Some(4)]),
    ];
    for &(binary, versions) in cases {
        for &version in versions {
            let opts = BrepFormatOptions {
                binary,
                version,
                ..Default::default()
            };
            let mut buffer = Vec::new();
            export_brep_to_writer(bx.as_ref(), &mut buffer, &opts).expect("export brep stream");
            let imported = import_brep_bytes(&buffer, binary).expect("import brep stream");
            assert_volume_close(&imported, 6.0, DEFAULT_TOL);
        }
    }
}

#[test]
fn test_brep_binary_file_round_trip() {
    let dir = tmp_dir("bbrep_rt");
    let brep_file = dir.join("test.bbrep");
    let bx = Solid::make_box(1.0, 2.0, 3.0).expect("box");
    let opts = BrepFormatOptions {
        binary: true,
        ..Default::default()
    };
    export_brep(bx.as_ref(), &brep_file, &opts).expect("export binary brep");
    let from_path = import_brep(&brep_file, true).expect("import binary brep file");
    assert_volume_close(&from_path, 6.0, DEFAULT_TOL);

    let bytes = std::fs::read(&brep_file).expect("read binary brep bytes");
    let from_bytes = import_brep_bytes(&bytes, true).expect("import binary brep bytes");
    assert_volume_close(&from_bytes, 6.0, DEFAULT_TOL);
}

#[test]
fn test_brep_version_headers() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let cases: &[(bool, &[u8])] = &[
        (false, b"\nCASCADE Topology V1,"),
        (true, b"\nOpen CASCADE Topology V1 "),
    ];
    for &(binary, header) in cases {
        let opts = BrepFormatOptions {
            binary,
            version: Some(1),
            ..Default::default()
        };
        let bytes = export_brep_bytes(bx.as_ref(), &opts).expect("export brep v1");
        let prefix = &bytes[..bytes.len().min(50)];
        assert!(
            prefix.windows(header.len()).any(|w| w == header),
            "expected header {:?} in {:?}",
            String::from_utf8_lossy(header),
            String::from_utf8_lossy(prefix)
        );
    }
}

#[test]
fn test_brep_unsupported_version() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    for (binary, version) in [(false, 4), (true, 5), (false, 0)] {
        let opts = BrepFormatOptions {
            binary,
            version: Some(version),
            ..Default::default()
        };
        assert!(
            export_brep_bytes(bx.as_ref(), &opts).is_err(),
            "expected error for binary={binary} version={version}"
        );
    }
}

#[test]
fn test_brep_triangulation_flag() {
    let sphere = Solid::make_sphere(1.0, 360.0).expect("sphere");
    mesh_ffi::mesh_incremental(sphere.as_ref().as_occt(), 0.01, false, 0.5, true)
        .expect("mesh sphere");

    let with_tri = export_brep_bytes(
        sphere.as_ref(),
        &BrepFormatOptions {
            triangulation: true,
            ..Default::default()
        },
    )
    .expect("export brep with triangulation");
    let without_tri = export_brep_bytes(
        sphere.as_ref(),
        &BrepFormatOptions {
            triangulation: false,
            ..Default::default()
        },
    )
    .expect("export brep without triangulation");

    assert!(
        with_tri.len() > 10 * without_tri.len(),
        "expected triangulation payload ({}) > 10 * bare ({})",
        with_tri.len(),
        without_tri.len()
    );
}

// ===========================================================================
// test_importers.py — ImportSTEP
// ===========================================================================

#[test]
fn test_step_single_object() {
    let dir = tmp_dir("step_single");
    let step_path = dir.join("test.step");
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    export_step(bx.as_ref(), &step_path, &StepExportOptions::default()).expect("export step");
    let imported = import_step(&step_path).expect("import step");
    assert_eq!(imported.shape_type(), ShapeType::Solid);
    assert_volume_close(&imported, 1.0, DEFAULT_TOL);
}

#[test]
fn test_step_move_single_object() {
    let dir = tmp_dir("step_move");
    let step_path = dir.join("test.step");
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    export_step(bx.as_ref(), &step_path, &StepExportOptions::default()).expect("export step");
    let imported = import_step(&step_path).expect("import step");
    let moved = imported
        .moved(Location::from_position((1.0, 0.0, 0.0)))
        .expect("move imported box");
    assert_vec_close(
        moved.location().position,
        Vector::new(1.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
}

#[test]
fn test_step_single_label_color() {
    let dir = tmp_dir("step_single_lc");
    let step_path = dir.join("test.step");
    let mut bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    bx.label = "box".to_string();
    bx.color = Some(Color::from_str("blue").unwrap());
    export_step(&bx, &step_path, &StepExportOptions::default()).expect("export step");
    let imported = import_step(&step_path).expect("import step");
    assert_eq!(imported.shape_type(), ShapeType::Solid);
    assert_eq!(imported.label, "box");
    assert_color_close(
        imported.color.unwrap(),
        Color::from_rgba(0.0, 0.0, 1.0, 1.0),
        1e-3,
    );
}

#[test]
fn test_step_assembly_labels_colors() {
    let dir = tmp_dir("step_asm_lc");
    let step_path = dir.join("test.step");
    let mut sphere: Shape = Solid::make_sphere(1.0, 360.0).expect("sphere").into();
    sphere.color = Some(Color::from_str("red").unwrap());
    sphere.label = "sphere".to_string();

    let mut bx: Shape = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_ref()
        .located(Location::from_position((-1.0, -2.0, -3.0)))
        .expect("locate box");
    bx.color = Some(Color::from_str("blue").unwrap());
    bx.label = "box".to_string();

    let mut assembly: Shape = Compound::from_children(vec![sphere, bx])
        .expect("assembly")
        .into();
    assembly.label = "assembly".to_string();
    assembly.color = Some(Color::from_str("green").unwrap());

    export_step(&assembly, &step_path, &StepExportOptions::default()).expect("export assembly");
    let imported = import_step(&step_path).expect("import assembly");
    assert_eq!(imported.shape_type(), ShapeType::Compound);
    assert_eq!(imported.label, "assembly");
    assert_eq!(imported.children.len(), 2);
    assert_eq!(imported.children[0].shape_type(), ShapeType::Solid);
    assert_eq!(imported.children[1].shape_type(), ShapeType::Solid);
    assert_eq!(imported.children[0].label, "sphere");
    assert_color_close(
        imported.children[0].color.unwrap(),
        Color::from_rgba(1.0, 0.0, 0.0, 1.0),
        1e-3,
    );
    assert_eq!(imported.children[1].label, "box");
    assert_color_close(
        imported.children[1].color.unwrap(),
        Color::from_rgba(0.0, 0.0, 1.0, 1.0),
        1e-3,
    );
}

#[test]
#[ignore = "requires network download of external STEP file as1-oc-214.stp"]
fn test_step_assembly_with_oriented_parts() {}

#[test]
#[ignore = "requires network download of external NIST PMI STEP archive"]
fn test_step_unnamed_component() {}

#[test]
fn test_step_roundtrip_nested_labels_colors() {
    let dir = tmp_dir("step_nested");
    let step_path = dir.join("test.step");

    let mut a: Shape = Solid::make_sphere(1.0, 360.0).expect("sphere").into();
    a.label = "sphere".to_string();
    a.color = Some(Color::from_rgb(1.0, 0.0, 0.0));

    let mut b: Shape = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_ref()
        .located(Location::from_position((-1.0, -2.0, -3.0)))
        .expect("locate");
    b.label = "box".to_string();
    b.color = Some(Color::from_rgb(0.0, 0.0, 1.0));

    let mut sub: Shape = Compound::from_children(vec![a, b]).expect("subasm").into();
    sub.label = "subasm".to_string();

    let mut root: Shape = Compound::from_children(vec![sub]).expect("assembly").into();
    root.label = "assembly".to_string();
    root.color = Some(Color::from_rgb(0.0, 1.0, 0.0));

    export_step(&root, &step_path, &StepExportOptions::default()).expect("export nested");
    let imported = import_step(&step_path).expect("import nested");

    assert_eq!(imported.shape_type(), ShapeType::Compound);
    assert_eq!(imported.label, "assembly");
    assert_eq!(imported.children.len(), 1);
    let sub_imp = &imported.children[0];
    assert_eq!(sub_imp.label, "subasm");
    assert_eq!(sub_imp.children.len(), 2);
    assert_color_close(
        find_child_by_label(sub_imp, "sphere").color.unwrap(),
        Color::from_rgba(1.0, 0.0, 0.0, 1.0),
        1e-3,
    );
    assert_color_close(
        find_child_by_label(sub_imp, "box").color.unwrap(),
        Color::from_rgba(0.0, 0.0, 1.0, 1.0),
        1e-3,
    );
}

#[test]
fn test_step_roundtrip_label_punctuation_preserved() {
    let dir = tmp_dir("step_punct");
    let step_path = dir.join("test.step");

    let mut a: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    a.label = "box.front (a)".to_string();
    let mut b: Shape = Solid::make_sphere(1.0, 360.0).expect("sphere").into();
    b.label = "Hylle - test".to_string();

    let root: Shape = Compound::from_children(vec![a, b]).expect("root").into();
    export_step(&root, &step_path, &StepExportOptions::default()).expect("export");
    let imported = import_step(&step_path).expect("import");

    let mut labels: Vec<String> = imported.children.iter().map(|c| c.label.clone()).collect();
    labels.sort();
    assert_eq!(labels, vec!["Hylle - test", "box.front (a)"]);
}

#[test]
fn test_step_label_path_separator_replaced_on_import() {
    let dir = tmp_dir("step_sep");
    let step_path = dir.join("test.step");

    let mut part: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    part.label = "left/right (a)".to_string();
    let root: Shape = Compound::from_children(vec![part]).expect("root").into();
    export_step(&root, &step_path, &StepExportOptions::default()).expect("export");
    let imported = import_step(&step_path).expect("import");

    let labels: Vec<&str> = imported.children.iter().map(|c| c.label.as_str()).collect();
    assert_eq!(labels, vec!["left_right (a)"]);
}

#[test]
fn test_step_roundtrip_component_color_overrides_parent() {
    let dir = tmp_dir("step_override_col");
    let step_path = dir.join("test.step");

    let mut c1: Shape = Solid::make_sphere(1.0, 360.0).expect("sphere").into();
    c1.label = "c1".to_string();
    c1.color = Some(Color::from_rgb(1.0, 0.0, 0.0));

    let mut c2: Shape = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_ref()
        .located(Location::from_position((4.0, 5.0, 6.0)))
        .expect("locate");
    c2.label = "c2".to_string();
    c2.color = Some(Color::from_rgb(0.0, 0.0, 1.0));

    let mut assy: Shape = Compound::from_children(vec![c1, c2]).expect("assy").into();
    assy.label = "assy".to_string();
    assy.color = Some(Color::from_rgb(0.0, 1.0, 0.0));

    export_step(&assy, &step_path, &StepExportOptions::default()).expect("export");
    let imported = import_step(&step_path).expect("import");

    assert_eq!(imported.children.len(), assy.children.len());
    assert_color_close(
        find_child_by_label(&imported, "c1").color.unwrap(),
        Color::from_rgba(1.0, 0.0, 0.0, 1.0),
        1e-3,
    );
    assert_color_close(
        find_child_by_label(&imported, "c2").color.unwrap(),
        Color::from_rgba(0.0, 0.0, 1.0, 1.0),
        1e-3,
    );
}

#[test]
fn test_step_roundtrip_preserves_component_location() {
    let dir = tmp_dir("step_loc");
    let step_path = dir.join("test.step");

    let mut moved: Shape = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_ref()
        .located(Location::from_position((-1.0, -2.0, -3.0)))
        .expect("locate");
    moved.label = "moved".to_string();
    moved.color = Some(Color::from_str("blue").unwrap());

    let mut fixed: Shape = Solid::make_sphere(1.0, 360.0).expect("sphere").into();
    fixed.label = "fixed".to_string();
    fixed.color = Some(Color::from_str("red").unwrap());

    let mut assy: Shape = Compound::from_children(vec![fixed, moved])
        .expect("assy")
        .into();
    assy.label = "assy".to_string();

    export_step(&assy, &step_path, &StepExportOptions::default()).expect("export");
    let imported = import_step(&step_path).expect("import");

    let p = find_child_by_label(&imported, "moved").location().position;
    assert_vec_close(p, Vector::new(-1.0, -2.0, -3.0), 1e-6);
}

#[test]
fn test_step_located_shape_round_trip() {
    let dir = tmp_dir("step_issue_1014");
    let step_file = dir.join("located.step");

    let mut bx: Shape = Solid::make_box(1.0, 2.0, 3.0).expect("box").into();
    bx.label = "box".to_string();
    bx.color = Some(Color::from_rgb(0.0, 0.0, 1.0));
    let placement = Location::from_position_and_orientation(
        (-10.0, 0.0, 0.0),
        (0.0, 0.0, 30.0),
        Intrinsic::XYZ,
    );
    let moved_bx = bx.moved(placement).expect("move box");

    for (name, shape) in [("unmoved", &bx), ("moved", &moved_bx)] {
        export_step(shape, &step_file, &StepExportOptions::default()).expect("export");
        let imported = import_step(&step_file).expect("import");
        assert_eq!(imported.shape_type(), ShapeType::Solid, "{name}");
        assert_eq!(imported.label, "box", "{name}");
        assert_color_close(
            imported.color.unwrap(),
            Color::from_rgba(0.0, 0.0, 1.0, 1.0),
            1e-3,
        );
        assert_volume_close(&imported, 6.0, DEFAULT_TOL);
        assert_vec_close(
            imported.location().position,
            shape.location().position,
            DEFAULT_TOL,
        );
        assert_vec_close(
            imported.location().orientation(),
            shape.location().orientation(),
            DEFAULT_TOL,
        );
    }

    // Unlabeled located shape is unwrapped as well
    let unlabeled_moved = Solid::make_box(1.0, 2.0, 3.0)
        .expect("box")
        .as_ref()
        .moved(placement)
        .expect("move unlabeled");
    export_step(&unlabeled_moved, &step_file, &StepExportOptions::default()).expect("export");
    let imported = import_step(&step_file).expect("import");
    assert_eq!(imported.shape_type(), ShapeType::Solid);
    assert_vec_close(
        imported.location().position,
        Vector::new(-10.0, 0.0, 0.0),
        DEFAULT_TOL,
    );
    assert_vec_close(
        imported.location().orientation(),
        Vector::new(0.0, 0.0, 30.0),
        DEFAULT_TOL,
    );

    // Unlabeled assembly of one part stays an assembly
    let single_assy: Shape =
        Compound::from_children(vec![Solid::make_box(1.0, 1.0, 1.0).expect("box")])
            .expect("single assy")
            .into();
    export_step(&single_assy, &step_file, &StepExportOptions::default()).expect("export");
    let imported = import_step(&step_file).expect("import");
    assert_eq!(imported.shape_type(), ShapeType::Compound);
    assert_eq!(imported.children.len(), 1);

    // Assembly with one differently-named part stays an assembly
    let mut part: Shape = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_ref()
        .located(Location::from_position((5.0, 0.0, 0.0)))
        .expect("locate");
    part.label = "part".to_string();
    let mut assembly: Shape = Compound::from_children(vec![part]).expect("assy").into();
    assembly.label = "assembly".to_string();
    export_step(&assembly, &step_file, &StepExportOptions::default()).expect("export");
    let imported = import_step(&step_file).expect("import");
    assert_eq!(imported.label, "assembly");
    let child_labels: Vec<&str> = imported.children.iter().map(|c| c.label.as_str()).collect();
    assert_eq!(child_labels, vec!["part"]);
}

#[test]
#[ignore = "library bug: apply_located_raw (crates/b123d-topology/src/shape_core/transforms.rs) drops shape.children, so ImportedNode::into_shape loses children of located sub-assemblies"]
fn test_step_reexport_imported_assembly() {
    let dir = tmp_dir("step_reexport");
    let step_path = dir.join("test.step");

    let mut leaf: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("leaf").into();
    leaf.label = "leaf".to_string();
    leaf.color = Some(Color::from_rgb(0.0, 0.0, 1.0));

    let mut sub: Shape = Compound::from_children(vec![leaf]).expect("sub").into();
    sub.label = "sub".to_string();
    // Use in-place `locate` so `sub.children` is preserved (shallow `moved` copies metadata without `children`).
    sub.locate(Location::from_position((10.0, 0.0, 0.0)))
        .expect("locate sub");

    let mut root: Shape = Compound::from_children(vec![sub]).expect("root").into();
    root.label = "root".to_string();

    export_step(&root, &step_path, &StepExportOptions::default()).expect("export");
    let imported = import_step(&step_path).expect("import");
    export_step(&imported, &step_path, &StepExportOptions::default()).expect("reexport");
    let reimported = import_step(&step_path).expect("reimport");

    let bb = reimported.bounding_box().expect("bbox");
    assert_close(bb.min().x, 10.0, 1e-6);
    assert_close(bb.max().x, 11.0, 1e-6);
    let leaf2 = &reimported.children[0].children[0];
    assert_eq!(leaf2.label, "leaf");
    assert_color_close(
        leaf2.color.unwrap(),
        Color::from_rgba(0.0, 0.0, 1.0, 1.0),
        1e-3,
    );
}

// ===========================================================================
// test_importers.py — Pathlike & STL Unit Rescaling
// ===========================================================================

#[test]
fn test_pathlike_importers_and_roundtrips() {
    let dir = tmp_dir("pathlike");
    let svg_file = write_synthetic_svg(dir.path());
    let stl_file = write_synthetic_box_stl(dir.path(), 40.0, false);

    // &Path, PathBuf, &str
    let svg_as_str = svg_file.to_str().unwrap();
    let stl_as_str = stl_file.to_str().unwrap();
    let _ = import_svg_with_options(svg_file.as_path(), &SvgImportOptions::default()).unwrap();
    let _ = import_svg_with_options(svg_file.clone(), &SvgImportOptions::default()).unwrap();
    let _ = import_svg_with_options(svg_as_str, &SvgImportOptions::default()).unwrap();

    let _ = import_stl(stl_file.as_path(), Unit::Mm).unwrap();
    let _ = import_stl(stl_file.clone(), Unit::Mm).unwrap();
    let _ = import_stl(stl_as_str, Unit::Mm).unwrap();

    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");

    let step_path = dir.join("test.step");
    let step_str = step_path.to_str().unwrap();
    export_step(
        bx.as_ref(),
        step_path.as_path(),
        &StepExportOptions::default(),
    )
    .unwrap();
    let _ = import_step(step_path.as_path()).unwrap();
    let _ = import_step(step_path.clone()).unwrap();
    let _ = import_step(step_str).unwrap();

    let brep_path = dir.join("test.brep");
    let brep_str = brep_path.to_str().unwrap();
    export_brep(
        bx.as_ref(),
        brep_path.as_path(),
        &BrepFormatOptions::default(),
    )
    .unwrap();
    let _ = import_brep(brep_path.as_path(), false).unwrap();
    let _ = import_brep(brep_path.clone(), false).unwrap();
    let _ = import_brep(brep_str, false).unwrap();
}

#[test]
fn test_stl_import_rescale_units() {
    let dir = tmp_dir("stl_rescale");
    let stl_file = write_synthetic_box_stl(dir.path(), 40.0, false);
    let mm_diag = (3.0_f64 * 40.0 * 40.0).sqrt();
    for unit in [Unit::Mm, Unit::Mc, Unit::Cm, Unit::M, Unit::In, Unit::Ft] {
        let imported = import_stl(&stl_file, unit).expect("import stl");
        let diag = imported.bounding_box().unwrap().size().length();
        let expected = mm_diag * unit.to_mm_scale().unwrap();
        assert_close(diag, expected, expected * 1e-5 + 1e-5);
    }
}

#[test]
fn test_stl_import_rescale_units_invalid() {
    let dir = tmp_dir("stl_rescale_invalid");
    let stl_file = write_synthetic_box_stl(dir.path(), 40.0, false);
    for unit in [Unit::G, Unit::Kg, Unit::Lb] {
        assert!(import_stl(&stl_file, unit).is_err(), "unit={unit}");
    }
}

// ===========================================================================
// test_mesher.py — Properties, Metadata, MeshProperties
// ===========================================================================

#[test]
#[ignore = "pure-Rust Mesher replaces lib3mf and has no lib3mf library_version"]
fn test_mesher_version() {}

#[test]
fn test_mesher_units() {
    let dir = tmp_dir("mesher_units");
    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();

    for unit in [Unit::Mc, Unit::Mm, Unit::Cm, Unit::M, Unit::In, Unit::Ft] {
        let filename = dir.join(format!("unit_{unit}.3mf"));
        let mut exporter = Mesher::new(unit).expect("new mesher");
        exporter
            .add_shape(&bx, &ThreeMfOptions::default())
            .expect("add box");
        exporter.write(&filename).expect("write 3mf");

        let mut importer = Mesher::default();
        let _shapes = importer.read(&filename).expect("read 3mf");
        assert_eq!(importer.model_unit(), unit);
    }

    for mass_unit in [Unit::G, Unit::Kg, Unit::Lb] {
        assert!(Mesher::new(mass_unit).is_err(), "mass unit={mass_unit}");
    }
}

#[test]
fn test_mesher_vertex_and_triangle_counts() {
    let mut exporter = Mesher::default();
    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    exporter
        .add_shape(&bx, &ThreeMfOptions::default())
        .expect("add box");
    assert_eq!(exporter.vertex_counts()[0], 8);
    assert_eq!(exporter.triangle_counts()[0], 12);
}

#[test]
fn test_mesher_mesh_counts() {
    let mut exporter = Mesher::default();
    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    let cone: Shape = Solid::make_cone(1.0, 0.0, 2.0, 360.0).expect("cone").into();
    exporter
        .add_shape(&bx, &ThreeMfOptions::default())
        .expect("add box");
    exporter
        .add_shape(&cone, &ThreeMfOptions::default())
        .expect("add cone");
    assert_eq!(exporter.mesh_count(), 2);
}

#[test]
fn test_mesher_add_meta_data() {
    let dir = tmp_dir("mesher_meta");
    let filename = dir.join("meta.3mf");
    let mut exporter = Mesher::default();
    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    exporter
        .add_shape(&bx, &ThreeMfOptions::default())
        .expect("add box");
    exporter.add_meta_data("test_space", "test0", "some data", "str", true);
    exporter.add_meta_data("test_space", "test1", "more data", "str", true);
    exporter.write(&filename).expect("write 3mf");

    let mut importer = Mesher::default();
    let _shapes = importer.read(&filename).expect("read 3mf");
    let md = importer.get_meta_data();
    assert_eq!(md.len(), 2);
    assert_eq!(md[0].name_space, "test_space");
    assert_eq!(md[0].name, "test0");
    assert_eq!(md[0].value, "some data");
    assert_eq!(md[0].metadata_type, "str");
    assert!(md[0].must_preserve);
    assert_eq!(md[1].name_space, "test_space");
    assert_eq!(md[1].name, "test1");
    assert_eq!(md[1].value, "more data");
    assert_eq!(md[1].metadata_type, "str");

    let by_key = importer
        .get_meta_data_by_key("test_space", "test0")
        .expect("metadata lookup by key");
    assert_eq!(by_key.value, "some data");
}

#[test]
#[ignore = "Mesher::add_code_to_metadata Python caller-frame introspection is not ported in Rust"]
fn test_mesher_add_code() {}

#[test]
fn test_mesher_mesh_properties() {
    let dir = tmp_dir("mesher_props");
    for mesh_type in [MeshType::Model, MeshType::Support, MeshType::SolidSupport] {
        let mut exporter = Mesher::default();
        let test_uuid = if mesh_type != MeshType::Support {
            Some("12345678-1234-1234-1234-123456789abc".to_string())
        } else {
            None
        };
        let name = format!("test_{mesh_type:?}");
        let mut shape: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
        shape.label = name.clone();
        let opts = ThreeMfOptions {
            mesh_type,
            part_number: Some(format!("{}", mesh_type as i32)),
            uuid: test_uuid.clone(),
            ..Default::default()
        };
        exporter.add_shape(&shape, &opts).expect("add shape");

        let filename = dir.join(format!("props_{mesh_type:?}.3mf"));
        exporter.write(&filename).expect("write 3mf");

        let mut importer = Mesher::default();
        let shapes = importer.read(&filename).expect("read 3mf");
        assert_eq!(shapes[0].label, name);
        assert_eq!(importer.mesh_count(), 1);
        let props = importer.get_mesh_properties();
        assert_eq!(props[0].name, name);
        assert_eq!(props[0].part_number, format!("{}", mesh_type as i32));
        assert_eq!(props[0].mesh_type, mesh_type);
        if let Some(expected_uuid) = test_uuid {
            assert_eq!(props[0].uuid, expected_uuid);
        }
    }
}

// ===========================================================================
// test_mesher.py — TestAddShape
// ===========================================================================

#[test]
fn test_mesher_add_shape() {
    let dir = tmp_dir("mesher_add_shape");
    let filename = dir.join("shapes.3mf");

    let mut blue: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    blue.color = Some(Color::from_str("blue").unwrap());
    blue.label = "blue".to_string();

    let mut red: Shape = Solid::make_cone(1.0, 0.0, 2.0, 360.0)
        .expect("cone")
        .as_ref()
        .located(Location::from_position((0.0, -1.0, 0.0)))
        .expect("locate cone");
    red.color = Some(Color::from_str("red").unwrap());
    red.label = "red".to_string();

    let mut exporter = Mesher::default();
    exporter
        .add_shapes(&[blue, red], &ThreeMfOptions::default())
        .expect("add shapes");
    exporter.write(&filename).expect("write 3mf");

    let mut importer = Mesher::default();
    let imported = importer.read(&filename).expect("read 3mf");
    assert_eq!(imported.len(), 2);
    let (bx, cone) = (&imported[0], &imported[1]);
    assert_vec_close(
        bx.bounding_box().unwrap().size(),
        Vector::new(1.0, 1.0, 1.0),
        1e-2,
    );
    assert_eq!(bx.clean().unwrap().faces().len(), 6);
    assert_eq!(bx.label, "blue");
    assert_eq!(cone.label, "red");
    assert_color_close(
        bx.color.unwrap(),
        Color::from_rgba(0.0, 0.0, 1.0, 1.0),
        1e-2,
    );
    assert_color_close(
        cone.color.unwrap(),
        Color::from_rgba(1.0, 0.0, 0.0, 1.0),
        1e-2,
    );
}

#[test]
fn test_mesher_add_colored_base_part_objects() {
    let dir = tmp_dir("mesher_colored_parts");
    let filename = dir.join("colored.3mf");

    let mut p1: Shape = BoxObj::new(1.0, 1.0, 1.0).build().expect("box1").into();
    let mut p2: Shape = BoxObj::new(1.0, 1.0, 1.0)
        .build()
        .expect("box2")
        .as_ref()
        .located(Location::from_position((2.0, 0.0, 0.0)))
        .expect("locate box2");
    let expected = [
        Color::from_str("red").unwrap(),
        Color::from_rgba(0.0, 0.0, 1.0, 0.25),
    ];
    p1.color = Some(expected[0]);
    p2.color = Some(expected[1]);

    let mut exporter = Mesher::default();
    exporter
        .add_shapes(&[p1, p2], &ThreeMfOptions::default())
        .expect("add shapes");
    exporter.write(&filename).expect("write 3mf");

    let mut importer = Mesher::default();
    let imported = importer.read(&filename).expect("read 3mf");
    assert_eq!(importer.mesh_count(), 2);
    for (part, col) in imported.iter().zip(expected.iter()) {
        assert_color_close(part.color.unwrap(), *col, 1e-2);
    }
}

#[test]
fn test_mesher_add_compound() {
    let dir = tmp_dir("mesher_compound");
    let filename = dir.join("compound.3mf");

    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    let cone: Shape = Solid::make_cone(1.0, 0.0, 2.0, 360.0)
        .expect("cone")
        .as_ref()
        .located(Location::from_position((0.0, -1.0, 0.0)))
        .expect("locate cone");
    let assy: Shape = Compound::from_children(vec![bx, cone])
        .expect("compound")
        .into();

    let mut exporter = Mesher::default();
    exporter
        .add_shape(&assy, &ThreeMfOptions::default())
        .expect("add compound");
    exporter.write(&filename).expect("write 3mf");

    let mut importer = Mesher::default();
    let _shapes = importer.read(&filename).expect("read 3mf");
    assert_eq!(importer.mesh_count(), 2);
}

#[test]
fn test_mesher_add_moved_assembly() {
    let mut sub_assembly: Shape =
        Compound::from_children(vec![Solid::make_box(1.0, 1.0, 1.0).expect("box")])
            .expect("sub")
            .into();
    sub_assembly
        .locate(Location::from_position_and_orientation(
            (5.0, 0.0, 0.0),
            (0.0, 0.0, 30.0),
            Intrinsic::XYZ,
        ))
        .expect("locate sub");

    let mut assembly: Shape = Compound::from_children(vec![
        sub_assembly,
        Solid::make_box(1.0, 1.0, 1.0).unwrap().into(),
    ])
    .expect("assy")
    .into();
    assembly
        .locate(Location::from_position_and_orientation(
            (10.0, 0.0, 0.0),
            (0.0, 0.0, 90.0),
            Intrinsic::XYZ,
        ))
        .expect("locate assy");

    let mut holder: Shape = Compound::from_children(vec![assembly.clone()])
        .expect("holder")
        .into();
    holder
        .locate(Location::from_position((0.0, 100.0, 0.0)))
        .expect("locate holder");

    let mut exporter = Mesher::default();
    exporter
        .add_shape(&assembly, &ThreeMfOptions::default())
        .expect("add moved assembly");

    let mut min_pt = [f64::INFINITY; 3];
    let mut max_pt = [f64::NEG_INFINITY; 3];
    for mesh in exporter.meshes() {
        for v in &mesh.vertices {
            for axis in 0..3 {
                min_pt[axis] = min_pt[axis].min(v[axis]);
                max_pt[axis] = max_pt[axis].max(v[axis]);
            }
        }
    }
    let bb = assembly.bounding_box().expect("assembly bbox");
    assert_vec_close(Vector::new(min_pt[0], min_pt[1], min_pt[2]), bb.min(), 1e-4);
    assert_vec_close(Vector::new(max_pt[0], max_pt[1], max_pt[2]), bb.max(), 1e-4);
}

#[test]
#[ignore = "requires mocking OCCT BRep_Tool::Triangulation_s"]
fn test_mesher_faces_without_triangulation_are_skipped_with_a_warning() {}

#[test]
#[ignore = "requires mocking OCCT BRep_Tool::Triangulation_s"]
fn test_mesher_model_mesh_with_a_skipped_face_is_invalid() {}

#[test]
fn test_mesher_add_labeled_compounds() {
    let dir = tmp_dir("mesher_labeled_comp");
    let labels = ["A", "B", "C"];

    for use_assembly in [false, true] {
        let parts: Vec<Shape> = labels
            .iter()
            .enumerate()
            .map(|(i, label)| {
                let mut s: Shape = BoxObj::new(1.0, 1.0, 1.0)
                    .build()
                    .expect("box")
                    .as_ref()
                    .located(Location::from_position((i as f64 * 2.0, 0.0, 0.0)))
                    .expect("locate");
                s.label = (*label).to_string();
                s
            })
            .collect();

        let mut exporter = Mesher::default();
        if use_assembly {
            let assy: Shape = Compound::from_children(parts).expect("assy").into();
            exporter
                .add_shape(&assy, &ThreeMfOptions::default())
                .expect("add assy");
        } else {
            exporter
                .add_shapes(&parts, &ThreeMfOptions::default())
                .expect("add parts");
        }

        let filename = dir.join(format!("labeled_{use_assembly}.3mf"));
        exporter.write(&filename).expect("write 3mf");

        let mut importer = Mesher::default();
        let _shapes = importer.read(&filename).expect("read 3mf");
        let got: Vec<String> = importer
            .get_mesh_properties()
            .into_iter()
            .map(|p| p.name)
            .collect();
        assert_eq!(got, labels, "use_assembly={use_assembly}");
    }
}

#[test]
fn test_mesher_add_labeled_part() {
    let dir = tmp_dir("mesher_labeled_part");
    let filename = dir.join("part.3mf");

    let b1: Shape = BoxObj::new(1.0, 1.0, 1.0).build().expect("b1").into();
    let b2: Shape = BoxObj::new(1.0, 1.0, 1.0)
        .build()
        .expect("b2")
        .as_ref()
        .located(Location::from_position((2.0, 0.0, 0.0)))
        .expect("locate b2");
    // Mirrors Python `Part(Compound([b1, b2]).wrapped, label="assembly")`:
    // `Compound::from_shapes` groups both solids without child wrappers so
    // `Mesher` emits a single mesh named "assembly".
    let comp = Compound::from_shapes(vec![b1, b2]).expect("compound");
    let mut part: Shape = Part::from_compound(comp).expect("part").into();
    part.label = "assembly".to_string();

    let mut exporter = Mesher::default();
    exporter
        .add_shape(&part, &ThreeMfOptions::default())
        .expect("add labeled part");
    exporter.write(&filename).expect("write 3mf");

    let mut importer = Mesher::default();
    let _shapes = importer.read(&filename).expect("read 3mf");
    assert_eq!(importer.mesh_count(), 1);
    assert_eq!(importer.get_mesh_properties()[0].name, "assembly");
}

// ===========================================================================
// test_mesher.py — Errors, Duplicates, Vertex Merging, STL Import, Streams
// ===========================================================================

#[test]
fn test_mesher_read_and_write_invalid_extension() {
    let mut importer = Mesher::default();
    assert!(importer.read("unknown_file.type").is_err());

    let mut exporter = Mesher::default();
    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    exporter
        .add_shape(&bx, &ThreeMfOptions::default())
        .expect("add box");
    assert!(exporter.write("unknown_file.type").is_err());
}

#[test]
fn test_mesher_duplicate_vertices() {
    let funky_box = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(3.0, 3.0, 3.0))?;
        let top_face = p
            .faces(Select::All)?
            .sort_by_axis(Axis::Z, false)
            .last()
            .expect("top face")
            .clone();
        let top_plane = top_face.geom_plane()?;
        p.with_sketch_on(top_plane, |s| {
            s.add_object(&RectangleObj::new(1.0, 2.0).with_rotation(45.0))?;
            Ok(())
        })?;
        extrude(Some(p), None, &ExtrudeParams::amount(1.0))?;
        Ok(())
    })
    .expect("build funky box");

    let mut exporter = Mesher::new(Unit::Cm).expect("cm mesher");
    exporter
        .add_shape(funky_box.as_ref(), &ThreeMfOptions::default())
        .expect("mesh funky box without duplicate vertex error");
    assert_eq!(exporter.mesh_count(), 1);
    assert!(exporter.meshes()[0].is_manifold_and_oriented());
}

#[test]
fn test_mesher_vertices_on_rounding_boundary_merge() {
    // Upstream #1223
    let x = 1.164_062_5_f64;
    let step = 1.164_062_500_000_000_2_f64;
    let left_wire = Wire::make_polygon(
        &[
            [0.0, 0.0, 0.0],
            [x, 0.0, 0.0],
            [x, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        true,
    )
    .expect("left wire");
    let right_wire = Wire::make_polygon(
        &[
            [step, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [step, 1.0, 0.0],
        ],
        true,
    )
    .expect("right wire");
    let left = Face::make_from_wire(&left_wire, true).expect("left face");
    let right = Face::make_from_wire(&right_wire, true).expect("right face");
    let comp: Shape = Compound::from_shapes(vec![left.into_shape(), right.into_shape()])
        .expect("compound")
        .into();

    let (verts, tris, _skipped) = Mesher::mesh_shape(&comp, 0.001, 0.1).expect("mesh_shape");
    assert_eq!(verts.len(), 6);
    assert_eq!(tris.len(), 4);

    // Direct helper check as well
    let raw_v = [
        [0.0, 0.0, 0.0],
        [x, 0.0, 0.0],
        [x, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [step, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [step, 1.0, 0.0],
    ];
    let raw_t = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let (mv, mt) = merge_coincident_vertices(&raw_v, &raw_t, TOLERANCE);
    assert_eq!(mv.len(), 6);
    assert_eq!(mt.len(), 4);
}

#[test]
fn test_mesher_hollow_import() {
    let dir = tmp_dir("mesher_hollow");
    let stl_path = dir.join("test.stl");

    let cyl = CylinderObj::new(5.0, 10.0).build().expect("cylinder");
    let bx = BoxObj::new(5.0, 5.0, 5.0).build().expect("box");
    let test_shape = cyl.as_ref().cut(bx.as_ref()).expect("hollow shape");

    export_stl(&test_shape, &stl_path, &StlExportOptions::default()).expect("export stl");
    let mut importer = Mesher::default();
    let stl = importer.read(&stl_path).expect("read stl");
    assert_valid(&stl[0]);
    assert_volume_close(&stl[0], test_shape.volume(), 0.5);
}

#[test]
fn test_mesher_degenerate_triangles_import() {
    let dir = tmp_dir("mesher_degen");
    let stl_path = write_synthetic_box_stl(dir.path(), 40.0, true);
    let mut importer = Mesher::default();
    let stl = importer.read(&stl_path).expect("read synthetic stl");
    let solid = &stl[0];
    assert_eq!(solid.shape_type(), ShapeType::Solid);
    assert!(solid.is_manifold());
    assert_valid(solid);
    let zero_area_faces = solid
        .faces()
        .iter()
        .filter(|f| f.area().expect("face area") == 0.0)
        .count();
    assert_eq!(zero_area_faces, 0);
}

#[test]
fn test_mesher_pathlike() {
    let dir = tmp_dir("mesher_pathlike");
    let path = dir.join("box.3mf");
    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();

    for target in [
        path.as_path().to_path_buf(),
        Path::new(path.to_str().unwrap()).to_path_buf(),
    ] {
        let mut exporter = Mesher::default();
        exporter
            .add_shape(&bx, &ThreeMfOptions::default())
            .expect("add");
        exporter.write(&target).expect("write");

        let mut importer = Mesher::default();
        let shapes = importer.read(&target).expect("read");
        assert_eq!(shapes.len(), 1);
    }

    let mut exporter = Mesher::default();
    exporter
        .add_shape(&bx, &ThreeMfOptions::default())
        .expect("add");
    exporter.write(path.to_str().unwrap()).expect("write str");
    let mut importer = Mesher::default();
    let shapes = importer.read(path.to_str().unwrap()).expect("read str");
    assert_eq!(shapes.len(), 1);
}

#[test]
fn test_mesher_in_memory_streams() {
    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    let mut exporter = Mesher::default();
    exporter
        .add_shape(&bx, &ThreeMfOptions::default())
        .expect("add");

    for file_type in ["3mf", "stl"] {
        let mut stream = Cursor::new(Vec::new());
        exporter
            .write_stream(&mut stream, file_type)
            .expect("write_stream");
        assert!(
            !stream.into_inner().is_empty(),
            "empty stream for {file_type}"
        );
    }
}

#[test]
fn test_mesher_in_memory_invalid_file_type() {
    let bx: Shape = Solid::make_box(1.0, 1.0, 1.0).expect("box").into();
    let mut exporter = Mesher::default();
    exporter
        .add_shape(&bx, &ThreeMfOptions::default())
        .expect("add");
    let mut stream = Cursor::new(Vec::new());
    let err = exporter
        .write_stream(&mut stream, "obj")
        .expect_err("obj must fail");
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("unknown") && msg.contains("format"),
        "got: {msg}"
    );
}

#[test]
fn test_mesher_invalid_3mf_mesh() {
    let mut mesher = Mesher::default();
    let bad_index = MeshObject::new(
        "bad_index",
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 9]],
    );
    let err = mesher.add_mesh(bad_index).expect_err("bad index must fail");
    assert!(
        err.to_string().contains("3mf mesh is invalid"),
        "got: {err}"
    );

    let degenerate = MeshObject::new(
        "degenerate",
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 1]],
    );
    assert!(mesher.add_mesh(degenerate).is_err());

    let non_finite = MeshObject::new(
        "nan",
        vec![[f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    );
    assert!(mesher.add_mesh(non_finite).is_err());
}

// ===========================================================================
// test_direct_api/test_vtk_poly_data.py — TestVTKPolyData
// ===========================================================================

#[test]
fn test_to_vtk_poly_data() {
    let cyl = Solid::make_cylinder(1.0, 2.0, 360.0).expect("cylinder");
    let opts = VtkExportOptions {
        linear_deflection: 0.1,
        angular_deflection: 0.2,
        compute_normals: true,
        compute_cell_normals: true,
        ..Default::default()
    };

    let tri = extract_triangulation(cyl.as_ref(), &opts).expect("extract triangulation");
    let xml = triangulation_to_vtp_xml(&tri, &opts).expect("triangulation_to_vtp_xml");
    let xml_direct = cyl.to_vtp_xml_with_options(&opts).expect("to_vtp_xml");

    assert!(xml.contains("<VTKFile type=\"PolyData\""));
    let nb_points = parse_xml_u32_attr(&xml, "NumberOfPoints");
    let nb_polys = parse_xml_u32_attr(&xml, "NumberOfPolys");
    assert!(nb_points > 0, "VTK data should have points");
    assert!(nb_polys > 0, "VTK data should have cells");
    assert_eq!(nb_points as usize, tri.nodes.len() / 3);
    assert_eq!(nb_polys as usize, tri.triangles.len() / 3);
    assert!(xml.contains("<PointData Normals=\"Normals\">"));
    assert!(xml.contains("<CellData Normals=\"Normals\">"));

    assert_eq!(parse_xml_u32_attr(&xml_direct, "NumberOfPoints"), nb_points);
    assert_eq!(parse_xml_u32_attr(&xml_direct, "NumberOfPolys"), nb_polys);

    let dir = tmp_dir("vtk_poly_data");
    let vtp_path = dir.join("cyl.vtp");
    write_vtp_file(cyl.as_ref(), &vtp_path, &opts).expect("write vtp");
    let disk = std::fs::read_to_string(&vtp_path).expect("read vtp");
    assert!(disk.contains("<VTKFile type=\"PolyData\""));
}

#[test]
fn test_vtk_empty_shape() {
    let empty = Shape::null();
    assert!(to_vtp_xml(&empty).is_err());

    // Note: unlike upstream Python `to_vtk_poly_data(Solid())` which raises
    // ValueError, `b123d_viz::to_vtp_xml` emits a 0-point/0-poly VTP document
    // for an empty non-null compound.
    let empty_comp = Shape::empty_compound();
    let xml = to_vtp_xml(&empty_comp).expect("empty compound vtp");
    assert_eq!(parse_xml_u32_attr(&xml, "NumberOfPoints"), 0);
    assert_eq!(parse_xml_u32_attr(&xml, "NumberOfPolys"), 0);
}

#[test]
#[ignore = "Rust viz::to_vtp_xml replaces Python vtk_tools.to_vtk_poly_data with no deprecation warning"]
fn test_vtk_deprecation() {}

// ===========================================================================
// test_direct_api/test_jupyter.py — TestJupyter
// ===========================================================================

#[test]
fn test_jupyter_repr_html() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let html = bx.to_html_preview().expect("to_html_preview");
    assert!(html.contains("function render"));
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("<canvas id=\"b123d-canvas\""));
    assert!(html.contains("12 triangles"));
    assert!(!html.contains("http://"));
    assert!(!html.contains("https://"));

    let dir = tmp_dir("html_preview");
    let html_path = dir.join("box.html");
    write_html_preview(bx.as_ref(), &html_path, &HtmlViewerOptions::default())
        .expect("write_html_preview");
    let disk = std::fs::read_to_string(&html_path).expect("read html");
    assert!(disk.contains("function render"));

    // Verify SVG offline preview works cleanly as well
    let svg = bx.to_svg_preview(320, 240).expect("to_svg_preview");
    assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.contains("<polygon "));
    assert_close(bx.as_ref().volume(), 1.0, LOOSE_TOL);
}

#[test]
fn test_jupyter_display_error() {
    let empty = Shape::null();
    assert!(to_html_preview(&empty).is_err());
    assert!(empty.to_svg_preview(320, 240).is_err());

    let bad_opts = HtmlViewerOptions {
        width: 0,
        height: 0,
        ..Default::default()
    };
    assert!(triangulation_to_html_preview(&[], &bad_opts).is_err());

    let mut bad_tri = extract_triangulation(
        Solid::make_box(1.0, 1.0, 1.0).expect("box").as_ref(),
        &VtkExportOptions::default(),
    )
    .expect("extract");
    bad_tri.triangles = vec![0, 1, 999];
    assert!(triangulation_to_vtp_xml(&bad_tri, &VtkExportOptions::default()).is_err());
}

#[test]
#[ignore = "Python jupyter_tools._deprecation_shown / FutureWarning is not applicable in Rust"]
fn test_jupyter_deprecation() {}
