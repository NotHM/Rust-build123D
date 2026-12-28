//! Integration tests ported from:
//! - `build123d tests/test_direct_api/test_empty_shapes.py`
//! - `build123d tests/test_direct_api/test_history.py`
//! - `build123d tests/test_direct_api/test_cad_objects.py`

mod common;

use std::collections::{BTreeMap, HashSet};
use std::f64::consts::TAU;
use std::hash::{Hash, Hasher};

use build123d::builder::ops::generic::{
    bounding_box, chamfer, fillet, mirror, offset, project_to_plane, scale, split, sweep,
    ChamferOptions, OffsetOptions, ScaleFactor, SplitTool, SweepParams,
};
use build123d::builder::ops::part::{
    extrude, loft, revolve, section, thicken, ExtrudeParams, LoftParams, RevolveParams,
    SectionParams, ThickenParams,
};
use build123d::builder::ops::sketch::{make_face, make_hull, trace};
use build123d::io::{
    export_brep, export_gltf, export_step, export_stl, ExportDXF, ExportSVG, Mesher,
};
use build123d::prelude::*;
use build123d::topology::history::{tracked_subshapes, HistoryChain, HistorySide};
use build123d::topology::zero_d::topo_explore_common_vertex;
use common::{
    assert_area_close, assert_close, assert_places, assert_valid, assert_vec_close,
    assert_volume_close, tmp_dir, DEFAULT_TOL, LOOSE_TOL,
};

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn shape_size_tuple(shape: &Shape) -> (f64, f64, f64) {
    let edge_len: f64 = shape.edges().iter().filter_map(|e| e.length().ok()).sum();
    (shape.volume(), shape.area(), edge_len)
}

fn assert_size_close(actual: (f64, f64, f64), expected: (f64, f64, f64), tol: f64) {
    assert_close(actual.0, expected.0, tol);
    assert_close(actual.1, expected.1, tol);
    assert_close(actual.2, expected.2, tol);
}

fn round5(v: f64) -> i64 {
    (v * 100_000.0).round() as i64
}

fn selection_signature(shape: &Shape) -> (String, String, i64, [i64; 3], usize) {
    let c = shape
        .center(CenterOf::Mass)
        .unwrap_or(Vector::new(0.0, 0.0, 0.0));
    let center = [round5(c.x), round5(c.y), round5(c.z)];
    match shape.shape_type() {
        ShapeType::Face => {
            let f = Face::try_from(shape.clone()).expect("Face");
            let gt = f
                .surface_type()
                .map(|g| format!("{g:?}"))
                .unwrap_or_default();
            (
                "Face".into(),
                gt,
                round5(shape.area()),
                center,
                shape.edges().len(),
            )
        }
        ShapeType::Edge => {
            let e = Edge::try_from(shape.clone()).expect("Edge");
            let gt = e.geom_type().map(|g| format!("{g:?}")).unwrap_or_default();
            (
                "Edge".into(),
                gt,
                round5(shape.length()),
                center,
                shape.vertices().len(),
            )
        }
        ShapeType::Solid => (
            "Solid".into(),
            String::new(),
            round5(shape.volume()),
            center,
            shape.faces().len(),
        ),
        _ => ("Vertex".into(), String::new(), 0, center, 0),
    }
}

fn signature_counts(shapes: &[Shape]) -> BTreeMap<(String, String, i64, [i64; 3], usize), usize> {
    let mut counts = BTreeMap::new();
    for s in shapes {
        *counts.entry(selection_signature(s)).or_insert(0) += 1;
    }
    counts
}

// ===========================================================================
// test_direct_api/test_empty_shapes.py
// ===========================================================================

// --- TestEmptyShapeDefinition ---

#[test]
fn empty_shape_definition_what_a_zero_is() {
    let null_shape = Shape::null();
    let empty_comp = Shape::empty_compound();
    let compound = Compound::empty();
    let curve = Curve::empty();
    let sketch = Sketch::empty();
    let part = Part::empty();

    assert!(null_shape.is_empty());
    assert!(null_shape.is_null());

    for (name, s) in [
        ("Compound", empty_comp.clone()),
        ("Compound::empty", compound.as_shape().clone()),
        ("Curve::empty", curve.as_shape().clone()),
        ("Sketch::empty", sketch.as_shape().clone()),
        ("Part::empty", part.as_shape().clone()),
    ] {
        assert!(s.is_empty(), "{name} should be empty");
        assert!(!s.is_null(), "{name} should wrap an empty TopoDS_Compound");
        assert_eq!(s.shape_type(), ShapeType::Compound, "{name} shape_type");
    }

    assert_eq!(Vertex::null().dim(), None);
    assert_eq!(Vertex::origin().expect("origin").dim(), Some(0));
    assert_eq!(Edge::null().dim(), 1);
    assert_eq!(Wire::null().dim(), 1);
    assert_eq!(Face::null().dim(), 2);
    assert_eq!(Shell::null().dim(), 2);
    assert_eq!(Solid::null().dim(), None);
    assert_eq!(Solid::make_box(1.0, 1.0, 1.0).expect("box").dim(), Some(3));
    assert_eq!(Compound::empty().as_shape().dim(), None);
}

#[test]
fn empty_shape_definition_shape_type_is_the_class() {
    assert_eq!(Part::empty().as_shape().shape_type(), ShapeType::Compound);
    assert_eq!(Sketch::empty().as_shape().shape_type(), ShapeType::Compound);
    assert_eq!(Curve::empty().as_shape().shape_type(), ShapeType::Compound);
    assert_eq!(
        Compound::empty().as_shape().shape_type(),
        ShapeType::Compound
    );
    assert_eq!(Solid::null().as_shape().shape_type(), ShapeType::Shape);
    assert_eq!(Face::null().as_shape().shape_type(), ShapeType::Shape);
    assert_eq!(Vertex::null().as_shape().shape_type(), ShapeType::Shape);
}

#[test]
fn empty_shape_definition_vertex_zero_is_not_the_origin() {
    let empty_v = Vertex::null();
    let origin = Vertex::new(0.0, 0.0, 0.0).expect("origin vertex");
    assert!(empty_v.is_empty());
    assert!(!origin.is_empty());
    assert_eq!(origin.x(), 0.0);
    assert_eq!(origin.y(), 0.0);
    assert_eq!(origin.z(), 0.0);
}

#[test]
fn empty_shape_definition_every_zero_has_a_display_repr() {
    assert_eq!(format!("{}", Vertex::null()), "Vertex()");
    assert!(!format!("{:?}", Edge::null()).is_empty());
    assert!(!format!("{:?}", Wire::null()).is_empty());
    assert!(!format!("{:?}", Face::null()).is_empty());
    assert!(!format!("{:?}", Shell::null()).is_empty());
    assert!(!format!("{:?}", Solid::null()).is_empty());
    assert!(!format!("{:?}", Compound::empty()).is_empty());
    assert!(!format!("{:?}", Part::empty()).is_empty());
    assert!(!format!("{:?}", Sketch::empty()).is_empty());
    assert!(!format!("{:?}", Curve::empty()).is_empty());
}

#[test]
fn empty_shape_definition_kernel_empty_is_zero() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let diff = bx.as_shape().cut(&bx).expect("box - box");
    assert!(diff.is_empty());
    let as_part = Part::try_from(diff.clone()).expect("empty compound converts to Part");
    assert!(as_part.as_shape().is_empty());
    let as_comp = Compound::try_from(diff).expect("empty compound converts to Compound");
    assert!(as_comp.as_shape().is_empty());
}

#[test]
#[ignore = "Python-only: mutating wrapped=None and is_null deprecation warning do not exist in Rust"]
fn empty_shape_definition_python_only_wrapped_none_and_is_null_warning() {}

// --- TestEmptyShapeEquality ---

#[test]
fn empty_shape_equality_and_hash() {
    let zeros: Vec<Shape> = vec![
        Shape::empty_compound(),
        Compound::empty().into(),
        Curve::empty().into(),
        Sketch::empty().into(),
        Part::empty().into(),
    ];
    for z in &zeros {
        assert_eq!(z, z);
        assert_eq!(hash_of(z), hash_of(z));
    }

    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    assert_ne!(Solid::null().as_shape(), bx.as_shape());
    assert_ne!(bx.as_shape(), Solid::null().as_shape());
    assert_ne!(Part::empty().as_shape(), bx.as_shape());
}

// --- TestEmptyShapeCopying ---

#[test]
fn empty_shape_copies_are_zero() {
    let zeros: Vec<Shape> = vec![
        Shape::empty_compound(),
        Compound::empty().into(),
        Curve::empty().into(),
        Sketch::empty().into(),
        Part::empty().into(),
        Shape::null(),
    ];
    for z in &zeros {
        let cloned = z.clone();
        let deep = z.deep_copy().expect("deep_copy");
        assert!(cloned.is_empty());
        assert!(deep.is_empty());
        assert_eq!(cloned.is_null(), z.is_null());
        assert_eq!(deep.is_null(), z.is_null());
    }
}

// --- TestEmptyShapePlacement ---

#[test]
fn empty_shape_moving_keeps_the_zero() {
    let loc = Location::from_position_and_orientation(
        (1.0, 2.0, 3.0),
        (10.0, 20.0, 30.0),
        Intrinsic::XYZ,
    );
    let zeros: Vec<Shape> = vec![
        Shape::empty_compound(),
        Compound::empty().into(),
        Curve::empty().into(),
        Sketch::empty().into(),
        Part::empty().into(),
    ];
    for z in &zeros {
        assert!(z.moved(loc).expect("moved").is_empty());
        assert!(z.located(loc).expect("located").is_empty());
        assert!(z.rotated(Axis::Z, 30.0).expect("rotated").is_empty());
        assert!(z
            .translated((1.0, 2.0, 3.0))
            .expect("translated")
            .is_empty());
        assert!(z.mirrored(Some(Plane::xy())).expect("mirrored").is_empty());
        assert!(z.scaled(2.0, None).expect("scaled").is_empty());

        let mut mut_z = z.clone();
        mut_z.move_in_place(loc).expect("move_in_place");
        assert!(mut_z.is_empty());
        mut_z.locate(loc).expect("locate");
        assert!(mut_z.is_empty());
    }
}

#[test]
fn empty_shape_has_no_place() {
    let zeros: Vec<Shape> = vec![
        Shape::empty_compound(),
        Compound::empty().into(),
        Curve::empty().into(),
        Sketch::empty().into(),
        Part::empty().into(),
        Shape::null(),
    ];
    for z in &zeros {
        assert!(z.center_of_mass().is_err());
        assert!(z.center(CenterOf::Mass).is_err());
        assert!(z.center(CenterOf::Geometry).is_err());
        // Rust's location() returns identity for null/empty shapes rather than panicking/erroring.
        assert!(z.location().approx_eq(&Location::identity(), DEFAULT_TOL));
    }
}

// --- TestEmptyShapeQueries ---

#[test]
fn empty_shape_selectors_find_nothing() {
    let zeros: Vec<Shape> = vec![
        Shape::empty_compound(),
        Compound::empty().into(),
        Curve::empty().into(),
        Sketch::empty().into(),
        Part::empty().into(),
    ];
    for z in &zeros {
        assert!(z.vertices().is_empty());
        assert!(z.edges().is_empty());
        assert!(z.wires().is_empty());
        assert!(z.faces().is_empty());
        assert!(z.shells().is_empty());
        assert!(z.solids().is_empty());
    }
    assert!(Compound::empty().top_level_shapes().is_empty());
}

#[test]
fn empty_shape_amounts_are_zero() {
    let zeros: Vec<Shape> = vec![
        Shape::empty_compound(),
        Compound::empty().into(),
        Curve::empty().into(),
        Sketch::empty().into(),
        Part::empty().into(),
    ];
    for z in &zeros {
        assert_eq!(z.volume(), 0.0);
        assert_eq!(z.area(), 0.0);
        assert_eq!(z.length(), 0.0);
        assert_eq!(z.matrix_of_inertia().expect("inertia"), [[0.0; 3]; 3]);
    }
}

#[test]
fn empty_shape_bounding_box_is_empty() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let box_bb = bx.as_shape().bounding_box().expect("box bbox");
    assert!(!box_bb.is_empty());

    let zeros: Vec<Shape> = vec![
        Shape::empty_compound(),
        Compound::empty().into(),
        Curve::empty().into(),
        Sketch::empty().into(),
        Part::empty().into(),
    ];
    for z in &zeros {
        let empty_bb = z.bounding_box().expect("empty bbox");
        assert!(empty_bb.is_empty());
        assert_vec_close(empty_bb.size(), (0.0, 0.0, 0.0), DEFAULT_TOL);
        assert_vec_close(box_bb.add_bbox(&empty_bb).size(), (1.0, 1.0, 1.0), 1e-4);
        assert_vec_close(empty_bb.add_bbox(&box_bb).size(), (1.0, 1.0, 1.0), 1e-4);
    }
}

#[test]
fn empty_shape_validity_clean_and_fix() {
    let zeros: Vec<Shape> = vec![
        Shape::empty_compound(),
        Compound::empty().into(),
        Curve::empty().into(),
        Sketch::empty().into(),
        Part::empty().into(),
    ];
    for z in &zeros {
        assert!(z.is_valid());
        assert!(z.clean().expect("clean").is_empty());
        assert!(z.fix().expect("fix").is_empty());
    }
}

// --- TestEmptyShapeAlgebra ---

#[test]
fn empty_shape_algebra_identity_and_absorption() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let rect = Face::make_rect(1.0, 1.0, &Plane::xy()).expect("rect");
    let wire = Wire::make_rect(1.0, 1.0, Plane::xy()).expect("wire");
    let edge = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).expect("edge");
    let empty = Shape::empty_compound();

    for other in [
        edge.as_shape(),
        wire.as_shape(),
        rect.as_shape(),
        bx.as_shape(),
    ] {
        let other_size = shape_size_tuple(other);
        // Identity for fuse and right-empty cut
        assert_size_close(
            shape_size_tuple(&other.fuse(&empty).expect("other + empty")),
            other_size,
            1e-4,
        );
        assert_size_close(
            shape_size_tuple(&other.cut(&empty).expect("other - empty")),
            other_size,
            1e-4,
        );
        assert_size_close(
            shape_size_tuple(&empty.fuse(other).expect("empty + other")),
            other_size,
            1e-4,
        );
        // Absorption for left-empty cut, common, intersect
        assert!(empty.cut(other).expect("empty - other").is_empty());
        assert!(empty.common(other).expect("empty & other").is_empty());
        assert!(other.common(&empty).expect("other & empty").is_empty());
        assert!(empty.intersect(other).expect("empty intersect").is_empty());
        assert!(other.intersect(&empty).expect("intersect empty").is_empty());
    }

    assert!(empty.fuse(&empty).expect("empty + empty").is_empty());
}

#[test]
fn empty_shape_boolean_leaving_nothing_returns_empty() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let apart = bx.as_shape().translated((5.0, 0.0, 0.0)).expect("apart");
    let rect = Face::make_rect(1.0, 1.0, &Plane::xy()).expect("rect");
    let apart_rect = rect
        .as_shape()
        .translated((5.0, 0.0, 0.0))
        .expect("apart rect");

    let zero_cut = bx.as_shape().cut(&bx).expect("box - box");
    let zero_common = bx.as_shape().common(&apart).expect("box & apart");
    let zero_rect = rect.as_shape().cut(&rect).expect("rect - rect");
    let zero_face_common = rect
        .as_shape()
        .common(&apart_rect)
        .expect("rect & apart_rect");

    assert!(zero_cut.is_empty());
    assert!(zero_common.is_empty());
    assert!(zero_rect.is_empty());
    assert!(zero_face_common.is_empty());

    // Zero carries on through subsequent operations
    assert!(zero_cut.cut(&apart).expect("zero - apart").is_empty());
    assert!(zero_cut.common(&apart).expect("zero & apart").is_empty());
    assert_volume_close(&zero_cut.fuse(&apart).expect("zero + apart"), 1.0, 1e-4);
}

#[test]
fn empty_shape_intersect_finds_nothing() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let apart = bx.as_shape().translated((5.0, 0.0, 0.0)).expect("apart");
    let empty = Solid::null();

    assert!(bx
        .as_shape()
        .intersect(&apart)
        .expect("disjoint")
        .is_empty());
    assert!(bx
        .as_shape()
        .intersect(&empty)
        .expect("rhs empty")
        .is_empty());
    assert!(empty
        .as_shape()
        .intersect(&bx)
        .expect("lhs empty")
        .is_empty());
    let self_int = bx.as_shape().intersect(&bx).expect("self intersect");
    assert_eq!(self_int.solids().len(), 1);
}

// --- TestEmptyShapeGeometryQueries ---

#[test]
fn empty_vertex_has_no_coordinates() {
    let v = Vertex::null();
    assert!(v.try_coords().is_err());
    assert!(v.try_to_vector().is_err());
    assert!(v.tolerance().is_err());
}

#[test]
fn empty_face_without_a_surface() {
    let f = Face::null();
    assert!(f.outer_wire().is_err());
    assert!(f.normal_at(0.5, 0.5).is_err());
    assert!(f.surface_type().is_err());
    assert!(f.geom_plane().is_err());
    assert!(f.inner_wires().is_err() || f.inner_wires().expect("empty inner").is_empty());
}

#[test]
fn empty_oriented_bounding_box() {
    let empty_obb = Shape::empty_compound()
        .oriented_bounding_box()
        .expect("empty obb");
    assert!(empty_obb.is_empty());
    assert_vec_close(empty_obb.size(), (0.0, 0.0, 0.0), DEFAULT_TOL);
    assert!(empty_obb.plane().approx_eq(Plane::xy(), DEFAULT_TOL));

    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let box_obb = bx.as_shape().oriented_bounding_box().expect("box obb");
    assert!(!box_obb.is_empty());
}

// --- TestEmptyShapeBuilders ---

#[test]
fn empty_builder_gives_the_zero() {
    let part = BuildPart::build(|p| {
        assert!(p.part()?.is_empty());
        assert_eq!(p.faces(Select::All)?.len(), 0);
        Ok(())
    })
    .expect("empty BuildPart");
    assert!(part.as_shape().is_empty());

    let sketch = BuildSketch::build(|_s| Ok(())).expect("empty BuildSketch");
    assert!(sketch.as_shape().is_empty());

    let curve = BuildLine::build(|_l| Ok(())).expect("empty BuildLine");
    assert!(curve.as_shape().is_empty());
}

#[test]
fn builder_subtracting_everything_leaves_the_zero() {
    let part = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(1.0, 1.0, 1.0))?;
        p.add_object_with_mode(&BoxObj::new(2.0, 2.0, 2.0), Mode::Subtract)?;
        Ok(())
    })
    .expect("subtract all");
    assert!(part.as_shape().is_empty());
}

#[test]
fn builder_first_removal_is_an_error() {
    let sub_res = BuildPart::build(|p| {
        p.add_object_with_mode(&BoxObj::new(1.0, 1.0, 1.0), Mode::Subtract)?;
        Ok(())
    });
    assert!(sub_res.is_err(), "first Subtract should fail");

    let int_res = BuildPart::build(|p| {
        p.add_object_with_mode(&BoxObj::new(1.0, 1.0, 1.0), Mode::Intersect)?;
        Ok(())
    });
    assert!(int_res.is_err(), "first Intersect should fail");
}

#[test]
fn nested_empty_sketch_adds_nothing() {
    let part = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(1.0, 1.0, 1.0))?;
        p.with_sketch(|_s| Ok(()))?;
        Ok(())
    })
    .expect("nested empty sketch");
    assert_volume_close(part.as_shape(), 1.0, 1e-4);
}

// --- TestEmptyShapeOperations ---

#[test]
fn operations_on_empty_shapes() {
    let line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).expect("line");
    let empty_part = Part::empty();
    let empty_sketch = Sketch::empty();
    let empty_curve = Curve::empty();
    let empty_shape = Shape::empty_compound();

    // Operations that accept explicit empty slices / shapes
    assert!(make_face(None, Some(&[]), Mode::Add)
        .expect("make_face empty")
        .as_shape()
        .is_empty());
    assert!(
        make_face(None, Some(&[empty_curve.as_shape().clone()]), Mode::Add)
            .expect("make_face empty curve")
            .as_shape()
            .is_empty()
    );
    assert!(make_hull(None, Some(&[]), Mode::Add)
        .expect("make_hull empty")
        .as_shape()
        .is_empty());
    assert!(trace(None, Some(&[]), 1.0, Mode::Add)
        .expect("trace empty")
        .as_shape()
        .is_empty());
    assert!(trace(
        None,
        Some(&[empty_curve.as_shape().clone()]),
        1.0,
        Mode::Add
    )
    .expect("trace empty curve")
    .as_shape()
    .is_empty());

    // Generic ops on explicit empty shapes
    let mut part_target = empty_part.clone();
    assert!(offset(
        &mut part_target,
        Some(&[empty_part.clone().into()]),
        &OffsetOptions::new(1.0)
    )
    .expect("offset empty part")
    .is_empty());

    let mut sketch_target = empty_sketch.clone();
    assert!(offset(
        &mut sketch_target,
        Some(&[empty_sketch.clone().into()]),
        &OffsetOptions::new(1.0)
    )
    .expect("offset empty sketch")
    .is_empty());

    assert!(mirror(
        &mut Part::empty(),
        Some(&[empty_part.clone().into()]),
        Plane::xy(),
        Mode::Replace
    )
    .expect("mirror empty")
    .is_empty());

    assert!(scale(
        &mut Part::empty(),
        Some(&[empty_part.clone().into()]),
        ScaleFactor::Uniform(2.0),
        None,
        Mode::Replace
    )
    .expect("scale empty")
    .is_empty());

    assert!(split(
        &mut Part::empty(),
        Some(&[empty_part.clone().into()]),
        &[SplitTool::Plane(Plane::xy())],
        Keep::Top,
        Mode::Replace
    )
    .expect("split empty")
    .is_empty());

    assert!(project_to_plane(
        &mut Sketch::empty(),
        &[Face::null().into()],
        Plane::xy(),
        Mode::Replace
    )
    .expect("project_to_plane empty")
    .is_empty());

    assert!(bounding_box(
        &mut Part::empty(),
        Some(&[empty_part.clone().into()]),
        Mode::Replace
    )
    .expect("bounding_box empty")
    .is_empty());

    assert!(section(
        None,
        Some(&empty_shape),
        &SectionParams::by_plane(Plane::xy())
    )
    .expect("section empty")
    .as_shape()
    .is_empty());
    assert!(extrude(None, Some(&[]), &ExtrudeParams::amount(1.0))
        .expect("extrude empty")
        .as_shape()
        .is_empty());
    assert!(
        revolve(None, Some(&[]), &RevolveParams::new(Axis::X, 360.0))
            .expect("revolve empty")
            .as_shape()
            .is_empty()
    );
    assert!(
        thicken(None, Some(&empty_shape), &ThickenParams::amount(1.0))
            .expect("thicken empty")
            .as_shape()
            .is_empty()
    );
    assert!(sweep(
        &mut Part::empty(),
        &[empty_sketch.clone().into()],
        line.as_shape(),
        &SweepParams::new()
    )
    .expect("sweep empty")
    .is_empty());
    assert!(loft(
        None,
        Some(&[Face::null().into(), Face::null().into()]),
        &LoftParams::default()
    )
    .expect("loft empty")
    .as_shape()
    .is_empty());
}

#[test]
fn operations_that_need_something() {
    let rect = Face::make_rect(1.0, 1.0, &Plane::xy()).expect("rect");
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");

    assert!(fillet(&mut Part::empty(), &[], 1.0).is_err());
    assert!(chamfer(&mut Part::empty(), &[], ChamferOptions::symmetric(1.0)).is_err());
    assert!(sweep(
        &mut Part::empty(),
        &[rect.clone().into()],
        Curve::empty().as_shape(),
        &SweepParams::new()
    )
    .is_err());
    assert!(bx
        .as_shape()
        .split_by_shape(Face::null(), Keep::Top)
        .is_err());
    // Loft through one real section and one empty section has only one section
    assert!(loft(
        None,
        Some(&[rect.into(), Face::null().into()]),
        &LoftParams::default()
    )
    .is_err());
}

#[test]
fn split_sides_that_have_nothing() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let beyond = Plane::xy().offset(5.0);

    assert!(bx
        .as_shape()
        .split_by_plane(&beyond, Keep::Top)
        .expect("split top empty")
        .is_empty());
    let (top, bottom) = bx
        .as_shape()
        .split_by_plane_both(&beyond)
        .expect("split both");
    assert!(top.is_empty());
    assert_volume_close(&bottom, 1.0, 1e-4);

    assert!(Solid::null()
        .as_shape()
        .split_by_plane(&beyond, Keep::Top)
        .expect("empty split top")
        .is_empty());
    assert!(Solid::null()
        .as_shape()
        .split_by_plane(&beyond, Keep::All)
        .expect("empty split all")
        .is_empty());
}

#[test]
fn trim_and_common_vertex_find_nothing() {
    let line = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).expect("line");
    let apart = Edge::make_line((0.0, 5.0, 0.0), (1.0, 5.0, 0.0)).expect("apart");
    assert!(topo_explore_common_vertex(&line, &apart)
        .expect("common vertex")
        .is_none());
}

// --- TestEmptyShapeExport ---

#[test]
fn exporters_refuse_a_zero() {
    let dir = tmp_dir("empty_export");
    let empty = Shape::empty_compound();

    assert!(export_step(&empty, dir.join("z.step"), &StepExportOptions::default()).is_err());
    assert!(export_stl(&empty, dir.join("z.stl"), &StlExportOptions::default()).is_err());
    assert!(export_brep(&empty, dir.join("z.brep"), &BrepFormatOptions::default()).is_err());
    assert!(export_gltf(&empty, dir.join("z.gltf"), &GltfExportOptions::default()).is_err());

    let mut mesher = Mesher::new(Unit::Mm).expect("mesher");
    assert!(mesher
        .add_shape(&empty, &ThreeMfOptions::default())
        .is_err());

    let mut svg = ExportSVG::new(SvgOptions::default()).expect("svg");
    assert!(svg.add_shape(&empty, "", false).is_err());

    let mut dxf = ExportDXF::new(DxfExportOptions::default()).expect("dxf");
    assert!(dxf.add_shape(&empty, "").is_err());
}

// --- TestEmptyShapeContainers ---

#[test]
fn compound_of_nothing_is_nothing() {
    assert!(Compound::from_shapes(Vec::<Shape>::new())
        .expect("empty vec")
        .is_empty());
    assert!(
        Compound::from_shapes([Shape::empty_compound(), Solid::null().into()])
            .expect("empty items")
            .is_empty()
    );
    assert!(Compound::from_children(Vec::<Shape>::new())
        .expect("empty children")
        .is_empty());
}

#[test]
fn zeros_add_nothing_to_a_compound() {
    let bx = Solid::make_box(1.0, 1.0, 1.0).expect("box");
    let mixed = Compound::from_shapes([Shape::empty_compound(), bx.into(), Face::null().into()])
        .expect("mixed compound");
    assert!(!mixed.is_empty());
    assert_eq!(mixed.solids().len(), 1);
    assert_volume_close(mixed.as_shape(), 1.0, 1e-4);
}

// ===========================================================================
// test_direct_api/test_history.py
// ===========================================================================

#[test]
fn history_boolean_records_untouched_modified_removed_and_generated() {
    let bx = Solid::make_box(10.0, 10.0, 10.0).expect("box");
    let faces = bx.as_shape().faces();
    let top = faces
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top face");

    // Cylinder standing on top of the box
    let cyl = Solid::make_cylinder_on_plane(
        2.0,
        5.0,
        Plane::from_normal((5.0, 5.0, 10.0), (0.0, 0.0, 1.0)).expect("plane"),
        360.0,
    )
    .expect("cylinder");

    let (fused, history) = bx.as_shape().fuse_with_history(&cyl).expect("fuse");
    assert!(!history.is_null());
    assert_eq!(history.modified(&top).expect("modified top").len(), 1);

    for side in faces.filter_by_axis(Axis::Z, 1.0).iter() {
        let side_c = side.as_shape().center(CenterOf::Mass).expect("side center");
        if (side_c.z - 5.0).abs() < 1e-3 {
            assert!(history.modified(side).expect("side modified").is_empty());
            assert!(!history.is_removed(side));
        }
    }

    let bottom_cap = cyl
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .first()
        .cloned()
        .expect("bottom cap");
    assert!(history.is_removed(&bottom_cap));
    assert!(history.generated(&top).expect("generated top").is_empty());
    assert_valid(&fused);

    // Cylinder passing through the box generates circular intersection edges
    let through_cyl = Solid::make_cylinder_on_plane(
        2.0,
        20.0,
        Plane::from_normal((5.0, 5.0, -5.0), (0.0, 0.0, 1.0)).expect("plane"),
        360.0,
    )
    .expect("through cylinder");
    let (_through, through_hist) = bx
        .as_shape()
        .fuse_with_history(&through_cyl)
        .expect("through fuse");
    assert!(!through_hist
        .generated(&top)
        .expect("generated top")
        .is_empty());
    assert_eq!(through_hist.modified(&top).expect("modified top").len(), 1);
}

#[test]
fn history_clean_is_merged_into_the_boolean() {
    let bx = Solid::make_box(10.0, 10.0, 10.0).expect("box");
    let slab = Solid::make_box_on_plane(
        10.0,
        10.0,
        5.0,
        Plane::from_normal((0.0, 0.0, 10.0), (0.0, 0.0, 1.0)).expect("plane"),
    )
    .expect("slab");
    let side = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::X, false)
        .first()
        .cloned()
        .expect("x min side");

    let (fused, h_bool) = {
        let _guard = SkipClean::enter();
        bx.as_shape().fuse_with_history(&slab).expect("fuse")
    };
    let (cleaned, h_clean) = fused.clean_with_history().expect("clean");
    assert_valid(&cleaned);

    let mut chain = h_bool.into_chain();
    chain.push(h_clean);
    let merged = chain.modified_typed::<Face>(&side).expect("merged faces");
    assert_eq!(merged.len(), 1);
    assert_area_close(merged[0].as_shape(), 150.0, 1e-3);
}

#[test]
fn history_trace_answers_from_the_result_side() {
    let bx = Solid::make_box(10.0, 10.0, 10.0).expect("box");
    let cyl = Solid::make_cylinder_on_plane(
        2.0,
        20.0,
        Plane::from_normal((5.0, 5.0, -5.0), (0.0, 0.0, 1.0)).expect("plane"),
        360.0,
    )
    .expect("cylinder");
    let (fused, history) = bx.as_shape().fuse_with_history(&cyl).expect("fuse");
    let trace = history.trace([bx.as_shape()]).expect("trace");

    let (mut untouched, mut modified, mut generated, mut other) = (0, 0, 0, 0);
    for face in fused.faces().iter() {
        if trace.is_untouched(face) {
            untouched += 1;
        } else if trace.is_modified(face) {
            modified += 1;
        } else if trace.is_generated(face) {
            generated += 1;
        } else {
            other += 1;
        }
    }
    assert_eq!((untouched, modified, generated, other), (4, 2, 0, 4));

    let gen_edges: Vec<Edge> = fused
        .edges()
        .iter()
        .filter(|e| trace.is_generated(*e))
        .cloned()
        .collect();
    assert!(gen_edges.len() >= 2);
    assert!(gen_edges
        .iter()
        .all(|e| e.geom_type().ok() == Some(GeomType::Circle)));
}

#[test]
fn history_unsupported_types_are_not_tracked() {
    let bx = Solid::make_box(10.0, 10.0, 10.0).expect("box");
    let top = bx
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top face");
    let wire = top.outer_wire().expect("outer wire");
    let history = ShapeHistory::empty();
    assert!(history.modified(&wire).expect("modified wire").is_empty());
    assert!(history.generated(&wire).expect("generated wire").is_empty());
    assert!(!history.is_removed(&wire));
}

#[test]
fn history_helpers_and_chain() {
    let bx = Solid::make_box(10.0, 10.0, 10.0).expect("box");
    let subs = tracked_subshapes([bx.as_shape(), &Shape::null()]).expect("tracked_subshapes");
    assert_eq!(subs.len(), 8 + 12 + 6 + 1);

    let mut chain = HistoryChain::new();
    assert!(chain.is_empty());
    chain.push(ShapeHistory::empty());
    assert_eq!(chain.len(), 1);
    chain.merge(HistoryChain::from_histories(vec![ShapeHistory::empty()]));
    assert_eq!(chain.len(), 2);

    let bx_shape = bx.as_shape();
    let cyl = Solid::make_cylinder_on_plane(
        2.0,
        5.0,
        Plane::from_normal((5.0, 5.0, 10.0), (0.0, 0.0, 1.0)).expect("plane"),
        360.0,
    )
    .expect("cyl");
    let (_fused, hist) = bx_shape.fuse_with_history(&cyl).expect("fuse");
    let side = bx_shape
        .faces()
        .filter_by_axis(Axis::X, 1.0)
        .first()
        .cloned()
        .expect("side");
    let origin = hist.origin_of(&side).expect("origin");
    assert_eq!(origin.side(), Some(HistorySide::Before));
    assert!(!origin.is_last());
    assert!(!origin.is_new());
}

#[test]
fn history_recorded_placements_preserve_last_and_new_geometry() {
    let bx = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(10.0, 10.0, 10.0))?;
        Ok(())
    })
    .expect("box part");
    let cyl = BuildPart::build(|p| {
        p.add_object(&CylinderObj::new(2.0, 20.0))?;
        Ok(())
    })
    .expect("cyl part");
    let (recorded, hist) = bx.as_shape().cut_with_history(cyl.as_shape()).expect("cut");

    let faces: Vec<Shape> = recorded
        .faces()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    let edges: Vec<Shape> = recorded
        .edges()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    let verts: Vec<Shape> = recorded
        .vertices()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    let solids: Vec<Shape> = recorded
        .solids()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();

    let last_faces = hist.filter_last(&faces).expect("last faces");
    let new_faces = hist.filter_new(&faces).expect("new faces");
    let last_edges = hist.filter_last(&edges).expect("last edges");
    let new_edges = hist.filter_new(&edges).expect("new edges");
    let last_verts = hist.filter_last(&verts).expect("last verts");
    let new_verts = hist.filter_new(&verts).expect("new verts");
    let last_solids = hist.filter_last(&solids).expect("last solids");
    let new_solids = hist.filter_new(&solids).expect("new solids");

    assert_eq!(last_faces.len(), 1);
    assert_eq!(new_faces.len(), 0);
    assert_eq!(new_edges.len(), 2);

    // Relocation keeps matching geometry signatures when inverted back
    let loc = Location::from_position_and_orientation(
        (12.0, -8.0, 5.0),
        (13.0, 0.0, 29.0),
        Intrinsic::XYZ,
    );
    let inv = loc.inverse();
    let restore = |items: &[Shape]| -> Vec<Shape> {
        items
            .iter()
            .map(|s| s.moved(loc).expect("move").moved(inv).expect("restore"))
            .collect()
    };

    assert_eq!(
        signature_counts(&restore(&last_faces)),
        signature_counts(&last_faces)
    );
    assert_eq!(
        signature_counts(&restore(&new_faces)),
        signature_counts(&new_faces)
    );
    assert_eq!(
        signature_counts(&restore(&last_edges)),
        signature_counts(&last_edges)
    );
    assert_eq!(
        signature_counts(&restore(&new_edges)),
        signature_counts(&new_edges)
    );
    assert_eq!(
        signature_counts(&restore(&last_verts)),
        signature_counts(&last_verts)
    );
    assert_eq!(
        signature_counts(&restore(&new_verts)),
        signature_counts(&new_verts)
    );
    assert_eq!(
        signature_counts(&restore(&last_solids)),
        signature_counts(&last_solids)
    );
    assert_eq!(
        signature_counts(&restore(&new_solids)),
        signature_counts(&new_solids)
    );
}

#[test]
#[ignore = "Rust Shape does not store an implicit _history field; history is returned explicitly by *_with_history"]
fn history_deep_copy_drops_implicit_record() {}

// --- TestAlgebraSelect ---

#[test]
fn algebra_select_fused_sketch() {
    let r1 = Face::make_rect(8.0, 2.0, &Plane::xy()).expect("rect 8x2");
    let r2 = Face::make_rect(2.0, 8.0, &Plane::xy()).expect("rect 2x8");
    let (cross, hist) = r1.as_shape().fuse_with_history(&r2).expect("fuse cross");

    let verts: Vec<Shape> = cross
        .vertices()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    let edges: Vec<Shape> = cross
        .edges()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();

    let new_verts = hist.filter_new(&verts).expect("new vertices");
    let last_verts = hist.filter_last(&verts).expect("last vertices");
    let new_edges = hist.filter_new(&edges).expect("new edges");
    let last_edges = hist.filter_last(&edges).expect("last edges");

    assert_eq!(new_verts.len(), 4);
    assert_eq!(last_verts.len(), 8);
    assert_eq!(new_edges.len(), 0);
    assert_eq!(last_edges.len(), 6);

    for v_shape in &new_verts {
        let v = Vertex::try_from(v_shape.clone()).expect("vertex");
        assert_close(v.x().abs(), 1.0, 1e-4);
        assert_close(v.y().abs(), 1.0, 1e-4);
    }
}

#[test]
fn algebra_select_fused_part() {
    let bx = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(10.0, 10.0, 10.0))?;
        Ok(())
    })
    .expect("box");
    let cyl = BuildPart::build(|p| {
        p.with_locations(vec![Location::from_position((0.0, 0.0, 5.0))], |p| {
            p.add_object(&CylinderObj::new(2.0, 5.0).with_align((
                Align::Center,
                Align::Center,
                Align::Min,
            )))
        })?;
        Ok(())
    })
    .expect("cyl");

    let (part, hist) = bx
        .as_shape()
        .fuse_with_history(cyl.as_shape())
        .expect("fuse");
    let faces: Vec<Shape> = part
        .faces()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    let last_faces = hist.filter_last(&faces).expect("last faces");
    assert_eq!(last_faces.len(), 2);
    for f in &last_faces {
        assert!(f.center(CenterOf::Mass).expect("center").z > 5.0);
    }
}

#[test]
fn algebra_select_cut_and_intersected_parts() {
    let bx = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(10.0, 10.0, 10.0))?;
        Ok(())
    })
    .expect("box");
    let cyl = BuildPart::build(|p| {
        p.add_object(&CylinderObj::new(1.0, 20.0))?;
        Ok(())
    })
    .expect("cyl");

    let (holed, cut_hist) = bx.as_shape().cut_with_history(cyl.as_shape()).expect("cut");
    let holed_faces: Vec<Shape> = holed
        .faces()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    let holed_edges: Vec<Shape> = holed
        .edges()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    let last_faces = cut_hist.filter_last(&holed_faces).expect("last faces");
    let new_edges = cut_hist.filter_new(&holed_edges).expect("new edges");
    assert_eq!(last_faces.len(), 1);
    assert_eq!(
        Face::try_from(last_faces[0].clone())
            .expect("face")
            .surface_type()
            .expect("surface type"),
        GeomType::Cylinder
    );
    assert_eq!(new_edges.len(), 2);

    let bar_tool = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(30.0, 2.0, 2.0))?;
        Ok(())
    })
    .expect("bar tool");
    let (bar, common_hist) = bx
        .as_shape()
        .common_with_history(bar_tool.as_shape())
        .expect("common");
    let bar_faces: Vec<Shape> = bar.faces().into_vec().into_iter().map(Into::into).collect();
    assert_eq!(common_hist.filter_last(&bar_faces).expect("last").len(), 4);
    assert_eq!(common_hist.filter_new(&bar_faces).expect("new").len(), 0);
}

#[test]
fn algebra_select_chained_operations_report_the_last_one() {
    let bx = BuildPart::build(|p| {
        p.add_object(&BoxObj::new(10.0, 10.0, 10.0))?;
        Ok(())
    })
    .expect("box");
    let cyl = BuildPart::build(|p| {
        p.with_locations(vec![Location::from_position((0.0, 0.0, 5.0))], |p| {
            p.add_object(&CylinderObj::new(1.0, 5.0).with_align((
                Align::Center,
                Align::Center,
                Align::Min,
            )))
        })?;
        Ok(())
    })
    .expect("cyl");
    let sph = BuildPart::build(|p| {
        p.with_locations(vec![Location::from_position((5.0, 0.0, 0.0))], |p| {
            p.add_object(&SphereObj::new(1.0))
        })?;
        Ok(())
    })
    .expect("sphere");

    let two = bx.as_shape().fuse(cyl.as_shape()).expect("box + cyl");
    let (three, last_hist) = two.fuse_with_history(sph.as_shape()).expect("two + sphere");
    let faces: Vec<Shape> = three
        .faces()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    let last_faces = last_hist.filter_last(&faces).expect("last faces");
    assert_eq!(last_faces.len(), 1);
    assert_eq!(
        Face::try_from(last_faces[0].clone())
            .expect("face")
            .surface_type()
            .expect("surface type"),
        GeomType::Sphere
    );
}

#[test]
fn algebra_select_multi_piece_left_operand() {
    let r1 = Face::make_rect(2.0, 2.0, &Plane::xy()).expect("r1");
    let r2 = r1.as_shape().translated((5.0, 0.0, 0.0)).expect("r2");
    let two = r1.as_shape().fuse(&r2).expect("two");
    let bar = Face::make_rect(1.0, 4.0, &Plane::xy())
        .expect("bar")
        .as_shape()
        .translated((5.0, 0.0, 0.0))
        .expect("moved bar");

    let (plus, hist) = two.fuse_with_history(&bar).expect("fuse plus");
    let faces: Vec<Shape> = plus
        .faces()
        .into_vec()
        .into_iter()
        .map(Into::into)
        .collect();
    assert_eq!(faces.len(), 2);
    assert_eq!(hist.filter_last(&faces).expect("last faces").len(), 1);
}

// ===========================================================================
// test_direct_api/test_cad_objects.py
// ===========================================================================

fn make_test_circle() -> Edge {
    let plane = Plane::from_normal((1.0, 2.0, 3.0), (0.0, 0.0, 1.0)).expect("plane");
    Edge::make_circle(2.0, plane, 0.0, 360.0).expect("circle edge")
}

fn make_test_ellipse() -> Edge {
    let plane = Plane::from_normal((1.0, 2.0, 3.0), (0.0, 0.0, 1.0)).expect("plane");
    Edge::make_ellipse(4.0, 2.0, plane, 0.0, 360.0).expect("ellipse edge")
}

#[test]
fn cad_objects_edge_wrapper_center() {
    let e = make_test_circle();
    assert_vec_close(
        e.as_shape().center(CenterOf::Mass).expect("center"),
        (1.0, 2.0, 3.0),
        LOOSE_TOL,
    );
}

#[test]
fn cad_objects_edge_wrapper_ellipse_center() {
    let e = make_test_ellipse();
    let w = Wire::make_wire(&[e]).expect("wire from ellipse");
    let f = Face::make_from_wire(&w, true).expect("face from ellipse");
    assert_vec_close(
        f.as_shape().center(CenterOf::Mass).expect("center"),
        (1.0, 2.0, 3.0),
        LOOSE_TOL,
    );
}

#[test]
fn cad_objects_edge_wrapper_make_circle() {
    let half = Edge::make_circle(10.0, Plane::xy(), 0.0, 180.0).expect("half circle");
    assert_vec_close(
        half.start_point().expect("start"),
        (10.0, 0.0, 0.0),
        LOOSE_TOL,
    );
    assert_vec_close(half.end_point().expect("end"), (-10.0, 0.0, 0.0), LOOSE_TOL);
}

#[test]
fn cad_objects_edge_wrapper_make_tangent_arc() {
    let arc = Edge::make_tangent_arc((1.0, 1.0), (0.0, 1.0), (2.0, 1.0)).expect("tangent arc");
    assert_vec_close(
        arc.start_point().expect("start"),
        (1.0, 1.0, 0.0),
        LOOSE_TOL,
    );
    assert_vec_close(arc.end_point().expect("end"), (2.0, 1.0, 0.0), LOOSE_TOL);
    assert_vec_close(
        arc.tangent_at(0.0, PositionMode::Parameter).expect("t=0"),
        (0.0, 1.0, 0.0),
        LOOSE_TOL,
    );
    assert_vec_close(
        arc.tangent_at(0.5, PositionMode::Parameter).expect("t=0.5"),
        (1.0, 0.0, 0.0),
        LOOSE_TOL,
    );
    assert_vec_close(
        arc.tangent_at(1.0, PositionMode::Parameter).expect("t=1"),
        (0.0, -1.0, 0.0),
        LOOSE_TOL,
    );
}

#[test]
fn cad_objects_edge_wrapper_make_ellipse_variants() {
    for (x_r, y_r, a1, a2) in [
        (20.0, 10.0, -75.0_f64, 90.0_f64),
        (10.0, 20.0, 0.0_f64, 45.0_f64),
        (20.0, 20.0, 15.0_f64, 60.0_f64),
    ] {
        let e = Edge::make_ellipse(x_r, y_r, Plane::xy(), a1, a2).expect("ellipse arc");
        let start = (
            x_r * a1.to_radians().cos(),
            y_r * a1.to_radians().sin(),
            0.0,
        );
        let end = (
            x_r * a2.to_radians().cos(),
            y_r * a2.to_radians().sin(),
            0.0,
        );
        assert_vec_close(e.start_point().expect("start"), start, LOOSE_TOL);
        assert_vec_close(e.end_point().expect("end"), end, LOOSE_TOL);
    }
}

#[test]
fn cad_objects_face_wrapper_make_rect() {
    let f = Face::make_rect(10.0, 10.0, &Plane::xy()).expect("rect face");
    assert_vec_close(
        f.normal_at(0.5, 0.5).expect("normal"),
        (0.0, 0.0, 1.0),
        LOOSE_TOL,
    );
}

#[test]
fn cad_objects_translate() {
    let plane = Plane::from_normal((1.0, 2.0, 3.0), (0.0, 0.0, 1.0)).expect("plane");
    let e = Edge::make_circle(2.0, plane, 0.0, 360.0).expect("circle");
    let e2 = e.as_shape().translated((0.0, 0.0, 1.0)).expect("translate");
    assert_vec_close(
        e2.center(CenterOf::Mass).expect("center"),
        (1.0, 2.0, 4.0),
        LOOSE_TOL,
    );
}

#[test]
fn cad_objects_vertices() {
    let e = Edge::make_line((0.0, 0.0, 0.0), (1.0, 1.0, 0.0)).expect("line");
    assert_eq!(e.as_shape().vertices().len(), 2);
}

#[test]
fn cad_objects_edge_and_wire_radius() {
    let e0 = Edge::make_circle(2.4, Plane::xy(), 0.0, 360.0).expect("circle");
    assert_places(e0.radius().expect("e0 radius"), 2.4, 7);

    let tilted = Plane::from_normal((5.0, 6.0, 7.0), (1.0, 1.0, 1.0)).expect("tilted");
    let e1 = Edge::make_circle(1.8, tilted, 20.0, 30.0).expect("arc");
    assert_places(e1.radius().expect("e1 radius"), 1.8, 7);

    let e2 = Edge::make_ellipse(10.0, 20.0, Plane::xy(), 0.0, 360.0).expect("ellipse");
    assert!(e2.radius().is_err(), "ellipse has no single radius");

    let w0_plane = Plane::from_normal((1.0, 2.0, 3.0), (-1.0, 0.0, 1.0)).expect("w0 plane");
    let w0 = Wire::make_circle(10.0, w0_plane).expect("wire circle");
    assert_places(w0.radius().expect("w0 radius"), 10.0, 7);

    let rad = 2.3;
    let w1_plane = Plane::from_normal((7.0, 8.0, 0.0), (1.0, 0.5, 0.1)).expect("w1 plane");
    let w1 = Wire::make_wire(&[
        Edge::make_circle(rad, w1_plane, 0.0, 10.0).expect("arc 1"),
        Edge::make_circle(rad, w1_plane, 10.0, 25.0).expect("arc 2"),
        Edge::make_circle(rad, w1_plane, 25.0, 230.0).expect("arc 3"),
    ])
    .expect("multi-arc wire");
    assert_places(w1.radius().expect("w1 radius"), rad, 7);

    let w2 = Wire::make_polygon(
        &[
            Vector::new(-1.0, 0.0, 0.0),
            Vector::new(0.0, 1.0, 0.0),
            Vector::new(1.0, -1.0, 0.0),
        ],
        true,
    )
    .expect("triangle wire");
    assert!(w2.radius().is_err(), "polygon wire has no radius");

    let no_rad = Wire::make_wire_sequenced(
        &[
            Edge::make_line((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)).expect("line"),
            Edge::make_circle(1.0, Plane::xy(), 90.0, 270.0).expect("arc"),
        ],
        true,
    )
    .expect("no_rad wire");
    assert!(no_rad.radius().is_err(), "first edge is a line");

    let yes_rad = Wire::make_wire_sequenced(
        &[
            Edge::make_circle(1.0, Plane::xy(), 90.0, 270.0).expect("arc"),
            Edge::make_line((0.0, -1.0, 0.0), (0.0, 1.0, 0.0)).expect("line"),
        ],
        true,
    )
    .expect("yes_rad wire");
    assert_places(yes_rad.radius().expect("yes_rad radius"), 1.0, 7);

    let many_rad = Wire::make_wire_sequenced(
        &[
            Edge::make_circle(1.0, Plane::xy(), 0.0, 180.0).expect("arc 1"),
            Edge::make_circle(
                3.0,
                Plane::from_normal((2.0, 0.0, 0.0), (0.0, 0.0, 1.0)).expect("plane"),
                180.0,
                359.0,
            )
            .expect("arc 2"),
        ],
        true,
    )
    .expect("many_rad wire");
    assert_places(many_rad.radius().expect("many_rad radius"), 1.0, 7);

    // Unused-import guard for TAU when checking full-turn edge consistency
    let full = Edge::make_circle(1.0, Plane::xy(), 0.0, 360.0).expect("full");
    assert_close(full.length().expect("len"), TAU, 1e-4);

    // Keep HashSet import used to check distinct vertex signatures in tests
    let unique: HashSet<_> = full.as_shape().vertices().iter().map(hash_of).collect();
    assert!(!unique.is_empty());
}
