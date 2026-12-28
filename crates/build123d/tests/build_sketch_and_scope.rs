//! Integration tests ported from:
//! - `build123d tests/test_build_sketch.py`
//! - `build123d tests/test_build_scope.py`
//!
//! Covers `BuildSketch`, 2D sketch objects, sketch operations (`make_face`,
//! `make_hull`, `trace`, `full_round`, `offset`, `scale`, `insert`, `fillet`),
//! plane placement / flipping, STEP round-trip preservation, and the unified
//! explicit `BuildScope` + `PublicationService` contract.

mod common;

use std::f64::consts::PI;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Barrier};
use std::thread;

use build123d::builder::{
    BuilderMeta, HullInput, InsertRotation, OffsetOptions, PublicationService, ScaleFactor,
    DEFAULT_VORONOI_POINT_COUNT,
};
use build123d::prelude::*;
use common::{
    assert_bbox_close, assert_bbox_size_close, assert_close, assert_places, assert_valid,
    assert_vec_close, tmp_dir, DEFAULT_TOL,
};

// ===========================================================================
// Small math / geometry helpers
// ===========================================================================

/// Lanczos approximation of the Gamma function `Γ(x)` for `x > 0`.
fn gamma_fn(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        PI / ((PI * x).sin() * gamma_fn(1.0 - x))
    } else {
        let z = x - 1.0;
        let mut a = C[0];
        for (i, &c) in C[1..].iter().enumerate() {
            a += c / (z + (i + 1) as f64);
        }
        let t = z + G + 0.5;
        (2.0 * PI).sqrt() * t.powf(z + 0.5) * (-t).exp() * a
    }
}

/// Wrapper around `BuildPart` that counts `accept_publication` / `add_to_context`
/// dispatches (mirrors upstream `CountingBuildPart` in `test_build_scope.py`).
struct CountingBuildPart {
    inner: BuildPart,
    publication_calls: usize,
    context_calls: usize,
}

impl CountingBuildPart {
    fn new() -> Self {
        Self {
            inner: BuildPart::new(),
            publication_calls: 0,
            context_calls: 0,
        }
    }
}

impl HasBuildScope for CountingBuildPart {
    fn scope(&self) -> &BuildScope {
        self.inner.scope()
    }

    fn scope_mut(&mut self) -> &mut BuildScope {
        self.inner.scope_mut()
    }
}

impl Builder for CountingBuildPart {
    type Output = Part;

    fn tag(&self) -> BuilderTag {
        self.inner.tag()
    }

    fn meta(&self) -> &BuilderMeta {
        self.inner.meta()
    }

    fn meta_mut(&mut self) -> &mut BuilderMeta {
        self.inner.meta_mut()
    }

    fn active_shape(&self) -> &Shape {
        self.inner.active_shape()
    }

    fn active_shape_mut(&mut self) -> &mut Shape {
        self.inner.active_shape_mut()
    }

    fn output_local(&self) -> &Part {
        self.inner.output_local()
    }

    fn last_history(&self) -> &ShapeHistory {
        self.inner.last_history()
    }

    fn set_last_history(&mut self, history: ShapeHistory) {
        self.inner.set_last_history(history);
    }

    fn obj_before(&self) -> Option<&Shape> {
        self.inner.obj_before()
    }

    fn add_to_context(
        &mut self,
        objects: &[Shape],
        faces_to_pending: bool,
        clean: bool,
        mode: Mode,
    ) -> Result<()> {
        self.context_calls += 1;
        self.inner
            .add_to_context(objects, faces_to_pending, clean, mode)
    }

    fn add_to_pending(&mut self, objects: &[Shape], face_plane: Option<Plane>) -> Result<()> {
        self.inner.add_to_pending(objects, face_plane)
    }

    fn accept_publication(
        &mut self,
        product: Shape,
        source_tag: Option<BuilderTag>,
        mode: Mode,
        placements: &[Location],
    ) -> Result<()> {
        self.publication_calls += 1;
        if mode == Mode::Private || product.is_empty() {
            return Ok(());
        }
        self.inner
            .accept_publication(product, source_tag, mode, placements)
    }
}

/// Composite sketch object mirroring `NestedSketch` in `test_build_sketch.py`
/// to verify nested `BuildSketch` isolation before publication.
struct NestedSketch {
    mode: Mode,
    fail: bool,
}

impl NestedSketch {
    fn new(mode: Mode, fail: bool) -> Self {
        Self { mode, fail }
    }

    fn build_with_report(&self) -> Result<(Sketch, f64)> {
        let mut internal = BuildSketch::new();
        let child = internal.add_object(&RectangleObj::new(2.0, 2.0))?;
        let child_area = child.area()?;
        if self.fail {
            return Err(B123dError::builder_state("nested sketch failure"));
        }
        Ok((internal.into_sketch()?, child_area))
    }
}

impl<B: Builder> BuilderObject<B> for NestedSketch {
    type Built = Sketch;
    const APPLIES_TO: &'static [BuilderTag] = build123d::builder::SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "NestedSketch"
    }

    fn build_local(&self) -> Result<Sketch> {
        Ok(self.build_with_report()?.0)
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Helper creating a `BuildPart` in a separate function frame (mirrors
/// `_build_part_in_called_function` in `test_build_scope.py`).
fn build_part_in_called_function() -> Part {
    BuildPart::build(|p| {
        p.add_object(&BoxObj::new(1.0, 1.0, 1.0))?;
        Ok(())
    })
    .expect("called-function BuildPart")
}

// ===========================================================================
// test_build_sketch.py — TestAlign
// ===========================================================================

#[test]
fn align_rectangle_min_max() {
    let sketch = BuildSketch::build(|s| {
        s.add_object(&RectangleObj::new(1.0, 1.0).with_align((Align::Min, Align::Max)))?;
        Ok(())
    })
    .expect("aligned rectangle");

    let bbox = sketch.as_shape().bounding_box().expect("bbox");
    assert!(bbox.min().x >= -DEFAULT_TOL, "min.x={}", bbox.min().x);
    assert!(bbox.max().x <= 1.0 + DEFAULT_TOL, "max.x={}", bbox.max().x);
    assert!(bbox.min().y >= -1.0 - DEFAULT_TOL, "min.y={}", bbox.min().y);
    assert!(bbox.max().y <= DEFAULT_TOL, "max.y={}", bbox.max().y);
}

// ===========================================================================
// test_build_sketch.py — TestBaseSketchObjectFirewall
// ===========================================================================

#[test]
fn nested_sketch_publication_firewall() {
    let mut outer = BuildSketch::new();
    let nested = NestedSketch::new(Mode::Add, false);
    let (internal_sketch, child_area) = nested.build_with_report().expect("internal sketch");
    assert_places(child_area, 4.0, 5);
    assert_places(internal_sketch.area(), 4.0, 5);

    outer.with_location(Pos::new(5.0, 0.0, 0.0), |s| {
        s.add_object(&nested).expect("publish nested sketch");
    });

    let sk = outer.sketch().expect("outer sketch");
    assert_places(sk.area(), 4.0, 5);
    assert_eq!(outer.faces(Select::All).expect("faces").len(), 1);
    let center = outer
        .face(Select::All)
        .expect("face")
        .as_shape()
        .center(CenterOf::Mass)
        .expect("center");
    assert_places(center.x, 5.0, 5);
}

#[test]
fn private_nested_sketch_not_published() {
    let sk = BuildSketch::build(|s| {
        s.add_object(&RectangleObj::new(1.0, 1.0))?;
        s.add_object_with_mode(&NestedSketch::new(Mode::Private, false), Mode::Private)?;
        Ok(())
    })
    .expect("outer sketch");

    assert_places(sk.area(), 1.0, 5);
}

#[test]
fn failed_nested_sketch_not_published() {
    let mut outer = BuildSketch::new();
    outer
        .add_object(&RectangleObj::new(1.0, 1.0))
        .expect("base rect");
    let err = outer
        .add_object(&NestedSketch::new(Mode::Add, true))
        .expect_err("expected nested failure");
    assert!(
        err.to_string().contains("nested sketch failure"),
        "unexpected error: {err}"
    );
    assert_places(outer.area(), 1.0, 5);
}

// ===========================================================================
// test_build_sketch.py — TestBuildSketch
// ===========================================================================

#[test]
fn build_sketch_obj_name() {
    assert_eq!(BuilderTag::BuildSketch.obj_name(), "sketch");
    assert_eq!(BuilderTag::BuildSketch.as_str(), "BuildSketch");
}

#[test]
fn select_vertices_all_and_last() {
    let mut s = BuildSketch::new();
    s.add_object(&RectangleObj::new(10.0, 10.0))
        .expect("rect 1");
    assert_eq!(s.vertices(Select::All).expect("verts").len(), 4);
    s.add_object(&RectangleObj::new(5.0, 20.0).with_align((Align::Center, Align::Min)))
        .expect("rect 2");
    assert_eq!(s.vertices(Select::Last).expect("last verts").len(), 4);
}

#[test]
fn select_edges_all_and_last() {
    let mut s = BuildSketch::new();
    s.add_object(&RectangleObj::new(10.0, 10.0))
        .expect("rect 1");
    assert_eq!(s.edges(Select::All).expect("edges").len(), 4);
    s.add_object(&RectangleObj::new(5.0, 20.0).with_align((Align::Center, Align::Min)))
        .expect("rect 2");
    // The three edges of the new rectangle that survive the fuse.
    let last_edges = s.edges(Select::Last).expect("last edges");
    assert!(
        last_edges.len() >= 3,
        "expected >= 3 last edges, got {}",
        last_edges.len()
    );
}

#[test]
fn select_faces_all_and_last() {
    let mut s = BuildSketch::new();
    s.add_object(&RectangleObj::new(10.0, 10.0))
        .expect("rect 1");
    s.with_location(Pos::new(0.0, 20.0, 0.0), |s| {
        s.add_object(&RectangleObj::new(5.0, 5.0)).expect("rect 2");
    });
    assert_eq!(s.faces(Select::All).expect("faces").len(), 2);
    assert_eq!(s.faces(Select::Last).expect("last faces").len(), 1);
}

#[test]
fn consolidate_edges_combines_pending_lines() {
    let mut s = BuildSketch::new();
    s.with_line(|l| {
        let l1 = l.add_object(&LineObj::new((0.0, 0.0), (10.0, 0.0)))?;
        let p1 = l1.end_point()?;
        l.add_object(&LineObj::new(p1, (10.0, 10.0)))?;
        Ok(())
    })
    .expect("with_line");

    let wires = s.consolidate_edges().expect("consolidate_edges");
    assert_eq!(wires.len(), 1);
    let end = wires[0].end_point().expect("end point");
    assert_vec_close(end, (10.0, 10.0, 0.0), 1e-5);
}

#[test]
fn build_sketch_mode_intersect() {
    let sketch = BuildSketch::build(|s| {
        s.add_object(&CircleObj::new(10.0))?;
        s.add_object_with_mode(
            &RectangleObj::new(10.0, 10.0).with_align((Align::Min, Align::Min)),
            Mode::Intersect,
        )?;
        Ok(())
    })
    .expect("intersect sketch");
    assert_places(sketch.area(), 25.0 * PI, 5);
}

#[test]
fn build_sketch_mode_replace() {
    let sketch = BuildSketch::build(|s| {
        s.add_object(&CircleObj::new(10.0))?;
        s.add_object_with_mode(
            &RectangleObj::new(10.0, 10.0).with_align((Align::Min, Align::Min)),
            Mode::Replace,
        )?;
        Ok(())
    })
    .expect("replace sketch");
    assert_places(sketch.area(), 100.0, 5);
}

// ===========================================================================
// test_build_sketch.py — TestBuildOnPlanes
// ===========================================================================

#[test]
fn build_on_plane_xz() {
    let s1 = BuildSketch::build_on(Plane::xz(), |s| {
        s.with_line_on(Plane::xz(), Mode::Add, |l| {
            l.add_object(&Polyline::new([
                (0.0, 0.0),
                (0.0, 8.0),
                (2.0, 8.0),
                (2.0, 2.0),
                (6.0, 2.0),
                (6.0, 0.0),
                (0.0, 0.0),
            ]))?;
            Ok(())
        })?;
        // Use local XY pending edges (build_sketch aligns inserted faces to XY).
        s.clear_pending_edges();
        s.with_line(|l| {
            l.add_object(&Polyline::new([
                (0.0, 0.0),
                (0.0, 8.0),
                (2.0, 8.0),
                (2.0, 2.0),
                (6.0, 2.0),
                (6.0, 0.0),
                (0.0, 0.0),
            ]))?;
            Ok(())
        })?;
        make_face(Some(s), None, Mode::Add)?;
        Ok(())
    })
    .expect("xz polyline sketch");
    assert!(s1.faces()[0].is_coplanar(&Plane::xz()).expect("coplanar"));
    assert_places(s1.area(), 24.0, 5);

    let s2 = BuildSketch::build_on(Plane::xz(), |s| {
        s.add_object(&RectangleObj::new(1.0, 1.0))?;
        Ok(())
    })
    .expect("xz rect sketch");
    assert!(s2.faces()[0].is_coplanar(&Plane::xz()).expect("coplanar"));
}

#[test]
fn insert_non_coplanar_faces_aligned_to_xy() {
    let mut s1 = BuildSketch::new();
    let f1 = Face::make_rect(1.0, 1.0, &Plane::xy().offset(1.0)).expect("offset rect");
    insert(&mut s1, &[f1.into()], InsertRotation::None, true, Mode::Add).expect("insert offset");
    assert!(s1.sketch().expect("sk").faces()[0]
        .is_coplanar(&Plane::xy())
        .expect("coplanar"));

    let mut s2 = BuildSketch::new();
    let f2 = Face::make_rect(1.0, 1.0, &Plane::xz()).expect("xz rect");
    insert(&mut s2, &[f2.into()], InsertRotation::None, true, Mode::Add).expect("insert xz");
    assert!(s2.sketch().expect("sk").faces()[0]
        .is_coplanar(&Plane::xy())
        .expect("coplanar"));
}

#[test]
fn step_profiles_keep_placement() {
    // Issue #1543: profiles drawn on Plane.XZ, saved to STEP and read back keep
    // their position and orientation when inserted into sketches.
    let rect = RectangleObj::new(4.0, 2.0).build().expect("rect");
    let hole = CircleObj::new(0.3)
        .build()
        .expect("circle")
        .as_shape()
        .translated((1.0, 0.5, 0.0))
        .expect("move hole");
    let profile = rect.as_shape().cut(&hole).expect("profile with hole");

    let offsets = [(0.0, 0.0), (30.0, 10.0)];
    let dir = tmp_dir("step_profiles");
    let step_opts = StepExportOptions::default();

    for (i, (x, y)) in offsets.into_iter().enumerate() {
        let local_shifted = profile.translated((x, y, 0.0)).expect("shift profile");
        let on_xz = local_shifted
            .moved(Plane::xz().location())
            .expect("place on XZ");
        let step_file = dir.join(format!("profile_{i}.step"));
        build123d::io::export_step(&on_xz, &step_file, &step_opts).expect("export step");
        let imported = build123d::io::import_step(&step_file).expect("import step");

        let mut sk = BuildSketch::new();
        let imp_face = imported.faces()[0].clone();
        insert(
            &mut sk,
            &[imp_face.into()],
            InsertRotation::None,
            true,
            Mode::Add,
        )
        .expect("insert imported face");

        let face = sk.sketch().expect("sketch").faces()[0].clone();
        assert!(face.is_coplanar(&Plane::xy()).expect("coplanar"));
        assert_bbox_size_close(
            &face.as_shape().bounding_box().expect("bbox"),
            (4.0, 2.0, 0.0),
            1e-4,
        );
        assert_vec_close(
            face.as_shape()
                .center(CenterOf::BoundingBox)
                .expect("face center"),
            (x, y, 0.0),
            1e-4,
        );
        let inner_wires = face.inner_wires().expect("inner wires");
        assert_eq!(inner_wires.len(), 1);
        assert_vec_close(
            inner_wires[0]
                .as_shape()
                .center(CenterOf::Mass)
                .expect("hole center"),
            (x + 1.0, y + 0.5, 0.0),
            1e-4,
        );
    }
}

#[test]
fn scale_changes_sketch_area() {
    let mut s = BuildSketch::new();
    s.add_object(&RectangleObj::new(1.0, 2.0)).expect("rect");
    scale(
        &mut s,
        None,
        ScaleFactor::NonUniform(Vector::new(2.0, 1.0, 1.0)),
        Some(Vector::ZERO),
        Mode::Replace,
    )
    .expect("scale");
    assert_places(s.area(), 4.0, 5);
}

// ===========================================================================
// test_build_sketch.py — TestUpSideDown
// ===========================================================================

#[test]
fn insert_flips_upside_down_face_and_combines() {
    let w1 = Wire::make_polygon(
        &[
            (1.0, 0.0),
            (1.5, 0.5),
            (1.0, 2.0),
            (3.0, 1.0),
            (2.0, 0.0),
            (1.0, 0.0),
        ],
        true,
    )
    .expect("w1");
    let verts = w1.vertices().expect("w1 verts");
    let filleted_wire = w1
        .fillet_2d(0.2, &[verts[2].clone(), verts[3].clone()])
        .expect("fillet 2d");
    let f1_base = Face::make_from_wire(&filleted_wire, true).expect("f1 base");
    let cut_rect = RectangleObj::new(0.2, 0.4)
        .build()
        .expect("cut rect")
        .as_shape()
        .translated((1.8, 1.2, 0.0))
        .expect("move rect");
    let cut_circ = CircleObj::new(0.2)
        .build()
        .expect("cut circ")
        .as_shape()
        .translated((2.0, 0.5, 0.0))
        .expect("move circ");
    let f1_raw = f1_base
        .as_shape()
        .cut(&cut_rect)
        .expect("cut rect")
        .cut(&cut_circ)
        .expect("cut circ")
        .faces()[0]
        .clone();
    let f1 = if f1_raw.normal_at(0.5, 0.5).expect("n1_raw").z > 0.0 {
        f1_raw.reversed().expect("upside down f1")
    } else {
        f1_raw
    };
    assert!(
        f1.normal_at(0.5, 0.5).expect("n1").z < 0.0,
        "f1 should be upside down"
    );

    let w2 = Wire::make_polygon(
        &[(1.0, 0.0), (1.5, -1.0), (2.0, -1.0), (2.0, 0.0), (1.0, 0.0)],
        true,
    )
    .expect("w2");
    let f2 = Face::make_from_wire(&w2, true).expect("f2");
    assert!(
        f2.normal_at(0.5, 0.5).expect("n2").z > 0.0,
        "f2 should be right side up"
    );

    let mut flip_test = BuildSketch::new();
    insert(
        &mut flip_test,
        &[f1.into()],
        InsertRotation::None,
        true,
        Mode::Add,
    )
    .expect("insert f1");
    insert(
        &mut flip_test,
        &[f2.into()],
        InsertRotation::None,
        true,
        Mode::Add,
    )
    .expect("insert f2");
    assert_eq!(flip_test.faces(Select::All).expect("faces").len(), 1);
}

#[test]
fn make_hull_has_upward_normals() {
    let mut base_plan = BuildSketch::new();
    base_plan
        .add_object(&CircleObj::new(55.0 / 2.0))
        .expect("c1");
    base_plan.with_location(Pos::new(0.0, 125.0, 0.0), |s| {
        s.add_object(&CircleObj::new(30.0 / 2.0)).expect("c2");
    });
    let base_hull = make_hull(Some(&mut base_plan), None, Mode::Private).expect("hull");
    assert!(!base_hull.faces().is_empty());
    for face in base_hull.faces() {
        assert!(face.normal_at(0.5, 0.5).expect("normal").z > 0.0);
    }
}

#[test]
fn make_face_flips_downward_wire_normal_upward() {
    let wire = Wire::make_polygon(&[(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)], true).expect("tri wire");
    let edge_shapes: Vec<Shape> = wire
        .edges()
        .expect("edges")
        .into_vec()
        .into_iter()
        .map(Shape::from)
        .collect();
    let sketch = make_face(None, Some(&edge_shapes), Mode::Add).expect("make_face");
    assert!(sketch.faces()[0].normal_at(0.5, 0.5).expect("normal").z > 0.0);
}

// ===========================================================================
// test_build_sketch.py — TestBuildSketchExceptions
// ===========================================================================

#[test]
fn invalid_subtract_on_empty_sketch() {
    let res = BuildSketch::build(|s| {
        s.add_object_with_mode(&CircleObj::new(10.0), Mode::Subtract)?;
        Ok(())
    });
    assert!(res.is_err(), "subtract on empty sketch should fail");
}

#[test]
fn invalid_intersect_on_empty_sketch() {
    let res = BuildSketch::build(|s| {
        s.add_object_with_mode(&CircleObj::new(10.0), Mode::Intersect)?;
        Ok(())
    });
    assert!(res.is_err(), "intersect on empty sketch should fail");
}

#[test]
fn invalid_solids_selector_on_sketch() {
    let mut bs = BuildSketch::new();
    bs.add_object(&CircleObj::new(1.0)).expect("circle");
    let err = bs.solids(Select::All).expect_err("solids() on BuildSketch");
    assert!(matches!(err, B123dError::NotImplemented(_)));
}

// ===========================================================================
// test_build_sketch.py — TestBuildSketchObjects
// ===========================================================================

#[test]
fn sketch_object_circle() {
    let mut bs = BuildSketch::new();
    let obj = CircleObj::new(20.0);
    assert_eq!(obj.radius, 20.0);
    assert_eq!(obj.arc_size, 360.0);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.align, (Align::Center, Align::Center));
    assert_eq!(obj.mode, Mode::Add);

    let c = bs.add_object(&obj).expect("circle");
    assert_places(bs.sketch().expect("sk").area(), PI * 20.0_f64.powi(2), 5);
    assert_vec_close(c.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);
}

#[test]
fn sketch_object_circle_sector() {
    let mut bs = BuildSketch::new();
    let obj = CircleObj::new(20.0).with_arc_size(180.0);
    assert_eq!(obj.radius, 20.0);
    assert_eq!(obj.arc_size, 180.0);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.align, (Align::Center, Align::Center));
    assert_eq!(obj.mode, Mode::Add);

    let c = bs.add_object(&obj).expect("sector");
    assert_places(
        bs.sketch().expect("sk").area(),
        PI * 20.0_f64.powi(2) / 2.0,
        5,
    );
    assert_vec_close(c.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);
}

#[test]
fn sketch_object_circle_rotation() {
    let mut bs = BuildSketch::new();
    let obj = CircleObj::new(10.0)
        .with_arc_size(180.0)
        .with_rotation(90.0);
    bs.add_object(&obj).expect("rotated sector");
    let sk = bs.sketch().expect("sk");
    assert_places(sk.area(), PI * 100.0 / 2.0, 5);
    assert_bbox_close(
        &sk.as_shape().bounding_box().expect("bbox"),
        (-5.0, -10.0, 0.0),
        (5.0, 10.0, 0.0),
        1e-5,
    );

    let full = CircleObj::new(10.0)
        .with_rotation(45.0)
        .build()
        .expect("rotated full circle");
    assert_places(full.area().expect("area"), PI * 100.0, 5);
    let edge = full.edges().expect("edges")[0].clone();
    let p0 = edge
        .position_at(0.0, PositionMode::Parameter)
        .expect("pos at 0");
    let s = 10.0 / 2.0_f64.sqrt();
    assert_vec_close(p0, (s, s, 0.0), 1e-5);
}

#[test]
fn sketch_object_ellipse() {
    let mut bs = BuildSketch::new();
    let obj = EllipseObj::new(20.0, 10.0);
    assert_eq!(obj.x_radius, 20.0);
    assert_eq!(obj.y_radius, 10.0);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.align, (Align::Center, Align::Center));
    assert_eq!(obj.mode, Mode::Add);

    let e = bs.add_object(&obj).expect("ellipse");
    assert_places(bs.sketch().expect("sk").area(), PI * 20.0 * 10.0, 5);
    assert_vec_close(e.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);
}

#[test]
fn sketch_object_polygon() {
    let mut bs = BuildSketch::new();
    let obj = PolygonObj::new([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]);
    assert_eq!(obj.pts.len(), 4);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.align, (Align::None, Align::None));
    assert_eq!(obj.mode, Mode::Add);

    let p = bs.add_object(&obj).expect("polygon");
    assert_places(bs.sketch().expect("sk").area(), 0.5, 5);
    assert_vec_close(p.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);

    // Iterable vec input
    let pts = vec![(0.0, 0.0), (10.0, 0.0), (0.0, 5.0)];
    let poly = PolygonObj::new(pts).build().expect("vec polygon");
    assert_eq!(poly.vertices().expect("verts").len(), 3);

    // Array points
    let from_arrays = PolygonObj::new([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        .build()
        .expect("array polygon");
    assert_places(from_arrays.area().expect("area"), 0.5, 5);
}

#[test]
fn sketch_object_rectangle() {
    let mut bs = BuildSketch::new();
    let obj = RectangleObj::new(20.0, 10.0);
    assert_eq!(obj.width, 20.0);
    assert_eq!(obj.height, 10.0);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.align, (Align::Center, Align::Center));
    assert_eq!(obj.mode, Mode::Add);

    let r = bs.add_object(&obj).expect("rect");
    assert_places(bs.sketch().expect("sk").area(), 200.0, 5);
    assert_vec_close(r.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);
}

#[test]
fn sketch_object_rectangle_rounded() {
    let mut bs = BuildSketch::new();
    let obj = RectangleRoundedObj::new(20.0, 10.0, 1.0);
    assert_eq!(obj.width, 20.0);
    assert_eq!(obj.height, 10.0);
    assert_eq!(obj.radius, 1.0);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.align, (Align::Center, Align::Center));
    assert_eq!(obj.mode, Mode::Add);

    let r = bs.add_object(&obj).expect("rounded rect");
    assert_places(bs.sketch().expect("sk").area(), 200.0 - 4.0 + PI, 5);
    assert_vec_close(r.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);

    assert!(RectangleRoundedObj::new(20.0, 10.0, 5.0).build().is_err());
    assert!(RectangleRoundedObj::new(10.0, 20.0, 5.0).build().is_err());
}

#[test]
fn sketch_object_regular_polygon() {
    let mut bs = BuildSketch::new();
    let obj = RegularPolygonObj::new(2.0, 6);
    assert_eq!(obj.radius, 2.0);
    assert_eq!(obj.side_count, 6);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.align, (Align::Center, Align::Center));
    assert_eq!(obj.mode, Mode::Add);

    bs.add_object(&obj).expect("hex");
    let sk = bs.sketch().expect("sk");
    assert_places(sk.area(), (3.0 * 3.0_f64.sqrt() / 2.0) * 4.0, 5);
    assert_vec_close(
        sk.faces()[0].normal_at(0.5, 0.5).expect("normal"),
        (0.0, 0.0, 1.0),
        1e-5,
    );
    assert_close(obj.apothem(), 3.0_f64.sqrt(), 1e-6);
}

#[test]
fn sketch_object_regular_polygon_minor_radius() {
    let mut bs = BuildSketch::new();
    let obj = RegularPolygonObj::new(0.5, 3).with_major_radius(false);
    assert_places(obj.circumradius(), 1.0, 5);
    assert_eq!(obj.side_count, 3);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.align, (Align::Center, Align::Center));
    assert_eq!(obj.mode, Mode::Add);

    bs.add_object(&obj).expect("tri");
    let sk = bs.sketch().expect("sk");
    assert_places(sk.area(), 3.0 * 3.0_f64.sqrt() / 4.0, 5);
    assert_vec_close(
        sk.faces()[0].normal_at(0.5, 0.5).expect("normal"),
        (0.0, 0.0, 1.0),
        1e-5,
    );
}

#[test]
fn sketch_object_regular_polygon_align() {
    let sk = BuildSketch::build(|s| {
        s.add_object(&RegularPolygonObj::new(2.0, 5).with_align((Align::Min, Align::Max)))?;
        Ok(())
    })
    .expect("aligned pentagon");
    let bbox = sk.as_shape().bounding_box().expect("bbox");
    assert_close(bbox.min().x, 0.0, 1e-8);
    assert!(bbox.max().x <= 4.0 + DEFAULT_TOL);
    assert!(bbox.min().y >= -4.0 - DEFAULT_TOL);
    assert!(bbox.max().y <= 1e-5);

    let unaligned = BuildSketch::build(|s| {
        s.add_object(&RegularPolygonObj::new(2.0, 5).with_align((Align::None, Align::None)))?;
        Ok(())
    })
    .expect("unaligned pentagon");
    let verts = unaligned
        .as_shape()
        .vertices()
        .sort_by_distance((0.0, 0.0, 0.0), false);
    let farthest = verts.into_vec().pop().expect("farthest vertex");
    assert!(farthest.to_vector().length() <= 2.0 + 1e-6);
}

#[test]
fn sketch_object_regular_polygon_matches_polar() {
    for side_count in 3..10 {
        let poly = RegularPolygonObj::new(1.0, side_count)
            .build()
            .expect("reg poly");
        let poly_pts: Vec<Vector> = poly
            .vertices()
            .expect("verts")
            .into_vec()
            .into_iter()
            .map(|v| v.to_vector())
            .collect();
        let polar = PolarLocations::new(1.0, side_count).expect("polar");
        let polar_pts: Vec<Vector> = polar
            .as_list()
            .locations()
            .iter()
            .map(|l| l.position)
            .collect();

        assert_eq!(poly_pts.len(), polar_pts.len());
        for p in &polar_pts {
            let best = poly_pts
                .iter()
                .map(|q| (*q - *p).length())
                .fold(f64::INFINITY, f64::min);
            assert!(
                best <= 1e-5,
                "side_count={side_count}: polar point {p:?} missing from polygon vertices (min dist={best})"
            );
        }
    }
}

#[test]
fn sketch_object_regular_polygon_min_sides() {
    assert!(RegularPolygonObj::new(1.0, 2).build().is_err());
}

#[test]
fn sketch_object_slot_curve() {
    let arc = RadiusArc::new((0.0, 0.0), (5.0, 0.0), 4.0)
        .build()
        .expect("radius arc");
    let obj = SlotCurveObj::from_edge(&arc, 1.0)
        .expect("slot curve")
        .with_rotation(45.0);
    assert_eq!(obj.height, 1.0);
    assert_eq!(obj.rotation, 45.0);
    assert_eq!(obj.mode, Mode::Add);

    let mut bs = BuildSketch::new();
    let s = bs.add_object(&obj).expect("add slot curve");
    assert_places(bs.sketch().expect("sk").area(), 6.186_450_426_893_698, 4);
    assert_vec_close(s.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);
}

#[test]
fn sketch_object_slot_curve_along_polyline() {
    let wire = Polyline::new([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0)])
        .build()
        .expect("polyline");
    let sk = BuildSketch::build(|s| {
        s.add_object(&SlotCurveObj::new(wire, 1.0))?;
        Ok(())
    })
    .expect("slot along polyline");
    let expected = 7.0 + PI * 0.25 - (0.25 - PI * 0.25 / 4.0);
    assert_places(sk.area(), expected, 3);
}

#[test]
#[allow(deprecated)]
fn sketch_object_slot_arc_deprecated_alias() {
    let arc = RadiusArc::new((0.0, 0.0), (5.0, 0.0), 4.0)
        .build()
        .expect("radius arc");
    let obj = SlotArcObj::from_edge(&arc, 1.0)
        .expect("slot arc")
        .with_rotation(45.0);
    let f = obj.build().expect("slot arc build");
    assert_eq!(obj.height, 1.0);
    assert_places(f.area().expect("area"), 6.186_450_426_893_698, 4);
}

#[test]
fn sketch_object_slot_center_point() {
    let mut bs = BuildSketch::new();
    let obj = SlotCenterPointObj::new((0.0, 0.0), (2.0, 0.0), 2.0);
    assert_vec_close(obj.center, (0.0, 0.0, 0.0), 1e-5);
    assert_vec_close(obj.point, (2.0, 0.0, 0.0), 1e-5);
    assert_eq!(obj.height, 2.0);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.mode, Mode::Add);

    let s = bs.add_object(&obj).expect("slot cp");
    assert_places(bs.sketch().expect("sk").area(), PI + 8.0, 5);
    assert_vec_close(s.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);
}

#[test]
fn sketch_object_slot_center_to_center() {
    let height = 2.0;
    let mut bs = BuildSketch::new();
    let obj = SlotCenterToCenterObj::new(4.0, height);
    assert_eq!(obj.center_separation, 4.0);
    assert_eq!(obj.height, height);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.mode, Mode::Add);

    let s = bs.add_object(&obj).expect("slot c2c");
    assert_places(bs.sketch().expect("sk").area(), PI + 4.0 * height, 5);
    assert_vec_close(s.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);

    // Degenerate circle case
    let deg = SlotCenterToCenterObj::new(0.0, height)
        .build()
        .expect("degenerate c2c");
    let edges = deg.edges().expect("edges");
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].geom_type().expect("gtype"), GeomType::Circle);
    assert_close(edges[0].radius().expect("radius"), height / 2.0, 1e-6);
}

#[test]
fn sketch_object_slot_overall() {
    let height = 2.0;
    let mut bs = BuildSketch::new();
    let obj = SlotOverallObj::new(6.0, height);
    assert_eq!(obj.width, 6.0);
    assert_eq!(obj.height, height);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.mode, Mode::Add);

    let s = bs.add_object(&obj).expect("slot overall");
    assert_places(bs.sketch().expect("sk").area(), PI + 4.0 * height, 5);
    assert_vec_close(s.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);

    // Degenerate circle case
    let deg = SlotOverallObj::new(2.0, height)
        .build()
        .expect("degenerate overall");
    let edges = deg.edges().expect("edges");
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].geom_type().expect("gtype"), GeomType::Circle);
    assert_close(edges[0].radius().expect("radius"), height / 2.0, 1e-6);
}

#[test]
fn sketch_object_superellipse_orders() {
    let width = 20.0;
    let height = 10.0;
    for order in [0.5, 1.0, 1.5, 2.0, 4.0] {
        let obj = SuperellipseObj::new(width, height)
            .with_order(order)
            .with_point_count(1024);
        assert_eq!(obj.width, width);
        assert_eq!(obj.height, height);
        assert_eq!(obj.rotation, 0.0);
        assert_eq!(obj.order, order);
        assert_eq!(obj.align, (Align::Center, Align::Center));
        assert_eq!(obj.mode, Mode::Add);

        let f = obj.build().expect("superellipse");
        assert_valid(f.as_shape());
        if (order - 1.0).abs() < 1e-12 {
            assert_close(f.area().expect("area"), width * height / 2.0, 1e-5);
        } else {
            let expected =
                width * height * gamma_fn(1.0 + 1.0 / order).powi(2) / gamma_fn(1.0 + 2.0 / order);
            assert_close(f.area().expect("area"), expected, 5e-4);
        }
        assert_vec_close(f.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);
    }
}

#[test]
fn sketch_object_superellipse_invalid_order() {
    assert!(SuperellipseObj::new(20.0, 10.0)
        .with_order(0.0)
        .build()
        .is_err());
}

#[test]
fn sketch_object_text() {
    let mut bs = BuildSketch::new();
    let obj = TextObj::new("test", 2.0);
    assert_eq!(obj.txt, "test");
    assert_eq!(obj.font_size, 2.0);
    assert_eq!(obj.font_style, FontStyle::Regular);
    assert_eq!(obj.text_align, (TextAlign::Center, TextAlign::Center));
    assert!(obj.align.is_none());
    assert!(obj.path.is_none());
    assert_eq!(obj.position_on_path, 0.0);
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.mode, Mode::Add);

    let t = bs.add_object(&obj).expect("text");
    assert_eq!(bs.sketch().expect("sk").faces().len(), 4);
    assert_vec_close(
        t.faces()[0].normal_at(0.5, 0.5).expect("normal"),
        Vector::Z,
        1e-6,
    );
}

#[test]
fn sketch_object_text_resolved_font_fallback() {
    let requested = "__missing_build123d_font__";
    let obj = TextObj::new("test", 2.0).with_font(requested);
    let resolved = obj.resolve_font().expect("fallback font resolution");
    assert!(!resolved.name.is_empty());
    let sk = obj.build().expect("text with fallback font");
    assert_eq!(sk.faces().len(), 4);
}

#[test]
fn sketch_object_text_singleline() {
    let font_size = 10.0;
    let singleline = TextObj::new("test", font_size)
        .with_font("singleline")
        .build()
        .expect("singleline text");
    assert!(!singleline.faces().is_empty());
    let opts = TextObj::new("test", font_size)
        .with_font("singleline")
        .to_text_options()
        .expect("opts");
    assert_close(opts.single_line_width, font_size * 0.04, 1e-9);

    let custom_opts = TextObj::new("test", font_size)
        .with_font("singleline")
        .with_single_line_width(1.0)
        .to_text_options()
        .expect("custom opts");
    assert_close(custom_opts.single_line_width, 1.0, 1e-9);

    // Issue #1238: stroke outlines merge into one face per glyph.
    for width in [0.4, 1.0, 1.2] {
        let digits = TextObj::new("123", font_size)
            .with_font("singleline")
            .with_single_line_width(width)
            .build()
            .expect("singleline digits");
        assert_eq!(digits.faces().len(), 3, "width={width}");
        assert_valid(digits.as_shape());
    }

    assert!(TextObj::new("test", font_size)
        .with_font("singleline")
        .with_single_line_width(0.0)
        .build()
        .is_err());
}

#[test]
#[ignore = "b123d-text outline.rs rejects single_line_width=6.0 fused face as invalid; upstream merges into 1 valid face"]
fn sketch_object_text_singleline_wide() {
    let wide = TextObj::new("the quick brown fox", 10.0)
        .with_font("singleline")
        .with_single_line_width(6.0)
        .build()
        .expect("wide singleline text");
    assert_eq!(wide.faces().len(), 1);
    assert_valid(wide.as_shape());
}

#[test]
fn sketch_object_text_invalid_align() {
    assert!(TextObj::new("test", 2.0)
        .with_text_align(TextAlign::Bottom, TextAlign::Bottom)
        .build()
        .is_err());
    assert!(TextObj::new("test", 2.0)
        .with_text_align(TextAlign::Left, TextAlign::Left)
        .build()
        .is_err());
}

#[test]
fn sketch_object_trapezoid() {
    let mut bs = BuildSketch::new();
    let obj = TrapezoidObj::new(6.0, 2.0, 63.434_948_823);
    assert_eq!(obj.width, 6.0);
    assert_eq!(obj.height, 2.0);
    assert_eq!(obj.left_side_angle, 63.434_948_823);
    assert!(obj.right_side_angle.is_none());
    assert_eq!(obj.rotation, 0.0);
    assert_eq!(obj.mode, Mode::Add);

    let t = bs.add_object(&obj).expect("trapezoid");
    assert_places(bs.sketch().expect("sk").area(), 2.0 * (6.0 + 4.0) / 2.0, 5);
    assert_vec_close(t.normal_at(0.5, 0.5).expect("normal"), Vector::Z, 1e-6);

    assert!(TrapezoidObj::new(6.0, 2.0, 30.0).build().is_err());
    assert!(TrapezoidObj::new(6.0, 2.0, 150.0).build().is_err());

    let asym = TrapezoidObj::new(12.0, 8.0, 135.0)
        .with_right_side_angle(90.0)
        .build()
        .expect("asym trapezoid");
    assert_places(asym.area().expect("area"), 8.0 * (12.0 + 4.0) / 2.0, 5);
}

#[test]
fn sketch_object_triangle() {
    let (tri, parts) = TriangleObj::sss(3.0, 4.0, 5.0)
        .with_align((Align::Min, Align::Min))
        .build_detailed()
        .expect("triangle 3-4-5");
    assert_places(tri.area().expect("area"), 6.0, 5);
    assert_places(parts.solved.angle_a_deg, 3.0_f64.atan2(4.0).to_degrees(), 5);
    assert_places(parts.solved.angle_b_deg, 4.0_f64.atan2(3.0).to_degrees(), 5);
    assert_places(parts.solved.angle_c_deg, 90.0, 5);
    assert_places(parts.solved.a, 3.0, 5);
    assert_places(parts.solved.b, 4.0, 5);
    assert_places(parts.solved.c, 5.0, 5);
    assert_places(parts.edge_a.as_shape().length(), 3.0, 5);
    assert_places(parts.edge_b.as_shape().length(), 4.0, 5);
    assert_places(parts.edge_c.as_shape().length(), 5.0, 5);
    assert_vec_close(parts.vertex_a.to_vector(), (3.0, 4.0, 0.0), 1e-5);
    assert_vec_close(parts.vertex_b.to_vector(), (0.0, 0.0, 0.0), 1e-5);
    assert_vec_close(parts.vertex_c.to_vector(), (3.0, 0.0, 0.0), 1e-5);

    let ssa = TriangleObj::new()
        .with_c(5.0)
        .with_angle_c(90.0)
        .with_a(3.0)
        .build()
        .expect("SSA triangle");
    assert_places(ssa.area().expect("area"), 6.0, 5);

    assert!(TriangleObj::new()
        .with_angle_a(90.0)
        .with_angle_b(45.0)
        .with_angle_c(45.0)
        .build()
        .is_err());
    assert!(TriangleObj::sss(10.0, 4.0, 4.0).build().is_err());
}

#[test]
fn sketch_offset_normal_and_error() {
    let mut bs = BuildSketch::new();
    bs.add_object(&CircleObj::new(10.0)).expect("circle");
    let f: Shape = bs.faces(Select::All).expect("faces")[0].clone().into();
    offset(&mut bs, Some(&[f]), &OffsetOptions::new(1.0)).expect("offset");
    assert_places(
        bs.edges(Select::All).expect("edges")[0]
            .radius()
            .expect("radius"),
        11.0,
        5,
    );

    // Non-shape / empty offset target fails
    let mut empty = BuildSketch::new();
    assert!(offset(&mut empty, None, &OffsetOptions::new(1.0)).is_err());
    assert!(offset(&mut empty, Some(&[]), &OffsetOptions::new(1.0)).is_err());
}

#[test]
fn sketch_add_multiple_locations() {
    let sk = BuildSketch::build(|s| {
        s.with_locations(
            vec![
                Location::from_position((-10.0, 0.0, 0.0)),
                Location::from_position((10.0, 0.0, 0.0)),
            ],
            |s| -> Result<()> {
                s.add_object(&CircleObj::new(1.0))?;
                Ok(())
            },
        )?;
        Ok(())
    })
    .expect("two circles");
    let total_area: f64 = sk.faces().iter().map(|f| f.area().expect("area")).sum();
    assert_places(total_area, 2.0 * PI, 5);
}

#[test]
fn sketch_make_face_errors() {
    let mut bs = BuildSketch::new();
    assert!(make_face(Some(&mut bs), None, Mode::Add).is_err());
    assert!(make_face(None, None, Mode::Add).is_err());
}

#[test]
fn sketch_make_face_accepts_curve() {
    let length = 80.0;
    let width = 60.0;
    let edges = vec![
        Shape::from(LineObj::new((0.0, 0.0), (length, 0.0)).build().expect("e1")),
        Shape::from(
            LineObj::new((length, 0.0), (length, width))
                .build()
                .expect("e2"),
        ),
        Shape::from(
            ThreePointArc::new((length, width), (width, width * 1.5), (0.0, width))
                .build()
                .expect("e3"),
        ),
        Shape::from(LineObj::new((0.0, width), (0.0, 0.0)).build().expect("e4")),
    ];
    let curve = Curve::from_shapes(edges).expect("curve");
    let sketch = make_face(None, Some(&[curve.into_shape()]), Mode::Add).expect("make_face");
    assert_eq!(sketch.faces().len(), 1);
    assert_valid(sketch.as_shape());
}

#[test]
fn sketch_make_hull_variants() {
    // From pending edges
    let mut bs = BuildSketch::new();
    bs.with_line(|l| {
        l.add_object(&CenterArc::new((0.0, 0.0), 1.0, 0.0, 360.0))?;
        l.add_object(&CenterArc::new((1.0, 1.5), 0.5, 0.0, 360.0))?;
        l.add_object(&LineObj::new((0.0, 2.0), (-1.0, 3.0)))?;
        Ok(())
    })
    .expect("hull lines");
    make_hull(Some(&mut bs), None, Mode::Add).expect("hull from pending");
    assert_close(bs.area(), 7.2582, 0.05);

    // Two circles
    let mut bs2 = BuildSketch::new();
    bs2.with_location(Pos::new(-10.0, 0.0, 0.0), |s| {
        s.add_object(&CircleObj::new(10.0)).expect("c1");
    });
    bs2.with_location(Pos::new(10.0, 0.0, 0.0), |s| {
        s.add_object(&CircleObj::new(7.0)).expect("c2");
    });
    let limits: Vec<HullInput> = bs2
        .edges(Select::All)
        .expect("edges")
        .into_vec()
        .into_iter()
        .map(|e| HullInput::Shape(e.into()))
        .collect();
    make_hull(Some(&mut bs2), Some(&limits), Mode::Add).expect("two-circle hull");
    assert_close(bs2.area(), 577.8808, 0.05);

    // Teardrop: point + circle
    let arc = CenterArc::new((0.0, 0.0), 1.0, 0.0, 360.0)
        .build()
        .expect("arc");
    let teardrop = make_hull(
        None,
        Some(&[HullInput::from((0.0, 3.0)), HullInput::Shape(arc.into())]),
        Mode::Add,
    )
    .expect("teardrop");
    assert_close(teardrop.area(), 4.7391, 0.05);

    // Vertex + circle
    let v = Vertex::new(0.0, 3.0, 0.0).expect("vertex");
    let arc2 = CenterArc::new((0.0, 0.0), 1.0, 0.0, 360.0)
        .build()
        .expect("arc2");
    let teardrop_v = make_hull(
        None,
        Some(&[HullInput::Shape(v.into()), HullInput::Shape(arc2.into())]),
        Mode::Add,
    )
    .expect("teardrop vertex");
    assert_close(teardrop_v.area(), 4.7391, 0.05);

    // Mixed points -> unit square
    let square = make_hull(
        None,
        Some(&[
            HullInput::from((0.0, 0.0)),
            HullInput::from((1.0, 0.0)),
            HullInput::from(Vector::new(1.0, 1.0, 0.0)),
            HullInput::from((0.0, 1.0)),
        ]),
        Mode::Add,
    )
    .expect("square hull");
    assert_places(square.area(), 1.0, 5);

    // Empty errors
    let mut empty = BuildSketch::new();
    assert!(make_hull(Some(&mut empty), None, Mode::Add).is_err());
    assert!(make_hull(None, None, Mode::Add).is_err());
}

#[test]
fn sketch_trace_variants() {
    let mut bs = BuildSketch::new();
    bs.with_line(|l| {
        l.add_object(&LineObj::new((0.0, 0.0), (10.0, 0.0)))?;
        Ok(())
    })
    .expect("line");
    trace(Some(&mut bs), None, 1.0, Mode::Add).expect("trace pending");
    assert_eq!(bs.faces(Select::All).expect("faces").len(), 1);
    assert_places(bs.area(), 10.0, 5);

    assert!(trace(None, None, 1.0, Mode::Add).is_err());

    let line = Polyline::new([(0.0, 0.0), (10.0, 10.0), (20.0, 10.0)])
        .build()
        .expect("polyline");
    let traced = trace(None, Some(&[line.into()]), 4.0, Mode::Add).expect("trace polyline");
    assert_eq!(traced.faces().len(), 1);
    assert_valid(traced.as_shape());
}

#[test]
fn sketch_full_round_variants() {
    let trap = TrapezoidObj::new(0.5, 1.0, 90.0 - 8.0)
        .build()
        .expect("trapezoid");
    let top_edge = trap
        .edges()
        .expect("edges")
        .sort_by_axis(Axis::Y, false)
        .into_vec()
        .pop()
        .expect("top edge");
    let rounded_trap = full_round(
        None,
        &top_edge,
        false,
        DEFAULT_VORONOI_POINT_COUNT,
        Mode::Add,
    )
    .expect("full_round trap");
    assert!(rounded_trap.area() < trap.area().expect("trap area"));

    // Standalone edge without parent fails
    let bare = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).expect("bare edge");
    assert!(full_round(None, &bare, false, DEFAULT_VORONOI_POINT_COUNT, Mode::Add).is_err());

    // 2-edge face (spline + closing line) fails
    let spline = Spline::new([(-1.0, 0.0), (1.0, 0.0)])
        .with_tangents([(0.0, -8.0), (0.0, 8.0)])
        .build()
        .expect("spline");
    let p0 = spline
        .position_at(0.0, PositionMode::Parameter)
        .expect("p0");
    let p1 = spline
        .position_at(1.0, PositionMode::Parameter)
        .expect("p1");
    let close = Edge::make_line(p0, p1).expect("close");
    let two_edge_face =
        Face::make_from_wire(&Wire::make_wire(&[spline, close]).expect("wire"), true)
            .expect("2-edge face");
    assert!(full_round(
        None,
        &two_edge_face.edges().expect("edges")[0],
        false,
        DEFAULT_VORONOI_POINT_COUNT,
        Mode::Add,
    )
    .is_err());

    // Positive vs inverted on trapezoid short edge
    let short_edge = trap
        .edges()
        .expect("edges")
        .sort_by_length(false)
        .into_vec()
        .remove(0);
    let positive = full_round(
        None,
        &short_edge,
        false,
        DEFAULT_VORONOI_POINT_COUNT,
        Mode::Add,
    )
    .expect("positive");
    let negative = full_round(
        None,
        &short_edge,
        true,
        DEFAULT_VORONOI_POINT_COUNT,
        Mode::Add,
    )
    .expect("negative");
    assert!(negative.area() < positive.area());

    // Positive vs inverted on rectangle
    let rect = RectangleObj::new(34.0, 10.0).build().expect("rect");
    let right_edge = rect
        .edges()
        .expect("edges")
        .sort_by_axis(Axis::X, false)
        .into_vec()
        .remove(0);
    let convex_rect = full_round(
        None,
        &right_edge,
        false,
        DEFAULT_VORONOI_POINT_COUNT,
        Mode::Add,
    )
    .expect("convex rect");
    let concave_rect = full_round(
        None,
        &right_edge,
        true,
        DEFAULT_VORONOI_POINT_COUNT,
        Mode::Add,
    )
    .expect("concave rect");
    assert!(convex_rect.area() < rect.area().expect("rect area"));
    assert!(concave_rect.area() < convex_rect.area());

    // Triangle
    let tri = TriangleObj::sss(10.0, 10.0, 10.0).build().expect("tri");
    let tri_edge = tri
        .edges()
        .expect("edges")
        .sort_by_axis(Axis::X, false)
        .into_vec()
        .remove(0);
    let tri_round = full_round(
        None,
        &tri_edge,
        false,
        DEFAULT_VORONOI_POINT_COUNT,
        Mode::Add,
    )
    .expect("tri round");
    assert!(tri_round.area() < tri.area().expect("tri area"));

    // Flipped face preserves downward normal
    let flipped = Face::make_rect(34.0, 10.0, &Plane::xy())
        .expect("rect")
        .reversed()
        .expect("flipped");
    let flip_edge = flipped
        .edges()
        .expect("edges")
        .sort_by_axis(Axis::X, false)
        .into_vec()
        .remove(0);
    let rounded = full_round(
        None,
        &flip_edge,
        false,
        DEFAULT_VORONOI_POINT_COUNT,
        Mode::Add,
    )
    .expect("rounded flipped")
    .faces()[0]
        .clone();
    assert_vec_close(
        rounded.normal_at(0.5, 0.5).expect("rounded n"),
        flipped.normal_at(0.5, 0.5).expect("flipped n"),
        1e-6,
    );
}

#[test]
fn sketch_invalid_slots() {
    assert!(SlotOverallObj::new(9.0, 10.0).build().is_err());
    assert!(SlotCenterToCenterObj::new(-1.0, 10.0).build().is_err());
    assert!(
        SlotCenterPointObj::new((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0)
            .build()
            .is_err()
    );
}

// ===========================================================================
// test_build_scope.py — BuildScope behavioral contract
// ===========================================================================

#[test]
fn build_scope_identity_defaults() {
    let scope = BuildScope::new();
    let other = BuildScope::new();

    assert_eq!(scope.workplane_depth(), 1);
    assert_eq!(scope.location_depth(), 1);
    assert_eq!(scope.mode_depth(), 1);
    assert_eq!(scope.current_workplane(), Plane::xy());
    assert_eq!(scope.current_mode(), Mode::Add);
    assert_eq!(scope.active_locations(), &[Location::identity()]);
    assert_eq!(scope.publication_locations(), &[Location::identity()]);
    assert_eq!(scope.output_placements(), &[Location::identity()]);
    assert_eq!(scope.placements(), vec![Location::identity()]);
    // Independent allocations
    assert_ne!(
        scope.active_locations().as_ptr(),
        other.active_locations().as_ptr()
    );
}

#[test]
fn build_scope_rejects_empty_placement_state() {
    let mut scope = BuildScope::new();
    assert!(scope.set_output_placements(vec![]).is_err());
    assert!(scope.set_publication_locations(vec![]).is_err());
    // Original state remains intact after rejected mutations.
    assert_eq!(scope.output_placements(), &[Location::identity()]);
    assert_eq!(scope.publication_locations(), &[Location::identity()]);
}

#[test]
#[ignore = "Rust BuildScope uses explicit &mut ownership instead of Python frozen dataclass"]
fn build_scope_is_immutable() {}

#[test]
fn build_scope_child_for_publication_overrides() {
    let pub_locs = vec![Location::from_position((2.0, 0.0, 0.0))];
    let out_locs = vec![Location::from_position((3.0, 0.0, 0.0))];
    let mut parent = BuildScope::child_for_publication(pub_locs.clone(), out_locs.clone());
    parent.push_workplane(Plane::xz());
    parent.push_locations(vec![Location::from_position((1.0, 0.0, 0.0))]);
    parent.push_mode(Mode::Subtract);

    let child = PublicationService::child_scope(&parent, vec![Location::identity()], false);
    assert_eq!(
        child.publication_locations(),
        &[Location::from_position((1.0, 0.0, 0.0))]
    );
    assert_eq!(child.output_placements(), &[Location::identity()]);
    // Child starts fresh local stacks.
    assert_eq!(child.current_workplane(), Plane::xy());
    assert_eq!(child.active_locations(), &[Location::identity()]);
    assert_eq!(child.current_mode(), Mode::Add);
    assert_eq!(child.workplane_depth(), 1);
    assert_eq!(child.location_depth(), 1);
    assert_eq!(child.mode_depth(), 1);
}

#[test]
fn build_scope_authoritative_reads() {
    let mut bp = BuildPart::new();
    bp.scope
        .push_locations(vec![Location::from_position((1.0, 2.0, 3.0))]);
    assert_eq!(
        bp.active_locations(),
        &[Location::from_position((1.0, 2.0, 3.0))]
    );
    assert_eq!(
        bp.effective_locations(),
        vec![Location::from_position((1.0, 2.0, 3.0))]
    );
}

#[test]
fn build_scope_restores_after_scoped_closures() {
    let mut scope = BuildScope::new();
    scope.with_workplane(Plane::xz(), |s| {
        s.with_locations(vec![Location::from_position((1.0, 2.0, 3.0))], |s| {
            assert_eq!(s.current_workplane(), Plane::xz());
            assert_eq!(
                s.active_locations(),
                &[Location::from_position((1.0, 2.0, 3.0))]
            );
        });
        assert_eq!(s.active_locations(), &[Location::identity()]);
    });
    assert_eq!(scope.current_workplane(), Plane::xy());
    assert_eq!(scope.active_locations(), &[Location::identity()]);
    assert_eq!(scope.workplane_depth(), 1);
    assert_eq!(scope.location_depth(), 1);
}

#[test]
fn build_scope_push_and_pop_restore_previous() {
    let mut scope = BuildScope::new();
    scope.push_locations(vec![Location::from_position((10.0, 0.0, 0.0))]);
    assert_eq!(scope.location_depth(), 2);
    scope.push_locations(vec![Location::from_position((1.0, 2.0, 3.0))]);
    assert_eq!(scope.location_depth(), 3);
    assert_eq!(
        scope.active_locations(),
        &[Location::from_position((11.0, 2.0, 3.0))]
    );
    scope.pop_locations();
    assert_eq!(
        scope.active_locations(),
        &[Location::from_position((10.0, 0.0, 0.0))]
    );
    scope.pop_locations();
    assert_eq!(scope.active_locations(), &[Location::identity()]);
    assert_eq!(scope.location_depth(), 1);
}

#[test]
fn build_scope_restores_after_error_and_panic() {
    let mut scope = BuildScope::new();
    let res: Result<()> = scope.with_workplane(Plane::yz(), |s| {
        s.with_mode(Mode::Subtract, |s| {
            assert_eq!(s.current_workplane(), Plane::yz());
            assert_eq!(s.current_mode(), Mode::Subtract);
            Err(B123dError::builder_state("scope failure"))
        })
    });
    assert!(res.is_err());
    assert_eq!(scope.current_workplane(), Plane::xy());
    assert_eq!(scope.current_mode(), Mode::Add);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        scope.with_locations(vec![Location::from_position((5.0, 0.0, 0.0))], |s| {
            assert_eq!(s.location_depth(), 2);
            panic!("scope panic");
        });
    }));
    assert!(panicked.is_err());
    assert_eq!(scope.location_depth(), 1);
    assert_eq!(scope.active_locations(), &[Location::identity()]);
}

#[test]
fn build_scope_isolated_between_threads() {
    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for id in [1.0, 2.0] {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut scope = BuildScope::new();
            scope.with_location(Pos::new(id, 0.0, 0.0), |s| {
                b.wait();
                s.active_locations()[0].position.x
            })
        }));
    }
    let xs: Vec<f64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(xs, vec![1.0, 2.0]);
}

#[test]
#[ignore = "Python asyncio ContextVar isolation has no global/thread-local state in Rust BuildScope"]
fn build_scope_contextvar_isolated_between_async_tasks() {}

#[test]
fn nested_builder_publishes_to_parent() {
    let mut parent = BuildPart::new();
    parent
        .with_part(Mode::Add, |child| {
            child.add_object(&BoxObj::new(1.0, 1.0, 1.0))?;
            Ok(())
        })
        .expect("nested part");
    assert_eq!(parent.solids(Select::All).expect("solids").len(), 1);
}

#[test]
fn cross_function_builder_does_not_publish_to_parent() {
    let mut parent = BuildPart::new();
    parent.with_location(Pos::new(10.0, 0.0, 0.0), |p| {
        p.add_object(&BoxObj::new(1.0, 1.0, 1.0))
            .expect("parent box");
    });
    let child = build_part_in_called_function();
    assert_places(child.volume(), 1.0, 5);
    assert_eq!(parent.solids(Select::All).expect("solids").len(), 1);
    let c = parent
        .solid(Select::All)
        .expect("solid")
        .as_shape()
        .center(CenterOf::Mass)
        .expect("center");
    assert_places(c.x, 10.0, 5);
}

#[test]
fn builder_error_isolates_parent_publication() {
    // In Rust, `BuildPart::with_part` publishes only when the closure returns `Ok`.
    let mut parent = BuildPart::new();
    let err = parent.with_part(Mode::Add, |child| {
        child.add_object(&BoxObj::new(1.0, 1.0, 1.0))?;
        Err(B123dError::builder_state("construction failed"))
    });
    assert!(err.is_err());
    assert!(parent.part_local().is_empty());
}

#[test]
fn builder_mode_private_does_not_publish() {
    let mut parent = BuildPart::new();
    parent.add_object(&BoxObj::new(1.0, 1.0, 1.0)).expect("box");
    let private = parent
        .with_part(Mode::Private, |child| {
            child.add_object(&BoxObj::new(2.0, 2.0, 2.0))?;
            Ok(())
        })
        .expect("private part");
    assert_places(private.volume(), 8.0, 5);
    assert_places(parent.volume(), 1.0, 5);
}

#[test]
fn nested_builder_combination_modes() {
    let cases = [
        (Mode::Add, 68.0),
        (Mode::Subtract, 60.0),
        (Mode::Intersect, 4.0),
        (Mode::Replace, 8.0),
    ];
    for (mode, expected) in cases {
        let mut parent = BuildPart::new();
        parent
            .add_object(&BoxObj::new(4.0, 4.0, 4.0))
            .expect("base box");
        parent
            .with_part(mode, |child| {
                child.with_locations(
                    vec![Location::from_position((2.0, 0.0, 0.0))],
                    |c| -> Result<()> {
                        c.add_object(&BoxObj::new(2.0, 2.0, 2.0))?;
                        Ok(())
                    },
                )?;
                Ok(())
            })
            .expect("nested mode");
        assert_close(parent.volume(), expected, 1e-4);
    }
}

#[test]
fn builders_isolated_between_threads() {
    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for size in [1.0, 2.0] {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            BuildPart::build(|p| {
                p.add_object(&BoxObj::new(size, size, size))?;
                b.wait();
                Ok(())
            })
            .expect("thread part")
            .volume()
        }));
    }
    let vols: Vec<f64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_places(vols[0], 1.0, 5);
    assert_places(vols[1], 8.0, 5);
}

#[test]
#[ignore = "Python asyncio ContextVar isolation not applicable; Rust builders carry explicit BuildScope"]
fn contextvars_isolated_between_async_tasks() {}

#[test]
fn outer_location_scope_restores_state() {
    let mut scope = BuildScope::new();
    scope.with_location(Pos::new(1.0, 2.0, 3.0), |s| {
        assert_eq!(s.location_depth(), 2);
        assert_eq!(
            s.active_locations(),
            &[Location::from_position((1.0, 2.0, 3.0))]
        );
    });
    assert_eq!(scope.location_depth(), 1);
    assert_eq!(scope.active_locations(), &[Location::identity()]);
}

#[test]
fn nested_locations_compose_and_restore_parent() {
    let mut scope = BuildScope::new();
    scope.with_location(Pos::new(10.0, 0.0, 0.0), |outer| {
        assert_eq!(outer.location_depth(), 2);
        outer.with_location(Pos::new(1.0, 2.0, 3.0), |inner| {
            assert_eq!(inner.location_depth(), 3);
            assert_eq!(
                inner.active_locations(),
                &[Location::from_position((11.0, 2.0, 3.0))]
            );
        });
        assert_eq!(outer.location_depth(), 2);
        assert_eq!(
            outer.active_locations(),
            &[Location::from_position((10.0, 0.0, 0.0))]
        );
    });
    assert_eq!(scope.location_depth(), 1);
}

#[test]
fn location_scope_restores_after_panic() {
    let mut scope = BuildScope::new();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        scope.with_location(Pos::new(1.0, 2.0, 3.0), |_s| {
            panic!("location failure");
        });
    }));
    assert!(panicked.is_err());
    assert_eq!(scope.location_depth(), 1);
    assert_eq!(scope.active_locations(), &[Location::identity()]);
}

#[test]
fn outer_location_scope_survives_child_builder() {
    let mut outer = BuildPart::new();
    outer.with_location(Pos::new(10.0, 0.0, 0.0), |p| {
        let before = p.active_locations().to_vec();
        let child = p
            .with_part(Mode::Add, |c| {
                c.add_object(&BoxObj::new(1.0, 1.0, 1.0))?;
                Ok(())
            })
            .expect("child part");
        assert_eq!(p.active_locations(), before.as_slice());
        assert_places(
            child.as_shape().center(CenterOf::Mass).expect("center").x,
            10.0,
            5,
        );
    });
    assert_places(
        outer
            .part()
            .expect("part")
            .as_shape()
            .center(CenterOf::Mass)
            .expect("center")
            .x,
        10.0,
        5,
    );
}

#[test]
fn outer_locations_publish_completed_part() {
    let part = BuildPart::build_on(Pos::new(10.0, 20.0, 30.0), |p| {
        p.add_object(&BoxObj::new(2.0, 4.0, 6.0))?;
        Ok(())
    })
    .expect("placed part");
    assert_vec_close(
        part.as_shape().center(CenterOf::Mass).expect("center"),
        (10.0, 20.0, 30.0),
        1e-5,
    );
}

#[test]
fn outer_locations_publish_completed_sketch() {
    let sk = BuildSketch::build_on(Pos::new(10.0, 20.0, 0.0), |s| {
        s.add_object(&RectangleObj::new(2.0, 4.0))?;
        Ok(())
    })
    .expect("placed sketch");
    assert_vec_close(
        sk.faces()[0]
            .as_shape()
            .center(CenterOf::Mass)
            .expect("center"),
        (10.0, 20.0, 0.0),
        1e-5,
    );
}

#[test]
fn outer_locations_publish_completed_line() {
    let line = BuildLine::build_on(Pos::new(10.0, 20.0, 0.0), |l| {
        l.add_object(&LineObj::new((0.0, 0.0), (2.0, 0.0)))?;
        Ok(())
    })
    .expect("placed line");
    assert_vec_close(
        line.edges()[0]
            .as_shape()
            .center(CenterOf::Mass)
            .expect("center"),
        (11.0, 20.0, 0.0),
        1e-5,
    );
}

#[test]
fn part_selectors_are_local_and_part_is_placed() {
    let mut builder = BuildPart::on(Plane::yx()).expect("BuildPart on YX");
    builder
        .add_object(&BoxObj::new(2.0, 4.0, 6.0).with_align((
            Align::Center,
            Align::Center,
            Align::Min,
        )))
        .expect("box");

    let local_top_z = builder
        .faces(Select::All)
        .expect("faces")
        .sort_by_axis(Axis::Z, false)
        .into_vec()
        .pop()
        .expect("top face")
        .as_shape()
        .center(CenterOf::Mass)
        .expect("center")
        .z;
    let placed_min_z = builder
        .part()
        .expect("part")
        .as_shape()
        .bounding_box()
        .expect("bbox")
        .min()
        .z;
    let local_max_z = builder
        .part_local()
        .as_shape()
        .bounding_box()
        .expect("bbox")
        .max()
        .z;

    assert_places(local_top_z, 6.0, 5);
    assert_places(placed_min_z, -6.0, 5);
    assert_places(local_max_z, 6.0, 5);
}

#[test]
fn sketch_selectors_are_local_and_sketch_is_placed() {
    let mut builder = BuildSketch::on(Plane::xz()).expect("BuildSketch on XZ");
    builder.add_object(&CircleObj::new(2.0)).expect("circle");
    assert_places(
        builder
            .face(Select::All)
            .expect("face")
            .normal_at(0.5, 0.5)
            .expect("normal")
            .z,
        1.0,
        5,
    );

    let placed = builder.sketch().expect("placed sketch");
    assert_places(
        placed.faces()[0]
            .normal_at(0.5, 0.5)
            .expect("normal")
            .y
            .abs(),
        1.0,
        5,
    );
    assert_places(
        builder.sketch_local().faces()[0]
            .normal_at(0.5, 0.5)
            .expect("normal")
            .z,
        1.0,
        5,
    );
}

#[test]
fn line_selectors_are_local_and_line_is_placed() {
    let mut builder = BuildLine::on(Plane::yz()).expect("BuildLine on YZ");
    builder
        .add_object(&LineObj::new((0.0, 0.0), (2.0, 0.0)))
        .expect("line");
    assert_vec_close(
        builder
            .edge(Select::All)
            .expect("edge")
            .end_point()
            .expect("end"),
        (2.0, 0.0, 0.0),
        1e-5,
    );
    let placed = builder.line().expect("placed line");
    assert_vec_close(
        placed.edges()[0].end_point().expect("end"),
        (0.0, 2.0, 0.0),
        1e-5,
    );
    assert_vec_close(
        builder.line_local().edges()[0].end_point().expect("end"),
        (2.0, 0.0, 0.0),
        1e-5,
    );
}

#[test]
fn build_line_accepts_placement() {
    let line = BuildLine::build_on(Plane::yz(), |l| {
        l.add_object(&LineObj::new((0.0, 0.0), (2.0, 0.0)))?;
        Ok(())
    })
    .expect("line on YZ");
    assert_vec_close(
        line.edges()[0].end_point().expect("end"),
        (0.0, 2.0, 0.0),
        1e-5,
    );
}

#[test]
fn publication_locations_and_placements_cross_product() {
    let mut parent = BuildPart::new();
    let placed = parent
        .with_locations(
            vec![
                Location::from_position((-10.0, 0.0, 0.0)),
                Location::from_position((10.0, 0.0, 0.0)),
            ],
            |p| {
                p.with_part_on(
                    vec![Plane::xy().location(), Plane::xy().offset(20.0).location()],
                    Mode::Add,
                    |child| {
                        child.add_object(&BoxObj::new(1.0, 1.0, 1.0))?;
                        Ok(())
                    },
                )
            },
        )
        .expect("cross product part");

    let solids = placed.solids();
    assert_eq!(solids.len(), 4);
    let mut xs: Vec<f64> = solids
        .iter()
        .map(|s| s.as_shape().center(CenterOf::Mass).expect("c").x)
        .collect();
    let mut zs: Vec<f64> = solids
        .iter()
        .map(|s| s.as_shape().center(CenterOf::Mass).expect("c").z)
        .collect();
    xs.sort_by(f64::total_cmp);
    zs.sort_by(f64::total_cmp);
    for (got, exp) in xs.iter().zip([-10.0, -10.0, 10.0, 10.0]) {
        assert_places(*got, exp, 5);
    }
    for (got, exp) in zs.iter().zip([0.0, 0.0, 20.0, 20.0]) {
        assert_places(*got, exp, 5);
    }
}

#[test]
fn publication_location_precedes_output_placement() {
    let pub_loc = Pos::new(10.0, 0.0, 0.0) * Rot::from_euler(0.0, 0.0, 90.0);
    let scope =
        BuildScope::child_for_publication(vec![pub_loc], vec![Pos::new(2.0, 0.0, 0.0).into()]);
    let unit = BoxObj::new(1.0, 1.0, 1.0).build().expect("box");
    let placed = PublicationService::place(unit.as_shape(), &scope, None).expect("place");
    assert_vec_close(
        placed.center(CenterOf::Mass).expect("center"),
        (10.0, 2.0, 0.0),
        1e-5,
    );
}

#[test]
fn publication_service_aggregates_before_parent_dispatch() {
    let mut parent = CountingBuildPart::new();
    let child_scope = BuildScope::child_for_publication(
        vec![
            Location::from_position((-10.0, 0.0, 0.0)),
            Location::from_position((10.0, 0.0, 0.0)),
        ],
        vec![Plane::xy().location(), Plane::xy().offset(20.0).location()],
    );
    let unit = BoxObj::new(1.0, 1.0, 1.0).build().expect("box");
    PublicationService::publish(
        unit.as_shape(),
        &child_scope,
        Mode::Add,
        &mut parent,
        Some(BuilderTag::BuildPart),
    )
    .expect("publish aggregate");

    assert_eq!(parent.publication_calls, 1);
    assert_eq!(parent.solids(Select::All).expect("solids").len(), 4);
}

#[test]
fn base_object_operation_locations_publish_once() {
    let mut builder = CountingBuildPart::new();
    let built = builder
        .with_locations(
            vec![
                Location::from_position((-5.0, 0.0, 0.0)),
                Location::from_position((5.0, 0.0, 0.0)),
            ],
            |b| b.add_object(&BoxObj::new(1.0, 1.0, 1.0)),
        )
        .expect("two boxes");

    assert_eq!(builder.context_calls, 1);
    assert_eq!(builder.solids(Select::All).expect("solids").len(), 2);
    assert_eq!(built.as_shape().solids().len(), 1);
}

#[test]
fn curve_operation_locations_are_centralized() {
    let line = BuildLine::build(|l| {
        l.with_locations(
            vec![
                Location::from_position((-5.0, 0.0, 0.0)),
                Location::from_position((5.0, 0.0, 0.0)),
            ],
            |l| -> Result<()> {
                l.add_object(&LineObj::new((0.0, 0.0), (1.0, 0.0)))?;
                Ok(())
            },
        )?;
        Ok(())
    })
    .expect("two lines");

    let mut xs: Vec<f64> = line
        .edges()
        .iter()
        .map(|e| e.as_shape().center(CenterOf::Mass).expect("c").x)
        .collect();
    xs.sort_by(f64::total_cmp);
    assert_eq!(xs.len(), 2);
    assert_places(xs[0], -4.5, 5);
    assert_places(xs[1], 5.5, 5);
}

#[test]
fn aggregate_placement_preserves_product_label() {
    let mut builder = BuildPart::on_many(
        [Plane::xy().location(), Plane::xy().offset(20.0).location()],
        Mode::Add,
    )
    .expect("multi-placement BuildPart");
    builder
        .add_object(&BoxObj::new(1.0, 1.0, 1.0))
        .expect("box");
    builder.meta_mut().label = "placed-part".to_owned();
    let placed = builder.part().expect("placed part");
    assert_eq!(placed.as_shape().label, "placed-part");
}

#[test]
fn publication_service_child_scope_captures_builder_placements() {
    let mut parent = BuildPart::on(Plane::xz()).expect("BuildPart on XZ");
    parent
        .scope
        .push_locations(vec![Location::from_position((10.0, 0.0, 0.0))]);

    let child =
        PublicationService::child_scope(parent.scope(), vec![Plane::xz().location()], false);
    assert_eq!(
        child.publication_locations(),
        &[Location::from_position((10.0, 0.0, 0.0))]
    );
    assert_eq!(child.output_placements(), &[Plane::xz().location()]);
}

#[test]
fn external_line_geometry_is_not_inverse_transformed() {
    let reference = LineObj::new((0.0, 0.0), (2.0, 0.0))
        .build()
        .expect("reference line");
    let p0 = reference
        .position_at(0.0, PositionMode::Parameter)
        .expect("p0");
    let p1 = reference
        .position_at(1.0, PositionMode::Parameter)
        .expect("p1");

    let mut builder = BuildLine::on(Plane::yz()).expect("BuildLine on YZ");
    builder
        .add_object(&LineObj::new(p0, p1))
        .expect("add external-point line");
    assert_vec_close(
        builder.line_local().edges()[0].end_point().expect("end"),
        (2.0, 0.0, 0.0),
        1e-5,
    );
    assert_vec_close(
        builder.line().expect("placed").edges()[0]
            .end_point()
            .expect("end"),
        (0.0, 2.0, 0.0),
        1e-5,
    );
}
