//! Generic modeling operations shared across 1D, 2D, 3D, and sheet-metal
//! builders and standalone Algebra-mode shapes.
//!
//! Ports upstream `build123d/operations_generic.py` over [`GenericOpTarget`],
//! supporting [`crate::BuildLine`], [`BuildSketch`], [`BuildPart`], [`crate::BuildSheet`],
//! and standalone [`Shape`]/[`Part`]/[`Sketch`]/[`b123d_topology::Curve`]/[`Shell`]/[`Solid`]/
//! [`Face`]/[`Wire`]/[`Edge`]/[`b123d_topology::Compound`] targets with uniform [`Mode`],
//! [`Select`], [`Keep`], [`Kind`], [`Side`], [`SweepFrame`], and
//! [`Transition`] semantics.
//!
//! Operations provided:
//! - [`insert`] (and deprecated [`add`]), plus [`insert_into_builder`] and
//!   [`insert_builder_into`]
//! - [`bounding_box`] (and [`bounding_box_target`])
//! - [`chamfer`] (and [`chamfer_selected`])
//! - [`fillet`] (and [`fillet_selected`])
//! - [`mirror`] (and [`mirror_target`])
//! - [`offset`] (and [`offset_target`])
//! - [`project_to_plane`], [`project_points_to_plane`], and deprecated
//!   [`project`]
//! - [`scale`] (and [`scale_target`])
//! - [`split`] (and [`split_target`])
//! - [`sweep`] (and [`sweep_in_part`], [`sweep_in_sketch`])
//! - Shared helpers: [`apply_to_target`], [`apply_with_history`],
//!   [`select_target_vertices`], [`select_target_edges`],
//!   [`select_target_faces`], [`select_target_solids`]

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::{
    CenterOf, GeomType, Keep, Kind, Mode, PositionMode, Select, ShapeType, Side, SweepFrame,
    Transition,
};
use b123d_core::geometry::{
    Axis, GeomIntersection, Location, Plane, PlaneLike, Rotation, Vector, VectorLike,
};
use b123d_core::{B123dError, Result};
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::{
    clean_if_enabled, make_compound_from_shapes, unpack_compound, ShapeInput,
};
use b123d_topology::silhouette::{curve_shadow, face_shadow};
use b123d_topology::solid_sweep::{sweep_solid_with_options, SolidSweepOptions, SweepFrameMode};
use b123d_topology::three_d::{Mixin3D, SweepOptions};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::uv_offset::{uv_offset_face_with_options, UvOffsetOptions};
use b123d_topology::{
    Edge, Face, Part, Shape, ShapeHistory, ShapeList, Shell, Sketch, Solid, Vertex, Wire,
};

use crate::common::builder::{place_shapes_at_locations, Builder, GenericOpTarget, TargetKind};
use crate::common::types::{BuildPart, BuildSketch, BuilderTag, OperationKind};
use crate::ops::sheet::sew_sheet_faces;

// ---------------------------------------------------------------------------
// Parameter / option types
// ---------------------------------------------------------------------------

/// Optional rotation supplied to [`insert`] / [`add`].
///
/// Mirrors upstream `rotation: float | RotationLike | None`:
/// - `BuildSketch` and `BuildLine` interpret [`Self::AngleZ`] as degrees about `Axis::Z`.
/// - `BuildPart` and `BuildSheet` interpret [`Self::Euler`] as a 3-axis rigid rotation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum InsertRotation {
    /// No rotation.
    #[default]
    None,
    /// Rotation angle in degrees about `Axis::Z` (for `BuildSketch` / `BuildLine`).
    AngleZ(f64),
    /// Three-axis rigid rotation (for `BuildPart` / `BuildSheet`).
    Euler(Rotation),
}

impl From<f64> for InsertRotation {
    #[inline]
    fn from(angle_deg: f64) -> Self {
        Self::AngleZ(angle_deg)
    }
}

impl From<Rotation> for InsertRotation {
    #[inline]
    fn from(rot: Rotation) -> Self {
        Self::Euler(rot)
    }
}

impl From<(f64, f64, f64)> for InsertRotation {
    #[inline]
    fn from((rx, ry, rz): (f64, f64, f64)) -> Self {
        Self::Euler(Rotation::from_euler(rx, ry, rz))
    }
}

/// Optional reference entity identifying the side where chamfer `length` is
/// measured (upstream `reference: Edge | Face | None`).
#[derive(Clone, Copy, Debug)]
pub enum ChamferRef<'a> {
    /// Reference edge for 1D, 2D, or `BuildSheet` vertex chamfers.
    Edge(&'a Edge),
    /// Reference face for 3D edge chamfers.
    Face(&'a Face),
}

impl<'a> From<&'a Edge> for ChamferRef<'a> {
    #[inline]
    fn from(edge: &'a Edge) -> Self {
        Self::Edge(edge)
    }
}

impl<'a> From<&'a Face> for ChamferRef<'a> {
    #[inline]
    fn from(face: &'a Face) -> Self {
        Self::Face(face)
    }
}

/// Parameters controlling [`chamfer`] (symmetric, asymmetric two-distance, or
/// distance-angle with optional reference edge/face).
#[derive(Clone, Copy, Debug)]
pub struct ChamferOptions<'a> {
    /// Primary chamfer distance.
    pub length: f64,
    /// Secondary chamfer distance for asymmetric chamfers (mutually exclusive
    /// with `angle`).
    pub length2: Option<f64>,
    /// Chamfer angle in degrees (mutually exclusive with `length2`).
    pub angle: Option<f64>,
    /// Side identifying where `length` is measured (only valid when `length2`
    /// or `angle` is provided).
    pub reference: Option<ChamferRef<'a>>,
}

impl<'a> ChamferOptions<'a> {
    /// Symmetric chamfer with equal setback `length`.
    #[inline]
    pub const fn symmetric(length: f64) -> Self {
        Self {
            length,
            length2: None,
            angle: None,
            reference: None,
        }
    }

    /// Asymmetric two-distance chamfer (`length`, `length2`).
    #[inline]
    pub const fn asym(length: f64, length2: f64) -> Self {
        Self {
            length,
            length2: Some(length2),
            angle: None,
            reference: None,
        }
    }

    /// Distance-and-angle chamfer (`length`, `angle_deg` in degrees).
    #[inline]
    pub const fn angle(length: f64, angle_deg: f64) -> Self {
        Self {
            length,
            length2: None,
            angle: Some(angle_deg),
            reference: None,
        }
    }

    /// Attach a reference edge or face identifying the `length` side.
    #[inline]
    pub const fn with_reference(mut self, reference: ChamferRef<'a>) -> Self {
        self.reference = Some(reference);
        self
    }

    fn validate_and_resolve(&self) -> Result<(f64, Option<f64>, Option<f64>)> {
        if !self.length.is_finite() || self.length <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "chamfer length must be finite and positive, got {}",
                self.length
            )));
        }
        let has_length2 = self.length2.is_some();
        let has_angle = self.angle.is_some();
        if has_length2 && has_angle {
            return Err(B123dError::invalid_argument(
                "Only one of length2 or angle should be provided",
            ));
        }
        if self.reference.is_some() && !has_length2 && !has_angle {
            return Err(B123dError::invalid_argument(
                "reference can only be used in conjunction with length2 or angle",
            ));
        }
        if let Some(l2) = self.length2 {
            if !l2.is_finite() || l2 <= 0.0 {
                return Err(B123dError::invalid_argument(format!(
                    "chamfer length2 must be finite and positive, got {l2}"
                )));
            }
        }
        if let Some(ang) = self.angle {
            if !ang.is_finite() || ang <= 0.0 || ang >= 180.0 {
                return Err(B123dError::invalid_argument(format!(
                    "chamfer angle must be strictly between 0 and 180 degrees, got {ang}"
                )));
            }
        }
        let resolved_l2 = if let Some(ang) = self.angle {
            Some(self.length * (ang * DEG2RAD).tan())
        } else {
            self.length2
        };
        Ok((self.length, resolved_l2, self.angle))
    }
}

/// Parameters controlling [`offset`].
#[derive(Clone, Debug)]
pub struct OffsetOptions<'a> {
    /// Signed offset distance (positive external, negative internal).
    pub amount: f64,
    /// Optional solid faces to leave open (hollow shell / pocket).
    pub openings: &'a [Face],
    /// Corner join transition (`Arc`, `Intersection`, `Tangent`).
    pub kind: Kind,
    /// Offset side for open 1D curves/wires (`Left`, `Right`, `Both`).
    pub side: Side,
    /// Whether to close offset loops for open 1D curves/wires.
    pub closed: bool,
    /// Optional minimum edge length threshold for repairing tiny degenerate
    /// edges produced by planar offsetting.
    pub min_edge_length: Option<f64>,
    /// Combination mode applied to the target (defaults to [`Mode::Replace`]).
    pub mode: Mode,
}

impl<'a> Default for OffsetOptions<'a> {
    fn default() -> Self {
        Self {
            amount: 0.0,
            openings: &[],
            kind: Kind::Arc,
            side: Side::Both,
            closed: true,
            min_edge_length: None,
            mode: Mode::Replace,
        }
    }
}

impl<'a> OffsetOptions<'a> {
    /// Create [`OffsetOptions`] for signed offset `amount` with upstream
    /// defaults (`Kind::Arc`, `Side::Both`, `closed = true`, `Mode::Replace`).
    #[inline]
    pub fn new(amount: f64) -> Self {
        Self {
            amount,
            ..Self::default()
        }
    }

    /// Set corner join transition style.
    #[inline]
    pub fn with_kind(mut self, kind: Kind) -> Self {
        self.kind = kind;
        self
    }

    /// Set open-face list for 3D solid offsets.
    #[inline]
    pub fn with_openings(mut self, openings: &'a [Face]) -> Self {
        self.openings = openings;
        self
    }

    /// Set side selection for open 1D wire/edge offsets.
    #[inline]
    pub fn with_side(mut self, side: Side) -> Self {
        self.side = side;
        self
    }

    /// Set whether open 1D offsets are closed into a loop.
    #[inline]
    pub fn with_closed(mut self, closed: bool) -> Self {
        self.closed = closed;
        self
    }

    /// Set minimum edge length repair threshold for planar offsets.
    #[inline]
    pub fn with_min_edge_length(mut self, min_edge_length: f64) -> Self {
        self.min_edge_length = Some(min_edge_length);
        self
    }

    /// Set combination [`Mode`].
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }
}

/// Uniform or per-axis scale factor accepted by [`scale`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScaleFactor {
    /// Uniform scale factor applied equally along X, Y, and Z.
    Uniform(f64),
    /// Non-uniform scale factors `(sx, sy, sz)`.
    NonUniform(Vector),
}

impl From<f64> for ScaleFactor {
    #[inline]
    fn from(factor: f64) -> Self {
        Self::Uniform(factor)
    }
}

impl From<(f64, f64, f64)> for ScaleFactor {
    #[inline]
    fn from((sx, sy, sz): (f64, f64, f64)) -> Self {
        Self::NonUniform(Vector::new(sx, sy, sz))
    }
}

impl From<[f64; 3]> for ScaleFactor {
    #[inline]
    fn from([sx, sy, sz]: [f64; 3]) -> Self {
        Self::NonUniform(Vector::new(sx, sy, sz))
    }
}

impl From<Vector> for ScaleFactor {
    #[inline]
    fn from(factors: Vector) -> Self {
        Self::NonUniform(factors)
    }
}

/// Bisection tool accepted by [`split`] (`Plane | Face | Shell`).
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum SplitTool {
    /// Infinite plane splitter.
    Plane(Plane),
    /// Arbitrary surface splitter (`Face`, `Shell`, or other cutting `Shape`).
    Shape(Shape),
}

impl From<Plane> for SplitTool {
    #[inline]
    fn from(plane: Plane) -> Self {
        Self::Plane(plane)
    }
}

impl From<&Plane> for SplitTool {
    #[inline]
    fn from(plane: &Plane) -> Self {
        Self::Plane(*plane)
    }
}

impl From<Face> for SplitTool {
    #[inline]
    fn from(face: Face) -> Self {
        Self::Shape(Shape::from(face))
    }
}

impl From<&Face> for SplitTool {
    #[inline]
    fn from(face: &Face) -> Self {
        Self::Shape(face.as_shape().clone())
    }
}

impl From<Shell> for SplitTool {
    #[inline]
    fn from(shell: Shell) -> Self {
        Self::Shape(Shape::from(shell))
    }
}

impl From<&Shell> for SplitTool {
    #[inline]
    fn from(shell: &Shell) -> Self {
        Self::Shape(shell.as_shape().clone())
    }
}

impl From<Shape> for SplitTool {
    #[inline]
    fn from(shape: Shape) -> Self {
        Self::Shape(shape)
    }
}

/// Keyword-style options controlling [`sweep`].
///
/// Mirrors upstream `operations_generic.sweep` keyword arguments.
#[derive(Clone, Debug)]
pub struct SweepParams<'a> {
    /// Sweep multiple cross-sections along one path (lofted along path).
    pub multisection: bool,
    /// Discontinuity handling at non-G1 path corners.
    pub transition: Transition,
    /// Moving frame rule (`Corrected`, `Frenet`, `Fixed`).
    pub frame: SweepFrame,
    /// Fixed normal direction every section faces (exclusive with `binormal`,
    /// `support`, `guide`).
    pub normal: Option<Vector>,
    /// Direction section stays upright against (exclusive with `normal`,
    /// `support`, `guide`).
    pub binormal: Option<Vector>,
    /// Support surface the path lies on (exclusive with `normal`, `binormal`,
    /// `guide`).
    pub support: Option<&'a Shape>,
    /// Auxiliary guide curve (exclusive with `normal`, `binormal`, `support`).
    pub guide: Option<&'a Shape>,
    /// Approximation tolerance (defaults to [`TOLERANCE`]).
    pub tolerance: f64,
    /// Clean extraneous internal structure on the swept result.
    pub clean: bool,
    /// Combination mode (defaults to [`Mode::Add`]).
    pub mode: Mode,
}

impl Default for SweepParams<'_> {
    fn default() -> Self {
        Self {
            multisection: false,
            transition: Transition::Transformed,
            frame: SweepFrame::Corrected,
            normal: None,
            binormal: None,
            support: None,
            guide: None,
            tolerance: TOLERANCE,
            clean: true,
            mode: Mode::Add,
        }
    }
}

impl<'a> SweepParams<'a> {
    /// Default sweep parameters (`Transition::Transformed`,
    /// `SweepFrame::Corrected`, `clean = true`, `Mode::Add`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or disable multi-section sweeping.
    #[inline]
    pub fn with_multisection(mut self, multisection: bool) -> Self {
        self.multisection = multisection;
        self
    }

    /// Set corner transition mode.
    #[inline]
    pub fn with_transition(mut self, transition: Transition) -> Self {
        self.transition = transition;
        self
    }

    /// Set moving frame strategy.
    #[inline]
    pub fn with_frame(mut self, frame: SweepFrame) -> Self {
        self.frame = frame;
        self
    }

    /// Fix the section normal direction.
    #[inline]
    pub fn with_normal(mut self, normal: impl VectorLike) -> Self {
        self.normal = Some(normal.to_vector());
        self
    }

    /// Set the binormal reference direction.
    #[inline]
    pub fn with_binormal(mut self, binormal: impl VectorLike) -> Self {
        self.binormal = Some(binormal.to_vector());
        self
    }

    /// Attach a support surface (`Face` or `Shell`) the path lies on.
    #[inline]
    pub fn with_support(mut self, support: &'a Shape) -> Self {
        self.support = Some(support);
        self
    }

    /// Attach an auxiliary guide curve (`Edge` or `Wire`).
    #[inline]
    pub fn with_guide(mut self, guide: &'a Shape) -> Self {
        self.guide = Some(guide);
        self
    }

    /// Set sweep approximation tolerance.
    #[inline]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Enable or disable cleaning internal seams.
    #[inline]
    pub fn with_clean(mut self, clean: bool) -> Self {
        self.clean = clean;
        self
    }

    /// Set combination [`Mode`].
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    fn validate(&self) -> Result<()> {
        let count = usize::from(self.normal.is_some())
            + usize::from(self.binormal.is_some())
            + usize::from(self.support.is_some())
            + usize::from(self.guide.is_some());
        if count > 1 {
            return Err(B123dError::invalid_argument(
                "at most one of normal, binormal, support, and guide may be specified for sweep",
            ));
        }
        if count > 0 && self.frame != SweepFrame::Corrected {
            return Err(B123dError::invalid_argument(
                "normal, binormal, support, or guide cannot be combined with a non-default sweep frame",
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "sweep tolerance must be finite and positive, got {}",
                self.tolerance
            )));
        }
        Ok(())
    }

    fn to_sweep_options(&self, make_solid: bool) -> SweepOptions {
        let mut opts = SweepOptions::new()
            .with_make_solid(make_solid)
            .with_transition(self.transition);
        opts.frame = self.frame;
        opts.tolerance = self.tolerance;
        if let Some(n) = self.normal {
            opts = opts.with_normal(n);
        }
        if let Some(b) = self.binormal {
            opts = opts.with_binormal(b);
        }
        opts
    }

    fn to_solid_sweep_options(&self) -> SolidSweepOptions {
        let frame_mode = if let Some(b) = self.binormal {
            SweepFrameMode::Binormal(b)
        } else {
            match self.frame {
                SweepFrame::Corrected => SweepFrameMode::CorrectedFrenet,
                SweepFrame::Frenet => SweepFrameMode::Frenet,
                SweepFrame::Fixed => SweepFrameMode::Binormal(Vector::Z),
            }
        };
        SolidSweepOptions::new()
            .with_frame_mode(frame_mode)
            .with_transition(self.transition)
            .with_clean(self.clean)
    }
}

// ---------------------------------------------------------------------------
// Shared `apply_to_target` and selection helpers
// ---------------------------------------------------------------------------

/// Apply `result` to `target` according to `mode` and `clean`, returning the
/// target's typed result shape.
///
/// Honors [`Mode::Add`], [`Mode::Subtract`], [`Mode::Intersect`],
/// [`Mode::Replace`], and [`Mode::Private`].
#[inline]
pub fn apply_to_target<T: GenericOpTarget>(
    target: &mut T,
    result: Shape,
    clean: bool,
    mode: Mode,
) -> Result<T::ResultShape> {
    target.apply_generic_result(result, None, clean, mode)
}

/// Apply `result` with explicit [`ShapeHistory`] to `target`, preserving
/// [`Select::Last`] and [`Select::New`] tracking on scoped builders.
#[inline]
pub fn apply_with_history<T: GenericOpTarget>(
    target: &mut T,
    result: Shape,
    history: ShapeHistory,
    clean: bool,
    mode: Mode,
) -> Result<T::ResultShape> {
    target.apply_generic_result(result, Some(history), clean, mode)
}

/// Return vertices matching `select` from a [`Builder`] or standalone
/// [`GenericOpTarget`].
///
/// For full `Select::Last` / `Select::New` history filtering on scoped
/// builders, prefer [`select_builder_vertices`].
#[inline]
pub fn select_target_vertices<T: GenericOpTarget>(
    target: &T,
    _select: Select,
) -> Result<ShapeList<Vertex>> {
    Ok(target.target_shape().vertices())
}

/// Select vertices from a scoped [`Builder`] honoring `Select::All`,
/// `Select::Last`, and `Select::New`.
#[inline]
pub fn select_builder_vertices<B: Builder>(
    builder: &B,
    select: Select,
) -> Result<ShapeList<Vertex>> {
    builder.vertices(select)
}

/// Select edges from a scoped [`Builder`] honoring `Select::All`,
/// `Select::Last`, and `Select::New`.
#[inline]
pub fn select_builder_edges<B: Builder>(builder: &B, select: Select) -> Result<ShapeList<Edge>> {
    builder.edges(select)
}

/// Select faces from a scoped [`Builder`] honoring `Select::All`,
/// `Select::Last`, and `Select::New`.
#[inline]
pub fn select_builder_faces<B: Builder>(builder: &B, select: Select) -> Result<ShapeList<Face>> {
    builder.faces(select)
}

/// Select solids from a scoped [`Builder`] honoring `Select::All`,
/// `Select::Last`, and `Select::New`.
#[inline]
pub fn select_builder_solids<B: Builder>(builder: &B, select: Select) -> Result<ShapeList<Solid>> {
    builder.solids(select)
}

/// Return edges matching `select` from a standalone or builder target.
pub fn select_target_edges<T: GenericOpTarget>(
    target: &T,
    select: Select,
) -> Result<ShapeList<Edge>> {
    let _ = select;
    Ok(target.target_shape().edges())
}

/// Return faces matching `select` from a standalone or builder target.
pub fn select_target_faces<T: GenericOpTarget>(
    target: &T,
    select: Select,
) -> Result<ShapeList<Face>> {
    let _ = select;
    Ok(target.target_shape().faces())
}

/// Return solids matching `select` from a standalone or builder target.
pub fn select_target_solids<T: GenericOpTarget>(
    target: &T,
    select: Select,
) -> Result<ShapeList<Solid>> {
    let _ = select;
    Ok(target.target_shape().solids())
}

// ---------------------------------------------------------------------------
// Internal shape helpers
// ---------------------------------------------------------------------------

fn flatten_non_empty(shapes: &[Shape]) -> Vec<Shape> {
    let mut out = Vec::new();
    for s in shapes {
        if s.is_empty() {
            continue;
        }
        out.push(s.clone());
    }
    out
}

fn unwrap_one_level(shape: &Shape) -> Result<Vec<Shape>> {
    if shape.is_empty() {
        return Ok(Vec::new());
    }
    if shape.shape_type() == ShapeType::Compound {
        unpack_compound(shape)
    } else {
        Ok(vec![shape.clone()])
    }
}

fn all_have_dim(shapes: &[Shape], dim: u8) -> bool {
    !shapes.is_empty() && shapes.iter().all(|s| s.dim() == Some(dim))
}

fn pack_preserving_dim(mut items: Vec<Shape>, source_shapes: &[Shape]) -> Result<Shape> {
    if items.is_empty() {
        return Ok(Shape::empty_compound());
    }
    let result = if items.len() == 1 {
        items.remove(0)
    } else {
        make_compound_from_shapes(&items)?
    };
    if all_have_dim(source_shapes, 3)
        || all_have_dim(source_shapes, 2)
        || all_have_dim(source_shapes, 1)
    {
        return wrap_compound_if_needed(result);
    }
    Ok(result)
}

fn wrap_compound_if_needed(shape: Shape) -> Result<Shape> {
    if shape.is_empty() || shape.shape_type() == ShapeType::Compound {
        Ok(shape)
    } else {
        make_compound_from_shapes(&[shape])
    }
}

fn wrap_typed_result(items: Vec<Shape>, all_3d: bool, all_2d: bool, all_1d: bool) -> Result<Shape> {
    if items.is_empty() {
        return Ok(Shape::empty_compound());
    }
    let compound = make_compound_from_shapes(&items)?;
    if all_3d || all_2d || all_1d {
        return Ok(compound);
    }
    if items.len() == 1 {
        Ok(items.into_iter().next().expect("single item"))
    } else {
        Ok(compound)
    }
}

fn rotate_shape_for_target(
    shape: &Shape,
    kind: TargetKind,
    rotation: InsertRotation,
) -> Result<Shape> {
    match kind {
        TargetKind::Builder(BuilderTag::BuildPart)
        | TargetKind::Builder(BuilderTag::BuildSheet) => match rotation {
            InsertRotation::None => Ok(shape.clone()),
            InsertRotation::Euler(rot) => shape.moved(rot),
            InsertRotation::AngleZ(_) => Err(B123dError::invalid_argument(
                "BuildPart/BuildSheet insert rotation must be a three-axis Rotation, not a scalar angle",
            )),
        },
        TargetKind::Builder(BuilderTag::BuildSketch)
        | TargetKind::Builder(BuilderTag::BuildLine) => match rotation {
            InsertRotation::None => Ok(shape.clone()),
            InsertRotation::AngleZ(angle_deg) => {
                if !angle_deg.is_finite() {
                    return Err(B123dError::invalid_argument(format!(
                        "insert rotation angle must be finite, got {angle_deg}"
                    )));
                }
                if angle_deg == 0.0 {
                    Ok(shape.clone())
                } else {
                    shape.rotated(Axis::Z, angle_deg)
                }
            }
            InsertRotation::Euler(_) => Ok(shape.clone()),
        },
        TargetKind::Standalone => match rotation {
            InsertRotation::None => Ok(shape.clone()),
            InsertRotation::AngleZ(angle_deg) => shape.rotated(Axis::Z, angle_deg),
            InsertRotation::Euler(rot) => shape.moved(rot),
        },
    }
}

fn shape_contains_vertex(shape: &Shape, vertex: &Vertex) -> bool {
    let pos = vertex.to_vector();
    shape.vertices().iter().any(|v| {
        v.as_shape().is_same(vertex.as_shape())
            || (v.to_vector() - pos).length() <= TOLERANCE * 10.0
    })
}

fn collect_matching_vertices(face: &Face, vertices: &[Vertex]) -> Vec<Vertex> {
    let face_verts = face.as_shape().vertices();
    let mut out = Vec::new();
    for v in &face_verts {
        let vp = v.to_vector();
        let matched = vertices.iter().any(|cand| {
            cand.as_shape().is_same(v.as_shape())
                || (cand.to_vector() - vp).length() <= TOLERANCE * 10.0
        });
        if matched {
            out.push(v.clone());
        }
    }
    out
}

fn collect_matching_edges(solid: &Solid, edges: &[Edge]) -> Vec<Edge> {
    let solid_edges = solid.as_shape().edges();
    let mut out = Vec::new();
    for e in &solid_edges {
        if edges
            .iter()
            .any(|cand| cand.as_shape().is_same(e.as_shape()))
        {
            out.push(e.clone());
        }
    }
    out
}

fn collect_matching_faces(solid: &Solid, faces: &[Face]) -> Vec<Face> {
    let solid_faces = solid.as_shape().faces();
    let mut out = Vec::new();
    for f in &solid_faces {
        if faces
            .iter()
            .any(|cand| cand.as_shape().is_same(f.as_shape()))
        {
            out.push(f.clone());
        }
    }
    out
}

fn filter_open_wire_interior_vertices(wire: &Wire, vertices: &[Vertex]) -> Result<Vec<Vertex>> {
    if wire.is_closed().unwrap_or(false) {
        return Ok(vertices.to_vec());
    }
    let start = Mixin1D::position_at(wire, 0.0, PositionMode::Parameter)?;
    let end = Mixin1D::position_at(wire, 1.0, PositionMode::Parameter)?;
    let tol = TOLERANCE * 10.0;
    Ok(vertices
        .iter()
        .filter(|v| {
            let p = v.to_vector();
            (p - start).length() > tol && (p - end).length() > tol
        })
        .cloned()
        .collect())
}

fn validate_sheet_boundary_vertices(
    target_faces: &[Face],
    vertices: &[Vertex],
    op_name: &str,
) -> Result<()> {
    for v in vertices {
        let supporting: Vec<&Face> = target_faces
            .iter()
            .filter(|f| shape_contains_vertex(f.as_shape(), v))
            .collect();
        if supporting.len() != 1 {
            return Err(B123dError::invalid_argument(format!(
                "BuildSheet {op_name} vertices must be on the free boundary of one face (found {})",
                supporting.len()
            )));
        }
        if supporting[0].surface_type()? != GeomType::Plane {
            return Err(B123dError::invalid_argument(format!(
                "BuildSheet can only {op_name} planar faces"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. `insert` / `add`
// ---------------------------------------------------------------------------

/// Insert `objects` into any [`GenericOpTarget`] (`BuildPart`, `BuildSketch`,
/// `BuildLine`, `BuildSheet`, or standalone shape) honoring `rotation`,
/// `clean`, `mode`, and active target locations.
///
/// Mirrors upstream `operations_generic.insert`.
pub fn insert<T: GenericOpTarget>(
    target: &mut T,
    objects: &[Shape],
    rotation: InsertRotation,
    clean: bool,
    mode: Mode,
) -> Result<T::ResultShape> {
    target.validate_generic_op(OperationKind::Insert)?;
    let kind = target.target_kind();
    let locations = target.target_locations();

    let mut rotated = Vec::new();
    for obj in objects {
        if obj.is_empty() {
            continue;
        }
        for item in unwrap_one_level(obj)? {
            if kind == TargetKind::Builder(BuilderTag::BuildSheet) {
                validate_sheet_insert_object(&item, mode)?;
            }
            rotated.push(rotate_shape_for_target(&item, kind, rotation)?);
        }
    }

    if rotated.is_empty() {
        return apply_to_target(target, Shape::empty_compound(), clean, Mode::Private);
    }

    let placed = place_shapes_at_locations(&rotated, &locations)?;
    let compound = if placed.len() == 1 {
        placed.into_iter().next().expect("single placed item")
    } else {
        make_compound_from_shapes(&placed)?
    };
    apply_to_target(target, compound, clean, mode)
}

/// Insert `objects` directly into a scoped [`Builder`], preserving pending-list
/// routing (`faces_to_pending = true` for `BuildPart`, `edges -> pending_edges`
/// for `BuildPart`/`BuildSketch`).
pub fn insert_into_builder<B: Builder>(
    builder: &mut B,
    objects: &[Shape],
    rotation: InsertRotation,
    clean: bool,
    mode: Mode,
) -> Result<Shape> {
    builder.validate_operation(OperationKind::Insert)?;
    let kind = TargetKind::Builder(builder.tag());
    let locations = builder.effective_locations();

    let mut rotated = Vec::new();
    for obj in objects {
        if obj.is_empty() {
            continue;
        }
        for item in unwrap_one_level(obj)? {
            if builder.tag() == BuilderTag::BuildSheet {
                validate_sheet_insert_object(&item, mode)?;
            }
            rotated.push(rotate_shape_for_target(&item, kind, rotation)?);
        }
    }

    if rotated.is_empty() {
        return Ok(Shape::empty_compound());
    }

    let placed = place_shapes_at_locations(&rotated, &locations)?;
    builder.add_to_context(&placed, true, clean, mode)?;
    if placed.len() == 1 {
        Ok(placed.into_iter().next().expect("single item"))
    } else {
        make_compound_from_shapes(&placed)
    }
}

/// Insert a finished or in-progress [`Builder`] into a receiving [`Builder`].
///
/// Mirrors upstream `insert(other_builder)`:
/// - Into `BuildPart`: inserts `source.place_output()` (world coordinates).
/// - Into `BuildSketch` / `BuildLine`: inserts `source.active_shape()` (local
///   construction coordinates).
/// - Into `BuildSheet`: verifies matching `sheet_parameters` when `source` is
///   another `BuildSheet`, otherwise inserts `source.place_output()`.
pub fn insert_builder_into<S: Builder, D: Builder>(
    target: &mut D,
    source: &S,
    rotation: InsertRotation,
    clean: bool,
    mode: Mode,
) -> Result<Shape> {
    let product = match target.tag() {
        BuilderTag::BuildPart | BuilderTag::BuildSheet => source.place_output()?,
        BuilderTag::BuildSketch | BuilderTag::BuildLine => source.active_shape().clone(),
    };
    if product.is_empty() {
        return Ok(Shape::empty_compound());
    }
    insert_into_builder(target, &[product], rotation, clean, mode)
}

/// Deprecated alias for [`insert`] matching upstream `operations_generic.add`.
#[deprecated(note = "add() is deprecated; use insert() instead.")]
#[inline]
pub fn add<T: GenericOpTarget>(
    target: &mut T,
    objects: &[Shape],
    rotation: InsertRotation,
    clean: bool,
    mode: Mode,
) -> Result<T::ResultShape> {
    insert(target, objects, rotation, clean, mode)
}

fn validate_sheet_insert_object(item: &Shape, mode: Mode) -> Result<()> {
    let is_solid_bearing = matches!(item.shape_type(), ShapeType::Solid | ShapeType::CompSolid)
        || (item.shape_type() == ShapeType::Compound && !item.solids().is_empty());
    if is_solid_bearing {
        if mode != Mode::Subtract {
            return Err(B123dError::invalid_argument(
                "BuildSheet insert accepts Solids only with Mode::Subtract",
            ));
        }
        return Ok(());
    }
    if matches!(item.shape_type(), ShapeType::Face | ShapeType::Shell) {
        return Ok(());
    }
    if item.shape_type() == ShapeType::Compound && !item.faces().is_empty() {
        return Ok(());
    }
    Err(B123dError::invalid_argument(
        "BuildSheet insert accepts Face, Sketch, Shell, or a Solid cutter",
    ))
}

// ---------------------------------------------------------------------------
// 2. `bounding_box`
// ---------------------------------------------------------------------------

/// Compute 2D or 3D axis-aligned bounding boxes for `objects` and optionally
/// combine them into `target` according to `mode`.
///
/// Mirrors upstream `operations_generic.bounding_box`:
/// - When all inputs are 2D, produces planar XY rectangular [`Face`]s.
/// - Otherwise produces axis-aligned 3D box [`Solid`]s (skipping bare
///   [`Vertex`] inputs).
/// - When `objects` is empty, falls back to `target.target_shape()`.
pub fn bounding_box<T: GenericOpTarget>(
    target: &mut T,
    objects: Option<&[Shape]>,
    mode: Mode,
) -> Result<Shape> {
    target.validate_generic_op(OperationKind::BoundingBox)?;
    let owned_default;
    let list: &[Shape] = match objects {
        Some(objs) => objs,
        None => {
            let active = target.target_shape();
            if active.is_empty() {
                return Err(B123dError::invalid_argument("objects must be provided"));
            }
            owned_default = [active.clone()];
            &owned_default
        }
    };

    if list.is_empty() {
        return Err(B123dError::invalid_argument("objects must be provided"));
    }
    if list.iter().all(Shape::is_empty) {
        return Ok(Shape::empty_compound());
    }

    let result = compute_bounding_boxes(list)?;
    if mode != Mode::Private && target.target_kind() != TargetKind::Standalone {
        let _ = apply_to_target(target, result.clone(), true, mode)?;
    }
    Ok(result)
}

/// Compute the bounding box of `target`'s active shape and apply it with `mode`.
#[inline]
pub fn bounding_box_target<T: GenericOpTarget>(target: &mut T, mode: Mode) -> Result<Shape> {
    bounding_box(target, None, mode)
}

fn compute_bounding_boxes(objects: &[Shape]) -> Result<Shape> {
    let all_2d = objects
        .iter()
        .filter(|s| !s.is_empty())
        .all(|s| s.dim() == Some(2));

    if all_2d {
        let mut faces = Vec::new();
        for obj in objects {
            if obj.is_empty() {
                continue;
            }
            let bb = obj.bounding_box()?;
            let pts = [
                Vector::new(bb.xmin, bb.ymin, 0.0),
                Vector::new(bb.xmin, bb.ymax, 0.0),
                Vector::new(bb.xmax, bb.ymax, 0.0),
                Vector::new(bb.xmax, bb.ymin, 0.0),
            ];
            let face = Face::make_polygon(&pts, Some(&Plane::XY))?;
            faces.push(Shape::from(face));
        }
        return wrap_typed_result(faces, false, true, false);
    }

    let mut solids = Vec::new();
    for obj in objects {
        if obj.is_empty() || obj.shape_type() == ShapeType::Vertex {
            continue;
        }
        let bb = obj.bounding_box()?;
        let sz = bb.size();
        if sz.x <= TOLERANCE || sz.y <= TOLERANCE || sz.z <= TOLERANCE {
            continue;
        }
        let solid = Solid::make_box(sz.x, sz.y, sz.z)?;
        let placed = solid.as_shape().translated((bb.xmin, bb.ymin, bb.zmin))?;
        solids.push(placed);
    }
    wrap_typed_result(solids, true, false, false)
}

// ---------------------------------------------------------------------------
// 3. `chamfer`
// ---------------------------------------------------------------------------

/// Chamfer the given `objects` (edges for 3D solids, vertices for 1D wires,
/// 2D faces, and `BuildSheet` / `Shell` targets) using `options`.
///
/// Mirrors upstream `operations_generic.chamfer`.
pub fn chamfer<T: GenericOpTarget>(
    target: &mut T,
    objects: &[Shape],
    options: ChamferOptions<'_>,
) -> Result<T::ResultShape> {
    target.validate_generic_op(OperationKind::Chamfer)?;
    let (length, resolved_l2, angle) = options.validate_and_resolve()?;
    if objects.is_empty() {
        return Err(B123dError::invalid_argument("No objects provided"));
    }

    let active = target.target_shape();
    if active.is_empty() {
        return Err(B123dError::invalid_argument("Nothing to chamfer"));
    }

    let result = chamfer_shape(
        active,
        target.target_kind(),
        objects,
        length,
        resolved_l2,
        angle,
        options.reference,
    )?;
    apply_to_target(target, result, true, Mode::Replace)
}

/// Chamfer features selected by `select` on a scoped [`Builder`]:
/// edges for [`BuildPart`], vertices for [`BuildSketch`], [`crate::BuildLine`], and
/// [`crate::BuildSheet`].
pub fn chamfer_selected<B: Builder + GenericOpTarget>(
    builder: &mut B,
    select: Select,
    options: ChamferOptions<'_>,
) -> Result<B::ResultShape> {
    let items: Vec<Shape> = match builder.tag() {
        BuilderTag::BuildPart => builder
            .edges(select)?
            .into_iter()
            .map(Shape::from)
            .collect(),
        BuilderTag::BuildSketch | BuilderTag::BuildLine | BuilderTag::BuildSheet => builder
            .vertices(select)?
            .into_iter()
            .map(Shape::from)
            .collect(),
    };
    chamfer(builder, &items, options)
}

fn chamfer_shape(
    active: &Shape,
    kind: TargetKind,
    objects: &[Shape],
    length: f64,
    length2: Option<f64>,
    angle: Option<f64>,
    reference: Option<ChamferRef<'_>>,
) -> Result<Shape> {
    let is_sheet = kind == TargetKind::Builder(BuilderTag::BuildSheet)
        || active.shape_type() == ShapeType::Shell;
    if is_sheet {
        let vertices = require_all_vertices(objects, "BuildSheet chamfer takes only Vertices")?;
        let ref_edge = match reference {
            None => None,
            Some(ChamferRef::Edge(e)) => Some(e),
            Some(ChamferRef::Face(_)) => {
                return Err(B123dError::invalid_argument(
                    "BuildSheet chamfer reference must be an Edge",
                ));
            }
        };
        let target_faces: Vec<Face> = active.faces().into_vec();
        validate_sheet_boundary_vertices(&target_faces, &vertices, "chamfer")?;

        let mut new_faces = Vec::with_capacity(target_faces.len());
        for face in target_faces {
            let verts_in_face = collect_matching_vertices(&face, &vertices);
            if verts_in_face.is_empty() {
                new_faces.push(face);
            } else if let Some(ang) = angle {
                new_faces.push(face.chamfer_2d_angle(length, ang, &verts_in_face, ref_edge)?);
            } else {
                new_faces.push(face.chamfer_2d(length, length2, &verts_in_face, ref_edge)?);
            }
        }
        return Ok(Shape::from(sew_sheet_faces(&new_faces)?));
    }

    match active.dim() {
        Some(3) => {
            let edges = require_all_edges(objects, "3D chamfer operation takes only Edges")?;
            let ref_face = match reference {
                None => None,
                Some(ChamferRef::Face(f)) => Some(f),
                Some(ChamferRef::Edge(_)) => {
                    return Err(B123dError::invalid_argument(
                        "3D chamfer reference must be a Face",
                    ));
                }
            };
            let solids = active.solids();
            if solids.is_empty() {
                return Err(B123dError::invalid_argument("Nothing to chamfer"));
            }
            let mut out = Vec::with_capacity(solids.len());
            for solid in solids.iter() {
                let matched = collect_matching_edges(solid, &edges);
                if matched.is_empty() {
                    out.push(Shape::from(solid.clone()));
                    continue;
                }
                let ref_faces: Vec<Face> = match ref_face {
                    Some(rf) => {
                        let mf = collect_matching_faces(solid, std::slice::from_ref(rf));
                        if mf.is_empty() {
                            vec![rf.clone()]
                        } else {
                            mf
                        }
                    }
                    None => Vec::new(),
                };
                let chamfered = if let Some(ang) = angle {
                    solid.chamfer_edges_angle(length, ang, &matched, &ref_faces)?
                } else if let Some(l2) = length2 {
                    solid.chamfer_edges_asym(length, l2, &matched, &ref_faces)?
                } else {
                    solid.chamfer_edges(length, &matched)?
                };
                out.push(Shape::from(chamfered));
            }
            wrap_typed_result(out, true, false, false)
        }
        Some(2) => {
            let vertices =
                require_all_vertices(objects, "2D chamfer operation takes only Vertices")?;
            let ref_edge = match reference {
                None => None,
                Some(ChamferRef::Edge(e)) => Some(e),
                Some(ChamferRef::Face(_)) => {
                    return Err(B123dError::invalid_argument(
                        "2D chamfer reference must be an Edge",
                    ));
                }
            };
            let faces = active.faces();
            if faces.is_empty() {
                return Err(B123dError::invalid_argument("Nothing to chamfer"));
            }
            let mut new_faces = Vec::with_capacity(faces.len());
            for face in faces.iter() {
                let verts_in_face = collect_matching_vertices(face, &vertices);
                if verts_in_face.is_empty() {
                    new_faces.push(Shape::from(face.clone()));
                } else if let Some(ang) = angle {
                    new_faces.push(Shape::from(face.chamfer_2d_angle(
                        length,
                        ang,
                        &verts_in_face,
                        ref_edge,
                    )?));
                } else {
                    new_faces.push(Shape::from(face.chamfer_2d(
                        length,
                        length2,
                        &verts_in_face,
                        ref_edge,
                    )?));
                }
            }
            wrap_typed_result(new_faces, false, true, false)
        }
        Some(1) => {
            let vertices =
                require_all_vertices(objects, "1D chamfer operation takes only Vertices")?;
            let ref_edge = match reference {
                None => None,
                Some(ChamferRef::Edge(e)) => Some(e),
                Some(ChamferRef::Face(_)) => {
                    return Err(B123dError::invalid_argument(
                        "1D chamfer reference must be an Edge",
                    ));
                }
            };
            let wire = extract_primary_wire(active)?;
            let interior = filter_open_wire_interior_vertices(&wire, &vertices)?;
            let new_wire =
                wire.chamfer_2d_with_reference(&interior, length, length2, angle, ref_edge)?;
            Ok(Shape::from(new_wire))
        }
        _ => Err(B123dError::invalid_argument("Invalid object dimension")),
    }
}

// ---------------------------------------------------------------------------
// 4. `fillet`
// ---------------------------------------------------------------------------

/// Fillet the given `objects` (edges for 3D solids, vertices for 1D wires,
/// 2D faces, and `BuildSheet` / `Shell` targets) with constant circular
/// `radius`.
///
/// Open-wire endpoints are automatically skipped.
/// Mirrors upstream `operations_generic.fillet`.
pub fn fillet<T: GenericOpTarget>(
    target: &mut T,
    objects: &[Shape],
    radius: f64,
) -> Result<T::ResultShape> {
    target.validate_generic_op(OperationKind::Fillet)?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "fillet radius must be finite and positive, got {radius}"
        )));
    }
    if objects.is_empty() {
        return Err(B123dError::invalid_argument("No objects provided"));
    }

    let active = target.target_shape();
    if active.is_empty() {
        return Err(B123dError::invalid_argument("Nothing to fillet"));
    }

    let result = fillet_shape(active, target.target_kind(), objects, radius)?;
    apply_to_target(target, result, true, Mode::Replace)
}

/// Fillet features selected by `select` on a scoped [`Builder`]:
/// edges for [`BuildPart`], vertices for [`BuildSketch`], [`crate::BuildLine`], and
/// [`crate::BuildSheet`].
pub fn fillet_selected<B: Builder + GenericOpTarget>(
    builder: &mut B,
    select: Select,
    radius: f64,
) -> Result<B::ResultShape> {
    let items: Vec<Shape> = match builder.tag() {
        BuilderTag::BuildPart => builder
            .edges(select)?
            .into_iter()
            .map(Shape::from)
            .collect(),
        BuilderTag::BuildSketch | BuilderTag::BuildLine | BuilderTag::BuildSheet => builder
            .vertices(select)?
            .into_iter()
            .map(Shape::from)
            .collect(),
    };
    fillet(builder, &items, radius)
}

fn fillet_shape(active: &Shape, kind: TargetKind, objects: &[Shape], radius: f64) -> Result<Shape> {
    let is_sheet = kind == TargetKind::Builder(BuilderTag::BuildSheet)
        || active.shape_type() == ShapeType::Shell;
    if is_sheet {
        let vertices = require_all_vertices(objects, "BuildSheet fillet takes only Vertices")?;
        let target_faces: Vec<Face> = active.faces().into_vec();
        validate_sheet_boundary_vertices(&target_faces, &vertices, "fillet")?;

        let mut new_faces = Vec::with_capacity(target_faces.len());
        for face in target_faces {
            let verts_in_face = collect_matching_vertices(&face, &vertices);
            if verts_in_face.is_empty() {
                new_faces.push(face);
            } else {
                new_faces.push(face.fillet_2d(radius, &verts_in_face)?);
            }
        }
        return Ok(Shape::from(sew_sheet_faces(&new_faces)?));
    }

    match active.dim() {
        Some(3) => {
            let edges = require_all_edges(objects, "3D fillet operation takes only Edges")?;
            let solids = active.solids();
            if solids.is_empty() {
                return Err(B123dError::invalid_argument("Nothing to fillet"));
            }
            let mut out = Vec::with_capacity(solids.len());
            for solid in solids.iter() {
                let matched = collect_matching_edges(solid, &edges);
                if matched.is_empty() {
                    out.push(Shape::from(solid.clone()));
                } else {
                    out.push(Shape::from(solid.fillet_edges(radius, &matched)?));
                }
            }
            wrap_typed_result(out, true, false, false)
        }
        Some(2) => {
            let vertices =
                require_all_vertices(objects, "2D fillet operation takes only Vertices")?;
            let faces = active.faces();
            if faces.is_empty() {
                return Err(B123dError::invalid_argument("Nothing to fillet"));
            }
            let mut new_faces = Vec::with_capacity(faces.len());
            for face in faces.iter() {
                let verts_in_face = collect_matching_vertices(face, &vertices);
                if verts_in_face.is_empty() {
                    new_faces.push(Shape::from(face.clone()));
                } else {
                    new_faces.push(Shape::from(face.fillet_2d(radius, &verts_in_face)?));
                }
            }
            wrap_typed_result(new_faces, false, true, false)
        }
        Some(1) => {
            let vertices =
                require_all_vertices(objects, "1D fillet operation takes only Vertices")?;
            let wire = extract_primary_wire(active)?;
            let interior = filter_open_wire_interior_vertices(&wire, &vertices)?;
            let new_wire = wire.fillet_2d(radius, &interior)?;
            Ok(Shape::from(new_wire))
        }
        _ => Err(B123dError::invalid_argument("Invalid object dimension")),
    }
}

fn require_all_edges(objects: &[Shape], err_msg: &'static str) -> Result<Vec<Edge>> {
    let mut out = Vec::with_capacity(objects.len());
    for obj in objects {
        if obj.shape_type() != ShapeType::Edge {
            return Err(B123dError::invalid_argument(err_msg));
        }
        out.push(Edge::try_from(obj.clone())?);
    }
    Ok(out)
}

fn require_all_vertices(objects: &[Shape], err_msg: &'static str) -> Result<Vec<Vertex>> {
    let mut out = Vec::with_capacity(objects.len());
    for obj in objects {
        if obj.shape_type() != ShapeType::Vertex {
            return Err(B123dError::invalid_argument(err_msg));
        }
        out.push(Vertex::try_from(obj.clone())?);
    }
    Ok(out)
}

fn extract_primary_wire(shape: &Shape) -> Result<Wire> {
    if shape.shape_type() == ShapeType::Wire {
        return Wire::try_from(shape.clone());
    }
    let wires = shape.wires();
    if let Some(first) = wires.first() {
        return Ok(first.clone());
    }
    let edges: Vec<Edge> = shape.edges().into_vec();
    if edges.is_empty() {
        return Err(B123dError::invalid_argument("Nothing to modify"));
    }
    let combined = Wire::combine_edges(&edges, TOLERANCE)?;
    combined
        .into_vec()
        .into_iter()
        .next()
        .ok_or_else(|| B123dError::invalid_argument("Unable to form wire from 1D shape"))
}

// ---------------------------------------------------------------------------
// 5. `mirror`
// ---------------------------------------------------------------------------

/// Mirror `objects` (or `target`'s active shape when `objects` is `None`)
/// across `about` plane and apply the result to `target` with `mode`.
///
/// On [`crate::BuildSheet`], restricts inputs to `Face`/`Shell`/`Sketch` and reverses
/// mirrored face orientations to preserve the outward material-side normal
/// convention (matching upstream `operations_generic.mirror`).
pub fn mirror<T: GenericOpTarget>(
    target: &mut T,
    objects: Option<&[Shape]>,
    about: Plane,
    mode: Mode,
) -> Result<T::ResultShape> {
    target.validate_generic_op(OperationKind::Mirror)?;
    let owned_default;
    let list: &[Shape] = match objects {
        Some(objs) => objs,
        None => {
            let active = target.target_shape();
            if active.is_empty() {
                return Err(B123dError::invalid_argument("objects must be provided"));
            }
            owned_default = [active.clone()];
            &owned_default
        }
    };
    if list.is_empty() {
        return Err(B123dError::invalid_argument("objects must be provided"));
    }

    if target.target_kind() == TargetKind::Builder(BuilderTag::BuildSheet) {
        let mut source_faces = Vec::new();
        for obj in list {
            match obj.shape_type() {
                ShapeType::Face => source_faces.push(Face::try_from(obj.clone())?),
                ShapeType::Shell | ShapeType::Compound => {
                    let faces = obj.faces();
                    if obj.shape_type() == ShapeType::Compound && faces.is_empty() {
                        return Err(B123dError::invalid_argument(
                            "BuildSheet mirror accepts only Face, Sketch, or Shell",
                        ));
                    }
                    source_faces.extend(faces.into_vec());
                }
                _ => {
                    return Err(B123dError::invalid_argument(
                        "BuildSheet mirror accepts only Face, Sketch, or Shell",
                    ));
                }
            }
        }
        // Reflection flips handedness; reverse mirrored faces so outward normals remain consistent.
        let mut mirrored_faces = Vec::with_capacity(source_faces.len());
        for face in source_faces {
            let reflected = face.as_shape().mirrored(Some(about))?;
            let reversed = Mixin2D::reversed(&Face::try_from(reflected)?)?;
            mirrored_faces.push(reversed);
        }
        let sheet = sew_sheet_faces(&mirrored_faces)?;
        return apply_to_target(target, Shape::from(sheet), true, mode);
    }

    let mut mirrored = Vec::with_capacity(list.len());
    for obj in list {
        if obj.is_empty() {
            continue;
        }
        mirrored.push(obj.mirrored(Some(about))?);
    }
    let result = pack_preserving_dim(mirrored, list)?;
    apply_to_target(target, result, true, mode)
}

/// Mirror `target`'s active shape across `about` with `mode`.
#[inline]
pub fn mirror_target<T: GenericOpTarget>(
    target: &mut T,
    about: Plane,
    mode: Mode,
) -> Result<T::ResultShape> {
    mirror(target, None, about, mode)
}

// ---------------------------------------------------------------------------
// 6. `offset`
// ---------------------------------------------------------------------------

/// Offset 1D edges/wires, 2D planar or curved faces, or 3D solids according to
/// `options` and apply the result to `target`.
///
/// Mirrors upstream `operations_generic.offset`:
/// - Planar faces offset outer wires by `+amount` and inner hole wires by
///   `-amount` (subtracting inner hole faces when present).
/// - Non-planar faces offset geodesically within their own carrier surface via
///   [`uv_offset_face_with_options`].
/// - Solids offset via [`Solid::offset_solid`] (with optional `openings`
///   filtered to faces belonging to each solid) and [`Solid::fix`].
/// - Single line edges preserve their construction plane.
pub fn offset<T: GenericOpTarget>(
    target: &mut T,
    objects: Option<&[Shape]>,
    options: &OffsetOptions<'_>,
) -> Result<T::ResultShape> {
    target.validate_generic_op(OperationKind::Offset)?;
    if !options.amount.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "offset amount must be finite, got {}",
            options.amount
        )));
    }

    let owned_default;
    let list: &[Shape] = match objects {
        Some(objs) => objs,
        None => {
            let active = target.target_shape();
            if active.is_empty() {
                return Err(B123dError::invalid_argument("objects must be provided"));
            }
            owned_default = [active.clone()];
            &owned_default
        }
    };
    if list.is_empty() {
        return Err(B123dError::invalid_argument("objects must be provided"));
    }

    let mut edges: Vec<Edge> = Vec::new();
    let mut faces: Vec<Face> = Vec::new();
    let mut solids: Vec<Solid> = Vec::new();

    for obj in list {
        collect_offset_targets(obj, &mut edges, &mut faces, &mut solids)?;
    }

    let mut new_objects: Vec<Shape> = Vec::new();

    for face in faces {
        let offset_faces = offset_single_face(&face, options)?;
        new_objects.extend(offset_faces.into_iter().map(Shape::from));
    }

    if !edges.is_empty() {
        let offset_wires = offset_edges(&edges, options)?;
        new_objects.extend(offset_wires.into_iter().map(Shape::from));
    }

    for solid in solids {
        let matching_openings: Vec<Face> = if options.openings.is_empty() {
            Vec::new()
        } else {
            collect_matching_faces(&solid, options.openings)
        };
        let off = solid
            .offset_solid(&matching_openings, options.amount, options.kind)?
            .fix()?;
        new_objects.push(Shape::from(off));
    }

    let all_3d = list
        .iter()
        .filter(|s| !s.is_empty())
        .all(|s| s.dim() == Some(3));
    let all_2d = list
        .iter()
        .filter(|s| !s.is_empty())
        .all(|s| s.dim() == Some(2));
    let all_1d = list
        .iter()
        .filter(|s| !s.is_empty())
        .all(|s| s.dim() == Some(1));
    let result = wrap_typed_result(new_objects, all_3d, all_2d, all_1d)?;

    apply_to_target(target, result, true, options.mode)
}

/// Offset `target`'s active shape using `options`.
#[inline]
pub fn offset_target<T: GenericOpTarget>(
    target: &mut T,
    options: &OffsetOptions<'_>,
) -> Result<T::ResultShape> {
    offset(target, None, options)
}

fn collect_offset_targets(
    obj: &Shape,
    edges: &mut Vec<Edge>,
    faces: &mut Vec<Face>,
    solids: &mut Vec<Solid>,
) -> Result<()> {
    if obj.is_empty() {
        return Ok(());
    }
    match obj.shape_type() {
        ShapeType::Compound => {
            for child in unpack_compound(obj)? {
                collect_offset_targets(&child, edges, faces, solids)?;
            }
        }
        ShapeType::CompSolid => {
            solids.extend(obj.solids().into_vec());
        }
        ShapeType::Solid => solids.push(Solid::try_from(obj.clone())?),
        ShapeType::Face => faces.push(Face::try_from(obj.clone())?),
        ShapeType::Shell => faces.extend(obj.faces().into_vec()),
        ShapeType::Edge => edges.push(Edge::try_from(obj.clone())?),
        ShapeType::Wire => edges.extend(obj.edges().into_vec()),
        other => {
            return Err(B123dError::invalid_argument(format!(
                "Unsupported shape type {other} for offset"
            )));
        }
    }
    Ok(())
}

fn offset_single_face(face: &Face, options: &OffsetOptions<'_>) -> Result<Vec<Face>> {
    if !Mixin2D::is_planar(face)? {
        let uv_opts = UvOffsetOptions {
            kind: options.kind,
            tolerance: TOLERANCE,
        };
        return Ok(uv_offset_face_with_options(face, options.amount, uv_opts)?.into_vec());
    }

    let mut outer_wire = face
        .outer_wire()?
        .offset_2d(options.amount, options.kind, true)?;
    if let Some(min_len) = options.min_edge_length {
        outer_wire = outer_wire.fix_wire(min_len, true)?;
    }

    let mut inner_wires = Vec::new();
    for inner in face.inner_wires()?.into_vec() {
        if let Ok(mut off_inner) = inner.offset_2d(-options.amount, options.kind, true) {
            if let Some(min_len) = options.min_edge_length {
                if let Ok(fixed) = off_inner.fix_wire(min_len, true) {
                    off_inner = fixed;
                }
            }
            inner_wires.push(off_inner);
        }
    }

    let mut new_face = Face::make_from_wire(&outer_wire, true)?;
    let orig_normal = Mixin2D::normal_at(face, 0.5, 0.5)?;
    let new_normal = Mixin2D::normal_at(&new_face, 0.5, 0.5)?;
    if (new_normal - orig_normal).length() > 1e-3 {
        new_face = Mixin2D::reversed(&new_face)?;
    }

    if inner_wires.is_empty() {
        return Ok(vec![new_face]);
    }

    let inner_faces: Vec<Shape> = inner_wires
        .into_iter()
        .filter_map(|w| Face::make_from_wire(&w, true).ok().map(Shape::from))
        .collect();
    if inner_faces.is_empty() {
        return Ok(vec![new_face]);
    }
    let cut = new_face.as_shape().cut_many(&inner_faces)?;
    let cut_faces = cut.faces().into_vec();
    if cut_faces.is_empty() {
        Ok(vec![new_face])
    } else {
        Ok(cut_faces)
    }
}

fn offset_edges(edges: &[Edge], options: &OffsetOptions<'_>) -> Result<Vec<Wire>> {
    if edges.len() == 1 && edges[0].geom_type()? == GeomType::Line {
        let line = &edges[0];
        let plane = Mixin1D::common_plane(line, &[], TOLERANCE)?.unwrap_or(Plane::XY);
        let wire = Wire::make_wire(std::slice::from_ref(line))?;
        return offset_line_with_side(&wire, line, &plane, options);
    }

    let wires = Wire::combine_edges(edges, TOLERANCE)?;
    let mut out = Vec::with_capacity(wires.len());
    for wire in wires.into_vec() {
        let dist = match options.side {
            Side::Left | Side::Both => options.amount,
            Side::Right => -options.amount,
        };
        let mut off = wire.offset_2d(dist, options.kind, options.closed)?;
        if let Some(min_len) = options.min_edge_length {
            let is_closed = off.is_closed().unwrap_or(options.closed);
            off = off.fix_wire(min_len, is_closed)?;
        }
        out.push(off);
    }
    Ok(out)
}

fn offset_line_with_side(
    wire: &Wire,
    line: &Edge,
    plane: &Plane,
    options: &OffsetOptions<'_>,
) -> Result<Vec<Wire>> {
    if options.side == Side::Both {
        let d = options.amount.abs();
        if d <= TOLERANCE {
            return Ok(vec![wire.clone()]);
        }
        let p0 = Mixin1D::position_at(line, 0.0, PositionMode::Parameter)?;
        let p1 = Mixin1D::position_at(line, 1.0, PositionMode::Parameter)?;
        let line_dir = (p1 - p0)
            .try_normalized()
            .map_err(|_| B123dError::invalid_geometry("cannot offset zero-length line edge"))?;

        let left = line.offset_2d(d, Some(*plane), options.kind)?;
        let right = line.offset_2d(-d, Some(*plane), options.kind)?;
        if !options.closed {
            return Ok(vec![Wire::make_wire(&[left])?, Wire::make_wire(&[right])?]);
        }

        let l0 = Mixin1D::position_at(&left, 0.0, PositionMode::Parameter)?;
        let l1 = Mixin1D::position_at(&left, 1.0, PositionMode::Parameter)?;
        let r0 = Mixin1D::position_at(&right, 0.0, PositionMode::Parameter)?;
        let r1 = Mixin1D::position_at(&right, 1.0, PositionMode::Parameter)?;

        let (cap_end, cap_start) = if options.kind == Kind::Arc {
            (
                Edge::make_tangent_arc(l1, line_dir, r1)?,
                Edge::make_tangent_arc(r0, -line_dir, l0)?,
            )
        } else {
            (Edge::make_line(l1, r1)?, Edge::make_line(r0, l0)?)
        };

        let right_rev = right.reversed()?;
        let mut out = Wire::make_wire_sequenced(&[left, cap_end, right_rev, cap_start], true)?;
        if let Some(min_len) = options.min_edge_length {
            out = out.fix_wire(min_len, true)?;
        }
        return Ok(vec![out]);
    }
    let signed = match options.side {
        Side::Left => options.amount,
        Side::Right => -options.amount,
        Side::Both => unreachable!(),
    };
    let shifted = line.offset_2d(signed, Some(*plane), options.kind)?;
    if !options.closed {
        return Ok(vec![Wire::make_wire(&[shifted])?]);
    }
    let p0 = Mixin1D::position_at(line, 0.0, PositionMode::Parameter)?;
    let p1 = Mixin1D::position_at(line, 1.0, PositionMode::Parameter)?;
    let q0 = Mixin1D::position_at(&shifted, 0.0, PositionMode::Parameter)?;
    let q1 = Mixin1D::position_at(&shifted, 1.0, PositionMode::Parameter)?;
    let cap1 = Edge::make_line(p1, q1)?;
    let cap2 = Edge::make_line(q0, p0)?;
    Ok(vec![Wire::make_wire(&[line.clone(), cap1, shifted, cap2])?])
}

// ---------------------------------------------------------------------------
// 7. `project_to_plane`, `project_points_to_plane`, and deprecated `project`
// ---------------------------------------------------------------------------

/// Project `points` orthogonally onto `workplane`, returning their local
/// `(x, y, 0)` coordinates on `workplane`.
pub fn project_points_to_plane(points: &[Vector], workplane: Plane) -> Vec<Vector> {
    points
        .iter()
        .map(|&p| {
            let local = workplane.to_local_coords(p);
            Vector::new(local.x, local.y, 0.0)
        })
        .collect()
}

/// Project `objects` onto `workplane` along its normal (each object from its
/// own side), returning the result in `workplane`'s local XY coordinates and
/// integrating it into `target` according to `mode`.
///
/// Mirrors upstream `operations_generic.project_to_plane`:
/// - Applies to `BuildLine`, `BuildSketch`, and standalone targets.
/// - For `BuildLine`: projects edges of every input shape.
/// - For `BuildSketch`: rejects raw edges/wires unless `mode == Mode::Private`,
///   and fuses face shadows into silhouettes.
pub fn project_to_plane<T: GenericOpTarget>(
    target: &mut T,
    objects: &[Shape],
    workplane: Plane,
    mode: Mode,
) -> Result<Shape> {
    match target.target_kind() {
        TargetKind::Builder(BuilderTag::BuildPart)
        | TargetKind::Builder(BuilderTag::BuildSheet) => {
            return Err(B123dError::builder_state(
                "project_to_plane applies to BuildLine and BuildSketch; use project_to_shape in BuildPart",
            ));
        }
        TargetKind::Builder(BuilderTag::BuildLine)
        | TargetKind::Builder(BuilderTag::BuildSketch) => {
            target.validate_generic_op(OperationKind::ProjectToPlane)?;
        }
        TargetKind::Standalone => {}
    }

    let non_empty = flatten_non_empty(objects);
    if non_empty.is_empty() {
        return Ok(Shape::empty_compound());
    }

    let shape_list: Vec<Shape> = match target.target_kind() {
        TargetKind::Builder(BuilderTag::BuildLine) => {
            let mut edges = Vec::new();
            for obj in &non_empty {
                match obj.shape_type() {
                    ShapeType::Edge | ShapeType::Wire => edges.push(obj.clone()),
                    _ => {
                        edges.extend(obj.edges().into_iter().map(Shape::from));
                    }
                }
            }
            edges
        }
        TargetKind::Builder(BuilderTag::BuildSketch) if mode != Mode::Private => {
            if non_empty
                .iter()
                .any(|o| matches!(o.shape_type(), ShapeType::Edge | ShapeType::Wire))
            {
                return Err(B123dError::invalid_argument(
                    "Edges and wires can only be projected into BuildSketch in PRIVATE mode",
                ));
            }
            non_empty
        }
        _ => non_empty,
    };

    let with_faces: Vec<Shape> = shape_list
        .iter()
        .filter(|s| !matches!(s.shape_type(), ShapeType::Edge | ShapeType::Wire))
        .cloned()
        .collect();

    let screen = if with_faces.is_empty() {
        None
    } else {
        let comp = make_compound_from_shapes(&with_faces)?;
        let local_comp = comp.moved(workplane.location().inverse())?;
        let footprint = local_comp.bounding_box()?;
        let fc = footprint.center();
        let screen_center = workplane.from_local_coords(Vector::new(fc.x, fc.y, 0.0));
        let sz = footprint.size();
        let screen_plane = Plane::new(screen_center, Some(workplane.x_dir), workplane.z_dir)?;
        Some(Face::make_rect(
            2.0 * sz.x + 1.0,
            2.0 * sz.y + 1.0,
            &screen_plane,
        )?)
    };

    let mut projected_faces: Vec<Shape> = Vec::new();
    let mut edge_shadows: Vec<Shape> = Vec::new();

    for obj in &shape_list {
        let center = obj.center(CenterOf::BoundingBox)?;
        let above = workplane.to_local_coords(center).z > 0.0;
        let direction = if above {
            -workplane.z_dir
        } else {
            workplane.z_dir
        };

        if matches!(obj.shape_type(), ShapeType::Edge | ShapeType::Wire) {
            for edge in obj.edges().into_vec() {
                for shadow in curve_shadow(&edge, &workplane, direction)? {
                    edge_shadows.push(Shape::from(shadow));
                }
            }
            continue;
        }

        let Some(ref scr) = screen else {
            continue;
        };
        let mut shadows: Vec<Shape> = Vec::new();
        for face in obj.faces().into_vec() {
            for sh in face_shadow(&face, scr, direction)?.into_vec() {
                shadows.push(Shape::from(sh));
            }
        }
        if shadows.len() > 1 {
            let fused = shadows[0].fuse_many(&shadows[1..])?.clean()?;
            projected_faces.extend(fused.faces().into_iter().map(Shape::from));
        } else {
            projected_faces.extend(shadows);
        }
    }

    if edge_shadows.len() > 1 {
        let fused = edge_shadows[0].fuse_many(&edge_shadows[1..])?.clean()?;
        projected_faces.extend(fused.edges().into_iter().map(Shape::from));
    } else {
        projected_faces.extend(edge_shadows);
    }

    let inv_loc = workplane.location().inverse();
    let mut local_shapes = Vec::with_capacity(projected_faces.len());
    for s in projected_faces {
        local_shapes.push(s.moved(inv_loc)?);
    }

    let result = if local_shapes.is_empty() {
        Shape::empty_compound()
    } else {
        make_compound_from_shapes(&local_shapes)?
    };

    if mode != Mode::Private && target.target_kind() != TargetKind::Standalone {
        let _ = apply_to_target(target, result.clone(), true, mode)?;
    }
    Ok(result)
}

/// Deprecated unified projection helper mirroring upstream
/// `operations_generic.project`.
#[deprecated(
    note = "project is deprecated; use project_to_plane for a plane and project_to_shape for a shape."
)]
pub fn project<T: GenericOpTarget>(
    target: &mut T,
    objects: &[Shape],
    workplane: Option<Plane>,
    target_shape: Option<&Shape>,
    mode: Mode,
) -> Result<Shape> {
    let wp = match workplane {
        Some(p) => p,
        None => match target.target_kind() {
            TargetKind::Builder(BuilderTag::BuildLine)
            | TargetKind::Builder(BuilderTag::BuildSketch) => target
                .target_locations()
                .first()
                .copied()
                .unwrap_or_else(Location::identity)
                .to_plane()?,
            _ => {
                return Err(B123dError::invalid_argument(
                    "Either a workplane must be provided or a BuildLine/BuildSketch must be active",
                ));
            }
        },
    };

    if let Some(surf_target) = target_shape {
        let faces = surf_target.faces();
        let mut projected = Vec::new();
        for obj in objects {
            let center = obj.center(CenterOf::BoundingBox)?;
            let t_center = surf_target.center(CenterOf::BoundingBox)?;
            let to_target = (t_center - center).try_normalized().unwrap_or(wp.z_dir);
            let dir = if to_target.dot(wp.z_dir) < 0.0 {
                -wp.z_dir
            } else {
                wp.z_dir
            };
            for edge in obj.edges().into_vec() {
                for face in faces.iter() {
                    if let Ok(edges) = face.project_edge(&edge, dir) {
                        projected.extend(edges.into_iter().map(Shape::from));
                    }
                }
            }
        }
        let result = if projected.is_empty() {
            Shape::empty_compound()
        } else {
            make_compound_from_shapes(&projected)?
        };
        if mode != Mode::Private && target.target_kind() != TargetKind::Standalone {
            let _ = apply_to_target(target, result.clone(), true, mode)?;
        }
        return Ok(result);
    }

    // Point-only projection fallback.
    if !objects.is_empty() && objects.iter().all(|o| o.shape_type() == ShapeType::Vertex) {
        let mut out = Vec::with_capacity(objects.len());
        for obj in objects {
            let v = Vertex::try_from(obj.clone())?;
            let p = v.to_vector();
            let axis = Axis::new(p, wp.z_dir)?;
            let local_pt = match wp.intersect_axis(axis) {
                Some(GeomIntersection::Point(hit)) => {
                    let loc = wp.to_local_coords(hit);
                    Vector::new(loc.x, loc.y, 0.0)
                }
                _ => {
                    let loc = wp.to_local_coords(p);
                    Vector::new(loc.x, loc.y, 0.0)
                }
            };
            out.push(Shape::from(Vertex::from_vector(local_pt)?));
        }
        return make_compound_from_shapes(&out);
    }

    project_to_plane(target, objects, wp, mode)
}

// ---------------------------------------------------------------------------
// 8. `scale`
// ---------------------------------------------------------------------------

/// Scale `objects` (or `target`'s active shape when `objects` is `None`)
/// uniformly or non-uniformly about `about` (defaulting to each object's
/// location position), applying the result to `target` with `mode`.
///
/// Mirrors upstream `operations_generic.scale`.
pub fn scale<T: GenericOpTarget>(
    target: &mut T,
    objects: Option<&[Shape]>,
    by: ScaleFactor,
    about: Option<Vector>,
    mode: Mode,
) -> Result<T::ResultShape> {
    target.validate_generic_op(OperationKind::Scale)?;
    let owned_default;
    let list: &[Shape] = match objects {
        Some(objs) => objs,
        None => {
            let active = target.target_shape();
            if active.is_empty() {
                return Err(B123dError::invalid_argument("objects must be provided"));
            }
            owned_default = [active.clone()];
            &owned_default
        }
    };
    if list.is_empty() {
        return Err(B123dError::invalid_argument("objects must be provided"));
    }

    let mut scaled = Vec::with_capacity(list.len());
    for obj in list {
        if obj.is_empty() {
            continue;
        }
        let s = match by {
            ScaleFactor::Uniform(f) => obj.scaled(f, about)?,
            ScaleFactor::NonUniform(v) => obj.scaled_non_uniform(v, about)?,
        };
        scaled.push(s);
    }
    let result = pack_preserving_dim(scaled, list)?;
    apply_to_target(target, result, true, mode)
}

/// Scale `target`'s active shape by `by` about `about` with `mode`.
#[inline]
pub fn scale_target<T: GenericOpTarget>(
    target: &mut T,
    by: ScaleFactor,
    about: Option<Vector>,
    mode: Mode,
) -> Result<T::ResultShape> {
    scale(target, None, by, about, mode)
}

// ---------------------------------------------------------------------------
// 9. `split`
// ---------------------------------------------------------------------------

/// Split `objects` (or `target`'s active shape when `objects` is `None`) by
/// one or more `tools` (`Plane`, `Face`, or `Shell`), retaining pieces matching
/// `keep` and applying the result to `target` with `mode`.
///
/// Mirrors upstream `operations_generic.split`:
/// - On [`crate::BuildSheet`], requires `Mode::Replace` or `Mode::Private`, verifies
///   selected faces belong to the active sheet, and re-sews untouched + split
///   faces into a single shell.
/// - Standalone `Shell` inputs remain `Shell`s (or compounds of shells when
///   separated).
pub fn split<T: GenericOpTarget>(
    target: &mut T,
    objects: Option<&[Shape]>,
    tools: &[SplitTool],
    keep: Keep,
    mode: Mode,
) -> Result<T::ResultShape> {
    target.validate_generic_op(OperationKind::Split)?;
    if tools.is_empty() {
        return Err(B123dError::invalid_argument(
            "split requires at least one bisection tool",
        ));
    }

    let owned_default;
    let list: &[Shape] = match objects {
        Some(objs) => objs,
        None => {
            let active = target.target_shape();
            if active.is_empty() {
                return Err(B123dError::invalid_argument("objects must be provided"));
            }
            owned_default = [active.clone()];
            &owned_default
        }
    };
    if list.is_empty() {
        return Err(B123dError::invalid_argument("objects must be provided"));
    }

    if target.target_kind() == TargetKind::Builder(BuilderTag::BuildSheet) {
        if !matches!(mode, Mode::Replace | Mode::Private) {
            return Err(B123dError::invalid_argument(
                "BuildSheet split requires Mode::Replace or Mode::Private",
            ));
        }
        return split_sheet_target(target, list, tools, keep, mode);
    }

    let mut new_objects = Vec::new();
    for obj in list {
        if obj.is_empty() {
            continue;
        }
        let pieces = split_single_shape(obj, tools, keep)?;
        new_objects.extend(pieces);
    }

    let all_shells = list
        .iter()
        .filter(|s| !s.is_empty())
        .all(|s| s.shape_type() == ShapeType::Shell);
    let result = if all_shells {
        if new_objects.is_empty() {
            Shape::empty_compound()
        } else if new_objects.len() == 1 && new_objects[0].shape_type() == ShapeType::Shell {
            new_objects.remove(0)
        } else {
            make_compound_from_shapes(&new_objects)?
        }
    } else {
        pack_preserving_dim(new_objects, list)?
    };

    apply_to_target(target, result, false, mode)
}

/// Split `target`'s active shape by `tools` with `keep` and `mode`.
#[inline]
pub fn split_target<T: GenericOpTarget>(
    target: &mut T,
    tools: &[SplitTool],
    keep: Keep,
    mode: Mode,
) -> Result<T::ResultShape> {
    split(target, None, tools, keep, mode)
}

fn split_sheet_target<T: GenericOpTarget>(
    target: &mut T,
    list: &[Shape],
    tools: &[SplitTool],
    keep: Keep,
    mode: Mode,
) -> Result<T::ResultShape> {
    let current_faces: Vec<Face> = target.target_shape().faces().into_vec();
    let mut selected_faces = Vec::new();

    for obj in list {
        match obj.shape_type() {
            ShapeType::Face => {
                selected_faces.push(Face::try_from(obj.clone())?);
            }
            ShapeType::Shell => {
                selected_faces.extend(obj.faces().into_vec());
            }
            _ => {
                return Err(B123dError::invalid_argument(
                    "BuildSheet split accepts only Face or Shell",
                ));
            }
        }
    }

    for sel in &selected_faces {
        let belongs = current_faces
            .iter()
            .any(|cf| cf.as_shape().is_same(sel.as_shape()));
        if !belongs {
            return Err(B123dError::invalid_argument(
                "BuildSheet split objects must belong to the current sheet",
            ));
        }
    }

    let mut split_faces = Vec::new();
    for face in &selected_faces {
        let pieces = split_single_shape(face.as_shape(), tools, keep)?;
        for piece in pieces {
            split_faces.extend(piece.faces().into_vec());
        }
    }

    let mut combined: Vec<Face> = current_faces
        .into_iter()
        .filter(|cf| {
            !selected_faces
                .iter()
                .any(|sel| cf.as_shape().is_same(sel.as_shape()))
        })
        .collect();
    combined.extend(split_faces);

    if combined.is_empty() {
        return Err(B123dError::invalid_argument(
            "split removed the entire sheet",
        ));
    }
    let sheet = sew_sheet_faces(&combined)?;
    apply_to_target(target, Shape::from(sheet), true, mode)
}

fn split_single_shape(shape: &Shape, tools: &[SplitTool], keep: Keep) -> Result<Vec<Shape>> {
    if tools.len() == 1 {
        return apply_single_split(shape, &tools[0], keep);
    }
    // Multiple tools: iteratively split all pieces and retain all results (matching upstream Keep.ALL).
    let mut current = vec![shape.clone()];
    for tool in tools {
        let mut next = Vec::new();
        for piece in &current {
            next.extend(apply_single_split(piece, tool, Keep::All)?);
        }
        current = next;
    }
    Ok(current)
}

fn apply_single_split(shape: &Shape, tool: &SplitTool, keep: Keep) -> Result<Vec<Shape>> {
    match (tool, keep) {
        (SplitTool::Plane(plane), Keep::Both) => {
            let (top, bottom) = shape.split_by_plane_both(plane)?;
            let mut out = Vec::new();
            if !top.is_empty() {
                out.push(top);
            }
            if !bottom.is_empty() {
                out.push(bottom);
            }
            Ok(out)
        }
        (SplitTool::Plane(plane), other_keep) => {
            let part = shape.split_by_plane(plane, other_keep)?;
            if part.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![part])
            }
        }
        (SplitTool::Shape(cutter), Keep::Both) => {
            let (top, bottom) = shape.split_by_shape_both(cutter)?;
            let mut out = Vec::new();
            if !top.is_empty() {
                out.push(top);
            }
            if !bottom.is_empty() {
                out.push(bottom);
            }
            Ok(out)
        }
        (SplitTool::Shape(cutter), other_keep) => {
            let part = shape.split_by_shape(cutter, other_keep)?;
            if part.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![part])
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10. `sweep`
// ---------------------------------------------------------------------------

/// Sweep 1D (edges/wires -> shells), 2D (faces -> solids), or 3D (solids ->
/// swept solids) `sections` along `path`, applying the result to `target`
/// according to `params`.
///
/// Mirrors upstream `operations_generic.sweep`.
pub fn sweep<T: GenericOpTarget>(
    target: &mut T,
    sections: &[Shape],
    path: &Shape,
    params: &SweepParams<'_>,
) -> Result<T::ResultShape> {
    target.validate_generic_op(OperationKind::Sweep)?;
    params.validate()?;
    if path.is_empty() {
        return Err(B123dError::invalid_argument(
            "Cannot sweep along an empty path",
        ));
    }
    if sections.is_empty() {
        return Err(B123dError::invalid_argument("No sections provided"));
    }
    if sections.iter().all(Shape::is_empty) {
        return apply_to_target(target, Shape::empty_compound(), params.clean, Mode::Private);
    }

    let result = sweep_core(sections, path, params)?;
    apply_to_target(target, result, params.clean, params.mode)
}

/// Sweep inside a [`BuildPart`], defaulting `sections` to `pending_faces` and
/// `path` to `pending_edges` when omitted (and consuming whichever pending
/// lists are used).
pub fn sweep_in_part(
    part: &mut BuildPart,
    sections: Option<&[Shape]>,
    path: Option<&Shape>,
    params: &SweepParams<'_>,
) -> Result<Part> {
    part.validate_operation(OperationKind::Sweep)?;
    params.validate()?;

    let path_shape = match path {
        Some(p) => p.clone(),
        None => {
            if part.pending_edges.is_empty() {
                return Err(B123dError::invalid_argument("path must be provided"));
            }
            let edges = std::mem::take(&mut part.pending_edges);
            let wire = Wire::make_wire(&edges)?;
            Shape::from(wire)
        }
    };
    let section_shapes: Vec<Shape> = match sections {
        Some(s) => s.to_vec(),
        None => {
            if part.pending_faces.is_empty() {
                return Err(B123dError::invalid_argument("No sections provided"));
            }
            let faces = std::mem::take(&mut part.pending_faces);
            part.pending_face_planes.clear();
            faces.into_iter().map(Shape::from).collect()
        }
    };

    sweep(part, &section_shapes, &path_shape, params)
}

/// Sweep inside a [`BuildSketch`], defaulting `path` to `pending_edges` when
/// omitted (and consuming `pending_edges`).
pub fn sweep_in_sketch(
    sketch: &mut BuildSketch,
    sections: &[Shape],
    path: Option<&Shape>,
    params: &SweepParams<'_>,
) -> Result<Sketch> {
    sketch.validate_operation(OperationKind::Sweep)?;
    params.validate()?;

    let path_shape = match path {
        Some(p) => p.clone(),
        None => {
            if sketch.pending_edges.is_empty() {
                return Err(B123dError::invalid_argument("path must be provided"));
            }
            let edges = std::mem::take(&mut sketch.pending_edges).into_vec();
            let wire = Wire::make_wire(&edges)?;
            Shape::from(wire)
        }
    };

    sweep(sketch, sections, &path_shape, params)
}

fn sweep_core(sections: &[Shape], path: &Shape, params: &SweepParams<'_>) -> Result<Shape> {
    let path_wire = extract_primary_wire(path)?;
    let path_shape = Shape::from(path_wire);

    let mut edge_sections: Vec<Shape> = Vec::new();
    let mut face_sections: Vec<Face> = Vec::new();
    let mut solid_sections: Vec<Solid> = Vec::new();

    for sec in sections {
        if sec.is_empty() {
            continue;
        }
        match sec.shape_type() {
            ShapeType::Edge | ShapeType::Wire => edge_sections.push(sec.clone()),
            ShapeType::Face => face_sections.push(Face::try_from(sec.clone())?),
            ShapeType::Solid => solid_sections.push(Solid::try_from(sec.clone())?),
            ShapeType::Compound => {
                let solids = sec.solids();
                if !solids.is_empty() {
                    solid_sections.extend(solids.into_vec());
                } else {
                    let faces = sec.faces();
                    if !faces.is_empty() {
                        face_sections.extend(faces.into_vec());
                    } else {
                        edge_sections.extend(sec.edges().into_iter().map(Shape::from));
                    }
                }
            }
            other => {
                return Err(B123dError::invalid_argument(format!(
                    "Unsupported section type {other} for sweep"
                )));
            }
        }
    }

    let mut new_solids: Vec<Shape> = Vec::new();
    if !solid_sections.is_empty() {
        if params.multisection {
            return Err(B123dError::invalid_argument(
                "multisection doesn't apply when sweeping a Solid",
            ));
        }
        let s_opts = params.to_solid_sweep_options();
        for solid in &solid_sections {
            let swept = sweep_solid_with_options(solid, &path_shape, &s_opts)?;
            new_solids.push(Shape::from(swept));
        }
    }

    let aux = params.guide.or(params.support);
    if !face_sections.is_empty() {
        let opts = params.to_sweep_options(true);
        if params.multisection {
            let outer_shapes: Vec<Shape> = face_sections
                .iter()
                .map(|f| f.outer_wire().map(Shape::from))
                .collect::<Result<Vec<_>>>()?;
            let swept = if let Some(aux_shape) = aux {
                <Solid as Mixin3D>::sweep_with_guide(
                    &outer_shapes,
                    &path_shape,
                    Some(aux_shape),
                    &opts,
                )?
            } else {
                Shape::from(<Solid as Mixin3D>::sweep_multi(
                    &outer_shapes,
                    &path_shape,
                    &opts,
                )?)
            };
            let swept = if params.clean {
                clean_if_enabled(swept)?
            } else {
                swept
            };
            new_solids.push(swept);
        } else {
            for face in &face_sections {
                let face_shape = Shape::from(face.clone());
                let swept = if let Some(aux_shape) = aux {
                    <Solid as Mixin3D>::sweep_with_guide(
                        std::slice::from_ref(&face_shape),
                        &path_shape,
                        Some(aux_shape),
                        &opts,
                    )?
                } else {
                    Shape::from(<Solid as Mixin3D>::sweep(&face_shape, &path_shape, &opts)?)
                };
                let swept = if params.clean {
                    clean_if_enabled(swept)?
                } else {
                    swept
                };
                new_solids.push(swept);
            }
        }
    }

    let mut new_shells: Vec<Shape> = Vec::new();
    if !edge_sections.is_empty() {
        let opts = params.to_sweep_options(false);
        if params.multisection {
            let swept =
                <Solid as Mixin3D>::sweep_with_guide(&edge_sections, &path_shape, aux, &opts)?;
            let swept = if params.clean {
                clean_if_enabled(swept)?
            } else {
                swept
            };
            new_shells.push(swept);
        } else {
            for sec in &edge_sections {
                let swept = <Solid as Mixin3D>::sweep_with_guide(
                    std::slice::from_ref(sec),
                    &path_shape,
                    aux,
                    &opts,
                )?;
                let swept = if params.clean {
                    clean_if_enabled(swept)?
                } else {
                    swept
                };
                new_shells.push(swept);
            }
        }
    }

    if !new_solids.is_empty() {
        make_compound_from_shapes(&new_solids)
    } else if !new_shells.is_empty() {
        make_compound_from_shapes(&new_shells)
    } else {
        Ok(Shape::empty_compound())
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::types::{BuildLine, BuildSheet};
    use b123d_core::enums::SheetSurface;
    use b123d_topology::SheetMetalParameters;
    use std::f64::consts::PI;

    fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: expected {expected}, got {actual} (diff = {})",
            (actual - expected).abs()
        );
    }

    fn make_rect_part(dx: f64, dy: f64, dz: f64) -> BuildPart {
        let mut p = BuildPart::new();
        let bx = Solid::make_box(dx, dy, dz).unwrap();
        insert(
            &mut p,
            &[Shape::from(bx)],
            InsertRotation::None,
            true,
            Mode::Add,
        )
        .unwrap();
        p
    }

    fn make_rect_sketch(w: f64, h: f64) -> BuildSketch {
        let mut s = BuildSketch::new();
        let face = Face::make_rect(w, h, &Plane::XY).unwrap();
        insert(
            &mut s,
            &[Shape::from(face)],
            InsertRotation::None,
            true,
            Mode::Add,
        )
        .unwrap();
        s
    }

    fn make_polyline_builder(pts: &[(f64, f64, f64)]) -> BuildLine {
        let mut l = BuildLine::new();
        let mut edges = Vec::new();
        for pair in pts.windows(2) {
            edges.push(Edge::make_line(pair[0], pair[1]).unwrap());
        }
        let wire = Wire::make_wire(&edges).unwrap();
        insert(
            &mut l,
            &[Shape::from(wire)],
            InsertRotation::None,
            true,
            Mode::Add,
        )
        .unwrap();
        l
    }

    fn make_sheet_builder(w: f64, h: f64) -> BuildSheet {
        let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap();
        let mut sh = BuildSheet::new(params).unwrap();
        let base = Face::make_rect(w, h, &Plane::XY).unwrap();
        insert(
            &mut sh,
            &[Shape::from(base)],
            InsertRotation::None,
            true,
            Mode::Add,
        )
        .unwrap();
        sh
    }

    #[test]
    fn insert_across_builders_and_sheet_rules() {
        let mut part = BuildPart::new();
        let bx = Solid::make_box(10.0, 10.0, 10.0).unwrap();
        insert(
            &mut part,
            &[Shape::from(bx.clone())],
            InsertRotation::Euler(Rotation::from_euler(0.0, 0.0, 45.0)),
            true,
            Mode::Add,
        )
        .unwrap();
        assert_close(
            part.part_local.as_shape().volume(),
            1000.0,
            1e-3,
            "part insert",
        );
        assert!(insert(
            &mut part,
            &[Shape::from(bx.clone())],
            InsertRotation::AngleZ(45.0),
            true,
            Mode::Add,
        )
        .is_err());

        let mut sheet = make_sheet_builder(20.0, 10.0);
        // Solid insert in ADD mode must fail on BuildSheet.
        assert!(insert(
            &mut sheet,
            &[Shape::from(bx.clone())],
            InsertRotation::None,
            true,
            Mode::Add,
        )
        .is_err());
        // Solid cutter in SUBTRACT mode cuts through the sheet.
        let cutter = Solid::make_box(4.0, 4.0, 10.0)
            .unwrap()
            .as_shape()
            .translated((-2.0, -2.0, -5.0))
            .unwrap();
        insert(
            &mut sheet,
            &[cutter],
            InsertRotation::None,
            true,
            Mode::Subtract,
        )
        .unwrap();
        assert_close(
            sheet.sheet_local.area().unwrap(),
            200.0 - 16.0,
            1e-2,
            "sheet cut",
        );

        // Deprecated add() still works.
        #[allow(deprecated)]
        let mut p2 = BuildPart::new();
        #[allow(deprecated)]
        add(
            &mut p2,
            &[Shape::from(bx)],
            InsertRotation::None,
            true,
            Mode::Add,
        )
        .unwrap();
        assert_close(
            p2.part_local.as_shape().volume(),
            1000.0,
            1e-3,
            "deprecated add",
        );
    }

    #[test]
    fn bounding_box_2d_and_3d() {
        let mut sketch = make_rect_sketch(10.0, 6.0);
        let bb2 = bounding_box(&mut sketch, None, Mode::Private).unwrap();
        assert_close(bb2.area(), 60.0, 1e-3, "2d bbox area");
        assert_eq!(sketch.faces(Select::All).unwrap().len(), 1);

        let mut part = make_rect_part(10.0, 5.0, 2.0);
        let bb3 = bounding_box_target(&mut part, Mode::Private).unwrap();
        assert_close(bb3.volume(), 100.0, 1e-3, "3d bbox volume");

        // Vertex-only bounding box produces empty compound for 3D target.
        let verts: Vec<Shape> = part
            .vertices(Select::All)
            .unwrap()
            .into_iter()
            .map(Shape::from)
            .collect();
        let bbv = bounding_box(&mut part, Some(&verts), Mode::Private).unwrap();
        assert!(bbv.is_empty());
    }

    #[test]
    fn fillet_1d_2d_3d_and_sheet() {
        // 3D fillet
        let mut part = make_rect_part(10.0, 10.0, 10.0);
        let edges: Vec<Shape> = part
            .edges(Select::All)
            .unwrap()
            .into_iter()
            .take(1)
            .map(Shape::from)
            .collect();
        fillet(&mut part, &edges, 1.0).unwrap();
        assert!(part.part_local.as_shape().volume() < 1000.0);
        assert_close(
            part.part_local.as_shape().volume(),
            1000.0 - 10.0 * (1.0 - PI / 4.0),
            1e-2,
            "3d fillet volume",
        );

        // 2D fillet
        let mut sketch = make_rect_sketch(10.0, 10.0);
        let verts: Vec<Shape> = sketch
            .vertices(Select::All)
            .unwrap()
            .into_iter()
            .map(Shape::from)
            .collect();
        fillet(&mut sketch, &verts, 1.0).unwrap();
        assert_close(
            sketch.sketch_local.as_shape().area(),
            100.0 - 4.0 + PI,
            1e-2,
            "2d fillet area",
        );

        // 1D open polyline fillet (endpoints auto-skipped)
        let mut line =
            make_polyline_builder(&[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0)]);
        fillet_selected(&mut line, Select::All, 1.0).unwrap();
        assert_close(
            line.line_local.as_shape().length(),
            9.0 + 9.0 + 0.5 * PI,
            1e-2,
            "1d fillet length",
        );

        // BuildSheet vertex fillet
        let mut sheet = make_sheet_builder(10.0, 10.0);
        let s_verts: Vec<Shape> = sheet
            .vertices(Select::All)
            .unwrap()
            .into_iter()
            .map(Shape::from)
            .collect();
        fillet(&mut sheet, &s_verts, 1.0).unwrap();
        assert_close(
            sheet.sheet_local.area().unwrap(),
            100.0 - 4.0 + PI,
            1e-2,
            "sheet fillet area",
        );

        // Type validation errors
        let bad_part_verts: Vec<Shape> = part
            .vertices(Select::All)
            .unwrap()
            .into_iter()
            .map(Shape::from)
            .collect();
        assert!(fillet(&mut part, &bad_part_verts, 1.0).is_err());
    }

    #[test]
    fn chamfer_1d_2d_3d_and_sheet() {
        // 3D symmetric chamfer on one edge
        let mut part = make_rect_part(10.0, 10.0, 10.0);
        let edge0 = vec![Shape::from(part.edges(Select::All).unwrap()[0].clone())];
        chamfer(&mut part, &edge0, ChamferOptions::symmetric(1.0)).unwrap();
        assert_close(
            part.part_local.as_shape().volume(),
            995.0,
            1e-2,
            "3d chamfer",
        );

        // 3D asymmetric chamfer
        let mut part_asym = make_rect_part(10.0, 10.0, 10.0);
        let edge_asym = vec![Shape::from(
            part_asym.edges(Select::All).unwrap()[0].clone(),
        )];
        chamfer(&mut part_asym, &edge_asym, ChamferOptions::asym(1.0, 2.0)).unwrap();
        assert_close(
            part_asym.part_local.as_shape().volume(),
            990.0,
            1e-2,
            "3d asym chamfer",
        );

        // Validation: length2 + angle rejected, reference without asym rejected.
        assert!(chamfer(
            &mut part_asym,
            &edge_asym,
            ChamferOptions {
                length: 1.0,
                length2: Some(2.0),
                angle: Some(45.0),
                reference: None,
            }
        )
        .is_err());

        // 2D chamfer
        let mut sketch = make_rect_sketch(10.0, 10.0);
        chamfer_selected(&mut sketch, Select::All, ChamferOptions::symmetric(1.0)).unwrap();
        assert_close(
            sketch.sketch_local.as_shape().area(),
            98.0,
            1e-2,
            "2d chamfer",
        );

        // 1D chamfer (open polyline endpoints skipped)
        let mut line =
            make_polyline_builder(&[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0)]);
        chamfer_selected(&mut line, Select::All, ChamferOptions::symmetric(1.0)).unwrap();
        assert_close(
            line.line_local.as_shape().length(),
            18.0 + 2.0_f64.sqrt(),
            1e-2,
            "1d chamfer length",
        );

        // Sheet chamfer
        let mut sheet = make_sheet_builder(10.0, 10.0);
        chamfer_selected(&mut sheet, Select::All, ChamferOptions::symmetric(1.0)).unwrap();
        assert_close(
            sheet.sheet_local.area().unwrap(),
            98.0,
            1e-2,
            "sheet chamfer",
        );
    }

    #[test]
    fn mirror_1d_2d_3d_and_sheet() {
        // 1D mirror
        let mut line = make_polyline_builder(&[(1.0, 0.0, 0.0), (4.0, 0.0, 0.0)]);
        mirror_target(&mut line, Plane::YZ, Mode::Add).unwrap();
        assert_eq!(line.edges(Select::All).unwrap().len(), 2);

        // 2D mirror
        let mut sketch = BuildSketch::new();
        let face = Face::make_rect(2.0, 2.0, &Plane::XY.offset(0.0))
            .unwrap()
            .as_shape()
            .translated((5.0, 0.0, 0.0))
            .unwrap();
        insert(&mut sketch, &[face], InsertRotation::None, true, Mode::Add).unwrap();
        mirror_target(&mut sketch, Plane::YZ, Mode::Add).unwrap();
        assert_close(
            sketch.sketch_local.as_shape().area(),
            8.0,
            1e-3,
            "2d mirror area",
        );

        // 3D standalone mirror
        let mut bx = Solid::make_box(1.0, 1.0, 1.0)
            .unwrap()
            .as_shape()
            .translated((3.0, 0.0, 0.0))
            .unwrap();
        let mirrored = mirror(&mut bx, None, Plane::YZ, Mode::Replace).unwrap();
        assert_close(
            mirrored.center(CenterOf::BoundingBox).unwrap().x,
            -3.5,
            1e-3,
            "3d mirror x",
        );

        // BuildSheet mirror preserves outward normal
        let mut sheet = make_sheet_builder(4.0, 4.0);
        let off_face = Shape::from(sheet.face(Select::All).unwrap())
            .translated((5.0, 0.0, 0.0))
            .unwrap();
        let mirrored_sheet =
            mirror(&mut sheet, Some(&[off_face]), Plane::YZ, Mode::Private).unwrap();
        assert_close(
            mirrored_sheet.area().unwrap(),
            16.0,
            1e-3,
            "sheet mirror area",
        );
        let n = Mixin2D::normal_at(&mirrored_sheet.faces().unwrap()[0], 0.5, 0.5).unwrap();
        assert!(n.z > 0.9, "mirrored sheet normal should stay +Z, got {n:?}");
    }

    #[test]
    fn offset_1d_2d_and_3d() {
        // 1D single line offset (closed loop around unit segment)
        let mut line = make_polyline_builder(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]);
        offset_target(&mut line, &OffsetOptions::new(1.0).with_closed(true)).unwrap();
        assert_close(
            line.line_local.as_shape().length(),
            2.0 + 2.0 * PI,
            1e-2,
            "1d offset loop length",
        );

        // 2D planar face offset with sharp corners
        let mut sketch = make_rect_sketch(1.0, 1.0);
        offset_target(
            &mut sketch,
            &OffsetOptions::new(1.0).with_kind(Kind::Intersection),
        )
        .unwrap();
        assert_close(
            sketch.sketch_local.as_shape().area(),
            9.0,
            1e-2,
            "2d offset area",
        );

        // 3D solid offset (hollow box with subtraction)
        let mut part = make_rect_part(10.0, 10.0, 10.0);
        offset_target(
            &mut part,
            &OffsetOptions::new(-1.0)
                .with_kind(Kind::Intersection)
                .with_mode(Mode::Subtract),
        )
        .unwrap();
        assert_close(
            part.part_local.as_shape().volume(),
            1000.0 - 512.0,
            1e-1,
            "3d hollow offset volume",
        );
    }

    #[test]
    fn scale_uniform_and_non_uniform() {
        let mut part = make_rect_part(2.0, 3.0, 4.0);
        scale_target(
            &mut part,
            ScaleFactor::Uniform(2.0),
            Some(Vector::ZERO),
            Mode::Replace,
        )
        .unwrap();
        assert_close(
            part.part_local.as_shape().volume(),
            24.0 * 8.0,
            1e-2,
            "uniform scale volume",
        );

        let mut sketch = make_rect_sketch(2.0, 4.0);
        scale_target(
            &mut sketch,
            ScaleFactor::from((3.0, 0.5, 1.0)),
            Some(Vector::ZERO),
            Mode::Replace,
        )
        .unwrap();
        assert_close(
            sketch.sketch_local.as_shape().area(),
            8.0 * 1.5,
            1e-2,
            "non-uniform scale area",
        );

        let mut line = make_polyline_builder(&[(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)]);
        scale_target(
            &mut line,
            ScaleFactor::Uniform(3.0),
            Some(Vector::ZERO),
            Mode::Replace,
        )
        .unwrap();
        assert_close(
            line.line_local.as_shape().length(),
            15.0,
            1e-2,
            "1d scale length",
        );
    }

    #[test]
    fn split_1d_2d_3d_and_sheet() {
        // 3D split
        let mut part = make_rect_part(10.0, 10.0, 10.0);
        split_target(
            &mut part,
            &[SplitTool::Plane(Plane::XY.offset(5.0))],
            Keep::Top,
            Mode::Replace,
        )
        .unwrap();
        assert_close(
            part.part_local.as_shape().volume(),
            500.0,
            1e-2,
            "3d split top",
        );

        // 2D split Keep::Both
        let mut sketch = make_rect_sketch(10.0, 10.0);
        split_target(
            &mut sketch,
            &[SplitTool::Plane(Plane::XZ)],
            Keep::Both,
            Mode::Replace,
        )
        .unwrap();
        assert_eq!(sketch.faces(Select::All).unwrap().len(), 2);
        assert_close(
            sketch.sketch_local.as_shape().area(),
            100.0,
            1e-2,
            "2d split both",
        );

        // 1D split
        let mut line = make_polyline_builder(&[(-5.0, 0.0, 0.0), (5.0, 0.0, 0.0)]);
        split_target(
            &mut line,
            &[SplitTool::Plane(Plane::YZ)],
            Keep::Top,
            Mode::Replace,
        )
        .unwrap();
        assert_close(
            line.line_local.as_shape().length(),
            5.0,
            1e-2,
            "1d split top",
        );

        // BuildSheet split
        let mut sheet = make_sheet_builder(10.0, 10.0);
        split_target(
            &mut sheet,
            &[SplitTool::Plane(Plane::YZ)],
            Keep::Both,
            Mode::Replace,
        )
        .unwrap();
        assert_close(
            sheet.sheet_local.area().unwrap(),
            100.0,
            1e-2,
            "sheet split area",
        );
        assert!(split_target(
            &mut sheet,
            &[SplitTool::Plane(Plane::YZ)],
            Keep::Top,
            Mode::Add,
        )
        .is_err());
    }

    #[test]
    fn sweep_face_edge_and_solid() {
        // 2D face swept along Z line -> solid cylinder (r=2, h=10 -> vol = 40*pi)
        let profile = Face::make_circle(2.0, &Plane::XY).unwrap();
        let path = Edge::make_line((0.0, 0.0, 0.0), (0.0, 0.0, 10.0)).unwrap();
        let mut part = BuildPart::new();
        sweep(
            &mut part,
            &[Shape::from(profile)],
            &Shape::from(path.clone()),
            &SweepParams::new().with_transition(Transition::Round),
        )
        .unwrap();
        assert_close(
            part.part_local.as_shape().volume(),
            40.0 * PI,
            1e-1,
            "face sweep volume",
        );

        // 1D edge swept along Z line -> open shell face (length=5, height=10 -> area=50)
        let seg = Edge::make_line((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)).unwrap();
        let mut standalone = Shape::empty_compound();
        let shell = sweep(
            &mut standalone,
            &[Shape::from(seg)],
            &Shape::from(path.clone()),
            &SweepParams::new().with_mode(Mode::Replace),
        )
        .unwrap();
        assert_close(shell.area(), 50.0, 1e-1, "1d edge sweep area");

        // 3D solid swept along Z line
        let tool = Solid::make_box(2.0, 2.0, 2.0).unwrap();
        let mut part2 = BuildPart::new();
        sweep(
            &mut part2,
            &[Shape::from(tool)],
            &Shape::from(path),
            &SweepParams::new(),
        )
        .unwrap();
        assert!(part2.part_local.as_shape().volume() > 40.0);

        // Validation: conflicting orientation options rejected.
        let mut p3 = BuildPart::new();
        let rect = Face::make_rect(2.0, 2.0, &Plane::XY).unwrap();
        let bad_path = Edge::make_line((0.0, 0.0, 0.0), (0.0, 0.0, 5.0)).unwrap();
        assert!(sweep(
            &mut p3,
            &[Shape::from(rect)],
            &Shape::from(bad_path),
            &SweepParams::new()
                .with_normal(Vector::Z)
                .with_binormal(Vector::X),
        )
        .is_err());
    }

    #[test]
    fn project_points_and_face_to_plane() {
        let pts = project_points_to_plane(
            &[Vector::new(1.0, 2.0, 5.0), Vector::new(-3.0, 4.0, -2.0)],
            Plane::XY,
        );
        assert_close(pts[0].z, 0.0, 1e-6, "projected pt z0");
        assert_close(pts[1].x, -3.0, 1e-6, "projected pt x1");

        let mut sketch = BuildSketch::new();
        let rect = Face::make_rect(4.0, 6.0, &Plane::XY.offset(5.0)).unwrap();
        let proj =
            project_to_plane(&mut sketch, &[Shape::from(rect)], Plane::XY, Mode::Add).unwrap();
        assert_close(proj.area(), 24.0, 1e-2, "projected face area");
    }
}
