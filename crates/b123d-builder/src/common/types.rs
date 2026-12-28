//! Canonical shared types, builder state structs, and placement/operation
//! metadata for `b123d-builder`.
//!
//! This module is the single source of truth for all four concrete scoped
//! builder structs ([`BuildPart`], [`BuildSketch`], [`BuildLine`], and
//! [`BuildSheet`]) and the shared value types ([`BuilderTag`],
//! [`OperationKind`], [`BuilderMeta`], [`PendingSheet`], [`PlacementLike`],
//! [`LocationInput`]) so all Wave 3B modules (`builders`, `ops/*`, `objects/*`)
//! compile against identical definitions with zero drift.

use std::collections::HashMap;
use std::fmt;

use b123d_core::enums::Mode;
use b123d_core::geometry::{
    Axis, Color, Location, LocationLike, Plane, PlaneLike, Pos, Rotation, Vector, VectorLike,
};
use b123d_core::materials::FinishedMaterial;
use b123d_core::{B123dError, Result};
use b123d_topology::{
    Curve, Edge, Face, JointData, Part, Shape, ShapeHistory, ShapeList, SheetMetalParameters,
    Shell, Sketch, Vertex,
};

use crate::common::scope::BuildScope;

// ---------------------------------------------------------------------------
// BuilderTag & OperationKind (mirrors upstream `_tag` & `operations_apply_to`)
// ---------------------------------------------------------------------------

/// Discriminator identifying one of the four canonical `build123d` builders.
///
/// Replaces Python's string `_tag` class attribute (`"BuildPart"`,
/// `"BuildSketch"`, `"BuildLine"`, `"BuildSheet"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuilderTag {
    /// 3D solid part builder (`BuildPart`).
    BuildPart,
    /// 2D planar sketch builder (`BuildSketch`).
    BuildSketch,
    /// 1D curve / wireframe builder (`BuildLine`).
    BuildLine,
    /// Surface-native sheet-metal builder (`BuildSheet`).
    BuildSheet,
}

impl BuilderTag {
    /// Upstream string tag name matching Python `Builder._tag`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BuildPart => "BuildPart",
            Self::BuildSketch => "BuildSketch",
            Self::BuildLine => "BuildLine",
            Self::BuildSheet => "BuildSheet",
        }
    }

    /// Upstream primary object field name matching Python `Builder._obj_name`.
    #[inline]
    pub const fn obj_name(self) -> &'static str {
        match self {
            Self::BuildPart => "part",
            Self::BuildSketch => "sketch",
            Self::BuildLine => "line",
            Self::BuildSheet => "sheet",
        }
    }
}

impl fmt::Display for BuilderTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Allowed builder tags for curve/line objects (upstream `objects_curve._applies_to`).
pub const LINE_APPLIES_TO: &[BuilderTag] = &[BuilderTag::BuildLine];

/// Allowed builder tags for 2D sketch objects (upstream `objects_sketch._applies_to`).
pub const SKETCH_APPLIES_TO: &[BuilderTag] = &[BuilderTag::BuildSketch, BuilderTag::BuildSheet];

/// Allowed builder tags for 3D part objects (upstream `objects_part._applies_to`).
pub const PART_APPLIES_TO: &[BuilderTag] = &[BuilderTag::BuildPart, BuilderTag::BuildSheet];

/// Every builder operation listed in upstream `build_common.operations_apply_to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperationKind {
    Add,
    Insert,
    Bend,
    BendRelief,
    BoundingBox,
    Chamfer,
    CornerFill,
    CornerRelief,
    Draft,
    Extrude,
    Fillet,
    Flange,
    FullRound,
    Hem,
    Jog,
    Loft,
    MakeBrakeFormed,
    MakeFace,
    MakeHull,
    MakeSolid,
    Mirror,
    Miter,
    Offset,
    PatchSurface,
    Project,
    ProjectToPlane,
    ProjectToShape,
    ProjectWorkplane,
    Revolve,
    Scale,
    Section,
    Split,
    Sweep,
    Thicken,
    Unfold,
}

impl OperationKind {
    /// Upstream Python operation name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Insert => "insert",
            Self::Bend => "bend",
            Self::BendRelief => "bend_relief",
            Self::BoundingBox => "bounding_box",
            Self::Chamfer => "chamfer",
            Self::CornerFill => "corner_fill",
            Self::CornerRelief => "corner_relief",
            Self::Draft => "draft",
            Self::Extrude => "extrude",
            Self::Fillet => "fillet",
            Self::Flange => "flange",
            Self::FullRound => "full_round",
            Self::Hem => "hem",
            Self::Jog => "jog",
            Self::Loft => "loft",
            Self::MakeBrakeFormed => "make_brake_formed",
            Self::MakeFace => "make_face",
            Self::MakeHull => "make_hull",
            Self::MakeSolid => "make_solid",
            Self::Mirror => "mirror",
            Self::Miter => "miter",
            Self::Offset => "offset",
            Self::PatchSurface => "patch_surface",
            Self::Project => "project",
            Self::ProjectToPlane => "project_to_plane",
            Self::ProjectToShape => "project_to_shape",
            Self::ProjectWorkplane => "project_workplane",
            Self::Revolve => "revolve",
            Self::Scale => "scale",
            Self::Section => "section",
            Self::Split => "split",
            Self::Sweep => "sweep",
            Self::Thicken => "thicken",
            Self::Unfold => "unfold",
        }
    }

    /// Builder tags that permit this operation (exact match with upstream
    /// `build_common.operations_apply_to`).
    pub const fn applies_to(self) -> &'static [BuilderTag] {
        use BuilderTag::*;
        match self {
            Self::Add => &[BuildPart, BuildSketch, BuildLine],
            Self::Insert => &[BuildPart, BuildSketch, BuildLine, BuildSheet],
            Self::Bend
            | Self::BendRelief
            | Self::CornerFill
            | Self::CornerRelief
            | Self::Flange
            | Self::Hem
            | Self::Jog
            | Self::Miter
            | Self::Unfold => &[BuildSheet],
            Self::BoundingBox | Self::Offset | Self::Project | Self::Scale => {
                &[BuildPart, BuildSketch, BuildLine]
            }
            Self::Chamfer | Self::Fillet | Self::Mirror | Self::Split => {
                &[BuildPart, BuildSketch, BuildLine, BuildSheet]
            }
            Self::Draft
            | Self::Extrude
            | Self::Loft
            | Self::MakeBrakeFormed
            | Self::MakeSolid
            | Self::PatchSurface
            | Self::ProjectToShape
            | Self::ProjectWorkplane
            | Self::Revolve
            | Self::Section
            | Self::Thicken => &[BuildPart],
            Self::FullRound | Self::MakeFace | Self::MakeHull => &[BuildSketch],
            Self::ProjectToPlane => &[BuildSketch, BuildLine],
            Self::Sweep => &[BuildPart, BuildSketch],
        }
    }
}

impl fmt::Display for OperationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validate that `op` is permitted on a builder with `tag`.
pub fn validate_operation_for_tag(op: OperationKind, tag: BuilderTag) -> Result<()> {
    let allowed = op.applies_to();
    if allowed.contains(&tag) {
        Ok(())
    } else {
        let names: Vec<&str> = allowed.iter().map(|t| t.as_str()).collect();
        Err(B123dError::builder_state(format!(
            "operation '{}' does not apply to {} (applies to: [{}])",
            op.as_str(),
            tag.as_str(),
            names.join(", ")
        )))
    }
}

/// Validate that an object declaring `applies_to` is permitted in `tag`.
pub fn validate_object_for_tag(
    object_name: &str,
    applies_to: &[BuilderTag],
    tag: BuilderTag,
) -> Result<()> {
    if applies_to.contains(&tag) {
        Ok(())
    } else {
        let names: Vec<&str> = applies_to.iter().map(|t| t.as_str()).collect();
        Err(B123dError::builder_state(format!(
            "{} does not accept '{}' (applies to: [{}])",
            tag.as_str(),
            object_name,
            names.join(", ")
        )))
    }
}

// ---------------------------------------------------------------------------
// PlacementLike & LocationInput conversion traits
// ---------------------------------------------------------------------------

/// Types accepted as builder output placements (`Face | Plane | Location`).
///
/// Mirrors upstream `build_common._normalize_placements`.
pub trait PlacementLike {
    /// Convert this placement into a rigid [`Location`].
    fn to_placement_location(&self) -> Result<Location>;

    /// Convert this placement into a construction [`Plane`].
    fn to_placement_plane(&self) -> Result<Plane> {
        self.to_placement_location()?.to_plane()
    }
}

impl<T: PlacementLike + ?Sized> PlacementLike for &T {
    #[inline]
    fn to_placement_location(&self) -> Result<Location> {
        (*self).to_placement_location()
    }
}

impl PlacementLike for Location {
    #[inline]
    fn to_placement_location(&self) -> Result<Location> {
        Ok(*self)
    }
}

impl PlacementLike for Pos {
    #[inline]
    fn to_placement_location(&self) -> Result<Location> {
        Ok(self.to_location())
    }
}

impl PlacementLike for Rotation {
    #[inline]
    fn to_placement_location(&self) -> Result<Location> {
        Ok(self.to_location())
    }
}

impl PlacementLike for Plane {
    #[inline]
    fn to_placement_location(&self) -> Result<Location> {
        Ok(self.location())
    }

    #[inline]
    fn to_placement_plane(&self) -> Result<Plane> {
        Ok(*self)
    }
}

impl PlacementLike for Axis {
    #[inline]
    fn to_placement_location(&self) -> Result<Location> {
        Ok(self.location())
    }
}

impl PlacementLike for Face {
    fn to_placement_location(&self) -> Result<Location> {
        let plane = self.geom_plane()?;
        Ok(plane.location())
    }

    fn to_placement_plane(&self) -> Result<Plane> {
        self.geom_plane()
    }
}

/// Normalize an iterator of placements into a non-empty `Vec<Location>`
/// (defaulting to `[Location::identity()]` when empty).
pub fn normalize_placements<I, P>(placements: I) -> Result<Vec<Location>>
where
    I: IntoIterator<Item = P>,
    P: PlacementLike,
{
    let mut out = Vec::new();
    for p in placements {
        out.push(p.to_placement_location()?);
    }
    if out.is_empty() {
        out.push(Location::identity());
    }
    Ok(out)
}

/// Types accepted as location entries by `Locations` / `with_locations`.
///
/// Mirrors upstream `Locations.__init__`: `VectorLike | Vertex | Location |
/// Face | Plane | Axis`.
pub trait LocationInput {
    /// Convert this item into a [`Location`].
    fn into_location(self) -> Result<Location>;
}

impl LocationInput for Location {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(self)
    }
}

impl LocationInput for &Location {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(*self)
    }
}

impl LocationInput for Pos {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(self.to_location())
    }
}

impl LocationInput for Rotation {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(self.to_location())
    }
}

impl LocationInput for Plane {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(self.location())
    }
}

impl LocationInput for &Plane {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(self.location())
    }
}

impl LocationInput for Axis {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(self.location())
    }
}

impl LocationInput for Vector {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(Location::from_position(self))
    }
}

impl LocationInput for (f64, f64) {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(Location::from_position(self.to_vector()))
    }
}

impl LocationInput for (f64, f64, f64) {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(Location::from_position(self.to_vector()))
    }
}

impl LocationInput for [f64; 2] {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(Location::from_position(self.to_vector()))
    }
}

impl LocationInput for [f64; 3] {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(Location::from_position(self.to_vector()))
    }
}

impl LocationInput for Vertex {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(Location::from_position(self.to_vector()))
    }
}

impl LocationInput for &Vertex {
    #[inline]
    fn into_location(self) -> Result<Location> {
        Ok(Location::from_position(self.to_vector()))
    }
}

impl LocationInput for Face {
    #[inline]
    fn into_location(self) -> Result<Location> {
        self.to_placement_location()
    }
}

impl LocationInput for &Face {
    #[inline]
    fn into_location(self) -> Result<Location> {
        self.to_placement_location()
    }
}

// ---------------------------------------------------------------------------
// BuilderMeta & PendingSheet
// ---------------------------------------------------------------------------

/// Common metadata owned by every builder instance.
#[derive(Clone, Debug)]
pub struct BuilderMeta {
    /// Builder's publication mode when finishing / handing off to a parent.
    pub mode: Mode,
    /// User-assigned label transferred onto the produced shape on exit.
    pub label: String,
    /// Optional color transferred onto the produced shape on exit.
    pub color: Option<Color>,
    /// Optional material transferred onto the produced shape on exit.
    pub material: Option<FinishedMaterial>,
}

impl BuilderMeta {
    /// Create metadata with `mode` and empty label/color/material.
    #[inline]
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            label: String::new(),
            color: None,
            material: None,
        }
    }

    /// Apply stored `label`, `material`, and `color` onto `shape` (matching
    /// upstream order: material first so an explicit color overrides material
    /// appearance).
    pub fn apply_to_shape(&self, shape: &mut Shape) {
        if !self.label.is_empty() {
            shape.label.clone_from(&self.label);
        }
        if let Some(ref mat) = self.material {
            shape.material = Some(mat.clone());
        }
        if let Some(color) = self.color {
            shape.color = Some(color);
        }
    }
}

impl Default for BuilderMeta {
    #[inline]
    fn default() -> Self {
        Self::new(Mode::Add)
    }
}

/// Pending sheet-metal shell published from a nested [`BuildSheet`] into an
/// enclosing [`BuildPart`] for subsequent `thicken`.
#[derive(Clone, Debug)]
pub struct PendingSheet {
    /// Placed reference shell in the enclosing `BuildPart`'s frame.
    pub shell: Shell,
    /// Material thickness, default bend radius, K-factor, and reference surface.
    pub parameters: SheetMetalParameters,
}

impl PendingSheet {
    /// Create a [`PendingSheet`] entry.
    #[inline]
    pub fn new(shell: Shell, parameters: SheetMetalParameters) -> Self {
        Self { shell, parameters }
    }
}

// ---------------------------------------------------------------------------
// Canonical Builder Structs (shared across Wave 3B `bld-scopes` + all ops/objs)
// ---------------------------------------------------------------------------

/// 3D solid part builder (upstream `BuildPart`).
///
/// Constructs a local [`Part`] while tracking pending faces, pending face
/// planes, pending planes, pending edges, pending sheets (from nested
/// [`BuildSheet`]s), kinematic joints, and per-operation [`ShapeHistory`].
#[derive(Debug)]
pub struct BuildPart {
    /// Builder metadata (publication mode, label, color, material).
    pub meta: BuilderMeta,
    /// Explicit mutable scope state (workplane, location, and mode stacks).
    pub scope: BuildScope,
    /// Local construction [`Part`] before output placements are applied.
    pub part_local: Part,
    /// Cached placed output once finalized.
    pub placed_obj: Option<Part>,
    /// Snapshot of `part_local` captured immediately before the last operation.
    pub obj_before: Option<Part>,
    /// Operation history from the most recent context integration.
    pub last_history: ShapeHistory,
    /// Kinematic joints bound to this part (transferred onto `part_local` on finish).
    pub joints: HashMap<String, JointData>,
    /// Faces queued for 3D feature operations (`extrude`, `revolve`, `loft`, `sweep`).
    pub pending_faces: Vec<Face>,
    /// Construction planes aligned with `pending_faces`.
    pub pending_face_planes: Vec<Plane>,
    /// Workplanes queued for planar operations.
    pub pending_planes: Vec<Plane>,
    /// Edges queued for sweeps, paths, or wire construction.
    pub pending_edges: Vec<Edge>,
    /// Sheet-metal shells published from nested [`BuildSheet`] contexts.
    pub pending_sheets: Vec<PendingSheet>,
}

impl BuildPart {
    /// Create an empty [`BuildPart`] on `Plane::xy()` with `Mode::Add`.
    pub fn new() -> Self {
        Self::with_placements(vec![Location::identity()], Mode::Add)
    }

    /// Create an empty [`BuildPart`] with explicit `placements` and publication `mode`.
    pub fn with_placements(placements: Vec<Location>, mode: Mode) -> Self {
        let placements = if placements.is_empty() {
            vec![Location::identity()]
        } else {
            placements
        };
        Self {
            meta: BuilderMeta::new(mode),
            scope: BuildScope::with_output_placements(placements),
            part_local: Part::empty(),
            placed_obj: None,
            obj_before: None,
            last_history: ShapeHistory::empty(),
            joints: HashMap::new(),
            pending_faces: Vec::new(),
            pending_face_planes: Vec::new(),
            pending_planes: Vec::new(),
            pending_edges: Vec::new(),
            pending_sheets: Vec::new(),
        }
    }
}

impl Default for BuildPart {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// 2D planar sketch builder (upstream `BuildSketch`).
///
/// Constructs planar faces on local `Plane::xy()` and applies output
/// placements on exit/publication.
#[derive(Debug)]
pub struct BuildSketch {
    /// Builder metadata (publication mode, label, color, material).
    pub meta: BuilderMeta,
    /// Explicit mutable scope state (workplane, location, and mode stacks).
    pub scope: BuildScope,
    /// Local construction [`Sketch`] on `Plane::xy()`.
    pub sketch_local: Sketch,
    /// Cached placed output once finalized.
    pub placed_obj: Option<Sketch>,
    /// Snapshot of `sketch_local` captured immediately before the last operation.
    pub obj_before: Option<Sketch>,
    /// Operation history from the most recent context integration.
    pub last_history: ShapeHistory,
    /// Edges queued for `make_face`, `make_hull`, or `consolidate_edges`.
    pub pending_edges: ShapeList<Edge>,
}

impl BuildSketch {
    /// Create an empty [`BuildSketch`] on `Plane::xy()` with `Mode::Add`.
    pub fn new() -> Self {
        Self::with_placements(vec![Location::identity()], Mode::Add)
    }

    /// Create an empty [`BuildSketch`] with explicit `placements` and publication `mode`.
    pub fn with_placements(placements: Vec<Location>, mode: Mode) -> Self {
        let placements = if placements.is_empty() {
            vec![Location::identity()]
        } else {
            placements
        };
        Self {
            meta: BuilderMeta::new(mode),
            scope: BuildScope::with_output_placements(placements),
            sketch_local: Sketch::empty(),
            placed_obj: None,
            obj_before: None,
            last_history: ShapeHistory::empty(),
            pending_edges: ShapeList::new(),
        }
    }
}

impl Default for BuildSketch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// 1D curve / wireframe builder (upstream `BuildLine`).
///
/// Constructs 1D edges/wires on local `Plane::xy()` and publishes to a single
/// output placement.
#[derive(Debug)]
pub struct BuildLine {
    /// Builder metadata (publication mode, label, color, material).
    pub meta: BuilderMeta,
    /// Explicit mutable scope state (workplane, location, and mode stacks).
    pub scope: BuildScope,
    /// Local construction [`Curve`] on `Plane::xy()`.
    pub line_local: Curve,
    /// Cached placed output once finalized.
    pub placed_obj: Option<Curve>,
    /// Snapshot of `line_local` captured immediately before the last operation.
    pub obj_before: Option<Curve>,
    /// Operation history from the most recent context integration.
    pub last_history: ShapeHistory,
}

impl BuildLine {
    /// Create an empty [`BuildLine`] on `Plane::xy()` with `Mode::Add`.
    pub fn new() -> Self {
        Self::with_placement(Location::identity(), Mode::Add)
    }

    /// Create an empty [`BuildLine`] with a single output `placement` and publication `mode`.
    pub fn with_placement(placement: Location, mode: Mode) -> Self {
        Self {
            meta: BuilderMeta::new(mode),
            scope: BuildScope::with_output_placements(vec![placement]),
            line_local: Curve::empty(),
            placed_obj: None,
            obj_before: None,
            last_history: ShapeHistory::empty(),
        }
    }
}

impl Default for BuildLine {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Surface-native sheet-metal builder (upstream `BuildSheet`).
///
/// Maintains a continuously sewn reference [`Shell`] of planar flats and
/// cylindrical bends parameterized by [`SheetMetalParameters`].
#[derive(Debug)]
pub struct BuildSheet {
    /// Builder metadata (publication mode, label, color, material).
    pub meta: BuilderMeta,
    /// Explicit mutable scope state (workplane, location, and mode stacks).
    pub scope: BuildScope,
    /// Local reference [`Shell`] operated on by sheet-metal operations.
    pub sheet_local: Shell,
    /// Cached placed output (`Shell` for a single placement, `Compound` for many).
    pub placed_obj: Option<Shape>,
    /// Snapshot of `sheet_local` captured immediately before the last operation.
    pub obj_before: Option<Shell>,
    /// Operation history from the most recent context integration.
    pub last_history: ShapeHistory,
    /// Material thickness, bend radius, K-factor, and reference surface role.
    pub sheet_parameters: SheetMetalParameters,
    /// Kinematic joints defined in the sheet's local frame (adopted by parent `BuildPart`).
    pub joints: HashMap<String, JointData>,
}

impl BuildSheet {
    /// Create an empty [`BuildSheet`] on `Plane::xy()` with `parameters` and `Mode::Add`.
    pub fn new(parameters: SheetMetalParameters) -> Result<Self> {
        Self::with_placements(vec![Location::identity()], parameters, Mode::Add)
    }

    /// Create an empty [`BuildSheet`] with explicit `placements`, validated
    /// `parameters`, and publication `mode`.
    pub fn with_placements(
        placements: Vec<Location>,
        parameters: SheetMetalParameters,
        mode: Mode,
    ) -> Result<Self> {
        parameters.validate()?;
        let placements = if placements.is_empty() {
            vec![Location::identity()]
        } else {
            placements
        };
        Ok(Self {
            meta: BuilderMeta::new(mode),
            scope: BuildScope::with_output_placements(placements),
            sheet_local: Shell::null(),
            placed_obj: None,
            obj_before: None,
            last_history: ShapeHistory::empty(),
            sheet_parameters: parameters,
            joints: HashMap::new(),
        })
    }

    /// Sheet material thickness.
    #[inline]
    pub fn thickness(&self) -> f64 {
        self.sheet_parameters.thickness
    }

    /// Default physical inside bend radius (resolving `None` to `thickness`).
    #[inline]
    pub fn bend_radius(&self) -> f64 {
        self.sheet_parameters.resolved_bend_radius()
    }

    /// Neutral-axis K-factor in `[0.0, 1.0]`.
    #[inline]
    pub fn k_factor(&self) -> f64 {
        self.sheet_parameters.k_factor
    }

    /// Reference surface represented by `sheet_local`.
    #[inline]
    pub fn sheet_surface(&self) -> b123d_core::enums::SheetSurface {
        self.sheet_parameters.sheet_surface
    }
}
