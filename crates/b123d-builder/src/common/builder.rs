//! Core [`Builder`] trait, [`BuildContextExt`], [`GenericOpTarget`],
//! [`BuilderObject`], and canonical `Builder` implementations for
//! [`BuildPart`], [`BuildSketch`], [`BuildLine`], and [`BuildSheet`].
//!
//! Together with [`crate::common::scope`] and [`crate::common::types`], this
//! module establishes the zero-drift architecture shared by all Wave 3B
//! builder scopes, generic/part/sketch/sheet operations, and curve/sketch/part
//! parametric objects.

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Mode, Select, ShapeType};
use b123d_core::geometry::{Location, LocationLike, Plane, PlaneLike, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::{
    clean_if_enabled, extract_subshapes, make_compound_from_shapes, unpack_compound, ShapeInput,
};
use b123d_topology::sheet_utils::face_center_normal;
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{
    Compound, Curve, Edge, Face, Part, Shape, ShapeHistory, ShapeList, SheetMetalParameters, Shell,
    Sketch, Solid, Vertex, Wire,
};

use crate::common::scope::{BuildScope, HasBuildScope, ScopeGuard, StackKind};
use crate::common::types::{
    validate_object_for_tag, validate_operation_for_tag, BuildLine, BuildPart, BuildSheet,
    BuildSketch, BuilderMeta, BuilderTag, OperationKind, PendingSheet,
};

// ---------------------------------------------------------------------------
// Core `Builder` trait
// ---------------------------------------------------------------------------

/// Core contract implemented by all four scoped builders: [`BuildPart`],
/// [`BuildSketch`], [`BuildLine`], and [`BuildSheet`].
///
/// Mirrors upstream `build_common.Builder` using explicit mutable scoping
/// ([`BuildScope`]) rather than Python `contextvars` + stack-frame inspection.
pub trait Builder: HasBuildScope {
    /// Primary local topology product type (`Part`, `Sketch`, `Curve`, `Shell`).
    type Output: ShapeInput + Clone;

    /// Discriminator identifying this builder kind.
    fn tag(&self) -> BuilderTag;

    /// Borrow builder metadata (`mode`, `label`, `color`, `material`).
    fn meta(&self) -> &BuilderMeta;

    /// Mutably borrow builder metadata.
    fn meta_mut(&mut self) -> &mut BuilderMeta;

    /// Borrow the active local shape as [`Shape`].
    fn active_shape(&self) -> &Shape;

    /// Mutably borrow the active local shape as [`Shape`].
    fn active_shape_mut(&mut self) -> &mut Shape;

    /// Borrow the typed local product (`part_local`, `sketch_local`,
    /// `line_local`, or `sheet_local`).
    fn output_local(&self) -> &Self::Output;

    /// Borrow the [`ShapeHistory`] captured by the most recent context
    /// integration (used to serve [`Select::Last`] and [`Select::New`]).
    fn last_history(&self) -> &ShapeHistory;

    /// Replace the stored [`ShapeHistory`] after a custom operation.
    fn set_last_history(&mut self, history: ShapeHistory);

    /// Snapshot of the active shape immediately before the last operation, if any.
    fn obj_before(&self) -> Option<&Shape>;

    /// Integrate `objects` into this builder's active shape using `mode`
    /// (`Add`, `Subtract`, `Intersect`, `Replace`, `Private`), routing lower-
    /// dimensional inputs to pending lists where appropriate.
    fn add_to_context(
        &mut self,
        objects: &[Shape],
        faces_to_pending: bool,
        clean: bool,
        mode: Mode,
    ) -> Result<()>;

    /// Queue `objects` (`Edge`s or `Face`s) into this builder's pending lists.
    fn add_to_pending(&mut self, objects: &[Shape], face_plane: Option<Plane>) -> Result<()>;

    /// Receive a placed product published from a nested builder or
    /// [`BuilderObject`].
    ///
    /// Default implementation forwards directly to [`Self::add_to_context`].
    fn accept_publication(
        &mut self,
        product: Shape,
        _source_tag: Option<BuilderTag>,
        mode: Mode,
        _placements: &[Location],
    ) -> Result<()> {
        if mode == Mode::Private || product.is_empty() {
            return Ok(());
        }
        self.add_to_context(&[product], true, true, mode)
    }

    // -----------------------------------------------------------------------
    // Panic-safe scoped closure combinators (workplanes, locations, mode)
    // -----------------------------------------------------------------------

    /// Execute `f` with `plane` active on the workplane stack, restoring the
    /// prior workplane on return, error, or panic.
    fn with_workplane<R>(&mut self, plane: Plane, f: impl FnOnce(&mut Self) -> R) -> R {
        self.scope_mut().push_workplane(plane);
        let mut guard = ScopeGuard::new(self, StackKind::Workplane);
        f(&mut guard)
    }

    /// Execute `f` with `planes` active on the workplane stack, restoring the
    /// prior workplanes on return, error, or panic.
    fn with_workplanes<R>(&mut self, planes: Vec<Plane>, f: impl FnOnce(&mut Self) -> R) -> R {
        self.scope_mut().push_workplanes(planes);
        let mut guard = ScopeGuard::new(self, StackKind::Workplane);
        f(&mut guard)
    }

    /// Execute `f` with `locations` composed onto the active location stack,
    /// restoring the prior locations on return, error, or panic.
    fn with_locations<R>(&mut self, locations: Vec<Location>, f: impl FnOnce(&mut Self) -> R) -> R {
        self.scope_mut().push_locations(locations);
        let mut guard = ScopeGuard::new(self, StackKind::Location);
        f(&mut guard)
    }

    /// Execute `f` with a single `location` composed onto the active location
    /// stack, restoring the prior locations on return, error, or panic.
    fn with_location<R>(
        &mut self,
        location: impl LocationLike,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_locations(vec![location.to_location()], f)
    }

    /// Execute `f` with `locations` pushed directly without composing with
    /// outer locations, restoring the prior locations on return, error, or panic.
    fn with_absolute_locations<R>(
        &mut self,
        locations: Vec<Location>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.scope_mut().push_absolute_locations(locations);
        let mut guard = ScopeGuard::new(self, StackKind::Location);
        f(&mut guard)
    }

    /// Execute `f` with `mode` active on the mode stack, restoring the prior
    /// mode on return, error, or panic.
    fn with_mode<R>(&mut self, mode: Mode, f: impl FnOnce(&mut Self) -> R) -> R {
        self.scope_mut().push_mode(mode);
        let mut guard = ScopeGuard::new(self, StackKind::Mode);
        f(&mut guard)
    }

    /// Enter a workplane scope and return an RAII [`ScopeGuard`].
    #[must_use]
    fn enter_workplane(&mut self, plane: Plane) -> ScopeGuard<'_, Self> {
        self.scope_mut().push_workplane(plane);
        ScopeGuard::new(self, StackKind::Workplane)
    }

    /// Enter a locations scope and return an RAII [`ScopeGuard`].
    #[must_use]
    fn enter_locations(&mut self, locations: Vec<Location>) -> ScopeGuard<'_, Self> {
        self.scope_mut().push_locations(locations);
        ScopeGuard::new(self, StackKind::Location)
    }

    /// Enter a mode scope and return an RAII [`ScopeGuard`].
    #[must_use]
    fn enter_mode(&mut self, mode: Mode) -> ScopeGuard<'_, Self> {
        self.scope_mut().push_mode(mode);
        ScopeGuard::new(self, StackKind::Mode)
    }

    // -----------------------------------------------------------------------
    // Active scope & metadata convenience queries
    // -----------------------------------------------------------------------

    /// Primary active workplane.
    #[inline]
    fn current_workplane(&self) -> Plane {
        self.scope().current_workplane()
    }

    /// All currently active workplanes.
    #[inline]
    fn active_workplanes(&self) -> &[Plane] {
        self.scope().active_workplanes()
    }

    /// Currently active local construction locations.
    #[inline]
    fn active_locations(&self) -> &[Location] {
        self.scope().active_locations()
    }

    /// Effective construction locations (`active_workplanes × active_locations`).
    #[inline]
    fn effective_locations(&self) -> Vec<Location> {
        self.scope().effective_locations()
    }

    /// Currently active combination [`Mode`].
    #[inline]
    fn current_mode(&self) -> Mode {
        self.scope().current_mode()
    }

    /// Maximum bounding-box diagonal of the active shape (`0.0` when empty).
    fn max_dimension(&self) -> f64 {
        let shape = self.active_shape();
        if shape.is_empty() {
            return 0.0;
        }
        shape.bounding_box().map(|bb| bb.diagonal()).unwrap_or(0.0)
    }

    /// Validate that `op` applies to this builder kind.
    #[inline]
    fn validate_operation(&self, op: OperationKind) -> Result<()> {
        validate_operation_for_tag(op, self.tag())
    }

    /// Place the active local shape according to `scope().placements()` and
    /// copy builder metadata (`label`, `material`, `color`).
    ///
    /// Mirrors upstream `_PublicationService.place`.
    fn place_output(&self) -> Result<Shape> {
        let mut local = self.active_shape().clone();
        self.meta().apply_to_shape(&mut local);
        place_shape_with_scope(&local, self.scope())
    }

    /// Construct and add a [`BuilderObject`] into this builder using the
    /// currently active scope mode (`self.current_mode()`).
    fn add_object<O: BuilderObject<Self>>(&mut self, obj: &O) -> Result<O::Built>
    where
        Self: Sized,
    {
        let mode = self.current_mode();
        obj.add_to(self, mode)
    }

    /// Construct and add a [`BuilderObject`] into this builder with an explicit
    /// combination `mode`.
    fn add_object_with_mode<O: BuilderObject<Self>>(
        &mut self,
        obj: &O,
        mode: Mode,
    ) -> Result<O::Built>
    where
        Self: Sized,
    {
        obj.add_to(self, mode)
    }

    // -----------------------------------------------------------------------
    // Selection helpers (`Select::All`, `Select::Last`, `Select::New`)
    // -----------------------------------------------------------------------

    /// Return vertices matching `select`.
    fn vertices(&self, select: Select) -> Result<ShapeList<Vertex>> {
        select_typed(
            self.active_shape(),
            self.last_history(),
            ShapeType::Vertex,
            select,
        )
    }

    /// Return the unique vertex matching `select`, failing if count != 1.
    fn vertex(&self, select: Select) -> Result<Vertex> {
        expect_single_selected(self.vertices(select)?, "single Vertex", "vertices")
    }

    /// Return edges matching `select`.
    fn edges(&self, select: Select) -> Result<ShapeList<Edge>> {
        select_typed(
            self.active_shape(),
            self.last_history(),
            ShapeType::Edge,
            select,
        )
    }

    /// Return the unique edge matching `select`, failing if count != 1.
    fn edge(&self, select: Select) -> Result<Edge> {
        expect_single_selected(self.edges(select)?, "single Edge", "edges")
    }

    /// Return wires matching `select`.
    fn wires(&self, select: Select) -> Result<ShapeList<Wire>> {
        if select == Select::All {
            let wires = self.active_shape().wires();
            if !wires.is_empty() {
                return Ok(wires);
            }
            let all_edges = self.active_shape().edges();
            if all_edges.is_empty() {
                return Ok(ShapeList::new());
            }
            Wire::combine_edges(&all_edges, TOLERANCE)
        } else {
            let selected_edges = self.edges(select)?;
            if selected_edges.is_empty() {
                return Ok(ShapeList::new());
            }
            Wire::combine_edges(&selected_edges, TOLERANCE)
        }
    }

    /// Return the unique wire matching `select`, failing if count != 1.
    fn wire(&self, select: Select) -> Result<Wire> {
        expect_single_selected(self.wires(select)?, "single Wire", "wires")
    }

    /// Return faces matching `select`.
    fn faces(&self, select: Select) -> Result<ShapeList<Face>> {
        select_typed(
            self.active_shape(),
            self.last_history(),
            ShapeType::Face,
            select,
        )
    }

    /// Return the unique face matching `select`, failing if count != 1.
    fn face(&self, select: Select) -> Result<Face> {
        expect_single_selected(self.faces(select)?, "single Face", "faces")
    }

    /// Return solids matching `select`.
    fn solids(&self, select: Select) -> Result<ShapeList<Solid>> {
        select_typed(
            self.active_shape(),
            self.last_history(),
            ShapeType::Solid,
            select,
        )
    }

    /// Return the unique solid matching `select`, failing if count != 1.
    fn solid(&self, select: Select) -> Result<Solid> {
        expect_single_selected(self.solids(select)?, "single Solid", "solids")
    }
}

// ---------------------------------------------------------------------------
// Selection & placement helpers
// ---------------------------------------------------------------------------

fn select_typed<T>(
    active: &Shape,
    history: &ShapeHistory,
    shape_type: ShapeType,
    select: Select,
) -> Result<ShapeList<T>>
where
    T: TryFrom<Shape, Error = B123dError>,
{
    if active.is_empty() {
        return Ok(ShapeList::new());
    }
    let all = extract_subshapes(active, shape_type)?;
    let chosen = match select {
        Select::All => all,
        Select::Last => history.filter_last(&all)?,
        Select::New => history.filter_new(&all)?,
    };
    let mut out = ShapeList::with_capacity(chosen.len());
    for s in chosen {
        if let Ok(typed) = T::try_from(s) {
            out.push(typed);
        }
    }
    Ok(out)
}

fn expect_single_selected<T>(
    mut list: ShapeList<T>,
    expected: &'static str,
    plural: &str,
) -> Result<T> {
    if list.len() == 1 {
        Ok(list.remove(0))
    } else {
        Err(B123dError::topology_mismatch(
            expected,
            format!("{} {plural}", list.len()),
        ))
    }
}

/// Apply `scope.placements()` to `shape` (returning a single moved shape when
/// there is one placement, or a `Compound` when there are multiple placements).
pub fn place_shape_with_scope(shape: &Shape, scope: &BuildScope) -> Result<Shape> {
    if shape.is_empty() {
        return Ok(shape.clone());
    }
    let placements = scope.placements();
    if placements.len() == 1 && placements[0] == Location::identity() {
        return Ok(shape.clone());
    }
    if placements.len() == 1 {
        return shape.moved(placements[0]);
    }
    let mut placed = Vec::with_capacity(placements.len());
    for loc in placements {
        placed.push(shape.moved(loc)?);
    }
    let mut compound = make_compound_from_shapes(&placed)?;
    compound.with_meta_from(shape);
    Ok(compound)
}

/// Apply `locations` to a slice of shapes (Cartesian product `shape × location`).
pub fn place_shapes_at_locations(shapes: &[Shape], locations: &[Location]) -> Result<Vec<Shape>> {
    if locations.is_empty() || (locations.len() == 1 && locations[0] == Location::identity()) {
        return Ok(shapes.to_vec());
    }
    let mut out = Vec::with_capacity(shapes.len() * locations.len());
    for shape in shapes {
        for &loc in locations {
            out.push(shape.moved(loc)?);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Internal shape partitioning & boolean combination engine
// ---------------------------------------------------------------------------

struct PartitionedInputs {
    edges: Vec<Edge>,
    faces: Vec<Face>,
    solids: Vec<Solid>,
    shells: Vec<Shell>,
}

fn partition_inputs(objects: &[Shape]) -> Result<PartitionedInputs> {
    let mut edges = Vec::new();
    let mut faces = Vec::new();
    let mut solids = Vec::new();
    let mut shells = Vec::new();

    for obj in objects {
        if obj.is_empty() {
            continue;
        }
        let unpacked = if obj.shape_type() == ShapeType::Compound {
            unpack_compound(obj)?
        } else {
            vec![obj.clone()]
        };
        for item in unpacked {
            match item.shape_type() {
                ShapeType::Edge => {
                    edges.push(Edge::try_from(item)?);
                }
                ShapeType::Wire => {
                    for e in extract_subshapes(&item, ShapeType::Edge)? {
                        edges.push(Edge::try_from(e)?);
                    }
                }
                ShapeType::Face => {
                    faces.push(Face::try_from(item)?);
                }
                ShapeType::Shell => {
                    let sh = Shell::try_from(item)?;
                    for f in extract_subshapes(&sh, ShapeType::Face)? {
                        faces.push(Face::try_from(f)?);
                    }
                    shells.push(sh);
                }
                ShapeType::Solid | ShapeType::CompSolid => {
                    if item.shape_type() == ShapeType::CompSolid {
                        for s in extract_subshapes(&item, ShapeType::Solid)? {
                            solids.push(Solid::try_from(s)?);
                        }
                    } else {
                        solids.push(Solid::try_from(item)?);
                    }
                }
                other => {
                    return Err(B123dError::invalid_argument(format!(
                        "builder does not accept shape of type {other}"
                    )));
                }
            }
        }
    }

    Ok(PartitionedInputs {
        edges,
        faces,
        solids,
        shells,
    })
}

/// Core boolean combine engine shared by `BuildPart`, `BuildSketch`, and `BuildLine`.
fn combine_shapes_with_mode(
    current: &Shape,
    incoming: &[Shape],
    mode: Mode,
    clean: bool,
) -> Result<(Shape, ShapeHistory)> {
    let before = if current.is_empty() {
        Vec::new()
    } else {
        vec![current.clone()]
    };

    if mode == Mode::Private || incoming.is_empty() {
        let history = ShapeHistory::empty().with_inputs(before, Vec::new());
        return Ok((current.clone(), history));
    }

    let brought = if mode == Mode::Replace {
        Vec::new()
    } else {
        incoming.to_vec()
    };

    let (mut combined, mut history, needs_clean) = match mode {
        Mode::Add => {
            if current.is_empty() {
                if incoming.len() == 1 {
                    (incoming[0].clone(), ShapeHistory::empty(), clean)
                } else {
                    let (res, hist) = incoming[0].fuse_many_with_history(&incoming[1..])?;
                    (res, hist, false)
                }
            } else {
                let (res, hist) = current.fuse_many_with_history(incoming)?;
                (res, hist, false)
            }
        }
        Mode::Subtract => {
            if current.is_empty() {
                return Err(B123dError::builder_state("nothing to subtract from"));
            }
            let (res, hist) = current.cut_many_with_history(incoming)?;
            (res, hist, false)
        }
        Mode::Intersect => {
            if current.is_empty() {
                return Err(B123dError::builder_state("nothing to intersect with"));
            }
            let tool = if incoming.len() == 1 {
                incoming[0].clone()
            } else {
                make_compound_from_shapes(incoming)?
            };
            let (res, hist) = current.intersect_with_history(&tool)?;
            (res, hist, false)
        }
        Mode::Replace => {
            let res = if incoming.len() == 1 {
                incoming[0].clone()
            } else {
                make_compound_from_shapes(incoming)?
            };
            (res, ShapeHistory::empty(), clean)
        }
        Mode::Private => unreachable!("handled above"),
    };

    if needs_clean && !combined.is_empty() {
        combined = clean_if_enabled(combined)?;
    }

    history = history.with_inputs(before, brought);
    Ok((combined, history))
}

fn align_face_to_xy(face: Face) -> Result<Face> {
    let mut aligned = if face.is_coplanar(&Plane::xy()).unwrap_or(false) {
        face
    } else {
        let (_, normal) = face_center_normal(&face)?;
        let plane = Plane::new(
            Vector::new(0.0, 0.0, 0.0),
            Some(Vector::new(1.0, 0.0, 0.0)),
            normal,
        )
        .or_else(|_| Plane::from_normal(Vector::new(0.0, 0.0, 0.0), normal))?;
        let local_shape = face.as_shape().moved(plane.location().inverse())?;
        let local_face = Face::try_from(local_shape)?;
        let (center, _) = face_center_normal(&local_face)?;
        let z_shift = Location::from_position(Vector::new(0.0, 0.0, -center.z));
        Face::try_from(local_face.as_shape().moved(z_shift)?)?
    };

    if let Ok((_, normal)) = face_center_normal(&aligned) {
        if normal.z < 0.0 {
            aligned = aligned.reversed()?;
        }
    }
    Ok(aligned)
}

fn wrap_as_compound_like(shape: Shape) -> Result<Shape> {
    if shape.is_empty() {
        return Ok(Shape::empty_compound());
    }
    if shape.shape_type() == ShapeType::Compound {
        Ok(shape)
    } else {
        make_compound_from_shapes(&[shape])
    }
}

fn sew_sheet_faces_internal(faces: &[Face]) -> Result<Shell> {
    if faces.is_empty() {
        return Err(B123dError::unfold_failure(
            "sheet operation produced no faces",
        ));
    }
    if faces.len() == 1 {
        return Ok(Shell(faces[0].as_shape().clone()));
    }
    Shell::sew_faces(faces, TOLERANCE)
}

// ---------------------------------------------------------------------------
// `HasBuildScope` + `Builder` implementations for all 4 canonical builders
// ---------------------------------------------------------------------------

impl HasBuildScope for BuildPart {
    #[inline]
    fn scope(&self) -> &BuildScope {
        &self.scope
    }

    #[inline]
    fn scope_mut(&mut self) -> &mut BuildScope {
        &mut self.scope
    }
}

impl Builder for BuildPart {
    type Output = Part;

    #[inline]
    fn tag(&self) -> BuilderTag {
        BuilderTag::BuildPart
    }

    #[inline]
    fn meta(&self) -> &BuilderMeta {
        &self.meta
    }

    #[inline]
    fn meta_mut(&mut self) -> &mut BuilderMeta {
        &mut self.meta
    }

    #[inline]
    fn active_shape(&self) -> &Shape {
        self.part_local.as_shape()
    }

    #[inline]
    fn active_shape_mut(&mut self) -> &mut Shape {
        &mut self.part_local.0
    }

    #[inline]
    fn output_local(&self) -> &Part {
        &self.part_local
    }

    #[inline]
    fn last_history(&self) -> &ShapeHistory {
        &self.last_history
    }

    #[inline]
    fn set_last_history(&mut self, history: ShapeHistory) {
        self.last_history = history;
    }

    #[inline]
    fn obj_before(&self) -> Option<&Shape> {
        self.obj_before.as_ref().map(ShapeInput::as_shape)
    }

    fn add_to_context(
        &mut self,
        objects: &[Shape],
        faces_to_pending: bool,
        clean: bool,
        mode: Mode,
    ) -> Result<()> {
        self.obj_before = Some(self.part_local.clone());
        if mode == Mode::Private || objects.is_empty() {
            return Ok(());
        }

        let mut parts = partition_inputs(objects)?;
        let mut combine_targets: Vec<Shape> = parts.solids.into_iter().map(Shape::from).collect();

        if !faces_to_pending {
            combine_targets.extend(parts.faces.drain(..).map(Shape::from));
        }

        if !combine_targets.is_empty() {
            let (combined, history) = combine_shapes_with_mode(
                self.part_local.as_shape(),
                &combine_targets,
                mode,
                clean,
            )?;
            let wrapped = wrap_as_compound_like(combined)?;
            self.part_local = Part(wrapped);
            self.last_history = history;
            self.placed_obj = None;
        } else {
            self.last_history = ShapeHistory::empty().with_inputs(
                if self.part_local.is_empty() {
                    Vec::new()
                } else {
                    vec![self.part_local.as_shape().clone()]
                },
                Vec::new(),
            );
        }

        if !parts.edges.is_empty() {
            let edge_shapes: Vec<Shape> = parts.edges.into_iter().map(Shape::from).collect();
            self.add_to_pending(&edge_shapes, None)?;
        }
        for face in parts.faces {
            let plane = face.geom_plane().unwrap_or_else(|_| Plane::xy());
            self.add_to_pending(&[Shape::from(face)], Some(plane))?;
        }
        Ok(())
    }

    fn add_to_pending(&mut self, objects: &[Shape], face_plane: Option<Plane>) -> Result<()> {
        for obj in objects {
            if obj.is_empty() {
                continue;
            }
            match obj.shape_type() {
                ShapeType::Face => {
                    let face = Face::try_from(obj.clone())?;
                    self.pending_faces.push(face);
                    if let Some(plane) = face_plane {
                        self.pending_face_planes.push(plane);
                    }
                }
                ShapeType::Edge => {
                    self.pending_edges.push(Edge::try_from(obj.clone())?);
                }
                ShapeType::Wire => {
                    for e in extract_subshapes(obj, ShapeType::Edge)? {
                        self.pending_edges.push(Edge::try_from(e)?);
                    }
                }
                other => {
                    return Err(B123dError::invalid_argument(format!(
                        "BuildPart::add_to_pending does not accept {other}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn accept_publication(
        &mut self,
        product: Shape,
        source_tag: Option<BuilderTag>,
        mode: Mode,
        _placements: &[Location],
    ) -> Result<()> {
        if mode == Mode::Private || product.is_empty() {
            return Ok(());
        }
        if source_tag == Some(BuilderTag::BuildSheet) {
            let shells = if product.shape_type() == ShapeType::Shell {
                vec![Shell::try_from(product.clone())?]
            } else {
                extract_subshapes(&product, ShapeType::Shell)?
                    .into_iter()
                    .map(Shell::try_from)
                    .collect::<Result<Vec<_>>>()?
            };
            if !shells.is_empty() {
                // Default placeholder parameters when published through the
                // generic trait hook; `BuildPart::accept_sheet` supplies the
                // exact `SheetMetalParameters` and adopts sheet joints.
                let default_params = SheetMetalParameters::from_thickness(1.0)?;
                for sh in shells {
                    self.pending_sheets
                        .push(PendingSheet::new(sh, default_params));
                }
                return Ok(());
            }
        }
        self.add_to_context(&[product], true, true, mode)
    }
}

impl HasBuildScope for BuildSketch {
    #[inline]
    fn scope(&self) -> &BuildScope {
        &self.scope
    }

    #[inline]
    fn scope_mut(&mut self) -> &mut BuildScope {
        &mut self.scope
    }
}

impl Builder for BuildSketch {
    type Output = Sketch;

    #[inline]
    fn tag(&self) -> BuilderTag {
        BuilderTag::BuildSketch
    }

    #[inline]
    fn meta(&self) -> &BuilderMeta {
        &self.meta
    }

    #[inline]
    fn meta_mut(&mut self) -> &mut BuilderMeta {
        &mut self.meta
    }

    #[inline]
    fn active_shape(&self) -> &Shape {
        self.sketch_local.as_shape()
    }

    #[inline]
    fn active_shape_mut(&mut self) -> &mut Shape {
        &mut self.sketch_local.0
    }

    #[inline]
    fn output_local(&self) -> &Sketch {
        &self.sketch_local
    }

    #[inline]
    fn last_history(&self) -> &ShapeHistory {
        &self.last_history
    }

    #[inline]
    fn set_last_history(&mut self, history: ShapeHistory) {
        self.last_history = history;
    }

    #[inline]
    fn obj_before(&self) -> Option<&Shape> {
        self.obj_before.as_ref().map(ShapeInput::as_shape)
    }

    fn add_to_context(
        &mut self,
        objects: &[Shape],
        _faces_to_pending: bool,
        clean: bool,
        mode: Mode,
    ) -> Result<()> {
        self.obj_before = Some(self.sketch_local.clone());
        if mode == Mode::Private || objects.is_empty() {
            return Ok(());
        }

        let parts = partition_inputs(objects)?;
        if !parts.solids.is_empty() {
            return Err(B123dError::invalid_argument(
                "BuildSketch does not accept Solid inputs",
            ));
        }

        let mut aligned_faces = Vec::with_capacity(parts.faces.len());
        for face in parts.faces {
            aligned_faces.push(Shape::from(align_face_to_xy(face)?));
        }

        if !aligned_faces.is_empty() {
            let (combined, history) = combine_shapes_with_mode(
                self.sketch_local.as_shape(),
                &aligned_faces,
                mode,
                clean,
            )?;
            let wrapped = wrap_as_compound_like(combined)?;
            self.sketch_local = Sketch(wrapped);
            self.last_history = history;
            self.placed_obj = None;
        } else {
            self.last_history = ShapeHistory::empty().with_inputs(
                if self.sketch_local.is_empty() {
                    Vec::new()
                } else {
                    vec![self.sketch_local.as_shape().clone()]
                },
                Vec::new(),
            );
        }

        if !parts.edges.is_empty() {
            let edge_shapes: Vec<Shape> = parts.edges.into_iter().map(Shape::from).collect();
            self.add_to_pending(&edge_shapes, None)?;
        }
        Ok(())
    }

    fn add_to_pending(&mut self, objects: &[Shape], face_plane: Option<Plane>) -> Result<()> {
        if face_plane.is_some() {
            return Err(B123dError::NotImplemented(
                "BuildSketch::add_to_pending does not support face_plane",
            ));
        }
        for obj in objects {
            if obj.is_empty() {
                continue;
            }
            match obj.shape_type() {
                ShapeType::Edge => {
                    self.pending_edges.push(Edge::try_from(obj.clone())?);
                }
                ShapeType::Wire => {
                    for e in extract_subshapes(obj, ShapeType::Edge)? {
                        self.pending_edges.push(Edge::try_from(e)?);
                    }
                }
                other => {
                    return Err(B123dError::invalid_argument(format!(
                        "BuildSketch::add_to_pending expects Edge or Wire, found {other}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn solids(&self, _select: Select) -> Result<ShapeList<Solid>> {
        Err(B123dError::NotImplemented(
            "solids() does not apply to BuildSketch",
        ))
    }

    fn solid(&self, _select: Select) -> Result<Solid> {
        Err(B123dError::NotImplemented(
            "solid() does not apply to BuildSketch",
        ))
    }
}

impl HasBuildScope for BuildLine {
    #[inline]
    fn scope(&self) -> &BuildScope {
        &self.scope
    }

    #[inline]
    fn scope_mut(&mut self) -> &mut BuildScope {
        &mut self.scope
    }
}

impl Builder for BuildLine {
    type Output = Curve;

    #[inline]
    fn tag(&self) -> BuilderTag {
        BuilderTag::BuildLine
    }

    #[inline]
    fn meta(&self) -> &BuilderMeta {
        &self.meta
    }

    #[inline]
    fn meta_mut(&mut self) -> &mut BuilderMeta {
        &mut self.meta
    }

    #[inline]
    fn active_shape(&self) -> &Shape {
        self.line_local.as_shape()
    }

    #[inline]
    fn active_shape_mut(&mut self) -> &mut Shape {
        &mut self.line_local.0
    }

    #[inline]
    fn output_local(&self) -> &Curve {
        &self.line_local
    }

    #[inline]
    fn last_history(&self) -> &ShapeHistory {
        &self.last_history
    }

    #[inline]
    fn set_last_history(&mut self, history: ShapeHistory) {
        self.last_history = history;
    }

    #[inline]
    fn obj_before(&self) -> Option<&Shape> {
        self.obj_before.as_ref().map(ShapeInput::as_shape)
    }

    fn add_to_context(
        &mut self,
        objects: &[Shape],
        _faces_to_pending: bool,
        clean: bool,
        mode: Mode,
    ) -> Result<()> {
        self.obj_before = Some(self.line_local.clone());
        if mode == Mode::Private || objects.is_empty() {
            return Ok(());
        }

        let parts = partition_inputs(objects)?;
        if !parts.faces.is_empty() || !parts.solids.is_empty() {
            return Err(B123dError::invalid_argument(
                "BuildLine only accepts Edge and Wire inputs",
            ));
        }

        let edge_shapes: Vec<Shape> = parts.edges.into_iter().map(Shape::from).collect();
        if !edge_shapes.is_empty() {
            let (combined, history) =
                combine_shapes_with_mode(self.line_local.as_shape(), &edge_shapes, mode, clean)?;
            let wrapped = wrap_as_compound_like(combined)?;
            self.line_local = Curve(wrapped);
            self.last_history = history;
            self.placed_obj = None;
        }
        Ok(())
    }

    fn add_to_pending(&mut self, _objects: &[Shape], _face_plane: Option<Plane>) -> Result<()> {
        Err(B123dError::NotImplemented(
            "add_to_pending does not apply to BuildLine",
        ))
    }

    fn faces(&self, _select: Select) -> Result<ShapeList<Face>> {
        Err(B123dError::NotImplemented(
            "faces() does not apply to BuildLine",
        ))
    }

    fn face(&self, _select: Select) -> Result<Face> {
        Err(B123dError::NotImplemented(
            "face() does not apply to BuildLine",
        ))
    }

    fn solids(&self, _select: Select) -> Result<ShapeList<Solid>> {
        Err(B123dError::NotImplemented(
            "solids() does not apply to BuildLine",
        ))
    }

    fn solid(&self, _select: Select) -> Result<Solid> {
        Err(B123dError::NotImplemented(
            "solid() does not apply to BuildLine",
        ))
    }
}

impl HasBuildScope for BuildSheet {
    #[inline]
    fn scope(&self) -> &BuildScope {
        &self.scope
    }

    #[inline]
    fn scope_mut(&mut self) -> &mut BuildScope {
        &mut self.scope
    }
}

impl Builder for BuildSheet {
    type Output = Shell;

    #[inline]
    fn tag(&self) -> BuilderTag {
        BuilderTag::BuildSheet
    }

    #[inline]
    fn meta(&self) -> &BuilderMeta {
        &self.meta
    }

    #[inline]
    fn meta_mut(&mut self) -> &mut BuilderMeta {
        &mut self.meta
    }

    #[inline]
    fn active_shape(&self) -> &Shape {
        self.sheet_local.as_shape()
    }

    #[inline]
    fn active_shape_mut(&mut self) -> &mut Shape {
        &mut self.sheet_local.0
    }

    #[inline]
    fn output_local(&self) -> &Shell {
        &self.sheet_local
    }

    #[inline]
    fn last_history(&self) -> &ShapeHistory {
        &self.last_history
    }

    #[inline]
    fn set_last_history(&mut self, history: ShapeHistory) {
        self.last_history = history;
    }

    #[inline]
    fn obj_before(&self) -> Option<&Shape> {
        self.obj_before.as_ref().map(ShapeInput::as_shape)
    }

    fn add_to_context(
        &mut self,
        objects: &[Shape],
        _faces_to_pending: bool,
        _clean: bool,
        mode: Mode,
    ) -> Result<()> {
        if mode == Mode::Private || objects.is_empty() {
            return Ok(());
        }

        let parts = partition_inputs(objects)?;
        if !parts.edges.is_empty() && parts.faces.is_empty() && parts.solids.is_empty() {
            return Err(B123dError::invalid_argument(
                "BuildSheet takes no edges or wires - draw sheet material in a nested BuildSketch",
            ));
        }
        if !parts.solids.is_empty() && mode != Mode::Subtract {
            return Err(B123dError::invalid_argument(
                "BuildSheet accepts Solids only as cutters with Mode::Subtract",
            ));
        }
        if parts.faces.is_empty() && parts.solids.is_empty() {
            return Ok(());
        }

        self.obj_before = Some(self.sheet_local.clone());
        let existing_faces: Vec<Face> = if self.sheet_local.is_empty() {
            Vec::new()
        } else {
            self.sheet_local.faces()?.into_vec()
        };
        let before = if self.sheet_local.is_empty() {
            Vec::new()
        } else {
            vec![self.sheet_local.as_shape().clone()]
        };

        let (new_shell, history) = match mode {
            Mode::Add => {
                let mut all_faces = existing_faces;
                let brought: Vec<Shape> =
                    parts.faces.iter().map(|f| f.as_shape().clone()).collect();
                all_faces.extend(parts.faces);
                let sewn = sew_sheet_faces_internal(&all_faces)?;
                let hist = ShapeHistory::empty().with_inputs(before, brought);
                (sewn, hist)
            }
            Mode::Replace => {
                let brought: Vec<Shape> =
                    parts.faces.iter().map(|f| f.as_shape().clone()).collect();
                let sewn = if parts.shells.len() == 1 && objects.len() == 1 {
                    parts.shells.into_iter().next().expect("single shell")
                } else {
                    sew_sheet_faces_internal(&parts.faces)?
                };
                let hist = ShapeHistory::empty().with_inputs(before, brought);
                (sewn, hist)
            }
            Mode::Subtract => {
                if existing_faces.is_empty() {
                    return Err(B123dError::builder_state("nothing to subtract from"));
                }
                let mut tools: Vec<Shape> = parts.solids.into_iter().map(Shape::from).collect();
                tools.extend(parts.faces.into_iter().map(Shape::from));
                let (cut_shape, hist) =
                    self.sheet_local.as_shape().cut_many_with_history(&tools)?;
                let cut_faces: Vec<Face> = extract_subshapes(&cut_shape, ShapeType::Face)?
                    .into_iter()
                    .map(Face::try_from)
                    .collect::<Result<Vec<_>>>()?;
                let sewn = if cut_faces.is_empty() {
                    Shell::null()
                } else {
                    sew_sheet_faces_internal(&cut_faces)?
                };
                (sewn, hist.with_inputs(before, tools))
            }
            Mode::Intersect => {
                return Err(B123dError::invalid_argument(
                    "BuildSheet does not yet support Mode::Intersect",
                ));
            }
            Mode::Private => unreachable!("handled above"),
        };

        self.sheet_local = new_shell;
        self.last_history = history;
        self.placed_obj = None;
        Ok(())
    }

    fn add_to_pending(&mut self, _objects: &[Shape], _face_plane: Option<Plane>) -> Result<()> {
        Err(B123dError::NotImplemented(
            "add_to_pending does not apply to BuildSheet",
        ))
    }
}

// ---------------------------------------------------------------------------
// `BuildContextExt`: inverted `Shape -> Builder` extension trait
// ---------------------------------------------------------------------------

/// Extension trait on every topological shape (`T: ShapeInput`) that inverts
/// upstream Python's upward `shape_core -> build_part / build_sheet` coupling
/// while keeping `b123d-topology` completely acyclic.
pub trait BuildContextExt: ShapeInput {
    /// Insert a clone of this shape into `builder` at `builder.effective_locations()`
    /// using `mode` and default cleaning (`clean = true`).
    fn add_to<B: Builder>(&self, builder: &mut B, mode: Mode) -> Result<()> {
        self.add_to_with_clean(builder, true, mode)
    }

    /// Insert a clone of this shape into `builder` at `builder.effective_locations()`
    /// with explicit `clean` and `mode`.
    fn add_to_with_clean<B: Builder>(
        &self,
        builder: &mut B,
        clean: bool,
        mode: Mode,
    ) -> Result<()> {
        let shape = self.as_shape();
        if shape.is_empty() || mode == Mode::Private {
            return Ok(());
        }
        let locs = builder.effective_locations();
        let placed = place_shapes_at_locations(std::slice::from_ref(shape), &locs)?;
        builder.add_to_context(&placed, true, clean, mode)
    }

    /// Seed a new [`BuildPart`] with this shape.
    #[allow(clippy::wrong_self_convention)]
    fn into_part_builder(&self, mode: Mode) -> Result<BuildPart> {
        let mut b = BuildPart::with_placements(vec![Location::identity()], mode);
        if !self.as_shape().is_empty() {
            b.add_to_context(std::slice::from_ref(self.as_shape()), true, true, Mode::Add)?;
        }
        Ok(b)
    }

    /// Seed a new [`BuildSketch`] with this shape.
    #[allow(clippy::wrong_self_convention)]
    fn into_sketch_builder(&self, mode: Mode) -> Result<BuildSketch> {
        let mut b = BuildSketch::with_placements(vec![Location::identity()], mode);
        if !self.as_shape().is_empty() {
            b.add_to_context(std::slice::from_ref(self.as_shape()), true, true, Mode::Add)?;
        }
        Ok(b)
    }

    /// Seed a new [`BuildLine`] with this shape.
    #[allow(clippy::wrong_self_convention)]
    fn into_line_builder(&self, mode: Mode) -> Result<BuildLine> {
        let mut b = BuildLine::with_placement(Location::identity(), mode);
        if !self.as_shape().is_empty() {
            b.add_to_context(std::slice::from_ref(self.as_shape()), true, true, Mode::Add)?;
        }
        Ok(b)
    }

    /// Seed a new [`BuildSheet`] with this shape and validated `parameters`.
    #[allow(clippy::wrong_self_convention)]
    fn into_sheet_builder(
        &self,
        parameters: SheetMetalParameters,
        mode: Mode,
    ) -> Result<BuildSheet> {
        let mut b = BuildSheet::with_placements(vec![Location::identity()], parameters, mode)?;
        if !self.as_shape().is_empty() {
            b.add_to_context(std::slice::from_ref(self.as_shape()), true, true, Mode::Add)?;
        }
        Ok(b)
    }

    /// Derive a construction [`Plane`] from this shape:
    /// - For a planar [`Face`], returns its underlying [`Face::geom_plane`].
    /// - Otherwise returns the plane of [`Shape::location`].
    fn as_workplane(&self) -> Result<Plane> {
        let shape = self.as_shape();
        if shape.is_empty() {
            return Ok(Plane::xy());
        }
        if shape.shape_type() == ShapeType::Face {
            let face = Face::try_from(shape.clone())?;
            return face.geom_plane();
        }
        shape.location().to_plane()
    }

    /// Returns `true` if this shape (vertex, edge, or face) belongs to `sheet`'s
    /// current `sheet_local` topology.
    fn is_in_sheet(&self, sheet: &BuildSheet) -> bool {
        let shape = self.as_shape();
        if shape.is_empty() || sheet.sheet_local.is_empty() {
            return false;
        }
        match shape.shape_type() {
            ShapeType::Vertex => {
                let Ok(v) = Vertex::try_from(shape.clone()) else {
                    return false;
                };
                let target_pt = v.to_vector();
                sheet
                    .sheet_local
                    .vertices()
                    .map(|verts| {
                        verts
                            .iter()
                            .any(|cand| (cand.to_vector() - target_pt).length() <= TOLERANCE)
                    })
                    .unwrap_or(false)
            }
            ShapeType::Edge => sheet
                .sheet_local
                .edges()
                .map(|edges| edges.iter().any(|cand| cand.is_same(shape)))
                .unwrap_or(false),
            ShapeType::Face => sheet
                .sheet_local
                .faces()
                .map(|faces| faces.iter().any(|cand| cand.is_same(shape)))
                .unwrap_or(false),
            _ => false,
        }
    }
}

impl<T: ShapeInput + ?Sized> BuildContextExt for T {}

// ---------------------------------------------------------------------------
// `GenericOpTarget`: polymorphic target contract for `bld-generic-ops`
// ---------------------------------------------------------------------------

/// Classification of a [`GenericOpTarget`] (scoped builder vs standalone shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetKind {
    /// Target is one of the four scoped builders.
    Builder(BuilderTag),
    /// Target is a standalone Algebra-mode topology shape.
    Standalone,
}

/// Polymorphic target contract shared by `ops::generic` (`insert`, `fillet`,
/// `chamfer`, `mirror`, `offset`, `scale`, `split`, `sweep`, `bounding_box`,
/// `project_to_plane`, etc.) so every generic operation supports both Builder
/// mode (`&mut BuildPart` / `BuildSketch` / `BuildLine` / `BuildSheet`) and
/// Algebra mode (standalone `Part`, `Sketch`, `Curve`, `Shell`, `Solid`,
/// `Face`, `Wire`, `Edge`, `Compound`, `Shape`) with identical signatures.
pub trait GenericOpTarget {
    /// Concrete typed shape returned after applying the operation.
    type ResultShape: ShapeInput + Clone;

    /// Whether this target is a scoped builder or a standalone shape.
    fn target_kind(&self) -> TargetKind;

    /// Borrow the underlying [`Shape`] to operate on.
    fn target_shape(&self) -> &Shape;

    /// Active locations (identity for standalone shapes;
    /// `Builder::effective_locations` for builders).
    fn target_locations(&self) -> Vec<Location>;

    /// Active combination mode (`Mode::Replace` for standalone shapes;
    /// `Builder::current_mode` for builders).
    fn target_mode(&self) -> Mode;

    /// Apply an operation's produced `result` (and optional `history`) back to
    /// this target according to `mode` and return the typed result shape.
    fn apply_generic_result(
        &mut self,
        result: Shape,
        history: Option<ShapeHistory>,
        clean: bool,
        mode: Mode,
    ) -> Result<Self::ResultShape>;

    /// Validate that `op` is permitted on this target.
    #[inline]
    fn validate_generic_op(&self, op: OperationKind) -> Result<()> {
        match self.target_kind() {
            TargetKind::Builder(tag) => validate_operation_for_tag(op, tag),
            TargetKind::Standalone => Ok(()),
        }
    }
}

macro_rules! impl_generic_target_for_builder {
    ($builder:ty, $output:ty) => {
        impl GenericOpTarget for $builder {
            type ResultShape = $output;

            #[inline]
            fn target_kind(&self) -> TargetKind {
                TargetKind::Builder(self.tag())
            }

            #[inline]
            fn target_shape(&self) -> &Shape {
                self.active_shape()
            }

            #[inline]
            fn target_locations(&self) -> Vec<Location> {
                self.effective_locations()
            }

            #[inline]
            fn target_mode(&self) -> Mode {
                self.current_mode()
            }

            fn apply_generic_result(
                &mut self,
                result: Shape,
                history: Option<ShapeHistory>,
                clean: bool,
                mode: Mode,
            ) -> Result<Self::ResultShape> {
                if mode == Mode::Private {
                    let wrapped = wrap_as_compound_like(result)?;
                    return <$output>::try_from(wrapped);
                }
                self.add_to_context(&[result], false, clean, mode)?;
                if let Some(hist) = history {
                    self.set_last_history(hist);
                }
                Ok(self.output_local().clone())
            }
        }
    };
}

impl_generic_target_for_builder!(BuildPart, Part);
impl_generic_target_for_builder!(BuildSketch, Sketch);
impl_generic_target_for_builder!(BuildLine, Curve);

impl GenericOpTarget for BuildSheet {
    type ResultShape = Shell;

    #[inline]
    fn target_kind(&self) -> TargetKind {
        TargetKind::Builder(BuilderTag::BuildSheet)
    }

    #[inline]
    fn target_shape(&self) -> &Shape {
        self.active_shape()
    }

    #[inline]
    fn target_locations(&self) -> Vec<Location> {
        self.effective_locations()
    }

    #[inline]
    fn target_mode(&self) -> Mode {
        self.current_mode()
    }

    fn apply_generic_result(
        &mut self,
        result: Shape,
        history: Option<ShapeHistory>,
        clean: bool,
        mode: Mode,
    ) -> Result<Shell> {
        if mode == Mode::Private {
            if result.shape_type() == ShapeType::Face {
                return Ok(Shell(result));
            }
            return Shell::try_from(result);
        }
        self.add_to_context(&[result], false, clean, mode)?;
        if let Some(hist) = history {
            self.set_last_history(hist);
        }
        Ok(self.sheet_local.clone())
    }
}

impl GenericOpTarget for Shape {
    type ResultShape = Shape;

    #[inline]
    fn target_kind(&self) -> TargetKind {
        TargetKind::Standalone
    }

    #[inline]
    fn target_shape(&self) -> &Shape {
        self
    }

    #[inline]
    fn target_locations(&self) -> Vec<Location> {
        vec![Location::identity()]
    }

    #[inline]
    fn target_mode(&self) -> Mode {
        Mode::Replace
    }

    fn apply_generic_result(
        &mut self,
        result: Shape,
        _history: Option<ShapeHistory>,
        clean: bool,
        mode: Mode,
    ) -> Result<Shape> {
        if mode == Mode::Private {
            return Ok(result);
        }
        let (combined, _) = combine_shapes_with_mode(self, &[result], mode, clean)?;
        *self = combined.clone();
        Ok(combined)
    }
}

macro_rules! impl_generic_target_for_standalone_wrapper {
    ($ty:ty) => {
        impl GenericOpTarget for $ty {
            type ResultShape = Shape;

            #[inline]
            fn target_kind(&self) -> TargetKind {
                TargetKind::Standalone
            }

            #[inline]
            fn target_shape(&self) -> &Shape {
                self.as_shape()
            }

            #[inline]
            fn target_locations(&self) -> Vec<Location> {
                vec![Location::identity()]
            }

            #[inline]
            fn target_mode(&self) -> Mode {
                Mode::Replace
            }

            fn apply_generic_result(
                &mut self,
                result: Shape,
                _history: Option<ShapeHistory>,
                clean: bool,
                mode: Mode,
            ) -> Result<Shape> {
                if mode == Mode::Private {
                    return Ok(result);
                }
                let (combined, _) =
                    combine_shapes_with_mode(self.as_shape(), &[result], mode, clean)?;
                if let Ok(typed) = <$ty>::try_from(combined.clone()) {
                    *self = typed;
                }
                Ok(combined)
            }
        }
    };
}

impl_generic_target_for_standalone_wrapper!(Part);
impl_generic_target_for_standalone_wrapper!(Sketch);
impl_generic_target_for_standalone_wrapper!(Curve);
impl_generic_target_for_standalone_wrapper!(Shell);
impl_generic_target_for_standalone_wrapper!(Solid);
impl_generic_target_for_standalone_wrapper!(Face);
impl_generic_target_for_standalone_wrapper!(Wire);
impl_generic_target_for_standalone_wrapper!(Edge);
impl_generic_target_for_standalone_wrapper!(Compound);

// ---------------------------------------------------------------------------
// `BuilderObject<B>`: polymorphic object contract for `bld-curves-1/2`,
// `bld-sketch-obj`, and `bld-part-obj`
// ---------------------------------------------------------------------------

/// Shared contract implemented by every parametric geometry object (`Line`,
/// `RadiusArc`, `Spline`, `Rectangle`, `Circle`, `Box`, `Cylinder`, `Sphere`,
/// etc.) across `objects::curve`, `objects::sketch`, and `objects::part`.
///
/// Replaces Python's `BaseObject` + `BaseObjectMeta` context-firewall metaclass
/// with a zero-overhead Rust trait that works identically in Algebra mode
/// ([`Self::build_local`]) and Builder mode ([`Self::add_to`] / [`Self::build_in`]).
pub trait BuilderObject<B: Builder>: Sized {
    /// Concrete topology type produced by this object (`Edge`, `Wire`, `Curve`,
    /// `Face`, `Sketch`, `Solid`, `Part`).
    type Built: ShapeInput + Into<Shape> + Clone;

    /// Builder tags that permit adding this object (matching upstream `_applies_to`).
    const APPLIES_TO: &'static [BuilderTag];

    /// Human-readable object name for diagnostic messages.
    fn object_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Construct this object's geometry in local coordinates without touching
    /// any builder (Algebra mode).
    fn build_local(&self) -> Result<Self::Built>;

    /// Default combination mode for this object (defaults to [`Mode::Add`]).
    #[inline]
    fn default_mode(&self) -> Mode {
        Mode::Add
    }

    /// Whether boolean integration should clean internal seams (defaults to `true`).
    #[inline]
    fn should_clean(&self) -> bool {
        true
    }

    /// Build this object, validate compatibility with `B`, place copies across
    /// `builder.effective_locations()`, and integrate into `builder` using `mode`.
    ///
    /// For [`BuildSheet`], sketch-dimensional (2D) objects drawn directly in a
    /// sheet are only permitted as cutters with [`Mode::Subtract`], matching
    /// upstream `BuildSheet._accept_publication`.
    fn add_to(&self, builder: &mut B, mode: Mode) -> Result<Self::Built> {
        validate_object_for_tag(self.object_name(), Self::APPLIES_TO, builder.tag())?;
        let built = self.build_local()?;
        let built_shape: Shape = built.clone().into();

        if builder.tag() == BuilderTag::BuildSheet
            && mode != Mode::Private
            && mode != Mode::Subtract
            && built_shape.dim() == Some(2)
            && Self::APPLIES_TO.contains(&BuilderTag::BuildSketch)
        {
            return Err(B123dError::invalid_argument(
                "BuildSheet takes a sketch object only as a cutter, with Mode::Subtract - draw sheet material in a nested BuildSketch",
            ));
        }

        if mode != Mode::Private {
            let locs = builder.effective_locations();
            let placed = place_shapes_at_locations(&[built_shape], &locs)?;
            builder.add_to_context(&placed, true, self.should_clean(), mode)?;
        }
        Ok(built)
    }

    /// Convenience helper calling [`Self::add_to`] with `builder.current_mode()`.
    #[inline]
    fn build_in(&self, builder: &mut B) -> Result<Self::Built> {
        let mode = builder.current_mode();
        self.add_to(builder, mode)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::types::{LINE_APPLIES_TO, PART_APPLIES_TO, SKETCH_APPLIES_TO};
    use b123d_core::enums::SheetSurface;
    use b123d_topology::two_d::Mixin2D;

    struct TestBox {
        x: f64,
        y: f64,
        z: f64,
    }

    impl<B: Builder> BuilderObject<B> for TestBox {
        type Built = Solid;
        const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

        fn build_local(&self) -> Result<Solid> {
            Solid::make_box(self.x, self.y, self.z)
        }
    }

    struct TestRect {
        w: f64,
        h: f64,
    }

    impl<B: Builder> BuilderObject<B> for TestRect {
        type Built = Face;
        const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

        fn build_local(&self) -> Result<Face> {
            Face::make_rect(self.w, self.h, &Plane::xy())
        }
    }

    struct TestSegment {
        len: f64,
    }

    impl<B: Builder> BuilderObject<B> for TestSegment {
        type Built = Edge;
        const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

        fn build_local(&self) -> Result<Edge> {
            Edge::make_line((0.0, 0.0, 0.0), (self.len, 0.0, 0.0))
        }
    }

    #[test]
    fn build_part_add_subtract_select_and_scope_restore() {
        let mut part = BuildPart::new();
        assert_eq!(part.tag(), BuilderTag::BuildPart);
        assert_eq!(part.max_dimension(), 0.0);

        // Add a 10x10x10 box via BuilderObject.
        part.add_object(&TestBox {
            x: 10.0,
            y: 10.0,
            z: 10.0,
        })
        .unwrap();
        assert_eq!(part.solids(Select::All).unwrap().len(), 1);
        assert!((part.part_local.volume() - 1000.0).abs() < 1e-4);

        // Subtract a 4x4x10 pocket inside a scoped location + mode block.
        part.with_mode(Mode::Subtract, |p| {
            p.with_location(Location::from_position((3.0, 3.0, 0.0)), |p| {
                p.add_object(&TestBox {
                    x: 4.0,
                    y: 4.0,
                    z: 10.0,
                })
            })
        })
        .unwrap();

        // Scope restored after closure.
        assert_eq!(part.current_mode(), Mode::Add);
        assert_eq!(part.active_locations().len(), 1);
        assert!((part.part_local.volume() - 840.0).abs() < 1e-3);

        // Select::Last returns faces introduced/created by the cut.
        let last_faces = part.faces(Select::Last).unwrap();
        assert!(!last_faces.is_empty());
        assert!(last_faces.len() < part.faces(Select::All).unwrap().len());
    }

    #[test]
    fn build_sketch_and_build_line_contracts() {
        let mut sketch = BuildSketch::new();
        sketch.add_object(&TestRect { w: 10.0, h: 6.0 }).unwrap();
        assert_eq!(sketch.faces(Select::All).unwrap().len(), 1);
        assert!((sketch.sketch_local.area() - 60.0).abs() < 1e-4);
        assert!(matches!(
            sketch.solids(Select::All),
            Err(B123dError::NotImplemented(_))
        ));

        // Curve object rejected by BuildSketch.
        assert!(sketch.add_object(&TestSegment { len: 5.0 }).is_err());

        let mut line = BuildLine::new();
        line.add_object(&TestSegment { len: 12.0 }).unwrap();
        assert_eq!(line.edges(Select::All).unwrap().len(), 1);
        assert!(matches!(
            line.faces(Select::All),
            Err(B123dError::NotImplemented(_))
        ));
        assert!(matches!(
            line.solids(Select::All),
            Err(B123dError::NotImplemented(_))
        ));
    }

    #[test]
    fn build_sheet_rejects_additive_sketch_object_and_accepts_subtractive_cutter() {
        let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap();
        let mut sheet = BuildSheet::new(params).unwrap();
        let base = Face::make_rect(20.0, 10.0, &Plane::xy()).unwrap();
        sheet
            .add_to_context(&[base.as_shape().clone()], false, false, Mode::Add)
            .unwrap();
        assert_eq!(sheet.faces(Select::All).unwrap().len(), 1);

        // Sketch object in Mode::Add must be rejected on BuildSheet.
        let err = sheet.add_object(&TestRect { w: 4.0, h: 4.0 });
        assert!(err.is_err());

        // Sketch object in Mode::Subtract cuts a hole in the sheet.
        sheet
            .with_mode(Mode::Subtract, |s| {
                s.add_object(&TestRect { w: 4.0, h: 4.0 })
            })
            .unwrap();
        let face = sheet.face(Select::All).unwrap();
        assert!((face.area().unwrap() - (200.0 - 16.0)).abs() < 1e-3);
        assert!(face.is_in_sheet(&sheet));
    }

    #[test]
    fn build_context_ext_and_generic_op_target() {
        let rect = Face::make_rect(8.0, 4.0, &Plane::xy()).unwrap();
        let wp = rect.as_workplane().unwrap();
        assert!((wp.z_dir.z.abs() - 1.0).abs() < 1e-6);

        let sketch = rect.into_sketch_builder(Mode::Add).unwrap();
        assert_eq!(
            sketch.target_kind(),
            TargetKind::Builder(BuilderTag::BuildSketch)
        );
        assert!(sketch.validate_generic_op(OperationKind::Fillet).is_ok());
        assert!(sketch.validate_generic_op(OperationKind::Flange).is_err());

        let mut standalone = Solid::make_box(2.0, 2.0, 2.0).unwrap();
        assert_eq!(standalone.target_kind(), TargetKind::Standalone);
        let second = Solid::make_box(2.0, 2.0, 2.0)
            .unwrap()
            .as_shape()
            .translated((2.0, 0.0, 0.0))
            .unwrap();
        let fused = standalone
            .apply_generic_result(second, None, true, Mode::Add)
            .unwrap();
        assert!((fused.volume() - 16.0).abs() < 1e-3);
    }
}
