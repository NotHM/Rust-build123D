//! Ergonomic inherent API for [`BuildPart`] (3D solid part builder).
//!
//! The canonical [`BuildPart`] struct (including [`BuildPart::new`] and
//! [`BuildPart::with_placements`]) lives in [`crate::common::types`], and its
//! [`crate::common::HasBuildScope`], [`Builder`], and [`crate::common::GenericOpTarget`] implementations
//! live in [`crate::common::builder`]. This module layers the high-level
//! upstream-compatible part-building API, pending-feature accessors, sheet
//! joint adoption, and nested builder combinators (`with_sketch`, `with_line`,
//! `with_sheet`, `with_part`) directly onto [`BuildPart`].

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Mode, Select, ShapeType};
use b123d_core::geometry::{Location, Plane};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::{extract_subshapes, ShapeInput};
use b123d_topology::{
    Curve, Edge, Face, Part, ShapeList, SheetMetalParameters, Shell, Sketch, Solid, Vertex, Wire,
};

use crate::common::builder::{BuildContextExt, Builder};
use crate::common::scope::BuildScope;
use crate::common::types::{
    normalize_placements, BuildLine, BuildPart, BuildSheet, BuildSketch, PendingSheet,
    PlacementLike,
};

impl BuildPart {
    // -----------------------------------------------------------------------
    // Placement constructors & scoped entry points
    // -----------------------------------------------------------------------

    /// Create an empty [`BuildPart`] placed on `plane` with [`Mode::Add`].
    pub fn on(plane: impl PlacementLike) -> Result<Self> {
        Self::on_with_mode(plane, Mode::Add)
    }

    /// Create an empty [`BuildPart`] placed on `plane` with explicit `mode`.
    pub fn on_with_mode(plane: impl PlacementLike, mode: Mode) -> Result<Self> {
        Ok(Self::with_placements(
            vec![plane.to_placement_location()?],
            mode,
        ))
    }

    /// Create an empty [`BuildPart`] placed across multiple `placements` with
    /// explicit `mode`.
    pub fn on_many<I, P>(placements: I, mode: Mode) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: PlacementLike,
    {
        Ok(Self::with_placements(
            normalize_placements(placements)?,
            mode,
        ))
    }

    /// Execute `f` inside a fresh [`BuildPart`] on `Plane::xy()` and return
    /// the constructed [`Part`].
    pub fn build<F>(f: F) -> Result<Part>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        Self::build_on(Plane::xy(), f)
    }

    /// Execute `f` inside a fresh [`BuildPart`] placed on `plane` and return
    /// the placed [`Part`].
    pub fn build_on<F>(plane: impl PlacementLike, f: F) -> Result<Part>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        Self::build_on_many([plane], Mode::Add, f)
    }

    /// Execute `f` inside a fresh [`BuildPart`] across `placements` with
    /// `mode`, returning the placed [`Part`].
    pub fn build_on_many<I, P, F>(placements: I, mode: Mode, f: F) -> Result<Part>
    where
        I: IntoIterator<Item = P>,
        P: PlacementLike,
        F: FnOnce(&mut Self) -> Result<()>,
    {
        let mut builder = Self::on_many(placements, mode)?;
        f(&mut builder)?;
        builder.into_part()
    }

    // -----------------------------------------------------------------------
    // Output & local product accessors
    // -----------------------------------------------------------------------

    /// Return the placed output [`Part`] (`part_local` transformed to this
    /// builder's output placements and publication locations).
    ///
    /// When there is a single placement and joints have been recorded on this
    /// builder, moved copies of those joints are attached to the returned part.
    pub fn part(&self) -> Result<Part> {
        if self.part_local.is_empty() {
            return Ok(Part::empty());
        }
        let mut placed = self.place_output()?;
        let placements = self.scope.placements();
        if placements.len() == 1 && !self.joints.is_empty() {
            let loc = placements[0];
            let owner_key = placed.hash_code();
            for (label, data) in &self.joints {
                let mut moved = data.clone();
                moved.relative_location = loc * moved.relative_location;
                moved.parent_key = Some(owner_key);
                placed.joints.insert(label.clone(), moved);
            }
        }
        Part::try_from(placed)
    }

    /// Borrow the local construction [`Part`] before output placements.
    #[inline]
    pub fn part_local(&self) -> &Part {
        &self.part_local
    }

    /// Replace the local construction [`Part`] and invalidate any cached
    /// placed output.
    #[inline]
    pub fn set_part(&mut self, value: Part) {
        self.part_local = value;
        self.placed_obj = None;
    }

    /// Transfer joints accumulated on this builder onto `part_local` (mirrors
    /// upstream `BuildPart._exit_extras`).
    pub fn finalize_joints(&mut self) {
        if self.joints.is_empty() {
            return;
        }
        let owner_key = self.part_local.hash_code();
        for (label, data) in self.joints.clone() {
            let mut bound = data;
            bound.parent_key = Some(owner_key);
            self.part_local.0.joints.insert(label, bound);
        }
    }

    /// Consume this builder, finalize its local joints, and return its placed
    /// output [`Part`].
    pub fn into_part(mut self) -> Result<Part> {
        self.finalize_joints();
        let placed = self.part()?;
        self.placed_obj = Some(placed.clone());
        Ok(placed)
    }

    /// Total volume of `part_local` (`0.0` when empty).
    #[inline]
    pub fn volume(&self) -> f64 {
        if self.part_local.is_empty() {
            0.0
        } else {
            self.part_local.volume()
        }
    }

    // -----------------------------------------------------------------------
    // Geometry integration helpers
    // -----------------------------------------------------------------------

    /// Add `shape` at `effective_locations()` using `current_mode()`.
    pub fn add(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        let mode = self.current_mode();
        self.add_with_mode(shape, mode)
    }

    /// Add `shape` at `effective_locations()` using an explicit `mode`.
    pub fn add_with_mode(&mut self, shape: impl ShapeInput, mode: Mode) -> Result<&mut Self> {
        shape.add_to(self, mode)?;
        Ok(self)
    }

    /// Subtract `shape` from `part_local` at `effective_locations()`.
    pub fn subtract(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        self.add_with_mode(shape, Mode::Subtract)
    }

    /// Intersect `part_local` with `shape` at `effective_locations()`.
    pub fn intersect(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        self.add_with_mode(shape, Mode::Intersect)
    }

    /// Replace `part_local` with `shape` at `effective_locations()`.
    pub fn replace(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        self.add_with_mode(shape, Mode::Replace)
    }

    // -----------------------------------------------------------------------
    // Pending feature accessors (`faces`, `planes`, `edges`, `sheets`)
    // -----------------------------------------------------------------------

    /// Faces queued for 3D feature operations (`extrude`, `revolve`, `loft`,
    /// `sweep`).
    #[inline]
    pub fn pending_faces(&self) -> &[Face] {
        &self.pending_faces
    }

    /// Construction planes aligned with [`Self::pending_faces`].
    #[inline]
    pub fn pending_face_planes(&self) -> &[Plane] {
        &self.pending_face_planes
    }

    /// Workplanes queued for planar operations.
    #[inline]
    pub fn pending_planes(&self) -> &[Plane] {
        &self.pending_planes
    }

    /// Edges queued for sweeps, paths, or wire construction.
    #[inline]
    pub fn pending_edges(&self) -> &[Edge] {
        &self.pending_edges
    }

    /// Sheet-metal shells published from nested [`BuildSheet`] scopes.
    #[inline]
    pub fn pending_sheets(&self) -> &[PendingSheet] {
        &self.pending_sheets
    }

    /// Combine [`Self::pending_edges`] into a single [`Wire`] (mirrors
    /// upstream `BuildPart.pending_edges_as_wire`).
    pub fn pending_edges_as_wire(&self) -> Result<Wire> {
        if self.pending_edges.is_empty() {
            return Err(B123dError::builder_state("no pending edges to combine"));
        }
        let mut wires = Wire::combine_edges(&self.pending_edges, TOLERANCE)?;
        if wires.is_empty() {
            return Err(B123dError::builder_state(
                "pending edges could not be combined into a wire",
            ));
        }
        Ok(wires.remove(0))
    }

    /// Drain and return `(pending_faces, pending_face_planes)`.
    pub fn take_pending_faces(&mut self) -> (Vec<Face>, Vec<Plane>) {
        (
            std::mem::take(&mut self.pending_faces),
            std::mem::take(&mut self.pending_face_planes),
        )
    }

    /// Drain and return `pending_edges`.
    pub fn take_pending_edges(&mut self) -> Vec<Edge> {
        std::mem::take(&mut self.pending_edges)
    }

    /// Drain and return `pending_sheets`.
    pub fn take_pending_sheets(&mut self) -> Vec<PendingSheet> {
        std::mem::take(&mut self.pending_sheets)
    }

    /// Push a construction `plane` onto `pending_planes`.
    #[inline]
    pub fn push_pending_plane(&mut self, plane: Plane) {
        self.pending_planes.push(plane);
    }

    // -----------------------------------------------------------------------
    // Sheet-metal publication & joint adoption (upstream `_accept_publication`)
    // -----------------------------------------------------------------------

    /// Capture a nested [`BuildSheet`]'s placed shell(s) as pending sheet
    /// inputs with exact `SheetMetalParameters`, and adopt its joints into this
    /// part (mirrors upstream `BuildPart._accept_publication` for `BuildSheet`).
    pub fn accept_sheet(&mut self, sheet: &mut BuildSheet, placements: &[Location]) -> Result<()> {
        let placed = sheet.sheet()?;
        if placed.is_empty() {
            return Ok(());
        }
        let shells = match placed.shape_type() {
            ShapeType::Shell | ShapeType::Face => vec![Shell(placed)],
            _ => {
                let mut found: Vec<Shell> = extract_subshapes(&placed, ShapeType::Shell)?
                    .into_iter()
                    .map(Shell::try_from)
                    .collect::<Result<Vec<_>>>()?;
                if found.is_empty() {
                    found = extract_subshapes(&placed, ShapeType::Face)?
                        .into_iter()
                        .map(Shell)
                        .collect();
                }
                found
            }
        };
        if !shells.is_empty() {
            let params = sheet.sheet_parameters;
            for sh in shells {
                self.pending_sheets.push(PendingSheet::new(sh, params));
            }
            self.adopt_sheet_joints(sheet, placements)?;
        }
        Ok(())
    }

    /// Bind a nested sheet's local joints onto this part, one per placement:
    /// keeping `label` for a single placement, or `label0`, `label1`, ... for
    /// multiple placements (failing if any generated label already exists).
    ///
    /// Mirrors upstream `BuildPart._adopt_sheet_joints`.
    pub fn adopt_sheet_joints(
        &mut self,
        sheet: &mut BuildSheet,
        placements: &[Location],
    ) -> Result<()> {
        if sheet.joints.is_empty() {
            return Ok(());
        }
        let labels_to_move: Vec<String> = sheet.joints.keys().cloned().collect();
        for label in labels_to_move {
            let Some(joint) = sheet.joints.remove(&label) else {
                continue;
            };
            let target_labels: Vec<String> = if placements.len() <= 1 {
                vec![label.clone()]
            } else {
                let generated: Vec<String> = (0..placements.len())
                    .map(|idx| format!("{label}{idx}"))
                    .collect();
                let taken: Vec<&str> = generated
                    .iter()
                    .filter(|name| self.joints.contains_key(*name))
                    .map(String::as_str)
                    .collect();
                if !taken.is_empty() {
                    return Err(B123dError::invalid_argument(format!(
                        "joint label(s) {:?} already exist on the part; the sheet is placed several times",
                        taken
                    )));
                }
                generated
            };

            let effective_placements = if placements.is_empty() {
                vec![Location::identity()]
            } else {
                placements.to_vec()
            };
            for (name, placement) in target_labels.into_iter().zip(effective_placements) {
                let mut moved = joint.clone();
                moved.label.clone_from(&name);
                moved.relative_location = placement * moved.relative_location;
                moved.parent_key = None;
                self.joints.insert(name, moved);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Nested builder combinators (panic/error-isolated publication)
    // -----------------------------------------------------------------------

    /// Run a nested [`BuildPart`] inheriting this part's active locations as
    /// publication locations.
    pub fn with_part<F>(&mut self, mode: Mode, f: F) -> Result<Part>
    where
        F: FnOnce(&mut BuildPart) -> Result<()>,
    {
        self.with_part_on(vec![Location::identity()], mode, f)
    }

    /// Run a nested [`BuildPart`] with explicit output `placements` and
    /// publication `mode`.
    pub fn with_part_on<F>(&mut self, placements: Vec<Location>, mode: Mode, f: F) -> Result<Part>
    where
        F: FnOnce(&mut BuildPart) -> Result<()>,
    {
        let pub_locs = self.effective_locations();
        let out_locs = if placements.is_empty() {
            vec![Location::identity()]
        } else {
            placements
        };
        let mut child = BuildPart::with_placements(out_locs.clone(), mode);
        child.scope = BuildScope::child_for_publication(pub_locs, out_locs);
        f(&mut child)?;
        let placed = child.into_part()?;
        if mode != Mode::Private && !placed.is_empty() {
            self.add_to_context(&[placed.as_shape().clone()], true, true, mode)?;
        }
        Ok(placed)
    }

    /// Run a nested [`BuildSketch`] inside this part, inheriting active
    /// locations as publication locations. On success, its placed faces are
    /// queued into `pending_faces` (with aligned `pending_face_planes`).
    pub fn with_sketch<F>(&mut self, f: F) -> Result<Sketch>
    where
        F: FnOnce(&mut BuildSketch) -> Result<()>,
    {
        self.with_sketch_on_many([Location::identity()], Mode::Add, f)
    }

    /// Run a nested [`BuildSketch`] placed on `placement`.
    pub fn with_sketch_on<F>(&mut self, placement: impl PlacementLike, f: F) -> Result<Sketch>
    where
        F: FnOnce(&mut BuildSketch) -> Result<()>,
    {
        self.with_sketch_on_many([placement], Mode::Add, f)
    }

    /// Run a nested [`BuildSketch`] across `placements` with explicit `mode`.
    pub fn with_sketch_on_many<I, P, F>(
        &mut self,
        placements: I,
        mode: Mode,
        f: F,
    ) -> Result<Sketch>
    where
        I: IntoIterator<Item = P>,
        P: PlacementLike,
        F: FnOnce(&mut BuildSketch) -> Result<()>,
    {
        let pub_locs = self.effective_locations();
        let out_locs = normalize_placements(placements)?;
        let mut child = BuildSketch::with_placements(out_locs.clone(), mode);
        child.scope = BuildScope::child_for_publication(pub_locs, out_locs);
        f(&mut child)?;
        let placed = child.into_sketch()?;
        if mode != Mode::Private && !placed.is_empty() {
            for face in placed.faces() {
                let plane = face.geom_plane().unwrap_or_else(|_| Plane::xy());
                self.pending_faces.push(face);
                self.pending_face_planes.push(plane);
            }
        }
        Ok(placed)
    }

    /// Run a nested [`BuildLine`] inside this part, publishing its placed
    /// edges into `pending_edges`.
    pub fn with_line<F>(&mut self, f: F) -> Result<Curve>
    where
        F: FnOnce(&mut BuildLine) -> Result<()>,
    {
        self.with_line_on(Location::identity(), Mode::Add, f)
    }

    /// Run a nested [`BuildLine`] placed on `placement` with explicit `mode`.
    pub fn with_line_on<F>(
        &mut self,
        placement: impl PlacementLike,
        mode: Mode,
        f: F,
    ) -> Result<Curve>
    where
        F: FnOnce(&mut BuildLine) -> Result<()>,
    {
        let pub_locs = self.effective_locations();
        let out_loc = placement.to_placement_location()?;
        let mut child = BuildLine::with_placement(out_loc, mode);
        child.scope = BuildScope::child_for_publication(pub_locs, vec![out_loc]);
        f(&mut child)?;
        let placed = child.into_line()?;
        if mode != Mode::Private && !placed.is_empty() {
            self.pending_edges.extend(placed.edges());
        }
        Ok(placed)
    }

    /// Run a nested [`BuildSheet`] inside this part, capturing its placed
    /// shell(s) and exact [`SheetMetalParameters`] into `pending_sheets` and
    /// adopting its joints.
    pub fn with_sheet<F>(&mut self, parameters: SheetMetalParameters, f: F) -> Result<Shell>
    where
        F: FnOnce(&mut BuildSheet) -> Result<()>,
    {
        self.with_sheet_on(Location::identity(), parameters, Mode::Add, f)
    }

    /// Run a nested [`BuildSheet`] placed on `placement` with explicit
    /// `parameters` and `mode`.
    pub fn with_sheet_on<F>(
        &mut self,
        placement: impl PlacementLike,
        parameters: SheetMetalParameters,
        mode: Mode,
        f: F,
    ) -> Result<Shell>
    where
        F: FnOnce(&mut BuildSheet) -> Result<()>,
    {
        let pub_locs = self.effective_locations();
        let out_loc = placement.to_placement_location()?;
        let mut child = BuildSheet::with_placements(vec![out_loc], parameters, mode)?;
        child.scope = BuildScope::child_for_publication(pub_locs, vec![out_loc]);
        let placements = child.scope.placements();
        f(&mut child)?;
        if mode != Mode::Private {
            self.accept_sheet(&mut child, &placements)?;
        }
        Ok(child.sheet_local.clone())
    }

    /// Run a nested [`BuildSheet`] across multiple `placements`, adopting each
    /// placement's sheet shell and joints into this part.
    pub fn with_sheet_on_many<I, P, F>(
        &mut self,
        placements: I,
        parameters: SheetMetalParameters,
        mode: Mode,
        f: F,
    ) -> Result<Shell>
    where
        I: IntoIterator<Item = P>,
        P: PlacementLike,
        F: FnOnce(&mut BuildSheet) -> Result<()>,
    {
        let pub_locs = self.effective_locations();
        let out_locs = normalize_placements(placements)?;
        let mut child = BuildSheet::with_placements(out_locs.clone(), parameters, mode)?;
        child.scope = BuildScope::child_for_publication(pub_locs, out_locs);
        let effective_placements = child.scope.placements();
        f(&mut child)?;
        if mode != Mode::Private {
            self.accept_sheet(&mut child, &effective_placements)?;
        }
        Ok(child.sheet_local.clone())
    }

    // -----------------------------------------------------------------------
    // Topology selectors (delegating to `Builder`)
    // -----------------------------------------------------------------------

    /// Return solids matching `select` (mirrors [`Builder::solids`]).
    #[inline]
    pub fn solids(&self, select: Select) -> Result<ShapeList<Solid>> {
        Builder::solids(self, select)
    }

    /// Return the unique solid matching `select` (mirrors [`Builder::solid`]).
    #[inline]
    pub fn solid(&self, select: Select) -> Result<Solid> {
        Builder::solid(self, select)
    }

    /// Return faces matching `select` (mirrors [`Builder::faces`]).
    #[inline]
    pub fn faces(&self, select: Select) -> Result<ShapeList<Face>> {
        Builder::faces(self, select)
    }

    /// Return the unique face matching `select` (mirrors [`Builder::face`]).
    #[inline]
    pub fn face(&self, select: Select) -> Result<Face> {
        Builder::face(self, select)
    }

    /// Return edges matching `select` (mirrors [`Builder::edges`]).
    #[inline]
    pub fn edges(&self, select: Select) -> Result<ShapeList<Edge>> {
        Builder::edges(self, select)
    }

    /// Return the unique edge matching `select` (mirrors [`Builder::edge`]).
    #[inline]
    pub fn edge(&self, select: Select) -> Result<Edge> {
        Builder::edge(self, select)
    }

    /// Return wires matching `select` (mirrors [`Builder::wires`]).
    #[inline]
    pub fn wires(&self, select: Select) -> Result<ShapeList<Wire>> {
        Builder::wires(self, select)
    }

    /// Return the unique wire matching `select` (mirrors [`Builder::wire`]).
    #[inline]
    pub fn wire(&self, select: Select) -> Result<Wire> {
        Builder::wire(self, select)
    }

    /// Return vertices matching `select` (mirrors [`Builder::vertices`]).
    #[inline]
    pub fn vertices(&self, select: Select) -> Result<ShapeList<Vertex>> {
        Builder::vertices(self, select)
    }

    /// Return the unique vertex matching `select` (mirrors [`Builder::vertex`]).
    #[inline]
    pub fn vertex(&self, select: Select) -> Result<Vertex> {
        Builder::vertex(self, select)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::SheetSurface;
    use b123d_topology::JointData;

    #[test]
    fn build_part_add_subtract_intersect_and_replace() {
        let part = BuildPart::build(|p| {
            p.add(Solid::make_box(10.0, 10.0, 10.0)?)?;
            assert_eq!(p.solids(Select::All)?.len(), 1);
            assert_eq!(p.faces(Select::All)?.len(), 6);
            assert_eq!(p.edges(Select::All)?.len(), 12);
            assert_eq!(p.vertices(Select::All)?.len(), 8);

            let pocket = Solid::make_box(4.0, 4.0, 10.0)?
                .as_shape()
                .translated((3.0, 3.0, 0.0))?;
            p.subtract(pocket)?;
            assert!((p.volume() - 840.0).abs() < 1e-3);

            let half = Solid::make_box(5.0, 10.0, 10.0)?;
            p.intersect(half)?;
            assert!((p.volume() - 420.0).abs() < 1e-3);

            p.replace(Solid::make_box(2.0, 3.0, 4.0)?)?;
            assert!((p.volume() - 24.0).abs() < 1e-4);
            Ok(())
        })
        .unwrap();

        assert!((part.volume() - 24.0).abs() < 1e-4);
    }

    #[test]
    fn build_part_nested_sketch_and_line_populate_pending_lists() {
        let mut bp = BuildPart::new();

        bp.with_sketch_on(Plane::xy().offset(5.0), |s| {
            s.add(Face::make_rect(4.0, 6.0, &Plane::xy())?)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(bp.pending_faces().len(), 1);
        assert_eq!(bp.pending_face_planes().len(), 1);
        assert!((bp.pending_face_planes()[0].origin.z - 5.0).abs() < 1e-6);

        bp.with_line(|l| {
            l.segment((0.0, 0.0, 0.0), (5.0, 0.0, 0.0))?;
            l.segment((5.0, 0.0, 0.0), (5.0, 3.0, 0.0))?;
            Ok(())
        })
        .unwrap();
        assert_eq!(bp.pending_edges().len(), 2);
        let wire = bp.pending_edges_as_wire().unwrap();
        assert_eq!(wire.edges().unwrap().len(), 2);

        // Failed nested sketch leaves pending_faces unchanged.
        let err = bp.with_sketch(|s| {
            s.add(Face::make_rect(1.0, 1.0, &Plane::xy())?)?;
            Err(B123dError::builder_state("boom"))
        });
        assert!(err.is_err());
        assert_eq!(bp.pending_faces().len(), 1);
    }

    #[test]
    fn build_part_nested_sheet_captures_params_and_adopts_joints() {
        let params = SheetMetalParameters::new(2.0, Some(3.0), 0.4, SheetSurface::Inside).unwrap();
        let mut bp = BuildPart::new();

        // Single placement retains exact joint label.
        bp.with_sheet_on(
            Location::from_position((10.0, 0.0, 0.0)),
            params,
            Mode::Add,
            |sh| {
                sh.add(Face::make_rect(20.0, 10.0, &Plane::xy())?)?;
                sh.joints.insert(
                    "mount".to_string(),
                    JointData::rigid("mount", Location::from_position((1.0, 2.0, 0.0))),
                );
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(bp.pending_sheets().len(), 1);
        assert!((bp.pending_sheets()[0].parameters.thickness - 2.0).abs() < 1e-9);
        assert!((bp.pending_sheets()[0].parameters.k_factor - 0.4).abs() < 1e-9);
        let j = bp.joints.get("mount").unwrap();
        assert!((j.relative_location.position.x - 11.0).abs() < 1e-6);

        // Multiple placements label joints mount0, mount1.
        bp.with_sheet_on_many(
            [
                Location::from_position((0.0, 0.0, 0.0)),
                Location::from_position((5.0, 0.0, 0.0)),
            ],
            params,
            Mode::Add,
            |sh| {
                sh.add(Face::make_rect(4.0, 4.0, &Plane::xy())?)?;
                sh.joints.insert(
                    "pin".to_string(),
                    JointData::rigid("pin", Location::identity()),
                );
                Ok(())
            },
        )
        .unwrap();
        assert!(bp.joints.contains_key("pin0"));
        assert!(bp.joints.contains_key("pin1"));
        assert!((bp.joints["pin1"].relative_location.position.x - 5.0).abs() < 1e-6);
    }
}
