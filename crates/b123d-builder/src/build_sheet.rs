//! Ergonomic inherent API for [`BuildSheet`] (surface-native sheet-metal builder).
//!
//! The canonical [`BuildSheet`] struct (including [`BuildSheet::new`],
//! [`BuildSheet::with_placements`], [`BuildSheet::thickness`],
//! [`BuildSheet::bend_radius`], [`BuildSheet::k_factor`], and
//! [`BuildSheet::sheet_surface`]) lives in [`crate::common::types`], and its
//! [`crate::common::HasBuildScope`], [`Builder`], and [`crate::common::GenericOpTarget`] implementations
//! live in [`crate::common::builder`]. This module layers the high-level
//! sheet-metal builder API, nested [`BuildSketch`] integration, sheet feature
//! selectors (`bends`, `flats`, `fold_lines`, `rims`), [`BuildSheet::to_solid`]
//! thickening, and [`BuildSheet::unfold`] hook directly onto [`BuildSheet`].

use b123d_core::enums::{GeomType, Mode, Select, ShapeType, SheetSurface};
use b123d_core::geometry::{Location, Plane};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::sheet_utils::{face_center_normal, face_geom_type};
use b123d_topology::{
    Edge, Face, Shape, ShapeList, SheetMetalParameters, Shell, Sketch, Solid, UnfoldOutput, Vertex,
    Wire,
};

use crate::common::builder::{BuildContextExt, Builder};
use crate::common::scope::BuildScope;
use crate::common::types::{normalize_placements, BuildSheet, BuildSketch, PlacementLike};
use crate::ops::sheet::{neighbours, SheetOpContext};

impl BuildSheet {
    // -----------------------------------------------------------------------
    // Placement constructors & scoped entry points
    // -----------------------------------------------------------------------

    /// Create an empty [`BuildSheet`] placed on `plane` with `parameters` and
    /// [`Mode::Add`].
    pub fn on(plane: impl PlacementLike, parameters: SheetMetalParameters) -> Result<Self> {
        Self::on_with_mode(plane, parameters, Mode::Add)
    }

    /// Create an empty [`BuildSheet`] placed on `plane` with validated
    /// `parameters` and explicit `mode`.
    pub fn on_with_mode(
        plane: impl PlacementLike,
        parameters: SheetMetalParameters,
        mode: Mode,
    ) -> Result<Self> {
        Self::with_placements(vec![plane.to_placement_location()?], parameters, mode)
    }

    /// Create an empty [`BuildSheet`] placed across multiple `placements` with
    /// validated `parameters` and explicit `mode`.
    pub fn on_many<I, P>(
        placements: I,
        parameters: SheetMetalParameters,
        mode: Mode,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: PlacementLike,
    {
        Self::with_placements(normalize_placements(placements)?, parameters, mode)
    }

    /// Execute `f` inside a fresh [`BuildSheet`] on `Plane::xy()` and return
    /// the constructed reference [`Shell`].
    pub fn build<F>(parameters: SheetMetalParameters, f: F) -> Result<Shell>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        Self::build_on(Plane::xy(), parameters, f)
    }

    /// Execute `f` inside a fresh [`BuildSheet`] placed on `plane` and return
    /// the placed reference [`Shell`].
    pub fn build_on<F>(
        plane: impl PlacementLike,
        parameters: SheetMetalParameters,
        f: F,
    ) -> Result<Shell>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        let mut builder = Self::on(plane, parameters)?;
        f(&mut builder)?;
        builder.into_sheet()
    }

    /// Execute `f` inside a fresh [`BuildSheet`] across `placements` and return
    /// the placed output (`Shell` for a single placement, `Compound` for many).
    pub fn build_placed<I, P, F>(
        placements: I,
        parameters: SheetMetalParameters,
        mode: Mode,
        f: F,
    ) -> Result<Shape>
    where
        I: IntoIterator<Item = P>,
        P: PlacementLike,
        F: FnOnce(&mut Self) -> Result<()>,
    {
        let mut builder = Self::on_many(placements, parameters, mode)?;
        f(&mut builder)?;
        builder.sheet()
    }

    // -----------------------------------------------------------------------
    // Parameter, output & local shell accessors
    // -----------------------------------------------------------------------

    /// Borrow the [`SheetMetalParameters`] governing this sheet.
    #[inline]
    pub fn parameters(&self) -> &SheetMetalParameters {
        &self.sheet_parameters
    }

    /// Return the placed reference sheet output: a [`Shell`] for a single
    /// placement, or a `Compound` holding one [`Shell`] per placement when
    /// multiple placements are configured.
    pub fn sheet(&self) -> Result<Shape> {
        if self.sheet_local.is_empty() {
            return Ok(Shape::from(Shell::null()));
        }
        self.place_output()
    }

    /// Borrow the local reference [`Shell`] operated on by sheet-metal ops.
    #[inline]
    pub fn sheet_local(&self) -> &Shell {
        &self.sheet_local
    }

    /// Replace the local reference [`Shell`] and invalidate any cached placed
    /// output.
    #[inline]
    pub fn set_sheet(&mut self, value: Shell) {
        self.sheet_local = value;
        self.placed_obj = None;
    }

    /// Returns `true` when `sheet_local` has no faces yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sheet_local.is_empty()
    }

    /// Total surface area of `sheet_local` (`0.0` when empty).
    pub fn area(&self) -> Result<f64> {
        if self.sheet_local.is_empty() {
            Ok(0.0)
        } else {
            self.sheet_local.area()
        }
    }

    /// Consume this builder and return its placed single [`Shell`].
    pub fn into_sheet(mut self) -> Result<Shell> {
        if self.sheet_local.is_empty() {
            return Ok(Shell::null());
        }
        let placed = self.sheet()?;
        self.placed_obj = Some(placed.clone());
        if matches!(placed.shape_type(), ShapeType::Shell | ShapeType::Face) {
            Ok(Shell(placed))
        } else {
            Err(B123dError::topology_mismatch(
                "single Shell",
                format!(
                    "{} (use BuildSheet::sheet() for multi-placement output)",
                    placed.shape_type()
                ),
            ))
        }
    }

    // -----------------------------------------------------------------------
    // Geometry integration helpers
    // -----------------------------------------------------------------------

    /// Add `shape` (`Face`, `Sketch`, or `Shell`) to the reference shell at
    /// `effective_locations()` using `current_mode()`.
    pub fn add(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        let mode = self.current_mode();
        self.add_with_mode(shape, mode)
    }

    /// Add `shape` at `effective_locations()` using an explicit `mode`.
    pub fn add_with_mode(&mut self, shape: impl ShapeInput, mode: Mode) -> Result<&mut Self> {
        shape.add_to(self, mode)?;
        Ok(self)
    }

    /// Cut `shape` (`Face`, `Sketch`, or `Solid`) out of the reference shell
    /// at `effective_locations()`.
    pub fn subtract(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        self.add_with_mode(shape, Mode::Subtract)
    }

    /// Replace the reference shell with `shape`.
    pub fn replace(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        self.add_with_mode(shape, Mode::Replace)
    }

    // -----------------------------------------------------------------------
    // Nested `BuildSketch` combinator (sheet blanks & cutouts)
    // -----------------------------------------------------------------------

    /// Run a nested [`BuildSketch`] inside this sheet: use `Mode::Add` to draw
    /// sheet material or `Mode::Subtract` to cut holes/slots in the sheet.
    pub fn with_sketch<F>(&mut self, mode: Mode, f: F) -> Result<Sketch>
    where
        F: FnOnce(&mut BuildSketch) -> Result<()>,
    {
        self.with_sketch_on(Location::identity(), mode, f)
    }

    /// Run a nested [`BuildSketch`] placed on `placement` with explicit `mode`.
    pub fn with_sketch_on<F>(
        &mut self,
        placement: impl PlacementLike,
        mode: Mode,
        f: F,
    ) -> Result<Sketch>
    where
        F: FnOnce(&mut BuildSketch) -> Result<()>,
    {
        let pub_locs = self.effective_locations();
        let out_loc = placement.to_placement_location()?;
        let mut child = BuildSketch::with_placements(vec![out_loc], mode);
        child.scope = BuildScope::child_for_publication(pub_locs, vec![out_loc]);
        f(&mut child)?;
        let placed = child.into_sketch()?;
        if mode != Mode::Private && !placed.is_empty() {
            self.add_to_context(&[placed.as_shape().clone()], false, false, mode)?;
        }
        Ok(placed)
    }

    // -----------------------------------------------------------------------
    // Topology & sheet-specific selectors (`bends`, `flats`, `fold_lines`, `rims`)
    // -----------------------------------------------------------------------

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

    /// Return the cylindrical bend faces of this sheet matching `select`
    /// (mirrors upstream `BuildSheet.bends`).
    pub fn bends(&self, select: Select) -> Result<ShapeList<Face>> {
        let mut out = ShapeList::new();
        for face in self.faces(select)? {
            if face_geom_type(&face)? == GeomType::Cylinder {
                out.push(face);
            }
        }
        Ok(out)
    }

    /// Return the planar flat faces of this sheet matching `select`
    /// (mirrors upstream `BuildSheet.flats`).
    pub fn flats(&self, select: Select) -> Result<ShapeList<Face>> {
        let mut out = ShapeList::new();
        for face in self.faces(select)? {
            if face_geom_type(&face)? == GeomType::Plane {
                out.push(face);
            }
        }
        Ok(out)
    }

    /// Return the straight edges shared by two coplanar flat faces in this
    /// sheet (mirrors upstream `BuildSheet.fold_lines`).
    pub fn fold_lines(&self, select: Select) -> Result<ShapeList<Edge>> {
        if self.sheet_local.is_empty() {
            return Ok(ShapeList::new());
        }
        let mut lines = ShapeList::new();
        for edge in self.sheet_local.edges()? {
            if edge.geom_type()? != GeomType::Line {
                continue;
            }
            let adj = neighbours(&edge, &self.sheet_local, Some(GeomType::Plane))?;
            if adj.len() != 2 {
                continue;
            }
            let (_, n0) = face_center_normal(&adj[0])?;
            let (_, n1) = face_center_normal(&adj[1])?;
            if n0.dot(n1).abs() > 1.0 - 1e-6 {
                lines.push(edge);
            }
        }
        self.filter_sheet_edges(lines, select)
    }

    /// Return the free boundary edges of this sheet's planar faces (mirrors
    /// upstream `BuildSheet.rims`).
    pub fn rims(&self, select: Select) -> Result<ShapeList<Edge>> {
        if self.sheet_local.is_empty() {
            return Ok(ShapeList::new());
        }
        let mut rims = ShapeList::new();
        for edge in self.sheet_local.edges()? {
            let adj = neighbours(&edge, &self.sheet_local, None)?;
            if adj.len() == 1 && face_geom_type(&adj[0])? == GeomType::Plane {
                rims.push(edge);
            }
        }
        self.filter_sheet_edges(rims, select)
    }

    fn filter_sheet_edges(
        &self,
        edges: ShapeList<Edge>,
        select: Select,
    ) -> Result<ShapeList<Edge>> {
        if select == Select::All {
            return Ok(edges);
        }
        let chosen = self.edges(select)?;
        let mut out = ShapeList::new();
        for edge in edges {
            if chosen.iter().any(|cand| edge.is_same(cand)) {
                out.push(edge);
            }
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Solidification (`to_solid`) & unfold hook (`unfold`)
    // -----------------------------------------------------------------------

    /// Thicken the reference shell into a closed [`Solid`] using this sheet's
    /// `thickness` and [`SheetSurface`] convention:
    /// - `SheetSurface::Inside`: offset inward by `-thickness`
    /// - `SheetSurface::Outside`: offset outward by `+thickness`
    /// - `SheetSurface::Mid`: symmetric thicken (`both = true`, `0.5 * thickness`)
    /// - `SheetSurface::Neutral`: offset to `-(1.0 - k_factor) * thickness` and
    ///   thicken by `+thickness`
    pub fn to_solid(&self) -> Result<Solid> {
        if self.sheet_local.is_empty() {
            return Err(B123dError::builder_state(
                "cannot thicken an empty BuildSheet to a Solid",
            ));
        }
        let t = self.thickness();
        match self.sheet_surface() {
            SheetSurface::Inside => self.sheet_local.thicken(-t, false),
            SheetSurface::Outside => self.sheet_local.thicken(t, false),
            SheetSurface::Mid => self.sheet_local.thicken(0.5 * t, true),
            SheetSurface::Neutral => {
                let k = self.k_factor();
                if (k - 0.5).abs() <= 1e-9 {
                    self.sheet_local.thicken(0.5 * t, true)
                } else if k <= 1e-9 {
                    self.sheet_local.thicken(-t, false)
                } else if (1.0 - k).abs() <= 1e-9 {
                    self.sheet_local.thicken(t, false)
                } else {
                    let shifted = self.sheet_local.offset_3d(-(1.0 - k) * t)?;
                    shifted.thicken(t, false)
                }
            }
        }
    }

    /// Thicken the reference shell with an explicit signed `depth` and `both`
    /// symmetry flag.
    pub fn to_solid_with_offset(&self, depth: f64, both: bool) -> Result<Solid> {
        if self.sheet_local.is_empty() {
            return Err(B123dError::builder_state(
                "cannot thicken an empty BuildSheet to a Solid",
            ));
        }
        self.sheet_local.thicken(depth, both)
    }

    /// Unfold the reference shell onto `Plane::xy()` using the sheet-metal
    /// neutral-axis unfolder via [`SheetOpContext::unfold`].
    pub fn unfold(&self) -> Result<UnfoldOutput> {
        if self.sheet_local.is_empty() {
            return Err(B123dError::builder_state(
                "cannot unfold an empty BuildSheet",
            ));
        }
        let ctx = SheetOpContext::from_shell(self.sheet_local.clone(), self.sheet_parameters)?;
        ctx.unfold()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_sheet_parameters_sketch_selectors_and_to_solid() {
        let params = SheetMetalParameters::new(2.0, None, 0.5, SheetSurface::Inside).unwrap();
        let mut sh = BuildSheet::new(params).unwrap();
        assert!((sh.thickness() - 2.0).abs() < 1e-9);
        assert!((sh.bend_radius() - 2.0).abs() < 1e-9);
        assert!((sh.k_factor() - 0.5).abs() < 1e-9);
        assert!(sh.is_empty());

        // Nested BuildSketch adds base material.
        sh.with_sketch(Mode::Add, |s| {
            s.add(Face::make_rect(20.0, 10.0, &Plane::xy())?)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(sh.faces(Select::All).unwrap().len(), 1);
        assert_eq!(sh.flats(Select::All).unwrap().len(), 1);
        assert_eq!(sh.bends(Select::All).unwrap().len(), 0);
        assert_eq!(sh.rims(Select::All).unwrap().len(), 4);
        assert_eq!(sh.fold_lines(Select::All).unwrap().len(), 0);
        assert!((sh.area().unwrap() - 200.0).abs() < 1e-4);

        // Nested BuildSketch with Mode::Subtract cuts a hole.
        sh.with_sketch(Mode::Subtract, |s| {
            s.add(Face::make_rect(4.0, 4.0, &Plane::xy())?)?;
            Ok(())
        })
        .unwrap();
        assert!((sh.area().unwrap() - 184.0).abs() < 1e-3);

        // Thicken to solid yields exact material volume: area * thickness.
        let solid = sh.to_solid().unwrap();
        assert!((solid.volume() - 368.0).abs() < 1e-2);
    }

    #[test]
    fn build_sheet_rejects_edges_and_additive_solids() {
        let params = SheetMetalParameters::from_thickness(1.5).unwrap();
        let mut sh = BuildSheet::new(params).unwrap();

        let edge = Edge::make_line((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)).unwrap();
        assert!(sh.add(edge).is_err());

        let cutter = Solid::make_box(2.0, 2.0, 2.0).unwrap();
        assert!(sh.add(cutter).is_err());

        assert!(sh.to_solid().is_err());
        assert!(sh.unfold().is_err());
    }

    #[test]
    fn build_sheet_on_plane_and_unfold_flat_blank() {
        let params = SheetMetalParameters::new(1.0, Some(2.0), 0.4, SheetSurface::Mid).unwrap();
        let sh = BuildSheet::on(Plane::xy().offset(10.0), params).unwrap();
        let mut sh = sh;
        sh.add(Face::make_rect(12.0, 8.0, &Plane::xy()).unwrap())
            .unwrap();

        let placed = sh.sheet().unwrap();
        assert!(matches!(
            placed.shape_type(),
            ShapeType::Shell | ShapeType::Face
        ));
        let bb = placed.bounding_box().unwrap();
        assert!((bb.min().z - 10.0).abs() < 1e-5);

        let solid = sh.to_solid().unwrap();
        assert!((solid.volume() - 96.0).abs() < 1e-2);

        let unfolded = sh.unfold().unwrap();
        assert!((unfolded.flat.area().unwrap() - 96.0).abs() < 1e-2);
    }
}
