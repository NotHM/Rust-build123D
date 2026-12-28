//! Ergonomic inherent API for [`BuildSketch`] (2D planar sketch builder).
//!
//! The canonical [`BuildSketch`] struct (including [`BuildSketch::new`] and
//! [`BuildSketch::with_placements`]) lives in [`crate::common::types`], and
//! its [`crate::common::HasBuildScope`], [`Builder`], and [`crate::common::GenericOpTarget`] implementations
//! live in [`crate::common::builder`]. This module layers the high-level
//! upstream-compatible sketch-building API and nested [`BuildLine`] combinator
//! directly onto [`BuildSketch`].

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Mode, Select};
use b123d_core::geometry::{Location, Plane};
use b123d_core::Result;
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::{Curve, Edge, Face, ShapeList, Sketch, Vertex, Wire};

use crate::common::builder::{BuildContextExt, Builder};
use crate::common::scope::BuildScope;
use crate::common::types::{normalize_placements, BuildLine, BuildSketch, PlacementLike};

impl BuildSketch {
    // -----------------------------------------------------------------------
    // Placement constructors & scoped entry points
    // -----------------------------------------------------------------------

    /// Create an empty [`BuildSketch`] placed on `plane` with [`Mode::Add`].
    pub fn on(plane: impl PlacementLike) -> Result<Self> {
        Self::on_with_mode(plane, Mode::Add)
    }

    /// Create an empty [`BuildSketch`] placed on `plane` with explicit `mode`.
    pub fn on_with_mode(plane: impl PlacementLike, mode: Mode) -> Result<Self> {
        Ok(Self::with_placements(
            vec![plane.to_placement_location()?],
            mode,
        ))
    }

    /// Create an empty [`BuildSketch`] placed across multiple `placements`
    /// with explicit `mode`.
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

    /// Execute `f` inside a fresh [`BuildSketch`] on `Plane::xy()` and return
    /// the constructed [`Sketch`].
    pub fn build<F>(f: F) -> Result<Sketch>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        Self::build_on(Plane::xy(), f)
    }

    /// Execute `f` inside a fresh [`BuildSketch`] placed on `plane` and return
    /// the placed [`Sketch`].
    pub fn build_on<F>(plane: impl PlacementLike, f: F) -> Result<Sketch>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        Self::build_on_many([plane], Mode::Add, f)
    }

    /// Execute `f` inside a fresh [`BuildSketch`] across `placements` with
    /// `mode`, returning the placed [`Sketch`].
    pub fn build_on_many<I, P, F>(placements: I, mode: Mode, f: F) -> Result<Sketch>
    where
        I: IntoIterator<Item = P>,
        P: PlacementLike,
        F: FnOnce(&mut Self) -> Result<()>,
    {
        let mut builder = Self::on_many(placements, mode)?;
        f(&mut builder)?;
        builder.into_sketch()
    }

    // -----------------------------------------------------------------------
    // Output & local product accessors
    // -----------------------------------------------------------------------

    /// Return the placed output [`Sketch`] (`sketch_local` transformed to this
    /// builder's output placements and publication locations).
    pub fn sketch(&self) -> Result<Sketch> {
        if self.sketch_local.is_empty() {
            return Ok(Sketch::empty());
        }
        let placed = self.place_output()?;
        Sketch::try_from(placed)
    }

    /// Borrow the local construction [`Sketch`] on `Plane::xy()`.
    #[inline]
    pub fn sketch_local(&self) -> &Sketch {
        &self.sketch_local
    }

    /// Replace the local construction [`Sketch`] and invalidate any cached
    /// placed output.
    #[inline]
    pub fn set_sketch(&mut self, value: Sketch) {
        self.sketch_local = value;
        self.placed_obj = None;
    }

    /// Consume this builder and return its placed output [`Sketch`].
    pub fn into_sketch(mut self) -> Result<Sketch> {
        let placed = self.sketch()?;
        self.placed_obj = Some(placed.clone());
        Ok(placed)
    }

    /// Total surface area of `sketch_local` (`0.0` when empty).
    #[inline]
    pub fn area(&self) -> f64 {
        if self.sketch_local.is_empty() {
            0.0
        } else {
            self.sketch_local.area()
        }
    }

    // -----------------------------------------------------------------------
    // Pending-edge management
    // -----------------------------------------------------------------------

    /// Borrow edges queued for `make_face`, `make_hull`, or `consolidate_edges`.
    #[inline]
    pub fn pending_edges(&self) -> &ShapeList<Edge> {
        &self.pending_edges
    }

    /// Mutably borrow queued pending edges.
    #[inline]
    pub fn pending_edges_mut(&mut self) -> &mut ShapeList<Edge> {
        &mut self.pending_edges
    }

    /// Append `edges` directly to `pending_edges`.
    pub fn add_pending_edges<I>(&mut self, edges: I)
    where
        I: IntoIterator<Item = Edge>,
    {
        self.pending_edges.extend(edges);
    }

    /// Remove and return all queued pending edges.
    pub fn take_pending_edges(&mut self) -> ShapeList<Edge> {
        std::mem::take(&mut self.pending_edges)
    }

    /// Clear all queued pending edges.
    #[inline]
    pub fn clear_pending_edges(&mut self) {
        self.pending_edges.clear();
    }

    /// Unify `pending_edges` into one or more connected [`Wire`]s (mirrors
    /// upstream `BuildSketch.consolidate_edges`).
    pub fn consolidate_edges(&self) -> Result<ShapeList<Wire>> {
        if self.pending_edges.is_empty() {
            return Ok(ShapeList::new());
        }
        Wire::combine_edges(&self.pending_edges, TOLERANCE)
    }

    // -----------------------------------------------------------------------
    // Geometry integration helpers
    // -----------------------------------------------------------------------

    /// Add `shape` (`Face`, `Sketch`, `Edge`, `Wire`, or `Curve`) at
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

    /// Subtract `shape` from `sketch_local` at `effective_locations()`.
    pub fn subtract(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        self.add_with_mode(shape, Mode::Subtract)
    }

    /// Intersect `sketch_local` with `shape` at `effective_locations()`.
    pub fn intersect(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        self.add_with_mode(shape, Mode::Intersect)
    }

    // -----------------------------------------------------------------------
    // Nested builder combinators (panic/error-isolated publication)
    // -----------------------------------------------------------------------

    /// Run a nested [`BuildLine`] inside this sketch. On success, its placed
    /// edges are published into `self.pending_edges` (respecting the sketch's
    /// active locations); on error, `self` is left untouched.
    pub fn with_line<F>(&mut self, f: F) -> Result<Curve>
    where
        F: FnOnce(&mut BuildLine) -> Result<()>,
    {
        self.with_line_on(Location::identity(), Mode::Add, f)
    }

    /// Run a nested [`BuildLine`] with an explicit publication `mode`.
    pub fn with_line_mode<F>(&mut self, mode: Mode, f: F) -> Result<Curve>
    where
        F: FnOnce(&mut BuildLine) -> Result<()>,
    {
        self.with_line_on(Location::identity(), mode, f)
    }

    /// Run a nested [`BuildLine`] with an explicit output `placement` and
    /// publication `mode`.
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
            let edges = placed.edges();
            self.pending_edges.extend(edges);
        }
        Ok(placed)
    }

    /// Run a nested [`BuildSketch`] inheriting this sketch's active locations
    /// as publication locations. On success and when `mode != Mode::Private`,
    /// its placed faces are combined into `self`.
    pub fn with_sketch<F>(&mut self, mode: Mode, f: F) -> Result<Sketch>
    where
        F: FnOnce(&mut BuildSketch) -> Result<()>,
    {
        let pub_locs = self.effective_locations();
        let mut child = BuildSketch::with_placements(vec![Location::identity()], mode);
        child.scope = BuildScope::child_for_publication(pub_locs, vec![Location::identity()]);
        f(&mut child)?;
        let placed = child.into_sketch()?;
        if mode != Mode::Private && !placed.is_empty() {
            self.add_to_context(&[placed.as_shape().clone()], true, true, mode)?;
        }
        Ok(placed)
    }

    // -----------------------------------------------------------------------
    // Topology selectors (delegating to `Builder`)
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Vector;
    use b123d_core::B123dError;
    use b123d_topology::two_d::Mixin2D;

    #[test]
    fn build_sketch_add_subtract_intersect_and_selectors() {
        let mut bs = BuildSketch::new();
        let outer = Face::make_rect(10.0, 10.0, &Plane::xy()).unwrap();
        let inner = Face::make_rect(4.0, 4.0, &Plane::xy()).unwrap();

        bs.add(outer).unwrap();
        assert!((bs.area() - 100.0).abs() < 1e-4);
        assert_eq!(bs.faces(Select::All).unwrap().len(), 1);
        assert_eq!(bs.edges(Select::All).unwrap().len(), 4);
        assert_eq!(bs.wires(Select::All).unwrap().len(), 1);

        bs.subtract(inner).unwrap();
        assert!((bs.area() - 84.0).abs() < 1e-4);

        let clip = Face::make_rect(5.0, 10.0, &Plane::xy())
            .unwrap()
            .as_shape()
            .translated((2.5, 0.0, 0.0))
            .unwrap();
        bs.intersect(clip).unwrap();
        assert!((bs.area() - 42.0).abs() < 1e-3);

        assert!(matches!(
            bs.solids(Select::All),
            Err(B123dError::NotImplemented(_))
        ));
    }

    #[test]
    fn build_sketch_on_plane_places_output_while_keeping_local_xy() {
        let sketch = BuildSketch::build_on(Plane::xz(), |s| {
            let rect = Face::make_rect(6.0, 4.0, &Plane::xy())?;
            s.add(rect)?;
            assert!(s.face(Select::All)?.is_coplanar(&Plane::xy())?);
            Ok(())
        })
        .unwrap();

        let placed_face = &sketch.faces()[0];
        assert!(placed_face.is_coplanar(&Plane::xz()).unwrap());
        assert!((sketch.area() - 24.0).abs() < 1e-4);
    }

    #[test]
    fn build_sketch_with_line_publishes_and_isolates_failures() {
        use b123d_topology::one_d::Mixin1D;

        let mut bs = BuildSketch::new();

        bs.with_line(|l| {
            l.segment((0.0, 0.0, 0.0), (10.0, 0.0, 0.0))?;
            l.segment((10.0, 0.0, 0.0), (10.0, 10.0, 0.0))?;
            Ok(())
        })
        .unwrap();
        assert_eq!(bs.pending_edges().len(), 2);

        let wires = bs.consolidate_edges().unwrap();
        assert_eq!(wires.len(), 1);
        let end = wires[0].end_point().unwrap();
        assert!((end - Vector::new(10.0, 10.0, 0.0)).length() < 1e-6);

        // Private line does not publish to pending_edges.
        bs.with_line_mode(Mode::Private, |l| {
            l.segment((0.0, 0.0, 0.0), (5.0, 5.0, 0.0))?;
            Ok(())
        })
        .unwrap();
        assert_eq!(bs.pending_edges().len(), 2);

        // Failed line does not publish to pending_edges.
        let err = bs.with_line(|l| {
            l.segment((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))?;
            Err(B123dError::builder_state("simulated line failure"))
        });
        assert!(err.is_err());
        assert_eq!(bs.pending_edges().len(), 2);
    }
}
