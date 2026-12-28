//! Ergonomic inherent API for [`BuildLine`] (1D curve / wireframe builder).
//!
//! The canonical [`BuildLine`] struct (including [`BuildLine::new`] and
//! [`BuildLine::with_placement`]) lives in [`crate::common::types`], and its
//! [`crate::common::HasBuildScope`], [`Builder`], and [`crate::common::GenericOpTarget`] implementations
//! live in [`crate::common::builder`]. This module layers the high-level
//! upstream-compatible curve-building API directly onto [`BuildLine`].

use b123d_core::enums::{Mode, PositionMode, Select};
use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::Result;
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::{Curve, Edge, ShapeList, Vertex, Wire};

use crate::common::builder::{BuildContextExt, Builder};
use crate::common::types::{BuildLine, PlacementLike};

impl BuildLine {
    // -----------------------------------------------------------------------
    // Placement constructors & scoped entry points
    // -----------------------------------------------------------------------

    /// Create an empty [`BuildLine`] targeting a single output `placement`
    /// with [`Mode::Add`].
    pub fn on(placement: impl PlacementLike) -> Result<Self> {
        Self::on_with_mode(placement, Mode::Add)
    }

    /// Create an empty [`BuildLine`] targeting a single output `placement`
    /// with an explicit publication `mode`.
    pub fn on_with_mode(placement: impl PlacementLike, mode: Mode) -> Result<Self> {
        Ok(Self::with_placement(
            placement.to_placement_location()?,
            mode,
        ))
    }

    /// Execute `f` inside a fresh [`BuildLine`] on `Plane::xy()` and return
    /// the constructed [`Curve`].
    pub fn build<F>(f: F) -> Result<Curve>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        Self::build_on(Plane::xy(), f)
    }

    /// Execute `f` inside a fresh [`BuildLine`] targeting `placement` and
    /// return the placed [`Curve`].
    pub fn build_on<F>(placement: impl PlacementLike, f: F) -> Result<Curve>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        Self::build_with_mode(placement, Mode::Add, f)
    }

    /// Execute `f` inside a fresh [`BuildLine`] targeting `placement` and
    /// `mode`, returning the placed [`Curve`].
    pub fn build_with_mode<F>(placement: impl PlacementLike, mode: Mode, f: F) -> Result<Curve>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        let mut builder = Self::on_with_mode(placement, mode)?;
        f(&mut builder)?;
        builder.into_line()
    }

    // -----------------------------------------------------------------------
    // Output & local product accessors
    // -----------------------------------------------------------------------

    /// Return the placed output [`Curve`] (`line_local` transformed to this
    /// builder's output placement and publication locations).
    pub fn line(&self) -> Result<Curve> {
        if self.line_local.is_empty() {
            return Ok(Curve::empty());
        }
        let placed = self.place_output()?;
        Curve::try_from(placed)
    }

    /// Borrow the local construction [`Curve`] on `Plane::xy()`.
    #[inline]
    pub fn line_local(&self) -> &Curve {
        &self.line_local
    }

    /// Replace the local construction [`Curve`] and invalidate any cached
    /// placed output.
    #[inline]
    pub fn set_line(&mut self, value: Curve) {
        self.line_local = value;
        self.placed_obj = None;
    }

    /// Consume this builder and return its placed output [`Curve`].
    pub fn into_line(mut self) -> Result<Curve> {
        let placed = self.line()?;
        self.placed_obj = Some(placed.clone());
        Ok(placed)
    }

    // -----------------------------------------------------------------------
    // Geometry integration helpers
    // -----------------------------------------------------------------------

    /// Add `shape` (`Edge`, `Wire`, or `Curve`) at `effective_locations()`
    /// using `current_mode()`.
    pub fn add(&mut self, shape: impl ShapeInput) -> Result<&mut Self> {
        let mode = self.current_mode();
        self.add_with_mode(shape, mode)
    }

    /// Add `shape` (`Edge`, `Wire`, or `Curve`) at `effective_locations()`
    /// using an explicit combination `mode`.
    pub fn add_with_mode(&mut self, shape: impl ShapeInput, mode: Mode) -> Result<&mut Self> {
        shape.add_to(self, mode)?;
        Ok(self)
    }

    /// Add all items from `shapes` into this line builder using `mode`.
    pub fn add_all<I, S>(&mut self, shapes: I, mode: Mode) -> Result<&mut Self>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        for shape in shapes {
            self.add_with_mode(shape, mode)?;
        }
        Ok(self)
    }

    /// Construct and add a straight line segment from `start` to `end` in the
    /// active scope's locations and mode, returning the local [`Edge`].
    pub fn segment(&mut self, start: impl VectorLike, end: impl VectorLike) -> Result<Edge> {
        let edge = Edge::make_line(start, end)?;
        let mode = self.current_mode();
        edge.add_to(self, mode)?;
        Ok(edge)
    }

    /// Return the edges currently held in `line_local` for handoff as pending
    /// edges to an enclosing [`crate::BuildSketch`] or [`crate::BuildPart`].
    ///
    /// Upstream `BuildLine` carries no separate pending list; when a line
    /// builder completes inside a sketch or part, its edges become the
    /// parent's pending edges.
    pub fn pending_edges(&self) -> ShapeList<Edge> {
        if self.line_local.is_empty() {
            ShapeList::new()
        } else {
            self.line_local.edges()
        }
    }

    // -----------------------------------------------------------------------
    // Topology selectors & curve-end queries
    // -----------------------------------------------------------------------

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

    /// Return the most recently added edge (`Select::Last`), falling back to
    /// the last edge of `Select::All`, or `None` when empty.
    pub fn last_edge(&self) -> Result<Option<Edge>> {
        if self.line_local.is_empty() {
            return Ok(None);
        }
        let last = self.edges(Select::Last)?;
        if let Some(edge) = last.iter().last() {
            return Ok(Some(edge.clone()));
        }
        let all = self.edges(Select::All)?;
        Ok(all.iter().last().cloned())
    }

    /// Return the end point of [`Self::last_edge`], or `None` if this line is
    /// empty.
    pub fn last_point(&self) -> Result<Option<Vector>> {
        match self.last_edge()? {
            Some(edge) => Ok(Some(edge.end_point()?)),
            None => Ok(None),
        }
    }

    /// Return the unit tangent vector at the end (`t = 1.0`,
    /// `PositionMode::Length`) of [`Self::last_edge`], or `None` if this line
    /// is empty.
    pub fn tangent_at_end(&self) -> Result<Option<Vector>> {
        match self.last_edge()? {
            Some(edge) => Ok(Some(edge.tangent_at(1.0, PositionMode::Length)?)),
            None => Ok(None),
        }
    }

    /// Total arc length across all edges in `line_local` (`0.0` when empty).
    pub fn length(&self) -> f64 {
        if self.line_local.is_empty() {
            return 0.0;
        }
        self.line_local
            .edges()
            .iter()
            .filter_map(|e| e.length().ok())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Location;
    use b123d_core::B123dError;

    #[test]
    fn build_line_segments_selectors_and_end_queries() {
        let mut bl = BuildLine::new();
        assert!(bl.last_point().unwrap().is_none());
        assert!(bl.tangent_at_end().unwrap().is_none());
        assert!(bl.pending_edges().is_empty());
        assert_eq!(bl.length(), 0.0);

        bl.segment((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)).unwrap();
        let e2 = bl.segment((3.0, 0.0, 0.0), (3.0, 4.0, 0.0)).unwrap();

        assert_eq!(bl.edges(Select::All).unwrap().len(), 2);
        assert_eq!(bl.edges(Select::Last).unwrap().len(), 1);
        assert_eq!(bl.vertices(Select::All).unwrap().len(), 3);
        assert_eq!(bl.wires(Select::All).unwrap().len(), 1);
        assert_eq!(bl.pending_edges().len(), 2);
        assert!((bl.length() - 7.0).abs() < 1e-6);

        let end = bl.last_point().unwrap().unwrap();
        assert!((end - Vector::new(3.0, 4.0, 0.0)).length() < 1e-6);

        let tan = bl.tangent_at_end().unwrap().unwrap();
        assert!((tan - Vector::new(0.0, 1.0, 0.0)).length() < 1e-6);

        // Private mode does not add to line_local.
        bl.add_with_mode(e2, Mode::Private).unwrap();
        assert_eq!(bl.edges(Select::All).unwrap().len(), 2);

        // Unsupported 2D/3D selectors still report NotImplemented.
        assert!(matches!(
            bl.faces(Select::All),
            Err(B123dError::NotImplemented(_))
        ));
        assert!(matches!(
            bl.solids(Select::All),
            Err(B123dError::NotImplemented(_))
        ));
    }

    #[test]
    fn build_line_on_plane_places_output_without_moving_local() {
        let mut captured_local_end = Vector::new(0.0, 0.0, 0.0);
        let placed = BuildLine::build_on(Plane::yz(), |l| {
            l.segment((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))?;
            captured_local_end = l.last_point()?.unwrap();
            Ok(())
        })
        .unwrap();

        // Local construction stays on Plane::xy() along +X.
        assert!((captured_local_end - Vector::new(2.0, 0.0, 0.0)).length() < 1e-6);

        // Placed output on Plane::yz() maps local +X to world +Y.
        let placed_edges = placed.edges();
        assert_eq!(placed_edges.len(), 1);
        let placed_end = placed_edges[0].end_point().unwrap();
        assert!((placed_end - Vector::new(0.0, 2.0, 0.0)).length() < 1e-6);
    }

    #[test]
    fn build_line_with_locations_replicates_edges() {
        let curve = BuildLine::build(|l| {
            l.with_locations(
                vec![
                    Location::from_position((-5.0, 0.0, 0.0)),
                    Location::from_position((5.0, 0.0, 0.0)),
                ],
                |l| {
                    l.segment((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))?;
                    Ok(())
                },
            )
        })
        .unwrap();

        let edges = curve.edges();
        assert_eq!(edges.len(), 2);
        let mut starts: Vec<f64> = edges.iter().map(|e| e.start_point().unwrap().x).collect();
        starts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((starts[0] - (-5.0)).abs() < 1e-6);
        assert!((starts[1] - 5.0).abs() < 1e-6);
    }
}
