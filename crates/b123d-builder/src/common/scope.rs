//! Explicit, panic-safe scoped builder state (`BuildScope`) replacing Python's
//! `contextvars` + `with` stack machinery.
//!
//! [`BuildScope`] owns three non-empty stacks — workplanes, local locations,
//! and combination modes — together with output and publication placements.
//! Every scoped closure helper ([`BuildScope::with_workplane`],
//! [`BuildScope::with_locations`], [`BuildScope::with_mode`], etc.) pushes onto
//! the corresponding stack behind an RAII [`Drop`] guard so the prior state is
//! guaranteed to be restored on normal return, `?` error propagation, and
//! unwinding panics alike, with zero `unsafe` code and zero thread-local state.

use std::ops::{Deref, DerefMut};

use b123d_core::enums::Mode;
use b123d_core::geometry::{Location, LocationLike, Plane};
use b123d_core::{B123dError, Result};

// ---------------------------------------------------------------------------
// Snapshot for transactional rollback
// ---------------------------------------------------------------------------

/// Saved snapshot of [`BuildScope`] stacks allowing transactional rollback.
#[derive(Clone, Debug)]
pub struct ScopeSnapshot {
    workplane_depth: usize,
    location_depth: usize,
    mode_depth: usize,
}

// ---------------------------------------------------------------------------
// BuildScope
// ---------------------------------------------------------------------------

/// Explicit mutable scope token held by every scoped builder.
///
/// Invariants maintained at all times:
/// - `workplanes` is non-empty (base frame: `[Plane::xy()]`), and every frame
///   in `workplanes` is non-empty.
/// - `locations` is non-empty (base frame: `[Location::identity()]`), and every
///   frame in `locations` is non-empty.
/// - `modes` is non-empty (base entry: `Mode::Add`).
/// - `output_placements` and `publication_locations` are non-empty.
#[derive(Clone, Debug)]
pub struct BuildScope {
    workplanes: Vec<Vec<Plane>>,
    locations: Vec<Vec<Location>>,
    modes: Vec<Mode>,
    output_placements: Vec<Location>,
    publication_locations: Vec<Location>,
}

impl BuildScope {
    /// Construct a fresh default [`BuildScope`] rooted on `Plane::xy()`,
    /// identity location, and [`Mode::Add`].
    pub fn new() -> Self {
        Self::with_output_placements(vec![Location::identity()])
    }

    /// Construct a [`BuildScope`] with explicit `output_placements`.
    pub fn with_output_placements(output_placements: Vec<Location>) -> Self {
        let output_placements = if output_placements.is_empty() {
            vec![Location::identity()]
        } else {
            output_placements
        };
        Self {
            workplanes: vec![vec![Plane::xy()]],
            locations: vec![vec![Location::identity()]],
            modes: vec![Mode::Add],
            output_placements,
            publication_locations: vec![Location::identity()],
        }
    }

    /// Construct a child [`BuildScope`] inheriting `publication_locations` from
    /// an enclosing scope while starting its own local workplane, location, and
    /// mode stacks fresh (matching upstream `Builder.__enter__` isolation).
    pub fn child_for_publication(
        publication_locations: Vec<Location>,
        output_placements: Vec<Location>,
    ) -> Self {
        let mut scope = Self::with_output_placements(output_placements);
        scope.publication_locations = if publication_locations.is_empty() {
            vec![Location::identity()]
        } else {
            publication_locations
        };
        scope
    }

    // -----------------------------------------------------------------------
    // Read-only stack & placement queries
    // -----------------------------------------------------------------------

    /// Currently active workplanes (always non-empty).
    #[inline]
    pub fn active_workplanes(&self) -> &[Plane] {
        self.workplanes
            .last()
            .map(Vec::as_slice)
            .expect("BuildScope::workplanes invariant: stack is never empty")
    }

    /// Primary active workplane (first entry of [`Self::active_workplanes`]).
    #[inline]
    pub fn current_workplane(&self) -> Plane {
        self.active_workplanes()[0]
    }

    /// Currently active local construction locations (always non-empty).
    #[inline]
    pub fn active_locations(&self) -> &[Location] {
        self.locations
            .last()
            .map(Vec::as_slice)
            .expect("BuildScope::locations invariant: stack is never empty")
    }

    /// Currently active combination [`Mode`].
    #[inline]
    pub fn current_mode(&self) -> Mode {
        *self
            .modes
            .last()
            .expect("BuildScope::modes invariant: stack is never empty")
    }

    /// Output placements configured on this builder.
    #[inline]
    pub fn output_placements(&self) -> &[Location] {
        &self.output_placements
    }

    /// Replace output placements (returns error if `placements` is empty).
    pub fn set_output_placements(&mut self, placements: Vec<Location>) -> Result<()> {
        if placements.is_empty() {
            return Err(B123dError::builder_state(
                "BuildScope.output_placements cannot be empty",
            ));
        }
        self.output_placements = placements;
        Ok(())
    }

    /// Publication locations captured from an enclosing scope.
    #[inline]
    pub fn publication_locations(&self) -> &[Location] {
        &self.publication_locations
    }

    /// Replace publication locations (returns error if `locations` is empty).
    pub fn set_publication_locations(&mut self, locations: Vec<Location>) -> Result<()> {
        if locations.is_empty() {
            return Err(B123dError::builder_state(
                "BuildScope.publication_locations cannot be empty",
            ));
        }
        self.publication_locations = locations;
        Ok(())
    }

    /// Cartesian product `publication * output` used when placing and
    /// publishing a builder's completed product (mirrors upstream
    /// `_PublicationService.placements`).
    pub fn placements(&self) -> Vec<Location> {
        let mut out =
            Vec::with_capacity(self.publication_locations.len() * self.output_placements.len());
        for &pub_loc in &self.publication_locations {
            for &out_loc in &self.output_placements {
                out.push(pub_loc * out_loc);
            }
        }
        out
    }

    /// Effective construction locations combining active workplanes with active
    /// local locations (`workplane.location() * local_location`).
    ///
    /// When the active workplane stack is the default `[Plane::xy()]`, this
    /// equals [`Self::active_locations`].
    pub fn effective_locations(&self) -> Vec<Location> {
        let wps = self.active_workplanes();
        let locs = self.active_locations();
        let mut out = Vec::with_capacity(wps.len() * locs.len());
        for wp in wps {
            let wp_loc = wp.location();
            for &loc in locs {
                out.push(wp_loc * loc);
            }
        }
        out
    }

    /// Current depth of the workplane stack (`>= 1`).
    #[inline]
    pub fn workplane_depth(&self) -> usize {
        self.workplanes.len()
    }

    /// Current depth of the location stack (`>= 1`).
    #[inline]
    pub fn location_depth(&self) -> usize {
        self.locations.len()
    }

    /// Current depth of the mode stack (`>= 1`).
    #[inline]
    pub fn mode_depth(&self) -> usize {
        self.modes.len()
    }

    // -----------------------------------------------------------------------
    // Low-level push / pop & transactional snapshot/rollback
    // -----------------------------------------------------------------------

    /// Capture the current stack depths so a caller can later [`Self::rollback`].
    #[inline]
    pub fn checkpoint(&self) -> ScopeSnapshot {
        ScopeSnapshot {
            workplane_depth: self.workplanes.len(),
            location_depth: self.locations.len(),
            mode_depth: self.modes.len(),
        }
    }

    /// Truncate all stacks back to `snapshot` (never below depth 1).
    pub fn rollback(&mut self, snapshot: ScopeSnapshot) {
        self.workplanes.truncate(snapshot.workplane_depth.max(1));
        self.locations.truncate(snapshot.location_depth.max(1));
        self.modes.truncate(snapshot.mode_depth.max(1));
    }

    /// Push a single workplane onto the stack.
    #[inline]
    pub fn push_workplane(&mut self, plane: Plane) {
        self.workplanes.push(vec![plane]);
    }

    /// Push one or more workplanes onto the stack (empty slice falls back to
    /// current workplanes so the non-empty invariant is preserved).
    pub fn push_workplanes(&mut self, planes: Vec<Plane>) {
        if planes.is_empty() {
            let current = self.active_workplanes().to_vec();
            self.workplanes.push(current);
        } else {
            self.workplanes.push(planes);
        }
    }

    /// Pop the top workplane frame, preserving the base `[Plane::xy()]` frame.
    pub fn pop_workplanes(&mut self) -> Option<Vec<Plane>> {
        if self.workplanes.len() > 1 {
            self.workplanes.pop()
        } else {
            None
        }
    }

    /// Compose `local_locations` with the currently active locations
    /// (`outer * inner`, matching upstream `Locations._move_to_existing`) and
    /// push the resulting frame onto the location stack.
    pub fn push_locations(&mut self, local_locations: Vec<Location>) {
        if local_locations.is_empty() {
            let current = self.active_locations().to_vec();
            self.locations.push(current);
            return;
        }
        let outer = self.active_locations();
        let mut composed = Vec::with_capacity(outer.len() * local_locations.len());
        for &group_center in outer {
            for &local in &local_locations {
                composed.push(group_center * local);
            }
        }
        self.locations.push(composed);
    }

    /// Push `locations` onto the location stack directly without composing with
    /// enclosing locations (used for isolated sub-scopes).
    pub fn push_absolute_locations(&mut self, locations: Vec<Location>) {
        if locations.is_empty() {
            self.locations.push(vec![Location::identity()]);
        } else {
            self.locations.push(locations);
        }
    }

    /// Pop the top location frame, preserving the base identity frame.
    pub fn pop_locations(&mut self) -> Option<Vec<Location>> {
        if self.locations.len() > 1 {
            self.locations.pop()
        } else {
            None
        }
    }

    /// Push a [`Mode`] onto the mode stack.
    #[inline]
    pub fn push_mode(&mut self, mode: Mode) {
        self.modes.push(mode);
    }

    /// Pop the top [`Mode`], preserving the base mode.
    pub fn pop_mode(&mut self) -> Option<Mode> {
        if self.modes.len() > 1 {
            self.modes.pop()
        } else {
            None
        }
    }

    // -----------------------------------------------------------------------
    // Panic-safe RAII closure scopes directly on BuildScope
    // -----------------------------------------------------------------------

    /// Execute `f` with `plane` active on the workplane stack, restoring the
    /// prior workplane on return, error, or panic.
    pub fn with_workplane<R>(&mut self, plane: Plane, f: impl FnOnce(&mut Self) -> R) -> R {
        self.push_workplane(plane);
        let mut guard = ScopeStackGuard::new(self, StackKind::Workplane);
        f(&mut guard)
    }

    /// Execute `f` with `planes` active on the workplane stack, restoring the
    /// prior workplanes on return, error, or panic.
    pub fn with_workplanes<R>(&mut self, planes: Vec<Plane>, f: impl FnOnce(&mut Self) -> R) -> R {
        self.push_workplanes(planes);
        let mut guard = ScopeStackGuard::new(self, StackKind::Workplane);
        f(&mut guard)
    }

    /// Execute `f` with `locations` composed onto the active location stack,
    /// restoring the prior locations on return, error, or panic.
    pub fn with_locations<R>(
        &mut self,
        locations: Vec<Location>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.push_locations(locations);
        let mut guard = ScopeStackGuard::new(self, StackKind::Location);
        f(&mut guard)
    }

    /// Execute `f` with a single `location` composed onto the active location
    /// stack, restoring the prior locations on return, error, or panic.
    pub fn with_location<R>(
        &mut self,
        location: impl LocationLike,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_locations(vec![location.to_location()], f)
    }

    /// Execute `f` with `locations` pushed directly (not composed with outer
    /// locations), restoring the prior locations on return, error, or panic.
    pub fn with_absolute_locations<R>(
        &mut self,
        locations: Vec<Location>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.push_absolute_locations(locations);
        let mut guard = ScopeStackGuard::new(self, StackKind::Location);
        f(&mut guard)
    }

    /// Execute `f` with `mode` active on the mode stack, restoring the prior
    /// mode on return, error, or panic.
    pub fn with_mode<R>(&mut self, mode: Mode, f: impl FnOnce(&mut Self) -> R) -> R {
        self.push_mode(mode);
        let mut guard = ScopeStackGuard::new(self, StackKind::Mode);
        f(&mut guard)
    }

    /// Enter a workplane scope and return an RAII guard that pops on [`Drop`].
    #[must_use]
    pub fn enter_workplane(&mut self, plane: Plane) -> ScopeGuard<'_, Self> {
        self.push_workplane(plane);
        ScopeGuard {
            target: self,
            kind: StackKind::Workplane,
        }
    }

    /// Enter a locations scope and return an RAII guard that pops on [`Drop`].
    #[must_use]
    pub fn enter_locations(&mut self, locations: Vec<Location>) -> ScopeGuard<'_, Self> {
        self.push_locations(locations);
        ScopeGuard {
            target: self,
            kind: StackKind::Location,
        }
    }

    /// Enter a mode scope and return an RAII guard that pops on [`Drop`].
    #[must_use]
    pub fn enter_mode(&mut self, mode: Mode) -> ScopeGuard<'_, Self> {
        self.push_mode(mode);
        ScopeGuard {
            target: self,
            kind: StackKind::Mode,
        }
    }
}

impl Default for BuildScope {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Generic RAII Scope Guard (reused by `BuildScope` and `Builder`)
// ---------------------------------------------------------------------------

/// Trait for types that own a [`BuildScope`], enabling shared RAII rollback
/// guards across [`BuildScope`] and every [`crate::common::Builder`].
pub trait HasBuildScope {
    /// Borrow the underlying [`BuildScope`].
    fn scope(&self) -> &BuildScope;
    /// Mutably borrow the underlying [`BuildScope`].
    fn scope_mut(&mut self) -> &mut BuildScope;
}

impl HasBuildScope for BuildScope {
    #[inline]
    fn scope(&self) -> &BuildScope {
        self
    }

    #[inline]
    fn scope_mut(&mut self) -> &mut BuildScope {
        self
    }
}

/// Which stack of [`BuildScope`] a [`ScopeGuard`] pops upon drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackKind {
    Workplane,
    Location,
    Mode,
}

/// Panic-safe RAII scope guard that dereferences to `T` and pops the pushed
/// frame from `T::scope_mut()` on [`Drop`].
pub struct ScopeGuard<'a, T: HasBuildScope + ?Sized> {
    target: &'a mut T,
    kind: StackKind,
}

impl<'a, T: HasBuildScope + ?Sized> ScopeGuard<'a, T> {
    /// Wrap `target` so `kind` is popped when this guard drops.
    #[inline]
    pub fn new(target: &'a mut T, kind: StackKind) -> Self {
        Self { target, kind }
    }
}

impl<T: HasBuildScope + ?Sized> Deref for ScopeGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.target
    }
}

impl<T: HasBuildScope + ?Sized> DerefMut for ScopeGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.target
    }
}

impl<T: HasBuildScope + ?Sized> Drop for ScopeGuard<'_, T> {
    fn drop(&mut self) {
        let scope = self.target.scope_mut();
        match self.kind {
            StackKind::Workplane => {
                scope.pop_workplanes();
            }
            StackKind::Location => {
                scope.pop_locations();
            }
            StackKind::Mode => {
                scope.pop_mode();
            }
        }
    }
}

type ScopeStackGuard<'a> = ScopeGuard<'a, BuildScope>;

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Vector;

    #[test]
    fn scope_stacks_compose_and_restore_on_return_and_panic() {
        let mut scope = BuildScope::new();
        assert_eq!(scope.workplane_depth(), 1);
        assert_eq!(scope.location_depth(), 1);
        assert_eq!(scope.mode_depth(), 1);
        assert_eq!(scope.current_mode(), Mode::Add);

        scope.with_workplane(Plane::xz(), |s| {
            assert_eq!(s.workplane_depth(), 2);
            assert_eq!(s.current_workplane(), Plane::xz());

            s.with_locations(
                vec![
                    Location::from_position((10.0, 0.0, 0.0)),
                    Location::from_position((20.0, 0.0, 0.0)),
                ],
                |s| {
                    assert_eq!(s.location_depth(), 2);
                    assert_eq!(s.active_locations().len(), 2);

                    s.with_locations(
                        vec![
                            Location::from_position((0.0, 1.0, 0.0)),
                            Location::from_position((0.0, 2.0, 0.0)),
                        ],
                        |s| {
                            assert_eq!(s.location_depth(), 3);
                            // Cartesian composition: 2 x 2 = 4 locations.
                            assert_eq!(s.active_locations().len(), 4);
                            assert_eq!(s.effective_locations().len(), 4);
                        },
                    );
                    assert_eq!(s.location_depth(), 2);
                },
            );
            assert_eq!(s.location_depth(), 1);
        });

        assert_eq!(scope.workplane_depth(), 1);
        assert_eq!(scope.current_workplane(), Plane::xy());

        // Panic safety: RAII guard restores stacks on unwind.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            scope.with_mode(Mode::Subtract, |s| {
                s.with_location(Location::from_position(Vector::new(1.0, 2.0, 3.0)), |s| {
                    assert_eq!(s.current_mode(), Mode::Subtract);
                    assert_eq!(s.location_depth(), 2);
                    panic!("simulated unwind");
                });
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(scope.current_mode(), Mode::Add);
        assert_eq!(scope.mode_depth(), 1);
        assert_eq!(scope.location_depth(), 1);
    }

    #[test]
    fn scope_checkpoint_rollback_and_placements() {
        let mut scope = BuildScope::child_for_publication(
            vec![
                Location::from_position((1.0, 0.0, 0.0)),
                Location::from_position((2.0, 0.0, 0.0)),
            ],
            vec![
                Location::from_position((0.0, 5.0, 0.0)),
                Location::from_position((0.0, 6.0, 0.0)),
            ],
        );
        assert_eq!(scope.placements().len(), 4);

        let snap = scope.checkpoint();
        scope.push_workplane(Plane::yz());
        scope.push_mode(Mode::Intersect);
        assert_eq!(scope.workplane_depth(), 2);
        assert_eq!(scope.current_mode(), Mode::Intersect);

        scope.rollback(snap);
        assert_eq!(scope.workplane_depth(), 1);
        assert_eq!(scope.current_mode(), Mode::Add);
    }
}
