//! Shared scoped-builder architecture for `b123d-builder`.
//!
//! Mirrors upstream `build123d/build_common.py`, decomposed into five clean
//! submodules:
//!
//! - [`types`]: Canonical builder state structs ([`BuildPart`], [`BuildSketch`],
//!   [`BuildLine`], [`BuildSheet`]), [`BuilderTag`], [`OperationKind`],
//!   [`BuilderMeta`], [`PendingSheet`], [`PlacementLike`], and [`LocationInput`].
//! - [`scope`]: Explicit panic-safe [`BuildScope`], [`HasBuildScope`],
//!   [`ScopeGuard`], [`StackKind`], and [`ScopeSnapshot`].
//! - [`builder`]: [`Builder`] trait, [`BuildContextExt`], [`GenericOpTarget`],
//!   [`TargetKind`], and [`BuilderObject`].
//! - [`locations`]: [`LocationList`], [`Locations`], [`GridLocations`],
//!   [`PolarLocations`], and [`HexLocations`].
//! - [`publication`]: [`PublicationService`] for publishing products from nested
//!   builder scopes into enclosing builders.

pub mod builder;
pub mod locations;
pub mod publication;
pub mod scope;
pub mod types;

pub use builder::{
    place_shape_with_scope, place_shapes_at_locations, BuildContextExt, Builder, BuilderObject,
    GenericOpTarget, TargetKind,
};
pub use locations::{GridLocations, HexLocations, LocationList, Locations, PolarLocations};
pub use publication::PublicationService;
pub use scope::{BuildScope, HasBuildScope, ScopeGuard, ScopeSnapshot, StackKind};
pub use types::{
    normalize_placements, validate_object_for_tag, validate_operation_for_tag, BuildLine,
    BuildPart, BuildSheet, BuildSketch, BuilderMeta, BuilderTag, LocationInput, OperationKind,
    PendingSheet, PlacementLike, LINE_APPLIES_TO, PART_APPLIES_TO, SKETCH_APPLIES_TO,
};
