//! Core topological shape lifecycle, validation, cleaning, compound packing,
//! input traits, and boolean operations for `b123d-topology`.
//!
//! This module ports the foundational architecture of upstream
//! `build123d/topology/shape_core.py`, split into focused submodules:
//!
//! - [`booleans`]: Boolean, section, split, general-fuse, BOP, and plane/axis
//!   intersection operations on [`Shape`].
//! - Wave 2B sibling submodules (`joint_base`, `queries`, `shape_list`,
//!   `transforms`) will be wired here once implemented.

use std::hash::{Hash, Hasher};

use b123d_core::enums::ShapeType;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::common::OcctShape;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset;
use b123d_occt_sys::shape_clean_gordon;
use b123d_occt_sys::topo_ds;

use crate::types::{
    AnyShape, Compound, Curve, Edge, Face, Part, Shape, ShapeHistory, Shell, Sketch, SkipClean,
    Solid, Vertex, Wire,
};

pub mod booleans;
pub mod joint_base;
pub mod queries;
pub mod shape_list;
pub mod transforms;

pub use booleans::{clean_if_enabled, default_bool_opts, BoolOpOptions};

// ---------------------------------------------------------------------------
// Topological identity traits (`PartialEq`, `Eq`, `Hash`)
// ---------------------------------------------------------------------------

impl PartialEq for Shape {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.is_empty() || other.is_empty() {
            self.is_empty() && other.is_empty()
        } else {
            self.is_same(other)
        }
    }
}

impl Eq for Shape {}

impl Hash for Shape {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.is_empty() {
            0u64.hash(state);
        } else {
            self.hash_code().hash(state);
        }
    }
}

macro_rules! impl_wrapper_eq_hash {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl PartialEq for $ty {
                #[inline]
                fn eq(&self, other: &Self) -> bool {
                    self.0 == other.0
                }
            }

            impl Eq for $ty {}

            impl Hash for $ty {
                #[inline]
                fn hash<H: Hasher>(&self, state: &mut H) {
                    self.0.hash(state);
                }
            }
        )+
    };
}

impl_wrapper_eq_hash!(Vertex, Edge, Wire, Face, Shell, Solid, Compound, Curve, Sketch, Part);

impl PartialEq for AnyShape {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_shape() == other.as_shape()
    }
}

impl Eq for AnyShape {}

impl Hash for AnyShape {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_shape().hash(state);
    }
}

// ---------------------------------------------------------------------------
// `ShapeInput` uniform borrowing trait
// ---------------------------------------------------------------------------

/// Uniform borrowing trait implemented by [`Shape`], every typed topological
/// wrapper ([`Vertex`], [`Edge`], [`Wire`], [`Face`], [`Shell`], [`Solid`],
/// [`Compound`], [`Curve`], [`Sketch`], [`Part`]), [`AnyShape`], and
/// references to any of them.
///
/// Allows boolean, splitting, compound-packing, and inspection APIs to accept
/// any shape type directly without requiring callers to unwrap or clone into
/// [`Shape`].
pub trait ShapeInput {
    /// Borrow the underlying [`Shape`].
    fn as_shape(&self) -> &Shape;

    /// Borrow the underlying [`OcctShape`] if non-null, or return
    /// [`B123dError::NullShape`].
    #[inline]
    fn try_as_occt(&self) -> Result<&OcctShape> {
        self.as_shape().try_as_occt()
    }
}

impl<T: ShapeInput + ?Sized> ShapeInput for &T {
    #[inline]
    fn as_shape(&self) -> &Shape {
        (*self).as_shape()
    }
}

impl<T: ShapeInput + ?Sized> ShapeInput for &mut T {
    #[inline]
    fn as_shape(&self) -> &Shape {
        (**self).as_shape()
    }
}

impl ShapeInput for Shape {
    #[inline]
    fn as_shape(&self) -> &Shape {
        self
    }
}

impl AsRef<Shape> for Shape {
    #[inline]
    fn as_ref(&self) -> &Shape {
        self
    }
}

impl AsMut<Shape> for Shape {
    #[inline]
    fn as_mut(&mut self) -> &mut Shape {
        self
    }
}

macro_rules! impl_shape_input_for_wrapper {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl ShapeInput for $ty {
                #[inline]
                fn as_shape(&self) -> &Shape {
                    &self.0
                }
            }
        )+
    };
}

impl_shape_input_for_wrapper!(
    Vertex, Edge, Wire, Face, Shell, Solid, Compound, Curve, Sketch, Part
);

impl ShapeInput for AnyShape {
    #[inline]
    fn as_shape(&self) -> &Shape {
        AnyShape::as_shape(self)
    }
}

// ---------------------------------------------------------------------------
// Compound packing, unpacking, and sub-shape exploration helpers
// ---------------------------------------------------------------------------

/// Extract all unique sub-shapes of `shape` matching `target_type`
/// (deduplicated by `IsSame` in OCCT discovery order).
///
/// Each extracted sub-shape records `shape` in its `topo_path` provenance chain
/// via [`Shape::set_extracted_from`].
pub fn extract_subshapes(shape: &impl ShapeInput, target_type: ShapeType) -> Result<Vec<Shape>> {
    extract_subshapes_avoiding(shape, target_type, ShapeType::Shape)
}

/// Extract all unique sub-shapes of `shape` matching `target_type` while
/// skipping sub-shapes nested inside `avoid_type`.
///
/// Pass [`ShapeType::Shape`] for `avoid_type` to avoid nothing.
pub fn extract_subshapes_avoiding(
    shape: &impl ShapeInput,
    target_type: ShapeType,
    avoid_type: ShapeType,
) -> Result<Vec<Shape>> {
    let src = shape.as_shape();
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let compound = topo_ds::shape_explore(
        src.as_occt(),
        target_type.to_occt_int(),
        avoid_type.to_occt_int(),
    )
    .map_err(B123dError::occt)?;

    let count = topo_ds::compound_nb_children(&compound);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let child = topo_ds::compound_get_child(&compound, idx).map_err(B123dError::occt)?;
        let mut sub = Shape::from_raw(child);
        sub.set_extracted_from(src);
        out.push(sub);
    }
    Ok(out)
}

/// Pack all non-empty shapes from `shapes` into a raw OCCT `TopoDS_Compound`
/// (`UniquePtr<OcctShape>`), suitable for multi-argument `b123d-occt-sys` FFI
/// entry points.
pub fn pack_shapes_to_compound<I, S>(shapes: I) -> Result<UniquePtr<OcctShape>>
where
    I: IntoIterator<Item = S>,
    S: ShapeInput,
{
    let mut compound = topo_ds::shape_make_compound();
    for item in shapes {
        let s = item.as_shape();
        if !s.is_empty() {
            let pinned = compound.as_mut().ok_or(B123dError::NullShape)?;
            topo_ds::compound_add(pinned, s.as_occt()).map_err(B123dError::occt)?;
        }
    }
    Ok(compound)
}

/// Build a `TopoDS_Compound` [`Shape`] containing every non-empty shape in
/// `shapes`.
pub fn make_compound_from_shapes<I, S>(shapes: I) -> Result<Shape>
where
    I: IntoIterator<Item = S>,
    S: ShapeInput,
{
    pack_shapes_to_compound(shapes).map(Shape::from_raw)
}

/// Return the immediate (non-recursive) direct children of `shape`.
///
/// - Empty shapes return an empty `Vec`.
/// - Non-compound shapes return a 1-element `Vec` containing a clone of `shape`.
/// - `Compound` shapes return their immediate `TopoDS_Iterator` children in
///   insertion order.
pub fn compound_direct_children(shape: &impl ShapeInput) -> Result<Vec<Shape>> {
    let src = shape.as_shape();
    if src.is_empty() {
        return Ok(Vec::new());
    }
    if src.shape_type() != ShapeType::Compound {
        return Ok(vec![src.clone()]);
    }
    let count = topo_ds::compound_nb_children(src.as_occt());
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let child = topo_ds::compound_get_child(src.as_occt(), idx).map_err(B123dError::occt)?;
        out.push(Shape::from_raw(child));
    }
    Ok(out)
}

fn unpack_compound_into(src: &Shape, out: &mut Vec<Shape>) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    if src.shape_type() != ShapeType::Compound {
        out.push(src.clone());
        return Ok(());
    }
    let count = topo_ds::compound_nb_children(src.as_occt());
    for idx in 0..count {
        let raw_child =
            topo_ds::compound_get_child(src.as_occt(), idx).map_err(B123dError::occt)?;
        let child = Shape::from_raw(raw_child);
        unpack_compound_into(&child, out)?;
    }
    Ok(())
}

/// Recursively flatten nested `TopoDS_Compound` containers into their
/// top-level non-compound child shapes in insertion order (skipping empty
/// compounds).
///
/// Mirrors upstream `get_top_level_topods_shapes`.
pub fn unpack_compound(shape: &impl ShapeInput) -> Result<Vec<Shape>> {
    let mut out = Vec::new();
    unpack_compound_into(shape.as_shape(), &mut out)?;
    Ok(out)
}

/// Recursively strip redundant single-child `TopoDS_Compound` wrappers around
/// a single inner shape, preserving metadata from `shape`.
///
/// Empty compounds and multi-child compounds are returned unchanged. Mirrors
/// upstream `unwrap_topods_compound(compound, fully=True)`.
pub fn unwrap_compound(mut shape: Shape) -> Result<Shape> {
    while !shape.is_null() && shape.shape_type() == ShapeType::Compound {
        if topo_ds::compound_nb_children(shape.as_occt()) != 1 {
            break;
        }
        let raw_child =
            topo_ds::compound_get_child(shape.as_occt(), 0).map_err(B123dError::occt)?;
        let mut child = Shape::from_raw(raw_child);
        child.with_meta_from(&shape);
        shape = child;
    }
    Ok(shape)
}

// ---------------------------------------------------------------------------
// Core `Shape` lifecycle, validation, cleaning, and sub-shape methods
// ---------------------------------------------------------------------------

impl Shape {
    /// Returns `true` if `BRepCheck_Analyzer` reports no topological or
    /// geometric defects on this shape or its sub-shapes.
    ///
    /// - A null shape returns `false`.
    /// - An empty `TopoDS_Compound` returns `true` (matching upstream
    ///   `Shape.is_valid`).
    pub fn is_valid(&self) -> bool {
        if self.is_null() {
            return false;
        }
        if self.is_empty() {
            return true;
        }
        brep_builder::shape_is_valid(self.as_occt())
    }

    /// Attempt to repair topological or geometric defects via `ShapeFix_Shape`
    /// if [`Self::is_valid`] is `false`.
    ///
    /// Returns a clone unchanged when the shape is empty or already valid.
    pub fn fix(&self) -> Result<Shape> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() || self.is_valid() {
            return Ok(self.clone());
        }
        self.fix_with_tolerance(0.0, 0.0, 0.0)
    }

    /// Run `ShapeFix_Shape` unconditionally with explicit precision and
    /// tolerance bounds (pass `<= 0.0` to keep OCCT defaults).
    pub fn fix_with_tolerance(&self, precision: f64, min_tol: f64, max_tol: f64) -> Result<Shape> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() {
            return Ok(self.clone());
        }
        let fixed =
            fillet_offset::ffi::shape_fix_shape(self.as_occt(), precision, min_tol, max_tol)
                .map_err(B123dError::occt)?;
        let mut out = Shape::from_raw(fixed);
        out.with_meta_from(self);
        Ok(out)
    }

    /// Check whether `cleaned` preserved B-Rep validity and solid volume relative
    /// to `self` (guards against OCCT #1541 where `ShapeUpgrade_UnifySameDomain`
    /// corrupts seam-split periodic faces after a boolean).
    fn clean_preserved_geometry(&self, cleaned: &Shape) -> bool {
        if cleaned.is_null() {
            return false;
        }
        if !self.is_valid() {
            return true;
        }
        if !cleaned.is_valid() {
            return false;
        }
        let solids_before = self.solids().len();
        if solids_before > 0 {
            if cleaned.solids().len() != solids_before {
                return false;
            }
            let vol_before = self.volume();
            let vol_after = cleaned.volume();
            let tol = (vol_before.abs() * 1e-4).max(1e-4);
            if (vol_before - vol_after).abs() > tol {
                return false;
            }
        }
        true
    }

    /// Remove extraneous internal edges and unify contiguous same-domain faces
    /// and edges via `ShapeUpgrade_UnifySameDomain`.
    ///
    /// Respects the thread-local [`SkipClean`] guard: when
    /// [`SkipClean::should_clean`] is `false` (or when `self` is empty),
    /// returns `self.clone()` unchanged without calling OCCT.
    pub fn clean(&self) -> Result<Shape> {
        if self.is_empty() || !SkipClean::should_clean() {
            return Ok(self.clone());
        }
        let unified = shape_clean_gordon::shape_unify_same_domain(self.as_occt(), true, true, true)
            .map_err(B123dError::occt)?;
        if unified.is_null() {
            return Ok(self.clone());
        }
        let mut out = Shape::from_raw(unified);
        if !self.clean_preserved_geometry(&out) {
            return Ok(self.clone());
        }
        out.with_meta_from(self);
        Ok(out)
    }

    /// Clean `self` via `ShapeUpgrade_UnifySameDomain` and return both the
    /// unified shape and its [`ShapeHistory`] modification record.
    ///
    /// Respects [`SkipClean::should_clean`]: when disabled (or when `self` is
    /// empty), returns `(self.clone(), ShapeHistory::empty())` with `before`
    /// set to `[self.clone()]`.
    pub fn clean_with_history(&self) -> Result<(Shape, ShapeHistory)> {
        self.clean_with_options(true, true, true, 0.0, 0.0)
    }

    /// Clean `self` via `ShapeUpgrade_UnifySameDomain` with explicit options
    /// and optional linear/angular tolerances (`<= 0.0` retains OCCT defaults),
    /// returning `(cleaned_shape, history)`.
    ///
    /// Respects [`SkipClean::should_clean`].
    pub fn clean_with_options(
        &self,
        unify_edges: bool,
        unify_faces: bool,
        concat_bsplines: bool,
        linear_tol: f64,
        angular_tol: f64,
    ) -> Result<(Shape, ShapeHistory)> {
        if self.is_empty() || !SkipClean::should_clean() {
            let history = ShapeHistory::empty().with_inputs(
                if self.is_empty() {
                    Vec::new()
                } else {
                    vec![self.clone()]
                },
                Vec::new(),
            );
            return Ok((self.clone(), history));
        }

        let res = shape_clean_gordon::shape_unify_same_domain_with_history(
            self.as_occt(),
            unify_edges,
            unify_faces,
            concat_bsplines,
            linear_tol,
            angular_tol,
        )
        .map_err(B123dError::occt)?;

        if res.shape.is_null() {
            let history = ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new());
            return Ok((self.clone(), history));
        }
        let mut out = Shape::from_raw(res.shape);
        if !self.clean_preserved_geometry(&out) {
            let history = ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new());
            return Ok((self.clone(), history));
        }
        out.with_meta_from(self);
        let history =
            ShapeHistory::from_raw(res.history).with_inputs(vec![self.clone()], Vec::new());
        Ok((out, history))
    }

    /// Extract all unique sub-shapes of `self` matching `target_type`, setting
    /// `topo_path` provenance on each extracted shape.
    #[inline]
    pub fn extract_subshapes(&self, target_type: ShapeType) -> Result<Vec<Shape>> {
        extract_subshapes(self, target_type)
    }

    /// Extract all unique sub-shapes of `self` matching `target_type` while
    /// avoiding sub-shapes nested inside `avoid_type`.
    #[inline]
    pub fn extract_subshapes_avoiding(
        &self,
        target_type: ShapeType,
        avoid_type: ShapeType,
    ) -> Result<Vec<Shape>> {
        extract_subshapes_avoiding(self, target_type, avoid_type)
    }

    /// Recursively flatten nested `TopoDS_Compound` containers into top-level
    /// non-compound shapes in insertion order.
    #[inline]
    pub fn unpack_compound(&self) -> Result<Vec<Shape>> {
        unpack_compound(self)
    }

    /// Strip redundant single-child `TopoDS_Compound` wrappers around a single
    /// inner shape.
    #[inline]
    pub fn unwrap_compound(self) -> Result<Shape> {
        unwrap_compound(self)
    }

    /// Build a `TopoDS_Compound` [`Shape`] containing every non-empty shape in
    /// `shapes`.
    #[inline]
    pub fn make_compound_from_shapes<I, S>(shapes: I) -> Result<Shape>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        make_compound_from_shapes(shapes)
    }
}
