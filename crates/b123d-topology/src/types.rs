//! Canonical shared B-Rep topology data structures for `b123d-topology`.
//!
//! This module is the single source of truth for all shared topology types
//! across `b123d-topology` (and downstream crates `b123d-builder`, `b123d-io`,
//! `b123d-viz`, and `build123d`):
//!
//! - [`Shape`]: Core owned handle wrapping `cxx::UniquePtr<OcctShape>` together
//!   with build123d metadata (`label`, `color`, `material`, `joints`,
//!   `children`, `for_construction`, `topo_path`).
//! - Typed topological newtypes around [`Shape`]: [`Vertex`], [`Edge`],
//!   [`Wire`], [`Face`], [`Shell`], [`Solid`], [`Compound`], [`Curve`],
//!   [`Sketch`], and [`Part`].
//! - [`AnyShape`]: Exhaustive enum over the seven primary OCCT topology kinds.
//! - [`ShapeList<T>`] and [`GroupBy<K, T>`]: Collection and grouping wrappers.
//! - [`ShapeHistory`]: Safe wrapper around `cxx::UniquePtr<OcctBRepHistory>`.
//! - [`JointKind`] and [`JointData`]: Assembly joint metadata stored on shapes.
//! - [`SkipClean`]: Thread-local RAII guard for upstream `SkipClean`.
//! - [`DrawingViewOutput`]: Hidden-line-removal output (`visible`, `hidden`).
//! - Sheet-metal data types shared between `two_d` and `sheet_utils`:
//!   [`SheetMetalParameters`], [`FaceId`], [`FaceMap<T>`], [`UnfoldedFace`],
//!   and [`UnfoldOutput`].
//!
//! ## Equality & Operator Trait Boundaries
//!
//! [`Shape`] intentionally implements `Clone`, `Debug`, `Default`, and `Send`
//! (inheriting `!Sync` from [`OcctShape`]), leaving topological `PartialEq`,
//! `Eq`, `Hash`, and algebraic operators (`+`, `-`, `&`, `*`) to `shape_core`
//! so sibling modules never collide on duplicate trait implementations.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::pin::Pin;

use b123d_core::enums::{ShapeOrientation, ShapeType, SheetSurface};
use b123d_core::geometry::{Color, Location};
use b123d_core::materials::FinishedMaterial;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common::{self, OcctBRepHistory, OcctShape};
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::topo_ds;

/// Row-major 4×4 identity matrix used to strip `TopLoc_Location` in [`FaceMap::key`].
const IDENTITY_4X4: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0, //
];

// ---------------------------------------------------------------------------
// Joint metadata
// ---------------------------------------------------------------------------

/// Kinematic classification of an assembly joint bound to a [`Shape`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum JointKind {
    /// Fixes two components rigidly to one another.
    #[default]
    Rigid,
    /// Rotation around a single axis (hinge).
    Revolute,
    /// Translation along a single axis (slider).
    Linear,
    /// Combined rotation around and translation along a single axis.
    Cylindrical,
    /// Three-axis spherical gimbal rotation.
    Ball,
}

/// Metadata for a joint bound to a [`Shape`] (`Solid` or `Compound`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JointData {
    /// User-assigned joint label (keyed in `Shape::joints`).
    pub label: String,
    /// Joint coordinate frame relative to the owning shape's frame.
    pub relative_location: Location,
    /// Optional `(min, max)` angular travel limits in degrees.
    pub angle_range: Option<(f64, f64)>,
    /// Optional `(min, max)` linear travel limits in model units.
    pub linear_range: Option<(f64, f64)>,
    /// Kinematic joint kind.
    pub kind: JointKind,
    /// Optional OCCT `shape_hash_code` identifying the bound parent shape.
    pub parent_key: Option<u64>,
}

impl JointData {
    /// Construct a [`JointKind::Rigid`] joint at `relative_location`.
    pub fn rigid(label: impl Into<String>, relative_location: Location) -> Self {
        Self {
            label: label.into(),
            relative_location,
            angle_range: None,
            linear_range: None,
            kind: JointKind::Rigid,
            parent_key: None,
        }
    }

    /// Construct a [`JointKind::Revolute`] joint with optional angular range in degrees.
    pub fn revolute(
        label: impl Into<String>,
        relative_location: Location,
        angle_range: Option<(f64, f64)>,
    ) -> Self {
        Self {
            label: label.into(),
            relative_location,
            angle_range,
            linear_range: None,
            kind: JointKind::Revolute,
            parent_key: None,
        }
    }

    /// Construct a [`JointKind::Linear`] joint with optional linear travel range.
    pub fn linear(
        label: impl Into<String>,
        relative_location: Location,
        linear_range: Option<(f64, f64)>,
    ) -> Self {
        Self {
            label: label.into(),
            relative_location,
            angle_range: None,
            linear_range,
            kind: JointKind::Linear,
            parent_key: None,
        }
    }

    /// Construct a [`JointKind::Cylindrical`] joint with optional linear and angular ranges.
    pub fn cylindrical(
        label: impl Into<String>,
        relative_location: Location,
        linear_range: Option<(f64, f64)>,
        angle_range: Option<(f64, f64)>,
    ) -> Self {
        Self {
            label: label.into(),
            relative_location,
            angle_range,
            linear_range,
            kind: JointKind::Cylindrical,
            parent_key: None,
        }
    }

    /// Construct a [`JointKind::Ball`] joint at `relative_location`.
    pub fn ball(
        label: impl Into<String>,
        relative_location: Location,
        angle_range: Option<(f64, f64)>,
    ) -> Self {
        Self {
            label: label.into(),
            relative_location,
            angle_range,
            linear_range: None,
            kind: JointKind::Ball,
            parent_key: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Core Shape
// ---------------------------------------------------------------------------

/// Core B-Rep topological shape wrapping an OpenCASCADE `TopoDS_Shape` handle
/// alongside build123d metadata (label, color, material, joints, assembly
/// children, construction flag, and topological extraction provenance).
///
/// ## Thread Safety
///
/// `Shape` is `Send` (because `b123d_occt_sys::OcctShape` is `Send` via atomic
/// `Standard_Transient` reference counts) and intentionally `!Sync`. When
/// moving shapes across threads for concurrent OCCT execution, isolate them
/// first with [`Shape::deep_copy`].
pub struct Shape {
    /// Owned OCCT `TopoDS_Shape` wrapper. Public constructors guarantee this
    /// `UniquePtr` is non-null (using `common::shape_new_null()` to represent a
    /// null `TopoDS_Shape`), and all accessors defensively guard against a null
    /// `UniquePtr`.
    pub(crate) inner: UniquePtr<OcctShape>,
    /// User-assigned display/assembly label.
    pub label: String,
    /// Optional sRGB + alpha viewport/export color.
    pub color: Option<Color>,
    /// Optional physical engineering material and surface finish.
    pub material: Option<FinishedMaterial>,
    /// Named kinematic joints attached to this shape (primarily `Solid`/`Compound`).
    pub joints: HashMap<String, JointData>,
    /// Direct assembly children (primarily `Compound`).
    pub children: Vec<Shape>,
    /// Whether this shape is marked as construction geometry.
    pub for_construction: bool,
    /// Topological extraction provenance, outermost parent first.
    pub topo_path: Vec<Shape>,
}

impl Shape {
    /// Construct a null [`Shape`] wrapping a default-constructed (null)
    /// `TopoDS_Shape`.
    pub fn null() -> Self {
        Self {
            inner: common::shape_new_null(),
            label: String::new(),
            color: None,
            material: None,
            joints: HashMap::new(),
            children: Vec::new(),
            for_construction: false,
            topo_path: Vec::new(),
        }
    }

    /// Construct an empty `TopoDS_Compound` [`Shape`] (the zero element used by
    /// upstream `Shape()`).
    pub fn empty_compound() -> Self {
        Self::from_raw(topo_ds::shape_make_compound())
    }

    /// Wrap a raw `UniquePtr<OcctShape>`.
    ///
    /// If `raw` is a null `UniquePtr`, it is normalized to
    /// `common::shape_new_null()` so `as_occt()` remains safe to call.
    pub fn from_raw(raw: UniquePtr<OcctShape>) -> Self {
        let inner = if raw.is_null() {
            common::shape_new_null()
        } else {
            raw
        };
        Self {
            inner,
            label: String::new(),
            color: None,
            material: None,
            joints: HashMap::new(),
            children: Vec::new(),
            for_construction: false,
            topo_path: Vec::new(),
        }
    }

    /// Wrap a raw `UniquePtr<OcctShape>`, failing with [`B123dError::NullShape`]
    /// if either the `UniquePtr` or the underlying `TopoDS_Shape` is null.
    pub fn from_raw_checked(raw: UniquePtr<OcctShape>) -> Result<Self> {
        if raw.is_null() || common::shape_is_null(&raw) {
            return Err(B123dError::NullShape);
        }
        Ok(Self::from_raw(raw))
    }

    /// Borrow the underlying [`OcctShape`] wrapper for FFI calls.
    ///
    /// # Panics
    ///
    /// Panics only if crate-internal code bypassed constructors and stored
    /// `UniquePtr::null()` directly in `self.inner`. Prefer [`Self::try_as_occt`]
    /// when a non-null `TopoDS_Shape` is required.
    #[inline]
    pub fn as_occt(&self) -> &OcctShape {
        self.inner
            .as_ref()
            .expect("Shape::inner UniquePtr must not be null")
    }

    /// Borrow the underlying [`OcctShape`] if and only if it wraps a non-null
    /// `TopoDS_Shape`, otherwise returning [`B123dError::NullShape`].
    #[inline]
    pub fn try_as_occt(&self) -> Result<&OcctShape> {
        if self.is_null() {
            Err(B123dError::NullShape)
        } else {
            Ok(self.as_occt())
        }
    }

    /// Mutably borrow the underlying [`OcctShape`] wrapper as `Pin<&mut OcctShape>`.
    ///
    /// If `self.inner` is a null `UniquePtr`, it is lazily initialized to
    /// `common::shape_new_null()` first so this method never panics.
    #[inline]
    pub fn as_occt_mut(&mut self) -> Pin<&mut OcctShape> {
        if self.inner.is_null() {
            self.inner = common::shape_new_null();
        }
        self.inner
            .as_mut()
            .expect("Shape::inner UniquePtr initialized above")
    }

    /// Mutably borrow the underlying [`OcctShape`] as `Pin<&mut OcctShape>` if
    /// and only if it wraps a non-null `TopoDS_Shape`.
    #[inline]
    pub fn try_as_occt_mut(&mut self) -> Result<Pin<&mut OcctShape>> {
        if self.is_null() {
            Err(B123dError::NullShape)
        } else {
            self.inner.as_mut().ok_or(B123dError::NullShape)
        }
    }

    /// Create a fully isolated deep copy of this shape (geometry, mesh,
    /// children, provenance, and metadata) via `BRepBuilderAPI_Copy`.
    pub fn deep_copy(&self) -> Result<Self> {
        let inner = if self.is_null() {
            common::shape_new_null()
        } else {
            common::shape_deep_copy(&self.inner).map_err(B123dError::occt)?
        };
        let mut children = Vec::with_capacity(self.children.len());
        for child in &self.children {
            children.push(child.deep_copy()?);
        }
        let mut topo_path = Vec::with_capacity(self.topo_path.len());
        for ancestor in &self.topo_path {
            topo_path.push(ancestor.deep_copy()?);
        }
        Ok(Self {
            inner,
            label: self.label.clone(),
            color: self.color,
            material: self.material.clone(),
            joints: self.joints.clone(),
            children,
            for_construction: self.for_construction,
            topo_path,
        })
    }

    /// Returns `true` if either `self.inner` or its wrapped `TopoDS_Shape` is null.
    #[inline]
    pub fn is_null(&self) -> bool {
        self.inner.is_null() || common::shape_is_null(&self.inner)
    }

    /// Returns `true` if `self` wraps a non-null `TopoDS_Shape`.
    #[inline]
    pub fn has_shape(&self) -> bool {
        !self.is_null()
    }

    /// Returns `true` if `self` is null or an empty `TopoDS_Compound` with no
    /// direct children (matching upstream `Shape.is_empty`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        if self.is_null() {
            return true;
        }
        self.shape_type() == ShapeType::Compound && topo_ds::compound_nb_children(&self.inner) == 0
    }

    /// Returns the OCCT [`ShapeType`] (`ShapeType::Shape` if null).
    #[inline]
    pub fn shape_type(&self) -> ShapeType {
        if self.is_null() {
            return ShapeType::Shape;
        }
        ShapeType::from_occt_int(topo_ds::shape_type(&self.inner)).unwrap_or(ShapeType::Shape)
    }

    /// Returns the OCCT [`ShapeOrientation`] (`ShapeOrientation::Forward` if null).
    #[inline]
    pub fn shape_orientation(&self) -> ShapeOrientation {
        if self.is_null() {
            return ShapeOrientation::Forward;
        }
        ShapeOrientation::from_occt_int(topo_ds::shape_orientation(&self.inner))
            .unwrap_or(ShapeOrientation::Forward)
    }

    /// Returns the OCCT 8.0 `std::hash<TopoDS_Shape>` hash code (`0` if `inner`
    /// is null).
    #[inline]
    pub fn hash_code(&self) -> u64 {
        if self.inner.is_null() {
            return 0;
        }
        topo_ds::shape_hash_code(&self.inner)
    }

    /// Returns `true` if `self` and `other` share the same `TShape` and
    /// `Location` (ignoring `Orientation`), or if both are null.
    #[inline]
    pub fn is_same(&self, other: &Shape) -> bool {
        match (self.is_null(), other.is_null()) {
            (true, true) => true,
            (true, false) | (false, true) => false,
            (false, false) => topo_ds::shape_is_same(&self.inner, &other.inner),
        }
    }

    /// Returns `true` if `self` and `other` share the same `TShape`, `Location`,
    /// and `Orientation`, or if both are null.
    #[inline]
    pub fn is_equal(&self, other: &Shape) -> bool {
        match (self.is_null(), other.is_null()) {
            (true, true) => true,
            (true, false) | (false, true) => false,
            (false, false) => topo_ds::shape_is_equal(&self.inner, &other.inner),
        }
    }

    /// Returns `true` if `self` and `other` share the same `TShape` (ignoring
    /// `Location` and `Orientation`), or if both are null.
    #[inline]
    pub fn is_partner(&self, other: &Shape) -> bool {
        match (self.is_null(), other.is_null()) {
            (true, true) => true,
            (true, false) | (false, true) => false,
            (false, false) => topo_ds::shape_is_partner(&self.inner, &other.inner),
        }
    }

    /// Copy metadata (`label`, `color`, `material`, `joints`,
    /// `for_construction`) from `other` onto `self`.
    pub fn with_meta_from(&mut self, other: &Shape) -> &mut Self {
        self.label.clone_from(&other.label);
        self.color = other.color;
        self.material.clone_from(&other.material);
        self.joints.clone_from(&other.joints);
        self.for_construction = other.for_construction;
        self
    }

    /// Outermost ancestor this shape was extracted from (first entry in
    /// `topo_path`).
    #[inline]
    pub fn topo_parent(&self) -> Option<&Shape> {
        self.topo_path.first()
    }

    /// Immediate container this shape was extracted from (last entry in
    /// `topo_path`).
    #[inline]
    pub fn topo_owner(&self) -> Option<&Shape> {
        self.topo_path.last()
    }

    /// Record that `self` was extracted from `source`, preserving `source`'s
    /// extraction chain.
    pub fn set_extracted_from(&mut self, source: &Shape) {
        self.topo_path = source.topo_path.clone();
        self.topo_path.push(source.clone());
    }
}

impl Default for Shape {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl Clone for Shape {
    fn clone(&self) -> Self {
        let inner = if self.inner.is_null() {
            common::shape_new_null()
        } else {
            common::shape_shallow_clone(&self.inner)
        };
        Self {
            inner,
            label: self.label.clone(),
            color: self.color,
            material: self.material.clone(),
            joints: self.joints.clone(),
            children: self.children.clone(),
            for_construction: self.for_construction,
            topo_path: self.topo_path.clone(),
        }
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shape")
            .field("shape_type", &self.shape_type())
            .field("is_null", &self.is_null())
            .field("label", &self.label)
            .field("color", &self.color)
            .field("has_material", &self.material.is_some())
            .field("joints", &self.joints.len())
            .field("children", &self.children.len())
            .field("for_construction", &self.for_construction)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Typed topological newtype wrappers
// ---------------------------------------------------------------------------

macro_rules! define_shape_wrapper {
    (
        $(#[$meta:meta])*
        $name:ident,
        expected = $expected:literal,
        accepts = $($pat:pat_param)|+
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug)]
        pub struct $name(pub Shape);

        impl $name {
            /// Construct a null wrapper around [`Shape::null`].
            #[inline]
            pub fn null() -> Self {
                Self(Shape::null())
            }

            /// Wrap a raw `UniquePtr<OcctShape>` without checking its [`ShapeType`].
            #[inline]
            pub fn from_raw(raw: UniquePtr<OcctShape>) -> Self {
                Self(Shape::from_raw(raw))
            }

            /// Wrap a raw `UniquePtr<OcctShape>`, validating that it is non-null
            /// and has a compatible [`ShapeType`].
            #[inline]
            pub fn from_raw_checked(raw: UniquePtr<OcctShape>) -> Result<Self> {
                Self::try_from(Shape::from_raw_checked(raw)?)
            }

            /// Unwrap into the underlying [`Shape`].
            #[inline]
            pub fn into_shape(self) -> Shape {
                self.0
            }
        }

        impl Default for $name {
            #[inline]
            fn default() -> Self {
                Self::null()
            }
        }

        impl Deref for $name {
            type Target = Shape;

            #[inline]
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl DerefMut for $name {
            #[inline]
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.0
            }
        }

        impl AsRef<Shape> for $name {
            #[inline]
            fn as_ref(&self) -> &Shape {
                &self.0
            }
        }

        impl AsMut<Shape> for $name {
            #[inline]
            fn as_mut(&mut self) -> &mut Shape {
                &mut self.0
            }
        }

        impl From<$name> for Shape {
            #[inline]
            fn from(value: $name) -> Self {
                value.0
            }
        }

        impl TryFrom<Shape> for $name {
            type Error = B123dError;

            fn try_from(shape: Shape) -> Result<Self> {
                if shape.is_null() {
                    return Err(B123dError::NullShape);
                }
                match shape.shape_type() {
                    $($pat)|+ => Ok(Self(shape)),
                    other => Err(B123dError::topology_mismatch(
                        $expected,
                        other.to_string(),
                    )),
                }
            }
        }
    };
}

define_shape_wrapper!(
    /// 0-dimensional topological vertex (`TopoDS_Vertex`).
    Vertex,
    expected = "Vertex",
    accepts = ShapeType::Vertex
);

define_shape_wrapper!(
    /// 1-dimensional topological edge (`TopoDS_Edge`).
    Edge,
    expected = "Edge",
    accepts = ShapeType::Edge
);

define_shape_wrapper!(
    /// 1-dimensional connected sequence of edges (`TopoDS_Wire`).
    Wire,
    expected = "Wire",
    accepts = ShapeType::Wire
);

define_shape_wrapper!(
    /// 2-dimensional bounded surface patch (`TopoDS_Face`).
    Face,
    expected = "Face",
    accepts = ShapeType::Face
);

define_shape_wrapper!(
    /// 2-dimensional connected set of faces (`TopoDS_Shell`).
    Shell,
    expected = "Shell",
    accepts = ShapeType::Shell
);

define_shape_wrapper!(
    /// 3-dimensional closed solid volume (`TopoDS_Solid`).
    Solid,
    expected = "Solid",
    accepts = ShapeType::Solid
);

define_shape_wrapper!(
    /// Hierarchical topological container (`TopoDS_Compound` / `TopoDS_CompSolid`).
    Compound,
    expected = "Compound",
    accepts = ShapeType::Compound | ShapeType::CompSolid
);

define_shape_wrapper!(
    /// Compound specialized for 1D geometry (`Edge`/`Wire`/`Compound`).
    Curve,
    expected = "Curve",
    accepts = ShapeType::Compound | ShapeType::Edge | ShapeType::Wire
);

define_shape_wrapper!(
    /// Compound specialized for 2D geometry (`Face`/`Shell`/`Compound`).
    Sketch,
    expected = "Sketch",
    accepts = ShapeType::Compound | ShapeType::Face | ShapeType::Shell
);

define_shape_wrapper!(
    /// Compound specialized for 3D geometry (`Solid`/`CompSolid`/`Compound`).
    Part,
    expected = "Part",
    accepts = ShapeType::Compound | ShapeType::CompSolid | ShapeType::Solid
);

impl Compound {
    /// Construct an empty `TopoDS_Compound`.
    #[inline]
    pub fn empty() -> Self {
        Self(Shape::empty_compound())
    }
}

impl Curve {
    /// Construct an empty 1D [`Curve`] backed by an empty `TopoDS_Compound`.
    #[inline]
    pub fn empty() -> Self {
        Self(Shape::empty_compound())
    }
}

impl Sketch {
    /// Construct an empty 2D [`Sketch`] backed by an empty `TopoDS_Compound`.
    #[inline]
    pub fn empty() -> Self {
        Self(Shape::empty_compound())
    }
}

impl Part {
    /// Construct an empty 3D [`Part`] backed by an empty `TopoDS_Compound`.
    #[inline]
    pub fn empty() -> Self {
        Self(Shape::empty_compound())
    }
}

// ---------------------------------------------------------------------------
// AnyShape
// ---------------------------------------------------------------------------

/// Typed sum over the seven primary OCCT topological shape kinds.
#[derive(Clone, Debug)]
pub enum AnyShape {
    Vertex(Vertex),
    Edge(Edge),
    Wire(Wire),
    Face(Face),
    Shell(Shell),
    Solid(Solid),
    Compound(Compound),
}

impl AnyShape {
    /// Downcast a [`Shape`] into its concrete [`AnyShape`] variant.
    ///
    /// Returns [`B123dError::NullShape`] if `shape` is null.
    pub fn from_shape(shape: Shape) -> Result<Self> {
        if shape.is_null() {
            return Err(B123dError::NullShape);
        }
        match shape.shape_type() {
            ShapeType::Vertex => Ok(Self::Vertex(Vertex(shape))),
            ShapeType::Edge => Ok(Self::Edge(Edge(shape))),
            ShapeType::Wire => Ok(Self::Wire(Wire(shape))),
            ShapeType::Face => Ok(Self::Face(Face(shape))),
            ShapeType::Shell => Ok(Self::Shell(Shell(shape))),
            ShapeType::Solid => Ok(Self::Solid(Solid(shape))),
            ShapeType::Compound | ShapeType::CompSolid => Ok(Self::Compound(Compound(shape))),
            ShapeType::Shape => Err(B123dError::NullShape),
        }
    }

    /// Consume this enum and return the underlying [`Shape`].
    #[inline]
    pub fn into_shape(self) -> Shape {
        match self {
            Self::Vertex(v) => v.0,
            Self::Edge(e) => e.0,
            Self::Wire(w) => w.0,
            Self::Face(f) => f.0,
            Self::Shell(s) => s.0,
            Self::Solid(s) => s.0,
            Self::Compound(c) => c.0,
        }
    }

    /// Borrow the underlying [`Shape`].
    #[inline]
    pub fn as_shape(&self) -> &Shape {
        match self {
            Self::Vertex(v) => &v.0,
            Self::Edge(e) => &e.0,
            Self::Wire(w) => &w.0,
            Self::Face(f) => &f.0,
            Self::Shell(s) => &s.0,
            Self::Solid(s) => &s.0,
            Self::Compound(c) => &c.0,
        }
    }

    /// Mutably borrow the underlying [`Shape`].
    #[inline]
    pub fn as_shape_mut(&mut self) -> &mut Shape {
        match self {
            Self::Vertex(v) => &mut v.0,
            Self::Edge(e) => &mut e.0,
            Self::Wire(w) => &mut w.0,
            Self::Face(f) => &mut f.0,
            Self::Shell(s) => &mut s.0,
            Self::Solid(s) => &mut s.0,
            Self::Compound(c) => &mut c.0,
        }
    }

    /// Returns the [`ShapeType`] of the wrapped shape.
    #[inline]
    pub fn shape_type(&self) -> ShapeType {
        self.as_shape().shape_type()
    }
}

impl AsRef<Shape> for AnyShape {
    #[inline]
    fn as_ref(&self) -> &Shape {
        self.as_shape()
    }
}

impl AsMut<Shape> for AnyShape {
    #[inline]
    fn as_mut(&mut self) -> &mut Shape {
        self.as_shape_mut()
    }
}

impl From<AnyShape> for Shape {
    #[inline]
    fn from(value: AnyShape) -> Self {
        value.into_shape()
    }
}

impl TryFrom<Shape> for AnyShape {
    type Error = B123dError;

    #[inline]
    fn try_from(shape: Shape) -> Result<Self> {
        Self::from_shape(shape)
    }
}

impl From<Vertex> for AnyShape {
    #[inline]
    fn from(value: Vertex) -> Self {
        Self::Vertex(value)
    }
}

impl From<Edge> for AnyShape {
    #[inline]
    fn from(value: Edge) -> Self {
        Self::Edge(value)
    }
}

impl From<Wire> for AnyShape {
    #[inline]
    fn from(value: Wire) -> Self {
        Self::Wire(value)
    }
}

impl From<Face> for AnyShape {
    #[inline]
    fn from(value: Face) -> Self {
        Self::Face(value)
    }
}

impl From<Shell> for AnyShape {
    #[inline]
    fn from(value: Shell) -> Self {
        Self::Shell(value)
    }
}

impl From<Solid> for AnyShape {
    #[inline]
    fn from(value: Solid) -> Self {
        Self::Solid(value)
    }
}

impl From<Compound> for AnyShape {
    #[inline]
    fn from(value: Compound) -> Self {
        Self::Compound(value)
    }
}

// ---------------------------------------------------------------------------
// ShapeList & GroupBy
// ---------------------------------------------------------------------------

/// Typed list of shapes (or geometric items) supporting build123d filtering,
/// sorting, and grouping operations.
#[derive(Clone, Debug)]
pub struct ShapeList<T>(pub Vec<T>);

impl<T> ShapeList<T> {
    /// Construct an empty [`ShapeList`].
    #[inline]
    pub fn new() -> Self {
        Self(Vec::new())
    }

    /// Construct an empty [`ShapeList`] with pre-allocated capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    /// Number of elements in the list.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the list contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns a reference to the first element, or `None` if empty.
    #[inline]
    pub fn first(&self) -> Option<&T> {
        self.0.first()
    }

    /// Returns a reference to the last element, or `None` if empty.
    #[inline]
    pub fn last(&self) -> Option<&T> {
        self.0.last()
    }

    /// Consume the wrapper and return the inner `Vec<T>`.
    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

impl<T> Default for ShapeList<T> {
    #[inline]
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> Deref for ShapeList<T> {
    type Target = Vec<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for ShapeList<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T> AsRef<[T]> for ShapeList<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        &self.0
    }
}

impl<T> AsMut<[T]> for ShapeList<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T> From<Vec<T>> for ShapeList<T> {
    #[inline]
    fn from(items: Vec<T>) -> Self {
        Self(items)
    }
}

impl<T> From<ShapeList<T>> for Vec<T> {
    #[inline]
    fn from(list: ShapeList<T>) -> Self {
        list.0
    }
}

impl<T> FromIterator<T> for ShapeList<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl<T> Extend<T> for ShapeList<T> {
    #[inline]
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.0.extend(iter);
    }
}

impl<T> IntoIterator for ShapeList<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a ShapeList<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut ShapeList<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }
}

/// Ordered collection of `(key, ShapeList<T>)` groups produced by
/// `ShapeList::group_by`.
///
/// Mirrors upstream `GroupBy`: keys need not be `Hash` (for example `f64`
/// coordinate keys or enum values), and group order is preserved.
#[derive(Clone, Debug)]
pub struct GroupBy<K, T> {
    /// Ordered `(key, group)` pairs.
    pub groups: Vec<(K, ShapeList<T>)>,
}

impl<K, T> GroupBy<K, T> {
    /// Construct a [`GroupBy`] from pre-built `(key, group)` pairs.
    #[inline]
    pub fn new(groups: Vec<(K, ShapeList<T>)>) -> Self {
        Self { groups }
    }

    /// Look up the first group whose key equals `key`.
    pub fn get(&self, key: &K) -> Option<&ShapeList<T>>
    where
        K: PartialEq,
    {
        self.groups
            .iter()
            .find_map(|(k, v)| (k == key).then_some(v))
    }

    /// Access a group by positional index.
    #[inline]
    pub fn get_index(&self, index: usize) -> Option<&ShapeList<T>> {
        self.groups.get(index).map(|(_, v)| v)
    }

    /// First group, or `None` if empty.
    #[inline]
    pub fn first(&self) -> Option<&ShapeList<T>> {
        self.groups.first().map(|(_, v)| v)
    }

    /// Last group, or `None` if empty.
    #[inline]
    pub fn last(&self) -> Option<&ShapeList<T>> {
        self.groups.last().map(|(_, v)| v)
    }

    /// Iterator over group keys in order.
    #[inline]
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.groups.iter().map(|(k, _)| k)
    }

    /// Iterator over group [`ShapeList`]s in order.
    #[inline]
    pub fn values(&self) -> impl Iterator<Item = &ShapeList<T>> {
        self.groups.iter().map(|(_, v)| v)
    }

    /// Iterator over `(&K, &ShapeList<T>)` pairs in order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&K, &ShapeList<T>)> {
        self.groups.iter().map(|(k, v)| (k, v))
    }

    /// Number of groups.
    #[inline]
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    /// Returns `true` if there are no groups.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
}

impl<K, T> Default for GroupBy<K, T> {
    #[inline]
    fn default() -> Self {
        Self { groups: Vec::new() }
    }
}

impl<K, T> IntoIterator for GroupBy<K, T> {
    type Item = (K, ShapeList<T>);
    type IntoIter = std::vec::IntoIter<(K, ShapeList<T>)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.groups.into_iter()
    }
}

impl<'a, K, T> IntoIterator for &'a GroupBy<K, T> {
    type Item = &'a (K, ShapeList<T>);
    type IntoIter = std::slice::Iter<'a, (K, ShapeList<T>)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.groups.iter()
    }
}

// ---------------------------------------------------------------------------
// ShapeHistory
// ---------------------------------------------------------------------------

/// Record of what an OCCT modeling operation did to its input sub-shapes
/// (modified, generated, or removed), wrapping `opencascade::handle<BRepTools_History>`.
///
/// ## Thread Safety
///
/// Intentionally `!Send` and `!Sync`: `b123d_occt_sys::OcctBRepHistory` is not
/// marked `Send` because OCCT `BRepTools_History` maps are mutated during
/// algorithm execution and history merges without internal synchronization.
pub struct ShapeHistory {
    /// Owned OCCT `BRepTools_History` handle (may be `UniquePtr::null()` when empty).
    pub(crate) inner: UniquePtr<OcctBRepHistory>,
    /// Input shapes that existed prior to the operation (for `Select::Last` / `Select::New`).
    pub before: Vec<Shape>,
    /// Input shapes brought in by the operation (e.g., boolean tool shapes).
    pub brought: Vec<Shape>,
}

impl ShapeHistory {
    /// Wrap a raw `UniquePtr<OcctBRepHistory>` returned by an OCCT algorithm.
    #[inline]
    pub fn from_raw(inner: UniquePtr<OcctBRepHistory>) -> Self {
        Self {
            inner,
            before: Vec::new(),
            brought: Vec::new(),
        }
    }

    /// Construct an empty (null) [`ShapeHistory`] carrying no OCCT history handle.
    #[inline]
    pub fn empty() -> Self {
        Self {
            inner: UniquePtr::null(),
            before: Vec::new(),
            brought: Vec::new(),
        }
    }

    /// Attach `before` and `brought` input shape lists to this history record.
    pub fn with_inputs(mut self, before: Vec<Shape>, brought: Vec<Shape>) -> Self {
        self.before = before;
        self.brought = brought;
        self
    }

    /// Returns `true` if either the `UniquePtr` or the inner `BRepTools_History`
    /// handle is null.
    #[inline]
    pub fn is_null(&self) -> bool {
        self.inner.is_null() || common::history_is_null(&self.inner)
    }

    /// Borrow the underlying [`OcctBRepHistory`] handle if non-null.
    #[inline]
    pub fn as_occt(&self) -> Option<&OcctBRepHistory> {
        if self.is_null() {
            None
        } else {
            self.inner.as_ref()
        }
    }

    /// Borrow the underlying [`OcctBRepHistory`] handle, returning
    /// [`B123dError::InvalidArgument`] if null.
    #[inline]
    pub fn try_as_occt(&self) -> Result<&OcctBRepHistory> {
        self.as_occt()
            .ok_or_else(|| B123dError::invalid_argument("null BRepTools_History"))
    }
}

impl Default for ShapeHistory {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl fmt::Debug for ShapeHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShapeHistory")
            .field("is_null", &self.is_null())
            .field("before", &self.before.len())
            .field("brought", &self.brought.len())
            .finish()
    }
}

// ---------------------------------------------------------------------------
// SkipClean RAII guard
// ---------------------------------------------------------------------------

thread_local! {
    static SKIP_CLEAN_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Thread-local RAII scope guard mirroring upstream `SkipClean`.
///
/// While at least one `SkipClean` guard is alive on the current thread,
/// [`SkipClean::should_clean`] returns `false`. Supports nesting and restores
/// state safely on unwind.
#[derive(Debug)]
pub struct SkipClean {
    _not_send: PhantomData<*const ()>,
}

impl SkipClean {
    /// Enter a skip-clean scope on the current thread.
    #[must_use]
    pub fn enter() -> Self {
        SKIP_CLEAN_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self {
            _not_send: PhantomData,
        }
    }

    /// Returns `true` when automatic shape cleaning is enabled on the current
    /// thread (i.e. no [`SkipClean`] guard is active).
    #[inline]
    pub fn should_clean() -> bool {
        SKIP_CLEAN_DEPTH.with(|depth| depth.get() == 0)
    }
}

impl Drop for SkipClean {
    fn drop(&mut self) {
        SKIP_CLEAN_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

// ---------------------------------------------------------------------------
// Drawing view output (HLR)
// ---------------------------------------------------------------------------

/// Result of hidden-line removal (`drawing_view`), splitting projected edges
/// into visible and hidden sets.
///
/// Mirrors upstream `build123d.topology.one_d.DrawingViewOutput`.
#[derive(Clone, Debug, Default)]
pub struct DrawingViewOutput {
    /// Edges in sight from the viewpoint.
    pub visible: ShapeList<Edge>,
    /// Edges occluded behind the shape's own surfaces.
    pub hidden: ShapeList<Edge>,
}

impl DrawingViewOutput {
    /// Construct a [`DrawingViewOutput`] from `visible` and `hidden` edge lists.
    #[inline]
    pub fn new(visible: ShapeList<Edge>, hidden: ShapeList<Edge>) -> Self {
        Self { visible, hidden }
    }

    /// Destructure into `(visible, hidden)`.
    #[inline]
    pub fn into_tuple(self) -> (ShapeList<Edge>, ShapeList<Edge>) {
        (self.visible, self.hidden)
    }
}

// ---------------------------------------------------------------------------
// Sheet-metal shared types (shared between `two_d` and `sheet_utils`)
// ---------------------------------------------------------------------------

/// Parameters relating a sheet-metal reference shell to its physical material.
///
/// Matches upstream `build123d.sheet_utils.SheetMetalParameters`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheetMetalParameters {
    /// Sheet material thickness (must be strictly positive).
    pub thickness: f64,
    /// Default physical inside bend radius (`None` resolves to `thickness`).
    pub bend_radius: Option<f64>,
    /// Neutral-axis position from the locally concave material surface in `[0.0, 1.0]`.
    pub k_factor: f64,
    /// Reference surface represented by the sheet-metal shell.
    pub sheet_surface: SheetSurface,
}

impl SheetMetalParameters {
    /// Construct and validate [`SheetMetalParameters`].
    pub fn new(
        thickness: f64,
        bend_radius: Option<f64>,
        k_factor: f64,
        sheet_surface: SheetSurface,
    ) -> Result<Self> {
        let params = Self {
            thickness,
            bend_radius,
            k_factor,
            sheet_surface,
        };
        params.validate()?;
        Ok(params)
    }

    /// Construct [`SheetMetalParameters`] from `thickness` using upstream
    /// defaults (`bend_radius = None`, `k_factor = 0.5`,
    /// `sheet_surface = SheetSurface::Inside`).
    pub fn from_thickness(thickness: f64) -> Result<Self> {
        Self::new(thickness, None, 0.5, SheetSurface::Inside)
    }

    /// Validate all sheet-metal parameter invariants.
    pub fn validate(&self) -> Result<()> {
        if !self.thickness.is_finite() || self.thickness <= 0.0 {
            return Err(B123dError::invalid_argument("thickness must be positive"));
        }
        if let Some(radius) = self.bend_radius {
            if !radius.is_finite() || radius < 0.0 {
                return Err(B123dError::invalid_argument(
                    "bend_radius can't be negative",
                ));
            }
        }
        if !self.k_factor.is_finite() || !(0.0..=1.0).contains(&self.k_factor) {
            return Err(B123dError::invalid_argument(
                "k_factor must be between 0 and 1",
            ));
        }
        Ok(())
    }

    /// Default physical inside bend radius, using `thickness` when `bend_radius`
    /// is `None`.
    #[inline]
    pub fn resolved_bend_radius(&self) -> f64 {
        self.bend_radius.unwrap_or(self.thickness)
    }
}

/// Location- and orientation-invariant OCCT face identity key used by [`FaceMap`].
pub type FaceId = u64;

/// Map keyed by a [`Face`]'s underlying OCCT `TShape` identity (invariant to
/// the face's `TopLoc_Location` and `TopAbs_Orientation`).
///
/// Matches upstream `build123d.sheet_utils.FaceMap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaceMap<T> {
    /// Backing hash table keyed by [`FaceMap::key`].
    pub entries: HashMap<FaceId, T>,
}

impl<T> FaceMap<T> {
    /// Construct an empty [`FaceMap`].
    #[inline]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Compute the location- and orientation-invariant key for `face`
    /// (`hash(face.wrapped.Located(TopLoc_Location()))`).
    ///
    /// Returns `0` for a null face.
    pub fn key(face: &Face) -> FaceId {
        if face.is_null() {
            return 0;
        }
        match topo_ds::shape_located(face.as_occt(), &IDENTITY_4X4) {
            Ok(unlocated) if !unlocated.is_null() => topo_ds::shape_hash_code(&unlocated),
            _ => face.hash_code(),
        }
    }

    /// Insert `value` for `face`, returning the previously stored value if any.
    #[inline]
    pub fn insert(&mut self, face: &Face, value: T) -> Option<T> {
        self.entries.insert(Self::key(face), value)
    }

    /// Insert `value` directly under a precomputed [`FaceId`].
    #[inline]
    pub fn insert_key(&mut self, key: FaceId, value: T) -> Option<T> {
        self.entries.insert(key, value)
    }

    /// Retrieve the entry for `face`, if present.
    #[inline]
    pub fn get(&self, face: &Face) -> Option<&T> {
        self.entries.get(&Self::key(face))
    }

    /// Mutably retrieve the entry for `face`, if present.
    #[inline]
    pub fn get_mut(&mut self, face: &Face) -> Option<&mut T> {
        self.entries.get_mut(&Self::key(face))
    }

    /// Retrieve the entry for a precomputed [`FaceId`].
    #[inline]
    pub fn get_by_key(&self, key: FaceId) -> Option<&T> {
        self.entries.get(&key)
    }

    /// Returns `true` if `face` has an entry in this map.
    #[inline]
    pub fn contains(&self, face: &Face) -> bool {
        self.entries.contains_key(&Self::key(face))
    }

    /// Remove and return the entry for `face`, if present.
    #[inline]
    pub fn remove(&mut self, face: &Face) -> Option<T> {
        self.entries.remove(&Self::key(face))
    }

    /// Number of stored face entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the map contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterator over stored [`FaceId`] keys.
    #[inline]
    pub fn keys(&self) -> impl Iterator<Item = &FaceId> {
        self.entries.keys()
    }

    /// Iterator over stored values.
    #[inline]
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.entries.values()
    }

    /// Iterator over `(&FaceId, &T)` entries.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&FaceId, &T)> {
        self.entries.iter()
    }

    /// Consume the map and return the underlying `HashMap<FaceId, T>`.
    #[inline]
    pub fn into_inner(self) -> HashMap<FaceId, T> {
        self.entries
    }
}

impl<T> Default for FaceMap<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Development provenance for one face of an unfolded sheet-metal flat pattern.
///
/// Matches upstream `build123d.sheet_utils.UnfoldedFace`.
#[derive(Clone, Debug)]
pub struct UnfoldedFace {
    /// Corresponding 3D face on the folded sheet.
    pub sheet_face: Face,
    /// `true` if `sheet_face` is a cylindrical bend developed into a flat strip.
    pub is_bend: bool,
    /// Bend angle in degrees (`0.0` for a flat face).
    pub angle: f64,
    /// Physical inside bend radius (`0.0` for a flat face).
    pub inside_radius: f64,
    /// Neutral-axis radius at which the bend strip was developed (`0.0` for a flat face).
    pub neutral_radius: f64,
    /// Center bend line across the developed strip on the flat pattern (`None` for a flat face).
    pub bend_line: Option<Edge>,
    /// `true` if the bend folds toward `+Z` of the flat pattern (`false` for a flat face).
    pub up: bool,
}

impl UnfoldedFace {
    /// Construct an [`UnfoldedFace`] record for a non-bend (planar) face.
    pub fn flat(sheet_face: Face) -> Self {
        Self {
            sheet_face,
            is_bend: false,
            angle: 0.0,
            inside_radius: 0.0,
            neutral_radius: 0.0,
            bend_line: None,
            up: false,
        }
    }

    /// Construct an [`UnfoldedFace`] record for a developed cylindrical bend.
    pub fn bend(
        sheet_face: Face,
        angle: f64,
        inside_radius: f64,
        neutral_radius: f64,
        bend_line: Option<Edge>,
        up: bool,
    ) -> Self {
        Self {
            sheet_face,
            is_bend: true,
            angle,
            inside_radius,
            neutral_radius,
            bend_line,
            up,
        }
    }
}

/// Output of unfolding a sheet-metal shell onto `Plane.XY`.
///
/// Matches upstream `build123d.sheet_utils.UnfoldOutput`.
#[derive(Clone, Debug)]
pub struct UnfoldOutput {
    /// Developed flat pattern on `Plane.XY`.
    pub flat: Shell,
    /// Mapping from each face of `flat` to its [`UnfoldedFace`] provenance.
    pub face_map: FaceMap<UnfoldedFace>,
}

impl UnfoldOutput {
    /// Construct an [`UnfoldOutput`].
    #[inline]
    pub fn new(flat: Shell, face_map: FaceMap<UnfoldedFace>) -> Self {
        Self { flat, face_map }
    }

    /// Destructure into `(flat, face_map)`.
    #[inline]
    pub fn into_tuple(self) -> (Shell, FaceMap<UnfoldedFace>) {
        (self.flat, self.face_map)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_occt_sys::brep_builder;

    fn assert_send<T: Send>() {}

    #[test]
    fn shape_null_and_send_bounds() {
        assert_send::<Shape>();
        assert_send::<Vertex>();
        assert_send::<Edge>();
        assert_send::<Wire>();
        assert_send::<Face>();
        assert_send::<Shell>();
        assert_send::<Solid>();
        assert_send::<Compound>();
        assert_send::<Curve>();
        assert_send::<Sketch>();
        assert_send::<Part>();
        assert_send::<AnyShape>();

        let mut null_shape = Shape::null();
        assert!(null_shape.is_null());
        assert!(!null_shape.has_shape());
        assert!(null_shape.is_empty());
        assert_eq!(null_shape.shape_type(), ShapeType::Shape);
        assert_eq!(null_shape.shape_orientation(), ShapeOrientation::Forward);
        assert!(null_shape.try_as_occt().is_err());
        assert!(null_shape.try_as_occt_mut().is_err());
        let _ = null_shape.as_occt();
        let _ = null_shape.as_occt_mut();

        let other_null = Shape::from_raw(UniquePtr::null());
        assert!(other_null.is_null());
        assert!(null_shape.is_same(&other_null));
        assert!(null_shape.is_equal(&other_null));
        assert!(null_shape.is_partner(&other_null));
        assert!(Shape::from_raw_checked(UniquePtr::null()).is_err());

        let cloned = null_shape.clone();
        assert!(cloned.is_null());
        let deep = null_shape.deep_copy().expect("deep copy of null succeeds");
        assert!(deep.is_null());

        let empty_comp = Shape::empty_compound();
        assert!(!empty_comp.is_null());
        assert!(empty_comp.has_shape());
        assert!(empty_comp.is_empty());
        assert_eq!(empty_comp.shape_type(), ShapeType::Compound);
    }

    #[test]
    fn shape_meta_and_try_from_and_any_shape() {
        let raw_v = brep_builder::make_vertex(1.0, 2.0, 3.0).expect("make_vertex");
        let mut s_v = Shape::from_raw_checked(raw_v).expect("non-null vertex");
        s_v.label = "origin_v".to_string();
        s_v.color = Some(Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        });
        s_v.joints.insert(
            "j0".to_string(),
            JointData::rigid("j0", Location::default()),
        );

        let mut target = Shape::null();
        target.with_meta_from(&s_v);
        assert_eq!(target.label, "origin_v");
        assert_eq!(target.color, s_v.color);
        assert!(target.joints.contains_key("j0"));

        // Reject wrong topology type
        let wrong_err = Edge::try_from(s_v.clone()).unwrap_err();
        assert!(matches!(
            wrong_err,
            B123dError::TopologyMismatch {
                expected: "Edge",
                ..
            }
        ));
        assert!(matches!(
            Vertex::try_from(Shape::null()),
            Err(B123dError::NullShape)
        ));

        // Accept matching topology type + AnyShape roundtrip
        let v = Vertex::try_from(s_v.clone()).expect("Vertex::try_from");
        assert_eq!(v.shape_type(), ShapeType::Vertex);
        assert_eq!(v.label, "origin_v");

        let any = AnyShape::from_shape(Shape::from(v)).expect("AnyShape::from_shape");
        assert!(matches!(any, AnyShape::Vertex(_)));
        assert_eq!(any.shape_type(), ShapeType::Vertex);
        assert!(any.as_shape().is_same(&s_v));
        assert!(any.into_shape().is_same(&s_v));
        assert!(matches!(
            AnyShape::from_shape(Shape::null()),
            Err(B123dError::NullShape)
        ));

        // Specialized compound wrappers validate dimensions
        let raw_box = brep_builder::make_box(1.0, 2.0, 3.0).expect("make_box");
        let s_box = Shape::from_raw_checked(raw_box).expect("non-null solid");
        let solid = Solid::try_from(s_box.clone()).expect("Solid::try_from");
        assert_eq!(solid.shape_type(), ShapeType::Solid);
        let part = Part::try_from(s_box.clone()).expect("Part accepts Solid");
        assert_eq!(part.shape_type(), ShapeType::Solid);
        assert!(Curve::try_from(s_box).is_err());
    }

    #[test]
    fn shape_list_and_group_by() {
        let mut list: ShapeList<i32> = [10, 20, 30].into_iter().collect();
        assert_eq!(list.len(), 3);
        assert!(!list.is_empty());
        assert_eq!(list.first(), Some(&10));
        assert_eq!(list.last(), Some(&30));
        list.push(40);
        assert_eq!(list.len(), 4);

        let vec: Vec<i32> = list.into();
        assert_eq!(vec, vec![10, 20, 30, 40]);

        let grouped = GroupBy::new(vec![
            ("low", ShapeList::from(vec![1, 2])),
            ("high", ShapeList::from(vec![9])),
        ]);
        assert_eq!(grouped.len(), 2);
        assert!(!grouped.is_empty());
        assert_eq!(grouped.get(&"low").map(ShapeList::len), Some(2));
        assert_eq!(grouped.get(&"missing").map(ShapeList::len), None);
        let keys: Vec<&&str> = grouped.keys().collect();
        assert_eq!(keys, vec![&"low", &"high"]);
        assert_eq!(grouped.values().count(), 2);
    }

    #[test]
    fn history_skip_clean_and_sheet_types() {
        let hist = ShapeHistory::empty();
        assert!(hist.is_null());
        assert!(hist.as_occt().is_none());
        assert!(hist.try_as_occt().is_err());

        assert!(SkipClean::should_clean());
        {
            let _g1 = SkipClean::enter();
            assert!(!SkipClean::should_clean());
            {
                let _g2 = SkipClean::enter();
                assert!(!SkipClean::should_clean());
            }
            assert!(!SkipClean::should_clean());
        }
        assert!(SkipClean::should_clean());

        let params = SheetMetalParameters::from_thickness(2.0).expect("valid params");
        assert_eq!(params.resolved_bend_radius(), 2.0);
        assert_eq!(params.k_factor, 0.5);
        assert_eq!(params.sheet_surface, SheetSurface::Inside);
        assert!(SheetMetalParameters::from_thickness(0.0).is_err());
        assert!(SheetMetalParameters::new(1.0, Some(-0.1), 0.5, SheetSurface::Mid).is_err());
        assert!(SheetMetalParameters::new(1.0, None, 1.5, SheetSurface::Mid).is_err());

        // Location-invariant FaceMap key check on a real OCCT box face
        let raw_box = brep_builder::make_box(10.0, 10.0, 10.0).expect("make_box");
        let faces_comp = topo_ds::shape_explore(
            &raw_box,
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .expect("explore faces");
        let raw_face = topo_ds::compound_get_child(&faces_comp, 0).expect("first face");
        let face = Face::from_raw_checked(raw_face).expect("Face");
        let moved_raw = topo_ds::shape_located(
            face.as_occt(),
            &[
                1.0, 0.0, 0.0, 25.0, //
                0.0, 1.0, 0.0, -7.0, //
                0.0, 0.0, 1.0, 13.0, //
                0.0, 0.0, 0.0, 1.0, //
            ],
        )
        .expect("shape_located");
        let moved_face = Face::from_raw_checked(moved_raw).expect("moved Face");

        let mut map = FaceMap::new();
        map.insert(&face, UnfoldedFace::flat(face.clone()));
        assert!(map.contains(&moved_face));
        assert_eq!(FaceMap::<()>::key(&face), FaceMap::<()>::key(&moved_face));

        let output = UnfoldOutput::new(Shell::null(), map);
        assert_eq!(output.face_map.len(), 1);
    }
}
