//! Common opaque OCCT handle types, shared POD structs, and core lifecycle helpers.
//!
//! All other `#[cxx::bridge(namespace = "b123d::occt")]` submodules in `b123d-occt-sys`
//! import the opaque wrapper types from [`ffi`] using:
//!
//! ```ignore
//! unsafe extern "C++" {
//!     include!("b123d_occt/common.h");
//!
//!     type OcctShape = crate::common::ffi::OcctShape;
//!     type OcctGeomCurve = crate::common::ffi::OcctGeomCurve;
//!     type OcctGeomSurface = crate::common::ffi::OcctGeomSurface;
//!     type OcctGeom2dCurve = crate::common::ffi::OcctGeom2dCurve;
//!     type OcctBRepHistory = crate::common::ffi::OcctBRepHistory;
//!     type OcctTriangulation = crate::common::ffi::OcctTriangulation;
//!     type OcctXcafDoc = crate::common::ffi::OcctXcafDoc;
//! }
//! ```
//!
//! Submodules that also want the shared [`Pnt3`] struct (including `Vec<Pnt3>` and
//! `&[Pnt3]`) can include `"b123d-occt-sys/src/common.rs.h"` and write
//! `type Pnt3 = crate::common::ffi::Pnt3;`.

#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// 3D point/vector POD struct shared across FFI bridges.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Pnt3 {
        pub x: f64,
        pub y: f64,
        pub z: f64,
    }

    unsafe extern "C++" {
        include!("b123d_occt/common.h");

        /// Opaque wrapper around `TopoDS_Shape`.
        type OcctShape;
        /// Opaque wrapper around `opencascade::handle<Geom_Curve>`.
        type OcctGeomCurve;
        /// Opaque wrapper around `opencascade::handle<Geom_Surface>`.
        type OcctGeomSurface;
        /// Opaque wrapper around `opencascade::handle<Geom2d_Curve>`.
        type OcctGeom2dCurve;
        /// Opaque wrapper around `opencascade::handle<BRepTools_History>`.
        type OcctBRepHistory;
        /// Opaque wrapper around `opencascade::handle<Poly_Triangulation>`.
        type OcctTriangulation;
        /// Opaque wrapper around `opencascade::handle<TDocStd_Document>`.
        type OcctXcafDoc;

        /// Returns the linked OCCT complete version string (`OCC_VERSION_COMPLETE`, e.g. `"8.0.2"`).
        fn occt_version_string() -> String;

        /// Constructs a null `OcctShape` (wraps a default-constructed `TopoDS_Shape`).
        fn shape_new_null() -> UniquePtr<OcctShape>;

        /// Creates a fully isolated deep copy of `s` (geometry + triangulation) via
        /// `BRepBuilderAPI_Copy`, safe to move to and use independently on another thread.
        fn shape_deep_copy(s: &OcctShape) -> Result<UniquePtr<OcctShape>>;

        /// Creates a shallow copy of `s` sharing the underlying `TopoDS_TShape` handle.
        fn shape_shallow_clone(s: &OcctShape) -> UniquePtr<OcctShape>;

        /// Returns `true` if `s` contains a non-null `TopoDS_Shape`.
        fn occt_has_shape(s: &OcctShape) -> bool;

        /// Returns `true` if `s` wraps a null `TopoDS_Shape`.
        fn shape_is_null(s: &OcctShape) -> bool;

        /// Returns `true` if `c` wraps a null `Geom_Curve` handle.
        fn geom_curve_is_null(c: &OcctGeomCurve) -> bool;

        /// Returns `true` if `s` wraps a null `Geom_Surface` handle.
        fn geom_surface_is_null(s: &OcctGeomSurface) -> bool;

        /// Returns `true` if `c` wraps a null `Geom2d_Curve` handle.
        fn geom2d_curve_is_null(c: &OcctGeom2dCurve) -> bool;

        /// Returns `true` if `h` wraps a null `BRepTools_History` handle.
        fn history_is_null(h: &OcctBRepHistory) -> bool;

        /// Returns `true` if `t` wraps a null `Poly_Triangulation` handle.
        fn triangulation_is_null(t: &OcctTriangulation) -> bool;

        /// Returns `true` if `d` wraps a null `TDocStd_Document` handle.
        fn xcaf_doc_is_null(d: &OcctXcafDoc) -> bool;

        /// Test helper that throws `Standard_Failure(message)` inside C++ to verify
        /// exception marshalling across the `cxx` boundary.
        fn test_throw_standard_failure(message: &str) -> Result<()>;
    }

    // Force `cxx` to emit `UniquePtrTarget` impls for opaque types whose
    // `UniquePtr<T>` factories live in sibling bridge modules.
    impl UniquePtr<OcctGeomCurve> {}
    impl UniquePtr<OcctGeomSurface> {}
    impl UniquePtr<OcctGeom2dCurve> {}
    impl UniquePtr<OcctBRepHistory> {}
    impl UniquePtr<OcctTriangulation> {}
    impl UniquePtr<OcctXcafDoc> {}
}

pub use ffi::{
    geom2d_curve_is_null, geom_curve_is_null, geom_surface_is_null, history_is_null,
    occt_has_shape, occt_version_string, shape_deep_copy, shape_is_null, shape_new_null,
    shape_shallow_clone, test_throw_standard_failure, triangulation_is_null, xcaf_doc_is_null,
    OcctBRepHistory, OcctGeom2dCurve, OcctGeomCurve, OcctGeomSurface, OcctShape, OcctTriangulation,
    OcctXcafDoc, Pnt3,
};

// SAFETY (verified against OCCT 8.0.2 headers):
// - `TopoDS_Shape` holds `occ::handle<TopoDS_TShape>`, `TopLoc_Location`, and
//   `TopAbs_Orientation`.
// - `Standard_Transient` (base class of `TopoDS_TShape` and `TopLoc_Datum3D`) stores
//   `std::atomic_int myRefCount_`, incremented with `memory_order_relaxed` and decremented
//   with `memory_order_release` plus a `memory_order_acquire` fence when reaching zero
//   before `Delete()`. Therefore transferring ownership of an `OcctShape` across threads
//   and dropping handles on any thread is free of refcount data races.
// - `OcctShape` is intentionally `!Sync`: `TopoDS_TShape::myState` (`uint16_t` flags)
//   and internal BRep/Geom caches are not synchronized, and OCCT algorithms may mutate
//   flags/caches on `const TopoDS_Shape&` inputs.
// - Callers sharing shapes across concurrent worker threads MUST isolate them with
//   `OcctShape::deep_copy` (`BRepBuilderAPI_Copy` with `copyGeom=true, copyMesh=true`)
//   rather than passing shallow-cloned aliases concurrently to OCCT algorithms.
unsafe impl Send for ffi::OcctShape {}

impl ffi::OcctShape {
    /// Creates a fully isolated deep copy of this shape (geometry + mesh)
    /// via `BRepBuilderAPI_Copy`, safe for independent use across threads.
    pub fn deep_copy(&self) -> Result<cxx::UniquePtr<Self>, cxx::Exception> {
        ffi::shape_deep_copy(self)
    }

    /// Creates a shallow copy sharing the underlying `TopoDS_TShape` handle.
    ///
    /// Prefer [`Self::deep_copy`] when sending shapes to concurrent threads.
    pub fn shallow_clone(&self) -> cxx::UniquePtr<Self> {
        ffi::shape_shallow_clone(self)
    }

    /// Returns `true` if the wrapped `TopoDS_Shape` is null.
    pub fn is_null(&self) -> bool {
        ffi::shape_is_null(self)
    }

    /// Returns `true` if the wrapped `TopoDS_Shape` is non-null.
    pub fn has_shape(&self) -> bool {
        ffi::occt_has_shape(self)
    }
}
