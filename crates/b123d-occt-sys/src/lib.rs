//! Type-safe `cxx` C++17 FFI bridge to OpenCASCADE Technology (OCCT) 8.0.2.
//!
//! All C++ entry points live in `namespace b123d::occt`, catch `Standard_Failure`
//! and `std::exception`, and rethrow `std::runtime_error` so `cxx` marshals errors
//! into `Result<T, cxx::Exception>` instead of aborting the process.

pub use cxx;

pub mod brep_algo;
pub mod brep_builder;
pub mod common;
pub mod fillet_offset;
pub mod geom;
pub mod gp;
pub mod hlr_extrema;
pub mod shape_clean_gordon;
pub mod topo_ds;
pub mod xcaf_io;

pub use common::{
    occt_version_string, OcctBRepHistory, OcctGeom2dCurve, OcctGeomCurve, OcctGeomSurface,
    OcctShape, OcctTriangulation, OcctXcafDoc, Pnt3,
};
