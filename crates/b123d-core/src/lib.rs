//! Core foundation crate for `build123d-rs`.
//!
//! ## Acyclic Crate Contract
//!
//! `b123d-core` depends only on `b123d-occt-sys` (for error/conversion boundaries
//! and `gp_*` interop) and pure-Rust crates. It intentionally contains **no**
//! topological shape types (`Vertex`, `Edge`, `Wire`, `Face`, `Shell`, `Solid`,
//! `Compound`), which live in `b123d-topology`.

pub mod constants;
pub mod enums;
pub mod error;
pub mod geometry;
pub mod materials;
pub mod pack_utils;
pub mod version;

pub use error::{B123dError, Result};
pub use version::{occt_version, version_info, UPSTREAM_BUILD123D_REF, VERSION};
