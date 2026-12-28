//! B-Rep topology kernel for `build123d-rs`.
//!
//! Co-locates all upstream `topology/*` modules and `sheet_utils` as sibling
//! modules inside one acyclic crate, eliminating Python's 20+ mutual imports.
//! Upward hooks into `b123d-builder` and `b123d-viz` are inverted via traits
//! implemented in those downstream crates.

pub mod composite;
pub mod constrained_lines;
pub mod history;
pub mod one_d;
pub mod shape_core;
pub mod sheet_utils;
pub mod silhouette;
pub mod solid_sweep;
pub mod three_d;
pub mod two_d;
pub mod types;
pub mod utils;
pub mod uv_offset;
pub mod uv_write;
pub mod zero_d;

pub use types::{
    AnyShape, Compound, Curve, DrawingViewOutput, Edge, Face, FaceId, FaceMap, GroupBy, JointData,
    JointKind, Part, Shape, ShapeHistory, ShapeList, SheetMetalParameters, Shell, Sketch,
    SkipClean, Solid, UnfoldOutput, UnfoldedFace, Vertex, Wire,
};
