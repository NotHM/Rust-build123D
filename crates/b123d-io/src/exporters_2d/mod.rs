//! 2D technical drawing projection and DXF/SVG exporters.
//!
//! Mirrors upstream `build123d.exporters`:
//! - [`Drawing`] and [`DrawingOptions`] — Hidden-line removal (HLR) 2D
//!   projection backed by OCCT `HLRBRep_Algo`.
//! - [`ExportDXF`] — AutoCAD DXF exporter supporting DXF2000–DXF2018, layers,
//!   ANSI/ISO line types, ACI and 24-bit true color, and analytic + B-spline
//!   curves.
//! - [`ExportSVG`] — W3C SVG exporter built on the `svg` crate with layers,
//!   `viewBox`, margins, stroke/fill color policies, dash patterns, and exact
//!   line/arc/ellipse/Bézier paths.

pub mod drawing;
pub mod dxf;
pub mod svg;

pub use drawing::{Drawing, DrawingOptions};
pub use dxf::ExportDXF;
pub use svg::ExportSVG;
