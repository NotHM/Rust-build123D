//! VTK XML PolyData (`.vtp`) export and interactive offline 3D previews for `build123d-rs`.
//!
//! # Acyclic Crate Role
//!
//! `b123d-viz` is the visualization leaf crate above `b123d-io`:
//!
//! - Depends on `b123d-occt-sys`, `b123d-core`, `b123d-topology`, and `b123d-io`.
//! - Consumed only by the top-level `build123d` facade.
//! - Must not depend on `b123d-builder` or `build123d`.

pub mod viewer;
pub mod vtk;

pub use viewer::{
    shapes_to_html_preview, to_html_preview, to_html_preview_with_options,
    triangulation_to_html_preview, triangulation_to_svg_preview, write_html_preview, Display3D,
    HtmlViewerOptions, SceneMesh, DEFAULT_COLOR,
};
pub use vtk::{
    extract_triangulation, to_vtp_xml, to_vtp_xml_with_options, triangulation_to_vtp_xml,
    write_vtp_file, VtkExportOptions,
};
