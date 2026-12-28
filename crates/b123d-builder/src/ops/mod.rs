//! Modeling operations for `b123d-builder`.
//!
//! Mirrors upstream `operations_generic.py`, `operations_part.py`,
//! `operations_sketch.py`, and `operations_sheet.py`:
//!
//! - [`generic`]: Dimension-polymorphic operations over [`crate::GenericOpTarget`]
//!   (`insert`, `bounding_box`, `chamfer`, `fillet`, `mirror`, `offset`,
//!   `project_to_plane`, `scale`, `split`, `sweep`).
//! - [`part`]: 3D solid & feature operations (`draft`, `extrude`, `loft`,
//!   `revolve`, `section`, `thicken`, `project_workplane`).
//! - [`sketch`]: 2D planar sketch operations (`full_round`, `make_face`,
//!   `hull` / `make_hull`, `trace`, `voronoi_2d`, `voronoi_clipped_cells`).
//! - [`sheet`]: Surface-native sheet-metal operations (`edge_flange`,
//!   `base_flange`, `tab`, `hem`, `jog`, `miter_flange`, `corner_fill`,
//!   `corner_relief`, `corner_close`, `fold` / `bend`, `unfold`, `refold`,
//!   `bend_relief`).

pub mod generic;
pub mod part;
pub mod sheet;
pub mod sketch;

#[allow(deprecated)]
pub use generic::{
    add, apply_to_target, apply_with_history, bounding_box, bounding_box_target, chamfer,
    chamfer_selected, fillet, fillet_selected, insert, insert_builder_into, insert_into_builder,
    mirror, mirror_target, offset, offset_target, project, project_points_to_plane,
    project_to_plane, scale, scale_target, select_builder_edges, select_builder_faces,
    select_builder_solids, select_builder_vertices, select_target_edges, select_target_faces,
    select_target_solids, select_target_vertices, split, split_target, sweep, sweep_in_part,
    sweep_in_sketch, ChamferOptions, ChamferRef, InsertRotation, OffsetOptions, ScaleFactor,
    SplitTool, SweepParams,
};
pub use part::{
    draft, draft_shape, extrude, loft, project_workplane, revolve, section, thicken, ExtrudeParams,
    LoftParams, RevolveParams, SectionParams, ThickenParams,
};
pub use sheet::{
    base_flange, base_flange_in, base_flange_rect, bend, bend_relief, bend_relief_algebra,
    bend_relief_in, corner_close, corner_close_algebra, corner_close_in, corner_fill,
    corner_fill_algebra, corner_fill_in, corner_relief, corner_relief_algebra, corner_relief_in,
    edge_flange, edge_flange_algebra, edge_flange_in, flange, fold, fold_algebra, fold_in,
    fold_shell, hem, hem_algebra, hem_in, jog, jog_algebra, jog_in, miter, miter_flange,
    miter_flange_algebra, miter_flange_in, refold, sheet_shells, tab, tab_algebra, tab_in, unfold,
    unfold_in, unfold_shell_aligned, BaseFlangeOptions, BendReliefOptions, BendReliefType, Corner,
    CornerCloseOptions, CornerFillOptions, CornerReliefOptions, EdgeFlangeOptions, FillSide,
    FoldOptions, FoldSite, HemOptions, HemProfile, JogOptions, JogProfile, MiterCut, MiterOptions,
    RefoldOptions, SheetFaceTracker, SheetOpContext, TabOptions, UnfoldOptions,
};
pub use sketch::{
    full_round, hull, make_face, make_hull, trace, voronoi_2d, voronoi_clipped_cells, HullInput,
    VoronoiCell, VoronoiDiagram2D, DEFAULT_VORONOI_POINT_COUNT,
};
