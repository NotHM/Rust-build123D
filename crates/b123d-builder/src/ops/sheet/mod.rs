//! Surface-native sheet-metal operations for `b123d-builder`.
//!
//! Mirrors upstream `build123d/operations_sheet.py`:
//!
//! - [`core`]: Canonical sheet-metal B-Rep mutation foundation ([`BendZone`],
//!   [`FoldSite`], [`SheetOpContext`], [`SheetFaceTracker`], [`brentq`], and
//!   analytic bend/fold/sew primitives).
//! - [`mod@flange`]: [`edge_flange`], [`base_flange`], [`tab`], and option validators.
//! - [`mod@hem`]: [`fn@hem`] (`Open`, `Closed`/`Flat`, `Teardrop`, `Rolled`).
//! - [`mod@jog`]: [`fn@jog`] and [`JogProfile`] stepped bends.
//! - [`mod@miter`]: [`miter_flange`] and [`corner_fill`].
//! - [`corner`]: [`Corner`], [`corner_relief`], and [`corner_close`].
//! - [`mod@fold`]: [`fn@fold`], [`bend`], [`unfold`], and [`refold`].
//! - [`relief`]: [`bend_relief`] and notch/profile builders.

pub mod core;
pub mod corner;
pub mod flange;
pub mod fold;
pub mod hem;
pub mod jog;
pub mod miter;
pub mod relief;

pub use core::{
    band, bend_axis, brentq, brentq_default, check_bend_angle, compute_bend_zones,
    extrude_edge_to_face, fold_face, fold_moving_faces, fold_partner, fold_pieces, fold_setback,
    negligible_area, neighbours, oblique_reach, orient_face, outward_direction, planar_pieces,
    reachable_faces, reassemble_folded_shell, resolved_bend_radius, revolve_edge_to_bend_face,
    selected_face, sew_sheet_faces, strip_take, support_face, touch_along_an_edge,
    validate_gap_pair, virtual_sharp, wall_length, zone_span, zone_take, BendZone, BendZonesResult,
    FoldSite, SheetFaceTracker, SheetOpContext, BRENTQ_DEFAULT_MAXITER, BRENTQ_DEFAULT_RTOL,
    BRENTQ_DEFAULT_XTOL,
};
pub use corner::{
    constant_width_cutter, corner_close, corner_close_algebra, corner_close_in, corner_is_concave,
    corner_relief, corner_relief_algebra, corner_relief_in, Corner, CornerCloseOptions,
    CornerReliefOptions,
};
pub use flange::{
    base_flange, base_flange_in, base_flange_rect, bend_and_leg, bend_and_leg_from_flat,
    edge_flange, edge_flange_algebra, edge_flange_in, flange, flange_faces,
    resolve_flange_leg_length, tab, tab_algebra, tab_in, validate_base_flange_options,
    validate_edge_flange_options, validate_tab_options, BaseFlangeOptions, EdgeFlangeOptions,
    TabOptions,
};
pub use fold::{
    bend, carry_face, fold, fold_algebra, fold_in, fold_shell, refold, roll_faces, sheet_shells,
    unfold, unfold_in, unfold_shell_aligned, FoldOptions, RefoldOptions, UnfoldOptions,
};
pub use hem::{hem, hem_algebra, hem_in, hem_parameters, HemOptions, HemProfile};
pub use jog::{jog, jog_algebra, jog_faces, jog_in, JogOptions, JogProfile};
pub use miter::{
    corner_fill, corner_fill_algebra, corner_fill_in, lines_meet, miter, miter_flange,
    miter_flange_algebra, miter_flange_in, CornerFillOptions, FillSide, MiterCut, MiterOptions,
};
pub use relief::{
    bend_ends, bend_folds, bend_obround_notch_profile, bend_relief, bend_relief_algebra,
    bend_relief_in, bend_square_notch_profile, bend_tear_notch_profile, cut_profile_from_face_3d,
    obround_relief_profile, rect_relief_profile, relief_default_size, round_relief_profile,
    square_relief_profile, tear_relief_profile, BendEnd, BendReliefOptions,
    ReliefType as BendReliefType, ReliefType, RELIEF_PROBE_FRACTION,
};
