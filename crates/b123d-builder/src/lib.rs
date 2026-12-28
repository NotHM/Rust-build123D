//! Scoped builders, objects, operations, sheet metal, joints, and drafting for `build123d-rs`.
//!
//! # Acyclic Crate Role
//!
//! `b123d-builder` provides the high-level modeling API above `b123d-topology`:
//!
//! - Depends on `b123d-core`, `b123d-text`, and `b123d-topology` (no direct
//!   `b123d-occt-sys` dependency).
//! - Consumed by `b123d-io` and the top-level `build123d` facade.
//! - Must not depend on `b123d-io`, `b123d-viz`, or `build123d`.
//!
//! # Modules
//!
//! - [`common`]: Canonical scoped builder architecture ([`BuildPart`],
//!   [`BuildSketch`], [`BuildLine`], [`BuildSheet`], [`Builder`], [`BuildScope`],
//!   [`BuildContextExt`], [`GenericOpTarget`], [`BuilderObject`],
//!   [`LocationList`], [`Locations`], [`GridLocations`], [`PolarLocations`],
//!   [`HexLocations`], [`PublicationService`]).
//! - [`build_line`], [`build_sketch`], [`build_part`], [`build_sheet`]:
//!   High-level ergonomic scoped builder methods and nested builder combinators.
//! - [`objects`]: Parametric 1D curve, 2D sketch, and 3D part builder objects.
//! - [`ops`]: Generic, 2D sketch, 3D part, and surface-native sheet-metal operations.
//! - [`joints`]: Kinematic joints (`RigidJoint`, `RevoluteJoint`, `LinearJoint`,
//!   `CylindricalJoint`, `BallJoint`).
//! - [`drafting`]: Technical drawing frames, arrows, dimension lines, and
//!   extension lines.
//! - [`mod@pack`]: 2D bounding-box bin packing (`pack`).

pub mod build_line;
pub mod build_part;
pub mod build_sheet;
pub mod build_sketch;
pub mod common;
pub mod drafting;
pub mod joints;
pub mod objects;
pub mod ops;
pub mod pack;

pub use common::{
    normalize_placements, place_shape_with_scope, place_shapes_at_locations,
    validate_object_for_tag, validate_operation_for_tag, BuildContextExt, BuildLine, BuildPart,
    BuildScope, BuildSheet, BuildSketch, Builder, BuilderMeta, BuilderObject, BuilderTag,
    GenericOpTarget, GridLocations, HasBuildScope, HexLocations, LocationInput, LocationList,
    Locations, OperationKind, PendingSheet, PlacementLike, PolarLocations, PublicationService,
    ScopeGuard, ScopeSnapshot, StackKind, TargetKind, LINE_APPLIES_TO, PART_APPLIES_TO,
    SKETCH_APPLIES_TO,
};
#[allow(deprecated)]
pub use drafting::{
    Arrow, ArrowHead, DimensionLine, Draft, Drafting, ExtensionLine, OffsetSpec, PathGeometry,
    PathInput, TechnicalDrawing, ToleranceSpec,
};
pub use joints::{
    bind_joint_to_part, bind_joint_to_shape, bind_joint_to_sheet, AnyJoint, BallAngles, BallJoint,
    CylindricalJoint, JointLabels, JointType, LinearJoint, RevoluteJoint, RigidJoint,
};
#[allow(deprecated)]
pub use objects::{
    optimize_blend_scales_nelder_mead, solve_triangle, Airfoil, BSpline, Bezier, BlendCurve,
    BlendOptimizeOptions, BoxObj, CenterArc, CircleObj, ConeObj, ConstrainedArcs, ConstrainedLines,
    ConvexPolyhedronObj, CounterBoreHoleObj, CounterSinkHoleObj, CurveLimit, CylinderObj,
    DoubleTangentArc, EdgeSelector, EllipseObj, EllipsoidObj, EllipticalCenterArc,
    EllipticalStartArc, FilletPolyline, FilletRadii, Helix, HoleObj, HyperbolicCenterArc, JernArc,
    LineObj, Naca5Params, NumericOrLimit, ParabolicCenterArc, PolarLine, PolygonObj, Polyline,
    RadiusArc, RectangleObj, RectangleRoundedObj, RegularPolygonObj, SagittaArc, SlotArcObj,
    SlotCenterPointObj, SlotCenterToCenterObj, SlotCurveObj, SlotOverallObj, SolvedTriangle,
    SphereObj, Spline, SuperellipseObj, TangentArc, TextObj, ThreePointArc, TorusObj, TrapezoidObj,
    TriangleObj, TriangleParts, WedgeObj, DEFAULT_ALIGN_3D, NO_ALIGN_3D,
};
#[allow(deprecated)]
pub use ops::{
    add, apply_to_target, apply_with_history, base_flange, base_flange_in, base_flange_rect, bend,
    bend_relief, bend_relief_algebra, bend_relief_in, bounding_box, bounding_box_target, chamfer,
    chamfer_selected, corner_close, corner_close_algebra, corner_close_in, corner_fill,
    corner_fill_algebra, corner_fill_in, corner_relief, corner_relief_algebra, corner_relief_in,
    draft, draft_shape, edge_flange, edge_flange_algebra, edge_flange_in, extrude, fillet,
    fillet_selected, flange, fold, fold_algebra, fold_in, fold_shell, full_round, hem, hem_algebra,
    hem_in, hull, insert, insert_builder_into, insert_into_builder, jog, jog_algebra, jog_in, loft,
    make_face, make_hull, mirror, mirror_target, miter, miter_flange, miter_flange_algebra,
    miter_flange_in, offset, offset_target, project, project_points_to_plane, project_to_plane,
    project_workplane, refold, revolve, scale, scale_target, section, select_builder_edges,
    select_builder_faces, select_builder_solids, select_builder_vertices, select_target_edges,
    select_target_faces, select_target_solids, select_target_vertices, sheet_shells, split,
    split_target, sweep, sweep_in_part, sweep_in_sketch, tab, tab_algebra, tab_in, thicken, trace,
    unfold, unfold_in, unfold_shell_aligned, voronoi_2d, voronoi_clipped_cells, BaseFlangeOptions,
    BendReliefOptions, BendReliefType, ChamferOptions, ChamferRef, Corner, CornerCloseOptions,
    CornerFillOptions, CornerReliefOptions, EdgeFlangeOptions, ExtrudeParams, FillSide,
    FoldOptions, FoldSite, HemOptions, HemProfile, HullInput, InsertRotation, JogOptions,
    JogProfile, LoftParams, MiterCut, MiterOptions, OffsetOptions, RefoldOptions, RevolveParams,
    ScaleFactor, SectionParams, SheetFaceTracker, SheetOpContext, SplitTool, SweepParams,
    TabOptions, ThickenParams, UnfoldOptions, VoronoiCell, VoronoiDiagram2D,
    DEFAULT_VORONOI_POINT_COUNT,
};
pub use pack::pack;
