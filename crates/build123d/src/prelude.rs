//! Common re-exports for convenient wildcard imports (`use build123d::prelude::*;`).
//!
//! Mirrors upstream `build123d/__init__.py` across Direct/Algebra and Builder
//! modeling APIs, enums, unit constants, materials, joints, drafting, I/O
//! options, and visualization traits.

// Length, mass, and geometry constants
pub use b123d_core::constants::{
    CM, DEG2RAD, FT, G, GEOM_KEY_DIGITS, G_PER_LB, IN, KG, LB, M, MC, MM, RAD2DEG, THOU, TOL,
    TOLERANCE, TOL_DIGITS, UNITS_PER_KILOGRAM, UNITS_PER_METER,
};

// Errors and enumerations
#[allow(deprecated)]
pub use b123d_core::enums::{
    Align, Align2D, Align3D, AngularDirection, ApproxOption, ApproxParametrization, BendPosition,
    BopOperation, CenterOf, ContinuityLevel, Convexity, Extrinsic, FontStyle, FrameMethod,
    GeomType, GlueMode, HeadType, HemType, Hit, Intrinsic, Keep, Kind, LengthFrom, LengthMode,
    MeshType, Mode, NumberDisplay, PageSize, PositionMode, PrecisionMode, ReliefType, Sagitta,
    Select, ShapeOrientation, ShapeType, SheetSurface, Side, SortBy, SweepFrame, Tangency,
    TextAlign, TopAbsState, Transition, Unit, Until,
};
pub use b123d_core::{B123dError, Result};

// Core geometry types and traits
pub use b123d_core::geometry::{
    AlignLike, Axis, AxisLike, BoundBox, Color, GeomEncoder, GeomIntersection, GeomObject,
    Location, LocationLike, Matrix, Movable, OrientedBoundBox, Plane, PlaneLike, Pos, Rot,
    Rotation, RotationOrder, ShapeBBoxProvider, Vector, VectorLike,
};

// Engineering materials and PBR properties
pub use b123d_core::materials::{
    Finish, FinishedMaterial, Material, MaterialCategory, MaterialSpec, PbrProperties,
    PropertyRange, SurfaceFinish,
};

// Text & font discovery
pub use b123d_text::{available_fonts, FontInfo, FontManager};

// B-Rep topology types and mixin traits
pub use b123d_topology::one_d::Mixin1D;
pub use b123d_topology::shape_core::ShapeInput;
pub use b123d_topology::three_d::Mixin3D;
pub use b123d_topology::two_d::Mixin2D;
pub use b123d_topology::{
    AnyShape, Compound, Curve, DrawingViewOutput, Edge, Face, FaceId, FaceMap, GroupBy, JointData,
    JointKind, Part, Shape, ShapeHistory, ShapeList, SheetMetalParameters, Shell, Sketch,
    SkipClean, Solid, UnfoldOutput, UnfoldedFace, Vertex, Wire,
};

// Scoped builders & location helpers
pub use b123d_builder::{
    BuildContextExt, BuildLine, BuildPart, BuildScope, BuildSheet, BuildSketch, Builder,
    BuilderObject, BuilderTag, GenericOpTarget, GridLocations, HasBuildScope, HexLocations,
    LocationInput, LocationList, Locations, PlacementLike, PolarLocations,
};

// 1D, 2D, and 3D builder objects
#[allow(deprecated)]
pub use b123d_builder::{
    Airfoil, BSpline, Bezier, BlendCurve, BoxObj, CenterArc, CircleObj, ConeObj, ConstrainedArcs,
    ConstrainedLines, ConvexPolyhedronObj, CounterBoreHoleObj, CounterSinkHoleObj, CylinderObj,
    DoubleTangentArc, EllipseObj, EllipsoidObj, EllipticalCenterArc, EllipticalStartArc,
    FilletPolyline, Helix, HoleObj, HyperbolicCenterArc, JernArc, LineObj, ParabolicCenterArc,
    PolarLine, PolygonObj, Polyline, RadiusArc, RectangleObj, RectangleRoundedObj,
    RegularPolygonObj, SagittaArc, SlotArcObj, SlotCenterPointObj, SlotCenterToCenterObj,
    SlotCurveObj, SlotOverallObj, SphereObj, Spline, SuperellipseObj, TangentArc, TextObj,
    ThreePointArc, TorusObj, TrapezoidObj, TriangleObj, WedgeObj,
};

// Operations, sheet metal, joints, drafting, and packing
#[allow(deprecated)]
pub use b123d_builder::{
    add, base_flange, bend, bend_relief, bounding_box, chamfer, chamfer_selected, corner_close,
    corner_fill, corner_relief, draft, edge_flange, extrude, fillet, fillet_selected, flange, fold,
    full_round, hem, hull, insert, jog, loft, make_face, make_hull, mirror, miter, miter_flange,
    offset, pack, project_to_plane, project_workplane, refold, revolve, scale, section,
    sheet_shells, split, sweep, tab, thicken, trace, unfold, ChamferOptions, ExtrudeParams,
    LoftParams, RevolveParams, SweepParams, ThickenParams,
};
pub use b123d_builder::{
    AnyJoint, BallJoint, CylindricalJoint, JointType, LinearJoint, RevoluteJoint, RigidJoint,
};
#[allow(deprecated)]
pub use b123d_builder::{
    Arrow, ArrowHead, DimensionLine, Draft, Drafting, ExtensionLine, TechnicalDrawing,
};

// I/O shared options, traits, and primitive detection
pub use b123d_io::{
    detect_primitives, detect_primitives_with_config, BrepFormatOptions, ColorIndex,
    DetectPrimitivesConfig, DetectPrimitivesResult, DotLength, DxfExportOptions, DxfVersion,
    ExportNode, GltfExportOptions, IgesExportOptions, ImportedDocument, ImportedNode, LineType,
    ObjExportOptions, ShapeExporter, ShapeImporter, StepExportOptions, StepImportOptions,
    StepSchema, StlExportOptions, StlFormat, SvgColorPolicy, SvgImportOptions, SvgOptions,
    ThreeMfMetadata, ThreeMfOptions,
};

// Visualization
pub use b123d_viz::{to_html_preview, to_vtp_xml, Display3D, HtmlViewerOptions, VtkExportOptions};
