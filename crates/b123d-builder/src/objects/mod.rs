//! Parametric 1D curve, 2D sketch, and 3D part builder objects for `b123d-builder`.
//!
//! Mirrors upstream `objects_curve.py`, `objects_sketch.py`, and `objects_part.py`.

pub mod curve;
pub mod part;
pub mod sketch;

pub use curve::{
    optimize_blend_scales_nelder_mead, Airfoil, BSpline, Bezier, BlendCurve, BlendOptimizeOptions,
    CenterArc, ConstrainedArcs, ConstrainedLines, CurveLimit, DoubleTangentArc, EdgeSelector,
    EllipticalCenterArc, EllipticalStartArc, FilletPolyline, FilletRadii, Helix,
    HyperbolicCenterArc, JernArc, LineObj, Naca5Params, NumericOrLimit, ParabolicCenterArc,
    PolarLine, Polyline, RadiusArc, SagittaArc, Spline, TangentArc, ThreePointArc,
};
pub use part::{
    BoxObj, ConeObj, ConvexPolyhedronObj, CounterBoreHoleObj, CounterSinkHoleObj, CylinderObj,
    EllipsoidObj, HoleObj, SphereObj, TorusObj, WedgeObj, DEFAULT_ALIGN_3D, NO_ALIGN_3D,
};
#[allow(deprecated)]
pub use sketch::{
    solve_triangle, CircleObj, EllipseObj, PolygonObj, RectangleObj, RectangleRoundedObj,
    RegularPolygonObj, SlotArcObj, SlotCenterPointObj, SlotCenterToCenterObj, SlotCurveObj,
    SlotOverallObj, SolvedTriangle, SuperellipseObj, TextObj, TrapezoidObj, TriangleObj,
    TriangleParts,
};
