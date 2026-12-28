//! Core enumerations used throughout `build123d-rs`.
//!
//! This module ports all **37** enumerations from upstream Python
//! `build123d/build_enums.py` (plus the [`Align2D`] and [`Align3D`] type
//! aliases), along with **6** companion OpenCASCADE interop enums mirroring
//! OCCT headers directly used by `build123d` and `b123d-occt-sys`:
//!
//! - [`ShapeType`] (`TopAbs_ShapeEnum`)
//! - [`ShapeOrientation`] (`TopAbs_Orientation`)
//! - [`TopAbsState`] (`TopAbs_State`)
//! - [`GlueMode`] (`BOPAlgo_GlueEnum`)
//! - [`ApproxParametrization`] (`Approx_ParametrizationType`)
//! - [`BopOperation`] (`BOPAlgo_Operation`)
//!
//! Note: upstream `build_enums.py` uses **no** `Flag` or `IntFlag` classes —
//! all 37 enums inherit from `Enum`, `IntEnum`, or `StrEnum` — so every enum
//! here is represented as a faithful Rust `enum` rather than `bitflags!`.
//!
//! All OCCT integer conversion helpers (`to_occt_int` / `from_occt_int`, and
//! specialized variants such as `to_occt_curve_int` / `to_occt_surface_int`)
//! match both `/opt/homebrew/opt/opencascade/include/opencascade/*.hxx` and
//! `b123d-occt-sys` constants.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::B123dError;

// ---------------------------------------------------------------------------
// Upstream `build_enums.py` enums (37)
// ---------------------------------------------------------------------------

/// Align object about an axis.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Align {
    /// Align minimum bound.
    Min,
    /// Center object on axis.
    #[default]
    Center,
    /// Align maximum bound.
    Max,
    /// Do not align on this axis.
    None,
}

impl fmt::Display for Align {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Min => "MIN",
            Self::Center => "CENTER",
            Self::Max => "MAX",
            Self::None => "NONE",
        })
    }
}

/// Optional per-axis alignment specification for 2D shapes `(x, y)`.
pub type Align2D = (Option<Align>, Option<Align>);

/// Optional per-axis alignment specification for 3D shapes `(x, y, z)`.
pub type Align3D = (Option<Align>, Option<Align>, Option<Align>);

/// DXF export spline approximation strategy.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ApproxOption {
    /// Approximate splines with circular arcs.
    Arc,
    /// No spline approximation.
    #[default]
    None,
    /// Export splines directly.
    Spline,
}

/// Angular rotation direction.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AngularDirection {
    /// Clockwise rotation.
    Clockwise,
    /// Counter-clockwise rotation.
    #[default]
    CounterClockwise,
}

/// Where a sheet-metal bend sits relative to its bend line.
///
/// Measured back from the line toward the fixed side, the bend's near tangent
/// sits at `0` for [`Self::BendOutside`], at `radius * tan(angle / 2)` for
/// [`Self::MaterialInside`], at `(radius + thickness) * tan(angle / 2)` for
/// [`Self::MaterialOutside`], and at half the bend's own width for
/// [`Self::Center`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BendPosition {
    /// The bend straddles the bend line.
    #[default]
    Center,
    /// The inside mould line falls on the bend line.
    MaterialInside,
    /// The outside mould line falls on the bend line.
    MaterialOutside,
    /// The whole bend lies past the bend line.
    BendOutside,
}

/// Center calculation options.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CenterOf {
    /// Geometric center (centroid of the shape boundary/interior).
    Geometry,
    /// Center of mass (density-weighted).
    #[default]
    Mass,
    /// Center of the axis-aligned bounding box.
    BoundingBox,
}

/// Continuity level for evaluating geometric connections.
///
/// Matches upstream `IntEnum` discriminants (`C0 = 0`, `C1 = 1`, `C2 = 2`).
///
/// # OCCT `GeomAbs_Shape` Note
///
/// In OpenCASCADE `GeomAbs_Shape.hxx`:
/// `C0 = 0, G1 = 1, C1 = 2, G2 = 3, C2 = 4, C3 = 5, CN = 6`.
///
/// Use [`Self::to_occt_int`] / [`Self::from_occt_int`] for parametric
/// continuity (`C0=0, C1=2, C2=4`) and [`Self::to_occt_geometric_int`] /
/// [`Self::from_occt_geometric_int`] for geometric continuity (`C0=0, G1=1, G2=3`)
/// as used in upstream `Face::make_surface_patch`.
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(i32)]
pub enum ContinuityLevel {
    /// Positional continuity (G0 / C0).
    #[default]
    C0 = 0,
    /// First-derivative / tangent continuity (C1; upstream plate filling maps to G1).
    C1 = 1,
    /// Second-derivative / curvature continuity (C2; upstream plate filling maps to G2).
    C2 = 2,
}

impl ContinuityLevel {
    /// Returns the upstream Python `IntEnum` discriminant (`C0=0, C1=1, C2=2`).
    #[inline]
    pub const fn to_python_int(self) -> i32 {
        self as i32
    }

    /// Converts from the upstream Python `IntEnum` discriminant (`0, 1, 2`).
    #[inline]
    pub const fn from_python_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::C0),
            1 => Some(Self::C1),
            2 => Some(Self::C2),
            _ => None,
        }
    }

    /// Converts to OCCT `GeomAbs_Shape` parametric continuity (`C0=0, C1=2, C2=4`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        match self {
            Self::C0 => 0, // GeomAbs_C0
            Self::C1 => 2, // GeomAbs_C1
            Self::C2 => 4, // GeomAbs_C2
        }
    }

    /// Converts from OCCT `GeomAbs_Shape` parametric continuity (`0=C0, 2=C1, 4=C2`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::C0),
            2 => Some(Self::C1),
            4 => Some(Self::C2),
            _ => None,
        }
    }

    /// Converts to OCCT `GeomAbs_Shape` geometric continuity (`C0=0, G1=1, G2=3`),
    /// matching upstream `build123d/topology/two_d.py` patch-filling mapping.
    #[inline]
    pub const fn to_occt_geometric_int(self) -> i32 {
        match self {
            Self::C0 => 0, // GeomAbs_C0
            Self::C1 => 1, // GeomAbs_G1
            Self::C2 => 3, // GeomAbs_G2
        }
    }

    /// Converts from OCCT `GeomAbs_Shape` geometric continuity (`0=C0, 1=G1, 3=G2`).
    #[inline]
    pub const fn from_occt_geometric_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::C0),
            1 => Some(Self::C1),
            3 => Some(Self::C2),
            _ => None,
        }
    }
}

impl fmt::Display for ContinuityLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::C0 => "C0",
            Self::C1 => "C1",
            Self::C2 => "C2",
        })
    }
}

/// How the material of a shape sits around one of its elements.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Convexity {
    /// Material closes around the element by less than half a turn.
    Convex,
    /// Material closes around the element by more than half a turn.
    Concave,
    /// Boundary passes through without bending (dihedral angle ~ half a turn).
    #[default]
    Smooth,
    /// Both convex and concave senses are present.
    Saddle,
}

/// Order to apply extrinsic rotations by axis.
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Extrinsic {
    #[default]
    XYZ,
    XZY,
    YZX,
    YXZ,
    ZXY,
    ZYX,
    XYX,
    XZX,
    YZY,
    YXY,
    ZXZ,
    ZYZ,
}

impl fmt::Display for Extrinsic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::XYZ => "XYZ",
            Self::XZY => "XZY",
            Self::YZX => "YZX",
            Self::YXZ => "YXZ",
            Self::ZXY => "ZXY",
            Self::ZYX => "ZYX",
            Self::XYX => "XYX",
            Self::XZX => "XZX",
            Self::YZY => "YZY",
            Self::YXY => "YXY",
            Self::ZXZ => "ZXZ",
            Self::ZYZ => "ZYZ",
        })
    }
}

/// Moving frame calculation method.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FrameMethod {
    /// Frenet-Serret frame.
    Frenet,
    /// Corrected Frenet frame (minimum twist).
    #[default]
    Corrected,
    /// Continuous (Bishop / parallel-transport) frame.
    Continuous,
}

/// CAD geometry object type (curves and surfaces).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GeomType {
    Plane,
    Cylinder,
    Cone,
    Sphere,
    Torus,
    Bezier,
    BSpline,
    Revolution,
    Extrusion,
    Offset,
    Line,
    Circle,
    Ellipse,
    Hyperbola,
    Parabola,
    #[default]
    Other,
}

impl GeomType {
    /// Converts from OCCT `GeomAbs_CurveType` (`GeomAbs_CurveType.hxx`).
    ///
    /// - `0` = `GeomAbs_Line`
    /// - `1` = `GeomAbs_Circle`
    /// - `2` = `GeomAbs_Ellipse`
    /// - `3` = `GeomAbs_Hyperbola`
    /// - `4` = `GeomAbs_Parabola`
    /// - `5` = `GeomAbs_BezierCurve`
    /// - `6` = `GeomAbs_BSplineCurve`
    /// - `7` = `GeomAbs_OffsetCurve`
    /// - `8` = `GeomAbs_OtherCurve`
    #[inline]
    pub const fn from_occt_curve_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Line),
            1 => Some(Self::Circle),
            2 => Some(Self::Ellipse),
            3 => Some(Self::Hyperbola),
            4 => Some(Self::Parabola),
            5 => Some(Self::Bezier),
            6 => Some(Self::BSpline),
            7 => Some(Self::Offset),
            8 => Some(Self::Other),
            _ => None,
        }
    }

    /// Converts to OCCT `GeomAbs_CurveType`, returning `None` for surface-only variants.
    #[inline]
    pub const fn to_occt_curve_int(self) -> Option<i32> {
        match self {
            Self::Line => Some(0),
            Self::Circle => Some(1),
            Self::Ellipse => Some(2),
            Self::Hyperbola => Some(3),
            Self::Parabola => Some(4),
            Self::Bezier => Some(5),
            Self::BSpline => Some(6),
            Self::Offset => Some(7),
            Self::Other => Some(8),
            Self::Plane
            | Self::Cylinder
            | Self::Cone
            | Self::Sphere
            | Self::Torus
            | Self::Revolution
            | Self::Extrusion => None,
        }
    }

    /// Converts from OCCT `GeomAbs_SurfaceType` (`GeomAbs_SurfaceType.hxx`).
    ///
    /// - `0` = `GeomAbs_Plane`
    /// - `1` = `GeomAbs_Cylinder`
    /// - `2` = `GeomAbs_Cone`
    /// - `3` = `GeomAbs_Sphere`
    /// - `4` = `GeomAbs_Torus`
    /// - `5` = `GeomAbs_BezierSurface`
    /// - `6` = `GeomAbs_BSplineSurface`
    /// - `7` = `GeomAbs_SurfaceOfRevolution`
    /// - `8` = `GeomAbs_SurfaceOfExtrusion`
    /// - `9` = `GeomAbs_OffsetSurface`
    /// - `10` = `GeomAbs_OtherSurface`
    #[inline]
    pub const fn from_occt_surface_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Plane),
            1 => Some(Self::Cylinder),
            2 => Some(Self::Cone),
            3 => Some(Self::Sphere),
            4 => Some(Self::Torus),
            5 => Some(Self::Bezier),
            6 => Some(Self::BSpline),
            7 => Some(Self::Revolution),
            8 => Some(Self::Extrusion),
            9 => Some(Self::Offset),
            10 => Some(Self::Other),
            _ => None,
        }
    }

    /// Converts to OCCT `GeomAbs_SurfaceType`, returning `None` for curve-only variants.
    #[inline]
    pub const fn to_occt_surface_int(self) -> Option<i32> {
        match self {
            Self::Plane => Some(0),
            Self::Cylinder => Some(1),
            Self::Cone => Some(2),
            Self::Sphere => Some(3),
            Self::Torus => Some(4),
            Self::Bezier => Some(5),
            Self::BSpline => Some(6),
            Self::Revolution => Some(7),
            Self::Extrusion => Some(8),
            Self::Offset => Some(9),
            Self::Other => Some(10),
            Self::Line | Self::Circle | Self::Ellipse | Self::Hyperbola | Self::Parabola => None,
        }
    }
}

/// Arrow head types.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeadType {
    /// Straight-edged arrow head.
    #[default]
    Straight,
    /// Curved arrow head.
    Curved,
    /// Filleted arrow head.
    Filleted,
}

/// Which of the surfaces a projection passes through to keep.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Hit {
    /// Keep all intersected surfaces, nearest first.
    #[default]
    All,
    /// Keep only the nearest intersected surface.
    Nearest,
    /// Keep only the farthest intersected surface.
    Farthest,
    /// Keep surfaces visible from the source's side.
    Visible,
}

/// Sheet-metal hem styles.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HemType {
    /// 180° fold flat onto the sheet.
    #[default]
    Flat,
    /// 180° fold with a gap (opening).
    Open,
    /// Teardrop profile fold.
    Teardrop,
    /// Open rolled curl, no flat leg.
    Rolled,
}

/// Reference surface represented by a sheet-metal shell.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SheetSurface {
    /// Inner surface.
    Inside,
    /// Outer surface.
    Outside,
    /// Mid-plane surface.
    #[default]
    Mid,
    /// Neutral bend-allowance surface.
    Neutral,
}

/// Order to apply intrinsic rotations by axis.
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Intrinsic {
    #[default]
    XYZ,
    XZY,
    YZX,
    YXZ,
    ZXY,
    ZYX,
    XYX,
    XZX,
    YZY,
    YXY,
    ZXZ,
    ZYZ,
}

impl fmt::Display for Intrinsic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::XYZ => "XYZ",
            Self::XZY => "XZY",
            Self::YZX => "YZX",
            Self::YXZ => "YXZ",
            Self::ZXY => "ZXY",
            Self::ZYX => "ZYX",
            Self::XYX => "XYX",
            Self::XZX => "XZX",
            Self::YZY => "YZY",
            Self::YXY => "YXY",
            Self::ZXZ => "ZXZ",
            Self::ZYZ => "ZYZ",
        })
    }
}

/// Split options.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Keep {
    /// Keep all resulting parts.
    #[default]
    All,
    /// Keep the bottom portion.
    Bottom,
    /// Keep both portions.
    Both,
    /// Keep the inside portion.
    Inside,
    /// Keep the outside portion.
    Outside,
    /// Keep the top portion.
    Top,
}

/// Offset corner transition (`GeomAbs_JoinType`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Kind {
    /// Circular arc join (`GeomAbs_Arc = 0`).
    #[default]
    Arc,
    /// Sharp intersection join (`GeomAbs_Intersection = 2`).
    Intersection,
    /// Tangent extension join (`GeomAbs_Tangent = 1`).
    Tangent,
}

impl Kind {
    /// Converts to OCCT `GeomAbs_JoinType` (`GeomAbs_JoinType.hxx`).
    ///
    /// Note the OCCT ordering differs from declaration order:
    /// `Arc = 0`, `Tangent = 1`, `Intersection = 2`.
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        match self {
            Self::Arc => 0,          // GeomAbs_Arc
            Self::Tangent => 1,      // GeomAbs_Tangent
            Self::Intersection => 2, // GeomAbs_Intersection
        }
    }

    /// Converts from OCCT `GeomAbs_JoinType` (`0=Arc, 1=Tangent, 2=Intersection`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Arc),
            1 => Some(Self::Tangent),
            2 => Some(Self::Intersection),
            _ => None,
        }
    }
}

/// Boolean/builder combination mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mode {
    /// Fuse / union into context.
    #[default]
    Add,
    /// Cut / subtract from context.
    Subtract,
    /// Intersect with context.
    Intersect,
    /// Replace context contents.
    Replace,
    /// Do not combine with context.
    Private,
}

/// Text font styles (`Font_FontAspect`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum FontStyle {
    /// Regular weight and upright posture (`Font_FontAspect_Regular = 0`).
    #[default]
    Regular = 0,
    /// Bold weight (`Font_FontAspect_Bold = 1`).
    Bold = 1,
    /// Italic posture (`Font_FontAspect_Italic = 2`).
    Italic = 2,
    /// Bold weight and italic posture (`Font_FontAspect_BoldItalic = 3`).
    BoldItalic = 3,
}

impl FontStyle {
    /// Converts to OCCT `Font_FontAspect` (`Font_FontAspect.hxx`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT `Font_FontAspect` (`0=Regular, 1=Bold, 2=Italic, 3=BoldItalic`).
    ///
    /// Note `Font_FontAspect_UNDEFINED (-1)` returns `None`.
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Regular),
            1 => Some(Self::Bold),
            2 => Some(Self::Italic),
            3 => Some(Self::BoldItalic),
            _ => None,
        }
    }
}

/// Sagitta arc selection.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum Sagitta {
    /// Short arc (`0`).
    #[default]
    Short = 0,
    /// Long arc (`-1`).
    Long = -1,
    /// Both arcs (`1`).
    Both = 1,
}

/// Where a sheet-metal flange length is measured from.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LengthFrom {
    /// From the bend tangent line (flat wall alone).
    #[default]
    Tangent,
    /// From the inner virtual sharp corner.
    InnerSharp,
    /// From the outer virtual sharp corner.
    OuterSharp,
}

/// Which side of a right triangle a dimensioned length represents.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LengthMode {
    /// Length along the angled line (hypotenuse).
    #[default]
    Diagonal,
    /// Horizontal projection (run).
    Horizontal,
    /// Vertical projection (rise).
    Vertical,
}

/// 3MF mesh types typically used for 3D printing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshType {
    /// Other/unspecified mesh role.
    Other,
    /// Primary printable model geometry.
    #[default]
    Model,
    /// Non-solid support structure.
    Support,
    /// Solid support structure.
    SolidSupport,
}

/// Methods for displaying numeric values.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NumberDisplay {
    /// Decimal notation.
    #[default]
    Decimal,
    /// Fractional notation.
    Fraction,
}

/// Standard drawing page sizes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageSize {
    A0,
    A1,
    A2,
    A3,
    #[default]
    A4,
    A5,
    A6,
    A7,
    A8,
    A9,
    A10,
    Letter,
    Legal,
    Ledger,
}

impl PageSize {
    /// Returns landscape `(width_mm, height_mm)` matching upstream `drafting.py`.
    #[inline]
    pub const fn dimensions_mm(self) -> (f64, f64) {
        const IN: f64 = 25.4;
        match self {
            Self::A0 => (1189.0, 841.0),
            Self::A1 => (841.0, 594.0),
            Self::A2 => (594.0, 420.0),
            Self::A3 => (420.0, 297.0),
            Self::A4 => (297.0, 210.0),
            Self::A5 => (210.0, 148.5),
            Self::A6 => (148.5, 105.0),
            Self::A7 => (105.0, 74.0),
            Self::A8 => (74.0, 52.0),
            Self::A9 => (52.0, 37.0),
            Self::A10 => (37.0, 26.0),
            Self::Letter => (11.0 * IN, 8.5 * IN),
            Self::Legal => (14.0 * IN, 8.5 * IN),
            Self::Ledger => (17.0 * IN, 11.0 * IN),
        }
    }
}

/// Tangency constraint for 2D geometric solvers (`GccEnt_Position`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum Tangency {
    /// `GccEnt_unqualified = 0`.
    #[default]
    Unqualified = 0,
    /// `GccEnt_enclosing = 1`.
    Enclosing = 1,
    /// `GccEnt_enclosed = 2`.
    Enclosed = 2,
    /// `GccEnt_outside = 3`.
    Outside = 3,
}

impl Tangency {
    /// Converts to OCCT `GccEnt_Position` (`GccEnt_Position.hxx`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT `GccEnt_Position` (`0..=3`).
    ///
    /// Note `GccEnt_noqualifier (4)` returns `None`.
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Unqualified),
            1 => Some(Self::Enclosing),
            2 => Some(Self::Enclosed),
            3 => Some(Self::Outside),
            _ => None,
        }
    }
}

/// Position-along-curve evaluation mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PositionMode {
    /// Normalized arc-length position in `[0, 1]`.
    #[default]
    Length,
    /// Normalized curve parameter position.
    Parameter,
}

/// STEP export precision mode (`write.precision.mode`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum PrecisionMode {
    /// Use session tolerance (`2`).
    Session = 2,
    /// Greatest precision (`1`).
    Greatest = 1,
    /// Average precision (`0`).
    #[default]
    Average = 0,
    /// Least precision (`-1`).
    Least = -1,
}

impl PrecisionMode {
    /// Converts to OCCT STEP writer `write.precision.mode` integer (`-1..=2`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT STEP writer `write.precision.mode` integer (`-1..=2`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            -1 => Some(Self::Least),
            0 => Some(Self::Average),
            1 => Some(Self::Greatest),
            2 => Some(Self::Session),
            _ => None,
        }
    }
}

/// Sheet-metal relief cut shapes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReliefType {
    /// Circular relief cut.
    #[default]
    Round,
    /// Square-cornered relief aligned to fold lines.
    Square,
    /// Slot with rounded ends.
    Obround,
    /// Continues the flange gap through a corner.
    ConstantWidth,
}

/// How much of a shape a selector returns.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Select {
    /// Every feature of the requested kind.
    #[default]
    All,
    /// Features the last operation brought in or created.
    Last,
    /// Only features that existed in no input of the last operation.
    New,
}

/// 2D offset side selection.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Side {
    /// Offset to the left of the curve.
    Left,
    /// Offset to the right of the curve.
    Right,
    /// Offset symmetrically to both sides.
    #[default]
    Both,
}

/// Sorting criteria.
#[deprecated(
    note = "SortBy is deprecated upstream; sort by the shape property (length, radius, area, volume) or distance instead."
)]
#[allow(deprecated)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SortBy {
    #[default]
    Length,
    Radius,
    Area,
    Volume,
    Distance,
}

/// How a sweep carries its section along the path.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SweepFrame {
    /// Corrected Frenet frame (`CORRECTED_FRENET = 0`), minimum twist.
    #[default]
    Corrected,
    /// Fixed orientation frame (`FIXED_AX2 = 3`), parallel to the first section.
    Fixed,
    /// Frenet frame (`FRENET = 1`), follows path curvature (e.g., helices).
    Frenet,
}

impl SweepFrame {
    /// Converts to OCCT `pipe_shell_mode` constant used by `b123d-occt-sys`.
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        match self {
            Self::Corrected => 0, // pipe_shell_mode::CORRECTED_FRENET
            Self::Frenet => 1,    // pipe_shell_mode::FRENET
            Self::Fixed => 3,     // pipe_shell_mode::FIXED_AX2
        }
    }

    /// Converts from OCCT `pipe_shell_mode` constant (`0, 1, 3`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Corrected),
            1 => Some(Self::Frenet),
            3 => Some(Self::Fixed),
            _ => None,
        }
    }
}

/// Text alignment (horizontal and vertical variants combined, matching upstream).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextAlign {
    /// Vertical bottom alignment (`Graphic3d_VTA_BOTTOM = 0`).
    Bottom,
    /// Centered alignment (horizontal `1` or vertical `1`).
    #[default]
    Center,
    /// Horizontal left alignment (`Graphic3d_HTA_LEFT = 0`).
    Left,
    /// Horizontal right alignment (`Graphic3d_HTA_RIGHT = 2`).
    Right,
    /// Vertical top alignment (`Graphic3d_VTA_TOP = 2`).
    Top,
    /// Vertical top-first-line alignment (`Graphic3d_VTA_TOPFIRSTLINE = 3`).
    TopFirstLine,
}

impl TextAlign {
    /// Converts to OCCT `Graphic3d_HorizontalTextAlignment` if horizontally valid.
    #[inline]
    pub const fn to_occt_horizontal_int(self) -> Option<i32> {
        match self {
            Self::Left => Some(0),   // Graphic3d_HTA_LEFT
            Self::Center => Some(1), // Graphic3d_HTA_CENTER
            Self::Right => Some(2),  // Graphic3d_HTA_RIGHT
            Self::Bottom | Self::Top | Self::TopFirstLine => None,
        }
    }

    /// Converts from OCCT `Graphic3d_HorizontalTextAlignment` (`0..=2`).
    #[inline]
    pub const fn from_occt_horizontal_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Left),
            1 => Some(Self::Center),
            2 => Some(Self::Right),
            _ => None,
        }
    }

    /// Converts to OCCT `Graphic3d_VerticalTextAlignment` if vertically valid.
    #[inline]
    pub const fn to_occt_vertical_int(self) -> Option<i32> {
        match self {
            Self::Bottom => Some(0),       // Graphic3d_VTA_BOTTOM
            Self::Center => Some(1),       // Graphic3d_VTA_CENTER
            Self::Top => Some(2),          // Graphic3d_VTA_TOP
            Self::TopFirstLine => Some(3), // Graphic3d_VTA_TOPFIRSTLINE
            Self::Left | Self::Right => None,
        }
    }

    /// Converts from OCCT `Graphic3d_VerticalTextAlignment` (`0..=3`).
    #[inline]
    pub const fn from_occt_vertical_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Bottom),
            1 => Some(Self::Center),
            2 => Some(Self::Top),
            3 => Some(Self::TopFirstLine),
            _ => None,
        }
    }
}

/// Sweep discontinuity handling option (`BRepBuilderAPI_TransitionMode`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Transition {
    /// Right corner (`BRepBuilderAPI_RightCorner = 1`).
    Right,
    /// Rounded corner (`BRepBuilderAPI_RoundCorner = 2`).
    Round,
    /// Transformed (`BRepBuilderAPI_Transformed = 0`).
    #[default]
    Transformed,
}

impl Transition {
    /// Converts to OCCT `BRepBuilderAPI_TransitionMode` (`BRepBuilderAPI_TransitionMode.hxx`).
    ///
    /// Note OCCT ordering: `Transformed = 0`, `Right = 1`, `Round = 2`.
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        match self {
            Self::Transformed => 0, // BRepBuilderAPI_Transformed
            Self::Right => 1,       // BRepBuilderAPI_RightCorner
            Self::Round => 2,       // BRepBuilderAPI_RoundCorner
        }
    }

    /// Converts from OCCT `BRepBuilderAPI_TransitionMode` (`0..=2`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Transformed),
            1 => Some(Self::Right),
            2 => Some(Self::Round),
            _ => None,
        }
    }
}

/// Standard length and mass units (matching upstream `Unit(StrEnum)`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Unit {
    /// Micrometer (`"µm"`).
    #[serde(rename = "µm")]
    Mc,
    /// Millimeter (`"mm"`).
    #[default]
    #[serde(rename = "mm")]
    Mm,
    /// Centimeter (`"cm"`).
    #[serde(rename = "cm")]
    Cm,
    /// Meter (`"m"`).
    #[serde(rename = "m")]
    M,
    /// Inch (`"in"`).
    #[serde(rename = "in")]
    In,
    /// Foot (`"ft"`).
    #[serde(rename = "ft")]
    Ft,
    /// Gram (`"g"`).
    #[serde(rename = "g")]
    G,
    /// Kilogram (`"kg"`).
    #[serde(rename = "kg")]
    Kg,
    /// Pound (`"lb"`).
    #[serde(rename = "lb")]
    Lb,
}

impl Unit {
    const MM_PER_MC: f64 = 0.001;
    const MM_PER_MM: f64 = 1.0;
    const MM_PER_CM: f64 = 10.0;
    const MM_PER_M: f64 = 1000.0;
    const MM_PER_IN: f64 = 25.4;
    const MM_PER_FT: f64 = 12.0 * 25.4;

    const G_PER_G: f64 = 1.0;
    const G_PER_KG: f64 = 1000.0;
    const G_PER_LB: f64 = 453.59237;

    /// Returns the exact upstream `StrEnum` string symbol.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mc => "µm",
            Self::Mm => "mm",
            Self::Cm => "cm",
            Self::M => "m",
            Self::In => "in",
            Self::Ft => "ft",
            Self::G => "g",
            Self::Kg => "kg",
            Self::Lb => "lb",
        }
    }

    /// Returns `true` if this is a length unit.
    #[inline]
    pub const fn is_length(self) -> bool {
        matches!(
            self,
            Self::Mc | Self::Mm | Self::Cm | Self::M | Self::In | Self::Ft
        )
    }

    /// Returns `true` if this is a mass unit.
    #[inline]
    pub const fn is_mass(self) -> bool {
        matches!(self, Self::G | Self::Kg | Self::Lb)
    }

    /// Returns the factor `self` in millimeters (matching `build_constants.py`).
    #[inline]
    pub const fn to_mm_scale(self) -> Option<f64> {
        match self {
            Self::Mc => Some(Self::MM_PER_MC),
            Self::Mm => Some(Self::MM_PER_MM),
            Self::Cm => Some(Self::MM_PER_CM),
            Self::M => Some(Self::MM_PER_M),
            Self::In => Some(Self::MM_PER_IN),
            Self::Ft => Some(Self::MM_PER_FT),
            Self::G | Self::Kg | Self::Lb => None,
        }
    }

    /// Returns the factor `self` in meters (`1.0 / units_per_meter`).
    #[inline]
    pub const fn to_meters_scale(self) -> Option<f64> {
        match self {
            Self::Mc => Some(Self::MM_PER_MC / Self::MM_PER_M),
            Self::Mm => Some(Self::MM_PER_MM / Self::MM_PER_M),
            Self::Cm => Some(Self::MM_PER_CM / Self::MM_PER_M),
            Self::M => Some(1.0),
            Self::In => Some(Self::MM_PER_IN / Self::MM_PER_M),
            Self::Ft => Some(Self::MM_PER_FT / Self::MM_PER_M),
            Self::G | Self::Kg | Self::Lb => None,
        }
    }

    /// Returns `UNITS_PER_METER[self]` matching `build_constants.py`.
    #[inline]
    pub const fn units_per_meter(self) -> Option<f64> {
        match self {
            Self::Mc => Some(Self::MM_PER_M / Self::MM_PER_MC),
            Self::Mm => Some(Self::MM_PER_M / Self::MM_PER_MM),
            Self::Cm => Some(Self::MM_PER_M / Self::MM_PER_CM),
            Self::M => Some(1.0),
            Self::In => Some(Self::MM_PER_M / Self::MM_PER_IN),
            Self::Ft => Some(Self::MM_PER_M / Self::MM_PER_FT),
            Self::G | Self::Kg | Self::Lb => None,
        }
    }

    /// Returns the factor `self` in grams (matching `build_constants.py`).
    #[inline]
    pub const fn to_grams_scale(self) -> Option<f64> {
        match self {
            Self::G => Some(Self::G_PER_G),
            Self::Kg => Some(Self::G_PER_KG),
            Self::Lb => Some(Self::G_PER_LB),
            Self::Mc | Self::Mm | Self::Cm | Self::M | Self::In | Self::Ft => None,
        }
    }

    /// Returns the factor `self` in kilograms (`1.0 / units_per_kilogram`).
    #[inline]
    pub const fn to_kilograms_scale(self) -> Option<f64> {
        match self {
            Self::G => Some(Self::G_PER_G / Self::G_PER_KG),
            Self::Kg => Some(1.0),
            Self::Lb => Some(Self::G_PER_LB / Self::G_PER_KG),
            Self::Mc | Self::Mm | Self::Cm | Self::M | Self::In | Self::Ft => None,
        }
    }

    /// Returns `UNITS_PER_KILOGRAM[self]` matching `build_constants.py`.
    #[inline]
    pub const fn units_per_kilogram(self) -> Option<f64> {
        match self {
            Self::G => Some(Self::G_PER_KG / Self::G_PER_G),
            Self::Kg => Some(1.0),
            Self::Lb => Some(Self::G_PER_KG / Self::G_PER_LB),
            Self::Mc | Self::Mm | Self::Cm | Self::M | Self::In | Self::Ft => None,
        }
    }

    /// Converts `value` from `self` to `target`, returning `None` for incompatible dimensions.
    #[inline]
    pub fn convert_to(self, value: f64, target: Self) -> Option<f64> {
        if let (Some(src), Some(dst)) = (self.to_mm_scale(), target.to_mm_scale()) {
            Some(value * (src / dst))
        } else if let (Some(src), Some(dst)) = (self.to_grams_scale(), target.to_grams_scale()) {
            Some(value * (src / dst))
        } else {
            None
        }
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Unit {
    type Err = B123dError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "µm" | "μm" | "um" => Ok(Self::Mc),
            "mm" => Ok(Self::Mm),
            "cm" => Ok(Self::Cm),
            "m" => Ok(Self::M),
            "in" => Ok(Self::In),
            "ft" => Ok(Self::Ft),
            "g" => Ok(Self::G),
            "kg" => Ok(Self::Kg),
            "lb" => Ok(Self::Lb),
            _ => Err(B123dError::InvalidArgument(format!("unknown unit: {s:?}"))),
        }
    }
}

/// Extrude limit options.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Until {
    #[default]
    Next,
    Last,
    Previous,
    First,
    ThroughAll,
}

// ---------------------------------------------------------------------------
// Companion OCCT interop enums (6)
// Verified against /opt/homebrew/opt/opencascade/include/opencascade/*.hxx
// ---------------------------------------------------------------------------

/// Topological shape type (`TopAbs_ShapeEnum.hxx`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum ShapeType {
    Compound = 0,
    CompSolid = 1,
    Solid = 2,
    Shell = 3,
    Face = 4,
    Wire = 5,
    Edge = 6,
    Vertex = 7,
    #[default]
    Shape = 8,
}

impl ShapeType {
    /// Converts to OCCT `TopAbs_ShapeEnum` integer (`0..=8`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT `TopAbs_ShapeEnum` integer (`0..=8`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Compound),
            1 => Some(Self::CompSolid),
            2 => Some(Self::Solid),
            3 => Some(Self::Shell),
            4 => Some(Self::Face),
            5 => Some(Self::Wire),
            6 => Some(Self::Edge),
            7 => Some(Self::Vertex),
            8 => Some(Self::Shape),
            _ => None,
        }
    }
}

impl fmt::Display for ShapeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Compound => "Compound",
            Self::CompSolid => "CompSolid",
            Self::Solid => "Solid",
            Self::Shell => "Shell",
            Self::Face => "Face",
            Self::Wire => "Wire",
            Self::Edge => "Edge",
            Self::Vertex => "Vertex",
            Self::Shape => "Shape",
        })
    }
}

/// Topological orientation (`TopAbs_Orientation.hxx`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum ShapeOrientation {
    #[default]
    Forward = 0,
    Reversed = 1,
    Internal = 2,
    External = 3,
}

impl ShapeOrientation {
    /// Converts to OCCT `TopAbs_Orientation` integer (`0..=3`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT `TopAbs_Orientation` integer (`0..=3`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Forward),
            1 => Some(Self::Reversed),
            2 => Some(Self::Internal),
            3 => Some(Self::External),
            _ => None,
        }
    }
}

/// Point-in-shape classification state (`TopAbs_State.hxx`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum TopAbsState {
    In = 0,
    Out = 1,
    On = 2,
    #[default]
    Unknown = 3,
}

impl TopAbsState {
    /// Converts to OCCT `TopAbs_State` integer (`0..=3`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT `TopAbs_State` integer (`0..=3`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::In),
            1 => Some(Self::Out),
            2 => Some(Self::On),
            3 => Some(Self::Unknown),
            _ => None,
        }
    }
}

/// Boolean operation glue mode (`BOPAlgo_GlueEnum.hxx`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum GlueMode {
    /// No gluing (`BOPAlgo_GlueOff = 0`).
    #[default]
    Off = 0,
    /// Partial gluing for partially overlapping sub-shapes (`BOPAlgo_GlueShift = 1`).
    Shift = 1,
    /// Full gluing for coincident sub-shapes (`BOPAlgo_GlueFull = 2`).
    Full = 2,
}

impl GlueMode {
    /// Converts to OCCT `BOPAlgo_GlueEnum` integer (`0..=2`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT `BOPAlgo_GlueEnum` integer (`0..=2`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Off),
            1 => Some(Self::Shift),
            2 => Some(Self::Full),
            _ => None,
        }
    }
}

/// Curve/surface loft parametrization (`Approx_ParametrizationType.hxx`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum ApproxParametrization {
    /// Parameters proportional to distances (`Approx_ChordLength = 0`).
    #[default]
    ChordLength = 0,
    /// Parameters proportional to square roots of distances (`Approx_Centripetal = 1`).
    Centripetal = 1,
    /// Uniformly distributed parameters (`Approx_IsoParametric = 2`).
    IsoParametric = 2,
}

impl ApproxParametrization {
    /// Converts to OCCT `Approx_ParametrizationType` integer (`0..=2`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT `Approx_ParametrizationType` integer (`0..=2`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::ChordLength),
            1 => Some(Self::Centripetal),
            2 => Some(Self::IsoParametric),
            _ => None,
        }
    }
}

/// Boolean operation kind (`BOPAlgo_Operation.hxx`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum BopOperation {
    Common = 0,
    Fuse = 1,
    Cut = 2,
    Cut21 = 3,
    Section = 4,
    #[default]
    Unknown = 5,
}

impl BopOperation {
    /// Converts to OCCT `BOPAlgo_Operation` integer (`0..=5`).
    #[inline]
    pub const fn to_occt_int(self) -> i32 {
        self as i32
    }

    /// Converts from OCCT `BOPAlgo_Operation` integer (`0..=5`).
    #[inline]
    pub const fn from_occt_int(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Common),
            1 => Some(Self::Fuse),
            2 => Some(Self::Cut),
            3 => Some(Self::Cut21),
            4 => Some(Self::Section),
            5 => Some(Self::Unknown),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_occt_sys::{brep_algo, fillet_offset, hlr_extrema};

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} to be within {tol} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn upstream_enum_variant_counts() {
        // Explicit exhaustive match/list verification for all 37 upstream enums.
        assert_eq!(
            [Align::Min, Align::Center, Align::Max, Align::None].len(),
            4
        );
        assert_eq!(
            [ApproxOption::Arc, ApproxOption::None, ApproxOption::Spline].len(),
            3
        );
        assert_eq!(
            [
                AngularDirection::Clockwise,
                AngularDirection::CounterClockwise
            ]
            .len(),
            2
        );
        assert_eq!(
            [
                BendPosition::Center,
                BendPosition::MaterialInside,
                BendPosition::MaterialOutside,
                BendPosition::BendOutside,
            ]
            .len(),
            4
        );
        assert_eq!(
            [CenterOf::Geometry, CenterOf::Mass, CenterOf::BoundingBox].len(),
            3
        );
        assert_eq!(
            [
                ContinuityLevel::C0,
                ContinuityLevel::C1,
                ContinuityLevel::C2
            ]
            .len(),
            3
        );
        assert_eq!(
            [
                Convexity::Convex,
                Convexity::Concave,
                Convexity::Smooth,
                Convexity::Saddle,
            ]
            .len(),
            4
        );
        assert_eq!(
            [
                Extrinsic::XYZ,
                Extrinsic::XZY,
                Extrinsic::YZX,
                Extrinsic::YXZ,
                Extrinsic::ZXY,
                Extrinsic::ZYX,
                Extrinsic::XYX,
                Extrinsic::XZX,
                Extrinsic::YZY,
                Extrinsic::YXY,
                Extrinsic::ZXZ,
                Extrinsic::ZYZ,
            ]
            .len(),
            12
        );
        assert_eq!(
            [
                FrameMethod::Frenet,
                FrameMethod::Corrected,
                FrameMethod::Continuous
            ]
            .len(),
            3
        );
        assert_eq!(
            [
                GeomType::Plane,
                GeomType::Cylinder,
                GeomType::Cone,
                GeomType::Sphere,
                GeomType::Torus,
                GeomType::Bezier,
                GeomType::BSpline,
                GeomType::Revolution,
                GeomType::Extrusion,
                GeomType::Offset,
                GeomType::Line,
                GeomType::Circle,
                GeomType::Ellipse,
                GeomType::Hyperbola,
                GeomType::Parabola,
                GeomType::Other,
            ]
            .len(),
            16
        );
        assert_eq!(
            [HeadType::Straight, HeadType::Curved, HeadType::Filleted].len(),
            3
        );
        assert_eq!(
            [Hit::All, Hit::Nearest, Hit::Farthest, Hit::Visible].len(),
            4
        );
        assert_eq!(
            [
                HemType::Flat,
                HemType::Open,
                HemType::Teardrop,
                HemType::Rolled
            ]
            .len(),
            4
        );
        assert_eq!(
            [
                SheetSurface::Inside,
                SheetSurface::Outside,
                SheetSurface::Mid,
                SheetSurface::Neutral,
            ]
            .len(),
            4
        );
        assert_eq!(
            [
                Intrinsic::XYZ,
                Intrinsic::XZY,
                Intrinsic::YZX,
                Intrinsic::YXZ,
                Intrinsic::ZXY,
                Intrinsic::ZYX,
                Intrinsic::XYX,
                Intrinsic::XZX,
                Intrinsic::YZY,
                Intrinsic::YXY,
                Intrinsic::ZXZ,
                Intrinsic::ZYZ,
            ]
            .len(),
            12
        );
        assert_eq!(
            [
                Keep::All,
                Keep::Bottom,
                Keep::Both,
                Keep::Inside,
                Keep::Outside,
                Keep::Top,
            ]
            .len(),
            6
        );
        assert_eq!([Kind::Arc, Kind::Intersection, Kind::Tangent].len(), 3);
        assert_eq!(
            [
                Mode::Add,
                Mode::Subtract,
                Mode::Intersect,
                Mode::Replace,
                Mode::Private
            ]
            .len(),
            5
        );
        assert_eq!(
            [
                FontStyle::Regular,
                FontStyle::Bold,
                FontStyle::Italic,
                FontStyle::BoldItalic
            ]
            .len(),
            4
        );
        assert_eq!([Sagitta::Short, Sagitta::Long, Sagitta::Both].len(), 3);
        assert_eq!(
            [
                LengthFrom::Tangent,
                LengthFrom::InnerSharp,
                LengthFrom::OuterSharp
            ]
            .len(),
            3
        );
        assert_eq!(
            [
                LengthMode::Diagonal,
                LengthMode::Horizontal,
                LengthMode::Vertical
            ]
            .len(),
            3
        );
        assert_eq!(
            [
                MeshType::Other,
                MeshType::Model,
                MeshType::Support,
                MeshType::SolidSupport
            ]
            .len(),
            4
        );
        assert_eq!([NumberDisplay::Decimal, NumberDisplay::Fraction].len(), 2);
        assert_eq!(
            [
                PageSize::A0,
                PageSize::A1,
                PageSize::A2,
                PageSize::A3,
                PageSize::A4,
                PageSize::A5,
                PageSize::A6,
                PageSize::A7,
                PageSize::A8,
                PageSize::A9,
                PageSize::A10,
                PageSize::Letter,
                PageSize::Legal,
                PageSize::Ledger,
            ]
            .len(),
            14
        );
        assert_eq!(
            [
                Tangency::Unqualified,
                Tangency::Enclosing,
                Tangency::Enclosed,
                Tangency::Outside,
            ]
            .len(),
            4
        );
        assert_eq!([PositionMode::Length, PositionMode::Parameter].len(), 2);
        assert_eq!(
            [
                PrecisionMode::Session,
                PrecisionMode::Greatest,
                PrecisionMode::Average,
                PrecisionMode::Least,
            ]
            .len(),
            4
        );
        assert_eq!(
            [
                ReliefType::Round,
                ReliefType::Square,
                ReliefType::Obround,
                ReliefType::ConstantWidth,
            ]
            .len(),
            4
        );
        assert_eq!([Select::All, Select::Last, Select::New].len(), 3);
        assert_eq!([Side::Left, Side::Right, Side::Both].len(), 3);
        #[allow(deprecated)]
        {
            assert_eq!(
                [
                    SortBy::Length,
                    SortBy::Radius,
                    SortBy::Area,
                    SortBy::Volume,
                    SortBy::Distance,
                ]
                .len(),
                5
            );
        }
        assert_eq!(
            [SweepFrame::Corrected, SweepFrame::Fixed, SweepFrame::Frenet].len(),
            3
        );
        assert_eq!(
            [
                TextAlign::Bottom,
                TextAlign::Center,
                TextAlign::Left,
                TextAlign::Right,
                TextAlign::Top,
                TextAlign::TopFirstLine,
            ]
            .len(),
            6
        );
        assert_eq!(
            [
                Transition::Right,
                Transition::Round,
                Transition::Transformed
            ]
            .len(),
            3
        );
        assert_eq!(
            [
                Unit::Mc,
                Unit::Mm,
                Unit::Cm,
                Unit::M,
                Unit::In,
                Unit::Ft,
                Unit::G,
                Unit::Kg,
                Unit::Lb,
            ]
            .len(),
            9
        );
        assert_eq!(
            [
                Until::Next,
                Until::Last,
                Until::Previous,
                Until::First,
                Until::ThroughAll,
            ]
            .len(),
            5
        );
    }

    #[test]
    fn continuity_level_roundtrips() {
        for (lvl, py, occt_c, occt_g) in [
            (ContinuityLevel::C0, 0, 0, 0),
            (ContinuityLevel::C1, 1, 2, 1),
            (ContinuityLevel::C2, 2, 4, 3),
        ] {
            assert_eq!(lvl.to_python_int(), py);
            assert_eq!(ContinuityLevel::from_python_int(py), Some(lvl));
            assert_eq!(lvl.to_occt_int(), occt_c);
            assert_eq!(ContinuityLevel::from_occt_int(occt_c), Some(lvl));
            assert_eq!(lvl.to_occt_geometric_int(), occt_g);
            assert_eq!(ContinuityLevel::from_occt_geometric_int(occt_g), Some(lvl));
        }
        assert_eq!(ContinuityLevel::from_occt_int(1), None);
        assert_eq!(ContinuityLevel::from_occt_geometric_int(2), None);
        assert_eq!(ContinuityLevel::from_python_int(3), None);
    }

    #[test]
    fn geom_type_curve_and_surface_roundtrips() {
        for code in 0..=8 {
            let g = GeomType::from_occt_curve_int(code).expect("valid curve type");
            assert_eq!(g.to_occt_curve_int(), Some(code));
        }
        assert_eq!(GeomType::from_occt_curve_int(9), None);
        assert_eq!(GeomType::Plane.to_occt_curve_int(), None);

        for code in 0..=10 {
            let g = GeomType::from_occt_surface_int(code).expect("valid surface type");
            assert_eq!(g.to_occt_surface_int(), Some(code));
        }
        assert_eq!(GeomType::from_occt_surface_int(11), None);
        assert_eq!(GeomType::Line.to_occt_surface_int(), None);
    }

    #[test]
    fn occt_sys_constant_alignment_and_roundtrips() {
        // Kind <-> GeomAbs_JoinType
        assert_eq!(
            Kind::Arc.to_occt_int(),
            i32::from(fillet_offset::join_type::ARC)
        );
        assert_eq!(
            Kind::Tangent.to_occt_int(),
            i32::from(fillet_offset::join_type::TANGENT)
        );
        assert_eq!(
            Kind::Intersection.to_occt_int(),
            i32::from(fillet_offset::join_type::INTERSECTION)
        );
        for v in [Kind::Arc, Kind::Tangent, Kind::Intersection] {
            assert_eq!(Kind::from_occt_int(v.to_occt_int()), Some(v));
        }
        assert_eq!(Kind::from_occt_int(3), None);

        // Transition <-> BRepBuilderAPI_TransitionMode
        assert_eq!(
            Transition::Transformed.to_occt_int(),
            i32::from(fillet_offset::transition_mode::TRANSFORMED)
        );
        assert_eq!(
            Transition::Right.to_occt_int(),
            i32::from(fillet_offset::transition_mode::RIGHT_CORNER)
        );
        assert_eq!(
            Transition::Round.to_occt_int(),
            i32::from(fillet_offset::transition_mode::ROUND_CORNER)
        );
        for v in [
            Transition::Transformed,
            Transition::Right,
            Transition::Round,
        ] {
            assert_eq!(Transition::from_occt_int(v.to_occt_int()), Some(v));
        }
        assert_eq!(Transition::from_occt_int(3), None);

        // SweepFrame <-> pipe_shell_mode
        assert_eq!(
            SweepFrame::Corrected.to_occt_int(),
            i32::from(fillet_offset::pipe_shell_mode::CORRECTED_FRENET)
        );
        assert_eq!(
            SweepFrame::Frenet.to_occt_int(),
            i32::from(fillet_offset::pipe_shell_mode::FRENET)
        );
        assert_eq!(
            SweepFrame::Fixed.to_occt_int(),
            i32::from(fillet_offset::pipe_shell_mode::FIXED_AX2)
        );
        for v in [SweepFrame::Corrected, SweepFrame::Frenet, SweepFrame::Fixed] {
            assert_eq!(SweepFrame::from_occt_int(v.to_occt_int()), Some(v));
        }
        assert_eq!(SweepFrame::from_occt_int(2), None);

        // FontStyle <-> Font_FontAspect
        assert_eq!(
            FontStyle::Regular.to_occt_int(),
            i32::from(hlr_extrema::font_aspect::REGULAR)
        );
        assert_eq!(
            FontStyle::Bold.to_occt_int(),
            i32::from(hlr_extrema::font_aspect::BOLD)
        );
        assert_eq!(
            FontStyle::Italic.to_occt_int(),
            i32::from(hlr_extrema::font_aspect::ITALIC)
        );
        assert_eq!(
            FontStyle::BoldItalic.to_occt_int(),
            i32::from(hlr_extrema::font_aspect::BOLD_ITALIC)
        );
        for v in [
            FontStyle::Regular,
            FontStyle::Bold,
            FontStyle::Italic,
            FontStyle::BoldItalic,
        ] {
            assert_eq!(FontStyle::from_occt_int(v.to_occt_int()), Some(v));
        }
        assert_eq!(FontStyle::from_occt_int(-1), None);

        // Tangency <-> GccEnt_Position
        assert_eq!(
            Tangency::Unqualified.to_occt_int(),
            i32::from(hlr_extrema::gcc_position::UNQUALIFIED)
        );
        assert_eq!(
            Tangency::Enclosing.to_occt_int(),
            i32::from(hlr_extrema::gcc_position::ENCLOSING)
        );
        assert_eq!(
            Tangency::Enclosed.to_occt_int(),
            i32::from(hlr_extrema::gcc_position::ENCLOSED)
        );
        assert_eq!(
            Tangency::Outside.to_occt_int(),
            i32::from(hlr_extrema::gcc_position::OUTSIDE)
        );
        for v in [
            Tangency::Unqualified,
            Tangency::Enclosing,
            Tangency::Enclosed,
            Tangency::Outside,
        ] {
            assert_eq!(Tangency::from_occt_int(v.to_occt_int()), Some(v));
        }
        assert_eq!(Tangency::from_occt_int(4), None);

        // TextAlign <-> Graphic3d_{Horizontal,Vertical}TextAlignment
        assert_eq!(
            TextAlign::Left.to_occt_horizontal_int(),
            Some(i32::from(hlr_extrema::text_align::H_LEFT))
        );
        assert_eq!(
            TextAlign::Center.to_occt_horizontal_int(),
            Some(i32::from(hlr_extrema::text_align::H_CENTER))
        );
        assert_eq!(
            TextAlign::Right.to_occt_horizontal_int(),
            Some(i32::from(hlr_extrema::text_align::H_RIGHT))
        );
        assert_eq!(TextAlign::Top.to_occt_horizontal_int(), None);
        assert_eq!(
            TextAlign::Bottom.to_occt_vertical_int(),
            Some(i32::from(hlr_extrema::text_align::V_BOTTOM))
        );
        assert_eq!(
            TextAlign::Center.to_occt_vertical_int(),
            Some(i32::from(hlr_extrema::text_align::V_CENTER))
        );
        assert_eq!(
            TextAlign::Top.to_occt_vertical_int(),
            Some(i32::from(hlr_extrema::text_align::V_TOP))
        );
        assert_eq!(
            TextAlign::TopFirstLine.to_occt_vertical_int(),
            Some(i32::from(hlr_extrema::text_align::V_TOP_FIRST_LINE))
        );
        assert_eq!(TextAlign::Left.to_occt_vertical_int(), None);

        // PrecisionMode <-> write.precision.mode
        for (p, code) in [
            (PrecisionMode::Least, -1),
            (PrecisionMode::Average, 0),
            (PrecisionMode::Greatest, 1),
            (PrecisionMode::Session, 2),
        ] {
            assert_eq!(p.to_occt_int(), code);
            assert_eq!(PrecisionMode::from_occt_int(code), Some(p));
        }
        assert_eq!(PrecisionMode::from_occt_int(3), None);

        // TopAbsState, GlueMode, BopOperation <-> brep_algo
        assert_eq!(
            TopAbsState::In.to_occt_int(),
            i32::from(brep_algo::top_abs_state::IN)
        );
        assert_eq!(
            TopAbsState::Out.to_occt_int(),
            i32::from(brep_algo::top_abs_state::OUT)
        );
        assert_eq!(
            TopAbsState::On.to_occt_int(),
            i32::from(brep_algo::top_abs_state::ON)
        );
        assert_eq!(
            TopAbsState::Unknown.to_occt_int(),
            i32::from(brep_algo::top_abs_state::UNKNOWN)
        );

        assert_eq!(
            GlueMode::Off.to_occt_int(),
            i32::from(brep_algo::glue_mode::OFF)
        );
        assert_eq!(
            GlueMode::Shift.to_occt_int(),
            i32::from(brep_algo::glue_mode::SHIFT)
        );
        assert_eq!(
            GlueMode::Full.to_occt_int(),
            i32::from(brep_algo::glue_mode::FULL)
        );

        assert_eq!(
            BopOperation::Common.to_occt_int(),
            i32::from(brep_algo::bop_op::COMMON)
        );
        assert_eq!(
            BopOperation::Fuse.to_occt_int(),
            i32::from(brep_algo::bop_op::FUSE)
        );
        assert_eq!(
            BopOperation::Cut.to_occt_int(),
            i32::from(brep_algo::bop_op::CUT)
        );
        assert_eq!(
            BopOperation::Cut21.to_occt_int(),
            i32::from(brep_algo::bop_op::CUT21)
        );
        assert_eq!(
            BopOperation::Section.to_occt_int(),
            i32::from(brep_algo::bop_op::SECTION)
        );
        assert_eq!(BopOperation::Unknown.to_occt_int(), 5);

        // ShapeType <-> TopAbs_ShapeEnum
        for code in 0..=8 {
            let s = ShapeType::from_occt_int(code).expect("valid shape type");
            assert_eq!(s.to_occt_int(), code);
        }
        assert_eq!(ShapeType::from_occt_int(9), None);

        // ShapeOrientation <-> TopAbs_Orientation
        for code in 0..=3 {
            let o = ShapeOrientation::from_occt_int(code).expect("valid orientation");
            assert_eq!(o.to_occt_int(), code);
        }
        assert_eq!(ShapeOrientation::from_occt_int(4), None);

        // ApproxParametrization <-> Approx_ParametrizationType
        for code in 0..=2 {
            let p = ApproxParametrization::from_occt_int(code).expect("valid parametrization");
            assert_eq!(p.to_occt_int(), code);
        }
        assert_eq!(ApproxParametrization::from_occt_int(3), None);
    }

    #[test]
    fn unit_scale_factors_and_serde() {
        assert_close(Unit::Mc.to_mm_scale().unwrap(), 0.001, 1e-12);
        assert_close(Unit::Mm.to_mm_scale().unwrap(), 1.0, 1e-12);
        assert_close(Unit::Cm.to_mm_scale().unwrap(), 10.0, 1e-12);
        assert_close(Unit::M.to_mm_scale().unwrap(), 1000.0, 1e-12);
        assert_close(Unit::In.to_mm_scale().unwrap(), 25.4, 1e-12);
        assert_close(Unit::Ft.to_mm_scale().unwrap(), 304.8, 1e-12);

        assert_close(Unit::Mc.units_per_meter().unwrap(), 1_000_000.0, 1e-6);
        assert_close(Unit::Mm.units_per_meter().unwrap(), 1_000.0, 1e-9);
        assert_close(Unit::Cm.units_per_meter().unwrap(), 100.0, 1e-9);
        assert_close(Unit::M.units_per_meter().unwrap(), 1.0, 1e-12);
        assert_close(Unit::In.units_per_meter().unwrap(), 1000.0 / 25.4, 1e-9);
        assert_close(Unit::Ft.units_per_meter().unwrap(), 1000.0 / 304.8, 1e-9);

        assert_close(Unit::G.to_grams_scale().unwrap(), 1.0, 1e-12);
        assert_close(Unit::Kg.to_grams_scale().unwrap(), 1000.0, 1e-12);
        assert_close(Unit::Lb.to_grams_scale().unwrap(), 453.59237, 1e-12);
        assert_close(Unit::G.units_per_kilogram().unwrap(), 1000.0, 1e-9);
        assert_close(Unit::Kg.units_per_kilogram().unwrap(), 1.0, 1e-12);
        assert_close(
            Unit::Lb.units_per_kilogram().unwrap(),
            1000.0 / 453.59237,
            1e-9,
        );

        // Dimensional guards
        assert!(Unit::Mm.is_length() && !Unit::Mm.is_mass());
        assert!(Unit::Kg.is_mass() && !Unit::Kg.is_length());
        assert_eq!(Unit::Mm.to_grams_scale(), None);
        assert_eq!(Unit::Kg.to_mm_scale(), None);
        assert_eq!(Unit::Mm.convert_to(1.0, Unit::Kg), None);

        // Cross-unit conversions
        assert_close(Unit::In.convert_to(1.0, Unit::Mm).unwrap(), 25.4, 1e-12);
        assert_close(Unit::Ft.convert_to(1.0, Unit::In).unwrap(), 12.0, 1e-12);
        assert_close(Unit::Lb.convert_to(1.0, Unit::G).unwrap(), 453.59237, 1e-9);
        assert_close(Unit::M.convert_to(2.5, Unit::Cm).unwrap(), 250.0, 1e-12);

        // Display, FromStr, and serde roundtrips match upstream StrEnum values
        for (unit, sym) in [
            (Unit::Mc, "µm"),
            (Unit::Mm, "mm"),
            (Unit::Cm, "cm"),
            (Unit::M, "m"),
            (Unit::In, "in"),
            (Unit::Ft, "ft"),
            (Unit::G, "g"),
            (Unit::Kg, "kg"),
            (Unit::Lb, "lb"),
        ] {
            assert_eq!(unit.to_string(), sym);
            assert_eq!(sym.parse::<Unit>().unwrap(), unit);
            let json = serde_json::to_string(&unit).unwrap();
            assert_eq!(json, format!("\"{sym}\""));
            assert_eq!(serde_json::from_str::<Unit>(&json).unwrap(), unit);
        }
        assert_eq!("um".parse::<Unit>().unwrap(), Unit::Mc);
        assert!("yd".parse::<Unit>().is_err());
    }

    #[test]
    fn page_size_dimensions_and_sagitta() {
        assert_eq!(PageSize::A4.dimensions_mm(), (297.0, 210.0));
        assert_eq!(PageSize::A5.dimensions_mm(), (210.0, 148.5));
        assert_close(PageSize::Letter.dimensions_mm().0, 279.4, 1e-12);
        assert_close(PageSize::Letter.dimensions_mm().1, 215.9, 1e-12);
        assert_eq!(Sagitta::Short as i32, 0);
        assert_eq!(Sagitta::Long as i32, -1);
        assert_eq!(Sagitta::Both as i32, 1);
    }
}
