//! 3D B-Rep topology operations, volumetric properties, and shared option
//! structures for `b123d-topology`.
//!
//! Mirrors upstream `build123d/topology/three_d.py`, split into focused
//! submodules:
//!
//! - [`mixin_3d`]: [`Mixin3D`] trait, [`PrincipalProperties`], [`SplitResult`],
//!   and the core `impl Mixin3D for Solid`.
//! - `solid`, `solid_factories`, `solid_ops` (Wave 2B).

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{ApproxParametrization, ContinuityLevel, Kind, SweepFrame, Transition};
use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::fillet_offset::{
    self, contact_type,
    ffi::{PipeShellOptions, ThruSectionsOptions},
    fillet_shape, pipe_shell_mode,
};

pub mod mixin_3d;
pub mod solid;
pub mod solid_factories;
pub mod solid_ops;

pub use mixin_3d::{Mixin3D, PrincipalProperties, SplitResult};

// ---------------------------------------------------------------------------
// Shared 3D operation option types
// ---------------------------------------------------------------------------

/// Cross-sectional profile shape for 3D fillets (`ChFi3d_FilletShape`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FilletShape {
    /// Exact rational circular arc (`ChFi3d_Rational = 0`).
    #[default]
    Rational,
    /// Quasi-angular approximation (`ChFi3d_QuasiAngular = 1`).
    QuasiAngular,
    /// Polynomial approximation (`ChFi3d_Polynomial = 2`).
    Polynomial,
}

impl FilletShape {
    /// Convert to the OCCT `ChFi3d_FilletShape` discriminant used by `b123d-occt-sys`.
    #[inline]
    pub const fn to_occt_u8(self) -> u8 {
        match self {
            Self::Rational => fillet_shape::RATIONAL,
            Self::QuasiAngular => fillet_shape::QUASI_ANGULAR,
            Self::Polynomial => fillet_shape::POLYNOMIAL,
        }
    }
}

/// Configuration options for 3D edge fillet operations (`BRepFilletAPI_MakeFillet`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilletOptions {
    /// Constant fillet radius (must be strictly positive).
    pub radius: f64,
    /// Fillet surface profile law (`ChFi3d_FilletShape`).
    pub fillet_shape: FilletShape,
    /// Check output vertex tolerances against upstream issue #1621 heuristics
    /// (`largest_out > max(radius / 10, 10 * largest_in)`).
    pub check_tolerance: bool,
    /// Validate the resulting shape via `BRepCheck_Analyzer`.
    pub validate: bool,
}

impl FilletOptions {
    /// Create constant-radius [`FilletOptions`] with default validation enabled.
    #[inline]
    pub const fn new(radius: f64) -> Self {
        Self {
            radius,
            fillet_shape: FilletShape::Rational,
            check_tolerance: true,
            validate: true,
        }
    }

    /// Set the fillet surface profile shape.
    #[inline]
    pub const fn with_fillet_shape(mut self, fillet_shape: FilletShape) -> Self {
        self.fillet_shape = fillet_shape;
        self
    }

    /// Enable or disable the post-fillet vertex tolerance guard.
    #[inline]
    pub const fn with_check_tolerance(mut self, check_tolerance: bool) -> Self {
        self.check_tolerance = check_tolerance;
        self
    }

    /// Enable or disable `BRepCheck_Analyzer` validation on the output shape.
    #[inline]
    pub const fn with_validate(mut self, validate: bool) -> Self {
        self.validate = validate;
        self
    }
}

impl Default for FilletOptions {
    #[inline]
    fn default() -> Self {
        Self::new(1.0)
    }
}

/// Configuration options for 3D edge chamfer operations (`BRepFilletAPI_MakeChamfer`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChamferOptions {
    /// Primary chamfer distance along the reference face (must be `> 0`).
    pub length: f64,
    /// Optional secondary chamfer distance for asymmetric two-distance chamfers.
    /// Mutually exclusive with [`Self::angle_deg`].
    pub length2: Option<f64>,
    /// Optional chamfer angle in **degrees** (`0 < angle_deg < 90`) for
    /// distance-angle chamfers. Mutually exclusive with [`Self::length2`].
    pub angle_deg: Option<f64>,
    /// Validate the resulting shape via `BRepCheck_Analyzer`.
    pub validate: bool,
}

impl ChamferOptions {
    /// Create symmetric chamfer options with equal setback `length`.
    #[inline]
    pub const fn symmetric(length: f64) -> Self {
        Self {
            length,
            length2: None,
            angle_deg: None,
            validate: true,
        }
    }

    /// Create asymmetric two-distance chamfer options `(length, length2)`.
    #[inline]
    pub const fn asymmetric(length: f64, length2: f64) -> Self {
        Self {
            length,
            length2: Some(length2),
            angle_deg: None,
            validate: true,
        }
    }

    /// Create distance-angle chamfer options (`distance`, `angle_deg` in degrees).
    #[inline]
    pub const fn distance_angle(distance: f64, angle_deg: f64) -> Self {
        Self {
            length: distance,
            length2: None,
            angle_deg: Some(angle_deg),
            validate: true,
        }
    }

    /// Enable or disable `BRepCheck_Analyzer` validation on the output shape.
    #[inline]
    pub const fn with_validate(mut self, validate: bool) -> Self {
        self.validate = validate;
        self
    }
}

impl Default for ChamferOptions {
    #[inline]
    fn default() -> Self {
        Self::symmetric(1.0)
    }
}

/// Configuration options for 3D draft-angle operations (`BRepOffsetAPI_DraftAngle`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftOptions {
    /// Neutral plane defining the stationary intersection line and default pull direction.
    pub neutral_plane: Plane,
    /// Draft angle in **degrees** (strictly within `(-90, 90)`).
    pub angle_deg: f64,
    /// Optional override for the mold pull direction; defaults to `neutral_plane.z_dir`.
    pub pull_direction: Option<Vector>,
    /// OCCT `Flag` argument passed to `BRepOffsetAPI_DraftAngle::Add` (defaults to `true`).
    pub check_internal: bool,
    /// Verify upfront that every input face is planar, cylindrical, or conical.
    pub validate_geom_type: bool,
}

impl DraftOptions {
    /// Create [`DraftOptions`] with `neutral_plane` and `angle_deg` (degrees).
    #[inline]
    pub const fn new(neutral_plane: Plane, angle_deg: f64) -> Self {
        Self {
            neutral_plane,
            angle_deg,
            pull_direction: None,
            check_internal: true,
            validate_geom_type: true,
        }
    }

    /// Override the pull direction independently of `neutral_plane.z_dir`.
    #[inline]
    pub fn with_pull_direction(mut self, direction: impl VectorLike) -> Self {
        self.pull_direction = Some(direction.to_vector());
        self
    }

    /// Set the OCCT `Flag` argument for `BRepOffsetAPI_DraftAngle::Add`.
    #[inline]
    pub const fn with_check_internal(mut self, check_internal: bool) -> Self {
        self.check_internal = check_internal;
        self
    }

    /// Enable or disable pre-validation of face surface types (`Plane | Cylinder | Cone`).
    #[inline]
    pub const fn with_validate_geom_type(mut self, validate_geom_type: bool) -> Self {
        self.validate_geom_type = validate_geom_type;
        self
    }
}

impl Default for DraftOptions {
    #[inline]
    fn default() -> Self {
        Self::new(Plane::XY, 0.0)
    }
}

/// Configuration options for 3D shelling / hollowing (`BRepOffsetAPI_MakeThickSolid`)
/// and 3D offsetting (`BRepOffsetAPI_MakeOffsetShape`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShellOptions {
    /// Wall thickness or offset distance: positive offsets outwards, negative inwards.
    pub thickness: f64,
    /// Modeling tolerance (matches upstream default `0.0001`).
    pub tolerance: f64,
    /// Corner join strategy (`Kind::Arc` or `Kind::Intersection`; `Kind::Tangent` is unsupported).
    pub kind: Kind,
    /// Enable full intersection resolution between offset faces.
    pub intersection: bool,
    /// Enable self-intersection checks in OCCT's offset engine.
    pub self_intersection: bool,
    /// Remove internal edges after joining (`true` for `offset_3d`, `false` for `hollow`).
    pub remove_internal_edges: bool,
    /// Use OCCT's fast simple-offset path (`MakeThickSolidBySimple` / `PerformBySimple`)
    /// when no opening faces are removed.
    pub simple: bool,
}

impl ShellOptions {
    /// Create [`ShellOptions`] with the given `thickness` and upstream defaults.
    #[inline]
    pub const fn new(thickness: f64) -> Self {
        Self {
            thickness,
            tolerance: 1.0e-4,
            kind: Kind::Arc,
            intersection: true,
            self_intersection: false,
            remove_internal_edges: true,
            simple: false,
        }
    }

    /// Set the modeling tolerance.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Set the corner join kind (`Kind::Arc` or `Kind::Intersection`).
    #[inline]
    pub const fn with_kind(mut self, kind: Kind) -> Self {
        self.kind = kind;
        self
    }

    /// Enable or disable removal of internal edges.
    #[inline]
    pub const fn with_remove_internal_edges(mut self, remove: bool) -> Self {
        self.remove_internal_edges = remove;
        self
    }

    /// Enable or disable the simple (no-join) offset algorithm.
    #[inline]
    pub const fn with_simple(mut self, simple: bool) -> Self {
        self.simple = simple;
        self
    }
}

impl Default for ShellOptions {
    #[inline]
    fn default() -> Self {
        Self::new(-1.0)
    }
}

/// Configuration options for 3D lofting (`BRepOffsetAPI_ThruSections`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoftOptions {
    /// Build a closed solid (`true`) or an open shell (`false`).
    pub is_solid: bool,
    /// Generate ruled surfaces between consecutive profiles (`true`) or smooth B-splines (`false`).
    pub ruled: bool,
    /// 3D approximation precision (defaults to `TOLERANCE = 1e-6`).
    pub precision: f64,
    /// Adjust profile start vertices and orientations for compatibility.
    pub check_compatibility: bool,
    /// Enable approximation smoothing (`SetSmoothing`).
    pub use_smoothing: bool,
    /// Surface continuity across sections.
    pub continuity: ContinuityLevel,
    /// Parametrization strategy across sections.
    pub parametrization: ApproxParametrization,
    /// Maximum U degree (`<= 0` leaves OCCT default).
    pub max_degree: i32,
    /// Allow OCCT to mutate input profiles (`SetMutableInput`).
    pub mutable_input: bool,
}

impl LoftOptions {
    /// Create [`LoftOptions`] with solid output and optional ruled mode.
    #[inline]
    pub const fn new(ruled: bool) -> Self {
        Self {
            is_solid: true,
            ruled,
            precision: TOLERANCE,
            check_compatibility: true,
            use_smoothing: false,
            continuity: ContinuityLevel::C1,
            parametrization: ApproxParametrization::ChordLength,
            max_degree: 0,
            mutable_input: false,
        }
    }

    /// Set whether to close the loft into a solid (`true`) or leave as a shell (`false`).
    #[inline]
    pub const fn with_solid(mut self, is_solid: bool) -> Self {
        self.is_solid = is_solid;
        self
    }

    /// Set whether to build ruled surfaces between sections.
    #[inline]
    pub const fn with_ruled(mut self, ruled: bool) -> Self {
        self.ruled = ruled;
        self
    }

    /// Set 3D approximation precision.
    #[inline]
    pub const fn with_precision(mut self, precision: f64) -> Self {
        self.precision = precision;
        self
    }

    /// Set section compatibility adjustment (`CheckCompatibility`).
    #[inline]
    pub const fn with_check_compatibility(mut self, check: bool) -> Self {
        self.check_compatibility = check;
        self
    }

    /// Set continuity across loft sections.
    #[inline]
    pub const fn with_continuity(mut self, continuity: ContinuityLevel) -> Self {
        self.continuity = continuity;
        self
    }

    /// Set section parametrization strategy.
    #[inline]
    pub const fn with_parametrization(mut self, parametrization: ApproxParametrization) -> Self {
        self.parametrization = parametrization;
        self
    }

    /// Convert into the FFI [`ThruSectionsOptions`] struct for `b123d-occt-sys`.
    #[inline]
    pub const fn to_ffi(&self) -> ThruSectionsOptions {
        ThruSectionsOptions {
            is_solid: self.is_solid,
            ruled: self.ruled,
            pres3d: self.precision,
            check_compatibility: self.check_compatibility,
            use_smoothing: self.use_smoothing,
            continuity: self.continuity.to_occt_int() as u8,
            par_type: self.parametrization.to_occt_int() as u8,
            max_degree: self.max_degree,
            mutable_input: self.mutable_input,
        }
    }
}

impl Default for LoftOptions {
    #[inline]
    fn default() -> Self {
        Self::new(false)
    }
}

/// Configuration options for 3D pipe-shell sweeping (`BRepOffsetAPI_MakePipeShell`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepOptions {
    /// Close ends into a `Solid` (`true`) or return an open `Shell` (`false`).
    pub make_solid: bool,
    /// Discontinuity handling at path corners (`BRepBuilderAPI_TransitionMode`).
    pub transition: Transition,
    /// Default moving frame along the spine when none of `normal`, `binormal`,
    /// support, or guide is supplied.
    pub frame: SweepFrame,
    /// Optional fixed normal direction every section faces (`FIXED_AX2`).
    pub normal: Option<Vector>,
    /// Optional binormal direction the section stays upright against (`BINORMAL`).
    pub binormal: Option<Vector>,
    /// Translate sections into contact with the spine (`WithContact`).
    pub with_contact: bool,
    /// Rotate sections orthogonal to the spine tangent (`WithCorrection`).
    pub with_correction: bool,
    /// Force C1 surface approximation (`SetForceApproxC1`).
    pub force_approx_c1: bool,
    /// 3D approximation tolerance (defaults to `TOLERANCE = 1e-6`).
    pub tolerance: f64,
    /// Maximum V degree (`<= 0` leaves OCCT default).
    pub max_degree: i32,
    /// Maximum V segments (`<= 0` leaves OCCT default).
    pub max_segments: i32,
    /// Curvilinear equivalence flag when sweeping with an auxiliary guide spine.
    pub curvilinear_equivalence: bool,
    /// Contact policy for auxiliary guide spines (`fillet_offset::contact_type::*`).
    pub keep_contact: u8,
}

impl SweepOptions {
    /// Create [`SweepOptions`] with upstream defaults (`make_solid = true`,
    /// `Transition::Transformed`, `SweepFrame::Corrected`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            make_solid: true,
            transition: Transition::Transformed,
            frame: SweepFrame::Corrected,
            normal: None,
            binormal: None,
            with_contact: false,
            with_correction: false,
            force_approx_c1: false,
            tolerance: TOLERANCE,
            max_degree: 0,
            max_segments: 0,
            curvilinear_equivalence: true,
            keep_contact: contact_type::NO_CONTACT,
        }
    }

    /// Set whether to close the swept shell into a solid.
    #[inline]
    pub const fn with_make_solid(mut self, make_solid: bool) -> Self {
        self.make_solid = make_solid;
        self
    }

    /// Set the corner transition mode.
    #[inline]
    pub const fn with_transition(mut self, transition: Transition) -> Self {
        self.transition = transition;
        self
    }

    /// Set the moving frame mode (`Corrected`, `Frenet`, `Fixed`).
    #[inline]
    pub const fn with_frame(mut self, frame: SweepFrame) -> Self {
        self.frame = frame;
        self
    }

    /// Set a fixed normal direction for every swept section.
    #[inline]
    pub fn with_normal(mut self, normal: impl VectorLike) -> Self {
        self.normal = Some(normal.to_vector());
        self
    }

    /// Set a binormal direction for the swept section to stay upright against.
    #[inline]
    pub fn with_binormal(mut self, binormal: impl VectorLike) -> Self {
        self.binormal = Some(binormal.to_vector());
        self
    }

    /// Set section translation/orientation correction flags.
    #[inline]
    pub const fn with_contact_and_correction(
        mut self,
        with_contact: bool,
        with_correction: bool,
    ) -> Self {
        self.with_contact = with_contact;
        self.with_correction = with_correction;
        self
    }

    /// Set sweep approximation tolerance.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Convert into the FFI [`PipeShellOptions`] struct, validating mutually
    /// exclusive orientation modes (matching upstream `_set_sweep_mode`).
    pub fn to_ffi(&self, has_support: bool, has_guide: bool) -> Result<PipeShellOptions> {
        let override_count = usize::from(self.normal.is_some())
            + usize::from(self.binormal.is_some())
            + usize::from(has_support)
            + usize::from(has_guide);
        if override_count > 1 {
            return Err(B123dError::invalid_argument(
                "at most one of normal, binormal, support, or guide may be specified for sweep",
            ));
        }
        if override_count == 1 && self.frame != SweepFrame::Corrected {
            return Err(B123dError::invalid_argument(
                "custom sweep orientation (normal/binormal/support/guide) cannot be combined with a non-default SweepFrame",
            ));
        }

        let mut ffi = PipeShellOptions {
            transition_mode: self.transition.to_occt_int() as u8,
            with_contact: self.with_contact,
            with_correction: self.with_correction,
            make_solid: self.make_solid,
            force_approx_c1: self.force_approx_c1,
            max_degree: self.max_degree,
            max_segments: self.max_segments,
            tol_3d: self.tolerance,
            bound_tol: self.tolerance,
            tol_angular: 1.0e-2,
            curvilinear_equivalence: self.curvilinear_equivalence,
            keep_contact: self.keep_contact,
            ..PipeShellOptions::default()
        };

        if let Some(normal) = self.normal {
            let unit = normal.try_normalized()?;
            ffi.mode = pipe_shell_mode::FIXED_AX2;
            ffi.binormal_or_dir = unit.to_array();
            ffi.ax2_origin = [0.0, 0.0, 0.0];
            ffi.ax2_xdir = [0.0, 0.0, 0.0];
            ffi.with_correction = true;
        } else if let Some(binormal) = self.binormal {
            let unit = binormal.try_normalized()?;
            ffi.mode = pipe_shell_mode::BINORMAL;
            ffi.binormal_or_dir = unit.to_array();
        } else if has_support {
            ffi.mode = pipe_shell_mode::SPINE_SUPPORT;
        } else if has_guide {
            ffi.mode = pipe_shell_mode::AUX_SPINE;
        } else {
            ffi.mode = self.frame.to_occt_int() as u8;
            if self.frame == SweepFrame::Fixed {
                ffi.binormal_or_dir = [0.0, 0.0, 1.0];
                ffi.ax2_origin = [0.0, 0.0, 0.0];
                ffi.ax2_xdir = [1.0, 0.0, 0.0];
            }
        }

        let _ = fillet_offset::pipe_shell_mode::CORRECTED_FRENET;
        Ok(ffi)
    }
}

impl Default for SweepOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Configuration options for linear and tapered 3D extrusion (`BRepPrimAPI_MakePrism`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtrudeOptions {
    /// Extrusion direction and distance vector (must have non-zero length).
    pub direction: Vector,
    /// Extrude symmetrically in both `+direction` and `-direction`.
    pub both: bool,
    /// Optional draft/taper angle in **degrees** (`0.0` for straight extrusion).
    pub taper_deg: f64,
    /// Apply opposite taper direction to inner hole wires when tapering.
    pub flip_inner: bool,
    /// Copy the underlying geometry during `BRepPrimAPI_MakePrism` (defaults to `true`).
    pub copy: bool,
}

impl ExtrudeOptions {
    /// Create straight single-sided [`ExtrudeOptions`] along `direction`.
    #[inline]
    pub fn new(direction: impl VectorLike) -> Self {
        Self {
            direction: direction.to_vector(),
            both: false,
            taper_deg: 0.0,
            flip_inner: true,
            copy: true,
        }
    }

    /// Enable or disable symmetric both-sides extrusion.
    #[inline]
    pub const fn with_both(mut self, both: bool) -> Self {
        self.both = both;
        self
    }

    /// Set a taper angle in **degrees** (`0.0` disables tapering).
    #[inline]
    pub const fn with_taper_deg(mut self, taper_deg: f64) -> Self {
        self.taper_deg = taper_deg;
        self
    }

    /// Control whether inner wires invert the taper angle.
    #[inline]
    pub const fn with_flip_inner(mut self, flip_inner: bool) -> Self {
        self.flip_inner = flip_inner;
        self
    }

    /// Control whether `BRepPrimAPI_MakePrism` copies underlying geometry.
    #[inline]
    pub const fn with_copy(mut self, copy: bool) -> Self {
        self.copy = copy;
        self
    }
}

impl Default for ExtrudeOptions {
    #[inline]
    fn default() -> Self {
        Self::new(Vector::Z)
    }
}
