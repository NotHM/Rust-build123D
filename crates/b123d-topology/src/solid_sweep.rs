//! 3D solid-along-path sweeping utilities.
//!
//! Ports upstream `build123d/topology/solid_sweep.py` and extends it with
//! `nalgebra`-based moving frame computation (Frenet, corrected-Frenet /
//! double-reflection RMF, and fixed-binormal frames), tool-profile
//! cross-section sampling, and loft/pipe-shell/extrude-fuse sweep construction.
//!
//! ## Workflow
//!
//! 1. Validate the sweep path ([`solid_sweep_path`]), detect corners
//!    ([`solid_sweep_corners`], [`solid_sweep_stretches`]), and check whether a
//!    straight-extrusion fast path applies ([`is_straight_path`]).
//! 2. Compute orthonormal right-handed frames along the path with `nalgebra`
//!    ([`compute_path_frames`] with [`SweepFrameMode::CorrectedFrenet`],
//!    [`SweepFrameMode::Frenet`], or [`SweepFrameMode::Binormal`]).
//! 3. Either split the solid's shell across the start of the path into
//!    `(behind, ahead, rim)` ([`solid_sweep_split`], [`solid_sweep_rim`]) and
//!    sweep the rim via OCCT `BRepOffsetAPI_MakePipeShell` ([`sweep_solid_rim`]),
//!    or sample the tool cross-section along the path
//!    ([`sample_tool_profiles_along_path`]) and build the swept volume via
//!    `BRepOffsetAPI_ThruSections` loft + boolean end-cap fuse
//!    ([`sweep_solid_via_loft`]).
//! 4. Clean and validate the resulting solid ([`clean_solid_sweep`], honoring
//!    [`SkipClean`]).

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, PositionMode, ShapeType, Transition};
use b123d_core::geometry::{Axis, Location, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::AlgoResult;
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::fillet_offset::{
    self,
    ffi::{PipeShellOptions, ThruSectionsOptions},
    pipe_shell_mode, transition_mode,
};
use b123d_occt_sys::geom;
use b123d_occt_sys::gp::Trsf4x4;
use b123d_occt_sys::shape_clean_gordon;
use nalgebra::{Isometry3, Matrix3, Matrix4, Rotation3, Translation3, UnitQuaternion, Vector3};

use crate::one_d::Mixin1D;
use crate::shape_core::{
    clean_if_enabled, extract_subshapes, make_compound_from_shapes, pack_shapes_to_compound,
    unwrap_compound, ShapeInput,
};
use crate::silhouette::{
    front_facing_fragments, join_edges_into_wires, split_by_silhouette, Viewer,
};
use crate::three_d::Mixin3D;
use crate::two_d::Mixin2D;
use crate::types::{Edge, Face, Shape, ShapeList, Shell, SkipClean, Solid, Wire};

/// Minimum angular deflection (in degrees) separating two adjacent wire edges
/// before the junction is classified as a corner.
const DEFAULT_CORNER_ANGLE_DEG: f64 = 1.0;

/// Minimum cross-product magnitude below which a vector is considered parallel
/// to the path direction.
const PARALLEL_EPS: f64 = 1e-6;

/// Default tolerance used for rim loop assembly and endpoint matching.
const RIM_JOIN_TOL: f64 = 1e-5;

// ---------------------------------------------------------------------------
// Moving frame mode & `nalgebra` PathFrame
// ---------------------------------------------------------------------------

/// Moving trihedron strategy used to transport a cross-section or solid along
/// a 3D sweep path.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SweepFrameMode {
    /// Rotation-minimizing frame (RMF) propagated via Wang et al.'s
    /// double-reflection method in `nalgebra`, eliminating twist on curved
    /// 3D paths. Maps to `pipe_shell_mode::CORRECTED_FRENET`.
    #[default]
    CorrectedFrenet,
    /// Classical Frenet–Serret frame `(T, N, B)` derived from curve `d1`/`d2`,
    /// falling back to parallel transport across straight/inflection regions.
    /// Maps to `pipe_shell_mode::FRENET`.
    Frenet,
    /// Fixed reference binormal frame projecting `reference` orthogonal to the
    /// path tangent at each station. Maps to `pipe_shell_mode::BINORMAL`.
    Binormal(Vector),
}

impl SweepFrameMode {
    /// Convert to OCCT `pipe_shell_mode` discriminant.
    #[inline]
    pub const fn to_pipe_shell_mode(self) -> u8 {
        match self {
            Self::CorrectedFrenet => pipe_shell_mode::CORRECTED_FRENET,
            Self::Frenet => pipe_shell_mode::FRENET,
            Self::Binormal(_) => pipe_shell_mode::BINORMAL,
        }
    }

    /// Direction array for `PipeShellOptions::binormal_or_dir`.
    #[inline]
    pub fn binormal_dir_array(self) -> [f64; 3] {
        match self {
            Self::Binormal(v) => v.try_normalized().unwrap_or(Vector::Z).to_array(),
            _ => [0.0, 0.0, 1.0],
        }
    }
}

/// Orthonormal right-handed moving frame along a 3D path, represented with
/// `nalgebra::Vector3<f64>`.
///
/// The basis `(normal, binormal, tangent)` maps onto build123d's local
/// `(X, Y, Z)` axes (`tangent = normal × binormal`, `binormal = tangent × normal`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathFrame {
    /// Normalized arc-length fraction in `[0.0, 1.0]` along the path.
    pub fraction: f64,
    /// 3D origin point on the path.
    pub point: Vector3<f64>,
    /// Unit tangent vector `T` (local `+Z`).
    pub tangent: Vector3<f64>,
    /// Unit normal vector `N` (local `+X`).
    pub normal: Vector3<f64>,
    /// Unit binormal vector `B = T × N` (local `+Y`).
    pub binormal: Vector3<f64>,
    /// Scalar curvature `κ >= 0.0` at this station.
    pub curvature: f64,
}

impl PathFrame {
    /// Construct a [`PathFrame`] from `nalgebra` basis vectors.
    #[inline]
    pub fn new(
        fraction: f64,
        point: Vector3<f64>,
        tangent: Vector3<f64>,
        normal: Vector3<f64>,
        binormal: Vector3<f64>,
        curvature: f64,
    ) -> Self {
        Self {
            fraction,
            point,
            tangent,
            normal,
            binormal,
            curvature,
        }
    }

    /// Returns `true` if `(normal, binormal, tangent)` forms a right-handed
    /// orthonormal basis within `tol`.
    pub fn is_orthonormal(&self, tol: f64) -> bool {
        let unit_ok = (self.tangent.norm() - 1.0).abs() <= tol
            && (self.normal.norm() - 1.0).abs() <= tol
            && (self.binormal.norm() - 1.0).abs() <= tol;
        let ortho_ok = self.tangent.dot(&self.normal).abs() <= tol
            && self.tangent.dot(&self.binormal).abs() <= tol
            && self.normal.dot(&self.binormal).abs() <= tol;
        let handed_ok = (self.rotation_matrix().determinant() - 1.0).abs() <= tol;
        unit_ok && ortho_ok && handed_ok
    }

    /// 3×3 rotation matrix with columns `[normal, binormal, tangent]`.
    #[inline]
    pub fn rotation_matrix(&self) -> Matrix3<f64> {
        Matrix3::from_columns(&[self.normal, self.binormal, self.tangent])
    }

    /// Rigid `nalgebra::Isometry3<f64>` mapping local `(X, Y, Z)` into this frame.
    #[inline]
    pub fn to_isometry(&self) -> Isometry3<f64> {
        let rot = Rotation3::from_matrix_unchecked(self.rotation_matrix());
        let q = UnitQuaternion::from_rotation_matrix(&rot);
        Isometry3::from_parts(Translation3::from(self.point), q)
    }

    /// Row-major 4×4 transform array mapping local `(X, Y, Z)` into this frame.
    pub fn to_trsf4x4(&self) -> Trsf4x4 {
        matrix4_to_trsf4x4(&self.to_isometry().to_homogeneous())
    }

    /// Rigid transform mapping points expressed in `self`'s world placement
    /// directly onto `target`'s world placement (`T_target * T_self^-1`).
    pub fn transform_to(&self, target: &PathFrame) -> Trsf4x4 {
        let rel = target.to_isometry() * self.to_isometry().inverse();
        matrix4_to_trsf4x4(&rel.to_homogeneous())
    }

    /// Convert to a build123d [`Plane`] (`origin = point`, `x_dir = normal`,
    /// `z_dir = tangent`).
    pub fn to_plane(&self) -> Result<Plane> {
        Plane::new(
            vec3_to_vector(self.point),
            Some(vec3_to_vector(self.normal)),
            vec3_to_vector(self.tangent),
        )
    }

    /// Convert to a build123d [`Location`].
    pub fn to_location(&self) -> Result<Location> {
        Ok(Location::from_plane(self.to_plane()?))
    }

    /// Frame origin as a build123d [`Vector`].
    #[inline]
    pub fn origin_vector(&self) -> Vector {
        vec3_to_vector(self.point)
    }

    /// Frame tangent as a build123d [`Vector`].
    #[inline]
    pub fn tangent_vector(&self) -> Vector {
        vec3_to_vector(self.tangent)
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Configuration options for sweeping a [`Solid`] along a 3D path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidSweepOptions {
    /// Moving frame strategy (`CorrectedFrenet`, `Frenet`, or `Binormal`).
    pub frame_mode: SweepFrameMode,
    /// Transition handling at non-G1 path corners.
    pub transition: Transition,
    /// Number of cross-section samples used for lofted solid sweeps.
    pub num_sections: usize,
    /// Use ruled surfaces between consecutive loft sections.
    pub ruled: bool,
    /// If `true`, convert every circular arc in the spine into a B-spline
    /// before passing it to `BRepOffsetAPI_MakePipeShell`.
    pub force_bspline_arcs: bool,
    /// Clean and fix the resulting solid (honoring [`SkipClean`]).
    pub clean: bool,
    /// Angular threshold (degrees) for detecting corners along a path wire.
    pub corner_angle_deg: f64,
}

impl Default for SolidSweepOptions {
    fn default() -> Self {
        Self {
            frame_mode: SweepFrameMode::CorrectedFrenet,
            transition: Transition::Round,
            num_sections: 16,
            ruled: false,
            force_bspline_arcs: false,
            clean: true,
            corner_angle_deg: DEFAULT_CORNER_ANGLE_DEG,
        }
    }
}

impl SolidSweepOptions {
    /// Construct default [`SolidSweepOptions`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the moving frame computation mode.
    #[inline]
    pub fn with_frame_mode(mut self, frame_mode: SweepFrameMode) -> Self {
        self.frame_mode = frame_mode;
        self
    }

    /// Select corner transition mode.
    #[inline]
    pub fn with_transition(mut self, transition: Transition) -> Self {
        self.transition = transition;
        self
    }

    /// Set the number of sampled sections for loft-based sweeping (clamped >= 2).
    #[inline]
    pub fn with_num_sections(mut self, count: usize) -> Self {
        self.num_sections = count.max(2);
        self
    }

    /// Toggle ruled vs. smooth loft surfaces.
    #[inline]
    pub fn with_ruled(mut self, ruled: bool) -> Self {
        self.ruled = ruled;
        self
    }

    /// Force conversion of circular arc spine edges into B-splines.
    #[inline]
    pub fn with_force_bspline_arcs(mut self, force: bool) -> Self {
        self.force_bspline_arcs = force;
        self
    }

    /// Enable or disable post-sweep cleaning.
    #[inline]
    pub fn with_clean(mut self, clean: bool) -> Self {
        self.clean = clean;
        self
    }
}

// ---------------------------------------------------------------------------
// `nalgebra` moving-frame computation
// ---------------------------------------------------------------------------

/// Compute orthonormal right-handed [`PathFrame`]s uniformly sampled along
/// `path` using `nalgebra` vector and rotation algebra.
///
/// - [`SweepFrameMode::CorrectedFrenet`]: double-reflection Rotation-Minimizing
///   Frame (Wang, Jüttler, Zheng, Liu 2008) — minimal twist and zero frame drift.
/// - [`SweepFrameMode::Frenet`]: classical Frenet–Serret frame derived from
///   curve first/second derivatives, with parallel-transport fallback on straight
///   or inflection segments.
/// - [`SweepFrameMode::Binormal`]: projects the supplied reference binormal
///   orthogonal to the tangent at every station.
pub fn compute_path_frames(
    path: &Wire,
    count: usize,
    mode: SweepFrameMode,
) -> Result<Vec<PathFrame>> {
    if count < 2 {
        return Err(B123dError::invalid_argument(
            "compute_path_frames requires at least 2 samples",
        ));
    }
    if path.is_null() || path.is_empty() || path.length()? < TOLERANCE {
        return Err(B123dError::invalid_geometry(
            "the path to compute frames along has no length",
        ));
    }

    let mut samples = Vec::with_capacity(count);
    let denom = (count - 1) as f64;
    for i in 0..count {
        let f = (i as f64) / denom;
        let sample = path.sample_at(f, PositionMode::Parameter)?;
        samples.push((
            f,
            vector_to_vec3(sample.point),
            vector_to_vec3(sample.tangent).normalize(),
            vector_to_vec3(sample.normal),
            sample.curvature,
        ));
    }

    match mode {
        SweepFrameMode::CorrectedFrenet => Ok(build_rmf_frames(&samples)),
        SweepFrameMode::Frenet => Ok(build_frenet_frames(&samples)),
        SweepFrameMode::Binormal(ref_dir) => {
            let b_ref = vector_to_vec3(ref_dir.try_normalized().map_err(|_| {
                B123dError::invalid_geometry("binormal reference direction must be non-zero")
            })?);
            Ok(build_binormal_frames(&samples, b_ref))
        }
    }
}

type RawFrameSample = (f64, Vector3<f64>, Vector3<f64>, Vector3<f64>, f64);

fn build_rmf_frames(samples: &[RawFrameSample]) -> Vec<PathFrame> {
    let mut frames = Vec::with_capacity(samples.len());
    let (f0, p0, t0, n0_raw, k0) = samples[0];
    let n0 = orthonormal_perp(n0_raw, t0);
    let b0 = t0.cross(&n0).normalize();
    frames.push(PathFrame::new(f0, p0, t0, n0, b0, k0));

    // Wang et al. (2008) double-reflection parallel transport.
    for &(fi, pi, ti, _, ki) in &samples[1..] {
        let prev = frames.last().unwrap();
        let v1 = pi - prev.point;
        let c1 = v1.dot(&v1);
        let ri_l = if c1 > 1e-24 {
            prev.normal - (2.0 / c1) * v1.dot(&prev.normal) * v1
        } else {
            prev.normal
        };
        let ti_l = if c1 > 1e-24 {
            prev.tangent - (2.0 / c1) * v1.dot(&prev.tangent) * v1
        } else {
            prev.tangent
        };
        let v2 = ti - ti_l;
        let c2 = v2.dot(&v2);
        let n_raw = if c2 > 1e-24 {
            ri_l - (2.0 / c2) * v2.dot(&ri_l) * v2
        } else {
            ri_l
        };
        let ni = orthonormal_perp(n_raw, ti);
        let bi = ti.cross(&ni).normalize();
        frames.push(PathFrame::new(fi, pi, ti, ni, bi, ki));
    }
    frames
}

fn build_frenet_frames(samples: &[RawFrameSample]) -> Vec<PathFrame> {
    let mut frames: Vec<PathFrame> = Vec::with_capacity(samples.len());
    for &(fi, pi, ti, n_raw, ki) in samples {
        let ni = if ki > 1e-9 && n_raw.norm() > 1e-9 {
            orthonormal_perp(n_raw, ti)
        } else if let Some(prev) = frames.last() {
            // Transport previous normal across straight or inflection segments.
            let proj = prev.normal - ti * prev.normal.dot(&ti);
            if proj.norm() > 1e-9 {
                proj.normalize()
            } else {
                fallback_perp(ti)
            }
        } else {
            orthonormal_perp(n_raw, ti)
        };
        let bi = ti.cross(&ni).normalize();
        frames.push(PathFrame::new(fi, pi, ti, ni, bi, ki));
    }
    frames
}

fn build_binormal_frames(samples: &[RawFrameSample], b_ref: Vector3<f64>) -> Vec<PathFrame> {
    let mut frames: Vec<PathFrame> = Vec::with_capacity(samples.len());
    for &(fi, pi, ti, n_raw, ki) in samples {
        // Right-handed frame: N = B_ref × T, B = T × N.
        let n_cand = b_ref.cross(&ti);
        let ni = if n_cand.norm() > 1e-6 {
            n_cand.normalize()
        } else if let Some(prev) = frames.last() {
            orthonormal_perp(prev.normal, ti)
        } else {
            orthonormal_perp(n_raw, ti)
        };
        let bi = ti.cross(&ni).normalize();
        frames.push(PathFrame::new(fi, pi, ti, ni, bi, ki));
    }
    frames
}

// ---------------------------------------------------------------------------
// Path validation, corner detection & stretch splitting (upstream ports)
// ---------------------------------------------------------------------------

/// Validate the path a [`Solid`] is to be swept along (`Edge` or `Wire`) and
/// return it as a [`Wire`].
///
/// Mirrors upstream `solid_sweep_path`.
pub fn solid_sweep_path(path: &impl ShapeInput) -> Result<Wire> {
    let s = path.as_shape();
    if s.is_null() || s.is_empty() {
        return Err(B123dError::NullShape);
    }
    let wire = match s.shape_type() {
        ShapeType::Wire => Wire::try_from(s.clone())?,
        ShapeType::Edge => {
            let comp = pack_shapes_to_compound([s])?;
            let raw = brep_builder::make_wire_from_edges(&comp).map_err(B123dError::occt)?;
            Wire::from_raw_checked(raw)?
        }
        other => {
            return Err(B123dError::topology_mismatch(
                "Edge or Wire",
                other.to_string(),
            ));
        }
    };
    if wire.length()? < TOLERANCE {
        return Err(B123dError::invalid_geometry(
            "the path to sweep a Solid along has no length",
        ));
    }
    Ok(wire)
}

/// Detect non-G1 corners along `path` where adjacent edge tangents turn by more
/// than `angle_tol_deg` degrees.
///
/// Returns `(fraction, corner_point, arriving_tangent, leaving_tangent)`.
pub fn solid_sweep_corners(
    path: &Wire,
    angle_tol_deg: f64,
) -> Result<Vec<(f64, Vector, Vector, Vector)>> {
    let edge_shapes = extract_subshapes(&path.0, ShapeType::Edge)?;
    if edge_shapes.len() < 2 {
        return Ok(Vec::new());
    }

    let edges: Vec<Edge> = edge_shapes
        .into_iter()
        .filter_map(|s| Edge::try_from(s).ok())
        .collect();
    let total_len = path.length()?;
    if total_len < TOLERANCE {
        return Ok(Vec::new());
    }

    let cos_thresh = angle_tol_deg.max(0.0).to_radians().cos();
    let mut corners = Vec::new();
    let mut acc_len = 0.0;

    for pair in edges.windows(2) {
        let len0 = pair[0].length()?;
        acc_len += len0;
        let t_out_0 = pair[0].tangent_at(1.0, PositionMode::Parameter)?;
        let t_in_1 = pair[1].tangent_at(0.0, PositionMode::Parameter)?;
        if t_out_0.dot(t_in_1) < cos_thresh {
            let corner_pt = pair[1].start_point()?;
            let frac = (acc_len / total_len).clamp(0.0, 1.0);
            corners.push((frac, corner_pt, t_out_0, t_in_1));
        }
    }
    Ok(corners)
}

/// Split `path` into G1-smooth stretches separated at corners exceeding
/// `angle_tol_deg` degrees.
///
/// Mirrors upstream `solid_sweep_stretches`.
pub fn solid_sweep_stretches(path: &Wire, angle_tol_deg: f64) -> Result<Vec<Wire>> {
    let edge_shapes = extract_subshapes(&path.0, ShapeType::Edge)?;
    if edge_shapes.len() <= 1 {
        return Ok(vec![path.clone()]);
    }

    let edges: Vec<Edge> = edge_shapes
        .into_iter()
        .filter_map(|s| Edge::try_from(s).ok())
        .collect();
    let cos_thresh = angle_tol_deg.max(0.0).to_radians().cos();

    let mut groups: Vec<Vec<Edge>> = Vec::new();
    let mut current: Vec<Edge> = vec![edges[0].clone()];

    for edge in &edges[1..] {
        let prev_end_tan = current
            .last()
            .unwrap()
            .tangent_at(1.0, PositionMode::Parameter)?;
        let next_start_tan = edge.tangent_at(0.0, PositionMode::Parameter)?;
        if prev_end_tan.dot(next_start_tan) < cos_thresh {
            groups.push(current);
            current = vec![edge.clone()];
        } else {
            current.push(edge.clone());
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }

    let mut wires = Vec::with_capacity(groups.len());
    for group in groups {
        let comp = pack_shapes_to_compound(&group)?;
        let raw = brep_builder::make_wire_from_edges(&comp).map_err(B123dError::occt)?;
        wires.push(Wire::from_raw_checked(raw)?);
    }
    Ok(wires)
}

/// Returns `true` if `path` is a straight segment within `tol`.
pub fn is_straight_path(path: &Wire, tol: f64) -> Result<bool> {
    let p0 = path.start_point()?;
    let t0 = path.tangent_at(0.0, PositionMode::Parameter)?;
    for i in 1..=12 {
        let f = (i as f64) / 12.0;
        let p = path.position_at(f, PositionMode::Parameter)?;
        let delta = p - p0;
        let perp = delta - t0 * delta.dot(t0);
        if perp.length() > tol {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Returns `true` if every face of `solid` is spherical (a ball centered at
/// `center` within `tol`).
///
/// Mirrors upstream `_is_ball`.
pub fn is_ball(solid: &Solid, center: Vector, tol: f64) -> Result<bool> {
    let faces = solid.faces()?;
    if faces.is_empty() {
        return Ok(false);
    }
    let mut ref_radius: Option<f64> = None;
    for face in &faces {
        if face.geom_type()? != GeomType::Sphere {
            return Ok(false);
        }
        let sample = face.position_at(0.5, 0.5)?;
        let r = (sample - center).length();
        match ref_radius {
            None => ref_radius = Some(r),
            Some(prev) if (r - prev).abs() > tol => return Ok(false),
            Some(_) => {}
        }
        // Check a second point on the face to confirm constant distance from center.
        let sample2 = face.position_at(0.25, 0.75)?;
        if ((sample2 - center).length() - ref_radius.unwrap()).abs() > tol {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// Tool-profile sampling & rim extraction
// ---------------------------------------------------------------------------

/// Sample a closed cross-section [`Wire`] of `solid` cut by the plane of
/// `frame`.
pub fn sample_tool_profile(solid: &Solid, frame: &PathFrame) -> Result<Wire> {
    let cut_plane = frame.to_plane()?;
    let sec = solid.0.section_plane(&cut_plane)?;
    let edge_shapes = extract_subshapes(&sec, ShapeType::Edge)?;
    let edges: Vec<Edge> = edge_shapes
        .into_iter()
        .filter_map(|s| Edge::try_from(s).ok())
        .collect();
    if edges.is_empty() {
        return Err(B123dError::sweep_failure(
            "tool solid does not intersect the cross-section plane at path start",
        ));
    }

    let wires = join_edges_into_wires(&edges, RIM_JOIN_TOL)?;
    let closed: Vec<Wire> = wires
        .into_iter()
        .filter(|w| w.is_closed().unwrap_or(false))
        .collect();
    if closed.len() != 1 {
        return Err(B123dError::sweep_failure(format!(
            "expected a single closed tool cross-section loop, found {}",
            closed.len()
        )));
    }
    Ok(closed.into_iter().next().unwrap())
}

/// Sample `solid`'s cross-section at `frames[0]` and transport copies of that
/// profile wire rigidly to every subsequent frame in `frames` using `nalgebra`
/// frame-to-frame transforms.
pub fn sample_tool_profiles_along_path(solid: &Solid, frames: &[PathFrame]) -> Result<Vec<Wire>> {
    if frames.len() < 2 {
        return Err(B123dError::invalid_argument(
            "sample_tool_profiles_along_path requires at least 2 frames",
        ));
    }
    let base_profile = sample_tool_profile(solid, &frames[0])?;
    let mut profiles = Vec::with_capacity(frames.len());
    profiles.push(base_profile.clone());
    for frame in &frames[1..] {
        let trsf = frames[0].transform_to(frame);
        let raw = brep_builder::transform_shape(base_profile.as_occt(), &trsf.m, true)
            .map_err(B123dError::occt)?;
        profiles.push(Wire::from_raw_checked(raw)?);
    }
    Ok(profiles)
}

/// Split `solid`'s boundary shell into `(behind, ahead, rim)` across the path
/// start `(origin, direction)`.
///
/// When `by_plane` is `true`, cuts with the plane perpendicular to `direction`
/// at `origin` (matching upstream `solid_sweep_split(..., by_plane=True)`).
/// Otherwise splits along the solid's silhouette as viewed along `direction`.
pub fn solid_sweep_split(
    solid: &Solid,
    origin: Vector,
    direction: Vector,
    by_plane: bool,
) -> Result<(ShapeList<Face>, ShapeList<Face>, Wire)> {
    let dir = direction.try_normalized().map_err(|_| {
        B123dError::invalid_geometry("solid_sweep_split direction must be non-zero")
    })?;

    if !by_plane {
        let viewer = Viewer::along(dir)?;
        let (split, _) = split_by_silhouette(&solid.0, &viewer)?;
        let faces: Vec<Face> = extract_subshapes(&split, ShapeType::Face)?
            .into_iter()
            .filter_map(|s| Face::try_from(s).ok())
            .collect();
        let behind = front_facing_fragments(&faces, &viewer)?;
        let ahead: Vec<Face> = faces
            .into_iter()
            .filter(|f| !behind.iter().any(|b| b.is_same(f)))
            .collect();
        let rim = solid_sweep_rim(&behind, &ahead, dir)?;
        return Ok((behind, ShapeList::from(ahead), rim));
    }

    let across = Plane::from_normal(origin, dir)?;
    let (bottom_shape, top_shape) = solid.0.split_by_plane_both(&across)?;
    let bottom_faces = collect_faces(&bottom_shape)?;
    let top_faces = collect_faces(&top_shape)?;

    let is_cut_face = |f: &Face| -> bool {
        if !f.is_planar().unwrap_or(false) {
            return false;
        }
        let Ok(center) = f.center_of_mass() else {
            return false;
        };
        let Ok(normal) = f.normal_at(0.5, 0.5) else {
            return false;
        };
        (center - origin).dot(dir).abs() < TOLERANCE * 10.0 && normal.cross(dir).length() < 1e-4
    };

    let cuts: Vec<&Face> = bottom_faces.iter().filter(|f| is_cut_face(f)).collect();
    if cuts.len() != 1 || !cuts[0].inner_wires()?.is_empty() {
        return Err(B123dError::sweep_failure(
            "the silhouette of the solid along the path must be one closed loop without holes",
        ));
    }
    let cleaned_cut = clean_if_enabled(cuts[0].0.clone())?;
    let cut_face = Face::try_from(cleaned_cut).unwrap_or_else(|_| cuts[0].clone());
    let rim = cut_face.outer_wire()?;

    let behind: Vec<Face> = bottom_faces
        .into_iter()
        .filter(|f| !is_cut_face(f))
        .collect();
    let ahead: Vec<Face> = top_faces.into_iter().filter(|f| !is_cut_face(f)).collect();
    Ok((ShapeList::from(behind), ShapeList::from(ahead), rim))
}

/// Extract and validate the single closed rim wire separating `start_cap` and
/// `end_cap` faces when viewed along `direction`.
///
/// Mirrors upstream `solid_sweep_rim`:
/// - Finds edges shared between `start_cap` and `end_cap`.
/// - Joins them into a single closed loop.
/// - Rejects any edge tangent-aligned with `direction` (sweeps zero area).
/// - Checks that the rim's 2D projection perpendicular to `direction` does not
///   self-intersect.
pub fn solid_sweep_rim(start_cap: &[Face], end_cap: &[Face], direction: Vector) -> Result<Wire> {
    let dir = direction
        .try_normalized()
        .map_err(|_| B123dError::invalid_geometry("solid_sweep_rim direction must be non-zero"))?;

    let mut end_edges = Vec::new();
    for f in end_cap {
        end_edges.extend(f.edges()?);
    }

    let mut rim_edges = Vec::new();
    for f in start_cap {
        for e in f.edges()? {
            if end_edges.iter().any(|ee| ee.is_same(&e))
                && !rim_edges.iter().any(|re: &Edge| re.is_same(&e))
            {
                rim_edges.push(e);
            }
        }
    }

    if rim_edges.is_empty() {
        return Err(B123dError::sweep_failure(
            "the silhouette of the solid along the path must be one closed loop, found 0",
        ));
    }

    let rims = join_edges_into_wires(&rim_edges, RIM_JOIN_TOL)?;
    if rims.len() != 1 || !rims[0].is_closed().unwrap_or(false) {
        return Err(B123dError::sweep_failure(format!(
            "the silhouette of the solid along the path must be one closed loop, found {}",
            rims.len()
        )));
    }

    for edge in &rim_edges {
        let all_parallel = [0.0, 0.25, 0.5, 1.0].into_iter().all(|t| {
            edge.tangent_at(t, PositionMode::Parameter)
                .map(|tan| tan.cross(dir).length() < PARALLEL_EPS)
                .unwrap_or(false)
        });
        if all_parallel {
            return Err(B123dError::sweep_failure(
                "an edge of the solid silhouette lies along the path and sweeps no surface",
            ));
        }
    }

    let rim = rims.into_iter().next().unwrap();
    check_rim_not_self_intersecting(&rim, dir)?;
    Ok(rim)
}

/// Convert circular arc edges of `path` to B-splines via OCCT's
/// `GeomConvert::CurveToBSplineCurve` when `every_arc` is `true` or when an
/// arc fails the planar alignment check with `rim`.
pub fn solid_sweep_spine(rim: &Wire, path: &Wire, every_arc: bool) -> Result<Wire> {
    let edge_shapes = extract_subshapes(&path.0, ShapeType::Edge)?;
    let mut spine_edges = Vec::with_capacity(edge_shapes.len());

    for es in edge_shapes {
        let edge = Edge::try_from(es)?;
        let is_circle = edge.geom_type()? == GeomType::Circle;
        if is_circle && (every_arc || !rim_is_planar(rim)?) {
            let curve = geom::edge_geom_curve(edge.as_occt()).map_err(B123dError::occt)?;
            let [u1, u2] = geom::edge_curve_bounds(edge.as_occt()).map_err(B123dError::occt)?;
            let bsp = shape_clean_gordon::curve_to_bspline(&curve).map_err(B123dError::occt)?;
            let raw = brep_builder::make_edge_from_curve(&bsp, u1, u2).map_err(B123dError::occt)?;
            spine_edges.push(Edge::from_raw_checked(raw)?);
        } else {
            spine_edges.push(edge);
        }
    }

    let comp = pack_shapes_to_compound(&spine_edges)?;
    let raw = brep_builder::make_wire_from_edges(&comp).map_err(B123dError::occt)?;
    Wire::from_raw_checked(raw)
}

/// Sweep `rim` along `spine` using OCCT's `BRepOffsetAPI_MakePipeShell` and
/// return the swept lateral faces.
///
/// Mirrors upstream `sweep_solid_rim`.
pub fn sweep_solid_rim(
    rim: &Wire,
    spine: &Wire,
    options: &SolidSweepOptions,
    cornered: bool,
) -> Result<ShapeList<Face>> {
    let sections = pack_shapes_to_compound([rim])?;
    let null_aux = Shape::null();
    let trans = if cornered {
        transition_mode::ROUND_CORNER
    } else {
        options.transition.to_occt_int() as u8
    };
    let pipe_opts = PipeShellOptions {
        mode: options.frame_mode.to_pipe_shell_mode(),
        binormal_or_dir: options.frame_mode.binormal_dir_array(),
        transition_mode: trans,
        with_contact: false,
        with_correction: false,
        make_solid: false,
        ..PipeShellOptions::default()
    };

    let raw = fillet_offset::ffi::make_pipe_shell(
        spine.try_as_occt()?,
        &sections,
        null_aux.as_occt(),
        &pipe_opts,
    )
    .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
    let algo_res = AlgoResult::from_raw(raw);
    if algo_res.shape.is_null() {
        return Err(B123dError::sweep_failure(
            "unable to sweep the silhouette rim along the path",
        ));
    }
    let swept = Shape::from_raw(algo_res.shape);
    collect_faces(&swept)
}

// ---------------------------------------------------------------------------
// High-level solid sweep construction (extrude-fuse / pipe-shell / loft-fuse)
// ---------------------------------------------------------------------------

/// Sweep `solid` along `path` (`Edge` or `Wire`) with default
/// [`SolidSweepOptions`].
pub fn sweep_solid(solid: &Solid, path: &impl ShapeInput) -> Result<Solid> {
    sweep_solid_with_options(solid, path, &SolidSweepOptions::default())
}

/// Sweep `solid` along `path` (`Edge` or `Wire`) using the supplied
/// [`SolidSweepOptions`].
///
/// Strategy selection:
/// 1. **Straight path**: extrudes the solid's start cap (or cross-section)
///    along the displacement vector and fuses with the start and end copies of
///    `solid`.
/// 2. **Smooth curved path**: tries exact rim splitting + `MakePipeShell`
///    sewing into an oriented solid; falls back to `nalgebra`-framed cross-section
///    lofting + end-cap boolean fusion ([`sweep_solid_via_loft`]) if rim
///    splitting/sewing fails.
pub fn sweep_solid_with_options(
    solid: &Solid,
    path: &impl ShapeInput,
    options: &SolidSweepOptions,
) -> Result<Solid> {
    if solid.is_null() || solid.is_empty() {
        return Err(B123dError::NullShape);
    }
    let wire = solid_sweep_path(path)?;
    let corners = solid_sweep_corners(&wire, options.corner_angle_deg)?;
    let cornered = !corners.is_empty();

    let result = if !cornered && is_straight_path(&wire, TOLERANCE * 10.0)? {
        sweep_solid_straight(solid, &wire)?
    } else if let Ok(shelled) = sweep_solid_via_rim(solid, &wire, options, cornered) {
        shelled
    } else {
        sweep_solid_via_loft(solid, &wire, options)?
    };

    if options.clean {
        clean_solid_sweep(result)
    } else {
        Ok(result)
    }
}

/// Sweep `solid` along `path` by sampling its cross-section profile at
/// [`compute_path_frames`] stations, lofting the profiles via OCCT's
/// `BRepOffsetAPI_ThruSections`, and fusing the start and end solids onto the
/// lofted body.
pub fn sweep_solid_via_loft(
    solid: &Solid,
    path: &Wire,
    options: &SolidSweepOptions,
) -> Result<Solid> {
    let n = options.num_sections.max(2);
    let frames = compute_path_frames(path, n, options.frame_mode)?;
    let profiles = sample_tool_profiles_along_path(solid, &frames)?;

    let sections_comp = pack_shapes_to_compound(&profiles)?;
    let thru_opts = ThruSectionsOptions {
        is_solid: true,
        ruled: options.ruled,
        pres3d: TOLERANCE,
        check_compatibility: true,
        ..ThruSectionsOptions::default()
    };
    let raw = fillet_offset::ffi::make_thru_sections(&sections_comp, &thru_opts)
        .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
    let algo_res = AlgoResult::from_raw(raw);
    if algo_res.shape.is_null() {
        return Err(B123dError::sweep_failure(
            "lofted solid sweep produced null shape",
        ));
    }
    let tube = unwrap_compound(Shape::from_raw(algo_res.shape))?;

    // Fuse start solid and rigidly transported end solid so rounded caps stay intact.
    let end_trsf = frames[0].transform_to(frames.last().unwrap());
    let end_raw = brep_builder::transform_shape(solid.as_occt(), &end_trsf.m, true)
        .map_err(B123dError::occt)?;
    let end_solid = Shape::from_raw(end_raw);

    let fused = tube.fuse_many([&solid.0, &end_solid])?;
    let unwrapped = unwrap_compound(fused)?;
    Solid::try_from(unwrapped)
}

/// Clean and fix a swept [`Solid`], honoring the thread-local [`SkipClean`]
/// guard.
///
/// Mirrors upstream `clean_solid_sweep`.
pub fn clean_solid_sweep(swept: Solid) -> Result<Solid> {
    if !SkipClean::should_clean() {
        return Ok(swept);
    }
    let cleaned = clean_if_enabled(swept.0)?;
    let fixed = cleaned.fix()?;
    Solid::try_from(fixed)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn sweep_solid_straight(solid: &Solid, path: &Wire) -> Result<Solid> {
    let start = path.start_point()?;
    let end = path.end_point()?;
    let disp = end - start;
    let dir = disp
        .try_normalized()
        .map_err(|_| B123dError::invalid_geometry("straight sweep path has zero displacement"))?;

    let frames = compute_path_frames(path, 2, SweepFrameMode::CorrectedFrenet)?;
    let profile = sample_tool_profile(solid, &frames[0])?;
    let face_raw =
        brep_builder::make_face_from_wire(profile.as_occt(), true).map_err(B123dError::occt)?;
    let prism_raw =
        brep_builder::make_prism(&face_raw, &disp.to_array(), true).map_err(B123dError::occt)?;
    let prism = Shape::from_raw(prism_raw);

    let end_trsf = b123d_occt_sys::gp::ffi::gp_trsf_from_translation(disp.x, disp.y, disp.z);
    let end_raw = brep_builder::transform_shape(solid.as_occt(), &end_trsf.m, true)
        .map_err(B123dError::occt)?;
    let end_solid = Shape::from_raw(end_raw);

    // Ensure the swept axis is finite and non-degenerate.
    let _axis = Axis::new(start, dir)?;
    let fused = prism.fuse_many([&solid.0, &end_solid])?;
    Solid::try_from(unwrap_compound(fused)?)
}

fn sweep_solid_via_rim(
    solid: &Solid,
    path: &Wire,
    options: &SolidSweepOptions,
    cornered: bool,
) -> Result<Solid> {
    let frames = compute_path_frames(path, 2, options.frame_mode)?;
    let start = frames[0].origin_vector();
    let dir = frames[0].tangent_vector();

    let (behind, ahead, rim) = solid_sweep_split(solid, start, dir, true)?;
    let spine = solid_sweep_spine(&rim, path, options.force_bspline_arcs)?;
    let lateral = sweep_solid_rim(&rim, &spine, options, cornered)?;

    let end_trsf = frames[0].transform_to(&frames[1]);
    let mut end_caps = Vec::with_capacity(ahead.len());
    for f in &ahead {
        let raw = brep_builder::transform_shape(f.as_occt(), &end_trsf.m, true)
            .map_err(B123dError::occt)?;
        end_caps.push(Shape::from_raw(raw));
    }

    let mut all_faces: Vec<Shape> = behind.into_iter().map(|f| f.0).collect();
    all_faces.extend(lateral.into_iter().map(|f| f.0));
    all_faces.extend(end_caps);

    let comp = make_compound_from_shapes(&all_faces)?;
    let sewn_raw =
        brep_builder::sew_shapes(comp.as_occt(), TOLERANCE * 10.0).map_err(B123dError::occt)?;
    let sewn = unwrap_compound(Shape::from_raw(sewn_raw))?;
    let shell = Shell::try_from(sewn)?;
    let raw_solid =
        brep_builder::make_solid_from_shell(shell.as_occt()).map_err(B123dError::occt)?;
    let oriented = brep_builder::orient_closed_solid(&raw_solid).map_err(B123dError::occt)?;
    let solid_out = Solid::from_raw_checked(oriented)?;
    if !solid_out.0.is_valid() {
        return Err(B123dError::sweep_failure(
            "rim-swept solid failed validity check",
        ));
    }
    Ok(solid_out)
}

fn collect_faces(shape: &Shape) -> Result<ShapeList<Face>> {
    let raw_faces = extract_subshapes(shape, ShapeType::Face)?;
    Ok(ShapeList::from(
        raw_faces
            .into_iter()
            .filter_map(|s| Face::try_from(s).ok())
            .collect::<Vec<_>>(),
    ))
}

fn rim_is_planar(rim: &Wire) -> Result<bool> {
    let pts = rim.sample_points(16)?;
    if pts.len() < 3 {
        return Ok(true);
    }
    let p0 = pts[0];
    let mut normal: Option<Vector> = None;
    for i in 1..pts.len() - 1 {
        let n = (pts[i] - p0).cross(pts[i + 1] - p0);
        if n.length() > TOLERANCE {
            normal = Some(n.normalized());
            break;
        }
    }
    let Some(n) = normal else {
        return Ok(true);
    };
    Ok(pts
        .iter()
        .all(|p| (*p - p0).dot(n).abs() <= TOLERANCE * 10.0))
}

fn check_rim_not_self_intersecting(rim: &Wire, direction: Vector) -> Result<()> {
    let plane = Plane::from_normal(Vector::ZERO, direction)?;
    let edge_shapes = extract_subshapes(&rim.0, ShapeType::Edge)?;
    let edges: Vec<Edge> = edge_shapes
        .into_iter()
        .filter_map(|s| Edge::try_from(s).ok())
        .collect();
    let mut outline: Vec<(f64, f64)> = Vec::with_capacity(edges.len() * 8);
    for edge in &edges {
        for step in 0..8 {
            let t = (step as f64) / 8.0;
            let p = plane.to_local_coords(edge.position_at(t, PositionMode::Parameter)?);
            outline.push((p.x, p.y));
        }
    }
    let n = outline.len();
    if n < 4 {
        return Ok(());
    }
    let turn = |a: (f64, f64), b: (f64, f64)| -> f64 { a.0 * b.1 - a.1 * b.0 };
    let mut max_side = 0.0_f64;
    let mut sides = Vec::with_capacity(n);
    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        let s = (b.0 - a.0, b.1 - a.1);
        max_side = max_side.max(s.0.abs()).max(s.1.abs());
        sides.push(s);
    }
    let apart = (max_side * max_side * 1e-9).powi(2);

    for i in 0..n {
        let ai = outline[i];
        let si = sides[i];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let aj = outline[j];
            let bj = outline[(j + 1) % n];
            let sj = sides[j];
            let d1 = turn(si, (aj.0 - ai.0, aj.1 - ai.1));
            let d2 = turn(si, (bj.0 - ai.0, bj.1 - ai.1));
            if d1 * d2 >= -apart {
                continue;
            }
            let bi = outline[(i + 1) % n];
            let d3 = turn(sj, (ai.0 - aj.0, ai.1 - aj.1));
            let d4 = turn(sj, (bi.0 - aj.0, bi.1 - aj.1));
            if d3 * d4 < -apart {
                return Err(B123dError::sweep_failure(
                    "the silhouette of the solid along the path crosses itself",
                ));
            }
        }
    }
    Ok(())
}

#[inline]
fn vector_to_vec3(v: Vector) -> Vector3<f64> {
    Vector3::new(v.x, v.y, v.z)
}

#[inline]
fn vec3_to_vector(v: Vector3<f64>) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

fn fallback_perp(tangent: Vector3<f64>) -> Vector3<f64> {
    let ref_axis = if tangent.z.abs() < 0.9 {
        Vector3::z()
    } else {
        Vector3::x()
    };
    ref_axis.cross(&tangent).normalize()
}

fn orthonormal_perp(candidate: Vector3<f64>, tangent: Vector3<f64>) -> Vector3<f64> {
    let proj = candidate - tangent * candidate.dot(&tangent);
    if proj.norm() > 1e-9 {
        proj.normalize()
    } else {
        fallback_perp(tangent)
    }
}

fn matrix4_to_trsf4x4(m: &Matrix4<f64>) -> Trsf4x4 {
    Trsf4x4 {
        m: [
            m[(0, 0)],
            m[(0, 1)],
            m[(0, 2)],
            m[(0, 3)],
            m[(1, 0)],
            m[(1, 1)],
            m[(1, 2)],
            m[(1, 3)],
            m[(2, 0)],
            m[(2, 1)],
            m[(2, 2)],
            m[(2, 3)],
            m[(3, 0)],
            m[(3, 1)],
            m[(3, 2)],
            m[(3, 3)],
        ],
    }
}

// ---------------------------------------------------------------------------
// Unit tests (live OCCT 8.0.2 validation)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use super::*;

    fn make_sphere(radius: f64) -> Solid {
        let raw = brep_builder::make_sphere(radius, 2.0 * PI).expect("make_sphere");
        Solid::from_raw_checked(raw).expect("Solid")
    }

    fn make_centered_box(size: f64) -> Solid {
        let h = size * 0.5;
        let raw = brep_builder::make_box_two_pts(&[-h, -h, -h], &[h, h, h]).expect("box");
        Solid::from_raw_checked(raw).expect("Solid")
    }

    fn make_arc_wire(radius: f64, angle_rad: f64) -> Wire {
        let edge_raw = brep_builder::make_edge_circle(
            &[radius, 0.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[-1.0, 0.0, 0.0],
            radius,
            0.0,
            angle_rad,
        )
        .expect("arc edge");
        let edge = Edge::from_raw_checked(edge_raw).unwrap();
        let comp = pack_shapes_to_compound([&edge]).unwrap();
        let wire_raw = brep_builder::make_wire_from_edges(&comp).expect("arc wire");
        Wire::from_raw_checked(wire_raw).unwrap()
    }

    fn make_line_wire(p0: [f64; 3], p1: [f64; 3]) -> Wire {
        let e = Edge::from_raw_checked(brep_builder::make_edge_two_pts(&p0, &p1).unwrap()).unwrap();
        let comp = pack_shapes_to_compound([&e]).unwrap();
        Wire::from_raw_checked(brep_builder::make_wire_from_edges(&comp).unwrap()).unwrap()
    }

    #[test]
    fn path_frames_are_orthonormal_for_all_modes() {
        let arc = make_arc_wire(20.0, FRAC_PI_2);
        for mode in [
            SweepFrameMode::CorrectedFrenet,
            SweepFrameMode::Frenet,
            SweepFrameMode::Binormal(Vector::Z),
        ] {
            let frames = compute_path_frames(&arc, 12, mode).unwrap();
            assert_eq!(frames.len(), 12);
            for frame in &frames {
                assert!(
                    frame.is_orthonormal(1e-6),
                    "frame for {mode:?} at f={} not orthonormal",
                    frame.fraction
                );
            }
            // Start should lie at the origin and end at (20, -20, 0).
            assert!(frames[0].point.norm() < 1e-6);
        }
    }

    #[test]
    fn straight_sweep_sphere_forms_capsule_volume() {
        let r = 3.0_f64;
        let len = 10.0_f64;
        let ball = make_sphere(r);
        let path = make_line_wire([0.0, 0.0, 0.0], [0.0, 0.0, len]);

        let swept = sweep_solid(&ball, &path.0).unwrap();
        assert!(swept.0.is_valid());
        let expected_vol = PI * r * r * len + (4.0 / 3.0) * PI * r * r * r;
        let vol = swept.volume().unwrap();
        assert!(
            (vol - expected_vol).abs() < 0.05,
            "expected capsule volume ~{expected_vol:.3}, got {vol:.3}"
        );
    }

    #[test]
    fn loft_sweep_sphere_along_quarter_arc() {
        let r = 2.0_f64;
        let big_r = 15.0_f64;
        let ball = make_sphere(r);
        let arc = make_arc_wire(big_r, FRAC_PI_2);

        let opts = SolidSweepOptions::new()
            .with_frame_mode(SweepFrameMode::CorrectedFrenet)
            .with_num_sections(12);
        let swept = sweep_solid_via_loft(&ball, &arc, &opts).unwrap();
        assert!(swept.0.is_valid());

        // Approximate capsule bent along quarter circle: pi*r^2*(pi*R/2) + (4/3)*pi*r^3.
        let arc_len = FRAC_PI_2 * big_r;
        let expected_vol = PI * r * r * arc_len + (4.0 / 3.0) * PI * r * r * r;
        let vol = swept.volume().unwrap();
        assert!(
            (vol - expected_vol).abs() / expected_vol < 0.05,
            "expected curved capsule volume ~{expected_vol:.2}, got {vol:.2}"
        );
    }

    #[test]
    fn solid_sweep_split_and_profile_sampling_on_box() {
        let b = make_centered_box(6.0);
        let path = make_line_wire([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let frames = compute_path_frames(&path, 5, SweepFrameMode::CorrectedFrenet).unwrap();
        let profiles = sample_tool_profiles_along_path(&b, &frames).unwrap();
        assert_eq!(profiles.len(), 5);
        for p in &profiles {
            assert!(p.is_closed().unwrap());
            assert!((p.length().unwrap() - 24.0).abs() < 1e-4);
        }

        let (behind, ahead, rim) = solid_sweep_split(&b, Vector::ZERO, Vector::X, true).unwrap();
        assert!(!behind.is_empty());
        assert!(!ahead.is_empty());
        assert!(rim.is_closed().unwrap());
        assert!((rim.length().unwrap() - 24.0).abs() < 1e-4);
    }

    #[test]
    fn corner_detection_and_stretch_splitting() {
        let e1 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[10.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let e2 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[10.0, 0.0, 0.0], &[10.0, 10.0, 0.0]).unwrap(),
        )
        .unwrap();
        let comp = pack_shapes_to_compound([&e1, &e2]).unwrap();
        let wire =
            Wire::from_raw_checked(brep_builder::make_wire_from_edges(&comp).unwrap()).unwrap();

        let corners = solid_sweep_corners(&wire, 1.0).unwrap();
        assert_eq!(corners.len(), 1);
        assert!((corners[0].0 - 0.5).abs() < 1e-6);

        let stretches = solid_sweep_stretches(&wire, 1.0).unwrap();
        assert_eq!(stretches.len(), 2);
    }

    #[test]
    fn is_ball_distinguishes_sphere_from_box() {
        let s = make_sphere(5.0);
        let b = make_centered_box(5.0);
        assert!(is_ball(&s, Vector::ZERO, 1e-5).unwrap());
        assert!(!is_ball(&s, Vector::new(1.0, 0.0, 0.0), 1e-5).unwrap());
        assert!(!is_ball(&b, Vector::ZERO, 1e-5).unwrap());
    }
}
