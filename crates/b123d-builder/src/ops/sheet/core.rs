//! Core sheet-metal B-Rep mutation foundation for `b123d-builder`.
//!
//! Ports the foundational data structures, geometric invariants, root solver,
//! face-provenance tracking, and B-Rep bend/fold helpers of upstream
//! `build123d/operations_sheet.py` without touching `b123d-occt-sys` directly
//! (delegating all topology, unfolding, and history tracking to
//! `b123d-topology`):
//!
//! - [`brentq`] / [`brentq_default`]: Pure-Rust Brent root solver (SciPy-compatible
//!   wrapper over `b123d_topology::one_d::curve_math::brent_root`, used for
//!   teardrop hem leg geometry and nonlinear bend solvers).
//! - [`BendZone`] & [`BendZonesResult`]: Free-edge bend placement, oblique
//!   corner reach, and setback strip extraction.
//! - [`FoldSite`]: Fold-line topology analysis, fixed/rolled/carried partition,
//!   and rigid-swing reassembly.
//! - [`SheetFaceTracker`] & [`SheetOpContext`]: Unified Builder/Algebra sheet
//!   operation context with `FaceMap` + `HistoryChain` tracking across bends,
//!   cuts, resewing, and unfolding.
//! - Analytic bend/flange primitives ([`extrude_edge_to_face`],
//!   [`revolve_edge_to_bend_face`], [`sew_sheet_faces`], [`orient_face`],
//!   [`outward_direction`], [`fold_pieces`], [`band`], etc.).

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::{BendPosition, GeomType, Keep, LengthMode, Mode, PositionMode, ShapeType};
use b123d_core::geometry::{Axis, Location, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::history::HistoryChain;
use b123d_topology::one_d::curve_math::{brent_root, BrentRootResult};
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::{extract_subshapes, ShapeInput};
use b123d_topology::sheet_utils::unfold::unfold_shell;
use b123d_topology::sheet_utils::{
    edge_endpoints, edge_midpoint, face_center_normal, face_geom_type, face_normal_at_point,
    remap_face_map,
};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::utils::extrude_shape;
use b123d_topology::{
    Edge, Face, FaceMap, Shape, ShapeHistory, SheetMetalParameters, Shell, Solid, UnfoldOutput,
    UnfoldedFace, Vertex,
};

use crate::common::builder::{BuildContextExt, Builder};
use crate::common::types::BuildSheet;

// ---------------------------------------------------------------------------
// Pure-Rust Brent root solver (`brentq`)
// ---------------------------------------------------------------------------

/// Default absolute tolerance matching SciPy's `scipy.optimize.brentq`.
pub const BRENTQ_DEFAULT_XTOL: f64 = 2.0e-12;

/// Default relative tolerance matching SciPy's `scipy.optimize.brentq` (`4 * eps`).
pub const BRENTQ_DEFAULT_RTOL: f64 = 4.0 * f64::EPSILON;

/// Default iteration budget matching SciPy's `scipy.optimize.brentq`.
pub const BRENTQ_DEFAULT_MAXITER: usize = 100;

/// Find a scalar root `x` in `[a, b]` such that `f(x) == 0` using Dekker–Brent's
/// method (pure Rust, zero external C/SciPy dependency).
///
/// Matches the contract of `scipy.optimize.brentq(f, a, b, xtol, rtol, maxiter)`.
/// Requires `f(a)` and `f(b)` to bracket a sign change (or either endpoint to
/// already be within tolerance of zero).
pub fn brentq<F>(f: F, a: f64, b: f64, xtol: f64, rtol: f64, maxiter: usize) -> Result<f64>
where
    F: FnMut(f64) -> f64,
{
    if !xtol.is_finite() || xtol <= 0.0 {
        return Err(B123dError::invalid_argument(
            "brentq xtol must be finite and positive",
        ));
    }
    if !rtol.is_finite() || rtol < 0.0 {
        return Err(B123dError::invalid_argument(
            "brentq rtol must be finite and non-negative",
        ));
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    let tol = xtol.max(rtol * scale);
    let res: BrentRootResult = brent_root(f, a, b, tol, maxiter)?;
    if !res.converged {
        return Err(B123dError::unfold_failure(format!(
            "brentq failed to converge in {maxiter} iterations (last x={}, f={})",
            res.root, res.f_val
        )));
    }
    Ok(res.root)
}

/// Convenience wrapper around [`brentq`] using SciPy's default tolerances
/// (`xtol = 2e-12`, `rtol = 4 * f64::EPSILON`, `maxiter = 100`).
#[inline]
pub fn brentq_default<F>(f: F, a: f64, b: f64) -> Result<f64>
where
    F: FnMut(f64) -> f64,
{
    brentq(
        f,
        a,
        b,
        BRENTQ_DEFAULT_XTOL,
        BRENTQ_DEFAULT_RTOL,
        BRENTQ_DEFAULT_MAXITER,
    )
}

// ---------------------------------------------------------------------------
// Validation & sheet-metal geometric invariants
// ---------------------------------------------------------------------------

/// Validate a signed bend angle in degrees: non-zero and within `[-270, 270]`.
///
/// Mirrors upstream `_check_bend_angle`.
pub fn check_bend_angle(angle_deg: f64) -> Result<()> {
    if !angle_deg.is_finite() || angle_deg == 0.0 || angle_deg.abs() > 270.0 {
        return Err(B123dError::invalid_argument(
            "angle must be in [-270, 270] degrees and non-zero",
        ));
    }
    Ok(())
}

/// Resolve an operation's physical inside bend radius, defaulting to
/// `parameters.resolved_bend_radius()` when `radius` is `None`.
///
/// Mirrors upstream `_bend_radius`.
pub fn resolved_bend_radius(parameters: &SheetMetalParameters, radius: Option<f64>) -> Result<f64> {
    parameters.validate()?;
    match radius {
        None => Ok(parameters.resolved_bend_radius()),
        Some(r) if r.is_finite() && r >= 0.0 => Ok(r),
        Some(_) => Err(B123dError::invalid_argument(
            "radius must be finite and non-negative",
        )),
    }
}

/// Validate a `(start_gap, end_gap)` pair for finite values.
pub fn validate_gap_pair(gaps: (f64, f64)) -> Result<(f64, f64)> {
    if !gaps.0.is_finite() || !gaps.1.is_finite() {
        return Err(B123dError::invalid_argument("gaps must be finite numbers"));
    }
    Ok(gaps)
}

/// Distance from a bend tangent line to the virtual sharp corner (inner or
/// outer mould line).
///
/// Fails if `|angle_deg| >= 180` because extended faces of a 180° bend never
/// meet. Mirrors upstream `_virtual_sharp`.
pub fn virtual_sharp(angle_deg: f64, radius: f64, thickness: f64, outer: bool) -> Result<f64> {
    if !angle_deg.is_finite() || angle_deg.abs() >= 180.0 {
        return Err(B123dError::invalid_argument(
            "virtual sharp requires |angle| < 180 degrees (extended faces of a 180 degree bend never meet)",
        ));
    }
    let reach = (0.5 * angle_deg.abs() * DEG2RAD).tan();
    let r = if outer { radius + thickness } else { radius };
    Ok(r * reach)
}

/// Distance back from a bend line / free edge to the bend's near tangent line
/// for a given [`BendPosition`].
///
/// Mirrors upstream `_fold_setback`.
pub fn fold_setback(
    position: BendPosition,
    angle_deg: f64,
    radius: f64,
    thickness: f64,
    allowance: f64,
) -> Result<f64> {
    match position {
        BendPosition::BendOutside => Ok(0.0),
        BendPosition::Center => Ok(0.5 * allowance),
        BendPosition::MaterialInside => virtual_sharp(angle_deg, radius, thickness, false),
        BendPosition::MaterialOutside => virtual_sharp(angle_deg, radius, thickness, true),
    }
}

/// Convert a flange drawing length into the flat wall length along the flange
/// according to [`LengthMode`] (`Diagonal`, `Vertical`, `Horizontal`).
///
/// Mirrors upstream `_wall_length`.
pub fn wall_length(length: f64, length_mode: LengthMode, angle_deg: f64) -> Result<f64> {
    if !length.is_finite() || length <= 0.0 {
        return Err(B123dError::invalid_argument("length must be positive"));
    }
    match length_mode {
        LengthMode::Diagonal => Ok(length),
        LengthMode::Vertical => {
            let s = (angle_deg.abs() * DEG2RAD).sin().abs();
            if s < TOLERANCE {
                return Err(B123dError::invalid_argument(
                    "a 180 degree wall lies along its face and has no height - LengthMode::Vertical needs another angle",
                ));
            }
            Ok(length / s)
        }
        LengthMode::Horizontal => {
            let c = (angle_deg.abs() * DEG2RAD).cos().abs();
            if c < TOLERANCE {
                return Err(B123dError::invalid_argument(
                    "a 90 degree wall stands square to its face and has no run along it - LengthMode::Horizontal needs another angle",
                ));
            }
            Ok(length / c)
        }
    }
}

/// Orient `face` so its center normal agrees with `desired_normal`.
///
/// Mirrors upstream `_orient_face`.
pub fn orient_face(face: &Face, desired_normal: Vector) -> Result<Face> {
    let desired = desired_normal.try_normalized()?;
    let (_, normal) = face_center_normal(face)?;
    if normal.dot(desired) < 0.0 {
        face.reversed()
    } else {
        Ok(face.clone())
    }
}

/// Return the faces of `shell` sharing `edge` (by OCCT `IsSame`), optionally
/// filtered to a specific surface [`GeomType`].
///
/// Mirrors upstream `_neighbours`.
pub fn neighbours(edge: &Edge, shell: &Shell, kind: Option<GeomType>) -> Result<Vec<Face>> {
    if shell.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for face in shell.faces()? {
        let shares_edge = face
            .edges()?
            .iter()
            .any(|candidate| candidate.is_same(edge));
        if !shares_edge {
            continue;
        }
        if let Some(expected_kind) = kind {
            if face_geom_type(&face)? != expected_kind {
                continue;
            }
        }
        out.push(face);
    }
    Ok(out)
}

/// Return the single sheet face adjacent to a linear free boundary `edge`.
///
/// Mirrors upstream `_support_face`.
pub fn support_face(edge: &Edge, target: &Shell) -> Result<Face> {
    if edge.geom_type()? != GeomType::Line {
        return Err(B123dError::invalid_argument(
            "flange/hem edges must be linear",
        ));
    }
    let adjacent = neighbours(edge, target, None)?;
    if adjacent.len() != 1 {
        return Err(B123dError::invalid_argument(format!(
            "selected edge must be a free sheet boundary with exactly one adjacent face, found {}",
            adjacent.len()
        )));
    }
    Ok(adjacent.into_iter().next().expect("checked len == 1"))
}

/// Compute `(outward, normal)` for `edge` on `support`:
/// - `outward`: unit in-plane direction pointing *away* from `support`'s material
///   across `edge`.
/// - `normal`: unit surface normal of `support` at `edge`'s midpoint.
///
/// Uses an interior point-in-face classification probe so it works purely
/// through `b123d-topology` (handling both holes and outer boundaries, as well
/// as arbitrary edge orientations). Mirrors upstream `_outward_direction`.
pub fn outward_direction(edge: &Edge, support: &Face) -> Result<(Vector, Vector)> {
    let mid = edge_midpoint(edge)?;
    let normal = face_normal_at_point(support, mid)?.try_normalized()?;
    let tangent = edge
        .tangent_at(0.5, PositionMode::Length)?
        .try_normalized()?;
    let cand = tangent.cross(normal).try_normalized()?;

    // Probe a small step along `+cand` and `-cand` inside the support plane to
    // determine which side holds face material.
    let len = edge.length()?;
    let step = (len * 1e-3).clamp(1e-4, 0.1);
    let plus_inside = support
        .is_inside_2d(mid + cand * step, TOLERANCE)
        .unwrap_or(false);
    let minus_inside = support
        .is_inside_2d(mid - cand * step, TOLERANCE)
        .unwrap_or(false);

    let outward = match (plus_inside, minus_inside) {
        (true, false) => -cand,
        (false, true) => cand,
        _ => {
            // Fallback using face center vector projected into the face plane.
            let (center, _) = face_center_normal(support)?;
            let to_center = center - mid;
            if to_center.dot(cand) > 0.0 {
                -cand
            } else {
                cand
            }
        }
    };

    Ok((outward.try_normalized()?, normal))
}

/// Compute the axis a cylindrical bend rolls about: one `radius` from `near`
/// along `±normal`, running along `across × normal`.
///
/// Mirrors upstream `_bend_axis`.
pub fn bend_axis(
    near: Vector,
    across: Vector,
    normal: Vector,
    angle_deg: f64,
    radius: f64,
) -> Result<Axis> {
    let sign = if angle_deg > 0.0 { 1.0 } else { -1.0 };
    let dir = across.cross(normal).try_normalized()?;
    Axis::new(near + normal * (radius * sign), dir)
}

/// Area threshold below which a boolean fragment on a planar face is treated as
/// a numerical sliver and discarded.
pub fn negligible_area(face: &Face) -> f64 {
    let diag = face
        .bounding_box(false, 0.0)
        .map(|bb| bb.diagonal())
        .unwrap_or(1.0)
        .max(1.0);
    (diag * TOLERANCE).max(1e-10)
}

/// Extract planar faces from a boolean result shape, filtering out sliver
/// fragments below [`negligible_area`].
///
/// Mirrors upstream `_planar_pieces`.
pub fn planar_pieces(shape: &Shape) -> Result<Vec<Face>> {
    if shape.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for raw in extract_subshapes(shape, ShapeType::Face)? {
        let face = Face::try_from(raw)?;
        let area = face.area().unwrap_or(0.0);
        if area > negligible_area(&face) {
            out.push(face);
        }
    }
    Ok(out)
}

/// Return the parts of planar `face` lying on one side of the line through
/// `origin` with outward normal `across` (`beyond = true` -> `Keep::Top`,
/// `beyond = false` -> `Keep::Bottom`).
///
/// Mirrors upstream `_fold_pieces`.
pub fn fold_pieces(face: &Face, origin: Vector, across: Vector, beyond: bool) -> Result<Vec<Face>> {
    let plane = Plane::from_normal(origin, across)?;
    let keep = if beyond { Keep::Top } else { Keep::Bottom };
    let split = face.split_by_plane(&plane, keep)?;
    planar_pieces(&split)
}

/// Extract the parts of coplanar `faces` between `start` and optional `end`
/// along `across` from `near`, fusing multiple fragments when present.
///
/// Mirrors upstream `_band`.
pub fn band(
    faces: &[Face],
    near: Vector,
    across: Vector,
    start: f64,
    end: Option<f64>,
) -> Result<Vec<Face>> {
    let mut pieces = Vec::new();
    for face in faces {
        for beyond in fold_pieces(face, near + across * start, across, true)? {
            if let Some(end_dist) = end {
                pieces.extend(fold_pieces(
                    &beyond,
                    near + across * end_dist,
                    across,
                    false,
                )?);
            } else {
                pieces.push(beyond);
            }
        }
    }
    if pieces.len() > 1 {
        let first = pieces[0].as_shape();
        let rest: Vec<&Shape> = pieces[1..].iter().map(ShapeInput::as_shape).collect();
        let fused = first.fuse_many(rest)?;
        return planar_pieces(&fused);
    }
    Ok(pieces)
}

/// Returns `true` if `first` and `second` share a non-degenerate stretch of
/// boundary (not merely a single vertex).
///
/// Mirrors upstream `_touch_along_an_edge`.
pub fn touch_along_an_edge(first: &impl ShapeInput, second: &impl ShapeInput) -> Result<bool> {
    let s1 = first.as_shape();
    let s2 = second.as_shape();
    for (one, other) in [(s1, s2), (s2, s1)] {
        for edge in one.edges() {
            let mut all_touch = true;
            for t in [0.25, 0.5, 0.75] {
                let pt = edge.position_at(t, PositionMode::Length)?;
                let dist = other.distance_to_point(pt)?;
                if dist >= TOLERANCE {
                    all_touch = false;
                    break;
                }
            }
            if all_touch {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

// ---------------------------------------------------------------------------
// Analytic sheet-metal B-Rep surface primitives (zero direct OCCT FFI)
// ---------------------------------------------------------------------------

/// Linearly extrude an [`Edge`] along `direction` into a single [`Face`].
pub fn extrude_edge_to_face(edge: &Edge, direction: Vector) -> Result<Face> {
    if direction.length() <= TOLERANCE {
        return Err(B123dError::invalid_argument(
            "extrude direction must be non-zero",
        ));
    }
    let extruded = extrude_shape(edge, direction)?;
    let faces = extract_subshapes(&extruded, ShapeType::Face)?;
    if faces.len() != 1 {
        return Err(B123dError::topology_mismatch(
            "single Face",
            format!("{} faces from edge extrusion", faces.len()),
        ));
    }
    Face::try_from(faces.into_iter().next().expect("checked len == 1"))
}

/// Construct an exact analytic cylindrical bend [`Face`] by rolling straight
/// `near` edge through `angle_deg` at reference `radius` about the bend axis
/// determined by `(outward, normal)`, oriented so its midpoint normal matches
/// the sheet inside direction.
///
/// Builds the exact partial cylinder via `Solid::make_cylinder_on_plane` and
/// extracts its single cylindrical face, keeping `b123d-builder` strictly
/// acyclic (no direct `b123d-occt-sys` dependency).
pub fn revolve_edge_to_bend_face(
    near: &Edge,
    outward: Vector,
    normal: Vector,
    angle_deg: f64,
    radius: f64,
) -> Result<Face> {
    check_bend_angle(angle_deg)?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(B123dError::invalid_argument(
            "bend surface radius must be strictly positive",
        ));
    }
    let (p0, p1) = edge_endpoints(near)?;
    let width = (p1 - p0).length();
    if width <= TOLERANCE {
        return Err(B123dError::invalid_geometry(
            "bend near edge has zero length",
        ));
    }
    let edge_dir = (p1 - p0).try_normalized()?;
    let outward_u = outward.try_normalized()?;
    let normal_u = normal.try_normalized()?;
    let sign = if angle_deg > 0.0 { 1.0 } else { -1.0 };

    // Cylinder local frame:
    // - At theta = 0, point on cylinder is `origin + radius * x_dir` => lands on `near`.
    // - Increasing theta moves along `+y_dir` => matches `+outward`.
    // - Cylinder axis is `z_dir = x_dir × y_dir`, parallel to `edge_dir`.
    let x_dir = (-normal_u * sign).try_normalized()?;
    let y_dir = outward_u;
    let z_dir = x_dir.cross(y_dir).try_normalized()?;

    let base_pt = if edge_dir.dot(z_dir) >= 0.0 { p0 } else { p1 };
    let axis_origin = base_pt + normal_u * (radius * sign);
    let cyl_plane = Plane::from_origin_x_y(axis_origin, x_dir, y_dir)?;

    let cyl_solid = Solid::make_cylinder_on_plane(radius, width, cyl_plane, angle_deg.abs())?;
    let mut cyl_faces = Vec::new();
    for raw in extract_subshapes(&cyl_solid, ShapeType::Face)? {
        let f = Face::try_from(raw)?;
        if face_geom_type(&f)? == GeomType::Cylinder {
            cyl_faces.push(f);
        }
    }
    if cyl_faces.len() != 1 {
        return Err(B123dError::unfold_failure(format!(
            "expected 1 cylindrical bend face from cylinder sweep, found {}",
            cyl_faces.len()
        )));
    }
    let bend_face = cyl_faces.into_iter().next().expect("checked len == 1");

    // Desired midpoint normal is `normal` rotated halfway through `angle_deg`
    // around the bend axis direction `outward × normal`.
    let spin_dir = outward_u.cross(normal_u).try_normalized()?;
    let spin_axis = Axis::new(Vector::new(0.0, 0.0, 0.0), spin_dir)?;
    let desired_mid_normal = normal_u.rotate(spin_axis, 0.5 * angle_deg);
    orient_face(&bend_face, desired_mid_normal)
}

/// Sew a slice of sheet faces into a single reference [`Shell`].
///
/// When `faces` contains a single face (e.g., an initial flat sheet blank),
/// wraps that face directly as a single-face [`Shell`] because OCCT's
/// `BRepBuilderAPI_Sewing` requires at least two faces to emit a `TopoDS_Shell`.
pub fn sew_sheet_faces(faces: &[Face]) -> Result<Shell> {
    if faces.is_empty() {
        return Err(B123dError::unfold_failure(
            "sheet operation produced no faces",
        ));
    }
    if faces.len() == 1 {
        return Ok(Shell(faces[0].as_shape().clone()));
    }
    Shell::sew_faces(faces, TOLERANCE)
}

// ---------------------------------------------------------------------------
// `BendZone` & setback strip analysis (mirrors upstream `_BendZone`)
// ---------------------------------------------------------------------------

/// Where a flange's bend starts in the frame of the free edge it comes from.
///
/// Mirrors upstream `operations_sheet._BendZone`.
#[derive(Clone, Debug)]
pub struct BendZone {
    /// The free edge with `(start_gap, end_gap)` applied.
    pub edge: Edge,
    /// The bend's near tangent line, set back from `edge` by `-outward * setback`.
    pub near: Edge,
    /// Unit in-plane direction pointing away from the supporting face across `edge`.
    pub outward: Vector,
    /// Unit normal of the supporting face (direction a positive angle folds toward).
    pub normal: Vector,
}

impl BendZone {
    /// Place a bend zone on a free `edge` of `support` with `(start_gap, end_gap)`
    /// and `setback` back into `support`.
    ///
    /// Mirrors upstream `_bend_zone`.
    pub fn new(edge: &Edge, support: &Face, gaps: (f64, f64), setback: f64) -> Result<Self> {
        let gaps = validate_gap_pair(gaps)?;
        let (outward, normal) = outward_direction(edge, support)?;
        let (p0, p1) = edge_endpoints(edge)?;
        let length = (p1 - p0).length();
        if gaps.0 + gaps.1 >= length - TOLERANCE {
            return Err(B123dError::invalid_argument(
                "gaps leave no bend width on the edge",
            ));
        }
        let tangent = (p1 - p0).try_normalized()?;
        let gapped = Edge::make_line(p0 + tangent * gaps.0, p1 - tangent * gaps.1)?;
        let near = if setback.abs() <= TOLERANCE {
            gapped.clone()
        } else {
            Edge::try_from(gapped.as_shape().translated(-outward * setback)?)?
        };
        Ok(Self {
            edge: gapped,
            near,
            outward,
            normal,
        })
    }
}

/// Output of [`compute_bend_zones`]: each bend zone paired with the flat pieces
/// carved from its supporting face, plus rebuilt and replaced supporting faces.
#[derive(Clone, Debug)]
pub struct BendZonesResult {
    /// `(zone, taken_pieces)` in the same order as input edges (grouped by support).
    pub zoned: Vec<(BendZone, Vec<Face>)>,
    /// Rebuilt supporting faces with setback strips removed.
    pub rebuilt: Vec<Face>,
    /// Original supporting faces replaced by `rebuilt`.
    pub replaced: Vec<Face>,
}

/// How far past one end (`end = 0` or `1`) of `edge` the setback strip must run
/// to cleanly consume an oblique corner sliver (`<= 45°` lean).
///
/// Mirrors upstream `_oblique_reach`.
pub fn oblique_reach(
    edge: &Edge,
    support: &Face,
    zone: &BendZone,
    setback: f64,
    gap: f64,
    end: usize,
) -> Result<f64> {
    if gap > 0.0 || setback <= TOLERANCE {
        return Ok(0.0);
    }
    let (p0, p1) = edge_endpoints(edge)?;
    let corner = if end == 0 { p0 } else { p1 };
    let edge_dir = (p1 - p0).try_normalized()?;
    let along = if end == 0 { edge_dir } else { -edge_dir };

    for side in support.edges()? {
        if side.is_same(edge) || side.geom_type()? != GeomType::Line {
            continue;
        }
        let (s0, s1) = edge_endpoints(&side)?;
        let d0 = (s0 - corner).length();
        let d1 = (s1 - corner).length();
        if d0.min(d1) > TOLERANCE {
            continue;
        }
        let far_pt = if d0 >= d1 { s0 } else { s1 };
        let away = far_pt - corner;
        let back = -away.dot(zone.outward);
        let lean = -away.dot(along);
        if back < setback - TOLERANCE || !(lean > 0.0 && lean <= back * (1.0 + 1e-9)) {
            return Ok(0.0);
        }
        return Ok(setback * lean / back);
    }
    Ok(0.0)
}

/// Compute the `(low, high)` span along `zone.near` covered by the setback strip.
///
/// Mirrors upstream `_zone_span`.
pub fn zone_span(
    edge: &Edge,
    support: &Face,
    zone: &BendZone,
    gaps: (f64, f64),
    setback: f64,
) -> Result<(f64, f64)> {
    let reach0 = oblique_reach(edge, support, zone, setback, gaps.0, 0)?;
    let reach1 = oblique_reach(edge, support, zone, setback, gaps.1, 1)?;
    let near_len = zone.near.length()?;
    Ok((-reach0, near_len + reach1))
}

/// Build the rectangular setback strip face from `zone.near` across `span`
/// extruded outward by `setback`, oriented to `zone.normal`.
///
/// Mirrors upstream `_strip_take`.
pub fn strip_take(zone: &BendZone, span: (f64, f64), setback: f64) -> Result<Face> {
    let (n0, n1) = edge_endpoints(&zone.near)?;
    let tangent = (n1 - n0).try_normalized()?;
    let strip_edge = Edge::make_line(n0 + tangent * span.0, n0 + tangent * span.1)?;
    let face = extrude_edge_to_face(&strip_edge, zone.outward * setback)?;
    orient_face(&face, zone.normal)
}

/// Build the setback strip face for a flanged `edge` on `support`.
///
/// Mirrors upstream `_zone_take`.
pub fn zone_take(
    edge: &Edge,
    support: &Face,
    zone: &BendZone,
    gaps: (f64, f64),
    setback: f64,
) -> Result<Face> {
    let span = zone_span(edge, support, zone, gaps, setback)?;
    strip_take(zone, span, setback)
}

/// Place [`BendZone`]s on free `edges` of `target` and carve setback strips
/// from supporting faces (rebuilding each affected face once).
///
/// Mirrors upstream `_bend_zones`.
pub fn compute_bend_zones(
    target: &Shell,
    edges: &[Edge],
    gaps: (f64, f64),
    setback: f64,
) -> Result<BendZonesResult> {
    let gaps = validate_gap_pair(gaps)?;
    let mut by_support: Vec<(Face, Vec<Edge>)> = Vec::new();
    for edge in edges {
        let support = support_face(edge, target)?;
        if let Some((_, group)) = by_support
            .iter_mut()
            .find(|(known, _)| known.is_same(&support))
        {
            group.push(edge.clone());
        } else {
            by_support.push((support, vec![edge.clone()]));
        }
    }

    let mut zoned = Vec::new();
    let mut rebuilt = Vec::new();
    let mut replaced = Vec::new();

    for (support, group) in by_support {
        let mut zones = Vec::with_capacity(group.len());
        for edge in &group {
            zones.push(BendZone::new(edge, &support, gaps, setback)?);
        }
        if setback < TOLERANCE {
            for zone in zones {
                zoned.push((zone, Vec::new()));
            }
            continue;
        }

        let mut takes = Vec::with_capacity(group.len());
        for (edge, zone) in group.iter().zip(zones.iter()) {
            takes.push(zone_take(edge, &support, zone, gaps, setback)?);
        }

        for i in 0..takes.len() {
            for prev in &takes[..i] {
                let overlap = takes[i].as_shape().intersect(prev.as_shape())?;
                if !planar_pieces(&overlap)?.is_empty() {
                    return Err(B123dError::invalid_argument(format!(
                        "the bends of two flanged edges overlap where they are set back from their edges - leave gaps wider than {setback:.4} at the ends that meet"
                    )));
                }
            }
        }

        let take_refs: Vec<&Shape> = takes.iter().map(ShapeInput::as_shape).collect();
        let cut = support.as_shape().cut_many(take_refs)?;
        let remainder = planar_pieces(&cut)?;
        if remainder.is_empty() {
            return Err(B123dError::invalid_argument(format!(
                "the bend does not fit - it takes {setback:.4} of sheet before the edge and there is no face left behind it"
            )));
        }

        for (zone, take) in zones.into_iter().zip(takes) {
            let inter = support.as_shape().intersect(take.as_shape())?;
            zoned.push((zone, planar_pieces(&inter)?));
        }
        rebuilt.extend(remainder);
        replaced.push(support);
    }

    Ok(BendZonesResult {
        zoned,
        rebuilt,
        replaced,
    })
}

// ---------------------------------------------------------------------------
// `FoldSite`: fold-line partition & reassembly (mirrors upstream `_FoldSite`)
// ---------------------------------------------------------------------------

/// Extract the innermost [`Face`] from `bend_line.topo_path` (determining which
/// side of the fold stays fixed).
///
/// Mirrors upstream `_selected_face`.
pub fn selected_face(bend_line: &Edge) -> Result<Face> {
    for step in bend_line.as_shape().topo_path.iter().rev() {
        if step.shape_type() == ShapeType::Face {
            return Face::try_from(step.clone());
        }
    }
    Err(B123dError::invalid_argument(
        "bend_line was not selected through a face, so which side of it stays put is unknown - select the edge from the face that stays",
    ))
}

/// Resolve and validate the planar face of `target` through which `line` was
/// selected.
///
/// Mirrors upstream `_fold_face`.
pub fn fold_face(target: &Shell, line: &Edge, what: &str) -> Result<Face> {
    let selected = selected_face(line)?;
    let face = target
        .faces()?
        .into_iter()
        .find(|f| f.is_same(&selected))
        .ok_or_else(|| {
            B123dError::invalid_argument(format!(
                "the face {what} was selected from is not part of the sheet being folded"
            ))
        })?;
    if face_geom_type(&face)? != GeomType::Plane {
        return Err(B123dError::invalid_argument(format!(
            "{what} must be selected through a planar face"
        )));
    }
    Ok(face)
}

/// Breadth-/depth-first traversal of all faces in `shell` reachable from
/// `seeds` without crossing `blocked`.
///
/// Mirrors upstream `_reachable_faces`.
pub fn reachable_faces(shell: &Shell, seeds: &[Face], blocked: &Face) -> Result<Vec<Face>> {
    let mut found: Vec<Face> = seeds.to_vec();
    let mut frontier: Vec<Face> = seeds.to_vec();
    while let Some(current) = frontier.pop() {
        for edge in current.edges()? {
            for neighbour in neighbours(&edge, shell, None)? {
                if neighbour.is_same(blocked) {
                    continue;
                }
                if found.iter().any(|seen| seen.is_same(&neighbour)) {
                    continue;
                }
                found.push(neighbour.clone());
                frontier.push(neighbour);
            }
        }
    }
    Ok(found)
}

/// Locate the single coplanar planar face on the opposite side of `bend_line`
/// from `face`.
///
/// Mirrors upstream `_fold_partner`.
pub fn fold_partner(shell: &Shell, face: &Face, bend_line: &Edge) -> Result<Face> {
    let beyond: Vec<Face> = neighbours(bend_line, shell, None)?
        .into_iter()
        .filter(|other| !other.is_same(face))
        .collect();
    if beyond.len() != 1 {
        return Err(B123dError::invalid_argument(format!(
            "bend_line must be shared with exactly one other face, and {} were found",
            beyond.len()
        )));
    }
    let partner = beyond.into_iter().next().expect("checked len == 1");
    if face_geom_type(&partner)? != GeomType::Plane {
        return Err(B123dError::invalid_argument(
            "the face across bend_line is already bent, not flat",
        ));
    }
    let (_, n1) = face_center_normal(face)?;
    let (_, n2) = face_center_normal(&partner)?;
    if n1.cross(n2).length() > TOLERANCE {
        return Err(B123dError::invalid_argument(
            "the face across bend_line is not coplanar with it",
        ));
    }
    Ok(partner)
}

/// Determine all faces that swing with `partner`, rejecting closed loops that
/// would tear the sheet.
///
/// Mirrors upstream `_fold_moving_faces`.
pub fn fold_moving_faces(shell: &Shell, face: &Face, partner: &Face) -> Result<Vec<Face>> {
    let moving = reachable_faces(shell, std::slice::from_ref(partner), face)?;
    let staying = reachable_faces(shell, std::slice::from_ref(face), partner)?;
    for near in &staying {
        if moving.iter().any(|far| near.is_same(far)) {
            return Err(B123dError::invalid_argument(
                "material reaches around the bend line to both sides, so the fold would tear it rather than carry it",
            ));
        }
    }
    Ok(moving)
}

/// Partition of a sheet around a fold line into fixed, set-back, rolled, and
/// rigidly carried faces.
///
/// Mirrors upstream `operations_sheet._FoldSite`.
#[derive(Clone, Debug)]
pub struct FoldSite {
    /// Coplanar face across the fold line.
    pub partner: Face,
    /// All faces reachable on the moving side of the fold.
    pub moving: Vec<Face>,
    /// Fixed face normal (direction a positive bend angle folds toward).
    pub normal: Vector,
    /// Unit in-plane direction across the fold line away from the fixed face.
    pub across: Vector,
    /// Origin point on the bend's near tangent line.
    pub near: Vector,
    /// Faces that stay flat on the fixed side.
    pub fixed: Vec<Face>,
    /// Pieces of the fixed face past the near line taken by a set-back bend.
    pub beyond: Vec<Face>,
    /// Pieces of `partner` that roll into the bend.
    pub rolled: Vec<Face>,
    /// Pieces of `partner` carried rigidly with the swinging side.
    pub carried: Vec<Face>,
}

impl FoldSite {
    /// Analyze a fold along `line` on planar `face` of `shell`, splitting the
    /// sheet at `setback` before `line` and `reach` past `line`.
    ///
    /// Mirrors upstream `_fold_site`.
    pub fn analyze(
        shell: &Shell,
        face: &Face,
        line: &Edge,
        setback: f64,
        reach: f64,
        what: &str,
    ) -> Result<Self> {
        let partner = fold_partner(shell, face, line)?;
        let moving = fold_moving_faces(shell, face, &partner)?;
        let zone = BendZone::new(line, face, (0.0, 0.0), setback)?;
        let across = zone.outward;
        let normal = zone.normal;
        let (near, _) = edge_endpoints(&zone.near)?;
        let far = near + across * (setback + reach);

        let before = fold_pieces(&partner, near, across, false)?;
        let mut band_pieces = Vec::new();
        let mut onward = Vec::new();
        for piece in fold_pieces(&partner, near, across, true)? {
            band_pieces.extend(fold_pieces(&piece, far, across, false)?);
            onward.extend(fold_pieces(&piece, far, across, true)?);
        }

        // Collect all collinear stretches shared between `face` and `partner`
        // (handles holes/cutouts sitting on the fold line).
        let (start, end_pt) = edge_endpoints(line)?;
        let direction = (end_pt - start).try_normalized()?;
        let mut stretches = Vec::new();
        for edge in face.edges()? {
            if edge.geom_type()? != GeomType::Line {
                continue;
            }
            let shares_partner = neighbours(&edge, shell, None)?
                .iter()
                .any(|other| other.is_same(&partner));
            if !shares_partner {
                continue;
            }
            let (e0, e1) = edge_endpoints(&edge)?;
            if (e0 - start).cross(direction).length() < TOLERANCE
                && (e1 - start).cross(direction).length() < TOLERANCE
            {
                stretches.push(edge);
            }
        }

        let mut rolled = Vec::new();
        let mut unrolled_band = Vec::new();
        for piece in band_pieces {
            let mut touches = false;
            for stretch in &stretches {
                if touch_along_an_edge(&piece, stretch)? {
                    touches = true;
                    break;
                }
            }
            if touches {
                rolled.push(piece);
            } else {
                unrolled_band.push(piece);
            }
        }

        let mut stays = Vec::new();
        let mut carried_before = Vec::new();
        for piece in before {
            let mut touches = false;
            for r in &rolled {
                if touch_along_an_edge(&piece, r)? {
                    touches = true;
                    break;
                }
            }
            if touches {
                stays.push(piece);
            } else {
                carried_before.push(piece);
            }
        }

        let mut carried = unrolled_band;
        carried.extend(carried_before);
        carried.extend(onward);
        if carried.len() > 1 {
            let first = carried[0].as_shape();
            let rest: Vec<&Shape> = carried[1..].iter().map(ShapeInput::as_shape).collect();
            carried = planar_pieces(&first.fuse_many(rest)?)?;
        }

        // Check that stationary hinged pieces do not collide with / attach to
        // swinging pieces (which would tear the sheet).
        let mut swinging: Vec<Face> = carried.clone();
        for other in &moving {
            if !other.is_same(&partner) {
                swinging.push(other.clone());
            }
        }
        for kept in &stays {
            for other in &swinging {
                if touch_along_an_edge(kept, other)? {
                    return Err(B123dError::invalid_argument(format!(
                        "the face across the {what} line reaches back behind the line and is joined to what the fold moves, so the fold would tear it"
                    )));
                }
            }
        }

        let (fixed_base, beyond) = if setback < TOLERANCE {
            (vec![face.clone()], Vec::new())
        } else {
            let (mut low, mut high) = zone_span(line, face, &zone, (0.0, 0.0), setback)?;
            let (_, near_end) = edge_endpoints(&zone.near)?;
            let tangent = (near_end - near).try_normalized()?;
            for piece in &rolled {
                for v in piece.vertices()? {
                    let along = (v.to_vector() - near).dot(tangent);
                    low = low.min(along);
                    high = high.max(along);
                }
            }
            let take = strip_take(&zone, (low, high), setback)?;
            let beyond_pieces = planar_pieces(&face.as_shape().intersect(take.as_shape())?)?;
            let fixed_pieces = planar_pieces(&face.as_shape().cut(take.as_shape())?)?;
            (fixed_pieces, beyond_pieces)
        };

        if fixed_base.is_empty() {
            return Err(B123dError::invalid_argument(format!(
                "the {what} does not fit - it takes {setback:.4} of sheet before its line"
            )));
        }

        let mut fixed = fixed_base;
        fixed.extend(stays);

        Ok(Self {
            partner,
            moving,
            normal,
            across,
            near,
            fixed,
            beyond,
            rolled,
            carried,
        })
    }
}

/// Reassemble the folded sheet from rebuilt `faces` plus untouched/moved
/// remaining faces of `shell`.
///
/// Mirrors upstream `_reassemble`.
pub fn reassemble_folded_shell<F>(
    shell: &Shell,
    face: &Face,
    site: &FoldSite,
    faces: Vec<Face>,
    mut carry: F,
) -> Result<Shell>
where
    F: FnMut(&Face) -> Result<Face>,
{
    let mut rebuilt = faces;
    for other in shell.faces()? {
        if other.is_same(face) || other.is_same(&site.partner) {
            continue;
        }
        let swings = site.moving.iter().any(|moved| other.is_same(moved));
        if swings {
            rebuilt.push(carry(&other)?);
        } else {
            rebuilt.push(other);
        }
    }
    sew_sheet_faces(&rebuilt)
}

// ---------------------------------------------------------------------------
// `SheetFaceTracker` & `SheetOpContext`: FaceMap + History tracking
// ---------------------------------------------------------------------------

/// Tracks sheet face provenance (`FaceMap<Face>`) and accumulated OCCT
/// [`ShapeHistory`] steps (`HistoryChain`) across sequential bends, flanges,
/// cuts, miters, reliefs, and unfolds.
#[derive(Debug, Default)]
pub struct SheetFaceTracker {
    /// Maps each face of the current shell to its originating face.
    face_map: FaceMap<Face>,
    /// Ordered history chain across multi-step sheet operations.
    history: HistoryChain,
}

impl SheetFaceTracker {
    /// Initialize a tracker for `shell`, mapping each current face to itself.
    pub fn from_shell(shell: &Shell) -> Result<Self> {
        let mut face_map = FaceMap::new();
        if !shell.is_empty() {
            for face in shell.faces()? {
                face_map.insert(&face, face.clone());
            }
        }
        Ok(Self {
            face_map,
            history: HistoryChain::new(),
        })
    }

    /// Borrow the current `current_face -> origin_face` [`FaceMap`].
    #[inline]
    pub fn face_map(&self) -> &FaceMap<Face> {
        &self.face_map
    }

    /// Mutably borrow the current [`FaceMap`].
    #[inline]
    pub fn face_map_mut(&mut self) -> &mut FaceMap<Face> {
        &mut self.face_map
    }

    /// Borrow the accumulated [`HistoryChain`].
    #[inline]
    pub fn history_chain(&self) -> &HistoryChain {
        &self.history
    }

    /// Look up the original face provenance for `face`.
    #[inline]
    pub fn origin_of(&self, face: &Face) -> Option<&Face> {
        self.face_map.get(face)
    }

    /// Propagate tracked faces across an OCCT [`ShapeHistory`] step using
    /// `b123d_topology::sheet_utils::remap_face_map`, appending `history` to
    /// the chain.
    pub fn update_from_history(
        &mut self,
        source_faces: &[Face],
        history: ShapeHistory,
    ) -> Result<()> {
        let remapped = remap_face_map(&self.face_map, source_faces, &history)?;
        if !remapped.is_empty() {
            self.face_map = remapped;
        }
        self.history.push(history);
        Ok(())
    }

    /// Explicitly record that `old_face` was split/rebuilt into `new_faces`,
    /// inheriting `old_face`'s origin provenance onto every replacement face.
    pub fn record_replacement(&mut self, old_face: &Face, new_faces: &[Face]) {
        let origin = self
            .face_map
            .get(old_face)
            .cloned()
            .unwrap_or_else(|| old_face.clone());
        self.face_map.remove(old_face);
        for nf in new_faces {
            self.face_map.insert(nf, origin.clone());
        }
    }

    /// Register a newly generated face (e.g., a new bend cylinder or flange leg)
    /// as its own provenance root.
    pub fn record_generated(&mut self, new_face: &Face) {
        self.face_map.insert(new_face, new_face.clone());
    }

    /// Compose an [`UnfoldOutput`]'s `flat_face -> sheet_face` map with this
    /// tracker's `sheet_face -> origin_face` map so every developed flat face
    /// resolves back to its original tracked face.
    pub fn map_unfold_to_origins(&self, unfold: &UnfoldOutput) -> FaceMap<Face> {
        let mut out = FaceMap::new();
        for (&flat_key, unfolded) in unfold.face_map.iter() {
            let origin = self
                .face_map
                .get(&unfolded.sheet_face)
                .cloned()
                .unwrap_or_else(|| unfolded.sheet_face.clone());
            out.insert_key(flat_key, origin);
        }
        out
    }
}

#[allow(clippy::large_enum_variant)]
enum SheetOpTarget<'a> {
    Builder(&'a mut BuildSheet),
    Algebra(Shell),
}

/// Unified execution context for all Wave 3B sheet-metal operations (`flange`,
/// `bend`, `jog`, `hem`, `miter`, `corner_relief`, `bend_relief`,
/// `corner_fill`, `unfold`).
///
/// Works identically whether operating on an active [`BuildSheet`] (Builder
/// mode) or a standalone [`Shell`] + [`SheetMetalParameters`] (Algebra mode),
/// while tracking face provenance via [`SheetFaceTracker`].
pub struct SheetOpContext<'a> {
    target: SheetOpTarget<'a>,
    parameters: SheetMetalParameters,
    tracker: SheetFaceTracker,
}

impl<'a> SheetOpContext<'a> {
    /// Enter a sheet operation targeting an active [`BuildSheet`].
    pub fn from_builder(builder: &'a mut BuildSheet) -> Result<Self> {
        let parameters = builder.sheet_parameters;
        parameters.validate()?;
        let tracker = SheetFaceTracker::from_shell(&builder.sheet_local)?;
        Ok(Self {
            target: SheetOpTarget::Builder(builder),
            parameters,
            tracker,
        })
    }

    /// Enter a sheet operation in Algebra mode on a standalone [`Shell`].
    pub fn from_shell(shell: Shell, parameters: SheetMetalParameters) -> Result<Self> {
        parameters.validate()?;
        let tracker = SheetFaceTracker::from_shell(&shell)?;
        Ok(Self {
            target: SheetOpTarget::Algebra(shell),
            parameters,
            tracker,
        })
    }

    /// Resolve the owning [`Shell`] from Algebra-mode `edges` via `topo_path` /
    /// `topo_parent` (accepting `Shell`, `Face`, or `Sketch` parents, matching
    /// upstream `_target_shell`).
    pub fn from_edges_algebra(edges: &[Edge], parameters: SheetMetalParameters) -> Result<Self> {
        if edges.is_empty() {
            return Err(B123dError::invalid_argument(
                "sheet operation requires at least one edge",
            ));
        }
        let first = edges[0].as_shape();
        for step in &first.topo_path {
            if step.shape_type() == ShapeType::Shell {
                return Self::from_shell(Shell::try_from(step.clone())?, parameters);
            }
        }
        if let Some(parent) = first.topo_parent() {
            match parent.shape_type() {
                ShapeType::Shell => {
                    return Self::from_shell(Shell::try_from(parent.clone())?, parameters);
                }
                ShapeType::Face => {
                    let face = Face::try_from(parent.clone())?;
                    return Self::from_shell(sew_sheet_faces(&[face])?, parameters);
                }
                ShapeType::Compound => {
                    let faces: Vec<Face> = extract_subshapes(parent, ShapeType::Face)?
                        .into_iter()
                        .map(Face::try_from)
                        .collect::<Result<Vec<_>>>()?;
                    if !faces.is_empty() {
                        return Self::from_shell(sew_sheet_faces(&faces)?, parameters);
                    }
                }
                _ => {}
            }
        }
        Err(B123dError::invalid_argument(
            "edges must belong to a sheet Face, Sketch, or Shell",
        ))
    }

    /// Borrow the active target [`Shell`].
    #[inline]
    pub fn target_shell(&self) -> &Shell {
        match &self.target {
            SheetOpTarget::Builder(b) => &b.sheet_local,
            SheetOpTarget::Algebra(s) => s,
        }
    }

    /// Sheet-metal parameters for this operation.
    #[inline]
    pub fn parameters(&self) -> &SheetMetalParameters {
        &self.parameters
    }

    /// Resolve an explicit optional `radius` against `self.parameters`.
    #[inline]
    pub fn resolved_bend_radius(&self, radius: Option<f64>) -> Result<f64> {
        resolved_bend_radius(&self.parameters, radius)
    }

    /// Borrow the [`SheetFaceTracker`].
    #[inline]
    pub fn tracker(&self) -> &SheetFaceTracker {
        &self.tracker
    }

    /// Mutably borrow the [`SheetFaceTracker`].
    #[inline]
    pub fn tracker_mut(&mut self) -> &mut SheetFaceTracker {
        &mut self.tracker
    }

    /// Verify that every shape in `shapes` belongs to the current target sheet
    /// (catching stale selections made before an earlier resew).
    ///
    /// Mirrors upstream `_current_sheet`.
    pub fn validate_shapes_in_sheet(&self, shapes: &[&Shape], what: &str) -> Result<()> {
        let shell = self.target_shell();
        if shell.is_empty() {
            return Err(B123dError::builder_state(format!(
                "{what} are not part of an empty sheet"
            )));
        }
        let sheet_verts = shell.vertices()?;
        let sheet_edges = shell.edges()?;
        let sheet_faces = shell.faces()?;

        for shape in shapes {
            let found = match shape.shape_type() {
                ShapeType::Vertex => {
                    let v = Vertex::try_from((*shape).clone())?;
                    let pt = v.to_vector();
                    sheet_verts
                        .iter()
                        .any(|c| (c.to_vector() - pt).length() <= TOLERANCE)
                }
                ShapeType::Edge => sheet_edges.iter().any(|c| c.is_same(shape)),
                ShapeType::Face => sheet_faces.iter().any(|c| c.is_same(shape)),
                _ => false,
            };
            if !found {
                return Err(B123dError::invalid_argument(format!(
                    "{what} are not part of the current sheet (every operation resews the shell - select again from the current sheet)"
                )));
            }
        }
        Ok(())
    }

    /// Sew `additions` into the current sheet after removing `replaced` faces,
    /// updating [`SheetFaceTracker`] and publishing back to [`BuildSheet`] if
    /// in Builder mode.
    ///
    /// Mirrors upstream `_apply_faces`.
    pub fn apply_faces(&mut self, additions: Vec<Face>, replaced: &[Face]) -> Result<Shell> {
        let current_faces = if self.target_shell().is_empty() {
            Vec::new()
        } else {
            self.target_shell().faces()?.into_vec()
        };
        let mut kept: Vec<Face> = current_faces
            .into_iter()
            .filter(|f| !replaced.iter().any(|old| f.is_same(old)))
            .collect();
        for add in &additions {
            self.tracker.record_generated(add);
        }
        let brought: Vec<Shape> = additions.iter().map(|f| f.as_shape().clone()).collect();
        kept.extend(additions);
        let before = if self.target_shell().is_empty() {
            Vec::new()
        } else {
            vec![self.target_shell().as_shape().clone()]
        };
        let new_shell = sew_sheet_faces(&kept)?;
        let history = ShapeHistory::empty().with_inputs(before, brought);
        self.publish(new_shell, Some(history))
    }

    /// Replace the active sheet with `new_shell`, optionally attaching
    /// `history`, and return the updated [`Shell`].
    ///
    /// Mirrors upstream `_publish`.
    pub fn publish(&mut self, new_shell: Shell, history: Option<ShapeHistory>) -> Result<Shell> {
        let source_faces = if self.target_shell().is_empty() {
            Vec::new()
        } else {
            self.target_shell().faces()?.into_vec()
        };
        if let Some(ref hist) = history {
            // Re-key tracked faces if OCCT history recorded modifications.
            let remapped = remap_face_map(self.tracker.face_map(), &source_faces, hist)?;
            if !remapped.is_empty() {
                *self.tracker.face_map_mut() = remapped;
            }
        }
        match &mut self.target {
            SheetOpTarget::Builder(builder) => {
                builder.add_to_context(
                    &[new_shell.as_shape().clone()],
                    false,
                    false,
                    Mode::Replace,
                )?;
                if let Some(hist) = history {
                    builder.set_last_history(hist);
                }
                Ok(builder.sheet_local.clone())
            }
            SheetOpTarget::Algebra(shell) => {
                *shell = new_shell.clone();
                if let Some(hist) = history {
                    self.tracker.history.push(hist);
                }
                Ok(new_shell)
            }
        }
    }

    /// Unfold the active sheet onto `Plane::xy()` using `b123d-topology`'s
    /// neutral-axis unfolder (handling single-face flat blanks directly).
    pub fn unfold(&self) -> Result<UnfoldOutput> {
        let shell = self.target_shell();
        let faces = shell.faces()?;
        if faces.len() == 1 && face_geom_type(&faces[0]).ok() == Some(GeomType::Plane) {
            let orig = faces[0].clone();
            let mut flat_face = if orig.is_coplanar(&Plane::xy()).unwrap_or(false) {
                orig.clone()
            } else {
                let plane = orig.geom_plane()?;
                let moved = orig.as_shape().moved(plane.location().inverse())?;
                let local_face = Face::try_from(moved)?;
                let (center, _) = face_center_normal(&local_face)?;
                let z_shift = Location::from_position(Vector::new(0.0, 0.0, -center.z));
                Face::try_from(local_face.as_shape().moved(z_shift)?)?
            };
            if let Ok((_, normal)) = face_center_normal(&flat_face) {
                if normal.z < 0.0 {
                    flat_face = flat_face.reversed()?;
                }
            }
            let mut face_map = FaceMap::new();
            face_map.insert(
                &flat_face,
                UnfoldedFace {
                    sheet_face: orig,
                    is_bend: false,
                    angle: 0.0,
                    inside_radius: 0.0,
                    neutral_radius: 0.0,
                    bend_line: None,
                    up: true,
                },
            );
            return Ok(UnfoldOutput::new(Shell(flat_face.into_shape()), face_map));
        }
        unfold_shell(shell, Some(self.parameters))
    }

    /// Check if `shape` is present in the active sheet via [`BuildContextExt`].
    pub fn contains_shape(&self, shape: &impl ShapeInput) -> bool {
        match &self.target {
            SheetOpTarget::Builder(b) => shape.is_in_sheet(b),
            SheetOpTarget::Algebra(s) => {
                let target = shape.as_shape();
                match target.shape_type() {
                    ShapeType::Edge => s
                        .edges()
                        .map(|es| es.iter().any(|e| e.is_same(target)))
                        .unwrap_or(false),
                    ShapeType::Face => s
                        .faces()
                        .map(|fs| fs.iter().any(|f| f.is_same(target)))
                        .unwrap_or(false),
                    _ => false,
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::SheetSurface;
    use b123d_topology::sheet_utils::reference_radius;

    fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: expected {expected:.9}, got {actual:.9} (diff = {:.3e})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn brentq_solves_teardrop_hem_equation() {
        // Upstream teardrop hem equation:
        //   f(leg) = leg - width + bend_width + t * sin(2 * atan(r / leg)) = 0
        let thickness = 1.0;
        let radius = 2.0;
        let bend_width = radius + thickness; // 3.0
        let width = 10.0;

        let eq =
            |leg: f64| leg - width + bend_width + thickness * (2.0 * (radius / leg).atan()).sin();
        let leg = brentq_default(eq, width - bend_width - thickness, width - bend_width)
            .expect("teardrop equation should converge");
        assert!(eq(leg).abs() < 1e-10, "residual too large: {}", eq(leg));
        assert!(leg > width - bend_width - thickness && leg < width - bend_width);
    }

    #[test]
    fn setback_and_wall_length_math() {
        let vs_in = virtual_sharp(90.0, 2.0, 1.0, false).unwrap();
        let vs_out = virtual_sharp(90.0, 2.0, 1.0, true).unwrap();
        assert_close(vs_in, 2.0, 1e-12, "inner sharp 90deg");
        assert_close(vs_out, 3.0, 1e-12, "outer sharp 90deg");
        assert!(virtual_sharp(180.0, 2.0, 1.0, false).is_err());

        assert_close(
            fold_setback(BendPosition::BendOutside, 90.0, 2.0, 1.0, 4.0).unwrap(),
            0.0,
            1e-12,
            "bend outside setback",
        );
        assert_close(
            fold_setback(BendPosition::Center, 90.0, 2.0, 1.0, 4.0).unwrap(),
            2.0,
            1e-12,
            "center setback",
        );
        assert_close(
            wall_length(10.0, LengthMode::Vertical, 30.0).unwrap(),
            20.0,
            1e-12,
            "vertical wall length at 30deg",
        );
        assert_close(
            wall_length(10.0, LengthMode::Horizontal, 60.0).unwrap(),
            20.0,
            1e-12,
            "horizontal wall length at 60deg",
        );
        assert!(wall_length(10.0, LengthMode::Horizontal, 90.0).is_err());
    }

    #[test]
    fn bend_zone_revolve_sew_and_unfold_roundtrip() {
        // Create a 20x10 rectangular base flat on Plane.XY.
        let base = Face::make_rect(20.0, 10.0, &Plane::xy()).unwrap();
        let params = SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap();
        let mut sheet_builder = BuildSheet::new(params).unwrap();
        sheet_builder
            .add_to_context(&[base.as_shape().clone()], false, false, Mode::Add)
            .unwrap();

        let mut ctx = SheetOpContext::from_builder(&mut sheet_builder).unwrap();
        // Pick the +X free boundary edge (x = +10).
        let plus_x_edge = ctx
            .target_shell()
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| {
                let mid = edge_midpoint(e).unwrap();
                (mid.x - 10.0).abs() < 1e-4 && mid.y.abs() < 1e-4
            })
            .expect("expected +X boundary edge");

        let support = support_face(&plus_x_edge, ctx.target_shell()).unwrap();
        let zone = BendZone::new(&plus_x_edge, &support, (0.0, 0.0), 0.0).unwrap();
        assert_close(zone.outward.x, 1.0, 1e-6, "outward +X");
        assert_close(zone.normal.z, 1.0, 1e-6, "normal +Z");

        // Build a 90° bend + 15 mm vertical flange leg.
        let angle = 90.0;
        let radius = reference_radius(2.0, ctx.parameters(), angle);
        let bend = revolve_edge_to_bend_face(&zone.near, zone.outward, zone.normal, angle, radius)
            .unwrap();
        let axis = bend_axis(
            edge_endpoints(&zone.near).unwrap().0,
            zone.outward,
            zone.normal,
            angle,
            radius,
        )
        .unwrap();
        let end_edge = Edge::try_from(zone.near.as_shape().rotated(axis, angle).unwrap()).unwrap();
        let spin = Axis::new(Vector::new(0.0, 0.0, 0.0), axis.direction).unwrap();
        let leg_dir = zone.outward.rotate(spin, angle);
        let leg_normal = zone.normal.rotate(spin, angle);
        let leg = orient_face(
            &extrude_edge_to_face(&end_edge, leg_dir * 15.0).unwrap(),
            leg_normal,
        )
        .unwrap();

        let folded = ctx.apply_faces(vec![bend, leg], &[]).unwrap();
        assert_eq!(folded.faces().unwrap().len(), 3);

        // Unfold the folded L-bracket and verify flat pattern provenance!
        let unfolded = ctx.unfold().unwrap();
        assert_eq!(unfolded.flat.faces().unwrap().len(), 3);
        let origin_map = ctx.tracker().map_unfold_to_origins(&unfolded);
        assert_eq!(origin_map.len(), 3);
    }

    #[test]
    fn compute_bend_zones_with_setback_splits_support_face() {
        let base = Face::make_rect(20.0, 10.0, &Plane::xy()).unwrap();
        let shell = sew_sheet_faces(&[base]).unwrap();
        let plus_x_edge = shell
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| {
                let mid = edge_midpoint(e).unwrap();
                (mid.x - 10.0).abs() < 1e-4 && mid.y.abs() < 1e-4
            })
            .expect("expected +X edge");

        let res = compute_bend_zones(&shell, &[plus_x_edge], (0.0, 0.0), 3.0).unwrap();
        assert_eq!(res.zoned.len(), 1);
        assert_eq!(res.replaced.len(), 1);
        assert_eq!(res.rebuilt.len(), 1);
        // 20x10 minus 3x10 setback strip = 17x10 = 170.0
        assert_close(res.rebuilt[0].area().unwrap(), 170.0, 1e-3, "rebuilt area");
        // Taken strip area = 3x10 = 30.0
        assert_eq!(res.zoned[0].1.len(), 1);
        assert_close(
            res.zoned[0].1[0].area().unwrap(),
            30.0,
            1e-3,
            "taken strip area",
        );
    }

    #[test]
    fn fold_site_analyzes_coplanar_split_sheet() {
        // Two coplanar 10x10 faces meeting along x = 0: left [-10,0] and right [0,10].
        let left = Face::try_from(
            Face::make_rect(10.0, 10.0, &Plane::xy())
                .unwrap()
                .as_shape()
                .translated((-5.0, 0.0, 0.0))
                .unwrap(),
        )
        .unwrap();
        let right = Face::try_from(
            Face::make_rect(10.0, 10.0, &Plane::xy())
                .unwrap()
                .as_shape()
                .translated((5.0, 0.0, 0.0))
                .unwrap(),
        )
        .unwrap();
        let shell = sew_sheet_faces(&[left, right]).unwrap();
        assert_eq!(shell.faces().unwrap().len(), 2);

        // Select the left face (center.x < 0) and pick its shared fold edge at x = 0.
        let fixed_face = shell
            .faces()
            .unwrap()
            .into_iter()
            .find(|f| face_center_normal(f).unwrap().0.x < 0.0)
            .expect("left face");
        let fold_edge = fixed_face
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| edge_midpoint(e).unwrap().x.abs() < 1e-4)
            .expect("shared fold edge at x = 0");

        let site = FoldSite::analyze(&shell, &fixed_face, &fold_edge, 0.0, 2.0, "bend").unwrap();
        assert_close(site.across.x, 1.0, 1e-6, "fold across +X");
        assert_close(site.normal.z, 1.0, 1e-6, "fold normal +Z");
        assert_eq!(site.fixed.len(), 1);
        assert_eq!(site.rolled.len(), 1);
        assert_eq!(site.carried.len(), 1);
        assert_close(
            site.rolled[0].area().unwrap(),
            20.0,
            1e-3,
            "rolled strip 2x10",
        );
        assert_close(
            site.carried[0].area().unwrap(),
            80.0,
            1e-3,
            "carried leg 8x10",
        );
    }
}
