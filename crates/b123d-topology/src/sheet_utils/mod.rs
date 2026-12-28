//! Sheet-metal parameters, bend-allowance engineering math, face
//! classification, thickness extraction, face-adjacency graph construction,
//! and [`FaceMap`] helpers for `b123d-topology`.
//!
//! Mirrors upstream `build123d/sheet_utils.py`. The flat-pattern unfolder
//! (`unfold.rs`) will be wired in Wave 2B (`Carbon-W2-19`).

pub mod unfold;

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::TAU;

use b123d_core::constants::{RAD2DEG, TOLERANCE};
use b123d_core::enums::{BendPosition, GeomType, ShapeOrientation, ShapeType, SheetSurface};
use b123d_core::geometry::{Axis, Location, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo;
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::fillet_offset;
use b123d_occt_sys::geom;
use b123d_occt_sys::topo_ds;

pub use crate::types::{FaceId, FaceMap, SheetMetalParameters, UnfoldOutput, UnfoldedFace};

use crate::types::{Edge, Face, Shape, ShapeHistory, Shell, Solid, Wire};

// ---------------------------------------------------------------------------
// Constants (upstream: sheet_utils.py)
// ---------------------------------------------------------------------------

/// The smallest inside radius a bend is modeled with (`1e-3`).
///
/// A fold with no gap, such as a flat hem, would otherwise have an inside
/// radius of zero and coincident legs that neither a surface nor a solid can
/// represent cleanly in B-Rep geometry.
pub const MIN_BEND_RADIUS: f64 = 1e-3;

/// Maximum cross-product magnitude between adjacent face normals at a shared
/// edge before the join is treated as a sharp kink rather than tangent
/// (`1e-4`, approximately `0.0057°`).
pub const TANGENT_TOLERANCE: f64 = 1e-4;

/// Sentinel threshold above which OCCT surface bounds are treated as infinite.
const OCCT_INFINITE_BOUND: f64 = 1.0e90;

// ---------------------------------------------------------------------------
// Core sheet-metal neutral-axis & K-factor bend development math
// ---------------------------------------------------------------------------

/// Neutral-axis bend radius $R_n = R_i + K \cdot t$.
///
/// The neutral fiber lies at a fraction `k_factor` of `thickness` measured
/// outward from the compressed (`inside_radius`) surface of the bend.
#[inline]
pub fn neutral_radius(inside_radius: f64, thickness: f64, k_factor: f64) -> f64 {
    inside_radius + k_factor * thickness
}

/// Arc length of flat sheet consumed by a bend along its neutral fiber:
///
/// $$BA = |\theta| \cdot (R_i + K \cdot t)$$
///
/// where `angle_rad` is the bend angle in **radians** (`0` = flat, `π/2` =
/// 90° bend).
#[inline]
pub fn bend_allowance(angle_rad: f64, inside_radius: f64, thickness: f64, k_factor: f64) -> f64 {
    angle_rad.abs() * neutral_radius(inside_radius, thickness, k_factor)
}

/// Outside setback (OSSB): distance from the bend tangent line to the outer
/// virtual sharp (intersection of the extended outer flange planes):
///
/// $$OSSB = (R_i + t) \cdot \tan\left(\frac{|\theta|}{2}\right)$$
///
/// where `angle_rad` is the bend angle in **radians** (`0 <= |angle_rad| < π`).
#[inline]
pub fn outside_setback(angle_rad: f64, inside_radius: f64, thickness: f64) -> f64 {
    (angle_rad.abs() * 0.5).tan() * (inside_radius + thickness)
}

/// Inside setback (ISSB): distance from the bend tangent line to the inner
/// virtual sharp (intersection of the extended inner flange planes):
///
/// $$ISSB = R_i \cdot \tan\left(\frac{|\theta|}{2}\right)$$
#[inline]
pub fn inside_setback(angle_rad: f64, inside_radius: f64) -> f64 {
    (angle_rad.abs() * 0.5).tan() * inside_radius
}

/// Bend deduction (BD): amount subtracted from the sum of the two outside
/// flange dimensions to obtain the flat blank length:
///
/// $$BD = 2 \cdot OSSB - BA = 2(R_i + t)\tan\left(\frac{|\theta|}{2}\right) - |\theta|(R_i + K t)$$
///
/// Equivalently, $L_{\text{flat}} = L_1 + L_2 - BD$.
#[inline]
pub fn bend_deduction(angle_rad: f64, inside_radius: f64, thickness: f64, k_factor: f64) -> f64 {
    2.0 * outside_setback(angle_rad, inside_radius, thickness)
        - bend_allowance(angle_rad, inside_radius, thickness, k_factor)
}

/// Recover the effective K-factor from a measured bend allowance:
///
/// $$K = \frac{BA / |\theta| - R_i}{t}$$
pub fn k_factor_from_allowance(
    angle_rad: f64,
    inside_radius: f64,
    thickness: f64,
    allowance: f64,
) -> Result<f64> {
    if !angle_rad.is_finite() || angle_rad.abs() <= TOLERANCE {
        return Err(B123dError::invalid_argument(
            "angle_rad must be finite and non-zero",
        ));
    }
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err(B123dError::invalid_argument("thickness must be positive"));
    }
    if !inside_radius.is_finite() || inside_radius < 0.0 {
        return Err(B123dError::invalid_argument(
            "inside_radius can't be negative",
        ));
    }
    if !allowance.is_finite() || allowance < 0.0 {
        return Err(B123dError::invalid_argument("allowance can't be negative"));
    }
    Ok((allowance / angle_rad.abs() - inside_radius) / thickness)
}

/// Offset from a bend line back toward the fixed flange to the bend's near
/// tangent line for a given [`BendPosition`].
///
/// Mirrors the [`BendPosition`] contract in `b123d_core::enums`:
/// - [`BendPosition::BendOutside`] — `0.0`
/// - [`BendPosition::MaterialInside`] — `R_i * tan(|θ| / 2)`
/// - [`BendPosition::MaterialOutside`] — `(R_i + t) * tan(|θ| / 2)`
/// - [`BendPosition::Center`] — `0.5 * BA`
#[inline]
pub fn bend_position_offset(
    position: BendPosition,
    angle_rad: f64,
    inside_radius: f64,
    thickness: f64,
    k_factor: f64,
) -> f64 {
    match position {
        BendPosition::BendOutside => 0.0,
        BendPosition::MaterialInside => inside_setback(angle_rad, inside_radius),
        BendPosition::MaterialOutside => outside_setback(angle_rad, inside_radius, thickness),
        BendPosition::Center => 0.5 * bend_allowance(angle_rad, inside_radius, thickness, k_factor),
    }
}

// ---------------------------------------------------------------------------
// Upstream `SheetMetalParameters` surface-offset & reference-radius helpers
// ---------------------------------------------------------------------------

/// Signed `(inside_offset, outside_offset)` from a reference shell to its two
/// physical sheet faces.
///
/// Matches upstream `build123d.sheet_utils.material_offsets`.
#[inline]
pub fn material_offsets(parameters: &SheetMetalParameters) -> (f64, f64) {
    let t = parameters.thickness;
    match parameters.sheet_surface {
        SheetSurface::Inside => (0.0, -t),
        SheetSurface::Outside => (t, 0.0),
        SheetSurface::Mid => (0.5 * t, -0.5 * t),
        SheetSurface::Neutral => (parameters.k_factor * t, -(1.0 - parameters.k_factor) * t),
    }
}

/// Distance from the compressed inside face of a bend to the reference shell
/// surface.
///
/// The inside of a bend is the side nearer the bend axis, which swaps between
/// the two faces of the sheet when the bend direction reverses (`positive_bend`
/// = `true` vs `false`). Matches upstream `build123d.sheet_utils.surface_offset`.
#[inline]
pub fn surface_offset(parameters: &SheetMetalParameters, positive_bend: bool) -> f64 {
    let t = parameters.thickness;
    match parameters.sheet_surface {
        SheetSurface::Mid => 0.5 * t,
        SheetSurface::Neutral => {
            let k = parameters.k_factor;
            (if positive_bend { k } else { 1.0 - k }) * t
        }
        SheetSurface::Inside => {
            if positive_bend {
                0.0
            } else {
                t
            }
        }
        SheetSurface::Outside => {
            if positive_bend {
                t
            } else {
                0.0
            }
        }
    }
}

/// Convert a physical inside bend radius to the radius of the reference shell
/// surface, clamped to at least [`MIN_BEND_RADIUS`].
///
/// Matches upstream `build123d.sheet_utils.reference_radius`.
#[inline]
pub fn reference_radius(
    inside_radius: f64,
    parameters: &SheetMetalParameters,
    bend_angle_deg: f64,
) -> f64 {
    let offset = surface_offset(parameters, bend_angle_deg > 0.0);
    (inside_radius + offset).max(MIN_BEND_RADIUS)
}

/// Compute the neutral-axis radius of a bend from the radius of its cylindrical
/// reference face (`source_radius`).
///
/// Matches upstream `build123d.sheet_utils.neutral_radius`.
pub fn neutral_radius_from_reference(
    source_radius: f64,
    parameters: &SheetMetalParameters,
    positive_bend: bool,
) -> Result<f64> {
    parameters.validate()?;
    let inside = source_radius - surface_offset(parameters, positive_bend);
    let radius = neutral_radius(inside, parameters.thickness, parameters.k_factor);
    if !radius.is_finite() || radius <= 0.0 {
        return Err(B123dError::invalid_argument(
            "Sheet parameters produce a non-positive neutral radius",
        ));
    }
    Ok(radius)
}

/// Bend allowance for an angle expressed in **degrees** using
/// [`SheetMetalParameters`].
///
/// Matches upstream `build123d.sheet_utils.bend_allowance`.
#[inline]
pub fn bend_allowance_deg(
    inside_radius: f64,
    bend_angle_deg: f64,
    parameters: &SheetMetalParameters,
) -> f64 {
    bend_allowance(
        bend_angle_deg.to_radians(),
        inside_radius,
        parameters.thickness,
        parameters.k_factor,
    )
}

// ---------------------------------------------------------------------------
// Low-level OCCT topology & surface query helpers (shared with `unfold.rs`)
// ---------------------------------------------------------------------------

#[inline]
fn vec_from_arr(a: [f64; 3]) -> Vector {
    Vector::new(a[0], a[1], a[2])
}

#[inline]
fn arr_from_vec(v: Vector) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// Explore all unique sub-shapes of `shape` having `target_type` (deduplicated
/// by OCCT `IsSame` in discovery order).
pub(crate) fn explore_subshapes(shape: &Shape, target_type: ShapeType) -> Result<Vec<Shape>> {
    if shape.is_empty() {
        return Ok(Vec::new());
    }
    let compound = topo_ds::shape_explore(
        shape.as_occt(),
        target_type.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;

    let count = topo_ds::compound_nb_children(&compound);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let child = topo_ds::compound_get_child(&compound, idx).map_err(B123dError::occt)?;
        out.push(Shape::from_raw(child));
    }
    Ok(out)
}

fn explore_faces(shape: &Shape) -> Result<Vec<Face>> {
    explore_subshapes(shape, ShapeType::Face)?
        .into_iter()
        .map(Face::try_from)
        .collect()
}

fn explore_edges(shape: &Shape) -> Result<Vec<Edge>> {
    explore_subshapes(shape, ShapeType::Edge)?
        .into_iter()
        .map(Edge::try_from)
        .collect()
}

fn explore_wires(shape: &Shape) -> Result<Vec<Wire>> {
    explore_subshapes(shape, ShapeType::Wire)?
        .into_iter()
        .map(Wire::try_from)
        .collect()
}

/// Return the [`GeomType`] of `face`'s underlying surface.
pub fn face_geom_type(face: &Face) -> Result<GeomType> {
    let occt = face.try_as_occt()?;
    let raw = geom::face_surface_type(occt).map_err(B123dError::occt)?;
    Ok(GeomType::from_occt_surface_int(raw).unwrap_or(GeomType::Other))
}

/// Return the topological start and end 3D points of `edge`, respecting
/// `TopAbs_REVERSED`.
pub fn edge_endpoints(edge: &Edge) -> Result<(Vector, Vector)> {
    let occt = edge.try_as_occt()?;
    let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
    let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let p_first = vec_from_arr(geom::geom_curve_value(&curve, u_first).map_err(B123dError::occt)?);
    let p_last = vec_from_arr(geom::geom_curve_value(&curve, u_last).map_err(B123dError::occt)?);
    if edge.shape_orientation() == ShapeOrientation::Reversed {
        Ok((p_last, p_first))
    } else {
        Ok((p_first, p_last))
    }
}

/// Return the parametric midpoint 3D position of `edge`.
pub fn edge_midpoint(edge: &Edge) -> Result<Vector> {
    let occt = edge.try_as_occt()?;
    let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
    let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let u_mid = 0.5 * (u_first + u_last);
    let pt = geom::geom_curve_value(&curve, u_mid).map_err(B123dError::occt)?;
    Ok(vec_from_arr(pt))
}

/// Compute trimmed parametric `(u_min, u_max, v_min, v_max)` bounds for `face`.
///
/// Combines OCCT `ShapeAnalysis_Edge::BoundUV` across the face's boundary edges
/// with intermediate edge-curve sampling (handling closed circles/disks and
/// seam edges on periodic cylindrical surfaces).
pub fn face_uv_bounds(face: &Face) -> Result<(f64, f64, f64, f64)> {
    let occt = face.try_as_occt()?;
    let surface = geom::face_geom_surface(occt).map_err(B123dError::occt)?;
    let geom_kind = face_geom_type(face)?;
    let edges = explore_edges(face)?;

    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut has_seam = false;

    for edge in &edges {
        if fillet_offset::ffi::shape_analysis_edge_is_seam(edge.as_occt(), occt) {
            has_seam = true;
        }
        let b = fillet_offset::ffi::shape_analysis_edge_bound_uv(edge.as_occt(), occt);
        if b.valid {
            u_min = u_min.min(b.first_u).min(b.last_u);
            u_max = u_max.max(b.first_u).max(b.last_u);
            v_min = v_min.min(b.first_v).min(b.last_v);
            v_max = v_max.max(b.first_v).max(b.last_v);
        }

        // For non-line edges (such as a single closed circle bounding a planar
        // disk or an oblique cut on a cylinder), sample intermediate points on
        // the 3D curve and project them onto the surface so interior extrema
        // are captured.
        let curve_kind = geom::edge_curve_type(edge.as_occt())
            .ok()
            .and_then(GeomType::from_occt_curve_int)
            .unwrap_or(GeomType::Other);
        let needs_sampling = !b.valid || curve_kind != GeomType::Line;
        if needs_sampling {
            if let (Ok(curve), Ok([t0, t1])) = (
                geom::edge_geom_curve(edge.as_occt()),
                geom::edge_curve_bounds(edge.as_occt()),
            ) {
                const SAMPLES: usize = 8;
                for i in 0..=SAMPLES {
                    let frac = (i as f64) / (SAMPLES as f64);
                    let t = t0 + frac * (t1 - t0);
                    if let Ok(pt) = geom::geom_curve_value(&curve, t) {
                        if let Ok(proj) = geom::geom_project_point_on_surface(&surface, pt) {
                            if proj.found {
                                // On a cylinder, avoid folding U across the 0/2π seam
                                // when BoundUV already established the angular span.
                                if geom_kind != GeomType::Cylinder || !b.valid {
                                    u_min = u_min.min(proj.u);
                                    u_max = u_max.max(proj.u);
                                }
                                v_min = v_min.min(proj.v);
                                v_max = v_max.max(proj.v);
                            }
                        }
                    }
                }
            }
        }
    }

    if geom_kind == GeomType::Cylinder && has_seam && (u_max - u_min) < TAU - 1e-4 {
        u_min = 0.0;
        u_max = TAU;
    }

    // Fallback to raw surface bounds when finite.
    if !u_min.is_finite() || !u_max.is_finite() || !v_min.is_finite() || !v_max.is_finite() {
        let [su1, su2, sv1, sv2] = geom::geom_surface_bounds(&surface).map_err(B123dError::occt)?;
        if [su1, su2, sv1, sv2]
            .into_iter()
            .all(|val| val.is_finite() && val.abs() < OCCT_INFINITE_BOUND)
        {
            return Ok((su1, su2, sv1, sv2));
        }
        return Err(B123dError::invalid_geometry(
            "unable to determine finite UV bounds for face",
        ));
    }

    Ok((u_min, u_max, v_min, v_max))
}

/// Evaluate the topological outward unit normal of `face` at raw surface
/// parameters `(u, v)`, respecting `ShapeOrientation::Reversed`.
pub fn face_normal_at_uv(face: &Face, u: f64, v: f64) -> Result<Vector> {
    let occt = face.try_as_occt()?;
    let surface = geom::face_geom_surface(occt).map_err(B123dError::occt)?;
    let raw = vec_from_arr(geom::geom_surface_normal(&surface, u, v).map_err(B123dError::occt)?);
    let unit = raw.try_normalized()?;
    if face.shape_orientation() == ShapeOrientation::Reversed {
        Ok(-unit)
    } else {
        Ok(unit)
    }
}

/// Evaluate the topological outward unit normal of `face` at the closest
/// surface point to `point`, respecting `ShapeOrientation::Reversed`.
pub fn face_normal_at_point(face: &Face, point: Vector) -> Result<Vector> {
    let occt = face.try_as_occt()?;
    let surface = geom::face_geom_surface(occt).map_err(B123dError::occt)?;
    let proj = geom::geom_project_point_on_surface(&surface, arr_from_vec(point))
        .map_err(B123dError::occt)?;
    if !proj.found {
        return Err(B123dError::invalid_geometry(
            "failed to project point onto face surface",
        ));
    }
    let raw = vec_from_arr(
        geom::geom_surface_normal(&surface, proj.u, proj.v).map_err(B123dError::occt)?,
    );
    let unit = raw.try_normalized()?;
    if face.shape_orientation() == ShapeOrientation::Reversed {
        Ok(-unit)
    } else {
        Ok(unit)
    }
}

/// Evaluate a representative 3D point on `face` and its topological outward
/// unit normal.
pub fn face_center_normal(face: &Face) -> Result<(Vector, Vector)> {
    let occt = face.try_as_occt()?;
    let surface = geom::face_geom_surface(occt).map_err(B123dError::occt)?;
    let (u_min, u_max, v_min, v_max) = face_uv_bounds(face)?;
    let u_mid = 0.5 * (u_min + u_max);
    let v_mid = 0.5 * (v_min + v_max);
    let point =
        vec_from_arr(geom::geom_surface_value(&surface, u_mid, v_mid).map_err(B123dError::occt)?);
    let raw =
        vec_from_arr(geom::geom_surface_normal(&surface, u_mid, v_mid).map_err(B123dError::occt)?);
    let unit = raw.try_normalized()?;
    let normal = if face.shape_orientation() == ShapeOrientation::Reversed {
        -unit
    } else {
        unit
    };
    Ok((point, normal))
}

// ---------------------------------------------------------------------------
// Cylindrical bend inspection
// ---------------------------------------------------------------------------

/// Geometric characterization of a cylindrical bend face extracted from OCCT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BendInfo {
    /// Cylinder axis (point on axis at mid-span and unit axial direction).
    pub axis: Axis,
    /// Radius of the cylindrical reference surface.
    pub source_radius: f64,
    /// Bend sweep angle in **radians** (`|u_max - u_min|`).
    pub angle_rad: f64,
    /// `true` when the cylindrical face bends toward its oriented normal
    /// (concave side facing the oriented normal).
    pub positive_bend: bool,
    /// Trimmed angular `U` parameter bounds `(u_min, u_max)` in radians.
    pub u_bounds: (f64, f64),
    /// Trimmed axial `V` parameter bounds `(v_min, v_max)` in model units.
    pub v_bounds: (f64, f64),
}

impl BendInfo {
    /// Bend sweep angle in **degrees**.
    #[inline]
    pub fn angle_deg(&self) -> f64 {
        self.angle_rad * RAD2DEG
    }

    /// Axial length (width) of the bend strip (`|v_max - v_min|`).
    #[inline]
    pub fn axial_span(&self) -> f64 {
        (self.v_bounds.1 - self.v_bounds.0).abs()
    }

    /// Resolve physical inside radius and neutral-axis radius using optional
    /// [`SheetMetalParameters`].
    pub fn resolved_radii(&self, parameters: Option<&SheetMetalParameters>) -> Result<(f64, f64)> {
        match parameters {
            None => Ok((self.source_radius, self.source_radius)),
            Some(params) => {
                let inside = self.source_radius - surface_offset(params, self.positive_bend);
                let neutral =
                    neutral_radius_from_reference(self.source_radius, params, self.positive_bend)?;
                Ok((inside, neutral))
            }
        }
    }
}

/// Extract cylinder axis, radius, UV bounds, sweep angle, and bend direction
/// from a cylindrical [`Face`].
///
/// Uses OCCT's exact `Geom_CylindricalSurface` parametrization
/// $P(u, v) = O + R(\cos u\,\hat{X} + \sin u\,\hat{Y}) + v\,\hat{Z}$ so the
/// radius and axis are recovered to machine precision without requiring a
/// dedicated cylinder FFI binding.
pub fn cylinder_info(face: &Face) -> Result<BendInfo> {
    let occt = face.try_as_occt()?;
    let geom_kind = face_geom_type(face)?;
    if geom_kind != GeomType::Cylinder {
        return Err(B123dError::invalid_geometry(format!(
            "cylinder_info requires a cylindrical face, got {geom_kind:?}"
        )));
    }

    let surface = geom::face_geom_surface(occt).map_err(B123dError::occt)?;
    let (u_min, u_max, v_min, v_max) = face_uv_bounds(face)?;
    let u_mid = 0.5 * (u_min + u_max);
    let v_mid = 0.5 * (v_min + v_max);

    let p0 =
        vec_from_arr(geom::geom_surface_value(&surface, u_mid, v_mid).map_err(B123dError::occt)?);
    let p_v = vec_from_arr(
        geom::geom_surface_value(&surface, u_mid, v_mid + 1.0).map_err(B123dError::occt)?,
    );
    let axis_dir = (p_v - p0).try_normalized()?;

    let n0_raw =
        vec_from_arr(geom::geom_surface_normal(&surface, u_mid, v_mid).map_err(B123dError::occt)?)
            .try_normalized()?;

    let du = 0.5_f64;
    let p1 = vec_from_arr(
        geom::geom_surface_value(&surface, u_mid + du, v_mid).map_err(B123dError::occt)?,
    );
    let n1_raw = vec_from_arr(
        geom::geom_surface_normal(&surface, u_mid + du, v_mid).map_err(B123dError::occt)?,
    )
    .try_normalized()?;

    let dn = n1_raw - n0_raw;
    let dn_sq = dn.length_squared();
    if dn_sq <= TOLERANCE * TOLERANCE {
        return Err(B123dError::invalid_geometry(
            "degenerate cylindrical surface normal variation",
        ));
    }
    let signed_radius = (p1 - p0).dot(dn) / dn_sq;
    let source_radius = signed_radius.abs();
    if !source_radius.is_finite() || source_radius <= TOLERANCE {
        return Err(B123dError::invalid_geometry(
            "cylindrical face has zero or non-finite radius",
        ));
    }

    let axis_origin = p0 - n0_raw * signed_radius;
    let axis = Axis::new(axis_origin, axis_dir)?;
    let topo_normal = if face.shape_orientation() == ShapeOrientation::Reversed {
        -n0_raw
    } else {
        n0_raw
    };
    let radial_out = p0 - axis_origin;
    let positive_bend = topo_normal.dot(radial_out) < 0.0;

    Ok(BendInfo {
        axis,
        source_radius,
        angle_rad: (u_max - u_min).abs(),
        positive_bend,
        u_bounds: (u_min, u_max),
        v_bounds: (v_min, v_max),
    })
}

/// Return whether a cylindrical face bends toward its oriented normal.
///
/// Matches upstream `build123d.sheet_utils.is_positive_bend`.
pub fn is_positive_bend(face: &Face) -> Result<bool> {
    Ok(cylinder_info(face)?.positive_bend)
}

/// Verify that two faces meeting along `edge` are tangent at the edge midpoint
/// within [`TANGENT_TOLERANCE`].
///
/// Mirrors upstream `build123d.sheet_utils._require_tangent`: rejects sharp
/// creases with no cylindrical bend between flats, as well as bends that leave
/// a flat off-tangent.
pub fn require_tangent(edge: &Edge, first: &Face, second: &Face) -> Result<()> {
    let middle = edge_midpoint(edge)?;
    let kind_first = face_geom_type(first)?;
    let kind_second = face_geom_type(second)?;
    let n0 = face_normal_at_point(first, middle)?;
    let n1 = face_normal_at_point(second, middle)?;

    if n0.cross(n1).length() < TANGENT_TOLERANCE {
        return Ok(());
    }

    let cos_angle = n0.dot(n1).abs().min(1.0);
    let angle_deg = cos_angle.acos() * RAD2DEG;
    let what = if kind_first == GeomType::Plane && kind_second == GeomType::Plane {
        format!("joins two flats at {angle_deg:.4}° with no bend between them")
    } else {
        format!("joins a flat to a bend {angle_deg:.4}° off its tangent")
    };
    Err(B123dError::unfold_failure(format!(
        "unfold develops bends, and the edge at ({:.3}, {:.3}, {:.3}) {what}: give the fold a bend radius",
        middle.x, middle.y, middle.z
    )))
}

// ---------------------------------------------------------------------------
// Face classification & sheet thickness extraction
// ---------------------------------------------------------------------------

/// Geometric role of a face inside a sheet-metal shell or thickened solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SheetFaceKind {
    /// Planar primary sheet face (flat flange or web).
    Planar,
    /// Cylindrical bend face transitioning between adjacent sheet flanges.
    CylindricalBend,
    /// Narrow perimeter/cut wall spanning the material thickness of a
    /// thickened sheet-metal solid.
    ThicknessEdge,
    /// Non-planar, non-cylindrical surface (cone, sphere, torus, B-spline, ...).
    Other(GeomType),
}

/// Compute the minimum in-plane caliper width of a planar face's outer wire
/// together with its outer perimeter and whether any straight edge matches
/// `thickness`.
fn planar_strip_metrics(
    face: &Face,
    thickness: f64,
    tol: f64,
) -> Result<(Option<f64>, Option<f64>, bool)> {
    let (_, normal) = face_center_normal(face)?;
    let wires = explore_wires(face)?;
    let outer_edges = if wires.len() <= 1 {
        explore_edges(face)?
    } else {
        // Select the wire with the largest bounding-box diagonal as the outer boundary.
        let mut best_wire: Option<&Wire> = None;
        let mut best_diag = -1.0_f64;
        for w in &wires {
            let bb =
                topo_ds::shape_bounding_box(w.as_occt(), true, 0.0).map_err(B123dError::occt)?;
            if !bb.is_void {
                let dx = bb.xmax - bb.xmin;
                let dy = bb.ymax - bb.ymin;
                let dz = bb.zmax - bb.zmin;
                let diag = (dx * dx + dy * dy + dz * dz).sqrt();
                if diag > best_diag {
                    best_diag = diag;
                    best_wire = Some(w);
                }
            }
        }
        match best_wire {
            Some(w) => explore_edges(w)?,
            None => explore_edges(face)?,
        }
    };

    let mut sample_pts: Vec<Vector> = Vec::new();
    let mut candidate_axes: Vec<Vector> = Vec::new();
    let mut perimeter = 0.0_f64;
    let mut has_thickness_edge = false;

    for edge in &outer_edges {
        if let Ok(len) = geom::edge_length(edge.as_occt()) {
            perimeter += len;
            let curve_kind = geom::edge_curve_type(edge.as_occt())
                .ok()
                .and_then(GeomType::from_occt_curve_int)
                .unwrap_or(GeomType::Other);
            if curve_kind == GeomType::Line && (len - thickness).abs() <= tol {
                has_thickness_edge = true;
            }
        }
        if let Ok((p0, p1)) = edge_endpoints(edge) {
            sample_pts.push(p0);
            sample_pts.push(p1);
            let d = p1 - p0;
            if let Ok(u) = d.try_normalized() {
                if let Ok(w) = normal.cross(u).try_normalized() {
                    candidate_axes.push(w);
                }
            }
        }
        // Sample midpoint for curved edges so circular boundaries are bounded properly.
        if let Ok(pm) = edge_midpoint(edge) {
            sample_pts.push(pm);
        }
    }

    let min_caliper_width = if !sample_pts.is_empty() && !candidate_axes.is_empty() {
        let mut best = f64::INFINITY;
        for axis in &candidate_axes {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for pt in &sample_pts {
                let proj = pt.dot(*axis);
                lo = lo.min(proj);
                hi = hi.max(proj);
            }
            best = best.min(hi - lo);
        }
        if best.is_finite() {
            Some(best)
        } else {
            None
        }
    } else {
        None
    };

    // For a single-wire uniform strip of length L and constant width w
    // (including curved L/U/Z bent end walls), P = 2L + 2w and A = wL, so:
    //   2w² - P·w + 2A = 0  ==>  w = (P - sqrt(P² - 16A)) / 4.
    let strip_width = if wires.len() <= 1 && perimeter > TOLERANCE {
        let props = topo_ds::shape_surface_props(face.as_occt()).map_err(B123dError::occt)?;
        let area = props.mass.abs();
        let disc = perimeter * perimeter - 16.0 * area;
        if disc >= -1e-6 * perimeter * perimeter {
            Some((perimeter - disc.max(0.0).sqrt()) * 0.25)
        } else {
            None
        }
    } else {
        None
    };

    Ok((min_caliper_width, strip_width, has_thickness_edge))
}

/// Classify a [`Face`] into planar sheet face, cylindrical bend face,
/// thickness edge face, or other geometry.
///
/// Pass `thickness = None` for zero-thickness reference shells (where every
/// planar face is [`SheetFaceKind::Planar`] and every cylindrical face is
/// [`SheetFaceKind::CylindricalBend`]). Pass `thickness = Some(t)` for faces of
/// a thickened sheet-metal solid so perimeter cut walls, bent end caps, and
/// full-circle drilled hole walls spanning `t` are identified as
/// [`SheetFaceKind::ThicknessEdge`].
pub fn classify_sheet_face(face: &Face, thickness: Option<f64>) -> Result<SheetFaceKind> {
    let geom_kind = face_geom_type(face)?;

    let Some(t) = thickness else {
        return Ok(match geom_kind {
            GeomType::Plane => SheetFaceKind::Planar,
            GeomType::Cylinder => SheetFaceKind::CylindricalBend,
            other => SheetFaceKind::Other(other),
        });
    };

    if !t.is_finite() || t <= 0.0 {
        return Err(B123dError::invalid_argument("thickness must be positive"));
    }
    let tol = (t * 1e-2).max(1e-4);

    match geom_kind {
        GeomType::Plane => {
            let (min_caliper, strip_width, has_t_edge) = planar_strip_metrics(face, t, tol)?;
            let caliper_matches = min_caliper.is_some_and(|w| (w - t).abs() <= tol);
            let strip_matches = has_t_edge && strip_width.is_some_and(|w| (w - t).abs() <= tol);
            if caliper_matches || strip_matches {
                Ok(SheetFaceKind::ThicknessEdge)
            } else {
                Ok(SheetFaceKind::Planar)
            }
        }
        GeomType::Cylinder => {
            let info = cylinder_info(face)?;
            // A full 360° cylindrical wall whose axial height equals the sheet
            // thickness is a drilled hole or circular perimeter rim, not a bend.
            let is_full_circle = info.angle_rad >= TAU - 1e-2;
            let height_matches = (info.axial_span() - t).abs() <= tol;
            if is_full_circle && height_matches {
                Ok(SheetFaceKind::ThicknessEdge)
            } else {
                Ok(SheetFaceKind::CylindricalBend)
            }
        }
        other => Ok(SheetFaceKind::Other(other)),
    }
}

/// Extract the dominant uniform material thickness of a thickened sheet-metal
/// [`Shape`] (typically a [`Solid`] or [`crate::Compound`] containing a solid).
///
/// Examines:
/// 1. Opposing parallel planar face pairs whose outward normals point away
///    from each other across solid material (`(p_i - p_j) · n_i > 0`), verified
///    with OCCT's `BRepClass3d_SolidClassifier` when `shape` is a [`Solid`].
/// 2. Concentric cylindrical bend face pairs with opposite radial orientations
///    (thickness $= |R_i - R_j|$).
///
/// Candidate thicknesses are clustered and weighted by overlapping pair area so
/// primary sheet walls dominate over perimeter rim pairs.
pub fn extract_sheet_thickness(shape: &Shape) -> Result<f64> {
    if shape.is_null() || shape.is_empty() {
        return Err(B123dError::NullShape);
    }

    let faces = explore_faces(shape)?;
    if faces.is_empty() {
        return Err(B123dError::invalid_geometry(
            "cannot extract sheet thickness from a shape with no faces",
        ));
    }

    let solid_for_check = if shape.shape_type() == ShapeType::Solid {
        Some(shape.clone())
    } else {
        explore_subshapes(shape, ShapeType::Solid)?
            .into_iter()
            .next()
    };

    struct PlaneFaceData {
        point: Vector,
        normal: Vector,
        area: f64,
    }
    struct CylFaceData {
        info: BendInfo,
        area: f64,
    }

    let mut planes = Vec::new();
    let mut cylinders = Vec::new();

    for face in &faces {
        let props = topo_ds::shape_surface_props(face.as_occt()).map_err(B123dError::occt)?;
        let area = props.mass.abs();
        if area <= TOLERANCE * TOLERANCE {
            continue;
        }
        match face_geom_type(face)? {
            GeomType::Plane => {
                if let Ok((point, normal)) = face_center_normal(face) {
                    planes.push(PlaneFaceData {
                        point,
                        normal,
                        area,
                    });
                }
            }
            GeomType::Cylinder => {
                if let Ok(info) = cylinder_info(face) {
                    cylinders.push(CylFaceData { info, area });
                }
            }
            _ => {}
        }
    }

    // (candidate_thickness, area_weight)
    let mut candidates: Vec<(f64, f64)> = Vec::new();

    // 1. Opposing parallel planar pairs across material.
    for i in 0..planes.len() {
        for j in (i + 1)..planes.len() {
            let a = &planes[i];
            let b = &planes[j];
            // Anti-parallel outward normals.
            if a.normal.dot(b.normal) > -1.0 + 1e-4 {
                continue;
            }
            // Positive distance when faces bound solid matter rather than an air gap.
            let dist = (a.point - b.point).dot(a.normal);
            if dist <= TOLERANCE {
                continue;
            }
            // When we have a solid, confirm the point halfway through the
            // putative wall actually lies inside the solid material.
            if let Some(ref solid) = solid_for_check {
                let probe = a.point - a.normal * (0.5 * dist);
                if let Ok(state) = brep_algo::ffi::brep_classify_point_in_solid(
                    solid.as_occt(),
                    &arr_from_vec(probe),
                    TOLERANCE,
                ) {
                    if state != brep_algo::top_abs_state::IN {
                        continue;
                    }
                }
            }
            candidates.push((dist, a.area.min(b.area)));
        }
    }

    // 2. Concentric cylindrical pairs with opposite curvature sense (inner/outer bend).
    for i in 0..cylinders.len() {
        for j in (i + 1)..cylinders.len() {
            let a = &cylinders[i];
            let b = &cylinders[j];
            if a.info.positive_bend == b.info.positive_bend {
                continue;
            }
            if !a.info.axis.is_coaxial(b.info.axis, 1e-2, 1e-3, true) {
                continue;
            }
            let dr = (a.info.source_radius - b.info.source_radius).abs();
            if dr <= TOLERANCE {
                continue;
            }
            candidates.push((dr, a.area.min(b.area)));
        }
    }

    if candidates.is_empty() {
        return Err(B123dError::invalid_geometry(
            "could not find opposing parallel planar or concentric cylindrical face pairs to determine sheet thickness",
        ));
    }

    // Cluster candidate thicknesses within 1% relative tolerance and pick the
    // cluster with maximum total area weight (tie-break by smaller thickness).
    struct Cluster {
        weighted_sum: f64,
        total_weight: f64,
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    for (d, w) in candidates {
        let mut merged = false;
        for c in &mut clusters {
            let mean = c.weighted_sum / c.total_weight;
            let tol = (mean * 1e-2).max(1e-4);
            if (d - mean).abs() <= tol {
                c.weighted_sum += d * w;
                c.total_weight += w;
                merged = true;
                break;
            }
        }
        if !merged {
            clusters.push(Cluster {
                weighted_sum: d * w,
                total_weight: w,
            });
        }
    }

    let best = clusters
        .into_iter()
        .max_by(|a, b| {
            let weight_cmp = a
                .total_weight
                .partial_cmp(&b.total_weight)
                .unwrap_or(std::cmp::Ordering::Equal);
            if (a.total_weight - b.total_weight).abs()
                <= 1e-6 * a.total_weight.max(b.total_weight).max(1.0)
            {
                // Tie-break: prefer smaller thickness.
                let ma = a.weighted_sum / a.total_weight;
                let mb = b.weighted_sum / b.total_weight;
                mb.partial_cmp(&ma).unwrap_or(std::cmp::Ordering::Equal)
            } else {
                weight_cmp
            }
        })
        .ok_or_else(|| B123dError::invalid_geometry("no thickness clusters found"))?;

    Ok(best.weighted_sum / best.total_weight)
}

// ---------------------------------------------------------------------------
// Sheet-metal development graph & records (for `unfold.rs` / `Carbon-W2-19`)
// ---------------------------------------------------------------------------

/// One face node in a [`Development`] sheet-metal adjacency graph.
#[derive(Clone, Debug)]
pub struct DevelopmentNode {
    /// Location- and orientation-invariant [`FaceId`] (`FaceMap::key(&face)`).
    pub id: FaceId,
    /// Underlying 3D face on the folded sheet shell.
    pub face: Face,
    /// Classified sheet role ([`SheetFaceKind::Planar`] or [`SheetFaceKind::CylindricalBend`]).
    pub kind: SheetFaceKind,
    /// Surface area of the 3D face.
    pub area: f64,
    /// Cylindrical bend metadata when `kind == SheetFaceKind::CylindricalBend`.
    pub bend: Option<BendInfo>,
}

/// Directed adjacency entry connecting two manifold faces across a shared edge.
#[derive(Clone, Debug)]
pub struct DevelopmentEdge {
    /// Neighboring face's [`FaceId`].
    pub neighbor: FaceId,
    /// Shared manifold [`Edge`] between the two faces on the folded shell.
    pub shared_edge: Edge,
    /// OCCT hash key (`shared_edge.hash_code()`) matching edge maps in `unfold.rs`.
    pub edge_key: u64,
}

/// Pre-wrapped development record for one face of an unfolded pattern.
///
/// Mirrors upstream `build123d.sheet_utils._Development`.
#[derive(Clone, Debug)]
pub struct FaceDevelopment {
    /// Source 3D face from the folded sheet.
    pub source: Face,
    /// `true` if `source` is a cylindrical bend developed into a flat strip.
    pub is_bend: bool,
    /// Bend angle in **degrees** (`0.0` for a flat).
    pub angle: f64,
    /// Physical inside bend radius (`0.0` for a flat).
    pub inside_radius: f64,
    /// Neutral-axis radius used to scale the developed strip (`0.0` for a flat).
    pub neutral_radius: f64,
    /// Center bend line on the flat pattern (`None` for a flat).
    pub bend_line: Option<Edge>,
    /// `true` if the bend folds toward `+Z` of the flat pattern (`false` for a flat).
    pub up: bool,
}

impl FaceDevelopment {
    /// Convert this record into the public [`UnfoldedFace`] provenance entry.
    pub fn into_unfolded(self) -> UnfoldedFace {
        UnfoldedFace {
            sheet_face: self.source,
            is_bend: self.is_bend,
            angle: self.angle,
            inside_radius: self.inside_radius,
            neutral_radius: self.neutral_radius,
            bend_line: self.bend_line,
            up: self.up,
        }
    }
}

/// A developed planar face on `Plane.XY` together with its source-edge
/// provenance map and accumulated rigid placement.
///
/// Mirrors upstream `build123d.sheet_utils._DevelopedFace`.
#[derive(Clone, Debug)]
pub struct DevelopedFace {
    /// Planar developed face in the flat pattern.
    pub face: Face,
    /// Map from `source_edge.hash_code()` to `(source_edge, developed_edge)`.
    pub edges: HashMap<u64, (Edge, Edge)>,
    /// Rigid placement taking the face from its local UV development frame to
    /// its assembled position on `Plane.XY`.
    pub placement: Location,
}

/// Adjacency graph of flat (planar) and cylindrical bend faces in a sheet-metal
/// [`Shell`], prepared for breadth-first unfolding in `unfold.rs`
/// (`Carbon-W2-19`).
#[derive(Clone, Debug)]
pub struct Development {
    /// All sheet faces keyed by [`FaceId`].
    pub nodes: HashMap<FaceId, DevelopmentNode>,
    /// Symmetric face-to-face adjacency list keyed by [`FaceId`].
    pub adjacency: HashMap<FaceId, Vec<DevelopmentEdge>>,
    /// Deterministic discovery order of [`FaceId`]s in the source shell.
    pub face_order: Vec<FaceId>,
    /// Root planar face (largest planar face by surface area) from which
    /// unfolding starts.
    pub root: FaceId,
    /// Optional sheet-metal parameters associated with this development.
    pub parameters: Option<SheetMetalParameters>,
}

impl Development {
    /// Build a validated [`Development`] adjacency graph from `shell`,
    /// enforcing upstream unfold preconditions:
    ///
    /// - `shell` must be non-empty.
    /// - Every face must be planar or cylindrical.
    /// - At least one planar face must exist (the largest becomes [`Self::root`]).
    /// - Every shared edge must be manifold (incident to at most 2 faces).
    /// - Adjacent faces must meet tangentially along their shared edge
    ///   ([`require_tangent`]).
    pub fn from_shell(shell: &Shell, parameters: Option<SheetMetalParameters>) -> Result<Self> {
        Self::from_shell_with_options(shell, parameters, true)
    }

    /// Build a [`Development`] adjacency graph from `shell` with configurable
    /// tangency enforcement (`check_tangency`).
    pub fn from_shell_with_options(
        shell: &Shell,
        parameters: Option<SheetMetalParameters>,
        check_tangency: bool,
    ) -> Result<Self> {
        if let Some(ref params) = parameters {
            params.validate()?;
        }
        if shell.is_null() || shell.is_empty() {
            return Err(B123dError::unfold_failure(
                "unfold requires a non-empty Shell",
            ));
        }

        let source_faces = explore_faces(shell)?;
        if source_faces.is_empty() {
            return Err(B123dError::unfold_failure(
                "unfold requires a non-empty Shell",
            ));
        }

        let mut nodes: HashMap<FaceId, DevelopmentNode> =
            HashMap::with_capacity(source_faces.len());
        let mut adjacency: HashMap<FaceId, Vec<DevelopmentEdge>> =
            HashMap::with_capacity(source_faces.len());
        let mut face_order: Vec<FaceId> = Vec::with_capacity(source_faces.len());

        let mut root_id: Option<FaceId> = None;
        let mut max_planar_area = f64::NEG_INFINITY;

        // Map from edge hash code -> (edge, incident face IDs in discovery order).
        let mut edge_to_faces: HashMap<u64, (Edge, Vec<FaceId>)> = HashMap::new();
        let mut edge_order: Vec<u64> = Vec::new();

        for face in source_faces {
            let kind = classify_sheet_face(&face, None)?;
            match kind {
                SheetFaceKind::Planar | SheetFaceKind::CylindricalBend => {}
                _ => {
                    return Err(B123dError::unfold_failure(
                        "unfold only supports planes and cylinders",
                    ));
                }
            }

            let props = topo_ds::shape_surface_props(face.as_occt()).map_err(B123dError::occt)?;
            let area = props.mass.abs();
            let bend = if kind == SheetFaceKind::CylindricalBend {
                Some(cylinder_info(&face)?)
            } else {
                None
            };

            let id = FaceMap::<()>::key(&face);
            if kind == SheetFaceKind::Planar && area > max_planar_area {
                max_planar_area = area;
                root_id = Some(id);
            }

            for edge in explore_edges(&face)? {
                let e_key = edge.hash_code();
                let entry = edge_to_faces.entry(e_key).or_insert_with(|| {
                    edge_order.push(e_key);
                    (edge, Vec::new())
                });
                if !entry.1.contains(&id) {
                    entry.1.push(id);
                }
            }

            face_order.push(id);
            adjacency.insert(id, Vec::new());
            nodes.insert(
                id,
                DevelopmentNode {
                    id,
                    face,
                    kind,
                    area,
                    bend,
                },
            );
        }

        let root = root_id.ok_or_else(|| {
            B123dError::unfold_failure("unfold requires at least one planar face")
        })?;

        for e_key in edge_order {
            let (edge, connected) = &edge_to_faces[&e_key];
            if connected.len() > 2 {
                return Err(B123dError::unfold_failure(
                    "unfold doesn't support non-manifold edges",
                ));
            }
            if connected.len() == 2 {
                let a = connected[0];
                let b = connected[1];
                if check_tangency {
                    require_tangent(edge, &nodes[&a].face, &nodes[&b].face)?;
                }
                adjacency
                    .get_mut(&a)
                    .expect("node exists")
                    .push(DevelopmentEdge {
                        neighbor: b,
                        shared_edge: edge.clone(),
                        edge_key: e_key,
                    });
                adjacency
                    .get_mut(&b)
                    .expect("node exists")
                    .push(DevelopmentEdge {
                        neighbor: a,
                        shared_edge: edge.clone(),
                        edge_key: e_key,
                    });
            }
        }

        Ok(Self {
            nodes,
            adjacency,
            face_order,
            root,
            parameters,
        })
    }

    /// Number of faces in this development graph.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the graph contains no faces.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Look up a face node by [`FaceId`].
    #[inline]
    pub fn node(&self, id: FaceId) -> Option<&DevelopmentNode> {
        self.nodes.get(&id)
    }

    /// Adjacent faces and shared edges incident to `id`.
    #[inline]
    pub fn neighbors(&self, id: FaceId) -> &[DevelopmentEdge] {
        self.adjacency.get(&id).map_or(&[], Vec::as_slice)
    }

    /// Return all planar (flat) face nodes in discovery order.
    pub fn flat_faces(&self) -> Vec<&DevelopmentNode> {
        self.face_order
            .iter()
            .filter_map(|id| self.nodes.get(id))
            .filter(|node| node.kind == SheetFaceKind::Planar)
            .collect()
    }

    /// Return all cylindrical bend face nodes in discovery order.
    pub fn bend_faces(&self) -> Vec<&DevelopmentNode> {
        self.face_order
            .iter()
            .filter_map(|id| self.nodes.get(id))
            .filter(|node| node.kind == SheetFaceKind::CylindricalBend)
            .collect()
    }

    /// Breadth-first spanning traversal starting at [`Self::root`].
    ///
    /// Yields `(node_id, None)` for the root and
    /// `(child_id, Some((parent_id, shared_edge)))` for each reachable face.
    pub fn bfs_order(&self) -> Vec<(FaceId, Option<(FaceId, Edge)>)> {
        let mut visited = HashSet::with_capacity(self.nodes.len());
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut queue = VecDeque::new();

        if self.nodes.contains_key(&self.root) {
            visited.insert(self.root);
            order.push((self.root, None));
            queue.push_back(self.root);
        }

        while let Some(parent) = queue.pop_front() {
            for link in self.neighbors(parent) {
                if visited.insert(link.neighbor) {
                    order.push((link.neighbor, Some((parent, link.shared_edge.clone()))));
                    queue.push_back(link.neighbor);
                }
            }
        }
        order
    }

    /// Returns `true` if every face in the graph is reachable from [`Self::root`].
    pub fn is_connected(&self) -> bool {
        self.bfs_order().len() == self.nodes.len()
    }

    /// Returns `true` if the face-adjacency graph contains at least one cycle.
    pub fn has_cycles(&self) -> bool {
        let mut visited = HashSet::with_capacity(self.nodes.len());
        for &start in &self.face_order {
            if !visited.insert(start) {
                continue;
            }
            let mut queue = VecDeque::new();
            queue.push_back((start, None::<FaceId>));
            while let Some((curr, parent)) = queue.pop_front() {
                for link in self.neighbors(curr) {
                    if !visited.contains(&link.neighbor) {
                        visited.insert(link.neighbor);
                        queue.push_back((link.neighbor, Some(curr)));
                    } else if Some(link.neighbor) != parent {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Sum of neutral-axis bend allowances across all cylindrical bends in the
    /// graph.
    pub fn total_bend_allowance(&self) -> Result<f64> {
        let mut total = 0.0;
        for node in self.bend_faces() {
            let bend = node.bend.ok_or_else(|| {
                B123dError::unfold_failure("cylindrical bend node missing BendInfo")
            })?;
            let (_, neutral) = bend.resolved_radii(self.parameters.as_ref())?;
            total += bend.angle_rad * neutral;
        }
        Ok(total)
    }
}

// ---------------------------------------------------------------------------
// `FaceMap` helpers & solid-to-sheet extraction
// ---------------------------------------------------------------------------

/// Build a [`FaceMap`] from an iterator of `(Face, T)` pairs.
pub fn face_map_from_pairs<T>(pairs: impl IntoIterator<Item = (Face, T)>) -> FaceMap<T> {
    let mut map = FaceMap::new();
    for (face, value) in pairs {
        map.insert(&face, value);
    }
    map
}

/// Build a [`FaceMap<Face>`] mapping every resulting face produced by an OCCT
/// offset, thicken, sew, or clean operation back to its originating face in
/// `source_faces` via `history`.
///
/// Faces that were neither modified, generated, nor deleted are mapped to
/// themselves so callers can look up any face of the result shell uniformly.
pub fn offset_face_map(source_faces: &[Face], history: &ShapeHistory) -> Result<FaceMap<Face>> {
    let mut map = FaceMap::new();
    let Some(h) = history.as_occt() else {
        for src in source_faces {
            map.insert(src, src.clone());
        }
        return Ok(map);
    };

    for src in source_faces {
        if src.is_null() {
            continue;
        }
        let mut mapped_any = false;

        let modified = topo_ds::history_modified(h, src.as_occt()).map_err(B123dError::occt)?;
        for dst in explore_faces(&Shape::from_raw(modified))? {
            map.insert(&dst, src.clone());
            mapped_any = true;
        }

        let generated = topo_ds::history_generated(h, src.as_occt()).map_err(B123dError::occt)?;
        for dst in explore_faces(&Shape::from_raw(generated))? {
            map.insert(&dst, src.clone());
            mapped_any = true;
        }

        if !mapped_any {
            let deleted =
                topo_ds::history_is_deleted(h, src.as_occt()).map_err(B123dError::occt)?;
            if !deleted {
                map.insert(src, src.clone());
            }
        }
    }

    Ok(map)
}

/// Propagate an existing [`FaceMap<T>`] across an OCCT [`ShapeHistory`],
/// re-keying entries from `source_faces` onto their modified/generated
/// descendant faces.
pub fn remap_face_map<T: Clone>(
    map: &FaceMap<T>,
    source_faces: &[Face],
    history: &ShapeHistory,
) -> Result<FaceMap<T>> {
    let provenance = offset_face_map(source_faces, history)?;
    let mut out = FaceMap::new();
    for (&dst_key, src_face) in provenance.iter() {
        if let Some(value) = map.get(src_face) {
            out.insert_key(dst_key, value.clone());
        }
    }
    Ok(out)
}

/// Invert a `Face -> Face` map using the list of `key_faces` whose keys are
/// stored in `map`, returning a map keyed by the target faces back to their
/// corresponding key faces.
pub fn invert_face_map(map: &FaceMap<Face>, key_faces: &[Face]) -> FaceMap<Face> {
    let mut inverted = FaceMap::new();
    for key_face in key_faces {
        if let Some(target_face) = map.get(key_face) {
            inverted.insert(target_face, key_face.clone());
        }
    }
    inverted
}

/// Extract the primary sheet-skin faces (flat flanges and cylindrical bends,
/// excluding [`SheetFaceKind::ThicknessEdge`] rim walls) from a thickened
/// sheet-metal [`Solid`].
///
/// When `thickness` is `None`, it is automatically determined via
/// [`extract_sheet_thickness`]. The returned faces form the largest
/// tangent-connected skin on one side of the sheet (or the skin containing
/// `seed_face` via [`sheet_shell_from_solid`]).
pub fn sheet_face_from_solid(solid: &Solid, thickness: Option<f64>) -> Result<Vec<Face>> {
    extract_sheet_skin_faces(solid, None, thickness)
}

/// Extract a tangent-connected reference [`Shell`] representing one side of a
/// thickened sheet-metal [`Solid`].
///
/// If `seed_face` is provided, the skin containing `seed_face` is extracted;
/// otherwise the largest-area tangent-connected skin is chosen.
pub fn sheet_shell_from_solid(
    solid: &Solid,
    seed_face: Option<&Face>,
    thickness: Option<f64>,
) -> Result<Shell> {
    let faces = extract_sheet_skin_faces(solid, seed_face, thickness)?;
    if faces.is_empty() {
        return Err(B123dError::invalid_geometry(
            "no sheet faces found in solid",
        ));
    }

    let mut compound = topo_ds::shape_make_compound();
    for face in &faces {
        let pinned = compound.as_mut().ok_or(B123dError::NullShape)?;
        topo_ds::compound_add(pinned, face.as_occt()).map_err(B123dError::occt)?;
    }

    let sewn = brep_builder::sew_shapes(&compound, TOLERANCE).map_err(B123dError::occt)?;
    let sewn_shape = Shape::from_raw_checked(sewn)?;
    if sewn_shape.shape_type() == ShapeType::Shell {
        return Shell::try_from(sewn_shape);
    }
    let shells = explore_subshapes(&sewn_shape, ShapeType::Shell)?;
    if let Some(first) = shells.into_iter().next() {
        return Shell::try_from(first);
    }

    Err(B123dError::topology_mismatch(
        "Shell",
        sewn_shape.shape_type().to_string(),
    ))
}

fn extract_sheet_skin_faces(
    solid: &Solid,
    seed_face: Option<&Face>,
    thickness: Option<f64>,
) -> Result<Vec<Face>> {
    if solid.is_null() || solid.is_empty() {
        return Err(B123dError::NullShape);
    }
    let t = match thickness {
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                return Err(B123dError::invalid_argument("thickness must be positive"));
            }
            v
        }
        None => extract_sheet_thickness(solid)?,
    };

    let all_faces = explore_faces(solid)?;
    let mut sheet_faces: HashMap<FaceId, (Face, f64)> = HashMap::new();
    let mut sheet_order: Vec<FaceId> = Vec::new();
    let mut edge_to_faces: HashMap<u64, (Edge, Vec<FaceId>)> = HashMap::new();

    for face in all_faces {
        let kind = classify_sheet_face(&face, Some(t))?;
        if !matches!(kind, SheetFaceKind::Planar | SheetFaceKind::CylindricalBend) {
            continue;
        }
        let id = FaceMap::<()>::key(&face);
        let area = topo_ds::shape_surface_props(face.as_occt())
            .map_err(B123dError::occt)?
            .mass
            .abs();
        for edge in explore_edges(&face)? {
            let e_key = edge.hash_code();
            let entry = edge_to_faces
                .entry(e_key)
                .or_insert_with(|| (edge, Vec::new()));
            if !entry.1.contains(&id) {
                entry.1.push(id);
            }
        }
        sheet_order.push(id);
        sheet_faces.insert(id, (face, area));
    }

    if sheet_faces.is_empty() {
        return Err(B123dError::invalid_geometry(
            "solid contains no planar or cylindrical sheet faces",
        ));
    }

    // Build smooth (co-oriented tangent) adjacency between non-rim sheet faces.
    let mut adj: HashMap<FaceId, Vec<FaceId>> = sheet_order
        .iter()
        .copied()
        .map(|id| (id, Vec::new()))
        .collect();
    for (edge, incident) in edge_to_faces.values() {
        if incident.len() == 2 {
            let a = incident[0];
            let b = incident[1];
            if let Ok(mid) = edge_midpoint(edge) {
                if let (Ok(na), Ok(nb)) = (
                    face_normal_at_point(&sheet_faces[&a].0, mid),
                    face_normal_at_point(&sheet_faces[&b].0, mid),
                ) {
                    if na.cross(nb).length() < TANGENT_TOLERANCE && na.dot(nb) > 0.0 {
                        adj.get_mut(&a).expect("exists").push(b);
                        adj.get_mut(&b).expect("exists").push(a);
                    }
                }
            }
        }
    }

    // Partition into tangent-connected skins.
    let mut visited = HashSet::new();
    let mut components: Vec<(Vec<FaceId>, f64)> = Vec::new();
    for &start in &sheet_order {
        if !visited.insert(start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut total_area = 0.0;
        let mut queue = VecDeque::new();
        queue.push_back(start);
        while let Some(curr) = queue.pop_front() {
            comp.push(curr);
            total_area += sheet_faces[&curr].1;
            for &next in &adj[&curr] {
                if visited.insert(next) {
                    queue.push_back(next);
                }
            }
        }
        components.push((comp, total_area));
    }

    let chosen = if let Some(seed) = seed_face {
        let seed_id = FaceMap::<()>::key(seed);
        components
            .into_iter()
            .find(|(comp, _)| comp.contains(&seed_id))
            .ok_or_else(|| {
                B123dError::invalid_argument(
                    "seed_face is not a planar or cylindrical sheet face of this solid",
                )
            })?
            .0
    } else {
        components
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .ok_or_else(|| B123dError::invalid_geometry("no connected sheet skin found"))?
            .0
    };

    Ok(chosen
        .into_iter()
        .map(|id| sheet_faces[&id].0.clone())
        .collect())
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_4};

    fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: expected {expected:.9}, got {actual:.9} (diff = {:.3e})",
            (actual - expected).abs()
        );
    }

    // -----------------------------------------------------------------------
    // Standard sheet-metal engineering table verification
    // -----------------------------------------------------------------------

    #[test]
    fn bend_formulas_90_degree_standard_table() {
        // Standard 90° bend engineering table cases:
        // (R_i, t, K, expected_RN, expected_BA, expected_OSSB, expected_BD)
        // Reference: Machinery's Handbook / standard air-bending tables:
        //   RN   = R_i + K * t
        //   BA   = (π/2) * RN
        //   OSSB = (R_i + t) * tan(45°) = R_i + t
        //   BD   = 2 * OSSB - BA
        let cases: &[(f64, f64, f64, f64, f64, f64, f64)] = &[
            // 16-gauge mild steel (t = 0.060", R_i = 0.060", K = 0.33)
            (
                0.060,
                0.060,
                0.33,
                0.0798,
                FRAC_PI_2 * 0.0798, // 0.125349547...
                0.120,
                2.0 * 0.120 - FRAC_PI_2 * 0.0798, // 0.114650453...
            ),
            // 2.0 mm aluminum 5052 (t = 2.0, R_i = 2.0, K = 0.40)
            (
                2.0,
                2.0,
                0.40,
                2.80,
                FRAC_PI_2 * 2.80, // 4.398229715...
                4.0,
                8.0 - FRAC_PI_2 * 2.80, // 3.601770285...
            ),
            // 2.0 mm steel with R_i = 3.0 mm, K = 0.44
            (
                3.0,
                2.0,
                0.44,
                3.88,
                FRAC_PI_2 * 3.88, // 6.094689748...
                5.0,
                10.0 - FRAC_PI_2 * 3.88, // 3.905310252...
            ),
            // Mid-plane K = 0.50 (t = 1.0, R_i = 1.0)
            (
                1.0,
                1.0,
                0.50,
                1.50,
                FRAC_PI_2 * 1.50, // 2.356194490...
                2.0,
                4.0 - FRAC_PI_2 * 1.50, // 1.643805510...
            ),
            // Large-radius bend R_i = 10.0, t = 2.0, K = 0.50
            (
                10.0,
                2.0,
                0.50,
                11.0,
                FRAC_PI_2 * 11.0, // 17.278759595...
                12.0,
                24.0 - FRAC_PI_2 * 11.0, // 6.721240405...
            ),
        ];

        for &(ri, t, k, exp_rn, exp_ba, exp_ossb, exp_bd) in cases {
            let rn = neutral_radius(ri, t, k);
            let ba = bend_allowance(FRAC_PI_2, ri, t, k);
            let ossb = outside_setback(FRAC_PI_2, ri, t);
            let bd = bend_deduction(FRAC_PI_2, ri, t, k);

            assert_close(rn, exp_rn, 1e-12, "neutral_radius");
            assert_close(ba, exp_ba, 1e-12, "bend_allowance");
            assert_close(ossb, exp_ossb, 1e-12, "outside_setback");
            assert_close(bd, exp_bd, 1e-12, "bend_deduction");

            // Verify flat-pattern identity: L1 + L2 - BD == (L1 - OSSB) + (L2 - OSSB) + BA
            let l1 = 50.0;
            let l2 = 30.0;
            assert_close(
                l1 + l2 - bd,
                (l1 - ossb) + (l2 - ossb) + ba,
                1e-12,
                "flat length identity",
            );

            // Verify inverse K-factor recovery.
            let k_back = k_factor_from_allowance(FRAC_PI_2, ri, t, ba).unwrap();
            assert_close(k_back, k, 1e-12, "k_factor_from_allowance");
        }
    }

    #[test]
    fn bend_formulas_non_90_degree_angles() {
        let ri = 2.0;
        let t = 1.5;
        let k = 0.42;
        let rn = 2.0 + 0.42 * 1.5; // 2.63

        // 0° bend: all zero
        assert_close(bend_allowance(0.0, ri, t, k), 0.0, 1e-15, "0 deg BA");
        assert_close(outside_setback(0.0, ri, t), 0.0, 1e-15, "0 deg OSSB");
        assert_close(bend_deduction(0.0, ri, t, k), 0.0, 1e-15, "0 deg BD");

        // 45° bend: tan(22.5°) = sqrt(2) - 1
        let tan_22_5 = 2.0_f64.sqrt() - 1.0;
        let ossb_45 = (ri + t) * tan_22_5;
        let ba_45 = FRAC_PI_4 * rn;
        assert_close(
            outside_setback(FRAC_PI_4, ri, t),
            ossb_45,
            1e-12,
            "45 deg OSSB",
        );
        assert_close(
            bend_allowance(FRAC_PI_4, ri, t, k),
            ba_45,
            1e-12,
            "45 deg BA",
        );
        assert_close(
            bend_deduction(FRAC_PI_4, ri, t, k),
            2.0 * ossb_45 - ba_45,
            1e-12,
            "45 deg BD",
        );

        // 60° bend: tan(30°) = 1 / sqrt(3)
        let ossb_60 = (ri + t) / 3.0_f64.sqrt();
        let ba_60 = FRAC_PI_3 * rn;
        assert_close(
            outside_setback(FRAC_PI_3, ri, t),
            ossb_60,
            1e-12,
            "60 deg OSSB",
        );
        assert_close(
            bend_allowance(FRAC_PI_3, ri, t, k),
            ba_60,
            1e-12,
            "60 deg BA",
        );
        assert_close(
            bend_deduction(FRAC_PI_3, ri, t, k),
            2.0 * ossb_60 - ba_60,
            1e-12,
            "60 deg BD",
        );

        // 120° bend: tan(60°) = sqrt(3)
        let angle_120 = 2.0 * FRAC_PI_3;
        let ossb_120 = (ri + t) * 3.0_f64.sqrt();
        let ba_120 = angle_120 * rn;
        assert_close(
            outside_setback(angle_120, ri, t),
            ossb_120,
            1e-12,
            "120 deg OSSB",
        );
        assert_close(
            bend_allowance(angle_120, ri, t, k),
            ba_120,
            1e-12,
            "120 deg BA",
        );
        assert_close(
            bend_deduction(angle_120, ri, t, k),
            2.0 * ossb_120 - ba_120,
            1e-12,
            "120 deg BD",
        );

        // Negative angle gives identical positive magnitudes.
        assert_close(
            bend_allowance(-FRAC_PI_2, ri, t, k),
            bend_allowance(FRAC_PI_2, ri, t, k),
            1e-15,
            "negative angle BA",
        );
        assert_close(
            outside_setback(-FRAC_PI_3, ri, t),
            outside_setback(FRAC_PI_3, ri, t),
            1e-15,
            "negative angle OSSB",
        );
        assert_close(
            bend_deduction(-FRAC_PI_3, ri, t, k),
            bend_deduction(FRAC_PI_3, ri, t, k),
            1e-15,
            "negative angle BD",
        );
    }

    #[test]
    fn bend_position_and_surface_offset_helpers() {
        let params_in =
            SheetMetalParameters::new(2.0, Some(3.0), 0.4, SheetSurface::Inside).unwrap();
        let params_out =
            SheetMetalParameters::new(2.0, Some(3.0), 0.4, SheetSurface::Outside).unwrap();
        let params_mid = SheetMetalParameters::new(2.0, Some(3.0), 0.4, SheetSurface::Mid).unwrap();
        let params_neu =
            SheetMetalParameters::new(2.0, Some(3.0), 0.4, SheetSurface::Neutral).unwrap();

        assert_eq!(material_offsets(&params_in), (0.0, -2.0));
        assert_eq!(material_offsets(&params_out), (2.0, 0.0));
        assert_eq!(material_offsets(&params_mid), (1.0, -1.0));
        assert_close(
            material_offsets(&params_neu).0,
            0.8,
            1e-12,
            "neutral inside",
        );
        assert_close(
            material_offsets(&params_neu).1,
            -1.2,
            1e-12,
            "neutral outside",
        );

        // Positive vs negative bend surface offsets
        assert_close(surface_offset(&params_in, true), 0.0, 1e-12, "in +");
        assert_close(surface_offset(&params_in, false), 2.0, 1e-12, "in -");
        assert_close(surface_offset(&params_out, true), 2.0, 1e-12, "out +");
        assert_close(surface_offset(&params_out, false), 0.0, 1e-12, "out -");
        assert_close(surface_offset(&params_mid, true), 1.0, 1e-12, "mid +");
        assert_close(surface_offset(&params_mid, false), 1.0, 1e-12, "mid -");
        assert_close(surface_offset(&params_neu, true), 0.8, 1e-12, "neu +");
        assert_close(surface_offset(&params_neu, false), 1.2, 1e-12, "neu -");

        // reference_radius clamps to MIN_BEND_RADIUS
        assert_close(
            reference_radius(0.0, &params_in, 90.0),
            MIN_BEND_RADIUS,
            1e-15,
            "min bend radius clamp",
        );
        assert_close(
            reference_radius(3.0, &params_out, 90.0),
            5.0,
            1e-12,
            "out ref radius",
        );
        assert_close(
            reference_radius(3.0, &params_out, -90.0),
            3.0,
            1e-12,
            "out neg ref radius",
        );

        // neutral_radius_from_reference round-trips for every SheetSurface
        for params in [&params_in, &params_out, &params_mid, &params_neu] {
            for &pos in &[true, false] {
                let ref_r = 3.0 + surface_offset(params, pos);
                let rn = neutral_radius_from_reference(ref_r, params, pos).unwrap();
                assert_close(rn, 3.0 + 0.4 * 2.0, 1e-12, "neutral_radius_from_reference");
            }
        }

        // BendPosition offsets at 90°
        assert_close(
            bend_position_offset(BendPosition::BendOutside, FRAC_PI_2, 3.0, 2.0, 0.4),
            0.0,
            1e-15,
            "BendOutside",
        );
        assert_close(
            bend_position_offset(BendPosition::MaterialInside, FRAC_PI_2, 3.0, 2.0, 0.4),
            3.0,
            1e-12,
            "MaterialInside",
        );
        assert_close(
            bend_position_offset(BendPosition::MaterialOutside, FRAC_PI_2, 3.0, 2.0, 0.4),
            5.0,
            1e-12,
            "MaterialOutside",
        );
        assert_close(
            bend_position_offset(BendPosition::Center, FRAC_PI_2, 3.0, 2.0, 0.4),
            0.5 * bend_allowance(FRAC_PI_2, 3.0, 2.0, 0.4),
            1e-12,
            "Center",
        );
    }

    // -----------------------------------------------------------------------
    // OCCT B-Rep classification, thickness extraction & Development graph tests
    // -----------------------------------------------------------------------

    #[test]
    fn extract_thickness_and_classify_plate_faces() {
        let raw_box = brep_builder::make_box(100.0, 50.0, 2.0).unwrap();
        let solid = Solid::from_raw_checked(raw_box).unwrap();

        let thickness = extract_sheet_thickness(&solid).unwrap();
        assert_close(thickness, 2.0, 1e-4, "plate thickness");

        let faces = explore_faces(&solid).unwrap();
        assert_eq!(faces.len(), 6);

        let mut planar_count = 0;
        let mut edge_count = 0;
        for f in &faces {
            match classify_sheet_face(f, Some(thickness)).unwrap() {
                SheetFaceKind::Planar => planar_count += 1,
                SheetFaceKind::ThicknessEdge => edge_count += 1,
                other => panic!("unexpected face kind on plate: {other:?}"),
            }
        }
        assert_eq!(planar_count, 2, "plate should have 2 primary sheet faces");
        assert_eq!(edge_count, 4, "plate should have 4 thickness rim faces");

        // sheet_face_from_solid extracts one primary sheet skin face (area 5000).
        let skin = sheet_face_from_solid(&solid, None).unwrap();
        assert_eq!(skin.len(), 1);
        let skin_area = topo_ds::shape_surface_props(skin[0].as_occt())
            .unwrap()
            .mass;
        assert_close(skin_area, 5000.0, 1e-3, "extracted sheet face area");
    }

    #[test]
    fn cylinder_info_and_positive_bend_detection() {
        // 90° cylindrical sector of radius 5.0, height 30.0.
        let raw_cyl = brep_builder::make_cylinder(5.0, 30.0, FRAC_PI_2).unwrap();
        let solid = Solid::from_raw_checked(raw_cyl).unwrap();
        let faces = explore_faces(&solid).unwrap();

        let cyl_face = faces
            .into_iter()
            .find(|f| face_geom_type(f).unwrap() == GeomType::Cylinder)
            .expect("sector solid must contain a cylindrical face");

        let info = cylinder_info(&cyl_face).unwrap();
        assert_close(info.source_radius, 5.0, 1e-6, "cylinder radius");
        assert_close(info.angle_rad, FRAC_PI_2, 1e-6, "cylinder sweep angle");
        assert_close(info.axial_span(), 30.0, 1e-6, "cylinder height");
        assert!(
            !info.positive_bend,
            "solid outer cylindrical face bends away from outward normal"
        );
        assert_eq!(
            classify_sheet_face(&cyl_face, None).unwrap(),
            SheetFaceKind::CylindricalBend
        );

        // Reversed orientation bends toward its normal (positive bend).
        let rev_face = Face::from_raw(topo_ds::shape_reversed(cyl_face.as_occt()));
        assert!(is_positive_bend(&rev_face).unwrap());
    }

    #[test]
    fn development_graph_on_l_bend_shell() {
        // Construct a tangent L-bend reference shell:
        //   Flat 1: x in [-20, 0], y = 0, z in [0, 10]  (normal -Y)
        //   Bend  : 90° cylinder centered at (0, 5, 0), radius 5, z in [0, 10]
        //           sweeping from (0, 0, z) to (5, 5, z)
        //   Flat 2: x = 5, y in [5, 25], z in [0, 10]   (normal +X)
        let e1 = brep_builder::make_edge_two_pts(&[-20.0, 0.0, 0.0], &[0.0, 0.0, 0.0]).unwrap();
        let e2 = brep_builder::make_edge_circle(
            &[0.0, 5.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, -1.0, 0.0],
            5.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let e3 = brep_builder::make_edge_two_pts(&[5.0, 5.0, 0.0], &[5.0, 25.0, 0.0]).unwrap();

        let mut edges_compound = topo_ds::shape_make_compound();
        topo_ds::compound_add(edges_compound.as_mut().unwrap(), &e1).unwrap();
        topo_ds::compound_add(edges_compound.as_mut().unwrap(), &e2).unwrap();
        topo_ds::compound_add(edges_compound.as_mut().unwrap(), &e3).unwrap();

        let wire = brep_builder::make_wire_from_edges(&edges_compound).unwrap();
        let prism = brep_builder::make_prism(&wire, &[0.0, 0.0, 10.0], false).unwrap();
        let shell = Shell::from_raw_checked(prism).unwrap();

        let params = SheetMetalParameters::new(2.0, Some(5.0), 0.5, SheetSurface::Inside).unwrap();
        let dev = Development::from_shell(&shell, Some(params)).unwrap();

        assert_eq!(dev.len(), 3, "L-bend has 2 flats + 1 cylindrical bend");
        assert_eq!(dev.flat_faces().len(), 2);
        assert_eq!(dev.bend_faces().len(), 1);
        assert!(dev.is_connected());
        assert!(!dev.has_cycles());

        let bfs = dev.bfs_order();
        assert_eq!(bfs.len(), 3);
        assert!(bfs[0].1.is_none());
        assert!(bfs[1].1.is_some());
        assert!(bfs[2].1.is_some());

        // Check total bend allowance for the 90° bend.
        let bend = dev.bend_faces()[0].bend.unwrap();
        assert_close(bend.source_radius, 5.0, 1e-5, "L-bend radius");
        assert_close(bend.angle_rad, FRAC_PI_2, 1e-5, "L-bend angle");
        let expected_neutral =
            neutral_radius_from_reference(5.0, &params, bend.positive_bend).unwrap();
        assert_close(
            dev.total_bend_allowance().unwrap(),
            FRAC_PI_2 * expected_neutral,
            1e-5,
            "L-bend total allowance",
        );

        // Verify FaceMap helpers round-trip.
        let flat_nodes = dev.flat_faces();
        let pairs = flat_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.face.clone(), i));
        let fmap = face_map_from_pairs(pairs);
        assert_eq!(fmap.len(), 2);
        assert_eq!(fmap.get(&flat_nodes[0].face), Some(&0));
        assert_eq!(fmap.get(&flat_nodes[1].face), Some(&1));

        // offset_face_map with empty history preserves identity mapping.
        let all_faces: Vec<Face> = dev
            .face_order
            .iter()
            .map(|id| dev.nodes[id].face.clone())
            .collect();
        let id_map = offset_face_map(&all_faces, &ShapeHistory::empty()).unwrap();
        assert_eq!(id_map.len(), 3);
        let inv = invert_face_map(&id_map, &all_faces);
        assert_eq!(inv.len(), 3);
    }

    #[test]
    fn development_rejects_sharp_non_tangent_corner() {
        // Two perpendicular flats meeting at 90° with NO cylindrical bend.
        let e1 = brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[10.0, 0.0, 0.0]).unwrap();
        let e2 = brep_builder::make_edge_two_pts(&[10.0, 0.0, 0.0], &[10.0, 10.0, 0.0]).unwrap();
        let mut comp = topo_ds::shape_make_compound();
        topo_ds::compound_add(comp.as_mut().unwrap(), &e1).unwrap();
        topo_ds::compound_add(comp.as_mut().unwrap(), &e2).unwrap();
        let wire = brep_builder::make_wire_from_edges(&comp).unwrap();
        let prism = brep_builder::make_prism(&wire, &[0.0, 0.0, 10.0], false).unwrap();
        let shell = Shell::from_raw_checked(prism).unwrap();

        let err = Development::from_shell(&shell, None).unwrap_err();
        assert!(
            err.to_string().contains("no bend between them"),
            "expected sharp-fold tangency error, got: {err}"
        );

        // With tangency checks disabled, the graph builds cleanly.
        let unchecked = Development::from_shell_with_options(&shell, None, false).unwrap();
        assert_eq!(unchecked.len(), 2);
        assert!(unchecked.is_connected());
    }

    #[test]
    fn disk_sheet_thickness_and_classification() {
        // Circular sheet disk: radius 25, thickness 2.0.
        let raw = brep_builder::make_cylinder(25.0, 2.0, TAU).unwrap();
        let solid = Solid::from_raw_checked(raw).unwrap();
        let thickness = extract_sheet_thickness(&solid).unwrap();
        assert_close(thickness, 2.0, 1e-4, "disk thickness");

        let faces = explore_faces(&solid).unwrap();
        assert_eq!(faces.len(), 3);
        let mut planar = 0;
        let mut rim = 0;
        for f in &faces {
            match classify_sheet_face(f, Some(thickness)).unwrap() {
                SheetFaceKind::Planar => planar += 1,
                SheetFaceKind::ThicknessEdge => rim += 1,
                other => panic!("unexpected disk face kind: {other:?}"),
            }
        }
        assert_eq!(planar, 2, "disk should have 2 circular planar faces");
        assert_eq!(
            rim, 1,
            "disk outer wall should be classified as ThicknessEdge"
        );
    }

    #[test]
    fn k_factor_from_allowance_validation() {
        assert!(k_factor_from_allowance(0.0, 2.0, 1.0, 1.0).is_err());
        assert!(k_factor_from_allowance(FRAC_PI_2, 2.0, 0.0, 1.0).is_err());
        assert!(k_factor_from_allowance(FRAC_PI_2, -1.0, 1.0, 1.0).is_err());
        assert!(k_factor_from_allowance(FRAC_PI_2, 2.0, 1.0, -0.5).is_err());
    }

    #[test]
    fn thickened_l_bracket_roundtrip_and_offset_face_map() {
        // Build a 90° L-bend reference shell (2 flats + 1 bend, height 20, radius 5).
        let e1 = brep_builder::make_edge_two_pts(&[-25.0, 0.0, 0.0], &[0.0, 0.0, 0.0]).unwrap();
        let e2 = brep_builder::make_edge_circle(
            &[0.0, 5.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, -1.0, 0.0],
            5.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let e3 = brep_builder::make_edge_two_pts(&[5.0, 5.0, 0.0], &[5.0, 30.0, 0.0]).unwrap();

        let mut edges_compound = topo_ds::shape_make_compound();
        topo_ds::compound_add(edges_compound.as_mut().unwrap(), &e1).unwrap();
        topo_ds::compound_add(edges_compound.as_mut().unwrap(), &e2).unwrap();
        topo_ds::compound_add(edges_compound.as_mut().unwrap(), &e3).unwrap();
        let wire = brep_builder::make_wire_from_edges(&edges_compound).unwrap();
        let prism = brep_builder::make_prism(&wire, &[0.0, 0.0, 20.0], false).unwrap();
        let ref_shell = Shell::from_raw_checked(prism).unwrap();
        let ref_faces = explore_faces(&ref_shell).unwrap();
        assert_eq!(ref_faces.len(), 3);

        // Thicken the L-bend shell by 2.0 mm into a solid L-bracket with history.
        let raw_thick =
            fillet_offset::ffi::make_thick_solid_by_simple(ref_shell.as_occt(), 2.0).unwrap();
        let algo_res = brep_algo::AlgoResult::from_raw(raw_thick);
        let solid = Solid::from_raw_checked(algo_res.shape).unwrap();
        let history = ShapeHistory::from_raw(algo_res.history);

        // Extract thickness directly from the thickened L-bracket solid.
        let extracted_t = extract_sheet_thickness(&solid).unwrap();
        assert_close(extracted_t, 2.0, 1e-3, "L-bracket thickness");

        // Classify all faces of the thickened L-bracket solid:
        // 4 primary planar flange faces (2 inside + 2 outside),
        // 2 cylindrical bend faces (inner R=5, outer R=7),
        // 8 thickness edge faces (2 straight end caps + 3 per side wall before unification).
        let solid_faces = explore_faces(&solid).unwrap();
        let mut n_planar = 0;
        let mut n_bend = 0;
        let mut n_rim = 0;
        for f in &solid_faces {
            match classify_sheet_face(f, Some(extracted_t)).unwrap() {
                SheetFaceKind::Planar => n_planar += 1,
                SheetFaceKind::CylindricalBend => n_bend += 1,
                SheetFaceKind::ThicknessEdge => n_rim += 1,
                other => panic!("unexpected face kind on L-bracket: {other:?}"),
            }
        }
        assert_eq!(n_planar, 4, "L-bracket should have 4 planar sheet faces");
        assert_eq!(n_bend, 2, "L-bracket should have 2 cylindrical bend faces");
        assert_eq!(
            n_rim, 8,
            "uncleaned thickened L-bracket should have 8 thickness edge faces"
        );

        // After unifying coplanar side walls, each L-shaped side wall is a single
        // curved planar strip face (4 total thickness edge faces) and is still
        // classified as ThicknessEdge via the uniform strip-width invariant.
        let unified = b123d_occt_sys::shape_clean_gordon::shape_unify_same_domain(
            solid.as_occt(),
            true,
            true,
            true,
        )
        .unwrap();
        let unified_solid = Solid::from_raw_checked(unified).unwrap();
        let unified_faces = explore_faces(&unified_solid).unwrap();
        let mut u_planar = 0;
        let mut u_bend = 0;
        let mut u_rim = 0;
        for f in &unified_faces {
            match classify_sheet_face(f, Some(extracted_t)).unwrap() {
                SheetFaceKind::Planar => u_planar += 1,
                SheetFaceKind::CylindricalBend => u_bend += 1,
                SheetFaceKind::ThicknessEdge => u_rim += 1,
                other => panic!("unexpected unified face kind on L-bracket: {other:?}"),
            }
        }
        assert_eq!(
            u_planar, 4,
            "unified L-bracket should have 4 planar sheet faces"
        );
        assert_eq!(
            u_bend, 2,
            "unified L-bracket should have 2 cylindrical bend faces"
        );
        assert_eq!(
            u_rim, 4,
            "unified L-bracket should have 4 thickness edge faces"
        );

        // Extract one connected sheet skin shell and build its Development graph.
        let skin_shell = sheet_shell_from_solid(&solid, None, Some(extracted_t)).unwrap();
        let dev = Development::from_shell(&skin_shell, None).unwrap();
        assert_eq!(dev.len(), 3);
        assert_eq!(dev.flat_faces().len(), 2);
        assert_eq!(dev.bend_faces().len(), 1);
        assert!(dev.is_connected());
        assert!(!dev.has_cycles());

        // Verify offset_face_map & remap_face_map against live OCCT history.
        let provenance = offset_face_map(&ref_faces, &history).unwrap();
        assert!(
            !provenance.is_empty(),
            "offset_face_map should record modified/generated faces from thickening"
        );
        let tags = face_map_from_pairs(
            ref_faces
                .iter()
                .enumerate()
                .map(|(idx, f)| (f.clone(), idx)),
        );
        let remapped = remap_face_map(&tags, &ref_faces, &history).unwrap();
        assert_eq!(remapped.len(), provenance.len());
    }
}
