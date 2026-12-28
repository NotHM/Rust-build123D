//! Sheet-metal flange operations: [`edge_flange`], [`base_flange`], and [`tab`].
//!
//! Mirrors the flange creation API of upstream `build123d/operations_sheet.py`
//! cleanly on top of [`crate::ops::sheet::core`].

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{BendPosition, GeomType, LengthFrom, LengthMode, Mode};
use b123d_core::geometry::{Axis, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::sheet_utils::{
    bend_allowance_deg, edge_endpoints, edge_midpoint, reference_radius,
};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{Edge, Face, Shape, SheetMetalParameters, Shell};

use crate::common::builder::Builder;
use crate::common::types::BuildSheet;
use crate::ops::sheet::core::{
    band, bend_axis, check_bend_angle, compute_bend_zones, extrude_edge_to_face, fold_pieces,
    fold_setback, orient_face, outward_direction, planar_pieces, resolved_bend_radius,
    revolve_edge_to_bend_face, sew_sheet_faces, support_face, validate_gap_pair, virtual_sharp,
    wall_length, BendZone, SheetOpContext,
};

// ---------------------------------------------------------------------------
// Option structs & validators
// ---------------------------------------------------------------------------

/// Configuration options for [`edge_flange`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeFlangeOptions {
    /// Flange length interpreted according to `length_mode` and `length_from`.
    pub length: f64,
    /// Signed bend angle in degrees (positive folds toward face normal).
    pub angle: f64,
    /// Physical inside bend radius (`None` uses `parameters.resolved_bend_radius()`).
    pub radius: Option<f64>,
    /// Start/end trims `(start_gap, end_gap)`. Negative values extend past the edge
    /// and miter cleanly at outside corners.
    pub gaps: (f64, f64),
    /// Position of the bend relative to the edge.
    pub position: BendPosition,
    /// Which side of the flange triangle `length` measures.
    pub length_mode: LengthMode,
    /// Reference point from which `length` is measured.
    pub length_from: LengthFrom,
}

impl EdgeFlangeOptions {
    /// Create flange options with a 90° bend from the tangent line.
    pub fn new(length: f64) -> Self {
        Self {
            length,
            angle: 90.0,
            radius: None,
            gaps: (0.0, 0.0),
            position: BendPosition::BendOutside,
            length_mode: LengthMode::Diagonal,
            length_from: LengthFrom::Tangent,
        }
    }

    /// Set the signed bend angle in degrees.
    pub fn with_angle(mut self, angle: f64) -> Self {
        self.angle = angle;
        self
    }

    /// Set an explicit physical inside bend radius.
    pub fn with_radius(mut self, radius: f64) -> Self {
        self.radius = Some(radius);
        self
    }

    /// Apply a uniform gap trim (or negative extension) to both bend ends.
    pub fn with_gap(mut self, gap: f64) -> Self {
        self.gaps = (gap, gap);
        self
    }

    /// Set independent `(start_gap, end_gap)` trims at the bend ends.
    pub fn with_gaps(mut self, start: f64, end: f64) -> Self {
        self.gaps = (start, end);
        self
    }

    /// Set the [`BendPosition`] relative to the free edge.
    pub fn with_position(mut self, position: BendPosition) -> Self {
        self.position = position;
        self
    }

    /// Set the [`LengthMode`] (`Diagonal`, `Vertical`, `Horizontal`).
    pub fn with_length_mode(mut self, length_mode: LengthMode) -> Self {
        self.length_mode = length_mode;
        self
    }

    /// Set the [`LengthFrom`] datum (`Tangent`, `InnerSharp`, `OuterSharp`).
    pub fn with_length_from(mut self, length_from: LengthFrom) -> Self {
        self.length_from = length_from;
        self
    }

    /// Validate these options against `parameters` and return
    /// `(resolved_inside_radius, flat_leg_length)`.
    pub fn validate(&self, parameters: &SheetMetalParameters) -> Result<(f64, f64)> {
        validate_edge_flange_options(self, parameters)
    }
}

impl Default for EdgeFlangeOptions {
    fn default() -> Self {
        Self::new(10.0)
    }
}

/// Configuration options for [`base_flange_rect`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaseFlangeOptions {
    /// Width of the rectangular blank along `plane.x_dir`.
    pub width: f64,
    /// Height of the rectangular blank along `plane.y_dir`.
    pub height: f64,
    /// Plane on which the base blank lies.
    pub plane: Plane,
    /// Optional thickness check/override for convenience validation.
    pub thickness: Option<f64>,
}

impl BaseFlangeOptions {
    /// Construct a rectangular base flange centered on `Plane::xy()`.
    pub fn new(width: f64, height: f64) -> Self {
        Self {
            width,
            height,
            plane: Plane::xy(),
            thickness: None,
        }
    }

    /// Place the base blank on `plane`.
    pub fn on_plane(mut self, plane: Plane) -> Self {
        self.plane = plane;
        self
    }

    /// Record an expected sheet thickness for validation.
    pub fn with_thickness(mut self, thickness: f64) -> Self {
        self.thickness = Some(thickness);
        self
    }

    /// Validate the base flange dimensions and optional thickness.
    pub fn validate(&self) -> Result<()> {
        validate_base_flange_options(self)
    }
}

impl Default for BaseFlangeOptions {
    fn default() -> Self {
        Self::new(10.0, 10.0)
    }
}

/// Configuration options for [`tab`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TabOptions {
    /// Width of the coplanar tab measured along the selected free edge.
    pub width: f64,
    /// Outward extension length of the tab perpendicular to the edge.
    pub length: f64,
    /// Distance from the edge midpoint along the edge tangent (`0.0` centers the tab).
    pub offset: f64,
}

impl TabOptions {
    /// Create a tab centered on the target edge.
    pub fn new(width: f64, length: f64) -> Self {
        Self {
            width,
            length,
            offset: 0.0,
        }
    }

    /// Shift the tab center along the edge tangent direction.
    pub fn with_offset(mut self, offset: f64) -> Self {
        self.offset = offset;
        self
    }

    /// Validate tab dimensions against `edge_length`, returning `(start_s, end_s)`
    /// measured from the edge start point.
    pub fn validate(&self, edge_length: f64) -> Result<(f64, f64)> {
        validate_tab_options(self, edge_length)
    }
}

impl Default for TabOptions {
    fn default() -> Self {
        Self::new(5.0, 5.0)
    }
}

/// Validate [`EdgeFlangeOptions`] and compute `(inside_radius, flat_leg_length)`.
pub fn validate_edge_flange_options(
    options: &EdgeFlangeOptions,
    parameters: &SheetMetalParameters,
) -> Result<(f64, f64)> {
    if !options.length.is_finite() || options.length <= 0.0 {
        return Err(B123dError::invalid_argument("length must be positive"));
    }
    check_bend_angle(options.angle)?;
    validate_gap_pair(options.gaps)?;
    let radius = resolved_bend_radius(parameters, options.radius)?;
    let leg_length = resolve_flange_leg_length(
        options.length,
        options.length_mode,
        options.length_from,
        options.angle,
        radius,
        parameters.thickness,
    )?;
    Ok((radius, leg_length))
}

/// Validate [`BaseFlangeOptions`].
pub fn validate_base_flange_options(options: &BaseFlangeOptions) -> Result<()> {
    if !options.width.is_finite() || options.width <= 0.0 {
        return Err(B123dError::invalid_argument(
            "base flange width must be finite and positive",
        ));
    }
    if !options.height.is_finite() || options.height <= 0.0 {
        return Err(B123dError::invalid_argument(
            "base flange height must be finite and positive",
        ));
    }
    if let Some(t) = options.thickness {
        if !t.is_finite() || t <= 0.0 {
            return Err(B123dError::invalid_argument(
                "base flange thickness must be finite and positive",
            ));
        }
    }
    Ok(())
}

/// Validate [`TabOptions`] against an edge of `edge_length`, returning the
/// `(start_s, end_s)` span along the edge.
pub fn validate_tab_options(options: &TabOptions, edge_length: f64) -> Result<(f64, f64)> {
    if !options.width.is_finite() || options.width <= 0.0 {
        return Err(B123dError::invalid_argument(
            "tab width must be finite and positive",
        ));
    }
    if !options.length.is_finite() || options.length <= 0.0 {
        return Err(B123dError::invalid_argument(
            "tab length must be finite and positive",
        ));
    }
    if !options.offset.is_finite() {
        return Err(B123dError::invalid_argument("tab offset must be finite"));
    }
    if !edge_length.is_finite() || edge_length <= TOLERANCE {
        return Err(B123dError::invalid_argument(
            "tab edge must have positive length",
        ));
    }
    let center = 0.5 * edge_length + options.offset;
    let start_s = center - 0.5 * options.width;
    let end_s = center + 0.5 * options.width;
    if start_s < -TOLERANCE || end_s > edge_length + TOLERANCE {
        return Err(B123dError::invalid_argument(format!(
            "tab span [{start_s:.4}, {end_s:.4}] exceeds edge length {edge_length:.4}"
        )));
    }
    Ok((start_s.max(0.0), end_s.min(edge_length)))
}

/// Convert drawing flange length into flat wall length from the bend tangent.
pub fn resolve_flange_leg_length(
    length: f64,
    length_mode: LengthMode,
    length_from: LengthFrom,
    angle_deg: f64,
    inside_radius: f64,
    thickness: f64,
) -> Result<f64> {
    let mut leg_length = wall_length(length, length_mode, angle_deg)?;
    if length_from != LengthFrom::Tangent {
        let to_sharp = virtual_sharp(
            angle_deg,
            inside_radius,
            thickness,
            length_from == LengthFrom::OuterSharp,
        )?;
        leg_length -= to_sharp;
        if leg_length <= TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "length must exceed the {to_sharp:.4} from the virtual sharp to the bend tangent, or the flange has no wall"
            )));
        }
    }
    Ok(leg_length)
}

// ---------------------------------------------------------------------------
// Core B-Rep flange builders (reused by `hem.rs`)
// ---------------------------------------------------------------------------

/// Build the cylindrical bend and planar leg faces for a single [`BendZone`].
///
/// Mirrors upstream `_bend_and_leg` for analytic free-edge bends.
pub fn bend_and_leg(
    zone: &BendZone,
    angle_deg: f64,
    surface_radius: f64,
    leg_length: f64,
) -> Result<Vec<Face>> {
    let (near_start, _) = edge_endpoints(&zone.near)?;
    let axis = bend_axis(
        near_start,
        zone.outward,
        zone.normal,
        angle_deg,
        surface_radius,
    )?;
    let spin = Axis::new(Vector::new(0.0, 0.0, 0.0), axis.direction)?;
    let inside = zone.normal.rotate(spin, 0.5 * angle_deg);

    let mut faces = vec![orient_face(
        &revolve_edge_to_bend_face(
            &zone.near,
            zone.outward,
            zone.normal,
            angle_deg,
            surface_radius,
        )?,
        inside,
    )?];
    if leg_length > TOLERANCE {
        let end_edge = Edge::try_from(zone.near.as_shape().rotated(axis, angle_deg)?)?;
        let leg_dir = zone.outward.rotate(spin, angle_deg) * leg_length;
        let leg_normal = zone.normal.rotate(spin, angle_deg);
        let leg = orient_face(&extrude_edge_to_face(&end_edge, leg_dir)?, leg_normal)?;
        faces.push(leg);
    }
    Ok(faces)
}

/// Build bend and leg faces from flat planar pieces starting at `zone.near`.
///
/// Splits `pieces` at `allowance` along `zone.outward`. The portion inside
/// `[0, allowance]` is rolled onto the cylindrical bend surface across its
/// axial span, and the portion beyond `allowance` is carried rigidly onto the
/// flange wall plane.
pub fn bend_and_leg_from_flat(
    zone: &BendZone,
    angle_deg: f64,
    surface_radius: f64,
    allowance: f64,
    pieces: &[Face],
) -> Result<Vec<Face>> {
    let (near_start, near_end) = edge_endpoints(&zone.near)?;
    let tangent = (near_end - near_start).try_normalized()?;
    let axis = bend_axis(
        near_start,
        zone.outward,
        zone.normal,
        angle_deg,
        surface_radius,
    )?;
    let spin = Axis::new(Vector::new(0.0, 0.0, 0.0), axis.direction)?;
    let inside = zone.normal.rotate(spin, 0.5 * angle_deg);

    let bend_strip = band(pieces, near_start, zone.outward, 0.0, Some(allowance))?;
    let mut faces = Vec::new();
    for strip in &bend_strip {
        let (mut s_min, mut s_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for v in strip.vertices()? {
            let s = (v.to_vector() - near_start).dot(tangent);
            s_min = s_min.min(s);
            s_max = s_max.max(s);
        }
        if s_min.is_finite() && s_max.is_finite() && (s_max - s_min) > TOLERANCE {
            let sub_near =
                Edge::make_line(near_start + tangent * s_min, near_start + tangent * s_max)?;
            let rolled = orient_face(
                &revolve_edge_to_bend_face(
                    &sub_near,
                    zone.outward,
                    zone.normal,
                    angle_deg,
                    surface_radius,
                )?,
                inside,
            )?;
            faces.push(rolled);
        }
    }

    let legs = band(pieces, near_start, zone.outward, allowance, None)?;
    for leg in legs {
        let shifted = leg.as_shape().translated(-zone.outward * allowance)?;
        let rotated = shifted.rotated(axis, angle_deg)?;
        let leg_face = Face::try_from(rotated)?;
        let leg_normal = zone.normal.rotate(spin, angle_deg);
        faces.push(orient_face(&leg_face, leg_normal)?);
    }

    Ok(faces)
}

/// Compute `(additions, replaced)` faces produced by flanging `edges` on
/// `target`.
///
/// Mirrors upstream `_flange_faces`, including setback strip extraction and
/// negative-gap outside-corner mitering on the blank.
#[allow(clippy::too_many_arguments)]
pub fn flange_faces(
    target: &Shell,
    edges: &[Edge],
    inside_radius: f64,
    angle_deg: f64,
    leg_length: f64,
    parameters: &SheetMetalParameters,
    gaps: (f64, f64),
    position: BendPosition,
) -> Result<(Vec<Face>, Vec<Face>)> {
    let radius = reference_radius(inside_radius, parameters, angle_deg);
    let allowance = bend_allowance_deg(inside_radius, angle_deg, parameters);
    let setback = fold_setback(
        position,
        angle_deg,
        inside_radius,
        parameters.thickness,
        allowance,
    )?;
    let zones_res = compute_bend_zones(target, edges, gaps, setback)?;
    let mut additions = zones_res.rebuilt;
    let replaced = zones_res.replaced;

    // Flat material each flange adds beyond its edge before folding.
    let reach = allowance - setback + leg_length;
    let mut beyond: Vec<Vec<Face>> = zones_res
        .zoned
        .iter()
        .map(|(zone, _)| {
            if reach <= TOLERANCE {
                return Ok(Vec::new());
            }
            let raw = extrude_edge_to_face(&zone.edge, zone.outward * reach)?;
            Ok(vec![orient_face(&raw, zone.normal)?])
        })
        .collect::<Result<Vec<_>>>()?;

    let mut mitred = vec![false; zones_res.zoned.len()];

    if gaps.0.min(gaps.1) < 0.0 {
        // Flanges extended past their edges can overlap on the flat blank at
        // outside corners; trim each back along the corner bisector so no
        // material occupies the blank twice.
        for first in 0..zones_res.zoned.len() {
            for second in (first + 1)..zones_res.zoned.len() {
                if beyond[first].is_empty() || beyond[second].is_empty() {
                    continue;
                }
                let z0 = &zones_res.zoned[first].0;
                let z1 = &zones_res.zoned[second].0;
                let mut overlap = Vec::new();
                for f0 in &beyond[first] {
                    for f1 in &beyond[second] {
                        let inter = f0.as_shape().intersect(f1.as_shape())?;
                        overlap.extend(planar_pieces(&inter)?);
                    }
                }
                let bisector = z0.outward + z1.outward;
                if overlap.is_empty() || bisector.length() < TOLERANCE {
                    continue;
                }

                let (s0, e0) = edge_endpoints(&z0.edge)?;
                let (s1, e1) = edge_endpoints(&z1.edge)?;
                let a0 = (e0 - s0).try_normalized()?;
                let a1 = (e1 - s1).try_normalized()?;
                let crossing = a0.cross(a1).dot(z0.normal);
                let corner = if crossing.abs() < TOLERANCE {
                    // Collinear edges: split overlap at its center.
                    let (c, _) = b123d_topology::sheet_utils::face_center_normal(&overlap[0])?;
                    c
                } else {
                    let t = (s1 - s0).cross(a1).dot(z0.normal) / crossing;
                    s0 + a0 * t
                };

                let across = bisector.cross(z0.normal);
                let m0 = edge_midpoint(&z0.edge)? - corner;
                let m1 = edge_midpoint(&z1.edge)? - corner;
                let side0 = m0.dot(across);
                let side1 = m1.dot(across);
                if side0 * side1 >= 0.0 {
                    continue;
                }
                // Guard inside corners where flanges overlap regardless of gap.
                if crossing.abs() >= TOLERANCE
                    && (m1.dot(z0.outward) > 0.0 || m0.dot(z1.outward) > 0.0)
                {
                    continue;
                }

                for (index, own) in [(first, side0), (second, side1)] {
                    let mut lost = Vec::new();
                    for piece in &overlap {
                        lost.extend(fold_pieces(piece, corner, across, own < 0.0)?);
                    }
                    if !lost.is_empty() {
                        let lost_refs: Vec<&Shape> =
                            lost.iter().map(ShapeInput::as_shape).collect();
                        let mut kept = Vec::new();
                        for face in &beyond[index] {
                            let cut = face.as_shape().cut_many(lost_refs.clone())?;
                            kept.extend(planar_pieces(&cut)?);
                        }
                        beyond[index] = kept;
                        mitred[index] = true;
                    }
                }
            }
        }
    }

    for (((zone, taken), new_pieces), was_mitred) in zones_res.zoned.iter().zip(beyond).zip(mitred)
    {
        if setback < TOLERANCE && !was_mitred {
            additions.extend(bend_and_leg(zone, angle_deg, radius, leg_length)?);
            continue;
        }
        let mut flat_pieces = taken.clone();
        flat_pieces.extend(new_pieces);
        additions.extend(bend_and_leg_from_flat(
            zone,
            angle_deg,
            radius,
            allowance,
            &flat_pieces,
        )?);
    }

    Ok((additions, replaced))
}

// ---------------------------------------------------------------------------
// Public flange operations
// ---------------------------------------------------------------------------

/// Create cylindrical bends and planar flanges from free sheet edges inside an
/// active [`SheetOpContext`].
pub fn edge_flange(
    ctx: &mut SheetOpContext<'_>,
    edges: &[Edge],
    options: EdgeFlangeOptions,
) -> Result<Shell> {
    if edges.is_empty() {
        return Err(B123dError::invalid_argument(
            "flange requires at least one edge",
        ));
    }
    let edge_refs: Vec<&Shape> = edges.iter().map(ShapeInput::as_shape).collect();
    ctx.validate_shapes_in_sheet(&edge_refs, "the selected edges")?;

    let (inside_radius, leg_length) = options.validate(ctx.parameters())?;
    let (additions, replaced) = flange_faces(
        ctx.target_shell(),
        edges,
        inside_radius,
        options.angle,
        leg_length,
        ctx.parameters(),
        options.gaps,
        options.position,
    )?;
    ctx.apply_faces(additions, &replaced)
}

/// Builder-mode wrapper for [`edge_flange`] targeting an active [`BuildSheet`].
pub fn edge_flange_in(
    builder: &mut BuildSheet,
    edges: &[Edge],
    options: EdgeFlangeOptions,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    edge_flange(&mut ctx, edges, options)
}

/// Algebra-mode wrapper for [`edge_flange`], resolving the owning shell from
/// `edges`.
pub fn edge_flange_algebra(
    edges: &[Edge],
    options: EdgeFlangeOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_edges_algebra(edges, parameters)?;
    edge_flange(&mut ctx, edges, options)
}

/// Upstream-named alias for [`edge_flange`].
#[inline]
pub fn flange(
    ctx: &mut SheetOpContext<'_>,
    edges: &[Edge],
    options: EdgeFlangeOptions,
) -> Result<Shell> {
    edge_flange(ctx, edges, options)
}

/// Create a flat base-flange reference [`Shell`] from a planar [`Face`] and
/// validated [`SheetMetalParameters`].
pub fn base_flange(face: &Face, parameters: SheetMetalParameters) -> Result<Shell> {
    parameters.validate()?;
    if b123d_topology::sheet_utils::face_geom_type(face)? != GeomType::Plane {
        return Err(B123dError::invalid_argument(
            "base_flange requires a planar face",
        ));
    }
    sew_sheet_faces(std::slice::from_ref(face))
}

/// Create a rectangular flat base-flange reference [`Shell`] on `options.plane`.
pub fn base_flange_rect(
    options: BaseFlangeOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    options.validate()?;
    parameters.validate()?;
    if let Some(t) = options.thickness {
        if (t - parameters.thickness).abs() > TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "base flange thickness {t} does not match sheet parameter thickness {}",
                parameters.thickness
            )));
        }
    }
    let face = Face::make_rect(options.width, options.height, &options.plane)?;
    sew_sheet_faces(&[face])
}

/// Add a planar base flange face into an active [`BuildSheet`].
pub fn base_flange_in(builder: &mut BuildSheet, face: &Face) -> Result<Shell> {
    if b123d_topology::sheet_utils::face_geom_type(face)? != GeomType::Plane {
        return Err(B123dError::invalid_argument(
            "base_flange_in requires a planar face",
        ));
    }
    let shell = sew_sheet_faces(std::slice::from_ref(face))?;
    builder.add_to_context(&[shell.as_shape().clone()], false, false, Mode::Add)?;
    Ok(builder.sheet_local.clone())
}

/// Extend a planar coplanar tab straight outward from a free linear sheet edge,
/// fusing it cleanly into the supporting face.
pub fn tab(ctx: &mut SheetOpContext<'_>, edge: &Edge, options: TabOptions) -> Result<Shell> {
    ctx.validate_shapes_in_sheet(&[edge.as_shape()], "the selected tab edge")?;
    let support = support_face(edge, ctx.target_shell())?;
    if b123d_topology::sheet_utils::face_geom_type(&support)? != GeomType::Plane {
        return Err(B123dError::invalid_argument(
            "tab requires an edge on a planar face",
        ));
    }
    let (p0, p1) = edge_endpoints(edge)?;
    let edge_len = (p1 - p0).length();
    let (start_s, end_s) = options.validate(edge_len)?;
    let tangent = (p1 - p0).try_normalized()?;
    let (outward, normal) = outward_direction(edge, &support)?;

    let seg = Edge::make_line(p0 + tangent * start_s, p0 + tangent * end_s)?;
    let raw_tab = extrude_edge_to_face(&seg, outward * options.length)?;
    let oriented_tab = orient_face(&raw_tab, normal)?;

    let fused = support.as_shape().fuse(oriented_tab.as_shape())?;
    let merged = planar_pieces(&fused)?;
    if merged.is_empty() {
        return Err(B123dError::unfold_failure(
            "tab fuse produced no planar faces",
        ));
    }
    let oriented_merged: Vec<Face> = merged
        .iter()
        .map(|f| orient_face(f, normal))
        .collect::<Result<Vec<_>>>()?;

    ctx.apply_faces(oriented_merged, &[support])
}

/// Builder-mode wrapper for [`tab`] targeting an active [`BuildSheet`].
pub fn tab_in(builder: &mut BuildSheet, edge: &Edge, options: TabOptions) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    tab(&mut ctx, edge, options)
}

/// Algebra-mode wrapper for [`tab`], resolving the owning shell from `edge`.
pub fn tab_algebra(
    edge: &Edge,
    options: TabOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_edges_algebra(std::slice::from_ref(edge), parameters)?;
    tab(&mut ctx, edge, options)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::SheetSurface;

    fn test_params() -> SheetMetalParameters {
        SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap()
    }

    fn find_edge_at_x(shell: &Shell, x: f64) -> Edge {
        shell
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| {
                e.geom_type().ok() == Some(GeomType::Line)
                    && (edge_midpoint(e).unwrap().x - x).abs() < 1e-4
                    && edge_midpoint(e).unwrap().y.abs() < 1e-4
            })
            .expect("expected edge at requested X")
    }

    #[test]
    fn base_flange_and_l_bracket_edge_flange() {
        let params = test_params();
        let blank = base_flange_rect(BaseFlangeOptions::new(30.0, 20.0), params).unwrap();
        assert_eq!(blank.faces().unwrap().len(), 1);

        let mut builder = BuildSheet::new(params).unwrap();
        let base_face = blank.faces().unwrap()[0].clone();
        base_flange_in(&mut builder, &base_face).unwrap();

        let edge = find_edge_at_x(&builder.sheet_local, 15.0);
        let opts = EdgeFlangeOptions::new(12.0).with_angle(90.0);
        let bracket = edge_flange_in(&mut builder, &[edge], opts).unwrap();
        assert_eq!(bracket.faces().unwrap().len(), 3);

        let cyl_count = bracket
            .faces()
            .unwrap()
            .iter()
            .filter(|f| {
                b123d_topology::sheet_utils::face_geom_type(f).ok() == Some(GeomType::Cylinder)
            })
            .count();
        assert_eq!(cyl_count, 1);

        let ctx = SheetOpContext::from_builder(&mut builder).unwrap();
        let unfolded = ctx.unfold().unwrap();
        assert_eq!(unfolded.flat.faces().unwrap().len(), 3);
    }

    #[test]
    fn edge_flange_length_modes_and_setback_validation() {
        let params = test_params();
        // 30° vertical height of 10 -> diagonal wall length of 20
        let opts = EdgeFlangeOptions::new(10.0)
            .with_angle(30.0)
            .with_length_mode(LengthMode::Vertical);
        let (r, leg) = opts.validate(&params).unwrap();
        assert!((r - 2.0).abs() < 1e-12);
        assert!((leg - 20.0).abs() < 1e-12);

        // Outer sharp at 90° subtracts (r + t) = 3.0
        let opts_sharp = EdgeFlangeOptions::new(10.0)
            .with_angle(90.0)
            .with_length_from(LengthFrom::OuterSharp);
        let (_, leg_sharp) = opts_sharp.validate(&params).unwrap();
        assert!((leg_sharp - 7.0).abs() < 1e-12);

        // Too short for virtual sharp must fail
        let bad_sharp = EdgeFlangeOptions::new(2.0)
            .with_angle(90.0)
            .with_length_from(LengthFrom::OuterSharp);
        assert!(bad_sharp.validate(&params).is_err());

        // Set-back bend (MaterialInside) on real blank
        let blank = base_flange_rect(BaseFlangeOptions::new(30.0, 20.0), params).unwrap();
        let mut ctx = SheetOpContext::from_shell(blank, params).unwrap();
        let edge = find_edge_at_x(ctx.target_shell(), 15.0);
        let folded = edge_flange(
            &mut ctx,
            &[edge],
            EdgeFlangeOptions::new(10.0).with_position(BendPosition::MaterialInside),
        )
        .unwrap();
        assert_eq!(folded.faces().unwrap().len(), 3);
    }

    #[test]
    fn tab_extends_planar_blank() {
        let params = test_params();
        let blank = base_flange_rect(BaseFlangeOptions::new(20.0, 10.0), params).unwrap();
        let area_before = blank.area().unwrap();
        let mut ctx = SheetOpContext::from_shell(blank, params).unwrap();
        let edge = find_edge_at_x(ctx.target_shell(), 10.0);

        let with_tab = tab(&mut ctx, &edge, TabOptions::new(6.0, 4.0)).unwrap();
        let area_after = with_tab.area().unwrap();
        assert!(
            (area_after - (area_before + 24.0)).abs() < 1e-3,
            "expected area {} got {}",
            area_before + 24.0,
            area_after
        );

        // Tab wider than edge must error
        let edge2 = find_edge_at_x(ctx.target_shell(), -10.0);
        assert!(tab(&mut ctx, &edge2, TabOptions::new(20.0, 4.0)).is_err());
    }
}
