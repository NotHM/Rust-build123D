//! Sheet-metal bend relief cut builders and [`bend_relief`] operation.
//!
//! Mirrors upstream `build123d/operations_sheet.py` (`bend_relief` and relief
//! profile helpers), supporting both the brief's bend relief taxonomy
//! ([`ReliefType::None`], [`ReliefType::Rect`], [`ReliefType::Obround`],
//! [`ReliefType::Tear`]) and the canonical `b123d_core::enums::ReliefType`
//! variants (`Round`, `Square`, `Obround`, `ConstantWidth`).

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, ReliefType as CoreReliefType};
use b123d_core::geometry::{Axis, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::sheet_utils::{
    cylinder_info, edge_endpoints, edge_midpoint, face_center_normal, face_geom_type,
    face_normal_at_point,
};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{Edge, Face, Shape, SheetMetalParameters, Shell, Solid, Wire};

use crate::common::types::BuildSheet;
use crate::ops::sheet::core::{
    negligible_area, neighbours, orient_face, outward_direction, planar_pieces, sew_sheet_faces,
    SheetOpContext,
};

/// Fraction of local feature size used when probing for material past a bend end.
pub const RELIEF_PROBE_FRACTION: f64 = 1e-3;

// ---------------------------------------------------------------------------
// `ReliefType` (bend relief shapes) & option structs
// ---------------------------------------------------------------------------

/// Bend-end relief cut shapes.
///
/// Includes `None`, `Rect`, `Obround`, and `Tear` for shop bend-relief modeling
/// as well as `Round` and `Square` matching upstream `build123d` conventions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReliefType {
    /// No relief cut (leaves the bend end unmodified).
    None,
    /// Rectangular notch with sharp inner corners.
    Rect,
    /// Slotted notch with a semicircular rounded end.
    Obround,
    /// Tapered / V-shaped tear relief notch (minimal material removal).
    Tear,
    /// Circular relief hole centered on the end of the fold line.
    #[default]
    Round,
    /// Square-cornered notch aligned to the fold line (alias of `Rect`).
    Square,
}

impl From<CoreReliefType> for ReliefType {
    fn from(value: CoreReliefType) -> Self {
        match value {
            CoreReliefType::Round => Self::Round,
            CoreReliefType::Square => Self::Square,
            CoreReliefType::Obround => Self::Obround,
            CoreReliefType::ConstantWidth => Self::None,
        }
    }
}

/// Configuration options for [`bend_relief`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BendReliefOptions {
    /// Shape of the relief cut.
    pub relief_type: ReliefType,
    /// Hole radius for [`ReliefType::Round`] (`None` defaults to `thickness`).
    pub radius: Option<f64>,
    /// Depth past the fold line (`None` defaults to `bend_radius + thickness`).
    pub depth: Option<f64>,
    /// Width along the fold line (`None` defaults to `thickness`).
    pub width: Option<f64>,
}

impl BendReliefOptions {
    /// Construct a no-op relief.
    pub fn none() -> Self {
        Self {
            relief_type: ReliefType::None,
            radius: None,
            depth: None,
            width: None,
        }
    }

    /// Construct a round hole relief centered on the bend end.
    pub fn round(radius: Option<f64>) -> Self {
        Self {
            relief_type: ReliefType::Round,
            radius,
            depth: None,
            width: None,
        }
    }

    /// Construct a rectangular notch relief.
    pub fn rect(depth: Option<f64>, width: Option<f64>) -> Self {
        Self {
            relief_type: ReliefType::Rect,
            radius: None,
            depth,
            width,
        }
    }

    /// Construct a square-cornered notch relief.
    pub fn square(depth: Option<f64>, width: Option<f64>) -> Self {
        Self {
            relief_type: ReliefType::Square,
            radius: None,
            depth,
            width,
        }
    }

    /// Construct an obround (round-ended slot) notch relief.
    pub fn obround(depth: Option<f64>, width: Option<f64>) -> Self {
        Self {
            relief_type: ReliefType::Obround,
            radius: None,
            depth,
            width,
        }
    }

    /// Construct a tear (V-notch) relief.
    pub fn tear(depth: Option<f64>, width: Option<f64>) -> Self {
        Self {
            relief_type: ReliefType::Tear,
            radius: None,
            depth,
            width,
        }
    }

    /// Validate supplied relief dimensions (must be positive when provided).
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("radius", self.radius),
            ("depth", self.depth),
            ("width", self.width),
        ] {
            if let Some(v) = val {
                if !v.is_finite() || v <= 0.0 {
                    return Err(B123dError::invalid_argument(format!(
                        "{name} must be finite and positive"
                    )));
                }
            }
        }
        match self.relief_type {
            ReliefType::Round if self.depth.is_some() || self.width.is_some() => Err(
                B123dError::invalid_argument("ReliefType::Round only accepts radius"),
            ),
            ReliefType::Rect | ReliefType::Square | ReliefType::Obround | ReliefType::Tear
                if self.radius.is_some() =>
            {
                Err(B123dError::invalid_argument(format!(
                    "{:?} only accepts depth and width",
                    self.relief_type
                )))
            }
            _ => Ok(()),
        }
    }
}

impl Default for BendReliefOptions {
    fn default() -> Self {
        Self::round(None)
    }
}

/// Conventional shop-rule default size for a bend relief dimension.
///
/// Mirrors upstream `_relief_default`: `width` and `radius` default to
/// `thickness`; `depth` defaults to `bend_radius + thickness`.
#[inline]
pub fn relief_default_size(name: &str, bend_radius: f64, parameters: &SheetMetalParameters) -> f64 {
    match name {
        "width" | "radius" => parameters.thickness,
        _ => bend_radius + parameters.thickness,
    }
}

// ---------------------------------------------------------------------------
// 2D relief profile builders (on `Plane::xy()`)
// ---------------------------------------------------------------------------

/// Circular relief profile centered at the origin.
pub fn round_relief_profile(radius: f64) -> Result<Face> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(B123dError::invalid_argument(
            "round relief radius must be positive",
        ));
    }
    Face::make_circle(radius, &Plane::xy())
}

/// Square relief profile centered at the origin.
pub fn square_relief_profile(size: f64) -> Result<Face> {
    if !size.is_finite() || size <= 0.0 {
        return Err(B123dError::invalid_argument(
            "square relief size must be positive",
        ));
    }
    Face::make_rect(size, size, &Plane::xy())
}

/// Rectangular relief profile centered at the origin.
pub fn rect_relief_profile(width: f64, depth: f64) -> Result<Face> {
    if !width.is_finite() || width <= 0.0 || !depth.is_finite() || depth <= 0.0 {
        return Err(B123dError::invalid_argument(
            "rectangular relief width and depth must be positive",
        ));
    }
    Face::make_rect(width, depth, &Plane::xy())
}

/// Obround (stadium) slot profile centered at the origin, rotated 45° so its
/// long axis aligns with the corner diagonal.
///
/// Mirrors upstream `_obround_relief_profile`.
pub fn obround_relief_profile(length: f64, width: f64) -> Result<Face> {
    if !length.is_finite() || length <= 0.0 || !width.is_finite() || width <= 0.0 {
        return Err(B123dError::invalid_argument(
            "obround length and width must be positive",
        ));
    }
    if width >= length {
        return Err(B123dError::invalid_argument("length must exceed width"));
    }
    let radius = 0.5 * width;
    let flank = 0.5 * length - radius;
    let e_bot = Edge::make_line(
        Vector::new(-flank, -radius, 0.0),
        Vector::new(flank, -radius, 0.0),
    )?;
    let e_right = Edge::make_circle(
        radius,
        Plane::from_normal(Vector::new(flank, 0.0, 0.0), Vector::Z)?,
        -90.0,
        90.0,
    )?;
    let e_top = Edge::make_line(
        Vector::new(flank, radius, 0.0),
        Vector::new(-flank, radius, 0.0),
    )?;
    let e_left = Edge::make_circle(
        radius,
        Plane::from_normal(Vector::new(-flank, 0.0, 0.0), Vector::Z)?,
        90.0,
        270.0,
    )?;
    let wire = Wire::make_wire_sequenced(&[e_bot, e_right, e_top, e_left], true)?;
    let slot = Face::make_from_wire(&wire, true)?;
    Face::try_from(slot.as_shape().rotated(Axis::Z, 45.0)?)
}

/// Triangular tear relief profile centered on the origin with base `width` and
/// apex reaching `depth`.
pub fn tear_relief_profile(depth: f64, width: f64) -> Result<Face> {
    if !depth.is_finite() || depth <= 0.0 || !width.is_finite() || width <= 0.0 {
        return Err(B123dError::invalid_argument(
            "tear relief depth and width must be positive",
        ));
    }
    let half = 0.5 * width;
    let pts = [
        Vector::new(-half, 0.0, 0.0),
        Vector::new(half, 0.0, 0.0),
        Vector::new(0.0, -depth, 0.0),
    ];
    Face::make_polygon(&pts, Some(&Plane::xy()))
}

/// Rectangular notch across a fold line end: `x in [0, width]`, `y in [-depth, reach]`.
///
/// Mirrors upstream `_bend_square_profile`.
pub fn bend_square_notch_profile(depth: f64, width: f64, reach: f64) -> Result<Face> {
    if !depth.is_finite() || depth <= 0.0 || !width.is_finite() || width <= 0.0 {
        return Err(B123dError::invalid_argument(
            "notch depth and width must be positive",
        ));
    }
    let face = Face::make_rect(width, depth + reach, &Plane::xy())?;
    Face::try_from(face.as_shape().translated(Vector::new(
        0.5 * width,
        0.5 * (reach - depth),
        0.0,
    ))?)
}

/// Round-ended obround notch across a fold line end: `x in [0, width]`,
/// `y in [-depth, reach]`.
///
/// Mirrors upstream `_bend_obround_profile`.
pub fn bend_obround_notch_profile(depth: f64, width: f64, reach: f64) -> Result<Face> {
    if !depth.is_finite() || depth <= 0.0 || !width.is_finite() || width <= 0.0 {
        return Err(B123dError::invalid_argument(
            "notch depth and width must be positive",
        ));
    }
    let radius = 0.5 * width;
    if depth <= radius {
        return Err(B123dError::invalid_argument(
            "depth must exceed half the width",
        ));
    }
    let flank = depth - radius;
    let e_left = Edge::make_line(Vector::new(0.0, reach, 0.0), Vector::new(0.0, -flank, 0.0))?;
    let e_arc = Edge::make_circle(
        radius,
        Plane::from_normal(Vector::new(radius, -flank, 0.0), Vector::Z)?,
        180.0,
        360.0,
    )?;
    let e_right = Edge::make_line(
        Vector::new(width, -flank, 0.0),
        Vector::new(width, reach, 0.0),
    )?;
    let e_top = Edge::make_line(Vector::new(width, reach, 0.0), Vector::new(0.0, reach, 0.0))?;
    let wire = Wire::make_wire_sequenced(&[e_left, e_arc, e_right, e_top], true)?;
    Face::make_from_wire(&wire, true)
}

/// Tapered tear notch across a fold line end: `x in [0, width]` at `y = reach`,
/// narrowing to a sharp tip at `(width / 2, -depth)`.
pub fn bend_tear_notch_profile(depth: f64, width: f64, reach: f64) -> Result<Face> {
    if !depth.is_finite() || depth <= 0.0 || !width.is_finite() || width <= 0.0 {
        return Err(B123dError::invalid_argument(
            "notch depth and width must be positive",
        ));
    }
    let pts = [
        Vector::new(0.0, reach, 0.0),
        Vector::new(0.5 * width, -depth, 0.0),
        Vector::new(width, reach, 0.0),
    ];
    Face::make_polygon(&pts, Some(&Plane::xy()))
}

// ---------------------------------------------------------------------------
// Bend-end analysis & 3D relief cutting
// ---------------------------------------------------------------------------

/// One end of a cylindrical bend that stops inside sheet material and needs relief.
#[derive(Clone, Copy, Debug)]
pub struct BendEnd {
    /// 3D endpoint on the fold line.
    pub point: Vector,
    /// Unit vector pointing along the fold line away from the bend.
    pub away: Vector,
    /// Reference-surface radius of the cylindrical bend face.
    pub radius: f64,
}

/// Return the `(fold_edge, planar_face)` pairs along a cylindrical bend face.
///
/// Mirrors upstream `_bend_folds`.
pub fn bend_folds(cylinder: &Face, shell: &Shell) -> Result<Vec<(Edge, Face)>> {
    let mut folds = Vec::new();
    for edge in cylinder.edges()? {
        if edge.geom_type()? != GeomType::Line {
            continue;
        }
        let planes = neighbours(&edge, shell, Some(GeomType::Plane))?;
        if planes.len() == 1 {
            folds.push((edge, planes.into_iter().next().expect("len == 1")));
        }
    }
    if folds.is_empty() {
        return Err(B123dError::invalid_argument(
            "bend_relief expects a bend joined to a planar face",
        ));
    }
    Ok(folds)
}

/// Test whether material continues past a bend end inside `plane`.
fn bend_end_probe(point: Vector, away: Vector, outward: Vector, step: f64) -> Vector {
    point + away * step - outward * step
}

/// Find every end of cylindrical `cylinder` that stops inside adjacent planar
/// material and therefore requires relief.
///
/// Mirrors upstream `_bend_ends`.
pub fn bend_ends(cylinder: &Face, shell: &Shell) -> Result<Vec<BendEnd>> {
    let info = cylinder_info(cylinder)?;
    let folds = bend_folds(cylinder, shell)?;
    let first = &folds[0].0;
    let (f0, f1) = edge_endpoints(first)?;
    let along = (f1 - f0).try_normalized()?;
    let step = RELIEF_PROBE_FRACTION * first.length()?.min(info.source_radius);
    let (middle, _) = face_center_normal(cylinder)?;

    let mut ends = Vec::new();
    for direction in [along, -along] {
        let mut found = Vec::new();
        for (edge, plane) in &folds {
            let (c0, c1) = edge_endpoints(edge)?;
            let r0 = (c0 - middle).dot(direction);
            let r1 = (c1 - middle).dot(direction);
            let point = if r0 > r1 { c0 } else { c1 };
            let (outward, _) = outward_direction(edge, plane)?;
            let probe = bend_end_probe(point, direction, outward, step);
            let dist = plane.as_shape().distance_to_point(probe)?;
            if dist < 0.5 * step {
                found.push(point);
            }
        }
        if found.len() > 1 {
            return Err(B123dError::invalid_argument(
                "this bend ends with material on both sides of the fold line, which needs the sheet ripped rather than notched",
            ));
        }
        if let Some(pt) = found.into_iter().next() {
            ends.push(BendEnd {
                point: pt,
                away: direction,
                radius: info.source_radius,
            });
        }
    }
    Ok(ends)
}

/// Cut a 2D `profile` (already placed in 3D inside a plane normal to `normal`)
/// out of `face` by extruding it into a thin prismatic solid cutter.
///
/// Returns `Ok(None)` when the cutter leaves the face unchanged, or
/// `Ok(Some(trimmed_face))` when material was cleanly removed.
pub fn cut_profile_from_face_3d(
    face: &Face,
    profile_3d: &Face,
    normal: Vector,
    span: f64,
) -> Result<Option<Face>> {
    let n = normal.try_normalized()?;
    let shifted = Face::try_from(profile_3d.as_shape().translated(-n * span)?)?;
    let cutter = Solid::extrude_from_face(&shifted, n * (2.0 * span))?;
    let cut = face.as_shape().cut(cutter.as_shape())?;
    let pieces = planar_pieces(&cut)?;
    if pieces.len() > 1 {
        return Err(B123dError::invalid_argument(
            "the relief cut separates part of the face from the rest",
        ));
    }
    let orig_area = face.area().unwrap_or(0.0);
    match pieces.into_iter().next() {
        None => Ok(None),
        Some(f) => {
            if (f.area().unwrap_or(0.0) - orig_area).abs() <= negligible_area(face) {
                Ok(None)
            } else {
                let desired = face_center_normal(face)?.1;
                Ok(Some(orient_face(&f, desired)?))
            }
        }
    }
}

/// Cut a single relief notch or round hole at `(point, away)` in `shell`.
fn cut_single_bend_relief(
    shell: &Shell,
    point: Vector,
    away: Vector,
    options: &BendReliefOptions,
    bend_radius: f64,
    parameters: &SheetMetalParameters,
) -> Result<Shell> {
    // Re-locate the fold edge fresh on the current shell.
    let mut found: Option<(Edge, Face, Face)> = None;
    for edge in shell.edges()? {
        if edge.geom_type()? != GeomType::Line {
            continue;
        }
        let (c0, c1) = edge_endpoints(&edge)?;
        if (c0 - point).length().min((c1 - point).length()) > TOLERANCE {
            continue;
        }
        let dir = (c1 - c0).try_normalized()?;
        if dir.dot(away).abs() < 1.0 - TOLERANCE {
            continue;
        }
        let planes = neighbours(&edge, shell, Some(GeomType::Plane))?;
        let bends = neighbours(&edge, shell, Some(GeomType::Cylinder))?;
        if planes.len() == 1 && bends.len() == 1 {
            found = Some((
                edge,
                planes.into_iter().next().expect("len == 1"),
                bends.into_iter().next().expect("len == 1"),
            ));
            break;
        }
    }
    let (fold_edge, base, cylinder) = found
        .ok_or_else(|| B123dError::invalid_argument("no fold line ends at this relief point"))?;

    let (outward, _) = outward_direction(&fold_edge, &base)?;
    let normal = face_normal_at_point(&base, edge_midpoint(&fold_edge)?)?.try_normalized()?;
    let frame = Plane::from_origin_x_y(point, away, outward)?;

    let local_profile = match options.relief_type {
        ReliefType::None => return Ok(shell.clone()),
        ReliefType::Round => {
            let r = options
                .radius
                .unwrap_or_else(|| relief_default_size("radius", bend_radius, parameters));
            round_relief_profile(r)?
        }
        ReliefType::Rect | ReliefType::Square => {
            let d = options
                .depth
                .unwrap_or_else(|| relief_default_size("depth", bend_radius, parameters));
            let w = options
                .width
                .unwrap_or_else(|| relief_default_size("width", bend_radius, parameters));
            bend_square_notch_profile(d, w, TOLERANCE * 10.0)?
        }
        ReliefType::Obround => {
            let d = options
                .depth
                .unwrap_or_else(|| relief_default_size("depth", bend_radius, parameters));
            let w = options
                .width
                .unwrap_or_else(|| relief_default_size("width", bend_radius, parameters));
            bend_obround_notch_profile(d, w, TOLERANCE * 10.0)?
        }
        ReliefType::Tear => {
            let d = options
                .depth
                .unwrap_or_else(|| relief_default_size("depth", bend_radius, parameters));
            let w = options
                .width
                .unwrap_or_else(|| relief_default_size("width", bend_radius, parameters));
            bend_tear_notch_profile(d, w, TOLERANCE * 10.0)?
        }
    };

    let placed_profile = Face::try_from(local_profile.as_shape().moved(frame.location())?)?;
    let span = shell.bounding_box(false, 0.0)?.diagonal().max(10.0);

    let mut replacements: Vec<(Face, Face)> = Vec::new();
    if let Some(trimmed_base) = cut_profile_from_face_3d(&base, &placed_profile, normal, span)? {
        replacements.push((base.clone(), trimmed_base));
    }

    // Round relief is centered on the fold line end, so it trims into the bend too.
    if options.relief_type == ReliefType::Round {
        let shifted = Face::try_from(placed_profile.as_shape().translated(-normal * span)?)?;
        let cutter = Solid::extrude_from_face(&shifted, normal * (2.0 * span))?;
        let cyl_cut = cylinder.as_shape().cut(cutter.as_shape())?;
        let cyl_pieces = planar_pieces(&cyl_cut)?;
        if cyl_pieces.len() == 1 {
            let desired = face_center_normal(&cylinder)?.1;
            replacements.push((cylinder.clone(), orient_face(&cyl_pieces[0], desired)?));
        }
    }

    if replacements.is_empty() {
        return Err(B123dError::invalid_argument(
            "the bend relief removed no material at the bend end",
        ));
    }

    let mut updated = Vec::new();
    for face in shell.faces()? {
        if let Some((_, rep)) = replacements.iter().find(|(old, _)| old.is_same(&face)) {
            updated.push(rep.clone());
        } else {
            updated.push(face);
        }
    }
    sew_sheet_faces(&updated)
}

// ---------------------------------------------------------------------------
// Public bend_relief entry points
// ---------------------------------------------------------------------------

/// Cut bend relief notches or holes where cylindrical `bends` end inside sheet
/// material.
///
/// Mirrors upstream `operations_sheet.bend_relief`.
pub fn bend_relief(
    ctx: &mut SheetOpContext<'_>,
    bends: &[Face],
    options: BendReliefOptions,
) -> Result<Shell> {
    if bends.is_empty() {
        return Err(B123dError::invalid_argument(
            "bend_relief requires at least one bend face",
        ));
    }
    options.validate()?;
    let bend_refs: Vec<&Shape> = bends.iter().map(ShapeInput::as_shape).collect();
    ctx.validate_shapes_in_sheet(&bend_refs, "bend_relief faces")?;

    for face in bends {
        if face_geom_type(face)? != GeomType::Cylinder {
            return Err(B123dError::invalid_argument(
                "bend_relief takes only cylindrical bend faces",
            ));
        }
    }

    if options.relief_type == ReliefType::None {
        return Ok(ctx.target_shell().clone());
    }

    let params = *ctx.parameters();
    let mut target = ctx.target_shell().clone();
    let mut plans = Vec::new();
    for cyl in bends {
        for end in bend_ends(cyl, &target)? {
            plans.push(end);
        }
    }

    for end in plans {
        target =
            cut_single_bend_relief(&target, end.point, end.away, &options, end.radius, &params)?;
    }

    ctx.publish(target, None)
}

/// Builder-mode wrapper for [`bend_relief`] targeting an active [`BuildSheet`].
pub fn bend_relief_in(
    builder: &mut BuildSheet,
    bends: &[Face],
    options: BendReliefOptions,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    bend_relief(&mut ctx, bends, options)
}

/// Algebra-mode wrapper for [`bend_relief`], resolving the owning shell from `bends`.
pub fn bend_relief_algebra(
    bends: &[Face],
    options: BendReliefOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    if bends.is_empty() {
        return Err(B123dError::invalid_argument(
            "bend_relief requires at least one bend face",
        ));
    }
    let shell = bends[0]
        .as_shape()
        .topo_parent()
        .and_then(|p| Shell::try_from(p.clone()).ok())
        .ok_or_else(|| {
            B123dError::invalid_argument("bend_relief faces must belong to a sheet Shell")
        })?;
    let mut ctx = SheetOpContext::from_shell(shell, parameters)?;
    bend_relief(&mut ctx, bends, options)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::SheetSurface;

    use crate::ops::sheet::flange::{edge_flange, EdgeFlangeOptions};

    fn test_params() -> SheetMetalParameters {
        SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap()
    }

    #[test]
    fn relief_profiles_have_valid_areas() {
        let round = round_relief_profile(2.0).unwrap();
        assert!((round.area().unwrap() - std::f64::consts::PI * 4.0).abs() < 1e-3);

        let rect = rect_relief_profile(4.0, 2.0).unwrap();
        assert!((rect.area().unwrap() - 8.0).abs() < 1e-3);

        let sq = square_relief_profile(3.0).unwrap();
        assert!((sq.area().unwrap() - 9.0).abs() < 1e-3);

        let obround = obround_relief_profile(6.0, 2.0).unwrap();
        let expected_obround = 4.0 * 2.0 + std::f64::consts::PI * 1.0;
        assert!((obround.area().unwrap() - expected_obround).abs() < 1e-2);

        let tear = tear_relief_profile(4.0, 2.0).unwrap();
        assert!((tear.area().unwrap() - 4.0).abs() < 1e-3);

        assert!(obround_relief_profile(2.0, 2.0).is_err());
        assert!(BendReliefOptions::round(Some(-1.0)).validate().is_err());
        assert!(BendReliefOptions::rect(Some(1.0), None).validate().is_ok());
    }

    #[test]
    fn bend_relief_notches_gapped_flange_ends() {
        let params = test_params();
        let base = Face::make_rect(20.0, 20.0, &Plane::xy()).unwrap();
        let shell = sew_sheet_faces(&[base]).unwrap();
        let area_before = {
            let mut tmp = SheetOpContext::from_shell(shell.clone(), params).unwrap();
            let edge = tmp
                .target_shell()
                .edges()
                .unwrap()
                .into_iter()
                .find(|e| (edge_midpoint(e).unwrap().x - 10.0).abs() < 1e-4)
                .unwrap();
            let flanged = edge_flange(
                &mut tmp,
                &[edge],
                EdgeFlangeOptions::new(10.0).with_gap(4.0),
            )
            .unwrap();
            flanged.area().unwrap()
        };

        let mut ctx = SheetOpContext::from_shell(shell, params).unwrap();
        let edge = ctx
            .target_shell()
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| (edge_midpoint(e).unwrap().x - 10.0).abs() < 1e-4)
            .unwrap();
        let flanged = edge_flange(
            &mut ctx,
            &[edge],
            EdgeFlangeOptions::new(10.0).with_gap(4.0),
        )
        .unwrap();
        let bend = flanged
            .faces()
            .unwrap()
            .into_iter()
            .find(|f| face_geom_type(f).ok() == Some(GeomType::Cylinder))
            .expect("expected bend cylinder");

        let relieved = bend_relief(
            &mut ctx,
            &[bend],
            BendReliefOptions::rect(Some(3.0), Some(1.5)),
        )
        .unwrap();
        assert!(
            relieved.area().unwrap() < area_before - 1.0,
            "expected relief to remove material: before={area_before}, after={}",
            relieved.area().unwrap()
        );
    }
}
