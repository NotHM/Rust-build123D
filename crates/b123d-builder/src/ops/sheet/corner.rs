//! Sheet-metal corner analysis and operations: [`Corner`], [`corner_relief`],
//! and [`corner_close`].
//!
//! Mirrors upstream `build123d/operations_sheet.py` (`_Corner`, `corner_relief`,
//! `_constant_width_cutter`, and corner closing).

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, ReliefType};
use b123d_core::geometry::{Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::sheet_utils::{edge_endpoints, face_center_normal, face_geom_type};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{Edge, Face, Shape, SheetMetalParameters, Shell, Solid, Vertex};

use crate::common::types::BuildSheet;
use crate::ops::sheet::core::{
    extrude_edge_to_face, fold_pieces, neighbours, orient_face, outward_direction, planar_pieces,
    sew_sheet_faces, SheetOpContext,
};
use crate::ops::sheet::relief::{
    cut_profile_from_face_3d, obround_relief_profile, round_relief_profile, square_relief_profile,
};

// ---------------------------------------------------------------------------
// `Corner` analysis (mirrors upstream `_Corner`)
// ---------------------------------------------------------------------------

/// A corner of a planar face where two cylindrical bends' fold lines meet.
#[derive(Clone, Debug)]
pub struct Corner {
    /// Supporting planar base face.
    pub base: Face,
    /// 3D corner intersection point.
    pub point: Vector,
    /// The two fold-line edges meeting at (or projecting through) `point`.
    pub bend_edges: [Edge; 2],
    /// The two cylindrical bend faces attached to `bend_edges`.
    pub bends: [Face; 2],
    /// Optional planar flange walls immediately beyond each bend.
    pub flanges: [Option<Face>; 2],
    /// Unit in-plane directions pointing outward from `base` into each bend.
    pub axes: [Vector; 2],
    /// Symmetric orthonormal flat axes straddling the corner bisector (`x = y`).
    pub flat_axes: [Vector; 2],
    /// `true` when the sheet wraps around a concave corner rather than stopping.
    pub wrapped: bool,
}

impl Corner {
    /// Analyze the corner at 3D point `corner` on planar `base` inside `shell`.
    ///
    /// Mirrors upstream `_corner_at` / `_corner_frames`.
    pub fn analyze(
        shell: &Shell,
        base: &Face,
        corner: Vector,
        _parameters: &SheetMetalParameters,
    ) -> Result<Self> {
        let mut touching: Vec<(Edge, Face)> = Vec::new();
        for edge in base.edges()? {
            if edge.geom_type()? != GeomType::Line {
                continue;
            }
            let bends: Vec<Face> = neighbours(&edge, shell, Some(GeomType::Cylinder))?
                .into_iter()
                .filter(|f| !f.is_same(base))
                .collect();
            if bends.is_empty() {
                continue;
            }
            let (s, e) = edge_endpoints(&edge)?;
            let along = (e - s).try_normalized()?;
            let offset = corner - s;
            let perp = offset - along * offset.dot(along);
            if perp.length() <= TOLERANCE {
                touching.push((edge, bends.into_iter().next().expect("checked non-empty")));
            }
        }
        if touching.len() != 2 {
            return Err(B123dError::invalid_argument(format!(
                "{} fold line(s) pass through this corner, expected 2",
                touching.len()
            )));
        }

        let (e0, b0) = touching.remove(0);
        let (e1, b1) = touching.remove(0);
        let (out0, _) = outward_direction(&e0, base)?;
        let (out1, _) = outward_direction(&e1, base)?;
        let axes = [out0.try_normalized()?, out1.try_normalized()?];

        let bisector = (axes[0] + axes[1]).try_normalized()?;
        let square = (axes[0] - axes[1]).try_normalized()?;
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let flat_axes = [
            (bisector + square) * inv_sqrt2,
            (bisector - square) * inv_sqrt2,
        ];

        let wrapped = corner_is_concave(base, corner, axes);
        let f0 = flange_beyond_bend(shell, base, &e0, &b0)?;
        let f1 = flange_beyond_bend(shell, base, &e1, &b1)?;

        Ok(Self {
            base: base.clone(),
            point: corner,
            bend_edges: [e0, e1],
            bends: [b0, b1],
            flanges: [f0, f1],
            axes,
            flat_axes,
            wrapped,
        })
    }

    /// Unit normal of the plane bisecting the corner.
    pub fn mirror_normal(&self) -> Result<Vector> {
        (self.axes[0] - self.axes[1]).try_normalized()
    }

    /// All bend and flange faces belonging to this corner (excluding `base`).
    pub fn corner_faces(&self) -> Result<Vec<Face>> {
        if self.wrapped {
            return Err(B123dError::invalid_argument(
                "the sheet wraps around this corner, so its flanges have no single gap to carry through - a constant width relief is not defined here",
            ));
        }
        let mut faces = vec![self.bends[0].clone(), self.bends[1].clone()];
        for fl in self.flanges.iter().flatten() {
            faces.push(fl.clone());
        }
        Ok(faces)
    }

    /// Gap separating the two flange walls at this corner.
    ///
    /// Mirrors upstream `_flange_gap`.
    pub fn flange_gap(&self, shell: &Shell) -> Result<f64> {
        if self.wrapped {
            return Err(B123dError::invalid_argument(
                "the sheet wraps around this corner, so its flanges have no single gap to carry through",
            ));
        }
        let (Some(w0), Some(w1)) = (&self.flanges[0], &self.flanges[1]) else {
            return Err(B123dError::invalid_argument(
                "corner must carry 2 flange walls to measure gap",
            ));
        };

        for edge in w0.edges()? {
            if neighbours(&edge, shell, None)?
                .iter()
                .any(|other| other.is_same(w1))
            {
                return Err(B123dError::invalid_argument(
                    "the flanges touch at this corner, so there is no gap between them to carry through",
                ));
            }
        }

        let mut nearest = Vec::with_capacity(2);
        for wall in [w0, w1] {
            let mut best: Option<(f64, Edge)> = None;
            for edge in wall.edges()? {
                if neighbours(&edge, shell, None)?.len() != 1 {
                    continue;
                }
                let d = edge.as_shape().distance_to_point(self.point)?;
                if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
                    best = Some((d, edge));
                }
            }
            let (_, edge) =
                best.ok_or_else(|| B123dError::invalid_argument("flange wall has no free edge"))?;
            nearest.push(edge);
        }

        let (a0, a1) = edge_endpoints(&nearest[0])?;
        let (b0, b1) = edge_endpoints(&nearest[1])?;
        let d0 = (a1 - a0).try_normalized()?;
        let d1 = (b1 - b0).try_normalized()?;
        if d0.cross(d1).length() > TOLERANCE {
            return Err(B123dError::invalid_argument(
                "flange edges at this corner are not parallel, so the gap between them is not constant",
            ));
        }
        nearest[0].as_shape().distance_to(nearest[1].as_shape())
    }
}

/// Test whether the sheet wraps around a concave corner rather than stopping at it.
///
/// Mirrors upstream `_corner_is_concave`.
pub fn corner_is_concave(base: &Face, corner: Vector, axes: [Vector; 2]) -> bool {
    let step = (axes[0].length().min(axes[1].length()) * 1e-5).max(1e-5);
    base.is_inside_2d(corner + (axes[0] - axes[1]) * step, TOLERANCE)
        .unwrap_or(false)
}

fn flange_beyond_bend(
    shell: &Shell,
    base: &Face,
    fold_edge: &Edge,
    cylinder: &Face,
) -> Result<Option<Face>> {
    let (s, e) = edge_endpoints(fold_edge)?;
    let along = (e - s).try_normalized()?;
    for candidate in cylinder.edges()? {
        if candidate.geom_type()? != GeomType::Line {
            continue;
        }
        let (cs, ce) = edge_endpoints(&candidate)?;
        let cdir = (ce - cs).try_normalized()?;
        if cdir.dot(along).abs() < 1.0 - TOLERANCE {
            continue;
        }
        for plane in neighbours(&candidate, shell, Some(GeomType::Plane))? {
            if !plane.is_same(base) {
                return Ok(Some(plane));
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Option structs
// ---------------------------------------------------------------------------

/// Configuration options for [`corner_relief`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CornerReliefOptions {
    /// Relief shape (`Round`, `Square`, `Obround`, or `ConstantWidth`).
    pub relief_type: ReliefType,
    /// Circle radius for [`ReliefType::Round`].
    pub radius: Option<f64>,
    /// Side length for [`ReliefType::Square`].
    pub size: Option<f64>,
    /// Overall diagonal length for [`ReliefType::Obround`].
    pub length: Option<f64>,
    /// Slot width for [`ReliefType::Obround`].
    pub width: Option<f64>,
    /// Depth reaching into the base for [`ReliefType::ConstantWidth`].
    pub depth: Option<f64>,
    /// Offset along the corner bisector (positive outward between flanges).
    pub offset: f64,
}

impl CornerReliefOptions {
    /// Construct a circular corner relief centered on the corner vertex.
    pub fn round(radius: f64) -> Self {
        Self {
            relief_type: ReliefType::Round,
            radius: Some(radius),
            size: None,
            length: None,
            width: None,
            depth: None,
            offset: 0.0,
        }
    }

    /// Construct a square corner relief aligned to the corner bisector axes.
    pub fn square(size: f64) -> Self {
        Self {
            relief_type: ReliefType::Square,
            radius: None,
            size: Some(size),
            length: None,
            width: None,
            depth: None,
            offset: 0.0,
        }
    }

    /// Construct a diagonal obround slot corner relief.
    pub fn obround(length: f64, width: f64) -> Self {
        Self {
            relief_type: ReliefType::Obround,
            radius: None,
            size: None,
            length: Some(length),
            width: Some(width),
            depth: None,
            offset: 0.0,
        }
    }

    /// Construct a constant-width corner relief carrying the flange gap through.
    pub fn constant_width(depth: f64) -> Self {
        Self {
            relief_type: ReliefType::ConstantWidth,
            radius: None,
            size: None,
            length: None,
            width: None,
            depth: Some(depth),
            offset: 0.0,
        }
    }

    /// Shift the relief center along the corner bisector.
    pub fn with_offset(mut self, offset: f64) -> Self {
        self.offset = offset;
        self
    }

    /// Validate supplied corner relief parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.offset.is_finite() {
            return Err(B123dError::invalid_argument("offset must be finite"));
        }
        if self.offset != 0.0 && self.relief_type == ReliefType::ConstantWidth {
            return Err(B123dError::invalid_argument(
                "ConstantWidth does not accept offset",
            ));
        }
        let check_pos = |name: &str, v: Option<f64>| -> Result<f64> {
            let val = v.ok_or_else(|| {
                B123dError::invalid_argument(format!(
                    "{name} is required for {:?}",
                    self.relief_type
                ))
            })?;
            if !val.is_finite() || val <= 0.0 {
                return Err(B123dError::invalid_argument(format!(
                    "{name} must be positive"
                )));
            }
            Ok(val)
        };
        match self.relief_type {
            ReliefType::Round => {
                check_pos("radius", self.radius)?;
            }
            ReliefType::Square => {
                check_pos("size", self.size)?;
            }
            ReliefType::Obround => {
                let len = check_pos("length", self.length)?;
                let w = check_pos("width", self.width)?;
                if w >= len {
                    return Err(B123dError::invalid_argument("length must exceed width"));
                }
            }
            ReliefType::ConstantWidth => {
                check_pos("depth", self.depth)?;
            }
        }
        Ok(())
    }
}

/// Configuration options for [`corner_close`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CornerCloseOptions {
    /// Clearance gap left between the two closed flange wall ends.
    pub gap: f64,
}

impl CornerCloseOptions {
    /// Construct corner-close options leaving `gap` clearance.
    pub fn new(gap: f64) -> Self {
        Self { gap }
    }

    /// Validate `gap` (must be strictly positive so the sheet remains unfoldable).
    pub fn validate(&self) -> Result<()> {
        if !self.gap.is_finite() || self.gap <= 0.0 {
            return Err(B123dError::invalid_argument(
                "gap must be positive - walls that touch are sewn together and cannot be unfolded",
            ));
        }
        Ok(())
    }
}

impl Default for CornerCloseOptions {
    fn default() -> Self {
        Self::new(0.25)
    }
}

// ---------------------------------------------------------------------------
// Corner relief cutters & public operations
// ---------------------------------------------------------------------------

/// Build the 3D prismatic cutter solid for a [`ReliefType::ConstantWidth`]
/// corner relief.
///
/// Mirrors upstream `_constant_width_cutter`.
pub fn constant_width_cutter(shell: &Shell, at: &Corner, depth: f64) -> Result<Solid> {
    let faces = at.corner_faces()?;
    let width = at.flange_gap(shell)?;
    let normal = at.mirror_normal()?;
    let (base_center, up) = face_center_normal(&at.base)?;

    let mut along = up.cross(normal).try_normalized()?;
    if (base_center - at.point).dot(along) > 0.0 {
        along = -along;
    }

    let mut reach = 0.0_f64;
    for face in &faces {
        for v in face.vertices()? {
            reach = reach.max((v.to_vector() - at.point).dot(along));
        }
    }
    let overshoot = reach + 0.5 * width + TOLERANCE;
    let span = shell.bounding_box(false, 0.0)?.diagonal().max(10.0);
    let length = depth + overshoot;

    let body_origin = at.point + along * (overshoot - 0.5 * length) - up * span;
    let body_plane = Plane::from_origin_x_y(body_origin, normal, along)?;
    let body_face = Face::make_rect(width, length, &body_plane)?;
    let body = Solid::extrude_from_face(&body_face, up * (2.0 * span))?;

    let cap_origin = at.point - along * depth - up * span;
    let cap_plane = Plane::from_origin_x_y(cap_origin, along, normal)?;
    let cap = Solid::make_cylinder_on_plane(0.5 * width, 2.0 * span, cap_plane, 360.0)?;

    let fused = body.as_shape().fuse(cap.as_shape())?;
    Solid::try_from(fused)
}

/// Cut corner relief where two bends meet at each vertex in `vertices`.
///
/// Mirrors upstream `operations_sheet.corner_relief`.
pub fn corner_relief(
    ctx: &mut SheetOpContext<'_>,
    vertices: &[Vertex],
    options: CornerReliefOptions,
) -> Result<Shell> {
    if vertices.is_empty() {
        return Err(B123dError::invalid_argument(
            "corner_relief requires at least one vertex",
        ));
    }
    options.validate()?;
    let v_refs: Vec<&Shape> = vertices.iter().map(ShapeInput::as_shape).collect();
    ctx.validate_shapes_in_sheet(&v_refs, "corner_relief vertices")?;

    let params = *ctx.parameters();
    let mut target = ctx.target_shell().clone();
    for vertex in vertices {
        target = cut_single_corner_relief(&target, vertex.to_vector(), &options, &params)?;
    }
    ctx.publish(target, None)
}

fn cut_single_corner_relief(
    shell: &Shell,
    corner: Vector,
    options: &CornerReliefOptions,
    parameters: &SheetMetalParameters,
) -> Result<Shell> {
    let mut base: Option<Face> = None;
    let mut best_area = -1.0_f64;
    for face in shell.faces()? {
        if face_geom_type(&face)? != GeomType::Plane {
            continue;
        }
        if face.as_shape().distance_to_point(corner)? < TOLERANCE {
            let area = face.area().unwrap_or(0.0);
            if area > best_area {
                best_area = area;
                base = Some(face);
            }
        }
    }
    let base = base.ok_or_else(|| {
        B123dError::invalid_argument("corner_relief vertices must be a corner of a planar face")
    })?;

    let at = Corner::analyze(shell, &base, corner, parameters)?;
    let before_area = shell.area().unwrap_or(0.0);

    let result = if options.relief_type == ReliefType::ConstantWidth {
        let depth = options.depth.expect("validated");
        let cutter = constant_width_cutter(shell, &at, depth)?;
        let cut = shell.as_shape().cut(cutter.as_shape())?;
        let shells = b123d_topology::shape_core::extract_subshapes(
            &cut,
            b123d_core::enums::ShapeType::Shell,
        )?;
        if shells.is_empty() {
            return Err(B123dError::unfold_failure(
                "constant width corner relief removed entire sheet",
            ));
        }
        if shells.len() == 1 {
            Shell::try_from(shells.into_iter().next().expect("len == 1"))?
        } else {
            // Keep the shell component containing the corner base's far vertex.
            let mut far = corner;
            let mut max_d = -1.0;
            for v in base.vertices()? {
                let d = (v.to_vector() - corner).length();
                if d > max_d {
                    max_d = d;
                    far = v.to_vector();
                }
            }
            let mut best: Option<(f64, Shell)> = None;
            for raw in shells {
                let cand = Shell::try_from(raw)?;
                let d = cand.as_shape().distance_to_point(far)?;
                if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
                    best = Some((d, cand));
                }
            }
            best.expect("shells non-empty").1
        }
    } else {
        let mut local_profile = match options.relief_type {
            ReliefType::Round => round_relief_profile(options.radius.expect("validated"))?,
            ReliefType::Square => square_relief_profile(options.size.expect("validated"))?,
            ReliefType::Obround => obround_relief_profile(
                options.length.expect("validated"),
                options.width.expect("validated"),
            )?,
            ReliefType::ConstantWidth => unreachable!(),
        };
        if options.offset != 0.0 {
            let step = options.offset * std::f64::consts::FRAC_1_SQRT_2;
            local_profile = Face::try_from(
                local_profile
                    .as_shape()
                    .translated(Vector::new(step, step, 0.0))?,
            )?;
        }

        let (_, up) = face_center_normal(&base)?;
        let frame = Plane::from_origin_x_y(corner, at.flat_axes[0], at.flat_axes[1])?;
        let placed = Face::try_from(local_profile.as_shape().moved(frame.location())?)?;
        let span = shell.bounding_box(false, 0.0)?.diagonal().max(10.0);

        let mut updated = Vec::new();
        for face in shell.faces()? {
            if face.is_same(&base) {
                if let Some(trimmed) = cut_profile_from_face_3d(&face, &placed, up, span)? {
                    updated.push(trimmed);
                } else {
                    updated.push(face);
                }
            } else if at.bends.iter().any(|b| b.is_same(&face)) {
                let shifted = Face::try_from(placed.as_shape().translated(-up * span)?)?;
                let cutter = Solid::extrude_from_face(&shifted, up * (2.0 * span))?;
                let cut = face.as_shape().cut(cutter.as_shape())?;
                let pieces = planar_pieces(&cut)?;
                if pieces.len() == 1 {
                    let desired = face_center_normal(&face)?.1;
                    updated.push(orient_face(&pieces[0], desired)?);
                } else {
                    updated.push(face);
                }
            } else {
                updated.push(face);
            }
        }
        sew_sheet_faces(&updated)?
    };

    let after_area = result.area().unwrap_or(0.0);
    let area_tol = (shell
        .as_shape()
        .bounding_box()
        .map(|bb| bb.diagonal())
        .unwrap_or(1.0)
        .max(1.0)
        * TOLERANCE)
        .max(1e-10);
    if (before_area - after_area) <= area_tol {
        return Err(B123dError::invalid_argument(
            "the corner relief removed nothing",
        ));
    }
    if options.offset == 0.0
        && result
            .vertices()?
            .iter()
            .any(|v| (v.to_vector() - corner).length() < TOLERANCE)
    {
        return Err(B123dError::invalid_argument(
            "the corner vertex survived the relief - the profile closes before opening the corner",
        ));
    }

    Ok(result)
}

/// Builder-mode wrapper for [`corner_relief`] targeting an active [`BuildSheet`].
pub fn corner_relief_in(
    builder: &mut BuildSheet,
    vertices: &[Vertex],
    options: CornerReliefOptions,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    corner_relief(&mut ctx, vertices, options)
}

/// Algebra-mode wrapper for [`corner_relief`].
pub fn corner_relief_algebra(
    vertices: &[Vertex],
    options: CornerReliefOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    if vertices.is_empty() {
        return Err(B123dError::invalid_argument(
            "corner_relief requires at least one vertex",
        ));
    }
    let shell = vertices[0]
        .as_shape()
        .topo_parent()
        .and_then(|p| Shell::try_from(p.clone()).ok())
        .ok_or_else(|| {
            B123dError::invalid_argument("corner_relief vertices must belong to a sheet Shell")
        })?;
    let mut ctx = SheetOpContext::from_shell(shell, parameters)?;
    corner_relief(&mut ctx, vertices, options)
}

/// Close an open corner between two planar flange walls by extending each wall's
/// selected free edge toward their plane intersection line, leaving `options.gap`
/// clearance so the sheet remains unfoldable.
pub fn corner_close(
    ctx: &mut SheetOpContext<'_>,
    edges: &[Edge],
    options: CornerCloseOptions,
) -> Result<Shell> {
    options.validate()?;
    if edges.len() != 2 {
        return Err(B123dError::invalid_argument(
            "corner_close requires exactly 2 free edges facing each other across the corner",
        ));
    }
    let e_refs: Vec<&Shape> = edges.iter().map(ShapeInput::as_shape).collect();
    ctx.validate_shapes_in_sheet(&e_refs, "corner_close edges")?;

    let target = ctx.target_shell().clone();
    let mut walls = Vec::with_capacity(2);
    let mut outs = Vec::with_capacity(2);
    let mut normals = Vec::with_capacity(2);
    for edge in edges {
        if edge.geom_type()? != GeomType::Line {
            return Err(B123dError::invalid_argument(
                "corner_close edges must be linear",
            ));
        }
        let adj = neighbours(edge, &target, Some(GeomType::Plane))?;
        if adj.len() != 1 {
            return Err(B123dError::invalid_argument(
                "corner_close edges must be free edges of planar flange walls",
            ));
        }
        let wall = adj.into_iter().next().expect("len == 1");
        let (out, n) = outward_direction(edge, &wall)?;
        walls.push(wall);
        outs.push(out);
        normals.push(n);
    }

    let ridge = normals[0].cross(normals[1]);
    if ridge.length() <= TOLERANCE {
        return Err(B123dError::invalid_argument(
            "corner_close walls are coplanar; use miter::corner_fill for parallel flats",
        ));
    }
    let heading = ridge.try_normalized()?;
    let (p0, _) = face_center_normal(&walls[0])?;
    let (p1, _) = face_center_normal(&walls[1])?;

    // Compute a point on the intersection line of the two planes.
    let n0 = normals[0];
    let n1 = normals[1];
    let d0 = n0.dot(p0);
    let d1 = n1.dot(p1);
    let h2 = ridge.length_squared();
    let line_pt = (n1 * d0 - n0 * d1).cross(ridge) / h2;

    let reach = target.bounding_box(false, 0.0)?.diagonal().max(10.0);
    let mut into = Vec::with_capacity(2);
    for i in 0..2 {
        let mut dir = heading.cross(normals[i]).try_normalized()?;
        if dir.dot(outs[i]) > 0.0 {
            dir = -dir;
        }
        into.push(dir);
    }
    let back = options.gap / (into[0] - into[1]).length();

    let mut updated_walls = Vec::with_capacity(2);
    for i in 0..2 {
        let grown_part = extrude_edge_to_face(&edges[i], outs[i] * reach)?;
        let oriented_grow = orient_face(&grown_part, normals[i])?;
        let fused = walls[i].as_shape().fuse(oriented_grow.as_shape())?;
        let merged = planar_pieces(&fused)?;
        if merged.len() != 1 {
            return Err(B123dError::invalid_argument(
                "corner_close could not extend flange wall cleanly",
            ));
        }
        let cut_pt = line_pt + into[i] * back;
        let cut_normal = -into[i];
        let trimmed = fold_pieces(&merged[0], cut_pt, cut_normal, false)?;
        if trimmed.len() != 1 {
            return Err(B123dError::invalid_argument(
                "corner_close cut split the flange wall",
            ));
        }
        updated_walls.push(orient_face(&trimmed[0], normals[i])?);
    }

    ctx.apply_faces(updated_walls, &walls)
}

/// Builder-mode wrapper for [`corner_close`] targeting an active [`BuildSheet`].
pub fn corner_close_in(
    builder: &mut BuildSheet,
    edges: &[Edge],
    options: CornerCloseOptions,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    corner_close(&mut ctx, edges, options)
}

/// Algebra-mode wrapper for [`corner_close`].
pub fn corner_close_algebra(
    edges: &[Edge],
    options: CornerCloseOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_edges_algebra(edges, parameters)?;
    corner_close(&mut ctx, edges, options)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::SheetSurface;
    use b123d_topology::sheet_utils::edge_midpoint;

    use crate::ops::sheet::flange::{edge_flange, EdgeFlangeOptions};

    fn test_params() -> SheetMetalParameters {
        SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap()
    }

    fn two_adjacent_flanges() -> (Shell, Vector) {
        let base = Face::make_rect(20.0, 20.0, &Plane::xy()).unwrap();
        let shell = sew_sheet_faces(&[base]).unwrap();
        let mut ctx = SheetOpContext::from_shell(shell, test_params()).unwrap();
        let e_x = ctx
            .target_shell()
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| (edge_midpoint(e).unwrap().x - 10.0).abs() < 1e-4)
            .unwrap();
        let e_y = ctx
            .target_shell()
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| (edge_midpoint(e).unwrap().y - 10.0).abs() < 1e-4)
            .unwrap();
        let s = edge_flange(
            &mut ctx,
            &[e_x, e_y],
            EdgeFlangeOptions::new(10.0).with_gap(1.0),
        )
        .unwrap();
        (s, Vector::new(10.0, 10.0, 0.0))
    }

    #[test]
    fn corner_analysis_and_round_relief() {
        let params = test_params();
        let (shell, corner_pt) = two_adjacent_flanges();
        let corner_v = shell
            .vertices()
            .unwrap()
            .into_iter()
            .find(|v| (v.to_vector() - corner_pt).length() < 1e-4)
            .expect("expected corner vertex");

        let base = shell
            .faces()
            .unwrap()
            .into_iter()
            .find(|f| {
                face_geom_type(f).ok() == Some(GeomType::Plane)
                    && face_center_normal(f).unwrap().0.z.abs() < 1e-4
            })
            .expect("expected base face");

        let corner = Corner::analyze(&shell, &base, corner_pt, &params).unwrap();
        assert!(!corner.wrapped);
        assert!(corner.flange_gap(&shell).unwrap() > 0.5);

        let area_before = shell.area().unwrap();
        let mut ctx = SheetOpContext::from_shell(shell, params).unwrap();
        let relieved =
            corner_relief(&mut ctx, &[corner_v], CornerReliefOptions::round(2.0)).unwrap();
        assert!(relieved.area().unwrap() < area_before - 1.0);
    }

    #[test]
    fn corner_close_extends_flange_walls_to_gap() {
        let params = test_params();
        let (shell, _) = two_adjacent_flanges();
        let area_before = shell.area().unwrap();

        // Pick the two free vertical edges nearest the (+10, +10) corner on the two walls.
        let wall_edges: Vec<Edge> = shell
            .edges()
            .unwrap()
            .into_iter()
            .filter(|e| {
                if e.geom_type().ok() != Some(GeomType::Line) {
                    return false;
                }
                let mid = edge_midpoint(e).unwrap();
                mid.z > 5.0
                    && mid.x > 8.0
                    && mid.y > 8.0
                    && neighbours(e, &shell, None).unwrap().len() == 1
            })
            .collect();
        assert_eq!(wall_edges.len(), 2, "expected 2 facing vertical wall edges");

        let mut ctx = SheetOpContext::from_shell(shell, params).unwrap();
        let closed = corner_close(&mut ctx, &wall_edges, CornerCloseOptions::new(0.5)).unwrap();
        assert!(closed.area().unwrap() > area_before);
    }
}
