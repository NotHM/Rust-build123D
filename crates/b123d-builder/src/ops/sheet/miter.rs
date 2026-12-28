//! Sheet-metal miter and corner-fill operations: [`miter_flange`],
//! [`corner_fill`], [`MiterCut`], and [`FillSide`].
//!
//! Mirrors upstream `build123d/operations_sheet.py` (`miter`, `_MiterCut`,
//! `corner_fill`, `_FillSide`).

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::GeomType;
use b123d_core::geometry::Vector;
use b123d_core::{B123dError, Result};
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::sheet_utils::{
    cylinder_info, edge_endpoints, edge_midpoint, face_center_normal, face_geom_type,
    neutral_radius_from_reference,
};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{Edge, Face, Shape, SheetMetalParameters, Shell, Vertex, Wire};

use crate::common::types::BuildSheet;
use crate::ops::sheet::core::{
    extrude_edge_to_face, fold_pieces, neighbours, orient_face, planar_pieces, sew_sheet_faces,
    SheetOpContext,
};

// ---------------------------------------------------------------------------
// Data structures (`MiterCut`, `FillSide`, option structs)
// ---------------------------------------------------------------------------

/// One flange rim miter cut: its cut line endpoints and rim travel distance.
///
/// Mirrors upstream `operations_sheet._MiterCut`.
#[derive(Clone, Debug)]
pub struct MiterCut {
    /// Free rim edge being trimmed or extended.
    pub rim: Edge,
    /// Selected corner vertex on `rim`.
    pub vertex: Vertex,
    /// Opposite endpoint vertex on `rim`.
    pub far_vertex: Vertex,
    /// Bend-side anchor point of the cut (stationary unless `through_bend`).
    pub anchor: Vector,
    /// New position of the rim corner vertex.
    pub moved: Vector,
    /// Unit vector pointing along `rim` away from `vertex`.
    pub inward: Vector,
}

impl MiterCut {
    /// Unit direction vector along the cut from the bend toward the rim.
    pub fn direction(&self) -> Result<Vector> {
        (self.moved - self.anchor).try_normalized()
    }

    /// Distance eaten along the rim (negative when the miter extends the rim).
    #[inline]
    pub fn travel(&self) -> f64 {
        (self.moved - self.vertex.to_vector()).dot(self.inward)
    }
}

/// One side of an open corner to fill: faces running from the selected top
/// flat down through alternating bends and flats to the flange bend off the
/// shared base face.
///
/// Mirrors upstream `operations_sheet._FillSide`.
#[derive(Clone, Debug)]
pub struct FillSide {
    /// Alternating `[flat, bend, flat, bend, ..., flange, flange_bend]` faces.
    pub faces: Vec<Face>,
    /// Free corner-facing end edge of each face.
    pub ends: Vec<Edge>,
    /// Shared fold line edge between each adjacent face pair.
    pub folds: Vec<Edge>,
    /// Unit direction along the fold lines pointing outward toward the corner.
    pub out: Vector,
}

/// Configuration options for [`miter_flange`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MiterOptions {
    /// Signed miter angle in degrees, strictly between `-90` and `90`.
    /// Positive trims the rim inward; negative extends it outward.
    pub angle_deg: f64,
    /// Carry the cut through the cylindrical bend to the fold line.
    pub through_bend: bool,
}

impl MiterOptions {
    /// Create miter options for `angle_deg` stopping at the bend tangent.
    pub fn new(angle_deg: f64) -> Self {
        Self {
            angle_deg,
            through_bend: false,
        }
    }

    /// Extend the miter cut through the bend to the fold line.
    pub fn with_through_bend(mut self, through_bend: bool) -> Self {
        self.through_bend = through_bend;
        self
    }

    /// Validate miter angle bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.angle_deg.is_finite() || self.angle_deg <= -90.0 || self.angle_deg >= 90.0 {
            return Err(B123dError::invalid_argument(
                "angle must be strictly between -90 and 90 degrees",
            ));
        }
        Ok(())
    }
}

impl Default for MiterOptions {
    fn default() -> Self {
        Self::new(45.0)
    }
}

/// Configuration options for [`corner_fill`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CornerFillOptions {
    /// Clearance left between the two filled sides (`None` preserves the
    /// existing gap between the underlying flanges).
    pub gap: Option<f64>,
}

impl CornerFillOptions {
    /// Create corner-fill options with explicit positive `gap`.
    pub fn new(gap: f64) -> Self {
        Self { gap: Some(gap) }
    }

    /// Validate optional `gap`.
    pub fn validate(&self) -> Result<()> {
        if let Some(g) = self.gap {
            if !g.is_finite() || g <= 0.0 {
                return Err(B123dError::invalid_argument(
                    "gap must be positive - sides that touch are sewn together and cannot be unfolded",
                ));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal geometry helpers
// ---------------------------------------------------------------------------

fn contains_vertex(edge: &Edge, vertex: &Vertex) -> bool {
    edge.vertices().iter().any(|c| c.is_same(vertex))
}

fn other_vertex(edge: &Edge, vertex: &Vertex) -> Result<Vertex> {
    edge.vertices()
        .into_iter()
        .find(|c| !c.is_same(vertex))
        .ok_or_else(|| B123dError::invalid_argument("edge does not contain an opposite vertex"))
}

/// Compute the intersection point of two coplanar lines `(o1, d1)` and `(o2, d2)`.
pub fn lines_meet(
    origin: Vector,
    heading: Vector,
    other: Vector,
    other_heading: Vector,
) -> Result<Vector> {
    let cross = heading.cross(other_heading);
    let denom = cross.length_squared();
    if denom <= TOLERANCE * TOLERANCE {
        return Err(B123dError::invalid_argument(
            "the miter/fill lines run parallel and do not meet",
        ));
    }
    let t = (other - origin).cross(other_heading).dot(cross) / denom;
    Ok(origin + heading * t)
}

/// Find `(flange_face, rim_edge, bend_edge, side_edge)` uniquely identified by
/// a free flange-rim vertex.
///
/// Mirrors upstream `_miter_support`.
fn miter_support(vertex: &Vertex, target: &Shell) -> Result<(Face, Edge, Edge, Edge)> {
    let mut candidates = Vec::new();
    for face in target.faces()? {
        if face_geom_type(&face)? != GeomType::Plane {
            continue;
        }
        if !face.vertices()?.iter().any(|v| v.is_same(vertex)) {
            continue;
        }

        let mut bend_edges = Vec::new();
        for edge in face.edges()? {
            if edge.geom_type()? != GeomType::Line {
                continue;
            }
            let adj = neighbours(&edge, target, None)?;
            if adj.len() == 2
                && adj.iter().any(|f| {
                    !f.is_same(&face) && face_geom_type(f).ok() == Some(GeomType::Cylinder)
                })
            {
                bend_edges.push(edge);
            }
        }

        for bend_edge in bend_edges {
            let (bs, be) = edge_endpoints(&bend_edge)?;
            let bend_dir = (be - bs).try_normalized()?;
            for rim_edge in face.edges()? {
                if rim_edge.geom_type()? != GeomType::Line {
                    continue;
                }
                if !contains_vertex(&rim_edge, vertex) {
                    continue;
                }
                if neighbours(&rim_edge, target, None)?.len() != 1 {
                    continue;
                }
                let (rs, re) = edge_endpoints(&rim_edge)?;
                let rim_dir = (re - rs).try_normalized()?;
                if (bend_dir.dot(rim_dir).abs() - 1.0).abs() > TOLERANCE {
                    continue;
                }
                for side_edge in face.edges()? {
                    if side_edge.geom_type()? != GeomType::Line
                        || side_edge.is_same(&rim_edge)
                        || !contains_vertex(&side_edge, vertex)
                    {
                        continue;
                    }
                    let opp = other_vertex(&side_edge, vertex)?;
                    if bend_edge.vertices().iter().any(|bv| bv.is_same(&opp)) {
                        candidates.push((
                            face.clone(),
                            rim_edge.clone(),
                            bend_edge.clone(),
                            side_edge,
                        ));
                    }
                }
            }
        }
    }

    if candidates.len() != 1 {
        return Err(B123dError::invalid_argument(
            "Each miter vertex must identify exactly one free flange rim endpoint",
        ));
    }
    Ok(candidates.into_iter().next().expect("checked len == 1"))
}

/// Resolve crossing or over-traveling miters on a single flange face.
///
/// Mirrors upstream `_meet_crossing_miters`.
fn meet_crossing_miters(
    face: &Face,
    cuts: &[MiterCut],
    replacements: &mut Vec<(Vertex, Vector)>,
) -> Result<()> {
    let set_moved = |reps: &mut Vec<(Vertex, Vector)>, v: &Vertex, pt: Vector| {
        if let Some((_, existing)) = reps.iter_mut().find(|(k, _)| k.is_same(v)) {
            *existing = pt;
        } else {
            reps.push((v.clone(), pt));
        }
    };

    let mut paired = vec![false; cuts.len()];
    for (idx, first) in cuts.iter().enumerate() {
        if paired[idx] {
            continue;
        }
        let partner_idx = ((idx + 1)..cuts.len()).find(|&j| cuts[j].rim.is_same(&first.rim));
        if let Some(j) = partner_idx {
            paired[j] = true;
            let partner = &cuts[j];
            let rim_len = first.rim.length()?;
            if first.travel() + partner.travel() <= rim_len + TOLERANCE {
                continue;
            }
            let meeting = lines_meet(
                first.anchor,
                first.direction()?,
                partner.anchor,
                partner.direction()?,
            )?;
            set_moved(replacements, &first.vertex, meeting);
            set_moved(replacements, &partner.vertex, meeting);
        } else if first.travel() > first.rim.length()? + TOLERANCE {
            let far_side = face
                .edges()?
                .into_iter()
                .find(|e| !e.is_same(&first.rim) && contains_vertex(e, &first.far_vertex))
                .ok_or_else(|| {
                    B123dError::invalid_argument("lone over-traveling miter has no far side edge")
                })?;
            let (fs, fe) = edge_endpoints(&far_side)?;
            let fdir = (fe - fs).try_normalized()?;
            let meeting = lines_meet(first.anchor, first.direction()?, fs, fdir)?;
            set_moved(replacements, &first.vertex, meeting);
            set_moved(replacements, &first.far_vertex, meeting);
        }
    }
    Ok(())
}

/// Rebuild a planar flange face with moved corner vertices, preserving interior
/// holes and untouched edges.
///
/// Mirrors upstream `_remodel_flange`.
fn remodel_flange(face: &Face, moved: &[(Vertex, Vector)]) -> Result<Face> {
    let lookup = |pt: Vector| -> Vector {
        moved
            .iter()
            .find(|(v, _)| (v.to_vector() - pt).length() < TOLERANCE)
            .map(|(_, new_pt)| *new_pt)
            .unwrap_or(pt)
    };

    let mut edges = Vec::new();
    for edge in face.outer_wire()?.ordered_edges()? {
        let (start, end) = edge_endpoints(&edge)?;
        let new_start = lookup(start);
        let new_end = lookup(end);
        if (new_start - start).length() < TOLERANCE && (new_end - end).length() < TOLERANCE {
            edges.push(edge);
        } else if (new_end - new_start).length() > TOLERANCE {
            edges.push(Edge::make_line(new_start, new_end)?);
        }
    }
    let outer = Wire::make_wire_sequenced(&edges, true)?;
    let inner = face.inner_wires()?.into_vec();
    Face::make_from_wires(&outer, &inner)
        .map_err(|_| B123dError::invalid_argument("the miter cuts across a hole in the flange"))
}

/// Compute the developed bend allowance width of the cylindrical bend adjacent
/// to `fold`.
fn bend_beyond(
    shell: &Shell,
    fold: &Edge,
    parameters: &SheetMetalParameters,
) -> Result<(Face, f64)> {
    let bends = neighbours(fold, shell, Some(GeomType::Cylinder))?;
    if bends.len() != 1 {
        return Err(B123dError::invalid_argument(format!(
            "miter through_bend needs the flange to meet a single bend along its base, found {}",
            bends.len()
        )));
    }
    let cylinder = bends.into_iter().next().expect("len == 1");
    let info = cylinder_info(&cylinder)?;
    let neutral =
        neutral_radius_from_reference(info.source_radius, parameters, info.positive_bend)?;
    Ok((cylinder, info.axial_span() * neutral / info.source_radius))
}

// ---------------------------------------------------------------------------
// Public `miter_flange` operation
// ---------------------------------------------------------------------------

/// Angle the sides of planar flanges at the selected free flange-rim `vertices`.
///
/// Mirrors upstream `operations_sheet.miter`.
pub fn miter_flange(
    ctx: &mut SheetOpContext<'_>,
    vertices: &[Vertex],
    options: MiterOptions,
) -> Result<Shell> {
    if vertices.is_empty() {
        return Err(B123dError::invalid_argument(
            "miter requires at least one vertex",
        ));
    }
    options.validate()?;
    let v_refs: Vec<&Shape> = vertices.iter().map(ShapeInput::as_shape).collect();
    ctx.validate_shapes_in_sheet(&v_refs, "miter vertices")?;

    let target = ctx.target_shell().clone();
    let parameters = *ctx.parameters();
    let slope = (options.angle_deg * DEG2RAD).tan();

    // Group selections per flange face.
    type MiterSelection = (Edge, Edge, Edge, Vertex);
    let mut by_face: Vec<(Face, Vec<MiterSelection>)> = Vec::new();
    for vertex in vertices {
        let (face, rim, fold, side) = miter_support(vertex, &target)?;
        if let Some((_, group)) = by_face.iter_mut().find(|(known, _)| known.is_same(&face)) {
            group.push((rim, fold, side, vertex.clone()));
        } else {
            by_face.push((face, vec![(rim, fold, side, vertex.clone())]));
        }
    }

    let mut replacements: Vec<(Face, Face)> = Vec::new();
    for (face, items) in by_face {
        let mut moved: Vec<(Vertex, Vector)> = Vec::new();
        let mut cuts = Vec::with_capacity(items.len());

        for (rim, fold, side, vertex) in items {
            let other_rim = other_vertex(&rim, &vertex)?;
            let bend_vertex = other_vertex(&side, &vertex)?;
            let v_pos = vertex.to_vector();
            let b_pos = bend_vertex.to_vector();
            let inward = (other_rim.to_vector() - v_pos).try_normalized()?;
            let rim_proj = v_pos + inward * (b_pos - v_pos).dot(inward);
            let flange_len = (b_pos - rim_proj).length();

            let mut anchor = b_pos;
            let mut reach = 0.0;
            if options.through_bend {
                let (_, allowance) = bend_beyond(&target, &fold, &parameters)?;
                reach = allowance * slope;
                anchor += inward * reach;
                moved.push((bend_vertex, anchor));
            }
            let new_pos = rim_proj + inward * (flange_len * slope + reach);
            moved.push((vertex.clone(), new_pos));
            cuts.push(MiterCut {
                rim,
                vertex,
                far_vertex: other_rim,
                anchor,
                moved: new_pos,
                inward,
            });
        }

        meet_crossing_miters(&face, &cuts, &mut moved)?;
        let desired = face_center_normal(&face)?.1;
        let remodelled = orient_face(&remodel_flange(&face, &moved)?, desired)?;
        replacements.push((face, remodelled));
    }

    let mut next_faces = Vec::new();
    for face in target.faces()? {
        if let Some((_, rep)) = replacements.iter().find(|(old, _)| old.is_same(&face)) {
            next_faces.push(rep.clone());
        } else {
            next_faces.push(face);
        }
    }
    let result = sew_sheet_faces(&next_faces)?;
    ctx.publish(result, None)
}

/// Builder-mode wrapper for [`miter_flange`] targeting an active [`BuildSheet`].
pub fn miter_flange_in(
    builder: &mut BuildSheet,
    vertices: &[Vertex],
    options: MiterOptions,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    miter_flange(&mut ctx, vertices, options)
}

/// Algebra-mode wrapper for [`miter_flange`].
pub fn miter_flange_algebra(
    vertices: &[Vertex],
    options: MiterOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    if vertices.is_empty() {
        return Err(B123dError::invalid_argument(
            "miter requires at least one vertex",
        ));
    }
    let shell = vertices[0]
        .as_shape()
        .topo_parent()
        .and_then(|p| Shell::try_from(p.clone()).ok())
        .ok_or_else(|| {
            B123dError::invalid_argument("miter vertices must belong to a sheet Shell")
        })?;
    let mut ctx = SheetOpContext::from_shell(shell, parameters)?;
    miter_flange(&mut ctx, vertices, options)
}

/// Upstream-named alias for [`miter_flange`].
#[inline]
pub fn miter(
    ctx: &mut SheetOpContext<'_>,
    vertices: &[Vertex],
    options: MiterOptions,
) -> Result<Shell> {
    miter_flange(ctx, vertices, options)
}

// ---------------------------------------------------------------------------
// `corner_fill` via `FillSide` (mirrors upstream `operations_sheet.corner_fill`)
// ---------------------------------------------------------------------------

/// Enumerate alternating `[flat, bend, flat, ...]` chains descending from a
/// free planar edge.
fn fill_runs(shell: &Shell, edge: &Edge) -> Result<Vec<Vec<Face>>> {
    let beside = neighbours(edge, shell, None)?;
    if beside.len() != 1 || face_geom_type(&beside[0])? != GeomType::Plane {
        return Err(B123dError::invalid_argument(
            "corner_fill edges must be free edges of flats",
        ));
    }
    let start_face = beside.into_iter().next().expect("len == 1");
    let mut runs = Vec::new();
    for fold in start_face.edges()? {
        if fold.geom_type()? != GeomType::Line {
            continue;
        }
        let (fs, fe) = edge_endpoints(&fold)?;
        let along = (fe - fs).try_normalized()?;
        let mut run = vec![start_face.clone()];
        let mut onward = neighbours(&fold, shell, Some(GeomType::Cylinder))?;
        while let Some(next_face) = onward.into_iter().next() {
            let next_kind = face_geom_type(&next_face)?;
            run.push(next_face.clone());
            let mut found_next = Vec::new();
            for line in next_face.edges()? {
                if line.geom_type()? != GeomType::Line {
                    continue;
                }
                let (ls, le) = edge_endpoints(&line)?;
                let ldir = (le - ls).try_normalized()?;
                if ldir.cross(along).length() >= TOLERANCE {
                    continue;
                }
                for cand in neighbours(&line, shell, None)? {
                    if face_geom_type(&cand)? != next_kind
                        && !run.iter().any(|seen| seen.is_same(&cand))
                    {
                        found_next.push(cand);
                    }
                }
            }
            onward = found_next;
        }
        if run.len() > 1 {
            runs.push(run);
        }
    }
    Ok(runs)
}

/// Pair two free edges into facing [`FillSide`] chains descending to a common
/// base face.
fn fill_corner(
    shell: &Shell,
    first: (&Edge, &[Vec<Face>]),
    second: (&Edge, &[Vec<Face>]),
) -> Result<Option<(FillSide, FillSide)>> {
    for run in first.1 {
        for other_run in second.1 {
            let shared = run
                .iter()
                .zip(other_run.iter())
                .position(|(a, b)| a.is_same(b));
            let Some(shared_idx) = shared else {
                continue;
            };
            if shared_idx < 4 {
                continue;
            }
            let mut sides = Vec::with_capacity(2);
            for (edge, chain) in [
                (first.0, &run[..shared_idx]),
                (second.0, &other_run[..shared_idx]),
            ] {
                let mut folds = Vec::with_capacity(chain.len().saturating_sub(1));
                for pair in chain.windows(2) {
                    let shared_edge = pair[0].edges()?.into_iter().find(|line| {
                        line.geom_type().ok() == Some(GeomType::Line)
                            && pair[1]
                                .edges()
                                .ok()
                                .is_some_and(|es| es.iter().any(|o| o.is_same(line)))
                    });
                    if let Some(se) = shared_edge {
                        folds.push(se);
                    }
                }
                if folds.len() != chain.len() - 1 {
                    continue;
                }
                let (fs, fe) = edge_endpoints(&folds[0])?;
                let along = (fe - fs).try_normalized()?;
                if edge.geom_type()? == GeomType::Line {
                    let (es, ee) = edge_endpoints(edge)?;
                    let edir = (ee - es).try_normalized()?;
                    if edir.cross(along).length() < TOLERANCE {
                        continue;
                    }
                }
                let (c0, _) = face_center_normal(&chain[0])?;
                let reach = (edge_midpoint(edge)? - c0).dot(along);
                let out = if reach > 0.0 { along } else { -along };
                let mut ends = vec![edge.clone()];
                for face in &chain[1..] {
                    let mut best: Option<(f64, Edge)> = None;
                    for cand in face.edges()? {
                        if neighbours(&cand, shell, None)?.len() != 1 {
                            continue;
                        }
                        if cand.geom_type()? == GeomType::Line {
                            let (cs, ce) = edge_endpoints(&cand)?;
                            let cdir = (ce - cs).try_normalized()?;
                            if cdir.cross(along).length() < TOLERANCE {
                                continue;
                            }
                        }
                        let proj = edge_midpoint(&cand)?.dot(out);
                        if best.as_ref().is_none_or(|(bp, _)| proj > *bp) {
                            best = Some((proj, cand));
                        }
                    }
                    if let Some((_, e)) = best {
                        ends.push(e);
                    }
                }
                if ends.len() == chain.len() {
                    sides.push(FillSide {
                        faces: chain.to_vec(),
                        ends,
                        folds,
                        out,
                    });
                }
            }
            if sides.len() == 2 {
                return Ok(Some((sides.remove(0), sides.remove(0))));
            }
        }
    }
    Ok(None)
}

/// Close open corners between pairs of free edges built up through matching
/// bend sequences off adjacent flanges of a common base face.
///
/// Mirrors upstream `operations_sheet.corner_fill`.
pub fn corner_fill(
    ctx: &mut SheetOpContext<'_>,
    edges: &[Edge],
    options: CornerFillOptions,
) -> Result<Shell> {
    if edges.is_empty() {
        return Err(B123dError::invalid_argument(
            "corner_fill requires at least one pair of edges",
        ));
    }
    options.validate()?;
    let e_refs: Vec<&Shape> = edges.iter().map(ShapeInput::as_shape).collect();
    ctx.validate_shapes_in_sheet(&e_refs, "corner_fill edges")?;

    let target = ctx.target_shell().clone();
    let runs: Vec<Vec<Vec<Face>>> = edges
        .iter()
        .map(|e| fill_runs(&target, e))
        .collect::<Result<Vec<_>>>()?;

    let mut corners = Vec::new();
    let mut paired = vec![0usize; edges.len()];
    for i in 0..edges.len() {
        for j in (i + 1)..edges.len() {
            if let Some(pair) = fill_corner(&target, (&edges[i], &runs[i]), (&edges[j], &runs[j]))?
            {
                corners.push(pair);
                paired[i] += 1;
                paired[j] += 1;
            }
        }
    }
    if paired.iter().any(|&c| c != 1) {
        return Err(B123dError::invalid_argument(
            "each corner_fill edge must face exactly one other across an open corner",
        ));
    }

    let reach = target.bounding_box(false, 0.0)?.diagonal().max(10.0);
    let mut replaced: Vec<Face> = Vec::new();
    let mut additions: Vec<Face> = Vec::new();

    for (first, second) in corners {
        let gap = match options.gap {
            Some(g) => g,
            None => {
                let w0 = &first.ends[first.ends.len() - 2];
                let w1 = &second.ends[second.ends.len() - 2];
                w0.as_shape().distance_to(w1.as_shape())?
            }
        };
        let count = first.faces.len() - 2;
        for level in (0..count).step_by(2) {
            let f0 = &first.faces[level];
            let f1 = &second.faces[level];
            let (_, n0) = face_center_normal(f0)?;
            let (_, n1) = face_center_normal(f1)?;
            let ridge = n0.cross(n1);
            if ridge.length() <= TOLERANCE {
                continue;
            }
            let heading = ridge.try_normalized()?;
            let (fs0, fe0) = edge_endpoints(&first.folds[level])?;
            let (fs1, fe1) = edge_endpoints(&second.folds[level])?;
            let joint = lines_meet(
                fs0,
                (fe0 - fs0).try_normalized()?,
                fs1,
                (fe1 - fs1).try_normalized()?,
            )?;
            let mut into0 = heading.cross(n0).try_normalized()?;
            if into0.dot(first.out) >= 0.0 {
                into0 = -into0;
            }
            let mut into1 = heading.cross(n1).try_normalized()?;
            if into1.dot(second.out) >= 0.0 {
                into1 = -into1;
            }
            let back = gap / (into0 - into1).length();
            for (face, end, out, n, into) in [
                (f0, &first.ends[level], first.out, n0, into0),
                (f1, &second.ends[level], second.out, n1, into1),
            ] {
                let grown = extrude_edge_to_face(end, out * reach)?;
                let fused = face.as_shape().fuse(orient_face(&grown, n)?.as_shape())?;
                let merged = planar_pieces(&fused)?;
                if merged.len() == 1 {
                    let trimmed = fold_pieces(&merged[0], joint + into * back, -into, false)?;
                    if trimmed.len() == 1 {
                        replaced.push(face.clone());
                        additions.push(orient_face(&trimmed[0], n)?);
                    }
                }
            }
        }
    }

    ctx.apply_faces(additions, &replaced)
}

/// Builder-mode wrapper for [`corner_fill`] targeting an active [`BuildSheet`].
pub fn corner_fill_in(
    builder: &mut BuildSheet,
    edges: &[Edge],
    options: CornerFillOptions,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    corner_fill(&mut ctx, edges, options)
}

/// Algebra-mode wrapper for [`corner_fill`].
pub fn corner_fill_algebra(
    edges: &[Edge],
    options: CornerFillOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_edges_algebra(edges, parameters)?;
    corner_fill(&mut ctx, edges, options)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::SheetSurface;
    use b123d_core::geometry::Plane;

    use crate::ops::sheet::flange::{edge_flange, EdgeFlangeOptions};

    fn test_params() -> SheetMetalParameters {
        SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap()
    }

    #[test]
    fn miter_validation_and_lines_meet() {
        assert!(MiterOptions::new(45.0).validate().is_ok());
        assert!(MiterOptions::new(-30.0).validate().is_ok());
        assert!(MiterOptions::new(90.0).validate().is_err());
        assert!(MiterOptions::new(-90.0).validate().is_err());
        assert!(CornerFillOptions::new(0.0).validate().is_err());

        let pt = lines_meet(
            Vector::new(0.0, 0.0, 0.0),
            Vector::X,
            Vector::new(5.0, -3.0, 0.0),
            Vector::Y,
        )
        .unwrap();
        assert!((pt.x - 5.0).abs() < 1e-9);
        assert!(pt.y.abs() < 1e-9);
        assert!(lines_meet(Vector::ZERO, Vector::X, Vector::Y, Vector::X).is_err());
    }

    #[test]
    fn miter_flange_trims_rim_corner() {
        let params = test_params();
        let base = Face::make_rect(20.0, 20.0, &Plane::xy()).unwrap();
        let shell = sew_sheet_faces(&[base]).unwrap();
        let mut ctx = SheetOpContext::from_shell(shell, params).unwrap();
        let edge = ctx
            .target_shell()
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| (edge_midpoint(e).unwrap().x - 10.0).abs() < 1e-4)
            .unwrap();
        let flanged = edge_flange(&mut ctx, &[edge], EdgeFlangeOptions::new(10.0)).unwrap();
        let area_before = flanged.area().unwrap();

        // Pick a top rim vertex (highest Z, positive Y).
        let rim_vertex = flanged
            .vertices()
            .unwrap()
            .into_iter()
            .max_by(|a, b| {
                let pa = a.to_vector();
                let pb = b.to_vector();
                (pa.z * 100.0 + pa.y)
                    .partial_cmp(&(pb.z * 100.0 + pb.y))
                    .unwrap()
            })
            .expect("expected top rim vertex");

        let mitered = miter_flange(&mut ctx, &[rim_vertex], MiterOptions::new(30.0)).unwrap();
        assert!(
            mitered.area().unwrap() < area_before - 1.0,
            "expected positive miter to trim flange area: before={area_before}, after={}",
            mitered.area().unwrap()
        );
    }
}
