//! Sheet-metal [`fold`], [`unfold`], [`refold`], and [`sheet_shells`] operations.
//!
//! Mirrors upstream `build123d/operations_sheet.py` (`bend`, `unfold`,
//! `sheet_shells`) on top of [`crate::ops::sheet::core::FoldSite`] and
//! `b123d_topology::sheet_utils::unfold`.

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Align, BendPosition, GeomType};
use b123d_core::geometry::{Axis, Location, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::sheet_utils::unfold::unfold_shell_with_options;
use b123d_topology::sheet_utils::{
    bend_allowance_deg, edge_endpoints, edge_midpoint, extract_sheet_thickness, face_center_normal,
    face_geom_type, reference_radius, sheet_face_from_solid,
};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{
    Edge, Face, FaceMap, SheetMetalParameters, Shell, Solid, UnfoldOutput, UnfoldedFace,
};

use crate::common::types::BuildSheet;
use crate::ops::sheet::core::{
    band, bend_axis, check_bend_angle, fold_face, fold_setback, neighbours, orient_face,
    outward_direction, reachable_faces, reassemble_folded_shell, resolved_bend_radius,
    revolve_edge_to_bend_face, selected_face, sew_sheet_faces, FoldSite, SheetOpContext,
};

// ---------------------------------------------------------------------------
// Option structs
// ---------------------------------------------------------------------------

/// Configuration options for [`fold`] / [`bend`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoldOptions {
    /// Signed bend angle in degrees (positive folds toward fixed face normal).
    pub angle: f64,
    /// Physical inside bend radius (`None` uses `parameters.resolved_bend_radius()`).
    pub radius: Option<f64>,
    /// Where the bend sits relative to the fold line.
    pub position: BendPosition,
}

impl FoldOptions {
    /// Construct fold options for `angle` degrees at the default bend radius.
    pub fn new(angle: f64) -> Self {
        Self {
            angle,
            radius: None,
            position: BendPosition::BendOutside,
        }
    }

    /// Set an explicit physical inside bend radius.
    pub fn with_radius(mut self, radius: f64) -> Self {
        self.radius = Some(radius);
        self
    }

    /// Set the [`BendPosition`] relative to the fold line.
    pub fn with_position(mut self, position: BendPosition) -> Self {
        self.position = position;
        self
    }

    /// Validate fold options against `parameters`, returning the resolved inside radius.
    pub fn validate(&self, parameters: &SheetMetalParameters) -> Result<f64> {
        check_bend_angle(self.angle)?;
        resolved_bend_radius(parameters, self.radius)
    }
}

impl Default for FoldOptions {
    fn default() -> Self {
        Self::new(90.0)
    }
}

/// Configuration options for [`unfold`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnfoldOptions {
    /// Placement alignment of the flat pattern within `Plane::xy()`.
    pub align: (Align, Align),
    /// Whether to enforce fold tangency across every bend seam.
    pub check_tangency: bool,
}

impl UnfoldOptions {
    /// Default unfold options (`Align::None`, tangency check enabled).
    pub fn new() -> Self {
        Self {
            align: (Align::None, Align::None),
            check_tangency: true,
        }
    }

    /// Set alignment along X and Y in `Plane::xy()`.
    pub fn with_align(mut self, align_x: Align, align_y: Align) -> Self {
        self.align = (align_x, align_y);
        self
    }

    /// Enable or disable strict tangency validation across bends.
    pub fn with_check_tangency(mut self, check: bool) -> Self {
        self.check_tangency = check;
        self
    }
}

impl Default for UnfoldOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Configuration options for [`refold`].
#[derive(Clone, Debug, PartialEq)]
pub struct RefoldOptions {
    /// Optional fraction of each bend angle to apply (`1.0` = full refold).
    pub bend_factor: f64,
    /// Optional filter of specific bend indices to refold (`None` = all bends).
    pub bend_indices: Option<Vec<usize>>,
}

impl RefoldOptions {
    /// Full refold of all bends recorded in an [`UnfoldOutput`].
    pub fn new() -> Self {
        Self {
            bend_factor: 1.0,
            bend_indices: None,
        }
    }

    /// Partially refold bends by `factor` in `(0, 1]`.
    pub fn with_bend_factor(mut self, factor: f64) -> Self {
        self.bend_factor = factor;
        self
    }

    /// Restrict refolding to specific 0-based bend face indices.
    pub fn with_bend_indices(mut self, indices: Vec<usize>) -> Self {
        self.bend_indices = Some(indices);
        self
    }

    /// Validate refold parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.bend_factor.is_finite() || self.bend_factor <= 0.0 || self.bend_factor > 1.0 {
            return Err(B123dError::invalid_argument(
                "refold bend_factor must be finite and in (0, 1]",
            ));
        }
        Ok(())
    }
}

impl Default for RefoldOptions {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Roll helpers (shared with `jog.rs`)
// ---------------------------------------------------------------------------

/// Roll flat material pieces lying in `[0, allowance]` along `across` from
/// `near` onto the cylindrical bend surface at `surface_radius`.
///
/// Returns `(bend_faces, bend_axis)`. Call [`carry_face`] to rigidly slide and
/// swing any face attached beyond the bend.
pub fn roll_faces(
    pieces: &[Face],
    near: Vector,
    across: Vector,
    normal: Vector,
    angle_deg: f64,
    surface_radius: f64,
    allowance: f64,
) -> Result<(Vec<Face>, Axis)> {
    let axis = bend_axis(near, across, normal, angle_deg, surface_radius)?;
    let spin = Axis::new(Vector::new(0.0, 0.0, 0.0), axis.direction)?;
    let inside = normal.rotate(spin, 0.5 * angle_deg);
    let tangent = axis.direction.try_normalized()?;

    let strip_pieces = band(pieces, near, across, 0.0, Some(allowance))?;
    let mut bend_faces = Vec::new();
    for strip in &strip_pieces {
        let (mut s_min, mut s_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for v in strip.vertices()? {
            let s = (v.to_vector() - near).dot(tangent);
            s_min = s_min.min(s);
            s_max = s_max.max(s);
        }
        if s_min.is_finite() && s_max.is_finite() && (s_max - s_min) > TOLERANCE {
            let sub_near = Edge::make_line(near + tangent * s_min, near + tangent * s_max)?;
            let cyl =
                revolve_edge_to_bend_face(&sub_near, across, normal, angle_deg, surface_radius)?;
            bend_faces.push(orient_face(&cyl, inside)?);
        }
    }
    Ok((bend_faces, axis))
}

/// Slide `face` back by `allowance` along `across` and rotate it through
/// `angle_deg` around `axis`.
pub fn carry_face(
    face: &Face,
    across: Vector,
    allowance: f64,
    axis: Axis,
    angle_deg: f64,
) -> Result<Face> {
    let shifted = face.as_shape().translated(-across * allowance)?;
    let rotated = shifted.rotated(axis, angle_deg)?;
    Face::try_from(rotated)
}

// ---------------------------------------------------------------------------
// Fold / bend operations
// ---------------------------------------------------------------------------

/// Fold existing sheet material along `bend_line` (shared between two coplanar
/// planar faces and selected through the face that stays fixed).
///
/// Mirrors upstream `operations_sheet.bend` / `_fold`.
pub fn fold(ctx: &mut SheetOpContext<'_>, bend_line: &Edge, options: FoldOptions) -> Result<Shell> {
    if bend_line.geom_type()? != GeomType::Line {
        return Err(B123dError::invalid_argument(
            "bend_line must be a straight Edge",
        ));
    }
    let inside_radius = options.validate(ctx.parameters())?;
    let fixed_sel = selected_face(bend_line)?;
    ctx.validate_shapes_in_sheet(&[fixed_sel.as_shape()], "the face bend_line came from")?;

    let target = ctx.target_shell().clone();
    let face = fold_face(&target, bend_line, "bend_line")?;
    let result = fold_shell(
        &target,
        &face,
        bend_line,
        options.angle,
        inside_radius,
        options.position,
        ctx.parameters(),
    )?;
    ctx.publish(result, None)
}

/// Core shell fold routine delegating topology partition and reassembly to
/// [`FoldSite`] and [`reassemble_folded_shell`].
pub fn fold_shell(
    shell: &Shell,
    face: &Face,
    bend_line: &Edge,
    angle_deg: f64,
    inside_radius: f64,
    position: BendPosition,
    parameters: &SheetMetalParameters,
) -> Result<Shell> {
    let surface_radius = reference_radius(inside_radius, parameters, angle_deg);
    let allowance = bend_allowance_deg(inside_radius, angle_deg, parameters);
    let setback = fold_setback(
        position,
        angle_deg,
        inside_radius,
        parameters.thickness,
        allowance,
    )?;
    let site = FoldSite::analyze(shell, face, bend_line, setback, allowance - setback, "bend")?;

    let mut flat = site.beyond.clone();
    flat.extend(site.rolled.clone());
    let (bend_faces, axis) = roll_faces(
        &flat,
        site.near,
        site.across,
        site.normal,
        angle_deg,
        surface_radius,
        allowance,
    )?;

    let mut moving_legs = band(&flat, site.near, site.across, allowance, None)?;
    moving_legs.extend(site.carried.clone());

    if bend_faces.is_empty() || moving_legs.is_empty() {
        return Err(B123dError::invalid_argument(format!(
            "the bend does not fit - it takes {allowance:.4} of sheet past the bend line and {setback:.4} before it"
        )));
    }

    let mut faces = site.fixed.clone();
    faces.extend(bend_faces);
    for leg in &moving_legs {
        faces.push(carry_face(leg, site.across, allowance, axis, angle_deg)?);
    }

    reassemble_folded_shell(shell, face, &site, faces, |other| {
        carry_face(other, site.across, allowance, axis, angle_deg)
    })
}

/// Builder-mode wrapper for [`fold`] targeting an active [`BuildSheet`].
pub fn fold_in(builder: &mut BuildSheet, bend_line: &Edge, options: FoldOptions) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    fold(&mut ctx, bend_line, options)
}

/// Algebra-mode wrapper for [`fold`], resolving the owning shell from
/// `bend_line`'s selected face.
pub fn fold_algebra(
    bend_line: &Edge,
    options: FoldOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    let sel = selected_face(bend_line)?;
    let shell = sel
        .as_shape()
        .topo_parent()
        .and_then(|p| Shell::try_from(p.clone()).ok())
        .ok_or_else(|| {
            B123dError::invalid_argument(
                "bend_line's face must belong to a sheet Shell in Algebra mode",
            )
        })?;
    let mut ctx = SheetOpContext::from_shell(shell, parameters)?;
    fold(&mut ctx, bend_line, options)
}

/// Upstream-named alias for [`fold`].
#[inline]
pub fn bend(ctx: &mut SheetOpContext<'_>, bend_line: &Edge, options: FoldOptions) -> Result<Shell> {
    fold(ctx, bend_line, options)
}

// ---------------------------------------------------------------------------
// Unfold & refold operations
// ---------------------------------------------------------------------------

/// Develop the active sheet in `ctx` onto `Plane::xy()`, applying optional
/// in-plane alignment while keeping every bend line registered to the pattern.
///
/// Mirrors upstream `operations_sheet.unfold`.
pub fn unfold(ctx: &SheetOpContext<'_>, options: UnfoldOptions) -> Result<UnfoldOutput> {
    unfold_shell_aligned(ctx.target_shell(), *ctx.parameters(), options)
}

/// Develop a standalone [`Shell`] onto `Plane::xy()` with alignment options.
pub fn unfold_shell_aligned(
    shell: &Shell,
    parameters: SheetMetalParameters,
    options: UnfoldOptions,
) -> Result<UnfoldOutput> {
    if shell.is_empty() || shell.faces()?.is_empty() {
        return Err(B123dError::invalid_argument(
            "Can't unfold an empty sheet Shell",
        ));
    }
    parameters.validate()?;
    let output = if shell.faces()?.len() == 1 {
        SheetOpContext::from_shell(shell.clone(), parameters)?.unfold()?
    } else {
        unfold_shell_with_options(shell, Some(parameters), options.check_tangency)?
    };

    let offset_vec = if options.align == (Align::None, Align::None) {
        Vector::ZERO
    } else {
        let bb = output.flat.bounding_box(false, 0.0)?;
        bb.to_align_offset(options.align)
    };

    if offset_vec.length() <= TOLERANCE {
        return Ok(output);
    }

    let loc = Location::from_position(offset_vec);
    let moved_flat = Shell::try_from(output.flat.as_shape().moved(loc)?)?;
    let mut aligned_map = FaceMap::new();
    for (&key, record) in output.face_map.iter() {
        let moved_line = match &record.bend_line {
            Some(line) => Some(Edge::try_from(line.as_shape().moved(loc)?)?),
            None => None,
        };
        aligned_map.insert_key(
            key,
            UnfoldedFace {
                sheet_face: record.sheet_face.clone(),
                is_bend: record.is_bend,
                angle: record.angle,
                inside_radius: record.inside_radius,
                neutral_radius: record.neutral_radius,
                bend_line: moved_line,
                up: record.up,
            },
        );
    }

    Ok(UnfoldOutput::new(moved_flat, aligned_map))
}

/// Builder-mode wrapper for [`unfold`].
pub fn unfold_in(builder: &BuildSheet, options: UnfoldOptions) -> Result<UnfoldOutput> {
    unfold_shell_aligned(&builder.sheet_local, builder.sheet_parameters, options)
}

/// Reconstruct a folded 3D [`Shell`] from an [`UnfoldOutput`] flat pattern by
/// re-rolling each developed bend face along its recorded `bend_line` back to
/// its 3D angle and radius.
///
/// For flat patterns with no bend faces, returns a copy of `unfolded.flat`.
pub fn refold(
    unfolded: &UnfoldOutput,
    parameters: SheetMetalParameters,
    options: RefoldOptions,
) -> Result<Shell> {
    parameters.validate()?;
    options.validate()?;
    let flat_faces = unfolded.flat.faces()?;
    if flat_faces.is_empty() {
        return Err(B123dError::invalid_argument(
            "refold requires a non-empty flat pattern Shell",
        ));
    }

    // Compute BFS tree depths in the flat pattern starting from the largest
    // non-bend flat face so we fold deepest (leaf) bends first. Folding leaves
    // first keeps every remaining bend strip and its parent flat stationary in
    // the XY plane (`flat_normal = +Z`) until its own turn.
    let flat_vec = flat_faces.into_vec();
    let root_idx = flat_vec
        .iter()
        .enumerate()
        .filter(|(_, f)| unfolded.face_map.get(f).map(|m| !m.is_bend).unwrap_or(true))
        .max_by(|(_, a), (_, b)| a.area().unwrap_or(0.0).total_cmp(&b.area().unwrap_or(0.0)))
        .map(|(i, _)| i)
        .unwrap_or(0);

    let mut depth: Vec<Option<usize>> = vec![None; flat_vec.len()];
    let mut parent: Vec<Option<usize>> = vec![None; flat_vec.len()];
    let mut queue = std::collections::VecDeque::new();
    depth[root_idx] = Some(0);
    queue.push_back(root_idx);
    while let Some(u) = queue.pop_front() {
        let d = depth[u].unwrap_or(0);
        for edge in flat_vec[u].edges()? {
            for nb in neighbours(&edge, &unfolded.flat, None)? {
                if let Some(v) = flat_vec.iter().position(|f| f.is_same(&nb)) {
                    if depth[v].is_none() {
                        depth[v] = Some(d + 1);
                        parent[v] = Some(u);
                        queue.push_back(v);
                    }
                }
            }
        }
    }

    // Collect bend strips paired with their original index, BFS depth, parent
    // face center, and recorded fold metadata.
    let mut bends: Vec<(usize, usize, Option<Vector>, Face, UnfoldedFace)> = Vec::new();
    let mut bend_ord = 0usize;
    for (fi, f) in flat_vec.iter().enumerate() {
        if let Some(meta) = unfolded.face_map.get(f) {
            if meta.is_bend {
                let p_center = parent[fi]
                    .and_then(|pi| face_center_normal(&flat_vec[pi]).ok())
                    .map(|(c, _)| c);
                bends.push((
                    bend_ord,
                    depth[fi].unwrap_or(0),
                    p_center,
                    f.clone(),
                    meta.clone(),
                ));
                bend_ord += 1;
            }
        }
    }

    if bends.is_empty() {
        return sew_sheet_faces(&flat_vec);
    }

    // Sort deepest (leaf) bends first; tie-break by original order.
    bends.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Build working shell from the flat pattern faces, folding leaf bends first.
    let mut current_faces = flat_vec;
    for (idx, _d, parent_center, bend_face, meta) in &bends {
        if let Some(ref filter) = options.bend_indices {
            if !filter.contains(idx) {
                continue;
            }
        }
        let bend_line = meta.bend_line.as_ref().ok_or_else(|| {
            B123dError::invalid_argument("refold bend metadata is missing bend_line")
        })?;
        let (l0, l1) = edge_endpoints(bend_line)?;
        let line_dir = (l1 - l0).try_normalized()?;
        let signed_angle = (if meta.up { 1.0 } else { -1.0 }) * meta.angle * options.bend_factor;
        let surf_radius = reference_radius(meta.inside_radius, &parameters, signed_angle);

        // Locate the current flat face matching this bend strip (by center).
        let (bend_center, _) = face_center_normal(bend_face)?;
        let current_shell = sew_sheet_faces(&current_faces)?;
        let Some(strip) = current_shell.faces()?.into_iter().find(|cf| {
            face_center_normal(cf)
                .map(|(c, _)| (c - bend_center).length() <= TOLERANCE * 10.0)
                .unwrap_or(false)
        }) else {
            continue;
        };

        // Match `strip` to its two adjacent faces topologically along straight
        // edges parallel to `bend_line` (handles strips that unfolded upside-
        // down / folded back over their parent face in XY).
        let mut adj_pairs: Vec<(Face, Edge)> = Vec::new();
        for edge in strip.edges()? {
            if edge.geom_type()? != GeomType::Line {
                continue;
            }
            let (e0, e1) = edge_endpoints(&edge)?;
            let edir = (e1 - e0).try_normalized()?;
            if edir.cross(line_dir).length() > TOLERANCE {
                continue;
            }
            for neighbor in neighbours(&edge, &current_shell, None)? {
                if neighbor.is_same(&strip) {
                    continue;
                }
                if adj_pairs.iter().any(|(f, _)| f.is_same(&neighbor)) {
                    continue;
                }
                adj_pairs.push((neighbor, edge.clone()));
            }
        }
        if adj_pairs.len() != 2 {
            return Err(B123dError::unfold_failure(format!(
                "refold expected 2 neighbors across bend strip, found {}",
                adj_pairs.len()
            )));
        }

        // Keep the root-side (parent) neighbor stationary so remaining bends
        // stay untouched in the XY plane; fall back to larger area if detached.
        let swap_to_parent = if let Some(pc) = parent_center {
            let d0 = face_center_normal(&adj_pairs[0].0)
                .map(|(c, _)| (c - *pc).length())
                .unwrap_or(f64::INFINITY);
            let d1 = face_center_normal(&adj_pairs[1].0)
                .map(|(c, _)| (c - *pc).length())
                .unwrap_or(f64::INFINITY);
            d1 < d0
        } else {
            adj_pairs[1].0.area().unwrap_or(0.0) > adj_pairs[0].0.area().unwrap_or(0.0)
        };
        if swap_to_parent {
            adj_pairs.swap(0, 1);
        }
        let (stay_face, near_edge) = adj_pairs.remove(0);
        let (swing_seed, far_edge) = adj_pairs.remove(0);

        let swinging = reachable_faces(&current_shell, &[swing_seed], &strip)?;
        let staying: Vec<Face> = current_shell
            .faces()?
            .into_iter()
            .filter(|f| !f.is_same(&strip) && !swinging.iter().any(|s| s.is_same(f)))
            .collect();

        // `meta.up` is defined relative to `+Z` of the flat pattern (not the
        // flipped strip normal). Shift `swinging` so `far_edge` lands directly
        // on `near_edge`, then roll both `cyl` and `swinging` about `axis`.
        let (outward, _) = outward_direction(&near_edge, &stay_face)?;
        let flat_normal = Vector::Z;
        let near_mid = edge_midpoint(&near_edge)?;
        let far_mid = edge_midpoint(&far_edge)?;
        let delta = near_mid - far_mid;

        let axis = bend_axis(near_mid, outward, flat_normal, signed_angle, surf_radius)?;
        let spin = Axis::new(Vector::new(0.0, 0.0, 0.0), axis.direction)?;
        let inside = flat_normal.rotate(spin, 0.5 * signed_angle);
        let cyl = orient_face(
            &revolve_edge_to_bend_face(
                &near_edge,
                outward,
                flat_normal,
                signed_angle,
                surf_radius,
            )?,
            inside,
        )?;

        let mut next = staying;
        next.push(cyl);
        for other in &swinging {
            let shifted = other.as_shape().translated(delta)?;
            let rotated = shifted.rotated(axis, signed_angle)?;
            next.push(Face::try_from(rotated)?);
        }
        current_faces = next;
    }

    sew_sheet_faces(&current_faces)
}

// ---------------------------------------------------------------------------
// Solid decomposition (`sheet_shells`)
// ---------------------------------------------------------------------------

/// Decompose a constant-thickness sheet-metal [`Solid`] into its two opposing
/// reference surface shells (larger area first) and the sheet thickness.
///
/// Mirrors upstream `operations_sheet.sheet_shells`, delegating thickness
/// extraction and dominant skin discovery to `b123d_topology::sheet_utils`.
pub fn sheet_shells(
    solid: &Solid,
    thickness: Option<f64>,
    tolerance: f64,
) -> Result<(Shell, Shell, f64)> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(B123dError::invalid_argument("tolerance must be positive"));
    }
    let t = match thickness {
        Some(v) if !v.is_finite() || v <= 0.0 => {
            return Err(B123dError::invalid_argument("thickness must be positive"));
        }
        Some(v) => v,
        None => extract_sheet_thickness(solid.as_shape())?,
    };

    let first_faces = sheet_face_from_solid(solid, Some(t))?;
    if first_faces.is_empty() {
        return Err(B123dError::invalid_geometry(
            "no sheet surface faces found in solid",
        ));
    }
    let first_shell = sew_sheet_faces(&first_faces)?;

    // Gather opposing sheet faces not belonging to the first skin and not
    // classified as narrow thickness edge walls.
    let all_faces = solid.as_shape().faces();
    let mut second_faces = Vec::new();
    for face in all_faces.iter() {
        if first_faces.iter().any(|f| f.is_same(face)) {
            continue;
        }
        let g = face_geom_type(face)?;
        if !matches!(g, GeomType::Plane | GeomType::Cylinder) {
            continue;
        }
        if matches!(
            b123d_topology::sheet_utils::classify_sheet_face(face, Some(t))?,
            b123d_topology::sheet_utils::SheetFaceKind::ThicknessEdge
        ) {
            continue;
        }
        second_faces.push(face.clone());
    }

    if second_faces.is_empty() {
        return Err(B123dError::invalid_geometry(
            "could not locate opposing sheet surface in solid",
        ));
    }
    let second_shell = sew_sheet_faces(&second_faces)?;

    let area1 = first_shell.area().unwrap_or(0.0);
    let area2 = second_shell.area().unwrap_or(0.0);
    if area1 >= area2 {
        Ok((first_shell, second_shell, t))
    } else {
        Ok((second_shell, first_shell, t))
    }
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

    fn split_blank() -> (Shell, Edge) {
        let left = Face::make_rect(10.0, 10.0, &Plane::xy()).unwrap();
        let right = Face::try_from(
            Face::make_rect(15.0, 10.0, &Plane::xy())
                .unwrap()
                .as_shape()
                .translated(Vector::new(12.5, 0.0, 0.0))
                .unwrap(),
        )
        .unwrap();
        let shell = sew_sheet_faces(&[left, right]).unwrap();
        // Select the shared fold line through the left face so left stays put.
        let left_face = shell
            .faces()
            .unwrap()
            .into_iter()
            .find(|f| face_center_normal(f).unwrap().0.x < 5.0)
            .expect("left face");
        let fold_edge = left_face
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| (edge_midpoint(e).unwrap().x - 5.0).abs() < 1e-4)
            .expect("shared fold edge");
        let mut with_path = fold_edge.clone();
        with_path.topo_path.push(left_face.as_shape().clone());
        (shell, with_path)
    }

    #[test]
    fn fold_unfold_and_align_roundtrip() {
        let params = test_params();
        let (blank, fold_edge) = split_blank();
        let mut ctx = SheetOpContext::from_shell(blank, params).unwrap();

        let folded = fold(&mut ctx, &fold_edge, FoldOptions::new(90.0)).unwrap();
        assert_eq!(folded.faces().unwrap().len(), 3);

        let unfolded = unfold(
            &ctx,
            UnfoldOptions::new().with_align(Align::Min, Align::Min),
        )
        .unwrap();
        assert_eq!(unfolded.flat.faces().unwrap().len(), 3);
        let bb = unfolded.flat.bounding_box(false, 0.0).unwrap();
        assert!(bb.xmin.abs() < 1e-3);
        assert!(bb.ymin.abs() < 1e-3);
    }

    #[test]
    fn refold_reconstructs_3d_l_bracket() {
        let params = test_params();
        let base = Face::make_rect(20.0, 10.0, &Plane::xy()).unwrap();
        let shell = sew_sheet_faces(&[base]).unwrap();
        let mut ctx = SheetOpContext::from_shell(shell, params).unwrap();
        let edge = ctx
            .target_shell()
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| (edge_midpoint(e).unwrap().x - 10.0).abs() < 1e-4)
            .unwrap();
        let _ = edge_flange(&mut ctx, &[edge], EdgeFlangeOptions::new(12.0)).unwrap();

        let unfolded = unfold(&ctx, UnfoldOptions::default()).unwrap();
        let refolded = refold(&unfolded, params, RefoldOptions::default()).unwrap();
        assert_eq!(refolded.faces().unwrap().len(), 3);
        let cyls = refolded
            .faces()
            .unwrap()
            .iter()
            .filter(|f| face_geom_type(f).ok() == Some(GeomType::Cylinder))
            .count();
        assert_eq!(cyls, 1);
    }

    #[test]
    fn sheet_shells_extracts_both_skins_of_box() {
        let plate = Solid::make_box(20.0, 10.0, 1.5).unwrap();
        let (outer, inner, t) = sheet_shells(&plate, Some(1.5), 1e-4).unwrap();
        assert!((t - 1.5).abs() < 1e-6);
        assert!(outer.area().unwrap() > 199.0);
        assert!(inner.area().unwrap() > 199.0);
    }
}
