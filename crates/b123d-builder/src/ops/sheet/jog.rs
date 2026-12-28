//! Sheet-metal [`jog`] operation and [`JogProfile`] bend-zone step solver.
//!
//! Mirrors upstream `build123d/operations_sheet.py` (`jog`, `_JogProfile`,
//! `_jog_profile`, `_jog_faces`, `_jog_fold`).

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::{BendPosition, GeomType};
use b123d_core::geometry::{Axis, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::sheet_utils::{bend_allowance_deg, edge_endpoints, reference_radius};
use b123d_topology::{Edge, Face, Shape, SheetMetalParameters, Shell};

use crate::common::types::BuildSheet;
use crate::ops::sheet::core::{
    band, compute_bend_zones, extrude_edge_to_face, fold_face, fold_setback, neighbours,
    orient_face, reassemble_folded_shell, resolved_bend_radius, validate_gap_pair, FoldSite,
    SheetOpContext,
};
use crate::ops::sheet::fold::{carry_face, roll_faces};

// ---------------------------------------------------------------------------
// `JogProfile`: bend-zone step geometry
// ---------------------------------------------------------------------------

/// A jog's stations along the flat blank, measured from the first bend's near
/// tangent line.
///
/// Mirrors upstream `operations_sheet._JogProfile`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JogProfile {
    /// First bend's signed angle in degrees (the second bend uses `-angle_deg`).
    pub angle_deg: f64,
    /// Reference-surface radius of the first bend.
    pub surface_1: f64,
    /// Reference-surface radius of the second bend.
    pub surface_2: f64,
    /// Flat blank consumed by the first bend.
    pub allowance_1: f64,
    /// Flat blank consumed by the second bend.
    pub allowance_2: f64,
    /// Flat inclined run between the two bends.
    pub run: f64,
    /// Signed offset between the two parallel reference surfaces.
    pub rise: f64,
}

impl JogProfile {
    /// Solve a jog profile from the signed `offset`, climb `angle_deg` in
    /// `(0, 180)`, inside bend `radius`, and `parameters`.
    pub fn new(
        offset: f64,
        angle_deg: f64,
        radius: f64,
        parameters: &SheetMetalParameters,
    ) -> Result<Self> {
        if !offset.is_finite() || offset == 0.0 {
            return Err(B123dError::invalid_argument(
                "offset must be non-zero - its sign says which way to step",
            ));
        }
        if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 180.0 {
            return Err(B123dError::invalid_argument(
                "angle must be in (0, 180) degrees - the sign of offset gives the direction",
            ));
        }
        parameters.validate()?;
        let signed = if offset > 0.0 { angle_deg } else { -angle_deg };
        let surface_1 = reference_radius(radius, parameters, signed);
        let surface_2 = reference_radius(radius, parameters, -signed);
        let turn = angle_deg * DEG2RAD;
        let climbed = (surface_1 + surface_2) * (1.0 - turn.cos());
        let run = (offset.abs() - climbed) / turn.sin();
        if run <= TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "offset must exceed {climbed:.4}, the step the two bends make on their own at this radius and angle"
            )));
        }
        Ok(Self {
            angle_deg: signed,
            surface_1,
            surface_2,
            allowance_1: bend_allowance_deg(radius, signed, parameters),
            allowance_2: bend_allowance_deg(radius, -signed, parameters),
            run,
            rise: offset,
        })
    }

    /// Return `(run_start, bend_2_start, jog_end)` stations along the flat blank.
    #[inline]
    pub fn stations(&self) -> (f64, f64, f64) {
        let run_start = self.allowance_1;
        let bend_2_start = run_start + self.run;
        (run_start, bend_2_start, bend_2_start + self.allowance_2)
    }

    /// Total flat blank length consumed by the jog (`allowance_1 + run + allowance_2`).
    #[inline]
    pub fn consumed(&self) -> f64 {
        self.stations().2
    }

    /// Horizontal reach of the formed jog along the starting flat's direction.
    #[inline]
    pub fn reach(&self) -> f64 {
        let turn = self.angle_deg.abs() * DEG2RAD;
        (self.surface_1 + self.surface_2) * turn.sin() + self.run * turn.cos()
    }

    /// Rigid displacement applied to material beyond the second bend.
    #[inline]
    pub fn shift(&self, across: Vector, normal: Vector) -> Vector {
        across * (self.reach() - self.consumed()) + normal * self.rise
    }
}

// ---------------------------------------------------------------------------
// Option struct
// ---------------------------------------------------------------------------

/// Configuration options for [`jog`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JogOptions {
    /// Signed step offset between the two parallel reference flats.
    pub offset: f64,
    /// Climb angle in `(0, 180)` degrees (`90.0` for a square step).
    pub angle: f64,
    /// Flat length beyond the second bend (required for free-edge jogs).
    pub length: Option<f64>,
    /// Physical inside bend radius (`None` uses `parameters.resolved_bend_radius()`).
    pub radius: Option<f64>,
    /// Start/end trims for free-edge jogs.
    pub gaps: (f64, f64),
    /// Where the first bend sits relative to the edge/fold line.
    pub position: BendPosition,
}

impl JogOptions {
    /// Create a square 90° jog with signed `offset`.
    pub fn new(offset: f64) -> Self {
        Self {
            offset,
            angle: 90.0,
            length: None,
            radius: None,
            gaps: (0.0, 0.0),
            position: BendPosition::BendOutside,
        }
    }

    /// Set the climb angle in `(0, 180)` degrees.
    pub fn with_angle(mut self, angle: f64) -> Self {
        self.angle = angle;
        self
    }

    /// Set the trailing flat length for a free-edge stepped flange jog.
    pub fn with_length(mut self, length: f64) -> Self {
        self.length = Some(length);
        self
    }

    /// Set an explicit physical inside bend radius.
    pub fn with_radius(mut self, radius: f64) -> Self {
        self.radius = Some(radius);
        self
    }

    /// Apply uniform gaps at both ends of a free-edge jog.
    pub fn with_gap(mut self, gap: f64) -> Self {
        self.gaps = (gap, gap);
        self
    }

    /// Set `(start_gap, end_gap)` trims for a free-edge jog.
    pub fn with_gaps(mut self, start: f64, end: f64) -> Self {
        self.gaps = (start, end);
        self
    }

    /// Set the [`BendPosition`] for the first bend.
    pub fn with_position(mut self, position: BendPosition) -> Self {
        self.position = position;
        self
    }

    /// Validate options and solve `(profile, first_bend_setback)`.
    pub fn validate(&self, parameters: &SheetMetalParameters) -> Result<(JogProfile, f64)> {
        validate_gap_pair(self.gaps)?;
        let radius = resolved_bend_radius(parameters, self.radius)?;
        let profile = JogProfile::new(self.offset, self.angle, radius, parameters)?;
        let setback = fold_setback(
            self.position,
            profile.angle_deg,
            radius,
            parameters.thickness,
            profile.allowance_1,
        )?;
        Ok((profile, setback))
    }
}

// ---------------------------------------------------------------------------
// Jog geometry builders
// ---------------------------------------------------------------------------

/// Fold flat pieces through a two-bend jog: bend 1, inclined run, bend 2 back,
/// and the shifted onward flat.
///
/// Mirrors upstream `_jog_faces`.
pub fn jog_faces(
    flat: &[Face],
    near: Vector,
    across: Vector,
    normal: Vector,
    profile: &JogProfile,
    carried: &[Face],
) -> Result<(Vec<Face>, Vector)> {
    let (start_2, start_3, end) = profile.stations();
    let spin_dir = across.cross(normal).try_normalized()?;
    let spin = Axis::new(Vector::new(0.0, 0.0, 0.0), spin_dir)?;
    let climb = across.rotate(spin, profile.angle_deg);
    let normal_1 = normal.rotate(spin, profile.angle_deg);
    let shift = profile.shift(across, normal);

    // First bend and inclined run
    let (bend_1, axis_1) = roll_faces(
        flat,
        near,
        across,
        normal,
        profile.angle_deg,
        profile.surface_1,
        profile.allowance_1,
    )?;

    let run_flat = band(flat, near, across, start_2, Some(start_3))?;
    let mut run = Vec::with_capacity(run_flat.len());
    for piece in &run_flat {
        run.push(orient_face(
            &carry_face(
                piece,
                across,
                profile.allowance_1,
                axis_1,
                profile.angle_deg,
            )?,
            normal_1,
        )?);
    }

    // Second bend (rolling back by -angle_deg from the end of the run)
    let foot = axis_1.position + (near - axis_1.position).rotate(spin, profile.angle_deg);
    let near_2 = foot + climb * profile.run;
    let after_run_flat = band(flat, near, across, start_3, None)?;
    let mut inclined_after_run = Vec::with_capacity(after_run_flat.len());
    for piece in &after_run_flat {
        inclined_after_run.push(carry_face(
            piece,
            across,
            profile.allowance_1,
            axis_1,
            profile.angle_deg,
        )?);
    }
    let (bend_2, _) = roll_faces(
        &inclined_after_run,
        near_2,
        climb,
        normal_1,
        -profile.angle_deg,
        profile.surface_2,
        profile.allowance_2,
    )?;

    // Shifted onward flats (plus carried pieces unaffected by banding)
    let mut onward = Vec::new();
    for piece in band(flat, near, across, end, None)? {
        let moved = Face::try_from(piece.as_shape().translated(shift)?)?;
        onward.push(orient_face(&moved, normal)?);
    }
    for piece in carried {
        onward.push(Face::try_from(piece.as_shape().translated(shift)?)?);
    }

    if bend_1.is_empty() || run.is_empty() || bend_2.is_empty() || onward.is_empty() {
        return Err(B123dError::invalid_argument(format!(
            "the jog does not fit - it takes {:.4} of sheet past its line and more beyond",
            profile.consumed()
        )));
    }

    let mut out = Vec::with_capacity(bend_1.len() + run.len() + bend_2.len() + onward.len());
    out.extend(bend_1);
    out.extend(run);
    out.extend(bend_2);
    out.extend(onward);
    Ok((out, shift))
}

/// Step a sheet sideways along a fold line or extend a stepped flange off free
/// boundary edges inside an active [`SheetOpContext`].
///
/// Mirrors upstream `operations_sheet.jog`.
pub fn jog(ctx: &mut SheetOpContext<'_>, edges: &[Edge], options: JogOptions) -> Result<Shell> {
    if edges.is_empty() {
        return Err(B123dError::invalid_argument(
            "jog requires at least one edge",
        ));
    }
    for edge in edges {
        if edge.geom_type()? != GeomType::Line {
            return Err(B123dError::invalid_argument("jog edges must be straight"));
        }
    }
    let (profile, setback) = options.validate(ctx.parameters())?;
    let target = ctx.target_shell().clone();
    let beside: Vec<usize> = edges
        .iter()
        .map(|e| neighbours(e, &target, None).map(|n| n.len()))
        .collect::<Result<Vec<_>>>()?;

    if beside.iter().all(|&c| c == 1) {
        let edge_refs: Vec<&Shape> = edges.iter().map(ShapeInput::as_shape).collect();
        ctx.validate_shapes_in_sheet(&edge_refs, "the selected edges")?;
        let length = options.length.ok_or_else(|| {
            B123dError::invalid_argument("a jog off a free edge needs a positive length")
        })?;
        if !length.is_finite() || length <= 0.0 {
            return Err(B123dError::invalid_argument(
                "a jog off a free edge needs a positive length",
            ));
        }

        let zones_res = compute_bend_zones(&target, edges, options.gaps, setback)?;
        let mut additions = zones_res.rebuilt;
        let replaced = zones_res.replaced;
        for (zone, taken) in &zones_res.zoned {
            let beyond_len = profile.consumed() - setback + length;
            let beyond = orient_face(
                &extrude_edge_to_face(&zone.edge, zone.outward * beyond_len)?,
                zone.normal,
            )?;
            let mut flat = taken.clone();
            flat.push(beyond);
            let (near_pt, _) = edge_endpoints(&zone.near)?;
            let (folded, _) = jog_faces(&flat, near_pt, zone.outward, zone.normal, &profile, &[])?;
            additions.extend(folded);
        }
        return ctx.apply_faces(additions, &replaced);
    }

    if beside != vec![2] {
        return Err(B123dError::invalid_argument(
            "jog takes either free edges or a single fold line shared by two faces",
        ));
    }
    if options.length.is_some() {
        return Err(B123dError::invalid_argument(
            "length applies to a jog off a free edge, not a fold line",
        ));
    }
    if options.gaps.0 != 0.0 || options.gaps.1 != 0.0 {
        return Err(B123dError::invalid_argument(
            "gaps apply to a jog off a free edge, not a fold line",
        ));
    }

    let face = fold_face(&target, &edges[0], "the fold line")?;
    let site = FoldSite::analyze(
        &target,
        &face,
        &edges[0],
        setback,
        profile.consumed() - setback,
        "jog",
    )?;
    let mut flat = site.beyond.clone();
    flat.extend(site.rolled.clone());
    let (folded, shift) = jog_faces(
        &flat,
        site.near,
        site.across,
        site.normal,
        &profile,
        &site.carried,
    )?;
    let mut faces = site.fixed.clone();
    faces.extend(folded);
    let result = reassemble_folded_shell(&target, &face, &site, faces, |other| {
        Face::try_from(other.as_shape().translated(shift)?)
    })?;
    ctx.publish(result, None)
}

/// Builder-mode wrapper for [`jog`] targeting an active [`BuildSheet`].
pub fn jog_in(builder: &mut BuildSheet, edges: &[Edge], options: JogOptions) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    jog(&mut ctx, edges, options)
}

/// Algebra-mode wrapper for [`jog`], resolving the owning shell from `edges`.
pub fn jog_algebra(
    edges: &[Edge],
    options: JogOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_edges_algebra(edges, parameters)?;
    jog(&mut ctx, edges, options)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::SheetSurface;
    use b123d_core::geometry::Plane;
    use b123d_topology::sheet_utils::{edge_midpoint, face_geom_type};

    use crate::ops::sheet::core::sew_sheet_faces;

    fn test_params() -> SheetMetalParameters {
        SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap()
    }

    #[test]
    fn jog_profile_step_geometry() {
        let params = test_params();
        let profile = JogProfile::new(10.0, 90.0, 2.0, &params).unwrap();
        // Inside surface: s1 = 2.0, s2 = 3.0 -> climbed = 5.0 -> run = 5.0
        assert!((profile.surface_1 - 2.0).abs() < 1e-12);
        assert!((profile.surface_2 - 3.0).abs() < 1e-12);
        assert!((profile.run - 5.0).abs() < 1e-12);
        assert!((profile.reach() - 5.0).abs() < 1e-12);
        assert!(profile.consumed() > profile.reach());

        // Offset too small for the two bends must fail
        assert!(JogProfile::new(4.0, 90.0, 2.0, &params).is_err());
        assert!(JogProfile::new(0.0, 90.0, 2.0, &params).is_err());
        assert!(JogProfile::new(10.0, 180.0, 2.0, &params).is_err());
    }

    #[test]
    fn free_edge_jog_produces_five_face_stepped_flange() {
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
            .expect("expected +X edge");

        let jogged = jog(&mut ctx, &[edge], JogOptions::new(10.0).with_length(8.0)).unwrap();
        // Base + bend1 + run + bend2 + onward = 5 faces
        assert_eq!(jogged.faces().unwrap().len(), 5);
        let cyl_count = jogged
            .faces()
            .unwrap()
            .iter()
            .filter(|f| face_geom_type(f).ok() == Some(GeomType::Cylinder))
            .count();
        assert_eq!(cyl_count, 2);

        let bb = jogged.bounding_box(false, 0.0).unwrap();
        assert!(
            (bb.zmax - 10.0).abs() < 1e-2,
            "expected zmax ~10.0 got {}",
            bb.zmax
        );
    }
}
