//! 2D constrained arc and constrained line builder objects, matching upstream
//! `build123d.ConstrainedArcs` and `build123d.ConstrainedLines`.
//!
//! All geometric constraint solving is delegated directly to
//! [`b123d_topology::constrained_lines::solver`] on arbitrary right-handed
//! [`Plane`] working frames.
//!
//! Implements [`BuilderObject`] for [`crate::BuildLine`] (via the generic
//! `B: Builder` impl gated by [`LINE_APPLIES_TO`]).

use std::fmt;
use std::sync::Arc;

use b123d_core::enums::{Mode, Sagitta, Tangency};
use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::constrained_lines::solver::{
    filter_arc_solutions_by_tangency, filter_line_solutions_by_tangency, solve_arc_constraint,
    solve_line_constraint,
};
use b123d_topology::constrained_lines::{
    ArcConstraint, ConstrainedCircleSolution, ConstrainedLineSolution, ConstraintTarget,
    LineConstraint, QualifiedTarget, SolverOptions,
};
use b123d_topology::{Curve, Edge, ShapeList};

use crate::common::builder::{Builder, BuilderObject};
use crate::common::types::{BuilderTag, LINE_APPLIES_TO};

/// User-supplied selector picking one or more [`Edge`]s from the solver output.
pub type EdgeSelector = Arc<dyn Fn(&ShapeList<Edge>) -> Result<Vec<Edge>> + Send + Sync>;

// ---------------------------------------------------------------------------
// ConstrainedArcs
// ---------------------------------------------------------------------------

/// Planar circular arc(s) or full circle(s) defined by 2D tangency, point-
/// incidence, radius, and center-locus constraints.
///
/// Mirrors upstream `build123d.objects_curve.ConstrainedArcs`.
#[derive(Clone)]
pub struct ConstrainedArcs {
    constraint: ArcConstraint,
    options: SolverOptions,
    tangency_filters: Vec<Tangency>,
    selector: Option<EdgeSelector>,
    mode: Mode,
}

impl fmt::Debug for ConstrainedArcs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConstrainedArcs")
            .field("constraint", &self.constraint)
            .field("options", &self.options)
            .field("tangency_filters", &self.tangency_filters)
            .field("has_selector", &self.selector.is_some())
            .field("mode", &self.mode)
            .finish()
    }
}

impl ConstrainedArcs {
    /// Construct from a pre-built [`ArcConstraint`].
    pub fn from_constraint(constraint: ArcConstraint) -> Self {
        Self {
            constraint,
            options: SolverOptions::default(),
            tangency_filters: Vec::new(),
            selector: None,
            mode: Mode::Add,
        }
    }

    /// Circular arc(s) of fixed `radius` tangent to two targets
    /// (`Geom2dGcc_Circ2d2TanRad`).
    pub fn two_tangents_radius(
        first: impl Into<QualifiedTarget>,
        second: impl Into<QualifiedTarget>,
        radius: f64,
    ) -> Self {
        Self::from_constraint(ArcConstraint::TwoTangentsRadius {
            first: first.into(),
            second: second.into(),
            radius,
            sagitta: Sagitta::Short,
            arc_ends: (0, 1),
        })
    }

    /// Circular arc(s) tangent to two targets whose center lies on `center_on`
    /// (`Geom2dGcc_Circ2d2TanOn`).
    pub fn two_tangents_center_on(
        first: impl Into<QualifiedTarget>,
        second: impl Into<QualifiedTarget>,
        center_on: impl Into<ConstraintTarget>,
    ) -> Self {
        Self::from_constraint(ArcConstraint::TwoTangentsCenterOn {
            first: first.into(),
            second: second.into(),
            center_on: center_on.into(),
            sagitta: Sagitta::Short,
            arc_ends: (0, 1),
        })
    }

    /// Circular arc(s) tangent to three targets (`Geom2dGcc_Circ2d3Tan`).
    pub fn three_tangents(
        first: impl Into<QualifiedTarget>,
        second: impl Into<QualifiedTarget>,
        third: impl Into<QualifiedTarget>,
    ) -> Self {
        Self::from_constraint(ArcConstraint::ThreeTangents {
            first: first.into(),
            second: second.into(),
            third: third.into(),
            sagitta: Sagitta::Short,
            arc_ends: (0, 1),
        })
    }

    /// Full circle(s) with fixed `center` tangent to `tangent`
    /// (`Geom2dGcc_Circ2dTanCen`).
    pub fn tangent_center(tangent: impl Into<QualifiedTarget>, center: impl VectorLike) -> Self {
        Self::from_constraint(ArcConstraint::TangentCenter {
            tangent: tangent.into(),
            center: center.to_vector(),
        })
    }

    /// Full circle(s) of fixed `radius` tangent to `tangent` with center lying
    /// on `center_on` (`Geom2dGcc_Circ2dTanOnRad`).
    pub fn tangent_center_on_radius(
        tangent: impl Into<QualifiedTarget>,
        center_on: impl Into<ConstraintTarget>,
        radius: f64,
    ) -> Self {
        Self::from_constraint(ArcConstraint::TangentCenterOnRadius {
            tangent: tangent.into(),
            center_on: center_on.into(),
            radius,
        })
    }

    /// Set the [`Sagitta`] arc selection (`Short`, `Long`, or `Both`).
    pub fn with_sagitta(mut self, sagitta: Sagitta) -> Self {
        match &mut self.constraint {
            ArcConstraint::TwoTangentsRadius { sagitta: s, .. }
            | ArcConstraint::TwoTangentsCenterOn { sagitta: s, .. }
            | ArcConstraint::ThreeTangents { sagitta: s, .. } => {
                *s = sagitta;
            }
            ArcConstraint::TangentCenter { .. } | ArcConstraint::TangentCenterOnRadius { .. } => {}
        }
        self
    }

    /// Choose which pair of tangency contacts defines the trimmed arc endpoints.
    pub fn with_arc_ends(mut self, start_idx: usize, end_idx: usize) -> Self {
        match &mut self.constraint {
            ArcConstraint::TwoTangentsRadius { arc_ends, .. }
            | ArcConstraint::TwoTangentsCenterOn { arc_ends, .. }
            | ArcConstraint::ThreeTangents { arc_ends, .. } => {
                *arc_ends = (start_idx, end_idx);
            }
            ArcConstraint::TangentCenter { .. } | ArcConstraint::TangentCenterOnRadius { .. } => {}
        }
        self
    }

    /// Set the working [`Plane`] in which the 2D constraint solver runs.
    #[inline]
    pub fn with_plane(mut self, plane: Plane) -> Self {
        self.options = self.options.with_plane(plane);
        self
    }

    /// Replace full [`SolverOptions`].
    #[inline]
    pub fn with_options(mut self, options: SolverOptions) -> Self {
        self.options = options;
        self
    }

    /// Filter solver solutions to those matching positional [`Tangency`] qualifiers.
    #[inline]
    pub fn with_tangency_filters(mut self, filters: Vec<Tangency>) -> Self {
        self.tangency_filters = filters;
        self
    }

    /// Attach a custom selector returning one or more [`Edge`]s.
    pub fn with_selector(
        mut self,
        selector: impl Fn(&ShapeList<Edge>) -> Result<Vec<Edge>> + Send + Sync + 'static,
    ) -> Self {
        self.selector = Some(Arc::new(selector));
        self
    }

    /// Attach a selector picking a single [`Edge`].
    pub fn with_single_selector(
        mut self,
        selector: impl Fn(&ShapeList<Edge>) -> Result<Edge> + Send + Sync + 'static,
    ) -> Self {
        self.selector = Some(Arc::new(move |edges| Ok(vec![selector(edges)?])));
        self
    }

    /// Convenience selector choosing the single solution whose geometry is
    /// closest to `reference`.
    pub fn with_closest_to(self, reference: impl VectorLike) -> Self {
        let ref_pt = reference.to_vector();
        self.with_single_selector(move |edges| closest_edge(edges, ref_pt))
    }

    /// Set the combination [`Mode`] when inserted into a [`crate::BuildLine`].
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Solve the constraint and return rich [`ConstrainedCircleSolution`] metadata.
    pub fn build_solutions(&self) -> Result<Vec<ConstrainedCircleSolution>> {
        let all = solve_arc_constraint(&self.constraint, self.options)?;
        Ok(filter_arc_solutions_by_tangency(
            &all,
            &self.tangency_filters,
        ))
    }

    /// Solve the constraint, apply the selector (if any), and return the
    /// selected [`Edge`]s.
    pub fn build_edges(&self) -> Result<ShapeList<Edge>> {
        let solutions = self.build_solutions()?;
        if solutions.is_empty() {
            return Err(B123dError::invalid_geometry(
                "ConstrainedArcs found no matching solutions",
            ));
        }
        let edges: ShapeList<Edge> = solutions.into_iter().map(|s| s.edge).collect();
        apply_selector(edges, self.selector.as_ref(), "ConstrainedArcs")
    }
}

impl<B: Builder> BuilderObject<B> for ConstrainedArcs {
    type Built = Curve;

    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "ConstrainedArcs"
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }

    fn build_local(&self) -> Result<Curve> {
        let selected = self.build_edges()?;
        Curve::from_shapes(selected.into_vec())
    }
}

// ---------------------------------------------------------------------------
// ConstrainedLines
// ---------------------------------------------------------------------------

/// Planar line(s) defined by 2D tangency, point-incidence, or orientation
/// constraints.
///
/// Mirrors upstream `build123d.objects_curve.ConstrainedLines`.
#[derive(Clone)]
pub struct ConstrainedLines {
    constraint: LineConstraint,
    options: SolverOptions,
    tangency_filters: Vec<Tangency>,
    selector: Option<EdgeSelector>,
    mode: Mode,
}

impl fmt::Debug for ConstrainedLines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConstrainedLines")
            .field("constraint", &self.constraint)
            .field("options", &self.options)
            .field("tangency_filters", &self.tangency_filters)
            .field("has_selector", &self.selector.is_some())
            .field("mode", &self.mode)
            .finish()
    }
}

impl ConstrainedLines {
    /// Construct from a pre-built [`LineConstraint`].
    pub fn from_constraint(constraint: LineConstraint) -> Self {
        Self {
            constraint,
            options: SolverOptions::default(),
            tangency_filters: Vec::new(),
            selector: None,
            mode: Mode::Add,
        }
    }

    /// Line(s) tangent to two targets (curve + curve, or curve + point)
    /// (`Geom2dGcc_Lin2d2Tan`).
    pub fn two_tangents(
        first: impl Into<QualifiedTarget>,
        second: impl Into<QualifiedTarget>,
    ) -> Self {
        Self::from_constraint(LineConstraint::TwoTangents {
            first: first.into(),
            second: second.into(),
        })
    }

    /// Line(s) tangent to `tangent` and passing through `point`.
    pub fn tangent_point(tangent: impl Into<QualifiedTarget>, point: impl VectorLike) -> Self {
        Self::two_tangents(tangent, QualifiedTarget::point(point))
    }

    /// Line(s) tangent to `tangent` forming `angle_deg` degrees CCW from
    /// `reference` in the working plane (matching upstream `angle` parameter).
    pub fn tangent_angle_deg(
        tangent: impl Into<QualifiedTarget>,
        reference: b123d_core::geometry::Axis,
        angle_deg: f64,
    ) -> Self {
        Self::tangent_angle_rad(tangent, reference, angle_deg.to_radians())
    }

    /// Line(s) tangent to `tangent` forming `angle_rad` radians CCW from
    /// `reference` in the working plane.
    pub fn tangent_angle_rad(
        tangent: impl Into<QualifiedTarget>,
        reference: b123d_core::geometry::Axis,
        angle_rad: f64,
    ) -> Self {
        Self::from_constraint(LineConstraint::TangentAngle {
            tangent: tangent.into(),
            reference,
            angle_rad,
        })
    }

    /// Line(s) tangent to `tangent` oriented along `direction` (projected into
    /// the working plane) and trimmed against `reference`.
    pub fn tangent_direction(
        tangent: impl Into<QualifiedTarget>,
        reference: b123d_core::geometry::Axis,
        direction: impl VectorLike,
    ) -> Self {
        Self::from_constraint(LineConstraint::TangentDirection {
            tangent: tangent.into(),
            reference,
            direction: direction.to_vector(),
        })
    }

    /// Set the working [`Plane`] in which the 2D constraint solver runs.
    #[inline]
    pub fn with_plane(mut self, plane: Plane) -> Self {
        self.options = self.options.with_plane(plane);
        self
    }

    /// Replace full [`SolverOptions`].
    #[inline]
    pub fn with_options(mut self, options: SolverOptions) -> Self {
        self.options = options;
        self
    }

    /// Filter solver solutions to those matching positional [`Tangency`] qualifiers.
    #[inline]
    pub fn with_tangency_filters(mut self, filters: Vec<Tangency>) -> Self {
        self.tangency_filters = filters;
        self
    }

    /// Attach a custom selector returning one or more [`Edge`]s.
    pub fn with_selector(
        mut self,
        selector: impl Fn(&ShapeList<Edge>) -> Result<Vec<Edge>> + Send + Sync + 'static,
    ) -> Self {
        self.selector = Some(Arc::new(selector));
        self
    }

    /// Attach a selector picking a single [`Edge`].
    pub fn with_single_selector(
        mut self,
        selector: impl Fn(&ShapeList<Edge>) -> Result<Edge> + Send + Sync + 'static,
    ) -> Self {
        self.selector = Some(Arc::new(move |edges| Ok(vec![selector(edges)?])));
        self
    }

    /// Convenience selector choosing the single line closest to `reference`.
    pub fn with_closest_to(self, reference: impl VectorLike) -> Self {
        let ref_pt = reference.to_vector();
        self.with_single_selector(move |edges| closest_edge(edges, ref_pt))
    }

    /// Set the combination [`Mode`] when inserted into a [`crate::BuildLine`].
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Solve the constraint and return rich [`ConstrainedLineSolution`] metadata.
    pub fn build_solutions(&self) -> Result<Vec<ConstrainedLineSolution>> {
        let all = solve_line_constraint(&self.constraint, self.options)?;
        Ok(filter_line_solutions_by_tangency(
            &all,
            &self.tangency_filters,
        ))
    }

    /// Solve the constraint, apply the selector (if any), and return the
    /// selected [`Edge`]s.
    pub fn build_edges(&self) -> Result<ShapeList<Edge>> {
        let solutions = self.build_solutions()?;
        if solutions.is_empty() {
            return Err(B123dError::invalid_geometry(
                "ConstrainedLines found no matching solutions",
            ));
        }
        let edges: ShapeList<Edge> = solutions.into_iter().map(|s| s.edge).collect();
        apply_selector(edges, self.selector.as_ref(), "ConstrainedLines")
    }
}

impl<B: Builder> BuilderObject<B> for ConstrainedLines {
    type Built = Curve;

    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "ConstrainedLines"
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }

    fn build_local(&self) -> Result<Curve> {
        let selected = self.build_edges()?;
        Curve::from_shapes(selected.into_vec())
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn apply_selector(
    edges: ShapeList<Edge>,
    selector: Option<&EdgeSelector>,
    owner: &'static str,
) -> Result<ShapeList<Edge>> {
    match selector {
        None => Ok(edges),
        Some(sel) => {
            let chosen = sel(&edges)?;
            if chosen.is_empty() {
                return Err(B123dError::invalid_argument(format!(
                    "{owner}: selector must return at least one Edge"
                )));
            }
            Ok(ShapeList::from(chosen))
        }
    }
}

fn closest_edge(edges: &ShapeList<Edge>, reference: Vector) -> Result<Edge> {
    use b123d_topology::one_d::Mixin1D;

    edges
        .iter()
        .filter_map(|e| e.distance_to_point(reference).ok().map(|d| (e, d)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(e, _)| e.clone())
        .ok_or_else(|| B123dError::invalid_geometry("no candidate edge available for selection"))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::types::BuildLine;
    use b123d_core::enums::Select;
    use b123d_core::geometry::Axis;
    use b123d_topology::one_d::Mixin1D;

    #[test]
    fn constrained_lines_two_circles_and_tangent_point() {
        let c1 = Edge::make_circle(
            4.0,
            Plane::xy().shift_origin((-5.0, 0.0, 0.0)).unwrap(),
            0.0,
            360.0,
        )
        .unwrap();
        let c2 = Edge::make_circle(
            3.0,
            Plane::xy().shift_origin((5.0, 0.0, 0.0)).unwrap(),
            0.0,
            360.0,
        )
        .unwrap();

        let cl = ConstrainedLines::two_tangents(c1.clone(), c2);
        let curve = <ConstrainedLines as BuilderObject<BuildLine>>::build_local(&cl).unwrap();
        assert!(curve.edges().len() >= 2);

        let cl_sel = cl.with_closest_to((0.0, 5.0, 0.0));
        let selected =
            <ConstrainedLines as BuilderObject<BuildLine>>::build_local(&cl_sel).unwrap();
        assert_eq!(selected.edges().len(), 1);

        let tp = ConstrainedLines::tangent_point(c1, (0.0, 6.0, 0.0))
            .build_edges()
            .unwrap();
        assert_eq!(tp.len(), 2);
    }

    #[test]
    fn constrained_lines_tangent_angle_and_build_line_integration() {
        let c = Edge::make_circle(
            2.0,
            Plane::xy().shift_origin((0.0, 0.0, 0.0)).unwrap(),
            0.0,
            360.0,
        )
        .unwrap();
        let angled =
            ConstrainedLines::tangent_angle_deg(c, Axis::Y, 30.0).with_closest_to((2.0, 0.0, 0.0));

        let mut line = BuildLine::new();
        let curve = line.add_object(&angled).unwrap();
        assert_eq!(curve.edges().len(), 1);
        assert_eq!(line.edges(Select::All).unwrap().len(), 1);
    }

    #[test]
    fn constrained_arcs_radius_center_and_three_tangents() {
        let c1 = Edge::make_circle(
            4.0,
            Plane::xy().shift_origin((-5.0, 0.0, 0.0)).unwrap(),
            0.0,
            360.0,
        )
        .unwrap();
        let c2 = Edge::make_circle(
            3.0,
            Plane::xy().shift_origin((5.0, 0.0, 0.0)).unwrap(),
            0.0,
            360.0,
        )
        .unwrap();

        let arcs = ConstrainedArcs::two_tangents_radius(c1, c2, 10.0)
            .with_sagitta(Sagitta::Short)
            .build_edges()
            .unwrap();
        assert!(!arcs.is_empty());
        for e in arcs.iter() {
            assert!((e.radius().unwrap() - 10.0).abs() < 1e-4);
        }

        // Fixed center tangent to Y axis: circle centered at (-2, 1) has radius 2.
        let circ = ConstrainedArcs::tangent_center(Axis::Y, (-2.0, 1.0, 0.0))
            .build_solutions()
            .unwrap();
        assert_eq!(circ.len(), 1);
        assert!((circ[0].radius - 2.0).abs() < 1e-6);

        // Empty selector rejected.
        let empty_sel = ConstrainedArcs::tangent_center(Axis::Y, (-2.0, 1.0, 0.0))
            .with_selector(|_| Ok(Vec::new()));
        let err = <ConstrainedArcs as BuilderObject<BuildLine>>::build_local(&empty_sel);
        assert!(err.is_err());

        let mut line = BuildLine::new();
        let placed = line
            .add_object(&ConstrainedArcs::tangent_center(Axis::Y, (-2.0, 1.0, 0.0)))
            .unwrap();
        assert_eq!(placed.edges().len(), 1);
        assert_eq!(line.edges(Select::All).unwrap().len(), 1);
    }

    #[test]
    fn constrained_arcs_center_on_and_tangent_center_on_radius() {
        let l1 = Edge::make_line((0.0, 0.0, 0.0), (5.0, -2.0, 0.0)).unwrap();
        let l2 = Edge::make_line((4.0, -2.0, 0.0), (4.0, 2.0, 0.0)).unwrap();
        let locus = Axis::new((3.0, 0.0, 0.0), (0.0, 1.0, 0.0)).unwrap();

        let sols = ConstrainedArcs::two_tangents_center_on(l1.clone(), l2, locus)
            .with_sagitta(Sagitta::Both)
            .build_solutions()
            .unwrap();
        assert!(!sols.is_empty());

        let l_vert = Edge::make_line((3.0, -2.0, 0.0), (3.0, 2.0, 0.0)).unwrap();
        let circs = ConstrainedArcs::tangent_center_on_radius(l1, l_vert, 1.0)
            .build_solutions()
            .unwrap();
        assert!(!circs.is_empty());
        assert!((circs[0].radius - 1.0).abs() < 1e-6);
    }
}
