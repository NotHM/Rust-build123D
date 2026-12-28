//! Factory constructors for [`Face`] covering planar primitives, wire-bounded
//! faces, Bezier/B-spline surfaces, ruled faces, Gordon curve-network surfaces,
//! and point-grid surface approximation.
//!
//! Ports the class-method factories from upstream
//! `build123d/topology/two_d.py` (`Face.make_*`).

use std::f64::consts::TAU;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::ShapeType;
use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common::OcctShape;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::{brep_builder, fillet_offset, geom, shape_clean_gordon, topo_ds};
use nalgebra::{DMatrix, DVector};

use crate::types::{Edge, Face, Shape, Wire};

use super::gordon;

/// OCCT `Precision::Confusion()` used when wrapping analytic/spline surfaces
/// into a `TopoDS_Face`.
const FACE_CONFUSION_TOL: f64 = 1e-7;

/// Maximum Bezier control-point grid dimension permitted by upstream
/// `Face.make_bezier_surface` (degree `<= 24`).
const MAX_BEZIER_CONTROL_POINTS: usize = 25;

/// Parametric tolerance for merging identical knot values into multiplicities.
const KNOT_MERGE_TOL: f64 = 1e-12;

impl Face {
    /// Create a rectangular planar [`Face`] of size `width × height` centered at
    /// `plane.origin` with local axes matching `plane`.
    pub fn make_rect(width: f64, height: f64, plane: &Plane) -> Result<Face> {
        if !width.is_finite() || width <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "rectangle width must be finite and positive, got {width}"
            )));
        }
        if !height.is_finite() || height <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "rectangle height must be finite and positive, got {height}"
            )));
        }
        let hw = 0.5 * width;
        let hh = 0.5 * height;
        Self::make_plane(plane, -hw, hw, -hh, hh)
    }

    /// Create a circular planar [`Face`] of the given `radius` centered at
    /// `plane.origin` with normal `plane.z_dir`.
    pub fn make_circle(radius: f64, plane: &Plane) -> Result<Face> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "circle radius must be finite and positive, got {radius}"
            )));
        }
        let edge = brep_builder::make_edge_circle(
            &plane.origin.to_array(),
            &plane.z_dir.to_array(),
            &plane.x_dir.to_array(),
            radius,
            0.0,
            TAU,
        )
        .map_err(B123dError::occt)?;
        let wire = brep_builder::make_wire_from_edges(&edge).map_err(B123dError::occt)?;
        let face = brep_builder::make_face_from_wire(&wire, true).map_err(B123dError::occt)?;
        Face::from_raw_checked(face)
    }

    /// Create an elliptical planar [`Face`] with semi-axes `major_radius` (along
    /// `plane.x_dir`) and `minor_radius` (along `plane.y_dir`).
    ///
    /// If `minor_radius > major_radius`, the semi-axes are automatically swapped
    /// and the ellipse's major axis is aligned with `plane.y_dir` to satisfy
    /// OCCT's `gp_Elips` invariant while preserving the requested XY extents.
    pub fn make_ellipse(major_radius: f64, minor_radius: f64, plane: &Plane) -> Result<Face> {
        if !major_radius.is_finite() || major_radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "ellipse major_radius must be finite and positive, got {major_radius}"
            )));
        }
        if !minor_radius.is_finite() || minor_radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "ellipse minor_radius must be finite and positive, got {minor_radius}"
            )));
        }
        let (maj, min, x_dir) = if major_radius >= minor_radius {
            (major_radius, minor_radius, plane.x_dir)
        } else {
            (minor_radius, major_radius, plane.y_dir)
        };
        let curve = geom::geom_make_ellipse(
            plane.origin.to_array(),
            plane.z_dir.to_array(),
            x_dir.to_array(),
            maj,
            min,
        )
        .map_err(B123dError::occt)?;
        let edge =
            brep_builder::make_edge_from_curve(&curve, 0.0, TAU).map_err(B123dError::occt)?;
        let wire = brep_builder::make_wire_from_edges(&edge).map_err(B123dError::occt)?;
        let face = brep_builder::make_face_from_wire(&wire, true).map_err(B123dError::occt)?;
        Face::from_raw_checked(face)
    }

    /// Create a closed polygonal planar [`Face`] from at least 3 vertices.
    ///
    /// When `plane` is `Some(p)`, points are interpreted in `p`'s local
    /// coordinate frame and transformed into global coordinates.
    pub fn make_polygon(points: &[impl VectorLike], plane: Option<&Plane>) -> Result<Face> {
        if points.len() < 3 {
            return Err(B123dError::invalid_argument(format!(
                "polygon requires at least 3 vertices, got {}",
                points.len()
            )));
        }
        let mut flat = Vec::with_capacity(points.len() * 3);
        for pt in points {
            let v = pt.to_vector();
            ensure_finite_vec(v, "polygon vertex")?;
            let world = match plane {
                Some(p) => p.from_local_coords(v),
                None => v,
            };
            flat.push(world.x);
            flat.push(world.y);
            flat.push(world.z);
        }
        let wire = brep_builder::make_polygon(&flat, true).map_err(B123dError::occt)?;
        let face = brep_builder::make_face_from_wire(&wire, true).map_err(B123dError::occt)?;
        Face::from_raw_checked(face)
    }

    /// Create a bounded planar [`Face`] on `plane` spanning
    /// `[x_min, x_max] × [y_min, y_max]` in the plane's local coordinates.
    pub fn make_plane(
        plane: &Plane,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
    ) -> Result<Face> {
        if !x_min.is_finite() || !x_max.is_finite() || !y_min.is_finite() || !y_max.is_finite() {
            return Err(B123dError::invalid_argument(
                "plane face bounds must all be finite",
            ));
        }
        if x_max <= x_min {
            return Err(B123dError::invalid_argument(format!(
                "plane face requires x_max > x_min, got [{x_min}, {x_max}]"
            )));
        }
        if y_max <= y_min {
            return Err(B123dError::invalid_argument(format!(
                "plane face requires y_max > y_min, got [{y_min}, {y_max}]"
            )));
        }
        let surf = geom::geom_make_plane(
            plane.origin.to_array(),
            plane.z_dir.to_array(),
            plane.x_dir.to_array(),
        )
        .map_err(B123dError::occt)?;
        let raw = brep_builder::make_face_from_surface(
            &surf,
            x_min,
            x_max,
            y_min,
            y_max,
            FACE_CONFUSION_TOL,
        )
        .map_err(B123dError::occt)?;
        Face::from_raw_checked(raw)
    }

    /// Create a [`Face`] bounded by a single closed [`Wire`].
    ///
    /// When `only_plane` is `true`, OCCT restricts the solution to planar
    /// faces.
    pub fn make_from_wire(wire: &Wire, only_plane: bool) -> Result<Face> {
        let raw = brep_builder::make_face_from_wire(wire.try_as_occt()?, only_plane)
            .map_err(B123dError::occt)?;
        Face::from_raw_checked(raw)
    }

    /// Create a [`Face`] bounded by `outer_wire` with optional interior hole
    /// loops `inner_wires`.
    pub fn make_from_wires(outer_wire: &Wire, inner_wires: &[Wire]) -> Result<Face> {
        let outer_occt = outer_wire.try_as_occt()?;
        if inner_wires.is_empty() {
            let raw = brep_builder::make_face_from_wire(outer_occt, true)
                .or_else(|_| brep_builder::make_face_from_wire(outer_occt, false))
                .map_err(B123dError::occt)?;
            return Face::from_raw_checked(raw);
        }

        let holes_comp = pack_wires_compound(inner_wires)?;
        let unfixed = brep_builder::make_face_with_holes(outer_occt, &holes_comp)
            .map_err(B123dError::occt)?;
        let fixed = fillet_offset::ffi::shape_fix_face(&unfixed, TOLERANCE, true, false)
            .map_err(B123dError::occt)?;
        Face::from_raw_checked(fixed)
    }

    /// Construct a Bezier surface [`Face`] from a 2D grid of control points
    /// (with optional positive rational weights of the same shape).
    ///
    /// Implemented via the exact single-span clamped `Geom_BSplineSurface`
    /// representation (`knots = [0, 1]`, `mults = [degree + 1, degree + 1]`).
    pub fn make_bezier_surface(
        points: &[Vec<Vector>],
        weights: Option<&[Vec<f64>]>,
    ) -> Result<Face> {
        let (n_u, n_v) = validate_point_grid(points, "Bezier surface")?;
        if n_u > MAX_BEZIER_CONTROL_POINTS || n_v > MAX_BEZIER_CONTROL_POINTS {
            return Err(B123dError::invalid_argument(format!(
                "Bezier surface allows at most {MAX_BEZIER_CONTROL_POINTS} control points per \
                 direction, got ({n_u}, {n_v})"
            )));
        }

        let flat_poles = flatten_poles_grid(points, n_u, n_v);
        let flat_weights = match weights {
            Some(w) => flatten_weights_grid(w, n_u, n_v, "Bezier surface")?,
            None => Vec::new(),
        };

        let u_deg = (n_u - 1) as i32;
        let v_deg = (n_v - 1) as i32;
        let surf = shape_clean_gordon::make_bspline_surface(
            u_deg,
            v_deg,
            &flat_poles,
            &flat_weights,
            &[0.0, 1.0],
            &[0.0, 1.0],
            &[u_deg + 1, u_deg + 1],
            &[v_deg + 1, v_deg + 1],
            false,
            false,
        )
        .map_err(B123dError::occt)?;

        let raw =
            brep_builder::make_face_from_surface(&surf, 0.0, 1.0, 0.0, 1.0, FACE_CONFUSION_TOL)
                .map_err(B123dError::occt)?;
        Face::from_raw_checked(raw)
    }

    /// Construct a B-spline surface [`Face`] from explicit degrees, control
    /// point grid (`poles[u][v]`), optional rational `weights`, knot vectors,
    /// multiplicities, and periodicity flags.
    #[allow(clippy::too_many_arguments)]
    pub fn make_bspline_surface(
        u_deg: i32,
        v_deg: i32,
        poles: &[Vec<Vector>],
        weights: Option<&[Vec<f64>]>,
        u_knots: &[f64],
        v_knots: &[f64],
        u_mults: &[i32],
        v_mults: &[i32],
        u_periodic: bool,
        v_periodic: bool,
    ) -> Result<Face> {
        if u_deg < 1 || v_deg < 1 {
            return Err(B123dError::invalid_argument(format!(
                "B-spline surface degrees must be >= 1, got ({u_deg}, {v_deg})"
            )));
        }
        let (n_u, n_v) = validate_point_grid(poles, "B-spline surface")?;
        validate_knots_and_mults(u_knots, u_mults, u_deg, n_u, u_periodic, "U")?;
        validate_knots_and_mults(v_knots, v_mults, v_deg, n_v, v_periodic, "V")?;

        let flat_poles = flatten_poles_grid(poles, n_u, n_v);
        let flat_weights = match weights {
            Some(w) => flatten_weights_grid(w, n_u, n_v, "B-spline surface")?,
            None => Vec::new(),
        };

        let surf = shape_clean_gordon::make_bspline_surface(
            u_deg,
            v_deg,
            &flat_poles,
            &flat_weights,
            u_knots,
            v_knots,
            u_mults,
            v_mults,
            u_periodic,
            v_periodic,
        )
        .map_err(B123dError::occt)?;

        let u_min = u_knots[0];
        let u_max = *u_knots.last().expect("validated non-empty u_knots");
        let v_min = v_knots[0];
        let v_max = *v_knots.last().expect("validated non-empty v_knots");
        let raw = brep_builder::make_face_from_surface(
            &surf,
            u_min,
            u_max,
            v_min,
            v_max,
            FACE_CONFUSION_TOL,
        )
        .map_err(B123dError::occt)?;
        Face::from_raw_checked(raw)
    }

    /// Create a ruled surface [`Face`] spanning two boundary [`Edge`]s via
    /// `BRepOffsetAPI_ThruSections` (`is_solid = false`, `ruled = true`).
    pub fn make_ruled(edge1: &Edge, edge2: &Edge) -> Result<Face> {
        let w1 =
            brep_builder::make_wire_from_edges(edge1.try_as_occt()?).map_err(B123dError::occt)?;
        let w2 =
            brep_builder::make_wire_from_edges(edge2.try_as_occt()?).map_err(B123dError::occt)?;

        let mut sections = topo_ds::shape_make_compound();
        {
            let pinned = sections.as_mut().ok_or(B123dError::NullShape)?;
            topo_ds::compound_add(pinned, &w1).map_err(B123dError::occt)?;
        }
        {
            let pinned = sections.as_mut().ok_or(B123dError::NullShape)?;
            topo_ds::compound_add(pinned, &w2).map_err(B123dError::occt)?;
        }

        let opts = fillet_offset::ffi::ThruSectionsOptions {
            is_solid: false,
            ruled: true,
            pres3d: TOLERANCE,
            check_compatibility: true,
            ..Default::default()
        };
        let algo = fillet_offset::ffi::make_thru_sections(&sections, &opts)
            .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
        let raw = b123d_occt_sys::brep_algo::AlgoResult::from_raw(algo).shape;
        let shape = Shape::from_raw_checked(raw)?;
        if shape.shape_type() == ShapeType::Face {
            return Ok(Face(shape));
        }

        let faces = topo_ds::shape_explore(
            shape.as_occt(),
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .map_err(B123dError::occt)?;
        let count = topo_ds::compound_nb_children(&faces);
        if count != 1 {
            return Err(B123dError::topology_mismatch(
                "single ruled Face",
                format!("{count} face(s) in {}", shape.shape_type()),
            ));
        }
        let child = topo_ds::compound_get_child(&faces, 0).map_err(B123dError::occt)?;
        Face::from_raw_checked(child)
    }

    /// Interpolate a Gordon transfinite B-spline surface [`Face`] through an
    /// intersecting network of U-direction profile edges and V-direction guide
    /// edges.
    ///
    /// Delegates directly to [`gordon::interpolate_curve_network`].
    #[inline]
    pub fn make_gordon_surface(
        u_curves: &[Edge],
        v_curves: &[Edge],
        tolerance: f64,
    ) -> Result<Face> {
        gordon::interpolate_curve_network(u_curves, v_curves, tolerance)
    }

    /// Approximate or interpolate a B-spline surface [`Face`] through a 2D
    /// grid of points `points[row][col]` where `row` indexes `V` and `col`
    /// indexes `U` (matching upstream `Face.make_surface_from_array_of_points`).
    ///
    /// When `smoothing` is `None`, the surface interpolates the grid points
    /// exactly using chord-length parameterization and clamped averaging knots.
    /// When `smoothing` is `Some((w1, w2, w3))`, first-, second-, and
    /// third-order finite-difference energy penalties are minimized alongside
    /// data fidelity.
    pub fn make_surface_from_array_of_points(
        points: &[Vec<Vector>],
        tol: f64,
        smoothing: Option<(f64, f64, f64)>,
        min_deg: usize,
        max_deg: usize,
    ) -> Result<Face> {
        if !tol.is_finite() || tol <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "surface approximation tolerance must be finite and positive, got {tol}"
            )));
        }
        if min_deg < 1 || max_deg < min_deg {
            return Err(B123dError::invalid_argument(format!(
                "invalid degree bounds min_deg={min_deg}, max_deg={max_deg}"
            )));
        }
        let (n_v, n_u) = validate_point_grid(points, "surface point grid")?;

        if let Some((w1, w2, w3)) = smoothing {
            if !w1.is_finite()
                || !w2.is_finite()
                || !w3.is_finite()
                || w1 < 0.0
                || w2 < 0.0
                || w3 < 0.0
            {
                return Err(B123dError::invalid_argument(
                    "smoothing weights must be finite and non-negative",
                ));
            }
        }

        // Compute averaged chord-length parameters in U (along columns) and V (along rows).
        let u_params = averaged_u_params(points, n_v, n_u);
        let v_params = averaged_v_params(points, n_v, n_u);

        let u_deg = max_deg.min(n_u - 1).max(min_deg.min(n_u - 1)).max(1);
        let v_deg = max_deg.min(n_v - 1).max(min_deg.min(n_v - 1)).max(1);

        let (u_knots, u_mults) = averaging_knot_vector(&u_params, u_deg)?;
        let (v_knots, v_mults) = averaging_knot_vector(&v_params, v_deg)?;

        let n_u_mat = collocation_matrix(&u_params, u_deg, &u_knots, &u_mults);
        let n_v_mat = collocation_matrix(&v_params, v_deg, &v_knots, &v_mults);

        let (u_solver, u_rhs_proj) = build_1d_solver(&n_u_mat, smoothing, "U")?;
        let (v_solver, v_rhs_proj) = build_1d_solver(&n_v_mat, smoothing, "V")?;

        // Solve separably: first along U for every V-row, then along V for every U-column.
        let mut poles = vec![0.0_f64; 3 * n_u * n_v];
        for coord in 0..3 {
            // temp[v][u] holds intermediate poles after U-pass.
            let mut temp = vec![vec![0.0_f64; n_u]; n_v];
            for v_idx in 0..n_v {
                let raw_rhs = DVector::from_fn(n_u, |u_idx, _| match coord {
                    0 => points[v_idx][u_idx].x,
                    1 => points[v_idx][u_idx].y,
                    _ => points[v_idx][u_idx].z,
                });
                let rhs = match &u_rhs_proj {
                    Some(mat) => mat * raw_rhs,
                    None => raw_rhs,
                };
                let sol = u_solver.solve(&rhs).ok_or_else(|| {
                    B123dError::invalid_geometry("singular U-system in surface fitting")
                })?;
                for u_idx in 0..n_u {
                    temp[v_idx][u_idx] = sol[u_idx];
                }
            }

            for u_idx in 0..n_u {
                let raw_rhs = DVector::from_fn(n_v, |v_idx, _| temp[v_idx][u_idx]);
                let rhs = match &v_rhs_proj {
                    Some(mat) => mat * raw_rhs,
                    None => raw_rhs,
                };
                let sol = v_solver.solve(&rhs).ok_or_else(|| {
                    B123dError::invalid_geometry("singular V-system in surface fitting")
                })?;
                for v_idx in 0..n_v {
                    // Row-major (u, v) layout expected by OCCT make_bspline_surface.
                    poles[(u_idx * n_v + v_idx) * 3 + coord] = sol[v_idx];
                }
            }
        }

        let surf = shape_clean_gordon::make_bspline_surface(
            u_deg as i32,
            v_deg as i32,
            &poles,
            &[],
            &u_knots,
            &v_knots,
            &u_mults,
            &v_mults,
            false,
            false,
        )
        .map_err(B123dError::occt)?;

        let raw =
            brep_builder::make_face_from_surface(&surf, 0.0, 1.0, 0.0, 1.0, FACE_CONFUSION_TOL)
                .map_err(B123dError::occt)?;
        Face::from_raw_checked(raw)
    }
}

// ---------------------------------------------------------------------------
// Internal validation & B-spline fitting helpers
// ---------------------------------------------------------------------------

fn ensure_finite_vec(v: Vector, label: &str) -> Result<()> {
    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "{label} must have finite coordinates"
        )));
    }
    Ok(())
}

fn pack_wires_compound(wires: &[Wire]) -> Result<UniquePtr<OcctShape>> {
    let mut comp = topo_ds::shape_make_compound();
    for w in wires {
        let occt = w.try_as_occt()?;
        let pinned = comp.as_mut().ok_or(B123dError::NullShape)?;
        topo_ds::compound_add(pinned, occt).map_err(B123dError::occt)?;
    }
    Ok(comp)
}

fn validate_point_grid(grid: &[Vec<Vector>], label: &str) -> Result<(usize, usize)> {
    let n_outer = grid.len();
    if n_outer < 2 {
        return Err(B123dError::invalid_argument(format!(
            "{label} requires at least 2 rows, got {n_outer}"
        )));
    }
    let n_inner = grid[0].len();
    if n_inner < 2 {
        return Err(B123dError::invalid_argument(format!(
            "{label} requires at least 2 columns, got {n_inner}"
        )));
    }
    for (r, row) in grid.iter().enumerate() {
        if row.len() != n_inner {
            return Err(B123dError::invalid_argument(format!(
                "{label} row {r} has length {}, expected {n_inner}",
                row.len()
            )));
        }
        for &pt in row {
            ensure_finite_vec(pt, label)?;
        }
    }
    Ok((n_outer, n_inner))
}

fn flatten_poles_grid(poles: &[Vec<Vector>], n_u: usize, n_v: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_u * n_v * 3);
    for row in poles.iter().take(n_u) {
        for pt in row.iter().take(n_v) {
            out.push(pt.x);
            out.push(pt.y);
            out.push(pt.z);
        }
    }
    out
}

fn flatten_weights_grid(
    weights: &[Vec<f64>],
    n_u: usize,
    n_v: usize,
    label: &str,
) -> Result<Vec<f64>> {
    if weights.len() != n_u {
        return Err(B123dError::invalid_argument(format!(
            "{label} weights row count {} does not match control point rows {n_u}",
            weights.len()
        )));
    }
    let mut out = Vec::with_capacity(n_u * n_v);
    for (r, row) in weights.iter().enumerate() {
        if row.len() != n_v {
            return Err(B123dError::invalid_argument(format!(
                "{label} weights row {r} length {} does not match {n_v}",
                row.len()
            )));
        }
        for &w in row {
            if !w.is_finite() || w <= 0.0 {
                return Err(B123dError::invalid_argument(format!(
                    "{label} weights must be finite and positive, got {w}"
                )));
            }
            out.push(w);
        }
    }
    Ok(out)
}

fn validate_knots_and_mults(
    knots: &[f64],
    mults: &[i32],
    deg: i32,
    nb_poles: usize,
    periodic: bool,
    axis: &str,
) -> Result<()> {
    if knots.len() < 2 || knots.len() != mults.len() {
        return Err(B123dError::invalid_argument(format!(
            "{axis} knots ({}) and mults ({}) must have equal length >= 2",
            knots.len(),
            mults.len()
        )));
    }
    for (i, &k) in knots.iter().enumerate() {
        if !k.is_finite() {
            return Err(B123dError::invalid_argument(format!(
                "{axis} knot {i} is not finite"
            )));
        }
        if i > 0 && k <= knots[i - 1] {
            return Err(B123dError::invalid_argument(format!(
                "{axis} knots must be strictly increasing"
            )));
        }
    }
    for (i, &m) in mults.iter().enumerate() {
        if m < 1 {
            return Err(B123dError::invalid_argument(format!(
                "{axis} multiplicity {i} must be >= 1, got {m}"
            )));
        }
    }
    let mult_sum: i64 = mults.iter().map(|&m| i64::from(m)).sum();
    let expected_poles = if periodic {
        mult_sum - i64::from(mults[0])
    } else {
        mult_sum - i64::from(deg) - 1
    };
    if expected_poles != nb_poles as i64 {
        return Err(B123dError::invalid_argument(format!(
            "{axis} knot multiplicities imply {expected_poles} pole(s), got {nb_poles}"
        )));
    }
    Ok(())
}

fn averaged_u_params(points: &[Vec<Vector>], n_v: usize, n_u: usize) -> Vec<f64> {
    let mut accum = vec![0.0_f64; n_u];
    let mut valid_rows = 0usize;
    for row in points.iter().take(n_v) {
        let mut chord = vec![0.0_f64; n_u];
        for c in 1..n_u {
            chord[c] = chord[c - 1] + (row[c] - row[c - 1]).length();
        }
        let total = chord[n_u - 1];
        if total > TOLERANCE {
            valid_rows += 1;
            for c in 0..n_u {
                accum[c] += chord[c] / total;
            }
        }
    }
    finalize_averaged_params(accum, valid_rows, n_u)
}

fn averaged_v_params(points: &[Vec<Vector>], n_v: usize, n_u: usize) -> Vec<f64> {
    let mut accum = vec![0.0_f64; n_v];
    let mut valid_cols = 0usize;
    for c in 0..n_u {
        let mut chord = vec![0.0_f64; n_v];
        for r in 1..n_v {
            chord[r] = chord[r - 1] + (points[r][c] - points[r - 1][c]).length();
        }
        let total = chord[n_v - 1];
        if total > TOLERANCE {
            valid_cols += 1;
            for r in 0..n_v {
                accum[r] += chord[r] / total;
            }
        }
    }
    finalize_averaged_params(accum, valid_cols, n_v)
}

fn finalize_averaged_params(mut accum: Vec<f64>, valid_count: usize, n: usize) -> Vec<f64> {
    if valid_count == 0 {
        return (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    }
    let denom = valid_count as f64;
    for v in &mut accum {
        *v /= denom;
    }
    accum[0] = 0.0;
    accum[n - 1] = 1.0;
    // Enforce strict monotonicity in case duplicate rows/cols collapsed adjacent nodes.
    for i in 1..n - 1 {
        if accum[i] <= accum[i - 1] {
            accum[i] = accum[i - 1] + 1e-6;
        }
    }
    let last = accum[n - 1];
    if last <= accum[n - 2] {
        return (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    }
    accum
}

/// Piegl & Tiller Eq. 9.8 clamped averaging knot vector compressed into distinct
/// `(knots, mults)`.
fn averaging_knot_vector(params: &[f64], deg: usize) -> Result<(Vec<f64>, Vec<i32>)> {
    let n = params.len();
    if n <= deg {
        return Err(B123dError::invalid_geometry(
            "insufficient parameter samples for requested B-spline degree",
        ));
    }
    let t0 = params[0];
    let t1 = params[n - 1];
    let mut full = Vec::with_capacity(n + deg + 1);
    full.extend(std::iter::repeat_n(t0, deg + 1));
    for j in 1..=(n - deg - 1) {
        let sum: f64 = params[j..j + deg].iter().sum();
        full.push(sum / deg as f64);
    }
    full.extend(std::iter::repeat_n(t1, deg + 1));

    let mut knots: Vec<f64> = Vec::new();
    let mut mults: Vec<i32> = Vec::new();
    for k in full {
        if let Some(&prev) = knots.last() {
            if (k - prev).abs() <= KNOT_MERGE_TOL {
                if let Some(m) = mults.last_mut() {
                    *m += 1;
                }
                continue;
            }
        }
        knots.push(k);
        mults.push(1);
    }
    Ok((knots, mults))
}

fn expand_knots(knots: &[f64], mults: &[i32]) -> Vec<f64> {
    let total: usize = mults.iter().map(|&m| m as usize).sum();
    let mut out = Vec::with_capacity(total);
    for (&k, &m) in knots.iter().zip(mults.iter()) {
        out.extend(std::iter::repeat_n(k, m as usize));
    }
    out
}

/// Evaluate all non-zero degree-`p` B-spline basis functions at `u`.
fn basis_functions(n: usize, p: usize, u_vec: &[f64], u: f64) -> Vec<f64> {
    let mut basis = vec![0.0_f64; n];
    if u <= u_vec[p] {
        basis[0] = 1.0;
        return basis;
    }
    if u >= u_vec[n] {
        basis[n - 1] = 1.0;
        return basis;
    }

    // Locate knot span index `span` with u_vec[span] <= u < u_vec[span + 1].
    let mut span = p;
    for i in p..n {
        if u >= u_vec[i] && u < u_vec[i + 1] {
            span = i;
            break;
        }
    }

    let mut n_local = vec![0.0_f64; p + 1];
    let mut left = vec![0.0_f64; p + 1];
    let mut right = vec![0.0_f64; p + 1];
    n_local[0] = 1.0;

    for j in 1..=p {
        left[j] = u - u_vec[span + 1 - j];
        right[j] = u_vec[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom.abs() > 0.0 {
                n_local[r] / denom
            } else {
                0.0
            };
            n_local[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n_local[j] = saved;
    }

    for j in 0..=p {
        basis[span - p + j] = n_local[j];
    }
    basis
}

fn collocation_matrix(params: &[f64], deg: usize, knots: &[f64], mults: &[i32]) -> DMatrix<f64> {
    let n = params.len();
    let expanded = expand_knots(knots, mults);
    let mut mat = DMatrix::zeros(n, n);
    for (i, &u) in params.iter().enumerate() {
        let row = basis_functions(n, deg, &expanded, u);
        for (j, &val) in row.iter().enumerate() {
            mat[(i, j)] = val;
        }
    }
    mat
}

/// Construct a 1D forward finite-difference matrix of the requested `order`
/// (`1`, `2`, or `3`) for `n` control points.
fn finite_diff_matrix(n: usize, order: usize) -> Option<DMatrix<f64>> {
    if n <= order {
        return None;
    }
    let rows = n - order;
    let mut d = DMatrix::zeros(rows, n);
    let coeffs: &[f64] = match order {
        1 => &[-1.0, 1.0],
        2 => &[1.0, -2.0, 1.0],
        3 => &[-1.0, 3.0, -3.0, 1.0],
        _ => return None,
    };
    for r in 0..rows {
        for (k, &c) in coeffs.iter().enumerate() {
            d[(r, r + k)] = c;
        }
    }
    Some(d)
}

type LinearSolver1D = (
    nalgebra::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    Option<DMatrix<f64>>,
);

fn build_1d_solver(
    basis: &DMatrix<f64>,
    smoothing: Option<(f64, f64, f64)>,
    axis: &str,
) -> Result<LinearSolver1D> {
    let Some((w1, w2, w3)) = smoothing else {
        return Ok((basis.clone().lu(), None));
    };
    if w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
        return Ok((basis.clone().lu(), None));
    }
    let n = basis.ncols();
    let nt = basis.transpose();
    let mut normal_mat = &nt * basis;

    for (order, weight) in [(1usize, w1), (2usize, w2), (3usize, w3)] {
        if weight > 0.0 {
            if let Some(d) = finite_diff_matrix(n, order) {
                normal_mat += weight * (d.transpose() * d);
            }
        }
    }
    if !normal_mat.iter().all(|v| v.is_finite()) {
        return Err(B123dError::invalid_geometry(format!(
            "non-finite normal matrix while smoothing along {axis}"
        )));
    }
    Ok((normal_mat.lu(), Some(nt)))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::two_d::Mixin2D;
    use std::f64::consts::PI;

    #[test]
    fn make_rect_circle_ellipse_plane_and_polygon() {
        let rect = Face::make_rect(10.0, 6.0, &Plane::XY).expect("make_rect");
        assert!(rect.is_valid());
        assert!((rect.area().expect("area") - 60.0).abs() < 1e-5);
        assert!(rect
            .center_of_mass()
            .expect("com")
            .approx_eq(Vector::new(0.0, 0.0, 0.0), 1e-5));
        assert!(rect
            .normal_at(0.5, 0.5)
            .expect("n")
            .approx_eq(Vector::Z, 1e-5));

        let tilted = Plane::YZ.offset(4.0);
        let t_rect = Face::make_rect(8.0, 5.0, &tilted).expect("tilted rect");
        assert!((t_rect.area().expect("area") - 40.0).abs() < 1e-5);
        assert!(t_rect
            .center_of_mass()
            .expect("com")
            .approx_eq(Vector::new(4.0, 0.0, 0.0), 1e-5));
        assert!(t_rect
            .normal_at(0.5, 0.5)
            .expect("n")
            .approx_eq(Vector::X, 1e-5));

        let circ = Face::make_circle(5.0, &Plane::XY).expect("make_circle");
        assert!(circ.is_valid());
        assert!((circ.area().expect("circ area") - 25.0 * PI).abs() < 1e-4);

        let ell = Face::make_ellipse(6.0, 3.0, &Plane::XY).expect("make_ellipse");
        assert!(ell.is_valid());
        assert!((ell.area().expect("ell area") - 18.0 * PI).abs() < 1e-4);

        // Swapped semi-axes (minor > major) still construct valid ellipse.
        let ell_swapped = Face::make_ellipse(2.0, 5.0, &Plane::XY).expect("swapped ellipse");
        assert!(ell_swapped.is_valid());
        assert!((ell_swapped.area().expect("area") - 10.0 * PI).abs() < 1e-4);

        let pln = Face::make_plane(&Plane::XY, -2.0, 8.0, 1.0, 6.0).expect("make_plane");
        assert!(pln.is_valid());
        assert!((pln.area().expect("area") - 50.0).abs() < 1e-5);
        assert!(pln
            .center_of_mass()
            .expect("com")
            .approx_eq(Vector::new(3.0, 3.5, 0.0), 1e-5));

        let tri = Face::make_polygon(&[(0.0, 0.0), (10.0, 0.0), (0.0, 6.0)], None)
            .expect("triangle polygon");
        assert!(tri.is_valid());
        assert!((tri.area().expect("tri area") - 30.0).abs() < 1e-5);

        let tri_shifted = Face::make_polygon(
            &[(0.0, 0.0), (10.0, 0.0), (0.0, 6.0)],
            Some(&Plane::XY.offset(5.0)),
        )
        .expect("shifted polygon");
        assert!((tri_shifted.center_of_mass().expect("com").z - 5.0).abs() < 1e-5);

        // Invalid dimensions/arguments fail cleanly.
        assert!(Face::make_rect(0.0, 5.0, &Plane::XY).is_err());
        assert!(Face::make_circle(-2.0, &Plane::XY).is_err());
        assert!(Face::make_ellipse(0.0, 1.0, &Plane::XY).is_err());
        assert!(Face::make_polygon(&[(0.0, 0.0), (1.0, 0.0)], None).is_err());
        assert!(Face::make_plane(&Plane::XY, 5.0, 2.0, 0.0, 1.0).is_err());
    }

    #[test]
    fn make_from_wire_and_make_from_wires() {
        let outer_pts = [
            0.0, 0.0, 0.0, //
            10.0, 0.0, 0.0, //
            10.0, 10.0, 0.0, //
            0.0, 10.0, 0.0, //
        ];
        let inner_pts = [
            3.0, 3.0, 0.0, //
            3.0, 7.0, 0.0, //
            7.0, 7.0, 0.0, //
            7.0, 3.0, 0.0, //
        ];
        let outer =
            Wire::from_raw_checked(brep_builder::make_polygon(&outer_pts, true).unwrap()).unwrap();
        let inner =
            Wire::from_raw_checked(brep_builder::make_polygon(&inner_pts, true).unwrap()).unwrap();

        let solid_face = Face::make_from_wire(&outer, true).expect("make_from_wire");
        assert!((solid_face.area().expect("area") - 100.0).abs() < 1e-5);

        let holed = Face::make_from_wires(&outer, &[inner]).expect("make_from_wires");
        assert!(holed.is_valid());
        assert!((holed.area().expect("area") - 84.0).abs() < 1e-5);
        assert_eq!(holed.inner_wires().expect("inner_wires").len(), 1);
    }

    #[test]
    fn make_bezier_and_bspline_surfaces() {
        let ctrl = vec![
            vec![
                Vector::new(0.0, 0.0, 0.0),
                Vector::new(0.0, 5.0, 1.0),
                Vector::new(0.0, 10.0, 0.0),
            ],
            vec![
                Vector::new(5.0, 0.0, 1.0),
                Vector::new(5.0, 5.0, 4.0),
                Vector::new(5.0, 10.0, 1.0),
            ],
            vec![
                Vector::new(10.0, 0.0, 0.0),
                Vector::new(10.0, 5.0, 1.0),
                Vector::new(10.0, 10.0, 0.0),
            ],
        ];
        let bez = Face::make_bezier_surface(&ctrl, None).expect("bezier");
        assert!(bez.is_valid());
        assert!(bez.area().expect("area") > 100.0);
        // Corners interpolate exactly.
        assert!(bez
            .position_at(0.0, 0.0)
            .expect("p00")
            .approx_eq(Vector::new(0.0, 0.0, 0.0), 1e-6));
        assert!(bez
            .position_at(1.0, 1.0)
            .expect("p11")
            .approx_eq(Vector::new(10.0, 10.0, 0.0), 1e-6));
        // Center point sits at Bernstein weighted height (1*0 + ... + 4*4)/16 = 1.5
        let mid = bez.position_at(0.5, 0.5).expect("mid");
        assert!(mid.approx_eq(Vector::new(5.0, 5.0, 1.5), 1e-5));

        let weights = vec![
            vec![1.0, 1.0, 1.0],
            vec![1.0, 2.0, 1.0],
            vec![1.0, 1.0, 1.0],
        ];
        let rbez = Face::make_bezier_surface(&ctrl, Some(&weights)).expect("rational bezier");
        assert!(rbez.is_valid());
        assert!(rbez.position_at(0.5, 0.5).expect("rmid").z > mid.z);

        // Explicit bilinear B-spline surface.
        let poles = vec![
            vec![Vector::new(0.0, 0.0, 0.0), Vector::new(0.0, 10.0, 0.0)],
            vec![Vector::new(10.0, 0.0, 0.0), Vector::new(10.0, 10.0, 0.0)],
        ];
        let bspl = Face::make_bspline_surface(
            1,
            1,
            &poles,
            None,
            &[0.0, 1.0],
            &[0.0, 1.0],
            &[2, 2],
            &[2, 2],
            false,
            false,
        )
        .expect("bspline");
        assert!(bspl.is_valid());
        assert!((bspl.area().expect("area") - 100.0).abs() < 1e-5);

        // Mismatched knot mults error cleanly.
        assert!(Face::make_bspline_surface(
            1,
            1,
            &poles,
            None,
            &[0.0, 1.0],
            &[0.0, 1.0],
            &[3, 3],
            &[2, 2],
            false,
            false,
        )
        .is_err());
    }

    #[test]
    fn make_ruled_quarter_cylinder() {
        let e1 = Edge::from_raw_checked(
            brep_builder::make_edge_circle(
                &[0.0, 0.0, 0.0],
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                1.0,
                0.0,
                0.5 * PI,
            )
            .unwrap(),
        )
        .unwrap();
        let e2 = Edge::from_raw_checked(
            brep_builder::make_edge_circle(
                &[0.0, 0.0, 1.0],
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                1.0,
                0.0,
                0.5 * PI,
            )
            .unwrap(),
        )
        .unwrap();

        let ruled = Face::make_ruled(&e1, &e2).expect("make_ruled");
        assert!(ruled.is_valid());
        assert!((ruled.area().expect("area") - 0.5 * PI).abs() < 1e-4);
    }

    #[test]
    fn make_gordon_surface_delegates_cleanly() {
        let u0 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[10.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let u1 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 10.0, 0.0], &[10.0, 10.0, 0.0]).unwrap(),
        )
        .unwrap();
        let v0 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[0.0, 10.0, 0.0]).unwrap(),
        )
        .unwrap();
        let v1 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[10.0, 0.0, 0.0], &[10.0, 10.0, 0.0]).unwrap(),
        )
        .unwrap();

        let face =
            Face::make_gordon_surface(&[u0, u1], &[v0, v1], gordon::DEFAULT_GORDON_TOLERANCE)
                .expect("gordon face");
        assert!(face.is_valid());
        assert!((face.area().expect("area") - 100.0).abs() < 1e-4);
    }

    #[test]
    fn make_surface_from_array_of_points_paraboloid_and_smoothing() {
        let mut grid = Vec::new();
        for r in 0..5 {
            let y = r as f64 - 2.0;
            let mut row = Vec::new();
            for c in 0..5 {
                let x = c as f64 - 2.0;
                row.push(Vector::new(x, y, 0.25 * (x * x + y * y)));
            }
            grid.push(row);
        }

        let surf = Face::make_surface_from_array_of_points(&grid, 1e-3, None, 1, 3)
            .expect("interpolated surface");
        assert!(surf.is_valid());
        // Check exact interpolation at center (0, 0, 0) and corners (±2, ±2, 2).
        let center = surf.position_at(0.5, 0.5).expect("center");
        assert!(center.approx_eq(Vector::new(0.0, 0.0, 0.0), 1e-4));
        let corner = surf.position_at(1.0, 1.0).expect("corner");
        assert!(corner.approx_eq(Vector::new(2.0, 2.0, 2.0), 1e-4));

        // Smoothing mode produces a valid regularized surface.
        let smooth =
            Face::make_surface_from_array_of_points(&grid, 1e-2, Some((0.0, 0.1, 0.0)), 1, 3)
                .expect("smoothed surface");
        assert!(smooth.is_valid());
        assert!(smooth.area().expect("area") > 16.0);
    }
}
