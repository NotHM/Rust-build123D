//! Pure-Rust numerical curve optimization, convex hulls, and `kiddo` KD-tree
//! spatial indexing helpers replacing `scipy` usage in upstream
//! `build123d/topology/one_d.py`.
//!
//! Provides:
//! - [`brent_min`]: Bounded scalar minimization (Brent's method, replacing
//!   `scipy.optimize.minimize_scalar(method="bounded")`).
//! - [`brent_root`]: Bracketed scalar root finding (Dekker–Brent method,
//!   replacing `scipy.optimize.brentq`).
//! - [`convex_hull_2d`], [`convex_hull_2d_indices`], [`convex_hull_2d_vectors`]:
//!   Andrew's monotone chain 2D convex hull (replacing
//!   `scipy.spatial.ConvexHull` for planar point sets).
//! - [`convex_hull_3d`]: Pure-Rust incremental 3D convex hull returning outward-
//!   oriented triangular faces, surface area, and volume.
//! - [`SpatialKdTree`]: Ergonomic Euclidean nearest-neighbor and radius-query
//!   wrapper around `kiddo` v4 (`KdTree<f64, K>`, replacing
//!   `scipy.spatial.cKDTree`).

use std::cmp::Ordering;
use std::collections::HashMap;

use b123d_core::geometry::Vector;
use b123d_core::{B123dError, Result};
use kiddo::{KdTree, SquaredEuclidean};

/// Golden ratio complement `(3 - sqrt(5)) / 2` used in Brent's minimizer.
const GOLDEN_COMPLEMENT: f64 = 0.381_966_011_250_105_1;

/// Square root of IEEE-754 `f64` machine epsilon.
const SQRT_EPS: f64 = 1.490_116_119_384_765_6e-8;

// ---------------------------------------------------------------------------
// Brent's scalar minimizer
// ---------------------------------------------------------------------------

/// Output of [`brent_min`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrentMinResult {
    /// Minimizer coordinate within the search interval.
    pub x: f64,
    /// Objective value `f(x)`.
    pub f_val: f64,
    /// Number of iterations performed.
    pub iterations: usize,
    /// `true` if the bracket width converged within tolerance before `max_iter`.
    pub converged: bool,
}

/// Minimize a scalar function `f` on the closed interval `[a, b]` using Brent's
/// combination of golden-section search and successive parabolic interpolation.
///
/// Matches the algorithm of `scipy.optimize.minimize_scalar(method="bounded")`.
pub fn brent_min<F>(
    mut f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<BrentMinResult>
where
    F: FnMut(f64) -> f64,
{
    if !a.is_finite() || !b.is_finite() {
        return Err(B123dError::invalid_argument(
            "brent_min bounds must be finite",
        ));
    }
    if a > b {
        return Err(B123dError::invalid_argument(format!(
            "brent_min requires a <= b, got [{a}, {b}]"
        )));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(B123dError::invalid_argument(
            "brent_min tolerance must be finite and positive",
        ));
    }
    if max_iter == 0 {
        return Err(B123dError::invalid_argument(
            "brent_min max_iter must be greater than zero",
        ));
    }

    if (b - a) == 0.0 {
        let f_val = f(a);
        return Ok(BrentMinResult {
            x: a,
            f_val,
            iterations: 0,
            converged: true,
        });
    }

    let mut x = a + GOLDEN_COMPLEMENT * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;

    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for iter in 1..=max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = tol.max(SQRT_EPS * x.abs() + tol / 3.0);
        let tol2 = 2.0 * tol1;

        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Ok(BrentMinResult {
                x,
                f_val: fx,
                iterations: iter,
                converged: true,
            });
        }

        let mut use_golden = true;
        if e.abs() > tol1 {
            // Fit parabola through (v, fv), (w, fw), (x, fx).
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let e_temp = e;
            e = d;

            if p.abs() < (0.5 * q * e_temp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u_trial = x + d;
                if (u_trial - a) < tol2 || (b - u_trial) < tol2 {
                    d = if x < xm { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }

        if use_golden {
            e = if x < xm { b - x } else { a - x };
            d = GOLDEN_COMPLEMENT * e;
        }

        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };

        let fu = f(u);
        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }

    Ok(BrentMinResult {
        x,
        f_val: fx,
        iterations: max_iter,
        converged: false,
    })
}

// ---------------------------------------------------------------------------
// Brent's root finder
// ---------------------------------------------------------------------------

/// Output of [`brent_root`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrentRootResult {
    /// Approximate root where `f(root) ≈ 0`.
    pub root: f64,
    /// Residual `f(root)`.
    pub f_val: f64,
    /// Number of iterations performed.
    pub iterations: usize,
    /// `true` if convergence criteria were met before `max_iter`.
    pub converged: bool,
}

/// Find a root of scalar function `f` inside the bracket `[a, b]` using the
/// Dekker–Brent method (combining bisection, secant, and inverse quadratic
/// interpolation).
///
/// Requires `f(a)` and `f(b)` to have opposite signs (or either endpoint to
/// already be within `tol` of zero).
pub fn brent_root<F>(
    mut f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<BrentRootResult>
where
    F: FnMut(f64) -> f64,
{
    if !a.is_finite() || !b.is_finite() {
        return Err(B123dError::invalid_argument(
            "brent_root bounds must be finite",
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(B123dError::invalid_argument(
            "brent_root tolerance must be finite and positive",
        ));
    }
    if max_iter == 0 {
        return Err(B123dError::invalid_argument(
            "brent_root max_iter must be greater than zero",
        ));
    }

    let mut fa = f(a);
    let mut fb = f(b);
    if !fa.is_finite() || !fb.is_finite() {
        return Err(B123dError::invalid_geometry(
            "brent_root encountered non-finite value at bracket endpoint",
        ));
    }

    if fa.abs() <= tol {
        return Ok(BrentRootResult {
            root: a,
            f_val: fa,
            iterations: 0,
            converged: true,
        });
    }
    if fb.abs() <= tol {
        return Ok(BrentRootResult {
            root: b,
            f_val: fb,
            iterations: 0,
            converged: true,
        });
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(B123dError::invalid_argument(format!(
            "brent_root requires a sign change on [{a}, {b}], got f(a)={fa}, f(b)={fb}"
        )));
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;

    for iter in 1..=max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol_eff = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);

        if xm.abs() <= tol_eff || fb == 0.0 {
            return Ok(BrentRootResult {
                root: b,
                f_val: fb,
                iterations: iter,
                converged: true,
            });
        }

        if e.abs() >= tol_eff && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if a == c {
                // Secant step.
                (2.0 * xm * s, 1.0 - s)
            } else {
                // Inverse quadratic interpolation step.
                let q0 = fa / fc;
                let r = fb / fc;
                let p_val = s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0));
                let q_val = (q0 - 1.0) * (r - 1.0) * (s - 1.0);
                (p_val, q_val)
            };

            let (p_adj, q_adj) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let cond1 = 2.0 * p_adj < (3.0 * xm * q_adj - (tol_eff * q_adj).abs());
            let cond2 = p_adj < (0.5 * e * q_adj).abs();

            if cond1 && cond2 && q_adj != 0.0 {
                e = d;
                d = p_adj / q_adj;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if d.abs() > tol_eff {
            b += d;
        } else {
            b += tol_eff.copysign(xm);
        }
        fb = f(b);
    }

    Ok(BrentRootResult {
        root: b,
        f_val: fb,
        iterations: max_iter,
        converged: false,
    })
}

// ---------------------------------------------------------------------------
// 2D convex hull (Andrew's monotone chain)
// ---------------------------------------------------------------------------

#[inline]
fn cross_2d(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Compute the counter-clockwise 2D convex hull of `points` using Andrew's
/// monotone chain algorithm, returning the indices of hull vertices into
/// `points`.
///
/// Collinear interior points and duplicate coordinates are excluded.
pub fn convex_hull_2d_indices(points: &[[f64; 2]]) -> Vec<usize> {
    if points.is_empty() {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..points.len())
        .filter(|&i| points[i][0].is_finite() && points[i][1].is_finite())
        .collect();
    if order.len() <= 1 {
        return order;
    }

    order.sort_by(|&i, &j| {
        let a = points[i];
        let b = points[j];
        a[0].partial_cmp(&b[0])
            .unwrap_or(Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(Ordering::Equal))
    });

    // Deduplicate identical coordinates.
    order.dedup_by(|&mut i, &mut j| points[i][0] == points[j][0] && points[i][1] == points[j][1]);
    if order.len() <= 2 {
        return order;
    }

    let mut lower: Vec<usize> = Vec::with_capacity(order.len());
    for &idx in &order {
        while lower.len() >= 2 {
            let o = points[lower[lower.len() - 2]];
            let a = points[lower[lower.len() - 1]];
            if cross_2d(o, a, points[idx]) <= 0.0 {
                lower.pop();
            } else {
                break;
            }
        }
        lower.push(idx);
    }

    let mut upper: Vec<usize> = Vec::with_capacity(order.len());
    for &idx in order.iter().rev() {
        while upper.len() >= 2 {
            let o = points[upper[upper.len() - 2]];
            let a = points[upper[upper.len() - 1]];
            if cross_2d(o, a, points[idx]) <= 0.0 {
                upper.pop();
            } else {
                break;
            }
        }
        upper.push(idx);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Compute the counter-clockwise 2D convex hull of `points` using Andrew's
/// monotone chain algorithm.
pub fn convex_hull_2d(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    convex_hull_2d_indices(points)
        .into_iter()
        .map(|i| points[i])
        .collect()
}

/// Compute the 2D convex hull of a slice of [`Vector`]s projected onto the XY
/// plane, returning the corresponding original 3D vectors in CCW order.
pub fn convex_hull_2d_vectors(points: &[Vector]) -> Vec<Vector> {
    let pts2d: Vec<[f64; 2]> = points.iter().map(|p| [p.x, p.y]).collect();
    convex_hull_2d_indices(&pts2d)
        .into_iter()
        .map(|i| points[i])
        .collect()
}

// ---------------------------------------------------------------------------
// 3D convex hull (pure-Rust incremental hull)
// ---------------------------------------------------------------------------

/// Result of [`convex_hull_3d`]: compact vertices, outward-oriented triangle
/// indices, total surface area, and enclosed volume.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexHull3D {
    /// Hull vertex coordinates (compacted to only vertices on hull faces).
    pub vertices: Vec<[f64; 3]>,
    /// Outward-oriented (counter-clockwise from outside) triangle indices.
    pub faces: Vec<[usize; 3]>,
    /// Total surface area of the convex hull.
    pub area: f64,
    /// Enclosed volume of the convex hull.
    pub volume: f64,
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[derive(Clone, Copy)]
struct HullFace {
    verts: [usize; 3],
    normal: [f64; 3],
    offset: f64,
}

impl HullFace {
    fn from_oriented(pts: &[[f64; 3]], a: usize, b: usize, c: usize, interior: [f64; 3]) -> Self {
        let pa = pts[a];
        let pb = pts[b];
        let pc = pts[c];
        let mut n = cross3(sub3(pb, pa), sub3(pc, pa));
        let len = norm3(n);
        if len > 0.0 {
            n = [n[0] / len, n[1] / len, n[2] / len];
        }
        let mut verts = [a, b, c];
        let mut offset = dot3(n, pa);
        if dot3(n, interior) - offset > 0.0 {
            n = [-n[0], -n[1], -n[2]];
            offset = -offset;
            verts = [a, c, b];
        }
        Self {
            verts,
            normal: n,
            offset,
        }
    }

    #[inline]
    fn signed_distance(&self, p: [f64; 3]) -> f64 {
        dot3(self.normal, p) - self.offset
    }
}

/// Compute the 3D convex hull of `points` using an incremental horizon-based
/// algorithm.
///
/// Returns [`B123dError::InvalidGeometry`] if fewer than 4 non-coplanar finite
/// points are provided.
pub fn convex_hull_3d(points: &[[f64; 3]]) -> Result<ConvexHull3D> {
    let pts: Vec<[f64; 3]> = points
        .iter()
        .copied()
        .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
        .collect();

    if pts.len() < 4 {
        return Err(B123dError::invalid_geometry(
            "convex_hull_3d requires at least 4 finite 3D points",
        ));
    }

    // Estimate characteristic scale for geometric tolerance.
    let mut min_p = pts[0];
    let mut max_p = pts[0];
    let mut i_min_x = 0usize;
    let mut i_max_x = 0usize;
    for (i, &p) in pts.iter().enumerate() {
        for axis in 0..3 {
            if p[axis] < min_p[axis] {
                min_p[axis] = p[axis];
            }
            if p[axis] > max_p[axis] {
                max_p[axis] = p[axis];
            }
        }
        if p[0] < pts[i_min_x][0] {
            i_min_x = i;
        }
        if p[0] > pts[i_max_x][0] {
            i_max_x = i;
        }
    }
    let scale = norm3(sub3(max_p, min_p));
    if scale <= 1e-12 {
        return Err(B123dError::invalid_geometry(
            "convex_hull_3d points are coincident",
        ));
    }
    let eps = scale * 1e-10;

    // 1. Find most distant pair along X, or fall back to any max-distance point from pt 0.
    let i0 = i_min_x;
    let mut i1 = i_max_x;
    if norm3(sub3(pts[i1], pts[i0])) <= eps {
        let mut best_d = 0.0;
        for (i, &p) in pts.iter().enumerate() {
            let d = norm3(sub3(p, pts[i0]));
            if d > best_d {
                best_d = d;
                i1 = i;
            }
        }
    }
    let line_dir = sub3(pts[i1], pts[i0]);
    let line_len = norm3(line_dir);
    if line_len <= eps {
        return Err(B123dError::invalid_geometry(
            "convex_hull_3d points are coincident",
        ));
    }

    // 2. Find point farthest from line (i0, i1).
    let mut i2 = i0;
    let mut best_line_dist = 0.0;
    for (i, &p) in pts.iter().enumerate() {
        let d = norm3(cross3(sub3(p, pts[i0]), line_dir)) / line_len;
        if d > best_line_dist {
            best_line_dist = d;
            i2 = i;
        }
    }
    if best_line_dist <= eps {
        return Err(B123dError::invalid_geometry(
            "convex_hull_3d points are collinear",
        ));
    }

    // 3. Find point farthest from plane (i0, i1, i2).
    let base_n = cross3(sub3(pts[i1], pts[i0]), sub3(pts[i2], pts[i0]));
    let base_n_len = norm3(base_n);
    let base_u = [
        base_n[0] / base_n_len,
        base_n[1] / base_n_len,
        base_n[2] / base_n_len,
    ];
    let mut i3 = i0;
    let mut best_plane_dist = 0.0;
    for (i, &p) in pts.iter().enumerate() {
        let d = dot3(sub3(p, pts[i0]), base_u).abs();
        if d > best_plane_dist {
            best_plane_dist = d;
            i3 = i;
        }
    }
    if best_plane_dist <= eps {
        return Err(B123dError::invalid_geometry(
            "convex_hull_3d points are coplanar",
        ));
    }

    // Interior centroid of the initial tetrahedron (guaranteed strictly inside).
    let interior = [
        0.25 * (pts[i0][0] + pts[i1][0] + pts[i2][0] + pts[i3][0]),
        0.25 * (pts[i0][1] + pts[i1][1] + pts[i2][1] + pts[i3][1]),
        0.25 * (pts[i0][2] + pts[i1][2] + pts[i2][2] + pts[i3][2]),
    ];

    let mut faces = vec![
        HullFace::from_oriented(&pts, i0, i1, i2, interior),
        HullFace::from_oriented(&pts, i0, i1, i3, interior),
        HullFace::from_oriented(&pts, i0, i2, i3, interior),
        HullFace::from_oriented(&pts, i1, i2, i3, interior),
    ];

    // 4. Incrementally expand hull for each remaining point outside the hull.
    for (idx, &p) in pts.iter().enumerate() {
        if idx == i0 || idx == i1 || idx == i2 || idx == i3 {
            continue;
        }

        let mut visible = Vec::new();
        for (fi, face) in faces.iter().enumerate() {
            if face.signed_distance(p) > eps {
                visible.push(fi);
            }
        }
        if visible.is_empty() {
            continue;
        }

        // Track directed half-edges belonging to visible faces. An edge (u, v)
        // is on the horizon iff its reverse (v, u) does NOT also belong to a
        // visible face.
        let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
        let mut is_visible = vec![false; faces.len()];
        for &fi in &visible {
            is_visible[fi] = true;
            let [a, b, c] = faces[fi].verts;
            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                *edge_counts.entry((u, v)).or_insert(0) += 1;
            }
        }

        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for &(u, v) in edge_counts.keys() {
            if !edge_counts.contains_key(&(v, u)) {
                horizon.push((u, v));
            }
        }

        let mut kept: Vec<HullFace> = faces
            .into_iter()
            .enumerate()
            .filter_map(|(fi, f)| (!is_visible[fi]).then_some(f))
            .collect();

        for (u, v) in horizon {
            kept.push(HullFace::from_oriented(&pts, u, v, idx, interior));
        }
        faces = kept;
    }

    // 5. Compact vertex list and compute exact area & enclosed volume.
    let mut remap: HashMap<usize, usize> = HashMap::new();
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut out_faces: Vec<[usize; 3]> = Vec::with_capacity(faces.len());
    let mut area = 0.0_f64;
    let mut volume_6 = 0.0_f64;

    for face in &faces {
        let mut tri = [0usize; 3];
        for (k, &orig) in face.verts.iter().enumerate() {
            let next_idx = vertices.len();
            let mapped = *remap.entry(orig).or_insert_with(|| {
                vertices.push(pts[orig]);
                next_idx
            });
            tri[k] = mapped;
        }
        let v0 = vertices[tri[0]];
        let v1 = vertices[tri[1]];
        let v2 = vertices[tri[2]];
        area += 0.5 * norm3(cross3(sub3(v1, v0), sub3(v2, v0)));
        volume_6 += dot3(v0, cross3(v1, v2));
        out_faces.push(tri);
    }

    Ok(ConvexHull3D {
        vertices,
        faces: out_faces,
        area,
        volume: (volume_6 / 6.0).abs(),
    })
}

// ---------------------------------------------------------------------------
// kiddo KD-tree spatial nearest-neighbor wrapper
// ---------------------------------------------------------------------------

/// Euclidean KD-tree wrapper over `kiddo` v4 (`KdTree<f64, K>`), replacing
/// `scipy.spatial.cKDTree` in upstream `one_d.py`.
///
/// Returned distances are Euclidean (not squared).
#[derive(Clone, Debug)]
pub struct SpatialKdTree<const K: usize> {
    tree: KdTree<f64, K>,
}

impl<const K: usize> Default for SpatialKdTree<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const K: usize> SpatialKdTree<K> {
    /// Construct an empty KD-tree.
    #[inline]
    pub fn new() -> Self {
        Self {
            tree: KdTree::new(),
        }
    }

    /// Build a KD-tree containing `points`, using each point's slice index as
    /// its stored `u64` identifier.
    pub fn from_points(points: &[[f64; K]]) -> Self {
        let mut tree = KdTree::new();
        for (idx, pt) in points.iter().enumerate() {
            tree.add(pt, idx as u64);
        }
        Self { tree }
    }

    /// Insert a point associated with caller-defined identifier `id`.
    #[inline]
    pub fn add(&mut self, point: [f64; K], id: u64) {
        self.tree.add(&point, id);
    }

    /// Number of stored points.
    #[inline]
    pub fn len(&self) -> usize {
        self.tree.size() as usize
    }

    /// Returns `true` if no points are stored in the tree.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return `(id, euclidean_distance)` for the single nearest stored point to
    /// `query`, or `None` if the tree is empty.
    pub fn nearest_one(&self, query: &[f64; K]) -> Option<(u64, f64)> {
        if self.is_empty() {
            return None;
        }
        let nn = self.tree.nearest_one::<SquaredEuclidean>(query);
        Some((nn.item, nn.distance.sqrt()))
    }

    /// Return up to `k` nearest stored points as `(id, euclidean_distance)`,
    /// ordered nearest-first.
    pub fn nearest_n(&self, query: &[f64; K], k: usize) -> Vec<(u64, f64)> {
        let available = self.len();
        if available == 0 || k == 0 {
            return Vec::new();
        }
        let qty = k.min(available);
        self.tree
            .nearest_n::<SquaredEuclidean>(query, qty)
            .into_iter()
            .map(|nn| (nn.item, nn.distance.sqrt()))
            .collect()
    }

    /// Return all stored points within Euclidean `radius` of `query` as
    /// `(id, euclidean_distance)`, ordered nearest-first.
    pub fn within_radius(&self, query: &[f64; K], radius: f64) -> Vec<(u64, f64)> {
        if self.is_empty() || !radius.is_finite() || radius < 0.0 {
            return Vec::new();
        }
        let r_sq = radius * radius;
        // kiddo v4's `within` checks strict `<`, so query slightly above `r_sq`
        // and filter with `<= r_sq` to give exact closed-ball semantics.
        let query_r_sq = if r_sq == 0.0 {
            f64::MIN_POSITIVE
        } else {
            r_sq * (1.0 + 1e-12)
        };
        self.tree
            .within::<SquaredEuclidean>(query, query_r_sq)
            .into_iter()
            .filter(|nn| nn.distance <= r_sq)
            .map(|nn| (nn.item, nn.distance.sqrt()))
            .collect()
    }
}

impl SpatialKdTree<3> {
    /// Build a 3D KD-tree from a slice of [`Vector`]s, storing each vector's
    /// slice index as its item ID.
    pub fn from_vectors(points: &[Vector]) -> Self {
        let mut tree = Self::new();
        for (idx, p) in points.iter().enumerate() {
            tree.add(p.to_array(), idx as u64);
        }
        tree
    }

    /// Return `(index, euclidean_distance)` for the nearest stored 3D point.
    #[inline]
    pub fn nearest_vector(&self, query: Vector) -> Option<(usize, f64)> {
        self.nearest_one(&query.to_array())
            .map(|(id, dist)| (id as usize, dist))
    }

    /// Return all stored 3D points within Euclidean `radius` of `query`.
    #[inline]
    pub fn within_radius_vectors(&self, query: Vector, radius: f64) -> Vec<(usize, f64)> {
        self.within_radius(&query.to_array(), radius)
            .into_iter()
            .map(|(id, dist)| (id as usize, dist))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn brent_min_quadratic_and_trig() {
        let res = brent_min(|x| (x - 2.75).powi(2) + 3.0, -5.0, 10.0, 1e-9, 200).unwrap();
        assert!(res.converged);
        assert_close(res.x, 2.75, 1e-7);
        assert_close(res.f_val, 3.0, 1e-9);

        let sin_res = brent_min(|x| x.sin(), PI, 2.0 * PI, 1e-9, 200).unwrap();
        assert!(sin_res.converged);
        assert_close(sin_res.x, 1.5 * PI, 1e-7);
        assert_close(sin_res.f_val, -1.0, 1e-9);

        // Degenerate point bracket.
        let deg = brent_min(|x| x * x, 4.0, 4.0, 1e-9, 50).unwrap();
        assert!(deg.converged);
        assert_eq!(deg.x, 4.0);
        assert_eq!(deg.f_val, 16.0);

        // Invalid bounds must fail.
        assert!(brent_min(|x| x, 5.0, 1.0, 1e-9, 50).is_err());
        assert!(brent_min(|x| x, 0.0, 1.0, 0.0, 50).is_err());
    }

    #[test]
    fn brent_root_polynomial_and_validation() {
        let res = brent_root(|x| x * x - 2.0, 0.0, 3.0, 1e-12, 100).unwrap();
        assert!(res.converged);
        assert_close(res.root, std::f64::consts::SQRT_2, 1e-11);
        assert_close(res.f_val, 0.0, 1e-11);

        let cos_res = brent_root(|x| x.cos(), 0.0, 3.0, 1e-12, 100).unwrap();
        assert!(cos_res.converged);
        assert_close(cos_res.root, 0.5 * PI, 1e-11);

        // Unbracketed interval fails.
        assert!(brent_root(|x| x * x + 1.0, -2.0, 2.0, 1e-9, 100).is_err());
    }

    #[test]
    fn convex_hull_2d_square_with_interior_and_collinear() {
        let pts = vec![
            [0.0, 0.0],
            [1.0, 0.0], // collinear
            [2.0, 0.0],
            [2.0, 1.0], // collinear
            [2.0, 2.0],
            [1.0, 1.0], // interior
            [0.0, 2.0],
            [0.0, 0.0], // duplicate
        ];
        let hull = convex_hull_2d(&pts);
        assert_eq!(hull.len(), 4);
        assert_eq!(hull, vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]);

        let vecs: Vec<Vector> = pts.iter().map(|p| Vector::new(p[0], p[1], 5.0)).collect();
        let vhull = convex_hull_2d_vectors(&vecs);
        assert_eq!(vhull.len(), 4);
        assert!(vhull.iter().all(|v| (v.z - 5.0).abs() < 1e-12));
    }

    #[test]
    fn convex_hull_3d_unit_cube_and_interior_point() {
        let pts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5], // interior point excluded from hull
        ];
        let hull = convex_hull_3d(&pts).unwrap();
        assert_eq!(hull.vertices.len(), 8);
        assert_eq!(hull.faces.len(), 12);
        assert_close(hull.area, 6.0, 1e-9);
        assert_close(hull.volume, 1.0, 1e-9);

        // Coplanar points must be rejected.
        let flat = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        assert!(convex_hull_3d(&flat).is_err());
    }

    #[test]
    fn spatial_kdtree_queries_3d_and_2d() {
        let pts = vec![
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(3.0, 4.0, 0.0),
            Vector::new(10.0, 0.0, 0.0),
            Vector::new(1.0, 0.0, 0.0),
        ];
        let tree = SpatialKdTree::from_vectors(&pts);
        assert_eq!(tree.len(), 4);
        assert!(!tree.is_empty());

        let (id, dist) = tree.nearest_vector(Vector::new(0.1, 0.0, 0.0)).unwrap();
        assert_eq!(id, 0);
        assert_close(dist, 0.1, 1e-12);

        let nn = tree.nearest_n(&[0.0, 0.0, 0.0], 2);
        assert_eq!(nn.len(), 2);
        assert_eq!(nn[0].0, 0);
        assert_close(nn[0].1, 0.0, 1e-12);
        assert_eq!(nn[1].0, 3);
        assert_close(nn[1].1, 1.0, 1e-12);

        let within = tree.within_radius_vectors(Vector::ZERO, 5.0);
        assert_eq!(within.len(), 3);
        assert_eq!(within[2].0, 1);
        assert_close(within[2].1, 5.0, 1e-12);

        // Empty tree safety.
        let empty: SpatialKdTree<2> = SpatialKdTree::new();
        assert!(empty.is_empty());
        assert_eq!(empty.nearest_one(&[0.0, 0.0]), None);
        assert!(empty.nearest_n(&[0.0, 0.0], 3).is_empty());
        assert!(empty.within_radius(&[0.0, 0.0], 10.0).is_empty());
    }
}
