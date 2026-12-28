//! Analytic primitive fitting (planes, cylinders, spheres) via `nalgebra` SVD
//! and least-squares solvers, together with multi-stage region detectors and
//! duplicate/equivalence consolidation.

use std::collections::BTreeSet;

use b123d_core::enums::CenterOf;
use b123d_core::geometry::Vector;
use b123d_core::{B123dError, Result};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::Shape;
use nalgebra::{DMatrix, DVector};

use super::segmentation::{
    bfs_patch, bounding_boxes_overlap, canonicalize_direction, circumradius_from_points,
    cluster_points_2d, cluster_unit_vectors, cluster_unit_vectors_with_index,
    cylinder_like_face_indices, evenly_spaced_subset, group_indices_by_area, grow_cylinder_patch,
    grow_sphere_patch, plane_basis, plane_like_face_components, sphere_like_face_components,
};
use super::sewing::{indices_from_sewn_component, sew_faces_into_components};
use super::{
    CylinderPatch, DetectPrimitivesConfig, FaceSample, MeshIndexApi, PlanePatch, SpherePatch, EPS,
};

// ---------------------------------------------------------------------------
// Basic scalar & vector statistics
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn mean_scalar(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

pub(crate) fn median_scalar(values: &[f64]) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let mid = ordered.len() / 2;
    if ordered.len() % 2 == 1 {
        ordered[mid]
    } else {
        0.5 * (ordered[mid - 1] + ordered[mid])
    }
}

pub(crate) fn std_scalar(values: &[f64]) -> f64 {
    let mean = mean_scalar(values);
    let var = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
    var.sqrt()
}

pub(crate) fn mean_vector(vectors: &[Vector]) -> Vector {
    let sum = vectors.iter().copied().fold(Vector::ZERO, |a, b| a + b);
    sum / vectors.len() as f64
}

/// Measure unsigned distances from `points` to a plane `(plane_origin, plane_normal)`.
pub fn plane_point_distances(
    points: &[Vector],
    plane_origin: Vector,
    plane_normal: Vector,
) -> Vec<f64> {
    points
        .iter()
        .map(|&p| (p - plane_origin).dot(plane_normal).abs())
        .collect()
}

/// Return the first non-collinear triplet of points, if any.
pub fn pick_non_collinear_triplet(points: &[Vector]) -> Option<(Vector, Vector, Vector)> {
    let n = points.len();
    if n < 3 {
        return None;
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let ab = points[j] - points[i];
            for k in (j + 1)..n {
                if ab.cross(points[k] - points[i]).length() > EPS {
                    return Some((points[i], points[j], points[k]));
                }
            }
        }
    }
    None
}

/// Intersect two 2D lines expressed as `(point, direction)` pairs.
pub fn intersect_2d_lines(
    point_a: [f64; 2],
    dir_a: [f64; 2],
    point_b: [f64; 2],
    dir_b: [f64; 2],
) -> Option<[f64; 2]> {
    let det = dir_b[0] * dir_a[1] - dir_a[0] * dir_b[1];
    if det.abs() <= EPS {
        return None;
    }
    let dx = point_b[0] - point_a[0];
    let dy = point_b[1] - point_a[1];
    let scale_a = (dir_b[0] * dy - dir_b[1] * dx) / det;
    Some([
        point_a[0] + scale_a * dir_a[0],
        point_a[1] + scale_a * dir_a[1],
    ])
}

// ---------------------------------------------------------------------------
// Plane fitting (`nalgebra` SVD) & detection
// ---------------------------------------------------------------------------

/// Fit a best-fit plane `(centroid, canonical_unit_normal)` to 3D points using
/// `nalgebra` singular value decomposition (SVD).
///
/// Mirrors upstream `_fit_plane_to_points`.
pub fn fit_plane_to_points(points: &[Vector]) -> Result<(Vector, Vector)> {
    if points.len() < 3 {
        return Err(B123dError::invalid_argument(
            "need at least three points to fit a plane",
        ));
    }
    let centroid = mean_vector(points);
    let mut flat = Vec::with_capacity(points.len() * 3);
    for &p in points {
        let d = p - centroid;
        flat.push(d.x);
        flat.push(d.y);
        flat.push(d.z);
    }

    let mat = DMatrix::from_row_slice(points.len(), 3, &flat);
    let svd = mat.svd(false, true);
    let v_t = svd.v_t.ok_or_else(|| {
        B123dError::invalid_geometry("SVD did not produce right singular vectors")
    })?;

    // Explicitly find the smallest singular value index because nalgebra SVD
    // ordering is not guaranteed strictly descending in all edge cases.
    let mut min_idx = 0usize;
    let mut min_sv = svd.singular_values[0];
    for i in 1..svd.singular_values.len() {
        if svd.singular_values[i] < min_sv {
            min_sv = svd.singular_values[i];
            min_idx = i;
        }
    }

    let raw_normal = Vector::new(v_t[(min_idx, 0)], v_t[(min_idx, 1)], v_t[(min_idx, 2)]);
    let normal = canonicalize_direction(raw_normal)?;
    Ok((centroid, normal))
}

/// Fit and validate a [`PlanePatch`] from a candidate set of mesh face indices.
pub fn build_plane_patch(
    index: &impl MeshIndexApi,
    face_indices: &[usize],
    shape_scale: f64,
    plane_tolerance_factor: f64,
    normal_tolerance: f64,
) -> Option<PlanePatch> {
    if face_indices.len() < 2 {
        return None;
    }
    let vertices = index.unique_vertices(face_indices);
    if vertices.len() < 3 {
        return None;
    }

    let (origin, normal) = fit_plane_to_points(&vertices).ok()?;
    let distances = plane_point_distances(&vertices, origin, normal);
    let plane_tol = shape_scale * plane_tolerance_factor;
    if distances.iter().copied().fold(0.0_f64, f64::max) > plane_tol {
        return None;
    }

    let samples = index.face_samples();
    for &idx in face_indices {
        let err = 1.0 - samples[idx].normal.dot(normal).abs();
        if err > normal_tolerance {
            return None;
        }
    }

    let (u_vec, v_vec) = plane_basis(normal).ok()?;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &v in &vertices {
        let delta = v - origin;
        let u = delta.dot(u_vec);
        let vv = delta.dot(v_vec);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(vv);
        v_max = v_max.max(vv);
    }

    let residual = if distances.is_empty() {
        0.0
    } else {
        mean_scalar(&distances)
    };

    Some(PlanePatch {
        face_indices: face_indices.iter().copied().collect(),
        origin,
        normal,
        u_min,
        u_max,
        v_min,
        v_max,
        residual,
    })
}

/// Stage 1: Detect dominant high-confidence planar regions from cleaned OCCT
/// proxy faces (`Shape::clean`).
pub fn detect_planes_from_clean_proxy(
    shape: &Shape,
    index: &impl MeshIndexApi,
    config: &DetectPrimitivesConfig,
) -> Result<Vec<PlanePatch>> {
    let shape_scale = shape
        .bounding_box()
        .map(|b| b.diagonal())
        .unwrap_or_else(|_| index.shape_scale());
    let plane_tol = shape_scale * config.proxy_plane_tolerance_factor;
    let bbox_tol = shape_scale * config.proxy_bbox_tolerance_factor;
    let inside_tol = shape_scale * config.proxy_inside_tolerance_factor;

    let cleaned = shape.deep_copy()?.clean()?;
    let mut proxy_faces = Vec::new();
    for face in cleaned.faces() {
        if face.as_ref().edges().len() >= config.min_proxy_edges {
            proxy_faces.push(face);
        }
    }
    if proxy_faces.is_empty() {
        return Ok(Vec::new());
    }

    let max_area = proxy_faces
        .iter()
        .map(|f| f.area().unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    let min_area = max_area * config.min_proxy_area_ratio;

    let samples = index.face_samples();
    let mut patches = Vec::new();

    for proxy_face in proxy_faces {
        if proxy_face.area().unwrap_or(0.0) < min_area {
            continue;
        }
        let Ok(raw_normal) = proxy_face.normal_at(0.5, 0.5) else {
            continue;
        };
        let Ok(proxy_normal) = canonicalize_direction(raw_normal) else {
            continue;
        };
        let Ok(proxy_center) = proxy_face
            .center_of_mass()
            .or_else(|_| proxy_face.as_ref().center(CenterOf::Geometry))
        else {
            continue;
        };
        let Ok(proxy_bbox) = proxy_face.as_ref().bounding_box() else {
            continue;
        };

        let mut matched_indices = Vec::new();
        let mut distances = Vec::new();
        for sample in samples {
            if 1.0 - sample.normal.dot(proxy_normal).abs() > config.proxy_normal_tolerance {
                continue;
            }
            let dist = (sample.center - proxy_center).dot(proxy_normal).abs();
            if dist > plane_tol {
                continue;
            }
            if !bounding_boxes_overlap(&sample.bbox, &proxy_bbox, bbox_tol) {
                continue;
            }
            if !proxy_face
                .is_inside_2d(sample.center, inside_tol)
                .unwrap_or(false)
            {
                continue;
            }
            matched_indices.push(sample.index);
            distances.push(dist);
        }

        if matched_indices.len() < 2 {
            continue;
        }

        let vertices = index.unique_vertices(&matched_indices);
        let Ok((u_vec, v_vec)) = plane_basis(proxy_normal) else {
            continue;
        };
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for &v in &vertices {
            let delta = v - proxy_center;
            let u = delta.dot(u_vec);
            let vv = delta.dot(v_vec);
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(vv);
            v_max = v_max.max(vv);
        }

        patches.push(PlanePatch {
            face_indices: matched_indices.into_iter().collect(),
            origin: proxy_center,
            normal: proxy_normal,
            u_min,
            u_max,
            v_min,
            v_max,
            residual: mean_scalar(&distances),
        });
    }

    Ok(patches)
}

/// Stage 4: Fallback plane detection grouping connected faces by quantized normal.
pub fn detect_planes_from_normals(
    index: &impl MeshIndexApi,
    blocked_indices: &BTreeSet<usize>,
    config: &DetectPrimitivesConfig,
) -> Vec<PlanePatch> {
    let shape_scale = index.shape_scale();
    let samples = index.face_samples();
    let mut remaining: BTreeSet<usize> = (0..index.face_count())
        .filter(|idx| !blocked_indices.contains(idx))
        .collect();
    let mut patches = Vec::new();

    for component in plane_like_face_components(index, &remaining, config.fallback_normal_digits) {
        let comp: Vec<usize> = component
            .into_iter()
            .filter(|idx| remaining.contains(idx))
            .collect();
        if comp.len() < config.min_plane_component_size {
            continue;
        }
        if comp.len() == 2 {
            let total_area: f64 = comp.iter().map(|&idx| samples[idx].area).sum();
            if total_area < (shape_scale * shape_scale) * config.min_two_face_area_factor {
                continue;
            }
        }
        if let Some(patch) = build_plane_patch(
            index,
            &comp,
            shape_scale,
            config.plane_tolerance_factor,
            config.plane_normal_tolerance,
        ) {
            for &idx in &patch.face_indices {
                remaining.remove(&idx);
            }
            patches.push(patch);
        }
    }

    patches
}

// ---------------------------------------------------------------------------
// Cylinder fitting, validation, merging, and detection
// ---------------------------------------------------------------------------

/// Fit a local [`CylinderPatch`] to a slice of [`FaceSample`]s using pairwise
/// normal cross-product clustering (axis direction) and 2D projected normal
/// intersection clustering (axis center).
pub fn fit_local_cylinder(
    samples: &[FaceSample],
    shape_scale: f64,
    max_pair_face_count: usize,
    max_intersection_face_count: usize,
) -> Option<CylinderPatch> {
    fit_local_cylinder_impl(
        samples,
        shape_scale,
        max_pair_face_count,
        max_intersection_face_count,
        cluster_unit_vectors,
        cluster_points_2d,
    )
}

/// Same as [`fit_local_cylinder`], delegating 3D/2D DBSCAN clustering to
/// `index` (allowing Wave 4B `kiddo`-accelerated clustering).
pub fn fit_local_cylinder_with_index(
    index: &impl MeshIndexApi,
    samples: &[FaceSample],
    shape_scale: f64,
    max_pair_face_count: usize,
    max_intersection_face_count: usize,
) -> Option<CylinderPatch> {
    fit_local_cylinder_impl(
        samples,
        shape_scale,
        max_pair_face_count,
        max_intersection_face_count,
        |vecs, cos_eps, min_s| cluster_unit_vectors_with_index(index, vecs, cos_eps, min_s),
        |pts, eps, min_s| index.dbscan_points_2d(pts, eps, min_s),
    )
}

fn fit_local_cylinder_impl<F3, F2>(
    samples: &[FaceSample],
    shape_scale: f64,
    max_pair_face_count: usize,
    max_intersection_face_count: usize,
    cluster_dirs: F3,
    cluster_pts_2d: F2,
) -> Option<CylinderPatch>
where
    F3: Fn(&[Vector], f64, usize) -> Vec<Vec<usize>>,
    F2: Fn(&[[f64; 2]], f64, usize) -> Vec<Vec<usize>>,
{
    let axis_samples = evenly_spaced_subset(samples, max_pair_face_count);
    let mut pair_indices: Vec<(usize, usize)> = Vec::new();
    let mut cross_dirs: Vec<Vector> = Vec::new();
    for i in 0..axis_samples.len() {
        for j in (i + 1)..axis_samples.len() {
            let cross = axis_samples[i].normal.cross(axis_samples[j].normal);
            if cross.length() <= 1e-3 {
                continue;
            }
            if let Ok(canon) = canonicalize_direction(cross) {
                pair_indices.push((axis_samples[i].index, axis_samples[j].index));
                cross_dirs.push(canon);
            }
        }
    }
    if cross_dirs.is_empty() {
        return None;
    }

    let dir_clusters = cluster_dirs(&cross_dirs, 0.03, 4);
    let best_cluster = dir_clusters.into_iter().max_by_key(|c| c.len())?;

    let mut face_index_set = BTreeSet::new();
    let mut cluster_dirs_vec = Vec::with_capacity(best_cluster.len());
    for &rec_idx in &best_cluster {
        let (a, b) = pair_indices[rec_idx];
        face_index_set.insert(a);
        face_index_set.insert(b);
        cluster_dirs_vec.push(cross_dirs[rec_idx]);
    }
    if face_index_set.len() < 4 {
        return None;
    }

    let face_group: Vec<FaceSample> = samples
        .iter()
        .filter(|s| face_index_set.contains(&s.index))
        .cloned()
        .collect();
    let axis_direction = canonicalize_direction(mean_vector(&cluster_dirs_vec)).ok()?;
    let (u_vec, v_vec) = plane_basis(axis_direction).ok()?;

    let center_samples = evenly_spaced_subset(&face_group, max_intersection_face_count);
    let mut points_2d = Vec::new();
    let mut normals_2d = Vec::new();
    let mut axis_coords = Vec::new();
    for s in &center_samples {
        let nu = s.normal.dot(u_vec);
        let nv = s.normal.dot(v_vec);
        let proj_len = (nu * nu + nv * nv).sqrt();
        if proj_len <= 1e-3 {
            continue;
        }
        points_2d.push([s.center.dot(u_vec), s.center.dot(v_vec)]);
        normals_2d.push([nu / proj_len, nv / proj_len]);
        axis_coords.push(s.center.dot(axis_direction));
    }
    if points_2d.len() < 4 {
        return None;
    }

    let mut intersections_2d = Vec::new();
    for i in 0..points_2d.len() {
        for j in (i + 1)..points_2d.len() {
            if let Some(pt) =
                intersect_2d_lines(points_2d[i], normals_2d[i], points_2d[j], normals_2d[j])
            {
                intersections_2d.push(pt);
            }
        }
    }
    if intersections_2d.len() < 4 {
        return None;
    }

    let pt_clusters = cluster_pts_2d(&intersections_2d, shape_scale * 0.03, 4);
    let best_pt_cluster = pt_clusters.into_iter().max_by_key(|c| c.len())?;
    let cx = best_pt_cluster
        .iter()
        .map(|&i| intersections_2d[i][0])
        .sum::<f64>()
        / best_pt_cluster.len() as f64;
    let cy = best_pt_cluster
        .iter()
        .map(|&i| intersections_2d[i][1])
        .sum::<f64>()
        / best_pt_cluster.len() as f64;

    let axis_point = u_vec * cx + v_vec * cy + axis_direction * mean_scalar(&axis_coords);

    let mut radii = Vec::new();
    let mut residuals = Vec::new();
    let mut signed_alignments = Vec::new();
    for s in &face_group {
        let offset = s.center - axis_point;
        let radial = offset - axis_direction * offset.dot(axis_direction);
        let r_len = radial.length();
        if r_len <= EPS {
            continue;
        }
        let radial_dir = radial / r_len;
        radii.push(r_len);
        let align = radial_dir.dot(s.normal);
        signed_alignments.push(align);
        residuals.push(1.0 - align.abs());
    }
    if radii.is_empty() {
        return None;
    }

    let radius = mean_scalar(&radii);
    if radius <= EPS || radius > shape_scale {
        return None;
    }
    let radius_std = std_scalar(&radii);
    let residual = mean_scalar(&residuals);
    if radius_std / radius.max(EPS) > 0.15 || residual > 0.05 {
        return None;
    }

    let normal_sign = if mean_scalar(&signed_alignments) >= 0.0 {
        1
    } else {
        -1
    };

    Some(CylinderPatch {
        face_indices: face_index_set,
        axis_point,
        axis_direction,
        radius,
        normal_sign,
        residual,
    })
}

/// Validate that support vertices form a clean bounded cylindrical strip with
/// parallel end-cap rings of consistent radius, matching upstream
/// `validate_bounded_cylinder`.
pub fn validate_bounded_cylinder(
    patch: &CylinderPatch,
    vertices: &[Vector],
    shape_scale: f64,
) -> bool {
    const PLANE_TOL_FACTOR: f64 = 0.004;
    const RADIUS_TOL_FACTOR: f64 = 0.01;
    const MIN_BIN_FRACTION: f64 = 0.35;
    const MAX_RADIUS_STD_RATIO: f64 = 0.08;
    const PLANE_PARALLEL_TOL: f64 = 0.02;
    const END_RADIUS_RATIO_TOL: f64 = 0.12;

    if vertices.len() < 6 {
        return false;
    }

    let mut radial_distances = Vec::new();
    for &v in vertices {
        let offset = v - patch.axis_point;
        let radial = offset - patch.axis_direction * offset.dot(patch.axis_direction);
        let r_len = radial.length();
        if r_len > EPS {
            radial_distances.push(r_len);
        }
    }
    if radial_distances.is_empty() {
        return false;
    }

    let radius_tol = (shape_scale * RADIUS_TOL_FACTOR).max(patch.radius * 0.02);
    let radius_mean = mean_scalar(&radial_distances);
    let radius_std = std_scalar(&radial_distances);
    if (radius_mean - patch.radius).abs() > radius_tol {
        return false;
    }
    if radius_std / radius_mean.max(EPS) > MAX_RADIUS_STD_RATIO {
        return false;
    }

    let center = mean_vector(vertices);
    let mut neg_bin = Vec::new();
    let mut pos_bin = Vec::new();
    for &v in vertices {
        if (v - center).dot(patch.axis_direction) < 0.0 {
            neg_bin.push(v);
        } else {
            pos_bin.push(v);
        }
    }
    if neg_bin.len() < 3 || pos_bin.len() < 3 {
        return false;
    }
    let total = vertices.len() as f64;
    if (neg_bin.len() as f64) / total < MIN_BIN_FRACTION
        || (pos_bin.len() as f64) / total < MIN_BIN_FRACTION
    {
        return false;
    }

    let plane_tol = shape_scale * PLANE_TOL_FACTOR;
    let mut end_normals = Vec::with_capacity(2);
    let mut end_radii = Vec::with_capacity(2);
    for bin in [&neg_bin, &pos_bin] {
        let Ok((p_origin, p_normal)) = fit_plane_to_points(bin) else {
            return false;
        };
        let dists = plane_point_distances(bin, p_origin, p_normal);
        let max_d = dists.iter().copied().fold(0.0_f64, f64::max);
        if max_d > plane_tol || mean_scalar(&dists) > 0.5 * plane_tol {
            return false;
        }
        end_normals.push(p_normal);

        let Some((a, b, c)) = pick_non_collinear_triplet(bin) else {
            return false;
        };
        let Some(end_r) = circumradius_from_points(a, b, c) else {
            return false;
        };
        if end_r <= EPS {
            return false;
        }
        end_radii.push(end_r);
    }

    if (end_normals[0].dot(end_normals[1]).abs() - 1.0).abs() > PLANE_PARALLEL_TOL {
        return false;
    }

    let mean_end_radius = mean_scalar(&end_radii);
    if mean_end_radius <= EPS {
        return false;
    }
    let max_end_delta = end_radii
        .iter()
        .map(|&r| (r - mean_end_radius).abs())
        .fold(0.0_f64, f64::max);
    if max_end_delta / mean_end_radius > END_RADIUS_RATIO_TOL {
        return false;
    }

    let max_radial_delta = radial_distances
        .iter()
        .map(|&r| (r - mean_end_radius).abs())
        .fold(0.0_f64, f64::max);
    max_radial_delta / mean_end_radius <= 0.2
}

fn direction_angle_delta(a: Vector, b: Vector) -> f64 {
    let ca = canonicalize_direction(a).unwrap_or(a);
    let cb = canonicalize_direction(b).unwrap_or(b);
    ca.dot(cb).abs().clamp(-1.0, 1.0).acos()
}

fn perpendicular_axis_shift(point_a: Vector, dir_a: Vector, point_b: Vector, dir_b: Vector) -> f64 {
    let ca = canonicalize_direction(dir_a).unwrap_or(dir_a);
    let cb = canonicalize_direction(dir_b).unwrap_or(dir_b);
    let avg = canonicalize_direction(mean_vector(&[ca, cb])).unwrap_or(ca);
    let delta = point_b - point_a;
    (delta - avg * delta.dot(avg)).length()
}

/// Merge cylinder patches that represent the same underlying analytic cylinder.
pub fn merge_equivalent_cylinders(
    index: &impl MeshIndexApi,
    patches: &[CylinderPatch],
    shape_scale: f64,
) -> Vec<CylinderPatch> {
    const AXIS_ANGLE_TOL: f64 = 0.04;
    const AXIS_SHIFT_FACTOR: f64 = 0.015;
    const RADIUS_RATIO_TOL: f64 = 0.12;

    let mut groups: Vec<Vec<&CylinderPatch>> = Vec::new();
    for patch in patches {
        let mut placed = false;
        for group in &mut groups {
            let rep = group[0];
            if direction_angle_delta(rep.axis_direction, patch.axis_direction) <= AXIS_ANGLE_TOL
                && perpendicular_axis_shift(
                    rep.axis_point,
                    rep.axis_direction,
                    patch.axis_point,
                    patch.axis_direction,
                ) <= shape_scale * AXIS_SHIFT_FACTOR
                && (rep.radius - patch.radius).abs() / rep.radius.max(patch.radius).max(EPS)
                    <= RADIUS_RATIO_TOL
            {
                group.push(patch);
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(vec![patch]);
        }
    }

    let samples = index.face_samples();
    let mut merged = Vec::with_capacity(groups.len());
    for group in groups {
        if group.len() == 1 {
            merged.push(group[0].clone());
            continue;
        }
        let mut face_indices = BTreeSet::new();
        for p in &group {
            face_indices.extend(p.face_indices.iter().copied());
        }
        let dirs: Vec<Vector> = group.iter().map(|p| p.axis_direction).collect();
        let pts: Vec<Vector> = group.iter().map(|p| p.axis_point).collect();
        let Ok(axis_direction) = canonicalize_direction(mean_vector(&dirs)) else {
            continue;
        };
        let axis_point = mean_vector(&pts);

        let mut radii = Vec::new();
        let mut residuals = Vec::new();
        for &idx in &face_indices {
            let s = &samples[idx];
            let offset = s.center - axis_point;
            let radial = offset - axis_direction * offset.dot(axis_direction);
            let r_len = radial.length();
            if r_len <= EPS {
                continue;
            }
            radii.push(r_len);
            residuals.push(1.0 - (radial / r_len).dot(s.normal).abs());
        }
        if radii.is_empty() {
            continue;
        }
        let weighted_sign: i64 = group
            .iter()
            .map(|p| (p.normal_sign as i64) * (p.face_indices.len() as i64))
            .sum();
        let residual = if residuals.is_empty() {
            mean_scalar(&group.iter().map(|p| p.residual).collect::<Vec<_>>())
        } else {
            mean_scalar(&residuals)
        };

        merged.push(CylinderPatch {
            face_indices,
            axis_point,
            axis_direction,
            radius: mean_scalar(&radii),
            normal_sign: if weighted_sign >= 0 { 1 } else { -1 },
            residual,
        });
    }

    merged
}

fn cylinder_patch_looks_spherical(
    samples: &[FaceSample],
    cyl: &CylinderPatch,
    shape_scale: f64,
) -> bool {
    const RESIDUAL_FACTOR: f64 = 0.35;
    if let Some(sphere) = fit_local_sphere(samples, shape_scale, 0.2, 0.08) {
        sphere.residual <= cyl.residual * RESIDUAL_FACTOR
    } else {
        false
    }
}

fn finalize_cylinder_patch(
    index: &impl MeshIndexApi,
    patch: &CylinderPatch,
    remaining: &BTreeSet<usize>,
    shape_scale: f64,
    min_component_size: usize,
    require_bounded_validation: bool,
) -> Option<CylinderPatch> {
    let samples = index.face_samples();
    let mut grown = grow_cylinder_patch(index, patch, remaining, shape_scale);
    if grown.face_indices.len() < min_component_size {
        return None;
    }

    let mut grown_samples: Vec<FaceSample> = grown
        .face_indices
        .iter()
        .map(|&idx| samples[idx].clone())
        .collect();
    if let Some(refit) = fit_local_cylinder_with_index(index, &grown_samples, shape_scale, 64, 64) {
        grown = grow_cylinder_patch(index, &refit, remaining, shape_scale);
        if grown.face_indices.len() < min_component_size {
            return None;
        }
        grown_samples = grown
            .face_indices
            .iter()
            .map(|&idx| samples[idx].clone())
            .collect();
    }

    if require_bounded_validation {
        let idxs: Vec<usize> = grown.face_indices.iter().copied().collect();
        let verts = index.unique_vertices(&idxs);
        if !validate_bounded_cylinder(&grown, &verts, shape_scale) {
            return None;
        }
    } else if cylinder_patch_looks_spherical(&grown_samples, &grown, shape_scale) {
        return None;
    }

    Some(grown)
}

/// Stage 3: Detect cylindrical regions via area-grouped sewn components and
/// anisotropic curvature-signature seed BFS patches.
pub fn detect_cylinders(
    index: &impl MeshIndexApi,
    blocked_indices: &BTreeSet<usize>,
    config: &DetectPrimitivesConfig,
) -> Vec<CylinderPatch> {
    let shape_scale = index.shape_scale();
    let samples = index.face_samples();
    let mut remaining: BTreeSet<usize> = (0..index.face_count())
        .filter(|idx| !blocked_indices.contains(idx))
        .collect();
    let mut patches = Vec::new();
    let has_occt = !index.occt_faces().is_empty();

    // Pass 1: Area-grouped connected / sewn components
    for area_group in group_indices_by_area(index, &remaining, config.cylinder_area_tol_digits) {
        let component_index_lists: Vec<Vec<usize>> = if has_occt {
            let group_faces = index.face_set(&area_group);
            sew_faces_into_components(&group_faces, config.sew_tolerance)
                .map(|comps| {
                    comps
                        .iter()
                        .map(|c| indices_from_sewn_component(index, c))
                        .collect()
                })
                .unwrap_or_else(|_| {
                    let set: BTreeSet<usize> = area_group.iter().copied().collect();
                    super::segmentation::connected_face_components(index, &set)
                })
        } else {
            let set: BTreeSet<usize> = area_group.iter().copied().collect();
            super::segmentation::connected_face_components(index, &set)
        };

        for comp_indices in component_index_lists {
            let active: Vec<usize> = comp_indices
                .into_iter()
                .filter(|idx| remaining.contains(idx))
                .collect();
            if active.len() < config.min_cylinder_component_size {
                continue;
            }
            let comp_samples: Vec<FaceSample> =
                active.iter().map(|&idx| samples[idx].clone()).collect();
            let Some(local) =
                fit_local_cylinder_with_index(index, &comp_samples, shape_scale, 64, 64)
            else {
                continue;
            };
            if let Some(finalized) = finalize_cylinder_patch(
                index,
                &local,
                &remaining,
                shape_scale,
                config.min_cylinder_component_size,
                true,
            ) {
                for &idx in &finalized.face_indices {
                    remaining.remove(&idx);
                }
                patches.push(finalized);
            }
        }
    }

    // Pass 2: Anisotropic radius-signature seeds with local BFS patches
    let mut tried_seeds = BTreeSet::new();
    let seeds = cylinder_like_face_indices(
        index,
        &remaining,
        config.cylinder_pair_similarity_tolerance,
        config.cylinder_anisotropy_ratio_threshold,
    );
    for seed_idx in seeds {
        if !remaining.contains(&seed_idx) || !tried_seeds.insert(seed_idx) {
            continue;
        }
        let local_indices = bfs_patch(
            index,
            seed_idx,
            &remaining,
            config.cylinder_local_seed_depth,
        );
        if local_indices.len() < config.min_cylinder_component_size {
            continue;
        }
        let local_samples: Vec<FaceSample> = local_indices
            .iter()
            .map(|&idx| samples[idx].clone())
            .collect();
        let Some(local) = fit_local_cylinder_with_index(index, &local_samples, shape_scale, 64, 64)
        else {
            continue;
        };
        if let Some(finalized) = finalize_cylinder_patch(
            index,
            &local,
            &remaining,
            shape_scale,
            config.min_cylinder_component_size,
            false,
        ) {
            for &idx in &finalized.face_indices {
                remaining.remove(&idx);
            }
            patches.push(finalized);
        }
    }

    merge_equivalent_cylinders(index, &patches, shape_scale)
}

// ---------------------------------------------------------------------------
// Sphere fitting (`nalgebra` SVD least-squares), suppression & detection
// ---------------------------------------------------------------------------

/// Fit a local [`SpherePatch`] to face samples by solving the linearized sphere
/// equation `a*x + b*y + c*z + d = -(x^2 + y^2 + z^2)` via `nalgebra` SVD
/// least-squares.
///
/// Mirrors upstream `fit_local_sphere`.
pub fn fit_local_sphere(
    samples: &[FaceSample],
    shape_scale: f64,
    radius_std_ratio_limit: f64,
    normal_error_limit: f64,
) -> Option<SpherePatch> {
    if samples.len() < 4 {
        return None;
    }

    let n = samples.len();
    let mut a_flat = Vec::with_capacity(n * 4);
    let mut rhs_data = Vec::with_capacity(n);
    for s in samples {
        let (x, y, z) = (s.center.x, s.center.y, s.center.z);
        a_flat.push(x);
        a_flat.push(y);
        a_flat.push(z);
        a_flat.push(1.0);
        rhs_data.push(-(x * x + y * y + z * z));
    }

    let mat = DMatrix::from_row_slice(n, 4, &a_flat);
    let rhs = DVector::from_vec(rhs_data);
    let svd = mat.svd(true, true);

    let max_sv = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    if max_sv <= EPS {
        return None;
    }
    let tol = max_sv * (n.max(4) as f64) * f64::EPSILON * 1e3;
    let rank = svd.singular_values.iter().filter(|&&sv| sv > tol).count();
    if rank < 4 {
        return None;
    }

    let coeffs = svd.solve(&rhs, tol).ok()?;
    let (a, b, c, d) = (coeffs[0], coeffs[1], coeffs[2], coeffs[3]);
    let center = Vector::new(-0.5 * a, -0.5 * b, -0.5 * c);
    let radius_sq = center.dot(center) - d;
    if radius_sq <= EPS {
        return None;
    }

    let mut radii = Vec::with_capacity(n);
    let mut normal_errors = Vec::with_capacity(n);
    for s in samples {
        let radial = center - s.center;
        let r_len = radial.length();
        if r_len <= EPS {
            continue;
        }
        radii.push(r_len);
        normal_errors.push(1.0 - (radial / r_len).dot(s.normal).abs());
    }
    if radii.len() < 4 {
        return None;
    }

    let radius = mean_scalar(&radii);
    if radius <= EPS || radius > shape_scale {
        return None;
    }
    let radius_std = std_scalar(&radii);
    let normal_error = mean_scalar(&normal_errors);
    let residual = radii.iter().map(|&r| (r - radius).abs()).sum::<f64>() / radii.len() as f64;

    if radius_std / radius.max(EPS) > radius_std_ratio_limit {
        return None;
    }
    if normal_error > normal_error_limit {
        return None;
    }

    Some(SpherePatch {
        face_indices: samples.iter().map(|s| s.index).collect(),
        center,
        radius,
        residual,
    })
}

/// Suppress overlapping sphere detections describing the same surface.
pub fn suppress_duplicate_spheres(
    patches: &[SpherePatch],
    center_tolerance: f64,
    radius_ratio_tolerance: f64,
    overlap_ratio_tolerance: f64,
) -> Vec<SpherePatch> {
    let mut ordered: Vec<&SpherePatch> = patches.iter().collect();
    ordered.sort_by(|a, b| {
        a.residual
            .total_cmp(&b.residual)
            .then_with(|| b.face_indices.len().cmp(&a.face_indices.len()))
    });

    let mut kept: Vec<SpherePatch> = Vec::new();
    for patch in ordered {
        let mut is_dup = false;
        for kept_patch in &kept {
            let center_shift = (patch.center - kept_patch.center).length();
            let radius_delta = (patch.radius - kept_patch.radius).abs()
                / patch.radius.max(kept_patch.radius).max(EPS);
            let inter = patch
                .face_indices
                .intersection(&kept_patch.face_indices)
                .count();
            let denom = patch
                .face_indices
                .len()
                .min(kept_patch.face_indices.len())
                .max(1);
            let overlap = inter as f64 / denom as f64;
            if center_shift <= center_tolerance
                && radius_delta <= radius_ratio_tolerance
                && overlap >= overlap_ratio_tolerance
            {
                is_dup = true;
                break;
            }
        }
        if !is_dup {
            kept.push(patch.clone());
        }
    }
    kept
}

/// Stage 2: Detect spherical regions from isotropic radius-signature components.
pub fn detect_spheres(
    index: &impl MeshIndexApi,
    blocked_indices: &BTreeSet<usize>,
    config: &DetectPrimitivesConfig,
) -> Vec<SpherePatch> {
    let shape_scale = index.shape_scale();
    let samples = index.face_samples();
    let mut remaining: BTreeSet<usize> = (0..index.face_count())
        .filter(|idx| !blocked_indices.contains(idx))
        .collect();
    let mut patches = Vec::new();
    let has_occt = !index.occt_faces().is_empty();

    for radius_group in
        sphere_like_face_components(index, &remaining, config.sphere_similarity_tolerance)
    {
        let component_index_lists: Vec<Vec<usize>> = if has_occt {
            let group_faces = index.face_set(&radius_group);
            sew_faces_into_components(&group_faces, config.sew_tolerance)
                .map(|comps| {
                    comps
                        .iter()
                        .map(|c| indices_from_sewn_component(index, c))
                        .collect()
                })
                .unwrap_or_else(|_| vec![radius_group.clone()])
        } else {
            vec![radius_group]
        };

        for comp_indices in component_index_lists {
            let active: Vec<usize> = comp_indices
                .into_iter()
                .filter(|idx| remaining.contains(idx))
                .collect();
            if active.len() < config.min_sphere_component_size {
                continue;
            }
            let comp_samples: Vec<FaceSample> =
                active.iter().map(|&idx| samples[idx].clone()).collect();
            let Some(local) = fit_local_sphere(&comp_samples, shape_scale, 0.2, 0.08) else {
                continue;
            };
            let grown = grow_sphere_patch(index, &local, &remaining, shape_scale);
            if grown.face_indices.len() < config.min_sphere_component_size {
                continue;
            }
            for &idx in &grown.face_indices {
                remaining.remove(&idx);
            }
            patches.push(grown);
        }
    }

    suppress_duplicate_spheres(&patches, shape_scale * 0.03, 0.1, 0.5)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use b123d_core::geometry::BoundBox;

    use super::*;
    use crate::brep_from_stl::{BasicMeshIndex, MeshData, Triangle};

    #[test]
    fn svd_plane_fitting_recovers_tilted_plane() {
        let true_normal = Vector::new(1.0, 2.0, 3.0).try_normalized().unwrap();
        let (u, v) = plane_basis(true_normal).unwrap();
        let origin = Vector::new(4.0, -2.0, 7.0);

        let mut pts = Vec::new();
        for i in -2..=2 {
            for j in -2..=2 {
                pts.push(origin + u * (i as f64 * 1.5) + v * (j as f64 * 2.0));
            }
        }
        let (centroid, normal) = fit_plane_to_points(&pts).unwrap();
        assert!((centroid - origin).length() < 1e-12);
        assert!((normal.dot(true_normal).abs() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cylinder_fitting_recovers_axis_and_radius() {
        let radius = 5.0;
        let axis_origin = Vector::new(3.0, -4.0, 0.0);
        let n_seg = 24usize;
        let mut samples = Vec::new();
        for i in 0..n_seg {
            let theta = TAU * (i as f64) / (n_seg as f64);
            let dir = Vector::new(theta.cos(), theta.sin(), 0.0);
            let z = if i % 2 == 0 { 2.0 } else { 8.0 };
            let center = axis_origin + dir * radius + Vector::new(0.0, 0.0, z);
            samples.push(FaceSample {
                index: i,
                center,
                normal: dir,
                area: 1.0,
                vertices: vec![center],
                bbox: BoundBox::from_min_max(center, center),
            });
        }

        let patch = fit_local_cylinder(&samples, 30.0, 64, 64).expect("cylinder fit");
        assert!((patch.axis_direction.dot(Vector::Z).abs() - 1.0).abs() < 1e-6);
        assert!((patch.radius - radius).abs() < 1e-6);
        assert!((patch.axis_point.x - 3.0).abs() < 1e-6);
        assert!((patch.axis_point.y + 4.0).abs() < 1e-6);
        assert_eq!(patch.normal_sign, 1);
    }

    #[test]
    fn sphere_svd_least_squares_recovers_center_and_radius() {
        let true_center = Vector::new(-2.5, 3.5, 6.0);
        let true_radius = 4.25;
        let mut samples = Vec::new();
        let mut idx = 0usize;
        for lat in 1..6 {
            let phi = PI * (lat as f64) / 6.0;
            for lon in 0..10 {
                let theta = TAU * (lon as f64) / 10.0;
                let n = Vector::new(phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos());
                let c = true_center + n * true_radius;
                samples.push(FaceSample {
                    index: idx,
                    center: c,
                    normal: n,
                    area: 1.0,
                    vertices: vec![c],
                    bbox: BoundBox::from_min_max(c, c),
                });
                idx += 1;
            }
        }

        let patch = fit_local_sphere(&samples, 25.0, 0.2, 0.08).expect("sphere fit");
        assert!((patch.center - true_center).length() < 1e-9);
        assert!((patch.radius - true_radius).abs() < 1e-9);
        assert!(patch.residual < 1e-9);
    }

    #[test]
    fn detect_cylinders_on_synthetic_cylinder_mesh() {
        let radius = 4.0;
        let height = 12.0;
        let n_seg = 24usize;
        let mut verts = Vec::with_capacity(2 * n_seg);
        for i in 0..n_seg {
            let a = TAU * (i as f64) / (n_seg as f64);
            verts.push(Vector::new(radius * a.cos(), radius * a.sin(), 0.0));
        }
        for i in 0..n_seg {
            let a = TAU * (i as f64) / (n_seg as f64);
            verts.push(Vector::new(radius * a.cos(), radius * a.sin(), height));
        }
        let mut tris = Vec::with_capacity(2 * n_seg);
        for i in 0..n_seg {
            let next = (i + 1) % n_seg;
            let b0 = i;
            let b1 = next;
            let t0 = n_seg + i;
            let t1 = n_seg + next;
            tris.push(Triangle::new(b0, b1, t1));
            tris.push(Triangle::new(b0, t1, t0));
        }

        let mesh = MeshData::new(verts, tris);
        let idx = BasicMeshIndex::from_mesh_data(&mesh).unwrap();
        let cyls = detect_cylinders(&idx, &BTreeSet::new(), &DetectPrimitivesConfig::default());
        assert_eq!(cyls.len(), 1);
        assert!((cyls[0].radius - radius).abs() < 0.2);
        assert!((cyls[0].axis_direction.dot(Vector::Z).abs() - 1.0).abs() < 1e-3);
        assert_eq!(cyls[0].face_indices.len(), 2 * n_seg);
    }
}
