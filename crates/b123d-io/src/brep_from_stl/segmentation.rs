//! Mesh segmentation, DBSCAN density clustering, local curvature signatures,
//! connected-component grouping, and curved patch region growth for
//! `brep_from_stl`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use b123d_core::geometry::{BoundBox, Vector};
use b123d_core::{B123dError, Result};

use super::{CylinderPatch, FaceSample, MeshIndexApi, SpherePatch, EPS};

// ---------------------------------------------------------------------------
// Direction & basis helpers
// ---------------------------------------------------------------------------

/// Flip a unit direction into a stable canonical half-space (largest-magnitude
/// component positive), matching upstream `_canonicalize_direction`.
pub fn canonicalize_direction(direction: Vector) -> Result<Vector> {
    let unit = direction.try_normalized()?;
    let coords = [unit.x, unit.y, unit.z];
    let mut max_idx = 0usize;
    let mut max_abs = coords[0].abs();
    for (i, &c) in coords.iter().enumerate().skip(1) {
        if c.abs() > max_abs {
            max_abs = c.abs();
            max_idx = i;
        }
    }
    if coords[max_idx] >= 0.0 {
        Ok(unit)
    } else {
        Ok(-unit)
    }
}

/// Construct an orthonormal `(u, v)` basis lying in the plane perpendicular to
/// unit vector `normal`, matching upstream `_plane_basis`.
pub fn plane_basis(normal: Vector) -> Result<(Vector, Vector)> {
    let n = normal.try_normalized()?;
    let helper = if n.dot(Vector::X).abs() > 0.9 {
        Vector::Y
    } else {
        Vector::X
    };
    let u = n.cross(helper).try_normalized()?;
    let v = n.cross(u).try_normalized()?;
    Ok((u, v))
}

/// Deterministic evenly spaced subset of `values` with at most `max_count` items,
/// matching upstream `_evenly_spaced_subset`.
pub fn evenly_spaced_subset<T: Clone>(values: &[T], max_count: usize) -> Vec<T> {
    if max_count == 0 || values.is_empty() {
        return Vec::new();
    }
    if values.len() <= max_count {
        return values.to_vec();
    }
    if max_count == 1 {
        return vec![values[0].clone()];
    }
    let last_index = values.len() - 1;
    (0..max_count)
        .map(|i| {
            let idx = ((i * last_index) as f64 / ((max_count - 1) as f64)).round() as usize;
            values[idx.min(last_index)].clone()
        })
        .collect()
}

/// Return whether two axis-aligned bounding boxes overlap within `tolerance`.
#[inline]
pub fn bounding_boxes_overlap(box1: &BoundBox, box2: &BoundBox, tolerance: f64) -> bool {
    let (b1_min, b1_max) = (box1.min(), box1.max());
    let (b2_min, b2_max) = (box2.min(), box2.max());
    !(b1_max.x < b2_min.x - tolerance
        || b2_max.x < b1_min.x - tolerance
        || b1_max.y < b2_min.y - tolerance
        || b2_max.y < b1_min.y - tolerance
        || b1_max.z < b2_min.z - tolerance
        || b2_max.z < b1_min.z - tolerance)
}

// ---------------------------------------------------------------------------
// DBSCAN density clustering (exact port of upstream `_dbscan`)
// ---------------------------------------------------------------------------

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Density clustering (DBSCAN) over `K`-dimensional Euclidean points.
///
/// Mirrors upstream `_dbscan`:
/// - A point with at least `min_samples` points within Euclidean distance `<= eps`
///   (including itself) is a core point.
/// - Core points connected by edges of length `<= eps` form clusters numbered in
///   order of their lowest-index core point.
/// - Non-core border points within `eps` of one or more core points join the
///   lowest-numbered neighboring core cluster.
/// - Remaining points are noise and omitted from all clusters.
///
/// Wave 4B `mesh_index::MeshIndex` may use [`dbscan_from_pairs`] together with
/// `kiddo::KdTree` radius queries for large point clouds.
pub fn dbscan_nd<const K: usize>(
    points: &[[f64; K]],
    eps: f64,
    min_samples: usize,
) -> Vec<Vec<usize>> {
    let n = points.len();
    if n < min_samples || min_samples == 0 || !eps.is_finite() || eps < 0.0 {
        return Vec::new();
    }
    let eps_sq = eps * eps;
    let mut pairs = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let mut dist_sq = 0.0;
            for d in 0..K {
                let diff = points[i][d] - points[j][d];
                dist_sq += diff * diff;
            }
            if dist_sq <= eps_sq {
                pairs.push((i, j));
            }
        }
    }
    dbscan_from_pairs(n, &pairs, min_samples)
}

/// Core DBSCAN assembly from precomputed unordered neighbor pairs `(i, j)`
/// (`i != j`, each pair listed once or twice).
///
/// Exported so Wave 4B `mesh_index::MeshIndex` can supply KD-tree neighbor
/// pairs from `kiddo` without duplicating DBSCAN cluster/border assignment logic.
pub fn dbscan_from_pairs(
    point_count: usize,
    pairs: &[(usize, usize)],
    min_samples: usize,
) -> Vec<Vec<usize>> {
    if point_count < min_samples || min_samples == 0 {
        return Vec::new();
    }

    // Deduplicate undirected pairs into canonical (min, max)
    let mut unique_pairs: Vec<(usize, usize)> = pairs
        .iter()
        .filter_map(|&(a, b)| {
            if a == b || a >= point_count || b >= point_count {
                None
            } else if a < b {
                Some((a, b))
            } else {
                Some((b, a))
            }
        })
        .collect();
    unique_pairs.sort_unstable();
    unique_pairs.dedup();

    let mut counts = vec![1usize; point_count];
    for &(a, b) in &unique_pairs {
        counts[a] += 1;
        counts[b] += 1;
    }

    let is_core: Vec<bool> = counts.iter().map(|&c| c >= min_samples).collect();
    if !is_core.iter().any(|&c| c) {
        return Vec::new();
    }

    let mut dsu = DisjointSet::new(point_count);
    for &(a, b) in &unique_pairs {
        if is_core[a] && is_core[b] {
            dsu.union(a, b);
        }
    }

    // Number core components in order of first core point index
    let mut root_to_label: BTreeMap<usize, usize> = BTreeMap::new();
    let mut labels = vec![None::<usize>; point_count];
    for i in 0..point_count {
        if is_core[i] {
            let root = dsu.find(i);
            let next_id = root_to_label.len();
            let label = *root_to_label.entry(root).or_insert(next_id);
            labels[i] = Some(label);
        }
    }

    let cluster_count = root_to_label.len();
    let mut border_label = vec![usize::MAX; point_count];
    for &(a, b) in &unique_pairs {
        if is_core[a] && !is_core[b] {
            if let Some(la) = labels[a] {
                border_label[b] = border_label[b].min(la);
            }
        } else if is_core[b] && !is_core[a] {
            if let Some(lb) = labels[b] {
                border_label[a] = border_label[a].min(lb);
            }
        }
    }

    for i in 0..point_count {
        if labels[i].is_none() && border_label[i] < cluster_count {
            labels[i] = Some(border_label[i]);
        }
    }

    let mut clusters: Vec<Vec<usize>> = vec![Vec::new(); cluster_count];
    for (idx, lbl) in labels.into_iter().enumerate() {
        if let Some(c) = lbl {
            clusters[c].push(idx);
        }
    }
    clusters
}

/// Cluster unit direction vectors whose cosine distance `1 - cos(angle) <= cos_eps`.
///
/// For unit vectors, Euclidean chord length is `sqrt(2 * (1 - cos(angle)))`.
pub fn cluster_unit_vectors(
    vectors: &[Vector],
    cos_eps: f64,
    min_samples: usize,
) -> Vec<Vec<usize>> {
    if vectors.len() < min_samples || cos_eps < 0.0 {
        return Vec::new();
    }
    let pts: Vec<[f64; 3]> = vectors
        .iter()
        .map(|v| {
            let u = v.try_normalized().unwrap_or(Vector::ZERO);
            [u.x, u.y, u.z]
        })
        .collect();
    dbscan_nd(&pts, (2.0 * cos_eps).sqrt(), min_samples)
}

/// Cluster unit vectors using an indexed [`MeshIndexApi::dbscan_points_3d`] backend.
pub fn cluster_unit_vectors_with_index(
    index: &impl MeshIndexApi,
    vectors: &[Vector],
    cos_eps: f64,
    min_samples: usize,
) -> Vec<Vec<usize>> {
    if vectors.len() < min_samples || cos_eps < 0.0 {
        return Vec::new();
    }
    let pts: Vec<[f64; 3]> = vectors
        .iter()
        .map(|v| {
            let u = v.try_normalized().unwrap_or(Vector::ZERO);
            [u.x, u.y, u.z]
        })
        .collect();
    index.dbscan_points_3d(&pts, (2.0 * cos_eps).sqrt(), min_samples)
}

/// Cluster 2D points within Euclidean distance `eps`.
pub fn cluster_points_2d(points: &[[f64; 2]], eps: f64, min_samples: usize) -> Vec<Vec<usize>> {
    if points.len() < min_samples {
        return Vec::new();
    }
    dbscan_nd(points, eps, min_samples)
}

// ---------------------------------------------------------------------------
// Graph traversal, area grouping, and curvature radius signatures
// ---------------------------------------------------------------------------

/// Collect a local face patch via bounded breadth-first search from `seed_index`.
pub fn bfs_patch(
    index: &impl MeshIndexApi,
    seed_index: usize,
    allowed_indices: &BTreeSet<usize>,
    max_depth: usize,
) -> Vec<usize> {
    if !allowed_indices.contains(&seed_index) {
        return Vec::new();
    }
    let mut visited = BTreeSet::new();
    visited.insert(seed_index);
    let mut frontier = VecDeque::new();
    frontier.push_back((seed_index, 0usize));
    let mut patch = Vec::new();

    while let Some((face_idx, depth)) = frontier.pop_front() {
        patch.push(face_idx);
        if depth >= max_depth {
            continue;
        }
        for &neighbor in index.adjacent_faces(face_idx) {
            if visited.contains(&neighbor) || !allowed_indices.contains(&neighbor) {
                continue;
            }
            visited.insert(neighbor);
            frontier.push_back((neighbor, depth + 1));
        }
    }
    patch
}

/// Split `face_indices` into edge-connected components, sorted largest-first.
pub fn connected_face_components(
    index: &impl MeshIndexApi,
    face_indices: &BTreeSet<usize>,
) -> Vec<Vec<usize>> {
    let mut remaining = face_indices.clone();
    let mut components: Vec<Vec<usize>> = Vec::new();

    while let Some(&seed) = remaining.iter().next() {
        remaining.remove(&seed);
        let mut comp = vec![seed];
        let mut stack = vec![seed];
        while let Some(face_idx) = stack.pop() {
            for &neighbor in index.adjacent_faces(face_idx) {
                if remaining.remove(&neighbor) {
                    comp.push(neighbor);
                    stack.push(neighbor);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }

    components.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    components
}

/// Group face indices by approximately equal surface area (`round(area, tol_digits)`),
/// sorted largest-group-first.
pub fn group_indices_by_area(
    index: &impl MeshIndexApi,
    allowed_indices: &BTreeSet<usize>,
    tol_digits: i32,
) -> Vec<Vec<usize>> {
    let scale = 10_f64.powi(tol_digits.max(0));
    let samples = index.face_samples();
    let mut by_area: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for &face_idx in allowed_indices {
        if let Some(sample) = samples.get(face_idx) {
            let key = (sample.area * scale).round() as i64;
            by_area.entry(key).or_default().push(face_idx);
        }
    }
    let mut groups: Vec<Vec<usize>> = by_area.into_values().collect();
    groups.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    groups
}

/// Return the circumradius of three non-collinear 3D points, or `None` if collinear.
pub fn circumradius_from_points(a: Vector, b: Vector, c: Vector) -> Option<f64> {
    let side_a = (b - c).length();
    let side_b = (a - c).length();
    let side_c = (a - b).length();
    let area_twice = (b - a).cross(c - a).length();
    if area_twice <= EPS {
        return None;
    }
    Some((side_a * side_b * side_c) / (2.0 * area_twice))
}

/// Estimate sorted local curvature radii implied by neighboring face centers
/// and shared edge midpoints, matching upstream `_face_radius_signature`.
pub fn face_radius_signature(
    index: &impl MeshIndexApi,
    face_index: usize,
    allowed_indices: &BTreeSet<usize>,
) -> Vec<f64> {
    let samples = index.face_samples();
    let Some(sample) = samples.get(face_index) else {
        return Vec::new();
    };
    let mut estimates = Vec::new();
    for &(neighbor_idx, edge_midpoint) in index.edge_midpoint_neighbors(face_index) {
        if !allowed_indices.contains(&neighbor_idx) {
            continue;
        }
        let neighbor = &samples[neighbor_idx];
        let r = circumradius_from_points(sample.center, neighbor.center, edge_midpoint)
            .unwrap_or(f64::INFINITY);
        estimates.push(r);
    }
    estimates.sort_by(f64::total_cmp);
    estimates
}

/// Measure radius spread `(high - low) / mid` across finite signature values.
pub fn relative_radius_spread(signature: &[f64]) -> f64 {
    let finite: Vec<f64> = signature
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if finite.len() < 3 {
        return f64::INFINITY;
    }
    let low = finite[0];
    let mid = finite[finite.len() / 2];
    let high = *finite.last().unwrap();
    if mid <= EPS {
        return f64::INFINITY;
    }
    (high - low) / mid
}

/// Return connected components of faces whose local radius signatures are
/// approximately isotropic (sphere-like).
pub fn sphere_like_face_components(
    index: &impl MeshIndexApi,
    allowed_indices: &BTreeSet<usize>,
    similarity_tolerance: f64,
) -> Vec<Vec<usize>> {
    let mut sphere_like = BTreeSet::new();
    for &face_idx in allowed_indices {
        let sig = face_radius_signature(index, face_idx, allowed_indices);
        if !sig.is_empty() && relative_radius_spread(&sig) <= similarity_tolerance {
            sphere_like.insert(face_idx);
        }
    }
    connected_face_components(index, &sphere_like)
}

/// Broadly classify faces with anisotropic radius signatures (one flat axial
/// direction and two curved circumferential directions) as cylinder candidates.
pub fn cylinder_like_face_indices(
    index: &impl MeshIndexApi,
    allowed_indices: &BTreeSet<usize>,
    pair_similarity_tolerance: f64,
    anisotropy_ratio_threshold: f64,
) -> BTreeSet<usize> {
    let mut candidates = BTreeSet::new();
    for &face_idx in allowed_indices {
        let sig = face_radius_signature(index, face_idx, allowed_indices);
        let finite: Vec<f64> = sig.into_iter().filter(|v| v.is_finite()).collect();
        if finite.len() < 2 {
            continue;
        }
        if finite.len() == 2 {
            let (low, high) = (finite[0], finite[1]);
            if low <= EPS {
                continue;
            }
            let anisotropy = if high > EPS { high / low } else { 0.0 };
            if anisotropy >= anisotropy_ratio_threshold {
                candidates.insert(face_idx);
            }
            continue;
        }
        let (low, mid, high) = (finite[0], finite[1], finite[2]);
        if low <= EPS || mid <= EPS {
            continue;
        }
        let pair_similarity = (mid - low).abs() / mid;
        let anisotropy = if high > EPS { high / mid } else { 0.0 };
        if pair_similarity <= pair_similarity_tolerance && anisotropy >= anisotropy_ratio_threshold
        {
            candidates.insert(face_idx);
        }
    }
    candidates
}

/// Partition `allowed_indices` into connected components of faces with quantized
/// matching canonical normals (rounded to `normal_digits` decimal places).
pub fn plane_like_face_components(
    index: &impl MeshIndexApi,
    allowed_indices: &BTreeSet<usize>,
    normal_digits: i32,
) -> Vec<Vec<usize>> {
    let scale = 10_f64.powi(normal_digits.max(0));
    let samples = index.face_samples();
    let mut normal_groups: BTreeMap<(i64, i64, i64), BTreeSet<usize>> = BTreeMap::new();

    for &face_idx in allowed_indices {
        if let Some(sample) = samples.get(face_idx) {
            if let Ok(normal) = canonicalize_direction(sample.normal) {
                let key = (
                    (normal.x * scale).round() as i64,
                    (normal.y * scale).round() as i64,
                    (normal.z * scale).round() as i64,
                );
                normal_groups.entry(key).or_default().insert(face_idx);
            }
        }
    }

    let mut components = Vec::new();
    for group in normal_groups.values() {
        components.extend(connected_face_components(index, group));
    }
    components.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    components
}

// ---------------------------------------------------------------------------
// Curved patch region growth
// ---------------------------------------------------------------------------

/// Score how well `sample` matches a [`CylinderPatch`] (`None` if outside tolerance).
pub fn cylinder_face_error(
    sample: &FaceSample,
    patch: &CylinderPatch,
    shape_scale: f64,
) -> Option<f64> {
    let offset = sample.center - patch.axis_point;
    let radial = offset - patch.axis_direction * offset.dot(patch.axis_direction);
    let radial_len = radial.length();
    if radial_len <= EPS {
        return None;
    }
    let radius_error = (radial_len - patch.radius).abs();
    let normal_error = 1.0 - (radial / radial_len).dot(sample.normal).abs();
    let radius_tol = (shape_scale * 0.01).max(patch.radius * 0.02);
    if radius_error > radius_tol || normal_error > 0.03 {
        return None;
    }
    Some(radius_error / radius_tol.max(EPS) + normal_error / 0.03)
}

/// Score how well `sample` matches a [`SpherePatch`] (`None` if outside tolerance).
pub fn sphere_face_error(
    sample: &FaceSample,
    patch: &SpherePatch,
    shape_scale: f64,
) -> Option<f64> {
    let radial = patch.center - sample.center;
    let radial_len = radial.length();
    if radial_len <= EPS {
        return None;
    }
    let radius_error = (radial_len - patch.radius).abs();
    let normal_error = 1.0 - (radial / radial_len).dot(sample.normal).abs();
    let radius_tol = (shape_scale * 0.01).max(patch.radius * 0.02);
    if radius_error > radius_tol || normal_error > 0.03 {
        return None;
    }
    Some(radius_error / radius_tol.max(EPS) + normal_error / 0.03)
}

/// Grow a [`CylinderPatch`] across adjacent compatible faces within `allowed_indices`.
pub fn grow_cylinder_patch(
    index: &impl MeshIndexApi,
    patch: &CylinderPatch,
    allowed_indices: &BTreeSet<usize>,
    shape_scale: f64,
) -> CylinderPatch {
    let samples = index.face_samples();
    let mut claimed: BTreeSet<usize> = patch
        .face_indices
        .intersection(allowed_indices)
        .copied()
        .collect();
    let mut frontier: Vec<usize> = claimed.iter().copied().collect();

    while let Some(face_idx) = frontier.pop() {
        for &neighbor_idx in index.adjacent_faces(face_idx) {
            if claimed.contains(&neighbor_idx) || !allowed_indices.contains(&neighbor_idx) {
                continue;
            }
            if cylinder_face_error(&samples[neighbor_idx], patch, shape_scale).is_some() {
                claimed.insert(neighbor_idx);
                frontier.push(neighbor_idx);
            }
        }
    }

    let mut radii = Vec::new();
    let mut residuals = Vec::new();
    for &idx in &claimed {
        let sample = &samples[idx];
        let offset = sample.center - patch.axis_point;
        let radial = offset - patch.axis_direction * offset.dot(patch.axis_direction);
        let radial_len = radial.length();
        if radial_len <= EPS {
            continue;
        }
        radii.push(radial_len);
        residuals.push(1.0 - (radial / radial_len).dot(sample.normal).abs());
    }

    let radius = if radii.is_empty() {
        patch.radius
    } else {
        radii.iter().sum::<f64>() / radii.len() as f64
    };
    let residual = if residuals.is_empty() {
        patch.residual
    } else {
        residuals.iter().sum::<f64>() / residuals.len() as f64
    };

    CylinderPatch {
        face_indices: claimed,
        axis_point: patch.axis_point,
        axis_direction: patch.axis_direction,
        radius,
        normal_sign: patch.normal_sign,
        residual,
    }
}

/// Grow a [`SpherePatch`] across adjacent compatible faces within `allowed_indices`.
pub fn grow_sphere_patch(
    index: &impl MeshIndexApi,
    patch: &SpherePatch,
    allowed_indices: &BTreeSet<usize>,
    shape_scale: f64,
) -> SpherePatch {
    let samples = index.face_samples();
    let mut claimed: BTreeSet<usize> = patch
        .face_indices
        .intersection(allowed_indices)
        .copied()
        .collect();
    let mut frontier: Vec<usize> = claimed.iter().copied().collect();

    while let Some(face_idx) = frontier.pop() {
        for &neighbor_idx in index.adjacent_faces(face_idx) {
            if claimed.contains(&neighbor_idx) || !allowed_indices.contains(&neighbor_idx) {
                continue;
            }
            if sphere_face_error(&samples[neighbor_idx], patch, shape_scale).is_some() {
                claimed.insert(neighbor_idx);
                frontier.push(neighbor_idx);
            }
        }
    }

    let mut radii = Vec::new();
    let mut residuals = Vec::new();
    for &idx in &claimed {
        let sample = &samples[idx];
        let radial = patch.center - sample.center;
        let radial_len = radial.length();
        if radial_len <= EPS {
            continue;
        }
        radii.push(radial_len);
        residuals.push(1.0 - (radial / radial_len).dot(sample.normal).abs());
    }

    let radius = if radii.is_empty() {
        patch.radius
    } else {
        radii.iter().sum::<f64>() / radii.len() as f64
    };
    let residual = if residuals.is_empty() {
        patch.residual
    } else {
        residuals.iter().sum::<f64>() / residuals.len() as f64
    };

    SpherePatch {
        face_indices: claimed,
        center: patch.center,
        radius,
        residual,
    }
}

/// Helper validating non-empty normal vector without panicking.
pub fn normalize_vector(v: Vector) -> Result<Vector> {
    if v.length() <= EPS {
        return Err(B123dError::invalid_geometry(
            "cannot normalize near-zero vector",
        ));
    }
    v.try_normalized()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brep_from_stl::tests::synthetic_box_mesh;
    use crate::brep_from_stl::BasicMeshIndex;

    #[test]
    fn dbscan_separates_clusters_and_drops_noise() {
        let pts = [
            // Cluster 0
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [0.1, 0.1],
            // Cluster 1
            [10.0, 10.0],
            [10.1, 10.0],
            [10.0, 10.1],
            // Isolated noise
            [50.0, 50.0],
        ];
        let clusters = dbscan_nd(&pts, 0.25, 3);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0], vec![0, 1, 2, 3]);
        assert_eq!(clusters[1], vec![4, 5, 6]);
    }

    #[test]
    fn unit_vector_clustering_groups_parallel_directions() {
        let vecs = vec![
            Vector::new(0.0, 0.0, 1.0),
            Vector::new(0.01, 0.0, 0.99995),
            Vector::new(-0.01, 0.01, 0.9999),
            Vector::new(0.0, -0.01, 0.99995),
            Vector::new(1.0, 0.0, 0.0),
            Vector::new(0.9999, 0.01, 0.0),
            Vector::new(0.9999, -0.01, 0.0),
            Vector::new(0.9998, 0.0, 0.01),
        ];
        let clusters = cluster_unit_vectors(&vecs, 0.02, 4);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0], vec![0, 1, 2, 3]);
        assert_eq!(clusters[1], vec![4, 5, 6, 7]);
    }

    #[test]
    fn plane_components_and_bfs_on_box_mesh() {
        let mesh = synthetic_box_mesh(10.0, 20.0, 30.0);
        let idx = BasicMeshIndex::from_mesh_data(&mesh).unwrap();
        let all: BTreeSet<usize> = (0..idx.face_count()).collect();

        let comps = plane_like_face_components(&idx, &all, 3);
        assert_eq!(comps.len(), 6);
        assert!(comps.iter().all(|c| c.len() == 2));

        let patch_d1 = bfs_patch(&idx, 0, &all, 1);
        // Seed + its 3 neighbors
        assert_eq!(patch_d1.len(), 4);

        let area_groups = group_indices_by_area(&idx, &all, 5);
        // 3 distinct face sizes (10*20, 10*30, 20*30), 4 triangles each
        assert_eq!(area_groups.len(), 3);
        assert!(area_groups.iter().all(|g| g.len() == 4));
    }

    #[test]
    fn circumradius_matches_unit_circle() {
        let r = circumradius_from_points(
            Vector::new(1.0, 0.0, 0.0),
            Vector::new(0.0, 1.0, 0.0),
            Vector::new(-1.0, 0.0, 0.0),
        )
        .unwrap();
        assert!((r - 1.0).abs() < 1e-12);
        assert!(circumradius_from_points(
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(1.0, 0.0, 0.0),
            Vector::new(2.0, 0.0, 0.0),
        )
        .is_none());
    }
}
