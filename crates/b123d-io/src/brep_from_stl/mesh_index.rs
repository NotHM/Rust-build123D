//! `kiddo`-accelerated spatial and topological mesh index plus STL loading
//! helpers for `brep_from_stl`.
//!
//! Ports upstream `build123d.brep_from_stl.MeshIndex` backed by
//! `kiddo::KdTree` (`v4`, [`SquaredEuclidean`]) wrapped in an internal
//! `SafeKdTree` that deterministically breaks ties on coplanar or bit-identical
//! points (preventing `kiddo`'s fixed-bucket-size panic while still filtering
//! against exact unperturbed coordinates), reusing
//! [`super::segmentation::dbscan_from_pairs`] and
//! [`super::build_adjacency_tables`] without duplicating core logic.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use b123d_core::enums::CenterOf;
use b123d_core::geometry::{BoundBox, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{Face, Shape};
use kiddo::{KdTree, SquaredEuclidean};

use super::segmentation::dbscan_from_pairs;
use super::sewing::sew_primitives_to_solid;
use super::{
    build_adjacency_tables, canonical_edge_key, canonical_face_key, detect_primitives_with_index,
    rounded_vertex_key, DetectPrimitivesConfig, DetectPrimitivesResult, EdgeKey, FaceKey,
    FaceSample, MeshData, MeshIndexApi, Triangle, VertexKey,
};

/// Compute the slightly inflated squared radius required because `kiddo` v4's
/// `within` / `within_unsorted` predicates check strict `<` instead of `<=`.
#[inline]
fn closed_ball_query_radius_sq(radius_sq: f64) -> f64 {
    if radius_sq <= 0.0 {
        f64::MIN_POSITIVE
    } else {
        let inflated = radius_sq * (1.0 + 1e-12);
        if inflated.is_finite() {
            inflated
        } else {
            f64::MAX
        }
    }
}

/// Distinct odd 64-bit multipliers used per axis to deterministically jitter
/// inserted `kiddo::KdTree` coordinates so arbitrarily many coplanar or
/// bit-identical points never collide in a single fixed-size bucket (`B = 32`).
const JITTER_ODD_PRIMES: [u64; 3] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
];

/// Compute exact squared Euclidean distance between two `K`-dimensional points.
#[inline]
fn exact_dist_sq<const K: usize>(a: &[f64; K], b: &[f64; K]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// Wrapper around `kiddo::KdTree<f64, K>` that avoids `kiddo` v4's fixed
/// bucket-size panic on >32 coplanar or identical points by storing a
/// deterministically jittered copy in the tree while preserving exact
/// unperturbed coordinates for final distance filtering and sorting.
#[derive(Debug, Clone)]
struct SafeKdTree<const K: usize> {
    tree: KdTree<f64, K>,
    points: Vec<[f64; K]>,
    ids: Vec<usize>,
    max_shift: f64,
}

impl<const K: usize> SafeKdTree<K> {
    /// Build a `SafeKdTree` from finite points paired with caller item IDs.
    fn from_points_and_ids(raw_points: &[[f64; K]], raw_ids: &[usize]) -> Self {
        debug_assert_eq!(raw_points.len(), raw_ids.len());
        let mut tree = KdTree::new();
        let mut points = Vec::with_capacity(raw_points.len());
        let mut ids = Vec::with_capacity(raw_ids.len());
        let mut max_shift = 0.0_f64;

        for (pt, &orig_id) in raw_points.iter().zip(raw_ids.iter()) {
            if !pt.iter().all(|c| c.is_finite()) {
                continue;
            }
            let slot = points.len();
            let mut jittered = *pt;
            for (d, coord) in jittered.iter_mut().enumerate() {
                let prime = JITTER_ODD_PRIMES[d % JITTER_ODD_PRIMES.len()]
                    .wrapping_add((d as u64).wrapping_mul(2));
                let h = ((orig_id as u64).wrapping_add(1).wrapping_mul(prime)) as f64
                    / (u64::MAX as f64);
                let step = pt[d].abs().max(1.0) * 1e-11;
                *coord = pt[d] + (2.0 * h - 1.0) * step;
            }
            let shift = exact_dist_sq(&jittered, pt).sqrt();
            if shift.is_finite() {
                max_shift = max_shift.max(shift);
            }
            tree.add(&jittered, slot as u64);
            points.push(*pt);
            ids.push(orig_id);
        }

        Self {
            tree,
            points,
            ids,
            max_shift,
        }
    }

    /// Build a `SafeKdTree` keyed by each point's slice index.
    fn from_points(raw_points: &[[f64; K]]) -> Self {
        let raw_ids: Vec<usize> = (0..raw_points.len()).collect();
        Self::from_points_and_ids(raw_points, &raw_ids)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Return all `(id, exact_euclidean_distance)` pairs within closed
    /// Euclidean `radius` of `query`, sorted nearest-first.
    fn within_radius(&self, query: &[f64; K], radius: f64) -> Vec<(usize, f64)> {
        if self.is_empty() || !radius.is_finite() || radius < 0.0 {
            return Vec::new();
        }
        if !query.iter().all(|c| c.is_finite()) {
            return Vec::new();
        }
        let r_sq = radius * radius;
        let query_r = radius + self.max_shift;
        let query_r_sq = closed_ball_query_radius_sq(query_r * query_r);
        let mut hits: Vec<(usize, f64)> = self
            .tree
            .within_unsorted::<SquaredEuclidean>(query, query_r_sq)
            .into_iter()
            .filter_map(|nn| {
                let slot = nn.item as usize;
                let dist_sq = exact_dist_sq(&self.points[slot], query);
                if dist_sq <= r_sq {
                    Some((self.ids[slot], dist_sq.sqrt()))
                } else {
                    None
                }
            })
            .collect();
        hits.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        hits
    }

    /// Return up to `k` nearest `(id, exact_euclidean_distance)` pairs to
    /// `query`, ordered nearest-first.
    fn k_nearest(&self, query: &[f64; K], k: usize) -> Vec<(usize, f64)> {
        let avail = self.points.len();
        if avail == 0 || k == 0 || !query.iter().all(|c| c.is_finite()) {
            return Vec::new();
        }
        let qty = k.min(avail);
        let approx = self.tree.nearest_n::<SquaredEuclidean>(query, qty);
        let Some(last) = approx.last() else {
            return Vec::new();
        };
        let r_bound = last.distance.sqrt() + 2.0 * self.max_shift;
        let query_r_sq = closed_ball_query_radius_sq(r_bound * r_bound);
        let mut candidates: Vec<(usize, f64)> = self
            .tree
            .within_unsorted::<SquaredEuclidean>(query, query_r_sq)
            .into_iter()
            .map(|nn| {
                let slot = nn.item as usize;
                (
                    self.ids[slot],
                    exact_dist_sq(&self.points[slot], query).sqrt(),
                )
            })
            .collect();
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        candidates.truncate(qty);
        candidates
    }

    /// Return `(id, exact_euclidean_distance)` for the single nearest stored
    /// point to `query`, or `None` if empty.
    #[inline]
    fn nearest_one(&self, query: &[f64; K]) -> Option<(usize, f64)> {
        self.k_nearest(query, 1).into_iter().next()
    }
}

/// Run DBSCAN density clustering over `K`-dimensional Euclidean points using
/// `kiddo::KdTree` radius queries (via `SafeKdTree`) and [`dbscan_from_pairs`].
///
/// Mirrors upstream `build123d.brep_from_stl._dbscan` (`cKDTree.query_pairs`).
pub fn dbscan_kdtree<const K: usize>(
    points: &[[f64; K]],
    eps: f64,
    min_samples: usize,
) -> Vec<Vec<usize>> {
    let n = points.len();
    if n < min_samples || min_samples == 0 || !eps.is_finite() || eps < 0.0 {
        return Vec::new();
    }
    let safe_tree = SafeKdTree::from_points(points);
    if safe_tree.points.len() < min_samples {
        return Vec::new();
    }

    let eps_sq = eps * eps;
    let query_r = eps + safe_tree.max_shift;
    let query_r_sq = closed_ball_query_radius_sq(query_r * query_r);

    let mut pairs = Vec::new();
    for (slot_i, pt) in safe_tree.points.iter().enumerate() {
        let orig_i = safe_tree.ids[slot_i];
        for nn in safe_tree
            .tree
            .within_unsorted::<SquaredEuclidean>(pt, query_r_sq)
        {
            let slot_j = nn.item as usize;
            let orig_j = safe_tree.ids[slot_j];
            if orig_j > orig_i && exact_dist_sq(&safe_tree.points[slot_j], pt) <= eps_sq {
                pairs.push((orig_i, orig_j));
            }
        }
    }

    dbscan_from_pairs(n, &pairs, min_samples)
}

/// KD-tree-accelerated spatial and topological mesh index for `brep_from_stl`.
///
/// Indexes face centroids and deduplicated mesh vertices with
/// `kiddo::KdTree<f64, 3>` ([`SquaredEuclidean`]) wrapped in an internal
/// tie-breaking `SafeKdTree`, and overrides [`MeshIndexApi::dbscan_points_3d`]
/// and [`MeshIndexApi::dbscan_points_2d`] with [`dbscan_kdtree`].
#[derive(Debug, Clone)]
pub struct MeshIndex {
    faces: Vec<Face>,
    samples: Vec<FaceSample>,
    face_key_lookup: HashMap<FaceKey, usize>,
    adjacency: Vec<Vec<usize>>,
    edge_midpoints: Vec<Vec<(usize, Vector)>>,
    center_tree: SafeKdTree<3>,
    vertex_tree: SafeKdTree<3>,
    unique_verts: Vec<Vector>,
    bbox: BoundBox,
}

impl MeshIndex {
    /// Assemble spatial KD-trees and topological adjacency tables from built
    /// face samples and edge maps.
    fn finalize(
        faces: Vec<Face>,
        samples: Vec<FaceSample>,
        face_key_lookup: HashMap<FaceKey, usize>,
        edge_to_faces: &HashMap<EdgeKey, (Vec<usize>, Vector)>,
        bbox: BoundBox,
    ) -> Self {
        let (adjacency, edge_midpoints) = build_adjacency_tables(samples.len(), edge_to_faces);

        let mut center_points = Vec::with_capacity(samples.len());
        let mut center_ids = Vec::with_capacity(samples.len());
        let mut unique_map: BTreeMap<VertexKey, Vector> = BTreeMap::new();
        for sample in &samples {
            center_points.push([sample.center.x, sample.center.y, sample.center.z]);
            center_ids.push(sample.index);
            for &v in &sample.vertices {
                unique_map.entry(rounded_vertex_key(v)).or_insert(v);
            }
        }
        let center_tree = SafeKdTree::from_points_and_ids(&center_points, &center_ids);

        let unique_verts: Vec<Vector> = unique_map.into_values().collect();
        let vertex_points: Vec<[f64; 3]> = unique_verts.iter().map(|v| [v.x, v.y, v.z]).collect();
        let vertex_tree = SafeKdTree::from_points(&vertex_points);

        Self {
            faces,
            samples,
            face_key_lookup,
            adjacency,
            edge_midpoints,
            center_tree,
            vertex_tree,
            unique_verts,
            bbox,
        }
    }

    /// Build a [`MeshIndex`] from all topological faces of an OCCT [`Shape`].
    pub fn from_shape(shape: &Shape) -> Result<Self> {
        let faces: Vec<Face> = shape.faces().into_iter().collect();
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry(
                "cannot index mesh: shape contains no faces",
            ));
        }

        let mut samples = Vec::with_capacity(faces.len());
        let mut face_key_lookup = HashMap::with_capacity(faces.len());
        let mut edge_to_faces: HashMap<EdgeKey, (Vec<usize>, Vector)> = HashMap::new();
        let mut all_points = Vec::new();

        for (index, face) in faces.iter().enumerate() {
            let verts: Vec<Vector> = face
                .as_ref()
                .vertices()
                .iter()
                .map(|v| v.center())
                .collect();
            let center = face
                .center_of_mass()
                .or_else(|_| face.as_ref().center(CenterOf::Geometry))
                .unwrap_or_else(|_| {
                    if verts.is_empty() {
                        Vector::ZERO
                    } else {
                        verts.iter().copied().fold(Vector::ZERO, |a, b| a + b)
                            / (verts.len() as f64)
                    }
                });
            let normal = face
                .normal_at(0.5, 0.5)
                .and_then(|n| n.try_normalized())
                .or_else(|_| {
                    if verts.len() >= 3 {
                        (verts[1] - verts[0])
                            .cross(verts[2] - verts[0])
                            .try_normalized()
                    } else {
                        Err(B123dError::invalid_geometry("degenerate face"))
                    }
                })
                .unwrap_or(Vector::Z);
            let area = face.area().unwrap_or_else(|_| face.as_ref().area());
            let bbox = face.as_ref().bounding_box().unwrap_or_else(|_| {
                if verts.is_empty() {
                    BoundBox::from_min_max(center, center)
                } else {
                    BoundBox::from_points(verts.iter().copied())
                }
            });

            all_points.extend(verts.iter().copied());
            face_key_lookup.insert(canonical_face_key(&verts), index);

            for edge in face.as_ref().edges() {
                let ev: Vec<Vector> = edge
                    .as_ref()
                    .vertices()
                    .iter()
                    .map(|v| v.center())
                    .collect();
                if ev.len() >= 2 {
                    let key = canonical_edge_key(ev[0], ev[1]);
                    let mid = (ev[0] + ev[1]) * 0.5;
                    let entry = edge_to_faces
                        .entry(key)
                        .or_insert_with(|| (Vec::new(), mid));
                    if !entry.0.contains(&index) {
                        entry.0.push(index);
                    }
                }
            }

            samples.push(FaceSample {
                index,
                center,
                normal,
                area,
                vertices: verts,
                bbox,
            });
        }

        let bbox = shape.bounding_box().unwrap_or_else(|_| {
            if all_points.is_empty() {
                BoundBox::from_min_max(Vector::ZERO, Vector::ZERO)
            } else {
                BoundBox::from_points(all_points)
            }
        });

        Ok(Self::finalize(
            faces,
            samples,
            face_key_lookup,
            &edge_to_faces,
            bbox,
        ))
    }

    /// Build a [`MeshIndex`] from pure-data [`MeshData`] (no OCCT face handles).
    pub fn from_mesh_data(mesh: &MeshData) -> Result<Self> {
        if mesh.triangles.is_empty() {
            return Err(B123dError::invalid_geometry(
                "cannot index mesh: MeshData contains no triangles",
            ));
        }

        let mut samples = Vec::with_capacity(mesh.triangles.len());
        let mut face_key_lookup = HashMap::with_capacity(mesh.triangles.len());
        let mut edge_to_faces: HashMap<EdgeKey, (Vec<usize>, Vector)> = HashMap::new();

        for (raw_idx, _) in mesh.triangles.iter().enumerate() {
            let Some([v0, v1, v2]) = mesh.triangle_vertices(raw_idx) else {
                continue;
            };
            let Some((normal, area)) = mesh.triangle_normal_and_area(raw_idx) else {
                continue;
            };
            let index = samples.len();
            let center = (v0 + v1 + v2) / 3.0;
            let verts = vec![v0, v1, v2];
            let bbox = BoundBox::from_points([v0, v1, v2]);
            face_key_lookup.insert(canonical_face_key(&verts), index);

            for &(a, b) in &[(v0, v1), (v1, v2), (v2, v0)] {
                let key = canonical_edge_key(a, b);
                let mid = (a + b) * 0.5;
                let entry = edge_to_faces
                    .entry(key)
                    .or_insert_with(|| (Vec::new(), mid));
                if !entry.0.contains(&index) {
                    entry.0.push(index);
                }
            }

            samples.push(FaceSample {
                index,
                center,
                normal,
                area,
                vertices: verts,
                bbox,
            });
        }

        if samples.is_empty() {
            return Err(B123dError::invalid_geometry(
                "all triangles in MeshData are degenerate",
            ));
        }

        Ok(Self::finalize(
            Vec::new(),
            samples,
            face_key_lookup,
            &edge_to_faces,
            mesh.bounding_box(),
        ))
    }

    /// Build a [`MeshIndex`] from raw triangle vertex triples, deduplicating
    /// shared vertices via [`rounded_vertex_key`] so edge adjacency is intact.
    pub fn from_triangles(triangles: &[[Vector; 3]]) -> Result<Self> {
        if triangles.is_empty() {
            return Err(B123dError::invalid_geometry(
                "cannot index mesh: triangle slice is empty",
            ));
        }
        let mesh = mesh_data_from_triangles(triangles);
        Self::from_mesh_data(&mesh)
    }

    /// Return all `(face_index, euclidean_distance)` pairs whose centroids lie
    /// within closed Euclidean `radius` of `point`, sorted nearest-first.
    #[inline]
    pub fn face_centers_within_radius(&self, point: Vector, radius: f64) -> Vec<(usize, f64)> {
        self.center_tree
            .within_radius(&[point.x, point.y, point.z], radius)
    }

    /// Return `(face_index, euclidean_distance)` for the face centroid nearest
    /// to `point`, or `None` if the index is empty.
    #[inline]
    pub fn nearest_face_center(&self, point: Vector) -> Option<(usize, f64)> {
        self.center_tree.nearest_one(&[point.x, point.y, point.z])
    }

    /// Return up to `k` nearest `(face_index, euclidean_distance)` pairs to
    /// `point`, sorted nearest-first.
    #[inline]
    pub fn k_nearest_face_centers(&self, point: Vector, k: usize) -> Vec<(usize, f64)> {
        self.center_tree.k_nearest(&[point.x, point.y, point.z], k)
    }

    /// Return all `(unique_vertex_index, euclidean_distance)` pairs within
    /// closed Euclidean `radius` of `point`, sorted nearest-first.
    #[inline]
    pub fn vertices_within_radius(&self, point: Vector, radius: f64) -> Vec<(usize, f64)> {
        self.vertex_tree
            .within_radius(&[point.x, point.y, point.z], radius)
    }

    /// Return `(unique_vertex_index, euclidean_distance)` for the deduplicated
    /// vertex nearest to `point`, or `None` if empty.
    #[inline]
    pub fn nearest_vertex(&self, point: Vector) -> Option<(usize, f64)> {
        self.vertex_tree.nearest_one(&[point.x, point.y, point.z])
    }

    /// Deduplicated mesh vertices aligned with the IDs returned by
    /// [`Self::vertices_within_radius`] and [`Self::nearest_vertex`].
    #[inline]
    pub fn all_unique_vertices(&self) -> &[Vector] {
        &self.unique_verts
    }

    /// Borrow the underlying face-centroid `kiddo::KdTree`.
    #[inline]
    pub fn face_center_tree(&self) -> &KdTree<f64, 3> {
        &self.center_tree.tree
    }

    /// Borrow the underlying deduplicated-vertex `kiddo::KdTree`.
    #[inline]
    pub fn vertex_tree(&self) -> &KdTree<f64, 3> {
        &self.vertex_tree.tree
    }
}

impl MeshIndexApi for MeshIndex {
    #[inline]
    fn face_count(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    fn face_samples(&self) -> &[FaceSample] {
        &self.samples
    }

    #[inline]
    fn occt_faces(&self) -> &[Face] {
        &self.faces
    }

    #[inline]
    fn bounding_box(&self) -> BoundBox {
        self.bbox
    }

    #[inline]
    fn adjacent_faces(&self, face_index: usize) -> &[usize] {
        self.adjacency
            .get(face_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    fn edge_midpoint_neighbors(&self, face_index: usize) -> &[(usize, Vector)] {
        self.edge_midpoints
            .get(face_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    fn lookup_face_key(&self, key: &[VertexKey]) -> Option<usize> {
        self.face_key_lookup.get(key).copied()
    }

    fn dbscan_points_3d(
        &self,
        points: &[[f64; 3]],
        eps: f64,
        min_samples: usize,
    ) -> Vec<Vec<usize>> {
        dbscan_kdtree(points, eps, min_samples)
    }

    fn dbscan_points_2d(
        &self,
        points: &[[f64; 2]],
        eps: f64,
        min_samples: usize,
    ) -> Vec<Vec<usize>> {
        dbscan_kdtree(points, eps, min_samples)
    }
}

// ---------------------------------------------------------------------------
// STL triangle-soup & file/byte loading helpers
// ---------------------------------------------------------------------------

/// Weld raw triangle vertex triples into an indexed [`MeshData`] using
/// [`rounded_vertex_key`].
pub fn mesh_data_from_triangles(triangles: &[[Vector; 3]]) -> MeshData {
    let mut vertex_map: HashMap<VertexKey, usize> = HashMap::new();
    let mut vertices: Vec<Vector> = Vec::new();
    let mut indexed_tris: Vec<Triangle> = Vec::with_capacity(triangles.len());

    for &[v0, v1, v2] in triangles {
        let mut idx = [0usize; 3];
        for (slot, v) in idx.iter_mut().zip([v0, v1, v2]) {
            let key = rounded_vertex_key(v);
            *slot = *vertex_map.entry(key).or_insert_with(|| {
                let id = vertices.len();
                vertices.push(v);
                id
            });
        }
        indexed_tris.push(Triangle::new(idx[0], idx[1], idx[2]));
    }

    MeshData::new(vertices, indexed_tris)
}

/// Read an STL binary byte buffer (80-byte header + u32 LE count + 50 B/tri).
fn parse_binary_stl(bytes: &[u8]) -> Result<Vec<[Vector; 3]>> {
    if bytes.len() < 84 {
        return Err(B123dError::invalid_argument(
            "binary STL buffer is shorter than 84-byte header",
        ));
    }
    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let expected_len = 84usize
        .checked_add(tri_count.checked_mul(50).ok_or_else(|| {
            B123dError::invalid_argument("binary STL triangle count overflows usize")
        })?)
        .ok_or_else(|| B123dError::invalid_argument("binary STL length overflows usize"))?;
    if bytes.len() < expected_len {
        return Err(B123dError::invalid_argument(format!(
            "truncated binary STL buffer: expected {expected_len} bytes for {tri_count} triangles, got {}",
            bytes.len()
        )));
    }
    if tri_count == 0 {
        return Err(B123dError::invalid_geometry(
            "STL buffer contains no triangles",
        ));
    }

    let read_f32 = |offset: usize| -> f64 {
        f32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as f64
    };

    let mut tris = Vec::with_capacity(tri_count);
    for i in 0..tri_count {
        // Skip 12-byte facet normal; MeshData recomputes normalized face normals.
        let base = 84 + i * 50 + 12;
        let v0 = Vector::new(read_f32(base), read_f32(base + 4), read_f32(base + 8));
        let v1 = Vector::new(
            read_f32(base + 12),
            read_f32(base + 16),
            read_f32(base + 20),
        );
        let v2 = Vector::new(
            read_f32(base + 24),
            read_f32(base + 28),
            read_f32(base + 32),
        );
        tris.push([v0, v1, v2]);
    }
    Ok(tris)
}

/// Read an ASCII STL text payload into raw triangle vertex triples.
fn parse_ascii_stl(text: &str) -> Result<Vec<[Vector; 3]>> {
    let mut tris = Vec::new();
    let mut current: Vec<Vector> = Vec::with_capacity(3);

    for (line_no, raw_line) in text.lines().enumerate() {
        let mut tokens = raw_line.split_whitespace();
        let Some(keyword) = tokens.next() else {
            continue;
        };
        if keyword.eq_ignore_ascii_case("vertex") {
            let parse_coord = |tok: Option<&str>, axis: &str| -> Result<f64> {
                let s = tok.ok_or_else(|| {
                    B123dError::invalid_argument(format!(
                        "ASCII STL line {}: missing {axis} coordinate",
                        line_no + 1
                    ))
                })?;
                s.parse::<f64>().map_err(|e| {
                    B123dError::invalid_argument(format!(
                        "ASCII STL line {}: invalid {axis} coordinate '{s}': {e}",
                        line_no + 1
                    ))
                })
            };
            let x = parse_coord(tokens.next(), "x")?;
            let y = parse_coord(tokens.next(), "y")?;
            let z = parse_coord(tokens.next(), "z")?;
            current.push(Vector::new(x, y, z));
            if current.len() == 3 {
                tris.push([current[0], current[1], current[2]]);
                current.clear();
            }
        } else if keyword.eq_ignore_ascii_case("endloop") && !current.is_empty() {
            return Err(B123dError::invalid_argument(format!(
                "ASCII STL line {}: incomplete facet with {} vertices",
                line_no + 1,
                current.len()
            )));
        }
    }

    if !current.is_empty() {
        return Err(B123dError::invalid_argument(format!(
            "ASCII STL ended with {} trailing vertex entries",
            current.len()
        )));
    }
    if tris.is_empty() {
        return Err(B123dError::invalid_geometry(
            "ASCII STL contains no triangles",
        ));
    }
    Ok(tris)
}

/// Parse an ASCII or binary STL byte buffer into a welded [`MeshData`].
///
/// Correctly disambiguates binary STL files whose 80-byte header happens to
/// begin with `"solid"` by checking whether `84 + tri_count * 50 == bytes.len()`.
pub fn parse_stl_bytes(bytes: &[u8]) -> Result<MeshData> {
    if bytes.is_empty() {
        return Err(B123dError::invalid_argument("STL byte buffer is empty"));
    }

    let exact_binary = if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        count > 0 && 84usize.checked_add(count.saturating_mul(50)) == Some(bytes.len())
    } else {
        false
    };

    let tris = if exact_binary {
        parse_binary_stl(bytes)?
    } else {
        let looks_ascii = std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.trim_start().as_bytes().get(..5))
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"solid"));
        if looks_ascii {
            let text = std::str::from_utf8(bytes).map_err(|e| {
                B123dError::invalid_argument(format!("ASCII STL is not valid UTF-8: {e}"))
            })?;
            parse_ascii_stl(text)?
        } else {
            parse_binary_stl(bytes)?
        }
    };

    Ok(mesh_data_from_triangles(&tris))
}

/// Load an ASCII or binary STL file into a welded [`MeshData`].
pub fn parse_stl_file(path: impl AsRef<Path>) -> Result<MeshData> {
    let bytes = std::fs::read(path)?;
    parse_stl_bytes(&bytes)
}

/// Build a `kiddo`-backed [`MeshIndex`] directly from an STL byte buffer.
pub fn mesh_index_from_stl_bytes(bytes: &[u8]) -> Result<MeshIndex> {
    let mesh = parse_stl_bytes(bytes)?;
    MeshIndex::from_mesh_data(&mesh)
}

/// Build a `kiddo`-backed [`MeshIndex`] directly from an STL file path.
pub fn mesh_index_from_stl_file(path: impl AsRef<Path>) -> Result<MeshIndex> {
    let mesh = parse_stl_file(path)?;
    MeshIndex::from_mesh_data(&mesh)
}

/// Load an STL byte buffer and detect analytic primitives using the
/// `kiddo`-backed [`MeshIndex`].
pub fn detect_primitives_from_stl_bytes(
    bytes: &[u8],
    config: &DetectPrimitivesConfig,
) -> Result<DetectPrimitivesResult> {
    let index = mesh_index_from_stl_bytes(bytes)?;
    detect_primitives_with_index(None, &index, config)
}

/// Load an STL file and detect analytic primitives using the `kiddo`-backed
/// [`MeshIndex`].
pub fn detect_primitives_from_stl_file(
    path: impl AsRef<Path>,
    config: &DetectPrimitivesConfig,
) -> Result<DetectPrimitivesResult> {
    let index = mesh_index_from_stl_file(path)?;
    detect_primitives_with_index(None, &index, config)
}

/// Reconstruct an analytic B-Rep [`Shape`] (promoted to a [`Solid`](b123d_topology::Solid)
/// when sewing yields a closed shell) from an STL byte buffer.
pub fn solid_from_stl_bytes(bytes: &[u8], config: &DetectPrimitivesConfig) -> Result<Shape> {
    let detected = detect_primitives_from_stl_bytes(bytes, config)?;
    let faces: Vec<Face> = detected.primitives.iter().cloned().collect();
    if faces.is_empty() {
        return Err(B123dError::invalid_geometry(
            "no analytic primitives detected in STL buffer",
        ));
    }
    sew_primitives_to_solid(&faces, config.sew_tolerance)
}

/// Reconstruct an analytic B-Rep [`Shape`] (promoted to a [`Solid`](b123d_topology::Solid)
/// when sewing yields a closed shell) from an STL file path.
pub fn solid_from_stl_file(
    path: impl AsRef<Path>,
    config: &DetectPrimitivesConfig,
) -> Result<Shape> {
    let bytes = std::fs::read(path)?;
    solid_from_stl_bytes(&bytes, config)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use b123d_core::enums::ShapeType;
    use b123d_topology::Solid;

    use super::*;
    use crate::brep_from_stl::segmentation::dbscan_nd;
    use crate::brep_from_stl::tests::synthetic_box_mesh;
    use crate::brep_from_stl::DetectedPatch;

    fn encode_binary_stl(mesh: &MeshData, header_prefix: &[u8]) -> Vec<u8> {
        let mut header = [0u8; 80];
        let copy_len = header_prefix.len().min(80);
        header[..copy_len].copy_from_slice(&header_prefix[..copy_len]);

        let tri_count = mesh.triangles.len() as u32;
        let mut buf = Vec::with_capacity(84 + mesh.triangles.len() * 50);
        buf.extend_from_slice(&header);
        buf.extend_from_slice(&tri_count.to_le_bytes());

        for tri_idx in 0..mesh.triangles.len() {
            let [v0, v1, v2] = mesh.triangle_vertices(tri_idx).unwrap();
            let normal = mesh
                .triangle_normal_and_area(tri_idx)
                .map(|(n, _)| n)
                .unwrap_or(Vector::Z);
            for vec in [normal, v0, v1, v2] {
                buf.extend_from_slice(&(vec.x as f32).to_le_bytes());
                buf.extend_from_slice(&(vec.y as f32).to_le_bytes());
                buf.extend_from_slice(&(vec.z as f32).to_le_bytes());
            }
            buf.extend_from_slice(&0u16.to_le_bytes());
        }
        buf
    }

    fn encode_ascii_stl(mesh: &MeshData, name: &str) -> String {
        let mut out = format!("solid {name}\n");
        for tri_idx in 0..mesh.triangles.len() {
            let [v0, v1, v2] = mesh.triangle_vertices(tri_idx).unwrap();
            let normal = mesh
                .triangle_normal_and_area(tri_idx)
                .map(|(n, _)| n)
                .unwrap_or(Vector::Z);
            out.push_str(&format!(
                "  facet normal {} {} {}\n    outer loop\n",
                normal.x, normal.y, normal.z
            ));
            for v in [v0, v1, v2] {
                out.push_str(&format!("      vertex {} {} {}\n", v.x, v.y, v.z));
            }
            out.push_str("    endloop\n  endfacet\n");
        }
        out.push_str(&format!("endsolid {name}\n"));
        out
    }

    fn synthetic_cylinder_side_mesh(
        center: Vector,
        radius: f64,
        height: f64,
        segments: usize,
    ) -> MeshData {
        let mut verts = Vec::with_capacity(2 * segments);
        for i in 0..segments {
            let a = TAU * (i as f64) / (segments as f64);
            verts.push(Vector::new(
                center.x + radius * a.cos(),
                center.y + radius * a.sin(),
                center.z,
            ));
        }
        for i in 0..segments {
            let a = TAU * (i as f64) / (segments as f64);
            verts.push(Vector::new(
                center.x + radius * a.cos(),
                center.y + radius * a.sin(),
                center.z + height,
            ));
        }
        let mut tris = Vec::with_capacity(2 * segments);
        for i in 0..segments {
            let next = (i + 1) % segments;
            tris.push(Triangle::new(i, next, segments + next));
            tris.push(Triangle::new(i, segments + next, segments + i));
        }
        MeshData::new(verts, tris)
    }

    fn combine_meshes(a: &MeshData, b: &MeshData) -> MeshData {
        let mut vertices = a.vertices.clone();
        let offset = vertices.len();
        vertices.extend_from_slice(&b.vertices);

        let mut triangles = a.triangles.clone();
        for t in &b.triangles {
            triangles.push(Triangle::new(
                t.indices[0] + offset,
                t.indices[1] + offset,
                t.indices[2] + offset,
            ));
        }
        MeshData::new(vertices, triangles)
    }

    #[test]
    fn kdtree_radius_and_nearest_queries_on_box_index() {
        let mesh = synthetic_box_mesh(10.0, 20.0, 30.0);
        let idx = MeshIndex::from_mesh_data(&mesh).unwrap();
        assert_eq!(idx.face_count(), 12);
        assert_eq!(idx.all_unique_vertices().len(), 8);

        for f in 0..12 {
            assert_eq!(idx.adjacent_faces(f).len(), 3);
            assert_eq!(idx.edge_midpoint_neighbors(f).len(), 3);
        }

        // Exact boundary query on a face center with radius 0.0 must find itself.
        let c0 = idx.face_samples()[0].center;
        let self_hits = idx.face_centers_within_radius(c0, 0.0);
        assert_eq!(self_hits.len(), 1);
        assert_eq!(self_hits[0].0, 0);
        assert!(self_hits[0].1 <= 1e-12);

        // Verify radius query matches brute-force Euclidean distances exactly.
        let query = Vector::new(5.0, 10.0, 0.0);
        let radius = 12.0;
        let kdtree_hits = idx.face_centers_within_radius(query, radius);
        let mut expected: Vec<(usize, f64)> = idx
            .face_samples()
            .iter()
            .map(|s| (s.index, (s.center - query).length()))
            .filter(|&(_, d)| d <= radius)
            .collect();
        expected.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        assert_eq!(kdtree_hits.len(), expected.len());
        for ((ki, kd), (ei, ed)) in kdtree_hits.iter().zip(expected.iter()) {
            assert_eq!(ki, ei);
            assert!((kd - ed).abs() < 1e-11);
        }

        let nn = idx.nearest_face_center(query).unwrap();
        assert_eq!(nn.0, expected[0].0);
        let knn = idx.k_nearest_face_centers(query, 4);
        assert_eq!(knn.len(), 4);
        assert_eq!(knn[0].0, nn.0);

        let v_hits = idx.vertices_within_radius(Vector::ZERO, 10.0);
        assert_eq!(v_hits.len(), 2); // (0,0,0) and (10,0,0)
        assert!(v_hits[0].1 < 1e-12);
        assert!((v_hits[1].1 - 10.0).abs() < 1e-12);
        assert_eq!(
            idx.nearest_vertex(Vector::new(9.9, 0.1, 0.1)).unwrap().0,
            v_hits[1].0
        );
    }

    #[test]
    fn kdtree_dbscan_matches_reference_implementation_on_2d_and_3d() {
        let pts_2d = [
            // Cluster 0 + border point
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [0.29, 0.0],
            // Cluster 1
            [5.0, 5.0],
            [5.1, 5.0],
            [5.0, 5.1],
            // Noise
            [100.0, -40.0],
        ];
        let kdtree_2d = dbscan_kdtree(&pts_2d, 0.25, 3);
        let ref_2d = dbscan_nd(&pts_2d, 0.25, 3);
        assert_eq!(kdtree_2d, ref_2d);
        assert_eq!(kdtree_2d.len(), 2);
        assert_eq!(kdtree_2d[0], vec![0, 1, 2, 3]);
        assert_eq!(kdtree_2d[1], vec![4, 5, 6]);

        let pts_3d = [
            [1.0, 0.0, 0.0],
            [1.0, 0.05, 0.0],
            [0.98, 0.0, 0.04],
            [0.0, 0.0, 1.0],
            [0.03, 0.0, 1.0],
            [0.0, 0.04, 0.99],
            [0.0, 1.0, 0.0], // noise
        ];
        let mesh = synthetic_box_mesh(1.0, 1.0, 1.0);
        let idx = MeshIndex::from_mesh_data(&mesh).unwrap();
        let via_trait_3d = idx.dbscan_points_3d(&pts_3d, 0.1, 3);
        let ref_3d = dbscan_nd(&pts_3d, 0.1, 3);
        assert_eq!(via_trait_3d, ref_3d);
        assert_eq!(via_trait_3d.len(), 2);

        let via_trait_2d = idx.dbscan_points_2d(&pts_2d, 0.25, 3);
        assert_eq!(via_trait_2d, ref_2d);

        // >32 strictly coplanar points sharing z = 0.0 must not overflow bucket size.
        let coplanar: Vec<[f64; 3]> = (0..64).map(|i| [i as f64 * 0.05, 0.0, 0.0]).collect();
        let coplanar_clusters = dbscan_kdtree(&coplanar, 0.06, 2);
        assert_eq!(coplanar_clusters.len(), 1);
        assert_eq!(coplanar_clusters[0].len(), 64);

        // >32 bit-identical points (e.g. cylinder cross products) must not panic or split.
        let identical: Vec<[f64; 3]> = vec![[0.0, 0.0, 1.0]; 100];
        let identical_clusters = dbscan_kdtree(&identical, 0.0, 4);
        assert_eq!(identical_clusters.len(), 1);
        assert_eq!(identical_clusters[0].len(), 100);
    }

    #[test]
    fn from_triangles_welds_shared_vertices_and_matches_from_mesh_data() {
        let mesh = synthetic_box_mesh(6.0, 8.0, 10.0);
        let soup: Vec<[Vector; 3]> = (0..mesh.triangles.len())
            .map(|i| mesh.triangle_vertices(i).unwrap())
            .collect();

        let idx = MeshIndex::from_triangles(&soup).unwrap();
        assert_eq!(idx.face_count(), 12);
        assert_eq!(idx.all_unique_vertices().len(), 8);
        for f in 0..12 {
            assert_eq!(idx.adjacent_faces(f).len(), 3);
        }
    }

    #[test]
    fn from_shape_and_tessellated_occt_box_recovery() {
        let solid = Solid::make_box(10.0, 12.0, 14.0).unwrap();
        let shape_idx = MeshIndex::from_shape(solid.as_ref()).unwrap();
        assert_eq!(shape_idx.face_count(), 6);
        assert_eq!(shape_idx.occt_faces().len(), 6);
        for f in 0..6 {
            assert_eq!(shape_idx.adjacent_faces(f).len(), 4);
        }
        let nearest = shape_idx
            .nearest_face_center(Vector::new(5.0, 6.0, 0.0))
            .unwrap();
        assert!(nearest.1 < 1e-9);

        let tess = MeshData::from_shape_tessellation(solid.as_ref(), 0.1, 0.2).unwrap();
        assert!(tess.triangles.len() >= 12);
        let mesh_idx = MeshIndex::from_mesh_data(&tess).unwrap();
        let res = detect_primitives_with_index(None, &mesh_idx, &DetectPrimitivesConfig::default())
            .unwrap();
        assert_eq!(res.primitives.len(), 6);
        assert_eq!(res.patches.len(), 6);
        assert_eq!(res.leftovers.len(), 0);
    }

    #[test]
    fn stl_binary_and_ascii_roundtrip_recovers_closed_box_solid() {
        let box_mesh = synthetic_box_mesh(10.0, 20.0, 30.0);
        let config = DetectPrimitivesConfig::default();

        // Binary STL (including header starting with "solid " to verify disambiguation).
        let bin_bytes = encode_binary_stl(&box_mesh, b"solid fake header from CAD export");
        let parsed_bin = parse_stl_bytes(&bin_bytes).unwrap();
        assert_eq!(parsed_bin.triangles.len(), 12);
        assert_eq!(parsed_bin.vertices.len(), 8);

        let solid_bin = solid_from_stl_bytes(&bin_bytes, &config).unwrap();
        assert_eq!(solid_bin.shape_type(), ShapeType::Solid);
        let s_bin = Solid::try_from(solid_bin).unwrap();
        assert!(s_bin.is_valid());
        assert!((s_bin.as_ref().volume() - 6000.0).abs() < 1e-2);

        // ASCII STL roundtrip.
        let ascii_str = encode_ascii_stl(&box_mesh, "test_box");
        let solid_ascii = solid_from_stl_bytes(ascii_str.as_bytes(), &config).unwrap();
        assert_eq!(solid_ascii.shape_type(), ShapeType::Solid);
        let s_ascii = Solid::try_from(solid_ascii).unwrap();
        assert!(s_ascii.is_valid());
        assert!((s_ascii.as_ref().volume() - 6000.0).abs() < 1e-2);
    }

    #[test]
    fn end_to_end_box_and_cylinder_recovery_via_kiddo_mesh_index() {
        let box_mesh = synthetic_box_mesh(10.0, 10.0, 10.0);
        let cyl_mesh = synthetic_cylinder_side_mesh(Vector::new(22.0, 5.0, 0.0), 4.0, 12.0, 24);
        let combined = combine_meshes(&box_mesh, &cyl_mesh);
        let stl_bytes = encode_binary_stl(&combined, b"box_plus_cylinder");

        let config = DetectPrimitivesConfig::default();
        let res = detect_primitives_from_stl_bytes(&stl_bytes, &config).unwrap();

        let plane_count = res
            .patches
            .iter()
            .filter(|p| matches!(p, DetectedPatch::Plane(_)))
            .count();
        let cylinders: Vec<_> = res
            .patches
            .iter()
            .filter_map(|p| match p {
                DetectedPatch::Cylinder(c) => Some(c),
                _ => None,
            })
            .collect();

        assert_eq!(plane_count, 6);
        assert_eq!(cylinders.len(), 1);
        assert!((cylinders[0].radius - 4.0).abs() < 0.2);
        assert!((cylinders[0].axis_direction.dot(Vector::Z).abs() - 1.0).abs() < 1e-3);
        assert!((cylinders[0].axis_point.x - 22.0).abs() < 0.2);
        assert!((cylinders[0].axis_point.y - 5.0).abs() < 0.2);
        assert_eq!(res.primitives.len(), 7);
        assert_eq!(res.code_lines.len(), 7);
    }
}
