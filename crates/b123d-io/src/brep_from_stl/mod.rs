//! Reverse-engineering approximate analytic B-Rep primitives from triangulated
//! STL-like surface meshes.
//!
//! Ports upstream Python `build123d/brep_from_stl.py` into a modular Rust
//! pipeline:
//!
//! - [`MeshData`], [`Triangle`], [`FaceSample`], [`MeshIndexApi`]: Shared mesh
//!   representation and spatial/topological index contract implemented by Wave 4B
//!   `mesh_index::MeshIndex` (backed by `kiddo`) and the built-in
//!   [`BasicMeshIndex`] reference implementation.
//! - [`segmentation`]: DBSCAN density clustering, curvature radius signatures,
//!   connected components, area grouping, BFS local patches, and curved patch
//!   region growth.
//! - [`fitting`]: Analytic plane fitting (`nalgebra` SVD), cylinder fitting
//!   (normal cross-product & 2D intersection clustering + bounded validation),
//!   sphere fitting (`nalgebra` SVD least-squares), and multi-stage detectors.
//! - [`sewing`]: OCCT analytic face construction, face sewing & component
//!   mapping, solid assembly, and `build123d` code generation.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use b123d_core::enums::CenterOf;
use b123d_core::geometry::{Axis, BoundBox, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::hlr_extrema;
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{Face, Shape, ShapeList};
use serde::{Deserialize, Serialize};

pub mod fitting;
pub mod mesh_index;
pub mod segmentation;
pub mod sewing;

pub use mesh_index::{
    dbscan_kdtree, detect_primitives_from_stl_bytes, detect_primitives_from_stl_file,
    mesh_data_from_triangles, mesh_index_from_stl_bytes, mesh_index_from_stl_file, parse_stl_bytes,
    parse_stl_file, solid_from_stl_bytes, solid_from_stl_file, MeshIndex,
};

/// Numerical epsilon used throughout `brep_from_stl` geometric predicates.
pub const EPS: f64 = 1e-9;

/// Tolerance used for formatting generated `build123d` code strings.
pub const CODE_TOLERANCE: f64 = 1e-4;

/// Default coordinate quantization scale (`1e9`, matching upstream `round(v, 9)`).
pub const KEY_SCALE: f64 = 1e9;

/// Hashable quantized 3D vertex key.
pub type VertexKey = (i64, i64, i64);

/// Order-independent quantized edge key `(min_vertex, max_vertex)`.
pub type EdgeKey = (VertexKey, VertexKey);

/// Order-independent quantized face key (sorted vertex keys).
pub type FaceKey = Vec<VertexKey>;

/// Quantize a 3D [`Vector`] into a hashable [`VertexKey`] at `1e-9` resolution.
#[inline]
pub fn rounded_vertex_key(v: Vector) -> VertexKey {
    (
        (v.x * KEY_SCALE).round() as i64,
        (v.y * KEY_SCALE).round() as i64,
        (v.z * KEY_SCALE).round() as i64,
    )
}

/// Build an order-independent [`EdgeKey`] from two endpoint positions.
#[inline]
pub fn canonical_edge_key(a: Vector, b: Vector) -> EdgeKey {
    let ka = rounded_vertex_key(a);
    let kb = rounded_vertex_key(b);
    if ka <= kb {
        (ka, kb)
    } else {
        (kb, ka)
    }
}

/// Build an order-independent [`FaceKey`] from face vertex positions.
pub fn canonical_face_key(vertices: &[Vector]) -> FaceKey {
    let mut keys: FaceKey = vertices.iter().copied().map(rounded_vertex_key).collect();
    keys.sort_unstable();
    keys
}

// ---------------------------------------------------------------------------
// Pure-data mesh structures & detected primitive patches
// ---------------------------------------------------------------------------

/// Indexed triangle referencing three vertex indices inside [`MeshData::vertices`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Triangle {
    pub indices: [usize; 3],
}

impl Triangle {
    /// Construct a new indexed triangle.
    #[inline]
    pub const fn new(i0: usize, i1: usize, i2: usize) -> Self {
        Self {
            indices: [i0, i1, i2],
        }
    }
}

/// Pure-data triangle mesh extracted from a `Shape` or STL buffer.
///
/// Serves as the shared input representation for both `mesh_index::MeshIndex`
/// (`kiddo`-accelerated in Wave 4B) and [`BasicMeshIndex`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshData {
    pub vertices: Vec<Vector>,
    pub triangles: Vec<Triangle>,
}

impl MeshData {
    /// Construct a [`MeshData`] from vertex positions and triangle index triples.
    pub fn new(vertices: Vec<Vector>, triangles: Vec<Triangle>) -> Self {
        Self {
            vertices,
            triangles,
        }
    }

    /// Extract triangulation buffers from an OCCT [`Shape`] using
    /// `shape_extract_triangulation`.
    pub fn from_shape_tessellation(
        shape: &Shape,
        linear_deflection: f64,
        angular_deflection: f64,
    ) -> Result<Self> {
        let tri = hlr_extrema::ffi::shape_extract_triangulation(
            shape.try_as_occt()?,
            linear_deflection,
            true,
            angular_deflection,
            true,
            false,
        )
        .map_err(B123dError::occt)?;

        let nb_nodes = tri.nodes.len() / 3;
        let mut vertices = Vec::with_capacity(nb_nodes);
        for i in 0..nb_nodes {
            vertices.push(Vector::new(
                tri.nodes[3 * i],
                tri.nodes[3 * i + 1],
                tri.nodes[3 * i + 2],
            ));
        }

        let nb_tris = tri.triangles.len() / 3;
        let mut triangles = Vec::with_capacity(nb_tris);
        for i in 0..nb_tris {
            triangles.push(Triangle::new(
                tri.triangles[3 * i] as usize,
                tri.triangles[3 * i + 1] as usize,
                tri.triangles[3 * i + 2] as usize,
            ));
        }

        Ok(Self {
            vertices,
            triangles,
        })
    }

    /// Return the three vertex coordinates of triangle `tri_index`.
    #[inline]
    pub fn triangle_vertices(&self, tri_index: usize) -> Option<[Vector; 3]> {
        let tri = self.triangles.get(tri_index)?;
        Some([
            *self.vertices.get(tri.indices[0])?,
            *self.vertices.get(tri.indices[1])?,
            *self.vertices.get(tri.indices[2])?,
        ])
    }

    /// Compute the centroid of triangle `tri_index`.
    #[inline]
    pub fn triangle_center(&self, tri_index: usize) -> Option<Vector> {
        let [a, b, c] = self.triangle_vertices(tri_index)?;
        Some((a + b + c) / 3.0)
    }

    /// Compute the unit normal and area of triangle `tri_index`.
    #[inline]
    pub fn triangle_normal_and_area(&self, tri_index: usize) -> Option<(Vector, f64)> {
        let [a, b, c] = self.triangle_vertices(tri_index)?;
        let cross = (b - a).cross(c - a);
        let twice_area = cross.length();
        if twice_area <= EPS {
            return None;
        }
        Some((cross / twice_area, 0.5 * twice_area))
    }

    /// Compute the axis-aligned bounding box of all mesh vertices.
    pub fn bounding_box(&self) -> BoundBox {
        if self.vertices.is_empty() {
            BoundBox::from_min_max(Vector::ZERO, Vector::ZERO)
        } else {
            BoundBox::from_points(self.vertices.iter().copied())
        }
    }
}

/// Cached geometric properties for a single face/triangle in an indexed mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceSample {
    /// Zero-based face index within the owning [`MeshIndexApi`].
    pub index: usize,
    /// Face centroid.
    pub center: Vector,
    /// Outward unit face normal.
    pub normal: Vector,
    /// Surface area of the face.
    pub area: f64,
    /// Boundary vertices of the face.
    pub vertices: Vec<Vector>,
    /// Axis-aligned bounding box of the face.
    pub bbox: BoundBox,
}

/// Fitted planar primitive patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanePatch {
    pub face_indices: BTreeSet<usize>,
    pub origin: Vector,
    pub normal: Vector,
    pub u_min: f64,
    pub u_max: f64,
    pub v_min: f64,
    pub v_max: f64,
    pub residual: f64,
}

/// Fitted cylindrical primitive patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CylinderPatch {
    pub face_indices: BTreeSet<usize>,
    pub axis_point: Vector,
    pub axis_direction: Vector,
    pub radius: f64,
    /// `+1` for outward-facing cylinder normals, `-1` for inward-facing (hole) normals.
    pub normal_sign: i8,
    pub residual: f64,
}

impl CylinderPatch {
    /// Return the cylinder's axis of revolution.
    pub fn axis(&self) -> Result<Axis> {
        Axis::new(self.axis_point, self.axis_direction)
    }
}

/// Fitted spherical primitive patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpherePatch {
    pub face_indices: BTreeSet<usize>,
    pub center: Vector,
    pub radius: f64,
    pub residual: f64,
}

/// Union of all analytic primitive patch variants detected by `brep_from_stl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DetectedPatch {
    Plane(PlanePatch),
    Cylinder(CylinderPatch),
    Sphere(SpherePatch),
}

impl DetectedPatch {
    /// Face indices claimed by this patch.
    pub fn face_indices(&self) -> &BTreeSet<usize> {
        match self {
            Self::Plane(p) => &p.face_indices,
            Self::Cylinder(c) => &c.face_indices,
            Self::Sphere(s) => &s.face_indices,
        }
    }

    /// Mean fitting residual for this patch.
    pub fn residual(&self) -> f64 {
        match self {
            Self::Plane(p) => p.residual,
            Self::Cylinder(c) => c.residual,
            Self::Sphere(s) => s.residual,
        }
    }

    /// Short discriminant name (`"plane"`, `"cylinder"`, `"sphere"`).
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Plane(_) => "plane",
            Self::Cylinder(_) => "cylinder",
            Self::Sphere(_) => "sphere",
        }
    }
}

/// Tunable thresholds for the [`detect_primitives_with_config`] pipeline,
/// initialized to upstream `brep_from_stl.py` defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetectPrimitivesConfig {
    pub proxy_normal_tolerance: f64,
    pub proxy_plane_tolerance_factor: f64,
    pub proxy_bbox_tolerance_factor: f64,
    pub proxy_inside_tolerance_factor: f64,
    pub min_proxy_edges: usize,
    pub min_proxy_area_ratio: f64,
    pub fallback_normal_digits: i32,
    pub min_plane_component_size: usize,
    pub min_two_face_area_factor: f64,
    pub plane_tolerance_factor: f64,
    pub plane_normal_tolerance: f64,
    pub sphere_similarity_tolerance: f64,
    pub min_sphere_component_size: usize,
    pub cylinder_area_tol_digits: i32,
    pub cylinder_pair_similarity_tolerance: f64,
    pub cylinder_anisotropy_ratio_threshold: f64,
    pub cylinder_local_seed_depth: usize,
    pub min_cylinder_component_size: usize,
    pub sew_tolerance: f64,
}

impl Default for DetectPrimitivesConfig {
    fn default() -> Self {
        Self {
            proxy_normal_tolerance: 1e-3,
            proxy_plane_tolerance_factor: 0.002,
            proxy_bbox_tolerance_factor: 0.002,
            proxy_inside_tolerance_factor: 0.002,
            min_proxy_edges: 4,
            min_proxy_area_ratio: 0.5,
            fallback_normal_digits: 3,
            min_plane_component_size: 2,
            min_two_face_area_factor: 0.05,
            plane_tolerance_factor: 0.003,
            plane_normal_tolerance: 0.01,
            sphere_similarity_tolerance: 0.2,
            min_sphere_component_size: 6,
            cylinder_area_tol_digits: 5,
            cylinder_pair_similarity_tolerance: 0.35,
            cylinder_anisotropy_ratio_threshold: 1.5,
            cylinder_local_seed_depth: 2,
            min_cylinder_component_size: 4,
            sew_tolerance: 1e-6,
        }
    }
}

/// Output returned by [`detect_primitives`] and [`detect_primitives_with_index`].
#[derive(Debug, Clone)]
pub struct DetectPrimitivesResult {
    /// Reconstructed analytic B-Rep primitive faces (sorted to match `code_lines`).
    pub primitives: ShapeList<Face>,
    /// Unclaimed mesh faces left over after primitive detection.
    pub leftovers: ShapeList<Face>,
    /// Underlying fitted analytic patch descriptors.
    pub patches: Vec<DetectedPatch>,
    /// Generated `build123d` code lines corresponding 1-to-1 with `primitives`.
    pub code_lines: Vec<String>,
}

// ---------------------------------------------------------------------------
// Spatial & Topological Index Trait Contract (`MeshIndexApi`)
// ---------------------------------------------------------------------------

/// Contract for spatial and topological mesh indexing in `brep_from_stl`.
///
/// Wave 4B `mesh_index::MeshIndex` implements this trait with `kiddo` KD-tree
/// acceleration for DBSCAN clustering and spatial neighbor queries.
/// [`BasicMeshIndex`] provides a pure-Rust reference implementation usable
/// immediately in tests and fallback paths.
pub trait MeshIndexApi {
    /// Total number of indexed faces.
    fn face_count(&self) -> usize;

    /// Cached geometric face samples indexed by `0..self.face_count()`.
    fn face_samples(&self) -> &[FaceSample];

    /// Optional OCCT [`Face`] handles matching `0..self.face_count()` (empty for
    /// purely synthetic [`MeshData`] indices).
    fn occt_faces(&self) -> &[Face];

    /// Overall axis-aligned bounding box of the mesh.
    fn bounding_box(&self) -> BoundBox;

    /// Bounding-box diagonal length (`shape_scale`).
    fn shape_scale(&self) -> f64 {
        self.bounding_box().diagonal()
    }

    /// Face indices sharing at least one edge with `face_index`.
    fn adjacent_faces(&self, face_index: usize) -> &[usize];

    /// Manifold edge neighbors `(neighbor_face_index, shared_edge_midpoint)`
    /// sorted by `neighbor_face_index`.
    fn edge_midpoint_neighbors(&self, face_index: usize) -> &[(usize, Vector)];

    /// Look up the mesh face index corresponding to a canonical [`FaceKey`].
    fn lookup_face_key(&self, key: &[VertexKey]) -> Option<usize>;

    /// Return OCCT [`Face`] objects for the requested indices, preserving order.
    fn face_set(&self, indices: &[usize]) -> Vec<Face> {
        let faces = self.occt_faces();
        indices
            .iter()
            .filter_map(|&idx| faces.get(idx).cloned())
            .collect()
    }

    /// Deduplicate vertices across the specified face indices using
    /// [`rounded_vertex_key`].
    fn unique_vertices(&self, indices: &[usize]) -> Vec<Vector> {
        let samples = self.face_samples();
        let mut seen: BTreeMap<VertexKey, Vector> = BTreeMap::new();
        for &idx in indices {
            if let Some(sample) = samples.get(idx) {
                for &v in &sample.vertices {
                    seen.entry(rounded_vertex_key(v)).or_insert(v);
                }
            }
        }
        seen.into_values().collect()
    }

    /// Density-based spatial clustering (DBSCAN) of 3D points.
    ///
    /// `mesh_index::MeshIndex` overrides this using `kiddo::KdTree<f64, 3>`.
    fn dbscan_points_3d(
        &self,
        points: &[[f64; 3]],
        eps: f64,
        min_samples: usize,
    ) -> Vec<Vec<usize>> {
        segmentation::dbscan_nd(points, eps, min_samples)
    }

    /// Density-based spatial clustering (DBSCAN) of 2D points.
    ///
    /// `mesh_index::MeshIndex` overrides this using `kiddo::KdTree<f64, 2>`.
    fn dbscan_points_2d(
        &self,
        points: &[[f64; 2]],
        eps: f64,
        min_samples: usize,
    ) -> Vec<Vec<usize>> {
        segmentation::dbscan_nd(points, eps, min_samples)
    }
}

// ---------------------------------------------------------------------------
// Built-in reference `BasicMeshIndex` implementation
// ---------------------------------------------------------------------------

/// Lightweight pure-Rust reference implementation of [`MeshIndexApi`].
///
/// Supports both OCCT [`Shape`] inputs (extracting all topological `Face`s) and
/// pure [`MeshData`] triangle buffers.
#[derive(Debug, Clone)]
pub struct BasicMeshIndex {
    faces: Vec<Face>,
    samples: Vec<FaceSample>,
    face_key_lookup: HashMap<FaceKey, usize>,
    adjacency: Vec<Vec<usize>>,
    edge_midpoints: Vec<Vec<(usize, Vector)>>,
    bbox: BoundBox,
}

impl BasicMeshIndex {
    /// Build a [`BasicMeshIndex`] from all faces of an OCCT [`Shape`].
    pub fn from_shape(shape: &Shape) -> Result<Self> {
        let faces_list = shape.faces();
        let faces: Vec<Face> = faces_list.into_iter().collect();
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

        let (adjacency, edge_midpoints) = build_adjacency_tables(faces.len(), &edge_to_faces);
        let bbox = shape.bounding_box().unwrap_or_else(|_| {
            if all_points.is_empty() {
                BoundBox::from_min_max(Vector::ZERO, Vector::ZERO)
            } else {
                BoundBox::from_points(all_points)
            }
        });

        Ok(Self {
            faces,
            samples,
            face_key_lookup,
            adjacency,
            edge_midpoints,
            bbox,
        })
    }

    /// Build a [`BasicMeshIndex`] from pure-data [`MeshData`] (no OCCT faces).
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

        let (adjacency, edge_midpoints) = build_adjacency_tables(samples.len(), &edge_to_faces);
        let bbox = mesh.bounding_box();

        Ok(Self {
            faces: Vec::new(),
            samples,
            face_key_lookup,
            adjacency,
            edge_midpoints,
            bbox,
        })
    }
}

/// Pair of `(adjacent_face_indices, manifold_edge_midpoint_neighbors)` tables.
pub type AdjacencyTables = (Vec<Vec<usize>>, Vec<Vec<(usize, Vector)>>);

/// Shared helper to construct sorted adjacency and manifold edge-midpoint tables
/// from an edge-to-face map. Reused by Wave 4B `mesh_index::MeshIndex`.
pub fn build_adjacency_tables(
    face_count: usize,
    edge_to_faces: &HashMap<EdgeKey, (Vec<usize>, Vector)>,
) -> AdjacencyTables {
    let mut adj_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); face_count];
    let mut edge_midpoints: Vec<Vec<(usize, Vector)>> = vec![Vec::new(); face_count];

    for (face_indices, midpoint) in edge_to_faces.values() {
        for &fi in face_indices {
            for &fj in face_indices {
                if fi != fj {
                    adj_sets[fi].insert(fj);
                }
            }
        }
        if face_indices.len() == 2 {
            let a = face_indices[0];
            let b = face_indices[1];
            edge_midpoints[a].push((b, *midpoint));
            edge_midpoints[b].push((a, *midpoint));
        }
    }

    let adjacency = adj_sets
        .into_iter()
        .map(|s| s.into_iter().collect())
        .collect();
    for neighbors in &mut edge_midpoints {
        neighbors.sort_by_key(|(idx, _)| *idx);
    }
    (adjacency, edge_midpoints)
}

impl MeshIndexApi for BasicMeshIndex {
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
}

// ---------------------------------------------------------------------------
// High-level primitive detection entry points
// ---------------------------------------------------------------------------

/// Detect analytic primitives (planes, spheres, cylinders) in a triangulated
/// [`Shape`] using default thresholds.
///
/// Mirrors upstream `build123d.brep_from_stl.detect_primitives`.
pub fn detect_primitives(mesh: &Shape) -> Result<DetectPrimitivesResult> {
    detect_primitives_with_config(mesh, &DetectPrimitivesConfig::default())
}

/// Detect analytic primitives in a triangulated [`Shape`] with explicit
/// [`DetectPrimitivesConfig`] thresholds.
pub fn detect_primitives_with_config(
    mesh: &Shape,
    config: &DetectPrimitivesConfig,
) -> Result<DetectPrimitivesResult> {
    let index = BasicMeshIndex::from_shape(mesh)?;
    detect_primitives_with_index(Some(mesh), &index, config)
}

/// Execute the four-stage analytic primitive reconstruction pipeline over any
/// [`MeshIndexApi`] implementation (including Wave 4B `kiddo`-backed `MeshIndex`).
///
/// Stages (matching upstream `brep_from_stl.py`):
/// 1. High-confidence planes from cleaned proxy faces (when `mesh_shape` is `Some`).
/// 2. Spheres from radius-signature components + local SVD least-squares fitting.
/// 3. Cylinders from area-grouped sewn regions and anisotropic seed BFS patches.
/// 4. Fallback normal-grouped coplanar connected components.
pub fn detect_primitives_with_index(
    mesh_shape: Option<&Shape>,
    index: &impl MeshIndexApi,
    config: &DetectPrimitivesConfig,
) -> Result<DetectPrimitivesResult> {
    let clean_plane_patches = match mesh_shape {
        Some(shape) => fitting::detect_planes_from_clean_proxy(shape, index, config)?,
        None => Vec::new(),
    };
    let mut blocked: BTreeSet<usize> = clean_plane_patches
        .iter()
        .flat_map(|p| p.face_indices.iter().copied())
        .collect();

    let sphere_patches = fitting::detect_spheres(index, &blocked, config);
    for p in &sphere_patches {
        blocked.extend(p.face_indices.iter().copied());
    }

    let cylinder_patches = fitting::detect_cylinders(index, &blocked, config);
    for p in &cylinder_patches {
        blocked.extend(p.face_indices.iter().copied());
    }

    let normal_plane_patches = fitting::detect_planes_from_normals(index, &blocked, config);

    let mut patches: Vec<DetectedPatch> = Vec::with_capacity(
        clean_plane_patches.len()
            + cylinder_patches.len()
            + sphere_patches.len()
            + normal_plane_patches.len(),
    );
    patches.extend(clean_plane_patches.into_iter().map(DetectedPatch::Plane));
    patches.extend(cylinder_patches.into_iter().map(DetectedPatch::Cylinder));
    patches.extend(sphere_patches.into_iter().map(DetectedPatch::Sphere));
    patches.extend(normal_plane_patches.into_iter().map(DetectedPatch::Plane));

    let mut claimed = BTreeSet::new();
    let mut built_faces = Vec::new();
    let mut kept_patches = Vec::new();
    for patch in patches {
        if let Ok(face) = sewing::build_primitive_face(&patch, index) {
            claimed.extend(patch.face_indices().iter().copied());
            built_faces.push(face);
            kept_patches.push(patch);
        }
    }

    let leftover_indices: Vec<usize> = (0..index.face_count())
        .filter(|idx| !claimed.contains(idx))
        .collect();
    let leftovers = ShapeList::from(index.face_set(&leftover_indices));

    let raw_code_lines = sewing::shapes_to_code(&built_faces)?;
    let mut paired: Vec<(Face, DetectedPatch, String)> = built_faces
        .into_iter()
        .zip(kept_patches)
        .zip(raw_code_lines)
        .map(|((f, p), c)| (f, p, c))
        .collect();
    paired.sort_by(|a, b| {
        let ka = sewing::plane_sort_key(&a.2);
        let kb = sewing::plane_sort_key(&b.2);
        ka.0.cmp(&kb.0)
            .then_with(|| ka.1.total_cmp(&kb.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let num_lines = paired.len();
    let num_digits = if num_lines <= 1 {
        1
    } else {
        (num_lines as f64).log10().ceil().max(1.0) as usize
    };

    let mut primitives = Vec::with_capacity(num_lines);
    let mut sorted_patches = Vec::with_capacity(num_lines);
    let mut code_lines = Vec::with_capacity(num_lines);

    for (i, (face, patch, line)) in paired.into_iter().enumerate() {
        let prefix = if line.contains("Rectangle") {
            "r"
        } else if line.contains("Circle") {
            "c"
        } else if line.contains("Sphere") {
            "s"
        } else {
            "p"
        };
        code_lines.push(format!("{prefix}{i:0width$} = {line}", width = num_digits));
        primitives.push(face);
        sorted_patches.push(patch);
    }

    Ok(DetectPrimitivesResult {
        primitives: ShapeList::from(primitives),
        leftovers,
        patches: sorted_patches,
        code_lines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_topology::Solid;

    #[test]
    fn basic_mesh_index_from_synthetic_box_mesh() {
        let mesh = synthetic_box_mesh(10.0, 20.0, 30.0);
        let idx = BasicMeshIndex::from_mesh_data(&mesh).unwrap();
        assert_eq!(idx.face_count(), 12);
        for f in 0..12 {
            assert_eq!(idx.adjacent_faces(f).len(), 3);
            assert_eq!(idx.edge_midpoint_neighbors(f).len(), 3);
        }

        let res =
            detect_primitives_with_index(None, &idx, &DetectPrimitivesConfig::default()).unwrap();
        assert_eq!(res.patches.len(), 6);
        assert!(res
            .patches
            .iter()
            .all(|p| matches!(p, DetectedPatch::Plane(_))));
        assert_eq!(res.primitives.len(), 6);
        assert_eq!(res.code_lines.len(), 6);
    }

    #[test]
    fn detect_primitives_on_triangulated_occt_box() {
        let solid = Solid::make_box(10.0, 12.0, 14.0).unwrap();
        let mesh = MeshData::from_shape_tessellation(solid.as_ref(), 0.1, 0.2).unwrap();
        assert!(mesh.triangles.len() >= 12);
        let idx = BasicMeshIndex::from_mesh_data(&mesh).unwrap();
        let res =
            detect_primitives_with_index(None, &idx, &DetectPrimitivesConfig::default()).unwrap();
        assert_eq!(res.patches.len(), 6);
        assert_eq!(res.primitives.len(), 6);
    }

    pub(crate) fn synthetic_box_mesh(dx: f64, dy: f64, dz: f64) -> MeshData {
        let verts = vec![
            Vector::new(0.0, 0.0, 0.0), // 0
            Vector::new(dx, 0.0, 0.0),  // 1
            Vector::new(dx, dy, 0.0),   // 2
            Vector::new(0.0, dy, 0.0),  // 3
            Vector::new(0.0, 0.0, dz),  // 4
            Vector::new(dx, 0.0, dz),   // 5
            Vector::new(dx, dy, dz),    // 6
            Vector::new(0.0, dy, dz),   // 7
        ];
        // Outward-wound triangles (2 per box face)
        let tris = vec![
            Triangle::new(0, 2, 1),
            Triangle::new(0, 3, 2), // -Z
            Triangle::new(4, 5, 6),
            Triangle::new(4, 6, 7), // +Z
            Triangle::new(0, 1, 5),
            Triangle::new(0, 5, 4), // -Y
            Triangle::new(2, 3, 7),
            Triangle::new(2, 7, 6), // +Y
            Triangle::new(0, 4, 7),
            Triangle::new(0, 7, 3), // -X
            Triangle::new(1, 2, 6),
            Triangle::new(1, 6, 5), // +X
        ];
        MeshData::new(verts, tris)
    }
}
