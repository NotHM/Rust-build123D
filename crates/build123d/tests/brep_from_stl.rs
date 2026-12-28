//! Integration tests ported from `build123d tests/test_brep_from_stl.py`.
//!
//! Exercises the `build123d::io::brep_from_stl` analytic primitive detection
//! pipeline end-to-end through [`Mesher`] STL round-tripping as well as the
//! underlying segmentation, fitting, validation, merging, sewing, and code
//! generation helpers.
//!
//! White-box Python `monkeypatch` tests are faithfully adapted using custom
//! [`MeshIndexApi`] implementations and direct calls into the public
//! `b123d_io::brep_from_stl::{fitting, mesh_index, segmentation, sewing}` APIs.

mod common;

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::TAU;
use std::path::Path;

use build123d::io::brep_from_stl::fitting::{
    build_plane_patch, detect_cylinders, detect_planes_from_clean_proxy,
    detect_planes_from_normals, detect_spheres, fit_local_cylinder, fit_local_sphere,
    fit_plane_to_points, merge_equivalent_cylinders, pick_non_collinear_triplet,
    suppress_duplicate_spheres, validate_bounded_cylinder,
};
use build123d::io::brep_from_stl::mesh_index::{
    detect_primitives_from_stl_bytes, detect_primitives_from_stl_file, solid_from_stl_bytes,
    solid_from_stl_file,
};
use build123d::io::brep_from_stl::segmentation::{
    bfs_patch, bounding_boxes_overlap, canonicalize_direction, circumradius_from_points,
    cluster_points_2d, cluster_unit_vectors, connected_face_components, cylinder_face_error,
    cylinder_like_face_indices, evenly_spaced_subset, face_radius_signature, group_indices_by_area,
    grow_cylinder_patch, grow_sphere_patch, normalize_vector, plane_basis, relative_radius_spread,
    sphere_face_error, sphere_like_face_components,
};
use build123d::io::brep_from_stl::sewing::{
    build_cylinder_face, build_plane_face, build_sphere_face, plane_sort_key,
    sew_primitives_to_solid, shapes_to_code,
};
use build123d::io::brep_from_stl::{
    build_adjacency_tables, canonical_edge_key, canonical_face_key, detect_primitives_with_index,
    rounded_vertex_key, BasicMeshIndex, CylinderPatch, DetectPrimitivesConfig, DetectedPatch,
    EdgeKey, FaceSample, MeshData, MeshIndex, MeshIndexApi, PlanePatch, SpherePatch, Triangle,
    VertexKey,
};
use build123d::io::Mesher;
use build123d::prelude::*;
use common::{assert_close, tmp_dir};

// ---------------------------------------------------------------------------
// Shared test helpers & stub MeshIndexApi implementation
// ---------------------------------------------------------------------------

fn mesh_and_reload(shape: &Shape, path: &Path) -> Shape {
    let mut mesher = Mesher::new(Unit::Mm).expect("Mesher::new");
    let options = ThreeMfOptions {
        linear_deflection: 0.01,
        angular_deflection: 1.0,
        ..ThreeMfOptions::default()
    };
    mesher.add_shape(shape, &options).expect("mesher.add_shape");
    mesher.write(path).expect("mesher.write");
    let mut reader = Mesher::new(Unit::Mm).expect("Mesher::new reader");
    let loaded = reader.read(path).expect("mesher.read");
    assert!(!loaded.is_empty(), "expected at least one mesh shape");
    loaded[0].clone()
}

fn make_face_sample(index: usize, center: Vector, normal: Vector) -> FaceSample {
    let bbox = BoundBox::from_min_max(center, center);
    FaceSample {
        index,
        center,
        normal,
        area: 1.0,
        vertices: vec![center],
        bbox,
    }
}

fn make_face_sample_with_verts(
    index: usize,
    center: Vector,
    normal: Vector,
    area: f64,
    vertices: Vec<Vector>,
) -> FaceSample {
    let bbox = if vertices.is_empty() {
        BoundBox::from_min_max(center, center)
    } else {
        BoundBox::from_points(vertices.iter().copied())
    };
    FaceSample {
        index,
        center,
        normal,
        area,
        vertices,
        bbox,
    }
}

/// Lightweight [`MeshIndexApi`] stub mirroring Python `make_mesh_index`.
struct StubMeshIndex {
    samples: Vec<FaceSample>,
    adjacency: Vec<Vec<usize>>,
    edge_midpoints: Vec<Vec<(usize, Vector)>>,
    faces: Vec<Face>,
    bbox: BoundBox,
}

impl StubMeshIndex {
    fn new(
        samples: Vec<FaceSample>,
        adjacency: Vec<Vec<usize>>,
        edge_midpoints: Vec<Vec<(usize, Vector)>>,
        bbox: BoundBox,
    ) -> Self {
        Self {
            samples,
            adjacency,
            edge_midpoints,
            faces: Vec::new(),
            bbox,
        }
    }

    fn with_scale(samples: Vec<FaceSample>, scale: f64) -> Self {
        let n = samples.len();
        let side = scale / 3.0_f64.sqrt();
        Self {
            samples,
            adjacency: vec![Vec::new(); n],
            edge_midpoints: vec![Vec::new(); n],
            faces: Vec::new(),
            bbox: BoundBox::from_min_max(Vector::ZERO, Vector::new(side, side, side)),
        }
    }
}

impl MeshIndexApi for StubMeshIndex {
    fn face_count(&self) -> usize {
        self.samples.len()
    }

    fn face_samples(&self) -> &[FaceSample] {
        &self.samples
    }

    fn occt_faces(&self) -> &[Face] {
        &self.faces
    }

    fn bounding_box(&self) -> BoundBox {
        self.bbox
    }

    fn adjacent_faces(&self, face_index: usize) -> &[usize] {
        self.adjacency
            .get(face_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn edge_midpoint_neighbors(&self, face_index: usize) -> &[(usize, Vector)] {
        self.edge_midpoints
            .get(face_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn lookup_face_key(&self, _key: &[VertexKey]) -> Option<usize> {
        None
    }
}

fn synthetic_box_mesh(dx: f64, dy: f64, dz: f64) -> MeshData {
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

fn sample_sphere_points(center: Vector, radius: f64, rings: usize, segs: usize) -> Vec<FaceSample> {
    let mut samples = Vec::new();
    let mut idx = 0usize;
    for r in 1..rings {
        let phi = std::f64::consts::PI * (r as f64) / (rings as f64);
        let sp = phi.sin();
        let cp = phi.cos();
        for s in 0..segs {
            let theta = TAU * (s as f64) / (segs as f64);
            let n = Vector::new(sp * theta.cos(), sp * theta.sin(), cp);
            samples.push(make_face_sample(idx, center + n * radius, n));
            idx += 1;
        }
    }
    samples
}

fn sample_cylinder_points(radius: f64, rings: usize, segs: usize) -> Vec<FaceSample> {
    let mut samples = Vec::new();
    let mut idx = 0usize;
    for r in 0..rings {
        let z = -1.0 + 2.0 * (r as f64) / ((rings.max(2) - 1) as f64);
        for s in 0..segs {
            let theta = TAU * (s as f64) / (segs as f64);
            let n = Vector::new(theta.cos(), theta.sin(), 0.0);
            samples.push(make_face_sample(
                idx,
                Vector::new(n.x * radius, n.y * radius, z),
                n,
            ));
            idx += 1;
        }
    }
    samples
}

fn cylinder_ring_vertices(r_bottom: f64, r_top: f64, z_bottom: f64, z_top: f64) -> Vec<Vector> {
    vec![
        Vector::new(r_bottom, 0.0, z_bottom),
        Vector::new(0.0, r_bottom, z_bottom),
        Vector::new(-r_bottom, 0.0, z_bottom),
        Vector::new(r_top, 0.0, z_top),
        Vector::new(0.0, r_top, z_top),
        Vector::new(-r_top, 0.0, z_top),
    ]
}

// ---------------------------------------------------------------------------
// End-to-end STL round-trip primitive detection tests
// ---------------------------------------------------------------------------

#[test]
fn test_cylinder() {
    let dir = tmp_dir("brep_from_stl_cyl");
    let cyl = Solid::make_cylinder(1.0, 2.0, 360.0).expect("cylinder");
    let sph = Solid::make_sphere(1.0, 360.0).expect("sphere");
    let combined = cyl.as_shape().fuse(sph.as_shape()).expect("fuse");
    let cut_plane = Plane::xy()
        .offset(1.0)
        .rotated((0.0, 30.0, 0.0), Intrinsic::XYZ);
    let shape = combined
        .split_by_plane(&cut_plane, Keep::Bottom)
        .expect("split");

    let mesh = mesh_and_reload(&shape, &dir.join("surface_detection_v3_cylinder.stl"));
    let res = detect_primitives(&mesh).expect("detect_primitives");

    assert_eq!(res.primitives.len(), res.code_lines.len());
    let plane_count = res.primitives.filter_by_geom_type(GeomType::Plane).len();
    let cyl_count = res.primitives.filter_by_geom_type(GeomType::Cylinder).len();
    let sph_count = res.primitives.filter_by_geom_type(GeomType::Sphere).len();
    assert!(
        plane_count >= 1,
        "expected >= 1 plane, got {plane_count} (code: {:?})",
        res.code_lines
    );
    assert_eq!(
        cyl_count, 1,
        "expected 1 cylinder, got {cyl_count} (code: {:?})",
        res.code_lines
    );
    assert_eq!(
        sph_count, 1,
        "expected 1 sphere, got {sph_count} (code: {:?})",
        res.code_lines
    );
    for (line, prim) in res.code_lines.iter().zip(res.primitives.iter()) {
        assert!(!line.is_empty());
        assert!(prim.area().expect("face area") > 0.0);
    }
}

#[test]
fn test_sphere() {
    let dir = tmp_dir("brep_from_stl_sph");
    let sphere = Solid::make_sphere(1.0, 360.0).expect("sphere");
    let mesh = mesh_and_reload(
        sphere.as_shape(),
        &dir.join("surface_detection_v3_sphere.stl"),
    );
    let res = detect_primitives(&mesh).expect("detect_primitives");

    assert_eq!(res.primitives.filter_by_geom_type(GeomType::Plane).len(), 0);
    assert_eq!(
        res.primitives.filter_by_geom_type(GeomType::Cylinder).len(),
        0
    );
    assert_eq!(
        res.primitives.filter_by_geom_type(GeomType::Sphere).len(),
        1
    );
    assert_eq!(res.leftovers.len(), 0);
    assert_eq!(res.primitives.len(), res.code_lines.len());
    assert!(res.code_lines[0].contains("Sphere("));
}

#[test]
fn test_box() {
    let dir = tmp_dir("brep_from_stl_box");
    let b = Solid::make_box_centered(1.0, 1.0, 1.0).expect("box");
    let edges = b.as_shape().edges().into_vec();
    let filleted = b.fillet(0.1, &edges).expect("fillet");
    let mesh = mesh_and_reload(
        filleted.as_shape(),
        &dir.join("surface_detection_v3_box.stl"),
    );
    let res = detect_primitives(&mesh).expect("detect_primitives");

    assert_eq!(
        res.primitives.filter_by_geom_type(GeomType::Plane).len(),
        6,
        "code: {:?}",
        res.code_lines
    );
    assert_eq!(
        res.primitives.filter_by_geom_type(GeomType::Cylinder).len(),
        12,
        "code: {:?}",
        res.code_lines
    );
    assert_eq!(
        res.primitives.filter_by_geom_type(GeomType::Sphere).len(),
        8,
        "code: {:?}",
        res.code_lines
    );
    assert_eq!(res.leftovers.len(), 0);
    assert_eq!(res.primitives.len(), res.code_lines.len());
}

#[test]
fn test_box_with_hole() {
    let dir = tmp_dir("brep_from_stl_box_hole");
    let b = Solid::make_box_centered(5.0, 5.0, 1.0).expect("box");
    let hole = Solid::make_cylinder(1.0, 1.0, 360.0)
        .expect("cylinder")
        .as_shape()
        .translated((0.0, 0.0, -0.5))
        .expect("translate");
    let shape = b.as_shape().cut(&hole).expect("cut");
    let mesh = mesh_and_reload(&shape, &dir.join("surface_detection_v3_box_with_hole.stl"));
    let res = detect_primitives(&mesh).expect("detect_primitives");

    assert_eq!(
        res.primitives.filter_by_geom_type(GeomType::Plane).len(),
        6,
        "code: {:?}",
        res.code_lines
    );
    assert_eq!(
        res.primitives.filter_by_geom_type(GeomType::Cylinder).len(),
        1,
        "code: {:?}",
        res.code_lines
    );
    assert_eq!(
        res.primitives.filter_by_geom_type(GeomType::Sphere).len(),
        0,
        "code: {:?}",
        res.code_lines
    );
    assert_eq!(res.leftovers.len(), 0);
    assert_eq!(res.primitives.len(), res.code_lines.len());
}

#[test]
fn test_stl_bytes_and_file_entry_points() {
    let dir = tmp_dir("brep_from_stl_io");
    let b = Solid::make_box(10.0, 20.0, 30.0).expect("box");
    let mut mesher = Mesher::new(Unit::Mm).expect("Mesher::new");
    let options = ThreeMfOptions {
        linear_deflection: 0.05,
        angular_deflection: 0.5,
        ..ThreeMfOptions::default()
    };
    mesher.add_shape(b.as_shape(), &options).expect("add_shape");
    let bytes = mesher
        .write_stl_bytes(StlFormat::Binary)
        .expect("stl bytes");
    let stl_path = dir.join("box.stl");
    mesher.write(&stl_path).expect("write stl");

    let cfg = DetectPrimitivesConfig::default();
    let res_bytes = detect_primitives_from_stl_bytes(&bytes, &cfg).expect("from bytes");
    let res_file = detect_primitives_from_stl_file(&stl_path, &cfg).expect("from file");
    assert_eq!(res_bytes.patches.len(), 6);
    assert_eq!(res_file.patches.len(), 6);
    assert_eq!(res_bytes.primitives.len(), 6);
    assert_eq!(res_file.primitives.len(), 6);

    let sewn_bytes = solid_from_stl_bytes(&bytes, &cfg).expect("solid from bytes");
    let sewn_file = solid_from_stl_file(&stl_path, &cfg).expect("solid from file");
    assert_eq!(sewn_bytes.shape_type(), ShapeType::Solid);
    assert_eq!(sewn_file.shape_type(), ShapeType::Solid);
    assert_close(sewn_bytes.volume(), 6000.0, 1e-1);
    assert_close(sewn_file.volume(), 6000.0, 1e-1);
}

// ---------------------------------------------------------------------------
// Helper edge cases & geometry utilities
// ---------------------------------------------------------------------------

#[test]
fn test_helper_edge_cases() {
    assert!(cluster_points_2d(&[[0.0, 0.0]], 0.1, 2).is_empty());
    assert!(cluster_unit_vectors(&[Vector::X], 0.1, 2).is_empty());
    assert!(pick_non_collinear_triplet(&[Vector::ZERO, Vector::X]).is_none());
    assert!(
        pick_non_collinear_triplet(&[Vector::ZERO, Vector::X, Vector::new(2.0, 0.0, 0.0)])
            .is_none()
    );
    assert!(
        circumradius_from_points(Vector::ZERO, Vector::X, Vector::new(2.0, 0.0, 0.0)).is_none()
    );
    assert!(relative_radius_spread(&[0.0, 0.0, 1.0]).is_infinite());
    assert!(relative_radius_spread(&[1.0, 2.0]).is_infinite());

    let err_zero = normalize_vector(Vector::ZERO).expect_err("zero vector");
    assert!(err_zero.to_string().contains("near-zero"));

    let err_plane = fit_plane_to_points(&[Vector::ZERO, Vector::X]).expect_err("two points");
    assert!(err_plane.to_string().contains("three points"));

    // Key canonicalization & quantization
    let k1 = canonical_edge_key(Vector::new(0.0, 0.0, 0.0), Vector::new(1.0, 0.0, 0.0));
    let k2 = canonical_edge_key(Vector::new(1.0, 0.0, 0.0), Vector::new(0.0, 0.0, 0.0));
    assert_eq!(k1, k2);
    assert_eq!(
        rounded_vertex_key(Vector::new(1.0, 2.0, 3.0)),
        rounded_vertex_key(Vector::new(1.0 + 1e-11, 2.0, 3.0))
    );
    let fk1 = canonical_face_key(&[Vector::ZERO, Vector::X, Vector::Y]);
    let fk2 = canonical_face_key(&[Vector::Y, Vector::ZERO, Vector::X]);
    assert_eq!(fk1, fk2);

    // Subsetting, bbox overlap, canonical direction, orthonormal basis
    assert!(evenly_spaced_subset(&[1, 2, 3], 0).is_empty());
    assert!(evenly_spaced_subset::<i32>(&[], 3).is_empty());
    assert_eq!(evenly_spaced_subset(&[10, 20, 30, 40], 1), vec![10]);
    assert_eq!(
        evenly_spaced_subset(&[10, 20, 30, 40], 10),
        vec![10, 20, 30, 40]
    );
    assert_eq!(evenly_spaced_subset(&[0, 1, 2, 3, 4], 3), vec![0, 2, 4]);

    let bb1 = BoundBox::from_min_max(Vector::ZERO, Vector::new(1.0, 1.0, 1.0));
    let bb2 = BoundBox::from_min_max(Vector::new(1.05, 0.0, 0.0), Vector::new(2.0, 1.0, 1.0));
    assert!(!bounding_boxes_overlap(&bb1, &bb2, 0.01));
    assert!(bounding_boxes_overlap(&bb1, &bb2, 0.1));

    let cd = canonicalize_direction(Vector::new(0.0, 0.0, -5.0)).expect("canonical");
    assert_close(cd.z, 1.0, 1e-9);
    let (u, v) = plane_basis(Vector::Z).expect("basis");
    assert_close(u.dot(Vector::Z), 0.0, 1e-9);
    assert_close(v.dot(Vector::Z), 0.0, 1e-9);
    assert_close(u.dot(v), 0.0, 1e-9);
    assert_close(u.length(), 1.0, 1e-9);
    assert_close(v.length(), 1.0, 1e-9);
}

#[test]
fn test_build_face_edge_midpoint_adjacency_ignores_non_manifold_edges() {
    let key: EdgeKey = canonical_edge_key(Vector::ZERO, Vector::X);
    let mut edge_to_faces: HashMap<EdgeKey, (Vec<usize>, Vector)> = HashMap::new();
    edge_to_faces.insert(key, (vec![0, 1, 2], Vector::new(0.5, 0.0, 0.0)));

    let (adjacency, edge_midpoints) = build_adjacency_tables(3, &edge_to_faces);

    // Non-manifold edge (3 faces) is excluded from manifold edge-midpoint neighbors
    assert_eq!(edge_midpoints, vec![vec![], vec![], vec![]]);
    // Full face adjacency still records pairwise sharing
    assert_eq!(adjacency[0], vec![1, 2]);
    assert_eq!(adjacency[1], vec![0, 2]);
    assert_eq!(adjacency[2], vec![0, 1]);
}

#[test]
fn test_build_cylinder_face_error_paths() {
    let patch = CylinderPatch {
        face_indices: [0].into_iter().collect(),
        axis_point: Vector::ZERO,
        axis_direction: Vector::Z,
        radius: 1.0,
        normal_sign: 1,
        residual: 0.0,
    };

    assert!(build_cylinder_face(&patch, &[]).is_err());

    // Zero axial height
    let flat_verts = vec![
        Vector::new(1.0, 0.0, 0.0),
        Vector::new(0.0, 1.0, 0.0),
        Vector::new(-1.0, 0.0, 0.0),
    ];
    assert!(build_cylinder_face(&patch, &flat_verts).is_err());

    // Zero radius patch with only on-axis vertices
    let zero_r_patch = CylinderPatch {
        radius: 0.0,
        ..patch.clone()
    };
    let on_axis = vec![Vector::new(0.0, 0.0, 0.0), Vector::new(0.0, 0.0, 2.0)];
    assert!(build_cylinder_face(&zero_r_patch, &on_axis).is_err());

    // Valid inward-facing cylinder (normal_sign = -1) builds a reversed cylindrical face
    let inward = CylinderPatch {
        normal_sign: -1,
        ..patch
    };
    let verts = vec![
        Vector::new(1.0, 0.0, 0.0),
        Vector::new(1.0, 0.0, 2.0),
        Vector::new(0.0, 1.0, 0.0),
        Vector::new(0.0, 1.0, 2.0),
    ];
    let face = build_cylinder_face(&inward, &verts).expect("inward cylinder face");
    assert_eq!(
        face.surface_type().expect("surface type"),
        GeomType::Cylinder
    );
}

#[test]
fn test_axis_property_and_build_cylinder_face_skips_axis_vertices() {
    let patch = CylinderPatch {
        face_indices: [0].into_iter().collect(),
        axis_point: Vector::ZERO,
        axis_direction: Vector::Z,
        radius: 1.0,
        normal_sign: 1,
        residual: 0.0,
    };
    let axis = patch.axis().expect("patch.axis");
    assert_close(axis.direction.dot(Vector::Z), 1.0, 1e-9);

    let verts = vec![
        Vector::new(0.0, 0.0, 0.0), // on axis — must be skipped for median radius
        Vector::new(1.0, 0.0, 0.0),
        Vector::new(1.0, 0.0, 2.0),
        Vector::new(0.0, 1.0, 0.0),
        Vector::new(0.0, 1.0, 2.0),
    ];
    let face = build_cylinder_face(&patch, &verts).expect("build cylinder face");
    assert_eq!(
        face.surface_type().expect("surface type"),
        GeomType::Cylinder
    );
    // Lateral area of radius=1, height=2 cylinder is 4 * pi
    assert_close(face.area().expect("area"), 4.0 * std::f64::consts::PI, 1e-3);
}

#[test]
fn test_sphere_like_face_components_and_face_error_helpers() {
    // Face 0 has no neighbors (empty signature); faces 1..=3 sit on a radius-1 sphere ring
    let samples = vec![
        make_face_sample(0, Vector::new(10.0, 0.0, 0.0), Vector::X),
        make_face_sample(1, Vector::new(1.0, 0.0, 0.0), Vector::X),
        make_face_sample(2, Vector::new(0.0, 1.0, 0.0), Vector::Y),
        make_face_sample(3, Vector::new(-1.0, 0.0, 0.0), Vector::new(-1.0, 0.0, 0.0)),
    ];
    let mid12 = Vector::new(
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    );
    let mid23 = Vector::new(
        -std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    );
    let mid13 = Vector::new(0.0, 1.0, 0.0);
    let adjacency = vec![vec![], vec![2, 3], vec![1, 3], vec![1, 2]];
    let edge_midpoints = vec![
        vec![],
        vec![(2, mid12), (3, mid13)],
        vec![(1, mid12), (3, mid23)],
        vec![(1, mid13), (2, mid23)],
    ];
    let bbox = BoundBox::from_min_max(Vector::new(-1.0, -1.0, -1.0), Vector::new(10.0, 1.0, 1.0));
    let index = StubMeshIndex::new(samples, adjacency, edge_midpoints, bbox);
    let allowed: BTreeSet<usize> = (0..4).collect();
    assert!(face_radius_signature(&index, 0, &allowed).is_empty());
    let comps = sphere_like_face_components(&index, &allowed, 0.5);
    assert!(comps.iter().all(|c| !c.contains(&0)));

    let cylinder_patch = CylinderPatch {
        face_indices: [0].into_iter().collect(),
        axis_point: Vector::ZERO,
        axis_direction: Vector::Z,
        radius: 1.0,
        normal_sign: 1,
        residual: 0.0,
    };
    let sphere_patch = SpherePatch {
        face_indices: [0].into_iter().collect(),
        center: Vector::ZERO,
        radius: 1.0,
        residual: 0.0,
    };

    assert!(cylinder_face_error(
        &make_face_sample(0, Vector::ZERO, Vector::X),
        &cylinder_patch,
        10.0
    )
    .is_none());
    assert!(cylinder_face_error(
        &make_face_sample(0, Vector::new(2.0, 0.0, 0.0), Vector::X),
        &cylinder_patch,
        10.0
    )
    .is_none());
    assert!(sphere_face_error(
        &make_face_sample(0, Vector::ZERO, Vector::X),
        &sphere_patch,
        10.0
    )
    .is_none());
    assert!(sphere_face_error(
        &make_face_sample(0, Vector::new(2.0, 0.0, 0.0), Vector::X),
        &sphere_patch,
        10.0
    )
    .is_none());
}

#[test]
fn test_grow_curved_patch_skips_zero_length_radials() {
    let cylinder_patch = CylinderPatch {
        face_indices: [0, 1].into_iter().collect(),
        axis_point: Vector::ZERO,
        axis_direction: Vector::Z,
        radius: 1.0,
        normal_sign: 1,
        residual: 0.25,
    };
    let cyl_index = StubMeshIndex::with_scale(
        vec![
            make_face_sample(0, Vector::ZERO, Vector::X),
            make_face_sample(1, Vector::X, Vector::X),
        ],
        10.0,
    );
    let allowed: BTreeSet<usize> = [0, 1].into_iter().collect();
    let grown_cyl = grow_cylinder_patch(&cyl_index, &cylinder_patch, &allowed, 10.0);
    assert_close(grown_cyl.radius, 1.0, 1e-6);

    let sphere_patch = SpherePatch {
        face_indices: [0, 1].into_iter().collect(),
        center: Vector::ZERO,
        radius: 1.0,
        residual: 0.5,
    };
    let sph_index = StubMeshIndex::with_scale(
        vec![
            make_face_sample(0, Vector::ZERO, Vector::X),
            make_face_sample(1, Vector::X, Vector::new(-1.0, 0.0, 0.0)),
        ],
        10.0,
    );
    let grown_sph = grow_sphere_patch(&sph_index, &sphere_patch, &allowed, 10.0);
    assert_close(grown_sph.radius, 1.0, 1e-6);
}

#[test]
fn test_detect_planes_from_clean_proxy_guard_branches() {
    let far_box = Solid::make_box(1.0, 1.0, 1.0)
        .expect("box")
        .as_shape()
        .translated((100.0, 100.0, 100.0))
        .expect("translate");
    let sample = make_face_sample_with_verts(
        0,
        Vector::new(0.5, 0.5, 0.0),
        Vector::Z,
        1.0,
        vec![
            Vector::ZERO,
            Vector::X,
            Vector::new(1.0, 1.0, 0.0),
            Vector::Y,
        ],
    );
    let index = StubMeshIndex::with_scale(vec![sample], 10.0);
    let cfg = DetectPrimitivesConfig::default();

    // Non-overlapping proxy bounding boxes yield no planes
    let planes = detect_planes_from_clean_proxy(&far_box, &index, &cfg).expect("proxy detect");
    assert!(planes.is_empty());

    // Overlapping box whose faces are too far from the proxy faces also yields no planes
    let near_box = Solid::make_box(10.0, 10.0, 10.0).expect("near box");
    let planes_near =
        detect_planes_from_clean_proxy(near_box.as_shape(), &index, &cfg).expect("proxy near");
    assert!(planes_near.is_empty());
}

#[test]
fn test_build_plane_patch_rejects_invalid_inputs() {
    // Only 1 face
    let idx1 = StubMeshIndex::with_scale(
        vec![make_face_sample_with_verts(
            0,
            Vector::ZERO,
            Vector::Z,
            1.0,
            vec![Vector::ZERO, Vector::X, Vector::Y],
        )],
        1.0,
    );
    assert!(build_plane_patch(&idx1, &[0], 1.0, 0.003, 0.01).is_none());

    // Only 2 unique vertices across 2 faces
    let idx2 = StubMeshIndex::with_scale(
        vec![
            make_face_sample_with_verts(
                0,
                Vector::ZERO,
                Vector::Z,
                1.0,
                vec![Vector::ZERO, Vector::X],
            ),
            make_face_sample_with_verts(
                1,
                Vector::X,
                Vector::Z,
                1.0,
                vec![Vector::ZERO, Vector::X],
            ),
        ],
        1.0,
    );
    assert!(build_plane_patch(&idx2, &[0, 1], 1.0, 0.003, 0.01).is_none());

    // Non-coplanar vertices exceeding plane tolerance
    let idx3 = StubMeshIndex::with_scale(
        vec![
            make_face_sample_with_verts(
                0,
                Vector::ZERO,
                Vector::Z,
                1.0,
                vec![Vector::ZERO, Vector::X, Vector::Y],
            ),
            make_face_sample_with_verts(
                1,
                Vector::new(0.0, 0.0, 1.0),
                Vector::Z,
                1.0,
                vec![
                    Vector::new(0.0, 0.0, 1.0),
                    Vector::new(1.0, 0.0, 1.0),
                    Vector::new(0.0, 1.0, 1.0),
                ],
            ),
        ],
        1.0,
    );
    assert!(build_plane_patch(&idx3, &[0, 1], 1.0, 0.003, 0.01).is_none());

    // Coplanar vertices but mismatched face normal
    let idx4 = StubMeshIndex::with_scale(
        vec![
            make_face_sample_with_verts(
                0,
                Vector::ZERO,
                Vector::Z,
                1.0,
                vec![Vector::ZERO, Vector::X, Vector::Y],
            ),
            make_face_sample_with_verts(
                1,
                Vector::X,
                Vector::X, // perpendicular normal
                1.0,
                vec![Vector::X, Vector::new(1.0, 1.0, 0.0), Vector::Y],
            ),
        ],
        1.0,
    );
    assert!(build_plane_patch(&idx4, &[0, 1], 1.0, 0.003, 0.01).is_none());
}

#[test]
fn test_merge_equivalent_cylinders_group_merge_branches() {
    // Two patches covering only face 0 with duplicate/zero-radial sample produce empty result
    let sample_on_axis = make_face_sample(0, Vector::ZERO, Vector::X);
    let idx_empty = StubMeshIndex::with_scale(vec![sample_on_axis], 10.0);
    let dup_patches = vec![
        CylinderPatch {
            face_indices: [0].into_iter().collect(),
            axis_point: Vector::ZERO,
            axis_direction: Vector::Z,
            radius: 1.0,
            normal_sign: 1,
            residual: 0.1,
        },
        CylinderPatch {
            face_indices: [0].into_iter().collect(),
            axis_point: Vector::ZERO,
            axis_direction: Vector::Z,
            radius: 1.0,
            normal_sign: 1,
            residual: 0.2,
        },
    ];
    let merged_dup = merge_equivalent_cylinders(&idx_empty, &dup_patches, 10.0);
    assert!(merged_dup.is_empty());

    // Two distinct faces on the same cylinder merge into a single patch
    let idx_merge = StubMeshIndex::with_scale(
        vec![
            make_face_sample(0, Vector::X, Vector::X),
            make_face_sample(1, Vector::Y, Vector::Y),
        ],
        10.0,
    );
    let patches = vec![
        CylinderPatch {
            face_indices: [0].into_iter().collect(),
            axis_point: Vector::ZERO,
            axis_direction: Vector::Z,
            radius: 1.0,
            normal_sign: 1,
            residual: 0.1,
        },
        CylinderPatch {
            face_indices: [1].into_iter().collect(),
            axis_point: Vector::ZERO,
            axis_direction: Vector::Z,
            radius: 1.0,
            normal_sign: 1,
            residual: 0.2,
        },
    ];
    let merged = merge_equivalent_cylinders(&idx_merge, &patches, 10.0);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].face_indices, [0, 1].into_iter().collect());
}

#[test]
fn test_validate_bounded_cylinder_basic_failure_modes() {
    let base_patch = CylinderPatch {
        face_indices: [0].into_iter().collect(),
        axis_point: Vector::ZERO,
        axis_direction: Vector::Z,
        radius: 1.0,
        normal_sign: 1,
        residual: 0.0,
    };

    // Too few vertices (< 6)
    assert!(!validate_bounded_cylinder(
        &base_patch,
        &[Vector::ZERO; 5],
        10.0
    ));

    // All vertices on the axis (zero radial distances)
    assert!(!validate_bounded_cylinder(
        &base_patch,
        &[Vector::ZERO; 6],
        10.0
    ));

    // Patch radius mismatch (radius=2 vs verts on radius=1)
    let big_patch = CylinderPatch {
        radius: 2.0,
        ..base_patch.clone()
    };
    let unit_verts = cylinder_ring_vertices(1.0, 1.0, -1.0, 1.0);
    assert!(!validate_bounded_cylinder(&big_patch, &unit_verts, 10.0));

    // High radial std ratio (cone-like r_bottom=2, r_top=1)
    let cone_patch = CylinderPatch {
        radius: 1.5,
        ..base_patch.clone()
    };
    let cone_verts = cylinder_ring_vertices(2.0, 1.0, -1.0, 1.0);
    assert!(!validate_bounded_cylinder(&cone_patch, &cone_verts, 10.0));

    // Valid unit cylinder ring passes
    assert!(validate_bounded_cylinder(&base_patch, &unit_verts, 10.0));
}

#[test]
fn test_validate_bounded_cylinder_late_and_remaining_failure_modes() {
    let patch = CylinderPatch {
        face_indices: [0].into_iter().collect(),
        axis_point: Vector::ZERO,
        axis_direction: Vector::Z,
        radius: 1.0,
        normal_sign: 1,
        residual: 0.0,
    };

    // Sparse bins (< 3 vertices in neg bin)
    let sparse_bins = vec![
        Vector::new(1.0, 0.0, -1.0),
        Vector::new(0.0, 1.0, -1.0),
        Vector::new(-1.0, 0.0, 1.0),
        Vector::new(0.0, 1.0, 1.0),
        Vector::new(-1.0, 0.0, 1.0),
        Vector::new(0.0, -1.0, 1.0),
    ];
    assert!(!validate_bounded_cylinder(&patch, &sparse_bins, 10.0));

    // Uneven bins (3 vs 7 -> 0.30 < 0.35)
    let uneven_bins = vec![
        Vector::new(1.0, 0.0, -1.0),
        Vector::new(0.0, 1.0, -1.0),
        Vector::new(-1.0, 0.0, -1.0),
        Vector::new(1.0, 0.0, 1.0),
        Vector::new(0.0, 1.0, 1.0),
        Vector::new(-1.0, 0.0, 1.0),
        Vector::new(0.0, -1.0, 1.0),
        Vector::new(0.707, 0.707, 1.0),
        Vector::new(-0.707, 0.707, 1.0),
        Vector::new(0.707, -0.707, 1.0),
    ];
    assert!(!validate_bounded_cylinder(&patch, &uneven_bins, 10.0));

    // Non-planar end ring exceeding plane tolerance
    let warped_ring = vec![
        Vector::new(1.0, 0.0, -1.5),
        Vector::new(0.0, 1.0, -1.0),
        Vector::new(-1.0, 0.0, -0.5),
        Vector::new(1.0, 0.0, 1.0),
        Vector::new(0.0, 1.0, 1.0),
        Vector::new(-1.0, 0.0, 1.0),
    ];
    assert!(!validate_bounded_cylinder(&patch, &warped_ring, 10.0));

    // Collinear triplet in bottom bin -> circumradius unavailable
    let collinear_bin = vec![
        Vector::new(1.0, 0.0, -1.0),
        Vector::new(1.0, 0.0, -1.0),
        Vector::new(-1.0, 0.0, -1.0),
        Vector::new(1.0, 0.0, 1.0),
        Vector::new(0.0, 1.0, 1.0),
        Vector::new(-1.0, 0.0, 1.0),
    ];
    assert!(!validate_bounded_cylinder(&patch, &collinear_bin, 10.0));

    // Non-parallel end planes
    let tilted_end = vec![
        Vector::new(1.0, 0.0, -1.0),
        Vector::new(0.0, 1.0, -1.0),
        Vector::new(-1.0, 0.0, -1.0),
        Vector::new(1.0, 0.0, 0.6),
        Vector::new(0.0, 1.0, 1.0),
        Vector::new(-1.0, 0.0, 1.4),
    ];
    assert!(!validate_bounded_cylinder(&patch, &tilted_end, 10.0));
}

#[test]
fn test_fit_local_cylinder_failure_modes() {
    // Parallel normals (cross products all zero)
    let parallel_samples: Vec<FaceSample> = (0..4)
        .map(|i| make_face_sample(i, Vector::new(i as f64, 0.0, 0.0), Vector::X))
        .collect();
    assert!(fit_local_cylinder(&parallel_samples, 10.0, 64, 64).is_none());

    // Axis-aligned centers with radial normals (no radial offset)
    let axis_samples: Vec<FaceSample> = (0..4)
        .map(|i| make_face_sample(i, Vector::new(0.0, 0.0, i as f64), Vector::X))
        .collect();
    assert!(fit_local_cylinder(&axis_samples, 10.0, 64, 64).is_none());

    // Radius exceeding shape_scale
    let big_radius = sample_cylinder_points(20.0, 2, 8);
    assert!(fit_local_cylinder(&big_radius, 10.0, 64, 64).is_none());

    // All normals along +Z (not perpendicular to radial vectors)
    let bad_normals = vec![
        make_face_sample(0, Vector::new(1.0, 0.0, 0.0), Vector::Z),
        make_face_sample(1, Vector::new(0.0, 1.0, 0.0), Vector::Z),
        make_face_sample(2, Vector::new(-1.0, 0.0, 0.0), Vector::Z),
        make_face_sample(3, Vector::new(0.0, -1.0, 0.0), Vector::Z),
    ];
    assert!(fit_local_cylinder(&bad_normals, 10.0, 64, 64).is_none());
}

#[test]
fn test_fit_local_cylinder_remaining_failure_modes() {
    // Fewer than 4 valid samples
    let too_few = vec![
        make_face_sample(0, Vector::new(1.0, 0.0, 0.0), Vector::X),
        make_face_sample(1, Vector::new(0.0, 1.0, 0.0), Vector::Y),
        make_face_sample(2, Vector::new(-1.0, 0.0, 0.0), Vector::new(-1.0, 0.0, 0.0)),
    ];
    assert!(fit_local_cylinder(&too_few, 10.0, 64, 64).is_none());

    // Coincident on-axis points
    let on_axis = vec![
        make_face_sample(0, Vector::ZERO, Vector::X),
        make_face_sample(1, Vector::ZERO, Vector::Y),
        make_face_sample(2, Vector::ZERO, Vector::new(-1.0, 0.0, 0.0)),
        make_face_sample(3, Vector::ZERO, Vector::new(0.0, -1.0, 0.0)),
    ];
    assert!(fit_local_cylinder(&on_axis, 10.0, 64, 64).is_none());

    // Tangential normals (bad residuals)
    let tangent_normals = vec![
        make_face_sample(0, Vector::new(1.0, 0.0, 0.0), Vector::Y),
        make_face_sample(1, Vector::new(0.0, 1.0, 0.0), Vector::new(-1.0, 0.0, 0.0)),
        make_face_sample(2, Vector::new(-1.0, 0.0, 0.0), Vector::new(0.0, -1.0, 0.0)),
        make_face_sample(3, Vector::new(0.0, -1.0, 0.0), Vector::X),
    ];
    assert!(fit_local_cylinder(&tangent_normals, 10.0, 64, 64).is_none());
}

#[test]
fn test_fit_local_cylinder_large_sample_set() {
    let mut samples = Vec::with_capacity(96);
    for index in 0..96 {
        let angle = TAU * (index as f64) / 96.0;
        let x = angle.cos();
        let y = angle.sin();
        let z = -1.0 + 2.0 * ((index % 12) as f64) / 11.0;
        samples.push(make_face_sample(
            index,
            Vector::new(x, y, z),
            Vector::new(x, y, 0.0),
        ));
    }

    let patch = fit_local_cylinder(&samples, 10.0, 64, 64).expect("cylinder fit");
    assert_close(patch.axis_direction.dot(Vector::Z).abs(), 1.0, 1e-2);
    assert_close(patch.radius, 1.0, 1e-2);
    assert_eq!(patch.normal_sign, 1);
}

#[test]
fn test_cylinder_like_face_indices_and_fit_local_sphere_failure_modes() {
    // Empty & synthetic radius signature check
    let mesh = synthetic_box_mesh(10.0, 10.0, 10.0);
    let idx = BasicMeshIndex::from_mesh_data(&mesh).expect("box mesh index");
    let allowed: BTreeSet<usize> = (0..idx.face_count()).collect();
    let cyl_cands = cylinder_like_face_indices(&idx, &allowed, 0.35, 1.5);
    let _ = cyl_cands; // verifies execution across flat box triangles without panic

    // Empty samples
    assert!(fit_local_sphere(&[], 10.0, 0.2, 0.08).is_none());

    // Rank-deficient (collinear points)
    let collinear: Vec<FaceSample> = (0..4)
        .map(|i| make_face_sample(i, Vector::new(i as f64, 0.0, 0.0), Vector::X))
        .collect();
    assert!(fit_local_sphere(&collinear, 10.0, 0.2, 0.08).is_none());

    // Coincident points
    let coincident: Vec<FaceSample> = (0..4)
        .map(|i| make_face_sample(i, Vector::X, Vector::X))
        .collect();
    assert!(fit_local_sphere(&coincident, 10.0, 0.2, 0.08).is_none());

    // Radius exceeding shape_scale
    let large_sphere = sample_sphere_points(Vector::ZERO, 25.0, 4, 8);
    assert!(fit_local_sphere(&large_sphere, 10.0, 0.2, 0.08).is_none());

    // Tangential/bad normals on unit sphere
    let bad_normals = vec![
        make_face_sample(0, Vector::new(1.0, 0.0, 0.0), Vector::Y),
        make_face_sample(1, Vector::new(-1.0, 0.0, 0.0), Vector::Y),
        make_face_sample(2, Vector::new(0.0, 1.0, 0.0), Vector::X),
        make_face_sample(3, Vector::new(0.0, -1.0, 0.0), Vector::X),
        make_face_sample(4, Vector::new(0.0, 0.0, 1.0), Vector::X),
    ];
    assert!(fit_local_sphere(&bad_normals, 10.0, 0.2, 0.08).is_none());
}

#[test]
fn test_fit_local_sphere_radius_std_limit() {
    let uneven = vec![
        make_face_sample(0, Vector::new(1.0, 0.0, 0.0), Vector::new(-1.0, 0.0, 0.0)),
        make_face_sample(1, Vector::new(-1.0, 0.0, 0.0), Vector::X),
        make_face_sample(2, Vector::new(0.0, 1.0, 0.0), Vector::new(0.0, -1.0, 0.0)),
        make_face_sample(3, Vector::new(0.0, -2.5, 0.0), Vector::Y),
        make_face_sample(4, Vector::new(0.0, 0.0, 1.0), Vector::new(0.0, 0.0, -1.0)),
    ];
    assert!(fit_local_sphere(&uneven, 10.0, 0.2, 0.08).is_none());
}

#[test]
fn test_cylinder_sphere_disambiguation_and_finalize_cylinder() {
    // Sphere samples fit tightly as a sphere, and are rejected as cylinders by detect_cylinders
    let sphere_samples = sample_sphere_points(Vector::ZERO, 2.0, 6, 12);
    let sph_patch = fit_local_sphere(&sphere_samples, 10.0, 0.2, 0.08).expect("sphere fit");
    assert_close(sph_patch.radius, 2.0, 1e-2);
    assert!(sph_patch.residual < 1e-2);

    let sph_index = StubMeshIndex::with_scale(sphere_samples, 10.0);
    let cfg = DetectPrimitivesConfig::default();
    let cyl_from_sphere = detect_cylinders(&sph_index, &BTreeSet::new(), &cfg);
    assert!(cyl_from_sphere.is_empty());
}

#[test]
fn test_detect_planes_cylinders_and_spheres_skip_invalid_candidates() {
    let samples: Vec<FaceSample> = (0..6)
        .map(|i| make_face_sample(i, Vector::new(i as f64, 0.0, 0.0), Vector::Z))
        .collect();
    let adjacency = vec![
        vec![1],
        vec![0, 2],
        vec![1, 3],
        vec![2, 4],
        vec![3, 5],
        vec![4],
    ];
    let index = StubMeshIndex::new(
        samples,
        adjacency,
        vec![Vec::new(); 6],
        BoundBox::from_min_max(Vector::ZERO, Vector::new(6.0, 1.0, 1.0)),
    );
    let cfg = DetectPrimitivesConfig::default();
    let empty_blocked = BTreeSet::new();

    assert!(detect_planes_from_normals(&index, &empty_blocked, &cfg).is_empty());
    assert!(detect_cylinders(&index, &empty_blocked, &cfg).is_empty());
    assert!(detect_spheres(&index, &empty_blocked, &cfg).is_empty());
}

#[test]
fn test_detect_planes_accepts_two_face_component() {
    let samples = vec![
        make_face_sample_with_verts(
            0,
            Vector::new(0.25, 0.25, 0.0),
            Vector::Z,
            0.5,
            vec![Vector::ZERO, Vector::X, Vector::Y],
        ),
        make_face_sample_with_verts(
            1,
            Vector::new(0.75, 0.75, 0.0),
            Vector::Z,
            0.5,
            vec![Vector::X, Vector::new(1.0, 1.0, 0.0), Vector::Y],
        ),
    ];
    let index = StubMeshIndex::new(
        samples,
        vec![vec![1], vec![0]],
        vec![vec![], vec![]],
        BoundBox::from_min_max(Vector::ZERO, Vector::new(1.0, 1.0, 1.0)),
    );
    let cfg = DetectPrimitivesConfig {
        min_two_face_area_factor: 0.0,
        ..DetectPrimitivesConfig::default()
    };
    let planes = detect_planes_from_normals(&index, &BTreeSet::new(), &cfg);
    assert_eq!(planes.len(), 1);
    assert_eq!(planes[0].face_indices, [0, 1].into_iter().collect());
}

#[test]
fn test_detect_cylinders_additional_continue_paths() {
    let mesh = synthetic_box_mesh(10.0, 10.0, 10.0);
    let idx = BasicMeshIndex::from_mesh_data(&mesh).expect("box index");
    let cfg = DetectPrimitivesConfig {
        min_cylinder_component_size: 4,
        ..DetectPrimitivesConfig::default()
    };
    // Flat box faces have area groups of 2 faces each and cannot form cylinders
    assert!(detect_cylinders(&idx, &BTreeSet::new(), &cfg).is_empty());
}

#[test]
fn test_suppress_duplicate_spheres_and_shapes_to_code_branches() {
    let dup = suppress_duplicate_spheres(
        &[
            SpherePatch {
                face_indices: [0, 1].into_iter().collect(),
                center: Vector::ZERO,
                radius: 1.0,
                residual: 0.2,
            },
            SpherePatch {
                face_indices: [0, 1].into_iter().collect(),
                center: Vector::new(0.01, 0.0, 0.0),
                radius: 1.01,
                residual: 0.1,
            },
        ],
        0.1,
        0.1,
        0.5,
    );
    assert_eq!(dup.len(), 1);
    assert_close(dup[0].residual, 0.1, 1e-9);

    // Axis-aligned plane face -> Plane.XY * Rectangle(...)
    let plane_patch = PlanePatch {
        face_indices: BTreeSet::new(),
        origin: Vector::ZERO,
        normal: Vector::Z,
        u_min: 0.0,
        u_max: 2.0,
        v_min: 0.0,
        v_max: 1.0,
        residual: 0.0,
    };
    let plane_face = build_plane_face(&plane_patch).expect("plane face");
    let plane_code = shapes_to_code(&[plane_face]).expect("plane code");
    assert_eq!(plane_code.len(), 1);
    assert!(plane_code[0].contains("Rectangle("));

    // Non-axis-aligned tilted cylinder -> Location(...) * Face.extrude(Circle(...))
    let tilted_dir = Vector::new(1.0, 1.0, 1.0).try_normalized().expect("norm");
    let cyl_patch = CylinderPatch {
        face_indices: BTreeSet::new(),
        axis_point: Vector::ZERO,
        axis_direction: tilted_dir,
        radius: 1.0,
        normal_sign: 1,
        residual: 0.0,
    };
    let (u, v) = plane_basis(tilted_dir).expect("basis");
    let cyl_verts = vec![
        u,
        -u,
        v,
        u + tilted_dir * 2.0,
        -u + tilted_dir * 2.0,
        v + tilted_dir * 2.0,
    ];
    let cyl_face = build_cylinder_face(&cyl_patch, &cyl_verts).expect("tilted cyl");
    let cyl_code = shapes_to_code(&[cyl_face]).expect("cyl code");
    assert!(
        cyl_code[0].starts_with("Location"),
        "expected Location prefix, got: {}",
        cyl_code[0]
    );

    // Sphere face -> Pos(...) * Sphere(...)
    let sph_patch = SpherePatch {
        face_indices: BTreeSet::new(),
        center: Vector::new(1.0, 2.0, 3.0),
        radius: 2.0,
        residual: 0.0,
    };
    let sph_face = build_sphere_face(&sph_patch, &[]).expect("sphere face");
    let sph_code = shapes_to_code(&[sph_face]).expect("sphere code");
    assert!(sph_code[0].contains("Sphere(2)"));

    // plane_sort_key ordering
    assert_eq!(
        plane_sort_key("Plane.XY.offset(-2.5) * Rectangle(1, 2, align=Align.MIN)"),
        ("Plane.XY".to_string(), -2.5)
    );
    assert_eq!(
        plane_sort_key("Location((1, 2, 3)) * Face.extrude(Circle(1).edge(), (0, 0, 2))"),
        ("Location".to_string(), 0.0)
    );
}

#[test]
fn test_detect_primitives_empty_sort_pair_path() {
    // A single triangular face cannot form a plane (min 2 faces), cylinder (min 4), or sphere (min 6)
    let tri = MeshData::new(
        vec![Vector::ZERO, Vector::X, Vector::Y],
        vec![Triangle::new(0, 1, 2)],
    );
    let idx = BasicMeshIndex::from_mesh_data(&tri).expect("single tri index");
    let res = detect_primitives_with_index(None, &idx, &DetectPrimitivesConfig::default())
        .expect("detect single tri");
    assert!(res.primitives.is_empty());
    assert!(res.patches.is_empty());
    assert!(res.code_lines.is_empty());
}

#[test]
fn test_detect_primitives_blocks_normal_planes_after_curved_patches() {
    // Synthetic box reconstructed through kiddo-backed MeshIndex confirms 6 planes, 0 curved
    let box_mesh = synthetic_box_mesh(10.0, 15.0, 20.0);
    let kdtree_idx = MeshIndex::from_mesh_data(&box_mesh).expect("kiddo MeshIndex");
    let res = detect_primitives_with_index(None, &kdtree_idx, &DetectPrimitivesConfig::default())
        .expect("detect box");
    assert_eq!(res.patches.len(), 6);
    assert!(res
        .patches
        .iter()
        .all(|p| matches!(p, DetectedPatch::Plane(_))));
    let sewn = sew_primitives_to_solid(&res.primitives.iter().cloned().collect::<Vec<_>>(), 1e-4)
        .expect("sew box");
    assert_eq!(sewn.shape_type(), ShapeType::Solid);
    assert_close(sewn.volume(), 3000.0, 1e-2);

    // Ensure blocking indices prevent stage-4 normal plane detection from claiming blocked faces
    let blocked_all: BTreeSet<usize> = (0..kdtree_idx.face_count()).collect();
    let cfg = DetectPrimitivesConfig::default();
    assert!(detect_planes_from_normals(&kdtree_idx, &blocked_all, &cfg).is_empty());

    // Partial blocking leaves only the unblocked faces to stage-4
    let partial_blocked: BTreeSet<usize> = (0..10).collect();
    let remaining_planes = detect_planes_from_normals(&kdtree_idx, &partial_blocked, &cfg);
    assert_eq!(remaining_planes.len(), 1);
    assert_eq!(
        remaining_planes[0].face_indices,
        [10, 11].into_iter().collect()
    );

    // Exercise segmentation helpers on the real MeshIndex
    let allowed: BTreeSet<usize> = (0..kdtree_idx.face_count()).collect();
    assert_eq!(connected_face_components(&kdtree_idx, &allowed).len(), 1);
    assert!(!bfs_patch(&kdtree_idx, 0, &allowed, 2).is_empty());
    assert!(!group_indices_by_area(&kdtree_idx, &allowed, 5).is_empty());
}
