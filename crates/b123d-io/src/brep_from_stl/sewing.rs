//! OCCT analytic face construction, face sewing & component extraction,
//! solid assembly, and `build123d` code generation for `brep_from_stl`.

use std::collections::BTreeSet;

use b123d_core::enums::{GeomType, ShapeType};
use b123d_core::geometry::{Plane, Pos, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{brep_builder, geom, topo_ds};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::{Face, Shape, Shell, Solid};

use super::fitting::median_scalar;
use super::segmentation::plane_basis;
use super::{
    canonical_face_key, CylinderPatch, DetectedPatch, MeshIndexApi, PlanePatch, SpherePatch,
    CODE_TOLERANCE, EPS,
};

// ---------------------------------------------------------------------------
// Face sewing & component mapping
// ---------------------------------------------------------------------------

/// Sew a collection of [`Face`]s together within `tolerance`, returning each
/// resulting connected component (usually [`Shell`]s or free [`Face`]s wrapped
/// as [`Shape`]).
///
/// Mirrors upstream `Face.sew_faces(group_faces)`.
pub fn sew_faces_into_components(faces: &[Face], tolerance: f64) -> Result<Vec<Shape>> {
    if faces.is_empty() {
        return Ok(Vec::new());
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "sew tolerance must be finite and positive, got {tolerance}"
        )));
    }

    let mut comp = topo_ds::shape_make_compound();
    let mut added = 0usize;
    for face in faces {
        if face.is_null() {
            continue;
        }
        let pinned = comp.as_mut().ok_or(B123dError::NullShape)?;
        topo_ds::compound_add(pinned, face.as_occt()).map_err(B123dError::occt)?;
        added += 1;
    }
    if added == 0 {
        return Ok(Vec::new());
    }

    let sewn_raw = brep_builder::sew_shapes(&comp, tolerance).map_err(B123dError::occt)?;
    let sewn = Shape::from_raw_checked(sewn_raw)?;

    match sewn.shape_type() {
        ShapeType::Compound => {
            let mut out: Vec<Shape> = sewn
                .shells()
                .into_iter()
                .map(|sh| sh.into_shape())
                .collect();
            if out.is_empty() {
                // Free faces not belonging to any shell
                out = sewn.faces().into_iter().map(|f| f.into_shape()).collect();
            }
            Ok(out)
        }
        _ => Ok(vec![sewn]),
    }
}

/// Map the faces of a sewn component back to their mesh face indices in `index`.
pub fn indices_from_sewn_component(index: &impl MeshIndexApi, component: &Shape) -> Vec<usize> {
    let mut indices = BTreeSet::new();
    for face in component.faces() {
        let verts: Vec<Vector> = face
            .as_ref()
            .vertices()
            .iter()
            .map(|v| v.center())
            .collect();
        let key = canonical_face_key(&verts);
        if let Some(idx) = index.lookup_face_key(&key) {
            indices.insert(idx);
        }
    }
    indices.into_iter().collect()
}

/// Sew reconstructed analytic faces into a [`Shell`] and promote closed shells
/// into an oriented valid [`Solid`].
///
/// Returns a [`Solid`] wrapped as [`Shape`] when sewing produces a single
/// closed shell, or the sewn [`Shell`]/[`Compound`](b123d_topology::Compound)
/// otherwise.
pub fn sew_primitives_to_solid(faces: &[Face], tolerance: f64) -> Result<Shape> {
    let components = sew_faces_into_components(faces, tolerance)?;
    if components.is_empty() {
        return Err(B123dError::NullShape);
    }

    if components.len() == 1 {
        if let Ok(shell) = Shell::try_from(components[0].clone()) {
            if shell.is_closed().unwrap_or(false) {
                if let Ok(solid) = Solid::make_solid_from_shell(&shell) {
                    let oriented = solid.orient_closed().unwrap_or(solid);
                    return Ok(oriented.into_shape());
                }
            }
            return Ok(shell.into_shape());
        }
        return Ok(components.into_iter().next().unwrap());
    }

    // Multiple shells: check if all shells are closed so outer + inner voids form a Solid
    let mut shells = Vec::new();
    for comp in &components {
        if let Ok(sh) = Shell::try_from(comp.clone()) {
            shells.push(sh);
        }
    }
    if shells.len() == components.len() && shells.iter().all(|s| s.is_closed().unwrap_or(false)) {
        // Place largest bounding-box shell first as outer shell
        shells.sort_by(|a, b| {
            let va = a
                .bounding_box(false, tolerance)
                .map(|bb| bb.size().x * bb.size().y * bb.size().z)
                .unwrap_or(0.0);
            let vb = b
                .bounding_box(false, tolerance)
                .map(|bb| bb.size().x * bb.size().y * bb.size().z)
                .unwrap_or(0.0);
            vb.total_cmp(&va)
        });
        if let Ok(solid) = Solid::make_solid_from_shells(&shells) {
            let oriented = solid.orient_closed().unwrap_or(solid);
            return Ok(oriented.into_shape());
        }
    }

    let mut comp_raw = topo_ds::shape_make_compound();
    for c in components {
        let pinned = comp_raw.as_mut().ok_or(B123dError::NullShape)?;
        topo_ds::compound_add(pinned, c.as_occt()).map_err(B123dError::occt)?;
    }
    Shape::from_raw_checked(comp_raw)
}

// ---------------------------------------------------------------------------
// Analytic primitive Face builders
// ---------------------------------------------------------------------------

/// Build a rectangular planar OCCT [`Face`] from a fitted [`PlanePatch`].
pub fn build_plane_face(patch: &PlanePatch) -> Result<Face> {
    let u_size = patch.u_max - patch.u_min;
    let v_size = patch.v_max - patch.v_min;
    if u_size <= EPS || v_size <= EPS {
        return Err(B123dError::invalid_geometry(
            "degenerate plane patch with zero extent",
        ));
    }
    let (u_vec, _v_vec) = plane_basis(patch.normal)?;
    let plane = Plane::new(patch.origin, Some(u_vec), patch.normal)?;
    Face::make_plane(&plane, patch.u_min, patch.u_max, patch.v_min, patch.v_max)
}

/// Build a cylindrical OCCT [`Face`] from a fitted [`CylinderPatch`] and its
/// support vertices.
pub fn build_cylinder_face(patch: &CylinderPatch, support_vertices: &[Vector]) -> Result<Face> {
    if support_vertices.is_empty() {
        return Err(B123dError::invalid_geometry(
            "cylinder patch has no support vertices",
        ));
    }
    let mut axis_min = f64::INFINITY;
    let mut axis_max = f64::NEG_INFINITY;
    let mut radial_distances = Vec::new();
    for &v in support_vertices {
        let offset = v - patch.axis_point;
        let axial = offset.dot(patch.axis_direction);
        axis_min = axis_min.min(axial);
        axis_max = axis_max.max(axial);
        let radial = offset - patch.axis_direction * axial;
        let r_len = radial.length();
        if r_len > EPS {
            radial_distances.push(r_len);
        }
    }
    let height = axis_max - axis_min;
    if height <= EPS {
        return Err(B123dError::invalid_geometry(
            "degenerate cylinder patch with zero axial height",
        ));
    }
    let radius = if radial_distances.is_empty() {
        patch.radius
    } else {
        median_scalar(&radial_distances)
    };
    if radius <= EPS {
        return Err(B123dError::invalid_geometry(
            "degenerate cylinder patch with zero radius",
        ));
    }

    let base_origin = patch.axis_point + patch.axis_direction * axis_min;
    let plane = Plane::from_normal(base_origin, patch.axis_direction)?;
    let cyl_solid = Solid::make_cylinder_on_plane(radius, height, plane, 360.0)?;
    let cyl_faces = cyl_solid
        .as_ref()
        .faces()
        .filter_by_geom_type(GeomType::Cylinder);
    let face = cyl_faces.into_iter().next().ok_or_else(|| {
        B123dError::invalid_geometry("expected cylindrical face while building cylinder primitive")
    })?;
    if patch.normal_sign > 0 {
        Ok(face)
    } else {
        face.reversed()
    }
}

/// Build a spherical OCCT [`Face`] from a fitted [`SpherePatch`] and its
/// support vertices.
pub fn build_sphere_face(patch: &SpherePatch, support_vertices: &[Vector]) -> Result<Face> {
    let radius = if support_vertices.is_empty() {
        patch.radius
    } else {
        let dists: Vec<f64> = support_vertices
            .iter()
            .map(|&v| (v - patch.center).length())
            .collect();
        median_scalar(&dists)
    };
    if radius <= EPS {
        return Err(B123dError::invalid_geometry(
            "degenerate sphere patch with zero radius",
        ));
    }

    let plane = Plane::from_normal(patch.center, Vector::Z)?;
    let sphere_solid = Solid::make_sphere_on_plane(radius, plane, 360.0)?;
    let sphere_faces = sphere_solid
        .as_ref()
        .faces()
        .filter_by_geom_type(GeomType::Sphere);
    sphere_faces.into_iter().next().ok_or_else(|| {
        B123dError::invalid_geometry("expected spherical face while building sphere primitive")
    })
}

/// Dispatch analytic [`Face`] construction for any [`DetectedPatch`].
pub fn build_primitive_face(patch: &DetectedPatch, index: &impl MeshIndexApi) -> Result<Face> {
    match patch {
        DetectedPatch::Plane(p) => build_plane_face(p),
        DetectedPatch::Cylinder(c) => {
            let idxs: Vec<usize> = c.face_indices.iter().copied().collect();
            let verts = index.unique_vertices(&idxs);
            build_cylinder_face(c, &verts)
        }
        DetectedPatch::Sphere(s) => {
            let idxs: Vec<usize> = s.face_indices.iter().copied().collect();
            let verts = index.unique_vertices(&idxs);
            build_sphere_face(s, &verts)
        }
    }
}

// ---------------------------------------------------------------------------
// `build123d` code generation & sorting (matching upstream `shapes_to_code`)
// ---------------------------------------------------------------------------

struct AxisPlaneConfig {
    z_dir: Vector,
    x_dir: Vector,
    name: &'static str,
    sign: f64,
    offset_fn: fn(f64, f64, f64) -> f64,
    pos_fn: fn(f64, f64, f64) -> (f64, f64),
}

const PLANE_CONFIGS: [AxisPlaneConfig; 6] = [
    AxisPlaneConfig {
        z_dir: Vector::Z,
        x_dir: Vector::X,
        name: "Plane.XY",
        sign: 1.0,
        offset_fn: |_, _, z| z,
        pos_fn: |x, y, _| (x, y),
    },
    AxisPlaneConfig {
        z_dir: Vector {
            x: 0.0,
            y: 0.0,
            z: -1.0,
        },
        x_dir: Vector::Y,
        name: "Plane.YX",
        sign: -1.0,
        offset_fn: |_, _, z| z,
        pos_fn: |x, y, _| (y, x),
    },
    AxisPlaneConfig {
        z_dir: Vector::Y,
        x_dir: Vector::Z,
        name: "Plane.ZX",
        sign: 1.0,
        offset_fn: |_, y, _| y,
        pos_fn: |x, _, z| (z, x),
    },
    AxisPlaneConfig {
        z_dir: Vector {
            x: 0.0,
            y: -1.0,
            z: 0.0,
        },
        x_dir: Vector::X,
        name: "Plane.XZ",
        sign: -1.0,
        offset_fn: |_, y, _| y,
        pos_fn: |x, _, z| (x, z),
    },
    AxisPlaneConfig {
        z_dir: Vector::X,
        x_dir: Vector::Y,
        name: "Plane.YZ",
        sign: 1.0,
        offset_fn: |x, _, _| x,
        pos_fn: |_, y, z| (y, z),
    },
    AxisPlaneConfig {
        z_dir: Vector {
            x: -1.0,
            y: 0.0,
            z: 0.0,
        },
        x_dir: Vector::Z,
        name: "Plane.ZY",
        sign: -1.0,
        offset_fn: |x, _, _| x,
        pos_fn: |_, y, z| (z, y),
    },
];

fn fmt_g6(val: f64) -> String {
    let cleaned = if val.abs() < 1e-12 { 0.0 } else { val };
    let s = format!("{cleaned:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn fmt_offset(base: &str, val: f64) -> String {
    if val.abs() < CODE_TOLERANCE {
        format!("{base} * ")
    } else {
        format!("{base}.offset({}) * ", fmt_g6(val))
    }
}

fn fmt_pos(a: f64, b: f64) -> String {
    if a.abs() < CODE_TOLERANCE && b.abs() < CODE_TOLERANCE {
        String::new()
    } else {
        format!("Pos({}, {}) * ", fmt_g6(a), fmt_g6(b))
    }
}

/// Extract a stable `(plane_name, offset)` sort key from a generated code line,
/// matching upstream `plane_sort_key`.
pub fn plane_sort_key(line: &str) -> (String, f64) {
    let name = if let Some(rest) = line.strip_prefix("Plane.") {
        let ident: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        format!("Plane.{ident}")
    } else if line.starts_with("Location") {
        "Location".to_string()
    } else {
        "ZZZ".to_string()
    };

    let offset = line
        .find(".offset(")
        .and_then(|start| {
            let after = &line[start + ".offset(".len()..];
            let end = after.find(')')?;
            after[..end].trim().parse::<f64>().ok()
        })
        .unwrap_or(0.0);

    (name, offset)
}

/// Convert reconstructed analytic primitive [`Face`]s into `build123d` code
/// expressions, matching upstream `shapes_to_code`.
pub fn shapes_to_code(primitives: &[Face]) -> Result<Vec<String>> {
    let mut code_lines = Vec::with_capacity(primitives.len());

    for face in primitives {
        match face.surface_type()? {
            GeomType::Plane => {
                let mut pln = face.geom_plane()?;
                let z_dir = pln.z_dir;
                let cfg = PLANE_CONFIGS
                    .iter()
                    .find(|c| z_dir.dot(c.z_dir) > 1.0 - CODE_TOLERANCE);
                if let Some(c) = cfg {
                    pln = Plane::new(pln.origin, Some(c.x_dir), c.z_dir)?;
                }

                let local_verts: Vec<Vector> = face
                    .as_ref()
                    .vertices()
                    .iter()
                    .map(|v| pln.to_local_coords(v.center()))
                    .collect();
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for v in &local_verts {
                    min_x = min_x.min(v.x);
                    max_x = max_x.max(v.x);
                    min_y = min_y.min(v.y);
                    max_y = max_y.max(v.y);
                }

                let global_origin = pln.from_local_coords(Vector::new(min_x, min_y, 0.0));
                pln = pln.shift_origin(global_origin)?;
                let w = (max_x - min_x).max(0.0);
                let h = (max_y - min_y).max(0.0);
                let origin = pln.origin;

                let (pln_str, pos_str) = if let Some(c) = cfg {
                    (
                        fmt_offset(c.name, c.sign * (c.offset_fn)(origin.x, origin.y, origin.z)),
                        {
                            let (pa, pb) = (c.pos_fn)(origin.x, origin.y, origin.z);
                            fmt_pos(pa, pb)
                        },
                    )
                } else {
                    (
                        String::new(),
                        format!(
                            "Location(({}, {}, {})) * ",
                            fmt_g6(origin.x),
                            fmt_g6(origin.y),
                            fmt_g6(origin.z)
                        ),
                    )
                };

                code_lines.push(format!(
                    "{pln_str}{pos_str}Rectangle({}, {}, align=Align.MIN)",
                    fmt_g6(w),
                    fmt_g6(h)
                ));
            }
            GeomType::Cylinder => {
                // Estimate axis and radius from surface samples
                let surf = face.to_surface_handle()?;
                let bounds = geom::geom_surface_bounds(&surf).map_err(B123dError::occt)?;
                let v_mid = 0.5 * (bounds[2] + bounds[3]);
                let p0 = Vector::from(
                    geom::geom_surface_value(&surf, bounds[0], v_mid).map_err(B123dError::occt)?,
                );
                let p1 = Vector::from(
                    geom::geom_surface_value(&surf, bounds[0], bounds[2])
                        .map_err(B123dError::occt)?,
                );
                let p2 = Vector::from(
                    geom::geom_surface_value(&surf, bounds[0], bounds[3])
                        .map_err(B123dError::occt)?,
                );
                let z_dir = (p2 - p1).try_normalized().unwrap_or(Vector::Z);
                let n0 = Vector::from(
                    geom::geom_surface_normal(&surf, bounds[0], v_mid).map_err(B123dError::occt)?,
                )
                .try_normalized()
                .unwrap_or(Vector::X);
                let p_opp = Vector::from(
                    geom::geom_surface_value(&surf, bounds[0] + std::f64::consts::PI, v_mid)
                        .map_err(B123dError::occt)?,
                );
                let center_mid = (p0 + p_opp) * 0.5;
                let radius = (p0 - center_mid).length().max(n0.length() * EPS);
                let bbox = face.as_ref().bounding_box()?;
                let height = (p2 - p1).length().max(bbox.diagonal() * 0.01);
                let origin = center_mid - z_dir * (0.5 * height);

                let cfg = PLANE_CONFIGS
                    .iter()
                    .find(|c| z_dir.dot(c.z_dir) > 1.0 - CODE_TOLERANCE);
                let (pln_str, pos_str) = if let Some(c) = cfg {
                    (
                        fmt_offset(c.name, c.sign * (c.offset_fn)(origin.x, origin.y, origin.z)),
                        {
                            let (pa, pb) = (c.pos_fn)(origin.x, origin.y, origin.z);
                            fmt_pos(pa, pb)
                        },
                    )
                } else {
                    (
                        format!(
                            "Location(({}, {}, {})) * ",
                            fmt_g6(origin.x),
                            fmt_g6(origin.y),
                            fmt_g6(origin.z)
                        ),
                        String::new(),
                    )
                };

                code_lines.push(format!(
                    "{pln_str}{pos_str}Face.extrude(Circle({}).edge(), (0, 0, {}))",
                    fmt_g6(radius),
                    fmt_g6(height)
                ));
            }
            GeomType::Sphere => {
                let bbox = face.as_ref().bounding_box()?;
                let center = bbox.center();
                let radius = 0.5 * bbox.size().x.max(bbox.size().y).max(bbox.size().z);
                let pos = Pos::new(center.x, center.y, center.z);
                let t = pos.inner.position;
                code_lines.push(format!(
                    "Pos({}, {}, {}) * Sphere({}).faces().filter_by(GeomType.SPHERE)[0]",
                    fmt_g6(t.x),
                    fmt_g6(t.y),
                    fmt_g6(t.z),
                    fmt_g6(radius)
                ));
            }
            other => {
                code_lines.push(format!("# Unsupported primitive surface: {other:?}"));
            }
        }
    }

    Ok(code_lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brep_from_stl::tests::synthetic_box_mesh;
    use crate::brep_from_stl::{
        detect_primitives_with_index, BasicMeshIndex, DetectPrimitivesConfig,
    };

    #[test]
    fn build_and_sew_box_primitives_into_valid_closed_solid() {
        let mesh = synthetic_box_mesh(10.0, 20.0, 30.0);
        let idx = BasicMeshIndex::from_mesh_data(&mesh).unwrap();
        let res =
            detect_primitives_with_index(None, &idx, &DetectPrimitivesConfig::default()).unwrap();
        assert_eq!(res.primitives.len(), 6);

        let faces: Vec<Face> = res.primitives.iter().cloned().collect();
        let sewn = sew_primitives_to_solid(&faces, 1e-4).unwrap();
        assert_eq!(sewn.shape_type(), ShapeType::Solid);
        let solid = Solid::try_from(sewn).unwrap();
        assert!(solid.is_valid());
        assert!((solid.as_ref().volume() - 6000.0).abs() < 1e-2);
    }

    #[test]
    fn build_cylinder_and_sphere_primitive_faces() {
        let cyl_patch = CylinderPatch {
            face_indices: BTreeSet::new(),
            axis_point: Vector::new(1.0, 2.0, 0.0),
            axis_direction: Vector::Z,
            radius: 3.0,
            normal_sign: 1,
            residual: 0.0,
        };
        let cyl_verts = vec![
            Vector::new(4.0, 2.0, 0.0),
            Vector::new(-2.0, 2.0, 0.0),
            Vector::new(4.0, 2.0, 10.0),
            Vector::new(-2.0, 2.0, 10.0),
        ];
        let cyl_face = build_cylinder_face(&cyl_patch, &cyl_verts).unwrap();
        assert_eq!(cyl_face.surface_type().unwrap(), GeomType::Cylinder);

        let sph_patch = SpherePatch {
            face_indices: BTreeSet::new(),
            center: Vector::new(0.0, 0.0, 5.0),
            radius: 4.0,
            residual: 0.0,
        };
        let sph_verts = vec![
            Vector::new(4.0, 0.0, 5.0),
            Vector::new(-4.0, 0.0, 5.0),
            Vector::new(0.0, 4.0, 5.0),
            Vector::new(0.0, 0.0, 9.0),
        ];
        let sph_face = build_sphere_face(&sph_patch, &sph_verts).unwrap();
        assert_eq!(sph_face.surface_type().unwrap(), GeomType::Sphere);

        let code = shapes_to_code(&[cyl_face, sph_face]).unwrap();
        assert_eq!(code.len(), 2);
        assert!(code[0].contains("Circle(3)"));
        assert!(code[1].contains("Sphere(4)"));
    }

    #[test]
    fn plane_sort_key_orders_by_plane_and_offset() {
        let k1 = plane_sort_key("Plane.XY.offset(-3.5) * Rectangle(10, 20, align=Align.MIN)");
        let k2 = plane_sort_key("Plane.XY * Rectangle(10, 20, align=Align.MIN)");
        let k3 = plane_sort_key("Plane.ZX.offset(5) * Rectangle(10, 20, align=Align.MIN)");
        assert_eq!(k1, ("Plane.XY".to_string(), -3.5));
        assert_eq!(k2, ("Plane.XY".to_string(), 0.0));
        assert_eq!(k3, ("Plane.ZX".to_string(), 5.0));
        assert!(k1 < k2);
        assert!(k2 < k3);
    }
}
