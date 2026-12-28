//! Planar sheet-metal unfolding via BFS neutral-axis traversal over
//! [`Development`] graphs.
//!
//! Completes the Wave 2B handoff contract documented in [`super`]
//! (`sheet_utils/mod.rs`), porting the unfolding engine of upstream
//! `build123d/sheet_utils.py` (`_develop_face`, `_place_adjacent_developed_face`,
//! `_sew_developed_faces`, `_folds_up`, `_unfolded_face`, and `_unfold_shell`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, TAU};

use b123d_core::constants::{RAD2DEG, TOLERANCE};
use b123d_core::enums::{GeomType, ShapeOrientation, ShapeType};
use b123d_core::geometry::{Location, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::{self, ffi::BoolOpOptions, AlgoResult};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::geom;
use b123d_occt_sys::topo_ds;

use crate::types::{Edge, Face, FaceId, FaceMap, Shell, Solid, UnfoldOutput, Wire};

use super::{
    cylinder_info, edge_endpoints, edge_midpoint, explore_edges, explore_faces, explore_subshapes,
    explore_wires, face_center_normal, face_normal_at_point, neutral_radius_from_reference,
    sheet_shell_from_solid, surface_offset, BendInfo, DevelopedFace, Development, DevelopmentNode,
    FaceDevelopment, SheetFaceKind, SheetMetalParameters,
};

/// Minimum number of samples used when unrolling a curved edge on a cylinder.
const CYL_EDGE_SAMPLES: usize = 16;

// ---------------------------------------------------------------------------
// Public unfolding entry points
// ---------------------------------------------------------------------------

/// Unfold a planar/cylindrical sheet-metal [`Shell`] onto `Plane.XY`.
///
/// Mirrors upstream `Shell.unfold(parameters)` / `sheet_utils._unfold_shell`.
/// Enforces manifold edges, tangency across every fold, acyclicity (or exact
/// isometric closure), connectivity, and OCCT validity of the resulting flat
/// shell.
pub fn unfold_shell(
    shell: &Shell,
    parameters: Option<SheetMetalParameters>,
) -> Result<UnfoldOutput> {
    unfold_shell_with_options(shell, parameters, true)
}

/// Unfold a sheet-metal [`Shell`] onto `Plane.XY` with configurable fold
/// tangency enforcement (`check_tangency`).
pub fn unfold_shell_with_options(
    shell: &Shell,
    parameters: Option<SheetMetalParameters>,
    check_tangency: bool,
) -> Result<UnfoldOutput> {
    let dev = Development::from_shell_with_options(shell, parameters, check_tangency)?;
    unfold_development(&dev)
}

/// Extract the dominant sheet skin from a thickened sheet-metal [`Solid`] and
/// unfold it onto `Plane.XY`.
pub fn unfold_solid(
    solid: &Solid,
    seed_face: Option<&Face>,
    parameters: Option<SheetMetalParameters>,
) -> Result<UnfoldOutput> {
    let shell = sheet_shell_from_solid(solid, seed_face, parameters.map(|p| p.thickness))?;
    unfold_shell(&shell, parameters)
}

/// Unfold a pre-validated [`Development`] face-adjacency graph onto `Plane.XY`.
pub fn unfold_development(dev: &Development) -> Result<UnfoldOutput> {
    let (flat_shell, records) = unfold_development_raw(dev)?;
    let mut face_map = FaceMap::new();
    for (flat_face, rec) in records {
        face_map.insert(&flat_face, rec.into_unfolded());
    }
    Ok(UnfoldOutput::new(flat_shell, face_map))
}

/// Unfold a [`Shell`] returning the flat [`Shell`] paired with pre-wrapped
/// [`FaceDevelopment`] records (exact analog of upstream `_unfold_shell`).
pub fn unfold_shell_to_flat(
    shell: &Shell,
    parameters: Option<SheetMetalParameters>,
) -> Result<(Shell, Vec<(Face, FaceDevelopment)>)> {
    let dev = Development::from_shell(shell, parameters)?;
    unfold_development_raw(&dev)
}

/// Return the flat pattern `(width_x, height_y)` bounding-box extent on `Plane.XY`.
pub fn flat_pattern_dimensions(output: &UnfoldOutput) -> Result<(f64, f64)> {
    let bb = topo_ds::shape_bounding_box(output.flat.try_as_occt()?, true, 0.0)
        .map_err(B123dError::occt)?;
    if bb.is_void {
        return Err(B123dError::unfold_failure(
            "flat pattern bounding box is void",
        ));
    }
    Ok((bb.xmax - bb.xmin, bb.ymax - bb.ymin))
}

/// Core BFS unfolding algorithm over a [`Development`] graph.
fn unfold_development_raw(dev: &Development) -> Result<(Shell, Vec<(Face, FaceDevelopment)>)> {
    if dev.is_empty() {
        return Err(B123dError::unfold_failure(
            "unfold requires a non-empty Development graph",
        ));
    }

    let params_ref = dev.parameters.as_ref();
    let mut developments: HashMap<FaceId, DevelopedFace> = HashMap::with_capacity(dev.len());
    for &id in &dev.face_order {
        let node = &dev.nodes[&id];
        developments.insert(id, develop_face(node, params_ref)?);
    }

    // BFS starting from the largest planar face (`dev.root`).
    let mut placed: HashMap<FaceId, DevelopedFace> = HashMap::with_capacity(dev.len());
    let mut placed_order: Vec<FaceId> = Vec::with_capacity(dev.len());
    let mut queue = VecDeque::new();
    let mut visited = HashSet::with_capacity(dev.len());

    let root_dev = developments
        .remove(&dev.root)
        .ok_or_else(|| B123dError::unfold_failure("development root face not found"))?;
    placed.insert(dev.root, root_dev);
    placed_order.push(dev.root);
    visited.insert(dev.root);
    queue.push_back(dev.root);

    while let Some(parent_id) = queue.pop_front() {
        for link in dev.neighbors(parent_id) {
            let child_id = link.neighbor;
            if !visited.contains(&child_id) {
                let child_dev = developments.remove(&child_id).ok_or_else(|| {
                    B123dError::unfold_failure("missing developed face for child node")
                })?;
                let child_placed = place_adjacent_developed_face(
                    &placed[&parent_id],
                    &child_dev,
                    &link.shared_edge,
                )?;
                placed.insert(child_id, child_placed);
                placed_order.push(child_id);
                visited.insert(child_id);
                queue.push_back(child_id);
                continue;
            }

            // Already placed: verify cycle consistency along the shared edge.
            let parent_rec = placed[&parent_id]
                .edges
                .get(&link.edge_key)
                .ok_or_else(|| {
                    B123dError::unfold_failure("shared edge missing from parent developed face")
                })?;
            let child_rec = placed[&child_id].edges.get(&link.edge_key).ok_or_else(|| {
                B123dError::unfold_failure("shared edge missing from child developed face")
            })?;
            let (p0, p1) = ordered_developed_edge_points(parent_rec, &link.shared_edge)?;
            let (c0, c1) = ordered_developed_edge_points(child_rec, &link.shared_edge)?;
            if (p0 - c0).length() > TOLERANCE || (p1 - c1).length() > TOLERANCE {
                return Err(B123dError::unfold_failure(
                    "The sheet contains a cycle that requires a cut before unfolding. \
                     Faces that meet along an edge are sewn together, so walls touching \
                     at a corner close one.",
                ));
            }
        }
    }

    if placed.len() != dev.len() {
        return Err(B123dError::unfold_failure(
            "The Shell contains disconnected face groups",
        ));
    }

    let placed_faces: Vec<Face> = placed_order
        .iter()
        .map(|id| placed[id].face.clone())
        .collect();
    let (sewn_shell, flat_faces) = sew_developed_faces(&placed_faces)?;
    if !brep_builder::shape_is_valid(sewn_shell.try_as_occt()?) {
        return Err(B123dError::unfold_failure(
            "Unfolding produced an invalid flat Shell",
        ));
    }

    let mut records = Vec::with_capacity(placed_order.len());
    for (id, flat_face) in placed_order.into_iter().zip(flat_faces) {
        let node = &dev.nodes[&id];
        let rec = build_face_development(node, &placed[&id], params_ref)?;
        records.push((flat_face, rec));
    }
    Ok((sewn_shell, records))
}

// ---------------------------------------------------------------------------
// Per-face metric development onto `Plane.XY`
// ---------------------------------------------------------------------------

/// Create a metric `Plane.XY` development of a planar or cylindrical
/// [`DevelopmentNode`], recording source-edge to developed-edge provenance.
///
/// Mirrors upstream `sheet_utils._develop_face`.
pub fn develop_face(
    node: &DevelopmentNode,
    parameters: Option<&SheetMetalParameters>,
) -> Result<DevelopedFace> {
    match node.kind {
        SheetFaceKind::Planar => develop_planar_face(&node.face),
        SheetFaceKind::CylindricalBend => {
            let bend = match node.bend {
                Some(b) => b,
                None => cylinder_info(&node.face)?,
            };
            develop_cylindrical_face(&node.face, &bend, parameters)
        }
        _ => Err(B123dError::unfold_failure(
            "unfold only supports planar and cylindrical faces",
        )),
    }
}

fn develop_planar_face(source: &Face) -> Result<DevelopedFace> {
    let (center, normal) = face_center_normal(source)?;
    let source_edges = explore_edges(source)?;
    let x_hint = source_edges
        .iter()
        .find_map(|e| {
            let (p0, p1) = edge_endpoints(e).ok()?;
            let d = p1 - p0;
            let proj = d - normal * d.dot(normal);
            proj.try_normalized().ok()
        })
        .unwrap_or_else(|| {
            let seed = if normal.z.abs() < 0.9 {
                Vector::Z
            } else {
                Vector::X
            };
            seed.cross(normal).normalized()
        });

    let plane = Plane::new(center, Some(x_hint), normal)?;
    let placement = plane.location().inverse();
    let trsf = placement.to_trsf4x4().m;

    let moved_raw = brep_builder::transform_shape(source.try_as_occt()?, &trsf, true)
        .map_err(B123dError::occt)?;
    let mut flat_face = Face::from_raw_checked(moved_raw)?;
    // Ensure developed planar face faces +Z.
    if face_center_normal(&flat_face)?.1.z < 0.0 {
        flat_face = Face::from_raw_checked(topo_ds::shape_reversed(flat_face.as_occt()))?;
    }

    let flat_edges = explore_edges(&flat_face)?;
    let mut edge_map = HashMap::with_capacity(source_edges.len());
    let mut available: Vec<Edge> = flat_edges;

    for src_edge in &source_edges {
        let (s0, s1) = edge_endpoints(src_edge)?;
        let sm = edge_midpoint(src_edge)?;
        let t0 = placement.to_isometry() * to_na_point(s0);
        let t1 = placement.to_isometry() * to_na_point(s1);
        let tm = placement.to_isometry() * to_na_point(sm);
        let ep0 = from_na_point(t0);
        let ep1 = from_na_point(t1);
        let epm = from_na_point(tm);

        let mut matched: Option<(usize, bool)> = None;
        for (idx, cand) in available.iter().enumerate() {
            let (c0, c1) = edge_endpoints(cand)?;
            let cm = edge_midpoint(cand)?;
            if (cm - epm).length() > TOLERANCE {
                continue;
            }
            if (c0 - ep0).length() <= TOLERANCE && (c1 - ep1).length() <= TOLERANCE {
                matched = Some((idx, false));
                break;
            }
            if (c0 - ep1).length() <= TOLERANCE && (c1 - ep0).length() <= TOLERANCE {
                matched = Some((idx, true));
                break;
            }
        }

        let (idx, reverse) = matched.ok_or_else(|| {
            B123dError::unfold_failure("failed to match transformed edge on developed planar face")
        })?;
        let mut dev_edge = available.remove(idx);
        if reverse {
            dev_edge = Edge::from_raw_checked(topo_ds::shape_reversed(dev_edge.as_occt()))?;
        }
        edge_map.insert(src_edge.hash_code(), (src_edge.clone(), dev_edge));
    }

    Ok(DevelopedFace {
        face: flat_face,
        edges: edge_map,
        placement,
    })
}

struct CylinderFrame {
    origin: Vector,
    x_dir: Vector,
    y_dir: Vector,
    z_dir: Vector,
    u_mid: f64,
}

impl CylinderFrame {
    fn from_face(face: &Face, bend: &BendInfo) -> Result<Self> {
        let surf = geom::face_geom_surface(face.try_as_occt()?).map_err(B123dError::occt)?;
        let u_mid = 0.5 * (bend.u_bounds.0 + bend.u_bounds.1);
        let v_mid = 0.5 * (bend.v_bounds.0 + bend.v_bounds.1);
        let p0 =
            vec_from_arr(geom::geom_surface_value(&surf, 0.0, v_mid).map_err(B123dError::occt)?);
        let p_pi = vec_from_arr(
            geom::geom_surface_value(&surf, std::f64::consts::PI, v_mid)
                .map_err(B123dError::occt)?,
        );
        let p_y = vec_from_arr(
            geom::geom_surface_value(&surf, FRAC_PI_2, v_mid).map_err(B123dError::occt)?,
        );
        let p_z = vec_from_arr(
            geom::geom_surface_value(&surf, 0.0, v_mid + 1.0).map_err(B123dError::occt)?,
        );

        let origin = (p0 + p_pi) * 0.5;
        let x_dir = (p0 - origin).try_normalized()?;
        let y_dir = (p_y - origin).try_normalized()?;
        let z_dir = (p_z - p0).try_normalized()?;

        Ok(Self {
            origin,
            x_dir,
            y_dir,
            z_dir,
            u_mid,
        })
    }

    fn point_to_uv(&self, p: Vector) -> (f64, f64) {
        let d = p - self.origin;
        let v = d.dot(self.z_dir);
        let mut u = d.dot(self.y_dir).atan2(d.dot(self.x_dir));
        u += TAU * ((self.u_mid - u) / TAU).round();
        (u, v)
    }

    fn point_to_flat(&self, p: Vector, neutral_radius: f64) -> Vector {
        let (u, v) = self.point_to_uv(p);
        Vector::new(neutral_radius * u, v, 0.0)
    }
}

fn develop_cylindrical_face(
    source: &Face,
    bend: &BendInfo,
    parameters: Option<&SheetMetalParameters>,
) -> Result<DevelopedFace> {
    let (_, neutral_r) = bend.resolved_radii(parameters)?;
    let frame = CylinderFrame::from_face(source, bend)?;
    let source_wires = explore_wires(source)?;
    if source_wires.is_empty() {
        return Err(B123dError::unfold_failure(
            "cylindrical bend face has no boundary wires",
        ));
    }

    // Identify outer wire as the one with the largest 3D bounding-box diagonal.
    let mut outer_idx = 0usize;
    let mut max_diag = -1.0_f64;
    for (idx, w) in source_wires.iter().enumerate() {
        let bb =
            topo_ds::shape_bounding_box(w.try_as_occt()?, true, 0.0).map_err(B123dError::occt)?;
        if !bb.is_void {
            let diag = (bb.xmax - bb.xmin)
                .hypot(bb.ymax - bb.ymin)
                .hypot(bb.zmax - bb.zmin);
            if diag > max_diag {
                max_diag = diag;
                outer_idx = idx;
            }
        }
    }

    let mut edge_records: HashMap<u64, (Edge, Edge)> = HashMap::new();
    let mut built_wires: Vec<Wire> = Vec::with_capacity(source_wires.len());

    for src_wire in &source_wires {
        let src_edges = explore_edges(src_wire)?;
        let mut wire_edges_comp = topo_ds::shape_make_compound();
        for src_edge in &src_edges {
            let dev_edge = unroll_cylinder_edge(src_edge, &frame, neutral_r)?;
            topo_ds::compound_add(wire_edges_comp.as_mut().unwrap(), dev_edge.as_occt())
                .map_err(B123dError::occt)?;
            edge_records.insert(src_edge.hash_code(), (src_edge.clone(), dev_edge));
        }
        let wire_raw =
            brep_builder::make_wire_from_edges(&wire_edges_comp).map_err(B123dError::occt)?;
        built_wires.push(Wire::from_raw_checked(wire_raw)?);
    }

    let outer_wire = &built_wires[outer_idx];
    let face_raw = if built_wires.len() == 1 {
        brep_builder::make_face_from_wire(outer_wire.as_occt(), true).map_err(B123dError::occt)?
    } else {
        let mut holes = topo_ds::shape_make_compound();
        for (idx, w) in built_wires.iter().enumerate() {
            if idx != outer_idx {
                topo_ds::compound_add(holes.as_mut().unwrap(), w.as_occt())
                    .map_err(B123dError::occt)?;
            }
        }
        brep_builder::make_face_with_holes(outer_wire.as_occt(), &holes)
            .map_err(B123dError::occt)?
    };

    let mut flat_face = Face::from_raw_checked(face_raw)?;
    if face_center_normal(&flat_face)?.1.z < 0.0 {
        flat_face = Face::from_raw_checked(topo_ds::shape_reversed(flat_face.as_occt()))?;
    }

    // Re-match edges in the assembled face back to their source edges so
    // provenance survives wire/face assembly identically to upstream.
    let available = explore_edges(&flat_face)?;
    let mut final_edges = HashMap::with_capacity(edge_records.len());
    let mut used = vec![false; available.len()];

    for (key, (src_edge, prelim_edge)) in edge_records {
        let (p0, p1) = edge_endpoints(&prelim_edge)?;
        let pm = edge_midpoint(&prelim_edge)?;
        let mut best: Option<(usize, bool, f64)> = None;
        for (idx, cand) in available.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let (c0, c1) = edge_endpoints(cand)?;
            let cm = edge_midpoint(cand)?;
            let d_mid = (cm - pm).length();
            if d_mid > TOLERANCE * 10.0 {
                continue;
            }
            let d_fwd = (c0 - p0).length() + (c1 - p1).length();
            let d_rev = (c0 - p1).length() + (c1 - p0).length();
            let (rev, score) = if d_rev < d_fwd {
                (true, d_rev + d_mid)
            } else {
                (false, d_fwd + d_mid)
            };
            if best.is_none_or(|b| score < b.2) {
                best = Some((idx, rev, score));
            }
        }
        if let Some((idx, rev, _)) = best {
            used[idx] = true;
            let mut matched_edge = available[idx].clone();
            if rev {
                matched_edge =
                    Edge::from_raw_checked(topo_ds::shape_reversed(matched_edge.as_occt()))?;
            }
            final_edges.insert(key, (src_edge, matched_edge));
        } else {
            final_edges.insert(key, (src_edge, prelim_edge));
        }
    }

    Ok(DevelopedFace {
        face: flat_face,
        edges: final_edges,
        placement: Location::identity(),
    })
}

fn unroll_cylinder_edge(edge: &Edge, frame: &CylinderFrame, neutral_r: f64) -> Result<Edge> {
    let occt = edge.try_as_occt()?;
    let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
    let [t0, t1] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let ctype = GeomType::from_occt_curve_int(geom::edge_curve_type(occt).unwrap_or(0))
        .unwrap_or(GeomType::Other);

    let (p_start, p_end) = edge_endpoints(edge)?;
    let f_start = frame.point_to_flat(p_start, neutral_r);
    let f_end = frame.point_to_flat(p_end, neutral_r);

    // Straight generatrix (`u = const`) and circular arc (`v = const`) both
    // unroll exactly into straight line segments on the neutral-axis strip!
    if matches!(ctype, GeomType::Line | GeomType::Circle) {
        let mut raw =
            brep_builder::make_edge_two_pts(&[f_start.x, f_start.y, 0.0], &[f_end.x, f_end.y, 0.0])
                .map_err(B123dError::occt)?;
        // Verify orientation matches sampled direction.
        if (f_end - f_start).length() <= TOLERANCE {
            raw = brep_builder::make_edge_two_pts(
                &[f_start.x, f_start.y, 0.0],
                &[f_start.x + TOLERANCE, f_start.y, 0.0],
            )
            .map_err(B123dError::occt)?;
        }
        return Edge::from_raw_checked(raw);
    }

    // General curved edge (e.g. cutout/hole across bend): sample continuously.
    let mut flat_pts: Vec<Vector> = Vec::with_capacity(CYL_EDGE_SAMPLES + 1);
    let mut prev_u: Option<f64> = None;
    for i in 0..=CYL_EDGE_SAMPLES {
        let frac = i as f64 / CYL_EDGE_SAMPLES as f64;
        let t = t0 + (t1 - t0) * frac;
        let p = vec_from_arr(geom::geom_curve_value(&curve, t).map_err(B123dError::occt)?);
        let (mut u, v) = frame.point_to_uv(p);
        if let Some(pu) = prev_u {
            u += TAU * ((pu - u) / TAU).round();
        }
        prev_u = Some(u);
        flat_pts.push(Vector::new(neutral_r * u, v, 0.0));
    }
    if edge.shape_orientation() == ShapeOrientation::Reversed {
        flat_pts.reverse();
    }

    let first = flat_pts[0];
    let last = *flat_pts.last().unwrap();
    let chord = last - first;
    let chord_len = chord.length();
    let collinear = chord_len > TOLERANCE
        && flat_pts[1..flat_pts.len() - 1].iter().all(|&p| {
            let s = ((p - first).dot(chord) / (chord_len * chord_len)).clamp(0.0, 1.0);
            (p - (first + chord * s)).length() <= TOLERANCE
        });
    if collinear {
        let raw = brep_builder::make_edge_two_pts(&[first.x, first.y, 0.0], &[last.x, last.y, 0.0])
            .map_err(B123dError::occt)?;
        return Edge::from_raw_checked(raw);
    }

    let mut xyz = Vec::with_capacity(flat_pts.len() * 3);
    for p in &flat_pts {
        xyz.push(p.x);
        xyz.push(p.y);
        xyz.push(0.0);
    }
    let bspline =
        geom::geom_points_to_bspline(&xyz, 1, 3, TOLERANCE * 0.25).map_err(B123dError::occt)?;
    let u0 = geom::geom_curve_first_param(&bspline).map_err(B123dError::occt)?;
    let u1 = geom::geom_curve_last_param(&bspline).map_err(B123dError::occt)?;
    let raw = brep_builder::make_edge_from_curve(&bspline, u0, u1).map_err(B123dError::occt)?;
    Edge::from_raw_checked(raw)
}

// ---------------------------------------------------------------------------
// Rigid placement, alignment, sewing & bend-line metadata
// ---------------------------------------------------------------------------

/// Return developed endpoints ordered to match `reference_edge`'s direction.
///
/// Mirrors upstream `sheet_utils._ordered_developed_edge_points`.
pub fn ordered_developed_edge_points(
    edge_record: &(Edge, Edge),
    reference_edge: &Edge,
) -> Result<(Vector, Vector)> {
    let (source_edge, developed_edge) = edge_record;
    let (ref_start, _) = edge_endpoints(reference_edge)?;
    let (src_start, src_end) = edge_endpoints(source_edge)?;
    let (dev_start, dev_end) = edge_endpoints(developed_edge)?;

    if (src_start - ref_start).length() <= TOLERANCE * 10.0 {
        Ok((dev_start, dev_end))
    } else if (src_end - ref_start).length() <= TOLERANCE * 10.0 {
        Ok((dev_end, dev_start))
    } else {
        Err(B123dError::unfold_failure(
            "Unable to associate shared-edge endpoints",
        ))
    }
}

/// Rigidly move a [`DevelopedFace`] and all of its mapped edges by `placement`.
///
/// Mirrors upstream `sheet_utils._move_developed_face`.
pub fn move_developed_face(
    developed: &DevelopedFace,
    placement: Location,
) -> Result<DevelopedFace> {
    let trsf = placement.to_trsf4x4().m;
    let moved_face_raw = brep_builder::transform_shape(developed.face.try_as_occt()?, &trsf, true)
        .map_err(B123dError::occt)?;
    let moved_face = Face::from_raw_checked(moved_face_raw)?;

    let mut moved_edges = HashMap::with_capacity(developed.edges.len());
    for (&key, (src_edge, dev_edge)) in &developed.edges {
        let moved_edge_raw = brep_builder::transform_shape(dev_edge.try_as_occt()?, &trsf, true)
            .map_err(B123dError::occt)?;
        moved_edges.insert(
            key,
            (src_edge.clone(), Edge::from_raw_checked(moved_edge_raw)?),
        );
    }

    Ok(DevelopedFace {
        face: moved_face,
        edges: moved_edges,
        placement: placement * developed.placement,
    })
}

/// Place `child` adjacent to `parent` along their shared `shared_edge`,
/// ensuring the child extends to the far side of the shared edge from `parent`.
///
/// Mirrors upstream `sheet_utils._place_adjacent_developed_face`.
pub fn place_adjacent_developed_face(
    parent: &DevelopedFace,
    child: &DevelopedFace,
    shared_edge: &Edge,
) -> Result<DevelopedFace> {
    let edge_key = shared_edge.hash_code();
    let parent_rec = parent.edges.get(&edge_key).ok_or_else(|| {
        B123dError::unfold_failure("shared source edge missing from parent developed-face map")
    })?;
    let child_rec = child.edges.get(&edge_key).ok_or_else(|| {
        B123dError::unfold_failure("shared source edge missing from child developed-face map")
    })?;

    let (parent_start, parent_end) = ordered_developed_edge_points(parent_rec, shared_edge)?;
    let (child_start, child_end) = ordered_developed_edge_points(child_rec, shared_edge)?;

    let child_normal = face_center_normal(&child.face)?.1;
    let child_frame = Plane::new(child_start, Some(child_end - child_start), child_normal)?;
    let parent_normal = face_center_normal(&parent.face)?.1;

    let candidate = |normal: Vector| -> Result<DevelopedFace> {
        let parent_frame = Plane::new(parent_start, Some(parent_end - parent_start), normal)?;
        let placement = parent_frame.location() * child_frame.location().inverse();
        move_developed_face(child, placement)
    };

    let mut placed = candidate(parent_normal)?;
    let parent_side = edge_material_side(&parent.face, &parent_rec.1)?;
    let child_side = edge_material_side(&placed.face, &placed.edges[&edge_key].1)?;
    if parent_side.dot(child_side) >= 0.0 {
        placed = candidate(-parent_normal)?;
    }

    let (ps, pe) = ordered_developed_edge_points(&placed.edges[&edge_key], shared_edge)?;
    if (ps - parent_start).length() > TOLERANCE * 10.0
        || (pe - parent_end).length() > TOLERANCE * 10.0
    {
        return Err(B123dError::unfold_failure(
            "Unable to align adjacent developed faces",
        ));
    }
    Ok(placed)
}

/// Unit tangent vector lying in `face`'s tangent plane, perpendicular to
/// `edge` at its midpoint, and pointing into the face material.
///
/// Mirrors upstream `_topods_material_side`.
fn edge_material_side(face: &Face, edge: &Edge) -> Result<Vector> {
    let mid = edge_midpoint(edge)?;
    let (p0, p1) = edge_endpoints(edge)?;
    let tangent = match (p1 - p0).try_normalized() {
        Ok(t) => t,
        Err(_) => {
            let curve = geom::edge_geom_curve(edge.try_as_occt()?).map_err(B123dError::occt)?;
            let [t0, t1] =
                geom::edge_curve_bounds(edge.try_as_occt()?).map_err(B123dError::occt)?;
            let d1 = geom::geom_curve_d1(&curve, 0.5 * (t0 + t1)).map_err(B123dError::occt)?;
            let mut v = vec_from_arr(d1.d1).try_normalized()?;
            if edge.shape_orientation() == ShapeOrientation::Reversed {
                v = -v;
            }
            v
        }
    };
    let normal = face_normal_at_point(face, mid)?;
    normal.cross(tangent).try_normalized()
}

/// Determine whether a cylindrical bend folds toward `+Z` of the flat pattern.
///
/// Mirrors upstream `sheet_utils._folds_up`.
pub fn folds_up(source_face: &Face, placed: &DevelopedFace, bend: &BendInfo) -> Result<bool> {
    let record = placed
        .edges
        .values()
        .find(|(src, _)| {
            geom::edge_curve_type(src.as_occt())
                .ok()
                .and_then(GeomType::from_occt_curve_int)
                == Some(GeomType::Line)
        })
        .or_else(|| placed.edges.values().next())
        .ok_or_else(|| B123dError::unfold_failure("developed bend face has no mapped edges"))?;

    let (source_edge, developed_edge) = record;
    let (src_start, src_end) = edge_endpoints(source_edge)?;
    let (dev_start, dev_end) = ordered_developed_edge_points(record, source_edge)?;

    let src_side = edge_material_side(source_face, source_edge)?;
    let flat_side = edge_material_side(&placed.face, developed_edge)?;
    let src_hand = (src_end - src_start).cross(src_side);
    let flat_hand = (dev_end - dev_start).cross(flat_side);

    let edge_mid = (src_start + src_end) * 0.5;
    let axis_pt = bend.axis.position
        + bend.axis.direction * (edge_mid - bend.axis.position).dot(bend.axis.direction);
    Ok((src_hand.dot(axis_pt - edge_mid) > 0.0) == (flat_hand.z > 0.0))
}

/// Construct the [`FaceDevelopment`] provenance record for one placed face.
///
/// Mirrors upstream `sheet_utils._unfolded_face`.
pub fn build_face_development(
    node: &DevelopmentNode,
    placed: &DevelopedFace,
    parameters: Option<&SheetMetalParameters>,
) -> Result<FaceDevelopment> {
    if node.kind != SheetFaceKind::CylindricalBend {
        return Ok(FaceDevelopment {
            source: node.face.clone(),
            is_bend: false,
            angle: 0.0,
            inside_radius: 0.0,
            neutral_radius: 0.0,
            bend_line: None,
            up: false,
        });
    }

    let bend = match node.bend {
        Some(b) => b,
        None => cylinder_info(&node.face)?,
    };
    let (inside_radius, neutral_radius) = match parameters {
        None => (bend.source_radius, bend.source_radius),
        Some(params) => (
            bend.source_radius - surface_offset(params, bend.positive_bend),
            neutral_radius_from_reference(bend.source_radius, params, bend.positive_bend)?,
        ),
    };

    // Build the bend center line along the strip's mid-angle, transformed by
    // `placed.placement`, and trim it to the actual face material via section.
    // `CylinderFrame::from_face` centers `v = 0` at `v_mid`, so the strip spans
    // `[-half_v, +half_v]`.
    let x_mid = neutral_radius * 0.5 * (bend.u_bounds.0 + bend.u_bounds.1);
    let half_v = 0.5 * (bend.v_bounds.1 - bend.v_bounds.0);
    let raw_line = brep_builder::make_edge_two_pts(&[x_mid, -half_v, 0.0], &[x_mid, half_v, 0.0])
        .map_err(B123dError::occt)?;
    let placed_line_raw =
        brep_builder::transform_shape(&raw_line, &placed.placement.to_trsf4x4().m, true)
            .map_err(B123dError::occt)?;
    let mut bend_line = Edge::from_raw_checked(placed_line_raw)?;

    let opts = BoolOpOptions::default();
    if let Ok(sec_raw) = brep_algo::ffi::brep_section(
        placed.face.as_occt(),
        bend_line.as_occt(),
        false,
        false,
        false,
        &opts,
    ) {
        let sec = AlgoResult::from_raw(sec_raw);
        if !b123d_occt_sys::common::shape_is_null(&sec.shape) {
            if let Ok(pieces) = explore_edges(&crate::types::Shape::from_raw(sec.shape)) {
                if !pieces.is_empty() {
                    let (start, end) = edge_endpoints(&bend_line)?;
                    if let Ok(along) = (end - start).try_normalized() {
                        let mut lo = f64::INFINITY;
                        let mut hi = f64::NEG_INFINITY;
                        for piece in &pieces {
                            if let Ok((a, b)) = edge_endpoints(piece) {
                                let pa = (a - start).dot(along);
                                let pb = (b - start).dot(along);
                                lo = lo.min(pa).min(pb);
                                hi = hi.max(pa).max(pb);
                            }
                        }
                        if lo.is_finite() && hi.is_finite() && hi - lo > TOLERANCE {
                            let p0 = start + along * lo;
                            let p1 = start + along * hi;
                            let trimmed = brep_builder::make_edge_two_pts(
                                &[p0.x, p0.y, p0.z],
                                &[p1.x, p1.y, p1.z],
                            )
                            .map_err(B123dError::occt)?;
                            bend_line = Edge::from_raw_checked(trimmed)?;
                        }
                    }
                }
            }
        }
    }

    let up = folds_up(&node.face, placed, &bend)?;
    Ok(FaceDevelopment {
        source: node.face.clone(),
        is_bend: true,
        angle: bend.angle_rad * RAD2DEG,
        inside_radius,
        neutral_radius,
        bend_line: Some(bend_line),
        up,
    })
}

/// Sew placed flat faces into a single connected [`Shell`] and return the
/// corresponding output face for each input face in order.
///
/// Mirrors upstream `sheet_utils._sew_developed_faces`.
pub fn sew_developed_faces(faces: &[Face]) -> Result<(Shell, Vec<Face>)> {
    if faces.is_empty() {
        return Err(B123dError::unfold_failure(
            "cannot sew an empty list of developed faces",
        ));
    }

    let mut comp = topo_ds::shape_make_compound();
    for face in faces {
        topo_ds::compound_add(comp.as_mut().unwrap(), face.try_as_occt()?)
            .map_err(B123dError::occt)?;
    }

    let sewn_raw = brep_builder::sew_shapes(&comp, TOLERANCE).map_err(B123dError::occt)?;
    let sewn_shape = crate::types::Shape::from_raw_checked(sewn_raw)?;
    let shell = if sewn_shape.shape_type() == ShapeType::Shell {
        Shell::try_from(sewn_shape)?
    } else if sewn_shape.shape_type() == ShapeType::Face && faces.len() == 1 {
        let mut s_comp = topo_ds::shape_make_compound();
        topo_ds::compound_add(s_comp.as_mut().unwrap(), sewn_shape.as_occt())
            .map_err(B123dError::occt)?;
        let res = brep_builder::sew_shapes(&s_comp, TOLERANCE).map_err(B123dError::occt)?;
        let s = crate::types::Shape::from_raw_checked(res)?;
        if s.shape_type() == ShapeType::Shell {
            Shell::try_from(s)?
        } else {
            return Err(B123dError::unfold_failure(
                "single developed face did not form a Shell",
            ));
        }
    } else {
        let shells = explore_subshapes(&sewn_shape, ShapeType::Shell)?;
        if shells.len() == 1 {
            Shell::try_from(shells.into_iter().next().unwrap())?
        } else {
            return Err(B123dError::unfold_failure(
                "the faces do not sew into one connected shell",
            ));
        }
    };

    let out_faces = explore_faces(&shell)?;
    if out_faces.len() != faces.len() {
        return Err(B123dError::unfold_failure(format!(
            "sewn shell has {} faces, expected {}",
            out_faces.len(),
            faces.len()
        )));
    }

    // Match each input face to its corresponding sewn face by centroid & area.
    let mut used = vec![false; out_faces.len()];
    let mut matched = Vec::with_capacity(faces.len());
    for inp in faces {
        let ip = topo_ds::shape_surface_props(inp.as_occt()).map_err(B123dError::occt)?;
        let ic = vec_from_arr(ip.center_of_mass);
        let ia = ip.mass.abs();

        let mut best_idx = None;
        let mut best_score = f64::INFINITY;
        for (idx, cand) in out_faces.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let cp = topo_ds::shape_surface_props(cand.as_occt()).map_err(B123dError::occt)?;
            let cc = vec_from_arr(cp.center_of_mass);
            let ca = cp.mass.abs();
            let score = (cc - ic).length() + (ca - ia).abs();
            if score < best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }
        let idx = best_idx.ok_or_else(|| {
            B123dError::unfold_failure("failed to match sewn face back to developed face")
        })?;
        used[idx] = true;
        matched.push(out_faces[idx].clone());
    }
    Ok((shell, matched))
}

#[inline]
fn vec_from_arr(a: [f64; 3]) -> Vector {
    Vector::new(a[0], a[1], a[2])
}

#[inline]
fn to_na_point(v: Vector) -> nalgebra::Point3<f64> {
    nalgebra::Point3::new(v.x, v.y, v.z)
}

#[inline]
fn from_na_point(p: nalgebra::Point3<f64>) -> Vector {
    Vector::new(p.x, p.y, p.z)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::SheetSurface;

    fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{label}: expected {b:.9}, got {a:.9} (diff = {:.3e})",
            (a - b).abs()
        );
    }

    fn make_profile_shell(
        edges: Vec<b123d_occt_sys::cxx::UniquePtr<b123d_occt_sys::common::OcctShape>>,
        height: f64,
    ) -> Shell {
        let mut comp = topo_ds::shape_make_compound();
        for e in &edges {
            topo_ds::compound_add(comp.as_mut().unwrap(), e).unwrap();
        }
        let wire = brep_builder::make_wire_from_edges(&comp).unwrap();
        let prism = brep_builder::make_prism(&wire, &[0.0, 0.0, height], false).unwrap();
        Shell::from_raw_checked(prism).unwrap()
    }

    fn assert_flat_on_xy(shell: &Shell) {
        let bb = topo_ds::shape_bounding_box(shell.as_occt(), true, 0.0).unwrap();
        assert!(
            (bb.zmax - bb.zmin).abs() < 1e-4,
            "flat shell should lie in XY plane, got z in [{}, {}]",
            bb.zmin,
            bb.zmax
        );
        assert!(
            brep_builder::shape_is_valid(shell.as_occt()),
            "unfolded flat shell must be OCCT-valid"
        );
    }

    #[test]
    fn unfold_l_bend_shell_exact_neutral_length() {
        // Flat 1: x in [-20, 0], y = 0  (length 20)
        // Bend  : 90° arc centered at (0, 5), R = 5 -> (5, 5)
        // Flat 2: x = 5, y in [5, 30]   (length 25)
        let e1 = brep_builder::make_edge_two_pts(&[-20.0, 0.0, 0.0], &[0.0, 0.0, 0.0]).unwrap();
        let e2 = brep_builder::make_edge_circle(
            &[0.0, 5.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, -1.0, 0.0],
            5.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let e3 = brep_builder::make_edge_two_pts(&[5.0, 5.0, 0.0], &[5.0, 30.0, 0.0]).unwrap();
        let shell = make_profile_shell(vec![e1, e2, e3], 10.0);

        for (surface, k) in [
            (SheetSurface::Inside, 0.5),
            (SheetSurface::Mid, 0.4),
            (SheetSurface::Outside, 0.4),
            (SheetSurface::Neutral, 0.4),
        ] {
            let params = SheetMetalParameters::new(2.0, Some(5.0), k, surface).unwrap();
            let out = unfold_shell(&shell, Some(params)).unwrap();
            assert_flat_on_xy(&out.flat);

            let flat_faces = explore_faces(&out.flat).unwrap();
            assert_eq!(flat_faces.len(), 3);
            assert_eq!(out.face_map.len(), 3);

            let mut bends = Vec::new();
            let mut flats = 0usize;
            for f in &flat_faces {
                let rec = out.face_map.get(f).expect("every flat face in face_map");
                if rec.is_bend {
                    bends.push(rec.clone());
                } else {
                    flats += 1;
                }
            }
            assert_eq!(flats, 2);
            assert_eq!(bends.len(), 1);
            assert_close(bends[0].angle, 90.0, 1e-4, "L-bend angle");

            let bend_line = bends[0].bend_line.as_ref().expect("bend_line must exist");
            let bl_len = geom::edge_length(bend_line.as_occt()).unwrap();
            assert_close(bl_len, 10.0, 1e-4, "bend_line length");

            let total_area = topo_ds::shape_surface_props(out.flat.as_occt())
                .unwrap()
                .mass;
            let dev = Development::from_shell(&shell, Some(params)).unwrap();
            let b_info = dev.bend_faces()[0].bend.unwrap();
            let expected_rn =
                neutral_radius_from_reference(5.0, &params, b_info.positive_bend).unwrap();
            assert_close(bends[0].neutral_radius, expected_rn, 1e-5, "neutral_radius");
            let expected_len = 20.0 + FRAC_PI_2 * expected_rn + 25.0;
            assert_close(total_area / 10.0, expected_len, 1e-3, "L-bend flat length");
            let (w, h) = flat_pattern_dimensions(&out).unwrap();
            let (long, short) = if w >= h { (w, h) } else { (h, w) };
            assert_close(long, expected_len, 1e-3, "L-bend bbox length");
            assert_close(short, 10.0, 1e-3, "L-bend bbox width");
        }
    }

    #[test]
    fn unfold_u_bend_shell_same_fold_direction() {
        // U-channel:
        //   Flat 1: (-15, 0) -> (0, 0)
        //   Bend 1: center (0, 4), R=4, 0 -> π/2 -> (4, 4)
        //   Flat 2: (4, 4) -> (4, 34) (length 30)
        //   Bend 2: center (0, 34), R=4, 0 -> π/2 -> (0, 38)
        //   Flat 3: (0, 38) -> (-15, 38) (length 15)
        let e1 = brep_builder::make_edge_two_pts(&[-15.0, 0.0, 0.0], &[0.0, 0.0, 0.0]).unwrap();
        let e2 = brep_builder::make_edge_circle(
            &[0.0, 4.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, -1.0, 0.0],
            4.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let e3 = brep_builder::make_edge_two_pts(&[4.0, 4.0, 0.0], &[4.0, 34.0, 0.0]).unwrap();
        let e4 = brep_builder::make_edge_circle(
            &[0.0, 34.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0],
            4.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let e5 = brep_builder::make_edge_two_pts(&[0.0, 38.0, 0.0], &[-15.0, 38.0, 0.0]).unwrap();
        let shell = make_profile_shell(vec![e1, e2, e3, e4, e5], 12.0);

        let params = SheetMetalParameters::new(2.0, Some(4.0), 0.5, SheetSurface::Mid).unwrap();
        let out = unfold_shell(&shell, Some(params)).unwrap();
        assert_flat_on_xy(&out.flat);

        let flat_faces = explore_faces(&out.flat).unwrap();
        assert_eq!(flat_faces.len(), 5);
        let bends: Vec<_> = flat_faces
            .iter()
            .filter_map(|f| out.face_map.get(f))
            .filter(|r| r.is_bend)
            .collect();
        assert_eq!(bends.len(), 2);
        assert_eq!(
            bends[0].up, bends[1].up,
            "U-bend folds must share direction"
        );

        let expected_len = 15.0 + 30.0 + 15.0 + 2.0 * (FRAC_PI_2 * 4.0);
        let area = topo_ds::shape_surface_props(out.flat.as_occt())
            .unwrap()
            .mass;
        assert_close(area / 12.0, expected_len, 1e-3, "U-bend flat length");
    }

    #[test]
    fn unfold_z_bend_shell_opposite_fold_directions() {
        // Z-bend:
        //   Flat 1: (-15, 0) -> (0, 0)
        //   Bend 1: center (0, 4), R=4, curving +Y to (4, 4)
        //   Flat 2: (4, 4) -> (4, 24) (length 20)
        //   Bend 2: center (8, 24), R=4, curving +X to (8, 28)
        //   Flat 3: (8, 28) -> (23, 28) (length 15)
        let e1 = brep_builder::make_edge_two_pts(&[-15.0, 0.0, 0.0], &[0.0, 0.0, 0.0]).unwrap();
        let e2 = brep_builder::make_edge_circle(
            &[0.0, 4.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, -1.0, 0.0],
            4.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let e3 = brep_builder::make_edge_two_pts(&[4.0, 4.0, 0.0], &[4.0, 24.0, 0.0]).unwrap();
        let e4 = brep_builder::make_edge_circle(
            &[8.0, 24.0, 0.0],
            &[0.0, 0.0, -1.0],
            &[-1.0, 0.0, 0.0],
            4.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let e5 = brep_builder::make_edge_two_pts(&[8.0, 28.0, 0.0], &[23.0, 28.0, 0.0]).unwrap();
        let shell = make_profile_shell(vec![e1, e2, e3, e4, e5], 12.0);

        let params = SheetMetalParameters::new(2.0, Some(4.0), 0.5, SheetSurface::Mid).unwrap();
        let out = unfold_shell(&shell, Some(params)).unwrap();
        assert_flat_on_xy(&out.flat);

        let flat_faces = explore_faces(&out.flat).unwrap();
        assert_eq!(flat_faces.len(), 5);
        let bends: Vec<_> = flat_faces
            .iter()
            .filter_map(|f| out.face_map.get(f))
            .filter(|r| r.is_bend)
            .collect();
        assert_eq!(bends.len(), 2);
        assert_ne!(
            bends[0].up, bends[1].up,
            "Z-bend folds must have opposite up directions"
        );

        let expected_len = 15.0 + 20.0 + 15.0 + 2.0 * (FRAC_PI_2 * 4.0);
        let area = topo_ds::shape_surface_props(out.flat.as_occt())
            .unwrap()
            .mass;
        assert_close(area / 12.0, expected_len, 1e-3, "Z-bend flat length");
    }

    #[test]
    fn unfold_rejects_sharp_fold_and_cycle() {
        // Sharp 90° corner with no bend radius.
        let e1 = brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[10.0, 0.0, 0.0]).unwrap();
        let e2 = brep_builder::make_edge_two_pts(&[10.0, 0.0, 0.0], &[10.0, 10.0, 0.0]).unwrap();
        let sharp = make_profile_shell(vec![e1, e2], 10.0);
        assert!(unfold_shell(&sharp, None).is_err());

        // Closed rounded rectangle tube (cycle requiring a cut).
        let c1 = brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[10.0, 0.0, 0.0]).unwrap();
        let c2 = brep_builder::make_edge_circle(
            &[10.0, 2.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, -1.0, 0.0],
            2.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let c3 = brep_builder::make_edge_two_pts(&[12.0, 2.0, 0.0], &[12.0, 12.0, 0.0]).unwrap();
        let c4 = brep_builder::make_edge_circle(
            &[10.0, 12.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0],
            2.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let c5 = brep_builder::make_edge_two_pts(&[10.0, 14.0, 0.0], &[0.0, 14.0, 0.0]).unwrap();
        let c6 = brep_builder::make_edge_circle(
            &[0.0, 12.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, 1.0, 0.0],
            2.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let c7 = brep_builder::make_edge_two_pts(&[-2.0, 12.0, 0.0], &[-2.0, 2.0, 0.0]).unwrap();
        let c8 = brep_builder::make_edge_circle(
            &[0.0, 2.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[-1.0, 0.0, 0.0],
            2.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let tube = make_profile_shell(vec![c1, c2, c3, c4, c5, c6, c7, c8], 10.0);
        let err = unfold_shell(&tube, None).unwrap_err();
        assert!(
            err.to_string().contains("cycle"),
            "expected cycle error, got: {err}"
        );
    }
}
