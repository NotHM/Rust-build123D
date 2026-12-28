//! Core [`Face`] operations beyond [`super::Mixin2D`].
//!
//! Provides inherent face methods mirroring upstream
//! `build123d/topology/two_d.py` without duplicating `impl Mixin2D for Face`
//! (which lives in [`super::mixin_2d`]).

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::{GeomType, Keep, ShapeOrientation, ShapeType};
use b123d_core::geometry::{Axis, BoundBox, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::{self, AlgoResult};
use b123d_occt_sys::common::{OcctGeomSurface, OcctShape};
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset::{self, join_type, offset_mode};
use b123d_occt_sys::{brep_builder, geom, topo_ds};

use crate::types::{Edge, Face, Shape, ShapeList, Solid, Vertex, Wire};

use super::OCCT_INFINITE_BOUND;

/// Number of curve samples per non-linear edge when estimating trimmed UV bounds
/// or polygonizing a face boundary for convexity tests.
const CURVE_SAMPLES: usize = 16;

impl Face {
    /// Outer perimeter [`Wire`] of this face.
    ///
    /// Directly explores face wires and ranks candidates by UV bounding-box
    /// area (matching OCCT's `BRepTools::OuterWire` heuristic), falling back to
    /// 3D bounding-box diagonal.
    pub fn outer_wire(&self) -> Result<Wire> {
        let wires = explore_face_typed::<Wire>(self.as_ref(), ShapeType::Wire)?;
        if wires.is_empty() {
            return Err(B123dError::invalid_geometry("face has no boundary wires"));
        }
        if wires.len() == 1 {
            return Ok(wires.into_vec().remove(0));
        }

        let mut best: Option<(Wire, (f64, f64))> = None;
        for wire in wires {
            let score = face_wire_outer_score(self, &wire);
            let replace = match &best {
                None => true,
                Some((_, best_score)) => {
                    score.0 > best_score.0 + TOLERANCE
                        || ((score.0 - best_score.0).abs() <= TOLERANCE && score.1 > best_score.1)
                }
            };
            if replace {
                best = Some((wire, score));
            }
        }
        best.map(|(w, _)| w)
            .ok_or_else(|| B123dError::invalid_geometry("face has no boundary wires"))
    }

    /// Inner hole [`Wire`]s of this face (all boundary wires other than
    /// [`Self::outer_wire`]).
    pub fn inner_wires(&self) -> Result<ShapeList<Wire>> {
        let wires = explore_face_typed::<Wire>(self.as_ref(), ShapeType::Wire)?;
        if wires.len() <= 1 {
            return Ok(ShapeList::new());
        }
        let outer = self.outer_wire()?;
        Ok(ShapeList(
            wires.into_iter().filter(|w| !w.is_same(&outer)).collect(),
        ))
    }

    /// Add one or more interior hole [`Wire`]s to this face, preserving its
    /// existing holes, surface geometry, and orientation.
    pub fn holes_added(&self, holes: &[Wire]) -> Result<Face> {
        let _ = self.try_as_occt()?;
        if holes.is_empty() {
            return Ok(Face(self.deep_copy()?));
        }
        for hole in holes {
            let _ = hole.try_as_occt()?;
        }

        if let Ok(plane) = self.geom_plane() {
            let outer = self.outer_wire()?;
            let outer_sign = wire_signed_area_2d(&outer, &plane)?;
            let mut all_holes = self.inner_wires()?.into_vec();
            all_holes.extend(holes.iter().cloned());
            // BRepBuilderAPI_MakeFace::Add expects hole wires to wind opposite
            // to the outer boundary wire on the supporting plane.
            for hole in &mut all_holes {
                let hole_area = wire_signed_area_2d(hole, &plane)?;
                if outer_sign != 0.0
                    && hole_area != 0.0
                    && hole_area.signum() == outer_sign.signum()
                {
                    *hole = Wire::from_raw_checked(topo_ds::shape_reversed(hole.as_occt()))?;
                }
            }
            let holes_comp = pack_shapes(all_holes.iter().map(AsRef::as_ref))?;
            let unfixed = brep_builder::make_face_with_holes(outer.as_occt(), &holes_comp)
                .map_err(B123dError::occt)?;
            let fixed = fillet_offset::ffi::shape_fix_face(&unfixed, TOLERANCE, true, false)
                .map_err(B123dError::occt)?;
            let mut face = Face::from_raw_checked(fixed)?;
            if let Ok(n) = face_center_normal(&face) {
                if n.dot(plane.z_dir) < 0.0 {
                    face = Face::from_raw_checked(topo_ds::shape_reversed(face.as_occt()))?;
                }
            }
            face.with_meta_from(self);
            return Ok(face);
        }

        // For non-planar faces, extrude each hole wire along the face center
        // normal across the face bounding box and cut it from the face.
        let bbox =
            topo_ds::shape_bounding_box(self.as_occt(), false, 0.0).map_err(B123dError::occt)?;
        let span = BoundBox::from_bbox_data(bbox).diagonal().max(1.0) * 2.0 + 10.0;
        let normal = face_center_normal(self)?;
        let mut current = self.0.clone();
        for hole in holes {
            let hole_face = brep_builder::make_face_from_wire(hole.as_occt(), true)
                .or_else(|_| brep_builder::make_face_from_wire(hole.as_occt(), false))
                .map_err(B123dError::occt)?;
            let shifted = translate_raw(&hole_face, normal * (-0.5 * span))?;
            let cutter_raw = brep_builder::make_prism(&shifted, &(normal * span).to_array(), true)
                .map_err(B123dError::occt)?;
            let cutter = Shape::from_raw_checked(cutter_raw)?;
            current = current.cut(&cutter)?;
        }
        let faces = explore_face_typed::<Face>(&current, ShapeType::Face)?;
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry(
                "holes_added removed the entire face",
            ));
        }
        let mut out = if faces.len() == 1 {
            faces.into_vec().remove(0)
        } else {
            // Choose the largest surviving face if a cutter trimmed an edge fragment.
            faces
                .into_vec()
                .into_iter()
                .max_by(|a, b| {
                    let aa = topo_ds::shape_surface_props(a.as_occt())
                        .map(|p| p.mass)
                        .unwrap_or(0.0);
                    let ab = topo_ds::shape_surface_props(b.as_occt())
                        .map(|p| p.mass)
                        .unwrap_or(0.0);
                    aa.total_cmp(&ab)
                })
                .expect("non-empty faces checked above")
        };
        out.with_meta_from(self);
        Ok(out)
    }

    /// Split this face by an [`Edge`], returning the kept side(s).
    pub fn split_by_edge(&self, edge: &Edge, keep: Keep) -> Result<Shape> {
        let _ = self.try_as_occt()?;
        let _ = edge.try_as_occt()?;
        self.0.split_by_shape(edge, keep)
    }

    /// Split this face by a [`Wire`], returning the kept side(s).
    pub fn split_by_wire(&self, wire: &Wire, keep: Keep) -> Result<Shape> {
        let _ = self.try_as_occt()?;
        let _ = wire.try_as_occt()?;
        self.0.split_by_shape(wire, keep)
    }

    /// Split this face by an infinite [`Plane`], returning the kept side(s).
    pub fn split_by_plane(&self, plane: &Plane, keep: Keep) -> Result<Shape> {
        let _ = self.try_as_occt()?;
        self.0.split_by_plane(plane, keep)
    }

    /// Project an [`Edge`] onto this face along `direction`, returning the
    /// resulting intersection [`Edge`]s on the face surface.
    pub fn project_edge(&self, edge: &Edge, direction: impl VectorLike) -> Result<ShapeList<Edge>> {
        let face_occt = self.try_as_occt()?;
        let edge_occt = edge.try_as_occt()?;
        let dir = direction.to_vector().try_normalized().map_err(|_| {
            B123dError::invalid_argument("project_edge direction must be non-zero and finite")
        })?;
        let reach = projection_span(face_occt, edge_occt)?;
        let ribbon = brep_builder::make_prism(edge_occt, &(dir * reach).to_array(), true)
            .map_err(B123dError::occt)?;

        let opts = brep_algo::ffi::BoolOpOptions {
            fuzzy_value: 0.0,
            parallel: true,
            non_destructive: true,
            glue_mode: brep_algo::glue_mode::OFF,
            simplify_result: false,
            fill_history: false,
            check_inverted: false,
        };
        let raw = brep_algo::ffi::brep_section(face_occt, &ribbon, true, false, false, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        let section = Shape::from_raw_checked(AlgoResult::from_raw(raw).shape)?;
        explore_face_typed::<Edge>(&section, ShapeType::Edge)
    }

    /// Project a [`Wire`] onto this face along `direction`, chaining
    /// connected intersection edges into [`Wire`]s on the face surface.
    pub fn project_wire(&self, wire: &Wire, direction: impl VectorLike) -> Result<ShapeList<Wire>> {
        let face_occt = self.try_as_occt()?;
        let wire_occt = wire.try_as_occt()?;
        let dir = direction.to_vector().try_normalized().map_err(|_| {
            B123dError::invalid_argument("project_wire direction must be non-zero and finite")
        })?;
        let reach = projection_span(face_occt, wire_occt)?;
        let ribbon = brep_builder::make_prism(wire_occt, &(dir * reach).to_array(), true)
            .map_err(B123dError::occt)?;

        let opts = brep_algo::ffi::BoolOpOptions {
            fuzzy_value: 0.0,
            parallel: true,
            non_destructive: true,
            glue_mode: brep_algo::glue_mode::OFF,
            simplify_result: false,
            fill_history: false,
            check_inverted: false,
        };
        let raw = brep_algo::ffi::brep_section(face_occt, &ribbon, true, false, false, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        let section = Shape::from_raw_checked(AlgoResult::from_raw(raw).shape)?;
        let edges = explore_face_typed::<Edge>(&section, ShapeType::Edge)?.into_vec();
        chain_edges_into_wires(&edges, self.as_ref())
    }

    /// Offset this face along its own surface normals by `amount`
    /// (`BRepOffsetAPI_MakeOffsetShape`).
    pub fn offset_3d(&self, amount: f64) -> Result<Face> {
        if !amount.is_finite() {
            return Err(B123dError::invalid_argument(
                "offset_3d amount must be finite",
            ));
        }
        let face_occt = self.try_as_occt()?;
        if amount == 0.0 {
            return Ok(Face(self.deep_copy()?));
        }
        let algo = fillet_offset::ffi::make_offset_shape_by_join(
            face_occt,
            amount,
            TOLERANCE,
            offset_mode::SKIN,
            true,
            false,
            join_type::INTERSECTION,
            true,
        )
        .or_else(|_| fillet_offset::ffi::make_offset_shape_by_simple(face_occt, amount))
        .map_err(|e| B123dError::offset_failure(e.to_string()))?;

        let shape = Shape::from_raw_checked(AlgoResult::from_raw(algo).shape)
            .map_err(|_| B123dError::offset_failure("offset_3d produced null shape"))?;
        let mut out = if shape.shape_type() == ShapeType::Face {
            Face(shape)
        } else {
            let faces = explore_face_typed::<Face>(&shape, ShapeType::Face)?;
            if faces.len() == 1 {
                faces.into_vec().remove(0)
            } else {
                return Err(B123dError::offset_failure(format!(
                    "Face::offset_3d expected 1 resulting face, found {}",
                    faces.len()
                )));
            }
        };
        let area = topo_ds::shape_surface_props(out.as_occt())
            .map_err(B123dError::occt)?
            .mass;
        if area <= TOLERANCE {
            return Err(B123dError::offset_failure(format!(
                "offsetting Face by {amount} collapsed it to zero area"
            )));
        }
        out.with_meta_from(self);
        Ok(out)
    }

    /// Extrude this face linearly along `direction` to produce an oriented
    /// [`Solid`].
    pub fn extrude_face(&self, direction: impl VectorLike) -> Result<Solid> {
        let face_occt = self.try_as_occt()?;
        let vec = direction.to_vector();
        if !vec.x.is_finite()
            || !vec.y.is_finite()
            || !vec.z.is_finite()
            || vec.length() <= TOLERANCE
        {
            return Err(B123dError::invalid_argument(
                "extrude_face direction must be finite and non-zero",
            ));
        }
        let raw = brep_builder::make_prism(face_occt, &vec.to_array(), true)
            .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
        let mut solid = finalize_oriented_solid(raw)?;
        solid.with_meta_from(self);
        Ok(solid)
    }

    /// Revolve this face around `axis` by `angle_deg` degrees to produce an
    /// oriented [`Solid`].
    pub fn revolve_face(&self, axis: &Axis, angle_deg: f64) -> Result<Solid> {
        let face_occt = self.try_as_occt()?;
        if !angle_deg.is_finite() || angle_deg.abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(
                "revolve_face angle_deg must be finite and non-zero",
            ));
        }
        let (dir, abs_deg) = if angle_deg >= 0.0 {
            (axis.direction, angle_deg)
        } else {
            (-axis.direction, -angle_deg)
        };
        let angle_rad = abs_deg * DEG2RAD;
        let raw = brep_builder::make_revol(
            face_occt,
            &axis.position.to_array(),
            &dir.to_array(),
            angle_rad,
            true,
        )
        .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
        let mut solid = finalize_oriented_solid(raw)?;
        solid.with_meta_from(self);
        Ok(solid)
    }

    /// Loft a closed [`Solid`] through two or more section [`Face`]s using
    /// their outer boundary wires.
    pub fn loft_faces(faces: &[Face], ruled: bool) -> Result<Solid> {
        if faces.len() < 2 {
            return Err(B123dError::invalid_argument(format!(
                "loft_faces requires at least 2 faces, got {}",
                faces.len()
            )));
        }
        let mut sections = topo_ds::shape_make_compound();
        for face in faces {
            let outer = face.outer_wire()?;
            let pinned = sections.as_mut().ok_or(B123dError::NullShape)?;
            topo_ds::compound_add(pinned, outer.as_occt()).map_err(B123dError::occt)?;
        }
        let opts = fillet_offset::ffi::ThruSectionsOptions {
            is_solid: true,
            ruled,
            pres3d: TOLERANCE,
            check_compatibility: true,
            ..Default::default()
        };
        let algo = fillet_offset::ffi::make_thru_sections(&sections, &opts)
            .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
        finalize_oriented_solid(AlgoResult::from_raw(algo).shape)
    }

    /// Repair this face via OCCT `ShapeFix_Face`, preserving metadata.
    pub fn fix_face(
        &self,
        precision: f64,
        fix_orientation: bool,
        fix_small_area_wire: bool,
    ) -> Result<Face> {
        if !precision.is_finite() || precision < 0.0 {
            return Err(B123dError::invalid_argument(
                "fix_face precision must be finite and non-negative",
            ));
        }
        let raw = fillet_offset::ffi::shape_fix_face(
            self.try_as_occt()?,
            precision,
            fix_orientation,
            fix_small_area_wire,
        )
        .map_err(B123dError::occt)?;
        let mut out = Face::from_raw_checked(raw)?;
        out.with_meta_from(self);
        Ok(out)
    }

    /// Unwrap this face onto `Plane::XY`.
    ///
    /// - Planar faces are rigidly transformed into their own plane frame so
    ///   shape and area are preserved exactly.
    /// - Cylindrical faces are unrolled isometrically (`x = r * u`, `y = v`).
    /// - Other curved faces are mapped to their planar parametric UV domain
    ///   rectangle on `Plane::XY`.
    pub fn unwrap(&self) -> Result<Face> {
        let _ = self.try_as_occt()?;
        if let Ok(plane) = self.geom_plane() {
            let mat = plane.forward_transform();
            let m = &mat.data;
            let row_major = [
                m[(0, 0)],
                m[(0, 1)],
                m[(0, 2)],
                m[(0, 3)], //
                m[(1, 0)],
                m[(1, 1)],
                m[(1, 2)],
                m[(1, 3)], //
                m[(2, 0)],
                m[(2, 1)],
                m[(2, 2)],
                m[(2, 3)], //
                m[(3, 0)],
                m[(3, 1)],
                m[(3, 2)],
                m[(3, 3)], //
            ];
            let raw = brep_builder::transform_shape(self.as_occt(), &row_major, true)
                .map_err(B123dError::occt)?;
            let mut flat = Face::from_raw_checked(raw)?;
            flat.with_meta_from(self);
            return Ok(flat);
        }

        let bounds = face_uv_bounds(self)?;
        let surf = geom::face_geom_surface(self.as_occt()).map_err(B123dError::occt)?;
        if self.surface_type()? == GeomType::Cylinder {
            let v_mid = 0.5 * (bounds[2] + bounds[3]);
            let u_mid = 0.5 * (bounds[0] + bounds[1]);
            let du = (0.1 * (bounds[1] - bounds[0]).abs()).clamp(1e-4, 0.25);
            let p_a = Vector::from(
                geom::geom_surface_value(&surf, u_mid - du, v_mid).map_err(B123dError::occt)?,
            );
            let p_b = Vector::from(
                geom::geom_surface_value(&surf, u_mid + du, v_mid).map_err(B123dError::occt)?,
            );
            let chord = (p_b - p_a).length();
            let denom = 2.0 * du.sin();
            if denom.abs() > TOLERANCE {
                let radius = chord / denom;
                let width = radius * (bounds[1] - bounds[0]).abs();
                let height = (bounds[3] - bounds[2]).abs();
                if width > TOLERANCE && height > TOLERANCE {
                    let mut flat = Face::make_plane(
                        &Plane::XY,
                        bounds[0] * radius,
                        bounds[1] * radius,
                        bounds[2],
                        bounds[3],
                    )?;
                    flat.with_meta_from(self);
                    return Ok(flat);
                }
            }
        }

        let mut uv_face = Face::make_plane(&Plane::XY, bounds[0], bounds[1], bounds[2], bounds[3])?;
        uv_face.with_meta_from(self);
        Ok(uv_face)
    }

    /// Underlying OCCT surface [`GeomType`] (`Plane`, `Cylinder`, `BSpline`, ...).
    pub fn surface_type(&self) -> Result<GeomType> {
        let code = geom::face_surface_type(self.try_as_occt()?).map_err(B123dError::occt)?;
        Ok(GeomType::from_occt_surface_int(code).unwrap_or(GeomType::Other))
    }

    /// Return the supporting right-handed [`Plane`] if this face is planar, or
    /// [`B123dError::InvalidGeometry`] otherwise.
    pub fn geom_plane(&self) -> Result<Plane> {
        let gtype = self.surface_type()?;
        if matches!(
            gtype,
            GeomType::Cylinder | GeomType::Cone | GeomType::Sphere | GeomType::Torus
        ) {
            return Err(B123dError::invalid_geometry("face is not planar"));
        }

        let bounds = face_uv_bounds(self)?;
        let surf = geom::face_geom_surface(self.as_occt()).map_err(B123dError::occt)?;
        let u_mid = 0.5 * (bounds[0] + bounds[1]);
        let v_mid = 0.5 * (bounds[2] + bounds[3]);
        let p0 =
            Vector::from(geom::geom_surface_value(&surf, u_mid, v_mid).map_err(B123dError::occt)?);
        let mut n0 =
            Vector::from(geom::geom_surface_normal(&surf, u_mid, v_mid).map_err(B123dError::occt)?)
                .try_normalized()?;
        if self.shape_orientation() == ShapeOrientation::Reversed {
            n0 = -n0;
        }

        if gtype != GeomType::Plane {
            for &uf in &[0.15, 0.5, 0.85] {
                for &vf in &[0.15, 0.5, 0.85] {
                    let u = bounds[0] + uf * (bounds[1] - bounds[0]);
                    let v = bounds[2] + vf * (bounds[3] - bounds[2]);
                    let p = Vector::from(
                        geom::geom_surface_value(&surf, u, v).map_err(B123dError::occt)?,
                    );
                    let mut n = Vector::from(
                        geom::geom_surface_normal(&surf, u, v).map_err(B123dError::occt)?,
                    )
                    .try_normalized()?;
                    if self.shape_orientation() == ShapeOrientation::Reversed {
                        n = -n;
                    }
                    if (p - p0).dot(n0).abs() > TOLERANCE
                        || (1.0 - n.dot(n0).abs()).abs() > TOLERANCE
                    {
                        return Err(B123dError::invalid_geometry("face is not planar"));
                    }
                }
            }
            let verts = explore_face_typed::<Vertex>(self.as_ref(), ShapeType::Vertex)?;
            for vtx in verts {
                let p =
                    Vector::from(topo_ds::vertex_point(vtx.as_occt()).map_err(B123dError::occt)?);
                if (p - p0).dot(n0).abs() > TOLERANCE {
                    return Err(B123dError::invalid_geometry("face is not planar"));
                }
            }
        }

        let props = topo_ds::shape_surface_props(self.as_occt()).map_err(B123dError::occt)?;
        let origin = Vector::from(props.center_of_mass);
        Plane::from_normal(origin, n0)
    }

    /// Extract the underlying owned OCCT `Geom_Surface` handle (transformed by
    /// the face's location).
    pub fn to_surface_handle(&self) -> Result<UniquePtr<OcctGeomSurface>> {
        geom::face_geom_surface(self.try_as_occt()?).map_err(B123dError::occt)
    }

    /// Returns `true` if this face contains one or more inner hole wires.
    pub fn has_holes(&self) -> Result<bool> {
        Ok(!self.inner_wires()?.is_empty())
    }

    /// Returns `true` if both `self` and `other` are planar and lie in the same
    /// infinite geometric plane within [`TOLERANCE`] (regardless of normal sign).
    pub fn is_coplanar_with(&self, other: &Face) -> Result<bool> {
        let Ok(p1) = self.geom_plane() else {
            return Ok(false);
        };
        let Ok(p2) = other.geom_plane() else {
            return Ok(false);
        };
        let aligned = (1.0 - p1.z_dir.dot(p2.z_dir).abs()).abs() <= TOLERANCE;
        let dist = (p2.origin - p1.origin).dot(p1.z_dir).abs();
        Ok(aligned && dist <= TOLERANCE)
    }

    /// Returns `true` if this face is convex.
    ///
    /// - Planar faces are convex when they have no holes and every non-zero
    ///   turn along their ordered outer boundary turns in the same sense.
    /// - Curved faces are tested via sampled chord-normal signs across the
    ///   parametric domain (outer sphere/cylinder surfaces report `true`;
    ///   concave hole walls and saddle patches report `false`).
    pub fn is_convex(&self) -> Result<bool> {
        let _ = self.try_as_occt()?;
        if let Ok(plane) = self.geom_plane() {
            if self.has_holes()? {
                return Ok(false);
            }
            let outer = self.outer_wire()?;
            let pts_3d = sample_ordered_wire_points(&outer)?;
            if pts_3d.len() < 3 {
                return Ok(false);
            }
            let pts_2d: Vec<(f64, f64)> = pts_3d
                .into_iter()
                .map(|p| {
                    let local = plane.to_local_coords(p);
                    (local.x, local.y)
                })
                .collect();
            let n = pts_2d.len();
            let mut sign = 0.0_f64;
            for i in 0..n {
                let a = pts_2d[i];
                let b = pts_2d[(i + 1) % n];
                let c = pts_2d[(i + 2) % n];
                let abx = b.0 - a.0;
                let aby = b.1 - a.1;
                let bcx = c.0 - b.0;
                let bcy = c.1 - b.1;
                let cross = abx * bcy - aby * bcx;
                if cross.abs() <= TOLERANCE {
                    continue;
                }
                if sign == 0.0 {
                    sign = cross.signum();
                } else if cross.signum() != sign {
                    return Ok(false);
                }
            }
            return Ok(sign != 0.0);
        }

        // Curved face: check whether neighboring surface points consistently lie
        // on or behind the tangent plane at interior samples (outward normal).
        let bounds = face_uv_bounds(self)?;
        let surf = geom::face_geom_surface(self.as_occt()).map_err(B123dError::occt)?;
        let du = (bounds[1] - bounds[0]) * 0.05;
        let dv = (bounds[3] - bounds[2]) * 0.05;
        let flipped = self.shape_orientation() == ShapeOrientation::Reversed;
        let mut saw_curve = false;

        for &uf in &[0.25, 0.5, 0.75] {
            for &vf in &[0.25, 0.5, 0.75] {
                let u = bounds[0] + uf * (bounds[1] - bounds[0]);
                let v = bounds[2] + vf * (bounds[3] - bounds[2]);
                let p0 =
                    Vector::from(geom::geom_surface_value(&surf, u, v).map_err(B123dError::occt)?);
                let mut n0 =
                    Vector::from(geom::geom_surface_normal(&surf, u, v).map_err(B123dError::occt)?)
                        .try_normalized()?;
                if flipped {
                    n0 = -n0;
                }

                for &(su, sv) in &[(du, 0.0), (-du, 0.0), (0.0, dv), (0.0, -dv)] {
                    let pn = Vector::from(
                        geom::geom_surface_value(&surf, u + su, v + sv)
                            .map_err(B123dError::occt)?,
                    );
                    let signed = (pn - p0).dot(n0);
                    if signed > TOLERANCE {
                        return Ok(false);
                    }
                    if signed < -TOLERANCE {
                        saw_curve = true;
                    }
                }
            }
        }
        Ok(saw_curve)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn explore_face_typed<T>(source: &Shape, target: ShapeType) -> Result<ShapeList<T>>
where
    T: TryFrom<Shape, Error = B123dError> + AsMut<Shape>,
{
    let occt = source.try_as_occt()?;
    let compound =
        topo_ds::shape_explore(occt, target.to_occt_int(), ShapeType::Shape.to_occt_int())
            .map_err(B123dError::occt)?;
    let count = topo_ds::compound_nb_children(&compound);
    let mut out = ShapeList::with_capacity(count);
    for idx in 0..count {
        let raw = topo_ds::compound_get_child(&compound, idx).map_err(B123dError::occt)?;
        let mut item = T::try_from(Shape::from_raw_checked(raw)?)?;
        item.as_mut().set_extracted_from(source);
        out.push(item);
    }
    Ok(out)
}

fn pack_shapes<'a>(shapes: impl IntoIterator<Item = &'a Shape>) -> Result<UniquePtr<OcctShape>> {
    let mut comp = topo_ds::shape_make_compound();
    for s in shapes {
        if s.is_null() {
            continue;
        }
        let pinned = comp.as_mut().ok_or(B123dError::NullShape)?;
        topo_ds::compound_add(pinned, s.as_occt()).map_err(B123dError::occt)?;
    }
    Ok(comp)
}

fn translate_raw(shape: &OcctShape, delta: Vector) -> Result<UniquePtr<OcctShape>> {
    let mat = [
        1.0, 0.0, 0.0, delta.x, //
        0.0, 1.0, 0.0, delta.y, //
        0.0, 0.0, 1.0, delta.z, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    brep_builder::transform_shape(shape, &mat, true).map_err(B123dError::occt)
}

fn finalize_oriented_solid(raw: UniquePtr<OcctShape>) -> Result<Solid> {
    let shape = Shape::from_raw_checked(raw)?;
    let solid_shape = match shape.shape_type() {
        ShapeType::Solid => shape,
        ShapeType::Shell => {
            let s = brep_builder::make_solid_from_shell(shape.as_occt())
                .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
            Shape::from_raw_checked(s)?
        }
        _ => {
            let solids = explore_face_typed::<Solid>(&shape, ShapeType::Solid)?;
            if solids.len() == 1 {
                solids.into_vec().remove(0).into_shape()
            } else {
                return Err(B123dError::topology_mismatch(
                    "Solid",
                    shape.shape_type().to_string(),
                ));
            }
        }
    };

    let oriented = brep_builder::orient_closed_solid(solid_shape.as_occt())
        .ok()
        .and_then(|ptr| Shape::from_raw_checked(ptr).ok())
        .unwrap_or(solid_shape);
    let oriented = match topo_ds::shape_volume_props(oriented.as_occt()) {
        Ok(props) if props.mass < 0.0 => {
            Shape::from_raw_checked(topo_ds::shape_reversed(oriented.as_occt())).unwrap_or(oriented)
        }
        _ => oriented,
    };
    Solid::try_from(oriented)
}

fn projection_span(target: &OcctShape, tool: &OcctShape) -> Result<f64> {
    let b1 = BoundBox::from_bbox_data(
        topo_ds::shape_bounding_box(target, false, 0.0).map_err(B123dError::occt)?,
    );
    let b2 = BoundBox::from_bbox_data(
        topo_ds::shape_bounding_box(tool, false, 0.0).map_err(B123dError::occt)?,
    );
    let min_x = b1.xmin.min(b2.xmin);
    let min_y = b1.ymin.min(b2.ymin);
    let min_z = b1.zmin.min(b2.zmin);
    let max_x = b1.xmax.max(b2.xmax);
    let max_y = b1.ymax.max(b2.ymax);
    let max_z = b1.zmax.max(b2.zmax);
    let dx = max_x - min_x;
    let dy = max_y - min_y;
    let dz = max_z - min_z;
    Ok((dx * dx + dy * dy + dz * dz).sqrt().max(1.0) * 2.0 + 10.0)
}

fn face_center_normal(face: &Face) -> Result<Vector> {
    let bounds = face_uv_bounds(face)?;
    let surf = geom::face_geom_surface(face.as_occt()).map_err(B123dError::occt)?;
    let u = 0.5 * (bounds[0] + bounds[1]);
    let v = 0.5 * (bounds[2] + bounds[3]);
    let mut n = Vector::from(geom::geom_surface_normal(&surf, u, v).map_err(B123dError::occt)?)
        .try_normalized()?;
    if face.shape_orientation() == ShapeOrientation::Reversed {
        n = -n;
    }
    Ok(n)
}

fn is_u_periodic(gtype: GeomType) -> bool {
    matches!(
        gtype,
        GeomType::Cylinder | GeomType::Cone | GeomType::Sphere | GeomType::Torus
    )
}

fn is_v_periodic(gtype: GeomType) -> bool {
    matches!(gtype, GeomType::Torus)
}

fn unwrap_periodic(val: f64, reference: f64, period: f64) -> f64 {
    val + period * ((reference - val) / period).round()
}

fn face_uv_bounds(face: &Face) -> Result<[f64; 4]> {
    let face_occt = face.try_as_occt()?;
    let surf = geom::face_geom_surface(face_occt).map_err(B123dError::occt)?;
    let gtype = GeomType::from_occt_surface_int(
        geom::face_surface_type(face_occt).map_err(B123dError::occt)?,
    )
    .unwrap_or(GeomType::Other);
    let edges = explore_face_typed::<Edge>(face.as_ref(), ShapeType::Edge)?;

    let mut bounds = edges_uv_bounds(face_occt, &surf, gtype, &edges)?;
    if let Some(b) = bounds.as_mut() {
        let degenerate_u = (b[1] - b[0]).abs() <= TOLERANCE;
        let degenerate_v = (b[3] - b[2]).abs() <= TOLERANCE;
        if degenerate_u || degenerate_v {
            if let Ok(sb) = geom::geom_surface_bounds(&surf) {
                if degenerate_u
                    && sb[0].is_finite()
                    && sb[1].is_finite()
                    && sb[0].abs() < OCCT_INFINITE_BOUND
                    && sb[1].abs() < OCCT_INFINITE_BOUND
                {
                    b[0] = sb[0];
                    b[1] = sb[1];
                }
                if degenerate_v
                    && sb[2].is_finite()
                    && sb[3].is_finite()
                    && sb[2].abs() < OCCT_INFINITE_BOUND
                    && sb[3].abs() < OCCT_INFINITE_BOUND
                {
                    b[2] = sb[2];
                    b[3] = sb[3];
                }
            }
        }
    } else if let Ok(sb) = geom::geom_surface_bounds(&surf) {
        if sb
            .iter()
            .all(|v| v.is_finite() && v.abs() < OCCT_INFINITE_BOUND)
        {
            bounds = Some(sb);
        }
    }

    bounds.ok_or_else(|| {
        B123dError::invalid_geometry("could not determine finite UV bounds for face")
    })
}

fn edges_uv_bounds(
    face_occt: &OcctShape,
    surf: &OcctGeomSurface,
    gtype: GeomType,
    edges: &[Edge],
) -> Result<Option<[f64; 4]>> {
    let mut has = false;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    let include = |u: f64,
                   v: f64,
                   has: &mut bool,
                   u_min: &mut f64,
                   u_max: &mut f64,
                   v_min: &mut f64,
                   v_max: &mut f64| {
        if u.is_finite()
            && v.is_finite()
            && u.abs() < OCCT_INFINITE_BOUND
            && v.abs() < OCCT_INFINITE_BOUND
        {
            *u_min = u_min.min(u);
            *u_max = u_max.max(u);
            *v_min = v_min.min(v);
            *v_max = v_max.max(v);
            *has = true;
        }
    };

    for edge in edges {
        if edge.is_null() {
            continue;
        }
        let b = fillet_offset::ffi::shape_analysis_edge_bound_uv(edge.as_occt(), face_occt);
        if b.valid {
            include(
                b.first_u, b.first_v, &mut has, &mut u_min, &mut u_max, &mut v_min, &mut v_max,
            );
            include(
                b.last_u, b.last_v, &mut has, &mut u_min, &mut u_max, &mut v_min, &mut v_max,
            );
        }
    }

    let ref_u = has.then_some(0.5 * (u_min + u_max));
    let ref_v = has.then_some(0.5 * (v_min + v_max));
    let u_per = is_u_periodic(gtype);
    let v_per = is_v_periodic(gtype);
    let sample_all =
        !has || (u_max - u_min).abs() <= TOLERANCE || (v_max - v_min).abs() <= TOLERANCE;

    for edge in edges {
        if edge.is_null() {
            continue;
        }
        let ctype = geom::edge_curve_type(edge.as_occt())
            .ok()
            .and_then(GeomType::from_occt_curve_int)
            .unwrap_or(GeomType::Other);
        if !sample_all && ctype == GeomType::Line {
            continue;
        }
        let Ok(curve) = geom::edge_geom_curve(edge.as_occt()) else {
            continue;
        };
        let Ok([t0, t1]) = geom::edge_curve_bounds(edge.as_occt()) else {
            continue;
        };
        if !t0.is_finite() || !t1.is_finite() || (t1 - t0).abs() <= TOLERANCE {
            continue;
        }
        for k in 0..=CURVE_SAMPLES {
            let t = t0 + (k as f64 / CURVE_SAMPLES as f64) * (t1 - t0);
            let Ok(pt) = geom::geom_curve_value(&curve, t) else {
                continue;
            };
            let Ok(proj) = geom::geom_project_point_on_surface(surf, pt) else {
                continue;
            };
            if !proj.found {
                continue;
            }
            let u = match (u_per, ref_u) {
                (true, Some(mid)) => unwrap_periodic(proj.u, mid, TAU),
                _ => proj.u,
            };
            let v = match (v_per, ref_v) {
                (true, Some(mid)) => unwrap_periodic(proj.v, mid, TAU),
                _ => proj.v,
            };
            include(
                u, v, &mut has, &mut u_min, &mut u_max, &mut v_min, &mut v_max,
            );
        }
    }

    Ok(has.then_some([u_min, u_max, v_min, v_max]))
}

fn face_wire_outer_score(face: &Face, wire: &Wire) -> (f64, f64) {
    let edges = explore_face_typed::<Edge>(wire.as_ref(), ShapeType::Edge)
        .map(ShapeList::into_vec)
        .unwrap_or_default();
    let uv_area = geom::face_geom_surface(face.as_occt())
        .ok()
        .and_then(|surf| {
            let gtype = geom::face_surface_type(face.as_occt())
                .ok()
                .and_then(GeomType::from_occt_surface_int)
                .unwrap_or(GeomType::Other);
            edges_uv_bounds(face.as_occt(), &surf, gtype, &edges)
                .ok()
                .flatten()
        })
        .map(|b| ((b[1] - b[0]) * (b[3] - b[2])).abs())
        .unwrap_or(0.0);
    let diag = topo_ds::shape_bounding_box(wire.as_occt(), false, 0.0)
        .map(|d| BoundBox::from_bbox_data(d).diagonal())
        .unwrap_or(0.0);
    (uv_area, diag)
}

fn chain_edges_into_wires(edges: &[Edge], source: &Shape) -> Result<ShapeList<Wire>> {
    if edges.is_empty() {
        return Ok(ShapeList::new());
    }
    let mut edge_keys: Vec<Vec<(i64, i64, i64)>> = Vec::with_capacity(edges.len());
    let mut vert_to_edges: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (idx, edge) in edges.iter().enumerate() {
        let verts = explore_face_typed::<Vertex>(edge.as_ref(), ShapeType::Vertex)?;
        let mut keys = Vec::with_capacity(verts.len());
        for v in verts {
            let pt = Vector::from(topo_ds::vertex_point(v.as_occt()).map_err(B123dError::occt)?);
            let key = pt.geom_key();
            keys.push(key);
            vert_to_edges.entry(key).or_default().push(idx);
        }
        edge_keys.push(keys);
    }

    let mut visited = HashSet::with_capacity(edges.len());
    let mut wires = ShapeList::new();
    for start in 0..edges.len() {
        if !visited.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut comp = Vec::new();
        while let Some(curr) = stack.pop() {
            comp.push(edges[curr].as_ref());
            for key in &edge_keys[curr] {
                if let Some(neighbors) = vert_to_edges.get(key) {
                    for &next in neighbors {
                        if visited.insert(next) {
                            stack.push(next);
                        }
                    }
                }
            }
        }
        let packed = pack_shapes(comp)?;
        let raw_wire = brep_builder::make_wire_from_edges(&packed).map_err(B123dError::occt)?;
        let mut wire = Wire::from_raw_checked(raw_wire)?;
        wire.set_extracted_from(source);
        wires.push(wire);
    }
    Ok(wires)
}

/// Compute the signed 2D area enclosed by a closed `wire` projected onto
/// `plane` via Green's theorem (`0.5 * sum(x0*y1 - x1*y0)` over oriented edge
/// segments).
fn wire_signed_area_2d(wire: &Wire, plane: &Plane) -> Result<f64> {
    let edges = explore_face_typed::<Edge>(wire.as_ref(), ShapeType::Edge)?;
    let mut sum = 0.0_f64;
    for edge in &edges {
        if edge.is_null() {
            continue;
        }
        let curve = geom::edge_geom_curve(edge.as_occt()).map_err(B123dError::occt)?;
        let [t0, t1] = geom::edge_curve_bounds(edge.as_occt()).map_err(B123dError::occt)?;
        let (a, b) = if edge.shape_orientation() == ShapeOrientation::Reversed {
            (t1, t0)
        } else {
            (t0, t1)
        };
        let ctype = geom::edge_curve_type(edge.as_occt())
            .ok()
            .and_then(GeomType::from_occt_curve_int)
            .unwrap_or(GeomType::Other);
        let n_seg = if ctype == GeomType::Line {
            1usize
        } else {
            CURVE_SAMPLES
        };
        let mut prev = plane.to_local_coords(Vector::from(
            geom::geom_curve_value(&curve, a).map_err(B123dError::occt)?,
        ));
        for k in 1..=n_seg {
            let t = a + (k as f64 / n_seg as f64) * (b - a);
            let curr = plane.to_local_coords(Vector::from(
                geom::geom_curve_value(&curve, t).map_err(B123dError::occt)?,
            ));
            sum += prev.x * curr.y - curr.x * prev.y;
            prev = curr;
        }
    }
    Ok(0.5 * sum)
}

/// Sample ordered 3D points along a closed wire (chaining edges by shared
/// endpoint keys and sampling curved edges).
fn sample_ordered_wire_points(wire: &Wire) -> Result<Vec<Vector>> {
    let edges = explore_face_typed::<Edge>(wire.as_ref(), ShapeType::Edge)?.into_vec();
    if edges.is_empty() {
        return Ok(Vec::new());
    }

    struct EdgeSpan {
        start: Vector,
        end: Vector,
        interior: Vec<Vector>,
    }

    let mut spans = Vec::with_capacity(edges.len());
    for edge in &edges {
        let curve = geom::edge_geom_curve(edge.as_occt()).map_err(B123dError::occt)?;
        let [t0, t1] = geom::edge_curve_bounds(edge.as_occt()).map_err(B123dError::occt)?;
        let (a, b) = if edge.shape_orientation() == ShapeOrientation::Reversed {
            (t1, t0)
        } else {
            (t0, t1)
        };
        let p_start = Vector::from(geom::geom_curve_value(&curve, a).map_err(B123dError::occt)?);
        let p_end = Vector::from(geom::geom_curve_value(&curve, b).map_err(B123dError::occt)?);
        let ctype = geom::edge_curve_type(edge.as_occt())
            .ok()
            .and_then(GeomType::from_occt_curve_int)
            .unwrap_or(GeomType::Other);
        let mut interior = Vec::new();
        if ctype != GeomType::Line {
            for k in 1..CURVE_SAMPLES {
                let t = a + (k as f64 / CURVE_SAMPLES as f64) * (b - a);
                interior.push(Vector::from(
                    geom::geom_curve_value(&curve, t).map_err(B123dError::occt)?,
                ));
            }
        }
        spans.push(EdgeSpan {
            start: p_start,
            end: p_end,
            interior,
        });
    }

    // Order spans into a single loop by matching nearest endpoint.
    let mut used = vec![false; spans.len()];
    used[0] = true;
    let mut ordered = Vec::with_capacity(spans.len() * 2);
    ordered.push(spans[0].start);
    ordered.extend_from_slice(&spans[0].interior);
    let mut curr = spans[0].end;

    for _ in 1..spans.len() {
        let mut best: Option<(usize, bool, f64)> = None;
        for (i, sp) in spans.iter().enumerate() {
            if used[i] {
                continue;
            }
            let d_fwd = (sp.start - curr).length();
            let d_rev = (sp.end - curr).length();
            let (rev, dist) = if d_fwd <= d_rev {
                (false, d_fwd)
            } else {
                (true, d_rev)
            };
            if best.is_none_or(|(_, _, bd)| dist < bd) {
                best = Some((i, rev, dist));
            }
        }
        let Some((idx, rev, _)) = best else {
            break;
        };
        used[idx] = true;
        if !rev {
            ordered.push(spans[idx].start);
            ordered.extend_from_slice(&spans[idx].interior);
            curr = spans[idx].end;
        } else {
            ordered.push(spans[idx].end);
            ordered.extend(spans[idx].interior.iter().rev().copied());
            curr = spans[idx].start;
        }
    }

    // Drop consecutive duplicate vertices.
    let mut dedup: Vec<Vector> = Vec::with_capacity(ordered.len());
    for p in ordered {
        if dedup
            .last()
            .is_none_or(|prev| (*prev - p).length() > TOLERANCE)
        {
            dedup.push(p);
        }
    }
    if dedup.len() > 2 && (dedup[0] - *dedup.last().unwrap()).length() <= TOLERANCE {
        dedup.pop();
    }
    Ok(dedup)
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
    fn holes_added_outer_inner_and_has_holes() {
        let base = Face::make_rect(10.0, 10.0, &Plane::XY).expect("base rect");
        assert!(!base.has_holes().expect("has_holes"));

        let hole_pts = [
            -2.0, -2.0, 0.0, //
            2.0, -2.0, 0.0, //
            2.0, 2.0, 0.0, //
            -2.0, 2.0, 0.0, //
        ];
        let hole =
            Wire::from_raw_checked(brep_builder::make_polygon(&hole_pts, true).unwrap()).unwrap();
        let holed = base.holes_added(&[hole]).expect("holes_added");
        assert!(holed.is_valid());
        assert!(holed.has_holes().expect("has_holes"));
        assert_eq!(holed.inner_wires().expect("inner_wires").len(), 1);
        assert!(holed.outer_wire().is_ok());
        assert!((holed.area().expect("area") - 84.0).abs() < 1e-4);
        assert!(!holed.is_convex().expect("holed not convex"));
    }

    #[test]
    fn split_by_edge_wire_and_plane() {
        let rect = Face::make_rect(10.0, 10.0, &Plane::XY).expect("rect");

        let split_edge = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, -6.0, 0.0], &[0.0, 6.0, 0.0]).unwrap(),
        )
        .unwrap();
        let split_e = rect
            .split_by_edge(&split_edge, Keep::All)
            .expect("split edge");
        let faces_e = explore_face_typed::<Face>(&split_e, ShapeType::Face).unwrap();
        assert_eq!(faces_e.len(), 2);

        let split_w_raw =
            brep_builder::make_wire_from_edges(split_edge.as_occt()).expect("split wire");
        let split_w = Wire::from_raw_checked(split_w_raw).unwrap();
        let split_wire_res = rect.split_by_wire(&split_w, Keep::All).expect("split wire");
        let faces_w = explore_face_typed::<Face>(&split_wire_res, ShapeType::Face).unwrap();
        assert_eq!(faces_w.len(), 2);

        let top = rect
            .split_by_plane(&Plane::YZ, Keep::Top)
            .expect("split plane");
        let top_area = topo_ds::shape_surface_props(top.as_occt()).unwrap().mass;
        assert!((top_area - 50.0).abs() < 1e-4);
    }

    #[test]
    fn project_edge_and_wire_onto_face() {
        let target = Face::make_rect(20.0, 20.0, &Plane::XY).expect("target");
        let edge = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[-4.0, 0.0, 10.0], &[4.0, 0.0, 10.0]).unwrap(),
        )
        .unwrap();
        let projected_edges = target
            .project_edge(&edge, (0.0, 0.0, -1.0))
            .expect("project_edge");
        assert_eq!(projected_edges.len(), 1);
        let len = geom::edge_length(projected_edges[0].as_occt()).unwrap();
        assert!((len - 8.0).abs() < 1e-4);
        let curve = geom::edge_geom_curve(projected_edges[0].as_occt()).unwrap();
        let bounds = geom::edge_curve_bounds(projected_edges[0].as_occt()).unwrap();
        let p = geom::geom_curve_value(&curve, bounds[0]).unwrap();
        assert!(p[2].abs() < 1e-5);

        let sq_pts = [
            -2.0, -2.0, 8.0, //
            2.0, -2.0, 8.0, //
            2.0, 2.0, 8.0, //
            -2.0, 2.0, 8.0, //
        ];
        let wire =
            Wire::from_raw_checked(brep_builder::make_polygon(&sq_pts, true).unwrap()).unwrap();
        let projected_wires = target
            .project_wire(&wire, (0.0, 0.0, -1.0))
            .expect("project_wire");
        assert_eq!(projected_wires.len(), 1);
        let wlen = topo_ds::shape_linear_props(projected_wires[0].as_occt())
            .unwrap()
            .mass;
        assert!((wlen - 16.0).abs() < 1e-4);
    }

    #[test]
    fn extrude_revolve_loft_offset_and_fix() {
        let rect = Face::make_rect(4.0, 5.0, &Plane::XY).expect("rect");

        let prism = rect.extrude_face((0.0, 0.0, 10.0)).expect("extrude_face");
        let prism_vol = topo_ds::shape_volume_props(prism.as_occt()).unwrap().mass;
        assert!((prism_vol - 200.0).abs() < 1e-4);

        let profile = Face::make_plane(&Plane::XZ, 5.0, 7.0, 0.0, 3.0).expect("rev profile");
        let ring = profile.revolve_face(&Axis::Z, 360.0).expect("revolve_face");
        // pi * (7^2 - 5^2) * 3 = 72 * pi
        let ring_vol = topo_ds::shape_volume_props(ring.as_occt()).unwrap().mass;
        assert!((ring_vol - 72.0 * PI).abs() < 1e-2);

        let top_rect = Face::make_rect(4.0, 5.0, &Plane::XY.offset(6.0)).expect("top rect");
        let lofted = Face::loft_faces(&[rect.clone(), top_rect], true).expect("loft_faces");
        let loft_vol = topo_ds::shape_volume_props(lofted.as_occt()).unwrap().mass;
        assert!((loft_vol - 120.0).abs() < 1e-4);

        let fixed = rect.fix_face(TOLERANCE, true, false).expect("fix_face");
        assert!(fixed.is_valid());

        let cyl_box = brep_builder::make_cylinder(5.0, 10.0, TAU).unwrap();
        let cyl_faces = topo_ds::shape_explore(
            &cyl_box,
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .unwrap();
        let mut cyl_face = None;
        for i in 0..topo_ds::compound_nb_children(&cyl_faces) {
            let f = Face::from_raw_checked(topo_ds::compound_get_child(&cyl_faces, i).unwrap())
                .unwrap();
            if f.surface_type().unwrap() == GeomType::Cylinder {
                cyl_face = Some(f);
                break;
            }
        }
        let cyl_face = cyl_face.expect("cylinder lateral face");
        let offset_cyl = cyl_face.offset_3d(2.0).expect("offset_3d");
        assert!((offset_cyl.area().unwrap() - TAU * 7.0 * 10.0).abs() < 1e-3);
        assert!(cyl_face.is_convex().expect("outer cylinder convex"));
    }

    #[test]
    fn unwrap_geom_plane_surface_handle_coplanar_and_convex() {
        let tilted = Plane::YZ.offset(3.0);
        let f1 = Face::make_rect(10.0, 4.0, &tilted).expect("f1");
        let f2 = Face::make_plane(&tilted, 20.0, 25.0, -2.0, 2.0).expect("f2");
        let f3 = Face::make_rect(10.0, 4.0, &Plane::YZ.offset(5.0)).expect("f3");

        assert_eq!(f1.surface_type().expect("surface_type"), GeomType::Plane);
        let pln = f1.geom_plane().expect("geom_plane");
        assert!(pln.z_dir.approx_eq(Vector::X, 1e-5));
        assert!(f1.to_surface_handle().is_ok());
        assert!(f1.is_coplanar_with(&f2).expect("coplanar"));
        assert!(!f1.is_coplanar_with(&f3).expect("not coplanar"));
        assert!(f1.is_convex().expect("rect convex"));

        let flat = f1.unwrap().expect("unwrap planar");
        assert!((flat.area().unwrap() - 40.0).abs() < 1e-4);
        assert!(flat.center_of_mass().unwrap().z.abs() < 1e-5);

        // Concave L-shape polygon must report is_convex() == false.
        let l_shape = Face::make_polygon(
            &[
                (0.0, 0.0),
                (10.0, 0.0),
                (10.0, 4.0),
                (4.0, 4.0),
                (4.0, 10.0),
                (0.0, 10.0),
            ],
            None,
        )
        .expect("l_shape");
        assert!(!l_shape.is_convex().expect("l_shape concave"));

        // Unwrap cylinder lateral face preserves surface area.
        let cyl = brep_builder::make_cylinder(5.0, 10.0, TAU).unwrap();
        let faces = topo_ds::shape_explore(
            &cyl,
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .unwrap();
        let mut lat = None;
        for i in 0..topo_ds::compound_nb_children(&faces) {
            let f =
                Face::from_raw_checked(topo_ds::compound_get_child(&faces, i).unwrap()).unwrap();
            if f.surface_type().unwrap() == GeomType::Cylinder {
                lat = Some(f);
                break;
            }
        }
        let flat_cyl = lat.expect("lat").unwrap().expect("unwrap cylinder");
        assert!((flat_cyl.area().unwrap() - TAU * 5.0 * 10.0).abs() < 1e-3);
    }
}
