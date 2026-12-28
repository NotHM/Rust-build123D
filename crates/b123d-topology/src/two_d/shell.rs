//! Core [`Shell`] constructors, validation, sewing, offsetting, thickening,
//! splitting, and solid promotion beyond [`super::Mixin2D`].
//!
//! Mirrors upstream `build123d/topology/two_d.py` (`Shell`) without
//! duplicating `impl Mixin2D for Shell` (which lives in [`super::mixin_2d`]).

use std::collections::HashMap;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Keep, ShapeType};
use b123d_core::geometry::{BoundBox, Plane};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::AlgoResult;
use b123d_occt_sys::common::OcctShape;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset::{self, join_type, offset_mode};
use b123d_occt_sys::{brep_builder, topo_ds};

use crate::types::{Edge, Face, Shape, ShapeList, Shell, Solid, Vertex};

impl Shell {
    /// Build a connected [`Shell`] by sewing `faces` together with the default
    /// [`TOLERANCE`].
    #[inline]
    pub fn make_shell(faces: &[Face]) -> Result<Shell> {
        Self::sew_faces(faces, TOLERANCE)
    }

    /// Sew `faces` together within `tol` into a single connected [`Shell`].
    pub fn sew_faces(faces: &[Face], tol: f64) -> Result<Shell> {
        if !tol.is_finite() || tol <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "sew_faces tolerance must be finite and positive, got {tol}"
            )));
        }
        if faces.is_empty() {
            return Err(B123dError::NullShape);
        }
        let mut comp = topo_ds::shape_make_compound();
        let mut count = 0usize;
        for f in faces {
            if f.is_null() {
                continue;
            }
            let pinned = comp.as_mut().ok_or(B123dError::NullShape)?;
            topo_ds::compound_add(pinned, f.as_occt()).map_err(B123dError::occt)?;
            count += 1;
        }
        if count == 0 {
            return Err(B123dError::NullShape);
        }

        let sewn = brep_builder::sew_shapes(&comp, tol).map_err(B123dError::occt)?;
        let shape = Shape::from_raw_checked(sewn)?;
        extract_single_shell(shape, count)
    }

    /// Returns `true` if this shell is non-empty and closed (every edge is
    /// shared by at least two faces, leaving no free boundary edges).
    pub fn is_closed(&self) -> Result<bool> {
        let faces = self.faces()?;
        if faces.is_empty() {
            return Ok(false);
        }
        let mut buckets: HashMap<u64, Vec<(Edge, usize)>> = HashMap::new();
        for face in &faces {
            let f_edges = explore_shell_typed::<Edge>(face.as_ref(), ShapeType::Edge)?;
            for edge in f_edges {
                let entry = buckets.entry(edge.hash_code()).or_default();
                if let Some((_, cnt)) = entry.iter_mut().find(|(e, _)| e.is_same(&edge)) {
                    *cnt += 1;
                } else {
                    entry.push((edge, 1));
                }
            }
        }
        if buckets.is_empty() {
            return Ok(false);
        }
        Ok(buckets.into_values().flatten().all(|(_, count)| count >= 2))
    }

    /// Returns `true` if OCCT's `BRepCheck_Analyzer` reports this shell valid.
    #[inline]
    pub fn is_valid(&self) -> bool {
        !self.is_null() && brep_builder::shape_is_valid(self.as_occt())
    }

    /// Attempt to repair defects in this shell via OCCT `ShapeFix_Shape`.
    ///
    /// Returns a clone unchanged when already valid.
    pub fn fix(&self) -> Result<Shell> {
        let occt = self.try_as_occt()?;
        if self.is_valid() {
            return Ok(self.clone());
        }
        let raw =
            fillet_offset::ffi::shape_fix_shape(occt, 0.0, 0.0, 0.0).map_err(B123dError::occt)?;
        let shape = Shape::from_raw_checked(raw)?;
        let mut out = extract_single_shell(shape, self.faces()?.len())?;
        out.with_meta_from(self);
        Ok(out)
    }

    /// Offset this shell along its surface normals by `amount`
    /// (`BRepOffsetAPI_MakeOffsetShape`).
    pub fn offset_3d(&self, amount: f64) -> Result<Shell> {
        if !amount.is_finite() {
            return Err(B123dError::invalid_argument(
                "offset_3d amount must be finite",
            ));
        }
        let shell_occt = self.try_as_occt()?;
        if amount == 0.0 {
            return Ok(Shell(self.deep_copy()?));
        }

        let algo = fillet_offset::ffi::make_offset_shape_by_join(
            shell_occt,
            amount,
            TOLERANCE,
            offset_mode::SKIN,
            true,
            false,
            join_type::INTERSECTION,
            true,
        )
        .or_else(|_| fillet_offset::ffi::make_offset_shape_by_simple(shell_occt, amount))
        .map_err(|e| B123dError::offset_failure(e.to_string()))?;

        let shape = Shape::from_raw_checked(AlgoResult::from_raw(algo).shape)
            .map_err(|_| B123dError::offset_failure("offset_3d produced null shape"))?;
        let mut out = match shape.shape_type() {
            ShapeType::Shell => Shell(shape),
            _ => {
                let shells = explore_shell_typed::<Shell>(&shape, ShapeType::Shell)?;
                if shells.len() == 1 {
                    shells.into_vec().remove(0)
                } else {
                    let faces = explore_shell_typed::<Face>(&shape, ShapeType::Face)?.into_vec();
                    Self::sew_faces(&faces, TOLERANCE)?
                }
            }
        };
        if out.area()? <= TOLERANCE {
            return Err(B123dError::offset_failure(format!(
                "offsetting Shell by {amount} collapsed it to zero area"
            )));
        }
        out.with_meta_from(self);
        Ok(out)
    }

    /// Thicken this shell into a closed, properly oriented [`Solid`] by `depth`.
    ///
    /// When `both` is `true`, material is added symmetrically on both sides of
    /// the shell (total thickness `2 * |depth|`).
    pub fn thicken(&self, depth: f64, both: bool) -> Result<Solid> {
        if !depth.is_finite() || depth.abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(
                "thicken depth must be finite and non-zero",
            ));
        }
        let base_occt = self.try_as_occt()?;
        let empty_closing = topo_ds::shape_make_compound();
        let run_single = |base: &OcctShape, d: f64| -> Result<Solid> {
            if let Ok(res) = fillet_offset::ffi::make_thick_solid_by_simple(base, d) {
                let algo = AlgoResult::from_raw(res);
                if let Ok(solid) = finalize_solid(algo.shape) {
                    if brep_builder::shape_is_valid(solid.as_occt()) {
                        return Ok(solid);
                    }
                }
            }
            let res = fillet_offset::ffi::make_thick_solid_by_join(
                base,
                &empty_closing,
                d,
                TOLERANCE,
                offset_mode::SKIN,
                false,
                false,
                join_type::ARC,
                false,
            )
            .map_err(|e| B123dError::offset_failure(e.to_string()))?;
            finalize_solid(AlgoResult::from_raw(res).shape)
        };

        let mut solid = if !both {
            run_single(base_occt, depth)?
        } else {
            let shifted_algo = fillet_offset::ffi::make_offset_shape_by_join(
                base_occt,
                -depth,
                TOLERANCE,
                offset_mode::SKIN,
                true,
                false,
                join_type::INTERSECTION,
                true,
            )
            .or_else(|_| fillet_offset::ffi::make_offset_shape_by_simple(base_occt, -depth))
            .map_err(|e| B123dError::offset_failure(e.to_string()))?;
            let shifted = Shape::from_raw_checked(AlgoResult::from_raw(shifted_algo).shape)?;
            run_single(shifted.as_occt(), 2.0 * depth)?
        };
        solid.with_meta_from(self);
        Ok(solid)
    }

    /// Promote a closed [`Shell`] into an outward-oriented [`Solid`].
    ///
    /// Validates closure via [`Self::is_closed`] and orients the resulting
    /// solid via `BRepLib::OrientClosedSolid` (reversing if volume is negative).
    pub fn to_solid(&self) -> Result<Solid> {
        let shell_occt = self.try_as_occt()?;
        if !self.is_closed()? {
            return Err(B123dError::invalid_geometry(
                "cannot convert an open shell to a solid",
            ));
        }
        let raw_solid =
            brep_builder::make_solid_from_shell(shell_occt).map_err(B123dError::occt)?;
        let oriented_raw = brep_builder::orient_closed_solid(&raw_solid)
            .map_err(|e| B123dError::invalid_geometry(e.to_string()))?;
        let mut oriented = Shape::from_raw_checked(oriented_raw)?;
        if let Ok(props) = topo_ds::shape_volume_props(oriented.as_occt()) {
            if props.mass < 0.0 {
                oriented = Shape::from_raw_checked(topo_ds::shape_reversed(oriented.as_occt()))?;
            }
        }
        let mut solid = Solid::try_from(oriented)?;
        solid.with_meta_from(self);
        Ok(solid)
    }

    /// All unique [`Face`] sub-shapes belonging to this shell.
    pub fn faces(&self) -> Result<ShapeList<Face>> {
        explore_shell_typed(self.as_ref(), ShapeType::Face)
    }

    /// All unique [`Edge`] sub-shapes belonging to this shell.
    pub fn edges(&self) -> Result<ShapeList<Edge>> {
        explore_shell_typed(self.as_ref(), ShapeType::Edge)
    }

    /// All unique [`Vertex`] sub-shapes belonging to this shell.
    pub fn vertices(&self) -> Result<ShapeList<Vertex>> {
        explore_shell_typed(self.as_ref(), ShapeType::Vertex)
    }

    /// Total surface area computed via OCCT `BRepGProp::SurfaceProperties`.
    pub fn area(&self) -> Result<f64> {
        let props = topo_ds::shape_surface_props(self.try_as_occt()?).map_err(B123dError::occt)?;
        Ok(props.mass)
    }

    /// Enclosed volume if this shell is closed, or `0.0` for an open shell.
    pub fn volume(&self) -> Result<f64> {
        let _ = self.try_as_occt()?;
        if !self.is_closed()? {
            return Ok(0.0);
        }
        let solid = self.to_solid()?;
        let props = topo_ds::shape_volume_props(solid.as_occt()).map_err(B123dError::occt)?;
        Ok(props.mass.abs())
    }

    /// Axis-aligned 3D bounding box computed via `BRepBndLib`.
    pub fn bounding_box(&self, optimal: bool, tolerance: f64) -> Result<BoundBox> {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(B123dError::invalid_argument(
                "bounding_box tolerance must be finite and non-negative",
            ));
        }
        let data = topo_ds::shape_bounding_box(self.try_as_occt()?, optimal, tolerance)
            .map_err(B123dError::occt)?;
        Ok(BoundBox::from_bbox_data(data))
    }

    /// Split this shell by an infinite [`Plane`], returning the kept side(s).
    pub fn split_by_plane(&self, plane: &Plane, keep: Keep) -> Result<Shape> {
        let _ = self.try_as_occt()?;
        self.0.split_by_plane(plane, keep)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn explore_shell_typed<T>(source: &Shape, target: ShapeType) -> Result<ShapeList<T>>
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

fn extract_single_shell(shape: Shape, input_count: usize) -> Result<Shell> {
    match shape.shape_type() {
        ShapeType::Shell => Ok(Shell(shape)),
        ShapeType::Compound => {
            let shells = explore_shell_typed::<Shell>(&shape, ShapeType::Shell)?;
            if shells.len() == 1 && topo_ds::compound_nb_children(shape.as_occt()) == 1 {
                Ok(shells.into_vec().remove(0))
            } else {
                Err(B123dError::invalid_geometry(format!(
                    "faces did not sew into a single connected Shell (found {} shell(s))",
                    shells.len()
                )))
            }
        }
        ShapeType::Face if input_count == 1 => Err(B123dError::topology_mismatch(
            "Shell (at least two connected faces required to sew a Shell)",
            "Face",
        )),
        other => Err(B123dError::invalid_geometry(format!(
            "faces did not sew into a single connected Shell (got {other})"
        ))),
    }
}

fn finalize_solid(raw: UniquePtr<OcctShape>) -> Result<Solid> {
    let shape = Shape::from_raw_checked(raw)?;
    let solid_shape = match shape.shape_type() {
        ShapeType::Solid => shape,
        ShapeType::Shell => {
            let s = brep_builder::make_solid_from_shell(shape.as_occt())
                .map_err(|e| B123dError::offset_failure(e.to_string()))?;
            Shape::from_raw_checked(s)?
        }
        _ => {
            let solids = explore_shell_typed::<Solid>(&shape, ShapeType::Solid)?;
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

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn box_faces(dx: f64, dy: f64, dz: f64) -> Vec<Face> {
        let solid = brep_builder::make_box(dx, dy, dz).expect("box");
        let comp = topo_ds::shape_explore(
            &solid,
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .expect("explore faces");
        let n = topo_ds::compound_nb_children(&comp);
        (0..n)
            .map(|i| {
                Face::from_raw_checked(topo_ds::compound_get_child(&comp, i).unwrap()).unwrap()
            })
            .collect()
    }

    #[test]
    fn make_shell_sew_faces_and_closed_volume() {
        let faces = box_faces(10.0, 20.0, 30.0);
        assert_eq!(faces.len(), 6);

        let shell = Shell::make_shell(&faces).expect("make_shell");
        assert!(shell.is_valid());
        assert!(shell.is_closed().expect("is_closed"));
        assert_eq!(shell.faces().expect("faces").len(), 6);
        assert_eq!(shell.edges().expect("edges").len(), 12);
        assert_eq!(shell.vertices().expect("vertices").len(), 8);

        let expected_area = 2.0 * (10.0 * 20.0 + 20.0 * 30.0 + 10.0 * 30.0);
        assert!((shell.area().expect("area") - expected_area).abs() < 1e-4);
        assert!((shell.volume().expect("volume") - 6000.0).abs() < 1e-3);

        let bbox = shell.bounding_box(false, 0.0).expect("bounding_box");
        assert!((bbox.xmin - 0.0).abs() < 1e-5);
        assert!((bbox.xmax - 10.0).abs() < 1e-5);
        assert!((bbox.ymax - 20.0).abs() < 1e-5);
        assert!((bbox.zmax - 30.0).abs() < 1e-5);

        let solid = shell.to_solid().expect("to_solid");
        let vol = topo_ds::shape_volume_props(solid.as_occt()).unwrap().mass;
        assert!((vol - 6000.0).abs() < 1e-3);

        let fixed = shell.fix().expect("fix");
        assert!(fixed.is_valid());
    }

    #[test]
    fn open_shell_volume_is_zero_and_to_solid_errors() {
        let faces = box_faces(10.0, 10.0, 10.0);
        let open = Shell::sew_faces(&faces[..5], TOLERANCE).expect("open shell");
        assert!(open.is_valid());
        assert!(!open.is_closed().expect("is_closed"));
        assert_eq!(open.volume().expect("open volume"), 0.0);
        assert!(open.to_solid().is_err());

        // Thicken an open planar L-shell into a closed solid.
        let f1 = Face::make_rect(10.0, 10.0, &Plane::XY).expect("f1");
        let f2 = Face::make_plane(&Plane::YZ.offset(5.0), -5.0, 5.0, 0.0, 10.0).expect("f2");
        let l_shell = Shell::make_shell(&[f1, f2]).expect("l_shell");
        assert!(!l_shell.is_closed().expect("l open"));
        assert!((l_shell.area().expect("l area") - 200.0).abs() < 1e-4);

        let thick = l_shell.thicken(1.0, false).expect("thicken");
        let t_vol = topo_ds::shape_volume_props(thick.as_occt()).unwrap().mass;
        assert!(t_vol > 150.0 && t_vol < 250.0);

        let offset = l_shell.offset_3d(1.0).expect("offset_3d");
        assert!(offset.is_valid());
        assert!(offset.area().unwrap() > 150.0);
    }

    #[test]
    fn split_by_plane_divides_shell() {
        let faces = box_faces(10.0, 10.0, 10.0);
        let shell = Shell::make_shell(&faces).expect("shell");
        let cut_plane = Plane::XY.offset(5.0);
        let top = shell
            .split_by_plane(&cut_plane, Keep::Top)
            .expect("split top");
        let top_area = topo_ds::shape_surface_props(top.as_occt()).unwrap().mass;
        // Top half of a 10x10x10 open-bottom shell: 100 (top) + 4*50 (sides) = 300.
        assert!((top_area - 300.0).abs() < 1e-3);
    }

    #[test]
    fn validation_and_error_cases() {
        assert!(Shell::sew_faces(&[], TOLERANCE).is_err());
        assert!(Shell::sew_faces(&box_faces(1.0, 1.0, 1.0), 0.0).is_err());
        let null_shell = Shell::null();
        assert!(!null_shell.is_valid());
        assert!(matches!(null_shell.to_solid(), Err(B123dError::NullShape)));
        assert!(matches!(
            null_shell.offset_3d(1.0),
            Err(B123dError::NullShape)
        ));
    }
}
