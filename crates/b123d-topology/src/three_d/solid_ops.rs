//! Convenience solid modeling operation wrappers on [`Solid`].
//!
//! Provides ergonomic inherent methods on [`Solid`] delegating to [`Mixin3D`]
//! for fillets, chamfers, drafts, hollowing, 3D offsets, and `max_fillet`, plus
//! direct wrappers for OCCT local feature prisms (`BRepFeat_MakePrism` and
//! `BRepFeat_MakeDPrism`).

use b123d_core::enums::{Kind, ShapeType};
use b123d_core::geometry::{Plane, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::{self, AlgoResult};
use b123d_occt_sys::topo_ds;

use crate::types::{Edge, Face, Shape, Solid};

use super::{FilletShape, Mixin3D};

fn unwrap_single_child_compound(shape: Shape) -> Result<Shape> {
    if shape.is_null() || shape.shape_type() != ShapeType::Compound {
        return Ok(shape);
    }
    if topo_ds::compound_nb_children(shape.as_occt()) == 1 {
        let raw = topo_ds::compound_get_child(shape.as_occt(), 0).map_err(B123dError::occt)?;
        let mut inner = Shape::from_raw_checked(raw)?;
        inner.with_meta_from(&shape);
        return unwrap_single_child_compound(inner);
    }
    Ok(shape)
}

impl Solid {
    /// Fillet `edges` with a constant `radius`.
    #[inline]
    pub fn fillet_edges(&self, radius: f64, edges: &[Edge]) -> Result<Solid> {
        <Solid as Mixin3D>::fillet(self, radius, edges)
    }

    /// Fillet `edges` with variable `(u_param, radius)` control points per edge.
    #[inline]
    pub fn fillet_variable_edges(
        &self,
        edges: &[Edge],
        u_and_radii: &[&[(f64, f64)]],
        fillet_shape: FilletShape,
    ) -> Result<Solid> {
        <Solid as Mixin3D>::fillet_variable(self, edges, u_and_radii, fillet_shape)
    }

    /// Symmetrically chamfer `edges` by `length`.
    #[inline]
    pub fn chamfer_edges(&self, length: f64, edges: &[Edge]) -> Result<Solid> {
        <Solid as Mixin3D>::chamfer(self, length, edges)
    }

    /// Asymmetrically chamfer `edges` with distances `(length, length2)`
    /// measured relative to `reference_faces` (pass `&[]` to auto-resolve an
    /// adjacent face per edge).
    #[inline]
    pub fn chamfer_edges_asym(
        &self,
        length: f64,
        length2: f64,
        edges: &[Edge],
        reference_faces: &[Face],
    ) -> Result<Solid> {
        <Solid as Mixin3D>::chamfer_asym(self, length, length2, edges, reference_faces)
    }

    /// Chamfer `edges` by `distance` and `angle_deg` (degrees) measured
    /// relative to `reference_faces` (pass `&[]` to auto-resolve an adjacent
    /// face per edge).
    #[inline]
    pub fn chamfer_edges_angle(
        &self,
        distance: f64,
        angle_deg: f64,
        edges: &[Edge],
        reference_faces: &[Face],
    ) -> Result<Solid> {
        <Solid as Mixin3D>::chamfer_angle(self, distance, angle_deg, edges, reference_faces)
    }

    /// Apply a uniform draft angle `angle_deg` (degrees) to `faces` about
    /// `neutral_plane`, returning [`B123dError::DraftAngle`] on failure.
    #[inline]
    pub fn draft_faces(
        &self,
        faces: &[Face],
        neutral_plane: Plane,
        angle_deg: f64,
    ) -> Result<Solid> {
        <Solid as Mixin3D>::draft(self, faces, neutral_plane, angle_deg)
    }

    /// Hollow this solid with wall `thickness` (negative inwards, positive
    /// outwards), removing `openings`. Passing `&[]` produces a watertight
    /// hollow solid.
    #[inline]
    pub fn hollow_opening_faces(&self, openings: &[Face], thickness: f64) -> Result<Solid> {
        <Solid as Mixin3D>::hollow(self, openings, thickness)
    }

    /// Offset this solid by `thickness` (positive outwards, negative inwards)
    /// with optional `openings` and corner join `kind`.
    #[inline]
    pub fn offset_solid(&self, openings: &[Face], thickness: f64, kind: Kind) -> Result<Solid> {
        <Solid as Mixin3D>::offset_3d(self, openings, thickness, kind)
    }

    /// Add or subtract a local prismatic feature (`BRepFeat_MakePrism`).
    #[allow(clippy::too_many_arguments)]
    pub fn make_prism_feat(
        &self,
        profile: &Face,
        basis: Option<&Face>,
        direction: impl VectorLike,
        length: Option<f64>,
        thru_all: bool,
        until: Option<&Shape>,
        additive: bool,
    ) -> Result<Solid> {
        let base = self.0.try_as_occt()?;
        let prof_occt = profile.0.try_as_occt()?;
        let dir = direction.to_vector().try_normalized()?;
        if let Some(len) = length {
            if !len.is_finite() {
                return Err(B123dError::invalid_argument(format!(
                    "make_prism_feat length must be finite, got {len}"
                )));
            }
        }
        let null_shape = Shape::null();
        let sk_occt = match basis {
            Some(f) => f.0.try_as_occt()?,
            None => null_shape.as_occt(),
        };
        let until_occt = match until {
            Some(s) => s.try_as_occt()?,
            None => null_shape.as_occt(),
        };
        let fuse_mode = i32::from(additive);
        let eff_length = length.unwrap_or(0.0);
        let eff_thru_all = thru_all || (length.is_none() && until.is_none());

        let raw_res = brep_algo::ffi::brep_feat_make_prism(
            base,
            prof_occt,
            sk_occt,
            &dir.to_array(),
            fuse_mode,
            false,
            eff_length,
            eff_thru_all,
            until_occt,
        )
        .map_err(|err| B123dError::sweep_failure(err.to_string()))?;

        let algo = AlgoResult::from_raw(raw_res);
        let mut out = unwrap_single_child_compound(Shape::from_raw_checked(algo.shape)?)?;
        out.with_meta_from(&self.0);
        Solid::try_from(out)
    }

    /// Add or subtract a local drafted prismatic feature (`BRepFeat_MakeDPrism`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn make_dprism_feat(
        &self,
        profile: &Face,
        basis: Option<&Face>,
        depth: Option<f64>,
        taper_deg: f64,
        up_to: Option<&Shape>,
        thru_all: bool,
        additive: bool,
    ) -> Result<Solid> {
        <Solid as Mixin3D>::dprism(
            self, basis, profile, depth, taper_deg, up_to, thru_all, additive,
        )
    }

    /// Estimate the maximum valid constant fillet radius for `edges` via binary
    /// search.
    #[inline]
    pub fn max_fillet_radius(
        &self,
        edges: &[Edge],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<f64> {
        <Solid as Mixin3D>::max_fillet(self, edges, tolerance, max_iterations)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_occt_sys::{brep_builder, geom};

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} to be within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn fillet_and_chamfer_convenience_wrappers() {
        let bx = Solid::make_box(10.0, 10.0, 10.0).unwrap();
        let edges = bx.edges().unwrap();

        let filleted = bx.fillet_edges(1.0, &edges[0..1]).unwrap();
        assert!(filleted.is_valid());
        assert_close(
            filleted.volume().unwrap(),
            1000.0 - 10.0 * (1.0 - std::f64::consts::FRAC_PI_4),
            1e-3,
        );

        let bounds = geom::edge_curve_bounds(edges[0].as_occt()).unwrap();
        let var_filleted = bx
            .fillet_variable_edges(
                &edges[0..1],
                &[&[(bounds[0], 0.5), (bounds[1], 1.5)]],
                FilletShape::Rational,
            )
            .unwrap();
        assert!(var_filleted.is_valid());
        assert!(var_filleted.volume().unwrap() < 1000.0);

        let ch = bx.chamfer_edges(1.0, &edges[0..1]).unwrap();
        assert_close(ch.volume().unwrap(), 995.0, 1e-3);

        let ch_asym = bx.chamfer_edges_asym(1.0, 2.0, &edges[0..1], &[]).unwrap();
        assert_close(ch_asym.volume().unwrap(), 990.0, 1e-3);

        let ch_ang = bx
            .chamfer_edges_angle(1.0, 45.0, &edges[0..1], &[])
            .unwrap();
        assert_close(ch_ang.volume().unwrap(), 995.0, 1e-3);

        let max_r = bx.max_fillet_radius(&edges[0..1], 0.1, 32).unwrap();
        assert!(max_r > 5.0 && max_r <= 10.1, "unexpected max_r = {max_r}");
    }

    #[test]
    fn draft_hollow_offset_and_feat_prisms() {
        let bx = Solid::make_box(10.0, 10.0, 10.0).unwrap();
        let faces = bx.faces().unwrap();

        let mut side_faces = Vec::new();
        let mut top_face = None;
        for f in faces {
            let props = topo_ds::shape_surface_props(f.as_occt()).unwrap();
            let z = props.center_of_mass[2];
            if (z - 5.0).abs() < 1e-3 {
                side_faces.push(f);
            } else if (z - 10.0).abs() < 1e-3 {
                top_face = Some(f);
            }
        }
        let top = top_face.expect("top face should exist");

        let drafted = bx.draft_faces(&side_faces, Plane::XY, 5.0).unwrap();
        assert!(drafted.is_valid());
        assert!(matches!(
            bx.draft_faces(std::slice::from_ref(&top), Plane::XY, 5.0),
            Err(B123dError::DraftAngle(_))
        ));

        let hollowed = bx
            .hollow_opening_faces(std::slice::from_ref(&top), -1.0)
            .unwrap();
        assert!(hollowed.is_valid());
        assert_close(hollowed.volume().unwrap(), 424.0, 1e-2);

        let offset = bx.offset_solid(&[], 1.0, Kind::Intersection).unwrap();
        assert!(offset.is_valid());
        assert_close(offset.volume().unwrap(), 1728.0, 1e-1);

        // Local boss extrusion on the top face (4x4 square at z=10, height 3 -> +48).
        let boss_pts = [
            3.0, 3.0, 10.0, //
            7.0, 3.0, 10.0, //
            7.0, 7.0, 10.0, //
            3.0, 7.0, 10.0, //
        ];
        let bw = brep_builder::make_polygon(&boss_pts, true).unwrap();
        let bf =
            Face::from_raw_checked(brep_builder::make_face_from_wire(&bw, true).unwrap()).unwrap();
        let bossed = bx
            .make_prism_feat(
                &bf,
                Some(&top),
                (0.0, 0.0, 1.0),
                Some(3.0),
                false,
                None,
                true,
            )
            .unwrap();
        assert!(bossed.is_valid());
        assert_close(bossed.volume().unwrap(), 1048.0, 1e-2);

        let dprismatic = bx
            .make_dprism_feat(&bf, Some(&top), Some(3.0), 0.0, None, false, true)
            .unwrap();
        assert!(dprismatic.is_valid());
        assert_close(dprismatic.volume().unwrap(), 1048.0, 1e-2);
    }
}
