//! Core [`Solid`] inspection, repair, mass, shell, and generative construction
//! methods beyond [`Mixin3D`].
//!
//! Ports the non-factory, non-fillet/offset instance and class methods of
//! upstream `build123d.topology.three_d.Solid` without duplicating
//! `impl Mixin3D for Solid` (defined in [`super::mixin_3d`]).

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Keep, ShapeType, Unit};
use b123d_core::geometry::{Axis, Plane, Vector, VectorLike};
use b123d_core::materials::FinishedMaterial;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{brep_builder, fillet_offset, geom, topo_ds};

use crate::types::{Compound, Face, Shape, ShapeList, Shell, Solid};

use super::{LoftOptions, Mixin3D, SweepOptions};

/// Degenerate edge length threshold matching OCCT zero-length pole edges.
const DEGENERATE_EDGE_EPS: f64 = 1.0e-12;

// ---------------------------------------------------------------------------
// Internal topology helpers
// ---------------------------------------------------------------------------

fn explore_subshapes_typed<T>(
    shape: &Shape,
    target: ShapeType,
    convert: fn(Shape) -> Result<T>,
) -> Result<ShapeList<T>> {
    if shape.is_null() {
        return Ok(ShapeList::new());
    }
    let comp = topo_ds::shape_explore(
        shape.as_occt(),
        target.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let count = topo_ds::compound_nb_children(&comp);
    let mut out = ShapeList::with_capacity(count);
    for idx in 0..count {
        let raw = topo_ds::compound_get_child(&comp, idx).map_err(B123dError::occt)?;
        let mut child = Shape::from_raw_checked(raw)?;
        child.set_extracted_from(shape);
        out.push(convert(child)?);
    }
    Ok(out)
}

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

/// Returns `true` if `shell` is a closed, 2-manifold shell in which every
/// non-degenerate edge is either a seam edge on its face or shared by exactly
/// two distinct faces.
///
/// Shared by [`Solid::is_manifold`] and `solid_factories`.
pub(crate) fn shell_is_closed_manifold(shell: &Shape) -> Result<bool> {
    if shell.is_null() {
        return Ok(false);
    }
    let faces = explore_subshapes_typed(shell, ShapeType::Face, Face::try_from)?;
    if faces.is_empty() {
        return Ok(false);
    }

    // Map unique edges (by IsSame) to their incidence count across faces.
    let mut edge_counts: Vec<(Shape, usize)> = Vec::new();

    for face in faces.iter() {
        let edges = explore_subshapes_typed(face.as_ref(), ShapeType::Edge, Shape::try_from_id)?;
        for edge in edges {
            let len = geom::edge_length(edge.as_occt()).unwrap_or(0.0);
            if len <= DEGENERATE_EDGE_EPS {
                continue;
            }
            let contrib = if fillet_offset::ffi::shape_analysis_edge_is_seam(
                edge.as_occt(),
                face.as_occt(),
            ) {
                2
            } else {
                1
            };
            if let Some((_, count)) = edge_counts.iter_mut().find(|(e, _)| e.is_same(&edge)) {
                *count += contrib;
            } else {
                edge_counts.push((edge, contrib));
            }
        }
    }

    Ok(!edge_counts.is_empty() && edge_counts.iter().all(|(_, count)| *count == 2))
}

trait TryFromId: Sized {
    fn try_from_id(shape: Shape) -> Result<Self>;
}

impl TryFromId for Shape {
    #[inline]
    fn try_from_id(shape: Shape) -> Result<Self> {
        Ok(shape)
    }
}

fn shell_bbox_volume(shell: &Shell) -> Result<f64> {
    let bb = topo_ds::shape_bounding_box(shell.0.as_occt(), true, 0.0).map_err(B123dError::occt)?;
    if bb.is_void {
        return Ok(0.0);
    }
    let dx = (bb.xmax - bb.xmin).max(0.0);
    let dy = (bb.ymax - bb.ymin).max(0.0);
    let dz = (bb.zmax - bb.zmin).max(0.0);
    Ok(dx * dy * dz)
}

fn face_normal_at_center(face: &Face) -> Result<Vector> {
    let surf = geom::face_geom_surface(face.0.try_as_occt()?).map_err(B123dError::occt)?;
    let bounds = geom::geom_surface_bounds(&surf).map_err(B123dError::occt)?;
    let props = topo_ds::shape_surface_props(face.0.as_occt()).map_err(B123dError::occt)?;
    let proj = geom::geom_project_point_on_surface(&surf, props.center_of_mass)
        .map_err(B123dError::occt)?;
    let (u, v) = if proj.found {
        (proj.u, proj.v)
    } else {
        (0.5 * (bounds[0] + bounds[1]), 0.5 * (bounds[2] + bounds[3]))
    };
    let n = geom::geom_surface_normal(&surf, u, v).map_err(B123dError::occt)?;
    Vector::from(n).try_normalized()
}

// ---------------------------------------------------------------------------
// Solid core methods
// ---------------------------------------------------------------------------

impl Solid {
    /// Return all unique [`Shell`]s composing this solid (outer shell and any
    /// internal cavity shells).
    pub fn all_shells(&self) -> Result<ShapeList<Shell>> {
        explore_subshapes_typed(&self.0, ShapeType::Shell, Shell::try_from)
    }

    /// Return the outermost enclosing [`Shell`] of this solid.
    ///
    /// When a solid has internal voids, selects the shell with the largest
    /// optimal bounding-box volume (breaking ties by surface area).
    pub fn outer_shell(&self) -> Result<Shell> {
        let shells = self.all_shells()?;
        if shells.is_empty() {
            return Err(B123dError::invalid_geometry("solid has no bounding shells"));
        }
        if shells.len() == 1 {
            return Ok(shells.into_iter().next().unwrap());
        }

        let mut best_idx = 0;
        let mut best_vol = shell_bbox_volume(&shells[0])?;
        let mut best_area = topo_ds::shape_surface_props(shells[0].0.as_occt())
            .map_err(B123dError::occt)?
            .mass;

        for (idx, shell) in shells.iter().enumerate().skip(1) {
            let vol = shell_bbox_volume(shell)?;
            let area = topo_ds::shape_surface_props(shell.0.as_occt())
                .map_err(B123dError::occt)?
                .mass;
            if vol > best_vol + TOLERANCE
                || ((vol - best_vol).abs() <= TOLERANCE && area > best_area)
            {
                best_idx = idx;
                best_vol = vol;
                best_area = area;
            }
        }

        Ok(shells[best_idx].clone())
    }

    /// Return all internal cavity [`Shell`]s (every shell except [`Self::outer_shell`]).
    pub fn inner_shells(&self) -> Result<ShapeList<Shell>> {
        let shells = self.all_shells()?;
        if shells.len() <= 1 {
            return Ok(ShapeList::new());
        }
        let outer = self.outer_shell()?;
        let inner: ShapeList<Shell> = shells
            .into_iter()
            .filter(|s| !s.0.is_same(&outer.0))
            .collect();
        Ok(inner)
    }

    /// Returns `true` if this solid is non-null, non-empty, has at least one
    /// shell, and every shell is closed and 2-manifold.
    pub fn is_manifold(&self) -> Result<bool> {
        if self.0.is_null() || self.0.is_empty() {
            return Ok(false);
        }
        let shells = self.all_shells()?;
        if shells.is_empty() {
            return Ok(false);
        }
        for shell in shells.iter() {
            if !shell_is_closed_manifold(&shell.0)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Returns `true` if `BRepCheck_Analyzer` reports this solid valid.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.0.is_valid()
    }

    /// Attempt to repair topological or geometric defects via `ShapeFix_Shape`.
    pub fn fix(&self) -> Result<Solid> {
        let fixed = self.0.fix()?;
        Solid::try_from(unwrap_single_child_compound(fixed)?)
    }

    /// Unify contiguous same-domain edges and faces via
    /// `ShapeUpgrade_UnifySameDomain` (respects `SkipClean`).
    pub fn clean(&self) -> Result<Solid> {
        let cleaned = self.0.clean()?;
        Solid::try_from(unwrap_single_child_compound(cleaned)?)
    }

    /// Return a copy oriented so enclosed matter lies inside via
    /// `BRepLib::OrientClosedSolid`.
    pub fn orient_closed(&self) -> Result<Solid> {
        let oriented =
            brep_builder::orient_closed_solid(self.0.try_as_occt()?).map_err(B123dError::occt)?;
        let mut out = Solid::from_raw_checked(oriented)?;
        out.0.with_meta_from(&self.0);
        Ok(out)
    }

    /// Compute the physical mass of this solid for the given `material`,
    /// assuming the model geometry is expressed in `length_unit` and returning
    /// the mass in `mass_unit`.
    pub fn mass_with_material(
        &self,
        material: &FinishedMaterial,
        length_unit: Unit,
        mass_unit: Unit,
    ) -> Result<f64> {
        let meters_per_len = length_unit.to_meters_scale().ok_or_else(|| {
            B123dError::invalid_argument(format!(
                "expected a length unit for mass_with_material, got {length_unit:?}"
            ))
        })?;
        let kg_per_mass = mass_unit.to_kilograms_scale().ok_or_else(|| {
            B123dError::invalid_argument(format!(
                "expected a mass unit for mass_with_material, got {mass_unit:?}"
            ))
        })?;
        let volume = self.volume()?;
        material.mass_for_volume(volume, meters_per_len, kg_per_mass)
    }

    /// Extrude a [`Face`] linearly along `direction` into a [`Solid`].
    #[inline]
    pub fn extrude_from_face(face: &Face, direction: impl VectorLike) -> Result<Solid> {
        <Solid as Mixin3D>::extrude(face, direction)
    }

    /// Revolve a [`Face`] around `axis` by `angle_deg` degrees into a [`Solid`].
    #[inline]
    pub fn revolve_from_face(face: &Face, angle_deg: f64, axis: Axis) -> Result<Solid> {
        <Solid as Mixin3D>::revolve(face, angle_deg, axis)
    }

    /// Loft a [`Solid`] through cross-section profiles (`Wire`, `Edge`, `Vertex`,
    /// or single-wire `Face`).
    #[inline]
    pub fn loft_sections<S: AsRef<Shape>>(sections: &[S], ruled: bool) -> Result<Solid> {
        <Solid as Mixin3D>::loft(sections, &LoftOptions::new(ruled))
    }

    /// Sweep a cross-section profile (`Face`, `Wire`, or `Edge`) along `path`
    /// (`Wire` or `Edge`) into a [`Solid`].
    #[inline]
    pub fn sweep_along<S: AsRef<Shape>, P: AsRef<Shape>>(
        section: &S,
        path: &P,
        options: &SweepOptions,
    ) -> Result<Solid> {
        <Solid as Mixin3D>::sweep(section, path, options)
    }

    /// Thicken a [`Face`] or open [`Shell`] by `depth` along its surface normals
    /// into a [`Solid`].
    ///
    /// For a [`Face`], supplying `normal_override` flips the sign of `depth`
    /// when the face normal opposes `normal_override`.
    pub fn thicken_surface(
        surface: &Shape,
        depth: f64,
        normal_override: Option<Vector>,
    ) -> Result<Solid> {
        if !depth.is_finite() || depth.abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "thicken_surface depth must be finite and non-zero, got {depth}"
            )));
        }
        let shape_type = surface.shape_type();
        if !matches!(shape_type, ShapeType::Face | ShapeType::Shell) {
            return Err(B123dError::topology_mismatch(
                "Face or Shell",
                shape_type.to_string(),
            ));
        }

        let mut adjusted_depth = depth;
        if shape_type == ShapeType::Face {
            if let Some(override_dir) = normal_override {
                let target_dir = override_dir.try_normalized()?;
                let face = Face::try_from(surface.clone())?;
                let normal = face_normal_at_center(&face)?;
                if normal.dot(target_dir) < 0.0 {
                    adjusted_depth = -depth;
                }
            }
        }

        let raw_res =
            fillet_offset::ffi::make_thick_solid_by_simple(surface.try_as_occt()?, adjusted_depth)
                .map_err(|err| B123dError::offset_failure(err.to_string()))?;
        let algo = b123d_occt_sys::brep_algo::AlgoResult::from_raw(raw_res);
        let thickened = unwrap_single_child_compound(Shape::from_raw_checked(algo.shape)?)
            .map_err(|err| B123dError::offset_failure(err.to_string()))?;

        if thickened.shape_type() != ShapeType::Solid {
            return Err(B123dError::offset_failure(format!(
                "thicken_surface expected a Solid result, got {}",
                thickened.shape_type()
            )));
        }

        let mut solid = Solid::try_from(thickened)?;
        if solid.volume()? < 0.0 {
            solid = solid.orient_closed()?;
        }
        Ok(solid)
    }

    /// Split this solid across `plane` and return the solids selected by `keep`.
    #[inline]
    pub fn split_solid(&self, plane: Plane, keep: Keep) -> Result<ShapeList<Solid>> {
        <Solid as Mixin3D>::split_by_plane(self, plane, keep)
    }

    /// Wrap this solid inside a single-child [`Compound`], preserving metadata.
    pub fn to_compound(&self) -> Result<Compound> {
        let mut comp = Compound::empty();
        topo_ds::compound_add(comp.0.as_occt_mut(), self.0.try_as_occt()?)
            .map_err(B123dError::occt)?;
        comp.0.with_meta_from(&self.0);
        Ok(comp)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::materials::resolve_material;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} to be within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn shells_manifold_validity_and_orient() {
        let bx = Solid::make_box(10.0, 10.0, 10.0).unwrap();
        assert!(bx.is_valid());
        assert!(bx.is_manifold().unwrap());
        assert_eq!(bx.all_shells().unwrap().len(), 1);
        assert!(bx.inner_shells().unwrap().is_empty());

        let outer = bx.outer_shell().unwrap();
        assert!(outer.0.is_same(&bx.all_shells().unwrap()[0].0));

        // Hollow box has 1 outer shell and 1 inner shell.
        let hollow = bx.hollow(&[], -1.0).unwrap();
        assert!(hollow.is_manifold().unwrap());
        assert_eq!(hollow.all_shells().unwrap().len(), 2);
        let h_outer = hollow.outer_shell().unwrap();
        let h_inner = hollow.inner_shells().unwrap();
        assert_eq!(h_inner.len(), 1);
        assert!(!h_outer.0.is_same(&h_inner[0].0));

        let oriented = bx.orient_closed().unwrap();
        assert!(oriented.is_valid());
        assert_close(oriented.volume().unwrap(), 1000.0, 1e-5);

        let fixed = bx.fix().unwrap();
        assert!(fixed.is_valid());
        let cleaned = bx.clean().unwrap();
        assert!(cleaned.is_valid());
        assert_close(cleaned.volume().unwrap(), 1000.0, 1e-5);
    }

    #[test]
    fn mass_with_material_and_to_compound() {
        // 10 x 10 x 10 mm cube = 1000 mm^3 = 1 cm^3.
        let bx = Solid::make_box(10.0, 10.0, 10.0).unwrap();
        let steel = resolve_material("steel").unwrap();
        let mass_g = bx.mass_with_material(&steel, Unit::Mm, Unit::G).unwrap();
        let expected_g = steel.density() * 1e-6 * 1000.0;
        assert_close(mass_g, expected_g, 1e-3);

        let mass_kg = bx.mass_with_material(&steel, Unit::Mm, Unit::Kg).unwrap();
        assert_close(mass_kg, expected_g / 1000.0, 1e-6);

        // Unit mismatch must fail cleanly.
        assert!(bx.mass_with_material(&steel, Unit::G, Unit::Kg).is_err());
        assert!(bx.mass_with_material(&steel, Unit::Mm, Unit::Mm).is_err());

        let mut labeled = bx;
        labeled.0.label = "cube".into();
        let comp = labeled.to_compound().unwrap();
        assert_eq!(comp.0.label, "cube");
        assert_eq!(topo_ds::compound_nb_children(comp.0.as_occt()), 1);
    }

    #[test]
    fn generative_wrappers_split_and_thicken() {
        let pts = [
            0.0, 0.0, 0.0, //
            4.0, 0.0, 0.0, //
            4.0, 4.0, 0.0, //
            0.0, 4.0, 0.0, //
        ];
        let wire_raw = brep_builder::make_polygon(&pts, true).unwrap();
        let face =
            Face::from_raw_checked(brep_builder::make_face_from_wire(&wire_raw, true).unwrap())
                .unwrap();

        let ext = Solid::extrude_from_face(&face, (0.0, 0.0, 5.0)).unwrap();
        assert_close(ext.volume().unwrap(), 80.0, 1e-3);

        let top_pts = [
            0.0, 0.0, 5.0, //
            4.0, 0.0, 5.0, //
            4.0, 4.0, 5.0, //
            0.0, 4.0, 5.0, //
        ];
        let w1 = b123d_occt_sys::brep_builder::make_polygon(&pts, true).unwrap();
        let w2 = b123d_occt_sys::brep_builder::make_polygon(&top_pts, true).unwrap();
        let s1 = Shape::from_raw_checked(w1).unwrap();
        let s2 = Shape::from_raw_checked(w2).unwrap();
        let lofted = Solid::loft_sections(&[s1.clone(), s2], true).unwrap();
        assert_close(lofted.volume().unwrap(), 80.0, 1e-3);

        let spine = Shape::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[0.0, 0.0, 5.0]).unwrap(),
        )
        .unwrap();
        let swept = Solid::sweep_along(&s1, &spine, &SweepOptions::new()).unwrap();
        assert_close(swept.volume().unwrap(), 80.0, 1e-3);

        let rect_xz = [
            2.0, 0.0, 0.0, //
            4.0, 0.0, 0.0, //
            4.0, 0.0, 2.0, //
            2.0, 0.0, 2.0, //
        ];
        let rw = brep_builder::make_polygon(&rect_xz, true).unwrap();
        let rf =
            Face::from_raw_checked(brep_builder::make_face_from_wire(&rw, true).unwrap()).unwrap();
        let rev = Solid::revolve_from_face(&rf, 360.0, Axis::Z).unwrap();
        assert_close(rev.volume().unwrap(), 24.0 * std::f64::consts::PI, 1e-2);

        let mid = Plane::from_normal(Vector::new(0.0, 0.0, 2.5), Vector::Z).unwrap();
        let top = ext.split_solid(mid, Keep::Top).unwrap();
        assert_eq!(top.len(), 1);
        assert_close(top[0].volume().unwrap(), 40.0, 1e-3);

        let thickened = Solid::thicken_surface(&face.0, 2.0, Some(Vector::Z)).unwrap();
        assert!(thickened.is_valid());
        assert_close(thickened.volume().unwrap(), 32.0, 1e-2);
    }
}
