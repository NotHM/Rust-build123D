//! Primitive and shell-based factory constructors for [`Solid`], backed by OCCT 8.0.2.
//!
//! Mirrors the `Solid.make_*` constructors from upstream
//! `build123d/topology/three_d.py`:
//!
//! - [`Solid::make_box`], [`Solid::make_box_on_plane`],
//!   [`Solid::make_box_centered`], and [`Solid::make_box_two_pts`]
//! - [`Solid::make_cylinder`] and [`Solid::make_cylinder_on_plane`]
//! - [`Solid::make_cone`] and [`Solid::make_cone_on_plane`]
//! - [`Solid::make_sphere`] and [`Solid::make_sphere_on_plane`]
//! - [`Solid::make_torus`] and [`Solid::make_torus_on_plane`]
//! - [`Solid::make_wedge`] and [`Solid::make_wedge_on_plane`]
//! - [`Solid::make_solid_from_shell`] and [`Solid::make_solid_from_shells`]
//! - [`Solid::make_ellipsoid`] and [`Solid::make_ellipsoid_on_plane`]

use std::f64::consts::TAU;

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::ShapeType;
use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{brep_builder, topo_ds};

use crate::types::{Shape, Shell, Solid};

use super::solid::shell_is_closed_manifold;

// ---------------------------------------------------------------------------
// Internal validation & placement helpers
// ---------------------------------------------------------------------------

#[inline]
fn ensure_positive(value: f64, name: &str) -> Result<f64> {
    if !value.is_finite() || value <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be finite and > 0, got {value}"
        )));
    }
    Ok(value)
}

#[inline]
fn ensure_non_negative(value: f64, name: &str) -> Result<f64> {
    if !value.is_finite() || value < 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be finite and >= 0, got {value}"
        )));
    }
    Ok(value)
}

#[inline]
fn ensure_finite_vec(v: Vector, name: &str) -> Result<Vector> {
    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "{name} must have finite coordinates"
        )));
    }
    Ok(v)
}

#[inline]
fn angle_deg_to_rad(angle_deg: f64, name: &str) -> Result<f64> {
    ensure_positive(angle_deg, name)?;
    if angle_deg > 360.0 + TOLERANCE {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be in (0, 360], got {angle_deg}"
        )));
    }
    Ok((angle_deg * DEG2RAD).min(TAU))
}

fn transform_to_plane(solid: Solid, plane: Plane) -> Result<Solid> {
    let mat = plane.location().to_trsf4x4().m;
    let raw = brep_builder::transform_shape(solid.0.try_as_occt()?, &mat, true)
        .map_err(B123dError::occt)?;
    let mut out = Solid::from_raw_checked(raw)?;
    out.0.with_meta_from(&solid.0);
    Ok(out)
}

fn ensure_positive_volume(solid: Solid) -> Result<Solid> {
    let props = topo_ds::shape_volume_props(solid.0.try_as_occt()?).map_err(B123dError::occt)?;
    if props.mass < 0.0 {
        let oriented =
            brep_builder::orient_closed_solid(solid.0.as_occt()).map_err(B123dError::occt)?;
        let mut fixed = Solid::from_raw_checked(oriented)?;
        fixed.0.with_meta_from(&solid.0);
        return Ok(fixed);
    }
    Ok(solid)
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

// ---------------------------------------------------------------------------
// Primitive & shell-based Solid constructors
// ---------------------------------------------------------------------------

impl Solid {
    /// Construct an axis-aligned box spanning `(0, 0, 0)` to `(dx, dy, dz)`.
    pub fn make_box(dx: f64, dy: f64, dz: f64) -> Result<Solid> {
        ensure_positive(dx, "make_box: dx")?;
        ensure_positive(dy, "make_box: dy")?;
        ensure_positive(dz, "make_box: dz")?;
        let raw = brep_builder::make_box(dx, dy, dz).map_err(B123dError::occt)?;
        Solid::from_raw_checked(raw)
    }

    /// Construct a box at the origin of `plane` extending along its positive
    /// local X, Y, and Z axes by `(dx, dy, dz)`.
    pub fn make_box_on_plane(dx: f64, dy: f64, dz: f64, plane: Plane) -> Result<Solid> {
        let bx = Self::make_box(dx, dy, dz)?;
        transform_to_plane(bx, plane)
    }

    /// Construct an axis-aligned box centered at the origin spanning
    /// `[-dx/2, dx/2] × [-dy/2, dy/2] × [-dz/2, dz/2]`.
    pub fn make_box_centered(dx: f64, dy: f64, dz: f64) -> Result<Solid> {
        ensure_positive(dx, "make_box_centered: dx")?;
        ensure_positive(dy, "make_box_centered: dy")?;
        ensure_positive(dz, "make_box_centered: dz")?;
        let hx = 0.5 * dx;
        let hy = 0.5 * dy;
        let hz = 0.5 * dz;
        Self::make_box_two_pts((-hx, -hy, -hz), (hx, hy, hz))
    }

    /// Construct an axis-aligned box spanned by opposite corners `p1` and `p2`.
    pub fn make_box_two_pts(p1: impl VectorLike, p2: impl VectorLike) -> Result<Solid> {
        let a = ensure_finite_vec(p1.to_vector(), "make_box_two_pts: p1")?;
        let b = ensure_finite_vec(p2.to_vector(), "make_box_two_pts: p2")?;
        if (b.x - a.x).abs() <= TOLERANCE
            || (b.y - a.y).abs() <= TOLERANCE
            || (b.z - a.z).abs() <= TOLERANCE
        {
            return Err(B123dError::invalid_geometry(
                "make_box_two_pts: opposite corners must differ along all three axes",
            ));
        }
        let raw = brep_builder::make_box_two_pts(&a.to_array(), &b.to_array())
            .map_err(B123dError::occt)?;
        Solid::from_raw_checked(raw)
    }

    /// Construct a full or partial cylinder centered on the Z axis from `z = 0`
    /// to `z = height` with sweep angle `angle_deg` in `(0, 360]`.
    pub fn make_cylinder(radius: f64, height: f64, angle_deg: f64) -> Result<Solid> {
        ensure_positive(radius, "make_cylinder: radius")?;
        ensure_positive(height, "make_cylinder: height")?;
        let angle_rad = angle_deg_to_rad(angle_deg, "make_cylinder: angle_deg")?;
        let raw =
            brep_builder::make_cylinder(radius, height, angle_rad).map_err(B123dError::occt)?;
        Solid::from_raw_checked(raw)
    }

    /// Construct a full or partial cylinder positioned on `plane` (base center
    /// at `plane.origin`, axis along `plane.z_dir`).
    pub fn make_cylinder_on_plane(
        radius: f64,
        height: f64,
        plane: Plane,
        angle_deg: f64,
    ) -> Result<Solid> {
        let cyl = Self::make_cylinder(radius, height, angle_deg)?;
        transform_to_plane(cyl, plane)
    }

    /// Construct a full or partial cone/frustum centered on the Z axis from
    /// `z = 0` (`base_radius`) to `z = height` (`top_radius`) with sweep angle
    /// `angle_deg` in `(0, 360]`.
    pub fn make_cone(
        base_radius: f64,
        top_radius: f64,
        height: f64,
        angle_deg: f64,
    ) -> Result<Solid> {
        ensure_non_negative(base_radius, "make_cone: base_radius")?;
        ensure_non_negative(top_radius, "make_cone: top_radius")?;
        if base_radius + top_radius <= TOLERANCE {
            return Err(B123dError::invalid_argument(
                "make_cone: base_radius and top_radius cannot both be zero",
            ));
        }
        ensure_positive(height, "make_cone: height")?;
        let angle_rad = angle_deg_to_rad(angle_deg, "make_cone: angle_deg")?;
        let raw = brep_builder::make_cone(base_radius, top_radius, height, angle_rad)
            .map_err(B123dError::occt)?;
        Solid::from_raw_checked(raw)
    }

    /// Construct a full or partial cone/frustum positioned on `plane`.
    pub fn make_cone_on_plane(
        base_radius: f64,
        top_radius: f64,
        height: f64,
        plane: Plane,
        angle_deg: f64,
    ) -> Result<Solid> {
        let cone = Self::make_cone(base_radius, top_radius, height, angle_deg)?;
        transform_to_plane(cone, plane)
    }

    /// Construct a full or partial sphere centered at the origin with sweep
    /// angle `angle_deg` in `(0, 360]`.
    pub fn make_sphere(radius: f64, angle_deg: f64) -> Result<Solid> {
        ensure_positive(radius, "make_sphere: radius")?;
        let angle_rad = angle_deg_to_rad(angle_deg, "make_sphere: angle_deg")?;
        let raw = brep_builder::make_sphere(radius, angle_rad).map_err(B123dError::occt)?;
        Solid::from_raw_checked(raw)
    }

    /// Construct a full or partial sphere centered at `plane.origin` oriented
    /// with `plane`.
    pub fn make_sphere_on_plane(radius: f64, plane: Plane, angle_deg: f64) -> Result<Solid> {
        let sphere = Self::make_sphere(radius, angle_deg)?;
        transform_to_plane(sphere, plane)
    }

    /// Construct a full or partial torus centered at the origin in the XY plane
    /// around the Z axis with sweep angle `angle_deg` in `(0, 360]`.
    pub fn make_torus(major_radius: f64, minor_radius: f64, angle_deg: f64) -> Result<Solid> {
        ensure_positive(major_radius, "make_torus: major_radius")?;
        ensure_positive(minor_radius, "make_torus: minor_radius")?;
        let angle_rad = angle_deg_to_rad(angle_deg, "make_torus: angle_deg")?;
        let raw = brep_builder::make_torus(major_radius, minor_radius, angle_rad)
            .map_err(B123dError::occt)?;
        Solid::from_raw_checked(raw)
    }

    /// Construct a full or partial torus positioned on `plane`.
    pub fn make_torus_on_plane(
        major_radius: f64,
        minor_radius: f64,
        plane: Plane,
        angle_deg: f64,
    ) -> Result<Solid> {
        let torus = Self::make_torus(major_radius, minor_radius, angle_deg)?;
        transform_to_plane(torus, plane)
    }

    /// Construct a right angular wedge with base `dx × dy × dz` and top X length
    /// `ltx` (`0 <= ltx`).
    pub fn make_wedge(dx: f64, dy: f64, dz: f64, ltx: f64) -> Result<Solid> {
        ensure_positive(dx, "make_wedge: dx")?;
        ensure_positive(dy, "make_wedge: dy")?;
        ensure_positive(dz, "make_wedge: dz")?;
        ensure_non_negative(ltx, "make_wedge: ltx")?;
        let raw = brep_builder::make_wedge(dx, dy, dz, ltx).map_err(B123dError::occt)?;
        Solid::from_raw_checked(raw)
    }

    /// Construct a right angular wedge positioned on `plane`.
    pub fn make_wedge_on_plane(dx: f64, dy: f64, dz: f64, ltx: f64, plane: Plane) -> Result<Solid> {
        let wedge = Self::make_wedge(dx, dy, dz, ltx)?;
        transform_to_plane(wedge, plane)
    }

    /// Construct an axis-aligned solid ellipsoid centered at the origin with
    /// semi-axes `(rx, ry, rz)`.
    ///
    /// When `rx == ry == rz`, returns an exact analytic sphere via
    /// [`Self::make_sphere`]; otherwise applies a general affine scale
    /// (`BRepBuilderAPI_GTransform`) to a unit sphere.
    pub fn make_ellipsoid(rx: f64, ry: f64, rz: f64) -> Result<Solid> {
        ensure_positive(rx, "make_ellipsoid: rx")?;
        ensure_positive(ry, "make_ellipsoid: ry")?;
        ensure_positive(rz, "make_ellipsoid: rz")?;

        if (rx - ry).abs() <= TOLERANCE && (ry - rz).abs() <= TOLERANCE {
            return Self::make_sphere(rx, 360.0);
        }

        let unit = Self::make_sphere(1.0, 360.0)?;
        let mat = [
            rx, 0.0, 0.0, 0.0, //
            0.0, ry, 0.0, 0.0, //
            0.0, 0.0, rz, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ];
        let raw = brep_builder::gtransform_shape(unit.0.as_occt(), &mat, true)
            .map_err(B123dError::occt)?;
        let shape = unwrap_single_child_compound(Shape::from_raw_checked(raw)?)?;
        ensure_positive_volume(Solid::try_from(shape)?)
    }

    /// Construct a solid ellipsoid centered at `plane.origin` with semi-axes
    /// `(rx, ry, rz)` aligned to `plane`'s local axes.
    pub fn make_ellipsoid_on_plane(rx: f64, ry: f64, rz: f64, plane: Plane) -> Result<Solid> {
        let ellipsoid = Self::make_ellipsoid(rx, ry, rz)?;
        transform_to_plane(ellipsoid, plane)
    }

    /// Construct a [`Solid`] enclosed by a single closed manifold [`Shell`].
    ///
    /// Returns [`B123dError::InvalidGeometry`] if `shell` is open or non-manifold.
    pub fn make_solid_from_shell(shell: &Shell) -> Result<Solid> {
        let occt = shell.0.try_as_occt()?;
        if !shell_is_closed_manifold(&shell.0)? {
            return Err(B123dError::invalid_geometry(
                "make_solid_from_shell: shell is not closed and manifold",
            ));
        }
        let raw = brep_builder::make_solid_from_shell(occt).map_err(B123dError::occt)?;
        ensure_positive_volume(Solid::from_raw_checked(raw)?)
    }

    /// Construct a [`Solid`] from one or more [`Shell`]s (e.g., an outer shell
    /// paired with one or more inner cavity shells).
    pub fn make_solid_from_shells(shells: &[Shell]) -> Result<Solid> {
        if shells.is_empty() {
            return Err(B123dError::invalid_argument(
                "make_solid_from_shells: at least one shell is required",
            ));
        }
        let mut comp = Shape::empty_compound();
        for shell in shells {
            let occt = shell.0.try_as_occt()?;
            if !shell_is_closed_manifold(&shell.0)? {
                return Err(B123dError::invalid_geometry(
                    "make_solid_from_shells: every input shell must be closed and manifold",
                ));
            }
            topo_ds::compound_add(comp.as_occt_mut(), occt).map_err(B123dError::occt)?;
        }
        let raw = brep_builder::make_solid_from_shells(comp.as_occt()).map_err(B123dError::occt)?;
        ensure_positive_volume(Solid::from_raw_checked(raw)?)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::three_d::Mixin3D;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} to be within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn box_factories_volume_and_com() {
        let bx = Solid::make_box(10.0, 20.0, 30.0).unwrap();
        assert!(bx.is_valid());
        assert_close(bx.volume().unwrap(), 6000.0, 1e-6);
        let com = bx.center_of_mass().unwrap();
        assert_close(com.x, 5.0, 1e-6);
        assert_close(com.y, 10.0, 1e-6);
        assert_close(com.z, 15.0, 1e-6);

        let centered = Solid::make_box_centered(10.0, 20.0, 30.0).unwrap();
        assert!(centered.is_valid());
        assert_close(centered.volume().unwrap(), 6000.0, 1e-6);
        let c_com = centered.center_of_mass().unwrap();
        assert_close(c_com.x, 0.0, 1e-6);
        assert_close(c_com.y, 0.0, 1e-6);
        assert_close(c_com.z, 0.0, 1e-6);

        let two_pts = Solid::make_box_two_pts((1.0, 2.0, 3.0), (5.0, 8.0, 11.0)).unwrap();
        assert!(two_pts.is_valid());
        assert_close(two_pts.volume().unwrap(), 4.0 * 6.0 * 8.0, 1e-6);
        let t_com = two_pts.center_of_mass().unwrap();
        assert_close(t_com.x, 3.0, 1e-6);
        assert_close(t_com.y, 5.0, 1e-6);
        assert_close(t_com.z, 7.0, 1e-6);

        assert!(Solid::make_box(0.0, 1.0, 1.0).is_err());
        assert!(Solid::make_box_two_pts((0.0, 0.0, 0.0), (0.0, 5.0, 5.0)).is_err());

        let plane = Plane::from_normal(Vector::new(10.0, 0.0, 0.0), Vector::Z).unwrap();
        let on_plane = Solid::make_box_on_plane(2.0, 4.0, 6.0, plane).unwrap();
        assert_close(on_plane.volume().unwrap(), 48.0, 1e-6);
        assert_close(on_plane.center_of_mass().unwrap().x, 11.0, 1e-6);
    }

    #[test]
    fn cylinder_cone_sphere_torus_factories() {
        let cyl = Solid::make_cylinder(3.0, 10.0, 360.0).unwrap();
        assert!(cyl.is_valid());
        assert_close(cyl.volume().unwrap(), PI * 9.0 * 10.0, 1e-3);
        let cyl_com = cyl.center_of_mass().unwrap();
        assert_close(cyl_com.x, 0.0, 1e-5);
        assert_close(cyl_com.y, 0.0, 1e-5);
        assert_close(cyl_com.z, 5.0, 1e-5);

        let half_cyl = Solid::make_cylinder(3.0, 10.0, 180.0).unwrap();
        assert_close(half_cyl.volume().unwrap(), 0.5 * PI * 9.0 * 10.0, 1e-3);

        // Frustum volume: (pi * h / 3) * (r1^2 + r1*r2 + r2^2)
        let cone = Solid::make_cone(4.0, 2.0, 6.0, 360.0).unwrap();
        assert!(cone.is_valid());
        let expected_cone = (PI * 6.0 / 3.0) * (16.0 + 8.0 + 4.0);
        assert_close(cone.volume().unwrap(), expected_cone, 1e-3);
        // Frustum CoM along Z: h * (r1^2 + 2*r1*r2 + 3*r2^2) / (4 * (r1^2 + r1*r2 + r2^2))
        let expected_cone_z = 6.0 * (16.0 + 16.0 + 12.0) / (4.0 * (16.0 + 8.0 + 4.0));
        assert_close(cone.center_of_mass().unwrap().z, expected_cone_z, 1e-4);

        let sphere = Solid::make_sphere(5.0, 360.0).unwrap();
        assert!(sphere.is_valid());
        assert_close(sphere.volume().unwrap(), (4.0 / 3.0) * PI * 125.0, 1e-2);
        let s_com = sphere.center_of_mass().unwrap();
        assert_close(s_com.length(), 0.0, 1e-5);

        let torus = Solid::make_torus(10.0, 2.0, 360.0).unwrap();
        assert!(torus.is_valid());
        assert_close(torus.volume().unwrap(), 2.0 * PI * PI * 10.0 * 4.0, 1e-1);
        assert_close(torus.center_of_mass().unwrap().length(), 0.0, 1e-5);
    }

    #[test]
    fn wedge_and_ellipsoid_factories() {
        // Right angular wedge: trapezoid area in XZ = 0.5 * (dx + ltx) * dz, times dy.
        let wedge = Solid::make_wedge(10.0, 4.0, 6.0, 4.0).unwrap();
        assert!(wedge.is_valid());
        assert_close(
            wedge.volume().unwrap(),
            0.5 * (10.0 + 4.0) * 6.0 * 4.0,
            1e-4,
        );

        // Ellipsoid volume: (4/3) * pi * rx * ry * rz, CoM at origin.
        // OCCT BRepBuilderAPI_GTransform NURBS conversion differs by ~0.044% (~0.11).
        let ell = Solid::make_ellipsoid(3.0, 4.0, 5.0).unwrap();
        assert!(ell.is_valid());
        assert_close(ell.volume().unwrap(), (4.0 / 3.0) * PI * 60.0, 0.2);
        let e_com = ell.center_of_mass().unwrap();
        assert_close(e_com.x, 0.0, 1e-3);
        assert_close(e_com.y, 0.0, 1e-3);
        assert_close(e_com.z, 0.0, 1e-3);

        // Equal semi-axes produce an exact sphere.
        let round = Solid::make_ellipsoid(3.0, 3.0, 3.0).unwrap();
        assert_close(round.volume().unwrap(), (4.0 / 3.0) * PI * 27.0, 1e-2);
    }

    #[test]
    fn make_solid_from_shell_and_shells() {
        let bx = Solid::make_box(10.0, 10.0, 10.0).unwrap();
        let shells = bx.all_shells().unwrap();
        assert_eq!(shells.len(), 1);
        let rebuilt = Solid::make_solid_from_shell(&shells[0]).unwrap();
        assert!(rebuilt.is_valid());
        assert_close(rebuilt.volume().unwrap(), 1000.0, 1e-5);

        // Open shell (box missing one face) must be rejected.
        let faces = bx.faces().unwrap();
        let mut open_comp = Shape::empty_compound();
        for f in faces.iter().take(5) {
            topo_ds::compound_add(open_comp.as_occt_mut(), f.as_occt()).unwrap();
        }
        let sewed = brep_builder::sew_shapes(open_comp.as_occt(), 1e-6).unwrap();
        let open_shell = Shell::from_raw_checked(sewed).unwrap();
        assert!(Solid::make_solid_from_shell(&open_shell).is_err());

        // Hollow box has two shells (outer + inner void).
        let hollow = bx.hollow(&[], -1.0).unwrap();
        let h_shells = hollow.all_shells().unwrap();
        assert_eq!(h_shells.len(), 2);
        let rebuilt_hollow = Solid::make_solid_from_shells(&h_shells).unwrap();
        assert!(rebuilt_hollow.is_valid());
        assert_close(rebuilt_hollow.volume().unwrap(), 1000.0 - 512.0, 1e-1);
    }
}
