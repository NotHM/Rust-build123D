//! Spatial, topological, mass-property, distance, and tolerance queries on
//! [`Shape`].
//!
//! Validation, repair, cleaning, compound packing, and raw sub-shape
//! extraction (`is_valid`, `fix`, `clean`, `extract_subshapes`,
//! `unpack_compound`, `unwrap_compound`) live in [`super`]. Boolean and
//! intersection operations live in [`super::booleans`].

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{CenterOf, ShapeType};
use b123d_core::geometry::{BoundBox, OrientedBoundBox, ShapeBBoxProvider, Vector, VectorLike};
use b123d_core::materials::FinishedMaterial;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::fillet_offset;
use b123d_occt_sys::geom;
use b123d_occt_sys::hlr_extrema;
use b123d_occt_sys::topo_ds;

use crate::composite::{
    direct_occt_children, explore_typed, shape_area, shape_bounding_box, shape_dim,
    shape_is_manifold, shape_volume,
};
use crate::types::{Compound, Edge, Face, Shape, ShapeList, Shell, Solid, Vertex, Wire};

use super::ShapeInput;

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn validate_bbox_tolerance(tolerance: Option<f64>) -> Result<Option<f64>> {
    match tolerance {
        None => Ok(None),
        Some(tol) if tol.is_finite() && tol >= 0.0 => Ok(Some(tol)),
        Some(tol) => Err(B123dError::invalid_argument(format!(
            "bounding box tolerance must be finite and non-negative, got {tol}"
        ))),
    }
}

fn expect_single<T>(mut list: ShapeList<T>, expected: &'static str, plural: &str) -> Result<T> {
    if list.len() == 1 {
        Ok(list.remove(0))
    } else {
        Err(B123dError::topology_mismatch(
            expected,
            format!("{} {plural}", list.len()),
        ))
    }
}

fn row_major_3x3(m: [f64; 9]) -> [[f64; 3]; 3] {
    [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]]
}

fn collect_compounds_postorder(shape: &Shape, out: &mut Vec<Compound>) {
    if shape.is_empty() || shape.shape_type() != ShapeType::Compound {
        return;
    }
    for child in direct_occt_children(shape) {
        if child.shape_type() == ShapeType::Compound {
            collect_compounds_postorder(&child, out);
        }
    }
    out.push(Compound(shape.clone()));
}

fn collect_sample_points(shape: &Shape) -> Result<Vec<Vector>> {
    let mut points = Vec::new();

    for v in explore_typed::<Vertex>(shape, ShapeType::Vertex) {
        if let Ok(pt) = topo_ds::vertex_point(v.as_occt()) {
            points.push(Vector::from(pt));
        }
    }

    let faces = explore_typed::<Face>(shape, ShapeType::Face);
    if !faces.is_empty() {
        if let Ok(tri) = hlr_extrema::ffi::shape_extract_triangulation(
            shape.as_occt(),
            0.05,
            true,
            0.5,
            true,
            false,
        ) {
            let (chunks, _) = tri.nodes.as_chunks::<3>();
            points.reserve(chunks.len());
            for chunk in chunks {
                points.push(Vector::new(chunk[0], chunk[1], chunk[2]));
            }
        }
    }

    // Sample edges uniformly as well so 1D curves (arcs, circles, splines) and
    // any unmeshed curved boundaries yield tight oriented boxes.
    let edges = explore_typed::<Edge>(shape, ShapeType::Edge);
    if !edges.is_empty() && (faces.is_empty() || points.len() <= 8) {
        for edge in edges {
            if let Ok(curve) = geom::edge_geom_curve(edge.as_occt()) {
                if let Ok(params) = geom::geom_uniform_abscissa(&curve, 17) {
                    for u in params {
                        if let Ok(pt) = geom::geom_curve_value(&curve, u) {
                            points.push(Vector::from(pt));
                        }
                    }
                }
            }
        }
    }

    Ok(points)
}

fn extrema_between_shapes(s1: &Shape, s2: &Shape) -> Result<(f64, Vector, Vector)> {
    if s1.is_empty() || s2.is_empty() {
        return Err(B123dError::NullShape);
    }
    let res = hlr_extrema::ffi::extrema_dist_shape_shape(s1.as_occt(), s2.as_occt(), 0.0, true)
        .map_err(B123dError::occt)?;
    let first = res.solutions.first().ok_or_else(|| {
        B123dError::invalid_geometry("BRepExtrema_DistShapeShape returned no closest-point pair")
    })?;
    Ok((
        res.distance,
        Vector::from(first.point1),
        Vector::from(first.point2),
    ))
}

fn shape_mass_props_by_dim(shape: &Shape) -> Result<Option<topo_ds::MassPropsData>> {
    if shape.is_null() {
        return Err(B123dError::NullShape);
    }
    if shape.is_empty() {
        return Ok(None);
    }
    match shape.shape_type() {
        ShapeType::Vertex => Ok(None),
        ShapeType::Edge | ShapeType::Wire => {
            let props = topo_ds::shape_linear_props(shape.as_occt()).map_err(B123dError::occt)?;
            Ok(Some(props))
        }
        ShapeType::Face | ShapeType::Shell => {
            let props = topo_ds::shape_surface_props(shape.as_occt()).map_err(B123dError::occt)?;
            Ok(Some(props))
        }
        ShapeType::Solid | ShapeType::CompSolid => {
            let props = topo_ds::shape_volume_props(shape.as_occt()).map_err(B123dError::occt)?;
            Ok(Some(props))
        }
        ShapeType::Compound => {
            let vprops = topo_ds::shape_volume_props(shape.as_occt()).map_err(B123dError::occt)?;
            if vprops.mass.abs() > TOLERANCE {
                return Ok(Some(vprops));
            }
            let sprops = topo_ds::shape_surface_props(shape.as_occt()).map_err(B123dError::occt)?;
            if sprops.mass.abs() > TOLERANCE {
                return Ok(Some(sprops));
            }
            let lprops = topo_ds::shape_linear_props(shape.as_occt()).map_err(B123dError::occt)?;
            if lprops.mass.abs() > TOLERANCE {
                return Ok(Some(lprops));
            }
            Ok(None)
        }
        ShapeType::Shape => Err(B123dError::NullShape),
    }
}

// ---------------------------------------------------------------------------
// `Shape` query methods
// ---------------------------------------------------------------------------

impl Shape {
    // -----------------------------------------------------------------------
    // Bounding boxes
    // -----------------------------------------------------------------------

    /// Compute the optimal axis-aligned [`BoundBox`] of this shape with no
    /// extra tolerance padding.
    ///
    /// Returns [`BoundBox::empty`] for an empty shape.
    #[inline]
    pub fn bounding_box(&self) -> Result<BoundBox> {
        self.bounding_box_with(None, true)
    }

    /// Compute the axis-aligned [`BoundBox`] of this shape with explicit
    /// `tolerance` padding and `optimal` (`BRepBndLib::AddOptimal`) settings.
    ///
    /// Mirrors upstream `Shape.bounding_box(tolerance, optimal)`.
    pub fn bounding_box_with(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        let tol = validate_bbox_tolerance(tolerance)?;
        shape_bounding_box(self, tol, optimal)
    }

    /// Compute a PCA-aligned [`OrientedBoundBox`] enclosing this shape via
    /// [`OrientedBoundBox::from_points`].
    ///
    /// Returns [`OrientedBoundBox::empty`] for an empty shape.
    pub fn oriented_bounding_box(&self) -> Result<OrientedBoundBox> {
        if self.is_empty() {
            return Ok(OrientedBoundBox::empty());
        }
        let points = collect_sample_points(self)?;
        if points.is_empty() {
            let bb = self.bounding_box()?;
            return Ok(OrientedBoundBox::from_bound_box(&bb));
        }
        Ok(OrientedBoundBox::from_points(points))
    }

    // -----------------------------------------------------------------------
    // Sub-shape collections & single-element accessors
    // -----------------------------------------------------------------------

    /// All unique [`Vertex`] sub-shapes in this shape.
    #[inline]
    pub fn vertices(&self) -> ShapeList<Vertex> {
        explore_typed(self, ShapeType::Vertex)
    }

    /// All unique [`Edge`] sub-shapes in this shape.
    #[inline]
    pub fn edges(&self) -> ShapeList<Edge> {
        explore_typed(self, ShapeType::Edge)
    }

    /// All unique [`Wire`] sub-shapes in this shape.
    #[inline]
    pub fn wires(&self) -> ShapeList<Wire> {
        explore_typed(self, ShapeType::Wire)
    }

    /// All unique [`Face`] sub-shapes in this shape.
    #[inline]
    pub fn faces(&self) -> ShapeList<Face> {
        explore_typed(self, ShapeType::Face)
    }

    /// All unique [`Shell`] sub-shapes in this shape.
    #[inline]
    pub fn shells(&self) -> ShapeList<Shell> {
        explore_typed(self, ShapeType::Shell)
    }

    /// All unique [`Solid`] sub-shapes in this shape.
    #[inline]
    pub fn solids(&self) -> ShapeList<Solid> {
        explore_typed(self, ShapeType::Solid)
    }

    /// All nested [`Compound`] containers in post-order (innermost first,
    /// `self` last if `self` is a non-empty compound).
    pub fn compounds(&self) -> ShapeList<Compound> {
        let mut out = Vec::new();
        collect_compounds_postorder(self, &mut out);
        ShapeList::from(out)
    }

    /// Return the sole [`Vertex`] if [`Self::vertices`] has length `1`.
    #[inline]
    pub fn vertex(&self) -> Result<Vertex> {
        expect_single(self.vertices(), "single Vertex", "vertices")
    }

    /// Return the sole [`Edge`] if [`Self::edges`] has length `1`.
    #[inline]
    pub fn edge(&self) -> Result<Edge> {
        expect_single(self.edges(), "single Edge", "edges")
    }

    /// Return the sole [`Wire`] if [`Self::wires`] has length `1`.
    #[inline]
    pub fn wire(&self) -> Result<Wire> {
        expect_single(self.wires(), "single Wire", "wires")
    }

    /// Return the sole [`Face`] if [`Self::faces`] has length `1`.
    #[inline]
    pub fn face(&self) -> Result<Face> {
        expect_single(self.faces(), "single Face", "faces")
    }

    /// Return the sole [`Shell`] if [`Self::shells`] has length `1`.
    #[inline]
    pub fn shell(&self) -> Result<Shell> {
        expect_single(self.shells(), "single Shell", "shells")
    }

    /// Return the sole [`Solid`] if [`Self::solids`] has length `1`.
    #[inline]
    pub fn solid(&self) -> Result<Solid> {
        expect_single(self.solids(), "single Solid", "solids")
    }

    // -----------------------------------------------------------------------
    // Mass & geometric properties
    // -----------------------------------------------------------------------

    /// Total surface area of all faces in this shape (`0.0` if empty).
    #[inline]
    pub fn area(&self) -> f64 {
        shape_area(self)
    }

    /// Total enclosed volume of solids and standalone shells in this shape
    /// (`0.0` if empty).
    #[inline]
    pub fn volume(&self) -> f64 {
        shape_volume(self)
    }

    /// Total arc length of all unique edges in this shape (`0.0` if empty).
    pub fn length(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.edges()
            .iter()
            .filter_map(|e| geom::edge_length(e.as_occt()).ok())
            .sum()
    }

    /// Center of mass of this shape, using the highest-dimensional non-empty
    /// mass property measure (volume for 3D, surface for 2D, linear for 1D,
    /// point coordinates for 0D).
    pub fn center_of_mass(&self) -> Result<Vector> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() {
            return Err(B123dError::invalid_geometry(
                "cannot compute center of mass of an empty shape",
            ));
        }
        if self.shape_type() == ShapeType::Vertex {
            let p = topo_ds::vertex_point(self.as_occt()).map_err(B123dError::occt)?;
            return Ok(Vector::from(p));
        }
        if let Some(props) = shape_mass_props_by_dim(self)? {
            return Ok(Vector::from(props.center_of_mass));
        }
        let bb = self.bounding_box()?;
        if bb.is_void {
            return Err(B123dError::invalid_geometry(
                "cannot compute center of mass of an empty shape",
            ));
        }
        Ok(bb.center())
    }

    /// Compute the center of this shape according to `center_of`.
    ///
    /// - [`CenterOf::Mass`]: delegates to [`Self::center_of_mass`].
    /// - [`CenterOf::BoundingBox`]: center of the optimal axis-aligned bounding
    ///   box.
    /// - [`CenterOf::Geometry`]: geometric midpoint for a single `Edge`,
    ///   vertex coordinates for a `Vertex`, centroid for 1D/2D shapes, and
    ///   [`B123dError::InvalidArgument`] for 3D shapes (matching `Mixin3D`).
    pub fn center(&self, center_of: CenterOf) -> Result<Vector> {
        match center_of {
            CenterOf::Mass => self.center_of_mass(),
            CenterOf::BoundingBox => Ok(self.bounding_box()?.center()),
            CenterOf::Geometry => {
                if self.is_null() {
                    return Err(B123dError::NullShape);
                }
                if self.is_empty() {
                    return Err(B123dError::invalid_geometry(
                        "cannot compute center of an empty shape",
                    ));
                }
                match self.shape_type() {
                    ShapeType::Vertex => self.center_of_mass(),
                    ShapeType::Edge => {
                        let curve =
                            geom::edge_geom_curve(self.as_occt()).map_err(B123dError::occt)?;
                        let [u0, u1] =
                            geom::edge_curve_bounds(self.as_occt()).map_err(B123dError::occt)?;
                        let u_mid = if u0.is_finite() && u1.is_finite() {
                            let len = geom::edge_length(self.as_occt()).unwrap_or(0.0);
                            if len > TOLERANCE {
                                geom::geom_curve_param_at_length(&curve, 0.5 * len, u0)
                                    .unwrap_or(0.5 * (u0 + u1))
                            } else {
                                0.5 * (u0 + u1)
                            }
                        } else {
                            return self.center_of_mass();
                        };
                        let pt = geom::geom_curve_value(&curve, u_mid).map_err(B123dError::occt)?;
                        Ok(Vector::from(pt))
                    }
                    ShapeType::Solid | ShapeType::CompSolid => Err(B123dError::invalid_argument(
                        "CenterOf::Geometry is not supported for 3D shapes",
                    )),
                    _ if self.dim() == Some(3) => Err(B123dError::invalid_argument(
                        "CenterOf::Geometry is not supported for 3D shapes",
                    )),
                    _ => self.center_of_mass(),
                }
            }
        }
    }

    /// Compute the 3×3 central inertia matrix relative to the center of mass
    /// (assuming unit density unless scaled by material density).
    ///
    /// Layout: `[[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]]`.
    pub fn matrix_of_inertia(&self) -> Result<[[f64; 3]; 3]> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() {
            return Ok([[0.0; 3]; 3]);
        }
        match shape_mass_props_by_dim(self)? {
            Some(props) => Ok(row_major_3x3(props.inertia_matrix)),
            None => Ok([[0.0; 3]; 3]),
        }
    }

    /// Compute the mass of this shape in grams for `material`, assuming model
    /// geometry units are millimetres (`volume_mm3 * material.g_per_mm3()`).
    pub fn mass(&self, material: &FinishedMaterial) -> Result<f64> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() {
            return Ok(0.0);
        }
        Ok(self.volume() * material.g_per_mm3())
    }

    // -----------------------------------------------------------------------
    // Distance & closest-point queries
    // -----------------------------------------------------------------------

    /// Minimum Euclidean distance between `self` and `other` via
    /// `BRepExtrema_DistShapeShape`.
    #[inline]
    pub fn distance_to(&self, other: impl ShapeInput) -> Result<f64> {
        self.distance_to_with_closest_points(other)
            .map(|(d, _, _)| d)
    }

    /// Minimum Euclidean distance and first closest-point pair
    /// `(distance, point_on_self, point_on_other)` via
    /// `BRepExtrema_DistShapeShape`.
    #[inline]
    pub fn distance_to_with_closest_points(
        &self,
        other: impl ShapeInput,
    ) -> Result<(f64, Vector, Vector)> {
        extrema_between_shapes(self, other.as_shape())
    }

    /// Minimum Euclidean distance between `self` and a 3D `point`.
    #[inline]
    pub fn distance_to_point(&self, point: impl VectorLike) -> Result<f64> {
        self.distance_to_point_with_closest_points(point)
            .map(|(d, _, _)| d)
    }

    /// Minimum Euclidean distance and closest-point pair
    /// `(distance, point_on_self, point)` between `self` and a 3D `point`.
    pub fn distance_to_point_with_closest_points(
        &self,
        point: impl VectorLike,
    ) -> Result<(f64, Vector, Vector)> {
        let p = point.to_vector();
        let v_raw = brep_builder::make_vertex(p.x, p.y, p.z).map_err(B123dError::occt)?;
        let v = Shape::from_raw(v_raw);
        extrema_between_shapes(self, &v)
    }

    // -----------------------------------------------------------------------
    // Tolerance, dimension & manifoldness queries
    // -----------------------------------------------------------------------

    /// Geometric tolerance of this shape.
    ///
    /// Returns the direct `BRep_Tool::Tolerance` for `Vertex`, `Edge`, and
    /// `Face`, and the average sub-shape tolerance (`ShapeAnalysis_ShapeTolerance`
    /// mode `0`) for higher-level containers.
    pub fn tolerance(&self) -> Result<f64> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        match self.shape_type() {
            ShapeType::Vertex => {
                topo_ds::vertex_tolerance(self.as_occt()).map_err(B123dError::occt)
            }
            ShapeType::Edge => topo_ds::edge_tolerance(self.as_occt()).map_err(B123dError::occt),
            ShapeType::Face => topo_ds::face_tolerance(self.as_occt()).map_err(B123dError::occt),
            _ => fillet_offset::ffi::shape_analysis_tolerance(
                self.as_occt(),
                0,
                ShapeType::Shape.to_occt_int(),
            )
            .map_err(B123dError::occt),
        }
    }

    /// Maximum geometric tolerance across all sub-shapes of `self`
    /// (`ShapeAnalysis_ShapeTolerance` mode `1`).
    pub fn max_tolerance(&self) -> Result<f64> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        fillet_offset::ffi::shape_analysis_tolerance(
            self.as_occt(),
            1,
            ShapeType::Shape.to_occt_int(),
        )
        .map_err(B123dError::occt)
    }

    /// Minimum geometric tolerance across all sub-shapes of `self`
    /// (`ShapeAnalysis_ShapeTolerance` mode `-1`).
    pub fn min_tolerance(&self) -> Result<f64> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        fillet_offset::ffi::shape_analysis_tolerance(
            self.as_occt(),
            -1,
            ShapeType::Shape.to_occt_int(),
        )
        .map_err(B123dError::occt)
    }

    /// Consistent topological dimension (`0`, `1`, `2`, or `3`) across all
    /// top-level non-compound elements of this shape, or `None` if empty or
    /// mixed-dimension.
    #[inline]
    pub fn dim(&self) -> Option<u8> {
        shape_dim(self)
    }

    /// Returns `true` if every top-level shape is watertight and manifold
    /// (every non-degenerate edge is shared by exactly two consistently
    /// oriented faces).
    #[inline]
    pub fn is_manifold(&self) -> bool {
        shape_is_manifold(self)
    }
}

// ---------------------------------------------------------------------------
// `ShapeBBoxProvider`
// ---------------------------------------------------------------------------

impl ShapeBBoxProvider for Shape {
    #[inline]
    fn bounding_box(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        self.bounding_box_with(tolerance, optimal)
    }

    #[inline]
    fn oriented_bounding_box(&self) -> Result<OrientedBoundBox> {
        Shape::oriented_bounding_box(self)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::materials::resolve_material;

    fn make_test_box(dx: f64, dy: f64, dz: f64) -> Shape {
        Shape::from_raw(brep_builder::make_box(dx, dy, dz).expect("make_box"))
    }

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn bounding_box_and_provider_on_box() {
        let b = make_test_box(10.0, 20.0, 30.0);
        let bb = b.bounding_box().unwrap();
        assert!(!bb.is_void);
        assert!(approx(bb.xmin, 0.0, 1e-6));
        assert!(approx(bb.ymin, 0.0, 1e-6));
        assert!(approx(bb.zmin, 0.0, 1e-6));
        assert!(approx(bb.xmax, 10.0, 1e-6));
        assert!(approx(bb.ymax, 20.0, 1e-6));
        assert!(approx(bb.zmax, 30.0, 1e-6));

        let padded = ShapeBBoxProvider::bounding_box(&b, Some(1.5), false).unwrap();
        assert!(padded.xmax >= 11.5 - 1e-6);
        assert!(padded.xmin <= -1.5 + 1e-6);
        assert!(b.bounding_box_with(Some(-0.1), true).is_err());

        let obb = ShapeBBoxProvider::oriented_bounding_box(&b).unwrap();
        assert!(!obb.is_void);
        let mut sizes = [obb.x_size, obb.y_size, obb.z_size];
        sizes.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(approx(sizes[0], 10.0, 1e-3));
        assert!(approx(sizes[1], 20.0, 1e-3));
        assert!(approx(sizes[2], 30.0, 1e-3));
        assert!(approx(obb.center.x, 5.0, 1e-3));
        assert!(approx(obb.center.y, 10.0, 1e-3));
        assert!(approx(obb.center.z, 15.0, 1e-3));
    }

    #[test]
    fn subshape_queries_and_single_helpers() {
        let b = make_test_box(2.0, 3.0, 4.0);
        assert_eq!(b.vertices().len(), 8);
        assert_eq!(b.edges().len(), 12);
        assert_eq!(b.wires().len(), 6);
        assert_eq!(b.faces().len(), 6);
        assert_eq!(b.shells().len(), 1);
        assert_eq!(b.solids().len(), 1);
        assert!(b.compounds().is_empty());

        assert!(b.solid().is_ok());
        assert!(b.shell().is_ok());
        assert!(b.face().is_err());
        assert!(b.vertex().is_err());
        assert!(b.edge().is_err());
        assert!(b.wire().is_err());

        let v = b.vertices()[0].clone().into_shape();
        assert!(v.vertex().is_ok());
        assert_eq!(v.dim(), Some(0));
    }

    #[test]
    fn mass_area_volume_length_center_and_inertia() {
        let b = make_test_box(10.0, 20.0, 30.0);
        assert!(approx(b.volume(), 6000.0, 1e-6));
        assert!(approx(b.area(), 2200.0, 1e-6));
        assert!(approx(b.length(), 240.0, 1e-6));

        let com = b.center_of_mass().unwrap();
        assert!(approx(com.x, 5.0, 1e-6));
        assert!(approx(com.y, 10.0, 1e-6));
        assert!(approx(com.z, 15.0, 1e-6));

        let bb_center = b.center(CenterOf::BoundingBox).unwrap();
        assert!(approx(bb_center.x, 5.0, 1e-6));
        assert!(approx(bb_center.y, 10.0, 1e-6));
        assert!(approx(bb_center.z, 15.0, 1e-6));
        assert!(b.center(CenterOf::Geometry).is_err());

        let inertia = b.matrix_of_inertia().unwrap();
        let ixx = 6000.0 * (20.0 * 20.0 + 30.0 * 30.0) / 12.0;
        let iyy = 6000.0 * (10.0 * 10.0 + 30.0 * 30.0) / 12.0;
        let izz = 6000.0 * (10.0 * 10.0 + 20.0 * 20.0) / 12.0;
        assert!(approx(inertia[0][0], ixx, 1e-3));
        assert!(approx(inertia[1][1], iyy, 1e-3));
        assert!(approx(inertia[2][2], izz, 1e-3));
        assert!(approx(inertia[0][1], 0.0, 1e-3));

        if let Ok(steel) = resolve_material("steel") {
            let m = b.mass(&steel).unwrap();
            assert!(approx(m, 6000.0 * steel.g_per_mm3(), 1e-6));
        }

        let edge = b.edges()[0].clone().into_shape();
        let mid = edge.center(CenterOf::Geometry).unwrap();
        let edge_com = edge.center_of_mass().unwrap();
        assert!(approx(mid.x, edge_com.x, 1e-6));
        assert!(approx(mid.y, edge_com.y, 1e-6));
        assert!(approx(mid.z, edge_com.z, 1e-6));
    }

    #[test]
    fn distance_tolerance_dim_and_manifold() {
        let b1 = make_test_box(2.0, 2.0, 2.0);
        let b2 = Shape::from_raw(
            brep_builder::make_box_two_pts(&[5.0, 0.0, 0.0], &[7.0, 2.0, 2.0]).unwrap(),
        );
        let (dist, p1, p2) = b1.distance_to_with_closest_points(&b2).unwrap();
        assert!(approx(dist, 3.0, 1e-6));
        assert!(approx(p1.x, 2.0, 1e-6));
        assert!(approx(p2.x, 5.0, 1e-6));
        assert!(approx(b1.distance_to(&b2).unwrap(), 3.0, 1e-6));

        let (pt_dist, on_b1, target) = b1
            .distance_to_point_with_closest_points((6.0, 1.0, 1.0))
            .unwrap();
        assert!(approx(pt_dist, 4.0, 1e-6));
        assert!(approx(on_b1.x, 2.0, 1e-6));
        assert!(approx(target.x, 6.0, 1e-6));
        assert!(approx(
            b1.distance_to_point([6.0, 1.0, 1.0]).unwrap(),
            4.0,
            1e-6
        ));

        assert!(b1.tolerance().unwrap() > 0.0);
        assert!(b1.max_tolerance().unwrap() >= b1.min_tolerance().unwrap());
        assert_eq!(b1.dim(), Some(3));
        assert!(b1.is_manifold());

        let face = b1.faces()[0].clone().into_shape();
        assert!(!face.is_manifold());
        assert_eq!(face.dim(), Some(2));

        let empty = Shape::empty_compound();
        assert!(!empty.is_manifold());
        assert_eq!(empty.dim(), None);
        assert!(empty.bounding_box().unwrap().is_void);
        assert!(empty.oriented_bounding_box().unwrap().is_void);
        assert_eq!(empty.volume(), 0.0);
        assert_eq!(empty.area(), 0.0);
        assert_eq!(empty.length(), 0.0);
    }
}
