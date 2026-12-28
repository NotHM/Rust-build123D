//! Core 3D topological trait [`Mixin3D`] and its direct implementation for [`Solid`].
//!
//! Ports upstream `build123d.topology.three_d.Mixin3D` volumetric properties
//! and FFI-backed 3D modeling contracts (`volume`, `center_of_mass`,
//! `matrix_of_inertia`, `principal_properties`, `is_inside`, `fillet`,
//! `fillet_variable`, `chamfer`, `chamfer_asym`, `chamfer_angle`, `draft`,
//! `shell` / `hollow`, `offset_3d`, `dprism`, `extrude`, `revolve`, `loft`,
//! `sweep`, `split_by_plane`, and typed sub-shape accessors).
//!
//! ## Reuse by `Part` and `Compound` (Wave 2A-2 / Wave 2B)
//!
//! All default implementations on [`Mixin3D`] operate purely through
//! `AsRef<Shape>` and the single output hook [`Mixin3D::from_3d_result`].
//! In Wave 2A-2/2B, `Part` and `Compound` can implement [`Mixin3D`] directly
//! by providing only `from_3d_result` (accepting `Solid | CompSolid | Compound`
//! for `Part`, or wrapping a lone `Solid` in a `Compound` for `Compound`),
//! inheriting every 3D property and modeling operation with zero duplication.

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::{CenterOf, GeomType, Keep, Kind, ShapeType};
use b123d_core::geometry::{Axis, BoundBox, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::{self, ffi::BoolOpOptions, top_abs_state, AlgoResult};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::fillet_offset::{self, offset_mode};
use b123d_occt_sys::geom;
use b123d_occt_sys::topo_ds;
use nalgebra::Matrix3;

use crate::types::{Edge, Face, Shape, ShapeList, Shell, Solid, Vertex, Wire};

use super::{
    ChamferOptions, DraftOptions, ExtrudeOptions, FilletOptions, FilletShape, LoftOptions,
    ShellOptions, SweepOptions,
};

// ---------------------------------------------------------------------------
// Structured 3D query result types
// ---------------------------------------------------------------------------

/// Principal axes of inertia and their corresponding principal moments.
///
/// Mirrors upstream `Shape.principal_properties` (`list[tuple[Vector, float]]`),
/// computed via symmetric eigendecomposition of OCCT's central inertia tensor
/// `GProp_GProps::MatrixOfInertia()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrincipalProperties {
    /// Orthonormal right-handed principal axes paired with their principal
    /// moments of inertia, ordered from largest moment to smallest.
    pub axes: [(Vector, f64); 3],
}

impl PrincipalProperties {
    /// Return the three principal moments `[I1, I2, I3]` in descending order.
    #[inline]
    pub const fn moments(&self) -> [f64; 3] {
        [self.axes[0].1, self.axes[1].1, self.axes[2].1]
    }

    /// Return the three unit principal axis vectors `[v1, v2, v3]`.
    #[inline]
    pub const fn axis_vectors(&self) -> [Vector; 3] {
        [self.axes[0].0, self.axes[1].0, self.axes[2].0]
    }

    /// Borrow the `(axis, moment)` slice.
    #[inline]
    pub const fn as_slice(&self) -> &[(Vector, f64)] {
        &self.axes
    }
}

/// Result of splitting a 3D shape across a cutting [`Plane`].
#[derive(Clone, Debug, Default)]
pub struct SplitResult {
    /// Solids lying on the `+normal` (`Keep::Top`) side of the cutting plane.
    pub top: ShapeList<Solid>,
    /// Solids lying on the `-normal` (`Keep::Bottom`) side of the cutting plane.
    pub bottom: ShapeList<Solid>,
    /// All resulting solids produced by the split.
    pub all: ShapeList<Solid>,
}

// ---------------------------------------------------------------------------
// Internal FFI / topology helpers
// ---------------------------------------------------------------------------

fn pack_into_compound<S: AsRef<Shape>>(shapes: &[S]) -> Result<Shape> {
    let mut comp = Shape::empty_compound();
    for item in shapes {
        let occt = item.as_ref().try_as_occt()?;
        topo_ds::compound_add(comp.as_occt_mut(), occt).map_err(B123dError::occt)?;
    }
    Ok(comp)
}

fn pack_shape_refs_into_compound(shapes: &[&Shape]) -> Result<Shape> {
    let mut comp = Shape::empty_compound();
    for item in shapes {
        let occt = item.try_as_occt()?;
        topo_ds::compound_add(comp.as_occt_mut(), occt).map_err(B123dError::occt)?;
    }
    Ok(comp)
}

fn pack_shapes_into_compound(shapes: &[Shape]) -> Result<Shape> {
    let mut comp = Shape::empty_compound();
    for item in shapes {
        let occt = item.try_as_occt()?;
        topo_ds::compound_add(comp.as_occt_mut(), occt).map_err(B123dError::occt)?;
    }
    Ok(comp)
}

fn sweep_with_guide_shapes(
    sections: &[Shape],
    path: &Shape,
    aux_or_support: Option<&Shape>,
    options: &SweepOptions,
) -> Result<Shape> {
    if sections.is_empty() {
        return Err(B123dError::invalid_argument(
            "sweep requires at least one section",
        ));
    }
    let spine_occt = path.try_as_occt()?;

    let (has_support, has_guide) = match aux_or_support {
        Some(aux) if !aux.is_null() => match aux.shape_type() {
            ShapeType::Face | ShapeType::Shell => (true, false),
            ShapeType::Edge | ShapeType::Wire => (false, true),
            other => {
                return Err(B123dError::topology_mismatch(
                    "Face, Shell, Edge, or Wire",
                    other.to_string(),
                ));
            }
        },
        _ => (false, false),
    };

    let ffi_opts = options.to_ffi(has_support, has_guide)?;
    let sections_comp = pack_shapes_into_compound(sections)?;
    let null_shape = Shape::null();
    let aux_occt = match aux_or_support {
        Some(aux) if !aux.is_null() => aux.as_occt(),
        _ => null_shape.as_occt(),
    };

    let raw_res = fillet_offset::ffi::make_pipe_shell(
        spine_occt,
        sections_comp.as_occt(),
        aux_occt,
        &ffi_opts,
    )
    .map_err(|err| B123dError::sweep_failure(err.to_string()))?;
    let algo = AlgoResult::from_raw(raw_res);
    Shape::from_raw_checked(algo.shape)
}

fn explore_typed<T>(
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

fn resolve_chamfer_faces(
    owner: &Shape,
    edges: &[Edge],
    reference_faces: &[Face],
) -> Result<Vec<Face>> {
    if !reference_faces.is_empty() {
        if reference_faces.len() != 1 && reference_faces.len() != edges.len() {
            return Err(B123dError::invalid_argument(format!(
                "chamfer reference_faces length ({}) must be 0, 1, or equal to edges length ({})",
                reference_faces.len(),
                edges.len()
            )));
        }
        return Ok(reference_faces.to_vec());
    }

    let owner_faces = explore_typed(owner, ShapeType::Face, Face::try_from)?;
    let mut face_edge_lists: Vec<(&Face, ShapeList<Edge>)> = Vec::with_capacity(owner_faces.len());
    for face in owner_faces.iter() {
        let face_edges = explore_typed(face.as_ref(), ShapeType::Edge, Edge::try_from)?;
        face_edge_lists.push((face, face_edges));
    }

    let mut resolved = Vec::with_capacity(edges.len());
    for edge in edges {
        let found = face_edge_lists.iter().find_map(|(face, f_edges)| {
            f_edges
                .iter()
                .any(|fe| fe.as_ref().is_same(edge.as_ref()))
                .then(|| (*face).clone())
        });
        let face = found.ok_or_else(|| {
            B123dError::fillet_failure(
                "chamfer edge does not belong to any face of the target 3D shape",
            )
        })?;
        resolved.push(face);
    }
    Ok(resolved)
}

fn validate_draft_face_types(faces: &[Face]) -> Result<()> {
    for (idx, face) in faces.iter().enumerate() {
        let raw_type = geom::face_surface_type(face.try_as_occt()?)
            .map_err(|err| B123dError::draft_angle(err.to_string()))?;
        let geom_type = GeomType::from_occt_surface_int(raw_type).unwrap_or(GeomType::Other);
        if !matches!(
            geom_type,
            GeomType::Plane | GeomType::Cylinder | GeomType::Cone
        ) {
            return Err(B123dError::draft_angle(format!(
                "face [{idx}] has unsupported geometry type {geom_type:?}; only Plane, Cylinder, and Cone faces can be drafted"
            )));
        }
    }
    Ok(())
}

fn extract_section_wires(section: &Shape) -> Result<Vec<Shape>> {
    if section.is_null() {
        return Err(B123dError::NullShape);
    }
    match section.shape_type() {
        ShapeType::Wire | ShapeType::Edge | ShapeType::Vertex => Ok(vec![section.clone()]),
        ShapeType::Face => {
            let wires = explore_typed(section, ShapeType::Wire, Wire::try_from)?;
            if wires.is_empty() {
                return Err(B123dError::invalid_geometry(
                    "section face has no boundary wires",
                ));
            }
            Ok(wires.into_iter().map(Wire::into_shape).collect())
        }
        other => Err(B123dError::topology_mismatch(
            "Wire, Edge, Vertex, or Face",
            other.to_string(),
        )),
    }
}

fn ensure_positive_solid_volume(mut shape: Shape) -> Result<Shape> {
    if shape.shape_type() == ShapeType::Solid {
        let props = topo_ds::shape_volume_props(shape.as_occt()).map_err(B123dError::occt)?;
        if props.mass < 0.0 {
            let oriented =
                brep_builder::orient_closed_solid(shape.as_occt()).map_err(B123dError::occt)?;
            let mut fixed = Shape::from_raw_checked(oriented)?;
            fixed.with_meta_from(&shape);
            shape = fixed;
        }
    }
    Ok(shape)
}

fn extrude_single_direction(profile: &Face, direction: Vector, copy: bool) -> Result<Solid> {
    if !direction.x.is_finite()
        || !direction.y.is_finite()
        || !direction.z.is_finite()
        || direction.length() <= TOLERANCE
    {
        return Err(B123dError::invalid_argument(
            "extrude direction must be finite and have non-zero length",
        ));
    }
    let raw = brep_builder::make_prism(profile.try_as_occt()?, &direction.to_array(), copy)
        .map_err(|err| B123dError::sweep_failure(err.to_string()))?;
    let shape = unwrap_single_child_compound(Shape::from_raw_checked(raw)?)?;
    Solid::try_from(shape)
}

fn extrude_tapered_single(profile: &Face, direction: Vector, taper_deg: f64) -> Result<Solid> {
    if !taper_deg.is_finite() || taper_deg.abs() >= 90.0 {
        return Err(B123dError::invalid_argument(format!(
            "extrude taper_deg must be finite and strictly within (-90, 90), got {taper_deg}"
        )));
    }
    let pull = direction.try_normalized()?;
    let prism = extrude_single_direction(profile, direction, true)?;

    // Identify side faces generated by extrusion (faces whose surface normal is
    // orthogonal to the pull direction, or cylindrical/conical side walls).
    let profile_props =
        topo_ds::shape_surface_props(profile.try_as_occt()?).map_err(B123dError::occt)?;
    let neutral_origin = Vector::from(profile_props.center_of_mass);
    let neutral_plane = Plane::from_normal(neutral_origin, pull)?;

    let prism_faces = explore_typed(prism.as_ref(), ShapeType::Face, Face::try_from)?;
    let mut side_faces = Vec::new();
    for face in prism_faces {
        let surf = geom::face_geom_surface(face.as_occt()).map_err(B123dError::occt)?;
        let bounds = geom::geom_surface_bounds(&surf).map_err(B123dError::occt)?;
        // Evaluate normal near the face's center of mass projected onto the surface.
        let f_props = topo_ds::shape_surface_props(face.as_occt()).map_err(B123dError::occt)?;
        let proj = geom::geom_project_point_on_surface(&surf, f_props.center_of_mass)
            .map_err(B123dError::occt)?;
        let (u, v) = if proj.found {
            (proj.u, proj.v)
        } else {
            (0.5 * (bounds[0] + bounds[1]), 0.5 * (bounds[2] + bounds[3]))
        };
        if let Ok(normal_arr) = geom::geom_surface_normal(&surf, u, v) {
            let n = Vector::from(normal_arr);
            if n.dot(pull).abs() < 1.0 - 1.0e-4 {
                side_faces.push(face);
            }
        }
    }

    if side_faces.is_empty() {
        return Err(B123dError::sweep_failure(
            "tapered extrusion could not identify side faces to draft",
        ));
    }

    let drafted = prism
        .draft(&side_faces, neutral_plane, taper_deg)
        .map_err(|err| B123dError::sweep_failure(err.to_string()))?;
    if !drafted.is_valid() {
        return Err(B123dError::sweep_failure(format!(
            "tapered extrusion of {taper_deg} deg over distance {} produced an invalid solid",
            direction.length()
        )));
    }
    Ok(drafted)
}

// ---------------------------------------------------------------------------
// Mixin3D trait
// ---------------------------------------------------------------------------

/// Core 3D B-Rep topology trait providing volumetric properties, point
/// classification, fillets, chamfers, drafts, shelling/hollowing, 3D offsets,
/// plane splitting, and generative 3D solid feature contracts.
///
/// Mirrors upstream `build123d.topology.three_d.Mixin3D`. Implemented directly
/// for [`Solid`] in Wave 2A-1; `Part` and `Compound` reuse the exact same
/// trait in Wave 2A-2/2B by implementing [`Mixin3D::from_3d_result`].
pub trait Mixin3D: AsRef<Shape> + Sized {
    /// Wrap a raw 3D operation result [`Shape`] into `Self`.
    fn from_3d_result(shape: Shape) -> Result<Self>;

    // -----------------------------------------------------------------------
    // Sub-shape exploration, validity, and bounding box
    // -----------------------------------------------------------------------

    /// Returns `true` if `BRepCheck_Analyzer` reports the underlying shape valid.
    #[inline]
    fn is_valid(&self) -> bool {
        let shape = self.as_ref();
        !shape.is_null() && brep_builder::shape_is_valid(shape.as_occt())
    }

    /// Compute the axis-aligned [`BoundBox`] of this 3D shape.
    fn bounding_box(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        let shape = self.as_ref();
        if shape.is_null() {
            return Ok(BoundBox::empty());
        }
        let raw = topo_ds::shape_bounding_box(shape.as_occt(), optimal, tolerance.unwrap_or(0.0))
            .map_err(B123dError::occt)?;
        Ok(BoundBox::from_bbox_data(raw))
    }

    /// Explore all unique [`Vertex`] sub-shapes in discovery order.
    fn vertices(&self) -> Result<ShapeList<Vertex>> {
        explore_typed(self.as_ref(), ShapeType::Vertex, Vertex::try_from)
    }

    /// Explore all unique [`Edge`] sub-shapes in discovery order.
    fn edges(&self) -> Result<ShapeList<Edge>> {
        explore_typed(self.as_ref(), ShapeType::Edge, Edge::try_from)
    }

    /// Explore all unique [`Wire`] sub-shapes in discovery order.
    fn wires(&self) -> Result<ShapeList<Wire>> {
        explore_typed(self.as_ref(), ShapeType::Wire, Wire::try_from)
    }

    /// Explore all unique [`Face`] sub-shapes in discovery order.
    fn faces(&self) -> Result<ShapeList<Face>> {
        explore_typed(self.as_ref(), ShapeType::Face, Face::try_from)
    }

    /// Explore all unique [`Shell`] sub-shapes in discovery order.
    fn shells(&self) -> Result<ShapeList<Shell>> {
        explore_typed(self.as_ref(), ShapeType::Shell, Shell::try_from)
    }

    /// Explore all unique [`Solid`] sub-shapes in discovery order.
    fn solids(&self) -> Result<ShapeList<Solid>> {
        explore_typed(self.as_ref(), ShapeType::Solid, Solid::try_from)
    }

    // -----------------------------------------------------------------------
    // Volumetric & inertial properties
    // -----------------------------------------------------------------------

    /// Compute the enclosed volume of this 3D shape via `BRepGProp::VolumeProperties`.
    ///
    /// Returns `0.0` for an empty compound, and [`B123dError::NullShape`] for a null shape.
    fn volume(&self) -> Result<f64> {
        let shape = self.as_ref();
        if shape.is_null() {
            return Err(B123dError::NullShape);
        }
        if shape.is_empty() {
            return Ok(0.0);
        }
        let props = topo_ds::shape_volume_props(shape.as_occt()).map_err(B123dError::occt)?;
        Ok(props.mass)
    }

    /// Compute the volumetric center of mass via `BRepGProp::VolumeProperties`.
    fn center_of_mass(&self) -> Result<Vector> {
        let shape = self.as_ref();
        if shape.is_null() {
            return Err(B123dError::NullShape);
        }
        if shape.is_empty() {
            return Err(B123dError::invalid_geometry(
                "cannot compute center of mass of an empty shape",
            ));
        }
        let props = topo_ds::shape_volume_props(shape.as_occt()).map_err(B123dError::occt)?;
        Ok(Vector::from(props.center_of_mass))
    }

    /// Compute the center of this 3D shape according to `center_of`.
    ///
    /// Mirrors upstream `Mixin3D.center(center_of=CenterOf.MASS)`:
    /// - [`CenterOf::Mass`]: volumetric center of mass.
    /// - [`CenterOf::BoundingBox`]: center of the optimal axis-aligned bounding box.
    /// - [`CenterOf::Geometry`]: returns [`B123dError::InvalidArgument`].
    fn center(&self, center_of: CenterOf) -> Result<Vector> {
        match center_of {
            CenterOf::Mass => self.center_of_mass(),
            CenterOf::BoundingBox => Ok(self.bounding_box(None, true)?.center()),
            CenterOf::Geometry => Err(B123dError::invalid_argument(
                "CenterOf::Geometry is not supported for 3D shapes",
            )),
        }
    }

    /// Compute the 3×3 central inertia tensor relative to the center of mass
    /// (assuming unit density unless scaled by material density).
    ///
    /// Layout: `[[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]]`.
    fn matrix_of_inertia(&self) -> Result<[[f64; 3]; 3]> {
        let shape = self.as_ref();
        if shape.is_null() {
            return Err(B123dError::NullShape);
        }
        if shape.is_empty() {
            return Ok([[0.0; 3]; 3]);
        }
        let props = topo_ds::shape_volume_props(shape.as_occt()).map_err(B123dError::occt)?;
        let m = props.inertia_matrix;
        Ok([[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]])
    }

    /// Compute the principal moments and orthonormal principal axes of inertia
    /// by symmetric eigendecomposition of [`Self::matrix_of_inertia`].
    fn principal_properties(&self) -> Result<PrincipalProperties> {
        let shape = self.as_ref();
        if shape.is_null() {
            return Err(B123dError::NullShape);
        }
        if shape.is_empty() {
            return Err(B123dError::invalid_geometry(
                "cannot compute principal properties of an empty shape",
            ));
        }
        let props = topo_ds::shape_volume_props(shape.as_occt()).map_err(B123dError::occt)?;
        let mat = Matrix3::from_row_slice(&props.inertia_matrix);
        let eig = mat.symmetric_eigen();

        let mut pairs = [
            (
                Vector::new(
                    eig.eigenvectors[(0, 0)],
                    eig.eigenvectors[(1, 0)],
                    eig.eigenvectors[(2, 0)],
                ),
                eig.eigenvalues[0],
            ),
            (
                Vector::new(
                    eig.eigenvectors[(0, 1)],
                    eig.eigenvectors[(1, 1)],
                    eig.eigenvectors[(2, 1)],
                ),
                eig.eigenvalues[1],
            ),
            (
                Vector::new(
                    eig.eigenvectors[(0, 2)],
                    eig.eigenvectors[(1, 2)],
                    eig.eigenvectors[(2, 2)],
                ),
                eig.eigenvalues[2],
            ),
        ];

        // Sort deterministically from largest principal moment to smallest.
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Enforce a right-handed basis (v0 × v1 · v2 >= 0).
        if pairs[0].0.cross(pairs[1].0).dot(pairs[2].0) < 0.0 {
            pairs[2].0 = -pairs[2].0;
        }

        Ok(PrincipalProperties { axes: pairs })
    }

    /// Return `true` if `point` lies inside or on the boundary of this 3D shape
    /// within `tolerance` (`BRepClass3d_SolidClassifier`).
    fn is_inside(&self, point: impl VectorLike, tolerance: f64) -> Result<bool> {
        let base = self.as_ref().try_as_occt()?;
        let pt = point.to_vector().to_array();
        let state = brep_algo::ffi::brep_classify_point_in_solid(base, &pt, tolerance)
            .map_err(B123dError::occt)?;
        Ok(state == top_abs_state::IN || state == top_abs_state::ON)
    }

    // -----------------------------------------------------------------------
    // 3D Fillets (BRepFilletAPI_MakeFillet)
    // -----------------------------------------------------------------------

    /// Fillet `edges` with a constant `radius` using default [`FilletOptions`].
    fn fillet(&self, radius: f64, edges: &[Edge]) -> Result<Self> {
        self.fillet_with_options(edges, &FilletOptions::new(radius))
    }

    /// Fillet `edges` with explicit [`FilletOptions`].
    fn fillet_with_options(&self, edges: &[Edge], options: &FilletOptions) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        if !options.radius.is_finite() || options.radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "fillet radius must be finite and > 0, got {}",
                options.radius
            )));
        }
        if edges.is_empty() {
            return Err(B123dError::invalid_argument(
                "fillet requires at least one edge",
            ));
        }

        let edges_comp = pack_into_compound(edges)?;
        let raw_res = fillet_offset::ffi::fillet_constant(
            base,
            edges_comp.as_occt(),
            options.radius,
            options.fillet_shape.to_occt_u8(),
        )
        .map_err(|err| B123dError::fillet_failure(err.to_string()))?;
        let algo = AlgoResult::from_raw(raw_res);
        let mut out = Shape::from_raw_checked(algo.shape)?;

        if options.validate && !brep_builder::shape_is_valid(out.as_occt()) {
            return Err(B123dError::fillet_failure(format!(
                "fillet with radius {} produced an invalid shape",
                options.radius
            )));
        }

        // Upstream issue #1621 vertex tolerance guard: OCCT can close a failed
        // fillet gap by inflating a vertex tolerance to the size of the fillet.
        if options.check_tolerance {
            let largest_out = fillet_offset::ffi::shape_analysis_tolerance(
                out.as_occt(),
                1,
                ShapeType::Vertex.to_occt_int(),
            )
            .map_err(B123dError::occt)?;
            let largest_in = fillet_offset::ffi::shape_analysis_tolerance(
                base,
                1,
                ShapeType::Vertex.to_occt_int(),
            )
            .map_err(B123dError::occt)?;
            let limit = (options.radius / 10.0).max(10.0 * largest_in);
            if largest_out > limit {
                return Err(B123dError::fillet_failure(format!(
                    "fillet with radius {} exceeded vertex tolerance threshold ({largest_out} > {limit})",
                    options.radius
                )));
            }
        }

        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    /// Fillet `edges` with linearly varying start/end radii `r1[i]..r2[i]`.
    fn fillet_linear(
        &self,
        edges: &[Edge],
        r1: &[f64],
        r2: &[f64],
        fillet_shape: FilletShape,
    ) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        if edges.is_empty() {
            return Err(B123dError::invalid_argument(
                "fillet_linear requires at least one edge",
            ));
        }
        if r1.len() != edges.len() || r2.len() != edges.len() {
            return Err(B123dError::invalid_argument(format!(
                "fillet_linear r1 ({}) and r2 ({}) must match edges length ({})",
                r1.len(),
                r2.len(),
                edges.len()
            )));
        }

        let edges_comp = pack_into_compound(edges)?;
        let raw_res = fillet_offset::ffi::fillet_linear(
            base,
            edges_comp.as_occt(),
            r1,
            r2,
            fillet_shape.to_occt_u8(),
        )
        .map_err(|err| B123dError::fillet_failure(err.to_string()))?;
        let algo = AlgoResult::from_raw(raw_res);
        let mut out = Shape::from_raw_checked(algo.shape)?;
        if !brep_builder::shape_is_valid(out.as_occt()) {
            return Err(B123dError::fillet_failure(
                "fillet_linear produced an invalid shape",
            ));
        }
        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    /// Fillet `edges` with variable `(u_param, radius)` control points per edge.
    ///
    /// `u_and_radii[i]` provides the `(parameter, radius)` pairs along `edges[i]`.
    fn fillet_variable(
        &self,
        edges: &[Edge],
        u_and_radii: &[&[(f64, f64)]],
        fillet_shape: FilletShape,
    ) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        if edges.is_empty() {
            return Err(B123dError::invalid_argument(
                "fillet_variable requires at least one edge",
            ));
        }
        if u_and_radii.len() != edges.len() {
            return Err(B123dError::invalid_argument(format!(
                "fillet_variable u_and_radii length ({}) must match edges length ({})",
                u_and_radii.len(),
                edges.len()
            )));
        }

        let mut offsets = Vec::with_capacity(edges.len() + 1);
        let mut u_params = Vec::new();
        let mut radii = Vec::new();
        offsets.push(0_u32);

        for (idx, pairs) in u_and_radii.iter().enumerate() {
            if pairs.is_empty() {
                return Err(B123dError::invalid_argument(format!(
                    "fillet_variable edge [{idx}] must have at least one (u, radius) pair"
                )));
            }
            for &(u, r) in *pairs {
                if !u.is_finite() || !r.is_finite() || r < 0.0 {
                    return Err(B123dError::invalid_argument(format!(
                        "fillet_variable edge [{idx}] has invalid (u={u}, r={r}) entry"
                    )));
                }
                u_params.push(u);
                radii.push(r);
            }
            let next_offset = u32::try_from(u_params.len()).map_err(|_| {
                B123dError::invalid_argument("fillet_variable control point count overflow")
            })?;
            offsets.push(next_offset);
        }

        let edges_comp = pack_into_compound(edges)?;
        let raw_res = fillet_offset::ffi::fillet_variable_points(
            base,
            edges_comp.as_occt(),
            &offsets,
            &u_params,
            &radii,
            fillet_shape.to_occt_u8(),
        )
        .map_err(|err| B123dError::fillet_failure(err.to_string()))?;
        let algo = AlgoResult::from_raw(raw_res);
        let mut out = Shape::from_raw_checked(algo.shape)?;
        if !brep_builder::shape_is_valid(out.as_occt()) {
            return Err(B123dError::fillet_failure(
                "fillet_variable produced an invalid shape",
            ));
        }
        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    /// Estimate the maximum valid constant fillet radius for `edges` via binary
    /// search, mirroring upstream `Mixin3D.max_fillet`.
    fn max_fillet(&self, edges: &[Edge], tolerance: f64, max_iterations: usize) -> Result<f64> {
        if !self.is_valid() {
            return Err(B123dError::invalid_geometry(
                "max_fillet requires a valid shape",
            ));
        }
        if edges.is_empty() {
            return Err(B123dError::invalid_argument(
                "max_fillet requires at least one edge",
            ));
        }
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(B123dError::invalid_argument(
                "max_fillet tolerance must be finite and > 0",
            ));
        }

        let mut lo = 0.0_f64;
        let mut hi = 2.0 * self.bounding_box(None, true)?.diagonal();
        if hi <= 0.0 {
            return Err(B123dError::invalid_geometry(
                "max_fillet requires a non-degenerate bounding box",
            ));
        }

        for _ in 0..max_iterations {
            let mid = 0.5 * (lo + hi);
            let opts = FilletOptions::new(mid).with_check_tolerance(false);
            if self.fillet_with_options(edges, &opts).is_ok() {
                if mid - lo <= tolerance {
                    return Ok(mid);
                }
                lo = mid;
            } else {
                hi = mid;
            }
        }

        Err(B123dError::fillet_failure(format!(
            "max_fillet failed to converge within {tolerance} in {max_iterations} iterations"
        )))
    }

    // -----------------------------------------------------------------------
    // 3D Chamfers (BRepFilletAPI_MakeChamfer)
    // -----------------------------------------------------------------------

    /// Symmetrically chamfer `edges` by `length`.
    fn chamfer(&self, length: f64, edges: &[Edge]) -> Result<Self> {
        self.chamfer_with_options(edges, &[], &ChamferOptions::symmetric(length))
    }

    /// Asymmetrically chamfer `edges` with two distances `(length, length2)`
    /// measured relative to `reference_faces` (empty auto-resolves an adjacent
    /// face per edge; a 1-element slice applies that shared face to all edges).
    fn chamfer_asym(
        &self,
        length: f64,
        length2: f64,
        edges: &[Edge],
        reference_faces: &[Face],
    ) -> Result<Self> {
        self.chamfer_with_options(
            edges,
            reference_faces,
            &ChamferOptions::asymmetric(length, length2),
        )
    }

    /// Chamfer `edges` by `distance` and `angle_deg` (degrees) measured relative
    /// to `reference_faces` (empty auto-resolves an adjacent face per edge; a
    /// 1-element slice applies that shared face to all edges).
    fn chamfer_angle(
        &self,
        distance: f64,
        angle_deg: f64,
        edges: &[Edge],
        reference_faces: &[Face],
    ) -> Result<Self> {
        self.chamfer_with_options(
            edges,
            reference_faces,
            &ChamferOptions::distance_angle(distance, angle_deg),
        )
    }

    /// Chamfer `edges` using explicit [`ChamferOptions`] and optional `reference_faces`.
    fn chamfer_with_options(
        &self,
        edges: &[Edge],
        reference_faces: &[Face],
        options: &ChamferOptions,
    ) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        if !options.length.is_finite() || options.length <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "chamfer length must be finite and > 0, got {}",
                options.length
            )));
        }
        if edges.is_empty() {
            return Err(B123dError::invalid_argument(
                "chamfer requires at least one edge",
            ));
        }
        if options.length2.is_some() && options.angle_deg.is_some() {
            return Err(B123dError::invalid_argument(
                "ChamferOptions::length2 and ChamferOptions::angle_deg are mutually exclusive",
            ));
        }

        let edges_comp = pack_into_compound(edges)?;
        let raw_res = if let Some(length2) = options.length2 {
            if !length2.is_finite() || length2 <= 0.0 {
                return Err(B123dError::invalid_argument(format!(
                    "chamfer length2 must be finite and > 0, got {length2}"
                )));
            }
            let faces = resolve_chamfer_faces(self.as_ref(), edges, reference_faces)?;
            let faces_comp = pack_into_compound(&faces)?;
            fillet_offset::ffi::chamfer_two_distances(
                base,
                edges_comp.as_occt(),
                faces_comp.as_occt(),
                options.length,
                length2,
            )
            .map_err(|err| B123dError::fillet_failure(err.to_string()))?
        } else if let Some(angle_deg) = options.angle_deg {
            if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 90.0 {
                return Err(B123dError::invalid_argument(format!(
                    "chamfer angle_deg must be strictly within (0, 90), got {angle_deg}"
                )));
            }
            let faces = resolve_chamfer_faces(self.as_ref(), edges, reference_faces)?;
            let faces_comp = pack_into_compound(&faces)?;
            fillet_offset::ffi::chamfer_distance_angle(
                base,
                edges_comp.as_occt(),
                faces_comp.as_occt(),
                options.length,
                angle_deg * DEG2RAD,
            )
            .map_err(|err| B123dError::fillet_failure(err.to_string()))?
        } else {
            fillet_offset::ffi::chamfer_symmetric(base, edges_comp.as_occt(), options.length)
                .map_err(|err| B123dError::fillet_failure(err.to_string()))?
        };

        let algo = AlgoResult::from_raw(raw_res);
        let mut out = Shape::from_raw_checked(algo.shape)?;
        if options.validate && !brep_builder::shape_is_valid(out.as_occt()) {
            return Err(B123dError::fillet_failure(
                "chamfer produced an invalid shape",
            ));
        }
        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    // -----------------------------------------------------------------------
    // 3D Draft angle (BRepOffsetAPI_DraftAngle -> B123dError::DraftAngle)
    // -----------------------------------------------------------------------

    /// Apply a uniform draft `angle_deg` (degrees) to `faces` about `neutral_plane`.
    ///
    /// Mirrors upstream `Solid.draft`, returning [`B123dError::DraftAngle`] on
    /// unsupported face types, invalid angles, or OCCT draft failures.
    fn draft(&self, faces: &[Face], neutral_plane: Plane, angle_deg: f64) -> Result<Self> {
        self.draft_with_options(faces, &DraftOptions::new(neutral_plane, angle_deg))
    }

    /// Apply a draft angle using explicit [`DraftOptions`].
    ///
    /// Returns [`B123dError::DraftAngle`] whenever draft application fails.
    fn draft_with_options(&self, faces: &[Face], options: &DraftOptions) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        if faces.is_empty() {
            return Err(B123dError::draft_angle(
                "draft requires at least one target face",
            ));
        }
        if !options.angle_deg.is_finite() || options.angle_deg.abs() >= 90.0 {
            return Err(B123dError::draft_angle(format!(
                "draft angle_deg must be finite and strictly within (-90, 90), got {}",
                options.angle_deg
            )));
        }
        if options.validate_geom_type {
            validate_draft_face_types(faces)?;
        }

        let pull_dir = match options.pull_direction {
            Some(dir) => dir
                .try_normalized()
                .map_err(|err| B123dError::draft_angle(err.to_string()))?,
            None => options.neutral_plane.z_dir,
        };
        let faces_comp = pack_into_compound(faces)?;
        let raw_res = fillet_offset::ffi::make_draft_angle(
            base,
            faces_comp.as_occt(),
            &pull_dir.to_array(),
            options.angle_deg * DEG2RAD,
            &options.neutral_plane.origin.to_array(),
            &options.neutral_plane.z_dir.to_array(),
            options.check_internal,
        )
        .map_err(|err| B123dError::draft_angle(err.to_string()))?;

        let algo = AlgoResult::from_raw(raw_res);
        let mut out = Shape::from_raw_checked(algo.shape)
            .map_err(|err| B123dError::draft_angle(err.to_string()))?;
        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    /// Apply individual per-face draft angles (`angles_deg[i]` in degrees) to `faces`.
    ///
    /// Returns [`B123dError::DraftAngle`] whenever draft application fails.
    fn draft_per_face(
        &self,
        faces: &[Face],
        angles_deg: &[f64],
        neutral_plane: Plane,
        pull_direction: Option<Vector>,
    ) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        if faces.is_empty() || faces.len() != angles_deg.len() {
            return Err(B123dError::draft_angle(format!(
                "draft_per_face requires non-empty faces ({}) matching angles_deg ({})",
                faces.len(),
                angles_deg.len()
            )));
        }
        validate_draft_face_types(faces)?;

        let mut angles_rad = Vec::with_capacity(angles_deg.len());
        for (idx, &deg) in angles_deg.iter().enumerate() {
            if !deg.is_finite() || deg.abs() >= 90.0 {
                return Err(B123dError::draft_angle(format!(
                    "draft_per_face angle [{idx}] must be strictly within (-90, 90), got {deg}"
                )));
            }
            angles_rad.push(deg * DEG2RAD);
        }

        let pull_dir = match pull_direction {
            Some(dir) => dir
                .try_normalized()
                .map_err(|err| B123dError::draft_angle(err.to_string()))?,
            None => neutral_plane.z_dir,
        };
        let faces_comp = pack_into_compound(faces)?;
        let raw_res = fillet_offset::ffi::make_draft_angle_per_face(
            base,
            faces_comp.as_occt(),
            &angles_rad,
            &pull_dir.to_array(),
            &neutral_plane.origin.to_array(),
            &neutral_plane.z_dir.to_array(),
            true,
        )
        .map_err(|err| B123dError::draft_angle(err.to_string()))?;

        let algo = AlgoResult::from_raw(raw_res);
        let mut out = Shape::from_raw_checked(algo.shape)
            .map_err(|err| B123dError::draft_angle(err.to_string()))?;
        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    // -----------------------------------------------------------------------
    // Shell / Hollow & 3D Offset (BRepOffsetAPI_MakeThickSolid / MakeOffsetShape)
    // -----------------------------------------------------------------------

    /// Hollow this 3D shape with wall `thickness` (positive outwards, negative
    /// inwards), removing `openings` (empty produces a watertight hollow solid).
    fn hollow(&self, openings: &[Face], thickness: f64) -> Result<Self> {
        let opts = ShellOptions::new(thickness).with_remove_internal_edges(false);
        self.shell(openings, &opts)
    }

    /// Hollow / shell this 3D shape using explicit [`ShellOptions`].
    ///
    /// When `openings` is empty, constructs a watertight hollow solid from the
    /// original and offset shells (matching upstream `Mixin3D.hollow`).
    fn shell(&self, openings: &[Face], options: &ShellOptions) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        if !options.thickness.is_finite() {
            return Err(B123dError::invalid_argument(
                "shell thickness must be finite",
            ));
        }
        if options.kind == Kind::Tangent {
            return Err(B123dError::invalid_argument(
                "Kind::Tangent is not supported for 3D shelling",
            ));
        }

        let openings_comp = pack_into_compound(openings)?;
        let raw_res = if options.simple && openings.is_empty() {
            fillet_offset::ffi::make_thick_solid_by_simple(base, options.thickness)
                .map_err(|err| B123dError::offset_failure(err.to_string()))?
        } else {
            fillet_offset::ffi::make_thick_solid_by_join(
                base,
                openings_comp.as_occt(),
                options.thickness,
                options.tolerance,
                offset_mode::SKIN,
                options.intersection,
                options.self_intersection,
                options.kind.to_occt_int() as u8,
                options.remove_internal_edges,
            )
            .map_err(|err| B123dError::offset_failure(err.to_string()))?
        };

        let algo = AlgoResult::from_raw(raw_res);
        let shell_shape = Shape::from_raw_checked(algo.shape)
            .map_err(|err| B123dError::offset_failure(err.to_string()))?;

        let mut out = if openings.is_empty() {
            // Watertight hollow solid bounded by outer and inner shells.
            let offset_shells = explore_typed(&shell_shape, ShapeType::Shell, Shell::try_from)?;
            let orig_shells = self.shells()?;
            if offset_shells.is_empty() || orig_shells.is_empty() {
                return Err(B123dError::offset_failure(
                    "shell produced no shells for watertight hollowing",
                ));
            }
            let ordered = if options.thickness > 0.0 {
                [offset_shells[0].as_ref(), orig_shells[0].as_ref()]
            } else {
                [orig_shells[0].as_ref(), offset_shells[0].as_ref()]
            };
            let shells_comp = pack_shape_refs_into_compound(&ordered)?;
            let solid_raw = brep_builder::make_solid_from_shells(shells_comp.as_occt())
                .map_err(|err| B123dError::offset_failure(err.to_string()))?;
            let fixed_raw = fillet_offset::ffi::shape_fix_shape(&solid_raw, 0.0, 0.0, 0.0)
                .map_err(|err| B123dError::offset_failure(err.to_string()))?;
            ensure_positive_solid_volume(Shape::from_raw_checked(fixed_raw)?)?
        } else {
            ensure_positive_solid_volume(unwrap_single_child_compound(shell_shape)?)?
        };

        // Guard against OCCT silently closing openings without offsetting (issue #1624).
        if options.thickness.abs() > TOLERANCE && !openings.is_empty() {
            let orig_vol = self.volume()?;
            let orig_face_count = self.faces()?.len();
            let new_face_count = explore_typed(&out, ShapeType::Face, Face::try_from)?.len();
            let new_vol = topo_ds::shape_volume_props(out.as_occt())
                .map_err(B123dError::occt)?
                .mass;
            if new_face_count == orig_face_count && (new_vol - orig_vol).abs() <= TOLERANCE {
                return Err(B123dError::offset_failure(
                    "shell failed: kernel returned an unshelled copy of the input solid",
                ));
            }
        }

        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    /// Compute a 3D offset solid of `self` by `thickness` (positive outwards,
    /// negative inwards) with optional `openings` and join `kind`.
    fn offset_3d(&self, openings: &[Face], thickness: f64, kind: Kind) -> Result<Self> {
        let opts = ShellOptions::new(thickness)
            .with_kind(kind)
            .with_remove_internal_edges(true);
        self.offset_3d_with_options(openings, &opts)
    }

    /// Compute a 3D offset solid using explicit [`ShellOptions`].
    ///
    /// Mirrors upstream `Mixin3D.offset_3d`: when `openings` is non-empty,
    /// delegates to `BRepOffsetAPI_MakeThickSolid`; when `openings` is empty,
    /// delegates to `BRepOffsetAPI_MakeOffsetShape` (or `MakeThickSolidByJoin`
    /// with empty closing faces) and normalizes solid orientation so volume is
    /// positive.
    fn offset_3d_with_options(&self, openings: &[Face], options: &ShellOptions) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        if !options.thickness.is_finite() {
            return Err(B123dError::invalid_argument(
                "offset_3d thickness must be finite",
            ));
        }
        if options.kind == Kind::Tangent {
            return Err(B123dError::invalid_argument(
                "Kind::Tangent is not supported for 3D offset",
            ));
        }

        let raw_res = if openings.is_empty() {
            if options.simple {
                fillet_offset::ffi::make_offset_shape_by_simple(base, options.thickness)
                    .map_err(|err| B123dError::offset_failure(err.to_string()))?
            } else {
                fillet_offset::ffi::make_offset_shape_by_join(
                    base,
                    options.thickness,
                    options.tolerance,
                    offset_mode::SKIN,
                    options.intersection,
                    options.self_intersection,
                    options.kind.to_occt_int() as u8,
                    options.remove_internal_edges,
                )
                .map_err(|err| B123dError::offset_failure(err.to_string()))?
            }
        } else {
            let openings_comp = pack_into_compound(openings)?;
            fillet_offset::ffi::make_thick_solid_by_join(
                base,
                openings_comp.as_occt(),
                options.thickness,
                options.tolerance,
                offset_mode::SKIN,
                options.intersection,
                options.self_intersection,
                options.kind.to_occt_int() as u8,
                options.remove_internal_edges,
            )
            .map_err(|err| B123dError::offset_failure(err.to_string()))?
        };

        let algo = AlgoResult::from_raw(raw_res);
        let raw_shape = Shape::from_raw_checked(algo.shape)
            .map_err(|err| B123dError::offset_failure(err.to_string()))?;
        let mut out = ensure_positive_solid_volume(unwrap_single_child_compound(raw_shape)?)?;

        if options.thickness.abs() > TOLERANCE && !openings.is_empty() {
            let orig_vol = self.volume()?;
            let orig_face_count = self.faces()?.len();
            let new_face_count = explore_typed(&out, ShapeType::Face, Face::try_from)?.len();
            let new_vol = topo_ds::shape_volume_props(out.as_occt())
                .map_err(B123dError::occt)?
                .mass;
            if new_face_count == orig_face_count && (new_vol - orig_vol).abs() <= TOLERANCE {
                return Err(B123dError::offset_failure(
                    "offset_3d failed: kernel returned an un-offset copy of the input solid",
                ));
            }
        }

        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    // -----------------------------------------------------------------------
    // Local drafted prismatic feature (BRepFeat_MakeDPrism)
    // -----------------------------------------------------------------------

    /// Add or subtract a local drafted prismatic feature (`BRepFeat_MakeDPrism`),
    /// mirroring upstream `Mixin3D.dprism`.
    #[allow(clippy::too_many_arguments)]
    fn dprism(
        &self,
        basis: Option<&Face>,
        profile: &Face,
        depth: Option<f64>,
        taper_deg: f64,
        up_to: Option<&Shape>,
        thru_all: bool,
        additive: bool,
    ) -> Result<Self> {
        let base = self.as_ref().try_as_occt()?;
        let prof_occt = profile.try_as_occt()?;
        let null_shape = Shape::null();
        let sk_occt = match basis {
            Some(f) => f.try_as_occt()?,
            None => null_shape.as_occt(),
        };
        let until_occt = match up_to {
            Some(s) => s.try_as_occt()?,
            None => null_shape.as_occt(),
        };
        let fuse_mode = if additive { 1 } else { 0 };
        let height = depth.unwrap_or(0.0);
        let eff_thru_all = thru_all || depth.is_none();

        let raw_res = brep_algo::ffi::brep_feat_make_dprism(
            base,
            prof_occt,
            sk_occt,
            taper_deg * DEG2RAD,
            fuse_mode,
            false,
            height,
            eff_thru_all,
            until_occt,
        )
        .map_err(|err| B123dError::sweep_failure(err.to_string()))?;

        let algo = AlgoResult::from_raw(raw_res);
        let mut out = Shape::from_raw_checked(algo.shape)?;
        out.with_meta_from(self.as_ref());
        Self::from_3d_result(out)
    }

    // -----------------------------------------------------------------------
    // Plane splitting (BRepAlgoAPI_Splitter)
    // -----------------------------------------------------------------------

    /// Split this 3D shape across `plane` and return the pieces selected by `keep`.
    ///
    /// - [`Keep::Top`]: solids on the `+plane.z_dir` side.
    /// - [`Keep::Bottom`]: solids on the `-plane.z_dir` side.
    /// - [`Keep::Both`] / [`Keep::All`]: all resulting solids (`top` followed by `bottom`).
    /// - [`Keep::Inside`] / [`Keep::Outside`]: returns [`B123dError::InvalidArgument`].
    fn split_by_plane(&self, plane: Plane, keep: Keep) -> Result<ShapeList<Solid>> {
        if matches!(keep, Keep::Inside | Keep::Outside) {
            return Err(B123dError::invalid_argument(format!(
                "{keep:?} is not valid for split_by_plane; use Top, Bottom, Both, or All"
            )));
        }
        let split = self.split_by_plane_sides(plane)?;
        Ok(match keep {
            Keep::Top => split.top,
            Keep::Bottom => split.bottom,
            Keep::Both => {
                let mut combined = ShapeList::with_capacity(split.top.len() + split.bottom.len());
                combined.extend(split.top);
                combined.extend(split.bottom);
                combined
            }
            Keep::All => split.all,
            Keep::Inside | Keep::Outside => unreachable!(),
        })
    }

    /// Split this 3D shape across `plane` and classify pieces into `top` (`+z_dir`),
    /// `bottom` (`-z_dir`), and `all`.
    fn split_by_plane_sides(&self, plane: Plane) -> Result<SplitResult> {
        let base = self.as_ref().try_as_occt()?;
        if self.as_ref().is_empty() {
            return Ok(SplitResult::default());
        }

        let bbox = self.bounding_box(None, false)?;
        let half_span = bbox.diagonal().max(1.0) * 2.0 + 10.0;
        let rel = bbox.center() - plane.origin;
        let cu = rel.dot(plane.x_dir);
        let cv = rel.dot(plane.y_dir);

        let surf = geom::geom_make_plane(
            plane.origin.to_array(),
            plane.z_dir.to_array(),
            plane.x_dir.to_array(),
        )
        .map_err(B123dError::occt)?;
        let cut_face = brep_builder::make_face_from_surface(
            &surf,
            cu - half_span,
            cu + half_span,
            cv - half_span,
            cv + half_span,
            TOLERANCE,
        )
        .map_err(B123dError::occt)?;

        let raw_res = brep_algo::ffi::brep_splitter(base, &cut_face, &BoolOpOptions::default())
            .map_err(|err| B123dError::boolean_failure(err.to_string()))?;
        let algo = AlgoResult::from_raw(raw_res);
        let res_shape = Shape::from_raw_checked(algo.shape)?;

        let pieces = explore_typed(&res_shape, ShapeType::Solid, Solid::try_from)?;
        let mut top = ShapeList::new();
        let mut bottom = ShapeList::new();
        let mut all = ShapeList::with_capacity(pieces.len());

        for mut piece in pieces {
            piece.with_meta_from(self.as_ref());
            let com = piece.center_of_mass()?;
            if com.signed_distance_from_plane(plane) >= 0.0 {
                top.push(piece.clone());
            } else {
                bottom.push(piece.clone());
            }
            all.push(piece);
        }

        Ok(SplitResult { top, bottom, all })
    }

    // -----------------------------------------------------------------------
    // Generative 3D solid feature contracts (extrude, revolve, loft, sweep)
    // -----------------------------------------------------------------------

    /// Extrude a planar or non-planar [`Face`] linearly along `direction` into a [`Solid`].
    fn extrude(profile: &Face, direction: impl VectorLike) -> Result<Solid> {
        Self::extrude_with_options(profile, &ExtrudeOptions::new(direction))
    }

    /// Extrude a [`Face`] into a [`Solid`] with explicit [`ExtrudeOptions`]
    /// (supporting single-sided, symmetric `both`, and tapered extrusions).
    fn extrude_with_options(profile: &Face, options: &ExtrudeOptions) -> Result<Solid> {
        let dir = options.direction;
        if !dir.x.is_finite()
            || !dir.y.is_finite()
            || !dir.z.is_finite()
            || dir.length() <= TOLERANCE
        {
            return Err(B123dError::invalid_argument(
                "extrude direction must be finite and have non-zero length",
            ));
        }

        if options.taper_deg.abs() <= TOLERANCE {
            if !options.both {
                return extrude_single_direction(profile, dir, options.copy);
            }
            // Symmetric straight extrusion: shift profile by -dir and extrude by 2 * dir.
            let shift_mat = [
                1.0, 0.0, 0.0, -dir.x, //
                0.0, 1.0, 0.0, -dir.y, //
                0.0, 0.0, 1.0, -dir.z, //
                0.0, 0.0, 0.0, 1.0, //
            ];
            let shifted_raw =
                brep_builder::transform_shape(profile.try_as_occt()?, &shift_mat, true)
                    .map_err(|err| B123dError::sweep_failure(err.to_string()))?;
            let shifted_face = Face::try_from(Shape::from_raw_checked(shifted_raw)?)?;
            return extrude_single_direction(&shifted_face, dir * 2.0, options.copy);
        }

        let pos = extrude_tapered_single(profile, dir, options.taper_deg)?;
        if !options.both {
            return Ok(pos);
        }
        let neg = extrude_tapered_single(profile, -dir, options.taper_deg)?;
        let fuse_opts = BoolOpOptions {
            simplify_result: true,
            ..BoolOpOptions::default()
        };
        let fused_raw = brep_algo::ffi::brep_fuse(pos.as_occt(), neg.as_occt(), &fuse_opts)
            .map_err(|err| B123dError::sweep_failure(err.to_string()))?;
        let algo = AlgoResult::from_raw(fused_raw);
        let shape = unwrap_single_child_compound(Shape::from_raw_checked(algo.shape)?)?;
        Solid::try_from(shape)
    }

    /// Revolve a [`Face`] around `axis` by `angle_deg` degrees into a [`Solid`].
    ///
    /// Negative angles are handled by reversing the revolution axis direction.
    fn revolve(profile: &Face, angle_deg: f64, axis: Axis) -> Result<Solid> {
        if !angle_deg.is_finite() || angle_deg.abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "revolve angle_deg must be finite and non-zero, got {angle_deg}"
            )));
        }
        let (eff_dir, eff_angle_deg) = if angle_deg < 0.0 {
            (-axis.direction, -angle_deg)
        } else {
            (axis.direction, angle_deg)
        };
        let raw = brep_builder::make_revol(
            profile.try_as_occt()?,
            &axis.position.to_array(),
            &eff_dir.to_array(),
            eff_angle_deg * DEG2RAD,
            true,
        )
        .map_err(|err| B123dError::sweep_failure(err.to_string()))?;
        let shape = unwrap_single_child_compound(Shape::from_raw_checked(raw)?)?;
        Solid::try_from(shape)
    }

    /// Build a lofted [`Solid`] through `sections` (`Wire`, `Edge`, `Vertex`, or
    /// single-wire `Face`) via `BRepOffsetAPI_ThruSections`.
    fn loft<S: AsRef<Shape>>(sections: &[S], options: &LoftOptions) -> Result<Solid> {
        if sections.len() < 2 {
            return Err(B123dError::invalid_argument(format!(
                "loft requires at least 2 sections, got {}",
                sections.len()
            )));
        }
        let mut normalized = Vec::with_capacity(sections.len());
        for (idx, sec) in sections.iter().enumerate() {
            let wires = extract_section_wires(sec.as_ref())?;
            if wires.len() != 1 {
                return Err(B123dError::invalid_argument(format!(
                    "loft section [{idx}] must have a single wire boundary, found {}",
                    wires.len()
                )));
            }
            normalized.push(wires.into_iter().next().unwrap());
        }
        let sections_comp = pack_shapes_into_compound(&normalized)?;
        let mut ffi_opts = options.to_ffi();
        ffi_opts.is_solid = true;

        let raw_res = fillet_offset::ffi::make_thru_sections(sections_comp.as_occt(), &ffi_opts)
            .map_err(|err| B123dError::sweep_failure(err.to_string()))?;
        let algo = AlgoResult::from_raw(raw_res);
        let shape = ensure_positive_solid_volume(unwrap_single_child_compound(
            Shape::from_raw_checked(algo.shape)?,
        )?)?;
        Solid::try_from(shape)
    }

    /// Sweep a single profile `section` (`Face`, `Wire`, or `Edge`) along `path`
    /// (`Wire` or `Edge`) into a [`Solid`].
    ///
    /// When `section` is a [`Face`] with inner hole wires, each wire is swept
    /// and the inner solids are subtracted from the outer swept solid.
    fn sweep<S: AsRef<Shape>, P: AsRef<Shape>>(
        section: &S,
        path: &P,
        options: &SweepOptions,
    ) -> Result<Solid> {
        let wires = extract_section_wires(section.as_ref())?;
        let mut solid_opts = *options;
        solid_opts.make_solid = true;

        if wires.len() == 1 {
            let swept = sweep_with_guide_shapes(&wires, path.as_ref(), None, &solid_opts)?;
            return Solid::try_from(ensure_positive_solid_volume(unwrap_single_child_compound(
                swept,
            )?)?);
        }

        // Face with inner hole wires: sweep each wire independently, then cut
        // the smaller-volume hole solids from the outer (largest-volume) solid.
        let mut solids = Vec::with_capacity(wires.len());
        for wire in &wires {
            let swept = sweep_with_guide_shapes(
                std::slice::from_ref(wire),
                path.as_ref(),
                None,
                &solid_opts,
            )?;
            let solid = Solid::try_from(ensure_positive_solid_volume(
                unwrap_single_child_compound(swept)?,
            )?)?;
            let vol = solid.volume()?;
            solids.push((vol, solid));
        }
        solids.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut outer = solids.remove(0).1;
        for (_, hole) in solids {
            let cut_raw = brep_algo::ffi::brep_cut(
                outer.as_occt(),
                hole.as_occt(),
                &BoolOpOptions::default(),
            )
            .map_err(|err| B123dError::sweep_failure(err.to_string()))?;
            let algo = AlgoResult::from_raw(cut_raw);
            outer = Solid::try_from(unwrap_single_child_compound(Shape::from_raw_checked(
                algo.shape,
            )?)?)?;
        }
        Ok(outer)
    }

    /// Sweep multiple cross-section profiles along `path` (`Wire` or `Edge`)
    /// into a [`Solid`].
    fn sweep_multi<S: AsRef<Shape>, P: AsRef<Shape>>(
        sections: &[S],
        path: &P,
        options: &SweepOptions,
    ) -> Result<Solid> {
        if sections.is_empty() {
            return Err(B123dError::invalid_argument(
                "sweep_multi requires at least one section",
            ));
        }
        let mut solid_opts = *options;
        solid_opts.make_solid = true;
        let swept = Self::sweep_with_guide(sections, path, None, &solid_opts)?;
        Solid::try_from(ensure_positive_solid_volume(unwrap_single_child_compound(
            swept,
        )?)?)
    }

    /// Low-level `BRepOffsetAPI_MakePipeShell` sweep supporting multiple
    /// sections, optional auxiliary guide spine or support surface, and solid
    /// or open shell output.
    fn sweep_with_guide<S: AsRef<Shape>, P: AsRef<Shape>>(
        sections: &[S],
        path: &P,
        aux_or_support: Option<&Shape>,
        options: &SweepOptions,
    ) -> Result<Shape> {
        let mut normalized = Vec::with_capacity(sections.len());
        for (idx, sec) in sections.iter().enumerate() {
            let wires = extract_section_wires(sec.as_ref())?;
            if wires.len() != 1 {
                return Err(B123dError::invalid_argument(format!(
                    "sweep_with_guide section [{idx}] must have a single boundary wire, found {}",
                    wires.len()
                )));
            }
            normalized.push(wires.into_iter().next().unwrap());
        }
        sweep_with_guide_shapes(&normalized, path.as_ref(), aux_or_support, options)
    }
}

// ---------------------------------------------------------------------------
// Direct Mixin3D implementation for Solid
// (Part and Compound reuse Mixin3D in Wave 2A-2 / Wave 2B)
// ---------------------------------------------------------------------------

impl Mixin3D for Solid {
    fn from_3d_result(shape: Shape) -> Result<Self> {
        let unwrapped = unwrap_single_child_compound(shape)?;
        Solid::try_from(unwrapped)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_occt_sys::brep_builder;

    fn make_test_box(dx: f64, dy: f64, dz: f64) -> Solid {
        let raw = brep_builder::make_box(dx, dy, dz).expect("make_box should succeed");
        Solid::from_raw_checked(raw).expect("make_box should return a valid Solid")
    }

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} to be within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn box_volume_center_of_mass_inertia_and_containment() {
        let bx = make_test_box(10.0, 20.0, 30.0);
        assert!(bx.is_valid());
        assert_eq!(bx.faces().unwrap().len(), 6);
        assert_eq!(bx.edges().unwrap().len(), 12);
        assert_eq!(bx.vertices().unwrap().len(), 8);
        assert_eq!(bx.shells().unwrap().len(), 1);
        assert_eq!(bx.solids().unwrap().len(), 1);

        let vol = bx.volume().unwrap();
        assert_close(vol, 6000.0, 1e-6);

        let com = bx.center_of_mass().unwrap();
        assert_close(com.x, 5.0, 1e-6);
        assert_close(com.y, 10.0, 1e-6);
        assert_close(com.z, 15.0, 1e-6);
        assert_eq!(
            bx.center(CenterOf::Mass).unwrap().round(5),
            Vector::new(5.0, 10.0, 15.0)
        );
        assert_eq!(
            bx.center(CenterOf::BoundingBox).unwrap().round(5),
            Vector::new(5.0, 10.0, 15.0)
        );
        assert!(bx.center(CenterOf::Geometry).is_err());

        // Central inertia of a cuboid (m = V = 6000):
        // Ixx = V/12 * (dy^2 + dz^2) = 500 * (400 + 900) = 650_000
        // Iyy = V/12 * (dx^2 + dz^2) = 500 * (100 + 900) = 500_000
        // Izz = V/12 * (dx^2 + dy^2) = 500 * (100 + 400) = 250_000
        let inertia = bx.matrix_of_inertia().unwrap();
        assert_close(inertia[0][0], 650_000.0, 1e-3);
        assert_close(inertia[1][1], 500_000.0, 1e-3);
        assert_close(inertia[2][2], 250_000.0, 1e-3);
        assert_close(inertia[0][1], 0.0, 1e-3);

        let principal = bx.principal_properties().unwrap();
        let moments = principal.moments();
        assert_close(moments[0], 650_000.0, 1e-3);
        assert_close(moments[1], 500_000.0, 1e-3);
        assert_close(moments[2], 250_000.0, 1e-3);

        assert!(bx.is_inside((5.0, 10.0, 15.0), TOLERANCE).unwrap());
        assert!(bx.is_inside((0.0, 0.0, 0.0), TOLERANCE).unwrap());
        assert!(!bx.is_inside((15.0, 10.0, 15.0), TOLERANCE).unwrap());
    }

    #[test]
    fn box_fillet_reduces_volume_analytically() {
        let bx = make_test_box(10.0, 10.0, 10.0);
        let edges = bx.edges().unwrap();
        assert_eq!(edges.len(), 12);

        // Fillet a single edge of length 10 with radius r = 1.
        // Volume removed from one 90-deg edge of length L is L * r^2 * (1 - pi/4).
        let r = 1.0;
        let filleted = bx.fillet(r, &edges[0..1]).unwrap();
        assert!(filleted.is_valid());
        let expected_vol = 1000.0 - 10.0 * r * r * (1.0 - std::f64::consts::FRAC_PI_4);
        assert_close(filleted.volume().unwrap(), expected_vol, 1e-3);

        // Excessive radius must return B123dError::FilletFailure.
        let bad = bx.fillet(50.0, &edges[0..1]);
        assert!(matches!(bad, Err(B123dError::FilletFailure(_))));
    }

    #[test]
    fn box_chamfer_symmetric_asymmetric_and_angle() {
        let bx = make_test_box(10.0, 10.0, 10.0);
        let edges = bx.edges().unwrap();

        // Symmetric chamfer on 1 edge of length 10 with d = 1 removes 0.5 * d^2 * 10 = 5.
        let ch_sym = bx.chamfer(1.0, &edges[0..1]).unwrap();
        assert!(ch_sym.is_valid());
        assert_close(ch_sym.volume().unwrap(), 995.0, 1e-3);

        // Asymmetric chamfer (d1 = 1, d2 = 2) on 1 edge removes 0.5 * d1 * d2 * 10 = 10.
        let ch_asym = bx.chamfer_asym(1.0, 2.0, &edges[0..1], &[]).unwrap();
        assert!(ch_asym.is_valid());
        assert_close(ch_asym.volume().unwrap(), 990.0, 1e-3);

        // Distance-angle chamfer (d = 1, angle = 45 deg) removes 0.5 * 1 * 1 * 10 = 5.
        let ch_ang = bx.chamfer_angle(1.0, 45.0, &edges[0..1], &[]).unwrap();
        assert!(ch_ang.is_valid());
        assert_close(ch_ang.volume().unwrap(), 995.0, 1e-3);
    }

    #[test]
    fn box_draft_side_faces_and_error_variant() {
        let bx = make_test_box(10.0, 10.0, 10.0);
        let faces = bx.faces().unwrap();

        // Select the 4 vertical side faces (face center z ~= 5.0).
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
        assert_eq!(side_faces.len(), 4);

        let angle_deg = 5.0;
        let drafted = bx.draft(&side_faces, Plane::XY, angle_deg).unwrap();
        assert!(drafted.is_valid());

        // Frustum of height h=10, bottom side a=10, top side b = 10 - 2*h*tan(5 deg)
        // (or + depending on OCCT sign convention; volume must match frustum formula).
        let delta = 2.0 * 10.0 * (angle_deg * DEG2RAD).tan();
        let a = 10.0;
        let b_in = a - delta;
        let b_out = a + delta;
        let vol_in = (10.0 / 3.0) * (a * a + b_in * b_in + a * b_in);
        let vol_out = (10.0 / 3.0) * (a * a + b_out * b_out + a * b_out);
        let actual_vol = drafted.volume().unwrap();
        assert!(
            (actual_vol - vol_in).abs() < 1e-2 || (actual_vol - vol_out).abs() < 1e-2,
            "drafted volume {actual_vol} did not match frustum volume ({vol_in} or {vol_out})"
        );

        // Drafting a face parallel to the neutral plane (top face) must return B123dError::DraftAngle.
        let top = top_face.expect("top face should exist");
        let err = bx.draft(&[top], Plane::XY, 5.0);
        assert!(
            matches!(err, Err(B123dError::DraftAngle(_))),
            "expected B123dError::DraftAngle, got {err:?}"
        );
    }

    #[test]
    fn box_shell_and_split_by_plane() {
        let bx = make_test_box(10.0, 10.0, 10.0);

        // Remove the top face (z == 10) and hollow inward by -1.0.
        // Remaining material: 10x10x10 - 8x8x9 = 1000 - 576 = 424.
        let top_face = bx
            .faces()
            .unwrap()
            .into_iter()
            .find(|f| {
                let props = topo_ds::shape_surface_props(f.as_occt()).unwrap();
                (props.center_of_mass[2] - 10.0).abs() < 1e-3
            })
            .expect("top face should exist");

        let shelled = bx.hollow(&[top_face], -1.0).unwrap();
        assert!(shelled.is_valid());
        assert_close(shelled.volume().unwrap(), 424.0, 1e-2);

        // Split the box at z = 5 with Plane::XY offset to z = 5.
        let mid_plane =
            Plane::from_normal(Vector::new(0.0, 0.0, 5.0), Vector::Z).expect("valid plane");
        let top_pieces = bx.split_by_plane(mid_plane, Keep::Top).unwrap();
        assert_eq!(top_pieces.len(), 1);
        assert_close(top_pieces[0].volume().unwrap(), 500.0, 1e-3);
        assert_close(top_pieces[0].center_of_mass().unwrap().z, 7.5, 1e-3);

        let bottom_pieces = bx.split_by_plane(mid_plane, Keep::Bottom).unwrap();
        assert_eq!(bottom_pieces.len(), 1);
        assert_close(bottom_pieces[0].volume().unwrap(), 500.0, 1e-3);
        assert_close(bottom_pieces[0].center_of_mass().unwrap().z, 2.5, 1e-3);
    }

    #[test]
    fn generative_extrude_revolve_loft_and_sweep() {
        // Build a 10x10 square face on z = 0.
        let pts = [
            0.0, 0.0, 0.0, //
            10.0, 0.0, 0.0, //
            10.0, 10.0, 0.0, //
            0.0, 10.0, 0.0, //
        ];
        let wire_raw = brep_builder::make_polygon(&pts, true).unwrap();
        let face_raw = brep_builder::make_face_from_wire(&wire_raw, true).unwrap();
        let face = Face::from_raw_checked(face_raw).unwrap();

        // Extrude by +Z = 5 -> volume = 500.
        let extruded = Solid::extrude(&face, (0.0, 0.0, 5.0)).unwrap();
        assert!(extruded.is_valid());
        assert_close(extruded.volume().unwrap(), 500.0, 1e-3);

        // Symmetric extrusion both=true by +Z = 5 -> total height 10 -> volume = 1000.
        let extruded_both = Solid::extrude_with_options(
            &face,
            &ExtrudeOptions::new((0.0, 0.0, 5.0)).with_both(true),
        )
        .unwrap();
        assert!(extruded_both.is_valid());
        assert_close(extruded_both.volume().unwrap(), 1000.0, 1e-3);

        // Revolve a 2x4 rectangle in XZ at x in [2, 4], z in [0, 4] by 360 deg around Z.
        // Volume = pi * (4^2 - 2^2) * 4 = 48 * pi.
        let rect_xz = [
            2.0, 0.0, 0.0, //
            4.0, 0.0, 0.0, //
            4.0, 0.0, 4.0, //
            2.0, 0.0, 4.0, //
        ];
        let r_wire = brep_builder::make_polygon(&rect_xz, true).unwrap();
        let r_face =
            Face::from_raw_checked(brep_builder::make_face_from_wire(&r_wire, true).unwrap())
                .unwrap();
        let revolved = Solid::revolve(&r_face, 360.0, Axis::Z).unwrap();
        assert!(revolved.is_valid());
        assert_close(
            revolved.volume().unwrap(),
            48.0 * std::f64::consts::PI,
            1e-2,
        );

        // Loft between a 10x10 square at z=0 and a 10x10 square at z=8 -> volume = 800.
        let pts_top = [
            0.0, 0.0, 8.0, //
            10.0, 0.0, 8.0, //
            10.0, 10.0, 8.0, //
            0.0, 10.0, 8.0, //
        ];
        let w1 = Wire::from_raw_checked(brep_builder::make_polygon(&pts, true).unwrap()).unwrap();
        let w2 =
            Wire::from_raw_checked(brep_builder::make_polygon(&pts_top, true).unwrap()).unwrap();
        let lofted = Solid::loft(&[w1.clone(), w2], &LoftOptions::new(true)).unwrap();
        assert!(lofted.is_valid());
        assert_close(lofted.volume().unwrap(), 800.0, 1e-3);

        // Sweep w1 along a straight edge from (0,0,0) to (0,0,6) -> volume = 600.
        let spine = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[0.0, 0.0, 6.0]).unwrap(),
        )
        .unwrap();
        let swept = Solid::sweep(&w1, &spine, &SweepOptions::new()).unwrap();
        assert!(swept.is_valid());
        assert_close(swept.volume().unwrap(), 600.0, 1e-3);
    }

    #[test]
    fn box_variable_fillet_and_offset_3d() {
        let bx = make_test_box(10.0, 10.0, 10.0);
        let edges = bx.edges().unwrap();

        // Variable fillet along one edge of length 10 (parameters [0, 10]) from r=0.5 to r=1.5.
        let bounds = geom::edge_curve_bounds(edges[0].as_occt()).unwrap();
        let var_filleted = bx
            .fillet_variable(
                &edges[0..1],
                &[&[(bounds[0], 0.5), (bounds[1], 1.5)]],
                FilletShape::Rational,
            )
            .unwrap();
        assert!(var_filleted.is_valid());
        assert!(var_filleted.volume().unwrap() < 1000.0);

        // Positive 3D offset (outward by +1.0 with sharp Intersection joins) -> 12x12x12 = 1728.
        let expanded = bx.offset_3d(&[], 1.0, Kind::Intersection).unwrap();
        assert!(expanded.is_valid());
        assert_close(expanded.volume().unwrap(), 1728.0, 1e-1);
    }
}
