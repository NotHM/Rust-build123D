//! 3D solid modeling operations for [`BuildPart`] and Algebra-mode shapes.
//!
//! Mirrors upstream `build123d/operations_part.py`, providing:
//!
//! - [`draft`] and [`draft_shape`]
//! - [`extrude`] and [`ExtrudeParams`]
//! - [`loft`] and [`LoftParams`]
//! - [`revolve`] and [`RevolveParams`]
//! - [`section`] and [`SectionParams`]
//! - [`thicken`] and [`ThickenParams`]
//! - [`project_workplane`]
//!
//! Every operation validates [`OperationKind`] against [`BuildPart`], consumes
//! pending faces/planes/sheets when explicit inputs are omitted in Builder mode,
//! and integrates outputs via [`Builder::add_to_context`] respecting [`Mode`].

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, Mode, ShapeType, Until};
use b123d_core::geometry::{Axis, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::{
    clean_if_enabled, extract_subshapes, make_compound_from_shapes, unpack_compound, ShapeInput,
};
use b123d_topology::sheet_utils::{face_center_normal, face_geom_type, material_offsets};
use b123d_topology::three_d::{ExtrudeOptions, LoftOptions, Mixin3D};
use b123d_topology::{
    Face, Part, Shape, ShapeHistory, SheetMetalParameters, Shell, Sketch, Solid, Wire,
};

use crate::common::builder::Builder;
use crate::common::types::{BuildPart, OperationKind};

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn validate_part_op(context: Option<&BuildPart>, op: OperationKind) -> Result<()> {
    if let Some(bp) = context {
        bp.validate_operation(op)?;
    }
    Ok(())
}

fn unwrap_to_solid(shape: Shape) -> Result<Solid> {
    if shape.is_empty() {
        return Err(B123dError::invalid_geometry("expected a non-empty Solid"));
    }
    if shape.shape_type() == ShapeType::Solid {
        return Solid::try_from(shape);
    }
    if shape.shape_type() == ShapeType::Compound {
        let children = unpack_compound(&shape)?;
        if children.len() == 1 {
            return unwrap_to_solid(children.into_iter().next().expect("single child"));
        }
    }
    let solids = extract_subshapes(&shape, ShapeType::Solid)?;
    if solids.len() == 1 {
        return Solid::try_from(solids.into_iter().next().expect("single solid"));
    }
    Solid::try_from(shape)
}

fn wrap_solids_as_part(solids: &[Solid]) -> Result<Part> {
    if solids.is_empty() {
        return Ok(Part::empty());
    }
    let shapes: Vec<Shape> = solids.iter().map(|s| s.as_shape().clone()).collect();
    let comp = make_compound_from_shapes(&shapes)?;
    Ok(Part(comp))
}

fn wire_bbox_center(wire: &Wire) -> Result<Vector> {
    Ok(wire.bounding_box(None, false)?.center())
}

fn faces_from_shape(shape: &Shape) -> Result<Vec<Face>> {
    if shape.is_empty() {
        return Ok(Vec::new());
    }
    if shape.shape_type() == ShapeType::Face {
        return Ok(vec![Face::try_from(shape.clone())?]);
    }
    extract_subshapes(shape, ShapeType::Face)?
        .into_iter()
        .map(Face::try_from)
        .collect()
}

fn round_point_key(p: Vector) -> (i64, i64, i64) {
    (
        (p.x * 1.0e6).round() as i64,
        (p.y * 1.0e6).round() as i64,
        (p.z * 1.0e6).round() as i64,
    )
}

/// Match `next_wires` to `prev_centers` minimizing total Euclidean distance.
/// Uses exact permutation search for small counts (`<= 7`) and greedy matching
/// otherwise to prevent factorial blow-up.
fn best_hole_assignment(prev_centers: &[Vector], next_wires: &[Wire]) -> Result<Vec<usize>> {
    let n = prev_centers.len();
    let next_centers: Vec<Vector> = next_wires
        .iter()
        .map(wire_bbox_center)
        .collect::<Result<Vec<_>>>()?;

    if n <= 7 {
        let mut perm: Vec<usize> = (0..n).collect();
        let mut best_perm = perm.clone();
        let mut best_cost = f64::INFINITY;
        permute_min_cost(
            0,
            &mut perm,
            prev_centers,
            &next_centers,
            &mut best_cost,
            &mut best_perm,
        );
        return Ok(best_perm);
    }

    // Greedy fallback for large hole counts.
    let mut used = vec![false; n];
    let mut assignment = Vec::with_capacity(n);
    for prev in prev_centers {
        let mut best_k = 0usize;
        let mut best_d = f64::INFINITY;
        for (k, next) in next_centers.iter().enumerate() {
            if !used[k] {
                let d = (*prev - *next).length();
                if d < best_d {
                    best_d = d;
                    best_k = k;
                }
            }
        }
        used[best_k] = true;
        assignment.push(best_k);
    }
    Ok(assignment)
}

fn permute_min_cost(
    start: usize,
    perm: &mut [usize],
    prev_centers: &[Vector],
    next_centers: &[Vector],
    best_cost: &mut f64,
    best_perm: &mut [usize],
) {
    if start == perm.len() {
        let cost: f64 = perm
            .iter()
            .enumerate()
            .map(|(j, &k)| (prev_centers[j] - next_centers[k]).length())
            .sum();
        if cost < *best_cost {
            *best_cost = cost;
            best_perm.copy_from_slice(perm);
        }
        return;
    }
    for i in start..perm.len() {
        perm.swap(start, i);
        permute_min_cost(
            start + 1,
            perm,
            prev_centers,
            next_centers,
            best_cost,
            best_perm,
        );
        perm.swap(start, i);
    }
}

fn fuse_solids(solids: &[Solid]) -> Result<Vec<Solid>> {
    if solids.len() <= 1 {
        return Ok(solids.to_vec());
    }
    let others: Vec<Shape> = solids[1..].iter().map(|s| s.as_shape().clone()).collect();
    let fused = solids[0].as_shape().fuse_many(&others)?;
    extract_subshapes(&fused, ShapeType::Solid)?
        .into_iter()
        .map(Solid::try_from)
        .collect()
}

// ---------------------------------------------------------------------------
// draft
// ---------------------------------------------------------------------------

/// Apply a draft angle (degrees) to `faces` of a standalone shape containing a
/// single [`Solid`].
pub fn draft_shape(
    shape: &Shape,
    faces: &[Face],
    neutral_plane: Plane,
    angle_deg: f64,
) -> Result<Part> {
    if faces.is_empty() {
        return Err(B123dError::invalid_argument(
            "draft requires at least one face",
        ));
    }
    for face in faces {
        let g = face_geom_type(face)?;
        if !matches!(g, GeomType::Plane | GeomType::Cylinder | GeomType::Cone) {
            return Err(B123dError::invalid_argument(format!(
                "Draft not supported on face with geometry: {g:?}"
            )));
        }
    }

    let solids = extract_subshapes(shape, ShapeType::Solid)?;
    if solids.len() != 1 {
        return Err(B123dError::invalid_argument(
            "Topological parent must be a single Solid",
        ));
    }
    let solid = Solid::try_from(solids.into_iter().next().expect("single solid"))?;
    let drafted = solid.draft(faces, neutral_plane, angle_deg)?;
    let mut part = wrap_solids_as_part(std::slice::from_ref(&drafted))?;
    part.0.with_meta_from(shape);
    Ok(part)
}

/// Apply a draft angle (degrees) to `faces` of `context.part_local`, replacing
/// the builder's active shape (matching upstream `operations_part.draft`).
pub fn draft(
    context: &mut BuildPart,
    faces: &[Face],
    neutral_plane: Plane,
    angle_deg: f64,
) -> Result<Part> {
    context.validate_operation(OperationKind::Draft)?;
    let before = context.part_local.as_shape().clone();
    let result = draft_shape(&before, faces, neutral_plane, angle_deg)?;
    context.add_to_context(&[result.as_shape().clone()], true, false, Mode::Replace)?;
    context.set_last_history(
        ShapeHistory::empty().with_inputs(vec![before], vec![result.as_shape().clone()]),
    );
    Ok(result)
}

// ---------------------------------------------------------------------------
// extrude
// ---------------------------------------------------------------------------

/// Options for [`extrude`], mirroring upstream `operations_part.extrude`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtrudeParams {
    pub amount: Option<f64>,
    pub dir: Option<Vector>,
    pub until: Option<Until>,
    pub target: Option<Shape>,
    pub both: bool,
    pub taper: f64,
    pub clean: bool,
    pub mode: Mode,
}

impl ExtrudeParams {
    /// Straight extrusion by `amount` along the face normal(s) with `Mode::Add`.
    #[inline]
    pub fn amount(amount: f64) -> Self {
        Self {
            amount: Some(amount),
            ..Self::default()
        }
    }

    #[inline]
    pub fn with_dir(mut self, dir: impl VectorLike) -> Self {
        self.dir = Some(dir.to_vector());
        self
    }

    #[inline]
    pub fn with_until(mut self, until: Until) -> Self {
        self.until = Some(until);
        self
    }

    #[inline]
    pub fn with_target(mut self, target: Shape) -> Self {
        self.target = Some(target);
        self
    }

    #[inline]
    pub fn with_both(mut self, both: bool) -> Self {
        self.both = both;
        self
    }

    #[inline]
    pub fn with_taper(mut self, taper_deg: f64) -> Self {
        self.taper = taper_deg;
        self
    }

    #[inline]
    pub fn with_clean(mut self, clean: bool) -> Self {
        self.clean = clean;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }
}

impl Default for ExtrudeParams {
    fn default() -> Self {
        Self {
            amount: None,
            dir: None,
            until: None,
            target: None,
            both: false,
            taper: 0.0,
            clean: true,
            mode: Mode::Add,
        }
    }
}

/// Extrude faces (or `context.pending_faces` when `to_extrude` is `None`) by
/// `params.amount` or `params.until` (supports [`Until::ThroughAll`]).
pub fn extrude(
    mut context: Option<&mut BuildPart>,
    to_extrude: Option<&[Face]>,
    params: &ExtrudeParams,
) -> Result<Part> {
    validate_part_op(context.as_deref(), OperationKind::Extrude)?;

    let (faces, mut face_planes): (Vec<Face>, Vec<Option<Plane>>) = match to_extrude {
        None => {
            let Some(bp) = context.as_deref_mut() else {
                return Err(B123dError::invalid_argument(
                    "A face or sketch must be provided",
                ));
            };
            if bp.pending_faces.is_empty() {
                return Err(B123dError::invalid_argument(
                    "A face or sketch must be provided",
                ));
            }
            let pending = std::mem::take(&mut bp.pending_faces);
            let mut planes: Vec<Option<Plane>> = std::mem::take(&mut bp.pending_face_planes)
                .into_iter()
                .map(Some)
                .collect();
            while planes.len() < pending.len() {
                planes.push(pending[planes.len()].geom_plane().ok());
            }
            (pending, planes)
        }
        Some(explicit) => {
            let faces = explicit.to_vec();
            let planes = faces.iter().map(|f| f.geom_plane().ok()).collect();
            (faces, planes)
        }
    };

    if let Some(dir_vec) = params.dir {
        let unit = dir_vec.try_normalized()?;
        face_planes = faces
            .iter()
            .map(|face| {
                let (center, _) = face_center_normal(face).unwrap_or((Vector::ZERO, unit));
                Plane::from_normal(center, unit).ok()
            })
            .collect();
    }

    if face_planes.len() != faces.len() || face_planes.iter().any(Option::is_none) {
        return Err(B123dError::invalid_argument(
            "dir must be provided when extruding non-planar faces",
        ));
    }

    let mut new_solids: Vec<Solid> = Vec::new();
    let dir_signs: &[f64] = if params.both { &[1.0, -1.0] } else { &[1.0] };

    for (face, plane_opt) in faces.iter().zip(face_planes) {
        let plane = plane_opt.expect("validated above");
        let (face_center, _) = face_center_normal(face).unwrap_or((plane.origin, plane.z_dir));

        for &sign in dir_signs {
            let distance = match params.amount {
                Some(d) => d,
                None => {
                    let Some(until) = params.until else {
                        return Err(B123dError::invalid_argument(
                            "Either amount or until must be provided",
                        ));
                    };
                    if until != Until::ThroughAll {
                        return Err(B123dError::NotImplemented(
                            "extrude with Until::{Next, Last, Previous, First} is not yet implemented",
                        ));
                    }
                    let target_shape = match params.target.as_ref() {
                        Some(t) => t,
                        None => match context.as_deref() {
                            Some(bp) if !bp.part_local.is_empty() => bp.part_local.as_shape(),
                            _ => {
                                return Err(B123dError::invalid_argument(
                                    "A target object must be provided",
                                ));
                            }
                        },
                    };
                    let ahead = Plane::from_normal(face_center, plane.z_dir * sign)?;
                    let inv = ahead.location().inverse();
                    let target_local = target_shape.moved(inv)?;
                    let face_local = face.as_shape().moved(inv)?;
                    let d = target_local.bounding_box()?.zmax - face_local.bounding_box()?.zmin;
                    if d <= TOLERANCE {
                        continue;
                    }
                    d
                }
            };

            let direction = plane.z_dir * (distance * sign);
            let opts = ExtrudeOptions::new(direction).with_taper_deg(params.taper);
            let solid = Solid::extrude_with_options(face, &opts)?;
            new_solids.push(solid);
        }
    }

    if params.both && new_solids.len() > 1 {
        new_solids = fuse_solids(&new_solids)?;
    }
    if params.clean {
        new_solids = new_solids
            .into_iter()
            .map(|s| s.clean())
            .collect::<Result<Vec<_>>>()?;
    }

    if let Some(bp) = context {
        let shapes: Vec<Shape> = new_solids.iter().map(|s| s.as_shape().clone()).collect();
        bp.add_to_context(&shapes, true, params.clean, params.mode)?;
    }

    wrap_solids_as_part(&new_solids)
}

// ---------------------------------------------------------------------------
// loft
// ---------------------------------------------------------------------------

/// Options for [`loft`], mirroring upstream `operations_part.loft`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoftParams {
    pub ruled: bool,
    pub clean: bool,
    pub mode: Mode,
}

impl LoftParams {
    #[inline]
    pub const fn new(ruled: bool) -> Self {
        Self {
            ruled,
            clean: true,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub const fn with_clean(mut self, clean: bool) -> Self {
        self.clean = clean;
        self
    }

    #[inline]
    pub const fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }
}

impl Default for LoftParams {
    fn default() -> Self {
        Self::new(false)
    }
}

/// Loft through cross-section shapes (`Vertex`, `Face`, `Wire`, or `Sketch`),
/// or through `context.pending_faces` when `sections` is `None`.
pub fn loft(
    mut context: Option<&mut BuildPart>,
    sections: Option<&[Shape]>,
    params: &LoftParams,
) -> Result<Part> {
    validate_part_op(context.as_deref(), OperationKind::Loft)?;

    let input_sections: Vec<Shape> = match sections {
        None => {
            let Some(bp) = context.as_deref_mut() else {
                return Err(B123dError::invalid_argument("No sections provided"));
            };
            if bp.pending_faces.is_empty() {
                return Err(B123dError::invalid_argument("No sections provided"));
            }
            let pending = std::mem::take(&mut bp.pending_faces);
            bp.pending_face_planes.clear();
            pending.into_iter().map(Shape::from).collect()
        }
        Some(list) => list.iter().filter(|s| !s.is_empty()).cloned().collect(),
    };

    if input_sections.is_empty() {
        return Ok(Part::empty());
    }

    // Validate Vertex placement: allowed only as first and/or last element.
    let len = input_sections.len();
    for (idx, sec) in input_sections.iter().enumerate() {
        if sec.shape_type() == ShapeType::Vertex && idx != 0 && idx != len - 1 {
            return Err(B123dError::invalid_argument(
                "Vertices must be the first, last, or first and last elements",
            ));
        }
    }

    let mut loft_wires: Vec<Shape> = Vec::new();
    let mut faces: Vec<Face> = Vec::new();

    for sec in &input_sections {
        match sec.shape_type() {
            ShapeType::Vertex => loft_wires.push(sec.clone()),
            ShapeType::Wire => loft_wires.push(sec.clone()),
            _ => {
                let sec_faces = faces_from_shape(sec)?;
                for face in sec_faces {
                    loft_wires.push(Shape::from(face.outer_wire()?));
                    faces.push(face);
                }
            }
        }
    }

    let hole_counts: Vec<usize> = faces
        .iter()
        .map(|f| Ok(f.inner_wires()?.len()))
        .collect::<Result<Vec<_>>>()?;
    let has_holes = hole_counts.iter().any(|&c| c > 0);
    if has_holes && hole_counts.iter().any(|&c| c != hole_counts[0]) {
        return Err(B123dError::invalid_argument(
            "All sections must have the same number of inner wires",
        ));
    }

    let mut hole_sequences: Vec<Vec<Wire>> = Vec::new();
    if has_holes && !faces.is_empty() {
        let first_inner = faces[0].inner_wires()?;
        hole_sequences = first_inner.into_iter().map(|w| vec![w]).collect();
        for face in &faces[1..] {
            let next_inner = face.inner_wires()?.into_vec();
            let prev_centers: Vec<Vector> = hole_sequences
                .iter()
                .map(|seq| wire_bbox_center(seq.last().expect("non-empty hole seq")))
                .collect::<Result<Vec<_>>>()?;
            let assignment = best_hole_assignment(&prev_centers, &next_inner)?;
            for (j, k) in assignment.into_iter().enumerate() {
                hole_sequences[j].push(next_inner[k].clone());
            }
        }
    }

    let loft_opts = LoftOptions::new(params.ruled);
    let mut new_solid = Solid::loft(&loft_wires, &loft_opts)?;

    if !hole_sequences.is_empty() {
        let mut hole_shapes: Vec<Shape> = Vec::with_capacity(hole_sequences.len());
        for seq in &hole_sequences {
            let seq_shapes: Vec<Shape> = seq.iter().map(|w| w.as_shape().clone()).collect();
            let hole_solid = Solid::loft(&seq_shapes, &loft_opts)?;
            hole_shapes.push(hole_solid.as_shape().clone());
        }
        let cut = new_solid.as_shape().cut_many(&hole_shapes)?;
        new_solid = unwrap_to_solid(cut)?;
    }

    // Attempt recovery if the lofted solid failed BRepCheck.
    if !new_solid.is_valid() {
        let mut recovery_faces: Vec<Face> = new_solid.faces()?.into_vec();
        for sec in &loft_wires {
            if sec.shape_type() == ShapeType::Wire {
                let w = Wire::try_from(sec.clone())?;
                if let Ok(cap) = Face::make_from_wire(&w, false) {
                    recovery_faces.push(cap);
                }
            }
        }
        let shell = Shell::sew_faces(&recovery_faces, TOLERANCE)?;
        new_solid = Solid::make_solid_from_shell(&shell)?;
        if params.clean {
            new_solid = new_solid.clean()?;
        }
        if !new_solid.is_valid() {
            return Err(B123dError::sweep_failure("Failed to create valid loft"));
        }
    }

    if params.clean {
        new_solid = new_solid.clean()?;
    }

    if let Some(bp) = context {
        bp.add_to_context(
            &[new_solid.as_shape().clone()],
            true,
            params.clean,
            params.mode,
        )?;
    }

    wrap_solids_as_part(&[new_solid])
}

// ---------------------------------------------------------------------------
// revolve
// ---------------------------------------------------------------------------

/// Options for [`revolve`], mirroring upstream `operations_part.revolve`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RevolveParams {
    pub axis: Axis,
    pub revolution_arc: f64,
    pub clean: bool,
    pub mode: Mode,
}

impl RevolveParams {
    #[inline]
    pub const fn new(axis: Axis, revolution_arc: f64) -> Self {
        Self {
            axis,
            revolution_arc,
            clean: true,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub const fn with_clean(mut self, clean: bool) -> Self {
        self.clean = clean;
        self
    }

    #[inline]
    pub const fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }
}

impl Default for RevolveParams {
    fn default() -> Self {
        Self::new(Axis::Z, 360.0)
    }
}

/// Revolve `profiles` (or `context.pending_faces` when `None`) about
/// `params.axis` by `params.revolution_arc` degrees.
pub fn revolve(
    mut context: Option<&mut BuildPart>,
    profiles: Option<&[Face]>,
    params: &RevolveParams,
) -> Result<Part> {
    validate_part_op(context.as_deref(), OperationKind::Revolve)?;

    let sign = if params.revolution_arc >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let rem = params.revolution_arc % (sign * 360.0);
    let angle = if rem.abs() <= TOLERANCE {
        sign * 360.0
    } else {
        rem
    };

    let profile_faces: Vec<Face> = match profiles {
        None => {
            let Some(bp) = context.as_deref_mut() else {
                return Err(B123dError::invalid_argument("No profiles provided"));
            };
            if bp.pending_faces.is_empty() {
                return Err(B123dError::invalid_argument("No profiles provided"));
            }
            bp.pending_face_planes.clear();
            std::mem::take(&mut bp.pending_faces)
        }
        Some(list) => list.to_vec(),
    };

    let mut new_solids = Vec::with_capacity(profile_faces.len());
    for face in &profile_faces {
        let mut solid = Solid::revolve(face, angle, params.axis)?;
        if params.clean {
            solid = solid.clean()?;
        }
        new_solids.push(solid);
    }

    if let Some(bp) = context {
        let shapes: Vec<Shape> = new_solids.iter().map(|s| s.as_shape().clone()).collect();
        bp.add_to_context(&shapes, true, params.clean, params.mode)?;
    }

    wrap_solids_as_part(&new_solids)
}

// ---------------------------------------------------------------------------
// section
// ---------------------------------------------------------------------------

/// Options for [`section`], mirroring upstream `operations_part.section`.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionParams {
    pub section_by: Vec<Plane>,
    pub height: f64,
    pub clean: bool,
    pub mode: Mode,
}

impl SectionParams {
    #[inline]
    pub fn by_plane(plane: Plane) -> Self {
        Self {
            section_by: vec![plane],
            ..Self::default()
        }
    }

    #[inline]
    pub fn by_planes(planes: Vec<Plane>) -> Self {
        Self {
            section_by: planes,
            ..Self::default()
        }
    }

    #[inline]
    pub fn with_height(mut self, height: f64) -> Self {
        self.height = height;
        self
    }

    #[inline]
    pub fn with_clean(mut self, clean: bool) -> Self {
        self.clean = clean;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }
}

impl Default for SectionParams {
    fn default() -> Self {
        Self {
            section_by: vec![Plane::xz()],
            height: 0.0,
            clean: true,
            mode: Mode::Private,
        }
    }
}

/// Slice `obj` (or `context.part_local` when `None`) with `params.section_by`
/// offset by `params.height`.
pub fn section(
    context: Option<&mut BuildPart>,
    obj: Option<&Shape>,
    params: &SectionParams,
) -> Result<Sketch> {
    validate_part_op(context.as_deref(), OperationKind::Section)?;

    let to_section: Shape = match obj {
        Some(s) => s.clone(),
        None => match context.as_deref() {
            Some(bp) if !bp.part_local.is_empty() => bp.part_local.as_shape().clone(),
            _ => return Err(B123dError::invalid_argument("No object to section")),
        },
    };

    if params.section_by.is_empty() {
        return Err(B123dError::invalid_argument(
            "Plane(s) must be provided to section by",
        ));
    }

    let bbox = to_section.bounding_box_with(None, false)?;
    let max_coord = [
        bbox.xmin, bbox.xmax, bbox.ymin, bbox.ymax, bbox.zmin, bbox.zmax,
    ]
    .into_iter()
    .map(f64::abs)
    .fold(0.0_f64, f64::max);
    let max_size = (max_coord + bbox.diagonal()).max(1.0);

    let mut new_objects: Vec<Shape> = Vec::new();
    for plane in &params.section_by {
        let shifted = Plane::from_normal(plane.origin + plane.z_dir * params.height, plane.z_dir)?;
        let cut_face = Face::make_rect(2.0 * max_size, 2.0 * max_size, &shifted)?;
        let inter = to_section.intersect(cut_face.as_shape())?;
        if !inter.is_empty() {
            let pieces = if inter.shape_type() == ShapeType::Compound {
                unpack_compound(&inter)?
            } else {
                vec![inter]
            };
            new_objects.extend(pieces.into_iter().filter(|s| !s.is_empty()));
        }
    }

    if let Some(bp) = context {
        bp.add_to_context(&new_objects, false, params.clean, params.mode)?;
    } else if params.clean {
        new_objects = new_objects
            .into_iter()
            .map(clean_if_enabled)
            .collect::<Result<Vec<_>>>()?;
    }

    if new_objects.is_empty() {
        return Ok(Sketch::empty());
    }
    Ok(Sketch(make_compound_from_shapes(&new_objects)?))
}

// ---------------------------------------------------------------------------
// thicken
// ---------------------------------------------------------------------------

/// Options for [`thicken`], mirroring upstream `operations_part.thicken`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThickenParams {
    pub amount: Option<f64>,
    pub normal_override: Option<Vector>,
    pub both: bool,
    pub clean: bool,
    pub sheet_parameters: Option<SheetMetalParameters>,
    pub mode: Mode,
}

impl ThickenParams {
    #[inline]
    pub fn amount(amount: f64) -> Self {
        Self {
            amount: Some(amount),
            ..Self::default()
        }
    }

    #[inline]
    pub fn for_sheet(parameters: SheetMetalParameters) -> Self {
        Self {
            sheet_parameters: Some(parameters),
            ..Self::default()
        }
    }

    #[inline]
    pub fn with_normal_override(mut self, normal: impl VectorLike) -> Self {
        self.normal_override = Some(normal.to_vector());
        self
    }

    #[inline]
    pub fn with_both(mut self, both: bool) -> Self {
        self.both = both;
        self
    }

    #[inline]
    pub fn with_clean(mut self, clean: bool) -> Self {
        self.clean = clean;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }
}

impl Default for ThickenParams {
    fn default() -> Self {
        Self {
            amount: None,
            normal_override: None,
            both: false,
            clean: true,
            sheet_parameters: None,
            mode: Mode::Add,
        }
    }
}

fn thicken_sheet(sheet: &Shell, parameters: &SheetMetalParameters) -> Result<Vec<Solid>> {
    parameters.validate()?;
    if sheet.faces()?.is_empty() {
        return Err(B123dError::invalid_argument(
            "Can't thicken an empty sheet Shell",
        ));
    }

    let thickness = parameters.thickness;
    let (inside, outside) = material_offsets(parameters);
    let material = if outside == 0.0 {
        Solid::thicken_surface(sheet.as_shape(), thickness, None)?
    } else if inside == 0.0 {
        Solid::thicken_surface(sheet.as_shape(), -thickness, None)?
    } else {
        let offset_shape = if sheet.as_shape().shape_type() == ShapeType::Face {
            Face::try_from(sheet.as_shape().clone())?
                .offset_3d(outside)?
                .as_shape()
                .clone()
        } else {
            sheet.offset_3d(outside)?.as_shape().clone()
        };
        Solid::thicken_surface(&offset_shape, thickness, None)?
    };

    if !material.is_valid() {
        return Err(B123dError::offset_failure(
            "Unable to create valid material from the sheet Shell",
        ));
    }
    Ok(vec![material])
}

/// Thicken faces, a sketch, a shell, or pending sheet-metal shells from a nested
/// [`BuildSheet`](crate::common::types::BuildSheet).
pub fn thicken(
    mut context: Option<&mut BuildPart>,
    to_thicken: Option<&Shape>,
    params: &ThickenParams,
) -> Result<Part> {
    validate_part_op(context.as_deref(), OperationKind::Thicken)?;

    let use_pending_sheets = to_thicken.is_none()
        && context.as_deref().is_some_and(|bp| {
            !bp.pending_sheets.is_empty()
                && (params.amount.is_none() || bp.pending_faces.is_empty())
        });
    let explicit_sheet = to_thicken
        .is_some_and(|s| matches!(s.shape_type(), ShapeType::Shell | ShapeType::Face))
        && params.sheet_parameters.is_some();
    let sheet_request = use_pending_sheets || explicit_sheet;

    if sheet_request && (params.normal_override.is_some() || params.both) {
        return Err(B123dError::invalid_argument(
            "normal_override and both aren't used when thickening a sheet Shell",
        ));
    }

    let mut new_solids: Vec<Solid> = Vec::new();
    let sheet_thickening = sheet_request;

    if use_pending_sheets {
        if params.amount.is_some() {
            return Err(B123dError::invalid_argument(
                "amount isn't used when thickening a BuildSheet",
            ));
        }
        if params.sheet_parameters.is_some() {
            return Err(B123dError::invalid_argument(
                "sheet_parameters is supplied by the pending BuildSheet",
            ));
        }
        let pending = std::mem::take(
            &mut context
                .as_deref_mut()
                .expect("checked above")
                .pending_sheets,
        );
        for item in &pending {
            new_solids.extend(thicken_sheet(&item.shell, &item.parameters)?);
        }
    } else if explicit_sheet {
        if params.amount.is_some() {
            return Err(B123dError::invalid_argument(
                "amount isn't used with sheet_parameters",
            ));
        }
        let raw = to_thicken.expect("checked above");
        let shell = if raw.shape_type() == ShapeType::Shell {
            Shell::try_from(raw.clone())?
        } else {
            Shell(raw.clone())
        };
        let sheet_params = params.sheet_parameters.expect("checked above");
        new_solids.extend(thicken_sheet(&shell, &sheet_params)?);
    } else {
        if params.sheet_parameters.is_some() {
            return Err(B123dError::invalid_argument(
                "sheet_parameters requires a sheet Shell",
            ));
        }
        let Some(amount) = params.amount else {
            return Err(B123dError::invalid_argument("An amount must be provided"));
        };

        let faces: Vec<Face> = match to_thicken {
            None => {
                let Some(bp) = context.as_deref_mut() else {
                    return Err(B123dError::invalid_argument(
                        "A face or sketch must be provided",
                    ));
                };
                if bp.pending_faces.is_empty() {
                    return Err(B123dError::invalid_argument(
                        "A face or sketch must be provided",
                    ));
                }
                bp.pending_face_planes.clear();
                std::mem::take(&mut bp.pending_faces)
            }
            Some(shape) => faces_from_shape(shape)?,
        };

        // Attempt to thicken connected faces as one shell when neither
        // `normal_override` nor `both` is requested and sewing keeps all face
        // normals facing their original sense.
        let mut thickened_as_shell = false;
        if params.normal_override.is_none() && !params.both && faces.len() > 1 {
            if let Ok(sewn) = Shell::sew_faces(&faces, TOLERANCE) {
                let mut orig_normals = std::collections::HashMap::with_capacity(faces.len());
                let mut ok = true;
                for f in &faces {
                    match face_center_normal(f) {
                        Ok((pt, n)) => {
                            orig_normals.insert(round_point_key(pt), n);
                        }
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    if let Ok(sewn_faces) = sewn.faces() {
                        if sewn_faces.len() == faces.len() {
                            for sf in sewn_faces.iter() {
                                match face_center_normal(sf) {
                                    Ok((pt, n)) => match orig_normals.get(&round_point_key(pt)) {
                                        Some(orig) if n.dot(*orig) > 0.0 => {}
                                        _ => {
                                            ok = false;
                                            break;
                                        }
                                    },
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                        } else {
                            ok = false;
                        }
                    } else {
                        ok = false;
                    }
                }
                if ok {
                    if let Ok(whole) = Solid::thicken_surface(sewn.as_shape(), amount, None) {
                        if whole.is_valid() {
                            new_solids.push(whole);
                            thickened_as_shell = true;
                        }
                    }
                }
            }
        }

        if !thickened_as_shell {
            let dir_signs: &[f64] = if params.both { &[1.0, -1.0] } else { &[1.0] };
            for face in &faces {
                let base_normal = match params.normal_override {
                    Some(n) => n.try_normalized()?,
                    None => face_center_normal(face)?.1,
                };
                for &sign in dir_signs {
                    let solid =
                        Solid::thicken_surface(face.as_shape(), amount, Some(base_normal * sign))?;
                    new_solids.push(solid);
                }
            }
        }
    }

    let effective_clean = !sheet_thickening && params.clean;
    if let Some(bp) = context {
        let shapes: Vec<Shape> = new_solids.iter().map(|s| s.as_shape().clone()).collect();
        bp.add_to_context(&shapes, true, effective_clean, params.mode)?;
    } else {
        if new_solids.len() > 1 {
            new_solids = fuse_solids(&new_solids)?;
        }
        if effective_clean {
            new_solids = new_solids
                .into_iter()
                .map(|s| s.clean())
                .collect::<Result<Vec<_>>>()?;
        }
    }

    wrap_solids_as_part(&new_solids)
}

// ---------------------------------------------------------------------------
// project_workplane
// ---------------------------------------------------------------------------

/// Return a workplane at `origin + projection_dir.normalized() * distance` with
/// `z_dir = projection_dir.normalized()` and `x_dir` given by projecting `x_dir`
/// onto that plane (upstream deprecated `project_workplane`).
pub fn project_workplane(
    context: Option<&BuildPart>,
    origin: impl VectorLike,
    x_dir: impl VectorLike,
    projection_dir: impl VectorLike,
    distance: f64,
) -> Result<Plane> {
    validate_part_op(context, OperationKind::ProjectWorkplane)?;

    let o = origin.to_vector();
    let proj_dir = projection_dir.to_vector().try_normalized()?;
    let raw_x = x_dir.to_vector().try_normalized()?;
    let projected_x = raw_x - proj_dir * raw_x.dot(proj_dir);
    if projected_x.length() <= TOLERANCE {
        return Err(B123dError::invalid_argument(
            "x_dir cannot be parallel to projection_dir",
        ));
    }

    let wp_origin = o + proj_dir * distance;
    Plane::new(wp_origin, Some(projected_x), proj_dir)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use b123d_core::enums::SheetSurface;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} to be within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    fn square_face(size: f64, plane: &Plane) -> Face {
        Face::make_rect(size, size, plane).unwrap()
    }

    #[test]
    fn extrude_pending_faces_both_and_through_all() {
        let mut bp = BuildPart::new();
        let f = square_face(10.0, &Plane::xy());
        bp.add_to_pending(&[Shape::from(f)], Some(Plane::xy()))
            .unwrap();

        extrude(Some(&mut bp), None, &ExtrudeParams::amount(5.0)).unwrap();
        assert!(bp.pending_faces.is_empty());
        assert_close(bp.part_local.volume(), 500.0, 1e-3);

        // Symmetric extrusion from explicit face adds/subtracts cleanly.
        let top_cut = square_face(4.0, &Plane::xy().offset(2.5));
        extrude(
            Some(&mut bp),
            Some(&[top_cut]),
            &ExtrudeParams::amount(5.0)
                .with_both(true)
                .with_mode(Mode::Subtract),
        )
        .unwrap();
        assert_close(bp.part_local.volume(), 500.0 - 16.0 * 5.0, 1e-2);

        // ThroughAll from bottom face through the remaining plate.
        let hole_face = square_face(2.0, &Plane::xy());
        let thru = extrude(
            Some(&mut bp),
            Some(&[hole_face]),
            &ExtrudeParams::default()
                .with_until(Until::ThroughAll)
                .with_dir((0.0, 0.0, 1.0))
                .with_mode(Mode::Private),
        )
        .unwrap();
        assert_close(thru.volume(), 20.0, 1e-2);
    }

    #[test]
    fn draft_part_and_error_checks() {
        let mut bp = BuildPart::new();
        let bx = Solid::make_box(10.0, 10.0, 10.0).unwrap();
        bp.add_to_context(&[Shape::from(bx)], true, false, Mode::Add)
            .unwrap();

        let side_faces: Vec<Face> = bp
            .part_local
            .faces()
            .into_iter()
            .filter(|f| {
                let (_, n) = face_center_normal(f).unwrap();
                n.z.abs() < 0.1
            })
            .collect();
        assert_eq!(side_faces.len(), 4);

        let drafted = draft(&mut bp, &side_faces, Plane::xy(), 5.0).unwrap();
        assert!((drafted.volume() - 1000.0).abs() > 1.0);
        assert_close(bp.part_local.volume(), drafted.volume(), 1e-4);

        let torus = Solid::make_torus(5.0, 1.0, 360.0).unwrap();
        let t_face = torus.faces().unwrap()[0].clone();
        assert!(draft_shape(torus.as_shape(), &[t_face], Plane::xy(), 5.0).is_err());
    }

    #[test]
    fn loft_pending_faces_and_vertices() {
        let mut bp = BuildPart::new();
        let f1 = square_face(10.0, &Plane::xy());
        let f2 = square_face(10.0, &Plane::xy().offset(8.0));
        bp.add_to_pending(&[Shape::from(f1), Shape::from(f2)], Some(Plane::xy()))
            .unwrap();

        loft(Some(&mut bp), None, &LoftParams::new(true)).unwrap();
        assert!(bp.pending_faces.is_empty());
        assert_close(bp.part_local.volume(), 800.0, 1e-2);

        // Middle vertex must be rejected.
        let v = b123d_topology::Vertex::new(0.0, 0.0, 4.0).unwrap();
        let err = loft(
            None,
            Some(&[
                Shape::from(square_face(4.0, &Plane::xy())),
                Shape::from(v),
                Shape::from(square_face(4.0, &Plane::xy().offset(8.0))),
            ]),
            &LoftParams::new(true),
        );
        assert!(err.is_err());
    }

    #[test]
    fn revolve_full_and_partial() {
        let mut bp = BuildPart::new();
        let rect = Face::make_polygon(
            &[
                (2.0, 0.0, 0.0),
                (4.0, 0.0, 0.0),
                (4.0, 0.0, 4.0),
                (2.0, 0.0, 4.0),
            ],
            None,
        )
        .unwrap();
        bp.add_to_pending(&[Shape::from(rect)], Some(Plane::xz()))
            .unwrap();

        revolve(Some(&mut bp), None, &RevolveParams::new(Axis::Z, 360.0)).unwrap();
        assert!(bp.pending_faces.is_empty());
        assert_close(bp.part_local.volume(), 48.0 * PI, 1e-1);
    }

    #[test]
    fn section_box_with_default_private_mode() {
        let mut bp = BuildPart::new();
        let bx = Solid::make_box_centered(10.0, 10.0, 10.0).unwrap();
        bp.add_to_context(&[Shape::from(bx)], true, false, Mode::Add)
            .unwrap();

        let cut = section(Some(&mut bp), None, &SectionParams::by_plane(Plane::xy())).unwrap();
        assert_close(cut.area(), 100.0, 1e-2);
        // Mode::Private leaves the solid untouched.
        assert_close(bp.part_local.volume(), 1000.0, 1e-3);
    }

    #[test]
    fn thicken_face_and_sheet_parameters() {
        let mut bp = BuildPart::new();
        let f = square_face(4.0, &Plane::xy());
        bp.add_to_pending(&[Shape::from(f.clone())], Some(Plane::xy()))
            .unwrap();

        thicken(Some(&mut bp), None, &ThickenParams::amount(2.0)).unwrap();
        assert!(bp.pending_faces.is_empty());
        assert_close(bp.part_local.volume(), 32.0, 1e-2);

        // Sheet-metal thickening with Mid surface offsets half thickness out and thickens t.
        let sheet = crate::ops::sheet::sew_sheet_faces(&[f]).unwrap();
        let params = SheetMetalParameters::new(2.0, Some(1.0), 0.5, SheetSurface::Mid).unwrap();
        let sheet_part = thicken(
            None,
            Some(sheet.as_shape()),
            &ThickenParams::for_sheet(params),
        )
        .unwrap();
        assert_close(sheet_part.volume(), 32.0, 1e-2);
        let bb = sheet_part.bounding_box();
        assert_close(bb.zmin, -1.0, 1e-2);
        assert_close(bb.zmax, 1.0, 1e-2);
    }

    #[test]
    fn project_workplane_projects_x_dir() {
        let wp = project_workplane(None, (1.0, 2.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0), 5.0)
            .unwrap();
        assert_close(wp.origin.x, 1.0, 1e-6);
        assert_close(wp.origin.y, 2.0, 1e-6);
        assert_close(wp.origin.z, 5.0, 1e-6);
        assert_close(wp.x_dir.x, 1.0, 1e-6);
        assert_close(wp.x_dir.z, 0.0, 1e-6);
        assert_close(wp.z_dir.z, 1.0, 1e-6);

        // Parallel x_dir and projection_dir must fail cleanly.
        assert!(
            project_workplane(None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 1.0)
                .is_err()
        );
    }
}
