//! Parametric 3D part objects for [`crate::BuildPart`] and [`crate::BuildSheet`].
//!
//! Mirrors upstream `build123d/objects_part.py`, implementing:
//!
//! - Primitive solids: [`BoxObj`], [`ConeObj`], [`CylinderObj`], [`SphereObj`],
//!   [`TorusObj`], [`WedgeObj`], [`EllipsoidObj`], and [`ConvexPolyhedronObj`]
//!   (using pure-Rust [`convex_hull_3d`] from `b123d_topology::one_d::curve_math`).
//! - Hole cutters: [`HoleObj`], [`CounterBoreHoleObj`], and
//!   [`CounterSinkHoleObj`] (defaulting to [`Mode::Subtract`] and automatically
//!   sizing through-holes from the active builder context when `depth` is `None`).
//!
//! Every object supports [`Align3D`] alignment and [`Rotation`] (alignment
//! first, rotation second, matching upstream `BasePartObject`), exposes a direct
//! Algebra-mode constructor (`build()`), and implements [`BuilderObject<B>`] for
//! both [`crate::BuildPart`] and [`crate::BuildSheet`] via [`PART_APPLIES_TO`].

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::{Align, Align3D, Mode, ShapeType};
use b123d_core::geometry::{AlignLike, Location, Plane, Rotation, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::one_d::curve_math::convex_hull_3d;
use b123d_topology::shape_core::{extract_subshapes, unpack_compound, ShapeInput};
use b123d_topology::three_d::Mixin3D;
use b123d_topology::{Face, Shape, Shell, Solid, Wire};

use crate::common::builder::{place_shapes_at_locations, Builder, BuilderObject};
use crate::common::types::{validate_object_for_tag, BuilderTag, PART_APPLIES_TO};

/// Default centered 3D alignment `(Center, Center, Center)`.
pub const DEFAULT_ALIGN_3D: Align3D = (
    Some(Align::Center),
    Some(Align::Center),
    Some(Align::Center),
);

/// No-op 3D alignment `(None, None, None)`.
pub const NO_ALIGN_3D: Align3D = (None, None, None);

// ---------------------------------------------------------------------------
// Internal helpers (mirrors upstream BasePartObject & _BaseHole)
// ---------------------------------------------------------------------------

#[inline]
fn to_align_3d(align: impl AlignLike) -> Align3D {
    let [ax, ay, az] = align.to_align3();
    (Some(ax), Some(ay), Some(az))
}

fn apply_align_and_rotation(mut solid: Solid, rotation: Rotation, align: Align3D) -> Result<Solid> {
    let [ax, ay, az] = align.to_align3();
    if ax != Align::None || ay != Align::None || az != Align::None {
        let bbox = solid.bounding_box(None, false)?;
        let offset = bbox.to_align_offset(align);
        if offset.length_squared() > 0.0 {
            let moved = solid.as_shape().moved(Location::from_position(offset))?;
            solid = unwrap_to_solid(moved)?;
        }
    }

    if rotation != Rotation::default() {
        let rotated = solid.as_shape().moved(rotation)?;
        solid = unwrap_to_solid(rotated)?;
    }

    Ok(solid)
}

fn unwrap_to_solid(shape: Shape) -> Result<Solid> {
    if shape.is_empty() {
        return Err(B123dError::invalid_geometry(
            "part object produced an empty shape",
        ));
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

fn fuse_cutters(base: Solid, cutters: &[Solid]) -> Result<Solid> {
    if cutters.is_empty() {
        return Ok(base);
    }
    let others: Vec<Shape> = cutters.iter().map(|s| s.as_shape().clone()).collect();
    let fused = base.as_shape().fuse_many(&others)?;
    unwrap_to_solid(fused)
}

fn check_point_angle(point_angle: Option<f64>, depth: Option<f64>) -> Result<()> {
    let Some(angle) = point_angle else {
        return Ok(());
    };
    if depth.is_none() {
        return Err(B123dError::invalid_argument(
            "A drill point needs a blind hole: provide a depth",
        ));
    }
    if !angle.is_finite() || angle <= 0.0 || angle >= 180.0 {
        return Err(B123dError::invalid_argument(format!(
            "point_angle must be between 0 and 180 degrees, not {angle}"
        )));
    }
    Ok(())
}

fn ensure_positive_depth(depth: f64, name: &str) -> Result<f64> {
    if !depth.is_finite() || depth <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "{name} depth must be finite and > 0, got {depth}"
        )));
    }
    Ok(depth)
}

fn drill_point(radius: f64, depth: f64, point_angle_deg: f64) -> Result<Solid> {
    let cone_height = radius / (0.5 * point_angle_deg * DEG2RAD).tan();
    let plane = Plane::from_normal(Vector::new(0.0, 0.0, -depth), Vector::new(0.0, 0.0, -1.0))?;
    Solid::make_cone_on_plane(radius, 0.0, cone_height, plane, 360.0)
}

fn through_hole_depth<B: Builder>(builder: &B) -> Result<f64> {
    let active = builder.active_shape();
    if active.is_empty() {
        return Err(B123dError::invalid_argument("No depth provided"));
    }
    let part_origin = active.bounding_box()?.center();
    let origin_distance = builder
        .effective_locations()
        .iter()
        .map(|loc| (part_origin - loc.position).length())
        .fold(0.0_f64, f64::max);
    let depth = builder.max_dimension() + origin_distance;
    if !depth.is_finite() || depth <= TOLERANCE {
        return Err(B123dError::invalid_argument(
            "Unable to determine a positive through-hole depth from builder context",
        ));
    }
    Ok(depth)
}

fn add_hole_to_builder<B: Builder, H: BuilderObject<B, Built = Solid>>(
    hole: &H,
    explicit_depth: Option<f64>,
    build_with_depth: impl FnOnce(f64) -> Result<Solid>,
    builder: &mut B,
    mode: Mode,
) -> Result<Solid> {
    validate_object_for_tag(hole.object_name(), H::APPLIES_TO, builder.tag())?;
    let effective_depth = match explicit_depth {
        Some(d) => ensure_positive_depth(d, hole.object_name())?,
        None => through_hole_depth(builder)?,
    };
    let built = build_with_depth(effective_depth)?;
    if mode != Mode::Private {
        let locs = builder.effective_locations();
        let placed = place_shapes_at_locations(&[built.as_shape().clone()], &locs)?;
        builder.add_to_context(&placed, true, hole.should_clean(), mode)?;
    }
    Ok(built)
}

// ---------------------------------------------------------------------------
// Primitive Part Objects
// ---------------------------------------------------------------------------

/// Axis-aligned box part object (upstream `Box`).
///
/// `length` is along X, `width` along Y, and `height` along Z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxObj {
    pub length: f64,
    pub width: f64,
    pub height: f64,
    pub rotation: Rotation,
    pub align: Align3D,
    pub mode: Mode,
}

impl BoxObj {
    /// Create a centered [`BoxObj`] with `Mode::Add`.
    #[inline]
    pub fn new(length: f64, width: f64, height: f64) -> Self {
        Self {
            length,
            width,
            height,
            rotation: Rotation::default(),
            align: DEFAULT_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the aligned and rotated [`Solid`] directly (Algebra mode).
    pub fn build(&self) -> Result<Solid> {
        let solid = Solid::make_box(self.length, self.width, self.height)?;
        apply_align_and_rotation(solid, self.rotation, self.align)
    }
}

impl<B: Builder> BuilderObject<B> for BoxObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Box"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Cone or frustum part object (upstream `Cone`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConeObj {
    pub bottom_radius: f64,
    pub top_radius: f64,
    pub height: f64,
    pub arc_size: f64,
    pub rotation: Rotation,
    pub align: Align3D,
    pub mode: Mode,
}

impl ConeObj {
    /// Create a centered full 360° [`ConeObj`] with `Mode::Add`.
    #[inline]
    pub fn new(bottom_radius: f64, top_radius: f64, height: f64) -> Self {
        Self {
            bottom_radius,
            top_radius,
            height,
            arc_size: 360.0,
            rotation: Rotation::default(),
            align: DEFAULT_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_arc_size(mut self, arc_size: f64) -> Self {
        self.arc_size = arc_size;
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the aligned and rotated [`Solid`] directly (Algebra mode).
    pub fn build(&self) -> Result<Solid> {
        let solid = Solid::make_cone(
            self.bottom_radius,
            self.top_radius,
            self.height,
            self.arc_size,
        )?;
        apply_align_and_rotation(solid, self.rotation, self.align)
    }
}

impl<B: Builder> BuilderObject<B> for ConeObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Cone"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Cylinder part object (upstream `Cylinder`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CylinderObj {
    pub radius: f64,
    pub height: f64,
    pub arc_size: f64,
    pub rotation: Rotation,
    pub align: Align3D,
    pub mode: Mode,
}

impl CylinderObj {
    /// Create a centered full 360° [`CylinderObj`] with `Mode::Add`.
    #[inline]
    pub fn new(radius: f64, height: f64) -> Self {
        Self {
            radius,
            height,
            arc_size: 360.0,
            rotation: Rotation::default(),
            align: DEFAULT_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_arc_size(mut self, arc_size: f64) -> Self {
        self.arc_size = arc_size;
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the aligned and rotated [`Solid`] directly (Algebra mode).
    pub fn build(&self) -> Result<Solid> {
        let solid = Solid::make_cylinder(self.radius, self.height, self.arc_size)?;
        apply_align_and_rotation(solid, self.rotation, self.align)
    }
}

impl<B: Builder> BuilderObject<B> for CylinderObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Cylinder"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Sphere part object (upstream `Sphere`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereObj {
    pub radius: f64,
    pub arc_size: f64,
    pub rotation: Rotation,
    pub align: Align3D,
    pub mode: Mode,
}

impl SphereObj {
    /// Create a centered full 360° [`SphereObj`] with `Mode::Add`.
    #[inline]
    pub fn new(radius: f64) -> Self {
        Self {
            radius,
            arc_size: 360.0,
            rotation: Rotation::default(),
            align: DEFAULT_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_arc_size(mut self, arc_size: f64) -> Self {
        self.arc_size = arc_size;
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the aligned and rotated [`Solid`] directly (Algebra mode).
    pub fn build(&self) -> Result<Solid> {
        let solid = Solid::make_sphere(self.radius, self.arc_size)?;
        apply_align_and_rotation(solid, self.rotation, self.align)
    }
}

impl<B: Builder> BuilderObject<B> for SphereObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Sphere"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Torus part object (upstream `Torus`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorusObj {
    pub major_radius: f64,
    pub minor_radius: f64,
    pub major_angle: f64,
    pub rotation: Rotation,
    pub align: Align3D,
    pub mode: Mode,
}

impl TorusObj {
    /// Create a centered full 360° [`TorusObj`] with `Mode::Add`.
    #[inline]
    pub fn new(major_radius: f64, minor_radius: f64) -> Self {
        Self {
            major_radius,
            minor_radius,
            major_angle: 360.0,
            rotation: Rotation::default(),
            align: DEFAULT_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_major_angle(mut self, major_angle: f64) -> Self {
        self.major_angle = major_angle;
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the aligned and rotated [`Solid`] directly (Algebra mode).
    pub fn build(&self) -> Result<Solid> {
        let solid = Solid::make_torus(self.major_radius, self.minor_radius, self.major_angle)?;
        apply_align_and_rotation(solid, self.rotation, self.align)
    }
}

impl<B: Builder> BuilderObject<B> for TorusObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Torus"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Wedge parameterization: either OCCT's right angular wedge `(dx, dy, dz, ltx)`
/// or upstream's general 7-parameter truncated wedge `(xsize, ysize, zsize, xmin, zmin, xmax, zmax)`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum WedgeSpec {
    RightAngular {
        dx: f64,
        dy: f64,
        dz: f64,
        ltx: f64,
    },
    Bounded {
        xsize: f64,
        ysize: f64,
        zsize: f64,
        xmin: f64,
        zmin: f64,
        xmax: f64,
        zmax: f64,
    },
}

/// Wedge part object (upstream `Wedge`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WedgeObj {
    spec: WedgeSpec,
    pub rotation: Rotation,
    pub align: Align3D,
    pub mode: Mode,
}

impl WedgeObj {
    /// Create a centered right angular [`WedgeObj`] backed by [`Solid::make_wedge`].
    #[inline]
    pub fn new(dx: f64, dy: f64, dz: f64, ltx: f64) -> Self {
        Self {
            spec: WedgeSpec::RightAngular { dx, dy, dz, ltx },
            rotation: Rotation::default(),
            align: DEFAULT_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    /// Create a centered general [`WedgeObj`] defined by near face `(0..xsize, 0..zsize)`
    /// at `y = 0` and far face `(xmin..xmax, zmin..zmax)` at `y = ysize`.
    #[inline]
    pub fn from_bounds(
        xsize: f64,
        ysize: f64,
        zsize: f64,
        xmin: f64,
        zmin: f64,
        xmax: f64,
        zmax: f64,
    ) -> Self {
        Self {
            spec: WedgeSpec::Bounded {
                xsize,
                ysize,
                zsize,
                xmin,
                zmin,
                xmax,
                zmax,
            },
            rotation: Rotation::default(),
            align: DEFAULT_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the aligned and rotated [`Solid`] directly (Algebra mode).
    pub fn build(&self) -> Result<Solid> {
        let solid = match self.spec {
            WedgeSpec::RightAngular { dx, dy, dz, ltx } => Solid::make_wedge(dx, dy, dz, ltx)?,
            WedgeSpec::Bounded {
                xsize,
                ysize,
                zsize,
                xmin,
                zmin,
                xmax,
                zmax,
            } => build_bounded_wedge(xsize, ysize, zsize, xmin, zmin, xmax, zmax)?,
        };
        apply_align_and_rotation(solid, self.rotation, self.align)
    }
}

fn build_bounded_wedge(
    xsize: f64,
    ysize: f64,
    zsize: f64,
    xmin: f64,
    zmin: f64,
    xmax: f64,
    zmax: f64,
) -> Result<Solid> {
    if !xsize.is_finite()
        || !ysize.is_finite()
        || !zsize.is_finite()
        || xsize <= 0.0
        || ysize <= 0.0
        || zsize <= 0.0
    {
        return Err(B123dError::invalid_argument(
            "xsize, ysize & zsize must all be finite and greater than zero",
        ));
    }
    if !xmin.is_finite()
        || !xmax.is_finite()
        || !zmin.is_finite()
        || !zmax.is_finite()
        || xmax < xmin
        || zmax < zmin
    {
        return Err(B123dError::invalid_argument(
            "Wedge far face bounds must be finite with xmax >= xmin and zmax >= zmin",
        ));
    }

    let n0 = Vector::new(0.0, 0.0, 0.0);
    let n1 = Vector::new(xsize, 0.0, 0.0);
    let n2 = Vector::new(xsize, 0.0, zsize);
    let n3 = Vector::new(0.0, 0.0, zsize);

    let f0 = Vector::new(xmin, ysize, zmin);
    let f1 = Vector::new(xmax, ysize, zmin);
    let f2 = Vector::new(xmax, ysize, zmax);
    let f3 = Vector::new(xmin, ysize, zmax);

    let quads = [
        [n0, n1, n2, n3], // near face (y = 0)
        [f0, f3, f2, f1], // far face (y = ysize)
        [n0, f0, f1, n1], // bottom face
        [n1, f1, f2, n2], // right face
        [n2, f2, f3, n3], // top face
        [n3, f3, f0, n0], // left face
    ];

    let mut faces = Vec::with_capacity(6);
    for quad in &quads {
        let mut verts: Vec<Vector> = Vec::with_capacity(4);
        for &pt in quad {
            if verts
                .iter()
                .all(|prev| (*prev - pt).length_squared() > TOLERANCE * TOLERANCE)
            {
                verts.push(pt);
            }
        }
        if verts.len() >= 3 {
            let wire = Wire::make_polygon(&verts, true)?;
            faces.push(Face::make_from_wire(&wire, true)?);
        }
    }

    let shell = Shell::sew_faces(&faces, TOLERANCE)?;
    Solid::make_solid_from_shell(&shell)?.clean()
}

impl<B: Builder> BuilderObject<B> for WedgeObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Wedge"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Ellipsoid part object backed by [`Solid::make_ellipsoid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipsoidObj {
    pub rx: f64,
    pub ry: f64,
    pub rz: f64,
    pub rotation: Rotation,
    pub align: Align3D,
    pub mode: Mode,
}

impl EllipsoidObj {
    /// Create a centered [`EllipsoidObj`] with semi-axes `(rx, ry, rz)` and `Mode::Add`.
    #[inline]
    pub fn new(rx: f64, ry: f64, rz: f64) -> Self {
        Self {
            rx,
            ry,
            rz,
            rotation: Rotation::default(),
            align: DEFAULT_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the aligned and rotated [`Solid`] directly (Algebra mode).
    pub fn build(&self) -> Result<Solid> {
        let solid = Solid::make_ellipsoid(self.rx, self.ry, self.rz)?;
        apply_align_and_rotation(solid, self.rotation, self.align)
    }
}

impl<B: Builder> BuilderObject<B> for EllipsoidObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Ellipsoid"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Convex polyhedron constructed from the 3D convex hull of `points`
/// (upstream `ConvexPolyhedron`, replacing `scipy.spatial.ConvexHull` with
/// pure-Rust [`convex_hull_3d`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexPolyhedronObj {
    pub points: Vec<Vector>,
    pub rotation: Rotation,
    pub align: Align3D,
    pub mode: Mode,
}

impl ConvexPolyhedronObj {
    /// Create a [`ConvexPolyhedronObj`] defaulting to `Align::None` and `Mode::Add`.
    pub fn new<I, P>(points: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        Self {
            points: points.into_iter().map(|p| p.to_vector()).collect(),
            rotation: Rotation::default(),
            align: NO_ALIGN_3D,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the convex hull [`Solid`] directly (Algebra mode).
    pub fn build(&self) -> Result<Solid> {
        let coords: Vec<[f64; 3]> = self.points.iter().map(|v| v.to_array()).collect();
        let hull = convex_hull_3d(&coords)?;

        let mut faces = Vec::with_capacity(hull.faces.len());
        for &[i0, i1, i2] in &hull.faces {
            let tri = [
                Vector::from(hull.vertices[i0]),
                Vector::from(hull.vertices[i1]),
                Vector::from(hull.vertices[i2]),
            ];
            let wire = Wire::make_polygon(&tri, true)?;
            faces.push(Face::make_from_wire(&wire, true)?);
        }

        let shell = Shell::sew_faces(&faces, TOLERANCE)?;
        let solid = Solid::make_solid_from_shell(&shell)?.clean()?;
        apply_align_and_rotation(solid, self.rotation, self.align)
    }
}

impl<B: Builder> BuilderObject<B> for ConvexPolyhedronObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "ConvexPolyhedron"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Hole Cutter Objects (upstream _BaseHole, Hole, CounterBoreHole, CounterSinkHole)
// ---------------------------------------------------------------------------

/// Cylindrical hole cutter (upstream `Hole`).
///
/// Defaults to [`Mode::Subtract`]. When `depth` is `None`, the through-hole
/// depth is computed automatically from the active builder in [`BuilderObject::add_to`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoleObj {
    pub radius: f64,
    pub depth: Option<f64>,
    pub point_angle: Option<f64>,
    pub align: Option<Align3D>,
    pub mode: Mode,
}

impl HoleObj {
    /// Create a [`HoleObj`] with default `Mode::Subtract`.
    #[inline]
    pub fn new(radius: f64, depth: Option<f64>) -> Self {
        Self {
            radius,
            depth,
            point_angle: None,
            align: None,
            mode: Mode::Subtract,
        }
    }

    #[inline]
    pub fn with_depth(mut self, depth: f64) -> Self {
        self.depth = Some(depth);
        self
    }

    #[inline]
    pub fn with_point_angle(mut self, point_angle: f64) -> Self {
        self.point_angle = Some(point_angle);
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = Some(to_align_3d(align));
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    fn build_with_depth(&self, depth: f64, is_through: bool) -> Result<Solid> {
        check_point_angle(self.point_angle, self.depth)?;
        let depth = ensure_positive_depth(depth, "Hole")?;
        let hole_depth = 2.0 * depth;
        let down = Vector::new(0.0, 0.0, -1.0);

        let (solid, default_align) = if let Some(pa) = self.point_angle {
            let half_depth = hole_depth * 0.5;
            let plane = Plane::from_normal(Vector::new(0.0, 0.0, half_depth), down)?;
            let cyl = Solid::make_cylinder_on_plane(self.radius, hole_depth, plane, 360.0)?;
            let cone = drill_point(self.radius, half_depth, pa)?;
            (fuse_cutters(cyl, &[cone])?, NO_ALIGN_3D)
        } else {
            let start_z = if is_through { hole_depth * 0.5 } else { 0.0 };
            let plane = Plane::from_normal(Vector::new(0.0, 0.0, start_z), down)?;
            let cyl = Solid::make_cylinder_on_plane(self.radius, hole_depth, plane, 360.0)?;
            (cyl, DEFAULT_ALIGN_3D)
        };

        let eff_align = self.align.unwrap_or(default_align);
        apply_align_and_rotation(solid, Rotation::default(), eff_align)
    }

    /// Construct the hole cutter [`Solid`] directly (requires `depth` to be `Some`).
    pub fn build(&self) -> Result<Solid> {
        let Some(depth) = self.depth else {
            return Err(B123dError::invalid_argument("No depth provided"));
        };
        self.build_with_depth(depth, false)
    }

    /// Build and integrate this hole into `builder` using `self.mode` (defaults to [`Mode::Subtract`]).
    #[inline]
    pub fn apply_to<B: Builder>(&self, builder: &mut B) -> Result<Solid> {
        <Self as BuilderObject<B>>::add_to(self, builder, self.mode)
    }
}

impl<B: Builder> BuilderObject<B> for HoleObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Hole"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }

    fn add_to(&self, builder: &mut B, mode: Mode) -> Result<Solid> {
        let is_through = self.depth.is_none();
        add_hole_to_builder(
            self,
            self.depth,
            |d| self.build_with_depth(d, is_through),
            builder,
            mode,
        )
    }
}

/// Counter-bore hole cutter (upstream `CounterBoreHole`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CounterBoreHoleObj {
    pub radius: f64,
    pub counter_bore_radius: f64,
    pub counter_bore_depth: f64,
    pub depth: Option<f64>,
    pub point_angle: Option<f64>,
    pub align: Align3D,
    pub mode: Mode,
}

impl CounterBoreHoleObj {
    /// Create a [`CounterBoreHoleObj`] with default `Mode::Subtract`.
    #[inline]
    pub fn new(
        radius: f64,
        counter_bore_radius: f64,
        counter_bore_depth: f64,
        depth: Option<f64>,
    ) -> Self {
        Self {
            radius,
            counter_bore_radius,
            counter_bore_depth,
            depth,
            point_angle: None,
            align: NO_ALIGN_3D,
            mode: Mode::Subtract,
        }
    }

    #[inline]
    pub fn with_depth(mut self, depth: f64) -> Self {
        self.depth = Some(depth);
        self
    }

    #[inline]
    pub fn with_point_angle(mut self, point_angle: f64) -> Self {
        self.point_angle = Some(point_angle);
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    fn build_with_depth(&self, depth: f64) -> Result<Solid> {
        check_point_angle(self.point_angle, self.depth)?;
        let depth = ensure_positive_depth(depth, "CounterBoreHole")?;
        if !self.counter_bore_depth.is_finite() || self.counter_bore_depth <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "counter_bore_depth must be finite and > 0, got {}",
                self.counter_bore_depth
            )));
        }
        let down = Vector::new(0.0, 0.0, -1.0);
        let bore_plane = Plane::from_normal(Vector::ZERO, down)?;
        let cb_plane = Plane::xy().offset(-self.counter_bore_depth);

        let main_bore = Solid::make_cylinder_on_plane(self.radius, depth, bore_plane, 360.0)?;
        let mut cutters = vec![Solid::make_cylinder_on_plane(
            self.counter_bore_radius,
            self.counter_bore_depth + depth,
            cb_plane,
            360.0,
        )?];
        if let Some(pa) = self.point_angle {
            cutters.push(drill_point(self.radius, depth, pa)?);
        }

        let solid = fuse_cutters(main_bore, &cutters)?;
        apply_align_and_rotation(solid, Rotation::default(), self.align)
    }

    /// Construct the counter-bore hole cutter [`Solid`] directly (requires `depth` to be `Some`).
    pub fn build(&self) -> Result<Solid> {
        let Some(depth) = self.depth else {
            return Err(B123dError::invalid_argument("No depth provided"));
        };
        self.build_with_depth(depth)
    }

    /// Build and integrate this counter-bore hole into `builder` using `self.mode`.
    #[inline]
    pub fn apply_to<B: Builder>(&self, builder: &mut B) -> Result<Solid> {
        <Self as BuilderObject<B>>::add_to(self, builder, self.mode)
    }
}

impl<B: Builder> BuilderObject<B> for CounterBoreHoleObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "CounterBoreHole"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }

    fn add_to(&self, builder: &mut B, mode: Mode) -> Result<Solid> {
        add_hole_to_builder(
            self,
            self.depth,
            |d| self.build_with_depth(d),
            builder,
            mode,
        )
    }
}

/// Counter-sink hole cutter (upstream `CounterSinkHole`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CounterSinkHoleObj {
    pub radius: f64,
    pub counter_sink_radius: f64,
    pub depth: Option<f64>,
    pub counter_sink_angle: f64,
    pub point_angle: Option<f64>,
    pub align: Align3D,
    pub mode: Mode,
}

impl CounterSinkHoleObj {
    /// Create a [`CounterSinkHoleObj`] with default 82° included angle and `Mode::Subtract`.
    #[inline]
    pub fn new(radius: f64, counter_sink_radius: f64, depth: Option<f64>) -> Self {
        Self {
            radius,
            counter_sink_radius,
            depth,
            counter_sink_angle: 82.0,
            point_angle: None,
            align: NO_ALIGN_3D,
            mode: Mode::Subtract,
        }
    }

    #[inline]
    pub fn with_depth(mut self, depth: f64) -> Self {
        self.depth = Some(depth);
        self
    }

    #[inline]
    pub fn with_counter_sink_angle(mut self, angle_deg: f64) -> Self {
        self.counter_sink_angle = angle_deg;
        self
    }

    #[inline]
    pub fn with_point_angle(mut self, point_angle: f64) -> Self {
        self.point_angle = Some(point_angle);
        self
    }

    #[inline]
    pub fn with_align(mut self, align: impl AlignLike) -> Self {
        self.align = to_align_3d(align);
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    fn build_with_depth(&self, depth: f64) -> Result<Solid> {
        check_point_angle(self.point_angle, self.depth)?;
        let depth = ensure_positive_depth(depth, "CounterSinkHole")?;
        if !self.counter_sink_angle.is_finite()
            || self.counter_sink_angle <= 0.0
            || self.counter_sink_angle >= 180.0
        {
            return Err(B123dError::invalid_argument(format!(
                "counter_sink_angle must be between 0 and 180 degrees, got {}",
                self.counter_sink_angle
            )));
        }

        let cone_height =
            self.counter_sink_radius / (0.5 * self.counter_sink_angle * DEG2RAD).tan();
        let down = Vector::new(0.0, 0.0, -1.0);
        let down_plane = Plane::from_normal(Vector::ZERO, down)?;

        let main_bore = Solid::make_cylinder_on_plane(self.radius, depth, down_plane, 360.0)?;
        let mut cutters = vec![
            Solid::make_cone_on_plane(
                self.counter_sink_radius,
                0.0,
                cone_height,
                down_plane,
                360.0,
            )?,
            Solid::make_cylinder(self.counter_sink_radius, depth, 360.0)?,
        ];
        if let Some(pa) = self.point_angle {
            cutters.push(drill_point(self.radius, depth, pa)?);
        }

        let solid = fuse_cutters(main_bore, &cutters)?;
        apply_align_and_rotation(solid, Rotation::default(), self.align)
    }

    /// Construct the counter-sink hole cutter [`Solid`] directly (requires `depth` to be `Some`).
    pub fn build(&self) -> Result<Solid> {
        let Some(depth) = self.depth else {
            return Err(B123dError::invalid_argument("No depth provided"));
        };
        self.build_with_depth(depth)
    }

    /// Build and integrate this counter-sink hole into `builder` using `self.mode`.
    #[inline]
    pub fn apply_to<B: Builder>(&self, builder: &mut B) -> Result<Solid> {
        <Self as BuilderObject<B>>::add_to(self, builder, self.mode)
    }
}

impl<B: Builder> BuilderObject<B> for CounterSinkHoleObj {
    type Built = Solid;
    const APPLIES_TO: &'static [BuilderTag] = PART_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "CounterSinkHole"
    }

    fn build_local(&self) -> Result<Solid> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }

    fn add_to(&self, builder: &mut B, mode: Mode) -> Result<Solid> {
        add_hole_to_builder(
            self,
            self.depth,
            |d| self.build_with_depth(d),
            builder,
            mode,
        )
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::common::types::BuildPart;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} to be within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn box_align_and_rotation_in_builder() {
        let mut bp = BuildPart::new();
        let bx = BoxObj::new(1.0, 2.0, 3.0).with_align((Align::Min, Align::Center, Align::Max));
        bp.add_object(&bx).unwrap();

        let bb = bp.part_local.bounding_box();
        assert!(bb.xmin >= -1e-6 && bb.xmax <= 1.0 + 1e-6);
        assert!(bb.ymin >= -1.0 - 1e-6 && bb.ymax <= 1.0 + 1e-6);
        assert!(bb.zmin >= -3.0 - 1e-6 && bb.zmax <= 1e-6);
        assert_close(bp.part_local.volume(), 6.0, 1e-5);

        let rot_box = BoxObj::new(2.0, 4.0, 6.0)
            .with_rotation(Rotation::from_euler(0.0, 0.0, 90.0))
            .build()
            .unwrap();
        let rbb = rot_box.bounding_box(None, true).unwrap();
        assert_close(rbb.xmax - rbb.xmin, 4.0, 1e-5);
        assert_close(rbb.ymax - rbb.ymin, 2.0, 1e-5);
    }

    #[test]
    fn primitive_objects_volumes() {
        let cone = ConeObj::new(4.0, 2.0, 6.0).build().unwrap();
        assert_close(cone.volume().unwrap(), (PI * 6.0 / 3.0) * 28.0, 1e-2);

        let cyl = CylinderObj::new(3.0, 10.0).build().unwrap();
        assert_close(cyl.volume().unwrap(), PI * 9.0 * 10.0, 1e-2);

        let sphere = SphereObj::new(5.0).build().unwrap();
        assert_close(sphere.volume().unwrap(), (4.0 / 3.0) * PI * 125.0, 1e-1);

        let torus = TorusObj::new(10.0, 2.0).build().unwrap();
        assert_close(torus.volume().unwrap(), 2.0 * PI * PI * 10.0 * 4.0, 2e-1);

        let wedge = WedgeObj::new(10.0, 4.0, 6.0, 4.0).build().unwrap();
        assert_close(wedge.volume().unwrap(), 0.5 * 14.0 * 6.0 * 4.0, 1e-3);

        let bounded_wedge = WedgeObj::from_bounds(10.0, 4.0, 6.0, 0.0, 0.0, 4.0, 6.0)
            .build()
            .unwrap();
        assert_close(
            bounded_wedge.volume().unwrap(),
            0.5 * 14.0 * 6.0 * 4.0,
            1e-2,
        );

        let ell = EllipsoidObj::new(3.0, 4.0, 5.0).build().unwrap();
        assert_close(ell.volume().unwrap(), (4.0 / 3.0) * PI * 60.0, 0.25);
    }

    #[test]
    fn convex_polyhedron_from_unit_cube() {
        let pts = [
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (2.0, 3.0, 0.0),
            (0.0, 3.0, 0.0),
            (0.0, 0.0, 4.0),
            (2.0, 0.0, 4.0),
            (2.0, 3.0, 4.0),
            (0.0, 3.0, 4.0),
            (1.0, 1.5, 2.0), // interior point ignored by hull
        ];
        let poly = ConvexPolyhedronObj::new(pts).build().unwrap();
        assert!(poly.is_valid());
        assert_close(poly.volume().unwrap(), 24.0, 1e-4);
        assert_eq!(poly.faces().unwrap().len(), 6);
    }

    #[test]
    fn holes_through_and_blind_with_point_angle() {
        let mut bp = BuildPart::new();
        bp.add_object(&BoxObj::new(20.0, 20.0, 10.0)).unwrap();

        // Through hole in builder mode automatically sizes depth from context.
        let through = HoleObj::new(2.0, None);
        assert!(through.build().is_err());
        through.apply_to(&mut bp).unwrap();
        assert_close(bp.part_local.volume(), 4000.0 - PI * 4.0 * 10.0, 1e-1);

        // Counter-bore hole cuts from z = 5 down into the plate.
        let mut bp_cb = BuildPart::new();
        bp_cb.add_object(&BoxObj::new(20.0, 20.0, 10.0)).unwrap();
        bp_cb
            .with_workplane(Plane::xy().offset(5.0), |p| {
                CounterBoreHoleObj::new(2.0, 4.0, 3.0, None).apply_to(p)
            })
            .unwrap();
        let expected_cb = 4000.0 - PI * 16.0 * 3.0 - PI * 4.0 * 7.0;
        assert_close(bp_cb.part_local.volume(), expected_cb, 1e-1);

        // Counter-sink hole with explicit blind depth + drill point validates angle.
        assert!(CounterSinkHoleObj::new(2.0, 4.0, None)
            .with_point_angle(118.0)
            .build()
            .is_err());
        let cs = CounterSinkHoleObj::new(2.0, 4.0, Some(6.0))
            .with_point_angle(118.0)
            .build()
            .unwrap();
        assert!(cs.is_valid());
        assert!(cs.volume().unwrap() > 0.0);

        // Blind Hole with point angle returns valid cutter solid.
        let blind = HoleObj::new(2.0, Some(5.0))
            .with_point_angle(120.0)
            .build()
            .unwrap();
        assert!(blind.is_valid());
        assert!(blind.volume().unwrap() > PI * 4.0 * 10.0);
    }
}
