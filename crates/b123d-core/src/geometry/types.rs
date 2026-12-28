//! Canonical shared geometry data structures for `build123d-rs`.
//!
//! This module defines the single source of truth for all core geometric value
//! types in `b123d-core`, eliminating cross-module struct-field drift across the
//! sibling implementation modules (`vector`, `axis`, `plane`, `location`,
//! `matrix`, `bbox`, `obb`, `color`, `movable`):
//!
//! - [`Vector`]: 3D Cartesian vector / point `(x, y, z)`.
//! - [`Axis`]: Directed 3D line (`position`, unit `direction`).
//! - [`Plane`]: Right-handed orthonormal 3D coordinate frame
//!   (`origin`, `x_dir`, `y_dir`, `z_dir`).
//! - [`Location`]: Proper rigid 3D transformation (SE(3): `position` +
//!   gimbal-lock-free `nalgebra::UnitQuaternion<f64>`).
//! - [`Rotation`] (aliased as [`Rot`]): Specialized [`Location`] representing a
//!   3D rotation (Euler angles or axis-angle, including off-origin axes).
//! - [`Pos`]: Specialized pure-translation [`Location`].
//! - [`Matrix`]: General 4×4 homogeneous affine transformation wrapping
//!   `nalgebra::Matrix4<f64>` (matching upstream `gp_GTrsf` / `gp_Trsf`).
//! - [`BoundBox`]: Axis-aligned bounding box (`xmin..=zmax`, `is_void`),
//!   1-to-1 compatible with `b123d_occt_sys::topo_ds::BBoxData`.
//! - [`OrientedBoundBox`]: Oriented bounding box (`center`, orthonormal basis
//!   `x_dir`/`y_dir`/`z_dir`, full extents `x_size`/`y_size`/`z_size`,
//!   `is_void`).
//! - [`Color`]: Normalized **sRGB** + alpha RGBA color `[0.0, 1.0]` matching
//!   upstream `build123d.geometry.Color` (`Quantity_TOC_sRGB`).
//! - [`RotationOrder`]: Unified `Intrinsic | Extrinsic` Euler sequence selector.
//! - [`GeomIntersection`]: Typed intersection result across pure geometry
//!   primitives.
//! - [`GeomObject`] / [`GeomEncoder`] / [`to_json_value`] / [`from_json_value`]:
//!   Upstream-compatible single-key JSON encoding matching
//!   `build123d.geometry.GeomEncoder`.
//!
//! ## Equality Semantics
//!
//! All structs derive or implement exact IEEE-754 `PartialEq` (with
//! [`Location`] accounting for quaternion double cover `q == -q`). Tolerant
//! comparison (`approx_eq`) and canonical rounded hashing keys (matching
//! upstream's `GEOM_KEY_DIGITS = 5` / `TOLERANCE = 1e-6`) are provided by each
//! type's behavior module using the shared helpers in this file.

use b123d_occt_sys::gp::{Ax3Data, Trsf4x4};
use b123d_occt_sys::topo_ds::BBoxData;
use nalgebra::{
    Isometry3, Matrix3, Matrix4, Quaternion, Rotation3, Translation3, UnitQuaternion, Vector3,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::constants::TOLERANCE;
use crate::enums::{Extrinsic, Intrinsic};
use crate::{B123dError, Result};

// ---------------------------------------------------------------------------
// Core geometry structs
// ---------------------------------------------------------------------------

/// A 3-dimensional Cartesian vector or point `(x, y, z)`.
///
/// Mirrors upstream `build123d.geometry.Vector` (`gp_Vec` / `gp_Pnt` / `gp_XYZ`).
/// Default value is the zero vector `(0.0, 0.0, 0.0)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vector {
    /// X component.
    pub x: f64,
    /// Y component.
    pub y: f64,
    /// Z component.
    pub z: f64,
}

/// A directed 3D axis defined by an origin point and a unit direction vector.
///
/// Mirrors upstream `build123d.geometry.Axis` (`gp_Ax1`).
///
/// ## Invariant
///
/// `direction` is a unit vector (`‖direction‖ == 1.0`). [`Default`] returns the
/// global Z axis (`position = (0, 0, 0)`, `direction = (0, 0, 1)`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Axis {
    /// Global position of the axis origin.
    pub position: Vector,
    /// Unit-length direction vector (`‖direction‖ == 1.0`).
    pub direction: Vector,
}

impl Default for Axis {
    #[inline]
    fn default() -> Self {
        Self {
            position: Vector {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            direction: Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
        }
    }
}

/// A positioned, right-handed 3D coordinate system (workplane).
///
/// Mirrors upstream `build123d.geometry.Plane` (`gp_Pln` / `gp_Ax3`).
///
/// ## Invariant
///
/// `{x_dir, y_dir, z_dir}` forms a right-handed orthonormal basis:
/// - `‖x_dir‖ == ‖y_dir‖ == ‖z_dir‖ == 1.0`
/// - `x_dir · y_dir == y_dir · z_dir == z_dir · x_dir == 0.0`
/// - `x_dir × y_dir == z_dir`
///
/// [`Default`] returns `Plane::XY` (`origin = (0, 0, 0)`, `x_dir = +X`,
/// `y_dir = +Y`, `z_dir = +Z`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    /// Global position of the plane's local `(0, 0, 0)` origin.
    pub origin: Vector,
    /// Unit local X direction of the plane.
    pub x_dir: Vector,
    /// Unit local Y direction of the plane (`z_dir × x_dir`).
    pub y_dir: Vector,
    /// Unit local Z direction (normal to the plane, `x_dir × y_dir`).
    pub z_dir: Vector,
}

impl Default for Plane {
    #[inline]
    fn default() -> Self {
        Self {
            origin: Vector {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            x_dir: Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            y_dir: Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            z_dir: Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
        }
    }
}

/// Rigid 3D transformation (SE(3): translation + proper rotation).
///
/// Mirrors upstream `build123d.geometry.Location` (`TopLoc_Location`).
///
/// ## Representation Rationale
///
/// Storing `(position: Vector, rotation: UnitQuaternion<f64>)` rather than
/// Euler angles or a raw 4×4 matrix gives:
///
/// 1. **Exact SE(3) invariant**: OCCT `TopLoc_Location` strictly represents
///    proper rigid transforms (no shear, non-unit scale, or reflection).
/// 2. **No gimbal lock**: composition (`loc1 * loc2`), inversion, and powers
///    stay numerically stable at `ry = ±90°`, while Intrinsic XYZ Euler angles
///    in degrees are extracted on demand via `orientation()`.
/// 3. **Compact & `Copy`** (`56` bytes), zero FFI overhead for rigid math, and
///    lossless conversion to/from `nalgebra::Isometry3<f64>` and
///    `b123d_occt_sys::gp::Trsf4x4`.
///
/// Constructors canonicalize the quaternion sign so the first component of
/// `[i, j, k, w]` with `|c| > TOLERANCE` is positive. [`PartialEq`] also
/// treats `q` and `-q` as equal so direct field mutations preserve rotation
/// equivalence.
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct Location {
    /// Translation (position) component in global 3D coordinates.
    pub position: Vector,
    /// Proper 3D rotation as a unit quaternion.
    #[serde(with = "unit_quaternion_serde")]
    pub rotation: UnitQuaternion<f64>,
}

impl Default for Location {
    #[inline]
    fn default() -> Self {
        Self {
            position: Vector::default(),
            rotation: UnitQuaternion::identity(),
        }
    }
}

impl PartialEq for Location {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.position != other.position {
            return false;
        }
        let a = self.rotation.into_inner();
        let b = other.rotation.into_inner();
        a == b || a == -b
    }
}

/// Specialized [`Location`] representing a 3D rotation.
///
/// Mirrors upstream `build123d.geometry.Rotation(Location)`. Wrapping
/// [`Location`] directly preserves off-origin axis-angle rotations (where
/// rotating about an [`Axis`] not passing through the origin introduces a
/// translation component), just as OCCT `gp_Trsf::SetRotation(gp_Ax1, angle)`
/// does.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Rotation {
    /// Underlying rigid [`Location`] transform.
    pub inner: Location,
}

/// Compact alias for [`Rotation`], matching upstream `Rot = Rotation`.
pub type Rot = Rotation;

/// Specialized pure-translation [`Location`].
///
/// Mirrors upstream `build123d.geometry.Pos(Location)`.
///
/// ## Invariant
///
/// `inner.rotation` is the identity quaternion.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Pos {
    /// Underlying pure-translation [`Location`] transform.
    pub inner: Location,
}

/// General 3D 4×4 homogeneous affine transformation matrix.
///
/// Mirrors upstream `build123d.geometry.Matrix` (`gp_GTrsf` / `gp_Trsf`),
/// supporting rotations, translations, uniform and non-uniform scaling,
/// reflections, shears, and projections.
///
/// Stored as `nalgebra::Matrix4<f64>` (indexed as `data[(row, col)]`, serialized
/// as a row-major `[[f64; 4]; 4]` array). [`Default`] is the 4×4 identity
/// matrix, matching upstream `Matrix()`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    /// 4×4 homogeneous matrix (`data[(row, col)]`).
    #[serde(with = "matrix4_serde")]
    pub data: Matrix4<f64>,
}

impl Default for Matrix {
    #[inline]
    fn default() -> Self {
        Self {
            data: Matrix4::identity(),
        }
    }
}

/// Axis-aligned 3D bounding box.
///
/// Mirrors upstream `build123d.geometry.BoundBox` (`Bnd_Box`) and maps 1-to-1
/// to [`b123d_occt_sys::topo_ds::BBoxData`].
///
/// When `is_void` is `true`, the bounding box represents empty space (upstream
/// `BoundBox.is_empty == True`) with all coordinate fields equal to `0.0`.
/// [`Default`] returns an empty (void) bounding box.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundBox {
    /// Minimum X coordinate (`0.0` when `is_void`).
    pub xmin: f64,
    /// Minimum Y coordinate (`0.0` when `is_void`).
    pub ymin: f64,
    /// Minimum Z coordinate (`0.0` when `is_void`).
    pub zmin: f64,
    /// Maximum X coordinate (`0.0` when `is_void`).
    pub xmax: f64,
    /// Maximum Y coordinate (`0.0` when `is_void`).
    pub ymax: f64,
    /// Maximum Z coordinate (`0.0` when `is_void`).
    pub zmax: f64,
    /// `true` if this bounding box is empty / contains no geometry.
    pub is_void: bool,
}

impl Default for BoundBox {
    #[inline]
    fn default() -> Self {
        Self {
            xmin: 0.0,
            ymin: 0.0,
            zmin: 0.0,
            xmax: 0.0,
            ymax: 0.0,
            zmax: 0.0,
            is_void: true,
        }
    }
}

/// Oriented 3D bounding box (OBB).
///
/// Mirrors upstream `build123d.geometry.OrientedBoundBox` (`Bnd_OBB`).
///
/// ## Invariants
///
/// - `{x_dir, y_dir, z_dir}` forms a right-handed orthonormal basis.
/// - `x_size`, `y_size`, `z_size` are the **full** (non-negative) box extents
///   along each local axis (`2.0 * half_size` in OCCT `Bnd_OBB`).
/// - `is_void == true` indicates an empty OBB (distinguished from a zero-size
///   single-vertex OBB where `is_void == false` and all sizes are `0.0`).
///
/// [`Default`] returns an empty (void) OBB centered at the origin with the
/// global XY orthonormal basis and zero extents.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrientedBoundBox {
    /// Center point of the oriented bounding box in global coordinates.
    pub center: Vector,
    /// Primary (local X) unit axis direction.
    pub x_dir: Vector,
    /// Secondary (local Y) unit axis direction.
    pub y_dir: Vector,
    /// Tertiary (local Z) unit axis direction.
    pub z_dir: Vector,
    /// Full extent along `x_dir` (`>= 0.0`).
    pub x_size: f64,
    /// Full extent along `y_dir` (`>= 0.0`).
    pub y_size: f64,
    /// Full extent along `z_dir` (`>= 0.0`).
    pub z_size: f64,
    /// `true` if this oriented bounding box is empty / void.
    pub is_void: bool,
}

impl Default for OrientedBoundBox {
    #[inline]
    fn default() -> Self {
        Self {
            center: Vector::default(),
            x_dir: Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            y_dir: Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            z_dir: Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            x_size: 0.0,
            y_size: 0.0,
            z_size: 0.0,
            is_void: true,
        }
    }
}

/// RGBA color in normalized **sRGB** space (`[0.0, 1.0]`).
///
/// Mirrors upstream `build123d.geometry.Color` (`Quantity_ColorRGBA` accessed
/// via `Quantity_TypeOfColor::Quantity_TOC_sRGB`).
///
/// ## Color Space Contract
///
/// - `r`, `g`, `b` are stored in **sRGB** `[0.0, 1.0]`, matching CSS3 color
///   names, hex codes (`#RRGGBB` / `0xRRGGBB`), `Color(r, g, b, a)`, and
///   `GeomEncoder` JSON output.
/// - `a` is linear alpha / opacity in `[0.0, 1.0]` (`0.0` = fully transparent,
///   `1.0` = fully opaque).
/// - Note that OCCT's `Quantity_Color(r, g, b)` constructor and
///   `b123d_occt_sys::xcaf_io` (`xcaf_doc_set_color_rgba`, `XcafNodeInfo`)
///   operate in **linear RGB** (`Quantity_TOC_RGB`). Convert with
///   `Color::to_linear_rgba` / `Color::from_linear_rgba` (in `geometry::color`)
///   at the XCAF/STEP/glTF boundary.
///
/// [`Default`] is opaque white `(1.0, 1.0, 1.0, 1.0)`, matching upstream
/// `Color()`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Color {
    /// Red channel in normalized sRGB `[0.0, 1.0]`.
    pub r: f64,
    /// Green channel in normalized sRGB `[0.0, 1.0]`.
    pub g: f64,
    /// Blue channel in normalized sRGB `[0.0, 1.0]`.
    pub b: f64,
    /// Alpha (opacity) channel in `[0.0, 1.0]`.
    pub a: f64,
}

impl Default for Color {
    #[inline]
    fn default() -> Self {
        Self {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Companion geometry enums
// ---------------------------------------------------------------------------

/// Euler rotation ordering combining upstream `Intrinsic | Extrinsic`.
///
/// Defaults to [`RotationOrder::Intrinsic`]`(`[`Intrinsic::XYZ`]`)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RotationOrder {
    /// Intrinsic (rotating / body-fixed frame) Euler sequence.
    Intrinsic(Intrinsic),
    /// Extrinsic (static / world-fixed frame) Euler sequence.
    Extrinsic(Extrinsic),
}

impl Default for RotationOrder {
    #[inline]
    fn default() -> Self {
        Self::Intrinsic(Intrinsic::XYZ)
    }
}

impl From<Intrinsic> for RotationOrder {
    #[inline]
    fn from(value: Intrinsic) -> Self {
        Self::Intrinsic(value)
    }
}

impl From<Extrinsic> for RotationOrder {
    #[inline]
    fn from(value: Extrinsic) -> Self {
        Self::Extrinsic(value)
    }
}

/// Result of intersecting two pure geometric primitives (`Vector`, `Axis`,
/// `Plane`, `Location`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GeomIntersection {
    /// Intersection is a single 3D point.
    Point(Vector),
    /// Intersection is an infinite line / axis (e.g. two non-parallel planes,
    /// or an axis contained within a plane).
    Axis(Axis),
    /// Intersection is a coincident plane.
    Plane(Plane),
    /// Intersection preserves a matching [`Location`] (coincident position and
    /// aligned Z direction).
    Location(Location),
}

// ---------------------------------------------------------------------------
// Upstream `GeomEncoder` / `CLASS_REGISTRY` tagged JSON codec
// ---------------------------------------------------------------------------

/// Tagged union of the five geometry types supported by upstream
/// `build123d.geometry.GeomEncoder` (`Axis`, `Color`, `Location`, `Plane`,
/// `Vector`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum GeomObject {
    /// Encodes as `{"Vector": [x, y, z]}`.
    Vector(Vector),
    /// Encodes as `{"Axis": [[px, py, pz], [dx, dy, dz]]}`.
    Axis(Axis),
    /// Encodes as `{"Plane": [[ox, oy, oz], [xx, xy, xz], [zx, zy, zz]]}`.
    Plane(Plane),
    /// Encodes as `{"Location": [[px, py, pz], [rx_deg, ry_deg, rz_deg]]}`.
    Location(Location),
    /// Encodes as `{"Color": [r, g, b, a]}` (sRGB `[0.0, 1.0]`).
    Color(Color),
}

impl From<Vector> for GeomObject {
    #[inline]
    fn from(v: Vector) -> Self {
        Self::Vector(v)
    }
}

impl From<Axis> for GeomObject {
    #[inline]
    fn from(a: Axis) -> Self {
        Self::Axis(a)
    }
}

impl From<Plane> for GeomObject {
    #[inline]
    fn from(p: Plane) -> Self {
        Self::Plane(p)
    }
}

impl From<Location> for GeomObject {
    #[inline]
    fn from(l: Location) -> Self {
        Self::Location(l)
    }
}

impl From<Color> for GeomObject {
    #[inline]
    fn from(c: Color) -> Self {
        Self::Color(c)
    }
}

impl GeomObject {
    /// Encode this geometry object into the single-key JSON object format
    /// produced by upstream `build123d.geometry.GeomEncoder`.
    pub fn to_json_value(&self) -> Value {
        let mut map = Map::with_capacity(1);
        match *self {
            Self::Vector(v) => {
                map.insert("Vector".to_owned(), serde_json::json!([v.x, v.y, v.z]));
            }
            Self::Axis(a) => {
                map.insert(
                    "Axis".to_owned(),
                    serde_json::json!([
                        [a.position.x, a.position.y, a.position.z],
                        [a.direction.x, a.direction.y, a.direction.z],
                    ]),
                );
            }
            Self::Plane(p) => {
                map.insert(
                    "Plane".to_owned(),
                    serde_json::json!([
                        [p.origin.x, p.origin.y, p.origin.z],
                        [p.x_dir.x, p.x_dir.y, p.x_dir.z],
                        [p.z_dir.x, p.z_dir.y, p.z_dir.z],
                    ]),
                );
            }
            Self::Location(l) => {
                let euler_deg = quat_to_intrinsic_xyz_deg(&l.rotation);
                map.insert(
                    "Location".to_owned(),
                    serde_json::json!([
                        [l.position.x, l.position.y, l.position.z],
                        [euler_deg[0], euler_deg[1], euler_deg[2]],
                    ]),
                );
            }
            Self::Color(c) => {
                map.insert(
                    "Color".to_owned(),
                    serde_json::json!([
                        rounded_value(c.r, 7),
                        rounded_value(c.g, 7),
                        rounded_value(c.b, 7),
                        rounded_value(c.a, 7),
                    ]),
                );
            }
        }
        Value::Object(map)
    }

    /// Decode a single-key JSON geometry object produced by upstream
    /// `build123d.geometry.GeomEncoder` (mirroring `GeomEncoder.geometry_hook`).
    pub fn from_json_value(value: &Value) -> Result<Self> {
        let obj = value
            .as_object()
            .ok_or_else(|| B123dError::conversion("expected JSON object for GeomEncoder value"))?;
        if obj.len() != 1 {
            return Err(B123dError::conversion(format!(
                "invalid geometry json object: expected exactly 1 key, found {}",
                obj.len()
            )));
        }
        let (key, payload) = obj.iter().next().expect("length checked == 1");
        match key.as_str() {
            "Vector" => Ok(Self::Vector(parse_json_vec3(payload, true)?)),
            "Axis" => {
                let items = expect_json_array(payload, 2, "Axis")?;
                let position = parse_json_vec3(&items[0], true)?;
                let raw_dir = parse_json_vec3(&items[1], true)?;
                let direction = normalize_vec3_checked(raw_dir, "Axis direction")?;
                Ok(Self::Axis(Axis {
                    position,
                    direction,
                }))
            }
            "Plane" => {
                let items = expect_json_array(payload, 3, "Plane")?;
                let origin = parse_json_vec3(&items[0], true)?;
                let raw_x = parse_json_vec3(&items[1], true)?;
                let raw_z = parse_json_vec3(&items[2], true)?;
                let z_dir = normalize_vec3_checked(raw_z, "Plane z_dir")?;
                let x_in = normalize_vec3_checked(raw_x, "Plane x_dir")?;
                let y_raw = cross_raw(z_dir, x_in);
                let y_dir =
                    normalize_vec3_checked(y_raw, "Plane x_dir and z_dir must not be parallel")?;
                let x_dir = normalize_vec3_checked(cross_raw(y_dir, z_dir), "Plane x_dir")?;
                Ok(Self::Plane(Plane {
                    origin,
                    x_dir,
                    y_dir,
                    z_dir,
                }))
            }
            "Location" => {
                let items = expect_json_array(payload, 2, "Location")?;
                let position = parse_json_vec3(&items[0], true)?;
                let euler = parse_json_vec3(&items[1], true)?;
                let rotation = quat_from_intrinsic_xyz_deg(euler.x, euler.y, euler.z);
                Ok(Self::Location(Location::from_pos_quat(position, rotation)))
            }
            "Color" => {
                let items = payload
                    .as_array()
                    .ok_or_else(|| B123dError::conversion("Color JSON payload must be an array"))?;
                if items.len() != 3 && items.len() != 4 {
                    return Err(B123dError::conversion(format!(
                        "Color JSON payload must have 3 or 4 elements, found {}",
                        items.len()
                    )));
                }
                let r = expect_finite_f64(&items[0], "Color.r")?;
                let g = expect_finite_f64(&items[1], "Color.g")?;
                let b = expect_finite_f64(&items[2], "Color.b")?;
                let a = if items.len() == 4 {
                    expect_finite_f64(&items[3], "Color.a")?
                } else {
                    1.0
                };
                Ok(Self::Color(Color { r, g, b, a }))
            }
            other => Err(B123dError::conversion(format!(
                "unknown geometry JSON type key: {other:?}"
            ))),
        }
    }

    /// Serialize this geometry object to a compact JSON string.
    pub fn to_json_string(&self) -> Result<String> {
        Ok(serde_json::to_string(&self.to_json_value())?)
    }

    /// Deserialize a geometry object from a JSON string.
    pub fn from_json_str(s: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(s)?;
        Self::from_json_value(&value)
    }
}

/// Namespace mirroring upstream `build123d.geometry.GeomEncoder`.
pub struct GeomEncoder;

impl GeomEncoder {
    /// Encode a geometry object into a single-key `serde_json::Value`.
    #[inline]
    pub fn encode(obj: impl Into<GeomObject>) -> Value {
        obj.into().to_json_value()
    }

    /// Encode a geometry object into a pretty-printed JSON string.
    pub fn encode_pretty(obj: impl Into<GeomObject>) -> Result<String> {
        Ok(serde_json::to_string_pretty(&obj.into().to_json_value())?)
    }

    /// Decode a single-key `serde_json::Value` into a [`GeomObject`].
    #[inline]
    pub fn decode(value: &Value) -> Result<GeomObject> {
        GeomObject::from_json_value(value)
    }

    /// Decode a JSON string into a [`GeomObject`].
    #[inline]
    pub fn decode_str(s: &str) -> Result<GeomObject> {
        GeomObject::from_json_str(s)
    }
}

/// Convenience helper encoding any `GeomEncoder`-supported geometry value into
/// a `serde_json::Value`.
#[inline]
pub fn to_json_value(obj: impl Into<GeomObject>) -> Value {
    obj.into().to_json_value()
}

/// Convenience helper decoding a `GeomEncoder`-formatted `serde_json::Value`
/// back into a [`GeomObject`].
#[inline]
pub fn from_json_value(value: &Value) -> Result<GeomObject> {
    GeomObject::from_json_value(value)
}

// ---------------------------------------------------------------------------
// Crate-internal (`pub(crate)`) constructors and low-level math helpers
// for Wave 1B submodules
// ---------------------------------------------------------------------------

#[allow(dead_code)]
impl Vector {
    /// Crate-internal `const` constructor from `[x, y, z]`.
    #[inline]
    pub(crate) const fn from_array_raw([x, y, z]: [f64; 3]) -> Self {
        Self { x, y, z }
    }

    /// Crate-internal `const` conversion to `[x, y, z]`.
    #[inline]
    pub(crate) const fn to_array_raw(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// Crate-internal conversion to `nalgebra::Vector3<f64>`.
    #[inline]
    pub(crate) fn to_na_vec3(self) -> Vector3<f64> {
        Vector3::new(self.x, self.y, self.z)
    }

    /// Crate-internal conversion from `nalgebra::Vector3<f64>`.
    #[inline]
    pub(crate) fn from_na_vec3(v: Vector3<f64>) -> Self {
        Self {
            x: v.x,
            y: v.y,
            z: v.z,
        }
    }
}

#[allow(dead_code)]
impl Axis {
    /// Crate-internal unchecked constructor (caller must guarantee unit `direction`).
    #[inline]
    pub(crate) const fn from_raw_unchecked(position: Vector, direction: Vector) -> Self {
        Self {
            position,
            direction,
        }
    }
}

#[allow(dead_code)]
impl Plane {
    /// Crate-internal unchecked constructor (caller must guarantee right-handed
    /// orthonormal `{x_dir, y_dir, z_dir}`).
    #[inline]
    pub(crate) const fn from_raw_unchecked(
        origin: Vector,
        x_dir: Vector,
        y_dir: Vector,
        z_dir: Vector,
    ) -> Self {
        Self {
            origin,
            x_dir,
            y_dir,
            z_dir,
        }
    }

    /// Crate-internal conversion to `b123d_occt_sys::gp::Ax3Data`.
    #[inline]
    #[allow(clippy::wrong_self_convention)]
    pub(crate) const fn to_ax3_data_raw(&self) -> Ax3Data {
        Ax3Data {
            origin: self.origin.to_array_raw(),
            z_dir: self.z_dir.to_array_raw(),
            x_dir: self.x_dir.to_array_raw(),
        }
    }
}

#[allow(dead_code)]
impl Location {
    /// Crate-internal constructor from position and unit quaternion,
    /// canonicalizing the quaternion sign so `q` and `-q` store identically.
    #[inline]
    pub(crate) fn from_pos_quat(position: Vector, rotation: UnitQuaternion<f64>) -> Self {
        Self {
            position,
            rotation: canonicalize_quaternion(rotation),
        }
    }

    /// Crate-internal conversion to `nalgebra::Isometry3<f64>`.
    #[inline]
    pub(crate) fn to_isometry_raw(self) -> Isometry3<f64> {
        Isometry3::from_parts(
            Translation3::new(self.position.x, self.position.y, self.position.z),
            self.rotation,
        )
    }

    /// Crate-internal conversion from `nalgebra::Isometry3<f64>`.
    #[inline]
    pub(crate) fn from_isometry_raw(iso: Isometry3<f64>) -> Self {
        Self::from_pos_quat(
            Vector {
                x: iso.translation.x,
                y: iso.translation.y,
                z: iso.translation.z,
            },
            iso.rotation,
        )
    }

    /// Crate-internal conversion to row-major `b123d_occt_sys::gp::Trsf4x4`.
    #[inline]
    pub(crate) fn to_trsf4x4_raw(self) -> Trsf4x4 {
        let rot = self.rotation.to_rotation_matrix();
        let m = rot.matrix();
        Trsf4x4 {
            m: [
                m[(0, 0)],
                m[(0, 1)],
                m[(0, 2)],
                self.position.x,
                m[(1, 0)],
                m[(1, 1)],
                m[(1, 2)],
                self.position.y,
                m[(2, 0)],
                m[(2, 1)],
                m[(2, 2)],
                self.position.z,
                0.0,
                0.0,
                0.0,
                1.0,
            ],
        }
    }

    /// Crate-internal conversion of a [`Plane`]'s right-handed orthonormal
    /// frame into a rigid [`Location`].
    #[inline]
    pub(crate) fn from_plane_raw(plane: Plane) -> Self {
        let mat = Matrix3::from_columns(&[
            plane.x_dir.to_na_vec3(),
            plane.y_dir.to_na_vec3(),
            plane.z_dir.to_na_vec3(),
        ]);
        let rot = Rotation3::from_matrix_unchecked(mat);
        Self::from_pos_quat(plane.origin, UnitQuaternion::from_rotation_matrix(&rot))
    }

    /// Crate-internal conversion of this [`Location`] into a [`Plane`].
    #[inline]
    pub(crate) fn to_plane_raw(self) -> Plane {
        let rot = self.rotation.to_rotation_matrix();
        let m = rot.matrix();
        Plane {
            origin: self.position,
            x_dir: Vector {
                x: m[(0, 0)],
                y: m[(1, 0)],
                z: m[(2, 0)],
            },
            y_dir: Vector {
                x: m[(0, 1)],
                y: m[(1, 1)],
                z: m[(2, 1)],
            },
            z_dir: Vector {
                x: m[(0, 2)],
                y: m[(1, 2)],
                z: m[(2, 2)],
            },
        }
    }
}

#[allow(dead_code)]
impl Rotation {
    /// Crate-internal constructor from a [`Location`].
    #[inline]
    pub(crate) const fn from_location_raw(inner: Location) -> Self {
        Self { inner }
    }
}

#[allow(dead_code)]
impl Pos {
    /// Crate-internal constructor from a [`Vector`].
    #[inline]
    pub(crate) fn from_vector_raw(position: Vector) -> Self {
        Self {
            inner: Location {
                position,
                rotation: UnitQuaternion::identity(),
            },
        }
    }
}

#[allow(dead_code)]
impl Matrix {
    /// Crate-internal constructor from `nalgebra::Matrix4<f64>`.
    #[inline]
    pub(crate) const fn from_nalgebra_raw(data: Matrix4<f64>) -> Self {
        Self { data }
    }

    /// Crate-internal conversion from row-major `b123d_occt_sys::gp::Trsf4x4`.
    #[inline]
    pub(crate) fn from_trsf4x4_raw(trsf: Trsf4x4) -> Self {
        Self {
            data: Matrix4::from_row_slice(&trsf.m),
        }
    }

    /// Crate-internal conversion to row-major `b123d_occt_sys::gp::Trsf4x4`.
    #[inline]
    pub(crate) fn to_trsf4x4_raw(self) -> Trsf4x4 {
        let m = &self.data;
        Trsf4x4 {
            m: [
                m[(0, 0)],
                m[(0, 1)],
                m[(0, 2)],
                m[(0, 3)],
                m[(1, 0)],
                m[(1, 1)],
                m[(1, 2)],
                m[(1, 3)],
                m[(2, 0)],
                m[(2, 1)],
                m[(2, 2)],
                m[(2, 3)],
                m[(3, 0)],
                m[(3, 1)],
                m[(3, 2)],
                m[(3, 3)],
            ],
        }
    }
}

#[allow(dead_code)]
impl BoundBox {
    /// Crate-internal conversion from `b123d_occt_sys::topo_ds::BBoxData`.
    #[inline]
    pub(crate) const fn from_bbox_data_raw(data: BBoxData) -> Self {
        if data.is_void {
            Self {
                xmin: 0.0,
                ymin: 0.0,
                zmin: 0.0,
                xmax: 0.0,
                ymax: 0.0,
                zmax: 0.0,
                is_void: true,
            }
        } else {
            Self {
                xmin: data.xmin,
                ymin: data.ymin,
                zmin: data.zmin,
                xmax: data.xmax,
                ymax: data.ymax,
                zmax: data.zmax,
                is_void: false,
            }
        }
    }

    /// Crate-internal conversion to `b123d_occt_sys::topo_ds::BBoxData`.
    #[inline]
    pub(crate) const fn to_bbox_data_raw(self) -> BBoxData {
        BBoxData {
            xmin: self.xmin,
            ymin: self.ymin,
            zmin: self.zmin,
            xmax: self.xmax,
            ymax: self.ymax,
            zmax: self.zmax,
            is_void: self.is_void,
        }
    }
}

// ---------------------------------------------------------------------------
// Shared numeric & canonicalization helpers (`pub(crate)`)
// ---------------------------------------------------------------------------

/// Round `value` to `digits` decimal places, normalizing `-0.0` to `+0.0`.
#[inline]
pub(crate) fn rounded_value(value: f64, digits: u32) -> f64 {
    let factor = 10_f64.powi(digits as i32);
    let rounded = (value * factor).round() / factor;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

/// Quantize `value` to a signed integer key at `digits` decimal places,
/// matching upstream `_rounded_key` (`GEOM_KEY_DIGITS = 5`) for deterministic
/// `Eq` / `Hash` keys.
#[allow(dead_code)]
#[inline]
pub(crate) fn rounded_key_i64(value: f64, digits: u32) -> i64 {
    let factor = 10_f64.powi(digits as i32);
    let scaled = (value * factor).round();
    if scaled == 0.0 {
        0
    } else {
        scaled as i64
    }
}

/// Return `[i, j, k, w]` with canonical sign so the first component whose
/// magnitude exceeds [`TOLERANCE`] is positive (matching upstream
/// `_canonical_quaternion_key`).
#[inline]
pub(crate) fn canonical_quaternion_components(q: &UnitQuaternion<f64>) -> [f64; 4] {
    let mut comps = [q.i, q.j, q.k, q.w];
    for &c in &comps {
        if c.abs() > TOLERANCE {
            if c < 0.0 {
                for v in &mut comps {
                    *v = -*v;
                }
            }
            break;
        }
    }
    comps
}

/// Canonicalize a unit quaternion's sign to eliminate `q` / `-q` ambiguity.
#[inline]
pub(crate) fn canonicalize_quaternion(q: UnitQuaternion<f64>) -> UnitQuaternion<f64> {
    let [i, j, k, w] = canonical_quaternion_components(&q);
    UnitQuaternion::new_unchecked(Quaternion::new(w, i, j, k))
}

/// Build a canonicalized unit quaternion from Intrinsic XYZ Euler angles in
/// degrees (`R = Rx(rx) * Ry(ry) * Rz(rz)`), matching OCCT's
/// `gp_EulerSequence::gp_Intrinsic_XYZ`.
#[inline]
pub(crate) fn quat_from_intrinsic_xyz_deg(
    rx_deg: f64,
    ry_deg: f64,
    rz_deg: f64,
) -> UnitQuaternion<f64> {
    let qx = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), rx_deg.to_radians());
    let qy = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), ry_deg.to_radians());
    let qz = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), rz_deg.to_radians());
    canonicalize_quaternion(qx * qy * qz)
}

/// Extract Intrinsic XYZ Euler angles in degrees `[rx, ry, rz]` from a unit
/// quaternion (`R = Rx(rx) * Ry(ry) * Rz(rz)`), matching OCCT's
/// `gp_Quaternion::GetEulerAngles(gp_Intrinsic_XYZ)`.
pub(crate) fn quat_to_intrinsic_xyz_deg(q: &UnitQuaternion<f64>) -> [f64; 3] {
    let rot = q.to_rotation_matrix();
    let m = rot.matrix();
    let sy = m[(0, 2)].clamp(-1.0, 1.0);
    let ry = sy.asin();
    let (rx, rz) = if sy.abs() < 1.0 - 1e-12 {
        ((-m[(1, 2)]).atan2(m[(2, 2)]), (-m[(0, 1)]).atan2(m[(0, 0)]))
    } else if sy > 0.0 {
        // Gimbal lock at ry = +90 deg: set rz = 0.
        (m[(1, 0)].atan2(m[(1, 1)]), 0.0)
    } else {
        // Gimbal lock at ry = -90 deg: set rz = 0.
        ((-m[(1, 0)]).atan2(m[(1, 1)]), 0.0)
    };
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

/// Compute OCCT's canonical default `x_dir` orthogonal to a unit normal
/// `z_dir`, matching `gp_Ax2(origin, z_dir)` / `gp_Ax3(origin, z_dir)`.
pub(crate) fn default_x_dir_for_normal(z_dir: Vector) -> Vector {
    let a = z_dir.x.abs();
    let b = z_dir.y.abs();
    let c = z_dir.z.abs();
    let raw = if b <= a && b <= c {
        if a > c {
            Vector {
                x: -z_dir.z,
                y: 0.0,
                z: z_dir.x,
            }
        } else {
            Vector {
                x: z_dir.z,
                y: 0.0,
                z: -z_dir.x,
            }
        }
    } else if a <= b && a <= c {
        if b > c {
            Vector {
                x: 0.0,
                y: -z_dir.z,
                z: z_dir.y,
            }
        } else {
            Vector {
                x: 0.0,
                y: z_dir.z,
                z: -z_dir.y,
            }
        }
    } else if a > b {
        Vector {
            x: -z_dir.y,
            y: z_dir.x,
            z: 0.0,
        }
    } else {
        Vector {
            x: z_dir.y,
            y: -z_dir.x,
            z: 0.0,
        }
    };
    let len = (raw.x * raw.x + raw.y * raw.y + raw.z * raw.z).sqrt();
    Vector {
        x: raw.x / len,
        y: raw.y / len,
        z: raw.z / len,
    }
}

/// Crate-internal cross product of two [`Vector`] values.
#[inline]
pub(crate) fn cross_raw(a: Vector, b: Vector) -> Vector {
    Vector {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
    }
}

// ---------------------------------------------------------------------------
// Internal JSON & serde adapters (nalgebra does not enable `serde-serialize`)
// ---------------------------------------------------------------------------

mod unit_quaternion_serde {
    use super::*;

    pub fn serialize<S>(
        q: &UnitQuaternion<f64>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let comps = canonical_quaternion_components(q);
        comps.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> std::result::Result<UnitQuaternion<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let [i, j, k, w] = <[f64; 4]>::deserialize(deserializer)?;
        if !i.is_finite() || !j.is_finite() || !k.is_finite() || !w.is_finite() {
            return Err(serde::de::Error::custom(
                "quaternion components must be finite",
            ));
        }
        let norm_sq = i * i + j * j + k * k + w * w;
        if norm_sq <= TOLERANCE * TOLERANCE {
            return Err(serde::de::Error::custom(
                "quaternion must have non-zero norm",
            ));
        }
        let unit = UnitQuaternion::new_normalize(Quaternion::new(w, i, j, k));
        Ok(canonicalize_quaternion(unit))
    }
}

mod matrix4_serde {
    use super::*;

    pub fn serialize<S>(m: &Matrix4<f64>, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let rows: [[f64; 4]; 4] = [
            [m[(0, 0)], m[(0, 1)], m[(0, 2)], m[(0, 3)]],
            [m[(1, 0)], m[(1, 1)], m[(1, 2)], m[(1, 3)]],
            [m[(2, 0)], m[(2, 1)], m[(2, 2)], m[(2, 3)]],
            [m[(3, 0)], m[(3, 1)], m[(3, 2)], m[(3, 3)]],
        ];
        rows.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> std::result::Result<Matrix4<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let rows = <[[f64; 4]; 4]>::deserialize(deserializer)?;
        let mut flat = [0.0_f64; 16];
        for (r, row) in rows.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(serde::de::Error::custom(
                        "matrix entries must be finite floats",
                    ));
                }
                flat[r * 4 + c] = v;
            }
        }
        Ok(Matrix4::from_row_slice(&flat))
    }
}

fn expect_json_array<'a>(
    value: &'a Value,
    expected_len: usize,
    label: &str,
) -> Result<&'a [Value]> {
    let arr = value
        .as_array()
        .ok_or_else(|| B123dError::conversion(format!("{label} JSON payload must be an array")))?;
    if arr.len() != expected_len {
        return Err(B123dError::conversion(format!(
            "{label} JSON payload must have {expected_len} elements, found {}",
            arr.len()
        )));
    }
    Ok(arr.as_slice())
}

fn expect_finite_f64(value: &Value, label: &str) -> Result<f64> {
    let num = value
        .as_f64()
        .ok_or_else(|| B123dError::conversion(format!("{label} must be a JSON number")))?;
    if !num.is_finite() {
        return Err(B123dError::conversion(format!("{label} must be finite")));
    }
    Ok(num)
}

fn parse_json_vec3(value: &Value, allow_2d: bool) -> Result<Vector> {
    let arr = value
        .as_array()
        .ok_or_else(|| B123dError::conversion("expected JSON array for 3D vector"))?;
    let valid_len = arr.len() == 3 || (allow_2d && arr.len() == 2);
    if !valid_len {
        return Err(B123dError::conversion(format!(
            "expected 3D vector array, found length {}",
            arr.len()
        )));
    }
    let x = expect_finite_f64(&arr[0], "vector.x")?;
    let y = expect_finite_f64(&arr[1], "vector.y")?;
    let z = if arr.len() == 3 {
        expect_finite_f64(&arr[2], "vector.z")?
    } else {
        0.0
    };
    Ok(Vector { x, y, z })
}

fn normalize_vec3_checked(v: Vector, label: &str) -> Result<Vector> {
    let len = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    if !len.is_finite() || len <= TOLERANCE {
        return Err(B123dError::invalid_geometry(format!(
            "{label} must be non-null"
        )));
    }
    Ok(Vector {
        x: v.x / len,
        y: v.y / len,
        z: v.z / len,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_preserve_invariants() {
        let v = Vector::default();
        assert_eq!((v.x, v.y, v.z), (0.0, 0.0, 0.0));

        let a = Axis::default();
        assert_eq!(a.position, Vector::default());
        assert_eq!(
            a.direction,
            Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0
            }
        );

        let p = Plane::default();
        assert_eq!(
            p.x_dir,
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0
            }
        );
        assert_eq!(
            p.y_dir,
            Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0
            }
        );
        assert_eq!(
            p.z_dir,
            Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0
            }
        );

        let l = Location::default();
        assert_eq!(l.position, Vector::default());
        assert_eq!(l.rotation, UnitQuaternion::identity());

        let m = Matrix::default();
        assert_eq!(m.data, Matrix4::identity());

        let bb = BoundBox::default();
        assert!(bb.is_void);

        let obb = OrientedBoundBox::default();
        assert!(obb.is_void);
        assert_eq!(
            obb.z_dir,
            Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0
            }
        );

        let c = Color::default();
        assert_eq!((c.r, c.g, c.b, c.a), (1.0, 1.0, 1.0, 1.0));
    }

    #[test]
    fn location_partial_eq_handles_quaternion_double_cover() {
        let q = quat_from_intrinsic_xyz_deg(15.0, 30.0, 45.0);
        let q_neg = UnitQuaternion::new_unchecked(-q.into_inner());
        let l1 = Location {
            position: Vector {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            rotation: q,
        };
        let l2 = Location {
            position: Vector {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            rotation: q_neg,
        };
        assert_eq!(l1, l2);
    }

    #[test]
    fn serde_roundtrip_all_core_structs() {
        let loc = Location::from_pos_quat(
            Vector {
                x: 1.0,
                y: -2.0,
                z: 3.5,
            },
            quat_from_intrinsic_xyz_deg(30.0, 45.0, 60.0),
        );
        let loc_json = serde_json::to_string(&loc).unwrap();
        let loc_back: Location = serde_json::from_str(&loc_json).unwrap();
        assert!((loc_back.position.x - loc.position.x).abs() < 1e-12);
        assert!((loc_back.rotation.angle_to(&loc.rotation)).abs() < 1e-12);

        let mat = Matrix::from_trsf4x4_raw(loc.to_trsf4x4_raw());
        let mat_json = serde_json::to_string(&mat).unwrap();
        let mat_back: Matrix = serde_json::from_str(&mat_json).unwrap();
        for r in 0..4 {
            for c in 0..4 {
                assert!(
                    (mat.data[(r, c)] - mat_back.data[(r, c)]).abs() < 1e-14,
                    "mismatch at ({r}, {c}): {} vs {}",
                    mat.data[(r, c)],
                    mat_back.data[(r, c)]
                );
            }
        }
    }

    #[test]
    fn geom_encoder_roundtrip_all_variants() {
        let v = Vector {
            x: 1.0,
            y: 2.0,
            z: 3.0,
        };
        let vj = to_json_value(v);
        assert_eq!(vj, serde_json::json!({"Vector": [1.0, 2.0, 3.0]}));
        assert_eq!(from_json_value(&vj).unwrap(), GeomObject::Vector(v));

        let a = Axis::default();
        let aj = to_json_value(a);
        assert_eq!(from_json_value(&aj).unwrap(), GeomObject::Axis(a));

        let p = Plane::default();
        let pj = to_json_value(p);
        assert_eq!(from_json_value(&pj).unwrap(), GeomObject::Plane(p));

        let l = Location::from_pos_quat(
            Vector {
                x: 4.0,
                y: 5.0,
                z: 6.0,
            },
            quat_from_intrinsic_xyz_deg(20.0, -35.0, 50.0),
        );
        let lj = to_json_value(l);
        let GeomObject::Location(l_back) = from_json_value(&lj).unwrap() else {
            panic!("expected Location");
        };
        assert_eq!(l_back.position, l.position);
        assert!(l_back.rotation.angle_to(&l.rotation) < 1e-12);

        let c = Color {
            r: 0.25,
            g: 0.5,
            b: 0.75,
            a: 0.9,
        };
        let cj = to_json_value(c);
        assert_eq!(from_json_value(&cj).unwrap(), GeomObject::Color(c));
    }

    #[test]
    fn default_x_dir_matches_occt_cardinal_normals() {
        let x_for_z = default_x_dir_for_normal(Vector {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        });
        assert_eq!(
            x_for_z,
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0
            }
        );

        for normal in [
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            Vector {
                x: 0.0,
                y: 0.0,
                z: -1.0,
            },
            Vector {
                x: 1.0 / 3_f64.sqrt(),
                y: -1.0 / 3_f64.sqrt(),
                z: 1.0 / 3_f64.sqrt(),
            },
        ] {
            let xd = default_x_dir_for_normal(normal);
            let dot = xd.x * normal.x + xd.y * normal.y + xd.z * normal.z;
            let len = (xd.x * xd.x + xd.y * xd.y + xd.z * xd.z).sqrt();
            assert!(dot.abs() < 1e-12, "not orthogonal: dot={dot}");
            assert!((len - 1.0).abs() < 1e-12, "not unit length: len={len}");
        }
    }
}
