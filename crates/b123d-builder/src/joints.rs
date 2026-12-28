//! Assembly kinematic joints: [`RigidJoint`], [`RevoluteJoint`],
//! [`LinearJoint`], [`CylindricalJoint`], and [`BallJoint`].
//!
//! Ports upstream `build123d/joints.py` on top of
//! [`b123d_topology::JointData`], [`b123d_topology::JointKind`], and
//! [`b123d_topology::shape_core::joint_base`], supporting:
//! - Kinematic `connect_to` / `relative_to` / `attach` transforms across joint pairs
//! - Explicit range validation and clamping helpers (`clamp_angle`, `clamp_position`, `clamp_angles`)
//! - Global (world-space) location composition against owning shapes
//! - Binding to standalone [`Shape`]s, [`BuildPart`], and nested [`BuildSheet`] contexts
//!   (including single/multi-label expansion across `Locations`)
//! - CAD visual glyph generation via [`symbol`](JointType::symbol)

use std::collections::{HashMap, HashSet};

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Align, FrameMethod, PositionMode, TextAlign};
use b123d_core::geometry::{Axis, Location, LocationLike, Plane, Rotation, RotationOrder, Vector};
use b123d_core::{B123dError, Result};
use b123d_text::TextOptions;
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::joint_base::{connect_joint_locations, JointDict};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::{Compound, Edge, JointData, JointKind, Shape};

use crate::common::types::{BuildPart, BuildSheet};

// ---------------------------------------------------------------------------
// Constants & internal helpers
// ---------------------------------------------------------------------------

/// Angular tolerance (degrees) used to verify `angle_reference` is normal to axis.
const NORMAL_TOL_DEG: f64 = 1e-4;

/// Rounding tolerance (degrees) used for `BallJoint` range checks.
const BALL_RANGE_TOL_DEG: f64 = 1e-6;

/// Fallback reference size when an owner shape is empty or absent.
const DEFAULT_REFERENCE_SIZE: f64 = 1.0;

/// Fallback span used by `LinearJoint::symbol` / `CylindricalJoint::symbol`
/// when `linear_range` contains an infinite bound.
const INFINITE_SYMBOL_SPAN: f64 = 10.0;

/// Read `owner`'s bounding-box diagonal, falling back to `DEFAULT_REFERENCE_SIZE`.
fn reference_size_of(owner: Option<&Shape>) -> f64 {
    let Some(shape) = owner else {
        return DEFAULT_REFERENCE_SIZE;
    };
    if shape.is_empty() {
        return DEFAULT_REFERENCE_SIZE;
    }
    let diag = shape.bounding_box().map(|bb| bb.diagonal()).unwrap_or(0.0);
    if diag.is_finite() && diag > TOLERANCE {
        diag
    } else {
        DEFAULT_REFERENCE_SIZE
    }
}

/// Validate that `angle_reference` is non-zero and normal to `axis`.
fn validate_angle_reference(axis: Axis, angle_reference: Option<Vector>) -> Result<(Vector, bool)> {
    match angle_reference {
        Some(raw) => {
            let ref_vec = raw.try_normalized().map_err(|_| {
                B123dError::invalid_argument("angle_reference must be a non-zero vector")
            })?;
            let ref_axis = Axis::new(Vector::ZERO, ref_vec)?;
            if !axis.is_normal(ref_axis, NORMAL_TOL_DEG) {
                return Err(B123dError::invalid_argument(
                    "angle_reference must be normal to axis",
                ));
            }
            Ok((ref_vec, true))
        }
        None => {
            let plane = Plane::from_normal(Vector::ZERO, axis.direction)?;
            Ok((plane.x_dir, false))
        }
    }
}

/// Check that `value` lies within `[range.0, range.1]`.
fn check_range(name: &str, value: f64, range: (f64, f64)) -> Result<()> {
    if !value.is_finite() || value < range.0 || value > range.1 {
        return Err(B123dError::invalid_argument(format!(
            "{name} ({value}) must be in range ({}, {})",
            range.0, range.1
        )));
    }
    Ok(())
}

/// Clamp `value` to `[range.0, range.1]`.
#[inline]
fn clamp_to_range(value: f64, range: (f64, f64)) -> f64 {
    value.clamp(range.0, range.1)
}

/// Default midpoint for a linear range, falling back to `range.0` if unbounded.
#[inline]
fn default_linear_position(range: (f64, f64)) -> f64 {
    if range.0.is_finite() && range.1.is_finite() {
        0.5 * (range.0 + range.1)
    } else if range.0.is_finite() {
        range.0
    } else if range.1.is_finite() {
        range.1
    } else {
        0.0
    }
}

/// Default midpoint for an angular range.
#[inline]
fn default_angle_value(range: (f64, f64)) -> f64 {
    if range.0.is_finite() && range.1.is_finite() {
        0.5 * (range.0 + range.1)
    } else {
        range.0
    }
}

/// Transform an [`Axis`] by a rigid [`Location`].
fn transform_axis(axis: Axis, loc: Location) -> Axis {
    let iso = loc.to_isometry();
    let p = iso.transform_point(&nalgebra::Point3::new(
        axis.position.x,
        axis.position.y,
        axis.position.z,
    ));
    let d =
        iso.rotation * nalgebra::Vector3::new(axis.direction.x, axis.direction.y, axis.direction.z);
    let pos = Vector::new(p.x, p.y, p.z);
    let dir = Vector::new(d.x, d.y, d.z)
        .try_normalized()
        .unwrap_or(axis.direction);
    Axis::new(pos, dir).unwrap_or(axis)
}

/// Rotate a direction vector by the rotational part of `loc`.
fn rotate_direction(dir: Vector, loc: Location) -> Vector {
    let iso = loc.to_isometry();
    let r = iso.rotation * nalgebra::Vector3::new(dir.x, dir.y, dir.z);
    Vector::new(r.x, r.y, r.z).try_normalized().unwrap_or(dir)
}

/// Build a finite `(z_min, z_max)` segment for linear/cylindrical joint symbols.
fn symbol_linear_bounds(range: (f64, f64)) -> (f64, f64) {
    let lo = if range.0.is_finite() { range.0 } else { 0.0 };
    let hi = if range.1.is_finite() && range.1 > lo {
        range.1
    } else {
        lo + INFINITE_SYMBOL_SPAN
    };
    (lo, hi)
}

/// Build a joint frame from an origin, rotated `angle_reference`, and axis direction.
fn frame_from_axis_and_ref(
    axis: Axis,
    angle_reference: Vector,
    angle_deg: f64,
) -> Result<Location> {
    let rotated_ref = angle_reference.rotate(axis, angle_deg);
    let plane = Plane::new(axis.position, Some(rotated_ref), axis.direction)?;
    Ok(plane.location())
}

// ---------------------------------------------------------------------------
// Label expansion & binding helpers (mirrors upstream `_bind`)
// ---------------------------------------------------------------------------

/// Labels accepted when binding a joint across one or more locations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JointLabels {
    /// A single label (expanded to `"{label}0"`, `"{label}1"`, ... when
    /// binding across multiple locations).
    Single(String),
    /// Explicit per-location labels (count must match the active locations).
    Multiple(Vec<String>),
}

impl From<&str> for JointLabels {
    fn from(s: &str) -> Self {
        Self::Single(s.to_owned())
    }
}

impl From<String> for JointLabels {
    fn from(s: String) -> Self {
        Self::Single(s)
    }
}

impl From<Vec<String>> for JointLabels {
    fn from(v: Vec<String>) -> Self {
        Self::Multiple(v)
    }
}

impl From<Vec<&str>> for JointLabels {
    fn from(v: Vec<&str>) -> Self {
        Self::Multiple(v.into_iter().map(str::to_owned).collect())
    }
}

/// Resolve labels for `location_count` placements and reject duplicates or
/// collisions with `existing_keys` (except when replacing a single explicit label).
fn resolve_binding_labels(
    labels: &JointLabels,
    location_count: usize,
    existing_keys: &HashMap<String, JointData>,
) -> Result<Vec<String>> {
    let is_single_direct = matches!(labels, JointLabels::Single(_)) && location_count == 1;
    let resolved = match labels {
        JointLabels::Single(name) => {
            if location_count == 1 {
                vec![name.clone()]
            } else {
                (0..location_count).map(|i| format!("{name}{i}")).collect()
            }
        }
        JointLabels::Multiple(names) => {
            if names.len() != location_count {
                return Err(B123dError::invalid_argument(format!(
                    "{} labels were given for {location_count} locations",
                    names.len()
                )));
            }
            names.clone()
        }
    };

    let mut seen = HashSet::with_capacity(resolved.len());
    for name in &resolved {
        if !seen.insert(name.as_str()) {
            return Err(B123dError::invalid_argument(format!(
                "Joint labels must be unique, got {resolved:?}"
            )));
        }
    }

    if !is_single_direct {
        let taken: Vec<&str> = resolved
            .iter()
            .filter(|name| existing_keys.contains_key(name.as_str()))
            .map(String::as_str)
            .collect();
        if !taken.is_empty() {
            return Err(B123dError::invalid_argument(format!(
                "Joint label(s) {taken:?} already exist on the part; assign directly to replace a joint"
            )));
        }
    }

    Ok(resolved)
}

/// Bind `joint` directly to a standalone [`Shape`] under `label`.
///
/// Updates `joint`'s label, parent hash key, and cached parent frame.
pub fn bind_joint_to_shape(
    joint: &mut impl JointType,
    owner: &mut Shape,
    label: impl Into<String>,
) -> Result<()> {
    let key = label.into();
    let owner_frame = owner.location();
    let owner_key = (!owner.is_null()).then(|| owner.hash_code());
    joint.set_label(key.clone());
    joint.set_binding(owner_key, owner_frame);
    let data = joint.to_joint_data();
    JointDict::from_shape(owner).add_joint(key, data);
    Ok(())
}

/// Bind `joint` into an active [`BuildPart`], once at each active location in
/// `builder.effective_locations()`.
///
/// Returns the bound labels in placement order.
pub fn bind_joint_to_part(
    joint: &mut impl JointType,
    builder: &mut BuildPart,
    labels: impl Into<JointLabels>,
) -> Result<Vec<String>> {
    let labels = labels.into();
    let locations = builder.scope.effective_locations();
    let resolved = resolve_binding_labels(&labels, locations.len(), &builder.joints)?;
    for (loc, name) in locations.iter().zip(resolved.iter()) {
        let mut placed = joint.to_joint_data();
        placed.label = name.clone();
        placed.relative_location = *loc * placed.relative_location;
        placed.parent_key = None;
        builder.joints.insert(name.clone(), placed);
    }
    joint.set_label(resolved[0].clone());
    joint.set_relative_location(locations[0] * joint.relative_location());
    joint.set_binding(None, Location::identity());
    Ok(resolved)
}

/// Bind `joint` into a nested [`BuildSheet`], once at each active location in
/// `builder.effective_locations()`, to be handed off to its enclosing `BuildPart`.
///
/// Returns the bound labels in placement order.
pub fn bind_joint_to_sheet(
    joint: &mut impl JointType,
    builder: &mut BuildSheet,
    labels: impl Into<JointLabels>,
) -> Result<Vec<String>> {
    let labels = labels.into();
    let locations = builder.scope.effective_locations();
    let resolved = resolve_binding_labels(&labels, locations.len(), &builder.joints)?;
    for (loc, name) in locations.iter().zip(resolved.iter()) {
        let mut placed = joint.to_joint_data();
        placed.label = name.clone();
        placed.relative_location = *loc * placed.relative_location;
        placed.parent_key = None;
        builder.joints.insert(name.clone(), placed);
    }
    joint.set_label(resolved[0].clone());
    joint.set_relative_location(locations[0] * joint.relative_location());
    joint.set_binding(None, Location::identity());
    Ok(resolved)
}

// ---------------------------------------------------------------------------
// Common `JointType` trait
// ---------------------------------------------------------------------------

/// Common contract implemented by all five concrete kinematic joint types:
/// [`RigidJoint`], [`RevoluteJoint`], [`LinearJoint`], [`CylindricalJoint`],
/// and [`BallJoint`].
pub trait JointType: Sized {
    /// User-assigned joint label.
    fn label(&self) -> &str;

    /// Update the joint label.
    fn set_label(&mut self, label: impl Into<String>);

    /// Kinematic joint classification.
    fn kind(&self) -> JointKind;

    /// Joint coordinate frame relative to the owning part.
    fn relative_location(&self) -> Location;

    /// Update the joint's local transform relative to its owner.
    fn set_relative_location(&mut self, loc: Location);

    /// Cached parent frame (identity when unbound).
    fn parent_frame(&self) -> Location;

    /// Optional owning shape hash key.
    fn parent_key(&self) -> Option<u64>;

    /// Update binding metadata (`parent_key`, `parent_frame`).
    fn set_binding(&mut self, parent_key: Option<u64>, parent_frame: Location);

    /// Whether this joint is currently bound to a parent shape.
    #[inline]
    fn is_bound(&self) -> bool {
        self.parent_key().is_some()
    }

    /// World-space [`Location`] using the cached parent frame.
    #[inline]
    fn location(&self) -> Location {
        self.parent_frame() * self.relative_location()
    }

    /// World-space [`Location`] relative to an explicit owning `owner` shape.
    #[inline]
    fn global_location(&self, owner: &Shape) -> Location {
        owner.location() * self.relative_location()
    }

    /// Convert to serializable [`JointData`] for storage in `Shape::joints`.
    fn to_joint_data(&self) -> JointData;

    /// Build a CAD visual glyph representing this joint.
    ///
    /// When `owner` is supplied, the glyph is scaled from `owner`'s bounding
    /// box diagonal and placed at `self.global_location(owner)`.
    fn symbol(&self, owner: Option<&Shape>) -> Result<Compound>;

    /// Return a moved copy of a free (unbound) joint.
    ///
    /// Returns [`B123dError::InvalidArgument`] if the joint is already bound.
    fn moved(&self, loc: Location) -> Result<Self>;

    /// Rebind this joint from `old_owner` to `new_owner` (or free it when
    /// `new_owner` is `None`) while preserving its global location.
    fn reparent(&mut self, old_owner: Option<&Shape>, new_owner: Option<&Shape>) {
        let old_frame = old_owner
            .map(Shape::location)
            .unwrap_or_else(|| self.parent_frame());
        let new_frame = new_owner
            .map(Shape::location)
            .unwrap_or_else(Location::identity);
        let new_rel = new_frame.inverse() * old_frame * self.relative_location();
        self.set_relative_location(new_rel);
        self.set_binding(new_owner.map(Shape::hash_code), new_frame);
    }
}

/// Angles accepted by [`BallJoint::relative_to`] and [`BallJoint::connect_to`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BallAngles {
    /// Intrinsic XYZ Euler angles in degrees, range-checked **as given**
    /// (matching upstream `test_angles_are_checked_as_given`).
    Euler(f64, f64, f64),
    /// Pre-built [`Rotation`], range-checked by `rotation.orientation()`
    /// (matching upstream `test_a_rotation_is_checked_by_its_angles`).
    Rotation(Rotation),
}

impl From<(f64, f64, f64)> for BallAngles {
    fn from((rx, ry, rz): (f64, f64, f64)) -> Self {
        Self::Euler(rx, ry, rz)
    }
}

impl From<Rotation> for BallAngles {
    fn from(rot: Rotation) -> Self {
        Self::Rotation(rot)
    }
}

// ---------------------------------------------------------------------------
// RigidJoint
// ---------------------------------------------------------------------------

/// A rigid joint fixes two components together with 0 degrees of freedom.
#[derive(Clone, Debug, PartialEq)]
pub struct RigidJoint {
    /// User-assigned joint label.
    pub label: String,
    /// Joint location relative to its bound owning shape.
    pub relative_location: Location,
    /// Optional owning shape hash key.
    pub parent_key: Option<u64>,
    /// Cached parent frame (used for `location()` when unbound from direct shape ref).
    pub parent_frame: Location,
    /// Snapshot of the last connected joint, if any.
    pub connected_to: Option<JointData>,
}

impl RigidJoint {
    /// Create a labeled [`RigidJoint`] at `joint_location`.
    pub fn new(label: impl Into<String>, joint_location: Location) -> Self {
        Self {
            label: label.into(),
            relative_location: joint_location,
            parent_key: None,
            parent_frame: Location::identity(),
            connected_to: None,
        }
    }

    /// Create an unlabeled free [`RigidJoint`] at `joint_location`.
    #[inline]
    pub fn free(joint_location: Location) -> Self {
        Self::new("", joint_location)
    }

    /// Reconstruct a [`RigidJoint`] from serialized [`JointData`].
    pub fn from_joint_data(data: &JointData) -> Self {
        Self {
            label: data.label.clone(),
            relative_location: data.relative_location,
            parent_key: data.parent_key,
            parent_frame: Location::identity(),
            connected_to: None,
        }
    }

    /// Bind this joint to `owner` under `label`.
    pub fn bind_to(&mut self, owner: &mut Shape, label: impl Into<String>) -> Result<()> {
        bind_joint_to_shape(self, owner, label)
    }

    /// Relative location placing `other`'s owning part so its joint coincides
    /// with `self` (in `self`'s parent frame).
    #[inline]
    pub fn relative_to(&self, other: &RigidJoint) -> Location {
        self.relative_location * other.relative_location.inverse()
    }

    /// Compute the world location placing `other`'s part so `other` coincides
    /// with `self` (matching upstream `RigidJoint.connect_to` / `attach`).
    #[inline]
    pub fn connect_to(&mut self, other: &RigidJoint) -> Location {
        self.connected_to = Some(other.to_joint_data());
        self.location() * other.relative_location.inverse()
    }

    /// Connect this [`RigidJoint`] to a [`RevoluteJoint`], returning the
    /// transform placing `other`'s part.
    pub fn connect_to_revolute(
        &mut self,
        other: &mut RevoluteJoint,
        angle: Option<f64>,
    ) -> Result<Location> {
        let rel = other.relative_to(self, angle)?.inverse();
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Connect this [`RigidJoint`] to a [`LinearJoint`], returning the
    /// transform placing `other`'s part.
    pub fn connect_to_linear(
        &mut self,
        other: &mut LinearJoint,
        position: Option<f64>,
    ) -> Result<Location> {
        let rel = other.relative_to(self, position)?.inverse();
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Connect this [`RigidJoint`] to a [`CylindricalJoint`], returning the
    /// transform placing `other`'s part.
    pub fn connect_to_cylindrical(
        &mut self,
        other: &mut CylindricalJoint,
        position: Option<f64>,
        angle: Option<f64>,
    ) -> Result<Location> {
        let rel = other.relative_to(self, position, angle)?.inverse();
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Connect this [`RigidJoint`] to a [`BallJoint`], returning the
    /// transform placing `other`'s part.
    pub fn connect_to_ball(
        &mut self,
        other: &BallJoint,
        angles: Option<BallAngles>,
    ) -> Result<Location> {
        let rel = other.relative_to(self, angles)?.inverse();
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Attach `other_shape` (via its `other_joint`) to `self` mounted on `owner`.
    ///
    /// `owner` stays stationary; `other_shape` is relocated in place.
    pub fn attach(
        &mut self,
        owner: &Shape,
        other_joint: &mut RigidJoint,
        other_shape: &mut Shape,
    ) -> Result<Location> {
        let target = connect_joint_locations(
            owner.location(),
            &self.to_joint_data(),
            &other_joint.to_joint_data(),
        );
        other_shape.locate(target)?;
        other_joint.set_binding(Some(other_shape.hash_code()), target);
        self.connected_to = Some(other_joint.to_joint_data());
        Ok(target)
    }

    /// Build a CAD triad symbol scaled from `reference_size` and placed at `loc`.
    pub fn symbol_at(&self, reference_size: f64, loc: Location) -> Result<Compound> {
        let size = (reference_size / 12.0).max(TOLERANCE * 100.0);
        let triad = Compound::make_triad(size)?;
        let placed = triad.as_shape().located(loc)?;
        Compound::try_from(placed)
    }
}

impl JointType for RigidJoint {
    #[inline]
    fn label(&self) -> &str {
        &self.label
    }

    #[inline]
    fn set_label(&mut self, label: impl Into<String>) {
        self.label = label.into();
    }

    #[inline]
    fn kind(&self) -> JointKind {
        JointKind::Rigid
    }

    #[inline]
    fn relative_location(&self) -> Location {
        self.relative_location
    }

    #[inline]
    fn set_relative_location(&mut self, loc: Location) {
        self.relative_location = loc;
    }

    #[inline]
    fn parent_frame(&self) -> Location {
        self.parent_frame
    }

    #[inline]
    fn parent_key(&self) -> Option<u64> {
        self.parent_key
    }

    #[inline]
    fn set_binding(&mut self, parent_key: Option<u64>, parent_frame: Location) {
        self.parent_key = parent_key;
        self.parent_frame = parent_frame;
    }

    fn to_joint_data(&self) -> JointData {
        let mut data = JointData::rigid(self.label.clone(), self.relative_location);
        data.parent_key = self.parent_key;
        data
    }

    fn symbol(&self, owner: Option<&Shape>) -> Result<Compound> {
        let loc = owner
            .map(|o| self.global_location(o))
            .unwrap_or_else(|| self.location());
        self.symbol_at(reference_size_of(owner), loc)
    }

    fn moved(&self, loc: Location) -> Result<Self> {
        if self.is_bound() {
            return Err(B123dError::invalid_argument(format!(
                "Joint '{}' is bound to a part and cannot be moved",
                self.label
            )));
        }
        let mut copy = self.clone();
        copy.relative_location = loc * copy.relative_location;
        Ok(copy)
    }
}

// ---------------------------------------------------------------------------
// RevoluteJoint
// ---------------------------------------------------------------------------

/// A revolute (hinge) joint allowing rotation about a single axis.
#[derive(Clone, Debug, PartialEq)]
pub struct RevoluteJoint {
    /// User-assigned joint label.
    pub label: String,
    /// Rotation axis relative to its bound owning shape.
    pub relative_axis: Axis,
    /// Reference direction normal to `relative_axis` defining zero angle.
    pub angle_reference: Vector,
    /// Whether `angle_reference` was explicitly supplied by the caller.
    pub angle_reference_provided: bool,
    /// `(min, max)` angular travel limits in degrees.
    pub angular_range: (f64, f64),
    /// Last applied angle in degrees, if any.
    pub angle: Option<f64>,
    /// Joint coordinate frame relative to the owning part.
    pub relative_location: Location,
    /// Optional owning shape hash key.
    pub parent_key: Option<u64>,
    /// Cached parent frame.
    pub parent_frame: Location,
    /// Snapshot of the last connected joint, if any.
    pub connected_to: Option<JointData>,
}

impl RevoluteJoint {
    /// Create a [`RevoluteJoint`] rotating about `axis`.
    ///
    /// Validates that `angle_reference` (if provided) is normal to `axis`.
    pub fn new(
        label: impl Into<String>,
        axis: Axis,
        angle_reference: Option<Vector>,
        angular_range: (f64, f64),
    ) -> Result<Self> {
        let (angle_ref, provided) = validate_angle_reference(axis, angle_reference)?;
        let rel_loc = axis.location();
        Ok(Self {
            label: label.into(),
            relative_axis: axis,
            angle_reference: angle_ref,
            angle_reference_provided: provided,
            angular_range,
            angle: None,
            relative_location: rel_loc,
            parent_key: None,
            parent_frame: Location::identity(),
            connected_to: None,
        })
    }

    /// Create an unlabeled free [`RevoluteJoint`] with full `[0, 360]` range.
    pub fn free(axis: Axis) -> Result<Self> {
        Self::new("", axis, None, (0.0, 360.0))
    }

    /// Bind this joint to `owner` under `label`.
    pub fn bind_to(&mut self, owner: &mut Shape, label: impl Into<String>) -> Result<()> {
        bind_joint_to_shape(self, owner, label)
    }

    /// Clamp `angle_deg` to `self.angular_range`.
    #[inline]
    pub fn clamp_angle(&self, angle_deg: f64) -> f64 {
        clamp_to_range(angle_deg, self.angular_range)
    }

    /// Compute the relative transform from `self` to `other` at `angle` degrees.
    ///
    /// Defaults to `self.angular_range.0` when `angle` is `None`. Returns an
    /// error when `angle` falls outside `self.angular_range`.
    pub fn relative_to(&mut self, other: &RigidJoint, angle: Option<f64>) -> Result<Location> {
        let angle_degrees = angle.unwrap_or(self.angular_range.0);
        check_range("angle", angle_degrees, self.angular_range)?;
        self.angle = Some(angle_degrees);

        // Avoid degenerate zero-angle branch by substituting 360.0 (mirrors upstream).
        let eff_angle = if angle_degrees == 0.0 {
            360.0
        } else {
            angle_degrees
        };
        let joint_frame = if self.angle_reference_provided {
            frame_from_axis_and_ref(self.relative_axis, self.angle_reference, eff_angle)?
        } else {
            self.relative_axis.location() * Rotation::from_euler(0.0, 0.0, eff_angle).to_location()
        };
        Ok(joint_frame * other.relative_location.inverse())
    }

    /// Same as [`Self::relative_to`], clamping `angle` into `self.angular_range`
    /// instead of returning an error.
    pub fn relative_to_clamped(&mut self, other: &RigidJoint, angle: f64) -> Result<Location> {
        self.relative_to(other, Some(self.clamp_angle(angle)))
    }

    /// Compute the world transform placing `other`'s part against `self`.
    pub fn connect_to(&mut self, other: &RigidJoint, angle: Option<f64>) -> Result<Location> {
        let rel = self.relative_to(other, angle)?;
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Attach `other_shape` (via `other_joint`) to `self` mounted on `owner`.
    pub fn attach(
        &mut self,
        owner: &Shape,
        other_joint: &mut RigidJoint,
        other_shape: &mut Shape,
        angle: Option<f64>,
    ) -> Result<Location> {
        let rel = self.relative_to(other_joint, angle)?;
        let target = owner.location() * rel;
        other_shape.locate(target)?;
        other_joint.set_binding(Some(other_shape.hash_code()), target);
        self.connected_to = Some(other_joint.to_joint_data());
        Ok(target)
    }
}

impl JointType for RevoluteJoint {
    #[inline]
    fn label(&self) -> &str {
        &self.label
    }

    #[inline]
    fn set_label(&mut self, label: impl Into<String>) {
        self.label = label.into();
    }

    #[inline]
    fn kind(&self) -> JointKind {
        JointKind::Revolute
    }

    #[inline]
    fn relative_location(&self) -> Location {
        self.relative_location
    }

    #[inline]
    fn set_relative_location(&mut self, loc: Location) {
        self.relative_location = loc;
        self.relative_axis = Axis::from_location(loc);
    }

    #[inline]
    fn parent_frame(&self) -> Location {
        self.parent_frame
    }

    #[inline]
    fn parent_key(&self) -> Option<u64> {
        self.parent_key
    }

    #[inline]
    fn set_binding(&mut self, parent_key: Option<u64>, parent_frame: Location) {
        self.parent_key = parent_key;
        self.parent_frame = parent_frame;
    }

    fn to_joint_data(&self) -> JointData {
        let mut data = JointData::revolute(
            self.label.clone(),
            self.relative_location,
            Some(self.angular_range),
        );
        data.parent_key = self.parent_key;
        data
    }

    fn symbol(&self, owner: Option<&Shape>) -> Result<Compound> {
        let radius = (reference_size_of(owner) / 30.0).max(TOLERANCE * 100.0);
        let axis_line = Edge::make_line((0.0, 0.0, 0.0), (0.0, 0.0, radius * 10.0))?;
        let circle = Edge::make_circle(radius, Plane::xy(), 0.0, 360.0)?;
        let ref_tick = Edge::make_line((0.0, 0.0, 0.0), (radius, 0.0, 0.0))?;
        let comp = Compound::from_shapes([axis_line.0, circle.0, ref_tick.0])?;
        let loc = owner
            .map(|o| self.global_location(o))
            .unwrap_or_else(|| self.location());
        let moved = comp.as_shape().moved(loc)?;
        Compound::try_from(moved)
    }

    fn moved(&self, loc: Location) -> Result<Self> {
        if self.is_bound() {
            return Err(B123dError::invalid_argument(format!(
                "Joint '{}' is bound to a part and cannot be moved",
                self.label
            )));
        }
        let mut copy = self.clone();
        copy.relative_location = loc * copy.relative_location;
        copy.relative_axis = transform_axis(copy.relative_axis, loc);
        copy.angle_reference = rotate_direction(copy.angle_reference, loc);
        Ok(copy)
    }
}

// ---------------------------------------------------------------------------
// LinearJoint
// ---------------------------------------------------------------------------

/// A linear (prismatic/slider) joint allowing translation along a single axis.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearJoint {
    /// User-assigned joint label.
    pub label: String,
    /// Original construction axis.
    pub axis: Axis,
    /// Axis relative to the bound owning shape.
    pub relative_axis: Axis,
    /// `(min, max)` linear travel limits.
    pub linear_range: (f64, f64),
    /// Last applied linear position, if any.
    pub position: Option<f64>,
    /// Last applied angle (when coupled with a [`RevoluteJoint`]), if any.
    pub angle: Option<f64>,
    /// Joint coordinate frame relative to the owning part.
    pub relative_location: Location,
    /// Optional owning shape hash key.
    pub parent_key: Option<u64>,
    /// Cached parent frame.
    pub parent_frame: Location,
    /// Snapshot of the last connected joint, if any.
    pub connected_to: Option<JointData>,
}

impl LinearJoint {
    /// Create a [`LinearJoint`] sliding along `axis` within `linear_range`.
    pub fn new(label: impl Into<String>, axis: Axis, linear_range: (f64, f64)) -> Self {
        Self {
            label: label.into(),
            axis,
            relative_axis: axis,
            linear_range,
            position: None,
            angle: None,
            relative_location: axis.location(),
            parent_key: None,
            parent_frame: Location::identity(),
            connected_to: None,
        }
    }

    /// Create an unlabeled free [`LinearJoint`] with range `(0.0, f64::INFINITY)`.
    pub fn free(axis: Axis) -> Self {
        Self::new("", axis, (0.0, f64::INFINITY))
    }

    /// Bind this joint to `owner` under `label`.
    pub fn bind_to(&mut self, owner: &mut Shape, label: impl Into<String>) -> Result<()> {
        bind_joint_to_shape(self, owner, label)
    }

    /// Clamp `position` to `self.linear_range`.
    #[inline]
    pub fn clamp_position(&self, position: f64) -> f64 {
        clamp_to_range(position, self.linear_range)
    }

    /// Compute the relative transform from `self` to a [`RigidJoint`] at `position`.
    pub fn relative_to(&mut self, other: &RigidJoint, position: Option<f64>) -> Result<Location> {
        let pos = position.unwrap_or_else(|| default_linear_position(self.linear_range));
        check_range("position", pos, self.linear_range)?;
        self.position = Some(pos);
        self.angle = Some(0.0);

        let joint_rel = Location::from_position(
            self.relative_axis.position + self.relative_axis.direction * pos,
        );
        Ok(joint_rel * other.relative_location.inverse())
    }

    /// Same as [`Self::relative_to`], clamping `position` into `self.linear_range`.
    pub fn relative_to_clamped(&mut self, other: &RigidJoint, position: f64) -> Result<Location> {
        self.relative_to(other, Some(self.clamp_position(position)))
    }

    /// Compute the relative transform from `self` to a [`RevoluteJoint`] at
    /// linear `position` and angular `angle` (degrees).
    pub fn relative_to_revolute(
        &mut self,
        other: &RevoluteJoint,
        position: Option<f64>,
        angle: Option<f64>,
    ) -> Result<Location> {
        let pos = position.unwrap_or_else(|| default_linear_position(self.linear_range));
        check_range("position", pos, self.linear_range)?;
        let ang = angle.unwrap_or(other.angular_range.0);
        check_range("angle", ang, other.angular_range)?;

        self.position = Some(pos);
        self.angle = Some(ang);

        let rotated_ref = other.angle_reference.rotate(other.relative_axis, ang);
        let rot_loc = Plane::new(
            Vector::ZERO,
            Some(rotated_ref),
            other.relative_axis.direction,
        )?
        .location();
        let joint_rel = Location::from_position(
            self.relative_axis.position + self.relative_axis.direction * pos,
        ) * rot_loc;
        let other_rel = Location::from_position(other.relative_axis.position);
        Ok(joint_rel * other_rel.inverse())
    }

    /// Compute the world transform placing `other`'s part against `self`.
    pub fn connect_to(&mut self, other: &RigidJoint, position: Option<f64>) -> Result<Location> {
        let rel = self.relative_to(other, position)?;
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Compute the world transform placing a [`RevoluteJoint`]'s part against `self`.
    pub fn connect_to_revolute(
        &mut self,
        other: &RevoluteJoint,
        position: Option<f64>,
        angle: Option<f64>,
    ) -> Result<Location> {
        let rel = self.relative_to_revolute(other, position, angle)?;
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Attach `other_shape` (via `other_joint`) to `self` mounted on `owner`.
    pub fn attach(
        &mut self,
        owner: &Shape,
        other_joint: &mut RigidJoint,
        other_shape: &mut Shape,
        position: Option<f64>,
    ) -> Result<Location> {
        let rel = self.relative_to(other_joint, position)?;
        let target = owner.location() * rel;
        other_shape.locate(target)?;
        other_joint.set_binding(Some(other_shape.hash_code()), target);
        self.connected_to = Some(other_joint.to_joint_data());
        Ok(target)
    }

    /// Attach `other_shape` (via a [`RevoluteJoint`]) to `self` mounted on `owner`.
    pub fn attach_revolute(
        &mut self,
        owner: &Shape,
        other_joint: &mut RevoluteJoint,
        other_shape: &mut Shape,
        position: Option<f64>,
        angle: Option<f64>,
    ) -> Result<Location> {
        let rel = self.relative_to_revolute(other_joint, position, angle)?;
        let target = owner.location() * rel;
        other_shape.locate(target)?;
        other_joint.set_binding(Some(other_shape.hash_code()), target);
        self.connected_to = Some(other_joint.to_joint_data());
        Ok(target)
    }
}

impl JointType for LinearJoint {
    #[inline]
    fn label(&self) -> &str {
        &self.label
    }

    #[inline]
    fn set_label(&mut self, label: impl Into<String>) {
        self.label = label.into();
    }

    #[inline]
    fn kind(&self) -> JointKind {
        JointKind::Linear
    }

    #[inline]
    fn relative_location(&self) -> Location {
        self.relative_location
    }

    #[inline]
    fn set_relative_location(&mut self, loc: Location) {
        self.relative_location = loc;
        self.relative_axis = Axis::from_location(loc);
    }

    #[inline]
    fn parent_frame(&self) -> Location {
        self.parent_frame
    }

    #[inline]
    fn parent_key(&self) -> Option<u64> {
        self.parent_key
    }

    #[inline]
    fn set_binding(&mut self, parent_key: Option<u64>, parent_frame: Location) {
        self.parent_key = parent_key;
        self.parent_frame = parent_frame;
    }

    fn to_joint_data(&self) -> JointData {
        let mut data = JointData::linear(
            self.label.clone(),
            self.relative_location,
            Some(self.linear_range),
        );
        data.parent_key = self.parent_key;
        data
    }

    fn symbol(&self, owner: Option<&Shape>) -> Result<Compound> {
        let (lo, hi) = symbol_linear_bounds(self.linear_range);
        let radius = ((hi - lo) / 15.0).max(TOLERANCE * 100.0);
        let axis_line = Edge::make_line((0.0, 0.0, lo), (0.0, 0.0, hi))?;
        let circle = Edge::make_circle(radius, Plane::xy(), 0.0, 360.0)?;
        let comp = Compound::from_shapes([axis_line.0, circle.0])?;
        let loc = owner
            .map(|o| self.global_location(o))
            .unwrap_or_else(|| self.location());
        let moved = comp.as_shape().moved(loc)?;
        Compound::try_from(moved)
    }

    fn moved(&self, loc: Location) -> Result<Self> {
        if self.is_bound() {
            return Err(B123dError::invalid_argument(format!(
                "Joint '{}' is bound to a part and cannot be moved",
                self.label
            )));
        }
        let mut copy = self.clone();
        copy.relative_location = loc * copy.relative_location;
        copy.relative_axis = transform_axis(copy.relative_axis, loc);
        Ok(copy)
    }
}

// ---------------------------------------------------------------------------
// CylindricalJoint
// ---------------------------------------------------------------------------

/// A cylindrical (screw-like) joint combining translation along and rotation
/// about a single axis.
#[derive(Clone, Debug, PartialEq)]
pub struct CylindricalJoint {
    /// User-assigned joint label.
    pub label: String,
    /// Original construction axis.
    pub axis: Axis,
    /// Axis relative to the bound owning shape.
    pub relative_axis: Axis,
    /// Reference direction normal to `relative_axis` defining zero angle.
    pub angle_reference: Vector,
    /// `(min, max)` linear travel limits.
    pub linear_range: (f64, f64),
    /// `(min, max)` angular travel limits in degrees.
    pub angular_range: (f64, f64),
    /// Last applied linear position, if any.
    pub position: Option<f64>,
    /// Last applied angle in degrees, if any.
    pub angle: Option<f64>,
    /// Joint coordinate frame relative to the owning part.
    pub relative_location: Location,
    /// Optional owning shape hash key.
    pub parent_key: Option<u64>,
    /// Cached parent frame.
    pub parent_frame: Location,
    /// Snapshot of the last connected joint, if any.
    pub connected_to: Option<JointData>,
}

impl CylindricalJoint {
    /// Create a [`CylindricalJoint`] along `axis` with optional `angle_reference`,
    /// `linear_range`, and `angular_range` (degrees).
    pub fn new(
        label: impl Into<String>,
        axis: Axis,
        angle_reference: Option<Vector>,
        linear_range: (f64, f64),
        angular_range: (f64, f64),
    ) -> Result<Self> {
        let (angle_ref, _) = validate_angle_reference(axis, angle_reference)?;
        Ok(Self {
            label: label.into(),
            axis,
            relative_axis: axis,
            angle_reference: angle_ref,
            linear_range,
            angular_range,
            position: None,
            angle: None,
            relative_location: axis.location(),
            parent_key: None,
            parent_frame: Location::identity(),
            connected_to: None,
        })
    }

    /// Create an unlabeled free [`CylindricalJoint`] with default ranges.
    pub fn free(axis: Axis) -> Result<Self> {
        Self::new("", axis, None, (0.0, f64::INFINITY), (0.0, 360.0))
    }

    /// Bind this joint to `owner` under `label`.
    pub fn bind_to(&mut self, owner: &mut Shape, label: impl Into<String>) -> Result<()> {
        bind_joint_to_shape(self, owner, label)
    }

    /// Clamp `position` to `self.linear_range`.
    #[inline]
    pub fn clamp_position(&self, position: f64) -> f64 {
        clamp_to_range(position, self.linear_range)
    }

    /// Clamp `angle_deg` to `self.angular_range`.
    #[inline]
    pub fn clamp_angle(&self, angle_deg: f64) -> f64 {
        clamp_to_range(angle_deg, self.angular_range)
    }

    /// Compute the relative transform from `self` to `other` at `(position, angle)`.
    pub fn relative_to(
        &mut self,
        other: &RigidJoint,
        position: Option<f64>,
        angle: Option<f64>,
    ) -> Result<Location> {
        let pos = position.unwrap_or_else(|| default_linear_position(self.linear_range));
        check_range("position", pos, self.linear_range)?;
        let ang = angle.unwrap_or_else(|| default_angle_value(self.angular_range));
        check_range("angle", ang, self.angular_range)?;

        self.position = Some(pos);
        self.angle = Some(ang);

        let joint_rel_pos = Location::from_position(
            self.relative_axis.position + self.relative_axis.direction * pos,
        );
        let rotated_ref = self.angle_reference.rotate(self.relative_axis, ang);
        let joint_rot = Plane::new(
            Vector::ZERO,
            Some(rotated_ref),
            self.relative_axis.direction,
        )?
        .location();
        Ok(joint_rel_pos * joint_rot * other.relative_location.inverse())
    }

    /// Same as [`Self::relative_to`], clamping both `position` and `angle`.
    pub fn relative_to_clamped(
        &mut self,
        other: &RigidJoint,
        position: f64,
        angle: f64,
    ) -> Result<Location> {
        self.relative_to(
            other,
            Some(self.clamp_position(position)),
            Some(self.clamp_angle(angle)),
        )
    }

    /// Compute the world transform placing `other`'s part against `self`.
    pub fn connect_to(
        &mut self,
        other: &RigidJoint,
        position: Option<f64>,
        angle: Option<f64>,
    ) -> Result<Location> {
        let rel = self.relative_to(other, position, angle)?;
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Attach `other_shape` (via `other_joint`) to `self` mounted on `owner`.
    pub fn attach(
        &mut self,
        owner: &Shape,
        other_joint: &mut RigidJoint,
        other_shape: &mut Shape,
        position: Option<f64>,
        angle: Option<f64>,
    ) -> Result<Location> {
        let rel = self.relative_to(other_joint, position, angle)?;
        let target = owner.location() * rel;
        other_shape.locate(target)?;
        other_joint.set_binding(Some(other_shape.hash_code()), target);
        self.connected_to = Some(other_joint.to_joint_data());
        Ok(target)
    }
}

impl JointType for CylindricalJoint {
    #[inline]
    fn label(&self) -> &str {
        &self.label
    }

    #[inline]
    fn set_label(&mut self, label: impl Into<String>) {
        self.label = label.into();
    }

    #[inline]
    fn kind(&self) -> JointKind {
        JointKind::Cylindrical
    }

    #[inline]
    fn relative_location(&self) -> Location {
        self.relative_location
    }

    #[inline]
    fn set_relative_location(&mut self, loc: Location) {
        self.relative_location = loc;
        self.relative_axis = Axis::from_location(loc);
    }

    #[inline]
    fn parent_frame(&self) -> Location {
        self.parent_frame
    }

    #[inline]
    fn parent_key(&self) -> Option<u64> {
        self.parent_key
    }

    #[inline]
    fn set_binding(&mut self, parent_key: Option<u64>, parent_frame: Location) {
        self.parent_key = parent_key;
        self.parent_frame = parent_frame;
    }

    fn to_joint_data(&self) -> JointData {
        let mut data = JointData::cylindrical(
            self.label.clone(),
            self.relative_location,
            Some(self.linear_range),
            Some(self.angular_range),
        );
        data.parent_key = self.parent_key;
        data
    }

    fn symbol(&self, owner: Option<&Shape>) -> Result<Compound> {
        let (lo, hi) = symbol_linear_bounds(self.linear_range);
        let radius = ((hi - lo) / 15.0).max(TOLERANCE * 100.0);
        let axis_line = Edge::make_line((0.0, 0.0, lo), (0.0, 0.0, hi))?;
        let circle = Edge::make_circle(radius, Plane::xy(), 0.0, 360.0)?;
        let ref_tick = Edge::make_line((0.0, 0.0, 0.0), (radius, 0.0, 0.0))?;
        let comp = Compound::from_shapes([axis_line.0, circle.0, ref_tick.0])?;
        let loc = owner
            .map(|o| self.global_location(o))
            .unwrap_or_else(|| self.location());
        let moved = comp.as_shape().moved(loc)?;
        Compound::try_from(moved)
    }

    fn moved(&self, loc: Location) -> Result<Self> {
        if self.is_bound() {
            return Err(B123dError::invalid_argument(format!(
                "Joint '{}' is bound to a part and cannot be moved",
                self.label
            )));
        }
        let mut copy = self.clone();
        copy.relative_location = loc * copy.relative_location;
        copy.relative_axis = transform_axis(copy.relative_axis, loc);
        copy.angle_reference = rotate_direction(copy.angle_reference, loc);
        Ok(copy)
    }
}

// ---------------------------------------------------------------------------
// BallJoint
// ---------------------------------------------------------------------------

/// A spherical gimbal joint allowing rotation about all three axes.
#[derive(Clone, Debug, PartialEq)]
pub struct BallJoint {
    /// User-assigned joint label.
    pub label: String,
    /// Joint location relative to its bound owning shape.
    pub relative_location: Location,
    /// Per-axis `(min, max)` angular limits in degrees for `[X, Y, Z]`.
    pub angular_range: [(f64, f64); 3],
    /// Reference plane relative to the part defining zero degrees of rotation.
    pub angle_reference: Plane,
    /// Optional owning shape hash key.
    pub parent_key: Option<u64>,
    /// Cached parent frame.
    pub parent_frame: Location,
    /// Snapshot of the last connected joint, if any.
    pub connected_to: Option<JointData>,
}

impl BallJoint {
    /// Create a [`BallJoint`] at `joint_location` with `[X, Y, Z]` angular limits
    /// and reference plane `angle_reference`.
    pub fn new(
        label: impl Into<String>,
        joint_location: Location,
        angular_range: [(f64, f64); 3],
        angle_reference: Plane,
    ) -> Self {
        Self {
            label: label.into(),
            relative_location: joint_location,
            angular_range,
            angle_reference,
            parent_key: None,
            parent_frame: Location::identity(),
            connected_to: None,
        }
    }

    /// Create an unlabeled free [`BallJoint`] with `[0, 360]` limits on each axis.
    pub fn free(joint_location: Location) -> Self {
        Self::new(
            "",
            joint_location,
            [(0.0, 360.0), (0.0, 360.0), (0.0, 360.0)],
            Plane::xy(),
        )
    }

    /// Bind this joint to `owner` under `label`.
    pub fn bind_to(&mut self, owner: &mut Shape, label: impl Into<String>) -> Result<()> {
        bind_joint_to_shape(self, owner, label)
    }

    /// Clamp `(rx, ry, rz)` Euler angles (degrees) into `self.angular_range`.
    #[inline]
    pub fn clamp_angles(&self, angles: (f64, f64, f64)) -> (f64, f64, f64) {
        (
            clamp_to_range(angles.0, self.angular_range[0]),
            clamp_to_range(angles.1, self.angular_range[1]),
            clamp_to_range(angles.2, self.angular_range[2]),
        )
    }

    fn angles_in_range(&self, values: [f64; 3]) -> bool {
        values
            .iter()
            .zip(self.angular_range.iter())
            .all(|(&val, &(lo, hi))| {
                val >= lo - BALL_RANGE_TOL_DEG && val <= hi + BALL_RANGE_TOL_DEG
            })
    }

    /// Compute the relative transform from `self` to `other` at `angles`.
    ///
    /// Matches upstream range semantics:
    /// - `BallAngles::Euler(rx, ry, rz)` values are checked as given.
    /// - `BallAngles::Rotation(rot)` is checked via its extracted orientation.
    pub fn relative_to(&self, other: &RigidJoint, angles: Option<BallAngles>) -> Result<Location> {
        let (angle_rot, as_given) = match angles {
            Some(BallAngles::Rotation(rot)) => (rot.to_location(), None),
            Some(BallAngles::Euler(rx, ry, rz)) => (
                Rotation::from_euler(rx, ry, rz).to_location(),
                Some([rx, ry, rz]),
            ),
            None => (
                Rotation::from_euler(
                    self.angular_range[0].0,
                    self.angular_range[1].0,
                    self.angular_range[2].0,
                )
                .to_location(),
                None,
            ),
        };

        let rotation = angle_rot * self.angle_reference.location();
        let raw_ok = as_given.is_some_and(|vals| self.angles_in_range(vals));
        let orient = rotation.orientation();
        if !raw_ok && !self.angles_in_range([orient.x, orient.y, orient.z]) {
            return Err(B123dError::invalid_argument(format!(
                "angles ({angles:?}) must be in range {:?}",
                self.angular_range
            )));
        }

        Ok(self.relative_location * rotation * other.relative_location.inverse())
    }

    /// Same as [`Self::relative_to`], clamping `angles` into `self.angular_range`.
    pub fn relative_to_clamped(
        &self,
        other: &RigidJoint,
        angles: (f64, f64, f64),
    ) -> Result<Location> {
        let (rx, ry, rz) = self.clamp_angles(angles);
        self.relative_to(other, Some(BallAngles::Euler(rx, ry, rz)))
    }

    /// Compute the world transform placing `other`'s part against `self`.
    pub fn connect_to(
        &mut self,
        other: &RigidJoint,
        angles: Option<BallAngles>,
    ) -> Result<Location> {
        let rel = self.relative_to(other, angles)?;
        self.connected_to = Some(other.to_joint_data());
        Ok(self.parent_frame * rel)
    }

    /// Attach `other_shape` (via `other_joint`) to `self` mounted on `owner`.
    pub fn attach(
        &mut self,
        owner: &Shape,
        other_joint: &mut RigidJoint,
        other_shape: &mut Shape,
        angles: Option<BallAngles>,
    ) -> Result<Location> {
        let rel = self.relative_to(other_joint, angles)?;
        let target = owner.location() * rel;
        other_shape.locate(target)?;
        other_joint.set_binding(Some(other_shape.hash_code()), target);
        self.connected_to = Some(other_joint.to_joint_data());
        Ok(target)
    }
}

impl JointType for BallJoint {
    #[inline]
    fn label(&self) -> &str {
        &self.label
    }

    #[inline]
    fn set_label(&mut self, label: impl Into<String>) {
        self.label = label.into();
    }

    #[inline]
    fn kind(&self) -> JointKind {
        JointKind::Ball
    }

    #[inline]
    fn relative_location(&self) -> Location {
        self.relative_location
    }

    #[inline]
    fn set_relative_location(&mut self, loc: Location) {
        self.relative_location = loc;
    }

    #[inline]
    fn parent_frame(&self) -> Location {
        self.parent_frame
    }

    #[inline]
    fn parent_key(&self) -> Option<u64> {
        self.parent_key
    }

    #[inline]
    fn set_binding(&mut self, parent_key: Option<u64>, parent_frame: Location) {
        self.parent_key = parent_key;
        self.parent_frame = parent_frame;
    }

    fn to_joint_data(&self) -> JointData {
        let mut data = JointData::ball(
            self.label.clone(),
            self.relative_location,
            Some(self.angular_range[0]),
        );
        data.parent_key = self.parent_key;
        data
    }

    fn symbol(&self, owner: Option<&Shape>) -> Result<Compound> {
        let radius = (reference_size_of(owner) / 30.0).max(TOLERANCE * 100.0);
        let plane_x = self.angle_reference;
        let plane_y = plane_x.rotated((90.0, 0.0, 0.0), RotationOrder::default());
        let plane_z = plane_x.rotated((0.0, 90.0, 0.0), RotationOrder::default());

        let circle_x = Edge::make_circle(radius, plane_x, 0.0, 360.0)?;
        let circle_y = Edge::make_circle(radius, plane_y, 0.0, 360.0)?;
        let circle_z = Edge::make_circle(radius, plane_z, 0.0, 360.0)?;

        let label_opts = TextOptions::new((radius / 5.0).max(TOLERANCE * 10.0))
            .with_font("singleline")
            .with_text_align(TextAlign::Center, TextAlign::Center)
            .with_uniform_align(Align::Center);
        let rot90 = Rotation::from_euler(90.0, 0.0, 0.0).to_location();

        let loc_x =
            circle_x.location_at(0.125, PositionMode::Parameter, FrameMethod::Corrected, None)?
                * rot90;
        let loc_y =
            circle_y.location_at(0.625, PositionMode::Parameter, FrameMethod::Corrected, None)?
                * rot90;
        let loc_z =
            circle_z.location_at(0.125, PositionMode::Parameter, FrameMethod::Corrected, None)?
                * rot90;

        let mut parts: Vec<Shape> = vec![circle_x.0, circle_y.0, circle_z.0];
        for (txt, label_loc) in [("X", loc_x), ("Y", loc_y), ("Z", loc_z)] {
            if let Ok(lbl) = Compound::make_text(txt, &label_opts) {
                if let Ok(placed) = lbl.as_shape().located(label_loc) {
                    parts.push(placed);
                }
            }
        }

        let comp = Compound::from_shapes(parts)?;
        let loc = owner
            .map(|o| self.global_location(o))
            .unwrap_or_else(|| self.location());
        let moved = comp.as_shape().moved(loc)?;
        Compound::try_from(moved)
    }

    fn moved(&self, loc: Location) -> Result<Self> {
        if self.is_bound() {
            return Err(B123dError::invalid_argument(format!(
                "Joint '{}' is bound to a part and cannot be moved",
                self.label
            )));
        }
        let mut copy = self.clone();
        copy.relative_location = loc * copy.relative_location;
        Ok(copy)
    }
}

// ---------------------------------------------------------------------------
// AnyJoint polymorphic wrapper
// ---------------------------------------------------------------------------

/// Sum type over all five concrete kinematic joint kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum AnyJoint {
    Rigid(RigidJoint),
    Revolute(RevoluteJoint),
    Linear(LinearJoint),
    Cylindrical(CylindricalJoint),
    Ball(BallJoint),
}

impl AnyJoint {
    /// Kinematic joint kind.
    #[inline]
    pub fn kind(&self) -> JointKind {
        match self {
            Self::Rigid(_) => JointKind::Rigid,
            Self::Revolute(_) => JointKind::Revolute,
            Self::Linear(_) => JointKind::Linear,
            Self::Cylindrical(_) => JointKind::Cylindrical,
            Self::Ball(_) => JointKind::Ball,
        }
    }

    /// Joint label.
    #[inline]
    pub fn label(&self) -> &str {
        match self {
            Self::Rigid(j) => &j.label,
            Self::Revolute(j) => &j.label,
            Self::Linear(j) => &j.label,
            Self::Cylindrical(j) => &j.label,
            Self::Ball(j) => &j.label,
        }
    }

    /// World-space [`Location`] relative to `owner`.
    pub fn global_location(&self, owner: &Shape) -> Location {
        match self {
            Self::Rigid(j) => j.global_location(owner),
            Self::Revolute(j) => j.global_location(owner),
            Self::Linear(j) => j.global_location(owner),
            Self::Cylindrical(j) => j.global_location(owner),
            Self::Ball(j) => j.global_location(owner),
        }
    }

    /// Build the CAD visual glyph for this joint.
    pub fn symbol(&self, owner: Option<&Shape>) -> Result<Compound> {
        match self {
            Self::Rigid(j) => j.symbol(owner),
            Self::Revolute(j) => j.symbol(owner),
            Self::Linear(j) => j.symbol(owner),
            Self::Cylindrical(j) => j.symbol(owner),
            Self::Ball(j) => j.symbol(owner),
        }
    }

    /// Convert to serializable [`JointData`].
    pub fn to_joint_data(&self) -> JointData {
        match self {
            Self::Rigid(j) => j.to_joint_data(),
            Self::Revolute(j) => j.to_joint_data(),
            Self::Linear(j) => j.to_joint_data(),
            Self::Cylindrical(j) => j.to_joint_data(),
            Self::Ball(j) => j.to_joint_data(),
        }
    }
}

impl From<RigidJoint> for AnyJoint {
    fn from(j: RigidJoint) -> Self {
        Self::Rigid(j)
    }
}

impl From<RevoluteJoint> for AnyJoint {
    fn from(j: RevoluteJoint) -> Self {
        Self::Revolute(j)
    }
}

impl From<LinearJoint> for AnyJoint {
    fn from(j: LinearJoint) -> Self {
        Self::Linear(j)
    }
}

impl From<CylindricalJoint> for AnyJoint {
    fn from(j: CylindricalJoint) -> Self {
        Self::Cylindrical(j)
    }
}

impl From<BallJoint> for AnyJoint {
    fn from(j: BallJoint) -> Self {
        Self::Ball(j)
    }
}

// ---------------------------------------------------------------------------
// Unit tests (mirrors upstream `test_joints.py`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::builder::Builder;
    use b123d_core::enums::Mode;
    use b123d_topology::Solid;

    fn make_box(dx: f64, dy: f64, dz: f64) -> Shape {
        Solid::make_box(dx, dy, dz).expect("make_box").into_shape()
    }

    fn assert_vec_close(a: Vector, b: (f64, f64, f64), tol: f64) {
        assert!(
            (a.x - b.0).abs() <= tol && (a.y - b.1).abs() <= tol && (a.z - b.2).abs() <= tol,
            "expected ({}, {}, {}), got ({}, {}, {})",
            b.0,
            b.1,
            b.2,
            a.x,
            a.y,
            a.z
        );
    }

    #[test]
    fn rigid_joint_attach_and_symbol() {
        let mut base = make_box(1.0, 1.0, 1.0);
        let mut j1 = RigidJoint::free(Location::from_position((0.5, 0.5, 1.0)));
        j1.bind_to(&mut base, "top").unwrap();

        let mut top = make_box(1.0, 1.0, 1.0);
        let mut j2 = RigidJoint::free(Location::from_position((0.5, 0.5, 0.0)));
        j2.bind_to(&mut top, "bottom").unwrap();

        j1.attach(&base, &mut j2, &mut top).unwrap();
        let bb = top.bounding_box().unwrap();
        assert_vec_close(bb.min(), (0.0, 0.0, 1.0), 1e-5);
        assert_vec_close(bb.max(), (1.0, 1.0, 2.0), 1e-5);

        let sym = j2.symbol(Some(&top)).unwrap();
        assert_vec_close(sym.location().position, (0.5, 0.5, 1.0), 1e-6);
        assert_vec_close(sym.location().orientation(), (0.0, 0.0, 0.0), 1e-6);
    }

    #[test]
    fn revolute_joint_angle_reference_range_clamping_and_symbol() {
        let mut base = make_box(1.0, 1.0, 1.0);
        let mut j1 = RevoluteJoint::new(
            "top",
            Axis::new((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)).unwrap(),
            Some(Vector::new(1.0, 0.0, 0.0)),
            (0.0, 180.0),
        )
        .unwrap();
        j1.bind_to(&mut base, "top").unwrap();

        let mut top = make_box(1.0, 0.5, 1.0);
        let mut j2 = RigidJoint::free(Location::from_position((0.5, 0.25, 0.0)));
        j2.bind_to(&mut top, "bottom").unwrap();

        j1.attach(&base, &mut j2, &mut top, Some(90.0)).unwrap();
        let bb = top.bounding_box().unwrap();
        assert_vec_close(bb.min(), (-0.25, -0.5, 1.0), 1e-5);
        assert_vec_close(bb.max(), (0.25, 0.5, 2.0), 1e-5);
        assert_vec_close(j2.global_location(&top).position, (0.0, 0.0, 1.0), 1e-6);
        assert_vec_close(
            j2.global_location(&top).orientation(),
            (0.0, 0.0, 90.0),
            1e-6,
        );

        // Out-of-range error + explicit clamping
        assert!(j1.relative_to(&j2, Some(270.0)).is_err());
        assert_eq!(j1.clamp_angle(270.0), 180.0);
        assert_eq!(j1.clamp_angle(-10.0), 0.0);
        assert!(j1.relative_to_clamped(&j2, 270.0).is_ok());

        // Non-normal angle_reference rejected
        assert!(RevoluteJoint::new(
            "bad",
            Axis::Z,
            Some(Vector::new(1.0, 0.0, 1.0)),
            (0.0, 180.0),
        )
        .is_err());

        // Symbol has 3 edges
        let sym = j1.symbol(Some(&base)).unwrap();
        assert_eq!(sym.edges().len(), 3);
    }

    #[test]
    fn revolute_joint_tilted_axis_and_order() {
        let mut base = make_box(1.0, 1.0, 1.0);
        let axis = Axis::new((1.0, 2.0, 3.0), (1.0, 0.0, 1.0)).unwrap();
        let reference = Vector::new(0.0, 1.0, 0.0);
        let mut hinge = RevoluteJoint::new("hinge", axis, Some(reference), (0.0, 360.0)).unwrap();
        hinge.bind_to(&mut base, "hinge").unwrap();

        let mut pin_part = make_box(1.0, 1.0, 1.0);
        let pin_loc = Location::from_position_and_orientation(
            (0.5, 0.2, -0.3),
            (10.0, 20.0, 30.0),
            RotationOrder::default(),
        );
        let mut pin = RigidJoint::free(pin_loc);
        pin.bind_to(&mut pin_part, "pin").unwrap();

        hinge
            .attach(&base, &mut pin, &mut pin_part, Some(35.0))
            .unwrap();
        let global = pin.global_location(&pin_part);
        let turned = reference.rotate(Axis::new((0.0, 0.0, 0.0), axis.direction).unwrap(), 35.0);
        assert_vec_close(global.position, (1.0, 2.0, 3.0), 1e-6);
        assert_vec_close(
            global.z_axis().direction,
            (axis.direction.x, axis.direction.y, axis.direction.z),
            1e-6,
        );
        assert_vec_close(
            global.x_axis().direction,
            (turned.x, turned.y, turned.z),
            1e-6,
        );
    }

    #[test]
    fn linear_joint_rigid_and_revolute_with_clamping() {
        let mut base = make_box(1.0, 1.0, 1.0);
        let mut j1 = LinearJoint::new(
            "slide",
            Axis::new((0.0, 0.5, 1.0), (1.0, 0.0, 0.0)).unwrap(),
            (0.0, 1.0),
        );
        j1.bind_to(&mut base, "slide").unwrap();

        let mut top = make_box(1.0, 1.0, 1.0);
        let mut j2 = RigidJoint::free(Location::from_position((0.5, 0.5, 0.0)));
        j2.bind_to(&mut top, "bottom").unwrap();

        j1.attach(&base, &mut j2, &mut top, Some(0.25)).unwrap();
        let bb = top.bounding_box().unwrap();
        assert_vec_close(bb.min(), (-0.25, 0.0, 1.0), 1e-5);
        assert_vec_close(bb.max(), (0.75, 1.0, 2.0), 1e-5);

        assert!(j1.relative_to(&j2, Some(5.0)).is_err());
        assert_eq!(j1.clamp_position(5.0), 1.0);
        assert!(j1.relative_to_clamped(&j2, 5.0).is_ok());

        // Coupled with RevoluteJoint (XY-centered geometry with identity TopLoc_Location)
        let mut rev_top = Solid::make_box_two_pts((-0.5, -0.25, 0.0), (0.5, 0.25, 1.0))
            .unwrap()
            .into_shape();
        let mut j_rev = RevoluteJoint::new(
            "rev",
            Axis::Z,
            Some(Vector::new(1.0, 0.0, 0.0)),
            (0.0, 180.0),
        )
        .unwrap();
        j_rev.bind_to(&mut rev_top, "rev").unwrap();

        j1.attach_revolute(&base, &mut j_rev, &mut rev_top, Some(0.25), Some(90.0))
            .unwrap();
        let rev_bb = rev_top.bounding_box().unwrap();
        assert_vec_close(rev_bb.min(), (0.0, 0.0, 1.0), 1e-5);
        assert_vec_close(rev_bb.max(), (0.5, 1.0, 2.0), 1e-5);
        assert!(j1
            .relative_to_revolute(&j_rev, Some(5.0), Some(90.0))
            .is_err());
        assert!(j1
            .relative_to_revolute(&j_rev, Some(0.5), Some(270.0))
            .is_err());

        assert_eq!(j1.symbol(Some(&base)).unwrap().edges().len(), 2);
    }

    #[test]
    fn cylindrical_joint_motion_range_and_symbol() {
        let mut base = make_box(1.0, 1.0, 1.0);
        let mut j1 = CylindricalJoint::new(
            "base",
            Axis::new((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)).unwrap(),
            Some(Vector::new(1.0, 0.0, 0.0)),
            (0.0, 1.0),
            (0.0, 90.0),
        )
        .unwrap();
        j1.bind_to(&mut base, "base").unwrap();

        let mut dowel = make_box(0.5, 0.5, 1.0);
        let mut j2 = RigidJoint::free(Location::identity());
        j2.bind_to(&mut dowel, "bottom").unwrap();

        j1.attach(&base, &mut j2, &mut dowel, Some(0.25), Some(90.0))
            .unwrap();
        assert_vec_close(j2.global_location(&dowel).position, (0.0, 0.0, 0.75), 1e-6);

        assert!(j1.relative_to(&j2, Some(5.0), Some(30.0)).is_err());
        assert!(j1.relative_to(&j2, Some(0.5), Some(270.0)).is_err());
        assert_eq!(j1.clamp_position(5.0), 1.0);
        assert_eq!(j1.clamp_angle(270.0), 90.0);
        assert!(j1.relative_to_clamped(&j2, 5.0, 270.0).is_ok());

        assert_eq!(j1.symbol(Some(&base)).unwrap().edges().len(), 3);
    }

    #[test]
    fn ball_joint_range_semantics_clamping_and_symbol() {
        let rod = RigidJoint::free(Location::identity());

        // Euler tuple angles are checked as given (not via wrapped orientation readback).
        let ball_full = BallJoint::free(Location::identity());
        for angles in [
            (0.0, 0.0, 270.0),
            (350.0, 0.0, 0.0),
            (0.0, 100.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 360.0),
        ] {
            let placed = ball_full
                .relative_to(&rod, Some(BallAngles::Euler(angles.0, angles.1, angles.2)))
                .unwrap();
            let expected = Rotation::from_euler(angles.0, angles.1, angles.2).to_location();
            assert!(placed.approx_eq(&expected, 1e-6));
        }

        // Negative angles rejected on [0, 360] range
        assert!(ball_full
            .relative_to(&rod, Some(BallAngles::Euler(-10.0, 0.0, 0.0)))
            .is_err());

        // Rotation variant checked via extracted orientation with tolerance
        let ball_limited = BallJoint::new(
            "limited",
            Location::from_position((0.5, 0.5, 1.0)),
            [(-14.0, 14.0), (-14.0, 14.0), (0.0, 360.0)],
            Plane::xy(),
        );
        assert!(ball_limited
            .relative_to(
                &rod,
                Some(BallAngles::Rotation(Rotation::from_euler(5.0, 10.0, 0.0))),
            )
            .is_ok());
        assert!(ball_limited
            .relative_to(
                &rod,
                Some(BallAngles::Rotation(Rotation::from_euler(
                    5.0, 10.0, -1e-12
                ))),
            )
            .is_ok());
        assert!(ball_limited
            .relative_to(
                &rod,
                Some(BallAngles::Rotation(Rotation::from_euler(20.0, 0.0, 0.0))),
            )
            .is_err());
        assert_eq!(
            ball_limited.clamp_angles((45.0, -30.0, 400.0)),
            (14.0, -14.0, 360.0)
        );

        let sym = ball_limited.symbol(None).unwrap();
        assert!(sym.edges().len() >= 3);
    }

    #[test]
    fn builder_binding_multi_locations_and_free_move_rules() {
        let mut part = BuildPart::new();
        let mut j = RigidJoint::free(Location::from_position((0.0, 0.0, 1.0)));
        let locs = vec![
            Location::from_position((10.0, 0.0, 0.0)),
            Location::from_position((20.0, 0.0, 0.0)),
        ];
        let labels = part
            .with_locations(locs, |p| bind_joint_to_part(&mut j, p, "hole"))
            .unwrap();
        assert_eq!(labels, vec!["hole0", "hole1"]);
        assert_vec_close(
            part.joints["hole0"].relative_location.position,
            (10.0, 0.0, 1.0),
            1e-6,
        );
        assert_vec_close(
            part.joints["hole1"].relative_location.position,
            (20.0, 0.0, 1.0),
            1e-6,
        );

        // Free joint moves cleanly; bound joint rejects moved()
        let free = RigidJoint::free(Location::from_position((1.0, 2.0, 3.0)));
        let moved = free
            .moved(Location::from_position((10.0, 0.0, 0.0)))
            .unwrap();
        assert_vec_close(moved.relative_location.position, (11.0, 2.0, 3.0), 1e-6);

        let mut owner = make_box(2.0, 2.0, 2.0);
        let mut bound = free;
        bound.bind_to(&mut owner, "mount").unwrap();
        assert!(bound
            .moved(Location::from_position((1.0, 0.0, 0.0)))
            .is_err());

        // Global location tracks owner placement
        owner
            .locate(Location::from_position((5.0, 0.0, 0.0)))
            .unwrap();
        assert_vec_close(
            bound.global_location(&owner).position,
            (6.0, 2.0, 3.0),
            1e-6,
        );

        // BuildSheet joint binding handoff map works
        let params = b123d_topology::SheetMetalParameters::from_thickness(1.0).unwrap();
        let mut sheet =
            BuildSheet::with_placements(vec![Location::identity()], params, Mode::Add).unwrap();
        let mut sj = RigidJoint::free(Location::identity());
        let s_labels = bind_joint_to_sheet(&mut sj, &mut sheet, "tab").unwrap();
        assert_eq!(s_labels, vec!["tab"]);
        assert!(sheet.joints.contains_key("tab"));
    }
}
