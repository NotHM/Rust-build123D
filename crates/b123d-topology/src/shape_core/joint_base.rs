//! Assembly joints ([`Joint`], [`JointDict`]) and metadata builders/accessors
//! on [`Shape`].
//!
//! Mirrors upstream `build123d/topology/shape_core.py` (`Joint`, `JointDict`,
//! and `label` / `color` / `material` metadata accessors) over
//! `Shape::joints: HashMap<String, JointData>`.

use std::collections::HashMap;

use b123d_core::geometry::{Color, Location};
use b123d_core::materials::{resolve_material, MaterialSpec};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::gp::Trsf4x4;
use b123d_occt_sys::topo_ds;

use crate::types::{JointData, JointKind, Shape};

// ---------------------------------------------------------------------------
// Internal location helper (avoids depending on `transforms.rs`)
// ---------------------------------------------------------------------------

/// Read `shape`'s OCCT `TopLoc_Location` directly via `topo_ds`, returning
/// [`Location::identity`] for empty or null shapes (matching upstream
/// `Joint._frame_of`).
fn shape_frame_of(shape: &Shape) -> Location {
    if shape.is_empty() {
        return Location::identity();
    }
    topo_ds::shape_get_location(shape.as_occt())
        .ok()
        .and_then(|m| Location::from_trsf4x4(Trsf4x4 { m }).ok())
        .unwrap_or_else(Location::identity)
}

/// Compute the world [`Location`] for a second part so its `other_joint`
/// frame coincides with `parent_joint` mounted on a part at `parent_loc`.
///
/// Satisfies: `result * other_joint.relative_location == parent_loc * parent_joint.relative_location`.
#[inline]
pub fn connect_joint_locations(
    parent_loc: Location,
    parent_joint: &JointData,
    other_joint: &JointData,
) -> Location {
    parent_loc * parent_joint.relative_location * other_joint.relative_location.inverse()
}

/// Return the global (world-space) [`Location`] of the named joint on `owner`,
/// or `None` if no joint with `name` is attached.
pub fn joint_global_location(owner: &Shape, name: &str) -> Option<Location> {
    let data = owner.joints.get(name)?;
    Some(shape_frame_of(owner) * data.relative_location)
}

// ---------------------------------------------------------------------------
// `Joint` wrapper/helper
// ---------------------------------------------------------------------------

/// Ergonomic wrapper around [`JointData`] providing frame-composition,
/// reparenting, and free-joint movement helpers mirroring upstream `Joint`.
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    /// Underlying serializable joint metadata stored in `Shape::joints`.
    pub data: JointData,
}

impl Joint {
    /// Wrap an existing [`JointData`].
    #[inline]
    pub fn new(data: JointData) -> Self {
        Self { data }
    }

    /// Construct a [`JointKind::Rigid`] joint at `relative_location`.
    #[inline]
    pub fn rigid(label: impl Into<String>, relative_location: Location) -> Self {
        Self {
            data: JointData::rigid(label, relative_location),
        }
    }

    /// Construct a [`JointKind::Revolute`] joint with optional angular limits in degrees.
    #[inline]
    pub fn revolute(
        label: impl Into<String>,
        relative_location: Location,
        angle_range: Option<(f64, f64)>,
    ) -> Self {
        Self {
            data: JointData::revolute(label, relative_location, angle_range),
        }
    }

    /// Construct a [`JointKind::Linear`] joint with optional linear travel limits.
    #[inline]
    pub fn linear(
        label: impl Into<String>,
        relative_location: Location,
        linear_range: Option<(f64, f64)>,
    ) -> Self {
        Self {
            data: JointData::linear(label, relative_location, linear_range),
        }
    }

    /// Construct a [`JointKind::Cylindrical`] joint with optional linear and angular limits.
    #[inline]
    pub fn cylindrical(
        label: impl Into<String>,
        relative_location: Location,
        linear_range: Option<(f64, f64)>,
        angle_range: Option<(f64, f64)>,
    ) -> Self {
        Self {
            data: JointData::cylindrical(label, relative_location, linear_range, angle_range),
        }
    }

    /// Construct a [`JointKind::Ball`] joint with optional angular limits in degrees.
    #[inline]
    pub fn ball(
        label: impl Into<String>,
        relative_location: Location,
        angle_range: Option<(f64, f64)>,
    ) -> Self {
        Self {
            data: JointData::ball(label, relative_location, angle_range),
        }
    }

    /// Joint label.
    #[inline]
    pub fn label(&self) -> &str {
        &self.data.label
    }

    /// Kinematic joint kind.
    #[inline]
    pub fn kind(&self) -> JointKind {
        self.data.kind
    }

    /// Local transform relative to the owning shape's frame.
    #[inline]
    pub fn relative_location(&self) -> Location {
        self.data.relative_location
    }

    /// Returns `true` if this joint is currently bound to a parent shape.
    #[inline]
    pub fn is_bound(&self) -> bool {
        self.data.parent_key.is_some()
    }

    /// Borrow the underlying [`JointData`].
    #[inline]
    pub fn as_data(&self) -> &JointData {
        &self.data
    }

    /// Unwrap into the underlying [`JointData`].
    #[inline]
    pub fn into_data(self) -> JointData {
        self.data
    }

    /// Compute this joint's global (world-space) [`Location`] relative to `owner`.
    #[inline]
    pub fn global_location(&self, owner: &Shape) -> Location {
        shape_frame_of(owner) * self.data.relative_location
    }

    /// Compute the relative transform that places `other`'s owning shape so its
    /// joint coincides with `self` (in `self`'s parent frame).
    #[inline]
    pub fn relative_to(&self, other: &JointData) -> Location {
        self.data.relative_location * other.relative_location.inverse()
    }

    /// Return a moved copy of a free (unbound) joint.
    ///
    /// Returns [`B123dError::InvalidArgument`] if the joint is already bound to
    /// a parent shape (matching upstream `Joint.moved`).
    pub fn moved(&self, loc: Location) -> Result<Self> {
        if self.is_bound() {
            return Err(B123dError::invalid_argument(format!(
                "Joint '{}' is bound to a part and cannot be moved; make a free joint at its location instead",
                self.data.label
            )));
        }
        let mut copy = self.clone();
        copy.data.relative_location = loc * copy.data.relative_location;
        Ok(copy)
    }

    /// Rebind this joint from `old_owner` to `new_owner` (or free it when
    /// `new_owner` is `None`) without changing its global location.
    pub fn reparent(&mut self, old_owner: Option<&Shape>, new_owner: Option<&Shape>) {
        let old_frame = old_owner
            .map(shape_frame_of)
            .unwrap_or_else(Location::identity);
        let new_frame = new_owner
            .map(shape_frame_of)
            .unwrap_or_else(Location::identity);
        self.data.relative_location = new_frame.inverse() * old_frame * self.data.relative_location;
        self.data.parent_key = new_owner.map(|s| s.hash_code());
    }
}

impl From<JointData> for Joint {
    #[inline]
    fn from(data: JointData) -> Self {
        Self { data }
    }
}

impl From<Joint> for JointData {
    #[inline]
    fn from(joint: Joint) -> Self {
        joint.data
    }
}

// ---------------------------------------------------------------------------
// `JointDict` mutable view over `Shape::joints`
// ---------------------------------------------------------------------------

/// Managed view over a [`Shape`]'s `joints` map (`HashMap<String, JointData>`),
/// maintaining joint labels, parent hash bindings, and global frame composition.
#[derive(Debug)]
pub struct JointDict<'a> {
    joints: &'a mut HashMap<String, JointData>,
    owner_frame: Location,
    owner_key: Option<u64>,
}

impl<'a> JointDict<'a> {
    /// Wrap a raw `joints` map together with its owning shape frame and hash key.
    #[inline]
    pub fn new(
        joints: &'a mut HashMap<String, JointData>,
        owner_frame: Location,
        owner_key: Option<u64>,
    ) -> Self {
        Self {
            joints,
            owner_frame,
            owner_key,
        }
    }

    /// Open a [`JointDict`] directly over `owner.joints`.
    pub fn from_shape(owner: &'a mut Shape) -> Self {
        let owner_frame = shape_frame_of(owner);
        let owner_key = (!owner.is_null()).then(|| owner.hash_code());
        Self {
            joints: &mut owner.joints,
            owner_frame,
            owner_key,
        }
    }

    /// Attach `joint` under `name`, updating its `label` and `parent_key`.
    ///
    /// If another joint already occupies `name`, it is removed, unbound
    /// (`parent_key = None`), and returned.
    pub fn add_joint(
        &mut self,
        name: impl Into<String>,
        mut joint: JointData,
    ) -> Option<JointData> {
        let key = name.into();
        joint.label = key.clone();
        joint.parent_key = self.owner_key;
        let mut displaced = self.joints.insert(key, joint);
        if let Some(ref mut old) = displaced {
            old.parent_key = None;
        }
        displaced
    }

    /// Look up a joint by name.
    #[inline]
    pub fn get_joint(&self, name: &str) -> Option<&JointData> {
        self.joints.get(name)
    }

    /// Remove and unbind a joint by name, returning it if present.
    pub fn remove_joint(&mut self, name: &str) -> Option<JointData> {
        let mut removed = self.joints.remove(name)?;
        removed.parent_key = None;
        Some(removed)
    }

    /// Return all attached joint names in sorted order.
    pub fn joint_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.joints.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Returns `true` if a joint with `name` is present.
    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.joints.contains_key(name)
    }

    /// Number of attached joints.
    #[inline]
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    /// Returns `true` if no joints are attached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// Clear all attached joints.
    #[inline]
    pub fn clear(&mut self) {
        self.joints.clear();
    }

    /// Compute the global (world-space) [`Location`] of the named joint, or
    /// `None` if absent.
    pub fn joint_global_location(&self, name: &str) -> Option<Location> {
        let data = self.joints.get(name)?;
        Some(self.owner_frame * data.relative_location)
    }

    /// Compute the world [`Location`] for another shape so its `other_joint`
    /// coincides with `parent_joint` mounted at `parent_loc`.
    #[inline]
    pub fn connect_joint_locations(
        parent_loc: Location,
        parent_joint: &JointData,
        other_joint: &JointData,
    ) -> Location {
        connect_joint_locations(parent_loc, parent_joint, other_joint)
    }
}

// ---------------------------------------------------------------------------
// `Shape` metadata builders & joint accessors
// ---------------------------------------------------------------------------

impl Shape {
    /// Builder method setting `self.label`.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.set_label(label);
        self
    }

    /// Mutator setting `self.label`.
    pub fn set_label(&mut self, label: impl Into<String>) -> &mut Self {
        self.label = label.into();
        self
    }

    /// Builder method setting `self.color`.
    pub fn with_color(mut self, color: Color) -> Self {
        self.set_color(Some(color));
        self
    }

    /// Mutator setting or clearing `self.color`.
    pub fn set_color(&mut self, color: Option<Color>) -> &mut Self {
        self.color = color;
        self
    }

    /// Builder method resolving and assigning `self.material`, synchronizing
    /// `self.color` from the resolved PBR properties.
    pub fn with_material(mut self, material: impl Into<MaterialSpec>) -> Result<Self> {
        self.set_material(material)?;
        Ok(self)
    }

    /// Resolve and assign `self.material`, synchronizing `self.color` from the
    /// resolved PBR properties (matching upstream `Shape.material` setter).
    pub fn set_material(&mut self, material: impl Into<MaterialSpec>) -> Result<&mut Self> {
        let resolved = resolve_material(material)?;
        let [r, g, b, a] = resolved.pbr.interpolate_color();
        self.color = Some(Color::new(r, g, b, a));
        self.material = Some(resolved);
        Ok(self)
    }

    /// Clear `self.material` (leaving `self.color` unchanged, matching upstream).
    pub fn clear_material(&mut self) -> &mut Self {
        self.material = None;
        self
    }

    /// Borrow a joint attached to `self` by name.
    #[inline]
    pub fn joint(&self, name: &str) -> Option<&JointData> {
        self.joints.get(name)
    }

    /// Attach `joint` under `name`, updating its `label` and `parent_key`.
    pub fn add_joint(&mut self, name: impl Into<String>, joint: JointData) -> &mut Self {
        JointDict::from_shape(self).add_joint(name, joint);
        self
    }

    /// Remove and unbind a joint by name, returning it if present.
    pub fn remove_joint(&mut self, name: &str) -> Option<JointData> {
        JointDict::from_shape(self).remove_joint(name)
    }

    /// Return all attached joint names in sorted order.
    pub fn joint_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.joints.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Returns `true` if `self` has a joint with `name`.
    #[inline]
    pub fn has_joint(&self, name: &str) -> bool {
        self.joints.contains_key(name)
    }

    /// Compute the global (world-space) [`Location`] of the named joint on
    /// `self`, or `None` if absent.
    #[inline]
    pub fn joint_global_location(&self, name: &str) -> Option<Location> {
        joint_global_location(self, name)
    }

    /// Copy metadata (`label`, `color`, `material`, `joints`,
    /// `for_construction`) from `other` onto `self`.
    #[inline]
    pub fn copy_metadata_from(&mut self, other: &Shape) -> &mut Self {
        self.with_meta_from(other)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_occt_sys::brep_builder;

    fn make_box(dx: f64, dy: f64, dz: f64) -> Shape {
        Shape::from_raw(brep_builder::make_box(dx, dy, dz).expect("make_box"))
    }

    fn place_shape(shape: &Shape, loc: Location) -> Shape {
        let m = loc.to_trsf4x4().m;
        Shape::from_raw(topo_ds::shape_located(shape.as_occt(), &m).expect("shape_located"))
    }

    #[test]
    fn joint_dict_and_global_locations() {
        let raw_box = make_box(10.0, 10.0, 10.0);
        let box_loc = Location::from_position((100.0, 0.0, 0.0));
        let mut part = place_shape(&raw_box, box_loc);

        let j_local = Location::from_position((5.0, 5.0, 10.0));
        let j_data = JointData::rigid("ignored", j_local);

        part.add_joint("top", j_data);
        assert!(part.has_joint("top"));
        assert_eq!(part.joint_names(), vec!["top"]);
        let stored = part.joint("top").unwrap();
        assert_eq!(stored.label, "top");
        assert_eq!(stored.parent_key, Some(part.hash_code()));

        let global = part.joint_global_location("top").unwrap();
        assert!(global.approx_eq(&Location::from_position((105.0, 5.0, 10.0)), 1e-6));

        let other_joint = JointData::rigid("base", Location::from_position((0.0, 0.0, 2.0)));
        let placed_loc = connect_joint_locations(box_loc, stored, &other_joint);
        assert!(placed_loc.approx_eq(&Location::from_position((105.0, 5.0, 8.0)), 1e-6));

        let removed = part.remove_joint("top").unwrap();
        assert_eq!(removed.parent_key, None);
        assert!(!part.has_joint("top"));
        assert!(part.joint_names().is_empty());
    }

    #[test]
    fn joint_wrapper_move_and_reparent() {
        let free = Joint::revolute(
            "hinge",
            Location::from_position((1.0, 2.0, 3.0)),
            Some((0.0, 90.0)),
        );
        assert!(!free.is_bound());
        assert_eq!(free.kind(), JointKind::Revolute);

        let moved = free
            .moved(Location::from_position((10.0, 0.0, 0.0)))
            .unwrap();
        assert!(moved
            .relative_location()
            .approx_eq(&Location::from_position((11.0, 2.0, 3.0)), 1e-6));

        let owner = place_shape(
            &make_box(5.0, 5.0, 5.0),
            Location::from_position((20.0, 0.0, 0.0)),
        );
        let mut bound = moved;
        bound.reparent(None, Some(&owner));
        assert!(bound.is_bound());
        assert!(bound
            .moved(Location::from_position((1.0, 0.0, 0.0)))
            .is_err());
        assert!(bound
            .global_location(&owner)
            .approx_eq(&Location::from_position((11.0, 2.0, 3.0)), 1e-6));
    }

    #[test]
    fn shape_metadata_builders_and_copy() {
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let mut src = make_box(2.0, 2.0, 2.0)
            .with_label("bracket")
            .with_color(red);
        src.add_joint("mount", JointData::rigid("mount", Location::identity()));
        src.for_construction = true;

        assert_eq!(src.label, "bracket");
        assert_eq!(src.color, Some(red));
        assert!(src.has_joint("mount"));

        let mut dst = make_box(4.0, 4.0, 4.0);
        dst.copy_metadata_from(&src);
        assert_eq!(dst.label, "bracket");
        assert_eq!(dst.color, Some(red));
        assert!(dst.has_joint("mount"));
        assert!(dst.for_construction);

        dst.set_material("aluminum").expect("resolve aluminum");
        assert!(dst.material.is_some());
        assert!(dst.color.is_some());

        dst.clear_material();
        assert!(dst.material.is_none());
        assert!(dst.color.is_some());
    }
}
