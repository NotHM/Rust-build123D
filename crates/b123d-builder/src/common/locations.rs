//! Scoped location lists and standard location generators for `b123d-builder`.
//!
//! Mirrors upstream `build123d/build_common.py`:
//!
//! - [`LocationList`]: Sequence of local [`Location`] frames supporting
//!   composition (`*`), concatenation, rigid transforms, edit guards for
//!   product lists, and direct integration with [`BuildScope`] / [`Builder`].
//! - [`Locations`]: Ad-hoc location list constructed from any [`LocationInput`]
//!   items (`Location`, `Pos`, `Rotation`, `Plane`, `Axis`, `Vector`, tuples,
//!   arrays, `Vertex`, `Face`).
//! - [`GridLocations`]: Axis-aligned rectangular grid with [`Align`] support.
//! - [`PolarLocations`]: Circular/arc polar array with optional tangent
//!   rotation and endpoint control.
//! - [`HexLocations`]: Staggered hexagonal array parameterized by minor
//!   (apothem) or major (vertex) radius with [`Align`] support.

use std::f64::consts::FRAC_PI_6;
use std::ops::{Deref, Index, Mul, RangeBounds};

use b123d_core::enums::Align;
use b123d_core::geometry::bbox::to_align_offset;
use b123d_core::geometry::{AlignLike, Axis, Location, LocationLike, Plane, Vector};
use b123d_core::{B123dError, Result};

use crate::common::builder::Builder;
use crate::common::scope::{BuildScope, ScopeGuard};
use crate::common::types::{LocationInput, PlacementLike};

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn extract_align_2d(align: impl AlignLike) -> (Align, Align) {
    let a = align.to_align3();
    (a[0], a[1])
}

#[inline]
fn ensure_finite(value: f64, name: &str) -> Result<f64> {
    if !value.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be finite, got {value}"
        )));
    }
    Ok(value)
}

fn single_placement_location(name: &str, locs: &[Location]) -> Result<Location> {
    if locs.len() == 1 {
        Ok(locs[0])
    } else {
        Err(B123dError::invalid_argument(format!(
            "{name} contains {} locations; PlacementLike requires exactly 1",
            locs.len()
        )))
    }
}

// ---------------------------------------------------------------------------
// LocationList
// ---------------------------------------------------------------------------

/// Stateful sequence of active [`Location`] frames in local construction
/// coordinates.
///
/// Mirrors upstream `build_common.LocationList`. A list built inside an
/// enclosing [`BuildScope`] stores its entries composed with the enclosing
/// locations (`group * own`). When the enclosing group contains more than one
/// location, entries represent a Cartesian product and mutation methods return
/// an error (matching upstream's product-list edit guard).
#[derive(Clone, Debug, PartialEq)]
pub struct LocationList {
    locations: Vec<Location>,
    group: Vec<Location>,
    frozen_own: Option<Vec<Location>>,
    group_inverse: Option<Location>,
}

impl LocationList {
    /// Create a standalone [`LocationList`] with identity enclosing group.
    pub fn new(locations: impl IntoIterator<Item = Location>) -> Self {
        Self {
            locations: locations.into_iter().collect(),
            group: vec![Location::identity()],
            frozen_own: None,
            group_inverse: None,
        }
    }

    /// Create a [`LocationList`] composed with `own_locations` and an explicit
    /// enclosing `group`.
    ///
    /// Mirrors upstream `LocationList(locations, own_locations=..., group=...)`.
    pub fn from_parts(
        locations: Vec<Location>,
        own_locations: Option<Vec<Location>>,
        group: Vec<Location>,
    ) -> Result<Self> {
        let group = if group.is_empty() {
            vec![Location::identity()]
        } else {
            group
        };
        let frozen_own = if group.len() > 1 {
            match own_locations {
                Some(own) => Some(own),
                None => {
                    return Err(B123dError::invalid_argument(
                        "own_locations are required for a group of several locations",
                    ));
                }
            }
        } else {
            None
        };
        let group_inverse = if group.len() == 1 && group[0] != Location::identity() {
            Some(group[0].inverse())
        } else {
            None
        };
        Ok(Self {
            locations,
            group,
            frozen_own,
            group_inverse,
        })
    }

    /// Construct a [`LocationList`] composed onto `scope.active_locations()`
    /// (`outer * inner`, matching upstream `Locations._move_to_existing`).
    pub fn with_scope(locations: impl IntoIterator<Item = Location>, scope: &BuildScope) -> Self {
        let own: Vec<Location> = locations.into_iter().collect();
        let group = scope.active_locations().to_vec();
        let composed = Locations::move_to_existing(&own, &group);
        Self::from_parts(composed, Some(own), group)
            .expect("own_locations is always supplied to LocationList::with_scope")
    }

    /// Borrow all locations in local construction coordinates.
    #[inline]
    pub fn locations(&self) -> &[Location] {
        &self.locations
    }

    /// Alias matching upstream `LocationList.local_locations`.
    #[inline]
    pub fn local_locations(&self) -> &[Location] {
        &self.locations
    }

    /// Locations before composition with any enclosing context group.
    ///
    /// Mirrors upstream `LocationList._own_locations`.
    pub fn own_locations(&self) -> Vec<Location> {
        if let Some(ref own) = self.frozen_own {
            return own.clone();
        }
        match self.group_inverse {
            None => self.locations.clone(),
            Some(inv) => self.locations.iter().map(|&loc| inv * loc).collect(),
        }
    }

    /// Enclosing group locations that this list was composed with.
    #[inline]
    pub fn group(&self) -> &[Location] {
        &self.group
    }

    /// Return `true` when this list is a frozen product of a multi-location
    /// enclosing context.
    #[inline]
    pub fn is_product(&self) -> bool {
        self.frozen_own.is_some()
    }

    /// Consume this list and return its underlying `Vec<Location>`.
    #[inline]
    pub fn into_vec(self) -> Vec<Location> {
        self.locations
    }

    /// Number of locations stored in this list.
    #[inline]
    pub fn len(&self) -> usize {
        self.locations.len()
    }

    /// Return `true` if this list contains no locations.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.locations.is_empty()
    }

    /// Iterate over stored locations by value.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = Location> + '_ {
        self.locations.iter().copied()
    }

    /// Return a copy of this list preserving group and own-location metadata.
    #[inline]
    pub fn copy_list(&self) -> Self {
        self.clone()
    }

    fn check_editable(&self) -> Result<()> {
        if self.frozen_own.is_some() {
            Err(B123dError::invalid_argument(format!(
                "LocationList was made inside a context of {} locations, so its \
                 entries are a product that can't be changed or added to",
                self.group.len()
            )))
        } else {
            Ok(())
        }
    }

    /// Append a location (fails if this list is a frozen product).
    pub fn push(&mut self, location: Location) -> Result<()> {
        self.check_editable()?;
        self.locations.push(location);
        Ok(())
    }

    /// Append multiple locations (fails if this list is a frozen product).
    pub fn extend(&mut self, locations: impl IntoIterator<Item = Location>) -> Result<()> {
        self.check_editable()?;
        self.locations.extend(locations);
        Ok(())
    }

    /// Insert a location at `index` (fails if this list is a frozen product).
    pub fn insert(&mut self, index: usize, location: Location) -> Result<()> {
        self.check_editable()?;
        if index > self.locations.len() {
            return Err(B123dError::invalid_argument(format!(
                "insert index {index} out of bounds for length {}",
                self.locations.len()
            )));
        }
        self.locations.insert(index, location);
        Ok(())
    }

    /// Remove and return the location at `index` (fails if this list is a
    /// frozen product or `index` is out of bounds).
    pub fn remove(&mut self, index: usize) -> Result<Location> {
        self.check_editable()?;
        if index >= self.locations.len() {
            return Err(B123dError::invalid_argument(format!(
                "remove index {index} out of bounds for length {}",
                self.locations.len()
            )));
        }
        Ok(self.locations.remove(index))
    }

    /// Pop and return the last location (fails if this list is a frozen product).
    pub fn pop(&mut self) -> Result<Option<Location>> {
        self.check_editable()?;
        Ok(self.locations.pop())
    }

    /// Clear all locations (fails if this list is a frozen product).
    pub fn clear(&mut self) -> Result<()> {
        self.check_editable()?;
        self.locations.clear();
        Ok(())
    }

    /// Reverse locations in place (fails if this list is a frozen product).
    pub fn reverse(&mut self) -> Result<()> {
        self.check_editable()?;
        self.locations.reverse();
        Ok(())
    }

    /// Sort locations in place using `compare` (fails if this list is a frozen
    /// product).
    pub fn sort_by<F>(&mut self, compare: F) -> Result<()>
    where
        F: FnMut(&Location, &Location) -> std::cmp::Ordering,
    {
        self.check_editable()?;
        self.locations.sort_by(compare);
        Ok(())
    }

    /// Return a sliced [`LocationList`] mirroring upstream `__getitem__(slice)`.
    ///
    /// A slice of a frozen product list stands on its own with identity group.
    pub fn slice<R>(&self, range: R) -> Self
    where
        R: RangeBounds<usize>,
    {
        let len = self.locations.len();
        let start = match range.start_bound() {
            std::ops::Bound::Included(&i) => i,
            std::ops::Bound::Excluded(&i) => i.saturating_add(1),
            std::ops::Bound::Unbounded => 0,
        }
        .min(len);
        let end = match range.end_bound() {
            std::ops::Bound::Included(&i) => i.saturating_add(1),
            std::ops::Bound::Excluded(&i) => i,
            std::ops::Bound::Unbounded => len,
        }
        .min(len);
        let sliced = if start < end {
            self.locations[start..end].to_vec()
        } else {
            Vec::new()
        };
        let group = if self.frozen_own.is_none() {
            self.group.clone()
        } else {
            vec![Location::identity()]
        };
        Self::from_parts(sliced, None, group)
            .expect("single-location or identity group never requires own_locations")
    }

    /// Concatenate this list with additional locations (fails if this list is a
    /// frozen product).
    ///
    /// Mirrors upstream `LocationList.__add__`.
    pub fn concat(&self, other: impl IntoIterator<Item = Location>) -> Result<Self> {
        self.check_editable()?;
        let mut combined = self.locations.clone();
        combined.extend(other);
        Self::from_parts(combined, None, self.group.clone())
    }

    /// Compose two location lists (`outer * inner` using `other.own_locations()`
    /// so any enclosing context group is not applied twice).
    ///
    /// Mirrors upstream `LocationList.__mul__`.
    pub fn compose(&self, other: &LocationList) -> Self {
        let self_own = self.own_locations();
        let other_own = other.own_locations();

        let mut composed = Vec::with_capacity(self.locations.len() * other_own.len());
        for &outer in &self.locations {
            for &inner in &other_own {
                composed.push(outer * inner);
            }
        }

        let mut own_composed = Vec::with_capacity(self_own.len() * other_own.len());
        for &outer in &self_own {
            for &inner in &other_own {
                own_composed.push(outer * inner);
            }
        }

        Self::from_parts(composed, Some(own_composed), self.group.clone())
            .expect("own_locations is always supplied to LocationList::compose")
    }

    /// Move this list as a whole by `location` (`placement * entry`).
    ///
    /// Mirrors upstream `LocationList.moved`.
    pub fn moved(&self, location: impl LocationLike) -> Self {
        let placement = location.to_location();
        let moved_locs: Vec<Location> = self
            .locations
            .iter()
            .map(|&entry| placement * entry)
            .collect();
        let group = if self.frozen_own.is_none() {
            self.group.clone()
        } else {
            vec![Location::identity()]
        };
        Self::from_parts(moved_locs, None, group)
            .expect("single-location or identity group never requires own_locations")
    }

    /// Execute `f` with this list's locations composed onto `scope`.
    #[inline]
    pub fn apply_to_scope<R>(
        &self,
        scope: &mut BuildScope,
        f: impl FnOnce(&mut BuildScope) -> R,
    ) -> R {
        scope.with_locations(self.own_locations(), f)
    }

    /// Execute `f` with this list's locations composed onto `builder`.
    #[inline]
    pub fn apply_in<B: Builder + ?Sized, R>(
        &self,
        builder: &mut B,
        f: impl FnOnce(&mut B) -> R,
    ) -> R {
        builder.with_locations(self.own_locations(), f)
    }

    /// Enter this list's locations in `builder`, returning an RAII guard.
    #[must_use]
    pub fn enter_in<'a, B: Builder + ?Sized>(&self, builder: &'a mut B) -> ScopeGuard<'a, B> {
        builder.enter_locations(self.own_locations())
    }
}

impl Default for LocationList {
    #[inline]
    fn default() -> Self {
        Self::new(std::iter::empty())
    }
}

impl Deref for LocationList {
    type Target = [Location];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.locations
    }
}

impl AsRef<[Location]> for LocationList {
    #[inline]
    fn as_ref(&self) -> &[Location] {
        &self.locations
    }
}

impl Index<usize> for LocationList {
    type Output = Location;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.locations[index]
    }
}

impl IntoIterator for LocationList {
    type Item = Location;
    type IntoIter = std::vec::IntoIter<Location>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.locations.into_iter()
    }
}

impl<'a> IntoIterator for &'a LocationList {
    type Item = Location;
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, Location>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.locations.iter().copied()
    }
}

impl From<Vec<Location>> for LocationList {
    #[inline]
    fn from(locations: Vec<Location>) -> Self {
        Self::new(locations)
    }
}

impl From<LocationList> for Vec<Location> {
    #[inline]
    fn from(list: LocationList) -> Self {
        list.locations
    }
}

impl PlacementLike for LocationList {
    fn to_placement_location(&self) -> Result<Location> {
        single_placement_location("LocationList", &self.locations)
    }
}

impl Mul<&LocationList> for &LocationList {
    type Output = LocationList;

    #[inline]
    fn mul(self, rhs: &LocationList) -> Self::Output {
        self.compose(rhs)
    }
}

impl Mul<LocationList> for LocationList {
    type Output = LocationList;

    #[inline]
    fn mul(self, rhs: LocationList) -> Self::Output {
        self.compose(&rhs)
    }
}

impl Mul<&LocationList> for LocationList {
    type Output = LocationList;

    #[inline]
    fn mul(self, rhs: &LocationList) -> Self::Output {
        self.compose(rhs)
    }
}

impl Mul<LocationList> for &LocationList {
    type Output = LocationList;

    #[inline]
    fn mul(self, rhs: LocationList) -> Self::Output {
        self.compose(&rhs)
    }
}

impl Mul<LocationList> for Location {
    type Output = LocationList;

    #[inline]
    fn mul(self, rhs: LocationList) -> Self::Output {
        rhs.moved(self)
    }
}

impl Mul<&LocationList> for Location {
    type Output = LocationList;

    #[inline]
    fn mul(self, rhs: &LocationList) -> Self::Output {
        rhs.moved(self)
    }
}

impl Mul<LocationList> for Plane {
    type Output = LocationList;

    #[inline]
    fn mul(self, rhs: LocationList) -> Self::Output {
        rhs.moved(self)
    }
}

impl Mul<&LocationList> for Plane {
    type Output = LocationList;

    #[inline]
    fn mul(self, rhs: &LocationList) -> Self::Output {
        rhs.moved(self)
    }
}

// ---------------------------------------------------------------------------
// Locations
// ---------------------------------------------------------------------------

/// Location generator constructed from arbitrary [`LocationInput`] items.
///
/// Mirrors upstream `build_common.Locations`.
#[derive(Clone, Debug, PartialEq)]
pub struct Locations {
    list: LocationList,
}

impl Locations {
    /// Construct a [`Locations`] list from any iterable of [`LocationInput`]
    /// values (`Location`, `Pos`, `Rotation`, `Plane`, `Axis`, `Vector`,
    /// 2D/3D tuples or arrays, `Vertex`, `Face`).
    pub fn new<I, P>(pts: I) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: LocationInput,
    {
        let mut local = Vec::new();
        for pt in pts {
            local.push(pt.into_location()?);
        }
        Ok(Self {
            list: LocationList::new(local),
        })
    }

    /// Construct a [`Locations`] list composed onto `scope.active_locations()`.
    pub fn in_scope<I, P>(pts: I, scope: &BuildScope) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: LocationInput,
    {
        let mut local = Vec::new();
        for pt in pts {
            local.push(pt.into_location()?);
        }
        Ok(Self {
            list: LocationList::with_scope(local, scope),
        })
    }

    /// Construct a [`Locations`] wrapper directly from `Vec<Location>`.
    #[inline]
    pub fn from_locations(locations: Vec<Location>) -> Self {
        Self {
            list: LocationList::new(locations),
        }
    }

    /// Compose `local_locations` as a group onto every frame in `existing`
    /// (`group_center * local`), preserving rotation of existing frames.
    ///
    /// Mirrors upstream `Locations._move_to_existing`.
    pub fn move_to_existing(local_locations: &[Location], existing: &[Location]) -> Vec<Location> {
        if existing.is_empty() {
            return local_locations.to_vec();
        }
        let mut out = Vec::with_capacity(existing.len() * local_locations.len());
        for &group_center in existing {
            for &local in local_locations {
                out.push(group_center * local);
            }
        }
        out
    }

    /// Borrow the inner [`LocationList`].
    #[inline]
    pub fn as_list(&self) -> &LocationList {
        &self.list
    }

    /// Consume this wrapper and return its inner [`LocationList`].
    #[inline]
    pub fn into_list(self) -> LocationList {
        self.list
    }
}

impl Deref for Locations {
    type Target = LocationList;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.list
    }
}

impl AsRef<[Location]> for Locations {
    #[inline]
    fn as_ref(&self) -> &[Location] {
        self.list.as_ref()
    }
}

impl IntoIterator for Locations {
    type Item = Location;
    type IntoIter = std::vec::IntoIter<Location>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.list.into_iter()
    }
}

impl<'a> IntoIterator for &'a Locations {
    type Item = Location;
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, Location>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        (&self.list).into_iter()
    }
}

impl From<Locations> for LocationList {
    #[inline]
    fn from(locs: Locations) -> Self {
        locs.list
    }
}

impl From<Locations> for Vec<Location> {
    #[inline]
    fn from(locs: Locations) -> Self {
        locs.list.into_vec()
    }
}

impl PlacementLike for Locations {
    fn to_placement_location(&self) -> Result<Location> {
        single_placement_location("Locations", self.list.locations())
    }
}

// ---------------------------------------------------------------------------
// GridLocations
// ---------------------------------------------------------------------------

/// Rectangular grid array of locations.
///
/// Mirrors upstream `build_common.GridLocations`. Points are generated in
/// row-major `(i, j)` order matching Python `itertools.product(range(x_count),
/// range(y_count))` (X varies slowest, Y varies fastest).
#[derive(Clone, Debug, PartialEq)]
pub struct GridLocations {
    /// Horizontal spacing between adjacent columns.
    pub x_spacing: f64,
    /// Vertical spacing between adjacent rows.
    pub y_spacing: f64,
    /// Number of columns (`>= 1`).
    pub x_count: usize,
    /// Number of rows (`>= 1`).
    pub y_count: usize,
    /// Alignment of the grid bounding box relative to the origin.
    pub align: (Align, Align),
    /// Total span `(x_spacing * (x_count - 1), y_spacing * (y_count - 1), 0)`.
    pub size: Vector,
    /// Minimum corner of the aligned grid.
    pub min: Vector,
    /// Maximum corner of the aligned grid.
    pub max: Vector,
    /// Optional planes associated with the grid (matches upstream attribute).
    pub planes: Vec<Plane>,
    list: LocationList,
}

impl GridLocations {
    /// Construct a centered [`GridLocations`] (`align = (Align::Center, Align::Center)`).
    #[inline]
    pub fn new(x_spacing: f64, y_spacing: f64, x_count: usize, y_count: usize) -> Result<Self> {
        Self::with_align(
            x_spacing,
            y_spacing,
            x_count,
            y_count,
            (Align::Center, Align::Center),
        )
    }

    /// Construct a [`GridLocations`] with explicit alignment (`Align`,
    /// `(Align, Align)`, `Align2D`, or `[Align; 2]`).
    pub fn with_align(
        x_spacing: f64,
        y_spacing: f64,
        x_count: usize,
        y_count: usize,
        align: impl AlignLike,
    ) -> Result<Self> {
        if x_count < 1 || y_count < 1 {
            return Err(B123dError::invalid_argument(format!(
                "At least 1 element required, requested {x_count}, {y_count}"
            )));
        }
        let x_spacing = ensure_finite(x_spacing, "x_spacing")?;
        let y_spacing = ensure_finite(y_spacing, "y_spacing")?;
        let align_pair = extract_align_2d(align);

        let size = Vector::new(
            x_spacing * (x_count - 1) as f64,
            y_spacing * (y_count - 1) as f64,
            0.0,
        );
        let align_offset = to_align_offset((0.0, 0.0), (size.x, size.y), align_pair, None);
        let min = align_offset;
        let max = align_offset + size;

        let mut local = Vec::with_capacity(x_count * y_count);
        for i in 0..x_count {
            for j in 0..y_count {
                let pt =
                    align_offset + Vector::new(i as f64 * x_spacing, j as f64 * y_spacing, 0.0);
                local.push(Location::from_position(pt));
            }
        }

        Ok(Self {
            x_spacing,
            y_spacing,
            x_count,
            y_count,
            align: align_pair,
            size,
            min,
            max,
            planes: Vec::new(),
            list: LocationList::new(local),
        })
    }

    /// Compose this grid onto `scope.active_locations()`.
    #[inline]
    pub fn in_scope(&self, scope: &BuildScope) -> LocationList {
        LocationList::with_scope(self.list.iter(), scope)
    }

    /// Borrow the inner [`LocationList`].
    #[inline]
    pub fn as_list(&self) -> &LocationList {
        &self.list
    }

    /// Consume this grid and return its inner [`LocationList`].
    #[inline]
    pub fn into_list(self) -> LocationList {
        self.list
    }
}

impl Deref for GridLocations {
    type Target = LocationList;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.list
    }
}

impl AsRef<[Location]> for GridLocations {
    #[inline]
    fn as_ref(&self) -> &[Location] {
        self.list.as_ref()
    }
}

impl IntoIterator for GridLocations {
    type Item = Location;
    type IntoIter = std::vec::IntoIter<Location>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.list.into_iter()
    }
}

impl<'a> IntoIterator for &'a GridLocations {
    type Item = Location;
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, Location>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        (&self.list).into_iter()
    }
}

impl From<GridLocations> for LocationList {
    #[inline]
    fn from(grid: GridLocations) -> Self {
        grid.list
    }
}

impl From<GridLocations> for Vec<Location> {
    #[inline]
    fn from(grid: GridLocations) -> Self {
        grid.list.into_vec()
    }
}

impl PlacementLike for GridLocations {
    fn to_placement_location(&self) -> Result<Location> {
        single_placement_location("GridLocations", self.list.locations())
    }
}

// ---------------------------------------------------------------------------
// PolarLocations
// ---------------------------------------------------------------------------

/// Circular / arc polar array of locations.
///
/// Mirrors upstream `build_common.PolarLocations`.
#[derive(Clone, Debug, PartialEq)]
pub struct PolarLocations {
    /// Array radius.
    pub radius: f64,
    /// Number of locations (`>= 1`).
    pub count: usize,
    /// Starting angle in degrees counter-clockwise from `+X`.
    pub start_angle: f64,
    /// Angular span in degrees from `start_angle`.
    pub angular_range: f64,
    /// If `true`, rotate each location about `+Z` by its polar angle.
    pub rotate: bool,
    /// If `true`, include `start_angle + angular_range` as the final sample.
    pub endpoint: bool,
    list: LocationList,
}

impl PolarLocations {
    /// Construct a full-circle [`PolarLocations`] (`start_angle = 0.0`,
    /// `angular_range = 360.0`, `rotate = true`, `endpoint = false`).
    #[inline]
    pub fn new(radius: f64, count: usize) -> Result<Self> {
        Self::with_options(radius, count, 0.0, 360.0, true, false)
    }

    /// Construct a [`PolarLocations`] with full upstream parameters.
    pub fn with_options(
        radius: f64,
        count: usize,
        start_angle: f64,
        angular_range: f64,
        rotate: bool,
        endpoint: bool,
    ) -> Result<Self> {
        if count < 1 {
            return Err(B123dError::invalid_argument(format!(
                "At least 1 element required, requested {count}"
            )));
        }
        let radius = ensure_finite(radius, "radius")?;
        let start_angle = ensure_finite(start_angle, "start_angle")?;
        let angular_range = ensure_finite(angular_range, "angular_range")?;

        let angle_step = if count == 1 {
            0.0
        } else {
            let denom = count - usize::from(endpoint);
            if denom == 0 {
                return Err(B123dError::invalid_argument(
                    "PolarLocations denominator cannot be zero",
                ));
            }
            angular_range / denom as f64
        };

        let mut local = Vec::with_capacity(count);
        for i in 0..count {
            let angle = start_angle + angle_step * i as f64;
            let pos = Vector::new(radius, 0.0, 0.0).rotate(Axis::Z, angle);
            let rot = if rotate { angle } else { 0.0 };
            local.push(Location::from_position_and_angle(pos, rot));
        }

        Ok(Self {
            radius,
            count,
            start_angle,
            angular_range,
            rotate,
            endpoint,
            list: LocationList::new(local),
        })
    }

    /// Compose this polar array onto `scope.active_locations()`.
    #[inline]
    pub fn in_scope(&self, scope: &BuildScope) -> LocationList {
        LocationList::with_scope(self.list.iter(), scope)
    }

    /// Borrow the inner [`LocationList`].
    #[inline]
    pub fn as_list(&self) -> &LocationList {
        &self.list
    }

    /// Consume this polar array and return its inner [`LocationList`].
    #[inline]
    pub fn into_list(self) -> LocationList {
        self.list
    }
}

impl Deref for PolarLocations {
    type Target = LocationList;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.list
    }
}

impl AsRef<[Location]> for PolarLocations {
    #[inline]
    fn as_ref(&self) -> &[Location] {
        self.list.as_ref()
    }
}

impl IntoIterator for PolarLocations {
    type Item = Location;
    type IntoIter = std::vec::IntoIter<Location>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.list.into_iter()
    }
}

impl<'a> IntoIterator for &'a PolarLocations {
    type Item = Location;
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, Location>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        (&self.list).into_iter()
    }
}

impl From<PolarLocations> for LocationList {
    #[inline]
    fn from(polar: PolarLocations) -> Self {
        polar.list
    }
}

impl From<PolarLocations> for Vec<Location> {
    #[inline]
    fn from(polar: PolarLocations) -> Self {
        polar.list.into_vec()
    }
}

impl PlacementLike for PolarLocations {
    fn to_placement_location(&self) -> Result<Location> {
        single_placement_location("PolarLocations", self.list.locations())
    }
}

// ---------------------------------------------------------------------------
// HexLocations
// ---------------------------------------------------------------------------

/// Staggered hexagonal array of locations.
///
/// Mirrors upstream `build_common.HexLocations`. Even columns (`0, 2, 4, ...`)
/// are emitted first, followed by odd columns (`1, 3, 5, ...`) shifted upward
/// by half a row spacing.
#[derive(Clone, Debug, PartialEq)]
pub struct HexLocations {
    /// Input hexagon radius (apothem when `major_radius == false`, vertex
    /// radius when `major_radius == true`).
    pub radius: f64,
    /// Inscribed radius (minor radius / apothem).
    pub apothem: f64,
    /// Major diameter (`2 * major_radius`).
    pub diagonal: f64,
    /// Number of columns (`>= 1`).
    pub x_count: usize,
    /// Number of rows per column (`>= 1`).
    pub y_count: usize,
    /// Whether `radius` represents the major (vertex) radius.
    pub major_radius: bool,
    /// Alignment of the hex array bounding box relative to the origin.
    pub align: (Align, Align),
    list: LocationList,
}

impl HexLocations {
    /// Construct a centered [`HexLocations`] using minor (apothem) radius
    /// (`major_radius = false`, `align = (Align::Center, Align::Center)`).
    #[inline]
    pub fn new(radius: f64, x_count: usize, y_count: usize) -> Result<Self> {
        Self::with_options(
            radius,
            x_count,
            y_count,
            false,
            (Align::Center, Align::Center),
        )
    }

    /// Construct a [`HexLocations`] with explicit `major_radius` and alignment.
    pub fn with_options(
        radius: f64,
        x_count: usize,
        y_count: usize,
        major_radius: bool,
        align: impl AlignLike,
    ) -> Result<Self> {
        let radius = ensure_finite(radius, "radius")?;
        let sqrt3 = 3.0_f64.sqrt();
        let (diagonal, apothem) = if major_radius {
            (2.0 * radius, radius * FRAC_PI_6.cos())
        } else {
            (4.0 * radius / sqrt3, radius)
        };
        let x_spacing = 3.0 * diagonal / 4.0;
        let y_spacing = diagonal * sqrt3 / 2.0;

        if !x_spacing.is_finite()
            || !y_spacing.is_finite()
            || x_spacing <= 0.0
            || y_spacing <= 0.0
            || x_count < 1
            || y_count < 1
        {
            return Err(B123dError::invalid_argument(
                "Spacing and count must be > 0",
            ));
        }

        let align_pair = extract_align_2d(align);

        // Even columns first, then odd columns shifted by y_spacing / 2 (exact upstream order).
        let mut points = Vec::with_capacity(x_count * y_count);
        for x_val in (0..x_count).step_by(2) {
            for y_val in 0..y_count {
                points.push(Vector::new(
                    x_spacing * x_val as f64,
                    y_spacing * y_val as f64 + y_spacing / 2.0,
                    0.0,
                ));
            }
        }
        for x_val in (1..x_count).step_by(2) {
            for y_val in 0..y_count {
                points.push(Vector::new(
                    x_spacing * x_val as f64,
                    y_spacing * y_val as f64 + y_spacing,
                    0.0,
                ));
            }
        }

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for pt in &points {
            min_x = min_x.min(pt.x);
            max_x = max_x.max(pt.x);
            min_y = min_y.min(pt.y);
            max_y = max_y.max(pt.y);
        }
        let size = (max_x - min_x, max_y - min_y);
        let min_corner = Vector::new(min_x, min_y, 0.0);
        let align_offset = to_align_offset((0.0, 0.0), size, align_pair, None);

        let local: Vec<Location> = points
            .into_iter()
            .map(|pt| Location::from_position(pt + align_offset - min_corner))
            .collect();

        Ok(Self {
            radius,
            apothem,
            diagonal,
            x_count,
            y_count,
            major_radius,
            align: align_pair,
            list: LocationList::new(local),
        })
    }

    /// Compose this hex array onto `scope.active_locations()`.
    #[inline]
    pub fn in_scope(&self, scope: &BuildScope) -> LocationList {
        LocationList::with_scope(self.list.iter(), scope)
    }

    /// Borrow the inner [`LocationList`].
    #[inline]
    pub fn as_list(&self) -> &LocationList {
        &self.list
    }

    /// Consume this hex array and return its inner [`LocationList`].
    #[inline]
    pub fn into_list(self) -> LocationList {
        self.list
    }
}

impl Deref for HexLocations {
    type Target = LocationList;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.list
    }
}

impl AsRef<[Location]> for HexLocations {
    #[inline]
    fn as_ref(&self) -> &[Location] {
        self.list.as_ref()
    }
}

impl IntoIterator for HexLocations {
    type Item = Location;
    type IntoIter = std::vec::IntoIter<Location>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.list.into_iter()
    }
}

impl<'a> IntoIterator for &'a HexLocations {
    type Item = Location;
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, Location>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        (&self.list).into_iter()
    }
}

impl From<HexLocations> for LocationList {
    #[inline]
    fn from(hex: HexLocations) -> Self {
        hex.list
    }
}

impl From<HexLocations> for Vec<Location> {
    #[inline]
    fn from(hex: HexLocations) -> Self {
        hex.list.into_vec()
    }
}

impl PlacementLike for HexLocations {
    fn to_placement_location(&self) -> Result<Location> {
        single_placement_location("HexLocations", self.list.locations())
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Pos;

    const EPS: f64 = 1e-9;

    fn assert_vec_approx(actual: Vector, expected: (f64, f64, f64)) {
        assert!(
            actual.approx_eq(Vector::new(expected.0, expected.1, expected.2), EPS),
            "expected {expected:?}, got ({}, {}, {})",
            actual.x,
            actual.y,
            actual.z
        );
    }

    #[test]
    fn locations_from_mixed_inputs_and_composition() {
        let loc_a = Locations::new([
            Location::from_position((10.0, 0.0, 0.0)),
            Location::from_position((20.0, 0.0, 0.0)),
        ])
        .unwrap();
        let loc_b = Locations::new([
            Location::from_position((0.0, 1.0, 0.0)),
            Location::from_position((0.0, 2.0, 0.0)),
        ])
        .unwrap();

        let composed = loc_a.as_list() * loc_b.as_list();
        assert_eq!(composed.len(), 4);
        assert_vec_approx(composed[0].position, (10.0, 1.0, 0.0));
        assert_vec_approx(composed[1].position, (10.0, 2.0, 0.0));
        assert_vec_approx(composed[2].position, (20.0, 1.0, 0.0));
        assert_vec_approx(composed[3].position, (20.0, 2.0, 0.0));

        // Nested scope composition does not double-apply the outer group.
        let mut scope = BuildScope::new();
        scope.with_locations(vec![Location::from_position((100.0, 0.0, 0.0))], |s| {
            let inner = Locations::in_scope([Pos::new(1.0, 0.0, 0.0)], s).unwrap();
            assert_eq!(inner.len(), 1);
            assert_vec_approx(inner[0].position, (101.0, 0.0, 0.0));
            assert_vec_approx(inner.own_locations()[0].position, (1.0, 0.0, 0.0));
            // Single-element PlacementLike succeeds.
            assert_vec_approx(
                inner.to_placement_location().unwrap().position,
                (101.0, 0.0, 0.0),
            );
        });
    }

    #[test]
    fn location_list_product_edit_guard_and_rmul() {
        let mut scope = BuildScope::new();
        scope.push_locations(vec![
            Location::from_position((0.0, 0.0, 0.0)),
            Location::from_position((5.0, 0.0, 0.0)),
        ]);
        let mut prod = LocationList::with_scope([Location::from_position((0.0, 1.0, 0.0))], &scope);
        assert!(prod.is_product());
        assert_eq!(prod.len(), 2);
        assert!(prod.push(Location::identity()).is_err());
        assert!(prod.concat([Location::identity()]).is_err());
        assert!(prod.to_placement_location().is_err());

        // Slicing a product list stands on its own and becomes editable.
        let mut sliced = prod.slice(0..1);
        assert!(!sliced.is_product());
        assert!(sliced
            .push(Location::from_position((9.0, 0.0, 0.0)))
            .is_ok());
        assert_eq!(sliced.len(), 2);

        // Location * LocationList shifts the whole list.
        let shifted = Location::from_position((10.0, 20.0, 0.0)) * &sliced;
        assert_vec_approx(shifted[0].position, (10.0, 21.0, 0.0));
        assert_vec_approx(shifted[1].position, (19.0, 20.0, 0.0));

        // Plane * LocationList transforms into the plane's frame.
        let plane = Plane::xy().offset(5.0);
        let on_plane = plane * &sliced;
        assert_vec_approx(on_plane[0].position, (0.0, 1.0, 5.0));
    }

    #[test]
    fn grid_locations_alignment_and_order() {
        let centered = GridLocations::new(10.0, 4.0, 3, 2).unwrap();
        assert_eq!(centered.len(), 6);
        assert_vec_approx(centered.size, (20.0, 4.0, 0.0));
        assert_vec_approx(centered.min, (-10.0, -2.0, 0.0));
        assert_vec_approx(centered.max, (10.0, 2.0, 0.0));
        assert_vec_approx(centered[0].position, (-10.0, -2.0, 0.0));
        assert_vec_approx(centered[1].position, (-10.0, 2.0, 0.0));
        assert_vec_approx(centered[5].position, (10.0, 2.0, 0.0));

        let min_aligned =
            GridLocations::with_align(5.0, 3.0, 2, 2, (Align::Min, Align::Max)).unwrap();
        assert_vec_approx(min_aligned.min, (0.0, -3.0, 0.0));
        assert_vec_approx(min_aligned.max, (5.0, 0.0, 0.0));

        assert!(GridLocations::new(1.0, 1.0, 0, 2).is_err());
        assert!(GridLocations::new(1.0, 1.0, 2, 0).is_err());
        assert!(GridLocations::new(f64::NAN, 1.0, 2, 2).is_err());
    }

    #[test]
    fn polar_locations_rotation_and_endpoint() {
        let polar = PolarLocations::new(10.0, 4).unwrap();
        assert_eq!(polar.len(), 4);
        assert_vec_approx(polar[0].position, (10.0, 0.0, 0.0));
        assert_vec_approx(polar[1].position, (0.0, 10.0, 0.0));
        assert_vec_approx(polar[2].position, (-10.0, 0.0, 0.0));
        assert_vec_approx(polar[3].position, (0.0, -10.0, 0.0));
        assert!((polar[1].orientation().z - 90.0).abs() < 1e-6);

        let no_rot = PolarLocations::with_options(5.0, 3, 0.0, 90.0, false, true).unwrap();
        assert_vec_approx(no_rot[0].position, (5.0, 0.0, 0.0));
        assert_vec_approx(
            no_rot[1].position,
            (
                5.0 * 45.0_f64.to_radians().cos(),
                5.0 * 45.0_f64.to_radians().sin(),
                0.0,
            ),
        );
        assert_vec_approx(no_rot[2].position, (0.0, 5.0, 0.0));
        assert!(no_rot[2].orientation().z.abs() < 1e-6);

        assert!(PolarLocations::new(10.0, 0).is_err());
    }

    #[test]
    fn hex_locations_minor_major_and_align() {
        let hex_minor = HexLocations::new(5.0, 2, 2).unwrap();
        assert_eq!(hex_minor.len(), 4);
        assert!((hex_minor.apothem - 5.0).abs() < EPS);
        assert!((hex_minor.diagonal - 20.0 / 3.0_f64.sqrt()).abs() < EPS);
        // Centered: min and max are symmetric about origin.
        let (min_x, max_x) = hex_minor
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), l| {
                (mn.min(l.position.x), mx.max(l.position.x))
            });
        let (min_y, max_y) = hex_minor
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), l| {
                (mn.min(l.position.y), mx.max(l.position.y))
            });
        assert!((min_x + max_x).abs() < EPS);
        assert!((min_y + max_y).abs() < EPS);

        let hex_major =
            HexLocations::with_options(10.0, 3, 2, true, (Align::Min, Align::Min)).unwrap();
        assert!((hex_major.diagonal - 20.0).abs() < EPS);
        assert!((hex_major.apothem - 10.0 * FRAC_PI_6.cos()).abs() < EPS);
        // Min-aligned starts at (0, 0).
        assert_vec_approx(hex_major[0].position, (0.0, 0.0, 0.0));
        // Even columns come before odd columns: index 0..4 are x=0 and x=2, index 4..6 are x=1.
        assert!((hex_major[4].position.x - 15.0).abs() < EPS);

        assert!(HexLocations::new(0.0, 2, 2).is_err());
        assert!(HexLocations::new(5.0, 0, 2).is_err());
    }
}
