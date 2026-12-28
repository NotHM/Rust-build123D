//! Axis-aligned 3D bounding box ([`BoundBox`]) behavior and alignment helpers.
//!
//! Mirrors upstream `build123d.geometry.BoundBox` and `to_align_offset`.
//! The struct definition, `Default`, `PartialEq`, `Serialize`, `Deserialize`,
//! and raw `BBoxData` conversions live in [`super::types`].

use std::fmt;

use b123d_occt_sys::topo_ds::BBoxData;
use nalgebra::Point3;

use crate::constants::TOLERANCE;
use crate::enums::Align;

use super::types::{BoundBox, Location, Vector};
use super::{AlignLike, VectorLike};

impl BoundBox {
    /// Returns an empty (void) bounding box (`is_void == true`).
    ///
    /// An empty box has zero size at the origin, adds nothing to another box,
    /// and contains, covers, touches, and intersects nothing.
    #[inline]
    pub const fn empty() -> Self {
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

    /// Creates a non-void bounding box spanning the two corners `min` and `max`.
    ///
    /// Component-wise ordering is normalized so `xmin <= xmax`, `ymin <= ymax`,
    /// and `zmin <= zmax`.
    #[inline]
    pub fn from_min_max(min: Vector, max: Vector) -> Self {
        Self {
            xmin: min.x.min(max.x),
            ymin: min.y.min(max.y),
            zmin: min.z.min(max.z),
            xmax: min.x.max(max.x),
            ymax: min.y.max(max.y),
            zmax: min.z.max(max.z),
            is_void: false,
        }
    }

    /// Builds the tightest axis-aligned bounding box enclosing `points`.
    ///
    /// Returns [`Self::empty`] if the iterator yields no points.
    pub fn from_points<I, P>(points: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        let mut iter = points.into_iter();
        let Some(first) = iter.next() else {
            return Self::empty();
        };
        let p0 = first.to_vector();
        let mut bb = Self {
            xmin: p0.x,
            ymin: p0.y,
            zmin: p0.z,
            xmax: p0.x,
            ymax: p0.y,
            zmax: p0.z,
            is_void: false,
        };
        for item in iter {
            let p = item.to_vector();
            bb.xmin = bb.xmin.min(p.x);
            bb.ymin = bb.ymin.min(p.y);
            bb.zmin = bb.zmin.min(p.z);
            bb.xmax = bb.xmax.max(p.x);
            bb.ymax = bb.ymax.max(p.y);
            bb.zmax = bb.zmax.max(p.z);
        }
        bb
    }

    /// Converts raw OCCT [`BBoxData`] into a [`BoundBox`].
    #[inline]
    pub const fn from_bbox_data(data: BBoxData) -> Self {
        Self::from_bbox_data_raw(data)
    }

    /// Converts this [`BoundBox`] into raw OCCT [`BBoxData`].
    #[inline]
    pub const fn to_bbox_data(&self) -> BBoxData {
        self.to_bbox_data_raw()
    }

    /// Minimum corner `(xmin, ymin, zmin)` (origin when empty).
    #[inline]
    pub const fn min(&self) -> Vector {
        if self.is_void {
            Vector {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }
        } else {
            Vector {
                x: self.xmin,
                y: self.ymin,
                z: self.zmin,
            }
        }
    }

    /// Maximum corner `(xmax, ymax, zmax)` (origin when empty).
    #[inline]
    pub const fn max(&self) -> Vector {
        if self.is_void {
            Vector {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }
        } else {
            Vector {
                x: self.xmax,
                y: self.ymax,
                z: self.zmax,
            }
        }
    }

    /// Overall box extents `(xmax - xmin, ymax - ymin, zmax - zmin)`
    /// (zero vector when empty).
    #[inline]
    pub fn size(&self) -> Vector {
        if self.is_void {
            Vector {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }
        } else {
            Vector {
                x: self.xmax - self.xmin,
                y: self.ymax - self.ymin,
                z: self.zmax - self.zmin,
            }
        }
    }

    /// Returns `true` if this bounding box is empty (void).
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.is_void
    }

    /// Body diagonal length (maximum extent), or `0.0` if empty.
    #[inline]
    pub fn diagonal(&self) -> f64 {
        if self.is_void {
            return 0.0;
        }
        let s = self.size();
        (s.x * s.x + s.y * s.y + s.z * s.z).sqrt()
    }

    /// Overall Lebesgue measure of the bounding box (matching upstream
    /// `prod([x for x in self.size if x > TOLERANCE])`):
    ///
    /// - Empty (void): `0.0`
    /// - 0D point box (all extents `<= TOLERANCE`): `1.0`
    /// - 1D box: length
    /// - 2D box: area
    /// - 3D box: volume
    #[inline]
    pub fn measure(&self) -> f64 {
        if self.is_void {
            return 0.0;
        }
        let s = self.size();
        let mut product = 1.0;
        for dim in [s.x, s.y, s.z] {
            if dim > TOLERANCE {
                product *= dim;
            }
        }
        product
    }

    /// Center point of the bounding box (origin when empty).
    #[inline]
    pub fn center(&self) -> Vector {
        if self.is_void {
            return Vector {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
        }
        Vector {
            x: (self.xmin + self.xmax) * 0.5,
            y: (self.ymin + self.ymax) * 0.5,
            z: (self.zmin + self.zmax) * 0.5,
        }
    }

    /// Returns a new bounding box expanded to include `point` without mutating
    /// `self`.
    #[inline]
    pub fn add_point<P: VectorLike>(&self, point: P) -> Self {
        let p = point.to_vector();
        if self.is_void {
            return Self {
                xmin: p.x,
                ymin: p.y,
                zmin: p.z,
                xmax: p.x,
                ymax: p.y,
                zmax: p.z,
                is_void: false,
            };
        }
        Self {
            xmin: self.xmin.min(p.x),
            ymin: self.ymin.min(p.y),
            zmin: self.zmin.min(p.z),
            xmax: self.xmax.max(p.x),
            ymax: self.ymax.max(p.y),
            zmax: self.zmax.max(p.z),
            is_void: false,
        }
    }

    /// Returns a new bounding box enclosing both `self` and `other` without
    /// mutating either.
    #[inline]
    pub fn add_bbox(&self, other: &BoundBox) -> Self {
        match (self.is_void, other.is_void) {
            (true, true) => Self::empty(),
            (true, false) => *other,
            (false, true) => *self,
            (false, false) => Self {
                xmin: self.xmin.min(other.xmin),
                ymin: self.ymin.min(other.ymin),
                zmin: self.zmin.min(other.zmin),
                xmax: self.xmax.max(other.xmax),
                ymax: self.ymax.max(other.ymax),
                zmax: self.zmax.max(other.zmax),
                is_void: false,
            },
        }
    }

    /// Returns a new bounding box enclosing both `self` and `other`, expanded
    /// outward by `tol` along all six faces (matching OCCT `Bnd_Box::SetGap`).
    ///
    /// Returns [`Self::empty`] when both boxes are empty.
    #[inline]
    pub fn add_with_tol(&self, other: &BoundBox, tol: f64) -> Self {
        let merged = self.add_bbox(other);
        if merged.is_void {
            return merged;
        }
        let gap = tol.max(0.0);
        Self {
            xmin: merged.xmin - gap,
            ymin: merged.ymin - gap,
            zmin: merged.zmin - gap,
            xmax: merged.xmax + gap,
            ymax: merged.ymax + gap,
            zmax: merged.zmax + gap,
            is_void: false,
        }
    }

    /// Returns the axis-aligned bounding box enclosing all eight corners of
    /// `self` transformed by the rigid [`Location`] `loc`.
    pub fn transformed(&self, loc: Location) -> Self {
        if self.is_void {
            return Self::empty();
        }
        let iso = loc.to_isometry_raw();
        let xs = [self.xmin, self.xmax];
        let ys = [self.ymin, self.ymax];
        let zs = [self.zmin, self.zmax];

        let mut bb = Self::empty();
        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    let tp = iso.transform_point(&Point3::new(x, y, z));
                    bb = bb.add_point(Vector {
                        x: tp.x,
                        y: tp.y,
                        z: tp.z,
                    });
                }
            }
        }
        bb
    }

    /// Returns axes relevant to an interior comparison.
    ///
    /// An axis that is degenerate and coincident in both boxes is excluded so
    /// coplanar rectangles compare in 2D and collinear lines in 1D. If a
    /// degenerate axis sits at different coordinates, returns `None`.
    #[allow(clippy::type_complexity)]
    fn interior_axes(
        &self,
        other: &BoundBox,
        tolerance: f64,
    ) -> Option<([(f64, f64, f64, f64); 3], usize)> {
        let pairs = [
            (self.xmin, self.xmax, other.xmin, other.xmax),
            (self.ymin, self.ymax, other.ymin, other.ymax),
            (self.zmin, self.zmax, other.zmin, other.zmax),
        ];
        let mut axes = [(0.0, 0.0, 0.0, 0.0); 3];
        let mut count = 0;

        for (smin, smax, omin, omax) in pairs {
            let self_degenerate = smax - smin <= tolerance;
            let other_degenerate = omax - omin <= tolerance;
            if self_degenerate && other_degenerate {
                let self_center = (smin + smax) * 0.5;
                let other_center = (omin + omax) * 0.5;
                if (self_center - other_center).abs() > tolerance {
                    return None;
                }
            } else {
                axes[count] = (smin, smax, omin, omax);
                count += 1;
            }
        }
        Some((axes, count))
    }

    /// Returns whether `self` and `other` share relevant-dimensional interior.
    fn has_interior_overlap(&self, other: &BoundBox, tolerance: f64) -> bool {
        if self.is_void || other.is_void {
            return false;
        }
        let Some((axes, count)) = self.interior_axes(other, tolerance) else {
            return false;
        };
        axes[..count]
            .iter()
            .all(|&(smin, smax, omin, omax)| smin.max(omin) < smax.min(omax) - tolerance)
    }

    /// Returns whether `self` includes every point of `other` (inclusive of
    /// boundary contact, so it also applies to degenerate boxes).
    pub fn covers(&self, other: &BoundBox, tolerance: f64) -> bool {
        if self.is_void || other.is_void {
            return false;
        }
        self.xmin <= other.xmin + tolerance
            && other.xmax <= self.xmax + tolerance
            && self.ymin <= other.ymin + tolerance
            && other.ymax <= self.ymax + tolerance
            && self.zmin <= other.zmin + tolerance
            && other.zmax <= self.zmax + tolerance
    }

    /// Returns whether every point of `self` is in `other`.
    #[inline]
    pub fn covered_by(&self, other: &BoundBox, tolerance: f64) -> bool {
        other.covers(self, tolerance)
    }

    /// Returns whether `self` contains `other` (boundary contact permitted,
    /// but `other` must share relevant-dimensional interior with `self`).
    #[inline]
    pub fn contains(&self, other: &BoundBox, tolerance: f64) -> bool {
        self.covers(other, tolerance) && self.has_interior_overlap(other, tolerance)
    }

    /// Returns whether `other` is strictly contained within `self` without
    /// touching its boundary on any non-degenerate comparison axis.
    pub fn contains_properly(&self, other: &BoundBox, tolerance: f64) -> bool {
        if self.is_void || other.is_void {
            return false;
        }
        let Some((axes, count)) = self.interior_axes(other, tolerance) else {
            return false;
        };
        if count == 0 {
            return false;
        }
        axes[..count]
            .iter()
            .all(|&(smin, smax, omin, omax)| smin + tolerance < omin && omax < smax - tolerance)
    }

    /// Returns whether `self` is contained in `other`.
    #[inline]
    pub fn within(&self, other: &BoundBox, tolerance: f64) -> bool {
        other.contains(self, tolerance)
    }

    /// Returns whether the Euclidean distance between `self` and `other` is
    /// within `tolerance`.
    pub fn intersects(&self, other: &BoundBox, tolerance: f64) -> bool {
        if self.is_void || other.is_void {
            return false;
        }
        let dx = axis_gap(self.xmin, self.xmax, other.xmin, other.xmax);
        let dy = axis_gap(self.ymin, self.ymax, other.ymin, other.ymax);
        let dz = axis_gap(self.zmin, self.zmax, other.zmin, other.zmax);
        (dx * dx + dy * dy + dz * dz).sqrt() <= tolerance
    }

    /// Returns whether `self` and `other` do not intersect within `tolerance`.
    #[inline]
    pub fn disjoint(&self, other: &BoundBox, tolerance: f64) -> bool {
        !self.intersects(other, tolerance)
    }

    /// Returns whether `self` and `other` meet without sharing relevant-
    /// dimensional interior.
    #[inline]
    pub fn touches(&self, other: &BoundBox, tolerance: f64) -> bool {
        self.intersects(other, tolerance) && !self.has_interior_overlap(other, tolerance)
    }

    /// Returns whether `self` and `other` share interior without either one
    /// containing the other.
    #[inline]
    pub fn overlaps(&self, other: &BoundBox, tolerance: f64) -> bool {
        self.has_interior_overlap(other, tolerance)
            && !self.contains(other, tolerance)
            && !other.contains(self, tolerance)
    }

    /// Returns whether `self` is inside `other`.
    #[deprecated(note = "Use BoundBox::within() instead.")]
    #[inline]
    pub fn is_inside(&self, other: &BoundBox, tolerance: f64) -> bool {
        self.within(other, tolerance)
    }

    /// Compares two bounding boxes in 2D (XY), returning the outer one if
    /// either strictly encloses the other, or `None` otherwise.
    #[deprecated(
        note = "Use BoundBox::contains() to identify the bounding box that encloses the other."
    )]
    pub fn find_outside_box_2d(bb1: &BoundBox, bb2: &BoundBox) -> Option<BoundBox> {
        if bb1.is_void || bb2.is_void {
            return None;
        }
        if bb1.xmin < bb2.xmin && bb1.xmax > bb2.xmax && bb1.ymin < bb2.ymin && bb1.ymax > bb2.ymax
        {
            Some(*bb1)
        } else if bb2.xmin < bb1.xmin
            && bb2.xmax > bb1.xmax
            && bb2.ymin < bb1.ymin
            && bb2.ymax > bb1.ymax
        {
            Some(*bb2)
        } else {
            None
        }
    }

    /// Offset needed to move an object with this bounding box to achieve the
    /// requested alignment about the global origin.
    #[inline]
    pub fn to_align_offset<A: AlignLike>(&self, align: A) -> Vector {
        to_align_offset(self.min(), self.max(), align, None)
    }
}

impl fmt::Display for BoundBox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let min = self.min();
        let max = self.max();
        write!(
            f,
            "bbox: {} <= x <= {}, {} <= y <= {}, {} <= z <= {}",
            min.x, max.x, min.y, max.y, min.z, max.z
        )
    }
}

/// Computes the translation vector required to align `[min_point, max_point]`
/// (with optional custom `center`) according to `align`.
///
/// Mirrors upstream `build123d.geometry.to_align_offset`.
pub fn to_align_offset<P1, P2, A>(
    min_point: P1,
    max_point: P2,
    align: A,
    center: Option<Vector>,
) -> Vector
where
    P1: VectorLike,
    P2: VectorLike,
    A: AlignLike,
{
    let min_v = min_point.to_vector();
    let max_v = max_point.to_vector();
    let center_v = center.unwrap_or(Vector {
        x: (min_v.x + max_v.x) * 0.5,
        y: (min_v.y + max_v.y) * 0.5,
        z: (min_v.z + max_v.z) * 0.5,
    });
    let aligns = align.to_align3();
    let mins = [min_v.x, min_v.y, min_v.z];
    let maxs = [max_v.x, max_v.y, max_v.z];
    let centers = [center_v.x, center_v.y, center_v.z];
    let mut out = [0.0; 3];

    for i in 0..3 {
        out[i] = match aligns[i] {
            Align::Min => -mins[i],
            Align::Center => -centers[i],
            Align::Max => -maxs[i],
            Align::None => 0.0,
        };
    }

    Vector::from_array_raw(out)
}

#[inline]
fn axis_gap(smin: f64, smax: f64, omin: f64, omax: f64) -> f64 {
    if smax < omin {
        omin - smax
    } else if omax < smin {
        smin - omax
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::TOL;
    use crate::geometry::types::quat_from_intrinsic_xyz_deg;

    fn vec(x: f64, y: f64, z: f64) -> Vector {
        Vector { x, y, z }
    }

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn empty_and_basic_accessors() {
        let empty = BoundBox::empty();
        assert!(empty.is_empty());
        assert_eq!(empty.min(), vec(0.0, 0.0, 0.0));
        assert_eq!(empty.max(), vec(0.0, 0.0, 0.0));
        assert_eq!(empty.size(), vec(0.0, 0.0, 0.0));
        assert_eq!(empty.center(), vec(0.0, 0.0, 0.0));
        assert_eq!(empty.diagonal(), 0.0);
        assert_eq!(empty.measure(), 0.0);

        let bb = BoundBox::from_min_max(vec(3.0, -1.0, 4.0), vec(-1.0, 2.0, 0.0));
        assert!(!bb.is_empty());
        assert_eq!(bb.min(), vec(-1.0, -1.0, 0.0));
        assert_eq!(bb.max(), vec(3.0, 2.0, 4.0));
        assert_eq!(bb.size(), vec(4.0, 3.0, 4.0));
        assert_eq!(bb.center(), vec(1.0, 0.5, 2.0));
        assert!(approx(bb.diagonal(), (16.0_f64 + 9.0 + 16.0).sqrt(), 1e-12));
        assert!(approx(bb.measure(), 48.0, 1e-12));
    }

    #[test]
    fn from_points_and_bbox_data_roundtrip() {
        let empty = BoundBox::from_points(std::iter::empty::<[f64; 3]>());
        assert!(empty.is_empty());

        let bb = BoundBox::from_points([(1.0, 2.0, 3.0), (-2.0, 5.0, 0.0), (4.0, -1.0, 7.0)]);
        assert_eq!(bb.min(), vec(-2.0, -1.0, 0.0));
        assert_eq!(bb.max(), vec(4.0, 5.0, 7.0));

        let data = bb.to_bbox_data();
        assert_eq!(BoundBox::from_bbox_data(data), bb);
        assert!(BoundBox::from_bbox_data(empty.to_bbox_data()).is_empty());
    }

    #[test]
    fn measure_handles_degenerate_dimensions() {
        let line = BoundBox::from_min_max(vec(0.0, 0.0, 0.0), vec(5.0, 0.0, 0.0));
        assert!(approx(line.measure(), 5.0, 1e-12));

        let rect = BoundBox::from_min_max(vec(0.0, 0.0, 2.0), vec(3.0, 4.0, 2.0));
        assert!(approx(rect.measure(), 12.0, 1e-12));

        let point = BoundBox::from_min_max(vec(1.0, 2.0, 3.0), vec(1.0, 2.0, 3.0));
        assert!(approx(point.measure(), 1.0, 1e-12));
    }

    #[test]
    fn add_and_add_with_tol() {
        let empty = BoundBox::empty();
        let a = empty.add_point((1.0, 2.0, 3.0)).add_point((3.0, 0.0, 5.0));
        assert_eq!(a.min(), vec(1.0, 0.0, 3.0));
        assert_eq!(a.max(), vec(3.0, 2.0, 5.0));

        let b = BoundBox::from_min_max(vec(-1.0, 1.0, 2.0), vec(2.0, 4.0, 4.0));
        assert_eq!(empty.add_bbox(&b), b);
        assert_eq!(b.add_bbox(&empty), b);

        let union = a.add_bbox(&b);
        assert_eq!(union.min(), vec(-1.0, 0.0, 2.0));
        assert_eq!(union.max(), vec(3.0, 4.0, 5.0));

        let expanded = a.add_with_tol(&b, TOL);
        assert!(approx(expanded.xmin, -1.0 - TOL, 1e-12));
        assert!(approx(expanded.xmax, 3.0 + TOL, 1e-12));
        assert!(empty.add_with_tol(&empty, TOL).is_empty());
    }

    #[test]
    fn transformed_rotates_and_translates_box() {
        let bb = BoundBox::from_min_max(vec(-1.0, -2.0, 0.0), vec(1.0, 2.0, 3.0));
        let loc = Location::from_pos_quat(
            vec(10.0, 0.0, 0.0),
            quat_from_intrinsic_xyz_deg(0.0, 0.0, 90.0),
        );
        let tbb = bb.transformed(loc);
        assert!(approx(tbb.xmin, 8.0, 1e-12));
        assert!(approx(tbb.xmax, 12.0, 1e-12));
        assert!(approx(tbb.ymin, -1.0, 1e-12));
        assert!(approx(tbb.ymax, 1.0, 1e-12));
        assert!(approx(tbb.zmin, 0.0, 1e-12));
        assert!(approx(tbb.zmax, 3.0, 1e-12));
        assert!(BoundBox::empty().transformed(loc).is_empty());
    }

    #[test]
    fn spatial_predicates_3d_and_degenerate() {
        let outer = BoundBox::from_min_max(vec(0.0, 0.0, 0.0), vec(10.0, 10.0, 10.0));
        let inner = BoundBox::from_min_max(vec(2.0, 2.0, 2.0), vec(8.0, 8.0, 8.0));
        let flush = BoundBox::from_min_max(vec(0.0, 2.0, 2.0), vec(8.0, 8.0, 8.0));
        let adjacent = BoundBox::from_min_max(vec(10.0, 0.0, 0.0), vec(20.0, 10.0, 10.0));
        let overlapping = BoundBox::from_min_max(vec(5.0, 5.0, 5.0), vec(15.0, 15.0, 15.0));
        let far = BoundBox::from_min_max(vec(20.0, 0.0, 0.0), vec(30.0, 10.0, 10.0));
        let empty = BoundBox::empty();

        assert!(outer.covers(&inner, TOLERANCE));
        assert!(outer.contains(&inner, TOLERANCE));
        assert!(outer.contains_properly(&inner, TOLERANCE));
        assert!(inner.within(&outer, TOLERANCE));
        assert!(inner.covered_by(&outer, TOLERANCE));

        assert!(outer.contains(&flush, TOLERANCE));
        assert!(!outer.contains_properly(&flush, TOLERANCE));

        assert!(outer.intersects(&adjacent, TOLERANCE));
        assert!(outer.touches(&adjacent, TOLERANCE));
        assert!(!outer.overlaps(&adjacent, TOLERANCE));

        assert!(outer.intersects(&overlapping, TOLERANCE));
        assert!(outer.overlaps(&overlapping, TOLERANCE));
        assert!(!outer.touches(&overlapping, TOLERANCE));
        assert!(!outer.contains(&overlapping, TOLERANCE));

        assert!(outer.disjoint(&far, TOLERANCE));
        assert!(!outer.intersects(&far, TOLERANCE));

        assert!(!empty.covers(&outer, TOLERANCE));
        assert!(!outer.covers(&empty, TOLERANCE));
        assert!(!empty.intersects(&empty, TOLERANCE));
        assert!(empty.disjoint(&empty, TOLERANCE));

        // Coplanar XY rectangles compare in 2D.
        let r1 = BoundBox::from_min_max(vec(0.0, 0.0, 5.0), vec(10.0, 10.0, 5.0));
        let r2 = BoundBox::from_min_max(vec(2.0, 2.0, 5.0), vec(8.0, 8.0, 5.0));
        let r_parallel = BoundBox::from_min_max(vec(2.0, 2.0, 6.0), vec(8.0, 8.0, 6.0));
        assert!(r1.contains(&r2, TOLERANCE));
        assert!(r1.contains_properly(&r2, TOLERANCE));
        assert!(!r1.contains(&r_parallel, TOLERANCE));
        assert!(r1.disjoint(&r_parallel, TOLERANCE));

        // Coincident point boxes: covers/contains true, contains_properly false.
        // A point inside a 3D box is covered_by it, not within it (upstream
        // BoundBox.contains requires relevant-dimensional interior overlap).
        let p = BoundBox::from_min_max(vec(1.0, 2.0, 3.0), vec(1.0, 2.0, 3.0));
        assert!(p.covers(&p, TOLERANCE));
        assert!(p.contains(&p, TOLERANCE));
        assert!(!p.contains_properly(&p, TOLERANCE));
        assert!(p.covered_by(&outer, TOLERANCE));
        assert!(!p.within(&outer, TOLERANCE));
        assert!(outer.contains_properly(&p, TOLERANCE));
    }

    #[test]
    #[allow(deprecated)]
    fn deprecated_helpers_and_align_offset() {
        let outer = BoundBox::from_min_max(vec(0.0, 0.0, 0.0), vec(10.0, 10.0, 10.0));
        let inner = BoundBox::from_min_max(vec(2.0, 2.0, 2.0), vec(8.0, 8.0, 8.0));
        assert!(inner.is_inside(&outer, TOLERANCE));
        assert_eq!(BoundBox::find_outside_box_2d(&outer, &inner), Some(outer));
        assert_eq!(BoundBox::find_outside_box_2d(&inner, &outer), Some(outer));
        assert_eq!(BoundBox::find_outside_box_2d(&outer, &outer), None);

        let bb = BoundBox::from_min_max(vec(2.0, 4.0, 6.0), vec(6.0, 10.0, 14.0));
        assert_eq!(bb.to_align_offset(Align::Min), vec(-2.0, -4.0, -6.0));
        assert_eq!(bb.to_align_offset(Align::Center), vec(-4.0, -7.0, -10.0));
        assert_eq!(bb.to_align_offset(Align::Max), vec(-6.0, -10.0, -14.0));
        assert_eq!(bb.to_align_offset(Align::None), vec(0.0, 0.0, 0.0));
        assert_eq!(
            to_align_offset(
                (2.0, 4.0, 6.0),
                [6.0, 10.0, 14.0],
                (Align::Min, Align::Max),
                None
            ),
            vec(-2.0, -10.0, 0.0)
        );
        assert_eq!(
            to_align_offset(bb.min(), bb.max(), Align::Center, Some(vec(3.0, 5.0, 7.0))),
            vec(-3.0, -5.0, -7.0)
        );
    }

    #[test]
    fn display_matches_upstream_format() {
        let bb = BoundBox::from_min_max(vec(0.0, 1.0, 2.0), vec(3.0, 4.0, 5.0));
        assert_eq!(
            bb.to_string(),
            "bbox: 0 <= x <= 3, 1 <= y <= 4, 2 <= z <= 5"
        );
    }
}
