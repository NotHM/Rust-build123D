//! High-level 2D shape packing wrapper over [`b123d_core::pack_utils::pack2d`].
//!
//! Mirrors upstream `build123d/pack.py`. Arranges shapes into a compact,
//! non-overlapping layout in `Plane::xy()` using each shape's axis-aligned
//! bounding box padded by `padding`.

use b123d_core::constants::TOLERANCE;
use b123d_core::geometry::{BoundBox, Location, Vector};
use b123d_core::pack_utils::pack2d;
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::{Shape, ShapeList};

/// Return `true` when two axis-aligned bounding boxes overlap strictly in XY
/// beyond [`TOLERANCE`].
#[inline]
fn overlapping_xy(bb1: &BoundBox, bb2: &BoundBox) -> bool {
    let min_x = bb1.min().x.max(bb2.min().x);
    let min_y = bb1.min().y.max(bb2.min().y);
    let max_x = bb1.max().x.min(bb2.max().x);
    let max_y = bb1.max().y.min(bb2.max().y);
    max_x > min_x + TOLERANCE && max_y > min_y + TOLERANCE
}

/// Pack `objects` in a square-ish non-overlapping arrangement in `Plane::xy()`.
///
/// Mirrors upstream `build123d.pack.pack`.
///
/// - Each object is shifted so its XY bounding box minimum lands at the origin
///   computed by [`pack2d`] (preserving input order).
/// - When `align_z` is `true`, each object's bottom (`bbox.min().z`) is moved
///   to `z = 0.0`.
/// - Returns an error if `objects` is empty, `padding` is negative or
///   non-finite, any object has an empty bounding box, or two packed objects
///   overlap in XY.
pub fn pack<T: ShapeInput>(objects: &[T], padding: f64, align_z: bool) -> Result<ShapeList<Shape>> {
    if objects.is_empty() {
        return Err(B123dError::invalid_argument("no objects to pack"));
    }
    if !padding.is_finite() || padding < 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "padding must be finite and >= 0, got {padding}"
        )));
    }

    let mut bboxes = Vec::with_capacity(objects.len());
    for (idx, obj) in objects.iter().enumerate() {
        let shape = obj.as_shape();
        if shape.is_empty() {
            return Err(B123dError::invalid_argument(format!(
                "object at index {idx} is empty"
            )));
        }
        let bb = shape.bounding_box()?;
        if bb.is_empty() {
            return Err(B123dError::invalid_argument(format!(
                "object at index {idx} has an empty bounding box"
            )));
        }
        bboxes.push(bb);
    }

    let padded_sizes: Vec<(f64, f64)> = bboxes
        .iter()
        .map(|bb| {
            let size = bb.size();
            (size.x + padding, size.y + padding)
        })
        .collect();

    let translations = pack2d(&padded_sizes, |s| s.0, |s| s.1)?;

    let mut result = ShapeList::with_capacity(objects.len());
    let mut placed_bboxes = Vec::with_capacity(objects.len());
    for ((obj, bb), (tx, ty)) in objects.iter().zip(bboxes.iter()).zip(translations) {
        let min = bb.min();
        let dz = if align_z { -min.z } else { 0.0 };
        let shift = Location::from_position(Vector::new(tx - min.x, ty - min.y, dz));
        let moved = obj.as_shape().moved(shift)?;
        placed_bboxes.push(moved.bounding_box()?);
        result.push(moved);
    }

    // Verify the packing produced no XY overlaps.
    for (i, bb_i) in placed_bboxes.iter().enumerate() {
        for (offset, bb_j) in placed_bboxes[i + 1..].iter().enumerate() {
            if overlapping_xy(bb_i, bb_j) {
                let j = i + 1 + offset;
                return Err(B123dError::invalid_geometry(format!(
                    "Objects at indexes {i} and {j} overlap after packing"
                )));
            }
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_topology::Solid;

    fn moved_box(dx: f64, dy: f64, dz: f64, offset: (f64, f64, f64)) -> Shape {
        let solid = Solid::make_box(dx, dy, dz).unwrap();
        Shape::from(solid)
            .moved(Location::from_position(offset))
            .unwrap()
    }

    #[test]
    fn pack_empty_and_invalid_padding_error() {
        let empty: &[Shape] = &[];
        assert!(matches!(
            pack(empty, 1.0, false),
            Err(B123dError::InvalidArgument(_))
        ));

        let boxes = [moved_box(2.0, 2.0, 2.0, (0.0, 0.0, 0.0))];
        assert!(matches!(
            pack(&boxes, -1.0, false),
            Err(B123dError::InvalidArgument(_))
        ));
        assert!(matches!(
            pack(&boxes, f64::NAN, false),
            Err(B123dError::InvalidArgument(_))
        ));
    }

    #[test]
    fn pack_arranges_simple_boxes_with_padding_matching_upstream() {
        // Mirrors upstream TestPack.test_simple (padding = 1).
        let boxes = [
            moved_box(10.0, 2.0, 3.0, (5.0, -4.0, 2.0)),
            moved_box(1.0, 5.0, 4.0, (-3.0, 7.0, 5.0)),
            moved_box(1.0, 5.0, 1.0, (9.0, 9.0, -2.0)),
        ];
        let packed = pack(&boxes, 1.0, false).unwrap();
        assert_eq!(packed.len(), 3);

        let expected_mins = [(0.0, 0.0, 2.0), (0.0, 3.0, 5.0), (2.0, 3.0, -2.0)];
        for (shape, &(ex, ey, ez)) in packed.iter().zip(&expected_mins) {
            let min = shape.bounding_box().unwrap().min();
            assert!((min.x - ex).abs() < 1e-5, "min.x {} != {ex}", min.x);
            assert!((min.y - ey).abs() < 1e-5, "min.y {} != {ey}", min.y);
            assert!((min.z - ez).abs() < 1e-5, "min.z {} != {ez}", min.z);
        }
    }

    #[test]
    fn pack_align_z_flattens_bottoms_to_xy_plane() {
        let boxes = [
            moved_box(4.0, 4.0, 2.0, (1.0, 1.0, 10.0)),
            moved_box(3.0, 3.0, 5.0, (1.0, 1.0, -4.0)),
        ];
        let packed = pack(&boxes, 0.5, true).unwrap();
        assert_eq!(packed.len(), 2);
        for shape in packed.iter() {
            let min_z = shape.bounding_box().unwrap().min().z;
            assert!(min_z.abs() < 1e-5, "expected min_z == 0, got {min_z}");
        }
    }

    #[test]
    fn pack_zero_padding_has_no_overlap() {
        let boxes = [
            moved_box(5.0, 3.0, 1.0, (0.0, 0.0, 0.0)),
            moved_box(4.0, 6.0, 1.0, (0.0, 0.0, 0.0)),
            moved_box(2.0, 2.0, 1.0, (0.0, 0.0, 0.0)),
            moved_box(7.0, 1.0, 1.0, (0.0, 0.0, 0.0)),
        ];
        let packed = pack(&boxes, 0.0, false).unwrap();
        assert_eq!(packed.len(), 4);
        let bbs: Vec<BoundBox> = packed.iter().map(|s| s.bounding_box().unwrap()).collect();
        for i in 0..bbs.len() {
            for j in (i + 1)..bbs.len() {
                assert!(!overlapping_xy(&bbs[i], &bbs[j]));
            }
        }
    }
}
