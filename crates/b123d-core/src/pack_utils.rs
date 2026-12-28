//! Dependency-free 2D rectangle packing utilities.
//!
//! Port of `build123d/pack_utils.py`. Keeps the growing
//! binary-tree bin packer isolated in `b123d-core` so both topology/UV-atlas
//! code and higher-level shape packing can reuse it without creating a crate
//! dependency cycle.

use crate::error::{B123dError, Result};

/// Binary-tree node used by the growing rectangle packer.
#[derive(Debug)]
struct Node {
    used: bool,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    down: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

impl Node {
    #[inline]
    fn unused(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self {
            used: false,
            x,
            y,
            w,
            h,
            down: None,
            right: None,
        }
    }

    #[inline]
    fn split(&mut self, w: f64, h: f64) {
        debug_assert!(!self.used);
        self.used = true;
        self.down = Some(Box::new(Node::unused(
            self.x,
            self.y + h,
            self.w,
            self.h - h,
        )));
        self.right = Some(Box::new(Node::unused(self.x + w, self.y, self.w - w, h)));
    }
}

/// Depth-first search (`right` before `down`) matching upstream `find_node`,
/// splitting the first unused node that fits `(w, h)` and returning its origin.
fn find_and_split(node: &mut Node, w: f64, h: f64) -> Option<(f64, f64)> {
    if node.used {
        node.right
            .as_deref_mut()
            .and_then(|right| find_and_split(right, w, h))
            .or_else(|| {
                node.down
                    .as_deref_mut()
                    .and_then(|down| find_and_split(down, w, h))
            })
    } else if w <= node.w && h <= node.h {
        let pos = (node.x, node.y);
        node.split(w, h);
        Some(pos)
    } else {
        None
    }
}

fn grow_right(root: Node, w: f64, h: f64) -> Result<(Node, (f64, f64))> {
    let old_w = root.w;
    let old_h = root.h;
    let mut new_root = Node {
        used: true,
        x: 0.0,
        y: 0.0,
        w: old_w + w,
        h: old_h,
        down: Some(Box::new(root)),
        right: Some(Box::new(Node::unused(old_w, 0.0, w, old_h))),
    };
    let pos = find_and_split(&mut new_root, w, h).ok_or_else(|| {
        B123dError::invalid_geometry(format!(
            "Failed to grow right! root: ({}, {}), w: {w}, h: {h}",
            new_root.w, new_root.h
        ))
    })?;
    Ok((new_root, pos))
}

fn grow_down(root: Node, w: f64, h: f64) -> Result<(Node, (f64, f64))> {
    let old_w = root.w;
    let old_h = root.h;
    let mut new_root = Node {
        used: true,
        x: 0.0,
        y: 0.0,
        w: old_w,
        h: old_h + h,
        down: Some(Box::new(Node::unused(0.0, old_h, old_w, h))),
        right: Some(Box::new(root)),
    };
    let pos = find_and_split(&mut new_root, w, h).ok_or_else(|| {
        B123dError::invalid_geometry(format!(
            "Failed to grow down! root: ({}, {}), w: {w}, h: {h}",
            new_root.w, new_root.h
        ))
    })?;
    Ok((new_root, pos))
}

fn grow_node(root: Node, w: f64, h: f64) -> Result<(Node, (f64, f64))> {
    let can_grow_down = w <= root.w;
    let can_grow_right = h <= root.h;
    let should_grow_right = can_grow_right && (root.h >= (root.w + w));
    let should_grow_down = can_grow_down && (root.w >= (root.h + h));
    if should_grow_right {
        return grow_right(root, w, h);
    }
    if should_grow_down {
        return grow_down(root, w, h);
    }
    if can_grow_right {
        return grow_right(root, w, h);
    }
    if can_grow_down {
        return grow_down(root, w, h);
    }
    Err(B123dError::invalid_geometry(format!(
        "Failed to grow! root: ({}, {}), w: {w}, h: {h}",
        root.w, root.h
    )))
}

/// Normalize `-0.0` to `+0.0` so `f64::total_cmp` matches Python numeric equality.
#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Pack objects into a square-ish two-dimensional arrangement.
///
/// The returned `(x, y)` origins correspond to the input order of `objects`.
/// This implementation is based on
/// <https://codeincomplete.com/articles/bin-packing/> and is a port of
/// `build123d.pack_utils._pack2d`.
///
/// # Errors
///
/// - Returns [`B123dError::InvalidArgument`] if `objects` is empty, or if any
///   computed width or length is negative or non-finite.
/// - Returns [`B123dError::InvalidGeometry`] if the packing tree cannot grow
///   to accommodate a rectangle.
pub fn pack2d<T, W, L>(objects: &[T], mut width_fn: W, mut length_fn: L) -> Result<Vec<(f64, f64)>>
where
    W: FnMut(&T) -> f64,
    L: FnMut(&T) -> f64,
{
    if objects.is_empty() {
        return Err(B123dError::invalid_argument("no objects to pack"));
    }

    let mut entries: Vec<(usize, f64, f64)> = Vec::with_capacity(objects.len());
    for (idx, obj) in objects.iter().enumerate() {
        let w = width_fn(obj);
        let h = length_fn(obj);
        if !w.is_finite() || !h.is_finite() {
            return Err(B123dError::invalid_argument(format!(
                "object at index {idx} has non-finite dimensions ({w}, {h})"
            )));
        }
        if w < 0.0 || h < 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "object at index {idx} has negative dimensions ({w}, {h})"
            )));
        }
        entries.push((idx, normalize_zero(w), normalize_zero(h)));
    }

    // Match upstream's two-pass stable sort:
    //   1. min(w, h) descending
    //   2. max(w, h) descending
    // Rust's `slice::sort_by` is stable, so ties preserve input order.
    entries.sort_by(|a, b| {
        let a_max = a.1.max(a.2);
        let b_max = b.1.max(b.2);
        let a_min = a.1.min(a.2);
        let b_min = b.1.min(b.2);
        b_max
            .total_cmp(&a_max)
            .then_with(|| b_min.total_cmp(&a_min))
    });

    let mut root = Node::unused(0.0, 0.0, entries[0].1, entries[0].2);
    let mut translations = vec![(0.0, 0.0); objects.len()];

    for &(idx, w, h) in &entries {
        let pos = match find_and_split(&mut root, w, h) {
            Some(pos) => pos,
            None => {
                let (new_root, pos) = grow_node(root, w, h)?;
                root = new_root;
                pos
            }
        };
        translations[idx] = pos;
    }

    Ok(translations)
}

/// Convenience wrapper around [`pack2d`] for precomputed `(width, length)` pairs.
///
/// Returns one `(x, y)` origin per input rectangle in input order.
pub fn pack_rects(sizes: &[(f64, f64)]) -> Result<Vec<(f64, f64)>> {
    pack2d(sizes, |s| s.0, |s| s.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_non_overlapping(sizes: &[(f64, f64)], positions: &[(f64, f64)]) {
        assert_eq!(sizes.len(), positions.len());
        for i in 0..sizes.len() {
            let (x1, y1) = positions[i];
            let (w1, h1) = sizes[i];
            for j in (i + 1)..sizes.len() {
                let (x2, y2) = positions[j];
                let (w2, h2) = sizes[j];
                let min_x = x1.max(x2);
                let min_y = y1.max(y2);
                let max_x = (x1 + w1).min(x2 + w2);
                let max_y = (y1 + h1).min(y2 + h2);
                assert!(
                    !(max_x > min_x && max_y > min_y),
                    "rectangles {i} and {j} overlap: ({x1}, {y1}, {w1}, {h1}) vs ({x2}, {y2}, {w2}, {h2})"
                );
            }
        }
    }

    #[test]
    fn empty_input_returns_error() {
        let empty: &[(f64, f64)] = &[];
        let err = pack_rects(empty).unwrap_err();
        assert!(matches!(err, B123dError::InvalidArgument(_)));
        assert!(err.to_string().contains("no objects to pack"));
    }

    #[test]
    fn invalid_dimensions_return_error() {
        for bad in [
            (-1.0, 2.0),
            (2.0, -0.5),
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
        ] {
            let err = pack_rects(&[bad]).unwrap_err();
            assert!(
                matches!(err, B123dError::InvalidArgument(_)),
                "expected InvalidArgument for {bad:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn single_item_placed_at_origin() {
        assert_eq!(pack_rects(&[(4.0, 7.0)]).unwrap(), vec![(0.0, 0.0)]);
    }

    #[test]
    fn preferred_horizontal_growth() {
        // Mirrors upstream TestPack.test_preferred_horizontal_growth.
        let packed = pack2d(&[(2.0, 10.0), (3.0, 2.0)], |size| size.0, |size| size.1).unwrap();
        assert_eq!(packed, vec![(0.0, 0.0), (2.0, 0.0)]);
    }

    #[test]
    fn simple_padded_boxes() {
        // Mirrors upstream TestPack.test_simple (padding = 1).
        let boxes = [(10.0, 2.0), (1.0, 5.0), (1.0, 5.0)];
        let padded: Vec<(f64, f64)> = boxes.iter().map(|&(w, h)| (w + 1.0, h + 1.0)).collect();
        let packed = pack_rects(&padded).unwrap();
        assert_eq!(packed, vec![(0.0, 0.0), (0.0, 3.0), (2.0, 3.0)]);
        assert_non_overlapping(&padded, &packed);
    }

    #[test]
    fn preserves_input_order_and_ties() {
        // Identical sizes and negative zero must preserve input ordering.
        let sizes = [(2.0, 5.0), (5.0, 2.0), (0.0, 0.0), (-0.0, 0.0), (5.0, 2.0)];
        let packed = pack_rects(&sizes).unwrap();
        assert_eq!(packed.len(), sizes.len());
        assert_eq!(packed[0], (0.0, 0.0));
        assert!(!packed[2].0.is_sign_negative());
        assert!(!packed[3].0.is_sign_negative());
        assert_non_overlapping(&sizes, &packed);
    }

    #[test]
    fn random_boxes_match_upstream() {
        // Golden vector captured from upstream _pack2d with TestPack.test_random_boxes
        // (random.seed(123456), 50 boxes, padding = 1).
        const BOXES: [(f64, f64); 50] = [
            (10.0, 1.0),
            (6.0, 1.0),
            (3.0, 2.0),
            (9.0, 1.0),
            (4.0, 8.0),
            (16.0, 6.0),
            (1.0, 17.0),
            (5.0, 13.0),
            (12.0, 2.0),
            (6.0, 2.0),
            (15.0, 17.0),
            (15.0, 15.0),
            (17.0, 6.0),
            (17.0, 18.0),
            (2.0, 4.0),
            (3.0, 4.0),
            (17.0, 3.0),
            (3.0, 5.0),
            (11.0, 19.0),
            (10.0, 15.0),
            (17.0, 20.0),
            (11.0, 12.0),
            (9.0, 8.0),
            (4.0, 9.0),
            (9.0, 3.0),
            (4.0, 7.0),
            (15.0, 13.0),
            (2.0, 1.0),
            (16.0, 4.0),
            (14.0, 4.0),
            (6.0, 13.0),
            (8.0, 1.0),
            (20.0, 17.0),
            (14.0, 4.0),
            (20.0, 17.0),
            (8.0, 17.0),
            (20.0, 17.0),
            (4.0, 13.0),
            (9.0, 19.0),
            (2.0, 12.0),
            (14.0, 4.0),
            (2.0, 17.0),
            (8.0, 2.0),
            (7.0, 6.0),
            (18.0, 8.0),
            (12.0, 12.0),
            (7.0, 3.0),
            (17.0, 11.0),
            (18.0, 17.0),
            (9.0, 19.0),
        ];
        const EXPECTED: [(f64, f64); 50] = [
            (60.0, 57.0),
            (71.0, 57.0),
            (34.0, 59.0),
            (18.0, 18.0),
            (35.0, 64.0),
            (21.0, 32.0),
            (69.0, 39.0),
            (51.0, 18.0),
            (79.0, 61.0),
            (27.0, 59.0),
            (60.0, 9.0),
            (79.0, 0.0),
            (21.0, 21.0),
            (20.0, 39.0),
            (57.0, 39.0),
            (52.0, 64.0),
            (21.0, 28.0),
            (48.0, 64.0),
            (39.0, 18.0),
            (79.0, 30.0),
            (0.0, 0.0),
            (13.0, 64.0),
            (25.0, 64.0),
            (0.0, 77.0),
            (17.0, 59.0),
            (5.0, 77.0),
            (79.0, 16.0),
            (90.0, 44.0),
            (0.0, 59.0),
            (79.0, 46.0),
            (71.0, 39.0),
            (51.0, 35.0),
            (18.0, 0.0),
            (79.0, 51.0),
            (0.0, 21.0),
            (60.0, 39.0),
            (39.0, 0.0),
            (90.0, 30.0),
            (0.0, 39.0),
            (57.0, 18.0),
            (79.0, 56.0),
            (76.0, 9.0),
            (51.0, 32.0),
            (40.0, 64.0),
            (60.0, 0.0),
            (0.0, 64.0),
            (71.0, 53.0),
            (60.0, 27.0),
            (38.0, 39.0),
            (10.0, 39.0),
        ];

        let padded: Vec<(f64, f64)> = BOXES.iter().map(|&(w, h)| (w + 1.0, h + 1.0)).collect();
        let packed = pack_rects(&padded).unwrap();
        assert_eq!(packed.as_slice(), &EXPECTED);
        assert_non_overlapping(&padded, &packed);

        let max_x = packed
            .iter()
            .zip(BOXES.iter())
            .map(|((x, _), (w, _))| x + w)
            .fold(0.0_f64, f64::max);
        let max_y = packed
            .iter()
            .zip(BOXES.iter())
            .map(|((_, y), (_, h))| y + h)
            .fold(0.0_f64, f64::max);
        assert_eq!((max_x, max_y), (94.0, 86.0));
    }

    #[test]
    fn random_slots_match_upstream() {
        // Golden vector captured from upstream _pack2d with TestPack.test_random_slots
        // (random.seed(123456), 50 slots, padding = 1).
        const SLOTS: [(f64, f64); 50] = [
            (11.0, 4.0),
            (2.0, 1.0),
            (7.0, 6.0),
            (2.0, 1.0),
            (4.0, 1.0),
            (3.0, 1.0),
            (10.0, 8.0),
            (2.0, 1.0),
            (5.0, 4.0),
            (9.0, 2.0),
            (17.0, 6.0),
            (7.0, 4.0),
            (2.0, 1.0),
            (18.0, 1.0),
            (6.0, 5.0),
            (14.0, 9.0),
            (13.0, 7.0),
            (3.0, 1.0),
            (7.0, 5.0),
            (3.0, 1.0),
            (16.0, 9.0),
            (18.0, 17.0),
            (16.0, 12.0),
            (16.0, 15.0),
            (18.0, 4.0),
            (7.0, 6.0),
            (18.0, 13.0),
            (19.0, 9.0),
            (3.0, 1.0),
            (5.0, 3.0),
            (4.0, 2.0),
            (5.0, 1.0),
            (18.0, 2.0),
            (4.0, 3.0),
            (4.0, 3.0),
            (6.0, 2.0),
            (12.0, 11.0),
            (20.0, 2.0),
            (11.0, 4.0),
            (16.0, 3.0),
            (18.0, 8.0),
            (12.0, 6.0),
            (13.0, 12.0),
            (10.0, 6.0),
            (9.0, 4.0),
            (5.0, 1.0),
            (10.0, 9.0),
            (10.0, 6.0),
            (4.0, 3.0),
            (5.0, 3.0),
        ];
        const EXPECTED: [(f64, f64); 50] = [
            (57.0, 40.0),
            (49.0, 47.0),
            (48.0, 40.0),
            (52.0, 47.0),
            (31.0, 31.0),
            (36.0, 31.0),
            (26.0, 40.0),
            (57.0, 50.0),
            (29.0, 50.0),
            (18.0, 37.0),
            (0.0, 33.0),
            (21.0, 50.0),
            (60.0, 50.0),
            (0.0, 31.0),
            (16.0, 57.0),
            (0.0, 40.0),
            (57.0, 13.0),
            (37.0, 47.0),
            (8.0, 57.0),
            (41.0, 47.0),
            (40.0, 29.0),
            (0.0, 13.0),
            (40.0, 16.0),
            (40.0, 0.0),
            (21.0, 23.0),
            (0.0, 57.0),
            (21.0, 0.0),
            (0.0, 3.0),
            (45.0, 47.0),
            (35.0, 50.0),
            (35.0, 37.0),
            (19.0, 31.0),
            (21.0, 28.0),
            (35.0, 33.0),
            (47.0, 50.0),
            (28.0, 37.0),
            (57.0, 21.0),
            (0.0, 0.0),
            (57.0, 45.0),
            (18.0, 33.0),
            (21.0, 14.0),
            (57.0, 33.0),
            (57.0, 0.0),
            (37.0, 40.0),
            (11.0, 50.0),
            (25.0, 31.0),
            (15.0, 40.0),
            (0.0, 50.0),
            (52.0, 50.0),
            (41.0, 50.0),
        ];

        let padded: Vec<(f64, f64)> = SLOTS.iter().map(|&(w, h)| (w + 1.0, h + 1.0)).collect();
        let packed = pack_rects(&padded).unwrap();
        assert_eq!(packed.as_slice(), &EXPECTED);
        assert_non_overlapping(&padded, &packed);

        let max_x = packed
            .iter()
            .zip(SLOTS.iter())
            .map(|((x, _), (w, _))| x + w)
            .fold(0.0_f64, f64::max);
        let max_y = packed
            .iter()
            .zip(SLOTS.iter())
            .map(|((_, y), (_, h))| y + h)
            .fold(0.0_f64, f64::max);
        assert_eq!((max_x, max_y), (70.0, 63.0));
    }
}
