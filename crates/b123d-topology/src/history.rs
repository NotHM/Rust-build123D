//! Topology operation history queries, reverse tracing, and chaining.
//!
//! Extends [`ShapeHistory`] (defined in [`crate::types`]) with safe query
//! wrappers around OCCT's `BRepTools_History`, typed result extraction,
//! reverse provenance lookup across `before` / `brought` inputs
//! (`Select::Last` / `Select::New`), and multi-step history chaining helpers.
//!
//! Ports upstream `build123d/topology/history.py`.

use std::collections::HashMap;

use b123d_core::enums::ShapeType;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::topo_ds;

use crate::shape_core::{extract_subshapes, unpack_compound, ShapeInput};
use crate::types::{Shape, ShapeHistory};

/// The four sub-shape kinds recorded by OCCT's `BRepTools_History`.
///
/// Container shapes (`Wire`, `Shell`, `Compound`, `CompSolid`) are not tracked.
pub const TRACKED_TYPES: [ShapeType; 4] = [
    ShapeType::Vertex,
    ShapeType::Edge,
    ShapeType::Face,
    ShapeType::Solid,
];

/// Return `true` if `shape_type` is tracked by `BRepTools_History`.
#[inline]
pub const fn is_tracked_type(shape_type: ShapeType) -> bool {
    matches!(
        shape_type,
        ShapeType::Vertex | ShapeType::Edge | ShapeType::Face | ShapeType::Solid
    )
}

/// Return `true` if `shape` is non-null and has a tracked [`ShapeType`].
#[inline]
pub fn is_tracked_shape(shape: &impl ShapeInput) -> bool {
    let s = shape.as_shape();
    !s.is_null() && is_tracked_type(s.shape_type())
}

/// Extract every distinct `Vertex`, `Edge`, `Face`, and `Solid` from `shapes`,
/// deduplicated by `IsSame` in discovery order.
///
/// Mirrors upstream `tracked_subshapes`.
pub fn tracked_subshapes<I, S>(shapes: I) -> Result<Vec<Shape>>
where
    I: IntoIterator<Item = S>,
    S: ShapeInput,
{
    let mut found: Vec<Shape> = Vec::new();
    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();

    for item in shapes {
        let root = item.as_shape();
        if root.is_empty() {
            continue;
        }
        for shape_type in TRACKED_TYPES {
            for sub in extract_subshapes(root, shape_type)? {
                let code = sub.hash_code();
                let entry = buckets.entry(code).or_default();
                if !entry.iter().any(|&idx| found[idx].is_same(&sub)) {
                    entry.push(found.len());
                    found.push(sub);
                }
            }
        }
    }

    Ok(found)
}

/// Dedup helper preserving discovery order using `hash_code` + `IsSame`.
fn push_unique(out: &mut Vec<Shape>, buckets: &mut HashMap<u64, Vec<usize>>, shape: Shape) {
    if shape.is_null() {
        return;
    }
    let code = shape.hash_code();
    let entry = buckets.entry(code).or_default();
    if !entry.iter().any(|&idx| out[idx].is_same(&shape)) {
        entry.push(out.len());
        out.push(shape);
    }
}

fn dedup_shapes(shapes: Vec<Shape>) -> Vec<Shape> {
    let mut out = Vec::with_capacity(shapes.len());
    let mut buckets = HashMap::with_capacity(shapes.len());
    for s in shapes {
        push_unique(&mut out, &mut buckets, s);
    }
    out
}

fn cast_vec<T>(shapes: Vec<Shape>) -> Vec<T>
where
    T: TryFrom<Shape, Error = B123dError>,
{
    shapes
        .into_iter()
        .filter_map(|s| T::try_from(s).ok())
        .collect()
}

// ---------------------------------------------------------------------------
// Origin / reverse-mapping classification types
// ---------------------------------------------------------------------------

/// Which input group of a [`ShapeHistory`] a result sub-shape traces back to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HistorySide {
    /// Traced only to `history.before` (already existed before the operation).
    Before,
    /// Traced only to `history.brought` (brought in by the operation, e.g. tool).
    Brought,
    /// Traced to both `before` and `brought` (e.g. a shared vertex or seam edge).
    Both,
}

/// Relationship between a result sub-shape and an input sub-shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginKind {
    /// The input sub-shape survived unchanged (`IsSame`).
    Untouched,
    /// The result sub-shape was rebuilt (`Modified`) from the input sub-shape.
    Modified,
    /// The result sub-shape was created (`Generated`) from the input sub-shape.
    Generated,
}

/// Single provenance link back to an input sub-shape.
#[derive(Clone, Debug)]
pub struct OriginRef {
    pub kind: OriginKind,
    pub source: Shape,
}

/// Reverse-mapping result for a single output sub-shape across a history's
/// `before` and `brought` inputs.
#[derive(Clone, Debug, Default)]
pub struct HistoryOrigin {
    /// Provenance link in `before`, if any.
    pub from_before: Option<OriginRef>,
    /// Provenance link in `brought`, if any.
    pub from_brought: Option<OriginRef>,
}

impl HistoryOrigin {
    /// Return which input bucket(s) contributed to this output sub-shape, or
    /// `None` if it cannot be traced to any input.
    pub fn side(&self) -> Option<HistorySide> {
        match (&self.from_before, &self.from_brought) {
            (Some(_), Some(_)) => Some(HistorySide::Both),
            (Some(_), None) => Some(HistorySide::Before),
            (None, Some(_)) => Some(HistorySide::Brought),
            (None, None) => None,
        }
    }

    /// Upstream `Select.LAST` predicate: `true` if the output sub-shape
    /// descends (untouched or modified) from `brought`, OR does not descend
    /// (untouched or modified) from `before` (i.e. it is newly created).
    pub fn is_last(&self) -> bool {
        let brought_keep = matches!(
            self.from_brought.as_ref().map(|r| r.kind),
            Some(OriginKind::Untouched | OriginKind::Modified)
        );
        if brought_keep {
            return true;
        }
        let before_keep = matches!(
            self.from_before.as_ref().map(|r| r.kind),
            Some(OriginKind::Untouched | OriginKind::Modified)
        );
        !before_keep
    }

    /// Upstream `Select.NEW` predicate: `true` if the output sub-shape did not
    /// exist (untouched or modified) in either `before` or `brought`.
    pub fn is_new(&self) -> bool {
        let from_brought_keep = matches!(
            self.from_brought.as_ref().map(|r| r.kind),
            Some(OriginKind::Untouched | OriginKind::Modified)
        );
        let from_before_keep = matches!(
            self.from_before.as_ref().map(|r| r.kind),
            Some(OriginKind::Untouched | OriginKind::Modified)
        );
        !(from_brought_keep || from_before_keep)
    }

    /// Return the primary input source (`brought` preferred over `before`).
    pub fn primary_source(&self) -> Option<&OriginRef> {
        self.from_brought.as_ref().or(self.from_before.as_ref())
    }

    /// Return all input source shapes referenced by this origin.
    pub fn sources(&self) -> Vec<&Shape> {
        let mut out = Vec::new();
        if let Some(r) = &self.from_before {
            out.push(&r.source);
        }
        if let Some(r) = &self.from_brought {
            out.push(&r.source);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Reverse-lookup Trace index (mirrors upstream `Trace`)
// ---------------------------------------------------------------------------

/// A [`ShapeHistory`] indexed from the result side for a fixed set of input
/// shapes.
///
/// Mirrors upstream `build123d.topology.history.Trace`. Hash buckets are
/// always disambiguated with `IsSame` so hash collisions cannot produce false
/// provenance matches.
#[derive(Clone, Debug, Default)]
pub struct HistoryTrace {
    untouched: HashMap<u64, Vec<Shape>>,
    modified_from: HashMap<u64, Vec<(Shape, Shape)>>,
    generated_from: HashMap<u64, Vec<(Shape, Shape)>>,
}

impl HistoryTrace {
    /// Build a [`HistoryTrace`] from `history` for the supplied `inputs`.
    pub fn build<I, S>(history: &ShapeHistory, inputs: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let mut trace = Self::default();
        for sub in tracked_subshapes(inputs)? {
            trace
                .untouched
                .entry(sub.hash_code())
                .or_default()
                .push(sub.clone());
            for m in history.modified(&sub)? {
                trace
                    .modified_from
                    .entry(m.hash_code())
                    .or_default()
                    .push((m, sub.clone()));
            }
            for g in history.generated(&sub)? {
                trace
                    .generated_from
                    .entry(g.hash_code())
                    .or_default()
                    .push((g, sub.clone()));
            }
        }
        Ok(trace)
    }

    /// Was `shape` an input sub-shape left untouched?
    pub fn is_untouched(&self, shape: &impl ShapeInput) -> bool {
        self.untouched_source(shape).is_some()
    }

    /// Was `shape` rebuilt (`Modified`) from an input sub-shape?
    pub fn is_modified(&self, shape: &impl ShapeInput) -> bool {
        self.modified_source(shape).is_some()
    }

    /// Was `shape` created (`Generated`) from an input sub-shape?
    pub fn is_generated(&self, shape: &impl ShapeInput) -> bool {
        self.generated_source(shape).is_some()
    }

    /// Did `shape` descend from the indexed inputs in any way?
    pub fn is_descendant(&self, shape: &impl ShapeInput) -> bool {
        self.is_untouched(shape) || self.is_modified(shape) || self.is_generated(shape)
    }

    /// Return the matching untouched input sub-shape, if any.
    pub fn untouched_source(&self, shape: &impl ShapeInput) -> Option<&Shape> {
        let s = shape.as_shape();
        if s.is_null() {
            return None;
        }
        self.untouched
            .get(&s.hash_code())?
            .iter()
            .find(|cand| cand.is_same(s))
    }

    /// Return the input sub-shape `shape` was modified from, if any.
    pub fn modified_source(&self, shape: &impl ShapeInput) -> Option<&Shape> {
        let s = shape.as_shape();
        if s.is_null() {
            return None;
        }
        self.modified_from
            .get(&s.hash_code())?
            .iter()
            .find_map(|(res, src)| res.is_same(s).then_some(src))
    }

    /// Return the input sub-shape `shape` was generated from, if any.
    pub fn generated_source(&self, shape: &impl ShapeInput) -> Option<&Shape> {
        let s = shape.as_shape();
        if s.is_null() {
            return None;
        }
        self.generated_from
            .get(&s.hash_code())?
            .iter()
            .find_map(|(res, src)| res.is_same(s).then_some(src))
    }

    /// Return the highest-priority provenance link for `shape` within this
    /// trace (`Untouched` > `Modified` > `Generated`).
    pub fn origin_ref(&self, shape: &impl ShapeInput) -> Option<OriginRef> {
        if let Some(src) = self.untouched_source(shape) {
            return Some(OriginRef {
                kind: OriginKind::Untouched,
                source: src.clone(),
            });
        }
        if let Some(src) = self.modified_source(shape) {
            return Some(OriginRef {
                kind: OriginKind::Modified,
                source: src.clone(),
            });
        }
        if let Some(src) = self.generated_source(shape) {
            return Some(OriginRef {
                kind: OriginKind::Generated,
                source: src.clone(),
            });
        }
        None
    }
}

// ---------------------------------------------------------------------------
// ShapeHistory query methods (struct defined in crate::types)
// ---------------------------------------------------------------------------

impl ShapeHistory {
    /// Return the shapes that input sub-shape `shape` was rebuilt into
    /// (`BRepTools_History::Modified`).
    ///
    /// Returns an empty `Vec` if the history is null, `shape` is null/empty,
    /// or `shape` is not one of [`TRACKED_TYPES`].
    pub fn modified(&self, shape: &impl ShapeInput) -> Result<Vec<Shape>> {
        let Some(hist) = self.as_occt() else {
            return Ok(Vec::new());
        };
        let s = shape.as_shape();
        if s.is_null() || !is_tracked_type(s.shape_type()) {
            return Ok(Vec::new());
        }
        let raw = topo_ds::history_modified(hist, s.as_occt()).map_err(B123dError::occt)?;
        if raw.is_null() {
            return Ok(Vec::new());
        }
        unpack_compound(&Shape::from_raw(raw))
    }

    /// Return the shapes that were generated from input sub-shape `shape`
    /// (`BRepTools_History::Generated`).
    ///
    /// Returns an empty `Vec` if the history is null, `shape` is null/empty,
    /// or `shape` is not one of [`TRACKED_TYPES`].
    pub fn generated(&self, shape: &impl ShapeInput) -> Result<Vec<Shape>> {
        let Some(hist) = self.as_occt() else {
            return Ok(Vec::new());
        };
        let s = shape.as_shape();
        if s.is_null() || !is_tracked_type(s.shape_type()) {
            return Ok(Vec::new());
        }
        let raw = topo_ds::history_generated(hist, s.as_occt()).map_err(B123dError::occt)?;
        if raw.is_null() {
            return Ok(Vec::new());
        }
        unpack_compound(&Shape::from_raw(raw))
    }

    /// Return `true` if input sub-shape `shape` was removed by the operation
    /// (`BRepTools_History::IsRemoved`).
    pub fn is_deleted(&self, shape: &impl ShapeInput) -> bool {
        let Some(hist) = self.as_occt() else {
            return false;
        };
        let s = shape.as_shape();
        if s.is_null() || !is_tracked_type(s.shape_type()) {
            return false;
        }
        topo_ds::history_is_deleted(hist, s.as_occt()).unwrap_or(false)
    }

    /// Alias for [`Self::is_deleted`], matching upstream `ShapeHistory.is_removed`.
    #[inline]
    pub fn is_removed(&self, shape: &impl ShapeInput) -> bool {
        self.is_deleted(shape)
    }

    /// Return `true` if input sub-shape `shape` was modified into one or more
    /// result sub-shapes.
    pub fn is_modified(&self, shape: &impl ShapeInput) -> bool {
        self.modified(shape)
            .map(|items| !items.is_empty())
            .unwrap_or(false)
    }

    /// Return `true` if one or more result sub-shapes were generated from
    /// input sub-shape `shape`.
    pub fn is_generated(&self, shape: &impl ShapeInput) -> bool {
        self.generated(shape)
            .map(|items| !items.is_empty())
            .unwrap_or(false)
    }

    /// Typed variant of [`Self::modified`], returning only results convertible
    /// to `T` (e.g. `Face`, `Edge`, `Vertex`, `Solid`).
    pub fn modified_typed<T>(&self, shape: &impl ShapeInput) -> Result<Vec<T>>
    where
        T: TryFrom<Shape, Error = B123dError>,
    {
        Ok(cast_vec(self.modified(shape)?))
    }

    /// Typed variant of [`Self::generated`], returning only results convertible
    /// to `T` (e.g. `Face`, `Edge`, `Vertex`, `Solid`).
    pub fn generated_typed<T>(&self, shape: &impl ShapeInput) -> Result<Vec<T>>
    where
        T: TryFrom<Shape, Error = B123dError>,
    {
        Ok(cast_vec(self.generated(shape)?))
    }

    /// Build a reverse-lookup [`HistoryTrace`] over an arbitrary set of inputs.
    pub fn trace<I, S>(&self, inputs: I) -> Result<HistoryTrace>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        HistoryTrace::build(self, inputs)
    }

    /// Build a reverse-lookup [`HistoryTrace`] over `self.before`.
    pub fn trace_before(&self) -> Result<HistoryTrace> {
        HistoryTrace::build(self, &self.before)
    }

    /// Build a reverse-lookup [`HistoryTrace`] over `self.brought`.
    pub fn trace_brought(&self) -> Result<HistoryTrace> {
        HistoryTrace::build(self, &self.brought)
    }

    /// Map an output sub-shape back to its provenance across both
    /// `self.before` and `self.brought`.
    pub fn origin_of(&self, shape: &impl ShapeInput) -> Result<HistoryOrigin> {
        let from_before = self.trace_before()?.origin_ref(shape);
        let from_brought = self.trace_brought()?.origin_ref(shape);
        Ok(HistoryOrigin {
            from_before,
            from_brought,
        })
    }

    /// Upstream `Select.LAST` classification for a single output sub-shape.
    pub fn is_last(&self, shape: &impl ShapeInput) -> Result<bool> {
        Ok(self.origin_of(shape)?.is_last())
    }

    /// Upstream `Select.NEW` classification for a single output sub-shape.
    pub fn is_new(&self, shape: &impl ShapeInput) -> Result<bool> {
        Ok(self.origin_of(shape)?.is_new())
    }

    /// Filter `shapes` to those satisfying [`Self::is_last`], building the
    /// reverse trace indices only once.
    pub fn filter_last(&self, shapes: &[Shape]) -> Result<Vec<Shape>> {
        let before = self.trace_before()?;
        let brought = self.trace_brought()?;
        Ok(shapes
            .iter()
            .filter(|s| {
                HistoryOrigin {
                    from_before: before.origin_ref(*s),
                    from_brought: brought.origin_ref(*s),
                }
                .is_last()
            })
            .cloned()
            .collect())
    }

    /// Filter `shapes` to those satisfying [`Self::is_new`], building the
    /// reverse trace indices only once.
    pub fn filter_new(&self, shapes: &[Shape]) -> Result<Vec<Shape>> {
        let before = self.trace_before()?;
        let brought = self.trace_brought()?;
        Ok(shapes
            .iter()
            .filter(|s| {
                HistoryOrigin {
                    from_before: before.origin_ref(*s),
                    from_brought: brought.origin_ref(*s),
                }
                .is_new()
            })
            .cloned()
            .collect())
    }

    /// Follow `shape` through `self` and then `later` to compute chained
    /// `Modified` descendants without mutating either OCCT history handle.
    pub fn chain_modified(
        &self,
        later: &ShapeHistory,
        shape: &impl ShapeInput,
    ) -> Result<Vec<Shape>> {
        chain_modified(&[self, later], shape)
    }

    /// Follow `shape` through `self` and then `later` to compute chained
    /// `Generated` descendants without mutating either OCCT history handle.
    pub fn chain_generated(
        &self,
        later: &ShapeHistory,
        shape: &impl ShapeInput,
    ) -> Result<Vec<Shape>> {
        chain_generated(&[self, later], shape)
    }

    /// Wrap `self` as the first step of an owning [`HistoryChain`].
    pub fn into_chain(self) -> HistoryChain {
        HistoryChain::from_histories(vec![self])
    }
}

// ---------------------------------------------------------------------------
// Multi-step chaining / merging helpers (pure Rust composition over OCCT handles)
// ---------------------------------------------------------------------------

/// Compose `Modified` lookups across an ordered slice of [`ShapeHistory`]
/// steps, preserving untouched intermediates and dropping deleted branches.
///
/// Mirrors OCCT `BRepTools_History::Merge` semantics for `Modified(s)`:
/// if `s` was neither modified nor deleted in any step, returns an empty `Vec`.
pub fn chain_modified(steps: &[&ShapeHistory], shape: &impl ShapeInput) -> Result<Vec<Shape>> {
    let start = shape.as_shape();
    if steps.is_empty() || start.is_null() || !is_tracked_type(start.shape_type()) {
        return Ok(Vec::new());
    }

    let mut current = vec![start.clone()];
    let mut ever_changed = false;

    for hist in steps {
        let mut next = Vec::new();
        let mut buckets = HashMap::new();
        for item in &current {
            let mods = hist.modified(item)?;
            if !mods.is_empty() {
                ever_changed = true;
                for m in mods {
                    push_unique(&mut next, &mut buckets, m);
                }
            } else if hist.is_deleted(item) {
                ever_changed = true;
            } else {
                push_unique(&mut next, &mut buckets, item.clone());
            }
        }
        current = next;
        if current.is_empty() {
            break;
        }
    }

    if !ever_changed {
        return Ok(Vec::new());
    }
    Ok(current)
}

/// Compose `Generated` lookups across an ordered slice of [`ShapeHistory`]
/// steps, matching OCCT `BRepTools_History::Merge` semantics.
///
/// A shape `g` is generated from `s` across `[h_0, ..., h_{k-1}]` if it was
/// generated at some step `i` from `s` or a modified descendant of `s`, and
/// then survived (or was modified through) steps `i+1..k`.
pub fn chain_generated(steps: &[&ShapeHistory], shape: &impl ShapeInput) -> Result<Vec<Shape>> {
    let start = shape.as_shape();
    if steps.is_empty() || start.is_null() || !is_tracked_type(start.shape_type()) {
        return Ok(Vec::new());
    }

    let mut current_mods = vec![start.clone()];
    let mut current_gens: Vec<Shape> = Vec::new();

    for hist in steps {
        let mut next_gens = Vec::new();
        let mut gen_buckets = HashMap::new();

        // Advance previously generated shapes through this step.
        for g in &current_gens {
            let mods = hist.modified(g)?;
            if !mods.is_empty() {
                for m in mods {
                    push_unique(&mut next_gens, &mut gen_buckets, m);
                }
            } else if !hist.is_deleted(g) {
                push_unique(&mut next_gens, &mut gen_buckets, g.clone());
            }
        }

        // Collect newly generated shapes from current surviving/modified forms.
        let mut next_mods = Vec::new();
        let mut mod_buckets = HashMap::new();
        for item in &current_mods {
            for g in hist.generated(item)? {
                push_unique(&mut next_gens, &mut gen_buckets, g);
            }
            let mods = hist.modified(item)?;
            if !mods.is_empty() {
                for m in mods {
                    push_unique(&mut next_mods, &mut mod_buckets, m);
                }
            } else if !hist.is_deleted(item) {
                push_unique(&mut next_mods, &mut mod_buckets, item.clone());
            }
        }

        current_mods = next_mods;
        current_gens = next_gens;
    }

    Ok(current_gens)
}

/// Return `true` if `shape` (and all of its modified descendants) was deleted
/// across the ordered [`ShapeHistory`] steps.
pub fn chain_is_deleted(steps: &[&ShapeHistory], shape: &impl ShapeInput) -> bool {
    let start = shape.as_shape();
    if steps.is_empty() || start.is_null() || !is_tracked_type(start.shape_type()) {
        return false;
    }
    let mut current = vec![start.clone()];
    let mut deleted_any = false;

    for hist in steps {
        let mut next = Vec::new();
        let mut buckets = HashMap::new();
        for item in &current {
            let mods = hist.modified(item).unwrap_or_default();
            if !mods.is_empty() {
                for m in mods {
                    push_unique(&mut next, &mut buckets, m);
                }
            } else if hist.is_deleted(item) {
                deleted_any = true;
            } else {
                push_unique(&mut next, &mut buckets, item.clone());
            }
        }
        current = next;
        if current.is_empty() {
            return deleted_any;
        }
    }
    false
}

/// Owning sequence of [`ShapeHistory`] records composed in operation order.
///
/// Because `b123d-occt-sys` exposes read-only `BRepTools_History` queries,
/// `HistoryChain` provides composable, lossless merging and reverse tracing
/// across arbitrary sequences of booleans, fillets, and `clean` passes.
#[derive(Debug, Default)]
pub struct HistoryChain {
    steps: Vec<ShapeHistory>,
}

impl HistoryChain {
    /// Construct an empty [`HistoryChain`].
    #[inline]
    pub fn new() -> Self {
        Self { steps: Vec::new() }
    }

    /// Construct a [`HistoryChain`] from an ordered `Vec` of histories.
    #[inline]
    pub fn from_histories(steps: Vec<ShapeHistory>) -> Self {
        Self { steps }
    }

    /// Append a subsequent operation's [`ShapeHistory`] to this chain.
    #[inline]
    pub fn push(&mut self, next: ShapeHistory) -> &mut Self {
        self.steps.push(next);
        self
    }

    /// Append all steps from `other` onto the end of `self`.
    #[inline]
    pub fn merge(&mut self, mut other: HistoryChain) -> &mut Self {
        self.steps.append(&mut other.steps);
        self
    }

    /// Number of recorded steps.
    #[inline]
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Returns `true` if no histories are recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Borrow the ordered slice of [`ShapeHistory`] steps.
    #[inline]
    pub fn histories(&self) -> &[ShapeHistory] {
        &self.steps
    }

    /// Collect all `before` input shapes from the first step (if any).
    pub fn before(&self) -> &[Shape] {
        self.steps
            .first()
            .map(|h| h.before.as_slice())
            .unwrap_or(&[])
    }

    /// Collect all `brought` input shapes from the first step (if any).
    pub fn brought(&self) -> &[Shape] {
        self.steps
            .first()
            .map(|h| h.brought.as_slice())
            .unwrap_or(&[])
    }

    fn refs(&self) -> Vec<&ShapeHistory> {
        self.steps.iter().collect()
    }

    /// Return the chained `Modified` descendants of `shape`.
    pub fn modified(&self, shape: &impl ShapeInput) -> Result<Vec<Shape>> {
        chain_modified(&self.refs(), shape)
    }

    /// Return the chained `Generated` descendants of `shape`.
    pub fn generated(&self, shape: &impl ShapeInput) -> Result<Vec<Shape>> {
        chain_generated(&self.refs(), shape)
    }

    /// Return `true` if `shape` (and all descendants) was removed across the
    /// chain.
    pub fn is_deleted(&self, shape: &impl ShapeInput) -> bool {
        chain_is_deleted(&self.refs(), shape)
    }

    /// Return `true` if `shape` was modified into at least one surviving shape.
    pub fn is_modified(&self, shape: &impl ShapeInput) -> bool {
        self.modified(shape)
            .map(|items| !items.is_empty())
            .unwrap_or(false)
    }

    /// Typed variant of [`Self::modified`].
    pub fn modified_typed<T>(&self, shape: &impl ShapeInput) -> Result<Vec<T>>
    where
        T: TryFrom<Shape, Error = B123dError>,
    {
        Ok(cast_vec(self.modified(shape)?))
    }

    /// Typed variant of [`Self::generated`].
    pub fn generated_typed<T>(&self, shape: &impl ShapeInput) -> Result<Vec<T>>
    where
        T: TryFrom<Shape, Error = B123dError>,
    {
        Ok(cast_vec(self.generated(shape)?))
    }

    /// Build a reverse-lookup [`HistoryTrace`] across the chain for `inputs`.
    pub fn trace<I, S>(&self, inputs: I) -> Result<HistoryTrace>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let refs = self.refs();
        let mut trace = HistoryTrace::default();
        for sub in tracked_subshapes(inputs)? {
            trace
                .untouched
                .entry(sub.hash_code())
                .or_default()
                .push(sub.clone());
            for m in dedup_shapes(chain_modified(&refs, &sub)?) {
                trace
                    .modified_from
                    .entry(m.hash_code())
                    .or_default()
                    .push((m, sub.clone()));
            }
            for g in dedup_shapes(chain_generated(&refs, &sub)?) {
                trace
                    .generated_from
                    .entry(g.hash_code())
                    .or_default()
                    .push((g, sub.clone()));
            }
        }
        Ok(trace)
    }

    /// Map an output sub-shape back to the chain's initial `before` and
    /// `brought` inputs.
    pub fn origin_of(&self, shape: &impl ShapeInput) -> Result<HistoryOrigin> {
        let from_before = self.trace(self.before())?.origin_ref(shape);
        let from_brought = self.trace(self.brought())?.origin_ref(shape);
        Ok(HistoryOrigin {
            from_before,
            from_brought,
        })
    }

    /// Upstream `Select.LAST` classification across the chain.
    pub fn is_last(&self, shape: &impl ShapeInput) -> Result<bool> {
        Ok(self.origin_of(shape)?.is_last())
    }

    /// Upstream `Select.NEW` classification across the chain.
    pub fn is_new(&self, shape: &impl ShapeInput) -> Result<bool> {
        Ok(self.origin_of(shape)?.is_new())
    }
}

// ---------------------------------------------------------------------------
// Unit tests on real OCCT histories
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Location;
    use b123d_occt_sys::brep_algo::AlgoResult;
    use b123d_occt_sys::brep_builder;
    use b123d_occt_sys::fillet_offset::{ffi as fo_ffi, fillet_shape};
    use b123d_occt_sys::topo_ds;

    use crate::shape_core::pack_shapes_to_compound;
    use crate::types::{Edge, Face, SkipClean, Solid, Wire};

    fn make_box(dx: f64, dy: f64, dz: f64) -> Solid {
        Solid::from_raw_checked(brep_builder::make_box(dx, dy, dz).unwrap()).unwrap()
    }

    fn make_cylinder(r: f64, h: f64) -> Solid {
        Solid::from_raw_checked(brep_builder::make_cylinder(r, h, std::f64::consts::TAU).unwrap())
            .unwrap()
    }

    fn move_shape<T: TryFrom<Shape, Error = B123dError> + ShapeInput>(
        shape: &T,
        x: f64,
        y: f64,
        z: f64,
    ) -> T {
        let mat = Location::from_position((x, y, z)).to_trsf4x4();
        let raw = topo_ds::shape_located(shape.as_shape().as_occt(), &mat.m).unwrap();
        T::try_from(Shape::from_raw(raw)).unwrap()
    }

    fn face_center_z(face: &Face) -> f64 {
        topo_ds::shape_surface_props(face.as_occt())
            .unwrap()
            .center_of_mass[2]
    }

    fn face_center_x(face: &Face) -> f64 {
        topo_ds::shape_surface_props(face.as_occt())
            .unwrap()
            .center_of_mass[0]
    }

    fn face_area(face: &Face) -> f64 {
        topo_ds::shape_surface_props(face.as_occt()).unwrap().mass
    }

    fn faces_of(shape: &impl ShapeInput) -> Vec<Face> {
        extract_subshapes(shape, ShapeType::Face)
            .unwrap()
            .into_iter()
            .map(|s| Face::try_from(s).unwrap())
            .collect()
    }

    fn edges_of(shape: &impl ShapeInput) -> Vec<Edge> {
        extract_subshapes(shape, ShapeType::Edge)
            .unwrap()
            .into_iter()
            .map(|s| Edge::try_from(s).unwrap())
            .collect()
    }

    #[test]
    fn tracked_subshapes_counts_and_skips_null() {
        let b = make_box(10.0, 10.0, 10.0);
        let subs = tracked_subshapes([b.as_shape(), &Shape::null()]).unwrap();
        // 8 vertices + 12 edges + 6 faces + 1 solid
        assert_eq!(subs.len(), 27);

        let empty = ShapeHistory::empty();
        let w = Wire::try_from(extract_subshapes(&b, ShapeType::Wire).unwrap().remove(0)).unwrap();
        assert!(empty.modified(&w).unwrap().is_empty());
        assert!(empty.generated(&w).unwrap().is_empty());
        assert!(!empty.is_deleted(&w));
    }

    #[test]
    fn boolean_history_modified_removed_generated_and_origin() {
        let b = make_box(10.0, 10.0, 10.0);
        let mut b_faces = faces_of(&b);
        b_faces.sort_by(|a, c| face_center_z(a).total_cmp(&face_center_z(c)));
        let top = b_faces.last().unwrap().clone();
        let side_faces: Vec<Face> = b_faces[1..5].to_vec();

        // Cylinder standing on top of the box.
        let cyl = move_shape(&make_cylinder(2.0, 5.0), 5.0, 5.0, 10.0);
        let mut cyl_faces = faces_of(&cyl);
        cyl_faces.sort_by(|a, c| face_center_z(a).total_cmp(&face_center_z(c)));
        let bottom_cap = cyl_faces[0].clone();

        let (fused, history) = b.fuse_with_history(&cyl).unwrap();
        assert!(!history.is_null());
        assert!(history.is_modified(&top));
        assert_eq!(history.modified_typed::<Face>(&top).unwrap().len(), 1);
        assert!(history.generated(&top).unwrap().is_empty());
        assert!(history.is_deleted(&bottom_cap));
        assert!(history.is_removed(&bottom_cap));

        for side in &side_faces {
            assert!(!history.is_modified(side));
            assert!(!history.is_deleted(side));
        }

        // Verify reverse mapping (`origin_of`, `is_last`, `is_new`).
        let last_faces = history
            .filter_last(&extract_subshapes(&fused, ShapeType::Face).unwrap())
            .unwrap();
        assert_eq!(last_faces.len(), 2);
        let origin_side = history.origin_of(&side_faces[0]).unwrap();
        assert_eq!(origin_side.side(), Some(HistorySide::Before));
        assert!(!origin_side.is_last());
        assert!(!origin_side.is_new());

        // Cylinder passing through the box generates circular intersection edges.
        let through_cyl = move_shape(&make_cylinder(2.0, 20.0), 5.0, 5.0, -5.0);
        let (through, through_hist) = b.fuse_with_history(&through_cyl).unwrap();
        let gen_edges = through_hist.generated_typed::<Edge>(&top).unwrap();
        assert!(!gen_edges.is_empty());
        assert!(through_hist.is_modified(&top));

        let trace = through_hist.trace([&b]).unwrap();
        let t_faces = faces_of(&through);
        let untouched = t_faces.iter().filter(|f| trace.is_untouched(*f)).count();
        let modified = t_faces.iter().filter(|f| trace.is_modified(*f)).count();
        assert_eq!(untouched, 4);
        assert_eq!(modified, 2);
    }

    #[test]
    fn fillet_history_removes_edges_and_generates_faces() {
        let b = make_box(10.0, 10.0, 10.0);
        let z_edges: Vec<Edge> = edges_of(&b)
            .into_iter()
            .filter(|e| {
                let bb = topo_ds::shape_bounding_box(e.as_occt(), false, 0.0).unwrap();
                (bb.zmax - bb.zmin) > 5.0
            })
            .collect();
        assert_eq!(z_edges.len(), 4);

        let edge_comp = pack_shapes_to_compound(&z_edges).unwrap();
        let raw =
            fo_ffi::fillet_constant(b.as_occt(), &edge_comp, 1.0, fillet_shape::RATIONAL).unwrap();
        let algo = AlgoResult::from_raw(raw);
        let rounded = Shape::from_raw_checked(algo.shape).unwrap();
        let history =
            ShapeHistory::from_raw(algo.history).with_inputs(vec![b.clone().into()], vec![]);

        let trace = history.trace([&b]).unwrap();
        let r_faces = faces_of(&rounded);
        let mod_count = r_faces.iter().filter(|f| trace.is_modified(*f)).count();
        let gen_count = r_faces.iter().filter(|f| trace.is_generated(*f)).count();
        assert_eq!(mod_count, 6);
        assert_eq!(gen_count, 4);

        for e in &z_edges {
            assert!(history.is_deleted(e));
            assert_eq!(history.generated_typed::<Face>(e).unwrap().len(), 1);
        }
    }

    #[test]
    fn unify_clean_history_and_chaining() {
        let b = make_box(10.0, 10.0, 10.0);
        let slab = move_shape(&make_box(10.0, 10.0, 5.0), 0.0, 0.0, 10.0);

        let mut b_faces = faces_of(&b);
        b_faces.sort_by(|a, c| face_center_x(a).total_cmp(&face_center_x(c)));
        let x_min_side = b_faces[0].clone();

        // Disable auto-clean during fuse so we exercise explicit clean_with_history + HistoryChain.
        let (fused, h_bool) = {
            let _guard = SkipClean::enter();
            b.fuse_with_history(&slab).unwrap()
        };
        let (cleaned, h_clean) = fused.clean_with_history().unwrap();
        assert!(topo_ds::shape_volume_props(cleaned.as_occt()).unwrap().mass > 1499.0);

        let mut chain = h_bool.into_chain();
        chain.push(h_clean);
        assert_eq!(chain.len(), 2);
        let merged_faces = chain.modified_typed::<Face>(&x_min_side).unwrap();
        assert_eq!(merged_faces.len(), 1);
        assert!((face_area(&merged_faces[0]) - 150.0).abs() < 1e-3);
        assert!(chain.is_modified(&x_min_side));
        assert!(!chain.is_deleted(&x_min_side));
    }
}
