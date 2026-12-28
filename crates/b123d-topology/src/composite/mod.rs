//! Composite B-Rep topology containers: [`Compound`], [`Curve`], [`Sketch`],
//! and [`Part`].
//!
//! Ports upstream `build123d/topology/composite.py` core data model, assembly
//! hierarchy (replacing Python's `anytree` with an owned tree over
//! [`Shape::children`]), topological sub-shape extraction, mass and bounding
//! box queries, manifoldness verification, and specialized 1D/2D/3D wrappers.
//!
//! Boolean algebra, sweeps, text/triad builders, and intersection/touch
//! operations are wired in Wave 2B via `ops`.

pub mod ops;

use std::collections::HashMap;
use std::iter::FusedIterator;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{ShapeOrientation, ShapeType};
use b123d_core::geometry::{BoundBox, Color, Location, Vector};
use b123d_core::materials::FinishedMaterial;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::common::OcctShape;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset;
use b123d_occt_sys::gp::Trsf4x4;
use b123d_occt_sys::topo_ds;

use crate::types::{
    Compound, Curve, Edge, Face, Part, Shape, ShapeList, Shell, Sketch, Solid, Vertex, Wire,
};

// ---------------------------------------------------------------------------
// Internal helpers (shared with Wave 2B `composite::ops`)
// ---------------------------------------------------------------------------

/// Pack non-empty shapes into a fresh `TopoDS_Compound`.
///
/// Matches upstream `_make_topods_compound_from_shapes`: empty shapes add
/// nothing, so a compound constructed solely from empty shapes is itself an
/// empty `TopoDS_Compound`.
pub(crate) fn make_occt_compound_from_shapes<'a>(
    shapes: impl IntoIterator<Item = &'a Shape>,
) -> Result<UniquePtr<OcctShape>> {
    let mut compound = topo_ds::shape_make_compound();
    for shape in shapes {
        if shape.is_empty() {
            continue;
        }
        let pin = compound.as_mut().ok_or(B123dError::NullShape)?;
        topo_ds::compound_add(pin, shape.as_occt()).map_err(B123dError::occt)?;
    }
    Ok(compound)
}

/// Explore unique sub-shapes of `shape` matching `target` (deduplicated by
/// OCCT `IsSame` in discovery order) and wrap them as `ShapeList<T>`.
pub(crate) fn explore_typed<T>(shape: &Shape, target: ShapeType) -> ShapeList<T>
where
    T: TryFrom<Shape, Error = B123dError>,
{
    if shape.is_empty() {
        return ShapeList::new();
    }
    let Ok(explored) = topo_ds::shape_explore(
        shape.as_occt(),
        target.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    ) else {
        return ShapeList::new();
    };
    let count = topo_ds::compound_nb_children(&explored);
    let mut out = ShapeList::with_capacity(count);
    for idx in 0..count {
        if let Ok(raw) = topo_ds::compound_get_child(&explored, idx) {
            let mut sub = Shape::from_raw(raw);
            sub.set_extracted_from(shape);
            if let Ok(typed) = T::try_from(sub) {
                out.push(typed);
            }
        }
    }
    out
}

/// Require a `ShapeList<T>` to contain exactly one element, returning
/// [`B123dError::TopologyMismatch`] otherwise.
fn expect_single<T>(mut list: ShapeList<T>, expected: &'static str, plural: &str) -> Result<T> {
    if list.len() == 1 {
        Ok(list.remove(0))
    } else {
        Err(B123dError::topology_mismatch(
            expected,
            format!("{} {plural}", list.len()),
        ))
    }
}

/// Extract the direct sub-shapes of `shape` via `TopoDS_Iterator` (preserving
/// cumulative orientation and location).
pub(crate) fn direct_occt_children(shape: &Shape) -> Vec<Shape> {
    if shape.is_null() {
        return Vec::new();
    }
    let count = topo_ds::compound_nb_children(shape.as_occt());
    let mut result = Vec::with_capacity(count);
    for idx in 0..count {
        if let Ok(raw) = topo_ds::compound_get_child(shape.as_occt(), idx) {
            result.push(Shape::from_raw(raw));
        }
    }
    result
}

/// Recursively unwrap nested `TopoDS_Compound` wrappers to yield top-level
/// non-compound shapes, matching upstream `get_top_level_shapes`.
pub(crate) fn top_level_shapes_of(shape: &Shape) -> Vec<Shape> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut stack = vec![shape.clone()];
    while let Some(current) = stack.pop() {
        if current.is_empty() {
            continue;
        }
        if current.shape_type() == ShapeType::Compound {
            let children = direct_occt_children(&current);
            for child in children.into_iter().rev() {
                stack.push(child);
            }
        } else {
            out.push(current);
        }
    }
    out
}

/// Read the `TopLoc_Location` of `shape` as a [`Location`], defaulting to
/// [`Location::identity`] when `shape` is null.
pub(crate) fn shape_location(shape: &Shape) -> Location {
    if shape.is_null() {
        return Location::identity();
    }
    match topo_ds::shape_get_location(shape.as_occt()) {
        Ok(m) => Location::from_trsf4x4(Trsf4x4 { m }).unwrap_or_else(|_| {
            // Fallback to pure translation if numerical drift prevented exact SE(3) extraction.
            Location::from_position((m[3], m[7], m[11]))
        }),
        Err(_) => Location::identity(),
    }
}

/// Compute the axis-aligned [`BoundBox`] of `shape`.
pub(crate) fn shape_bounding_box(
    shape: &Shape,
    tolerance: Option<f64>,
    optimal: bool,
) -> Result<BoundBox> {
    if shape.is_empty() {
        return Ok(BoundBox::empty());
    }
    let tol = tolerance.unwrap_or(0.0);
    let data =
        topo_ds::shape_bounding_box(shape.as_occt(), optimal, tol).map_err(B123dError::occt)?;
    Ok(BoundBox::from_bbox_data(data))
}

/// Compute total surface area of all faces in `shape`.
pub(crate) fn shape_area(shape: &Shape) -> f64 {
    if shape.is_empty() {
        return 0.0;
    }
    topo_ds::shape_surface_props(shape.as_occt())
        .map(|props| props.mass)
        .unwrap_or(0.0)
}

/// Compute total linear length of all edges in `shape`.
pub(crate) fn shape_length(shape: &Shape) -> f64 {
    if shape.is_empty() {
        return 0.0;
    }
    topo_ds::shape_linear_props(shape.as_occt())
        .map(|props| props.mass)
        .unwrap_or(0.0)
}

/// Compute total volume of solids and standalone shells in `shape`.
///
/// Mirrors upstream `Compound.volume`: recurses through nested compounds and
/// sums `Solid`, `CompSolid`, and direct `Shell` volumes without double-counting
/// shells owned by solids or failing on mixed 1D/2D/3D compounds.
pub(crate) fn shape_volume(shape: &Shape) -> f64 {
    if shape.is_empty() {
        return 0.0;
    }
    match shape.shape_type() {
        ShapeType::Solid | ShapeType::Shell => topo_ds::shape_volume_props(shape.as_occt())
            .map(|props| props.mass)
            .unwrap_or(0.0),
        ShapeType::CompSolid => explore_typed::<Solid>(shape, ShapeType::Solid)
            .iter()
            .map(|solid| {
                topo_ds::shape_volume_props(solid.as_occt())
                    .map(|props| props.mass)
                    .unwrap_or(0.0)
            })
            .sum(),
        ShapeType::Compound => direct_occt_children(shape).iter().map(shape_volume).sum(),
        _ => 0.0,
    }
}

/// Compute consistent topological dimension (`0`, `1`, `2`, `3`) across all
/// non-compound elements of `shape`, or `None` if empty or mixed-dimension.
///
/// Mirrors upstream `topods_dim`.
pub(crate) fn shape_dim(shape: &Shape) -> Option<u8> {
    let elements = top_level_shapes_of(shape);
    if elements.is_empty() {
        return None;
    }
    let mut dim: Option<u8> = None;
    for elem in &elements {
        let elem_dim = match elem.shape_type() {
            ShapeType::Vertex => 0,
            ShapeType::Edge | ShapeType::Wire => 1,
            ShapeType::Face | ShapeType::Shell => 2,
            ShapeType::Solid | ShapeType::CompSolid => 3,
            ShapeType::Compound | ShapeType::Shape => return None,
        };
        match dim {
            None => dim = Some(elem_dim),
            Some(prev) if prev != elem_dim => return None,
            Some(_) => {}
        }
    }
    dim
}

/// Collect all oriented edge uses inside a face by walking its wire/edge
/// hierarchy via `TopoDS_Iterator` (preserving cumulative orientations and
/// keeping both uses of seam edges).
fn collect_face_edge_uses(shape: &OcctShape, out: &mut Vec<Shape>) {
    let count = topo_ds::compound_nb_children(shape);
    for idx in 0..count {
        let Ok(raw) = topo_ds::compound_get_child(shape, idx) else {
            continue;
        };
        let child = Shape::from_raw(raw);
        match child.shape_type() {
            ShapeType::Edge => out.push(child),
            ShapeType::Wire | ShapeType::Face | ShapeType::Compound => {
                collect_face_edge_uses(child.as_occt(), out);
            }
            _ => {}
        }
    }
}

/// Per-edge face-incidence record used by [`shape_is_manifold`].
struct EdgeIncidence {
    edge: Shape,
    forward: usize,
    reversed: usize,
    other: usize,
}

/// Check whether `shape` is watertight and manifold.
///
/// Matches upstream `Shape.is_manifold`:
/// - Empty shapes are not manifold (`false`).
/// - Every top-level non-compound shape must have at least one face.
/// - Every non-degenerate edge (an edge possessing a 3D curve) must be used by
///   exactly two face boundary half-edges with opposite orientations (`1`
///   `Forward` and `1` `Reversed`, matching `ShapeAnalysis_Shell`).
pub(crate) fn shape_is_manifold(shape: &Shape) -> bool {
    if shape.is_empty() {
        return false;
    }
    let top_level = top_level_shapes_of(shape);
    if top_level.is_empty() {
        return false;
    }

    for item in &top_level {
        let faces = explore_typed::<Face>(item, ShapeType::Face);
        if faces.is_empty() {
            return false;
        }

        // Bucket edges by OCCT hash code and resolve equality with `is_same`
        // (matching `TopTools_ShapeMapHasher`).
        let mut buckets: HashMap<u64, Vec<EdgeIncidence>> = HashMap::new();

        // Seed table with every non-degenerate edge in `item` so free edges
        // (0 face uses) are detected as non-manifold.
        for edge in explore_typed::<Edge>(item, ShapeType::Edge) {
            if !fillet_offset::ffi::shape_analysis_edge_has_curve3d(edge.as_occt()) {
                continue;
            }
            let hash = edge.hash_code();
            let bucket = buckets.entry(hash).or_default();
            if !bucket.iter().any(|entry| entry.edge.is_same(&edge)) {
                bucket.push(EdgeIncidence {
                    edge: edge.into_shape(),
                    forward: 0,
                    reversed: 0,
                    other: 0,
                });
            }
        }

        // Count oriented half-edge uses across all faces in `item`.
        let mut face_edges = Vec::new();
        for face in &faces {
            face_edges.clear();
            collect_face_edge_uses(face.as_occt(), &mut face_edges);
            for edge_use in &face_edges {
                if !fillet_offset::ffi::shape_analysis_edge_has_curve3d(edge_use.as_occt()) {
                    continue;
                }
                let hash = edge_use.hash_code();
                let bucket = buckets.entry(hash).or_default();
                let entry =
                    if let Some(existing) = bucket.iter_mut().find(|e| e.edge.is_same(edge_use)) {
                        existing
                    } else {
                        bucket.push(EdgeIncidence {
                            edge: edge_use.clone(),
                            forward: 0,
                            reversed: 0,
                            other: 0,
                        });
                        bucket.last_mut().expect("just pushed")
                    };

                match edge_use.shape_orientation() {
                    ShapeOrientation::Forward => entry.forward += 1,
                    ShapeOrientation::Reversed => entry.reversed += 1,
                    ShapeOrientation::Internal | ShapeOrientation::External => entry.other += 1,
                }
            }
        }

        for entries in buckets.values() {
            for entry in entries {
                let total = entry.forward + entry.reversed + entry.other;
                if total != 2 || entry.forward != 1 || entry.reversed != 1 {
                    return false;
                }
            }
        }
    }

    true
}

/// Derive a viewport [`Color`] from a [`FinishedMaterial`]'s PBR properties,
/// matching upstream `Shape.material` setter (`pbr.interpolate_color()`).
fn material_default_color(material: &FinishedMaterial) -> Color {
    let [r, g, b, a] = material.pbr.interpolate_color();
    Color::from_rgba(r, g, b, a)
}

/// Propagate `inherited_color` and `inherited_material` top-down through
/// `node`'s subtree without overwriting values explicitly set on descendants.
fn propagate_appearance_recursive(
    node: &mut Shape,
    inherited_color: Option<Color>,
    inherited_material: Option<&FinishedMaterial>,
) {
    if node.material.is_none() {
        if let Some(mat) = inherited_material {
            node.material = Some(mat.clone());
        }
    }
    if node.color.is_none() {
        if let Some(col) = inherited_color {
            node.color = Some(col);
        } else if let Some(mat) = node.material.as_ref() {
            node.color = Some(material_default_color(mat));
        }
    }

    let next_color = node.color;
    let next_material = node.material.clone();
    for child in &mut node.children {
        propagate_appearance_recursive(child, next_color, next_material.as_ref());
    }
}

/// Apply `material` onto `shape` (updating `shape.color` from PBR albedo if
/// `material` is `Some`, matching upstream `Shape.material` setter) and
/// propagate inherited appearance down any children.
fn apply_material_to_shape(shape: &mut Shape, material: Option<FinishedMaterial>) {
    if let Some(ref mat) = material {
        shape.color = Some(material_default_color(mat));
    }
    shape.material = material;
    let color = shape.color;
    let mat_clone = shape.material.clone();
    for child in &mut shape.children {
        propagate_appearance_recursive(child, color, mat_clone.as_ref());
    }
}

/// Apply `color` onto `shape` and propagate it to any descendants whose
/// `color` is `None`.
fn apply_color_to_shape(shape: &mut Shape, color: Option<Color>) {
    shape.color = color;
    if let Some(col) = color {
        let mat_clone = shape.material.clone();
        for child in &mut shape.children {
            propagate_appearance_recursive(child, Some(col), mat_clone.as_ref());
        }
    }
}

/// Check whether `shape` is valid for [`Curve`] (`Edge`, `Wire`, or `Compound`
/// containing only 1D shapes).
fn validate_curve_shape(shape: &Shape) -> Result<()> {
    if shape.is_empty() {
        return Ok(());
    }
    match shape.shape_type() {
        ShapeType::Edge | ShapeType::Wire => Ok(()),
        ShapeType::Compound => {
            for elem in top_level_shapes_of(shape) {
                match elem.shape_type() {
                    ShapeType::Edge | ShapeType::Wire => {}
                    other => {
                        return Err(B123dError::topology_mismatch(
                            "Edge, Wire, or 1D Compound",
                            other.to_string(),
                        ));
                    }
                }
            }
            Ok(())
        }
        other => Err(B123dError::topology_mismatch(
            "Edge, Wire, or 1D Compound",
            other.to_string(),
        )),
    }
}

/// Check whether `shape` is valid for [`Sketch`] (`Face`, `Shell`, or
/// `Compound` containing only 2D shapes).
fn validate_sketch_shape(shape: &Shape) -> Result<()> {
    if shape.is_empty() {
        return Ok(());
    }
    match shape.shape_type() {
        ShapeType::Face | ShapeType::Shell => Ok(()),
        ShapeType::Compound => {
            for elem in top_level_shapes_of(shape) {
                match elem.shape_type() {
                    ShapeType::Face | ShapeType::Shell => {}
                    other => {
                        return Err(B123dError::topology_mismatch(
                            "Face, Shell, or 2D Compound",
                            other.to_string(),
                        ));
                    }
                }
            }
            Ok(())
        }
        other => Err(B123dError::topology_mismatch(
            "Face, Shell, or 2D Compound",
            other.to_string(),
        )),
    }
}

/// Check whether `shape` is valid for [`Part`] (`Solid`, `CompSolid`, or
/// `Compound` containing only 3D shapes).
fn validate_part_shape(shape: &Shape) -> Result<()> {
    if shape.is_empty() {
        return Ok(());
    }
    match shape.shape_type() {
        ShapeType::Solid | ShapeType::CompSolid => Ok(()),
        ShapeType::Compound => {
            for elem in top_level_shapes_of(shape) {
                match elem.shape_type() {
                    ShapeType::Solid | ShapeType::CompSolid => {}
                    other => {
                        return Err(B123dError::topology_mismatch(
                            "Solid, CompSolid, or 3D Compound",
                            other.to_string(),
                        ));
                    }
                }
            }
            Ok(())
        }
        other => Err(B123dError::topology_mismatch(
            "Solid, CompSolid, or 3D Compound",
            other.to_string(),
        )),
    }
}

/// Group `edges` into connected components (by endpoint proximity within
/// [`TOLERANCE`]) and build one [`Wire`] per component via
/// `BRepBuilderAPI_MakeWire`.
///
/// Mirrors upstream `Wire.combine` / `Curve.wires`.
fn combine_edges_to_wires(edges: &ShapeList<Edge>) -> ShapeList<Wire> {
    let n = edges.len();
    if n == 0 {
        return ShapeList::new();
    }

    // Extract endpoint coordinates for each edge.
    let mut endpoints: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
    for edge in edges {
        let verts = explore_typed::<Vertex>(edge, ShapeType::Vertex);
        let mut pts = Vec::with_capacity(verts.len());
        for v in &verts {
            if let Ok(pt) = topo_ds::vertex_point(v.as_occt()) {
                pts.push(pt);
            }
        }
        endpoints.push(pts);
    }

    // Disjoint-set union over edges sharing an endpoint within TOLERANCE.
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    let tol_sq = TOLERANCE * TOLERANCE;
    for i in 0..n {
        for j in (i + 1)..n {
            'pair: for p in &endpoints[i] {
                for q in &endpoints[j] {
                    let dx = p[0] - q[0];
                    let dy = p[1] - q[1];
                    let dz = p[2] - q[2];
                    if dx * dx + dy * dy + dz * dz <= tol_sq {
                        union(&mut parent, i, j);
                        break 'pair;
                    }
                }
            }
        }
    }

    // Preserve first-appearance order of components.
    let mut comp_order: Vec<usize> = Vec::new();
    let mut comp_edges: HashMap<usize, Vec<&Shape>> = HashMap::new();
    for (idx, edge) in edges.iter().enumerate() {
        let root = find(&mut parent, idx);
        if let Some(group) = comp_edges.get_mut(&root) {
            group.push(&edge.0);
        } else {
            comp_order.push(root);
            comp_edges.insert(root, vec![&edge.0]);
        }
    }

    let mut wires = ShapeList::with_capacity(comp_order.len());
    for root in comp_order {
        let group = &comp_edges[&root];
        if let Ok(comp) = make_occt_compound_from_shapes(group.iter().copied()) {
            if let Ok(raw_wire) = brep_builder::make_wire_from_edges(&comp) {
                if let Ok(wire) = Wire::from_raw_checked(raw_wire) {
                    wires.push(wire);
                }
            }
        }
    }
    wires
}

/// Format a scalar compactly (matching upstream `:.6g` / tolerance rounding).
fn format_scalar_compact(val: f64) -> String {
    let rounded = if val.abs() < 1e-9 {
        0.0
    } else {
        (val * 1e6).round() / 1e6
    };
    if rounded == 0.0 {
        "0".to_string()
    } else {
        format!("{rounded}")
    }
}

/// Format a [`Vector`] compactly like upstream `(x, y, z)`.
fn format_vector_compact(v: Vector) -> String {
    format!(
        "({}, {}, {})",
        format_scalar_compact(v.x),
        format_scalar_compact(v.y),
        format_scalar_compact(v.z),
    )
}

/// Human-readable topology class name for `render_tree`.
fn shape_type_label(shape: &Shape) -> &'static str {
    match shape.shape_type() {
        ShapeType::Compound => "Compound",
        ShapeType::CompSolid => "CompSolid",
        ShapeType::Solid => "Solid",
        ShapeType::Shell => "Shell",
        ShapeType::Face => "Face",
        ShapeType::Wire => "Wire",
        ShapeType::Edge => "Edge",
        ShapeType::Vertex => "Vertex",
        ShapeType::Shape => "Shape",
    }
}

// ---------------------------------------------------------------------------
// Pre-order tree iterator (replaces `anytree.PreOrderIter`)
// ---------------------------------------------------------------------------

/// Depth-first pre-order iterator over a [`Shape`] assembly tree.
///
/// Replaces upstream `anytree.PreOrderIter`.
#[derive(Clone, Debug)]
pub struct PreOrderIter<'a> {
    stack: Vec<&'a Shape>,
}

impl<'a> PreOrderIter<'a> {
    /// Construct a pre-order iterator starting with `root` itself, followed by
    /// all descendants in left-to-right depth-first order.
    pub fn from_root(root: &'a Shape) -> Self {
        Self { stack: vec![root] }
    }

    /// Construct a pre-order iterator over all strict descendants of `root`
    /// (excluding `root` itself), matching upstream `anytree` `.descendants`.
    pub fn descendants(root: &'a Shape) -> Self {
        let mut stack = Vec::with_capacity(root.children.len());
        for child in root.children.iter().rev() {
            stack.push(child);
        }
        Self { stack }
    }
}

impl<'a> Iterator for PreOrderIter<'a> {
    type Item = &'a Shape;

    fn next(&mut self) -> Option<Self::Item> {
        let node = self.stack.pop()?;
        for child in node.children.iter().rev() {
            self.stack.push(child);
        }
        Some(node)
    }
}

impl FusedIterator for PreOrderIter<'_> {}

// ---------------------------------------------------------------------------
// Tree rendering helper (replaces `anytree.RenderTree`)
// ---------------------------------------------------------------------------

struct RenderedRow<'a> {
    prefix: String,
    node: &'a Shape,
}

fn collect_render_rows<'a>(
    node: &'a Shape,
    ancestor_cont: &str,
    connector: &str,
    rows: &mut Vec<RenderedRow<'a>>,
) {
    let prefix = if connector.is_empty() {
        String::new()
    } else {
        format!("{ancestor_cont}{connector}")
    };
    rows.push(RenderedRow { prefix, node });

    let child_count = node.children.len();
    if child_count == 0 {
        return;
    }

    let next_cont = if connector.is_empty() {
        String::new()
    } else if connector == "├── " {
        format!("{ancestor_cont}│   ")
    } else {
        format!("{ancestor_cont}    ")
    };

    for (idx, child) in node.children.iter().enumerate() {
        let is_last = idx + 1 == child_count;
        let child_conn = if is_last { "└── " } else { "├── " };
        collect_render_rows(child, &next_cont, child_conn, rows);
    }
}

fn render_shape_tree(root: &Shape, show_center: bool) -> String {
    let mut rows = Vec::new();
    collect_render_rows(root, "", "", &mut rows);

    let max_label_col = rows
        .iter()
        .map(|row| row.prefix.chars().count() + row.node.label.chars().count())
        .max()
        .unwrap_or(0)
        .max(4);
    let label_width = max_label_col + 1;

    let mut out = String::new();
    for row in rows {
        let tree_col = format!("{}{}", row.prefix, row.node.label);
        let type_name = shape_type_label(row.node);
        let addr = (row.node as *const Shape) as usize;
        let loc_str = if show_center {
            let center = shape_bounding_box(row.node, None, true)
                .map(|bb| bb.center())
                .unwrap_or_default();
            format!("Center{}", format_vector_compact(center))
        } else {
            let loc = shape_location(row.node);
            format!(
                "Location({}, {})",
                format_vector_compact(loc.position),
                format_vector_compact(loc.orientation()),
            )
        };
        out.push_str(&format!(
            "{tree_col:<label_width$}{type_name:<9}at {addr:#x}, {loc_str}\n"
        ));
    }
    out
}

/// Depth-first pre-order mutable label search helper.
fn find_by_label_mut_recursive<'a>(node: &'a mut Shape, label: &str) -> Option<&'a mut Shape> {
    if node.label == label {
        return Some(node);
    }
    for child in &mut node.children {
        if let Some(found) = find_by_label_mut_recursive(child, label) {
            return Some(found);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Compound implementation
// ---------------------------------------------------------------------------

impl Compound {
    // ---- Constructors & Builders ----

    /// Construct an empty [`Compound`] backed by an empty `TopoDS_Compound`.
    #[inline]
    pub fn new() -> Self {
        Self::empty()
    }

    /// Construct a topological [`Compound`] packing all non-empty shapes into a
    /// `TopoDS_Compound`.
    ///
    /// Mirrors upstream `Compound(shapes)`. Empty input shapes are skipped; if
    /// all input shapes are empty (or the iterator is empty), an empty
    /// [`Compound`] is returned.
    pub fn from_shapes<I, S>(shapes: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<Shape>,
    {
        let collected: Vec<Shape> = shapes.into_iter().map(Into::into).collect();
        let raw = make_occt_compound_from_shapes(&collected)?;
        let mut comp = Self::from_raw(raw);
        if collected.len() == 1 {
            comp.0.with_meta_from(&collected[0]);
        }
        Ok(comp)
    }

    /// Construct an assembly [`Compound`] with explicit `children`, building
    /// its underlying `TopoDS_Compound` from those children.
    ///
    /// Mirrors upstream `Compound(children=[...])`.
    pub fn from_children<I, S>(children: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<Shape>,
    {
        let mut comp = Self::empty();
        comp.set_children(children)?;
        Ok(comp)
    }

    /// Set the display/assembly label (builder style).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.0.label = label.into();
        self
    }

    /// Set the sRGB + alpha color and propagate it to any uncolored descendants
    /// (builder style).
    pub fn with_color(mut self, color: Color) -> Self {
        apply_color_to_shape(&mut self.0, Some(color));
        self
    }

    /// Set the physical material, derive default color from its PBR properties,
    /// and propagate inherited material/color to descendants without explicit
    /// overrides (builder style).
    pub fn with_material(mut self, material: FinishedMaterial) -> Self {
        apply_material_to_shape(&mut self.0, Some(material));
        self
    }

    /// Attach assembly `children` and rebuild the underlying `TopoDS_Compound`
    /// while preserving `self`'s current location (builder style).
    pub fn with_children<I, S>(mut self, children: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<Shape>,
    {
        self.set_children(children)?;
        Ok(self)
    }

    /// Place this compound at `location` via `TopLoc_Location` (builder style).
    pub fn with_location(mut self, location: Location) -> Result<Self> {
        self.set_location(location)?;
        Ok(self)
    }

    // ---- Metadata & Appearance Propagation ----

    /// Display/assembly label of this compound.
    #[inline]
    pub fn label(&self) -> &str {
        &self.0.label
    }

    /// Update the display/assembly label.
    #[inline]
    pub fn set_label(&mut self, label: impl Into<String>) -> &mut Self {
        self.0.label = label.into();
        self
    }

    /// Optional sRGB + alpha color of this compound.
    #[inline]
    pub fn color(&self) -> Option<Color> {
        self.0.color
    }

    /// Set (or clear) the color of this compound; when `Some`, propagates to
    /// descendants whose `color` is `None`.
    pub fn set_color(&mut self, color: Option<Color>) -> &mut Self {
        apply_color_to_shape(&mut self.0, color);
        self
    }

    /// Optional engineering material and surface finish of this compound.
    #[inline]
    pub fn material(&self) -> Option<&FinishedMaterial> {
        self.0.material.as_ref()
    }

    /// Set (or clear) the material of this compound; when `Some`, updates color
    /// from PBR albedo and propagates inherited material/color to descendants
    /// without explicit overrides.
    pub fn set_material(&mut self, material: Option<FinishedMaterial>) -> &mut Self {
        apply_material_to_shape(&mut self.0, material);
        self
    }

    /// Propagate inherited `color` and `material` top-down across all
    /// descendants without overwriting explicit descendant overrides.
    pub fn propagate_metadata(&mut self) {
        let color = self.0.color;
        let material = self.0.material.clone();
        for child in &mut self.0.children {
            propagate_appearance_recursive(child, color, material.as_ref());
        }
    }

    // ---- Parent-Child Tree Operations (replacing `anytree`) ----

    /// Direct assembly children of this compound.
    #[inline]
    pub fn children(&self) -> &[Shape] {
        &self.0.children
    }

    /// Mutable slice of direct assembly children.
    ///
    /// If you mutate child geometry or locations, call
    /// [`Self::rebuild_from_children`] afterwards so the underlying
    /// `TopoDS_Compound` stays synchronized.
    #[inline]
    pub fn children_mut(&mut self) -> &mut [Shape] {
        &mut self.0.children
    }

    /// Replace all assembly children, propagate inherited color/material to
    /// children without explicit values, and rebuild the underlying
    /// `TopoDS_Compound` while keeping this compound's `TopLoc_Location`.
    pub fn set_children<I, S>(&mut self, children: I) -> Result<&mut Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<Shape>,
    {
        let mut next_children: Vec<Shape> = children.into_iter().map(Into::into).collect();
        let color = self.0.color;
        let material = self.0.material.clone();
        for child in &mut next_children {
            propagate_appearance_recursive(child, color, material.as_ref());
        }
        self.0.children = next_children;
        self.rebuild_from_children()?;
        Ok(self)
    }

    /// Append a child to this assembly, propagate inherited color/material onto
    /// it if unset, and rebuild the underlying `TopoDS_Compound` while keeping
    /// this compound's `TopLoc_Location`.
    pub fn add_child(&mut self, child: impl Into<Shape>) -> Result<&mut Self> {
        let mut child_shape: Shape = child.into();
        let color = self.0.color;
        let material = self.0.material.clone();
        propagate_appearance_recursive(&mut child_shape, color, material.as_ref());
        self.0.children.push(child_shape);
        self.rebuild_from_children()?;
        Ok(self)
    }

    /// Remove and return the direct child at `index`, rebuilding the underlying
    /// `TopoDS_Compound` while keeping this compound's `TopLoc_Location`.
    ///
    /// Returns [`B123dError::InvalidArgument`] if `index >= self.children().len()`.
    pub fn remove_child(&mut self, index: usize) -> Result<Shape> {
        if index >= self.0.children.len() {
            return Err(B123dError::invalid_argument(format!(
                "child index {index} out of bounds for Compound with {} children",
                self.0.children.len()
            )));
        }
        let removed = self.0.children.remove(index);
        self.rebuild_from_children()?;
        Ok(removed)
    }

    /// Remove and return the first direct child matching `label`, if present,
    /// rebuilding the underlying `TopoDS_Compound`.
    pub fn remove_child_by_label(&mut self, label: &str) -> Result<Option<Shape>> {
        let Some(pos) = self.0.children.iter().position(|c| c.label == label) else {
            return Ok(None);
        };
        self.remove_child(pos).map(Some)
    }

    /// Rebuild `self`'s underlying `TopoDS_Compound` from `self.children`,
    /// preserving `self`'s current `TopLoc_Location`.
    ///
    /// Mirrors upstream `Compound._rebuild_from_children`.
    pub fn rebuild_from_children(&mut self) -> Result<()> {
        let preserved_loc = if !self.0.is_null() {
            topo_ds::shape_get_location(self.0.as_occt()).ok()
        } else {
            None
        };

        let mut rebuilt = make_occt_compound_from_shapes(&self.0.children)?;
        if let Some(mat4x4) = preserved_loc {
            rebuilt = topo_ds::shape_located(&rebuilt, &mat4x4).map_err(B123dError::occt)?;
        }
        self.0.inner = rebuilt;
        Ok(())
    }

    /// Return all leaf nodes (nodes with no children) in this assembly subtree
    /// in depth-first pre-order.
    ///
    /// Matches `anytree.NodeMixin.leaves`: if `self` has no children, returns
    /// `vec![&self.0]`.
    pub fn leaves(&self) -> Vec<&Shape> {
        self.pre_order()
            .filter(|node| node.children.is_empty())
            .collect()
    }

    /// Depth-first pre-order iterator over all strict descendants of this
    /// compound (excluding `self`), matching `anytree.NodeMixin.descendants`.
    #[inline]
    pub fn descendants(&self) -> PreOrderIter<'_> {
        PreOrderIter::descendants(&self.0)
    }

    /// Depth-first pre-order iterator starting with `&self.0` followed by all
    /// descendants, matching `anytree.PreOrderIter(self)`.
    #[inline]
    pub fn pre_order(&self) -> PreOrderIter<'_> {
        PreOrderIter::from_root(&self.0)
    }

    /// Return the part nodes of this assembly (all descendants excluding
    /// non-leaf `Compound` sub-assemblies) in pre-order.
    ///
    /// Mirrors upstream `Compound._parts()`.
    pub fn parts(&self) -> Vec<&Shape> {
        self.descendants()
            .filter(|node| !(node.shape_type() == ShapeType::Compound && !node.children.is_empty()))
            .collect()
    }

    /// Render the assembly hierarchy as an indented Unicode box-drawing tree,
    /// matching upstream `anytree.RenderTree` (`ContStyle`: `├── `, `└── `,
    /// `│   `, `    `) and `Shape.show_topology`.
    pub fn render_tree(&self) -> String {
        render_shape_tree(&self.0, false)
    }

    /// Render the assembly hierarchy with either bounding-box centers
    /// (`show_center = true`) or local `Location`s (`show_center = false`).
    pub fn render_tree_with_center(&self, show_center: bool) -> String {
        render_shape_tree(&self.0, show_center)
    }

    /// Find the first node in pre-order (including `self`) whose `label`
    /// equals `label`.
    pub fn find_by_label(&self, label: &str) -> Option<&Shape> {
        self.pre_order().find(|node| node.label == label)
    }

    /// Find the first node in pre-order (including `self`) whose `label`
    /// equals `label`, returning a mutable reference.
    pub fn find_by_label_mut(&mut self, label: &str) -> Option<&mut Shape> {
        find_by_label_mut_recursive(&mut self.0, label)
    }

    /// Find all nodes in pre-order (including `self`) whose `label` equals
    /// `label`.
    pub fn find_all_by_label(&self, label: &str) -> Vec<&Shape> {
        self.pre_order()
            .filter(|node| node.label == label)
            .collect()
    }

    // ---- Topological Sub-shape Accessors ----

    /// Number of direct OCCT sub-shapes in this compound (`0` if empty).
    #[inline]
    pub fn len(&self) -> usize {
        if self.0.is_empty() {
            0
        } else {
            topo_ds::compound_nb_children(self.0.as_occt())
        }
    }

    /// Returns `true` if this compound is null or contains no direct OCCT sub-shapes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Direct OCCT sub-shapes of this compound via `TopoDS_Iterator`.
    pub fn subshapes(&self) -> ShapeList<Shape> {
        ShapeList::from(direct_occt_children(&self.0))
    }

    /// Recursively unwrap nested `TopoDS_Compound`s and return top-level
    /// non-compound shapes.
    pub fn top_level_shapes(&self) -> ShapeList<Shape> {
        ShapeList::from(top_level_shapes_of(&self.0))
    }

    /// All compounds nested inside this compound in post-order (innermost
    /// first, `self` last), matching upstream `Compound.compounds()`.
    pub fn compounds(&self) -> ShapeList<Compound> {
        if self.0.is_empty() || self.0.shape_type() != ShapeType::Compound {
            return ShapeList::new();
        }
        let mut result = Vec::new();
        for member in direct_occt_children(&self.0) {
            if member.shape_type() == ShapeType::Compound {
                let sub = Compound(member);
                result.extend(sub.compounds());
            }
        }
        result.push(self.clone());
        ShapeList::from(result)
    }

    /// Return the sole [`Compound`] if [`Self::compounds`] contains exactly
    /// one element.
    pub fn compound(&self) -> Result<Compound> {
        expect_single(self.compounds(), "single Compound", "compounds")
    }

    /// Extract all unique [`Solid`]s inside this compound.
    pub fn solids(&self) -> ShapeList<Solid> {
        explore_typed(&self.0, ShapeType::Solid)
    }

    /// Return the sole [`Solid`] inside this compound.
    pub fn solid(&self) -> Result<Solid> {
        expect_single(self.solids(), "single Solid", "solids")
    }

    /// Extract all unique [`Shell`]s inside this compound.
    pub fn shells(&self) -> ShapeList<Shell> {
        explore_typed(&self.0, ShapeType::Shell)
    }

    /// Return the sole [`Shell`] inside this compound.
    pub fn shell(&self) -> Result<Shell> {
        expect_single(self.shells(), "single Shell", "shells")
    }

    /// Extract all unique [`Face`]s inside this compound.
    pub fn faces(&self) -> ShapeList<Face> {
        explore_typed(&self.0, ShapeType::Face)
    }

    /// Return the sole [`Face`] inside this compound.
    pub fn face(&self) -> Result<Face> {
        expect_single(self.faces(), "single Face", "faces")
    }

    /// Extract all unique [`Wire`]s inside this compound.
    pub fn wires(&self) -> ShapeList<Wire> {
        explore_typed(&self.0, ShapeType::Wire)
    }

    /// Return the sole [`Wire`] inside this compound.
    pub fn wire(&self) -> Result<Wire> {
        expect_single(self.wires(), "single Wire", "wires")
    }

    /// Extract all unique [`Edge`]s inside this compound.
    pub fn edges(&self) -> ShapeList<Edge> {
        explore_typed(&self.0, ShapeType::Edge)
    }

    /// Return the sole [`Edge`] inside this compound.
    pub fn edge(&self) -> Result<Edge> {
        expect_single(self.edges(), "single Edge", "edges")
    }

    /// Extract all unique [`Vertex`]es inside this compound.
    pub fn vertices(&self) -> ShapeList<Vertex> {
        explore_typed(&self.0, ShapeType::Vertex)
    }

    /// Return the sole [`Vertex`] inside this compound.
    pub fn vertex(&self) -> Result<Vertex> {
        expect_single(self.vertices(), "single Vertex", "vertices")
    }

    /// Extract direct members matching `shape_type` from all nested compounds
    /// (without descending inside non-compound shapes), matching upstream
    /// `Compound.get_type`.
    pub fn get_type_shapes(&self, shape_type: ShapeType) -> ShapeList<Shape> {
        let mut results = ShapeList::new();
        for comp in self.compounds() {
            for child in direct_occt_children(&comp.0) {
                if child.shape_type() == shape_type {
                    results.push(child);
                }
            }
        }
        results
    }

    /// Strip unnecessary single-element `Compound` wrappers while propagating
    /// metadata (`label`, `color`, `material`, `joints`, `for_construction`).
    ///
    /// Mirrors upstream `Compound.unwrap(fully=True)`.
    pub fn unwrap_shape(&self, fully: bool) -> Shape {
        if self.len() == 1 {
            let mut single = direct_occt_children(&self.0)
                .into_iter()
                .next()
                .expect("len() == 1");
            single.with_meta_from(&self.0);

            if single.shape_type() == ShapeType::Compound {
                let mut unwrapped = Compound(single).unwrap_shape(fully);
                if !fully && unwrapped.shape_type() != ShapeType::Compound {
                    if let Ok(wrapped) = Compound::from_shapes([unwrapped.clone()]) {
                        unwrapped = wrapped.into_shape();
                    }
                }
                unwrapped.with_meta_from(&self.0);
                return unwrapped;
            }
            return if fully { single } else { self.0.clone() };
        }
        self.0.clone()
    }

    // ---- Geometric, Mass, Validity & Placement Queries ----

    /// Returns `true` if every top-level shape is watertight and manifold
    /// (every non-degenerate edge is shared by exactly two consistently
    /// oriented faces).
    pub fn is_manifold(&self) -> bool {
        shape_is_manifold(&self.0)
    }

    /// Returns `true` if OCCT `BRepCheck_Analyzer` reports no defects (empty
    /// compounds are considered valid, matching upstream `Shape.is_valid`).
    pub fn is_valid(&self) -> bool {
        if self.0.is_empty() {
            true
        } else {
            brep_builder::shape_is_valid(self.0.as_occt())
        }
    }

    /// Total volume of solids and standalone shells in this compound.
    pub fn volume(&self) -> f64 {
        shape_volume(&self.0)
    }

    /// Total surface area of all faces in this compound.
    pub fn area(&self) -> f64 {
        shape_area(&self.0)
    }

    /// Axis-aligned bounding box of this compound (`optimal = true`,
    /// `tolerance = None`). Returns [`BoundBox::empty`] when empty.
    pub fn bounding_box(&self) -> BoundBox {
        shape_bounding_box(&self.0, None, true).unwrap_or_else(|_| BoundBox::empty())
    }

    /// Axis-aligned bounding box with explicit `tolerance` and `optimal`
    /// settings, mirroring upstream `Shape.bounding_box(tolerance, optimal)`.
    pub fn bounding_box_with(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        shape_bounding_box(&self.0, tolerance, optimal)
    }

    /// Current local [`Location`] (`TopLoc_Location`) of this compound.
    pub fn location(&self) -> Location {
        shape_location(&self.0)
    }

    /// Set the local [`Location`] (`TopLoc_Location`) of this compound in place.
    pub fn set_location(&mut self, location: Location) -> Result<&mut Self> {
        let trsf = location.to_trsf4x4();
        let located =
            topo_ds::shape_located(self.0.try_as_occt()?, &trsf.m).map_err(B123dError::occt)?;
        self.0.inner = located;
        Ok(self)
    }

    /// Consistent topological dimension (`0`, `1`, `2`, `3`) of this compound's
    /// elements, or `None` if empty or mixed-dimension.
    pub fn dim(&self) -> Option<u8> {
        shape_dim(&self.0)
    }
}

// ---------------------------------------------------------------------------
// Curve (1D composite)
// ---------------------------------------------------------------------------

impl Curve {
    /// Construct an empty 1D [`Curve`].
    #[inline]
    pub fn new() -> Self {
        Self::empty()
    }

    /// Construct a [`Curve`] from 1D shapes (`Edge`, `Wire`, or 1D `Compound`).
    ///
    /// Returns [`B123dError::TopologyMismatch`] if any non-empty input shape
    /// has non-1D topology. When constructed from a single shape, its `label`,
    /// `color`, `material`, `joints`, and `for_construction` metadata are
    /// propagated onto the resulting [`Curve`].
    pub fn from_shapes<I, S>(shapes: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<Shape>,
    {
        let collected: Vec<Shape> = shapes.into_iter().map(Into::into).collect();
        for shape in &collected {
            validate_curve_shape(shape)?;
        }
        let raw = make_occt_compound_from_shapes(&collected)?;
        let mut curve = Self::from_raw(raw);
        if collected.len() == 1 {
            curve.0.with_meta_from(&collected[0]);
        }
        Ok(curve)
    }

    /// Wrap an [`Edge`] directly as a [`Curve`], preserving all metadata.
    #[inline]
    pub fn from_edge(edge: Edge) -> Self {
        Self(edge.into_shape())
    }

    /// Wrap a [`Wire`] directly as a [`Curve`], preserving all metadata.
    #[inline]
    pub fn from_wire(wire: Wire) -> Self {
        Self(wire.into_shape())
    }

    /// Convert a [`Compound`] into a [`Curve`], validating 1D topology and
    /// preserving all metadata and children.
    pub fn from_compound(compound: Compound) -> Result<Self> {
        validate_curve_shape(&compound.0)?;
        Ok(Self(compound.into_shape()))
    }

    /// Convert this [`Curve`] into a [`Compound`], wrapping a bare `Edge` or
    /// `Wire` in a `TopoDS_Compound` while preserving metadata and children.
    pub fn into_compound(self) -> Compound {
        if self.0.is_null() || self.0.shape_type() == ShapeType::Compound {
            return Compound(self.0);
        }
        let mut comp = match make_occt_compound_from_shapes([&self.0]) {
            Ok(raw) => Compound::from_raw(raw),
            Err(_) => Compound::empty(),
        };
        comp.0.with_meta_from(&self.0);
        comp.0.children = self.0.children;
        comp
    }

    /// Clone this [`Curve`] as a [`Compound`].
    pub fn as_compound(&self) -> Compound {
        self.clone().into_compound()
    }

    /// Set label (builder style).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.0.label = label.into();
        self
    }

    /// Set color and propagate to uncolored descendants (builder style).
    pub fn with_color(mut self, color: Color) -> Self {
        apply_color_to_shape(&mut self.0, Some(color));
        self
    }

    /// Set material, derive color from PBR properties, and propagate to
    /// descendants (builder style).
    pub fn with_material(mut self, material: FinishedMaterial) -> Self {
        apply_material_to_shape(&mut self.0, Some(material));
        self
    }

    /// Display/assembly label.
    #[inline]
    pub fn label(&self) -> &str {
        &self.0.label
    }

    /// Set display/assembly label.
    #[inline]
    pub fn set_label(&mut self, label: impl Into<String>) -> &mut Self {
        self.0.label = label.into();
        self
    }

    /// Optional sRGB + alpha color.
    #[inline]
    pub fn color(&self) -> Option<Color> {
        self.0.color
    }

    /// Set or clear color, propagating to uncolored descendants.
    pub fn set_color(&mut self, color: Option<Color>) -> &mut Self {
        apply_color_to_shape(&mut self.0, color);
        self
    }

    /// Optional engineering material.
    #[inline]
    pub fn material(&self) -> Option<&FinishedMaterial> {
        self.0.material.as_ref()
    }

    /// Set or clear material, updating color from PBR albedo and propagating
    /// to descendants.
    pub fn set_material(&mut self, material: Option<FinishedMaterial>) -> &mut Self {
        apply_material_to_shape(&mut self.0, material);
        self
    }

    /// Topological dimension of [`Curve`] (`1`).
    #[inline]
    pub const fn dim(&self) -> u8 {
        1
    }

    /// All unique [`Edge`]s in this curve.
    pub fn edges(&self) -> ShapeList<Edge> {
        explore_typed(&self.0, ShapeType::Edge)
    }

    /// Return the sole [`Edge`] in this curve.
    pub fn edge(&self) -> Result<Edge> {
        expect_single(self.edges(), "single Edge", "edges")
    }

    /// Wires formed by combining connected edges in this curve.
    ///
    /// Mirrors upstream `Curve.wires()` (issue #1232): edges stored directly
    /// in a `Curve` compound are combined into connected [`Wire`] components.
    pub fn wires(&self) -> ShapeList<Wire> {
        let edges = self.edges();
        if edges.is_empty() {
            return ShapeList::new();
        }
        let combined = combine_edges_to_wires(&edges);
        if !combined.is_empty() {
            combined
        } else {
            explore_typed(&self.0, ShapeType::Wire)
        }
    }

    /// Return the sole [`Wire`] formed from this curve's edges.
    pub fn wire(&self) -> Result<Wire> {
        expect_single(self.wires(), "single Wire", "wires")
    }

    /// All unique [`Vertex`]es in this curve.
    pub fn vertices(&self) -> ShapeList<Vertex> {
        explore_typed(&self.0, ShapeType::Vertex)
    }

    /// Return the sole [`Vertex`] in this curve.
    pub fn vertex(&self) -> Result<Vertex> {
        expect_single(self.vertices(), "single Vertex", "vertices")
    }

    /// Faces in this curve (empty for valid 1D geometry).
    pub fn faces(&self) -> ShapeList<Face> {
        explore_typed(&self.0, ShapeType::Face)
    }

    /// Solids in this curve (empty for valid 1D geometry).
    pub fn solids(&self) -> ShapeList<Solid> {
        explore_typed(&self.0, ShapeType::Solid)
    }

    /// Total arc length of all edges in this curve.
    pub fn length(&self) -> f64 {
        shape_length(&self.0)
    }

    /// Axis-aligned bounding box of this curve.
    pub fn bounding_box(&self) -> BoundBox {
        shape_bounding_box(&self.0, None, true).unwrap_or_else(|_| BoundBox::empty())
    }

    /// Axis-aligned bounding box with explicit `tolerance` and `optimal` flags.
    pub fn bounding_box_with(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        shape_bounding_box(&self.0, tolerance, optimal)
    }

    /// Returns `true` if OCCT `BRepCheck_Analyzer` reports this curve valid.
    pub fn is_valid(&self) -> bool {
        if self.0.is_empty() {
            true
        } else {
            brep_builder::shape_is_valid(self.0.as_occt())
        }
    }
}

// ---------------------------------------------------------------------------
// Sketch (2D composite)
// ---------------------------------------------------------------------------

impl Sketch {
    /// Construct an empty 2D [`Sketch`].
    #[inline]
    pub fn new() -> Self {
        Self::empty()
    }

    /// Construct a [`Sketch`] from 2D shapes (`Face`, `Shell`, or 2D `Compound`).
    ///
    /// Returns [`B123dError::TopologyMismatch`] if any non-empty input shape
    /// has non-2D topology. When constructed from a single shape, its `label`,
    /// `color`, `material`, `joints`, and `for_construction` metadata are
    /// propagated onto the resulting [`Sketch`].
    pub fn from_shapes<I, S>(shapes: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<Shape>,
    {
        let collected: Vec<Shape> = shapes.into_iter().map(Into::into).collect();
        for shape in &collected {
            validate_sketch_shape(shape)?;
        }
        let raw = make_occt_compound_from_shapes(&collected)?;
        let mut sketch = Self::from_raw(raw);
        if collected.len() == 1 {
            sketch.0.with_meta_from(&collected[0]);
        }
        Ok(sketch)
    }

    /// Wrap a [`Face`] directly as a [`Sketch`], preserving all metadata.
    #[inline]
    pub fn from_face(face: Face) -> Self {
        Self(face.into_shape())
    }

    /// Wrap a [`Shell`] directly as a [`Sketch`], preserving all metadata.
    #[inline]
    pub fn from_shell(shell: Shell) -> Self {
        Self(shell.into_shape())
    }

    /// Convert a [`Compound`] into a [`Sketch`], validating 2D topology and
    /// preserving all metadata and children.
    pub fn from_compound(compound: Compound) -> Result<Self> {
        validate_sketch_shape(&compound.0)?;
        Ok(Self(compound.into_shape()))
    }

    /// Convert this [`Sketch`] into a [`Compound`], wrapping a bare `Face` or
    /// `Shell` in a `TopoDS_Compound` while preserving metadata and children.
    pub fn into_compound(self) -> Compound {
        if self.0.is_null() || self.0.shape_type() == ShapeType::Compound {
            return Compound(self.0);
        }
        let mut comp = match make_occt_compound_from_shapes([&self.0]) {
            Ok(raw) => Compound::from_raw(raw),
            Err(_) => Compound::empty(),
        };
        comp.0.with_meta_from(&self.0);
        comp.0.children = self.0.children;
        comp
    }

    /// Clone this [`Sketch`] as a [`Compound`].
    pub fn as_compound(&self) -> Compound {
        self.clone().into_compound()
    }

    /// Set label (builder style).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.0.label = label.into();
        self
    }

    /// Set color and propagate to uncolored descendants (builder style).
    pub fn with_color(mut self, color: Color) -> Self {
        apply_color_to_shape(&mut self.0, Some(color));
        self
    }

    /// Set material, derive color from PBR properties, and propagate to
    /// descendants (builder style).
    pub fn with_material(mut self, material: FinishedMaterial) -> Self {
        apply_material_to_shape(&mut self.0, Some(material));
        self
    }

    /// Display/assembly label.
    #[inline]
    pub fn label(&self) -> &str {
        &self.0.label
    }

    /// Set display/assembly label.
    #[inline]
    pub fn set_label(&mut self, label: impl Into<String>) -> &mut Self {
        self.0.label = label.into();
        self
    }

    /// Optional sRGB + alpha color.
    #[inline]
    pub fn color(&self) -> Option<Color> {
        self.0.color
    }

    /// Set or clear color, propagating to uncolored descendants.
    pub fn set_color(&mut self, color: Option<Color>) -> &mut Self {
        apply_color_to_shape(&mut self.0, color);
        self
    }

    /// Optional engineering material.
    #[inline]
    pub fn material(&self) -> Option<&FinishedMaterial> {
        self.0.material.as_ref()
    }

    /// Set or clear material, updating color from PBR albedo and propagating
    /// to descendants.
    pub fn set_material(&mut self, material: Option<FinishedMaterial>) -> &mut Self {
        apply_material_to_shape(&mut self.0, material);
        self
    }

    /// Topological dimension of [`Sketch`] (`2`).
    #[inline]
    pub const fn dim(&self) -> u8 {
        2
    }

    /// All unique [`Face`]s in this sketch.
    pub fn faces(&self) -> ShapeList<Face> {
        explore_typed(&self.0, ShapeType::Face)
    }

    /// Return the sole [`Face`] in this sketch.
    pub fn face(&self) -> Result<Face> {
        expect_single(self.faces(), "single Face", "faces")
    }

    /// All unique [`Shell`]s in this sketch.
    pub fn shells(&self) -> ShapeList<Shell> {
        explore_typed(&self.0, ShapeType::Shell)
    }

    /// All unique [`Wire`]s in this sketch.
    pub fn wires(&self) -> ShapeList<Wire> {
        explore_typed(&self.0, ShapeType::Wire)
    }

    /// All unique [`Edge`]s in this sketch.
    pub fn edges(&self) -> ShapeList<Edge> {
        explore_typed(&self.0, ShapeType::Edge)
    }

    /// All unique [`Vertex`]es in this sketch.
    pub fn vertices(&self) -> ShapeList<Vertex> {
        explore_typed(&self.0, ShapeType::Vertex)
    }

    /// Solids in this sketch (empty for valid 2D geometry).
    pub fn solids(&self) -> ShapeList<Solid> {
        explore_typed(&self.0, ShapeType::Solid)
    }

    /// Total surface area of all faces in this sketch.
    pub fn area(&self) -> f64 {
        shape_area(&self.0)
    }

    /// Axis-aligned bounding box of this sketch.
    pub fn bounding_box(&self) -> BoundBox {
        shape_bounding_box(&self.0, None, true).unwrap_or_else(|_| BoundBox::empty())
    }

    /// Axis-aligned bounding box with explicit `tolerance` and `optimal` flags.
    pub fn bounding_box_with(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        shape_bounding_box(&self.0, tolerance, optimal)
    }

    /// Returns `true` if OCCT `BRepCheck_Analyzer` reports this sketch valid.
    pub fn is_valid(&self) -> bool {
        if self.0.is_empty() {
            true
        } else {
            brep_builder::shape_is_valid(self.0.as_occt())
        }
    }
}

// ---------------------------------------------------------------------------
// Part (3D composite)
// ---------------------------------------------------------------------------

impl Part {
    /// Construct an empty 3D [`Part`].
    #[inline]
    pub fn new() -> Self {
        Self::empty()
    }

    /// Construct a [`Part`] from 3D shapes (`Solid`, `CompSolid`, or 3D
    /// `Compound`).
    ///
    /// Returns [`B123dError::TopologyMismatch`] if any non-empty input shape
    /// has non-3D topology. When constructed from a single shape, its `label`,
    /// `color`, `material`, `joints`, and `for_construction` metadata are
    /// propagated onto the resulting [`Part`].
    pub fn from_shapes<I, S>(shapes: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<Shape>,
    {
        let collected: Vec<Shape> = shapes.into_iter().map(Into::into).collect();
        for shape in &collected {
            validate_part_shape(shape)?;
        }
        let raw = make_occt_compound_from_shapes(&collected)?;
        let mut part = Self::from_raw(raw);
        if collected.len() == 1 {
            part.0.with_meta_from(&collected[0]);
        }
        Ok(part)
    }

    /// Wrap a [`Solid`] directly as a [`Part`], preserving all metadata.
    #[inline]
    pub fn from_solid(solid: Solid) -> Self {
        Self(solid.into_shape())
    }

    /// Convert a [`Compound`] into a [`Part`], validating 3D topology and
    /// preserving all metadata and children.
    pub fn from_compound(compound: Compound) -> Result<Self> {
        validate_part_shape(&compound.0)?;
        Ok(Self(compound.into_shape()))
    }

    /// Convert this [`Part`] into a [`Compound`], wrapping a bare `Solid` in a
    /// `TopoDS_Compound` while preserving metadata and children.
    pub fn into_compound(self) -> Compound {
        if self.0.is_null() || self.0.shape_type() == ShapeType::Compound {
            return Compound(self.0);
        }
        let mut comp = match make_occt_compound_from_shapes([&self.0]) {
            Ok(raw) => Compound::from_raw(raw),
            Err(_) => Compound::empty(),
        };
        comp.0.with_meta_from(&self.0);
        comp.0.children = self.0.children;
        comp
    }

    /// Clone this [`Part`] as a [`Compound`].
    pub fn as_compound(&self) -> Compound {
        self.clone().into_compound()
    }

    /// Set label (builder style).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.0.label = label.into();
        self
    }

    /// Set color and propagate to uncolored descendants (builder style).
    pub fn with_color(mut self, color: Color) -> Self {
        apply_color_to_shape(&mut self.0, Some(color));
        self
    }

    /// Set material, derive color from PBR properties, and propagate to
    /// descendants (builder style).
    pub fn with_material(mut self, material: FinishedMaterial) -> Self {
        apply_material_to_shape(&mut self.0, Some(material));
        self
    }

    /// Display/assembly label.
    #[inline]
    pub fn label(&self) -> &str {
        &self.0.label
    }

    /// Set display/assembly label.
    #[inline]
    pub fn set_label(&mut self, label: impl Into<String>) -> &mut Self {
        self.0.label = label.into();
        self
    }

    /// Optional sRGB + alpha color.
    #[inline]
    pub fn color(&self) -> Option<Color> {
        self.0.color
    }

    /// Set or clear color, propagating to uncolored descendants.
    pub fn set_color(&mut self, color: Option<Color>) -> &mut Self {
        apply_color_to_shape(&mut self.0, color);
        self
    }

    /// Optional engineering material.
    #[inline]
    pub fn material(&self) -> Option<&FinishedMaterial> {
        self.0.material.as_ref()
    }

    /// Set or clear material, updating color from PBR albedo and propagating
    /// to descendants.
    pub fn set_material(&mut self, material: Option<FinishedMaterial>) -> &mut Self {
        apply_material_to_shape(&mut self.0, material);
        self
    }

    /// Topological dimension of [`Part`] (`3`).
    #[inline]
    pub const fn dim(&self) -> u8 {
        3
    }

    /// All unique [`Solid`]s in this part.
    pub fn solids(&self) -> ShapeList<Solid> {
        explore_typed(&self.0, ShapeType::Solid)
    }

    /// Return the sole [`Solid`] in this part.
    pub fn solid(&self) -> Result<Solid> {
        expect_single(self.solids(), "single Solid", "solids")
    }

    /// All unique [`Shell`]s in this part.
    pub fn shells(&self) -> ShapeList<Shell> {
        explore_typed(&self.0, ShapeType::Shell)
    }

    /// Return the sole [`Shell`] in this part.
    pub fn shell(&self) -> Result<Shell> {
        expect_single(self.shells(), "single Shell", "shells")
    }

    /// All unique [`Face`]s in this part.
    pub fn faces(&self) -> ShapeList<Face> {
        explore_typed(&self.0, ShapeType::Face)
    }

    /// Return the sole [`Face`] in this part.
    pub fn face(&self) -> Result<Face> {
        expect_single(self.faces(), "single Face", "faces")
    }

    /// All unique [`Wire`]s in this part.
    pub fn wires(&self) -> ShapeList<Wire> {
        explore_typed(&self.0, ShapeType::Wire)
    }

    /// All unique [`Edge`]s in this part.
    pub fn edges(&self) -> ShapeList<Edge> {
        explore_typed(&self.0, ShapeType::Edge)
    }

    /// All unique [`Vertex`]es in this part.
    pub fn vertices(&self) -> ShapeList<Vertex> {
        explore_typed(&self.0, ShapeType::Vertex)
    }

    /// Nested [`Compound`]s in this part (empty when wrapping a bare `Solid`).
    pub fn compounds(&self) -> ShapeList<Compound> {
        if self.0.shape_type() == ShapeType::Compound {
            Compound(self.0.clone()).compounds()
        } else {
            ShapeList::new()
        }
    }

    /// Return the sole [`Compound`] in this part.
    pub fn compound(&self) -> Result<Compound> {
        expect_single(self.compounds(), "single Compound", "compounds")
    }

    /// Total volume of solids in this part.
    pub fn volume(&self) -> f64 {
        shape_volume(&self.0)
    }

    /// Total surface area of all faces in this part.
    pub fn area(&self) -> f64 {
        shape_area(&self.0)
    }

    /// Returns `true` if this part is watertight and manifold.
    pub fn is_manifold(&self) -> bool {
        shape_is_manifold(&self.0)
    }

    /// Returns `true` if OCCT `BRepCheck_Analyzer` reports this part valid.
    pub fn is_valid(&self) -> bool {
        if self.0.is_empty() {
            true
        } else {
            brep_builder::shape_is_valid(self.0.as_occt())
        }
    }

    /// Axis-aligned bounding box of this part.
    pub fn bounding_box(&self) -> BoundBox {
        shape_bounding_box(&self.0, None, true).unwrap_or_else(|_| BoundBox::empty())
    }

    /// Axis-aligned bounding box with explicit `tolerance` and `optimal` flags.
    pub fn bounding_box_with(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        shape_bounding_box(&self.0, tolerance, optimal)
    }
}

// ---------------------------------------------------------------------------
// Conversions among composite wrappers and their primary shape kinds
// ---------------------------------------------------------------------------

impl From<Curve> for Compound {
    #[inline]
    fn from(curve: Curve) -> Self {
        curve.into_compound()
    }
}

impl From<Sketch> for Compound {
    #[inline]
    fn from(sketch: Sketch) -> Self {
        sketch.into_compound()
    }
}

impl From<Part> for Compound {
    #[inline]
    fn from(part: Part) -> Self {
        part.into_compound()
    }
}

impl TryFrom<Compound> for Curve {
    type Error = B123dError;

    #[inline]
    fn try_from(compound: Compound) -> Result<Self> {
        Self::from_compound(compound)
    }
}

impl TryFrom<Compound> for Sketch {
    type Error = B123dError;

    #[inline]
    fn try_from(compound: Compound) -> Result<Self> {
        Self::from_compound(compound)
    }
}

impl TryFrom<Compound> for Part {
    type Error = B123dError;

    #[inline]
    fn try_from(compound: Compound) -> Result<Self> {
        Self::from_compound(compound)
    }
}

impl From<Edge> for Curve {
    #[inline]
    fn from(edge: Edge) -> Self {
        Self::from_edge(edge)
    }
}

impl From<Wire> for Curve {
    #[inline]
    fn from(wire: Wire) -> Self {
        Self::from_wire(wire)
    }
}

impl From<Face> for Sketch {
    #[inline]
    fn from(face: Face) -> Self {
        Self::from_face(face)
    }
}

impl From<Shell> for Sketch {
    #[inline]
    fn from(shell: Shell) -> Self {
        Self::from_shell(shell)
    }
}

impl From<Solid> for Part {
    #[inline]
    fn from(solid: Solid) -> Self {
        Self::from_solid(solid)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    use b123d_core::enums::Intrinsic;
    use b123d_core::materials::resolve_material;

    fn make_box_solid(dx: f64, dy: f64, dz: f64) -> Solid {
        let raw = brep_builder::make_box(dx, dy, dz).expect("make_box");
        Solid::from_raw_checked(raw).expect("Solid")
    }

    fn make_located_box(dx: f64, dy: f64, dz: f64, loc: Location) -> Solid {
        let raw = brep_builder::make_box(dx, dy, dz).expect("make_box");
        let located = topo_ds::shape_located(&raw, &loc.to_trsf4x4().m).expect("shape_located");
        Solid::from_raw_checked(located).expect("Solid")
    }

    fn make_rect_face(w: f64, h: f64) -> Face {
        let pts = [0.0, 0.0, 0.0, w, 0.0, 0.0, w, h, 0.0, 0.0, h, 0.0];
        let wire = brep_builder::make_polygon(&pts, true).expect("make_polygon");
        let face = brep_builder::make_face_from_wire(&wire, true).expect("make_face_from_wire");
        Face::from_raw_checked(face).expect("Face")
    }

    fn make_line_edge(p1: [f64; 3], p2: [f64; 3]) -> Edge {
        let raw = brep_builder::make_edge_two_pts(&p1, &p2).expect("make_edge_two_pts");
        Edge::from_raw_checked(raw).expect("Edge")
    }

    #[test]
    fn compound_hierarchy_and_mutations() {
        let mut box_a = make_box_solid(1.0, 1.0, 1.0);
        box_a.label = "box_a".into();
        let mut box_b = make_located_box(2.0, 2.0, 2.0, Location::from_position((5.0, 0.0, 0.0)));
        box_b.label = "box_b".into();
        let mut box_c = make_located_box(1.0, 2.0, 3.0, Location::from_position((0.0, 5.0, 0.0)));
        box_c.label = "box_c".into();

        let sub = Compound::from_children([box_b, box_c])
            .expect("sub")
            .with_label("sub_asm");

        let mut root = Compound::new()
            .with_label("root")
            .with_location(Location::from_position((10.0, 0.0, 0.0)))
            .expect("with_location");
        root.add_child(box_a).expect("add box_a");
        root.add_child(sub).expect("add sub");

        assert_eq!(root.children().len(), 2);
        assert_eq!(root.solids().len(), 3);
        assert!((root.volume() - (1.0 + 8.0 + 6.0)).abs() < 1e-6);

        // Assembly location is preserved across add_child / remove_child / set_children.
        let loc = root.location();
        assert!((loc.position.x - 10.0).abs() < 1e-6);
        let bb = root.bounding_box();
        assert!((bb.xmin - 10.0).abs() < 1e-6);
        assert!((bb.xmax - 17.0).abs() < 1e-6);

        // find_by_label finds root, direct children, and deeply nested nodes.
        assert_eq!(
            root.find_by_label("root").map(|s| s.label.as_str()),
            Some("root")
        );
        assert_eq!(
            root.find_by_label("box_c").map(|s| s.label.as_str()),
            Some("box_c")
        );
        assert!(root.find_by_label("missing").is_none());

        // remove_child updates children & OCCT compound while keeping location.
        let removed = root.remove_child(0).expect("remove_child(0)");
        assert_eq!(removed.label, "box_a");
        assert_eq!(root.children().len(), 1);
        assert_eq!(root.solids().len(), 2);
        assert!((root.location().position.x - 10.0).abs() < 1e-6);
        assert!(root.remove_child(5).is_err());

        // set_children replaces all children while preserving location.
        let replacement = make_box_solid(3.0, 3.0, 3.0);
        root.set_children([replacement]).expect("set_children");
        assert_eq!(root.children().len(), 1);
        assert!((root.volume() - 27.0).abs() < 1e-6);
        assert!((root.location().position.x - 10.0).abs() < 1e-6);
    }

    #[test]
    fn compound_preorder_traversal_and_leaves() {
        let mut leaf1 = make_box_solid(1.0, 1.0, 1.0);
        leaf1.label = "leaf1".into();
        let mut leaf2 = make_box_solid(1.0, 1.0, 1.0);
        leaf2.label = "leaf2".into();
        let mut leaf3 = make_box_solid(1.0, 1.0, 1.0);
        leaf3.label = "leaf3".into();
        let mut leaf4 = make_box_solid(1.0, 1.0, 1.0);
        leaf4.label = "leaf4".into();

        let branch_a = Compound::from_children([leaf2, leaf3])
            .expect("branch_a")
            .with_label("branch_a");
        let branch_b = Compound::from_children([leaf4])
            .expect("branch_b")
            .with_label("branch_b");
        let root = Compound::from_children([Shape::from(leaf1), branch_a.into(), branch_b.into()])
            .expect("root")
            .with_label("root");

        let desc_labels: Vec<&str> = root.descendants().map(|n| n.label.as_str()).collect();
        assert_eq!(
            desc_labels,
            vec!["leaf1", "branch_a", "leaf2", "leaf3", "branch_b", "leaf4"]
        );

        let preorder_labels: Vec<&str> = root.pre_order().map(|n| n.label.as_str()).collect();
        assert_eq!(
            preorder_labels,
            vec!["root", "leaf1", "branch_a", "leaf2", "leaf3", "branch_b", "leaf4"]
        );

        let leaf_labels: Vec<&str> = root
            .leaves()
            .into_iter()
            .map(|n| n.label.as_str())
            .collect();
        assert_eq!(leaf_labels, vec!["leaf1", "leaf2", "leaf3", "leaf4"]);

        let empty = Compound::new().with_label("solo");
        assert_eq!(empty.descendants().count(), 0);
        assert_eq!(
            empty
                .leaves()
                .into_iter()
                .map(|n| n.label.as_str())
                .collect::<Vec<_>>(),
            vec!["solo"]
        );
    }

    #[test]
    fn compound_render_tree_matches_anytree_style() {
        let mut box_node = make_located_box(
            1.0,
            1.0,
            1.0,
            Location::from_position_and_orientation(
                (0.0, 0.0, 0.0),
                (45.0, 45.0, 0.0),
                Intrinsic::XYZ,
            ),
        );
        box_node.label = "box".into();

        let mut sphere_raw =
            Solid::from_raw_checked(brep_builder::make_sphere(1.0, TAU).expect("make_sphere"))
                .expect("Solid");
        let sphere_loc = Location::from_position((1.0, 2.0, 3.0));
        sphere_raw.0.inner =
            topo_ds::shape_located(sphere_raw.as_occt(), &sphere_loc.to_trsf4x4().m)
                .expect("located sphere");
        sphere_raw.label = "sphere".into();

        let sub = Compound::from_children([sphere_raw])
            .expect("sub")
            .with_label("sub");

        let assembly = Compound::from_children([Shape::from(box_node), sub.into()])
            .expect("assembly")
            .with_label("assembly");

        let rendered = assembly.render_tree();
        let lines: Vec<&str> = rendered.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(lines[0].starts_with("assembly"));
        assert!(lines[0].contains("Compound at 0x"));
        assert!(lines[0].ends_with("Location((0, 0, 0), (0, 0, 0))"));
        assert!(lines[1].starts_with("├── box"));
        assert!(lines[1].contains("Solid    at 0x"));
        assert!(lines[2].starts_with("└── sub"));
        assert!(lines[2].contains("Compound at 0x"));
        assert!(lines[3].starts_with("    └── sphere"));
        assert!(lines[3].contains("Solid    at 0x"));
        assert!(lines[3].ends_with("Location((1, 2, 3), (0, 0, 0))"));
    }

    #[test]
    fn compound_topology_queries_and_manifoldness() {
        let box1 = make_box_solid(2.0, 3.0, 4.0);
        let sphere =
            Solid::from_raw_checked(brep_builder::make_sphere(1.0, TAU).expect("make_sphere"))
                .expect("Solid");
        let cone = Solid::from_raw_checked(
            brep_builder::make_cone(2.0, 0.0, 3.0, TAU).expect("make_cone"),
        )
        .expect("Solid");

        let comp = Compound::from_shapes([box1.clone(), sphere, cone]).expect("from_shapes");
        assert!(comp.is_valid());
        assert!(comp.is_manifold());
        assert_eq!(comp.solids().len(), 3);
        assert_eq!(comp.shells().len(), 3);
        assert!(comp.faces().len() >= 9);

        let box_comp = Compound::from_shapes([box1]).expect("box_comp");
        assert_eq!(box_comp.solids().len(), 1);
        assert_eq!(box_comp.shells().len(), 1);
        assert_eq!(box_comp.faces().len(), 6);
        assert_eq!(box_comp.wires().len(), 6);
        assert_eq!(box_comp.edges().len(), 12);
        assert_eq!(box_comp.vertices().len(), 8);
        assert!((box_comp.volume() - 24.0).abs() < 1e-6);
        assert!((box_comp.area() - 52.0).abs() < 1e-6);

        let bb = box_comp.bounding_box();
        assert!(!bb.is_empty());
        assert!((bb.size().x - 2.0).abs() < 1e-6);
        assert!((bb.size().y - 3.0).abs() < 1e-6);
        assert!((bb.size().z - 4.0).abs() < 1e-6);

        // Single planar face and empty compound are NOT manifold.
        let open_face_comp = Compound::from_shapes([make_rect_face(2.0, 2.0)]).expect("face");
        assert!(!open_face_comp.is_manifold());
        assert!(!Compound::new().is_manifold());
        assert!(Compound::new().is_valid());
        assert_eq!(Compound::new().volume(), 0.0);
        assert_eq!(Compound::new().area(), 0.0);
        assert!(Compound::new().bounding_box().is_empty());
    }

    #[test]
    fn part_sketch_curve_wrapping_and_metadata_propagation() {
        let steel = resolve_material("mild_steel").expect("mild_steel");
        let blue = Color::from_rgb(0.0, 0.0, 1.0);
        let red = Color::from_rgb(1.0, 0.0, 0.0);

        // Part wrapping a single Solid preserves metadata and exposes 3D accessors.
        let mut solid = make_box_solid(2.0, 2.0, 2.0);
        solid.label = "housing".into();
        solid.color = Some(blue);
        let part = Part::from_shapes([solid.clone()]).expect("Part::from_shapes");
        assert_eq!(part.dim(), 3);
        assert_eq!(part.label(), "housing");
        assert_eq!(part.color(), Some(blue));
        assert_eq!(part.solids().len(), 1);
        assert_eq!(part.faces().len(), 6);
        assert_eq!(part.edges().len(), 12);
        assert!((part.volume() - 8.0).abs() < 1e-6);
        assert!((part.area() - 24.0).abs() < 1e-6);
        assert!(part.is_manifold());

        // Bare solid wrapped directly via Part::from_solid has 0 compounds.
        let bare_part = Part::from_solid(solid).with_material(steel.clone());
        assert_eq!(bare_part.compounds().len(), 0);
        assert!(bare_part.material().is_some());
        assert!(bare_part.color().is_some());

        // Part rejects non-3D shapes.
        assert!(Part::from_shapes([make_rect_face(1.0, 1.0)]).is_err());

        // Sketch wrapping planar faces.
        let mut face = make_rect_face(3.0, 4.0);
        face.label = "profile".into();
        let sketch = Sketch::from_shapes([face]).expect("Sketch::from_shapes");
        assert_eq!(sketch.dim(), 2);
        assert_eq!(sketch.label(), "profile");
        assert_eq!(sketch.faces().len(), 1);
        assert_eq!(sketch.edges().len(), 4);
        assert_eq!(sketch.solids().len(), 0);
        assert!((sketch.area() - 12.0).abs() < 1e-6);
        assert!(Sketch::from_shapes([make_box_solid(1.0, 1.0, 1.0)]).is_err());

        // Curve wrapping connected and disconnected edges.
        let e1 = make_line_edge([0.0, 0.0, 0.0], [5.0, 0.0, 0.0]);
        let e2 = make_line_edge([5.0, 0.0, 0.0], [5.0, 5.0, 0.0]);
        let curve = Curve::from_shapes([e1.clone(), e2.clone()])
            .expect("Curve::from_shapes")
            .with_label("path")
            .with_color(red);
        assert_eq!(curve.dim(), 1);
        assert_eq!(curve.label(), "path");
        assert_eq!(curve.color(), Some(red));
        assert_eq!(curve.edges().len(), 2);
        assert_eq!(curve.wires().len(), 1);
        assert!(curve.wire().is_ok());
        assert!((curve.length() - 10.0).abs() < 1e-6);

        let e3 = make_line_edge([0.0, 10.0, 0.0], [5.0, 10.0, 0.0]);
        let disconnected = Curve::from_shapes([e1, e2, e3]).expect("disconnected");
        assert_eq!(disconnected.wires().len(), 2);
        assert!(disconnected.wire().is_err());
        assert!(Curve::from_shapes([make_rect_face(1.0, 1.0)]).is_err());

        // Color & material propagation down a Compound tree without overwriting
        // explicit child overrides.
        let mut explicit_child = make_box_solid(1.0, 1.0, 1.0);
        explicit_child.label = "explicit".into();
        explicit_child.color = Some(blue);
        let mut inherited_child = make_box_solid(1.0, 1.0, 1.0);
        inherited_child.label = "inherited".into();

        let asm = Compound::from_children([explicit_child, inherited_child])
            .expect("asm")
            .with_material(steel.clone());
        assert_eq!(asm.children()[0].color, Some(blue));
        assert_eq!(asm.children()[1].color, asm.color());
        assert_eq!(asm.children()[0].material.as_ref(), Some(&steel));
        assert_eq!(asm.children()[1].material.as_ref(), Some(&steel));
    }
}
