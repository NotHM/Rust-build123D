//! 3D CAD exporters for STEP, BREP, IGES, STL, OBJ, and glTF 2.0 / GLB.
//!
//! Ports upstream Python `build123d/exporters3d.py` using:
//!
//! - OpenCASCADE XCAF/XDE (`STEPCAFControl_Writer`, `RWGltf_CafWriter`) via
//!   `b123d_occt_sys::xcaf_io`.
//! - ASCII/binary BREP (`BRepTools` / `BinTools`), IGES (`IGESControl_Writer`),
//!   and STL (`StlAPI_Writer`) via `b123d_occt_sys::xcaf_io`.
//! - Pure-Rust Wavefront OBJ generation with optional UV extraction,
//!   aspect-preserving shelf atlas packing, and configurable island gutter.
//! - Pure-Rust glTF 2.0 / GLB PBR material injection using `gltf-json` and
//!   [`b123d_core::materials::PbrProperties`], replacing upstream
//!   `threejs_materials.inject_materials`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::Path;

use b123d_core::enums::{ShapeType, Unit};
use b123d_core::geometry::{Axis, Color, Location};
use b123d_core::materials::{srgb_rgb_to_linear, PbrProperties};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::hlr_extrema::ffi as mesh_ffi;
use b123d_occt_sys::xcaf_io::{ffi as xcaf_ffi, xcaf_color_type};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::Shape;
use gltf_json::extensions::material::{
    IndexOfRefraction, Ior, Specular, SpecularColorFactor, SpecularFactor,
};
use gltf_json::material::{AlphaMode, PbrBaseColorFactor, StrengthFactor};
use gltf_json::validation::Checked;
use gltf_json::{Index, Root};

use crate::options::{
    unit_to_occt_str, BrepFormatOptions, ExportNode, GltfExportOptions, IgesExportOptions,
    ObjExportOptions, StepExportOptions, StlExportOptions,
};

/// glTF binary container magic (`"glTF"` little-endian).
const GLB_MAGIC: u32 = 0x4654_6C67;
/// glTF binary chunk type for JSON (`"JSON"` little-endian).
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;
/// glTF binary chunk type for binary buffer (`"BIN\0"` little-endian).
#[cfg(test)]
const GLB_CHUNK_BIN: u32 = 0x004E_4942;

/// Reject empty or null shapes before invoking CAD writers.
fn ensure_non_empty(shape: &Shape) -> Result<()> {
    if shape.is_null() || shape.is_empty() {
        return Err(B123dError::invalid_argument(
            "there is nothing to export: the shape is empty",
        ));
    }
    Ok(())
}

/// Ensure a file path has an existing parent directory (when non-empty).
fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.is_dir() {
            return Err(B123dError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("destination directory does not exist: {}", parent.display()),
            )));
        }
    }
    Ok(())
}

/// Compute the effective scale factor in meters for an OCCT XCAF document.
fn unit_scale_meters(unit: Unit) -> Result<f64> {
    unit.to_meters_scale().ok_or_else(|| {
        B123dError::invalid_argument(format!("mass unit `{unit}` is not a valid CAD length unit"))
    })
}

/// Flat preorder entry built from a [`Shape`] assembly tree for XCAF export.
struct FlatShapeNode<'a> {
    shape: &'a Shape,
    parent_idx: Option<usize>,
}

fn flatten_shape_tree(root: &Shape) -> Vec<FlatShapeNode<'_>> {
    let mut out = Vec::new();
    fn visit<'a>(node: &'a Shape, parent_idx: Option<usize>, out: &mut Vec<FlatShapeNode<'a>>) {
        let idx = out.len();
        out.push(FlatShapeNode {
            shape: node,
            parent_idx,
        });
        for child in &node.children {
            visit(child, Some(idx), out);
        }
    }
    visit(root, None, &mut out);
    out
}

/// Propagate a leaf compound's color to its constituent solids, faces, or edges.
fn propagate_leaf_compound_color(
    doc: &mut UniquePtr<b123d_occt_sys::common::ffi::OcctXcafDoc>,
    label_entry: &str,
    shape: &Shape,
    rgba: &[f32; 4],
) -> Result<()> {
    if shape.shape_type() != ShapeType::Compound || !shape.children.is_empty() {
        return Ok(());
    }

    let solids = shape.solids();
    let (sub_shapes, color_type): (Vec<Shape>, u8) = if !solids.is_empty() {
        (
            solids.iter().map(|s| s.as_shape().clone()).collect(),
            xcaf_color_type::SURF,
        )
    } else {
        let faces = shape.faces();
        if !faces.is_empty() {
            (
                faces.iter().map(|f| f.as_shape().clone()).collect(),
                xcaf_color_type::SURF,
            )
        } else {
            let edges = shape.edges();
            (
                edges.iter().map(|e| e.as_shape().clone()).collect(),
                xcaf_color_type::CURV,
            )
        }
    };

    for sub in sub_shapes {
        if sub.is_null() {
            continue;
        }
        let Some(pinned) = doc.as_mut() else {
            return Err(B123dError::occt("null XCAF document"));
        };
        if let Ok(sub_entry) = xcaf_ffi::xcaf_doc_add_sub_shape(pinned, label_entry, sub.as_occt())
        {
            if !sub_entry.is_empty() {
                let Some(pinned) = doc.as_mut() else {
                    return Err(B123dError::occt("null XCAF document"));
                };
                let _ = xcaf_ffi::xcaf_doc_set_color_rgba(pinned, &sub_entry, rgba, color_type);
            }
        }
    }
    Ok(())
}

/// Build an OCCT XCAF/XDE document from a [`Shape`] tree, preserving assembly
/// hierarchy, UTF-8 labels (with optional inherited auto-numbering matching
/// upstream `_create_xde`), colors, and length unit.
pub fn create_xde(
    to_export: &Shape,
    unit: Unit,
    auto_naming: bool,
) -> Result<UniquePtr<b123d_occt_sys::common::ffi::OcctXcafDoc>> {
    ensure_non_empty(to_export)?;
    let scale_m = unit_scale_meters(unit)?;
    let mut doc = xcaf_ffi::xcaf_doc_create(scale_m, auto_naming).map_err(B123dError::occt)?;

    let nodes = flatten_shape_tree(to_export);

    // Pre-pass for upstream auto_naming semantics: unlabeled descendants inherit
    // the label of their nearest labeled ancestor, and both the shared ancestor
    // and every inheriting descendant get a unique `-0`, `-1`, ... suffix.
    let mut name_source: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut shared_ancestors: HashSet<usize> = HashSet::new();
    if auto_naming {
        for (i, node) in nodes.iter().enumerate() {
            let above = node.parent_idx.and_then(|p| name_source[p]);
            if !node.shape.label.is_empty() {
                name_source[i] = Some(i);
            } else {
                name_source[i] = above;
                if let Some(src_idx) = above {
                    shared_ancestors.insert(src_idx);
                }
            }
        }
    }

    let mut label_map: HashMap<usize, String> = HashMap::with_capacity(nodes.len());
    let mut effective_names: Vec<String> = vec![String::new(); nodes.len()];
    let mut effective_colors: Vec<Option<Color>> = vec![None; nodes.len()];
    let mut numbered: HashMap<String, usize> = HashMap::new();

    for (i, node) in nodes.iter().enumerate() {
        if node.shape.is_null() || node.shape.is_empty() {
            continue;
        }

        let entry = match node.parent_idx {
            None => {
                let pinned = doc
                    .as_mut()
                    .ok_or_else(|| B123dError::occt("null XCAF document"))?;
                xcaf_ffi::xcaf_doc_add_shape(pinned, node.shape.as_occt(), false)
                    .map_err(B123dError::occt)?
            }
            Some(parent_idx) => {
                let Some(parent_entry) = label_map.get(&parent_idx) else {
                    continue;
                };
                let pinned = doc
                    .as_mut()
                    .ok_or_else(|| B123dError::occt("null XCAF document"))?;
                xcaf_ffi::xcaf_doc_add_component(pinned, parent_entry, node.shape.as_occt(), false)
                    .map_err(B123dError::occt)?
            }
        };

        if entry.is_empty() {
            continue;
        }

        let inherited = node
            .parent_idx
            .map(|p| effective_names[p].clone())
            .unwrap_or_default();
        effective_names[i] = if !node.shape.label.is_empty() {
            node.shape.label.clone()
        } else {
            inherited.clone()
        };

        let mut node_name = node.shape.label.clone();
        if auto_naming
            && (shared_ancestors.contains(&i) || (node_name.is_empty() && !inherited.is_empty()))
        {
            let base = &effective_names[i];
            if !base.is_empty() {
                let counter = numbered.entry(base.clone()).or_insert(0);
                node_name = format!("{base}-{counter}");
                *counter += 1;
            }
        }

        if !node_name.is_empty() {
            let pinned = doc
                .as_mut()
                .ok_or_else(|| B123dError::occt("null XCAF document"))?;
            xcaf_ffi::xcaf_doc_set_name(pinned, &entry, &node_name).map_err(B123dError::occt)?;
        }

        let inherited_color = node.parent_idx.and_then(|p| effective_colors[p]);
        let eff_color = node.shape.color.or(inherited_color);
        effective_colors[i] = eff_color;
        if let Some(color) = eff_color {
            let rgba = color.to_linear_rgba();
            let pinned = doc
                .as_mut()
                .ok_or_else(|| B123dError::occt("null XCAF document"))?;
            xcaf_ffi::xcaf_doc_set_color_rgba(pinned, &entry, &rgba, xcaf_color_type::GEN)
                .map_err(B123dError::occt)?;
            propagate_leaf_compound_color(&mut doc, &entry, node.shape, &rgba)?;
        }

        label_map.insert(i, entry);
    }

    let pinned = doc
        .as_mut()
        .ok_or_else(|| B123dError::occt("null XCAF document"))?;
    xcaf_ffi::xcaf_doc_update_assemblies(pinned).map_err(B123dError::occt)?;

    Ok(doc)
}

/// Convert an [`ExportNode`] hierarchy into a [`Shape`] tree carrying labels,
/// colors, materials, locations, and children (layers are preserved when using
/// [`create_xde_from_nodes`]).
fn export_node_to_shape(node: &ExportNode) -> Result<Shape> {
    let mut shape = match &node.shape {
        Some(s) => s.clone(),
        None => Shape::empty_compound(),
    };
    shape.label = node.label.clone();
    shape.color = node.color;
    shape.material = node.material.clone();
    if !shape.is_null() && !shape.is_empty() && node.location != Location::identity() {
        let _ = shape.locate(node.location);
    }
    shape.children = node
        .children
        .iter()
        .map(export_node_to_shape)
        .collect::<Result<Vec<_>>>()?;
    Ok(shape)
}

/// Build an OCCT XCAF document from a slice of [`ExportNode`] roots, including
/// optional CAD layer assignments.
pub fn create_xde_from_nodes(
    roots: &[ExportNode],
    unit: Unit,
    auto_naming: bool,
) -> Result<UniquePtr<b123d_occt_sys::common::ffi::OcctXcafDoc>> {
    if roots.is_empty() {
        return Err(B123dError::invalid_argument(
            "there is nothing to export: no ExportNode roots supplied",
        ));
    }
    let scale_m = unit_scale_meters(unit)?;
    let mut doc = xcaf_ffi::xcaf_doc_create(scale_m, auto_naming).map_err(B123dError::occt)?;

    fn insert_node(
        doc: &mut UniquePtr<b123d_occt_sys::common::ffi::OcctXcafDoc>,
        node: &ExportNode,
        parent_entry: Option<&str>,
        inherited_color: Option<Color>,
    ) -> Result<()> {
        let own_shape = match &node.shape {
            Some(s) if !s.is_null() && !s.is_empty() => {
                if node.location != s.location() {
                    s.located(node.location)?
                } else {
                    s.clone()
                }
            }
            _ => {
                if node.children.is_empty() {
                    return Ok(());
                }
                Shape::empty_compound()
            }
        };

        let make_assembly = !node.children.is_empty() && own_shape.is_empty();
        let entry = match parent_entry {
            None => {
                let pinned = doc
                    .as_mut()
                    .ok_or_else(|| B123dError::occt("null XCAF document"))?;
                xcaf_ffi::xcaf_doc_add_shape(pinned, own_shape.as_occt(), make_assembly)
                    .map_err(B123dError::occt)?
            }
            Some(pe) => {
                let pinned = doc
                    .as_mut()
                    .ok_or_else(|| B123dError::occt("null XCAF document"))?;
                xcaf_ffi::xcaf_doc_add_component(pinned, pe, own_shape.as_occt(), false)
                    .map_err(B123dError::occt)?
            }
        };

        if !node.label.is_empty() {
            let pinned = doc
                .as_mut()
                .ok_or_else(|| B123dError::occt("null XCAF document"))?;
            xcaf_ffi::xcaf_doc_set_name(pinned, &entry, &node.label).map_err(B123dError::occt)?;
        }
        let eff_color = node.color.or(inherited_color);
        if let Some(color) = eff_color {
            let rgba = color.to_linear_rgba();
            let pinned = doc
                .as_mut()
                .ok_or_else(|| B123dError::occt("null XCAF document"))?;
            xcaf_ffi::xcaf_doc_set_color_rgba(pinned, &entry, &rgba, xcaf_color_type::GEN)
                .map_err(B123dError::occt)?;
            if let Some(s) = &node.shape {
                propagate_leaf_compound_color(doc, &entry, s, &rgba)?;
            }
        }
        if let Some(layer) = &node.layer {
            if !layer.is_empty() {
                let pinned = doc
                    .as_mut()
                    .ok_or_else(|| B123dError::occt("null XCAF document"))?;
                xcaf_ffi::xcaf_doc_set_layer(pinned, &entry, layer).map_err(B123dError::occt)?;
            }
        }

        for child in &node.children {
            insert_node(doc, child, Some(&entry), eff_color)?;
        }
        Ok(())
    }

    for root in roots {
        insert_node(&mut doc, root, None, None)?;
    }

    let pinned = doc
        .as_mut()
        .ok_or_else(|| B123dError::occt("null XCAF document"))?;
    xcaf_ffi::xcaf_doc_update_assemblies(pinned).map_err(B123dError::occt)?;
    Ok(doc)
}

// ---------------------------------------------------------------------------
// STEP (AP203 / AP214 / AP242 via XCAF)
// ---------------------------------------------------------------------------

/// Export a [`Shape`] (or assembly tree) to a STEP file with colors, labels,
/// and unit metadata using OpenCASCADE `STEPCAFControl_Writer`.
pub fn export_step(
    shape: &Shape,
    path: impl AsRef<Path>,
    options: &StepExportOptions,
) -> Result<()> {
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let doc = create_xde(shape, options.unit, true)?;
    let ffi_opts = options.to_ffi(&shape.label)?;
    let path_str = path.to_str().ok_or_else(|| {
        B123dError::invalid_argument(format!("non-UTF-8 path: {}", path.display()))
    })?;
    xcaf_ffi::step_write_file(&doc, path_str, &ffi_opts).map_err(B123dError::occt)
}

/// Export a [`Shape`] (or assembly tree) to STEP bytes in memory.
pub fn export_step_bytes(shape: &Shape, options: &StepExportOptions) -> Result<Vec<u8>> {
    let doc = create_xde(shape, options.unit, true)?;
    let ffi_opts = options.to_ffi(&shape.label)?;
    xcaf_ffi::step_write_bytes(&doc, &ffi_opts).map_err(B123dError::occt)
}

/// Stream a STEP export into an arbitrary [`Write`] sink.
pub fn export_step_to_writer<W: Write>(
    shape: &Shape,
    mut writer: W,
    options: &StepExportOptions,
) -> Result<()> {
    let bytes = export_step_bytes(shape, options)?;
    writer.write_all(&bytes)?;
    Ok(())
}

/// Export an [`ExportNode`] assembly hierarchy to a STEP file (preserving layers).
pub fn export_step_nodes(
    roots: &[ExportNode],
    path: impl AsRef<Path>,
    options: &StepExportOptions,
) -> Result<()> {
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let doc = create_xde_from_nodes(roots, options.unit, true)?;
    let fallback = roots.first().map(|n| n.label.as_str()).unwrap_or("");
    let ffi_opts = options.to_ffi(fallback)?;
    let path_str = path.to_str().ok_or_else(|| {
        B123dError::invalid_argument(format!("non-UTF-8 path: {}", path.display()))
    })?;
    xcaf_ffi::step_write_file(&doc, path_str, &ffi_opts).map_err(B123dError::occt)
}

/// Export an [`ExportNode`] assembly hierarchy to STEP bytes in memory.
pub fn export_step_nodes_bytes(
    roots: &[ExportNode],
    options: &StepExportOptions,
) -> Result<Vec<u8>> {
    let doc = create_xde_from_nodes(roots, options.unit, true)?;
    let fallback = roots.first().map(|n| n.label.as_str()).unwrap_or("");
    let ffi_opts = options.to_ffi(fallback)?;
    xcaf_ffi::step_write_bytes(&doc, &ffi_opts).map_err(B123dError::occt)
}

// ---------------------------------------------------------------------------
// ASCII / Binary BREP (`BRepTools` / `BinTools`)
// ---------------------------------------------------------------------------

/// Export a [`Shape`] to an ASCII or binary OpenCASCADE BREP file.
pub fn export_brep(
    shape: &Shape,
    path: impl AsRef<Path>,
    options: &BrepFormatOptions,
) -> Result<()> {
    ensure_non_empty(shape)?;
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let version = options.resolved_version()?;
    let path_str = path.to_str().ok_or_else(|| {
        B123dError::invalid_argument(format!("non-UTF-8 path: {}", path.display()))
    })?;
    if options.binary {
        xcaf_ffi::bin_write_file(
            shape.as_occt(),
            path_str,
            options.triangulation,
            options.normals,
            version,
        )
        .map_err(B123dError::occt)
    } else {
        xcaf_ffi::brep_write_file(
            shape.as_occt(),
            path_str,
            options.triangulation,
            options.normals,
            version,
        )
        .map_err(B123dError::occt)
    }
}

/// Export a [`Shape`] to ASCII or binary BREP bytes in memory.
pub fn export_brep_bytes(shape: &Shape, options: &BrepFormatOptions) -> Result<Vec<u8>> {
    ensure_non_empty(shape)?;
    let version = options.resolved_version()?;
    if options.binary {
        xcaf_ffi::bin_write_bytes(
            shape.as_occt(),
            options.triangulation,
            options.normals,
            version,
        )
        .map_err(B123dError::occt)
    } else {
        xcaf_ffi::brep_write_bytes(
            shape.as_occt(),
            options.triangulation,
            options.normals,
            version,
        )
        .map_err(B123dError::occt)
    }
}

/// Stream a BREP export into an arbitrary [`Write`] sink.
pub fn export_brep_to_writer<W: Write>(
    shape: &Shape,
    mut writer: W,
    options: &BrepFormatOptions,
) -> Result<()> {
    let bytes = export_brep_bytes(shape, options)?;
    writer.write_all(&bytes)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// IGES (`IGESControl_Writer`)
// ---------------------------------------------------------------------------

/// Export a [`Shape`] to an IGES file with the requested length unit and B-Rep mode.
pub fn export_iges(
    shape: &Shape,
    path: impl AsRef<Path>,
    options: &IgesExportOptions,
) -> Result<()> {
    ensure_non_empty(shape)?;
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let unit = unit_to_occt_str(options.unit)?;
    let path_str = path.to_str().ok_or_else(|| {
        B123dError::invalid_argument(format!("non-UTF-8 path: {}", path.display()))
    })?;
    xcaf_ffi::iges_write_file(shape.as_occt(), path_str, unit, options.brep_mode)
        .map_err(B123dError::occt)
}

/// Export a [`Shape`] to IGES bytes in memory.
pub fn export_iges_bytes(shape: &Shape, options: &IgesExportOptions) -> Result<Vec<u8>> {
    ensure_non_empty(shape)?;
    let unit = unit_to_occt_str(options.unit)?;
    xcaf_ffi::iges_write_bytes(shape.as_occt(), unit, options.brep_mode).map_err(B123dError::occt)
}

// ---------------------------------------------------------------------------
// STL (`StlAPI_Writer`)
// ---------------------------------------------------------------------------

/// Export a [`Shape`] to a binary or ASCII STL file after incremental meshing.
pub fn export_stl(shape: &Shape, path: impl AsRef<Path>, options: &StlExportOptions) -> Result<()> {
    ensure_non_empty(shape)?;
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let path_str = path.to_str().ok_or_else(|| {
        B123dError::invalid_argument(format!("non-UTF-8 path: {}", path.display()))
    })?;
    mesh_ffi::mesh_incremental(
        shape.as_occt(),
        options.linear_deflection,
        options.relative,
        options.angular_deflection,
        true,
    )
    .map_err(B123dError::occt)?;
    xcaf_ffi::stl_write_file(shape.as_occt(), path_str, options.format.is_ascii())
        .map_err(B123dError::occt)
}

/// Export a [`Shape`] to binary or ASCII STL bytes in memory.
pub fn export_stl_bytes(shape: &Shape, options: &StlExportOptions) -> Result<Vec<u8>> {
    ensure_non_empty(shape)?;
    mesh_ffi::mesh_incremental(
        shape.as_occt(),
        options.linear_deflection,
        options.relative,
        options.angular_deflection,
        true,
    )
    .map_err(B123dError::occt)?;
    xcaf_ffi::stl_write_bytes(shape.as_occt(), options.format.is_ascii()).map_err(B123dError::occt)
}

// ---------------------------------------------------------------------------
// Wavefront OBJ (with optional UV extraction & shelf atlas packing)
// ---------------------------------------------------------------------------

/// Per-face extracted triangulation buffers used by Wavefront OBJ export.
struct FaceMesh {
    vertices: Vec<[f64; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f64; 2]>,
    triangles: Vec<[u32; 3]>,
    phys_width: f64,
    phys_height: f64,
}

/// Estimate physical `(width, height)` extents for a face mesh from triangle
/// edge lengths relative to UV edge lengths (falling back to bounding size).
fn estimate_face_uv_scale(mesh: &FaceMesh) -> (f64, f64) {
    let mut sum_du = 0.0;
    let mut sum_dv = 0.0;
    let mut sum_3d_u = 0.0;
    let mut sum_3d_v = 0.0;

    for tri in &mesh.triangles {
        let pairs = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (ia, ib) in pairs {
            let (a, b) = (ia as usize, ib as usize);
            let va = mesh.vertices[a];
            let vb = mesh.vertices[b];
            let d3 = ((vb[0] - va[0]).powi(2) + (vb[1] - va[1]).powi(2) + (vb[2] - va[2]).powi(2))
                .sqrt();
            let ua = mesh.uvs[a];
            let ub = mesh.uvs[b];
            let du = (ub[0] - ua[0]).abs();
            let dv = (ub[1] - ua[1]).abs();
            if du > 1e-12 && du >= dv {
                sum_du += du;
                sum_3d_u += d3;
            } else if dv > 1e-12 {
                sum_dv += dv;
                sum_3d_v += d3;
            }
        }
    }

    let (umin, umax, vmin, vmax) = uv_bounds(&mesh.uvs);
    let du_span = (umax - umin).max(1e-9);
    let dv_span = (vmax - vmin).max(1e-9);

    let w = if sum_du > 1e-12 && sum_3d_u > 1e-12 {
        (sum_3d_u / sum_du) * du_span
    } else {
        du_span
    };
    let h = if sum_dv > 1e-12 && sum_3d_v > 1e-12 {
        (sum_3d_v / sum_dv) * dv_span
    } else {
        dv_span
    };
    (w.max(1e-6), h.max(1e-6))
}

fn uv_bounds(uvs: &[[f64; 2]]) -> (f64, f64, f64, f64) {
    let mut umin = f64::INFINITY;
    let mut umax = f64::NEG_INFINITY;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &[u, v] in uvs {
        umin = umin.min(u);
        umax = umax.max(u);
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    if !umin.is_finite() {
        return (0.0, 1.0, 0.0, 1.0);
    }
    (umin, umax, vmin, vmax)
}

/// Normalize each face's UVs independently to `[0, 1] x [0, 1]`.
fn normalize_face_uvs_in_place(faces: &mut [FaceMesh]) {
    for fm in faces {
        let (umin, umax, vmin, vmax) = uv_bounds(&fm.uvs);
        let du = umax - umin;
        let dv = vmax - vmin;
        for uv in &mut fm.uvs {
            uv[0] = if du > 1e-12 { (uv[0] - umin) / du } else { 0.0 };
            uv[1] = if dv > 1e-12 { (uv[1] - vmin) / dv } else { 0.0 };
        }
    }
}

/// Pack per-face UV islands into a single `[gutter, 1 - gutter]^2` atlas
/// using height-sorted shelf packing while preserving physical aspect ratios.
fn pack_uv_atlas(faces: &mut [FaceMesh], gutter: f64) {
    if faces.is_empty() {
        return;
    }
    let g = gutter.clamp(0.0, 0.45);
    let usable = (1.0 - 2.0 * g).max(1e-4);

    // Order islands tallest-first for compact shelves.
    let mut order: Vec<usize> = (0..faces.len()).collect();
    order.sort_by(|&a, &b| {
        faces[b]
            .phys_height
            .partial_cmp(&faces[a].phys_height)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let total_area: f64 = faces.iter().map(|f| f.phys_width * f.phys_height).sum();
    let max_w = faces.iter().map(|f| f.phys_width).fold(0.0f64, f64::max);
    let shelf_target_w = total_area.sqrt().max(max_w).max(1e-6);

    let mut placements: Vec<(f64, f64, f64, f64)> = vec![(0.0, 0.0, 1.0, 1.0); faces.len()];
    let mut cursor_x = 0.0;
    let mut cursor_y = 0.0;
    let mut row_h = 0.0;
    let mut atlas_w = 0.0f64;

    for &idx in &order {
        let w = faces[idx].phys_width;
        let h = faces[idx].phys_height;
        if cursor_x > 0.0 && cursor_x + w > shelf_target_w * 1.05 {
            cursor_x = 0.0;
            cursor_y += row_h;
            row_h = 0.0;
        }
        placements[idx] = (cursor_x, cursor_y, w, h);
        cursor_x += w;
        row_h = row_h.max(h);
        atlas_w = atlas_w.max(cursor_x);
    }
    let atlas_h = (cursor_y + row_h).max(1e-6);
    let atlas_dim = atlas_w.max(atlas_h).max(1e-6);

    // Remap each face's UVs into its packed tile with an inset gutter margin.
    for (idx, fm) in faces.iter_mut().enumerate() {
        let (px, py, pw, ph) = placements[idx];
        let tile_u0 = g + (px / atlas_dim) * usable;
        let tile_v0 = g + (py / atlas_dim) * usable;
        let tile_w = (pw / atlas_dim) * usable;
        let tile_h = (ph / atlas_dim) * usable;

        let inner_pad_u = if g > 0.0 {
            (g * 0.25).min(tile_w * 0.2)
        } else {
            0.0
        };
        let inner_pad_v = if g > 0.0 {
            (g * 0.25).min(tile_h * 0.2)
        } else {
            0.0
        };
        let span_u = (tile_w - 2.0 * inner_pad_u).max(1e-9);
        let span_v = (tile_h - 2.0 * inner_pad_v).max(1e-9);

        let (umin, umax, vmin, vmax) = uv_bounds(&fm.uvs);
        let du = umax - umin;
        let dv = vmax - vmin;

        for uv in &mut fm.uvs {
            let nu = if du > 1e-12 { (uv[0] - umin) / du } else { 0.0 };
            let nv = if dv > 1e-12 { (uv[1] - vmin) / dv } else { 0.0 };
            uv[0] = tile_u0 + inner_pad_u + nu * span_u;
            uv[1] = tile_v0 + inner_pad_v + nv * span_v;
        }
    }
}

/// Format a floating-point value cleanly matching Python's `{:.9g}` style.
fn fmt_g9(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    let abs = v.abs();
    if (1e-4..1e9).contains(&abs) {
        let s = format!("{v:.8}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    } else {
        format!("{v:.8e}")
    }
}

/// Export a [`Shape`] to Wavefront OBJ format, writing into `writer`.
pub fn export_obj_to_writer<W: Write>(
    shape: &Shape,
    mut writer: W,
    options: &ObjExportOptions,
) -> Result<()> {
    ensure_non_empty(shape)?;

    mesh_ffi::mesh_incremental(
        shape.as_occt(),
        options.linear_deflection,
        true,
        options.angular_deflection,
        true,
    )
    .map_err(B123dError::occt)?;

    let mut face_meshes: Vec<FaceMesh> = Vec::new();
    for face in shape.faces().iter() {
        let Ok(tri) = mesh_ffi::face_extract_triangulation(
            face.try_as_occt()?,
            true,
            true,
            options.include_uvs,
        ) else {
            continue;
        };
        let nb_nodes = tri.nodes.len() / 3;
        let nb_tris = tri.triangles.len() / 3;
        if nb_nodes == 0 || nb_tris == 0 {
            continue;
        }

        let mut vertices = Vec::with_capacity(nb_nodes);
        for i in 0..nb_nodes {
            vertices.push([tri.nodes[3 * i], tri.nodes[3 * i + 1], tri.nodes[3 * i + 2]]);
        }

        let mut normals = Vec::with_capacity(if options.include_uvs { nb_nodes } else { 0 });
        if options.include_uvs {
            if tri.has_normals && tri.normals.len() >= 3 * nb_nodes {
                for i in 0..nb_nodes {
                    normals.push([
                        tri.normals[3 * i],
                        tri.normals[3 * i + 1],
                        tri.normals[3 * i + 2],
                    ]);
                }
            } else {
                normals.resize(nb_nodes, [0.0, 0.0, 1.0]);
            }
        }

        let mut uvs = Vec::with_capacity(if options.include_uvs { nb_nodes } else { 0 });
        if options.include_uvs {
            if tri.has_uvs && tri.uvs.len() >= 2 * nb_nodes {
                for i in 0..nb_nodes {
                    uvs.push([tri.uvs[2 * i], tri.uvs[2 * i + 1]]);
                }
            } else {
                uvs.resize(nb_nodes, [0.0, 0.0]);
            }
        }

        let mut triangles = Vec::with_capacity(nb_tris);
        for i in 0..nb_tris {
            triangles.push([
                tri.triangles[3 * i],
                tri.triangles[3 * i + 1],
                tri.triangles[3 * i + 2],
            ]);
        }

        let mut fm = FaceMesh {
            vertices,
            normals,
            uvs,
            triangles,
            phys_width: 1.0,
            phys_height: 1.0,
        };
        if options.include_uvs && options.atlas_packing {
            let (w, h) = estimate_face_uv_scale(&fm);
            fm.phys_width = w;
            fm.phys_height = h;
        }
        face_meshes.push(fm);
    }

    if options.include_uvs {
        if options.atlas_packing {
            pack_uv_atlas(&mut face_meshes, options.atlas_gutter);
        } else {
            normalize_face_uvs_in_place(&mut face_meshes);
        }
    }

    writeln!(writer, "# Wavefront OBJ exported by build123d-rs")?;

    for fm in &face_meshes {
        for v in &fm.vertices {
            writeln!(
                writer,
                "v {} {} {}",
                fmt_g9(v[0]),
                fmt_g9(v[1]),
                fmt_g9(v[2])
            )?;
        }
    }

    if options.include_uvs {
        for fm in &face_meshes {
            for uv in &fm.uvs {
                writeln!(writer, "vt {} {}", fmt_g9(uv[0]), fmt_g9(uv[1]))?;
            }
        }
        for fm in &face_meshes {
            for n in &fm.normals {
                writeln!(
                    writer,
                    "vn {} {} {}",
                    fmt_g9(n[0] as f64),
                    fmt_g9(n[1] as f64),
                    fmt_g9(n[2] as f64)
                )?;
            }
        }
    }

    let mut base = 1usize;
    for fm in &face_meshes {
        if options.include_uvs {
            for t in &fm.triangles {
                let a = base + t[0] as usize;
                let b = base + t[1] as usize;
                let c = base + t[2] as usize;
                writeln!(writer, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")?;
            }
        } else {
            for t in &fm.triangles {
                let a = base + t[0] as usize;
                let b = base + t[1] as usize;
                let c = base + t[2] as usize;
                writeln!(writer, "f {a} {b} {c}")?;
            }
        }
        base += fm.vertices.len();
    }

    Ok(())
}

/// Export a [`Shape`] to Wavefront OBJ bytes in memory.
pub fn export_obj_bytes(shape: &Shape, options: &ObjExportOptions) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    export_obj_to_writer(shape, &mut buf, options)?;
    Ok(buf)
}

/// Export a [`Shape`] to a Wavefront OBJ file on disk.
pub fn export_obj(shape: &Shape, path: impl AsRef<Path>, options: &ObjExportOptions) -> Result<()> {
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let file = std::fs::File::create(path)?;
    export_obj_to_writer(shape, file, options)
}

// ---------------------------------------------------------------------------
// glTF 2.0 / GLB (`RWGltf_CafWriter` + `gltf-json` PBR material injection)
// ---------------------------------------------------------------------------

/// Build a glTF 2.0 [`gltf_json::Material`] from [`PbrProperties`] and record
/// any required extension names in `extensions_used`.
fn build_gltf_pbr_material(
    pbr: &PbrProperties,
    extensions_used: &mut Vec<String>,
) -> gltf_json::Material {
    let factor = pbr.gltf_base_color_factor();
    let alpha_mode = if pbr.opacity < 1.0 - 1e-6 {
        Checked::Valid(AlphaMode::Blend)
    } else {
        Checked::Valid(AlphaMode::Opaque)
    };

    let mut mat_ext = gltf_json::extensions::material::Material::default();
    let mut has_ext = false;

    if (pbr.ior - 1.5).abs() > 1e-4 {
        mat_ext.ior = Some(Ior {
            ior: IndexOfRefraction(pbr.ior as f32),
            extras: Default::default(),
        });
        push_unique(extensions_used, "KHR_materials_ior");
        has_ext = true;
    }

    let custom_spec_color = (pbr.specular_color[0] - 1.0).abs() > 1e-4
        || (pbr.specular_color[1] - 1.0).abs() > 1e-4
        || (pbr.specular_color[2] - 1.0).abs() > 1e-4;
    if (pbr.specular_intensity - 1.0).abs() > 1e-4 || custom_spec_color {
        let lin_spec = srgb_rgb_to_linear(pbr.specular_color);
        mat_ext.specular = Some(Specular {
            specular_factor: SpecularFactor(pbr.specular_intensity as f32),
            specular_color_factor: SpecularColorFactor([
                lin_spec[0] as f32,
                lin_spec[1] as f32,
                lin_spec[2] as f32,
            ]),
            ..Default::default()
        });
        push_unique(extensions_used, "KHR_materials_specular");
        has_ext = true;
    }

    gltf_json::Material {
        name: (!pbr.name.is_empty()).then(|| pbr.name.clone()),
        alpha_mode,
        double_sided: pbr.opacity < 1.0 - 1e-6,
        pbr_metallic_roughness: gltf_json::material::PbrMetallicRoughness {
            base_color_factor: PbrBaseColorFactor([
                factor[0] as f32,
                factor[1] as f32,
                factor[2] as f32,
                factor[3] as f32,
            ]),
            metallic_factor: StrengthFactor(pbr.metallic as f32),
            roughness_factor: StrengthFactor(pbr.roughness as f32),
            ..Default::default()
        },
        extensions: has_ext.then_some(mat_ext),
        ..Default::default()
    }
}

fn push_unique(list: &mut Vec<String>, item: &str) {
    if !list.iter().any(|existing| existing == item) {
        list.push(item.to_string());
    }
}

/// Apply [`PbrProperties`] overrides onto a glTF JSON document string,
/// returning the updated JSON string.
///
/// Replaces upstream Python `threejs_materials.inject_materials` with pure-Rust
/// `gltf-json` serialization supporting `pbrMetallicRoughness`, `alphaMode`,
/// `KHR_materials_ior`, and `KHR_materials_specular`.
pub fn inject_gltf_materials_json(
    gltf_json_str: &str,
    node_pbrs: &BTreeMap<usize, PbrProperties>,
) -> Result<String> {
    if node_pbrs.is_empty() {
        return Ok(gltf_json_str.to_string());
    }

    let mut root: Root = serde_json::from_str(gltf_json_str)
        .map_err(|e| B123dError::unsupported_format(format!("invalid glTF JSON: {e}")))?;

    // Collect mapping from node index -> mesh index before mutating `root.materials`.
    let node_meshes: Vec<Option<usize>> = root
        .nodes
        .iter()
        .map(|n| n.mesh.map(|idx| idx.value()))
        .collect();

    for (&node_idx, pbr) in node_pbrs {
        let Some(mesh_idx) = node_meshes.get(node_idx).copied().flatten() else {
            continue;
        };
        let Some(mesh) = root.meshes.get_mut(mesh_idx) else {
            continue;
        };

        let new_mat = build_gltf_pbr_material(pbr, &mut root.extensions_used);
        let mat_index = root.materials.len();
        root.materials.push(new_mat);

        for prim in &mut mesh.primitives {
            prim.material = Some(Index::new(mat_index as u32));
        }
    }

    serde_json::to_string(&root)
        .map_err(|e| B123dError::unsupported_format(format!("failed to serialize glTF JSON: {e}")))
}

/// Inject [`PbrProperties`] materials into an on-disk `.gltf` or `.glb` file.
pub fn inject_gltf_materials(
    path: impl AsRef<Path>,
    node_pbrs: &BTreeMap<usize, PbrProperties>,
) -> Result<()> {
    if node_pbrs.is_empty() {
        return Ok(());
    }
    let path = path.as_ref();
    let raw = std::fs::read(path)?;

    let is_glb =
        raw.len() >= 12 && u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) == GLB_MAGIC;
    if !is_glb {
        let text = std::str::from_utf8(&raw).map_err(|e| {
            B123dError::unsupported_format(format!("glTF file is not valid UTF-8: {e}"))
        })?;
        let updated = inject_gltf_materials_json(text, node_pbrs)?;
        std::fs::write(path, updated.as_bytes())?;
        return Ok(());
    }

    // Parse GLB container header + chunks.
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if raw.len() < 20 {
        return Err(B123dError::unsupported_format("truncated GLB container"));
    }
    let json_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let json_type = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
    if json_type != GLB_CHUNK_JSON || 20 + json_len > raw.len() {
        return Err(B123dError::unsupported_format(
            "invalid or truncated GLB JSON chunk",
        ));
    }

    let json_str = std::str::from_utf8(&raw[20..20 + json_len])
        .map_err(|e| B123dError::unsupported_format(format!("GLB JSON chunk not UTF-8: {e}")))?;
    let updated_json = inject_gltf_materials_json(json_str, node_pbrs)?;

    // Pad updated JSON chunk to 4-byte boundary with ASCII spaces (0x20).
    let mut json_bytes = updated_json.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    // Preserve any trailing chunks (typically the BIN chunk).
    let trailing = &raw[20 + json_len..];
    let total_len = 12 + 8 + json_bytes.len() + trailing.len();

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    if !trailing.is_empty() {
        out.extend_from_slice(trailing);
    }

    std::fs::write(path, &out)?;
    Ok(())
}

/// Export a [`Shape`] (or assembly tree) to glTF 2.0 (`.gltf` + `.bin`) or
/// binary GLB (`.glb`), rotating from OCCT +Z up to glTF +Y up and optionally
/// injecting full PBR materials from [`Shape::material`].
pub fn export_gltf(
    shape: &Shape,
    path: impl AsRef<Path>,
    options: &GltfExportOptions,
) -> Result<()> {
    ensure_non_empty(shape)?;
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let path_str = path.to_str().ok_or_else(|| {
        B123dError::invalid_argument(format!("non-UTF-8 path: {}", path.display()))
    })?;

    // Clone shallowly so we never mutate the caller's shape location.
    let mut rotated = shape.clone();
    let original_location = rotated.location();
    let z_up_to_y_up =
        Location::from_position_direction_angle((0.0, 0.0, 0.0), Axis::X.direction, -90.0)?;
    rotated.locate(z_up_to_y_up * original_location)?;

    // Tessellate every non-empty node in preorder.
    let flat = flatten_shape_tree(&rotated);
    for node in &flat {
        if !node.shape.is_null() && !node.shape.is_empty() {
            mesh_ffi::mesh_incremental(
                node.shape.as_occt(),
                options.linear_deflection,
                true,
                options.angular_deflection,
                options.parallel,
            )
            .map_err(B123dError::occt)?;
        }
    }

    let doc = create_xde(&rotated, options.unit, false)?;
    let ffi_opts = options.to_ffi();
    let write_res = xcaf_ffi::gltf_write_file(&doc, path_str, &ffi_opts).map_err(B123dError::occt);

    // Clean cached triangulations from the exported shape tree.
    mesh_ffi::mesh_clean_triangulation(rotated.as_occt(), false);
    write_res?;

    if options.inject_pbr_materials {
        let mut node_pbrs = BTreeMap::new();
        for (i, node) in flat.iter().enumerate() {
            if let Some(mat) = &node.shape.material {
                node_pbrs.insert(i, mat.pbr.clone());
            }
        }
        if !node_pbrs.is_empty() {
            inject_gltf_materials(path, &node_pbrs)?;
        }
    }

    Ok(())
}

/// Export an [`ExportNode`] assembly hierarchy to glTF 2.0 or GLB.
pub fn export_gltf_nodes(
    root: &ExportNode,
    path: impl AsRef<Path>,
    options: &GltfExportOptions,
) -> Result<()> {
    let shape = export_node_to_shape(root)?;
    export_gltf(&shape, path, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::PrecisionMode;
    use b123d_core::geometry::Pos;
    use b123d_core::materials;
    use b123d_topology::{Compound, Solid};
    use std::path::PathBuf;

    fn temp_path(name: &str) -> PathBuf {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("b123d_exporters3d_{pid}_{nanos}_{name}"))
    }

    fn make_box_shape(dx: f64, dy: f64, dz: f64) -> Shape {
        Solid::make_box(dx, dy, dz).unwrap().into()
    }

    #[test]
    fn step_export_solid_and_assembly_colors_labels_units() {
        let mut sphere: Shape = Solid::make_sphere(1.0, 360.0).unwrap().into();
        sphere.label = "sphere".to_string();

        let mut bx = make_box_shape(1.0, 1.0, 1.0)
            .located(Pos::new(-1.0, -2.0, -3.0))
            .unwrap();
        bx.color = Some(Color::from_rgb(0.0, 0.0, 1.0));
        bx.label = "box".to_string();

        let mut assy: Shape = Compound::from_children(vec![sphere, bx]).unwrap().into();
        assy.label = "assembly".to_string();
        assy.color = Some(Color::from_rgb(1.0, 0.0, 0.0));

        let opts = StepExportOptions::default()
            .with_schema(crate::options::StepSchema::Ap242Dis)
            .with_unit(Unit::In)
            .with_precision_mode(PrecisionMode::Average)
            .with_timestamp("2026-12-28T00:00:00");
        let bytes = export_step_bytes(&assy, &opts).unwrap();
        let step = String::from_utf8_lossy(&bytes);

        assert!(step.contains("ISO-10303-21"), "missing STEP header");
        assert!(step.contains("2026-12-28T00:00:00"), "missing timestamp");
        assert!(
            step.contains("PRODUCT('assembly',"),
            "missing assembly label"
        );
        assert!(step.contains("PRODUCT('sphere',"), "missing sphere label");
        assert!(step.contains("PRODUCT('box',"), "missing box label");
        assert!(
            step.contains("DRAUGHTING_PRE_DEFINED_COLOUR('red')"),
            "missing red color"
        );
        assert!(
            step.contains("DRAUGHTING_PRE_DEFINED_COLOUR('blue')"),
            "missing blue color"
        );
    }

    #[test]
    fn step_export_unicode_label_and_empty_rejection() {
        let mut bx = make_box_shape(1.0, 1.0, 1.0);
        bx.label = "测试浮筒".to_string();
        let bytes = export_step_bytes(&bx, &StepExportOptions::default()).unwrap();
        let utf8 = "测试浮筒".as_bytes();
        assert!(bytes.windows(utf8.len()).any(|w| w == utf8));

        let empty = Shape::empty_compound();
        assert!(export_step_bytes(&empty, &StepExportOptions::default()).is_err());
    }

    #[test]
    fn brep_ascii_and_binary_bytes_and_versions() {
        let bx = make_box_shape(2.0, 3.0, 4.0);
        let ascii = export_brep_bytes(&bx, &BrepFormatOptions::default()).unwrap();
        assert!(String::from_utf8_lossy(&ascii).contains("CASCADE Topology"));
        let imported = crate::importers::import_brep_bytes(&ascii, false).unwrap();
        assert!((imported.volume() - 24.0).abs() < 1e-6);

        let bin = export_brep_bytes(
            &bx,
            &BrepFormatOptions {
                binary: true,
                version: Some(4),
                triangulation: false,
                normals: false,
            },
        )
        .unwrap();
        assert!(!bin.is_empty());

        assert!(export_brep_bytes(
            &bx,
            &BrepFormatOptions {
                binary: false,
                version: Some(99),
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn iges_and_stl_exports() {
        let bx = make_box_shape(2.0, 2.0, 2.0);
        let iges = export_iges_bytes(&bx, &IgesExportOptions::default()).unwrap();
        assert!(!iges.is_empty());

        let stl_bin = export_stl_bytes(&bx, &StlExportOptions::default()).unwrap();
        // 80-byte header + 4-byte count + 12 triangles * 50 bytes = 684
        assert_eq!(stl_bin.len(), 84 + 12 * 50);

        let stl_ascii = export_stl_bytes(
            &bx,
            &StlExportOptions {
                format: crate::options::StlFormat::Ascii,
                ..Default::default()
            },
        )
        .unwrap();
        let text = String::from_utf8_lossy(&stl_ascii);
        assert!(text.contains("facet normal"));
        assert!(text.contains("endsolid"));

        // Missing parent directory must return an I/O error.
        let missing = Path::new("/nonexistent_dir_b123d_test/out.stl");
        assert!(export_stl(&bx, missing, &StlExportOptions::default()).is_err());
    }

    #[test]
    fn obj_export_with_and_without_uvs_and_gutter() {
        let bx = make_box_shape(10.0, 20.0, 30.0);

        let obj_uvs = export_obj_bytes(&bx, &ObjExportOptions::default()).unwrap();
        let s = String::from_utf8(obj_uvs).unwrap();
        let nv = s.lines().filter(|l| l.starts_with("v ")).count();
        let nvt = s.lines().filter(|l| l.starts_with("vt ")).count();
        let nvn = s.lines().filter(|l| l.starts_with("vn ")).count();
        let nf = s.lines().filter(|l| l.starts_with("f ")).count();
        assert_eq!(nv, nvt);
        assert_eq!(nv, nvn);
        assert!(nf >= 12);

        let obj_no_uvs = export_obj_bytes(
            &bx,
            &ObjExportOptions {
                include_uvs: false,
                ..Default::default()
            },
        )
        .unwrap();
        let s2 = String::from_utf8(obj_no_uvs).unwrap();
        assert_eq!(s2.lines().filter(|l| l.starts_with("vt ")).count(), 0);
        assert_eq!(s2.lines().filter(|l| l.starts_with("vn ")).count(), 0);
        assert!(s2
            .lines()
            .filter(|l| l.starts_with("f "))
            .all(|l| !l.contains('/')));

        let gutter = 0.05;
        let obj_gutter = export_obj_bytes(
            &bx,
            &ObjExportOptions {
                atlas_packing: true,
                atlas_gutter: gutter,
                ..Default::default()
            },
        )
        .unwrap();
        let s3 = String::from_utf8(obj_gutter).unwrap();
        for line in s3.lines().filter(|l| l.starts_with("vt ")) {
            let parts: Vec<f64> = line
                .split_whitespace()
                .skip(1)
                .map(|p| p.parse().unwrap())
                .collect();
            assert!(parts[0] >= gutter - 1e-6 && parts[0] <= 1.0 - gutter + 1e-6);
            assert!(parts[1] >= gutter - 1e-6 && parts[1] <= 1.0 - gutter + 1e-6);
        }
    }

    #[test]
    fn gltf_and_glb_export_with_pbr_injection() {
        let mut bx = make_box_shape(1.0, 2.0, 3.0);
        bx.label = "brass_box".to_string();
        let mut mat = materials::resolve("brass").unwrap();
        mat.pbr = mat
            .pbr
            .with_ior(1.65)
            .with_specular(0.8, [0.9, 0.85, 0.7])
            .with_opacity(0.75);
        bx.material = Some(mat);

        let gltf_path = temp_path("pbr.gltf");
        let bin_path = gltf_path.with_extension("bin");
        export_gltf(&bx, &gltf_path, &GltfExportOptions::default()).unwrap();

        let content = std::fs::read_to_string(&gltf_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert_eq!(parsed["nodes"][0]["name"], "brass_box");
        let mats = parsed["materials"].as_array().unwrap();
        assert!(!mats.is_empty());
        let pbr = &mats[0]["pbrMetallicRoughness"];
        assert!((pbr["metallicFactor"].as_f64().unwrap() - 1.0).abs() < 1e-5);
        assert!((pbr["baseColorFactor"][3].as_f64().unwrap() - 0.75).abs() < 1e-5);
        assert_eq!(mats[0]["alphaMode"], "BLEND");
        assert!(
            (mats[0]["extensions"]["KHR_materials_ior"]["ior"]
                .as_f64()
                .unwrap()
                - 1.65)
                .abs()
                < 1e-4
        );
        assert!(mats[0]["extensions"]["KHR_materials_specular"].is_object());

        let _ = std::fs::remove_file(&gltf_path);
        let _ = std::fs::remove_file(&bin_path);

        // Binary GLB roundtrip with PBR injection
        let glb_path = temp_path("pbr.glb");
        export_gltf(
            &bx,
            &glb_path,
            &GltfExportOptions {
                binary: true,
                ..Default::default()
            },
        )
        .unwrap();
        let raw = std::fs::read(&glb_path).unwrap();
        assert!(raw.len() > 20);
        assert_eq!(
            u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            GLB_MAGIC
        );
        let json_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        let json_str = std::str::from_utf8(&raw[20..20 + json_len]).unwrap();
        let bin_off = 20 + json_len;
        if raw.len() >= bin_off + 8 {
            assert_eq!(
                u32::from_le_bytes([
                    raw[bin_off + 4],
                    raw[bin_off + 5],
                    raw[bin_off + 6],
                    raw[bin_off + 7]
                ]),
                GLB_CHUNK_BIN
            );
        }
        let glb_json: serde_json::Value = serde_json::from_str(json_str).unwrap();
        assert!(glb_json["extensionsUsed"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "KHR_materials_ior"));
        let _ = std::fs::remove_file(&glb_path);
    }

    #[test]
    fn inject_gltf_materials_json_direct() {
        let minimal = r#"{
            "asset": { "version": "2.0" },
            "nodes": [{ "mesh": 0, "name": "lens" }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
        }"#;
        let mut map = BTreeMap::new();
        map.insert(
            0,
            PbrProperties::dielectric("glass", [0.9, 0.95, 1.0], 0.05, 0.25, 1.52),
        );
        let out = inject_gltf_materials_json(minimal, &map).unwrap();
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["materials"][0]["alphaMode"], "BLEND");
        assert!(
            (v["materials"][0]["extensions"]["KHR_materials_ior"]["ior"]
                .as_f64()
                .unwrap()
                - 1.52)
                .abs()
                < 1e-4
        );
        assert_eq!(v["meshes"][0]["primitives"][0]["material"], 0);
    }
}
