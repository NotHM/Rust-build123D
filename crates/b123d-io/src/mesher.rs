//! Pure-Rust 3MF (OPC ZIP/XML) and STL (ASCII/binary) mesher integrated with
//! OpenCASCADE `BRepMesh` / `TriangulationData`.
//!
//! Ports upstream Python `build123d/mesher.py` without requiring `lib3mf`:
//!
//! - 3MF reading/writing uses `zip` (deflate OPC archive), `quick-xml`
//!   (streaming XML writer), and `roxmltree` (zero-copy XML parser).
//! - Preserves model units, metadata entries (`name_space`, `name`, `value`,
//!   `metadata_type`, `must_preserve`), mesh properties (`name`, `part_number`,
//!   `mesh_type`, `uuid`), and base-material display colors.
//! - Supports binary and ASCII STL reading/writing with automatic format
//!   detection.
//! - Integrates with OCCT `BRepMesh_IncrementalMesh`, `Poly_Triangulation`
//!   (`TriangulationData`), and `BRepBuilderAPI_Sewing` for shape <-> mesh
//!   conversion with boundary-safe coincident vertex merging.

use std::collections::HashMap;
use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{MeshType, ShapeType, Unit};
use b123d_core::geometry::{Color, Location};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::hlr_extrema::ffi::{self as mesh_ffi, TriangulationData};
use b123d_occt_sys::topo_ds;
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::{Shape, Shell, Solid};
use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, BytesText, Event};
use quick_xml::Writer;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::options::{
    mesh_type_from_3mf_str, mesh_type_to_3mf_str, unit_from_3mf_str, unit_to_3mf_str, StlFormat,
    ThreeMfMetadata, ThreeMfOptions,
};

const REL_3MF_MODEL_TYPE: &str = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel";
const XMLNS_3MF_CORE: &str = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02";
const XMLNS_3MF_PROD: &str = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06";
const XMLNS_B123D_META: &str = "urn:build123d:metadata:v1";

type ShapeMeshResult = (Vec<[f64; 3]>, Vec<[u32; 3]>, usize);

/// Pure-data triangle mesh object stored inside [`Mesher`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeshObject {
    /// Display/object name (`<object name="...">`).
    pub name: String,
    /// Optional part number (`<object partnumber="...">`).
    pub part_number: String,
    /// Optional production-extension UUID (`<object p:UUID="...">`).
    pub uuid: String,
    /// 3MF mesh role (`model`, `support`, `solidsupport`, `other`).
    pub mesh_type: MeshType,
    /// Optional uniform object color stored in a `<basematerials>` group.
    pub color: Option<Color>,
    /// 3D vertex positions `[x, y, z]`.
    pub vertices: Vec<[f64; 3]>,
    /// 0-based triangle vertex indices `[i0, i1, i2]`.
    pub triangles: Vec<[u32; 3]>,
}

impl MeshObject {
    /// Construct a new empty-metadata [`MeshObject`].
    pub fn new(name: impl Into<String>, vertices: Vec<[f64; 3]>, triangles: Vec<[u32; 3]>) -> Self {
        Self {
            name: name.into(),
            part_number: String::new(),
            uuid: String::new(),
            mesh_type: MeshType::Model,
            color: None,
            vertices,
            triangles,
        }
    }

    /// Number of vertices in this mesh.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Number of triangles in this mesh.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Check basic structural validity (finite coordinates, in-bounds indices,
    /// and no degenerate triangles with repeated vertex indices).
    pub fn is_valid(&self) -> bool {
        if self.vertices.len() < 3 || self.triangles.is_empty() {
            return false;
        }
        if self
            .vertices
            .iter()
            .any(|v| !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite())
        {
            return false;
        }
        let nv = self.vertices.len() as u32;
        self.triangles
            .iter()
            .all(|&[a, b, c]| a < nv && b < nv && c < nv && a != b && b != c && a != c)
    }

    /// Check whether every directed edge `(u, v)` appears once and its opposite
    /// `(v, u)` also appears once (closed, oriented 2-manifold).
    pub fn is_manifold_and_oriented(&self) -> bool {
        if !self.is_valid() {
            return false;
        }
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        for &[a, b, c] in &self.triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let count = directed.entry((u, v)).or_insert(0);
                *count += 1;
                if *count > 1 {
                    return false;
                }
            }
        }
        directed
            .keys()
            .all(|&(u, v)| directed.contains_key(&(v, u)))
    }
}

/// Summary properties for one mesh stored inside [`Mesher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshProperties {
    pub name: String,
    pub part_number: String,
    pub mesh_type: MeshType,
    pub uuid: String,
}

/// Tool for exporting and importing meshed 3D shapes stored in 3MF or STL files.
#[derive(Debug, Clone)]
pub struct Mesher {
    unit: Unit,
    meshes: Vec<MeshObject>,
    metadata: Vec<ThreeMfMetadata>,
    compression_level: Option<i64>,
}

impl Default for Mesher {
    fn default() -> Self {
        Self {
            unit: Unit::Mm,
            meshes: Vec::new(),
            metadata: Vec::new(),
            compression_level: None,
        }
    }
}

impl Mesher {
    /// Create a new [`Mesher`] configured with length unit `unit`.
    pub fn new(unit: Unit) -> Result<Self> {
        let _ = unit_to_3mf_str(unit)?;
        Ok(Self {
            unit,
            meshes: Vec::new(),
            metadata: Vec::new(),
            compression_level: None,
        })
    }

    /// Active model length unit.
    #[inline]
    pub fn model_unit(&self) -> Unit {
        self.unit
    }

    /// Number of meshes currently stored in this [`Mesher`].
    #[inline]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Borrow all stored [`MeshObject`]s.
    #[inline]
    pub fn meshes(&self) -> &[MeshObject] {
        &self.meshes
    }

    /// Triangle counts of each mesh in insertion order.
    pub fn triangle_counts(&self) -> Vec<usize> {
        self.meshes.iter().map(MeshObject::triangle_count).collect()
    }

    /// Vertex counts of each mesh in insertion order.
    pub fn vertex_counts(&self) -> Vec<usize> {
        self.meshes.iter().map(MeshObject::vertex_count).collect()
    }

    /// Set the ZIP deflate compression level (`0..=9`) used when writing 3MF archives.
    pub fn set_compression_level(&mut self, level: Option<i64>) {
        self.compression_level = level;
    }

    /// Append a metadata record to be written inside `<model>`.
    pub fn add_meta_data(
        &mut self,
        name_space: impl Into<String>,
        name: impl Into<String>,
        value: impl Into<String>,
        metadata_type: impl Into<String>,
        must_preserve: bool,
    ) {
        self.metadata.push(ThreeMfMetadata {
            name_space: name_space.into(),
            name: name.into(),
            value: value.into(),
            metadata_type: metadata_type.into(),
            must_preserve,
        });
    }

    /// Retrieve all metadata records attached to this model.
    #[inline]
    pub fn get_meta_data(&self) -> &[ThreeMfMetadata] {
        &self.metadata
    }

    /// Look up a metadata entry by `(name_space, name)`.
    pub fn get_meta_data_by_key(&self, name_space: &str, name: &str) -> Option<&ThreeMfMetadata> {
        self.metadata
            .iter()
            .find(|m| m.name_space == name_space && m.name == name)
    }

    /// Retrieve summary properties for every mesh in this model.
    pub fn get_mesh_properties(&self) -> Vec<MeshProperties> {
        self.meshes
            .iter()
            .map(|m| MeshProperties {
                name: m.name.clone(),
                part_number: m.part_number.clone(),
                mesh_type: m.mesh_type,
                uuid: m.uuid.clone(),
            })
            .collect()
    }

    /// Add a pre-built [`MeshObject`] directly after validating its indices.
    pub fn add_mesh(&mut self, mesh: MeshObject) -> Result<()> {
        if !mesh.is_valid() {
            return Err(B123dError::invalid_argument(
                "3mf mesh is invalid (degenerate, non-finite, or out-of-bounds indices)",
            ));
        }
        self.meshes.push(mesh);
        Ok(())
    }

    /// Add an OCCT [`TriangulationData`] buffer directly into this [`Mesher`].
    pub fn add_triangulation(
        &mut self,
        name: impl Into<String>,
        tri: &TriangulationData,
        options: &ThreeMfOptions,
        color: Option<Color>,
    ) -> Result<()> {
        let nb_nodes = tri.nodes.len() / 3;
        let nb_tris = tri.triangles.len() / 3;
        let mut vertices = Vec::with_capacity(nb_nodes);
        for i in 0..nb_nodes {
            vertices.push([tri.nodes[3 * i], tri.nodes[3 * i + 1], tri.nodes[3 * i + 2]]);
        }
        let mut triangles = Vec::with_capacity(nb_tris);
        for i in 0..nb_tris {
            triangles.push([
                tri.triangles[3 * i],
                tri.triangles[3 * i + 1],
                tri.triangles[3 * i + 2],
            ]);
        }
        let (merged_v, merged_t) = merge_coincident_vertices(&vertices, &triangles, TOLERANCE);
        let mesh = MeshObject {
            name: name.into(),
            part_number: options.part_number.clone().unwrap_or_default(),
            uuid: options.uuid.clone().unwrap_or_default(),
            mesh_type: options.mesh_type,
            color,
            vertices: merged_v,
            triangles: merged_t,
        };
        self.add_mesh(mesh)
    }

    /// Tessellate `shape` into merged `(vertices, triangles, skipped_faces)`.
    ///
    /// Nodes coinciding within [`TOLERANCE`] (including values straddling a
    /// rounding boundary) are merged via a 27-neighbor spatial hash grid so
    /// closed solids remain watertight and manifold.
    pub fn mesh_shape(
        shape: &Shape,
        linear_deflection: f64,
        angular_deflection: f64,
    ) -> Result<ShapeMeshResult> {
        if shape.is_null() || shape.is_empty() {
            return Err(B123dError::invalid_argument(
                "there is nothing to export: the shape is empty",
            ));
        }

        mesh_ffi::mesh_incremental(
            shape.as_occt(),
            linear_deflection,
            true,
            angular_deflection,
            true,
        )
        .map_err(B123dError::occt)?;

        let mut all_vertices: Vec<[f64; 3]> = Vec::new();
        let mut all_triangles: Vec<[u32; 3]> = Vec::new();
        let mut skipped = 0usize;

        for face in shape.faces().iter() {
            let Ok(tri) =
                mesh_ffi::face_extract_triangulation(face.try_as_occt()?, true, true, false)
            else {
                skipped += 1;
                continue;
            };
            let nb_nodes = tri.nodes.len() / 3;
            let nb_tris = tri.triangles.len() / 3;
            if nb_nodes == 0 || nb_tris == 0 {
                skipped += 1;
                continue;
            }
            let base = all_vertices.len() as u32;
            for i in 0..nb_nodes {
                all_vertices.push([tri.nodes[3 * i], tri.nodes[3 * i + 1], tri.nodes[3 * i + 2]]);
            }
            for i in 0..nb_tris {
                all_triangles.push([
                    base + tri.triangles[3 * i],
                    base + tri.triangles[3 * i + 1],
                    base + tri.triangles[3 * i + 2],
                ]);
            }
        }

        mesh_ffi::mesh_clean_triangulation(shape.as_occt(), false);

        if all_vertices.is_empty() || all_triangles.is_empty() {
            return Ok((Vec::new(), Vec::new(), skipped));
        }

        let (merged_v, merged_t) =
            merge_coincident_vertices(&all_vertices, &all_triangles, TOLERANCE);
        Ok((merged_v, merged_t, skipped))
    }

    /// Tessellate and append a [`Shape`] (or its assembly children) to this [`Mesher`].
    pub fn add_shape(&mut self, shape: &Shape, options: &ThreeMfOptions) -> Result<()> {
        if shape.is_null() || shape.is_empty() {
            return Err(B123dError::invalid_argument(
                "there is nothing to export: the shape is empty",
            ));
        }
        if let Some(level) = options.compression_level {
            self.compression_level = Some(level);
        }

        let mut work_items: Vec<(Shape, Location)> = Vec::new();
        if shape.shape_type() == ShapeType::Compound {
            if !shape.children.is_empty() {
                let parent_loc = shape.location();
                for child in &shape.children {
                    work_items.push((child.clone(), parent_loc));
                }
            } else if !shape.label.is_empty() || shape.color.is_some() {
                work_items.push((shape.clone(), Location::identity()));
            } else {
                let count = topo_ds::compound_nb_children(shape.as_occt());
                if count > 0 {
                    for i in 0..count {
                        let raw = topo_ds::compound_get_child(shape.as_occt(), i)
                            .map_err(B123dError::occt)?;
                        work_items.push((Shape::from_raw(raw), Location::identity()));
                    }
                } else {
                    work_items.push((shape.clone(), Location::identity()));
                }
            }
        } else {
            work_items.push((shape.clone(), Location::identity()));
        }

        for (item, placement) in work_items {
            if item.is_null() || item.is_empty() {
                continue;
            }
            let copied = item.deep_copy()?;
            let placed = if placement != Location::identity() {
                copied.moved(placement)?
            } else {
                copied
            };
            let (vertices, triangles, _skipped) = Self::mesh_shape(
                &placed,
                options.linear_deflection,
                options.angular_deflection,
            )?;
            if vertices.len() < 3 || triangles.is_empty() {
                continue;
            }
            let mesh = MeshObject {
                name: item.label.clone(),
                part_number: options.part_number.clone().unwrap_or_default(),
                uuid: options.uuid.clone().unwrap_or_default(),
                mesh_type: options.mesh_type,
                color: item.color,
                vertices,
                triangles,
            };
            self.add_mesh(mesh)?;
        }
        Ok(())
    }

    /// Tessellate and append multiple [`Shape`]s to this [`Mesher`].
    pub fn add_shapes(&mut self, shapes: &[Shape], options: &ThreeMfOptions) -> Result<()> {
        for shape in shapes {
            self.add_shape(shape, options)?;
        }
        Ok(())
    }

    /// Write the current model as a 3MF OPC ZIP archive into `writer`.
    pub fn write_3mf_to_writer<W: Write + Seek>(&self, writer: W) -> Result<()> {
        let model_xml = self.build_3mf_model_xml()?;
        let mut zip = ZipWriter::new(writer);
        let mut opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        if let Some(level) = self.compression_level {
            opts = opts.compression_level(Some(level.clamp(0, 9)));
        }

        zip.start_file("[Content_Types].xml", opts)
            .map_err(|e| B123dError::unsupported_format(format!("ZIP write error: {e}")))?;
        zip.write_all(CONTENT_TYPES_XML.as_bytes())?;

        zip.start_file("_rels/.rels", opts)
            .map_err(|e| B123dError::unsupported_format(format!("ZIP write error: {e}")))?;
        zip.write_all(RELS_XML.as_bytes())?;

        zip.start_file("3D/3dmodel.model", opts)
            .map_err(|e| B123dError::unsupported_format(format!("ZIP write error: {e}")))?;
        zip.write_all(&model_xml)?;

        zip.finish()
            .map_err(|e| B123dError::unsupported_format(format!("ZIP finalize error: {e}")))?;
        Ok(())
    }

    /// Write the current model to a 3MF archive in memory.
    pub fn write_3mf_bytes(&self) -> Result<Vec<u8>> {
        let mut cursor = Cursor::new(Vec::new());
        self.write_3mf_to_writer(&mut cursor)?;
        Ok(cursor.into_inner())
    }

    /// Write the current model as binary or ASCII STL bytes in memory.
    pub fn write_stl_bytes(&self, format: StlFormat) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        match format {
            StlFormat::Binary => write_stl_binary(&self.meshes, &mut buf)?,
            StlFormat::Ascii => write_stl_ascii(&self.meshes, &mut buf)?,
        }
        Ok(buf)
    }

    /// Write the current model into `writer` as `"3mf"` or `"stl"` (binary).
    pub fn write_stream<W: Write + Seek>(&self, mut writer: W, file_type: &str) -> Result<()> {
        match file_type.trim().to_ascii_lowercase().as_str() {
            "3mf" => self.write_3mf_to_writer(writer),
            "stl" => write_stl_binary(&self.meshes, &mut writer),
            other => Err(B123dError::unsupported_format(format!(
                "unknown mesh format `{other}` (expected \"3mf\" or \"stl\")"
            ))),
        }
    }

    /// Write the current model to disk, dispatching on `.3mf` or `.stl` extension.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "3mf" => {
                let file = std::fs::File::create(path)?;
                self.write_3mf_to_writer(file)
            }
            "stl" => {
                let file = std::fs::File::create(path)?;
                write_stl_binary(&self.meshes, file)
            }
            other => Err(B123dError::unsupported_format(format!(
                "unknown file format `.{other}` (expected .3mf or .stl)"
            ))),
        }
    }

    /// Parse a 3MF archive from `reader`, populating `unit`, `metadata`, and
    /// `meshes`, and converting each mesh into an OCCT [`Shape`].
    pub fn read_3mf_from_reader<R: Read + Seek>(&mut self, reader: R) -> Result<Vec<Shape>> {
        let mut archive = ZipArchive::new(reader)
            .map_err(|e| B123dError::unsupported_format(format!("invalid 3MF ZIP archive: {e}")))?;

        let model_path = find_3mf_model_path(&mut archive)?;
        let mut model_xml = String::new();
        {
            let mut file = archive.by_name(&model_path).map_err(|e| {
                B123dError::unsupported_format(format!(
                    "missing 3MF model part `{model_path}`: {e}"
                ))
            })?;
            file.read_to_string(&mut model_xml)?;
        }

        let (unit, metadata, meshes) = parse_3mf_model_xml(&model_xml)?;
        self.unit = unit;
        self.metadata = metadata;
        self.meshes = meshes;

        let mut shapes = Vec::with_capacity(self.meshes.len());
        for mesh in &self.meshes {
            shapes.push(mesh_to_shape(mesh)?);
        }
        Ok(shapes)
    }

    /// Parse a 3MF archive from raw bytes and return reconstructed OCCT [`Shape`]s.
    pub fn read_3mf_bytes(&mut self, data: &[u8]) -> Result<Vec<Shape>> {
        self.read_3mf_from_reader(Cursor::new(data))
    }

    /// Parse a binary or ASCII STL buffer, append it as a mesh, and return its [`Shape`].
    pub fn read_stl_bytes(&mut self, data: &[u8]) -> Result<Vec<Shape>> {
        let mesh = read_stl_bytes(data)?;
        let shape = mesh_to_shape(&mesh)?;
        self.meshes.push(mesh);
        Ok(vec![shape])
    }

    /// Read a `.3mf` or `.stl` file from disk, populating model state and returning shapes.
    pub fn read(&mut self, path: impl AsRef<Path>) -> Result<Vec<Shape>> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "3mf" => {
                let file = std::fs::File::open(path)?;
                self.read_3mf_from_reader(file)
            }
            "stl" => {
                let bytes = std::fs::read(path)?;
                self.read_stl_bytes(&bytes)
            }
            other => Err(B123dError::unsupported_format(format!(
                "unknown file format `.{other}` (expected .3mf or .stl)"
            ))),
        }
    }

    /// Build the `3D/3dmodel.model` XML payload using `quick-xml`.
    fn build_3mf_model_xml(&self) -> Result<Vec<u8>> {
        let unit_str = unit_to_3mf_str(self.unit)?;
        let mut writer = Writer::new_with_indent(Vec::new(), b' ', 2);

        writer
            .write_event(Event::Decl(BytesDecl::new("1.0", Some("UTF-8"), None)))
            .map_err(xml_err)?;

        let mut model_el = BytesStart::new("model");
        model_el.push_attribute(("unit", unit_str));
        model_el.push_attribute(("xml:lang", "en-US"));
        model_el.push_attribute(("xmlns", XMLNS_3MF_CORE));
        model_el.push_attribute(("xmlns:p", XMLNS_3MF_PROD));
        model_el.push_attribute(("xmlns:b123d", XMLNS_B123D_META));
        writer
            .write_event(Event::Start(model_el))
            .map_err(xml_err)?;

        // Metadata entries
        for md in &self.metadata {
            let mut el = BytesStart::new("metadata");
            let full_name = if md.name_space.is_empty() {
                md.name.clone()
            } else {
                format!("{}:{}", md.name_space, md.name)
            };
            el.push_attribute(("name", full_name.as_str()));
            if !md.metadata_type.is_empty() {
                el.push_attribute(("type", md.metadata_type.as_str()));
            }
            el.push_attribute(("preserve", if md.must_preserve { "1" } else { "0" }));
            writer.write_event(Event::Start(el)).map_err(xml_err)?;
            writer
                .write_event(Event::Text(BytesText::new(&md.value)))
                .map_err(xml_err)?;
            writer
                .write_event(Event::End(BytesEnd::new("metadata")))
                .map_err(xml_err)?;
        }

        // Resources
        writer
            .write_event(Event::Start(BytesStart::new("resources")))
            .map_err(xml_err)?;

        // Collect object colors into resource id=1 `<basematerials>`.
        let mut color_entries: Vec<(String, String)> = Vec::new();
        let mut mesh_color_idx: Vec<Option<usize>> = Vec::with_capacity(self.meshes.len());
        for mesh in &self.meshes {
            if let Some(color) = mesh.color {
                let hex = color_to_3mf_hex(color);
                let idx = color_entries.len();
                let cname = if mesh.name.is_empty() {
                    hex.clone()
                } else {
                    mesh.name.clone()
                };
                color_entries.push((cname, hex));
                mesh_color_idx.push(Some(idx));
            } else {
                mesh_color_idx.push(None);
            }
        }

        let has_base_materials = !color_entries.is_empty();
        if has_base_materials {
            let mut bm = BytesStart::new("basematerials");
            bm.push_attribute(("id", "1"));
            writer.write_event(Event::Start(bm)).map_err(xml_err)?;
            for (cname, hex) in &color_entries {
                let mut base = BytesStart::new("base");
                base.push_attribute(("name", cname.as_str()));
                base.push_attribute(("displaycolor", hex.as_str()));
                writer.write_event(Event::Empty(base)).map_err(xml_err)?;
            }
            writer
                .write_event(Event::End(BytesEnd::new("basematerials")))
                .map_err(xml_err)?;
        }

        let first_obj_id = if has_base_materials { 2usize } else { 1usize };
        let mut obj_ids = Vec::with_capacity(self.meshes.len());

        for (i, mesh) in self.meshes.iter().enumerate() {
            let obj_id = first_obj_id + i;
            obj_ids.push(obj_id);
            let id_s = obj_id.to_string();

            let mut obj_el = BytesStart::new("object");
            obj_el.push_attribute(("id", id_s.as_str()));
            obj_el.push_attribute(("type", mesh_type_to_3mf_str(mesh.mesh_type)));
            if !mesh.name.is_empty() {
                obj_el.push_attribute(("name", mesh.name.as_str()));
            }
            if !mesh.part_number.is_empty() {
                obj_el.push_attribute(("partnumber", mesh.part_number.as_str()));
            }
            if !mesh.uuid.is_empty() {
                obj_el.push_attribute(("p:UUID", mesh.uuid.as_str()));
            }
            if let Some(pidx) = mesh_color_idx[i] {
                let pidx_s = pidx.to_string();
                obj_el.push_attribute(("pid", "1"));
                obj_el.push_attribute(("pindex", pidx_s.as_str()));
            }
            writer.write_event(Event::Start(obj_el)).map_err(xml_err)?;

            writer
                .write_event(Event::Start(BytesStart::new("mesh")))
                .map_err(xml_err)?;

            writer
                .write_event(Event::Start(BytesStart::new("vertices")))
                .map_err(xml_err)?;
            for v in &mesh.vertices {
                let xs = format_coord(v[0]);
                let ys = format_coord(v[1]);
                let zs = format_coord(v[2]);
                let mut ve = BytesStart::new("vertex");
                ve.push_attribute(("x", xs.as_str()));
                ve.push_attribute(("y", ys.as_str()));
                ve.push_attribute(("z", zs.as_str()));
                writer.write_event(Event::Empty(ve)).map_err(xml_err)?;
            }
            writer
                .write_event(Event::End(BytesEnd::new("vertices")))
                .map_err(xml_err)?;

            writer
                .write_event(Event::Start(BytesStart::new("triangles")))
                .map_err(xml_err)?;
            for t in &mesh.triangles {
                let s1 = t[0].to_string();
                let s2 = t[1].to_string();
                let s3 = t[2].to_string();
                let mut te = BytesStart::new("triangle");
                te.push_attribute(("v1", s1.as_str()));
                te.push_attribute(("v2", s2.as_str()));
                te.push_attribute(("v3", s3.as_str()));
                writer.write_event(Event::Empty(te)).map_err(xml_err)?;
            }
            writer
                .write_event(Event::End(BytesEnd::new("triangles")))
                .map_err(xml_err)?;

            writer
                .write_event(Event::End(BytesEnd::new("mesh")))
                .map_err(xml_err)?;
            writer
                .write_event(Event::End(BytesEnd::new("object")))
                .map_err(xml_err)?;
        }

        writer
            .write_event(Event::End(BytesEnd::new("resources")))
            .map_err(xml_err)?;

        // Build items
        writer
            .write_event(Event::Start(BytesStart::new("build")))
            .map_err(xml_err)?;
        for obj_id in obj_ids {
            let id_s = obj_id.to_string();
            let mut item = BytesStart::new("item");
            item.push_attribute(("objectid", id_s.as_str()));
            writer.write_event(Event::Empty(item)).map_err(xml_err)?;
        }
        writer
            .write_event(Event::End(BytesEnd::new("build")))
            .map_err(xml_err)?;

        writer
            .write_event(Event::End(BytesEnd::new("model")))
            .map_err(xml_err)?;

        Ok(writer.into_inner())
    }
}

const CONTENT_TYPES_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"#;

const RELS_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"#;

fn xml_err<E: std::fmt::Display>(e: E) -> B123dError {
    B123dError::unsupported_format(format!("3MF XML write error: {e}"))
}

fn format_coord(v: f64) -> String {
    if v == 0.0 {
        "0".to_string()
    } else {
        let s = format!("{v:.9}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    }
}

fn color_to_3mf_hex(c: Color) -> String {
    let [r, g, b, a] = c.to_rgba_u8();
    if a == 255 {
        format!("#{r:02X}{g:02X}{b:02X}")
    } else {
        format!("#{r:02X}{g:02X}{b:02X}{a:02X}")
    }
}

fn parse_3mf_hex_color(s: &str) -> Option<Color> {
    let hex = s.trim().strip_prefix('#')?;
    match hex.len() {
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            Some(Color::from_rgb(
                r as f64 / 255.0,
                g as f64 / 255.0,
                b as f64 / 255.0,
            ))
        }
        8 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
            Some(Color::new(
                r as f64 / 255.0,
                g as f64 / 255.0,
                b as f64 / 255.0,
                a as f64 / 255.0,
            ))
        }
        _ => None,
    }
}

fn find_3mf_model_path<R: Read + Seek>(archive: &mut ZipArchive<R>) -> Result<String> {
    let mut rels_xml = String::new();
    if let Ok(mut rels) = archive.by_name("_rels/.rels") {
        rels.read_to_string(&mut rels_xml)?;
        if let Ok(doc) = roxmltree::Document::parse(&rels_xml) {
            for node in doc.descendants() {
                if node.tag_name().name() == "Relationship"
                    && node.attribute("Type") == Some(REL_3MF_MODEL_TYPE)
                {
                    if let Some(target) = node.attribute("Target") {
                        return Ok(target.trim_start_matches('/').to_string());
                    }
                }
            }
        }
    }
    Ok("3D/3dmodel.model".to_string())
}

fn parse_3mf_model_xml(xml: &str) -> Result<(Unit, Vec<ThreeMfMetadata>, Vec<MeshObject>)> {
    let doc = roxmltree::Document::parse(xml)
        .map_err(|e| B123dError::unsupported_format(format!("invalid 3MF model XML: {e}")))?;

    let root = doc.root_element();
    let unit = root
        .attribute("unit")
        .map(unit_from_3mf_str)
        .transpose()?
        .unwrap_or(Unit::Mm);

    let mut metadata = Vec::new();
    let mut base_materials: HashMap<String, Vec<Color>> = HashMap::new();
    let mut meshes = Vec::new();

    for child in root.children().filter(|n| n.is_element()) {
        match child.tag_name().name() {
            "metadata" => {
                let raw_name = child.attribute("name").unwrap_or("");
                let (name_space, name) = match raw_name.split_once(':') {
                    Some((ns, key)) => (ns.to_string(), key.to_string()),
                    None => (String::new(), raw_name.to_string()),
                };
                let metadata_type = child.attribute("type").unwrap_or("").to_string();
                let preserve = matches!(child.attribute("preserve"), Some("1") | Some("true"));
                let value = child.text().unwrap_or("").to_string();
                metadata.push(ThreeMfMetadata {
                    name_space,
                    name,
                    value,
                    metadata_type,
                    must_preserve: preserve,
                });
            }
            "resources" => {
                for res in child.children().filter(|n| n.is_element()) {
                    match res.tag_name().name() {
                        "basematerials" => {
                            let Some(id) = res.attribute("id") else {
                                continue;
                            };
                            let mut colors = Vec::new();
                            for base in res.children().filter(|n| n.is_element()) {
                                if base.tag_name().name() == "base" {
                                    let col = base
                                        .attribute("displaycolor")
                                        .and_then(parse_3mf_hex_color)
                                        .unwrap_or_else(|| Color::from_rgb(0.8, 0.8, 0.8));
                                    colors.push(col);
                                }
                            }
                            base_materials.insert(id.to_string(), colors);
                        }
                        "object" => {
                            if let Some(mesh_node) = res
                                .children()
                                .find(|n| n.is_element() && n.tag_name().name() == "mesh")
                            {
                                let name = res.attribute("name").unwrap_or("").to_string();
                                let part_number =
                                    res.attribute("partnumber").unwrap_or("").to_string();
                                let uuid = res
                                    .attribute((XMLNS_3MF_PROD, "UUID"))
                                    .or_else(|| res.attribute("p:UUID"))
                                    .or_else(|| res.attribute("UUID"))
                                    .unwrap_or("")
                                    .to_string();
                                let mesh_type = res
                                    .attribute("type")
                                    .map(mesh_type_from_3mf_str)
                                    .unwrap_or(MeshType::Model);
                                let color = res.attribute("pid").and_then(|pid| {
                                    let pidx: usize = res.attribute("pindex")?.parse().unwrap_or(0);
                                    base_materials.get(pid)?.get(pidx).copied()
                                });

                                let mut vertices = Vec::new();
                                let mut triangles = Vec::new();
                                for section in mesh_node.children().filter(|n| n.is_element()) {
                                    match section.tag_name().name() {
                                        "vertices" => {
                                            for ve in section.children().filter(|n| n.is_element())
                                            {
                                                if ve.tag_name().name() == "vertex" {
                                                    let x = ve
                                                        .attribute("x")
                                                        .and_then(|v| v.parse().ok())
                                                        .ok_or_else(|| {
                                                            B123dError::unsupported_format(
                                                                "invalid 3MF vertex x",
                                                            )
                                                        })?;
                                                    let y = ve
                                                        .attribute("y")
                                                        .and_then(|v| v.parse().ok())
                                                        .ok_or_else(|| {
                                                            B123dError::unsupported_format(
                                                                "invalid 3MF vertex y",
                                                            )
                                                        })?;
                                                    let z = ve
                                                        .attribute("z")
                                                        .and_then(|v| v.parse().ok())
                                                        .ok_or_else(|| {
                                                            B123dError::unsupported_format(
                                                                "invalid 3MF vertex z",
                                                            )
                                                        })?;
                                                    vertices.push([x, y, z]);
                                                }
                                            }
                                        }
                                        "triangles" => {
                                            for te in section.children().filter(|n| n.is_element())
                                            {
                                                if te.tag_name().name() == "triangle" {
                                                    let v1 = te
                                                        .attribute("v1")
                                                        .and_then(|v| v.parse().ok())
                                                        .ok_or_else(|| {
                                                            B123dError::unsupported_format(
                                                                "invalid 3MF triangle v1",
                                                            )
                                                        })?;
                                                    let v2 = te
                                                        .attribute("v2")
                                                        .and_then(|v| v.parse().ok())
                                                        .ok_or_else(|| {
                                                            B123dError::unsupported_format(
                                                                "invalid 3MF triangle v2",
                                                            )
                                                        })?;
                                                    let v3 = te
                                                        .attribute("v3")
                                                        .and_then(|v| v.parse().ok())
                                                        .ok_or_else(|| {
                                                            B123dError::unsupported_format(
                                                                "invalid 3MF triangle v3",
                                                            )
                                                        })?;
                                                    triangles.push([v1, v2, v3]);
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }

                                meshes.push(MeshObject {
                                    name,
                                    part_number,
                                    uuid,
                                    mesh_type,
                                    color,
                                    vertices,
                                    triangles,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    Ok((unit, metadata, meshes))
}

// ---------------------------------------------------------------------------
// Boundary-safe vertex merging & OCCT Shape reconstruction
// ---------------------------------------------------------------------------

/// Merge coincident vertices within `tol` using a 27-neighbor spatial hash grid.
///
/// Checking all adjacent cells prevents floating-point rounding boundary splits
/// (e.g. `1.1640625` vs `1.1640625000000002` from upstream #1223) and drops
/// triangles collapsed by merging.
pub fn merge_coincident_vertices(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    tol: f64,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let cell_size = tol.max(1e-9);
    let tol_sq = cell_size * cell_size;

    let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
    let mut unique_verts: Vec<[f64; 3]> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(vertices.len());

    for &v in vertices {
        let cx = (v[0] / cell_size).floor() as i64;
        let cy = (v[1] / cell_size).floor() as i64;
        let cz = (v[2] / cell_size).floor() as i64;

        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &idx in bucket {
                            let u = unique_verts[idx as usize];
                            let d2 = (v[0] - u[0]).powi(2)
                                + (v[1] - u[1]).powi(2)
                                + (v[2] - u[2]).powi(2);
                            if d2 <= tol_sq {
                                found = Some(idx);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }

        let mapped = match found {
            Some(idx) => idx,
            None => {
                let idx = unique_verts.len() as u32;
                unique_verts.push(v);
                grid.entry((cx, cy, cz)).or_default().push(idx);
                idx
            }
        };
        remap.push(mapped);
    }

    let mut out_tris = Vec::with_capacity(triangles.len());
    for &[a, b, c] in triangles {
        let ra = remap[a as usize];
        let rb = remap[b as usize];
        let rc = remap[c as usize];
        if ra != rb && rb != rc && ra != rc {
            out_tris.push([ra, rb, rc]);
        }
    }

    (unique_verts, out_tris)
}

/// Convert a [`MeshObject`] into an OCCT [`Solid`] (if watertight manifold) or
/// [`Shell`] by building planar triangular faces and sewing them together.
pub fn mesh_to_shape(mesh: &MeshObject) -> Result<Shape> {
    let mut comp = topo_ds::shape_make_compound();
    let mut added_faces = 0usize;

    for &[i0, i1, i2] in &mesh.triangles {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.vertices.get(i0 as usize),
            mesh.vertices.get(i1 as usize),
            mesh.vertices.get(i2 as usize),
        ) else {
            continue;
        };

        // Skip collinear / zero-area degenerate triangles.
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area_2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if !area_2.is_finite() || area_2 <= 1e-12 {
            continue;
        }

        let pts = [
            p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2],
        ];
        let Ok(wire) = brep_builder::make_polygon(&pts, true) else {
            continue;
        };
        let Ok(face) = brep_builder::make_face_from_wire(&wire, true) else {
            continue;
        };
        let pinned = comp
            .as_mut()
            .ok_or_else(|| B123dError::occt("null compound during mesh sewing"))?;
        topo_ds::compound_add(pinned, &face).map_err(B123dError::occt)?;
        added_faces += 1;
    }

    if added_faces == 0 {
        return Err(B123dError::invalid_geometry(
            "mesh contains no non-degenerate triangles",
        ));
    }

    let sewed_raw = brep_builder::sew_shapes(&comp, 1e-5).map_err(B123dError::occt)?;
    let sewed = Shape::from_raw(sewed_raw);
    let shells = sewed.shells();

    let mut result_shape = if !shells.is_empty() {
        let mut shell_list: Vec<Shell> = shells.iter().cloned().collect();
        // Pick largest bounding-box shell as outer boundary.
        let mut outer_idx = 0usize;
        let mut max_box_vol = -1.0f64;
        for (i, sh) in shell_list.iter().enumerate() {
            if let Ok(bb) = sh.bounding_box(false, 0.0) {
                let sz = bb.size();
                let vol = sz.x * sz.y * sz.z;
                if vol > max_box_vol {
                    max_box_vol = vol;
                    outer_idx = i;
                }
            }
        }
        let outer = shell_list.remove(outer_idx);
        if shell_list.is_empty() {
            match Solid::make_solid_from_shell(&outer) {
                Ok(solid) if solid.is_manifold().unwrap_or(false) => solid.into(),
                _ => outer.into(),
            }
        } else {
            let mut all_shells = vec![outer.clone()];
            all_shells.extend(shell_list);
            match Solid::make_solid_from_shells(&all_shells) {
                Ok(solid) if solid.is_manifold().unwrap_or(false) => solid.into(),
                _ => outer.into(),
            }
        }
    } else {
        sewed
    };

    result_shape.label = mesh.name.clone();
    result_shape.color = mesh.color;
    Ok(result_shape)
}

// ---------------------------------------------------------------------------
// Pure-Rust STL ASCII & Binary Read/Write
// ---------------------------------------------------------------------------

fn triangle_normal_f32(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f32; 3] {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let nx = u[1] * v[2] - u[2] * v[1];
    let ny = u[2] * v[0] - u[0] * v[2];
    let nz = u[0] * v[1] - u[1] * v[0];
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-18 {
        [(nx / len) as f32, (ny / len) as f32, (nz / len) as f32]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Write one or more [`MeshObject`]s as a binary STL stream.
pub fn write_stl_binary<W: Write>(meshes: &[MeshObject], mut writer: W) -> Result<()> {
    let mut header = [0u8; 80];
    let tag = b"build123d-rs binary STL";
    header[..tag.len()].copy_from_slice(tag);
    writer.write_all(&header)?;

    let total_tris: u64 = meshes.iter().map(|m| m.triangles.len() as u64).sum();
    let count = u32::try_from(total_tris)
        .map_err(|_| B123dError::invalid_argument("STL triangle count exceeds u32::MAX"))?;
    writer.write_all(&count.to_le_bytes())?;

    for mesh in meshes {
        for &[i0, i1, i2] in &mesh.triangles {
            let a = mesh.vertices[i0 as usize];
            let b = mesh.vertices[i1 as usize];
            let c = mesh.vertices[i2 as usize];
            let n = triangle_normal_f32(a, b, c);
            for f in n {
                writer.write_all(&f.to_le_bytes())?;
            }
            for v in [a, b, c] {
                for coord in v {
                    writer.write_all(&(coord as f32).to_le_bytes())?;
                }
            }
            writer.write_all(&0u16.to_le_bytes())?;
        }
    }
    Ok(())
}

/// Write one or more [`MeshObject`]s as an ASCII STL stream.
pub fn write_stl_ascii<W: Write>(meshes: &[MeshObject], mut writer: W) -> Result<()> {
    let name = meshes
        .first()
        .map(|m| m.name.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("build123d");
    writeln!(writer, "solid {name}")?;
    for mesh in meshes {
        for &[i0, i1, i2] in &mesh.triangles {
            let a = mesh.vertices[i0 as usize];
            let b = mesh.vertices[i1 as usize];
            let c = mesh.vertices[i2 as usize];
            let n = triangle_normal_f32(a, b, c);
            writeln!(writer, "  facet normal {} {} {}", n[0], n[1], n[2])?;
            writeln!(writer, "    outer loop")?;
            for v in [a, b, c] {
                writeln!(writer, "      vertex {} {} {}", v[0], v[1], v[2])?;
            }
            writeln!(writer, "    endloop")?;
            writeln!(writer, "  endfacet")?;
        }
    }
    writeln!(writer, "endsolid {name}")?;
    Ok(())
}

/// Parse a binary or ASCII STL byte slice into a merged [`MeshObject`].
pub fn read_stl_bytes(data: &[u8]) -> Result<MeshObject> {
    if data.len() >= 84 {
        let count = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
        if let Some(expected) = count.checked_mul(50).and_then(|n| n.checked_add(84)) {
            if expected == data.len() {
                return read_stl_binary(data, count);
            }
        }
    }
    let text = std::str::from_utf8(data).map_err(|e| {
        B123dError::unsupported_format(format!("STL is neither binary nor UTF-8 ASCII: {e}"))
    })?;
    read_stl_ascii(text)
}

fn read_stl_binary(data: &[u8], count: usize) -> Result<MeshObject> {
    let mut raw_verts = Vec::with_capacity(count * 3);
    let mut raw_tris = Vec::with_capacity(count);
    for i in 0..count {
        let off = 84 + i * 50 + 12; // skip 12-byte normal
        let mut tri_idx = [0u32; 3];
        for (k, slot) in tri_idx.iter_mut().enumerate() {
            let voff = off + k * 12;
            let x = f32::from_le_bytes([data[voff], data[voff + 1], data[voff + 2], data[voff + 3]])
                as f64;
            let y = f32::from_le_bytes([
                data[voff + 4],
                data[voff + 5],
                data[voff + 6],
                data[voff + 7],
            ]) as f64;
            let z = f32::from_le_bytes([
                data[voff + 8],
                data[voff + 9],
                data[voff + 10],
                data[voff + 11],
            ]) as f64;
            *slot = raw_verts.len() as u32;
            raw_verts.push([x, y, z]);
        }
        raw_tris.push(tri_idx);
    }
    let (verts, tris) = merge_coincident_vertices(&raw_verts, &raw_tris, TOLERANCE);
    Ok(MeshObject::new("", verts, tris))
}

fn read_stl_ascii(text: &str) -> Result<MeshObject> {
    let mut name = String::new();
    let mut raw_verts = Vec::new();
    let mut raw_tris = Vec::new();
    let mut current_loop: Vec<u32> = Vec::with_capacity(3);

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("solid") {
            if name.is_empty() {
                name = rest.trim().to_string();
            }
        } else if let Some(rest) = trimmed.strip_prefix("vertex") {
            let mut parts = rest.split_whitespace();
            let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next()) else {
                return Err(B123dError::unsupported_format(format!(
                    "malformed ASCII STL vertex line: {trimmed:?}"
                )));
            };
            let x: f64 = xs
                .parse()
                .map_err(|_| B123dError::unsupported_format("invalid ASCII STL vertex x"))?;
            let y: f64 = ys
                .parse()
                .map_err(|_| B123dError::unsupported_format("invalid ASCII STL vertex y"))?;
            let z: f64 = zs
                .parse()
                .map_err(|_| B123dError::unsupported_format("invalid ASCII STL vertex z"))?;
            current_loop.push(raw_verts.len() as u32);
            raw_verts.push([x, y, z]);
        } else if trimmed.starts_with("endloop") && current_loop.len() >= 3 {
            raw_tris.push([current_loop[0], current_loop[1], current_loop[2]]);
            current_loop.clear();
        }
    }

    if raw_tris.is_empty() {
        return Err(B123dError::unsupported_format(
            "ASCII STL contains no triangles",
        ));
    }

    let (verts, tris) = merge_coincident_vertices(&raw_verts, &raw_tris, TOLERANCE);
    Ok(MeshObject::new(name, verts, tris))
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Pos;
    use b123d_topology::Compound;

    fn make_box(dx: f64, dy: f64, dz: f64) -> Shape {
        Solid::make_box(dx, dy, dz).unwrap().into()
    }

    #[test]
    fn threemf_units_metadata_colors_properties_roundtrip() {
        for unit in [Unit::Mc, Unit::Mm, Unit::Cm, Unit::M, Unit::In, Unit::Ft] {
            let mut exporter = Mesher::new(unit).unwrap();
            let mut bx = make_box(1.0, 1.0, 1.0);
            bx.label = "unit_box".to_string();
            bx.color = Some(Color::from_rgba(0.2, 0.4, 0.8, 0.5));
            let opts = ThreeMfOptions {
                unit,
                mesh_type: MeshType::SolidSupport,
                part_number: Some("PN-42".to_string()),
                uuid: Some("12345678-1234-1234-1234-123456789abc".to_string()),
                ..Default::default()
            };
            exporter.add_shape(&bx, &opts).unwrap();
            exporter.add_meta_data("build123d", "model.rs", "fn main() {}", "rust", true);

            assert_eq!(exporter.mesh_count(), 1);
            assert_eq!(exporter.vertex_counts(), vec![8]);
            assert_eq!(exporter.triangle_counts(), vec![12]);

            let bytes = exporter.write_3mf_bytes().unwrap();

            let mut importer = Mesher::default();
            let shapes = importer.read_3mf_bytes(&bytes).unwrap();
            assert_eq!(importer.model_unit(), unit);
            assert_eq!(shapes.len(), 1);
            assert_eq!(shapes[0].label, "unit_box");
            assert!(shapes[0]
                .color
                .unwrap()
                .approx_eq(&Color::from_rgba(0.2, 0.4, 0.8, 0.5), 0.01));

            let props = importer.get_mesh_properties();
            assert_eq!(props[0].name, "unit_box");
            assert_eq!(props[0].part_number, "PN-42");
            assert_eq!(props[0].mesh_type, MeshType::SolidSupport);
            assert_eq!(props[0].uuid, "12345678-1234-1234-1234-123456789abc");

            let md = importer
                .get_meta_data_by_key("build123d", "model.rs")
                .unwrap();
            assert_eq!(md.metadata_type, "rust");
            assert_eq!(md.value, "fn main() {}");
            assert!(md.must_preserve);
        }
    }

    #[test]
    fn threemf_multiple_colored_shapes_and_compounds() {
        let mut blue = make_box(1.0, 1.0, 1.0);
        blue.label = "blue".to_string();
        blue.color = Some(Color::from_rgb(0.0, 0.0, 1.0));

        let mut red: Shape = Solid::make_cone(1.0, 0.0, 2.0, 360.0).unwrap().into();
        red = red.located(Pos::new(3.0, 0.0, 0.0)).unwrap();
        red.label = "red".to_string();
        red.color = Some(Color::from_rgb(1.0, 0.0, 0.0));

        let assy: Shape = Compound::from_children(vec![blue, red]).unwrap().into();
        let mut exporter = Mesher::new(Unit::Mm).unwrap();
        exporter
            .add_shape(&assy, &ThreeMfOptions::default())
            .unwrap();
        assert_eq!(exporter.mesh_count(), 2);

        let bytes = exporter.write_3mf_bytes().unwrap();
        let mut importer = Mesher::default();
        let shapes = importer.read_3mf_bytes(&bytes).unwrap();
        assert_eq!(shapes.len(), 2);
        assert_eq!(shapes[0].label, "blue");
        assert_eq!(shapes[1].label, "red");
        assert!(shapes[0]
            .color
            .unwrap()
            .approx_eq(&Color::from_rgb(0.0, 0.0, 1.0), 1e-2));
        assert!(shapes[1]
            .color
            .unwrap()
            .approx_eq(&Color::from_rgb(1.0, 0.0, 0.0), 1e-2));
        assert!(shapes[0].volume() > 0.99);
    }

    #[test]
    fn vertex_merging_across_rounding_boundary() {
        let x = 1.164_062_5f64;
        let step = 1.164_062_500_000_000_2f64;
        let verts = [
            [0.0, 0.0, 0.0],
            [x, 0.0, 0.0],
            [x, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [step, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [step, 1.0, 0.0],
        ];
        let tris = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let (mv, mt) = merge_coincident_vertices(&verts, &tris, TOLERANCE);
        assert_eq!(mv.len(), 6);
        assert_eq!(mt.len(), 4);
    }

    #[test]
    fn stl_binary_and_ascii_roundtrip() {
        let bx = make_box(2.0, 3.0, 4.0);
        let mut mesher = Mesher::new(Unit::Mm).unwrap();
        mesher.add_shape(&bx, &ThreeMfOptions::default()).unwrap();

        let bin_bytes = mesher.write_stl_bytes(StlFormat::Binary).unwrap();
        assert_eq!(bin_bytes.len(), 84 + 12 * 50);
        let mut imp_bin = Mesher::default();
        let shapes_bin = imp_bin.read_stl_bytes(&bin_bytes).unwrap();
        assert_eq!(shapes_bin.len(), 1);
        assert!((shapes_bin[0].volume() - 24.0).abs() < 1e-2);

        let ascii_bytes = mesher.write_stl_bytes(StlFormat::Ascii).unwrap();
        let text = String::from_utf8(ascii_bytes.clone()).unwrap();
        assert!(text.starts_with("solid "));
        assert!(text.contains("endsolid "));
        let mut imp_ascii = Mesher::default();
        let shapes_ascii = imp_ascii.read_stl_bytes(&ascii_bytes).unwrap();
        assert_eq!(shapes_ascii.len(), 1);
        assert!((shapes_ascii[0].volume() - 24.0).abs() < 1e-2);
    }

    #[test]
    fn triangulation_data_integration_and_invalid_inputs() {
        let bx = make_box(1.0, 1.0, 1.0);
        let tri = mesh_ffi::shape_extract_triangulation(bx.as_occt(), 1e-3, true, 0.1, true, false)
            .unwrap();
        let mut mesher = Mesher::new(Unit::Mm).unwrap();
        mesher
            .add_triangulation("tri_box", &tri, &ThreeMfOptions::default(), None)
            .unwrap();
        assert_eq!(mesher.mesh_count(), 1);
        assert_eq!(mesher.vertex_counts(), vec![8]);
        assert_eq!(mesher.triangle_counts(), vec![12]);
        assert!(mesher.meshes()[0].is_manifold_and_oriented());

        // Reject mass units & unknown formats
        assert!(Mesher::new(Unit::Kg).is_err());
        let mut buf = Cursor::new(Vec::new());
        assert!(mesher.write_stream(&mut buf, "obj").is_err());
        assert!(mesher.write("model.invalid").is_err());
        assert!(mesher.read("model.invalid").is_err());
    }
}
