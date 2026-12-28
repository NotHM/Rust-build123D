//! Binary B-Rep persistence and metadata envelope serialization for `b123d-io`.
//!
//! Ports upstream `build123d/persistence.py` using OpenCASCADE's `BinTools`
//! binary B-Rep stream/file format alongside a versioned `serde_json` metadata
//! envelope that preserves `label`, `color`, `material`, `joints`,
//! `for_construction`, and assembly `children`.
//!
//! # Envelope Wire Format (`to_bytes` / `from_bytes`)
//!
//! ```text
//! [0..4]                       magic bytes b"B123"
//! [4..6]                       envelope format version (u16, little-endian; currently 1)
//! [6..10]                      metadata JSON byte length `meta_len` (u32, little-endian)
//! [10..10+meta_len]            UTF-8 JSON serialization of `ShapeMetadataEnvelope`
//! [10+meta_len..18+meta_len]   concatenated BinTools blob length `blob_len` (u64, little-endian)
//! [18+meta_len..end]           concatenated raw OCCT BinTools byte slices referenced by nodes
//! ```

use std::collections::BTreeMap;
use std::path::Path;

use b123d_core::geometry::{Color, Location, Vector};
use b123d_core::materials::FinishedMaterial;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::xcaf_io::ffi as xcaf_ffi;
use b123d_topology::types::{JointData, JointKind, Shape};
use nalgebra::{Quaternion, UnitQuaternion};
use serde::{Deserialize, Serialize};

use crate::options::BrepFormatOptions;

/// Magic header identifying a `b123d-rs` persistence envelope buffer.
pub const ENVELOPE_MAGIC: &[u8; 4] = b"B123";

/// Current wire version for [`to_bytes`] / [`from_bytes`] envelopes.
pub const ENVELOPE_VERSION: u16 = 1;

/// Byte length of a compact serialized [`Location`] (7 little-endian `f32` values).
pub const SERIALIZED_LOCATION_BYTES: usize = 28;

// ---------------------------------------------------------------------------
// Serializable metadata DTOs
// ---------------------------------------------------------------------------

/// `serde`-serializable mirror of [`JointKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PersistedJointKind {
    Rigid,
    Revolute,
    Linear,
    Cylindrical,
    Ball,
}

impl From<JointKind> for PersistedJointKind {
    fn from(kind: JointKind) -> Self {
        match kind {
            JointKind::Rigid => Self::Rigid,
            JointKind::Revolute => Self::Revolute,
            JointKind::Linear => Self::Linear,
            JointKind::Cylindrical => Self::Cylindrical,
            JointKind::Ball => Self::Ball,
        }
    }
}

impl From<PersistedJointKind> for JointKind {
    fn from(kind: PersistedJointKind) -> Self {
        match kind {
            PersistedJointKind::Rigid => Self::Rigid,
            PersistedJointKind::Revolute => Self::Revolute,
            PersistedJointKind::Linear => Self::Linear,
            PersistedJointKind::Cylindrical => Self::Cylindrical,
            PersistedJointKind::Ball => Self::Ball,
        }
    }
}

/// `serde`-serializable mirror of [`JointData`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedJoint {
    pub label: String,
    pub relative_location: Location,
    pub angle_range: Option<(f64, f64)>,
    pub linear_range: Option<(f64, f64)>,
    pub kind: PersistedJointKind,
    pub parent_key: Option<u64>,
}

impl From<&JointData> for PersistedJoint {
    fn from(joint: &JointData) -> Self {
        Self {
            label: joint.label.clone(),
            relative_location: joint.relative_location,
            angle_range: joint.angle_range,
            linear_range: joint.linear_range,
            kind: joint.kind.into(),
            parent_key: joint.parent_key,
        }
    }
}

impl From<PersistedJoint> for JointData {
    fn from(joint: PersistedJoint) -> Self {
        Self {
            label: joint.label,
            relative_location: joint.relative_location,
            angle_range: joint.angle_range,
            linear_range: joint.linear_range,
            kind: joint.kind.into(),
            parent_key: joint.parent_key,
        }
    }
}

/// Metadata associated with a single [`Shape`] (excluding its raw B-Rep bytes).
///
/// Joints are stored in a [`BTreeMap`] for deterministic JSON output.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShapeMetadata {
    pub label: String,
    pub color: Option<Color>,
    pub material: Option<FinishedMaterial>,
    pub joints: BTreeMap<String, PersistedJoint>,
    pub for_construction: bool,
}

impl ShapeMetadata {
    /// Extract metadata fields from `shape`.
    pub fn from_shape(shape: &Shape) -> Self {
        let joints = shape
            .joints
            .iter()
            .map(|(k, v)| (k.clone(), PersistedJoint::from(v)))
            .collect();
        Self {
            label: shape.label.clone(),
            color: shape.color,
            material: shape.material.clone(),
            joints,
            for_construction: shape.for_construction,
        }
    }

    /// Apply this metadata onto `shape` in place.
    pub fn apply_to(&self, shape: &mut Shape) {
        shape.label = self.label.clone();
        shape.color = self.color;
        shape.material = self.material.clone();
        shape.joints = self
            .joints
            .iter()
            .map(|(k, v)| (k.clone(), JointData::from(v.clone())))
            .collect();
        shape.for_construction = self.for_construction;
    }
}

/// Recursive envelope node indexing a shape's metadata and its slice within
/// the concatenated OCCT `BinTools` blob.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeMetadataEnvelope {
    pub metadata: ShapeMetadata,
    /// `true` when the node wraps a null `TopoDS_Shape` (no bytes in blob).
    pub is_null: bool,
    /// Byte offset into the concatenated `BinTools` blob.
    pub brep_offset: u64,
    /// Byte length of this node's `BinTools` payload inside the blob.
    pub brep_len: u64,
    /// Recursive child envelopes matching `Shape::children`.
    pub children: Vec<ShapeMetadataEnvelope>,
}

/// Extract standalone [`ShapeMetadata`] from `shape`.
pub fn extract_metadata(shape: &Shape) -> ShapeMetadata {
    ShapeMetadata::from_shape(shape)
}

/// Apply standalone [`ShapeMetadata`] onto `shape`.
pub fn apply_metadata(shape: &mut Shape, metadata: &ShapeMetadata) {
    metadata.apply_to(shape);
}

// ---------------------------------------------------------------------------
// Raw OCCT BinTools binary B-Rep serialization
// ---------------------------------------------------------------------------

fn resolve_binary_version(opts: &BrepFormatOptions) -> Result<i32> {
    BrepFormatOptions {
        binary: true,
        version: opts.version,
        triangulation: opts.triangulation,
        normals: opts.normals,
    }
    .resolved_version()
}

/// Serialize `shape` to an OCCT binary B-Rep (`BinTools`) file using default
/// format options (latest version, triangulations included, no normals).
pub fn save_brep_binary(shape: &Shape, path: impl AsRef<Path>) -> Result<()> {
    let opts = BrepFormatOptions {
        binary: true,
        ..Default::default()
    };
    save_brep_binary_with_options(shape, path, &opts)
}

/// Serialize `shape` to an OCCT binary B-Rep (`BinTools`) file with explicit
/// [`BrepFormatOptions`] (always written in binary format).
pub fn save_brep_binary_with_options(
    shape: &Shape,
    path: impl AsRef<Path>,
    opts: &BrepFormatOptions,
) -> Result<()> {
    let occt = shape.try_as_occt()?;
    let version = resolve_binary_version(opts)?;
    let path_str = path
        .as_ref()
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("binary BREP path must be valid UTF-8"))?;
    if path_str.is_empty() {
        return Err(B123dError::invalid_argument(
            "binary BREP path must not be empty",
        ));
    }
    xcaf_ffi::bin_write_file(occt, path_str, opts.triangulation, opts.normals, version)
        .map_err(B123dError::occt)
}

/// Load a [`Shape`] from an OCCT binary B-Rep (`BinTools`) file.
pub fn load_brep_binary(path: impl AsRef<Path>) -> Result<Shape> {
    let path_ref = path.as_ref();
    if !path_ref.exists() {
        return Err(B123dError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("binary BREP file not found: {}", path_ref.display()),
        )));
    }
    let path_str = path_ref
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("binary BREP path must be valid UTF-8"))?;
    let raw = xcaf_ffi::bin_read_file(path_str).map_err(B123dError::occt)?;
    Shape::from_raw_checked(raw)
}

/// Serialize an OCCT shape's raw geometry using `BinTools` (no metadata envelope).
///
/// Mirrors upstream `persistence.serialize_shape`.
pub fn serialize_shape(shape: &Shape) -> Result<Vec<u8>> {
    let opts = BrepFormatOptions {
        binary: true,
        ..Default::default()
    };
    serialize_shape_with_options(shape, &opts)
}

/// Serialize an OCCT shape's raw geometry using `BinTools` with explicit options.
pub fn serialize_shape_with_options(shape: &Shape, opts: &BrepFormatOptions) -> Result<Vec<u8>> {
    let occt = shape.try_as_occt()?;
    let version = resolve_binary_version(opts)?;
    xcaf_ffi::bin_write_bytes(occt, opts.triangulation, opts.normals, version)
        .map_err(B123dError::occt)
}

/// Deserialize raw OCCT `BinTools` bytes into a [`Shape`].
///
/// Mirrors upstream `persistence.deserialize_shape`.
pub fn deserialize_shape(bytes: &[u8]) -> Result<Shape> {
    if bytes.is_empty() {
        return Err(B123dError::invalid_argument(
            "binary BREP buffer must not be empty",
        ));
    }
    let raw = xcaf_ffi::bin_read_bytes(bytes).map_err(B123dError::occt)?;
    Shape::from_raw_checked(raw)
}

// ---------------------------------------------------------------------------
// Compact Location serialization (matches upstream persistence.py)
// ---------------------------------------------------------------------------

/// Pack a rigid [`Location`] into 28 bytes (7 little-endian `f32` values:
/// `tx, ty, tz, qx, qy, qz, qw`), matching upstream `serialize_location`.
pub fn serialize_location(location: &Location) -> [u8; SERIALIZED_LOCATION_BYTES] {
    let q = location.rotation.into_inner();
    let values: [f32; 7] = [
        location.position.x as f32,
        location.position.y as f32,
        location.position.z as f32,
        q.i as f32,
        q.j as f32,
        q.k as f32,
        q.w as f32,
    ];
    let mut out = [0u8; SERIALIZED_LOCATION_BYTES];
    for (slot, val) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        slot.copy_from_slice(&val.to_le_bytes());
    }
    out
}

/// Unpack a rigid [`Location`] from a 28-byte buffer produced by
/// [`serialize_location`], matching upstream `deserialize_location`.
pub fn deserialize_location(bytes: &[u8]) -> Result<Location> {
    if bytes.len() != SERIALIZED_LOCATION_BYTES {
        return Err(B123dError::invalid_argument(format!(
            "serialized location must be {SERIALIZED_LOCATION_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    let mut vals = [0.0f64; 7];
    for (dst, chunk) in vals.iter_mut().zip(bytes.as_chunks::<4>().0.iter()) {
        let v = f32::from_le_bytes(*chunk) as f64;
        if !v.is_finite() {
            return Err(B123dError::invalid_argument(
                "serialized location contains non-finite float value",
            ));
        }
        *dst = v;
    }

    let q_raw = Quaternion::new(vals[6], vals[3], vals[4], vals[5]);
    if q_raw.norm_squared() <= 1e-12 {
        return Err(B123dError::invalid_geometry(
            "serialized location quaternion has zero norm",
        ));
    }

    let rotation = UnitQuaternion::new_normalize(q_raw);
    let position = Vector {
        x: vals[0],
        y: vals[1],
        z: vals[2],
    };
    Ok(Location { position, rotation })
}

// ---------------------------------------------------------------------------
// Envelope serialization (BinTools B-Rep + serde metadata)
// ---------------------------------------------------------------------------

fn encode_node(
    shape: &Shape,
    opts: &BrepFormatOptions,
    blob: &mut Vec<u8>,
) -> Result<ShapeMetadataEnvelope> {
    let metadata = ShapeMetadata::from_shape(shape);
    let (is_null, brep_offset, brep_len) = if shape.is_null() {
        (true, 0, 0)
    } else {
        let raw = serialize_shape_with_options(shape, opts)?;
        let offset = u64::try_from(blob.len())
            .map_err(|_| B123dError::conversion("persistence blob size overflow"))?;
        let len = u64::try_from(raw.len())
            .map_err(|_| B123dError::conversion("persistence chunk size overflow"))?;
        blob.extend_from_slice(&raw);
        (false, offset, len)
    };

    let mut children = Vec::with_capacity(shape.children.len());
    for child in &shape.children {
        children.push(encode_node(child, opts, blob)?);
    }

    Ok(ShapeMetadataEnvelope {
        metadata,
        is_null,
        brep_offset,
        brep_len,
        children,
    })
}

fn decode_node(env: &ShapeMetadataEnvelope, blob: &[u8]) -> Result<Shape> {
    let mut shape = if env.is_null {
        if env.brep_len != 0 {
            return Err(B123dError::invalid_argument(
                "null shape envelope must have zero brep_len",
            ));
        }
        Shape::null()
    } else {
        let end = env
            .brep_offset
            .checked_add(env.brep_len)
            .ok_or_else(|| B123dError::invalid_argument("envelope brep range overflow"))?;
        let start_idx = usize::try_from(env.brep_offset)
            .map_err(|_| B123dError::invalid_argument("envelope brep_offset exceeds usize"))?;
        let end_idx = usize::try_from(end)
            .map_err(|_| B123dError::invalid_argument("envelope brep end exceeds usize"))?;
        let slice = blob
            .get(start_idx..end_idx)
            .ok_or_else(|| B123dError::invalid_argument("envelope brep slice is out of bounds"))?;
        deserialize_shape(slice)?
    };

    env.metadata.apply_to(&mut shape);
    let mut children = Vec::with_capacity(env.children.len());
    for child_env in &env.children {
        children.push(decode_node(child_env, blob)?);
    }
    shape.children = children;
    Ok(shape)
}

/// Serialize `shape` together with its full metadata envelope (`label`,
/// `color`, `material`, `joints`, `for_construction`, and recursive
/// `children`) into a self-contained binary buffer.
pub fn to_bytes(shape: &Shape) -> Result<Vec<u8>> {
    let opts = BrepFormatOptions {
        binary: true,
        ..Default::default()
    };
    to_bytes_with_options(shape, &opts)
}

/// Serialize `shape` and its metadata envelope using explicit binary B-Rep
/// format options.
pub fn to_bytes_with_options(shape: &Shape, opts: &BrepFormatOptions) -> Result<Vec<u8>> {
    let _ = resolve_binary_version(opts)?;
    let mut blob = Vec::new();
    let root_env = encode_node(shape, opts, &mut blob)?;
    let meta_json = serde_json::to_vec(&root_env)?;
    let meta_len = u32::try_from(meta_json.len())
        .map_err(|_| B123dError::conversion("metadata envelope exceeds u32::MAX bytes"))?;
    let blob_len = u64::try_from(blob.len())
        .map_err(|_| B123dError::conversion("binary B-Rep blob exceeds u64::MAX bytes"))?;

    let total_len = 4usize
        .saturating_add(2)
        .saturating_add(4)
        .saturating_add(meta_json.len())
        .saturating_add(8)
        .saturating_add(blob.len());
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(ENVELOPE_MAGIC);
    out.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
    out.extend_from_slice(&meta_len.to_le_bytes());
    out.extend_from_slice(&meta_json);
    out.extend_from_slice(&blob_len.to_le_bytes());
    out.extend_from_slice(&blob);
    Ok(out)
}

/// Deserialize a [`Shape`] and its metadata envelope from bytes produced by
/// [`to_bytes`] or [`to_bytes_with_options`].
pub fn from_bytes(bytes: &[u8]) -> Result<Shape> {
    if bytes.len() < 10 {
        return Err(B123dError::invalid_argument(
            "persistence envelope buffer is truncated",
        ));
    }
    if &bytes[0..4] != ENVELOPE_MAGIC {
        return Err(B123dError::unsupported_format(
            "invalid persistence envelope magic bytes (expected B123)",
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != ENVELOPE_VERSION {
        return Err(B123dError::unsupported_format(format!(
            "unsupported persistence envelope version {version} (expected {ENVELOPE_VERSION})"
        )));
    }
    let meta_len = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
    let meta_end = 10usize
        .checked_add(meta_len)
        .ok_or_else(|| B123dError::invalid_argument("metadata length overflow"))?;
    let blob_len_end = meta_end
        .checked_add(8)
        .ok_or_else(|| B123dError::invalid_argument("blob header offset overflow"))?;
    if bytes.len() < blob_len_end {
        return Err(B123dError::invalid_argument(
            "persistence envelope metadata or blob header is truncated",
        ));
    }

    let meta_slice = &bytes[10..meta_end];
    let root_env: ShapeMetadataEnvelope = serde_json::from_slice(meta_slice)?;

    let blob_len_bytes: [u8; 8] = bytes[meta_end..blob_len_end]
        .try_into()
        .expect("blob length header is 8 bytes");
    let blob_len_u64 = u64::from_le_bytes(blob_len_bytes);
    let blob_len = usize::try_from(blob_len_u64)
        .map_err(|_| B123dError::invalid_argument("blob length exceeds usize"))?;
    let blob_end = blob_len_end
        .checked_add(blob_len)
        .ok_or_else(|| B123dError::invalid_argument("blob range overflow"))?;
    if bytes.len() != blob_end {
        return Err(B123dError::invalid_argument(format!(
            "persistence envelope size mismatch: expected {blob_end} bytes, got {}",
            bytes.len()
        )));
    }

    let blob = &bytes[blob_len_end..blob_end];
    decode_node(&root_env, blob)
}

/// Write a [`Shape`] and its full metadata envelope to a file on disk.
pub fn save_with_metadata(shape: &Shape, path: impl AsRef<Path>) -> Result<()> {
    let encoded = to_bytes(shape)?;
    std::fs::write(path.as_ref(), encoded)?;
    Ok(())
}

/// Read a [`Shape`] and its full metadata envelope from a file on disk.
pub fn load_with_metadata(path: impl AsRef<Path>) -> Result<Shape> {
    let data = std::fs::read(path.as_ref())?;
    from_bytes(&data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::{Plane, RotationOrder};
    use b123d_core::materials::resolve;
    use b123d_topology::types::{Compound, Edge, Face, Solid, Wire};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_path(stem: &str, ext: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "b123d_persist_{}_{}_{}.{}",
            std::process::id(),
            stem,
            id,
            ext
        ))
    }

    #[test]
    fn raw_bintools_roundtrip_all_shape_kinds() {
        let edge = Edge::make_line((10.0, 5.0, 0.0), (10.0, 5.0, 2.0)).unwrap();
        let wire = Wire::make_circle(10.0, Plane::XY).unwrap();
        let face = Face::make_rect(10.0, 5.0, &Plane::XY).unwrap();
        let solid = Solid::make_box(10.0, 5.0, 2.0).unwrap();
        let compound = Compound::from_shapes([
            edge.as_ref().clone(),
            wire.as_ref().clone(),
            face.as_ref().clone(),
            solid.as_ref().clone(),
        ])
        .unwrap();

        let edge_rt = deserialize_shape(&serialize_shape(edge.as_ref()).unwrap()).unwrap();
        assert!((edge_rt.length() - edge.as_ref().length()).abs() < 1e-6);

        let wire_rt = deserialize_shape(&serialize_shape(wire.as_ref()).unwrap()).unwrap();
        assert_eq!(wire_rt.edges().len(), wire.edges().unwrap().len());

        let face_rt = deserialize_shape(&serialize_shape(face.as_ref()).unwrap()).unwrap();
        assert!((face_rt.area() - face.as_ref().area()).abs() < 1e-6);

        let solid_rt = deserialize_shape(&serialize_shape(solid.as_ref()).unwrap()).unwrap();
        assert!((solid_rt.volume() - solid.as_ref().volume()).abs() < 1e-6);

        let comp_rt = deserialize_shape(&serialize_shape(compound.as_ref()).unwrap()).unwrap();
        assert_eq!(comp_rt.solids().len(), compound.solids().len());
    }

    #[test]
    fn save_and_load_brep_binary_file_and_versions() {
        let solid = Solid::make_box(1.0, 2.0, 3.0).unwrap();
        for version in [None, Some(1), Some(2), Some(3), Some(4)] {
            let path = unique_temp_path("bin_ver", "bbrep");
            let opts = BrepFormatOptions {
                binary: true,
                version,
                triangulation: true,
                normals: false,
            };
            save_brep_binary_with_options(solid.as_ref(), &path, &opts).unwrap();
            let loaded = load_brep_binary(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            assert!((loaded.volume() - 6.0).abs() < 1e-5);
        }

        let default_path = unique_temp_path("bin_default", "bbrep");
        save_brep_binary(solid.as_ref(), &default_path).unwrap();
        let loaded = load_brep_binary(&default_path).unwrap();
        let _ = std::fs::remove_file(&default_path);
        assert!((loaded.volume() - 6.0).abs() < 1e-5);
    }

    #[test]
    fn serialize_and_deserialize_location_roundtrip() {
        let loc = Location::from_position_and_orientation(
            (10.0, 5.0, 0.0),
            (16.0, 1.0, 1.0),
            RotationOrder::default(),
        );
        let buf = serialize_location(&loc);
        assert_eq!(buf.len(), SERIALIZED_LOCATION_BYTES);
        let rt = deserialize_location(&buf).unwrap();
        assert!((rt.position.x - loc.position.x).abs() < 1e-5);
        assert!((rt.position.y - loc.position.y).abs() < 1e-5);
        assert!((rt.position.z - loc.position.z).abs() < 1e-5);
        assert!(rt.rotation.angle_to(&loc.rotation) < 1e-5);

        assert!(deserialize_location(&buf[..10]).is_err());
        assert!(deserialize_location(&[0u8; SERIALIZED_LOCATION_BYTES]).is_err());
    }

    #[test]
    fn envelope_roundtrip_preserves_metadata_joints_and_children() {
        let mut root = Solid::make_box(4.0, 5.0, 6.0).unwrap().into_shape();
        root.label = "housing".to_string();
        root.color = Some(Color::from_rgba(0.2, 0.4, 0.8, 0.9));
        root.material = Some(resolve("aluminum").unwrap());
        root.for_construction = true;
        root.joints.insert(
            "hinge".to_string(),
            JointData::revolute(
                "hinge",
                Location::from_position_and_orientation(
                    (2.0, 0.0, 3.0),
                    (0.0, 90.0, 0.0),
                    RotationOrder::default(),
                ),
                Some((-45.0, 90.0)),
            ),
        );
        root.joints.insert(
            "mount".to_string(),
            JointData::rigid("mount", Location::from_position((0.0, 5.0, 0.0))),
        );

        let mut child = Solid::make_box(1.0, 1.0, 1.0).unwrap().into_shape();
        child.label = "fastener".to_string();
        child.color = Some(Color::from_rgb(0.9, 0.1, 0.1));
        root.children.push(child);

        let encoded = to_bytes(&root).unwrap();
        assert_eq!(&encoded[0..4], ENVELOPE_MAGIC);
        let decoded = from_bytes(&encoded).unwrap();

        assert!((decoded.volume() - 120.0).abs() < 1e-5);
        assert_eq!(decoded.label, "housing");
        assert_eq!(decoded.color, root.color);
        assert_eq!(decoded.material, root.material);
        assert!(decoded.for_construction);
        assert_eq!(decoded.joints.len(), 2);
        assert_eq!(decoded.joints["hinge"].kind, JointKind::Revolute);
        assert_eq!(decoded.joints["hinge"].angle_range, Some((-45.0, 90.0)));
        assert_eq!(decoded.joints["mount"].kind, JointKind::Rigid);
        assert_eq!(decoded.children.len(), 1);
        assert_eq!(decoded.children[0].label, "fastener");
        assert_eq!(decoded.children[0].color, root.children[0].color);
        assert!((decoded.children[0].volume() - 1.0).abs() < 1e-5);

        let path = unique_temp_path("env", "b123");
        save_with_metadata(&root, &path).unwrap();
        let file_rt = load_with_metadata(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(file_rt.label, "housing");
        assert_eq!(file_rt.joints["hinge"].kind, JointKind::Revolute);
        assert_eq!(file_rt.children.len(), 1);
    }

    #[test]
    fn envelope_rejects_corrupt_buffers() {
        assert!(from_bytes(b"").is_err());
        assert!(from_bytes(b"NOPE0123456789").is_err());
        assert!(from_bytes(b"B123\x99\x00\x00\x00\x00\x00").is_err());

        let solid = Solid::make_box(1.0, 1.0, 1.0).unwrap();
        let mut valid = to_bytes(solid.as_ref()).unwrap();
        valid.push(0xFF);
        assert!(from_bytes(&valid).is_err());
        assert!(deserialize_shape(b"").is_err());
        assert!(deserialize_shape(b"not a brep").is_err());
    }
}
