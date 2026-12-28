//! Shared CAD I/O options, metadata containers, line-type tables, and
//! reader/writer traits for `b123d-io`.
//!
//! All Wave 4 format modules (STEP, IGES, BREP, STL, OBJ, glTF/GLB, 3MF, DXF,
//! SVG, and persistence) share the option structs, unit mappers, and scene
//! exchange types defined in this module.

use std::collections::HashMap;
use std::fmt;
use std::io::Write;
use std::path::Path;
use std::str::FromStr;

use b123d_core::enums::{Align, ApproxOption, MeshType, PrecisionMode, Unit};
use b123d_core::geometry::{Color, Location};
use b123d_core::materials::FinishedMaterial;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::topo_ds;
use b123d_occt_sys::xcaf_io::ffi::{GltfWriteOptions, StepReadOptions, StepWriteOptions};
use b123d_topology::{Compound, Shape};
use dxf::enums::AcadVersion;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Shared unit conversion helpers for CAD interchange formats
// ---------------------------------------------------------------------------

/// Convert a length [`Unit`] into its OpenCASCADE STEP/IGES unit symbol
/// (`"UM"`, `"MM"`, `"CM"`, `"M"`, `"IN"`, `"FT"`).
pub fn unit_to_occt_str(unit: Unit) -> Result<&'static str> {
    match unit {
        Unit::Mc => Ok("UM"),
        Unit::Mm => Ok("MM"),
        Unit::Cm => Ok("CM"),
        Unit::M => Ok("M"),
        Unit::In => Ok("IN"),
        Unit::Ft => Ok("FT"),
        Unit::G | Unit::Kg | Unit::Lb => Err(B123dError::invalid_argument(format!(
            "mass unit `{unit}` is not a valid CAD length unit"
        ))),
    }
}

/// Parse an OpenCASCADE length unit symbol (case-insensitive) into [`Unit`].
pub fn unit_from_occt_str(symbol: &str) -> Result<Unit> {
    match symbol.trim().to_ascii_uppercase().as_str() {
        "UM" | "MC" | "MICRON" | "MICROMETER" => Ok(Unit::Mc),
        "MM" | "MILLIMETER" => Ok(Unit::Mm),
        "CM" | "CENTIMETER" => Ok(Unit::Cm),
        "M" | "METER" => Ok(Unit::M),
        "IN" | "INCH" => Ok(Unit::In),
        "FT" | "FOOT" => Ok(Unit::Ft),
        other => Err(B123dError::invalid_argument(format!(
            "unknown CAD length unit: {other:?}"
        ))),
    }
}

/// Convert a length [`Unit`] into its 3MF XML `unit` attribute string.
pub fn unit_to_3mf_str(unit: Unit) -> Result<&'static str> {
    match unit {
        Unit::Mc => Ok("micron"),
        Unit::Mm => Ok("millimeter"),
        Unit::Cm => Ok("centimeter"),
        Unit::M => Ok("meter"),
        Unit::In => Ok("inch"),
        Unit::Ft => Ok("foot"),
        Unit::G | Unit::Kg | Unit::Lb => Err(B123dError::invalid_argument(format!(
            "mass unit `{unit}` is not supported in 3MF"
        ))),
    }
}

/// Parse a 3MF XML `unit` attribute string into a [`Unit`].
pub fn unit_from_3mf_str(s: &str) -> Result<Unit> {
    match s.trim().to_ascii_lowercase().as_str() {
        "micron" | "micrometer" => Ok(Unit::Mc),
        "millimeter" | "millimetre" => Ok(Unit::Mm),
        "centimeter" | "centimetre" => Ok(Unit::Cm),
        "meter" | "metre" => Ok(Unit::M),
        "inch" => Ok(Unit::In),
        "foot" => Ok(Unit::Ft),
        other => Err(B123dError::unsupported_format(format!(
            "unsupported 3MF unit: {other:?}"
        ))),
    }
}

/// Convert a [`MeshType`] into its 3MF XML `type` attribute string.
#[inline]
pub const fn mesh_type_to_3mf_str(mesh_type: MeshType) -> &'static str {
    match mesh_type {
        MeshType::Other => "other",
        MeshType::Model => "model",
        MeshType::Support => "support",
        MeshType::SolidSupport => "solidsupport",
    }
}

/// Parse a 3MF XML `type` attribute string into a [`MeshType`].
pub fn mesh_type_from_3mf_str(s: &str) -> MeshType {
    match s.trim().to_ascii_lowercase().as_str() {
        "model" => MeshType::Model,
        "support" => MeshType::Support,
        "solidsupport" => MeshType::SolidSupport,
        _ => MeshType::Other,
    }
}

// ---------------------------------------------------------------------------
// STEP / IGES / BREP options
// ---------------------------------------------------------------------------

/// STEP application protocol schema supported by OpenCASCADE `STEPCAFControl_Writer`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StepSchema {
    /// ISO 10303-203 (Configuration Controlled 3D Designs).
    Ap203,
    /// ISO 10303-214 Committee Draft (`AP214CD`).
    Ap214Cd,
    /// ISO 10303-214 International Standard (`AP214IS`, OCCT default).
    #[default]
    Ap214Is,
    /// ISO 10303-242 Draft International Standard (`AP242DIS`).
    Ap242Dis,
}

impl StepSchema {
    /// Return the exact OCCT `write.step.schema` identifier.
    #[inline]
    pub const fn as_occt_str(self) -> &'static str {
        match self {
            Self::Ap203 => "AP203",
            Self::Ap214Cd => "AP214CD",
            Self::Ap214Is => "AP214IS",
            Self::Ap242Dis => "AP242DIS",
        }
    }
}

impl fmt::Display for StepSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_occt_str())
    }
}

impl FromStr for StepSchema {
    type Err = B123dError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "AP203" => Ok(Self::Ap203),
            "AP214CD" => Ok(Self::Ap214Cd),
            "AP214" | "AP214IS" => Ok(Self::Ap214Is),
            "AP242" | "AP242DIS" => Ok(Self::Ap242Dis),
            other => Err(B123dError::unsupported_format(format!(
                "unsupported STEP schema: {other:?}"
            ))),
        }
    }
}

/// Configuration for STEP export (`export_step`), matching upstream
/// `exporters3d.export_step` and `b123d_occt_sys::xcaf_io::ffi::StepWriteOptions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepExportOptions {
    /// STEP application protocol schema (defaults to [`StepSchema::Ap214Is`]).
    pub schema: StepSchema,
    /// Length unit written to the XCAF document and STEP header (defaults to [`Unit::Mm`]).
    pub unit: Unit,
    /// Write parametric surface curves (`write.surfacecurve.mode`, defaults to `true`).
    pub write_pcurves: bool,
    /// Geometric precision mode (`write.precision.mode`, defaults to [`PrecisionMode::Average`]).
    pub precision_mode: PrecisionMode,
    /// Export XCAF color attributes (defaults to `true`).
    pub color_mode: bool,
    /// Export XCAF product/instance names (defaults to `true`).
    pub name_mode: bool,
    /// Export XCAF layer assignments (defaults to `true`).
    pub layer_mode: bool,
    /// Export validation/material properties (defaults to `true`).
    pub props_mode: bool,
    /// Optional `FILE_NAME` header name override; if `None`, uses root shape label.
    pub header_name: Option<String>,
    /// Optional ISO-8601 timestamp written into the STEP header.
    pub timestamp: Option<String>,
    /// Originating system identifier (defaults to `"build123d"`).
    pub originating_system: String,
}

impl Default for StepExportOptions {
    fn default() -> Self {
        Self {
            schema: StepSchema::Ap214Is,
            unit: Unit::Mm,
            write_pcurves: true,
            precision_mode: PrecisionMode::Average,
            color_mode: true,
            name_mode: true,
            layer_mode: true,
            props_mode: true,
            header_name: None,
            timestamp: None,
            originating_system: "build123d".to_string(),
        }
    }
}

impl StepExportOptions {
    /// Set the STEP schema.
    pub fn with_schema(mut self, schema: StepSchema) -> Self {
        self.schema = schema;
        self
    }

    /// Set the model length unit.
    pub fn with_unit(mut self, unit: Unit) -> Self {
        self.unit = unit;
        self
    }

    /// Toggle writing parametric curves (`write.surfacecurve.mode`).
    pub fn with_pcurves(mut self, write_pcurves: bool) -> Self {
        self.write_pcurves = write_pcurves;
        self
    }

    /// Set the geometric precision mode.
    pub fn with_precision_mode(mut self, precision_mode: PrecisionMode) -> Self {
        self.precision_mode = precision_mode;
        self
    }

    /// Set an explicit STEP header timestamp string (ISO-8601).
    pub fn with_timestamp(mut self, timestamp: impl Into<String>) -> Self {
        self.timestamp = Some(timestamp.into());
        self
    }

    /// Set an explicit STEP `FILE_NAME` header string.
    pub fn with_header_name(mut self, header_name: impl Into<String>) -> Self {
        self.header_name = Some(header_name.into());
        self
    }

    /// Convert to the `cxx` FFI [`StepWriteOptions`] structure.
    pub fn to_ffi(&self, fallback_header_name: &str) -> Result<StepWriteOptions> {
        let unit = unit_to_occt_str(self.unit)?;
        let header_name = self
            .header_name
            .as_deref()
            .unwrap_or(fallback_header_name)
            .to_string();
        Ok(StepWriteOptions {
            schema: self.schema.as_occt_str().to_string(),
            unit: unit.to_string(),
            write_pcurves: self.write_pcurves,
            precision_mode: self.precision_mode.to_occt_int(),
            color_mode: self.color_mode,
            name_mode: self.name_mode,
            layer_mode: self.layer_mode,
            props_mode: self.props_mode,
            header_name,
            header_timestamp: self.timestamp.clone().unwrap_or_default(),
            originating_system: self.originating_system.clone(),
        })
    }
}

/// Configuration for STEP import (`import_step`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepImportOptions {
    pub color_mode: bool,
    pub name_mode: bool,
    pub layer_mode: bool,
    pub props_mode: bool,
}

impl Default for StepImportOptions {
    fn default() -> Self {
        Self {
            color_mode: true,
            name_mode: true,
            layer_mode: true,
            props_mode: true,
        }
    }
}

impl StepImportOptions {
    /// Convert to the `cxx` FFI [`StepReadOptions`] structure.
    #[inline]
    pub const fn to_ffi(self) -> StepReadOptions {
        StepReadOptions {
            color_mode: self.color_mode,
            name_mode: self.name_mode,
            layer_mode: self.layer_mode,
            props_mode: self.props_mode,
        }
    }
}

/// Configuration for ASCII and binary OpenCASCADE BREP export (`export_brep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrepFormatOptions {
    /// Write binary BREP (`BinTools`) instead of ASCII text (`BRepTools`).
    pub binary: bool,
    /// Format version (`1..=3` for ASCII, `1..=4` for binary; `None` selects latest).
    pub version: Option<i32>,
    /// Include cached mesh triangulations (defaults to `true`).
    pub triangulation: bool,
    /// Include triangulation vertex normals (defaults to `false`).
    pub normals: bool,
}

impl Default for BrepFormatOptions {
    fn default() -> Self {
        Self {
            binary: false,
            version: None,
            triangulation: true,
            normals: false,
        }
    }
}

impl BrepFormatOptions {
    /// Resolve and validate the OCCT format version integer.
    pub fn resolved_version(self) -> Result<i32> {
        let max_ver = if self.binary { 4 } else { 3 };
        let ver = self.version.unwrap_or(max_ver);
        if !(1..=max_ver).contains(&ver) {
            let kind = if self.binary { "binary" } else { "text" };
            return Err(B123dError::unsupported_format(format!(
                "unsupported {kind} BREP version {ver} (supported: 1..={max_ver})"
            )));
        }
        Ok(ver)
    }
}

/// Configuration for IGES export (`export_iges`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IgesExportOptions {
    /// Length unit written into the IGES file (defaults to [`Unit::Mm`]).
    pub unit: Unit,
    /// Write manifold B-Rep entities when `true`, trimmed faces when `false`.
    pub brep_mode: bool,
}

impl Default for IgesExportOptions {
    fn default() -> Self {
        Self {
            unit: Unit::Mm,
            brep_mode: true,
        }
    }
}

// ---------------------------------------------------------------------------
// STL / OBJ / glTF / 3MF mesh options
// ---------------------------------------------------------------------------

/// Encoding format for STL mesh export.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StlFormat {
    /// Compact binary STL (default, matching upstream `ascii_format=False`).
    #[default]
    Binary,
    /// Human-readable ASCII STL.
    Ascii,
}

impl StlFormat {
    /// Returns `true` for [`Self::Ascii`], `false` for [`Self::Binary`].
    #[inline]
    pub const fn is_ascii(self) -> bool {
        matches!(self, Self::Ascii)
    }
}

/// Configuration for STL export (`export_stl`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StlExportOptions {
    /// Binary or ASCII STL encoding (defaults to [`StlFormat::Binary`]).
    pub format: StlFormat,
    /// Tessellation linear deflection (defaults to `1e-3`).
    pub linear_deflection: f64,
    /// Tessellation angular deflection in radians (defaults to `0.1`).
    pub angular_deflection: f64,
    /// Interpret `linear_deflection` relative to edge size (defaults to `true`).
    pub relative: bool,
}

impl Default for StlExportOptions {
    fn default() -> Self {
        Self {
            format: StlFormat::Binary,
            linear_deflection: 1e-3,
            angular_deflection: 0.1,
            relative: true,
        }
    }
}

/// Configuration for Wavefront OBJ export (`export_obj`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObjExportOptions {
    /// Tessellation linear deflection (defaults to `1e-3`).
    pub linear_deflection: f64,
    /// Tessellation angular deflection in radians (defaults to `0.1`).
    pub angular_deflection: f64,
    /// Include `vt` UV coordinates and `vn` normals (defaults to `true`).
    pub include_uvs: bool,
    /// Pack per-face UV islands into a unified texture atlas (defaults to `true`).
    pub atlas_packing: bool,
    /// Normalized gutter margin around each packed UV island (defaults to `0.0`).
    pub atlas_gutter: f64,
}

impl Default for ObjExportOptions {
    fn default() -> Self {
        Self {
            linear_deflection: 1e-3,
            angular_deflection: 0.1,
            include_uvs: true,
            atlas_packing: true,
            atlas_gutter: 0.0,
        }
    }
}

/// Configuration for glTF 2.0 / GLB export (`export_gltf`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GltfExportOptions {
    /// Model length unit (defaults to [`Unit::Mm`]).
    pub unit: Unit,
    /// Write binary `.glb` when `true`, JSON `.gltf` + `.bin` when `false`.
    pub binary: bool,
    /// Tessellation linear deflection (defaults to `1e-3`).
    pub linear_deflection: f64,
    /// Tessellation angular deflection in radians (defaults to `0.1`).
    pub angular_deflection: f64,
    /// Enable parallel OCCT export (`SetParallel`, defaults to `true`).
    pub parallel: bool,
    /// Force `TEXCOORD_0` UV export (`SetForcedUVExport`, defaults to `true`).
    pub forced_uv_export: bool,
    /// Merge faces within each part (`SetMergeFaces`, defaults to `false`).
    pub merge_faces: bool,
    /// Embed textures in `.glb` (`SetToEmbedTexturesInGlb`, defaults to `true`).
    pub embed_textures_in_glb: bool,
    /// Post-process glTF JSON to inject `FinishedMaterial` PBR properties
    /// (`pbrMetallicRoughness`, `KHR_materials_ior`, `KHR_materials_specular`).
    pub inject_pbr_materials: bool,
}

impl Default for GltfExportOptions {
    fn default() -> Self {
        Self {
            unit: Unit::Mm,
            binary: false,
            linear_deflection: 1e-3,
            angular_deflection: 0.1,
            parallel: true,
            forced_uv_export: true,
            merge_faces: false,
            embed_textures_in_glb: true,
            inject_pbr_materials: true,
        }
    }
}

impl GltfExportOptions {
    /// Convert to the `cxx` FFI [`GltfWriteOptions`] structure.
    #[inline]
    pub const fn to_ffi(self) -> GltfWriteOptions {
        GltfWriteOptions {
            binary: self.binary,
            parallel: self.parallel,
            forced_uv_export: self.forced_uv_export,
            merge_faces: self.merge_faces,
            embed_textures_in_glb: self.embed_textures_in_glb,
        }
    }
}

/// Single metadata entry stored inside a 3MF model (`<metadata>` element).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreeMfMetadata {
    /// Metadata namespace (e.g. `"build123d"` or `""` for core 3MF keys).
    pub name_space: String,
    /// Metadata key name (e.g. `"Title"`, `"Designer"`, `"Application"`).
    pub name: String,
    /// Metadata content string.
    pub value: String,
    /// Optional metadata type descriptor (e.g. `"xs:string"`, `"rust"`).
    pub metadata_type: String,
    /// Whether downstream tools must preserve this metadata entry.
    pub must_preserve: bool,
}

/// Configuration for 3MF export/meshing (`Mesher`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreeMfOptions {
    /// Model length unit written to `<model unit="...">` (defaults to [`Unit::Mm`]).
    pub unit: Unit,
    /// Linear tessellation deflection (defaults to `1e-3`).
    pub linear_deflection: f64,
    /// Angular tessellation deflection in radians (defaults to `0.1`).
    pub angular_deflection: f64,
    /// Default 3MF object mesh role (defaults to [`MeshType::Model`]).
    pub mesh_type: MeshType,
    /// Optional part number attribute on exported mesh objects.
    pub part_number: Option<String>,
    /// Optional production-extension UUID string (`p:UUID`).
    pub uuid: Option<String>,
    /// Optional ZIP deflate compression level (`0..=9`; `None` uses default).
    pub compression_level: Option<i64>,
}

impl Default for ThreeMfOptions {
    fn default() -> Self {
        Self {
            unit: Unit::Mm,
            linear_deflection: 1e-3,
            angular_deflection: 0.1,
            mesh_type: MeshType::Model,
            part_number: None,
            uuid: None,
            compression_level: None,
        }
    }
}

// ---------------------------------------------------------------------------
// 2D DXF & SVG options and shared line-type definitions
// ---------------------------------------------------------------------------

/// Supported AutoCAD DXF versions, matching upstream `ExportDXF` and `dxf::enums::AcadVersion`.
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum DxfVersion {
    /// AutoCAD R12 (`AC1009`).
    R12,
    /// AutoCAD R2000 (`AC1015`).
    R2000,
    /// AutoCAD R2004 (`AC1018`, first version supporting 24-bit true color).
    R2004,
    /// AutoCAD R2007 (`AC1021`).
    R2007,
    /// AutoCAD R2010 (`AC1024`).
    R2010,
    /// AutoCAD R2013 (`AC1027`, upstream `ExportDXF` default).
    #[default]
    R2013,
    /// AutoCAD R2018 (`AC1032`).
    R2018,
}

impl DxfVersion {
    /// AutoCAD version header code (`$ACADVER`).
    #[inline]
    pub const fn acad_code(self) -> &'static str {
        match self {
            Self::R12 => "AC1009",
            Self::R2000 => "AC1015",
            Self::R2004 => "AC1018",
            Self::R2007 => "AC1021",
            Self::R2010 => "AC1024",
            Self::R2013 => "AC1027",
            Self::R2018 => "AC1032",
        }
    }

    /// Returns `true` if this DXF version supports 24-bit true color (`>= R2004`).
    #[inline]
    pub const fn supports_true_color(self) -> bool {
        matches!(
            self,
            Self::R2004 | Self::R2007 | Self::R2010 | Self::R2013 | Self::R2018
        )
    }

    /// Convert to the `dxf` crate's [`AcadVersion`] enum.
    #[inline]
    pub const fn to_dxf_crate_version(self) -> AcadVersion {
        match self {
            Self::R12 => AcadVersion::R12,
            Self::R2000 => AcadVersion::R2000,
            Self::R2004 => AcadVersion::R2004,
            Self::R2007 => AcadVersion::R2007,
            Self::R2010 => AcadVersion::R2010,
            Self::R2013 => AcadVersion::R2013,
            Self::R2018 => AcadVersion::R2018,
        }
    }
}

impl fmt::Display for DxfVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.acad_code())
    }
}

impl FromStr for DxfVersion {
    type Err = B123dError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "R12" | "DXF12" | "AC1009" => Ok(Self::R12),
            "R2000" | "DXF2000" | "AC1015" => Ok(Self::R2000),
            "R2004" | "DXF2004" | "AC1018" => Ok(Self::R2004),
            "R2007" | "DXF2007" | "AC1021" => Ok(Self::R2007),
            "R2010" | "DXF2010" | "AC1024" => Ok(Self::R2010),
            "R2013" | "DXF2013" | "AC1027" => Ok(Self::R2013),
            "R2018" | "DXF2018" | "AC1032" => Ok(Self::R2018),
            other => Err(B123dError::unsupported_format(format!(
                "unsupported DXF version: {other:?}"
            ))),
        }
    }
}

/// Legacy AutoCAD Color Index (ACI) presets matching upstream `exporters.ColorIndex`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i16)]
pub enum ColorIndex {
    Red = 1,
    Yellow = 2,
    Green = 3,
    Cyan = 4,
    Blue = 5,
    Magenta = 6,
    #[default]
    Black = 7,
    Gray = 8,
    LightGray = 9,
}

impl ColorIndex {
    /// Convert this ACI preset to a normalized sRGB [`Color`].
    pub const fn to_color(self) -> Color {
        match self {
            Self::Red => Color {
                r: 1.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            },
            Self::Yellow => Color {
                r: 1.0,
                g: 1.0,
                b: 0.0,
                a: 1.0,
            },
            Self::Green => Color {
                r: 0.0,
                g: 1.0,
                b: 0.0,
                a: 1.0,
            },
            Self::Cyan => Color {
                r: 0.0,
                g: 1.0,
                b: 1.0,
                a: 1.0,
            },
            Self::Blue => Color {
                r: 0.0,
                g: 0.0,
                b: 1.0,
                a: 1.0,
            },
            Self::Magenta => Color {
                r: 1.0,
                g: 0.0,
                b: 1.0,
                a: 1.0,
            },
            Self::Black => Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            },
            Self::Gray => Color {
                r: 0.5,
                g: 0.5,
                b: 0.5,
                a: 1.0,
            },
            Self::LightGray => Color {
                r: 0.75,
                g: 0.75,
                b: 0.75,
                a: 1.0,
            },
        }
    }
}

/// Dash-pattern dot width in tenths of an inch, matching upstream `exporters.DotLength`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DotLength {
    /// Zero-length circular dot (`0.0`).
    TrueDot,
    /// Short segment compatible with Inkscape rendering (`0.01`, upstream default).
    #[default]
    InkscapeCompat,
    /// Elongated dot matching QCAD imperial rendering (`0.2`).
    QcadImperial,
    /// Custom dot length in tenths of an inch.
    Custom(f64),
}

impl DotLength {
    /// Return the numeric dot width in tenths of an inch.
    #[inline]
    pub const fn as_tenths_inch(self) -> f64 {
        match self {
            Self::TrueDot => 0.0,
            Self::InkscapeCompat => 0.01,
            Self::QcadImperial => 0.2,
            Self::Custom(v) => v,
        }
    }
}

/// Standard ANSI and ISO 128 drawing line types matching upstream `exporters.LineType`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LineType {
    #[default]
    Continuous,
    Border,
    Border2,
    BorderX2,
    Center,
    Center2,
    CenterX2,
    DashDot,
    DashDot2,
    DashDotX2,
    Dashed,
    Dashed2,
    DashedX2,
    Divide,
    Divide2,
    DivideX2,
    Dot,
    Dot2,
    DotX2,
    Hidden,
    Hidden2,
    HiddenX2,
    Phantom,
    Phantom2,
    PhantomX2,
    IsoDash,
    IsoDashSpace,
    IsoLongDashDot,
    IsoLongDashDoubleDot,
    IsoLongDashTripleDot,
    IsoDot,
    IsoLongDashShortDash,
    IsoLongDashDoubleShortDash,
    IsoDashDot,
    IsoDoubleDashDot,
    IsoDashDoubleDot,
    IsoDoubleDashDoubleDot,
    IsoDashTripleDot,
    IsoDoubleDashTripleDot,
}

impl LineType {
    /// Canonical DXF linetype name matching `LineType.value` in upstream `exporters.py`.
    pub const fn dxf_name(self) -> &'static str {
        match self {
            Self::Continuous => "CONTINUOUS",
            Self::Border => "BORDER",
            Self::Border2 => "BORDER2",
            Self::BorderX2 => "BORDERX2",
            Self::Center => "CENTER",
            Self::Center2 => "CENTER2",
            Self::CenterX2 => "CENTERX2",
            Self::DashDot => "DASHDOT",
            Self::DashDot2 => "DASHDOT2",
            Self::DashDotX2 => "DASHDOTX2",
            Self::Dashed => "DASHED",
            Self::Dashed2 => "DASHED2",
            Self::DashedX2 => "DASHEDX2",
            Self::Divide => "DIVIDE",
            Self::Divide2 => "DIVIDE2",
            Self::DivideX2 => "DIVIDEX2",
            Self::Dot => "DOT",
            Self::Dot2 => "DOT2",
            Self::DotX2 => "DOTX2",
            Self::Hidden => "HIDDEN",
            Self::Hidden2 => "HIDDEN2",
            Self::HiddenX2 => "HIDDENX2",
            Self::Phantom => "PHANTOM",
            Self::Phantom2 => "PHANTOM2",
            Self::PhantomX2 => "PHANTOMX2",
            Self::IsoDash => "ACAD_ISO02W100",
            Self::IsoDashSpace => "ACAD_ISO03W100",
            Self::IsoLongDashDot => "ACAD_ISO04W100",
            Self::IsoLongDashDoubleDot => "ACAD_ISO05W100",
            Self::IsoLongDashTripleDot => "ACAD_ISO06W100",
            Self::IsoDot => "ACAD_ISO07W100",
            Self::IsoLongDashShortDash => "ACAD_ISO08W100",
            Self::IsoLongDashDoubleShortDash => "ACAD_ISO09W100",
            Self::IsoDashDot => "ACAD_ISO10W100",
            Self::IsoDoubleDashDot => "ACAD_ISO11W100",
            Self::IsoDashDoubleDot => "ACAD_ISO12W100",
            Self::IsoDoubleDashDoubleDot => "ACAD_ISO13W100",
            Self::IsoDashTripleDot => "ACAD_ISO14W100",
            Self::IsoDoubleDashTripleDot => "ACAD_ISO15W100",
        }
    }

    /// Human-readable DXF description string matching `Export2D::LINETYPE_DEFS`.
    pub const fn description(self) -> &'static str {
        match self {
            Self::Continuous => "Solid",
            Self::Border => "Border __ __ . __ __ . __ __ . __ __ . __ __ .",
            Self::Border2 => "Border (.5x) __.__.__.__.__.__.__.__.__.__.__.",
            Self::BorderX2 => "Border (2x) ____  ____  .  ____  ____  .  ___",
            Self::Center => "Center ____ _ ____ _ ____ _ ____ _ ____ _ ____",
            Self::Center2 => "Center (.5x) ___ _ ___ _ ___ _ ___ _ ___ _ ___",
            Self::CenterX2 => "Center (2x) ________  __  ________  __  _____",
            Self::DashDot => "Dash dot __ . __ . __ . __ . __ . __ . __ . __",
            Self::DashDot2 => "Dash dot (.5x) _._._._._._._._._._._._._._._.",
            Self::DashDotX2 => "Dash dot (2x) ____  .  ____  .  ____  .  ___",
            Self::Dashed => "Dashed __ __ __ __ __ __ __ __ __ __ __ __ __ _",
            Self::Dashed2 => "Dashed (.5x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ",
            Self::DashedX2 => "Dashed (2x) ____  ____  ____  ____  ____  ___",
            Self::Divide => "Divide ____ . . ____ . . ____ . . ____ . . ____",
            Self::Divide2 => "Divide (.5x) __..__..__..__..__..__..__..__.._",
            Self::DivideX2 => "Divide (2x) ________  .  .  ________  .  .  _",
            Self::Dot => "Dot . . . . . . . . . . . . . . . . . . . . . . . .",
            Self::Dot2 => "Dot (.5x) ........................................",
            Self::DotX2 => "Dot (2x) .  .  .  .  .  .  .  .  .  .  .  .  .  .",
            Self::Hidden => "Hidden __ __ __ __ __ __ __ __ __ __ __ __ __ __",
            Self::Hidden2 => "Hidden (.5x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ",
            Self::HiddenX2 => "Hidden (2x) ____ ____ ____ ____ ____ ____ ____ ",
            Self::Phantom => "Phantom ______  __  __  ______  __  __  ______ ",
            Self::Phantom2 => "Phantom (.5x) ___ _ _ ___ _ _ ___ _ _ ___ _ _",
            Self::PhantomX2 => "Phantom (2x) ____________    ____    ____   _",
            Self::IsoDash => "ISO dash __ __ __ __ __ __ __ __ __ __ __ __ __",
            Self::IsoDashSpace => "ISO dash space __    __    __    __    __    __",
            Self::IsoLongDashDot => "ISO long-dash dot ____ . ____ . ____ . ____ . _",
            Self::IsoLongDashDoubleDot => "ISO long-dash double-dot ____ .. ____ .. ____ . ",
            Self::IsoLongDashTripleDot => "ISO long-dash triple-dot ____ ... ____ ... ____",
            Self::IsoDot => "ISO dot . . . . . . . . . . . . . . . . . . . . ",
            Self::IsoLongDashShortDash => "ISO long-dash short-dash ____ __ ____ __ ____ _",
            Self::IsoLongDashDoubleShortDash => "ISO long-dash double-short-dash ____ __ __ ____",
            Self::IsoDashDot => "ISO dash dot __ . __ . __ . __ . __ . __ . __ . ",
            Self::IsoDoubleDashDot => "ISO double-dash dot __ __ . __ __ . __ __ . __ _",
            Self::IsoDashDoubleDot => "ISO dash double-dot __ . . __ . . __ . . __ . . ",
            Self::IsoDoubleDashDoubleDot => "ISO double-dash double-dot __ __ . . __ __ . . _",
            Self::IsoDashTripleDot => "ISO dash triple-dot __ . . . __ . . . __ . . . _",
            Self::IsoDoubleDashTripleDot => "ISO double-dash triple-dot __ __ . . . __ __ . .",
        }
    }

    /// Pattern elements in tenths of an inch (`[total_length, dash/gap/dot...]`),
    /// where positive = dash, negative = gap, zero = dot (matching `Export2D::LINETYPE_DEFS`).
    pub fn pattern_tenths_inch(self) -> Vec<f64> {
        let ansi = |vals: &[f64]| -> Vec<f64> {
            let total: f64 = vals.iter().map(|v| v.abs()).sum();
            let mut out = Vec::with_capacity(vals.len() + 1);
            out.push(total * 10.0);
            out.extend(vals.iter().map(|v| v * 10.0));
            out
        };
        let iso = |vals: &[f64]| -> Vec<f64> {
            let total: f64 = vals.iter().map(|v| v.abs()).sum();
            let mut out = Vec::with_capacity(vals.len() + 1);
            out.push(total / 2.54);
            out.extend(vals.iter().map(|v| v / 2.54));
            out
        };
        match self {
            Self::Continuous => vec![0.0],
            Self::Border => ansi(&[0.5, -0.25, 0.5, -0.25, 0.0, -0.25]),
            Self::Border2 => ansi(&[0.25, -0.125, 0.25, -0.125, 0.0, -0.125]),
            Self::BorderX2 => ansi(&[1.0, -0.5, 1.0, -0.5, 0.0, -0.5]),
            Self::Center => ansi(&[1.25, -0.25, 0.25, -0.25]),
            Self::Center2 => ansi(&[0.75, -0.125, 0.125, -0.125]),
            Self::CenterX2 => ansi(&[2.5, -0.5, 0.5, -0.5]),
            Self::DashDot => ansi(&[0.5, -0.25, 0.0, -0.25]),
            Self::DashDot2 => ansi(&[0.25, -0.125, 0.0, -0.125]),
            Self::DashDotX2 => ansi(&[1.0, -0.5, 0.0, -0.5]),
            Self::Dashed => ansi(&[0.5, -0.25]),
            Self::Dashed2 => ansi(&[0.25, -0.125]),
            Self::DashedX2 => ansi(&[1.0, -0.5]),
            Self::Divide => ansi(&[0.5, -0.25, 0.0, -0.25, 0.0, -0.25]),
            Self::Divide2 => ansi(&[0.25, -0.125, 0.0, -0.125, 0.0, -0.125]),
            Self::DivideX2 => ansi(&[1.0, -0.5, 0.0, -0.5, 0.0, -0.5]),
            Self::Dot => ansi(&[0.0, -0.25]),
            Self::Dot2 => ansi(&[0.0, -0.125]),
            Self::DotX2 => ansi(&[0.0, -0.5]),
            Self::Hidden => ansi(&[0.25, -0.125]),
            Self::Hidden2 => ansi(&[0.125, -0.0625]),
            Self::HiddenX2 => ansi(&[0.5, -0.25]),
            Self::Phantom => ansi(&[1.25, -0.25, 0.25, -0.25, 0.25, -0.25]),
            Self::Phantom2 => ansi(&[0.625, -0.125, 0.125, -0.125, 0.125, -0.125]),
            Self::PhantomX2 => ansi(&[2.5, -0.5, 0.5, -0.5, 0.5, -0.5]),
            Self::IsoDash => iso(&[12.0, -3.0]),
            Self::IsoDashSpace => iso(&[12.0, -18.0]),
            Self::IsoLongDashDot => iso(&[24.0, -3.0, 0.0, -3.0]),
            Self::IsoLongDashDoubleDot => iso(&[24.0, -3.0, 0.0, -3.0, 0.0, -3.0]),
            Self::IsoLongDashTripleDot => iso(&[24.0, -3.0, 0.0, -3.0, 0.0, -3.0, 0.0, -3.0]),
            Self::IsoDot => iso(&[0.0, -3.0]),
            Self::IsoLongDashShortDash => iso(&[24.0, -3.0, 6.0, -3.0]),
            Self::IsoLongDashDoubleShortDash => iso(&[24.0, -3.0, 6.0, -3.0, 6.0, -3.0]),
            Self::IsoDashDot => iso(&[12.0, -3.0, 0.0, -3.0]),
            Self::IsoDoubleDashDot => iso(&[12.0, -3.0, 12.0, -3.0, 0.0, -3.0]),
            Self::IsoDashDoubleDot => iso(&[12.0, -3.0, 0.0, -3.0, 0.0, -3.0]),
            Self::IsoDoubleDashDoubleDot => iso(&[12.0, -3.0, 12.0, -3.0, 0.0, -3.0, 0.0, -3.0]),
            Self::IsoDashTripleDot => iso(&[12.0, -3.0, 0.0, -3.0, 0.0, -3.0, 0.0, -3.0]),
            Self::IsoDoubleDashTripleDot => {
                iso(&[12.0, -3.0, 12.0, -3.0, 0.0, -3.0, 0.0, -3.0, 0.0, -3.0])
            }
        }
    }

    /// Factor multiplying pattern lengths in tenths of an inch to yield `unit`,
    /// matching `Export2D::LTYPE_SCALE`.
    #[inline]
    pub const fn unit_scale(unit: Unit) -> Option<f64> {
        match unit {
            Unit::In => Some(0.1),
            Unit::Ft => Some(0.1 / 12.0),
            Unit::Mm => Some(2.54),
            Unit::Cm => Some(0.254),
            Unit::M => Some(0.00254),
            Unit::Mc | Unit::G | Unit::Kg | Unit::Lb => None,
        }
    }
}

/// Configuration for DXF export (`ExportDXF`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DxfExportOptions {
    /// Target DXF version (defaults to [`DxfVersion::R2013`]).
    pub version: DxfVersion,
    /// Drawing unit (defaults to [`Unit::Mm`]).
    pub unit: Unit,
    /// Optional default layer color.
    pub color: Option<Color>,
    /// Optional default stroke width in millimeters.
    pub line_weight: Option<f64>,
    /// Optional default layer line type.
    pub line_type: Option<LineType>,
    /// Spline approximation mode (defaults to [`ApproxOption::None`]).
    pub approx: ApproxOption,
    /// Export ASCII DXF (`true`) or binary DXF (`false`).
    pub ascii: bool,
}

impl Default for DxfExportOptions {
    fn default() -> Self {
        Self {
            version: DxfVersion::R2013,
            unit: Unit::Mm,
            color: None,
            line_weight: None,
            line_type: None,
            approx: ApproxOption::None,
            ascii: true,
        }
    }
}

/// How an SVG layer resolves fill or stroke colors relative to per-shape colors.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SvgColorPolicy {
    /// Inherit from each shape's `color`, falling back to layer default
    /// (none for fill, black for stroke), matching upstream `_INHERIT_COLOR`.
    #[default]
    Inherit,
    /// Explicitly disable fill or stroke (`"none"`).
    None,
    /// Override all shapes on this layer with a fixed [`Color`].
    Fixed(Color),
}

/// Default 2D stroke width in millimeters (`Export2D.DEFAULT_LINE_WEIGHT = 0.09`).
pub const DEFAULT_LINE_WEIGHT_MM: f64 = 0.09;

/// Configuration for SVG export (`ExportSVG`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SvgOptions {
    /// Output SVG length unit (`Unit::Mm`, `Unit::Cm`, or `Unit::In`; defaults to `Unit::Mm`).
    pub unit: Unit,
    /// Drawing scale factor (defaults to `1.0`).
    pub scale: f64,
    /// Margin added around the exported viewBox (defaults to `0.0`).
    pub margin: f64,
    /// Expand viewBox to accommodate stroke widths (defaults to `true`).
    pub fit_to_stroke: bool,
    /// Decimal digits for coordinate rounding (defaults to `6`).
    pub precision: usize,
    /// Default layer fill color policy (defaults to [`SvgColorPolicy::Inherit`]).
    pub fill_color: SvgColorPolicy,
    /// Default layer stroke color policy (defaults to [`SvgColorPolicy::Inherit`]).
    pub line_color: SvgColorPolicy,
    /// Default stroke width in millimeters (defaults to `0.09`).
    pub line_weight: f64,
    /// Default layer dash pattern (defaults to [`LineType::Continuous`]).
    pub line_type: LineType,
    /// Dot length rendering strategy (defaults to [`DotLength::InkscapeCompat`]).
    pub dot_length: DotLength,
}

impl Default for SvgOptions {
    fn default() -> Self {
        Self {
            unit: Unit::Mm,
            scale: 1.0,
            margin: 0.0,
            fit_to_stroke: true,
            precision: 6,
            fill_color: SvgColorPolicy::Inherit,
            line_color: SvgColorPolicy::Inherit,
            line_weight: DEFAULT_LINE_WEIGHT_MM,
            line_type: LineType::Continuous,
            dot_length: DotLength::InkscapeCompat,
        }
    }
}

impl SvgOptions {
    /// Validate SVG options (unit must be `mm`, `cm`, or `in`; scale > 0; line_weight >= 0).
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.unit, Unit::Mm | Unit::Cm | Unit::In) {
            return Err(B123dError::invalid_argument(format!(
                "invalid SVG unit `{}`; supported units are mm, cm, in",
                self.unit
            )));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "SVG scale must be finite and positive, got {}",
                self.scale
            )));
        }
        if !self.line_weight.is_finite() || self.line_weight < 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "SVG line_weight must be finite and non-negative, got {}",
                self.line_weight
            )));
        }
        Ok(())
    }

    /// Return the SVG CSS unit suffix (`"mm"`, `"cm"`, or `"in"`).
    pub fn unit_suffix(&self) -> Result<&'static str> {
        match self.unit {
            Unit::Mm => Ok("mm"),
            Unit::Cm => Ok("cm"),
            Unit::In => Ok("in"),
            other => Err(B123dError::invalid_argument(format!(
                "invalid SVG unit `{other}`; supported units are mm, cm, in"
            ))),
        }
    }
}

/// Configuration for SVG import (`import_svg`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgImportOptions {
    /// Flip Y axis to convert SVG screen coordinates (+Y down) into CAD coordinates (+Y up).
    pub flip_y: bool,
    /// Optional 2D viewBox alignment (`Some((Align::Min, Align::Min))` by default).
    pub align: Option<(Align, Align)>,
    /// Import hidden/invisible SVG elements as well (defaults to `false`).
    pub ignore_visibility: bool,
    /// XML attribute name mapped to shape `label` (defaults to `"id"`, supports `"inkscape:label"`).
    pub label_by: String,
}

impl Default for SvgImportOptions {
    fn default() -> Self {
        Self {
            flip_y: true,
            align: Some((Align::Min, Align::Min)),
            ignore_visibility: false,
            label_by: "id".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Assembly / Scene Exchange Model (`ExportNode` & `ImportedDocument`)
// ---------------------------------------------------------------------------

/// Hierarchical scene/assembly node prepared for export (STEP, glTF, 3MF, etc.).
#[derive(Debug, Clone)]
pub struct ExportNode {
    /// Display/product name for this node.
    pub label: String,
    /// Optional B-Rep geometry owned by this node (`None` for pure grouping assemblies).
    pub shape: Option<Shape>,
    /// Placement relative to parent node.
    pub location: Location,
    /// Optional sRGB + alpha display color.
    pub color: Option<Color>,
    /// Optional physical engineering material with PBR appearance.
    pub material: Option<FinishedMaterial>,
    /// Optional CAD layer name.
    pub layer: Option<String>,
    /// Direct child nodes in assembly hierarchy.
    pub children: Vec<ExportNode>,
}

impl ExportNode {
    /// Construct a leaf [`ExportNode`] from a label and [`Shape`].
    pub fn leaf(label: impl Into<String>, shape: Shape) -> Self {
        let location = shape.location();
        let color = shape.color;
        let material = shape.material.clone();
        Self {
            label: label.into(),
            shape: Some(shape),
            location,
            color,
            material,
            layer: None,
            children: Vec::new(),
        }
    }

    /// Recursively convert a [`Shape`] (including its `children` assembly tree)
    /// into an [`ExportNode`] hierarchy.
    pub fn from_shape(shape: &Shape) -> Self {
        let children = shape.children.iter().map(Self::from_shape).collect();
        let own_shape = if shape.children.is_empty() || !shape.is_empty() {
            Some(shape.clone())
        } else {
            None
        };
        Self {
            label: shape.label.clone(),
            shape: own_shape,
            location: shape.location(),
            color: shape.color,
            material: shape.material.clone(),
            layer: None,
            children,
        }
    }

    /// Returns `true` if this node carries child nodes.
    #[inline]
    pub fn is_assembly(&self) -> bool {
        !self.children.is_empty()
    }
}

/// Single node extracted by a structured document importer (STEP XCAF, 3MF, etc.).
#[derive(Debug, Clone)]
pub struct ImportedNode {
    /// Cleaned node name/label.
    pub label: String,
    /// Extracted topological shape.
    pub shape: Shape,
    /// Local transform of this node relative to its parent.
    pub location: Location,
    /// Resolved sRGB + alpha color, if present in the source document.
    pub color: Option<Color>,
    /// Resolved layer name, if present.
    pub layer: Option<String>,
    /// Child nodes when this node represents an assembly.
    pub children: Vec<ImportedNode>,
}

impl ImportedNode {
    /// Convert this node (and its children) into a [`Shape`] with metadata populated.
    pub fn into_shape(self) -> Result<Shape> {
        let mut shape = if self.children.is_empty() {
            self.shape
        } else {
            let mut comp_raw = topo_ds::shape_make_compound();
            let mut child_shapes = Vec::with_capacity(self.children.len());
            for child in self.children {
                let child_shape = child.into_shape()?;
                if !child_shape.is_null() {
                    let pinned = comp_raw.as_mut().ok_or(B123dError::NullShape)?;
                    topo_ds::compound_add(pinned, child_shape.as_occt())
                        .map_err(B123dError::occt)?;
                }
                child_shapes.push(child_shape);
            }
            let mut comp = Shape::from_raw(comp_raw);
            comp.children = child_shapes;
            comp
        };
        shape.label = self.label;
        shape.color = self.color;
        if self.location != Location::default() {
            shape = shape.moved(self.location)?;
        }
        Ok(shape)
    }
}

/// Top-level document container returned by structured CAD importers.
#[derive(Debug, Clone)]
pub struct ImportedDocument {
    /// Length unit declared by the imported document (defaults to [`Unit::Mm`]).
    pub unit: Unit,
    /// Top-level free shapes / root assembly nodes.
    pub roots: Vec<ImportedNode>,
    /// Arbitrary key-value document metadata (e.g. STEP header or 3MF metadata).
    pub metadata: HashMap<String, String>,
}

impl Default for ImportedDocument {
    fn default() -> Self {
        Self {
            unit: Unit::Mm,
            roots: Vec::new(),
            metadata: HashMap::new(),
        }
    }
}

impl ImportedDocument {
    /// Collapse the imported document into a single [`Compound`] (or single root
    /// wrapped as a [`Compound`]), preserving assembly `children`, labels, and colors.
    pub fn into_compound(self) -> Result<Compound> {
        let mut comp_raw = topo_ds::shape_make_compound();
        let mut child_shapes = Vec::with_capacity(self.roots.len());
        for root in self.roots {
            let shape = root.into_shape()?;
            if !shape.is_null() {
                let pinned = comp_raw.as_mut().ok_or(B123dError::NullShape)?;
                topo_ds::compound_add(pinned, shape.as_occt()).map_err(B123dError::occt)?;
            }
            child_shapes.push(shape);
        }
        if child_shapes.len() == 1 {
            let single = child_shapes.pop().unwrap();
            if let Ok(comp) = Compound::try_from(single.clone()) {
                return Ok(comp);
            }
            let mut root = Shape::from_raw(comp_raw);
            root.label = single.label.clone();
            root.color = single.color;
            root.children = vec![single];
            return Compound::try_from(root);
        }
        let mut root = Shape::from_raw(comp_raw);
        root.children = child_shapes;
        Compound::try_from(root)
    }
}

// ---------------------------------------------------------------------------
// Common Exporter / Importer traits
// ---------------------------------------------------------------------------

/// Common trait implemented by streaming CAD exporters in `b123d-io`.
pub trait ShapeExporter {
    /// Format-specific export options type.
    type Options: Default;

    /// Serialize `shape` into an arbitrary `Write` sink.
    fn export_to_writer<W: Write>(
        &self,
        shape: &Shape,
        writer: W,
        options: &Self::Options,
    ) -> Result<()>;

    /// Serialize `shape` to a file on disk.
    fn export_to_path(
        &self,
        shape: &Shape,
        path: impl AsRef<Path>,
        options: &Self::Options,
    ) -> Result<()> {
        let file = std::fs::File::create(path.as_ref())?;
        self.export_to_writer(shape, file, options)
    }
}

/// Common trait implemented by CAD importers in `b123d-io`.
pub trait ShapeImporter {
    /// Format-specific import options type.
    type Options: Default;
    /// Output shape or document type.
    type Output;

    /// Parse `data` bytes into [`Self::Output`].
    fn import_from_bytes(&self, data: &[u8], options: &Self::Options) -> Result<Self::Output>;

    /// Read and parse a file from disk into [`Self::Output`].
    fn import_from_path(
        &self,
        path: impl AsRef<Path>,
        options: &Self::Options,
    ) -> Result<Self::Output> {
        let data = std::fs::read(path.as_ref())?;
        self.import_from_bytes(&data, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_schema_and_options_roundtrip() {
        let opts = StepExportOptions::default()
            .with_schema(StepSchema::Ap242Dis)
            .with_unit(Unit::In)
            .with_pcurves(false)
            .with_precision_mode(PrecisionMode::Greatest)
            .with_timestamp("2026-12-28T00:00:00Z")
            .with_header_name("bracket");
        let ffi = opts.to_ffi("fallback").unwrap();
        assert_eq!(ffi.schema, "AP242DIS");
        assert_eq!(ffi.unit, "IN");
        assert!(!ffi.write_pcurves);
        assert_eq!(ffi.precision_mode, 1);
        assert_eq!(ffi.header_name, "bracket");
        assert_eq!(ffi.header_timestamp, "2026-12-28T00:00:00Z");
        assert_eq!(ffi.originating_system, "build123d");

        assert_eq!(
            "AP214IS".parse::<StepSchema>().unwrap(),
            StepSchema::Ap214Is
        );
        assert!("INVALID".parse::<StepSchema>().is_err());
    }

    #[test]
    fn unit_conversions_and_validation() {
        assert_eq!(unit_to_occt_str(Unit::Mm).unwrap(), "MM");
        assert_eq!(unit_to_occt_str(Unit::Mc).unwrap(), "UM");
        assert!(unit_to_occt_str(Unit::Kg).is_err());
        assert_eq!(unit_from_occt_str("in").unwrap(), Unit::In);

        assert_eq!(unit_to_3mf_str(Unit::Mm).unwrap(), "millimeter");
        assert_eq!(unit_from_3mf_str("micron").unwrap(), Unit::Mc);
        assert!(unit_to_3mf_str(Unit::Lb).is_err());

        assert_eq!(mesh_type_to_3mf_str(MeshType::SolidSupport), "solidsupport");
        assert_eq!(mesh_type_from_3mf_str("support"), MeshType::Support);
    }

    #[test]
    fn dxf_svg_and_brep_options_validate() {
        assert_eq!(DxfVersion::R2013.acad_code(), "AC1027");
        assert!(DxfVersion::R2004.supports_true_color());
        assert!(!DxfVersion::R2000.supports_true_color());
        assert_eq!(DxfVersion::R2013.to_dxf_crate_version(), AcadVersion::R2013);
        assert_eq!("R2018".parse::<DxfVersion>().unwrap(), DxfVersion::R2018);

        let svg = SvgOptions::default();
        assert!(svg.validate().is_ok());
        assert_eq!(svg.unit_suffix().unwrap(), "mm");
        let bad_svg = SvgOptions {
            unit: Unit::M,
            ..Default::default()
        };
        assert!(bad_svg.validate().is_err());

        assert_eq!(BrepFormatOptions::default().resolved_version().unwrap(), 3);
        let bin = BrepFormatOptions {
            binary: true,
            ..Default::default()
        };
        assert_eq!(bin.resolved_version().unwrap(), 4);
        let bad_bin = BrepFormatOptions {
            binary: true,
            version: Some(5),
            ..Default::default()
        };
        assert!(bad_bin.resolved_version().is_err());
    }

    #[test]
    fn linetype_patterns_match_upstream() {
        assert_eq!(LineType::Continuous.dxf_name(), "CONTINUOUS");
        assert_eq!(LineType::IsoDash.dxf_name(), "ACAD_ISO02W100");
        let dashed = LineType::Dashed.pattern_tenths_inch();
        assert_eq!(dashed.len(), 3);
        assert!((dashed[0] - 7.5).abs() < 1e-12);
        assert!((dashed[1] - 5.0).abs() < 1e-12);
        assert!((dashed[2] + 2.5).abs() < 1e-12);
        assert!((LineType::unit_scale(Unit::Mm).unwrap() - 2.54).abs() < 1e-12);
    }

    #[test]
    fn stl_and_gltf_defaults() {
        assert!(!StlFormat::default().is_ascii());
        assert!(StlFormat::Ascii.is_ascii());
        let gltf = GltfExportOptions::default();
        let ffi = gltf.to_ffi();
        assert!(!ffi.binary);
        assert!(ffi.forced_uv_export);
        assert!(ffi.parallel);
    }
}
