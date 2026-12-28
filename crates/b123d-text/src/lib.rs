//! Font discovery, OpenType text shaping (`rustybuzz`), glyph outline extraction
//! (`owned_ttf_parser`), and OpenCASCADE `TopoDS_Wire` / `TopoDS_Face` / `TopoDS_Compound`
//! generation for `build123d-rs`.
//!
//! # Acyclic Crate Role
//!
//! `b123d-text` sits between `b123d-core` and `b123d-topology`:
//!
//! - Depends on `b123d-occt-sys`, `b123d-core`, `fontdb`, `rustybuzz`, and `owned_ttf_parser`.
//! - Consumed by `b123d-topology` and `b123d-builder` (`Text`, `Compound::make_text`).
//! - Must not depend on `b123d-topology`, `b123d-builder`, `b123d-io`, `b123d-viz`, or `build123d`.

pub mod font_manager;
pub mod outline;
pub mod shaper;

use std::path::{Path, PathBuf};

use b123d_core::enums::{FontStyle, TextAlign};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::hlr_extrema::ffi as occt_font_ffi;
use b123d_occt_sys::OcctShape;

pub use font_manager::{
    classify_family_and_subfamily, extract_font_faces_from_bytes, ExtractedFontFace, FontInfo,
    FontManager, ResolvedFont, BUNDLED_SINGLELINE_ALIAS, BUNDLED_SINGLELINE_FONT_DATA,
    BUNDLED_SINGLELINE_FONT_NAME,
};
pub use outline::{
    contour_to_wire, contours_to_faces, extract_glyph_contours, extract_layout_contours,
    render_text_compound, render_text_compound_on_path, render_text_faces, render_text_wires,
    ContourSegment, GlyphContour,
};
pub use shaper::{
    font_metrics, shape_text, shape_text_with_font, validate_text_align, FontMetrics, ShapedGlyph,
    ShapedLine, TextLayout, TextOptions,
};

// ---------------------------------------------------------------------------
// Top-Level Font Discovery & Registration Convenience Functions
// ---------------------------------------------------------------------------

/// Lists all available system and bundled fonts sorted by name, using the lazily
/// initialized global [`FontManager`].
///
/// Mirrors upstream `build123d.available_fonts()`.
#[inline]
pub fn available_fonts() -> Vec<FontInfo> {
    FontManager::global().available_fonts()
}

/// Finds the on-disk path of a font by family/subfamily `name` (or alias such as
/// `"singleline"`) and [`FontStyle`].
#[inline]
pub fn find_font_path(name: &str, style: FontStyle) -> Option<PathBuf> {
    FontManager::global().find_font_path(name, style)
}

/// Finds a font by family/subfamily `name` (or alias) and [`FontStyle`].
#[inline]
pub fn find_font(name: &str, style: FontStyle) -> Option<ResolvedFont> {
    FontManager::global().find_font(name, style)
}

/// Resolves a font by explicit `font_path` or family `font` + `style` (falling back
/// to an installed system or bundled font when `font_path` is `None` and `font` is absent).
#[inline]
pub fn resolve_font(
    font: &str,
    font_path: Option<&Path>,
    style: FontStyle,
) -> Result<ResolvedFont> {
    FontManager::global().resolve_font(font, font_path, style)
}

/// Registers all font faces in `path` into the global [`FontManager`] and returns their names.
#[inline]
pub fn register_font(
    path: impl AsRef<Path>,
    override_existing: bool,
    single_stroke: bool,
) -> Result<Vec<String>> {
    FontManager::global().register_font(path, override_existing, single_stroke)
}

/// Registers all font files in `dir` into the global [`FontManager`] and returns their names.
#[inline]
pub fn register_folder(
    dir: impl AsRef<Path>,
    override_existing: bool,
    single_stroke: bool,
) -> Result<Vec<String>> {
    FontManager::global().register_folder(dir, override_existing, single_stroke)
}

// `StdPrs_BRepFont` and `StdPrs_BRepTextBuilder` (used by `b123d_occt_sys::hlr_extrema::ffi::font_*`)
// reside in OpenCASCADE's `TKV3d` library (`-L` search path propagated by `b123d-occt-sys`).
#[link(name = "TKV3d")]
extern "C" {}

// ---------------------------------------------------------------------------
// Thin Wrappers over OCCT `Font_BRepFont` / `StdPrs_BRepTextBuilder` FFI
// ---------------------------------------------------------------------------

/// Typographic metrics reported directly by OpenCASCADE `Font_BRepFont`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OcctFontMetrics {
    pub ascender: f64,
    pub descender: f64,
    pub line_spacing: f64,
    pub point_size: f64,
}

impl From<occt_font_ffi::FontMetrics> for OcctFontMetrics {
    #[inline]
    fn from(m: occt_font_ffi::FontMetrics) -> Self {
        Self {
            ascender: m.ascender,
            descender: m.descender,
            line_spacing: m.line_spacing,
            point_size: m.point_size,
        }
    }
}

/// Renders `text` via OCCT's native `Font_BRepFont` + `Font_BRepTextBuilder` by font name.
pub fn occt_render_text_by_name(
    font_name: &str,
    style: FontStyle,
    size: f64,
    text: &str,
    text_align: (TextAlign, TextAlign),
    composite_curve_mode: bool,
) -> Result<UniquePtr<OcctShape>> {
    let (ha, va) = validate_text_align(text_align)?;
    occt_font_ffi::font_render_text_by_name(
        font_name,
        style.to_occt_int() as u8,
        size,
        text,
        ha,
        va,
        composite_curve_mode,
    )
    .map_err(B123dError::occt)
}

/// Renders `text` via OCCT's native `Font_BRepFont` + `Font_BRepTextBuilder` by explicit font path.
pub fn occt_render_text_by_path(
    font_path: &Path,
    face_id: i32,
    size: f64,
    text: &str,
    text_align: (TextAlign, TextAlign),
    composite_curve_mode: bool,
) -> Result<UniquePtr<OcctShape>> {
    let (ha, va) = validate_text_align(text_align)?;
    let path_str = font_path
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("font_path contains non-UTF-8 characters"))?;
    occt_font_ffi::font_render_text_by_path(
        path_str,
        face_id,
        size,
        text,
        ha,
        va,
        composite_curve_mode,
    )
    .map_err(B123dError::occt)
}

/// Renders a single Unicode character glyph via OCCT's native `Font_BRepFont::RenderGlyph`.
pub fn occt_render_glyph_by_path(
    font_path: &Path,
    face_id: i32,
    size: f64,
    ch: char,
    composite_curve_mode: bool,
) -> Result<UniquePtr<OcctShape>> {
    let path_str = font_path
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("font_path contains non-UTF-8 characters"))?;
    occt_font_ffi::font_render_glyph_by_path(
        path_str,
        face_id,
        size,
        ch as u32,
        composite_curve_mode,
    )
    .map_err(B123dError::occt)
}

/// Queries font metrics via OCCT's native `Font_BRepFont` by font name and [`FontStyle`].
pub fn occt_font_metrics_by_name(
    font_name: &str,
    style: FontStyle,
    size: f64,
) -> Result<OcctFontMetrics> {
    occt_font_ffi::font_metrics_by_name(font_name, style.to_occt_int() as u8, size)
        .map(OcctFontMetrics::from)
        .map_err(B123dError::occt)
}

/// Queries font metrics via OCCT's native `Font_BRepFont` by explicit font path and `face_id`.
pub fn occt_font_metrics_by_path(
    font_path: &Path,
    face_id: i32,
    size: f64,
) -> Result<OcctFontMetrics> {
    let path_str = font_path
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("font_path contains non-UTF-8 characters"))?;
    occt_font_ffi::font_metrics_by_path(path_str, face_id, size)
        .map(OcctFontMetrics::from)
        .map_err(B123dError::occt)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use b123d_core::enums::Align;
    use b123d_occt_sys::brep_builder::ffi::{make_edge_circle, shape_is_valid};
    use b123d_occt_sys::common::ffi::shape_is_null;
    use b123d_occt_sys::geom::ffi::{face_geom_surface, geom_surface_normal};
    use b123d_occt_sys::topo_ds::ffi::{
        compound_get_child, compound_nb_children, shape_bounding_box, shape_explore,
        shape_linear_props, shape_orientation, shape_surface_props,
    };

    const TOPABS_FACE: i32 = 4;
    const TOPABS_WIRE: i32 = 5;
    const TOPABS_EDGE: i32 = 6;
    const TOPABS_SHAPE: i32 = 8;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_temp_dir(label: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "b123d_text_test_{}_{}_{}",
            std::process::id(),
            label,
            id
        ));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    /// Wraps `n_copies` of a single-face OpenType/TrueType binary into a valid
    /// TrueType Collection (`ttcf` v1.0) by shifting each copy's TableRecord offsets.
    fn build_ttc_collection(single_font: &[u8], n_copies: usize) -> Vec<u8> {
        assert!(single_font.len() >= 12);
        let num_tables = u16::from_be_bytes([single_font[4], single_font[5]]) as usize;
        let dir_end = 12 + num_tables * 16;
        assert!(single_font.len() >= dir_end);

        let header_len = 12 + 4 * n_copies;
        let aligned_len = (single_font.len() + 3) & !3;
        let mut out = Vec::with_capacity(header_len + aligned_len * n_copies);

        out.extend_from_slice(b"ttcf");
        out.extend_from_slice(&0x0001_0000_u32.to_be_bytes());
        out.extend_from_slice(&(n_copies as u32).to_be_bytes());

        for k in 0..n_copies {
            let base = (header_len + k * aligned_len) as u32;
            out.extend_from_slice(&base.to_be_bytes());
        }

        for k in 0..n_copies {
            let base = (header_len + k * aligned_len) as u32;
            let mut copy = single_font.to_vec();
            for t in 0..num_tables {
                let rec_off = 12 + t * 16 + 8;
                let orig = u32::from_be_bytes([
                    copy[rec_off],
                    copy[rec_off + 1],
                    copy[rec_off + 2],
                    copy[rec_off + 3],
                ]);
                let shifted = orig + base;
                copy[rec_off..rec_off + 4].copy_from_slice(&shifted.to_be_bytes());
            }
            copy.resize(aligned_len, 0);
            out.extend_from_slice(&copy);
        }

        out
    }

    /// Replaces or appends tables in a single-face OpenType/TrueType binary so we can
    /// synthesize custom `name` and `fvar` tables (mirroring upstream `test_text.py`).
    fn patch_sfnt_tables(base_font: &[u8], replacements: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let sfnt_version = &base_font[0..4];
        let num_tables = u16::from_be_bytes([base_font[4], base_font[5]]) as usize;

        let mut tables: Vec<([u8; 4], Vec<u8>)> =
            Vec::with_capacity(num_tables + replacements.len());
        for t in 0..num_tables {
            let rec = 12 + t * 16;
            let tag = [
                base_font[rec],
                base_font[rec + 1],
                base_font[rec + 2],
                base_font[rec + 3],
            ];
            let off = u32::from_be_bytes([
                base_font[rec + 8],
                base_font[rec + 9],
                base_font[rec + 10],
                base_font[rec + 11],
            ]) as usize;
            let len = u32::from_be_bytes([
                base_font[rec + 12],
                base_font[rec + 13],
                base_font[rec + 14],
                base_font[rec + 15],
            ]) as usize;
            tables.push((tag, base_font[off..off + len].to_vec()));
        }

        for (rtag, rdata) in replacements {
            if let Some(existing) = tables.iter_mut().find(|(t, _)| t == rtag) {
                existing.1 = rdata.clone();
            } else {
                tables.push((*rtag, rdata.clone()));
            }
        }
        tables.sort_by_key(|(tag, _)| *tag);

        let n = tables.len();
        let entry_selector = (usize::BITS - 1 - n.leading_zeros()) as u16;
        let search_range = (1u16 << entry_selector) * 16;
        let range_shift = (n as u16) * 16 - search_range;

        let dir_size = 12 + n * 16;
        let mut out = Vec::new();
        out.extend_from_slice(sfnt_version);
        out.extend_from_slice(&(n as u16).to_be_bytes());
        out.extend_from_slice(&search_range.to_be_bytes());
        out.extend_from_slice(&entry_selector.to_be_bytes());
        out.extend_from_slice(&range_shift.to_be_bytes());

        let mut cur_offset = dir_size;
        let mut payloads = Vec::new();
        for (tag, data) in &tables {
            let len = data.len();
            let padded_len = (len + 3) & !3;
            out.extend_from_slice(tag);
            out.extend_from_slice(&0u32.to_be_bytes()); // checksum unused by ttf-parser
            out.extend_from_slice(&(cur_offset as u32).to_be_bytes());
            out.extend_from_slice(&(len as u32).to_be_bytes());
            let mut padded = data.clone();
            padded.resize(padded_len, 0);
            payloads.push(padded);
            cur_offset += padded_len;
        }
        for p in payloads {
            out.extend_from_slice(&p);
        }
        out
    }

    /// Builds a minimal OpenType `name` v0 table from `(platform_id, encoding_id, language_id, name_id, text)` records.
    fn build_name_table(records: &[(u16, u16, u16, u16, &str)]) -> Vec<u8> {
        let count = records.len();
        let storage_offset = 6 + count * 12;
        let mut header = Vec::with_capacity(storage_offset);
        let mut storage = Vec::new();

        header.extend_from_slice(&0u16.to_be_bytes()); // format 0
        header.extend_from_slice(&(count as u16).to_be_bytes());
        header.extend_from_slice(&(storage_offset as u16).to_be_bytes());

        for &(plat, enc, lang, nid, text) in records {
            let encoded: Vec<u8> = if plat == 3 {
                text.encode_utf16().flat_map(|u| u.to_be_bytes()).collect()
            } else {
                text.as_bytes().to_vec()
            };
            let off = storage.len() as u16;
            let len = encoded.len() as u16;
            storage.extend_from_slice(&encoded);

            header.extend_from_slice(&plat.to_be_bytes());
            header.extend_from_slice(&enc.to_be_bytes());
            header.extend_from_slice(&lang.to_be_bytes());
            header.extend_from_slice(&nid.to_be_bytes());
            header.extend_from_slice(&len.to_be_bytes());
            header.extend_from_slice(&off.to_be_bytes());
        }
        header.extend_from_slice(&storage);
        header
    }

    /// Picks a reliable outline system font dynamically via `fontdb` (preferring Helvetica /
    /// Arial / Menlo on macOS, or any installed multi-glyph system font).
    fn pick_outline_system_font() -> Option<String> {
        for candidate in [
            "Arial",
            "Helvetica",
            "Menlo",
            "Liberation Sans",
            "DejaVu Sans",
        ] {
            if find_font_path(candidate, FontStyle::Regular).is_some() {
                return Some(candidate.to_owned());
            }
        }
        available_fonts()
            .into_iter()
            .find(|f| f.name != BUNDLED_SINGLELINE_FONT_NAME && !f.name.starts_with('.'))
            .map(|f| f.name)
    }

    #[test]
    fn font_info_display_and_available_fonts_sorted() {
        let info = FontInfo::new(
            "Arial",
            vec![
                FontStyle::Regular,
                FontStyle::Bold,
                FontStyle::Italic,
                FontStyle::BoldItalic,
            ],
        );
        assert_eq!(
            info.to_string(),
            "Font(name=\"Arial\", styles=(\"REGULAR\", \"BOLD\", \"ITALIC\", \"BOLDITALIC\"))"
        );
        assert!(info.has_style(FontStyle::Bold));

        let single = FontInfo::new("Custom", vec![FontStyle::Regular]);
        assert_eq!(
            single.to_string(),
            "Font(name=\"Custom\", styles=(\"REGULAR\",))"
        );

        let fonts = available_fonts();
        assert!(!fonts.is_empty());
        assert!(fonts.iter().any(|f| f.name == BUNDLED_SINGLELINE_FONT_NAME));

        let names: Vec<&str> = fonts.iter().map(|f| f.name.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        assert_eq!(names, sorted, "available_fonts() must be sorted by name");
    }

    #[test]
    fn persistence_and_bundled_singleline_alias() {
        let m1 = FontManager::new();
        let m2 = FontManager::new();
        assert_eq!(m1.available_fonts(), m2.available_fonts());

        let by_alias = find_font("singleline", FontStyle::Regular).expect("singleline alias");
        let by_name =
            find_font(BUNDLED_SINGLELINE_FONT_NAME, FontStyle::Regular).expect("bundled name");
        assert_eq!(by_alias.name, BUNDLED_SINGLELINE_FONT_NAME);
        assert_eq!(by_alias.name, by_name.name);
        assert!(by_alias.is_single_stroke);

        let path = find_font_path("singleline", FontStyle::Regular).expect("bundled font path");
        assert!(path.is_file());
        assert!(m1.check_font(&path).is_some());
        assert!(m1.check_font("nonexistent_relative_font.otf").is_none());
    }

    #[test]
    fn isolated_register_font_corrupt_missing_and_folder() {
        let dir = make_temp_dir("register");
        let valid_path = dir.join("valid.otf");
        let corrupt_path = dir.join("corrupt.ttf");
        let missing_path = dir.join("missing.ttf");

        std::fs::write(&valid_path, BUNDLED_SINGLELINE_FONT_DATA).unwrap();
        std::fs::write(&corrupt_path, b"not a font").unwrap();

        let mgr = FontManager::isolated();
        // Missing font -> I/O error
        let err = mgr.register_font(&missing_path, false, false).unwrap_err();
        assert!(matches!(err, B123dError::Io(_)));

        // Corrupt font -> skipped cleanly with empty Vec
        let corrupt_names = mgr.register_font(&corrupt_path, false, false).unwrap();
        assert!(corrupt_names.is_empty());

        // Folder registration skips corrupt font and registers valid font
        let folder_names = mgr.register_folder(&dir, false, true).unwrap();
        assert_eq!(folder_names, vec![BUNDLED_SINGLELINE_FONT_NAME.to_owned()]);

        let found = mgr
            .find_font(BUNDLED_SINGLELINE_FONT_NAME, FontStyle::Regular)
            .expect("registered in folder");
        assert!(found.is_single_stroke);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn collection_with_ttc_and_ttf_extension_preserves_face_indices() {
        let ttc_bytes = build_ttc_collection(BUNDLED_SINGLELINE_FONT_DATA, 2);
        let faces = extract_font_faces_from_bytes(&ttc_bytes, false).expect("parse 2-face TTC");
        assert_eq!(faces.len(), 2);
        assert_eq!(faces[0].face_index, 0);
        assert_eq!(faces[1].face_index, 1);
        assert_eq!(faces[0].occt_face_id(), 0);
        assert_eq!(faces[1].occt_face_id(), 1);

        // Save TTC bytes with a `.ttf` extension (upstream `test_register_font_collection_with_ttf_extension`).
        let dir = make_temp_dir("ttc_as_ttf");
        let fake_ttf = dir.join("collection_as.ttf");
        std::fs::write(&fake_ttf, &ttc_bytes).unwrap();

        let mgr = FontManager::isolated();
        let names = mgr.register_font(&fake_ttf, false, false).unwrap();
        assert_eq!(names.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn large_family_and_variable_font_named_instances() {
        // Upstream `test_font_face_of_a_large_family`: ID 16 + ID 17 override ID 1 + ID 2.
        let name_with_17 = build_name_table(&[
            (3, 1, 0x0409, 1, "Family Black"),
            (3, 1, 0x0409, 2, "Regular"),
            (3, 1, 0x0409, 6, "Family-Black"),
            (3, 1, 0x0409, 16, "Family"),
            (3, 1, 0x0409, 17, "Black"),
        ]);
        let patched_17 =
            patch_sfnt_tables(BUNDLED_SINGLELINE_FONT_DATA, &[(*b"name", name_with_17)]);
        let faces = extract_font_faces_from_bytes(&patched_17, false).unwrap();
        assert_eq!(faces.len(), 1);
        assert_eq!(faces[0].name, "Family Black");
        assert_eq!(faces[0].style, FontStyle::Regular);

        // Without ID 17, ID 16 ("Family") pairs with ID 2 ("Regular") -> `"Family"`.
        let name_without_17 = build_name_table(&[
            (3, 1, 0x0409, 1, "Family Black"),
            (3, 1, 0x0409, 2, "Regular"),
            (3, 1, 0x0409, 6, "Family-Black"),
            (3, 1, 0x0409, 16, "Family"),
        ]);
        let patched_no_17 =
            patch_sfnt_tables(BUNDLED_SINGLELINE_FONT_DATA, &[(*b"name", name_without_17)]);
        let faces = extract_font_faces_from_bytes(&patched_no_17, false).unwrap();
        assert_eq!(faces.len(), 1);
        assert_eq!(faces[0].name, "Family");

        // Upstream `test_font_faces_of_a_variable_font`: 2 named instances (257 first, then 256)
        // with German record preceding English record -> first readable record wins, numbered 1, 2.
        let var_names = build_name_table(&[
            (3, 1, 0x0409, 1, "Relief SingleLine Clean"),
            (3, 1, 0x0409, 2, "Regular"),
            (3, 1, 0x0409, 6, "ReliefSingleLineClean-Regular"),
            (3, 1, 0x0407, 256, "Leicht"),
            (3, 1, 0x0409, 256, "Light"),
            (3, 1, 0x0407, 257, "Schwarz"),
            (3, 1, 0x0409, 257, "Black"),
        ]);
        // Synthetic `fvar` v1.0 header with 0 axes and 2 InstanceRecords (each 4 bytes: subfamilyNameID, flags=0).
        let mut fvar = Vec::new();
        fvar.extend_from_slice(&0x0001_0000_u32.to_be_bytes());
        fvar.extend_from_slice(&16u16.to_be_bytes()); // axesArrayOffset = 16
        fvar.extend_from_slice(&2u16.to_be_bytes()); // reserved = 2
        fvar.extend_from_slice(&0u16.to_be_bytes()); // axisCount = 0
        fvar.extend_from_slice(&20u16.to_be_bytes()); // axisSize = 20
        fvar.extend_from_slice(&2u16.to_be_bytes()); // instanceCount = 2
        fvar.extend_from_slice(&4u16.to_be_bytes()); // instanceSize = 4
                                                     // Instance 1 -> nameID 257 ("Schwarz"), Instance 2 -> nameID 256 ("Leicht")
        fvar.extend_from_slice(&257u16.to_be_bytes());
        fvar.extend_from_slice(&0u16.to_be_bytes());
        fvar.extend_from_slice(&256u16.to_be_bytes());
        fvar.extend_from_slice(&0u16.to_be_bytes());

        let var_font = patch_sfnt_tables(
            BUNDLED_SINGLELINE_FONT_DATA,
            &[(*b"name", var_names), (*b"fvar", fvar)],
        );
        let var_faces = extract_font_faces_from_bytes(&var_font, false).unwrap();
        assert_eq!(var_faces.len(), 3);
        assert_eq!(var_faces[0].name, "Relief SingleLine Clean");
        assert_eq!(var_faces[0].occt_face_id(), 0);
        assert_eq!(var_faces[1].name, "Relief SingleLine Clean Schwarz");
        assert_eq!(var_faces[1].occt_face_id(), 1 << 16);
        assert_eq!(var_faces[2].name, "Relief SingleLine Clean Leicht");
        assert_eq!(var_faces[2].occt_face_id(), 2 << 16);
    }

    #[test]
    fn system_font_discovery_and_explicit_path_resolution() {
        assert!(find_font_path("__definitely_missing_font_999__", FontStyle::Regular).is_none());

        let Some(sys_font) = pick_outline_system_font() else {
            return;
        };
        let path = find_font_path(&sys_font, FontStyle::Regular).expect("system font path");
        assert!(path.is_file());

        // Resolve via explicit `.ttf`/`.otf`/`.ttc` file path
        let via_path = resolve_font("IgnoredName", Some(&path), FontStyle::Regular).unwrap();
        assert_eq!(via_path.path.as_deref(), Some(path.as_path()));
        assert!(!via_path.data.is_empty());

        // Resolve all 4 FontStyle variants without error
        for style in [
            FontStyle::Regular,
            FontStyle::Bold,
            FontStyle::Italic,
            FontStyle::BoldItalic,
        ] {
            let r = resolve_font(&sys_font, None, style).unwrap();
            assert!(!r.data.is_empty());
        }
    }

    #[test]
    fn shaping_multiline_tracking_kerning_and_text_align_validation() {
        // Invalid horizontal / vertical TextAlign combinations must error (matching upstream `test_text_exceptions`).
        let bad_h = TextOptions::new(10.0)
            .with_font("singleline")
            .with_text_align(TextAlign::Bottom, TextAlign::Bottom);
        assert!(matches!(
            shape_text("test", &bad_h),
            Err(B123dError::InvalidArgument(_))
        ));

        let bad_v = TextOptions::new(10.0)
            .with_font("singleline")
            .with_text_align(TextAlign::Left, TextAlign::Left);
        assert!(matches!(
            shape_text("test", &bad_v),
            Err(B123dError::InvalidArgument(_))
        ));

        // Multiline layout + tracking + line_height verification
        let base_opts = TextOptions::new(12.0)
            .with_font("singleline")
            .with_text_align(TextAlign::Left, TextAlign::TopFirstLine);
        let base_layout = shape_text("ABCD\n\nXY", &base_opts).unwrap();
        assert_eq!(base_layout.lines.len(), 3);
        assert_eq!(base_layout.lines[0].glyphs.len(), 4);
        assert_eq!(base_layout.lines[1].glyphs.len(), 0);
        assert_eq!(base_layout.lines[2].glyphs.len(), 2);
        assert!((base_layout.lines[0].baseline_y - 0.0).abs() < 1e-12);
        assert!((base_layout.lines[2].baseline_y + 2.0 * base_layout.line_spacing).abs() < 1e-9);

        // Tracking adds `(n - 1) * tracking` to line width
        let tracked_opts = base_opts.clone().with_tracking(1.5);
        let tracked_layout = shape_text("ABCD", &tracked_opts).unwrap();
        let untracked_layout = shape_text("ABCD", &base_opts).unwrap();
        assert!(
            ((tracked_layout.total_width - untracked_layout.total_width) - 3.0 * 1.5).abs() < 1e-9
        );

        // Line height multiplier scales baseline distance
        let double_lh = shape_text("A\nB", &base_opts.clone().with_line_height(2.0)).unwrap();
        assert!((double_lh.line_spacing - 2.0 * base_layout.line_spacing).abs() < 1e-9);

        // Kerning check on system font if available
        if let Some(sys_font) = pick_outline_system_font() {
            let kern_on = shape_text(
                "AVATAR",
                &TextOptions::new(20.0)
                    .with_font(&sys_font)
                    .with_kerning(true),
            )
            .unwrap();
            let kern_off = shape_text(
                "AVATAR",
                &TextOptions::new(20.0)
                    .with_font(&sys_font)
                    .with_kerning(false),
            )
            .unwrap();
            assert_eq!(kern_on.glyph_count(), 6);
            assert!(kern_on.total_width <= kern_off.total_width + 1e-9);
        }
    }

    #[test]
    fn outline_extraction_and_synthetic_italic_slant() {
        let upright_font = resolve_font("singleline", None, FontStyle::Regular).unwrap();
        let italic_font = resolve_font("singleline", None, FontStyle::Italic).unwrap();
        assert!(!upright_font.synthetic_italic);
        assert!(italic_font.synthetic_italic);

        let layout_up = shape_text("H", &TextOptions::new(10.0).with_font("singleline")).unwrap();
        let gid = layout_up.lines[0].glyphs[0].glyph_id;

        let c_up = extract_glyph_contours(&upright_font, gid, 10.0, [0.0, 0.0]).unwrap();
        let c_it = extract_glyph_contours(&italic_font, gid, 10.0, [0.0, 0.0]).unwrap();
        assert!(!c_up.is_empty());
        assert_eq!(c_up.len(), c_it.len());

        // Maximum X of the italicized 'H' at top of ascender must exceed upright 'H'
        let max_x_up = c_up
            .iter()
            .flat_map(|c| c.sample_polygon(8))
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let max_x_it = c_it
            .iter()
            .flat_map(|c| c.sample_polygon(8))
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_x_it > max_x_up + 0.5);
    }

    #[test]
    fn render_outline_text_wires_faces_holes_and_normals() {
        let Some(sys_font) = pick_outline_system_font() else {
            return;
        };

        // `"test"` has 4 glyphs ('t', 'e', 's', 't') where 'e' has an inner hole -> 4 planar faces!
        let opts = TextOptions::new(10.0).with_font(&sys_font);
        let faces = render_text_faces("test", &opts).unwrap();
        assert_eq!(faces.len(), 4);

        for f in &faces {
            assert!(!shape_is_null(f));
            assert!(shape_is_valid(f));
            let props = shape_surface_props(f).unwrap();
            assert!(props.mass > 0.1, "face must have positive area");

            let surf = face_geom_surface(f).unwrap();
            let n = geom_surface_normal(&surf, 0.0, 0.0).unwrap();
            let eff_z = if shape_orientation(f) == 1 {
                -n[2]
            } else {
                n[2]
            };
            assert!(
                (eff_z - 1.0).abs() < 1e-6,
                "every glyph face normal must point along +Z, got {eff_z}"
            );
        }

        // `'B'` has 1 outer contour and 2 inner holes -> 1 face with 3 wires!
        let b_faces = render_text_faces("B", &opts).unwrap();
        assert_eq!(b_faces.len(), 1);
        let b_wires = shape_explore(&b_faces[0], TOPABS_WIRE, TOPABS_SHAPE).unwrap();
        assert_eq!(compound_nb_children(&b_wires), 3);

        // `'i'` has 2 disjoint outer contours (stem + dot) -> 2 faces!
        let i_faces = render_text_faces("i", &opts).unwrap();
        assert_eq!(i_faces.len(), 2);

        // Wires rendering for `"OB"` -> 2 + 3 = 5 wires
        let ob_wires = render_text_wires("OB", &opts).unwrap();
        assert_eq!(ob_wires.len(), 5);
        for w in &ob_wires {
            assert!(!shape_is_null(w));
            assert!(shape_linear_props(w).unwrap().mass > 1.0);
        }
    }

    #[test]
    fn singleline_wires_and_outlined_fused_faces() {
        // Un-outlined singleline (`single_line_width == 0.0`) produces wires and 0 faces.
        let wire_opts = TextOptions::new(10.0).with_font("singleline");
        let comp = render_text_compound("test", &wire_opts).unwrap();
        assert!(!shape_is_null(&comp));
        let comp_faces = shape_explore(&comp, TOPABS_FACE, TOPABS_SHAPE).unwrap();
        let comp_wires = shape_explore(&comp, TOPABS_WIRE, TOPABS_SHAPE).unwrap();
        assert_eq!(compound_nb_children(&comp_faces), 0);
        assert!(compound_nb_children(&comp_wires) >= 4);

        // Outlined `"123"` at widths `0.4` and `1.0` merges strokes into 1 valid face per digit (3 faces).
        for width in [0.4, 1.0] {
            let outlined_opts = TextOptions::new(10.0)
                .with_font("singleline")
                .with_single_line_width(width);
            let digits_faces = render_text_faces("123", &outlined_opts).unwrap();
            assert_eq!(
                digits_faces.len(),
                3,
                "expected 3 merged digit faces at width {width}"
            );
            for f in &digits_faces {
                assert!(shape_is_valid(f));
                assert!(shape_surface_props(f).unwrap().mass > 0.5);
            }
        }

        // Wide singleline (`width = 6.0` at `font_size = 10.0`) fuses neighboring letters into 1 face.
        let wide_opts = TextOptions::new(10.0)
            .with_font("singleline")
            .with_single_line_width(6.0);
        let wide_faces = render_text_faces("fox", &wide_opts).unwrap();
        assert_eq!(wide_faces.len(), 1);
        assert!(shape_is_valid(&wide_faces[0]));
    }

    #[test]
    fn align_2d_and_text_on_arc_path() {
        let min_opts = TextOptions::new(10.0)
            .with_font("singleline")
            .with_align(Some(Align::Min), Some(Align::Max));
        let min_comp = render_text_compound("Hello", &min_opts).unwrap();
        let bbox = shape_bounding_box(&min_comp, true, 0.0).unwrap();
        assert!(!bbox.is_void);
        assert!(
            bbox.xmin.abs() < 1e-4,
            "Align::Min should place xmin at 0, got {}",
            bbox.xmin
        );
        assert!(
            bbox.ymax.abs() < 1e-4,
            "Align::Max should place ymax at 0, got {}",
            bbox.ymax
        );

        let center_opts = TextOptions::new(10.0)
            .with_font("singleline")
            .with_uniform_align(Align::Center);
        let center_comp = render_text_compound("Hello", &center_opts).unwrap();
        let cbbox = shape_bounding_box(&center_comp, true, 0.0).unwrap();
        assert!((0.5 * (cbbox.xmin + cbbox.xmax)).abs() < 1e-4);
        assert!((0.5 * (cbbox.ymin + cbbox.ymax)).abs() < 1e-4);

        // Place text along a semicircular arc edge of radius 40 in XY
        let arc = make_edge_circle(
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0],
            40.0,
            0.2,
            2.9,
        )
        .unwrap();
        let path_opts = TextOptions::new(8.0)
            .with_font("singleline")
            .with_single_line_width(0.3)
            .with_position_on_path(0.5);
        let on_arc = render_text_compound_on_path("test", &path_opts, Some(&arc)).unwrap();
        assert!(!shape_is_null(&on_arc));
        let arc_faces = shape_explore(&on_arc, TOPABS_FACE, TOPABS_SHAPE).unwrap();
        assert_eq!(compound_nb_children(&arc_faces), 4);
        for i in 0..4 {
            let f = compound_get_child(&arc_faces, i).unwrap();
            assert!(shape_is_valid(&f));
        }
    }

    #[test]
    fn occt_native_font_ffi_wrappers() {
        let path = find_font_path("singleline", FontStyle::Regular).expect("bundled path");
        let metrics = occt_font_metrics_by_path(&path, 0, 10.0).unwrap();
        assert!(metrics.ascender > 0.0);
        assert!(metrics.line_spacing > 0.0);
        assert!(metrics.point_size > 0.0);
        // Metrics must scale linearly with requested font size:
        let metrics_20 = occt_font_metrics_by_path(&path, 0, 20.0).unwrap();
        assert!((metrics_20.ascender - 2.0 * metrics.ascender).abs() < 1e-4);

        let glyph = occt_render_glyph_by_path(&path, 0, 10.0, 'A', false).unwrap();
        assert!(!shape_is_null(&glyph));
        let edges = shape_explore(&glyph, TOPABS_EDGE, TOPABS_SHAPE).unwrap();
        assert!(compound_nb_children(&edges) >= 2);

        let text_shape = occt_render_text_by_path(
            &path,
            0,
            10.0,
            "AB",
            (TextAlign::Center, TextAlign::Center),
            false,
        )
        .unwrap();
        assert!(!shape_is_null(&text_shape));
    }
}
