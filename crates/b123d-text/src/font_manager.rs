//! Font discovery, registration, aliasing, and style resolution backed by
//! [`fontdb`] and [`owned_ttf_parser`], porting upstream `build123d/text.py`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use b123d_core::enums::FontStyle;
use b123d_core::{B123dError, Result};
use fontdb::{Database, Family, Query, Source, Style, Weight};
use owned_ttf_parser::{name_id, PlatformId, RawFace, Tag};

/// Canonical family name of the bundled single-stroke font (`Relief SingleLine Clean`).
pub const BUNDLED_SINGLELINE_FONT_NAME: &str = "Relief SingleLine Clean";

/// Canonical alias mapped to [`BUNDLED_SINGLELINE_FONT_NAME`] (`"singleline"`).
pub const BUNDLED_SINGLELINE_ALIAS: &str = "singleline";

/// Embedded bytes of `ReliefSingleLineClean-Regular.otf` (SIL OFL 1.1).
pub const BUNDLED_SINGLELINE_FONT_DATA: &[u8] =
    include_bytes!("../assets/fonts/ReliefSingleLineClean-Regular.otf");

/// Macintosh Roman to Unicode code-point lookup table (matching `fontdb` / Apple `name` records).
#[rustfmt::skip]
const MAC_ROMAN_TO_UTF16: [u16; 256] = [
    0x0000, 0x0001, 0x0002, 0x0003, 0x0004, 0x0005, 0x0006, 0x0007,
    0x0008, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x000E, 0x000F,
    0x0010, 0x2318, 0x21E7, 0x2325, 0x2303, 0x0015, 0x0016, 0x0017,
    0x0018, 0x0019, 0x001A, 0x001B, 0x001C, 0x001D, 0x001E, 0x001F,
    0x0020, 0x0021, 0x0022, 0x0023, 0x0024, 0x0025, 0x0026, 0x0027,
    0x0028, 0x0029, 0x002A, 0x002B, 0x002C, 0x002D, 0x002E, 0x002F,
    0x0030, 0x0031, 0x0032, 0x0033, 0x0034, 0x0035, 0x0036, 0x0037,
    0x0038, 0x0039, 0x003A, 0x003B, 0x003C, 0x003D, 0x003E, 0x003F,
    0x0040, 0x0041, 0x0042, 0x0043, 0x0044, 0x0045, 0x0046, 0x0047,
    0x0048, 0x0049, 0x004A, 0x004B, 0x004C, 0x004D, 0x004E, 0x004F,
    0x0050, 0x0051, 0x0052, 0x0053, 0x0054, 0x0055, 0x0056, 0x0057,
    0x0058, 0x0059, 0x005A, 0x005B, 0x005C, 0x005D, 0x005E, 0x005F,
    0x0060, 0x0061, 0x0062, 0x0063, 0x0064, 0x0065, 0x0066, 0x0067,
    0x0068, 0x0069, 0x006A, 0x006B, 0x006C, 0x006D, 0x006E, 0x006F,
    0x0070, 0x0071, 0x0072, 0x0073, 0x0074, 0x0075, 0x0076, 0x0077,
    0x0078, 0x0079, 0x007A, 0x007B, 0x007C, 0x007D, 0x007E, 0x007F,
    0x00C4, 0x00C5, 0x00C7, 0x00C9, 0x00D1, 0x00D6, 0x00DC, 0x00E1,
    0x00E0, 0x00E2, 0x00E4, 0x00E3, 0x00E5, 0x00E7, 0x00E9, 0x00E8,
    0x00EA, 0x00EB, 0x00ED, 0x00EC, 0x00EE, 0x00EF, 0x00F1, 0x00F3,
    0x00F2, 0x00F4, 0x00F6, 0x00F5, 0x00FA, 0x00F9, 0x00FB, 0x00FC,
    0x2020, 0x00B0, 0x00A2, 0x00A3, 0x00A7, 0x2022, 0x00B6, 0x00DF,
    0x00AE, 0x00A9, 0x2122, 0x00B4, 0x00A8, 0x2260, 0x00C6, 0x00D8,
    0x221E, 0x00B1, 0x2264, 0x2265, 0x00A5, 0x00B5, 0x2202, 0x2211,
    0x220F, 0x03C0, 0x222B, 0x00AA, 0x00BA, 0x03A9, 0x00E6, 0x00F8,
    0x00BF, 0x00A1, 0x00AC, 0x221A, 0x0192, 0x2248, 0x2206, 0x00AB,
    0x00BB, 0x2026, 0x00A0, 0x00C0, 0x00C3, 0x00D5, 0x0152, 0x0153,
    0x2013, 0x2014, 0x201C, 0x201D, 0x2018, 0x2019, 0x00F7, 0x25CA,
    0x00FF, 0x0178, 0x2044, 0x20AC, 0x2039, 0x203A, 0xFB01, 0xFB02,
    0x2021, 0x00B7, 0x201A, 0x201E, 0x2030, 0x00C2, 0x00CA, 0x00C1,
    0x00CB, 0x00C8, 0x00CD, 0x00CE, 0x00CF, 0x00CC, 0x00D3, 0x00D4,
    0xF8FF, 0x00D2, 0x00DA, 0x00DB, 0x00D9, 0x0131, 0x02C6, 0x02DC,
    0x00AF, 0x02D8, 0x02D9, 0x02DA, 0x00B8, 0x02DD, 0x02DB, 0x02C7,
];

/// Summary of an available font family and its registered [`FontStyle`] aspects.
///
/// Mirrors upstream `build123d.text.FontInfo`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct FontInfo {
    /// Registered font family/subfamily name.
    pub name: String,
    /// Available styles (`Regular`, `Bold`, `Italic`, `BoldItalic`) in canonical order.
    pub styles: Vec<FontStyle>,
}

impl FontInfo {
    /// Creates a new [`FontInfo`].
    #[inline]
    pub fn new(name: impl Into<String>, styles: Vec<FontStyle>) -> Self {
        Self {
            name: name.into(),
            styles,
        }
    }

    /// Returns `true` if `style` is directly available for this font.
    #[inline]
    pub fn has_style(&self, style: FontStyle) -> bool {
        self.styles.contains(&style)
    }
}

fn font_style_upper_name(style: FontStyle) -> &'static str {
    match style {
        FontStyle::Regular => "REGULAR",
        FontStyle::Bold => "BOLD",
        FontStyle::Italic => "ITALIC",
        FontStyle::BoldItalic => "BOLDITALIC",
    }
}

impl fmt::Display for FontInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Font(name={:?}, styles=(", self.name)?;
        for (idx, s) in self.styles.iter().enumerate() {
            if idx > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{:?}", font_style_upper_name(*s))?;
            if self.styles.len() == 1 {
                write!(f, ",")?;
            }
        }
        write!(f, "))")
    }
}

impl fmt::Debug for FontInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Metadata extracted for a single font face or named variable-font instance.
///
/// Mirrors the `Font_SystemFont` records created by upstream `FontManager._get_font_faces`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtractedFontFace {
    /// Resolved build123d font name (e.g. `"Avenir Black"` or `"Arial"`).
    pub name: String,
    /// Style aspect (`Regular`, `Bold`, `Italic`, `BoldItalic`).
    pub style: FontStyle,
    /// 0-based face index inside a font collection (`.ttc` / `.otc`).
    pub face_index: u32,
    /// 1-based named variable-font instance index (`0` for the base face).
    pub instance_index: u32,
    /// Variable-font axis coordinates `(axis_tag, value)` for named instances.
    pub variations: Vec<(Tag, f32)>,
    /// Whether this face is a single-stroke (centerline / engraving) font.
    pub is_single_stroke: bool,
}

impl ExtractedFontFace {
    /// Returns the packed FreeType / OCCT face identifier `face_index | (instance_index << 16)`.
    #[inline]
    pub const fn occt_face_id(&self) -> i32 {
        (self.face_index as i32) | ((self.instance_index as i32) << 16)
    }
}

/// Fully resolved font ready for shaping (`rustybuzz`), outline extraction
/// (`owned_ttf_parser`), or OCCT `Font_BRepFont` rendering.
#[derive(Clone)]
pub struct ResolvedFont {
    /// Resolved font family/face name.
    pub name: String,
    /// Backing path on disk if available.
    pub path: Option<PathBuf>,
    /// Shared raw font file bytes.
    pub data: Arc<[u8]>,
    /// 0-based face index in a TrueType/OpenType collection.
    pub face_index: u32,
    /// 1-based named variable-font instance index (`0` if base face).
    pub instance_index: u32,
    /// Variable-font axis coordinates `(axis_tag, value)` for named instances.
    pub variations: Vec<(Tag, f32)>,
    /// Style originally requested by the caller.
    pub requested_style: FontStyle,
    /// Closest available style matched on this font family.
    pub matched_style: FontStyle,
    /// Whether synthetic oblique shear should be applied during glyph outlining
    /// (true when `Italic` or `BoldItalic` was requested on an upright-only family).
    pub synthetic_italic: bool,
    /// Whether this font is a single-stroke (centerline / engraving) font.
    pub is_single_stroke: bool,
    /// True if the requested family name did not exist and a fallback family was used.
    pub is_fallback: bool,
}

impl ResolvedFont {
    /// Returns the packed FreeType / OCCT face identifier `face_index | (instance_index << 16)`.
    #[inline]
    pub const fn occt_face_id(&self) -> i32 {
        (self.face_index as i32) | ((self.instance_index as i32) << 16)
    }
}

impl fmt::Debug for ResolvedFont {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedFont")
            .field("name", &self.name)
            .field("path", &self.path)
            .field("data_len", &self.data.len())
            .field("face_index", &self.face_index)
            .field("instance_index", &self.instance_index)
            .field("requested_style", &self.requested_style)
            .field("matched_style", &self.matched_style)
            .field("synthetic_italic", &self.synthetic_italic)
            .field("is_single_stroke", &self.is_single_stroke)
            .field("is_fallback", &self.is_fallback)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Low-level OpenType `name` + `fvar` parser matching upstream `text.py`
// ---------------------------------------------------------------------------

fn decode_otf_name(record: &owned_ttf_parser::name::Name<'_>) -> Option<String> {
    if record.is_unicode() {
        let (pairs, rem) = record.name.as_chunks::<2>();
        if !rem.is_empty() {
            return None;
        }
        let units: Vec<u16> = pairs
            .iter()
            .map(|&[hi, lo]| u16::from_be_bytes([hi, lo]))
            .collect();
        String::from_utf16(&units).ok()
    } else if record.platform_id == PlatformId::Macintosh && record.encoding_id == 0 {
        let units: Vec<u16> = record
            .name
            .iter()
            .map(|&b| MAC_ROMAN_TO_UTF16[b as usize])
            .collect();
        String::from_utf16(&units).ok()
    } else {
        None
    }
}

struct FvarNamedInstance {
    subfamily_name_id: u16,
    coords: Vec<(Tag, f32)>,
}

/// Parses OpenType `fvar` v1.0 named `InstanceRecord` entries directly from raw table bytes.
///
/// Supports `axisCount == 0` (synthetic test tables as in upstream `test_text.py`) as well
/// as full multi-axis variable fonts.
fn parse_fvar_named_instances(fvar_bytes: &[u8]) -> Vec<FvarNamedInstance> {
    if fvar_bytes.len() < 16 {
        return Vec::new();
    }
    let version = u32::from_be_bytes([fvar_bytes[0], fvar_bytes[1], fvar_bytes[2], fvar_bytes[3]]);
    if version != 0x0001_0000 {
        return Vec::new();
    }
    let axes_offset = u16::from_be_bytes([fvar_bytes[4], fvar_bytes[5]]) as usize;
    let axis_count = u16::from_be_bytes([fvar_bytes[8], fvar_bytes[9]]) as usize;
    let axis_size = u16::from_be_bytes([fvar_bytes[10], fvar_bytes[11]]) as usize;
    let instance_count = u16::from_be_bytes([fvar_bytes[12], fvar_bytes[13]]) as usize;
    let instance_size = u16::from_be_bytes([fvar_bytes[14], fvar_bytes[15]]) as usize;

    if instance_count == 0 || (axis_count > 0 && axis_size < 20) {
        return Vec::new();
    }
    let min_inst_size = 4usize.saturating_add(axis_count.saturating_mul(4));
    if instance_size < min_inst_size {
        return Vec::new();
    }

    let mut axis_tags = Vec::with_capacity(axis_count);
    for a in 0..axis_count {
        let off = match axes_offset.checked_add(a.saturating_mul(axis_size)) {
            Some(v) if v + 4 <= fvar_bytes.len() => v,
            _ => return Vec::new(),
        };
        axis_tags.push(Tag::from_bytes(&[
            fvar_bytes[off],
            fvar_bytes[off + 1],
            fvar_bytes[off + 2],
            fvar_bytes[off + 3],
        ]));
    }

    let instances_start = match axes_offset.checked_add(axis_count.saturating_mul(axis_size)) {
        Some(v) => v,
        None => return Vec::new(),
    };

    let mut out = Vec::with_capacity(instance_count);
    for i in 0..instance_count {
        let base = match instances_start.checked_add(i.saturating_mul(instance_size)) {
            Some(v) if v + min_inst_size <= fvar_bytes.len() => v,
            _ => break,
        };
        let subfamily_name_id = u16::from_be_bytes([fvar_bytes[base], fvar_bytes[base + 1]]);
        let mut coords = Vec::with_capacity(axis_count);
        for (a, &tag) in axis_tags.iter().enumerate() {
            let coff = base + 4 + a * 4;
            let raw_fixed = i32::from_be_bytes([
                fvar_bytes[coff],
                fvar_bytes[coff + 1],
                fvar_bytes[coff + 2],
                fvar_bytes[coff + 3],
            ]);
            coords.push((tag, raw_fixed as f32 / 65536.0));
        }
        out.push(FvarNamedInstance {
            subfamily_name_id,
            coords,
        });
    }
    out
}

/// Classifies `(family, subfamily)` into `(font_name, FontStyle)` following upstream
/// `FontManager._get_font_faces` rules verbatim (`text.py` lines 295-321).
pub fn classify_family_and_subfamily(family: &str, subfamily: &str) -> (String, FontStyle) {
    let mut labels: Vec<&str> = subfamily.split_whitespace().collect();
    let has_regular = labels.contains(&"Regular");
    let has_bold = labels.contains(&"Bold");
    let has_italic = labels.contains(&"Italic");
    let has_oblique = labels.contains(&"Oblique");

    let style = if has_bold {
        labels.retain(|&l| !matches!(l, "Bold" | "Italic" | "Oblique"));
        if has_italic || has_oblique {
            FontStyle::BoldItalic
        } else {
            FontStyle::Bold
        }
    } else if has_italic || has_oblique {
        labels.retain(|&l| !matches!(l, "Italic" | "Oblique"));
        FontStyle::Italic
    } else {
        if has_regular {
            labels.clear();
        }
        FontStyle::Regular
    };

    let rem = labels.join(" ");
    let font_name = if rem.is_empty() {
        family.trim().to_owned()
    } else {
        format!("{} {}", family.trim(), rem).trim().to_owned()
    };
    (font_name, style)
}

/// Extracts all faces (including collection entries and named variable-font instances)
/// from raw TTF/OTF/TTC bytes, following upstream `FontManager._get_font_faces`.
pub fn extract_font_faces_from_bytes(
    data: &[u8],
    force_single_stroke: bool,
) -> Result<Vec<ExtractedFontFace>> {
    let count = owned_ttf_parser::fonts_in_collection(data).unwrap_or(1);
    let mut extracted = Vec::new();

    for face_index in 0..count {
        let raw_face = RawFace::parse(data, face_index)
            .map_err(|e| B123dError::invalid_argument(format!("malformed font face: {e}")))?;
        // Also validate required tables (`head`, `hhea`, `maxp`) via `Face::parse`.
        let _ = owned_ttf_parser::Face::parse(data, face_index)
            .map_err(|e| B123dError::invalid_argument(format!("invalid font tables: {e}")))?;

        let Some(name_bytes) = raw_face.table(Tag::from_bytes(b"name")) else {
            continue;
        };
        let Some(name_table) = owned_ttf_parser::name::Table::parse(name_bytes) else {
            continue;
        };

        let mut family = String::new();
        let mut sub = String::new();
        let mut preferred = String::new();
        let mut preferred_sub = String::new();

        for rec in name_table.names {
            let Some(val) = decode_otf_name(&rec) else {
                continue;
            };
            if rec.name_id == name_id::FAMILY && family.is_empty() {
                family = val;
            } else if rec.name_id == name_id::SUBFAMILY && sub.is_empty() {
                sub = val;
            } else if rec.name_id == name_id::TYPOGRAPHIC_FAMILY && preferred.is_empty() {
                preferred = val;
            } else if rec.name_id == name_id::TYPOGRAPHIC_SUBFAMILY && preferred_sub.is_empty() {
                preferred_sub = val;
            }
        }

        if !preferred.is_empty() {
            family = preferred;
            if !preferred_sub.is_empty() {
                sub = preferred_sub;
            }
        }

        if family.trim().is_empty() {
            continue;
        }

        struct PendingStyle {
            instance_index: u32,
            subfamily: String,
            variations: Vec<(Tag, f32)>,
        }

        let mut styles = vec![PendingStyle {
            instance_index: 0,
            subfamily: sub,
            variations: Vec::new(),
        }];

        if let Some(fvar_bytes) = raw_face.table(Tag::from_bytes(b"fvar")) {
            for (idx, inst) in parse_fvar_named_instances(fvar_bytes)
                .into_iter()
                .enumerate()
            {
                let instance_num = (idx + 1) as u32;
                for rec in name_table.names {
                    if rec.name_id != inst.subfamily_name_id {
                        continue;
                    }
                    if let Some(inst_name) = decode_otf_name(&rec) {
                        styles.push(PendingStyle {
                            instance_index: instance_num,
                            subfamily: inst_name,
                            variations: inst.coords,
                        });
                        break;
                    }
                }
            }
        }

        for item in styles {
            let (font_name, style) = classify_family_and_subfamily(&family, &item.subfamily);
            if font_name.is_empty() {
                continue;
            }
            let auto_olf = font_name.to_ascii_lowercase().starts_with("olf ");
            extracted.push(ExtractedFontFace {
                name: font_name,
                style,
                face_index,
                instance_index: item.instance_index,
                variations: item.variations,
                is_single_stroke: force_single_stroke || auto_olf,
            });
        }
    }

    if extracted.is_empty() {
        return Err(B123dError::invalid_argument(
            "font contains no readable family names",
        ));
    }
    Ok(extracted)
}

// ---------------------------------------------------------------------------
// Internal FontRegistry + OnceLock global cache
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct RegisteredAspect {
    path: Option<PathBuf>,
    data: Option<Arc<[u8]>>,
    face_index: u32,
    instance_index: u32,
    variations: Vec<(Tag, f32)>,
    is_single_stroke: bool,
}

#[derive(Clone, Default)]
struct RegisteredFamily {
    name: String,
    aspects: HashMap<FontStyle, RegisteredAspect>,
}

struct FontRegistry {
    db: Database,
    /// Explicit / custom registered faces (keyed by exact display name, e.g. `"Relief SingleLine Clean"`).
    custom_families: BTreeMap<String, RegisteredFamily>,
    /// Case-folded alias lookup (`"singleline"` -> `"Relief SingleLine Clean"`).
    aliases: HashMap<String, String>,
    /// Cached file bytes by canonical/normalized path so repeated shapings avoid disk reads.
    file_cache: HashMap<PathBuf, Arc<[u8]>>,
}

impl FontRegistry {
    fn new_empty() -> Self {
        Self {
            db: Database::new(),
            custom_families: BTreeMap::new(),
            aliases: HashMap::new(),
            file_cache: HashMap::new(),
        }
    }

    fn init_bundled(&mut self) {
        let bundled_path = ensure_bundled_singleline_path();
        if let Some(ref p) = bundled_path {
            let _ = self.register_font_file(p, false, true);
        } else {
            let _ = self.register_font_bytes(
                Arc::from(BUNDLED_SINGLELINE_FONT_DATA),
                None,
                false,
                true,
            );
        }
        self.add_alias(BUNDLED_SINGLELINE_ALIAS, BUNDLED_SINGLELINE_FONT_NAME);
    }

    fn init_default_with_system_fonts() -> Self {
        let mut reg = Self::new_empty();
        reg.db.load_system_fonts();
        reg.init_bundled();
        reg
    }

    fn add_alias(&mut self, alias: impl Into<String>, target: impl Into<String>) {
        self.aliases
            .insert(alias.into().to_ascii_lowercase(), target.into());
    }

    fn resolve_alias<'a>(&'a self, name: &'a str) -> &'a str {
        self.aliases
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
            .unwrap_or(name)
    }

    fn clear(&mut self) {
        self.db = Database::new();
        self.custom_families.clear();
        self.aliases.clear();
        self.file_cache.clear();
    }

    fn load_cached_bytes(&mut self, path: &Path) -> Result<Arc<[u8]>> {
        if let Some(cached) = self.file_cache.get(path) {
            return Ok(Arc::clone(cached));
        }
        let bytes = std::fs::read(path)?;
        let arc: Arc<[u8]> = Arc::from(bytes);
        self.file_cache.insert(path.to_path_buf(), Arc::clone(&arc));
        Ok(arc)
    }

    fn register_font_bytes(
        &mut self,
        data: Arc<[u8]>,
        path: Option<PathBuf>,
        override_existing: bool,
        single_stroke: bool,
    ) -> Vec<String> {
        let Ok(faces) = extract_font_faces_from_bytes(&data, single_stroke) else {
            return Vec::new();
        };

        if let Some(ref p) = path {
            let _ = self.db.load_font_file(p);
        } else {
            self.db.load_font_data(data.to_vec());
        }

        let mut names = Vec::with_capacity(faces.len());
        for face in faces {
            names.push(face.name.clone());
            let entry = self
                .custom_families
                .entry(face.name.clone())
                .or_insert_with(|| RegisteredFamily {
                    name: face.name.clone(),
                    aspects: HashMap::new(),
                });
            if override_existing || !entry.aspects.contains_key(&face.style) {
                entry.aspects.insert(
                    face.style,
                    RegisteredAspect {
                        path: path.clone(),
                        data: Some(Arc::clone(&data)),
                        face_index: face.face_index,
                        instance_index: face.instance_index,
                        variations: face.variations,
                        is_single_stroke: face.is_single_stroke,
                    },
                );
            }
        }
        names
    }

    fn register_font_file(
        &mut self,
        path: &Path,
        override_existing: bool,
        single_stroke: bool,
    ) -> Result<Vec<String>> {
        // Upstream `test_register_missing_font`: missing file is an I/O error;
        // upstream `test_register_corrupt_font`: malformed file logs/returns `[]`.
        let bytes = std::fs::read(path)?;
        let arc: Arc<[u8]> = Arc::from(bytes);
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.file_cache.insert(canonical.clone(), Arc::clone(&arc));
        Ok(self.register_font_bytes(arc, Some(canonical), override_existing, single_stroke))
    }

    fn available_fonts(&self) -> Vec<FontInfo> {
        let mut map: BTreeMap<String, BTreeSet<u8>> = BTreeMap::new();

        for face in self.db.faces() {
            let style = fontdb_face_to_style(face);
            for (fam, _) in &face.families {
                let trimmed = fam.trim();
                if !trimmed.is_empty() {
                    map.entry(trimmed.to_owned())
                        .or_default()
                        .insert(style_rank(style));
                }
            }
        }

        for (name, fam) in &self.custom_families {
            let set = map.entry(name.clone()).or_default();
            for &st in fam.aspects.keys() {
                set.insert(style_rank(st));
            }
        }

        map.into_iter()
            .map(|(name, ranks)| {
                let styles = ranks.into_iter().map(rank_to_style).collect();
                FontInfo { name, styles }
            })
            .collect()
    }

    fn check_font(&mut self, path: &Path) -> Option<FontInfo> {
        if !path.is_file() {
            return None;
        }
        let data = self.load_cached_bytes(path).ok()?;
        let faces = extract_font_faces_from_bytes(&data, false).ok()?;
        let first_name = faces.first()?.name.clone();
        let mut ranks = BTreeSet::new();
        for f in &faces {
            if f.name == first_name {
                ranks.insert(style_rank(f.style));
            }
        }
        Some(FontInfo {
            name: first_name,
            styles: ranks.into_iter().map(rank_to_style).collect(),
        })
    }

    fn find_in_custom(
        &mut self,
        query_name: &str,
        requested_style: FontStyle,
    ) -> Option<ResolvedFont> {
        let fam = self
            .custom_families
            .get(query_name)
            .or_else(|| {
                self.custom_families
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(query_name))
                    .map(|(_, v)| v)
            })?
            .clone();

        let matched_style =
            choose_best_available_style(requested_style, |st| fam.aspects.contains_key(&st))?;
        let aspect = fam.aspects.get(&matched_style)?;

        let data = if let Some(ref d) = aspect.data {
            Arc::clone(d)
        } else {
            let p = aspect.path.as_deref()?;
            self.load_cached_bytes(p).ok()?
        };

        let synthetic_italic = wants_italic(requested_style) && !wants_italic(matched_style);

        Some(ResolvedFont {
            name: fam.name,
            path: aspect.path.clone(),
            data,
            face_index: aspect.face_index,
            instance_index: aspect.instance_index,
            variations: aspect.variations.clone(),
            requested_style,
            matched_style,
            synthetic_italic,
            is_single_stroke: aspect.is_single_stroke,
            is_fallback: false,
        })
    }

    fn find_in_fontdb(
        &mut self,
        query_name: &str,
        requested_style: FontStyle,
    ) -> Option<ResolvedFont> {
        // Resolve exact case-sensitive or case-insensitive family name present in `fontdb`.
        let matched_family_name = self
            .db
            .faces()
            .flat_map(|f| f.families.iter().map(|(n, _)| n.as_str()))
            .find(|&n| n == query_name)
            .or_else(|| {
                self.db
                    .faces()
                    .flat_map(|f| f.families.iter().map(|(n, _)| n.as_str()))
                    .find(|&n| n.eq_ignore_ascii_case(query_name))
            })
            .map(str::to_owned);

        if let Some(family_name) = matched_family_name {
            let (weight, style) = style_to_fontdb_query(requested_style);
            let families = [Family::Name(family_name.as_str())];
            let query = Query {
                families: &families,
                weight,
                stretch: fontdb::Stretch::Normal,
                style,
            };
            if let Some(id) = self.db.query(&query) {
                return self.resolved_from_fontdb_id(id, &family_name, requested_style, false);
            }
        }

        // Secondary check: caller may pass a subfamily-qualified name such as `"Arial Black"`
        // or PostScript name (`"ArialMT"`, `"Helvetica-Bold"`).
        let candidate_id = self
            .db
            .faces()
            .find(|f| f.post_script_name.eq_ignore_ascii_case(query_name))
            .map(|f| {
                (
                    f.id,
                    f.families
                        .first()
                        .map(|(n, _)| n.clone())
                        .unwrap_or_else(|| query_name.to_owned()),
                )
            });
        if let Some((id, fam_name)) = candidate_id {
            return self.resolved_from_fontdb_id(id, &fam_name, requested_style, false);
        }

        // Scan files whose family prefix matches `query_name` (e.g. `"Helvetica Neue Light"`
        // where family is `"Helvetica Neue"`).
        let prefix_sources: Vec<(PathBuf, u32)> = self
            .db
            .faces()
            .filter(|f| {
                f.families.iter().any(|(fam, _)| {
                    query_name.len() > fam.len()
                        && query_name
                            .get(..fam.len())
                            .is_some_and(|p| p.eq_ignore_ascii_case(fam))
                        && query_name.as_bytes().get(fam.len()) == Some(&b' ')
                })
            })
            .filter_map(|f| source_to_path(&f.source).map(|p| (p, f.index)))
            .collect();

        for (path, _) in prefix_sources {
            if let Ok(data) = self.load_cached_bytes(&path) {
                if let Ok(extracted) = extract_font_faces_from_bytes(&data, false) {
                    let matching: Vec<_> = extracted
                        .into_iter()
                        .filter(|ef| ef.name.eq_ignore_ascii_case(query_name))
                        .collect();
                    if !matching.is_empty() {
                        let best = choose_best_available_style(requested_style, |st| {
                            matching.iter().any(|m| m.style == st)
                        })
                        .and_then(|st| matching.iter().find(|m| m.style == st))
                        .unwrap_or(&matching[0]);
                        let synthetic_italic =
                            wants_italic(requested_style) && !wants_italic(best.style);
                        return Some(ResolvedFont {
                            name: best.name.clone(),
                            path: Some(path),
                            data,
                            face_index: best.face_index,
                            instance_index: best.instance_index,
                            variations: best.variations.clone(),
                            requested_style,
                            matched_style: best.style,
                            synthetic_italic,
                            is_single_stroke: best.is_single_stroke,
                            is_fallback: false,
                        });
                    }
                }
            }
        }

        None
    }

    fn resolved_from_fontdb_id(
        &mut self,
        id: fontdb::ID,
        display_name: &str,
        requested_style: FontStyle,
        is_fallback: bool,
    ) -> Option<ResolvedFont> {
        let info = self.db.face(id)?.clone();
        let matched_style = fontdb_face_to_style(&info);
        let path = source_to_path(&info.source);

        let data = if let Some(ref p) = path {
            self.load_cached_bytes(p).ok()?
        } else {
            self.db
                .with_face_data(id, |slice, _| Arc::<[u8]>::from(slice))?
        };

        let synthetic_italic = wants_italic(requested_style) && !wants_italic(matched_style);
        let auto_olf = display_name.to_ascii_lowercase().starts_with("olf ");

        Some(ResolvedFont {
            name: display_name.to_owned(),
            path,
            data,
            face_index: info.index,
            instance_index: 0,
            variations: Vec::new(),
            requested_style,
            matched_style,
            synthetic_italic,
            is_single_stroke: auto_olf,
            is_fallback,
        })
    }

    fn find_font(&mut self, name: &str, style: FontStyle) -> Option<ResolvedFont> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }

        // Support passing a direct `.ttf`/`.otf`/`.ttc` file path as `name`.
        let as_path = Path::new(trimmed);
        if as_path.is_file() {
            if let Ok(resolved) = self.resolve_explicit_path(as_path, None, style) {
                return Some(resolved);
            }
        }

        let target = self.resolve_alias(trimmed).to_owned();
        if let Some(custom) = self.find_in_custom(&target, style) {
            return Some(custom);
        }
        self.find_in_fontdb(&target, style)
    }

    fn resolve_explicit_path(
        &mut self,
        path: &Path,
        preferred_name: Option<&str>,
        requested_style: FontStyle,
    ) -> Result<ResolvedFont> {
        if !path.exists() {
            return Err(B123dError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("font file not found: '{}'", path.display()),
            )));
        }
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let data = self.load_cached_bytes(&canonical)?;
        let faces = extract_font_faces_from_bytes(&data, false)?;

        // Filter by `preferred_name` if it matches any face in the file.
        let pool: Vec<&ExtractedFontFace> = if let Some(pref) = preferred_name {
            let filtered: Vec<_> = faces
                .iter()
                .filter(|f| f.name.eq_ignore_ascii_case(pref))
                .collect();
            if filtered.is_empty() {
                faces.iter().collect()
            } else {
                filtered
            }
        } else {
            faces.iter().collect()
        };

        let chosen =
            choose_best_available_style(requested_style, |st| pool.iter().any(|f| f.style == st))
                .and_then(|st| pool.iter().find(|f| f.style == st).copied())
                .unwrap_or(pool[0]);

        let synthetic_italic = wants_italic(requested_style) && !wants_italic(chosen.style);

        Ok(ResolvedFont {
            name: chosen.name.clone(),
            path: Some(canonical),
            data,
            face_index: chosen.face_index,
            instance_index: chosen.instance_index,
            variations: chosen.variations.clone(),
            requested_style,
            matched_style: chosen.style,
            synthetic_italic,
            is_single_stroke: chosen.is_single_stroke,
            is_fallback: false,
        })
    }

    fn resolve_with_fallback(
        &mut self,
        font: &str,
        font_path: Option<&Path>,
        style: FontStyle,
        allow_fallback: bool,
    ) -> Result<ResolvedFont> {
        if let Some(p) = font_path {
            return self.resolve_explicit_path(p, Some(font), style);
        }
        if let Some(found) = self.find_font(font, style) {
            return Ok(found);
        }
        if !allow_fallback {
            return Err(B123dError::invalid_argument(format!(
                "font {font:?} (style {style:?}) not found"
            )));
        }

        const FALLBACK_CANDIDATES: &[&str] = &[
            "Arial",
            "Helvetica",
            "Helvetica Neue",
            "Liberation Sans",
            "DejaVu Sans",
            "Noto Sans",
            "Menlo",
            BUNDLED_SINGLELINE_FONT_NAME,
        ];
        for &candidate in FALLBACK_CANDIDATES {
            if let Some(mut resolved) = self.find_font(candidate, style) {
                resolved.is_fallback = true;
                return Ok(resolved);
            }
        }

        // Last resort: pick the first available face in `fontdb`.
        let first_opt = self.db.faces().next().cloned();
        if let Some(first_info) = first_opt {
            let fam_name = first_info
                .families
                .first()
                .map(|(n, _)| n.clone())
                .unwrap_or_else(|| first_info.post_script_name.clone());
            if let Some(resolved) =
                self.resolved_from_fontdb_id(first_info.id, &fam_name, style, true)
            {
                return Ok(resolved);
            }
        }

        Err(B123dError::invalid_argument(format!(
            "no fonts available to resolve {font:?}"
        )))
    }
}

fn ensure_bundled_singleline_path() -> Option<PathBuf> {
    let manifest_rel = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets/fonts/ReliefSingleLineClean-Regular.otf");
    if manifest_rel.is_file() {
        return Some(std::fs::canonicalize(&manifest_rel).unwrap_or(manifest_rel));
    }

    // Materialize embedded bundled font into system temp dir so path-based APIs
    // (`find_font_path`, OCCT `font_render_text_by_path`) always have a real file.
    let cache_dir = std::env::temp_dir().join("b123d_text_bundled_fonts");
    let target = cache_dir.join("ReliefSingleLineClean-Regular.otf");
    let needs_write = match std::fs::metadata(&target) {
        Ok(meta) => meta.len() != BUNDLED_SINGLELINE_FONT_DATA.len() as u64,
        Err(_) => true,
    };
    if needs_write {
        std::fs::create_dir_all(&cache_dir).ok()?;
        std::fs::write(&target, BUNDLED_SINGLELINE_FONT_DATA).ok()?;
    }
    Some(target)
}

fn source_to_path(source: &Source) -> Option<PathBuf> {
    match source {
        Source::File(p) => Some(p.clone()),
        Source::SharedFile(p, _) => Some(p.clone()),
        Source::Binary(_) => None,
    }
}

const fn style_rank(style: FontStyle) -> u8 {
    match style {
        FontStyle::Regular => 0,
        FontStyle::Bold => 1,
        FontStyle::Italic => 2,
        FontStyle::BoldItalic => 3,
    }
}

const fn rank_to_style(rank: u8) -> FontStyle {
    match rank {
        0 => FontStyle::Regular,
        1 => FontStyle::Bold,
        2 => FontStyle::Italic,
        _ => FontStyle::BoldItalic,
    }
}

const fn wants_italic(style: FontStyle) -> bool {
    matches!(style, FontStyle::Italic | FontStyle::BoldItalic)
}

fn fontdb_face_to_style(face: &fontdb::FaceInfo) -> FontStyle {
    let is_bold = face.weight.0 >= 600;
    let is_italic = matches!(face.style, Style::Italic | Style::Oblique);
    match (is_bold, is_italic) {
        (false, false) => FontStyle::Regular,
        (true, false) => FontStyle::Bold,
        (false, true) => FontStyle::Italic,
        (true, true) => FontStyle::BoldItalic,
    }
}

const fn style_to_fontdb_query(style: FontStyle) -> (Weight, Style) {
    match style {
        FontStyle::Regular => (Weight::NORMAL, Style::Normal),
        FontStyle::Bold => (Weight::BOLD, Style::Normal),
        FontStyle::Italic => (Weight::NORMAL, Style::Italic),
        FontStyle::BoldItalic => (Weight::BOLD, Style::Italic),
    }
}

fn choose_best_available_style(
    requested: FontStyle,
    mut has: impl FnMut(FontStyle) -> bool,
) -> Option<FontStyle> {
    let pref: [FontStyle; 4] = match requested {
        FontStyle::Regular => [
            FontStyle::Regular,
            FontStyle::Bold,
            FontStyle::Italic,
            FontStyle::BoldItalic,
        ],
        FontStyle::Bold => [
            FontStyle::Bold,
            FontStyle::Regular,
            FontStyle::BoldItalic,
            FontStyle::Italic,
        ],
        FontStyle::Italic => [
            FontStyle::Italic,
            FontStyle::Regular,
            FontStyle::BoldItalic,
            FontStyle::Bold,
        ],
        FontStyle::BoldItalic => [
            FontStyle::BoldItalic,
            FontStyle::Bold,
            FontStyle::Italic,
            FontStyle::Regular,
        ],
    };
    pref.into_iter().find(|&s| has(s))
}

static GLOBAL_FONT_REGISTRY: OnceLock<Mutex<FontRegistry>> = OnceLock::new();

fn global_registry() -> &'static Mutex<FontRegistry> {
    GLOBAL_FONT_REGISTRY.get_or_init(|| Mutex::new(FontRegistry::init_default_with_system_fonts()))
}

enum RegistryBacking {
    Global,
    Isolated(Arc<Mutex<FontRegistry>>),
}

impl Clone for RegistryBacking {
    fn clone(&self) -> Self {
        match self {
            Self::Global => Self::Global,
            Self::Isolated(arc) => Self::Isolated(Arc::clone(arc)),
        }
    }
}

/// Thread-safe font manager backed by [`fontdb`] and a lazily initialized global
/// `OnceLock<Mutex<...>>` registry (or an isolated local registry for deterministic testing).
///
/// Mirrors upstream `build123d.text.FontManager`.
#[derive(Clone)]
pub struct FontManager {
    backing: RegistryBacking,
}

impl Default for FontManager {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for FontManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let is_global = matches!(self.backing, RegistryBacking::Global);
        f.debug_struct("FontManager")
            .field("is_global", &is_global)
            .finish()
    }
}

impl FontManager {
    /// Returns a handle to the shared global [`FontManager`] (initializing system fonts
    /// and the bundled `"singleline"` font on first access).
    #[inline]
    pub fn new() -> Self {
        let _ = global_registry();
        Self {
            backing: RegistryBacking::Global,
        }
    }

    /// Alias for [`Self::new`].
    #[inline]
    pub fn global() -> Self {
        Self::new()
    }

    /// Creates a clean, empty isolated [`FontManager`] instance (without scanning system
    /// fonts), useful for deterministic unit tests that mutate or clear the font database.
    pub fn isolated() -> Self {
        Self {
            backing: RegistryBacking::Isolated(Arc::new(Mutex::new(FontRegistry::new_empty()))),
        }
    }

    /// Creates an isolated [`FontManager`] preloaded only with the bundled
    /// `"Relief SingleLine Clean"` (`"singleline"`) font.
    pub fn isolated_with_bundled() -> Self {
        let mut reg = FontRegistry::new_empty();
        reg.init_bundled();
        Self {
            backing: RegistryBacking::Isolated(Arc::new(Mutex::new(reg))),
        }
    }

    fn with_registry<T>(&self, f: impl FnOnce(&mut FontRegistry) -> T) -> T {
        let mutex = match &self.backing {
            RegistryBacking::Global => global_registry(),
            RegistryBacking::Isolated(local) => local.as_ref(),
        };
        let mut guard = mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        f(&mut guard)
    }

    /// Lists all available font families and their supported [`FontStyle`] aspects,
    /// sorted lexicographically by font name.
    pub fn available_fonts(&self) -> Vec<FontInfo> {
        self.with_registry(|reg| reg.available_fonts())
    }

    /// Checks whether `path` points to a valid font file and returns its primary [`FontInfo`].
    pub fn check_font(&self, path: impl AsRef<Path>) -> Option<FontInfo> {
        let p = path.as_ref();
        self.with_registry(|reg| reg.check_font(p))
    }

    /// Finds a font by family/subfamily `name` (or registered alias) and [`FontStyle`].
    pub fn find_font(&self, name: &str, style: FontStyle) -> Option<ResolvedFont> {
        self.with_registry(|reg| reg.find_font(name, style))
    }

    /// Finds the on-disk file path of `name` with [`FontStyle`], returning `None` if
    /// the font is not installed or is purely in-memory.
    pub fn find_font_path(&self, name: &str, style: FontStyle) -> Option<PathBuf> {
        self.find_font(name, style).and_then(|f| f.path)
    }

    /// Resolves a font by explicit `font_path` or family `font` + `style`, falling back
    /// to available system/bundled fonts if `font_path` is `None` and `font` is missing.
    pub fn resolve_font(
        &self,
        font: &str,
        font_path: Option<&Path>,
        style: FontStyle,
    ) -> Result<ResolvedFont> {
        self.with_registry(|reg| reg.resolve_with_fallback(font, font_path, style, true))
    }

    /// Strictly resolves a font by explicit `font_path` or family `font` + `style`,
    /// returning an error instead of substituting a fallback family when `font` is missing.
    pub fn resolve_font_strict(
        &self,
        font: &str,
        font_path: Option<&Path>,
        style: FontStyle,
    ) -> Result<ResolvedFont> {
        self.with_registry(|reg| reg.resolve_with_fallback(font, font_path, style, false))
    }

    /// Registers all faces (and variable-font instances) in `path` and returns their names.
    ///
    /// - Returns `Err(B123dError::Io(_))` if `path` does not exist or cannot be read.
    /// - Returns `Ok(vec![])` if `path` exists but contains malformed/non-font bytes
    ///   (matching upstream `FontManager.register_font`).
    pub fn register_font(
        &self,
        path: impl AsRef<Path>,
        override_existing: bool,
        single_stroke: bool,
    ) -> Result<Vec<String>> {
        let p = path.as_ref();
        self.with_registry(|reg| reg.register_font_file(p, override_existing, single_stroke))
    }

    /// Registers all faces in raw in-memory font bytes and returns their names.
    pub fn register_font_bytes(
        &self,
        data: Vec<u8>,
        virtual_path: Option<PathBuf>,
        override_existing: bool,
        single_stroke: bool,
    ) -> Vec<String> {
        let arc: Arc<[u8]> = Arc::from(data);
        self.with_registry(|reg| {
            reg.register_font_bytes(arc, virtual_path, override_existing, single_stroke)
        })
    }

    /// Registers all `.ttf`, `.otf`, `.ttc`, and `.otc` font files in `dir` (non-recursive,
    /// matching upstream `FontManager.register_folder`), skipping malformed files and
    /// returning deduplicated registered face names.
    pub fn register_folder(
        &self,
        dir: impl AsRef<Path>,
        override_existing: bool,
        single_stroke: bool,
    ) -> Result<Vec<String>> {
        let entries = std::fs::read_dir(dir.as_ref())?;
        let mut unique = BTreeSet::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let is_font_ext = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "ttf" | "otf" | "ttc" | "otc"
                    )
                });
            if !is_font_ext {
                continue;
            }
            if let Ok(names) = self.register_font(&path, override_existing, single_stroke) {
                unique.extend(names);
            }
        }
        Ok(unique.into_iter().collect())
    }

    /// Scans and loads system font directories into this manager's [`fontdb::Database`].
    pub fn register_system_fonts(&self) {
        self.with_registry(|reg| reg.db.load_system_fonts());
    }

    /// Registers a case-insensitive font alias (e.g. `"singleline"` -> `"Relief SingleLine Clean"`).
    pub fn add_alias(&self, alias: impl Into<String>, target: impl Into<String>) {
        self.with_registry(|reg| reg.add_alias(alias, target));
    }

    /// Clears all fonts, aliases, and cached file data from this manager.
    pub fn clear_database(&self) {
        self.with_registry(|reg| reg.clear());
    }
}
