//! Text shaping, OpenType kerning/ligatures, and multiline layout backed by
//! [`rustybuzz`] and [`owned_ttf_parser`].

use std::path::{Path, PathBuf};

use b123d_core::enums::{Align, Align2D, FontStyle, TextAlign};
use b123d_core::{B123dError, Result};
use owned_ttf_parser::{AsFaceRef, OwnedFace, Tag};
use rustybuzz::{Face as HbFace, Feature, UnicodeBuffer, Variation as HbVariation};

use crate::font_manager::{FontManager, ResolvedFont};

/// Typographic metrics scaled to model units for a configured `font_size`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FontMetrics {
    /// Vertical distance from baseline to highest typographic ascender (`>= 0`).
    pub ascender: f64,
    /// Vertical distance from baseline to lowest typographic descender (`<= 0` in OpenType).
    pub descender: f64,
    /// Typographic line gap in model units.
    pub line_gap: f64,
    /// Natural baseline-to-baseline line spacing in model units.
    pub line_spacing: f64,
    /// Configured EM size in model units.
    pub point_size: f64,
    /// Design units per EM of the underlying font face.
    pub units_per_em: u16,
}

/// Complete configuration for shaping and rendering 2D/3D CAD text.
#[derive(Debug, Clone)]
pub struct TextOptions {
    /// Requested font family/face name or alias (default: `"Arial"`).
    pub font: String,
    /// Optional explicit path to a `.ttf` / `.otf` / `.ttc` font file.
    pub font_path: Option<PathBuf>,
    /// Requested font style (`Regular`, `Bold`, `Italic`, `BoldItalic`).
    pub font_style: FontStyle,
    /// Font EM height in model units (must be finite and `> 0.0`).
    pub font_size: f64,
    /// `(horizontal, vertical)` text alignment (default: `(TextAlign::Center, TextAlign::Center)`).
    pub text_align: (TextAlign, TextAlign),
    /// Optional `(x, y)` bounding-box alignment applied to the rendered text block.
    pub align: Align2D,
    /// Multiplier applied to the font's natural line spacing (default: `1.0`).
    pub line_height: f64,
    /// Additional inter-character tracking / letter-spacing in model units (default: `0.0`).
    pub tracking: f64,
    /// Stroke outline width (diameter) for single-stroke fonts (`0.0` keeps centerline wires;
    /// `> 0.0` offsets strokes by `single_line_width / 2` and fuses them into faces).
    pub single_line_width: f64,
    /// Enable OpenType standard ligatures (`liga`, `clig`; default: `true`).
    pub ligatures: bool,
    /// Enable OpenType kerning (`kern`; default: `true`).
    pub kerning: bool,
    /// Relative start position `[0.0, 1.0]` when placing text along a curve/wire path.
    pub position_on_path: f64,
}

impl Default for TextOptions {
    fn default() -> Self {
        Self {
            font: "Arial".to_owned(),
            font_path: None,
            font_style: FontStyle::Regular,
            font_size: 10.0,
            text_align: (TextAlign::Center, TextAlign::Center),
            align: (None, None),
            line_height: 1.0,
            tracking: 0.0,
            single_line_width: 0.0,
            ligatures: true,
            kerning: true,
            position_on_path: 0.0,
        }
    }
}

impl TextOptions {
    /// Creates [`TextOptions`] with the given `font_size` in model units and upstream defaults.
    #[inline]
    pub fn new(font_size: f64) -> Self {
        Self {
            font_size,
            ..Self::default()
        }
    }

    /// Sets the requested font family/face name or alias (e.g. `"Arial"`, `"singleline"`).
    #[inline]
    pub fn with_font(mut self, font: impl Into<String>) -> Self {
        self.font = font.into();
        self
    }

    /// Sets an explicit `.ttf` / `.otf` / `.ttc` font file path.
    #[inline]
    pub fn with_font_path(mut self, path: impl AsRef<Path>) -> Self {
        self.font_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Sets the [`FontStyle`].
    #[inline]
    pub fn with_font_style(mut self, style: FontStyle) -> Self {
        self.font_style = style;
        self
    }

    /// Sets `(horizontal, vertical)` [`TextAlign`].
    #[inline]
    pub fn with_text_align(mut self, horizontal: TextAlign, vertical: TextAlign) -> Self {
        self.text_align = (horizontal, vertical);
        self
    }

    /// Sets per-axis `(x, y)` bounding-box [`Align`].
    #[inline]
    pub fn with_align(mut self, align_x: Option<Align>, align_y: Option<Align>) -> Self {
        self.align = (align_x, align_y);
        self
    }

    /// Applies the same [`Align`] on both X and Y axes.
    #[inline]
    pub fn with_uniform_align(mut self, align: Align) -> Self {
        self.align = (Some(align), Some(align));
        self
    }

    /// Sets the multiline spacing multiplier (`1.0` = natural font line spacing).
    #[inline]
    pub fn with_line_height(mut self, line_height: f64) -> Self {
        self.line_height = line_height;
        self
    }

    /// Sets extra inter-character tracking (letter-spacing) in model units.
    #[inline]
    pub fn with_tracking(mut self, tracking: f64) -> Self {
        self.tracking = tracking;
        self
    }

    /// Sets the stroke outline width (diameter) for single-stroke fonts.
    #[inline]
    pub fn with_single_line_width(mut self, width: f64) -> Self {
        self.single_line_width = width;
        self
    }

    /// Enables or disables standard OpenType ligatures (`liga`, `clig`).
    #[inline]
    pub fn with_ligatures(mut self, enabled: bool) -> Self {
        self.ligatures = enabled;
        self
    }

    /// Enables or disables OpenType kerning (`kern`).
    #[inline]
    pub fn with_kerning(mut self, enabled: bool) -> Self {
        self.kerning = enabled;
        self
    }

    /// Sets the relative offset along a path curve (`0.0..=1.0`).
    #[inline]
    pub fn with_position_on_path(mut self, pos: f64) -> Self {
        self.position_on_path = pos;
        self
    }
}

/// Validates a `(horizontal, vertical)` [`TextAlign`] pair and returns their OCCT
/// `(Graphic3d_HorizontalTextAlignment, Graphic3d_VerticalTextAlignment)` byte codes.
pub fn validate_text_align(text_align: (TextAlign, TextAlign)) -> Result<(u8, u8)> {
    let h = text_align.0.to_occt_horizontal_int().ok_or_else(|| {
        B123dError::invalid_argument(format!(
            "Horizontal TextAlign must be Left, Center, or Right; got {:?}",
            text_align.0
        ))
    })?;
    let v = text_align.1.to_occt_vertical_int().ok_or_else(|| {
        B123dError::invalid_argument(format!(
            "Vertical TextAlign must be Bottom, Center, Top, or TopFirstLine; got {:?}",
            text_align.1
        ))
    })?;
    Ok((h as u8, v as u8))
}

/// A single positioned glyph produced by [`shape_text`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapedGlyph {
    /// Glyph index in the resolved font face.
    pub glyph_id: u16,
    /// UTF-8 byte cluster offset within the shaped line.
    pub cluster: u32,
    /// Final glyph origin X coordinate in model units.
    pub x: f64,
    /// Final glyph origin Y coordinate in model units.
    pub y: f64,
    /// Effective horizontal advance in model units (including tracking if applied).
    pub x_advance: f64,
    /// Vertical advance in model units.
    pub y_advance: f64,
    /// Raw GPOS horizontal offset in model units.
    pub x_offset: f64,
    /// Raw GPOS vertical offset in model units.
    pub y_offset: f64,
}

/// A single shaped line within a [`TextLayout`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedLine {
    /// Zero-based line number from top (`0`) to bottom.
    pub line_index: usize,
    /// Line text (without trailing `\r` or `\n`).
    pub text: String,
    /// Baseline Y coordinate of this line in model units.
    pub baseline_y: f64,
    /// Initial pen X coordinate of this line in model units after horizontal alignment.
    pub start_x: f64,
    /// Total horizontal advance width of this line in model units.
    pub width: f64,
    /// Positioned glyphs along this line.
    pub glyphs: Vec<ShapedGlyph>,
}

/// Complete multiline shaped text layout ready for glyph outline extraction.
#[derive(Debug, Clone)]
pub struct TextLayout {
    /// Resolved font used for shaping.
    pub font: ResolvedFont,
    /// Configured font EM size in model units.
    pub font_size: f64,
    /// Conversion factor from font design units to model units (`font_size / units_per_em`).
    pub scale: f64,
    /// Font design units per EM.
    pub units_per_em: u16,
    /// Scaled typographic ascender in model units.
    pub ascender: f64,
    /// Scaled typographic descender in model units (`<= 0`).
    pub descender: f64,
    /// Scaled typographic line gap in model units.
    pub line_gap: f64,
    /// Effective baseline-to-baseline line spacing in model units.
    pub line_spacing: f64,
    /// Maximum advance width across all lines in model units.
    pub total_width: f64,
    /// Total typographic height of the multiline text block in model units.
    pub total_height: f64,
    /// Shaped lines ordered top-to-bottom.
    pub lines: Vec<ShapedLine>,
}

impl TextLayout {
    /// Total number of shaped glyphs across all lines.
    #[inline]
    pub fn glyph_count(&self) -> usize {
        self.lines.iter().map(|l| l.glyphs.len()).sum()
    }

    /// Iterates over all [`ShapedGlyph`]s across every line in reading order.
    #[inline]
    pub fn all_glyphs(&self) -> impl Iterator<Item = &ShapedGlyph> {
        self.lines.iter().flat_map(|l| l.glyphs.iter())
    }
}

/// Computes scaled typographic [`FontMetrics`] for `font` at `font_size` using
/// [`owned_ttf_parser`].
pub fn font_metrics(font: &ResolvedFont, font_size: f64) -> Result<FontMetrics> {
    if !font_size.is_finite() || font_size <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "font_size ({font_size}) must be finite and > 0"
        )));
    }
    let owned = OwnedFace::from_vec(font.data.to_vec(), font.face_index)
        .map_err(|e| B123dError::invalid_argument(format!("failed to parse font face: {e}")))?;
    let face = owned.as_face_ref();
    let upem = face.units_per_em().max(1);
    let scale = font_size / f64::from(upem);
    let ascender = f64::from(face.ascender()) * scale;
    let descender = f64::from(face.descender()) * scale;
    let line_gap = f64::from(face.line_gap()) * scale;
    let raw_spacing = ascender - descender + line_gap;
    let line_spacing = if raw_spacing > 0.0 {
        raw_spacing
    } else {
        font_size * 1.2
    };

    Ok(FontMetrics {
        ascender,
        descender,
        line_gap,
        line_spacing,
        point_size: font_size,
        units_per_em: upem,
    })
}

/// Resolves the requested font via the global [`FontManager`] and shapes `text`
/// into a multiline [`TextLayout`] using [`rustybuzz`].
pub fn shape_text(text: &str, opts: &TextOptions) -> Result<TextLayout> {
    let font = FontManager::global().resolve_font(
        &opts.font,
        opts.font_path.as_deref(),
        opts.font_style,
    )?;
    shape_text_with_font(text, font, opts)
}

/// Shapes `text` with an already-resolved [`ResolvedFont`] into a multiline [`TextLayout`].
pub fn shape_text_with_font(
    text: &str,
    font: ResolvedFont,
    opts: &TextOptions,
) -> Result<TextLayout> {
    if !opts.font_size.is_finite() || opts.font_size <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "font_size ({}) must be finite and > 0",
            opts.font_size
        )));
    }
    if !opts.line_height.is_finite() || opts.line_height <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "line_height ({}) must be finite and > 0",
            opts.line_height
        )));
    }
    if !opts.tracking.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "tracking ({}) must be finite",
            opts.tracking
        )));
    }
    if !opts.single_line_width.is_finite() || opts.single_line_width < 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "single_line_width ({}) must be finite and >= 0",
            opts.single_line_width
        )));
    }
    let _ = validate_text_align(opts.text_align)?;

    let mut hb_face = HbFace::from_slice(&font.data, font.face_index).ok_or_else(|| {
        B123dError::invalid_argument(format!(
            "rustybuzz failed to parse font {:?} (face {})",
            font.name, font.face_index
        ))
    })?;

    if !font.variations.is_empty() {
        let vars: Vec<HbVariation> = font
            .variations
            .iter()
            .map(|&(tag, value)| HbVariation { tag, value })
            .collect();
        hb_face.set_variations(&vars);
    }

    let upem = hb_face.as_ref().units_per_em().max(1);
    let scale = opts.font_size / f64::from(upem);
    let ascender = f64::from(hb_face.as_ref().ascender()) * scale;
    let descender = f64::from(hb_face.as_ref().descender()) * scale;
    let line_gap = f64::from(hb_face.as_ref().line_gap()) * scale;
    let natural_spacing = {
        let s = ascender - descender + line_gap;
        if s > 0.0 {
            s
        } else {
            opts.font_size * 1.2
        }
    };
    let line_spacing = natural_spacing * opts.line_height;

    let features = [
        Feature::new(Tag::from_bytes(b"kern"), u32::from(opts.kerning), ..),
        Feature::new(Tag::from_bytes(b"liga"), u32::from(opts.ligatures), ..),
        Feature::new(Tag::from_bytes(b"clig"), u32::from(opts.ligatures), ..),
    ];

    let raw_lines: Vec<&str> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    let n_lines = raw_lines.len().max(1);

    let baseline_0 = match opts.text_align.1 {
        TextAlign::TopFirstLine => 0.0,
        TextAlign::Top => -ascender,
        TextAlign::Bottom => (n_lines.saturating_sub(1) as f64) * line_spacing - descender,
        TextAlign::Center => {
            0.5 * ((n_lines.saturating_sub(1) as f64) * line_spacing - ascender - descender)
        }
        TextAlign::Left | TextAlign::Right => unreachable!("validated vertical TextAlign"),
    };

    let mut shaped_lines = Vec::with_capacity(n_lines);
    let mut max_width: f64 = 0.0;

    for (line_idx, &line_str) in raw_lines.iter().enumerate() {
        let baseline_y = baseline_0 - (line_idx as f64) * line_spacing;

        let mut buf = UnicodeBuffer::new();
        buf.push_str(line_str);
        buf.guess_segment_properties();
        let glyph_buf = rustybuzz::shape(&hb_face, &features, buf);

        let infos = glyph_buf.glyph_infos();
        let positions = glyph_buf.glyph_positions();
        let count = infos.len();

        let mut raw_glyphs = Vec::with_capacity(count);
        let mut pen_x = 0.0_f64;
        let mut pen_y = 0.0_f64;

        for (idx, (info, pos)) in infos.iter().zip(positions.iter()).enumerate() {
            let x_off = f64::from(pos.x_offset) * scale;
            let y_off = f64::from(pos.y_offset) * scale;
            let extra_track = if idx + 1 < count { opts.tracking } else { 0.0 };
            let x_adv = f64::from(pos.x_advance) * scale + extra_track;
            let y_adv = f64::from(pos.y_advance) * scale;

            raw_glyphs.push(ShapedGlyph {
                glyph_id: info.glyph_id as u16,
                cluster: info.cluster,
                x: pen_x + x_off,
                y: baseline_y + pen_y + y_off,
                x_advance: x_adv,
                y_advance: y_adv,
                x_offset: x_off,
                y_offset: y_off,
            });

            pen_x += x_adv;
            pen_y += y_adv;
        }

        let line_width = pen_x;
        max_width = max_width.max(line_width);

        let start_x = match opts.text_align.0 {
            TextAlign::Left => 0.0,
            TextAlign::Center => -0.5 * line_width,
            TextAlign::Right => -line_width,
            TextAlign::Bottom | TextAlign::Top | TextAlign::TopFirstLine => {
                unreachable!("validated horizontal TextAlign")
            }
        };

        if start_x != 0.0 {
            for g in &mut raw_glyphs {
                g.x += start_x;
            }
        }

        shaped_lines.push(ShapedLine {
            line_index: line_idx,
            text: line_str.to_owned(),
            baseline_y,
            start_x,
            width: line_width,
            glyphs: raw_glyphs,
        });
    }

    let total_height =
        (n_lines.saturating_sub(1) as f64) * line_spacing + (ascender - descender).max(0.0);

    Ok(TextLayout {
        font,
        font_size: opts.font_size,
        scale,
        units_per_em: upem,
        ascender,
        descender,
        line_gap,
        line_spacing,
        total_width: max_width,
        total_height,
        lines: shaped_lines,
    })
}
