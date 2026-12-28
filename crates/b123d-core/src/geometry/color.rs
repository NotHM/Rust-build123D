//! Normalized **sRGB** + alpha [`Color`] conversions, parsing, and palettes.
//!
//! Mirrors upstream `build123d.geometry.Color` (`Quantity_TOC_sRGB`).
//! The struct definition, `Default`, `PartialEq`, `Serialize`, and
//! `Deserialize` live in [`super::types`].

use std::fmt;
use std::str::FromStr;

use crate::{B123dError, Result};

use super::types::{rounded_key_i64, rounded_value, Color};

/// Decimal precision used by upstream `Color.__iter__` / `Color._key`.
const COLOR_KEY_DIGITS: u32 = 7;

impl Color {
    /// Creates an sRGB + alpha color, clamping each channel to `[0.0, 1.0]`.
    #[inline]
    pub fn new(r: f64, g: f64, b: f64, a: f64) -> Self {
        Self {
            r: r.clamp(0.0, 1.0),
            g: g.clamp(0.0, 1.0),
            b: b.clamp(0.0, 1.0),
            a: a.clamp(0.0, 1.0),
        }
    }

    /// Creates an sRGB + alpha color, clamping each channel to `[0.0, 1.0]`.
    #[inline]
    pub fn from_rgba(r: f64, g: f64, b: f64, a: f64) -> Self {
        Self::new(r, g, b, a)
    }

    /// Creates an opaque sRGB color (`a = 1.0`), clamping RGB to `[0.0, 1.0]`.
    #[inline]
    pub fn from_rgb(r: f64, g: f64, b: f64) -> Self {
        Self::new(r, g, b, 1.0)
    }

    /// Creates an opaque color from a packed `0xRRGGBB` integer code.
    #[inline]
    pub fn from_hex(code: u32) -> Self {
        Self::from_hex_alpha(code, 0xFF)
    }

    /// Creates a color from a packed `0xRRGGBB` integer code and `0x00..=0xFF`
    /// alpha byte.
    #[inline]
    pub fn from_hex_alpha(code: u32, alpha: u8) -> Self {
        let r = ((code >> 16) & 0xFF) as f64 / 255.0;
        let g = ((code >> 8) & 0xFF) as f64 / 255.0;
        let b = (code & 0xFF) as f64 / 255.0;
        let a = alpha as f64 / 255.0;
        Self { r, g, b, a }
    }

    /// Returns `(r, g, b, a)` in normalized sRGB `[0.0, 1.0]`.
    #[inline]
    pub const fn to_rgba(&self) -> (f64, f64, f64, f64) {
        (self.r, self.g, self.b, self.a)
    }

    /// Returns `(r, g, b)` in normalized sRGB `[0.0, 1.0]`.
    #[inline]
    pub const fn to_rgb(&self) -> (f64, f64, f64) {
        (self.r, self.g, self.b)
    }

    /// Converts normalized sRGB + alpha to 8-bit `[r, g, b, a]` bytes.
    #[inline]
    pub fn to_rgba_u8(&self) -> [u8; 4] {
        [
            channel_to_u8(self.r),
            channel_to_u8(self.g),
            channel_to_u8(self.b),
            channel_to_u8(self.a),
        ]
    }

    /// Converts sRGB channels to **linear** RGB (`f32`) using the IEC 61966-2-1
    /// transfer function while keeping alpha linear (for OCCT `Quantity_TOC_RGB`
    /// / XCAF / glTF boundaries).
    #[inline]
    pub fn to_linear_rgba(&self) -> [f32; 4] {
        [
            srgb_to_linear(self.r) as f32,
            srgb_to_linear(self.g) as f32,
            srgb_to_linear(self.b) as f32,
            self.a.clamp(0.0, 1.0) as f32,
        ]
    }

    /// Converts **linear** RGBA (`f32`) back into normalized sRGB [`Color`]
    /// using the IEC 61966-2-1 transfer function (alpha stays linear).
    #[inline]
    pub fn from_linear_rgba(rgba: [f32; 4]) -> Self {
        Self {
            r: linear_to_srgb(rgba[0] as f64),
            g: linear_to_srgb(rgba[1] as f64),
            b: linear_to_srgb(rgba[2] as f64),
            a: (rgba[3] as f64).clamp(0.0, 1.0),
        }
    }

    /// Generates `color_count` visually distinct, evenly spaced colors around
    /// the hue wheel using `hls_to_rgb(h, 0.55, 0.9)`, matching upstream
    /// `Color.categorical_set`.
    ///
    /// `starting_hue` must lie in `[0.0, 1.0]`.
    pub fn categorical_set(color_count: usize, starting_hue: f64, alpha: f64) -> Result<Vec<Self>> {
        if !starting_hue.is_finite() || !(0.0..=1.0).contains(&starting_hue) {
            return Err(B123dError::invalid_argument(
                "starting_hue must be within range 0.0..=1.0",
            ));
        }
        if color_count == 0 {
            return Ok(Vec::new());
        }
        let a = alpha.clamp(0.0, 1.0);
        let step = 1.0 / color_count as f64;
        let colors = (0..color_count)
            .map(|i| {
                let h = (starting_hue + i as f64 * step).rem_euclid(1.0);
                let (r, g, b) = hls_to_rgb(h, 0.55, 0.9);
                Self::new(r, g, b, a)
            })
            .collect();
        Ok(colors)
    }

    /// Returns `true` if all four RGBA channels differ by at most `tol`.
    #[inline]
    pub fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        (self.r - other.r).abs() <= tol
            && (self.g - other.g).abs() <= tol
            && (self.b - other.b).abs() <= tol
            && (self.a - other.a).abs() <= tol
    }

    /// Deterministic integer hashing key rounded to 7 decimal places (matching
    /// upstream `Color._key`).
    #[inline]
    pub fn geom_key(&self) -> (i64, i64, i64, i64) {
        (
            rounded_key_i64(self.r, COLOR_KEY_DIGITS),
            rounded_key_i64(self.g, COLOR_KEY_DIGITS),
            rounded_key_i64(self.b, COLOR_KEY_DIGITS),
            rounded_key_i64(self.a, COLOR_KEY_DIGITS),
        )
    }
}

impl FromStr for Color {
    type Err = B123dError;

    /// Parses a color from:
    /// 1. Hex strings (`#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA`)
    /// 2. CSS Color syntax & named colors via `csscolorparser::parse`
    /// 3. Fallback X11 / OCCT `Quantity_NameOfColor` names (e.g., `gray0..100`,
    ///    `grey0..100`, `lightgoldenrod`, `violetred`, `rawsienna`, etc.)
    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(B123dError::invalid_argument(
                "color string must not be empty",
            ));
        }

        if let Some(hex) = trimmed.strip_prefix('#') {
            return parse_hex_str(hex, trimmed);
        }

        if let Ok(parsed) = csscolorparser::parse(trimmed) {
            let [r, g, b, a] = parsed.to_array();
            return Ok(Self::new(r as f64, g as f64, b as f64, a as f64));
        }

        if let Some((r, g, b)) = lookup_x11_fallback(trimmed) {
            return Ok(Self::from_rgb(r, g, b));
        }

        Err(B123dError::invalid_argument(format!(
            "{trimmed:?} is not defined as a valid hex, CSS, or X11 color"
        )))
    }
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Color({}, {}, {}, {})",
            rounded_value(self.r, COLOR_KEY_DIGITS),
            rounded_value(self.g, COLOR_KEY_DIGITS),
            rounded_value(self.b, COLOR_KEY_DIGITS),
            rounded_value(self.a, COLOR_KEY_DIGITS),
        )
    }
}

#[inline]
fn channel_to_u8(c: f64) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// IEC 61966-2-1 sRGB -> linear electro-optical transfer function.
#[inline]
fn srgb_to_linear(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 linear -> sRGB opto-electronic transfer function.
#[inline]
fn linear_to_srgb(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Exact port of Python's `colorsys.hls_to_rgb`.
fn hls_to_rgb(h: f64, l: f64, s: f64) -> (f64, f64, f64) {
    if s == 0.0 {
        return (l, l, l);
    }
    let m2 = if l <= 0.5 {
        l * (1.0 + s)
    } else {
        l + s - (l * s)
    };
    let m1 = 2.0 * l - m2;
    (
        hls_v(m1, m2, h + 1.0 / 3.0),
        hls_v(m1, m2, h),
        hls_v(m1, m2, h - 1.0 / 3.0),
    )
}

#[inline]
fn hls_v(m1: f64, m2: f64, hue: f64) -> f64 {
    let hue = hue.rem_euclid(1.0);
    if hue < 1.0 / 6.0 {
        m1 + (m2 - m1) * hue * 6.0
    } else if hue < 0.5 {
        m2
    } else if hue < 2.0 / 3.0 {
        m1 + (m2 - m1) * (2.0 / 3.0 - hue) * 6.0
    } else {
        m1
    }
}

fn parse_hex_str(hex: &str, original: &str) -> Result<Color> {
    let parse_nibble = |b: u8| -> Result<u8> {
        let v = (b as char).to_digit(16).ok_or_else(|| {
            B123dError::invalid_argument(format!("invalid hex color {original:?}"))
        })? as u8;
        Ok(v * 17)
    };
    let parse_byte = |pair: &str| -> Result<u8> {
        u8::from_str_radix(pair, 16)
            .map_err(|_| B123dError::invalid_argument(format!("invalid hex color {original:?}")))
    };

    let bytes = hex.as_bytes();
    let (r, g, b, a) = match bytes.len() {
        3 => (
            parse_nibble(bytes[0])?,
            parse_nibble(bytes[1])?,
            parse_nibble(bytes[2])?,
            255,
        ),
        4 => (
            parse_nibble(bytes[0])?,
            parse_nibble(bytes[1])?,
            parse_nibble(bytes[2])?,
            parse_nibble(bytes[3])?,
        ),
        6 => (
            parse_byte(&hex[0..2])?,
            parse_byte(&hex[2..4])?,
            parse_byte(&hex[4..6])?,
            255,
        ),
        8 => (
            parse_byte(&hex[0..2])?,
            parse_byte(&hex[2..4])?,
            parse_byte(&hex[4..6])?,
            parse_byte(&hex[6..8])?,
        ),
        _ => {
            return Err(B123dError::invalid_argument(format!(
                "{original:?} is not a valid hexadecimal color value"
            )));
        }
    };

    Ok(Color {
        r: r as f64 / 255.0,
        g: g as f64 / 255.0,
        b: b as f64 / 255.0,
        a: a as f64 / 255.0,
    })
}

/// Fallback lookup for common X11 / OCCT `Quantity_NameOfColor` names absent
/// from CSS Color Level 4.
fn lookup_x11_fallback(name: &str) -> Option<(f64, f64, f64)> {
    let lower = name.to_ascii_lowercase();
    if let Some(rest) = lower
        .strip_prefix("gray")
        .or_else(|| lower.strip_prefix("grey"))
    {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(pct) = rest.parse::<u32>() {
                if pct <= 100 {
                    let v = pct as f64 / 100.0;
                    return Some((v, v, v));
                }
            }
        }
    }

    let rgb: [u8; 3] = match lower.as_str() {
        "lightgoldenrod" => [238, 221, 130],
        "violetred" => [208, 32, 144],
        "maroon1" => [255, 52, 179],
        "maroon2" => [238, 48, 167],
        "maroon3" => [205, 41, 144],
        "maroon4" => [139, 28, 98],
        "green1" => [0, 255, 0],
        "green2" => [0, 238, 0],
        "green3" => [0, 205, 0],
        "green4" => [0, 139, 0],
        "red1" => [255, 0, 0],
        "red2" => [238, 0, 0],
        "red3" => [205, 0, 0],
        "red4" => [139, 0, 0],
        "blue1" => [0, 0, 255],
        "blue2" => [0, 0, 238],
        "blue3" => [0, 0, 205],
        "blue4" => [0, 0, 139],
        "cyan1" => [0, 255, 255],
        "cyan2" => [0, 238, 238],
        "cyan3" => [0, 205, 205],
        "cyan4" => [0, 139, 139],
        "magenta1" => [255, 0, 255],
        "magenta2" => [238, 0, 238],
        "magenta3" => [205, 0, 205],
        "magenta4" => [139, 0, 139],
        "yellow1" => [255, 255, 0],
        "yellow2" => [238, 238, 0],
        "yellow3" => [205, 205, 0],
        "yellow4" => [139, 139, 0],
        "orange1" => [255, 165, 0],
        "orange2" => [238, 154, 0],
        "orange3" => [205, 133, 0],
        "orange4" => [139, 90, 0],
        "gold1" => [255, 215, 0],
        "gold2" => [238, 201, 0],
        "gold3" => [205, 173, 0],
        "gold4" => [139, 117, 0],
        "purple1" => [155, 48, 255],
        "purple2" => [145, 44, 238],
        "purple3" => [125, 38, 205],
        "purple4" => [85, 26, 139],
        "dodgerblue1" => [30, 144, 255],
        "dodgerblue2" => [28, 134, 238],
        "dodgerblue3" => [24, 116, 205],
        "dodgerblue4" => [16, 78, 139],
        "firebrick1" => [255, 48, 48],
        "firebrick2" => [238, 44, 44],
        "firebrick3" => [205, 38, 38],
        "firebrick4" => [139, 26, 26],
        "steelblue1" => [99, 184, 255],
        "steelblue2" => [92, 172, 238],
        "steelblue3" => [79, 148, 205],
        "steelblue4" => [54, 100, 139],
        "skyblue1" => [135, 206, 255],
        "skyblue2" => [126, 192, 238],
        "skyblue3" => [108, 166, 205],
        "skyblue4" => [74, 112, 139],
        "deeppink1" => [255, 20, 147],
        "deeppink2" => [238, 18, 137],
        "deeppink3" => [205, 16, 118],
        "deeppink4" => [139, 10, 80],
        "darkorange1" => [255, 127, 0],
        "darkorange2" => [238, 118, 0],
        "darkorange3" => [205, 102, 0],
        "darkorange4" => [139, 69, 0],
        "chartreuse1" => [127, 255, 0],
        "chartreuse2" => [118, 238, 0],
        "chartreuse3" => [102, 205, 0],
        "chartreuse4" => [69, 139, 0],
        "turquoise1" => [0, 245, 255],
        "turquoise2" => [0, 229, 238],
        "turquoise3" => [0, 197, 205],
        "turquoise4" => [0, 134, 139],
        "goldenrod1" => [255, 193, 37],
        "goldenrod2" => [238, 180, 34],
        "goldenrod3" => [205, 155, 29],
        "goldenrod4" => [139, 105, 20],
        "matrablue" => [0, 90, 180],
        "rawsienna" => [199, 97, 20],
        _ => return None,
    };

    Some((
        rgb[0] as f64 / 255.0,
        rgb[1] as f64 / 255.0,
        rgb[2] as f64 / 255.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_and_clamping() {
        let c = Color::new(1.5, -0.2, 0.5, 2.0);
        assert_eq!(c.to_rgba(), (1.0, 0.0, 0.5, 1.0));
        assert_eq!(
            Color::from_rgb(0.2, 0.4, 0.6).to_rgba(),
            (0.2, 0.4, 0.6, 1.0)
        );
        assert_eq!(
            Color::from_rgba(0.1, 0.2, 0.3, 0.4).to_rgb(),
            (0.1, 0.2, 0.3)
        );

        let hex = Color::from_hex(0xFF8000);
        assert_eq!(hex.to_rgba_u8(), [255, 128, 0, 255]);

        let hex_a = Color::from_hex_alpha(0x112233, 0x80);
        assert_eq!(hex_a.to_rgba_u8(), [0x11, 0x22, 0x33, 0x80]);
    }

    #[test]
    fn from_str_hex_css_and_x11_fallback() {
        assert_eq!(
            Color::from_str("#f0a").unwrap().to_rgba_u8(),
            [255, 0, 170, 255]
        );
        assert_eq!(
            Color::from_str("#f0a8").unwrap().to_rgba_u8(),
            [255, 0, 170, 136]
        );
        assert_eq!(
            Color::from_str("#112233").unwrap().to_rgba_u8(),
            [0x11, 0x22, 0x33, 255]
        );
        assert_eq!(
            Color::from_str("#11223344").unwrap().to_rgba_u8(),
            [0x11, 0x22, 0x33, 0x44]
        );
        assert_eq!(
            Color::from_str("red").unwrap().to_rgba_u8(),
            [255, 0, 0, 255]
        );
        assert_eq!(
            Color::from_str("rebeccapurple").unwrap().to_rgba_u8(),
            [102, 51, 153, 255]
        );
        assert!(Color::from_str("rgb(255, 0, 128)")
            .unwrap()
            .approx_eq(&Color::from_rgb(1.0, 0.0, 128.0 / 255.0), 1e-6));

        // X11 / OCCT fallback names
        assert!(Color::from_str("gray50")
            .unwrap()
            .approx_eq(&Color::from_rgb(0.5, 0.5, 0.5), 1e-12));
        assert!(Color::from_str("GREY25")
            .unwrap()
            .approx_eq(&Color::from_rgb(0.25, 0.25, 0.25), 1e-12));
        assert_eq!(
            Color::from_str("lightgoldenrod").unwrap().to_rgba_u8(),
            [238, 221, 130, 255]
        );
        assert_eq!(
            Color::from_str("violetred").unwrap().to_rgba_u8(),
            [208, 32, 144, 255]
        );

        // Invalid inputs
        assert!(Color::from_str("").is_err());
        assert!(Color::from_str("#12").is_err());
        assert!(Color::from_str("#12345").is_err());
        assert!(Color::from_str("#zzzzzz").is_err());
        assert!(Color::from_str("not_a_real_color").is_err());
    }

    #[test]
    fn srgb_linear_roundtrip_iec_61966_2_1() {
        let samples = [
            Color::from_rgba(0.0, 0.0, 0.0, 0.0),
            Color::from_rgba(1.0, 1.0, 1.0, 1.0),
            Color::from_rgba(0.02, 0.04045, 0.5, 0.75),
            Color::from_rgba(0.18, 0.73, 0.91, 0.3),
        ];
        for c in samples {
            let lin = c.to_linear_rgba();
            // Linear mid-gray 0.5 sRGB should be ~0.214041
            let back = Color::from_linear_rgba(lin);
            assert!(
                c.approx_eq(&back, 1e-6),
                "roundtrip mismatch: {c} vs {back}"
            );
            assert!((lin[3] as f64 - c.a).abs() < 1e-6);
        }
        let mid = Color::from_rgb(0.5, 0.5, 0.5).to_linear_rgba();
        assert!((mid[0] as f64 - 0.21404114).abs() < 1e-6);
    }

    #[test]
    fn categorical_set_matches_hls_to_rgb() {
        assert!(Color::categorical_set(4, -0.1, 1.0).is_err());
        assert!(Color::categorical_set(4, 1.1, 1.0).is_err());
        assert!(Color::categorical_set(0, 0.0, 1.0).unwrap().is_empty());

        let palette = Color::categorical_set(3, 0.0, 0.8).unwrap();
        assert_eq!(palette.len(), 3);
        // h=0.0, l=0.55, s=0.9 -> m2=0.955, m1=0.145 -> (0.955, 0.145, 0.145)
        assert!(palette[0].approx_eq(&Color::from_rgba(0.955, 0.145, 0.145, 0.8), 1e-12));
        // h=1/3 -> (0.145, 0.955, 0.145)
        assert!(palette[1].approx_eq(&Color::from_rgba(0.145, 0.955, 0.145, 0.8), 1e-12));
        // h=2/3 -> (0.145, 0.145, 0.955)
        assert!(palette[2].approx_eq(&Color::from_rgba(0.145, 0.145, 0.955, 0.8), 1e-12));
    }

    #[test]
    fn geom_key_approx_eq_and_display() {
        let a = Color::from_rgba(0.12345671, 0.5, 0.0, 1.0);
        let b = Color::from_rgba(0.12345674, 0.5, 0.0, 1.0);
        assert_eq!(a.geom_key(), b.geom_key());
        assert!(a.approx_eq(&b, 1e-6));
        assert_eq!(
            Color::from_rgba(1.0, 0.5, 0.0, 1.0).to_string(),
            "Color(1, 0.5, 0, 1)"
        );
    }
}
