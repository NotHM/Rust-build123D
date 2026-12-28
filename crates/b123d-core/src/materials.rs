//! Physical engineering materials, surface finishes, and PBR appearance properties.
//!
//! This module ports and integrates the material capabilities used by upstream
//! Python `build123d` (`bd_materials` and `threejs_materials`) directly into
//! `b123d-core`:
//!
//! - [`Material`]: Substance definition carrying SI density ($\text{kg/m}^3$),
//!   mechanical and thermal [`PropertyRange`] intervals, and intrinsic
//!   [`PbrProperties`].
//! - [`SurfaceFinish`] (aliased as [`Finish`]): Post-processing surface treatments
//!   (machining, brushing, polishing, bead blasting, anodizing, black oxide,
//!   powder coating, electroplating, wood oiling/clear-coating) that alter visual
//!   appearance and surface roughness without changing bulk substrate density.
//! - [`FinishedMaterial`]: A [`Material`] paired with an optional [`SurfaceFinish`],
//!   resolved [`PbrProperties`], and UV texture transform parameters (`scale`,
//!   `rotation`, `normalize_uvs`), matching `bd_materials.FinishedMaterial`.
//! - [`MaterialSpec`] and [`resolve_material`] / [`resolve`] / [`by_name`] /
//!   [`list_materials`]: Case- and separator-insensitive catalog lookup and
//!   ergonomic conversion from names, `(name, finish)` tuples, raw [`Material`]s,
//!   or existing [`FinishedMaterial`]s.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::{B123dError, Result};

/// Exact international avoirdupois pound in kilograms (`453.59237 g`), matching
/// upstream `build_constants.py` (`G_PER_LB = 453.59237`).
pub const KG_PER_LB: f64 = 0.453_592_37;

/// Exact international inch in meters (`25.4 mm`), matching upstream
/// `build_constants.py` (`IN = 25.4 * MM`).
pub const METERS_PER_INCH: f64 = 0.0254;

/// Exact international foot in meters (`12 * 25.4 mm`).
pub const METERS_PER_FOOT: f64 = 12.0 * METERS_PER_INCH;

/// Closed interval `[min, max]` representing natural variation in a physical
/// material property (such as Young's modulus, yield strength, or melting point).
///
/// Mirrors `bd_materials.core.Range` from upstream Python `build123d`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct PropertyRange {
    /// Minimum typical value in the property's canonical SI/engineering unit.
    pub min: f64,
    /// Maximum typical value in the property's canonical SI/engineering unit.
    pub max: f64,
}

impl PropertyRange {
    /// Construct a [`PropertyRange`] without validation (`min` should be `<= max`).
    #[inline]
    pub const fn new(min: f64, max: f64) -> Self {
        Self { min, max }
    }

    /// Construct a validated [`PropertyRange`], returning [`B123dError::InvalidArgument`]
    /// if either bound is non-finite or `min > max`.
    pub fn try_new(min: f64, max: f64) -> Result<Self> {
        if !min.is_finite() || !max.is_finite() {
            return Err(B123dError::invalid_argument(
                "property range bounds must be finite numbers",
            ));
        }
        if min > max {
            return Err(B123dError::invalid_argument(format!(
                "property range min ({min}) must not exceed max ({max})"
            )));
        }
        Ok(Self { min, max })
    }

    /// Construct a degenerate single-value range `[value, value]`.
    #[inline]
    pub const fn exact(value: f64) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    /// Linearly interpolate (or extrapolate) at fraction `ratio` from `min` (`0.0`)
    /// to `max` (`1.0`).
    ///
    /// Matches upstream `Range.value_at(r)`, which intentionally permits
    /// extrapolation outside `[0.0, 1.0]`.
    #[inline]
    pub fn value_at(self, ratio: f64) -> f64 {
        self.min + (self.max - self.min) * ratio
    }

    /// Midpoint `(min + max) / 2.0`, equivalent to `self.value_at(0.5)`.
    #[inline]
    pub fn midpoint(self) -> f64 {
        self.value_at(0.5)
    }

    /// Width of the interval (`max - min`).
    #[inline]
    pub fn span(self) -> f64 {
        self.max - self.min
    }

    /// Check whether `value` lies within `[min, max]`.
    #[inline]
    pub fn contains(self, value: f64) -> bool {
        value >= self.min && value <= self.max
    }
}

impl fmt::Display for PropertyRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if (self.max - self.min).abs() <= f64::EPSILON {
            write!(f, "{}", self.min)
        } else {
            write!(f, "{} to {}", self.min, self.max)
        }
    }
}

/// High-level engineering classification of a [`Material`].
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaterialCategory {
    /// Ferrous, non-ferrous, and precious metals and alloys.
    Metal,
    /// Thermoplastics and thermosetting polymers.
    Plastic,
    /// Rubbers and flexible elastomers.
    Elastomer,
    /// Hardwoods, softwoods, and engineered wood products.
    Wood,
    /// Glasses and technical ceramics.
    CeramicGlass,
    /// Fiber-reinforced and laminate composites.
    Composite,
    /// Elemental and compound semiconductors.
    Semiconductor,
    /// Natural stone, concrete, and mineral aggregates.
    Mineral,
    /// User-defined material not bound to a built-in category.
    Custom,
}

impl fmt::Display for MaterialCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Metal => "Metal",
            Self::Plastic => "Plastic",
            Self::Elastomer => "Elastomer",
            Self::Wood => "Wood",
            Self::CeramicGlass => "Ceramic/Glass",
            Self::Composite => "Composite",
            Self::Semiconductor => "Semiconductor",
            Self::Mineral => "Mineral",
            Self::Custom => "Custom",
        };
        f.write_str(label)
    }
}

/// Canonical unit strings for [`Material`] properties, matching upstream
/// `bd_materials.core.PROPERTY_UNITS`.
pub const PROPERTY_UNITS: &[(&str, &str)] = &[
    ("density", "kg/m³"),
    ("areal_density", "g/m²"),
    ("modulus_of_elasticity", "GPa"),
    ("shear_modulus", "GPa"),
    ("tensile_strength", "MPa"),
    ("yield_strength", "MPa"),
    ("shear_strength", "MPa"),
    ("compressive_strength_parallel", "MPa"),
    ("modulus_of_rupture", "MPa"),
    ("janka_hardness", "N"),
    ("elongation_at_break", "%"),
    ("poisson_ratio", ""),
    ("max_service_temp", "°C"),
    ("melting_temperature", "°C"),
    ("glass_transition_temperature", "°C"),
    ("heat_deflection_temperature", "°C"),
    ("specific_heat_capacity", "J/(kg·K)"),
    ("thermal_conductivity", "W/(m·K)"),
    ("thermal_expansion", "1/K"),
    ("thickness", "mm"),
];

/// Look up the canonical unit string for a named [`Material`] property.
pub fn property_unit(property_name: &str) -> Option<&'static str> {
    let key = property_name.trim();
    PROPERTY_UNITS
        .iter()
        .find_map(|&(name, unit)| (name == key).then_some(unit))
}

/// Convert a single sRGB color channel in `[0.0, 1.0]` to linear light intensity
/// using the standard IEC 61966-2-1 / glTF 2.0 electro-optical transfer function.
#[inline]
pub fn srgb_to_linear(channel: f64) -> f64 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert a single linear-light color channel in `[0.0, 1.0]` to sRGB encoding.
#[inline]
pub fn linear_to_srgb(channel: f64) -> f64 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert an sRGB `[r, g, b]` triplet to linear-light `[r, g, b]`.
#[inline]
pub fn srgb_rgb_to_linear(rgb: [f64; 3]) -> [f64; 3] {
    [
        srgb_to_linear(rgb[0]),
        srgb_to_linear(rgb[1]),
        srgb_to_linear(rgb[2]),
    ]
}

/// Convert a linear-light `[r, g, b]` triplet to sRGB `[r, g, b]`.
#[inline]
pub fn linear_rgb_to_srgb(rgb: [f64; 3]) -> [f64; 3] {
    [
        linear_to_srgb(rgb[0]),
        linear_to_srgb(rgb[1]),
        linear_to_srgb(rgb[2]),
    ]
}

/// Physically Based Rendering (PBR) metallic-roughness and dielectric appearance
/// parameters for CAD visualization and glTF 2.0 export.
///
/// Mirrors `threejs_materials.PbrProperties` / `PbrValues` used by upstream
/// `build123d`. Note that `base_color` is stored in sRGB `[0.0, 1.0]` space
/// (matching `PbrValues.color` and viewport `Color`), whereas
/// [`PbrProperties::gltf_base_color_factor`] converts RGB to linear space as
/// required by the glTF 2.0 specification.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct PbrProperties {
    /// Descriptive identifier for the PBR preset (e.g. `"brass"`, `"aluminum:brushed"`).
    pub name: String,
    /// Albedo / base color in sRGB `[0.0, 1.0]` space (`[r, g, b]`).
    pub base_color: [f64; 3],
    /// Metallic factor in `[0.0, 1.0]` (`1.0` for conductors, `0.0` for dielectrics).
    pub metallic: f64,
    /// Perceptual surface roughness in `[0.0, 1.0]` (`0.0` mirror smooth, `1.0` matte).
    pub roughness: f64,
    /// Opacity (alpha) in `[0.0, 1.0]` (`1.0` fully opaque, `< 1.0` translucent).
    pub opacity: f64,
    /// Dielectric index of refraction (`KHR_materials_ior`), typically `1.5` for
    /// plastics/polymers, `1.52` for soda-lime glass, `3.42` for silicon.
    pub ior: f64,
    /// Dielectric specular reflection strength (`KHR_materials_specular`), default `1.0`.
    pub specular_intensity: f64,
    /// Specular F0 tint in sRGB `[0.0, 1.0]` (`KHR_materials_specular`).
    pub specular_color: [f64; 3],
}

impl PbrProperties {
    /// Construct opaque PBR properties with default `ior = 1.5` and full specular intensity.
    pub fn new(
        name: impl Into<String>,
        base_color: [f64; 3],
        metallic: f64,
        roughness: f64,
    ) -> Self {
        Self {
            name: name.into(),
            base_color: clamp_rgb(base_color),
            metallic: metallic.clamp(0.0, 1.0),
            roughness: roughness.clamp(0.0, 1.0),
            opacity: 1.0,
            ior: 1.5,
            specular_intensity: 1.0,
            specular_color: [1.0, 1.0, 1.0],
        }
    }

    /// Construct metallic conductor PBR properties (`metallic = 1.0`, `opacity = 1.0`).
    pub fn conductor(name: impl Into<String>, base_color: [f64; 3], roughness: f64) -> Self {
        Self::new(name, base_color, 1.0, roughness)
    }

    /// Construct dielectric PBR properties (`metallic = 0.0`) with explicit `opacity` and `ior`.
    pub fn dielectric(
        name: impl Into<String>,
        base_color: [f64; 3],
        roughness: f64,
        opacity: f64,
        ior: f64,
    ) -> Self {
        Self {
            name: name.into(),
            base_color: clamp_rgb(base_color),
            metallic: 0.0,
            roughness: roughness.clamp(0.0, 1.0),
            opacity: opacity.clamp(0.0, 1.0),
            ior: ior.max(1.0),
            specular_intensity: 1.0,
            specular_color: [1.0, 1.0, 1.0],
        }
    }

    /// Alias for [`PbrProperties::metallic`], matching upstream `pbr.values.metalness`.
    #[inline]
    pub fn metalness(&self) -> f64 {
        self.metallic
    }

    /// Alias for [`PbrProperties::base_color`], matching upstream `pbr.values.color`.
    #[inline]
    pub fn color(&self) -> [f64; 3] {
        self.base_color
    }

    /// Display color in sRGB `[r, g, b, opacity]` used when assigning a material
    /// to a shape without an explicit color override.
    ///
    /// Mirrors upstream `PbrProperties.interpolate_color()`.
    #[inline]
    pub fn interpolate_color(&self) -> [f64; 4] {
        [
            self.base_color[0],
            self.base_color[1],
            self.base_color[2],
            self.opacity,
        ]
    }

    /// Linear-space RGB base color (`[r, g, b]`).
    #[inline]
    pub fn linear_rgb(&self) -> [f64; 3] {
        srgb_rgb_to_linear(self.base_color)
    }

    /// glTF 2.0 `pbrMetallicRoughness.baseColorFactor` (`[r_lin, g_lin, b_lin, opacity]`).
    #[inline]
    pub fn gltf_base_color_factor(&self) -> [f64; 4] {
        let [r, g, b] = self.linear_rgb();
        [r, g, b, self.opacity]
    }

    /// Return a copy with updated `base_color` (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn with_base_color(mut self, base_color: [f64; 3]) -> Self {
        self.base_color = clamp_rgb(base_color);
        self
    }

    /// Return a copy with updated `metallic` factor (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn with_metallic(mut self, metallic: f64) -> Self {
        self.metallic = metallic.clamp(0.0, 1.0);
        self
    }

    /// Return a copy with updated `roughness` factor (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn with_roughness(mut self, roughness: f64) -> Self {
        self.roughness = roughness.clamp(0.0, 1.0);
        self
    }

    /// Return a copy with updated `opacity` factor (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn with_opacity(mut self, opacity: f64) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// Return a copy with updated index of refraction (`>= 1.0`).
    #[inline]
    pub fn with_ior(mut self, ior: f64) -> Self {
        self.ior = ior.max(1.0);
        self
    }

    /// Return a copy with updated specular intensity and tint.
    #[inline]
    pub fn with_specular(mut self, intensity: f64, color: [f64; 3]) -> Self {
        self.specular_intensity = intensity.clamp(0.0, 1.0);
        self.specular_color = clamp_rgb(color);
        self
    }
}

/// Post-manufacturing surface treatment applied to a [`Material`].
///
/// Applying a finish modifies surface appearance ([`PbrProperties`]) and nominal
/// surface roughness ($R_a$) while keeping the underlying substrate [`Material`]
/// and its bulk density unchanged.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum SurfaceFinish {
    /// Optical or buffing-wheel mirror finish ($R_a \approx 0.02\ \mu\text{m}$).
    Mirror,
    /// Fine mechanical polish ($R_a \approx 0.05\ \mu\text{m}$).
    Polished,
    /// Standard CNC/lathe as-machined surface ($R_a \approx 1.6\ \mu\text{m}$).
    Machined,
    /// Unidirectional abrasive brushed grain ($R_a \approx 0.8\ \mu\text{m}$).
    Brushed,
    /// Smooth satin sheen ($R_a \approx 0.6\ \mu\text{m}$).
    Satin,
    /// Fine abrasive sanding ($R_a \approx 1.2\ \mu\text{m}$).
    FineSanding,
    /// Glass-bead media blasted satin-matte finish ($R_a \approx 3.2\ \mu\text{m}$).
    BeadBlast,
    /// Coarse abrasive grit/sandblasted texture ($R_a \approx 6.3\ \mu\text{m}$).
    Sandblasted,
    /// Diffuse matte finish ($R_a \approx 6.3\ \mu\text{m}$).
    Matte,
    /// Additive manufacturing (FDM/SLS) as-printed surface ($R_a \approx 12.5\ \mu\text{m}$).
    AsPrinted,
    /// Chemical black-oxide conversion coating (common on steel fasteners and hardware).
    BlackOxide,
    /// Bright decorative/hard chromium electroplating.
    Chrome,
    /// Bright nickel electroplating.
    NickelPlate,
    /// Decorative or electrical contact gold electroplating.
    GoldPlate,
    /// Zinc electroplating / passivation.
    ZincPlate,
    /// Dyed or clear anodic oxide coating (primarily for aluminum and titanium).
    Anodized {
        /// Dyed oxide sRGB `[r, g, b]` color.
        color: [f64; 3],
        /// Whether the part was bead-blasted (`true`) prior to anodizing.
        matte: bool,
    },
    /// Thermoset polymer powder coating.
    PowderCoat {
        /// Coating sRGB `[r, g, b]` color.
        color: [f64; 3],
        /// Perceptual surface roughness in `[0.0, 1.0]`.
        roughness: f64,
    },
    /// Liquid paint topcoat.
    Painted {
        /// Paint sRGB `[r, g, b]` color.
        color: [f64; 3],
        /// Perceptual surface roughness in `[0.0, 1.0]`.
        roughness: f64,
    },
    /// Glossy transparent lacquer or varnish coat.
    ClearCoat,
    /// Penetrating oil finish (e.g. tung/linseed oil on hardwood).
    Oiled,
}

/// Type alias matching upstream `Finish` naming alongside [`SurfaceFinish`].
pub type Finish = SurfaceFinish;

impl SurfaceFinish {
    /// Canonical display name matching upstream `bd_materials` finish names
    /// (e.g. `"Brushed"`, `"BeadBlast"`, `"FineSanding"`, `"BlackOxide"`).
    pub fn name(&self) -> &'static str {
        match self {
            Self::Mirror => "Mirror",
            Self::Polished => "Polished",
            Self::Machined => "Machined",
            Self::Brushed => "Brushed",
            Self::Satin => "Satin",
            Self::FineSanding => "FineSanding",
            Self::BeadBlast => "BeadBlast",
            Self::Sandblasted => "Sandblasted",
            Self::Matte => "Matte",
            Self::AsPrinted => "AsPrinted",
            Self::BlackOxide => "BlackOxide",
            Self::Chrome => "Chrome",
            Self::NickelPlate => "NickelPlate",
            Self::GoldPlate => "GoldPlate",
            Self::ZincPlate => "ZincPlate",
            Self::Anodized { .. } => "Anodized",
            Self::PowderCoat { .. } => "PowderCoat",
            Self::Painted { .. } => "Painted",
            Self::ClearCoat => "ClearCoat",
            Self::Oiled => "Oiled",
        }
    }

    /// Representative arithmetic-average surface roughness $R_a$ in micrometers ($\mu\text{m}$).
    pub fn surface_roughness_ra_um(&self) -> f64 {
        match self {
            Self::Mirror => 0.02,
            Self::Polished => 0.05,
            Self::Chrome => 0.05,
            Self::GoldPlate => 0.08,
            Self::ClearCoat => 0.10,
            Self::NickelPlate => 0.15,
            Self::Satin => 0.60,
            Self::Brushed => 0.80,
            Self::Oiled => 1.00,
            Self::FineSanding => 1.20,
            Self::BlackOxide => 1.20,
            Self::Anodized { matte: false, .. } => 0.80,
            Self::Anodized { matte: true, .. } => 3.20,
            Self::Machined => 1.60,
            Self::ZincPlate => 1.60,
            Self::Painted { roughness, .. } => 0.2 + roughness.clamp(0.0, 1.0) * 3.0,
            Self::PowderCoat { roughness, .. } => 0.8 + roughness.clamp(0.0, 1.0) * 5.0,
            Self::BeadBlast => 3.20,
            Self::Sandblasted => 6.30,
            Self::Matte => 6.30,
            Self::AsPrinted => 12.50,
        }
    }

    /// Compute the resulting [`PbrProperties`] when this finish is applied to a
    /// substrate's intrinsic `base` PBR appearance.
    pub fn apply_to_pbr(&self, base: &PbrProperties) -> PbrProperties {
        let mut out = base.clone();
        out.name = format!("{}:{}", base.name, normalize_key(self.name()));

        match self {
            Self::Mirror => {
                out.roughness = 0.0;
            }
            Self::Polished => {
                out.roughness = 0.03;
            }
            Self::Machined => {
                out.roughness = 0.25;
            }
            Self::Brushed => {
                out.roughness = 0.35;
            }
            Self::Satin => {
                out.roughness = 0.30;
            }
            Self::FineSanding => {
                out.roughness = 0.40;
            }
            Self::BeadBlast => {
                out.roughness = 0.55;
            }
            Self::Sandblasted => {
                out.roughness = 0.70;
            }
            Self::Matte => {
                out.roughness = 0.78;
            }
            Self::AsPrinted => {
                out.roughness = 0.65;
            }
            Self::BlackOxide => {
                out.base_color = [0.12, 0.12, 0.13];
                out.metallic = 0.35;
                out.roughness = 0.45;
                out.opacity = 1.0;
            }
            Self::Chrome => {
                out.base_color = [0.77, 0.78, 0.78];
                out.metallic = 1.0;
                out.roughness = 0.03;
                out.opacity = 1.0;
            }
            Self::NickelPlate => {
                out.base_color = [0.83, 0.81, 0.75];
                out.metallic = 1.0;
                out.roughness = 0.08;
                out.opacity = 1.0;
            }
            Self::GoldPlate => {
                out.base_color = [1.000, 0.866, 0.373];
                out.metallic = 1.0;
                out.roughness = 0.04;
                out.opacity = 1.0;
            }
            Self::ZincPlate => {
                out.base_color = [0.82, 0.84, 0.86];
                out.metallic = 1.0;
                out.roughness = 0.28;
                out.opacity = 1.0;
            }
            Self::Anodized { color, matte } => {
                out.base_color = clamp_rgb(*color);
                out.metallic = if *matte { 0.65 } else { 0.85 };
                out.roughness = if *matte { 0.50 } else { 0.22 };
                out.opacity = 1.0;
            }
            Self::PowderCoat { color, roughness } => {
                out.base_color = clamp_rgb(*color);
                out.metallic = 0.0;
                out.roughness = roughness.clamp(0.0, 1.0);
                out.opacity = 1.0;
                out.ior = 1.5;
            }
            Self::Painted { color, roughness } => {
                out.base_color = clamp_rgb(*color);
                out.metallic = 0.0;
                out.roughness = roughness.clamp(0.0, 1.0);
                out.opacity = 1.0;
                out.ior = 1.5;
            }
            Self::ClearCoat => {
                out.roughness = (base.roughness * 0.25).min(0.12);
                out.specular_intensity = 1.0;
            }
            Self::Oiled => {
                out.base_color = [
                    (base.base_color[0] * 0.90).clamp(0.0, 1.0),
                    (base.base_color[1] * 0.88).clamp(0.0, 1.0),
                    (base.base_color[2] * 0.84).clamp(0.0, 1.0),
                ];
                out.roughness = (base.roughness * 0.65).clamp(0.20, 0.45);
            }
        }
        out
    }

    /// Parse a surface finish preset by case- and separator-insensitive name.
    pub fn from_name(name: &str) -> Option<Self> {
        match normalize_key(name).as_str() {
            "mirror" | "mirror_polished" => Some(Self::Mirror),
            "polished" | "polish" | "buffed" => Some(Self::Polished),
            "machined" | "as_machined" | "cnc" | "milled" | "turned" => Some(Self::Machined),
            "brushed" | "brush" => Some(Self::Brushed),
            "satin" => Some(Self::Satin),
            "fine_sanding" | "sanded" | "fine_sanded" => Some(Self::FineSanding),
            "bead_blast" | "bead_blasted" | "beadblast" | "media_blasted" => Some(Self::BeadBlast),
            "sandblasted" | "sand_blast" | "sand_blasted" | "grit_blasted" => {
                Some(Self::Sandblasted)
            }
            "matte" | "flat" => Some(Self::Matte),
            "as_printed" | "printed" | "fdm" | "sls" => Some(Self::AsPrinted),
            "black_oxide" | "blackoxide" => Some(Self::BlackOxide),
            "chrome" | "chrome_plate" | "chrome_plated" | "chromium" => Some(Self::Chrome),
            "nickel" | "nickel_plate" | "nickel_plated" => Some(Self::NickelPlate),
            "gold_plate" | "gold_plated" => Some(Self::GoldPlate),
            "zinc_plate" | "zinc_plated" | "galvanized" => Some(Self::ZincPlate),
            "anodized" | "anodize" | "clear_anodized" => Some(Self::Anodized {
                color: [0.88, 0.89, 0.90],
                matte: false,
            }),
            "black_anodized" => Some(Self::Anodized {
                color: [0.10, 0.10, 0.11],
                matte: true,
            }),
            "red_anodized" => Some(Self::Anodized {
                color: [0.78, 0.14, 0.16],
                matte: false,
            }),
            "blue_anodized" => Some(Self::Anodized {
                color: [0.14, 0.36, 0.78],
                matte: false,
            }),
            "powder_coat" | "powder_coated" => Some(Self::PowderCoat {
                color: [0.15, 0.15, 0.16],
                roughness: 0.45,
            }),
            "painted" | "paint" => Some(Self::Painted {
                color: [0.85, 0.85, 0.85],
                roughness: 0.30,
            }),
            "clear_coat" | "clearcoat" | "lacquered" | "lacquer" | "varnished" => {
                Some(Self::ClearCoat)
            }
            "oiled" | "oil" => Some(Self::Oiled),
            _ => None,
        }
    }
}

impl fmt::Display for SurfaceFinish {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for SurfaceFinish {
    type Err = B123dError;

    fn from_str(s: &str) -> Result<Self> {
        Self::from_name(s)
            .ok_or_else(|| B123dError::invalid_argument(format!("unknown surface finish: {s:?}")))
    }
}

/// Physical engineering substance with bulk density, mechanical/thermal property
/// ranges, and intrinsic PBR appearance.
///
/// Mirrors the inner substance object (`FinishedMaterial.material`) in upstream
/// `bd_materials`. All properties use fixed canonical units (listed in
/// [`PROPERTY_UNITS`]); in particular, `density` is always in $\text{kg/m}^3$.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Material {
    /// Canonical grade/material identifier (e.g. `"Brass_C360_HALF_HARD"`, `"Alu_G6061_T6"`).
    pub name: String,
    /// Short family identifier (e.g. `"brass"`, `"aluminum"`, `"walnut"`).
    pub family: String,
    /// Broad material category.
    pub category: MaterialCategory,
    /// Bulk mass density in $\text{kg/m}^3$.
    pub density: f64,
    /// Young's modulus ($E$) in $\text{GPa}$.
    pub modulus_of_elasticity: Option<PropertyRange>,
    /// Shear modulus ($G$) in $\text{GPa}$.
    pub shear_modulus: Option<PropertyRange>,
    /// Poisson's ratio ($\nu$), dimensionless.
    pub poisson_ratio: Option<PropertyRange>,
    /// Ultimate tensile strength in $\text{MPa}$.
    pub tensile_strength: Option<PropertyRange>,
    /// Tensile yield strength in $\text{MPa}$.
    pub yield_strength: Option<PropertyRange>,
    /// Shear strength in $\text{MPa}$.
    pub shear_strength: Option<PropertyRange>,
    /// Compressive strength parallel to grain/fiber in $\text{MPa}$ (wood/composites).
    pub compressive_strength_parallel: Option<PropertyRange>,
    /// Flexural modulus of rupture in $\text{MPa}$ (wood/ceramics).
    pub modulus_of_rupture: Option<PropertyRange>,
    /// Indentation hardness value in `hardness_scale`.
    pub hardness: Option<PropertyRange>,
    /// Hardness scale designation (e.g. `"HB"`, `"HRC"`, `"Shore A"`, `"Shore D"`).
    pub hardness_scale: Option<String>,
    /// Janka wood hardness in $\text{N}$.
    pub janka_hardness: Option<PropertyRange>,
    /// Elongation at break in `%`.
    pub elongation_at_break: Option<PropertyRange>,
    /// Melting or liquidus/solidus temperature range in `°C`.
    pub melting_temperature: Option<PropertyRange>,
    /// Polymer/glass transition temperature ($T_g$) in `°C`.
    pub glass_transition_temperature: Option<PropertyRange>,
    /// Heat deflection temperature (HDT) in `°C`.
    pub heat_deflection_temperature: Option<PropertyRange>,
    /// Maximum continuous service temperature in `°C`.
    pub max_service_temp: Option<PropertyRange>,
    /// Specific heat capacity ($c_p$) in $\text{J/(kg}\cdot\text{K)}$.
    pub specific_heat_capacity: Option<PropertyRange>,
    /// Thermal conductivity ($k$) in $\text{W/(m}\cdot\text{K)}$.
    pub thermal_conductivity: Option<PropertyRange>,
    /// Linear coefficient of thermal expansion ($\alpha$) in $1/\text{K}$.
    pub thermal_expansion: Option<PropertyRange>,
    /// Intrinsic (uncoated/unfinished) PBR rendering properties.
    pub base_pbr: PbrProperties,
}

impl Material {
    /// Construct a custom material requiring only a name and SI density ($\text{kg/m}^3$).
    ///
    /// Returns [`B123dError::InvalidArgument`] if `density_kg_m3` is negative or non-finite.
    pub fn custom(name: impl Into<String>, density_kg_m3: f64) -> Result<Self> {
        let name_str = name.into();
        let pbr = PbrProperties::dielectric(name_str.clone(), [0.75, 0.75, 0.75], 0.40, 1.0, 1.5);
        Self::custom_in_category(name_str, MaterialCategory::Custom, density_kg_m3, pbr)
    }

    /// Construct a custom material in a specific [`MaterialCategory`] with custom [`PbrProperties`].
    pub fn custom_in_category(
        name: impl Into<String>,
        category: MaterialCategory,
        density_kg_m3: f64,
        base_pbr: PbrProperties,
    ) -> Result<Self> {
        validate_density(density_kg_m3)?;
        let name_str = name.into();
        let family = normalize_key(&name_str);
        Ok(Self {
            name: name_str,
            family,
            category,
            density: density_kg_m3,
            modulus_of_elasticity: None,
            shear_modulus: None,
            poisson_ratio: None,
            tensile_strength: None,
            yield_strength: None,
            shear_strength: None,
            compressive_strength_parallel: None,
            modulus_of_rupture: None,
            hardness: None,
            hardness_scale: None,
            janka_hardness: None,
            elongation_at_break: None,
            melting_temperature: None,
            glass_transition_temperature: None,
            heat_deflection_temperature: None,
            max_service_temp: None,
            specific_heat_capacity: None,
            thermal_conductivity: None,
            thermal_expansion: None,
            base_pbr,
        })
    }

    /// Return a copy of this material with an overridden SI density in $\text{kg/m}^3$
    /// (matching upstream `metals.brass(density=0.0)` and `plastics.abs_(density=1020)`).
    pub fn with_density(mut self, density_kg_m3: f64) -> Result<Self> {
        validate_density(density_kg_m3)?;
        self.density = density_kg_m3;
        Ok(self)
    }

    /// Density in SI $\text{kg/m}^3$.
    #[inline]
    pub fn kg_per_m3(&self) -> f64 {
        self.density
    }

    /// Density converted to $\text{g/cm}^3$ ($1\ \text{g/cm}^3 = 1000\ \text{kg/m}^3$).
    #[inline]
    pub fn g_per_cm3(&self) -> f64 {
        self.density * 1e-3
    }

    /// Density converted to $\text{g/mm}^3$ ($1\ \text{kg/m}^3 = 10^{-6}\ \text{g/mm}^3$),
    /// the default `build123d` unit pair (`Unit.G`, `Unit.MM`).
    #[inline]
    pub fn g_per_mm3(&self) -> f64 {
        self.density * 1e-6
    }

    /// Density converted to $\text{lb/in}^3$ using exact international inch (`0.0254 m`)
    /// and pound (`0.45359237 kg`).
    #[inline]
    pub fn lb_per_in3(&self) -> f64 {
        self.density * (METERS_PER_INCH * METERS_PER_INCH * METERS_PER_INCH) / KG_PER_LB
    }

    /// Density converted to $\text{lb/ft}^3$.
    #[inline]
    pub fn lb_per_ft3(&self) -> f64 {
        self.density * (METERS_PER_FOOT * METERS_PER_FOOT * METERS_PER_FOOT) / KG_PER_LB
    }

    /// Convert density from $\text{kg/m}^3$ into arbitrary `mass_unit / length_unit³`,
    /// given `meters_per_length_unit` and `kg_per_mass_unit`.
    pub fn density_in(&self, meters_per_length_unit: f64, kg_per_mass_unit: f64) -> Result<f64> {
        if !meters_per_length_unit.is_finite() || meters_per_length_unit <= 0.0 {
            return Err(B123dError::invalid_argument(
                "meters_per_length_unit must be finite and positive",
            ));
        }
        if !kg_per_mass_unit.is_finite() || kg_per_mass_unit <= 0.0 {
            return Err(B123dError::invalid_argument(
                "kg_per_mass_unit must be finite and positive",
            ));
        }
        Ok(self.density * meters_per_length_unit.powi(3) / kg_per_mass_unit)
    }

    /// Compute mass in grams for a volume expressed in $\text{mm}^3$ (default `build123d` units).
    #[inline]
    pub fn mass_g_for_volume_mm3(&self, volume_mm3: f64) -> f64 {
        volume_mm3 * self.g_per_mm3()
    }

    /// Compute mass in the target `mass_unit` for a unitless OCCT `volume` measured
    /// in `length_unit³`.
    pub fn mass_for_volume(
        &self,
        volume: f64,
        meters_per_length_unit: f64,
        kg_per_mass_unit: f64,
    ) -> Result<f64> {
        Ok(volume * self.density_in(meters_per_length_unit, kg_per_mass_unit)?)
    }

    /// Intrinsic sRGB base color `[r, g, b]`.
    #[inline]
    pub fn base_color(&self) -> [f64; 3] {
        self.base_pbr.base_color
    }

    /// Intrinsic PBR metallic factor in `[0.0, 1.0]`.
    #[inline]
    pub fn metallic(&self) -> f64 {
        self.base_pbr.metallic
    }

    /// Intrinsic PBR surface roughness in `[0.0, 1.0]`.
    #[inline]
    pub fn roughness(&self) -> f64 {
        self.base_pbr.roughness
    }

    /// Intrinsic PBR opacity in `[0.0, 1.0]`.
    #[inline]
    pub fn opacity(&self) -> f64 {
        self.base_pbr.opacity
    }

    /// Intrinsic dielectric index of refraction.
    #[inline]
    pub fn ior(&self) -> f64 {
        self.base_pbr.ior
    }

    /// Wrap this material into an unfinished [`FinishedMaterial`].
    #[inline]
    pub fn into_finished(self) -> FinishedMaterial {
        FinishedMaterial::new(self)
    }

    /// Wrap this material with a [`SurfaceFinish`] into a [`FinishedMaterial`].
    #[inline]
    pub fn with_finish(self, finish: SurfaceFinish) -> FinishedMaterial {
        FinishedMaterial::with_finish(self, finish)
    }
}

impl fmt::Display for Material {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.name)?;
        writeln!(f, "  # mechanical properties")?;
        if let Some(r) = self.compressive_strength_parallel {
            writeln!(f, "  compressive_strength_parallel  {r} MPa")?;
        }
        writeln!(f, "  density                        {} kg/m³", self.density)?;
        if let Some(r) = self.elongation_at_break {
            writeln!(f, "  elongation_at_break            {r} %")?;
        }
        if let Some(r) = self.hardness {
            let scale = self.hardness_scale.as_deref().unwrap_or("");
            if scale.is_empty() {
                writeln!(f, "  hardness                       {r}")?;
            } else {
                writeln!(f, "  hardness                       {r} {scale}")?;
            }
        }
        if let Some(r) = self.janka_hardness {
            writeln!(f, "  janka_hardness                 {r} N")?;
        }
        if let Some(r) = self.modulus_of_elasticity {
            writeln!(f, "  modulus_of_elasticity          {r} GPa")?;
        }
        if let Some(r) = self.modulus_of_rupture {
            writeln!(f, "  modulus_of_rupture             {r} MPa")?;
        }
        if let Some(r) = self.poisson_ratio {
            writeln!(f, "  poisson_ratio                  {r}")?;
        }
        if let Some(r) = self.shear_modulus {
            writeln!(f, "  shear_modulus                  {r} GPa")?;
        }
        if let Some(r) = self.shear_strength {
            writeln!(f, "  shear_strength                 {r} MPa")?;
        }
        if let Some(r) = self.tensile_strength {
            writeln!(f, "  tensile_strength               {r} MPa")?;
        }
        if let Some(r) = self.yield_strength {
            writeln!(f, "  yield_strength                 {r} MPa")?;
        }

        let has_thermal = self.glass_transition_temperature.is_some()
            || self.heat_deflection_temperature.is_some()
            || self.max_service_temp.is_some()
            || self.melting_temperature.is_some()
            || self.specific_heat_capacity.is_some()
            || self.thermal_conductivity.is_some()
            || self.thermal_expansion.is_some();

        if has_thermal {
            writeln!(f, "  # thermal properties")?;
            if let Some(r) = self.glass_transition_temperature {
                writeln!(f, "  glass_transition_temperature   {r} °C")?;
            }
            if let Some(r) = self.heat_deflection_temperature {
                writeln!(f, "  heat_deflection_temperature    {r} °C")?;
            }
            if let Some(r) = self.max_service_temp {
                writeln!(f, "  max_service_temp               {r} °C")?;
            }
            if let Some(r) = self.melting_temperature {
                writeln!(f, "  melting_temperature            {r} °C")?;
            }
            if let Some(r) = self.specific_heat_capacity {
                writeln!(f, "  specific_heat_capacity         {r} J/(kg·K)")?;
            }
            if let Some(r) = self.thermal_conductivity {
                writeln!(f, "  thermal_conductivity           {r} W/(m·K)")?;
            }
            if let Some(r) = self.thermal_expansion {
                writeln!(f, "  thermal_expansion              {r} 1/K")?;
            }
        }
        Ok(())
    }
}

impl FromStr for Material {
    type Err = B123dError;

    fn from_str(s: &str) -> Result<Self> {
        material_by_name(s)
            .ok_or_else(|| B123dError::invalid_argument(format!("unknown material: {s:?}")))
    }
}

/// A [`Material`] combined with an optional [`SurfaceFinish`], resolved
/// [`PbrProperties`], and UV texture transform settings.
///
/// This is the primary material handle stored on shapes, assemblies, and builders,
/// matching `bd_materials.FinishedMaterial` in upstream `build123d`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct FinishedMaterial {
    /// Underlying physical substance and mechanical/thermal properties.
    pub material: Material,
    /// Applied post-processing surface finish, if any.
    pub finish: Option<SurfaceFinish>,
    /// Effective PBR appearance (incorporating `finish` or an explicit override).
    pub pbr: PbrProperties,
    /// Texture UV scale `(u, v)`, defaulting to `[1.0, 1.0]`.
    pub scale: [f64; 2],
    /// Texture UV rotation in degrees, defaulting to `0.0`.
    pub rotation: f64,
    /// Whether glTF export should normalize surface UVs for uniform texture scale.
    pub normalize_uvs: bool,
}

impl FinishedMaterial {
    /// Wrap a [`Material`] with no surface finish and default texture transforms.
    pub fn new(material: Material) -> Self {
        let pbr = material.base_pbr.clone();
        Self {
            material,
            finish: None,
            pbr,
            scale: [1.0, 1.0],
            rotation: 0.0,
            normalize_uvs: true,
        }
    }

    /// Construct a [`FinishedMaterial`] by applying `finish` to `material`.
    ///
    /// Bulk density and mechanical properties remain unchanged; only `finish` and
    /// `pbr` are updated.
    pub fn with_finish(material: Material, finish: SurfaceFinish) -> Self {
        let pbr = finish.apply_to_pbr(&material.base_pbr);
        Self {
            material,
            finish: Some(finish),
            pbr,
            scale: [1.0, 1.0],
            rotation: 0.0,
            normalize_uvs: true,
        }
    }

    /// Construct a [`FinishedMaterial`] with full control over optional finish,
    /// explicit PBR override, and UV texture transforms.
    ///
    /// Mirrors upstream `FinishedMaterial(material, finish=..., pbr=..., scale=..., rotation=...)`,
    /// including the validation guard that `pbr_override` cannot be combined with
    /// custom `scale` or `rotation`.
    pub fn try_new(
        material: Material,
        finish: Option<SurfaceFinish>,
        pbr_override: Option<PbrProperties>,
        scale: Option<[f64; 2]>,
        rotation: Option<f64>,
    ) -> Result<Self> {
        if pbr_override.is_some() && (scale.is_some() || rotation.is_some()) {
            return Err(B123dError::invalid_argument(
                "pbr override cannot be combined with custom texture scale or rotation",
            ));
        }

        let pbr = match (pbr_override, &finish) {
            (Some(custom_pbr), _) => custom_pbr,
            (None, Some(f)) => f.apply_to_pbr(&material.base_pbr),
            (None, None) => material.base_pbr.clone(),
        };

        Ok(Self {
            material,
            finish,
            pbr,
            scale: scale.unwrap_or([1.0, 1.0]),
            rotation: rotation.unwrap_or(0.0),
            normalize_uvs: true,
        })
    }

    /// Return a new [`FinishedMaterial`] with `finish` applied to the underlying substrate.
    pub fn apply_finish(mut self, finish: SurfaceFinish) -> Self {
        self.pbr = finish.apply_to_pbr(&self.material.base_pbr);
        self.finish = Some(finish);
        self
    }

    /// Return a copy with an overridden substrate density in $\text{kg/m}^3$.
    pub fn with_density(mut self, density_kg_m3: f64) -> Result<Self> {
        self.material = self.material.with_density(density_kg_m3)?;
        Ok(self)
    }

    /// Return a copy with updated UV `scale` and `rotation` (degrees).
    pub fn with_texture_transform(mut self, scale: [f64; 2], rotation_deg: f64) -> Self {
        self.scale = scale;
        self.rotation = rotation_deg;
        self
    }

    /// Return a copy with an explicit [`PbrProperties`] override.
    ///
    /// Fails if non-default texture `scale` or `rotation` has already been set.
    pub fn with_pbr_override(mut self, pbr: PbrProperties) -> Result<Self> {
        if self.scale != [1.0, 1.0] || self.rotation != 0.0 {
            return Err(B123dError::invalid_argument(
                "pbr override cannot be combined with non-default texture scale or rotation",
            ));
        }
        self.pbr = pbr;
        Ok(self)
    }

    /// Canonical material identifier (e.g. `"Brass_C360_HALF_HARD"`).
    #[inline]
    pub fn canonical_name(&self) -> &str {
        &self.material.name
    }

    /// Material category.
    #[inline]
    pub fn category(&self) -> MaterialCategory {
        self.material.category
    }

    /// Bulk mass density in SI $\text{kg/m}^3$.
    #[inline]
    pub fn density(&self) -> f64 {
        self.material.density
    }

    /// Bulk mass density in SI $\text{kg/m}^3$.
    #[inline]
    pub fn kg_per_m3(&self) -> f64 {
        self.material.kg_per_m3()
    }

    /// Bulk mass density in $\text{g/cm}^3$.
    #[inline]
    pub fn g_per_cm3(&self) -> f64 {
        self.material.g_per_cm3()
    }

    /// Bulk mass density in $\text{g/mm}^3$.
    #[inline]
    pub fn g_per_mm3(&self) -> f64 {
        self.material.g_per_mm3()
    }

    /// Bulk mass density in $\text{lb/in}^3$.
    #[inline]
    pub fn lb_per_in3(&self) -> f64 {
        self.material.lb_per_in3()
    }

    /// Bulk mass density in $\text{lb/ft}^3$.
    #[inline]
    pub fn lb_per_ft3(&self) -> f64 {
        self.material.lb_per_ft3()
    }

    /// Compute mass in grams for a volume in $\text{mm}^3$.
    #[inline]
    pub fn mass_g_for_volume_mm3(&self, volume_mm3: f64) -> f64 {
        self.material.mass_g_for_volume_mm3(volume_mm3)
    }

    /// Compute mass in the target `mass_unit` for a volume in `length_unit³`.
    #[inline]
    pub fn mass_for_volume(
        &self,
        volume: f64,
        meters_per_length_unit: f64,
        kg_per_mass_unit: f64,
    ) -> Result<f64> {
        self.material
            .mass_for_volume(volume, meters_per_length_unit, kg_per_mass_unit)
    }

    /// Effective PBR base color in sRGB `[r, g, b]`.
    #[inline]
    pub fn base_color(&self) -> [f64; 3] {
        self.pbr.base_color
    }

    /// Effective PBR metallic factor in `[0.0, 1.0]`.
    #[inline]
    pub fn metallic(&self) -> f64 {
        self.pbr.metallic
    }

    /// Effective PBR roughness factor in `[0.0, 1.0]`.
    #[inline]
    pub fn roughness(&self) -> f64 {
        self.pbr.roughness
    }

    /// Effective PBR opacity in `[0.0, 1.0]`.
    #[inline]
    pub fn opacity(&self) -> f64 {
        self.pbr.opacity
    }

    /// Effective PBR index of refraction.
    #[inline]
    pub fn ior(&self) -> f64 {
        self.pbr.ior
    }

    /// Display color in sRGB `[r, g, b, opacity]` for viewport shading.
    #[inline]
    pub fn interpolate_color(&self) -> [f64; 4] {
        self.pbr.interpolate_color()
    }

    /// glTF 2.0 linear RGBA `baseColorFactor` (`[r_lin, g_lin, b_lin, opacity]`).
    #[inline]
    pub fn gltf_base_color_factor(&self) -> [f64; 4] {
        self.pbr.gltf_base_color_factor()
    }
}

impl fmt::Display for FinishedMaterial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FinishedMaterial({}", self.material.name)?;
        if let Some(ref finish) = self.finish {
            write!(f, ", finish={}", finish.name())?;
        }
        if self.scale != [1.0, 1.0] {
            write!(f, ", scale=({:?}, {:?})", self.scale[0], self.scale[1])?;
        }
        if self.rotation != 0.0 {
            write!(f, ", rotation={:?}", self.rotation)?;
        }
        f.write_str(")")
    }
}

impl FromStr for FinishedMaterial {
    type Err = B123dError;

    fn from_str(s: &str) -> Result<Self> {
        resolve(s)
    }
}

/// Flexible material specification accepted by [`resolve_material`] and downstream
/// shape/builder setters (`Shape::set_material`, `Builder::set_material`).
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialSpec {
    /// Look up a material by catalog name, family, grade, or `"material:finish"` string.
    Name(String),
    /// Look up a catalog material by name and apply a [`SurfaceFinish`].
    NamedWithFinish {
        /// Material name, alias, or grade.
        name: String,
        /// Surface finish to apply.
        finish: SurfaceFinish,
    },
    /// Wrap an existing [`Material`] with no finish.
    Raw(Material),
    /// Wrap an existing [`Material`] with a [`SurfaceFinish`].
    RawWithFinish {
        /// Base substance.
        material: Material,
        /// Surface finish to apply.
        finish: SurfaceFinish,
    },
    /// Use an already constructed [`FinishedMaterial`] directly.
    Finished(FinishedMaterial),
}

impl From<&str> for MaterialSpec {
    fn from(value: &str) -> Self {
        Self::Name(value.to_owned())
    }
}

impl From<String> for MaterialSpec {
    fn from(value: String) -> Self {
        Self::Name(value)
    }
}

impl From<&String> for MaterialSpec {
    fn from(value: &String) -> Self {
        Self::Name(value.clone())
    }
}

impl From<(&str, SurfaceFinish)> for MaterialSpec {
    fn from((name, finish): (&str, SurfaceFinish)) -> Self {
        Self::NamedWithFinish {
            name: name.to_owned(),
            finish,
        }
    }
}

impl From<(String, SurfaceFinish)> for MaterialSpec {
    fn from((name, finish): (String, SurfaceFinish)) -> Self {
        Self::NamedWithFinish { name, finish }
    }
}

impl From<Material> for MaterialSpec {
    fn from(value: Material) -> Self {
        Self::Raw(value)
    }
}

impl From<&Material> for MaterialSpec {
    fn from(value: &Material) -> Self {
        Self::Raw(value.clone())
    }
}

impl From<(Material, SurfaceFinish)> for MaterialSpec {
    fn from((material, finish): (Material, SurfaceFinish)) -> Self {
        Self::RawWithFinish { material, finish }
    }
}

impl From<FinishedMaterial> for MaterialSpec {
    fn from(value: FinishedMaterial) -> Self {
        Self::Finished(value)
    }
}

impl From<&FinishedMaterial> for MaterialSpec {
    fn from(value: &FinishedMaterial) -> Self {
        Self::Finished(value.clone())
    }
}

/// Return the canonical material identifier of a [`FinishedMaterial`], matching
/// upstream `bd_materials.canonical_name(fm)`.
#[inline]
pub fn canonical_name(material: &FinishedMaterial) -> &str {
    material.canonical_name()
}

/// Resolve any [`MaterialSpec`] (name `&str`, `(name, finish)`, [`Material`], or
/// [`FinishedMaterial`]) into a fresh [`FinishedMaterial`] instance.
pub fn resolve_material(spec: impl Into<MaterialSpec>) -> Result<FinishedMaterial> {
    match spec.into() {
        MaterialSpec::Name(name) => resolve(&name),
        MaterialSpec::NamedWithFinish { name, finish } => resolve_with_finish(&name, finish),
        MaterialSpec::Raw(mat) => Ok(FinishedMaterial::new(mat)),
        MaterialSpec::RawWithFinish { material, finish } => {
            Ok(FinishedMaterial::with_finish(material, finish))
        }
        MaterialSpec::Finished(fm) => Ok(fm),
    }
}

/// Resolve a material by name, alias, grade, or `"material:finish"` syntax.
///
/// Normalization is case-insensitive and treats spaces, hyphens, slashes, and
/// underscores interchangeably (e.g. `"brass"`, `"BRASS"`,
/// `"brass_c360_half_hard"`, and `"Brass-C360-half hard"` all resolve to
/// `"Brass_C360_HALF_HARD"`).
///
/// Returns [`B123dError::InvalidArgument`] if the material (or optional `:finish`
/// suffix) is unknown.
pub fn resolve(name: &str) -> Result<FinishedMaterial> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(B123dError::invalid_argument(
            "material name must not be empty",
        ));
    }

    if let Some((mat_part, finish_part)) = trimmed.split_once(':') {
        let finish = SurfaceFinish::from_name(finish_part).ok_or_else(|| {
            B123dError::invalid_argument(format!(
                "unknown surface finish {finish_part:?} in material spec {name:?}"
            ))
        })?;
        return resolve_with_finish(mat_part, finish);
    }

    by_name(trimmed)
        .ok_or_else(|| B123dError::invalid_argument(format!("unknown material: {name:?}")))
}

/// Resolve a catalog material by name and apply `finish`.
pub fn resolve_with_finish(name: &str, finish: SurfaceFinish) -> Result<FinishedMaterial> {
    let mat = material_by_name(name)
        .ok_or_else(|| B123dError::invalid_argument(format!("unknown material: {name:?}")))?;
    Ok(FinishedMaterial::with_finish(mat, finish))
}

/// Look up a fresh [`FinishedMaterial`] from the built-in catalog by name, family,
/// or alias, returning `None` if not found.
pub fn by_name(name: &str) -> Option<FinishedMaterial> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((mat_part, finish_part)) = trimmed.split_once(':') {
        let mat = material_by_name(mat_part)?;
        let finish = SurfaceFinish::from_name(finish_part)?;
        return Some(FinishedMaterial::with_finish(mat, finish));
    }
    material_by_name(trimmed).map(FinishedMaterial::new)
}

/// Look up a raw [`Material`] from the built-in catalog by name, family, or alias.
pub fn material_by_name(name: &str) -> Option<Material> {
    let key = normalize_key(name);
    if key.is_empty() {
        return None;
    }
    CATALOG.iter().find_map(|entry| {
        let matches_canonical = normalize_key(entry.canonical_name) == key;
        let matches_family = entry.family == key;
        let matches_alias = entry.aliases.contains(&key.as_str());
        if matches_canonical || matches_family || matches_alias {
            Some((entry.build)())
        } else {
            None
        }
    })
}

/// Return all canonical material identifiers in the built-in catalog.
pub fn list_materials() -> &'static [&'static str] {
    CANONICAL_MATERIAL_NAMES
}

/// Return all short material family names in the built-in catalog.
pub fn list_material_families() -> &'static [&'static str] {
    MATERIAL_FAMILY_NAMES
}

/// Instantiate every built-in catalog material as an unfinished [`FinishedMaterial`].
pub fn all_materials() -> Vec<FinishedMaterial> {
    CATALOG
        .iter()
        .map(|entry| FinishedMaterial::new((entry.build)()))
        .collect()
}

// ---------------------------------------------------------------------------
// Upstream-style factory modules (`finishes`, `metals`, `plastics`, `wood`, `ceramics`)
// ---------------------------------------------------------------------------

/// Factory constructors for [`SurfaceFinish`] presets, mirroring `bd_materials.finishes`.
pub mod finishes {
    use super::SurfaceFinish;

    /// Mirror-polished finish ($R_a \approx 0.02\ \mu\text{m}$).
    #[inline]
    pub fn mirror() -> SurfaceFinish {
        SurfaceFinish::Mirror
    }

    /// Fine mechanical polish ($R_a \approx 0.05\ \mu\text{m}$).
    #[inline]
    pub fn polished() -> SurfaceFinish {
        SurfaceFinish::Polished
    }

    /// Standard CNC machined surface ($R_a \approx 1.6\ \mu\text{m}$).
    #[inline]
    pub fn machined() -> SurfaceFinish {
        SurfaceFinish::Machined
    }

    /// Unidirectional brushed finish ($R_a \approx 0.8\ \mu\text{m}$).
    #[inline]
    pub fn brushed() -> SurfaceFinish {
        SurfaceFinish::Brushed
    }

    /// Satin surface finish ($R_a \approx 0.6\ \mu\text{m}$).
    #[inline]
    pub fn satin() -> SurfaceFinish {
        SurfaceFinish::Satin
    }

    /// Fine sanded surface ($R_a \approx 1.2\ \mu\text{m}$).
    #[inline]
    pub fn fine_sanding() -> SurfaceFinish {
        SurfaceFinish::FineSanding
    }

    /// Glass-bead media blasted surface ($R_a \approx 3.2\ \mu\text{m}$).
    #[inline]
    pub fn bead_blast() -> SurfaceFinish {
        SurfaceFinish::BeadBlast
    }

    /// Coarse sandblasted surface ($R_a \approx 6.3\ \mu\text{m}$).
    #[inline]
    pub fn sandblasted() -> SurfaceFinish {
        SurfaceFinish::Sandblasted
    }

    /// Diffuse matte finish.
    #[inline]
    pub fn matte() -> SurfaceFinish {
        SurfaceFinish::Matte
    }

    /// Additive manufacturing as-printed surface.
    #[inline]
    pub fn as_printed() -> SurfaceFinish {
        SurfaceFinish::AsPrinted
    }

    /// Chemical black-oxide conversion coating.
    #[inline]
    pub fn black_oxide() -> SurfaceFinish {
        SurfaceFinish::BlackOxide
    }

    /// Bright chrome electroplating.
    #[inline]
    pub fn chrome() -> SurfaceFinish {
        SurfaceFinish::Chrome
    }

    /// Bright nickel electroplating.
    #[inline]
    pub fn nickel_plate() -> SurfaceFinish {
        SurfaceFinish::NickelPlate
    }

    /// Gold electroplating.
    #[inline]
    pub fn gold_plate() -> SurfaceFinish {
        SurfaceFinish::GoldPlate
    }

    /// Zinc electroplating.
    #[inline]
    pub fn zinc_plate() -> SurfaceFinish {
        SurfaceFinish::ZincPlate
    }

    /// Glossy dyed anodized finish with sRGB `color`.
    #[inline]
    pub fn anodize(color: [f64; 3]) -> SurfaceFinish {
        SurfaceFinish::Anodized {
            color,
            matte: false,
        }
    }

    /// Bead-blasted matte dyed anodized finish with sRGB `color`.
    #[inline]
    pub fn anodize_matte(color: [f64; 3]) -> SurfaceFinish {
        SurfaceFinish::Anodized { color, matte: true }
    }

    /// Powder-coated finish with sRGB `color` and default satin-matte roughness (`0.40`).
    #[inline]
    pub fn powder_coat(color: [f64; 3]) -> SurfaceFinish {
        SurfaceFinish::PowderCoat {
            color,
            roughness: 0.40,
        }
    }

    /// Painted finish with sRGB `color` and explicit `roughness`.
    #[inline]
    pub fn paint(color: [f64; 3], roughness: f64) -> SurfaceFinish {
        SurfaceFinish::Painted { color, roughness }
    }

    /// Glossy clear lacquer or varnish topcoat.
    #[inline]
    pub fn clear_coat() -> SurfaceFinish {
        SurfaceFinish::ClearCoat
    }

    /// Penetrating oil wood/metal finish.
    #[inline]
    pub fn oiled() -> SurfaceFinish {
        SurfaceFinish::Oiled
    }
}

/// Factory constructors for metallic alloys, mirroring `bd_materials.metals`.
pub mod metals {
    use super::{
        build_alloy_steel_4140, build_alu_6061_t6, build_alu_7075_t6, build_brass_c360,
        build_bronze_c932, build_carbon_steel_1045, build_cast_iron_gray, build_copper_c110,
        build_gold_24k, build_lead_pure, build_magnesium_az31b, build_mild_steel_a36,
        build_nickel_200, build_platinum_pure, build_silver_pure, build_stainless_304,
        build_stainless_316, build_tin_pure, build_titanium_gr2, build_titanium_gr5,
        build_tool_steel_d2, build_tungsten_pure, build_zinc_zamak3, FinishedMaterial, Material,
        MaterialCategory, PbrProperties, Result,
    };

    /// Aluminum 6061-T6 (`"Alu_G6061_T6"`, $2700\ \text{kg/m}^3$).
    pub fn aluminum() -> FinishedMaterial {
        FinishedMaterial::new(build_alu_6061_t6())
    }

    /// Aluminum 7075-T6 (`"Alu_G7075_T6"`, $2810\ \text{kg/m}^3$).
    pub fn aluminum_7075() -> FinishedMaterial {
        FinishedMaterial::new(build_alu_7075_t6())
    }

    /// Mild structural steel ASTM A36 (`"Steel_MILD_A36"`, $7800\ \text{kg/m}^3$).
    pub fn mild_steel() -> FinishedMaterial {
        FinishedMaterial::new(build_mild_steel_a36())
    }

    /// Alias for [`mild_steel`].
    pub fn steel() -> FinishedMaterial {
        mild_steel()
    }

    /// Medium carbon steel AISI 1045 (`"Steel_CARBON_1045"`, $7850\ \text{kg/m}^3$).
    pub fn carbon_steel() -> FinishedMaterial {
        FinishedMaterial::new(build_carbon_steel_1045())
    }

    /// Chromoly alloy steel AISI 4140 (`"Steel_ALLOY_4140"`, $7850\ \text{kg/m}^3$).
    pub fn alloy_steel() -> FinishedMaterial {
        FinishedMaterial::new(build_alloy_steel_4140())
    }

    /// Cold-work tool steel AISI D2 (`"Steel_TOOL_D2"`, $7700\ \text{kg/m}^3$).
    pub fn tool_steel() -> FinishedMaterial {
        FinishedMaterial::new(build_tool_steel_d2())
    }

    /// Austenitic stainless steel 304 (`"Stainless_G304_ANNEALED"`, $8000\ \text{kg/m}^3$).
    pub fn stainless() -> FinishedMaterial {
        FinishedMaterial::new(build_stainless_304())
    }

    /// Marine-grade austenitic stainless steel 316 (`"Stainless_G316_ANNEALED"`, $8000\ \text{kg/m}^3$).
    pub fn stainless_316() -> FinishedMaterial {
        FinishedMaterial::new(build_stainless_316())
    }

    /// Gray cast iron (`"CastIron_GRAY"`, $7200\ \text{kg/m}^3$).
    pub fn cast_iron() -> FinishedMaterial {
        FinishedMaterial::new(build_cast_iron_gray())
    }

    /// Free-cutting brass C36000 half-hard (`"Brass_C360_HALF_HARD"`, $8500\ \text{kg/m}^3$).
    pub fn brass() -> FinishedMaterial {
        FinishedMaterial::new(build_brass_c360())
    }

    /// Bearing bronze C93200 (`"Bronze_C932_CAST"`, $8800\ \text{kg/m}^3$).
    pub fn bronze() -> FinishedMaterial {
        FinishedMaterial::new(build_bronze_c932())
    }

    /// Electrolytic tough-pitch copper C11000 (`"Copper_C110_ANNEALED"`, $8960\ \text{kg/m}^3$).
    pub fn copper() -> FinishedMaterial {
        FinishedMaterial::new(build_copper_c110())
    }

    /// Titanium Grade 5 Ti-6Al-4V annealed (`"Titanium_GR5_ANNEALED"`, $4430\ \text{kg/m}^3$).
    pub fn titanium() -> FinishedMaterial {
        FinishedMaterial::new(build_titanium_gr5())
    }

    /// Commercially pure Titanium Grade 2 (`"Titanium_GR2_ANNEALED"`, $4510\ \text{kg/m}^3$).
    pub fn titanium_gr2() -> FinishedMaterial {
        FinishedMaterial::new(build_titanium_gr2())
    }

    /// Magnesium alloy AZ31B (`"Magnesium_AZ31B"`, $1770\ \text{kg/m}^3$).
    pub fn magnesium() -> FinishedMaterial {
        FinishedMaterial::new(build_magnesium_az31b())
    }

    /// Die-cast zinc alloy Zamak 3 (`"Zinc_ZAMAK3"`, $6600\ \text{kg/m}^3$).
    pub fn zinc() -> FinishedMaterial {
        FinishedMaterial::new(build_zinc_zamak3())
    }

    /// Commercially pure wrought Nickel 200 (`"Nickel_200"`, $8890\ \text{kg/m}^3$).
    pub fn nickel() -> FinishedMaterial {
        FinishedMaterial::new(build_nickel_200())
    }

    /// Pure lead (`"Lead_PURE"`, $11340\ \text{kg/m}^3$).
    pub fn lead() -> FinishedMaterial {
        FinishedMaterial::new(build_lead_pure())
    }

    /// Pure tin (`"Tin_PURE"`, $7310\ \text{kg/m}^3$).
    pub fn tin() -> FinishedMaterial {
        FinishedMaterial::new(build_tin_pure())
    }

    /// Pure tungsten (`"Tungsten_PURE"`, $19250\ \text{kg/m}^3$).
    pub fn tungsten() -> FinishedMaterial {
        FinishedMaterial::new(build_tungsten_pure())
    }

    /// Pure 24k gold (`"Gold_24K"`, $19300\ \text{kg/m}^3$).
    pub fn gold() -> FinishedMaterial {
        FinishedMaterial::new(build_gold_24k())
    }

    /// Pure silver (`"Silver_PURE"`, $10490\ \text{kg/m}^3$).
    pub fn silver() -> FinishedMaterial {
        FinishedMaterial::new(build_silver_pure())
    }

    /// Pure platinum (`"Platinum_PURE"`, $21450\ \text{kg/m}^3$).
    pub fn platinum() -> FinishedMaterial {
        FinishedMaterial::new(build_platinum_pure())
    }

    /// Define a custom metallic alloy with the given `name` and SI `density_kg_m3`,
    /// mirroring upstream `metals.custom_metal(name, density)`.
    pub fn custom_metal(name: impl Into<String>, density_kg_m3: f64) -> Result<FinishedMaterial> {
        let name_str = name.into();
        let pbr = PbrProperties::conductor(name_str.clone(), [0.80, 0.81, 0.82], 0.15);
        let mat =
            Material::custom_in_category(name_str, MaterialCategory::Metal, density_kg_m3, pbr)?;
        Ok(FinishedMaterial::new(mat))
    }
}

/// Factory constructors for polymers and elastomers, mirroring `bd_materials.plastics`.
pub mod plastics {
    use super::{
        build_abs, build_hdpe, build_neoprene, build_nylon_pa12, build_nylon_pa6, build_pc,
        build_peek, build_petg, build_pla, build_pmma_acrylic, build_pom_delrin, build_pp,
        build_ptfe, build_pvc, build_rubber_natural, build_silicone, build_tpu, FinishedMaterial,
        Material, MaterialCategory, PbrProperties, Result,
    };

    /// Acrylonitrile Butadiene Styrene (`"Plastic_ABS"`, $1040\ \text{kg/m}^3$).
    pub fn abs() -> FinishedMaterial {
        FinishedMaterial::new(build_abs())
    }

    /// Polylactic Acid (`"Plastic_PLA"`, $1240\ \text{kg/m}^3$).
    pub fn pla() -> FinishedMaterial {
        FinishedMaterial::new(build_pla())
    }

    /// Polyethylene Terephthalate Glycol (`"Plastic_PETG"`, $1270\ \text{kg/m}^3$).
    pub fn petg() -> FinishedMaterial {
        FinishedMaterial::new(build_petg())
    }

    /// Polyamide 6 / Nylon (`"Plastic_NYLON_PA6"`, $1140\ \text{kg/m}^3$).
    pub fn nylon() -> FinishedMaterial {
        FinishedMaterial::new(build_nylon_pa6())
    }

    /// Polyamide 12 / SLS Nylon (`"Plastic_NYLON_PA12"`, $1010\ \text{kg/m}^3$).
    pub fn nylon_pa12() -> FinishedMaterial {
        FinishedMaterial::new(build_nylon_pa12())
    }

    /// Polycarbonate (`"Plastic_PC"`, $1200\ \text{kg/m}^3$).
    pub fn pc() -> FinishedMaterial {
        FinishedMaterial::new(build_pc())
    }

    /// Polyoxymethylene / Acetal / Delrin (`"Plastic_POM_DELRIN"`, $1410\ \text{kg/m}^3$).
    pub fn pom() -> FinishedMaterial {
        FinishedMaterial::new(build_pom_delrin())
    }

    /// Polytetrafluoroethylene / Teflon (`"Plastic_PTFE"`, $2200\ \text{kg/m}^3$).
    pub fn ptfe() -> FinishedMaterial {
        FinishedMaterial::new(build_ptfe())
    }

    /// Polymethyl Methacrylate / Acrylic (`"Plastic_PMMA_ACRYLIC"`, $1180\ \text{kg/m}^3$).
    pub fn acrylic() -> FinishedMaterial {
        FinishedMaterial::new(build_pmma_acrylic())
    }

    /// Polyether Ether Ketone (`"Plastic_PEEK"`, $1320\ \text{kg/m}^3$).
    pub fn peek() -> FinishedMaterial {
        FinishedMaterial::new(build_peek())
    }

    /// High-Density Polyethylene (`"Plastic_HDPE"`, $955\ \text{kg/m}^3$).
    pub fn hdpe() -> FinishedMaterial {
        FinishedMaterial::new(build_hdpe())
    }

    /// Polypropylene (`"Plastic_PP"`, $905\ \text{kg/m}^3$).
    pub fn pp() -> FinishedMaterial {
        FinishedMaterial::new(build_pp())
    }

    /// Rigid Polyvinyl Chloride (`"Plastic_PVC"`, $1380\ \text{kg/m}^3$).
    pub fn pvc() -> FinishedMaterial {
        FinishedMaterial::new(build_pvc())
    }

    /// Thermoplastic Polyurethane (`"Elastomer_TPU"`, $1210\ \text{kg/m}^3$).
    pub fn tpu() -> FinishedMaterial {
        FinishedMaterial::new(build_tpu())
    }

    /// Vulcanized natural/engineering rubber (`"Elastomer_RUBBER_NATURAL"`, $1150\ \text{kg/m}^3$).
    pub fn rubber() -> FinishedMaterial {
        FinishedMaterial::new(build_rubber_natural())
    }

    /// Silicone elastomer (`"Elastomer_SILICONE"`, $1150\ \text{kg/m}^3$).
    pub fn silicone() -> FinishedMaterial {
        FinishedMaterial::new(build_silicone())
    }

    /// Neoprene / polychloroprene elastomer (`"Elastomer_NEOPRENE"`, $1230\ \text{kg/m}^3$).
    pub fn neoprene() -> FinishedMaterial {
        FinishedMaterial::new(build_neoprene())
    }

    /// Define a custom polymer with `name` and SI `density_kg_m3`, mirroring
    /// upstream `plastics.custom_plastic(name, density)`.
    pub fn custom_plastic(name: impl Into<String>, density_kg_m3: f64) -> Result<FinishedMaterial> {
        let name_str = name.into();
        let pbr = PbrProperties::dielectric(name_str.clone(), [0.85, 0.85, 0.85], 0.35, 1.0, 1.5);
        let mat =
            Material::custom_in_category(name_str, MaterialCategory::Plastic, density_kg_m3, pbr)?;
        Ok(FinishedMaterial::new(mat))
    }
}

/// Factory constructors for natural and engineered woods, mirroring `bd_materials.wood`.
pub mod wood {
    use super::{
        build_balsa, build_birch, build_cherry, build_maple, build_mdf, build_oak, build_pine,
        build_plywood_birch, build_walnut, FinishedMaterial, Material, MaterialCategory,
        PbrProperties, Result,
    };

    /// American black walnut (`"Hardwood_WALNUT"`, $640\ \text{kg/m}^3$).
    pub fn walnut() -> FinishedMaterial {
        FinishedMaterial::new(build_walnut())
    }

    /// White/red oak (`"Hardwood_OAK"`, $740\ \text{kg/m}^3$).
    pub fn oak() -> FinishedMaterial {
        FinishedMaterial::new(build_oak())
    }

    /// Hard sugar maple (`"Hardwood_MAPLE"`, $705\ \text{kg/m}^3$).
    pub fn maple() -> FinishedMaterial {
        FinishedMaterial::new(build_maple())
    }

    /// Black cherry (`"Hardwood_CHERRY"`, $580\ \text{kg/m}^3$).
    pub fn cherry() -> FinishedMaterial {
        FinishedMaterial::new(build_cherry())
    }

    /// Yellow birch (`"Hardwood_BIRCH"`, $670\ \text{kg/m}^3$).
    pub fn birch() -> FinishedMaterial {
        FinishedMaterial::new(build_birch())
    }

    /// Eastern white/yellow pine (`"Softwood_PINE"`, $500\ \text{kg/m}^3$).
    pub fn pine() -> FinishedMaterial {
        FinishedMaterial::new(build_pine())
    }

    /// Balsa wood (`"Wood_BALSA"`, $160\ \text{kg/m}^3$).
    pub fn balsa() -> FinishedMaterial {
        FinishedMaterial::new(build_balsa())
    }

    /// Baltic birch plywood (`"Wood_PLYWOOD_BIRCH"`, $680\ \text{kg/m}^3$).
    pub fn plywood() -> FinishedMaterial {
        FinishedMaterial::new(build_plywood_birch())
    }

    /// Medium-density fiberboard (`"Wood_MDF"`, $750\ \text{kg/m}^3$).
    pub fn mdf() -> FinishedMaterial {
        FinishedMaterial::new(build_mdf())
    }

    /// Define a custom wood species or engineered board with `name` and SI `density_kg_m3`.
    pub fn custom_wood(name: impl Into<String>, density_kg_m3: f64) -> Result<FinishedMaterial> {
        let name_str = name.into();
        let pbr = PbrProperties::dielectric(name_str.clone(), [0.68, 0.52, 0.34], 0.55, 1.0, 1.53);
        let mat =
            Material::custom_in_category(name_str, MaterialCategory::Wood, density_kg_m3, pbr)?;
        Ok(FinishedMaterial::new(mat))
    }
}

/// Factory constructors for glasses, technical ceramics, semiconductors, composites,
/// and structural minerals.
pub mod ceramics {
    use super::{
        build_alumina, build_borosilicate_glass, build_carbon_fiber, build_concrete,
        build_fr4_fiberglass, build_granite, build_silicon, build_soda_lime_glass, build_zirconia,
        FinishedMaterial,
    };

    /// Soda-lime float glass (`"Glass_SODA_LIME"`, $2500\ \text{kg/m}^3$).
    pub fn glass() -> FinishedMaterial {
        FinishedMaterial::new(build_soda_lime_glass())
    }

    /// Borosilicate glass / Pyrex (`"Glass_BOROSILICATE"`, $2230\ \text{kg/m}^3$).
    pub fn borosilicate_glass() -> FinishedMaterial {
        FinishedMaterial::new(build_borosilicate_glass())
    }

    /// Technical alumina ceramic $\text{Al}_2\text{O}_3$ (`"Ceramic_ALUMINA"`, $3900\ \text{kg/m}^3$).
    pub fn alumina() -> FinishedMaterial {
        FinishedMaterial::new(build_alumina())
    }

    /// Yttria-stabilized zirconia $\text{ZrO}_2$ (`"Ceramic_ZIRCONIA"`, $6050\ \text{kg/m}^3$).
    pub fn zirconia() -> FinishedMaterial {
        FinishedMaterial::new(build_zirconia())
    }

    /// Monocrystalline silicon (`"Semiconductor_SILICON"`, $2329\ \text{kg/m}^3$).
    pub fn silicon() -> FinishedMaterial {
        FinishedMaterial::new(build_silicon())
    }

    /// Carbon-fiber reinforced epoxy composite (`"Composite_CARBON_FIBER"`, $1550\ \text{kg/m}^3$).
    pub fn carbon_fiber() -> FinishedMaterial {
        FinishedMaterial::new(build_carbon_fiber())
    }

    /// FR-4 woven fiberglass / epoxy PCB laminate (`"Composite_FR4_FIBERGLASS"`, $1850\ \text{kg/m}^3$).
    pub fn fr4() -> FinishedMaterial {
        FinishedMaterial::new(build_fr4_fiberglass())
    }

    /// Structural granite (`"Mineral_GRANITE"`, $2750\ \text{kg/m}^3$).
    pub fn granite() -> FinishedMaterial {
        FinishedMaterial::new(build_granite())
    }

    /// Normal-weight structural concrete (`"Mineral_CONCRETE"`, $2400\ \text{kg/m}^3$).
    pub fn concrete() -> FinishedMaterial {
        FinishedMaterial::new(build_concrete())
    }
}

// ---------------------------------------------------------------------------
// Internal helpers and catalog definitions
// ---------------------------------------------------------------------------

#[inline]
fn clamp_rgb(rgb: [f64; 3]) -> [f64; 3] {
    [
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn validate_density(density_kg_m3: f64) -> Result<()> {
    if !density_kg_m3.is_finite() || density_kg_m3 < 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "material density must be finite and non-negative, got {density_kg_m3}"
        )));
    }
    Ok(())
}

/// Normalize a material or finish lookup key by lowercasing ASCII characters,
/// collapsing runs of whitespace/hyphens/underscores/slashes/periods into a
/// single `'_'`, and stripping leading/trailing `'_'` (so Python `abs_` also
/// normalizes to `"abs"`).
fn normalize_key(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_sep = true;

    for ch in input.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if matches!(ch, ' ' | '_' | '-' | '/' | '.') && !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }

    while out.ends_with('_') {
        out.pop();
    }
    out
}

#[inline]
const fn r(min: f64, max: f64) -> Option<PropertyRange> {
    Some(PropertyRange::new(min, max))
}

fn empty_material(
    name: &str,
    family: &str,
    category: MaterialCategory,
    density: f64,
    base_pbr: PbrProperties,
) -> Material {
    Material {
        name: name.to_owned(),
        family: family.to_owned(),
        category,
        density,
        modulus_of_elasticity: None,
        shear_modulus: None,
        poisson_ratio: None,
        tensile_strength: None,
        yield_strength: None,
        shear_strength: None,
        compressive_strength_parallel: None,
        modulus_of_rupture: None,
        hardness: None,
        hardness_scale: None,
        janka_hardness: None,
        elongation_at_break: None,
        melting_temperature: None,
        glass_transition_temperature: None,
        heat_deflection_temperature: None,
        max_service_temp: None,
        specific_heat_capacity: None,
        thermal_conductivity: None,
        thermal_expansion: None,
        base_pbr,
    }
}

struct CatalogEntry {
    canonical_name: &'static str,
    family: &'static str,
    aliases: &'static [&'static str],
    build: fn() -> Material,
}

const CANONICAL_MATERIAL_NAMES: &[&str] = &[
    "Alu_G6061_T6",
    "Alu_G7075_T6",
    "Brass_C360_HALF_HARD",
    "Bronze_C932_CAST",
    "CastIron_GRAY",
    "Ceramic_ALUMINA",
    "Ceramic_ZIRCONIA",
    "Composite_CARBON_FIBER",
    "Composite_FR4_FIBERGLASS",
    "Copper_C110_ANNEALED",
    "Elastomer_NEOPRENE",
    "Elastomer_RUBBER_NATURAL",
    "Elastomer_SILICONE",
    "Elastomer_TPU",
    "Glass_BOROSILICATE",
    "Glass_SODA_LIME",
    "Gold_24K",
    "Hardwood_BIRCH",
    "Hardwood_CHERRY",
    "Hardwood_MAPLE",
    "Hardwood_OAK",
    "Hardwood_WALNUT",
    "Lead_PURE",
    "Magnesium_AZ31B",
    "Mineral_CONCRETE",
    "Mineral_GRANITE",
    "Nickel_200",
    "Plastic_ABS",
    "Plastic_HDPE",
    "Plastic_NYLON_PA12",
    "Plastic_NYLON_PA6",
    "Plastic_PC",
    "Plastic_PEEK",
    "Plastic_PETG",
    "Plastic_PLA",
    "Plastic_PMMA_ACRYLIC",
    "Plastic_POM_DELRIN",
    "Plastic_PP",
    "Plastic_PTFE",
    "Plastic_PVC",
    "Platinum_PURE",
    "Semiconductor_SILICON",
    "Silver_PURE",
    "Softwood_PINE",
    "Stainless_G304_ANNEALED",
    "Stainless_G316_ANNEALED",
    "Steel_ALLOY_4140",
    "Steel_CARBON_1045",
    "Steel_MILD_A36",
    "Steel_TOOL_D2",
    "Tin_PURE",
    "Titanium_GR2_ANNEALED",
    "Titanium_GR5_ANNEALED",
    "Tungsten_PURE",
    "Wood_BALSA",
    "Wood_MDF",
    "Wood_PLYWOOD_BIRCH",
    "Zinc_ZAMAK3",
];

const MATERIAL_FAMILY_NAMES: &[&str] = &[
    "abs",
    "acrylic",
    "alloy_steel",
    "alumina",
    "aluminum",
    "aluminum_7075",
    "balsa",
    "birch",
    "borosilicate_glass",
    "brass",
    "bronze",
    "carbon_fiber",
    "carbon_steel",
    "cast_iron",
    "cherry",
    "concrete",
    "copper",
    "fr4",
    "glass",
    "gold",
    "granite",
    "hdpe",
    "lead",
    "magnesium",
    "maple",
    "mdf",
    "mild_steel",
    "neoprene",
    "nickel",
    "nylon",
    "nylon_pa12",
    "oak",
    "pc",
    "peek",
    "petg",
    "pine",
    "pla",
    "platinum",
    "plywood",
    "pom",
    "pp",
    "ptfe",
    "pvc",
    "rubber",
    "silicon",
    "silicone",
    "silver",
    "stainless",
    "stainless_316",
    "tin",
    "titanium",
    "titanium_gr2",
    "tool_steel",
    "tpu",
    "tungsten",
    "walnut",
    "zinc",
    "zirconia",
];

const CATALOG: &[CatalogEntry] = &[
    // ---- Metals ----
    CatalogEntry {
        canonical_name: "Alu_G6061_T6",
        family: "aluminum",
        aliases: &[
            "aluminium",
            "alu",
            "al",
            "6061",
            "6061_t6",
            "al_6061",
            "aluminum_6061",
            "aluminium_6061",
        ],
        build: build_alu_6061_t6,
    },
    CatalogEntry {
        canonical_name: "Alu_G7075_T6",
        family: "aluminum_7075",
        aliases: &[
            "alu_7075",
            "7075",
            "7075_t6",
            "al_7075",
            "aluminium_7075",
            "alu_g7075",
        ],
        build: build_alu_7075_t6,
    },
    CatalogEntry {
        canonical_name: "Steel_MILD_A36",
        family: "mild_steel",
        aliases: &[
            "steel",
            "structural_steel",
            "a36",
            "low_carbon_steel",
            "steel_a36",
        ],
        build: build_mild_steel_a36,
    },
    CatalogEntry {
        canonical_name: "Steel_CARBON_1045",
        family: "carbon_steel",
        aliases: &["1045", "aisi_1045", "steel_1045"],
        build: build_carbon_steel_1045,
    },
    CatalogEntry {
        canonical_name: "Steel_ALLOY_4140",
        family: "alloy_steel",
        aliases: &["4140", "chromoly", "aisi_4140", "steel_4140"],
        build: build_alloy_steel_4140,
    },
    CatalogEntry {
        canonical_name: "Steel_TOOL_D2",
        family: "tool_steel",
        aliases: &["d2", "d2_steel", "aisi_d2"],
        build: build_tool_steel_d2,
    },
    CatalogEntry {
        canonical_name: "Stainless_G304_ANNEALED",
        family: "stainless",
        aliases: &[
            "stainless_steel",
            "ss304",
            "304_stainless",
            "stainless_304",
            "inox",
        ],
        build: build_stainless_304,
    },
    CatalogEntry {
        canonical_name: "Stainless_G316_ANNEALED",
        family: "stainless_316",
        aliases: &["ss316", "316_stainless", "marine_stainless"],
        build: build_stainless_316,
    },
    CatalogEntry {
        canonical_name: "CastIron_GRAY",
        family: "cast_iron",
        aliases: &["gray_iron", "grey_iron", "gray_cast_iron"],
        build: build_cast_iron_gray,
    },
    CatalogEntry {
        canonical_name: "Brass_C360_HALF_HARD",
        family: "brass",
        aliases: &[
            "brass_c360",
            "c360",
            "free_cutting_brass",
            "yellow_brass",
            "cartridge_brass",
        ],
        build: build_brass_c360,
    },
    CatalogEntry {
        canonical_name: "Bronze_C932_CAST",
        family: "bronze",
        aliases: &["phosphor_bronze", "bearing_bronze", "c932"],
        build: build_bronze_c932,
    },
    CatalogEntry {
        canonical_name: "Copper_C110_ANNEALED",
        family: "copper",
        aliases: &["cu", "copper_c110", "c110", "pure_copper"],
        build: build_copper_c110,
    },
    CatalogEntry {
        canonical_name: "Titanium_GR5_ANNEALED",
        family: "titanium",
        aliases: &[
            "ti",
            "ti6al4v",
            "ti_6al_4v",
            "titanium_grade_5",
            "titanium_gr5",
        ],
        build: build_titanium_gr5,
    },
    CatalogEntry {
        canonical_name: "Titanium_GR2_ANNEALED",
        family: "titanium_gr2",
        aliases: &["titanium_grade_2", "cp_titanium"],
        build: build_titanium_gr2,
    },
    CatalogEntry {
        canonical_name: "Magnesium_AZ31B",
        family: "magnesium",
        aliases: &["mg", "az31b"],
        build: build_magnesium_az31b,
    },
    CatalogEntry {
        canonical_name: "Zinc_ZAMAK3",
        family: "zinc",
        aliases: &["zn", "zamak", "zamak3"],
        build: build_zinc_zamak3,
    },
    CatalogEntry {
        canonical_name: "Nickel_200",
        family: "nickel",
        aliases: &["ni", "pure_nickel"],
        build: build_nickel_200,
    },
    CatalogEntry {
        canonical_name: "Lead_PURE",
        family: "lead",
        aliases: &["pb", "pure_lead"],
        build: build_lead_pure,
    },
    CatalogEntry {
        canonical_name: "Tin_PURE",
        family: "tin",
        aliases: &["sn", "pure_tin"],
        build: build_tin_pure,
    },
    CatalogEntry {
        canonical_name: "Tungsten_PURE",
        family: "tungsten",
        aliases: &["w", "wolfram"],
        build: build_tungsten_pure,
    },
    CatalogEntry {
        canonical_name: "Gold_24K",
        family: "gold",
        aliases: &["au", "pure_gold"],
        build: build_gold_24k,
    },
    CatalogEntry {
        canonical_name: "Silver_PURE",
        family: "silver",
        aliases: &["ag", "pure_silver", "sterling_silver"],
        build: build_silver_pure,
    },
    CatalogEntry {
        canonical_name: "Platinum_PURE",
        family: "platinum",
        aliases: &["pt", "pure_platinum"],
        build: build_platinum_pure,
    },
    // ---- Plastics & Elastomers ----
    CatalogEntry {
        canonical_name: "Plastic_ABS",
        family: "abs",
        aliases: &["acrylonitrile_butadiene_styrene"],
        build: build_abs,
    },
    CatalogEntry {
        canonical_name: "Plastic_PLA",
        family: "pla",
        aliases: &["polylactic_acid"],
        build: build_pla,
    },
    CatalogEntry {
        canonical_name: "Plastic_PETG",
        family: "petg",
        aliases: &["pet_g"],
        build: build_petg,
    },
    CatalogEntry {
        canonical_name: "Plastic_NYLON_PA6",
        family: "nylon",
        aliases: &["pa", "pa6", "pa66", "polyamide", "nylon_6"],
        build: build_nylon_pa6,
    },
    CatalogEntry {
        canonical_name: "Plastic_NYLON_PA12",
        family: "nylon_pa12",
        aliases: &["pa12", "nylon_12", "sls_nylon"],
        build: build_nylon_pa12,
    },
    CatalogEntry {
        canonical_name: "Plastic_PC",
        family: "pc",
        aliases: &["polycarbonate", "lexan", "makrolon"],
        build: build_pc,
    },
    CatalogEntry {
        canonical_name: "Plastic_POM_DELRIN",
        family: "pom",
        aliases: &["delrin", "acetal", "polyoxymethylene"],
        build: build_pom_delrin,
    },
    CatalogEntry {
        canonical_name: "Plastic_PTFE",
        family: "ptfe",
        aliases: &["teflon"],
        build: build_ptfe,
    },
    CatalogEntry {
        canonical_name: "Plastic_PMMA_ACRYLIC",
        family: "acrylic",
        aliases: &["pmma", "plexiglass", "perspex"],
        build: build_pmma_acrylic,
    },
    CatalogEntry {
        canonical_name: "Plastic_PEEK",
        family: "peek",
        aliases: &["polyether_ether_ketone"],
        build: build_peek,
    },
    CatalogEntry {
        canonical_name: "Plastic_HDPE",
        family: "hdpe",
        aliases: &["polyethylene", "pe"],
        build: build_hdpe,
    },
    CatalogEntry {
        canonical_name: "Plastic_PP",
        family: "pp",
        aliases: &["polypropylene"],
        build: build_pp,
    },
    CatalogEntry {
        canonical_name: "Plastic_PVC",
        family: "pvc",
        aliases: &["polyvinyl_chloride"],
        build: build_pvc,
    },
    CatalogEntry {
        canonical_name: "Elastomer_TPU",
        family: "tpu",
        aliases: &["polyurethane", "thermoplastic_polyurethane"],
        build: build_tpu,
    },
    CatalogEntry {
        canonical_name: "Elastomer_RUBBER_NATURAL",
        family: "rubber",
        aliases: &["natural_rubber", "vulcanized_rubber", "elastomer"],
        build: build_rubber_natural,
    },
    CatalogEntry {
        canonical_name: "Elastomer_SILICONE",
        family: "silicone",
        aliases: &["silicone_rubber", "pdms"],
        build: build_silicone,
    },
    CatalogEntry {
        canonical_name: "Elastomer_NEOPRENE",
        family: "neoprene",
        aliases: &["polychloroprene"],
        build: build_neoprene,
    },
    // ---- Woods ----
    CatalogEntry {
        canonical_name: "Hardwood_WALNUT",
        family: "walnut",
        aliases: &["black_walnut", "american_walnut"],
        build: build_walnut,
    },
    CatalogEntry {
        canonical_name: "Hardwood_OAK",
        family: "oak",
        aliases: &["wood", "hardwood", "white_oak", "red_oak"],
        build: build_oak,
    },
    CatalogEntry {
        canonical_name: "Hardwood_MAPLE",
        family: "maple",
        aliases: &["hard_maple", "sugar_maple"],
        build: build_maple,
    },
    CatalogEntry {
        canonical_name: "Hardwood_CHERRY",
        family: "cherry",
        aliases: &["cherry_wood", "black_cherry"],
        build: build_cherry,
    },
    CatalogEntry {
        canonical_name: "Hardwood_BIRCH",
        family: "birch",
        aliases: &["yellow_birch"],
        build: build_birch,
    },
    CatalogEntry {
        canonical_name: "Softwood_PINE",
        family: "pine",
        aliases: &["softwood", "white_pine", "yellow_pine", "spruce", "fir"],
        build: build_pine,
    },
    CatalogEntry {
        canonical_name: "Wood_BALSA",
        family: "balsa",
        aliases: &["balsa_wood"],
        build: build_balsa,
    },
    CatalogEntry {
        canonical_name: "Wood_PLYWOOD_BIRCH",
        family: "plywood",
        aliases: &["birch_plywood", "baltic_birch"],
        build: build_plywood_birch,
    },
    CatalogEntry {
        canonical_name: "Wood_MDF",
        family: "mdf",
        aliases: &["fiberboard"],
        build: build_mdf,
    },
    // ---- Glass, Ceramics, Semiconductors, Composites & Minerals ----
    CatalogEntry {
        canonical_name: "Glass_SODA_LIME",
        family: "glass",
        aliases: &["soda_lime_glass", "window_glass", "float_glass"],
        build: build_soda_lime_glass,
    },
    CatalogEntry {
        canonical_name: "Glass_BOROSILICATE",
        family: "borosilicate_glass",
        aliases: &["borosilicate", "pyrex"],
        build: build_borosilicate_glass,
    },
    CatalogEntry {
        canonical_name: "Ceramic_ALUMINA",
        family: "alumina",
        aliases: &["ceramic", "aluminum_oxide", "al2o3"],
        build: build_alumina,
    },
    CatalogEntry {
        canonical_name: "Ceramic_ZIRCONIA",
        family: "zirconia",
        aliases: &["zro2"],
        build: build_zirconia,
    },
    CatalogEntry {
        canonical_name: "Semiconductor_SILICON",
        family: "silicon",
        aliases: &["si", "crystalline_silicon", "silicon_wafer"],
        build: build_silicon,
    },
    CatalogEntry {
        canonical_name: "Composite_CARBON_FIBER",
        family: "carbon_fiber",
        aliases: &["cfrp", "carbon_fibre"],
        build: build_carbon_fiber,
    },
    CatalogEntry {
        canonical_name: "Composite_FR4_FIBERGLASS",
        family: "fr4",
        aliases: &["fiberglass", "g10", "pcb_fr4"],
        build: build_fr4_fiberglass,
    },
    CatalogEntry {
        canonical_name: "Mineral_GRANITE",
        family: "granite",
        aliases: &["stone"],
        build: build_granite,
    },
    CatalogEntry {
        canonical_name: "Mineral_CONCRETE",
        family: "concrete",
        aliases: &["cement"],
        build: build_concrete,
    },
];

// ---- Individual Material Builders ----

fn build_alu_6061_t6() -> Material {
    let pbr = PbrProperties::conductor(
        "aluminum",
        [
            0.962_127_915_014_933,
            0.965_359_396_822_625_8,
            0.965_819_868_630_574,
        ],
        0.0,
    )
    .with_specular(1.0, [0.91, 0.936, 0.959]);

    let mut m = empty_material(
        "Alu_G6061_T6",
        "aluminum",
        MaterialCategory::Metal,
        2700.0,
        pbr,
    );
    m.hardness = r(85.0, 100.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(66.0, 70.0);
    m.poisson_ratio = r(0.32, 0.35);
    m.shear_modulus = r(25.0, 28.0);
    m.shear_strength = r(200.0, 210.0);
    m.tensile_strength = r(290.0, 320.0);
    m.yield_strength = r(240.0, 280.0);
    m.elongation_at_break = r(10.0, 17.0);
    m.max_service_temp = r(80.0, 120.0);
    m.melting_temperature = r(570.0, 660.0);
    m.specific_heat_capacity = r(875.0, 950.0);
    m.thermal_conductivity = r(130.0, 180.0);
    m.thermal_expansion = r(2.2e-5, 2.4e-5);
    m
}

fn build_alu_7075_t6() -> Material {
    let pbr = PbrProperties::conductor("aluminum_7075", [0.950, 0.955, 0.960], 0.0);
    let mut m = empty_material(
        "Alu_G7075_T6",
        "aluminum_7075",
        MaterialCategory::Metal,
        2810.0,
        pbr,
    );
    m.hardness = r(145.0, 155.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(70.0, 73.0);
    m.poisson_ratio = r(0.32, 0.34);
    m.shear_modulus = r(26.0, 28.0);
    m.shear_strength = r(320.0, 340.0);
    m.tensile_strength = r(560.0, 585.0);
    m.yield_strength = r(480.0, 510.0);
    m.elongation_at_break = r(8.0, 11.0);
    m.max_service_temp = r(80.0, 110.0);
    m.melting_temperature = r(477.0, 635.0);
    m.specific_heat_capacity = r(950.0, 970.0);
    m.thermal_conductivity = r(125.0, 135.0);
    m.thermal_expansion = r(2.3e-5, 2.4e-5);
    m
}

fn build_mild_steel_a36() -> Material {
    let pbr = PbrProperties::conductor("mild_steel", [0.730, 0.740, 0.750], 0.0);
    let mut m = empty_material(
        "Steel_MILD_A36",
        "mild_steel",
        MaterialCategory::Metal,
        7800.0,
        pbr,
    );
    m.hardness = r(120.0, 160.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(195.0, 210.0);
    m.poisson_ratio = r(0.26, 0.30);
    m.shear_modulus = r(77.0, 81.0);
    m.tensile_strength = r(400.0, 550.0);
    m.yield_strength = r(250.0, 300.0);
    m.elongation_at_break = r(20.0, 25.0);
    m.max_service_temp = r(350.0, 425.0);
    m.melting_temperature = r(1420.0, 1500.0);
    m.specific_heat_capacity = r(460.0, 500.0);
    m.thermal_conductivity = r(45.0, 55.0);
    m.thermal_expansion = r(1.15e-5, 1.30e-5);
    m
}

fn build_carbon_steel_1045() -> Material {
    let pbr = PbrProperties::conductor("carbon_steel", [0.715, 0.725, 0.735], 0.0);
    let mut m = empty_material(
        "Steel_CARBON_1045",
        "carbon_steel",
        MaterialCategory::Metal,
        7850.0,
        pbr,
    );
    m.hardness = r(160.0, 210.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(200.0, 210.0);
    m.poisson_ratio = r(0.28, 0.30);
    m.shear_modulus = r(78.0, 82.0);
    m.tensile_strength = r(570.0, 700.0);
    m.yield_strength = r(310.0, 450.0);
    m.melting_temperature = r(1420.0, 1490.0);
    m.specific_heat_capacity = r(470.0, 500.0);
    m.thermal_conductivity = r(48.0, 52.0);
    m.thermal_expansion = r(1.1e-5, 1.25e-5);
    m
}

fn build_alloy_steel_4140() -> Material {
    let pbr = PbrProperties::conductor("alloy_steel", [0.700, 0.710, 0.725], 0.0);
    let mut m = empty_material(
        "Steel_ALLOY_4140",
        "alloy_steel",
        MaterialCategory::Metal,
        7850.0,
        pbr,
    );
    m.hardness = r(27.0, 34.0);
    m.hardness_scale = Some("HRC".into());
    m.modulus_of_elasticity = r(200.0, 212.0);
    m.poisson_ratio = r(0.28, 0.30);
    m.shear_modulus = r(79.0, 82.0);
    m.tensile_strength = r(850.0, 1050.0);
    m.yield_strength = r(655.0, 850.0);
    m.melting_temperature = r(1415.0, 1460.0);
    m.specific_heat_capacity = r(470.0, 490.0);
    m.thermal_conductivity = r(41.0, 44.0);
    m.thermal_expansion = r(1.2e-5, 1.3e-5);
    m
}

fn build_tool_steel_d2() -> Material {
    let pbr = PbrProperties::conductor("tool_steel", [0.680, 0.690, 0.705], 0.0);
    let mut m = empty_material(
        "Steel_TOOL_D2",
        "tool_steel",
        MaterialCategory::Metal,
        7700.0,
        pbr,
    );
    m.hardness = r(58.0, 62.0);
    m.hardness_scale = Some("HRC".into());
    m.modulus_of_elasticity = r(205.0, 215.0);
    m.poisson_ratio = r(0.28, 0.30);
    m.tensile_strength = r(1700.0, 2000.0);
    m.yield_strength = r(1400.0, 1650.0);
    m.melting_temperature = r(1400.0, 1430.0);
    m.thermal_conductivity = r(20.0, 24.0);
    m.thermal_expansion = r(1.0e-5, 1.1e-5);
    m
}

fn build_stainless_304() -> Material {
    let pbr = PbrProperties::conductor("stainless", [0.780, 0.780, 0.770], 0.0);
    let mut m = empty_material(
        "Stainless_G304_ANNEALED",
        "stainless",
        MaterialCategory::Metal,
        8000.0,
        pbr,
    );
    m.hardness = r(140.0, 180.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(193.0, 200.0);
    m.poisson_ratio = r(0.27, 0.30);
    m.shear_modulus = r(74.0, 78.0);
    m.tensile_strength = r(515.0, 620.0);
    m.yield_strength = r(205.0, 240.0);
    m.elongation_at_break = r(40.0, 60.0);
    m.max_service_temp = r(750.0, 870.0);
    m.melting_temperature = r(1400.0, 1450.0);
    m.specific_heat_capacity = r(490.0, 510.0);
    m.thermal_conductivity = r(14.0, 17.0);
    m.thermal_expansion = r(1.6e-5, 1.8e-5);
    m
}

fn build_stainless_316() -> Material {
    let pbr = PbrProperties::conductor("stainless_316", [0.775, 0.780, 0.775], 0.0);
    let mut m = empty_material(
        "Stainless_G316_ANNEALED",
        "stainless_316",
        MaterialCategory::Metal,
        8000.0,
        pbr,
    );
    m.hardness = r(145.0, 185.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(193.0, 200.0);
    m.poisson_ratio = r(0.27, 0.30);
    m.shear_modulus = r(74.0, 78.0);
    m.tensile_strength = r(515.0, 580.0);
    m.yield_strength = r(205.0, 240.0);
    m.melting_temperature = r(1375.0, 1400.0);
    m.specific_heat_capacity = r(490.0, 510.0);
    m.thermal_conductivity = r(14.0, 16.5);
    m.thermal_expansion = r(1.6e-5, 1.75e-5);
    m
}

fn build_cast_iron_gray() -> Material {
    let pbr = PbrProperties::conductor("cast_iron", [0.450, 0.460, 0.470], 0.45);
    let mut m = empty_material(
        "CastIron_GRAY",
        "cast_iron",
        MaterialCategory::Metal,
        7200.0,
        pbr,
    );
    m.hardness = r(180.0, 230.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(100.0, 130.0);
    m.poisson_ratio = r(0.25, 0.27);
    m.tensile_strength = r(200.0, 300.0);
    m.melting_temperature = r(1150.0, 1250.0);
    m.specific_heat_capacity = r(460.0, 520.0);
    m.thermal_conductivity = r(45.0, 55.0);
    m.thermal_expansion = r(1.0e-5, 1.15e-5);
    m
}

fn build_brass_c360() -> Material {
    let pbr = PbrProperties::conductor("brass", [0.957, 0.792, 0.408], 0.0);
    let mut m = empty_material(
        "Brass_C360_HALF_HARD",
        "brass",
        MaterialCategory::Metal,
        8500.0,
        pbr,
    );
    m.hardness = r(115.0, 145.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(95.0, 105.0);
    m.poisson_ratio = r(0.33, 0.35);
    m.shear_modulus = r(36.0, 39.0);
    m.shear_strength = r(240.0, 290.0);
    m.tensile_strength = r(380.0, 470.0);
    m.yield_strength = r(280.0, 340.0);
    m.elongation_at_break = r(15.0, 25.0);
    m.max_service_temp = r(150.0, 200.0);
    m.melting_temperature = r(885.0, 900.0);
    m.specific_heat_capacity = r(375.0, 385.0);
    m.thermal_conductivity = r(110.0, 120.0);
    m.thermal_expansion = r(2.0e-5, 2.1e-5);
    m
}

fn build_bronze_c932() -> Material {
    let pbr = PbrProperties::conductor("bronze", [0.850, 0.580, 0.360], 0.0);
    let mut m = empty_material(
        "Bronze_C932_CAST",
        "bronze",
        MaterialCategory::Metal,
        8800.0,
        pbr,
    );
    m.hardness = r(60.0, 75.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(100.0, 115.0);
    m.poisson_ratio = r(0.33, 0.35);
    m.tensile_strength = r(240.0, 310.0);
    m.yield_strength = r(125.0, 160.0);
    m.melting_temperature = r(855.0, 1000.0);
    m.specific_heat_capacity = r(370.0, 385.0);
    m.thermal_conductivity = r(55.0, 65.0);
    m.thermal_expansion = r(1.8e-5, 1.9e-5);
    m
}

fn build_copper_c110() -> Material {
    let pbr = PbrProperties::conductor("copper", [0.972, 0.659, 0.547], 0.0);
    let mut m = empty_material(
        "Copper_C110_ANNEALED",
        "copper",
        MaterialCategory::Metal,
        8960.0,
        pbr,
    );
    m.hardness = r(40.0, 55.0);
    m.hardness_scale = Some("HB".into());
    m.modulus_of_elasticity = r(115.0, 125.0);
    m.poisson_ratio = r(0.33, 0.35);
    m.shear_modulus = r(44.0, 47.0);
    m.tensile_strength = r(210.0, 240.0);
    m.yield_strength = r(65.0, 80.0);
    m.elongation_at_break = r(40.0, 50.0);
    m.max_service_temp = r(150.0, 200.0);
    m.melting_temperature = r(1065.0, 1085.0);
    m.specific_heat_capacity = r(380.0, 390.0);
    m.thermal_conductivity = r(385.0, 401.0);
    m.thermal_expansion = r(1.65e-5, 1.75e-5);
    m
}

fn build_titanium_gr5() -> Material {
    let pbr = PbrProperties::conductor("titanium", [0.788, 0.757, 0.722], 0.0);
    let mut m = empty_material(
        "Titanium_GR5_ANNEALED",
        "titanium",
        MaterialCategory::Metal,
        4430.0,
        pbr,
    );
    m.hardness = r(33.0, 38.0);
    m.hardness_scale = Some("HRC".into());
    m.modulus_of_elasticity = r(110.0, 119.0);
    m.poisson_ratio = r(0.32, 0.34);
    m.shear_modulus = r(41.0, 45.0);
    m.shear_strength = r(540.0, 580.0);
    m.tensile_strength = r(900.0, 1000.0);
    m.yield_strength = r(830.0, 920.0);
    m.elongation_at_break = r(10.0, 15.0);
    m.max_service_temp = r(350.0, 420.0);
    m.melting_temperature = r(1604.0, 1660.0);
    m.specific_heat_capacity = r(520.0, 560.0);
    m.thermal_conductivity = r(6.5, 7.5);
    m.thermal_expansion = r(8.5e-6, 9.2e-6);
    m
}

fn build_titanium_gr2() -> Material {
    let pbr = PbrProperties::conductor("titanium_gr2", [0.800, 0.775, 0.745], 0.0);
    let mut m = empty_material(
        "Titanium_GR2_ANNEALED",
        "titanium_gr2",
        MaterialCategory::Metal,
        4510.0,
        pbr,
    );
    m.modulus_of_elasticity = r(103.0, 108.0);
    m.poisson_ratio = r(0.32, 0.34);
    m.tensile_strength = r(345.0, 450.0);
    m.yield_strength = r(275.0, 345.0);
    m.melting_temperature = r(1650.0, 1670.0);
    m.specific_heat_capacity = r(520.0, 530.0);
    m.thermal_conductivity = r(16.0, 21.0);
    m.thermal_expansion = r(8.4e-6, 8.8e-6);
    m
}

fn build_magnesium_az31b() -> Material {
    let pbr = PbrProperties::conductor("magnesium", [0.910, 0.915, 0.910], 0.0);
    let mut m = empty_material(
        "Magnesium_AZ31B",
        "magnesium",
        MaterialCategory::Metal,
        1770.0,
        pbr,
    );
    m.modulus_of_elasticity = r(44.0, 46.0);
    m.poisson_ratio = r(0.34, 0.35);
    m.tensile_strength = r(250.0, 280.0);
    m.yield_strength = r(150.0, 200.0);
    m.melting_temperature = r(605.0, 630.0);
    m.specific_heat_capacity = r(1000.0, 1040.0);
    m.thermal_conductivity = r(90.0, 98.0);
    m.thermal_expansion = r(2.5e-5, 2.7e-5);
    m
}

fn build_zinc_zamak3() -> Material {
    let pbr = PbrProperties::conductor("zinc", [0.815, 0.835, 0.845], 0.0);
    let mut m = empty_material("Zinc_ZAMAK3", "zinc", MaterialCategory::Metal, 6600.0, pbr);
    m.modulus_of_elasticity = r(85.0, 96.0);
    m.poisson_ratio = r(0.25, 0.28);
    m.tensile_strength = r(280.0, 300.0);
    m.yield_strength = r(215.0, 230.0);
    m.melting_temperature = r(381.0, 387.0);
    m.specific_heat_capacity = r(415.0, 425.0);
    m.thermal_conductivity = r(110.0, 116.0);
    m.thermal_expansion = r(2.7e-5, 2.8e-5);
    m
}

fn build_nickel_200() -> Material {
    let pbr = PbrProperties::conductor("nickel", [0.830, 0.810, 0.750], 0.0);
    let mut m = empty_material("Nickel_200", "nickel", MaterialCategory::Metal, 8890.0, pbr);
    m.modulus_of_elasticity = r(200.0, 210.0);
    m.poisson_ratio = r(0.30, 0.32);
    m.tensile_strength = r(400.0, 460.0);
    m.yield_strength = r(140.0, 170.0);
    m.melting_temperature = r(1435.0, 1446.0);
    m.thermal_conductivity = r(68.0, 75.0);
    m.thermal_expansion = r(1.3e-5, 1.35e-5);
    m
}

fn build_lead_pure() -> Material {
    let pbr = PbrProperties::conductor("lead", [0.580, 0.585, 0.605], 0.25);
    let mut m = empty_material("Lead_PURE", "lead", MaterialCategory::Metal, 11340.0, pbr);
    m.modulus_of_elasticity = r(14.0, 18.0);
    m.poisson_ratio = r(0.42, 0.44);
    m.tensile_strength = r(12.0, 18.0);
    m.melting_temperature = r(327.0, 328.0);
    m.specific_heat_capacity = r(128.0, 130.0);
    m.thermal_conductivity = r(34.0, 36.0);
    m.thermal_expansion = r(2.85e-5, 2.95e-5);
    m
}

fn build_tin_pure() -> Material {
    let pbr = PbrProperties::conductor("tin", [0.860, 0.855, 0.840], 0.05);
    let mut m = empty_material("Tin_PURE", "tin", MaterialCategory::Metal, 7310.0, pbr);
    m.modulus_of_elasticity = r(41.0, 50.0);
    m.poisson_ratio = r(0.33, 0.36);
    m.tensile_strength = r(15.0, 22.0);
    m.melting_temperature = r(231.8, 232.0);
    m.thermal_conductivity = r(65.0, 68.0);
    m.thermal_expansion = r(2.2e-5, 2.3e-5);
    m
}

fn build_tungsten_pure() -> Material {
    let pbr = PbrProperties::conductor("tungsten", [0.640, 0.645, 0.655], 0.05);
    let mut m = empty_material(
        "Tungsten_PURE",
        "tungsten",
        MaterialCategory::Metal,
        19250.0,
        pbr,
    );
    m.modulus_of_elasticity = r(400.0, 411.0);
    m.poisson_ratio = r(0.28, 0.29);
    m.tensile_strength = r(980.0, 1500.0);
    m.melting_temperature = r(3410.0, 3422.0);
    m.specific_heat_capacity = r(132.0, 136.0);
    m.thermal_conductivity = r(170.0, 175.0);
    m.thermal_expansion = r(4.4e-6, 4.6e-6);
    m
}

fn build_gold_24k() -> Material {
    let pbr = PbrProperties::conductor("gold", [1.000, 0.866, 0.373], 0.0);
    let mut m = empty_material("Gold_24K", "gold", MaterialCategory::Metal, 19300.0, pbr);
    m.modulus_of_elasticity = r(77.0, 80.0);
    m.poisson_ratio = r(0.42, 0.44);
    m.tensile_strength = r(120.0, 140.0);
    m.melting_temperature = r(1063.0, 1065.0);
    m.specific_heat_capacity = r(128.0, 130.0);
    m.thermal_conductivity = r(310.0, 318.0);
    m.thermal_expansion = r(1.40e-5, 1.44e-5);
    m
}

fn build_silver_pure() -> Material {
    let pbr = PbrProperties::conductor("silver", [0.982, 0.974, 0.957], 0.0);
    let mut m = empty_material(
        "Silver_PURE",
        "silver",
        MaterialCategory::Metal,
        10490.0,
        pbr,
    );
    m.modulus_of_elasticity = r(80.0, 85.0);
    m.poisson_ratio = r(0.36, 0.38);
    m.tensile_strength = r(140.0, 175.0);
    m.melting_temperature = r(961.0, 962.0);
    m.specific_heat_capacity = r(234.0, 236.0);
    m.thermal_conductivity = r(420.0, 429.0);
    m.thermal_expansion = r(1.88e-5, 1.95e-5);
    m
}

fn build_platinum_pure() -> Material {
    let pbr = PbrProperties::conductor("platinum", [0.835, 0.816, 0.784], 0.0);
    let mut m = empty_material(
        "Platinum_PURE",
        "platinum",
        MaterialCategory::Metal,
        21450.0,
        pbr,
    );
    m.modulus_of_elasticity = r(165.0, 171.0);
    m.poisson_ratio = r(0.38, 0.39);
    m.tensile_strength = r(140.0, 200.0);
    m.melting_temperature = r(1768.0, 1769.0);
    m.specific_heat_capacity = r(132.0, 134.0);
    m.thermal_conductivity = r(71.0, 73.0);
    m.thermal_expansion = r(8.8e-6, 9.0e-6);
    m
}

// ---- Plastics & Elastomers ----

fn build_abs() -> Material {
    let pbr = PbrProperties::dielectric("abs", [0.920, 0.920, 0.900], 0.35, 1.0, 1.54);
    let mut m = empty_material("Plastic_ABS", "abs", MaterialCategory::Plastic, 1040.0, pbr);
    m.modulus_of_elasticity = r(2.0, 2.6);
    m.poisson_ratio = r(0.35, 0.38);
    m.tensile_strength = r(35.0, 50.0);
    m.yield_strength = r(30.0, 45.0);
    m.elongation_at_break = r(15.0, 40.0);
    m.glass_transition_temperature = r(102.0, 108.0);
    m.heat_deflection_temperature = r(85.0, 98.0);
    m.max_service_temp = r(75.0, 85.0);
    m.specific_heat_capacity = r(1300.0, 1500.0);
    m.thermal_conductivity = r(0.15, 0.22);
    m.thermal_expansion = r(7.0e-5, 9.5e-5);
    m
}

fn build_pla() -> Material {
    let pbr = PbrProperties::dielectric("pla", [0.900, 0.910, 0.930], 0.30, 1.0, 1.46);
    let mut m = empty_material("Plastic_PLA", "pla", MaterialCategory::Plastic, 1240.0, pbr);
    m.modulus_of_elasticity = r(3.1, 3.7);
    m.poisson_ratio = r(0.35, 0.36);
    m.tensile_strength = r(50.0, 65.0);
    m.yield_strength = r(45.0, 60.0);
    m.elongation_at_break = r(4.0, 8.0);
    m.glass_transition_temperature = r(55.0, 65.0);
    m.heat_deflection_temperature = r(50.0, 56.0);
    m.melting_temperature = r(150.0, 180.0);
    m.max_service_temp = r(45.0, 55.0);
    m.specific_heat_capacity = r(1700.0, 1850.0);
    m.thermal_conductivity = r(0.13, 0.16);
    m.thermal_expansion = r(6.5e-5, 7.5e-5);
    m
}

fn build_petg() -> Material {
    let pbr = PbrProperties::dielectric("petg", [0.880, 0.920, 0.950], 0.20, 0.85, 1.57);
    let mut m = empty_material(
        "Plastic_PETG",
        "petg",
        MaterialCategory::Plastic,
        1270.0,
        pbr,
    );
    m.modulus_of_elasticity = r(2.0, 2.3);
    m.poisson_ratio = r(0.37, 0.39);
    m.tensile_strength = r(45.0, 55.0);
    m.yield_strength = r(42.0, 50.0);
    m.elongation_at_break = r(20.0, 100.0);
    m.glass_transition_temperature = r(78.0, 85.0);
    m.heat_deflection_temperature = r(68.0, 74.0);
    m.max_service_temp = r(65.0, 72.0);
    m.specific_heat_capacity = r(1150.0, 1300.0);
    m.thermal_conductivity = r(0.18, 0.22);
    m.thermal_expansion = r(6.0e-5, 7.0e-5);
    m
}

fn build_nylon_pa6() -> Material {
    let pbr = PbrProperties::dielectric("nylon", [0.940, 0.930, 0.890], 0.40, 1.0, 1.53);
    let mut m = empty_material(
        "Plastic_NYLON_PA6",
        "nylon",
        MaterialCategory::Plastic,
        1140.0,
        pbr,
    );
    m.modulus_of_elasticity = r(2.4, 3.2);
    m.poisson_ratio = r(0.38, 0.40);
    m.tensile_strength = r(70.0, 85.0);
    m.yield_strength = r(60.0, 80.0);
    m.elongation_at_break = r(30.0, 150.0);
    m.glass_transition_temperature = r(47.0, 57.0);
    m.melting_temperature = r(215.0, 225.0);
    m.max_service_temp = r(95.0, 120.0);
    m.specific_heat_capacity = r(1600.0, 1750.0);
    m.thermal_conductivity = r(0.24, 0.28);
    m.thermal_expansion = r(8.0e-5, 9.5e-5);
    m
}

fn build_nylon_pa12() -> Material {
    let pbr = PbrProperties::dielectric("nylon_pa12", [0.910, 0.910, 0.900], 0.55, 1.0, 1.52);
    let mut m = empty_material(
        "Plastic_NYLON_PA12",
        "nylon_pa12",
        MaterialCategory::Plastic,
        1010.0,
        pbr,
    );
    m.modulus_of_elasticity = r(1.4, 1.8);
    m.poisson_ratio = r(0.38, 0.41);
    m.tensile_strength = r(45.0, 52.0);
    m.glass_transition_temperature = r(37.0, 43.0);
    m.melting_temperature = r(176.0, 182.0);
    m.max_service_temp = r(80.0, 100.0);
    m.thermal_conductivity = r(0.22, 0.26);
    m
}

fn build_pc() -> Material {
    let pbr = PbrProperties::dielectric("pc", [0.920, 0.940, 0.960], 0.10, 0.35, 1.585);
    let mut m = empty_material("Plastic_PC", "pc", MaterialCategory::Plastic, 1200.0, pbr);
    m.modulus_of_elasticity = r(2.3, 2.5);
    m.poisson_ratio = r(0.36, 0.38);
    m.tensile_strength = r(60.0, 72.0);
    m.yield_strength = r(58.0, 66.0);
    m.elongation_at_break = r(80.0, 130.0);
    m.glass_transition_temperature = r(145.0, 150.0);
    m.heat_deflection_temperature = r(128.0, 138.0);
    m.max_service_temp = r(115.0, 125.0);
    m.specific_heat_capacity = r(1180.0, 1250.0);
    m.thermal_conductivity = r(0.19, 0.22);
    m.thermal_expansion = r(6.5e-5, 7.0e-5);
    m
}

fn build_pom_delrin() -> Material {
    let pbr = PbrProperties::dielectric("pom", [0.950, 0.950, 0.940], 0.22, 1.0, 1.48);
    let mut m = empty_material(
        "Plastic_POM_DELRIN",
        "pom",
        MaterialCategory::Plastic,
        1410.0,
        pbr,
    );
    m.modulus_of_elasticity = r(2.8, 3.2);
    m.poisson_ratio = r(0.35, 0.37);
    m.tensile_strength = r(62.0, 70.0);
    m.yield_strength = r(60.0, 68.0);
    m.melting_temperature = r(165.0, 178.0);
    m.max_service_temp = r(85.0, 100.0);
    m.thermal_conductivity = r(0.30, 0.35);
    m.thermal_expansion = r(1.0e-4, 1.2e-4);
    m
}

fn build_ptfe() -> Material {
    let pbr = PbrProperties::dielectric("ptfe", [0.970, 0.970, 0.965], 0.30, 1.0, 1.35);
    let mut m = empty_material(
        "Plastic_PTFE",
        "ptfe",
        MaterialCategory::Plastic,
        2200.0,
        pbr,
    );
    m.modulus_of_elasticity = r(0.4, 0.6);
    m.poisson_ratio = r(0.44, 0.46);
    m.tensile_strength = r(20.0, 35.0);
    m.melting_temperature = r(325.0, 330.0);
    m.max_service_temp = r(250.0, 260.0);
    m.thermal_conductivity = r(0.24, 0.27);
    m.thermal_expansion = r(1.2e-4, 1.5e-4);
    m
}

fn build_pmma_acrylic() -> Material {
    let pbr = PbrProperties::dielectric("acrylic", [0.960, 0.970, 0.980], 0.05, 0.20, 1.49);
    let mut m = empty_material(
        "Plastic_PMMA_ACRYLIC",
        "acrylic",
        MaterialCategory::Plastic,
        1180.0,
        pbr,
    );
    m.modulus_of_elasticity = r(2.9, 3.3);
    m.poisson_ratio = r(0.35, 0.37);
    m.tensile_strength = r(62.0, 75.0);
    m.glass_transition_temperature = r(100.0, 108.0);
    m.heat_deflection_temperature = r(85.0, 98.0);
    m.max_service_temp = r(70.0, 85.0);
    m.thermal_conductivity = r(0.18, 0.21);
    m.thermal_expansion = r(7.0e-5, 7.8e-5);
    m
}

fn build_peek() -> Material {
    let pbr = PbrProperties::dielectric("peek", [0.760, 0.680, 0.560], 0.32, 1.0, 1.65);
    let mut m = empty_material(
        "Plastic_PEEK",
        "peek",
        MaterialCategory::Plastic,
        1320.0,
        pbr,
    );
    m.modulus_of_elasticity = r(3.6, 4.1);
    m.poisson_ratio = r(0.37, 0.39);
    m.tensile_strength = r(95.0, 105.0);
    m.yield_strength = r(90.0, 100.0);
    m.glass_transition_temperature = r(143.0, 145.0);
    m.melting_temperature = r(340.0, 345.0);
    m.max_service_temp = r(240.0, 260.0);
    m.thermal_conductivity = r(0.24, 0.28);
    m.thermal_expansion = r(4.5e-5, 5.2e-5);
    m
}

fn build_hdpe() -> Material {
    let pbr = PbrProperties::dielectric("hdpe", [0.940, 0.945, 0.940], 0.38, 1.0, 1.54);
    let mut m = empty_material(
        "Plastic_HDPE",
        "hdpe",
        MaterialCategory::Plastic,
        955.0,
        pbr,
    );
    m.modulus_of_elasticity = r(0.8, 1.2);
    m.tensile_strength = r(22.0, 32.0);
    m.melting_temperature = r(128.0, 136.0);
    m.max_service_temp = r(80.0, 100.0);
    m.thermal_conductivity = r(0.45, 0.52);
    m
}

fn build_pp() -> Material {
    let pbr = PbrProperties::dielectric("pp", [0.920, 0.925, 0.920], 0.40, 0.95, 1.49);
    let mut m = empty_material("Plastic_PP", "pp", MaterialCategory::Plastic, 905.0, pbr);
    m.modulus_of_elasticity = r(1.3, 1.8);
    m.tensile_strength = r(30.0, 38.0);
    m.melting_temperature = r(160.0, 166.0);
    m.max_service_temp = r(90.0, 105.0);
    m.thermal_conductivity = r(0.16, 0.22);
    m
}

fn build_pvc() -> Material {
    let pbr = PbrProperties::dielectric("pvc", [0.800, 0.815, 0.825], 0.32, 1.0, 1.54);
    let mut m = empty_material("Plastic_PVC", "pvc", MaterialCategory::Plastic, 1380.0, pbr);
    m.modulus_of_elasticity = r(2.7, 3.3);
    m.tensile_strength = r(45.0, 58.0);
    m.glass_transition_temperature = r(80.0, 85.0);
    m.max_service_temp = r(60.0, 70.0);
    m.thermal_conductivity = r(0.15, 0.19);
    m
}

fn build_tpu() -> Material {
    let pbr = PbrProperties::dielectric("tpu", [0.220, 0.230, 0.250], 0.55, 1.0, 1.50);
    let mut m = empty_material(
        "Elastomer_TPU",
        "tpu",
        MaterialCategory::Elastomer,
        1210.0,
        pbr,
    );
    m.hardness = r(85.0, 95.0);
    m.hardness_scale = Some("Shore A".into());
    m.modulus_of_elasticity = r(0.02, 0.08);
    m.poisson_ratio = r(0.47, 0.49);
    m.tensile_strength = r(30.0, 50.0);
    m.elongation_at_break = r(350.0, 600.0);
    m.max_service_temp = r(80.0, 100.0);
    m
}

fn build_rubber_natural() -> Material {
    let pbr = PbrProperties::dielectric("rubber", [0.140, 0.140, 0.150], 0.78, 1.0, 1.52);
    let mut m = empty_material(
        "Elastomer_RUBBER_NATURAL",
        "rubber",
        MaterialCategory::Elastomer,
        1150.0,
        pbr,
    );
    m.hardness = r(50.0, 75.0);
    m.hardness_scale = Some("Shore A".into());
    m.modulus_of_elasticity = r(0.002, 0.010);
    m.poisson_ratio = r(0.48, 0.499);
    m.tensile_strength = r(15.0, 28.0);
    m.elongation_at_break = r(400.0, 700.0);
    m.glass_transition_temperature = r(-72.0, -65.0);
    m.max_service_temp = r(70.0, 90.0);
    m.specific_heat_capacity = r(1800.0, 2000.0);
    m.thermal_conductivity = r(0.13, 0.16);
    m
}

fn build_silicone() -> Material {
    let pbr = PbrProperties::dielectric("silicone", [0.880, 0.900, 0.920], 0.55, 0.85, 1.41);
    let mut m = empty_material(
        "Elastomer_SILICONE",
        "silicone",
        MaterialCategory::Elastomer,
        1150.0,
        pbr,
    );
    m.hardness = r(40.0, 70.0);
    m.hardness_scale = Some("Shore A".into());
    m.modulus_of_elasticity = r(0.001, 0.005);
    m.poisson_ratio = r(0.47, 0.499);
    m.tensile_strength = r(6.0, 11.0);
    m.elongation_at_break = r(200.0, 600.0);
    m.glass_transition_temperature = r(-125.0, -120.0);
    m.max_service_temp = r(200.0, 250.0);
    m.thermal_conductivity = r(0.15, 0.25);
    m
}

fn build_neoprene() -> Material {
    let pbr = PbrProperties::dielectric("neoprene", [0.160, 0.165, 0.175], 0.72, 1.0, 1.55);
    let mut m = empty_material(
        "Elastomer_NEOPRENE",
        "neoprene",
        MaterialCategory::Elastomer,
        1230.0,
        pbr,
    );
    m.hardness = r(45.0, 75.0);
    m.hardness_scale = Some("Shore A".into());
    m.modulus_of_elasticity = r(0.003, 0.012);
    m.tensile_strength = r(12.0, 24.0);
    m.max_service_temp = r(95.0, 115.0);
    m
}

// ---- Woods ----

fn build_walnut() -> Material {
    let pbr = PbrProperties::dielectric("walnut", [0.380, 0.240, 0.150], 0.55, 1.0, 1.53);
    let mut m = empty_material(
        "Hardwood_WALNUT",
        "walnut",
        MaterialCategory::Wood,
        640.0,
        pbr,
    );
    m.compressive_strength_parallel = r(46.0, 58.0);
    m.janka_hardness = r(4800.0, 5800.0);
    m.modulus_of_elasticity = r(10.0, 13.0);
    m.modulus_of_rupture = r(90.0, 110.0);
    m.specific_heat_capacity = r(1200.0, 1700.0);
    m.thermal_conductivity = r(0.12, 0.18);
    m
}

fn build_oak() -> Material {
    let pbr = PbrProperties::dielectric("oak", [0.720, 0.550, 0.360], 0.55, 1.0, 1.53);
    let mut m = empty_material("Hardwood_OAK", "oak", MaterialCategory::Wood, 740.0, pbr);
    m.compressive_strength_parallel = r(48.0, 60.0);
    m.janka_hardness = r(5700.0, 6100.0);
    m.modulus_of_elasticity = r(11.0, 14.0);
    m.modulus_of_rupture = r(95.0, 115.0);
    m.specific_heat_capacity = r(1200.0, 1700.0);
    m.thermal_conductivity = r(0.15, 0.20);
    m
}

fn build_maple() -> Material {
    let pbr = PbrProperties::dielectric("maple", [0.850, 0.740, 0.560], 0.50, 1.0, 1.53);
    let mut m = empty_material(
        "Hardwood_MAPLE",
        "maple",
        MaterialCategory::Wood,
        705.0,
        pbr,
    );
    m.compressive_strength_parallel = r(50.0, 58.0);
    m.janka_hardness = r(6200.0, 6600.0);
    m.modulus_of_elasticity = r(11.5, 13.5);
    m.modulus_of_rupture = r(100.0, 115.0);
    m.specific_heat_capacity = r(1250.0, 1700.0);
    m.thermal_conductivity = r(0.15, 0.19);
    m
}

fn build_cherry() -> Material {
    let pbr = PbrProperties::dielectric("cherry", [0.680, 0.380, 0.240], 0.52, 1.0, 1.53);
    let mut m = empty_material(
        "Hardwood_CHERRY",
        "cherry",
        MaterialCategory::Wood,
        580.0,
        pbr,
    );
    m.compressive_strength_parallel = r(45.0, 52.0);
    m.janka_hardness = r(4000.0, 4400.0);
    m.modulus_of_elasticity = r(9.5, 11.5);
    m.modulus_of_rupture = r(80.0, 92.0);
    m.specific_heat_capacity = r(1200.0, 1650.0);
    m.thermal_conductivity = r(0.13, 0.17);
    m
}

fn build_birch() -> Material {
    let pbr = PbrProperties::dielectric("birch", [0.870, 0.780, 0.620], 0.52, 1.0, 1.53);
    let mut m = empty_material(
        "Hardwood_BIRCH",
        "birch",
        MaterialCategory::Wood,
        670.0,
        pbr,
    );
    m.compressive_strength_parallel = r(52.0, 60.0);
    m.janka_hardness = r(5400.0, 5800.0);
    m.modulus_of_elasticity = r(12.5, 14.5);
    m.modulus_of_rupture = r(105.0, 120.0);
    m.thermal_conductivity = r(0.14, 0.18);
    m
}

fn build_pine() -> Material {
    let pbr = PbrProperties::dielectric("pine", [0.890, 0.770, 0.550], 0.60, 1.0, 1.53);
    let mut m = empty_material("Softwood_PINE", "pine", MaterialCategory::Wood, 500.0, pbr);
    m.compressive_strength_parallel = r(30.0, 42.0);
    m.janka_hardness = r(1700.0, 3100.0);
    m.modulus_of_elasticity = r(8.0, 11.0);
    m.modulus_of_rupture = r(60.0, 85.0);
    m.specific_heat_capacity = r(1300.0, 1750.0);
    m.thermal_conductivity = r(0.11, 0.15);
    m
}

fn build_balsa() -> Material {
    let pbr = PbrProperties::dielectric("balsa", [0.920, 0.870, 0.760], 0.65, 1.0, 1.53);
    let mut m = empty_material("Wood_BALSA", "balsa", MaterialCategory::Wood, 160.0, pbr);
    m.compressive_strength_parallel = r(10.0, 16.0);
    m.janka_hardness = r(300.0, 450.0);
    m.modulus_of_elasticity = r(2.5, 4.0);
    m.modulus_of_rupture = r(18.0, 26.0);
    m.thermal_conductivity = r(0.05, 0.07);
    m
}

fn build_plywood_birch() -> Material {
    let pbr = PbrProperties::dielectric("plywood", [0.840, 0.740, 0.570], 0.55, 1.0, 1.53);
    let mut m = empty_material(
        "Wood_PLYWOOD_BIRCH",
        "plywood",
        MaterialCategory::Wood,
        680.0,
        pbr,
    );
    m.modulus_of_elasticity = r(7.5, 10.5);
    m.modulus_of_rupture = r(55.0, 80.0);
    m.thermal_conductivity = r(0.13, 0.17);
    m
}

fn build_mdf() -> Material {
    let pbr = PbrProperties::dielectric("mdf", [0.690, 0.570, 0.420], 0.68, 1.0, 1.53);
    let mut m = empty_material("Wood_MDF", "mdf", MaterialCategory::Wood, 750.0, pbr);
    m.modulus_of_elasticity = r(2.5, 4.0);
    m.modulus_of_rupture = r(22.0, 35.0);
    m.thermal_conductivity = r(0.12, 0.16);
    m
}

// ---- Glass, Ceramics, Semiconductors, Composites & Minerals ----

fn build_soda_lime_glass() -> Material {
    let pbr = PbrProperties::dielectric("glass", [0.950, 0.980, 0.970], 0.02, 0.15, 1.52);
    let mut m = empty_material(
        "Glass_SODA_LIME",
        "glass",
        MaterialCategory::CeramicGlass,
        2500.0,
        pbr,
    );
    m.modulus_of_elasticity = r(68.0, 74.0);
    m.poisson_ratio = r(0.21, 0.23);
    m.tensile_strength = r(30.0, 70.0);
    m.glass_transition_temperature = r(520.0, 600.0);
    m.max_service_temp = r(420.0, 480.0);
    m.specific_heat_capacity = r(800.0, 880.0);
    m.thermal_conductivity = r(0.9, 1.1);
    m.thermal_expansion = r(8.5e-6, 9.5e-6);
    m
}

fn build_borosilicate_glass() -> Material {
    let pbr = PbrProperties::dielectric(
        "borosilicate_glass",
        [0.965, 0.980, 0.985],
        0.02,
        0.12,
        1.47,
    );
    let mut m = empty_material(
        "Glass_BOROSILICATE",
        "borosilicate_glass",
        MaterialCategory::CeramicGlass,
        2230.0,
        pbr,
    );
    m.modulus_of_elasticity = r(62.0, 66.0);
    m.poisson_ratio = r(0.19, 0.21);
    m.glass_transition_temperature = r(520.0, 560.0);
    m.max_service_temp = r(450.0, 500.0);
    m.thermal_conductivity = r(1.1, 1.2);
    m.thermal_expansion = r(3.2e-6, 3.4e-6);
    m
}

fn build_alumina() -> Material {
    let pbr = PbrProperties::dielectric("alumina", [0.960, 0.955, 0.935], 0.25, 1.0, 1.76);
    let mut m = empty_material(
        "Ceramic_ALUMINA",
        "alumina",
        MaterialCategory::CeramicGlass,
        3900.0,
        pbr,
    );
    m.modulus_of_elasticity = r(350.0, 390.0);
    m.poisson_ratio = r(0.21, 0.23);
    m.modulus_of_rupture = r(300.0, 420.0);
    m.melting_temperature = r(2040.0, 2072.0);
    m.max_service_temp = r(1500.0, 1750.0);
    m.thermal_conductivity = r(25.0, 35.0);
    m.thermal_expansion = r(7.5e-6, 8.4e-6);
    m
}

fn build_zirconia() -> Material {
    let pbr = PbrProperties::dielectric("zirconia", [0.950, 0.945, 0.930], 0.18, 1.0, 2.15);
    let mut m = empty_material(
        "Ceramic_ZIRCONIA",
        "zirconia",
        MaterialCategory::CeramicGlass,
        6050.0,
        pbr,
    );
    m.modulus_of_elasticity = r(200.0, 215.0);
    m.poisson_ratio = r(0.30, 0.32);
    m.modulus_of_rupture = r(900.0, 1200.0);
    m.melting_temperature = r(2680.0, 2715.0);
    m.thermal_conductivity = r(2.0, 3.0);
    m.thermal_expansion = r(1.0e-5, 1.1e-5);
    m
}

fn build_silicon() -> Material {
    let pbr = PbrProperties::new("silicon", [0.340, 0.360, 0.400], 0.45, 0.05).with_ior(3.42);
    let mut m = empty_material(
        "Semiconductor_SILICON",
        "silicon",
        MaterialCategory::Semiconductor,
        2329.0,
        pbr,
    );
    m.modulus_of_elasticity = r(130.0, 185.0);
    m.poisson_ratio = r(0.22, 0.28);
    m.melting_temperature = r(1412.0, 1416.0);
    m.specific_heat_capacity = r(700.0, 715.0);
    m.thermal_conductivity = r(145.0, 155.0);
    m.thermal_expansion = r(2.5e-6, 2.7e-6);
    m
}

fn build_carbon_fiber() -> Material {
    let pbr = PbrProperties::new("carbon_fiber", [0.120, 0.120, 0.130], 0.10, 0.25).with_ior(1.55);
    let mut m = empty_material(
        "Composite_CARBON_FIBER",
        "carbon_fiber",
        MaterialCategory::Composite,
        1550.0,
        pbr,
    );
    m.modulus_of_elasticity = r(120.0, 150.0);
    m.poisson_ratio = r(0.28, 0.32);
    m.tensile_strength = r(1200.0, 1800.0);
    m.max_service_temp = r(110.0, 160.0);
    m.thermal_conductivity = r(5.0, 12.0);
    m.thermal_expansion = r(-1.0e-6, 2.0e-6);
    m
}

fn build_fr4_fiberglass() -> Material {
    let pbr = PbrProperties::dielectric("fr4", [0.140, 0.420, 0.240], 0.38, 1.0, 1.52);
    let mut m = empty_material(
        "Composite_FR4_FIBERGLASS",
        "fr4",
        MaterialCategory::Composite,
        1850.0,
        pbr,
    );
    m.modulus_of_elasticity = r(20.0, 24.0);
    m.tensile_strength = r(280.0, 340.0);
    m.glass_transition_temperature = r(135.0, 170.0);
    m.max_service_temp = r(120.0, 140.0);
    m.thermal_conductivity = r(0.28, 0.35);
    m
}

fn build_granite() -> Material {
    let pbr = PbrProperties::dielectric("granite", [0.420, 0.415, 0.410], 0.65, 1.0, 1.54);
    let mut m = empty_material(
        "Mineral_GRANITE",
        "granite",
        MaterialCategory::Mineral,
        2750.0,
        pbr,
    );
    m.modulus_of_elasticity = r(50.0, 70.0);
    m.poisson_ratio = r(0.20, 0.26);
    m.thermal_conductivity = r(2.5, 3.2);
    m.thermal_expansion = r(6.0e-6, 8.0e-6);
    m
}

fn build_concrete() -> Material {
    let pbr = PbrProperties::dielectric("concrete", [0.620, 0.620, 0.610], 0.85, 1.0, 1.52);
    let mut m = empty_material(
        "Mineral_CONCRETE",
        "concrete",
        MaterialCategory::Mineral,
        2400.0,
        pbr,
    );
    m.modulus_of_elasticity = r(25.0, 35.0);
    m.poisson_ratio = r(0.18, 0.22);
    m.thermal_conductivity = r(1.4, 1.8);
    m.thermal_expansion = r(1.0e-5, 1.2e-5);
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOX_VOLUME: f64 = 10.0 * 20.0 * 30.0; // 6000.0

    fn expected_mass(volume: f64, density_kg_m3: f64, length_unit: &str, mass_unit: &str) -> f64 {
        let m_per_unit = match length_unit {
            "mm" => 0.001,
            "m" => 1.0,
            "in" => METERS_PER_INCH,
            _ => unreachable!(),
        };
        let kg_per_unit = match mass_unit {
            "g" => 0.001,
            "kg" => 1.0,
            "lb" => KG_PER_LB,
            _ => unreachable!(),
        };
        let density = density_kg_m3 * m_per_unit.powi(3) / kg_per_unit;
        volume * density
    }

    #[test]
    fn catalog_invariants_and_listings() {
        assert_eq!(list_materials().len(), CATALOG.len());
        assert_eq!(list_material_families().len(), CATALOG.len());

        // Verify sorted canonical list and valid physical properties on every entry.
        for window in list_materials().windows(2) {
            assert!(
                window[0] < window[1],
                "list_materials must be sorted: {} vs {}",
                window[0],
                window[1]
            );
        }

        for fm in all_materials() {
            assert!(
                fm.density() > 0.0 && fm.density().is_finite(),
                "{} has invalid density {}",
                fm.canonical_name(),
                fm.density()
            );
            for ch in fm.base_color() {
                assert!((0.0..=1.0).contains(&ch));
            }
            assert!((0.0..=1.0).contains(&fm.metallic()));
            assert!((0.0..=1.0).contains(&fm.roughness()));
            assert!((0.0..=1.0).contains(&fm.opacity()));
            assert!(fm.ior() >= 1.0);

            // Every canonical name and family name must round-trip via resolve().
            let resolved_by_canon = resolve(fm.canonical_name()).unwrap();
            assert_eq!(resolved_by_canon.canonical_name(), fm.canonical_name());
            let resolved_by_family = resolve(&fm.material.family).unwrap();
            assert_eq!(resolved_by_family.canonical_name(), fm.canonical_name());
        }
    }

    #[test]
    fn core_engineering_catalog_coverage_and_densities() {
        let cases: &[(&str, &str, f64)] = &[
            ("aluminum", "Alu_G6061_T6", 2700.0),
            ("aluminium", "Alu_G6061_T6", 2700.0),
            ("steel", "Steel_MILD_A36", 7800.0),
            ("mild_steel", "Steel_MILD_A36", 7800.0),
            ("stainless", "Stainless_G304_ANNEALED", 8000.0),
            ("brass", "Brass_C360_HALF_HARD", 8500.0),
            ("copper", "Copper_C110_ANNEALED", 8960.0),
            ("titanium", "Titanium_GR5_ANNEALED", 4430.0),
            ("abs", "Plastic_ABS", 1040.0),
            ("pla", "Plastic_PLA", 1240.0),
            ("petg", "Plastic_PETG", 1270.0),
            ("nylon", "Plastic_NYLON_PA6", 1140.0),
            ("pc", "Plastic_PC", 1200.0),
            ("glass", "Glass_SODA_LIME", 2500.0),
            ("walnut", "Hardwood_WALNUT", 640.0),
            ("oak", "Hardwood_OAK", 740.0),
            ("wood", "Hardwood_OAK", 740.0),
            ("rubber", "Elastomer_RUBBER_NATURAL", 1150.0),
            ("silicone", "Elastomer_SILICONE", 1150.0),
            ("silicon", "Semiconductor_SILICON", 2329.0),
            ("gold", "Gold_24K", 19300.0),
            ("silver", "Silver_PURE", 10490.0),
        ];

        for &(query, expected_canon, expected_density) in cases {
            let fm = resolve(query).unwrap_or_else(|e| panic!("failed to resolve {query}: {e}"));
            assert_eq!(fm.canonical_name(), expected_canon);
            assert!((fm.kg_per_m3() - expected_density).abs() < 1e-9);
            assert!((fm.g_per_cm3() - expected_density * 1e-3).abs() < 1e-12);
        }
    }

    #[test]
    fn name_normalization_and_family_grade_lookup() {
        for variant in [
            "brass",
            "Brass",
            "BRASS",
            "brass_c360_half_hard",
            "Brass-C360-half hard",
            "  Brass / C360 / Half-Hard  ",
        ] {
            let resolved = resolve(variant).unwrap();
            assert_eq!(canonical_name(&resolved), "Brass_C360_HALF_HARD");
        }

        assert_eq!(
            resolve("walnut").unwrap().canonical_name(),
            "Hardwood_WALNUT"
        );
        assert_eq!(
            resolve("alu_g6061_t6").unwrap().canonical_name(),
            "Alu_G6061_T6"
        );
        assert_eq!(resolve("abs_").unwrap().canonical_name(), "Plastic_ABS");

        assert!(by_name("unobtainium").is_none());
        let err = resolve("unobtainium").unwrap_err();
        assert!(matches!(err, B123dError::InvalidArgument(_)));
    }

    #[test]
    fn fresh_instances_do_not_alias_transforms() {
        let mut first = resolve("brass").unwrap();
        let second = resolve("brass").unwrap();

        assert_eq!(first.scale, [1.0, 1.0]);
        assert_eq!(first.rotation, 0.0);

        first.scale = [2.0, 3.0];
        first.rotation = 45.0;
        assert_eq!(second.scale, [1.0, 1.0]);
        assert_eq!(second.rotation, 0.0);
    }

    #[test]
    fn mass_and_density_conversions_match_upstream() {
        let brass = metals::brass();
        let walnut = wood::walnut();

        // Default (MM, G)
        assert!(
            (brass.mass_g_for_volume_mm3(BOX_VOLUME)
                - expected_mass(BOX_VOLUME, brass.density(), "mm", "g"))
            .abs()
                < 1e-9
        );
        assert!(
            (walnut.mass_g_for_volume_mm3(BOX_VOLUME)
                - expected_mass(BOX_VOLUME, walnut.density(), "mm", "g"))
            .abs()
                < 1e-9
        );

        // (M, KG)
        assert!(
            (brass.mass_for_volume(BOX_VOLUME, 1.0, 1.0).unwrap()
                - expected_mass(BOX_VOLUME, brass.density(), "m", "kg"))
            .abs()
                < 1e-9
        );

        // (IN, LB)
        assert!(
            (brass
                .mass_for_volume(BOX_VOLUME, METERS_PER_INCH, KG_PER_LB)
                .unwrap()
                - expected_mass(BOX_VOLUME, brass.density(), "in", "lb"))
            .abs()
                < 1e-9
        );
        assert!(
            (BOX_VOLUME * brass.lb_per_in3()
                - expected_mass(BOX_VOLUME, brass.density(), "in", "lb"))
            .abs()
                < 1e-9
        );

        // Upstream docs/how_to/materials.py cross-check:
        // Box(100, 60, 5) = 30_000 volume units of aluminum (2700 kg/m^3):
        //   81.0 g in mm, 0.081 kg in mm, 2926.31 lb in inches.
        let alu = metals::aluminum();
        assert!((alu.mass_g_for_volume_mm3(30_000.0) - 81.0).abs() < 1e-9);
        assert!((alu.mass_for_volume(30_000.0, 0.001, 1.0).unwrap() - 0.081).abs() < 1e-12);
        assert!(
            (alu.mass_for_volume(30_000.0, METERS_PER_INCH, KG_PER_LB)
                .unwrap()
                - 2_926.310_652_006_778)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn specs_from_str_and_display_formatting() {
        let from_str_fm: FinishedMaterial = "Titanium".parse().unwrap();
        assert_eq!(from_str_fm.canonical_name(), "Titanium_GR5_ANNEALED");

        let from_str_raw: Material = "walnut".parse().unwrap();
        assert_eq!(from_str_raw.name, "Hardwood_WALNUT");
        let summary = from_str_raw.to_string();
        assert!(summary.contains("Hardwood_WALNUT"));
        assert!(summary.contains("640 kg/m³"));
        assert!(summary.contains("4800 to 5800 N"));

        let finish: SurfaceFinish = "bead-blast".parse().unwrap();
        assert_eq!(finish, SurfaceFinish::BeadBlast);
        assert!((finish.surface_roughness_ra_um() - 3.20).abs() < 1e-9);

        let via_raw_spec = resolve_material((from_str_raw.clone(), finishes::oiled())).unwrap();
        assert_eq!(via_raw_spec.finish, Some(SurfaceFinish::Oiled));
        assert_eq!(via_raw_spec.density(), 640.0);

        let via_finished_ref = resolve_material(&via_raw_spec).unwrap();
        assert_eq!(via_finished_ref, via_raw_spec);
    }

    #[test]
    fn mechanical_thermal_ranges_and_property_units() {
        let alu = metals::aluminum();
        let e = alu.material.modulus_of_elasticity.unwrap();
        assert_eq!((e.min, e.max, e.value_at(0.5)), (66.0, 70.0, 68.0));
        assert!(e.contains(68.0));
        assert!((e.value_at(2.0) - 74.0).abs() < 1e-12);

        let pc = plastics::pc();
        assert_eq!(pc.density(), 1200.0);
        assert!(pc.material.glass_transition_temperature.is_some());

        assert_eq!(property_unit("density"), Some("kg/m³"));
        assert_eq!(property_unit("modulus_of_elasticity"), Some("GPa"));
        assert_eq!(property_unit("unknown_prop"), None);
    }

    #[test]
    fn finishes_modify_pbr_without_changing_density() {
        let bare = metals::brass();
        assert_eq!(bare.metallic(), 1.0);
        assert_eq!(bare.roughness(), 0.0);

        let brushed = resolve_with_finish("brass", finishes::brushed()).unwrap();
        assert_eq!(brushed.finish.as_ref().unwrap().name(), "Brushed");
        assert_eq!(brushed.density(), bare.density());
        assert!(brushed.roughness() > bare.roughness());
        assert_eq!(brushed.metallic(), 1.0);

        // Colon finish syntax in resolve()
        let via_colon = resolve("brass:brushed").unwrap();
        assert_eq!(via_colon, brushed);

        // Powder coat switches surface appearance to dielectric while preserving steel density
        let coated =
            resolve_material(("mild_steel", finishes::powder_coat([0.1, 0.2, 0.8]))).unwrap();
        assert_eq!(coated.density(), 7800.0);
        assert_eq!(coated.metallic(), 0.0);
        assert_eq!(coated.base_color(), [0.1, 0.2, 0.8]);
    }

    #[test]
    fn pbr_srgb_to_linear_gltf_and_override_guard() {
        let brass = metals::brass();
        let factor = brass.gltf_base_color_factor();
        for (lin, srgb) in factor[..3].iter().zip(brass.base_color()) {
            let expected = if srgb <= 0.04045 {
                srgb / 12.92
            } else {
                ((srgb + 0.055) / 1.055).powf(2.4)
            };
            assert!((lin - expected).abs() < 1e-12);
            assert!((linear_to_srgb(*lin) - srgb).abs() < 1e-12);
        }
        assert!((factor[3] - 1.0).abs() < 1e-12);

        // Translucent dielectric glass checks
        let glass = ceramics::glass();
        assert!(glass.opacity() < 0.5);
        assert!((glass.ior() - 1.52).abs() < 1e-9);
        assert_eq!(glass.metallic(), 0.0);

        // Upstream guard: pbr= override excludes custom scale/rotation
        let err = FinishedMaterial::try_new(
            brass.material.clone(),
            None,
            Some(brass.pbr.clone()),
            Some([2.0, 2.0]),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, B123dError::InvalidArgument(_)));

        let transformed = FinishedMaterial::try_new(
            brass.material.clone(),
            None,
            None,
            Some([2.0, 2.0]),
            Some(30.0),
        )
        .unwrap();
        let formatted = transformed.to_string();
        assert!(formatted.contains("scale=(2.0, 2.0)"));
        assert!(formatted.contains("rotation=30.0"));
    }

    #[test]
    fn custom_materials_zero_density_and_serde_roundtrip() {
        let alloy = metals::custom_metal("myalloy", 1234.0).unwrap();
        assert_eq!(alloy.material.name, "myalloy");
        assert_eq!(alloy.density(), 1234.0);
        assert!(
            (alloy.mass_g_for_volume_mm3(BOX_VOLUME)
                - expected_mass(BOX_VOLUME, 1234.0, "mm", "g"))
            .abs()
                < 1e-9
        );

        let zero_brass = metals::brass().with_density(0.0).unwrap();
        assert_eq!(zero_brass.mass_g_for_volume_mm3(100.0), 0.0);

        assert!(metals::custom_metal("negative", -1.0).is_err());
        assert!(metals::custom_metal("nan", f64::NAN).is_err());

        // Serde JSON round-trip
        let sample = resolve_material(("aluminum", finishes::anodize([0.2, 0.5, 0.9]))).unwrap();
        let json = serde_json::to_string(&sample).unwrap();
        let decoded: FinishedMaterial = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, sample);
    }
}
