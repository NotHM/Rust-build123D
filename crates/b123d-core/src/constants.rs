//! Unit, mass, tolerance, and angle constants for `build123d-rs`.
//!
//! Length and mass constants mirror upstream `build123d/build_constants.py`
//! verbatim (base length unit: millimeter; base mass unit: gram).
//! Geometric tolerance and angle conversion constants mirror upstream
//! `build123d/geometry.py`.
//!
//! Unit conversion tables use the canonical `build_enums.Unit` string symbols
//! (`"µm"`, `"mm"`, `"cm"`, `"m"`, `"in"`, `"ft"`, `"g"`, `"kg"`, `"lb"`) so
//! this module has no dependency on `enums.rs`.

// ---------------------------------------------------------------------------
// Length constants (upstream: build_constants.py)
// ---------------------------------------------------------------------------

/// One micrometer (micron) in millimeters (`0.001 mm`).
pub const MC: f64 = 0.001;

/// One millimeter (the canonical base length unit).
pub const MM: f64 = 1.0;

/// One centimeter in millimeters (`10 mm`).
pub const CM: f64 = 10.0 * MM;

/// One meter in millimeters (`1000 mm`).
pub const M: f64 = 1000.0 * MM;

/// One international inch in millimeters (`25.4 mm`).
pub const IN: f64 = 25.4 * MM;

/// One international foot in millimeters (`12 in = 304.8 mm`).
pub const FT: f64 = 12.0 * IN;

/// One thousandth of an inch (mil / thou) in millimeters (`IN / 1000`).
pub const THOU: f64 = IN / 1000.0;

/// Number of each length unit per meter, keyed by canonical `Unit` symbol.
///
/// Mirrors upstream `UNITS_PER_METER` in `build_constants.py`:
/// `in`, `ft`, `µm`, `mm`, `cm`, `m`.
pub const UNITS_PER_METER: [(&str, f64); 6] = [
    ("in", M / IN),
    ("ft", M / FT),
    ("µm", M / MC),
    ("mm", M / MM),
    ("cm", M / CM),
    ("m", 1.0),
];

/// Returns the number of `unit`s in one meter for a canonical length unit symbol.
///
/// Recognized symbols match upstream `build_enums.Unit`: `"in"`, `"ft"`, `"µm"`,
/// `"mm"`, `"cm"`, and `"m"`. Returns `None` for unknown or non-length units.
pub fn units_per_meter(unit: &str) -> Option<f64> {
    match unit {
        "in" => Some(M / IN),
        "ft" => Some(M / FT),
        "µm" => Some(M / MC),
        "mm" => Some(M / MM),
        "cm" => Some(M / CM),
        "m" => Some(1.0),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Mass constants (upstream: build_constants.py)
// ---------------------------------------------------------------------------

/// One gram (the canonical base mass unit).
pub const G: f64 = 1.0;

/// One kilogram in grams (`1000 g`).
pub const KG: f64 = 1000.0 * G;

/// Exact number of grams per international avoirdupois pound (`453.59237`).
pub const G_PER_LB: f64 = 453.59237;

/// One international avoirdupois pound in grams (`G_PER_LB * G`).
pub const LB: f64 = G_PER_LB * G;

/// Number of each mass unit per kilogram, keyed by canonical `Unit` symbol.
///
/// Mirrors upstream `UNITS_PER_KILOGRAM` in `build_constants.py`:
/// `g`, `kg`, `lb`.
pub const UNITS_PER_KILOGRAM: [(&str, f64); 3] = [("g", KG / G), ("kg", 1.0), ("lb", KG / LB)];

/// Returns the number of `unit`s in one kilogram for a canonical mass unit symbol.
///
/// Recognized symbols match upstream `build_enums.Unit`: `"g"`, `"kg"`, and `"lb"`.
/// Returns `None` for unknown or non-mass units.
pub fn units_per_kilogram(unit: &str) -> Option<f64> {
    match unit {
        "g" => Some(KG / G),
        "kg" => Some(1.0),
        "lb" => Some(KG / LB),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Tolerance and angle constants (upstream: geometry.py)
// ---------------------------------------------------------------------------

/// Default geometric tolerance used throughout `build123d` (`1e-6`).
pub const TOLERANCE: f64 = 1e-6;

/// Decimal digits corresponding to [`TOLERANCE`] (`abs(int(log10(TOLERANCE))) == 6`).
pub const TOL_DIGITS: u32 = 6;

/// Coarse geometric tolerance (`1e-2`).
pub const TOL: f64 = 1e-2;

/// Multiplier converting degrees to radians (`π / 180`).
pub const DEG2RAD: f64 = std::f64::consts::PI / 180.0;

/// Multiplier converting radians to degrees (`180 / π`).
pub const RAD2DEG: f64 = 180.0 / std::f64::consts::PI;

/// Decimal digits used when rounding values for geometry equality and hashing keys
/// (`TOL_DIGITS - 1 == 5`).
pub const GEOM_KEY_DIGITS: u32 = TOL_DIGITS - 1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_unit_ratios() {
        assert_eq!(MM, 1.0);
        assert_eq!(MC, 0.001 * MM);
        assert_eq!(CM, 10.0 * MM);
        assert_eq!(M, 1000.0 * MM);
        assert_eq!(IN, 25.4 * MM);
        assert_eq!(FT, 12.0 * IN);
        assert!((FT - 304.8 * MM).abs() < 1e-12);
        assert_eq!(THOU, IN / 1000.0);
        assert!((THOU - 0.0254 * MM).abs() < 1e-15);
    }

    #[test]
    fn mass_unit_ratios() {
        assert_eq!(G, 1.0);
        assert_eq!(KG, 1000.0 * G);
        assert_eq!(G_PER_LB, 453.59237);
        assert_eq!(LB, G_PER_LB * G);
    }

    #[test]
    fn units_per_meter_table_and_lookup() {
        assert_eq!(UNITS_PER_METER.len(), 6);
        for &(symbol, factor) in &UNITS_PER_METER {
            assert_eq!(units_per_meter(symbol), Some(factor));
        }

        assert_eq!(units_per_meter("m"), Some(1.0));
        assert_eq!(units_per_meter("cm"), Some(100.0));
        assert_eq!(units_per_meter("mm"), Some(1000.0));
        assert!((units_per_meter("µm").unwrap() - 1_000_000.0).abs() < 1e-9);
        assert!((units_per_meter("in").unwrap() - (1000.0 / 25.4)).abs() < 1e-12);
        assert!((units_per_meter("ft").unwrap() - (1000.0 / 304.8)).abs() < 1e-12);

        // Non-length and unknown symbols return None.
        assert_eq!(units_per_meter("g"), None);
        assert_eq!(units_per_meter("kg"), None);
        assert_eq!(units_per_meter("lb"), None);
        assert_eq!(units_per_meter("yd"), None);
        assert_eq!(units_per_meter(""), None);
    }

    #[test]
    fn units_per_kilogram_table_and_lookup() {
        assert_eq!(UNITS_PER_KILOGRAM.len(), 3);
        for &(symbol, factor) in &UNITS_PER_KILOGRAM {
            assert_eq!(units_per_kilogram(symbol), Some(factor));
        }

        assert_eq!(units_per_kilogram("kg"), Some(1.0));
        assert_eq!(units_per_kilogram("g"), Some(1000.0));
        assert!((units_per_kilogram("lb").unwrap() - (1000.0 / 453.59237)).abs() < 1e-12);

        // Non-mass and unknown symbols return None.
        assert_eq!(units_per_kilogram("mm"), None);
        assert_eq!(units_per_kilogram("in"), None);
        assert_eq!(units_per_kilogram("oz"), None);
        assert_eq!(units_per_kilogram(""), None);
    }

    #[test]
    fn tolerance_and_angle_constants() {
        assert_eq!(TOLERANCE, 1e-6);
        assert_eq!(TOL_DIGITS, 6);
        assert_eq!(GEOM_KEY_DIGITS, TOL_DIGITS - 1);
        assert_eq!(TOL, 1e-2);
        assert_eq!(10_f64.powi(-(TOL_DIGITS as i32)), TOLERANCE);
        assert!((DEG2RAD * 180.0 - std::f64::consts::PI).abs() < 1e-15);
        assert!((RAD2DEG * std::f64::consts::PI - 180.0).abs() < 1e-12);
        assert!((DEG2RAD * RAD2DEG - 1.0).abs() < 1e-15);
    }
}
