//! Version metadata for `build123d-rs`.
//!
//! Ported from `build123d`'s `version.py`. Rather than resolving
//! SCM metadata dynamically at runtime with a `"0.0.0"` fallback, the crate
//! version is embedded at compile time from `Cargo.toml`, the targeted
//! `build123d` commit SHA is recorded below, and the linked
//! OpenCASCADE Technology (OCCT) version is queried directly from
//! `b123d-occt-sys`.

/// Compile-time crate version of `build123d-rs` (from `CARGO_PKG_VERSION`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Reference `build123d` git commit SHA that this port targets.
pub const UPSTREAM_BUILD123D_REF: &str = "a57e0e9de57b6760ffa71b47b57fbf4bb48a6002";

/// Returns the version string of the linked OCCT library (e.g. `"8.0.2"`).
pub fn occt_version() -> String {
    b123d_occt_sys::occt_version_string()
}

/// Returns a human-readable summary of the `build123d-rs`, upstream `build123d`,
/// and linked OCCT versions.
pub fn version_info() -> String {
    format!(
        "build123d-rs {VERSION} (upstream build123d {UPSTREAM_BUILD123D_REF}, OCCT {})",
        occt_version()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_constants_are_populated() {
        assert!(!VERSION.is_empty());
        assert_eq!(UPSTREAM_BUILD123D_REF.len(), 40);
        assert!(UPSTREAM_BUILD123D_REF
            .bytes()
            .all(|b| b.is_ascii_hexdigit()));
    }

    #[test]
    fn occt_version_matches_expected() {
        assert_eq!(occt_version(), "8.0.2");
    }

    #[test]
    fn version_info_contains_all_components() {
        let info = version_info();
        assert!(info.contains(VERSION));
        assert!(info.contains(UPSTREAM_BUILD123D_REF));
        assert!(info.contains("8.0.2"));
    }
}
