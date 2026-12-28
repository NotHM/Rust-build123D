//! Top-level facade crate and prelude for `build123d-rs`.
//!
//! # Acyclic Crate Role
//!
//! `build123d` is the root re-export crate at the top of the workspace DAG.
//! It depends on `b123d-occt-sys`, `b123d-core`, `b123d-text`,
//! `b123d-topology`, `b123d-builder`, `b123d-io`, and `b123d-viz`, and is not
//! depended on by any other workspace crate.

pub use b123d_builder as builder;
pub use b123d_core as core;
pub use b123d_io as io;
pub use b123d_occt_sys as occt_sys;
pub use b123d_text as text;
pub use b123d_topology as topology;
pub use b123d_viz as viz;

pub mod prelude;

#[cfg(test)]
mod tests {
    use super::prelude::*;

    fn build_filleted_bracket_direct() -> Result<Solid> {
        let base = Solid::make_box_centered(60.0, 40.0, 6.0)?;
        let flange = Solid::make_box(60.0, 6.0, 30.0)?
            .as_shape()
            .translated((-30.0, 14.0, 3.0))?;
        let joined = base.as_shape().fuse(&flange)?;

        let hole = Solid::make_cylinder(4.0, 20.0, 360.0)?
            .as_shape()
            .translated((0.0, -5.0, -10.0))?;
        let drilled = joined.cut(&hole)?;

        let solid = drilled.solids().first_or_err()?.clone();
        let front_corners = solid
            .as_shape()
            .edges()
            .filter_by_geom_type(GeomType::Line)
            .filter_by_axis(Axis::Z, 1.0)
            .filter_by_position(Axis::Y, -25.0, -15.0, (true, true))
            .into_vec();
        assert_eq!(front_corners.len(), 2);

        solid.fillet(3.0, &front_corners)
    }

    fn build_filleted_bracket_builder() -> Result<Part> {
        BuildPart::build(|p| {
            p.add_object(&BoxObj::new(60.0, 40.0, 6.0))?;
            p.with_locations(vec![Location::from_position((0.0, 17.0, 18.0))], |p| {
                p.add_object(&BoxObj::new(60.0, 6.0, 30.0))
            })?;
            p.with_locations(vec![Location::from_position((0.0, -5.0, 3.0))], |p| {
                p.add_object_with_mode(&HoleObj::new(4.0, Some(10.0)), Mode::Subtract)
            })?;

            let front_corners: Vec<Shape> = p
                .edges(Select::All)?
                .filter_by_geom_type(GeomType::Line)
                .filter_by_axis(Axis::Z, 1.0)
                .filter_by_position(Axis::Y, -25.0, -15.0, (true, true))
                .into_vec()
                .into_iter()
                .map(Shape::from)
                .collect();
            assert_eq!(front_corners.len(), 2);

            fillet(p, &front_corners, 3.0)?;
            Ok(())
        })
    }

    #[test]
    fn filleted_bracket_direct_and_builder_match() {
        let direct = build_filleted_bracket_direct().expect("direct bracket");
        let built = build_filleted_bracket_builder().expect("builder bracket");

        assert!(direct.as_shape().is_valid());
        assert!(built.as_shape().is_valid());

        // Analytical volume:
        //   base (60*40*6 = 14400) + flange (60*6*30 = 10800)
        //   - hole (pi*4^2*6 = 301.5929)
        //   - 2 corner fillets (2 * (9 - 9*pi/4) * 6 = 23.1770)
        //   = 24875.2301
        let expected = 14400.0 + 10800.0
            - std::f64::consts::PI * 16.0 * 6.0
            - 2.0 * (9.0 - 9.0 * std::f64::consts::FRAC_PI_4) * 6.0;

        let v_direct = direct.as_shape().volume();
        let v_built = built.as_shape().volume();
        assert!(
            (v_direct - expected).abs() < 0.5,
            "direct volume {v_direct} vs expected {expected}"
        );
        assert!(
            (v_built - expected).abs() < 0.5,
            "builder volume {v_built} vs expected {expected}"
        );
        assert!(
            (v_direct - v_built).abs() < 1e-2,
            "direct ({v_direct}) and builder ({v_built}) volumes must match"
        );

        let vtp = built.to_vtp_xml().expect("vtp export");
        assert!(vtp.contains("<VTKFile type=\"PolyData\""));

        let html = direct.to_html_preview().expect("html export");
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(!html.contains("https://"));
    }
}
