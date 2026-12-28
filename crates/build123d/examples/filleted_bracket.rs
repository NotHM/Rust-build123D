//! Filleted L-bracket built in both Direct/Algebra and Scoped Builder styles.
//!
//! Run with:
//! ```bash
//! cargo run -p build123d --example filleted_bracket
//! ```

use build123d::prelude::*;

fn build_direct() -> Result<Solid> {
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

    solid.fillet(3.0, &front_corners)
}

fn build_scoped() -> Result<Part> {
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

        fillet(p, &front_corners, 3.0)?;
        Ok(())
    })
}

fn main() -> Result<()> {
    let direct = build_direct()?;
    let scoped = build_scoped()?;

    let expected = 14400.0 + 10800.0
        - std::f64::consts::PI * 16.0 * 6.0
        - 2.0 * (9.0 - 9.0 * std::f64::consts::FRAC_PI_4) * 6.0;

    println!("Direct volume:     {:.4} mm^3", direct.as_shape().volume());
    println!("Builder volume:    {:.4} mm^3", scoped.as_shape().volume());
    println!("Analytical volume: {expected:.4} mm^3");

    let out_step = std::env::temp_dir().join("filleted_bracket.step");
    let out_html = std::env::temp_dir().join("filleted_bracket.html");
    build123d::io::export_step(scoped.as_shape(), &out_step, &StepExportOptions::default())?;
    build123d::viz::write_html_preview(
        scoped.as_shape(),
        &out_html,
        &build123d::viz::HtmlViewerOptions::default(),
    )?;
    println!("Wrote STEP preview: {}", out_step.display());
    println!("Wrote HTML preview: {}", out_html.display());
    Ok(())
}
