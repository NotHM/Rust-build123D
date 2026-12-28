//! Surface-native sheet-metal L-bracket with flange bend and flat-pattern unfold.
//!
//! Run with:
//! ```bash
//! cargo run -p build123d --example sheet_metal_bracket
//! ```

use build123d::builder::ops::sheet::{edge_flange_in, unfold_in, EdgeFlangeOptions, UnfoldOptions};
use build123d::prelude::*;

fn main() -> Result<()> {
    let params = SheetMetalParameters::new(2.0, Some(2.0), 0.5, SheetSurface::Inside)?;
    let mut sheet = BuildSheet::new(params)?;

    // 1. Base blank with a centered mounting hole.
    sheet.with_sketch(Mode::Add, |s| {
        s.add(Face::make_rect(80.0, 40.0, &Plane::xy())?)?;
        Ok(())
    })?;
    sheet.with_sketch(Mode::Subtract, |s| {
        s.add(Face::make_circle(5.0, &Plane::xy())?)?;
        Ok(())
    })?;

    // 2. Fold a 90-degree flange along the +X rim.
    let rim_edge = sheet
        .rims(Select::All)?
        .filter_by_axis(Axis::Y, 1.0)
        .sort_by_axis(Axis::X, false)
        .last()
        .cloned()
        .ok_or_else(|| B123dError::invalid_argument("expected +X rim edge"))?;
    let opts = EdgeFlangeOptions::new(30.0).with_angle(90.0);
    edge_flange_in(&mut sheet, &[rim_edge], opts)?;

    let folded_area = sheet.area()?;
    let solid = sheet.to_solid()?;
    println!("Folded surface area: {folded_area:.4} mm^2");
    println!("Thickened solid vol: {:.4} mm^3", solid.as_shape().volume());
    println!("Solid valid:         {}", solid.as_shape().is_valid());

    // 3. Unfold back to a flat pattern.
    let unfolded = unfold_in(&sheet, UnfoldOptions::default())?;
    println!("Unfolded flat area:  {:.4} mm^2", unfolded.flat.area()?);
    Ok(())
}
