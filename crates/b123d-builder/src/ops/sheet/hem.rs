//! Sheet-metal hem operations (`Flat` / closed, `Open`, `Teardrop`, `Rolled`).
//!
//! Mirrors upstream `build123d/operations_sheet.py` (`hem` and `_hem_parameters`),
//! solving the nonlinear teardrop hem leg equation via [`brentq_default`].

use b123d_core::constants::RAD2DEG;
use b123d_core::enums::{BendPosition, HemType};
use b123d_core::{B123dError, Result};
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::sheet_utils::MIN_BEND_RADIUS;
use b123d_topology::{Edge, Shape, SheetMetalParameters, Shell};

use crate::common::types::BuildSheet;
use crate::ops::sheet::core::{brentq_default, resolved_bend_radius, SheetOpContext};
use crate::ops::sheet::flange::flange_faces;

// ---------------------------------------------------------------------------
// Hem profile & option structs
// ---------------------------------------------------------------------------

/// Resolved geometric profile of a sheet-metal hem bend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HemProfile {
    /// Length of the folded-back straight leg (`0.0` for [`HemType::Rolled`]).
    pub leg_length: f64,
    /// Bend sweep angle in degrees (`180.0` for flat/open, up to `270+` for rolled).
    pub bend_angle_deg: f64,
    /// Physical inside bend radius (at least [`MIN_BEND_RADIUS`]).
    pub bend_radius: f64,
}

/// Configuration options for [`hem`].
///
/// Uses the canonical [`HemType`] enum (`Flat` / closed, `Open`, `Teardrop`,
/// `Rolled`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HemOptions {
    /// Hem profile style.
    pub hem_type: HemType,
    /// Folded-back leg width (`Flat`, `Open`, `Teardrop`).
    pub width: Option<f64>,
    /// Gap between the leg and the sheet (`Open`, optional for `Teardrop`).
    pub opening: Option<f64>,
    /// Inside radius of the curl (`Teardrop`, `Rolled`).
    pub radius: Option<f64>,
    /// Sweep angle in degrees for [`HemType::Rolled`].
    pub roll_angle: Option<f64>,
}

impl HemOptions {
    /// Construct a flat (closed) 180° hem of overall `width`.
    pub fn flat(width: f64) -> Self {
        Self {
            hem_type: HemType::Flat,
            width: Some(width),
            opening: None,
            radius: None,
            roll_angle: None,
        }
    }

    /// Alias for [`Self::flat`] (closed 180° hem folded tightly onto the sheet).
    #[inline]
    pub fn closed(width: f64) -> Self {
        Self::flat(width)
    }

    /// Construct an open 180° hem with positive `opening` gap.
    pub fn open(width: f64, opening: f64) -> Self {
        Self {
            hem_type: HemType::Open,
            width: Some(width),
            opening: Some(opening),
            radius: None,
            roll_angle: None,
        }
    }

    /// Construct a teardrop hem with optional curl `radius` and `opening`.
    pub fn teardrop(width: f64, radius: Option<f64>, opening: Option<f64>) -> Self {
        Self {
            hem_type: HemType::Teardrop,
            width: Some(width),
            opening,
            radius,
            roll_angle: None,
        }
    }

    /// Construct a rolled curl hem with optional `radius` and `roll_angle`.
    pub fn rolled(radius: Option<f64>, roll_angle: Option<f64>) -> Self {
        Self {
            hem_type: HemType::Rolled,
            width: None,
            opening: None,
            radius,
            roll_angle,
        }
    }

    /// Validate these options against `parameters` and solve the [`HemProfile`].
    pub fn validate(&self, parameters: &SheetMetalParameters) -> Result<HemProfile> {
        let profile_opening = match self.hem_type {
            HemType::Flat => {
                if self.width.is_none() {
                    return Err(B123dError::invalid_argument(
                        "width is required for HemType::Flat",
                    ));
                }
                if self.opening.is_some() || self.radius.is_some() || self.roll_angle.is_some() {
                    return Err(B123dError::invalid_argument(
                        "HemType::Flat only accepts width",
                    ));
                }
                0.0
            }
            HemType::Open => {
                if self.width.is_none() {
                    return Err(B123dError::invalid_argument(
                        "width is required for HemType::Open",
                    ));
                }
                let opening = self.opening.ok_or_else(|| {
                    B123dError::invalid_argument("a positive opening is required for HemType::Open")
                })?;
                if !opening.is_finite() || opening <= 0.0 {
                    return Err(B123dError::invalid_argument(
                        "a positive opening is required for HemType::Open",
                    ));
                }
                if self.radius.is_some() || self.roll_angle.is_some() {
                    return Err(B123dError::invalid_argument(
                        "HemType::Open only accepts width and opening",
                    ));
                }
                opening
            }
            HemType::Teardrop => {
                if self.width.is_none() {
                    return Err(B123dError::invalid_argument(
                        "width is required for HemType::Teardrop",
                    ));
                }
                if self.roll_angle.is_some() {
                    return Err(B123dError::invalid_argument(
                        "HemType::Teardrop doesn't accept roll_angle",
                    ));
                }
                self.opening.unwrap_or(0.0)
            }
            HemType::Rolled => {
                if self.width.is_some() || self.opening.is_some() {
                    return Err(B123dError::invalid_argument(
                        "HemType::Rolled only accepts radius and roll_angle",
                    ));
                }
                0.0
            }
        };

        let radius = resolved_bend_radius(parameters, self.radius)?;
        hem_parameters(
            self.hem_type,
            parameters.thickness,
            self.width,
            profile_opening,
            Some(radius),
            self.roll_angle,
        )
    }
}

/// Compute `(leg_length, bend_angle_deg, bend_radius)` for a hem profile.
///
/// Mirrors upstream `operations_sheet._hem_parameters`, using [`brentq_default`]
/// to solve the exact teardrop hem leg equation.
pub fn hem_parameters(
    hem_type: HemType,
    thickness: f64,
    width: Option<f64>,
    opening: f64,
    radius: Option<f64>,
    roll_angle: Option<f64>,
) -> Result<HemProfile> {
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err(B123dError::invalid_argument("thickness must be positive"));
    }

    match hem_type {
        HemType::Flat | HemType::Open => {
            if !opening.is_finite() || opening < 0.0 {
                return Err(B123dError::invalid_argument(
                    "opening must be finite and non-negative",
                ));
            }
            let width = width.ok_or_else(|| {
                B123dError::invalid_argument(format!("width is required for {hem_type:?}"))
            })?;
            let bend_radius = (0.5 * opening).max(MIN_BEND_RADIUS);
            if !width.is_finite() || width <= bend_radius + thickness {
                return Err(B123dError::invalid_argument(
                    "width must be greater than the bend width (bend radius + thickness)",
                ));
            }
            Ok(HemProfile {
                leg_length: width - (bend_radius + thickness),
                bend_angle_deg: 180.0,
                bend_radius,
            })
        }
        HemType::Rolled => {
            let r = radius.ok_or_else(|| {
                B123dError::invalid_argument("a positive radius is required for a rolled hem")
            })?;
            if !r.is_finite() || r <= 0.0 {
                return Err(B123dError::invalid_argument(
                    "a positive radius is required for a rolled hem",
                ));
            }
            let max_roll_angle = 270.0 + (r / (r + thickness)).asin() * RAD2DEG;
            match roll_angle {
                None => Ok(HemProfile {
                    leg_length: 0.0,
                    bend_angle_deg: max_roll_angle,
                    bend_radius: r,
                }),
                Some(angle) if !angle.is_finite() || angle <= 0.0 => Err(
                    B123dError::invalid_argument("roll_angle must be strictly positive"),
                ),
                Some(angle) if angle > max_roll_angle => {
                    Err(B123dError::invalid_argument(format!(
                        "roll_angle must not exceed physical maximum ({max_roll_angle:.4} deg)"
                    )))
                }
                Some(angle) => Ok(HemProfile {
                    leg_length: 0.0,
                    bend_angle_deg: angle,
                    bend_radius: r,
                }),
            }
        }
        HemType::Teardrop => {
            let r = radius.ok_or_else(|| {
                B123dError::invalid_argument("a positive radius is required for a teardrop hem")
            })?;
            if !r.is_finite() || r <= 0.0 {
                return Err(B123dError::invalid_argument(
                    "a positive radius is required for a teardrop hem",
                ));
            }
            if !opening.is_finite() || opening < 0.0 {
                return Err(B123dError::invalid_argument(
                    "opening must be finite and non-negative",
                ));
            }
            let width = width.ok_or_else(|| {
                B123dError::invalid_argument("width is required for a teardrop hem")
            })?;
            let bend_width = r + thickness;
            if width < 2.0 * bend_width {
                return Err(B123dError::invalid_argument(
                    "width must be greater or equal than twice the bend width (bend radius + thickness)",
                ));
            }
            if (width - 2.0 * bend_width).abs() <= 1e-12 {
                if opening >= r {
                    return Err(B123dError::invalid_argument(
                        "opening must be smaller than bend radius",
                    ));
                }
                return Ok(HemProfile {
                    leg_length: r - opening,
                    bend_angle_deg: 270.0,
                    bend_radius: r,
                });
            }

            let eq =
                |leg: f64| leg - width + bend_width + thickness * (2.0 * (r / leg).atan()).sin();
            let leg = brentq_default(eq, width - bend_width - thickness, width - bend_width)
                .map_err(|_| {
                    B123dError::invalid_argument("Teardrop hem has unexpected incorrect geometry")
                })?;

            if opening == 0.0 {
                let theta = (r / leg).atan();
                return Ok(HemProfile {
                    leg_length: leg,
                    bend_angle_deg: 180.0 + 2.0 * theta * RAD2DEG,
                    bend_radius: r,
                });
            }
            if (opening - 2.0 * r).abs() <= 1e-12 {
                return hem_parameters(
                    HemType::Open,
                    thickness,
                    Some(width - bend_width),
                    opening,
                    None,
                    None,
                );
            }
            let disc = leg * leg - 2.0 * r * opening + opening * opening;
            if disc < 0.0 {
                return Err(B123dError::invalid_argument(
                    "Teardrop hem opening exceeds geometric limit",
                ));
            }
            let theta = ((leg - disc.sqrt()) / opening).atan();
            let sin2 = (2.0 * theta).sin();
            if sin2.abs() <= 1e-12 {
                return Err(B123dError::invalid_argument(
                    "Teardrop hem produces degenerate angle",
                ));
            }
            let leg_length = opening * ((2.0 * theta).cos() - 1.0) / sin2 + leg;
            Ok(HemProfile {
                leg_length,
                bend_angle_deg: 180.0 + 2.0 * theta * RAD2DEG,
                bend_radius: r,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Public hem operations
// ---------------------------------------------------------------------------

/// Create a flat/closed, open, teardrop, or rolled surface hem on free sheet
/// `edges` inside an active [`SheetOpContext`].
pub fn hem(ctx: &mut SheetOpContext<'_>, edges: &[Edge], options: HemOptions) -> Result<Shell> {
    if edges.is_empty() {
        return Err(B123dError::invalid_argument(
            "hem requires at least one edge",
        ));
    }
    let edge_refs: Vec<&Shape> = edges.iter().map(ShapeInput::as_shape).collect();
    ctx.validate_shapes_in_sheet(&edge_refs, "the selected edges")?;

    let profile = options.validate(ctx.parameters())?;
    let (additions, _) = flange_faces(
        ctx.target_shell(),
        edges,
        profile.bend_radius,
        profile.bend_angle_deg,
        profile.leg_length,
        ctx.parameters(),
        (0.0, 0.0),
        BendPosition::BendOutside,
    )?;
    ctx.apply_faces(additions, &[])
}

/// Builder-mode wrapper for [`hem`] targeting an active [`BuildSheet`].
pub fn hem_in(builder: &mut BuildSheet, edges: &[Edge], options: HemOptions) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_builder(builder)?;
    hem(&mut ctx, edges, options)
}

/// Algebra-mode wrapper for [`hem`], resolving the owning shell from `edges`.
pub fn hem_algebra(
    edges: &[Edge],
    options: HemOptions,
    parameters: SheetMetalParameters,
) -> Result<Shell> {
    let mut ctx = SheetOpContext::from_edges_algebra(edges, parameters)?;
    hem(&mut ctx, edges, options)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::{GeomType, SheetSurface};
    use b123d_core::geometry::Plane;
    use b123d_topology::sheet_utils::{edge_midpoint, face_geom_type};
    use b123d_topology::Face;

    use crate::ops::sheet::core::sew_sheet_faces;

    fn test_params() -> SheetMetalParameters {
        SheetMetalParameters::new(1.0, Some(2.0), 0.5, SheetSurface::Inside).unwrap()
    }

    fn blank_with_edge() -> (Shell, Edge) {
        let base = Face::make_rect(20.0, 10.0, &Plane::xy()).unwrap();
        let shell = sew_sheet_faces(&[base]).unwrap();
        let edge = shell
            .edges()
            .unwrap()
            .into_iter()
            .find(|e| {
                e.geom_type().ok() == Some(GeomType::Line)
                    && (edge_midpoint(e).unwrap().x - 10.0).abs() < 1e-4
            })
            .expect("expected +X edge");
        (shell, edge)
    }

    #[test]
    fn hem_parameter_formulas_all_types() {
        let params = test_params();

        // Flat / closed hem uses MIN_BEND_RADIUS
        let flat = HemOptions::closed(8.0).validate(&params).unwrap();
        assert_eq!(flat.bend_angle_deg, 180.0);
        assert_eq!(flat.bend_radius, MIN_BEND_RADIUS);
        assert!((flat.leg_length - (8.0 - (MIN_BEND_RADIUS + 1.0))).abs() < 1e-12);

        // Open hem uses opening / 2
        let open = HemOptions::open(10.0, 4.0).validate(&params).unwrap();
        assert_eq!(open.bend_angle_deg, 180.0);
        assert!((open.bend_radius - 2.0).abs() < 1e-12);
        assert!((open.leg_length - 7.0).abs() < 1e-12);

        // Teardrop hem solves exact nonlinear leg length
        let td = HemOptions::teardrop(10.0, Some(2.0), Some(0.0))
            .validate(&params)
            .unwrap();
        assert!(td.bend_angle_deg > 180.0 && td.bend_angle_deg < 270.0);
        assert!(td.leg_length > 6.0 && td.leg_length < 7.0);

        // Rolled hem has zero flat leg and defaults to max physical curl
        let rolled = HemOptions::rolled(Some(2.0), None)
            .validate(&params)
            .unwrap();
        assert_eq!(rolled.leg_length, 0.0);
        assert!(rolled.bend_angle_deg > 270.0);

        // Validation rejections
        assert!(HemOptions::open(10.0, 0.0).validate(&params).is_err());
        assert!(HemOptions::rolled(Some(2.0), Some(360.0))
            .validate(&params)
            .is_err());
        assert!(HemOptions::teardrop(4.0, Some(2.0), None)
            .validate(&params)
            .is_err());
    }

    #[test]
    fn open_teardrop_and_rolled_hems_build_valid_shells() {
        let params = test_params();

        // Open hem -> base + bend + leg = 3 faces
        let (shell1, e1) = blank_with_edge();
        let mut ctx1 = SheetOpContext::from_shell(shell1, params).unwrap();
        let open_shell = hem(&mut ctx1, &[e1], HemOptions::open(10.0, 4.0)).unwrap();
        assert_eq!(open_shell.faces().unwrap().len(), 3);

        // Teardrop hem -> base + bend + leg = 3 faces
        let (shell2, e2) = blank_with_edge();
        let mut ctx2 = SheetOpContext::from_shell(shell2, params).unwrap();
        let td_shell = hem(
            &mut ctx2,
            &[e2],
            HemOptions::teardrop(10.0, Some(2.0), None),
        )
        .unwrap();
        assert_eq!(td_shell.faces().unwrap().len(), 3);

        // Rolled hem -> base + bend = 2 faces (no straight leg)
        let (shell3, e3) = blank_with_edge();
        let mut ctx3 = SheetOpContext::from_shell(shell3, params).unwrap();
        let rolled_shell =
            hem(&mut ctx3, &[e3], HemOptions::rolled(Some(2.0), Some(220.0))).unwrap();
        assert_eq!(rolled_shell.faces().unwrap().len(), 2);
        let cyls = rolled_shell
            .faces()
            .unwrap()
            .iter()
            .filter(|f| face_geom_type(f).ok() == Some(GeomType::Cylinder))
            .count();
        assert_eq!(cyls, 1);
    }
}
