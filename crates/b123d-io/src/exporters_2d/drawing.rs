//! Hidden-line removal (HLR) 2D projection wrapper backed by OCCT `HLRBRep_Algo`.
//!
//! Mirrors upstream `build123d.exporters.Drawing`.

use b123d_core::constants::TOLERANCE;
use b123d_core::geometry::{BoundBox, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{hlr_extrema, topo_ds};
use b123d_topology::{Compound, Shape};

/// Camera and visibility options for [`Drawing::with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawingOptions {
    /// Target point on the projection plane (`None` uses the shape center).
    pub look_at: Option<Vector>,
    /// Direction from which the viewer looks toward `look_at`
    /// (defaults to `(1.0, -1.0, 1.0)`).
    pub look_from: Vector,
    /// Approximate up vector defining the horizontal projection axis
    /// (defaults to `(0.0, 0.0, 1.0)`).
    pub look_up: Vector,
    /// Include occluded hidden edges in [`Drawing::hidden_lines`]
    /// (defaults to `true`).
    pub with_hidden: bool,
    /// Optional perspective focal length (`None` or `<= 0.0` uses orthographic
    /// projection).
    pub focus: Option<f64>,
    /// Number of isoparametric curves to extract (`nbIso`, defaults to `0`).
    pub nb_iso: i32,
}

impl Default for DrawingOptions {
    fn default() -> Self {
        Self {
            look_at: None,
            look_from: Vector::new(1.0, -1.0, 1.0),
            look_up: Vector::new(0.0, 0.0, 1.0),
            with_hidden: true,
            focus: None,
            nb_iso: 0,
        }
    }
}

impl DrawingOptions {
    /// Override the projection target point.
    #[inline]
    pub fn with_look_at(mut self, look_at: impl VectorLike) -> Self {
        self.look_at = Some(look_at.to_vector());
        self
    }

    /// Override the viewing direction.
    #[inline]
    pub fn with_look_from(mut self, look_from: impl VectorLike) -> Self {
        self.look_from = look_from.to_vector();
        self
    }

    /// Override the view up direction.
    #[inline]
    pub fn with_look_up(mut self, look_up: impl VectorLike) -> Self {
        self.look_up = look_up.to_vector();
        self
    }

    /// Toggle extraction of occluded hidden lines.
    #[inline]
    pub fn with_hidden(mut self, with_hidden: bool) -> Self {
        self.with_hidden = with_hidden;
        self
    }

    /// Enable perspective projection with focal distance `focus`.
    #[inline]
    pub fn with_focus(mut self, focus: f64) -> Self {
        self.focus = Some(focus);
        self
    }

    /// Set the number of isoparametric curves (`nbIso`).
    #[inline]
    pub fn with_nb_iso(mut self, nb_iso: i32) -> Self {
        self.nb_iso = nb_iso;
        self
    }
}

/// 2D hidden-line-removal projection of a 3D [`Shape`].
///
/// Mirrors upstream `build123d.exporters.Drawing`: sharp, smooth (`Rg1Line`),
/// and silhouette outline visible edges are packed into [`Self::visible_lines`],
/// and (when `with_hidden` is enabled) sharp and silhouette outline hidden edges
/// are packed into [`Self::hidden_lines`].
#[derive(Debug, Clone)]
pub struct Drawing {
    /// Projected visible edge compound (`VCompound`, `Rg1LineVCompound`,
    /// `OutLineVCompound`).
    pub visible_lines: Compound,
    /// Projected hidden edge compound (`HCompound`, `OutLineHCompound`).
    pub hidden_lines: Compound,
}

impl Drawing {
    /// Project `shape` using the default isometric camera options.
    pub fn new(shape: &Shape) -> Result<Self> {
        Self::with_options(shape, DrawingOptions::default())
    }

    /// Project `shape` using explicit [`DrawingOptions`].
    pub fn with_options(shape: &Shape, options: DrawingOptions) -> Result<Self> {
        if shape.is_null() {
            return Err(B123dError::NullShape);
        }
        if shape.is_empty() {
            return Ok(Self {
                visible_lines: Compound::try_from(Shape::empty_compound())?,
                hidden_lines: Compound::try_from(Shape::empty_compound())?,
            });
        }

        let origin = match options.look_at {
            Some(pt) => pt,
            None => shape.bounding_box()?.center(),
        };

        let projection_dir = options
            .look_from
            .try_normalized()
            .map_err(|_| B123dError::invalid_argument("Drawing look_from must be non-zero"))?;
        let up_dir = options
            .look_up
            .try_normalized()
            .map_err(|_| B123dError::invalid_argument("Drawing look_up must be non-zero"))?;
        let projection_x = up_dir.cross(projection_dir).try_normalized().map_err(|_| {
            B123dError::invalid_argument("Drawing look_up and look_from must not be parallel")
        })?;

        let focus = options.focus.unwrap_or(0.0);
        if !focus.is_finite() {
            return Err(B123dError::invalid_argument(format!(
                "Drawing focus must be finite, got {focus}"
            )));
        }

        let camera = hlr_extrema::ffi::HlrCamera {
            origin: origin.to_array(),
            dir: projection_dir.to_array(),
            x_dir: projection_x.to_array(),
            focus,
            nb_iso: options.nb_iso.max(0),
            build_3d_curves: true,
            curve_3d_tol: TOLERANCE,
        };

        let raw =
            hlr_extrema::ffi::hlr_project(shape.as_occt(), &camera).map_err(B123dError::occt)?;
        let result = hlr_extrema::HlrResult::from_raw(raw);

        let visible_lines = pack_non_null_compound(&[
            &result.visible_sharp,
            &result.visible_smooth,
            &result.visible_outline,
        ])?;

        let hidden_lines = if options.with_hidden {
            pack_non_null_compound(&[&result.hidden_sharp, &result.hidden_outline])?
        } else {
            Compound::try_from(Shape::empty_compound())?
        };

        Ok(Self {
            visible_lines,
            hidden_lines,
        })
    }

    /// Combined 2D bounding box spanning visible and hidden lines.
    pub fn bounding_box(&self) -> Result<BoundBox> {
        let mut bb = BoundBox::empty();
        if !self.visible_lines.is_empty() {
            let vbb = self.visible_lines.as_ref().bounding_box()?;
            bb = if bb.is_void { vbb } else { bb.add_bbox(&vbb) };
        }
        if !self.hidden_lines.is_empty() {
            let hbb = self.hidden_lines.as_ref().bounding_box()?;
            bb = if bb.is_void { hbb } else { bb.add_bbox(&hbb) };
        }
        Ok(bb)
    }

    /// Merge visible and hidden lines into a single [`Compound`].
    pub fn all_lines(&self) -> Result<Compound> {
        let mut comp = topo_ds::shape_make_compound();
        for layer in [&self.visible_lines, &self.hidden_lines] {
            if !layer.is_empty() {
                let pinned = comp.as_mut().ok_or(B123dError::NullShape)?;
                topo_ds::compound_add(pinned, layer.as_occt()).map_err(B123dError::occt)?;
            }
        }
        Compound::try_from(Shape::from_raw(comp))
    }

    /// Named layer view over this drawing (`("visible", ...)` and
    /// `("hidden", ...)`), omitting empty layers.
    pub fn layers(&self) -> Vec<(&'static str, &Compound)> {
        let mut out = Vec::with_capacity(2);
        if !self.visible_lines.is_empty() {
            out.push(("visible", &self.visible_lines));
        }
        if !self.hidden_lines.is_empty() {
            out.push(("hidden", &self.hidden_lines));
        }
        out
    }

    /// Returns `true` if neither visible nor hidden edges were produced.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.visible_lines.is_empty() && self.hidden_lines.is_empty()
    }
}

fn pack_non_null_compound(
    parts: &[&b123d_occt_sys::cxx::UniquePtr<b123d_occt_sys::common::ffi::OcctShape>],
) -> Result<Compound> {
    let mut comp = topo_ds::shape_make_compound();
    for part in parts {
        if !part.is_null() {
            let shape_ref = part.as_ref().ok_or(B123dError::NullShape)?;
            let pinned = comp.as_mut().ok_or(B123dError::NullShape)?;
            topo_ds::compound_add(pinned, shape_ref).map_err(B123dError::occt)?;
        }
    }
    Compound::try_from(Shape::from_raw(comp))
}
