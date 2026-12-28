//! Glyph outline extraction via [`owned_ttf_parser::OutlineBuilder`] and conversion
//! into OpenCASCADE `TopoDS_Wire`, `TopoDS_Face`, and `TopoDS_Compound` shapes.

use b123d_core::enums::{Align, Align2D};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::ffi::{brep_fuse_many, BoolOpOptions};
use b123d_occt_sys::brep_algo::AlgoResult;
use b123d_occt_sys::brep_builder::ffi::{
    make_edge_circle, make_edge_from_curve, make_edge_two_pts, make_face_from_wire,
    make_face_with_holes, make_wire_from_edges, shape_is_valid, transform_shape,
};
use b123d_occt_sys::common::ffi::{shape_is_null, shape_new_null};
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset::ffi::{make_offset_2d_wire, shape_fix_face};
use b123d_occt_sys::fillet_offset::join_type;
use b123d_occt_sys::geom::ffi::{
    edge_curve_bounds, edge_geom_curve, edge_length, face_geom_surface, geom_curve_d1,
    geom_curve_param_at_length, geom_curve_value, geom_surface_normal,
};
use b123d_occt_sys::shape_clean_gordon::ffi::make_bspline_curve;
use b123d_occt_sys::topo_ds::ffi::{
    compound_add, compound_get_child, compound_nb_children, shape_bounding_box, shape_explore,
    shape_make_compound, shape_orientation, shape_reversed, shape_type,
};
use b123d_occt_sys::OcctShape;
use owned_ttf_parser::{Face, GlyphId, OutlineBuilder};

use crate::font_manager::ResolvedFont;
use crate::shaper::{shape_text, TextLayout, TextOptions};

/// Minimum 3D segment chord above OCCT `Precision::Confusion()` (`1e-7`).
const OCCT_CONFUSION: f64 = 2.5e-7;

/// Standard FreeType / OCCT synthetic oblique slant angle (`12°`).
const SYNTHETIC_ITALIC_ANGLE_DEG: f64 = 12.0;

const TOPABS_COMPOUND: i32 = 0;
const TOPABS_FACE: i32 = 4;
const TOPABS_WIRE: i32 = 5;
const TOPABS_EDGE: i32 = 6;
const TOPABS_SHAPE: i32 = 8;

/// A single 2D parametric curve segment in a glyph contour (`z = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ContourSegment {
    /// Straight line segment from `p0` to `p1`.
    Line { p0: [f64; 2], p1: [f64; 2] },
    /// Quadratic Bezier curve with control points `(p0, p1, p2)`.
    Quad {
        p0: [f64; 2],
        p1: [f64; 2],
        p2: [f64; 2],
    },
    /// Cubic Bezier curve with control points `(p0, p1, p2, p3)`.
    Cubic {
        p0: [f64; 2],
        p1: [f64; 2],
        p2: [f64; 2],
        p3: [f64; 2],
    },
}

impl ContourSegment {
    /// Start point of the segment.
    #[inline]
    pub const fn start(&self) -> [f64; 2] {
        match *self {
            Self::Line { p0, .. } | Self::Quad { p0, .. } | Self::Cubic { p0, .. } => p0,
        }
    }

    /// End point of the segment.
    #[inline]
    pub const fn end(&self) -> [f64; 2] {
        match *self {
            Self::Line { p1, .. } => p1,
            Self::Quad { p2, .. } => p2,
            Self::Cubic { p3, .. } => p3,
        }
    }

    fn set_end(&mut self, pt: [f64; 2]) {
        match self {
            Self::Line { p1, .. } => *p1 = pt,
            Self::Quad { p2, .. } => *p2 = pt,
            Self::Cubic { p3, .. } => *p3 = pt,
        }
    }

    /// Evaluates the segment at parameter `t` in `[0.0, 1.0]`.
    #[inline]
    pub fn eval(&self, t: f64) -> [f64; 2] {
        let u = 1.0 - t;
        match *self {
            Self::Line { p0, p1 } => [u * p0[0] + t * p1[0], u * p0[1] + t * p1[1]],
            Self::Quad { p0, p1, p2 } => [
                u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
                u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
            ],
            Self::Cubic { p0, p1, p2, p3 } => {
                let u2 = u * u;
                let t2 = t * t;
                [
                    u2 * u * p0[0] + 3.0 * u2 * t * p1[0] + 3.0 * u * t2 * p2[0] + t2 * t * p3[0],
                    u2 * u * p0[1] + 3.0 * u2 * t * p1[1] + 3.0 * u * t2 * p2[1] + t2 * t * p3[1],
                ]
            }
        }
    }

    /// Returns a reversed copy of this segment.
    #[inline]
    pub const fn reversed(self) -> Self {
        match self {
            Self::Line { p0, p1 } => Self::Line { p0: p1, p1: p0 },
            Self::Quad { p0, p1, p2 } => Self::Quad { p0: p2, p1, p2: p0 },
            Self::Cubic { p0, p1, p2, p3 } => Self::Cubic {
                p0: p3,
                p1: p2,
                p2: p1,
                p3: p0,
            },
        }
    }
}

/// An open or closed 2D glyph contour extracted from a font face.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphContour {
    /// Ordered head-to-tail curve segments forming this contour.
    pub segments: Vec<ContourSegment>,
    /// `true` for closed outline loops; `false` for open single-stroke engraving paths.
    pub closed: bool,
}

impl GlyphContour {
    /// Samples this contour into a dense 2D polyline (`steps_per_curve` subdivisions for Beziers).
    pub fn sample_polygon(&self, steps_per_curve: usize) -> Vec<[f64; 2]> {
        let steps = steps_per_curve.max(4);
        let mut pts = Vec::with_capacity(self.segments.len() * steps + 1);
        for seg in &self.segments {
            match seg {
                ContourSegment::Line { p0, .. } => pts.push(*p0),
                ContourSegment::Quad { .. } | ContourSegment::Cubic { .. } => {
                    for k in 0..steps {
                        pts.push(seg.eval(k as f64 / steps as f64));
                    }
                }
            }
        }
        if !self.closed {
            if let Some(last) = self.segments.last() {
                pts.push(last.end());
            }
        }
        pts
    }

    /// Signed 2D area (`> 0` for counter-clockwise winding in XY, `< 0` for clockwise).
    pub fn signed_area(&self) -> f64 {
        if !self.closed || self.segments.is_empty() {
            return 0.0;
        }
        let poly = self.sample_polygon(12);
        if poly.len() < 3 {
            return 0.0;
        }
        let mut sum = 0.0;
        for i in 0..poly.len() {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            sum += a[0] * b[1] - b[0] * a[1];
        }
        0.5 * sum
    }

    /// Returns a reversed copy of this contour with opposite winding direction.
    pub fn reversed(&self) -> Self {
        let segments = self
            .segments
            .iter()
            .rev()
            .copied()
            .map(ContourSegment::reversed)
            .collect();
        Self {
            segments,
            closed: self.closed,
        }
    }
}

#[inline]
fn dist2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// Returns `true` if `pt` lies strictly on the line segment `a..=b` within `tol`.
fn is_collinear_on_segment(a: [f64; 2], b: [f64; 2], pt: [f64; 2], tol: f64) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len <= OCCT_CONFUSION {
        return dist2d(a, pt) <= tol;
    }
    let px = pt[0] - a[0];
    let py = pt[1] - a[1];
    let cross_dist = (dx * py - dy * px).abs() / len;
    if cross_dist > tol {
        return false;
    }
    let dot = (dx * px + dy * py) / (len * len);
    (-0.01..=1.01).contains(&dot)
}

struct GlyphOutlineCollector {
    offset: [f64; 2],
    scale: f64,
    italic_shear: f64,
    is_single_stroke: bool,
    single_stroke_close_tol: f64,
    start: [f64; 2],
    current: [f64; 2],
    in_contour: bool,
    active_segments: Vec<ContourSegment>,
    contours: Vec<GlyphContour>,
}

impl GlyphOutlineCollector {
    fn new(offset: [f64; 2], scale: f64, synthetic_italic: bool, is_single_stroke: bool) -> Self {
        let italic_shear = if synthetic_italic {
            SYNTHETIC_ITALIC_ANGLE_DEG.to_radians().tan()
        } else {
            0.0
        };
        Self {
            offset,
            scale,
            italic_shear,
            is_single_stroke,
            // Closed loops in `ReliefSingleLineClean` end right on `start` (`<= 3 * 16` font units
            // in raw UFO, written exact in CFF). Allow 2 font design units tolerance.
            single_stroke_close_tol: (2.0 * scale).max(OCCT_CONFUSION * 4.0),
            start: [0.0, 0.0],
            current: [0.0, 0.0],
            in_contour: false,
            active_segments: Vec::new(),
            contours: Vec::new(),
        }
    }

    #[inline]
    fn map_pt(&self, fx: f32, fy: f32) -> [f64; 2] {
        let x = f64::from(fx);
        let y = f64::from(fy);
        [
            self.offset[0] + (x + self.italic_shear * y) * self.scale,
            self.offset[1] + y * self.scale,
        ]
    }

    fn flush_open_if_any(&mut self) {
        if self.in_contour && !self.active_segments.is_empty() {
            let segs = std::mem::take(&mut self.active_segments);
            self.contours.push(GlyphContour {
                segments: segs,
                closed: false,
            });
        } else {
            self.active_segments.clear();
        }
        self.in_contour = false;
    }
}

impl OutlineBuilder for GlyphOutlineCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.flush_open_if_any();
        let pt = self.map_pt(x, y);
        self.start = pt;
        self.current = pt;
        self.in_contour = true;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        if !self.in_contour {
            self.move_to(x, y);
            return;
        }
        let p1 = self.map_pt(x, y);
        if dist2d(self.current, p1) > OCCT_CONFUSION {
            self.active_segments.push(ContourSegment::Line {
                p0: self.current,
                p1,
            });
            self.current = p1;
        }
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        if !self.in_contour {
            self.move_to(x, y);
            return;
        }
        let p0 = self.current;
        let p1 = self.map_pt(x1, y1);
        let p2 = self.map_pt(x, y);
        let chord = dist2d(p0, p2);
        if chord <= OCCT_CONFUSION && dist2d(p0, p1) <= OCCT_CONFUSION {
            return;
        }
        if chord > OCCT_CONFUSION && is_collinear_on_segment(p0, p2, p1, 1e-8 * chord.max(1.0)) {
            self.active_segments
                .push(ContourSegment::Line { p0, p1: p2 });
        } else {
            self.active_segments
                .push(ContourSegment::Quad { p0, p1, p2 });
        }
        self.current = p2;
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        if !self.in_contour {
            self.move_to(x, y);
            return;
        }
        let p0 = self.current;
        let p1 = self.map_pt(x1, y1);
        let p2 = self.map_pt(x2, y2);
        let p3 = self.map_pt(x, y);
        let chord = dist2d(p0, p3);
        if chord <= OCCT_CONFUSION
            && dist2d(p0, p1) <= OCCT_CONFUSION
            && dist2d(p0, p2) <= OCCT_CONFUSION
        {
            return;
        }
        let lin_tol = 1e-8 * chord.max(1.0);
        if chord > OCCT_CONFUSION
            && is_collinear_on_segment(p0, p3, p1, lin_tol)
            && is_collinear_on_segment(p0, p3, p2, lin_tol)
        {
            self.active_segments
                .push(ContourSegment::Line { p0, p1: p3 });
        } else {
            self.active_segments
                .push(ContourSegment::Cubic { p0, p1, p2, p3 });
        }
        self.current = p3;
    }

    fn close(&mut self) {
        if !self.in_contour {
            return;
        }
        self.in_contour = false;
        if self.active_segments.is_empty() {
            return;
        }

        let gap = dist2d(self.current, self.start);
        if self.is_single_stroke {
            // In CFF single-stroke fonts (`ReliefSingleLineClean`), every subpath triggers
            // `close()`. Loops already end on `self.start`; open strokes do not and must
            // NOT receive an implied return line back to `self.start`.
            let is_loop = gap <= self.single_stroke_close_tol;
            if is_loop {
                if let Some(last) = self.active_segments.last_mut() {
                    last.set_end(self.start);
                }
            }
            let segs = std::mem::take(&mut self.active_segments);
            self.contours.push(GlyphContour {
                segments: segs,
                closed: is_loop,
            });
        } else {
            if gap > OCCT_CONFUSION {
                self.active_segments.push(ContourSegment::Line {
                    p0: self.current,
                    p1: self.start,
                });
            } else if let Some(last) = self.active_segments.last_mut() {
                last.set_end(self.start);
            }
            let segs = std::mem::take(&mut self.active_segments);
            self.contours.push(GlyphContour {
                segments: segs,
                closed: true,
            });
        }
    }
}

/// Extracts scaled 2D [`GlyphContour`]s for a single `glyph_id` in `font` at `font_size`
/// placed at model-space `offset = [x, y]`.
pub fn extract_glyph_contours(
    font: &ResolvedFont,
    glyph_id: u16,
    font_size: f64,
    offset: [f64; 2],
) -> Result<Vec<GlyphContour>> {
    if !font_size.is_finite() || font_size <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "font_size ({font_size}) must be finite and > 0"
        )));
    }
    let mut face = Face::parse(&font.data, font.face_index)
        .map_err(|e| B123dError::invalid_argument(format!("failed to parse font face: {e}")))?;

    if !font.variations.is_empty() {
        for &(axis, val) in &font.variations {
            let _ = face.set_variation(axis, val);
        }
    }

    let upem = face.units_per_em().max(1);
    let scale = font_size / f64::from(upem);

    let mut collector =
        GlyphOutlineCollector::new(offset, scale, font.synthetic_italic, font.is_single_stroke);
    let _ = face.outline_glyph(GlyphId(glyph_id), &mut collector);
    collector.flush_open_if_any();
    Ok(collector.contours)
}

/// Extracts per-glyph contour lists for every glyph in a [`TextLayout`].
pub fn extract_layout_contours(layout: &TextLayout) -> Result<Vec<Vec<GlyphContour>>> {
    let mut face = Face::parse(&layout.font.data, layout.font.face_index)
        .map_err(|e| B123dError::invalid_argument(format!("failed to parse font face: {e}")))?;
    if !layout.font.variations.is_empty() {
        for &(axis, val) in &layout.font.variations {
            let _ = face.set_variation(axis, val);
        }
    }

    let mut all = Vec::with_capacity(layout.glyph_count());
    for glyph in layout.all_glyphs() {
        let mut collector = GlyphOutlineCollector::new(
            [glyph.x, glyph.y],
            layout.scale,
            layout.font.synthetic_italic,
            layout.font.is_single_stroke,
        );
        let _ = face.outline_glyph(GlyphId(glyph.glyph_id), &mut collector);
        collector.flush_open_if_any();
        if !collector.contours.is_empty() {
            all.push(collector.contours);
        }
    }
    Ok(all)
}

// ---------------------------------------------------------------------------
// OCCT BRep Edge / Wire / Face / Compound Construction
// ---------------------------------------------------------------------------

fn segment_to_occt_edge(seg: &ContourSegment) -> Result<UniquePtr<OcctShape>> {
    match *seg {
        ContourSegment::Line { p0, p1 } => {
            make_edge_two_pts(&[p0[0], p0[1], 0.0], &[p1[0], p1[1], 0.0]).map_err(B123dError::occt)
        }
        ContourSegment::Quad { p0, p1, p2 } => {
            // If `p1` coincides with an endpoint, elevate quadratic Bezier to cubic so handle
            // positions stay well-conditioned, or construct exact degree-2 clamped BSpline.
            if dist2d(p0, p1) <= OCCT_CONFUSION || dist2d(p1, p2) <= OCCT_CONFUSION {
                if dist2d(p0, p2) <= OCCT_CONFUSION {
                    return Err(B123dError::invalid_geometry(
                        "degenerate zero-length quadratic Bezier segment",
                    ));
                }
                return make_edge_two_pts(&[p0[0], p0[1], 0.0], &[p2[0], p2[1], 0.0])
                    .map_err(B123dError::occt);
            }
            let poles = [
                p0[0], p0[1], 0.0, //
                p1[0], p1[1], 0.0, //
                p2[0], p2[1], 0.0,
            ];
            let knots = [0.0, 1.0];
            let mults = [3, 3];
            let curve = make_bspline_curve(2, &poles, &[], &knots, &mults, false)
                .map_err(B123dError::occt)?;
            make_edge_from_curve(&curve, 0.0, 1.0).map_err(B123dError::occt)
        }
        ContourSegment::Cubic { p0, p1, p2, p3 } => {
            // Nudge any coincident inner control handle slightly along the chord toward the
            // interior so OCCT never sees a zero endpoint derivative on a curved cubic Bezier.
            let adj_p1 = if dist2d(p0, p1) <= OCCT_CONFUSION {
                let target = if dist2d(p0, p2) > OCCT_CONFUSION {
                    p2
                } else {
                    p3
                };
                [
                    p0[0] + 0.05 * (target[0] - p0[0]),
                    p0[1] + 0.05 * (target[1] - p0[1]),
                ]
            } else {
                p1
            };
            let adj_p2 = if dist2d(p2, p3) <= OCCT_CONFUSION {
                let target = if dist2d(p1, p3) > OCCT_CONFUSION {
                    p1
                } else {
                    p0
                };
                [
                    p3[0] + 0.05 * (target[0] - p3[0]),
                    p3[1] + 0.05 * (target[1] - p3[1]),
                ]
            } else {
                p2
            };

            let poles = [
                p0[0], p0[1], 0.0, //
                adj_p1[0], adj_p1[1], 0.0, //
                adj_p2[0], adj_p2[1], 0.0, //
                p3[0], p3[1], 0.0,
            ];
            let knots = [0.0, 1.0];
            let mults = [4, 4];
            let curve = make_bspline_curve(3, &poles, &[], &knots, &mults, false)
                .map_err(B123dError::occt)?;
            make_edge_from_curve(&curve, 0.0, 1.0).map_err(B123dError::occt)
        }
    }
}

/// Converts a single [`GlyphContour`] into an OCCT `TopoDS_Wire`.
pub fn contour_to_wire(contour: &GlyphContour) -> Result<UniquePtr<OcctShape>> {
    if contour.segments.is_empty() {
        return Err(B123dError::invalid_geometry("empty glyph contour"));
    }
    let mut edges_comp = shape_make_compound();
    let mut added = 0usize;
    for seg in &contour.segments {
        if dist2d(seg.start(), seg.end()) <= OCCT_CONFUSION
            && matches!(seg, ContourSegment::Line { .. })
        {
            continue;
        }
        let edge = segment_to_occt_edge(seg)?;
        if let Some(pin) = edges_comp.as_mut() {
            compound_add(pin, &edge).map_err(B123dError::occt)?;
            added += 1;
        }
    }
    if added == 0 {
        return Err(B123dError::invalid_geometry(
            "contour contained no non-degenerate edges",
        ));
    }
    make_wire_from_edges(&edges_comp).map_err(B123dError::occt)
}

fn point_in_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let intersects = ((pi[1] > pt[1]) != (pj[1] > pt[1]))
            && (pt[0] < (pj[0] - pi[0]) * (pt[1] - pi[1]) / (pj[1] - pi[1]) + pi[0]);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn poly_aabb(poly: &[[f64; 2]]) -> [f64; 4] {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for &p in poly {
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1]);
    }
    b
}

fn aabb_contains(outer: [f64; 4], inner: [f64; 4]) -> bool {
    let eps = 1e-6;
    outer[0] - eps <= inner[0]
        && outer[1] - eps <= inner[1]
        && outer[2] + eps >= inner[2]
        && outer[3] + eps >= inner[3]
}

fn ensure_face_positive_z(face: UniquePtr<OcctShape>) -> Result<UniquePtr<OcctShape>> {
    let fixed = if !shape_is_valid(&face) {
        shape_fix_face(&face, 1e-6, true, false).map_err(B123dError::occt)?
    } else {
        face
    };
    let surf = face_geom_surface(&fixed).map_err(B123dError::occt)?;
    let normal = geom_surface_normal(&surf, 0.0, 0.0).map_err(B123dError::occt)?;
    let orient = shape_orientation(&fixed);
    let eff_z = if orient == 1 { -normal[2] } else { normal[2] };
    if eff_z < 0.0 {
        Ok(shape_reversed(&fixed))
    } else {
        Ok(fixed)
    }
}

/// Classifies closed contours of a glyph into `(outer_contour, hole_contours)` groups via
/// 2D containment-tree depth and builds planar `+Z`-normal OCCT `TopoDS_Face`s.
pub fn contours_to_faces(contours: &[GlyphContour]) -> Result<Vec<UniquePtr<OcctShape>>> {
    struct ContourMeta<'a> {
        contour: &'a GlyphContour,
        poly: Vec<[f64; 2]>,
        signed_area: f64,
        abs_area: f64,
        aabb: [f64; 4],
    }

    let metas: Vec<ContourMeta<'_>> = contours
        .iter()
        .filter(|c| c.closed && !c.segments.is_empty())
        .filter_map(|c| {
            let sa = c.signed_area();
            if sa.abs() <= 1e-12 {
                return None;
            }
            let poly = c.sample_polygon(12);
            if poly.len() < 3 {
                return None;
            }
            let aabb = poly_aabb(&poly);
            Some(ContourMeta {
                contour: c,
                poly,
                signed_area: sa,
                abs_area: sa.abs(),
                aabb,
            })
        })
        .collect();

    if metas.is_empty() {
        return Ok(Vec::new());
    }

    let n = metas.len();
    // `contains[j][i] == true` iff contour `j` geometrically encloses contour `i`.
    let mut contains = vec![vec![false; n]; n];
    for i in 0..n {
        let len_i = metas[i].poly.len();
        let probes = [
            metas[i].poly[0],
            metas[i].poly[len_i / 3],
            metas[i].poly[(2 * len_i) / 3],
        ];
        for j in 0..n {
            if i == j || metas[j].abs_area <= metas[i].abs_area {
                continue;
            }
            if !aabb_contains(metas[j].aabb, metas[i].aabb) {
                continue;
            }
            let votes = probes
                .iter()
                .filter(|&&pt| point_in_polygon(pt, &metas[j].poly))
                .count();
            if votes >= 2 {
                contains[j][i] = true;
            }
        }
    }

    let depths: Vec<usize> = (0..n)
        .map(|i| (0..n).filter(|&j| contains[j][i]).count())
        .collect();

    // Group odd-depth hole contours under their immediate even-depth parent (`depth - 1`).
    let mut holes_for_outer: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        if !depths[i].is_multiple_of(2) {
            let target_depth = depths[i] - 1;
            if let Some(parent) = (0..n)
                .filter(|&p| contains[p][i] && depths[p] == target_depth)
                .min_by(|&a, &b| metas[a].abs_area.total_cmp(&metas[b].abs_area))
            {
                holes_for_outer[parent].push(i);
            }
        }
    }

    let mut faces = Vec::new();
    for outer_idx in 0..n {
        if !depths[outer_idx].is_multiple_of(2) {
            continue;
        }
        // Outer wire must wind counter-clockwise (`signed_area > 0`) on the XY plane.
        let outer_ccw = if metas[outer_idx].signed_area > 0.0 {
            metas[outer_idx].contour.clone()
        } else {
            metas[outer_idx].contour.reversed()
        };
        let outer_wire = contour_to_wire(&outer_ccw)?;

        let hole_indices = &holes_for_outer[outer_idx];
        let raw_face = if hole_indices.is_empty() {
            make_face_from_wire(&outer_wire, true).map_err(B123dError::occt)?
        } else {
            let mut holes_comp = shape_make_compound();
            for &h_idx in hole_indices {
                // Inner hole wires must wind clockwise (`signed_area < 0`) on the XY plane.
                let hole_cw = if metas[h_idx].signed_area < 0.0 {
                    metas[h_idx].contour.clone()
                } else {
                    metas[h_idx].contour.reversed()
                };
                let hole_wire = contour_to_wire(&hole_cw)?;
                if let Some(pin) = holes_comp.as_mut() {
                    compound_add(pin, &hole_wire).map_err(B123dError::occt)?;
                }
            }
            make_face_with_holes(&outer_wire, &holes_comp).map_err(B123dError::occt)?
        };

        faces.push(ensure_face_positive_z(raw_face)?);
    }

    Ok(faces)
}

fn pack_shapes_into_compound(shapes: &[UniquePtr<OcctShape>]) -> Result<UniquePtr<OcctShape>> {
    let mut comp = shape_make_compound();
    for s in shapes {
        if !shape_is_null(s) {
            if let Some(pin) = comp.as_mut() {
                compound_add(pin, s).map_err(B123dError::occt)?;
            }
        }
    }
    Ok(comp)
}

fn align_axis_offset(align: Option<Align>, min_v: f64, max_v: f64) -> f64 {
    match align {
        None | Some(Align::None) => 0.0,
        Some(Align::Min) => -min_v,
        Some(Align::Center) => -0.5 * (min_v + max_v),
        Some(Align::Max) => -max_v,
    }
}

fn translate_xy(shape: &OcctShape, dx: f64, dy: f64) -> Result<UniquePtr<OcctShape>> {
    if dx.abs() <= 1e-15 && dy.abs() <= 1e-15 {
        return shape.deep_copy().map_err(B123dError::occt);
    }
    let mat = [
        1.0, 0.0, 0.0, dx, //
        0.0, 1.0, 0.0, dy, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    transform_shape(shape, &mat, true).map_err(B123dError::occt)
}

fn apply_align_to_group(
    shapes: Vec<UniquePtr<OcctShape>>,
    align: Align2D,
) -> Result<Vec<UniquePtr<OcctShape>>> {
    if matches!(align, (None | Some(Align::None), None | Some(Align::None))) || shapes.is_empty() {
        return Ok(shapes);
    }
    let combined = pack_shapes_into_compound(&shapes)?;
    let bbox = shape_bounding_box(&combined, true, 0.0).map_err(B123dError::occt)?;
    if bbox.is_void {
        return Ok(shapes);
    }
    let dx = align_axis_offset(align.0, bbox.xmin, bbox.xmax);
    let dy = align_axis_offset(align.1, bbox.ymin, bbox.ymax);
    if dx.abs() <= 1e-15 && dy.abs() <= 1e-15 {
        return Ok(shapes);
    }
    shapes
        .into_iter()
        .map(|s| translate_xy(&s, dx, dy))
        .collect()
}

// ---------------------------------------------------------------------------
// Path-Following Placement (`text_path` Edge or Wire)
// ---------------------------------------------------------------------------

struct OrderedPathEdge {
    edge: UniquePtr<OcctShape>,
    u_first: f64,
    u_last: f64,
    reversed: bool,
    length: f64,
}

fn extract_ordered_path_edges(path_shape: &OcctShape) -> Result<(Vec<OrderedPathEdge>, f64)> {
    if shape_is_null(path_shape) {
        return Err(B123dError::NullShape);
    }
    let st = shape_type(path_shape);
    if st != TOPABS_EDGE && st != TOPABS_WIRE {
        return Err(B123dError::topology_mismatch(
            "Edge or Wire",
            format!("TopAbs_ShapeEnum({st})"),
        ));
    }

    let explored =
        shape_explore(path_shape, TOPABS_EDGE, TOPABS_SHAPE).map_err(B123dError::occt)?;
    let nb = compound_nb_children(&explored);
    if nb == 0 {
        return Err(B123dError::invalid_geometry("text_path contains no edges"));
    }

    struct RawEdge {
        edge: UniquePtr<OcctShape>,
        u0: f64,
        u1: f64,
        p_start: [f64; 3],
        p_end: [f64; 3],
        orient_rev: bool,
        len: f64,
    }

    let mut raw = Vec::with_capacity(nb);
    for idx in 0..nb {
        let e = compound_get_child(&explored, idx).map_err(B123dError::occt)?;
        let [u0, u1] = edge_curve_bounds(&e).map_err(B123dError::occt)?;
        let curve = edge_geom_curve(&e).map_err(B123dError::occt)?;
        let p0 = geom_curve_value(&curve, u0).map_err(B123dError::occt)?;
        let p1 = geom_curve_value(&curve, u1).map_err(B123dError::occt)?;
        let orient_rev = shape_orientation(&e) == 1;
        let len = edge_length(&e).map_err(B123dError::occt)?;
        let (p_start, p_end) = if orient_rev { (p1, p0) } else { (p0, p1) };
        raw.push(RawEdge {
            edge: e,
            u0,
            u1,
            p_start,
            p_end,
            orient_rev,
            len,
        });
    }

    // Chain consecutive edges head-to-tail when `path_shape` has multiple edges.
    let mut ordered = Vec::with_capacity(raw.len());
    let mut used = vec![false; raw.len()];
    used[0] = true;
    let mut cur_end = raw[0].p_end;
    ordered.push(OrderedPathEdge {
        edge: raw[0].edge.shallow_clone(),
        u_first: raw[0].u0,
        u_last: raw[0].u1,
        reversed: raw[0].orient_rev,
        length: raw[0].len,
    });

    for _ in 1..raw.len() {
        let mut best: Option<(usize, bool, f64)> = None;
        for (i, item) in raw.iter().enumerate() {
            if used[i] {
                continue;
            }
            let d_fwd = dist3d(cur_end, item.p_start);
            let d_rev = dist3d(cur_end, item.p_end);
            let (flip, d) = if d_fwd <= d_rev {
                (false, d_fwd)
            } else {
                (true, d_rev)
            };
            if best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((i, flip, d));
            }
        }
        if let Some((idx, flip, _)) = best {
            used[idx] = true;
            let rev = raw[idx].orient_rev ^ flip;
            cur_end = if flip {
                raw[idx].p_start
            } else {
                raw[idx].p_end
            };
            ordered.push(OrderedPathEdge {
                edge: raw[idx].edge.shallow_clone(),
                u_first: raw[idx].u0,
                u_last: raw[idx].u1,
                reversed: rev,
                length: raw[idx].len,
            });
        }
    }

    let total_len: f64 = ordered.iter().map(|e| e.length).sum();
    if total_len <= OCCT_CONFUSION {
        return Err(B123dError::invalid_geometry("text_path has zero length"));
    }
    Ok((ordered, total_len))
}

#[inline]
fn dist3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt()
}

fn eval_path_at_relative_pos(
    edges: &[OrderedPathEdge],
    total_len: f64,
    rel_pos: f64,
) -> Result<([f64; 3], [f64; 3])> {
    let target_s = (rel_pos.clamp(0.0, 1.0)) * total_len;
    let mut acc = 0.0;
    let mut chosen = &edges[edges.len() - 1];
    let mut local_s = chosen.length;

    for seg in edges {
        if target_s <= acc + seg.length || std::ptr::eq(seg, edges.last().unwrap()) {
            chosen = seg;
            local_s = (target_s - acc).clamp(0.0, seg.length);
            break;
        }
        acc += seg.length;
    }

    let curve = edge_geom_curve(&chosen.edge).map_err(B123dError::occt)?;
    let u = if chosen.reversed {
        geom_curve_param_at_length(&curve, -local_s, chosen.u_last).map_err(B123dError::occt)?
    } else {
        geom_curve_param_at_length(&curve, local_s, chosen.u_first).map_err(B123dError::occt)?
    };
    let d1 = geom_curve_d1(&curve, u).map_err(B123dError::occt)?;
    let tangent = if chosen.reversed {
        [-d1.d1[0], -d1.d1[1], -d1.d1[2]]
    } else {
        d1.d1
    };
    Ok((d1.point, tangent))
}

fn place_glyph_groups_on_path(
    glyph_shapes: Vec<UniquePtr<OcctShape>>,
    path_shape: &OcctShape,
    position_on_path: f64,
) -> Result<Vec<UniquePtr<OcctShape>>> {
    let (edges, total_len) = extract_ordered_path_edges(path_shape)?;
    let mut placed = Vec::with_capacity(glyph_shapes.len());

    for glyph in glyph_shapes {
        let bbox = shape_bounding_box(&glyph, true, 0.0).map_err(B123dError::occt)?;
        if bbox.is_void {
            continue;
        }
        let bx = 0.5 * (bbox.xmin + bbox.xmax);
        let rel = position_on_path + bx / total_len;
        let (wp, wt) = eval_path_at_relative_pos(&edges, total_len, rel)?;
        let angle = wt[1].atan2(wt[0]);
        let (s, c) = angle.sin_cos();

        let tx = wp[0] - c * bx;
        let ty = wp[1] - s * bx;
        let tz = wp[2];
        let mat = [
            c, -s, 0.0, tx, //
            s, c, 0.0, ty, //
            0.0, 0.0, 1.0, tz, //
            0.0, 0.0, 0.0, 1.0,
        ];
        placed.push(transform_shape(&glyph, &mat, true).map_err(B123dError::occt)?);
    }

    Ok(placed)
}

// ---------------------------------------------------------------------------
// Single-Stroke Font Outlining (`single_line_width > 0.0`)
// ---------------------------------------------------------------------------

/// Builds an exact planar stadium (obround) `TopoDS_Face` of half-width `radius` around
/// the straight line segment `p0 -> p1` in a constant-Z plane (`z = p0[2]`).
fn make_straight_capsule_face(
    p0: [f64; 3],
    p1: [f64; 3],
    radius: f64,
) -> Result<UniquePtr<OcctShape>> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = dx.hypot(dy);
    let z = p0[2];
    if len <= OCCT_CONFUSION {
        let circ = make_edge_circle(
            &[p0[0], p0[1], z],
            &[0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0],
            radius,
            0.0,
            std::f64::consts::TAU,
        )
        .map_err(B123dError::occt)?;
        let w = make_wire_from_edges(&circ).map_err(B123dError::occt)?;
        let f = make_face_from_wire(&w, true).map_err(B123dError::occt)?;
        return ensure_face_positive_z(f);
    }

    let ux = dx / len;
    let uy = dy / len;
    let nx = -uy;
    let ny = ux;

    let a0 = [p0[0] - radius * nx, p0[1] - radius * ny, z];
    let a1 = [p1[0] - radius * nx, p1[1] - radius * ny, z];
    let b1 = [p1[0] + radius * nx, p1[1] + radius * ny, z];
    let b0 = [p0[0] + radius * nx, p0[1] + radius * ny, z];

    let line_right = make_edge_two_pts(&a0, &a1).map_err(B123dError::occt)?;
    let cap_end = make_edge_circle(
        &[p1[0], p1[1], z],
        &[0.0, 0.0, 1.0],
        &[ux, uy, 0.0],
        radius,
        -std::f64::consts::FRAC_PI_2,
        std::f64::consts::FRAC_PI_2,
    )
    .map_err(B123dError::occt)?;
    let line_left = make_edge_two_pts(&b1, &b0).map_err(B123dError::occt)?;
    let cap_start = make_edge_circle(
        &[p0[0], p0[1], z],
        &[0.0, 0.0, 1.0],
        &[ux, uy, 0.0],
        radius,
        std::f64::consts::FRAC_PI_2,
        3.0 * std::f64::consts::FRAC_PI_2,
    )
    .map_err(B123dError::occt)?;

    let mut comp = shape_make_compound();
    for e in [&line_right, &cap_end, &line_left, &cap_start] {
        if let Some(pin) = comp.as_mut() {
            compound_add(pin, e).map_err(B123dError::occt)?;
        }
    }
    let wire = make_wire_from_edges(&comp).map_err(B123dError::occt)?;
    let face = make_face_from_wire(&wire, true).map_err(B123dError::occt)?;
    ensure_face_positive_z(face)
}

/// Offsets every stroke edge in `stroke_shapes` by `single_line_width / 2` in the XY plane
/// with semicircular end-caps (`GeomAbs_Arc`), converts each offset wire to a `+Z` face,
/// fuses overlapping stroke faces without fuzzy tolerance (matching upstream `composite.py`
/// Issue #1238), and validates every resulting face.
fn outline_single_stroke_shapes(
    stroke_shapes: &[UniquePtr<OcctShape>],
    single_line_width: f64,
) -> Result<Vec<UniquePtr<OcctShape>>> {
    if single_line_width <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "single_line_width ({single_line_width}) must be > 0"
        )));
    }
    let combined = pack_shapes_into_compound(stroke_shapes)?;
    let all_edges =
        shape_explore(&combined, TOPABS_EDGE, TOPABS_SHAPE).map_err(B123dError::occt)?;
    let nb_edges = compound_nb_children(&all_edges);
    if nb_edges == 0 {
        return Ok(Vec::new());
    }

    let radius = 0.5 * single_line_width;
    let mut stroke_faces = Vec::with_capacity(nb_edges);

    for idx in 0..nb_edges {
        let edge = compound_get_child(&all_edges, idx).map_err(B123dError::occt)?;
        let [u0, u1] = edge_curve_bounds(&edge).map_err(B123dError::occt)?;
        let curve = edge_geom_curve(&edge).map_err(B123dError::occt)?;
        let p0 = geom_curve_value(&curve, u0).map_err(B123dError::occt)?;
        let p1 = geom_curve_value(&curve, u1).map_err(B123dError::occt)?;
        let umid = 0.5 * (u0 + u1);
        let pmid = geom_curve_value(&curve, umid).map_err(B123dError::occt)?;
        let pquarter = geom_curve_value(&curve, 0.25 * u0 + 0.75 * u1).map_err(B123dError::occt)?;

        let chord = dist2d([p0[0], p0[1]], [p1[0], p1[1]]);
        let lin_tol = 1e-7 * chord.max(1.0);
        let is_straight =
            is_collinear_on_segment([p0[0], p0[1]], [p1[0], p1[1]], [pmid[0], pmid[1]], lin_tol)
                && is_collinear_on_segment(
                    [p0[0], p0[1]],
                    [p1[0], p1[1]],
                    [pquarter[0], pquarter[1]],
                    lin_tol,
                );

        if is_straight {
            stroke_faces.push(make_straight_capsule_face(p0, p1, radius)?);
            continue;
        }

        // Split curved edge at midpoint (`[u0, umid]`, `[umid, u1]`) to avoid OCCT's
        // single-edge `BRepOffsetAPI_MakeOffset` quirk (upstream `one_d.py` line 1692).
        let e1 = make_edge_from_curve(&curve, u0, umid).map_err(B123dError::occt)?;
        let e2 = make_edge_from_curve(&curve, umid, u1).map_err(B123dError::occt)?;
        let mut two_edges = shape_make_compound();
        if let Some(pin) = two_edges.as_mut() {
            compound_add(pin, &e1).map_err(B123dError::occt)?;
        }
        if let Some(pin) = two_edges.as_mut() {
            compound_add(pin, &e2).map_err(B123dError::occt)?;
        }
        let stroke_wire = make_wire_from_edges(&two_edges).map_err(B123dError::occt)?;

        let offset_raw =
            match make_offset_2d_wire(&stroke_wire, radius, 0.0, join_type::ARC, false, true) {
                Ok(raw) => raw,
                Err(_) => {
                    stroke_faces.push(make_straight_capsule_face(p0, p1, radius)?);
                    continue;
                }
            };
        let offset_res = AlgoResult::from_raw(offset_raw);
        if shape_is_null(&offset_res.shape) {
            return Err(B123dError::offset_failure(
                "single-stroke 2D offset produced null shape",
            ));
        }

        let wires_comp = shape_explore(&offset_res.shape, TOPABS_WIRE, TOPABS_SHAPE)
            .map_err(B123dError::occt)?;
        let n_wires = compound_nb_children(&wires_comp);
        let face = if n_wires == 1 {
            let w = compound_get_child(&wires_comp, 0).map_err(B123dError::occt)?;
            make_face_from_wire(&w, true).map_err(B123dError::occt)?
        } else {
            let offset_edges = shape_explore(&offset_res.shape, TOPABS_EDGE, TOPABS_SHAPE)
                .map_err(B123dError::occt)?;
            let closed_wire = make_wire_from_edges(&offset_edges).map_err(B123dError::occt)?;
            make_face_from_wire(&closed_wire, true).map_err(B123dError::occt)?
        };
        stroke_faces.push(ensure_face_positive_z(face)?);
    }

    let final_faces = if stroke_faces.len() <= 1 {
        stroke_faces
    } else {
        let mut args = shape_make_compound();
        if let Some(pin) = args.as_mut() {
            compound_add(pin, &stroke_faces[0]).map_err(B123dError::occt)?;
        }
        let mut tools = shape_make_compound();
        for f in &stroke_faces[1..] {
            if let Some(pin) = tools.as_mut() {
                compound_add(pin, f).map_err(B123dError::occt)?;
            }
        }
        let bop_opts = BoolOpOptions {
            fuzzy_value: 0.0,
            parallel: true,
            non_destructive: true,
            glue_mode: 0,
            simplify_result: true,
            fill_history: false,
            check_inverted: true,
        };
        let fused_raw = brep_fuse_many(&args, &tools, &bop_opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        let fused = AlgoResult::from_raw(fused_raw);
        let explored_faces =
            shape_explore(&fused.shape, TOPABS_FACE, TOPABS_SHAPE).map_err(B123dError::occt)?;
        let n_fused = compound_nb_children(&explored_faces);
        let mut unpacked = Vec::with_capacity(n_fused);
        for i in 0..n_fused {
            let f = compound_get_child(&explored_faces, i).map_err(B123dError::occt)?;
            unpacked.push(ensure_face_positive_z(f)?);
        }
        unpacked
    };

    if final_faces.iter().any(|f| !shape_is_valid(f)) {
        return Err(B123dError::invalid_argument(format!(
            "single_line_width ({single_line_width}) is too large for the text and produces invalid faces"
        )));
    }

    Ok(final_faces)
}

fn unpack_top_level_shapes(shapes: Vec<UniquePtr<OcctShape>>) -> Result<Vec<UniquePtr<OcctShape>>> {
    let mut flat = Vec::new();
    for s in shapes {
        if shape_is_null(&s) {
            continue;
        }
        if shape_type(&s) == TOPABS_COMPOUND {
            let n = compound_nb_children(&s);
            for i in 0..n {
                flat.push(compound_get_child(&s, i).map_err(B123dError::occt)?);
            }
        } else {
            flat.push(s);
        }
    }
    Ok(flat)
}

// ---------------------------------------------------------------------------
// Public High-Level Rendering Entry Points
// ---------------------------------------------------------------------------

/// Shapes `text` via [`rustybuzz`], extracts glyph outlines via [`owned_ttf_parser`],
/// and returns all resulting OCCT `TopoDS_Wire`s.
pub fn render_text_wires(text: &str, opts: &TextOptions) -> Result<Vec<UniquePtr<OcctShape>>> {
    let layout = shape_text(text, opts)?;
    let glyph_contours = extract_layout_contours(&layout)?;

    if layout.font.is_single_stroke && opts.single_line_width > 0.0 {
        let faces = render_text_faces(text, opts)?;
        let comp = pack_shapes_into_compound(&faces)?;
        let wires_comp =
            shape_explore(&comp, TOPABS_WIRE, TOPABS_SHAPE).map_err(B123dError::occt)?;
        let n = compound_nb_children(&wires_comp);
        let mut wires = Vec::with_capacity(n);
        for i in 0..n {
            wires.push(compound_get_child(&wires_comp, i).map_err(B123dError::occt)?);
        }
        return Ok(wires);
    }

    let mut wires = Vec::new();
    for contours in &glyph_contours {
        for contour in contours {
            if !contour.segments.is_empty() {
                wires.push(contour_to_wire(contour)?);
            }
        }
    }
    apply_align_to_group(wires, opts.align)
}

/// Shapes `text` via [`rustybuzz`], extracts glyph outlines via [`owned_ttf_parser`],
/// classifies outer boundaries and inner holes, and returns planar `+Z`-normal OCCT
/// `TopoDS_Face`s.
///
/// For single-stroke fonts (`"singleline"`), returns empty `Vec` when
/// `opts.single_line_width == 0.0`, or offsets & fuses strokes into faces when
/// `opts.single_line_width > 0.0`.
pub fn render_text_faces(text: &str, opts: &TextOptions) -> Result<Vec<UniquePtr<OcctShape>>> {
    let layout = shape_text(text, opts)?;
    let glyph_contours = extract_layout_contours(&layout)?;

    if layout.font.is_single_stroke {
        if opts.single_line_width == 0.0 {
            return Ok(Vec::new());
        }
        let mut stroke_wires = Vec::new();
        for contours in &glyph_contours {
            for c in contours {
                if !c.segments.is_empty() {
                    stroke_wires.push(contour_to_wire(c)?);
                }
            }
        }
        let aligned_wires = apply_align_to_group(stroke_wires, opts.align)?;
        return outline_single_stroke_shapes(&aligned_wires, opts.single_line_width);
    }

    let mut faces = Vec::new();
    for contours in &glyph_contours {
        faces.extend(contours_to_faces(contours)?);
    }
    apply_align_to_group(faces, opts.align)
}

/// Renders `text` into an OCCT `TopoDS_Compound` (containing planar `TopoDS_Face`s for
/// outline fonts or outlined single-line fonts, or `TopoDS_Wire`s for un-outlined
/// single-line fonts), mirroring upstream `Compound.make_text`.
#[inline]
pub fn render_text_compound(text: &str, opts: &TextOptions) -> Result<UniquePtr<OcctShape>> {
    render_text_compound_on_path(text, opts, None)
}

/// Renders `text` into an OCCT `TopoDS_Compound` with optional placement along a 3D
/// `Edge` or `Wire` `text_path` at relative offset `opts.position_on_path`, mirroring
/// upstream `Compound.make_text`.
pub fn render_text_compound_on_path(
    text: &str,
    opts: &TextOptions,
    text_path: Option<&OcctShape>,
) -> Result<UniquePtr<OcctShape>> {
    let layout = shape_text(text, opts)?;
    let glyph_contours = extract_layout_contours(&layout)?;

    // Build one shape per glyph first so multi-part glyphs (e.g. `'i'`, `'!'`) move
    // rigidly together when positioned along `text_path`.
    let mut per_glyph_shapes = Vec::with_capacity(glyph_contours.len());
    if layout.font.is_single_stroke {
        for contours in &glyph_contours {
            let mut wires = Vec::with_capacity(contours.len());
            for c in contours {
                if !c.segments.is_empty() {
                    wires.push(contour_to_wire(c)?);
                }
            }
            if wires.len() == 1 {
                per_glyph_shapes.push(wires.into_iter().next().unwrap());
            } else if !wires.is_empty() {
                per_glyph_shapes.push(pack_shapes_into_compound(&wires)?);
            }
        }
    } else {
        for contours in &glyph_contours {
            let faces = contours_to_faces(contours)?;
            if faces.len() == 1 {
                per_glyph_shapes.push(faces.into_iter().next().unwrap());
            } else if !faces.is_empty() {
                per_glyph_shapes.push(pack_shapes_into_compound(&faces)?);
            }
        }
    }

    let aligned = apply_align_to_group(per_glyph_shapes, opts.align)?;

    let positioned = if let Some(path) = text_path {
        if shape_is_null(path) {
            let _ = shape_new_null();
            return Err(B123dError::NullShape);
        }
        place_glyph_groups_on_path(aligned, path, opts.position_on_path)?
    } else {
        aligned
    };

    let top_level = if layout.font.is_single_stroke && opts.single_line_width > 0.0 {
        outline_single_stroke_shapes(&positioned, opts.single_line_width)?
    } else {
        unpack_top_level_shapes(positioned)?
    };

    pack_shapes_into_compound(&top_level)
}
