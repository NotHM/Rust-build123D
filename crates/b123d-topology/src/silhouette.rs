//! View-dependent silhouette, contour, visibility, and shadow extraction.
//!
//! Ports upstream `build123d/topology/silhouette.py` onto OCCT 8.0.2's
//! `HLRBRep_Algo` (`hlr_extrema::ffi::hlr_project`), `BRepAlgoAPI_Splitter`,
//! and `BRepExtrema_DistShapeShape`.
//!
//! ## Core Components
//!
//! - [`Viewer`]: Parallel (orthographic) or perspective viewing specification.
//! - [`SilhouetteOptions`]: Fine-grained control over HLR curve buckets,
//!   perspective focal length, edge length filtering, deduplication tolerance,
//!   and wire joining.
//! - [`SilhouetteResult`]: Visible/hidden/outline edge buckets, joined wires,
//!   projection plane, and plane-mapping helpers.
//! - [`extract_silhouette`], [`extract_silhouette_orthographic`],
//!   [`extract_silhouette_perspective`], [`map_edges_to_plane`],
//!   [`map_silhouette_to_plane`]: HLR extraction, geometric deduplication,
//!   endpoint-chaining wire assembly, and `gp_Ax3` plane mapping.
//! - Upstream `silhouette.py` face/shape visibility and shadow helpers:
//!   [`edge_on`], [`normal_turns_through`], [`silhouette_edges`],
//!   [`split_by_silhouette`], [`front_facing`], [`front_facing_fragments`],
//!   [`visible_faces`], [`silhouette_on_plane`], [`curve_shadow`],
//!   [`face_shadow`], [`visible_regions`], and [`visible_curves`].

use std::collections::HashSet;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, PositionMode, ShapeType};
use b123d_core::geometry::{BoundBox, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::{self, AlgoResult};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::geom;
use b123d_occt_sys::gp::{self, Ax3Data};
use b123d_occt_sys::hlr_extrema::ffi::HlrCamera;
use b123d_occt_sys::hlr_extrema::{self, HlrResult};
use b123d_occt_sys::topo_ds;
use b123d_occt_sys::OcctShape;

use crate::one_d::Mixin1D;
use crate::shape_core::{
    clean_if_enabled, default_bool_opts, extract_subshapes, make_compound_from_shapes,
    pack_shapes_to_compound, unpack_compound, unwrap_compound, ShapeInput,
};
use crate::two_d::Mixin2D;
use crate::types::{DrawingViewOutput, Edge, Face, Shape, ShapeHistory, ShapeList, Wire};

/// A surface normal whose normalized dot product with the viewing direction is
/// smaller in magnitude than this threshold is treated as grazing (edge-on).
///
/// Mirrors upstream `_GRAZING = 1e-3`.
pub const GRAZING: f64 = 1e-3;

/// Default tolerance used to deduplicate coincident edges and chain endpoints
/// into wires.
const DEFAULT_JOIN_TOL: f64 = 1e-5;

// ---------------------------------------------------------------------------
// Viewer specification (orthographic / perspective)
// ---------------------------------------------------------------------------

/// Where a shape is seen from: along a unit direction (parallel/orthographic)
/// or from an eye point (perspective).
///
/// Mirrors upstream `build123d.topology.silhouette.Viewer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Viewer {
    /// Parallel (orthographic) projection along `direction`, pointing from the
    /// viewer toward the shape. `direction` is always unit-length.
    Parallel {
        /// Unit viewing direction from viewer toward shape.
        direction: Vector,
    },
    /// Perspective projection from eye point `eye`. The viewing direction at a
    /// point `p` runs from `eye` toward `p`.
    Perspective {
        /// World-space eye position.
        eye: Vector,
    },
}

impl Viewer {
    /// Construct a parallel (orthographic) view looking along `direction`.
    ///
    /// Returns an error if `direction` has zero length or non-finite components.
    pub fn along(direction: impl VectorLike) -> Result<Self> {
        let dir = direction.to_vector();
        if !is_finite_vec(dir) {
            return Err(B123dError::invalid_argument(
                "Viewer::along direction must be finite",
            ));
        }
        let unit = dir.try_normalized().map_err(|_| {
            B123dError::invalid_geometry("Viewer::along direction must be non-zero")
        })?;
        Ok(Self::Parallel { direction: unit })
    }

    /// Construct a perspective view seen from world-space eye point `eye`.
    pub fn at(eye: impl VectorLike) -> Result<Self> {
        let pt = eye.to_vector();
        if !is_finite_vec(pt) {
            return Err(B123dError::invalid_argument(
                "Viewer::at eye point must be finite",
            ));
        }
        Ok(Self::Perspective { eye: pt })
    }

    /// Returns `true` if this is a parallel (orthographic) view.
    #[inline]
    pub const fn is_parallel(&self) -> bool {
        matches!(self, Self::Parallel { .. })
    }

    /// Returns `true` if this is a perspective view.
    #[inline]
    pub const fn is_perspective(&self) -> bool {
        matches!(self, Self::Perspective { .. })
    }

    /// Viewing direction passing through `point`, pointing toward the shape.
    pub fn direction_at(&self, point: impl VectorLike) -> Result<Vector> {
        match *self {
            Self::Parallel { direction } => Ok(direction),
            Self::Perspective { eye } => {
                let p = point.to_vector();
                if !is_finite_vec(p) {
                    return Err(B123dError::invalid_argument(
                        "Viewer::direction_at point must be finite",
                    ));
                }
                (p - eye).try_normalized().map_err(|_| {
                    B123dError::invalid_geometry(
                        "Viewer::direction_at point coincides with the eye position",
                    )
                })
            }
        }
    }

    /// Build the right-handed projection [`Plane`] centered at `target`, whose
    /// `+Z` normal points back toward the viewer (opposite `direction_at`).
    pub fn to_projection_plane(&self, target: Vector, up_hint: Option<Vector>) -> Result<Plane> {
        let view_dir = self.direction_at(target)?;
        // OCCT HLR camera +Z points from the shape back toward the viewer.
        let z_dir = -view_dir;
        let x_dir = choose_camera_x_dir(z_dir, up_hint)?;
        Plane::new(target, Some(x_dir), z_dir)
    }

    /// Build the OCCT [`HlrCamera`] corresponding to this view looking at
    /// `target`.
    ///
    /// For [`Viewer::Perspective`], the projection plane passes through
    /// `target` and `focus` defaults to `‖eye - target‖` so the eye sits at the
    /// requested world-space position.
    pub fn to_hlr_camera(&self, target: Vector, options: &SilhouetteOptions) -> Result<HlrCamera> {
        let proj_plane = self.to_projection_plane(target, options.up)?;
        let focus = match (*self, options.focus) {
            (_, Some(f)) if !f.is_finite() => {
                return Err(B123dError::invalid_argument(
                    "SilhouetteOptions::focus must be finite",
                ));
            }
            (_, Some(f)) if f > 0.0 => f,
            (Self::Perspective { eye }, None) => {
                let dist = (eye - target).length();
                if dist <= TOLERANCE {
                    return Err(B123dError::invalid_geometry(
                        "perspective eye must not coincide with the shape center",
                    ));
                }
                dist
            }
            _ => 0.0,
        };

        Ok(HlrCamera {
            origin: proj_plane.origin.to_array(),
            dir: proj_plane.z_dir.to_array(),
            x_dir: proj_plane.x_dir.to_array(),
            focus,
            nb_iso: if options.include_iso {
                options.nb_iso.max(0)
            } else {
                0
            },
            build_3d_curves: options.build_3d_curves,
            curve_3d_tol: if options.curve_3d_tol > 0.0 {
                options.curve_3d_tol
            } else {
                TOLERANCE
            },
        })
    }
}

// ---------------------------------------------------------------------------
// Options & result types
// ---------------------------------------------------------------------------

/// Extraction, filtering, deduplication, and wire-joining options for
/// [`extract_silhouette`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SilhouetteOptions {
    /// Optional explicit perspective focal length (`<= 0.0` or `None` uses
    /// orthographic for [`Viewer::Parallel`] and eye-to-target distance for
    /// [`Viewer::Perspective`]).
    pub focus: Option<f64>,
    /// Optional world-space up hint for orienting the projection plane `+Y` axis.
    pub up: Option<Vector>,
    /// Number of isoparametric curves to extract per face when `include_iso` is set.
    pub nb_iso: i32,
    /// Run `BRepLib::BuildCurves3d` on extracted HLR edges.
    pub build_3d_curves: bool,
    /// Tolerance for `BRepLib::BuildCurves3d`.
    pub curve_3d_tol: f64,
    /// Drop projected edges shorter than this threshold.
    pub min_edge_length: f64,
    /// Include sharp edges (`VCompound` / `HCompound`).
    pub include_sharp: bool,
    /// Include smooth C1/G1 edges (`Rg1LineVCompound` / `Rg1LineHCompound`).
    pub include_smooth: bool,
    /// Include sewn internal edges (`RgNLineVCompound` / `RgNLineHCompound`).
    pub include_sewn: bool,
    /// Include silhouette / outline edges (`OutLineVCompound` / `OutLineHCompound`).
    pub include_outline: bool,
    /// Include isoparametric curves (`IsoLineVCompound` / `IsoLineHCompound`).
    pub include_iso: bool,
    /// Tolerance used when deduplicating coincident edges and joining wires.
    pub dedup_tolerance: f64,
    /// Join connected visible, hidden, and outline edges into [`Wire`]s.
    pub join_wires: bool,
}

impl Default for SilhouetteOptions {
    fn default() -> Self {
        Self {
            focus: None,
            up: None,
            nb_iso: 0,
            build_3d_curves: true,
            curve_3d_tol: TOLERANCE,
            min_edge_length: TOLERANCE,
            include_sharp: true,
            include_smooth: true,
            include_sewn: false,
            include_outline: true,
            include_iso: false,
            dedup_tolerance: DEFAULT_JOIN_TOL,
            join_wires: true,
        }
    }
}

impl SilhouetteOptions {
    /// Construct default [`SilhouetteOptions`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the perspective focal length.
    #[inline]
    pub fn with_focus(mut self, focus: f64) -> Self {
        self.focus = Some(focus);
        self
    }

    /// Override the projection up vector hint.
    #[inline]
    pub fn with_up(mut self, up: impl VectorLike) -> Self {
        self.up = Some(up.to_vector());
        self
    }

    /// Enable isoparametric curve extraction with `nb_iso` lines per face.
    #[inline]
    pub fn with_iso(mut self, nb_iso: i32) -> Self {
        self.include_iso = nb_iso > 0;
        self.nb_iso = nb_iso.max(0);
        self
    }

    /// Include or exclude smooth (`Rg1Line`) edges.
    #[inline]
    pub fn with_smooth(mut self, include: bool) -> Self {
        self.include_smooth = include;
        self
    }

    /// Include or exclude sewn (`RgNLine`) edges.
    #[inline]
    pub fn with_sewn(mut self, include: bool) -> Self {
        self.include_sewn = include;
        self
    }

    /// Set the minimum projected edge length retained.
    #[inline]
    pub fn with_min_edge_length(mut self, min_edge_length: f64) -> Self {
        self.min_edge_length = min_edge_length.max(0.0);
        self
    }

    /// Set the edge deduplication and wire-joining tolerance.
    #[inline]
    pub fn with_dedup_tolerance(mut self, tol: f64) -> Self {
        self.dedup_tolerance = tol.max(TOLERANCE);
        self
    }

    /// Enable or disable joining extracted edges into [`Wire`]s.
    #[inline]
    pub fn with_join_wires(mut self, join_wires: bool) -> Self {
        self.join_wires = join_wires;
        self
    }
}

/// Result of HLR silhouette and visible/hidden outline extraction.
///
/// Extracted edges lie in the global XY plane (matching OCCT's
/// `HLRBRep_HLRToShape` output frame) corresponding to the local coordinates of
/// [`Self::projection_plane`]. Use [`Self::map_to_plane`] to place them onto
/// any 3D [`Plane`].
#[derive(Clone, Debug, Default)]
pub struct SilhouetteResult {
    /// All deduplicated visible edges across enabled buckets.
    pub visible_edges: ShapeList<Edge>,
    /// All deduplicated hidden edges across enabled buckets.
    pub hidden_edges: ShapeList<Edge>,
    /// Visible silhouette / outline edges (`OutLineVCompound`).
    pub visible_outline: ShapeList<Edge>,
    /// Hidden silhouette / outline edges (`OutLineHCompound`).
    pub hidden_outline: ShapeList<Edge>,
    /// Visible sharp edges (`VCompound`).
    pub visible_sharp: ShapeList<Edge>,
    /// Hidden sharp edges (`HCompound`).
    pub hidden_sharp: ShapeList<Edge>,
    /// Visible smooth edges (`Rg1LineVCompound`).
    pub visible_smooth: ShapeList<Edge>,
    /// Hidden smooth edges (`Rg1LineHCompound`).
    pub hidden_smooth: ShapeList<Edge>,
    /// Visible isoparametric edges (`IsoLineVCompound`).
    pub visible_iso: ShapeList<Edge>,
    /// Hidden isoparametric edges (`IsoLineHCompound`).
    pub hidden_iso: ShapeList<Edge>,
    /// Connected wires built from [`Self::visible_edges`].
    pub visible_wires: ShapeList<Wire>,
    /// Connected wires built from [`Self::hidden_edges`].
    pub hidden_wires: ShapeList<Wire>,
    /// Connected silhouette outline wires built from visible + hidden outline edges.
    pub outline_wires: ShapeList<Wire>,
    /// The 3D camera projection plane corresponding to the extracted XY coordinates.
    pub projection_plane: Plane,
}

impl SilhouetteResult {
    /// Returns `true` if neither visible nor hidden edges were extracted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.visible_edges.is_empty() && self.hidden_edges.is_empty()
    }

    /// Convert to a [`DrawingViewOutput`] containing visible and hidden edges.
    #[inline]
    pub fn to_drawing_view(&self) -> DrawingViewOutput {
        DrawingViewOutput::new(self.visible_edges.clone(), self.hidden_edges.clone())
    }

    /// Total arc length of all extracted visible edges.
    pub fn total_visible_length(&self) -> Result<f64> {
        sum_edge_lengths(&self.visible_edges)
    }

    /// Total arc length of all extracted hidden edges.
    pub fn total_hidden_length(&self) -> Result<f64> {
        sum_edge_lengths(&self.hidden_edges)
    }

    /// Total arc length of all deduplicated silhouette outline edges
    /// (visible + hidden).
    pub fn total_outline_length(&self) -> Result<f64> {
        let mut combined: Vec<Edge> = self.visible_outline.iter().cloned().collect();
        combined.extend(self.hidden_outline.iter().cloned());
        let deduped = dedup_edges(&combined, DEFAULT_JOIN_TOL)?;
        sum_edge_lengths(&deduped)
    }

    /// Transform all extracted edges and wires from the local XY output frame
    /// onto `target_plane` in 3D space.
    pub fn map_to_plane(&self, target_plane: &Plane) -> Result<Self> {
        let from = Plane::XY;
        Ok(Self {
            visible_edges: map_edges_to_plane(&self.visible_edges, &from, target_plane)?,
            hidden_edges: map_edges_to_plane(&self.hidden_edges, &from, target_plane)?,
            visible_outline: map_edges_to_plane(&self.visible_outline, &from, target_plane)?,
            hidden_outline: map_edges_to_plane(&self.hidden_outline, &from, target_plane)?,
            visible_sharp: map_edges_to_plane(&self.visible_sharp, &from, target_plane)?,
            hidden_sharp: map_edges_to_plane(&self.hidden_sharp, &from, target_plane)?,
            visible_smooth: map_edges_to_plane(&self.visible_smooth, &from, target_plane)?,
            hidden_smooth: map_edges_to_plane(&self.hidden_smooth, &from, target_plane)?,
            visible_iso: map_edges_to_plane(&self.visible_iso, &from, target_plane)?,
            hidden_iso: map_edges_to_plane(&self.hidden_iso, &from, target_plane)?,
            visible_wires: map_wires_to_plane(&self.visible_wires, &from, target_plane)?,
            hidden_wires: map_wires_to_plane(&self.hidden_wires, &from, target_plane)?,
            outline_wires: map_wires_to_plane(&self.outline_wires, &from, target_plane)?,
            projection_plane: *target_plane,
        })
    }

    /// Lift all extracted edges and wires back onto [`Self::projection_plane`]
    /// in world coordinates.
    #[inline]
    pub fn lift_to_world_plane(&self) -> Result<Self> {
        self.map_to_plane(&self.projection_plane)
    }
}

// ---------------------------------------------------------------------------
// HLR silhouette extraction, deduplication, wire joining, and plane mapping
// ---------------------------------------------------------------------------

/// Extract the HLR silhouette, visible, and hidden outline edges of `shape`
/// as viewed by `viewer` with the supplied [`SilhouetteOptions`].
pub fn extract_silhouette(
    shape: &impl ShapeInput,
    viewer: &Viewer,
    options: &SilhouetteOptions,
) -> Result<SilhouetteResult> {
    let s = shape.as_shape();
    if s.is_null() || s.is_empty() {
        return Err(B123dError::NullShape);
    }

    let bbox = BoundBox::from_bbox_data(
        topo_ds::shape_bounding_box(s.as_occt(), true, 0.0).map_err(B123dError::occt)?,
    );
    let target = if bbox.is_void {
        Vector::ZERO
    } else {
        bbox.center()
    };

    let projection_plane = viewer.to_projection_plane(target, options.up)?;
    let camera = viewer.to_hlr_camera(target, options)?;

    let raw = hlr_extrema::ffi::hlr_project(s.as_occt(), &camera).map_err(B123dError::occt)?;
    let hlr = HlrResult::from_raw(raw);

    let min_len = options.min_edge_length.max(0.0);
    let tol = options.dedup_tolerance.max(TOLERANCE);

    let visible_sharp = extract_hlr_bucket(&hlr.visible_sharp, min_len)?;
    let visible_smooth = extract_hlr_bucket(&hlr.visible_smooth, min_len)?;
    let visible_sewn = extract_hlr_bucket(&hlr.visible_sewn, min_len)?;
    let visible_outline = extract_hlr_bucket(&hlr.visible_outline, min_len)?;
    let visible_iso = extract_hlr_bucket(&hlr.visible_iso, min_len)?;

    let hidden_sharp = extract_hlr_bucket(&hlr.hidden_sharp, min_len)?;
    let hidden_smooth = extract_hlr_bucket(&hlr.hidden_smooth, min_len)?;
    let hidden_sewn = extract_hlr_bucket(&hlr.hidden_sewn, min_len)?;
    let hidden_outline = extract_hlr_bucket(&hlr.hidden_outline, min_len)?;
    let hidden_iso = extract_hlr_bucket(&hlr.hidden_iso, min_len)?;

    let mut vis_all = Vec::new();
    if options.include_sharp {
        vis_all.extend(visible_sharp.iter().cloned());
    }
    if options.include_smooth {
        vis_all.extend(visible_smooth.iter().cloned());
    }
    if options.include_sewn {
        vis_all.extend(visible_sewn.iter().cloned());
    }
    if options.include_outline {
        vis_all.extend(visible_outline.iter().cloned());
    }
    if options.include_iso {
        vis_all.extend(visible_iso.iter().cloned());
    }

    let mut hid_all = Vec::new();
    if options.include_sharp {
        hid_all.extend(hidden_sharp.iter().cloned());
    }
    if options.include_smooth {
        hid_all.extend(hidden_smooth.iter().cloned());
    }
    if options.include_sewn {
        hid_all.extend(hidden_sewn.iter().cloned());
    }
    if options.include_outline {
        hid_all.extend(hidden_outline.iter().cloned());
    }
    if options.include_iso {
        hid_all.extend(hidden_iso.iter().cloned());
    }

    let visible_edges = dedup_edges(&vis_all, tol)?;
    let hidden_edges = dedup_edges(&hid_all, tol)?;
    let visible_outline_dedup = dedup_edges(&visible_outline, tol)?;
    let hidden_outline_dedup = dedup_edges(&hidden_outline, tol)?;

    let (visible_wires, hidden_wires, outline_wires) = if options.join_wires {
        let vw = join_edges_into_wires(&visible_edges, tol)?;
        let hw = join_edges_into_wires(&hidden_edges, tol)?;
        let mut outline_all: Vec<Edge> = visible_outline_dedup.iter().cloned().collect();
        outline_all.extend(hidden_outline_dedup.iter().cloned());
        let outline_dedup = dedup_edges(&outline_all, tol)?;
        let ow = join_edges_into_wires(&outline_dedup, tol)?;
        (vw, hw, ow)
    } else {
        (ShapeList::new(), ShapeList::new(), ShapeList::new())
    };

    Ok(SilhouetteResult {
        visible_edges,
        hidden_edges,
        visible_outline: visible_outline_dedup,
        hidden_outline: hidden_outline_dedup,
        visible_sharp: dedup_edges(&visible_sharp, tol)?,
        hidden_sharp: dedup_edges(&hidden_sharp, tol)?,
        visible_smooth: dedup_edges(&visible_smooth, tol)?,
        hidden_smooth: dedup_edges(&hidden_smooth, tol)?,
        visible_iso: dedup_edges(&visible_iso, tol)?,
        hidden_iso: dedup_edges(&hidden_iso, tol)?,
        visible_wires,
        hidden_wires,
        outline_wires,
        projection_plane,
    })
}

/// Convenience orthographic silhouette extraction along `direction`.
pub fn extract_silhouette_orthographic(
    shape: &impl ShapeInput,
    direction: impl VectorLike,
) -> Result<SilhouetteResult> {
    let viewer = Viewer::along(direction)?;
    extract_silhouette(shape, &viewer, &SilhouetteOptions::default())
}

/// Convenience perspective silhouette extraction from `eye` with optional
/// focal length override.
pub fn extract_silhouette_perspective(
    shape: &impl ShapeInput,
    eye: impl VectorLike,
    focus: Option<f64>,
) -> Result<SilhouetteResult> {
    let viewer = Viewer::at(eye)?;
    let mut opts = SilhouetteOptions::default();
    if let Some(f) = focus {
        opts = opts.with_focus(f);
    }
    extract_silhouette(shape, &viewer, &opts)
}

/// Extract silhouette edges and immediately map them onto `target_plane`.
pub fn map_silhouette_to_plane(
    shape: &impl ShapeInput,
    viewer: &Viewer,
    target_plane: &Plane,
    options: &SilhouetteOptions,
) -> Result<SilhouetteResult> {
    extract_silhouette(shape, viewer, options)?.map_to_plane(target_plane)
}

/// Deduplicate edges by OCCT identity hash and geometric coincidence (matching
/// curve type, length, midpoint, and endpoints in either orientation within `tol`).
pub fn dedup_edges(edges: &[Edge], tol: f64) -> Result<ShapeList<Edge>> {
    let eff_tol = tol.max(TOLERANCE);
    let mut seen_hashes = HashSet::new();
    let mut sigs: Vec<EdgeSignature> = Vec::with_capacity(edges.len());
    let mut out = Vec::with_capacity(edges.len());

    for edge in edges {
        if edge.is_null() {
            continue;
        }
        let hash = edge.hash_code();
        if !seen_hashes.insert(hash) {
            continue;
        }
        let sig = EdgeSignature::from_edge(edge)?;
        if sig.length <= TOLERANCE {
            continue;
        }
        if sigs.iter().any(|existing| existing.matches(&sig, eff_tol)) {
            continue;
        }
        sigs.push(sig);
        out.push(edge.clone());
    }

    Ok(ShapeList::from(out))
}

/// Chain connected edges into open or closed [`Wire`]s by matching endpoints
/// within `tol`.
///
/// Closed edges form single-edge wires directly. Remaining edges are greedily
/// chained end-to-start (allowing reversal) and assembled through OCCT's
/// `BRepBuilderAPI_MakeWire`.
pub fn join_edges_into_wires(edges: &[Edge], tol: f64) -> Result<ShapeList<Wire>> {
    let eff_tol = tol.max(TOLERANCE);
    let mut wires = Vec::new();
    let mut open: Vec<(Edge, Vector, Vector)> = Vec::new();

    for edge in edges {
        if edge.is_null() {
            continue;
        }
        let is_closed = edge.is_closed().unwrap_or(false);
        let p0 = edge.start_point()?;
        let p1 = edge.end_point()?;
        if is_closed || (p1 - p0).length() <= eff_tol {
            let comp = pack_shapes_to_compound([edge])?;
            match brep_builder::make_wire_from_edges(&comp) {
                Ok(raw) if !raw.is_null() => {
                    if let Ok(w) = Wire::from_raw_checked(raw) {
                        wires.push(w);
                    }
                }
                _ => {}
            }
        } else {
            open.push((edge.clone(), p0, p1));
        }
    }

    let mut used = vec![false; open.len()];
    for start_idx in 0..open.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let mut chain = vec![open[start_idx].0.clone()];
        let mut head = open[start_idx].1;
        let mut tail = open[start_idx].2;

        // Extend forward from tail while matching edges exist.
        loop {
            if (tail - head).length() <= eff_tol {
                break;
            }
            let next = find_connecting_edge(&open, &used, tail, eff_tol);
            let Some((idx, new_tail)) = next else {
                break;
            };
            used[idx] = true;
            chain.push(open[idx].0.clone());
            tail = new_tail;
        }

        // Extend backward from head if the chain is still open.
        if (tail - head).length() > eff_tol {
            loop {
                let prev = find_connecting_edge(&open, &used, head, eff_tol);
                let Some((idx, new_head)) = prev else {
                    break;
                };
                used[idx] = true;
                chain.insert(0, open[idx].0.clone());
                head = new_head;
                if (tail - head).length() <= eff_tol {
                    break;
                }
            }
        }

        let comp = pack_shapes_to_compound(&chain)?;
        match brep_builder::make_wire_from_edges(&comp) {
            Ok(raw) if !raw.is_null() => {
                if let Ok(w) = Wire::from_raw_checked(raw) {
                    wires.push(w);
                    continue;
                }
            }
            _ => {}
        }

        // Fallback: wrap each edge in its own wire if OCCT rejected the chain.
        for edge in chain {
            let single = pack_shapes_to_compound([&edge])?;
            if let Ok(raw) = brep_builder::make_wire_from_edges(&single) {
                if let Ok(w) = Wire::from_raw_checked(raw) {
                    wires.push(w);
                }
            }
        }
    }

    Ok(ShapeList::from(wires))
}

/// Transform a slice of [`Edge`]s from coordinate frame `from` onto `to` using
/// OCCT's `gp_Trsf::SetDisplacement` (`gp_trsf_from_ax3_to_ax3`).
pub fn map_edges_to_plane(edges: &[Edge], from: &Plane, to: &Plane) -> Result<ShapeList<Edge>> {
    let mat = plane_to_plane_matrix(from, to)?;
    let mut out = Vec::with_capacity(edges.len());
    for edge in edges {
        if edge.is_null() {
            continue;
        }
        let mapped =
            brep_builder::transform_shape(edge.as_occt(), &mat, true).map_err(B123dError::occt)?;
        out.push(Edge::from_raw_checked(mapped)?);
    }
    Ok(ShapeList::from(out))
}

/// Transform a slice of [`Wire`]s from coordinate frame `from` onto `to`.
pub fn map_wires_to_plane(wires: &[Wire], from: &Plane, to: &Plane) -> Result<ShapeList<Wire>> {
    let mat = plane_to_plane_matrix(from, to)?;
    let mut out = Vec::with_capacity(wires.len());
    for wire in wires {
        if wire.is_null() {
            continue;
        }
        let mapped =
            brep_builder::transform_shape(wire.as_occt(), &mat, true).map_err(B123dError::occt)?;
        out.push(Wire::from_raw_checked(mapped)?);
    }
    Ok(ShapeList::from(out))
}

// ---------------------------------------------------------------------------
// Upstream silhouette.py face / visibility / shadow helpers
// ---------------------------------------------------------------------------

/// Returns `true` if `face` casts no shadow along `direction` (its surface
/// normal is everywhere perpendicular to `direction`).
///
/// Mirrors upstream `_edge_on`:
/// - Planar faces: `|normal · direction| < TOLERANCE`.
/// - Cylindrical / extrusion faces: sampled normals across `(u, v)` all satisfy
///   `|normal · direction| < TOLERANCE`.
/// - All other curved surfaces (spheres, cones, tori, freeform) return `false`.
pub fn edge_on(face: &Face, direction: impl VectorLike) -> Result<bool> {
    if face.is_null() || face.is_empty() {
        return Ok(false);
    }
    let dir = direction
        .to_vector()
        .try_normalized()
        .map_err(|_| B123dError::invalid_geometry("edge_on direction must be non-zero"))?;

    if face.is_planar()? {
        let normal = face.normal_at(0.5, 0.5)?;
        return Ok(normal.dot(dir).abs() < TOLERANCE);
    }

    match face.geom_type()? {
        GeomType::Cylinder | GeomType::Extrusion => {
            for u in [0.15, 0.45, 0.75] {
                for v in [0.25, 0.75] {
                    if let Ok(normal) = face.normal_at(u, v) {
                        if normal.dot(dir).abs() >= TOLERANCE {
                            return Ok(false);
                        }
                    }
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Returns `true` if `face`'s normal turns through the viewing direction
/// (takes both positive and negative dot products beyond [`GRAZING`]).
///
/// Mirrors upstream `_normal_turns_through`. Planar faces never turn.
/// Degenerate boundary edges (poles) are excluded from anchor sampling.
pub fn normal_turns_through(face: &Face, viewer: &Viewer) -> Result<bool> {
    if face.is_null() || face.is_planar()? {
        return Ok(false);
    }

    let poles = degenerate_edge_points(face)?;
    let is_pole = |pt: Vector| poles.iter().any(|p| (pt - *p).length() < TOLERANCE);

    let mut has_pos = false;
    let mut has_neg = false;
    let record = |normal: Vector, point: Vector, pos: &mut bool, neg: &mut bool| -> Result<()> {
        let along = normal.dot(viewer.direction_at(point)?);
        if along > GRAZING {
            *pos = true;
        } else if along < -GRAZING {
            *neg = true;
        }
        Ok(())
    };

    // Sample interior center.
    if let Ok(center) = interior_point(face) {
        if !is_pole(center) {
            if let Ok(n) = face.normal_at_point(center) {
                record(n, center, &mut has_pos, &mut has_neg)?;
            }
        }
    }

    // Sample non-degenerate boundary edge anchors.
    for edge in face.edges()? {
        for t in [0.0, 0.5, 1.0] {
            if let Ok(pt) = edge.position_at(t, PositionMode::Parameter) {
                if !is_pole(pt) {
                    if let Ok(n) = face.normal_at_point(pt) {
                        record(n, pt, &mut has_pos, &mut has_neg)?;
                    }
                }
            }
        }
        if has_pos && has_neg {
            return Ok(true);
        }
    }

    // Sample an interior UV grid.
    let steps = 9;
    for iu in 0..steps {
        let u = (iu as f64 + 0.5) / (steps as f64);
        for iv in 0..steps {
            let v = (iv as f64 + 0.5) / (steps as f64);
            if face.is_inside_uv(u, v, TOLERANCE).unwrap_or(false) {
                if let (Ok(pt), Ok(n)) = (face.position_at(u, v), face.normal_at(u, v)) {
                    if !is_pole(pt) {
                        record(n, pt, &mut has_pos, &mut has_neg)?;
                    }
                }
            }
            if has_pos && has_neg {
                return Ok(true);
            }
        }
    }

    Ok(has_pos && has_neg)
}

/// Return the contour / silhouette edges of a single `face` lifted back onto
/// the face's world projection plane, dropping any edges lying along existing
/// boundary edges of `face`.
pub fn silhouette_edges(face: &Face, viewer: &Viewer) -> Result<ShapeList<Edge>> {
    if face.is_planar()? {
        return Ok(ShapeList::new());
    }
    let opts = SilhouetteOptions {
        include_sharp: false,
        include_smooth: false,
        include_sewn: false,
        include_outline: true,
        include_iso: false,
        join_wires: false,
        ..SilhouetteOptions::default()
    };
    let result = extract_silhouette(&face.0, viewer, &opts)?;
    let lifted = map_edges_to_plane(
        &result.visible_outline,
        &Plane::XY,
        &result.projection_plane,
    )?;
    let mut all = lifted.into_vec();
    let hidden_lifted =
        map_edges_to_plane(&result.hidden_outline, &Plane::XY, &result.projection_plane)?;
    all.extend(hidden_lifted);
    let deduped = dedup_edges(&all, opts.dedup_tolerance)?;
    off_the_boundary(face, &deduped)
}

/// Filter `edges` to retain only those that do not run along an existing
/// boundary edge of `face`.
///
/// Mirrors upstream `_off_the_boundary`.
pub fn off_the_boundary(face: &Face, edges: &[Edge]) -> Result<ShapeList<Edge>> {
    let boundary = face.edges()?;
    if boundary.is_empty() {
        return Ok(ShapeList::from(edges.to_vec()));
    }
    let mut kept = Vec::new();
    for edge in edges {
        let mut on_boundary = true;
        for t in [0.0, 0.5, 1.0] {
            let pt = edge.position_at(t, PositionMode::Parameter)?;
            let mut min_dist = f64::INFINITY;
            for b in &boundary {
                let d = b.distance_to_point(pt)?;
                if d < min_dist {
                    min_dist = d;
                }
            }
            if min_dist >= TOLERANCE {
                on_boundary = false;
                break;
            }
        }
        if !on_boundary {
            kept.push(edge.clone());
        }
    }
    Ok(ShapeList::from(kept))
}

/// Split `shape` along the silhouette contours of its curved faces where the
/// surface normal turns through `viewer`'s direction.
///
/// Planar shapes (such as boxes) return `(shape.clone(), history)` unchanged.
pub fn split_by_silhouette(
    shape: &impl ShapeInput,
    viewer: &Viewer,
) -> Result<(Shape, ShapeHistory)> {
    let src = shape.as_shape();
    if src.is_null() || src.is_empty() {
        return Err(B123dError::NullShape);
    }

    let face_shapes = extract_subshapes(src, ShapeType::Face)?;
    let mut tools = Vec::new();
    for fs in face_shapes {
        if let Ok(face) = Face::try_from(fs) {
            if normal_turns_through(&face, viewer)? {
                let edges = silhouette_edges(&face, viewer)?;
                tools.extend(edges.into_iter().map(|e| e.0));
            }
        }
    }

    if tools.is_empty() {
        return Ok((
            src.clone(),
            ShapeHistory::empty().with_inputs(vec![src.clone()], Vec::new()),
        ));
    }

    let args_comp = pack_shapes_to_compound([src])?;
    let tools_comp = pack_shapes_to_compound(&tools)?;
    let opts = default_bool_opts(None, true, false);
    let raw = brep_algo::ffi::brep_splitter(&args_comp, &tools_comp, &opts)
        .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
    let algo_res = AlgoResult::from_raw(raw);
    let result = if algo_res.shape.is_null() {
        src.clone()
    } else {
        unwrap_compound(Shape::from_raw(algo_res.shape))?
    };
    let history = ShapeHistory::from_raw(algo_res.history).with_inputs(vec![src.clone()], tools);
    Ok((result, history))
}

/// Keep faces looking toward `viewer` (normal has a component opposing the
/// viewing direction beyond [`GRAZING`]).
///
/// Curved faces are judged across a `3×3` UV grid where the normal aligns most
/// closely with the viewing direction, matching upstream `front_facing`.
pub fn front_facing(faces: &[Face], viewer: &Viewer) -> Result<ShapeList<Face>> {
    let mut kept = Vec::new();
    for face in faces {
        if face.is_null() || face.is_empty() {
            continue;
        }
        let center = interior_point(face)?;
        let mut most = face
            .normal_at_point(center)?
            .dot(viewer.direction_at(center)?);
        if !face.is_planar()? {
            for u in [0.2, 0.5, 0.8] {
                for v in [0.2, 0.5, 0.8] {
                    if face.is_inside_uv(u, v, TOLERANCE).unwrap_or(false) {
                        if let (Ok(pt), Ok(n)) = (face.position_at(u, v), face.normal_at(u, v)) {
                            let along = n.dot(viewer.direction_at(pt)?);
                            if along.abs() > most.abs() {
                                most = along;
                            }
                        }
                    }
                }
            }
        }
        if most < -GRAZING {
            kept.push(face.clone());
        }
    }
    Ok(ShapeList::from(kept))
}

/// Alias matching upstream `front_facing_fragments`.
#[inline]
pub fn front_facing_fragments(faces: &[Face], viewer: &Viewer) -> Result<ShapeList<Face>> {
    front_facing(faces, viewer)
}

/// Faces of `shape`, split along its silhouette, that look toward `viewer`.
pub fn visible_faces(shape: &impl ShapeInput, viewer: &Viewer) -> Result<ShapeList<Face>> {
    let (split, _) = split_by_silhouette(shape, viewer)?;
    let faces = extract_subshapes(&split, ShapeType::Face)?
        .into_iter()
        .filter_map(|s| Face::try_from(s).ok())
        .collect::<Vec<_>>();
    front_facing(&faces, viewer)
}

/// Compute the planar shadow cast by `shape` onto `plane` along the plane's
/// normal pointing from `shape`'s side toward `plane`.
///
/// Uses HLR projection onto `plane` and builds closed planar faces from the
/// resulting outline wires when possible. Falls back to projecting front-facing
/// planar faces via extrusion intersection onto a backing screen.
pub fn silhouette_on_plane(shape: &impl ShapeInput, plane: &Plane) -> Result<ShapeList<Face>> {
    let s = shape.as_shape();
    if s.is_null() || s.is_empty() {
        return Ok(ShapeList::new());
    }

    let bbox = BoundBox::from_bbox_data(
        topo_ds::shape_bounding_box(s.as_occt(), false, 0.0).map_err(B123dError::occt)?,
    );
    if bbox.is_void {
        return Ok(ShapeList::new());
    }

    let above = plane.to_local_coords(bbox.center()).z >= 0.0;
    let direction = if above { -plane.z_dir } else { plane.z_dir };
    let viewer = Viewer::along(direction)?;
    let front = visible_faces(s, &viewer)?;
    if front.is_empty() {
        return Ok(ShapeList::new());
    }

    let (min_local, max_local) = local_bbox_extents(&bbox, plane);
    let depth = if above {
        min_local.z - 1.0
    } else {
        max_local.z + 1.0
    };
    let half_w = (max_local.x - min_local.x) + 1.0;
    let half_h = (max_local.y - min_local.y) + 1.0;
    let cx = 0.5 * (min_local.x + max_local.x);
    let cy = 0.5 * (min_local.y + max_local.y);

    let screen_origin = plane.from_local_coords(Vector::new(cx, cy, depth));
    let screen_surf = geom::geom_make_plane(
        screen_origin.to_array(),
        plane.z_dir.to_array(),
        plane.x_dir.to_array(),
    )
    .map_err(B123dError::occt)?;
    let screen_raw = brep_builder::make_face_from_surface(
        &screen_surf,
        -half_w,
        half_w,
        -half_h,
        half_h,
        TOLERANCE,
    )
    .map_err(B123dError::occt)?;
    let screen = Shape::from_raw(screen_raw);

    let reach = (max_local - min_local).length().max(1.0) * 2.0 + 10.0;
    let extrude_vec = direction * reach;

    let mut projected_faces: Vec<Face> = Vec::new();
    for fragment in &front {
        if edge_on(fragment, direction)? {
            continue;
        }
        let col_raw = brep_builder::make_prism(fragment.as_occt(), &extrude_vec.to_array(), true)
            .map_err(B123dError::occt)?;
        let col = Shape::from_raw(col_raw);
        let common = screen.common(&col)?;
        for fshape in extract_subshapes(&common, ShapeType::Face)? {
            if let Ok(face) = Face::try_from(fshape) {
                if face.area().unwrap_or(0.0) > TOLERANCE {
                    projected_faces.push(face);
                }
            }
        }
    }

    if projected_faces.is_empty() {
        return Ok(ShapeList::new());
    }

    let fused = if projected_faces.len() > 1 {
        let rest: Vec<&Shape> = projected_faces[1..].iter().map(|f| &f.0).collect();
        clean_if_enabled(projected_faces[0].0.fuse_many(rest)?)?
    } else {
        projected_faces[0].0.clone()
    };

    let shift = plane.z_dir * (-depth);
    let shift_trsf = gp::ffi::gp_trsf_from_translation(shift.x, shift.y, shift.z);
    let moved_raw = brep_builder::transform_shape(fused.as_occt(), &shift_trsf.m, true)
        .map_err(B123dError::occt)?;
    let moved = Shape::from_raw(moved_raw);

    let result_faces = extract_subshapes(&moved, ShapeType::Face)?
        .into_iter()
        .filter_map(|fs| Face::try_from(fs).ok())
        .collect::<Vec<_>>();
    Ok(ShapeList::from(result_faces))
}

/// Project a single `face`'s shadow onto `screen` along `direction`.
///
/// Mirrors upstream `face_shadow`.
pub fn face_shadow(
    face: &Face,
    screen: &Face,
    direction: impl VectorLike,
) -> Result<ShapeList<Face>> {
    let dir = direction
        .to_vector()
        .try_normalized()
        .map_err(|_| B123dError::invalid_geometry("face_shadow direction must be non-zero"))?;
    let fragments = if face.is_planar()? {
        vec![face.clone()]
    } else {
        let (split, _) = split_by_silhouette(&face.0, &Viewer::along(dir)?)?;
        extract_subshapes(&split, ShapeType::Face)?
            .into_iter()
            .filter_map(|s| Face::try_from(s).ok())
            .collect()
    };

    let screen_bbox = screen.bounding_box(false, 0.0)?;
    let face_bbox = face.bounding_box(false, 0.0)?;
    let reach = (screen_bbox.diagonal().max(face_bbox.diagonal())).max(1.0)
        + (screen_bbox.center() - face_bbox.center()).length()
        + 10.0;
    let extrude_vec = dir * reach;

    let mut shadows = Vec::new();
    for frag in &fragments {
        if edge_on(frag, dir)? {
            continue;
        }
        let col_raw = brep_builder::make_prism(frag.as_occt(), &extrude_vec.to_array(), true)
            .map_err(B123dError::occt)?;
        let col = Shape::from_raw(col_raw);
        let hit = screen.0.common(&col)?;
        for fs in extract_subshapes(&hit, ShapeType::Face)? {
            if let Ok(f) = Face::try_from(fs) {
                if f.area().unwrap_or(0.0) > TOLERANCE {
                    shadows.push(f);
                }
            }
        }
    }

    if shadows.len() > 1 {
        let rest: Vec<&Shape> = shadows[1..].iter().map(|f| &f.0).collect();
        let fused = clean_if_enabled(shadows[0].0.fuse_many(rest)?)?;
        let faces: Vec<Face> = extract_subshapes(&fused, ShapeType::Face)?
            .into_iter()
            .filter_map(|s| Face::try_from(s).ok())
            .collect();
        Ok(ShapeList::from(faces))
    } else {
        Ok(ShapeList::from(shadows))
    }
}

/// Project an [`Edge`]'s shadow onto `plane` along `direction`.
///
/// Mirrors upstream `curve_shadow`:
/// - Curves parallel to `direction` (or collapsing below [`TOLERANCE`]) return
///   an empty `Vec`.
/// - Straight line shadows are canonicalized so their endpoints sort ascending
///   in the plane's `(x, y)` coordinates quantized to [`TOLERANCE`].
pub fn curve_shadow(edge: &Edge, plane: &Plane, direction: impl VectorLike) -> Result<Vec<Edge>> {
    let dir = direction
        .to_vector()
        .try_normalized()
        .map_err(|_| B123dError::invalid_geometry("curve_shadow direction must be non-zero"))?;
    let denom = dir.dot(plane.z_dir);
    if denom.abs() < TOLERANCE {
        return Err(B123dError::invalid_geometry(
            "curve_shadow direction is parallel to the projection plane",
        ));
    }

    let project_pt = |p: Vector| -> Vector {
        let dist = (p - plane.origin).dot(plane.z_dir) / denom;
        p - dir * dist
    };

    if edge.geom_type()? == GeomType::Line {
        let mut p0 = project_pt(edge.start_point()?);
        let mut p1 = project_pt(edge.end_point()?);
        if (p1 - p0).length() < TOLERANCE {
            return Ok(Vec::new());
        }
        let k0 = ordered_in_plane(plane.to_local_coords(p0));
        let k1 = ordered_in_plane(plane.to_local_coords(p1));
        if k1 < k0 {
            std::mem::swap(&mut p0, &mut p1);
        }
        let raw = brep_builder::make_edge_two_pts(&p0.to_array(), &p1.to_array())
            .map_err(B123dError::occt)?;
        return Ok(vec![Edge::from_raw_checked(raw)?]);
    }

    let samples = edge.sample_points(33)?;
    let mut pts_xyz = Vec::with_capacity(samples.len() * 3);
    let mut min_p = Vector::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max_p = Vector::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in samples {
        let proj = project_pt(p);
        min_p = Vector::new(
            min_p.x.min(proj.x),
            min_p.y.min(proj.y),
            min_p.z.min(proj.z),
        );
        max_p = Vector::new(
            max_p.x.max(proj.x),
            max_p.y.max(proj.y),
            max_p.z.max(proj.z),
        );
        pts_xyz.push(proj.x);
        pts_xyz.push(proj.y);
        pts_xyz.push(proj.z);
    }
    if (max_p - min_p).length() < TOLERANCE {
        return Ok(Vec::new());
    }

    let curve =
        geom::geom_points_to_bspline(&pts_xyz, 1, 8, TOLERANCE).map_err(B123dError::occt)?;
    let u1 = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
    let u2 = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;
    let raw = brep_builder::make_edge_from_curve(&curve, u1, u2).map_err(B123dError::occt)?;
    let shadow = Edge::from_raw_checked(raw)?;
    if shadow.length()? < TOLERANCE {
        Ok(Vec::new())
    } else {
        Ok(vec![shadow])
    }
}

/// Regions of `target` covered by sweeping `profile` along `direction` that
/// are not occluded by another front-facing region, ordered nearest-first.
///
/// Mirrors upstream `visible_regions`.
pub fn visible_regions(
    profile: &Face,
    target: &impl ShapeInput,
    direction: impl VectorLike,
) -> Result<ShapeList<Face>> {
    let viewer = Viewer::along(direction)?;
    let dir = match viewer {
        Viewer::Parallel { direction } => direction,
        Viewer::Perspective { .. } => unreachable!(),
    };
    let front = visible_faces(target, &viewer)?;
    if front.is_empty() {
        return Ok(ShapeList::new());
    }

    let front_comp = make_compound_from_shapes(front.iter())?;
    let reach = max_combined_dimension(&profile.0, target.as_shape())?;
    let col_raw = brep_builder::make_prism(profile.as_occt(), &(dir * reach).to_array(), true)
        .map_err(B123dError::occt)?;
    let col = Shape::from_raw(col_raw);
    let common = front_comp.common(&col)?;

    let mut hit_faces = Vec::new();
    for fs in extract_subshapes(&common, ShapeType::Face)? {
        if let Ok(face) = Face::try_from(fs) {
            if !edge_on(&face, dir)? && face.area().unwrap_or(0.0) > TOLERANCE {
                hit_faces.push(face);
            }
        }
    }
    if hit_faces.is_empty() {
        return Ok(ShapeList::new());
    }

    let shadows: Vec<Shape> = hit_faces
        .iter()
        .map(|f| {
            brep_builder::make_prism(f.as_occt(), &(dir * reach).to_array(), true)
                .map(Shape::from_raw)
                .map_err(B123dError::occt)
        })
        .collect::<Result<_>>()?;

    let mut kept = Vec::new();
    for (idx, face) in hit_faces.iter().enumerate() {
        let others: Vec<&Shape> = shadows
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (i != idx).then_some(s))
            .collect();
        let remain = if others.is_empty() {
            face.0.clone()
        } else {
            face.0.cut_many(others)?
        };
        for piece in extract_subshapes(&remain, ShapeType::Face)? {
            if let Ok(f) = Face::try_from(piece) {
                if f.area().unwrap_or(0.0) > TOLERANCE {
                    kept.push(f);
                }
            }
        }
    }

    let origin = profile.center_of_mass()?;
    kept.sort_by(|a, b| {
        let da = (a.center_of_mass().unwrap_or(origin) - origin).dot(dir);
        let db = (b.center_of_mass().unwrap_or(origin) - origin).dot(dir);
        da.total_cmp(&db)
    });
    Ok(ShapeList::from(kept))
}

/// Projection of `curve` onto the parts of `target` visible from behind
/// `curve` along `direction`, returning joined [`Wire`]s.
///
/// Mirrors upstream `visible_curves`.
pub fn visible_curves(
    curve: &Wire,
    target: &impl ShapeInput,
    direction: impl VectorLike,
) -> Result<ShapeList<Wire>> {
    let viewer = Viewer::along(direction)?;
    let dir = match viewer {
        Viewer::Parallel { direction } => direction,
        Viewer::Perspective { .. } => unreachable!(),
    };
    let front = visible_faces(target, &viewer)?;
    if front.is_empty() {
        return Ok(ShapeList::new());
    }

    let reach = max_combined_dimension(&curve.0, target.as_shape())?;
    let curve_center = curve.center(b123d_core::enums::CenterOf::Mass)?;
    let swept_raw = brep_builder::make_prism(curve.as_occt(), &(dir * reach).to_array(), true)
        .map_err(B123dError::occt)?;
    let swept = Shape::from_raw(swept_raw);

    let shadows: Vec<Shape> = front
        .iter()
        .map(|f| {
            brep_builder::make_prism(f.as_occt(), &(dir * reach).to_array(), true)
                .map(Shape::from_raw)
                .map_err(B123dError::occt)
        })
        .collect::<Result<_>>()?;

    let mut kept_edges = Vec::new();
    for (idx, face) in front.iter().enumerate() {
        let sec = face.0.section(&swept)?;
        let sec_edges = extract_subshapes(&sec, ShapeType::Edge)?;
        let others: Vec<&Shape> = shadows
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (i != idx).then_some(s))
            .collect();
        for es in sec_edges {
            let Ok(edge) = Edge::try_from(es) else {
                continue;
            };
            let mid = edge.position_at(0.5, PositionMode::Parameter)?;
            if (mid - curve_center).dot(dir) < -TOLERANCE {
                continue;
            }
            let remain = if others.is_empty() {
                edge.0.clone()
            } else {
                edge.0.cut_many(&others)?
            };
            for piece in unpack_compound(&remain)? {
                if let Ok(pe) = Edge::try_from(piece) {
                    if pe.length().unwrap_or(0.0) > TOLERANCE {
                        kept_edges.push(pe);
                    }
                }
            }
        }
    }

    if kept_edges.is_empty() {
        return Ok(ShapeList::new());
    }
    let deduped = dedup_edges(&kept_edges, DEFAULT_JOIN_TOL)?;
    join_edges_into_wires(&deduped, DEFAULT_JOIN_TOL)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct EdgeSignature {
    geom_type: GeomType,
    length: f64,
    start: Vector,
    mid: Vector,
    end: Vector,
}

impl EdgeSignature {
    fn from_edge(edge: &Edge) -> Result<Self> {
        let length = edge.length().unwrap_or(0.0);
        let geom_type = edge.geom_type().unwrap_or(GeomType::Other);
        let start = edge.start_point()?;
        let end = edge.end_point()?;
        let mid = edge
            .position_at(0.5, PositionMode::Parameter)
            .unwrap_or_else(|_| (start + end) * 0.5);
        Ok(Self {
            geom_type,
            length,
            start,
            mid,
            end,
        })
    }

    fn matches(&self, other: &Self, tol: f64) -> bool {
        if self.geom_type != other.geom_type {
            return false;
        }
        if (self.length - other.length).abs() > tol {
            return false;
        }
        if (self.mid - other.mid).length() > tol {
            return false;
        }
        let same_dir =
            (self.start - other.start).length() <= tol && (self.end - other.end).length() <= tol;
        let rev_dir =
            (self.start - other.end).length() <= tol && (self.end - other.start).length() <= tol;
        same_dir || rev_dir
    }
}

#[inline]
fn is_finite_vec(v: Vector) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn choose_camera_x_dir(z_dir: Vector, up_hint: Option<Vector>) -> Result<Vector> {
    let candidates = match up_hint {
        Some(up) => {
            if !is_finite_vec(up) {
                return Err(B123dError::invalid_argument(
                    "projection up vector must be finite",
                ));
            }
            vec![up, Vector::Z, Vector::Y, Vector::X]
        }
        None => vec![Vector::Z, Vector::Y, Vector::X],
    };

    for cand in candidates {
        if let Ok(unit_up) = cand.try_normalized() {
            let x_raw = unit_up.cross(z_dir);
            if x_raw.length() > 1e-6 {
                return Ok(x_raw.normalized());
            }
        }
    }
    Err(B123dError::invalid_geometry(
        "failed to construct orthonormal camera basis",
    ))
}

fn extract_hlr_bucket(
    compound_ptr: &UniquePtr<OcctShape>,
    min_edge_length: f64,
) -> Result<Vec<Edge>> {
    if compound_ptr.is_null() {
        return Ok(Vec::new());
    }
    let Some(compound) = compound_ptr.as_ref() else {
        return Ok(Vec::new());
    };
    if compound.is_null() {
        return Ok(Vec::new());
    }
    let explored = topo_ds::shape_explore(
        compound,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;

    let count = topo_ds::compound_nb_children(&explored);
    let mut edges = Vec::with_capacity(count);
    for idx in 0..count {
        let raw = topo_ds::compound_get_child(&explored, idx).map_err(B123dError::occt)?;
        if raw.is_null() {
            continue;
        }
        let len = geom::edge_length(&raw).unwrap_or(0.0);
        if len > min_edge_length {
            edges.push(Edge::from_raw(raw));
        }
    }
    Ok(edges)
}

fn find_connecting_edge(
    open: &[(Edge, Vector, Vector)],
    used: &[bool],
    target: Vector,
    tol: f64,
) -> Option<(usize, Vector)> {
    let mut best: Option<(usize, Vector, f64)> = None;
    for (idx, (_, p0, p1)) in open.iter().enumerate() {
        if used[idx] {
            continue;
        }
        let d0 = (*p0 - target).length();
        if d0 <= tol && best.is_none_or(|(_, _, bd)| d0 < bd) {
            best = Some((idx, *p1, d0));
        }
        let d1 = (*p1 - target).length();
        if d1 <= tol && best.is_none_or(|(_, _, bd)| d1 < bd) {
            best = Some((idx, *p0, d1));
        }
    }
    best.map(|(idx, next_end, _)| (idx, next_end))
}

fn plane_to_plane_matrix(from: &Plane, to: &Plane) -> Result<[f64; 16]> {
    let from_ax3 = Ax3Data {
        origin: from.origin.to_array(),
        z_dir: from.z_dir.to_array(),
        x_dir: from.x_dir.to_array(),
    };
    let to_ax3 = Ax3Data {
        origin: to.origin.to_array(),
        z_dir: to.z_dir.to_array(),
        x_dir: to.x_dir.to_array(),
    };
    let trsf = gp::ffi::gp_trsf_from_ax3_to_ax3(&from_ax3, &to_ax3).map_err(B123dError::occt)?;
    Ok(trsf.m)
}

fn sum_edge_lengths(edges: &[Edge]) -> Result<f64> {
    let mut total = 0.0;
    for edge in edges {
        total += edge.length()?;
    }
    Ok(total)
}

fn ordered_in_plane(local: Vector) -> (i64, i64) {
    (
        (local.x / TOLERANCE).round() as i64,
        (local.y / TOLERANCE).round() as i64,
    )
}

fn interior_point(face: &Face) -> Result<Vector> {
    if let Ok(com) = face.center_of_mass() {
        if face.is_inside_2d(com, TOLERANCE).unwrap_or(false) {
            return Ok(com);
        }
    }
    for u in [0.5, 0.25, 0.75, 0.33, 0.67] {
        for v in [0.5, 0.25, 0.75, 0.33, 0.67] {
            if face.is_inside_uv(u, v, TOLERANCE).unwrap_or(false) {
                if let Ok(pt) = face.position_at(u, v) {
                    return Ok(pt);
                }
            }
        }
    }
    face.center_of_mass()
}

fn degenerate_edge_points(face: &Face) -> Result<Vec<Vector>> {
    let mut poles = Vec::new();
    let edge_shapes = extract_subshapes(&face.0, ShapeType::Edge)?;
    for es in edge_shapes {
        let len = geom::edge_length(es.as_occt()).unwrap_or(0.0);
        if len <= TOLERANCE {
            if let Ok(verts) = extract_subshapes(&es, ShapeType::Vertex) {
                for v in verts {
                    if let Ok(pt) = topo_ds::vertex_point(v.as_occt()) {
                        poles.push(Vector::from(pt));
                    }
                }
            }
        }
    }
    Ok(poles)
}

fn local_bbox_extents(bbox: &BoundBox, plane: &Plane) -> (Vector, Vector) {
    let mut min_v = Vector::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max_v = Vector::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for x in [bbox.xmin, bbox.xmax] {
        for y in [bbox.ymin, bbox.ymax] {
            for z in [bbox.zmin, bbox.zmax] {
                let p = plane.to_local_coords(Vector::new(x, y, z));
                min_v = Vector::new(min_v.x.min(p.x), min_v.y.min(p.y), min_v.z.min(p.z));
                max_v = Vector::new(max_v.x.max(p.x), max_v.y.max(p.y), max_v.z.max(p.z));
            }
        }
    }
    (min_v, max_v)
}

fn max_combined_dimension(a: &Shape, b: &Shape) -> Result<f64> {
    let ba = BoundBox::from_bbox_data(
        topo_ds::shape_bounding_box(a.as_occt(), false, 0.0).map_err(B123dError::occt)?,
    );
    let bb = BoundBox::from_bbox_data(
        topo_ds::shape_bounding_box(b.as_occt(), false, 0.0).map_err(B123dError::occt)?,
    );
    let combined = ba.add_bbox(&bb);
    Ok(combined.diagonal().max(1.0) * 2.0 + 10.0)
}

// ---------------------------------------------------------------------------
// Unit tests (live OCCT 8.0.2 validation on Box & Cylinder)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::types::Solid;

    fn make_box(dx: f64, dy: f64, dz: f64) -> Solid {
        let raw = brep_builder::make_box(dx, dy, dz).expect("make_box");
        Solid::from_raw_checked(raw).expect("Solid")
    }

    fn make_cylinder(radius: f64, height: f64) -> Solid {
        let raw = brep_builder::make_cylinder(radius, height, 2.0 * PI).expect("make_cylinder");
        Solid::from_raw_checked(raw).expect("Solid")
    }

    #[test]
    fn viewer_validation_and_direction_at() {
        assert!(Viewer::along(Vector::ZERO).is_err());
        assert!(Viewer::at(Vector::new(f64::NAN, 0.0, 0.0)).is_err());

        let ortho = Viewer::along(Vector::new(2.0, 0.0, 0.0)).unwrap();
        assert!(ortho.is_parallel());
        assert!(!ortho.is_perspective());
        assert!(ortho
            .direction_at(Vector::new(5.0, 5.0, 5.0))
            .unwrap()
            .approx_eq(Vector::X, 1e-9));

        let persp = Viewer::at(Vector::new(0.0, 0.0, 10.0)).unwrap();
        assert!(persp.is_perspective());
        assert!(persp
            .direction_at(Vector::ZERO)
            .unwrap()
            .approx_eq(Vector::new(0.0, 0.0, -1.0), 1e-9));
        assert!(persp.direction_at(Vector::new(0.0, 0.0, 10.0)).is_err());
    }

    #[test]
    fn box_orthographic_silhouette_and_wires() {
        let b = make_box(10.0, 10.0, 10.0);
        // Looking straight down -Z: top square (4 visible edges, 40 mm),
        // bottom square occluded (4 hidden edges or vertical collapsed).
        let res = extract_silhouette_orthographic(&b.0, Vector::new(0.0, 0.0, -1.0)).unwrap();
        assert!(!res.is_empty());
        assert_eq!(res.visible_edges.len(), 4);
        assert!((res.total_visible_length().unwrap() - 40.0).abs() < 1e-4);
        assert_eq!(res.visible_wires.len(), 1);
        assert!(res.visible_wires[0].is_closed().unwrap());

        // Isometric view: 9 visible sharp edges, 3 hidden sharp edges.
        let iso = extract_silhouette_orthographic(&b.0, Vector::new(-1.0, -1.0, -1.0)).unwrap();
        assert_eq!(iso.visible_sharp.len(), 9);
        assert_eq!(iso.hidden_sharp.len(), 3);
        assert!(!iso.visible_wires.is_empty());
    }

    #[test]
    fn box_perspective_silhouette_and_plane_mapping() {
        let b = make_box(10.0, 10.0, 10.0);
        let res =
            extract_silhouette_perspective(&b.0, Vector::new(40.0, 35.0, 30.0), None).unwrap();
        assert!(!res.is_empty());
        assert!(!res.visible_edges.is_empty());
        assert!(!res.hidden_edges.is_empty());

        let mapped = res.map_to_plane(&Plane::XZ).unwrap();
        assert_eq!(mapped.visible_edges.len(), res.visible_edges.len());
        for edge in &mapped.visible_edges {
            let p = edge.start_point().unwrap();
            assert!(
                p.y.abs() < 1e-5,
                "mapped edge should lie on Plane::XZ (y=0), got {p:?}"
            );
        }
    }

    #[test]
    fn cylinder_silhouette_outline_orthographic_and_perspective() {
        let cyl = make_cylinder(5.0, 20.0);
        // Side view along +X: HLR produces silhouette outline lines on the cylinder side.
        let side = extract_silhouette_orthographic(&cyl.0, Vector::new(1.0, 0.5, 0.0)).unwrap();
        assert!(!side.is_empty());
        assert!(
            side.visible_outline.len() >= 2,
            "expected >= 2 visible outline lines on cylinder side view, got {}",
            side.visible_outline.len()
        );
        assert!(side.total_visible_length().unwrap() > 40.0);
        assert!(!side.visible_wires.is_empty());

        // Top view along -Z: circular silhouette of circumference 2*pi*5.
        let top = extract_silhouette_orthographic(&cyl.0, Vector::new(0.0, 0.0, -1.0)).unwrap();
        assert!(!top.visible_edges.is_empty());
        let expected_circ = 2.0 * PI * 5.0;
        let vis_len = top.total_visible_length().unwrap();
        assert!(
            (vis_len - expected_circ).abs() < 0.1,
            "expected visible length ~{expected_circ}, got {vis_len}"
        );

        // Perspective oblique view shows outline edges.
        let persp =
            extract_silhouette_perspective(&cyl.0, Vector::new(35.0, 15.0, 20.0), Some(30.0))
                .unwrap();
        assert!(!persp.visible_edges.is_empty());
        assert!(persp.visible_outline.len() + persp.hidden_outline.len() >= 2);
    }

    #[test]
    fn edge_dedup_eliminates_reversed_duplicates() {
        let e1 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[10.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let e2 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[10.0, 0.0, 0.0], &[0.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let e3 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[10.0, 0.0, 0.0], &[10.0, 5.0, 0.0]).unwrap(),
        )
        .unwrap();
        let deduped = dedup_edges(&[e1, e2, e3], 1e-5).unwrap();
        assert_eq!(deduped.len(), 2);

        let wires = join_edges_into_wires(&deduped, 1e-5).unwrap();
        assert_eq!(wires.len(), 1);
        assert!((wires[0].length().unwrap() - 15.0).abs() < 1e-6);
    }

    #[test]
    fn box_front_facing_and_silhouette_on_plane() {
        let b = make_box(10.0, 10.0, 10.0);
        let viewer = Viewer::along(Vector::new(-1.0, -1.0, -1.0)).unwrap();
        let (split, _) = split_by_silhouette(&b.0, &viewer).unwrap();
        let faces: Vec<Face> = extract_subshapes(&split, ShapeType::Face)
            .unwrap()
            .into_iter()
            .map(|s| Face::try_from(s).unwrap())
            .collect();
        assert_eq!(faces.len(), 6);
        let front = front_facing(&faces, &viewer).unwrap();
        assert_eq!(front.len(), 3);
        let total_area: f64 = front.iter().map(|f| f.area().unwrap()).sum();
        assert!((total_area - 300.0).abs() < 1e-4);

        let shadow = silhouette_on_plane(&b.0, &Plane::XY).unwrap();
        assert!(!shadow.is_empty());
        let shadow_area: f64 = shadow.iter().map(|f| f.area().unwrap()).sum();
        assert!(
            (shadow_area - 100.0).abs() < 1e-3,
            "expected box XY shadow area 100, got {shadow_area}"
        );
    }

    #[test]
    fn cylinder_edge_on_and_normal_turns_through() {
        let cyl = make_cylinder(5.0, 20.0);
        let cyl_face = extract_subshapes(&cyl.0, ShapeType::Face)
            .unwrap()
            .into_iter()
            .filter_map(|s| Face::try_from(s).ok())
            .find(|f| f.geom_type().ok() == Some(GeomType::Cylinder))
            .expect("cylinder side face");

        assert!(edge_on(&cyl_face, Vector::Z).unwrap());
        assert!(!edge_on(&cyl_face, Vector::X).unwrap());

        assert!(normal_turns_through(&cyl_face, &Viewer::along(Vector::X).unwrap()).unwrap());
        assert!(!normal_turns_through(&cyl_face, &Viewer::along(Vector::Z).unwrap()).unwrap());
    }

    #[test]
    fn curve_shadow_projects_and_sorts_line() {
        let edge = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[5.0, 2.0, 10.0], &[0.0, 2.0, 4.0]).unwrap(),
        )
        .unwrap();
        let shadows = curve_shadow(&edge, &Plane::XY, Vector::new(0.0, 0.0, -1.0)).unwrap();
        assert_eq!(shadows.len(), 1);
        assert!((shadows[0].length().unwrap() - 5.0).abs() < 1e-6);
        assert!(shadows[0].start_point().unwrap().x < shadows[0].end_point().unwrap().x);
    }
}
