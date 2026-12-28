#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "rust/cxx.h"

#include "b123d_occt/common.h"

namespace b123d::occt {

// Shared cxx bridge structs defined in
// b123d-occt-sys/src/shape_clean_gordon.rs.h.
struct UnifyResult;
struct BSplineCurveData;
struct BSplineSurfaceData;

// ---------------------------------------------------------------------------
// Shape cleaning (ShapeUpgrade_UnifySameDomain)
// ---------------------------------------------------------------------------

/// Unifies contiguous same-domain edges and/or faces using OCCT's
/// `ShapeUpgrade_UnifySameDomain` with default linear/angular tolerances.
std::unique_ptr<OcctShape> shape_unify_same_domain(
    const OcctShape& s,
    bool unify_edges,
    bool unify_faces,
    bool concat_bsplines);

/// Unifies contiguous same-domain edges and/or faces with optional custom
/// linear/angular tolerances (non-positive values keep OCCT defaults) and
/// returns both the resulting shape and its `BRepTools_History`.
UnifyResult shape_unify_same_domain_with_history(
    const OcctShape& s,
    bool unify_edges,
    bool unify_faces,
    bool concat_bsplines,
    double linear_tol,
    double angular_tol);

// ---------------------------------------------------------------------------
// Gordon curve-network BSpline helpers
// ---------------------------------------------------------------------------

/// Converts any bounded `Geom_Curve` to a `Geom_BSplineCurve` via
/// `GeomConvert::CurveToBSplineCurve`.
std::unique_ptr<OcctGeomCurve> curve_to_bspline(const OcctGeomCurve& curve);

/// Extracts degree, periodicity, rationality, poles (flat xyz), weights,
/// knots, and multiplicities from a `Geom_BSplineCurve`.
BSplineCurveData bspline_curve_info(const OcctGeomCurve& curve);

/// Constructs a `Geom_BSplineCurve` from flat pole coordinates (`[x,y,z,...]`),
/// optional weights (empty slice => non-rational), distinct knots, and
/// multiplicities.
std::unique_ptr<OcctGeomCurve> make_bspline_curve(
    std::int32_t degree,
    rust::Slice<const double> poles_xyz,
    rust::Slice<const double> weights,
    rust::Slice<const double> knots,
    rust::Slice<const std::int32_t> mults,
    bool periodic);

/// Constructs a `Geom_BSplineSurface` from row-major `(u, v)` flat pole
/// coordinates (`[x,y,z,...]`), optional weights (empty slice => non-rational),
/// U/V distinct knots, and U/V multiplicities.
std::unique_ptr<OcctGeomSurface> make_bspline_surface(
    std::int32_t u_deg,
    std::int32_t v_deg,
    rust::Slice<const double> poles_xyz,
    rust::Slice<const double> weights,
    rust::Slice<const double> u_knots,
    rust::Slice<const double> v_knots,
    rust::Slice<const std::int32_t> u_mults,
    rust::Slice<const std::int32_t> v_mults,
    bool u_periodic,
    bool v_periodic);

/// Extracts degrees, periodicity, rationality, pole counts, row-major `(u, v)`
/// poles (flat xyz) and weights, U/V knots, and U/V multiplicities from a
/// `Geom_BSplineSurface`.
BSplineSurfaceData bspline_surface_info(const OcctGeomSurface& surface);

/// Returns a copy of a `Geom_BSplineCurve` with its degree elevated to
/// `new_degree`.
std::unique_ptr<OcctGeomCurve> bspline_curve_increase_degree(
    const OcctGeomCurve& curve,
    std::int32_t new_degree);

/// Returns a copy of a `Geom_BSplineCurve` with knot `u` inserted with
/// multiplicity `mult` (adding to existing multiplicity, matching OCCT's
/// `InsertKnot(u, mult, parametric_tol, Add=true)`).
std::unique_ptr<OcctGeomCurve> bspline_curve_insert_knot(
    const OcctGeomCurve& curve,
    double u,
    std::int32_t mult,
    double parametric_tol);

/// Evaluates a `Geom_Curve` (including `Geom_BSplineCurve`) at parameter `u`
/// using OCCT 8.0.2's `EvalD0`.
std::array<double, 3> bspline_curve_eval(const OcctGeomCurve& curve, double u);

/// Returns a reversed copy of a `Geom_Curve` (`Geom_Curve::Reversed()`).
std::unique_ptr<OcctGeomCurve> bspline_curve_reverse(
    const OcctGeomCurve& curve);

/// Linearly reparametrizes an ascending knot vector in-place onto
/// `[u_start, u_end]` via `BSplCLib::Reparametrize`.
void bspline_curve_reparametrize(
    rust::Vec<double>& knots,
    double u_start,
    double u_end);

}  // namespace b123d::occt
