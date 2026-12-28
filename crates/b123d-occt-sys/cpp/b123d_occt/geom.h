#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "rust/cxx.h"

#include "b123d_occt/common.h"

namespace b123d::occt {

// Shared cxx bridge structs defined in b123d-occt-sys/src/geom.rs.h.
struct CurveD1;
struct CurveD2;
struct ProjectCurveResult;
struct ProjectSurfaceResult;

// ---------------------------------------------------------------------------
// Curve / surface extraction from topological edges and faces
// ---------------------------------------------------------------------------

/// Extracts the 3D `Geom_Curve` of an edge (transformed by the edge's
/// `TopLoc_Location`).
std::unique_ptr<OcctGeomCurve> edge_geom_curve(const OcctShape& edge);

/// Extracts the `Geom_Surface` of a face (transformed by the face's
/// `TopLoc_Location`).
std::unique_ptr<OcctGeomSurface> face_geom_surface(const OcctShape& face);

/// Returns `[first_param, last_param]` for an edge via `BRepAdaptor_Curve`.
std::array<double, 2> edge_curve_bounds(const OcctShape& edge);

/// Returns the `GeomAbs_CurveType` discriminant of an edge.
std::int32_t edge_curve_type(const OcctShape& edge);

/// Returns the `GeomAbs_SurfaceType` discriminant of a face.
std::int32_t face_surface_type(const OcctShape& face);

/// Returns the arc length of an edge via `GCPnts_AbscissaPoint::Length`.
double edge_length(const OcctShape& edge);

// ---------------------------------------------------------------------------
// Curve evaluation
// ---------------------------------------------------------------------------

/// Evaluates a `Geom_Curve` at parameter `u` via `EvalD0`.
std::array<double, 3> geom_curve_value(const OcctGeomCurve& c, double u);

/// Evaluates a `Geom_Curve` position and first derivative at parameter `u`
/// via `EvalD1`.
CurveD1 geom_curve_d1(const OcctGeomCurve& c, double u);

/// Evaluates a `Geom_Curve` position, first derivative, and second derivative
/// at parameter `u` via `EvalD2`.
CurveD2 geom_curve_d2(const OcctGeomCurve& c, double u);

/// Returns the signed/unsigned curvature magnitude of a `Geom_Curve` at
/// parameter `u` via `GeomLProp_CLProps`.
double geom_curve_curvature(const OcctGeomCurve& c, double u);

/// Returns `Geom_Curve::FirstParameter()`.
double geom_curve_first_param(const OcctGeomCurve& c);

/// Returns `Geom_Curve::LastParameter()`.
double geom_curve_last_param(const OcctGeomCurve& c);

/// Returns `Geom_Curve::IsClosed()`.
bool geom_curve_is_closed(const OcctGeomCurve& c);

/// Returns `Geom_Curve::IsPeriodic()`.
bool geom_curve_is_periodic(const OcctGeomCurve& c);

/// Returns the total arc length of a bounded `Geom_Curve` via
/// `GCPnts_AbscissaPoint::Length`.
double geom_curve_length(const OcctGeomCurve& c);

/// Returns the parameter at signed arc length `len` from starting parameter
/// `u0` on `c` via `GCPnts_AbscissaPoint`.
double geom_curve_param_at_length(
    const OcctGeomCurve& c,
    double len,
    double u0);

// ---------------------------------------------------------------------------
// Surface evaluation
// ---------------------------------------------------------------------------

/// Evaluates a `Geom_Surface` at `(u, v)` via `EvalD0`.
std::array<double, 3> geom_surface_value(
    const OcctGeomSurface& s,
    double u,
    double v);

/// Returns the unit surface normal at `(u, v)` via `GeomLProp_SLProps`.
std::array<double, 3> geom_surface_normal(
    const OcctGeomSurface& s,
    double u,
    double v);

/// Returns `[u1, u2, v1, v2]` from `Geom_Surface::Bounds`.
std::array<double, 4> geom_surface_bounds(const OcctGeomSurface& s);

// ---------------------------------------------------------------------------
// Projection
// ---------------------------------------------------------------------------

/// Projects a 3D point onto a `Geom_Curve` via `GeomAPI_ProjectPointOnCurve`.
ProjectCurveResult geom_project_point_on_curve(
    const OcctGeomCurve& c,
    std::array<double, 3> p);

/// Projects a 3D point onto a `Geom_Surface` via `GeomAPI_ProjectPointOnSurf`.
ProjectSurfaceResult geom_project_point_on_surface(
    const OcctGeomSurface& s,
    std::array<double, 3> p);

// ---------------------------------------------------------------------------
// Constructors and sampling
// ---------------------------------------------------------------------------

/// Constructs an infinite `Geom_Line` from `origin` and direction `dir`.
std::unique_ptr<OcctGeomCurve> geom_make_line(
    std::array<double, 3> origin,
    std::array<double, 3> dir);

/// Constructs a `Geom_Circle` in the local frame defined by `origin`,
/// `normal`, and `x_dir` with the given `radius`.
std::unique_ptr<OcctGeomCurve> geom_make_circle(
    std::array<double, 3> origin,
    std::array<double, 3> normal,
    std::array<double, 3> x_dir,
    double radius);

/// Constructs a `Geom_Ellipse` in the local frame defined by `origin`,
/// `normal`, and `x_dir` with the given `major_radius` and `minor_radius`.
std::unique_ptr<OcctGeomCurve> geom_make_ellipse(
    std::array<double, 3> origin,
    std::array<double, 3> normal,
    std::array<double, 3> x_dir,
    double major_radius,
    double minor_radius);

/// Constructs an infinite `Geom_Plane` in the local frame defined by `origin`,
/// `normal`, and `x_dir`.
std::unique_ptr<OcctGeomSurface> geom_make_plane(
    std::array<double, 3> origin,
    std::array<double, 3> normal,
    std::array<double, 3> x_dir);

/// Approximates a `Geom_BSplineCurve` through flat `[x, y, z, ...]` points
/// via `GeomAPI_PointsToBSpline` (`GeomAbs_C2` continuity).
std::unique_ptr<OcctGeomCurve> geom_points_to_bspline(
    rust::Slice<const double> pts_xyz,
    std::int32_t deg_min,
    std::int32_t deg_max,
    double tol);

/// Computes `n_pts` parameters uniformly spaced by arc length along `c` via
/// `GCPnts_UniformAbscissa`.
rust::Vec<double> geom_uniform_abscissa(
    const OcctGeomCurve& c,
    std::int32_t n_pts);

}  // namespace b123d::occt
