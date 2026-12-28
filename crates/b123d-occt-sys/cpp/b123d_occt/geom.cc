#include "b123d_occt/geom.h"

#include "b123d-occt-sys/src/geom.rs.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRep_Tool.hxx>
#include <GCPnts_AbscissaPoint.hxx>
#include <GCPnts_UniformAbscissa.hxx>
#include <GeomAPI_PointsToBSpline.hxx>
#include <GeomAPI_ProjectPointOnCurve.hxx>
#include <GeomAPI_ProjectPointOnSurf.hxx>
#include <GeomAbs_Shape.hxx>
#include <GeomAdaptor_Curve.hxx>
#include <GeomLProp_CLProps.hxx>
#include <GeomLProp_SLProps.hxx>
#include <Geom_BSplineCurve.hxx>
#include <Geom_Circle.hxx>
#include <Geom_ConicalSurface.hxx>
#include <Geom_Curve.hxx>
#include <Geom_CylindricalSurface.hxx>
#include <Geom_Ellipse.hxx>
#include <Geom_Line.hxx>
#include <Geom_Plane.hxx>
#include <Geom_SphericalSurface.hxx>
#include <Geom_Surface.hxx>
#include <Geom_ToroidalSurface.hxx>
#include <NCollection_Array1.hxx>
#include <Precision.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <gp_Ax2.hxx>
#include <gp_Ax3.hxx>
#include <gp_Dir.hxx>
#include <gp_Pnt.hxx>
#include <gp_Vec.hxx>

namespace b123d::occt {

namespace {

inline std::array<double, 3> pnt_to_array(const gp_Pnt& p) {
  return {p.X(), p.Y(), p.Z()};
}

inline std::array<double, 3> vec_to_array(const gp_Vec& v) {
  return {v.X(), v.Y(), v.Z()};
}

inline std::array<double, 3> dir_to_array(const gp_Dir& d) {
  return {d.X(), d.Y(), d.Z()};
}

inline gp_Pnt array_to_pnt(const std::array<double, 3>& a) {
  return gp_Pnt(a[0], a[1], a[2]);
}

inline gp_Dir array_to_dir(const std::array<double, 3>& a) {
  return gp_Dir(a[0], a[1], a[2]);
}

TopoDS_Edge require_edge(const OcctShape& s, const char* fn_name) {
  if (s.shape.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null shape");
  }
  if (s.shape.ShapeType() != TopAbs_EDGE) {
    throw std::runtime_error(std::string(fn_name) + ": shape is not an edge");
  }
  return TopoDS::Edge(s.shape);
}

TopoDS_Face require_face(const OcctShape& s, const char* fn_name) {
  if (s.shape.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null shape");
  }
  if (s.shape.ShapeType() != TopAbs_FACE) {
    throw std::runtime_error(std::string(fn_name) + ": shape is not a face");
  }
  return TopoDS::Face(s.shape);
}

const occ::handle<Geom_Curve>& require_curve(
    const OcctGeomCurve& c,
    const char* fn_name) {
  if (c.curve.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null Geom_Curve");
  }
  return c.curve;
}

const occ::handle<Geom_Surface>& require_surface(
    const OcctGeomSurface& s,
    const char* fn_name) {
  if (s.surface.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null Geom_Surface");
  }
  return s.surface;
}

}  // namespace

// ---------------------------------------------------------------------------
// Curve / surface extraction from topological edges and faces
// ---------------------------------------------------------------------------

std::unique_ptr<OcctGeomCurve> edge_geom_curve(const OcctShape& edge) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Edge e = require_edge(edge, "edge_geom_curve");
  double first = 0.0;
  double last = 0.0;
  occ::handle<Geom_Curve> curve = BRep_Tool::Curve(e, first, last);
  if (curve.IsNull()) {
    throw std::runtime_error("edge_geom_curve: edge has no 3D curve");
  }
  return make_geom_curve(std::move(curve));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomSurface> face_geom_surface(const OcctShape& face) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Face f = require_face(face, "face_geom_surface");
  occ::handle<Geom_Surface> surface = BRep_Tool::Surface(f);
  if (surface.IsNull()) {
    throw std::runtime_error("face_geom_surface: face has no surface");
  }
  return make_geom_surface(std::move(surface));
  B123D_OCCT_TRY_END
}

std::array<double, 2> edge_curve_bounds(const OcctShape& edge) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Edge e = require_edge(edge, "edge_curve_bounds");
  BRepAdaptor_Curve adaptor(e);
  return {adaptor.FirstParameter(), adaptor.LastParameter()};
  B123D_OCCT_TRY_END
}

std::int32_t edge_curve_type(const OcctShape& edge) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Edge e = require_edge(edge, "edge_curve_type");
  BRepAdaptor_Curve adaptor(e);
  return static_cast<std::int32_t>(adaptor.GetType());
  B123D_OCCT_TRY_END
}

std::int32_t face_surface_type(const OcctShape& face) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Face f = require_face(face, "face_surface_type");
  BRepAdaptor_Surface adaptor(f);
  return static_cast<std::int32_t>(adaptor.GetType());
  B123D_OCCT_TRY_END
}

double edge_length(const OcctShape& edge) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Edge e = require_edge(edge, "edge_length");
  BRepAdaptor_Curve adaptor(e);
  return GCPnts_AbscissaPoint::Length(adaptor);
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Curve evaluation
// ---------------------------------------------------------------------------

std::array<double, 3> geom_curve_value(const OcctGeomCurve& c, double u) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Curve>& curve = require_curve(c, "geom_curve_value");
  return pnt_to_array(curve->EvalD0(u));
  B123D_OCCT_TRY_END
}

CurveD1 geom_curve_d1(const OcctGeomCurve& c, double u) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Curve>& curve = require_curve(c, "geom_curve_d1");
  const Geom_Curve::ResD1 res = curve->EvalD1(u);
  return CurveD1{pnt_to_array(res.Point), vec_to_array(res.D1)};
  B123D_OCCT_TRY_END
}

CurveD2 geom_curve_d2(const OcctGeomCurve& c, double u) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Curve>& curve = require_curve(c, "geom_curve_d2");
  const Geom_Curve::ResD2 res = curve->EvalD2(u);
  return CurveD2{
      pnt_to_array(res.Point),
      vec_to_array(res.D1),
      vec_to_array(res.D2),
  };
  B123D_OCCT_TRY_END
}

double geom_curve_curvature(const OcctGeomCurve& c, double u) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Curve>& curve =
      require_curve(c, "geom_curve_curvature");
  GeomLProp_CLProps props(curve, u, 2, Precision::Confusion());
  if (!props.IsTangentDefined()) {
    throw std::runtime_error(
        "geom_curve_curvature: tangent is undefined at parameter");
  }
  return props.Curvature();
  B123D_OCCT_TRY_END
}

double geom_curve_first_param(const OcctGeomCurve& c) {
  B123D_OCCT_TRY_BEGIN
  return require_curve(c, "geom_curve_first_param")->FirstParameter();
  B123D_OCCT_TRY_END
}

double geom_curve_last_param(const OcctGeomCurve& c) {
  B123D_OCCT_TRY_BEGIN
  return require_curve(c, "geom_curve_last_param")->LastParameter();
  B123D_OCCT_TRY_END
}

bool geom_curve_is_closed(const OcctGeomCurve& c) {
  B123D_OCCT_TRY_BEGIN
  return require_curve(c, "geom_curve_is_closed")->IsClosed();
  B123D_OCCT_TRY_END
}

bool geom_curve_is_periodic(const OcctGeomCurve& c) {
  B123D_OCCT_TRY_BEGIN
  return require_curve(c, "geom_curve_is_periodic")->IsPeriodic();
  B123D_OCCT_TRY_END
}

double geom_curve_length(const OcctGeomCurve& c) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Curve>& curve = require_curve(c, "geom_curve_length");
  GeomAdaptor_Curve adaptor(curve);
  return GCPnts_AbscissaPoint::Length(adaptor);
  B123D_OCCT_TRY_END
}

double geom_curve_param_at_length(
    const OcctGeomCurve& c,
    double len,
    double u0) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Curve>& curve =
      require_curve(c, "geom_curve_param_at_length");
  GeomAdaptor_Curve adaptor(curve);
  GCPnts_AbscissaPoint algo(adaptor, len, u0);
  if (!algo.IsDone()) {
    throw std::runtime_error(
        "geom_curve_param_at_length: failed to compute abscissa parameter");
  }
  return algo.Parameter();
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Surface evaluation
// ---------------------------------------------------------------------------

std::array<double, 3> geom_surface_value(
    const OcctGeomSurface& s,
    double u,
    double v) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Surface>& surface =
      require_surface(s, "geom_surface_value");
  return pnt_to_array(surface->EvalD0(u, v));
  B123D_OCCT_TRY_END
}

std::array<double, 3> geom_surface_normal(
    const OcctGeomSurface& s,
    double u,
    double v) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Surface>& surface =
      require_surface(s, "geom_surface_normal");
  GeomLProp_SLProps props(surface, u, v, 1, Precision::Confusion());
  if (!props.IsNormalDefined()) {
    throw std::runtime_error(
        "geom_surface_normal: normal is undefined at (u, v)");
  }
  return dir_to_array(props.Normal());
  B123D_OCCT_TRY_END
}

std::array<double, 4> geom_surface_bounds(const OcctGeomSurface& s) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Surface>& surface =
      require_surface(s, "geom_surface_bounds");
  double u1 = 0.0;
  double u2 = 0.0;
  double v1 = 0.0;
  double v2 = 0.0;
  surface->Bounds(u1, u2, v1, v2);
  return {u1, u2, v1, v2};
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Projection
// ---------------------------------------------------------------------------

ProjectCurveResult geom_project_point_on_curve(
    const OcctGeomCurve& c,
    std::array<double, 3> p) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Curve>& curve =
      require_curve(c, "geom_project_point_on_curve");
  GeomAPI_ProjectPointOnCurve proj(array_to_pnt(p), curve);
  if (proj.NbPoints() == 0) {
    return ProjectCurveResult{false, {0.0, 0.0, 0.0}, 0.0, 0.0};
  }
  return ProjectCurveResult{
      true,
      pnt_to_array(proj.NearestPoint()),
      proj.LowerDistanceParameter(),
      proj.LowerDistance(),
  };
  B123D_OCCT_TRY_END
}

ProjectSurfaceResult geom_project_point_on_surface(
    const OcctGeomSurface& s,
    std::array<double, 3> p) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Surface>& surface =
      require_surface(s, "geom_project_point_on_surface");
  GeomAPI_ProjectPointOnSurf proj(array_to_pnt(p), surface);
  if (proj.NbPoints() == 0) {
    return ProjectSurfaceResult{false, {0.0, 0.0, 0.0}, 0.0, 0.0, 0.0};
  }
  double u = 0.0;
  double v = 0.0;
  proj.LowerDistanceParameters(u, v);
  return ProjectSurfaceResult{
      true,
      pnt_to_array(proj.NearestPoint()),
      u,
      v,
      proj.LowerDistance(),
  };
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Constructors and sampling
// ---------------------------------------------------------------------------

std::unique_ptr<OcctGeomCurve> geom_make_line(
    std::array<double, 3> origin,
    std::array<double, 3> dir) {
  B123D_OCCT_TRY_BEGIN
  occ::handle<Geom_Curve> curve =
      new Geom_Line(array_to_pnt(origin), array_to_dir(dir));
  return make_geom_curve(std::move(curve));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomCurve> geom_make_circle(
    std::array<double, 3> origin,
    std::array<double, 3> normal,
    std::array<double, 3> x_dir,
    double radius) {
  B123D_OCCT_TRY_BEGIN
  if (radius <= 0.0) {
    throw std::runtime_error("geom_make_circle: radius must be > 0");
  }
  const gp_Ax2 ax2(
      array_to_pnt(origin), array_to_dir(normal), array_to_dir(x_dir));
  occ::handle<Geom_Curve> curve = new Geom_Circle(ax2, radius);
  return make_geom_curve(std::move(curve));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomCurve> geom_make_ellipse(
    std::array<double, 3> origin,
    std::array<double, 3> normal,
    std::array<double, 3> x_dir,
    double major_radius,
    double minor_radius) {
  B123D_OCCT_TRY_BEGIN
  if (major_radius <= 0.0 || minor_radius <= 0.0) {
    throw std::runtime_error(
        "geom_make_ellipse: major_radius and minor_radius must be > 0");
  }
  if (minor_radius > major_radius) {
    throw std::runtime_error(
        "geom_make_ellipse: minor_radius must be <= major_radius");
  }
  const gp_Ax2 ax2(
      array_to_pnt(origin), array_to_dir(normal), array_to_dir(x_dir));
  occ::handle<Geom_Curve> curve =
      new Geom_Ellipse(ax2, major_radius, minor_radius);
  return make_geom_curve(std::move(curve));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomSurface> geom_make_plane(
    std::array<double, 3> origin,
    std::array<double, 3> normal,
    std::array<double, 3> x_dir) {
  B123D_OCCT_TRY_BEGIN
  const gp_Ax3 ax3(
      array_to_pnt(origin), array_to_dir(normal), array_to_dir(x_dir));
  occ::handle<Geom_Surface> surface = new Geom_Plane(ax3);
  return make_geom_surface(std::move(surface));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomCurve> geom_points_to_bspline(
    rust::Slice<const double> pts_xyz,
    std::int32_t deg_min,
    std::int32_t deg_max,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  if (pts_xyz.size() < 6 || pts_xyz.size() % 3 != 0) {
    throw std::runtime_error(
        "geom_points_to_bspline: pts_xyz must have length >= 6 and divisible "
        "by 3");
  }
  if (deg_min < 1 || deg_max < deg_min) {
    throw std::runtime_error(
        "geom_points_to_bspline: require 1 <= deg_min <= deg_max");
  }
  if (tol <= 0.0) {
    throw std::runtime_error("geom_points_to_bspline: tol must be > 0");
  }
  const int n_pts = static_cast<int>(pts_xyz.size() / 3);
  NCollection_Array1<gp_Pnt> points(1, n_pts);
  for (int i = 0; i < n_pts; ++i) {
    const std::size_t base = static_cast<std::size_t>(i) * 3;
    points.SetValue(
        i + 1, gp_Pnt(pts_xyz[base], pts_xyz[base + 1], pts_xyz[base + 2]));
  }
  GeomAPI_PointsToBSpline approx(
      points, deg_min, deg_max, GeomAbs_C2, tol);
  if (!approx.IsDone()) {
    throw std::runtime_error(
        "geom_points_to_bspline: B-spline approximation failed");
  }
  occ::handle<Geom_Curve> curve = approx.Curve();
  return make_geom_curve(std::move(curve));
  B123D_OCCT_TRY_END
}

rust::Vec<double> geom_uniform_abscissa(
    const OcctGeomCurve& c,
    std::int32_t n_pts) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<Geom_Curve>& curve =
      require_curve(c, "geom_uniform_abscissa");
  if (n_pts < 2) {
    throw std::runtime_error("geom_uniform_abscissa: n_pts must be >= 2");
  }
  GeomAdaptor_Curve adaptor(curve);
  GCPnts_UniformAbscissa algo(adaptor, n_pts);
  if (!algo.IsDone()) {
    throw std::runtime_error(
        "geom_uniform_abscissa: uniform abscissa sampling failed");
  }
  const int count = algo.NbPoints();
  rust::Vec<double> params;
  params.reserve(static_cast<std::size_t>(count));
  for (int i = 1; i <= count; ++i) {
    params.push_back(algo.Parameter(i));
  }
  return params;
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
