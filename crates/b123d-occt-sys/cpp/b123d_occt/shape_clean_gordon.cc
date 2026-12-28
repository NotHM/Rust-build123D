#include "b123d_occt/shape_clean_gordon.h"

#include "b123d-occt-sys/src/shape_clean_gordon.rs.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include <BRepTools_History.hxx>
#include <BSplCLib.hxx>
#include <GeomConvert.hxx>
#include <Geom_BSplineCurve.hxx>
#include <Geom_BSplineSurface.hxx>
#include <Geom_Curve.hxx>
#include <Geom_Surface.hxx>
#include <NCollection_Array1.hxx>
#include <NCollection_Array2.hxx>
#include <Precision.hxx>
#include <ShapeUpgrade_UnifySameDomain.hxx>
#include <TopoDS_Shape.hxx>
#include <gp_Pnt.hxx>

namespace b123d::occt {

namespace {

occ::handle<Geom_BSplineCurve> require_bspline_curve(
    const OcctGeomCurve& curve,
    const char* fn_name) {
  if (curve.curve.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null Geom_Curve");
  }
  occ::handle<Geom_BSplineCurve> bspl =
      occ::down_cast<Geom_BSplineCurve>(curve.curve);
  if (bspl.IsNull()) {
    throw std::runtime_error(std::string(fn_name) +
                             ": curve is not a Geom_BSplineCurve");
  }
  return bspl;
}

occ::handle<Geom_BSplineSurface> require_bspline_surface(
    const OcctGeomSurface& surface,
    const char* fn_name) {
  if (surface.surface.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null Geom_Surface");
  }
  occ::handle<Geom_BSplineSurface> bspl =
      occ::down_cast<Geom_BSplineSurface>(surface.surface);
  if (bspl.IsNull()) {
    throw std::runtime_error(std::string(fn_name) +
                             ": surface is not a Geom_BSplineSurface");
  }
  return bspl;
}

int compute_bspline_nb_poles(
    rust::Slice<const std::int32_t> mults,
    std::int32_t degree,
    bool periodic,
    const char* axis_label) {
  if (degree < 1) {
    throw std::runtime_error(std::string("make_bspline_surface: ") +
                             axis_label + " degree must be >= 1");
  }
  if (mults.size() < 2) {
    throw std::runtime_error(std::string("make_bspline_surface: ") +
                             axis_label + " requires at least 2 knots");
  }
  std::int64_t mult_sum = 0;
  for (std::size_t i = 0; i < mults.size(); ++i) {
    if (mults[i] < 1) {
      throw std::runtime_error(std::string("make_bspline_surface: ") +
                               axis_label + " multiplicities must be >= 1");
    }
    mult_sum += mults[i];
  }
  const std::int64_t nb_poles =
      periodic ? (mult_sum - static_cast<std::int64_t>(mults[mults.size() - 1]))
               : (mult_sum - static_cast<std::int64_t>(degree) - 1);
  if (nb_poles < 2) {
    throw std::runtime_error(std::string("make_bspline_surface: invalid ") +
                             axis_label + " pole count derived from mults");
  }
  return static_cast<int>(nb_poles);
}

}  // namespace

// ---------------------------------------------------------------------------
// Shape cleaning (ShapeUpgrade_UnifySameDomain)
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> shape_unify_same_domain(
    const OcctShape& s,
    bool unify_edges,
    bool unify_faces,
    bool concat_bsplines) {
  B123D_OCCT_TRY_BEGIN
  if (s.shape.IsNull()) {
    return make_shape(TopoDS_Shape());
  }
  ShapeUpgrade_UnifySameDomain upgrader(
      s.shape, unify_edges, unify_faces, concat_bsplines);
  upgrader.AllowInternalEdges(false);
  upgrader.SetSafeInputMode(true);
  upgrader.Build();
  return make_shape(upgrader.Shape());
  B123D_OCCT_TRY_END
}

UnifyResult shape_unify_same_domain_with_history(
    const OcctShape& s,
    bool unify_edges,
    bool unify_faces,
    bool concat_bsplines,
    double linear_tol,
    double angular_tol) {
  B123D_OCCT_TRY_BEGIN
  if (s.shape.IsNull()) {
    return UnifyResult{make_shape(TopoDS_Shape()),
                       make_history(new BRepTools_History())};
  }
  ShapeUpgrade_UnifySameDomain upgrader(
      s.shape, unify_edges, unify_faces, concat_bsplines);
  upgrader.AllowInternalEdges(false);
  upgrader.SetSafeInputMode(true);
  if (linear_tol > 0.0) {
    upgrader.SetLinearTolerance(linear_tol);
  }
  if (angular_tol > 0.0) {
    upgrader.SetAngularTolerance(angular_tol);
  }
  upgrader.Build();

  occ::handle<BRepTools_History> hist = upgrader.History();
  if (hist.IsNull()) {
    hist = new BRepTools_History();
  }
  return UnifyResult{make_shape(upgrader.Shape()),
                     make_history(std::move(hist))};
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Gordon curve-network BSpline helpers
// ---------------------------------------------------------------------------

std::unique_ptr<OcctGeomCurve> curve_to_bspline(const OcctGeomCurve& curve) {
  B123D_OCCT_TRY_BEGIN
  if (curve.curve.IsNull()) {
    throw std::runtime_error("curve_to_bspline: null Geom_Curve");
  }
  occ::handle<Geom_BSplineCurve> bspl =
      GeomConvert::CurveToBSplineCurve(curve.curve);
  if (bspl.IsNull()) {
    throw std::runtime_error(
        "curve_to_bspline: GeomConvert::CurveToBSplineCurve returned null");
  }
  return make_geom_curve(bspl);
  B123D_OCCT_TRY_END
}

BSplineCurveData bspline_curve_info(const OcctGeomCurve& curve) {
  B123D_OCCT_TRY_BEGIN
  occ::handle<Geom_BSplineCurve> bspl =
      require_bspline_curve(curve, "bspline_curve_info");

  BSplineCurveData out;
  out.degree = static_cast<std::int32_t>(bspl->Degree());
  out.periodic = bspl->IsPeriodic();
  out.rational = bspl->IsRational();

  const NCollection_Array1<gp_Pnt>& poles = bspl->Poles();
  const int nb_poles = poles.Length();
  out.poles.reserve(static_cast<std::size_t>(nb_poles) * 3);
  for (int i = poles.Lower(); i <= poles.Upper(); ++i) {
    const gp_Pnt& p = poles.Value(i);
    out.poles.push_back(p.X());
    out.poles.push_back(p.Y());
    out.poles.push_back(p.Z());
  }

  out.weights.reserve(static_cast<std::size_t>(nb_poles));
  if (const NCollection_Array1<double>* w = bspl->Weights(); w != nullptr) {
    for (int i = w->Lower(); i <= w->Upper(); ++i) {
      out.weights.push_back(w->Value(i));
    }
  } else {
    for (int i = 0; i < nb_poles; ++i) {
      out.weights.push_back(1.0);
    }
  }

  const NCollection_Array1<double>& knots = bspl->Knots();
  out.knots.reserve(static_cast<std::size_t>(knots.Length()));
  for (int i = knots.Lower(); i <= knots.Upper(); ++i) {
    out.knots.push_back(knots.Value(i));
  }

  const NCollection_Array1<int>& mults = bspl->Multiplicities();
  out.mults.reserve(static_cast<std::size_t>(mults.Length()));
  for (int i = mults.Lower(); i <= mults.Upper(); ++i) {
    out.mults.push_back(static_cast<std::int32_t>(mults.Value(i)));
  }

  return out;
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomCurve> make_bspline_curve(
    std::int32_t degree,
    rust::Slice<const double> poles_xyz,
    rust::Slice<const double> weights,
    rust::Slice<const double> knots,
    rust::Slice<const std::int32_t> mults,
    bool periodic) {
  B123D_OCCT_TRY_BEGIN
  if (poles_xyz.empty() || poles_xyz.size() % 3 != 0) {
    throw std::runtime_error(
        "make_bspline_curve: poles_xyz must be non-empty and a multiple of 3");
  }
  const std::size_t nb_poles_sz = poles_xyz.size() / 3;
  if (nb_poles_sz < 2) {
    throw std::runtime_error("make_bspline_curve: at least 2 poles required");
  }
  if (knots.size() < 2 || knots.size() != mults.size()) {
    throw std::runtime_error(
        "make_bspline_curve: knots and mults must have equal length >= 2");
  }
  if (!weights.empty() && weights.size() != nb_poles_sz) {
    throw std::runtime_error(
        "make_bspline_curve: weights length must be 0 or match pole count");
  }

  const int nb_poles = static_cast<int>(nb_poles_sz);
  const int nb_knots = static_cast<int>(knots.size());

  NCollection_Array1<gp_Pnt> occt_poles(1, nb_poles);
  for (int i = 0; i < nb_poles; ++i) {
    const std::size_t base = static_cast<std::size_t>(i) * 3;
    occt_poles.SetValue(
        i + 1, gp_Pnt(poles_xyz[base], poles_xyz[base + 1], poles_xyz[base + 2]));
  }

  NCollection_Array1<double> occt_knots(1, nb_knots);
  NCollection_Array1<int> occt_mults(1, nb_knots);
  for (int i = 0; i < nb_knots; ++i) {
    occt_knots.SetValue(i + 1, knots[static_cast<std::size_t>(i)]);
    occt_mults.SetValue(
        i + 1, static_cast<int>(mults[static_cast<std::size_t>(i)]));
  }

  occ::handle<Geom_BSplineCurve> bspl;
  if (weights.empty()) {
    bspl = new Geom_BSplineCurve(
        occt_poles, occt_knots, occt_mults, static_cast<int>(degree), periodic);
  } else {
    NCollection_Array1<double> occt_weights(1, nb_poles);
    for (int i = 0; i < nb_poles; ++i) {
      occt_weights.SetValue(i + 1, weights[static_cast<std::size_t>(i)]);
    }
    bspl = new Geom_BSplineCurve(occt_poles,
                                 occt_weights,
                                 occt_knots,
                                 occt_mults,
                                 static_cast<int>(degree),
                                 periodic,
                                 /*CheckRational=*/true);
  }

  return make_geom_curve(bspl);
  B123D_OCCT_TRY_END
}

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
    bool v_periodic) {
  B123D_OCCT_TRY_BEGIN
  if (u_knots.size() < 2 || u_knots.size() != u_mults.size()) {
    throw std::runtime_error(
        "make_bspline_surface: u_knots and u_mults must have equal length >= 2");
  }
  if (v_knots.size() < 2 || v_knots.size() != v_mults.size()) {
    throw std::runtime_error(
        "make_bspline_surface: v_knots and v_mults must have equal length >= 2");
  }

  const int nb_u_poles =
      compute_bspline_nb_poles(u_mults, u_deg, u_periodic, "U");
  const int nb_v_poles =
      compute_bspline_nb_poles(v_mults, v_deg, v_periodic, "V");
  const std::size_t total_poles =
      static_cast<std::size_t>(nb_u_poles) * static_cast<std::size_t>(nb_v_poles);

  if (poles_xyz.size() != total_poles * 3) {
    throw std::runtime_error(
        "make_bspline_surface: poles_xyz length does not match 3 * nb_u_poles * nb_v_poles");
  }
  if (!weights.empty() && weights.size() != total_poles) {
    throw std::runtime_error(
        "make_bspline_surface: weights length must be 0 or match nb_u_poles * nb_v_poles");
  }

  NCollection_Array2<gp_Pnt> occt_poles(1, nb_u_poles, 1, nb_v_poles);
  for (int u = 0; u < nb_u_poles; ++u) {
    for (int v = 0; v < nb_v_poles; ++v) {
      const std::size_t idx =
          static_cast<std::size_t>(u) * static_cast<std::size_t>(nb_v_poles) +
          static_cast<std::size_t>(v);
      const std::size_t base = idx * 3;
      occt_poles.SetValue(
          u + 1,
          v + 1,
          gp_Pnt(poles_xyz[base], poles_xyz[base + 1], poles_xyz[base + 2]));
    }
  }

  const int nb_u_knots = static_cast<int>(u_knots.size());
  NCollection_Array1<double> occt_u_knots(1, nb_u_knots);
  NCollection_Array1<int> occt_u_mults(1, nb_u_knots);
  for (int i = 0; i < nb_u_knots; ++i) {
    occt_u_knots.SetValue(i + 1, u_knots[static_cast<std::size_t>(i)]);
    occt_u_mults.SetValue(
        i + 1, static_cast<int>(u_mults[static_cast<std::size_t>(i)]));
  }

  const int nb_v_knots = static_cast<int>(v_knots.size());
  NCollection_Array1<double> occt_v_knots(1, nb_v_knots);
  NCollection_Array1<int> occt_v_mults(1, nb_v_knots);
  for (int i = 0; i < nb_v_knots; ++i) {
    occt_v_knots.SetValue(i + 1, v_knots[static_cast<std::size_t>(i)]);
    occt_v_mults.SetValue(
        i + 1, static_cast<int>(v_mults[static_cast<std::size_t>(i)]));
  }

  occ::handle<Geom_BSplineSurface> surf;
  if (weights.empty()) {
    surf = new Geom_BSplineSurface(occt_poles,
                                   occt_u_knots,
                                   occt_v_knots,
                                   occt_u_mults,
                                   occt_v_mults,
                                   static_cast<int>(u_deg),
                                   static_cast<int>(v_deg),
                                   u_periodic,
                                   v_periodic);
  } else {
    NCollection_Array2<double> occt_weights(1, nb_u_poles, 1, nb_v_poles);
    for (int u = 0; u < nb_u_poles; ++u) {
      for (int v = 0; v < nb_v_poles; ++v) {
        const std::size_t idx =
            static_cast<std::size_t>(u) * static_cast<std::size_t>(nb_v_poles) +
            static_cast<std::size_t>(v);
        occt_weights.SetValue(u + 1, v + 1, weights[idx]);
      }
    }
    surf = new Geom_BSplineSurface(occt_poles,
                                   occt_weights,
                                   occt_u_knots,
                                   occt_v_knots,
                                   occt_u_mults,
                                   occt_v_mults,
                                   static_cast<int>(u_deg),
                                   static_cast<int>(v_deg),
                                   u_periodic,
                                   v_periodic);
  }

  return make_geom_surface(surf);
  B123D_OCCT_TRY_END
}

BSplineSurfaceData bspline_surface_info(const OcctGeomSurface& surface) {
  B123D_OCCT_TRY_BEGIN
  occ::handle<Geom_BSplineSurface> bspl =
      require_bspline_surface(surface, "bspline_surface_info");

  BSplineSurfaceData out;
  out.u_degree = static_cast<std::int32_t>(bspl->UDegree());
  out.v_degree = static_cast<std::int32_t>(bspl->VDegree());
  out.u_periodic = bspl->IsUPeriodic();
  out.v_periodic = bspl->IsVPeriodic();
  out.u_rational = bspl->IsURational();
  out.v_rational = bspl->IsVRational();
  out.nb_u_poles = static_cast<std::int32_t>(bspl->NbUPoles());
  out.nb_v_poles = static_cast<std::int32_t>(bspl->NbVPoles());

  const std::size_t total_poles =
      static_cast<std::size_t>(out.nb_u_poles) *
      static_cast<std::size_t>(out.nb_v_poles);

  const NCollection_Array2<gp_Pnt>& poles = bspl->Poles();
  out.poles.reserve(total_poles * 3);
  for (int u = poles.LowerRow(); u <= poles.UpperRow(); ++u) {
    for (int v = poles.LowerCol(); v <= poles.UpperCol(); ++v) {
      const gp_Pnt& p = poles.Value(u, v);
      out.poles.push_back(p.X());
      out.poles.push_back(p.Y());
      out.poles.push_back(p.Z());
    }
  }

  out.weights.reserve(total_poles);
  if (const NCollection_Array2<double>* w = bspl->Weights(); w != nullptr) {
    for (int u = w->LowerRow(); u <= w->UpperRow(); ++u) {
      for (int v = w->LowerCol(); v <= w->UpperCol(); ++v) {
        out.weights.push_back(w->Value(u, v));
      }
    }
  } else {
    for (std::size_t i = 0; i < total_poles; ++i) {
      out.weights.push_back(1.0);
    }
  }

  const NCollection_Array1<double>& u_knots = bspl->UKnots();
  out.u_knots.reserve(static_cast<std::size_t>(u_knots.Length()));
  for (int i = u_knots.Lower(); i <= u_knots.Upper(); ++i) {
    out.u_knots.push_back(u_knots.Value(i));
  }

  const NCollection_Array1<double>& v_knots = bspl->VKnots();
  out.v_knots.reserve(static_cast<std::size_t>(v_knots.Length()));
  for (int i = v_knots.Lower(); i <= v_knots.Upper(); ++i) {
    out.v_knots.push_back(v_knots.Value(i));
  }

  const NCollection_Array1<int>& u_mults = bspl->UMultiplicities();
  out.u_mults.reserve(static_cast<std::size_t>(u_mults.Length()));
  for (int i = u_mults.Lower(); i <= u_mults.Upper(); ++i) {
    out.u_mults.push_back(static_cast<std::int32_t>(u_mults.Value(i)));
  }

  const NCollection_Array1<int>& v_mults = bspl->VMultiplicities();
  out.v_mults.reserve(static_cast<std::size_t>(v_mults.Length()));
  for (int i = v_mults.Lower(); i <= v_mults.Upper(); ++i) {
    out.v_mults.push_back(static_cast<std::int32_t>(v_mults.Value(i)));
  }

  return out;
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomCurve> bspline_curve_increase_degree(
    const OcctGeomCurve& curve,
    std::int32_t new_degree) {
  B123D_OCCT_TRY_BEGIN
  occ::handle<Geom_BSplineCurve> src =
      require_bspline_curve(curve, "bspline_curve_increase_degree");
  // Use OCCT 8.0.2 optimized copy constructor so the input curve is never
  // mutated in place.
  occ::handle<Geom_BSplineCurve> copy = new Geom_BSplineCurve(*src);
  copy->IncreaseDegree(static_cast<int>(new_degree));
  return make_geom_curve(copy);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomCurve> bspline_curve_insert_knot(
    const OcctGeomCurve& curve,
    double u,
    std::int32_t mult,
    double parametric_tol) {
  B123D_OCCT_TRY_BEGIN
  occ::handle<Geom_BSplineCurve> src =
      require_bspline_curve(curve, "bspline_curve_insert_knot");
  occ::handle<Geom_BSplineCurve> copy = new Geom_BSplineCurve(*src);
  copy->InsertKnot(u, static_cast<int>(mult), parametric_tol, /*Add=*/true);
  return make_geom_curve(copy);
  B123D_OCCT_TRY_END
}

std::array<double, 3> bspline_curve_eval(const OcctGeomCurve& curve, double u) {
  B123D_OCCT_TRY_BEGIN
  if (curve.curve.IsNull()) {
    throw std::runtime_error("bspline_curve_eval: null Geom_Curve");
  }
  const gp_Pnt p = curve.curve->EvalD0(u);
  return {p.X(), p.Y(), p.Z()};
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeomCurve> bspline_curve_reverse(
    const OcctGeomCurve& curve) {
  B123D_OCCT_TRY_BEGIN
  if (curve.curve.IsNull()) {
    throw std::runtime_error("bspline_curve_reverse: null Geom_Curve");
  }
  occ::handle<Geom_Curve> rev = curve.curve->Reversed();
  return make_geom_curve(rev);
  B123D_OCCT_TRY_END
}

void bspline_curve_reparametrize(
    rust::Vec<double>& knots,
    double u_start,
    double u_end) {
  const std::size_t n = knots.size();
  if (n < 2 || u_start == u_end) {
    return;
  }
  if (knots[0] == knots[n - 1]) {
    return;
  }
  try {
    NCollection_Array1<double> arr(knots[0], 1, static_cast<int>(n));
    BSplCLib::Reparametrize(u_start, u_end, arr);
  } catch (...) {
    // Non-throwing FFI entry point: leave knots unchanged on unexpected error.
  }
}

}  // namespace b123d::occt
