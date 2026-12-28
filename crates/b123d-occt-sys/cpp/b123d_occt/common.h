#pragma once

#include <memory>
#include <stdexcept>
#include <string>

#include "rust/cxx.h"

#include <BRepTools_History.hxx>
#include <Geom2d_Curve.hxx>
#include <Geom_Curve.hxx>
#include <Geom_Surface.hxx>
#include <Poly_Triangulation.hxx>
#include <Standard_Failure.hxx>
#include <Standard_Handle.hxx>
#include <Standard_Version.hxx>
#include <TDocStd_Document.hxx>
#include <TopoDS_Shape.hxx>

namespace b123d::occt {

// ---------------------------------------------------------------------------
// Shared opaque wrapper types across all b123d-occt-sys cxx::bridge modules
// ---------------------------------------------------------------------------

struct OcctShape {
  TopoDS_Shape shape;
};

struct OcctGeomCurve {
  opencascade::handle<Geom_Curve> curve;
};

struct OcctGeomSurface {
  opencascade::handle<Geom_Surface> surface;
};

struct OcctGeom2dCurve {
  opencascade::handle<Geom2d_Curve> curve;
};

struct OcctBRepHistory {
  opencascade::handle<BRepTools_History> history;
};

struct OcctTriangulation {
  opencascade::handle<Poly_Triangulation> triangulation;
};

struct OcctXcafDoc {
  opencascade::handle<TDocStd_Document> doc;
};

// ---------------------------------------------------------------------------
// Internal C++ convenience constructors for submodules
// ---------------------------------------------------------------------------

inline std::unique_ptr<OcctShape> make_shape(TopoDS_Shape s) {
  return std::make_unique<OcctShape>(OcctShape{std::move(s)});
}

inline std::unique_ptr<OcctGeomCurve> make_geom_curve(
    opencascade::handle<Geom_Curve> c) {
  return std::make_unique<OcctGeomCurve>(OcctGeomCurve{std::move(c)});
}

inline std::unique_ptr<OcctGeomSurface> make_geom_surface(
    opencascade::handle<Geom_Surface> s) {
  return std::make_unique<OcctGeomSurface>(OcctGeomSurface{std::move(s)});
}

inline std::unique_ptr<OcctGeom2dCurve> make_geom2d_curve(
    opencascade::handle<Geom2d_Curve> c) {
  return std::make_unique<OcctGeom2dCurve>(OcctGeom2dCurve{std::move(c)});
}

inline std::unique_ptr<OcctBRepHistory> make_history(
    opencascade::handle<BRepTools_History> h) {
  return std::make_unique<OcctBRepHistory>(OcctBRepHistory{std::move(h)});
}

inline std::unique_ptr<OcctTriangulation> make_triangulation(
    opencascade::handle<Poly_Triangulation> t) {
  return std::make_unique<OcctTriangulation>(
      OcctTriangulation{std::move(t)});
}

inline std::unique_ptr<OcctXcafDoc> make_xcaf_doc(
    opencascade::handle<TDocStd_Document> d) {
  return std::make_unique<OcctXcafDoc>(OcctXcafDoc{std::move(d)});
}

// ---------------------------------------------------------------------------
// OCCT 8.0.2 exception marshalling macros
//
// In OCCT 8.0.2, Standard_Failure inherits from std::exception (not
// Standard_Transient), exposes ExceptionType() for the runtime exception class
// name, and overrides what() (GetMessageString() is deprecated).
// Every FFI entry point MUST wrap OCCT calls in B123D_OCCT_TRY_BEGIN /
// B123D_OCCT_TRY_END so cxx translates errors cleanly to Result<T, Exception>.
// ---------------------------------------------------------------------------

inline std::string format_occt_failure(const Standard_Failure& e) {
  const char* type_name = e.ExceptionType();
  const char* msg = e.what();
  std::string out =
      (type_name != nullptr && type_name[0] != '\0') ? type_name
                                                     : "Standard_Failure";
  if (msg != nullptr && msg[0] != '\0') {
    out += ": ";
    out += msg;
  }
  return out;
}

#define B123D_OCCT_TRY_BEGIN try {

#define B123D_OCCT_TRY_END                                                     \
  }                                                                            \
  catch (const Standard_Failure& b123d_occt_err_) {                            \
    throw std::runtime_error(                                                  \
        ::b123d::occt::format_occt_failure(b123d_occt_err_));                  \
  }                                                                            \
  catch (const std::runtime_error&) {                                          \
    throw;                                                                     \
  }                                                                            \
  catch (const std::exception& b123d_std_err_) {                               \
    throw std::runtime_error(b123d_std_err_.what() != nullptr                  \
                                 ? b123d_std_err_.what()                       \
                                 : "std::exception");                          \
  }                                                                            \
  catch (...) {                                                                \
    throw std::runtime_error("Unknown non-standard C++ exception in OCCT");    \
  }

// ---------------------------------------------------------------------------
// Common FFI functions exported via src/common.rs
// ---------------------------------------------------------------------------

rust::String occt_version_string();

std::unique_ptr<OcctShape> shape_new_null();
std::unique_ptr<OcctShape> shape_deep_copy(const OcctShape& s);
std::unique_ptr<OcctShape> shape_shallow_clone(const OcctShape& s);

bool occt_has_shape(const OcctShape& s);
bool shape_is_null(const OcctShape& s);
bool geom_curve_is_null(const OcctGeomCurve& c);
bool geom_surface_is_null(const OcctGeomSurface& s);
bool geom2d_curve_is_null(const OcctGeom2dCurve& c);
bool history_is_null(const OcctBRepHistory& h);
bool triangulation_is_null(const OcctTriangulation& t);
bool xcaf_doc_is_null(const OcctXcafDoc& d);

void test_throw_standard_failure(rust::Str message);

}  // namespace b123d::occt
