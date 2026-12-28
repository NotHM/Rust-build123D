#include "b123d_occt/common.h"

#include <BRepBuilderAPI_Copy.hxx>

namespace b123d::occt {

rust::String occt_version_string() {
  return rust::String(OCC_VERSION_COMPLETE);
}

std::unique_ptr<OcctShape> shape_new_null() {
  return std::make_unique<OcctShape>();
}

std::unique_ptr<OcctShape> shape_deep_copy(const OcctShape& s) {
  B123D_OCCT_TRY_BEGIN
  if (s.shape.IsNull()) {
    return std::make_unique<OcctShape>();
  }
  // Copy both underlying geometry and any attached triangulation so the
  // resulting TopoDS_Shape shares no mutable state with the source shape.
  BRepBuilderAPI_Copy copier(s.shape, /*copyGeom=*/true, /*copyMesh=*/true);
  if (!copier.IsDone()) {
    throw std::runtime_error("BRepBuilderAPI_Copy failed to copy shape");
  }
  return make_shape(copier.Shape());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> shape_shallow_clone(const OcctShape& s) {
  return make_shape(s.shape);
}

bool occt_has_shape(const OcctShape& s) {
  return !s.shape.IsNull();
}

bool shape_is_null(const OcctShape& s) {
  return s.shape.IsNull();
}

bool geom_curve_is_null(const OcctGeomCurve& c) {
  return c.curve.IsNull();
}

bool geom_surface_is_null(const OcctGeomSurface& s) {
  return s.surface.IsNull();
}

bool geom2d_curve_is_null(const OcctGeom2dCurve& c) {
  return c.curve.IsNull();
}

bool history_is_null(const OcctBRepHistory& h) {
  return h.history.IsNull();
}

bool triangulation_is_null(const OcctTriangulation& t) {
  return t.triangulation.IsNull();
}

bool xcaf_doc_is_null(const OcctXcafDoc& d) {
  return d.doc.IsNull();
}

void test_throw_standard_failure(rust::Str message) {
  B123D_OCCT_TRY_BEGIN
  std::string msg(message.data(), message.size());
  throw Standard_Failure(msg.c_str());
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
