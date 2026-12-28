#include "b123d_occt/brep_builder.h"

#include "b123d-occt-sys/src/brep_builder.rs.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <BRepBuilderAPI_Copy.hxx>
#include <BRepBuilderAPI_EdgeError.hxx>
#include <BRepBuilderAPI_FaceError.hxx>
#include <BRepBuilderAPI_GTransform.hxx>
#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakePolygon.hxx>
#include <BRepBuilderAPI_MakeShell.hxx>
#include <BRepBuilderAPI_MakeSolid.hxx>
#include <BRepBuilderAPI_MakeVertex.hxx>
#include <BRepBuilderAPI_MakeWire.hxx>
#include <BRepBuilderAPI_Sewing.hxx>
#include <BRepBuilderAPI_ShellError.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <BRepBuilderAPI_WireError.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepLib.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCone.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <BRepPrimAPI_MakePrism.hxx>
#include <BRepPrimAPI_MakeRevol.hxx>
#include <BRepPrimAPI_MakeSphere.hxx>
#include <BRepPrimAPI_MakeTorus.hxx>
#include <BRepPrimAPI_MakeWedge.hxx>
#include <GC_MakeArcOfCircle.hxx>
#include <Geom_TrimmedCurve.hxx>
#include <NCollection_IndexedMap.hxx>
#include <NCollection_List.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_ShapeMapHasher.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Shape.hxx>
#include <TopoDS_Shell.hxx>
#include <TopoDS_Solid.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Ax1.hxx>
#include <gp_Ax2.hxx>
#include <gp_Circ.hxx>
#include <gp_Dir.hxx>
#include <gp_GTrsf.hxx>
#include <gp_Pnt.hxx>
#include <gp_Trsf.hxx>
#include <gp_Vec.hxx>

namespace b123d::occt {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kAngleEps = 1.0e-12;

gp_Pnt to_pnt(const std::array<double, 3>& p) {
  return gp_Pnt(p[0], p[1], p[2]);
}

gp_Vec to_vec(const std::array<double, 3>& v) {
  return gp_Vec(v[0], v[1], v[2]);
}

gp_Dir to_dir(const std::array<double, 3>& d) {
  return gp_Dir(d[0], d[1], d[2]);
}

void require_non_null_shape(const OcctShape& s, const char* fn_name) {
  if (s.shape.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null TopoDS_Shape");
  }
}

void require_shape_type(
    const OcctShape& s,
    TopAbs_ShapeEnum expected,
    const char* expected_name,
    const char* fn_name) {
  require_non_null_shape(s, fn_name);
  if (s.shape.ShapeType() != expected) {
    throw std::runtime_error(
        std::string(fn_name) + ": expected " + expected_name);
  }
}

void require_positive_angle(double angle_rad, const char* fn_name) {
  if (!std::isfinite(angle_rad) || angle_rad <= 0.0) {
    throw std::runtime_error(
        std::string(fn_name) + ": angle_rad must be finite and positive");
  }
}

const char* edge_error_str(BRepBuilderAPI_EdgeError err) {
  switch (err) {
    case BRepBuilderAPI_EdgeDone:
      return "EdgeDone";
    case BRepBuilderAPI_PointProjectionFailed:
      return "PointProjectionFailed";
    case BRepBuilderAPI_ParameterOutOfRange:
      return "ParameterOutOfRange";
    case BRepBuilderAPI_DifferentPointsOnClosedCurve:
      return "DifferentPointsOnClosedCurve";
    case BRepBuilderAPI_PointWithInfiniteParameter:
      return "PointWithInfiniteParameter";
    case BRepBuilderAPI_DifferentsPointAndParameter:
      return "DifferentsPointAndParameter";
    case BRepBuilderAPI_LineThroughIdenticPoints:
      return "LineThroughIdenticPoints";
  }
  return "UnknownEdgeError";
}

const char* wire_error_str(BRepBuilderAPI_WireError err) {
  switch (err) {
    case BRepBuilderAPI_WireDone:
      return "WireDone";
    case BRepBuilderAPI_EmptyWire:
      return "EmptyWire";
    case BRepBuilderAPI_DisconnectedWire:
      return "DisconnectedWire";
    case BRepBuilderAPI_NonManifoldWire:
      return "NonManifoldWire";
  }
  return "UnknownWireError";
}

const char* face_error_str(BRepBuilderAPI_FaceError err) {
  switch (err) {
    case BRepBuilderAPI_FaceDone:
      return "FaceDone";
    case BRepBuilderAPI_NoFace:
      return "NoFace";
    case BRepBuilderAPI_NotPlanar:
      return "NotPlanar";
    case BRepBuilderAPI_CurveProjectionFailed:
      return "CurveProjectionFailed";
    case BRepBuilderAPI_ParametersOutOfRange:
      return "ParametersOutOfRange";
  }
  return "UnknownFaceError";
}

const char* shell_error_str(BRepBuilderAPI_ShellError err) {
  switch (err) {
    case BRepBuilderAPI_ShellDone:
      return "ShellDone";
    case BRepBuilderAPI_EmptyShell:
      return "EmptyShell";
    case BRepBuilderAPI_DisconnectedShell:
      return "DisconnectedShell";
    case BRepBuilderAPI_ShellParametersOutOfRange:
      return "ShellParametersOutOfRange";
  }
  return "UnknownShellError";
}

void collect_unique_subshapes(
    const TopoDS_Shape& root,
    TopAbs_ShapeEnum target_type,
    NCollection_List<TopoDS_Shape>& out) {
  if (root.IsNull()) {
    return;
  }
  if (root.ShapeType() == target_type) {
    out.Append(root);
    return;
  }
  NCollection_IndexedMap<TopoDS_Shape, TopTools_ShapeMapHasher> seen;
  for (TopExp_Explorer exp(root, target_type); exp.More(); exp.Next()) {
    const TopoDS_Shape& cur = exp.Current();
    if (!seen.Contains(cur)) {
      seen.Add(cur);
      out.Append(cur);
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Primitives (BRepPrimAPI_Make*)
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> make_box(double dx, double dy, double dz) {
  B123D_OCCT_TRY_BEGIN
  // Creates a box spanning (0, 0, 0) to (dx, dy, dz).
  BRepPrimAPI_MakeBox maker(dx, dy, dz);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_box: BRepPrimAPI_MakeBox failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_box_two_pts(
    const std::array<double, 3>& p1,
    const std::array<double, 3>& p2) {
  B123D_OCCT_TRY_BEGIN
  BRepPrimAPI_MakeBox maker(to_pnt(p1), to_pnt(p2));
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_box_two_pts: BRepPrimAPI_MakeBox failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_cylinder(
    double radius,
    double height,
    double angle_rad) {
  B123D_OCCT_TRY_BEGIN
  require_positive_angle(angle_rad, "make_cylinder");
  if (angle_rad >= kTwoPi - kAngleEps) {
    BRepPrimAPI_MakeCylinder maker(radius, height);
    maker.Build();
    if (!maker.IsDone()) {
      throw std::runtime_error(
          "make_cylinder: BRepPrimAPI_MakeCylinder failed");
    }
    return make_shape(maker.Solid());
  }
  BRepPrimAPI_MakeCylinder maker(radius, height, angle_rad);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_cylinder: BRepPrimAPI_MakeCylinder failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_cone(
    double r1,
    double r2,
    double height,
    double angle_rad) {
  B123D_OCCT_TRY_BEGIN
  require_positive_angle(angle_rad, "make_cone");
  if (angle_rad >= kTwoPi - kAngleEps) {
    BRepPrimAPI_MakeCone maker(r1, r2, height);
    maker.Build();
    if (!maker.IsDone()) {
      throw std::runtime_error("make_cone: BRepPrimAPI_MakeCone failed");
    }
    return make_shape(maker.Solid());
  }
  BRepPrimAPI_MakeCone maker(r1, r2, height, angle_rad);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_cone: BRepPrimAPI_MakeCone failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_sphere(double radius, double angle_rad) {
  B123D_OCCT_TRY_BEGIN
  require_positive_angle(angle_rad, "make_sphere");
  if (angle_rad >= kTwoPi - kAngleEps) {
    BRepPrimAPI_MakeSphere maker(radius);
    maker.Build();
    if (!maker.IsDone()) {
      throw std::runtime_error("make_sphere: BRepPrimAPI_MakeSphere failed");
    }
    return make_shape(maker.Solid());
  }
  BRepPrimAPI_MakeSphere maker(radius, angle_rad);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_sphere: BRepPrimAPI_MakeSphere failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_torus(
    double major_r,
    double minor_r,
    double angle_rad) {
  B123D_OCCT_TRY_BEGIN
  require_positive_angle(angle_rad, "make_torus");
  if (angle_rad >= kTwoPi - kAngleEps) {
    BRepPrimAPI_MakeTorus maker(major_r, minor_r);
    maker.Build();
    if (!maker.IsDone()) {
      throw std::runtime_error("make_torus: BRepPrimAPI_MakeTorus failed");
    }
    return make_shape(maker.Solid());
  }
  BRepPrimAPI_MakeTorus maker(major_r, minor_r, angle_rad);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_torus: BRepPrimAPI_MakeTorus failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_wedge(
    double dx,
    double dy,
    double dz,
    double ltx) {
  B123D_OCCT_TRY_BEGIN
  BRepPrimAPI_MakeWedge maker(dx, dy, dz, ltx);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_wedge: BRepPrimAPI_MakeWedge failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Topology builders (BRepBuilderAPI_Make*)
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> make_vertex(double x, double y, double z) {
  B123D_OCCT_TRY_BEGIN
  BRepBuilderAPI_MakeVertex maker(gp_Pnt(x, y, z));
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_vertex: BRepBuilderAPI_MakeVertex failed");
  }
  return make_shape(maker.Vertex());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_edge_two_pts(
    const std::array<double, 3>& p1,
    const std::array<double, 3>& p2) {
  B123D_OCCT_TRY_BEGIN
  BRepBuilderAPI_MakeEdge maker(to_pnt(p1), to_pnt(p2));
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        std::string("make_edge_two_pts: ") + edge_error_str(maker.Error()));
  }
  return make_shape(maker.Edge());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_edge_from_curve(
    const OcctGeomCurve& c,
    double u1,
    double u2) {
  B123D_OCCT_TRY_BEGIN
  if (c.curve.IsNull()) {
    throw std::runtime_error("make_edge_from_curve: null Geom_Curve");
  }
  BRepBuilderAPI_MakeEdge maker(c.curve, u1, u2);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        std::string("make_edge_from_curve: ") + edge_error_str(maker.Error()));
  }
  return make_shape(maker.Edge());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_edge_circle(
    const std::array<double, 3>& origin,
    const std::array<double, 3>& z_dir,
    const std::array<double, 3>& x_dir,
    double radius,
    double angle1,
    double angle2) {
  B123D_OCCT_TRY_BEGIN
  if (!std::isfinite(radius) || radius <= 0.0) {
    throw std::runtime_error("make_edge_circle: radius must be positive");
  }
  gp_Ax2 ax2(to_pnt(origin), to_dir(z_dir), to_dir(x_dir));
  gp_Circ circ(ax2, radius);
  if (std::abs(angle1) <= kAngleEps && (angle2 - angle1) >= kTwoPi - kAngleEps) {
    BRepBuilderAPI_MakeEdge maker(circ);
    maker.Build();
    if (!maker.IsDone()) {
      throw std::runtime_error(
          std::string("make_edge_circle: ") + edge_error_str(maker.Error()));
    }
    return make_shape(maker.Edge());
  }
  GC_MakeArcOfCircle arc_maker(circ, angle1, angle2, /*Sense=*/true);
  if (!arc_maker.IsDone()) {
    throw std::runtime_error("make_edge_circle: GC_MakeArcOfCircle failed");
  }
  occ::handle<Geom_TrimmedCurve> arc = arc_maker.Value();
  BRepBuilderAPI_MakeEdge maker(arc);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        std::string("make_edge_circle: ") + edge_error_str(maker.Error()));
  }
  return make_shape(maker.Edge());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_polygon(
    rust::Slice<const double> pts_xyz,
    bool close) {
  B123D_OCCT_TRY_BEGIN
  if (pts_xyz.size() % 3 != 0) {
    throw std::runtime_error(
        "make_polygon: pts_xyz length must be a multiple of 3");
  }
  const std::size_t n_pts = pts_xyz.size() / 3;
  if (n_pts < 2) {
    throw std::runtime_error("make_polygon: requires at least 2 points");
  }
  BRepBuilderAPI_MakePolygon maker;
  for (std::size_t i = 0; i < n_pts; ++i) {
    const std::size_t base = i * 3;
    maker.Add(gp_Pnt(pts_xyz[base], pts_xyz[base + 1], pts_xyz[base + 2]));
  }
  if (close && n_pts >= 3) {
    maker.Close();
  }
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        "make_polygon: BRepBuilderAPI_MakePolygon failed");
  }
  return make_shape(maker.Wire());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_wire_from_edges(
    const OcctShape& edges_compound) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(edges_compound, "make_wire_from_edges");
  NCollection_List<TopoDS_Shape> edge_list;
  collect_unique_subshapes(edges_compound.shape, TopAbs_EDGE, edge_list);
  if (edge_list.IsEmpty()) {
    throw std::runtime_error("make_wire_from_edges: no edges found in input");
  }
  BRepBuilderAPI_MakeWire maker;
  maker.Add(edge_list);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        std::string("make_wire_from_edges: ") + wire_error_str(maker.Error()));
  }
  return make_shape(maker.Wire());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_face_from_wire(
    const OcctShape& wire,
    bool only_plane) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(wire, TopAbs_WIRE, "TopAbs_WIRE", "make_face_from_wire");
  BRepBuilderAPI_MakeFace maker(TopoDS::Wire(wire.shape), only_plane);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        std::string("make_face_from_wire: ") + face_error_str(maker.Error()));
  }
  return make_shape(maker.Face());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_face_from_surface(
    const OcctGeomSurface& surf,
    double umin,
    double umax,
    double vmin,
    double vmax,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  if (surf.surface.IsNull()) {
    throw std::runtime_error("make_face_from_surface: null Geom_Surface");
  }
  BRepBuilderAPI_MakeFace maker(surf.surface, umin, umax, vmin, vmax, tol);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        std::string("make_face_from_surface: ") +
        face_error_str(maker.Error()));
  }
  return make_shape(maker.Face());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_face_with_holes(
    const OcctShape& outer_wire,
    const OcctShape& holes_compound) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(
      outer_wire, TopAbs_WIRE, "TopAbs_WIRE", "make_face_with_holes");
  BRepBuilderAPI_MakeFace maker(
      TopoDS::Wire(outer_wire.shape), /*OnlyPlane=*/false);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        std::string("make_face_with_holes (outer): ") +
        face_error_str(maker.Error()));
  }
  if (!holes_compound.shape.IsNull()) {
    NCollection_List<TopoDS_Shape> hole_wires;
    collect_unique_subshapes(holes_compound.shape, TopAbs_WIRE, hole_wires);
    for (NCollection_List<TopoDS_Shape>::Iterator it(hole_wires); it.More();
         it.Next()) {
      maker.Add(TopoDS::Wire(it.Value()));
    }
    maker.Build();
    if (!maker.IsDone()) {
      throw std::runtime_error(
          std::string("make_face_with_holes (holes): ") +
          face_error_str(maker.Error()));
    }
  }
  return make_shape(maker.Face());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_shell_from_surface(
    const OcctGeomSurface& surf) {
  B123D_OCCT_TRY_BEGIN
  if (surf.surface.IsNull()) {
    throw std::runtime_error("make_shell_from_surface: null Geom_Surface");
  }
  BRepBuilderAPI_MakeShell maker(surf.surface, /*Segment=*/false);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        std::string("make_shell_from_surface: ") +
        shell_error_str(maker.Error()));
  }
  return make_shape(maker.Shell());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_solid_from_shell(const OcctShape& shell) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(
      shell, TopAbs_SHELL, "TopAbs_SHELL", "make_solid_from_shell");
  BRepBuilderAPI_MakeSolid maker(TopoDS::Shell(shell.shape));
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        "make_solid_from_shell: BRepBuilderAPI_MakeSolid failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_solid_from_shells(
    const OcctShape& shells_compound) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shells_compound, "make_solid_from_shells");
  NCollection_List<TopoDS_Shape> shells;
  collect_unique_subshapes(shells_compound.shape, TopAbs_SHELL, shells);
  if (shells.IsEmpty()) {
    throw std::runtime_error(
        "make_solid_from_shells: no shells found in input");
  }
  BRepBuilderAPI_MakeSolid maker;
  for (NCollection_List<TopoDS_Shape>::Iterator it(shells); it.More();
       it.Next()) {
    maker.Add(TopoDS::Shell(it.Value()));
  }
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error(
        "make_solid_from_shells: BRepBuilderAPI_MakeSolid failed");
  }
  return make_shape(maker.Solid());
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Sweeps, transforms, sewing, validity check & BRepLib utilities
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> make_prism(
    const OcctShape& shape,
    const std::array<double, 3>& vec,
    bool copy) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shape, "make_prism");
  BRepPrimAPI_MakePrism maker(
      shape.shape, to_vec(vec), copy, /*Canonize=*/true);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_prism: BRepPrimAPI_MakePrism failed");
  }
  return make_shape(maker.Shape());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> make_revol(
    const OcctShape& shape,
    const std::array<double, 3>& origin,
    const std::array<double, 3>& dir,
    double angle_rad,
    bool copy) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shape, "make_revol");
  require_positive_angle(angle_rad, "make_revol");
  gp_Ax1 axis(to_pnt(origin), to_dir(dir));
  if (angle_rad >= kTwoPi - kAngleEps) {
    BRepPrimAPI_MakeRevol maker(shape.shape, axis, copy);
    maker.Build();
    if (!maker.IsDone()) {
      throw std::runtime_error("make_revol: BRepPrimAPI_MakeRevol failed");
    }
    return make_shape(maker.Shape());
  }
  BRepPrimAPI_MakeRevol maker(shape.shape, axis, angle_rad, copy);
  maker.Build();
  if (!maker.IsDone()) {
    throw std::runtime_error("make_revol: BRepPrimAPI_MakeRevol failed");
  }
  return make_shape(maker.Shape());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> transform_shape(
    const OcctShape& shape,
    const std::array<double, 16>& mat4x4,
    bool copy) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shape, "transform_shape");
  gp_Trsf trsf;
  trsf.SetValues(
      mat4x4[0], mat4x4[1], mat4x4[2], mat4x4[3],
      mat4x4[4], mat4x4[5], mat4x4[6], mat4x4[7],
      mat4x4[8], mat4x4[9], mat4x4[10], mat4x4[11]);
  BRepBuilderAPI_Transform xform(
      shape.shape, trsf, /*theCopyGeom=*/copy, /*theCopyMesh=*/copy);
  xform.Build();
  if (!xform.IsDone()) {
    throw std::runtime_error(
        "transform_shape: BRepBuilderAPI_Transform failed");
  }
  return make_shape(xform.Shape());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> gtransform_shape(
    const OcctShape& shape,
    const std::array<double, 16>& mat4x4,
    bool copy) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shape, "gtransform_shape");
  gp_GTrsf gtrsf;
  for (int row = 1; row <= 3; ++row) {
    for (int col = 1; col <= 4; ++col) {
      const std::size_t idx = static_cast<std::size_t>((row - 1) * 4 + (col - 1));
      gtrsf.SetValue(row, col, mat4x4[idx]);
    }
  }
  gtrsf.SetForm();
  BRepBuilderAPI_GTransform gxform(shape.shape, gtrsf, /*Copy=*/copy);
  gxform.Build();
  if (!gxform.IsDone()) {
    throw std::runtime_error(
        "gtransform_shape: BRepBuilderAPI_GTransform failed");
  }
  return make_shape(gxform.Shape());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> sew_shapes(const OcctShape& compound, double tol) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(compound, "sew_shapes");
  BRepBuilderAPI_Sewing sewer(tol);
  if (compound.shape.ShapeType() == TopAbs_COMPOUND) {
    for (TopoDS_Iterator it(compound.shape); it.More(); it.Next()) {
      if (!it.Value().IsNull()) {
        sewer.Add(it.Value());
      }
    }
  } else {
    sewer.Add(compound.shape);
  }
  sewer.Perform();
  return make_shape(sewer.SewedShape());
  B123D_OCCT_TRY_END
}

bool shape_is_valid(const OcctShape& shape) {
  if (shape.shape.IsNull()) {
    return false;
  }
  try {
    BRepCheck_Analyzer analyzer(shape.shape, /*GeomControls=*/true);
    return analyzer.IsValid();
  } catch (...) {
    return false;
  }
}

std::unique_ptr<OcctShape> orient_closed_solid(const OcctShape& solid) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(solid, TopAbs_SOLID, "TopAbs_SOLID", "orient_closed_solid");
  // Copy topology so we do not mutate the input solid/shell orientations in place.
  BRepBuilderAPI_Copy copier(
      solid.shape, /*copyGeom=*/false, /*copyMesh=*/false);
  if (!copier.IsDone()) {
    throw std::runtime_error("orient_closed_solid: failed to copy solid");
  }
  TopoDS_Solid s = TopoDS::Solid(copier.Shape());
  if (!BRepLib::OrientClosedSolid(s)) {
    throw std::runtime_error(
        "orient_closed_solid: BRepLib::OrientClosedSolid failed "
        "(solid may be open or incoherent)");
  }
  return make_shape(s);
  B123D_OCCT_TRY_END
}

bool brep_lib_build_curves_3d(const OcctShape& shape) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shape, "brep_lib_build_curves_3d");
  return BRepLib::BuildCurves3d(shape.shape);
  B123D_OCCT_TRY_END
}

void brep_lib_encode_regularity(const OcctShape& shape, double tol_angle) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shape, "brep_lib_encode_regularity");
  if (tol_angle > 0.0) {
    BRepLib::EncodeRegularity(shape.shape, tol_angle);
  } else {
    BRepLib::EncodeRegularity(shape.shape);
  }
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
