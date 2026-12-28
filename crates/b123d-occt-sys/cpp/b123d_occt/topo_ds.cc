#include "b123d_occt/topo_ds.h"

#include "b123d-occt-sys/src/topo_ds.rs.h"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

#include <BRepBndLib.hxx>
#include <BRepGProp.hxx>
#include <BRepTools_History.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <GProp_GProps.hxx>
#include <NCollection_IndexedMap.hxx>
#include <NCollection_List.hxx>
#include <TopAbs_Orientation.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopTools_ShapeMapHasher.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Shape.hxx>
#include <TopoDS_Vertex.hxx>
#include <gp_Mat.hxx>
#include <gp_Pnt.hxx>
#include <gp_Trsf.hxx>

namespace b123d::occt {

namespace {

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
    throw std::runtime_error(std::string(fn_name) + ": expected " +
                             expected_name + ", got TopAbs_ShapeEnum(" +
                             std::to_string(static_cast<int>(s.shape.ShapeType())) +
                             ")");
  }
}

TopAbs_ShapeEnum parse_shape_enum(std::int32_t value, const char* arg_name) {
  if (value < static_cast<std::int32_t>(TopAbs_COMPOUND) ||
      value > static_cast<std::int32_t>(TopAbs_SHAPE)) {
    throw std::runtime_error(std::string(arg_name) +
                             " out of TopAbs_ShapeEnum range (0..=8): " +
                             std::to_string(value));
  }
  return static_cast<TopAbs_ShapeEnum>(value);
}

using UniqueShapeMap =
    NCollection_IndexedMap<TopoDS_Shape, TopTools_ShapeMapHasher>;

std::unique_ptr<OcctShape> map_to_compound(const UniqueShapeMap& unique_map) {
  BRep_Builder builder;
  TopoDS_Compound compound;
  builder.MakeCompound(compound);
  const int extent = unique_map.Extent();
  for (int i = 1; i <= extent; ++i) {
    builder.Add(compound, unique_map.FindKey(i));
  }
  return make_shape(compound);
}

std::unique_ptr<OcctShape> list_to_unique_compound(
    const NCollection_List<TopoDS_Shape>& list) {
  UniqueShapeMap unique_map;
  for (NCollection_List<TopoDS_Shape>::Iterator it(list); it.More(); it.Next()) {
    const TopoDS_Shape& item = it.Value();
    if (!item.IsNull()) {
      unique_map.Add(item);
    }
  }
  return map_to_compound(unique_map);
}

MassPropsData extract_mass_props(const GProp_GProps& props) {
  const double mass = props.Mass();
  const gp_Pnt com = props.CentreOfMass();
  const gp_Mat mat = props.MatrixOfInertia();
  return MassPropsData{
      mass,
      std::array<double, 3>{com.X(), com.Y(), com.Z()},
      std::array<double, 9>{
          mat.Value(1, 1), mat.Value(1, 2), mat.Value(1, 3),
          mat.Value(2, 1), mat.Value(2, 2), mat.Value(2, 3),
          mat.Value(3, 1), mat.Value(3, 2), mat.Value(3, 3),
      },
  };
}

}  // namespace

// ---------------------------------------------------------------------------
// Shape identity, type, orientation, and hashing
// ---------------------------------------------------------------------------

std::int32_t shape_type(const OcctShape& s) {
  if (s.shape.IsNull()) {
    return static_cast<std::int32_t>(TopAbs_SHAPE);
  }
  return static_cast<std::int32_t>(s.shape.ShapeType());
}

std::int32_t shape_orientation(const OcctShape& s) {
  return static_cast<std::int32_t>(s.shape.Orientation());
}

std::unique_ptr<OcctShape> shape_reversed(const OcctShape& s) {
  if (s.shape.IsNull()) {
    return std::make_unique<OcctShape>();
  }
  return make_shape(s.shape.Reversed());
}

bool shape_is_same(const OcctShape& a, const OcctShape& b) {
  return a.shape.IsSame(b.shape);
}

bool shape_is_equal(const OcctShape& a, const OcctShape& b) {
  return a.shape.IsEqual(b.shape);
}

bool shape_is_partner(const OcctShape& a, const OcctShape& b) {
  return a.shape.IsPartner(b.shape);
}

std::uint64_t shape_hash_code(const OcctShape& s) {
  return static_cast<std::uint64_t>(std::hash<TopoDS_Shape>{}(s.shape));
}

// ---------------------------------------------------------------------------
// Topology exploration and compound container helpers
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> shape_explore(
    const OcctShape& s,
    std::int32_t target_type,
    std::int32_t avoid_type) {
  B123D_OCCT_TRY_BEGIN
  const TopAbs_ShapeEnum target = parse_shape_enum(target_type, "target_type");
  const TopAbs_ShapeEnum avoid = parse_shape_enum(avoid_type, "avoid_type");
  UniqueShapeMap unique_map;
  if (!s.shape.IsNull()) {
    for (TopExp_Explorer ex(s.shape, target, avoid); ex.More(); ex.Next()) {
      unique_map.Add(ex.Current());
    }
  }
  return map_to_compound(unique_map);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> shape_make_compound() {
  BRep_Builder builder;
  TopoDS_Compound compound;
  builder.MakeCompound(compound);
  return make_shape(compound);
}

void compound_add(OcctShape& compound, const OcctShape& child) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(compound, TopAbs_COMPOUND, "TopAbs_COMPOUND",
                     "compound_add");
  require_non_null_shape(child, "compound_add (child)");
  BRep_Builder builder;
  builder.Add(compound.shape, child.shape);
  B123D_OCCT_TRY_END
}

std::size_t compound_nb_children(const OcctShape& c) {
  if (c.shape.IsNull()) {
    return 0;
  }
  std::size_t count = 0;
  for (TopoDS_Iterator it(c.shape, /*cumOri=*/true, /*cumLoc=*/true);
       it.More();
       it.Next()) {
    ++count;
  }
  return count;
}

std::unique_ptr<OcctShape> compound_get_child(
    const OcctShape& c,
    std::size_t index) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(c, "compound_get_child");
  std::size_t current = 0;
  for (TopoDS_Iterator it(c.shape, /*cumOri=*/true, /*cumLoc=*/true);
       it.More();
       it.Next(), ++current) {
    if (current == index) {
      return make_shape(it.Value());
    }
  }
  throw std::runtime_error("compound_get_child: index " +
                           std::to_string(index) +
                           " out of range for shape with " +
                           std::to_string(current) + " children");
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Vertex / Edge / Face point and tolerance queries
// ---------------------------------------------------------------------------

std::array<double, 3> vertex_point(const OcctShape& v) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(v, TopAbs_VERTEX, "TopAbs_VERTEX", "vertex_point");
  const gp_Pnt pt = BRep_Tool::Pnt(TopoDS::Vertex(v.shape));
  return std::array<double, 3>{pt.X(), pt.Y(), pt.Z()};
  B123D_OCCT_TRY_END
}

double vertex_tolerance(const OcctShape& v) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(v, TopAbs_VERTEX, "TopAbs_VERTEX", "vertex_tolerance");
  return BRep_Tool::Tolerance(TopoDS::Vertex(v.shape));
  B123D_OCCT_TRY_END
}

double edge_tolerance(const OcctShape& e) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(e, TopAbs_EDGE, "TopAbs_EDGE", "edge_tolerance");
  return BRep_Tool::Tolerance(TopoDS::Edge(e.shape));
  B123D_OCCT_TRY_END
}

double face_tolerance(const OcctShape& f) {
  B123D_OCCT_TRY_BEGIN
  require_shape_type(f, TopAbs_FACE, "TopAbs_FACE", "face_tolerance");
  return BRep_Tool::Tolerance(TopoDS::Face(f.shape));
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Bounding box and global mass properties
// ---------------------------------------------------------------------------

BBoxData shape_bounding_box(
    const OcctShape& s,
    bool optimal,
    double tolerance) {
  B123D_OCCT_TRY_BEGIN
  if (s.shape.IsNull()) {
    return BBoxData{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true};
  }
  Bnd_Box box;
  if (optimal) {
    BRepBndLib::AddOptimal(s.shape, box, /*useTriangulation=*/true,
                           /*useShapeTolerance=*/false);
  } else {
    BRepBndLib::Add(s.shape, box, /*useTriangulation=*/true);
  }
  if (box.IsVoid()) {
    return BBoxData{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true};
  }
  if (tolerance > 0.0) {
    box.Enlarge(tolerance);
  }
  double xmin = 0.0, ymin = 0.0, zmin = 0.0;
  double xmax = 0.0, ymax = 0.0, zmax = 0.0;
  box.Get(xmin, ymin, zmin, xmax, ymax, zmax);
  return BBoxData{xmin, ymin, zmin, xmax, ymax, zmax, false};
  B123D_OCCT_TRY_END
}

MassPropsData shape_linear_props(const OcctShape& s) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(s, "shape_linear_props");
  GProp_GProps props;
  BRepGProp::LinearProperties(s.shape, props);
  return extract_mass_props(props);
  B123D_OCCT_TRY_END
}

MassPropsData shape_surface_props(const OcctShape& s) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(s, "shape_surface_props");
  GProp_GProps props;
  BRepGProp::SurfaceProperties(s.shape, props);
  return extract_mass_props(props);
  B123D_OCCT_TRY_END
}

MassPropsData shape_volume_props(const OcctShape& s) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(s, "shape_volume_props");
  GProp_GProps props;
  BRepGProp::VolumeProperties(s.shape, props);
  return extract_mass_props(props);
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// BRepTools_History queries
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> history_modified(
    const OcctBRepHistory& h,
    const OcctShape& s) {
  B123D_OCCT_TRY_BEGIN
  if (h.history.IsNull()) {
    throw std::runtime_error("history_modified: null BRepTools_History");
  }
  require_non_null_shape(s, "history_modified");
  return list_to_unique_compound(h.history->Modified(s.shape));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> history_generated(
    const OcctBRepHistory& h,
    const OcctShape& s) {
  B123D_OCCT_TRY_BEGIN
  if (h.history.IsNull()) {
    throw std::runtime_error("history_generated: null BRepTools_History");
  }
  require_non_null_shape(s, "history_generated");
  return list_to_unique_compound(h.history->Generated(s.shape));
  B123D_OCCT_TRY_END
}

bool history_is_deleted(const OcctBRepHistory& h, const OcctShape& s) {
  B123D_OCCT_TRY_BEGIN
  if (h.history.IsNull()) {
    throw std::runtime_error("history_is_deleted: null BRepTools_History");
  }
  require_non_null_shape(s, "history_is_deleted");
  return h.history->IsRemoved(s.shape);
  B123D_OCCT_TRY_END
}

// ---------------------------------------------------------------------------
// Location (rigid 4x4 row-major transform)
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> shape_located(
    const OcctShape& s,
    const std::array<double, 16>& mat4x4) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(s, "shape_located");
  if (std::abs(mat4x4[12]) > 1e-9 || std::abs(mat4x4[13]) > 1e-9 ||
      std::abs(mat4x4[14]) > 1e-9 || std::abs(mat4x4[15] - 1.0) > 1e-9) {
    throw std::runtime_error(
        "shape_located: bottom row of row-major 4x4 matrix must be [0, 0, 0, 1]");
  }
  const bool is_identity =
      std::abs(mat4x4[0] - 1.0) <= 1e-12 && std::abs(mat4x4[1]) <= 1e-12 &&
      std::abs(mat4x4[2]) <= 1e-12 && std::abs(mat4x4[3]) <= 1e-12 &&
      std::abs(mat4x4[4]) <= 1e-12 && std::abs(mat4x4[5] - 1.0) <= 1e-12 &&
      std::abs(mat4x4[6]) <= 1e-12 && std::abs(mat4x4[7]) <= 1e-12 &&
      std::abs(mat4x4[8]) <= 1e-12 && std::abs(mat4x4[9]) <= 1e-12 &&
      std::abs(mat4x4[10] - 1.0) <= 1e-12 && std::abs(mat4x4[11]) <= 1e-12;
  if (is_identity) {
    return make_shape(s.shape.Located(TopLoc_Location()));
  }
  gp_Trsf trsf;
  trsf.SetValues(
      mat4x4[0], mat4x4[1], mat4x4[2], mat4x4[3],
      mat4x4[4], mat4x4[5], mat4x4[6], mat4x4[7],
      mat4x4[8], mat4x4[9], mat4x4[10], mat4x4[11]);
  return make_shape(s.shape.Located(TopLoc_Location(trsf), /*theRaiseExc=*/true));
  B123D_OCCT_TRY_END
}

std::array<double, 16> shape_get_location(const OcctShape& s) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(s, "shape_get_location");
  const gp_Trsf trsf = s.shape.Location().Transformation();
  return std::array<double, 16>{
      trsf.Value(1, 1), trsf.Value(1, 2), trsf.Value(1, 3), trsf.Value(1, 4),
      trsf.Value(2, 1), trsf.Value(2, 2), trsf.Value(2, 3), trsf.Value(2, 4),
      trsf.Value(3, 1), trsf.Value(3, 2), trsf.Value(3, 3), trsf.Value(3, 4),
      0.0, 0.0, 0.0, 1.0,
  };
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
