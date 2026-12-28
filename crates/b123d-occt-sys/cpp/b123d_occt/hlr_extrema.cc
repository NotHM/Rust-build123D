#include "b123d_occt/hlr_extrema.h"
#include "b123d-occt-sys/src/hlr_extrema.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <BRepExtrema_DistShapeShape.hxx>
#include <BRepExtrema_SupportType.hxx>
#include <BRepLib.hxx>
#include <BRepLib_ToolTriangulatedShape.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRepTools.hxx>
#include <BRep_Tool.hxx>
#include <Font_BRepFont.hxx>
#include <Font_BRepTextBuilder.hxx>
#include <Font_FontAspect.hxx>
#include <Font_StrictLevel.hxx>
#include <GccEnt_Position.hxx>
#include <Geom2dAdaptor_Curve.hxx>
#include <Geom2dGcc_Circ2d2TanRad.hxx>
#include <Geom2dGcc_Circ2d3Tan.hxx>
#include <Geom2dGcc_Lin2d2Tan.hxx>
#include <Geom2dGcc_QualifiedCurve.hxx>
#include <Geom2d_CartesianPoint.hxx>
#include <Geom2d_Point.hxx>
#include <Graphic3d_HorizontalTextAlignment.hxx>
#include <Graphic3d_VerticalTextAlignment.hxx>
#include <HLRAlgo_Projector.hxx>
#include <HLRBRep_Algo.hxx>
#include <HLRBRep_HLRToShape.hxx>
#include <NCollection_String.hxx>
#include <NCollection_Vec3.hxx>
#include <Poly_Triangle.hxx>
#include <Poly_Triangulation.hxx>
#include <TCollection_AsciiString.hxx>
#include <TopAbs_Orientation.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>
#include <gp_Ax2.hxx>
#include <gp_Ax3.hxx>
#include <gp_Circ2d.hxx>
#include <gp_Dir.hxx>
#include <gp_Dir2d.hxx>
#include <gp_Lin2d.hxx>
#include <gp_Pnt.hxx>
#include <gp_Pnt2d.hxx>
#include <gp_Trsf.hxx>
#include <gp_Vec.hxx>

namespace b123d::occt {

namespace {

std::unique_ptr<OcctShape> extract_hlr_compound(
    TopoDS_Shape compound,
    bool build_3d_curves,
    double curve_3d_tol) {
  if (compound.IsNull() || !TopExp_Explorer(compound, TopAbs_EDGE).More()) {
    return nullptr;
  }
  if (build_3d_curves) {
    (void)BRepLib::BuildCurves3d(compound, curve_3d_tol);
  }
  return make_shape(std::move(compound));
}

std::uint8_t encode_extrema_support(BRepExtrema_SupportType st) {
  switch (st) {
    case BRepExtrema_IsVertex:
      return 0;
    case BRepExtrema_IsOnEdge:
      return 1;
    case BRepExtrema_IsInFace:
      return 2;
  }
  return 0;
}

void run_dist_shape_shape(
    const OcctShape& s1,
    const OcctShape& s2,
    double deflection,
    bool parallel,
    BRepExtrema_DistShapeShape& dist) {
  if (s1.shape.IsNull() || s2.shape.IsNull()) {
    throw std::runtime_error(
        "BRepExtrema_DistShapeShape: input shape must not be null");
  }
  dist.LoadS1(s1.shape);
  dist.LoadS2(s2.shape);
  if (deflection > 0.0) {
    dist.SetDeflection(deflection);
  }
  dist.SetMultiThread(parallel);
  if (!dist.Perform() || !dist.IsDone()) {
    throw std::runtime_error("BRepExtrema_DistShapeShape::Perform failed");
  }
}

GccEnt_Position decode_gcc_curve_qualifier(std::uint8_t qual) {
  switch (qual) {
    case 0:
    case 4:
      return GccEnt_unqualified;
    case 1:
      return GccEnt_enclosing;
    case 2:
      return GccEnt_enclosed;
    case 3:
      return GccEnt_outside;
    default:
      throw std::invalid_argument("Geom2dGcc: invalid GccEnt_Position value");
  }
}

std::uint8_t encode_gcc_position(GccEnt_Position pos) {
  switch (pos) {
    case GccEnt_unqualified:
      return 0;
    case GccEnt_enclosing:
      return 1;
    case GccEnt_enclosed:
      return 2;
    case GccEnt_outside:
      return 3;
    case GccEnt_noqualifier:
      return 4;
  }
  return 0;
}

Geom2dGcc_QualifiedCurve make_qualified_curve(
    const OcctGeom2dCurve& c,
    std::uint8_t qual) {
  if (c.curve.IsNull()) {
    throw std::runtime_error("Geom2dGcc: input Geom2d_Curve handle is null");
  }
  Geom2dAdaptor_Curve adaptor(c.curve);
  return Geom2dGcc_QualifiedCurve(adaptor, decode_gcc_curve_qualifier(qual));
}

opencascade::handle<Geom2d_Point> make_geom2d_point(
    const std::array<double, 2>& pt) {
  if (!std::isfinite(pt[0]) || !std::isfinite(pt[1])) {
    throw std::invalid_argument("Geom2dGcc: 2D point coordinates must be finite");
  }
  return new Geom2d_CartesianPoint(pt[0], pt[1]);
}

rust::Vec<GccLine2dSolution> collect_lin2d_solutions(
    const Geom2dGcc_Lin2d2Tan& solver) {
  rust::Vec<GccLine2dSolution> out;
  if (!solver.IsDone()) {
    return out;
  }
  const int n = solver.NbSolutions();
  if (n <= 0) {
    return out;
  }
  out.reserve(static_cast<std::size_t>(n));
  for (int i = 1; i <= n; ++i) {
    const gp_Lin2d lin = solver.ThisSolution(i);
    const gp_Pnt2d& loc = lin.Location();
    const gp_Dir2d& dir = lin.Direction();

    double par_sol1 = 0.0;
    double par_arg1 = 0.0;
    gp_Pnt2d pnt1;
    solver.Tangency1(i, par_sol1, par_arg1, pnt1);

    double par_sol2 = 0.0;
    double par_arg2 = 0.0;
    gp_Pnt2d pnt2;
    solver.Tangency2(i, par_sol2, par_arg2, pnt2);

    GccEnt_Position q1 = GccEnt_unqualified;
    GccEnt_Position q2 = GccEnt_unqualified;
    solver.WhichQualifier(i, q1, q2);

    GccLine2dSolution sol{};
    sol.origin = {loc.X(), loc.Y()};
    sol.dir = {dir.X(), dir.Y()};
    sol.tan1_point = {pnt1.X(), pnt1.Y()};
    sol.tan1_par_sol = par_sol1;
    sol.tan1_par_arg = par_arg1;
    sol.tan2_point = {pnt2.X(), pnt2.Y()};
    sol.tan2_par_sol = par_sol2;
    sol.tan2_par_arg = par_arg2;
    sol.qual1 = encode_gcc_position(q1);
    sol.qual2 = encode_gcc_position(q2);
    out.push_back(sol);
  }
  return out;
}

rust::Vec<GccCirc2dSolution> collect_circ2d_2tan_solutions(
    const Geom2dGcc_Circ2d2TanRad& solver) {
  rust::Vec<GccCirc2dSolution> out;
  if (!solver.IsDone()) {
    return out;
  }
  const int n = solver.NbSolutions();
  if (n <= 0) {
    return out;
  }
  out.reserve(static_cast<std::size_t>(n));
  for (int i = 1; i <= n; ++i) {
    const gp_Circ2d circ = solver.ThisSolution(i);
    const gp_Pnt2d& center = circ.Location();
    const gp_Dir2d x_dir = circ.XAxis().Direction();

    double par_sol1 = 0.0;
    double par_arg1 = 0.0;
    gp_Pnt2d pnt1;
    solver.Tangency1(i, par_sol1, par_arg1, pnt1);

    double par_sol2 = 0.0;
    double par_arg2 = 0.0;
    gp_Pnt2d pnt2;
    solver.Tangency2(i, par_sol2, par_arg2, pnt2);

    GccEnt_Position q1 = GccEnt_unqualified;
    GccEnt_Position q2 = GccEnt_unqualified;
    solver.WhichQualifier(i, q1, q2);

    GccCirc2dSolution sol{};
    sol.center = {center.X(), center.Y()};
    sol.x_dir = {x_dir.X(), x_dir.Y()};
    sol.radius = circ.Radius();
    sol.tan1_point = {pnt1.X(), pnt1.Y()};
    sol.tan1_par_sol = par_sol1;
    sol.tan1_par_arg = par_arg1;
    sol.tan2_point = {pnt2.X(), pnt2.Y()};
    sol.tan2_par_sol = par_sol2;
    sol.tan2_par_arg = par_arg2;
    sol.has_tan3 = false;
    sol.tan3_point = {0.0, 0.0};
    sol.tan3_par_sol = 0.0;
    sol.tan3_par_arg = 0.0;
    sol.qual1 = encode_gcc_position(q1);
    sol.qual2 = encode_gcc_position(q2);
    sol.qual3 = encode_gcc_position(GccEnt_noqualifier);
    out.push_back(sol);
  }
  return out;
}

rust::Vec<GccCirc2dSolution> collect_circ2d_3tan_solutions(
    const Geom2dGcc_Circ2d3Tan& solver) {
  rust::Vec<GccCirc2dSolution> out;
  if (!solver.IsDone()) {
    return out;
  }
  const int n = solver.NbSolutions();
  if (n <= 0) {
    return out;
  }
  out.reserve(static_cast<std::size_t>(n));
  for (int i = 1; i <= n; ++i) {
    const gp_Circ2d circ = solver.ThisSolution(i);
    const gp_Pnt2d& center = circ.Location();
    const gp_Dir2d x_dir = circ.XAxis().Direction();

    double par_sol1 = 0.0;
    double par_arg1 = 0.0;
    gp_Pnt2d pnt1;
    solver.Tangency1(i, par_sol1, par_arg1, pnt1);

    double par_sol2 = 0.0;
    double par_arg2 = 0.0;
    gp_Pnt2d pnt2;
    solver.Tangency2(i, par_sol2, par_arg2, pnt2);

    double par_sol3 = 0.0;
    double par_arg3 = 0.0;
    gp_Pnt2d pnt3;
    solver.Tangency3(i, par_sol3, par_arg3, pnt3);

    GccEnt_Position q1 = GccEnt_unqualified;
    GccEnt_Position q2 = GccEnt_unqualified;
    GccEnt_Position q3 = GccEnt_unqualified;
    solver.WhichQualifier(i, q1, q2, q3);

    GccCirc2dSolution sol{};
    sol.center = {center.X(), center.Y()};
    sol.x_dir = {x_dir.X(), x_dir.Y()};
    sol.radius = circ.Radius();
    sol.tan1_point = {pnt1.X(), pnt1.Y()};
    sol.tan1_par_sol = par_sol1;
    sol.tan1_par_arg = par_arg1;
    sol.tan2_point = {pnt2.X(), pnt2.Y()};
    sol.tan2_par_sol = par_sol2;
    sol.tan2_par_arg = par_arg2;
    sol.has_tan3 = true;
    sol.tan3_point = {pnt3.X(), pnt3.Y()};
    sol.tan3_par_sol = par_sol3;
    sol.tan3_par_arg = par_arg3;
    sol.qual1 = encode_gcc_position(q1);
    sol.qual2 = encode_gcc_position(q2);
    sol.qual3 = encode_gcc_position(q3);
    out.push_back(sol);
  }
  return out;
}

TriangulationData extract_face_triangulation_impl(
    const TopoDS_Face& face,
    const opencascade::handle<Poly_Triangulation>& tri_ref,
    const TopLoc_Location& loc,
    bool apply_location,
    bool orient_triangles,
    bool compute_normals) {
  opencascade::handle<Poly_Triangulation> work = tri_ref;
  if (compute_normals && !work->HasNormals() && work->NbNodes() > 0) {
    work = tri_ref->Copy();
    if (BRep_Tool::IsGeometric(face)) {
      const TopoDS_Face forward_face =
          TopoDS::Face(face.Oriented(TopAbs_FORWARD).Located(TopLoc_Location()));
      BRepLib_ToolTriangulatedShape::ComputeNormals(forward_face, work);
    }
    if (!work->HasNormals() && work->NbTriangles() > 0) {
      work->ComputeNormals();
    }
  }

  const int nb_nodes = work->NbNodes();
  const int nb_tris = work->NbTriangles();
  const bool has_loc = apply_location && !loc.IsIdentity();
  const gp_Trsf trsf = has_loc ? loc.Transformation() : gp_Trsf();
  const bool is_reversed = (face.Orientation() == TopAbs_REVERSED);
  const bool flip_normals = orient_triangles && is_reversed;
  const bool flip_winding =
      orient_triangles ? (is_reversed != (has_loc && trsf.IsNegative())) : false;

  TriangulationData out{};
  out.deflection = work->Deflection();
  out.has_uvs = work->HasUVNodes();
  out.has_normals = work->HasNormals();

  if (nb_nodes > 0) {
    out.nodes.reserve(static_cast<std::size_t>(nb_nodes) * 3);
    for (int i = 1; i <= nb_nodes; ++i) {
      gp_Pnt p = work->Node(i);
      if (has_loc) {
        p.Transform(trsf);
      }
      out.nodes.push_back(p.X());
      out.nodes.push_back(p.Y());
      out.nodes.push_back(p.Z());
    }

    if (out.has_uvs) {
      out.uvs.reserve(static_cast<std::size_t>(nb_nodes) * 2);
      for (int i = 1; i <= nb_nodes; ++i) {
        const gp_Pnt2d uv = work->UVNode(i);
        out.uvs.push_back(uv.X());
        out.uvs.push_back(uv.Y());
      }
    }

    if (out.has_normals) {
      out.normals.reserve(static_cast<std::size_t>(nb_nodes) * 3);
      for (int i = 1; i <= nb_nodes; ++i) {
        NCollection_Vec3<float> n;
        work->Normal(i, n);
        double nx = static_cast<double>(n.x());
        double ny = static_cast<double>(n.y());
        double nz = static_cast<double>(n.z());
        if (has_loc) {
          gp_Vec nv(nx, ny, nz);
          const double sq_mag = nv.SquareMagnitude();
          if (sq_mag > 1.0e-30) {
            nv.Transform(trsf);
            const double tr_mag = nv.Magnitude();
            if (tr_mag > 1.0e-15) {
              nx = nv.X() / tr_mag;
              ny = nv.Y() / tr_mag;
              nz = nv.Z() / tr_mag;
            }
          }
        }
        if (flip_normals) {
          nx = -nx;
          ny = -ny;
          nz = -nz;
        }
        out.normals.push_back(static_cast<float>(nx));
        out.normals.push_back(static_cast<float>(ny));
        out.normals.push_back(static_cast<float>(nz));
      }
    }
  }

  if (nb_tris > 0) {
    out.triangles.reserve(static_cast<std::size_t>(nb_tris) * 3);
    for (int i = 1; i <= nb_tris; ++i) {
      int n1 = 0;
      int n2 = 0;
      int n3 = 0;
      work->Triangle(i).Get(n1, n2, n3);
      if (n1 < 1 || n1 > nb_nodes || n2 < 1 || n2 > nb_nodes || n3 < 1 ||
          n3 > nb_nodes) {
        throw std::runtime_error(
            "Poly_Triangulation contains out-of-bounds 1-based triangle index");
      }
      const auto i0 = static_cast<std::uint32_t>(n1 - 1);
      const auto i1 = static_cast<std::uint32_t>(n2 - 1);
      const auto i2 = static_cast<std::uint32_t>(n3 - 1);
      out.triangles.push_back(i0);
      if (flip_winding) {
        out.triangles.push_back(i2);
        out.triangles.push_back(i1);
      } else {
        out.triangles.push_back(i1);
        out.triangles.push_back(i2);
      }
    }
  }

  return out;
}

Font_FontAspect decode_font_aspect(std::uint8_t aspect) {
  switch (aspect) {
    case 0:
      return Font_FontAspect_Regular;
    case 1:
      return Font_FontAspect_Bold;
    case 2:
      return Font_FontAspect_Italic;
    case 3:
      return Font_FontAspect_BoldItalic;
    default:
      throw std::invalid_argument("Font_BRepFont: invalid font_aspect value");
  }
}

Graphic3d_HorizontalTextAlignment decode_h_align(std::uint8_t h_align) {
  switch (h_align) {
    case 0:
      return Graphic3d_HTA_LEFT;
    case 1:
      return Graphic3d_HTA_CENTER;
    case 2:
      return Graphic3d_HTA_RIGHT;
    default:
      throw std::invalid_argument(
          "Font_BRepTextBuilder: invalid horizontal alignment value");
  }
}

Graphic3d_VerticalTextAlignment decode_v_align(std::uint8_t v_align) {
  switch (v_align) {
    case 0:
      return Graphic3d_VTA_BOTTOM;
    case 1:
      return Graphic3d_VTA_CENTER;
    case 2:
      return Graphic3d_VTA_TOP;
    case 3:
      return Graphic3d_VTA_TOPFIRSTLINE;
    default:
      throw std::invalid_argument(
          "Font_BRepTextBuilder: invalid vertical alignment value");
  }
}

void init_font_by_name(
    Font_BRepFont& font,
    rust::Str font_name,
    std::uint8_t font_aspect,
    double size) {
  if (!(size > 0.0) || !std::isfinite(size)) {
    throw std::invalid_argument("Font_BRepFont: font size must be positive");
  }
  const Font_FontAspect aspect = decode_font_aspect(font_aspect);
  const std::string name_utf8(font_name.data(), font_name.size());
  const TCollection_AsciiString ascii_name(
      name_utf8.c_str(), static_cast<int>(name_utf8.size()));
  if (!font.FindAndInit(ascii_name, aspect, size, Font_StrictLevel_Any)) {
    throw std::runtime_error(
        "Font_BRepFont::FindAndInit failed for font: " + name_utf8);
  }
}

void init_font_by_path(
    Font_BRepFont& font,
    rust::Str font_path,
    std::int32_t face_id,
    double size) {
  if (font_path.empty()) {
    throw std::invalid_argument("Font_BRepFont: font_path must not be empty");
  }
  if (face_id < 0) {
    throw std::invalid_argument("Font_BRepFont: face_id must be non-negative");
  }
  if (!(size > 0.0) || !std::isfinite(size)) {
    throw std::invalid_argument("Font_BRepFont: font size must be positive");
  }
  const std::string path_utf8(font_path.data(), font_path.size());
  if (!font.Init(
          NCollection_String(path_utf8.c_str()),
          size,
          static_cast<int>(face_id))) {
    throw std::runtime_error(
        "Font_BRepFont::Init failed for path: " + path_utf8);
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// OcctHlrResult lifecycle & move-out accessors
// -----------------------------------------------------------------------------

OcctHlrResult::OcctHlrResult() = default;
OcctHlrResult::~OcctHlrResult() = default;
OcctHlrResult::OcctHlrResult(OcctHlrResult&&) noexcept = default;
OcctHlrResult& OcctHlrResult::operator=(OcctHlrResult&&) noexcept = default;

std::unique_ptr<OcctShape> hlr_result_take_visible_sharp(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.visible_sharp);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_visible_smooth(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.visible_smooth);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_visible_sewn(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.visible_sewn);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_visible_outline(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.visible_outline);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_visible_iso(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.visible_iso);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_hidden_sharp(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.hidden_sharp);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_hidden_smooth(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.hidden_smooth);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_hidden_sewn(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.hidden_sewn);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_hidden_outline(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.hidden_outline);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> hlr_result_take_hidden_iso(OcctHlrResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.hidden_iso);
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Hidden Line Removal (HLRBRep_Algo + HLRBRep_HLRToShape)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctHlrResult> hlr_project(
    const OcctShape& shape,
    const HlrCamera& camera) {
  B123D_OCCT_TRY_BEGIN
  if (shape.shape.IsNull()) {
    throw std::runtime_error("hlr_project: input shape must not be null");
  }

  const gp_Pnt origin(camera.origin[0], camera.origin[1], camera.origin[2]);
  const gp_Dir dir(camera.dir[0], camera.dir[1], camera.dir[2]);
  const gp_Dir x_dir(camera.x_dir[0], camera.x_dir[1], camera.x_dir[2]);
  const gp_Ax2 ax2(origin, dir, x_dir);

  const HLRAlgo_Projector projector =
      (camera.focus > 0.0) ? HLRAlgo_Projector(ax2, camera.focus)
                           : HLRAlgo_Projector(ax2);

  opencascade::handle<HLRBRep_Algo> algo = new HLRBRep_Algo();
  const int nb_iso =
      camera.nb_iso > 0 ? static_cast<int>(camera.nb_iso) : 0;
  algo->Add(shape.shape, nb_iso);
  algo->Projector(projector);
  algo->Update();
  algo->Hide();

  HLRBRep_HLRToShape extractor(algo);
  const double tol =
      (camera.curve_3d_tol > 0.0) ? camera.curve_3d_tol : 1.0e-6;

  auto out = std::make_unique<OcctHlrResult>();
  out->visible_sharp = extract_hlr_compound(
      extractor.VCompound(), camera.build_3d_curves, tol);
  out->visible_smooth = extract_hlr_compound(
      extractor.Rg1LineVCompound(), camera.build_3d_curves, tol);
  out->visible_sewn = extract_hlr_compound(
      extractor.RgNLineVCompound(), camera.build_3d_curves, tol);
  out->visible_outline = extract_hlr_compound(
      extractor.OutLineVCompound(), camera.build_3d_curves, tol);
  out->visible_iso = extract_hlr_compound(
      extractor.IsoLineVCompound(), camera.build_3d_curves, tol);

  out->hidden_sharp = extract_hlr_compound(
      extractor.HCompound(), camera.build_3d_curves, tol);
  out->hidden_smooth = extract_hlr_compound(
      extractor.Rg1LineHCompound(), camera.build_3d_curves, tol);
  out->hidden_sewn = extract_hlr_compound(
      extractor.RgNLineHCompound(), camera.build_3d_curves, tol);
  out->hidden_outline = extract_hlr_compound(
      extractor.OutLineHCompound(), camera.build_3d_curves, tol);
  out->hidden_iso = extract_hlr_compound(
      extractor.IsoLineHCompound(), camera.build_3d_curves, tol);

  return out;
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Minimum distance & extrema (BRepExtrema_DistShapeShape)
// -----------------------------------------------------------------------------

ExtremaResult extrema_dist_shape_shape(
    const OcctShape& s1,
    const OcctShape& s2,
    double deflection,
    bool parallel) {
  B123D_OCCT_TRY_BEGIN
  BRepExtrema_DistShapeShape dist;
  run_dist_shape_shape(s1, s2, deflection, parallel, dist);

  ExtremaResult res{};
  res.distance = dist.Value();
  res.inner_solution = dist.InnerSolution();

  const int n = dist.NbSolution();
  if (n > 0) {
    res.solutions.reserve(static_cast<std::size_t>(n));
    for (int i = 1; i <= n; ++i) {
      const gp_Pnt& p1 = dist.PointOnShape1(i);
      const gp_Pnt& p2 = dist.PointOnShape2(i);
      const BRepExtrema_SupportType st1 = dist.SupportTypeShape1(i);
      const BRepExtrema_SupportType st2 = dist.SupportTypeShape2(i);

      ExtremaSolution sol{};
      sol.point1 = {p1.X(), p1.Y(), p1.Z()};
      sol.point2 = {p2.X(), p2.Y(), p2.Z()};
      sol.support_type1 = encode_extrema_support(st1);
      sol.support_type2 = encode_extrema_support(st2);

      sol.has_edge_param1 = false;
      sol.edge_param1 = 0.0;
      sol.has_edge_param2 = false;
      sol.edge_param2 = 0.0;
      sol.has_face_uv1 = false;
      sol.face_u1 = 0.0;
      sol.face_v1 = 0.0;
      sol.has_face_uv2 = false;
      sol.face_u2 = 0.0;
      sol.face_v2 = 0.0;

      if (st1 == BRepExtrema_IsOnEdge) {
        dist.ParOnEdgeS1(i, sol.edge_param1);
        sol.has_edge_param1 = true;
      } else if (st1 == BRepExtrema_IsInFace) {
        dist.ParOnFaceS1(i, sol.face_u1, sol.face_v1);
        sol.has_face_uv1 = true;
      }

      if (st2 == BRepExtrema_IsOnEdge) {
        dist.ParOnEdgeS2(i, sol.edge_param2);
        sol.has_edge_param2 = true;
      } else if (st2 == BRepExtrema_IsInFace) {
        dist.ParOnFaceS2(i, sol.face_u2, sol.face_v2);
        sol.has_face_uv2 = true;
      }

      res.solutions.push_back(sol);
    }
  }
  return res;
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> extrema_support_on_shape1(
    const OcctShape& s1,
    const OcctShape& s2,
    std::int32_t solution_index_1based,
    double deflection) {
  B123D_OCCT_TRY_BEGIN
  BRepExtrema_DistShapeShape dist;
  run_dist_shape_shape(s1, s2, deflection, /*parallel=*/false, dist);

  const int idx = static_cast<int>(solution_index_1based);
  if (idx < 1 || idx > dist.NbSolution()) {
    throw std::out_of_range(
        "extrema_support_on_shape1: 1-based solution index out of range");
  }
  return make_shape(dist.SupportOnShape1(idx));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> extrema_support_on_shape2(
    const OcctShape& s1,
    const OcctShape& s2,
    std::int32_t solution_index_1based,
    double deflection) {
  B123D_OCCT_TRY_BEGIN
  BRepExtrema_DistShapeShape dist;
  run_dist_shape_shape(s1, s2, deflection, /*parallel=*/false, dist);

  const int idx = static_cast<int>(solution_index_1based);
  if (idx < 1 || idx > dist.NbSolution()) {
    throw std::out_of_range(
        "extrema_support_on_shape2: 1-based solution index out of range");
  }
  return make_shape(dist.SupportOnShape2(idx));
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// 2D Geometric Constraint Solvers (Geom2dGcc_*)
// -----------------------------------------------------------------------------

rust::Vec<GccLine2dSolution> gcc_lin2d_2tan_curves(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const OcctGeom2dCurve& c2,
    std::uint8_t qual2,
    double tol_ang) {
  B123D_OCCT_TRY_BEGIN
  const Geom2dGcc_QualifiedCurve qc1 = make_qualified_curve(c1, qual1);
  const Geom2dGcc_QualifiedCurve qc2 = make_qualified_curve(c2, qual2);
  Geom2dGcc_Lin2d2Tan solver(qc1, qc2, tol_ang);
  return collect_lin2d_solutions(solver);
  B123D_OCCT_TRY_END
}

rust::Vec<GccLine2dSolution> gcc_lin2d_2tan_curve_point(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const std::array<double, 2>& pt,
    double tol_ang) {
  B123D_OCCT_TRY_BEGIN
  if (!std::isfinite(pt[0]) || !std::isfinite(pt[1])) {
    throw std::invalid_argument("Geom2dGcc: 2D point coordinates must be finite");
  }
  const Geom2dGcc_QualifiedCurve qc1 = make_qualified_curve(c1, qual1);
  const gp_Pnt2d p(pt[0], pt[1]);
  Geom2dGcc_Lin2d2Tan solver(qc1, p, tol_ang);
  return collect_lin2d_solutions(solver);
  B123D_OCCT_TRY_END
}

rust::Vec<GccCirc2dSolution> gcc_circ2d_2tan_rad_curves(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const OcctGeom2dCurve& c2,
    std::uint8_t qual2,
    double radius,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  const Geom2dGcc_QualifiedCurve qc1 = make_qualified_curve(c1, qual1);
  const Geom2dGcc_QualifiedCurve qc2 = make_qualified_curve(c2, qual2);
  Geom2dGcc_Circ2d2TanRad solver(qc1, qc2, radius, tol);
  return collect_circ2d_2tan_solutions(solver);
  B123D_OCCT_TRY_END
}

rust::Vec<GccCirc2dSolution> gcc_circ2d_2tan_rad_curve_point(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const std::array<double, 2>& pt,
    double radius,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  const Geom2dGcc_QualifiedCurve qc1 = make_qualified_curve(c1, qual1);
  const opencascade::handle<Geom2d_Point> p = make_geom2d_point(pt);
  Geom2dGcc_Circ2d2TanRad solver(qc1, p, radius, tol);
  return collect_circ2d_2tan_solutions(solver);
  B123D_OCCT_TRY_END
}

rust::Vec<GccCirc2dSolution> gcc_circ2d_2tan_rad_points(
    const std::array<double, 2>& p1,
    const std::array<double, 2>& p2,
    double radius,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  const opencascade::handle<Geom2d_Point> gp1 = make_geom2d_point(p1);
  const opencascade::handle<Geom2d_Point> gp2 = make_geom2d_point(p2);
  Geom2dGcc_Circ2d2TanRad solver(gp1, gp2, radius, tol);
  return collect_circ2d_2tan_solutions(solver);
  B123D_OCCT_TRY_END
}

rust::Vec<GccCirc2dSolution> gcc_circ2d_3tan_curves(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const OcctGeom2dCurve& c2,
    std::uint8_t qual2,
    const OcctGeom2dCurve& c3,
    std::uint8_t qual3,
    double tol,
    double param1,
    double param2,
    double param3) {
  B123D_OCCT_TRY_BEGIN
  const Geom2dGcc_QualifiedCurve qc1 = make_qualified_curve(c1, qual1);
  const Geom2dGcc_QualifiedCurve qc2 = make_qualified_curve(c2, qual2);
  const Geom2dGcc_QualifiedCurve qc3 = make_qualified_curve(c3, qual3);
  Geom2dGcc_Circ2d3Tan solver(qc1, qc2, qc3, tol, param1, param2, param3);
  return collect_circ2d_3tan_solutions(solver);
  B123D_OCCT_TRY_END
}

rust::Vec<GccCirc2dSolution> gcc_circ2d_3tan_2curves_point(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const OcctGeom2dCurve& c2,
    std::uint8_t qual2,
    const std::array<double, 2>& pt,
    double tol,
    double param1,
    double param2) {
  B123D_OCCT_TRY_BEGIN
  const Geom2dGcc_QualifiedCurve qc1 = make_qualified_curve(c1, qual1);
  const Geom2dGcc_QualifiedCurve qc2 = make_qualified_curve(c2, qual2);
  const opencascade::handle<Geom2d_Point> p = make_geom2d_point(pt);
  Geom2dGcc_Circ2d3Tan solver(qc1, qc2, p, tol, param1, param2);
  return collect_circ2d_3tan_solutions(solver);
  B123D_OCCT_TRY_END
}

rust::Vec<GccCirc2dSolution> gcc_circ2d_3tan_1curve_2points(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const std::array<double, 2>& pt1,
    const std::array<double, 2>& pt2,
    double tol,
    double param1) {
  B123D_OCCT_TRY_BEGIN
  const Geom2dGcc_QualifiedCurve qc1 = make_qualified_curve(c1, qual1);
  const opencascade::handle<Geom2d_Point> p1 = make_geom2d_point(pt1);
  const opencascade::handle<Geom2d_Point> p2 = make_geom2d_point(pt2);
  Geom2dGcc_Circ2d3Tan solver(qc1, p1, p2, tol, param1);
  return collect_circ2d_3tan_solutions(solver);
  B123D_OCCT_TRY_END
}

rust::Vec<GccCirc2dSolution> gcc_circ2d_3tan_3points(
    const std::array<double, 2>& pt1,
    const std::array<double, 2>& pt2,
    const std::array<double, 2>& pt3,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  const opencascade::handle<Geom2d_Point> p1 = make_geom2d_point(pt1);
  const opencascade::handle<Geom2d_Point> p2 = make_geom2d_point(pt2);
  const opencascade::handle<Geom2d_Point> p3 = make_geom2d_point(pt3);
  Geom2dGcc_Circ2d3Tan solver(p1, p2, p3, tol);
  return collect_circ2d_3tan_solutions(solver);
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Meshing & Triangulation Extraction (BRepMesh_IncrementalMesh + Poly_Triangulation)
// -----------------------------------------------------------------------------

void mesh_incremental(
    const OcctShape& shape,
    double lin_deflection,
    bool is_relative,
    double ang_deflection,
    bool parallel) {
  B123D_OCCT_TRY_BEGIN
  if (shape.shape.IsNull()) {
    throw std::runtime_error("mesh_incremental: input shape must not be null");
  }
  BRepMesh_IncrementalMesh mesher(
      shape.shape, lin_deflection, is_relative, ang_deflection, parallel);
  (void)mesher;
  B123D_OCCT_TRY_END
}

bool mesh_has_triangulation(
    const OcctShape& shape,
    double lin_deflection,
    bool check_free_edges) {
  B123D_OCCT_TRY_BEGIN
  if (shape.shape.IsNull()) {
    return false;
  }
  return BRepTools::Triangulation(
      shape.shape, lin_deflection, check_free_edges);
  B123D_OCCT_TRY_END
}

void mesh_clean_triangulation(const OcctShape& shape, bool force) {
  B123D_OCCT_TRY_BEGIN
  if (shape.shape.IsNull()) {
    return;
  }
  BRepTools::Clean(shape.shape, force);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctTriangulation> face_get_triangulation(
    const OcctShape& face) {
  B123D_OCCT_TRY_BEGIN
  if (face.shape.IsNull()) {
    throw std::runtime_error(
        "face_get_triangulation: input shape must not be null");
  }
  if (face.shape.ShapeType() != TopAbs_FACE) {
    throw std::runtime_error(
        "face_get_triangulation: input shape is not a TopAbs_FACE");
  }
  TopLoc_Location loc;
  const opencascade::handle<Poly_Triangulation>& tri =
      BRep_Tool::Triangulation(TopoDS::Face(face.shape), loc);
  if (tri.IsNull()) {
    return nullptr;
  }
  return make_triangulation(tri);
  B123D_OCCT_TRY_END
}

TriangulationData triangulation_extract(
    const OcctTriangulation& tri,
    bool compute_normals) {
  B123D_OCCT_TRY_BEGIN
  if (tri.triangulation.IsNull()) {
    throw std::runtime_error(
        "triangulation_extract: Poly_Triangulation handle is null");
  }

  opencascade::handle<Poly_Triangulation> work = tri.triangulation;
  if (compute_normals && !work->HasNormals() && work->NbNodes() > 0 &&
      work->NbTriangles() > 0) {
    work = tri.triangulation->Copy();
    work->ComputeNormals();
  }

  const int nb_nodes = work->NbNodes();
  const int nb_tris = work->NbTriangles();

  TriangulationData out{};
  out.deflection = work->Deflection();
  out.has_uvs = work->HasUVNodes();
  out.has_normals = work->HasNormals();

  if (nb_nodes > 0) {
    out.nodes.reserve(static_cast<std::size_t>(nb_nodes) * 3);
    for (int i = 1; i <= nb_nodes; ++i) {
      const gp_Pnt p = work->Node(i);
      out.nodes.push_back(p.X());
      out.nodes.push_back(p.Y());
      out.nodes.push_back(p.Z());
    }

    if (out.has_uvs) {
      out.uvs.reserve(static_cast<std::size_t>(nb_nodes) * 2);
      for (int i = 1; i <= nb_nodes; ++i) {
        const gp_Pnt2d uv = work->UVNode(i);
        out.uvs.push_back(uv.X());
        out.uvs.push_back(uv.Y());
      }
    }

    if (out.has_normals) {
      out.normals.reserve(static_cast<std::size_t>(nb_nodes) * 3);
      for (int i = 1; i <= nb_nodes; ++i) {
        NCollection_Vec3<float> n;
        work->Normal(i, n);
        out.normals.push_back(n.x());
        out.normals.push_back(n.y());
        out.normals.push_back(n.z());
      }
    }
  }

  if (nb_tris > 0) {
    out.triangles.reserve(static_cast<std::size_t>(nb_tris) * 3);
    for (int i = 1; i <= nb_tris; ++i) {
      int n1 = 0;
      int n2 = 0;
      int n3 = 0;
      work->Triangle(i).Get(n1, n2, n3);
      if (n1 < 1 || n1 > nb_nodes || n2 < 1 || n2 > nb_nodes || n3 < 1 ||
          n3 > nb_nodes) {
        throw std::runtime_error(
            "Poly_Triangulation contains out-of-bounds 1-based triangle index");
      }
      out.triangles.push_back(static_cast<std::uint32_t>(n1 - 1));
      out.triangles.push_back(static_cast<std::uint32_t>(n2 - 1));
      out.triangles.push_back(static_cast<std::uint32_t>(n3 - 1));
    }
  }

  return out;
  B123D_OCCT_TRY_END
}

TriangulationData face_extract_triangulation(
    const OcctShape& face,
    bool apply_location,
    bool orient_triangles,
    bool compute_normals) {
  B123D_OCCT_TRY_BEGIN
  if (face.shape.IsNull()) {
    throw std::runtime_error(
        "face_extract_triangulation: input shape must not be null");
  }
  if (face.shape.ShapeType() != TopAbs_FACE) {
    throw std::runtime_error(
        "face_extract_triangulation: input shape is not a TopAbs_FACE");
  }

  const TopoDS_Face& f = TopoDS::Face(face.shape);
  TopLoc_Location loc;
  const opencascade::handle<Poly_Triangulation>& tri_ref =
      BRep_Tool::Triangulation(f, loc);
  if (tri_ref.IsNull()) {
    throw std::runtime_error(
        "face_extract_triangulation: face has no active triangulation");
  }

  return extract_face_triangulation_impl(
      f, tri_ref, loc, apply_location, orient_triangles, compute_normals);
  B123D_OCCT_TRY_END
}

TriangulationData shape_extract_triangulation(
    const OcctShape& shape,
    double lin_deflection,
    bool is_relative,
    double ang_deflection,
    bool parallel,
    bool compute_normals) {
  B123D_OCCT_TRY_BEGIN
  if (shape.shape.IsNull()) {
    throw std::runtime_error(
        "shape_extract_triangulation: input shape must not be null");
  }

  if (is_relative ||
      !BRepTools::Triangulation(shape.shape, lin_deflection, false)) {
    BRepMesh_IncrementalMesh mesher(
        shape.shape, lin_deflection, is_relative, ang_deflection, parallel);
    (void)mesher;
  }

  TriangulationData combined{};
  combined.deflection = 0.0;
  combined.has_normals = false;
  combined.has_uvs = false;

  bool any_face_nodes = false;
  bool all_have_normals = true;
  bool all_have_uvs = true;
  std::uint64_t total_nodes = 0;

  for (TopExp_Explorer exp(shape.shape, TopAbs_FACE); exp.More(); exp.Next()) {
    const TopoDS_Face& f = TopoDS::Face(exp.Current());
    TopLoc_Location loc;
    const opencascade::handle<Poly_Triangulation>& tri_ref =
        BRep_Tool::Triangulation(f, loc);
    if (tri_ref.IsNull() || tri_ref->NbNodes() <= 0) {
      continue;
    }

    TriangulationData face_data = extract_face_triangulation_impl(
        f,
        tri_ref,
        loc,
        /*apply_location=*/true,
        /*orient_triangles=*/true,
        compute_normals);

    const std::size_t face_nb_nodes = face_data.nodes.size() / 3;
    if (face_nb_nodes == 0) {
      continue;
    }
    if (total_nodes + face_nb_nodes >
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
      throw std::overflow_error(
          "shape_extract_triangulation: node count exceeds uint32_t capacity");
    }

    any_face_nodes = true;
    combined.deflection = std::max(combined.deflection, face_data.deflection);

    const auto node_offset = static_cast<std::uint32_t>(total_nodes);
    for (double v : face_data.nodes) {
      combined.nodes.push_back(v);
    }

    if (all_have_normals) {
      if (face_data.has_normals &&
          face_data.normals.size() == face_nb_nodes * 3) {
        for (float nv : face_data.normals) {
          combined.normals.push_back(nv);
        }
      } else {
        all_have_normals = false;
        combined.normals.clear();
      }
    }

    if (all_have_uvs) {
      if (face_data.has_uvs && face_data.uvs.size() == face_nb_nodes * 2) {
        for (double uv : face_data.uvs) {
          combined.uvs.push_back(uv);
        }
      } else {
        all_have_uvs = false;
        combined.uvs.clear();
      }
    }

    for (std::uint32_t idx : face_data.triangles) {
      combined.triangles.push_back(node_offset + idx);
    }

    total_nodes += face_nb_nodes;
  }

  combined.has_normals = any_face_nodes && all_have_normals;
  combined.has_uvs = any_face_nodes && all_have_uvs;
  return combined;
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// BRep Font Helpers (Font_BRepFont / StdPrs_BRepFont + StdPrs_BRepTextBuilder)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> font_render_text_by_name(
    rust::Str font_name,
    std::uint8_t font_aspect,
    double size,
    rust::Str text,
    std::uint8_t h_align,
    std::uint8_t v_align,
    bool composite_curve_mode) {
  B123D_OCCT_TRY_BEGIN
  const Graphic3d_HorizontalTextAlignment ha = decode_h_align(h_align);
  const Graphic3d_VerticalTextAlignment va = decode_v_align(v_align);

  Font_BRepFont font;
  init_font_by_name(font, font_name, font_aspect, size);
  font.SetCompositeCurveMode(composite_curve_mode);

  const std::string text_utf8(text.data(), text.size());
  Font_BRepTextBuilder builder;
  TopoDS_Shape rendered = builder.Perform(
      font, NCollection_String(text_utf8.c_str()), gp_Ax3(), ha, va);
  return make_shape(std::move(rendered));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> font_render_text_by_path(
    rust::Str font_path,
    std::int32_t face_id,
    double size,
    rust::Str text,
    std::uint8_t h_align,
    std::uint8_t v_align,
    bool composite_curve_mode) {
  B123D_OCCT_TRY_BEGIN
  const Graphic3d_HorizontalTextAlignment ha = decode_h_align(h_align);
  const Graphic3d_VerticalTextAlignment va = decode_v_align(v_align);

  Font_BRepFont font;
  init_font_by_path(font, font_path, face_id, size);
  font.SetCompositeCurveMode(composite_curve_mode);

  const std::string text_utf8(text.data(), text.size());
  Font_BRepTextBuilder builder;
  TopoDS_Shape rendered = builder.Perform(
      font, NCollection_String(text_utf8.c_str()), gp_Ax3(), ha, va);
  return make_shape(std::move(rendered));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> font_render_glyph_by_path(
    rust::Str font_path,
    std::int32_t face_id,
    double size,
    std::uint32_t codepoint,
    bool composite_curve_mode) {
  B123D_OCCT_TRY_BEGIN
  if (codepoint > 0x10FFFFu ||
      (codepoint >= 0xD800u && codepoint <= 0xDFFFu)) {
    throw std::invalid_argument(
        "font_render_glyph_by_path: invalid Unicode scalar value");
  }

  Font_BRepFont font;
  init_font_by_path(font, font_path, face_id, size);
  font.SetCompositeCurveMode(composite_curve_mode);

  TopoDS_Shape glyph = font.RenderGlyph(static_cast<char32_t>(codepoint));
  return make_shape(std::move(glyph));
  B123D_OCCT_TRY_END
}

FontMetrics font_metrics_by_path(
    rust::Str font_path,
    std::int32_t face_id,
    double size) {
  B123D_OCCT_TRY_BEGIN
  Font_BRepFont font;
  init_font_by_path(font, font_path, face_id, size);

  FontMetrics m{};
  m.ascender = font.Ascender();
  m.descender = font.Descender();
  m.line_spacing = font.LineSpacing();
  m.point_size = font.PointSize();
  return m;
  B123D_OCCT_TRY_END
}

FontMetrics font_metrics_by_name(
    rust::Str font_name,
    std::uint8_t font_aspect,
    double size) {
  B123D_OCCT_TRY_BEGIN
  Font_BRepFont font;
  init_font_by_name(font, font_name, font_aspect, size);

  FontMetrics m{};
  m.ascender = font.Ascender();
  m.descender = font.Descender();
  m.line_spacing = font.LineSpacing();
  m.point_size = font.PointSize();
  return m;
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
