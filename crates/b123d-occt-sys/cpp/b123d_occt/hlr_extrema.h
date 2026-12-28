#pragma once

// OCCT 8.0.2 bridge header: Hidden Line Removal (HLRBRep_Algo + HLRBRep_HLRToShape),
// Shape-to-Shape Extrema (BRepExtrema_DistShapeShape), 2D Geometric Constraints
// (Geom2dGcc_Lin2d2Tan / Circ2d2TanRad / Circ2d3Tan), Incremental Meshing &
// Poly_Triangulation extraction, and BRep font text/glyph rendering (Font_BRepFont).
//
// Wave 0B implementation note (hlr_extrema.cc):
//   - Include "b123d_occt/hlr_extrema.h" AND "b123d-occt-sys/src/hlr_extrema.rs.h"
//     for full definitions of the cxx-generated POD shared structs.
//   - OCCT 8.0.2 API notes:
//     * HLRBRep_Algo is allocated as occ::handle<HLRBRep_Algo> (new HLRBRep_Algo()).
//       Call BRepLib::BuildCurves3d on extracted 2D HLR edge compounds when
//       camera.build_3d_curves is true to prevent downstream null-curve crashes.
//     * BRepExtrema_DistShapeShape: use SetDeflection / SetMultiThread / Perform()
//       and 1-based indexing for PointOnShape1/2, SupportTypeShape1/2, ParOnEdge/Face.
//     * Poly_Triangulation uses 1-based indexing for Node(i), UVNode(i), Normal(i),
//       Triangle(i). Convert triangle vertex indices to 0-based u32 in TriangulationData.
//     * Font_BRepFont is a typedef for StdPrs_BRepFont; Font_BRepTextBuilder is a
//       typedef for StdPrs_BRepTextBuilder.

#include "b123d_occt/common.h"
#include "rust/cxx.h"

#include <array>
#include <cstdint>
#include <memory>

namespace b123d::occt {

// Forward declarations of cxx-generated POD shared structs (defined in hlr_extrema.rs.h).
struct HlrCamera;
struct ExtremaSolution;
struct ExtremaResult;
struct GccLine2dSolution;
struct GccCirc2dSolution;
struct TriangulationData;
struct FontMetrics;

// Opaque result container holding all 10 HLRBRep_HLRToShape edge compounds.
// Null unique_ptr means that category had no edges.
struct OcctHlrResult {
  OcctHlrResult();
  ~OcctHlrResult();
  OcctHlrResult(OcctHlrResult&&) noexcept;
  OcctHlrResult& operator=(OcctHlrResult&&) noexcept;
  OcctHlrResult(const OcctHlrResult&) = delete;
  OcctHlrResult& operator=(const OcctHlrResult&) = delete;

  std::unique_ptr<OcctShape> visible_sharp;
  std::unique_ptr<OcctShape> visible_smooth;
  std::unique_ptr<OcctShape> visible_sewn;
  std::unique_ptr<OcctShape> visible_outline;
  std::unique_ptr<OcctShape> visible_iso;

  std::unique_ptr<OcctShape> hidden_sharp;
  std::unique_ptr<OcctShape> hidden_smooth;
  std::unique_ptr<OcctShape> hidden_sewn;
  std::unique_ptr<OcctShape> hidden_outline;
  std::unique_ptr<OcctShape> hidden_iso;
};

// Move-out accessors for OcctHlrResult.
std::unique_ptr<OcctShape> hlr_result_take_visible_sharp(OcctHlrResult& res);
std::unique_ptr<OcctShape> hlr_result_take_visible_smooth(OcctHlrResult& res);
std::unique_ptr<OcctShape> hlr_result_take_visible_sewn(OcctHlrResult& res);
std::unique_ptr<OcctShape> hlr_result_take_visible_outline(OcctHlrResult& res);
std::unique_ptr<OcctShape> hlr_result_take_visible_iso(OcctHlrResult& res);

std::unique_ptr<OcctShape> hlr_result_take_hidden_sharp(OcctHlrResult& res);
std::unique_ptr<OcctShape> hlr_result_take_hidden_smooth(OcctHlrResult& res);
std::unique_ptr<OcctShape> hlr_result_take_hidden_sewn(OcctHlrResult& res);
std::unique_ptr<OcctShape> hlr_result_take_hidden_outline(OcctHlrResult& res);
std::unique_ptr<OcctShape> hlr_result_take_hidden_iso(OcctHlrResult& res);

// -----------------------------------------------------------------------------
// Hidden Line Removal (HLRBRep_Algo + HLRBRep_HLRToShape)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctHlrResult> hlr_project(
    const OcctShape& shape,
    const HlrCamera& camera);

// -----------------------------------------------------------------------------
// Minimum distance & extrema (BRepExtrema_DistShapeShape)
// -----------------------------------------------------------------------------

ExtremaResult extrema_dist_shape_shape(
    const OcctShape& s1,
    const OcctShape& s2,
    double deflection,
    bool parallel);

std::unique_ptr<OcctShape> extrema_support_on_shape1(
    const OcctShape& s1,
    const OcctShape& s2,
    std::int32_t solution_index_1based,
    double deflection);

std::unique_ptr<OcctShape> extrema_support_on_shape2(
    const OcctShape& s1,
    const OcctShape& s2,
    std::int32_t solution_index_1based,
    double deflection);

// -----------------------------------------------------------------------------
// 2D Geometric Constraint Solvers (Geom2dGcc_*) for constrained_lines.py
// Qualifier encoding (GccEnt_Position):
//   0 = GccEnt_unqualified, 1 = GccEnt_enclosing, 2 = GccEnt_enclosed,
//   3 = GccEnt_outside, 4 = GccEnt_noqualifier.
// -----------------------------------------------------------------------------

rust::Vec<GccLine2dSolution> gcc_lin2d_2tan_curves(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const OcctGeom2dCurve& c2,
    std::uint8_t qual2,
    double tol_ang);

rust::Vec<GccLine2dSolution> gcc_lin2d_2tan_curve_point(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const std::array<double, 2>& pt,
    double tol_ang);

rust::Vec<GccCirc2dSolution> gcc_circ2d_2tan_rad_curves(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const OcctGeom2dCurve& c2,
    std::uint8_t qual2,
    double radius,
    double tol);

rust::Vec<GccCirc2dSolution> gcc_circ2d_2tan_rad_curve_point(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const std::array<double, 2>& pt,
    double radius,
    double tol);

rust::Vec<GccCirc2dSolution> gcc_circ2d_2tan_rad_points(
    const std::array<double, 2>& p1,
    const std::array<double, 2>& p2,
    double radius,
    double tol);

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
    double param3);

rust::Vec<GccCirc2dSolution> gcc_circ2d_3tan_2curves_point(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const OcctGeom2dCurve& c2,
    std::uint8_t qual2,
    const std::array<double, 2>& pt,
    double tol,
    double param1,
    double param2);

rust::Vec<GccCirc2dSolution> gcc_circ2d_3tan_1curve_2points(
    const OcctGeom2dCurve& c1,
    std::uint8_t qual1,
    const std::array<double, 2>& pt1,
    const std::array<double, 2>& pt2,
    double tol,
    double param1);

rust::Vec<GccCirc2dSolution> gcc_circ2d_3tan_3points(
    const std::array<double, 2>& pt1,
    const std::array<double, 2>& pt2,
    const std::array<double, 2>& pt3,
    double tol);

// -----------------------------------------------------------------------------
// Meshing & Triangulation Extraction (BRepMesh_IncrementalMesh + Poly_Triangulation)
// -----------------------------------------------------------------------------

void mesh_incremental(
    const OcctShape& shape,
    double lin_deflection,
    bool is_relative,
    double ang_deflection,
    bool parallel);

bool mesh_has_triangulation(
    const OcctShape& shape,
    double lin_deflection,
    bool check_free_edges);

void mesh_clean_triangulation(const OcctShape& shape, bool force);

// Returns null unique_ptr if the face has no active triangulation.
std::unique_ptr<OcctTriangulation> face_get_triangulation(const OcctShape& face);

TriangulationData triangulation_extract(
    const OcctTriangulation& tri,
    bool compute_normals);

// Extracts a single face's triangulation, optionally applying TopLoc_Location and
// flipping triangle winding + normals when face.Orientation() == TopAbs_REVERSED.
TriangulationData face_extract_triangulation(
    const OcctShape& face,
    bool apply_location,
    bool orient_triangles,
    bool compute_normals);

// Ensures the shape is meshed (if needed) and extracts combined world-space triangulation
// across all faces with orientation-consistent triangle winding and normals.
TriangulationData shape_extract_triangulation(
    const OcctShape& shape,
    double lin_deflection,
    bool is_relative,
    double ang_deflection,
    bool parallel,
    bool compute_normals);

// -----------------------------------------------------------------------------
// BRep Font Helpers (Font_BRepFont / StdPrs_BRepFont + StdPrs_BRepTextBuilder)
// font_aspect: 0 = Regular, 1 = Bold, 2 = Italic, 3 = BoldItalic.
// h_align:     0 = Left, 1 = Center, 2 = Right.
// v_align:     0 = Bottom, 1 = Center, 2 = Top, 3 = TopFirstLine.
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> font_render_text_by_name(
    rust::Str font_name,
    std::uint8_t font_aspect,
    double size,
    rust::Str text,
    std::uint8_t h_align,
    std::uint8_t v_align,
    bool composite_curve_mode);

std::unique_ptr<OcctShape> font_render_text_by_path(
    rust::Str font_path,
    std::int32_t face_id,
    double size,
    rust::Str text,
    std::uint8_t h_align,
    std::uint8_t v_align,
    bool composite_curve_mode);

std::unique_ptr<OcctShape> font_render_glyph_by_path(
    rust::Str font_path,
    std::int32_t face_id,
    double size,
    std::uint32_t codepoint,
    bool composite_curve_mode);

FontMetrics font_metrics_by_path(
    rust::Str font_path,
    std::int32_t face_id,
    double size);

FontMetrics font_metrics_by_name(
    rust::Str font_name,
    std::uint8_t font_aspect,
    double size);

}  // namespace b123d::occt
