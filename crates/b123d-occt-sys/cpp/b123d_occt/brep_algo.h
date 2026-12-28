#pragma once

// OCCT 8.0.2 bridge header: Boolean / BOP algorithms, solid classification,
// line/curve-surface intersection, and feature prisms.
//
// Wave 0B implementation note (brep_algo.cc):
//   - Include "b123d_occt/brep_algo.h" AND "b123d-occt-sys/src/brep_algo.rs.h"
//     to obtain complete definitions of the cxx-generated shared structs
//     (BoolOpOptions, CurveSurfaceHit).
//   - Wrap OCCT calls in `B123D_OCCT_TRY_BEGIN` / `B123D_OCCT_TRY_END` (from
//     common.h) so OCCT 8.0.2 `Standard_Failure` (which inherits std::exception
//     and deprecates GetMessageString() in favor of what()/ExceptionType())
//     translates cleanly into `Result<T, cxx::Exception>`.
//   - OCCT 8.0.2 API notes:
//     * Prefer default ctor + SetArguments/SetTools + Build(Message_ProgressRange())
//       (two-shape ctors of BRepAlgoAPI_Fuse/Cut/Common/Section are Obsolete).
//     * Use NCollection_List<TopoDS_Shape> and occ::handle<BRepTools_History>.
//     * SetFuzzyValue / SetRunParallel / SetUseOBB are exposed on BRepAlgoAPI_Algo.
//     * BRepAlgoAPI_BuilderAlgo::History() returns occ::handle<BRepTools_History>.

#include "b123d_occt/common.h"
#include "rust/cxx.h"

#include <array>
#include <cstdint>
#include <memory>

namespace b123d::occt {

// Forward declarations of cxx-generated POD shared structs (defined in brep_algo.rs.h).
struct BoolOpOptions;
struct CurveSurfaceHit;

// Opaque result container pairing an output shape with its optional BRepTools_History.
// Out-of-line special members allow incomplete OcctShape/OcctBRepHistory in headers.
struct OcctAlgoResult {
  OcctAlgoResult();
  ~OcctAlgoResult();
  OcctAlgoResult(OcctAlgoResult&&) noexcept;
  OcctAlgoResult& operator=(OcctAlgoResult&&) noexcept;
  OcctAlgoResult(const OcctAlgoResult&) = delete;
  OcctAlgoResult& operator=(const OcctAlgoResult&) = delete;

  std::unique_ptr<OcctShape> shape;
  std::unique_ptr<OcctBRepHistory> history;
};

// Result accessors (move-out semantics; calling take_* a second time returns null).
std::unique_ptr<OcctShape> algo_result_take_shape(OcctAlgoResult& res);
std::unique_ptr<OcctBRepHistory> algo_result_take_history(OcctAlgoResult& res);
bool algo_result_has_shape(const OcctAlgoResult& res);
bool algo_result_has_history(const OcctAlgoResult& res);

// -----------------------------------------------------------------------------
// Two-shape Boolean & Section operations (BRepAlgoAPI_*)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> brep_fuse(
    const OcctShape& arg,
    const OcctShape& tool,
    const BoolOpOptions& opts);

std::unique_ptr<OcctAlgoResult> brep_cut(
    const OcctShape& arg,
    const OcctShape& tool,
    const BoolOpOptions& opts);

std::unique_ptr<OcctAlgoResult> brep_common(
    const OcctShape& arg,
    const OcctShape& tool,
    const BoolOpOptions& opts);

std::unique_ptr<OcctAlgoResult> brep_section(
    const OcctShape& arg,
    const OcctShape& tool,
    bool approx,
    bool compute_pcurve_on_1,
    bool compute_pcurve_on_2,
    const BoolOpOptions& opts);

std::unique_ptr<OcctAlgoResult> brep_section_plane(
    const OcctShape& arg,
    const std::array<double, 3>& plane_origin,
    const std::array<double, 3>& plane_normal,
    bool approx,
    const BoolOpOptions& opts);

// -----------------------------------------------------------------------------
// Multi-argument Boolean, Splitter & BOPAlgo_Builder operations
// Note: If an input OcctShape is a TopoDS_Compound, its direct children
// (via TopoDS_Iterator) are unpacked into NCollection_List<TopoDS_Shape>;
// otherwise the single shape is added as a 1-element list.
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> brep_splitter(
    const OcctShape& objects_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts);

std::unique_ptr<OcctAlgoResult> brep_fuse_many(
    const OcctShape& args_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts);

std::unique_ptr<OcctAlgoResult> brep_cut_many(
    const OcctShape& args_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts);

std::unique_ptr<OcctAlgoResult> brep_common_many(
    const OcctShape& args_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts);

// General Fuse via BOPAlgo_Builder (all arguments split against each other).
std::unique_ptr<OcctAlgoResult> bop_general_fuse(
    const OcctShape& args_compound,
    const BoolOpOptions& opts);

// Multi-arg BOP via BOPAlgo_Builder + BuildBOP.
// op: 0 = Common, 1 = Fuse, 2 = Cut, 3 = Cut21, 4 = Section.
std::unique_ptr<OcctAlgoResult> bop_builder_op(
    const OcctShape& objects_compound,
    const OcctShape& tools_compound,
    std::uint8_t op,
    const BoolOpOptions& opts);

// -----------------------------------------------------------------------------
// Solid point classification (BRepClass3d_SolidClassifier)
// Return state encoding: 0 = TopAbs_IN, 1 = TopAbs_OUT, 2 = TopAbs_ON, 3 = TopAbs_UNKNOWN.
// -----------------------------------------------------------------------------

std::uint8_t brep_classify_point_in_solid(
    const OcctShape& solid,
    const std::array<double, 3>& point,
    double tol);

std::uint8_t brep_classify_infinite_point(
    const OcctShape& solid,
    double tol);

// -----------------------------------------------------------------------------
// Line / Curve - Shape surface intersection (BRepIntCurveSurface_Inter)
// -----------------------------------------------------------------------------

rust::Vec<CurveSurfaceHit> brep_intersect_line_shape(
    const OcctShape& shape,
    const std::array<double, 3>& line_origin,
    const std::array<double, 3>& line_dir,
    double tol);

rust::Vec<CurveSurfaceHit> brep_intersect_curve_shape(
    const OcctShape& shape,
    const OcctGeomCurve& curve,
    double tol);

// -----------------------------------------------------------------------------
// Local feature prisms (BRepFeat_MakePrism, BRepFeat_MakeDPrism)
// - skface may be an empty/null OcctShape if no sketch face is bound.
// - fuse_mode: 0 = cut (depression), 1 = fuse (protrusion).
// - If until_shape is non-null -> Perform(until_shape);
//   else if thru_all -> PerformThruAll();
//   else -> Perform(length_or_height).
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> brep_feat_make_prism(
    const OcctShape& sbase,
    const OcctShape& pbase,
    const OcctShape& skface,
    const std::array<double, 3>& direction,
    std::int32_t fuse_mode,
    bool modify,
    double length,
    bool thru_all,
    const OcctShape& until_shape);

std::unique_ptr<OcctAlgoResult> brep_feat_make_dprism(
    const OcctShape& sbase,
    const OcctShape& pbase_face,
    const OcctShape& skface,
    double angle_rad,
    std::int32_t fuse_mode,
    bool modify,
    double height,
    bool thru_all,
    const OcctShape& until_shape);

}  // namespace b123d::occt
