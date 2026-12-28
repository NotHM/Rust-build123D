#pragma once

// OCCT 8.0.2 bridge header: Fillets, chamfers, 2D fillets/chamfers, hollowing/thick
// solids, 2D/3D offsets, pipe & pipe-shell sweeps, lofting (ThruSections), draft
// angles, ShapeFix, and ShapeAnalysis.
//
// Wave 0B implementation note (fillet_offset.cc):
//   - Include "b123d_occt/fillet_offset.h" AND "b123d-occt-sys/src/fillet_offset.rs.h"
//     for full definitions of PipeShellOptions, ThruSectionsOptions, EdgeBoundUV,
//     and EdgeCurveRange.
//   - OCCT 8.0.2 API notes:
//     * BRepOffsetAPI_MakeThickSolid::MakeThickSolidByJoin takes
//       NCollection_List<TopoDS_Shape> and Message_ProgressRange (defaulted).
//       Note: MakeThickSolid::Build() and MakeOffsetShape::Build() are no-ops;
//       the work happens inside MakeThickSolidBySimple/ByJoin and PerformBySimple/ByJoin.
//     * BRepFilletAPI_MakeFillet::Add(NCollection_Array1<gp_Pnt2d>, TopoDS_Edge)
//       uses p2d.X() in [0,1] (relative param) and p2d.Y() = radius.
//     * BRepOffsetAPI_MakePipeShell exposes SetIsBuildHistory(bool) inline in 8.0.2.
//     * For MakeShape history collection into OcctAlgoResult::history, follow
//       build123d's ShapeHistory::from_algorithm pattern (collect Modified/Generated
//       for tracked vertex/edge/face/solid subshapes, swallowing Standard_Failure on
//       untracked kinds like BRepFilletAPI_MakeFillet2d on vertices/faces).

#include "b123d_occt/brep_algo.h"
#include "b123d_occt/common.h"
#include "rust/cxx.h"

#include <array>
#include <cstdint>
#include <memory>

namespace b123d::occt {

// Forward declarations of cxx-generated POD shared structs (defined in fillet_offset.rs.h).
struct PipeShellOptions;
struct ThruSectionsOptions;
struct EdgeBoundUV;
struct EdgeCurveRange;

// -----------------------------------------------------------------------------
// 3D Fillets & Chamfers (BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer)
// fillet_shape: 0 = ChFi3d_Rational, 1 = ChFi3d_QuasiAngular, 2 = ChFi3d_Polynomial.
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> fillet_constant(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    double radius,
    std::uint8_t fillet_shape);

// Per-edge linear radius evolution from r1[i] to r2[i] along edge i in edges_compound.
std::unique_ptr<OcctAlgoResult> fillet_linear(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    rust::Slice<const double> r1,
    rust::Slice<const double> r2,
    std::uint8_t fillet_shape);

// Per-edge (u, radius) law interpolation in CSR format:
// For edge i (0..n-1), pairs k in offsets[i]..offsets[i+1] give
// gp_Pnt2d(u_params[k], radii[k]) with u in [0, 1].
std::unique_ptr<OcctAlgoResult> fillet_variable_points(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    rust::Slice<const std::uint32_t> offsets,
    rust::Slice<const double> u_params,
    rust::Slice<const double> radii,
    std::uint8_t fillet_shape);

std::unique_ptr<OcctAlgoResult> chamfer_symmetric(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    double distance);

// Asymmetric two-distance chamfer: edge i in edges_compound paired with face i in faces_compound.
std::unique_ptr<OcctAlgoResult> chamfer_two_distances(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    const OcctShape& faces_compound,
    double d1,
    double d2);

// Distance + angle (radians) chamfer: edge i in edges_compound paired with face i in faces_compound.
std::unique_ptr<OcctAlgoResult> chamfer_distance_angle(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    const OcctShape& faces_compound,
    double distance,
    double angle_rad);

// -----------------------------------------------------------------------------
// 2D Planar Fillets & Chamfers (BRepFilletAPI_MakeFillet2d)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> fillet_2d(
    const OcctShape& face,
    const OcctShape& vertices_compound,
    double radius);

// Adjacent edge pairs (edges1_compound[i], edges2_compound[i]) on planar face.
std::unique_ptr<OcctAlgoResult> chamfer_2d_distances(
    const OcctShape& face,
    const OcctShape& edges1_compound,
    const OcctShape& edges2_compound,
    double d1,
    double d2);

// Edge + vertex pairs (edges_compound[i], vertices_compound[i]) with distance & angle (radians).
std::unique_ptr<OcctAlgoResult> chamfer_2d_distance_angle(
    const OcctShape& face,
    const OcctShape& edges_compound,
    const OcctShape& vertices_compound,
    double distance,
    double angle_rad);

// -----------------------------------------------------------------------------
// Hollowing / ThickSolid & 2D/3D Offsets (BRepOffsetAPI_*)
// mode:      0 = BRepOffset_Skin, 1 = BRepOffset_Pipe, 2 = BRepOffset_RectoVerso.
// join_type: 0 = GeomAbs_Arc, 1 = GeomAbs_Tangent, 2 = GeomAbs_Intersection.
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> make_thick_solid_by_simple(
    const OcctShape& shape,
    double offset);

std::unique_ptr<OcctAlgoResult> make_thick_solid_by_join(
    const OcctShape& shape,
    const OcctShape& closing_faces_compound,
    double offset,
    double tol,
    std::uint8_t mode,
    bool intersection,
    bool self_inter,
    std::uint8_t join_type,
    bool remove_int_edges);

std::unique_ptr<OcctAlgoResult> make_offset_2d_wire(
    const OcctShape& wire_or_wires,
    double offset,
    double alt,
    std::uint8_t join_type,
    bool is_open_result,
    bool to_approx);

// 2D offset initialized with a planar spine face (e.g. for straight wires) plus optional extra wires.
std::unique_ptr<OcctAlgoResult> make_offset_2d_face(
    const OcctShape& spine_face,
    const OcctShape& extra_wires,
    double offset,
    double alt,
    std::uint8_t join_type,
    bool is_open_result,
    bool to_approx);

std::unique_ptr<OcctAlgoResult> make_offset_shape_by_simple(
    const OcctShape& shape,
    double offset);

std::unique_ptr<OcctAlgoResult> make_offset_shape_by_join(
    const OcctShape& shape,
    double offset,
    double tol,
    std::uint8_t mode,
    bool intersection,
    bool self_inter,
    std::uint8_t join_type,
    bool remove_int_edges);

// -----------------------------------------------------------------------------
// Pipe, PipeShell, ThruSections (Loft), and DraftAngle (BRepOffsetAPI_*)
// -----------------------------------------------------------------------------

// trihedron_mode: GeomFill_Trihedron ordinal (0 = CorrectedFrenet, 1 = Fixed, 2 = Frenet,
// 3 = ConstantNormal, 4 = Darboux, 5 = GuideAC, 6 = GuidePlan, 7 = GuideACWithContact,
// 8 = GuidePlanWithContact, 9 = DiscreteTrihedron).
std::unique_ptr<OcctAlgoResult> make_pipe(
    const OcctShape& spine_wire,
    const OcctShape& profile,
    std::uint8_t trihedron_mode,
    bool force_approx_c1);

// aux_or_support is used when opts.mode == 5 (SpineSupport) or 6 (AuxSpine); pass null/empty otherwise.
std::unique_ptr<OcctAlgoResult> make_pipe_shell(
    const OcctShape& spine_wire,
    const OcctShape& sections_compound,
    const OcctShape& aux_or_support,
    const PipeShellOptions& opts);

// Multi-section pipe shell where section i is explicitly anchored at vertex i in locations_compound.
std::unique_ptr<OcctAlgoResult> make_pipe_shell_at_vertices(
    const OcctShape& spine_wire,
    const OcctShape& sections_compound,
    const OcctShape& locations_compound,
    const OcctShape& aux_or_support,
    const PipeShellOptions& opts);

// sections_compound holds wires (and optional first/last punctual vertices) in loft order.
std::unique_ptr<OcctAlgoResult> make_thru_sections(
    const OcctShape& sections_compound,
    const ThruSectionsOptions& opts);

std::unique_ptr<OcctAlgoResult> make_draft_angle(
    const OcctShape& shape,
    const OcctShape& faces_compound,
    const std::array<double, 3>& dir,
    double angle_rad,
    const std::array<double, 3>& neutral_origin,
    const std::array<double, 3>& neutral_normal,
    bool flag);

// Draft with an individual angle (radians) per face in faces_compound (e.g. tapered extrude with flip_inner).
std::unique_ptr<OcctAlgoResult> make_draft_angle_per_face(
    const OcctShape& shape,
    const OcctShape& faces_compound,
    rust::Slice<const double> angles_rad,
    const std::array<double, 3>& dir,
    const std::array<double, 3>& neutral_origin,
    const std::array<double, 3>& neutral_normal,
    bool flag);

// -----------------------------------------------------------------------------
// ShapeFix & ShapeAnalysis
// -----------------------------------------------------------------------------

// Tolerance args <= 0.0 leave the OCCT ShapeFix default unchanged.
std::unique_ptr<OcctShape> shape_fix_shape(
    const OcctShape& shape,
    double precision,
    double min_tol,
    double max_tol);

// face may be empty/null for 3D wire repair.
std::unique_ptr<OcctShape> shape_fix_wire(
    const OcctShape& wire,
    const OcctShape& face,
    double precision,
    bool closed_wire_mode);

std::unique_ptr<OcctShape> shape_fix_face(
    const OcctShape& face,
    double precision,
    bool fix_orientation,
    bool fix_small_area_wire);

// mode: <0 minimal, 0 average, >0 maximal.
// shape_type: TopAbs_ShapeEnum integer (8 = TopAbs_SHAPE for all).
double shape_analysis_tolerance(
    const OcctShape& shape,
    std::int32_t mode,
    std::int32_t shape_type);

// Returns a TopoDS_Compound of subshapes whose tolerance exceeds `value`.
std::unique_ptr<OcctShape> shape_analysis_over_tolerance(
    const OcctShape& shape,
    double value,
    std::int32_t shape_type);

bool shape_analysis_edge_has_curve3d(const OcctShape& edge);
bool shape_analysis_edge_is_closed3d(const OcctShape& edge);
bool shape_analysis_edge_has_pcurve(const OcctShape& edge, const OcctShape& face);
bool shape_analysis_edge_is_seam(const OcctShape& edge, const OcctShape& face);
EdgeBoundUV shape_analysis_edge_bound_uv(const OcctShape& edge, const OcctShape& face);
EdgeCurveRange shape_analysis_edge_curve3d_range(const OcctShape& edge, bool orient);
std::unique_ptr<OcctGeom2dCurve> shape_analysis_edge_pcurve(
    const OcctShape& edge,
    const OcctShape& face,
    bool orient);
EdgeCurveRange shape_analysis_edge_pcurve_range(
    const OcctShape& edge,
    const OcctShape& face,
    bool orient);

}  // namespace b123d::occt
