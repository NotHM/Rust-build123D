#include "b123d_occt/fillet_offset.h"

#include "b123d-occt-sys/src/fillet_offset.rs.h"
#include "b123d_occt/brep_algo.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Approx_ParametrizationType.hxx>
#include <BRepBuilderAPI_MakeShape.hxx>
#include <BRepBuilderAPI_MakeWire.hxx>
#include <BRepBuilderAPI_PipeError.hxx>
#include <BRepBuilderAPI_TransitionMode.hxx>
#include <BRepFill_ThruSectionErrorStatus.hxx>
#include <BRepFill_TypeOfContact.hxx>
#include <BRepFilletAPI_MakeChamfer.hxx>
#include <BRepFilletAPI_MakeFillet.hxx>
#include <BRepFilletAPI_MakeFillet2d.hxx>
#include <BRepOffsetAPI_DraftAngle.hxx>
#include <BRepOffsetAPI_MakeOffset.hxx>
#include <BRepOffsetAPI_MakeOffsetShape.hxx>
#include <BRepOffsetAPI_MakePipe.hxx>
#include <BRepOffsetAPI_MakePipeShell.hxx>
#include <BRepOffsetAPI_MakeThickSolid.hxx>
#include <BRepOffsetAPI_ThruSections.hxx>
#include <BRepOffset_Error.hxx>
#include <BRepOffset_Mode.hxx>
#include <BRepTools_History.hxx>
#include <BRep_Builder.hxx>
#include <ChFi2d_ConstructionError.hxx>
#include <ChFi3d_FilletShape.hxx>
#include <ChFiDS_ErrorStatus.hxx>
#include <Draft_ErrorStatus.hxx>
#include <Geom2d_Curve.hxx>
#include <GeomAbs_JoinType.hxx>
#include <GeomAbs_Shape.hxx>
#include <GeomFill_Trihedron.hxx>
#include <Geom_Curve.hxx>
#include <Message_ProgressRange.hxx>
#include <NCollection_Array1.hxx>
#include <NCollection_HSequence.hxx>
#include <NCollection_IndexedMap.hxx>
#include <NCollection_List.hxx>
#include <NCollection_Map.hxx>
#include <Precision.hxx>
#include <ShapeAnalysis_Edge.hxx>
#include <ShapeAnalysis_ShapeTolerance.hxx>
#include <ShapeFix_Face.hxx>
#include <ShapeFix_Shape.hxx>
#include <ShapeFix_Wire.hxx>
#include <Standard_Failure.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TopExp.hxx>
#include <TopTools_ShapeMapHasher.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Shape.hxx>
#include <TopoDS_Vertex.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Ax2.hxx>
#include <gp_Dir.hxx>
#include <gp_Pln.hxx>
#include <gp_Pnt.hxx>
#include <gp_Pnt2d.hxx>

namespace b123d::occt {

namespace {

// -----------------------------------------------------------------------------
// Result construction & BRepBuilderAPI_MakeShape history collection
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> make_algo_result(
    TopoDS_Shape s,
    occ::handle<BRepTools_History> h) {
  auto out = std::make_unique<OcctAlgoResult>();
  out->shape = make_shape(std::move(s));
  if (h.IsNull()) {
    h = new BRepTools_History();
  }
  out->history = make_history(std::move(h));
  return out;
}

// Mirrors build123d's ShapeHistory::from_algorithm:
// - Records tracked subshapes (VERTEX, EDGE, FACE, SOLID) across all inputs.
// - Collects Modified() and Generated() per subshape, swallowing
//   Standard_Failure when an algorithm does not track a given subshape kind
//   (e.g. BRepFilletAPI_MakeFillet2d only answers for edges).
// - Marks an input subshape as Removed when it was neither Modified nor still
//   present in `result` (avoiding unreliable IsDeleted() guesses).
occ::handle<BRepTools_History> collect_make_shape_history(
    BRepBuilderAPI_MakeShape& algo,
    std::initializer_list<TopoDS_Shape> inputs,
    const TopoDS_Shape& result,
    const TopoDS_Shape& explicit_modified_from = TopoDS_Shape(),
    const TopoDS_Shape& explicit_modified_to = TopoDS_Shape()) {
  constexpr TopAbs_ShapeEnum kTrackedTypes[4] = {
      TopAbs_VERTEX,
      TopAbs_EDGE,
      TopAbs_FACE,
      TopAbs_SOLID,
  };

  NCollection_Map<TopoDS_Shape, TopTools_ShapeMapHasher> present;
  if (!result.IsNull()) {
    for (TopAbs_ShapeEnum st : kTrackedTypes) {
      NCollection_IndexedMap<TopoDS_Shape, TopTools_ShapeMapHasher> res_map;
      TopExp::MapShapes(result, st, res_map);
      for (int i = 1; i <= res_map.Extent(); ++i) {
        present.Add(res_map(i));
      }
    }
  }

  NCollection_IndexedMap<TopoDS_Shape, TopTools_ShapeMapHasher> input_subs;
  for (const TopoDS_Shape& in_shape : inputs) {
    if (in_shape.IsNull()) {
      continue;
    }
    for (TopAbs_ShapeEnum st : kTrackedTypes) {
      TopExp::MapShapes(in_shape, st, input_subs);
    }
  }

  const bool has_explicit_mod =
      !explicit_modified_from.IsNull() && !explicit_modified_to.IsNull() &&
      BRepTools_History::IsSupportedType(explicit_modified_from) &&
      BRepTools_History::IsSupportedType(explicit_modified_to) &&
      !explicit_modified_from.IsSame(explicit_modified_to);

  occ::handle<BRepTools_History> hist = new BRepTools_History();
  for (int i = 1; i <= input_subs.Extent(); ++i) {
    const TopoDS_Shape& sub = input_subs(i);
    NCollection_Map<TopoDS_Shape, TopTools_ShapeMapHasher> mod_set;

    if (has_explicit_mod && sub.IsSame(explicit_modified_from)) {
      hist->AddModified(sub, explicit_modified_to);
      mod_set.Add(explicit_modified_to);
    }

    try {
      const NCollection_List<TopoDS_Shape>& mod_list = algo.Modified(sub);
      for (NCollection_List<TopoDS_Shape>::Iterator it(mod_list); it.More();
           it.Next()) {
        const TopoDS_Shape& m = it.Value();
        if (!m.IsNull() && BRepTools_History::IsSupportedType(m)) {
          hist->AddModified(sub, m);
          mod_set.Add(m);
        }
      }
    } catch (const Standard_Failure&) {
      // Untracked subshape type for this MakeShape implementation.
    }

    try {
      const NCollection_List<TopoDS_Shape>& gen_list = algo.Generated(sub);
      for (NCollection_List<TopoDS_Shape>::Iterator it(gen_list); it.More();
           it.Next()) {
        const TopoDS_Shape& g = it.Value();
        if (!g.IsNull() && BRepTools_History::IsSupportedType(g) &&
            !mod_set.Contains(g)) {
          hist->AddGenerated(sub, g);
        }
      }
    } catch (const Standard_Failure&) {
      // Untracked subshape type for this MakeShape implementation.
    }

    if (mod_set.IsEmpty() && !present.Contains(sub)) {
      hist->Remove(sub);
    }
  }

  return hist;
}

// -----------------------------------------------------------------------------
// Enum & geometry conversion helpers
// -----------------------------------------------------------------------------

ChFi3d_FilletShape to_fillet_shape(std::uint8_t v, const char* fn_name) {
  switch (v) {
    case 0:
      return ChFi3d_Rational;
    case 1:
      return ChFi3d_QuasiAngular;
    case 2:
      return ChFi3d_Polynomial;
    default:
      throw std::runtime_error(std::string(fn_name) +
                               ": invalid ChFi3d_FilletShape ordinal " +
                               std::to_string(v));
  }
}

BRepOffset_Mode to_offset_mode(std::uint8_t v, const char* fn_name) {
  switch (v) {
    case 0:
      return BRepOffset_Skin;
    case 1:
      return BRepOffset_Pipe;
    case 2:
      return BRepOffset_RectoVerso;
    default:
      throw std::runtime_error(std::string(fn_name) +
                               ": invalid BRepOffset_Mode ordinal " +
                               std::to_string(v));
  }
}

GeomAbs_JoinType to_join_type(std::uint8_t v, const char* fn_name) {
  switch (v) {
    case 0:
      return GeomAbs_Arc;
    case 1:
      return GeomAbs_Tangent;
    case 2:
      return GeomAbs_Intersection;
    default:
      throw std::runtime_error(std::string(fn_name) +
                               ": invalid GeomAbs_JoinType ordinal " +
                               std::to_string(v));
  }
}

GeomFill_Trihedron to_trihedron_mode(std::uint8_t v, const char* fn_name) {
  switch (v) {
    case 0:
      return GeomFill_IsCorrectedFrenet;
    case 1:
      return GeomFill_IsFixed;
    case 2:
      return GeomFill_IsFrenet;
    case 3:
      return GeomFill_IsConstantNormal;
    case 4:
      return GeomFill_IsDarboux;
    case 5:
      return GeomFill_IsGuideAC;
    case 6:
      return GeomFill_IsGuidePlan;
    case 7:
      return GeomFill_IsGuideACWithContact;
    case 8:
      return GeomFill_IsGuidePlanWithContact;
    case 9:
      return GeomFill_IsDiscreteTrihedron;
    default:
      throw std::runtime_error(std::string(fn_name) +
                               ": invalid GeomFill_Trihedron ordinal " +
                               std::to_string(v));
  }
}

BRepBuilderAPI_TransitionMode to_transition_mode(
    std::uint8_t v,
    const char* fn_name) {
  switch (v) {
    case 0:
      return BRepBuilderAPI_Transformed;
    case 1:
      return BRepBuilderAPI_RightCorner;
    case 2:
      return BRepBuilderAPI_RoundCorner;
    default:
      throw std::runtime_error(
          std::string(fn_name) +
          ": invalid BRepBuilderAPI_TransitionMode ordinal " +
          std::to_string(v));
  }
}

BRepFill_TypeOfContact to_contact_type(std::uint8_t v, const char* fn_name) {
  switch (v) {
    case 0:
      return BRepFill_NoContact;
    case 1:
      return BRepFill_Contact;
    case 2:
      return BRepFill_ContactOnBorder;
    default:
      throw std::runtime_error(std::string(fn_name) +
                               ": invalid BRepFill_TypeOfContact ordinal " +
                               std::to_string(v));
  }
}

GeomAbs_Shape to_geom_continuity(std::uint8_t v, const char* fn_name) {
  switch (v) {
    case 0:
      return GeomAbs_C0;
    case 1:
      return GeomAbs_G1;
    case 2:
      return GeomAbs_C1;
    case 3:
      return GeomAbs_G2;
    case 4:
      return GeomAbs_C2;
    case 5:
      return GeomAbs_C3;
    case 6:
      return GeomAbs_CN;
    default:
      throw std::runtime_error(std::string(fn_name) +
                               ": invalid GeomAbs_Shape continuity ordinal " +
                               std::to_string(v));
  }
}

Approx_ParametrizationType to_approx_par_type(
    std::uint8_t v,
    const char* fn_name) {
  switch (v) {
    case 0:
      return Approx_ChordLength;
    case 1:
      return Approx_Centripetal;
    case 2:
      return Approx_IsoParametric;
    default:
      throw std::runtime_error(
          std::string(fn_name) +
          ": invalid Approx_ParametrizationType ordinal " + std::to_string(v));
  }
}

TopAbs_ShapeEnum to_shape_enum(std::int32_t v, const char* fn_name) {
  if (v < 0 || v > static_cast<std::int32_t>(TopAbs_SHAPE)) {
    throw std::runtime_error(std::string(fn_name) +
                             ": invalid TopAbs_ShapeEnum ordinal " +
                             std::to_string(v));
  }
  return static_cast<TopAbs_ShapeEnum>(v);
}

gp_Pnt to_gp_pnt(const std::array<double, 3>& a) {
  return gp_Pnt(a[0], a[1], a[2]);
}

gp_Dir to_gp_dir(const std::array<double, 3>& a) {
  return gp_Dir(a[0], a[1], a[2]);
}

// -----------------------------------------------------------------------------
// Diagnostic status formatters
// -----------------------------------------------------------------------------

const char* chfids_error_str(ChFiDS_ErrorStatus st) {
  switch (st) {
    case ChFiDS_Ok:
      return "ChFiDS_Ok";
    case ChFiDS_Error:
      return "ChFiDS_Error";
    case ChFiDS_WalkingFailure:
      return "ChFiDS_WalkingFailure";
    case ChFiDS_StartsolFailure:
      return "ChFiDS_StartsolFailure";
    case ChFiDS_TwistedSurface:
      return "ChFiDS_TwistedSurface";
  }
  return "ChFiDS_Unknown";
}

const char* chfi2d_error_str(ChFi2d_ConstructionError st) {
  switch (st) {
    case ChFi2d_NotPlanar:
      return "ChFi2d_NotPlanar";
    case ChFi2d_NoFace:
      return "ChFi2d_NoFace";
    case ChFi2d_InitialisationError:
      return "ChFi2d_InitialisationError";
    case ChFi2d_ParametersError:
      return "ChFi2d_ParametersError";
    case ChFi2d_Ready:
      return "ChFi2d_Ready";
    case ChFi2d_IsDone:
      return "ChFi2d_IsDone";
    case ChFi2d_ComputationError:
      return "ChFi2d_ComputationError";
    case ChFi2d_ConnexionError:
      return "ChFi2d_ConnexionError";
    case ChFi2d_TangencyError:
      return "ChFi2d_TangencyError";
    case ChFi2d_FirstEdgeDegenerated:
      return "ChFi2d_FirstEdgeDegenerated";
    case ChFi2d_LastEdgeDegenerated:
      return "ChFi2d_LastEdgeDegenerated";
    case ChFi2d_BothEdgesDegenerated:
      return "ChFi2d_BothEdgesDegenerated";
    case ChFi2d_NotAuthorized:
      return "ChFi2d_NotAuthorized";
  }
  return "ChFi2d_Unknown";
}

const char* brep_offset_error_str(BRepOffset_Error st) {
  switch (st) {
    case BRepOffset_NoError:
      return "BRepOffset_NoError";
    case BRepOffset_UnknownError:
      return "BRepOffset_UnknownError";
    case BRepOffset_BadNormalsOnGeometry:
      return "BRepOffset_BadNormalsOnGeometry";
    case BRepOffset_C0Geometry:
      return "BRepOffset_C0Geometry";
    case BRepOffset_NullOffset:
      return "BRepOffset_NullOffset";
    case BRepOffset_NotConnectedShell:
      return "BRepOffset_NotConnectedShell";
    case BRepOffset_CannotTrimEdges:
      return "BRepOffset_CannotTrimEdges";
    case BRepOffset_CannotFuseVertices:
      return "BRepOffset_CannotFuseVertices";
    case BRepOffset_CannotExtentEdge:
      return "BRepOffset_CannotExtentEdge";
    case BRepOffset_UserBreak:
      return "BRepOffset_UserBreak";
    case BRepOffset_MixedConnectivity:
      return "BRepOffset_MixedConnectivity";
  }
  return "BRepOffset_Unknown";
}

const char* pipe_error_str(BRepBuilderAPI_PipeError st) {
  switch (st) {
    case BRepBuilderAPI_PipeDone:
      return "BRepBuilderAPI_PipeDone";
    case BRepBuilderAPI_PipeNotDone:
      return "BRepBuilderAPI_PipeNotDone";
    case BRepBuilderAPI_PlaneNotIntersectGuide:
      return "BRepBuilderAPI_PlaneNotIntersectGuide";
    case BRepBuilderAPI_ImpossibleContact:
      return "BRepBuilderAPI_ImpossibleContact";
  }
  return "BRepBuilderAPI_PipeUnknown";
}

const char* thru_sections_error_str(BRepFill_ThruSectionErrorStatus st) {
  switch (st) {
    case BRepFill_ThruSectionErrorStatus_Done:
      return "Done";
    case BRepFill_ThruSectionErrorStatus_NotDone:
      return "NotDone";
    case BRepFill_ThruSectionErrorStatus_NotSameTopology:
      return "NotSameTopology";
    case BRepFill_ThruSectionErrorStatus_ProfilesInconsistent:
      return "ProfilesInconsistent";
    case BRepFill_ThruSectionErrorStatus_WrongUsage:
      return "WrongUsage";
    case BRepFill_ThruSectionErrorStatus_Null3DCurve:
      return "Null3DCurve";
    case BRepFill_ThruSectionErrorStatus_Failed:
      return "Failed";
  }
  return "Unknown";
}

const char* draft_error_str(Draft_ErrorStatus st) {
  switch (st) {
    case Draft_NoError:
      return "Draft_NoError";
    case Draft_FaceRecomputation:
      return "Draft_FaceRecomputation";
    case Draft_EdgeRecomputation:
      return "Draft_EdgeRecomputation";
    case Draft_VertexRecomputation:
      return "Draft_VertexRecomputation";
  }
  return "Draft_Unknown";
}

std::string format_fillet_failure(
    const BRepFilletAPI_MakeFillet& builder,
    const char* fn_name) {
  std::string msg = std::string(fn_name) + ": BRepFilletAPI_MakeFillet failed";
  const int nb_faulty = builder.NbFaultyContours();
  if (nb_faulty > 0) {
    const int ic = builder.FaultyContour(1);
    msg += " (faulty contours=" + std::to_string(nb_faulty);
    if (ic >= 1 && ic <= builder.NbContours()) {
      msg += ", first status=" + std::string(chfids_error_str(builder.StripeStatus(ic)));
    } else {
      msg += ", first contour=" + std::to_string(ic) +
             " out of range [1, " + std::to_string(builder.NbContours()) + "]";
    }
    msg += ")";
  }
  const int nb_faulty_v = builder.NbFaultyVertices();
  if (nb_faulty_v > 0) {
    msg += " (faulty vertices=" + std::to_string(nb_faulty_v) + ")";
  }
  return msg;
}

// -----------------------------------------------------------------------------
// Topological input validation & compound unpacking helpers
// -----------------------------------------------------------------------------

const TopoDS_Shape& require_non_null_shape(
    const OcctShape& s,
    const char* fn_name,
    const char* arg_name) {
  if (s.shape.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null " + arg_name);
  }
  return s.shape;
}

TopoDS_Face require_face(
    const TopoDS_Shape& s,
    const char* fn_name,
    const char* arg_name) {
  if (s.IsNull() || s.ShapeType() != TopAbs_FACE) {
    throw std::runtime_error(std::string(fn_name) + ": " + arg_name +
                             " must be a non-null TopoDS_Face");
  }
  return TopoDS::Face(s);
}

TopoDS_Edge require_edge(
    const TopoDS_Shape& s,
    const char* fn_name,
    const char* arg_name) {
  if (s.IsNull() || s.ShapeType() != TopAbs_EDGE) {
    throw std::runtime_error(std::string(fn_name) + ": " + arg_name +
                             " must be a non-null TopoDS_Edge");
  }
  return TopoDS::Edge(s);
}

TopoDS_Wire require_wire_or_single_edge(
    const TopoDS_Shape& s,
    const char* fn_name,
    const char* arg_name) {
  if (s.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null " + arg_name);
  }
  if (s.ShapeType() == TopAbs_WIRE) {
    return TopoDS::Wire(s);
  }
  if (s.ShapeType() == TopAbs_EDGE) {
    BRepBuilderAPI_MakeWire mw(TopoDS::Edge(s));
    if (!mw.IsDone()) {
      throw std::runtime_error(std::string(fn_name) +
                               ": failed to wrap edge as wire for " + arg_name);
    }
    return mw.Wire();
  }
  throw std::runtime_error(std::string(fn_name) + ": " + arg_name +
                           " must be a TopoDS_Wire (or single TopoDS_Edge)");
}

void unpack_compound_recursive(
    const TopoDS_Shape& s,
    std::vector<TopoDS_Shape>& out) {
  if (s.IsNull()) {
    return;
  }
  if (s.ShapeType() == TopAbs_COMPOUND) {
    for (TopoDS_Iterator it(s, /*cumOri=*/true, /*cumLoc=*/true); it.More();
         it.Next()) {
      unpack_compound_recursive(it.Value(), out);
    }
  } else {
    out.push_back(s);
  }
}

std::vector<TopoDS_Shape> unpack_shapes(const OcctShape& s) {
  std::vector<TopoDS_Shape> out;
  unpack_compound_recursive(s.shape, out);
  return out;
}

std::vector<TopoDS_Edge> unpack_edges(
    const OcctShape& s,
    const char* fn_name,
    const char* arg_name) {
  std::vector<TopoDS_Shape> raw = unpack_shapes(s);
  std::vector<TopoDS_Edge> out;
  out.reserve(raw.size());
  for (const TopoDS_Shape& item : raw) {
    if (item.ShapeType() != TopAbs_EDGE) {
      throw std::runtime_error(std::string(fn_name) + ": " + arg_name +
                               " contains a non-Edge subshape");
    }
    out.push_back(TopoDS::Edge(item));
  }
  return out;
}

std::vector<TopoDS_Face> unpack_faces(
    const OcctShape& s,
    const char* fn_name,
    const char* arg_name) {
  std::vector<TopoDS_Shape> raw = unpack_shapes(s);
  std::vector<TopoDS_Face> out;
  out.reserve(raw.size());
  for (const TopoDS_Shape& item : raw) {
    if (item.ShapeType() != TopAbs_FACE) {
      throw std::runtime_error(std::string(fn_name) + ": " + arg_name +
                               " contains a non-Face subshape");
    }
    out.push_back(TopoDS::Face(item));
  }
  return out;
}

std::vector<TopoDS_Vertex> unpack_vertices(
    const OcctShape& s,
    const char* fn_name,
    const char* arg_name) {
  std::vector<TopoDS_Shape> raw = unpack_shapes(s);
  std::vector<TopoDS_Vertex> out;
  out.reserve(raw.size());
  for (const TopoDS_Shape& item : raw) {
    if (item.ShapeType() != TopAbs_VERTEX) {
      throw std::runtime_error(std::string(fn_name) + ": " + arg_name +
                               " contains a non-Vertex subshape");
    }
    out.push_back(TopoDS::Vertex(item));
  }
  return out;
}

bool is_chfi2d_op_ok(const TopoDS_Edge& created, ChFi2d_ConstructionError st) {
  return !created.IsNull() && (st == ChFi2d_IsDone ||
                               st == ChFi2d_FirstEdgeDegenerated ||
                               st == ChFi2d_LastEdgeDegenerated ||
                               st == ChFi2d_BothEdgesDegenerated);
}

// -----------------------------------------------------------------------------
// Shared BRepOffsetAPI_MakePipeShell configuration & execution
// -----------------------------------------------------------------------------

void configure_pipe_shell(
    BRepOffsetAPI_MakePipeShell& builder,
    const OcctShape& aux_or_support,
    const PipeShellOptions& opts,
    const char* fn_name) {
  switch (opts.mode) {
    case 0:  // CorrectedFrenet
      builder.SetMode(/*IsFrenet=*/false);
      break;
    case 1:  // Frenet
      builder.SetMode(/*IsFrenet=*/true);
      break;
    case 2:  // Discrete
      builder.SetDiscreteMode();
      break;
    case 3: {  // FixedAx2
      const gp_Pnt origin = to_gp_pnt(opts.ax2_origin);
      const gp_Dir z_dir = to_gp_dir(opts.binormal_or_dir);
      gp_Ax2 ax2(origin, z_dir);
      const double x_len2 = opts.ax2_xdir[0] * opts.ax2_xdir[0] +
                            opts.ax2_xdir[1] * opts.ax2_xdir[1] +
                            opts.ax2_xdir[2] * opts.ax2_xdir[2];
      if (x_len2 > 1.0e-24) {
        const gp_Dir x_dir = to_gp_dir(opts.ax2_xdir);
        if (!z_dir.IsParallel(x_dir, Precision::Angular())) {
          ax2 = gp_Ax2(origin, z_dir, x_dir);
        }
      }
      builder.SetMode(ax2);
      break;
    }
    case 4:  // BiNormal
      builder.SetMode(to_gp_dir(opts.binormal_or_dir));
      break;
    case 5: {  // SpineSupport
      const TopoDS_Shape& support =
          require_non_null_shape(aux_or_support, fn_name, "aux_or_support");
      if (!builder.SetMode(support)) {
        throw std::runtime_error(
            std::string(fn_name) +
            ": BRepOffsetAPI_MakePipeShell::SetMode(SpineSupport) returned "
            "false (spine edges must lie on support faces)");
      }
      break;
    }
    case 6: {  // AuxSpine
      const TopoDS_Wire aux_wire = require_wire_or_single_edge(
          aux_or_support.shape, fn_name, "aux_or_support");
      builder.SetMode(aux_wire,
                      opts.curvilinear_equivalence,
                      to_contact_type(opts.keep_contact, fn_name));
      break;
    }
    default:
      throw std::runtime_error(std::string(fn_name) +
                               ": invalid PipeShellOptions::mode " +
                               std::to_string(opts.mode));
  }

  builder.SetTransitionMode(to_transition_mode(opts.transition_mode, fn_name));
  builder.SetForceApproxC1(opts.force_approx_c1);
  if (opts.max_degree > 0) {
    builder.SetMaxDegree(static_cast<int>(opts.max_degree));
  }
  if (opts.max_segments > 0) {
    builder.SetMaxSegments(static_cast<int>(opts.max_segments));
  }
  if (opts.tol_3d > 0.0 || opts.bound_tol > 0.0 || opts.tol_angular > 0.0) {
    const double t3d = opts.tol_3d > 0.0 ? opts.tol_3d : 1.0e-4;
    const double tbound = opts.bound_tol > 0.0 ? opts.bound_tol : 1.0e-4;
    const double tang = opts.tol_angular > 0.0 ? opts.tol_angular : 1.0e-2;
    builder.SetTolerance(t3d, tbound, tang);
  }
  builder.SetIsBuildHistory(true);
}

TopoDS_Shape normalize_pipe_section(
    const TopoDS_Shape& sec,
    const char* fn_name) {
  if (sec.ShapeType() == TopAbs_WIRE || sec.ShapeType() == TopAbs_VERTEX) {
    return sec;
  }
  if (sec.ShapeType() == TopAbs_EDGE) {
    BRepBuilderAPI_MakeWire mw(TopoDS::Edge(sec));
    if (!mw.IsDone()) {
      throw std::runtime_error(std::string(fn_name) +
                               ": failed to wrap section edge in TopoDS_Wire");
    }
    return mw.Wire();
  }
  throw std::runtime_error(
      std::string(fn_name) +
      ": pipe shell section must be a Wire, Edge, or Vertex");
}

TopoDS_Shape finalize_pipe_shell(
    BRepOffsetAPI_MakePipeShell& builder,
    const PipeShellOptions& opts,
    const char* fn_name) {
  if (!builder.IsReady()) {
    throw std::runtime_error(std::string(fn_name) +
                             ": BRepOffsetAPI_MakePipeShell is not ready");
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        std::string(fn_name) + ": BRepOffsetAPI_MakePipeShell::Build failed (" +
        pipe_error_str(builder.GetStatus()) + ")");
  }
  if (opts.make_solid) {
    if (!builder.MakeSolid()) {
      throw std::runtime_error(
          std::string(fn_name) +
          ": BRepOffsetAPI_MakePipeShell::MakeSolid returned false (profiles "
          "must be closed to build a solid)");
    }
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": produced null shape");
  }
  return res;
}

}  // namespace

// -----------------------------------------------------------------------------
// 3D Fillets & Chamfers (BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> fillet_constant(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    double radius,
    std::uint8_t fillet_shape) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "fillet_constant", "shape");
  if (!(radius > 0.0)) {
    throw std::runtime_error("fillet_constant: radius must be > 0");
  }
  const std::vector<TopoDS_Edge> edges =
      unpack_edges(edges_compound, "fillet_constant", "edges_compound");
  if (edges.empty()) {
    throw std::runtime_error("fillet_constant: edges_compound contains no edges");
  }

  BRepFilletAPI_MakeFillet builder(
      base, to_fillet_shape(fillet_shape, "fillet_constant"));
  for (const TopoDS_Edge& e : edges) {
    builder.Add(radius, e);
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(format_fillet_failure(builder, "fillet_constant"));
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("fillet_constant: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> fillet_linear(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    rust::Slice<const double> r1,
    rust::Slice<const double> r2,
    std::uint8_t fillet_shape) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "fillet_linear", "shape");
  const std::vector<TopoDS_Edge> edges =
      unpack_edges(edges_compound, "fillet_linear", "edges_compound");
  if (edges.empty()) {
    throw std::runtime_error("fillet_linear: edges_compound contains no edges");
  }
  if (r1.size() != edges.size() || r2.size() != edges.size()) {
    throw std::runtime_error(
        "fillet_linear: r1 and r2 lengths must match number of edges");
  }

  BRepFilletAPI_MakeFillet builder(
      base, to_fillet_shape(fillet_shape, "fillet_linear"));
  for (std::size_t i = 0; i < edges.size(); ++i) {
    if (r1[i] < 0.0 || r2[i] < 0.0 || (r1[i] <= 0.0 && r2[i] <= 0.0)) {
      throw std::runtime_error(
          "fillet_linear: radii must be non-negative and not both zero");
    }
    builder.Add(r1[i], r2[i], edges[i]);
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(format_fillet_failure(builder, "fillet_linear"));
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("fillet_linear: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> fillet_variable_points(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    rust::Slice<const std::uint32_t> offsets,
    rust::Slice<const double> u_params,
    rust::Slice<const double> radii,
    std::uint8_t fillet_shape) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "fillet_variable_points", "shape");
  const std::vector<TopoDS_Edge> edges =
      unpack_edges(edges_compound, "fillet_variable_points", "edges_compound");
  if (edges.empty()) {
    throw std::runtime_error(
        "fillet_variable_points: edges_compound contains no edges");
  }
  if (offsets.size() != edges.size() + 1) {
    throw std::runtime_error(
        "fillet_variable_points: offsets length must equal nb_edges + 1");
  }
  if (u_params.size() != radii.size()) {
    throw std::runtime_error(
        "fillet_variable_points: u_params and radii lengths must match");
  }
  if (offsets[0] != 0 ||
      static_cast<std::size_t>(offsets[edges.size()]) != u_params.size()) {
    throw std::runtime_error(
        "fillet_variable_points: invalid CSR offsets bounds");
  }

  BRepFilletAPI_MakeFillet builder(
      base, to_fillet_shape(fillet_shape, "fillet_variable_points"));
  for (std::size_t i = 0; i < edges.size(); ++i) {
    const std::size_t start = static_cast<std::size_t>(offsets[i]);
    const std::size_t end = static_cast<std::size_t>(offsets[i + 1]);
    if (end <= start || end > u_params.size()) {
      throw std::runtime_error(
          "fillet_variable_points: each edge requires at least one (u, radius) "
          "pair in monotonically increasing CSR ranges");
    }
    const int count = static_cast<int>(end - start);
    NCollection_Array1<gp_Pnt2d> u_and_r(1, count);
    for (int k = 0; k < count; ++k) {
      const std::size_t idx = start + static_cast<std::size_t>(k);
      u_and_r.SetValue(k + 1, gp_Pnt2d(u_params[idx], radii[idx]));
    }
    builder.Add(u_and_r, edges[i]);
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        format_fillet_failure(builder, "fillet_variable_points"));
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("fillet_variable_points: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> chamfer_symmetric(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    double distance) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "chamfer_symmetric", "shape");
  if (!(distance > 0.0)) {
    throw std::runtime_error("chamfer_symmetric: distance must be > 0");
  }
  const std::vector<TopoDS_Edge> edges =
      unpack_edges(edges_compound, "chamfer_symmetric", "edges_compound");
  if (edges.empty()) {
    throw std::runtime_error(
        "chamfer_symmetric: edges_compound contains no edges");
  }

  BRepFilletAPI_MakeChamfer builder(base);
  for (const TopoDS_Edge& e : edges) {
    builder.Add(distance, e);
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        "chamfer_symmetric: BRepFilletAPI_MakeChamfer failed");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("chamfer_symmetric: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> chamfer_two_distances(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    const OcctShape& faces_compound,
    double d1,
    double d2) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "chamfer_two_distances", "shape");
  if (!(d1 > 0.0) || !(d2 > 0.0)) {
    throw std::runtime_error(
        "chamfer_two_distances: d1 and d2 must both be > 0");
  }
  const std::vector<TopoDS_Edge> edges =
      unpack_edges(edges_compound, "chamfer_two_distances", "edges_compound");
  const std::vector<TopoDS_Face> faces =
      unpack_faces(faces_compound, "chamfer_two_distances", "faces_compound");
  if (edges.empty()) {
    throw std::runtime_error(
        "chamfer_two_distances: edges_compound contains no edges");
  }
  if (faces.size() != edges.size() && faces.size() != 1) {
    throw std::runtime_error(
        "chamfer_two_distances: faces_compound count must match edges_compound "
        "(or be 1 shared face)");
  }

  BRepFilletAPI_MakeChamfer builder(base);
  for (std::size_t i = 0; i < edges.size(); ++i) {
    const TopoDS_Face& f = faces.size() == 1 ? faces[0] : faces[i];
    builder.Add(d1, d2, edges[i], f);
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        "chamfer_two_distances: BRepFilletAPI_MakeChamfer failed");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("chamfer_two_distances: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> chamfer_distance_angle(
    const OcctShape& shape,
    const OcctShape& edges_compound,
    const OcctShape& faces_compound,
    double distance,
    double angle_rad) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "chamfer_distance_angle", "shape");
  if (!(distance > 0.0) || !(angle_rad > 0.0)) {
    throw std::runtime_error(
        "chamfer_distance_angle: distance and angle_rad must both be > 0");
  }
  const std::vector<TopoDS_Edge> edges =
      unpack_edges(edges_compound, "chamfer_distance_angle", "edges_compound");
  const std::vector<TopoDS_Face> faces =
      unpack_faces(faces_compound, "chamfer_distance_angle", "faces_compound");
  if (edges.empty()) {
    throw std::runtime_error(
        "chamfer_distance_angle: edges_compound contains no edges");
  }
  if (faces.size() != edges.size() && faces.size() != 1) {
    throw std::runtime_error(
        "chamfer_distance_angle: faces_compound count must match "
        "edges_compound (or be 1 shared face)");
  }

  BRepFilletAPI_MakeChamfer builder(base);
  for (std::size_t i = 0; i < edges.size(); ++i) {
    const TopoDS_Face& f = faces.size() == 1 ? faces[0] : faces[i];
    builder.AddDA(distance, angle_rad, edges[i], f);
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        "chamfer_distance_angle: BRepFilletAPI_MakeChamfer failed");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("chamfer_distance_angle: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// 2D Planar Fillets & Chamfers (BRepFilletAPI_MakeFillet2d)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> fillet_2d(
    const OcctShape& face,
    const OcctShape& vertices_compound,
    double radius) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Face f = require_face(face.shape, "fillet_2d", "face");
  if (!(radius > 0.0)) {
    throw std::runtime_error("fillet_2d: radius must be > 0");
  }
  const std::vector<TopoDS_Vertex> vertices =
      unpack_vertices(vertices_compound, "fillet_2d", "vertices_compound");
  if (vertices.empty()) {
    throw std::runtime_error(
        "fillet_2d: vertices_compound contains no vertices");
  }

  BRepFilletAPI_MakeFillet2d builder(f);
  if (builder.Status() != ChFi2d_Ready) {
    throw std::runtime_error(
        std::string("fillet_2d: face initialization failed (") +
        chfi2d_error_str(builder.Status()) + ")");
  }
  for (const TopoDS_Vertex& v : vertices) {
    const TopoDS_Edge fillet_edge = builder.AddFillet(v, radius);
    if (!is_chfi2d_op_ok(fillet_edge, builder.Status())) {
      throw std::runtime_error(std::string("fillet_2d: AddFillet failed (") +
                               chfi2d_error_str(builder.Status()) + ")");
    }
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(std::string("fillet_2d: Build failed (") +
                             chfi2d_error_str(builder.Status()) + ")");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("fillet_2d: produced null shape");
  }
  // BRepFilletAPI_MakeFillet2d rebuilds the planar face without reporting the
  // face-to-face modification through Modified(face), so record it explicitly.
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {f}, res, f, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> chamfer_2d_distances(
    const OcctShape& face,
    const OcctShape& edges1_compound,
    const OcctShape& edges2_compound,
    double d1,
    double d2) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Face f =
      require_face(face.shape, "chamfer_2d_distances", "face");
  if (!(d1 > 0.0) || !(d2 > 0.0)) {
    throw std::runtime_error(
        "chamfer_2d_distances: d1 and d2 must both be > 0");
  }
  const std::vector<TopoDS_Edge> edges1 =
      unpack_edges(edges1_compound, "chamfer_2d_distances", "edges1_compound");
  const std::vector<TopoDS_Edge> edges2 =
      unpack_edges(edges2_compound, "chamfer_2d_distances", "edges2_compound");
  if (edges1.empty() || edges1.size() != edges2.size()) {
    throw std::runtime_error(
        "chamfer_2d_distances: edges1_compound and edges2_compound must be "
        "non-empty and have equal edge counts");
  }

  BRepFilletAPI_MakeFillet2d builder(f);
  if (builder.Status() != ChFi2d_Ready) {
    throw std::runtime_error(
        std::string("chamfer_2d_distances: face initialization failed (") +
        chfi2d_error_str(builder.Status()) + ")");
  }
  for (std::size_t i = 0; i < edges1.size(); ++i) {
    const TopoDS_Edge ch_edge = builder.AddChamfer(edges1[i], edges2[i], d1, d2);
    if (!is_chfi2d_op_ok(ch_edge, builder.Status())) {
      throw std::runtime_error(
          std::string("chamfer_2d_distances: AddChamfer failed (") +
          chfi2d_error_str(builder.Status()) + ")");
    }
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        std::string("chamfer_2d_distances: Build failed (") +
        chfi2d_error_str(builder.Status()) + ")");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("chamfer_2d_distances: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {f}, res, f, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> chamfer_2d_distance_angle(
    const OcctShape& face,
    const OcctShape& edges_compound,
    const OcctShape& vertices_compound,
    double distance,
    double angle_rad) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Face f =
      require_face(face.shape, "chamfer_2d_distance_angle", "face");
  if (!(distance > 0.0) || !(angle_rad > 0.0)) {
    throw std::runtime_error(
        "chamfer_2d_distance_angle: distance and angle_rad must both be > 0");
  }
  const std::vector<TopoDS_Edge> edges = unpack_edges(
      edges_compound, "chamfer_2d_distance_angle", "edges_compound");
  const std::vector<TopoDS_Vertex> vertices = unpack_vertices(
      vertices_compound, "chamfer_2d_distance_angle", "vertices_compound");
  if (edges.empty() || edges.size() != vertices.size()) {
    throw std::runtime_error(
        "chamfer_2d_distance_angle: edges_compound and vertices_compound must "
        "be non-empty and have equal counts");
  }

  BRepFilletAPI_MakeFillet2d builder(f);
  if (builder.Status() != ChFi2d_Ready) {
    throw std::runtime_error(
        std::string("chamfer_2d_distance_angle: face initialization failed (") +
        chfi2d_error_str(builder.Status()) + ")");
  }
  for (std::size_t i = 0; i < edges.size(); ++i) {
    const TopoDS_Edge ch_edge =
        builder.AddChamfer(edges[i], vertices[i], distance, angle_rad);
    if (!is_chfi2d_op_ok(ch_edge, builder.Status())) {
      throw std::runtime_error(
          std::string("chamfer_2d_distance_angle: AddChamfer failed (") +
          chfi2d_error_str(builder.Status()) + ")");
    }
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        std::string("chamfer_2d_distance_angle: Build failed (") +
        chfi2d_error_str(builder.Status()) + ")");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("chamfer_2d_distance_angle: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {f}, res, f, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Hollowing / ThickSolid & 2D/3D Offsets (BRepOffsetAPI_*)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> make_thick_solid_by_simple(
    const OcctShape& shape,
    double offset) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "make_thick_solid_by_simple", "shape");

  BRepOffsetAPI_MakeThickSolid builder;
  // MakeThickSolidBySimple executes directly (Build() is a no-op).
  builder.MakeThickSolidBySimple(base, offset);
  if (!builder.IsDone()) {
    throw std::runtime_error(
        "make_thick_solid_by_simple: MakeThickSolidBySimple failed");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error(
        "make_thick_solid_by_simple: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_thick_solid_by_join(
    const OcctShape& shape,
    const OcctShape& closing_faces_compound,
    double offset,
    double tol,
    std::uint8_t mode,
    bool intersection,
    bool self_inter,
    std::uint8_t join_type,
    bool remove_int_edges) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "make_thick_solid_by_join", "shape");
  const std::vector<TopoDS_Face> closing_faces = unpack_faces(
      closing_faces_compound,
      "make_thick_solid_by_join",
      "closing_faces_compound");

  NCollection_List<TopoDS_Shape> closing_list;
  for (const TopoDS_Face& f : closing_faces) {
    closing_list.Append(f);
  }

  BRepOffsetAPI_MakeThickSolid builder;
  // MakeThickSolidByJoin executes directly (Build() is a no-op).
  builder.MakeThickSolidByJoin(
      base,
      closing_list,
      offset,
      tol,
      to_offset_mode(mode, "make_thick_solid_by_join"),
      intersection,
      self_inter,
      to_join_type(join_type, "make_thick_solid_by_join"),
      remove_int_edges,
      Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        std::string("make_thick_solid_by_join: MakeThickSolidByJoin failed (") +
        brep_offset_error_str(builder.MakeOffset().Error()) + ")");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error(
        std::string("make_thick_solid_by_join: produced null shape (") +
        brep_offset_error_str(builder.MakeOffset().Error()) + ")");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_offset_2d_wire(
    const OcctShape& wire_or_wires,
    double offset,
    double alt,
    std::uint8_t join_type,
    bool is_open_result,
    bool to_approx) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(wire_or_wires, "make_offset_2d_wire", "wire_or_wires");
  const std::vector<TopoDS_Shape> items = unpack_shapes(wire_or_wires);
  if (items.empty()) {
    throw std::runtime_error(
        "make_offset_2d_wire: wire_or_wires contains no wires");
  }

  BRepOffsetAPI_MakeOffset builder;
  builder.Init(to_join_type(join_type, "make_offset_2d_wire"), is_open_result);
  builder.SetApprox(to_approx);
  for (const TopoDS_Shape& item : items) {
    builder.AddWire(require_wire_or_single_edge(
        item, "make_offset_2d_wire", "wire_or_wires"));
  }
  builder.Perform(offset, alt);
  if (!builder.IsDone()) {
    throw std::runtime_error(
        "make_offset_2d_wire: BRepOffsetAPI_MakeOffset::Perform failed");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("make_offset_2d_wire: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {wire_or_wires.shape}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_offset_2d_face(
    const OcctShape& spine_face,
    const OcctShape& extra_wires,
    double offset,
    double alt,
    std::uint8_t join_type,
    bool is_open_result,
    bool to_approx) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Face face =
      require_face(spine_face.shape, "make_offset_2d_face", "spine_face");

  BRepOffsetAPI_MakeOffset builder;
  builder.Init(
      face, to_join_type(join_type, "make_offset_2d_face"), is_open_result);
  builder.SetApprox(to_approx);
  const std::vector<TopoDS_Shape> items = unpack_shapes(extra_wires);
  for (const TopoDS_Shape& item : items) {
    builder.AddWire(
        require_wire_or_single_edge(item, "make_offset_2d_face", "extra_wires"));
  }
  builder.Perform(offset, alt);
  if (!builder.IsDone()) {
    throw std::runtime_error(
        "make_offset_2d_face: BRepOffsetAPI_MakeOffset::Perform failed");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("make_offset_2d_face: produced null shape");
  }
  occ::handle<BRepTools_History> hist = collect_make_shape_history(
      builder, {spine_face.shape, extra_wires.shape}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_offset_shape_by_simple(
    const OcctShape& shape,
    double offset) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "make_offset_shape_by_simple", "shape");

  BRepOffsetAPI_MakeOffsetShape builder;
  // PerformBySimple executes directly (Build() is a no-op).
  builder.PerformBySimple(base, offset);
  if (!builder.IsDone()) {
    throw std::runtime_error(
        "make_offset_shape_by_simple: PerformBySimple failed");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error(
        "make_offset_shape_by_simple: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_offset_shape_by_join(
    const OcctShape& shape,
    double offset,
    double tol,
    std::uint8_t mode,
    bool intersection,
    bool self_inter,
    std::uint8_t join_type,
    bool remove_int_edges) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "make_offset_shape_by_join", "shape");

  BRepOffsetAPI_MakeOffsetShape builder;
  // PerformByJoin executes directly (Build() is a no-op).
  builder.PerformByJoin(
      base,
      offset,
      tol,
      to_offset_mode(mode, "make_offset_shape_by_join"),
      intersection,
      self_inter,
      to_join_type(join_type, "make_offset_shape_by_join"),
      remove_int_edges,
      Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        std::string("make_offset_shape_by_join: PerformByJoin failed (") +
        brep_offset_error_str(builder.MakeOffset().Error()) + ")");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error(
        std::string("make_offset_shape_by_join: produced null shape (") +
        brep_offset_error_str(builder.MakeOffset().Error()) + ")");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Pipe, PipeShell, ThruSections (Loft), and DraftAngle (BRepOffsetAPI_*)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> make_pipe(
    const OcctShape& spine_wire,
    const OcctShape& profile,
    std::uint8_t trihedron_mode,
    bool force_approx_c1) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Wire spine =
      require_wire_or_single_edge(spine_wire.shape, "make_pipe", "spine_wire");
  const TopoDS_Shape& prof =
      require_non_null_shape(profile, "make_pipe", "profile");

  BRepOffsetAPI_MakePipe builder(
      spine,
      prof,
      to_trihedron_mode(trihedron_mode, "make_pipe"),
      force_approx_c1);
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error("make_pipe: BRepOffsetAPI_MakePipe failed");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("make_pipe: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {spine_wire.shape, prof}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_pipe_shell(
    const OcctShape& spine_wire,
    const OcctShape& sections_compound,
    const OcctShape& aux_or_support,
    const PipeShellOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Wire spine = require_wire_or_single_edge(
      spine_wire.shape, "make_pipe_shell", "spine_wire");
  const std::vector<TopoDS_Shape> sections = unpack_shapes(sections_compound);
  if (sections.empty()) {
    throw std::runtime_error(
        "make_pipe_shell: sections_compound contains no sections");
  }

  BRepOffsetAPI_MakePipeShell builder(spine);
  configure_pipe_shell(builder, aux_or_support, opts, "make_pipe_shell");
  for (const TopoDS_Shape& sec : sections) {
    const TopoDS_Shape norm_sec =
        normalize_pipe_section(sec, "make_pipe_shell");
    const bool with_corr =
        norm_sec.ShapeType() == TopAbs_VERTEX ? false : opts.with_correction;
    builder.Add(norm_sec, opts.with_contact, with_corr);
  }

  TopoDS_Shape res = finalize_pipe_shell(builder, opts, "make_pipe_shell");
  occ::handle<BRepTools_History> hist = collect_make_shape_history(
      builder, {spine_wire.shape, sections_compound.shape}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_pipe_shell_at_vertices(
    const OcctShape& spine_wire,
    const OcctShape& sections_compound,
    const OcctShape& locations_compound,
    const OcctShape& aux_or_support,
    const PipeShellOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Wire spine = require_wire_or_single_edge(
      spine_wire.shape, "make_pipe_shell_at_vertices", "spine_wire");
  const std::vector<TopoDS_Shape> sections = unpack_shapes(sections_compound);
  const std::vector<TopoDS_Vertex> locations = unpack_vertices(
      locations_compound,
      "make_pipe_shell_at_vertices",
      "locations_compound");
  if (sections.empty() || sections.size() != locations.size()) {
    throw std::runtime_error(
        "make_pipe_shell_at_vertices: sections_compound and locations_compound "
        "must be non-empty and have matching counts");
  }

  BRepOffsetAPI_MakePipeShell builder(spine);
  configure_pipe_shell(
      builder, aux_or_support, opts, "make_pipe_shell_at_vertices");
  for (std::size_t i = 0; i < sections.size(); ++i) {
    const TopoDS_Shape norm_sec =
        normalize_pipe_section(sections[i], "make_pipe_shell_at_vertices");
    const bool with_corr =
        norm_sec.ShapeType() == TopAbs_VERTEX ? false : opts.with_correction;
    builder.Add(norm_sec, locations[i], opts.with_contact, with_corr);
  }

  TopoDS_Shape res =
      finalize_pipe_shell(builder, opts, "make_pipe_shell_at_vertices");
  occ::handle<BRepTools_History> hist = collect_make_shape_history(
      builder, {spine_wire.shape, sections_compound.shape}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_thru_sections(
    const OcctShape& sections_compound,
    const ThruSectionsOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  const std::vector<TopoDS_Shape> sections = unpack_shapes(sections_compound);
  if (sections.size() < 2) {
    throw std::runtime_error(
        "make_thru_sections: at least 2 sections are required");
  }

  const double pres3d = opts.pres3d > 0.0 ? opts.pres3d : 1.0e-6;
  BRepOffsetAPI_ThruSections builder(opts.is_solid, opts.ruled, pres3d);
  builder.CheckCompatibility(opts.check_compatibility);
  builder.SetSmoothing(opts.use_smoothing);
  builder.SetContinuity(
      to_geom_continuity(opts.continuity, "make_thru_sections"));
  builder.SetParType(to_approx_par_type(opts.par_type, "make_thru_sections"));
  if (opts.max_degree > 0) {
    builder.SetMaxDegree(static_cast<int>(opts.max_degree));
  }
  builder.SetMutableInput(opts.mutable_input);

  for (const TopoDS_Shape& sec : sections) {
    if (sec.ShapeType() == TopAbs_WIRE) {
      builder.AddWire(TopoDS::Wire(sec));
    } else if (sec.ShapeType() == TopAbs_VERTEX) {
      builder.AddVertex(TopoDS::Vertex(sec));
    } else if (sec.ShapeType() == TopAbs_EDGE) {
      BRepBuilderAPI_MakeWire mw(TopoDS::Edge(sec));
      if (!mw.IsDone()) {
        throw std::runtime_error(
            "make_thru_sections: failed to wrap section edge in TopoDS_Wire");
      }
      builder.AddWire(mw.Wire());
    } else {
      throw std::runtime_error(
          "make_thru_sections: each section must be a Wire, Edge, or Vertex");
    }
  }

  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        std::string("make_thru_sections: BRepOffsetAPI_ThruSections failed (") +
        thru_sections_error_str(builder.GetStatus()) + ")");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("make_thru_sections: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {sections_compound.shape}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_draft_angle(
    const OcctShape& shape,
    const OcctShape& faces_compound,
    const std::array<double, 3>& dir,
    double angle_rad,
    const std::array<double, 3>& neutral_origin,
    const std::array<double, 3>& neutral_normal,
    bool flag) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "make_draft_angle", "shape");
  const std::vector<TopoDS_Face> faces =
      unpack_faces(faces_compound, "make_draft_angle", "faces_compound");
  if (faces.empty()) {
    throw std::runtime_error(
        "make_draft_angle: faces_compound contains no faces");
  }

  const gp_Dir pull_dir = to_gp_dir(dir);
  const gp_Pln neutral_pln(to_gp_pnt(neutral_origin),
                           to_gp_dir(neutral_normal));

  BRepOffsetAPI_DraftAngle builder(base);
  for (const TopoDS_Face& f : faces) {
    builder.Add(f, pull_dir, angle_rad, neutral_pln, flag);
    if (!builder.AddDone()) {
      throw std::runtime_error(
          std::string("make_draft_angle: Add failed on face (") +
          draft_error_str(builder.Status()) + ")");
    }
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        std::string("make_draft_angle: Build failed (") +
        draft_error_str(builder.Status()) + ")");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("make_draft_angle: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> make_draft_angle_per_face(
    const OcctShape& shape,
    const OcctShape& faces_compound,
    rust::Slice<const double> angles_rad,
    const std::array<double, 3>& dir,
    const std::array<double, 3>& neutral_origin,
    const std::array<double, 3>& neutral_normal,
    bool flag) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& base =
      require_non_null_shape(shape, "make_draft_angle_per_face", "shape");
  const std::vector<TopoDS_Face> faces = unpack_faces(
      faces_compound, "make_draft_angle_per_face", "faces_compound");
  if (faces.empty() || angles_rad.size() != faces.size()) {
    throw std::runtime_error(
        "make_draft_angle_per_face: faces_compound must be non-empty and match "
        "angles_rad length");
  }

  const gp_Dir pull_dir = to_gp_dir(dir);
  const gp_Pln neutral_pln(to_gp_pnt(neutral_origin),
                           to_gp_dir(neutral_normal));

  BRepOffsetAPI_DraftAngle builder(base);
  for (std::size_t i = 0; i < faces.size(); ++i) {
    builder.Add(faces[i], pull_dir, angles_rad[i], neutral_pln, flag);
    if (!builder.AddDone()) {
      throw std::runtime_error(
          std::string("make_draft_angle_per_face: Add failed on face ") +
          std::to_string(i) + " (" + draft_error_str(builder.Status()) + ")");
    }
  }
  builder.Build(Message_ProgressRange());
  if (!builder.IsDone()) {
    throw std::runtime_error(
        std::string("make_draft_angle_per_face: Build failed (") +
        draft_error_str(builder.Status()) + ")");
  }
  TopoDS_Shape res = builder.Shape();
  if (res.IsNull()) {
    throw std::runtime_error("make_draft_angle_per_face: produced null shape");
  }
  occ::handle<BRepTools_History> hist =
      collect_make_shape_history(builder, {base}, res);
  return make_algo_result(std::move(res), std::move(hist));
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// ShapeFix & ShapeAnalysis
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> shape_fix_shape(
    const OcctShape& shape,
    double precision,
    double min_tol,
    double max_tol) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s =
      require_non_null_shape(shape, "shape_fix_shape", "shape");

  ShapeFix_Shape fixer(s);
  if (precision > 0.0) {
    fixer.SetPrecision(precision);
  }
  if (min_tol > 0.0) {
    fixer.SetMinTolerance(min_tol);
  }
  if (max_tol > 0.0) {
    fixer.SetMaxTolerance(max_tol);
  }
  fixer.Perform(Message_ProgressRange());
  return make_shape(fixer.Shape());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> shape_fix_wire(
    const OcctShape& wire,
    const OcctShape& face,
    double precision,
    bool closed_wire_mode) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Wire w =
      require_wire_or_single_edge(wire.shape, "shape_fix_wire", "wire");

  ShapeFix_Wire fixer;
  fixer.Load(w);
  if (!face.shape.IsNull()) {
    fixer.SetFace(require_face(face.shape, "shape_fix_wire", "face"));
  }
  if (precision > 0.0) {
    fixer.SetPrecision(precision);
  }
  fixer.ClosedWireMode() = closed_wire_mode;
  fixer.Perform(Message_ProgressRange());
  return make_shape(fixer.Wire());
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> shape_fix_face(
    const OcctShape& face,
    double precision,
    bool fix_orientation,
    bool fix_small_area_wire) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Face f = require_face(face.shape, "shape_fix_face", "face");

  ShapeFix_Face fixer(f);
  if (precision > 0.0) {
    fixer.SetPrecision(precision);
  }
  fixer.FixOrientationMode() = fix_orientation ? 1 : 0;
  fixer.FixSmallAreaWireMode() = fix_small_area_wire ? 1 : 0;
  fixer.Perform(Message_ProgressRange());
  TopoDS_Shape res = fixer.Result();
  if (res.IsNull()) {
    res = fixer.Face();
  }
  return make_shape(std::move(res));
  B123D_OCCT_TRY_END
}

double shape_analysis_tolerance(
    const OcctShape& shape,
    std::int32_t mode,
    std::int32_t shape_type) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s =
      require_non_null_shape(shape, "shape_analysis_tolerance", "shape");
  const TopAbs_ShapeEnum st =
      to_shape_enum(shape_type, "shape_analysis_tolerance");

  ShapeAnalysis_ShapeTolerance analyzer;
  return analyzer.Tolerance(s, static_cast<int>(mode), st);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> shape_analysis_over_tolerance(
    const OcctShape& shape,
    double value,
    std::int32_t shape_type) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s =
      require_non_null_shape(shape, "shape_analysis_over_tolerance", "shape");
  const TopAbs_ShapeEnum st =
      to_shape_enum(shape_type, "shape_analysis_over_tolerance");

  ShapeAnalysis_ShapeTolerance analyzer;
  const occ::handle<NCollection_HSequence<TopoDS_Shape>> over =
      analyzer.OverTolerance(s, value, st);

  TopoDS_Compound comp;
  BRep_Builder bb;
  bb.MakeCompound(comp);
  if (!over.IsNull()) {
    for (int i = 1; i <= over->Length(); ++i) {
      bb.Add(comp, over->Value(i));
    }
  }
  return make_shape(std::move(comp));
  B123D_OCCT_TRY_END
}

bool shape_analysis_edge_has_curve3d(const OcctShape& edge) {
  B123D_OCCT_TRY_BEGIN
  if (edge.shape.IsNull() || edge.shape.ShapeType() != TopAbs_EDGE) {
    return false;
  }
  try {
    ShapeAnalysis_Edge sae;
    return sae.HasCurve3d(TopoDS::Edge(edge.shape));
  } catch (...) {
    return false;
  }
  B123D_OCCT_TRY_END
}

bool shape_analysis_edge_is_closed3d(const OcctShape& edge) {
  B123D_OCCT_TRY_BEGIN
  if (edge.shape.IsNull() || edge.shape.ShapeType() != TopAbs_EDGE) {
    return false;
  }
  try {
    ShapeAnalysis_Edge sae;
    return sae.IsClosed3d(TopoDS::Edge(edge.shape));
  } catch (...) {
    return false;
  }
  B123D_OCCT_TRY_END
}

bool shape_analysis_edge_has_pcurve(
    const OcctShape& edge,
    const OcctShape& face) {
  B123D_OCCT_TRY_BEGIN
  if (edge.shape.IsNull() || edge.shape.ShapeType() != TopAbs_EDGE ||
      face.shape.IsNull() || face.shape.ShapeType() != TopAbs_FACE) {
    return false;
  }
  try {
    ShapeAnalysis_Edge sae;
    return sae.HasPCurve(TopoDS::Edge(edge.shape), TopoDS::Face(face.shape));
  } catch (...) {
    return false;
  }
  B123D_OCCT_TRY_END
}

bool shape_analysis_edge_is_seam(const OcctShape& edge, const OcctShape& face) {
  B123D_OCCT_TRY_BEGIN
  if (edge.shape.IsNull() || edge.shape.ShapeType() != TopAbs_EDGE ||
      face.shape.IsNull() || face.shape.ShapeType() != TopAbs_FACE) {
    return false;
  }
  try {
    ShapeAnalysis_Edge sae;
    return sae.IsSeam(TopoDS::Edge(edge.shape), TopoDS::Face(face.shape));
  } catch (...) {
    return false;
  }
  B123D_OCCT_TRY_END
}

EdgeBoundUV shape_analysis_edge_bound_uv(
    const OcctShape& edge,
    const OcctShape& face) {
  B123D_OCCT_TRY_BEGIN
  if (edge.shape.IsNull() || edge.shape.ShapeType() != TopAbs_EDGE ||
      face.shape.IsNull() || face.shape.ShapeType() != TopAbs_FACE) {
    return EdgeBoundUV{false, 0.0, 0.0, 0.0, 0.0};
  }
  try {
    ShapeAnalysis_Edge sae;
    gp_Pnt2d first_uv;
    gp_Pnt2d last_uv;
    if (!sae.BoundUV(TopoDS::Edge(edge.shape),
                     TopoDS::Face(face.shape),
                     first_uv,
                     last_uv)) {
      return EdgeBoundUV{false, 0.0, 0.0, 0.0, 0.0};
    }
    return EdgeBoundUV{
        true, first_uv.X(), first_uv.Y(), last_uv.X(), last_uv.Y()};
  } catch (...) {
    return EdgeBoundUV{false, 0.0, 0.0, 0.0, 0.0};
  }
  B123D_OCCT_TRY_END
}

EdgeCurveRange shape_analysis_edge_curve3d_range(
    const OcctShape& edge,
    bool orient) {
  B123D_OCCT_TRY_BEGIN
  if (edge.shape.IsNull() || edge.shape.ShapeType() != TopAbs_EDGE) {
    return EdgeCurveRange{false, 0.0, 0.0};
  }
  try {
    ShapeAnalysis_Edge sae;
    occ::handle<Geom_Curve> c3d;
    double first = 0.0;
    double last = 0.0;
    if (!sae.Curve3d(TopoDS::Edge(edge.shape), c3d, first, last, orient)) {
      return EdgeCurveRange{false, 0.0, 0.0};
    }
    return EdgeCurveRange{true, first, last};
  } catch (...) {
    return EdgeCurveRange{false, 0.0, 0.0};
  }
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctGeom2dCurve> shape_analysis_edge_pcurve(
    const OcctShape& edge,
    const OcctShape& face,
    bool orient) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Edge e =
      require_edge(edge.shape, "shape_analysis_edge_pcurve", "edge");
  const TopoDS_Face f =
      require_face(face.shape, "shape_analysis_edge_pcurve", "face");

  ShapeAnalysis_Edge sae;
  occ::handle<Geom2d_Curve> c2d;
  double first = 0.0;
  double last = 0.0;
  if (!sae.PCurve(e, f, c2d, first, last, orient) || c2d.IsNull()) {
    throw std::runtime_error(
        "shape_analysis_edge_pcurve: edge has no pcurve on face");
  }
  return make_geom2d_curve(std::move(c2d));
  B123D_OCCT_TRY_END
}

EdgeCurveRange shape_analysis_edge_pcurve_range(
    const OcctShape& edge,
    const OcctShape& face,
    bool orient) {
  B123D_OCCT_TRY_BEGIN
  if (edge.shape.IsNull() || edge.shape.ShapeType() != TopAbs_EDGE ||
      face.shape.IsNull() || face.shape.ShapeType() != TopAbs_FACE) {
    return EdgeCurveRange{false, 0.0, 0.0};
  }
  try {
    ShapeAnalysis_Edge sae;
    occ::handle<Geom2d_Curve> c2d;
    double first = 0.0;
    double last = 0.0;
    if (!sae.PCurve(TopoDS::Edge(edge.shape),
                    TopoDS::Face(face.shape),
                    c2d,
                    first,
                    last,
                    orient)) {
      return EdgeCurveRange{false, 0.0, 0.0};
    }
    return EdgeCurveRange{true, first, last};
  } catch (...) {
    return EdgeCurveRange{false, 0.0, 0.0};
  }
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
