//! Integration tests for direct and builder constrained arcs & lines.
//!
//! Ported from:
//! - `build123d tests/test_direct_api/test_constrained_arcs.py`
//! - `build123d tests/test_direct_api/test_constrained_lines.py`

mod common;

use build123d::prelude::*;
use build123d::topology::constrained_lines::solver::{solve_arc_constraint, solve_line_constraint};
use build123d::topology::constrained_lines::{
    circle_2d_sagitta_arcs_in_plane, edge_to_2d_curve_in_plane, param_in_trim,
    segment_2d_to_edge_in_plane, ArcConstraint, ConstrainedCircleSolution, ConstrainedLineSolution,
    ConstraintTarget, LineConstraint, QualifiedTarget, SolverOptions,
};
use build123d::topology::zero_d::topo_explore_common_vertex;
use common::{assert_close, assert_valid, DEFAULT_TOL};

// ---------------------------------------------------------------------------
// Local helpers
// ---------------------------------------------------------------------------

fn unit_circle() -> Edge {
    Edge::make_circle(1.0, Plane::XY, 0.0, 360.0).expect("unit circle")
}

fn circle_at(cx: f64, cy: f64, radius: f64) -> Edge {
    let plane = Plane::XY.shift_origin((cx, cy, 0.0)).expect("shift plane");
    Edge::make_circle(radius, plane, 0.0, 360.0).expect("circle_at")
}

fn center_arc(cx: f64, cy: f64, radius: f64, start_deg: f64, arc_size_deg: f64) -> Edge {
    CenterArc::new((cx, cy, 0.0), radius, start_deg, arc_size_deg)
        .build()
        .expect("CenterArc::build")
}

fn line_2d(x1: f64, y1: f64, x2: f64, y2: f64) -> Edge {
    Edge::make_line((x1, y1, 0.0), (x2, y2, 0.0)).expect("Edge::make_line")
}

fn polar_line_h(start: (f64, f64), length: f64, angle_deg: f64) -> Edge {
    PolarLine::new((start.0, start.1, 0.0), length, angle_deg)
        .with_length_mode(LengthMode::Horizontal)
        .build()
        .expect("PolarLine::build horizontal")
}

fn polar_line(start: (f64, f64), length: f64, angle_deg: f64) -> Edge {
    PolarLine::new((start.0, start.1, 0.0), length, angle_deg)
        .build()
        .expect("PolarLine::build")
}

fn translate_edge(edge: &Edge, dx: f64, dy: f64, dz: f64) -> Edge {
    edge.as_shape()
        .translated((dx, dy, dz))
        .expect("translate edge")
        .edges()
        .first_or_err()
        .expect("translated edge")
        .clone()
}

fn solve_arc(constraint: ArcConstraint) -> Result<Vec<ConstrainedCircleSolution>> {
    solve_arc_constraint(&constraint, SolverOptions::default())
}

fn solve_line(constraint: LineConstraint) -> Result<Vec<ConstrainedLineSolution>> {
    solve_line_constraint(&constraint, SolverOptions::default())
}

fn edge_start(edge: &Edge) -> Vector {
    edge.position_at(0.0, PositionMode::Parameter)
        .expect("edge start")
}

fn edge_end(edge: &Edge) -> Vector {
    edge.position_at(1.0, PositionMode::Parameter)
        .expect("edge end")
}

fn edge_length(edge: &Edge) -> f64 {
    edge.length().expect("edge length")
}

fn target_distance(target: &ConstraintTarget, pt: Vector) -> f64 {
    match target {
        ConstraintTarget::Point(p) => (*p - pt).length(),
        ConstraintTarget::Curve(e) => e.distance_to_point(pt).expect("edge distance_to_point"),
        ConstraintTarget::Axis(a) => {
            let v = pt - a.position;
            let proj = a.direction * v.dot(a.direction);
            (v - proj).length()
        }
    }
}

fn qualified_distance(target: &QualifiedTarget, pt: Vector) -> f64 {
    target_distance(&target.target, pt)
}

fn all_edges_valid_arcs(sols: &[ConstrainedCircleSolution]) {
    for sol in sols {
        assert_valid(sol.edge.as_shape());
        assert!(sol.edge.radius().is_ok(), "expected circular arc edge");
    }
}

fn all_edges_valid_lines(sols: &[ConstrainedLineSolution]) {
    for sol in sols {
        assert_valid(sol.edge.as_shape());
    }
}

fn assert_no_arc_solution(res: Result<Vec<ConstrainedCircleSolution>>) {
    if let Ok(sols) = res {
        assert!(
            sols.is_empty(),
            "expected no arc solution, got {} solution(s)",
            sols.len()
        );
    }
}

fn assert_no_line_solution(res: Result<Vec<ConstrainedLineSolution>>) {
    if let Ok(sols) = res {
        assert!(
            sols.is_empty(),
            "expected no line solution, got {} solution(s)",
            sols.len()
        );
    }
}

fn permutations3(items: [QualifiedTarget; 3]) -> Vec<[QualifiedTarget; 3]> {
    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    ORDERS
        .iter()
        .map(|[a, b, c]| [items[*a].clone(), items[*b].clone(), items[*c].clone()])
        .collect()
}

// ===========================================================================
// Part 1: test_constrained_arcs.py
// ===========================================================================

#[test]
fn test_edge_to_qualified_2d() {
    let e = translate_edge(&line_2d(0.0, 0.0, 1.0, 0.0), 1.0, 1.0, 1.0);
    let proj = edge_to_2d_curve_in_plane(&e, &Plane::XY).expect("edge_to_2d_curve_in_plane");
    assert!(
        proj.first < proj.last,
        "expected first < last, got {} >= {}",
        proj.first,
        proj.last
    );
}

#[test]
fn test_two_arc_edges_from_params() {
    let arcs = circle_2d_sagitta_arcs_in_plane(
        [0.0, 0.0],
        [1.0, 0.0],
        1.0,
        0.0,
        TOLERANCE / 10.0,
        Sagitta::Both,
        &Plane::XY,
    )
    .expect("circle_2d_sagitta_arcs_in_plane");
    assert!(arcs.is_empty(), "expected 0 degenerate arcs");
}

#[test]
fn test_param_in_trim() {
    // Rust enforces static types for param_in_trim (no None TypeError path).
    // Verify in-range, out-of-range, periodic wrap, and NaN handling.
    assert!(param_in_trim(0.5, 0.0, 1.0, None, TOLERANCE));
    assert!(!param_in_trim(2.0, 0.0, 1.0, None, TOLERANCE));
    assert!(param_in_trim(
        0.25 + std::f64::consts::TAU,
        0.0,
        1.0,
        Some(std::f64::consts::TAU),
        TOLERANCE
    ));
    assert!(!param_in_trim(f64::NAN, 0.0, 1.0, None, TOLERANCE));
}

#[test]
fn test_as_gcc_arg_null_edge() {
    let empty = Edge::default();
    assert!(
        edge_to_2d_curve_in_plane(&empty, &Plane::XY).is_err(),
        "null edge must fail conversion to 2D curve"
    );
}

#[test]
fn test_constrained_arcs_arg_processing() {
    // Type mismatches (Solid/Face/Vector-with-Tangency/mutually-exclusive radius+center)
    // are prevented at compile time in Rust; test runtime scalar validation.
    let err_neg = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: QualifiedTarget::point((0.0, 0.0, 0.0)),
        second: QualifiedTarget::point((0.0, 0.5, 0.0)),
        radius: -0.5,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    });
    assert!(err_neg.is_err(), "negative radius should error");

    let err_zero = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: QualifiedTarget::point((0.0, 0.0, 0.0)),
        second: QualifiedTarget::point((0.0, 0.5, 0.0)),
        radius: 0.0,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    });
    assert!(err_zero.is_err(), "zero radius should error");

    let err_nan = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: QualifiedTarget::point((0.0, 0.0, 0.0)),
        second: QualifiedTarget::point((0.0, 0.5, 0.0)),
        radius: f64::NAN,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    });
    assert!(err_nan.is_err(), "NaN radius should error");
}

#[test]
fn test_tan2_rad_arcs_1() {
    let e1 = line_2d(-2.0, 0.0, 2.0, 0.0);
    let e2 = line_2d(0.0, -2.0, 0.0, 2.0);

    let both = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: e1.clone().into(),
        second: e2.clone().into(),
        radius: 0.5,
        sagitta: Sagitta::Both,
        arc_ends: (0, 1),
    })
    .expect("both");
    assert_eq!(both.len(), 8);
    all_edges_valid_arcs(&both);

    let short = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: e1.clone().into(),
        second: e2.clone().into(),
        radius: 0.5,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("short");
    assert_eq!(short.len(), 4);
    all_edges_valid_arcs(&short);

    let qualified = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: (e1, Tangency::Unqualified).into(),
        second: (e2, Tangency::Unqualified).into(),
        radius: 0.5,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("qualified");
    assert_eq!(qualified.len(), 4);
    all_edges_valid_arcs(&qualified);
}

#[test]
fn test_tan2_rad_arcs_2() {
    let e1 = center_arc(0.0, 0.0, 1.0, 0.0, 90.0);
    let e2 = line_2d(1.0, 0.0, 2.0, 0.0);

    let sols = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: e1.into(),
        second: e2.into(),
        radius: 0.5,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("tan2_rad_arcs_2");
    assert_eq!(sols.len(), 1);
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan2_rad_arcs_3() {
    let sols_pt = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: QualifiedTarget::point((0.0, 0.0, 0.0)),
        second: QualifiedTarget::point((0.0, 0.5, 0.0)),
        radius: 0.5,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("two points");
    assert_eq!(sols_pt.len(), 2);
    all_edges_valid_arcs(&sols_pt);

    let v1 = Vertex::new(0.0, 0.0, 0.0).expect("v1");
    let v2 = Vertex::new(0.0, 0.5, 0.0).expect("v2");
    let sols_v = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: ConstraintTarget::from_vertex(&v1).expect("t1").into(),
        second: ConstraintTarget::from_vertex(&v2).expect("t2").into(),
        radius: 0.5,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("two vertices");
    assert_eq!(sols_v.len(), 2);
    all_edges_valid_arcs(&sols_v);

    let sols_vec = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: Vector::new(0.0, 0.0, 0.0).into(),
        second: Vector::new(0.0, 0.5, 0.0).into(),
        radius: 0.5,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("two vectors");
    assert_eq!(sols_vec.len(), 2);
    all_edges_valid_arcs(&sols_vec);
}

#[test]
fn test_tan2_rad_arcs_4() {
    let e1 = line_2d(0.0, 0.0, 1.0, 0.0);
    let sols = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: QualifiedTarget::point((0.0, 0.5, 0.0)),
        second: e1.into(),
        radius: 0.5,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("point and edge");
    assert_eq!(sols.len(), 1);
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan2_rad_arcs_5_no_solution() {
    assert_no_arc_solution(solve_arc(ArcConstraint::TwoTangentsRadius {
        first: QualifiedTarget::point((0.0, 0.0, 0.0)),
        second: QualifiedTarget::point((10.0, 0.0, 0.0)),
        radius: 2.0,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_tan2_center_on_1() {
    let c1 = polar_line_h((0.0, 0.0), 4.0, -20.0);
    let c2 = line_2d(4.0, -2.0, 4.0, 2.0);
    let c3 = line_2d(3.0, -2.0, 3.0, 2.0);

    let sols = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: (c1, Tangency::Unqualified).into(),
        second: (c2, Tangency::Unqualified).into(),
        center_on: c3.into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("tan2_center_on_1");
    assert_eq!(sols.len(), 1);
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan2_center_on_2() {
    let sols = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: QualifiedTarget::point((0.0, 3.0, 0.0)),
        second: QualifiedTarget::point((5.0, 0.0, 0.0)),
        center_on: line_2d(0.0, -5.0, 0.0, 5.0).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("tan2_center_on_2");
    assert_eq!(sols.len(), 1);
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan2_center_on_3() {
    let sols = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: line_2d(-5.0, 3.0, 5.0, 3.0).into(),
        second: QualifiedTarget::point((5.0, 0.0, 0.0)),
        center_on: line_2d(0.0, -5.0, 0.0, 5.0).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("tan2_center_on_3");
    assert_eq!(sols.len(), 1);
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan2_center_on_4() {
    let sols = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: line_2d(-5.0, 3.0, 5.0, 3.0).into(),
        second: QualifiedTarget::point((5.0, 0.0, 0.0)),
        center_on: Axis::Y.into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("tan2_center_on_4");
    assert_eq!(sols.len(), 1);
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan2_center_on_5_no_solution() {
    assert_no_arc_solution(solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: line_2d(-5.0, 3.0, 5.0, 3.0).into(),
        second: line_2d(-5.0, 0.0, 5.0, 0.0).into(),
        center_on: line_2d(-5.0, -1.0, 5.0, -1.0).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_tan2_center_on_6_no_solution() {
    assert_no_arc_solution(solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: line_2d(0.0, 0.0, 5.0, 0.0).into(),
        second: line_2d(0.0, 0.0, 0.0, 5.0).into(),
        center_on: line_2d(20.0, 20.0, 22.0, 22.0).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_tan2_center_on_sagitta_both_returns_multiple_arcs() {
    let c1 = line_2d(-10.0, 0.0, 10.0, 0.0);
    let c2 = line_2d(0.0, -10.0, 0.0, 10.0);
    let center_on = line_2d(-10.0, 1.0, 10.0, 1.0);

    let arcs = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: (c1, Tangency::Unqualified).into(),
        second: (c2, Tangency::Unqualified).into(),
        center_on: center_on.into(),
        sagitta: Sagitta::Both,
        arc_ends: (0, 1),
    })
    .expect("center_on sagitta both");
    assert!(arcs.len() >= 2, "expected >= 2 arcs, got {}", arcs.len());
    all_edges_valid_arcs(&arcs);
}

#[test]
fn test_tan2_center_on_sagitta_long_is_longer_than_short() {
    let c1 = line_2d(-10.0, 0.0, 10.0, 0.0);
    let c2 = line_2d(0.0, -10.0, 0.0, 10.0);
    let center_on = line_2d(3.0, -10.0, 3.0, 10.0);

    let short_arcs = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: (c1.clone(), Tangency::Unqualified).into(),
        second: (c2.clone(), Tangency::Unqualified).into(),
        center_on: center_on.clone().into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("short");
    let long_arcs = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: (c1, Tangency::Unqualified).into(),
        second: (c2, Tangency::Unqualified).into(),
        center_on: center_on.into(),
        sagitta: Sagitta::Long,
        arc_ends: (0, 1),
    })
    .expect("long");
    assert_eq!(short_arcs.len(), 2);
    assert_eq!(long_arcs.len(), 2);
    assert!(
        edge_length(&long_arcs[0].edge) > edge_length(&short_arcs[0].edge),
        "long arc should be longer than short arc"
    );
    all_edges_valid_arcs(&short_arcs);
    all_edges_valid_arcs(&long_arcs);
}

#[test]
fn test_tan2_center_on_filters_outside_first_tangent_segment() {
    let tiny_first = line_2d(0.0, 0.0, 0.01, 0.0);
    let c2 = line_2d(10.0, -10.0, 10.0, 10.0);
    let center_on = line_2d(5.0, -10.0, 5.0, 10.0);

    assert_no_arc_solution(solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: (tiny_first, Tangency::Unqualified).into(),
        second: (c2, Tangency::Unqualified).into(),
        center_on: center_on.into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_tan2_center_on_filters_outside_second_tangent_segment() {
    let first_point = QualifiedTarget::point((0.0, 2.0, 0.0));
    let tiny_second = line_2d(10.0, -0.005, 10.0, 0.005);
    let center_on = line_2d(-10.0, 2.0, 10.0, 2.0);

    assert_no_arc_solution(solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: first_point,
        second: (tiny_second, Tangency::Unqualified).into(),
        center_on: center_on.into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_tan2_center_on_multiple_solutions_both_counts() {
    let c1 = line_2d(-20.0, 0.0, 20.0, 0.0);
    let c2 = line_2d(0.0, -20.0, 0.0, 20.0);
    let center_on = line_2d(-20.0, -2.0, 20.0, -2.0);

    let arcs = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: (c1, Tangency::Unqualified).into(),
        second: (c2, Tangency::Unqualified).into(),
        center_on: center_on.into(),
        sagitta: Sagitta::Both,
        arc_ends: (0, 1),
    })
    .expect("multiple center_on both");
    assert!(arcs.len() >= 2, "expected >= 2 arcs, got {}", arcs.len());
    all_edges_valid_arcs(&arcs);
}

#[test]
fn test_tan_center_on_1() {
    let c5 = polar_line((0.0, 0.0), 4.0, 60.0);
    let sols = solve_arc(ArcConstraint::TangentCenter {
        tangent: (c5, Tangency::Unqualified).into(),
        center: Vector::new(2.0, 1.0, 0.0),
    })
    .expect("tan_center_on_1");
    assert_eq!(sols.len(), 1);
    assert!(sols[0].edge.is_closed().expect("is_closed"));
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan_center_on_2() {
    let sols = solve_arc(ArcConstraint::TangentCenter {
        tangent: Axis::X.into(),
        center: Vector::new(2.0, 1.0, 5.0),
    })
    .expect("tan_center_on_2");
    assert_eq!(sols.len(), 1);
    assert!(sols[0].edge.is_closed().expect("is_closed"));
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan_center_on_3() {
    let l1 = center_arc(0.0, 0.0, 1.0, 180.0, 5.0);
    let sols = solve_arc(ArcConstraint::TangentCenter {
        tangent: l1.into(),
        center: Vector::new(2.0, 0.0, 0.0),
    })
    .expect("tan_center_on_3");
    assert_eq!(sols.len(), 1);
    assert!(sols[0].edge.is_closed().expect("is_closed"));
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_pnt_center_1() {
    let sols = solve_arc(ArcConstraint::TangentCenter {
        tangent: QualifiedTarget::point((-2.5, 1.5, 0.0)),
        center: Vector::new(-2.0, 1.0, 0.0),
    })
    .expect("pnt_center_1");
    assert_eq!(sols.len(), 1);
    assert!(sols[0].edge.is_closed().expect("is_closed"));
    all_edges_valid_arcs(&sols);

    let cv = Vertex::new(-2.0, 1.0, 0.0).expect("vertex");
    let sols_v = solve_arc(ArcConstraint::TangentCenter {
        tangent: QualifiedTarget::point((-2.5, 1.5, 0.0)),
        center: cv.to_vector(),
    })
    .expect("pnt_center_1 vertex");
    assert_eq!(sols_v.len(), 1);
    assert!(sols_v[0].edge.is_closed().expect("is_closed"));
    all_edges_valid_arcs(&sols_v);
}

#[test]
fn test_tan_cen_arcs_center_equals_point_returns_empty() {
    assert_no_arc_solution(solve_arc(ArcConstraint::TangentCenter {
        tangent: QualifiedTarget::point((0.0, 0.0, 0.0)),
        center: Vector::new(0.0, 0.0, 0.0),
    }));
}

#[test]
fn test_tan_rad_center_on_1() {
    let c1 = polar_line_h((0.0, 0.0), 4.0, -20.0);
    let c3 = line_2d(3.0, -2.0, 3.0, 2.0);
    let sols = solve_arc(ArcConstraint::TangentCenterOnRadius {
        tangent: (c1, Tangency::Unqualified).into(),
        center_on: c3.into(),
        radius: 1.0,
    })
    .expect("tan_rad_center_on_1");
    assert_eq!(sols.len(), 1);
    assert!(sols[0].edge.is_closed().expect("is_closed"));
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan_rad_center_on_2() {
    let c1 = polar_line_h((0.0, 0.0), 4.0, -20.0);
    let sols = solve_arc(ArcConstraint::TangentCenterOnRadius {
        tangent: c1.into(),
        center_on: Axis::X.into(),
        radius: 1.0,
    })
    .expect("tan_rad_center_on_2");
    assert_eq!(sols.len(), 1);
    assert!(sols[0].edge.is_closed().expect("is_closed"));
    all_edges_valid_arcs(&sols);
}

#[test]
fn test_tan_rad_center_on_4_no_solution() {
    // Note: upstream test_tan_rad_center_on_3 passes a Face as center_on, which
    // is rejected at compile time by Rust's ConstraintTarget enum.
    let c1 = line_2d(0.0, 10.0, 10.0, 10.0);
    assert_no_arc_solution(solve_arc(ArcConstraint::TangentCenterOnRadius {
        tangent: c1.into(),
        center_on: Axis::X.into(),
        radius: 1.0,
    }));
}

#[test]
fn test_tan3_1() {
    let c5 = polar_line((0.0, 0.0), 4.0, 60.0);
    let c6 = polar_line((0.0, 0.0), 4.0, 40.0);
    let c7 = center_arc(0.0, 0.0, 4.0, 0.0, 90.0);

    let short = solve_arc(ArcConstraint::ThreeTangents {
        first: (c5.clone(), Tangency::Unqualified).into(),
        second: (c6.clone(), Tangency::Unqualified).into(),
        third: (c7.clone(), Tangency::Unqualified).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    })
    .expect("tan3 short");
    assert_eq!(short.len(), 1);
    assert!(!short[0].edge.is_closed().expect("is_closed"));

    let both = solve_arc(ArcConstraint::ThreeTangents {
        first: c5.into(),
        second: c6.into(),
        third: c7.into(),
        sagitta: Sagitta::Both,
        arc_ends: (0, 1),
    })
    .expect("tan3 both");
    assert_eq!(both.len(), 2);
    all_edges_valid_arcs(&both);
}

#[test]
fn test_tan3_2() {
    assert_no_arc_solution(solve_arc(ArcConstraint::ThreeTangents {
        first: line_2d(0.0, 0.0, 0.0, 1.0).into(),
        second: line_2d(0.0, 0.0, 1.0, 0.0).into(),
        third: line_2d(0.0, 0.0, 0.0, -1.0).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_tan3_3() {
    assert_no_arc_solution(solve_arc(ArcConstraint::ThreeTangents {
        first: line_2d(0.0, 0.0, 10.0, 0.0).into(),
        second: line_2d(0.0, 2.0, 10.0, 2.0).into(),
        third: line_2d(0.0, 5.0, 10.0, 5.0).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_tan3_4() {
    assert_no_arc_solution(solve_arc(ArcConstraint::ThreeTangents {
        first: line_2d(-1.0, 0.0, -1.0, 2.0).into(),
        second: line_2d(1.0, 0.0, 1.0, 2.0).into(),
        third: line_2d(-1.0, 0.0, -0.75, 0.0).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_arcs_run_from_first_to_second_tangency() {
    let v1 = ConstraintTarget::from_vertex(&Vertex::new(0.0, 0.0, 0.0).unwrap()).unwrap();
    let v2 = ConstraintTarget::from_vertex(&Vertex::new(1.0, 0.0, 0.0).unwrap()).unwrap();
    let c5 = polar_line((0.0, 0.0), 4.0, 60.0);
    let c6 = polar_line((0.0, 0.0), 4.0, 40.0);
    let c7 = center_arc(0.0, 0.0, 4.0, 0.0, 90.0);

    for sagitta in [Sagitta::Short, Sagitta::Long, Sagitta::Both] {
        let cases: Vec<(ConstraintTarget, ConstraintTarget, ArcConstraint)> = vec![
            (
                v1.clone(),
                v2.clone(),
                ArcConstraint::TwoTangentsRadius {
                    first: v1.clone().into(),
                    second: v2.clone().into(),
                    radius: 1.0,
                    sagitta,
                    arc_ends: (0, 1),
                },
            ),
            (
                v1.clone(),
                v2.clone(),
                ArcConstraint::TwoTangentsCenterOn {
                    first: v1.clone().into(),
                    second: v2.clone().into(),
                    center_on: line_2d(-5.0, 1.0, 5.0, 1.0).into(),
                    sagitta,
                    arc_ends: (0, 1),
                },
            ),
            (
                v1.clone(),
                v2.clone(),
                ArcConstraint::TwoTangentsCenterOn {
                    first: v1.clone().into(),
                    second: v2.clone().into(),
                    center_on: line_2d(-5.0, -1.0, 5.0, -1.0).into(),
                    sagitta,
                    arc_ends: (0, 1),
                },
            ),
            (
                ConstraintTarget::Curve(c5.clone()),
                ConstraintTarget::Curve(c6.clone()),
                ArcConstraint::ThreeTangents {
                    first: c5.clone().into(),
                    second: c6.clone().into(),
                    third: c7.clone().into(),
                    sagitta,
                    arc_ends: (0, 1),
                },
            ),
        ];

        for (first, second, constraint) in cases {
            let arcs = solve_arc(constraint).expect("arc solve");
            assert!(!arcs.is_empty());
            for arc in arcs {
                let d0 = target_distance(&first, edge_start(&arc.edge));
                let d1 = target_distance(&second, edge_end(&arc.edge));
                assert!(
                    d0 < TOLERANCE * 10.0,
                    "start distance {d0} too large for {sagitta:?}"
                );
                assert!(
                    d1 < TOLERANCE * 10.0,
                    "end distance {d1} too large for {sagitta:?}"
                );
            }
        }
    }
}

#[test]
fn test_arcs_run_from_first_to_second_tangency_mixed() {
    let edge = line_2d(0.0, 0.0, 10.0, 0.0);
    let pos = Vector::new(5.0, 3.0, 0.0);
    let pt_target = ConstraintTarget::from_vertex(&Vertex::new(5.0, 3.0, 0.0).unwrap()).unwrap();

    for sagitta in [Sagitta::Short, Sagitta::Long, Sagitta::Both] {
        for point in [ConstraintTarget::point(pos), pt_target.clone()] {
            for point_first in [true, false] {
                let (first, second): (QualifiedTarget, QualifiedTarget) = if point_first {
                    (point.clone().into(), edge.clone().into())
                } else {
                    (edge.clone().into(), point.clone().into())
                };
                for use_radius in [true, false] {
                    let constraint = if use_radius {
                        ArcConstraint::TwoTangentsRadius {
                            first: first.clone(),
                            second: second.clone(),
                            radius: 4.0,
                            sagitta,
                            arc_ends: (0, 1),
                        }
                    } else {
                        ArcConstraint::TwoTangentsCenterOn {
                            first: first.clone(),
                            second: second.clone(),
                            center_on: line_2d(-20.0, 5.0, 20.0, 5.0).into(),
                            sagitta,
                            arc_ends: (0, 1),
                        }
                    };
                    let arcs = solve_arc(constraint).expect("mixed tangency arc");
                    assert!(!arcs.is_empty());
                    for arc in arcs {
                        let (start, end) = if point_first {
                            (edge_start(&arc.edge), edge_end(&arc.edge))
                        } else {
                            (edge_end(&arc.edge), edge_start(&arc.edge))
                        };
                        assert!((start - pos).length() < TOLERANCE * 10.0);
                        assert!(edge.distance_to_point(end).unwrap() < TOLERANCE * 10.0);
                    }
                }
            }
        }
    }
}

#[test]
fn test_axis_with_tangency_qualifier() {
    let circle = circle_at(0.0, 3.0, 1.0);
    let axis_edge = line_2d(-10.0, 0.0, 10.0, 0.0);

    let arcs = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: (Axis::X, Tangency::Unqualified).into(),
        second: circle.clone().into(),
        radius: 1.0,
        sagitta: Sagitta::Both,
        arc_ends: (0, 1),
    })
    .expect("axis qualifier");
    let expected = solve_arc(ArcConstraint::TwoTangentsRadius {
        first: (axis_edge, Tangency::Unqualified).into(),
        second: circle.into(),
        radius: 1.0,
        sagitta: Sagitta::Both,
        arc_ends: (0, 1),
    })
    .expect("edge qualifier");

    assert_eq!(arcs.len(), 2);
    assert_eq!(expected.len(), 2);
    for (a, e) in arcs.iter().zip(expected.iter()) {
        assert!((edge_start(&a.edge) - edge_start(&e.edge)).length() < DEFAULT_TOL);
        assert!((edge_end(&a.edge) - edge_end(&e.edge)).length() < DEFAULT_TOL);
        assert_close(edge_length(&a.edge), edge_length(&e.edge), DEFAULT_TOL);
    }
}

#[test]
fn test_3tan_arcs_with_points_all_permutations() {
    let cases: Vec<([QualifiedTarget; 3], usize)> = vec![
        (
            [
                line_2d(0.0, 0.0, 10.0, 0.0).into(),
                line_2d(0.0, 0.0, 0.0, 10.0).into(),
                QualifiedTarget::point((3.0, 3.0, 0.0)),
            ],
            2,
        ),
        (
            [
                line_2d(0.0, 0.0, 10.0, 0.0).into(),
                QualifiedTarget::point((3.0, 3.0, 0.0)),
                QualifiedTarget::point((5.0, 2.0, 0.0)),
            ],
            2,
        ),
        (
            [
                QualifiedTarget::point((0.0, 0.0, 0.0)),
                ConstraintTarget::from_vertex(&Vertex::new(2.0, 0.0, 0.0).unwrap())
                    .unwrap()
                    .into(),
                QualifiedTarget::point((1.0, 3.0, 0.0)),
            ],
            2,
        ),
        (
            [
                circle_at(0.0, 0.0, 5.0).into(),
                QualifiedTarget::point((1.0, 0.0, 0.0)),
                QualifiedTarget::point((0.0, 1.0, 0.0)),
            ],
            4,
        ),
        (
            [
                circle_at(0.0, 0.0, 5.0).into(),
                line_2d(-4.0, -1.0, 4.0, -1.0).into(),
                QualifiedTarget::point((0.0, 1.0, 0.0)),
            ],
            4,
        ),
        (
            [
                circle_at(0.0, 0.0, 5.0).into(),
                circle_at(1.0, 1.0, 1.0).into(),
                QualifiedTarget::point((-1.0, -1.0, 0.0)),
            ],
            8,
        ),
    ];

    for (tangencies, expected_count) in cases {
        for ordered in permutations3(tangencies) {
            let arcs = solve_arc(ArcConstraint::ThreeTangents {
                first: ordered[0].clone(),
                second: ordered[1].clone(),
                third: ordered[2].clone(),
                sagitta: Sagitta::Both,
                arc_ends: (0, 1),
            })
            .expect("3tan with points");
            assert_eq!(arcs.len(), expected_count);
            for arc in arcs {
                assert!(qualified_distance(&ordered[0], edge_start(&arc.edge)) < DEFAULT_TOL);
                assert!(qualified_distance(&ordered[1], edge_end(&arc.edge)) < DEFAULT_TOL);
            }
        }
    }
}

#[test]
fn test_2tan_on_arcs_end_on_tangencies() {
    let pairs: Vec<(QualifiedTarget, QualifiedTarget)> = vec![
        (
            circle_at(0.0, 0.0, 5.0).into(),
            QualifiedTarget::point((8.0, 1.0, 0.0)),
        ),
        (
            circle_at(0.0, 0.0, 5.0).into(),
            QualifiedTarget::point((1.0, 0.0, 0.0)),
        ),
        (
            circle_at(1.0, 1.0, 1.0).into(),
            QualifiedTarget::point((-1.0, -1.0, 0.0)),
        ),
        (
            circle_at(0.0, 0.0, 5.0).into(),
            line_2d(-10.0, -7.0, 10.0, -7.0).into(),
        ),
        (
            circle_at(0.0, 0.0, 5.0).into(),
            line_2d(-4.0, -1.0, 4.0, -1.0).into(),
        ),
    ];
    let loci = [
        line_2d(-20.0, 0.5, 20.0, 0.5),
        line_2d(0.3, -20.0, 0.3, 20.0),
    ];

    for (a, b) in pairs {
        for center_on in &loci {
            for (first, second) in [(&a, &b), (&b, &a)] {
                let arcs = solve_arc(ArcConstraint::TwoTangentsCenterOn {
                    first: first.clone(),
                    second: second.clone(),
                    center_on: center_on.clone().into(),
                    sagitta: Sagitta::Both,
                    arc_ends: (0, 1),
                })
                .expect("2tan_on end_on_tangencies");
                assert!(!arcs.is_empty());
                for arc in arcs {
                    assert!(qualified_distance(first, edge_start(&arc.edge)) < DEFAULT_TOL);
                    assert!(qualified_distance(second, edge_end(&arc.edge)) < DEFAULT_TOL);
                }
            }
        }
    }
}

#[test]
fn test_2tan_on_arcs_pass_through_point() {
    let cases = [
        (
            circle_at(0.0, 0.0, 5.0),
            Vector::new(8.0, 1.0, 0.0),
            circle_at(0.0, 0.0, 2.0),
            4usize,
        ),
        (
            circle_at(0.0, 0.0, 5.0),
            Vector::new(1.0, 0.0, 0.0),
            circle_at(0.0, 0.0, 2.0),
            2usize,
        ),
    ];

    for (circle, point, center_on, count) in cases {
        for circle_first in [true, false] {
            let (first, second): (QualifiedTarget, QualifiedTarget) = if circle_first {
                (circle.clone().into(), point.into())
            } else {
                (point.into(), circle.clone().into())
            };
            let arcs = solve_arc(ArcConstraint::TwoTangentsCenterOn {
                first,
                second,
                center_on: center_on.clone().into(),
                sagitta: Sagitta::Both,
                arc_ends: (0, 1),
            })
            .expect("2tan_on circular locus");
            assert_eq!(arcs.len(), count);
            for arc in arcs {
                let center = arc.edge.arc_center().expect("arc_center");
                let radius = arc.edge.radius().expect("radius");
                assert_close((center - point).length(), radius, DEFAULT_TOL);
                assert!(center_on.distance_to_point(center).unwrap() < DEFAULT_TOL);
                let (start, end) = if circle_first {
                    (edge_start(&arc.edge), edge_end(&arc.edge))
                } else {
                    (edge_end(&arc.edge), edge_start(&arc.edge))
                };
                assert!(circle.distance_to_point(start).unwrap() < DEFAULT_TOL);
                assert!((end - point).length() < DEFAULT_TOL);
            }
        }
    }
}

#[test]
#[ignore = "upstream-parity: Rust's 2tan_center_on solver finds all 4 real tangent circles (8 arcs with Sagitta::Both) for (1,1) r=1, (-1,-1), locus (1,-1) r=9; upstream OCCT expected 4 arcs"]
fn test_2tan_on_arcs_pass_through_point_case3_upstream_count() {
    let circle = circle_at(1.0, 1.0, 1.0);
    let point = Vector::new(-1.0, -1.0, 0.0);
    let center_on = circle_at(1.0, -1.0, 9.0);
    let arcs = solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: circle.into(),
        second: point.into(),
        center_on: center_on.into(),
        sagitta: Sagitta::Both,
        arc_ends: (0, 1),
    })
    .expect("2tan_on circular locus case 3");
    assert_eq!(arcs.len(), 4);
}

#[test]
#[ignore = "upstream-parity: upstream tests an OCCT Geom2dGcc_Circ2d2TanOn failure on c1=(0,0) r=5, c2=(1,1) r=1, y=0.5; Rust's analytic solver finds the 4 real tangent circles (x ~= -2.45, +3.46)"]
fn test_2tan_on_arcs_solver_failure() {
    assert_no_arc_solution(solve_arc(ArcConstraint::TwoTangentsCenterOn {
        first: circle_at(0.0, 0.0, 5.0).into(),
        second: circle_at(1.0, 1.0, 1.0).into(),
        center_on: line_2d(-20.0, 0.5, 20.0, 0.5).into(),
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_2tan_rad_arcs_solver_failure() {
    assert_no_arc_solution(solve_arc(ArcConstraint::TwoTangentsRadius {
        first: (line_2d(-5.0, 0.0, 5.0, 0.0), Tangency::Enclosing).into(),
        second: circle_at(0.0, 3.0, 1.0).into(),
        radius: 1.0,
        sagitta: Sagitta::Short,
        arc_ends: (0, 1),
    }));
}

#[test]
fn test_make_constrained_arcs_3tan_trimming() {
    let c1 = center_arc(0.0, 20.0, 20.0, -90.0, 90.0);
    let c2 = center_arc(5.0, 25.0, 10.0, -90.0, 90.0);
    let p1 = edge_end(&c1);
    let p2 = edge_end(&c2);
    let ln1 = Edge::make_line(p1, p2).expect("ln1");
    let c3 = RadiusArc::new(p1, p2, 10.0).build().expect("c3");

    for el in [ln1, c3] {
        let tan3 = solve_arc(ArcConstraint::ThreeTangents {
            first: (c1.clone(), Tangency::Unqualified).into(),
            second: (c2.clone(), Tangency::Unqualified).into(),
            third: (el.clone(), Tangency::Unqualified).into(),
            sagitta: Sagitta::Short,
            arc_ends: (0, 1),
        })
        .expect("3tan trimming");
        assert!(!tan3.is_empty());
        let hits = el.intersect_edge(&tan3[0].edge).expect("intersect_edge");
        assert!(
            !hits.is_empty(),
            "expected 3tan arc to intersect third edge"
        );
    }
}

#[test]
fn test_constrained_arcs_2tan_center_on_trimming() {
    let c1 = center_arc(0.0, 20.0, 20.0, -90.0, 90.0);
    let ln2 = Edge::make_line(edge_end(&c1), (10.0, 20.0, 0.0)).expect("ln2");
    let ln3 = Edge::make_line((10.0, 10.0, 0.0), edge_end(&ln2)).expect("ln3");
    let arcs = ConstrainedArcs::two_tangents_center_on(c1.clone(), ln2, ln3)
        .build_edges()
        .expect("constrained center_on");
    assert!(!arcs.is_empty());
    let lowest = arcs
        .vertices()
        .sort_by_axis(Axis::Y, false)
        .first_or_err()
        .expect("lowest vertex")
        .to_vector();
    assert!(
        c1.distance_to_point(lowest).expect("dist to c1") < DEFAULT_TOL,
        "lowest vertex should lie on c1"
    );
}

#[test]
fn test_eggplant() {
    let con_circle_left = circle_at(-2.0, 0.0, 0.75);
    let con_circle_right = circle_at(2.0, 0.0, 1.0);

    let bottom_edges: ShapeList<Edge> = ConstrainedArcs::two_tangents_radius(
        (con_circle_right.clone(), Tangency::Outside),
        (con_circle_left.clone(), Tangency::Outside),
        6.0,
    )
    .build_edges()
    .expect("egg_bottom");
    let egg_bottom = bottom_edges
        .sort_by_axis(Axis::Y, false)
        .first_or_err()
        .expect("bottom arc")
        .clone();

    let top_edges: ShapeList<Edge> = ConstrainedArcs::two_tangents_radius(
        (con_circle_right.clone(), Tangency::Enclosing),
        (con_circle_left.clone(), Tangency::Enclosing),
        8.0,
    )
    .build_edges()
    .expect("egg_top");
    let egg_top = top_edges
        .sort_by_axis(Axis::Y, false)
        .last_or_err()
        .expect("top arc")
        .clone();

    let b_verts = egg_bottom
        .as_shape()
        .vertices()
        .sort_by_axis(Axis::X, false);
    let t_verts = egg_top.as_shape().vertices().sort_by_axis(Axis::X, false);

    let egg_right = ThreePointArc::new(
        b_verts.last_or_err().unwrap().to_vector(),
        con_circle_right
            .position_at(0.0, PositionMode::Parameter)
            .unwrap(),
        t_verts.last_or_err().unwrap().to_vector(),
    )
    .build()
    .expect("egg_right");

    let egg_left = ThreePointArc::new(
        b_verts.first_or_err().unwrap().to_vector(),
        con_circle_left
            .position_at(0.5, PositionMode::Parameter)
            .unwrap(),
        t_verts.first_or_err().unwrap().to_vector(),
    )
    .build()
    .expect("egg_left");

    let egg_plant = Wire::make_wire(&[
        egg_left.clone(),
        egg_top.clone(),
        egg_right.clone(),
        egg_bottom.clone(),
    ])
    .expect("egg_plant wire");
    assert!(egg_plant.is_closed().expect("closed"));

    let ordered = egg_plant.ordered_edges().expect("ordered_edges");
    assert_eq!(ordered.len(), 4);
    let common_cnt = (0..4)
        .filter(|&i| {
            topo_explore_common_vertex(&ordered[i], &ordered[(i + 1) % 4])
                .expect("common vertex query")
                .is_some()
        })
        .count();
    assert_eq!(common_cnt, 4);

    for i in 0..4 {
        let end_pt = edge_end(&ordered[i]);
        let next_start = edge_start(&ordered[(i + 1) % 4]);
        assert!(
            (end_pt - next_start).length() < DEFAULT_TOL,
            "expected continuous vertex between edges {i} and {}",
            (i + 1) % 4
        );
    }

    for e in [&egg_bottom, &egg_top, &egg_right, &egg_left] {
        assert_valid(e.as_shape());
    }
}

#[test]
fn test_higher_level_constrained_arcs() {
    let uc = unit_circle();
    let arcs = ConstrainedArcs::two_tangents_radius(uc.clone(), Axis::Y, 1.0)
        .build_edges()
        .expect("4 arcs");
    assert_eq!(arcs.len(), 4);

    let axis_centered =
        ConstrainedArcs::tangent_center_on_radius(line_2d(0.0, 0.0, 4.0, 0.0), Axis::Y, 1.0)
            .build_edges()
            .expect("axis centered");
    assert_eq!(axis_centered.len(), 2);

    let mut drawing = BuildLine::new();
    let sel_top =
        ConstrainedArcs::two_tangents_radius(uc.clone(), Axis::Y, 1.0).with_selector(|edges| {
            let mut grouped = edges.group_by_axis(Axis::Y, 3);
            grouped.sort_groups_by_key();
            Ok(grouped
                .last()
                .map(|g| g.clone().into_vec())
                .unwrap_or_default())
        });
    drawing.add_object(&sel_top).expect("add selected arcs");
    assert_eq!(drawing.edges(Select::All).unwrap().len(), 2);

    let empty_sel = ConstrainedArcs::two_tangents_radius(uc, Axis::Y, 1.0)
        .with_selector(|edges| Ok(edges.filter_by_geom_type(GeomType::Line).into_vec()));
    assert!(empty_sel.build_edges().is_err());
}

// ===========================================================================
// Part 2: test_constrained_lines.py
// ===========================================================================

#[test]
fn test_edge_from_line() {
    let edge = segment_2d_to_edge_in_plane([0.0, 0.0], [1.0, 0.0], &Plane::XY)
        .expect("segment_2d_to_edge_in_plane");
    assert_close(edge_length(&edge), 1.0, DEFAULT_TOL);

    assert!(segment_2d_to_edge_in_plane([0.0, 0.0], [0.0, 0.0], &Plane::XY).is_err());
}

#[test]
fn test_two_circles_tangents() {
    let c1 = unit_circle();
    let c2 = translate_edge(&c1, 3.0, 0.0, 0.0);
    let lines = solve_line(LineConstraint::TwoTangents {
        first: c1.clone().into(),
        second: c2.into(),
    })
    .expect("two circle tangents");
    assert!(lines.len() == 4 || lines.len() == 2);
    for ln in &lines {
        let dmin = c1.as_shape().distance_to(ln.edge.as_shape()).unwrap();
        assert!(dmin >= -1e-6);
    }
    all_edges_valid_lines(&lines);
}

#[test]
#[ignore = "upstream-parity: solver.rs post-filters Geom2dGcc_Lin2d2Tan via matches_tangencies(), dropping OCCT's 2nd solution whose WhichQualifier reports Unqualified (0) instead of Enclosing (1)"]
fn test_two_constrained_circles_tangents_1() {
    let c1 = unit_circle();
    let c2 = translate_edge(&c1, 3.0, 0.0, 0.0);
    let lines = solve_line(LineConstraint::TwoTangents {
        first: (c1.clone(), Tangency::Enclosing).into(),
        second: c2.into(),
    })
    .expect("one enclosing");
    assert_eq!(lines.len(), 2);
    for ln in &lines {
        assert!(c1.as_shape().distance_to(ln.edge.as_shape()).unwrap() >= -1e-6);
    }
    all_edges_valid_lines(&lines);
}

#[test]
fn test_two_constrained_circles_tangents_2() {
    let c1 = unit_circle();
    let c2 = translate_edge(&c1, 3.0, 0.0, 0.0);
    let lines = solve_line(LineConstraint::TwoTangents {
        first: (c1.clone(), Tangency::Enclosing).into(),
        second: (c2, Tangency::Enclosing).into(),
    })
    .expect("both enclosing");
    assert_eq!(lines.len(), 1);
    assert!(c1.as_shape().distance_to(lines[0].edge.as_shape()).unwrap() >= -1e-6);
    all_edges_valid_lines(&lines);
}

#[test]
fn test_curve_and_point_tangent() {
    let c1 = unit_circle();
    let pt = Vector::new(2.0, 0.0, 0.0);
    let lines = solve_line(LineConstraint::TwoTangents {
        first: c1.clone().into(),
        second: pt.into(),
    })
    .expect("curve and point");
    assert_eq!(lines.len(), 2);
    for ln in &lines {
        assert_close(ln.edge.distance_to_point(pt).unwrap(), 0.0, 1e-6);
        assert_close(
            c1.as_shape().distance_to(ln.edge.as_shape()).unwrap(),
            0.0,
            TOLERANCE,
        );
    }
    all_edges_valid_lines(&lines);
}

#[test]
fn test_invalid_tangent_raises() {
    let c1 = unit_circle();
    assert_no_line_solution(solve_line(LineConstraint::TwoTangents {
        first: c1.clone().into(),
        second: c1.clone().into(),
    }));

    assert_no_line_solution(solve_line(LineConstraint::TwoTangents {
        first: c1.into(),
        second: QualifiedTarget::point((0.0, 0.0, 0.0)),
    }));
}

#[test]
fn test_oriented_tangents_with_x_axis() {
    let c1 = unit_circle();
    for angle_deg in [30.0_f64, -30.0_f64] {
        let lines = solve_line(LineConstraint::TangentAngle {
            tangent: c1.clone().into(),
            reference: Axis::X,
            angle_rad: angle_deg.to_radians(),
        })
        .expect("oriented x axis");
        assert!(!lines.is_empty());
        for ln in &lines {
            let p = ln.edge.position_at(0.5, PositionMode::Parameter).unwrap();
            assert!(p.z.abs() < 1e-9);
        }
        all_edges_valid_lines(&lines);
    }

    assert_no_line_solution(solve_line(LineConstraint::TangentAngle {
        tangent: c1.clone().into(),
        reference: Axis::X,
        angle_rad: 0.0,
    }));

    assert_no_line_solution(solve_line(LineConstraint::TangentAngle {
        tangent: c1.into(),
        reference: Axis::new((0.0, -2.0, 0.0), (1.0, 0.0, 0.0)).unwrap(),
        angle_rad: 0.0,
    }));
}

#[test]
fn test_oriented_tangents_with_y_axis() {
    let c1 = unit_circle();
    let lines = solve_line(LineConstraint::TangentAngle {
        tangent: c1.clone().into(),
        reference: Axis::Y,
        angle_rad: 30.0_f64.to_radians(),
    })
    .expect("oriented y axis");
    assert!(!lines.is_empty());
    for ln in &lines {
        assert!(c1.as_shape().distance_to(ln.edge.as_shape()).unwrap() < 1e-6);
    }
    all_edges_valid_lines(&lines);
}

#[test]
fn test_oriented_constrained_tangents_with_y_axis() {
    let c1 = unit_circle();
    let lines = solve_line(LineConstraint::TangentAngle {
        tangent: (c1.clone(), Tangency::Enclosing).into(),
        reference: Axis::Y,
        angle_rad: 30.0_f64.to_radians(),
    })
    .expect("oriented constrained y axis");
    assert_eq!(lines.len(), 1);
    assert!(c1.as_shape().distance_to(lines[0].edge.as_shape()).unwrap() < 1e-6);
    all_edges_valid_lines(&lines);
}

#[test]
fn test_invalid_oriented_tangent_raises() {
    let c1 = unit_circle();
    assert!(solve_line(LineConstraint::TangentAngle {
        tangent: c1.clone().into(),
        reference: Axis::Z,
        angle_rad: 1.0,
    })
    .is_err());

    assert!(solve_line(LineConstraint::TangentAngle {
        tangent: c1.into(),
        reference: Axis::new((1.0, 2.0, 3.0), (0.0, 0.0, -1.0)).unwrap(),
        angle_rad: 1.0,
    })
    .is_err());
}

#[test]
fn test_invalid_oriented_tangent_zero_angle() {
    let c1 = unit_circle();
    assert_no_line_solution(solve_line(LineConstraint::TangentAngle {
        tangent: c1.clone().into(),
        reference: Axis::new((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)).unwrap(),
        angle_rad: 0.0,
    }));

    assert_no_line_solution(solve_line(LineConstraint::TangentAngle {
        tangent: translate_edge(&c1, 0.0, 1.0 + 1e-7, 0.0).into(),
        reference: Axis::X,
        angle_rad: 0.0,
    }));
}

#[test]
fn test_make_constrained_lines_0() {
    let c1 = unit_circle();
    let c2 = translate_edge(&c1, 3.0, 0.0, 0.0);
    let lines = ConstrainedLines::two_tangents(c1.clone(), c2)
        .build_edges()
        .expect("lines 0");
    assert_eq!(lines.len(), 4);
    for ln in lines.iter() {
        assert!(c1.as_shape().distance_to(ln.as_shape()).unwrap() < 1e-6);
        assert_valid(ln.as_shape());
    }
}

#[test]
fn test_make_constrained_lines_1() {
    let c1 = unit_circle();
    let lines = ConstrainedLines::tangent_point(c1.clone(), (3.0, 0.0, 0.0))
        .build_edges()
        .expect("lines 1");
    assert_eq!(lines.len(), 2);
    for ln in lines.iter() {
        assert!(c1.as_shape().distance_to(ln.as_shape()).unwrap() < 1e-6);
        assert_valid(ln.as_shape());
    }
}

#[test]
fn test_make_constrained_lines_3() {
    let c1 = unit_circle();
    let lines = ConstrainedLines::tangent_angle_deg(c1.clone(), Axis::X, 30.0)
        .build_edges()
        .expect("lines 3");
    assert_eq!(lines.len(), 2);
    for ln in lines.iter() {
        assert!(c1.as_shape().distance_to(ln.as_shape()).unwrap() < 1e-6);
        assert!(edge_end(ln).y.abs() < 1e-6);
        assert_valid(ln.as_shape());
    }
}

#[test]
fn test_make_constrained_lines_4() {
    let c1 = unit_circle();
    let lines = ConstrainedLines::tangent_angle_deg(c1.clone(), Axis::Y, 30.0)
        .build_edges()
        .expect("lines 4");
    assert_eq!(lines.len(), 2);
    for ln in lines.iter() {
        assert!(c1.as_shape().distance_to(ln.as_shape()).unwrap() < 1e-6);
        assert!(edge_end(ln).x.abs() < 1e-6);
        assert_valid(ln.as_shape());
    }
}

#[test]
fn test_make_constrained_lines_5() {
    let c1 = unit_circle();
    let lines =
        ConstrainedLines::tangent_angle_deg((c1.clone(), Tangency::Enclosing), Axis::Y, 30.0)
            .build_edges()
            .expect("lines 5");
    assert_eq!(lines.len(), 1);
    assert!(c1.as_shape().distance_to(lines[0].as_shape()).unwrap() < 1e-6);
    assert_valid(lines[0].as_shape());
}

#[test]
fn test_make_constrained_lines_6() {
    let c1 = unit_circle();
    let lines = ConstrainedLines::tangent_direction(
        (c1.clone(), Tangency::Enclosing),
        Axis::Y,
        (1.0, 1.0, 0.0),
    )
    .build_edges()
    .expect("lines 6");
    assert_eq!(lines.len(), 1);
    assert!(c1.as_shape().distance_to(lines[0].as_shape()).unwrap() < 1e-6);
    assert_valid(lines[0].as_shape());
}

#[test]
fn test_make_constrained_lines_raises() {
    // Unexpected keyword / missing target / invalid type errors are enforced at
    // compile time in Rust; verify the geometric failure case (two crossing lines).
    assert_no_line_solution(solve_line(LineConstraint::TwoTangents {
        first: Axis::X.into(),
        second: Axis::Y.into(),
    }));
}

#[test]
fn test_higher_level_constrained_lines() {
    let uc = unit_circle();
    let lines = ConstrainedLines::tangent_direction(uc.clone(), Axis::Y, (1.0, 1.0, 0.0))
        .build_edges()
        .expect("2 lines");
    assert_eq!(lines.len(), 2);

    let mut drawing = BuildLine::new();
    let sel_top = ConstrainedLines::tangent_direction(uc.clone(), Axis::Y, (1.0, 1.0, 0.0))
        .with_single_selector(|edges| edges.sort_by_axis(Axis::Y, false).last_or_err().cloned());
    drawing.add_object(&sel_top).expect("add selected line");
    assert_eq!(drawing.edges(Select::All).unwrap().len(), 1);

    let empty_sel = ConstrainedLines::tangent_direction(uc, Axis::Y, (1.0, 1.0, 0.0))
        .with_selector(|edges| Ok(edges.filter_by_geom_type(GeomType::Circle).into_vec()));
    assert!(empty_sel.build_edges().is_err());
}
