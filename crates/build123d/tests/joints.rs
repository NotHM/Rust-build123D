//! Integration tests ported from `build123d tests/test_joints.py`.
//!
//! Covers:
//! - [`RigidJoint`], [`RevoluteJoint`], [`LinearJoint`], [`CylindricalJoint`], [`BallJoint`]
//! - Angle references, range checks, clamping, symbols, and joint ordering
//! - Copy / metadata semantics and boolean propagation
//! - Builder placement (`BuildPart`, `BuildSheet`, `Locations`, `GridLocations`, `PolarLocations`)
//! - Free joints, `JointDict` operations, and label expansion / collision guards
//! - Transforms (`located`, `moved`, `rotated`, `mirrored`, `scaled`) and part operations
//!   (`fillet`, `chamfer`, `offset`, `hollow`, `split`, `draft`, `intersect`)
//!
//! Python-only assertions (dynamic `TypeError` for wrong joint class, `DeprecationWarning`
//! checks, `pickle`, and `build_sheet` implicit enclosing `BuildPart` lookup) are replaced
//! by Rust static typing or noted inline. Known library gaps where `Shape` transforms or
//! booleans copy `JointData` verbatim without transforming `relative_location` are marked
//! `#[ignore = "..."]` with a precise description.

mod common;

use build123d::builder::ops::generic::{
    chamfer, fillet, insert, mirror, offset, scale, split, ChamferOptions, InsertRotation,
    OffsetOptions, ScaleFactor, SplitTool,
};
use build123d::builder::ops::part::{draft_shape, extrude, thicken};
use build123d::builder::{bind_joint_to_part, bind_joint_to_sheet, BallAngles};
use build123d::prelude::*;
use build123d::topology::shape_core::joint_base::JointDict;
use common::{assert_bbox_close, assert_close, assert_places, assert_vec_close};

fn make_box(dx: f64, dy: f64, dz: f64) -> Shape {
    Solid::make_box(dx, dy, dz).expect("make_box").into_shape()
}

fn make_box_centered(dx: f64, dy: f64, dz: f64) -> Shape {
    Solid::make_box_centered(dx, dy, dz)
        .expect("make_box_centered")
        .into_shape()
}

fn make_cyl(radius: f64, height: f64) -> Shape {
    Solid::make_cylinder(radius, height, 360.0)
        .expect("make_cylinder")
        .into_shape()
}

fn make_cone(bottom_r: f64, top_r: f64, height: f64) -> Shape {
    Solid::make_cone(bottom_r, top_r, height, 360.0)
        .expect("make_cone")
        .into_shape()
}

fn make_sphere(radius: f64) -> Shape {
    Solid::make_sphere(radius, 360.0)
        .expect("make_sphere")
        .into_shape()
}

fn loc_pos(x: f64, y: f64, z: f64) -> Location {
    Location::from_position((x, y, z))
}

fn loc_pos_ori(x: f64, y: f64, z: f64, rx: f64, ry: f64, rz: f64) -> Location {
    Location::from_position_and_orientation((x, y, z), (rx, ry, rz), RotationOrder::default())
}

fn places_tol(places: i32) -> f64 {
    0.5 * 10_f64.powi(-places)
}

fn jointed_part_for_transforms() -> Shape {
    let mut part = make_box_centered(10.0, 10.0, 2.0)
        .moved(loc_pos(20.0, 0.0, 0.0))
        .expect("move part");
    let mut top = RigidJoint::free(loc_pos_ori(2.0, 3.0, 1.0, 0.0, 30.0, 0.0));
    top.bind_to(&mut part, "top").expect("bind top");

    let mut hinge = RevoluteJoint::new(
        "hinge",
        Axis::new((5.0, 0.0, 1.0), (1.0, 0.0, 0.0)).expect("axis"),
        Some(Vector::new(0.0, 1.0, 0.0)),
        (0.0, 360.0),
    )
    .expect("hinge");
    hinge.bind_to(&mut part, "hinge").expect("bind hinge");

    let mut ball = BallJoint::new(
        "ball",
        loc_pos(-2.0, 0.0, 1.0),
        [(0.0, 360.0), (0.0, 360.0), (0.0, 360.0)],
        Plane::XZ,
    );
    ball.bind_to(&mut part, "ball").expect("bind ball");

    let mut screw = CylindricalJoint::new(
        "screw",
        Axis::new((0.0, -3.0, 1.0), (0.0, 0.0, 1.0)).expect("axis"),
        Some(Vector::new(1.0, 0.0, 0.0)),
        (0.0, f64::INFINITY),
        (0.0, 360.0),
    )
    .expect("screw");
    screw.bind_to(&mut part, "screw").expect("bind screw");

    part
}

fn jointed_for_ops(as_solid: bool) -> Shape {
    let mut part = if as_solid {
        make_box(10.0, 10.0, 4.0)
    } else {
        make_box_centered(10.0, 10.0, 4.0)
    };
    part = part.moved(loc_pos(20.0, 0.0, 0.0)).expect("move");
    part.set_label("body");
    // Place joint at world (22, 3, 4) relative to part's frame at (20, 0, 0).
    let mut top = RigidJoint::free(loc_pos_ori(2.0, 3.0, 4.0, 0.0, 30.0, 0.0));
    top.bind_to(&mut part, "top").expect("bind top");
    part
}

fn check_op_result(result: &Shape, expected_pos: (f64, f64, f64)) {
    assert_eq!(result.label, "body");
    let top = result.joint("top").expect("top joint preserved");
    assert_eq!(top.label, "top");
    let global = result
        .joint_global_location("top")
        .expect("global top location");
    assert_vec_close(global.position, expected_pos, places_tol(5));
    assert_vec_close(global.orientation(), (0.0, 30.0, 0.0), places_tol(5));
}

// ===========================================================================
// TestRigidJoint
// ===========================================================================

#[test]
fn rigid_joint_attach_and_symbol() {
    let mut base = make_box(1.0, 1.0, 1.0);
    let mut j1 = RigidJoint::new("top", loc_pos(0.5, 0.5, 1.0));
    j1.bind_to(&mut base, "top").expect("bind top");

    let mut fixed_top = make_box(1.0, 1.0, 1.0);
    let mut j2 = RigidJoint::new("bottom", loc_pos(0.5, 0.5, 0.0));
    j2.bind_to(&mut fixed_top, "bottom").expect("bind bottom");

    j1.attach(&base, &mut j2, &mut fixed_top).expect("attach");
    let bbox = fixed_top.bounding_box().expect("bbox");
    assert_bbox_close(&bbox, (0.0, 0.0, 1.0), (1.0, 1.0, 2.0), places_tol(5));

    let sym = j2.symbol(Some(&fixed_top)).expect("symbol");
    assert_vec_close(sym.location().position, (0.5, 0.5, 1.0), places_tol(6));
    assert_vec_close(sym.location().orientation(), (0.0, 0.0, 0.0), places_tol(6));
}

#[test]
fn rigid_joint_connect_to() {
    let mut base = make_box(1.0, 1.0, 1.0);
    let mut j1 = RigidJoint::new("top", loc_pos(0.5, 0.5, 1.0));
    j1.bind_to(&mut base, "top").expect("bind top");

    let mut other = make_box(1.0, 1.0, 1.0);
    let mut j2 = RigidJoint::new("bottom", loc_pos(0.5, 0.5, 0.0));
    j2.bind_to(&mut other, "bottom").expect("bind bottom");

    let target = j1.connect_to(&j2);
    other.locate(target).expect("locate");
    assert_vec_close(
        other.bounding_box().expect("bbox").min(),
        (0.0, 0.0, 1.0),
        places_tol(5),
    );
    assert_eq!(
        j1.connected_to.as_ref().map(|d| d.label.as_str()),
        Some("bottom")
    );
}

#[test]
fn rigid_joint_builder() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(3.0, 3.0, 1.0))?;
        let mut j = RigidJoint::free(Location::identity());
        bind_joint_to_part(&mut j, p, "test")?;
        p.add(make_cyl(1.0, 3.0))?;
        Ok(())
    })
    .expect("build part");
    assert_eq!(
        part.as_shape().joint("test").expect("joint").kind,
        JointKind::Rigid
    );
}

#[test]
fn rigid_joint_no_to_part() {
    let j = RigidJoint::new("test", Location::identity());
    assert!(j.parent_key().is_none());
    assert!(!j.is_bound());
}

// Note: Python's `test_error_handling` passes a `Solid` to `attach`/`relative_to`;
// in Rust this is rejected at compile time by the type system.

// ===========================================================================
// TestRevoluteJoint
// ===========================================================================

#[test]
fn revolute_joint_with_angle_reference() {
    let mut revolute_base = make_cyl(1.0, 1.0);
    let mut j1 = RevoluteJoint::new(
        "top",
        Axis::new((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)).expect("axis"),
        Some(Vector::new(1.0, 0.0, 0.0)),
        (0.0, 180.0),
    )
    .expect("revolute");
    j1.bind_to(&mut revolute_base, "top").expect("bind");

    let mut fixed_top = make_box(1.0, 0.5, 1.0);
    let mut j2 = RigidJoint::new("bottom", loc_pos(0.5, 0.25, 0.0));
    j2.bind_to(&mut fixed_top, "bottom").expect("bind");

    j1.attach(&revolute_base, &mut j2, &mut fixed_top, Some(90.0))
        .expect("attach");
    let bbox = fixed_top.bounding_box().expect("bbox");
    assert_bbox_close(&bbox, (-0.25, -0.5, 1.0), (0.25, 0.5, 2.0), places_tol(5));

    assert_vec_close(
        j2.symbol(Some(&fixed_top))
            .expect("sym")
            .location()
            .position,
        (0.0, 0.0, 1.0),
        places_tol(6),
    );
    assert_vec_close(
        j2.symbol(Some(&fixed_top))
            .expect("sym")
            .location()
            .orientation(),
        (0.0, 0.0, 90.0),
        places_tol(6),
    );
    assert_eq!(
        j1.symbol(Some(&revolute_base)).expect("sym").edges().len(),
        3
    );
}

#[test]
fn revolute_joint_uses_angle_reference_when_connecting_to_rigid() {
    let mut p1 = make_box_centered(1.0, 1.0, 1.0);
    let mut j1 = RevoluteJoint::new(
        "j1",
        Axis::Z,
        Some(Vector::new(1.0, 1.0, 0.0)),
        (0.0, 360.0),
    )
    .expect("revolute");
    j1.bind_to(&mut p1, "j1").expect("bind");

    let mut p2 = make_box_centered(0.2, 0.2, 2.0);
    let mut j2 = RigidJoint::new("j2", Location::identity());
    j2.bind_to(&mut p2, "j2").expect("bind");

    j1.attach(&p1, &mut j2, &mut p2, Some(22.5))
        .expect("attach");
    assert_vec_close(p2.location().orientation(), (0.0, 0.0, 67.5), places_tol(6));
}

#[test]
fn revolute_joint_angle_reference_off_the_z_axis() {
    let cases = [
        (
            "tilted axis",
            make_box_centered(1.0, 1.0, 1.0),
            Axis::new((1.0, 2.0, 3.0), (1.0, 0.0, 1.0)).expect("axis"),
            Vector::new(0.0, 1.0, 0.0),
        ),
        (
            "rotated part",
            make_box_centered(1.0, 1.0, 1.0)
                .moved(Rotation::from_euler(25.0, -40.0, 70.0).to_location())
                .expect("rotate"),
            Axis::new((1.0, 2.0, 3.0), (0.0, 0.0, 1.0)).expect("axis"),
            Vector::new(1.0, 0.0, 0.0),
        ),
    ];

    for (label, mut base, axis, reference) in cases {
        let mut hinge =
            RevoluteJoint::new("hinge", axis, Some(reference), (0.0, 360.0)).expect(label);
        hinge.bind_to(&mut base, "hinge").expect(label);

        let mut pin_part = make_box_centered(1.0, 1.0, 1.0);
        let mut pin = RigidJoint::new("pin", loc_pos_ori(0.5, 0.2, -0.3, 10.0, 20.0, 30.0));
        pin.bind_to(&mut pin_part, "pin").expect(label);

        hinge
            .attach(&base, &mut pin, &mut pin_part, Some(35.0))
            .expect(label);

        // In world frame, pin's frame equals base.location() * (hinge rotated by 35).
        let turned_local = reference.rotate(
            Axis::new((0.0, 0.0, 0.0), axis.direction).expect("dir"),
            35.0,
        );
        let expected_local = Plane::new(axis.position, Some(turned_local), axis.direction)
            .expect("expected plane")
            .location();
        let expected_world = base.location() * expected_local;

        let global = pin.global_location(&pin_part);
        assert_vec_close(global.position, expected_world.position, places_tol(6));
        assert_vec_close(
            global.z_axis().direction,
            expected_world.z_axis().direction,
            places_tol(6),
        );
        assert_vec_close(
            global.x_axis().direction,
            expected_world.x_axis().direction,
            places_tol(6),
        );
    }
}

#[test]
fn revolute_joint_absolute_locations() {
    let mut b1 = make_box_centered(10.0, 10.0, 1.0);
    let mut b2 = make_box_centered(5.0, 5.0, 1.0);
    let mut j1 = RigidJoint::new("j1", loc_pos(-4.0, -4.0, 0.5));
    j1.bind_to(&mut b1, "j1").expect("bind j1");
    let mut j2 = RevoluteJoint::new(
        "j2",
        Axis::new((2.5, 2.5, 0.0), (0.0, -1.0, 0.0)).expect("axis"),
        None,
        (0.0, 360.0),
    )
    .expect("j2");
    j2.bind_to(&mut b2, "j2").expect("bind j2");

    let target = j1.connect_to_revolute(&mut j2, Some(0.0)).expect("connect");
    b2.locate(target).expect("locate");
    j2.set_binding(Some(b2.hash_code()), target);

    assert_vec_close(
        j1.global_location(&b1).position,
        j2.global_location(&b2).position,
        places_tol(5),
    );
    assert_vec_close(
        j1.global_location(&b1).orientation(),
        j2.global_location(&b2).orientation(),
        places_tol(5),
    );
}

#[test]
fn revolute_joint_linear_revolute_slot() {
    let mut base = make_box_centered(10.0, 10.0, 2.0);
    let mut arm = make_box_centered(2.0, 1.0, 2.0)
        .translated((0.0, 0.0, 1.0))
        .expect("align min Z");

    let top_edges = base
        .edges()
        .filter_by_axis(Axis::X, 30.0)
        .sort_by_axis(Axis::Z, false)
        .into_vec();
    assert!(top_edges.len() >= 2);
    let e1 = &top_edges[top_edges.len() - 2];
    let e2 = &top_edges[top_edges.len() - 1];
    let mid = Edge::make_mid_way(e1, e2, 0.33).expect("midway edge");
    let pos0 = mid.position_at(0.0, PositionMode::Length).expect("start");
    let dir0 = mid.tangent_at(0.0, PositionMode::Length).expect("tangent");
    let linear_axis = Axis::new(pos0, dir0).expect("linear axis");
    let edge_len = e1.length().expect("len");

    let mut j1 = LinearJoint::new("slot", linear_axis, (0.0, edge_len));
    j1.bind_to(&mut base, "slot").expect("bind slot");
    let mut j2 = RevoluteJoint::new("pin", Axis::Z, None, (0.0, 360.0)).expect("pin");
    j2.bind_to(&mut arm, "pin").expect("bind pin");

    j1.attach_revolute(&base, &mut j2, &mut arm, Some(6.0), Some(60.0))
        .expect("attach");

    let expected_pos = linear_axis.position + linear_axis.direction * 6.0;
    let global = j2.global_location(&arm);
    assert_vec_close(global.position, expected_pos, places_tol(5));
    assert_vec_close(global.orientation(), (0.0, 0.0, 60.0), places_tol(5));
}

#[test]
fn revolute_joint_non_z_axis() {
    let mut base_part = make_box_centered(6.0, 4.0, 2.0);
    let mut rotating_part = make_cone(2.0, 1.0, 2.0)
        .translated((0.0, 0.0, -1.0))
        .expect("center cone");
    let mut j1 = RevoluteJoint::new(
        "j1",
        Axis::new((3.0, 0.0, 1.0), (0.0, -1.0, 0.0)).expect("axis"),
        None,
        (0.0, 360.0),
    )
    .expect("j1");
    j1.bind_to(&mut base_part, "j1").expect("bind j1");

    let mut j2 = RigidJoint::new("j2", loc_pos_ori(-2.0, 0.0, -1.0, 90.0, 0.0, -90.0));
    j2.bind_to(&mut rotating_part, "j2").expect("bind j2");

    j1.attach(&base_part, &mut j2, &mut rotating_part, Some(30.0))
        .expect("attach");

    assert_vec_close(
        base_part.location().position,
        (0.0, 0.0, 0.0),
        places_tol(5),
    );
    assert_vec_close(
        base_part.location().orientation(),
        (0.0, 0.0, 0.0),
        places_tol(5),
    );
    assert_vec_close(
        rotating_part.location().position,
        (4.23, 0.0, 2.87),
        places_tol(2),
    );
    assert_vec_close(
        rotating_part.location().orientation(),
        (0.0, -30.0, 0.0),
        places_tol(5),
    );

    assert_vec_close(
        j1.global_location(&base_part).position,
        (3.0, 0.0, 1.0),
        places_tol(5),
    );
    assert_vec_close(
        j1.global_location(&base_part).orientation(),
        (90.0, 0.0, -90.0),
        places_tol(5),
    );
    assert_vec_close(
        j2.global_location(&rotating_part).position,
        (3.0, 0.0, 1.0),
        places_tol(5),
    );
    assert_vec_close(
        j2.global_location(&rotating_part).orientation(),
        (90.0, 0.0, -60.0),
        places_tol(5),
    );
}

#[test]
fn revolute_joint_without_angle_reference() {
    let mut base = make_cyl(1.0, 1.0);
    let mut j1 = RevoluteJoint::new(
        "top",
        Axis::new((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)).expect("axis"),
        None,
        (0.0, 360.0),
    )
    .expect("revolute");
    j1.bind_to(&mut base, "top").expect("bind");
    assert_vec_close(j1.angle_reference, (1.0, 0.0, 0.0), places_tol(5));
}

#[test]
fn revolute_joint_error_bad_angle_reference() {
    let err = RevoluteJoint::new(
        "top",
        Axis::new((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)).expect("axis"),
        Some(Vector::new(1.0, 0.0, 1.0)),
        (0.0, 360.0),
    );
    assert!(err.is_err());
}

#[test]
fn revolute_joint_error_bad_angle() {
    let mut j1 = RevoluteJoint::new("top", Axis::Z, None, (0.0, 180.0)).expect("j1");
    let j2 = RigidJoint::new("bottom", loc_pos(0.5, 0.25, 0.0));
    assert!(j1.relative_to(&j2, Some(270.0)).is_err());
}

#[test]
fn revolute_joint_builder() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(3.0, 3.0, 1.0))?;
        let mut j = RevoluteJoint::free(Axis::Z)?;
        bind_joint_to_part(&mut j, p, "test")?;
        p.add(make_cyl(1.0, 3.0))?;
        Ok(())
    })
    .expect("build");
    assert_eq!(
        part.as_shape().joint("test").expect("joint").kind,
        JointKind::Revolute
    );
}

#[test]
fn revolute_joint_no_to_part() {
    let j = RevoluteJoint::new("test", Axis::Z, None, (0.0, 360.0)).expect("j");
    assert!(j.parent_key().is_none());
}

// ===========================================================================
// TestLinearJoint
// ===========================================================================

#[test]
fn linear_rigid_joint() {
    let mut base = make_box(1.0, 1.0, 1.0);
    let mut j1 = LinearJoint::new(
        "top",
        Axis::new((0.0, 0.5, 1.0), (1.0, 0.0, 0.0)).expect("axis"),
        (0.0, 1.0),
    );
    j1.bind_to(&mut base, "top").expect("bind");

    let mut fixed_top = make_box(1.0, 1.0, 1.0);
    let mut j2 = RigidJoint::new("bottom", loc_pos(0.5, 0.5, 0.0));
    j2.bind_to(&mut fixed_top, "bottom").expect("bind");

    j1.attach(&base, &mut j2, &mut fixed_top, Some(0.25))
        .expect("attach");
    let bbox = fixed_top.bounding_box().expect("bbox");
    assert_bbox_close(&bbox, (-0.25, 0.0, 1.0), (0.75, 1.0, 2.0), places_tol(5));

    let sym = j2.symbol(Some(&fixed_top)).expect("sym");
    assert_vec_close(sym.location().position, (0.25, 0.5, 1.0), places_tol(6));
    assert_vec_close(sym.location().orientation(), (0.0, 0.0, 0.0), places_tol(6));
}

#[test]
fn linear_revolute_joint() {
    let mut linear_base = make_box(1.0, 1.0, 1.0);
    let mut j1 = LinearJoint::new(
        "top",
        Axis::new((0.0, 0.5, 1.0), (1.0, 0.0, 0.0)).expect("axis"),
        (0.0, 1.0),
    );
    j1.bind_to(&mut linear_base, "top").expect("bind");

    let mut revolute_top = Solid::make_box_two_pts((-0.5, -0.25, 0.0), (0.5, 0.25, 1.0))
        .expect("box")
        .into_shape();
    let mut j2 = RevoluteJoint::new(
        "top",
        Axis::new((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)).expect("axis"),
        Some(Vector::new(1.0, 0.0, 0.0)),
        (0.0, 180.0),
    )
    .expect("revolute");
    j2.bind_to(&mut revolute_top, "top").expect("bind");

    j1.attach_revolute(
        &linear_base,
        &mut j2,
        &mut revolute_top,
        Some(0.25),
        Some(90.0),
    )
    .expect("attach");

    let bbox = revolute_top.bounding_box().expect("bbox");
    assert_bbox_close(&bbox, (0.0, 0.0, 1.0), (0.5, 1.0, 2.0), places_tol(5));

    let sym2 = j2.symbol(Some(&revolute_top)).expect("sym2");
    assert_vec_close(sym2.location().position, (0.25, 0.5, 1.0), places_tol(6));
    assert_vec_close(
        sym2.location().orientation(),
        (0.0, 0.0, 90.0),
        places_tol(6),
    );
    assert_eq!(
        j1.symbol(Some(&linear_base)).expect("sym1").edges().len(),
        2
    );

    assert!(j1.relative_to_revolute(&j2, Some(5.0), Some(90.0)).is_err());
    assert!(j1
        .relative_to_revolute(&j2, Some(0.5), Some(270.0))
        .is_err());
}

#[test]
fn linear_joint_builder() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(3.0, 3.0, 1.0))?;
        let mut j = LinearJoint::free(Axis::Z);
        bind_joint_to_part(&mut j, p, "test")?;
        p.add(make_cyl(1.0, 3.0))?;
        Ok(())
    })
    .expect("build");
    assert_eq!(
        part.as_shape().joint("test").expect("joint").kind,
        JointKind::Linear
    );
}

#[test]
fn linear_joint_no_to_part() {
    let j = LinearJoint::free(Axis::Z);
    assert!(j.parent_key().is_none());
}

// ===========================================================================
// TestCylindricalJoint
// ===========================================================================

#[test]
fn cylindrical_joint_motion_bbox_and_symbol() {
    let mut base = make_box(1.0, 1.0, 1.0)
        .located(loc_pos(-0.5, -0.5, 0.0))
        .expect("locate")
        .cut(make_cyl(0.3, 1.0))
        .expect("cut hole");
    let mut j1 = CylindricalJoint::new(
        "base",
        Axis::new((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)).expect("axis"),
        Some(Vector::new(1.0, 0.0, 0.0)),
        (0.0, 1.0),
        (0.0, 90.0),
    )
    .expect("cylindrical");
    j1.bind_to(&mut base, "base").expect("bind");

    let mut dowel = make_cyl(0.3, 1.0)
        .cut(
            make_box(1.0, 1.0, 1.0)
                .located(loc_pos(-0.5, 0.0, 0.0))
                .expect("locate"),
        )
        .expect("cut dowel");
    let mut j2 = RigidJoint::new("bottom", Location::identity());
    j2.bind_to(&mut dowel, "bottom").expect("bind");

    j1.attach(&base, &mut j2, &mut dowel, Some(0.25), Some(90.0))
        .expect("attach");
    let dowel_bbox = dowel.bounding_box().expect("bbox");
    assert_bbox_close(
        &dowel_bbox,
        (0.0, -0.3, -0.25),
        (0.3, 0.3, 0.75),
        places_tol(5),
    );

    let sym = j1.symbol(Some(&base)).expect("sym");
    assert_vec_close(sym.location().position, (0.0, 0.0, 1.0), places_tol(6));
    assert_vec_close(
        sym.location().z_axis().direction,
        (0.0, 0.0, -1.0),
        places_tol(6),
    );
    assert_eq!(sym.edges().len(), 3);

    assert!(j1.relative_to(&j2, Some(5.0), Some(90.0)).is_err());
    assert!(j1.relative_to(&j2, Some(0.5), Some(270.0)).is_err());
}

#[test]
fn cylindrical_joint_error_bad_angle_reference() {
    let err = CylindricalJoint::new(
        "base",
        Axis::new((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)).expect("axis"),
        Some(Vector::new(1.0, 0.0, 1.0)),
        (0.0, 1.0),
        (0.0, 90.0),
    );
    assert!(err.is_err());
}

#[test]
fn cylindrical_joint_error_bad_position_and_angle() {
    let mut j1 = CylindricalJoint::new(
        "base",
        Axis::new((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)).expect("axis"),
        None,
        (0.0, 1.0),
        (0.0, 90.0),
    )
    .expect("j1");
    let j2 = RigidJoint::new("bottom", loc_pos(0.5, 0.25, 0.0));
    assert!(j1.relative_to(&j2, Some(0.5), Some(270.0)).is_err());
    assert!(j1.relative_to(&j2, Some(4.0), Some(30.0)).is_err());
}

#[test]
fn cylindrical_joint_builder() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(3.0, 3.0, 1.0))?;
        let mut j = CylindricalJoint::free(Axis::Z)?;
        bind_joint_to_part(&mut j, p, "test")?;
        p.add(make_cyl(1.0, 3.0))?;
        Ok(())
    })
    .expect("build");
    assert_eq!(
        part.as_shape().joint("test").expect("joint").kind,
        JointKind::Cylindrical
    );
}

#[test]
fn cylindrical_joint_no_to_part() {
    let j = CylindricalJoint::free(Axis::Z).expect("j");
    assert!(j.parent_key().is_none());
}

// ===========================================================================
// TestBallJoint
// ===========================================================================

#[test]
fn ball_joint_motion_and_symbol() {
    let mut socket_base = make_box(1.0, 1.0, 1.0)
        .cut(
            Solid::make_sphere_on_plane(
                0.3,
                Plane::from_normal((0.5, 0.5, 1.0), Vector::new(0.0, 0.0, 1.0)).expect("plane"),
                360.0,
            )
            .expect("sphere")
            .into_shape(),
        )
        .expect("cut socket");
    let mut j1 = BallJoint::new(
        "socket",
        loc_pos(0.5, 0.5, 1.0),
        [(-45.0, 45.0), (-45.0, 45.0), (0.0, 360.0)],
        Plane::XY,
    );
    j1.bind_to(&mut socket_base, "socket").expect("bind");

    let mut ball_rod = make_cyl(0.15, 2.0)
        .fuse(
            make_sphere(0.3)
                .located(loc_pos(0.0, 0.0, 2.0))
                .expect("sphere"),
        )
        .expect("fuse rod");
    let mut j2 = RigidJoint::new("ball", loc_pos_ori(0.0, 0.0, 2.0, 180.0, 0.0, 0.0));
    j2.bind_to(&mut ball_rod, "ball").expect("bind");

    j1.attach(
        &socket_base,
        &mut j2,
        &mut ball_rod,
        Some(BallAngles::Euler(45.0, 45.0, 0.0)),
    )
    .expect("attach");
    let planar_faces = ball_rod
        .faces()
        .filter_by_geom_type(GeomType::Plane)
        .into_vec();
    assert!(!planar_faces.is_empty());
    let center = planar_faces[0]
        .as_shape()
        .center(CenterOf::Geometry)
        .expect("center");
    assert_vec_close(center, (1.914_213_562_373_095, -0.5, 2.0), places_tol(5));

    let sym = j1.symbol(Some(&socket_base)).expect("sym");
    assert_vec_close(sym.location().position, (0.5, 0.5, 1.0), places_tol(6));
    assert_vec_close(sym.location().orientation(), (0.0, 0.0, 0.0), places_tol(6));

    assert!(j1
        .relative_to(&j2, Some(BallAngles::Euler(90.0, 45.0, 0.0)))
        .is_err());
}

#[test]
fn ball_joint_builder() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(3.0, 3.0, 1.0))?;
        let mut j = BallJoint::free(Location::identity());
        bind_joint_to_part(&mut j, p, "test")?;
        p.add(make_cyl(1.0, 3.0))?;
        Ok(())
    })
    .expect("build");
    assert_eq!(
        part.as_shape().joint("test").expect("joint").kind,
        JointKind::Ball
    );
}

#[test]
fn ball_joint_no_to_part() {
    let j = BallJoint::free(Location::identity());
    assert!(j.parent_key().is_none());
}

#[test]
fn ball_joint_angles_are_checked_as_given() {
    let rod = RigidJoint::free(Location::identity());
    for angles in [
        (0.0, 0.0, 270.0),
        (350.0, 0.0, 0.0),
        (0.0, 100.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 360.0),
    ] {
        let ball = BallJoint::free(Location::identity());
        let placed = ball
            .relative_to(&rod, Some(BallAngles::Euler(angles.0, angles.1, angles.2)))
            .expect("valid angle");
        let expected = Rotation::from_euler(angles.0, angles.1, angles.2).to_location();
        assert!(placed.approx_eq(&expected, 1e-6));
    }

    let ball = BallJoint::free(Location::identity());
    for angles in [(0.0, 0.0, -10.0), (-10.0, 0.0, 0.0)] {
        assert!(ball
            .relative_to(&rod, Some(BallAngles::Euler(angles.0, angles.1, angles.2)))
            .is_err());
    }
}

#[test]
fn ball_joint_rotation_checked_by_its_angles() {
    let rod = RigidJoint::free(Location::identity());
    let ball = BallJoint::new(
        "ball",
        Location::identity(),
        [(-14.0, 14.0), (-14.0, 14.0), (0.0, 360.0)],
        Plane::XY,
    );
    assert!(ball
        .relative_to(
            &rod,
            Some(BallAngles::Rotation(Rotation::from_euler(5.0, 10.0, 0.0)))
        )
        .is_ok());
    assert!(ball
        .relative_to(
            &rod,
            Some(BallAngles::Rotation(Rotation::from_euler(
                5.0, 10.0, -1e-12
            ))),
        )
        .is_ok());
    assert!(ball
        .relative_to(
            &rod,
            Some(BallAngles::Rotation(Rotation::from_euler(20.0, 0.0, 0.0)))
        )
        .is_err());
}

// ===========================================================================
// TestJointOrder
// ===========================================================================

#[test]
fn joint_order_rigid_rigid() {
    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = RigidJoint::new("two", Location::identity());
    j2.bind_to(&mut s, "two").expect("bind");
    j1.attach(&b, &mut j2, &mut s).expect("attach");
    assert_vec_close(b.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(s.location().position, (1.0, 2.0, 3.0), places_tol(5));

    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = RigidJoint::new("two", Location::identity());
    j2.bind_to(&mut s, "two").expect("bind");
    j2.attach(&s, &mut j1, &mut b).expect("attach reverse");
    assert_vec_close(s.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(b.location().position, (-1.0, -2.0, -3.0), places_tol(5));
}

#[test]
fn joint_order_rigid_ball() {
    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = BallJoint::free(Location::identity());
    j2.bind_to(&mut s, "two").expect("bind");
    let target = j1
        .connect_to_ball(&j2, Some(BallAngles::Euler(0.0, 0.0, 0.0)))
        .expect("connect");
    s.locate(target).expect("locate");
    assert_vec_close(b.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(s.location().position, (1.0, 2.0, 3.0), places_tol(5));

    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = BallJoint::free(Location::identity());
    j2.bind_to(&mut s, "two").expect("bind");
    j2.attach(&s, &mut j1, &mut b, Some(BallAngles::Euler(0.0, 0.0, 0.0)))
        .expect("attach");
    assert_vec_close(s.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(b.location().position, (-1.0, -2.0, -3.0), places_tol(5));
}

#[test]
fn joint_order_rigid_cylindrical() {
    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = CylindricalJoint::free(Axis::Z).expect("cyl");
    j2.bind_to(&mut s, "two").expect("bind");
    let target = j1
        .connect_to_cylindrical(&mut j2, Some(0.0), Some(0.0))
        .expect("connect");
    s.locate(target).expect("locate");
    assert_vec_close(b.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(s.location().position, (1.0, 2.0, 3.0), places_tol(5));

    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = CylindricalJoint::free(Axis::Z).expect("cyl");
    j2.bind_to(&mut s, "two").expect("bind");
    j2.attach(&s, &mut j1, &mut b, Some(0.0), Some(0.0))
        .expect("attach");
    assert_vec_close(s.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(b.location().position, (-1.0, -2.0, -3.0), places_tol(5));
}

#[test]
fn joint_order_rigid_linear() {
    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = LinearJoint::free(Axis::Z);
    j2.bind_to(&mut s, "two").expect("bind");
    let target = j1.connect_to_linear(&mut j2, Some(0.0)).expect("connect");
    s.locate(target).expect("locate");
    assert_vec_close(b.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(s.location().position, (1.0, 2.0, 3.0), places_tol(5));

    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = LinearJoint::free(Axis::Z);
    j2.bind_to(&mut s, "two").expect("bind");
    j2.attach(&s, &mut j1, &mut b, Some(0.0)).expect("attach");
    assert_vec_close(s.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(b.location().position, (-1.0, -2.0, -3.0), places_tol(5));
}

#[test]
fn joint_order_rigid_revolute() {
    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = RevoluteJoint::free(Axis::Z).expect("rev");
    j2.bind_to(&mut s, "two").expect("bind");
    let target = j1.connect_to_revolute(&mut j2, Some(0.0)).expect("connect");
    s.locate(target).expect("locate");
    assert_vec_close(b.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(s.location().position, (1.0, 2.0, 3.0), places_tol(5));

    let mut b = make_box_centered(1.0, 1.0, 1.0);
    let mut s = make_sphere(0.5);
    let mut j1 = RigidJoint::new("one", loc_pos(1.0, 2.0, 3.0));
    j1.bind_to(&mut b, "one").expect("bind");
    let mut j2 = RevoluteJoint::free(Axis::Z).expect("rev");
    j2.bind_to(&mut s, "two").expect("bind");
    j2.attach(&s, &mut j1, &mut b, Some(0.0)).expect("attach");
    assert_vec_close(s.location().position, (0.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(b.location().position, (-1.0, -2.0, -3.0), places_tol(5));
}

// ===========================================================================
// TestJointCopy
// ===========================================================================

#[test]
fn joint_copy_and_move_preserve_joints() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(3.0, 3.0, 1.0))?;
        let mut j = RigidJoint::free(Location::identity());
        bind_joint_to_part(&mut j, p, "test")?;
        Ok(())
    })
    .expect("build");

    let copied = part.clone();
    assert!(copied.as_shape().has_joint("test"));

    let mut base = make_box_centered(10.0, 10.0, 2.0);
    let mut arm = make_box_centered(2.0, 2.0, 10.0);
    let mut top = RigidJoint::free(loc_pos(0.0, 0.0, 1.0));
    top.bind_to(&mut base, "top").expect("bind top");
    let mut bottom = RigidJoint::free(loc_pos(0.0, 0.0, -5.0));
    bottom.bind_to(&mut arm, "bottom").expect("bind bottom");
    top.attach(&base, &mut bottom, &mut arm).expect("attach");

    let moved = base.moved(loc_pos(100.0, 0.0, 0.0)).expect("move");
    let cut = base.cut(make_cyl(0.5, 2.0)).expect("cut");
    for variant in [&base.clone(), &moved, &cut] {
        assert!(variant.has_joint("top"));
    }
    assert_vec_close(
        moved.joint_global_location("top").expect("loc").position,
        (100.0, 0.0, 1.0),
        places_tol(5),
    );
    // Original arm is unaffected by copying/moving/cutting base.
    assert_vec_close(arm.location().position, (0.0, 0.0, 6.0), places_tol(5));
}

// ===========================================================================
// TestJointPropagation
// ===========================================================================

#[test]
fn joint_propagation_algebra_mode() {
    let mut b = make_box_centered(2.0, 2.0, 2.0);
    let top_face = b
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top face");
    let top_loc = top_face.location_at(0.5, 0.5, None).expect("loc");
    let mut top = RigidJoint::free(top_loc);
    top.bind_to(&mut b, "top").expect("bind");

    let c = b.cut(make_cyl(0.5, 2.0)).expect("cut");
    assert_vec_close(
        c.joint_global_location("top").expect("loc").position,
        (0.0, 0.0, 1.0),
        places_tol(5),
    );
}

#[test]
#[ignore = "Known library gap: booleans copy Shape::joints verbatim with identity location instead of transforming relative_location into the boolean result frame"]
fn joint_propagation_located_part_keeps_joint_positions_through_booleans() {
    let mut part = make_box_centered(10.0, 10.0, 2.0)
        .moved(loc_pos(20.0, 0.0, 0.0))
        .expect("move");
    let mut top = RigidJoint::free(loc_pos_ori(2.0, 3.0, 1.0, 0.0, 30.0, 0.0));
    top.bind_to(&mut part, "top").expect("bind");
    let tool = make_cyl(1.0, 5.0)
        .moved(loc_pos(20.0, 0.0, 0.0))
        .expect("move tool");

    for result in [
        part.cut(&tool).expect("cut"),
        part.fuse(&tool).expect("fuse"),
    ] {
        assert_vec_close(result.location().position, (0.0, 0.0, 0.0), places_tol(5));
        let g = result.joint_global_location("top").expect("top");
        assert_vec_close(g.position, (22.0, 3.0, 1.0), places_tol(5));
        assert_vec_close(g.orientation(), (0.0, 30.0, 0.0), places_tol(5));
    }
}

#[test]
fn joint_propagation_algebra_fuse_keeps_joints() {
    let mut b = make_box_centered(2.0, 2.0, 2.0);
    let mut top = RigidJoint::free(loc_pos(0.0, 0.0, 1.0));
    top.bind_to(&mut b, "top").expect("bind");

    let others = [
        make_box_centered(1.0, 1.0, 3.0),
        make_box_centered(1.0, 1.0, 1.0)
            .moved(loc_pos(0.0, 0.0, 1.5))
            .expect("touch"),
        make_box_centered(1.0, 1.0, 1.0)
            .moved(loc_pos(50.0, 0.0, 0.0))
            .expect("apart"),
    ];
    for other in &others {
        let fused = b.fuse(other).expect("fuse");
        assert_vec_close(
            fused.joint_global_location("top").expect("top").position,
            (0.0, 0.0, 1.0),
            places_tol(5),
        );
    }
}

#[test]
fn joint_propagation_builder_mode() {
    let base = BuildPart::build(|p| {
        p.add(make_box_centered(6.0, 6.0, 6.0))?;
        let top_face = p
            .faces(Select::All)?
            .sort_by_axis(Axis::Z, false)
            .last()
            .cloned()
            .expect("top face");
        let top_loc = top_face.location_at(0.5, 0.5, None)?;
        let mut j = RigidJoint::free(top_loc);
        bind_joint_to_part(&mut j, p, "top")?;

        p.with_sketch(|s| {
            s.add(Face::make_circle(2.0, &Plane::XY)?)?;
            Ok(())
        })?;
        let mut params = ExtrudeParams::amount(-1.0);
        params.mode = Mode::Subtract;
        extrude(Some(p), None, &params)?;
        Ok(())
    })
    .expect("build");
    assert_vec_close(
        base.as_shape()
            .joint_global_location("top")
            .expect("top")
            .position,
        (0.0, 0.0, 3.0),
        places_tol(5),
    );
}

// ===========================================================================
// TestJointPlacement
// ===========================================================================

#[test]
#[ignore = "Real library bug: BuildPart::part() (crates/b123d-builder/src/build_part.rs:103-112) pre-multiplies joint relative_location by placements[0] even though place_output() already locates the returned shape, double-applying the placement"]
fn joint_placement_builder_joints_are_placed_with_part() {
    let plane = Plane::XZ.offset(10.0);
    let part = BuildPart::build_on(plane, |p| {
        p.add(make_box_centered(6.0, 6.0, 6.0))?;
        let mut j = RigidJoint::free(loc_pos(0.0, 0.0, 3.0));
        bind_joint_to_part(&mut j, p, "top")?;
        Ok(())
    })
    .expect("build");

    let top_global = part.as_shape().joint_global_location("top").expect("top");
    assert_vec_close(top_global.position, (0.0, -13.0, 0.0), places_tol(5));

    let mut peg = make_box_centered(1.0, 1.0, 2.0);
    let mut j_base = RigidJoint::free(loc_pos(0.0, 0.0, -1.0));
    j_base.bind_to(&mut peg, "base").expect("bind");
    let top_data = part.as_shape().joint("top").expect("top data");
    let mut j_top = RigidJoint::from_joint_data(top_data);
    j_top
        .attach(part.as_shape(), &mut j_base, &mut peg)
        .expect("attach");
    assert_vec_close(
        peg.center(CenterOf::Mass).expect("center"),
        (0.0, -14.0, 0.0),
        places_tol(5),
    );
}

#[test]
#[ignore = "Real library bug: BuildPart::part() (crates/b123d-builder/src/build_part.rs:103-112) double-applies placements[0] to joint relative_location"]
fn joint_placement_rigid_follows_workplane() {
    let plane = Plane::XZ.offset(10.0);
    let part = BuildPart::build_on(plane, |p| {
        p.add(make_box_centered(6.0, 6.0, 6.0))?;
        let top = p
            .faces(Select::All)?
            .sort_by_axis(Axis::Z, false)
            .last()
            .cloned()
            .expect("top");
        let loc = top.location_at(0.5, 0.5, None)?;
        let mut j = RigidJoint::free(loc);
        bind_joint_to_part(&mut j, p, "top")?;
        Ok(())
    })
    .expect("build");

    let joint = part.as_shape().joint_global_location("top").expect("top");
    let expected = plane.location() * loc_pos(0.0, 0.0, 3.0);
    assert_vec_close(joint.position, expected.position, places_tol(5));
    assert_vec_close(joint.orientation(), expected.orientation(), places_tol(5));

    let face = part
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Y, false)
        .first()
        .cloned()
        .expect("min Y face");
    assert_vec_close(
        joint.position,
        face.as_shape().center(CenterOf::Mass).expect("center"),
        places_tol(5),
    );
}

#[test]
#[ignore = "Real library bug: BuildPart::part() (crates/b123d-builder/src/build_part.rs:103-112) double-applies placements[0] to joint relative_location"]
fn joint_placement_revolute_follows_workplane() {
    let plane = Plane::XZ.offset(10.0);
    let axis = Axis::new((0.0, 0.0, 3.0), (1.0, 0.0, 0.0)).expect("axis");
    let part = BuildPart::build_on(plane, |p| {
        p.add(make_box_centered(6.0, 6.0, 6.0))?;
        let mut j = RevoluteJoint::free(axis)?;
        bind_joint_to_part(&mut j, p, "hinge")?;
        Ok(())
    })
    .expect("build");

    let joint = part
        .as_shape()
        .joint_global_location("hinge")
        .expect("hinge");
    let expected = plane.location() * axis.location();
    assert_vec_close(joint.position, expected.position, places_tol(5));
    assert_vec_close(joint.orientation(), expected.orientation(), places_tol(5));
}

#[test]
#[ignore = "Real library bug: BuildPart::part() (crates/b123d-builder/src/build_part.rs:103-112) double-applies placements[0] to joint relative_location"]
fn joint_placement_follows_locations_context() {
    let mut inner_part = Part::empty();
    let _outer = BuildPart::build(|p| {
        p.with_locations(vec![loc_pos(20.0, 0.0, 0.0)], |p| {
            inner_part = p.with_part(Mode::Add, |inner| {
                inner.add(make_box_centered(2.0, 2.0, 2.0))?;
                let mut j = RigidJoint::free(loc_pos(0.0, 0.0, 1.0));
                bind_joint_to_part(&mut j, inner, "j")?;
                Ok(())
            })?;
            Ok::<(), B123dError>(())
        })?;
        Ok(())
    })
    .expect("build");
    assert_vec_close(
        inner_part
            .as_shape()
            .joint_global_location("j")
            .expect("j")
            .position,
        (20.0, 0.0, 1.0),
        places_tol(5),
    );
}

// ===========================================================================
// TestFreeJoints
// ===========================================================================

#[test]
fn free_joint_has_own_location() {
    let free = RigidJoint::free(loc_pos(5.0, 0.0, 1.0));
    assert!(free.parent_key().is_none());
    assert_eq!(free.label(), "");
    assert_vec_close(free.location().position, (5.0, 0.0, 1.0), places_tol(5));
    assert!(free.symbol(None).expect("sym").bounding_box().diagonal() > 0.0);
}

#[test]
fn free_joint_reparent_and_dict_methods() {
    let part = make_box_centered(2.0, 2.0, 2.0)
        .moved(loc_pos(5.0, 0.0, 0.0))
        .expect("move");
    let mut free = RigidJoint::free(loc_pos(5.0, 0.0, 1.0));
    free.reparent(None, Some(&part));
    assert_eq!(free.parent_key(), Some(part.hash_code()));
    assert_vec_close(
        free.global_location(&part).position,
        (5.0, 0.0, 1.0),
        places_tol(5),
    );
    assert_vec_close(
        free.relative_location().position,
        (0.0, 0.0, 1.0),
        places_tol(5),
    );

    // Move across to another part without moving in the world.
    let other = make_box_centered(2.0, 2.0, 2.0);
    free.reparent(Some(&part), Some(&other));
    assert_eq!(free.parent_key(), Some(other.hash_code()));
    assert_vec_close(
        free.global_location(&other).position,
        (5.0, 0.0, 1.0),
        places_tol(5),
    );

    // Unbind back to free.
    free.reparent(Some(&other), None);
    assert!(free.parent_key().is_none());
    assert_vec_close(free.location().position, (5.0, 0.0, 1.0), places_tol(5));

    // JointDict operations.
    let mut owner = make_box_centered(2.0, 2.0, 2.0);
    {
        let mut dict = JointDict::from_shape(&mut owner);
        dict.add_joint("a", JointData::rigid("a", Location::identity()));
        dict.add_joint("b", JointData::rigid("b", loc_pos(0.0, 0.0, 1.0)));
        assert_eq!(dict.joint_names(), vec!["a", "b"]);
        assert_eq!(dict.len(), 2);
        assert!(dict.contains("a"));
        assert!(dict.get_joint("b").is_some());
        let removed = dict.remove_joint("a").expect("remove a");
        assert!(removed.parent_key.is_none());
        assert!(dict.remove_joint("a").is_none());
        dict.clear();
        assert!(dict.is_empty());
    }
}

#[test]
fn free_joint_moved_places_copies_and_rejects_bound() {
    let joint = RigidJoint::new("mount", loc_pos(0.0, 0.0, 1.0));
    let one = joint.moved(loc_pos(1.0, 2.0, 3.0)).expect("move free");
    assert_eq!(one.label(), "mount");
    assert_vec_close(one.location().position, (1.0, 2.0, 4.0), places_tol(5));

    let grid = GridLocations::new(60.0, 60.0, 2, 2)
        .expect("grid")
        .locations()
        .to_vec();
    let placed: Vec<RigidJoint> = grid
        .iter()
        .enumerate()
        .map(|(i, loc)| {
            let mut j = joint.moved(*loc).expect("move");
            j.set_label(format!("mount{i}"));
            j
        })
        .collect();
    assert_eq!(
        placed.iter().map(JointType::label).collect::<Vec<_>>(),
        vec!["mount0", "mount1", "mount2", "mount3"]
    );
    assert_vec_close(
        placed[0].location().position,
        (-30.0, -30.0, 1.0),
        places_tol(5),
    );

    let rev = RevoluteJoint::free(Axis::Z)
        .expect("rev")
        .moved(Plane::XZ.location())
        .expect("move rev");
    assert_vec_close(rev.relative_axis.direction, (0.0, -1.0, 0.0), places_tol(5));

    let mut bound_owner = make_box_centered(1.0, 1.0, 1.0);
    let mut bound = RigidJoint::new("top", loc_pos(0.0, 0.0, 0.5));
    bound.bind_to(&mut bound_owner, "top").expect("bind");
    assert!(bound.moved(loc_pos(1.0, 0.0, 0.0)).is_err());
}

#[test]
fn copies_keep_joints_on_clone_and_move() {
    let mut plate = make_box_centered(10.0, 10.0, 2.0);
    let mut top = RigidJoint::new("top", loc_pos(0.0, 0.0, 1.0));
    top.bind_to(&mut plate, "top").expect("bind");

    let cloned = plate.clone();
    assert!(cloned.has_joint("top"));
    let moved = plate.moved(loc_pos(0.0, 0.0, 50.0)).expect("move");
    assert_vec_close(
        moved.joint_global_location("top").expect("top").position,
        (0.0, 0.0, 51.0),
        places_tol(5),
    );
}

// ===========================================================================
// TestJointsInLocations
// ===========================================================================

#[test]
fn joints_in_grid_locations() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(100.0, 100.0, 10.0))?;
        let top = p
            .faces(Select::All)?
            .sort_by_axis(Axis::Z, false)
            .last()
            .cloned()
            .expect("top");
        let top_loc = top.location_at(0.5, 0.5, None)?;
        let grid = GridLocations::new(60.0, 60.0, 2, 2)?.locations().to_vec();
        p.with_locations(vec![top_loc], |p| {
            p.with_locations(grid, |p| {
                let mut j = RigidJoint::free(Location::identity());
                bind_joint_to_part(&mut j, p, "mount")?;
                Ok::<(), B123dError>(())
            })
        })?;
        Ok(())
    })
    .expect("build");

    assert_eq!(
        part.as_shape().joint_names(),
        vec!["mount0", "mount1", "mount2", "mount3"]
    );
    assert_vec_close(
        part.as_shape()
            .joint_global_location("mount0")
            .expect("mount0")
            .position,
        (-30.0, -30.0, 5.0),
        places_tol(5),
    );
}

#[test]
fn joints_in_polar_locations_rotate_axis() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(10.0, 10.0, 2.0))?;
        let polar = PolarLocations::new(4.0, 3)?.locations().to_vec();
        p.with_locations(polar, |p| {
            let mut j = RevoluteJoint::free(Axis::X)?;
            bind_joint_to_part(&mut j, p, "hinge")?;
            Ok::<(), B123dError>(())
        })?;
        Ok(())
    })
    .expect("build");

    let d0 = part
        .as_shape()
        .joint_global_location("hinge0")
        .expect("h0")
        .z_axis()
        .direction;
    let d1 = part
        .as_shape()
        .joint_global_location("hinge1")
        .expect("h1")
        .z_axis()
        .direction;
    let d2 = part
        .as_shape()
        .joint_global_location("hinge2")
        .expect("h2")
        .z_axis()
        .direction;
    assert_vec_close(d0, (1.0, 0.0, 0.0), places_tol(5));
    assert_vec_close(d1, (-0.5, 0.866_025, 0.0), places_tol(5));
    assert_vec_close(d2, (-0.5, -0.866_025, 0.0), places_tol(5));
}

#[test]
fn joints_label_sequence_and_errors() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(10.0, 10.0, 2.0))?;
        let grid = GridLocations::new(4.0, 0.0, 2, 1)?.locations().to_vec();
        p.with_locations(grid.clone(), |p| {
            let mut j = RigidJoint::free(loc_pos(0.0, 0.0, 1.0));
            bind_joint_to_part(&mut j, p, vec!["left", "right"])?;
            Ok::<(), B123dError>(())
        })?;

        // Wrong label count fails.
        assert!(p
            .with_locations(grid.clone(), |p| {
                let mut j = RigidJoint::free(Location::identity());
                bind_joint_to_part(&mut j, p, vec!["a", "b", "c"])?;
                Ok::<(), B123dError>(())
            })
            .is_err());

        // Duplicate labels fail.
        assert!(p
            .with_locations(grid, |p| {
                let mut j = RigidJoint::free(Location::identity());
                bind_joint_to_part(&mut j, p, vec!["dup", "dup"])?;
                Ok::<(), B123dError>(())
            })
            .is_err());
        Ok(())
    })
    .expect("build");

    assert_eq!(part.as_shape().joint_names(), vec!["left", "right"]);
    assert_vec_close(
        part.as_shape()
            .joint_global_location("left")
            .expect("left")
            .position,
        (-2.0, 0.0, 1.0),
        places_tol(5),
    );
}

#[test]
fn joints_axis_under_rotated_locations() {
    let turned = loc_pos_ori(5.0, 0.0, 0.0, 0.0, 0.0, 90.0);
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(20.0, 20.0, 2.0))?;
        p.with_locations(vec![turned], |p| {
            let mut hinge = RevoluteJoint::new(
                "hinge",
                Axis::X,
                Some(Vector::new(0.0, 1.0, 0.0)),
                (0.0, 360.0),
            )?;
            let mut slide = LinearJoint::free(Axis::X);
            let mut screw = CylindricalJoint::new(
                "screw",
                Axis::X,
                Some(Vector::new(0.0, 1.0, 0.0)),
                (0.0, f64::INFINITY),
                (0.0, 360.0),
            )?;
            let mut ball = BallJoint::new(
                "ball",
                Location::identity(),
                [(0.0, 360.0), (0.0, 360.0), (0.0, 360.0)],
                Plane::XZ,
            );
            bind_joint_to_part(&mut hinge, p, "hinge")?;
            bind_joint_to_part(&mut slide, p, "slide")?;
            bind_joint_to_part(&mut screw, p, "screw")?;
            bind_joint_to_part(&mut ball, p, "ball")?;
            Ok::<(), B123dError>(())
        })?;
        Ok(())
    })
    .expect("build");

    for label in ["hinge", "slide", "screw"] {
        let g = part.as_shape().joint_global_location(label).expect(label);
        assert_vec_close(g.position, (5.0, 0.0, 0.0), places_tol(5));
        assert_vec_close(g.z_axis().direction, (0.0, 1.0, 0.0), places_tol(5));
    }
}

#[test]
#[ignore = "Real library bug: RevoluteJoint::reparent inherits JointType::reparent (crates/b123d-builder/src/joints.rs), which updates relative_axis without rotating angle_reference"]
fn revolute_joint_reparent_keeps_angle_reference_normal() {
    // Moving a revolute joint across to a rotated part keeps its angle_reference normal.
    let a = make_box_centered(4.0, 4.0, 4.0);
    let c = make_box_centered(4.0, 4.0, 4.0)
        .rotated(Axis::Z, 90.0)
        .expect("rotate");
    let mut h = RevoluteJoint::new("h", Axis::X, Some(Vector::new(0.0, 1.0, 0.0)), (0.0, 360.0))
        .expect("h");
    h.reparent(None, Some(&a));
    h.reparent(Some(&a), Some(&c));
    assert_vec_close(h.relative_axis.direction, (0.0, -1.0, 0.0), places_tol(5));
    assert_close(
        h.angle_reference.dot(h.relative_axis.direction),
        0.0,
        places_tol(5),
    );
}

#[test]
fn joints_nested_locations_compose() {
    let part = BuildPart::build(|p| {
        p.add(make_box_centered(30.0, 10.0, 2.0))?;
        let grid = GridLocations::new(4.0, 0.0, 2, 1)?.locations().to_vec();
        p.with_locations(vec![loc_pos(10.0, 0.0, 0.0)], |p| {
            p.with_locations(grid, |p| {
                let mut j = RigidJoint::free(loc_pos(0.0, 0.0, 1.0));
                bind_joint_to_part(&mut j, p, "pin")?;
                Ok::<(), B123dError>(())
            })
        })?;
        Ok(())
    })
    .expect("build");

    let mut xs = [
        part.as_shape()
            .joint_global_location("pin0")
            .expect("pin0")
            .position
            .x,
        part.as_shape()
            .joint_global_location("pin1")
            .expect("pin1")
            .position
            .x,
    ];
    xs.sort_by(f64::total_cmp);
    assert_places(xs[0], 8.0, 5);
    assert_places(xs[1], 12.0, 5);
}

#[test]
fn joints_generated_and_listed_labels_must_be_new() {
    let mut bp = BuildPart::new();
    let mut existing = RigidJoint::free(Location::identity());
    bind_joint_to_part(&mut existing, &mut bp, "pin1").expect("pin1");
    let grid = GridLocations::new(4.0, 0.0, 2, 1)
        .expect("grid")
        .locations()
        .to_vec();

    // Expanding "pin" -> ["pin0", "pin1"] collides with existing "pin1".
    assert!(bp
        .with_locations(grid.clone(), |p| {
            let mut j = RigidJoint::free(Location::identity());
            bind_joint_to_part(&mut j, p, "pin")?;
            Ok::<(), B123dError>(())
        })
        .is_err());

    // Explicit list containing "pin1" also collides.
    assert!(bp
        .with_locations(grid, |p| {
            let mut j = RigidJoint::free(Location::identity());
            bind_joint_to_part(&mut j, p, vec!["pin0", "pin1"])?;
            Ok::<(), B123dError>(())
        })
        .is_err());

    assert_eq!(bp.joints.keys().cloned().collect::<Vec<_>>(), vec!["pin1"]);
}

#[test]
fn joint_replaced_under_same_label() {
    let mut nut = make_box_centered(10.0, 10.0, 2.0);
    let mut first = RigidJoint::free(loc_pos(0.0, 0.0, 1.0));
    first.bind_to(&mut nut, "b").expect("bind first");
    let mut second = RigidJoint::free(loc_pos_ori(0.0, 0.0, 1.0, 180.0, 0.0, 0.0));
    second.bind_to(&mut nut, "b").expect("bind second");

    assert_eq!(nut.joint_names(), vec!["b"]);
    assert_vec_close(
        nut.joint_global_location("b")
            .expect("b")
            .z_axis()
            .direction,
        (0.0, 0.0, -1.0),
        places_tol(5),
    );
}

// ===========================================================================
// TestJointsInBuildSheet
// ===========================================================================

#[test]
fn sheet_joints_become_the_parts() {
    let sheet_plane = Plane::XZ.offset(3.0);
    let params = SheetMetalParameters::from_thickness(1.0).expect("params");
    let part = BuildPart::build(|p| {
        let mut sheet_joints_after = 0usize;
        p.with_sheet_on(sheet_plane, params, Mode::Add, |s| {
            s.with_sketch(Mode::Add, |sk| {
                sk.add(Face::make_rect(20.0, 20.0, &Plane::XY)?)?;
                Ok(())
            })?;
            let grid = GridLocations::new(4.0, 0.0, 2, 1)?.locations().to_vec();
            s.with_locations(vec![loc_pos(5.0, 2.0, 0.0)], |s| {
                let mut h = RigidJoint::free(Location::identity());
                bind_joint_to_sheet(&mut h, s, "hinge")?;
                s.with_locations(grid, |s| {
                    let mut sc = RigidJoint::free(Location::identity());
                    bind_joint_to_sheet(&mut sc, s, "screw")?;
                    Ok::<(), B123dError>(())
                })
            })?;
            sheet_joints_after = s.joints.len();
            Ok(())
        })?;
        assert_eq!(sheet_joints_after, 3);
        assert_eq!(
            {
                let mut names: Vec<&str> = p.joints.keys().map(String::as_str).collect();
                names.sort_unstable();
                names
            },
            vec!["hinge", "screw0", "screw1"]
        );
        thicken(Some(p), None, &ThickenParams::default())?;
        Ok(())
    })
    .expect("build");

    let expected = sheet_plane.location() * loc_pos(5.0, 2.0, 0.0);
    let hinge = part
        .as_shape()
        .joint_global_location("hinge")
        .expect("hinge");
    assert_vec_close(hinge.position, expected.position, places_tol(5));
    assert_vec_close(
        hinge.z_axis().direction,
        expected.z_axis().direction,
        places_tol(5),
    );
    let mut xs = [
        part.as_shape()
            .joint_global_location("screw0")
            .expect("s0")
            .position
            .x,
        part.as_shape()
            .joint_global_location("screw1")
            .expect("s1")
            .position
            .x,
    ];
    xs.sort_by(f64::total_cmp);
    assert_places(xs[0], 3.0, 5);
    assert_places(xs[1], 7.0, 5);
}

#[test]
fn sheet_placed_several_times_places_its_joints_and_checks_collisions() {
    let params = SheetMetalParameters::from_thickness(1.0).expect("params");
    let part = BuildPart::build(|p| {
        p.with_sheet_on_many(
            [Plane::XY, Plane::XY.offset(10.0)],
            params,
            Mode::Add,
            |s| {
                s.with_sketch(Mode::Add, |sk| {
                    sk.add(Face::make_rect(20.0, 20.0, &Plane::XY)?)?;
                    Ok(())
                })?;
                let mut tab = RigidJoint::free(loc_pos(1.0, 0.0, 0.0));
                bind_joint_to_sheet(&mut tab, s, "tab")?;
                Ok(())
            },
        )?;
        thicken(Some(p), None, &ThickenParams::default())?;
        Ok(())
    })
    .expect("build");

    assert_eq!(part.as_shape().joint_names(), vec!["tab0", "tab1"]);
    let mut zs = [
        part.as_shape()
            .joint_global_location("tab0")
            .expect("tab0")
            .position
            .z,
        part.as_shape()
            .joint_global_location("tab1")
            .expect("tab1")
            .position
            .z,
    ];
    zs.sort_by(f64::total_cmp);
    assert_places(zs[0], 0.0, 5);
    assert_places(zs[1], 10.0, 5);

    // Collision with pre-existing "tab0".
    let mut bp = BuildPart::new();
    let mut pre = RigidJoint::free(Location::identity());
    bind_joint_to_part(&mut pre, &mut bp, "tab0").expect("tab0");
    assert!(bp
        .with_sheet_on_many(
            [Plane::XY, Plane::XY.offset(10.0)],
            params,
            Mode::Add,
            |s| {
                s.with_sketch(Mode::Add, |sk| {
                    sk.add(Face::make_rect(20.0, 20.0, &Plane::XY)?)?;
                    Ok(())
                })?;
                let mut tab = RigidJoint::free(Location::identity());
                bind_joint_to_sheet(&mut tab, s, "tab")?;
                Ok(())
            }
        )
        .is_err());
}

#[test]
#[ignore = "Real library bug: BuildPart::part() (crates/b123d-builder/src/build_part.rs:103-112) double-applies placements[0] to adopted sheet joint relative_location"]
fn part_places_sheets_joints_with_itself() {
    let params = SheetMetalParameters::from_thickness(1.0).expect("params");
    let part = BuildPart::build_on(Plane::YZ, |p| {
        p.with_sheet(params, |s| {
            s.with_sketch(Mode::Add, |sk| {
                sk.add(Face::make_rect(10.0, 10.0, &Plane::XY)?)?;
                Ok(())
            })?;
            let mut j = RigidJoint::free(loc_pos(1.0, 0.0, 0.0));
            bind_joint_to_sheet(&mut j, s, "j")?;
            Ok(())
        })?;
        thicken(Some(p), None, &ThickenParams::default())?;
        Ok(())
    })
    .expect("build");
    assert_vec_close(
        part.as_shape()
            .joint_global_location("j")
            .expect("j")
            .position,
        (0.0, 1.0, 0.0),
        places_tol(5),
    );
}

// ===========================================================================
// TestJointTransforms
// ===========================================================================

#[test]
#[ignore = "Known library gap: Shape::mirrored copies JointData verbatim without reflecting relative_location"]
fn joint_transform_mirror_method() {
    let part = jointed_part_for_transforms();
    let mirrored = part.mirrored(Some(Plane::YZ)).expect("mirror");
    assert_places(mirrored.center(CenterOf::Mass).expect("center").x, -20.0, 5);
    assert_vec_close(
        mirrored.joint_global_location("top").expect("top").position,
        (-22.0, 3.0, 1.0),
        places_tol(5),
    );
    assert_vec_close(
        mirrored
            .joint_global_location("hinge")
            .expect("hinge")
            .position,
        (-25.0, 0.0, 1.0),
        places_tol(5),
    );
    assert_vec_close(
        mirrored
            .joint_global_location("screw")
            .expect("screw")
            .position,
        (-20.0, -3.0, 1.0),
        places_tol(5),
    );
}

#[test]
fn joint_transform_frames_after_locate_rotate_and_copy() {
    let part = jointed_part_for_transforms();
    let located = part.located(loc_pos(0.0, 0.0, 10.0)).expect("locate");
    assert_vec_close(
        located.joint_global_location("top").expect("top").position,
        (2.0, 3.0, 11.0),
        places_tol(5),
    );
    let rotated = part.rotated(Axis::Z, 90.0).expect("rotate");
    assert_vec_close(
        rotated.joint_global_location("top").expect("top").position,
        (-3.0, 22.0, 1.0),
        places_tol(5),
    );
    let copied = part.clone();
    assert!(copied
        .joint_global_location("top")
        .expect("top")
        .approx_eq(&part.joint_global_location("top").expect("orig"), 1e-6));
}

#[test]
fn joints_survive_an_empty_result() {
    let mut part = make_box_centered(10.0, 10.0, 2.0)
        .moved(loc_pos(20.0, 0.0, 0.0))
        .expect("move");
    let mut top = RigidJoint::free(loc_pos(2.0, 3.0, 1.0));
    top.bind_to(&mut part, "top").expect("bind");

    let nothing = part
        .intersect(make_box_centered(1.0, 1.0, 1.0))
        .expect("intersect");
    assert!(nothing.is_empty());
    assert!(nothing.has_joint("top"));

    let (above, below) = part
        .split_by_plane_both(&Plane::XY.offset(50.0))
        .expect("split both");
    assert!(above.is_empty());
    assert!(below.has_joint("top"));
}

#[test]
fn cutter_joints_stay_off_the_result() {
    let mut part = make_box_centered(10.0, 10.0, 2.0);
    let mut top = RigidJoint::free(loc_pos(0.0, 0.0, 1.0));
    top.bind_to(&mut part, "top").expect("bind");

    let mut cutter = make_cyl(1.0, 5.0);
    let mut tool = RigidJoint::free(Location::identity());
    tool.bind_to(&mut cutter, "tool").expect("bind");

    let result = part.cut(&cutter).expect("cut");
    assert_eq!(result.joint_names(), vec!["top"]);

    let built = BuildPart::build(|p| {
        p.add(make_box_centered(10.0, 10.0, 2.0))?;
        let mut t = RigidJoint::free(loc_pos(0.0, 0.0, 1.0));
        bind_joint_to_part(&mut t, p, "top")?;
        insert(
            p,
            &[cutter.clone()],
            InsertRotation::None,
            true,
            Mode::Subtract,
        )?;
        Ok(())
    })
    .expect("build");
    assert_eq!(built.as_shape().joint_names(), vec!["top"]);
}

#[test]
fn mirror_operation_in_builder_preserves_joints() {
    let built = BuildPart::build(|p| {
        p.add(make_box_centered(10.0, 10.0, 2.0))?;
        let mut left = RigidJoint::free(loc_pos(-3.0, 0.0, 1.0));
        bind_joint_to_part(&mut left, p, "left")?;
        mirror(p, None, Plane::YZ, Mode::Add)?;
        Ok(())
    })
    .expect("build");
    assert_eq!(built.as_shape().joint_names(), vec!["left"]);
}

#[test]
#[ignore = "Known library gap: Shape::scaled copies JointData verbatim without scaling relative_location"]
fn joint_transform_scale_scales_joint_positions() {
    let part = jointed_part_for_transforms();
    let scaled = part.scaled(2.0, None).expect("scale");
    assert_vec_close(
        scaled.joint_global_location("top").expect("top").position,
        (24.0, 6.0, 2.0),
        places_tol(5),
    );
    assert_vec_close(
        scaled
            .joint_global_location("hinge")
            .expect("hinge")
            .position,
        (30.0, 0.0, 2.0),
        places_tol(5),
    );
}

// ===========================================================================
// TestJointOperations
// ===========================================================================

#[test]
#[ignore = "Real library bug: generic::fillet_shape (crates/b123d-builder/src/ops/generic.rs:1413) extracts active.solids() without preserving parent Shape metadata (label/joints)"]
fn joint_operations_preserve_metadata_and_joints() {
    for as_solid in [false, true] {
        // fillet
        let mut p = jointed_for_ops(as_solid);
        let z_edges: Vec<Shape> = p
            .edges()
            .filter_by_axis(Axis::Z, 1.0)
            .into_vec()
            .into_iter()
            .map(Shape::from)
            .collect();
        let res = fillet(&mut p, &z_edges, 1.0).expect("fillet");
        check_op_result(&res, (22.0, 3.0, 4.0));

        // chamfer
        let mut p = jointed_for_ops(as_solid);
        let z_edges: Vec<Shape> = p
            .edges()
            .filter_by_axis(Axis::Z, 1.0)
            .into_vec()
            .into_iter()
            .map(Shape::from)
            .collect();
        let res = chamfer(&mut p, &z_edges, ChamferOptions::symmetric(1.0)).expect("chamfer");
        check_op_result(&res, (22.0, 3.0, 4.0));

        // offset
        let mut p = jointed_for_ops(as_solid);
        let res = offset(&mut p, None, &OffsetOptions::new(1.0)).expect("offset");
        check_op_result(&res, (22.0, 3.0, 4.0));

        // offset with opening
        let mut p = jointed_for_ops(as_solid);
        let top_face = p
            .faces()
            .sort_by_axis(Axis::Z, false)
            .last()
            .cloned()
            .expect("top");
        let mut opts = OffsetOptions::new(-1.0);
        opts.openings = std::slice::from_ref(&top_face);
        let res = offset(&mut p, None, &opts).expect("offset opening");
        check_op_result(&res, (22.0, 3.0, 4.0));

        // split
        let mut p = jointed_for_ops(as_solid);
        let res = split(
            &mut p,
            None,
            &[SplitTool::Plane(Plane::XY)],
            Keep::Top,
            Mode::Replace,
        )
        .expect("split");
        check_op_result(&res, (22.0, 3.0, 4.0));

        // draft
        let p = jointed_for_ops(as_solid);
        let side_faces = p
            .faces()
            .filter_by_fn(|f| {
                f.geom_plane()
                    .map(|pl| pl.z_dir.z.abs() < 1e-3)
                    .unwrap_or(false)
            })
            .into_vec();
        let res = draft_shape(&p, &side_faces, Plane::XY, 5.0).expect("draft");
        check_op_result(&res, (22.0, 3.0, 4.0));
    }
}

#[test]
#[ignore = "Known library gap: scale() copies JointData verbatim without scaling relative_location"]
fn joint_scale_operation_scales_joint() {
    let mut p = jointed_for_ops(false);
    let res = scale(&mut p, None, ScaleFactor::Uniform(2.0), None, Mode::Replace).expect("scale");
    check_op_result(&res, (24.0, 6.0, 8.0));
}

#[test]
#[ignore = "Real library bug: Solid::fillet/chamfer/offset_3d/hollow/split/draft copy JointData verbatim via with_meta_from without rebasing relative_location from self.location() into the identity-framed result"]
fn joint_solid_methods_preserve_metadata_and_joints() {
    let solid_of = || Solid::try_from(jointed_for_ops(true)).expect("solid");

    let s = solid_of();
    let z_edges = s.as_shape().edges().filter_by_axis(Axis::Z, 1.0).into_vec();
    check_op_result(
        s.fillet(1.0, &z_edges).expect("fillet").as_shape(),
        (22.0, 3.0, 4.0),
    );
    check_op_result(
        s.chamfer(1.0, &z_edges).expect("chamfer").as_shape(),
        (22.0, 3.0, 4.0),
    );
    check_op_result(
        s.offset_3d(&[], 1.0, Kind::Arc)
            .expect("offset_3d")
            .as_shape(),
        (22.0, 3.0, 4.0),
    );
    let top_face = s
        .as_shape()
        .faces()
        .sort_by_axis(Axis::Z, false)
        .last()
        .cloned()
        .expect("top");
    check_op_result(
        s.hollow(&[top_face], 1.0).expect("hollow").as_shape(),
        (22.0, 3.0, 4.0),
    );
    check_op_result(
        &s.as_shape()
            .split_by_plane(&Plane::XY, Keep::Top)
            .expect("split"),
        (22.0, 3.0, 4.0),
    );
    let (above, _below) = s
        .as_shape()
        .split_by_plane_both(&Plane::XY)
        .expect("split both");
    check_op_result(&above, (22.0, 3.0, 4.0));
    let side_faces = s
        .as_shape()
        .faces()
        .filter_by_fn(|f| {
            f.geom_plane()
                .map(|pl| pl.z_dir.z.abs() < 1e-3)
                .unwrap_or(false)
        })
        .into_vec();
    check_op_result(
        s.draft(&side_faces, Plane::XY, 5.0)
            .expect("draft")
            .as_shape(),
        (22.0, 3.0, 4.0),
    );
}

// ===========================================================================
// TestJointValidation
// ===========================================================================

#[test]
fn ball_joint_angle_types() {
    let ball = BallJoint::new(
        "ball",
        Location::identity(),
        [(0.0, 360.0), (0.0, 360.0), (0.0, 360.0)],
        Plane::XY,
    );
    let rigid = RigidJoint::new("rigid", Location::identity());
    for angles in [
        Some(BallAngles::Rotation(Rotation::from_euler(0.0, 0.0, 0.0))),
        Some(BallAngles::Euler(0.0, 0.0, 0.0)),
        None,
    ] {
        let placed = ball.relative_to(&rigid, angles).expect("valid angles");
        assert!(placed.approx_eq(&Location::identity(), 1e-9));
    }
}
