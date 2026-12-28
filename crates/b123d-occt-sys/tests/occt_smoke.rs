//! Gate 0 integration tests for `b123d-occt-sys` against OCCT 8.0.2.

use std::f64::consts::PI;
use std::thread;

use b123d_occt_sys::{
    brep_algo::{
        ffi::{brep_common, brep_cut, brep_fuse, BoolOpOptions},
        AlgoResult,
    },
    brep_builder::{make_box, make_cylinder, shape_is_valid, transform_shape},
    common::{occt_version_string, shape_deep_copy, shape_is_null, test_throw_standard_failure},
    fillet_offset::ffi::fillet_constant,
    gp::gp_trsf_from_translation,
    hlr_extrema::ffi::mesh_incremental,
    shape_clean_gordon::shape_unify_same_domain,
    topo_ds::{
        compound_nb_children, shape_bounding_box, shape_explore, shape_type, shape_volume_props,
    },
    xcaf_io::ffi::{
        bin_read_bytes, bin_write_bytes, brep_read_bytes, brep_write_bytes, step_read_file,
        step_write_file, stl_read_file, stl_write_file, xcaf_doc_add_shape, xcaf_doc_create,
        xcaf_doc_get_one_shape, StepReadOptions, StepWriteOptions,
    },
};

const TOPABS_EDGE: i32 = 6;
const TOPABS_FACE: i32 = 4;
const TOPABS_SHAPE: i32 = 8;

fn default_bool_opts() -> BoolOpOptions {
    BoolOpOptions {
        fuzzy_value: 0.0,
        parallel: false,
        non_destructive: true,
        glue_mode: 0,
        simplify_result: false,
        fill_history: true,
        check_inverted: true,
    }
}

#[test]
fn gate0_occt_version_is_8_0_2() {
    let ver = occt_version_string();
    println!("OCCT runtime version: {ver}");
    assert_eq!(ver, "8.0.2");
}

#[test]
fn gate0_primitives_booleans_volume_and_bbox() {
    let bx = make_box(20.0, 10.0, 5.0).expect("make_box");
    assert!(shape_is_valid(&bx));
    let bx_props = shape_volume_props(&bx).expect("box volume");
    assert!(
        (bx_props.mass - 1000.0).abs() < 1e-6,
        "got {}",
        bx_props.mass
    );
    assert!((bx_props.center_of_mass[0] - 10.0).abs() < 1e-6);
    assert!((bx_props.center_of_mass[1] - 5.0).abs() < 1e-6);
    assert!((bx_props.center_of_mass[2] - 2.5).abs() < 1e-6);

    let bb = shape_bounding_box(&bx, true, 0.0).expect("bbox");
    assert!(!bb.is_void);
    assert!((bb.xmin - 0.0).abs() < 1e-6);
    assert!((bb.xmax - 20.0).abs() < 1e-6);
    assert!((bb.ymax - 10.0).abs() < 1e-6);
    assert!((bb.zmax - 5.0).abs() < 1e-6);

    // Drill a through-hole cylinder of radius 2 centered at (10, 5, 0)
    let cyl = make_cylinder(2.0, 5.0, 2.0 * PI).expect("make_cylinder");
    let t = gp_trsf_from_translation(10.0, 5.0, 0.0);
    let moved_cyl = transform_shape(&cyl, &t.m, true).expect("transform cyl");

    let opts = default_bool_opts();
    let cut_res = AlgoResult::from_raw(brep_cut(&bx, &moved_cyl, &opts).expect("brep_cut"));
    let cut_shape = cut_res.shape;
    assert!(!shape_is_null(&cut_shape));
    assert!(shape_is_valid(&cut_shape));
    let expected_cut_vol = 1000.0 - PI * 4.0 * 5.0;
    let cut_vol = shape_volume_props(&cut_shape).expect("cut vol").mass;
    assert!(
        (cut_vol - expected_cut_vol).abs() < 1e-4,
        "expected {expected_cut_vol}, got {cut_vol}"
    );

    // Common equals the cylinder volume
    let common_res =
        AlgoResult::from_raw(brep_common(&bx, &moved_cyl, &opts).expect("brep_common"));
    let common_shape = common_res.shape;
    assert!(!shape_is_null(&common_shape));
    let common_vol = shape_volume_props(&common_shape).expect("common vol").mass;
    assert!(
        (common_vol - PI * 4.0 * 5.0).abs() < 1e-4,
        "got {common_vol}"
    );

    // Fuse two overlapping boxes
    let bx2 = transform_shape(&bx, &gp_trsf_from_translation(10.0, 0.0, 0.0).m, true)
        .expect("transform bx2");
    let fuse_res = AlgoResult::from_raw(brep_fuse(&bx, &bx2, &opts).expect("brep_fuse"));
    let fuse_shape = fuse_res.shape;
    assert!(!shape_is_null(&fuse_shape));
    let fuse_vol = shape_volume_props(&fuse_shape).expect("fuse vol").mass;
    assert!((fuse_vol - 1500.0).abs() < 1e-4, "got {fuse_vol}");
}

#[test]
fn gate0_fillet_and_unify_same_domain() {
    let bx = make_box(20.0, 10.0, 10.0).expect("make_box");
    let bx2 = transform_shape(&bx, &gp_trsf_from_translation(20.0, 0.0, 0.0).m, true)
        .expect("transform bx2");
    let fuse_res = AlgoResult::from_raw(brep_fuse(&bx, &bx2, &default_bool_opts()).expect("fuse"));
    let fused = fuse_res.shape;
    assert!(!shape_is_null(&fused));

    let faces_before = shape_explore(&fused, TOPABS_FACE, TOPABS_SHAPE).expect("faces before");
    let n_before = compound_nb_children(&faces_before);

    let unified = shape_unify_same_domain(&fused, true, true, true).expect("unify");
    let faces_after = shape_explore(&unified, TOPABS_FACE, TOPABS_SHAPE).expect("faces after");
    let n_after = compound_nb_children(&faces_after);
    println!("UnifySameDomain faces: {n_before} -> {n_after}");
    assert_eq!(n_after, 6, "two adjacent boxes should unify to 6 faces");

    let edges = shape_explore(&unified, TOPABS_EDGE, TOPABS_SHAPE).expect("edges");
    assert_eq!(compound_nb_children(&edges), 12);

    let fillet_res =
        AlgoResult::from_raw(fillet_constant(&unified, &edges, 1.0, 0).expect("fillet_constant"));
    let filleted = fillet_res.shape;
    assert!(!shape_is_null(&filleted));
    assert!(shape_is_valid(&filleted));
    let orig_vol = shape_volume_props(&unified).expect("orig vol").mass;
    let fil_vol = shape_volume_props(&filleted).expect("fil vol").mass;
    assert!(fil_vol < orig_vol && fil_vol > 0.0, "fil_vol={fil_vol}");
    println!("Fillet volume: {orig_vol:.3} -> {fil_vol:.3}");
}

#[test]
fn gate0_occt_exceptions_return_err_not_abort() {
    let err = test_throw_standard_failure("intentional test failure")
        .expect_err("expected Err from Standard_Failure");
    let msg = err.what();
    println!("Caught OCCT exception cleanly: {msg}");
    assert!(msg.contains("intentional test failure"));

    // Invalid dimensions should return Err
    assert!(make_box(0.0, 10.0, 10.0).is_err());
    assert!(make_cylinder(-1.0, 10.0, 2.0 * PI).is_err());
    assert!(make_cylinder(1.0, 10.0, 0.0).is_err());
}

#[test]
fn gate0_step_brep_stl_roundtrip() {
    let bx = make_box(12.0, 8.0, 4.0).expect("make_box");
    let expected_vol = 384.0;
    let tmp = std::env::temp_dir().join("b123d_gate0_roundtrip");
    std::fs::create_dir_all(&tmp).expect("mkdir");

    // 1. ASCII BREP in-memory bytes roundtrip
    let brep_bytes = brep_write_bytes(&bx, false, false, 0).expect("brep_write_bytes");
    assert!(!brep_bytes.is_empty());
    let brep_shape = brep_read_bytes(&brep_bytes).expect("brep_read_bytes");
    assert!(!shape_is_null(&brep_shape));
    assert!((shape_volume_props(&brep_shape).unwrap().mass - expected_vol).abs() < 1e-6);

    // 2. Binary BREP (BinTools) in-memory bytes roundtrip
    let bin_bytes = bin_write_bytes(&bx, false, false, 0).expect("bin_write_bytes");
    assert!(!bin_bytes.is_empty());
    let bin_shape = bin_read_bytes(&bin_bytes).expect("bin_read_bytes");
    assert!(!shape_is_null(&bin_shape));
    assert!((shape_volume_props(&bin_shape).unwrap().mass - expected_vol).abs() < 1e-6);

    // 3. STEP file roundtrip via XCAF doc
    let step_path = tmp.join("box.step");
    let step_str = step_path.to_str().unwrap();
    let mut doc = xcaf_doc_create(0.001, true).expect("xcaf_doc_create");
    xcaf_doc_add_shape(doc.pin_mut(), &bx, false).expect("xcaf_doc_add_shape");
    let w_opts = StepWriteOptions {
        schema: "AP214CD".to_string(),
        unit: "MM".to_string(),
        write_pcurves: true,
        precision_mode: 0,
        color_mode: true,
        name_mode: true,
        layer_mode: true,
        props_mode: true,
        header_name: "gate0".to_string(),
        header_timestamp: String::new(),
        originating_system: "build123d-rs".to_string(),
    };
    step_write_file(&doc, step_str, &w_opts).expect("step_write_file");
    let r_opts = StepReadOptions {
        color_mode: true,
        name_mode: true,
        layer_mode: true,
        props_mode: true,
    };
    let rdoc = step_read_file(step_str, &r_opts).expect("step_read_file");
    let step_shape = xcaf_doc_get_one_shape(&rdoc).expect("xcaf_doc_get_one_shape");
    assert!(!shape_is_null(&step_shape));
    assert!((shape_volume_props(&step_shape).unwrap().mass - expected_vol).abs() < 1e-5);

    // 4. STL file roundtrip (mesh first)
    let stl_path = tmp.join("box.stl");
    let stl_str = stl_path.to_str().unwrap();
    mesh_incremental(&bx, 0.05, false, 0.2, false).expect("mesh_incremental");
    stl_write_file(&bx, stl_str, false).expect("stl_write_file");
    let stl_shape = stl_read_file(stl_str).expect("stl_read_file");
    assert!(!shape_is_null(&stl_shape));
    assert!(shape_type(&stl_shape) >= 0);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gate0_multithreaded_occt_isolation() {
    let base = make_box(10.0, 10.0, 10.0).expect("make_box");
    let mut handles = Vec::new();
    for i in 0..8 {
        let copy = shape_deep_copy(&base).expect("deep_copy");
        handles.push(thread::spawn(move || {
            let cyl = make_cylinder(1.5, 10.0, 2.0 * PI).expect("cyl");
            let shifted = transform_shape(&cyl, &gp_trsf_from_translation(5.0, 5.0, 0.0).m, true)
                .expect("shift");
            let res =
                AlgoResult::from_raw(brep_cut(&copy, &shifted, &default_bool_opts()).expect("cut"));
            let out = res.shape;
            assert!(!shape_is_null(&out));
            let vol = shape_volume_props(&out).expect("vol").mass;
            let expected = 1000.0 - PI * 2.25 * 10.0;
            assert!(
                (vol - expected).abs() < 1e-4,
                "thread {i}: expected {expected}, got {vol}"
            );
        }));
    }
    for h in handles {
        h.join().expect("worker panicked");
    }
}
