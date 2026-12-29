//! High-detail parametric Wheel + Tire + Tread + Spokes + Brake Rotor benchmark
//! for `Rust-build123D`, matching `../scad/wheel_assembly.scad` identically.
//!
//! Coordinate frame: Axle = Z, mid-plane = z = 0, outward face = +Z, brake side = -Z.

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use build123d::io::{
    export_gltf, export_step, export_stl, GltfExportOptions, StepExportOptions, StlExportOptions,
    StlFormat,
};
use build123d::prelude::*;
use build123d::viz::{write_html_preview, HtmlViewerOptions};
use serde::Serialize;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Detail {
    Standard,
    High,
}

impl Detail {
    fn label(self) -> &'static str {
        match self {
            Detail::Standard => "standard",
            Detail::High => "high",
        }
    }

    fn stl_deflection(self) -> (f64, f64) {
        match self {
            Detail::Standard => (0.15, 0.15),
            Detail::High => (0.05, 0.08),
        }
    }
}

#[derive(Serialize)]
struct Metrics {
    detail: String,
    brep_rim_ms: f64,
    brep_rotor_ms: f64,
    brep_tire_ms: f64,
    brep_total_ms: f64,
    stl_export_ms: f64,
    step_export_ms: f64,
    glb_export_ms: f64,
    html_export_ms: f64,
    rim_volume_mm3: f64,
    rotor_volume_mm3: f64,
    tire_volume_mm3: f64,
    total_volume_mm3: f64,
    rim_valid: bool,
    rotor_valid: bool,
    tire_valid: bool,
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    stl_path: String,
    stl_bytes: u64,
    step_path: Option<String>,
    glb_path: Option<String>,
    html_path: Option<String>,
}

fn revolve_rz_profile(pts_rz: &[(f64, f64)]) -> Result<Solid> {
    let pts_3d: Vec<(f64, f64, f64)> = pts_rz.iter().map(|&(r, z)| (r, 0.0, z)).collect();
    let face = Face::make_polygon(&pts_3d, None)?;
    Solid::revolve_from_face(&face, 360.0, Axis::Z)
}

fn tube_z(r_in: f64, r_out: f64, z_min: f64, z_max: f64) -> Result<Solid> {
    revolve_rz_profile(&[(r_in, z_min), (r_out, z_min), (r_out, z_max), (r_in, z_max)])
}

fn cyl_z(radius: f64, z_min: f64, z_max: f64) -> Result<Shape> {
    let s = Solid::make_cylinder(radius, z_max - z_min, 360.0)?;
    s.as_shape().translated((0.0, 0.0, z_min))
}

fn hex_prism_z(circum_r: f64, z_min: f64, z_max: f64) -> Result<Shape> {
    let pts: Vec<(f64, f64, f64)> = (0..6)
        .map(|m| {
            let a = (m as f64) * PI / 3.0;
            (circum_r * a.cos(), circum_r * a.sin(), z_min)
        })
        .collect();
    let face = Face::make_polygon(&pts, None)?;
    let solid = Solid::extrude_from_face(&face, (0.0, 0.0, z_max - z_min))?;
    Ok(solid.into())
}

fn spoke_solid(base_deg: f64, side: f64) -> Result<Shape> {
    let a0 = (base_deg + side * 4.0).to_radians();
    let a1 = (base_deg + side * 16.5).to_radians();
    let p0 = [23.0 * a0.cos(), 23.0 * a0.sin(), 16.0];
    let p1 = [61.5 * a1.cos(), 61.5 * a1.sin(), 29.5];
    let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let mid = [
        0.5 * (p0[0] + p1[0]),
        0.5 * (p0[1] + p1[1]),
        0.5 * (p0[2] + p1[2]),
    ];
    let yaw_deg = d[1].atan2(d[0]).to_degrees();
    let pitch_deg = (-d[2].atan2(d[0].hypot(d[1]))).to_degrees();

    let beam = Solid::make_box_centered(len + 4.0, 7.0, 10.5)?;
    let groove = Solid::make_box_centered(len - 4.0, 2.8, 3.2)?
        .as_shape()
        .translated((0.0, 0.0, 4.2))?;
    let cut_beam = beam.as_shape().cut(&groove)?;
    let pitched = cut_beam.rotated(Axis::Y, pitch_deg)?;
    let yawed = pitched.rotated(Axis::Z, yaw_deg)?;
    yawed.translated((mid[0], mid[1], mid[2]))
}

fn build_rim_assembly() -> Result<Shape> {
    let barrel_profile = [
        (59.0, -43.0),
        (76.0, -43.0),
        (76.0, -39.5),
        (71.0, -39.0),
        (71.0, -29.0),
        (72.2, -27.5),
        (71.0, -25.5),
        (63.0, -18.0),
        (63.0, 16.0),
        (71.0, 24.0),
        (72.2, 26.5),
        (71.0, 28.5),
        (71.0, 39.0),
        (76.0, 39.5),
        (76.0, 43.0),
        (68.0, 43.0),
        (65.0, 38.0),
        (59.0, 35.0),
    ];
    let barrel: Shape = revolve_rz_profile(&barrel_profile)?.into();

    let mut additions: Vec<Shape> = Vec::with_capacity(34);
    // Hub cylinder, front frustum cone, center cap
    additions.push(cyl_z(27.0, -16.0, 24.0)?);
    additions.push(
        Solid::make_cone(27.0, 22.0, 6.0, 360.0)?
            .as_shape()
            .translated((0.0, 0.0, 24.0))?,
    );
    additions.push(cyl_z(15.0, 20.0, 31.5)?);

    // 10 sculpted split Y-spokes
    for i in 0..5 {
        let base = (i as f64) * 72.0 + 36.0;
        additions.push(spoke_solid(base, -1.0)?);
        additions.push(spoke_solid(base, 1.0)?);
    }

    // 20 perimeter beadlock bolts
    for k in 0..20 {
        let ang = (k as f64) * 18.0;
        let bolt = cyl_z(1.8, 41.5, 45.2)?
            .translated((71.8, 0.0, 0.0))?
            .rotated(Axis::Z, ang)?;
        additions.push(bolt);
    }

    // Valve stem along +X at theta = 0, z = +26
    let valve = Solid::make_cylinder(2.2, 17.0, 360.0)?
        .as_shape()
        .rotated(Axis::Y, 90.0)?
        .translated((46.0, 0.0, 26.0))?;
    additions.push(valve);

    let rim_raw = barrel.fuse_many(&additions)?;

    let mut cutters: Vec<Shape> = Vec::with_capacity(17);
    // Axle bore
    cutters.push(cyl_z(11.0, -18.0, 22.0)?);
    // Center cap trim groove
    cutters.push(tube_z(11.5, 14.0, 29.8, 32.5)?.into());
    // 5 lug through-holes + 5 counterbores
    for i in 0..5 {
        let ang = (i as f64) * 72.0;
        cutters.push(
            cyl_z(3.0, -18.0, 32.0)?
                .translated((20.5, 0.0, 0.0))?
                .rotated(Axis::Z, ang)?,
        );
        cutters.push(
            cyl_z(5.4, 12.0, 32.0)?
                .translated((20.5, 0.0, 0.0))?
                .rotated(Axis::Z, ang)?,
        );
    }
    // 5 rear weight-reduction pockets
    for i in 0..5 {
        let ang = (i as f64) * 72.0 + 36.0;
        cutters.push(
            cyl_z(4.5, -17.5, -5.0)?
                .translated((19.5, 0.0, 0.0))?
                .rotated(Axis::Z, ang)?,
        );
    }

    let rim_machined = rim_raw.cut_many(&cutters)?;

    // 5 hex-head lug bolts seated in counterbores
    let mut bolts: Vec<Shape> = Vec::with_capacity(5);
    for i in 0..5 {
        let ang = (i as f64) * 72.0;
        let bolt = hex_prism_z(4.4, 11.5, 24.0)?
            .translated((20.5, 0.0, 0.0))?
            .rotated(Axis::Z, ang)?;
        bolts.push(bolt);
    }
    let mut rim = rim_machined.fuse_many(&bolts)?;
    rim.label = "rim_alloy".to_string();
    rim.color = Some(Color::from_rgb(0.74, 0.77, 0.82));
    Ok(rim)
}

fn build_brake_rotor() -> Result<Shape> {
    let ring: Shape = tube_z(29.0, 54.0, -29.0, -23.0)?.into();
    let hat: Shape = tube_z(14.0, 31.0, -29.0, -15.5)?.into();
    let body = ring.fuse(&hat)?;

    let mut cutters: Vec<Shape> = Vec::with_capacity(48);
    let radii = [35.0, 41.5, 48.0];
    for k in 0..12 {
        for (j, &r) in radii.iter().enumerate() {
            let ang = (k as f64) * 30.0 + (j as f64) * 5.0;
            let hole = cyl_z(2.0, -31.0, -21.0)?
                .translated((r, 0.0, 0.0))?
                .rotated(Axis::Z, ang)?;
            cutters.push(hole);
        }
    }
    for k in 0..12 {
        let ang = (k as f64) * 30.0 + 15.0;
        let slot = Solid::make_box_centered(16.0, 1.8, 2.4)?
            .as_shape()
            .translated((41.5, 0.0, -23.0))?
            .rotated(Axis::Z, ang)?;
        cutters.push(slot);
    }

    let mut rotor = body.cut_many(&cutters)?;
    rotor.label = "brake_rotor".to_string();
    rotor.color = Some(Color::from_rgb(0.52, 0.54, 0.58));
    Ok(rotor)
}

fn build_tire_assembly() -> Result<Shape> {
    let carcass_profile = [
        (71.0, -38.5),
        (78.0, -43.5),
        (88.0, -46.0),
        (97.5, -45.5),
        (102.5, -42.5),
        (104.5, -38.0),
        (104.5, 38.0),
        (102.5, 42.5),
        (97.5, 45.5),
        (88.0, 46.0),
        (78.0, 43.5),
        (71.0, 38.5),
        (71.0, 31.0),
        (77.0, 34.0),
        (87.0, 36.5),
        (94.5, 35.0),
        (96.5, 28.0),
        (96.5, -28.0),
        (94.5, -35.0),
        (87.0, -36.5),
        (77.0, -34.0),
        (71.0, -31.0),
    ];
    let carcass: Shape = revolve_rz_profile(&carcass_profile)?.into();

    // 3 circumferential water-evacuation grooves
    let mut groove_cutters: Vec<Shape> = Vec::with_capacity(3);
    for zc in [-17.5_f64, 0.0, 17.5] {
        groove_cutters.push(tube_z(101.8, 113.0, zc - 2.3, zc + 2.3)?.into());
    }
    let grooved = carcass.cut_many(&groove_cutters)?;

    // Canonical crown envelope for intersecting a single 6-block pitch
    let crown_profile = [
        (98.0, -42.5),
        (104.5, -42.5),
        (109.2, -34.0),
        (110.0, 0.0),
        (109.2, 34.0),
        (104.5, 42.5),
        (98.0, 42.5),
    ];
    let crown: Shape = revolve_rz_profile(&crown_profile)?.into();

    // Build 6 canonical tread blocks and clip each against the crown envelope
    let mut raw_pitch: Vec<Shape> = Vec::with_capacity(6);
    for s in [-1.0_f64, 1.0] {
        raw_pitch.push(
            Solid::make_box_centered(9.5, 3.4, 20.5)?
                .as_shape()
                .rotated(Axis::X, 24.0)?
                .translated((107.25, s * 2.5, 30.6))?,
        );
    }
    for s in [-1.0_f64, 1.0] {
        raw_pitch.push(
            Solid::make_box_centered(9.5, 3.4, 20.5)?
                .as_shape()
                .rotated(Axis::X, -24.0)?
                .translated((107.25, s * 2.5, -30.6))?
                .rotated(Axis::Z, 5.0)?,
        );
    }
    raw_pitch.push(
        Solid::make_box_centered(9.5, 6.8, 11.6)?
            .as_shape()
            .rotated(Axis::X, 18.0)?
            .translated((107.25, 0.0, 8.7))?,
    );
    raw_pitch.push(
        Solid::make_box_centered(9.5, 6.8, 11.6)?
            .as_shape()
            .rotated(Axis::X, -18.0)?
            .translated((107.25, 0.0, -8.7))?
            .rotated(Axis::Z, 5.0)?,
    );

    let mut crowned_pitch: Vec<Shape> = Vec::with_capacity(6);
    for blk in raw_pitch {
        crowned_pitch.push(blk.intersect(&crown)?);
    }

    // 48 sidewall traction buttresses (24 per side)
    let mut additions: Vec<Shape> = Vec::with_capacity(48 + 36 * 6);
    for side in [-1.0_f64, 1.0] {
        for k in 0..24 {
            let b = Solid::make_box_centered(11.0, 4.5, 3.8)?
                .as_shape()
                .translated((97.0, 0.0, side * 44.0))?
                .rotated(Axis::Z, (k as f64) * 15.0)?;
            additions.push(b);
        }
    }

    // 216 crowned directional split-sipe tread blocks (36 x 6)
    for k in 0..36 {
        let ang = (k as f64) * 10.0;
        for blk in &crowned_pitch {
            additions.push(blk.rotated(Axis::Z, ang)?);
        }
    }

    let mut tire = grooved.fuse_many(&additions)?;
    tire.label = "tire_rubber".to_string();
    tire.color = Some(Color::from_rgb(0.14, 0.14, 0.15));
    Ok(tire)
}

fn parse_args() -> (Detail, PathBuf, bool) {
    let mut detail = Detail::High;
    let mut out_dir = PathBuf::from("../output");
    let mut skip_extra = false;

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--detail" => {
                i += 1;
                if i < args.len() {
                    detail = match args[i].as_str() {
                        "standard" => Detail::Standard,
                        "high" => Detail::High,
                        other => panic!("unknown --detail value: {other}"),
                    };
                }
            }
            "--out-dir" => {
                i += 1;
                if i < args.len() {
                    out_dir = PathBuf::from(&args[i]);
                }
            }
            "--skip-extra" => skip_extra = true,
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }
    (detail, out_dir, skip_extra)
}

fn main() -> Result<()> {
    let (detail, out_dir, skip_extra) = parse_args();
    fs::create_dir_all(&out_dir)?;

    let t_total = Instant::now();

    let t_rim = Instant::now();
    let rim = build_rim_assembly()?;
    let brep_rim_ms = t_rim.elapsed().as_secs_f64() * 1000.0;

    let t_rotor = Instant::now();
    let rotor = build_brake_rotor()?;
    let brep_rotor_ms = t_rotor.elapsed().as_secs_f64() * 1000.0;

    let t_tire = Instant::now();
    let tire = build_tire_assembly()?;
    let brep_tire_ms = t_tire.elapsed().as_secs_f64() * 1000.0;

    let brep_total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let rim_valid = rim.is_valid();
    let rotor_valid = rotor.is_valid();
    let tire_valid = tire.is_valid();
    let rim_vol = rim.volume();
    let rotor_vol = rotor.volume();
    let tire_vol = tire.volume();
    let total_vol = rim_vol + rotor_vol + tire_vol;

    let assembly: Shape = Compound::from_shapes([rim, rotor, tire])?.into();
    let bb = assembly.bounding_box()?;

    let (lin_def, ang_def) = detail.stl_deflection();
    let stl_path = out_dir.join(format!("rust_wheel_{}.stl", detail.label()));
    let stl_opts = StlExportOptions {
        format: StlFormat::Binary,
        linear_deflection: lin_def,
        angular_deflection: ang_def,
        relative: false,
    };
    let t_stl = Instant::now();
    export_stl(&assembly, &stl_path, &stl_opts)?;
    let stl_export_ms = t_stl.elapsed().as_secs_f64() * 1000.0;
    let stl_bytes = fs::metadata(&stl_path)?.len();

    let mut step_export_ms = 0.0;
    let mut glb_export_ms = 0.0;
    let mut html_export_ms = 0.0;
    let mut step_path_opt = None;
    let mut glb_path_opt = None;
    let mut html_path_opt = None;

    if !skip_extra {
        let step_path = out_dir.join(format!("rust_wheel_{}.step", detail.label()));
        let t_step = Instant::now();
        export_step(&assembly, &step_path, &StepExportOptions::default())?;
        step_export_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        step_path_opt = step_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());

        let glb_path = out_dir.join(format!("rust_wheel_{}.glb", detail.label()));
        let glb_opts = GltfExportOptions {
            binary: true,
            linear_deflection: 0.1,
            angular_deflection: 0.12,
            ..Default::default()
        };
        let t_glb = Instant::now();
        export_gltf(&assembly, &glb_path, &glb_opts)?;
        glb_export_ms = t_glb.elapsed().as_secs_f64() * 1000.0;
        glb_path_opt = glb_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());

        let html_path = out_dir.join("rust_wheel_preview.html");
        let t_html = Instant::now();
        write_html_preview(&assembly, &html_path, &HtmlViewerOptions::default())?;
        html_export_ms = t_html.elapsed().as_secs_f64() * 1000.0;
        html_path_opt = html_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());
    }

    let metrics = Metrics {
        detail: detail.label().to_string(),
        brep_rim_ms,
        brep_rotor_ms,
        brep_tire_ms,
        brep_total_ms,
        stl_export_ms,
        step_export_ms,
        glb_export_ms,
        html_export_ms,
        rim_volume_mm3: rim_vol,
        rotor_volume_mm3: rotor_vol,
        tire_volume_mm3: tire_vol,
        total_volume_mm3: total_vol,
        rim_valid,
        rotor_valid,
        tire_valid,
        bbox_min: [bb.xmin, bb.ymin, bb.zmin],
        bbox_max: [bb.xmax, bb.ymax, bb.zmax],
        stl_path: stl_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        stl_bytes,
        step_path: step_path_opt,
        glb_path: glb_path_opt,
        html_path: html_path_opt,
    };

    let json_path = out_dir.join(format!("rust_metrics_{}.json", detail.label()));
    fs::write(&json_path, serde_json::to_string_pretty(&metrics).unwrap())?;

    println!(
        "[rust/{}] B-Rep: {:.1} ms (rim={:.1}, rotor={:.1}, tire={:.1}) | STL: {:.1} ms ({} bytes)",
        metrics.detail,
        brep_total_ms,
        brep_rim_ms,
        brep_rotor_ms,
        brep_tire_ms,
        stl_export_ms,
        stl_bytes
    );
    println!(
        "[rust/{}] Volumes (mm^3): rim={:.2}, rotor={:.2}, tire={:.2}, total={:.2} | valid=({},{},{})",
        metrics.detail, rim_vol, rotor_vol, tire_vol, total_vol, rim_valid, rotor_valid, tire_valid
    );
    println!(
        "[rust/{}] BBox: [{:.2}, {:.2}, {:.2}] .. [{:.2}, {:.2}, {:.2}]",
        metrics.detail, bb.xmin, bb.ymin, bb.zmin, bb.xmax, bb.ymax, bb.zmax
    );
    if !skip_extra {
        println!(
            "[rust/{}] Extra exports: STEP={:.1} ms, GLB={:.1} ms, HTML={:.1} ms",
            metrics.detail, step_export_ms, glb_export_ms, html_export_ms
        );
    }

    Ok(())
}
