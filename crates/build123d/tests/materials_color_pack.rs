//! Ported integration tests for:
//! - `build123d tests/test_materials.py`
//! - `build123d tests/test_direct_api/test_color.py`
//! - `build123d tests/test_pack.py`
//! - `build123d tests/test_build_enums.py`
//! - `build123d tests/test_benchmarks.py`

mod common;

use std::collections::HashSet;
use std::f64::consts::PI;
use std::str::FromStr;

use build123d::core::materials::{
    canonical_name, finishes, metals, plastics, resolve, srgb_to_linear, wood,
};
use build123d::core::pack_utils::pack2d;
use build123d::io::{export_gltf, MeshObject, Mesher};
use build123d::prelude::*;

use common::{
    assert_bbox_close, assert_close, assert_close_msg, assert_places, assert_vec_close, tmp_dir,
};

// ---------------------------------------------------------------------------
// Minimal pure-Rust JSON parser (avoids adding serde_json to build123d crate)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonVal>),
    Object(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::String(s) => Some(s),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Number(n) => Some(*n),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<JsonVal> {
        let mut p = Self {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(B123dError::invalid_argument(format!(
                "trailing JSON data at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<()> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(B123dError::invalid_argument(format!(
                "expected {:?} at byte {}, got {other:?}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::String),
            Some(b't') => self.parse_literal(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number().map(JsonVal::Number),
            other => Err(B123dError::invalid_argument(format!(
                "unexpected JSON token {other:?} at byte {}",
                self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(B123dError::invalid_argument(format!(
                "invalid JSON literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.peek().ok_or_else(|| {
                        B123dError::invalid_argument("unterminated JSON escape sequence")
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(B123dError::invalid_argument(
                                    "truncated unicode escape",
                                ));
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| B123dError::invalid_argument("bad unicode escape"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| B123dError::invalid_argument("bad unicode hex"))?;
                            self.pos += 4;
                            let ch = char::from_u32(code).ok_or_else(|| {
                                B123dError::invalid_argument("invalid unicode scalar")
                            })?;
                            out.push(ch);
                        }
                        other => {
                            return Err(B123dError::invalid_argument(format!(
                                "invalid JSON escape \\{}",
                                other as char
                            )));
                        }
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err(B123dError::invalid_argument("unterminated JSON string"))
    }

    fn parse_number(&mut self) -> Result<f64> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| B123dError::invalid_argument("invalid JSON number"))?;
        s.parse::<f64>()
            .map_err(|_| B123dError::invalid_argument(format!("invalid JSON number {s:?}")))
    }

    fn parse_array(&mut self) -> Result<JsonVal> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Array(items));
                }
                other => {
                    return Err(B123dError::invalid_argument(format!(
                        "expected ',' or ']' in JSON array, got {other:?}"
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Object(entries));
                }
                other => {
                    return Err(B123dError::invalid_argument(format!(
                        "expected ',' or '}}' in JSON object, got {other:?}"
                    )));
                }
            }
        }
    }
}

// ===========================================================================
// 1. test_materials.py
// ===========================================================================

const BOX_VOLUME: f64 = 10.0 * 20.0 * 30.0; // 6000.0
const SPHERE_VOLUME: f64 = 4.0 / 3.0 * PI * 1000.0; // ~4188.79

/// Independent unit conversion cross-check matching upstream `expected_mass`.
fn expected_mass(volume: f64, density_kg_m3: f64, length_unit: &str, mass_unit: &str) -> f64 {
    let m_per_unit: f64 = match length_unit {
        "mm" => 0.001,
        "m" => 1.0,
        "in" => 0.0254,
        other => panic!("unexpected length unit {other}"),
    };
    let kg_per_unit = match mass_unit {
        "g" => 0.001,
        "kg" => 1.0,
        "lb" => G_PER_LB / 1000.0,
        other => panic!("unexpected mass unit {other}"),
    };
    let density = density_kg_m3 * m_per_unit.powi(3) / kg_per_unit;
    volume * density
}

fn make_box_solid(dx: f64, dy: f64, dz: f64) -> Solid {
    Solid::make_box(dx, dy, dz).expect("make_box")
}

fn make_sphere_solid(radius: f64) -> Solid {
    Solid::make_sphere(radius, 360.0).expect("make_sphere")
}

#[test]
fn material_mass_volume_mm() {
    let bx = make_box_solid(10.0, 20.0, 30.0);
    let sp = make_sphere_solid(10.0);
    assert_places(bx.as_shape().volume(), BOX_VOLUME, 6);
    assert_places(sp.as_shape().volume(), SPHERE_VOLUME, 6);
}

#[test]
fn material_mass_default_g_mm() {
    let brass = metals::brass();
    let walnut = wood::walnut();
    let bx = make_box_solid(10.0, 20.0, 30.0);
    let sp = make_sphere_solid(10.0);

    let box_mass = bx.as_shape().mass(&brass).expect("box mass");
    let sphere_mass = sp.as_shape().mass(&walnut).expect("sphere mass");

    assert_places(
        box_mass,
        expected_mass(BOX_VOLUME, brass.density(), "mm", "g"),
        6,
    );
    assert_places(
        sphere_mass,
        expected_mass(SPHERE_VOLUME, walnut.density(), "mm", "g"),
        6,
    );
}

#[test]
fn material_mass_kg_m() {
    let brass = metals::brass();
    let walnut = wood::walnut();
    let bx = make_box_solid(10.0, 20.0, 30.0);
    let sp = make_sphere_solid(10.0);

    let box_mass = bx
        .mass_with_material(&brass, Unit::M, Unit::Kg)
        .expect("box mass kg");
    let sphere_mass = sp
        .mass_with_material(&walnut, Unit::M, Unit::Kg)
        .expect("sphere mass kg");

    assert_places(
        box_mass,
        expected_mass(BOX_VOLUME, brass.density(), "m", "kg"),
        6,
    );
    assert_places(
        sphere_mass,
        expected_mass(SPHERE_VOLUME, walnut.density(), "m", "kg"),
        6,
    );
}

#[test]
fn material_mass_lb_in() {
    let brass = metals::brass();
    let walnut = wood::walnut();
    let bx = make_box_solid(10.0, 20.0, 30.0);
    let sp = make_sphere_solid(10.0);

    let box_mass = bx
        .mass_with_material(&brass, Unit::In, Unit::Lb)
        .expect("box mass lb");
    let sphere_mass = sp
        .mass_with_material(&walnut, Unit::In, Unit::Lb)
        .expect("sphere mass lb");

    assert_places(
        box_mass,
        expected_mass(BOX_VOLUME, brass.density(), "in", "lb"),
        6,
    );
    assert_places(
        sphere_mass,
        expected_mass(SPHERE_VOLUME, walnut.density(), "in", "lb"),
        6,
    );
}

#[test]
fn material_mass_shell_equals_solid() {
    let brass = metals::brass();
    let bx = make_box_solid(10.0, 20.0, 30.0);
    let shell = bx.as_shape().shell().expect("box shell");
    let shell_mass = shell.as_shape().mass(&brass).expect("shell mass");
    assert_places(
        shell_mass,
        expected_mass(BOX_VOLUME, brass.density(), "mm", "g"),
        6,
    );
}

#[test]
fn material_finish_does_not_change_mass() {
    let brass = metals::brass();
    let brushed = brass.clone().apply_finish(finishes::brushed());
    let bx = make_box_solid(10.0, 20.0, 30.0);
    let mass = bx.as_shape().mass(&brushed).expect("brushed mass");
    assert_places(
        mass,
        expected_mass(BOX_VOLUME, brass.density(), "mm", "g"),
        6,
    );
}

#[test]
fn material_custom_density_and_zero_density() {
    let bx = make_box_solid(10.0, 20.0, 30.0);
    let alloy = metals::custom_metal("myalloy", 1234.0).expect("custom metal");
    assert_places(
        bx.as_shape().mass(&alloy).expect("custom mass"),
        expected_mass(BOX_VOLUME, 1234.0, "mm", "g"),
        6,
    );

    let unit_box = make_box_solid(1.0, 1.0, 1.0);
    let zero_brass = metals::brass().with_density(0.0).expect("zero density");
    assert_places(
        unit_box.as_shape().mass(&zero_brass).expect("zero mass"),
        0.0,
        6,
    );
}

#[test]
#[ignore = "Rust Shape::mass takes &FinishedMaterial at compile time (no untyped ValueError/TypeError)"]
fn material_no_material_and_invalid_type_python_only() {}

#[test]
fn material_properties_metal_wood_plastic_pbr_custom() {
    let brass = metals::brass();
    assert_eq!(brass.material.density, 8500.0);

    let tensile = brass
        .material
        .tensile_strength
        .expect("brass tensile_strength");
    assert!(tensile.min <= tensile.max);
    let modulus = brass
        .material
        .modulus_of_elasticity
        .expect("brass modulus_of_elasticity");
    assert!(modulus.min <= modulus.max);
    let melt = brass
        .material
        .melting_temperature
        .expect("brass melting_temperature");
    assert!(melt.min <= melt.max);

    let walnut = wood::walnut();
    assert_eq!(walnut.material.density, 640.0);

    let pc = plastics::pc();
    assert_eq!(pc.material.density, 1200.0);
    assert!(pc.material.glass_transition_temperature.is_some());

    assert_eq!(brass.pbr.color().len(), 3);
    assert_eq!(brass.pbr.metalness(), 1.0);
    assert_eq!(brass.pbr.roughness, 0.0);

    let custom = metals::custom_metal("myalloy", 1234.0).expect("custom metal");
    assert_eq!(custom.material.density, 1234.0);
    assert_eq!(custom.material.name, "myalloy");
}

#[test]
fn material_by_name_resolution_and_normalization() {
    let brass_by_name = resolve("brass").expect("resolve brass");
    let brass_factory = metals::brass();
    assert_eq!(canonical_name(&brass_by_name), "Brass_C360_HALF_HARD");
    assert_eq!(
        canonical_name(&brass_by_name),
        canonical_name(&brass_factory)
    );
    assert_eq!(brass_by_name.density(), brass_factory.density());

    let bx = make_box_solid(10.0, 20.0, 30.0);
    assert_places(
        bx.as_shape().mass(&brass_by_name).expect("mass by name"),
        bx.as_shape().mass(&brass_factory).expect("mass by factory"),
        6,
    );

    for name in [
        "brass",
        "Brass",
        "BRASS",
        "brass_c360_half_hard",
        "Brass-C360-half hard",
    ] {
        let resolved = resolve(name).expect(name);
        assert_eq!(canonical_name(&resolved), "Brass_C360_HALF_HARD");
    }

    assert_eq!(
        canonical_name(&resolve("walnut").expect("walnut")),
        "Hardwood_WALNUT"
    );
    assert_eq!(
        canonical_name(&resolve("alu_g6061_t6").expect("alu_g6061_t6")),
        "Alu_G6061_T6"
    );
}

#[test]
fn material_by_name_fresh_instance_color_and_unknown() {
    let mut first = Shape::from(make_box_solid(1.0, 1.0, 1.0));
    first.set_material("brass").expect("set first");
    let mut second = Shape::from(make_box_solid(1.0, 1.0, 1.0));
    second.set_material("brass").expect("set second");

    first.material.as_mut().expect("first mat").scale = [2.0, 2.0];
    assert_eq!(
        second.material.as_ref().expect("second mat").scale,
        [1.0, 1.0]
    );

    let expected = second
        .material
        .as_ref()
        .expect("second mat")
        .pbr
        .interpolate_color();
    let got = second.color.expect("material sets color");
    assert_places(got.r, expected[0], 6);
    assert_places(got.g, expected[1], 6);
    assert_places(got.b, expected[2], 6);
    assert_places(got.a, expected[3], 6);

    let mut third = Shape::from(make_box_solid(1.0, 1.0, 1.0));
    assert!(third.set_material("unobtainium").is_err());
    assert!(resolve("unobtainium").is_err());
}

fn bound_pbr_material(gltf: &JsonVal) -> &JsonVal {
    let nodes = gltf
        .get("nodes")
        .and_then(JsonVal::as_array)
        .expect("nodes array");
    let mesh_idx = nodes[0]
        .get("mesh")
        .and_then(JsonVal::as_f64)
        .expect("node mesh index") as usize;
    let meshes = gltf
        .get("meshes")
        .and_then(JsonVal::as_array)
        .expect("meshes array");
    let mat_idx = meshes[mesh_idx]
        .get("primitives")
        .and_then(JsonVal::as_array)
        .and_then(|arr| arr.first())
        .and_then(|prim| prim.get("material"))
        .and_then(JsonVal::as_f64)
        .expect("primitive material index") as usize;
    let mats = gltf
        .get("materials")
        .and_then(JsonVal::as_array)
        .expect("materials array");
    mats[mat_idx]
        .get("pbrMetallicRoughness")
        .expect("pbrMetallicRoughness")
}

#[test]
fn material_gltf_and_glb_export_pbr_values() {
    let dir = tmp_dir("materials_gltf");
    let gltf_path = dir.join("test.gltf");
    let bin_path = dir.join("test.bin");

    let brass = metals::brass();
    let mut bx = Shape::from(make_box_solid(10.0, 20.0, 30.0));
    bx.set_label("brass_box");
    bx.set_material(brass.clone()).expect("set brass");

    // ASCII .gltf + .bin
    export_gltf(&bx, &gltf_path, &GltfExportOptions::default()).expect("export gltf");
    assert!(gltf_path.exists());
    assert!(bin_path.exists());

    let gltf_text = std::fs::read_to_string(&gltf_path).expect("read gltf");
    let gltf = JsonParser::parse(&gltf_text).expect("valid gltf json");

    let node_name = gltf
        .get("nodes")
        .and_then(JsonVal::as_array)
        .and_then(|arr| arr.first())
        .and_then(|n| n.get("name"))
        .and_then(JsonVal::as_str)
        .expect("node name");
    assert_eq!(node_name, "brass_box");

    // Resolve the material actually bound to the node's mesh primitive
    // (inject_gltf_materials_json appends the PBR material and rebinds primitives).
    let pbr = bound_pbr_material(&gltf);
    let metallic = pbr
        .get("metallicFactor")
        .and_then(JsonVal::as_f64)
        .unwrap_or(1.0);
    let roughness = pbr
        .get("roughnessFactor")
        .and_then(JsonVal::as_f64)
        .unwrap_or(1.0);
    assert_close(metallic, brass.pbr.metalness(), 1e-6);
    assert_close(roughness, brass.pbr.roughness, 1e-6);

    let base_color = pbr
        .get("baseColorFactor")
        .and_then(JsonVal::as_array)
        .expect("baseColorFactor");
    assert_eq!(base_color.len(), 4);
    // Rust gltf_json stores baseColorFactor as f32.
    for (idx, srgb) in brass.pbr.color().iter().enumerate() {
        assert_close(
            base_color[idx].as_f64().expect("color channel"),
            srgb_to_linear(*srgb),
            1e-6,
        );
    }
    assert_close(base_color[3].as_f64().expect("alpha"), 1.0, 1e-6);

    // Binary .glb (single file, no companion .bin created by this call)
    let dir_glb = tmp_dir("materials_glb");
    let glb_only = dir_glb.join("test.glb");
    let glb_bin_sibling = dir_glb.join("test.bin");
    export_gltf(
        &bx,
        &glb_only,
        &GltfExportOptions {
            binary: true,
            ..Default::default()
        },
    )
    .expect("export glb");
    assert!(glb_only.exists());
    assert!(!glb_bin_sibling.exists());

    // Validate GLB header + embedded JSON PBR values (RWGltf_CafReader is not wrapped in occt-sys).
    let raw = std::fs::read(&glb_only).expect("read glb");
    assert!(raw.len() > 20);
    assert_eq!(
        u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        0x4654_6C67 // "glTF"
    );
    let json_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let json_type = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
    assert_eq!(json_type, 0x4E4F_534A); // "JSON"
    let json_str = std::str::from_utf8(&raw[20..20 + json_len]).expect("glb json utf8");
    let glb_json = JsonParser::parse(json_str).expect("valid glb json chunk");
    let glb_pbr = bound_pbr_material(&glb_json);
    assert_close(
        glb_pbr
            .get("metallicFactor")
            .and_then(JsonVal::as_f64)
            .unwrap_or(1.0),
        brass.pbr.metalness(),
        1e-6,
    );
    assert_close(
        glb_pbr
            .get("roughnessFactor")
            .and_then(JsonVal::as_f64)
            .unwrap_or(1.0),
        brass.pbr.roughness,
        1e-6,
    );
    let glb_color = glb_pbr
        .get("baseColorFactor")
        .and_then(JsonVal::as_array)
        .expect("glb baseColorFactor");
    for (idx, srgb) in brass.pbr.color().iter().enumerate() {
        assert_close(
            glb_color[idx].as_f64().expect("glb channel"),
            srgb_to_linear(*srgb),
            1e-6,
        );
    }
    assert_close(glb_color[3].as_f64().expect("glb alpha"), 1.0, 1e-6);
}

#[test]
fn material_texture_transforms_and_pbr_guard() {
    let fm_default = metals::brass();
    assert_eq!(fm_default.scale, [1.0, 1.0]);
    assert_eq!(fm_default.rotation, 0.0);

    let fm = FinishedMaterial::try_new(
        metals::brass().material,
        None,
        None,
        Some([2.0, 3.0]),
        Some(45.0),
    )
    .expect("try_new with transforms");
    assert_eq!(fm.scale, [2.0, 3.0]);
    assert_eq!(fm.rotation, 45.0);

    let fm_display = FinishedMaterial::try_new(
        metals::brass().material,
        None,
        None,
        Some([2.0, 2.0]),
        Some(30.0),
    )
    .expect("try_new for display");
    let r = fm_display.to_string();
    assert!(r.contains("scale=(2.0, 2.0)"), "unexpected display: {r}");
    assert!(r.contains("rotation=30.0"), "unexpected display: {r}");

    // pbr override cannot be combined with scale or rotation
    let brass = metals::brass();
    assert!(FinishedMaterial::try_new(
        brass.material.clone(),
        None,
        Some(brass.pbr.clone()),
        Some([2.0, 2.0]),
        None,
    )
    .is_err());
    assert!(fm_display.with_pbr_override(brass.pbr).is_err());
}

fn assembly_mass(shape: &Shape, inherited: Option<&FinishedMaterial>) -> f64 {
    let effective = shape.material.as_ref().or(inherited);
    if !shape.children.is_empty() {
        shape
            .children
            .iter()
            .map(|c| assembly_mass(c, effective))
            .sum()
    } else if let Some(mat) = effective {
        shape.mass(mat).expect("leaf mass")
    } else {
        panic!("leaf shape missing material")
    }
}

#[test]
fn material_assembly_mass_and_inheritance() {
    let brass = metals::brass();
    let walnut = wood::walnut();

    let mut brass_block = Shape::from(make_box_solid(10.0, 10.0, 10.0));
    brass_block.set_material(brass.clone()).expect("brass");
    let mut walnut_block = Shape::from(make_box_solid(10.0, 10.0, 10.0));
    walnut_block.set_material(walnut.clone()).expect("walnut");
    let expected =
        brass_block.mass(&brass).expect("brass mass") + walnut_block.mass(&walnut).expect("w mass");

    // Children keep their own materials
    let assembly = Compound::new()
        .with_label("assembly")
        .with_children(vec![brass_block.clone(), walnut_block.clone()])
        .expect("assembly");
    assert_places(assembly_mass(assembly.as_shape(), None), expected, 6);

    // Child without material inherits ancestor's material
    let plain = Shape::from(make_box_solid(10.0, 10.0, 10.0));
    let inherited_asm = Compound::new()
        .with_label("assembly")
        .with_children(vec![brass_block.clone(), plain])
        .expect("inherited asm")
        .with_material(walnut.clone());
    assert_places(assembly_mass(inherited_asm.as_shape(), None), expected, 6);
    assert_eq!(
        inherited_asm.children()[1].material.as_ref(),
        Some(&walnut),
        "child without material inherits compound material"
    );
    assert_eq!(
        inherited_asm.children()[0].material.as_ref(),
        Some(&brass),
        "child with own material keeps it"
    );

    // Nested assemblies
    let inner = Compound::new()
        .with_label("inner")
        .with_children(vec![walnut_block])
        .expect("inner");
    let outer = Compound::new()
        .with_label("outer")
        .with_children(vec![brass_block.clone(), Shape::from(inner)])
        .expect("outer");
    assert_places(assembly_mass(outer.as_shape(), None), expected, 6);

    // Compound created directly from sub-shapes (no children tree) uses its own material
    let plain_compound = Compound::from_shapes(vec![
        make_box_solid(10.0, 10.0, 10.0),
        make_box_solid(10.0, 10.0, 10.0),
    ])
    .expect("plain compound")
    .with_material(brass.clone());
    assert_places(
        plain_compound
            .as_shape()
            .mass(&brass)
            .expect("compound mass"),
        2.0 * brass_block.mass(&brass).expect("single mass"),
        6,
    );

    // No material anywhere in the tree
    let bare_part = Shape::from(make_box_solid(1.0, 1.0, 1.0));
    let bare_asm = Compound::new()
        .with_label("bare")
        .with_children(vec![bare_part])
        .expect("bare asm");
    assert!(bare_asm.children()[0].material.is_none());
}

// ===========================================================================
// 2. test_direct_api/test_color.py
// ===========================================================================

fn assert_color_close(actual: Color, expected: (f64, f64, f64, f64), tol: f64) {
    assert_close_msg(actual.r, expected.0, tol, "color.r");
    assert_close_msg(actual.g, expected.1, tol, "color.g");
    assert_close_msg(actual.b, expected.2, tol, "color.b");
    assert_close_msg(actual.a, expected.3, tol, "color.a");
}

fn rgb_to_hls(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let maxc = r.max(g).max(b);
    let minc = r.min(g).min(b);
    let sumc = maxc + minc;
    let rangec = maxc - minc;
    let l = sumc / 2.0;
    if (minc - maxc).abs() <= f64::EPSILON {
        return (0.0, l, 0.0);
    }
    let s = if l <= 0.5 {
        rangec / sumc
    } else {
        rangec / (2.0 - sumc)
    };
    let rc = (maxc - r) / rangec;
    let gc = (maxc - g) / rangec;
    let bc = (maxc - b) / rangec;
    let h = if r == maxc {
        bc - gc
    } else if g == maxc {
        2.0 + rc - bc
    } else {
        4.0 + gc - rc
    };
    ((h / 6.0).rem_euclid(1.0), l, s)
}

#[test]
fn color_overload_name_and_hex() {
    assert_color_close(Color::from_str("blue").unwrap(), (0.0, 0.0, 1.0, 1.0), 1e-5);
    let b = Color::from_str("blue").unwrap();
    assert_color_close(Color::new(b.r, b.g, b.b, 0.5), (0.0, 0.0, 1.0, 0.5), 1e-5);
    let h = Color::from_str("#0000ff").unwrap();
    assert_color_close(Color::new(h.r, h.g, h.b, 0.5), (0.0, 0.0, 1.0, 0.5), 1e-5);
    let h12 = Color::from_str("#00f").unwrap();
    assert_color_close(
        Color::new(h12.r, h12.g, h12.b, 0.7),
        (0.0, 0.0, 1.0, 0.7),
        1e-5,
    );
}

#[test]
fn color_overload_occt_names() {
    // Rust X11 fallback maps grayN to N/100.0 (gray50 = 0.5).
    assert_color_close(
        Color::from_str("gray50").unwrap(),
        (0.5, 0.5, 0.5, 1.0),
        1e-5,
    );
    assert_color_close(
        Color::from_str("orange3").unwrap(),
        (205.0 / 255.0, 133.0 / 255.0, 0.0, 1.0),
        1e-5,
    );
}

#[test]
fn color_overload_rgba_and_hex_codes() {
    assert_color_close(Color::from_rgb(0.0, 1.0, 0.0), (0.0, 1.0, 0.0, 1.0), 1e-5);
    assert_color_close(
        Color::from_rgba(1.0, 1.0, 0.0, 0.5),
        (1.0, 1.0, 0.0, 0.5),
        1e-5,
    );
    assert_color_close(Color::new(0.1, 0.2, 0.3, 0.5), (0.1, 0.2, 0.3, 0.5), 1e-5);
    assert_color_close(
        Color::from_hex(0x996692),
        (
            0x99 as f64 / 255.0,
            0x66 as f64 / 255.0,
            0x92 as f64 / 255.0,
            1.0,
        ),
        1e-5,
    );
    assert_color_close(
        Color::from_hex_alpha(0x006692, 0x80),
        (0.0, 102.0 / 255.0, 146.0 / 255.0, 128.0 / 255.0),
        1e-5,
    );
    assert_color_close(
        Color::from_hex_alpha(0x996692, 0xCC),
        (153.0 / 255.0, 102.0 / 255.0, 146.0 / 255.0, 204.0 / 255.0),
        1e-5,
    );
    assert_color_close(Color::from_hex(0x000000), (0.0, 0.0, 0.0, 1.0), 1e-5);
    assert_color_close(
        Color::from_hex_alpha(0x000000, 0x80),
        (0.0, 0.0, 0.0, 128.0 / 255.0),
        1e-5,
    );
}

#[test]
fn color_likes_and_alpha() {
    for s in [
        "red",
        "red ",
        "#ff0000",
        " #ff0000 ",
        "#ff0000ff",
        " #ff0000ff ",
        "#f00",
        " #f00 ",
        "#f00f",
        " #f00f ",
    ] {
        assert_color_close(Color::from_str(s).unwrap(), (1.0, 0.0, 0.0, 1.0), 1e-5);
    }
    assert_color_close(Color::from_hex(0xFF0000), (1.0, 0.0, 0.0, 1.0), 1e-5);
    assert_color_close(
        Color::from_hex_alpha(0xFF0000, 0xFF),
        (1.0, 0.0, 0.0, 1.0),
        1e-5,
    );
    assert_color_close(Color::default(), (1.0, 1.0, 1.0, 1.0), 1e-5);

    assert_color_close(
        Color::from_str("#ff000099").unwrap(),
        (1.0, 0.0, 0.0, 0.6),
        1e-5,
    );
    assert_color_close(
        Color::from_str("#f009").unwrap(),
        (1.0, 0.0, 0.0, 0.6),
        1e-5,
    );
    assert_color_close(
        Color::from_hex_alpha(0xFF0000, 153),
        (1.0, 0.0, 0.0, 0.6),
        1e-5,
    );
    assert_color_close(
        Color::from_rgba(1.0, 0.0, 0.0, 0.6),
        (1.0, 0.0, 0.0, 0.6),
        1e-5,
    );
}

#[test]
fn color_invalid_strings_return_error() {
    for bad in [
        "build123d",
        "#ffg",
        "#fffg",
        "#fffgg",
        "#fff00gg",
        "#ff",
        "#fffff",
        "#fffffff",
        "#fffffffff",
        "",
    ] {
        assert!(Color::from_str(bad).is_err(), "expected error for {bad:?}");
    }
}

#[test]
fn color_clone_display_and_linear_roundtrip() {
    let c = Color::new(0.1, 0.2, 0.3, 0.4);
    let c_copy = c;
    assert_color_close(c_copy, (0.1, 0.2, 0.3, 0.4), 1e-5);

    assert_eq!(
        Color::from_rgb(1.0, 0.0, 0.0).to_string(),
        "Color(1, 0, 0, 1)"
    );
    assert_eq!(
        Color::from_rgb(1.0, 0.5, 0.0).to_string(),
        "Color(1, 0.5, 0, 1)"
    );

    let lin = Color::from_rgba(0.25, 0.5, 0.75, 0.6).to_linear_rgba();
    let back = Color::from_linear_rgba(lin);
    assert_color_close(back, (0.25, 0.5, 0.75, 0.6), 1e-5);
}

#[test]
fn color_categorical_set_properties() {
    let five = Color::categorical_set(5, 0.0, 1.0).unwrap();
    assert_eq!(five.len(), 5);
    assert!(Color::categorical_set(0, 0.0, 1.0).unwrap().is_empty());

    let count = 8;
    let ring = Color::categorical_set(count, 0.0, 1.0).unwrap();
    let hues: Vec<f64> = ring.iter().map(|c| rgb_to_hls(c.r, c.g, c.b).0).collect();
    let diffs: Vec<f64> = (0..count)
        .map(|i| (hues[(i + 1) % count] - hues[i]).rem_euclid(1.0))
        .collect();
    let avg = diffs.iter().sum::<f64>() / diffs.len() as f64;
    for d in diffs {
        assert_close(d, avg, avg * 1e-2);
    }

    let start = Color::categorical_set(1, 0.25, 1.0).unwrap()[0];
    let h = rgb_to_hls(start.r, start.g, start.b).0;
    assert_close(h, 0.25, 0.25 * 0.05);

    assert!(Color::categorical_set(3, 1.5, 1.0).is_err());
    assert!(Color::categorical_set(3, -0.1, 1.0).is_err());

    let alpha_set = Color::categorical_set(3, 0.0, 0.7).unwrap();
    for c in alpha_set {
        assert_close(c.a, 0.7, 1e-6);
    }

    let wrapped = Color::categorical_set(10, 0.95, 1.0).unwrap();
    for c in wrapped {
        let hue = rgb_to_hls(c.r, c.g, c.b).0;
        assert!((0.0..=1.0).contains(&hue));
    }

    for c in Color::categorical_set(4, 0.0, 1.0).unwrap() {
        assert_close(c.a, 1.0, 1e-6);
    }
}

#[test]
fn color_equality_and_geom_key() {
    let red = Color::from_str("red").unwrap();
    assert_eq!(red, Color::from_rgb(1.0, 0.0, 0.0));
    assert_eq!(red, Color::from_hex(0xFF0000));
    assert_eq!(
        Color::new(red.r, red.g, red.b, 0.5),
        Color::from_rgba(1.0, 0.0, 0.0, 0.5)
    );

    let blue = Color::from_str("blue").unwrap();
    assert_ne!(red, blue);
    assert_ne!(red, Color::new(red.r, red.g, red.b, 0.5));

    assert_eq!(red.geom_key(), Color::from_rgb(1.0, 0.0, 0.0).geom_key());
    let mut keys = HashSet::new();
    keys.insert(red.geom_key());
    keys.insert(Color::from_rgb(1.0, 0.0, 0.0).geom_key());
    keys.insert(blue.geom_key());
    assert_eq!(keys.len(), 2);
}

#[test]
#[ignore = "upstream Python Color dynamic tuple/iterable/Quantity_ColorRGBA overloads and named-color str()"]
fn color_python_only_dynamic_overloads() {}

// ===========================================================================
// 3. test_pack.py
// ===========================================================================

fn union_bbox(shapes: &[Shape]) -> BoundBox {
    let mut bb = shapes[0].bounding_box().expect("first bbox");
    for s in &shapes[1..] {
        bb = bb.add_bbox(&s.bounding_box().expect("bbox"));
    }
    bb
}

#[test]
fn pack_preferred_horizontal_growth() {
    let packed = pack2d(&[(2.0, 10.0), (3.0, 2.0)], |s| s.0, |s| s.1).expect("pack2d");
    assert_eq!(packed, vec![(0.0, 0.0), (2.0, 0.0)]);
}

#[test]
fn pack_simple_boxes() {
    let inputs = [
        Shape::from(BoxObj::new(10.0, 2.0, 1.0).build().unwrap()),
        Shape::from(BoxObj::new(1.0, 5.0, 1.0).build().unwrap()),
        Shape::from(BoxObj::new(1.0, 5.0, 1.0).build().unwrap()),
    ];
    let packed = pack(&inputs, 1.0, false).expect("pack simple");
    assert_eq!(packed.len(), 3);
    assert_bbox_close(
        &packed[0].bounding_box().unwrap(),
        (0.0, 0.0, -0.5),
        (10.0, 2.0, 0.5),
        1e-5,
    );
    assert_bbox_close(
        &packed[1].bounding_box().unwrap(),
        (0.0, 3.0, -0.5),
        (1.0, 8.0, 0.5),
        1e-5,
    );
    assert_bbox_close(
        &packed[2].bounding_box().unwrap(),
        (2.0, 3.0, -0.5),
        (3.0, 8.0, 0.5),
        1e-5,
    );
}

#[test]
fn pack_random_boxes_matches_upstream() {
    // Same 50 boxes generated by Python random.seed(123456) in TestPack.test_random_boxes.
    const BOXES: [(f64, f64); 50] = [
        (10.0, 1.0),
        (6.0, 1.0),
        (3.0, 2.0),
        (9.0, 1.0),
        (4.0, 8.0),
        (16.0, 6.0),
        (1.0, 17.0),
        (5.0, 13.0),
        (12.0, 2.0),
        (6.0, 2.0),
        (15.0, 17.0),
        (15.0, 15.0),
        (17.0, 6.0),
        (17.0, 18.0),
        (2.0, 4.0),
        (3.0, 4.0),
        (17.0, 3.0),
        (3.0, 5.0),
        (11.0, 19.0),
        (10.0, 15.0),
        (17.0, 20.0),
        (11.0, 12.0),
        (9.0, 8.0),
        (4.0, 9.0),
        (9.0, 3.0),
        (4.0, 7.0),
        (15.0, 13.0),
        (2.0, 1.0),
        (16.0, 4.0),
        (14.0, 4.0),
        (6.0, 13.0),
        (8.0, 1.0),
        (20.0, 17.0),
        (14.0, 4.0),
        (20.0, 17.0),
        (8.0, 17.0),
        (20.0, 17.0),
        (4.0, 13.0),
        (9.0, 19.0),
        (2.0, 12.0),
        (14.0, 4.0),
        (2.0, 17.0),
        (8.0, 2.0),
        (7.0, 6.0),
        (18.0, 8.0),
        (12.0, 12.0),
        (7.0, 3.0),
        (17.0, 11.0),
        (18.0, 17.0),
        (9.0, 19.0),
    ];
    let inputs: Vec<Shape> = BOXES
        .iter()
        .map(|&(w, h)| Shape::from(BoxObj::new(w, h, 1.0).build().unwrap()))
        .collect();
    let packed = pack(&inputs, 1.0, false).expect("pack random boxes");
    assert_eq!(packed.len(), 50);
    let bb = union_bbox(&packed.into_vec());
    assert_bbox_close(&bb, (0.0, 0.0, -0.5), (94.0, 86.0, 0.5), 1e-5);
}

#[test]
fn pack_random_slots_matches_upstream() {
    // Same 50 slots generated by Python random.seed(123456) in TestPack.test_random_slots.
    const SLOTS: [(f64, f64); 50] = [
        (11.0, 4.0),
        (2.0, 1.0),
        (7.0, 6.0),
        (2.0, 1.0),
        (4.0, 1.0),
        (3.0, 1.0),
        (10.0, 8.0),
        (2.0, 1.0),
        (5.0, 4.0),
        (9.0, 2.0),
        (17.0, 6.0),
        (7.0, 4.0),
        (2.0, 1.0),
        (18.0, 1.0),
        (6.0, 5.0),
        (14.0, 9.0),
        (13.0, 7.0),
        (3.0, 1.0),
        (7.0, 5.0),
        (3.0, 1.0),
        (16.0, 9.0),
        (18.0, 17.0),
        (16.0, 12.0),
        (16.0, 15.0),
        (18.0, 4.0),
        (7.0, 6.0),
        (18.0, 13.0),
        (19.0, 9.0),
        (3.0, 1.0),
        (5.0, 3.0),
        (4.0, 2.0),
        (5.0, 1.0),
        (18.0, 2.0),
        (4.0, 3.0),
        (4.0, 3.0),
        (6.0, 2.0),
        (12.0, 11.0),
        (20.0, 2.0),
        (11.0, 4.0),
        (16.0, 3.0),
        (18.0, 8.0),
        (12.0, 6.0),
        (13.0, 12.0),
        (10.0, 6.0),
        (9.0, 4.0),
        (5.0, 1.0),
        (10.0, 9.0),
        (10.0, 6.0),
        (4.0, 3.0),
        (5.0, 3.0),
    ];
    let inputs: Vec<Shape> = SLOTS
        .iter()
        .map(|&(w, h)| Shape::from(SlotOverallObj::new(w, h).build().unwrap()))
        .collect();
    let packed = pack(&inputs, 1.0, false).expect("pack random slots");
    assert_eq!(packed.len(), 50);
    let bb = union_bbox(&packed.into_vec());
    assert_vec_close(bb.min(), (0.0, 0.0, 0.0), 1e-5);
    assert_vec_close(bb.max(), (70.0, 63.0, 0.0), 1e-5);
}

#[test]
fn pack_align_z_and_error_cases() {
    let empty: &[Shape] = &[];
    assert!(pack(empty, 1.0, false).is_err());

    let b1 = Shape::from(make_box_solid(4.0, 4.0, 2.0))
        .moved(Location::from_position((1.0, 1.0, 10.0)))
        .unwrap();
    let b2 = Shape::from(make_box_solid(3.0, 3.0, 5.0))
        .moved(Location::from_position((1.0, 1.0, -4.0)))
        .unwrap();
    assert!(pack(std::slice::from_ref(&b1), -1.0, false).is_err());
    assert!(pack(std::slice::from_ref(&b1), f64::NAN, false).is_err());

    let aligned = pack(&[b1, b2], 0.5, true).expect("align_z");
    for s in aligned.iter() {
        assert_close(s.bounding_box().unwrap().min().z, 0.0, 1e-5);
    }
}

// ===========================================================================
// 4. test_build_enums.py
// ===========================================================================

fn check_debug<T: std::fmt::Debug>(items: &[T], expected: &[&str]) {
    assert_eq!(items.len(), expected.len());
    for (item, &name) in items.iter().zip(expected) {
        assert_eq!(format!("{item:?}"), name);
    }
}

#[test]
fn build_enums_debug_and_variants() {
    check_debug(
        &[Align::Min, Align::Center, Align::Max, Align::None],
        &["Min", "Center", "Max", "None"],
    );
    check_debug(
        &[
            AngularDirection::Clockwise,
            AngularDirection::CounterClockwise,
        ],
        &["Clockwise", "CounterClockwise"],
    );
    check_debug(
        &[ApproxOption::Arc, ApproxOption::None, ApproxOption::Spline],
        &["Arc", "None", "Spline"],
    );
    check_debug(
        &[CenterOf::Geometry, CenterOf::Mass, CenterOf::BoundingBox],
        &["Geometry", "Mass", "BoundingBox"],
    );
    check_debug(
        &[
            Extrinsic::XYZ,
            Extrinsic::XZY,
            Extrinsic::YZX,
            Extrinsic::YXZ,
            Extrinsic::ZXY,
            Extrinsic::ZYX,
            Extrinsic::XYX,
            Extrinsic::XZX,
            Extrinsic::YZY,
            Extrinsic::YXY,
            Extrinsic::ZXZ,
            Extrinsic::ZYZ,
        ],
        &[
            "XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX", "XYX", "XZX", "YZY", "YXY", "ZXZ", "ZYZ",
        ],
    );
    check_debug(
        &[
            FontStyle::Regular,
            FontStyle::Bold,
            FontStyle::Italic,
            FontStyle::BoldItalic,
        ],
        &["Regular", "Bold", "Italic", "BoldItalic"],
    );
    check_debug(
        &[
            FrameMethod::Frenet,
            FrameMethod::Corrected,
            FrameMethod::Continuous,
        ],
        &["Frenet", "Corrected", "Continuous"],
    );
    check_debug(
        &[
            GeomType::Plane,
            GeomType::Cylinder,
            GeomType::Cone,
            GeomType::Sphere,
            GeomType::Torus,
            GeomType::Bezier,
            GeomType::BSpline,
            GeomType::Revolution,
            GeomType::Extrusion,
            GeomType::Offset,
            GeomType::Line,
            GeomType::Circle,
            GeomType::Ellipse,
            GeomType::Hyperbola,
            GeomType::Parabola,
            GeomType::Other,
        ],
        &[
            "Plane",
            "Cylinder",
            "Cone",
            "Sphere",
            "Torus",
            "Bezier",
            "BSpline",
            "Revolution",
            "Extrusion",
            "Offset",
            "Line",
            "Circle",
            "Ellipse",
            "Hyperbola",
            "Parabola",
            "Other",
        ],
    );
    check_debug(
        &[HeadType::Straight, HeadType::Curved, HeadType::Filleted],
        &["Straight", "Curved", "Filleted"],
    );
    check_debug(
        &[
            Intrinsic::XYZ,
            Intrinsic::XZY,
            Intrinsic::YZX,
            Intrinsic::YXZ,
            Intrinsic::ZXY,
            Intrinsic::ZYX,
            Intrinsic::XYX,
            Intrinsic::XZX,
            Intrinsic::YZY,
            Intrinsic::YXY,
            Intrinsic::ZXZ,
            Intrinsic::ZYZ,
        ],
        &[
            "XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX", "XYX", "XZX", "YZY", "YXY", "ZXZ", "ZYZ",
        ],
    );
    check_debug(
        &[
            Keep::All,
            Keep::Bottom,
            Keep::Both,
            Keep::Inside,
            Keep::Outside,
            Keep::Top,
        ],
        &["All", "Bottom", "Both", "Inside", "Outside", "Top"],
    );
    check_debug(
        &[Kind::Arc, Kind::Intersection, Kind::Tangent],
        &["Arc", "Intersection", "Tangent"],
    );
    check_debug(
        &[
            LengthMode::Diagonal,
            LengthMode::Horizontal,
            LengthMode::Vertical,
        ],
        &["Diagonal", "Horizontal", "Vertical"],
    );
    check_debug(
        &[
            MeshType::Other,
            MeshType::Model,
            MeshType::Support,
            MeshType::SolidSupport,
        ],
        &["Other", "Model", "Support", "SolidSupport"],
    );
    check_debug(
        &[
            Mode::Add,
            Mode::Subtract,
            Mode::Intersect,
            Mode::Replace,
            Mode::Private,
        ],
        &["Add", "Subtract", "Intersect", "Replace", "Private"],
    );
    check_debug(
        &[NumberDisplay::Decimal, NumberDisplay::Fraction],
        &["Decimal", "Fraction"],
    );
    check_debug(
        &[PositionMode::Length, PositionMode::Parameter],
        &["Length", "Parameter"],
    );
    check_debug(
        &[
            PageSize::A0,
            PageSize::A1,
            PageSize::A2,
            PageSize::A3,
            PageSize::A4,
            PageSize::A5,
            PageSize::A6,
            PageSize::A7,
            PageSize::A8,
            PageSize::A9,
            PageSize::A10,
            PageSize::Letter,
            PageSize::Legal,
            PageSize::Ledger,
        ],
        &[
            "A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "Letter", "Legal",
            "Ledger",
        ],
    );
    check_debug(
        &[Select::All, Select::Last, Select::New],
        &["All", "Last", "New"],
    );
    check_debug(
        &[Side::Left, Side::Right, Side::Both],
        &["Left", "Right", "Both"],
    );
    check_debug(
        &[
            Transition::Right,
            Transition::Round,
            Transition::Transformed,
        ],
        &["Right", "Round", "Transformed"],
    );
    check_debug(
        &[
            TextAlign::Bottom,
            TextAlign::Center,
            TextAlign::Left,
            TextAlign::Right,
            TextAlign::Top,
            TextAlign::TopFirstLine,
        ],
        &["Bottom", "Center", "Left", "Right", "Top", "TopFirstLine"],
    );
    check_debug(
        &[
            Unit::Mc,
            Unit::Mm,
            Unit::Cm,
            Unit::M,
            Unit::In,
            Unit::Ft,
            Unit::G,
            Unit::Kg,
            Unit::Lb,
        ],
        &["Mc", "Mm", "Cm", "M", "In", "Ft", "G", "Kg", "Lb"],
    );
    check_debug(
        &[
            Until::Next,
            Until::Last,
            Until::Previous,
            Until::First,
            Until::ThroughAll,
        ],
        &["Next", "Last", "Previous", "First", "ThroughAll"],
    );
}

#[test]
fn sheet_metal_enums_and_unit_display() {
    check_debug(
        &[
            HemType::Flat,
            HemType::Open,
            HemType::Teardrop,
            HemType::Rolled,
        ],
        &["Flat", "Open", "Teardrop", "Rolled"],
    );
    check_debug(
        &[
            SheetSurface::Inside,
            SheetSurface::Outside,
            SheetSurface::Mid,
            SheetSurface::Neutral,
        ],
        &["Inside", "Outside", "Mid", "Neutral"],
    );

    assert_eq!(Align::Min.to_string(), "MIN");
    assert_eq!(ContinuityLevel::C2.to_string(), "C2");
    assert_eq!(Extrinsic::XYZ.to_string(), "XYZ");
    assert_eq!(Intrinsic::ZYX.to_string(), "ZYX");
    assert_eq!(ShapeType::Solid.to_string(), "Solid");

    assert_eq!(Unit::Mc.as_str(), "µm");
    assert_eq!(Unit::from_str("mm").unwrap(), Unit::Mm);
    assert!(Unit::Mm.is_length() && !Unit::Mm.is_mass());
    assert!(Unit::Kg.is_mass() && !Unit::Kg.is_length());
    assert_close(Unit::In.convert_to(1.0, Unit::Mm).unwrap(), 25.4, 1e-12);
    assert_close(Unit::Lb.convert_to(1.0, Unit::G).unwrap(), G_PER_LB, 1e-12);
    assert!(Unit::Mm.convert_to(1.0, Unit::Kg).is_none());
}

// ===========================================================================
// 5. test_benchmarks.py
// ===========================================================================

fn run_mesher_mesh_creation(n: usize) {
    let vertices: Vec<[f64; 3]> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
    let triangles: Vec<[u32; 3]> = (0..(n - 3))
        .step_by(3)
        .map(|i| [i as u32, (i + 1) as u32, (i + 2) as u32])
        .collect();
    let mesh = MeshObject::new("bench", vertices, triangles);
    assert_eq!(mesh.vertex_count(), n);
    assert_eq!(mesh.triangle_count(), n / 3);

    let mut mesher = Mesher::new(Unit::Mm).expect("mesher");
    mesher.add_mesh(mesh).expect("add mesh");
    assert_eq!(mesher.vertex_counts(), vec![n]);
    assert_eq!(mesher.triangle_counts(), vec![n / 3]);
}

#[test]
fn mesher_benchmark_100() {
    run_mesher_mesh_creation(100);
}

#[test]
fn mesher_benchmark_1000() {
    run_mesher_mesh_creation(1_000);
}

#[test]
fn mesher_benchmark_10000() {
    run_mesher_mesh_creation(10_000);
}

#[test]
fn mesher_benchmark_100000() {
    run_mesher_mesh_creation(100_000);
}

#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0101.py"]
fn benchmark_ppp_0101() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0102.py"]
fn benchmark_ppp_0102() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0103.py"]
fn benchmark_ppp_0103() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0104.py"]
fn benchmark_ppp_0104() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0105.py"]
fn benchmark_ppp_0105() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0106.py"]
fn benchmark_ppp_0106() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0107.py"]
fn benchmark_ppp_0107() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0108.py"]
fn benchmark_ppp_0108() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0109.py"]
fn benchmark_ppp_0109() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-ppp0110.py"]
fn benchmark_ppp_0110() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-23-02-02-sm_hanger.py"]
fn benchmark_ttt_23_02_02() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-23-t-24-curved_support.py"]
fn benchmark_ttt_23_t_24() {}
#[test]
#[ignore = "upstream pytest-benchmark execs Python docs/challenges/ttt/ttt-24-SPO-06-Buffer_Stand.py"]
fn benchmark_ttt_24_spo_06() {}
