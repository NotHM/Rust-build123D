use std::env;
use std::path::{Path, PathBuf};

const CANDIDATE_PREFIXES: &[&str] = &[
    "/opt/homebrew/opt/opencascade",
    "/usr/local/opt/opencascade",
    "/usr",
];

const BRIDGE_FILES: &[&str] = &[
    "src/common.rs",
    "src/gp.rs",
    "src/geom.rs",
    "src/topo_ds.rs",
    "src/brep_builder.rs",
    "src/brep_algo.rs",
    "src/fillet_offset.rs",
    "src/hlr_extrema.rs",
    "src/xcaf_io.rs",
    "src/shape_clean_gordon.rs",
];

const CPP_SOURCES: &[&str] = &[
    "cpp/b123d_occt/common.cc",
    "cpp/b123d_occt/gp.cc",
    "cpp/b123d_occt/geom.cc",
    "cpp/b123d_occt/topo_ds.cc",
    "cpp/b123d_occt/brep_builder.cc",
    "cpp/b123d_occt/brep_algo.cc",
    "cpp/b123d_occt/fillet_offset.cc",
    "cpp/b123d_occt/hlr_extrema.cc",
    "cpp/b123d_occt/xcaf_io.cc",
    "cpp/b123d_occt/shape_clean_gordon.cc",
];

const OCCT_LIBS: &[&str] = &[
    // Core / Modeling
    "TKernel",
    "TKMath",
    "TKG2d",
    "TKG3d",
    "TKGeomBase",
    "TKBRep",
    "TKGeomAlgo",
    "TKTopAlgo",
    "TKPrim",
    "TKBO",
    "TKBool",
    "TKFillet",
    "TKOffset",
    "TKFeat",
    "TKShHealing",
    "TKHLR",
    "TKMesh",
    "TKService",
    "TKV3d",
    "TKHelix",
    // XCAF / Data Exchange
    "TKCDF",
    "TKLCAF",
    "TKCAF",
    "TKXCAF",
    "TKXSBase",
    "TKDE",
    "TKDESTEP",
    "TKDESTL",
    "TKDEIGES",
    "TKDEGLTF",
    "TKRWMesh",
    "TKBin",
    "TKBinL",
    "TKBinXCAF",
];

fn has_occt_version_header(prefix: &Path) -> bool {
    prefix
        .join("include")
        .join("opencascade")
        .join("Standard_Version.hxx")
        .is_file()
}

fn find_occt_prefix() -> PathBuf {
    if let Ok(raw) = env::var("OCCT_PREFIX") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let prefix = PathBuf::from(trimmed);
            if has_occt_version_header(&prefix) {
                return prefix;
            }
            panic!(
                "OCCT_PREFIX is set to '{}', but '{}/include/opencascade/Standard_Version.hxx' was not found",
                prefix.display(),
                prefix.display()
            );
        }
    }

    for candidate in CANDIDATE_PREFIXES {
        let prefix = PathBuf::from(candidate);
        if has_occt_version_header(&prefix) {
            return prefix;
        }
    }

    panic!(
        "Could not locate OCCT 8.0.2 headers (include/opencascade/Standard_Version.hxx). \
         Checked OCCT_PREFIX and {:?}. Set OCCT_PREFIX to your OpenCASCADE installation root.",
        CANDIDATE_PREFIXES
    );
}

fn main() {
    println!("cargo:rerun-if-env-changed=OCCT_PREFIX");
    println!("cargo:rerun-if-env-changed=B123D_OCCT_SKIP_CPP_BUILD");
    println!("cargo:rerun-if-changed=cpp/b123d_occt");
    println!("cargo:rerun-if-changed=src");

    // Allow doc-only builds (docs.rs, GitHub Pages rustdoc CI) without native
    // OCCT headers installed.
    if env::var_os("DOCS_RS").is_some()
        || env::var("B123D_OCCT_SKIP_CPP_BUILD")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    {
        return;
    }

    let occt_prefix = find_occt_prefix();
    let occt_include = occt_prefix.join("include").join("opencascade");
    let occt_lib = occt_prefix.join("lib");

    cxx_build::bridges(BRIDGE_FILES)
        .files(CPP_SOURCES)
        .include("cpp")
        .include(&occt_include)
        .std("c++17")
        .flag_if_supported("-Wno-deprecated-declarations")
        .compile("b123d-occt-sys");

    println!("cargo:rustc-link-search=native={}", occt_lib.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", occt_lib.display());

    for lib in OCCT_LIBS {
        println!("cargo:rustc-link-lib={lib}");
    }
}
