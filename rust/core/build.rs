//! Hashes the crate's sources, so a binding can report which kernels it was built with
//! (docs/plans/rust-engine.md, rule 9). std only: FNV-1a over the relative path and the bytes of
//! every `src/**/*.rs` file, in path order, line endings ignored. The hash is not a security
//! measure; it only tells two builds of different kernel sources apart.

use std::fs;
use std::path::{Path, PathBuf};

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir).expect("read src").map(|e| e.expect("entry").path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            sources(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn fnv1a(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn main() {
    let src = Path::new(&std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir")).join("src");
    let mut files = Vec::new();
    sources(&src, &mut files);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in &files {
        let rel = f.strip_prefix(&src).expect("under src").to_string_lossy().replace('\\', "/");
        fnv1a(&mut h, rel.as_bytes());
        fnv1a(&mut h, &[0]);
        let text: Vec<u8> = fs::read(f).expect("read source").into_iter().filter(|&b| b != b'\r').collect();
        fnv1a(&mut h, &text);
        fnv1a(&mut h, &[0]);
    }
    println!("cargo:rustc-env=FLIGHTDATA_CORE_SOURCE_HASH={h:016x}");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=build.rs");
}
