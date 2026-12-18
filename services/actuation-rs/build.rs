use std::{env, os::unix::fs::symlink, path::PathBuf};

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let libs = [
        ("libxkbcommon.so", "/usr/lib/x86_64-linux-gnu/libxkbcommon.so.0"),
        ("libxkbcommon-x11.so", "/usr/lib/x86_64-linux-gnu/libxkbcommon-x11.so.0"),
    ];
    for (name, target) in libs {
        let link_path = out_dir.join(name);
        if !link_path.exists() && std::path::Path::new(target).exists() {
            let _ = symlink(target, &link_path);
        }
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
}
