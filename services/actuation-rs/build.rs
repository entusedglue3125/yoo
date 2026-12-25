use std::{env, os::unix::fs::symlink, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let Ok(out_dir_raw) = env::var("OUT_DIR") else {
        return;
    };
    let out_dir = PathBuf::from(out_dir_raw);

    let search_dirs = [
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/lib",
    ];
    let libs = [
        ("libxkbcommon.so", "libxkbcommon.so.0"),
        ("libxkbcommon-x11.so", "libxkbcommon-x11.so.0"),
    ];

    for (link_name, soname) in libs {
        let link_path = out_dir.join(link_name);
        if link_path.exists() {
            continue;
        }
        for dir in &search_dirs {
            let candidate = PathBuf::from(dir).join(soname);
            if candidate.exists() {
                let _ = symlink(&candidate, &link_path);
                break;
            }
        }
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
}
