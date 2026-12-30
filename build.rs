use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/gpu/kernels.cu");
    println!("cargo:rerun-if-changed=src/gpu/attention.cuh");
    println!("cargo:rerun-if-changed=src/gpu/projection.cuh");
    println!("cargo:rerun-if-changed=src/gpu/feed_forward.cuh");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("fission.fatbin");
    // Native Ada machine code, plus PTX for other BF16 Tensor Core GPUs.
    let status = Command::new("nvcc")
        .args([
            "--fatbin",
            "-O3",
            "-std=c++17",
            "-lineinfo",
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_80,code=compute_80",
            "src/gpu/kernels.cu",
            "-o",
        ])
        .arg(out)
        .status()
        .expect("CUDA Toolkit (nvcc) is required to build Stem Fission");
    assert!(status.success(), "CUDA kernel compilation failed");
}
