//! Exact Windows CUDA runtime for the RTX 4070. The installed Toolkit may
//! use different cuFFT kernels or cuBLASLt split-K heuristics.
//! Archive hashes: NVIDIA redistrib_13.0.0.json and redistrib_9.19.0.json.
use crate::{
    Report,
    weights::{download, open_cache, verify_parts},
};
use anyhow::{Context, Result, ensure};
use std::ffi::OsString;
use std::fs;
use std::io::{self, BufReader};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleW, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

struct Package {
    base: &'static str,
    archive: &'static str,
    size: u64,
    sha: &'static str,
    // DLL name, length and checksum of eight SHA-256 parts.
    libs: &'static [(&'static str, usize, &'static str)],
}

const PACKAGES: &[Package] = &[
    Package {
        base: "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64",
        archive: "libcublas-windows-x86_64-13.0.0.19-archive.zip",
        size: 399809469,
        sha: "c8fb12715b9639f51983315cc4b195e272128c675aa3766b13c4f470b892e6c8",
        libs: &[(
            "cublasLt64_13.dll",
            477896816,
            "bd67924028fd36245b9e3323212a8f676675bbda77dd106ad41c3da288aaf11f",
        )],
    },
    Package {
        base: "https://developer.download.nvidia.com/compute/cuda/redist/libcufft/windows-x86_64",
        archive: "libcufft-windows-x86_64-12.0.0.15-archive.zip",
        size: 212026240,
        sha: "4f0e0c019e1b53166bdeaf52c91c333450ae9dd05fbadc77cffb70a702501b67",
        libs: &[(
            "cufft64_12.dll",
            284331040,
            "07db470018d11d304fb7ec8bde0c170c20ba78930b86a02c31e76297a3c9c921",
        )],
    },
    Package {
        base: "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64",
        archive: "cudnn-windows-x86_64-9.19.0.56_cuda13-archive.zip",
        size: 349631454,
        sha: "49118983fe6230da71db1c1356ea2681d83e7404b4d828e19ab5f56ed3be8abd",
        libs: &[
            (
                "cudnn_graph64_9.dll",
                2331760,
                "30ca51fef441dfc9a20025878ca6a8d9c82cebac8ac486144a75f17f60aa0c51",
            ),
            (
                "cudnn_ops64_9.dll",
                37130864,
                "31466dce91423c5103582c03a5900a44b858a36f81db2e1c18960b68a5280977",
            ),
            (
                "cudnn_cnn64_9.dll",
                1534064,
                "6a162d673db73d35955f6730462261a3784641b85df1460215beb8bf482c3745",
            ),
            (
                "cudnn_heuristic64_9.dll",
                58915952,
                "f3804a44b65e5671abec8442b5267f458e0dcb28f16f90fda089abe7218c238d",
            ),
            (
                "cudnn_engines_precompiled64_9.dll",
                206127728,
                "5675d6b08ff0696c02a6e11af8a0526b4d05669097cfc4efac1133caa7afc15e",
            ),
            (
                "cudnn_engines_runtime_compiled64_9.dll",
                24877680,
                "e2c19ecfb7feac751ef99baa92e9b5befdc9cb821dc39fc90d47f0d80174dcf1",
            ),
            (
                "cudnn64_9.dll",
                273008,
                "2818a5b772b10de80a5f071b0874b475bef3d98ca2ec46283a16699b1718801c",
            ),
        ],
    },
];

fn install(dir: &Path, p: &Package, report: &mut Report<'_>) -> Result<()> {
    fs::create_dir_all(dir)?;
    let temp = tempfile::tempdir_in(dir)?;
    let file = download(p.base, p.archive, p.size, p.sha, temp.path(), report)?;
    let mut zip = zip::ZipArchive::new(BufReader::new(file))?;
    let root = p.archive.trim_end_matches(".zip");
    for &(dll, _, _) in p.libs {
        let path = dir.join(dll);
        if path.exists() {
            continue;
        }
        let mut entry = zip.by_name(&format!("{root}/bin/x64/{dll}"))?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        io::copy(&mut entry, &mut tmp)?;
        if let Err(e) = tmp.persist_noclobber(&path)
            && !path.exists()
        {
            return Err(e.into());
        }
    }
    Ok(())
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}

// The embedding process may have loaded a different runtime before our
// FFI entry point. Do not silently use two versions of the same DLL.
fn loaded(dll: &str) -> Result<Option<PathBuf>> {
    unsafe {
        let module = GetModuleHandleW(wide(Path::new(dll)).as_ptr());
        if module.is_null() {
            return Ok(None);
        }
        let mut buf = vec![0u16; 32768];
        let n = GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) as usize;
        ensure!(n > 0 && n < buf.len(), "Cannot resolve {dll}");
        Ok(Some(OsString::from_wide(&buf[..n]).into()))
    }
}

// Avoid probing every CUDA toolkit name just to check the driver.
// Keep the system driver loaded for cudarc's process lifetime.
pub(super) fn driver() -> Result<()> {
    let name = "nvcuda.dll";
    if loaded(name)?.is_none() {
        let handle = unsafe {
            LoadLibraryExW(
                wide(Path::new(name)).as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        ensure!(!handle.is_null(), "NVIDIA CUDA driver not found");
    }
    Ok(())
}

pub(super) fn load(report: &mut Report<'_>) -> Result<()> {
    static READY: Mutex<bool> = Mutex::new(false);
    let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
    if *ready {
        return Ok(());
    }
    let cache = PathBuf::from(std::env::var_os("LOCALAPPDATA").context("Missing LOCALAPPDATA")?)
        .join("StemFission/cuda-13.0.0-cudnn-9.19.0");
    let exe = std::env::current_exe()?;
    let app = exe.parent().context("Missing executable directory")?;
    let mut paths = Vec::new();
    for package in PACKAGES {
        for &(name, size, hash) in package.libs {
            let path = if let Some(path) = loaded(name)? {
                path
            } else if app.join(name).is_file() {
                app.join(name)
            } else {
                let path = cache.join(name);
                if !path.is_file() {
                    install(&cache, package, report)?
                }
                path
            };
            let file = open_cache(&path)?;
            ensure!(
                file.metadata()?.len() == size as u64,
                "Unexpected CUDA library {}",
                path.display()
            );
            verify_parts(&file, size, hash, &mut []).with_context(|| {
                format!(
                    "Unexpected CUDA library {}. Require NVIDIA CUDA 13.0.0 and cuDNN 9.19.0.56",
                    path.display()
                )
            })?;
            paths.push((path, file));
        }
    }
    // Only verified NVIDIA DLLs. No change to PATH or the host's default
    // DLL search path. Keep the references for cudarc's process lifetime.
    for (path, _) in &paths {
        let module = unsafe {
            LoadLibraryExW(
                wide(path).as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return Err(io::Error::last_os_error())
                .with_context(|| format!("Loading {}", path.display()));
        }
    }
    *ready = true;
    Ok(())
}
