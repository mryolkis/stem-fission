use crate::{Model, Progress, Report, Stem};
use anyhow::{Context, Result, ensure};
use half::bf16;
use repugnant_pickle::ops::PickleOp;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};

const REPO: &str =
    "https://huggingface.co/facebook/stem-fission/resolve/ae009a93ae9a4eeecc05568b55ce9f13056ca335";

#[derive(Clone, Copy)]
// File name, length, official SHA-256 and checksum of eight SHA-256 parts.
pub(crate) struct Checkpoint(&'static str, u64, &'static str, &'static str);

const SMALL: Checkpoint = Checkpoint(
    "stem-fission-v1-Small-encoder-da2aaa09.pt",
    1612655987,
    "da2aaa09c546e89a4cb7329797e0dc8c7430befb42652e62fe184f6b71b3ceee",
    "c57f4a0026f97c5a4d640815081a3cac824341bea2fd52810a856185d2fa601e",
);
const JOINT: Checkpoint = Checkpoint(
    "stem-fission-v1-Small-separator-967e9642.pt",
    161745483,
    "967e9642af28005e741453542be00846cccb0dbd58bff67c0164514f60ebcef3",
    "22a03f1127c9f4928d3f689f3393c85fafc61d8054e5a33bb3af213301d98b64",
);
const LARGE: Checkpoint = Checkpoint(
    "stem-fission-v1-Large-encoder-8045edcd.pt",
    3358700595,
    "8045edcdb23bb2c459b9a8ffc6d4654a3938d0bc255d7e64f1b551ba56318269",
    "c4f2e3b4d0d6ec37c7d6dddd5fa6a82290cd937119eba1aaadac53e8b4ec54bb",
);
const VOCALS: Checkpoint = Checkpoint(
    "stem-fission-v1-Large-vocals-9b7b98a7.pt",
    259305076,
    "9b7b98a72ad7f755ece33f4487fbeaedb1675a5706ea5548097a0d4332ce6331",
    "cfb452677ee5e7a8ce37dcf46f76bca42bdb79c91d08235086c6778c4a092a6c",
);
const DRUMS: Checkpoint = Checkpoint(
    "stem-fission-v1-Large-drums-d6cba0a7.pt",
    259293975,
    "d6cba0a7d0a549e09a0ade99a0e9678b76b4d3e05b6840b868324fe23a35fac2",
    "49b9569a962b8aa2de2f033c4ad2b7a8e865c80f29fe336df4de50d1f2bef1ff",
);
const BASS: Checkpoint = Checkpoint(
    "stem-fission-v1-Large-bass-ebeedc44.pt",
    259293690,
    "ebeedc44bbda1b64a4640c20b218326ae4bb34ce2ac99e070b604f1d72b54f5d",
    "d04be56b5cd0e786514022ebe2fd603af52041b913f7a1d27e594ddd50865d13",
);
const DEREVERB: Checkpoint = Checkpoint(
    "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
    3358700595,
    "1b0c2502a00881cf2d9448030fd36070159c257a52eabc74890b93ddbfa0e8eb",
    "bdbb255fdf1f3ec70098258c4dba68ce04d4a92cf577117262176831c630e1ff",
);
const DRY: Checkpoint = Checkpoint(
    "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt",
    275979659,
    "c089cc9b9369fda43719edb570abfd07ae90e8e97d4683e08dae66e0d6cf6528",
    "fe7fd627a43dbe31720719a26c93cf0510d965cccc696e41f9bd6d4e0618bbec",
);

impl Model {
    pub(crate) fn checkpoints(self, stems: &[Stem]) -> (Checkpoint, Vec<(Checkpoint, Vec<Stem>)>) {
        use Stem::*;
        match self {
            Self::Small => (SMALL, vec![(JOINT, vec![Drums, Bass, Other, Vocals])]),
            Self::Large => (
                LARGE,
                [(VOCALS, Vocals), (DRUMS, Drums), (BASS, Bass)]
                    .into_iter()
                    .filter(|(_, s)| stems.contains(s) || stems.contains(&Other))
                    .map(|(ck, s)| (ck, vec![s]))
                    .collect(),
            ),
            Self::Dereverb => (DEREVERB, vec![(DRY, vec![Vocals])]),
        }
    }
}

pub fn default_dir() -> PathBuf {
    std::env::var_os("TORCH_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::home_dir().unwrap_or_default().join(".cache"))
                .join("torch")
        })
        .join("hub/checkpoints")
}

// Verify the complete download before it becomes visible under its final name.
pub(crate) fn download(
    base: &str,
    name: &'static str,
    size: u64,
    expected: &str,
    dir: &Path,
    report: &mut Report<'_>,
) -> Result<File> {
    let path = dir.join(name);
    fs::create_dir_all(dir)?;
    let mut done = 0;
    let progress = |done| Progress::Weights {
        name,
        done,
        size,
        download: true,
    };
    report(progress(0))?;
    let mut reader = ureq::get(format!("{base}/{name}"))
        .call()
        .with_context(|| {
            format!(
                "Cannot download {name}. You can place it in {}",
                dir.display()
            )
        })?
        .into_body()
        .into_reader();
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    let mut hash = Sha256::new();
    let mut block = vec![0u8; 1024 * 1024];
    loop {
        let mut n = 0;
        while n < block.len() {
            let count = reader.read(&mut block[n..])?;
            if count == 0 {
                break;
            }
            n += count;
        }
        if n == 0 {
            break;
        }
        done += n as u64;
        ensure!(done <= size, "Unexpected size of {name}");
        hash.update(&block[..n]);
        temp.write_all(&block[..n])?;
        report(progress(done))?;
    }
    ensure!(
        done == size && format!("{:x}", hash.finalize()) == expected,
        "Invalid size or SHA-256 for {}",
        path.display()
    );
    let mut file = temp.persist_noclobber(&path)?;
    file.rewind()?;
    Ok(file)
}

// Keep the verified file open while reading its metadata or loading it.
pub(crate) fn open_cache(path: &Path) -> Result<File> {
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ;
        options.share_mode(FILE_SHARE_READ);
    }
    options
        .open(path)
        .with_context(|| format!("Opening {}", path.display()))
}

#[cfg(windows)]
fn reader(source: &File, offset: usize) -> Result<File> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use windows_sys::Win32::{
        Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE},
        Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile},
    };
    // Independent cursors on the same locked file, without another path lookup.
    let handle = unsafe { ReOpenFile(source.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, 0) };
    if handle == INVALID_HANDLE_VALUE {
        return Err(std::io::Error::last_os_error().into());
    }
    // ReOpenFile returns a new, owned handle.
    let mut file = unsafe { File::from_raw_handle(handle) };
    file.seek(std::io::SeekFrom::Start(offset as u64))?;
    Ok(file)
}

// Verify all bytes, including any final partial word. Weight archives can
// also be packed in the same pass. Only verified buffers reach the GPU.
pub(crate) fn verify_parts(
    file: &File,
    size: usize,
    expected: &str,
    packed: &mut [bf16],
) -> Result<()> {
    let span = size.div_ceil(8).next_multiple_of(64);
    std::thread::scope(|scope| -> Result<()> {
        let mut sha = Sha256::new();
        let mut output = packed.chunks_mut(span / 4);
        let jobs: Vec<_> = (0..size)
            .step_by(span)
            .map(|start| {
                let mut part = output.next();
                scope.spawn(move || -> Result<_> {
                    #[cfg(windows)]
                    let mut input = reader(file, start)?;
                    let mut hash = Sha256::new();
                    let end = (start + span).min(size);
                    let mut block = vec![0u32; (128 * 1024).min(span / 4)];
                    for pos in (start..end).step_by(block.len() * 4) {
                        let len = (block.len() * 4).min(end - pos);
                        let bytes = &mut bytemuck::cast_slice_mut::<u32, u8>(&mut block)[..len];
                        #[cfg(windows)]
                        input.read_exact(bytes)?;
                        #[cfg(unix)]
                        std::os::unix::fs::FileExt::read_exact_at(file, bytes, pos as u64)?;
                        hash.update(&*bytes);
                        let Some(out) = &mut part else { continue };
                        let dst = &mut out[(pos - start) / 4..];
                        for (dst, &x) in dst.iter_mut().zip(&block) {
                            // Round finite weights to nearest, ties to even.
                            *dst = bf16::from_bits(
                                (x.wrapping_add(0x7fff + ((x >> 16) & 1)) >> 16) as u16,
                            );
                        }
                    }
                    Ok(hash.finalize())
                })
            })
            .collect();
        // Raw SHA-256 digests in file order. Pinned from the archives
        // after checking the official whole-file hashes.
        for job in jobs {
            sha.update(
                job.join()
                    .map_err(|_| anyhow::anyhow!("SHA-256 worker failed"))??,
            );
        }
        ensure!(
            format!("{:x}", sha.finalize()) == expected,
            "Invalid SHA-256. Check the cached file."
        );
        Ok(())
    })
}

fn read_cached(file: &File, size: usize, expected: &str) -> Result<Vec<bf16>> {
    // All tensor offsets are 64-byte aligned. Store each packed 32-bit
    // word at half its byte offset, leaving the tensor ranges contiguous.
    // The standard library can use a zeroed allocation for u16. Reuse
    // it as BF16 without touching every page before the worker threads.
    use half::vec::HalfBitsVecExt;
    let mut packed = vec![0u16; size.div_ceil(4)].reinterpret_into::<bf16>();
    verify_parts(file, size, expected, &mut packed)?;
    Ok(packed)
}

// The open file keeps the metadata and the verified weight buffer together.
pub(crate) struct Archive {
    name: &'static str,
    file: File,
    data: Vec<bf16>,
}

impl Checkpoint {
    pub fn path(self, dir: &Path) -> PathBuf {
        dir.join(self.0)
    }

    pub fn download(self, dir: &Path, report: &mut Report<'_>) -> Result<()> {
        download(REPO, self.0, self.1, self.2, dir, report)?;
        Ok(())
    }

    pub fn progress(self, complete: bool) -> Progress {
        let Self(name, size, _, _) = self;
        Progress::Weights {
            name,
            done: if complete { size } else { 0 },
            size,
            download: false,
        }
    }

    pub fn prepare(self, dir: &Path) -> Result<Archive> {
        let Self(name, size, _, parts) = self;
        let path = self.path(dir);
        let file = open_cache(&path)?;
        ensure!(
            file.metadata()?.len() == size,
            "Unexpected size of {}",
            path.display()
        );
        let data = read_cached(&file, size as usize, parts)
            .with_context(|| format!("Verifying {}", path.display()))?;
        Ok(Archive { name, file, data })
    }
}

impl Archive {
    pub fn read(
        &self,
        report: &mut Report<'_>,
        mut upload: impl FnMut(&str, &[bf16]) -> Result<()>,
    ) -> Result<()> {
        let Self { name, file, data } = self;
        let mut zip = zip::ZipArchive::new(BufReader::new(file))?;
        let root = zip
            .file_names()
            .find_map(|p| p.ok()?.strip_suffix("/data.pkl").map(str::to_owned))
            .context("Missing data.pkl")?;
        let mut meta = Vec::new();
        zip.by_name(&format!("{root}/data.pkl"))?
            .read_to_end(&mut meta)?;
        // These hash-pinned state dicts contain one contiguous FloatStorage per
        // tensor. Read only the key/id strings, never execute a pickle program.
        let (_, ops) = repugnant_pickle::parse_ops::<nom::error::Error<_>>(&meta)
            .map_err(|_| anyhow::anyhow!("Invalid checkpoint metadata"))?;
        let mut fields = ops.iter().filter_map(|op| match op {
            PickleOp::BINUNICODE(s) if !matches!(*s, "storage" | "cpu") => Some(*s),
            _ => None,
        });
        let mut count = 0;
        while let Some(key) = fields.next() {
            let id = fields
                .next()
                .context("Missing storage ID")?
                .parse::<usize>()?;
            ensure!(id == count, "Unexpected storage {id} for {key}");
            let entry = zip.by_name(&format!("{root}/data/{id}"))?;
            // These archives store aligned f32 arrays verbatim. The archive was
            // verified above, so no decompression or per-tensor copies are needed.
            ensure!(
                entry.compression() == zip::CompressionMethod::Stored,
                "Unexpected storage format"
            );
            let start = entry.data_start().context("Missing tensor offset")? as usize;
            ensure!(
                start.is_multiple_of(4) && entry.size().is_multiple_of(4),
                "Unaligned tensor {key}"
            );
            let words = data
                .get(start / 4..start / 4 + entry.size() as usize / 4)
                .context("Invalid tensor range")?;
            upload(key, words)?;
            count += 1;
            if count % 16 == 0 {
                report(Progress::Loading(name))?;
            }
        }
        ensure!(count > 0, "Empty checkpoint");
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn packed_cache_checks_every_part() -> Result<()> {
    // Includes both halfway cases, negative zero, subnormals and overflow.
    let bits: [u32; 13] = [
        0, 0x80000000, 0x3f807fff, 0x3f808000, 0x3f808001, 0x3f817fff, 0x3f818000, 0x3f818001,
        0xbf808000, 0xbf818000, 0x00008000, 0x80018000, 0x7f7fffff,
    ];
    let mut bytes = bytemuck::cast_slice::<u32, u8>(&bits).repeat(197);
    bytes.extend_from_slice(b"end");
    let digest = "6067ef66d3879c2f30279c8208bdb40ee027f99e8dc083546a1e0c7f329ba3e7";
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("fixture.pt");
    fs::write(&path, &bytes)?;
    verify_parts(&open_cache(&path)?, bytes.len(), digest, &mut [])?;
    let packed = read_cached(&open_cache(&path)?, bytes.len(), digest)?;
    for (got, value) in packed.iter().zip(bits.into_iter().cycle().take(13 * 197)) {
        assert_eq!(
            got.to_bits(),
            bf16::from_f32(f32::from_bits(value)).to_bits()
        );
    }
    for i in (0..bytes.len()).step_by(1344).chain([bytes.len() - 1]) {
        bytes[i] ^= 1;
        fs::write(&path, &bytes)?;
        let error = read_cached(&open_cache(&path)?, bytes.len(), digest).unwrap_err();
        assert!(verify_parts(&open_cache(&path)?, bytes.len(), digest, &mut []).is_err());
        assert!(error.to_string().contains("SHA-256"));
        bytes[i] ^= 1;
    }
    Ok(())
}
