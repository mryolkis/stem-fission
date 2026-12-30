//! C ABI. Preconditions and ownership are documented in include/stem_fission.h.
use crate::{Inference, Model, Options, Progress, Quality, Separator, Stem, Tta};
use anyhow::{Context, Result, anyhow, ensure};
use clap::ValueEnum;
use std::{
    cell::RefCell,
    ffi::{CStr, CString, c_char, c_int, c_void},
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    ptr, slice,
};

thread_local! {
    static ERROR:RefCell<CString>=RefCell::new(CString::default());
}
type Callback = Option<unsafe extern "C" fn(usize, usize, *mut c_void) -> c_int>;

fn guard<T>(failure: T, op: impl FnOnce() -> Result<T>) -> T {
    let result = catch_unwind(AssertUnwindSafe(op));
    let msg = match result {
        Ok(Ok(value)) => return value,
        Ok(Err(err)) => format!("{err:#}"),
        Err(_) => "Internal Stem Fission panic".to_owned(),
    };
    ERROR.with(|e| *e.borrow_mut() = CString::new(msg.replace('\0', " ")).unwrap());
    failure
}

unsafe fn string(p: *const c_char) -> Result<Option<String>> {
    if p.is_null() {
        return Ok(None);
    }
    Ok(Some(unsafe { CStr::from_ptr(p) }.to_str()?.to_owned()))
}

fn option<T: ValueEnum>(s: &str) -> Result<T> {
    T::from_str(s, false).map_err(|e| anyhow!(e))
}

fn progress(callback: Callback, user: *mut c_void) -> impl FnMut(Progress) -> Result<()> {
    move |event| {
        if let (Progress::Chunk { done, total }, Some(cb)) = (event, callback) {
            ensure!(unsafe { cb(done, total, user) } == 0, "Cancelled");
        }
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sf_last_error() -> *const c_char {
    ERROR.with(|e| e.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_create(
    model: *const c_char,
    quality: *const c_char,
    stems: *const c_char,
    dir: *const c_char,
    device: u32,
) -> *mut Separator {
    guard(ptr::null_mut(), || {
        let opt = Options {
            model: unsafe { string(model)? }
                .as_deref()
                .map(option::<Model>)
                .transpose()?
                .unwrap_or_default(),
            quality: unsafe { string(quality)? }
                .as_deref()
                .map(option::<Quality>)
                .transpose()?,
            stems: match unsafe { string(stems)? } {
                Some(csv) => csv
                    .split(',')
                    .map(|s| option::<Stem>(s.trim()))
                    .collect::<Result<_>>()?,
                None => Vec::new(),
            },
            weights_dir: unsafe { string(dir)? }.map(Into::into),
            device: device as usize,
            ..Options::default()
        };
        let sep = Separator::new(&opt, &mut |_| Ok(()))?;
        Ok(Box::into_raw(Box::new(sep)))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_set_inference(
    handle: *mut Separator,
    passes: u32,
    overlap: f64,
    flags: u32,
) -> c_int {
    guard(-1, || {
        let sep = unsafe { handle.as_mut() }.context("Null separator")?;
        ensure!(flags & !0b11 == 0, "Invalid inference flags");
        let tta = Tta {
            swap: flags & 1 != 0,
            polarity: flags & 2 != 0,
        };
        sep.inference = Inference::new(sep.model, passes, overlap, tta)?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_destroy(handle: *mut Separator) {
    if !handle.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(handle) });
            Ok(())
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_stem_count(handle: *const Separator) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |s| s.stems().len())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_stem_name(handle: *const Separator, index: usize) -> *const c_char {
    match unsafe { handle.as_ref() }.and_then(|s| s.stems().get(index)) {
        Some(Stem::Vocals) => c"vocals".as_ptr(),
        Some(Stem::Drums) => c"drums".as_ptr(),
        Some(Stem::Bass) => c"bass".as_ptr(),
        Some(Stem::Other) => c"other".as_ptr(),
        Some(Stem::Reverb) => c"reverb".as_ptr(),
        None => ptr::null(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_separate(
    handle: *mut Separator,
    input: *const f32,
    frames: usize,
    channels: u32,
    sample_rate: u32,
    output: *mut f32,
    output_len: usize,
    callback: Callback,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let sep = unsafe { handle.as_mut() }.context("Null separator")?;
        ensure!(!input.is_null() && !output.is_null(), "Null PCM buffer");
        ensure!(
            frames > 0 && matches!(channels, 1 | 2) && sample_rate > 0,
            "Invalid PCM dimensions"
        );
        let required = frames
            .checked_mul(2 * sep.stems().len())
            .context("Frame count overflow")?;
        ensure!(
            required <= isize::MAX as usize / 4 && output_len >= required,
            "Output buffer too small"
        );
        let input = unsafe { slice::from_raw_parts(input, frames * channels as usize) };
        let mono;
        let pcm = if channels == 1 {
            mono = input.iter().map(|&v| [v, v]).collect::<Vec<_>>();
            mono.as_slice()
        } else {
            input.as_chunks::<2>().0
        };
        // A callback can cancel or inspect the output. In that case do
        // not borrow or publish any of it until the last callback returns.
        let tracks = callback
            .map(|cb| sep.separate(pcm, sample_rate, &mut progress(Some(cb), user)))
            .transpose()?;
        // The caller supplies writable, possibly uninitialized storage,
        // disjoint from the input. Each stem owns exactly 'frames' pairs.
        let dst = unsafe {
            slice::from_raw_parts_mut(
                output.cast::<std::mem::MaybeUninit<crate::Frame>>(),
                required / 2,
            )
        };
        let Some(tracks) = tracks else {
            // Write the previous span while the GPU encodes the next one.
            sep.infer(pcm, sample_rate, &mut |_| Ok(()), |i, span, track| {
                let base = i * frames;
                dst[base + span.start..base + span.end].write_copy_of_slice(&track[..span.len()]);
                Ok(())
            })?;
            return Ok(0);
        };
        let parallel = frames >= 1 << 20 && tracks.len() > 1;
        std::thread::scope(|scope| {
            for ((_, track), out) in tracks.into_iter().zip(dst.chunks_exact_mut(frames)) {
                let mut copy = move || {
                    out.write_copy_of_slice(&track);
                };
                if parallel {
                    scope.spawn(copy);
                } else {
                    copy();
                }
            }
        });
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_separate_file(
    handle: *mut Separator,
    input: *const c_char,
    dir: *const c_char,
    callback: Callback,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let sep = unsafe { handle.as_mut() }.context("Null separator")?;
        let path = unsafe { string(input)? }.context("Null input path")?;
        let out = unsafe { string(dir)? }.context("Null output directory")?;
        sep.process_file(
            Path::new(&path),
            Path::new(&out),
            &mut progress(callback, user),
        )?;
        Ok(0)
    })
}
