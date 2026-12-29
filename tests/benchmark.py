"""Compare warm PyTorch and C ABI inference on the exact same PCM, on CUDA device 0."""

import argparse
import ctypes as c
import hashlib
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

import torch


def bindings(path):
    dll = c.CDLL(str(path.resolve(strict=True)))
    ptr, string, size, u32 = c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint32
    dll.sf_create.argtypes = [string, string, string, string, u32]
    dll.sf_create.restype = ptr
    dll.sf_destroy.argtypes = [ptr]
    dll.sf_destroy.restype = None
    dll.sf_last_error.argtypes = []
    dll.sf_last_error.restype = string
    dll.sf_stem_count.argtypes = [ptr]
    dll.sf_stem_count.restype = size
    dll.sf_stem_name.argtypes = [ptr, size]
    dll.sf_stem_name.restype = string
    dll.sf_separate.argtypes = [ptr, ptr, size, u32, u32, ptr, size, ptr, ptr]
    dll.sf_separate.restype = c.c_int
    return dll


def measure(run, repeats, model, expected=None):
    times = []
    for iteration in range(repeats + 1):
        torch.cuda.synchronize()
        start = perf_counter()
        output = run()
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
        # The first upstream result is the oracle. Compare every subsequent
        # run, including the native warm-up, outside the measured interval.
        if expected is None:
            expected = {name: pcm.clone() for name, pcm in output.items()}
        if list(output) != list(expected):
            raise AssertionError(f"Stems differ: {list(output)} vs {list(expected)}")
        for name, actual in output.items():
            if not torch.equal(actual.view(torch.int32), expected[name].view(torch.int32)):
                raise AssertionError(f"PCM differs for {model} {name} on run {iteration}")
    return expected, median(times[1:])


def compare(args, dll, x, model, stem, rate=44100):
    reference = StemSeparator.from_pretrained(
        model, stems=[stem] if stem else None, quality=args.quality, device="cuda:0"
    )
    waveform = x.T
    expected, py = measure(lambda: reference.separate(waveform, rate), args.runs, model)
    del reference
    torch.cuda.empty_cache()

    handle = dll.sf_create(model.encode(), args.quality.encode(), stem and stem.encode(), None, 0)
    if not handle:
        raise RuntimeError(dll.sf_last_error().decode())
    try:
        names = [dll.sf_stem_name(handle, i).decode() for i in range(dll.sf_stem_count(handle))]
        if names != list(expected):
            raise AssertionError(f"Stems differ: {names} vs {list(expected)}")
        y = torch.empty((len(names), len(x), 2), dtype=torch.float32)
        views = {name: track.T for name, track in zip(names, y)}
        params = (handle, x.data_ptr(), len(x), 2, rate, y.data_ptr(), y.numel(), None, None)

        def separate():
            if dll.sf_separate(*params):
                raise RuntimeError(dll.sf_last_error().decode())
            return views

        _, rust = measure(separate, args.runs, model, expected)
        print(
            f"{model} {args.quality} {stem or 'all'}: {len(names)} identical outputs, "
            f"PyTorch {py:.4f} s, Rust {rust:.4f} s, {py/rust:.2f}x faster, "
            f"{len(x)/rate/rust:.2f}x real-time",
            flush=True,
        )
    finally:
        dll.sf_destroy(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="directory containing stem_fission/")
    parser.add_argument("--dll", type=Path, default=Path("target/release/stem_fission_core.dll"))
    parser.add_argument("--quality", choices=("medium", "high", "highest"), default="medium")
    parser.add_argument("--runs", type=int, default=9, help="timed runs after one warm-up")
    parser.add_argument(
        "--stream", action="store_true",
        help="benchmark 95 s Small inputs at 48 and 192 kHz, including resampling",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    sys.path.insert(0, str(args.upstream.resolve(strict=True)))
    import stem_fission
    from stem_fission import StemSeparator

    if not Path(stem_fission.__file__).resolve().is_relative_to(args.upstream.resolve()):
        raise RuntimeError("The reference package is outside the requested checkout")
    dll = bindings(args.dll)
    if args.stream:
        import numpy as np

        for rate in (48000, 192000):
            # Leave a partial hop and a partial resampling period at the end.
            frames = 95 * rate + 11
            rng = np.random.default_rng(rate + frames)
            pcm = rng.standard_normal((frames, 2)).astype(np.float32)
            pcm *= np.float32(0.0625)
            print(
                torch.__version__, torch.cuda.get_device_name(), rate, frames,
                hashlib.sha256(pcm).hexdigest(), flush=True,
            )
            compare(args, dll, torch.from_numpy(pcm), "v1-Small", None, rate)
        sys.exit(0)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.f32"
        subprocess.run(["target/release/examples/bench.exe", "--write-pcm", path], check=True)
        raw = bytearray(path.read_bytes())
    print(torch.__version__, torch.cuda.get_device_name(), hashlib.sha256(raw).hexdigest(), flush=True)
    x = torch.frombuffer(raw, dtype=torch.float32).reshape(8 * 44100, 2)
    compare(args, dll, x, "v1-Small", None)
    compare(args, dll, x, "v1-Large", "vocals")
    compare(args, dll, x, "dereverb-v1-Large", None)
    compare(args, dll, x, "v1-Large", None)
