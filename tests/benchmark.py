"""Compare warm PyTorch and C ABI inference on the exact same PCM, on CUDA device 0."""

import argparse
from contextlib import ExitStack, contextmanager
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
    dll.sf_set_inference.argtypes = [ptr, u32, c.c_double, u32]
    dll.sf_set_inference.restype = c.c_int
    dll.sf_separate.argtypes = [ptr, ptr, size, u32, u32, ptr, size, ptr, ptr]
    dll.sf_separate.restype = c.c_int
    return dll


def measure(runs, repeats, model, expected=None):
    times = [[] for _ in runs]
    for iteration in range(repeats + 1):
        # Alternate the DLL order to reduce drift as the card warms up.
        order = range(len(runs))
        for i in reversed(order) if iteration % 2 else order:
            torch.cuda.synchronize()
            start = perf_counter()
            output = runs[i]()
            torch.cuda.synchronize()
            times[i].append(perf_counter() - start)
            # Check every run, even warm-ups, outside the timed interval.
            if expected is None:
                expected = {name: pcm.clone() for name, pcm in output.items()}
            if list(output) != list(expected):
                raise AssertionError(f"Stems differ: {list(output)} vs {list(expected)}")
            for name, actual in output.items():
                if not torch.equal(actual.view(torch.int32), expected[name].view(torch.int32)):
                    raise AssertionError(f"PCM differs for {model} {name} on run {iteration}, variant {i}")
    return expected, [t[1:] for t in times]


@contextmanager
def native(dll, x, rate, model, stem, quality, passes, overlap, tta):
    handle = dll.sf_create(model.encode(), quality.encode(), stem and stem.encode(), None, 0)
    if not handle:
        raise RuntimeError(dll.sf_last_error().decode())
    try:
        if dll.sf_set_inference(handle, passes, overlap, 3 if tta else 0):
            raise RuntimeError(dll.sf_last_error().decode())
        names = [dll.sf_stem_name(handle, i).decode() for i in range(dll.sf_stem_count(handle))]
        if not names or len(set(names)) != len(names):
            raise AssertionError(f"Invalid stem list: {names}")
        y = torch.empty((len(names), len(x), 2), dtype=torch.float32)
        views = {name: track.T for name, track in zip(names, y)}
        params = (handle, x.data_ptr(), len(x), 2, rate, y.data_ptr(), y.numel(), None, None)

        def separate():
            if dll.sf_separate(*params):
                raise RuntimeError(dll.sf_last_error().decode())
            return views

        yield separate
    finally:
        dll.sf_destroy(handle)


def compare(args, libraries, x, model, stem, rate=44100, passes=None):
    reference = StemSeparator.from_pretrained(
        model, stems=[stem] if stem else None, quality=args.quality, device="cuda:0"
    )
    if passes is not None:
        reference.passes = passes
    steps = reference.passes if model == "v1-Large" else 1
    overlap = 1 - 1 / reference.overlap
    waveform = x.T

    def upstream():
        tracks = reference.separate(waveform, rate)
        if not args.tta:
            return tracks
        # Three independent separations. Restore each output before adding
        # it to the float32 sum, including the initial addition to +0.
        swapped = reference.separate(waveform.flip(0), rate)
        inverted = reference.separate(-waveform, rate)
        return {
            k: (torch.zeros_like(v) + v + swapped[k].flip(0) + (-inverted[k])) / 3
            for k, v in tracks.items()
        }

    expected, (reference_times,) = measure([upstream], args.runs, model)
    py = median(reference_times)
    del reference
    torch.cuda.empty_cache()
    with ExitStack() as stack:
        runs = [
            stack.enter_context(native(dll, x, rate, model, stem, args.quality, steps, overlap, args.tta))
            for dll in libraries
        ]
        _, timings = measure(runs, args.runs, model, expected)
    rust = median(timings[-1])
    result = (
        f"{model} {args.quality} {stem or 'all'}, passes={steps}, overlap={overlap}, "
        f"TTA={args.tta}, mono={args.mono}: "
        f"{len(expected)} identical outputs, PyTorch {py:.4f} s, Rust {rust:.4f} s, "
        f"{py/rust:.2f}x faster, {len(x)/rate/rust:.2f}x real-time"
    )
    if len(timings) > 1:
        baseline = median(timings[0])
        wins = sum(new < old for old, new in zip(*timings))
        result += (
            f", baseline {baseline:.4f} s, time change {rust/baseline-1:+.2%}, "
            f"faster in {wins}/{args.runs} pairs"
        )
    print(result, flush=True)


def benchmark(args, libraries, x, rate):
    if args.passes:
        stem = None if args.all_stems else "vocals"
        for steps in args.passes:
            compare(args, libraries, x, "v1-Large", stem, rate, steps)
        return
    compare(args, libraries, x, "v1-Small", None, rate)
    if not args.stream:
        compare(args, libraries, x, "v1-Large", "vocals", rate)
        compare(args, libraries, x, "dereverb-v1-Large", None, rate)
        compare(args, libraries, x, "v1-Large", None, rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="directory containing stem_fission/")
    parser.add_argument("--dll", type=Path, default=Path("target/release/stem_fission_core.dll"))
    parser.add_argument("--quality", choices=("medium", "high", "highest"), default="medium")
    parser.add_argument("--runs", type=int, default=9, help="timed runs after one warm-up")
    parser.add_argument("--baseline", type=Path, help="alternate timed runs with this second DLL")
    parser.add_argument("--tta", action="store_true", help="also run channel swap and polarity inversion")
    parser.add_argument("--mono", action="store_true", help="duplicate the left input channel")
    parser.add_argument("--all-stems", action="store_true", help="time all Large stems with --passes")
    parser.add_argument(
        "--passes", type=int, nargs="+", help="time Large at these pass counts (vocals by default)"
    )
    parser.add_argument(
        "--stream", action="store_true",
        help="use 95 s inputs at 48 and 192 kHz with resampling (Small, or Large with --passes)",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.all_stems and not args.passes:
        parser.error("--all-stems requires --passes")
    if args.passes and any(p < 1 or p > 0xFFFFFFFF for p in args.passes):
        parser.error("--passes expects positive 32-bit counts")
    sys.path.insert(0, str(args.upstream.resolve(strict=True)))
    import stem_fission
    from stem_fission import StemSeparator

    if not Path(stem_fission.__file__).resolve().is_relative_to(args.upstream.resolve()):
        raise RuntimeError("The reference package is outside the requested checkout")
    libraries = [bindings(path) for path in (args.baseline, args.dll) if path]
    if args.stream:
        import numpy as np

        for rate in (48000, 192000):
            # Leave a partial hop and a partial resampling period at the end.
            frames = 95 * rate + 11
            rng = np.random.default_rng(rate + frames)
            pcm = rng.standard_normal((frames, 2)).astype(np.float32)
            pcm *= np.float32(0.0625)
            if args.mono:
                pcm[:, 1] = pcm[:, 0]
            print(
                torch.__version__, torch.cuda.get_device_name(), rate, frames,
                hashlib.sha256(pcm).hexdigest(), flush=True,
            )
            benchmark(args, libraries, torch.from_numpy(pcm), rate)
        sys.exit(0)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.f32"
        subprocess.run(["target/release/examples/bench.exe", "--write-pcm", path], check=True)
        raw = bytearray(path.read_bytes())
    x = torch.frombuffer(raw, dtype=torch.float32).reshape(8 * 44100, 2)
    if args.mono:
        x[:, 1] = x[:, 0]
    print(torch.__version__, torch.cuda.get_device_name(), hashlib.sha256(raw).hexdigest(), flush=True)
    benchmark(args, libraries, x, 44100)
