"""Run from the Rust checkout with a separate, unmodified Meta checkout as oracle."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np

import torch
import torchaudio

MODELS = ("v1-Small", "v1-Large", "dereverb-v1-Large")
QUALITIES = ("medium", "high", "highest")


def edge_inputs(root):
    rng = np.random.default_rng(42)
    names = []
    for bits, rate, frames, channels in [
        (16, 44100, 176399, 2), (24, 48000, 110011, 1), (32, 96000, 25377, 2)
    ]:
        name = f"pcm{bits}"
        names.append(name)
        samples = rng.integers(-(2**31), 2**31, (frames, channels), dtype=np.int32)
        samples[0], samples[1] = -(2**31), 2**31 - 1
        with wave.open(str(root / f"{name}.wav"), "wb") as wav:
            wav.setparams((channels, bits // 8, rate, frames, "NONE", ""))
            wav.writeframes(samples.view("u1").reshape(-1, 4)[:, 4 - bits // 8:].tobytes())

    def stereo(name, signal, rate=44100):
        names.append(name)
        save_wav(root / f"{name}.wav", signal, rate)

    gen = torch.Generator().manual_seed(121)
    full = torch.zeros(2, 352800)
    full[:, ::127] = torch.tensor([[0.35], [-0.5]])
    stereo("impulses-full", full)
    stereo("silence", torch.zeros(2, 352800))
    stereo("negative-zero", torch.full((2, 27004), -0.0))
    stereo("tiny", torch.randn(2, 83776, generator=gen) * 3.2e-36, 48000)
    stereo("short48", torch.randn(2, 43, generator=gen) * 0.1, 48000)
    x = torch.randn(4000, generator=gen) * 0.05
    stereo("polarity", torch.stack((x, -x)))
    stereo("dc", torch.tensor([[0.4], [-0.41]]).expand(2, 88001))
    x = torch.randn(144002, generator=gen) * 0.07
    stereo("one-channel-silent", torch.stack((x, torch.zeros_like(x))), 88200)
    return names


def fixtures(root, sweep):
    # Also used for the raw PCM digests in tests/cuda.rs.
    impulse = torch.zeros(2, 48001)
    impulse[:, ::127] = torch.tensor([[0.35], [-0.5]])
    save_wav(root / "impulses.wav", impulse, 48000)

    rng = torch.Generator().manual_seed(121)

    def noise(name, frames, rate=44100, channels=2, near_tie=False):
        x = torch.randn(channels, frames, generator=rng) * 0.074
        if near_tie:
            x[1] = x[0].flip(0)
            x[1, 0] += 1e-7
        save_wav(root / f"{name}.wav", x, rate)
        return name

    # Cross the reflection threshold at both overlap settings.
    regular = ["impulses", noise("long", 13 * 44100 + 137, channels=1)]
    for model in MODELS:
        for quality in QUALITIES:
            yield model, quality, [], regular

    if sweep:
        sizes = [
            1, 43, 440, 441, 442, 800, 1023, 1455, 1764, 1765, 2537, 3210,
            3529, 7354, 31000, 100001, 176400, 176401, 176970, 260011,
            351888, 352799, 352800, 352801, 529200,
        ]
        rates = [8000, 11025, 16000, 22050, 24000, 32000, 37800, 48000, 88200, 96000, 192000]
        all_sizes = [noise(f"x{n}", n) for n in sizes]
        all_sizes += [noise(f"sr{r}", int(r * 1.573), r) for r in rates]
        short = [
            "x1", "x441", "x1765", "x31000", "x176401", "x351888",
            "x352801", "sr48000", "sr8000", "sr96000",
        ]
        close = [noise(f"close{n}", n, near_tie=True) for n in (1000, 88003, 352800, 380448)]
        # Immediately below and above the encoder's fused FF and QKV
        # thresholds. Each group of four mel frames gives eight tokens.
        switches = [noise(f"tokens{t}", t * 441 // 2) for t in (504, 512, 1024, 1032)]
        yield "v1-Small", "medium", [], all_sizes
        yield "v1-Small", "medium", ["other", "vocals"], switches + ["sr48000"]
        yield "dereverb-v1-Large", "medium", [], short + close + switches
        yield "v1-Large", "medium", ["vocals"], short + switches
        edges = edge_inputs(root)
        for model in MODELS:
            yield model, "medium", [], edges

        # A reusable span must cover both 3x3 convolutions. Cross the
        # first usable overlap and exercise windows with two cached edges.
        boundary = 176400 + 9 * 441 + 1024
        overlap = [noise(f"overlap{n}", n) for n in (boundary - 1, boundary)]
        yield "v1-Small", "medium", [], overlap
        yield "v1-Small", "highest", [], ["x176400", "x529200"]
        # Dereverb aligns the final window to the end of the recording.
        # Only a shift on the 441-sample STFT grid can reuse prior frames.
        hops = [noise(f"hop{n}", 352800 + n) for n in (440, 441, 442, 176400 + 441)]
        yield "dereverb-v1-Large", "medium", [], hops
        # Later refinement passes can extend the nonzero part of a chunk.
        yield "v1-Large", "highest", ["vocals"], ["x1", "x176400", "x352801"]
        # Cross multiple streamed FIR boundaries and end off the hop grid.
        streamed = noise("stream48", 1_536_321, 48000)
        yield "v1-Small", "medium", [], [streamed]
        yield "dereverb-v1-Large", "medium", ["reverb"], [streamed]
        # A CPU input filter paired with a cuDNN output filter. Dereverb's
        # penultimate window emits less than a full resampling period.
        yield "v1-Small", "medium", ["other", "vocals"], [noise("stream192", 6_144_321, 192000)]
        yield "dereverb-v1-Large", "medium", [], [noise("stream96", 3_072_003, 96000)]
        # A silent window can still receive a nonzero overlap from its
        # neighbour. Exercise both transitions and the spectral cache.
        pause = torch.zeros(2, 20 * 44100 + 1)
        pause[:, :44100] = torch.randn(2, 44100, generator=rng) * 0.07
        pause[:, -44100:] = pause[:, :44100].flip(-1)
        save_wav(root / "pause.wav", pause, 44100)
        yield "v1-Small", "medium", ["other", "vocals"], ["pause"]
        # A mask cannot create energy in a silent spectrum. The three
        # refinement passes may still reach beyond both edges of an impulse.
        isolated = torch.zeros(2, 352800)
        isolated[0, 256 * 441 - 1024] = -0.25
        save_wav(root / "isolated.wav", isolated, 44100)
        # A fused multiply-add skips the rounding of the half-error.
        # At subnormal amplitudes that also changes the next pass's input.
        tiny = torch.randn(9000, 2, generator=torch.Generator().manual_seed(1678))
        save_wav(root / "subnormal.wav", tiny.T * 2.0**-130, 44100)
        yield "v1-Large", "high", ["vocals"], ["isolated", "subnormal"]
        # Explicit pass count and overlap divisor in the reference pipeline.
        yield "v1-Large", "medium", ["vocals"], ["x176401"], 5, 2
        yield "v1-Small", "highest", [], ["x352801"], 1, 1
        yield "v1-Small", "medium", ["vocals"], ["x31000"], 1, 100
        # A 50,400-sample hop ends inside a 147-phase input FIR period.
        yield "v1-Small", "medium", ["vocals"], [streamed], 1, 7


def check_wav(expected, actual):
    a, b = expected.read_bytes(), actual.read_bytes()
    if a == b:
        return
    offset = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    raise AssertionError(
        f"{actual} differs at byte {offset}, sizes {len(a)} and {len(b)}, "
        f"SHA-256 {hashlib.sha256(a).hexdigest()} vs {hashlib.sha256(b).hexdigest()}"
    )


def compare(root, cli, sweep):
    files = samples = cases = 0
    for model, quality, stems, names, *custom in fixtures(root, sweep):
        inputs = [root / f"{name}.wav" for name in names]
        output = root / f"{model}-{quality}-{cases}"
        args = [cli, *inputs, "--model", model, "--quality", quality, "-o", output]
        if custom:
            passes, divisor = custom
            args.extend(["--passes", str(passes), "--overlap", str(1 - 1 / divisor)])
        if stems:
            args.extend(["--stems", *stems])
        # Do not keep both models in VRAM at the same time.
        subprocess.run(args, check=True)
        reference = StemSeparator.from_pretrained(
            model, quality=quality, device="cuda", stems=stems or None
        )
        if custom:
            reference.passes, reference.overlap = custom
        for path in inputs:
            x, rate = load_audio(path)
            tracks = reference.separate(x, rate)
            folder = output / path.stem
            found = {f.stem for f in folder.glob("*.wav")}
            if found != set(tracks):
                raise AssertionError(f"{folder} has {found}, expected {set(tracks)}")
            for name, pcm in tracks.items():
                expected = root / "expected.wav"
                save_wav(expected, pcm, rate)
                check_wav(expected, folder / f"{name}.wav")
                files += 1
                samples += pcm.numel()
                if path.stem.startswith("impulses") and quality == "medium":
                    raw = pcm.T.contiguous().numpy().tobytes()
                    print(model, path.stem, name, hashlib.sha256(raw).hexdigest(), flush=True)
            cases += 1
        del reference
        torch.cuda.empty_cache()
        print(f"OK {model} {quality}, {len(names)} inputs", flush=True)
    print(f"Identical bytes in {files} WAVs ({samples} float32 values, {cases} cases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="directory containing stem_fission/")
    parser.add_argument("--cli", type=Path, default=Path("target/release/stem-fission.exe"))
    parser.add_argument(
        "--sweep", action="store_true",
        help="include additional input sizes, sample rates, signal and selection edge cases",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve(strict=True)))
    import stem_fission
    from stem_fission import StemSeparator, load_audio, save_wav

    if not Path(stem_fission.__file__).resolve().is_relative_to(args.upstream.resolve()):
        raise RuntimeError("The reference package is outside the requested checkout")
    print(torch.__version__, torchaudio.__version__, torch.cuda.get_device_name(), flush=True)
    with tempfile.TemporaryDirectory(prefix="stem-fission-parity-") as tmp:
        compare(Path(tmp), args.cli.resolve(strict=True), args.sweep)
