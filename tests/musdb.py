"""Run a resumable MUSDB18-HQ comparison with an unmodified local MSST checkout."""

import argparse
from contextlib import contextmanager, nullcontext
import csv
import ctypes as c
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import NamedTuple
from zipfile import ZipFile
from zlib import crc32

import numpy as np
import soundfile as sf
import torch

from benchmark import bindings

RATE = 44100
STEMS = ("vocals", "drums", "bass", "other")
METRICS = ("sdr", "si_sdr", "l1_freq", "log_wmse", "aura_stft", "aura_mrstft", "bleedless", "fullness")
SWAP, POLARITY = 1, 2  # include/stem_fission.h
TTA = SWAP | POLARITY


class Case(NamedTuple):
    passes: int = 1
    overlap: float = 0.5
    flags: int = 0


CASES = {
    "base": Case(),
    **{f"pass{n}": Case(n) for n in range(2, 6)},
    "o0": Case(overlap=0),
    "o25": Case(overlap=0.25),
    "o75": Case(overlap=0.75),
    "o875": Case(overlap=0.875),
    "pass2-o0": Case(2, 0),
    "pass3-o25": Case(3, 0.25),
    "pass2-o75": Case(2, 0.75),
    "pass4-o75": Case(4, 0.75),
    "pass5-o75": Case(5, 0.75),
    "swap": Case(flags=SWAP),
    "polarity": Case(flags=POLARITY),
    "tta": Case(flags=TTA),
    "o75-tta": Case(overlap=0.75, flags=TTA),
    "pass3-swap": Case(3, flags=SWAP),
    "pass3-polarity": Case(3, flags=POLARITY),
    "pass3-tta": Case(3, flags=TTA),
    "highest": Case(3, 0.75),
    "highest-swap": Case(3, 0.75, flags=SWAP),
    "highest-polarity": Case(3, 0.75, flags=POLARITY),
    "highest-tta": Case(3, 0.75, flags=TTA),
    "pass5-o75-tta": Case(5, 0.75, flags=TTA),
    "pass5-tta": Case(5, flags=TTA),
    "pass5-swap": Case(5, flags=SWAP),
    "pass5-polarity": Case(5, flags=POLARITY),
}


def wav_index(root, archive):
    # The prepared test split uses the two original WAV CRCs as the track ID.
    paths = archive.namelist() if archive else (str(p) for p in root.rglob("mixture.wav"))
    by_id = {}
    for path in paths:
        path = Path(path)
        if path.name != "mixture.wav" or "train" in path.parts or "__MACOSX" in path.parts:
            continue
        files = {s: path.with_name(s + ".wav") for s in ("mixture", *STEMS)}

        def crc(p):
            return archive.getinfo(p.as_posix()).CRC if archive else crc32(p.read_bytes())

        key = f"{crc(files['mixture']):08x}-{crc(files['vocals']):08x}"
        by_id[key] = files
    return by_id


def select_clip(mix, vocals, seconds):
    """Use the same excerpt for every case. Full tracks are the default."""
    if not seconds:
        return slice(None)
    n = seconds * RATE
    blocks = mix.shape[1] // n
    if not blocks:
        raise ValueError(f"Track shorter than {seconds} s")

    def power(x):
        return np.square(x[:, :blocks*n].reshape(2, blocks, n)).mean(axis=(0, 2))

    # Pick a non-overlapping excerpt with both vocals and backing present.
    start = int(np.minimum(power(vocals), power(mix - vocals)).argmax()) * n
    return slice(start, start + n)


def dataset(root, refs=None, seconds=0):
    """Accept an official test folder/ZIP or the prepared index.json + int16 NPY pairs."""
    prepared = root.is_dir() and (root / "index.json").exists()
    source = refs if prepared else root
    with ZipFile(source) if source and source.is_file() else nullcontext() as archive:
        files = wav_index(source, archive) if source else {}
        keys = sorted(files)
        if prepared:
            index = json.loads((root / "index.json").read_text(encoding="utf-8"))
            keys = [row["id"].split("/")[-1] for row in index]
            if source and set(keys) - files.keys():
                raise ValueError(f"Unmatched test IDs: {sorted(set(keys) - files.keys())}")
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Expected a non-empty test split with distinct track IDs")
        for key in keys:
            def read(stem):
                p = files[key][stem]
                wav = io.BytesIO(archive.read(p.as_posix())) if archive else p
                data, sr = sf.read(wav, dtype="float32", always_2d=True)
                if sr != RATE or data.shape[1] != 2:
                    raise ValueError(f"Expected 44.1 kHz stereo: {p}")
                return data.T.copy()

            if prepared:
                raw = np.load(root / (key + ".npy"), mmap_mode="r")
                if raw.dtype != np.int16 or raw.shape[:2] != (2, 2) or raw.ndim != 3:
                    raise ValueError(f"Invalid test pair {key}")
                mix, vocals = raw.astype(np.float32) / 32768
            else:
                mix, vocals = read("mixture"), read("vocals")
            span = select_clip(mix, vocals, seconds)
            mix = np.ascontiguousarray(mix[:, span])
            vocals = np.ascontiguousarray(vocals[:, span])
            truth = {"vocals": vocals, "instrum": mix - vocals}
            if files:
                for stem in STEMS[1:]:
                    truth[stem] = np.ascontiguousarray(read(stem)[:, span])
            if any(x.shape != mix.shape for x in truth.values()):
                raise ValueError(f"Reference lengths differ for {key}")
            yield key, mix, truth


def msst_metrics(checkout):
    spec = spec_from_file_location("msst_metrics", checkout / "utils" / "metrics.py")
    metrics = module_from_spec(spec)
    spec.loader.exec_module(metrics)
    return metrics.get_metrics


@torch.inference_mode()
def measure(get_metrics, ref, estimate, mix, device):
    if ref.shape != estimate.shape or ref.shape != mix.shape:
        raise ValueError("Refusing to truncate mismatched waveforms")
    scores = get_metrics(list(METRICS), ref, estimate, mix, device=device, sample_rate=RATE)
    return {m: float(scores[m]) for m in METRICS}


@contextmanager
def separator(path, model):
    dll = bindings(path)
    dll.sf_set_inference.argtypes = [c.c_void_p, c.c_uint32, c.c_double, c.c_uint32]
    dll.sf_set_inference.restype = c.c_int
    handle = dll.sf_create(model.encode(), b"medium", None, None, 0)
    if not handle:
        raise RuntimeError(dll.sf_last_error().decode())

    def infer(mix, case):
        if dll.sf_set_inference(handle, *case):
            raise RuntimeError(dll.sf_last_error().decode())
        x = np.ascontiguousarray(mix.T, dtype=np.float32)
        y = np.empty((len(STEMS), len(x), 2), dtype=np.float32)
        start = perf_counter()
        if dll.sf_separate(handle, x.ctypes.data, len(x), 2, RATE, y.ctypes.data, y.size, None, None):
            raise RuntimeError(dll.sf_last_error().decode())
        return y, perf_counter() - start

    try:
        names = tuple(dll.sf_stem_name(handle, i).decode() for i in range(dll.sf_stem_count(handle)))
        if names != STEMS:
            raise RuntimeError(f"Unexpected stems: {names}")
        yield infer
    finally:
        dll.sf_destroy(handle)


def estimate(tracks, stem, mix):
    if stem == "instrum":
        return mix - tracks[0].T
    return tracks[STEMS.index(stem)].T.copy()


def summarize(rows, path):
    groups = {}
    for row in rows:
        key = (row["model"], row["clip_s"], row["case"], row["stem"])
        groups.setdefault(key, []).append(row)
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["model", "clip_s", "case", "stem", "tracks", *Case._fields, *METRICS])
        for (model, seconds, case, stem), group in groups.items():
            averages = [mean(float(r[m]) for r in group) for m in METRICS]
            out.writerow([model, seconds, case, stem, len(group), *CASES[case], *averages])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="MUSDB18-HQ test directory or local ZIP")
    parser.add_argument("--refs", type=Path, help="Original test WAV folder/ZIP for prepared pairs")
    parser.add_argument("--msst", type=Path, required=True, help="Music-Source-Separation-Training checkout")
    parser.add_argument("--dll", type=Path, default=Path("target/release/stem_fission_core.dll"))
    parser.add_argument("--model", default="v1-Large", choices=("v1-Large", "v1-Small"))
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=["base"])
    parser.add_argument("--clip", type=int, default=0, help="seconds per excerpt, default full track")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="device for MSST metrics")
    parser.add_argument("--out", type=Path, default=Path("target/musdb"))
    args = parser.parse_args()
    if args.clip < 0:
        parser.error("--clip must be non-negative")
    if args.model == "v1-Small" and any(CASES[c].passes != 1 for c in args.cases):
        parser.error("Multiple refinement passes require v1-Large")
    torch.set_num_threads(4)
    get_metrics = msst_metrics(args.msst)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "tracks.csv"
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    prefix = (args.model, str(args.clip))
    done = {(r["track"], r["case"], r["stem"]) for r in rows if (r["model"], r["clip_s"]) == prefix}
    with separator(args.dll, args.model) as infer, path.open("a", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=["model", "clip_s", "track", "case", "stem", "elapsed_s", *METRICS])
        if not rows:
            out.writeheader()
        for key, mix, truth in dataset(args.data, args.refs, args.clip):
            for name in dict.fromkeys(args.cases):
                todo = [s for s in truth if (key, name, s) not in done]
                if not todo:
                    continue
                tracks, elapsed = infer(mix, CASES[name])
                for stem in todo:
                    pred = estimate(tracks, stem, mix)
                    scores = measure(get_metrics, truth[stem], pred, mix, args.device)
                    row = dict(model=args.model, clip_s=str(args.clip), track=key, case=name,
                               stem=stem, elapsed_s=elapsed, **scores)
                    rows.append(row)
                    out.writerow(row)
                    f.flush()
                del tracks
                print(f"{key} {name} {elapsed:.3f}s {mix.shape[1] / RATE / elapsed:.2f}x", flush=True)
            summarize(rows, args.out / "matrix.csv")


if __name__ == "__main__":
    main()
