#!/usr/bin/env python3
"""Benchmark faster-whisper transcription speed and GPU cost on the local card.

Unlike the device-wide figures printed by gradio/test_live.py, this reports VRAM
attributable to *this process*, so results are comparable across machines whose
GPUs carry different amounts of unrelated load (desktop session, browser, other
model servers).

    uv run benchmark.py --audio gradio/.local/test.wav
    uv run benchmark.py --audio gradio/.local/test.wav --all-compute-types
    uv run benchmark.py --audio gradio/.local/test.wav --compute-type int8_float16

Add --json to emit machine-readable records instead of a report.
"""
import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from statistics import fmean
from threading import Event, Thread

import ctranslate2
import pynvml
import torch
from faster_whisper import WhisperModel

DEFAULT_MODEL = "andybi7676/cool-whisper"
SAMPLE_INTERVAL = 0.1
MIB = 1024**2
# Fastest first; the first entry this GPU supports wins when --compute-type is auto.
COMPUTE_TYPE_PREFERENCE = ("int8_float16", "int8_bfloat16", "int8_float32", "int8", "float16", "float32")


@contextmanager
def nvml(device_index):
    """NVML handle for the card torch calls `device_index`, matched by UUID.

    Matching on UUID rather than index keeps this correct under CUDA_VISIBLE_DEVICES,
    where torch's index and NVML's index can disagree.
    """
    pynvml.nvmlInit()
    try:
        uuid = torch.cuda.get_device_properties(device_index).uuid
        yield pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
    finally:
        pynvml.nvmlShutdown()


def process_vram(handle, pid):
    """VRAM held by `pid` on this GPU, in bytes. None if NVML won't attribute it."""
    try:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
    except pynvml.NVMLError:
        return None
    for proc in procs:
        if proc.pid == pid:
            # usedGpuMemory is None when the driver cannot attribute per-process
            # memory (notably Windows WDDM, and inside some containers).
            return proc.usedGpuMemory
    return 0


def device_vram(handle):
    return pynvml.nvmlDeviceGetMemoryInfo(handle).used


@contextmanager
def sample_gpu(handle, pid):
    """Poll utilization, per-process VRAM, device VRAM and power until exit."""
    samples = []
    ready = Event()
    stop = Event()

    def collect():
        power_available = True
        try:
            while True:
                final = stop.is_set()
                power = None
                if power_available:
                    try:
                        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
                    except pynvml.NVMLError:
                        power_available = False
                samples.append({
                    "t": time.perf_counter(),
                    "util": pynvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                    "proc_mem": process_vram(handle, pid),
                    "dev_mem": device_vram(handle),
                    "power": power,
                })
                ready.set()
                if final:
                    break
                stop.wait(SAMPLE_INTERVAL)
        except pynvml.NVMLError as error:
            samples.clear()
            print(f"warning: GPU telemetry unavailable: {error}", file=sys.stderr)
        finally:
            ready.set()

    sampler = Thread(target=collect, daemon=True)
    sampler.start()
    try:
        ready.wait()
        yield samples
    finally:
        stop.set()
        sampler.join()


def energy_joules(samples):
    """Integrate power over the sample timeline (trapezoid), in joules.

    More faithful than mean_power * elapsed when utilization is uneven, which it
    is whenever the CPU-side pipeline stalls the GPU between batches.
    """
    points = [(s["t"], s["power"]) for s in samples if s["power"] is not None]
    if len(points) < 2:
        return None
    return sum(
        (points[i + 1][0] - points[i][0]) * (points[i][1] + points[i + 1][1]) / 2
        for i in range(len(points) - 1)
    )


def resolve_compute_types(requested, sweep):
    supported = ctranslate2.get_supported_compute_types("cuda")
    if sweep:
        return [c for c in COMPUTE_TYPE_PREFERENCE if c in supported], supported
    if requested != "auto":
        if requested not in supported:
            sys.exit(
                f"error: compute type '{requested}' is unsupported on this GPU.\n"
                f"       supported: {', '.join(sorted(supported))}"
            )
        return [requested], supported
    for candidate in COMPUTE_TYPE_PREFERENCE:
        if candidate in supported:
            return [candidate], supported
    sys.exit("error: no known compute type is supported on this GPU.")


def benchmark(args, compute_type, handle, pid, seen_types):
    # Baseline is everything already on the card (desktop, other apps) plus this
    # process's CUDA context, measured before the model is allocated.
    torch.zeros(1, device=f"cuda:{args.device_index}")
    base_dev = device_vram(handle)
    base_proc = process_vram(handle, pid)

    load_start = time.perf_counter()
    model = WhisperModel(
        args.model, device="cuda", device_index=args.device_index, compute_type=compute_type,
    )
    load_s = time.perf_counter() - load_start

    # CTranslate2 silently resolves some requests to another type (e.g. `int8`
    # becomes `int8_float32` where float16 is unsupported). Skip the duplicate
    # rather than spending a full pass reproducing a row we already have.
    resolved = model.model.compute_type
    if resolved in seen_types:
        del model
        return None
    seen_types.add(resolved)

    transcribe_kwargs = dict(
        beam_size=args.beam_size, language=args.language,
        condition_on_previous_text=True, vad_filter=not args.no_vad,
    )

    if not args.no_warmup:
        # Forces lazy weight load, cuBLAS handles and kernel autotune, so the
        # measured pass reflects steady state rather than one-off setup.
        for _ in model.transcribe(args.warmup_audio or args.audio, **transcribe_kwargs)[0]:
            pass

    loaded_dev = device_vram(handle)
    loaded_proc = process_vram(handle, pid)

    with sample_gpu(handle, pid) as samples:
        start = time.perf_counter()
        segments, info = model.transcribe(args.audio, **transcribe_kwargs)
        n_segments = n_chars = 0
        first_at = None
        for segment in segments:
            if first_at is None:
                first_at = time.perf_counter() - start
            n_segments += 1
            n_chars += len(segment.text)
        elapsed = time.perf_counter() - start

    duration = info.duration
    record = {
        "gpu": torch.cuda.get_device_properties(args.device_index).name,
        "model": args.model,
        "compute_type": model.model.compute_type,
        "compute_type_requested": compute_type,
        "beam_size": args.beam_size,
        "vad_filter": not args.no_vad,
        "audio": args.audio,
        "audio_duration_s": round(duration, 2),
        "vad_speech_s": round(getattr(info, "duration_after_vad", duration), 2),
        "model_load_s": round(load_s, 2),
        "transcribe_s": round(elapsed, 2),
        "rtf": round(elapsed / duration, 4) if duration else None,
        "speedup_x": round(duration / elapsed, 1) if elapsed else None,
        "first_segment_s": round(first_at, 2) if first_at is not None else None,
        "segments": n_segments,
        "transcript_chars": n_chars,
    }

    # VRAM, split so the model's own footprint is separable from everything else.
    if loaded_proc is not None and base_proc is not None:
        peak_proc = max((s["proc_mem"] for s in samples if s["proc_mem"] is not None), default=loaded_proc)
        record.update({
            "vram_attribution": "per-process",
            "vram_proc_before_model_mib": round(base_proc / MIB),
            "vram_proc_model_mib": round((loaded_proc - base_proc) / MIB),
            "vram_proc_peak_mib": round(peak_proc / MIB),
            "vram_proc_transcribe_delta_mib": round((peak_proc - loaded_proc) / MIB),
        })
    else:
        record["vram_attribution"] = "device-wide only (driver did not attribute per-process memory)"

    peak_dev = max((s["dev_mem"] for s in samples), default=loaded_dev)
    # base_dev was read after this process built its CUDA context, so subtract
    # that back out to leave only what other processes hold.
    other_dev = base_dev - (base_proc or 0)
    record.update({
        "vram_device_other_mib": round(other_dev / MIB),
        "vram_device_at_start_mib": round(loaded_dev / MIB),
        "vram_device_peak_mib": round(peak_dev / MIB),
        "vram_device_total_mib": round(pynvml.nvmlDeviceGetMemoryInfo(handle).total / MIB),
    })

    if len(samples) >= 2:
        # Drop sample 0: it is taken before transcription has done any work.
        util = [s["util"] for s in samples[1:]]
        power = [s["power"] for s in samples[1:] if s["power"] is not None]
        record.update({
            "gpu_util_avg_pct": round(fmean(util), 1),
            "gpu_util_peak_pct": max(util),
            "telemetry_samples": len(util),
        })
        if power:
            joules = energy_joules(samples)
            record.update({
                "power_avg_w": round(fmean(power), 1),
                "power_peak_w": round(max(power), 1),
                "energy_j": round(joules, 1) if joules else None,
                "energy_wh": round(joules / 3600, 3) if joules else None,
            })
    del model
    return record


def report(records, supported):
    first = records[0]
    print()
    print(f"GPU            : {first['gpu']}  ({first['vram_device_total_mib']} MiB total)")
    print(f"Model          : {first['model']}")
    print(f"Audio          : {first['audio']}")
    vad_note = f" ({first['vad_speech_s']} s after VAD)" if first["vad_filter"] else " (VAD disabled)"
    print(f"                 {first['audio_duration_s']} s{vad_note}")
    print(f"Supported types: {', '.join(sorted(supported))}")
    print(f"Other VRAM on card (not this process): {first['vram_device_other_mib']} MiB")
    print()

    per_proc = first.get("vram_attribution") == "per-process"
    header = f"{'compute type':>16} {'beam':>5} {'time':>8} {'RTF':>7} {'speed':>7}"
    header += f" {'VRAM model':>11} {'VRAM peak':>10}" if per_proc else f" {'dev VRAM pk':>11}"
    header += f" {'util':>6} {'power':>7} {'energy':>8}"
    print(header)
    print("-" * len(header))
    for r in records:
        row = (f"{r['compute_type']:>16} {r['beam_size']:>5} {r['transcribe_s']:>7.2f}s "
               f"{r['rtf']:>7.4f} {r['speedup_x']:>6.1f}x")
        if per_proc:
            row += f" {r['vram_proc_model_mib']:>7} MiB {r['vram_proc_peak_mib']:>6} MiB"
        else:
            row += f" {r['vram_device_peak_mib']:>7} MiB"
        row += (f" {r.get('gpu_util_avg_pct', 0):>5.1f}% {r.get('power_avg_w', 0):>6.1f}W"
                f" {r.get('energy_j', 0):>7.1f}J")
        print(row)

    print()
    if per_proc:
        print("VRAM attributed to this process only (NVML per-PID):")
        for r in records:
            print(f"  {r['compute_type']:>16}: CUDA context {r['vram_proc_before_model_mib']} MiB"
                  f" + model {r['vram_proc_model_mib']} MiB"
                  f" + transcribe {r['vram_proc_transcribe_delta_mib']} MiB"
                  f" = {r['vram_proc_peak_mib']} MiB peak")
    else:
        print(f"note: {first['vram_attribution']}")
        print("      Device-wide numbers include other processes on this GPU.")
    print()
    print("Model load time: " + ", ".join(f"{r['compute_type']} {r['model_load_s']}s" for r in records))
    print("Latency to first segment: "
          + ", ".join(f"{r['compute_type']} {r['first_segment_s']}s" for r in records))
    print()
    print("Transcript size varies with settings (segments/chars below); this measures SPEED,")
    print("not accuracy. Comparing beam sizes for quality needs a WER check against references.")
    for r in records:
        print(f"  {r['compute_type']:>16} beam={r['beam_size']}: "
              f"{r['segments']} segments, {r['transcript_chars']} chars")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", required=True, help="audio file to transcribe")
    p.add_argument("--warmup-audio", help="file for the warmup pass (default: --audio)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--compute-type", default="auto",
                   help="'auto' picks the fastest this GPU supports (default)")
    p.add_argument("--all-compute-types", action="store_true",
                   help="sweep every compute type this GPU supports")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--language", default="zh")
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--no-vad", action="store_true", help="disable the VAD filter")
    p.add_argument("--no-warmup", action="store_true",
                   help="skip the warmup pass (includes one-off CUDA setup in the timing)")
    p.add_argument("--json", action="store_true", help="emit JSON records instead of a report")
    args = p.parse_args()

    if not os.path.isfile(args.audio):
        sys.exit(f"error: audio file not found: {args.audio}")
    if not torch.cuda.is_available():
        sys.exit("error: no CUDA device available.")

    compute_types, supported = resolve_compute_types(args.compute_type, args.all_compute_types)
    pid = os.getpid()
    records = []
    seen_types = set()
    with nvml(args.device_index) as handle:
        for compute_type in compute_types:
            if not args.json:
                print(f"running {compute_type} ...", file=sys.stderr)
            record = benchmark(args, compute_type, handle, pid, seen_types)
            if record is None:
                if not args.json:
                    print(f"  skipped: resolves to an already-measured type", file=sys.stderr)
                continue
            records.append(record)

    if not records:
        sys.exit("error: no benchmark runs completed.")

    if args.json:
        for record in records:
            print(json.dumps(record))
    else:
        report(records, supported)


if __name__ == "__main__":
    main()
