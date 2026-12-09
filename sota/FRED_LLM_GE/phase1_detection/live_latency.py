"""Time the event-to-detection pipeline as it would run live, at 10 ms and 33.3 ms windows.

    uv run python sota/FRED_LLM_GE/phase1_detection/live_latency.py --out <dir>/live_latency.json

final_eval.py scores frames rendered ahead of time, so its timing covers only
the model. A live detector also has to wait for each window's events and build
the frame from them, one frame at a time, as the events arrive. This replays
the raw events of a few challenging_test sequences in that order: for each
window it cuts the stream into back-to-back windows (a frame every 10 ms or
33.3 ms), builds each frame with the same renderer as the experiments
(data/fred_events.py: at 33.3 ms palette it reproduces the released frames),
and runs a trained model on it alone (batch 1, same image size, confidence and
NMS settings as final_eval). Per frame it records

    build      events in the window -> RGB image (CPU)
    model      the whole predict call, GPU synchronized: preprocess + inference
               + postprocess (NMS), each also reported by Ultralytics

and then replays the measured times on the real-time schedule: frame k is
ready when its window closes, and starts once it is ready and frame k-1 is
done. "delay" is the time from a window closing to its detection, including
any wait behind earlier frames, so it keeps growing when the pipeline cannot
keep up; the newest event in a frame is "delay" old at detection, the oldest
"window + delay". Decoding the camera's compressed events (ECF) is not timed:
a camera driver delivers decoded events.

Scores do not depend on this: it measures speed only. Run it on one GPU type
(e.g. H200) on several nodes, as the mentors asked, and compare nodes.
"""

import argparse
import json
import os
import statistics
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

try:
    from .final_eval import DEFAULT_PROTOCOL, FRED_DIR, challenging_split, load_protocol
    from .fred_splits import downloaded_sequence
except ImportError:
    from final_eval import DEFAULT_PROTOCOL, FRED_DIR, challenging_split, load_protocol
    from fred_splits import downloaded_sequence
from fred_events import load_events, render  # on sys.path via proxy_data

FINAL_RUNS = "final_runs"
# (name, window_us, final_runs/<run>/model.pt): YOLO11n at both windows, and the evolved model.
CONFIGS = (
    ("yolo11n_33.3ms", 33333, "yolo11n_released_sgd_seed1"),
    ("yolo11n_10ms", 10000, "yolo11n_raw_w10000_palette_sgd_seed1"),
    ("evolved_10ms", 10000, "xXxiNjKaQJ0ncqTsHWTkI5uE6m5_raw_w10000_palette_sgd_seed1"),
)
WARMUP_FRAMES = 50  # timed but dropped: CUDA start-up and first-call allocation


def stats(values):
    ordered = sorted(values)
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            "max": ordered[-1]}


def replay(process_ms, window_ms):
    """Delay from each window closing to its detection, frames handled one at a time in order."""
    done, delays = 0.0, []
    for k, process in enumerate(process_ms):
        ready = (k + 1) * window_ms  # window k closes
        done = max(ready, done) + process
        delays.append(done - ready)
    return delays


def frame_ends(events, window_us, seconds):
    """Back-to-back window ends over the first `seconds` of a sequence's events."""
    start = int(events["t"][0])
    stop = min(int(events["t"][-1]), start + int(seconds * 1_000_000))
    return list(range(start + window_us, stop + 1, window_us))


def time_config(model, events, window_us, settings, device):
    """Build and predict every frame of one sequence at one window; per-frame times in ms."""
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    # A live buffer holds the recent events with their times in one array. events["t"]
    # is a strided view of the whole recording, and searching it copies all of it on
    # every call (~16 ms for 9M events), a cost a live detector would not have.
    t = np.ascontiguousarray(events["t"])
    frames = []
    for end in frame_ends(events, window_us, settings["seconds"]):
        start = time.perf_counter()
        window = events[np.searchsorted(t, end - window_us, "right"):np.searchsorted(t, end, "left")]
        image = np.asarray(render(window, end, window_us, "palette"))
        # Ultralytics reads numpy arrays as BGR, like final_eval's adapter passes them.
        bgr = np.ascontiguousarray(image[..., ::-1])
        built = time.perf_counter()
        sync()
        model_start = time.perf_counter()
        result = model.predict(bgr, imgsz=settings["img_width"], conf=settings["eval_conf"],
                               iou=settings["nms_iou"], device=settings["ultralytics_device"],
                               verbose=False)[0]
        sync()
        finished = time.perf_counter()
        frames.append({
            "build": (built - start) * 1000, "model": (finished - model_start) * 1000,
            **{stage: ms for stage, ms in result.speed.items()},
            "events": len(window),
            "boxes": len(result.boxes),
        })
    return frames


def summarize(name, window_us, run, frames, sequences):
    timed = frames[WARMUP_FRAMES:] if len(frames) > 2 * WARMUP_FRAMES else frames
    window_ms = window_us / 1000
    process = [f["build"] + f["model"] for f in timed]
    delay = replay(process, window_ms)
    stages = {key: stats([f[key] for f in timed])
              for key in ("build", "model", "preprocess", "inference", "postprocess", "events")}
    return {
        "config": name, "window_ms": window_ms, "frames_per_second_needed": 1000 / window_ms,
        "model_run": run, "sequences": sequences, "frames": len(timed),
        "warmup_frames_dropped": len(frames) - len(timed),
        "ms_per_frame": stages, "process_ms": stats(process),
        "max_frames_per_second": 1000 / statistics.mean(process),
        "keeps_up": statistics.mean(process) < window_ms,
        "delay_after_window_ms": stats(delay),
        "newest_event_age_ms": statistics.mean(delay),
        "oldest_event_age_ms": window_ms + statistics.mean(delay),
    }


def print_table(results, gpu, node):
    print(f"\nlive latency on {gpu} ({node}), ms per frame, mean (p95)")
    header = ("config", "window", "build", "model", "inference", "process", "max fps",
              "needed", "keeps up", "delay", "event age")
    print(" | ".join(f"{h:>10}" for h in header))
    for r in results:
        s = r["ms_per_frame"]
        cells = (r["config"], f"{r['window_ms']:.1f}",
                 f"{s['build']['mean']:.2f} ({s['build']['p95']:.2f})",
                 f"{s['model']['mean']:.2f} ({s['model']['p95']:.2f})",
                 f"{s['inference']['mean']:.2f}",
                 f"{r['process_ms']['mean']:.2f} ({r['process_ms']['p95']:.2f})",
                 f"{r['max_frames_per_second']:.0f}", f"{r['frames_per_second_needed']:.0f}",
                 "yes" if r["keeps_up"] else "NO",
                 f"{r['delay_after_window_ms']['mean']:.2f}",
                 f"{r['newest_event_age_ms']:.1f}-{r['oldest_event_age_ms']:.1f}")
        print(" | ".join(f"{c:>10}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description="Time the live event-to-detection pipeline")
    parser.add_argument("--out", required=True, help="JSON file for the results")
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--sequences", nargs="*", default=None,
                        help="challenging_test sequence ids (default: first, middle and last)")
    parser.add_argument("--seconds", type=float, default=30.0,
                        help="Seconds of each sequence's event stream to replay")
    parser.add_argument("--configs", nargs="*", default=[c[0] for c in CONFIGS],
                        choices=[c[0] for c in CONFIGS])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("gpu_unavailable: GPU allocated but CUDA is unavailable on this node")

    from ultralytics import YOLO

    protocol = load_protocol(args.protocol)
    challenging, proxy = protocol["challenging"], protocol["proxy"]
    data_root = FRED_DIR / challenging["data_root"]
    _, test = challenging_split(data_root)
    folders = dict(test)
    sequences = args.sequences or [test[0][0], test[len(test) // 2][0], test[-1][0]]
    unknown = [s for s in sequences if s not in folders]
    if unknown:
        raise SystemExit(f"not challenging_test sequences: {unknown}")
    settings = {"img_width": challenging["final"]["img_width"], "eval_conf": proxy["eval_conf"],
                "nms_iou": proxy["nms_iou"], "seconds": args.seconds,
                "ultralytics_device": 0 if args.device.startswith("cuda") else "cpu"}
    configs = [c for c in CONFIGS if c[0] in args.configs]
    models = {}
    for name, _, run in configs:
        checkpoint = data_root / FINAL_RUNS / run / "model.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"{checkpoint} missing")
        models[name] = YOLO(str(checkpoint), task="detect")

    frames = {name: [] for name, _, _ in configs}
    download_dir = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "live_latency"
    for sequence in sequences:
        load_start = time.time()
        with downloaded_sequence(folders[sequence], sequence, download_dir) as archive:
            with zipfile.ZipFile(archive) as zip_file, \
                    tempfile.TemporaryDirectory(dir=download_dir) as temp:
                events = load_events(zip_file.extract(f"{int(sequence)}/Event/events.hdf5", temp))
        print(f"sequence {sequence}: {len(events)} events loaded in {time.time() - load_start:.0f} s",
              flush=True)
        for name, window_us, _ in configs:
            timed = time_config(models[name], events, window_us, settings, args.device)
            frames[name].extend(timed)
            print(f"  {name}: {len(timed)} frames, build {statistics.mean(f['build'] for f in timed):.2f} ms,"
                  f" model {statistics.mean(f['model'] for f in timed):.2f} ms", flush=True)
        del events

    gpu = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    node = os.environ.get("SLURMD_NODENAME", os.uname().nodename)
    results = [summarize(name, window_us, run, frames[name], sequences)
               for name, window_us, run in configs]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gpu": gpu, "node": node, "seconds_per_sequence": args.seconds,
                               "img_width": settings["img_width"], "batch_size": 1,
                               "results": results}, indent=2) + "\n")
    print_table(results, gpu, node)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
