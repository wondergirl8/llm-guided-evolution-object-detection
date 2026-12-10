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

With --live, frames are instead released at their real times (a frame every
10 or 33.3 ms of wall clock, like a camera) and each config runs twice:
"sequential" builds then predicts each frame in one thread, "pipelined" builds
the next frame in a second thread while the model runs on the current one. The
delay from each window closing to its detection is measured directly, and a
config keeps up when that delay does not grow over the run.

Scores do not depend on this: it measures speed only. Run it on one GPU type
(e.g. H200) on several nodes, as the mentors asked, and compare nodes.
"""

import argparse
import json
import os
import queue
import statistics
import threading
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
from fred_events import (BACKGROUND, HEIGHT, NEGATIVE, POSITIVE, WIDTH,  # on sys.path via proxy_data
                         load_events, render)

FINAL_RUNS = "final_runs"
# (name, window_us, final_runs/<run>/model.pt): YOLO11n at both windows, and the evolved model.
CONFIGS = (
    ("yolo11n_33.3ms", 33333, "yolo11n_released_sgd_seed1"),
    ("yolo11n_10ms", 10000, "yolo11n_raw_w10000_palette_sgd_seed1"),
    ("evolved_10ms", 10000, "xXxiNjKaQJ0ncqTsHWTkI5uE6m5_raw_w10000_palette_sgd_seed1"),
)
# Palette colours in BGR, the channel order the model is given.
BACKGROUND_BGR, NEGATIVE_BGR, POSITIVE_BGR = (np.array(c[::-1], np.uint8)
                                              for c in (BACKGROUND, NEGATIVE, POSITIVE))
BACKGROUND_FRAME = np.empty((HEIGHT, WIDTH, 3), np.uint8)
BACKGROUND_FRAME[:] = BACKGROUND_BGR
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


def render_bgr(window):
    """The palette frame of render(), drawn straight into BGR with one copy.

    render() fills a new image, wraps it in a PIL image, and the caller copies it
    back to numpy and again to flip RGB to BGR: three full 1280x720 copies per
    frame. This copies a pre-filled background once and draws the events into it
    with the same last-event-wins assignment, so the pixels are identical
    (tests/test_live_latency.py checks it against render()).
    """
    image = BACKGROUND_FRAME.copy()
    image[window["y"], window["x"]] = np.where((window["p"] == 1)[:, None],
                                               POSITIVE_BGR, NEGATIVE_BGR)
    return image


def build_frame(events, t, end, window_us, fast=False):
    """BGR image of the events in (end - window_us, end), and how many events it holds.

    fast draws with render_bgr instead of fred_events.render (same pixels).

    t is events["t"] as one contiguous array: a live buffer holds the recent
    events' times together. Searching the strided view events["t"] instead copies
    the whole recording on every call (~16 ms for 9M events), a cost a live
    detector would not have.
    """
    window = events[np.searchsorted(t, end - window_us, "right"):np.searchsorted(t, end, "left")]
    if fast:
        return render_bgr(window), len(window)
    image = np.asarray(render(window, end, window_us, "palette"))
    # Ultralytics reads numpy arrays as BGR, like final_eval's adapter passes them.
    return np.ascontiguousarray(image[..., ::-1]), len(window)


def predict_frame(model, bgr, settings, sync):
    sync()
    result = model.predict(bgr, imgsz=settings["img_width"], conf=settings["eval_conf"],
                           iou=settings["nms_iou"], device=settings["ultralytics_device"],
                           verbose=False)[0]
    sync()
    return result


def gpu_sync(device):
    return torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)


def time_config(model, events, window_us, settings, device):
    """Build and predict every frame of one sequence at one window; per-frame times in ms."""
    sync = gpu_sync(device)
    t = np.ascontiguousarray(events["t"])
    frames = []
    for end in frame_ends(events, window_us, settings["seconds"]):
        start = time.perf_counter()
        bgr, count = build_frame(events, t, end, window_us, settings.get("fast_render", False))
        built = time.perf_counter()
        result = predict_frame(model, bgr, settings, sync)
        finished = time.perf_counter()
        frames.append({
            "build": (built - start) * 1000, "model": (finished - built) * 1000,
            **{stage: ms for stage, ms in result.speed.items()},
            "events": count, "boxes": len(result.boxes),
        })
    return frames


def run_paced(model, events, window_us, settings, device, pipelined):
    """Release each frame at its real time and detect it; per-frame times and delay in ms.

    Frame k's window closes (end_k - stream start) after the wall-clock start.
    Sequential: one thread waits for the window, builds the frame, predicts it.
    Pipelined: a second thread waits and builds frames into a short queue while
    the main thread predicts, so the next frame is built during this one's
    model run. delay = detection time - window close time.
    """
    sync = gpu_sync(device)
    t = np.ascontiguousarray(events["t"])
    ends = frame_ends(events, window_us, settings["seconds"])
    origin = time.perf_counter() + 0.2
    closes = [origin + (end - ends[0] + window_us) / 1_000_000 for end in ends]
    records = [None] * len(ends)

    def build(k):
        wait = closes[k] - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        start = time.perf_counter()
        bgr, count = build_frame(events, t, ends[k], window_us, settings.get("fast_render", False))
        return bgr, count, (time.perf_counter() - start) * 1000

    def detect(k, bgr, count, build_ms):
        start = time.perf_counter()
        result = predict_frame(model, bgr, settings, sync)
        done = time.perf_counter()
        records[k] = {"build": build_ms, "model": (done - start) * 1000,
                      "delay": (done - closes[k]) * 1000, "done": done, "events": count,
                      "boxes": len(result.boxes)}

    if not pipelined:
        for k in range(len(ends)):
            detect(k, *build(k))
        return records
    built = queue.Queue(maxsize=4)

    def producer():
        for k in range(len(ends)):
            built.put((k, *build(k)))
        built.put(None)

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    while (item := built.get()) is not None:
        detect(*item)
    thread.join()
    return records


def summarize_paced(name, window_us, run, schedule, records, sequences):
    """records: one list per sequence from run_paced."""
    window_ms = window_us / 1000
    timed, drifts, rates = [], [], []
    for frames in records:
        frames = frames[WARMUP_FRAMES:] if len(frames) > 2 * WARMUP_FRAMES else frames
        timed.extend(frames)
        tenth = max(1, len(frames) // 10)
        drifts.append(statistics.mean(f["delay"] for f in frames[-tenth:])
                      - statistics.mean(f["delay"] for f in frames[:tenth]))
        rates.append((len(frames) - 1) / (frames[-1]["done"] - frames[0]["done"]))
    drift = max(drifts)
    return {
        "config": name, "schedule": schedule, "window_ms": window_ms,
        "frames_per_second_needed": 1000 / window_ms, "model_run": run, "sequences": sequences,
        "frames": len(timed),
        "ms_per_frame": {key: stats([f[key] for f in timed]) for key in ("build", "model", "events")},
        "delay_after_window_ms": stats([f["delay"] for f in timed]),
        "delay_growth_ms": drift, "frames_per_second_done": min(rates),
        # A pipeline that keeps up has a steady delay; one that falls behind adds
        # about (step - window) per frame, so its delay climbs through the run.
        "keeps_up": drift < window_ms,
    }


def print_paced_table(results, gpu, node):
    print(f"\nreal-time replay on {gpu} ({node}), ms, mean (p95)")
    header = ("config", "schedule", "build", "model", "fps done", "needed", "delay",
              "growth", "keeps up")
    print(" | ".join(f"{h:>12}" for h in header))
    for r in results:
        s, d = r["ms_per_frame"], r["delay_after_window_ms"]
        cells = (r["config"], r["schedule"], f"{s['build']['mean']:.2f} ({s['build']['p95']:.2f})",
                 f"{s['model']['mean']:.2f} ({s['model']['p95']:.2f})",
                 f"{r['frames_per_second_done']:.0f}", f"{r['frames_per_second_needed']:.0f}",
                 f"{d['mean']:.1f} ({d['p95']:.1f})", f"{r['delay_growth_ms']:.1f}",
                 "yes" if r["keeps_up"] else "NO")
        print(" | ".join(f"{c:>12}" for c in cells))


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
    parser.add_argument("--live", action="store_true",
                        help="Release frames at their real times and compare sequential with "
                             "pipelined build + predict (takes --seconds of wall clock per run)")
    parser.add_argument("--fast_render", action="store_true",
                        help="Build frames with render_bgr (same pixels, one copy instead of three)")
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
                "ultralytics_device": 0 if args.device.startswith("cuda") else "cpu",
                "fast_render": args.fast_render}
    configs = [c for c in CONFIGS if c[0] in args.configs]
    models = {}
    for name, _, run in configs:
        checkpoint = data_root / FINAL_RUNS / run / "model.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"{checkpoint} missing")
        models[name] = YOLO(str(checkpoint), task="detect")
        if args.live:  # CUDA start-up and first-call allocation, before any frame is timed
            for _ in range(20):
                predict_frame(models[name], np.zeros((720, 1280, 3), np.uint8), settings,
                              gpu_sync(args.device))
    schedules = ("sequential", "pipelined")
    paced = {(name, schedule): [] for name, _, _ in configs for schedule in schedules}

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
            if args.live:
                for schedule in schedules:
                    records = run_paced(models[name], events, window_us, settings, args.device,
                                        schedule == "pipelined")
                    paced[name, schedule].append(records)
                    print(f"  {name} {schedule}: {len(records)} frames, delay "
                          f"{statistics.mean(f['delay'] for f in records):.1f} ms mean, "
                          f"{records[-1]['delay']:.1f} ms at the end", flush=True)
                continue
            timed = time_config(models[name], events, window_us, settings, args.device)
            frames[name].extend(timed)
            print(f"  {name}: {len(timed)} frames, build {statistics.mean(f['build'] for f in timed):.2f} ms,"
                  f" model {statistics.mean(f['model'] for f in timed):.2f} ms", flush=True)
        del events

    gpu = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    node = os.environ.get("SLURMD_NODENAME", os.uname().nodename)
    if args.live:
        results = [summarize_paced(name, window_us, run, schedule, paced[name, schedule], sequences)
                   for name, window_us, run in configs for schedule in schedules]
    else:
        results = [summarize(name, window_us, run, frames[name], sequences)
                   for name, window_us, run in configs]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gpu": gpu, "node": node, "seconds_per_sequence": args.seconds,
                               "img_width": settings["img_width"], "batch_size": 1,
                               "live": args.live, "fast_render": args.fast_render,
                               "results": results}, indent=2) + "\n")
    (print_paced_table if args.live else print_table)(results, gpu, node)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
