"""Train a supported detector on FRED challenging_train and score challenging_test once.

    uv run python -m sota.FRED_LLM_GE.phase1_detection.final_eval --name yolo11n_scratch
    uv run python -m sota.FRED_LLM_GE.phase1_detection.final_eval --name best_evolved \\
        --model network_REPLACE_ID --variant_dir fred_runs/REPLACE_TAG/candidates/models
    uv run python -m sota.FRED_LLM_GE.phase1_detection.final_eval \\
        --family yolo26_p2 --name yolo26n_p2_scratch
    uv run python -m sota.FRED_LLM_GE.phase1_detection.final_eval --family dfine --name frozen_dfine --dfine-reg-max 32
    # optional: start from COCO-pretrained weights where layers match
    uv run python -m sota.FRED_LLM_GE.phase1_detection.final_eval --name yolo11n_coco \\
        --weights yolo11n.pt

Training uses the dataset written by export_split.py --set final (official
challenging_train, every <train_frame_step>th frame). The trained model is then run on every frame
of the official challenging_test split (downloaded a sequence at a time) and scored
by map_reporter in held-out mode; the YOLO11 report goes to
<data_root>/held_out_reports/<name>_evaluation.json and YOLO26-P2 artifacts
go under <data_root>/yolo26_p2/ and D-FINE artifacts under <data_root>/dfine/.
Use this only on models
whose selection is already frozen: test results must not feed back into search.
"""

import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

try:
    from . import map_reporter
    from .adapters.dfine import DFINEAdapter
    from .adapters.ultralytics_yolo11 import UltralyticsYolo11Adapter, _ultralytics_device
    from .adapters.ultralytics_yolo26_p2 import UltralyticsYolo26P2Adapter
    from .candidate_runner import code_revision, load_protocol, sha256_file
    from .export_split import events_from_tag, events_suffix
    from .fred_splits import challenging_split, sequence_frames
    from .proxy_data import REVISION, STEP_US, load_annotations, load_exported_split
    from .result_contract import validate_gene_id
except ImportError:
    import map_reporter
    from adapters.dfine import DFINEAdapter
    from adapters.ultralytics_yolo11 import UltralyticsYolo11Adapter, _ultralytics_device
    from adapters.ultralytics_yolo26_p2 import UltralyticsYolo26P2Adapter
    from candidate_runner import code_revision, load_protocol, sha256_file
    from export_split import events_from_tag, events_suffix
    from fred_splits import challenging_split, sequence_frames
    from proxy_data import REVISION, STEP_US, load_annotations, load_exported_split
    from result_contract import validate_gene_id

FRED_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = FRED_DIR / "configs" / "phase1" / "protocol.yaml"
FINAL_ADAPTERS = {"yolo11": UltralyticsYolo11Adapter,
                  "yolo26_p2": UltralyticsYolo26P2Adapter,
                  "dfine": DFINEAdapter}


def predict_test_split(adapter, model, test, settings, device, report_dir):
    """Read every test frame, predict in batches, pair with ground truth."""
    frames, expected = [], []
    batch, pending = [], []

    def flush():
        for (sample_id, target, size), (boxes, scores) in zip(
                pending, adapter.predict(model, torch.stack(batch), settings, device)):
            width, height = size
            kept = [([max(0.0, x1), max(0.0, y1), min(width, x2), min(height, y2)], min(1.0, s))
                    for (x1, y1, x2, y2), s in zip(boxes.tolist(), scores.tolist())]
            kept = [(b, s) for b, s in kept if b[2] > b[0] and b[3] > b[1]]
            frames.append({
                "sample_id": sample_id, "width": width, "height": height,
                "target": {"boxes": target, "labels": [0] * len(target)},
                "prediction": {"boxes": [b for b, _ in kept], "labels": [0] * len(kept),
                               "scores": [s for _, s in kept]},
            })
        batch.clear()
        pending.clear()

    for number, (sequence, folder) in enumerate(test, 1):
        annotations, count = None, 0
        report = report_dir / f"bad_timestamps_test_{sequence}.csv"
        for image, timestamp in sequence_frames(folder, sequence, report,
                                                settings["test_frame_step"], report_dir / "downloads",
                                                events=settings.get("events")):
            image = image.convert("RGB")
            if annotations is None:
                annotations = load_annotations(folder, sequence, *image.size)
            frame_index = round(timestamp * 1_000_000 / STEP_US)
            sample_id = f"{folder}/{sequence}:{frame_index}"
            expected.append(sample_id)
            batch.append(torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1))
            pending.append((sample_id, annotations.get(frame_index, []), image.size))
            count += 1
            if len(batch) == settings["batch_size"]:
                flush()
        if batch:
            flush()
        print(f"test {number}/{len(test)} {folder}/{sequence}: {count} frames", flush=True)
    return frames, expected


def yolo26_recovery_source(out, data_yaml, seed, epochs, final, training_overrides):
    """Select a saved final model or a resumable checkpoint without changing the run."""
    model_path = out / "model.pt"
    last_path = out / "train" / "weights" / "last.pt"
    source = model_path if model_path.is_file() else last_path
    if not source.is_file():
        raise FileNotFoundError(f"no model.pt or train/weights/last.pt in {out}")
    saved = torch.load(source, map_location="cpu", weights_only=False)
    training = saved.get("train_args") or {}
    expected = {"seed": seed, "epochs": epochs, "imgsz": final["img_width"],
                "batch": final["batch_size"], **training_overrides}
    for key, value in expected.items():
        if training.get(key) != value:
            raise ValueError(f"{source}: training {key}={training.get(key)!r}, expected {value!r}")
    if Path(training.get("data", "")).resolve() != data_yaml.resolve():
        raise ValueError(f"{source}: training dataset does not match {data_yaml}")
    history = out / "train" / "results.csv"
    if not history.is_file():
        raise FileNotFoundError(f"{source}: training history missing: {history}")
    with history.open(newline="") as handle:
        completed_epochs = [int(row["epoch"]) for row in csv.DictReader(handle)]
    if completed_epochs != list(range(1, len(completed_epochs) + 1)) or len(completed_epochs) > epochs:
        raise ValueError(f"{source}: invalid training history in {history}")
    saved_epoch = saved.get("epoch")
    if type(saved_epoch) is not int or not -1 <= saved_epoch < epochs:
        raise ValueError(f"{source}: invalid saved epoch {saved_epoch!r} for {epochs} epochs")
    # Ultralytics strips completed checkpoints, setting epoch=-1 and removing
    # optimizer state. The 50-row training history establishes completion.
    completed = len(completed_epochs) if saved_epoch == -1 else saved_epoch + 1
    if saved_epoch == -1 and completed != epochs:
        raise ValueError(f"{source}: stripped checkpoint without {epochs} completed epochs")
    if source == model_path and completed != epochs:
        raise ValueError(f"{source}: final model has only {completed}/{epochs} epochs")
    if completed < epochs and saved.get("optimizer") is None:
        raise ValueError(f"{source}: optimizer state missing; cannot resume training")
    return source, completed, sha256_file(source)


def main():
    parser = argparse.ArgumentParser(description="Final train + held-out test on FRED challenging")
    parser.add_argument("--family", choices=FINAL_ADAPTERS, default="yolo11")
    parser.add_argument("--name", required=True, help="Report name, e.g. yolo11n_scratch")
    parser.add_argument("--model", default="network",
                        help='"network" for the seed or network_<id> for an evolved candidate')
    parser.add_argument("--variant_dir", default=None,
                        help="Folder holding network_<id>.py (the run's models dir)")
    parser.add_argument("--weights", default=None,
                        help="Optional pretrained checkpoint (e.g. yolo11n.pt); default from scratch")
    parser.add_argument("--dfine-reg-max", type=int,
                        help="Frozen D-FINE refinement-bin count selected on search validation")
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--events", default=None,
                        help='Event frames, e.g. "raw_w10000_polarity" (default: protocol\'s '
                             "challenging.events)")
    parser.add_argument("--epochs", type=int, default=None, help="Override protocol final.epochs")
    parser.add_argument("--seed", type=int, default=None,
                        help="Training seed (default protocol proxy.seed); repeat with others to confirm")
    parser.add_argument("--recover", action="store_true",
                        help="YOLO26 only: resume an incomplete final run or test its saved 50-epoch model")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    validate_gene_id(args.name)
    if args.recover and (args.family != "yolo26_p2" or args.weights is not None
                         or args.epochs is not None):
        parser.error("--recover requires YOLO26 final defaults and no --weights or --epochs")
    if args.family == "dfine":
        if args.weights is not None:
            parser.error("D-FINE final training starts from scratch; --weights is unsupported")
        if args.dfine_reg_max is not None:
            if args.dfine_reg_max < 4 or args.dfine_reg_max % 2:
                parser.error("--dfine-reg-max must be an even integer of at least 4")
    elif args.dfine_reg_max is not None:
        parser.error("--dfine-reg-max requires --family dfine")

    start = time.time()
    protocol = load_protocol(args.protocol)
    challenging, proxy = protocol["challenging"], protocol["proxy"]
    final = challenging["final"]
    epochs = args.epochs or final["epochs"]
    seed = proxy["seed"] if args.seed is None else args.seed
    if args.family == "dfine" and args.dfine_reg_max is not None:
        protocol["families"]["dfine"]["model"]["reg_max"] = args.dfine_reg_max
    data_root = FRED_DIR / challenging["data_root"]
    events = events_from_tag(args.events) if args.events else challenging.get("events")
    data_yaml = (data_root / f"final_train_step{final['train_frame_step']}{events_suffix(events)}"
                 / "data.yaml")
    if not data_yaml.is_file():
        raise SystemExit(f"{data_yaml} missing: run export_split.py --set final "
                         "(all shards, then --finalize)")
    train, test = challenging_split(data_root)
    artifact_root = data_root if args.family == "yolo11" else data_root / args.family
    out = artifact_root / "final_runs" / args.name
    report = artifact_root / "held_out_reports" / f"{args.name}_evaluation.json"
    if args.recover and (not out.is_dir() or report.exists()):
        parser.error(f"recovery requires an existing unfinished run: {out}")
    if args.family == "dfine" and (
        (out / "model.pt").exists() or
        (artifact_root / "held_out_reports" / f"{args.name}_evaluation.json").exists()
    ):
        parser.error(f"D-FINE final run already exists: {args.name}")
    out.mkdir(parents=True, exist_ok=True)

    if args.family == "dfine":
        torch.manual_seed(seed)
    adapter = FINAL_ADAPTERS[args.family](protocol["families"][args.family], FRED_DIR)
    training_overrides = adapter.training_overrides() if args.family != "dfine" else {}
    if args.family == "yolo26_p2":
        training_overrides = {**training_overrides, **adapter.settings["final_training"]}
    variant_path = adapter.variant_path(args.model, args.variant_dir)
    model = adapter.build(variant_path, num_classes=1, device=args.device)
    params = adapter.param_count(model)
    recovery = None
    if args.recover:
        source, completed, source_identity = yolo26_recovery_source(
            out, data_yaml, seed, epochs, final, training_overrides)
        from ultralytics import YOLO
        model = YOLO(str(source), task="detect")
        if adapter.param_count(model) != params:
            raise ValueError(f"{source}: parameter count differs from {variant_path}")
        recovery = {"source_checkpoint_identity": source_identity,
                    "completed_epochs_before_recovery": completed,
                    "mode": "evaluate_only" if completed == epochs else "resume_training"}
    weights_description = str(source) if args.recover else args.weights or "scratch"
    print(f"{args.name}: {variant_path.name}, {params} params, weights={weights_description}, "
          f"{epochs} epochs, seed {seed}", flush=True)

    checkpoint = out / "model.pt"
    if args.family == "dfine":
        training = load_exported_split(data_yaml.parent, train)
        adapter.train(model, training, dict(proxy, epochs=epochs,
                                            batch_size=final["batch_size"], seed=seed),
                      args.device)
        adapter.save(model, checkpoint)
    elif not args.recover or recovery["mode"] == "resume_training":
        model.train(
            data=str(data_yaml), epochs=epochs, imgsz=final["img_width"], batch=final["batch_size"],
            seed=seed, deterministic=True, pretrained=args.weights or False,
            device=_ultralytics_device(args.device), workers=adapter.settings.get("workers", 8),
            project=str(out), name="train", exist_ok=True, val=False, plots=False, verbose=False,
            **({"resume": True} if args.recover else {}),
            **training_overrides,
        )
        if args.family == "yolo26_p2":
            actual_optimizer = type(model.trainer.optimizer).__name__
            if actual_optimizer != training_overrides["optimizer"]:
                raise RuntimeError(
                    f"YOLO26 final training used {actual_optimizer}, expected "
                    f"{training_overrides['optimizer']}")
        model.save(checkpoint)
    elif not checkpoint.is_file():
        model.save(checkpoint)

    settings = {"events": events, "img_width": final["img_width"], "eval_conf": proxy["eval_conf"],
                "nms_iou": proxy["nms_iou"], "batch_size": final["batch_size"],
                "test_frame_step": final["test_frame_step"]}
    frames, expected = predict_test_split(adapter, model, test, settings, args.device, out)

    config = {"family": args.family, "final": final, "proxy_eval": settings, "epochs": epochs,
              "seed": seed,
              "weights": args.weights, "variant": variant_path.name}
    if args.family == "yolo26_p2":
        config["training_overrides"] = training_overrides
    if args.family == "dfine":
        config["family_settings"] = adapter.settings
    split_files = data_root / "splits"
    metadata = {
        "dataset_revision": REVISION,
        "manifest_identity": hashlib.sha256(b"".join(
            (split_files / f"{s}_split.txt").read_bytes()
            for s in ("challenging_train", "challenging_test"))).hexdigest(),
        "split_identity": (f"train=challenging_train(step {final['train_frame_step']});"
                           f"test=challenging_test(step {final['test_frame_step']})"),
        "annotation_policy": "fred_coordinates_txt_clipped_to_image",
        "model_identity": sha256_file(variant_path),
        "checkpoint_identity": sha256_file(checkpoint),
        "code_revision": code_revision(),
        "postprocessing": adapter.postprocessing(settings),
        "training_config_identity": hashlib.sha256(
            json.dumps(config, sort_keys=True, default=str).encode()).hexdigest(),
        "modality": proxy["modality"],
        "benchmark_split": "challenging",
        "project_split": "held_out_test",
        "official_split": "challenging_test",
    }
    if args.family == "dfine":
        metadata["refinement_bins"] = adapter.settings["model"]["reg_max"]
    elif args.family == "yolo26_p2":
        metadata["optimizer"] = (training_overrides["optimizer"] if args.recover and
                                 recovery["mode"] == "evaluate_only" else actual_optimizer)
        metadata["training_overrides"] = training_overrides
        if recovery is not None:
            metadata["recovery"] = recovery
    payload = {"metadata": metadata, "frames": frames, "params": params,
               "expected_sample_ids": expected}
    result, report_path = map_reporter.report(payload, sota_root=artifact_root, gene_id=args.name,
                                              mode="held-out", diagnostics=args.family == "dfine")
    if args.family != "dfine":
        shutil.rmtree(adapter.workdir, ignore_errors=True)
    print(f"challenging_test mAP50: {result.map50}, mAP50:95: {result.map50_95}, "
          f"Params: {result.params}, test frames: {len(frames)}, Time: {time.time() - start:.1f}s")
    print(f"Saved model: {checkpoint}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
