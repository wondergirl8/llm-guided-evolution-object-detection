"""Recovery of timed-out YOLO26 final evaluations without restarting training."""

import csv
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("ultralytics")

from sota.FRED_LLM_GE.phase1_detection import candidate_runner, final_eval
from sota.FRED_LLM_GE.phase1_detection.adapters.ultralytics_yolo26_p2 import (
    UltralyticsYolo26P2Adapter,
)


def _saved_run(tmp_path, protocol, *, seed, completed, stripped, final_model):
    final = protocol["challenging"]["final"]
    training = protocol["families"]["yolo26_p2"]["final_training"]
    out = tmp_path / "yolo26_p2" / "final_runs" / f"seed_{seed}"
    weights = out / "train" / "weights"
    weights.mkdir(parents=True)
    with (out / "train" / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "time"])
        writer.writerows((epoch, epoch * 10) for epoch in range(1, completed + 1))
    args = {"seed": seed, "epochs": final["epochs"], "imgsz": final["img_width"],
            "batch": final["batch_size"], "data": str(tmp_path / "final_train_step5" / "data.yaml"),
            **training}
    source = out / "model.pt" if final_model else weights / "last.pt"
    torch.save({"epoch": -1 if stripped else completed - 1,
                "train_args": args, "optimizer": None if stripped else {"state": {}}}, source)
    return out, source


def test_recovery_source_uses_complete_stripped_model_and_rejects_partial_without_optimizer(tmp_path):
    protocol = candidate_runner.load_protocol(candidate_runner.DEFAULT_PROTOCOL)
    final = protocol["challenging"]["final"]
    training = protocol["families"]["yolo26_p2"]["final_training"]
    data_yaml = tmp_path / "final_train_step5" / "data.yaml"

    out, source = _saved_run(tmp_path, protocol, seed=15, completed=50,
                             stripped=True, final_model=True)
    chosen, completed, digest = final_eval.yolo26_recovery_source(
        out, data_yaml, 15, 50, final, training)
    assert (chosen, completed) == (source, 50)
    assert len(digest) == 64
    with pytest.raises(ValueError, match="training seed"):
        final_eval.yolo26_recovery_source(out, data_yaml, 14, 50, final, training)

    out, source = _saved_run(tmp_path, protocol, seed=10, completed=40,
                             stripped=False, final_model=False)
    assert final_eval.yolo26_recovery_source(out, data_yaml, 10, 50, final, training)[1] == 40
    saved = torch.load(source, weights_only=False)
    saved["optimizer"] = None
    torch.save(saved, source)
    with pytest.raises(ValueError, match="optimizer state missing"):
        final_eval.yolo26_recovery_source(out, data_yaml, 10, 50, final, training)


@pytest.mark.parametrize("completed,final_model,expected_mode", [
    (50, True, "evaluate_only"),
    (50, False, "evaluate_only"),
    (40, False, "resume_training"),
])
def test_recovery_runs_only_missing_work(monkeypatch, tmp_path, completed, final_model, expected_mode):
    protocol = candidate_runner.load_protocol(candidate_runner.DEFAULT_PROTOCOL)
    protocol["challenging"]["data_root"] = str(tmp_path)
    data_yaml = tmp_path / "final_train_step5" / "data.yaml"
    data_yaml.parent.mkdir()
    data_yaml.write_text("train: synthetic\n")
    splits = tmp_path / "splits"
    splits.mkdir()
    for name in ("challenging_train", "challenging_test"):
        (splits / f"{name}_split.txt").write_text("synthetic\n")
    seed = 15 if final_model else 10
    out, _ = _saved_run(tmp_path, protocol, seed=seed, completed=completed,
                        stripped=completed == 50, final_model=final_model)
    variant = tmp_path / "network_selected.py"
    variant.write_text("nc: 1\n")
    calls = []
    captured = {}

    class MuSGD:
        pass

    class Model:
        trainer = SimpleNamespace(optimizer=MuSGD())

        def train(self, **kwargs):
            calls.append(kwargs)

        def save(self, path):
            path.write_bytes(b"recovered final model")

    def build(adapter, path, num_classes, device):
        adapter.workdir = tmp_path / "temporary_model"
        return Model()

    def report(payload, **kwargs):
        captured.update(payload["metadata"])
        return SimpleNamespace(map50=0.7, map50_95=0.3, params=1), tmp_path / "report.json"

    monkeypatch.setattr(final_eval, "load_protocol", lambda path: protocol)
    monkeypatch.setattr(final_eval, "challenging_split", lambda root: ([], []))
    monkeypatch.setattr(final_eval, "predict_test_split", lambda *args: ([], []))
    monkeypatch.setattr(final_eval.map_reporter, "report", report)
    monkeypatch.setattr(UltralyticsYolo26P2Adapter, "variant_path",
                        lambda self, model, directory: variant)
    monkeypatch.setattr(UltralyticsYolo26P2Adapter, "build", build)
    monkeypatch.setattr(UltralyticsYolo26P2Adapter, "param_count", lambda self, model: 1)
    monkeypatch.setattr("ultralytics.YOLO", lambda *args, **kwargs: Model())

    arguments = ["final_eval.py", "--family", "yolo26_p2", "--name", out.name,
                 "--model", "network_selected", "--seed", str(seed), "--recover", "--device", "cpu"]
    with patch.object(sys, "argv", arguments):
        final_eval.main()

    assert len(calls) == (1 if expected_mode == "resume_training" else 0)
    if calls:
        assert calls[0]["resume"] is True
        assert calls[0]["epochs"] == 50
    assert captured["optimizer"] == "MuSGD"
    assert captured["recovery"]["mode"] == expected_mode
    assert (out / "model.pt").is_file()
