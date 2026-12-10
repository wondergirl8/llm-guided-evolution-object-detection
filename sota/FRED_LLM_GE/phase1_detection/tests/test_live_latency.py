import numpy as np

from sota.FRED_LLM_GE.phase1_detection import live_latency


def test_replay_adds_queueing_delay_once_frames_take_longer_than_the_window():
    assert live_latency.replay([5, 5], 10) == [5, 5]
    assert live_latency.replay([5, 5, 15, 15, 15], 10) == [5, 5, 15, 20, 25]


def test_frames_are_back_to_back_windows_over_the_requested_seconds():
    events = np.zeros(3, dtype=[("t", "i8")])
    events["t"] = [100, 5_000, 2_000_100]
    assert live_latency.frame_ends(events, 10_000, 0.05) == [10_100, 20_100, 30_100, 40_100, 50_100]
    assert len(live_latency.frame_ends(events, 33_333, 1.0)) == 30


def test_each_frame_is_built_from_its_window_and_predicted_alone():
    events = np.zeros(4, dtype=[("x", "u2"), ("y", "u2"), ("p", "i2"), ("t", "i8")])
    events["t"], events["x"], events["y"], events["p"] = [1, 5_000, 15_000, 25_000], 10, 20, 1
    calls = []

    class Boxes(list):
        pass

    class Result:
        speed = {"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5}
        boxes = Boxes()

    class Model:
        def predict(self, image, **kwargs):
            calls.append(image.shape)
            return [Result()]

    settings = {"img_width": 1280, "eval_conf": 0.001, "nms_iou": 0.7, "seconds": 0.02,
                "ultralytics_device": "cpu"}
    frames = live_latency.time_config(Model(), events, 10_000, settings, "cpu")
    assert calls == [(720, 1280, 3), (720, 1280, 3)]
    assert [f["events"] for f in frames] == [1, 1]
    summary = live_latency.summarize("x", 10_000, "run", frames, ["1"])
    assert summary["frames"] == 2 and summary["ms_per_frame"]["inference"]["mean"] == 2.0
    assert summary["keeps_up"] == (summary["process_ms"]["mean"] < 10)


def test_pipelining_keeps_up_when_build_and_model_each_fit_the_window(monkeypatch):
    import time

    def slow_build(events, t, end, window_us):
        time.sleep(0.006)
        return np.zeros((2, 2, 3), np.uint8), 1

    class Model:
        def predict(self, image, **kwargs):
            time.sleep(0.006)

            class Result:
                boxes = []
            return [Result()]

    monkeypatch.setattr(live_latency, "build_frame", slow_build)
    events = np.zeros(2, dtype=[("t", "i8")])
    events["t"] = [0, 10_000_000]
    settings = {"img_width": 1280, "eval_conf": 0.001, "nms_iou": 0.7, "seconds": 1.2,
                "ultralytics_device": "cpu"}
    summaries = {}
    for schedule in ("sequential", "pipelined"):
        records = live_latency.run_paced(Model(), events, 10_000, settings, "cpu",
                                         schedule == "pipelined")
        assert len(records) == 120 and all(r["delay"] > 0 for r in records)
        summaries[schedule] = live_latency.summarize_paced("x", 10_000, "run", schedule,
                                                           [records], ["1"])
    # 6 + 6 ms per frame in one thread falls behind a 10 ms window; split across two it does not.
    assert not summaries["sequential"]["keeps_up"]
    assert summaries["sequential"]["delay_growth_ms"] > 50
    assert summaries["pipelined"]["keeps_up"]
    assert summaries["pipelined"]["frames_per_second_done"] > 90
