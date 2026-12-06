"""chipstat: the per-component timing registry and one monitor sample on this machine (no Intel hardware needed)."""
import time

from src.chain import chipstat


def test_components_rate_latency_and_device_share():
    for _ in range(5):
        chipstat.record("test model", 20.0, "NPU (OpenVINO)")
    c = next(x for x in chipstat.components() if x["name"] == "test model")
    assert c["device"] == "NPU (OpenVINO)" and c["calls_per_s"] == 0.5 and c["mean_ms"] == 20.0
    assert c["busy_ms_per_s"] == 10.0 and c["device_share_pct"] == 1.0
    with chipstat.timed("test timed", "CPU"):
        time.sleep(0.01)
    assert next(x for x in chipstat.components() if x["name"] == "test timed")["last_ms"] >= 9


def test_dev_labels():
    assert chipstat.dev_label("intel:npu") == "NPU (OpenVINO)" and chipstat.dev_label("xpu") == "GPU (PyTorch XPU)"
    assert chipstat.dev_label("GPU") == "GPU (OpenVINO)" and chipstat.dev_label("cpu") == "CPU"


def test_monitor_snapshot_has_every_section():
    mon = chipstat.ChipMonitor(period=0.2, thread_names=chipstat.python_thread_names).start()
    time.sleep(0.7)
    s = mon.snapshot()
    for k in ("cpu", "gpu", "npu", "power_w", "thermal", "battery", "memory", "components"):
        assert k in s, k
    assert 0 <= s["cpu"]["total_pct"] <= 100
