"""Read-only board and CPU counters during the E08 and E02 windows. Never change power limits."""

import json
import subprocess
import time
import psutil

COLUMNS = (
    "utilization.gpu",
    "clocks.sm",
    "power.draw",
    "temperature.gpu",
    "clocks_event_reasons.sw_power_cap",
    "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.hw_power_brake_slowdown",
)


def collect():
    rate = psutil.cpu_percent(percpu=True)
    query = "--query-gpu=" + ",".join(COLUMNS)
    data = subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], timeout=5, text=True
    )
    raw = data.splitlines()[0].split(",")
    assert len(raw) == len(COLUMNS)
    return dict(
        t=time.time(),
        cpu=sum(rate) / len(rate),
        busy=max(rate),
        **{k: v.strip() for k, v in zip(COLUMNS, raw)},
    )


if __name__ == "__main__":
    psutil.cpu_percent(percpu=True)
    start = time.monotonic()
    for tick in range(1, 901):
        time.sleep(max(0, start + 10 * tick - time.monotonic()))
        print(json.dumps(collect()), flush=True)
