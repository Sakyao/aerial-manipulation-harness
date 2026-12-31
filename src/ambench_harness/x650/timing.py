"""Optional wall-time measurements during the L1 execution loop only."""
from time import perf_counter_ns

import numpy as np


class StepTiming:
    """Durations overlap: the controller includes wrench and allocation, wrench includes axes."""

    fields = ("axis_calls", "mpc_wrench", "allocation", "control", "plant_step", "ros_exchange", "tick")

    def __init__(self):
        self.samples = []
        self.reset()

    def reset(self):
        self.elapsed = dict.fromkeys(self.fields, 0)
        self.start = perf_counter_ns()

    def call(self, field, func, *args, **kwargs):
        start = perf_counter_ns()
        value = func(*args, **kwargs)
        self.elapsed[field] += perf_counter_ns() - start
        return value

    def finish(self):
        self.elapsed["tick"] = perf_counter_ns() - self.start
        self.samples.append(tuple(self.elapsed[name] for name in self.fields))

    def save(self, out, hz, *, ros, video):
        a = np.asarray(self.samples, dtype=np.int64)
        if a.ndim != 2 or not len(a) or np.any(a < 0) or np.any(a[:, -1] <= 0):
            raise ValueError("Invalid tick timings")
        np.savetxt(out / "timing.csv", a, fmt="%d", delimiter=",", comments="",
                   header=",".join(name + "_ns" for name in self.fields))
        stats = {}
        for name, col in zip(self.fields, a.T):
            ms = col / 1.e6
            stats[name] = dict(zip(("p50", "p95", "p99"), np.percentile(ms, [50, 95, 99]).tolist()),
                               mean=float(ms.mean()), over_period=int(np.sum(ms > 1000 / hz)))
        wall = float(a[:, -1].sum() / 1.e9)
        return dict(ticks=len(a), ros=ros, video=video, wall_s=wall, period_ms=1000 / hz,
                    real_time_factor=len(a) / hz / wall, ms=stats)
