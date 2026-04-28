"""SystemMonitorCallback — logs GPU / CPU / RAM / disk usage during training.

Writes per-period samples to:
  - TensorBoard scalars under `system/*`
  - `<out_dir>/system_metrics.csv` (one row per sample)
  - `<out_dir>/heartbeat.txt` (atomic timestamp; external monitors can detect death)
  - `<out_dir>/status.txt` (single-line human summary, updated every period)

Sources:
  - GPU: pynvml (silently disabled if no NVIDIA driver)
  - CPU/RAM/disk: psutil

Period default = 30 seconds (independent of env-step rate so very slow or very
fast trainings get the same monitoring cadence).
"""

from __future__ import annotations

import csv
import os
import time
import socket
from pathlib import Path
from typing import Optional

import psutil
from stable_baselines3.common.callbacks import BaseCallback


try:
    import pynvml as _nvml
    _nvml.nvmlInit()
    _NVML_OK = True
    _NVML_HANDLES = [_nvml.nvmlDeviceGetHandleByIndex(i)
                     for i in range(_nvml.nvmlDeviceGetCount())]
except Exception:  # noqa: BLE001
    _NVML_OK = False
    _NVML_HANDLES = []


def _gpu_stats() -> dict:
    if not _NVML_OK or not _NVML_HANDLES:
        return {"gpu_count": 0}
    out = {"gpu_count": len(_NVML_HANDLES)}
    util_pct = []
    mem_used_mb = []
    mem_total_mb = []
    temp_c = []
    power_w = []
    for h in _NVML_HANDLES:
        try:
            u = _nvml.nvmlDeviceGetUtilizationRates(h)
            util_pct.append(float(u.gpu))
            mem = _nvml.nvmlDeviceGetMemoryInfo(h)
            mem_used_mb.append(mem.used / 1024**2)
            mem_total_mb.append(mem.total / 1024**2)
            temp_c.append(float(_nvml.nvmlDeviceGetTemperature(h, _nvml.NVML_TEMPERATURE_GPU)))
            power_w.append(_nvml.nvmlDeviceGetPowerUsage(h) / 1000.0)
        except Exception:
            pass
    if util_pct:
        out["gpu_util_pct_max"] = max(util_pct)
        out["gpu_mem_used_mb_max"] = max(mem_used_mb)
        out["gpu_mem_total_mb_max"] = max(mem_total_mb)
        out["gpu_mem_pct_max"] = 100.0 * max(mem_used_mb) / max(mem_total_mb[0], 1.0)
        out["gpu_temp_c_max"] = max(temp_c)
        out["gpu_power_w_total"] = sum(power_w)
    return out


def _proc_stats() -> dict:
    p = psutil.Process(os.getpid())
    with p.oneshot():
        cpu_pct = p.cpu_percent(interval=None)         # since last call
        mem = p.memory_info()
        threads = p.num_threads()
        try:
            children = sum(1 for _ in p.children(recursive=True))
        except Exception:
            children = 0
    vm = psutil.virtual_memory()
    cpu_total = psutil.cpu_percent(interval=None)
    load_1, load_5, load_15 = (psutil.getloadavg() if hasattr(psutil, "getloadavg")
                                else (0.0, 0.0, 0.0))
    return {
        "proc_cpu_pct": float(cpu_pct),
        "proc_rss_mb": mem.rss / 1024**2,
        "proc_vms_mb": mem.vms / 1024**2,
        "proc_threads": int(threads),
        "proc_children": int(children),
        "host_cpu_pct": float(cpu_total),
        "host_mem_used_pct": float(vm.percent),
        "host_mem_avail_mb": vm.available / 1024**2,
        "host_load_1": float(load_1),
        "host_load_5": float(load_5),
        "host_load_15": float(load_15),
    }


def _disk_stats(path: str | os.PathLike) -> dict:
    try:
        d = psutil.disk_usage(str(path))
        return {
            "disk_free_gb": d.free / 1024**3,
            "disk_used_pct": float(d.percent),
        }
    except Exception:
        return {}


def _atomic_write(path: Path, contents: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(contents)
    tmp.replace(path)


CSV_FIELDS = [
    "wall_time", "iso_time", "elapsed_s",
    "env_steps", "fps_estimate",
    # GPU
    "gpu_count", "gpu_util_pct_max", "gpu_mem_used_mb_max", "gpu_mem_total_mb_max",
    "gpu_mem_pct_max", "gpu_temp_c_max", "gpu_power_w_total",
    # CPU/RAM
    "proc_cpu_pct", "proc_rss_mb", "proc_vms_mb", "proc_threads", "proc_children",
    "host_cpu_pct", "host_mem_used_pct", "host_mem_avail_mb",
    "host_load_1", "host_load_5", "host_load_15",
    # disk
    "disk_free_gb", "disk_used_pct",
]


class SystemMonitorCallback(BaseCallback):
    """Periodic GPU/CPU/RAM/disk sampler.

    Writes `system_metrics.csv`, atomic `heartbeat.txt`, human `status.txt`,
    and TensorBoard `system/*` scalars every `period_s` seconds (default 30 s).
    GPU sampling is via pynvml — silently disabled on hosts without NVIDIA driver.
    """

    def __init__(self, out_dir: str, period_s: float = 30.0,
                 disk_path: Optional[str] = None, run_label: str = ""):
        super().__init__()
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.period_s = float(period_s)
        self.disk_path = disk_path or str(self.out_dir)
        self.run_label = run_label
        self._csv_path = self.out_dir / "system_metrics.csv"
        self._heartbeat_path = self.out_dir / "heartbeat.txt"
        self._status_path = self.out_dir / "status.txt"
        self._fh = None
        self._writer = None
        self._t_start: float = 0.0
        self._last_sample_t: float = 0.0
        self._last_sample_steps: int = 0

    def _on_training_start(self) -> None:
        self._fh = open(self._csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=CSV_FIELDS)
        self._writer.writeheader()
        self._fh.flush()
        self._t_start = time.time()
        self._last_sample_t = self._t_start
        self._last_sample_steps = 0
        psutil.cpu_percent(interval=None)              # prime psutil's first-call delta

    def _record_sample(self) -> None:
        now = time.time()
        elapsed = now - self._t_start
        steps = int(self.num_timesteps)
        d_steps = steps - self._last_sample_steps
        d_t = now - self._last_sample_t
        fps = (d_steps / d_t) if d_t > 0 else 0.0
        row = dict.fromkeys(CSV_FIELDS, "")
        row.update({
            "wall_time": now,
            "iso_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "elapsed_s": round(elapsed, 1),
            "env_steps": steps,
            "fps_estimate": round(fps, 1),
        })
        row.update(_gpu_stats())
        row.update(_proc_stats())
        row.update(_disk_stats(self.disk_path))
        # Write CSV row (only known fields)
        clean = {k: row.get(k, "") for k in CSV_FIELDS}
        self._writer.writerow(clean)
        self._fh.flush()
        # Mirror to TensorBoard
        for k, v in row.items():
            if isinstance(v, (int, float)) and k not in ("wall_time",):
                self.logger.record(f"system/{k}", float(v))
        # Heartbeat (atomic)
        _atomic_write(self._heartbeat_path,
                      f"{int(now)} {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))} "
                      f"steps={steps} pid={os.getpid()} host={socket.gethostname()}\n")
        # Human-readable status
        gpu = (f"GPU util={row.get('gpu_util_pct_max','?'):>3}%  "
               f"mem={row.get('gpu_mem_used_mb_max','?'):.0f}/{row.get('gpu_mem_total_mb_max','?'):.0f} MB  "
               f"T={row.get('gpu_temp_c_max','?')}C  P={row.get('gpu_power_w_total','?'):.0f}W"
               if _NVML_OK else "GPU n/a")
        status = (
            f"=== {self.run_label or self.out_dir.name} ===\n"
            f"  pid          : {os.getpid()}\n"
            f"  host         : {socket.gethostname()}\n"
            f"  iso_time     : {row['iso_time']}\n"
            f"  elapsed      : {elapsed/3600:.2f} h\n"
            f"  env_steps    : {steps:,}\n"
            f"  fps_estimate : {fps:,.1f}\n"
            f"  {gpu}\n"
            f"  proc CPU={row['proc_cpu_pct']:.0f}%  RSS={row['proc_rss_mb']:.0f} MB  threads={row['proc_threads']}\n"
            f"  host CPU={row['host_cpu_pct']:.0f}%  load1={row['host_load_1']:.2f}  "
            f"mem_used={row['host_mem_used_pct']:.0f}%\n"
            f"  disk_free    : {row.get('disk_free_gb','?'):.1f} GB  used={row.get('disk_used_pct','?')}%\n"
        )
        _atomic_write(self._status_path, status)
        self._last_sample_t = now
        self._last_sample_steps = steps

    def _on_step(self) -> bool:
        now = time.time()
        if now - self._last_sample_t < self.period_s:
            return True
        try:
            self._record_sample()
        except Exception as e:                          # never let monitoring kill training
            print(f"[system_monitor] sample failed: {type(e).__name__}: {e}")
        return True

    def _on_training_end(self) -> None:
        try:
            self._record_sample()
        except Exception:
            pass
        try:
            self._fh.close()
        except Exception:
            pass
