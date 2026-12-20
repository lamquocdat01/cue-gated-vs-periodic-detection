#!/usr/bin/env python3
"""Board energy measurement — energy of cue-gated vs periodic detection on the Jetson Orin Nano (INA3221). RUNS ON THE ORIN.

Descriptive measurement, made after the confirmatory tests (plan: results/p12/ENERGY_PLAN.md, hashed before the first real run).
Unattended: nohup, logs at 1 Hz, writes raw/*.json + raw/*.csv.gz and SHA256SUMS of its own output, cools down between runs.

Workload (real, no busy-loop):
  detector  yolo26s VisDrone @1024, TensorRT FP16 engine (built by trtexec from the Kaggle ONNX export of the paper's weights);
            letterbox 114 / RGB / 1/255 on the CPU, end-to-end output (1, 400, 6), boxes with conf >= 0.001 rescaled.
  cues      raw_diff, border_band, orb_lite_diff: the paper's own functions (p2_cues.py, OpenCV CPU, copied unchanged);
            tiny_det: yolo26n VisDrone @320, TensorRT FP16, score = max confidence.
  frames    the 10 moving VisDrone test-dev sequences, JPEG-decoded ONCE (--prep) to raw uint8 arrays on the board's NVMe and read
            per frame with np.load at 30 frames/s (paced loop): a stand-in for decoded frames delivered by a camera ISP, so that CPU
            JPEG decoding (39 ms/frame on this board, absent on a camera node) is not part of any configuration.
Configurations: idle (both engines loaded, frames decoded, no inference) | cue_<c> | det_all | periodic_<c> | gate_<c>; the
detector firing pattern of periodic_/gate_ is replayed from schedules.json (made on Windows from the dumps / cue traces).
Each run: 60 s warm-up (frames 0..1799 of the loop), then 600 s of video measured (18 000 frames, loop positions 1800..19799).

Safety (rules of the shared board queue): refuses to start if any docker container runs, unless --i-have-the-queue-slot; never kills any
process; touches only ~/p28_energy; does not change nvpmodel, clocks or fan. Create ~/p28_energy/STOP to stop after the current run.

Usage:  python3 p12_orin_energy.py --prep          (one-time JPEG -> raw .npy, before any run)
        python3 p12_orin_energy.py --check-only
        nohup python3 p12_orin_energy.py --i-have-the-queue-slot > logs/run.log 2>&1 &
        python3 p12_orin_energy.py --smoke   (harness shake-out: 2 configs x 20 s; never reported)
"""
import argparse
import datetime
import glob
import gzip
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

HOME = os.path.expanduser("~/p28_energy")
sys.path.insert(0, os.path.join(HOME, "code"))
import p2_cues  # noqa: E402  (paper's cue code, unchanged)

FPS = 30.0
WARM_FR = 1800
MEAS_FR = 18000
CUES = ["raw_diff", "border_band", "orb_lite_diff", "tiny_det"]
CONFIGS = (["idle", "det_all"] + [f"cue_{c}" for c in CUES] + [f"periodic_{c}" for c in CUES] + [f"gate_{c}" for c in CUES])
SEED = 28


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sh(cmd, timeout=30):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ sensors
class Rails:
    """INA3221 hwmon (standard sysfs convention of the INA3221 driver): in{n}_input mV x curr{n}_input mA."""

    def __init__(self):
        self.h = None
        for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
            if open(os.path.join(h, "name")).read().strip() == "ina3221":
                self.h = h
        assert self.h, "no ina3221 hwmon"
        self.ch = {}
        for n in (1, 2, 3):
            p = os.path.join(self.h, f"in{n}_label")
            if os.path.exists(p):
                self.ch[open(p).read().strip()] = n
        assert "VDD_IN" in self.ch, self.ch
        self.fd = {lab: (os.path.join(self.h, f"in{n}_input"), os.path.join(self.h, f"curr{n}_input")) for lab, n in self.ch.items()}

    def read(self):
        out = {}
        for lab, (v, c) in self.fd.items():
            with open(v) as fv, open(c) as fc:
                out[lab] = float(fv.read()) * float(fc.read()) / 1e6     # W
        return out


def temps():
    out = {}
    for z in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        try:
            with open(z + "/type") as ft, open(z + "/temp") as fv:
                out[ft.read().strip()] = int(fv.read()) / 1000.0
        except Exception:  # noqa: BLE001  (some zones refuse reads transiently)
            pass
    return out


def gpu_freq():
    for p in glob.glob("/sys/class/devfreq/*gpu*/cur_freq") + glob.glob("/sys/class/devfreq/17000000.*/cur_freq"):
        try:
            return int(open(p).read()) / 1e6
        except OSError:
            pass
    return float("nan")


def cpu_freqs():
    out = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")):
        try:
            out.append(int(open(p).read()) / 1e3)
        except OSError:
            pass
    return out


class Sampler(threading.Thread):
    """power at --hz (all rails), temperature / clocks at 1 Hz, with monotonic timestamps."""

    def __init__(self, rails, hz):
        super().__init__(daemon=True)
        self.rails, self.dt = rails, 1.0 / hz
        self.p, self.t = [], []
        self.mark = None
        self.run_flag = True
        self.errors = 0

    def run(self):
        nxt = time.monotonic()
        last_slow = 0.0
        while self.run_flag:
            t = time.monotonic()
            try:
                r = self.rails.read()
                self.p.append((t, r.get("VDD_IN", np.nan), r.get("VDD_CPU_GPU_CV", np.nan), r.get("VDD_SOC", np.nan)))
            except OSError:
                self.errors += 1
            if t - last_slow >= 1.0:
                last_slow = t
                tz = temps()
                self.t.append((t, tz.get("tj-thermal", np.nan), tz.get("gpu-thermal", np.nan), tz.get("cpu-thermal", np.nan),
                               gpu_freq(), float(np.mean(cpu_freqs()) if cpu_freqs() else np.nan)))
            nxt += self.dt
            time.sleep(max(0.0, nxt - time.monotonic()))


# ------------------------------------------------------------------ TensorRT
class TRT:
    def __init__(self, engine, imgsz):
        import tensorrt as trt
        from cuda import cudart
        self.cudart, self.imgsz = cudart, imgsz
        rt = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        with open(engine, "rb") as f:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        err, self.stream = cudart.cudaStreamCreate()
        assert int(err) == 0
        self.dev, self.host = {}, {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            dt = trt.nptype(self.engine.get_tensor_dtype(n))
            shp = tuple(self.engine.get_tensor_shape(n))
            nb = int(np.prod(shp)) * np.dtype(dt).itemsize
            err, d = cudart.cudaMalloc(nb)
            assert int(err) == 0
            self.dev[n] = (d, nb)
            self.host[n] = np.zeros(shp, dt)
            self.ctx.set_tensor_address(n, int(d))
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.inp = n
            else:
                self.out = n
        for _ in range(5):
            self.run(np.zeros(self.host[self.inp].shape, self.host[self.inp].dtype))

    def run(self, x):
        cu = self.cudart
        x = np.ascontiguousarray(x, dtype=self.host[self.inp].dtype)
        d, nb = self.dev[self.inp]
        cu.cudaMemcpyAsync(d, x.ctypes.data, nb, cu.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream)
        assert self.ctx.execute_async_v3(self.stream)
        od, onb = self.dev[self.out]
        cu.cudaMemcpyAsync(self.host[self.out].ctypes.data, od, onb, cu.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream)
        cu.cudaStreamSynchronize(self.stream)
        return self.host[self.out]

    def letterbox(self, im):
        h, w = im.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        out = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        out[top:top + nh, left:left + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = out[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return x, r, left, top

    def detect(self, im, conf=0.001):
        x, r, dx, dy = self.letterbox(im)
        o = self.run(x)[0]
        o = o[o[:, 4] >= conf].copy()
        o[:, [0, 2]] = (o[:, [0, 2]] - dx) / r
        o[:, [1, 3]] = (o[:, [1, 3]] - dy) / r
        return o


# ------------------------------------------------------------------ one run
def run_config(cfg, sched, frames, starts, det, tiny, n_warm, n_meas, sampler, smoke=False):
    N = len(frames)
    is_start = np.zeros(N, bool)
    is_start[starts] = True
    cue = None
    if cfg.startswith(("cue_", "gate_")):
        c = cfg.split("_", 1)[1]
        if c == "tiny_det":
            def cue(p, f):                              # score = max confidence (p2_cues.TinyDet), TensorRT instead of OpenVINO
                o = tiny.run(tiny.letterbox(f)[0])[0]
                return float(o[:, 4].max())
        else:
            cue = p2_cues.get_cue(c)
    fire = None
    if cfg == "det_all":
        fire = np.ones(N, bool)
    elif cfg.startswith(("periodic_", "gate_")):
        fire = np.frombuffer(sched[cfg].encode(), np.uint8) == ord("1")
    t_cue, t_det, lag = [], [], []
    n_det = n_cue = 0
    prev = None
    total = n_warm + n_meas
    t0 = time.monotonic()
    w0 = w1 = None
    for i in range(total):
        if i == n_warm:
            w0 = time.monotonic()
            sampler.mark = w0
            t_cue, t_det, lag, n_det, n_cue = [], [], [], 0, 0
        g = i % N
        target = t0 + i / FPS
        dl = time.monotonic() - target
        if dl < 0:
            time.sleep(-dl)
        else:
            lag.append(dl)
        f = frames[g] if isinstance(frames[g], np.ndarray) else np.load(frames[g])   # amendment 1: arrays held in memory
        if is_start[g]:
            prev = None
        if cue is not None:
            ts = time.perf_counter()
            cue(prev, f)
            t_cue.append((time.perf_counter() - ts) * 1e3)
            n_cue += 1
        if fire is not None and fire[g]:
            ts = time.perf_counter()
            det.detect(f)
            t_det.append((time.perf_counter() - ts) * 1e3)
            n_det += 1
        prev = f
    w1 = time.monotonic()
    # wait until the clock reaches the end of the paced window (last frame slot), so the window is >= n_meas/FPS
    end_target = t0 + total / FPS
    if time.monotonic() < end_target:
        time.sleep(end_target - time.monotonic())
    w1 = max(w1, time.monotonic())
    return dict(w0=w0, w1=w1, n_det=n_det, n_cue=n_cue, t_cue=t_cue, t_det=t_det,
                lag_frac=len(lag) / max(1, n_meas), lag_max_s=max(lag) if lag else 0.0)


def integrate(samples, w0, w1):
    a = np.array([s for s in samples if w0 <= s[0] <= w1])
    if len(a) < 10:
        return None, a
    t = a[:, 0]
    res = {}
    for j, lab in ((1, "VDD_IN"), (2, "VDD_CPU_GPU_CV"), (3, "VDD_SOC")):
        res[lab] = dict(E_J=float(np.trapz(a[:, j], t) + a[0, j] * (t[0] - w0) + a[-1, j] * (w1 - t[-1])),
                        P_mean_W=float(np.mean(a[:, j])), P_sd_W=float(np.std(a[:, j], ddof=1)))
    upd = int(np.sum(np.abs(np.diff(a[:, 1])) > 0))
    res["n_samples"] = int(len(a))
    res["sample_hz"] = float(len(a) / (w1 - w0))
    res["update_hz_VDD_IN"] = float(upd / (w1 - w0))
    return res, a


def cool(th, max_wait, log):
    t = time.time()
    while True:
        tj = temps().get("tj-thermal", 0.0)
        if tj <= th or time.time() - t > max_wait:
            log(f"cool: tj={tj:.1f} after {time.time() - t:.0f}s (threshold {th}, max {max_wait}s)")
            return tj, time.time() - t
        time.sleep(5)


def device_info():
    return dict(model=sh("tr -d '\\0' < /proc/device-tree/model"), l4t=sh("head -1 /etc/nv_tegra_release"),
                l4t_core=sh("dpkg-query -W -f='${Version}' nvidia-l4t-core"), jetpack=sh("dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null"),
                nvpmodel=sh("nvpmodel -q 2>&1"), kernel=sh("uname -r"), python=sys.version.split()[0],
                tensorrt=__import__("tensorrt").__version__, opencv=cv2.__version__, numpy=np.__version__,
                gpu_governor=sh("cat /sys/class/devfreq/*gpu*/governor 2>/dev/null || cat /sys/class/devfreq/17000000.*/governor"),
                gpu_freq_range=sh("cat /sys/class/devfreq/17000000.*/min_freq /sys/class/devfreq/17000000.*/max_freq | tr '\\n' ' '"),
                cpu_governor=sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                cpu_max=sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
                fan=sh("cat /sys/class/hwmon/hwmon0/pwm1 2>/dev/null"), torch="not installed")


def containers():
    return [x for x in sh("docker ps -q").split() if x and not x.startswith("ERR")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--schedules", default="schedules.json")      # amendment 1: schedules_a1.json
    ap.add_argument("--ram", action="store_true")                  # amendment 1: hold all decoded frames in process memory
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--i-have-the-queue-slot", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--cool-below", type=float, default=63.0)
    ap.add_argument("--cool-max-s", type=float, default=900.0)
    ap.add_argument("--rest-s", type=float, default=120.0)
    a = ap.parse_args()
    os.chdir(HOME)
    os.makedirs("raw", exist_ok=True)
    logf = open("logs/p12_campaign.log", "a")

    def log(m):
        line = f"[{now()}] {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    sched_doc = json.load(open(a.schedules))
    jpgs = [os.path.join(HOME, "frames", f) for f in sched_doc["frames"]]
    frames = [os.path.join(HOME, "raw_frames", f[:-4] + ".npy") for f in sched_doc["frames"]]
    if a.prep:
        n = 0
        for j, r in zip(jpgs, frames):
            if not os.path.exists(r):
                os.makedirs(os.path.dirname(r), exist_ok=True)
                np.save(r, cv2.imread(j))
                n += 1
        log(f"prep: decoded {n} frames to raw .npy ({len(frames)} total)")
        return
    missing = [f for f in frames if not os.path.exists(f)]
    info = device_info()
    rails = Rails()
    log(f"device {json.dumps(info)}")
    log(f"rails {rails.ch}  frames {len(frames)} missing {len(missing)}  containers {containers()}")
    if a.check_only or missing:
        print(json.dumps(dict(info=info, rails=rails.ch, missing=len(missing), containers=containers(), temps=temps()), indent=1))
        return
    if containers() and not a.i_have_the_queue_slot:
        log("REFUSE: docker containers running and no --i-have-the-queue-slot")
        return
    if not a.smoke and not a.i_have_the_queue_slot:
        log("REFUSE: real campaign needs --i-have-the-queue-slot (queue check recorded first)")
        return
    if a.ram:  # amendment 1: no file I/O inside the paced loop (frames of the whole subset decoded into memory once)
        frames = [np.load(f) for f in frames]
        log(f"ram: {len(frames)} frames held in memory, {sum(x.nbytes for x in frames) / 1e9:.3f} GB; "
            f"MemAvailable {sh('grep MemAvailable /proc/meminfo')}")
    det = TRT(os.path.join(HOME, "models", "yolo26s_visdrone_1024_1024_fp16.engine"), 1024)
    tiny = TRT(os.path.join(HOME, "models", "yolo26n_visdrone_1024_320_fp16.engine"), 320)
    sampler = Sampler(rails, a.hz)
    sampler.start()
    tag = "smoke" if a.smoke else "campaign"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    status_p = os.path.join(HOME, "status.json")
    runs = [(c, r) for r in range(a.repeats) for c in CONFIGS]
    random.Random(SEED).shuffle(runs)
    n_warm, n_meas = (60, 600) if a.smoke else (WARM_FR, MEAS_FR)
    if a.smoke:
        runs = [("gate_tiny_det", 0), ("periodic_raw_diff", 0)]
    # board at rest: engines loaded, process sleeping (reported, not part of the table)
    cool(a.cool_below, a.cool_max_s, log)
    r0 = time.monotonic()
    time.sleep(a.rest_s if not a.smoke else 10)
    rest, _ = integrate(sampler.p, r0, time.monotonic())
    log(f"rest {json.dumps(rest)}")
    json.dump(dict(rest=rest, info=info, t=now(), schedules=a.schedules, ram=a.ram, n_frames=len(frames),
                   schedules_sha256=hashlib.sha256(open(a.schedules, "rb").read()).hexdigest()),
              open(f"raw/{tag}_{stamp}_rest.json", "w"), indent=1)
    done = []
    for k, (cfg, rep) in enumerate(runs):
        if os.path.exists(os.path.join(HOME, "STOP")):
            log("STOP file found: stopping before run %d" % k)
            break
        if containers():
            log("containers appeared (AAP restart?): stopping own campaign; nothing else touched")
            break
        tj0, waited = cool(a.cool_below, a.cool_max_s, log)
        json.dump(dict(state="running", k=k, n=len(runs), cfg=cfg, rep=rep, t=now(), done=len(done)), open(status_p, "w"))
        log(f"run {k + 1}/{len(runs)} {cfg} rep {rep} start (tj {tj0:.1f})")
        res = run_config(cfg, sched_doc["schedules"], frames, sched_doc["seq_starts"], det, tiny, n_warm, n_meas, sampler)
        en, arr = integrate(sampler.p, res["w0"], res["w1"])
        th = np.array([x for x in sampler.t if res["w0"] <= x[0] <= res["w1"]])
        out = dict(cfg=cfg, rep=rep, order=k, t_end=now(), wall_s=res["w1"] - res["w0"], n_frames=n_meas, video_s=n_meas / FPS,
                   n_det=res["n_det"], n_cue=res["n_cue"], lag_frac=res["lag_frac"], lag_max_s=res["lag_max_s"], energy=en,
                   cue_ms=dict(median=statistics.median(res["t_cue"]), mean=float(np.mean(res["t_cue"]))) if res["t_cue"] else None,
                   det_ms=dict(median=statistics.median(res["t_det"]), mean=float(np.mean(res["t_det"]))) if res["t_det"] else None,
                   tj_start=tj0, cool_wait_s=waited,
                   thermal=dict(tj_mean=float(np.nanmean(th[:, 1])), tj_max=float(np.nanmax(th[:, 1])), gpu_mhz_mean=float(np.nanmean(th[:, 4])),
                                cpu_mhz_mean=float(np.nanmean(th[:, 5]))) if len(th) else None,
                   sampler_errors=sampler.errors)
        base = f"raw/{tag}_{stamp}_{k:02d}_{cfg}_r{rep}"
        json.dump(out, open(base + ".json", "w"), indent=1)
        with gzip.open(base + "_power.csv.gz", "wt") as g:
            g.write("t_mono,VDD_IN_W,VDD_CPU_GPU_CV_W,VDD_SOC_W\n")
            for row in arr:
                g.write(",".join(f"{v:.6f}" for v in row) + "\n")
        with gzip.open(base + "_thermal.csv.gz", "wt") as g:
            g.write("t_mono,tj_C,gpu_C,cpu_C,gpu_MHz,cpu_MHz_mean\n")
            for row in th:
                g.write(",".join(f"{v:.3f}" for v in row) + "\n")
        sampler.p = [s for s in sampler.p if s[0] > res["w1"] - 1]
        sampler.t = [s for s in sampler.t if s[0] > res["w1"] - 1]
        done.append(base)
        log(f"run {k + 1} done: {cfg} r{rep} P_in {en['VDD_IN']['P_mean_W']:.3f} W  E {en['VDD_IN']['E_J']:.1f} J  wall {out['wall_s']:.1f}s "
            f"det {res['n_det']} cue {res['n_cue']} lag {res['lag_frac']:.3f}")
    sampler.run_flag = False
    with open(f"raw/SHA256SUMS_{tag}_{stamp}.txt", "w") as s:
        for p in sorted(glob.glob(f"raw/{tag}_{stamp}_*")):
            s.write(f"{sha256(p)}  {os.path.basename(p)}\n")
    json.dump(dict(state="finished", t=now(), done=len(done), n=len(runs)), open(status_p, "w"))
    log(f"finished {len(done)}/{len(runs)}; sha256 written")


if __name__ == "__main__":
    main()
