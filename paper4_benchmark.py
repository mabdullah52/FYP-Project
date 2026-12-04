"""Paper 4 - runtime and memory of the complete LungScan AI analysis on an ordinary computer.

Runs the same analysis the doctor app runs (candidate finder -> MSGF-Net two-stage scoring -> risk, heat-maps)
on N scans of one LUNA16 subset and records the time of every step, peak memory and the machine.

    python paper4_benchmark.py                      # 10 scans of subset 9, CPU, fast mode (as in the app)
    python paper4_benchmark.py --n 20 --device cuda # on the GPU PC
    python paper4_benchmark.py --threads 4          # limit CPU threads (e.g. to mimic a 4-vCPU cloud server)

-> work/paper4/benchmark_<device>_<threads>t.csv  and  ..._summary.json   (send the whole folder work\\paper4)
"""
import argparse
import json
import os
import platform
import tempfile
import time

import numpy as np
import pandas as pd

import config as C
from luna_io import index_scans


def machine_info(device):
    info = {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
            "logical_cpus": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
        info["physical_cpus"] = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        if device.startswith("cuda") and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    except ImportError:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="number of scans")
    ap.add_argument("--subset", type=int, default=9)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--full", action="store_true", help="also time full scoring (TTA+MC on every candidate; slow on CPU)")
    args = ap.parse_args()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    from infer import LungCAD
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:
        proc = None

    out = os.path.join(C.WORK_DIR, "paper4")
    os.makedirs(out, exist_ok=True)
    tag = f"{args.device.replace(':', '')}_{args.threads or torch.get_num_threads()}t"
    scans = sorted((u, p) for u, (p, s) in index_scans().items() if s == args.subset)[: args.n]
    if not scans:
        raise SystemExit(f"no scans of subset {args.subset} found under {C.LUNA16_ROOT}")
    print(f"{len(scans)} scans of subset {args.subset} on {args.device} ({tag})")

    t = time.time()
    cad = LungCAD(os.path.join(C.RUNS_DIR, C.FINAL_RUN, "best.pt"), device=args.device)
    load_model_s = time.time() - t
    rows = []
    modes = [True, False] if args.full else [True]
    for i, (uid, path) in enumerate(scans, 1):
        for fast in modes:
            with tempfile.TemporaryDirectory() as tmp:
                t = time.time()
                rep = cad.analyze(path, tmp, fast=fast)
                wall = time.time() - t
            sm = rep.get("summary", {})
            r = {"seriesuid": uid, "mode": "fast" if fast else "full", "wall_s": round(wall, 2),
                 "n_candidates": sm.get("n_candidates_screened"), "n_findings": sm.get("n_nodules_detected"),
                 "peak_rss_gb": round(proc.memory_info().rss / 2 ** 30, 2) if proc else None}
            r.update({f"t_{k}": v for k, v in (sm.get("timing") or {}).items()})
            rows.append(r)
            print(f"  {i}/{len(scans)} {r['mode']}: {wall:.1f} s  {sm.get('timing')}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f"benchmark_{tag}.csv"), index=False)
    summ = {"machine": machine_info(args.device), "device": args.device, "n_scans": len(scans),
            "load_model_s": round(load_model_s, 1)}
    for m, g in df.groupby("mode"):
        summ[m] = {c: {"median": float(g[c].median()), "p10": float(np.percentile(g[c], 10)),
                       "p90": float(np.percentile(g[c], 90))}
                   for c in g.columns if c.startswith("t_") or c in ("wall_s", "n_candidates", "peak_rss_gb")
                   if pd.api.types.is_numeric_dtype(g[c]) and g[c].notna().any()}
    json.dump(summ, open(os.path.join(out, f"benchmark_{tag}_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print("\nDONE -> send the folder", out)


if __name__ == "__main__":
    main()
