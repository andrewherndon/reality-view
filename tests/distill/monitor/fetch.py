"""Training monitor: pull logs, evals, snapshots and GPU stats from the training boxes → the viewer's dashboard.

    .venv/bin/python tests/distill/monitor/fetch.py            # loop every 120 s (Ctrl-C to stop)
    .venv/bin/python tests/distill/monitor/fetch.py --once     # one pull + a terminal summary
Dashboard: http://localhost:8001/tests/t4/viewer/train.html (with `python3 -m http.server 8001` from the repo root).
Training does not depend on this; if the laptop sleeps the dashboard just goes stale.
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

KEY = os.path.expanduser("~/.ssh/reality-view.pem")
ARMS = {"5": {"host": "<trainer-ip>", "dir": "~/rv/run5", "desc": "run 5: AV2 + CARLA chase pairs, temporal, no GAN, from arm A step 1,000"}}
OTHER = {"W1 (L40S)": "<worker1-ip>", "W2 (L4)": "<worker2-ip>", "W3 (L4)": "<worker3-ip>"}
OUT = Path(__file__).resolve().parents[2] / "t4/viewer/train"; OUT.mkdir(parents=True, exist_ok=True)
STEP = re.compile(r"^step (\d+) \(([\d.]+) min, ([\d.]+) s/step, lr ([\d.e+-]+)\): L2 ([\d.]+) LPIPS ([\d.]+)(?: GAN ([\d.-]+))?")

def ssh(host, cmd, timeout=40):
    try:
        return subprocess.run(["ssh", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes", "-i", KEY, f"ubuntu@{host}", cmd],
                              capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:
        return ""

def pull():
    st = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}, "boxes": {}}
    for name, cfg in ARMS.items():
        h, d = cfg["host"], cfg["dir"]
        raw = ssh(h, f"cat {d}/log.txt 2>/dev/null; echo '@@GPU'; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits; "
                     f"echo '@@PROC'; pgrep -f 'train_fixer.py' >/dev/null && echo running || echo stopped; "
                     f"echo '@@SNAP'; ls -t {d}/snap_*.jpg 2>/dev/null | head -1; echo '@@CKPT'; ls {d}/ckpt_*.pkl 2>/dev/null | wc -l; "
                     f"echo '@@DISK'; df -h / | tail -1 | awk '{{print $4}}'; echo '@@SUMMARY'; cat {d}/summary.txt 2>/dev/null")
        if not raw:
            st["arms"][name] = {"desc": cfg["desc"], "error": "unreachable"}; continue
        log, rest = (raw.split("@@GPU") + [""])[:2]
        sec, cur = {}, "GPU"
        for ln in rest.splitlines():
            if ln.startswith("@@"): cur = ln[2:].strip(); sec[cur] = ""
            else: sec[cur] = (sec.get(cur, "") + "\n" + ln).strip("\n")
        steps, evals, args, events = [], [], {}, []
        for ln in log.splitlines():
            m = STEP.match(ln)
            if m:
                steps.append({"step": int(m[1]), "min": float(m[2]), "s_per_step": float(m[3]), "lr": float(m[4]),
                              "l2": float(m[5]), "lpips": float(m[6]), "gan": float(m[7]) if m[7] else None})
            elif ln.startswith("EVAL "):
                try: evals.append(json.loads(ln[5:]))
                except Exception: pass
            elif ln.startswith("args: "):
                try: args = json.loads(ln[6:])
                except Exception: pass
            elif any(k in ln for k in ("STOP RULE", "LR halved", "saved ckpt", "DONE", "Traceback", "Error")):
                events.append(ln)
        g = sec.get("GPU", "").strip().split(", ")
        snap = sec.get("SNAP", "").strip()
        if snap:
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-i", KEY, f"ubuntu@{h}:{snap}", str(OUT / f"snap_{name}.jpg")], timeout=60)
        total = args.get("steps", 8000); last = steps[-1] if steps else None
        eta_h = ((total - last["step"]) * last["s_per_step"] / 3600) if last else None
        if last and args.get("max_hours"): eta_h = min(eta_h, args["max_hours"] - last["min"] / 60)
        st["arms"][name] = {"desc": cfg["desc"], "host": h, "status": sec.get("PROC", "?").strip(),
                            "done": "DONE" in sec.get("SUMMARY", ""), "steps": steps, "evals": evals, "events": events[-12:],
                            "total_steps": total, "eta_h": eta_h, "ckpts": int(sec.get("CKPT", "0").strip() or 0),
                            "disk_free": sec.get("DISK", "").strip(), "snap": f"train/snap_{name}.jpg" if snap else None,
                            "snap_name": os.path.basename(snap),
                            "gpu": {"util": g[0], "mem_used": g[1], "mem_total": g[2], "temp": g[3]} if len(g) == 4 else None,
                            "args": {k: args.get(k) for k in ("target", "prefill", "lr", "accum", "train_decoder", "lambda_lpips", "lambda_gan", "gan_start", "steps", "max_hours")},
                            "tail": log.splitlines()[-8:]}
    for name, h in OTHER.items():
        out = ssh(h, "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; pgrep -fa 'python' | grep -v pgrep | awk '{print $3}' | sort -u | head -3")
        st["boxes"][name] = {"host": h, "info": out.strip().replace("\n", " · ") or "unreachable"}
    json.dump(st, open(OUT / "status.json", "w"))
    return st

def summary(st):
    print(f"[{st['updated']}]")
    for n, a in st["arms"].items():
        if "error" in a: print(f"  arm {n}: {a['error']}"); continue
        s = a["steps"][-1] if a["steps"] else None; e = a["evals"][-1] if a["evals"] else {}
        eta = f"{a['eta_h']:.1f} h" if a.get("eta_h") is not None else "?"
        print(f"  arm {n} [{a['status']}{', DONE' if a['done'] else ''}] step {s['step'] if s else 0}/{a['total_steps']}  "
              f"{(s or {}).get('s_per_step', 0):.2f} s/step  ETA {eta}  GPU {a['gpu']['util'] if a['gpu'] else '?'}%  ckpts {a['ckpts']}")
        if e:
            if "exam_ind_lpips_hole" in e:
                print(f"      exam (Town10, held out) @ {e['step']}: hole LPIPS ind/temporal {e.get('exam_ind_lpips_hole'):.3f}/{e.get('exam_tem_lpips_hole'):.3f}  "
                      f"close-vehicle PSNR {e.get('exam_ind_psnr_veh'):.2f} (render {e.get('exam_ind_psnr_veh_identity'):.2f})  "
                      f"cam-px PSNR {e.get('exam_ind_psnr_cov'):.2f} (render {e.get('exam_ind_psnr_cov_identity'):.2f})  "
                      f"flicker ind/temporal {e.get('exam_ind_flicker_hole', float('nan')):.1f}/{e.get('exam_tem_flicker_hole', float('nan')):.1f}")
            print(f"      last eval @ {e['step']}: CARLA hole LPIPS {e.get('carla_lpips_hole', float('nan')):.3f}  "
                  f"CARLA cov PSNR {e.get('carla_psnr_cov', float('nan')):.2f} (identity {e.get('carla_psnr_cov_identity', float('nan')):.2f})  "
                  f"val hole LPIPS {e.get('val_hole_lpips', float('nan')):.3f}")
        for ev in a["events"][-2:]: print("      ", ev)

if __name__ == "__main__":
    if "--once" in sys.argv: summary(pull()); sys.exit()
    while True:
        try: summary(pull())
        except Exception as ex: print("fetch error:", ex)
        time.sleep(120)
