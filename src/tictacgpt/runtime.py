from __future__ import annotations

import copy
import os
import platform
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from .util import ROOT, atomic_json, config, now, read_json


def seed_all(seed,deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)


def sync(device):
    if str(device) == "mps":
        torch.mps.synchronize()


def device_auto():
    p = ROOT / "results/benchmark.json"
    if p.exists():
        return read_json(p)["selected"]["device"]
    return "cpu"


def system_info():
    def cmd(args):
        p = subprocess.run(args,capture_output=True,text=True)
        return p.stdout.strip() if p.returncode == 0 else "unavailable: "+p.stderr.strip()
    return dict(created_at=now(), platform=platform.platform(), machine=platform.machine(), chip=cmd(["sysctl","-n","machdep.cpu.brand_string"]), memory_bytes=cmd(["sysctl","-n","hw.memsize"]), macos=platform.mac_ver()[0], python=sys.version, executable=sys.executable, torch=torch.__version__, numpy=np.__version__, mps_built=torch.backends.mps.is_built(),mps_available=torch.backends.mps.is_available(),disk_free_bytes=shutil.disk_usage(ROOT).free, cpu_threads=torch.get_num_threads(),mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","unset"))


def doctor():
    from .model import TicTacGPT, optimizer, accumulated_update
    c = config()
    info = system_info()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Implicit MPS CPU fallback must be disabled")
    info["operations"] = {}
    for device in ["cpu","mps"]:
        if device == "mps" and not torch.backends.mps.is_available():
            info["operations"][device] = {"passed":False,"reason":"MPS unavailable"}
            continue
        try:
            seed_all(123,deterministic=device!="mps")
            model = TicTacGPT(c["model"]).to(device)
            opt,_ = optimizer(model,c["training"])
            x = torch.tensor([[0,1,2,5],[0,5,1,9]],device=device)
            y = torch.tensor([[1,2,5,3],[5,1,9,2]],device=device)
            loss = accumulated_update(model,opt,x,y,torch.tensor([4,4],device=device),2)
            sync(device)
            info["operations"][device] = {"passed":True,"loss":loss,"strict_determinism":device!="mps","determinism_note":"MPS embedding backward lacks a deterministic implementation; seeded runs, strict algorithms disabled" if device=="mps" else "strict deterministic algorithms"}
        except Exception as e:
            info["operations"][device] = {"passed":False,"reason":repr(e)}
    atomic_json("results/doctor.json",info)
    return info


def numerical_agreement():
    from .model import TicTacGPT
    if not torch.backends.mps.is_available():
        return {"passed":False,"reason":"MPS unavailable"}
    seed_all(123,deterministic=False)
    cpu = TicTacGPT(config()["model"])
    mps = copy.deepcopy(cpu).to("mps")
    x = torch.tensor([[0,1,2,5,3,9],[0,5,1,9,2,0]])
    length = torch.tensor([6,5])
    a = cpu(x,length)
    b = mps(x.to("mps"),length.to("mps")).cpu()
    mask = torch.arange(6)[None,:] < length[:,None]
    a[mask].square().mean().backward()
    b[mask].square().mean().backward()
    output_ok = torch.allclose(a[mask],b[mask],atol=1e-4,rtol=1e-3)
    bad = []
    maxgrad = 0.
    for (n,p),(n2,q) in zip(cpu.named_parameters(),mps.named_parameters()):
        diff = float((p.grad-q.grad.cpu()).abs().max())
        maxgrad = max(maxgrad,diff)
        if not torch.allclose(p.grad,q.grad.cpu(),atol=1e-4,rtol=1e-3):
            bad.append(n)
    return {"passed":output_ok and not bad,"output_max_absolute_error":float((a-b).abs().max().detach()),"gradient_max_absolute_error":maxgrad,"failing_gradients":bad,"action_disagreements":int((a[mask].argmax(-1)!=b[mask].argmax(-1)).sum()),"atol":1e-4,"rtol":1e-3}


def benchmark(device="auto", seconds=300):
    from .data import build, training_arrays
    from .model import TicTacGPT, optimizer, accumulated_update
    c = config()
    d = build(c["partition_seed"])
    xx,yy,ll = training_arrays(d)
    idx = np.random.default_rng(123).integers(len(xx),size=512)
    specs = [("cpu",1),("cpu",4)] if device in ("auto","cpu") else []
    agreement = {"passed":False,"reason":"not requested or unavailable"}
    if device in ("auto","mps") and torch.backends.mps.is_available():
        agreement = numerical_agreement()
        if agreement["passed"]:
            specs.append(("mps",4))
    records = []
    for dev,threads in specs:
        for microbatch in [32,16,8]:
            try:
                torch.set_num_threads(threads)
                seed_all(123,deterministic=dev!="mps")
                model = TicTacGPT(c["model"]).to(dev)
                opt,_ = optimizer(model,c["training"])
                x,y,l = [torch.as_tensor(a[idx],device=dev) for a in (xx,yy,ll)]
                for _ in range(5):
                    accumulated_update(model,opt,x,y,l,microbatch)
                sync(dev)
                start = time.perf_counter()
                elapsed = 0.
                timings = []
                while elapsed < seconds or len(timings) < 5:
                    t = time.perf_counter()
                    loss = accumulated_update(model,opt,x,y,l,microbatch)
                    sync(dev)
                    timings.append(time.perf_counter()-t)
                    elapsed = time.perf_counter()-start
                import resource
                rec = {"device":dev,"cpu_threads":threads,"microbatch":microbatch,"accumulation":512//microbatch,"updates":len(timings),"seconds":elapsed,"seconds_per_update":elapsed/len(timings),"median_seconds":float(np.median(timings)),"last_quarter_seconds":float(np.mean(timings[-max(1,len(timings)//4):])),"peak_process_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"loss":loss,"passed":True}
                if dev == "mps":
                    rec.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),mps_driver_bytes=torch.mps.driver_allocated_memory())
                records.append(rec)
                print(rec,flush=True)
                break
            except Exception as e:
                records.append({"device":dev,"cpu_threads":threads,"microbatch":microbatch,"passed":False,"error":repr(e)})
                if "out of memory" not in str(e).lower():
                    break
            finally:
                if dev == "mps":
                    torch.mps.empty_cache()
    good = [r for r in records if r["passed"]]
    if not good:
        raise RuntimeError(f"No usable backend: {records}")
    selected = min(good,key=lambda r:r["seconds_per_update"])
    out = {"created_at":now(),"hardware":system_info(),"numerical_agreement":agreement,"records":records,"selected":selected,"estimated_primary_training_hours":selected["last_quarter_seconds"]*120000/3600,"includes_evaluation_time":False}
    atomic_json("results/benchmark.json",out)
    return out
