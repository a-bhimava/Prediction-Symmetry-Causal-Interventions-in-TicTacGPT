from __future__ import annotations

import copy
import os
import random
import signal
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import build, training_arrays
from .model import TicTacGPT, accumulated_update, optimizer
from .runtime import seed_all, system_info, sync
from .util import ROOT, append_jsonl, atomic_json, compatible_source, config, digest, lock, now, object_hash, path, read_json, source_hash, status


def atomic_checkpoint(filename,state):
    filename = path(filename)
    filename.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp = tempfile.mkstemp(prefix="checkpoint.",dir=filename.parent)
    os.close(fd)
    try:
        torch.save(state,tmp)
        with open(tmp,"rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp,filename)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def rng_state():
    out = dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state())
    if torch.backends.mps.is_available():
        out["mps"] = torch.mps.get_rng_state()
    return out


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def load_checkpoint(filename):
    # Only project-created, trusted local checkpoints. Optimizer/RNG state needs pickle.
    return torch.load(path(filename),map_location="cpu",weights_only=False)


def resolved_config(c):
    c = copy.deepcopy(c)
    if c["training"]["device"] == "auto":
        b = read_json("results/benchmark.json")["selected"]
        for k in ("device","cpu_threads","microbatch"):
            c["training"][k] = b[k]
        c["training"]["deterministic"] = b["device"] != "mps"
    return c


def train(c=None, seed=0, pilot=False, resume=True):
    c = resolved_config(c or config())
    if pilot:
        c["training"]["updates"] = c["pilot"]["updates"]
        seed = c["pilot"]["seed"]
    else:
        frozen = read_json("results/protocol_freeze.json")
        if frozen["config_hash"] != object_hash(c):
            raise RuntimeError("Configuration differs from frozen protocol")
        if not compatible_source(frozen["source_hash"]):
            raise RuntimeError("Source differs from frozen protocol; do not silently resume changed code")
    run = ROOT / "runs" / ("pilot" if pilot else f"seed_{seed}")
    run.mkdir(parents=True,exist_ok=True)
    with lock("runs/training.lock"):
        return _train(c,seed,run,pilot,resume)


def _train(c,seed,run,pilot,resume):
    tc = c["training"]
    dev = tc["device"]
    torch.set_num_threads(tc["cpu_threads"])
    seed_all(seed,tc["deterministic"])
    d = build(c["partition_seed"])
    xx,yy,ll = training_arrays(d)
    model = TicTacGPT(c["model"]).to(dev)
    opt,groups = optimizer(model,tc)
    sampler = torch.Generator(device="cpu").manual_seed(seed+100000)
    start_update = 0
    metadata = {"seed":seed,"pilot":pilot,"config":c,"config_hash":object_hash(c),"source_hash":source_hash(),"dataset":read_json("data/manifest.json"),"hardware":system_info(),"optimizer_groups":groups}
    latest = run / "latest.pt"
    if (run/"final.pt").exists():
        final = load_checkpoint(run/"final.pt")
        if final["config_hash"] != metadata["config_hash"] or not compatible_source(final["source_hash"]):
            raise RuntimeError("Existing final checkpoint has different configuration/source")
        if final["update"] == tc["updates"] and (run/"completion.json").exists():
            return read_json(run/"completion.json")
        latest = run/"final.pt"
    if not latest.exists() and (run/"previous.pt").exists():
        latest=run/"previous.pt"
    if latest.exists():
        if not resume:
            raise RuntimeError("Existing run requires resume; refusing overwrite")
        try:
            state = load_checkpoint(latest)
        except Exception:
            if latest.name=="previous.pt" or not (run/"previous.pt").exists():raise
            append_jsonl(run/"recovery.jsonl",{"time":now(),"reason":"latest checkpoint unreadable","fallback":"previous.pt"})
            state=load_checkpoint(run/"previous.pt")
        for k in ["config_hash","source_hash"]:
            if (not compatible_source(state[k])) if k=="source_hash" else state[k] != metadata[k]:
                raise RuntimeError(f"Resume mismatch: {k}")
        if state["dataset"] != metadata["dataset"]:
            raise RuntimeError("Resume dataset mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sampler.set_state(state["sampler"])
        restore_rng(state["rng"])
        start_update = state["update"]
    latest=run/"latest.pt"
    atomic_json(run/"config.json",metadata)
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    old_handlers = {s:signal.signal(s,request_stop) for s in (signal.SIGTERM,signal.SIGINT)}
    baseline_counts = np.bincount(yy[yy!=-100],minlength=13).astype(float)
    baseline_probs = baseline_counts/baseline_counts.sum()
    baseline_loss = float(-(baseline_probs[baseline_probs>0]*np.log(baseline_probs[baseline_probs>0])).sum())
    evaluation_ids = np.random.default_rng(90210).choice(len(xx),4096,replace=False)
    last_loss = None
    t0 = time.perf_counter()
    try:
        for update in range(start_update+1,tc["updates"]+1):
            ids = torch.randint(len(xx),(tc["batch_size"],),generator=sampler).numpy()
            x,y,l = [torch.as_tensor(a[ids],device=dev) for a in (xx,yy,ll)]
            last_loss = accumulated_update(model,opt,x,y,l,tc["microbatch"])
            if update % tc["log_every"] == 0 or update == 1:
                elapsed = time.perf_counter()-t0
                rec = {"time":now(),"update":update,"loss":last_loss,"seconds_per_update":elapsed/(update-start_update),"pid":os.getpid()}
                append_jsonl(run/"train.jsonl",rec)
                print(f"{run.name} update {update}/{tc['updates']} loss={last_loss:.5f} seconds/update={rec['seconds_per_update']:.3f}",flush=True)
                status("pilot" if pilot else "training",run=str(run),completed_updates=update,total_updates=tc["updates"],log=str(run/"train.jsonl"),next_action="finish fixed-budget training")
            if update % tc["checkpoint_every"] == 0 or update == tc["updates"] or stop:
                sync(dev)
                state = {**metadata,"model":model.state_dict(),"optimizer":opt.state_dict(),"sampler":sampler.get_state(),"rng":rng_state(),"update":update,"saved_at":now()}
                if latest.exists():
                    os.replace(latest,run/"previous.pt")
                atomic_checkpoint(latest,state)
                if update % tc["milestone_every"] == 0:
                    atomic_checkpoint(run/f"update_{update:06}.pt",state)
                if update == tc["updates"]:
                    atomic_checkpoint(run/"final.pt",state)
            if stop:
                status("interrupted",run=str(run),completed_updates=update,next_action="resume from latest.pt")
                raise InterruptedError("Graceful stop; completed update checkpoint saved")
        model.eval()
        losses,ntokens = 0.,0
        with torch.no_grad():
            for start in range(0,len(evaluation_ids),tc["microbatch"]):
                ids = evaluation_ids[start:start+tc["microbatch"]]
                x,y,l = [torch.as_tensor(a[ids],device=dev) for a in (xx,yy,ll)]
                losses += float(F.cross_entropy(model(x,l).reshape(-1,13),y.reshape(-1),ignore_index=-100,reduction="sum").cpu())
                ntokens += int((y!=-100).sum().cpu())
        out = {"completed_at":now(),"updates":tc["updates"],"pilot":pilot,"seed":seed,"checkpoint_sha256":digest(run/"final.pt"),"diagnostic_token_nll":losses/ntokens,"constant_frequency_nll":baseline_loss,"learned_against_baseline":losses/ntokens < baseline_loss,"training_seconds_this_session":time.perf_counter()-t0}
        atomic_json(run/"completion.json",out)
        if pilot and not out["learned_against_baseline"]:
            raise RuntimeError("Pilot failed learning gate")
        return out
    finally:
        for s,handler in old_handlers.items():
            signal.signal(s,handler)


def freeze(c=None):
    c = resolved_config(c or config())
    pilot = read_json("runs/pilot/completion.json")
    if not pilot["learned_against_baseline"]:
        raise RuntimeError("Pilot gate failed")
    tests = read_json("results/test_gate.json")
    if not tests["passed"]:
        raise RuntimeError("Test gate failed")
    if tests["source_hash"] != source_hash():
        raise RuntimeError("Correctness tests did not cover the current source")
    record = {"frozen_at":now(),"config":c,"config_hash":object_hash(c),"source_hash":source_hash(),"dataset":read_json("data/manifest.json"),"pilot":pilot,"tests":tests}
    existing = ROOT/"results/protocol_freeze.json"
    if existing.exists():
        old = read_json(existing)
        if old["config_hash"] != record["config_hash"] or old["source_hash"] != record["source_hash"]:
            raise RuntimeError("Existing protocol differs; explicit amendment required")
        return old
    atomic_json(existing,record)
    return record
