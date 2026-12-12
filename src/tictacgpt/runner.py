from __future__ import annotations

import os
import subprocess
import sys
import traceback

from .util import ROOT, atomic_json, compatible_source, config, digest, lock, now, object_hash, read_json, source_hash, status


def test_gate(final=False):
    log=ROOT/("results/tests_final.log" if final else "results/tests_preflight.log")
    with log.open("w") as f:
        proc=subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    out={"passed":proc.returncode==0,"returncode":proc.returncode,"source_hash":source_hash(),"log":str(log),"log_sha256":digest(log),"completed_at":now()}
    atomic_json("results/final_test_gate.json" if final else "results/test_gate.json",out)
    if proc.returncode:
        raise RuntimeError(f"Correctness tests failed; see {log}")
    return out


def run_all(config_path="configs/main.yaml",resume=False):
    from .game import audit
    from .data import build
    from .runtime import doctor,benchmark
    from .train import train,freeze
    from .evaluate import evaluate
    from .causal import causal,edit,freeze_selections
    from .report import report
    c=config(config_path)
    with lock("runs/runner.lock"):
        stagefile=ROOT/"runs/stages.json"
        manifest={"source_hash":source_hash(),"config_hash":object_hash(c),"stages":{}}
        if stagefile.exists():
            if not resume:
                raise RuntimeError("Runner state exists; pass --resume")
            manifest=read_json(stagefile)
            if not compatible_source(manifest["source_hash"]) or manifest["config_hash"]!=object_hash(c):
                raise RuntimeError("Runner source/config changed; explicit stage invalidation required")
            manifest["source_hash"]=source_hash()
        keepawake=subprocess.Popen(["/usr/bin/caffeinate","-i","-w",str(os.getpid())])
        def stage(name,fn,artifact):
            previous=manifest["stages"].get(name,{})
            if previous.get("status")=="complete":
                if not (ROOT/artifact).exists() or previous["artifact_sha256"]!=digest(ROOT/artifact):
                    raise RuntimeError(f"Completed stage artifact changed: {name}")
                return
            manifest["stages"][name]={"status":"running","started_at":now(),"pid":os.getpid(),"artifact":artifact}
            atomic_json(stagefile,manifest)
            status(name,log=str(ROOT/"runs/runner.log"),next_action=f"complete {name}")
            try:
                fn()
                manifest["stages"][name].update(status="complete",completed_at=now(),artifact_sha256=digest(ROOT/artifact))
            except BaseException as e:
                manifest["stages"][name].update(status="failed",failed_at=now(),error=repr(e))
                atomic_json(stagefile,manifest)
                status("failed",failed_stage=name,error=repr(e),next_action="inspect logs and resume")
                raise
            atomic_json(stagefile,manifest)
        try:
            stage("doctor",doctor,"results/doctor.json")
            stage("exact_audit",audit,"results/audit.json")
            stage("dataset",lambda:build(c["partition_seed"]),"data/manifest.json")
            stage("correctness_tests",test_gate,"results/test_gate.json")
            stage("benchmark",lambda:benchmark("auto"),"results/benchmark.json")
            stage("pilot",lambda:train(c,pilot=True),"runs/pilot/completion.json")
            stage("protocol_freeze",lambda:freeze(c),"results/protocol_freeze.json")
            for seed in c["seeds"]:
                stage(f"train_seed_{seed}",lambda s=seed:train(c,s),f"runs/seed_{seed}/completion.json")
            for seed in c["seeds"]:
                run=f"runs/seed_{seed}"
                stage(f"development_seed_{seed}",lambda r=run:evaluate(r),f"{run}/evaluation/development.json")
                stage(f"discovery_seed_{seed}",lambda r=run:causal(r),f"{run}/causal/discovery.json")
                stage(f"selection_seed_{seed}",lambda r=run:edit(r),f"{run}/edits/selection.json")
            stage("selection_freeze",lambda:freeze_selections(c["seeds"]),"results/selection_freeze.json")
            for seed in c["seeds"]:
                run=f"runs/seed_{seed}"
                for scope in ("final","all"):
                    stage(f"evaluate_{scope}_seed_{seed}",lambda r=run,s=scope:evaluate(r,s),f"{run}/evaluation/{scope}.json")
                stage(f"causal_final_seed_{seed}",lambda r=run:causal(r,"final"),f"{run}/causal/final.json")
                stage(f"edit_final_seed_{seed}",lambda r=run:edit(r,"final"),f"{run}/edits/final.json")
            stage("final_tests",lambda:test_gate(final=True),"results/final_test_gate.json")
            stage("report",report,"results/report_manifest.json")
            status("complete",next_action="inspect manuscript and evidence ledger")
            return manifest
        finally:
            keepawake.terminate()
