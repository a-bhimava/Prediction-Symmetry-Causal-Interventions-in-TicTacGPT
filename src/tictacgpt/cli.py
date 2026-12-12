from __future__ import annotations

import argparse
import json


def main():
    p=argparse.ArgumentParser(description="Reconstructed TicTacGPT research pipeline")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("doctor")
    sub.add_parser("audit")
    b=sub.add_parser("benchmark");b.add_argument("--device",choices=["auto","cpu","mps"],default="auto");b.add_argument("--seconds",type=float,default=300)
    t=sub.add_parser("train");t.add_argument("--config",default="configs/main.yaml");t.add_argument("--seed",type=int,default=0);t.add_argument("--pilot",action="store_true")
    for cmd in ("evaluate","causal","edit"):
        q=sub.add_parser(cmd);q.add_argument("--run",required=True)
        q.add_argument("--scope",choices=(["development","final","all"] if cmd=="evaluate" else ["discovery","final"] if cmd=="causal" else ["development","final"]),default="discovery" if cmd=="causal" else "development")
    q=sub.add_parser("report");q.add_argument("--runs",default="runs/")
    q=sub.add_parser("run-all");q.add_argument("--config",default="configs/main.yaml");q.add_argument("--resume",action="store_true")
    sub.add_parser("freeze")
    args=p.parse_args()
    try:
        if args.command=="doctor":
            from .runtime import doctor
            result=doctor()
        elif args.command=="audit":
            from .game import audit
            result=audit()
        elif args.command=="benchmark":
            from .runtime import benchmark
            result=benchmark(args.device,args.seconds)
        elif args.command=="train":
            from .train import train
            from .util import config
            result=train(config(args.config),args.seed,args.pilot)
        elif args.command=="evaluate":
            from .evaluate import evaluate
            result=evaluate(args.run,args.scope)
        elif args.command=="causal":
            from .causal import causal
            result=causal(args.run,args.scope)
        elif args.command=="edit":
            from .causal import edit
            result=edit(args.run,args.scope)
        elif args.command=="report":
            from .report import report
            result=report(args.runs)
        elif args.command=="freeze":
            from .train import freeze
            result=freeze()
        else:
            from .runner import run_all
            result=run_all(args.config,args.resume)
        # Full outputs are persisted; keep CLI manageable.
        if args.command in ("causal","edit","evaluate"):
            print(f"{args.command} completed; results saved under {args.run}")
        else:
            print(json.dumps(result,indent=2,default=str))
    except (RuntimeError,ValueError,AssertionError,InterruptedError) as exc:
        p.exit(1,f"{type(exc).__name__}: {exc}\n")
