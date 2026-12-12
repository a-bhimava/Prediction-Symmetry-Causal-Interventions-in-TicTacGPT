"""Launch and verify a detached local runner; no persistent system service."""
import fcntl
import os
from pathlib import Path
import subprocess
import time

root=Path(__file__).resolve().parents[1]
(root/"runs").mkdir(exist_ok=True)
with (root/"runs/runner.lock").open("a+") as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit("A runner already holds the project lock")
    fcntl.flock(lock,fcntl.LOCK_UN)
with (root/"runs/runner.log").open("ab",buffering=0) as log:
    p=subprocess.Popen([str(root/".venv/bin/python"),"-u","-m","tictacgpt","run-all","--config","configs/main.yaml","--resume"],cwd=root,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
(root/"runs/runner.pid").write_text(str(p.pid)+"\n")
time.sleep(3)
if p.poll() is not None:raise SystemExit(f"Runner exited {p.returncode}; inspect runs/runner.log")
print(f"Runner started: PID {p.pid}; log {root/'runs/runner.log'}")
