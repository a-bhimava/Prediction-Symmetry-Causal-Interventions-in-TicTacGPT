from __future__ import annotations

import numpy as np
from . import game
from .util import ROOT, atomic_json, digest, object_hash, now


def build(seed=271828):
    filename = ROOT / "data/domain.npz"
    manifest = ROOT / "data/manifest.json"
    if filename.exists() and manifest.exists():
        import json
        m = json.loads(manifest.read_text())
        if m["partition_seed"] != seed or m["sha256"] != digest(filename):
            raise RuntimeError("Dataset mismatch; preserve old outputs and rebuild explicitly")
        return load()
    bs = game.boards()
    bindex = {b:i for i,b in enumerate(bs)}
    split = game.partition(seed)
    n = 549946
    tokens = np.zeros((n,10), dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    bids = np.zeros(n, dtype=np.int64)
    keys = np.zeros(n, dtype=np.int64)
    cursor = 0
    def walk(b, h, key):
        nonlocal cursor
        i = cursor
        cursor += 1
        tokens[i,1:len(h)+1] = np.array(h)+1
        lengths[i] = len(h)+1
        bids[i] = bindex[b]
        keys[i] = key
        for move in game.legal(b):
            walk(game.play(b,move), h+(move,), key*10+move+1)
    walk(game.EMPTY, (), 0)
    assert cursor == n
    targets = np.zeros((len(bs),13), dtype=np.float64)
    optimal = np.zeros((len(bs),13), dtype=bool)
    wins = optimal.copy()
    legal = optimal.copy()
    occupied = optimal.copy()
    terminal = np.array([game.result(b) for b in bs], dtype=np.int64)
    for i,b in enumerate(bs):
        occupied[i,1:10] = np.array(b) != 0
        if terminal[i]:
            targets[i,9+terminal[i]] = 1
        else:
            c = np.array(game.counts(b))
            targets[i,1:10] = c/c.sum()
            legal[i,np.array(game.legal(b))+1] = True
            optimal[i,np.array(game.optimal(b), dtype=int)+1] = True
            wins[i,np.array(game.wins(b), dtype=int)+1] = True
    arrays = dict(tokens=tokens, lengths=lengths, board_ids=bids, keys=keys, boards=np.array(bs), targets=targets, optimal=optimal, wins=wins, legal=legal, occupied=occupied, terminal=terminal, partition=np.array([split[game.canonical(b)] for b in bs]), ply=np.array([sum(v!=0 for v in b) for b in bs]), value=np.array([game.value_x(b) for b in bs]))
    filename.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(filename, **arrays)
    partition_hash = object_hash({str(b):split[game.canonical(b)] for b in bs})
    atomic_json(manifest, {"created_at":now(),"sha256":digest(filename),"partition_hash":partition_hash,"partition_seed":seed,"history_count":cursor,"board_count":len(bs),"class_counts":[sum(v==i for v in split.values()) for i in range(3)]})
    return arrays


def load():
    with np.load(ROOT / "data/domain.npz", allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def training_arrays(d):
    idx = np.flatnonzero(d["terminal"][d["board_ids"]] > 0)
    x = d["tokens"][idx].copy()
    lengths = d["lengths"][idx].copy()
    y = np.full_like(x, -100)
    y[:,:-1] = x[:,1:]
    y[np.arange(len(idx)), lengths-1] = 9+d["terminal"][d["board_ids"][idx]]
    y[np.arange(10)[None,:] >= lengths[:,None]] = -100
    return x,y,lengths


def lookup(d, keys):
    order = np.argsort(d["keys"])
    pos = np.searchsorted(d["keys"][order], keys)
    if np.any(pos >= len(order)) or not np.array_equal(d["keys"][order[pos]], keys):
        raise ValueError("Unknown or illegal histories")
    return order[pos]
