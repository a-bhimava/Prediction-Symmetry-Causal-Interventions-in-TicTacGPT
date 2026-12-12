from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from . import game
from .data import build, lookup
from .model import TicTacGPT
from .train import load_checkpoint
from .util import ROOT, atomic_json, digest, now, path, read_json


def load_model(run):
    run = path(run)
    state = load_checkpoint(run/"final.pt")
    model = TicTacGPT(state["config"]["model"])
    model.load_state_dict(state["model"])
    model.eval()
    torch.set_num_threads(state["config"]["training"]["cpu_threads"])
    return model,state


def require_final():
    marker = ROOT/"results/selection_freeze.json"
    if not marker.exists():
        raise RuntimeError("Final/global neural evaluation requires all-seed selection freeze")
    frozen = read_json(marker)
    for run, hashes in frozen["runs"].items():
        for name,h in hashes.items():
            if digest(ROOT/run/name) != h:
                raise RuntimeError("Frozen selection/checkpoint was changed")


def infer(run, scope="development"):
    run = path(run)
    if scope in ("final","all"):
        require_final()
    model,state = load_model(run)
    d = build(state["config"]["partition_seed"])
    partitions = [0,1] if scope == "development" else [2] if scope == "final" else [0,1,2]
    cache = run/"cache"
    cache.mkdir(exist_ok=True)
    h = digest(run/"final.pt")
    manifest_path = cache/"manifest.json"
    done = []
    if manifest_path.exists():
        old = read_json(manifest_path)
        if old["checkpoint_sha256"] != h:
            raise RuntimeError("Prediction cache checkpoint mismatch")
        done = old["partitions"]
    arrays = {}
    for name,width in [("logits",13),("h2",128),("z",512)]:
        file = cache/f"{name}.npy"
        arrays[name] = np.lib.format.open_memmap(file,mode="r+" if file.exists() else "w+",dtype=np.float32,shape=(len(d["keys"]),width))
    todo = sorted(set(partitions)-set(done))
    ids = np.flatnonzero(np.isin(d["partition"][d["board_ids"]],todo))
    device = state["config"]["training"]["device"]
    model.to(device)
    batch = state["config"]["evaluation"]["batch_size"]
    with torch.no_grad():
        for start in range(0,len(ids),batch):
            ii = ids[start:start+batch]
            x = torch.as_tensor(d["tokens"][ii],device=device)
            l = torch.as_tensor(d["lengths"][ii],device=device)
            _,a = model(x,l,cache=True)
            row = torch.arange(len(ii),device=device)
            z = a["z"][row,l-1]
            h2 = a["h1"][row,l-1]+model.linear_out(z)
            arrays["z"][ii] = z.cpu().numpy()
            arrays["h2"][ii] = h2.cpu().numpy()
            arrays["logits"][ii] = model.unembed(model.final_ln(h2)).cpu().numpy()
    for a in arrays.values():
        a.flush()
    atomic_json(manifest_path,{"checkpoint_sha256":h,"partitions":sorted(set(done+todo)),"created_at":now(),"dataset":read_json("data/manifest.json")})
    return d,arrays,model.cpu(),state


def log_softmax(logits):
    logits = np.asarray(logits,dtype=np.float64)
    m = np.max(logits,axis=-1,keepdims=True)
    shifted = logits-m
    return shifted-np.log(np.exp(shifted).sum(-1,keepdims=True))


def transformed_keys(d,indices,g):
    mapping = np.array([0]+[i+1 for i in g])
    transformed = mapping[d["tokens"][indices]]
    keys = np.zeros(len(indices),dtype=np.int64)
    for j in range(1,10):
        keys = np.where(j < d["lengths"][indices],keys*10+transformed[:,j],keys)
    return keys


def weighted(values,bids):
    values = np.asarray(values)
    unique,inverse = np.unique(bids,return_inverse=True)
    if not len(unique):
        return {"history_weighted":None,"board_balanced":None,"histories":0,"boards":0}
    means = np.bincount(inverse,weights=values,minlength=len(unique))/np.bincount(inverse,minlength=len(unique))
    return {"history_weighted":float(np.mean(values)),"board_balanced":float(np.mean(means)),"histories":len(values),"boards":len(unique)}


def metrics(d,logits,indices,symmetry=True):
    indices = np.asarray(indices)
    b = d["board_ids"][indices]
    nt = d["terminal"][b] == 0
    lp = log_softmax(logits[indices])
    p = np.exp(lp)
    target = d["targets"][b]
    positive = target > 0
    logt = np.zeros_like(target)
    logt[positive] = np.log(target[positive])
    terms = np.zeros_like(target)
    terms[positive] = target[positive]*(logt[positive]-lp[positive])
    kl = terms.sum(-1)
    selected = np.argmax(logits[indices],axis=-1)
    rows = np.arange(len(b))
    legal = d["legal"][b]
    win = d["wins"][b]
    opt = d["optimal"][b]
    special = p[:,[0,10,11,12]].sum(-1)
    masked = np.where(legal,logits[indices],-np.inf).argmax(-1)
    raw = {"kl":kl,"continuation_top1":(target[rows,selected] == target.max(-1)).astype(float),"optimal_mass":(p*opt).sum(-1),"optimal_action":opt[rows,selected].astype(float),"win_action":win[rows,selected].astype(float),"winning_mass":(p*win).sum(-1),"occupied_mass":(p*d["occupied"][b]).sum(-1),"special_mass":special,"invalid_action":(~legal[rows,selected]).astype(float),"legal_mask_optimal_action":opt[rows,masked].astype(float),"legal_mask_win_action":win[rows,masked].astype(float),"terminal_accuracy":(selected==target.argmax(-1)).astype(float)}
    if symmetry:
        # All symmetry-related histories are guaranteed to share the partition.
        tv = np.zeros(len(b))
        agreement = np.zeros(len(b))
        for g in game.D4:
            gi = lookup(d,transformed_keys(d,indices,g))
            permutation = np.array([0]+[i+1 for i in g]+[10,11,12])
            gp = np.exp(log_softmax(logits[gi]))[:,permutation]
            tv += np.abs(p-gp).sum(-1)/16
            agreement += (permutation[selected] == np.argmax(logits[gi],axis=-1))/8
        raw["eqtv"] = tv
        raw["hard_symmetry_agreement"] = agreement
    masks = {"nonterminal":nt,"terminal":~nt,"immediate_win":nt & win.any(-1)}
    tied = (target==target.max(-1,keepdims=True)).sum(-1)>1
    masks["tied"] = nt&tied
    masks["unique"] = nt&~tied
    for ply in range(10):
        masks[f"ply_{ply}"] = nt & (d["ply"][b] == ply)
    masks["X_to_move"] = nt & (d["ply"][b]%2==0)
    masks["O_to_move"] = nt & (d["ply"][b]%2==1)
    summary = {}
    for name,mask in masks.items():
        summary[name] = {k:weighted(v[mask],b[mask]) for k,v in raw.items()}
    # Variation over legal histories of a board, without choosing a representative.
    board_ids,inverse = np.unique(b,return_inverse=True)
    sizes = np.bincount(inverse)
    meanp = np.stack([np.bincount(inverse,weights=p[:,j])/sizes for j in range(13)],axis=-1)
    history_tv = .5*np.abs(p-meanp[inverse]).sum(-1)
    action_counts = np.zeros((len(board_ids),13),dtype=np.int64)
    np.add.at(action_counts,(inverse,selected),1)
    disagreement = 1-action_counts.max(-1)/sizes
    summary["history_dependence"] = {"tv_to_board_mean":weighted(history_tv[nt],b[nt]),"board_balanced_action_disagreement":float(disagreement[d["terminal"][board_ids]==0].mean()) if nt.any() else None}
    raw.update(indices=indices,board_ids=b,selected=selected)
    return summary,raw


def game_tree(d,logits=None,policy=None):
    """Exact history-dependent deployed policy vs best response and random."""
    keyindex = {int(k):i for i,k in enumerate(d["keys"])}
    if policy is None:
        policy = np.argmax(logits,axis=-1)
    results = {}
    root = keyindex[0]
    for role in (1,2):
        best = np.zeros(len(d["keys"]))
        random_wdl = np.zeros((len(d["keys"]),3))
        for i in np.argsort(-d["lengths"],kind="stable"):
            bid = d["board_ids"][i]
            r = d["terminal"][bid]
            if r:
                v = 0 if r==3 else 1 if r==role else -1
                best[i] = v
                random_wdl[i,{1:0,0:1,-1:2}[v]] = 1
                continue
            legal = np.flatnonzero(d["legal"][bid])
            children = np.array([keyindex[int(d["keys"][i])*10+int(t)] for t in legal])
            turn = 1+d["ply"][bid]%2
            if turn == role:
                action = int(policy[i])
                if action not in legal:
                    best[i] = -1
                    random_wdl[i,2] = 1
                else:
                    child = keyindex[int(d["keys"][i])*10+action]
                    best[i] = best[child]
                    random_wdl[i] = random_wdl[child]
            else:
                best[i] = best[children].min()
                random_wdl[i] = random_wdl[children].mean(0)
        nt = d["terminal"][d["board_ids"]]==0
        results[str(role)] = {"from_start_best_response_value":float(best[root]),"from_start_random_opponent_wdl":random_wdl[root].tolist(),"arbitrary_position_best_response_value":weighted(best[nt],d["board_ids"][nt])}
    return results


def evaluate(run,scope="development"):
    d,a,model,state = infer(run,scope)
    parts = [0,1] if scope=="development" else [2] if scope=="final" else [0,1,2]
    ids = np.flatnonzero(np.isin(d["partition"][d["board_ids"]],parts))
    summary,raw = metrics(d,a["logits"],ids)
    out = {"scope":scope,"created_at":now(),"checkpoint_sha256":digest(path(run)/"final.pt"),"metrics":summary}
    if scope=="all":
        out["gameplay"] = game_tree(d,a["logits"])
    folder = path(run)/"evaluation"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f"{scope}_raw.npz",**raw)
    atomic_json(folder/f"{scope}.json",out)
    return out
