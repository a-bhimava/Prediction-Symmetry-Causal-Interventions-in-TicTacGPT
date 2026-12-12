from __future__ import annotations

import numpy as np
import torch

from . import game
from .data import lookup
from .evaluate import infer, log_softmax, metrics, game_tree, weighted
from .util import ROOT, append_jsonl, atomic_json, digest, now, path, read_json


def matched_pairs(d,part,max_histories=8):
    """Fixed rule-only matching, then a reproducible sample of histories per board."""
    boards = d["boards"]
    sources = np.flatnonzero((d["partition"]==part)&d["wins"].any(-1)&(d["terminal"]==0))
    controls = np.flatnonzero((d["partition"]==part)&~d["wins"].any(-1)&(d["terminal"]==0))
    byboard = {}
    for i,bid in enumerate(d["board_ids"]):
        if d["partition"][bid]==part:
            byboard.setdefault(int(bid),[]).append(i)
    out,unmatched = [],[]
    index = {int(k):i for i,k in enumerate(d["keys"])}
    def rank_candidates(bid,w,exclude):
        cs = controls[(d["ply"][controls]==d["ply"][bid]) & np.all(d["legal"][controls][:,w],axis=1)]
        cs = [int(c) for c in cs if c not in exclude]
        return sorted(cs,key=lambda c:(int(np.sum((boards[bid]!=0)!=(boards[c]!=0))),int(np.sum(boards[bid]!=boards[c])),abs(int(d["value"][bid]-d["value"][c])),tuple(boards[c])))
    def map_history(hid,src,dst):
        mapping = {}
        for p in (1,2):
            a = set(np.flatnonzero(boards[src]==p))
            b = set(np.flatnonzero(boards[dst]==p))
            mapping.update({int(m):int(m) for m in a&b})
            mapping.update(dict(zip(sorted(a-b),sorted(b-a))))
        history = [mapping[int(t)-1] for t in d["tokens"][hid,1:d["lengths"][hid]]]
        assert tuple(boards[dst]) == game.board(history)
        key=0
        for move in history:
            key=key*10+move+1
        return index[key]
    for bid in sources:
        w = np.flatnonzero(d["wins"][bid])
        candidates = rank_candidates(bid,w,{int(bid)})
        if not candidates:
            unmatched.append(int(bid))
            continue
        donor = candidates[0]
        control_candidates = rank_candidates(donor,w,{int(bid),donor})
        if not control_candidates:
            unmatched.append(int(bid))
            continue
        third = control_candidates[0]
        histories = np.array(byboard[int(bid)])
        if len(histories)>max_histories:
            histories = np.sort(np.random.default_rng(271828+int(bid)).choice(histories,max_histories,replace=False))
        for h in histories:
            donor_h = map_history(int(h),bid,donor)
            control_h = map_history(donor_h,donor,third)
            out.append((int(h),donor_h,control_h,int(bid),donor,third))
    arr = np.array(out,dtype=np.int64).reshape(-1,6)
    metadata = {"partition":part,"max_histories_per_board":max_histories,"eligible_boards":len(sources),"matched_boards":len(np.unique(arr[:,3])) if len(arr) else 0,"unmatched_board_ids":unmatched,"pair_count":len(arr),"changed_features":[{"source_board":int(b),"donor_board":int(c),"changed_squares":np.flatnonzero(boards[b]!=boards[c]).tolist(),"occupancy_changes":np.flatnonzero((boards[b]!=0)!=(boards[c]!=0)).tolist(),"source_minimax_X":int(d["value"][b]),"donor_minimax_X":int(d["value"][c]),"source_winning_tokens":np.flatnonzero(d["wins"][b]).tolist()} for b,c in sorted(set((int(r[3]),int(r[4])) for r in arr))]}
    return arr,metadata


def altered_logits(model,a,recipients,components,donors=None,scale=None):
    recipients = np.asarray(recipients)
    components = np.asarray(components,dtype=int)
    out=[]
    with torch.no_grad():
        w = model.linear_out.weight[:,components]
        for start in range(0,len(recipients),1024):
            ii = recipients[start:start+1024]
            h = torch.from_numpy(np.array(a["h2"][ii]))
            if len(components):
                z = np.asarray(a["z"][ii])[:,components]
                replacement = z*scale if scale is not None else np.asarray(a["z"][np.asarray(donors)[start:start+1024]])[:,components]
                h += torch.from_numpy(np.array(replacement-z))@w.T
            out.append(model.unembed(model.final_ln(h)).numpy())
    return np.concatenate(out) if out else np.zeros((0,13),dtype=np.float32)


def contrast(logits,mask):
    lp=log_softmax(logits)
    def lse(x):
        mx=x.max(-1)
        return mx+np.log(np.exp(x-mx[:,None]).sum(-1))
    return lse(np.where(mask,lp,-np.inf))-lse(np.where(~mask,lp,-np.inf))


def effect(model,a,d,pairs,components,method):
    ids,donors,third = pairs[:,0],pairs[:,1],pairs[:,2]
    masks = d["wins"][pairs[:,3]]
    base = np.array(a["logits"][ids])
    donorbase = np.array(a["logits"][donors])
    if method=="replacement":
        changed = altered_logits(model,a,ids,components,donors=donors)
        reverse = altered_logits(model,a,donors,components,donors=ids)
        control = altered_logits(model,a,donors,components,donors=third)
    elif method=="zero":
        changed = altered_logits(model,a,ids,components,scale=0)
        reverse = altered_logits(model,a,donors,components,scale=0)
        control = altered_logits(model,a,third,components,scale=0)
        donorbase = np.array(a["logits"][donors])
    elif method=="resample":
        rng=np.random.default_rng(314159)
        sampled=[]
        pools={}
        for bid in pairs[:,3]:
            key=(int(d["partition"][bid]),int(d["ply"][bid]))
            if key not in pools:
                pools[key]=np.flatnonzero((d["partition"][d["board_ids"]]==key[0])&(d["ply"][d["board_ids"]]==key[1])&(d["terminal"][d["board_ids"]]==0))
            sampled.append(rng.choice(pools[key]))
        changed=altered_logits(model,a,ids,components,donors=sampled)
        reverse=altered_logits(model,a,donors,components,donors=sampled)
        control=altered_logits(model,a,third,components,donors=sampled)
    else:
        raise ValueError(method)
    cbase = donorbase if method=="replacement" else np.array(a["logits"][third])
    p=np.exp(log_softmax(base)); q=np.exp(log_softmax(changed))
    r = {"target_contrast_delta":contrast(changed,masks)-contrast(base,masks),"reverse_contrast_delta":contrast(reverse,masks)-contrast(donorbase,masks),"control_contrast_delta":contrast(control,masks)-contrast(cbase,masks),"target_winning_mass_delta":((q-p)*masks).sum(-1),"unrelated_probability_l1":(np.abs(q-p)*~masks).sum(-1),"winning_action_delta":masks[np.arange(len(ids)),changed.argmax(-1)].astype(float)-masks[np.arange(len(ids)),base.argmax(-1)],"target_logits_delta":changed-base}
    return r


def causal(run,scope="discovery"):
    d,a,model,state=infer(run,"development" if scope=="discovery" else "final")
    part=0 if scope=="discovery" else 2
    pairs,meta=matched_pairs(d,part)
    folder=path(run)/"causal"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f"{scope}_pairs.npz",pairs=pairs)
    atomic_json(folder/f"{scope}_matching.json",meta)
    if scope=="discovery":
        scores=np.full(512,-np.inf)
        if len(pairs):
            masks=d["wins"][pairs[:,3]]
            base=contrast(a["logits"][pairs[:,0]],masks)
            donorbase=contrast(a["logits"][pairs[:,1]],masks)
            for j in range(512):
                forward=altered_logits(model,a,pairs[:,0],[j],donors=pairs[:,1])
                reverse=altered_logits(model,a,pairs[:,1],[j],donors=pairs[:,0])
                score=.5*((contrast(forward,masks)-base)-(contrast(reverse,masks)-donorbase))
                scores[j]=weighted(score,pairs[:,3])["board_balanced"]
        ranked=sorted((j for j in range(512) if scores[j]>0),key=lambda j:(-scores[j],j))
        groups=[]
        for k in state["config"]["causal"]["group_sizes"]:
            group=ranked[:k]
            if group not in groups:
                groups.append(group)
        if not groups:
            groups=[[]]
        selection={"created_at":now(),"checkpoint_sha256":digest(path(run)/"final.pt"),"ranked_components":ranked,"groups":groups,"scores":[float(x) if np.isfinite(x) else None for x in scores],"location":"final valid position, post-internal-LayerNorm z","predicted_direction":"no-win donor into winning target increases W-vs-rest contrast; reverse decreases it","sample_policy":"at most eight fixed rule-selected histories per matched winning board"}
        atomic_json(folder/"candidates.json",selection)
    else:
        selection=read_json(folder/"candidates.json")
    summaries={}
    if len(pairs):
        for gi,group in enumerate(selection["groups"]):
            for method in ("replacement","zero","resample"):
                raw=effect(model,a,d,pairs,group,method)
                np.savez_compressed(folder/f"{scope}_group{gi}_{method}.npz",**raw)
                summaries[f"group{gi}_{method}"]={k:weighted(v,pairs[:,3]) for k,v in raw.items() if v.ndim==1}
            # Unrelated component control, norm matched and selected independently of final data.
            control=random_groups(model,group,1,314159+gi)[0]
            raw=effect(model,a,d,pairs,control,"replacement")
            np.savez_compressed(folder/f"{scope}_group{gi}_unrelated.npz",**raw)
            summaries[f"group{gi}_unrelated"]={"components":control,**{k:weighted(v,pairs[:,3]) for k,v in raw.items() if v.ndim==1}}
    out={"scope":scope,"matching":meta,"results":summaries,"candidates":selection}
    atomic_json(folder/f"{scope}.json",out)
    return out


def random_groups(model,group,n,seed):
    norm=model.linear_out.weight.detach().norm(dim=0).numpy()
    order=np.argsort(norm,kind="stable")
    decile=np.empty(512,dtype=int);decile[order]=np.minimum(9,np.arange(512)*10//512)
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(n):
        chosen=[]
        for j in group:
            allowed=[i for i in range(512) if i not in group and i not in chosen]
            distance=min(abs(int(decile[i]-decile[j])) for i in allowed)
            candidates=[i for i in allowed if abs(int(decile[i]-decile[j]))==distance]
            chosen.append(int(rng.choice(candidates)))
        out.append(chosen)
    return out


def output_edit(logits,scale):
    out=np.array(logits,copy=True)
    if scale==1:return out
    center=out[:,1:10].mean(-1,keepdims=True)
    out[:,1:10]=center+scale*(out[:,1:10]-center)
    return out


def selection_metrics(d,logits,ids):
    summary,_=metrics(d,logits,ids,symmetry=False)
    get=lambda group,key:summary[group][key]["board_balanced"]
    return {"win_rate":get("immediate_win","win_action"),"invalid_rate":get("nonterminal","invalid_action"),"kl":get("nonterminal","kl")}


def ranking(record):
    m=record["metrics"]
    return (-(m["win_rate"] if m["win_rate"] is not None else -1),m["invalid_rate"],m["kl"],len(record.get("components",[])),abs(record["scale"]-1),record["scale"],tuple(record.get("components",[])))


def edit(run,scope="development"):
    d,a,model,state=infer(run,"development" if scope=="development" else "all")
    folder=path(run)/"edits";folder.mkdir(exist_ok=True)
    cc=state["config"]["causal"]
    candidates=read_json(path(run)/"causal/candidates.json")
    allids=np.arange(len(d["keys"]))
    if scope=="development":
        ids=np.flatnonzero(d["partition"][d["board_ids"]]==1)
        # Store predictions only for the selected partition in the tuning workspace.
        workspace=np.zeros((len(d["keys"]),13),dtype=np.float32)
        records=[]
        searchfile=folder/"search.jsonl"
        import json
        prior=[json.loads(line) for line in searchfile.read_text().splitlines()] if searchfile.exists() else []
        def cached(kind,group,scale):
            return next((r for r in prior if r["kind"]==kind and r.get("components",[])==group and r["scale"]==scale),None)
        def search(groups,kind):
            local=[]
            for group in groups:
                for scale in cc["scales"]:
                    record=cached(kind,group,scale)
                    if record is None:
                        workspace[ids]=altered_logits(model,a,ids,group,scale=scale)
                        record={"kind":kind,"components":group,"scale":scale,"metrics":selection_metrics(d,workspace,ids)}
                        append_jsonl(searchfile,record)
                    records.append(record);local.append(record)
            return min(local,key=ranking)
        targeted=search(candidates["groups"],"targeted")
        random_choices=[]
        largest=max(candidates["groups"],key=len)
        random_banks=random_groups(model,largest,cc["random_replicates"],cc["random_seed"]+state["seed"])
        for ri,bank in enumerate(random_banks):
            groups=[bank[:len(g)] for g in candidates["groups"]]
            random_choices.append(search(groups,f"random_{ri}"))
        output_records=[]
        for scale in cc["output_scales"]:
            r=cached("output",[],scale)
            if r is None:
                workspace[ids]=output_edit(a["logits"][ids],scale)
                r={"kind":"output","scale":scale,"metrics":selection_metrics(d,workspace,ids)}
                append_jsonl(searchfile,r)
            output_records.append(r)
        selected={"created_at":now(),"checkpoint_sha256":digest(path(run)/"final.pt"),"targeted":targeted,"random":random_choices,"output":min(output_records,key=ranking),"search_sha256":digest(searchfile),"selection_partition":"development","all_search_records":len(records)+len(output_records)}
        atomic_json(folder/"selection.json",selected)
        return selected
    selected=read_json(folder/"selection.json")
    specs=[{"kind":"unedited","components":[],"scale":1},selected["targeted"],selected["output"],{"kind":"rule_informed"}]+selected["random"]
    results=[]
    for spec in specs:
        kind=spec["kind"]
        if (folder/f"{kind}_results.json").exists():
            previous=read_json(folder/f"{kind}_results.json")
            if previous["spec"]!=spec:
                raise RuntimeError("Completed edit comparison differs from frozen selection")
            results.append(previous)
            continue
        if kind=="output":
            logits=output_edit(a["logits"],spec["scale"])
        elif kind=="rule_informed":
            logits=np.array(a["logits"])
            win=d["wins"][d["board_ids"]]
            logits[win.any(-1)[:,None]&~win]=-np.inf
        else:
            logits=altered_logits(model,a,allids,spec["components"],scale=spec["scale"])
        result={"spec":spec,"gameplay":game_tree(d,logits),"metrics":{}}
        for label,parts in [("final",[2]),("global",[0,1,2])]:
            ids=np.flatnonzero(np.isin(d["partition"][d["board_ids"]],parts))
            summary,raw=metrics(d,logits,ids,symmetry=False)
            result["metrics"][label]=summary
            np.savez_compressed(folder/f"{kind}_{label}_raw.npz",**raw)
        atomic_json(folder/f"{kind}_results.json",result)
        results.append(result)
    atomic_json(folder/"final.json",{"created_at":now(),"comparisons":results})
    return results


def freeze_selections(seeds):
    runs={}
    for seed in seeds:
        name=f"runs/seed_{seed}"
        runs[name]={file:digest(ROOT/name/file) for file in ["final.pt","causal/candidates.json","edits/selection.json","edits/search.jsonl"]}
    record={"frozen_at":now(),"runs":runs}
    file=ROOT/"results/selection_freeze.json"
    if file.exists():
        old=read_json(file)
        if old["runs"]!=runs:
            raise RuntimeError("Selections changed after final evaluation was enabled")
        return old
    atomic_json(file,record)
    return record
