"""Exact standard Tic-Tac-Toe. Boards use 0=empty, 1=X, 2=O."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import random

EMPTY = (0,) * 9
LINES = ((0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6))


def result(b):
    for a, c, d in LINES:
        if b[a] and b[a] == b[c] == b[d]:
            return b[a]
    return 3 if all(b) else 0


def player(b):
    return 1 + (sum(v != 0 for v in b) % 2)


def legal(b):
    return () if result(b) else tuple(i for i, v in enumerate(b) if not v)


def play(b, move):
    if move not in legal(b):
        raise ValueError(f"Illegal move {move} on {b}")
    return b[:move] + (player(b),) + b[move+1:]


def board(history):
    b = EMPTY
    for move in history:
        b = play(b, int(move))
    return b


@lru_cache(None)
def continuations(b):
    return 1 if result(b) else sum(continuations(play(b, m)) for m in legal(b))


def counts(b):
    return tuple(continuations(play(b, m)) if m in legal(b) else 0 for m in range(9))


@lru_cache(None)
def value_x(b):
    r = result(b)
    if r:
        return {1: 1, 2: -1, 3: 0}[r]
    vs = [value_x(play(b, m)) for m in legal(b)]
    return (max if player(b) == 1 else min)(vs)


def optimal(b):
    return tuple(m for m in legal(b) if value_x(play(b, m)) == value_x(b))


def wins(b):
    return tuple(m for m in legal(b) if result(play(b, m)) == player(b))


def policy(b,kind):
    """Exact 13-token distribution, with terminal result tokens handled explicitly."""
    p=[0.]*13
    r=result(b)
    if r:
        p[9+r]=1.
        return tuple(p)
    if kind=="continuation":
        c=counts(b);total=sum(c)
        p[1:10]=[v/total for v in c]
    else:
        actions=legal(b) if kind=="uniform_legal" else optimal(b) if kind=="minimax" else None
        if actions is None:raise ValueError(kind)
        for m in actions:p[m+1]=1/len(actions)
    return tuple(p)


def reference_audit():
    """Board recursion is valid here because these policies are board functions."""
    import numpy as np
    from .util import atomic_json,now
    bs=boards();nts=[b for b in bs if not result(b)]
    prefix_weights=Counter({EMPTY:1})
    for b in sorted(bs,key=lambda b:sum(v!=0 for v in b)):
        for m in legal(b):prefix_weights[play(b,m)]+=prefix_weights[b]
    out={"created_at":now(),"history_independence":"by construction for exact reference policies only","policies":{}}
    for kind in ("continuation","uniform_legal","minimax"):
        rows=[]
        for b in nts:
            p=np.array(policy(b,kind));t=np.array(policy(b,"continuation"));selected=int(p.argmax())-1
            positive=t>0
            with np.errstate(divide="ignore"):
                kl=float(np.sum(t[positive]*(np.log(t[positive])-np.log(p[positive]))))
            rows.append([kl,float(t[selected+1]==t.max()),sum(p[m+1] for m in optimal(b)),float(selected in optimal(b)),float(selected in wins(b))])
        arr=np.array(rows);weights=np.array([prefix_weights[b] for b in nts])
        fields=["kl","continuation_top1","optimal_mass","optimal_action","win_action"]
        summary={}
        for j,name in enumerate(fields):
            use=np.array([bool(wins(b)) for b in nts]) if name=="win_action" else np.ones(len(nts),dtype=bool)
            summary[name]={"board_balanced":float(arr[use,j].mean()),"history_weighted":float(np.average(arr[use,j],weights=weights[use]))}
        for role in (1,2):
            for deployment in ("stochastic","greedy"):
                @lru_cache(None)
                def outcome(b,adversarial):
                    r=result(b)
                    if r:
                        v=0 if r==3 else 1 if r==role else -1
                        return (float(v),) if adversarial else tuple(float(i=={1:0,0:1,-1:2}[v]) for i in range(3))
                    acts=legal(b)
                    children=np.array([outcome(play(b,m),adversarial) for m in acts])
                    if player(b)==role:
                        p=np.array(policy(b,kind))
                        if deployment=="greedy":
                            return tuple(children[acts.index(int(p.argmax())-1)])
                        return tuple((children*np.array([p[m+1] for m in acts])[:,None]).sum(0))
                    return tuple(children.min(0)) if adversarial else tuple(children.mean(0))
                summary[f"role_{role}_{deployment}"]={"best_response_value":outcome(EMPTY,True)[0],"random_opponent_wdl":outcome(EMPTY,False)}
        out["policies"][kind]=summary
    atomic_json("results/reference_policies.json",out)
    np.savez_compressed(__import__('pathlib').Path(__file__).resolve().parents[2]/"results/reference_policies_raw.npz",boards=np.array(bs),**{k:np.array([policy(b,k) for b in bs]) for k in ("continuation","uniform_legal","minimax")})
    return out


def _permutations():
    out = []
    for reflect in (False, True):
        for rotation in range(4):
            perm = []
            for i in range(9):
                r, c = divmod(i, 3)
                if reflect:
                    c = 2-c
                for _ in range(rotation):
                    r, c = c, 2-r
                perm.append(3*r+c)
            out.append(tuple(perm))
    return tuple(out)


D4 = _permutations()


def transform(b, perm):
    out = [0]*9
    for i, v in enumerate(b):
        out[perm[i]] = v
    return tuple(out)


def canonical(b):
    return min(transform(b, g) for g in D4)


@lru_cache(None)
def boards():
    seen = set()
    def visit(b):
        if b in seen:
            return
        seen.add(b)
        for m in legal(b):
            visit(play(b, m))
    visit(EMPTY)
    return tuple(sorted(seen))


def partition(seed=271828):
    classes = sorted({canonical(b) for b in boards()})
    random.Random(seed).shuffle(classes)
    sizes = (int(.6*len(classes)), int(.2*len(classes)))
    return {b: 0 if i < sizes[0] else 1 if i < sum(sizes) else 2 for i, b in enumerate(classes)}


def independent_history_audit():
    """Separate traversal and terminal implementation; no board-engine moves."""
    seen, nonterminal, outcomes = set(), set(), Counter()
    prefixes = 0
    nt_prefixes = 0
    opening = [0]*9
    def walk(b, turn, history):
        nonlocal prefixes, nt_prefixes
        prefixes += 1
        seen.add(tuple(b))
        winner = 0
        grids = [b[i:i+3] for i in (0,3,6)]
        grids += [[b[i],b[i+3],b[i+6]] for i in range(3)]
        grids += [[b[0],b[4],b[8]],[b[2],b[4],b[6]]]
        for cells in grids:
            if cells[0] != 0 and len(set(cells)) == 1:
                winner = cells[0]
        if winner or 0 not in b:
            outcomes[winner or 3] += 1
            opening[history[0]] += 1
            return
        nt_prefixes += 1
        nonterminal.add(tuple(b))
        for m in range(9):
            if b[m] == 0:
                child = b.copy()
                child[m] = turn
                walk(child, 3-turn, history+(m,))
    walk([0]*9, 1, ())
    return seen, nonterminal, outcomes, prefixes, nt_prefixes, opening


def audit():
    from .util import atomic_json, now
    bs = boards()
    nts = [b for b in bs if not result(b)]
    seen, ntseen, outcomes, prefixes, ntprefixes, opening = independent_history_audit()
    assert set(bs) == seen and set(nts) == ntseen
    tied = unique = agree_tied = agree_unique = winning = suppressed = nonwinning_one = 0
    for b in nts:
        c = counts(b)
        maxima = [i for i, v in enumerate(c) if v == max(c)]
        is_tied = len(maxima) > 1
        tied += is_tied
        unique += not is_tied
        w = wins(b)
        winning += bool(w)
        suppressed += bool(w) and not set(w).intersection(maxima)
        nonwinning_one += sum(c[m] == 1 and m not in w for m in legal(b))
        for g in D4:
            cg = counts(transform(b, g))
            assert all(c[i] == cg[g[i]] for i in range(9))
            ok = g[maxima[0]] == cg.index(max(cg))
            agree_tied += bool(ok and is_tied)
            agree_unique += bool(ok and not is_tied)
    observed = dict(complete_games=continuations(EMPTY), x_wins=outcomes[1], o_wins=outcomes[2], draws=outcomes[3], boards=len(bs), nonterminal_boards=len(nts), terminal_boards=len(bs)-len(nts), prefixes=prefixes, nonterminal_prefixes=ntprefixes, board_orbits=len({canonical(b) for b in bs}), nonterminal_orbits=len({canonical(b) for b in nts}), tied_boards=tied, unique_boards=unique, symmetry_agreement=agree_tied+agree_unique, tied_agreement=agree_tied, unique_agreement=agree_unique, winning_boards=winning, no_winning_argmax_boards=suppressed, nonwinning_count_one_pairs=nonwinning_one, opening_counts=opening)
    expected = dict(complete_games=255168,x_wins=131184,o_wins=77904,draws=46080,boards=5478,nonterminal_boards=4520,terminal_boards=958,prefixes=549946,nonterminal_prefixes=294778,board_orbits=765,nonterminal_orbits=627,tied_boards=2734,unique_boards=1786,symmetry_agreement=24271,tied_agreement=9983,unique_agreement=14288,winning_boards=2358,no_winning_argmax_boards=1784,nonwinning_count_one_pairs=968,opening_counts=[27732,29592,27732,29592,25872,29592,27732,29592,27732])
    mismatches = {k: {"expected": expected[k], "actual": v} for k,v in observed.items() if v != expected[k]}
    record = {"created_at": now(), "observed": observed, "expected": expected, "mismatches": mismatches, "integer_equivariance": True, "oracle_EqTV": 0, "oracle_EqJSD": 0, "symmetry_denominator": 36160, "independent_checks": ["memoized board recursion", "exhaustive independent history traversal"], "passed": not mismatches}
    atomic_json("results/audit.json", record)
    if mismatches:
        raise AssertionError(mismatches)
    reference_audit()
    return record
