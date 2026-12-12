import numpy as np
import pytest
from tictacgpt import game
from tictacgpt.data import build,training_arrays,lookup
from tictacgpt.evaluate import metrics,game_tree,transformed_keys,weighted
from tictacgpt.causal import matched_pairs
from tictacgpt.util import lock


@pytest.fixture(scope="module")
def domain():return build()


def test_dataset(domain):
    x,y,l=training_arrays(domain)
    assert len(x)==255168
    assert np.all(y[np.arange(len(y)),l-1]>=10)
    assert np.all(y[np.arange(10)[None,:]>=l[:,None]]==-100)
    assert len(np.unique(domain["keys"]))==549946
    for i in [0,100,10000,500000]:
        h=domain["tokens"][i,1:domain["lengths"][i]]-1
        assert game.board(h)==tuple(domain["boards"][domain["board_ids"][i]])


def test_oracle_metrics(domain):
    target=domain["targets"][domain["board_ids"]]
    with np.errstate(divide="ignore"):
        logits=np.log(target)
    ids=np.flatnonzero(domain["lengths"]<=3)
    summary,_=metrics(domain,logits,ids)
    assert abs(summary["nonterminal"]["kl"]["board_balanced"])<1e-14
    assert summary["nonterminal"]["eqtv"]["board_balanced"]<1e-14
    assert summary["nonterminal"]["continuation_top1"]["board_balanced"]==1
    assert weighted(np.array([1,1,0]),np.array([0,0,1]))["board_balanced"]==.5


def test_history_symmetries(domain):
    ids=np.arange(0,len(domain["keys"]),997)
    for g in game.D4:
        gi=lookup(domain,transformed_keys(domain,ids,g))
        for i,j in zip(ids,gi):
            assert tuple(domain["boards"][domain["board_ids"][j]])==game.transform(tuple(domain["boards"][domain["board_ids"][i]]),g)


def test_best_response(domain):
    # Deterministically select any optimal legal action, terminal predictions irrelevant.
    policy=domain["optimal"][domain["board_ids"]].argmax(-1)
    out=game_tree(domain,policy=policy)
    assert out["1"]["from_start_best_response_value"]==0
    assert out["2"]["from_start_best_response_value"]==0
    assert out["1"]["from_start_random_opponent_wdl"][2]==0
    broken=game_tree(domain,policy=np.zeros(len(policy),dtype=int))
    assert broken["1"]["from_start_best_response_value"]==-1
    assert broken["2"]["from_start_best_response_value"]==-1


def test_pairs_do_not_cross_partitions(domain):
    pairs,meta=matched_pairs(domain,0,max_histories=1)
    assert len(pairs)>0
    for row in pairs:
        ids=row[:3];bids=domain["board_ids"][ids]
        assert np.all(domain["partition"][bids]==0)
        assert len(set(domain["ply"][bids]))==1
        assert not domain["wins"][bids[1]].any()
        assert np.all(domain["legal"][bids[1]][domain["wins"][bids[0]]])


def test_exclusive_lock(tmp_path):
    with lock(tmp_path/"run.lock"):
        with pytest.raises(RuntimeError):
            with lock(tmp_path/"run.lock"):pass
