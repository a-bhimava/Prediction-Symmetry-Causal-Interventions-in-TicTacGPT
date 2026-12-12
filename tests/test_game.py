import pytest
from tictacgpt import game


def test_audit(monkeypatch):
    # Verification must not overwrite frozen stage artifacts when final tests run.
    import tictacgpt.util
    monkeypatch.setattr(tictacgpt.util,"atomic_json",lambda *args,**kwargs:None)
    monkeypatch.setattr(game,"reference_audit",lambda:None)
    assert game.audit()["passed"]


def test_terminal_and_history_validation():
    b=game.board([0,3,1,4,2])
    assert game.result(b)==1 and not game.legal(b)
    with pytest.raises(ValueError):game.play(b,8)
    with pytest.raises(ValueError):game.board([0,0])
    assert game.result(game.board([0,1,2,4,3,5,7,6,8]))==3


def test_minimax_ties_and_d4():
    assert game.value_x(game.EMPTY)==0
    assert game.optimal(game.EMPTY)==tuple(range(9))
    assert len(set(game.D4))==8
    for p in game.D4:
        assert sorted(p)==list(range(9))
        for q in game.D4:
            assert tuple(p[q[i]] for i in range(9)) in game.D4
    for b in game.boards():
        if not game.result(b):
            for p in game.D4:
                assert set(game.optimal(game.transform(b,p)))=={p[m] for m in game.optimal(b)}


def test_partition_classes():
    split=game.partition()
    assert [sum(v==i for v in split.values()) for i in range(3)]==[459,153,153]
    for b in game.boards():
        assert len({split[game.canonical(game.transform(b,g))] for g in game.D4})==1
