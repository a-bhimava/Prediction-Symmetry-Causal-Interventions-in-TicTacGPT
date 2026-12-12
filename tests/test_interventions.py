import numpy as np
import torch
from tictacgpt.model import TicTacGPT
from tictacgpt.causal import altered_logits,random_groups,output_edit,ranking
from tictacgpt.util import config
from tictacgpt import game


def test_exact_cached_suffix():
    torch.set_num_threads(1);torch.manual_seed(31)
    m=TicTacGPT(config()["model"])
    x=torch.tensor([[0,1,4,2,5],[0,3,4,2,5]])
    length=torch.tensor([5,5])
    with torch.no_grad():
        logits,c=m(x,length,cache=True)
        z=c["z"][:,-1]
        h2=c["h1"][:,-1]+m.linear_out(z)
        a={"z":z.numpy(),"h2":h2.numpy(),"logits":logits[:,-1].numpy()}
        np.testing.assert_allclose(altered_logits(m,a,[0,1],[3,4],scale=1),a["logits"],atol=1e-6,rtol=1e-5)
        def patch(v):
            v=v.clone();v[0,-1,[3,4]]=v[1,-1,[3,4]];return v
        direct=m(x,length,intervention=patch)[0,-1].numpy()
        cached=altered_logits(m,a,[0],[3,4],donors=[1])[0]
        np.testing.assert_allclose(direct,cached,atol=1e-6,rtol=1e-5)


def test_random_controls_and_output_identity():
    m=TicTacGPT(config()["model"])
    groups=random_groups(m,[1,4,9,10],20,314159)
    assert groups==random_groups(m,[1,4,9,10],20,314159)
    assert all(len(set(g))==4 and not set(g)&{1,4,9,10} for g in groups)
    a=np.random.default_rng(1).normal(size=(30,13)).astype(np.float32)
    np.testing.assert_array_equal(output_edit(a,1),a)


def test_reference_policy_ties():
    assert game.policy(game.EMPTY,"uniform_legal")==game.policy(game.EMPTY,"minimax")
    for b in game.boards():
        for kind in ("continuation","uniform_legal","minimax"):
            assert abs(sum(game.policy(b,kind))-1)<1e-12
