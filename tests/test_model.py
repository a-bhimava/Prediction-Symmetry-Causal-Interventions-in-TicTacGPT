import copy
import numpy as np
import pytest
import torch
from tictacgpt.model import TicTacGPT,optimizer,accumulated_update
from tictacgpt.runtime import numerical_agreement,seed_all
from tictacgpt.train import atomic_checkpoint,load_checkpoint,rng_state,restore_rng
from tictacgpt.util import config


@pytest.fixture
def model():
    torch.set_num_threads(1)
    seed_all(123)
    return TicTacGPT(config()["model"])


def batch():
    return torch.tensor([[0,1,2,5,0],[0,5,1,9,2],[0,9,5,0,0]]),torch.tensor([[1,2,5,3,-100],[5,1,9,2,6],[9,5,1,-100,-100]]),torch.tensor([4,5,3])


def test_shapes_causality_and_padding(model):
    x,y,l=batch()
    assert sum(p.numel() for p in model.parameters())==204301
    a=model(x,l)
    assert a.shape==(3,5,13)
    modified=x.clone();modified[:,3:]=8
    b=model(modified,l)
    torch.testing.assert_close(a[:,:3],b[:,:3],atol=0,rtol=0)
    x2=x.clone();x2[2,3:]=7
    torch.testing.assert_close(a[2,:3],model(x2,l)[2,:3],atol=0,rtol=0)
    torch.testing.assert_close(a[2,:3],model(x[2:3,:3])[0],atol=1e-6,rtol=1e-5)


def test_gradient_accumulation(model):
    x,y,l=batch()
    a=model;b=copy.deepcopy(model)
    oa,_=optimizer(a,config()["training"]);ob,_=optimizer(b,config()["training"])
    accumulated_update(a,oa,x,y,l,3)
    accumulated_update(b,ob,x,y,l,1)
    for p,q in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=1e-5,rtol=1e-4)
        torch.testing.assert_close(p,q,atol=1e-5,rtol=1e-4)


def test_identity_and_weight_intervention(model):
    x,y,l=batch()
    with torch.no_grad():
        a=model(x,l)
        identity=model(x,l,intervention=lambda z:z)
        torch.testing.assert_close(a,identity,atol=0,rtol=0)
        def hook(z):
            z=z.clone();z[:,:,[2,7]]*=.5;return z
        changed=model(x,l,intervention=hook)
        other=copy.deepcopy(model)
        other.linear_out.weight[:,[2,7]]*=.5
        torch.testing.assert_close(changed,other(x,l),atol=1e-5,rtol=1e-4)


def test_learning(model):
    x,y,l=batch();opt,_=optimizer(model,config()["training"])
    losses=[accumulated_update(model,opt,x,y,l,3) for _ in range(40)]
    assert losses[-1]<losses[0]*.5


def test_checkpoint_resume(model,tmp_path):
    x,y,l=batch();opt,_=optimizer(model,config()["training"])
    sampler=torch.Generator().manual_seed(44)
    accumulated_update(model,opt,x,y,l,2)
    file=tmp_path/"state.pt"
    atomic_checkpoint(file,{"model":model.state_dict(),"optimizer":opt.state_dict(),"rng":rng_state(),"sampler":sampler.get_state()})
    expected_ids=torch.randint(100,(20,),generator=sampler)
    expected_rand=torch.rand(8)
    accumulated_update(model,opt,x,y,l,2)
    other=TicTacGPT(config()["model"]);other_opt,_=optimizer(other,config()["training"])
    saved=load_checkpoint(file);other.load_state_dict(saved["model"]);other_opt.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"]);sampler.set_state(saved["sampler"])
    assert torch.equal(expected_ids,torch.randint(100,(20,),generator=sampler))
    assert torch.equal(expected_rand,torch.rand(8))
    accumulated_update(other,other_opt,x,y,l,2)
    for p,q in zip(model.parameters(),other.parameters()):
        torch.testing.assert_close(p,q,atol=0,rtol=0)


@pytest.mark.mps
def test_cpu_mps():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable in this process")
    result=numerical_agreement()
    assert result["passed"],result
