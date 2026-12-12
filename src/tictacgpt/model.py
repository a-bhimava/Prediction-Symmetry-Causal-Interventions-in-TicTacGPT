from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class TicTacGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        assert (cfg["n_layers"],cfg["d_model"],cfg["n_heads"],cfg["d_head"],cfg["d_mlp"],cfg["d_vocab"],cfg["n_ctx"],cfg["dropout"]) == (1,128,2,64,512,13,11,0)
        d,m,v = cfg["d_model"],cfg["d_mlp"],cfg["d_vocab"]
        self.token = nn.Embedding(v,d)
        self.position = nn.Embedding(cfg["n_ctx"],d)
        self.ln1 = nn.LayerNorm(d,eps=cfg["ln_eps"])
        self.qkv = nn.Linear(d,3*d)
        self.attn_out = nn.Linear(d,d)
        self.ln2 = nn.LayerNorm(d,eps=cfg["ln_eps"])
        self.linear_in = nn.Linear(d,m)
        self.internal_ln = nn.LayerNorm(m,eps=cfg["ln_eps"])
        self.linear_out = nn.Linear(m,d)
        self.final_ln = nn.LayerNorm(d,eps=cfg["ln_eps"])
        self.unembed = nn.Linear(d,v)
        self.apply(self._initialize)
        assert sum(p.numel() for p in self.parameters()) == 204301

    def _initialize(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=self.cfg["init_std"])
            if getattr(m,"bias",None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m,nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, tokens, lengths=None, *, cache=False, intervention=None):
        b,t = tokens.shape
        if t > self.cfg["n_ctx"]:
            raise ValueError("Context length exceeded")
        if lengths is None:
            lengths = torch.full((b,),t,device=tokens.device,dtype=torch.long)
        pos = torch.arange(t,device=tokens.device)
        h0 = self.token(tokens)+self.position(pos)
        q,k,v = self.qkv(self.ln1(h0)).chunk(3,dim=-1)
        def heads(x):
            return x.reshape(b,t,2,64).transpose(1,2)
        q,k,v = map(heads,(q,k,v))
        scores = (q@k.transpose(-1,-2))/math.sqrt(64)
        mask = (pos[None,:] > pos[:,None])[None,None,:,:] | (pos[None,:] >= lengths[:,None])[:,None,None,:]
        scores = scores.masked_fill(mask,float("-inf"))
        attn = scores.softmax(-1)
        h1 = h0+self.attn_out((attn@v).transpose(1,2).reshape(b,t,128))
        a = self.linear_in(self.ln2(h1))
        solu = a*a.softmax(-1)
        z = self.internal_ln(solu)
        if intervention is not None:
            z = intervention(z)
        logits = self.suffix(h1,z)
        return (logits,{"h1":h1,"a":a,"solu":solu,"z":z,"attention":attn}) if cache else logits

    def suffix(self,h1,z):
        return self.unembed(self.final_ln(h1+self.linear_out(z)))


def optimizer(model,cfg):
    decay,no_decay = [],[]
    names = {"decay":[],"no_decay":[]}
    for name,p in model.named_parameters():
        exclude = name.endswith("bias") or name.startswith(("token.","position."))
        (no_decay if exclude else decay).append(p)
        names["no_decay" if exclude else "decay"].append(name)
    opt = torch.optim.AdamW([{"params":decay,"weight_decay":cfg["weight_decay"]},{"params":no_decay,"weight_decay":0.}],lr=cfg["lr"],betas=tuple(cfg["betas"]),eps=cfg["eps"],foreach=False)
    return opt,names


def accumulated_update(model,opt,x,y,lengths,microbatch):
    opt.zero_grad(set_to_none=True)
    total = (y != -100).sum()
    loss_value = torch.zeros((),device=x.device)
    for start in range(0,len(x),microbatch):
        sl = slice(start,start+microbatch)
        logits = model(x[sl],lengths[sl])
        loss = F.cross_entropy(logits.reshape(-1,13),y[sl].reshape(-1),ignore_index=-100,reduction="sum")/total
        loss.backward()
        loss_value += loss.detach()
    if not torch.isfinite(loss_value):
        raise FloatingPointError("Nonfinite loss")
    finite = torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
    if not bool(finite):
        raise FloatingPointError("Nonfinite gradient")
    opt.step()
    return float(loss_value.detach().cpu())
