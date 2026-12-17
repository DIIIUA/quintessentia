"""Develop: transport a verified innovation through the residual stream, before logits.

One row is one token. All three updates live in the same residual coordinates.
With a verified prefix, signed comparisons can travel between tokens.
No hidden vectors are carried between rows or borrowed from another branch.
The choice of predictor and loss comparison is an experimental interpretation.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _inner_move(Old, Last, X, Y, Delta, Result, N: tl.constexpr, B: tl.constexpr):
        j = tl.arange(0, B)
        off = tl.program_id(0) * N + j
        mask = j < N
        old = tl.load(Old+off, mask, 0.).to(tl.float32)
        last = tl.load(Last+off, mask, 0.).to(tl.float32)
        x = tl.load(X+off, mask, 0.).to(tl.float32)
        y = tl.load(Y+off, mask, 0.).to(tl.float32)
        d = y-x
        denom = tl.sum(old*old, 0)
        p = last * (tl.sum(old*last, 0)/tl.where(denom>0.,denom,1.))
        e = p-d
        base = tl.sum(d*d, 0)
        loss = tl.sum(e*e, 0)
        gain = (base-loss)/tl.where(base+loss>0.,base+loss,1.)
        residual = p-d*(tl.sum(d*p,0)/tl.where(base>0.,base,1.))
        candidate = (y+gain*residual).to(Result.dtype.element_ty)
        ok = tl.min((tl.abs(candidate.to(tl.float32)) < float("inf")).to(tl.int32),0)
        tl.store(Result+off,tl.where((gain>0.) & (ok!=0),candidate,y),mask)
        tl.store(Delta+off,d,mask)


def forward_step(old, last, x, y):
    if (triton is not None and y.is_cuda and y.numel() and y.shape[-1] <= 8192
            and x.dtype == y.dtype and y.dtype in (torch.float32,torch.float16,torch.bfloat16)
            and all(t.is_contiguous() for t in (x,y,last,old))):
        n = y.shape[-1]
        delta = torch.empty_like(y,dtype=torch.float32)
        out = torch.empty_like(y)
        _inner_move[(y.numel()//n,)](old,last,x,y,delta,out,n,triton.next_power_of_2(n))
        return delta, out
    delta = y.float() - x.float()
    return delta, advance(old,last,delta,y)


def advance(old, last, movement, native):
    """Forecast from two completed blocks, then retain only new transverse support.

    A predictor only earns support by beating no movement on THIS next block.
    The current movement is retained in full. Never use the correction as
    evidence for its own forecast. Zero, invalid or conflicting evidence abstains.
    """
    dot = lambda a, b: (a*b).sum(-1, keepdim=True)
    def ratio(a, b):
        return a / torch.where(b > 0, b, 1.)
    forecast = last * ratio(dot(old, last), dot(old, old))
    error = forecast - movement
    baseline = dot(movement, movement)
    loss = dot(error, error)
    gain = ratio(baseline-loss, baseline+loss).clamp_min(0)
    seam = forecast - movement * ratio(dot(movement, forecast), baseline)
    candidate = (native.float() + gain * seam).to(native.dtype)
    valid = (gain > 0) & torch.isfinite(candidate).all(-1,keepdim=True)
    return torch.where(valid, candidate, native)


def decoder_blocks(model):
    for base,path in (("model","layers"),("transformer","h"),("gpt_neox","layers"),("transformer","blocks")):
        layers = getattr(getattr(model,base,None),path,None)
        if layers is not None:
            return list(layers)
    return []


class DevelopState:
    """Request-scoped hooks. Only the verifier can advance the shared history."""
    def __init__(self, model):
        self.layers = decoder_blocks(model)
        if len(self.layers)<3 or len(set(map(id,self.layers))) != len(self.layers):
            raise ValueError("Develop requires three or more distinct residual blocks. Use original for this model.")
        self.handles=[]
        self.scope_engine = None
        self.readings=[]
        self.seen=False
        self.history = None
        self._clear()

    def enable_history(self, capacity, device, *, prefix=None, park=False,
                       strategy_start=0, replay_from=None, bounded_transfer=False,
                       rooted=False, user_span=None, shared=False, coupled=False, linked=False, scoped=False):
        from .develop_history import DevelopHistory
        self.history = DevelopHistory(len(self.layers)-2, capacity, device, prefix=prefix, park=park,
                                      strategy_start=strategy_start, replay_from=replay_from,
                                      bounded_transfer=bounded_transfer, rooted=rooted,
                                      user_span=user_span, shared=shared, coupled=coupled, linked=linked,
                                      scoped=scoped)

    def _clear(self):
        self.old = self.last = None
        self.next = 0

    def bind_scope(self, engine, scope):
        if scope is not None:
            self.history.scope = scope
            self.scope_engine = engine
            engine._develop_source_history = self.history

    def install(self):
        try:
            if self.history is not None and self.history.linked:
                from .source_attention import attach
                attach(self.layers, self.history, self.handles, self.scope_engine)
            for index,layer in enumerate(self.layers):
                self.handles.append(layer.register_forward_hook(self._hook(index),with_kwargs=True))
        except BaseException:
            self.close()
            raise

    def _hook(self, index):
        def apply(module,args,kwargs,output):
            if index == 0:
                self._clear()
            if index != self.next:
                raise RuntimeError("Develop requires consecutive decoder blocks")
            x = args[0] if args else kwargs.get("hidden_states")
            y = output[0] if isinstance(output,tuple) else output
            if (not isinstance(x, torch.Tensor) or not isinstance(y,torch.Tensor)
                    or x.ndim < 2 or x.shape != y.shape or x.device != y.device):
                raise ValueError("Develop requires matching hidden state coordinates")
            result = y
            history = getattr(self.history, "reading", None) or self.history
            if index == 0 and history is not None:
                history.begin(y)
            if index < 2:
                delta = y.float() - x.float()
            else:
                if any(t.device != y.device or t.shape != y.shape for t in (self.old,self.last)):
                    raise ValueError("Develop cannot transport across a change of residual space")
                if history is None:
                    delta, result = forward_step(self.old, self.last, x, y)
                else:
                    delta, result = history.step(index-2, self.old, self.last, x, y)
                if result is not y and not self.seen and not (y.is_cuda and torch.cuda.is_current_stream_capturing()):
                    # First eager forward only. Scalar counters never feed back into inference.
                    count = (result != y).any(-1).sum()
                    self.readings.append((index,count.detach(),y.numel()//y.shape[-1]))
            self.old,self.last=self.last,delta
            self.next+=1
            if self.next == len(self.layers):
                self.seen=True
                self._clear()
            return (result, *output[1:]) if isinstance(output,tuple) else result
        return apply

    def stats(self, steps):
        if not self.seen:
            raise RuntimeError("Develop did not execute the decoder blocks")
        by_layer={str(i):int(n.item()) for i,n,_ in self.readings}
        return dict(mode="develop", path="residual_stream_v1", steps=steps,
                    blocks=len(self.layers), first_forward_changed_rows=by_layer,
                    first_forward_rows=sum(rows for _,_,rows in self.readings),
                    **({"history": self.history.stats()} if self.history is not None else {}),
                    sampler_override=False)

    def close(self):
        view = getattr(self.history, "conditional", None)
        if view is not None:
            view.release("disposed")
        if self.scope_engine is not None:
            if getattr(self.scope_engine, "_develop_source_history", None) is self.history:
                self.scope_engine._develop_source_history = None
            self.scope_engine = None
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._clear()
        self.readings.clear()
        self.layers.clear()
        self.history = None
