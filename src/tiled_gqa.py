"""Blockwise softmax for masked batch-one BF16 GQA in the dense CUDA graph.
All visible positions are used. No reuse of old probabilities or sparsification.
The separate block denominator is carried into the second pass.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q,K,V,Mask,O,L,
             qh:tl.constexpr,qt:tl.constexpr,kh:tl.constexpr,kt:tl.constexpr,
             vh:tl.constexpr,vt:tl.constexpr,mt:tl.constexpr,
             N:tl.constexpr,T:tl.constexpr,S:tl.constexpr,
             B:tl.constexpr,STEPS:tl.constexpr):
    # All four queries sharing a KV head use each resident key/value tile.
    h=tl.program_id(0)
    b=tl.program_id(1)
    r=tl.arange(0,16)
    group=r//T
    time=r%T
    d=tl.arange(0,256)
    q=tl.load(Q+(h*4+group[:,None])*qh+time[:,None]*qt+d[None,:],mask=group[:,None]<4,other=0.)
    maximum=tl.full([16],-float("inf"),tl.float32)
    total=tl.zeros([16],tl.float32)
    acc=tl.zeros([16,256],tl.float32)
    for ii in range(STEPS):
        j=(b*STEPS+ii)*B+tl.arange(0,B)
        k=tl.load(K+h*kh+j[None,:]*kt+d[:,None],mask=j[None,:]<N,other=0.)
        v=tl.load(V+h*vh+j[:,None]*vt+d[None,:],mask=j[:,None]<N,other=0.)
        mask=tl.load(Mask+time[:,None]*mt+j[None,:],mask=j[None,:]<N,other=-float("inf")).to(tl.float32)
        score=tl.dot(q,k)*0.0625+mask
        high=tl.maximum(maximum,tl.max(score,1))
        safe=tl.where(high == -float("inf"),0.,high)
        p=tl.exp(score-safe[:,None])
        a=tl.exp(maximum-safe)
        total=total*a+tl.sum(p,1)
        # Retain the rounding residual of the probability in a second dot.
        # Both parts use the same scale and denominator. No position is pruned.
        hi=p.to(tl.bfloat16)
        lo=(p-hi.to(tl.float32)).to(tl.bfloat16)
        acc=tl.dot(hi,v,acc*a[:,None])
        acc=tl.dot(lo,v,acc)
        maximum=high
    i=(h*4*T+r)*S+b
    tl.store(O+i[:,None]*256+d[None,:],acc,mask=group[:,None]<4)
    tl.store(L+i*2,maximum,mask=group<4)
    tl.store(L+i*2+1,total,mask=group<4)


@triton.jit
def _merge(O,L,Y,S:tl.constexpr,SP:tl.constexpr):
    r=tl.program_id(0)
    d=tl.program_id(1)*32+tl.arange(0,32)
    s=tl.arange(0,SP)
    i=r*S+s
    top=tl.load(L+i*2,mask=s<S,other=-float("inf"))
    accum=tl.load(L+i*2+1,mask=s<S,other=0.)
    hi=tl.max(top,0)
    peak=tl.where(hi == -float("inf"),0.,hi)
    w=tl.exp(top-peak)
    z=tl.sum(accum*w,0)
    part=tl.load(O+i[:,None]*256+d[None,:],mask=s[:,None]<S,other=0.)
    val=tl.sum(part*w[:,None],0)
    tl.store(Y+r*256+d,tl.where(z>0,val/z,0.))


def online(q,k,v,mask):
    if not q.is_cuda or q.ndim != 4 or k.ndim != 4 or not 1 <= k.size(2) <= 32768:
        raise ValueError("Static tiled GQA requires nonempty rank-4 CUDA input within the graph window")
    _,_,t,d=q.shape
    n=k.size(2)
    assert q.shape==(1,16,t,256) and t in (1,2,3,4) and k.shape==v.shape==(1,4,n,256)
    assert q.dtype==k.dtype==v.dtype==torch.bfloat16 and mask.shape==(1,1,t,n)
    assert all(x.stride(-1)==1 and x.device==q.device for x in (q,k,v,mask))
    assert mask.dtype in (torch.bfloat16,torch.float16,torch.float32)
    b=32
    steps=8
    s=triton.cdiv(n,b*steps)
    o=torch.empty(16*t,s,d,dtype=torch.float32,device=q.device)
    l=torch.empty(16*t,s,2,dtype=torch.float32,device=q.device)
    result=torch.empty_like(q,memory_format=torch.contiguous_format)
    with torch.cuda.device(q.device):
        _partial[(4,s)](q,k,v,mask,o,l,q.stride(1),q.stride(2),k.stride(1),k.stride(2),
                        v.stride(1),v.stride(2),mask.stride(2),n,t,s,b,steps,num_warps=4,num_stages=2)
        _merge[(16*t,8)](o,l,result,s,triton.next_power_of_2(s),num_warps=4)
    return result
