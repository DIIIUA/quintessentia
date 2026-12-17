"""CUDA implementation of the ordered shared centre (v6), width 4096.

One CTA owns a row. Singleton decode reads only committed regression
statistics. For prefill the same PyTorch prefix scan as the reference sits
between observation and action, preserving the precise causal boundary.
"""
import ctypes

import torch

from .mirror_equality_nvrtc import _load_module

_MODULES = {}
_SOURCE = r"""
constexpr int H = 4096;
constexpr int V = 4;

__device__ inline double ratio(double x, double y) {
    return x / (y > 0. ? y : 1.);
}

// Match the reduction tree of contiguous Torch float64 sums. Interleave
// independent statistics without reassociating a single sum. No fast math.
template<int K> struct Dots {
    double lane[K][V];
    __device__ void reduce(double (&out)[K]) {
        __shared__ double tmp[K][512];
        int t = threadIdx.x;
        #pragma unroll
        for (int k=0; k<K; ++k) {
            out[k] = lane[k][0];
            #pragma unroll
            for (int j=1; j<V; ++j) out[k] += lane[k][j];
            tmp[k][t] = out[k];
        }
        for (int span=blockDim.x/2; span>=32; span/=2) {
            __syncthreads();
            if (t < span) {
                #pragma unroll
                for (int k=0; k<K; ++k) {
                    out[k] += tmp[k][t+span];
                    tmp[k][t] = out[k];
                }
            }
        }
        if (t < 32) {
            #pragma unroll
            for (int span=16; span; span/=2) {
                #pragma unroll
                for (int k=0; k<K; ++k)
                    out[k] += __shfl_down_sync(0xffffffff, out[k], span);
            }
            if (!t) {
                #pragma unroll
                for (int k=0; k<K; ++k) tmp[k][0] = out[k];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k=0; k<K; ++k) out[k] = tmp[k][0];
        __syncthreads();
    }
};

extern "C" __global__ void shared_join(
    const float *a, const float *b, const float *d, const double *af, const double *bf,
    const float *fallback, const double *total, const double *power, const int *previous,
    const double *conditional, const double *root, signed char *trace, double *score,
    signed char *stage, float *forecast, float *contribution, double *force,
    double *scratch, const double *priors, int width, int stage_stride, int mode, int coupled,
    int conditioned, int retain) {
    const int r = blockIdx.x, t = threadIdx.x;
    a += r*H; b += r*H; d += r*H; fallback += r*H;
    forecast += r*H; contribution += r*H;
    double alpha, beta, energy, cov;
    bool valid;
    if (mode != 2) {
        Dots<3> dots = {};
        for (int i=V*t; i<H; i+=V*blockDim.x) {
            #pragma unroll
            for (int j=0; j<V; ++j) {
                double u=a[i+j], v=b[i+j];
                dots.lane[0][j] += u*u;
                dots.lane[1][j] += v*v;
                dots.lane[2][j] += u*v;
            }
        }
        double dot[3];
        dots.reduce(dot);
        double aa=dot[0], bb=dot[1], ab=dot[2];
        alpha=ratio(ab,aa); beta=ratio(ab,bb);
        valid=aa>0 && bb>0 && (coupled || ab!=0) && isfinite(aa+bb+fabs(ab));

        Dots<4> stat = {};
        for (int i=V*t; i<H; i+=V*blockDim.x) {
            #pragma unroll
            for (int j=0; j<V; ++j) {
                double u=a[i+j], v=b[i+j], x=d[i+j];
                double p=alpha*v, q=beta*u, e=beta*(u-beta*v);
                stat.lane[0][j] += (x-p)*e;
                stat.lane[1][j] += e*e;
                stat.lane[2][j] += (2*x-p)*p;
                stat.lane[3][j] += (2*x-q)*q;
            }
        }
        double vals[4];
        stat.reduce(vals);
        energy = vals[1];
        cov = vals[0];
        if (coupled && !(isfinite(cov) && isfinite(energy)
                         && isfinite(vals[2]) && isfinite(vals[3]))) cov=0.;
        if (!t) {
            bool ok=valid && isfinite(vals[0]) && isfinite(energy)
                          && isfinite(vals[2]) && isfinite(vals[3]);
            double *s=score+3*r*width;
            s[0]=ok ? vals[0] : 0.;
            s[1]=ok ? energy : 0.;
            s[2]=ok ? 1+(vals[3]>0)+2*(vals[2]>0) : 0;
            if (mode==1) {
                scratch[r*4]=alpha; scratch[r*4+1]=beta;
                scratch[r*4+2]=energy; scratch[r*4+3]=valid;
            }
        }
        if (mode==1) return;
    } else {
        alpha=scratch[r*4]; beta=scratch[r*4+1];
        energy=scratch[r*4+2]; valid=scratch[r*4+3]!=0;
        cov=score[3*r*width];
    }

    double prior;
    if (mode==2) prior=priors[r];
    else {
        int k=*previous;
        bool specific=k>0 && k<=4 && conditional[2*k-1]>0;
        prior=specific ? ratio(conditional[2*k-2],conditional[2*k-1]) : ratio(*total,*power);
        prior=prior>1 ? 1 : (prior< -1 ? -1 : prior);
    }
    bool known=valid && prior!=0;
    double f=fabs(prior);
    if (root) {
        // The score-only launch is complete before mode 2. For a
        // singleton we read only committed state, never scratch history.
        int k=0;
        if (conditioned) k=r ? (int)score[3*(r-1)*width+2] : *previous;
        double limit=root[k>=1 && k<=4 ? k : 0];
        bool agree=(limit>0)==(prior>0);
        if (!t) trace[r*width]=!known ? 0 : limit==0 ? 2 : agree ? 1 : -1;
        f=agree ? fmin(f,fabs(limit)) : 0.;
    }
    if (af[r]>0) f=fmin(f,af[r]);
    if (bf[r]>0) f=fmin(f,bf[r]);
    if (coupled) {
        double demand = (prior>0 ? cov : -cov) / (energy>0 ? energy : 1.);
        f = isfinite(demand) && demand>0 ? fmin(f,demand) : 0.;
    }
    bool take=known && f>0 && energy>0;
    if (take) {
        double w=copysign(f,prior);
        bool bad=false;
        for (int i=t; i<H; i+=blockDim.x) {
            double u=a[i], v=b[i];
            double c=w*(beta*(u-beta*v));
            float g=float(alpha*v+c), h=float(c);
            bad |= !isfinite(g) || !isfinite(h);
            forecast[i]=g; contribution[i]=h;
        }
        take=!__syncthreads_or(bad);
    }
    if (take && retain && root && bf[r]>0) {
        // Same held-out movement and rounded operands as shared_finish.
        // Preserve an eligible nearer action only if this join would
        // erase it with an ineligible one. Scores were already recorded.
        Dots<4> gains = {};
        for (int i=V*t; i<H; i+=V*blockDim.x) {
            #pragma unroll
            for (int j=0; j<V; ++j) {
                double x=d[i+j], n=b[i+j], c=forecast[i+j];
                double p=n-fallback[i+j], q=c-contribution[i+j];
                gains.lane[0][j] += (2*x-n)*n;
                gains.lane[1][j] += (2*x-p)*p;
                gains.lane[2][j] += (2*x-c)*c;
                gains.lane[3][j] += (2*x-q)*q;
            }
        }
        double g[4];
        gains.reduce(g);
        bool nearer=g[0]>0 && g[0]>g[1];
        bool combined=g[2]>0 && g[2]>g[3];
        take=!nearer || combined;
    }
    if (!take) {
        for (int i=t; i<H; i+=blockDim.x) {
            forecast[i]=b[i]; contribution[i]=fallback[i];
        }
    }
    if (!t) {
        force[r]=take ? f : bf[r];
        stage[r*stage_stride]=take;
    }
}

__device__ inline unsigned short bf16(float x) {
    unsigned int u=__float_as_uint(x);
    return isfinite(x) ? (u+0x7fff+((u>>16)&1))>>16 : 0x7fc0;
}

extern "C" __global__ void shared_finish(
    const float *d, const float *forecast, const float *contribution,
    const unsigned short *y, unsigned short *out, signed char *changed, int stride) {
    const int r=blockIdx.x, t=threadIdx.x;
    d+=r*H; forecast+=r*H; contribution+=r*H; y+=r*H; out+=r*H;
    Dots<4> dots = {};
    for (int i=V*t; i<H; i+=V*blockDim.x) {
        #pragma unroll
        for (int j=0; j<V; ++j) {
            double x=d[i+j], f=forecast[i+j], e=contribution[i+j], p=f-e;
            dots.lane[0][j] += x*x;
            dots.lane[1][j] += (2*x-f)*f;
            dots.lane[2][j] += x*e;
            dots.lane[3][j] += (2*x-p)*p;
        }
    }
    double v[4];
    dots.reduce(v);
    double w=ratio(v[1],2*v[0]-v[1]), proj=ratio(v[2],v[0]);
    bool take=v[0]>0 && w>0 && v[1]>v[3];
    if (take) {
        bool bad=false;
        for (int i=t; i<H; i+=blockDim.x) {
            float original=__uint_as_float(((unsigned)y[i])<<16);
            unsigned short z=bf16(original+float(w*(contribution[i]-proj*d[i])));
            out[i]=z;
            bad |= (z&0x7f80)==0x7f80;
        }
        take=!__syncthreads_or(bad);
    }
    bool diff=false;
    for (int i=t; i<H; i+=blockDim.x) {
        if (!take) out[i]=y[i];
        diff |= __uint_as_float(((unsigned)out[i])<<16)!=__uint_as_float(((unsigned)y[i])<<16);
    }
    int any=__syncthreads_or(diff);
    if (!t) changed[r*stride]=any;
}
"""


class Kernels:
    def __init__(self, device):
        self.driver, self.functions = _load_module(
            device, _MODULES, (b"shared_join", b"shared_finish"), _SOURCE)

    def launch(self, name, rows, tensors, dims):
        # Torch reduces each row with 512 lanes split over up to 16 rows.
        threads = 512 >> min(4, rows.bit_length() - 1)
        args = [ctypes.c_void_p(t.data_ptr() if t is not None else 0) for t in tensors]
        args.extend(map(ctypes.c_int, dims))
        ptr = (ctypes.c_void_p * len(args))(*(ctypes.addressof(x) for x in args))
        device = tensors[0].device
        with torch.cuda.device(device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
            rc = self.driver.cuLaunchKernel(self.functions[name], rows, 1, 1, threads, 1, 1,
                                            0, stream, ptr, None)
        if rc:
            raise RuntimeError(f"{name} launch failed, CUresult={rc}")

    def join(self, a, b, d, fit, root, trace, scores, stage, *, coupled=False, retain=False):
        rows = d.size(1)
        out = type(b)(torch.empty_like(d), d.new_empty(rows, dtype=torch.float64), torch.empty_like(d))
        scratch = scores.new_empty((rows, 4)) if rows > 1 else None
        common = (a.forecast, b.forecast, d, a.force, b.force, b.contribution,
                  fit.total, fit.energy, fit.previous, fit.conditional, root, trace, scores, stage,
                  out.forecast, out.contribution, out.force, scratch)
        strides = (scores.stride(0) // 3, stage.stride(0))
        flags = (int(coupled), int(root is not None and root.ndim == 1), int(retain))
        if flags[1] and (root.shape != (5,) or not root.is_contiguous()):
            raise ValueError("Expected five contiguous user references")
        self.launch(b"shared_join", rows, (*common, None), (*strides, int(rows > 1), *flags))
        if rows > 1:
            prior = fit.before(scores).contiguous()
            self.launch(b"shared_join", rows, (*common, prior), (*strides, 2, *flags))
        return out

    def finish(self, centre, d, y, stage):
        out = torch.empty_like(y)
        self.launch(b"shared_finish", d.size(1),
                    (d, centre.forecast, centre.contribution, y, out, stage), (stage.stride(0),))
        return out
