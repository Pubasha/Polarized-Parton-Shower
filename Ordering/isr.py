"""Hard-conditioned positive fixed-helicity backward ISR with explicit sisters.

Start from the supplied hard (pid,h,x,Q). One transition law generates both
the waiting scale and parent mark. Full path likelihoods include all survival
intervals. An exact endpoint identity is not assumed for interpolated PDFs.
Beam light-cone kinematics propagates each ancestor without amplifying its
inherited transverse momentum by the inverse longitudinal fraction.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import OrderedDict,deque
import math
import numpy as np
from continuous_backward_rates import (BackwardRateLaw, retained_law_array_bytes,
    ContinuousBackwardRateLaw, CONTINUOUS_PATH_LAW, CONTINUOUS_MARK_MEASURE)
from kernels import sister_pid,sample_sister_helicity
from shower_kinematics import beam_lightcone_isr_split,four_vector


@dataclass(frozen=True)
class ISRVertex:
    beam: int
    q: float
    parent_pid: int
    parent_h: int
    parent_x: float
    child_pid: int
    child_h: int
    child_x: float
    sister_pid: int
    sister_h: int
    sister_x: float
    z: float
    theta: float
    phi: float
    parent_p: tuple[float,float,float,float]
    child_p: tuple[float,float,float,float]
    sister_p: tuple[float,float,float,float]
    q_perp: float
    beam_transverse_residual: float
    large_lightcone_residual: float
    small_lightcone_deficit: float


class BackwardISR:
    def __init__(self,pdf,*,eps=1e-5,nz=96,beam_energy=100.,seed=20260904,
                 exact_speedups=True,proposal_cache_bytes=32*1024**2):
        self.pdf=pdf;self.eps=float(eps);self.nz=int(nz);self.beam_energy=float(beam_energy)
        if self.beam_energy<=0 or not 0<eps<.5 or nz<8:
            raise ValueError('invalid beam energy, resolution or quadrature')
        self.rng=np.random.default_rng(seed)
        self.nodes,self.weights=np.polynomial.legendre.leggauss(self.nz)
        self.exact_speedups=bool(exact_speedups)
        self.proposal_cache_bytes=max(0,int(proposal_cache_bytes))
        self._proposal_laws=OrderedDict();self._proposal_bytes=0
        self._proposal_histories=deque(maxlen=2)
        self._proposal_signature=None

    def rate_law(self,pid,h,x,*,shared=None):
        return BackwardRateLaw(self.pdf,pid,h,x,self.eps,self.nodes,self.weights,
                               shared=shared if self.exact_speedups else None)

    def _clear_proposal_laws(self):
        self._proposal_laws.clear();self._proposal_bytes=0
        self._proposal_histories.clear();self._proposal_signature=None

    def _remember_proposal_law(self,law):
        if not self.exact_speedups or not self.proposal_cache_bytes:return
        size=retained_law_array_bytes(law)
        if size>self.proposal_cache_bytes:return
        key=(law.pid,law.h,law.x)
        previous=self._proposal_laws.pop(key,None)
        if previous is not None:self._proposal_bytes-=previous[1]
        while self._proposal_laws and self._proposal_bytes+size>self.proposal_cache_bytes:
            _,(_,old_size)=self._proposal_laws.popitem(last=False)
            self._proposal_bytes-=old_size
        self._proposal_laws[key]=(law,size);self._proposal_bytes+=size

    def proposal_law_cache(self,histories):
        """Borrow only laws tied to the actual latest generated history objects.

        The PDF table must remain immutable during generation and weighting.
        A hard byte cap bounds retained arrays even for a runaway history.
        """
        if not self.exact_speedups:return {}
        if (len(histories)!=len(self._proposal_histories) or
                any(a is not b for a,b in zip(histories,self._proposal_histories)) or
                self._proposal_signature!=(id(self.pdf),self.eps,self.nz)):
            return {}
        return {key:law for key,(law,_) in self._proposal_laws.items()}

    def release_proposal_laws(self,histories):
        if any(a is b for a in histories for b in self._proposal_histories):
            self._clear_proposal_laws()

    def shower_leg(self,pid:int,h:int,x:float,qhard:float,*,beam:int,H:int,qcut=None):
        if beam not in (1,2) or H not in (-1,1) or h not in (-1,1):
            raise ValueError('invalid beam or helicity')
        if qcut is None:qcut=self.pdf.q0
        now=float(self.pdf.tau(qhard));target=float(self.pdf.tau(qcut))
        if target<0 or now<target or not self.pdf.edges[0]<=x<1:
            raise ValueError('invalid ISR scale or x range')
        hard_pid,hard_h,hard_x=pid,h,x
        # A conventional event starts with beam 1. Keep at most its two legs.
        if beam==1 or len(self._proposal_histories)==2:self._clear_proposal_laws()
        child_p=four_vector(x*self.beam_energy,(0.,0.,1. if beam==1 else -1.))
        hard_p=child_p;vertices=[];log_likelihood=0.
        while now>target+1e-14:
            law=self.rate_law(pid,h,x)
            self._remember_proposal_law(law)
            if law.value(now,H)[0]<=0:raise RuntimeError('hard/current state has zero density')
            split=law.draw_time(self.rng,target,now,H);lower=target if split is None else split
            # log[S_to/S_from] = integral(R_from - R_to), including the last
            # no-emission interval. This is part of the full path density.
            log_likelihood+=law.integral(lower,now,H)-law.integral(lower,now,-H)
            if split is None:break
            parent,hp,z,log_mark_ratio=law.draw_mark(self.rng,split,H)
            log_likelihood+=log_mark_ratio
            xp=x/z;sis=sister_pid(pid,parent)
            hs=sample_sister_helicity(self.rng,pid,h,parent,hp,z)
            xs=(1-z)*xp;q=float(self.pdf.q_from_tau(split));phi=float(self.rng.uniform(-np.pi,np.pi))
            parent_p,sister_p,kin=beam_lightcone_isr_split(child_p,z,q,phi,beam=beam)
            vertices.append(ISRVertex(beam,q,parent,hp,xp,pid,h,x,sis,hs,xs,z,
                kin['theta'],phi,tuple(parent_p),tuple(child_p),tuple(sister_p),
                kin['q_perp'],kin['transverse_residual'],kin['large_lightcone_residual'],
                kin['small_lightcone_deficit']))
            if abs(xp-x-xs)>2e-12 or xp>1+1e-12 or min(x,xs)<=0:
                raise RuntimeError('invalid ISR longitudinal fractions')
            pid,h,x=parent,hp,xp;child_p=parent_p;now=split
            if len(vertices)>1000:raise RuntimeError('runaway ISR history')
        history=dict(beam=beam,proton_helicity=H,hard_pid=hard_pid,
            hard_helicity=hard_h,hard_x=hard_x,hard_p=hard_p,
            ancestor_pid=pid,ancestor_helicity=h,ancestor_x=x,ancestor_p=child_p,
            qhard=float(qhard),qcut=float(qcut),vertices=[asdict(v) for v in vertices],
            log_opposite_proton_likelihood=float(log_likelihood),
            path_law='positive-quadrature-full-hazard-v1',nz=self.nz,eps=self.eps)
        self._proposal_histories.append(history)
        self._proposal_signature=(id(self.pdf),self.eps,self.nz)
        return history

    def proton_helicity_log_likelihood_ratio(self,history,H_from,H_to):
        """Exact likelihood ratio of the implemented quadrature process."""
        if H_from not in (-1,1) or H_to not in (-1,1):raise ValueError('invalid helicity')
        if history.get('path_law')!='positive-quadrature-full-hazard-v1':
            raise ValueError('history lacks a compatible full path likelihood')
        if H_from==H_to:return 0.
        sign=1 if H_from==history['proton_helicity'] else -1
        return sign*history['log_opposite_proton_likelihood']

    def proton_helicity_likelihood_ratio(self,history,H_from,H_to):
        value=self.proton_helicity_log_likelihood_ratio(history,H_from,H_to)
        if value>math.log(np.finfo(float).max):
            raise OverflowError('use the log likelihood for a very large path ratio')
        return math.exp(value)


class ContinuousBackwardISR(BackwardISR):
    """Opt-in controller for the positive continuous-mark ISR model."""
    def rate_law(self,pid,h,x,*,shared=None):
        return ContinuousBackwardRateLaw(self.pdf,pid,h,x,self.eps,self.nz,
            shared=shared if self.exact_speedups else None)

    def shower_leg(self,*args,**kwargs):
        history=super().shower_leg(*args,**kwargs)
        # Mutate the same dictionary retained by the event-local cache.
        history['path_law']=CONTINUOUS_PATH_LAW
        history['mark_measure']=CONTINUOUS_MARK_MEASURE
        history['mark_cells']=self.nz
        history['mark_nodes']=self.nz+1
        return history

    def proton_helicity_log_likelihood_ratio(self,history,H_from,H_to):
        if H_from not in (-1,1) or H_to not in (-1,1):raise ValueError("invalid helicity")
        if (history.get('path_law')!=CONTINUOUS_PATH_LAW or
                history.get('mark_measure')!=CONTINUOUS_MARK_MEASURE):
            raise ValueError("history lacks a compatible continuous full path likelihood")
        if H_from==H_to:return 0.
        sign=1 if H_from==history['proton_helicity'] else -1
        return sign*history['log_opposite_proton_likelihood']
