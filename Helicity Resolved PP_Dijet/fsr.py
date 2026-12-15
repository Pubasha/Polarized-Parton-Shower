"""Positive unit-weight fixed-helicity collinear final-state shower."""
from __future__ import annotations

from dataclasses import dataclass,asdict
import numpy as np

from kernels import GLUON,exclusive_rates,joint_relative_weights
from shower_kinematics import angle_from_ordering_scale,four_vector,paper_fsr_split


@dataclass(frozen=True)
class FSRParticle:
    id: int
    mother: int|None
    pid: int
    helicity: int
    energy: float
    q_birth: float
    q_split: float|None
    daughters: tuple[int,...]
    four_vector: tuple[float,float,float,float]
    split_z: float|None
    split_theta: float|None
    split_phi: float|None


def _draw_pair(rng,parent,hp,child,z):
    weights=joint_relative_weights(child,parent,z)
    index=int(rng.choice(4,p=weights/np.sum(weights)))
    hc=(1 if index<2 else -1)*hp
    hs=(1 if index%2==0 else -1)*hp
    return hc,hs


class FinalStateShower:
    def __init__(self,pdf,*,zmin=1e-3,nf=None,seed=20260905):
        self.pdf=pdf;self.zmin=float(zmin);self.nf=None if nf is None else int(nf)
        self.rng=np.random.default_rng(seed)
        self.rq,self.rgg,self.rqq1=exclusive_rates(zmin,1)

    def _active_nf(self,t,tau_origin=0.):
        if self.nf is not None:return self.nf
        q=float(self.pdf.q_from_tau(tau_origin+t))
        return int(self.pdf.active_flavour_count(q)) if hasattr(self.pdf,'active_flavour_count') else 3

    def _rate(self,pid,t,tau_origin=0.):
        nf=self._active_nf(t,tau_origin)
        if pid!=GLUON:return self.rq if abs(pid)<=nf else 0.
        return self.rgg+nf*self.rqq1

    def _draw_split_time(self,pid,t,tau_origin=0.):
        target=self.rng.exponential(1.);high=float(t)
        breaks=[0.,high]
        if hasattr(self.pdf,'threshold_times'):
            breaks.extend(value-tau_origin for value in self.pdf.threshold_times.values()
                          if 0<value-tau_origin<high)
        breaks=sorted(set(breaks),reverse=True)
        if breaks[-1]!=0.:breaks.append(0.)
        for upper,lower in zip(breaks[:-1],breaks[1:]):
            rate=self._rate(pid,.5*(upper+lower),tau_origin);hazard=rate*(upper-lower)
            if target<=hazard:return upper-target/rate
            target-=hazard
        return -1.

    def _sample_qg(self):
        span=np.log((1-self.zmin)/self.zmin)
        while True:
            z=self.zmin*np.exp(self.rng.random()*span)
            if self.rng.random()<.5*(1+(1-z)**2):return z

    def _sample_gg(self):
        lo=np.log(self.zmin/(1-self.zmin));hi=-lo
        while True:
            eta=lo+(hi-lo)*self.rng.random();z=1/(1+np.exp(-eta))
            target=z/(1-z)+(1-z)/z+z*(1-z)
            proposal=1/z+1/(1-z)
            if self.rng.random()<target/proposal:return z

    def _sample_qq(self):
        while True:
            z=self.zmin+(1-2*self.zmin)*self.rng.random()
            if self.rng.random()<z*z+(1-z)**2:return z

    def shower(self,pid:int,h:int,energy:float,qstart:float,*,qcut=None,root_label="",
               root_four_vector=None):
        if qcut is None:qcut=self.pdf.q0
        if root_four_vector is None:
            root_four_vector=four_vector(energy,(0.,0.,1.))
        else:
            root_four_vector=tuple(map(float,root_four_vector))
            if abs(root_four_vector[0]-energy)>2e-10*max(1.,energy):
                raise ValueError("root energy and four-vector disagree")
        # The angular map uses the initiating parton's energy Q, exactly as in
        # Eq. (2) of arXiv:2012.06582.  It is shared by the complete tree, so
        # decreasing shower scale implies angular ordering.
        angular_reference=float(energy)
        if qstart<=qcut*(1+1e-14):
            particle=FSRParticle(0,None,int(pid),int(h),float(energy),float(qstart),None,(),
                                 root_four_vector,None,None,None)
            return dict(label=root_label,qstart=float(qstart),qcut=float(qcut),
                        root_energy=float(energy),particles=[asdict(particle)])
        total=float(self.pdf.tau(qstart)-self.pdf.tau(qcut))
        if total<0:raise ValueError("FSR start below cutoff")
        records=[];next_id=0
        # Match the inclusive-DGLAP validation convention: a descendant whose
        # energy fraction relative to this root is below zmin is retained as a
        # leaf but is not resolved further.  Comparing an energy in GeV to the
        # dimensionless zmin would otherwise create a spurious supercritical
        # cascade of arbitrarily soft daughters.
        minimum_energy=self.zmin*float(energy)
        tau_cut=float(self.pdf.tau(qcut))
        def evolve(pid,h,E,t,mother,qbirth,pvector):
            nonlocal next_id
            my_id=next_id;next_id+=1
            split=self._draw_split_time(pid,t,tau_cut)
            # Evolution runs from hard to soft: use remaining T as a clock that
            # decreases.  A negative split time means no resolved branching.
            if split<=0 or E<=minimum_energy:
                records.append(FSRParticle(my_id,mother,pid,h,E,float(self.pdf.q_from_tau(self.pdf.tau(qcut)+t)),None,(),
                                           tuple(map(float,pvector)),None,None,None))
                return my_id
            qsplit=float(self.pdf.q_from_tau(self.pdf.tau(qcut)+split))
            if pid!=GLUON:
                zg=self._sample_qg();child=GLUON
                hg,hq=_draw_pair(self.rng,pid,h,child,zg)
                z=zg;daughters=[(GLUON,hg,z*E),(pid,hq,(1-z)*E)]
            else:
                nf=self._active_nf(split,tau_cut);rqq=nf*self.rqq1
                if self.rng.random()<self.rgg/(self.rgg+rqq):
                    z=self._sample_gg();h1,h2=_draw_pair(self.rng,pid,h,GLUON,z)
                    daughters=[(GLUON,h1,z*E),(GLUON,h2,(1-z)*E)]
                else:
                    z=self._sample_qq();fl=int(self.rng.integers(1,nf+1))
                    hq,hqb=_draw_pair(self.rng,pid,h,fl,z)
                    daughters=[(fl,hq,z*E),(-fl,hqb,(1-z)*E)]
            phi=float(self.rng.uniform(-np.pi,np.pi))
            theta=angle_from_ordering_scale(qsplit,angular_reference)
            daughter_vectors=paper_fsr_split(pvector,z,theta,phi)[:2]
            child_ids=[]
            # Reserve the parent record first; replace it once children exist.
            slot=len(records);records.append(None)
            for (cp,ch,ce),cv in zip(daughters,daughter_vectors):
                child_ids.append(evolve(cp,ch,ce,split,my_id,qsplit,cv))
            records[slot]=FSRParticle(my_id,mother,pid,h,E,float(self.pdf.q_from_tau(self.pdf.tau(qcut)+t)),qsplit,tuple(child_ids),
                                      tuple(map(float,pvector)),float(z),float(theta),phi)
            return my_id
        evolve(int(pid),int(h),float(energy),total,None,float(qstart),root_four_vector)
        ordered=sorted(records,key=lambda p:p.id)
        leaves=[p for p in ordered if not p.daughters]
        if abs(sum(p.energy for p in leaves)-energy)>2e-10*max(1,energy):
            raise RuntimeError("FSR tree violates energy conservation")
        return dict(label=root_label,qstart=float(qstart),qcut=float(qcut),
                    root_energy=float(energy),particles=[asdict(p) for p in ordered])
