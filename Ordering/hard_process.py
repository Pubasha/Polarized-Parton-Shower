"""All-channel positive fixed-helicity LO hard sampler for polarized pp.

The sampled subprocesses are the complete massless QCD Born set for the light
flavours carried by the PDF table: qq, q qbar, qg, gg and all allowed crossed
and flavour channels.  Every event contains physical incoming AND outgoing
helicities.  Candidate phase space is integrated with paired random numbers
for the ++ and +- proton states.  Only after a phase-space point is selected do
we evaluate the full colour-dressed helicity table to draw outgoing helicities.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import numpy as np

from kernels import PIDS, GLUON
from hard_amplitudes import (channel_name, checked_nonnegative_me2,
                             helicity_table, unpolarized_me2)

QUARK_PIDS=tuple(pid for pid in PIDS if pid!=GLUON)
FLAVOURS=tuple(sorted({abs(pid) for pid in QUARK_PIDS}))


@dataclass(frozen=True)
class HardChannel:
    pids: tuple[int,int,int,int]
    name: str

    @property
    def final_state_symmetry_factor(self) -> float:
        """Lorentz-phase-space factor for indistinguishable Born partons.

        The hard integrand is an *event* cross section.  We subsequently
        multiply by the number of accepted hard partons to obtain an
        inclusive-jet yield.  Therefore an identical pair such as gg or qq
        must first carry the usual 1/2! phase-space factor; counting the two
        jets then cancels it when both enter the acceptance.
        """
        return 0.5 if self.pids[2] == self.pids[3] else 1.0


@dataclass(frozen=True)
class HardEvent:
    beam_helicities: tuple[int,int]
    x1: float; x2: float; q: float
    shat: float; that: float; uhat: float; costheta: float
    pid1: int; h1: int; pid2: int; h2: int
    pid3: int; h3: int; pid4: int; h4: int
    y3: float; y4: float
    p3: tuple[float,float,float,float]
    p4: tuple[float,float,float,float]
    process: str
    proposal_weight: float


def enumerate_channels(quark_pids=QUARK_PIDS) -> tuple[HardChannel,...]:
    """Return each ordered-beam QCD channel exactly once.

    ``quark_pids`` is explicit so the same hard calculation can be audited in
    a three-, four-, or five-flavour scheme.  The old closure prototype used
    the module-level three-flavour tuple; RHIC jet scales instead require the
    charm and bottom channels supplied by the published PDF grids.
    """
    quark_pids=tuple(int(pid) for pid in quark_pids)
    if any(pid==0 or pid==GLUON for pid in quark_pids):
        raise ValueError("quark_pids must contain only signed quark PDG IDs")
    if set(quark_pids)!={sign*f for f in {abs(pid) for pid in quark_pids} for sign in (-1,1)}:
        raise ValueError("quark_pids must contain each flavour and antiflavour")
    flavours=tuple(sorted({abs(pid) for pid in quark_pids}))
    out=[]
    for a in quark_pids:
        for b in quark_pids:
            if a*b>0:
                p=(a,b,a,b);out.append(HardChannel(p,channel_name(p)))
            elif abs(a)!=abs(b):
                out.append(HardChannel((a,b,a,b),"qbarq_elastic"))
            else:
                # Elastic/annihilation interference is one coherent channel.
                out.append(HardChannel((a,b,a,b),"qbarq_same"))
                for f in flavours:
                    if f==abs(a):continue
                    c=f if a>0 else -f
                    out.append(HardChannel((a,b,c,-c),"qbarq_annihilation"))
                out.append(HardChannel((a,b,GLUON,GLUON),"qbarq_to_gg"))
    for q in quark_pids:
        out.append(HardChannel((q,GLUON,q,GLUON),"qg_to_qg"))
        out.append(HardChannel((GLUON,q,GLUON,q),"qg_to_qg"))
    out.append(HardChannel((GLUON,GLUON,GLUON,GLUON),"gg_to_gg"))
    for f in flavours:out.append(HardChannel((GLUON,GLUON,f,-f),"gg_to_qbarq"))
    keys=[c.pids for c in out]
    if len(keys)!=len(set(keys)):raise AssertionError("duplicate hard channel")
    return tuple(out)


ALL_CHANNELS=enumerate_channels()


def unpolarized_me2_array(pids,s,t,u,alpha_s):
    """Vectorized standard spin/colour-averaged Born expression."""
    s=np.asarray(s);t=np.asarray(t);u=np.asarray(u);g4=(4*np.pi*np.asarray(alpha_s))**2
    name=channel_name(pids)
    if name=="qq_distinct":f=4/9*(s*s+u*u)/t**2
    elif name=="qq_same":f=4/9*((s*s+u*u)/t**2+(s*s+t*t)/u**2)-8/27*s*s/(t*u)
    elif name=="qbarq_annihilation":f=4/9*(t*t+u*u)/s**2
    elif name=="qbarq_elastic":f=4/9*(s*s+u*u)/t**2
    elif name=="qbarq_same":f=4/9*((s*s+u*u)/t**2+(t*t+u*u)/s**2)-8/27*u*u/(s*t)
    elif name=="qbarq_to_gg":f=32/27*(t*t+u*u)/(t*u)-8/3*(t*t+u*u)/s**2
    elif name=="gg_to_qbarq":f=1/6*(t*t+u*u)/(t*u)-3/8*(t*t+u*u)/s**2
    elif name=="qg_to_qg":f=(s*s+u*u)*(1/t**2-4/(9*s*u))
    elif name=="gg_to_gg":f=9/2*(3-s*u/t**2-s*t/u**2-t*u/s**2)
    else:raise AssertionError(name)
    return g4*f


def polarized_me2(pids,s,t,u,alpha_s):
    """Vectorized initial longitudinal Born difference.

    The outgoing-helicity draw below uses the exact amplitude table directly;
    this closed form is only an acceleration for the candidate integral.
    """
    s=np.asarray(s);t=np.asarray(t);u=np.asarray(u);g4=(4*np.pi*np.asarray(alpha_s))**2
    name=channel_name(pids)
    if name in ("qq_distinct","qbarq_elastic"):
        f=4/9*(s*s-u*u)/t**2
    elif name=="qq_same":
        f=4/9*((s*s-u*u)/t**2+(s*s-t*t)/u**2-(2/3)*s*s/(t*u))
    elif name=="qbarq_annihilation":return -unpolarized_me2_array(pids,s,t,u,alpha_s)
    elif name=="qbarq_same":
        f=4/9*((s*s-u*u)/t**2-(t*t+u*u)/s**2+(2/3)*u*u/(s*t))
    elif name in ("qbarq_to_gg","gg_to_qbarq"):
        return -unpolarized_me2_array(pids,s,t,u,alpha_s)
    elif name=="qg_to_qg":
        return unpolarized_me2_array(pids,s,t,u,alpha_s)*(s*s-u*u)/(s*s+u*u)
    elif name=="gg_to_gg":
        return unpolarized_me2_array(pids,s,t,u,alpha_s)*(s**4-t**4-u**4)/(s**4+t**4+u**4)
    else:raise AssertionError(name)
    return g4*f


# Compatibility helpers retained for focused notebooks.
def matrix_element_sq_distinct_qq(shat,that,uhat,h1,h2,alpha_s):
    return (unpolarized_me2_array((2,1,2,1),shat,that,uhat,alpha_s)
            +h1*h2*polarized_me2((2,1,2,1),shat,that,uhat,alpha_s))

def unpolarized_matrix_element_sq(shat,that,uhat,alpha_s):
    return unpolarized_me2_array((2,1,2,1),shat,that,uhat,alpha_s)

def polarized_matrix_element_sq(shat,that,uhat,alpha_s):
    return polarized_me2((2,1,2,1),shat,that,uhat,alpha_s)


class AllChannelHardSampler:
    def __init__(self,pdf,*,sqrts=200.,ptmin=5.,ymax=1.0,xmin=1e-3,
                 seed=20260903,channels=ALL_CHANNELS):
        if sqrts<=0 or ptmin<=0 or not 0<xmin<1:raise ValueError("invalid hard sampler")
        self.pdf=pdf;self.sqrts=float(sqrts);self.ptmin=float(ptmin)
        self.ymax=float(ymax);self.xmin=float(xmin);self.channels=tuple(channels)
        self.incoming_pids=tuple(sorted({pid for ch in self.channels for pid in ch.pids[:2]}))
        self.rng=np.random.default_rng(seed)

    def _candidate_kinematics(self,n):
        logspan=np.log(1/self.xmin)
        x1=np.exp(np.log(self.xmin)+logspan*self.rng.random(n))
        x2=np.exp(np.log(self.xmin)+logspan*self.rng.random(n))
        c=2*self.rng.random(n)-1;shat=x1*x2*self.sqrts**2;root=np.sqrt(shat)
        pt=.5*root*np.sqrt(np.maximum(0,1-c*c))
        ystar=np.arctanh(np.clip(c,-1+1e-14,1-1e-14));boost=.5*np.log(x1/x2)
        y3,y4=boost+ystar,boost-ystar
        qmax=(float(self.pdf.qmax) if hasattr(self.pdf,'qmax')
              else float(self.pdf.q_from_tau(self.pdf.times[-1])))
        accepted_jets=(np.abs(y3)<=self.ymax).astype(int)+(np.abs(y4)<=self.ymax).astype(int)
        # Inclusive-jet acceptance: an event contributes once for every hard
        # parton in |eta|<ymax.  Requiring both jets would instead impose a
        # dijet acceptance and bias the STAR comparison.
        # ``valid`` is the generation phase space.  Born-jet acceptance is an
        # observable factor, not a prerequisite for generating an event: a
        # finite-angle shower can migrate radiation across the eta boundary.
        valid=(pt>=self.ptmin)&(pt<=qmax)
        that=-.5*shat*(1-c);uhat=-.5*shat*(1+c)
        return x1,x2,c,shat,that,uhat,pt,y3,y4,2*x1*x2*logspan**2,valid,accepted_jets

    def _densities(self,kin,H1,H2):
        v=kin[-2]
        d1={(pid,h):self.pdf.density_many(pid,h,kin[0][v],kin[6][v],H1)
            for pid in self.incoming_pids for h in (1,-1)}
        d2={(pid,h):self.pdf.density_many(pid,h,kin[1][v],kin[6][v],H2)
            for pid in self.incoming_pids for h in (1,-1)}
        return d1,d2

    def _candidate_integrand(self,kin,H1,H2,*,event_weighted=False):
        v=kin[-2];total=np.zeros(len(v));subtotal=np.zeros(np.count_nonzero(v))
        grouped={name:np.zeros(np.count_nonzero(v)) for name in sorted({c.name for c in self.channels})}
        alpha=self.pdf.alpha_s(kin[6][v]);d1,d2=self._densities(kin,H1,H2)
        for ch in self.channels:
            a,b,_,_=ch.pids
            up=unpolarized_me2_array(ch.pids,kin[3][v],kin[4][v],kin[5][v],alpha)
            dp=polarized_me2(ch.pids,kin[3][v],kin[4][v],kin[5][v],alpha)
            contribution=np.zeros_like(subtotal)
            for h1,h2 in product((1,-1),repeat=2):
                fixed=checked_nonnegative_me2(
                    up+h1*h2*dp, np.abs(up)+np.abs(dp),
                    context=(f"candidate fixed-helicity Born weight for "
                             f"{ch.pids}, h1={h1}, h2={h2}"))
                contribution+=d1[(a,h1)]*d2[(b,h2)]*fixed/(32*np.pi*kin[3][v])
            contribution*=ch.final_state_symmetry_factor
            subtotal+=contribution;grouped[ch.name]+=contribution
        observable_jacobian=kin[9][v]*(1 if event_weighted else kin[11][v])
        total[v]=subtotal*observable_jacobian
        self._last_grouped_valid={name:value*observable_jacobian for name,value in grouped.items()}
        return total

    def _draw_quantum_numbers(self,i,kin,H1,H2):
        alpha=float(self.pdf.alpha_s(kin[6][i]));records=[];weights=[]
        for ch in self.channels:
            a,b,_,_=ch.pids
            up=float(unpolarized_me2(ch.pids,kin[3][i],kin[4][i],kin[5][i],alpha))
            dp=float(polarized_me2(ch.pids,kin[3][i],kin[4][i],kin[5][i],alpha))
            for h1,h2 in product((1,-1),repeat=2):
                f1=float(self.pdf.density(a,h1,kin[0][i],kin[6][i],H1))
                f2=float(self.pdf.density(b,h2,kin[1][i],kin[6][i],H2))
                fixed=checked_nonnegative_me2(
                    up+h1*h2*dp, abs(up)+abs(dp),
                    context=(f"sampled fixed-helicity Born weight for "
                             f"{ch.pids}, h1={h1}, h2={h2}"))
                w=(ch.final_state_symmetry_factor*f1*f2
                   *fixed)
                if w>0:records.append((ch,h1,h2));weights.append(w)
        w=np.asarray(weights);ch,h1,h2=records[int(self.rng.choice(len(records),p=w/w.sum()))]
        table=helicity_table(ch.pids,kin[3][i],kin[4][i],kin[5][i],alpha)
        finals=[(h[2],h[3],value) for h,value in table.items() if h[:2]==(h1,h2)]
        fw=np.asarray([x[2] for x in finals]);j=int(self.rng.choice(len(finals),p=fw/fw.sum()))
        return ch,h1,h2,finals[j][0],finals[j][1]

    def _draw_mixture_quantum_numbers(self,i,kin):
        """Draw one hard state from the equal (++,+-) importance mixture."""
        alpha=float(self.pdf.alpha_s(kin[6][i]));records=[];weights=[]
        # A density depends only on incoming PID/helicity, not on the outgoing
        # channel.  Cache the 2*nf+1 values once instead of repeating the same
        # scalar interpolation in every one of the 176 channel terms.
        d1={(pid,h):float(self.pdf.density(pid,h,kin[0][i],kin[6][i],1))
            for pid in self.incoming_pids for h in (1,-1)}
        d2pp={(pid,h):float(self.pdf.density(pid,h,kin[1][i],kin[6][i],1))
              for pid in self.incoming_pids for h in (1,-1)}
        d2pm={(pid,h):float(self.pdf.density(pid,h,kin[1][i],kin[6][i],-1))
              for pid in self.incoming_pids for h in (1,-1)}
        for ch in self.channels:
            a,b,_,_=ch.pids
            up=float(unpolarized_me2(ch.pids,kin[3][i],kin[4][i],kin[5][i],alpha))
            dp=float(polarized_me2(ch.pids,kin[3][i],kin[4][i],kin[5][i],alpha))
            for h1,h2 in product((1,-1),repeat=2):
                matrix=checked_nonnegative_me2(
                    up+h1*h2*dp, abs(up)+abs(dp),
                    context=(f"mixture fixed-helicity Born weight for "
                             f"{ch.pids}, h1={h1}, h2={h2}"))
                matrix*=ch.final_state_symmetry_factor
                if matrix<=0:continue
                fa_pp=d1[(a,h1)];fb_pp=d2pp[(b,h2)]
                fa_pm=fa_pp;fb_pm=d2pm[(b,h2)]
                wpp=fa_pp*fb_pp*matrix;wpm=fa_pm*fb_pm*matrix
                if wpp+wpm>0:
                    records.append((ch,h1,h2,wpp,wpm));weights.append(.5*(wpp+wpm))
        weights=np.asarray(weights);ch,h1,h2,wpp,wpm=records[
            int(self.rng.choice(len(records),p=weights/weights.sum()))]
        table=helicity_table(ch.pids,kin[3][i],kin[4][i],kin[5][i],alpha)
        finals=[(h[2],h[3],value) for h,value in table.items() if h[:2]==(h1,h2)]
        fw=np.asarray([x[2] for x in finals]);j=int(self.rng.choice(len(finals),p=fw/fw.sum()))
        denominator=.5*(wpp+wpm)
        return ch,h1,h2,finals[j][0],finals[j][1],wpp/denominator,wpm/denominator

    def _event_from_state(self,i,kin,ch,h1,h2,h3,h4,beam_helicities,proposal_weight):
        e=.5*np.sqrt(kin[3][i]);st=np.sqrt(1-kin[2][i]**2);boost=.5*np.log(kin[0][i]/kin[1][i])
        pz=e*kin[2][i];px=e*st
        def bz(E,z):return (E*np.cosh(boost)+z*np.sinh(boost),z*np.cosh(boost)+E*np.sinh(boost))
        E3,z3=bz(e,pz);E4,z4=bz(e,-pz);a,b,c,d=ch.pids
        return HardEvent(tuple(beam_helicities),float(kin[0][i]),float(kin[1][i]),float(kin[6][i]),
            float(kin[3][i]),float(kin[4][i]),float(kin[5][i]),float(kin[2][i]),
            a,h1,b,h2,c,h3,d,h4,float(kin[7][i]),float(kin[8][i]),
            (float(E3),float(px),0.,float(z3)),(float(E4),float(-px),0.,float(z4)),
            ch.name,float(proposal_weight))

    def sample(self,n,*,beam_helicities=(1,1),candidates=100000,event_weighted=False):
        H1,H2=map(int,beam_helicities)
        if H1 not in (-1,1) or H2 not in (-1,1):raise ValueError("beam helicities must be +/-1")
        if candidates<max(1000,20*n):raise ValueError("too few hard candidates")
        kin=self._candidate_kinematics(candidates)
        total=self._candidate_integrand(kin,H1,H2,event_weighted=event_weighted)
        self.last_candidate_integrand=total.copy();nonzero=np.flatnonzero(total>0)
        self.last_candidate_kinematics=dict(pt=kin[6].copy(),x1=kin[0].copy(),x2=kin[1].copy(),
            y3=kin[7].copy(),y4=kin[8].copy(),costheta=kin[2].copy(),accepted_jets=kin[11].copy())
        if event_weighted:
            # Reconstruct the paired Born inclusive-jet integrand from the
            # event integrand.  This remains useful as a zero-shower control.
            self.last_candidate_born_jet_integrand=total*kin[11]
        else:
            self.last_candidate_born_jet_integrand=total.copy()
        self.last_candidate_channel_integrands={}
        for name,value in self._last_grouped_valid.items():
            full=np.zeros(candidates);full[kin[-2]]=value
            self.last_candidate_channel_integrands[name]=full
        if len(nonzero)<100:raise RuntimeError("too few accepted hard candidates")
        chosen=self.rng.choice(nonzero,size=n,replace=True,p=total[nonzero]/total[nonzero].sum())
        events=[]
        for i in chosen:
            ch,h1,h2,h3,h4=self._draw_quantum_numbers(i,kin,H1,H2)
            events.append(self._event_from_state(i,kin,ch,h1,h2,h3,h4,(H1,H2),total[i]))
        integral=float(total.mean());error=float(total.std(ddof=1)/np.sqrt(candidates))
        return events,dict(beam_helicities=[H1,H2],candidates=candidates,
            nonzero_candidates=len(nonzero),cross_section_arb=integral,cross_section_mc_error=error,
            candidate_effective_sample_size=float(total.sum()**2/np.sum(total**2)),
            process="complete_massless_QCD_2to2",channel_count=len(self.channels),
            sampling_measure="hard events" if event_weighted else "accepted Born inclusive jets")

    def sample_mixture(self,n,*,candidates=100000,strata_edges=None,strata_fractions=None):
        """Sample common hard states from 1/2(sigma++ + sigma+-).

        Returns positive importance weights for each beam configuration.  This
        preserves an event interpretation while avoiding a noisy subtraction
        of two independently generated, nearly equal samples.
        """
        if candidates<max(1000,20*n):raise ValueError("too few hard candidates")
        kin=self._candidate_kinematics(candidates)
        pp=self._candidate_integrand(kin,1,1,event_weighted=True)
        grouped_pp={key:value.copy() for key,value in self._last_grouped_valid.items()}
        pm=self._candidate_integrand(kin,1,-1,event_weighted=True)
        grouped_pm={key:value.copy() for key,value in self._last_grouped_valid.items()}
        mixture=.5*(pp+pm);nonzero=np.flatnonzero(mixture>0)
        if len(nonzero)<100:raise RuntimeError("too few hard mixture candidates")
        mixture_norm=float(mixture.mean())
        if strata_edges is None:
            if strata_fractions is not None:raise ValueError('strata fractions require strata edges')
            chosen=self.rng.choice(nonzero,size=n,replace=True,p=mixture[nonzero]/mixture[nonzero].sum())
            selected_strata=np.zeros(n,dtype=int);stratum_factor=np.ones(n)
            edges=None
        else:
            edges=np.asarray(strata_edges,float)
            if np.any(np.diff(edges)<=0) or edges[0]>self.ptmin or edges[-1]<np.max(kin[6][mixture>0]):
                raise ValueError('strata must cover the generated hard-pT range')
            available=[]
            for ib,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                indices=np.flatnonzero((kin[6]>=lo)&(kin[6]<hi)&(mixture>0))
                if len(indices):available.append((ib,indices))
            if not available:raise RuntimeError('no populated pT strata')
            if strata_fractions is None:
                # Preserve the legacy exact-equal allocation and RNG order,
                # including the n < number-of-populated-strata case used by
                # small validators (then the trailing strata receive zero).
                counts=np.full(len(available),n//len(available),dtype=int)
                counts[:n%len(available)]+=1
            else:
                requested=np.asarray(strata_fractions,float)
                if requested.shape!=(len(edges)-1,) or np.any(~np.isfinite(requested)) or np.any(requested<0):
                    raise ValueError('invalid strata fractions')
                fractions=np.asarray([requested[ib] for ib,_ in available])
                if np.any(fractions<=0) or fractions.sum()<=0:
                    raise ValueError('every populated stratum must retain positive support')
                fractions=fractions/fractions.sum()
                if n<len(available):raise ValueError('need at least one draw per populated stratum')
                raw=n*fractions;counts=np.floor(raw).astype(int)
                counts=np.maximum(counts,1)
                while counts.sum()>n:
                    eligible=np.flatnonzero(counts>1)
                    if not len(eligible):raise ValueError('cannot allocate positive support')
                    counts[eligible[np.argmin(raw[eligible]-counts[eligible])]]-=1
                while counts.sum()<n:
                    counts[int(np.argmax(raw-counts))]+=1
            picked=[];labels=[];factors=[]
            for count,(ib,indices) in zip(counts,available):
                if count==0:continue
                probability=mixture[indices]/mixture[indices].sum()
                draw=self.rng.choice(indices,size=int(count),replace=True,p=probability)
                # I_b is the contribution of this stratum to the mixture
                # integral.  Dividing by its allocated sampling fraction and
                # by I_total yields O(1) positive analysis weights.
                integral=float(np.mean(np.where((kin[6]>=edges[ib])&(kin[6]<edges[ib+1]),mixture,0.)))
                fraction=count/n;factor=integral/(fraction*mixture_norm)
                picked.extend(draw);labels.extend([ib]*count);factors.extend([factor]*count)
            chosen=np.asarray(picked,dtype=int);selected_strata=np.asarray(labels,dtype=int)
            stratum_factor=np.asarray(factors,float)
        events=[];wpp=[];wpm=[]
        for i in chosen:
            state=self._draw_mixture_quantum_numbers(i,kin)
            ch,h1,h2,h3,h4,wp,wm=state
            events.append(self._event_from_state(i,kin,ch,h1,h2,h3,h4,(1,1),mixture[i]))
            coefficient=stratum_factor[len(events)-1]
            wpp.append(wp*coefficient);wpm.append(wm*coefficient)
        self.last_candidate_kinematics=dict(pt=kin[6].copy(),x1=kin[0].copy(),x2=kin[1].copy(),
            y3=kin[7].copy(),y4=kin[8].copy(),costheta=kin[2].copy(),accepted_jets=kin[11].copy())
        self.last_candidate_integrand_by_beam={'pp':pp,'pm':pm}
        self.last_candidate_born_jet_integrand_by_beam={
            'pp':pp*kin[11],'pm':pm*kin[11]}
        self.last_candidate_channel_integrands_by_beam={}
        self.last_selected_strata=selected_strata
        self.last_strata_edges=edges
        self.last_strata_counts=(None if edges is None else np.bincount(selected_strata,minlength=len(edges)-1))
        for label,grouped in (('pp',grouped_pp),('pm',grouped_pm)):
            values={}
            for name,value in grouped.items():
                full=np.zeros(candidates);full[kin[-2]]=value*kin[11][kin[-2]]
                values[name]=full
            self.last_candidate_channel_integrands_by_beam[label]=values
        norm=mixture_norm;error=float(mixture.std(ddof=1)/np.sqrt(candidates))
        return events,{'pp':np.asarray(wpp),'pm':np.asarray(wpm)},dict(
            candidates=candidates,mixture_cross_section_arb=norm,
            mixture_cross_section_mc_error=error,
            pp_cross_section_arb=float(pp.mean()),pm_cross_section_arb=float(pm.mean()),
            channel_count=len(self.channels),sampling_measure='equal (++,+-) hard-event mixture',
            stratified_pt_edges=None if edges is None else edges.tolist())


DistinctQuarkHardSampler=AllChannelHardSampler


def explicit_vs_sum_difference_identity(pdf,x1,x2,q,costheta,H1,H2):
    """Pointwise all-channel f^h identity used by the adversarial audit."""
    s=x1*x2*200.**2;t=-.5*s*(1-costheta);u=-.5*s*(1+costheta);alpha=float(pdf.alpha_s(q))
    explicit=decomposed=0.
    for ch in ALL_CHANNELS:
        a,b,_,_=ch.pids;up=unpolarized_me2(ch.pids,s,t,u,alpha);dp=polarized_me2(ch.pids,s,t,u,alpha)
        fa,da=pdf.unpolarized_and_polarized(a,x1,q);fb,db=pdf.unpolarized_and_polarized(b,x2,q)
        sf=ch.final_state_symmetry_factor
        decomposed+=sf*(fa*fb*up+H1*H2*da*db*dp)
        for h1,h2 in product((1,-1),repeat=2):
            explicit+=sf*float(pdf.density(a,h1,x1,q,H1))*float(pdf.density(b,h2,x2,q,H2))*(up+h1*h2*dp)
    return float(explicit),float(decomposed)
