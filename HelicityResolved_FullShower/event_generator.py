"""End-to-end longitudinal event record joining hard scattering, ISR and FSR."""
from __future__ import annotations

from dataclasses import asdict
import numpy as np

from jet_clustering import cluster_shower_event


class HelicityResolvedPPGenerator:
    def __init__(self,hard,isr,fsr,fsr_isr=None):
        self.hard=hard;self.isr=isr;self.fsr=fsr
        self.fsr_isr=fsr if fsr_isr is None else fsr_isr
        expected=.5*float(hard.sqrts)
        if abs(float(isr.beam_energy)-expected)>1e-12*expected:
            raise ValueError("ISR beam energy must equal hard sqrt(s)/2")

    @staticmethod
    def _tree_summary(tree):
        particles=tree['particles'];leaves=[p for p in particles if not p['daughters']]
        root=particles[0]
        return dict(
            branchings=sum(bool(p['daughters']) for p in particles),
            leaves=len(leaves),leading_fraction=max(p['energy'] for p in leaves)/root['energy'],
            helicity_energy_fraction=sum(p['helicity']*p['energy'] for p in leaves)/root['energy'],
            quark_energy_fraction=sum(p['energy'] for p in leaves if p['pid']!=21)/root['energy'],
        )

    def shower_hard_event(self,event,*,include_hard_fsr_jets=True):
        hard=asdict(event);H1,H2=event.beam_helicities
        incoming=[];isr_roots=[]
        for beam,(pid,h,x,H) in enumerate(
            ((event.pid1,event.h1,event.x1,H1),(event.pid2,event.h2,event.x2,H2)),start=1
        ):
            history=self.isr.shower_leg(pid,h,x,event.q,beam=beam,H=H)
            incoming.append(history)
            for iv,v in enumerate(history['vertices']):
                isr_roots.append(dict(
                    pid=v['sister_pid'],helicity=v['sister_h'],
                    energy=v['sister_p'][0],
                    qstart=min(v['q'],v['sister_p'][0]),
                    four_vector=tuple(v['sister_p']),
                    label=f"beam{beam}_isr_sister_{iv}",origin="ISR_sister",
                ))
        # Shower the two common hard outgoing legs first.  With common random
        # streams they then remain maximally correlated between ++ and +-,
        # even when the two backward ISR histories contain different numbers
        # of sisters.
        roots=[
            dict(pid=event.pid3,helicity=event.h3,energy=event.p3[0],qstart=event.q,
                 four_vector=event.p3,label="hard_outgoing_3",origin="hard_outgoing"),
            dict(pid=event.pid4,helicity=event.h4,energy=event.p4[0],qstart=event.q,
                 four_vector=event.p4,label="hard_outgoing_4",origin="hard_outgoing"),
        ]+isr_roots
        final=[]
        for root in roots:
            shower=self.fsr if root['origin']=='hard_outgoing' else self.fsr_isr
            tree=shower.shower(root['pid'],root['helicity'],root['energy'],root['qstart'],
                               root_label=root['label'],root_four_vector=root['four_vector'])
            tree['origin']=root['origin'];tree['summary']=self._tree_summary(tree)

            final.append(tree)  ## contains every FSR tree in the event
            
        hard_trees=[t for t in final if t['origin']=="hard_outgoing"]
        event_record=dict(hard=hard,isr=incoming,fsr=final)
        jets=cluster_shower_event(event_record,R=.6)
        hard_jets=(cluster_shower_event(event_record,R=.6,origins=('hard_outgoing',))
                   if include_hard_fsr_jets else [])
        event_record['jets']=[dict(E=j.E,px=j.px,py=j.py,pz=j.pz,pt=j.pt,
                                   eta=j.eta,rapidity=j.rapidity,phi=j.phi,constituents=j.constituents)
                              for j in jets]
        event_record['hard_fsr_jets']=[dict(E=j.E,px=j.px,py=j.py,pz=j.pz,pt=j.pt,
            eta=j.eta,rapidity=j.rapidity,phi=j.phi,constituents=j.constituents) for j in hard_jets]
        accepted=[j for j in jets if abs(j.eta)<=self.hard.ymax and j.pt>=self.hard.ptmin]
        summary=dict(
            isr_branchings=sum(len(h['vertices']) for h in incoming),
            isr_sisters=sum(len(h['vertices']) for h in incoming),
            fsr_branchings=sum(t['summary']['branchings'] for t in final),
            final_leaves=sum(t['summary']['leaves'] for t in final),
            hard_leading_fraction=float(np.mean([t['summary']['leading_fraction'] for t in hard_trees])),
            hard_helicity_energy_fraction=float(np.mean([t['summary']['helicity_energy_fraction'] for t in hard_trees])),
            hard_quark_energy_fraction=float(np.mean([t['summary']['quark_energy_fraction'] for t in hard_trees])),
            clustered_jets=len(jets),accepted_clustered_jets=len(accepted),
            leading_clustered_pt=float(jets[0].pt if jets else 0.),
            leading_clustered_eta=float(jets[0].eta if jets else np.nan),
            leading_hard_fsr_jet_pt=float(hard_jets[0].pt if hard_jets else 0.),
        )
        event_record['summary']=summary
        return event_record

    def generate(self,n,*,beam_helicities,candidates):
        hard_events,normalization=self.hard.sample(
            n,beam_helicities=beam_helicities,candidates=candidates,event_weighted=True
        )
        return [self.shower_hard_event(event) for event in hard_events],normalization
