"""Minimal, explicit E-scheme anti-kT clustering of shower leaf four-vectors."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class PseudoJet:
    E: float;px: float;py: float;pz: float
    constituents: tuple[int,...]=()

    @property
    def pt(self):return math.hypot(self.px,self.py)
    @property
    def phi(self):return math.atan2(self.py,self.px)
    @property
    def eta(self):
        return math.asinh(self.pz/self.pt) if self.pt>0 else math.copysign(math.inf,self.pz)

    @property
    def rapidity(self):
        """Rapidity belongs in the distance; eta belongs in detector cuts.

        E-scheme sums of massless particles are generally massive. Using eta
        for those intermediate objects changes the sequential clustering.
        The asinh form avoids cancellation in E - |pz| for forward jets.
        """
        mass2=max(0.,(self.E-self.pz)*(self.E+self.pz)-self.pt**2)
        mt=math.sqrt(self.pt**2+mass2)
        return math.asinh(self.pz/mt) if mt>0 else math.copysign(math.inf,self.pz)

    def __add__(self,other):
        return PseudoJet(self.E+other.E,self.px+other.px,self.py+other.py,self.pz+other.pz,
                         self.constituents+other.constituents)


def _dphi(a,b):return math.atan2(math.sin(a-b),math.cos(a-b))


def antikt(vectors,R=.6):
    """Cluster four-vectors with the standard anti-kT distances."""
    if R<=0:raise ValueError('R must be positive')
    active=[]
    for i,value in enumerate(vectors):
        if isinstance(value,PseudoJet):
            jet=value if value.constituents else PseudoJet(value.E,value.px,value.py,value.pz,(i,))
        else:
            jet=PseudoJet(*map(float,value),constituents=(i,))
        if jet.pt>0:active.append(jet)
    final=[]
    while active:
        # Vectorization keeps this transparent reference implementation fast
        # enough for O(100) shower leaves without changing the exact distance
        # definition or recombination order.
        pt=np.asarray([a.pt for a in active]);invpt2=1/(pt*pt)
        ib=int(np.argmin(invpt2));best_beam=float(invpt2[ib])
        if len(active)>1:
            rapidity=np.asarray([a.rapidity for a in active]);phi=np.asarray([a.phi for a in active])
            dy=rapidity[:,None]-rapidity[None,:]
            dphi=np.arctan2(np.sin(phi[:,None]-phi[None,:]),np.cos(phi[:,None]-phi[None,:]))
            pair=np.minimum(invpt2[:,None],invpt2[None,:])*(dy*dy+dphi*dphi)/(R*R)
            pair[np.tril_indices(len(active))]=np.inf
            flat=int(np.argmin(pair));i,j=np.unravel_index(flat,pair.shape)
            best_pair=float(pair[i,j])
        else:
            best_pair=math.inf;i=j=0
        if best_pair<best_beam:
            merged=active[i]+active[j]
            for index in sorted((i,j),reverse=True):active.pop(index)
            active.append(merged)
        else:final.append(active.pop(ib))
    return sorted(final,key=lambda jet:jet.pt,reverse=True)


def cluster_born_event(hard_event,R=.6):
    """Cluster the two genuine outgoing Born four-vectors."""
    p3=hard_event.p3 if hasattr(hard_event,'p3') else hard_event['p3']
    p4=hard_event.p4 if hasattr(hard_event,'p4') else hard_event['p4']
    return antikt((p3,p4),R=R)


def cluster_longitudinal_shower_tree(tree,R=.6):
    particles=tree.get('particles',[])
    leaves=[p for p in particles if not p.get('daughters')]
    if not leaves or any('four_vector' not in p for p in leaves):
        raise ValueError('shower tree has no leaf four-vectors')
    return antikt([p['four_vector'] for p in leaves],R=R)


def shower_leaf_vectors(event_record,origins=None):
    """Collect only final-state leaves; incoming lines never enter clustering."""
    allowed=None if origins is None else set(origins)
    vectors=[]
    for tree in event_record.get('fsr',[]):
        if allowed is not None and tree.get('origin') not in allowed:continue
        for particle in tree.get('particles',[]):
            if not particle.get('daughters'):
                if 'four_vector' not in particle:
                    raise ValueError('shower leaf lacks four-vector')
                vectors.append(tuple(map(float,particle['four_vector'])))
    return vectors


def cluster_shower_event(event_record,R=.6,origins=None):
    return antikt(shower_leaf_vectors(event_record,origins=origins),R=R)
