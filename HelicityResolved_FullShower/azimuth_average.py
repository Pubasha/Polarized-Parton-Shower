"""Unbiased randomized global-azimuth averaging for ISR-descended leaves."""
from __future__ import annotations

import numpy as np

from jet_clustering import antikt


def leaf_vectors_and_isr_mask(record):
    vectors=[];isr=[]
    for tree in record.get("fsr",[]):
        rotate=tree.get("origin")=="ISR_sister"
        for particle in tree.get("particles",[]):
            if not particle.get("daughters"):
                vectors.append(tuple(map(float,particle["four_vector"])))
                isr.append(rotate)
    if not vectors:raise ValueError("event record has no final leaves")
    return np.asarray(vectors,dtype=float),np.asarray(isr,dtype=bool)


def randomized_angles(offset,m):
    """Randomly shifted lattice; offset must be uniform on [0,1)."""
    if int(m)!=m or m<1:raise ValueError("azimuth sample count must be positive")
    if not 0<=offset<1:raise ValueError("azimuth offset must lie in [0,1)")
    return 2*np.pi*(np.arange(int(m),dtype=float)+offset)/int(m)


def cluster_global_isr_rotations(record,offset,m,*,R=.6):
    """Keep hard-FSR leaves fixed and rotate all ISR descendants together."""
    vectors,mask=leaf_vectors_and_isr_mask(record)
    x=vectors[mask,1].copy();y=vectors[mask,2].copy()
    result=[]
    for phi in randomized_angles(offset,m):
        rotated=vectors.copy();c=np.cos(phi);s=np.sin(phi)
        rotated[mask,1]=c*x-s*y;rotated[mask,2]=s*x+c*y
        result.append(antikt(rotated,R=R))
    return result


def randomized_lattice_average(function,offset,m):
    """Small generic helper used by the independent unbiasedness regression."""
    return np.mean([function(phi) for phi in randomized_angles(offset,m)],axis=0)
