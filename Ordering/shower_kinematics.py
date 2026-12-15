"""Angular four-vector maps for the helicity-resolved DGLAP shower.

The final-state construction implements Eqs. (8) and (14) of the
supplemental material of arXiv:2012.06582.  It is intentionally the same
leading-power DGLAP map used there.  The daughter energy fractions represent
the conserved large light-cone component and their transverse momenta cancel
relative to the parent direction.  The small light-cone component is not
constrained.  Thus the two on-shell daughters have a non-zero invariant mass
and their four-vector sum is not the original massless parent four-vector.
This is deliberate: enforcing exact four-momentum conservation would select a
particular recoil prescription and change power-suppressed terms.

ISR instead uses beam light-cone coordinates: large momentum and beam
transverse momentum are conserved exactly, and the small component is not.
The emitted transverse kick is beam referenced; inherited ancestor momentum
is added, never multiplied by the next inverse longitudinal fraction.
The kinematic map is independent of helicity; the branching kernels are not.
"""
from __future__ import annotations

import math
import numpy as np


def _unit(vector) -> np.ndarray:
    value=np.asarray(vector,dtype=float)
    norm=float(np.linalg.norm(value))
    if norm<=0:raise ValueError("direction vector must be non-zero")
    return value/norm


def transverse_basis(axis) -> tuple[np.ndarray,np.ndarray]:
    """Return a deterministic right-handed basis transverse to ``axis``.

    The paper orthogonalizes a random reference vector and then samples a
    flat azimuth.  A deterministic reference plus the same flat azimuth is
    statistically identical and makes event-level validation reproducible.
    """
    n=_unit(axis)
    reference=np.array((0.,0.,1.)) if abs(n[2])<.9 else np.array((1.,0.,0.))
    e1=_unit(reference-np.dot(reference,n)*n)
    e2=np.cross(n,e1)
    return e1,_unit(e2)


def direction_about_axis(axis,theta:float,phi:float) -> np.ndarray:
    n=_unit(axis);e1,e2=transverse_basis(n)
    transverse=math.cos(phi)*e1+math.sin(phi)*e2
    return _unit(math.cos(theta)*n+math.sin(theta)*transverse)


def paper_daughter_angles(z:float,theta:float) -> tuple[float,float]:
    """Angles of daughters with fractions ``z`` and ``1-z`` to the parent."""
    z=float(z);theta=float(theta)
    if not 0<z<1:raise ValueError("z must lie strictly between zero and one")
    if not 0<=theta<math.pi:raise ValueError("opening angle must be in [0,pi)")
    cosine=math.cos(theta)
    denominator=math.sqrt(max(0.,1-2*z*(1-z)*(1-cosine)))
    c1=(z+(1-z)*cosine)/denominator
    theta1=math.acos(float(np.clip(c1,-1.,1.)))
    theta2=max(0.,theta-theta1)
    return theta1,theta2


def angle_from_ordering_scale(q:float,reference_energy:float) -> float:
    """Invert q = E_ref tan(theta/2), the angular variable of the paper."""
    if q<0 or reference_energy<=0:raise ValueError("invalid angular scale")
    return 2*math.atan(float(q)/float(reference_energy))


def four_vector(energy:float,direction) -> tuple[float,float,float,float]:
    n=_unit(direction);energy=float(energy)
    if energy<0:raise ValueError("energy must be non-negative")
    return (energy,energy*n[0],energy*n[1],energy*n[2])


def paper_fsr_split(parent,z:float,theta:float,phi:float):
    """Split a massless parent using the published spherical DGLAP map.

    Returns ``(p1,p2,diagnostics)``.  Daughter 1 carries fraction ``z``.
    """
    p=np.asarray(parent,dtype=float)
    if p.shape!=(4,) or p[0]<=0:raise ValueError("parent must be a positive four-vector")
    axis=_unit(p[1:]);theta1,theta2=paper_daughter_angles(z,theta)
    e1,e2=transverse_basis(axis)
    transverse=math.cos(phi)*e1+math.sin(phi)*e2
    d1=_unit(math.cos(theta1)*axis+math.sin(theta1)*transverse)
    d2=_unit(math.cos(theta2)*axis-math.sin(theta2)*transverse)
    child1=four_vector(z*p[0],d1);child2=four_vector((1-z)*p[0],d2)
    total=np.asarray(child1)+np.asarray(child2)
    expected_spatial=p[0]*math.sqrt(max(0.,1-2*z*(1-z)*(1-math.cos(theta))))
    diagnostics=dict(theta1=theta1,theta2=theta2,opening_angle=theta,
        energy_residual=float(total[0]-p[0]),
        local_transverse_residual=float(np.linalg.norm(total[1:]-np.dot(total[1:],axis)*axis)),
        longitudinal_momentum_deficit=float(p[0]-expected_spatial),
        pair_mass2=float(total[0]**2-np.dot(total[1:],total[1:])))
    return child1,child2,diagnostics


def paper_isr_split(child,z:float,theta:float,phi:float):
    """Algebraic inverse of spherical FSR, NOT the production ISR map.

    E_a=E_b/z, n_c=cos(theta)n_b+sin(theta)e_phi, and
    n_a=[z*n_b+(1-z)*n_c]/|z*n_b+(1-z)*n_c|.
    Hence E_a=E_b+E_c and (p_b+p_c)_perp-to-a=0 exactly. The
    longitudinal deficit is parallel to a and O(E_a*theta**2), just as in
    FSR. Iterating this energy/angle inversion in backward beam evolution
    can amplify inherited transverse momentum by 1/z. Production uses
    beam_lightcone_isr_split and its beam-referenced transverse kicks.
    """
    child=np.asarray(child,float)
    if child.shape!=(4,) or child[0]<=0 or not 0<z<1:
        raise ValueError('positive child energy and 0<z<1 are required')
    if not 0<=theta<math.pi:raise ValueError('opening angle outside [0,pi)')
    energy=child[0]/z;nb=_unit(child[1:])
    nc=direction_about_axis(nb,theta,phi)
    weighted=z*nb+(1-z)*nc;norm=float(np.linalg.norm(weighted))
    na=_unit(weighted)
    parent=four_vector(energy,na);sister=four_vector((1-z)*energy,nc)
    total=child+np.asarray(sister)
    transverse=total[1:]-np.dot(total[1:],na)*na
    tchild,tsister=paper_daughter_angles(z,theta)
    return parent,sister,dict(theta=float(theta),theta_child=tchild,
        theta_sister=tsister,phi=float(phi),energy_residual=float(total[0]-energy),
        local_transverse_residual=float(np.linalg.norm(transverse)),
        longitudinal_momentum_deficit=energy*(1-norm))


def leading_power_isr_sister(*,beam:int,parent_energy:float,z:float,q:float,phi:float):
    """Single-vertex teaching helper with a beam-collinear hard child.

    The supplied parent energy fixes the energy of a beam-collinear hard
    child. The reconstructed ancestor is generally not beam-collinear.
    """
    if beam not in (1,2):raise ValueError('beam must be 1 or 2')
    child=four_vector(z*parent_energy,(0.,0.,1. if beam==1 else -1.))
    parent,sister,diagnostics=beam_lightcone_isr_split(child,z,q,phi,beam=beam)
    return sister,dict(**diagnostics,parent_p=parent,child_p=child)


def beam_lightcone_isr_split(child,z:float,q:float,phi:float,*,beam:int):
    """Conserve p^+_beam and pT at fixed hard-side child b in a -> b+c.

    P_a=P_b/z, P_c=(1-z)P_a, k_cT=2(1-z)q e_phi and
    k_aT=k_bT+k_cT. Here q=(P_a/2)tan(theta_c,beam/2) is an
    angular prescription, NOT a virtuality or parent-relative q_perp.
    Each on-shell p^- is kT^2/P; their mismatch is deliberately retained.
    The relative light-cone transverse vector is rT=k_bT-z*k_aT.
    Its squared magnitude is the invariant entering the splitting mass
    identity. Unlike beam k_cT, it includes the inherited child momentum.
    """
    b=np.asarray(child,float)
    if b.shape!=(4,) or b[0]<=0 or not 0<z<1 or q<0 or beam not in (1,2):
        raise ValueError('invalid beam-light-cone splitting input')
    sign=1. if beam==1 else -1.;Pb=float(b[0]+sign*b[3]);Pa=Pb/z;Pc=(1-z)*Pa
    if Pb<=0:raise ValueError('nonpositive large beam light-cone component')
    kc=2*(1-z)*q*np.array((math.cos(phi),math.sin(phi)));ka=b[1:3]+kc
    def on_shell(P,k):
        minus=float(k@k)/P
        return (float(.5*(P+minus)),float(k[0]),float(k[1]),float(sign*.5*(P-minus)))
    a=np.asarray(on_shell(Pa,ka));c=np.asarray(on_shell(Pc,kc));relative=b[1:3]-z*ka
    residual=b+c-a;delta=float(relative@relative/(z*(1-z)*Pa))
    return tuple(a),tuple(c),dict(theta=2*math.atan(2*q/Pa),phi=float(phi),
        large_lightcone_residual=float(residual[0]+sign*residual[3]),
        transverse_residual=float(np.linalg.norm(residual[1:3])),
        small_lightcone_deficit=delta,q_perp=float(np.linalg.norm(relative)),
        relative_transverse=relative.tolist(),sister_beam_pt=float(np.linalg.norm(kc)),
        energy_residual=float(residual[0]))
