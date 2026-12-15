"""Exact massless tree-level QCD helicity weights for 2 -> 2 scattering.

The implementation is deliberately independent of the shower.  It provides
positive, colour-summed squared matrix elements for every physical helicity
assignment.  The two-gluon/two-fermion and four-gluon sectors use the
crossing-symmetric colour-ordered amplitudes of Kunszt, Signer and Trocsanyi,
Nucl. Phys. B411 (1994) 397 (hep-ph/9305239).  Four-fermion amplitudes are
evaluated with explicit massless Dirac currents and exact SU(3) colour sums.

Conventions
-----------
* Physical momenta are ordered p1+p2 -> p3+p4.
* Physical helicities are integers +/-1.
* Results are averaged over the two incoming colours, but NOT over incoming
  helicities.  Final colours and helicities are explicit/summed as requested.
* ``unpolarized_me2`` is averaged over incoming colours and helicities.

The raw helicity construction is normalized at each phase-space point to the
standard spin/colour-averaged Born expression.  This removes harmless overall
phase and generator-normalization conventions, while preserving every
relative helicity and colour-interference weight.  Validation additionally
requires the raw normalization factor to be independent of angle and checks
the longitudinal helicity difference against published polarized Born
functions; pointwise normalization therefore cannot hide an incorrect
helicity pattern.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations, product
import numpy as np

NC = 3


def _gell_mann_generators() -> np.ndarray:
    """Return t^a=lambda^a/2, with Tr(t^a t^b)=delta_ab/2."""
    z = 0.0j
    mats = [
        [[0,1,0],[1,0,0],[0,0,0]],
        [[0,-1j,0],[1j,0,0],[0,0,0]],
        [[1,0,0],[0,-1,0],[0,0,0]],
        [[0,0,1],[0,0,0],[1,0,0]],
        [[0,0,-1j],[0,0,0],[1j,0,0]],
        [[0,0,0],[0,0,1],[0,1,0]],
        [[0,0,0],[0,0,-1j],[0,1j,0]],
        [[1/np.sqrt(3),0,0],[0,1/np.sqrt(3),0],[0,0,-2/np.sqrt(3)]],
    ]
    return 0.5*np.asarray(mats,dtype=complex)


T = _gell_mann_generators()


def physical_momenta(shat: float, costheta: float) -> np.ndarray:
    """Massless CM momenta (E,px,py,pz), ordered 1+2 -> 3+4."""
    e = 0.5*np.sqrt(float(shat))
    c = float(costheta)
    st = np.sqrt(max(0.0,1.0-c*c))
    return np.asarray([
        [e,0,0,e], [e,0,0,-e], [e,e*st,0,e*c], [e,-e*st,0,-e*c]
    ],dtype=float)


def mandelstam(shat: float, costheta: float) -> tuple[float,float,float]:
    s = float(shat); c = float(costheta)
    return s, -0.5*s*(1-c), -0.5*s*(1+c)


def _null_spinors(p: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Factor p_(alpha,dotalpha)=lambda_alpha tilde_lambda_dotalpha.

    Complex square roots make the same routine valid for the negative-energy
    crossed momenta used by an all-outgoing amplitude.
    """
    e,px,py,pz = map(complex,p)
    m = np.asarray([[e+pz,px-1j*py],[px+1j*py,e-pz]],dtype=complex)
    if abs(m[0,0]) >= abs(m[1,1]):
        a = np.sqrt(m[0,0]+0j)
        if abs(a)<1e-15: raise ValueError("degenerate null spinor")
        lam=np.asarray([a,m[1,0]/a],complex)
        til=np.asarray([a,m[0,1]/a],complex)
    else:
        b=np.sqrt(m[1,1]+0j)
        if abs(b)<1e-15: raise ValueError("degenerate null spinor")
        lam=np.asarray([m[0,1]/b,b],complex)
        til=np.asarray([m[1,0]/b,b],complex)
    if not np.allclose(np.outer(lam,til),m,rtol=2e-11,atol=2e-11):
        raise ArithmeticError("null-spinor factorization failed")
    return lam,til


def _brackets(all_outgoing_momenta: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    sp=[_null_spinors(p) for p in all_outgoing_momenta]
    angle=np.zeros((4,4),complex); square=np.zeros((4,4),complex)
    for i,j in product(range(4),repeat=2):
        angle[i,j]=sp[i][0][0]*sp[j][0][1]-sp[i][0][1]*sp[j][0][0]
        square[i,j]=sp[i][1][0]*sp[j][1][1]-sp[i][1][1]*sp[j][1][0]
    return angle,square


@lru_cache(maxsize=1)
def _gggg_colour_gram() -> tuple[tuple[tuple[int,...],...],np.ndarray]:
    orders=tuple((0,)+p for p in permutations((1,2,3)))
    tensors=[]
    for order in orders:
        arr=np.empty((8,8,8,8),complex)
        for colours in product(range(8),repeat=4):
            x=np.eye(3,dtype=complex)
            for leg in order: x=x@T[colours[leg]]
            arr[colours]=np.trace(x)
        tensors.append(arr.reshape(-1))
    c=np.asarray(tensors)
    return orders,c.conj()@c.T


@lru_cache(maxsize=1)
def _qqgg_colour_gram() -> np.ndarray:
    # Structures (Ta Tb)_ij and (Tb Ta)_ij, summed over a,b,i,j.
    c=np.empty((2,8,8,3,3),complex)
    for a,b in product(range(8),repeat=2):
        c[0,a,b]=T[a]@T[b]; c[1,a,b]=T[b]@T[a]
    f=c.reshape(2,-1)
    return f.conj()@f.T


def _all_outgoing(p: np.ndarray, h: tuple[int,int,int,int]) -> tuple[np.ndarray,tuple[int,...]]:
    # Crossing a physical incoming massless state reverses its helicity.
    k=np.asarray([-p[0],-p[1],p[2],p[3]],float)
    return k,(-h[0],-h[1],h[2],h[3])


def _raw_gggg(p: np.ndarray,h: tuple[int,int,int,int]) -> float:
    k,ho=_all_outgoing(p,h)
    if sum(x<0 for x in ho)!=2: return 0.0
    angle,_=_brackets(k)
    neg=[i for i,x in enumerate(ho) if x<0]
    orders,gram=_gggg_colour_gram()
    a=[]
    for order in orders:
        den=1+0j
        for j in range(4): den*=angle[order[j],order[(j+1)%4]]
        a.append(1j*angle[neg[0],neg[1]]**4/den)
    a=np.asarray(a)
    return float(np.real(a.conj()@gram@a)/(8.0**2))


def _primitive_qqgg(order_g: tuple[int,int],q: int,qbar: int,
                    ho: tuple[int,...],angle: np.ndarray) -> complex:
    g1,g2=order_g
    if ho[q]!=-ho[qbar] or ho[g1]!=-ho[g2]: return 0j
    neg_g=g1 if ho[g1]<0 else g2
    if ho[q]>0:
        num=angle[neg_g,q]*angle[neg_g,qbar]**3
    else:
        num=angle[neg_g,q]**3*angle[neg_g,qbar]
    den=angle[g1,g2]*angle[g2,qbar]*angle[qbar,q]*angle[q,g1]
    return -1j*num/den


def _crossed_species(pid: int) -> int:
    return -pid if pid!=21 else 21


def _raw_qqgg(p: np.ndarray,pids: tuple[int,int,int,int],h: tuple[int,int,int,int]) -> float:
    k,ho=_all_outgoing(p,h)
    species=(_crossed_species(pids[0]),_crossed_species(pids[1]),pids[2],pids[3])
    qlegs=[i for i,x in enumerate(species) if x not in (21,) and x>0]
    alegs=[i for i,x in enumerate(species) if x not in (21,) and x<0]
    glegs=[i for i,x in enumerate(species) if x==21]
    if len(qlegs)!=1 or len(alegs)!=1 or len(glegs)!=2: return 0.0
    if abs(species[qlegs[0]])!=abs(species[alegs[0]]): return 0.0
    angle,_=_brackets(k)
    a=np.asarray([
        _primitive_qqgg((glegs[0],glegs[1]),qlegs[0],alegs[0],ho,angle),
        _primitive_qqgg((glegs[1],glegs[0]),qlegs[0],alegs[0],ho,angle),
    ])
    initial_colour_states=np.prod([8 if x==21 else 3 for x in pids[:2]])
    return float(np.real(a.conj()@_qqgg_colour_gram()@a)/initial_colour_states)


# Dirac algebra for the four-fermion sector.
_I2=np.eye(2,dtype=complex); _Z2=np.zeros((2,2),complex)
_sigma=(np.asarray([[0,1],[1,0]],complex),
        np.asarray([[0,-1j],[1j,0]],complex),
        np.asarray([[1,0],[0,-1]],complex))
GAMMA=[np.block([[_I2,_Z2],[_Z2,-_I2]])]
for sgm in _sigma: GAMMA.append(np.block([[_Z2,sgm],[-sgm,_Z2]]))
GAMMA=np.asarray(GAMMA)
METRIC=np.asarray([1,-1,-1,-1],float)


def _chi(p: np.ndarray,h: int) -> np.ndarray:
    _,px,py,pz=p; norm=np.linalg.norm(p[1:])
    th=np.arccos(np.clip(pz/norm,-1,1)); ph=np.arctan2(py,px)
    if h==1:
        return np.asarray([np.cos(th/2),np.exp(1j*ph)*np.sin(th/2)],complex)
    return np.asarray([-np.exp(-1j*ph)*np.sin(th/2),np.cos(th/2)],complex)


def _u(p: np.ndarray,h: int) -> np.ndarray:
    ch=_chi(p,h); return np.sqrt(p[0])*np.r_[ch,h*ch]


def _v(p: np.ndarray,h: int) -> np.ndarray:
    # HELAS/LSZ labels an outgoing antifermion by the helicity of the physical
    # antiparticle state; the corresponding negative-frequency Dirac spinor
    # carries the opposite helicity eigenvalue.  Thus v(p,h)=u(p,-h) up to a
    # harmless phase in the massless limit.
    ch=_chi(p,-h); return np.sqrt(p[0])*np.r_[-h*ch,ch]


def _bar(x: np.ndarray) -> np.ndarray: return x.conj()@GAMMA[0]


def _current(left: np.ndarray,right: np.ndarray) -> np.ndarray:
    return np.asarray([_bar(left)@GAMMA[mu]@right for mu in range(4)])


def _dot_current(a: np.ndarray,b: np.ndarray) -> complex:
    return np.sum(METRIC*a*b)


@lru_cache(maxsize=None)
def _fourq_colour_tensors(kind: str) -> tuple[np.ndarray,...]:
    arrays=[]
    if kind=="qq":
        for exchange in (False,True):
            c=np.zeros((3,3,3,3),complex)
            for i1,i2,i3,i4,a in product(range(3),range(3),range(3),range(3),range(8)):
                c[i1,i2,i3,i4]+=T[a,i3 if not exchange else i4,i1]*T[a,i4 if not exchange else i3,i2]
            arrays.append(c)
    elif kind=="qbarq":
        # Indices are fundamental labels for q1, anti2, q3, anti4.
        ct=np.zeros((3,3,3,3),complex); cs=np.zeros_like(ct)
        for i1,j2,i3,j4,a in product(range(3),range(3),range(3),range(3),range(8)):
            ct[i1,j2,i3,j4]+=T[a,i3,i1]*T[a,j2,j4]
            cs[i1,j2,i3,j4]+=T[a,j2,i1]*T[a,i3,j4]
        arrays=[ct,cs]
    else: raise ValueError(kind)
    return tuple(arrays)


def _raw_fourq(p: np.ndarray,pids: tuple[int,int,int,int],h: tuple[int,int,int,int]) -> float:
    s=(p[0]+p[1])@np.diag(METRIC)@(p[0]+p[1])
    t=(p[0]-p[2])@np.diag(METRIC)@(p[0]-p[2])
    u=(p[0]-p[3])@np.diag(METRIC)@(p[0]-p[3])
    a,b,c,d=pids
    if a>0 and b>0 and c>0 and d>0:
        ut=[_u(p[i],h[i]) for i in range(4)]
        mt=_dot_current(_current(ut[2],ut[0]),_current(ut[3],ut[1]))/t
        if abs(a)!=abs(b):
            if c!=a or d!=b: return 0.0
            colour=_fourq_colour_tensors("qq")[0]
            return float(np.sum(np.abs(mt*colour)**2)/9)
        if not (c==a and d==a): return 0.0
        mu=_dot_current(_current(ut[3],ut[0]),_current(ut[2],ut[1]))/u
        ct,cu=_fourq_colour_tensors("qq")
        return float(np.sum(np.abs(mt*ct-mu*cu)**2)/9)
    if a<0 and b<0 and c<0 and d<0:
        # Charge conjugation leaves the squared helicity weights unchanged.
        return _raw_fourq(p,tuple(-x for x in pids),h)
    # Canonical q + anti-q -> q + anti-q.  Other beam order is handled by
    # swapping both incoming and outgoing labels before this call.
    if a>0 and b<0 and c>0 and d<0:
        us=[_u(p[0],h[0]),_v(p[1],h[1]),_u(p[2],h[2]),_v(p[3],h[3])]
        ct,cs=_fourq_colour_tensors("qbarq")
        amps=[]
        if c==a and d==b:
            mt=_dot_current(_current(us[2],us[0]),_current(us[1],us[3]))/t
            amps.append(mt*ct)
        if abs(a)==abs(b) and abs(c)==abs(d):
            ms=_dot_current(_current(us[1],us[0]),_current(us[2],us[3]))/s
            amps.append(ms*cs)
        if not amps: return 0.0
        # The annihilation and scattering Wick contractions carry a relative
        # minus sign in the all-fermion amplitude (the QCD analogue of Bhabha
        # scattering).  ``amps`` is ordered [t,s] when both are present.
        total=amps[0] if len(amps)==1 else amps[0]-amps[1]
        return float(np.sum(np.abs(total)**2)/9)
    return 0.0


def channel_name(pids: tuple[int,int,int,int]) -> str:
    a,b,c,d=pids
    if all(abs(x)!=21 for x in pids):
        if a*b>0:
            return "qq_same" if abs(a)==abs(b) else "qq_distinct"
        if c*d<0 and abs(c)==abs(d):
            return "qbarq_same" if abs(a)==abs(b)==abs(c) else "qbarq_annihilation"
        return "qbarq_elastic"
    ngin=sum(x==21 for x in (a,b)); ngout=sum(x==21 for x in (c,d))
    if ngin==2 and ngout==2: return "gg_to_gg"
    if ngin==0 and ngout==2: return "qbarq_to_gg"
    if ngin==2 and ngout==0: return "gg_to_qbarq"
    if ngin==1 and ngout==1: return "qg_to_qg"
    raise ValueError(f"not a QCD 2->2 channel: {pids}")


def unpolarized_me2(pids: tuple[int,int,int,int],s: float,t: float,u: float,
                    alpha_s: float=1/(4*np.pi)) -> float:
    """Standard spin/colour averaged Born |M|^2 for ordered final labels."""
    g4=(4*np.pi*alpha_s)**2; name=channel_name(pids)
    if name=="qq_distinct": f=4/9*(s*s+u*u)/(t*t)
    elif name=="qq_same": f=4/9*((s*s+u*u)/t**2+(s*s+t*t)/u**2)-8/27*s*s/(t*u)
    elif name=="qbarq_annihilation": f=4/9*(t*t+u*u)/s**2
    elif name=="qbarq_elastic": f=4/9*(s*s+u*u)/t**2
    elif name=="qbarq_same": f=4/9*((s*s+u*u)/t**2+(t*t+u*u)/s**2)-8/27*u*u/(s*t)
    elif name=="qbarq_to_gg": f=32/27*(t*t+u*u)/(t*u)-8/3*(t*t+u*u)/s**2
    elif name=="gg_to_qbarq": f=1/6*(t*t+u*u)/(t*u)-3/8*(t*t+u*u)/s**2
    elif name=="qg_to_qg": f=(s*s+u*u)*(1/t**2-4/(9*s*u))
    elif name=="gg_to_gg": f=9/2*(3-s*u/t**2-s*t/u**2-t*u/s**2)
    else: raise AssertionError(name)
    return float(g4*f)


# A fixed-helicity Born contribution is a squared amplitude and therefore
# cannot be physically negative.  Closed-form U +/- Delta U expressions can
# nevertheless produce a tiny negative number when two nearly equal floating-
# point values cancel.  Keep that numerical repair explicit and fail closed on
# anything larger: a blanket max(0, value) would conceal a sign, channel, or
# off-diagonal-convention error.
ME2_ROUNDOFF_RTOL = 5e-13


def checked_nonnegative_me2(value, scale, *, context: str = "fixed-helicity Born weight"):
    """Return ``value`` with only roundoff-sized negatives set to zero.

    ``scale`` must bound the natural magnitude of the terms whose cancellation
    formed ``value`` (for U +/- Delta U we use |U|+|Delta U|).  Scalars and
    NumPy arrays are supported so the exact same guard is used in candidate
    integration and in individual quantum-number draws.
    """
    candidate = np.asarray(value, dtype=float)
    natural = np.asarray(scale, dtype=float)
    try:
        candidate, natural = np.broadcast_arrays(candidate, natural)
    except ValueError as exc:
        raise ValueError("value and scale are not broadcast-compatible") from exc
    if np.any(~np.isfinite(candidate)) or np.any(~np.isfinite(natural)):
        raise ArithmeticError(f"nonfinite {context}")
    if np.any(natural < 0):
        raise ValueError("matrix-element scale must be nonnegative")
    tolerance = ME2_ROUNDOFF_RTOL * np.maximum(natural, np.finfo(float).tiny)
    bad = candidate < -tolerance
    if np.any(bad):
        minimum = float(np.min(candidate[bad]))
        worst_ratio = float(np.max((-candidate[bad]) / np.maximum(natural[bad], np.finfo(float).tiny)))
        raise ArithmeticError(
            f"negative {context}: minimum={minimum:.17g}, "
            f"max_relative_negative={worst_ratio:.6e}, "
            f"allowed_relative_roundoff={ME2_ROUNDOFF_RTOL:.6e}"
        )
    repaired = np.where(candidate < 0.0, 0.0, candidate)
    return float(repaired) if repaired.ndim == 0 else repaired


def _canonicalize(p: np.ndarray,pids: tuple[int,...],h: tuple[int,...]):
    # Four-fermion qbar+q initial states are converted to q+qbar, including
    # the corresponding final-state swap so that t continues to mean 1->3.
    if all(x!=21 for x in pids) and pids[0]<0<pids[1]:
        order=(1,0,3,2)
        return p[list(order)],tuple(pids[i] for i in order),tuple(h[i] for i in order)
    # qg with a gluon in beam 1 is converted to qg by the same 1<->2,3<->4
    # relabeling.  This maps t<->t and only changes the azimuth convention.
    if pids[0]==21 and pids[1]!=21:
        order=(1,0,3,2)
        return p[list(order)],tuple(pids[i] for i in order),tuple(h[i] for i in order)
    return p,pids,h


def raw_helicity_me2(pids: tuple[int,int,int,int],h: tuple[int,int,int,int],
                     s: float,t: float,u: float) -> float:
    p=physical_momenta(s,1+2*t/s)
    p,pids,h=_canonicalize(p,pids,h)
    if sum(x==21 for x in pids)==4: return _raw_gggg(p,h)
    if sum(x==21 for x in pids)==2: return _raw_qqgg(p,pids,h)
    return _raw_fourq(p,pids,h)


def helicity_table(pids: tuple[int,int,int,int],s: float,t: float,u: float,
                   alpha_s: float) -> dict[tuple[int,int,int,int],float]:
    """Return positive fixed-helicity weights normalized to the Born result."""
    raw={h:raw_helicity_me2(pids,h,s,t,u) for h in product((1,-1),repeat=4)}
    raw_unpol=sum(raw.values())/4
    target=unpolarized_me2(pids,s,t,u,alpha_s)
    if not raw_unpol>0: raise ArithmeticError(f"zero raw amplitude for {pids}")
    if not target>0: raise ArithmeticError(f"nonpositive Born normalization for {pids}")
    scale=target/raw_unpol
    scaled={h:checked_nonnegative_me2(
        w*scale, target,
        context=f"fixed-helicity table entry pids={pids}, helicities={h}")
        for h,w in raw.items()}
    # Squaring a spinor amplitude that is analytically zero can leave a tiny
    # *positive* floating-point residue (observed below 9e-36 of the Born
    # result on the full accepted angular support).  The signed guard above
    # cannot identify that case, so retain the launch code's much looser 1e-24
    # zero-cleanup threshold.  A dense old/new support scan certifies that no
    # physical table entry lies near this threshold.
    out={h:value for h,value in scaled.items() if value>1e-24*target}
    return out


def initial_helicity_sums(table: dict[tuple[int,...],float]) -> dict[tuple[int,int],float]:
    return {(h1,h2):sum(w for h,w in table.items() if h[:2]==(h1,h2))
            for h1,h2 in product((1,-1),repeat=2)}


def unpolarized_and_delta_from_table(table: dict[tuple[int,...],float]) -> tuple[float,float]:
    sums=initial_helicity_sums(table)
    unp=sum(sums.values())/4
    pol=sum(h1*h2*w for (h1,h2),w in sums.items())/4
    return float(unp),float(pol)
