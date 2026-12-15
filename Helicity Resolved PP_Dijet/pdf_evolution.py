"""Positive fixed-helicity space-like DGLAP table for hard sampling and ISR.

The table evolves cell-integrated rho=x*f masses with a column-conservative
Markov generator.  It is the same mathematical construction used in the
validated ISR closure calculation, reimplemented here so that a hard event can
query f_i^h(x,Q) and then be evolved backward conditionally.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from kernels import PIDS, channel_exists, helicity_real


def logit_edges(n: int = 181, xmin: float = 1.0e-5) -> np.ndarray:
    t = np.linspace(np.log(xmin/(1-xmin)), np.log(.999/.001), n)
    return np.r_[1/(1+np.exp(-t)), 1.0]


def z_quadrature(n: int, eps: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.log(eps/(1-eps))
    u, w = np.polynomial.legendre.leggauss(n)
    u, w = -a*u, -a*w
    z = 1/(1+np.exp(-u))
    return z, w*z*(1-z)


@dataclass
class HelicityPDFTable:
    edges: np.ndarray
    times: np.ndarray
    masses: np.ndarray
    q0: float
    alpha0: float
    beta0: float
    states: tuple
    operator: sparse.csr_matrix

    def __post_init__(self):
        self.x = 0.5*(self.edges[:-1]+self.edges[1:])
        self.dx = np.diff(self.edges)
        self.nx = len(self.x)
        self.state_index = {state:i for i,state in enumerate(self.states)}
        self.sink = len(self.states)*self.nx
        self._logx=np.log(self.x)
        self._rho_grid=self.masses[:,:self.sink].reshape(
            len(self.times),len(self.states),self.nx)/self.dx[None,None,:]

    def x_reconstruction(self,x):
        """Convex log-x reconstruction with rho(1)=0; no signed-PDF clipping."""
        lx=np.log(np.asarray(x,float));k=np.clip(np.searchsorted(self._logx,lx)-1,0,self.nx-2)
        a=np.clip((lx-self._logx[k])/(self._logx[k+1]-self._logx[k]),0.,1.)
        taper=np.where(lx>self._logx[-1],np.maximum(0.,lx/self._logx[-1]),1.)
        return k,a,taper

    def rho_history(self,x,state_indices=None):
        k,a,taper=self.x_reconstruction(x)
        indices=np.arange(len(self.states)) if state_indices is None else np.asarray(state_indices)
        if np.ndim(k):indices=indices[:,None];k=k[None,:]
        return ((1-a)*self._rho_grid[:,indices,k]+a*self._rho_grid[:,indices,k+1])*taper

    def tau(self, q):
        q = np.asarray(q, dtype=float)
        return 2/self.beta0*np.log1p(
            self.beta0*self.alpha0/(4*np.pi)*np.log((q/self.q0)**2)
        )

    def q_from_tau(self, tau):
        tau = np.asarray(tau, dtype=float)
        log_ratio = 4*np.pi/(self.beta0*self.alpha0)*np.expm1(self.beta0*tau/2)
        return self.q0*np.exp(0.5*log_ratio)

    def alpha_s(self, q):
        return self.alpha0/(1+self.beta0*self.alpha0/(4*np.pi)*np.log((q/self.q0)**2))

    def mass_vector_at_tau(self, tau: float) -> np.ndarray:
        if tau < self.times[0]-1e-14 or tau > self.times[-1]+1e-14:
            raise ValueError("scale outside PDF table")
        k = int(np.clip(np.searchsorted(self.times, tau)-1, 0, len(self.times)-2))
        a = (tau-self.times[k])/(self.times[k+1]-self.times[k])
        return (1-a)*self.masses[k] + a*self.masses[k+1]

    def density(self, pid: int, helicity: int, x, q, proton_helicity: int = 1):
        """Return f_i^h for a proton of helicity H.

        The stored +/- labels are relative to a positive-helicity proton.
        Parity maps a negative-helicity proton to stored helicity H*h.
        """
        if proton_helicity not in (-1,1) or helicity not in (-1,1):
            raise ValueError("helicities must be +/-1")
        return self.density_many(pid,helicity,x,q,proton_helicity)

    def density_many(self,pid:int,helicity:int,x,q,proton_helicity:int=1):
        """Vectorized bilinear interpolation for hard phase-space candidates."""
        xx,qq=np.broadcast_arrays(np.asarray(x,float),np.asarray(q,float))
        result=np.zeros_like(xx)
        scale_valid=qq>=self.q0
        tau_all=np.full_like(qq,np.inf)
        tau_all[scale_valid]=self.tau(qq[scale_valid])
        valid=(xx>=self.edges[0])&(xx<1)&scale_valid&(
            tau_all<=self.times[-1]+1e-13
        )
        if not np.any(valid):return result
        stored_h=proton_helicity*helicity
        state=self.state_index[(int(pid),int(stored_h))]
        tau=tau_all[valid]
        kt=np.clip(np.searchsorted(self.times,tau)-1,0,len(self.times)-2)
        at=(tau-self.times[kt])/(self.times[kt+1]-self.times[kt])
        kx,ax,taper=self.x_reconstruction(xx[valid]);rho=self._rho_grid
        v00=rho[kt,state,kx];v01=rho[kt,state,kx+1]
        v10=rho[kt+1,state,kx];v11=rho[kt+1,state,kx+1]
        v0=(1-ax)*v00+ax*v01;v1=(1-ax)*v10+ax*v11
        result[valid]=((1-at)*v0+at*v1)*taper/xx[valid]
        return result

    def unpolarized_and_polarized(self, pid: int, x, q):
        plus = self.density(pid,1,x,q,1)
        minus = self.density(pid,-1,x,q,1)
        return plus+minus, plus-minus


def _load_boundary(boundary_path: Path, edges: np.ndarray):
    data = np.load(boundary_path)
    pids = tuple(int(v) for v in data['pids'])
    if pids != PIDS:
        raise ValueError("unexpected boundary flavor order")
    x = 0.5*(edges[:-1]+edges[1:])
    xf = np.array([np.interp(x,data['x'],row) for row in data['xf']])
    xd = np.array([np.interp(x,data['x'],row) for row in data['xdelta']])
    if np.any(xf < 0) or np.any(np.abs(xd) > xf+1e-12):
        raise ValueError("boundary does not define positive fixed-helicity PDFs")
    states = tuple((pid,h) for pid in PIDS for h in (1,-1))
    f = []
    for j,pid in enumerate(PIDS):
        f.extend([(xf[j]+xd[j])/(2*x), (xf[j]-xd[j])/(2*x)])
    return states, np.asarray(f), float(data['q0']), float(data['alpha0'])


def build_pdf_table(
    boundary_path: Path,
    *,
    qmax: float = 100.0,
    nx: int = 181,
    nz: int = 192,
    nt: int = 257,
    eps: float = 1.0e-5,
) -> HelicityPDFTable:
    edges = logit_edges(nx)
    x = 0.5*(edges[:-1]+edges[1:])
    dx = np.diff(edges)
    states, boundary, q0, alpha0 = _load_boundary(Path(boundary_path), edges)
    z,w = z_quadrature(nz,eps)
    nstate, ncell = len(states), len(x)
    sink = nstate*ncell
    dim = sink+1
    rows=[]; cols=[]; values=[]
    for jp,(parent,hp) in enumerate(states):
        for ic,(child,hc) in enumerate(states):
            if not channel_exists(child,parent):
                continue
            rate = w*z*helicity_real(child,hc,parent,hp,z)
            if not np.any(rate>0):
                continue
            for cell,xp in enumerate(x):
                y=xp*z
                hi=np.searchsorted(x,y)
                below=hi==0
                column=jp*ncell+cell
                if np.any(below):
                    rows.append(np.array([sink],np.int32))
                    cols.append(np.array([column],np.int32))
                    values.append(np.array([np.sum(rate[below])]))
                ok=~below
                lo=hi[ok]-1
                frac=(y[ok]-x[lo])/(x[hi[ok]]-x[lo])
                rr=np.r_[ic*ncell+lo,ic*ncell+hi[ok]]
                vv=np.r_[rate[ok]*(1-frac),rate[ok]*frac]
                keep=(rr!=column)&(vv>0)
                rows.append(rr[keep].astype(np.int32))
                cols.append(np.full(np.count_nonzero(keep),column,np.int32))
                values.append(vv[keep])
    gain=sparse.coo_matrix(
        (np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
        shape=(dim,dim),
    ).tocsr()
    gain.sum_duplicates(); gain.eliminate_zeros()
    exit_rates=np.asarray(gain.sum(axis=0)).ravel()
    operator=(gain-sparse.diags(exit_rates)).tocsr()
    p0=np.r_[(boundary*x*dx).ravel(),0.0]
    beta0=11-2*3/3
    tau_max=2/beta0*np.log1p(beta0*alpha0/(4*np.pi)*np.log((qmax/q0)**2))
    times=np.linspace(0,tau_max,nt)
    masses=expm_multiply(operator,p0,start=0,stop=tau_max,num=nt)
    if np.min(masses)<-2e-13:
        raise RuntimeError("negative fixed-helicity evolved mass")
    masses=np.maximum(masses,0)
    np.testing.assert_allclose(masses.sum(axis=1),p0.sum(),rtol=3e-11,atol=3e-13)
    return HelicityPDFTable(edges,times,masses,q0,alpha0,beta0,states,operator)
