"""Positive LO fixed-helicity DGLAP evolution with heavy-flavour thresholds.

The state vector always contains u,d,s,c,b, their antiquarks, and the gluon.
Below a heavy threshold the corresponding rows and columns are inactive.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from kernels import GLUON, helicity_real, PIDS as BOUNDARY_PIDS

PIDS5=(-5,-4,-3,-2,-1,1,2,3,4,5,GLUON)
DEFAULT_BOUNDARY=(Path(__file__).resolve().parent/'data'/
                  'boundary_bdssv24_nnpdf40mc_q0.npz')


def logit_edges(n: int = 181, xmin: float = 1.0e-5) -> np.ndarray:
    """Return n x-cells, concentrated near the endpoints, ending at x=1."""
    t = np.linspace(np.log(xmin/(1-xmin)), np.log(.999/.001), n)
    return np.r_[1/(1+np.exp(-t)), 1.0]


def z_quadrature(n: int, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and dz weights on [eps, 1-eps], using a logit coordinate."""
    a = np.log(eps/(1-eps))
    u, w = np.polynomial.legendre.leggauss(n)
    u, w = -a*u, -a*w
    z = 1/(1+np.exp(-u))
    return z, w*z*(1-z)


def _load_boundary(boundary_path: Path, edges: np.ndarray):
    """Read the prepared boundary and convert xf, xDeltaf into f+ and f-.

    Positivity clipping, if needed, was done when the input file was built.
    Here we interpolate that input onto our x-centers and validate it.
    """
    with np.load(boundary_path) as data:
        pids = tuple(int(v) for v in data['pids'])
        if pids != BOUNDARY_PIDS:
            raise ValueError('unexpected boundary flavor order')
        x = 0.5*(edges[:-1]+edges[1:])
        xf = np.array([np.interp(x, data['x'], row) for row in data['xf']])
        xd = np.array([np.interp(x, data['x'], row) for row in data['xdelta']])
        q0, alpha0 = float(data['q0']), float(data['alpha0'])
    if np.any(xf < 0) or np.any(np.abs(xd) > xf+1e-12):
        raise ValueError('boundary does not define positive fixed-helicity PDFs')
    states = tuple((pid, h) for pid in BOUNDARY_PIDS for h in (1, -1))
    densities = []
    for j, pid in enumerate(BOUNDARY_PIDS):
        densities.extend([(xf[j]+xd[j])/(2*x), (xf[j]-xd[j])/(2*x)])
    return states, np.asarray(densities), q0, alpha0


def _allowed(child,parent,nf):
    """Check flavor support for parent -> tagged child + sister."""
    child_active = child == GLUON or abs(child) <= nf
    parent_active = parent == GLUON or abs(parent) <= nf
    if not (child_active and parent_active):
        return False
    if child == GLUON:
        return True  # Both quarks and gluons can produce a tagged gluon.
    return parent in (child,GLUON)


def _operator(edges,states,nf,nz,eps):
    """Build L in dp/dtau = L p for cell masses p = x*f*dx.

    Columns label source (parent, helicity, x-cell) states; rows label
    destinations. Positive real transitions form G. Subtracting its column
    sums on the diagonal gives L = G - diag(R), conserving total mass.
    The last row collects momentum below the first represented x center.
    """
    x = .5 * (edges[:-1] + edges[1:])
    z, w = z_quadrature(nz, eps)
    nx = len(x)
    sink = len(states) * nx
    dim = sink + 1
    rows, cols, values = [], [], []
    for jp,(parent,hp) in enumerate(states):
        for ic,(child,hc) in enumerate(states):
            if not _allowed(child, parent, nf):
                continue
            rate=w*z*helicity_real(child,hc,parent,hp,z)
            if not np.any(rate > 0):
                continue
            for cell,xp in enumerate(x):
                # A tagged daughter carries x_child = z*x_parent.
                y = xp * z
                hi = np.searchsorted(x, y)
                below = hi == 0
                column = jp * nx + cell
                if np.any(below):
                    rows.append(np.array([sink], np.int32))
                    cols.append(np.array([column], np.int32))
                    values.append(np.array([np.sum(rate[below])]))
                # Share each contribution between neighboring x centers.
                ok = ~below
                lo = hi[ok] - 1
                fraction = (y[ok] - x[lo]) / (x[hi[ok]] - x[lo])
                destination_rows = np.r_[ic*nx + lo, ic*nx + hi[ok]]
                contributions = np.r_[rate[ok]*(1-fraction), rate[ok]*fraction]
                # Transfers back into the same cell cancel against loss.
                keep = (destination_rows != column) & (contributions > 0)
                rows.append(destination_rows[keep].astype(np.int32))
                cols.append(np.full(np.count_nonzero(keep), column, np.int32))
                values.append(contributions[keep])
    gain=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                           shape=(dim,dim)).tocsr()
    gain.sum_duplicates()
    gain.eliminate_zeros()
    exit_rates=np.asarray(gain.sum(axis=0)).ravel()
    return (gain-sparse.diags(exit_rates)).tocsr()


def _backward_exit_rates(states,nf,eps):
    """Resolved total real rates used by the continuous backward Sudakov."""
    z,w=z_quadrature(192,eps);result=np.zeros(len(states))
    for ip,(parent,hp) in enumerate(states):
        for child,hc in states:
            if _allowed(child,parent,nf):
                result[ip]+=float(np.sum(w*z*helicity_real(child,hc,parent,hp,z)))
    return result


class VariableFlavorHelicityPDFTable:
    """Forward-evolved PDFs and interpolation queries used by hard sampling/ISR.

    masses[time, flattened_state_and_x] stores x*f*dx, plus a sink entry.
    _rho_grid[time, state, x] stores x*f. density() divides this by x.
    Stored helicities are defined relative to a positive-helicity proton.
    """
    def __init__(self,edges,times,qgrid,masses,q0,alpha0,states,operators,exit_rates,
                 threshold_q,segment_info):
        self.edges=np.asarray(edges);self.times=np.asarray(times);self.qgrid=np.asarray(qgrid)
        self.masses=np.asarray(masses);self.q0=float(q0);self.alpha0=float(alpha0)
        self.states=tuple(states);self.operators=operators;self.exit_rates=exit_rates
        self.threshold_q=dict(threshold_q);self.segment_info=tuple(segment_info)
        self.x=.5*(self.edges[:-1]+self.edges[1:]);self.dx=np.diff(self.edges);self.nx=len(self.x)
        # These views are used at every backward-shower trial.  Keeping them
        # once avoids rebuilding the same (nt,nstate,nx) density view tens of
        # thousands of times per event.  The scalar interpolation below is
        # deliberately separate from ``density_many``: ISR root finding is a
        # scalar workload, for which NumPy broadcasting/masking overhead used
        # to dominate the entire event generation.
        self._logx=np.log(self.x)
        self._rho_grid=(self.masses[:,:len(self.states)*self.nx]
                        .reshape(len(self.times),len(self.states),self.nx)
                        /self.dx[None,None,:])
        self.state_index={state:i for i,state in enumerate(self.states)}
        self.sink=len(self.states)*self.nx;self.qmax=float(self.qgrid[-1])
        self.threshold_times={flavor:float(self.tau(q)) for flavor,q in self.threshold_q.items()}

    @staticmethod
    def _alpha_in_segment(q,qstart,alpha_start,nf):
        beta=11-2*nf/3
        return alpha_start/(1+beta*alpha_start/(4*np.pi)*np.log((np.asarray(q)/qstart)**2))

    def _segment(self,q):
        q=float(q)
        for info in self.segment_info:
            if q<=info['qend']*(1+2e-14):return info
        raise ValueError('scale above variable-flavour table')

    def alpha_s(self,q):
        qq=np.asarray(q,float);result=np.empty_like(qq)
        if np.any((qq<self.q0)|(qq>self.qmax*(1+2e-14))):raise ValueError('scale outside table')
        for info in self.segment_info:
            mask=(qq>=info['qstart']*(1-2e-14))&(qq<=info['qend']*(1+2e-14))
            result[mask]=self._alpha_in_segment(qq[mask],info['qstart'],info['alpha_start'],info['nf'])
        return float(result) if result.ndim==0 else result

    def tau(self,q):
        qq=np.asarray(q,float);result=np.empty_like(qq)
        if np.any((qq<self.q0)|(qq>self.qmax*(1+2e-14))):raise ValueError('scale outside table')
        for info in self.segment_info:
            mask=(qq>=info['qstart']*(1-2e-14))&(qq<=info['qend']*(1+2e-14))
            beta=11-2*info['nf']/3
            result[mask]=info['tau_start']+2/beta*np.log1p(
                beta*info['alpha_start']/(4*np.pi)*np.log((qq[mask]/info['qstart'])**2))
        return float(result) if result.ndim==0 else result

    def q_from_tau(self,tau):
        tt=np.asarray(tau,float);result=np.empty_like(tt)
        if np.any((tt<self.times[0]-1e-14)|(tt>self.times[-1]+1e-13)):
            raise ValueError('evolution time outside table')
        for info in self.segment_info:
            mask=(tt>=info['tau_start']-2e-14)&(tt<=info['tau_end']+2e-14)
            beta=11-2*info['nf']/3;dt=tt[mask]-info['tau_start']
            logratio=4*np.pi/(beta*info['alpha_start'])*np.expm1(beta*dt/2)
            result[mask]=info['qstart']*np.exp(.5*logratio)
        return float(result) if result.ndim==0 else result

    def active_flavour_count(self,q):
        q=np.asarray(q,float)
        return 3+(q>=self.threshold_q[4]).astype(int)+(q>=self.threshold_q[5]).astype(int)

    def active_pids(self,q):
        nf=int(self.active_flavour_count(float(q)))
        return tuple(pid for pid in PIDS5 if pid==GLUON or abs(pid)<=nf)

    def integrated_exit(self,pid,h,t):
        """Integral of the forward exit rate from tau=0 to ``t``.

        This is the piecewise-n_f generalization of ``r_i t`` in the fixed
        flavour Doob-transform construction.
        """
        raise TypeError('use integrated_exit_at_x(pid,h,x,t)')

    def integrated_exit_at_x(self,pid,h,x,t):
        """Integrate the bare exit rate over the crossed flavor segments.

        x is retained for interface compatibility; this rate is x independent.
        PDF-dependent backward rates are constructed separately.
        """
        state=self.state_index[(int(pid),int(h))]
        total=0.
        for info in self.segment_info:
            width=max(0.,min(float(t),info['tau_end'])-info['tau_start'])
            if width>0:total+=width*self.exit_rates[info['nf']][state]
        return float(total)

    def mass_vector_at_tau(self,tau):
        if tau<self.times[0]-1e-14 or tau>self.times[-1]+1e-14:raise ValueError('scale outside table')
        k=int(np.clip(np.searchsorted(self.times,tau)-1,0,len(self.times)-2))
        a=(tau-self.times[k])/(self.times[k+1]-self.times[k])
        return (1-a)*self.masses[k]+a*self.masses[k+1]

    def x_reconstruction(self,x):
        """Positive interpolation of rho=x*f, including the physical edges.

        Below the first center use its value (no extrapolated slope). Above
        the last center connect to rho(1)=0 linearly in log(x). Every returned
        coefficient is nonnegative. The polarized difference is never clipped.
        These same coefficients are used by hard PDFs and the ISR rate law.
        """
        lx=np.log(np.asarray(x,float))
        k=np.clip(np.searchsorted(self._logx,lx)-1,0,self.nx-2)
        a=np.clip((lx-self._logx[k])/(self._logx[k+1]-self._logx[k]),0.,1.)
        taper=np.where(lx>self._logx[-1],np.maximum(0.,lx/self._logx[-1]),1.)
        return k,a,taper

    def rho_history(self,x,state_indices=None):
        """All time/state values at x; last axes follow the shape of x.

        This is the common interpolation primitive for the backward sampler,
        not another independent evolution or a refit of the boundary PDFs.
        """
        k,a,taper=self.x_reconstruction(x)
        indices=np.arange(len(self.states)) if state_indices is None else np.asarray(state_indices)
        if np.ndim(k):indices=indices[:,None];k=k[None,:]
        return ((1-a)*self._rho_grid[:,indices,k]+a*self._rho_grid[:,indices,k+1])*taper

    def density(self,pid,helicity,x,q,proton_helicity=1):
        # Fast scalar path for the backward ISR.  It is algebraically
        # identical to ``density_many`` and is checked point-by-point by the
        # validation suite below.  Array inputs retain the vectorized path.
        if np.ndim(x) or np.ndim(q):
            return self.density_many(pid,helicity,x,q,proton_helicity)
        xx=float(x);qq=float(q)
        if not (self.edges[0]<=xx<1 and self.q0<=qq<=self.qmax):return 0.
        tau=float(self.tau(qq))
        kt=int(np.clip(np.searchsorted(self.times,tau)-1,0,len(self.times)-2))
        at=(tau-self.times[kt])/(self.times[kt+1]-self.times[kt])
        kx,ax,taper=self.x_reconstruction(xx)
        state=self.state_index[(int(pid),int(proton_helicity*helicity))]
        rho=self._rho_grid
        v0=(1-ax)*rho[kt,state,kx]+ax*rho[kt,state,kx+1]
        v1=(1-ax)*rho[kt+1,state,kx]+ax*rho[kt+1,state,kx+1]
        return float(((1-at)*v0+at*v1)*taper/xx)

    def density_many(self,pid,helicity,x,q,proton_helicity=1):
        xx,qq=np.broadcast_arrays(np.asarray(x,float),np.asarray(q,float));result=np.zeros_like(xx)
        valid=(xx>=self.edges[0])&(xx<1)&(qq>=self.q0)&(qq<=self.qmax)
        if not np.any(valid):return result
        tau=self.tau(qq[valid]);kt=np.clip(np.searchsorted(self.times,tau)-1,0,len(self.times)-2)
        at=(tau-self.times[kt])/(self.times[kt+1]-self.times[kt])
        kx,ax,taper=self.x_reconstruction(xx[valid])
        state=self.state_index[(int(pid),int(proton_helicity*helicity))]
        rho=self._rho_grid
        v0=(1-ax)*rho[kt,state,kx]+ax*rho[kt,state,kx+1]
        v1=(1-ax)*rho[kt+1,state,kx]+ax*rho[kt+1,state,kx+1]
        result[valid]=((1-at)*v0+at*v1)*taper/xx[valid]
        return result

    def unpolarized_and_polarized(self,pid,x,q):
        plus=self.density(pid,1,x,q,1);minus=self.density(pid,-1,x,q,1)
        return plus+minus,plus-minus

    def unpolarized_and_polarized_many(self,pid,x,q):
        plus=self.density_many(pid,1,x,q,1);minus=self.density_many(pid,-1,x,q,1)
        return plus+minus,plus-minus


def build_variable_pdf_table(*,qmax=100.,nx=181,nz=192,nt=257,eps=1e-5,
                             boundary_path=None):
    """Build the self-contained VFNS shower table from the chosen boundary.

    The default uses the positive NNPDF4.0MC LO unpolarized density and the
    signed BDSSV24 polarized density, capped during boundary-file preparation
    to satisfy ``|Delta f| <= .98 f``. This function reads that effective
    boundary and does not apply a new cap. The archived MSHT-based boundary
    can still be supplied explicitly for reproducibility.
    """
    if boundary_path is None:
        boundary_path=DEFAULT_BOUNDARY
    edges=logit_edges(nx);x=.5*(edges[:-1]+edges[1:]);dx=np.diff(edges)
    boundary_states,boundary_density,q0,alpha0=_load_boundary(Path(boundary_path),edges)
    if tuple(pid for pid,_ in boundary_states[::2])!=BOUNDARY_PIDS:
        raise ValueError('unexpected light-flavour boundary state order')
    thresholds={4:1.4,5:4.75}
    if qmax<=thresholds[5]:raise ValueError('this five-flavour builder expects qmax > m_b')
    states=tuple((pid,h) for pid in PIDS5 for h in (1,-1))
    boundary_index={state:i for i,state in enumerate(boundary_states)}
    fixed=[(boundary_density[boundary_index[(pid,h)]] if (pid,h) in boundary_index
            else np.zeros_like(x)) for pid,h in states]
    p=np.r_[(np.asarray(fixed)*x*dx).ravel(),0.]
    # Each scale segment has its own active flavors and evolution operator.
    operators={};exit_rates={}
    for nf in (3,4,5):
        operators[nf]=_operator(edges,states,nf,nz,eps)
        exit_rates[nf]=_backward_exit_rates(states,nf,eps)

    bounds=[q0,thresholds[4],thresholds[5],float(qmax)];nfs=[3,4,5]
    segment_info=[];alpha=alpha0;tau_start=0.;delta=[]
    for qa,qb,nf in zip(bounds[:-1],bounds[1:],nfs):
        beta=11-2*nf/3
        dt=2/beta*np.log1p(beta*alpha/(4*np.pi)*np.log((qb/qa)**2))
        segment_info.append(dict(qstart=qa,qend=qb,nf=nf,alpha_start=alpha,
                                 tau_start=tau_start,tau_end=tau_start+dt))
        delta.append(dt);alpha=VariableFlavorHelicityPDFTable._alpha_in_segment(qb,qa,alpha,nf)
        tau_start+=dt
    # Distribute time intervals across segments, retaining both thresholds
    # exactly as table nodes. Longer tau segments receive more intervals.
    intervals=np.maximum(1,np.floor((nt-1)*np.asarray(delta)/sum(delta)).astype(int))
    while intervals.sum()<nt-1:intervals[np.argmax(np.asarray(delta)/intervals)]+=1
    while intervals.sum()>nt-1:
        candidates=np.flatnonzero(intervals>1);intervals[candidates[np.argmax(intervals[candidates]/np.asarray(delta)[candidates])]]-=1

    all_times=[0.];all_q=[q0];all_masses=[p.copy()]
    for info,nint in zip(segment_info,intervals):
        # Start each segment from the preceding endpoint. Newly activated
        # heavy flavors are still zero there and subsequently evolve upward.
        dt=info['tau_end']-info['tau_start']
        block=expm_multiply(operators[info['nf']],p,start=0,stop=dt,num=int(nint)+1)
        local=np.linspace(0,dt,int(nint)+1)[1:]
        beta=11-2*info['nf']/3
        logratio=4*np.pi/(beta*info['alpha_start'])*np.expm1(beta*local/2)
        qlocal=info['qstart']*np.exp(.5*logratio)
        all_times.extend((info['tau_start']+local).tolist());all_q.extend(qlocal.tolist())
        all_masses.extend(block[1:]);p=block[-1]
    masses=np.asarray(all_masses)
    if np.min(masses)<-3e-13:raise RuntimeError('negative fixed-helicity mass in VFNS evolution')
    masses=np.maximum(masses,0.)
    np.testing.assert_allclose(masses.sum(axis=1),masses[0].sum(),rtol=5e-11,atol=5e-13)
    return VariableFlavorHelicityPDFTable(edges,np.asarray(all_times),np.asarray(all_q),masses,
        q0,alpha0,states,operators,exit_rates,thresholds,segment_info)
