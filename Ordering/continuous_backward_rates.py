"""Positive continuous ISR marks with exact finite-resolution path densities.

At fixed child x, interpolate the unnormalized parent density linearly in
eta=logit(z) on uniform cells. Its positive trapezoidal integral supplies
the waiting-time gain. The inherited analytic time integration therefore
uses exactly the same law as continuous mark sampling and marginalization.

This is a distinct finite-resolution model, not an exact continuum kernel.
PDF values are unchanged. Refinement is needed to establish observable
convergence. Sister helicities retain the existing conditional kernel at z.
"""
from __future__ import annotations

import math

import numpy as np

from kernels import channel_exists, helicity_real


def retained_law_array_bytes(law):
    """Conservative array accounting, with an explicit custom-law override."""
    override=getattr(law,'retained_array_bytes',None)
    if override is not None:return int(override)
    return sum(array.nbytes for array in
               (law.rho,law.z,law.coefficients,law.parent_rho,law.gain))


def linear_ratio_integral(rlo,rhi,glo,ghi,dt):
    """Integrate a linear gain / linear density, including zero endpoints.

    Zero density with nonzero gain gives a logarithmic divergence, as needed
    at a heavy-flavour matching point. A common zero is integrable. A series
    avoids cancellation when the density is nearly constant.
    """
    rlo,rhi,glo,ghi,dt=np.broadcast_arrays(*map(lambda x:np.asarray(x,float),
                                             (rlo,rhi,glo,ghi,dt)))
    if np.any(np.minimum.reduce((rlo,rhi,glo,ghi,dt))<0):
        raise ValueError('negative density, gain or time interval')
    out=np.zeros_like(rlo);active=(dt>0)&((glo>0)|(ghi>0))
    singular=active&(((rlo==0)&(glo>0))|((rhi==0)&(ghi>0)))
    out[singular]=np.inf;finite=active&~singular
    zero=finite&((rlo==0)|(rhi==0))
    out[zero]=dt[zero]*(glo[zero]+ghi[zero])/(rlo[zero]+rhi[zero])
    good=finite&~zero
    if np.any(good):
        d=(rlo[good]-rhi[good])/rhi[good]
        f0=np.empty_like(d);f1=np.empty_like(d);small=abs(d)<1e-3
        v=d[small]
        f0[small]=1-v/2+v*v/3-v**3/4+v**4/5-v**5/6
        f1[small]=.5-v/3+v*v/4-v**3/5+v**4/6-v**5/7
        v=d[~small];logratio=np.log(rlo[good][~small]/rhi[good][~small])
        f0[~small]=logratio/v;f1[~small]=(v-logratio)/(v*v)
        out[good]=dt[good]/rhi[good]*(ghi[good]*f0+(glo[good]-ghi[good])*f1)
    if np.any(out < -1e-11):raise FloatingPointError('negative integrated hazard')
    return np.maximum(out,0.)


def _scalar_integral(rlo,rhi,glo,ghi,dt):
    """Scalar specialization for waiting-time inversion."""
    if dt<=0 or max(glo,ghi)==0:return 0.
    if (rlo==0 and glo>0) or (rhi==0 and ghi>0):return math.inf
    if min(rlo,rhi)==0:return dt*(glo+ghi)/(rlo+rhi)
    d=(rlo-rhi)/rhi
    if abs(d)<1e-3:
        f0=1-d/2+d*d/3-d**3/4+d**4/5-d**5/6
        f1=.5-d/3+d*d/4-d**3/5+d**4/6-d**5/7
    else:
        logarithm=math.log(rlo/rhi);f0=logarithm/d;f1=(d-logarithm)/(d*d)
    return max(0.,dt/rhi*(ghi*f0+(glo-ghi)*f1))


class BackwardRateLaw:
    """One (pid, physical h, x) and both proton helicities H.

    Index 0 denotes H=+1 and index 1 H=-1. Reweighting holds physical parton
    helicities fixed and changes the stored PDF index to H*h. Simultaneously
    reversing all parton helicities leaves a real kernel invariant.
    """
    def __init__(self,pdf,pid,h,x,eps,nodes,weights,*,shared=None):
        self.pdf=pdf;self.pid=int(pid);self.h=int(h);self.x=float(x)
        self._quadrature=(float(eps),nodes,weights)
        if shared is not None:
            if (shared.pdf is not pdf or shared.pid!=self.pid or
                    shared.x!=self.x or shared.h!=-self.h or
                    shared._quadrature[0]!=float(eps) or
                    not np.array_equal(shared._quadrature[1],nodes) or
                    not np.array_equal(shared._quadrature[2],weights)):
                raise ValueError('incompatible shared backward rate law')
            self.times=shared.times;self.parents=shared.parents
            self.indices=shared.indices;self.flip=shared.flip
            self.rho=shared.rho[::-1];self.z=shared.z
            self.parent_rho=shared.parent_rho
            if not len(self.z):
                self.coefficients=shared.coefficients
                self.gain=np.zeros_like(self.rho);return
            # Preserve the original kernel and reduction order. Sharing PDF
            # reconstruction does not replace a gain with its reversed sum.
            lo=max(eps,x*(1+2e-13));hi=1-eps
            a=math.log(lo/(1-lo));b=math.log(hi/(1-hi))
            dz=.5*(b-a)*weights*self.z*(1-self.z)
            self.coefficients=np.array([dz*helicity_real(pid,h,p,hp,self.z)
                                        for p,hp in self.parents])
            if self.coefficients.min()<0:raise ValueError('negative LO helicity kernel')
            self.gain=np.array([np.einsum('tpz,pz->t',self.parent_rho,self.coefficients),
                               np.einsum('tpz,pz->t',self.parent_rho[:,self.flip,:],self.coefficients)])
            return
        self.times=pdf.times;lo=max(eps,x*(1+2e-13));hi=1-eps
        self.parents=[state for state in pdf.states if channel_exists(pid,state[0])]
        self.indices=np.array([pdf.state_index[state] for state in self.parents])
        self.flip=np.array([self.parents.index((p,-hp)) for p,hp in self.parents])
        self.rho=pdf.rho_history(x,[pdf.state_index[(pid,h)],pdf.state_index[(pid,-h)]]).T
        if lo>=hi:
            self.z=np.empty(0);self.coefficients=np.empty((len(self.parents),0))
            self.parent_rho=np.empty((len(self.times),len(self.parents),0))
            self.gain=np.zeros_like(self.rho);return
        a=math.log(lo/(1-lo));b=math.log(hi/(1-hi))
        eta=.5*(b-a)*nodes+.5*(b+a);self.z=1/(1+np.exp(-eta))
        dz=.5*(b-a)*weights*self.z*(1-self.z)
        self.coefficients=np.array([dz*helicity_real(pid,h,p,hp,self.z)
                                    for p,hp in self.parents])
        if self.coefficients.min()<0:raise ValueError('negative LO helicity kernel')
        self.parent_rho=pdf.rho_history(x/self.z,self.indices)
        if min(self.rho.min(),self.parent_rho.min())<0:
            raise ValueError('negative fixed-helicity interpolation; do not clip Delta f')
        self.gain=np.array([np.einsum('tpz,pz->t',self.parent_rho,self.coefficients),
                           np.einsum('tpz,pz->t',self.parent_rho[:,self.flip,:],self.coefficients)])

    @staticmethod
    def index(H):
        if H not in (-1,1):raise ValueError('proton helicity must be +/-1')
        return 0 if H==1 else 1

    def value(self,t,H):
        i=self.index(H)
        return float(np.interp(t,self.times,self.rho[i])),float(np.interp(t,self.times,self.gain[i]))

    def pieces(self,low,high,H):
        if low>high or low<self.times[0]-1e-13 or high>self.times[-1]+1e-13:
            raise ValueError('waiting interval outside PDF table')
        points=np.r_[low,self.times[(self.times>low)&(self.times<high)],high]
        i=self.index(H);rho=np.interp(points,self.times,self.rho[i])
        gain=np.interp(points,self.times,self.gain[i])
        hazards=linear_ratio_integral(rho[:-1],rho[1:],gain[:-1],gain[1:],np.diff(points))
        return points,rho,gain,hazards

    def integral(self,low,high,H):
        return float(self.pieces(low,high,H)[-1].sum())

    def draw_time(self,rng,low,high,H):
        """Draw the next scale below high, or None for survival to low."""
        points,rho,gain,hazards=self.pieces(low,high,H)
        target=float(rng.exponential());accumulated=np.cumsum(hazards[::-1])
        hit=int(np.searchsorted(accumulated,target,side='right'))
        if hit==len(hazards):return None
        target-=float(accumulated[hit-1]) if hit else 0.
        k=len(hazards)-1-hit;left=float(points[k]);right=float(points[k+1])
        width=right-left;rl,rh=float(rho[k]),float(rho[k+1]);gl,gh=float(gain[k]),float(gain[k+1])
        a,b=left,right
        for _ in range(44):
            mid=.5*(a+b);fraction=(mid-left)/width
            rm=rl+(rh-rl)*fraction;gm=gl+(gh-gl)*fraction
            hazard=_scalar_integral(rm,rh,gm,gh,right-mid)
            if hazard>target:a=mid
            else:b=mid
        return .5*(a+b)

    def mark_weights(self,t,H):
        k=int(np.clip(np.searchsorted(self.times,t)-1,0,len(self.times)-2))
        a=(t-self.times[k])/(self.times[k+1]-self.times[k])
        parent=(1-a)*self.parent_rho[k]+a*self.parent_rho[k+1]
        if H==-1:parent=parent[self.flip]
        return self.coefficients*parent

    def draw_mark(self,rng,t,H):
        weights=self.mark_weights(t,H);total=float(weights.sum())
        if total<=0:raise RuntimeError('branching selected with zero total mark rate')
        index=int(np.searchsorted(np.cumsum(weights.ravel()),rng.random()*total,side='right'))
        parent,iz=np.unravel_index(min(index,weights.size-1),weights.shape)
        pid,h=self.parents[parent];other=self.mark_weights(t,-H)[parent,iz]
        rfrom,_=self.value(t,H);rto,_=self.value(t,-H)
        # Individual transition intensity ratio, NOT normalized mark ratio.
        logratio=(-math.inf if other==0 else math.log(other/weights[parent,iz])+math.log(rfrom/rto))
        return pid,h,float(self.z[iz]),logratio


CONTINUOUS_PATH_LAW = "positive-continuous-logit-linear-full-hazard-v1"
CONTINUOUS_MARK_MEASURE = "deta=dlogit(z)"


def inverse_linear_cdf(fraction, left, right):
    """Invert a normalized positive linear density on the unit interval.

    Rationalizing the quadratic root avoids cancellation for nearly constant
    density and for a rising density with a small left endpoint.
    """
    fraction=float(fraction);left=float(left);right=float(right)
    if (not 0<=fraction<=1 or min(left,right)<0 or
            not math.isfinite(left) or not math.isfinite(right) or
            max(left,right)==0):
        raise ValueError("invalid positive linear-density CDF")
    if fraction==0:return 0.
    if fraction==1:return 1.
    scale=max(left,right)
    a=left/scale;b=right/scale
    total=a+b;a/=total;b/=total
    root=math.sqrt(max(0.,a*a+(b-a)*fraction))
    return min(1.,max(0.,fraction/(a+root)))


class ContinuousBackwardRateLaw(BackwardRateLaw):
    """One child state and both proton helicities with continuous eta marks.

    ``nz`` counts cells, so there are nz+1 endpoint nodes. ``coefficients``
    contain K(z)*z*(1-z), not discrete quadrature weights. ``mark_weights``
    returns unnormalized nodal densities per d eta. ``cell_weights`` returns
    integrated parent-and-cell masses. Transition densities use d eta too.
    """
    mark_measure=CONTINUOUS_MARK_MEASURE

    def __init__(self,pdf,pid,h,x,eps=1e-5,nz=96,*,shared=None):
        self.pdf=pdf;self.pid=int(pid);self.h=int(h);self.x=float(x)
        self.eps=float(eps);self.nz=int(nz);self.times=pdf.times
        if self.h not in (-1,1) or not 0<self.eps<.5 or self.nz<1:
            raise ValueError("invalid continuous mark resolution or helicity")
        if shared is not None:
            if (not isinstance(shared,ContinuousBackwardRateLaw) or
                    shared.pdf is not pdf or shared.pid!=self.pid or
                    shared.h!=-self.h or shared.x!=self.x or
                    shared.eps!=self.eps or shared.nz!=self.nz):
                raise ValueError("incompatible shared continuous backward law")
            self.parents=shared.parents;self.indices=shared.indices;self.flip=shared.flip
            self.rho=shared.rho[::-1];self.eta=shared.eta;self.z=shared.z
            self.cell_widths=shared.cell_widths;self.trapezoid_weights=shared.trapezoid_weights
            self.parent_rho=shared.parent_rho
        else:
            self.parents=[state for state in pdf.states if channel_exists(self.pid,state[0])]
            self.indices=np.array([pdf.state_index[state] for state in self.parents])
            self.flip=np.array([self.parents.index((p,-hp)) for p,hp in self.parents])
            self.rho=pdf.rho_history(self.x,[pdf.state_index[(self.pid,self.h)],
                                           pdf.state_index[(self.pid,-self.h)]]).T
            lo=max(self.eps,self.x*(1+2e-13));hi=1-self.eps
            if lo>=hi:
                self.eta=np.empty(0);self.z=np.empty(0);self.cell_widths=np.empty(0)
                self.trapezoid_weights=np.empty(0)
                self.parent_rho=np.empty((len(self.times),len(self.parents),0))
            else:
                self.eta=np.linspace(math.log(lo/(1-lo)),math.log(hi/(1-hi)),self.nz+1)
                self.z=1/(1+np.exp(-self.eta))
                self.cell_widths=np.diff(self.eta)
                self.trapezoid_weights=np.r_[.5*self.cell_widths[0],
                    .5*(self.cell_widths[:-1]+self.cell_widths[1:]),.5*self.cell_widths[-1]]
                self.parent_rho=pdf.rho_history(self.x/self.z,self.indices)
        if not len(self.z):
            if self.rho.min()<0:raise ValueError("negative fixed-helicity interpolation")
            self.coefficients=np.empty((len(self.parents),0));self.gain=np.zeros_like(self.rho)
            return
        self.coefficients=np.array([helicity_real(self.pid,self.h,p,hp,self.z)*self.z*(1-self.z)
                                    for p,hp in self.parents])
        if (min(self.rho.min(),self.parent_rho.min(),self.coefficients.min())<0 or
                not np.all(np.isfinite(self.rho)) or
                not np.all(np.isfinite(self.parent_rho)) or
                not np.all(np.isfinite(self.coefficients))):
            raise ValueError("invalid positive continuous mark density")
        weighted=self.coefficients*self.trapezoid_weights
        # Recompute both gains in the same order for shared and direct laws.
        self.gain=np.array([np.einsum('tpz,pz->t',self.parent_rho,weighted),
                           np.einsum('tpz,pz->t',self.parent_rho[:,self.flip,:],weighted)])

    @property
    def retained_array_bytes(self):
        """Conservative accounting, including arrays shared with another law."""
        return sum(array.nbytes for array in (self.rho,self.eta,self.z,self.cell_widths,
            self.trapezoid_weights,self.coefficients,self.parent_rho,self.gain,
            self.indices,self.flip))

    def _time_position(self,t):
        if not self.times[0]-1e-13<=t<=self.times[-1]+1e-13:
            raise ValueError("mark scale outside PDF table")
        k=int(np.clip(np.searchsorted(self.times,t)-1,0,len(self.times)-2))
        a=float((t-self.times[k])/(self.times[k+1]-self.times[k]))
        return k,min(1.,max(0.,a))

    def mark_weights(self,t,H):
        """Positive nodal density per d eta, without child-rho division."""
        self.index(H)
        k,a=self._time_position(t)
        parent=(1-a)*self.parent_rho[k]+a*self.parent_rho[k+1]
        if H==-1:parent=parent[self.flip]
        return self.coefficients*parent

    def cell_weights(self,t,H):
        nodes=self.mark_weights(t,H)
        return .5*(nodes[:,:-1]+nodes[:,1:])*self.cell_widths

    def _mark_position(self,z):
        if not len(self.z) or not math.isfinite(z) or not self.z[0]<=z<=self.z[-1]:
            return None
        if z==self.z[0]:return 0,0.
        if z==self.z[-1]:return len(self.z)-2,1.
        eta=math.log(z)-math.log1p(-z)
        k=int(np.clip(np.searchsorted(self.eta,eta)-1,0,len(self.eta)-2))
        a=(eta-self.eta[k])/self.cell_widths[k]
        return k,min(1.,max(0.,a))

    def transition_density(self,t,H,parent,z):
        """Transition intensity per d eta, including division by child rho."""
        self.index(H)
        position=self._mark_position(float(z))
        if position is None:return 0.
        try:ip=self.parents.index((int(parent[0]),int(parent[1])))
        except ValueError:return 0.
        rho,_=self.value(t,H)
        if rho<=0:return 0.
        kt,at=self._time_position(t);kz,az=position
        stored=ip if H==1 else self.flip[ip]
        values=(1-at)*self.parent_rho[kt,stored,kz:kz+2]+at*self.parent_rho[kt+1,stored,kz:kz+2]
        nodes=self.coefficients[ip,kz:kz+2]*values
        return float(((1-az)*nodes[0]+az*nodes[1])/rho)

    def mark_integral(self,t,H,zlo=0.,zhi=1.,parent=None):
        """Exact eta integral of the implemented density on a z interval.

        The result is an unnormalized gain, not an intensity. Dividing by
        ``value(t,H)[0]`` gives an integrated transition intensity.
        """
        self.index(H)
        if not 0<=zlo<=zhi<=1:raise ValueError("invalid continuous mark interval")
        if not len(self.z):return 0.
        lo=max(float(zlo),float(self.z[0]));hi=min(float(zhi),float(self.z[-1]))
        if lo>=hi:return 0.
        nodes=self.mark_weights(t,H)
        if parent is None:density=nodes.sum(axis=0)
        else:
            try:ip=self.parents.index((int(parent[0]),int(parent[1])))
            except ValueError:return 0.
            density=nodes[ip]
        left=(float(self.eta[0]) if lo==self.z[0] else math.log(lo)-math.log1p(-lo))
        right=(float(self.eta[-1]) if hi==self.z[-1] else math.log(hi)-math.log1p(-hi))
        points=np.r_[left,self.eta[(self.eta>left)&(self.eta<right)],right]
        values=np.interp(points,self.eta,density)
        return float(np.sum(.5*(values[:-1]+values[1:])*np.diff(points)))

    def draw_mark(self,rng,t,H):
        """Sample a joint parent/cell and invert its linear eta density.

        One uniform supplies both the cell choice and its conditional CDF.
        Likelihood ratios evaluate the actual continuous sampled mark.
        """
        nodes=self.mark_weights(t,H)
        cells=.5*(nodes[:,:-1]+nodes[:,1:])*self.cell_widths
        cumulative=np.cumsum(cells.ravel())
        total=float(cumulative[-1]) if len(cumulative) else 0.
        if total<=0:raise RuntimeError("branching selected with zero total mark rate")
        target=min(float(rng.random())*total,float(np.nextafter(total,0.)))
        index=int(np.searchsorted(cumulative,target,side='right'))
        ip,cell=np.unravel_index(index,cells.shape)
        previous=float(cumulative[index-1]) if index else 0.
        fraction=min(1.,max(0.,(target-previous)/float(cells[ip,cell])))
        local=inverse_linear_cdf(fraction,nodes[ip,cell],nodes[ip,cell+1])
        eta=float(self.eta[cell]+local*self.cell_widths[cell])
        z=float(1/(1+math.exp(-eta)))
        z=min(float(self.z[-1]),max(float(self.z[0]),z))
        pid,h=self.parents[ip]
        intensity=self.transition_density(t,H,(pid,h),z)
        other=self.transition_density(t,-H,(pid,h),z)
        if intensity<=0:raise RuntimeError("selected continuous mark has zero intensity")
        logratio=-math.inf if other==0 else math.log(other/intensity)
        return pid,h,z,logratio


