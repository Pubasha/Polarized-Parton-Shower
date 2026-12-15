"""One positive transition law for backward ISR scales AND parent marks.

At fixed child x, both G(t)=sum K(z) rho_parent(x/z,t) dz and rho_child(t)
are linear on each PDF time interval. Integrate their ratio analytically.
Positive quadrature marks converge to continuous z with increasing nz. Their
probability law is normalized at every resolution. Continuum DGLAP closure
is a separate check, not an assumption about the interpolated PDF derivative.
"""
from __future__ import annotations
import math
import numpy as np
from kernels import channel_exists,helicity_real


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
