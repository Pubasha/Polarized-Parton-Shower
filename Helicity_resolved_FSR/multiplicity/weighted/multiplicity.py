
from dataclasses import dataclass
import numpy as np
import params as par
from Gluonic_alphaS_MC import evolution_segments


def rates(zmin, nf, pair_floor=0., physical_mixture=0.):
    lo, hi = zmin, 1-zmin
    fq = lambda z: -2*np.log1p(-z)-z-z*z/2
    fg = lambda z: np.log(z)-np.log1p(-z)-2*z+z*z/2-z**3/3
    fp = lambda z: 2*z**3/3-z*z+z
    q = par.CF*(fq(hi)-fq(lo))
    proposal_gg = 2*par.CA*np.log(hi/lo)
    proposal_pair = nf*((.5-lo)**2+.5*pair_floor*(hi-lo))
    physical_gg = par.CA*(fg(hi)-fg(lo))
    physical_pair = nf*.5*(fp(hi)-fp(lo))
    return q, (1-physical_mixture)*proposal_gg+physical_mixture*physical_gg, (1-physical_mixture)*proposal_pair+physical_mixture*physical_pair, physical_gg, physical_pair


def kernels(channel, z, nf, pair_floor=0., physical_mixture=0.):
    if channel == 'qg':
        value = par.CF*(1+z*z)/(1-z)
        return value, value
    if channel == 'gg':
        proposal=par.CA/(z*(1-z))
        physical=par.CA*(z/(1-z)+(1-z)/z+z*(1-z))
        return (1-physical_mixture)*proposal+physical_mixture*physical, physical
    if channel == 'pair':
        proposal=nf*.5*(abs(2*z-1)+pair_floor)
        physical=nf*.5*(z*z+(1-z)**2)
        return (1-physical_mixture)*proposal+physical_mixture*physical, physical
    raise ValueError(channel)


def polarized_rates(zmin, nf):
    """Polarized clocks S_q and S_g, independent of the proposal mixture."""
    sq = rates(zmin, nf)[0]
    sg = 2*par.CA*np.log((1-zmin)/zmin) - .5*par.beta0(nf)
    if not np.isfinite(sg) or sg <= 0 or sq <= 0:
        raise ValueError('Polarized clocks must be finite and positive')
    return sq, sg


@dataclass
class Event:
    energies: np.ndarray
    flavours: np.ndarray
    partonic_weights: np.ndarray
    log_branching_weight: float
    log_survival_weight: float
    branchings: int

    @property
    def log_weight(self):
        return self.log_branching_weight+self.log_survival_weight


class WeightedMultiplicityShower:
    def __init__(self, q=91.2, q0=1., zmin=5e-5, seed=None, pair_floor=0., physical_mixture=0.9):
        if not 0 < zmin < .5 or not np.isfinite(pair_floor) or pair_floor < 0:
            raise ValueError('Require 0 < zmin < 1/2 and finite pair_floor >= 0')
        if not np.isfinite(physical_mixture) or not 0 <= physical_mixture <= 1:
            raise ValueError("Require 0 <= physical_mixture <= 1")
        self.physical_mixture=float(physical_mixture)
        self.zmin, self.pair_floor = float(zmin), float(pair_floor)
        self.segments = evolution_segments(q,q0)
        self.ends = np.cumsum([s.shower_time for s in self.segments])
        self.rates = [rates(zmin,s.nf,pair_floor,physical_mixture) for s in self.segments]
        self.clocks = [polarized_rates(zmin, s.nf) for s in self.segments]
        self.rng = np.random.default_rng(seed)

    def sample_z(self, channel):
        lo, hi = self.zmin, 1-self.zmin
        if channel == 'qg':
            while True:
                z = 1-hi*np.exp(self.rng.random()*np.log(lo/hi))
                if self.rng.random() < (1+z*z)/2:
                    return z
        if channel == 'gg':
            eta = self.rng.uniform(np.log(lo/hi),np.log(hi/lo))
            return 1/(1+np.exp(-eta))
        absolute = (.5-lo)**2
        flat = .5*self.pair_floor*(hi-lo)
        if self.rng.random() < flat/(absolute+flat):
            return self.rng.uniform(lo,hi)
        z = .5 + (.5-lo)*np.sqrt(self.rng.random())*(1 if self.rng.random()<.5 else -1)
        return self.sample_z(channel) if z == .5 and self.pair_floor == 0 else z

    def sample_mixed_z(self, channel, nf):
        if self.physical_mixture == 0 or channel == 'qg':
            return self.sample_z(channel)
        q,g,p,rg,rp=rates(self.zmin,nf,self.pair_floor)
        base,target=(g,rg) if channel=='gg' else (p,rp)
        physical_probability=self.physical_mixture*target/((1-self.physical_mixture)*base+self.physical_mixture*target)
        if self.rng.random() >= physical_probability:
            return self.sample_z(channel)
        if channel=='gg':
            while True:
                z=self.sample_z('gg')
                proposal,physical=kernels('gg',z,nf)
                if self.rng.random()<physical/proposal:return z
        while True:
            z=self.rng.uniform(self.zmin,1-self.zmin)
            if self.rng.random()<z*z+(1-z)**2:return z

    def run_event(self, initial_flavour):
        if abs(initial_flavour)>self.segments[0].nf:
            raise ValueError('Inactive initial flavour')
        stack=[(int(initial_flavour),1.,1.,0.,0)]
        leaves=[]; log_branch=0.; log_survival=0.; branchings=0
        while stack:
            flavour,energy,weight,time,index=stack.pop()
            while True:
                nf=self.segments[index].nf
                if energy<=self.zmin or abs(flavour)>nf:
                    leaves.append((flavour,energy,weight)); break
                q,g,p,rg,rp=self.rates[index]
                proposal = g+p if flavour==0 else q
                physical = rg+rp if flavour==0 else q
                sq, sg = self.clocks[index]
                polarized = sg if flavour == 0 else sq
                clock = physical
                remaining=max(0.,self.ends[index]-time)
                dt=self.rng.exponential(1/clock)
                elapsed=min(dt,remaining)
                # Multiplicity target and sampled clocks are both V_a.
                # Thus the complete-event survival likelihood is exactly one.
                # Polarized partonic weights still target S_a separately.
                weight *= np.exp((clock-polarized)*elapsed)
                if dt>=remaining:
                    if index+1==len(self.segments):
                        leaves.append((flavour,energy,weight)); break
                    time=self.ends[index];index+=1;continue
                time+=dt
                channel='qg' if flavour else ('gg' if self.rng.random()<g/(g+p) else 'pair')
                z=self.sample_mixed_z(channel,nf)
                proposal_density,physical_density=kernels(channel,z,nf,self.pair_floor,self.physical_mixture)
                normalization = proposal/clock
                log_branch+=np.log(normalization*physical_density/proposal_density)
                # Each polarized daughter needs A/V times its kernel/G.
                weight *= normalization
                branchings+=1
                if channel=='qg':
                    f1,f2=flavour,0;w1,w2=1.,par.CF*(1+z)/proposal_density
                elif channel=='gg':
                    f1=f2=0
                    w1=par.CA*(1/(1-z)-2*z+1)/proposal_density
                    w2=par.CA*(1/z-2*(1-z)+1)/proposal_density
                else:
                    f1=int(self.rng.integers(1,nf+1));f2=-f1
                    w1=nf*.5*(2*z-1)/proposal_density;w2=-w1
                stack.append((f1,energy*z,weight*w1,time,index))
                stack.append((f2,energy*(1-z),weight*w2,time,index))
                break
        flavours,energies,weights=map(np.asarray,zip(*leaves))
        if len(leaves)!=branchings+1 or not np.isclose(energies.sum(),1.,rtol=0,atol=1e-10):
            raise RuntimeError('Invalid branching tree')
        if not np.isfinite(log_branch+log_survival) or not np.all(np.isfinite(weights)):
            raise FloatingPointError('Nonfinite weight; no weights are clipped')
        return Event(energies,flavours.astype(int),weights,log_branch,log_survival,branchings)
