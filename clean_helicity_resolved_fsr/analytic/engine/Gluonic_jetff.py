#!/usr/bin/env python
import sys,os
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.special import gamma
from scipy.integrate import quad

#--locals
from   Gluonic_alphas  import ALPHAS
from   Gluonic_kernel import KERNELS
from   Gluonic_dglap   import DGLAP
from   mellin  import MELLIN
import params  as par
import special  as spe 

class JETFF:  

    def __init__(self,mellin,nf=5):

        self.nf=nf
        self.mellin=mellin
        self.alphaS=ALPHAS(order=0)
        self.kernel=KERNELS(self.mellin,'d1')
        self.dglap=DGLAP(self.mellin,self.alphaS,self.kernel)

        self.setup()
        self.storage={} 

    def setup(self):
        self.beta0=11.0-2.0/3.0*self.nf 
        CF=par.CF
        CA=par.CA
        N=self.mellin.N

        zeta2=1.644934
        S1 = spe.get_psi(0,N+1) + 0.577216
        S2 = zeta2 - spe.get_psi(1,N+1)

    def get_flav_comp(self,g,up,um,dp,dm,sp,sm,cp,cm,bp,bm,tp,tm):
        N=self.mellin.N
    
        vm,vp={},{}
        vm[35]= bm + cm + dm + sm - 5*tm + um
        vm[24]= -4*bm + cm + dm + sm + um 
        vm[15]= -3*cm + dm + sm + um
        vm[8] = dm - 2*sp + 2*(-sm + sp) + um
        vm[3] = -dm + um
        vm[0] = np.zeros(N.size,dtype=complex)
        vp[0] = np.zeros(N.size,dtype=complex)
        vp[3] = -dp + up
        vp[8] = dp - 2*sp + up 
        vp[15]= -3*cp + dp + sp + up 
        vp[24]= -4*bp + cp + dp + sp + up 
        vp[35]= bp + cp + dp + sp - 5*tp + up 
        qs    = bp + cp + dp + sp + tp + up 
        qv    = bm + cm + dm + sm + tm + um 
        q     = np.zeros((2,N.size),dtype=complex)
        q[0]=np.copy(qs)
        q[1]=np.copy(g)

        BC={}
        BC['vm']=vm 
        BC['vp']=vp 
        BC['qv']=qv
        BC['q'] =q
        return BC 
  
    def get_BC(self,iord,Q20,L,final_state='inclusive'):
        """Boundary condition selecting the observed final-state component.

        ``inclusive`` initializes both the quark/antiquark sum and the gluon
        to one.  The two
        extra choices are useful for validating the weighted shower channel by
        channel:

        * ``quarks``: all quark and antiquark final states, no final gluon;
        * ``gluon``: final gluon only.
        """
        N=self.mellin.N
        CF=par.CF
        CA=par.CA
        aS=self.alphaS.get_alphaS(Q20)
        Nf=self.nf
        moms={}
        if iord==0:
            moms['q'] = 1 if final_state in ('inclusive', 'quarks') else 0
            moms['g'] = 1 if final_state in ('inclusive', 'gluon') else 0

        if final_state not in ('inclusive', 'quarks', 'gluon'):
            raise ValueError("final_state must be 'inclusive', 'quarks', or 'gluon'")
        

        zero=np.zeros(N.size,dtype=complex)
        g =moms['g']
        up=2*moms['q']  
        dp=2*moms['q']
        sp=2*moms['q']
        cp=zero
        bp=zero 
        if Nf>3: cp=2*moms['q']
        if Nf>4: bp=2*moms['q']
        tp=zero
        um=zero 
        dm=zero
        sm=zero
        cm=zero
        bm=zero
        tm=zero
        return self.get_flav_comp(g,up,um,dp,dm,sp,sm,cp,cm,bp,bm,tp,tm)

    def evolve(self,Q20,Q2,L=0,final_state='inclusive'):
        storage_key = (Q20, final_state)
        if storage_key not in self.storage:
            self.storage[storage_key]={}
            self.storage[storage_key]['LO']=self.get_BC(0,Q20,L,final_state)
            #self.storage[Q20]['NLO']=self.get_BC(1,Q20,L)
        Nf=self.nf
        self.LO  = self.dglap.evolve(self.storage[storage_key]['LO'],Q20,Q2,Nf)
        #self.NLO = self.dglap.evolve(self.storage[Q20]['NLO'],Q20,Q2,Nf)
 
    def get_J(self,x,Q20,Q2,flav,iord=0,L=0,evolve=True,
              final_state='inclusive'):
        if evolve: self.evolve(Q20,Q2,L,final_state)
        if iord==0:return self.mellin.invert(x,self.LO[flav])
        #if iord==1:return self.mellin.invert(x,self.NLO[flav])


def main00():

    project_root = Path(__file__).resolve().parents[1]
    path_analytic = str(project_root / 'data/polarized_full_flavour/analytic')
    os.makedirs(path_analytic, exist_ok=True)

    Q = 91.2
    R_values = [0.8, 0.6, 0.2]
    Z = np.linspace(0.001, 0.999, 1000)

    mellin = MELLIN( npts=16, c=2.0, phi=3.0 * np.pi / 4.0, shift=0 )

    jetff = JETFF(mellin, nf=5)

    for R_val in R_values:
        Q20 = (Q * R_val)**2
        Q2 = Q**2

        print('\nComputing polarized analytic result for R = %.2f' % R_val)

        # This is the same inclusive boundary condition as the unpolarized
        # jet-function driver: all resolved final quarks/antiquarks and the
        # final gluon are counted.  The inherited DGLAP code evolves the
        # singlet and non-singlets internally, then reconstructs the full
        # flavour-resolved outputs.  Thus ``u`` selects an initial u quark,
        # whereas ``g`` selects an initial gluon.
        Ju_sigma = np.array([
            jetff.get_J(z, Q20, Q2, 'u', final_state='quarks')
            for z in Z
        ])
        Ju_gluon = np.array([
            jetff.get_J(z, Q20, Q2, 'u', final_state='gluon')
            for z in Z
        ])
        Jg_sigma = np.array([
            jetff.get_J(z, Q20, Q2, 'g', final_state='quarks')
            for z in Z
        ])
        Jg_gluon = np.array([
            jetff.get_J(z, Q20, Q2, 'g', final_state='gluon')
            for z in Z
        ])

        Ju = Ju_sigma + Ju_gluon
        Jg = Jg_sigma + Jg_gluon

        print('Ju(0.5) = %.8f  [Sigma %.8f + g %.8f]' % (
            Ju[len(Z)//2], Ju_sigma[len(Z)//2], Ju_gluon[len(Z)//2]
        ))
        print('Jg(0.5) = %.8f  [Sigma %.8f + g %.8f]' % (
            Jg[len(Z)//2], Jg_sigma[len(Z)//2], Jg_gluon[len(Z)//2]
        ))

        data_q = {
            'Z': Z,
            'J': Ju,
            'JSigma': Ju_sigma,
            'Jg': Ju_gluon,
            'R': R_val,
            'Q': Q,
            'flav': 'u',
            'order': 0,
        }

        data_g = {
            'Z': Z,
            'J': Jg,
            'JSigma': Jg_sigma,
            'Jg': Jg_gluon,
            'R': R_val,
            'Q': Q,
            'flav': 'g',
            'order': 0,
        }

        fname_q = (
            '%s/analytic:Q%f:R%f:flavu:order0.npy'
            % (path_analytic, Q, R_val)
        )

        fname_g = (
            '%s/analytic:Q%f:R%f:flavg:order0.npy'
            % (path_analytic, Q, R_val)
        )

        np.save(fname_q, data_q)
        np.save(fname_g, data_g)

        print('Saved:', fname_q)
        print('Saved:', fname_g)


if __name__ == "__main__":
    main00()
