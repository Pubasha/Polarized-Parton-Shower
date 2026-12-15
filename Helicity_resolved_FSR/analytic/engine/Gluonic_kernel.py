import sys
import numpy as np
from mpmath import fp


class KERNELS:

    def __init__(self,mellin,Type='d1'):

        self.D           = {}
        self.D['nflav']  = 6+1
        self.D['norder'] = 1
        self.D['Nsize']  = len(mellin.N)
        self.D['N']      = mellin.N

        self.LO_unpol_timelike_splitting_functions()

        if  Type=='d1' : self.load_d1_spl()
    
    def LO_unpol_timelike_splitting_functions(self):
        D=self.D
        N=D['N']
        #D['PT0GG'] = np.zeros((D['nflav'], D['Nsize']), dtype=complex)
        #D['PT0']   = np.zeros((D['nflav'], 2, 2, D['Nsize']), dtype=complex)
        zeta2  = fp.zeta(2)
        zeta3  = fp.zeta(3)
        N      = D['N']
        psi    = lambda i,_N: fp.psi(i,complex(_N.real,_N.imag))
        S1f    = lambda   _N: fp.euler + psi(0,_N+1)
        S2f    = lambda   _N: zeta2 - psi(1,_N+1)
        S1     = np.array([S1f(n) for n in N])
        D['S1']=S1
        zeta2 = fp.zeta(2)



        D['PT0QQ']=np.zeros((D['nflav'],D['Nsize']),dtype=complex) 
        D['PT0GQ']=np.zeros((D['nflav'],D['Nsize']),dtype=complex) 
        D['PT0QG']=np.zeros((D['nflav'],D['Nsize']),dtype=complex) 
        D['PT0GG']=np.zeros((D['nflav'],D['Nsize']),dtype=complex) 
        D['PT0'] = np.zeros((D['nflav'],2,2,D['Nsize']),dtype=complex)

        for Nf in range(3, D['nflav']):

            beta0 = 11.0 - 2.0 / 3.0 * Nf

            # These are 2 × the alpha_s/(2 pi) polarized time-like kernels,
            # because this evolution code uses a_s = alpha_s/(4 pi).

            # diagonal Sigma <- Sigma
            D['PT0QQ'][Nf] = 2.0 * (4.0 / 3.0) * (1.5 - 2.0 * S1 + 1.0 / (N * (N + 1.0)))

            # upper-right matrix entry:
            # g <- Sigma = 2 Nf CF (2-z)
            D['PT0GQ'][Nf] = 2.0 * (2.0 * Nf * (4.0 / 3.0)) * ( 2.0 / N - 1.0 / (N + 1.0))

            # lower-left matrix entry:
            # Sigma <- g = (1/2) (2z-1)
            D['PT0QG'][Nf] = 2.0 * (1.0 / (N + 1.0) - 1.0 / (2.0 * N))

            # diagonal g <- g, including the beta_0/2 delta(1-z) term
            D['PT0GG'][Nf] = 2.0 * ( 2.0 * 3.0 * ( -S1 + 2.0 / N - 2.0 / (N + 1.0)) + 0.5 * beta0)

            # Preserve the inherited analytic-DGLAP layout used by the
            # unpolarized code.  It is the transpose/adjoint layout for the
            # jet-function evolution: the 2*Nf P_gq entry is upper right and
            # P_qg/(2*Nf) is lower left.
            D['PT0'][Nf, 0, 0] = D['PT0QQ'][Nf]
            D['PT0'][Nf, 0, 1] = D['PT0GQ'][Nf]
            D['PT0'][Nf, 1, 0] = D['PT0QG'][Nf]
            D['PT0'][Nf, 1, 1] = D['PT0GG'][Nf]
        
      
        
    def load_d1_spl(self):
      
        D=self.D
        Nsize=D['N'].size
        nflav=D['nflav']
        norder=D['norder']
 
        # initialize flav composed splitting functions arrays
        self.PNSP=np.zeros((nflav,norder,Nsize),dtype=complex)
        self.PNSM=np.zeros((nflav,norder,Nsize),dtype=complex)
        self.PNSV=np.zeros((nflav,norder,Nsize),dtype=complex)
        self.P   =np.zeros((nflav,norder,2,2,Nsize),dtype=complex)

        for Nf in range(3,nflav):
 
            # LO unpolarized
            self.PNSP[Nf,0] = D['PT0QQ'][Nf] 
            self.PNSM[Nf,0] = D['PT0QQ'][Nf] 
            self.PNSV[Nf,0] = D['PT0QQ'][Nf] 
            self.P[Nf,0]    = D['PT0'][Nf]
