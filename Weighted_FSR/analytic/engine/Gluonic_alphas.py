#!/bin/env python
import sys
import numpy as np

#--locals
import params as par



class ALPHAS:
  
    def __init__(self,order=0):
        """
        order=0: one loop
        order=1: two loop
        """
        self.order=order
        self.setup()

  
    def setup(self):
  
        self.beta=np.zeros((7,3))
        for Nf in range(3,7): 
            self.beta[Nf,0]=11.0-2.0/3.0*Nf 
            self.beta[Nf,1]=102.-38.0/3.0*Nf 
            self.beta[Nf,2]=2857.0/2.0-5033.0/18.0*Nf+325.0/54.0*Nf**2 
  
        self.Q20=1.0  #--lowest scale

        # uses backwards evolution
        self.aZ = par.alphaSMZ/(4*np.pi)
        self.ab = self.evolve_a(par.mZ2,self.aZ,par.mb2,5)
        self.ac = self.evolve_a(par.mb2,self.ab,par.mc2,4)
        self.a0 = self.evolve_a(par.mc2,self.ac,self.Q20,3)
  
        # we will store all Q2 values of alphaS 
        self.storage={}
        
    def get_Nf(self,Q2):
        Nf=3
        if Q2>=(par.mc2): Nf+=1
        if Q2>=(par.mb2): Nf+=1
        return Nf
  
    def beta_func(self,a,Nf):
        betaf = -self.beta[Nf,0]
        #if self.order>=1: betaf+=-a*self.beta[Nf,1]
        #if self.order>=2: betaf+=-a*self.beta[Nf,2]
        return betaf*a**2
  
    def evolve_a(self,Q20,a,Q2,Nf):
        # Runge-Kutta implemented in pegasus  
        LR = np.log(Q2/Q20)/20.0
        for k in range(20):
          XK0 = LR * self.beta_func(a,Nf)
          XK1 = LR * self.beta_func(a + 0.5 * XK0,Nf)
          XK2 = LR * self.beta_func(a + 0.5 * XK1,Nf)
          XK3 = LR * self.beta_func(a + XK2,Nf)
          a+= (XK0 + 2.* XK1 + 2.* XK2 + XK3) * 0.166666666666666
        return a
    
    def get_a(self,Q2):
  
        if Q2 not in self.storage:

            if par.mb2<=Q2:
                Q20,a0,Nf=par.mb2,self.ab,5
            elif par.mc2<=Q2 and Q2<par.mb2: 
                Q20,a0,Nf=par.mc2,self.ac,4
            elif Q2<par.mc2:
                Q20,a0,Nf=self.Q20,self.a0,3
            self.storage[Q2]=self.evolve_a(Q20,a0,Q2,Nf)
  
        return self.storage[Q2]
  
    def get_alphaS(self,Q2):
        return self.get_a(Q2)*4*np.pi
