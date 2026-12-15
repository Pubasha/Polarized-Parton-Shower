#!/usr/bin/env python
import sys,os
import numpy as np

class MELLIN:

  def __init__(self,npts=16,c=1,phi=3.0/4.0*np.pi,shift=0):
      x,w=np.polynomial.legendre.leggauss(npts)
      znodes=[0,0.1,0.3,0.6,1.0,1.6,2.4,3.5,5,7,10,14,19,25,32,40,50,63,100,200,300,400,1000]
      
      Z,W,JAC=[],[],[]
      for i in range(len(znodes)-1):
          a,b=znodes[i],znodes[i+1]
          Z.extend(0.5*(b-a)*x+0.5*(a+b))
          W.extend(w)
          JAC.extend([0.5*(b-a) for j in range(x.size)])
      self.Z=np.array(Z)
      self.W=np.array(W)
      self.JAC=np.array(JAC)
      self.phase= np.exp(complex(0,phi))
      self.N=c+self.Z*self.phase+shift  

  def invert(self,x,F):
    return np.sum(np.imag(self.phase * x**(-self.N) * F)/np.pi * self.W * self.JAC)

'''
if __name__=='__main__':

  from scipy.special import gamma

  mell=MELLIN(npts=8,c=3)
  N=mell.N
  
  a=-1.8
  b=6.0
  mom=gamma(N+a)*gamma(b+1)/gamma(N+a+b+1)
  X=10**np.linspace(-5,-1,10)
  f=lambda x: x**a*(1-x)**b
  for x in X:
      print('x=%10.4e  f=%10.4e  inv=%10.4e'%(x,f(x),mell.invert(x,mom)))

'''
if __name__=='__main__':

    from scipy.special import gamma, loggamma
    import numpy as np

    mell = MELLIN(npts=8, c=3)
    N = mell.N

    a = -1.8
    b = 6.0

    # Compute in log space to avoid overflow
    log_mom = loggamma(N+a) + loggamma(b+1) - loggamma(N+a+b+1)
    mom = np.exp(log_mom)

    X = 10**np.linspace(-5, -1, 10)
    f = lambda x: x**a * (1-x)**b

    for x in X:
        print('x=%10.4e  f=%10.4e  inv=%10.4e' % (x, f(x), mell.invert(x, mom)))












