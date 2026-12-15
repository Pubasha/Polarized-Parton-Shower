import sys
import numpy as np

class DGLAP:
 
    def __init__(self,mellin,alphaS,spl):
        """
        Nomenclature:
        BC = bondary condition
        EO = evolution operator
        BM = beta matrix
        """
        self.mellin=mellin
        self.alphaS=alphaS
        self.spl=spl
        self.order=self.alphaS.order 
        self.get_beta_matrix()
        self.get_evolution_operators()

    def get_beta_matrix(self):
        """
        beta matrix stores the beta coeffs for 
        different Nf and perturbative orders
        """
        beta=self.alphaS.beta
        nflav =6+1 #--up to 6 flavors
        norder=1#--up to LO
        b0=np.zeros(nflav)  
        b=np.zeros((nflav,norder))
        for Nf in range(3,nflav):
          b0[Nf]=beta[Nf][0]
          for order in range(norder): 
            b[Nf,order]=beta[Nf,order]/beta[Nf,0]
 
       #--globalize
        self.b=b
        self.nflav=nflav
        self.norder=norder

    def get_non_singlet_evolution_operator(self,P):

        b=self.b
        nflav=self.nflav
        norder=self.norder
        Nsize=self.mellin.N.size
        beta=self.alphaS.beta

        #--construct evolution operators
        R=np.zeros((nflav,norder,Nsize),dtype=complex)
        U=np.zeros((nflav,norder,Nsize),dtype=complex)
        RT=np.zeros((nflav,norder,Nsize),dtype=complex)

        #--LO operators
        for Nf in range(3,nflav):
          R[Nf,0]=P[Nf,0]/beta[Nf,0]
          U[Nf,0]=np.ones(Nsize)
    
        return {'U':U,'R':R}

    def get_singlet_evolution_operator(self,P):

        b=self.b
        nflav=self.nflav
        norder=self.norder
        Nsize=self.mellin.N.size
        beta=self.alphaS.beta

        # construct evolution operators
        R=np.zeros((nflav,norder,2,2,Nsize),dtype=complex)
        U=np.zeros((nflav,norder,2,2,Nsize),dtype=complex)
        RT=np.zeros((nflav,norder,2,2,Nsize),dtype=complex)
        RP=np.zeros((nflav,2,2,Nsize),dtype=complex)
        RM=np.zeros((nflav,2,2,Nsize),dtype=complex)
        rp=np.zeros((nflav,Nsize),dtype=complex)
        rm=np.zeros((nflav,Nsize),dtype=complex)

        # LO operators
        for Nf in range(3,nflav):
            R[Nf,0]=P[Nf,0]/beta[Nf,0]
            r1=R[Nf,0,0,0]+R[Nf,0,1,1]
            r2=((R[Nf,0,0,0]-R[Nf,0,1,1])**2+4*R[Nf,0,0,1]*R[Nf,0,1,0])**0.5
            rp[Nf]=0.5*(r1+r2)
            rm[Nf]=0.5*(r1-r2)

            RP[Nf,0,0]=(R[Nf,0,0,0]-rm[Nf])/(rp[Nf]-rm[Nf])
            RP[Nf,1,1]=(R[Nf,0,1,1]-rm[Nf])/(rp[Nf]-rm[Nf])
            RP[Nf,0,1]=R[Nf,0,0,1]/(rp[Nf]-rm[Nf])
            RP[Nf,1,0]=R[Nf,0,1,0]/(rp[Nf]-rm[Nf])

            RM[Nf,0,0]=1-RP[Nf,0,0]
            RM[Nf,1,1]=1-RP[Nf,1,1]
            RM[Nf,0,1]= -RP[Nf,0,1]
            RM[Nf,1,0]= -RP[Nf,1,0]

            U[Nf,0,0,0]=np.zeros(Nsize)+1
            U[Nf,0,0,1]=np.zeros(Nsize)
            U[Nf,0,1,0]=np.zeros(Nsize)
            U[Nf,0,1,1]=np.zeros(Nsize)+1


        return {'U':U,'rp':rp,'rm':rm,'RP':RP,'RM':RM}

    def get_evolution_operators(self):
        spl=self.spl
        self.EO_NSP = self.get_non_singlet_evolution_operator(spl.PNSP)
        self.EO_NSM = self.get_non_singlet_evolution_operator(spl.PNSM)
        self.EO_NSV = self.get_non_singlet_evolution_operator(spl.PNSV)
        self.EO_S   = self.get_singlet_evolution_operator(spl.P)

    def evolve_nonsinglet(self,EO,qini,Q2ini,Q2fin,Nf):

        a = self.alphaS.get_a(Q2fin)
        a0= self.alphaS.get_a(Q2ini)
        L=np.power(a/a0,-EO['R'][Nf,0])

        operator=np.copy(L)

        if self.order>=1: 
            operator+= (a-a0)*EO['U'][Nf,1]*L

        if self.order>=2: 
            operator+= a**2*EO['U'][Nf,2]*L\
                     -a*a0*EO['U'][Nf,1]*L*EO['U'][Nf,1]\
                     +a0**2*L*(EO['U'][Nf,1]*EO['U'][Nf,1]-EO['U'][Nf,2])  
        q=operator*qini
        return q

    def evolve_singlet(self,EO,qini,Q2ini,Q2fin,Nf):

        Nsize=self.mellin.N.size

        # evolve
        a = self.alphaS.get_a(Q2fin)
        a0= self.alphaS.get_a(Q2ini)
        L=np.power(a/a0,-EO['rp'][Nf])*EO['RP'][Nf]+np.power(a/a0,-EO['rm'][Nf])*EO['RM'][Nf]
        
        operator = np.copy(L)

        q=np.einsum('ij...,j...->i...',operator,qini,dtype=complex)
        return q

    def evolve(self,BC,Q2ini,Q2fin,Nf):

        nflav=self.nflav
        Nsize=self.mellin.N.size

        EO_NSP =  self.EO_NSP 
        EO_NSM =  self.EO_NSM 
        EO_NSV =  self.EO_NSV 
        EO_S   =  self.EO_S   

        # retrieve boundary condition
        vm,vp={},{}
        for k in [i**2-1 for i in range(1,nflav)]:
          vm[k]=np.copy(BC['vm'][k]) 
          vp[k]=np.copy(BC['vp'][k]) 
        qv=np.copy(BC['qv']) 
        q=np.copy(BC['q']) 

        # evolve
        qv=self.evolve_nonsinglet(EO_NSV,qv,Q2ini,Q2fin,Nf)
        q=self.evolve_singlet(EO_S,q,Q2ini,Q2fin,Nf)
        qs = q[0]

        if Nf==3:
            vm[3] =self.evolve_nonsinglet(EO_NSM,vm[3],Q2ini,Q2fin,Nf)
            vm[8] =self.evolve_nonsinglet(EO_NSM,vm[8],Q2ini,Q2fin,Nf)
            vm[15]=qv
            vm[24]=qv
            vm[35]=qv
            vp[3] =self.evolve_nonsinglet(EO_NSP,vp[3],Q2ini,Q2fin,Nf)
            vp[8] =self.evolve_nonsinglet(EO_NSP,vp[8],Q2ini,Q2fin,Nf)
            vp[15]=qs
            vp[24]=qs
            vp[35]=qs

        elif Nf==4:
            vm[3] =self.evolve_nonsinglet(EO_NSM,vm[3],Q2ini,Q2fin,Nf)
            vm[8] =self.evolve_nonsinglet(EO_NSM,vm[8],Q2ini,Q2fin,Nf)
            vm[15]=self.evolve_nonsinglet(EO_NSM,vm[15],Q2ini,Q2fin,Nf)
            vm[24]=qv
            vm[35]=qv
            vp[3] =self.evolve_nonsinglet(EO_NSP,vp[3],Q2ini,Q2fin,Nf)
            vp[8] =self.evolve_nonsinglet(EO_NSP,vp[8],Q2ini,Q2fin,Nf)
            vp[15]=self.evolve_nonsinglet(EO_NSP,vp[15],Q2ini,Q2fin,Nf)
            vp[24]=qs
            vp[35]=qs

        elif Nf==5:
            vm[3] =self.evolve_nonsinglet(EO_NSM,vm[3],Q2ini,Q2fin,Nf)
            vm[8] =self.evolve_nonsinglet(EO_NSM,vm[8],Q2ini,Q2fin,Nf)
            vm[15]=self.evolve_nonsinglet(EO_NSM,vm[15],Q2ini,Q2fin,Nf)
            vm[24]=self.evolve_nonsinglet(EO_NSM,vm[24],Q2ini,Q2fin,Nf)
            vm[35]=qv
            vp[3] =self.evolve_nonsinglet(EO_NSP,vp[3],Q2ini,Q2fin,Nf)
            vp[8] =self.evolve_nonsinglet(EO_NSP,vp[8],Q2ini,Q2fin,Nf)
            vp[15]=self.evolve_nonsinglet(EO_NSP,vp[15],Q2ini,Q2fin,Nf)
            vp[24]=self.evolve_nonsinglet(EO_NSP,vp[24],Q2ini,Q2fin,Nf)
            vp[35]=qs

        elif Nf==6:
            vm[3] =self.evolve_nonsinglet(EO_NSM,vm[3],Q2ini,Q2fin,Nf)
            vm[8] =self.evolve_nonsinglet(EO_NSM,vm[8],Q2ini,Q2fin,Nf)
            vm[15]=self.evolve_nonsinglet(EO_NSM,vm[15],Q2ini,Q2fin,Nf)
            vm[24]=self.evolve_nonsinglet(EO_NSM,vm[24],Q2ini,Q2fin,Nf)
            vm[35]=self.evolve_nonsinglet(EO_NSM,vm[35],Q2ini,Q2fin,Nf)
            vp[3] =self.evolve_nonsinglet(EO_NSP,vp[3],Q2ini,Q2fin,Nf)
            vp[8] =self.evolve_nonsinglet(EO_NSP,vp[8],Q2ini,Q2fin,Nf)
            vp[15]=self.evolve_nonsinglet(EO_NSP,vp[15],Q2ini,Q2fin,Nf)
            vp[24]=self.evolve_nonsinglet(EO_NSP,vp[24],Q2ini,Q2fin,Nf)
            vp[35]=self.evolve_nonsinglet(EO_NSP,vp[35],Q2ini,Q2fin,Nf)

        # flav decomposition
        qp =np.zeros((nflav,Nsize),dtype=complex)
        qm =np.zeros((nflav,Nsize),dtype=complex)

        qm[6]=(qv-vm[35])/6.
        qm[5]=qm[6]+(vm[35]-vm[24])/5.
        qm[4]=qm[5]+(vm[24]-vm[15])/4.
        qm[3]=qm[4]+(vm[15]-vm[8])/3.
        qm[2]=qm[3]+(vm[8]-vm[3])/2.
        qm[1]=qm[3]+(vm[8]+vm[3])/2.

        qp[6]=(qs-vp[35])/6.
        qp[5]=qp[6]+(vp[35]-vp[24])/5.
        qp[4]=qp[5]+(vp[24]-vp[15])/4.
        qp[3]=qp[4]+(vp[15]-vp[8])/3.
        qp[2]=qp[3]+(vp[8]-vp[3])/2.
        qp[1]=qp[3]+(vp[8]+vp[3])/2.

        # for internal usage 
        result={}
        result['vm']=vm 
        result['vp']=vp 
        result['qv']=qv 
        result['q'] =q 


        # for external usage
        result['qs'] =q[0]
        result['g'] =q[1]
        result['u']=0.5*(qp[1]+qm[1])
        result['d']=0.5*(qp[2]+qm[2])
        result['s']=0.5*(qp[3]+qm[3])
        result['c']=0.5*(qp[4]+qm[4])
        result['b']=0.5*(qp[5]+qm[5])
        result['ub']=0.5*(qp[1]-qm[1])
        result['db']=0.5*(qp[2]-qm[2])
        result['sb']=0.5*(qp[3]-qm[3])
        result['cb']=0.5*(qp[4]-qm[4])
        result['bb']=0.5*(qp[5]-qm[5])

        return result



