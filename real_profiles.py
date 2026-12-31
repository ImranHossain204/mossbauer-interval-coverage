"""
real_profiles.py -- thickness, field-distribution width and source line width of
the six measured spectra (table 5, figures 3c, 3d and 6, supplementary table S12).

Thick distribution model, AR(p) generalised least squares with one covariance per
spectrum, taken from the thick OLS residual at a source width of 0.12 mm/s.
  t05, t5 : t fixed on a grid, all else refitted, amplitude bound a <= 0.5 or 5
  sB      : sigma_B fixed on a grid, all else refitted (a <= 0.5)
  src     : refits with source widths from 0.097 to 0.25 mm/s
  num     : refits with a finer and a wider velocity grid
Delta chi2 = (SS - SS_min) / s2 with s2 = SS_min / 502 held fixed.

Usage: python real_profiles.py
Output: results/real_profiles.npy (one record per spectrum)
"""
import time
import numpy as np
from scipy.optimize import least_squares

import models as M
import gls
import simulator as S
from fit_real_week1 import load
from eval_classical import full_start

F = "D"
t00 = time.time()


def fixed(v,y,B,W,j,val,starts,amax=0.5):
    lo,hi=M.bounds(F,True); hi=hi.copy(); hi[5]=amax; idx=[k for k in range(7) if k!=j]
    def full(p): q=np.empty(7); q[idx]=p; q[j]=val; return q
    best=None
    for s in starts:
        s=np.asarray(s)[idx]; l,h=lo[idx],hi[idx]; s=np.clip(s,l+1e-7*(h-l),h-1e-7*(h-l))
        r=least_squares(lambda p:M.residual(full(p),v,y,F,True,B,W),s,bounds=(l,h),x_scale='jac',max_nfev=400)
        if best is None or r.cost<best[0]: best=(r.cost,full(r.x))
    return 2*best[0],best[1]
def profile(v,y,B,W,j,grid,qb,amax=0.5):
    # sweep outward from the optimum, then back, so neighbours seed each other
    n=len(grid); C=np.full(n,np.inf); Q=np.zeros((n,7)); i0=int(np.argmin(abs(grid-qb[j])))
    up=list(range(i0,n)); dn=list(range(i0,-1,-1))
    for order in (up,dn):
        prev=qb
        for i in order:
            c,q=fixed(v,y,B,W,j,grid[i],[prev,qb],amax)
            if c<C[i]: C[i],Q[i]=c,q
            prev=Q[i]
    for order in (range(n-2,-1,-1),range(1,n)):
        for i in order:
            k=i+1 if order.step<0 else i-1
            c,q=fixed(v,y,B,W,j,grid[i],[Q[k]],amax)
            if c<C[i]: C[i],Q[i]=c,q
    return C,Q

if __name__ == "__main__":
    data=load(); rng=np.random.default_rng(97531); base={}; out={}
    for name,(v,y,B) in data.items():
        st=[]
        for _ in range(6):
            tr=S.draw(rng,F,True); st.append(full_start(tr['th'],tr['t'],F,y))
        q,ss,_=M.fit(v,y,F,True,B,st); p,_,_,_,W=gls.select_ar(M.residual(q,v,y,F,True,B)); base[name]=(q,W,st,p)
    tg=np.round(np.r_[0.05,0.1,0.15,0.2,np.arange(0.25,1.0,0.125),np.arange(1.0,4.01,0.1),np.arange(4.25,8.01,0.25),np.arange(8.5,12.1,0.5)],4)
    GS=[0.097,0.10,0.11,0.12,0.13,0.14,0.15,0.17,0.20,0.25]
    for name,(v,y,B) in data.items():
        q0,W,st,p=base[name]; M.set_source_width(0.12)
        qb,sb,_=M.fit(v,y,F,True,B,[q0]+st[:3],W=W); s2=sb/(512-7-3)
        lo,hi=M.bounds(F,False); 
        thin_st=[np.r_[q0[:4],min(q0[4]+0.12,0.85),min(q0[5]*q0[6],0.4)]]+[np.r_[s[:4],s[4]+0.1,0.1] for s in st[:3]]
        qt,sst,_=M.fit(v,y,F,False,B,thin_st,W=W)
        rec=dict(p=p,qb=qb,sb=sb,s2=s2,thin=(qt,sst),v=v,y=y)
        rec['t05']=(tg,)+profile(v,y,B,W,6,tg,qb,0.5)
        rec['t5']=(tg,)+profile(v,y,B,W,6,tg,qb,5.0)
        sg=np.round(np.r_[0.01,np.arange(0.02,1.501,0.02)],4)
        rec['sB']=(sg,)+profile(v,y,B,W,2,sg,qb,0.5)
        src=[]
        for g in GS:
            M.set_source_width(g); q,s,_=M.fit(v,y,F,True,B,[qb,q0]+st[:4]+[r[1] for r in src[-1:]],W=W); src.append((g,q,s))
        # source width and sigma_B jointly
        M.set_source_width(0.12); rec['src']=src
        # numerical grid check
        num=[]
        for npt,half in ((4096,16.),(16384,16.),(8192,32.)):
            M.E=np.linspace(-half,half,npt); M.DE=M.E[1]-M.E[0]; k=np.arange(npt); M._lag=np.where(k>npt//2,k-npt,k)*M.DE; M.set_source_width(0.12)
            q,s,_=M.fit(v,y,F,True,B,[qb],W=W); num.append((npt,half,q,s))
        M.E=np.linspace(-16.,16.,4096); M.DE=M.E[1]-M.E[0]; k=np.arange(4096); M._lag=np.where(k>2048,k-4096,k)*M.DE; M.set_source_width(0.12)
        rec['num']=num; out[name]=rec
        def rng_(g,c,lev):
            d=(c-sb)/s2; ok=np.where(d<=lev)[0]
            if len(ok)==0: return None
            a,b=ok[0],ok[-1]; L=g[a] if a==0 else np.interp(-lev,[-d[a-1],-d[a]],[g[a-1],g[a]]); H=g[b] if b==len(g)-1 else np.interp(lev,[d[b],d[b+1]],[g[b],g[b+1]])
            return (round(float(L),3),'edge' if a==0 else '',round(float(H),3),'edge' if b==len(g)-1 else '')
        print('\n==',name,'AR',p,'t %.3f sB %.4f B0 %.3f Ga %.3f a %.3f'%(qb[6],qb[2],qb[1],qb[4],qb[5]),'| thin sB %.4f cost dX2 %.2f dBIC(profiled scale) %.2f'%(qt[2],(sst-sb)/s2,512*np.log(sst/sb)-np.log(512)))
        for lab in ('t05','t5'):
            g,c,Q=rec[lab]; d=(c-sb)/s2; print(lab,'t range 1:',rng_(g,c,1),'3.84:',rng_(g,c,3.84),'| t=.05,.1,.25:',np.round(d[[0,1,4]],1),'a there',np.round(Q[[0,1,4],5],2))
            for lev in (1,3.84): m=d<=lev; print('   sB over dX2<=%.2f: %.3f-%.3f'%(lev,Q[m,2].min(),Q[m,2].max()))
        g,c,Q=rec['sB']; print('sB profile 1:',rng_(g,c,1),'3.84:',rng_(g,c,3.84),'min d',((c-sb)/s2).min())
        print('source:',' | '.join('%.3f sB %.3f t %.2f Ga %.3f d %+.2f'%(gg,q[2],q[6],q[4],(s-sb)/s2) for gg,q,s in src))
        print('numerics:',[(a,b,'sB %.4f t %.3f d %+.3f'%(q[2],q[6],(s-sb)/s2)) for a,b,q,s in num],'%.0f s'%(time.time()-t00),flush=True)
        np.save('results/real_profiles.npy',out,allow_pickle=True)
