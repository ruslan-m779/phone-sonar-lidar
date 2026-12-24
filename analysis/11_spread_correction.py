"""Step 11: can the 19 cm correction in scan 2 simply be spread over the time before it? (No.)

The cloud has no times. A point is dated by the images that could see it. Points seen after the jump are left out.
Run from the project folder: .venv/bin/python analysis/11_spread_correction.py     (25 s)
"""
import sys; sys.path.insert(0,"."); import numpy as np, time
from scipy.spatial.transform import Rotation as Ro
from sonar.lidar import *
A,B="data/ipad/room_20261221_114309","data/ipad/room_20261221_120810"; t0=time.time()
p0,n0,_=read_ply(A+".ply"); p,n,_=read_ply(B+".ply"); W=turn_z(-wall_angle(n0)); p0,n0=p0@W.T,n0@W.T
i=np.unique(np.floor(p/.02).astype(int),axis=0,return_index=True)[1]; p,n=p[i],n[i]
q=np.loadtxt(B+"_poses.csv",delimiter=",",skiprows=1); T=q[:,0]-q[0,0]
M=np.array([[1,0,0],[0,0,-1],[0,1,0.]]); X=q[:,1:4]@M.T; Q=np.einsum("ij,njk->nik",M,Ro.from_quat(q[:,4:8]).as_matrix())
a,b=np.searchsorted(T,192.48),np.searchsorted(T,192.57)
C=Q[b]@Q[a].T; c=X[b]-C@X[a]; print("C deg",np.degrees(np.linalg.norm(Ro.from_matrix(C).as_rotvec())).round(2))
f=213/2; w,h=128,96; near=np.zeros((2,len(p))); tm=np.zeros(len(p)); 
for k in range(0,len(T),30):
    if a<=k<=b: continue
    v=(p-X[k])@Q[k]; d=-v[:,2]; u=(v[:,0]/np.maximum(d,.01)*f+w/2); r=(-v[:,1]/np.maximum(d,.01)*f+h/2)
    ok=np.flatnonzero((d>.25)&(d<5)&(u>=0)&(u<w)&(r>=0)&(r<h)&(np.einsum("ij,ij->i",X[k]-p,n)>.17*d))
    px=(r[ok].astype(int)*w+u[ok].astype(int)); z=np.full(w*h,9.); np.minimum.at(z,px,d[ok])
    s=ok[d[ok]<z[px]+.35]; g=1/d[s]**2; near[int(k>b),s]+=g
    if k<a: tm[s]+=g*k
pre=(near[0]>0)&(near[1]==0); post=(near[1]>0)&(near[0]==0); print("only before",pre.mean().round(2),"only after",post.mean().round(2),"time",round(time.time()-t0))
kk=np.zeros(len(p)); kk[pre]=tm[pre]/near[0,pre]
way=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X,axis=0),axis=1))]; turn=np.r_[0,np.cumsum(np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n",Q[1:],Q[:-1])-1)/2,-1,1))))]
sel=pre|post; rng=np.random.default_rng(0)
rv=Ro.from_matrix(C).as_rotvec(); mid=X[a]
def fix(s):    # s: share of the correction per point; screw about the position at the jump
    R=Ro.from_rotvec(rv*s[:,None]).as_matrix(); sh=X[b]-X[a]
    return np.einsum("nij,nj->ni",R,p-mid)+mid+sh*s[:,None], np.einsum("nij,nj->ni",R,n)
frac=lambda y: np.interp(kk,np.arange(len(T)),np.minimum(y/y[a],1))*pre
ways={"none":np.zeros(len(p)),"all at once":pre*1.,"time":frac(T),"path":frac(way),"turning":frac(turn),"path, from 20 s":np.clip((np.interp(kk,np.arange(len(T)),way)-way[1200])/(way[a]-way[1200]),0,1)*pre}
for nm,s in ways.items():
    P,N=fix(s); P,N=P[sel],N[sel]; R,t=align(P,N,p0,n0); j=rng.choice(len(P),120000); d=np.abs(distance(P[j]@R.T+t,N[j]@R.T,p0,n0)); ok=np.isfinite(d); d=d[ok]
    pa=patches(P,N,least=60); print(f"{nm:16s} seen {ok.mean():.2f} median {1000*np.median(d):5.1f} mm  <2cm {np.mean(d<.02):.2f}  <5cm {np.mean(d<.05):.2f}  doubled {100*np.mean(pa[:,7]>0):.1f}%  ({round(time.time()-t0)} s)",flush=True)
