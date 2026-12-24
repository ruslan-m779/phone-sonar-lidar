"""Step 12: does the repair in the app work in the real flat? Known answer: scan 1 is the world, the path is that of scan 2.

Depth images are computed from scan 1, with a drift of up to 0.19 m and 3 degrees that disappears at 192.5 s.
Run: .venv/bin/python analysis/12_repair_on_real_flat.py      (about 50 s; numbers in docs/lab_report/repair.json)
"""
import json, subprocess, sys, tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Ro

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from sonar.lidar import *

F=Path(tempfile.gettempdir())/"repair_test"; F.mkdir(exist_ok=True); D=str(ROOT/"data/ipad/room_20261221_")
M=np.array([[1,0,0],[0,0,-1],[0,1,0.]]); w,h,f=256,192,213.
p0,n0,c0=read_ply(D+"114309.ply"); W=turn_z(-wall_angle(n0)); p0=p0@W.T; n0=n0@W.T
if not (F/"fit.npz").exists(): np.savez(F/"fit.npz",*align(*read_ply(D+"120810.ply")[:2],p0,n0))
z=np.load(F/"fit.npz"); R,t=z["arr_0"],z["arr_1"]
q=np.loadtxt(D+"120810_poses.csv",delimiter=",",skiprows=1); T=q[:,0]-q[0,0]
X=(q[:,1:4]@M.T)@R.T+t; Q=np.einsum("ij,njk->nik",R@M,Ro.from_quat(q[:,4:8]).as_matrix())      # z up, on scan 1
K=np.array([k for k in range(0,len(T),18) if not 192.4<T[k]<193.1]); tj=192.5                    # every 0.3 s
def drift(u):      # uneven: mostly between 60 and 90 s and between 140 and 150 s; gone after the jump
    s=0.45*np.clip((u-60)/30,0,1)+0.35*np.clip((u-140)/10,0,1)+0.2*u/tj; s=s*(u<tj)
    A=np.eye(4); A[:3,:3]=turn_z(np.radians(3)*s); A[:3,3]=np.array([0.08,-0.17,0.01])*s; return A
def one(k):
    rng=np.random.default_rng(k); v=(p0-X[k])@Q[k]; d=-v[:,2]; ok=np.flatnonzero((d>.2)&(d<6)); u=v[ok,0]/d[ok]*f+127.5; r=-v[ok,1]/d[ok]*f+95.5
    m=(u>-.5)&(u<w-.5)&(r>-.5)&(r<h-.5); ok,u,r=ok[m],u[m],r[m]; g=np.einsum("ij,ij->i",X[k]-p0[ok],n0[ok])>0; ok,u,r=ok[g],u[g],r[g]
    dep=np.full((h,w),np.inf); idx=np.zeros((h,w),int); ui,ri=np.round(u).astype(int),np.round(r).astype(int)
    size=np.clip(.012*f/d[ok]/2,.0,4).round().astype(int)
    for a in range(-4,5):
        for b in range(-4,5):
            e=(size>=max(abs(a),abs(b))); U,V=ui[e]+a,ri[e]+b; i=(U>=0)&(U<w)&(V>=0)&(V<h); o=ok[e][i]; o2=np.argsort(-d[o]); U,V,o=U[i][o2],V[i][o2],o[o2]
            better=d[o]<dep[V,U]-.0; U,V,o=U[better],V[better],o[better]; dep[V,U]=d[o]; idx[V,U]=o
    good=np.isfinite(dep); dep=np.where(good,dep*(1+.005*rng.normal(size=dep.shape)),0)
    enc=(np.clip((dep*5000).round(),0,32767).astype(np.uint16)<<1)|good; col=c0[idx]
    P=np.eye(4); P[:3,:3]=Q[k]; P[:3,3]=X[k]; Y=np.eye(4); Y[:3,:3]=M.T
    B=Y@drift(T[k])@P                                                                              # y up, as ARKit reports
    J=np.eye(4) if T[k]<tj else Y@np.linalg.inv(drift(tj-1e-6))@Y.T
    c4=lambda a:a.T.astype("<f4").tobytes()
    return np.float64(T[k]).tobytes()+np.array([f,f,127.5,95.5],"<f4").tobytes()+c4(B)+np.int32(T[k]>=tj).tobytes()+c4(J)+enc.astype("<u2").tobytes()+col.astype("u1").tobytes()

if __name__=="__main__":
    app=ROOT/"ipad/RoomScanner"
    build=subprocess.Popen(["swiftc","-O","-D","DEBUG","-o",F/"repair",*[app/f"{n}.swift" for n in ("DepthFrame","VoxelMap","PLY","SimulatedRoom","FrameStore","Repair")],ROOT/"tests/swift_repair/main.swift"])
    with Pool(6) as po, open(F/"flat.rsf","wb") as o:
        o.write(b"RSF1"+np.array([w,h],"<i4").tobytes())
        for b in po.imap(one,K,8): o.write(b)
    assert build.wait()==0
    print(subprocess.run([F/"repair",F/"flat.rsf",F/"flat"],check=True,capture_output=True,text=True).stdout)
    a=np.loadtxt(F/"flat.csv",delimiter=",",skiprows=1); true=X[K]@M; res={}; clouds={}
    for nm,c in (("before",a[:,1:4]),("after",a[:,4:7])):
        e=np.linalg.norm(c-true,axis=1); p,n,_=read_ply(F/f"flat_{nm}.ply"); clouds[nm]=p,n; i=np.random.default_rng(0).choice(len(p),150000)
        d=np.abs(distance(p[i],n[i],p0,n0)); d=d[np.isfinite(d)]
        res[nm]=dict(worst_position_mm=1000*e.max(),median_mm=1000*np.median(d),within_2cm=100*np.mean(d<.02),within_5cm=100*np.mean(d<.05),doubled_percent=100*np.mean(patches(p,n)[:,7]>0),error_mm=(1000*e).tolist())
    (ROOT/"docs/lab_report/repair.json").write_text(json.dumps({k:{a:b for a,b in v.items() if a!="error_mm"} for k,v in res.items()},indent=1)+"\n")
    print({k:{a:round(b,1) for a,b in v.items() if a!="error_mm"} for k,v in res.items()})
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False}); low=np.median(p0[(n0[:,2]>.95)&(p0[:,2]<-1.2),2])
    fig,ax=plt.subplots(1,3,figsize=(11.5,4.6),gridspec_kw=dict(width_ratios=[1,1,1.35]))
    for x,nm,c,l in ((ax[0],"before","#eb6834","a) Before the repair"),(ax[1],"after","#2a78d6","b) After the repair")):
        p,n=clouds[nm]; k=np.abs(p[:,2]-low-1.75)<.1; x.scatter(p[k,0],p[k,1],s=.25,c=c,rasterized=True,linewidths=0)
        x.set(aspect="equal",xlabel="x (m)",ylabel="y (m)",xlim=(-1.8,2.6),ylim=(-1.3,4.6)); x.set_title(l,loc="left")
        ax[2].plot(T[K],np.array(res[nm]["error_mm"])/10,c=c,lw=1.8,label=nm+" the repair")
    ax[2].axvline(tj,c="0.6",lw=1,ls=":"); ax[2].text(tj+3,17,"correction\nby ARKit",color="0.35",fontsize=8); ax[2].legend(fontsize=8,loc="upper left")
    ax[2].set(xlabel="time (s)",ylabel="error of the iPad's position (cm)",ylim=(0,None)); ax[2].set_title("c) Error of the position",loc="left")
    fig.tight_layout(); fig.savefig(ROOT/"docs/lab_report/fig/repair.pdf",dpi=220)
