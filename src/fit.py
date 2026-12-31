# landmark positions (cm; x: cat's left, y: up, z: forward) and one camera per picture, solved together
import numpy as np, json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
P0={'eyeIn':(1.15,-.45,3.7),'eyeOut':(2.8,.35,2.5),'nose':(0,-2.7,5.7),'nostril':(.8,-2.6,5.0),'mouth':(0,-3.8,5.0),'chin':(0,-4.7,4.3),'earIn':(1.7,3.4,.6),'earOut':(4.0,1.8,-1.4)}
O={
'F':dict(eyeInR=(1030,1085),eyeOutR=(797,945),eyeInL=(1385,1070),eyeOutL=(1615,920),nose=(1210,1425),nostrilR=(1085,1390),nostrilL=(1350,1390),mouth=(1218,1570),chin=(1228,1730),earInR=(960,490),earInL=(1425,470),earOutR=(560,690),earOutL=(1810,690)),
'S':dict(eyeInL=(1525,2560),eyeOutL=(1738,2425),eyeInR=(1308,2545),eyeOutR=(1238,2440),nose=(1285,2785),nostrilL=(1415,2765),nostrilR=(1258,2745),mouth=(1345,2925),chin=(1390,3005),earInL=(1725,2050),earOutL=(2080,2260),earInR=(1480,2040)),
'14.5':dict(eyeOutR=(400,705),eyeInR=(605,722),nose=(888,832),nostrilR=(795,870),mouth=(858,985),chin=(845,1085),earInR=(230,480),earOutR=(70,690)),
'14.75':dict(eyeOutR=(635,712),eyeInR=(815,728),nose=(1060,820),nostrilR=(1000,865),mouth=(1020,985),chin=(960,1070),earInR=(380,460),earOutR=(130,690)),
'15.5':dict(eyeOutR=(700,697),eyeInR=(850,705),nose=(1070,830),nostrilR=(1005,865),mouth=(1005,1000),chin=(945,1060),earInR=(390,440),earOutR=(110,690))}
C={'F':(1154,1100,3000,0),'S':(1500,2000,2900,-35),'14.5':(540,960,1500,55),'14.75':(540,960,1500,72),'15.5':(540,960,1500,82)}
ks=list(P0); cs=list(O)
def pts(q):
    d={}
    for i,k in enumerate(ks):
        x,y,z=q[i]
        if P0[k][0]==0: d[k]=np.array((0,y,z))
        else: d[k+'L']=np.array((x,y,z)); d[k+'R']=np.array((-x,y,z))
    return d
def proj(c,X,cx,cy):   # c: rotvec(3), t(3), log f
    Y=R.from_rotvec(c[:3]).apply(X)+[c[3],c[4],-np.exp(c[5])]   # camera looks along -z
    f=np.exp(c[6]); return np.stack([cx+f*Y[:,0]/-Y[:,2],cy-f*Y[:,1]/-Y[:,2]],-1)
def unpack(v): n=len(ks)*3; return v[:n].reshape(-1,3),v[n:].reshape(-1,7)
def res(v):
    q,c=unpack(v); d=pts(q); r=[]
    for k,cc in zip(cs,c):
        cx,cy,f,yw=C[k]; n=list(O[k]); p=proj(cc,np.array([d[a] for a in n]),cx,cy); s={'F':10,'S':9}.get(k,8)
        w=np.array([.5 if a[:3] in('ear','chi') else 1 for a in n])[:,None]
        r.append(((p-np.array([O[k][a] for a in n]))/s*w).ravel()); r.append([(cc[6]-np.log(f))/.12])
    r.append(((q-np.array([P0[k] for k in ks]))/1.2).ravel()); d_=np.array([d['eyeInL']+d['eyeOutL']])[0]/2; r.append([(d_[0]*2-3.9)/.02,(d_[1])/.02])   # scale and origin
    return np.concatenate(r)
v=[np.array([P0[k] for k in ks],float).ravel()]
for k in cs:
    cx,cy,f,yw=C[k]; o=O[k]; m=np.mean(list(o.values()),0); sp=np.ptp(np.array(list(o.values())),0).max(); d=f*9/sp
    v.append(np.r_[R.from_euler('y',yw,degrees=True).as_rotvec(),(m[0]-cx)/f*d,(cy-m[1])/f*d,np.log(d),np.log(f)])
s=least_squares(res,np.concatenate(v),loss='soft_l1',x_scale='jac',max_nfev=600); q,c=unpack(s.x); d=pts(q)
for k,x in zip(ks,q): print(f'{k:8}',np.round(x,2))
for k,cc in zip(cs,c):
    cx,cy,*_=C[k]; n=list(O[k]); p=proj(cc,np.array([d[a] for a in n]),cx,cy); e=np.linalg.norm(p-np.array([O[k][a] for a in n]),axis=1); print(k,'dist',round(float(np.exp(cc[5])),1),'f',round(float(np.exp(cc[6]))),'yaw/pitch/roll',np.round(R.from_rotvec(cc[:3]).as_euler('yxz',degrees=True),0),'px err',{a:int(x) for a,x in zip(n,e)})
json.dump({'P':{k:list(map(float,x)) for k,x in zip(ks,q)},'cam':{k:list(map(float,cc)) for k,cc in zip(cs,c)},'c0':{k:C[k][:2] for k in cs}},open('fit.json','w'))
