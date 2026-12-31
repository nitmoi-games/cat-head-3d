# head+neck as one skin from smooth-joined volumes; ears as curved leaves whose outline is read off photo F
import numpy as np, json
from scipy.spatial.transform import Rotation as R
J=json.load(open('fit.json')); P={k:np.array(v) for k,v in J['P'].items()}
SIZE={'F':(2309,2003),'S':(3000,4000),'14.5':(1080,1920),'14.75':(1080,1920),'15.5':(1080,1920)}
def cam(k): c=np.array(J['cam'][k]); return R.from_rotvec(c[:3]),np.array([c[3],c[4],-np.exp(c[5])]),float(np.exp(c[6])),J['c0'][k]
def proj(k,X):
    r,t,f,c=cam(k); Y=r.apply(X)+t; return np.stack([c[0]+f*Y[:,0]/-Y[:,2],c[1]-f*Y[:,1]/-Y[:,2]],-1),-Y[:,2]
def eyepos(k): r,t,f,c=cam(k); return r.inv().apply(-t)
def ray(k,uv): r,t,f,c=cam(k); uv=np.atleast_2d(uv).astype(float); d=np.stack([(uv[:,0]-c[0])/f,-(uv[:,1]-c[1])/f,-np.ones(len(uv))],-1); d=r.inv().apply(d); return eyepos(k),d/np.linalg.norm(d,axis=1,keepdims=True)
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
# ---- volumes
f4=np.float32
def ell(p,c,r): q=p-np.asarray(c,f4); r=np.asarray(r,f4); a=np.sqrt(((q/r)**2).sum(-1)); b=np.sqrt(((q/r**2)**2).sum(-1)); return a*(a-1)/np.maximum(b,1e-6)
def cone(p,a,b,ra,rb):
    a,b=np.array(a,np.float32),np.array(b,np.float32); d=b-a; h=np.clip((p-a)@d/(d@d),0,1); return np.linalg.norm(p-a-h[...,None]*d,axis=-1)-(ra+(rb-ra)*h)
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b+(a-b)*h-k*h*(1-h)
def pseg(p,pts,ax=(0,1)):   # distance to a polyline
    d=np.full(p.shape[:-1],9.,np.float32)
    for a,b in zip(pts[:-1],pts[1:]): d=np.minimum(d,cone(p,a,b,0,0))
    return d
# eyeball (cat's left): both corners of the lids lie on it, and it looks square to the line between them
mid=(P['eyeIn']+P['eyeOut'])/2; EA=nrm(P['eyeOut']-P['eyeIn']); EN=np.array([.42,.10,.90])/np.linalg.norm([.42,.10,.90]); EN=nrm(EN-EA*(EN@EA)); EB=np.cross(EN,EA); EB=EB*np.sign(EB[1]); ER=1.26; EC=mid-EN*np.sqrt(1.31**2-np.sum((P['eyeOut']-P['eyeIn'])**2)/4); LID=.065
# the round volumes of the head. Their places and sizes (face.json) are solved from the outlines and marks of seven pictures at once: src/joint.py
_F=json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'face.json'))); HP=np.array(_F['H']); HK=_F['k']; BC=np.array(_F['swell'],np.float32)
def sdfH(m):
    d=None; n=len(HK)
    for i,(name,k) in enumerate(HK):
        a=HP[i*6:i*6+6]; e=ell(m,a[:3],np.exp(a[3:])); d=e if d is None else smin(d,e,k)
        if name=='muz': b=HP[n*6:n*6+6]; d=smin(d,cone(m,(0,b[0],b[1]),(0,b[2],b[3]),b[4],b[5]),.9)          # bridge
        if name=='brow': d=smin(d,np.linalg.norm(m-EC.astype(np.float32),axis=-1)-(ER+.07),.30)                 # the lids lie on the eyeball
    for c,w in zip(BC,HP[n*6+6:]): d=d-f4(w)*np.exp(-((m-c[:3])**2).sum(-1)/c[3]**2)
    return d
# lines of the nose and the mouth on this surface (cat's left, |x|), carried over from the pixels of the photos by src/export.py
LN={k:np.array(v,np.float32) for k,v in _F['lines'].items()}
def inpoly(x,y,q):   # signed distance to a closed polygon, >0 inside
    d=np.full(x.shape,9.,np.float32); w=np.zeros(x.shape,bool)
    for (ax,ay),(bx,by) in zip(q,np.roll(q,-1,0)):
        ex,ey=bx-ax,by-ay; h=np.clip(((x-ax)*ex+(y-ay)*ey)/(ex*ex+ey*ey+1e-9),0,1); d=np.minimum(d,np.hypot(x-ax-h*ex,y-ay-h*ey)); c=((ay>y)!=(by>y)); w^=c&(x<ax+(y-ay)*ex/(ey if abs(ey)>1e-9 else 1e-9))
    return np.where(w,d,-d)
def details(m):
    k=(m[...,2]>2.2)&(m[...,0]<2.4)&(m[...,1]>-4.6)&(m[...,1]<-1.4); out=np.zeros(m.shape[:-1],np.float32)
    if not k.any(): return out
    q=m[k]; g=lambda n,w,h:h*np.exp(-(pseg(q,LN[n])/w)**2); f=q[:,2]>4.4
    o=g('nos',.07,.13)+.07*np.exp(-(pseg(q,LN['nos']-np.float32([0,.07,0]))/.15)**2)+g('crease',.06,.045)+g('phil',.04,.08)+g('mouth',.09,.12)*np.clip((1.35-q[:,0])/1.0,.12,1); sw=lambda c,r,h:h*np.exp(-(((q-np.float32(c))/np.float32(r))**2).sum(-1)); o-=sw((0,-2.22,5.95),(.24,.26,.5),.07)+sw((.42,-3.02,5.25),(.42,.34,.6),.045)+sw((1.0,-3.25,4.75),(.45,.30,.6),.05); o+=sw((0,-3.62,5.0),(.75,.24,.6),.0)+sw((1.15,-4.05,4.2),(.40,.42,.7),.06); l=inpoly(q[:,0],q[:,1],LN['leather'][:,:2]); l=np.clip(l/.07+.5,0,1); o-=.032*l*l*(3-2*l)*f; out[k]=o; return out
LIDS=(-.35,1.55,1.0)
def sdf0(p):
    p=np.asarray(p,np.float32); m=np.stack([np.abs(p[...,0]),p[...,1],p[...,2]],-1); d=sdfH(m)
    # the skin around the opening lies on the eyeball all the way round, so no gap shows at the corners
    # and rises from its edge like the side of a bowl: steep toward the bridge of the nose, gently everywhere else
    q=m-EC.astype(np.float32); a,b,c=[q@e.astype(np.float32) for e in(EA,EB,EN)]; R_=ER+LID; l=np.sqrt((a/.90)**2+((b-.04)/.78)**2); e=np.maximum(l-1,0)*.84; k=np.clip((.1-a/.9)/.6,0,1); k=k*k*(3-2*k)
    j=np.minimum(1/np.maximum(l,1e-3),1); h=np.sqrt(np.maximum(R_*R_-(a*a+b*b)*j*j,.35**2)); cut=np.where((c>.2)&(l<2.2),(c-h-(LIDS[0]+LIDS[1]*k)*e-LIDS[2]*e*e)*h/R_,-9); d=-smin(-d,-cut,.06)
    d=smin(d,cone(m,(0,-1.6,-2.9),(0,-9.5,-4.0),3.35,5.6),1.0)                 # neck
    d=smin(d,ell(m,(0,-14.5,-3.8),(6.9,6.8,6.3)),3.0)                         # chest
    d=d+details(m)       # nostrils, the crease of the wing, philtrum, mouth; the leather stands a little proud of the coat
    return d
# ---- where the ear grows out of the head: a mound that hugs the back of the leaf and thins out up the ear, a bowl dug in front of it, and the small fold on the outer edge
_R=None
def earroot():
    global _R
    if _R is None:
        from scipy.spatial import cKDTree; from scipy.ndimage import zoom
        g,N,t,u,v,_=ear(); g,N=[zoom(a.reshape(52,33,3),(2,2,1),order=1) for a in(g,N)]; u,v=[zoom(a.reshape(52,33),2,order=1) for a in(u,v)]; N=nrm(N); q=np.clip((v+.2)/.62,0,1); e=np.abs(u)
        r=.42*(1-q)**1.4+.085; r=r*(1-.62*np.clip(u,0,1)**2*np.clip(1-v*2,0,1))*(1-.60*np.clip(-u*1.3,0,1)**2*np.clip(1.3-v*4,0,1)); k=(v<.40); c_=g[:,32:34].mean(1,keepdims=True); f=(1-.05-.30*np.clip((v-.02)/.40,0,1)*e**2)[...,None]; A=((c_+(g-c_)*f)-N*(r+.015)[...,None])[k],r[k]
        rb=np.interp(v,[-.2,-.05,.15,.4,.6],[.28,.42,.62,.75,.8])*(1-.35*e**2); k=(e<.80)&(v>-.17)&(v<.62); B=(g+N*(rb-.045)[...,None])[k],rb[k]
        i=np.arange(2,30); E=g[i,-1]; out=nrm(E-g[i,-12]); fold=E+out*(-.16+.10*np.sin(np.linspace(0,np.pi,len(i))))[:,None]+N[i,-1]*(.16+.10*np.sin(np.linspace(0,np.pi,len(i))))[:,None]; rf=.09+.05*np.sin(np.linspace(.0,np.pi,len(i))); _R=[(cKDTree(c),c,s) for c,s in(A,B,(fold,rf))]
        g=ear()[0]; _R.append((cKDTree(g),g,0))
    return _R
def balls(p,j,far=2.4):
    T,c,r=earroot()[j]; d,i=T.query(p,k=20,distance_upper_bound=far,workers=2); i_=np.minimum(i,len(c)-1); return np.where(np.isfinite(d),d-r[i_],9.).min(-1)
def sdf(p):   # big jobs are cut into pieces and run side by side
    p=np.asarray(p,np.float32)
    if p.size<240000: return sdf_(p)
    from concurrent.futures import ThreadPoolExecutor as TP
    q=p.reshape(-1,3); c=np.array_split(np.arange(len(q)),max(2,len(q)//40000+1)); earroot()
    with TP(8) as e: r=list(e.map(lambda i:sdf_(q[i[0]:i[-1]+1]),c))
    return np.concatenate(r).reshape(p.shape[:-1])
def sdf_(p):
    p=np.asarray(p,np.float32); d=np.array(sdf0(p)); a=np.abs(p[...,0]); k=(a<7.2)&(p[...,1]>-1.2)&(p[...,1]<5.5)&(p[...,2]>-5.2)&(p[...,2]<3)
    if k.any():
        q=p[k].copy(); q[:,0]=np.abs(q[:,0]); e=d[k]; e=smin(e,balls(q,0),np.interp(q[:,0],[1.3,1.8,2.4,3.3,4.2],[.12,.45,.80,.85,.20])); b=balls(q,1); e=-smin(-e,b,.30); e=smin(e,balls(q,2),.16); d[k]=e
    return d
def earnear(p):   # 1 on the ear, 0 away from it: how much of the ear's turning the skin takes along
    q=np.array(p,float); q[:,0]=np.abs(q[:,0]); T=earroot()[3][0]; d=T.query(q)[0]; h=np.clip(1-d/1.5,0,1); return h*h*(3-2*h)
def headquad(c):   # bare head near the ear as d = k + b.x + x.A.x (x from the ear's axis): lets the skin slide along the head when the ear turns
    rng=np.random.default_rng(1); x=rng.uniform(-4,4,(400000,3)).astype(np.float32); p=x+c.astype(np.float32); d=sdf0(p); k=(np.linalg.norm(x,axis=1)<3.9)&(p[:,0]>.2)&(np.abs(d)<.9); x,d=x[k],d[k]; a,b,z=x.T
    M=np.stack([1+0*a,a,b,z,a*a,b*b,z*z,2*a*b,2*a*z,2*b*z],1); q=np.linalg.lstsq(M,d,rcond=None)[0]; print('head near the ear: error',np.std(M@q-d).round(3),'cm'); return q
# ---- collar: a flat ring through the places where it shows in the photos and the video
def ring(n=220):
    o=np.array([0,-3.45,-2.9]); fz=nrm(np.array([0,-.53,1.])); a=np.linspace(0,2*np.pi,n,endpoint=False); d=np.stack([np.sin(a),0*a,0*a],-1)+np.cos(a)[:,None]*fz; s=np.linspace(1.5,9,300)
    V=np.stack([sdf0((o+d*x).astype(np.float32)) for x in s],1); r=s[(V>0).argmax(1)]
    from scipy.ndimage import gaussian_filter1d as gf; r=gf(r,7,mode='wrap'); C=o+d*r[:,None]; T=nrm(np.roll(C,-1,0)-np.roll(C,1,0)); N=gf(grad(C.astype(np.float32),.3),5,axis=0,mode='wrap'); N=nrm(N-T*(N*T).sum(1)[:,None]); B=np.cross(N,T); B*=np.sign(B[:,1:2]); return a,C,N,B,T
def grad(p,e=.02):
    g=np.stack([sdf(p+np.eye(3,dtype=np.float32)[i]*e)-sdf(p-np.eye(3,dtype=np.float32)[i]*e) for i in range(3)],-1); return nrm(g)
def axis(a,b,f):   # spacing f(x)
    x=[a]
    while x[-1]<b: x.append(x[-1]+f(x[-1]))
    return np.array(x,np.float32)
def nets(X,Y,Z):
    G=np.stack(np.meshgrid(X,Y,Z,indexing='ij'),-1); V=sdf(G); s=V<0
    nx,ny,nz=V.shape; cnt=np.zeros((nx-1,ny-1,nz-1),np.float32); acc=np.zeros((nx-1,ny-1,nz-1,3),np.float32); cor=[(i,j,k) for i in(0,1) for j in(0,1) for k in(0,1)]
    sl=lambda o:tuple(slice(q,n-1+q) for q,n in zip(o,V.shape))
    for a in cor:
        for x in range(3):
            if a[x]: continue
            b=list(a); b[x]=1; va,vb=V[sl(a)],V[sl(b)]; c=(va<0)!=(vb<0); t=np.where(c,va/np.where(va==vb,1,va-vb),0)[...,None]; q=G[sl(a)]*(1-t)+G[sl(b)]*t; acc+=q*c[...,None]; cnt+=c
    use=cnt>0; idx=np.full(use.shape,-1,np.int64); idx[use]=np.arange(use.sum()); v=acc[use]/cnt[use][:,None]; T=[]
    for x in range(3):
        o=[slice(1,-1)]*3; o[x]=slice(0,-1); hi=[slice(1,-1)]*3; hi[x]=slice(1,None); c=s[tuple(o)]!=s[tuple(hi)]; f=s[tuple(o)][c]; I=np.argwhere(c)+[0 if a==x else 1 for a in range(3)]
        u,w=[a for a in range(3) if a!=x]; q=[]
        for du,dw in((0,0),(-1,0),(-1,-1),(0,-1)): J_=I.copy(); J_[:,u]+=du; J_[:,w]+=dw; q.append(idx[tuple(J_.T)])
        q=np.stack(q,-1); fl=f if x!=1 else ~f; q[fl]=q[fl][:,::-1]; T+=[q[:,[0,1,2]],q[:,[0,2,3]]]
    return v,np.concatenate(T)
def head():
    X=axis(0,8.6,lambda x:.055 if x<.95 else .075 if x<1.5 else .10 if x<5.4 else .25); X=np.concatenate([-X[:0:-1],X]); X=X+.0007
    Y=axis(-15.5,5.6,lambda y:.33 if y<-6 else   .16 if y<-4.7 else .075 if y<-2.8 else .055 if y<-1.9 else .11 if y<1.3 else .10 if y<4.4 else .17); Z=axis(-12.5,7.4,lambda z:.33 if z<-4 else .10 if z<.9 else .13 if z<3.4 else .08 if z<4.9 else .06)
    v,t=nets(X,Y,Z)
    for _ in range(3): v=v-grad(v)*np.clip(sdf(v),-.1,.1)[:,None]*.8
    n=grad(v); fn=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]); bad=(fn*n[t].mean(1)).sum(1)<0; t[bad]=t[bad][:,::-1]
    return v,n,t
# ---- ear (cat's left; the outline is the clearer one of photo F, mirrored)
EIN=[(962,520),(905,425),(820,325),(735,232),(655,150),(585,104),(530,92)]; EOUT=[(552,735),(540,660),(500,500),(464,370),(448,265),(450,175),(480,108),(530,92)]
# outer line of both ears in the photo of the front (N, 2026-12-29); coat on the rim included, so the leaf itself starts RIM inside it
NEAR=dict(R=([(716,750),(708,737),(695,724),(680,708),(660,686),(640,664),(620,646),(605,634),(592,624),(580,619),(568,617)],[(573,848),(568,835),(563,815),(559,790),(553,765),(547,745),(541,715),(538,690),(537,665),(540,640),(546,627),(556,619),(568,617)]),
 L=([(875,747),(885,734),(900,719),(920,697),(940,676),(960,655),(980,636),(1000,619),(1012,612),(1025,610)],[(1016,837),(1022,820),(1028,795),(1034,770),(1040,745),(1047,715),(1051,690),(1053,660),(1051,640),(1046,621),(1037,613),(1025,610)])); RIM=.07
def smooth(a,n,it=6):
    a=np.array(a,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]; from scipy.interpolate import PchipInterpolator as PI; return PI(s/s[-1],a)(np.linspace(0,1,n))
def ear(nu=33,nv=45):
    a=P['earIn']*[-1,1,1]; b=P['earOut']*[-1,1,1]; o,dt=ray('F',(530,92)); tip=o+dt[0]*((-1.2-o[2])/dt[0][2])   # tip depth: fits the outline in the 2026-12-29 video (8.0 s) best
    n=nrm(np.cross(b-a,tip-a)); n=n*np.sign(n[2])
    def un(uv): o,d=ray('F',uv); return o+d*(((a-o)@n)/(d@n))[:,None]
    def un2(k,uv,s): o,d=ray(k,uv); a_,n_=a*[s,1,1],n*[s,1,1]; return (o+d*(((a_-o)@n_)/(d@n_))[:,None])*[-s,1,1]     # onto the plane of the ear, as the cat's left one
    I,Oo=[np.mean([un2('N',smooth(NEAR[k][j],nv),s) for k,s in(('R',1),('L',-1))],0) for j in(0,1)]; t_=(I[-1]+Oo[-1])/2; I[-1]=Oo[-1]=t_; n=n*[-1,1,1]
    q_=nrm(Oo-I+1e-9); I=I+q_*(RIM+.08*np.linspace(1,0,nv)[:,None]**3); Oo=Oo-q_*RIM; k_=np.linspace(0,1,nv)[:,None]**3; u_=nrm(t_-(I[0]+Oo[0])/2); I=I-u_*RIM*k_; Oo=Oo-u_*RIM*k_; I[-1]=Oo[-1]=t_-u_*RIM; I=smooth(np.r_[I[:1]+[[.06,-.50,.05]],I],nv); Oo=smooth(Oo,nv)
    v=np.linspace(0,1,nv)[:,None]; root=(I[0]+Oo[0])/2; up=nrm(I[-1]-root)
    w=np.linalg.norm(Oo-I,axis=1)[:,None]; g=[]
    for u in np.linspace(0,1,nu):
        e=2*u-1; dep=.40*w*(1-abs(e)**2.3)*(1-.35*v)+.10*w*(1-e*e); g.append(I*(1-u)+Oo*u-n*dep)
    g=np.stack(g,1); sink=np.linspace(1,0,8)[:,None,None]**1.0; low=g[:1]-up*1.1*sink[:-1]; low=low-np.array([.75,.75,0])*sink[:-1]; g=np.concatenate([low,g])   # root pushed into the head
    uu=np.broadcast_to(np.linspace(-1,1,nu),g.shape[:2]); vv=np.broadcast_to(np.r_[np.linspace(-.2,0,8)[:-1],np.linspace(0,1,nv)][:,None],g.shape[:2])
    m,k=g.shape[:2]; i=np.arange(m*k).reshape(m,k); q=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4); t=np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])
    du=np.gradient(g,axis=1); dv=np.gradient(g,axis=0); N=nrm(np.cross(du,dv)); N=N*np.sign((N[20:40,12:20]@n).mean()); fn=np.cross(g.reshape(-1,3)[t[:,1]]-g.reshape(-1,3)[t[:,0]],g.reshape(-1,3)[t[:,2]]-g.reshape(-1,3)[t[:,0]])
    if (fn*N.reshape(-1,3)[t[:,0]]).sum()<0: t=t[:,::-1]
    return g.reshape(-1,3),N.reshape(-1,3),t,uu.ravel(),vv.ravel(),dict(root=(a*[-1,1,1]+b*[-1,1,1])/2,up=up,n=n)   # N points to the open side
if __name__=='__main__':
    import time; t0=time.time(); v,n,t=head(); e=ear(); print(len(v),len(t),'ear',len(e[0]),'tip',e[0][-1],round(time.time()-t0,1),'s'); np.savez('shape.npz',v=v,n=n,t=t)
    from PIL import Image,ImageDraw,ImageOps; G='../photos/'; src={'F':G+'front.jpg','S':G+'sofa.jpg','14.5':'v14.5.png','15.5':'v15.5.png'}
    ev=np.concatenate([e[0],e[0]*[-1,1,1]]); et=np.concatenate([e[2],e[2]+len(e[0])]); VV=np.concatenate([v,ev]); TT=np.concatenate([t,et+len(v)]); W=Image.new('RGB',(1800,1800))
    crop={'F':(300,0,2100,2003),'S':(1000,1600,2500,3270),'14.5':(0,150,1080,1350),'15.5':(0,150,1080,1350)}
    for j,k in enumerate(src):
        im=ImageOps.exif_transpose(Image.open(src[k])).convert('RGB'); c=crop[k]; s=900/max(c[2]-c[0],c[3]-c[1]); im=im.crop(c).resize((int((c[2]-c[0])*s),int((c[3]-c[1])*s)))
        uv,z=proj(k,VV); uv=(uv-[c[0],c[1]])*s; a=uv[TT]; o=np.argsort(-z[TT].mean(1)); fn=nrm(np.cross(VV[TT[:,1]]-VV[TT[:,0]],VV[TT[:,2]]-VV[TT[:,0]])); sh=np.clip(fn@nrm(eyepos(k)+np.array([4,14,0])),-1,1); sh=(np.abs(sh)*200+40).astype(int)
        r=Image.new('RGB',im.size,(20,20,60)); d=ImageDraw.Draw(r)
        for q in o: d.polygon([tuple(p) for p in a[q]],fill=(sh[q],)*3)
        m=np.asarray(r.convert('L'))>24; m=np.asarray(r)[...,2]!=60; ed=np.zeros_like(m); ed[1:]|=m[1:]!=m[:-1]; ed[:,1:]|=m[:,1:]!=m[:,:-1]; I=np.asarray(im).copy(); I[ed]=[0,60,255]; half=np.concatenate([I,np.asarray(r)],1); half=Image.fromarray(half).resize((half.shape[1]//2,half.shape[0]//2)); W.paste(half,(j%2*900,j//2*460))
    W.crop((0,0,1800,920)).save('ov.jpg',quality=90); print(round(time.time()-t0,1),'s')
