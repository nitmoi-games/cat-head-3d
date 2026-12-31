import sys; sys.path.insert(0,'../src')
import numpy as np, json, io, gzip, struct, time
from PIL import Image,ImageOps,ImageFilter,ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,median_filter,map_coordinates,minimum_filter
from shape import *
t0=time.time(); rng=np.random.default_rng(7); G='../photos/'
import hashlib,os
_h=hashlib.md5(open('../src/shape.py','rb').read()+open('../src/face.json','rb').read()+open('fit.json','rb').read()).hexdigest()   # the head mesh is kept until shape.py or fit.json changes
if os.path.exists('mesh.npz') and str(np.load('mesh.npz')['h'])==_h: _m0=np.load('mesh.npz'); v,n,t=_m0['v'],_m0['n'],_m0['t']
else: v,n,t=head(); np.savez('mesh.npz',v=v,n=n,t=t,h=_h)
ev,en,et,eu,evv,einfo=ear()
# ---- pictures, brought to one colour: the natural-looking one (stroked on the sofa) is the standard
load=lambda f:np.asarray(ImageOps.exif_transpose(Image.open(f)).convert('RGB')).astype(np.float32)
A=np.array([[218,212,186],[215,182,98],[176,129,42],[195,125,85],[128,128,120],[20,20,20.]]); B=np.array([[228,217,204],[208,157,102],[168,106,56],[196,124,102],[132,126,120],[20,18,17.]])
M=np.linalg.solve(A.T@A+800*np.eye(3),A.T@B+800*np.eye(3))
import os
if os.path.exists('photos.npz'): _z=np.load('photos.npz'); F0=_z['F0']; I={k:_z['I'+k] for k in('F','S','14.5','14.75')}
else:
  F0=(load(G+'front.jpg')@M).clip(0,255)
  I={'F':np.stack([gaussian_filter(median_filter(F0[...,c],9),1.5) for c in range(3)],-1)}
  soft=lambda a,s: np.stack([gaussian_filter(median_filter(a[...,c],7),s) for c in range(3)],-1)
  Sx=load(G+'sofa.jpg'); tmp=soft(Sx[1600:3300,1000:2500],1.5); Sx[1600:3300,1000:2500]=tmp; I['S']=Sx
  for k in('14.5','14.75'): I[k]=soft(load(f'v{k}.png'),1.2)
  np.savez('photos.npz',F0=F0,**{'I'+k:a for k,a in I.items()})
def samp(a,uv): return np.stack([map_coordinates(a[...,c],[uv[:,1],uv[:,0]],order=1,mode='nearest') for c in range(3)],-1)
# visibility from a picture: coarse depth map of all points
allp=np.concatenate([v,ev,ev*[-1,1,1]])
def depth(k):
    uv,z=proj(k,allp); s=SIZE[k][0]/160; W,H=160,int(SIZE[k][1]/s)+1; D=np.full((H,W),1e9); ix=(uv/s).astype(int); ok=((ix>=0)&(ix<[W,H])).all(1); np.minimum.at(D,(ix[ok,1],ix[ok,0]),z[ok]); return minimum_filter(D,3),s
DP={k:depth(k) for k in I}
def view(k,p,nn):
    uv,z=proj(k,p); D,s=DP[k]; ix=(uv/s).astype(int); W,H=SIZE[k]; ok=((uv>4)&(uv<np.array([W,H])-4)).all(1); ix=ix.clip(0,np.array(D.shape[::-1])-1); vis=ok&(z<D[ix[:,1],ix[:,0]]+.75); c=(nn*nrm(eyepos(k)-p)).sum(1); return uv,np.clip(c-(-.06 if k=='F' else .12),0,1)**1.5*vis
EARM=Image.new('L',(2309,2003)); _d=ImageDraw.Draw(EARM); _d.polygon([(985,540)]+EIN+EOUT[::-1]+[(545,770),(700,740)],fill=255); _d.polygon([(1400,520),(1470,425),(1650,215),(1860,60),(1920,170),(1900,480),(1830,770),(1680,740)],fill=255); EARM=gaussian_filter(np.asarray(EARM).astype(np.float32)/255,14)
# below this line photo F shows the chest, not the jaw
JAWM=Image.new('L',(2309,2003)); ImageDraw.Draw(JAWM).polygon([(300,1330),(700,1400),(900,1490),(1040,1545),(1130,1605),(1170,1690),(1220,1725),(1270,1690),(1312,1605),(1400,1545),(1540,1490),(1740,1400),(2309,1330),(2309,2003),(0,2003),(0,1330)],fill=255); JAWM=gaussian_filter(np.asarray(JAWM).astype(np.float32)/255,10)
def sm(x,a,b): q=np.clip((x-a)/(b-a),0,1); return q*q*(3-2*q)
# the marks of the coat: where the same mark lies in photo F and in the photo of the front (N). The pattern is slid over the skin until the marks are where N shows them; colours stay those of F
MARK=[((997,755),(721,836)),((986,870),(727,873)),((1075,740),(752,830)),((940,790),(708,845)),((740,925),(625,904)),((690,940),(603,909)),((640,965),(585,920)),((605,1000),(573,931)),((750,1000),(637,930)),
 ((1420,765),(872,836)),((1412,872),(876,872)),((1345,745),(847,826)),((1465,775),(892,838)),((1640,905),(968,902)),((1690,920),(985,906)),((1740,950),(1002,916)),((1772,1000),(1012,926)),((1665,965),(961,918))]
def slide():
    from scipy.interpolate import RBFInterpolator as RB
    f=np.array([a for a,_ in MARK],float); o,d=ray('N',[b for _,b in MARK]); s=np.full(len(d),18.)
    for _ in range(120): s=s+sdf(o+d*s[:,None])*.7
    q=proj('F',o+d*s[:,None])[0]; print('marks of the coat are slid by px',np.linalg.norm(f-q,axis=1).round().astype(int).tolist()); m=np.arange(9); e=q.copy(); w=f-q
    still=np.array([(1215,1250),(1215,1000),(1215,560),(1000,520),(1430,520),(700,1250),(1740,1250),(560,1150),(1870,1150),(600,700),(1830,700),(950,1180),(1480,1180),(400,900),(2030,900)],float); return RB(np.r_[q,still],np.r_[w,0*still],kernel='linear',smoothing=1.)
SLIDE=slide()
def raw(p,nn,fix):
    acc=np.zeros((len(p),3)); w=np.zeros(len(p)); y=p[:,1]
    for k in I:
        uv,c=view(k,p,nn)
        if k=='F': c=c*(1-np.clip(map_coordinates(EARM,[uv[:,1].clip(0,2002),uv[:,0].clip(0,2308)],order=1)*2.2,0,1)*(p[:,1]>.4))*(1-np.clip(map_coordinates(JAWM,[uv[:,1].clip(0,2002),uv[:,0].clip(0,2308)],order=1)*1.6,0,1)*(p[:,1]>-5.2))
        else: c=c*np.clip(1-(p[:,1]-1.2)*np.clip(np.abs(p[:,0])-1.6,0,1),0,1)
        if k!='F': c=c*np.clip((y+4.6)/1.0,0,1)*(.55 if k=='14.5' else .8)*np.clip((4.6-y)/1.,0,1)
        if k!='F': c=c*np.clip((p[:,2]+1.9)/1.2,0,1)*np.clip((p[:,2]+1.2+(p[:,1]>1.4)*-1.2)/.8+1*(p[:,1]<=1.4),0,1)   # behind the cheek these pictures show wall or bedding
        if k=='S': c=c*(p[:,0]>-.3)*np.clip((p[:,0]+.3)/1.2,0,1)
        if k[0]=='1': c=c*np.clip((-p[:,0]+.3)/1.2,0,1)*np.clip((3.1-p[:,2])/1.,0,1)
        else: c=c*(np.clip((3.4-p[:,2])/1.,0,1) if k=='S' else 3.)
        if k=='F': uv=uv+SLIDE(uv)
        q=samp(I[k],uv.clip(0,np.array(SIZE[k])-1))
        if k in fix: q=(np.c_[q,np.ones(len(q))]@fix[k])
        acc+=q.clip(0,255)*c[:,None]; w+=c
    return acc/np.maximum(w,1e-6)[:,None],w
fix={}
for k in('S','14.5','14.75'):   # match the other pictures to F where both see the same skin; contrast and gain only
    s_=(v[:,1]>-3.6)&(v[:,1]<3.5); uf,cf=view('F',v,n); uk,ck=view(k,v,n); m=s_&(cf>.12)&(ck>.12)&(v[:,0]*(1 if k=='S' else -1)>.6); a=samp(I[k],uk[m]); b=samp(I['F'],uf[m]); X=np.zeros((4,3))
    for c in range(3): g=np.std(b[:,c])/np.std(a[:,c]); g=np.clip(g,.7,3.2); X[c,c]=g; X[3,c]=b[:,c].mean()-g*a[:,c].mean()
    fix[k]=X; print(k,'overlap',m.sum(),'gain',np.diag(X[:3]).round(2),X[3].round())
sub=rng.choice(len(v),16000,replace=False); cs,ws=raw(v[sub],n[sub],fix); good=(ws>.14)&(cs.sum(1)>150)&(v[sub][:,2]>-2.6)&((v[sub][:,1]>-4.2)|(np.abs(v[sub][:,0])<3.5)); T=cKDTree(v[sub][good]); CG=cs[good]
def fill(p):   # never seen in any picture: mean coat, tabby bars that follow the body
    d,i=T.query(p,k=24); w=1/(d+.25)**2; c=(CG[i]*w[...,None]).sum(1)/w.sum(1)[:,None]; o=np.array([201,148,96.]); f=np.clip((d[:,0]-.3)/2.2,0,1)[:,None]; c=c*(1-f)+o*f
    x,y,z=p.T; back=np.hypot(x,(z+3))*0+y; ph=np.where(y>1.2,np.abs(x)*4.2+.5*np.sin(z*1.1),y*1.55+.45*np.sin(np.arctan2(x,z+3)*3)+.35*np.abs(x)); st=np.clip(np.sin(ph)*1.6,-1,1)[:,None]; return c*(1-.135*(st*.5+.5)*np.array([1,1.35,1.8])*f)
def colour(p,nn): c,w=raw(p,nn,fix); a=np.clip((w-.02)/.16,0,1)[:,None]; c=c-(sm(c.mean(1),180,235)*.7*sm(-p[:,2],-.9,.3)*(p[:,1]>-4))[:,None]*(c-np.array([222,180,134.])); bad=(c.sum(1)<110)[:,None]; a=a*(1-bad); return c*a+fill(p)*(1-a)
# ---- eye opening, read off photo F and carried to directions around the eyeball
def hit(uv,k='F'):
    o,d=ray(k,uv); s=np.full(len(d),14.); 
    for _ in range(80): s=s+sdf(o+d*s[:,None])*.7
    return o+d*s[:,None]
UP=[(796,965),(799,950),(810,932),(825,917),(845,908),(870,905),(900,908),(925,916),(950,928),(970,942),(990,962),(1005,985),(1018,1010),(1026,1040),(1030,1078)]; LO=[(796,965),(798,990),(805,1015),(815,1035),(828,1052),(845,1067),(870,1082),(890,1090),(915,1097),(940,1099),(965,1097),(990,1092),(1010,1087),(1030,1078)]
UL=[(1613,960),(1611,940),(1600,920),(1583,903),(1560,891),(1535,885),(1505,888),(1480,898),(1455,913),(1435,930),(1415,953),(1402,975),(1393,1000),(1390,1030),(1394,1074)]; LL=[(1613,960),(1611,980),(1603,1000),(1590,1025),(1575,1045),(1555,1062),(1530,1075),(1500,1085),(1470,1091),(1440,1089),(1420,1083),(1394,1074)]
def loc(p): q=nrm(p*np.where(p[:,:1]<0,-1,1)**np.array([1,0,0])-EC); return np.stack([q@EA,q@EB],-1)
# a round opening has upright ends, so the 17 places along it are packed toward the corners (cosine steps); both eyes are averaged
def ends(U,L,k='F'): a=np.concatenate([loc(hit(smooth(U,160),k)),loc(hit(smooth(L,160),k))]); return a[:160],a[160:]
# the same two openings in the photo of the front (N): the eye is rounder there
NR=([(652,915),(657,900),(668,892),(685,887),(700,889),(715,897),(727,910),(734,922),(738,933),(738,942)],[(652,915),(657,930),(667,945),(680,955),(695,961),(708,960),(726,951),(738,942)]); NL=([(946,924),(945,912),(938,897),(925,887),(908,884),(893,887),(878,897),(868,913),(864,930),(863,944)],[(946,924),(938,940),(925,951),(910,958),(897,960),(877,954),(863,944)])
c1,c2,c3,c4=ends(UP,LO),ends(UL,LL),ends(*NR,'N'),ends(*NL,'N'); CW=np.array([.08,.08,.42,.42]); u0=CW@[min(c[0][:,0].min(),c[1][:,0].min()) for c in(c1,c2,c3,c4)]; u1=CW@[max(c[0][:,0].max(),c[1][:,0].max()) for c in(c1,c2,c3,c4)]; g=(u0+u1)/2-(u1-u0)/2*np.cos(np.linspace(0,np.pi,17))
def curve(c):      # upper and lower lid over the common places g
    A=np.concatenate([c[0],c[1][::-1]]); lo,hi=A[:,0].min(),A[:,0].max(); A=A.copy(); A[:,0]=u0+(A[:,0]-lo)/(hi-lo)*(u1-u0); i,k=A[:,0].argmin(),A[:,0].argmax(); i,k=min(i,k),max(i,k); X=[A[i:k+1],np.concatenate([A[k:],A[:i+1]])]; X=[x[np.argsort(x[:,0])] for x in X]; Y=[np.interp(g,x[:,0],x[:,1]) for x in X]; return (Y[0],Y[1]) if Y[0][8]>Y[1][8] else (Y[1],Y[0])
fu,fl=np.tensordot(CW,np.array([curve(c) for c in(c1,c2,c3,c4)]),1); m_=(fu[[0,-1]]+fl[[0,-1]])/2; fu[[0,-1]]=m_; fl[[0,-1]]=m_
ir=(loc(hit([(909,1000)]))[0]+loc(hit([(1497,988)]))[0])/2; tl=np.concatenate([loc(hit([(1012,1015),(1008,1045),(1000,1060),(985,1085)])),loc(hit([(1403,1048),(1412,1062),(1424,1076)]))]); TL=[*ir.tolist(),float(np.linalg.norm(tl-ir,axis=1).mean())]
print('opening',round(u0,2),round(u1,2),'up',fu.round(2),'lo',fl.round(2),'iris',ir.round(2),'edge of the third lid',np.linalg.norm(tl-ir,axis=1).round(2),'corners r',np.linalg.norm(P['eyeIn']-EC).round(2),np.linalg.norm(P['eyeOut']-EC).round(2))
# the same line as seen from the middle of the opening: radius over 96 directions; used for true distances
CO=np.array([(u0+u1)/2,float((fu[8]+fl[8])/2)])
def polar(c): q=np.concatenate([c[0],c[1][::-1]])-CO; t=np.unwrap(np.arctan2(q[:,1],q[:,0])); r=np.hypot(*q.T); o=np.argsort(t); t,r=t[o],r[o]; return np.interp(np.arange(96)/96*2*np.pi,t,r,period=2*np.pi)
PR=np.tensordot(CW,np.array([polar(c) for c in(c1,c2,c3,c4)]),1); from scipy.ndimage import gaussian_filter1d as gf1; PR=gf1(PR,1.0,mode='wrap'); _t=np.arange(96)/96*2*np.pi; _c=loc(np.array([P['eyeIn']]))[0]-CO; _d=np.angle(np.exp(1j*(_t-np.arctan2(_c[1],_c[0])))); PR=PR+.012+.004*np.exp(-(_d/.17)**2); CDIR=_c/np.hypot(*_c); CR=float(np.interp(np.arctan2(_c[1],_c[0])%(2*np.pi),_t,PR,period=2*np.pi)); print('inner corner at',np.degrees(np.arctan2(_c[1],_c[0])).round(),'deg')
TA=np.array([P['eyeIn'][1]+.02,P['eyeIn'][2]+.10]); TB=np.array([-.50,4.02]); TW=(.12,.01)      # the dark wedge in front of the inner corner, seen from the side (y,z); its tip is the row of dark spots in the video
def tear(p):    # 1 on the middle of the wedge, 0 at its edge
    q=p[:,1:]-TA; b=TB-TA; h=np.clip(q@b/(b@b),0,1); w=np.linalg.norm(q-h[:,None]*b,axis=1); x=np.abs(p[:,0]); return np.where((x>.75)&(x<1.6),np.clip(1-w/(TW[0]+(TW[1]-TW[0])*h),0,1),0)
def eyed(p):   # >0 inside the opening, about cm; the flank of the nose, which stands off the eyeball, does not count
    Q=p*np.stack([np.where(p[:,0]<0,-1,1)]+[np.ones(len(p))]*2,-1)-EC; q=nrm(p*np.stack([np.where(p[:,0]<0,-1,1)]+[np.ones(len(p))]*2,-1)-EC); x,y=q@EA-CO[0],q@EB-CO[1]; t=np.arctan2(y,x)%(2*np.pi)*96/(2*np.pi); i=np.floor(t).astype(int)%96; h=PR[(i+1)%96]-PR[i]; R_=PR[i]+h*(t-np.floor(t)); return np.where(q@EN>.2,(R_-np.hypot(x,y))/np.sqrt(1+(h*96/(2*np.pi)/R_)**2),-9)*1.25-np.maximum(np.linalg.norm(Q,axis=1)-1.36,0)*3
# ---- masks in photo F
def poly(pts,s=2): m=Image.new('L',(2309,2003)); ImageDraw.Draw(m).polygon(pts,fill=255); return gaussian_filter(np.asarray(m).astype(np.float32)/255,s)
NOSE=poly([(1078,1384),(1110,1376),(1160,1372),(1200,1381),(1240,1381),(1288,1372),(1330,1368),(1355,1384),(1338,1420),(1320,1432),(1292,1455),(1275,1482),(1262,1506),(1240,1528),(1220,1546),(1198,1528),(1172,1504),(1160,1482),(1148,1457),(1118,1436),(1098,1420)],3)
NOSEW=gaussian_filter(NOSE,22)
# for the coat: the leather and the lips are painted over with the coat around them, so no hair takes their colour
_m=np.maximum(poly([(1070,1380),(1110,1368),(1330,1368),(1362,1380),(1345,1425),(1285,1485),(1262,1520),(1228,1556),(1250,1580),(1290,1615),(1150,1615),(1190,1580),(1212,1556),(1176,1520),(1150,1485),(1088,1425)],1),poly([(768,985),(772,912),(800,884),(850,862),(910,862),(985,900),(1022,962),(1040,1040),(1045,1095),(990,1110),(900,1108),(830,1075),(790,1020)],1)+poly([(1645,962),(1642,892),(1580,850),(1500,846),(1425,880),(1388,942),(1372,1030),(1375,1090),(1420,1100),(1510,1100),(1580,1062),(1622,1005)],1))>.3
def _nc(s): w=gaussian_filter((~_m).astype(np.float32),s); return np.stack([gaussian_filter(I['F'][...,c]*~_m,s)/np.maximum(w,1e-4) for c in range(3)],-1)
_y,_x=np.where(_m); COAT=I['F'].copy(); _f=np.clip(gaussian_filter((~_m).astype(np.float32),26)/.06,0,1)[...,None]; COAT[_m]=(_nc(26)*_f+_nc(70)*(1-_f))[_m]; SKIN=I['F']
_w=lambda P:poly(P,5)[...,None]; FLO=np.maximum(_w([(1106,1424),(1130,1427),(1160,1436),(1182,1450),(1192,1464),(1186,1482),(1160,1476),(1120,1447)]),_w([(1332,1420),(1305,1423),(1278,1434),(1259,1450),(1251,1464),(1260,1482),(1286,1474),(1320,1444)]))*.88; F0=F0*(1-FLO)+np.array([176,116,98.])*FLO      # the page draws the nostrils itself (viewer.html), so the ones in the photo are taken out
_g=_w([(1206,1446),(1234,1446),(1230,1496),(1210,1496)])*.6; F0=F0*(1-_g)+np.array([182,116,96.])*_g
# marks that are fainter or longer in photo F than in the photo of the front: the stripe behind each eye, the dark line down the middle of the forehead, the leather of the nose
def pen(pts,w,s): m=Image.new('L',(2309,2003)); ImageDraw.Draw(m).line(pts,fill=255,width=w,joint='curve'); return gaussian_filter(np.asarray(m).astype(np.float32)/255,s)[...,None]
_s=np.clip(pen([(772,930),(735,930),(690,942),(640,966),(603,1005)],26,8)*1.1,0,1); COAT=COAT*(1-_s*.62)+np.array([128,80,44.])*_s*.62; _s=pen([(1650,908),(1690,922),(1730,942)],22,8); COAT=COAT*(1-_s*.35)+np.array([128,80,44.])*_s*.35
_s=pen([(1765,985),(1790,1030),(1800,1090)],46,14); COAT=COAT*(1-_s*.5)+np.array([205,160,112.])*_s*.5; _s=pen([(1218,800),(1216,1000),(1214,1372)],80,26); COAT=COAT*(1-_s*[.20,.25,.29])
_s=np.maximum(pen([(790,1092),(850,1140),(925,1168),(990,1178)],24,9),pen([(1652,1066),(1590,1118),(1505,1158),(1432,1172)],24,9)); COAT=COAT*(1-_s*.55)+np.array([196,142,92.])*_s*.55
_yy=np.arange(2003,dtype=np.float32)[:,None,None]; _n=NOSE[...,None]; _t=np.clip((_yy-1462)/34,0,1); _t=_t*_t*(3-2*_t); _u=np.clip((1452-_yy)/30,0,1)
F0=F0*(1-_n*_u*.55)+np.array([150,80,66.])*_n*_u*.55; F0=F0*(1-_n*[.06,.10,.09]*(1-_t)); _s=_n*_t*(1-pen([(1221,1490),(1221,1560)],7,2)*.9)*.62; F0=F0*(1-_s)+np.array([222,184,172.])*_s
def infront(p,mask): uv,_=proj('F',p); return map_coordinates(mask,[uv[:,1].clip(0,2002),uv[:,0].clip(0,2308)],order=1)*(p[:,2]>3.5)
# ---- ear root and collar helpers
_EG,_EN=ev,en; _LT=cKDTree(ev)
def earinfo(p):   # nearness to the ear, side (>0 in front of the leaf), height up the ear, distance to the dug bowl
    q=p*np.stack([np.where(p[:,0]<0,-1,1)]+[np.ones(len(p))]*2,-1); near=earnear(p); d,i=_LT.query(q); return near,((q-ev[i])*en[i]).sum(1),evv[i],balls(q,1),d,i
CA,CC,CN,CB,CT=ring(); _CT=cKDTree(CC); CLEN=np.linalg.norm(np.roll(CC,-1,0)-CC,axis=1); CU=np.r_[0,np.cumsum(CLEN)]
def collar(p): d,i=_CT.query(p); return ((p-CC[i])*CB[i]).sum(1),d,i
W2=.46
EARC=np.array([203,148,99.]); PINK=np.array([188,122,104.])
def skincol(p,nn,c):   # colours that carry the coat onto the ear
    near,side,h,b,d,_=earinfo(p); back=sm(-side,-.05,.25)*near*sm(h,-.12,.22); c=c*(1-back[:,None])+EARC*back[:,None]
    fr=sm(side,.0,.2)*sm(-b,-.55,-.05); fr=np.maximum(fr,near*sm(h,-.05,.10)*(side>=0)); c=c*(1-.92*fr[:,None])+np.array([222,178,134.])*.92*fr[:,None]; ch,cd,_=collar(p); shade=1-np.where(ch<0,.42,.10)*np.clip(1-(np.abs(ch)-W2+.1)/.45,0,1)*(cd<2.0); return c*shade[:,None],near,side,h,b
def mouthd(p):   # distance to the line of the mouth; >0 above it
    m=np.abs(p)*[1,0,0]+p*[0,1,1]; q=LN['mouth']; return pseg(m.astype(np.float32),q),m[:,1]-np.interp(m[:,0],q[:,0],q[:,1])
# ---- mesh colour
vc,vnear,vside,vh,vb=skincol(v,n,colour(v,n)*.92); _in=(sm(-vb,-.10,.02)*sm(vside,-.12,.02))[:,None]; vc=vc*(1-_in)+PINK*_in*(.42+.58*sm(vh,-.12,.25))[:,None]; _md=mouthd(v)[0]; _tp=np.clip((1.68-np.abs(v[:,0]))/1.15,0,1); _l=np.exp(-(np.minimum(_md/(.03+.09*_tp),pseg(v.astype(np.float32),LN['phil'][-2:])/.045))**2)[:,None]*(.25+.67*_tp)[:,None]; vc=vc*(1-_l)+np.array([96,58,50.])*_l; vw=view('F',v,n)[1]; vuv=proj('F',v)[0]
near=np.clip(infront(v,NOSE)+np.clip(1+eyed(v)/.30,0,1),0,1); vt=np.clip(vw*3,0,1)*np.clip(near*1.2,0,1)
vt=np.maximum(vt,sm(infront(v,NOSE),.5,.9)*sm(v[:,2],4.7,5.0))      # the leather always shows the photo, also inside its folds
earF=lambda p,nn:view('F',p,nn)
def ears(s):
    p=ev*[s,1,1]; nn=en*[s,1,1]; tt=et if s>0 else et[:,::-1]; uv=proj('F',p)[0]; edge=np.abs(eu); return p,nn,tt,uv,edge
E=[ears(1),ears(-1)]
# the pocket on the lower outer edge (Henry's pocket): a second lip outside the rim with a slit between them, as in the 2026-12-29 video
def pocket(n1=30,n2=11):
    from scipy.ndimage import map_coordinates as mc
    g_=ev.reshape(52,33,3); m_=en.reshape(52,33,3); s_=np.linspace(0,1,n1); r=3.5+s_*20; pick=lambda a,c:np.stack([mc(a[...,k],[r,np.full(n1,float(c))],order=1) for k in range(3)],-1)
    e0=pick(g_,32); out=nrm(e0-pick(g_,25)); m=nrm(pick(m_,29)); A_=(np.sin(np.pi*s_**.80)**.75)[:,None]; t=np.linspace(0,1,n2)
    a=pick(g_,28)-nrm(pick(m_,28))*.07; b=e0+out*(.34*A_)-m*(.30*A_); c=e0+out*(.12*A_-.02)+m*(.30*A_-.02); P_=np.stack([a*(1-k)**2+b*2*k*(1-k)+c*k*k for k in t],1)
    N=nrm(np.cross(np.gradient(P_,axis=0),np.gradient(P_,axis=1))); N*=np.sign((N[8:20,2:5]*m[8:20,None]).sum()); i=np.arange(n1*n2).reshape(n1,n2); q=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4); T_=np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]]); return P_.reshape(-1,3),N.reshape(-1,3),T_,np.repeat(s_,n2),np.tile(t,n1)
PKV,PKN,PKT,PKS,PKU=pocket()
# ---- fur
def tri(p,t,N,dens):
    a,b,c=p[t[:,0]],p[t[:,1]],p[t[:,2]]; ar=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2*dens(p[t].mean(1)); f=rng.choice(len(t),N,p=ar/ar.sum()); r=np.sqrt(rng.random(N)); s=rng.random(N); return f,np.stack([1-r,r*(1-s),r*s],-1)
face=lambda p:sm(p[:,2],-1.5,2.5)*sm(p[:,1],-5,-4)
f,bc=tri(v,t,205000,lambda p:(.9*earnear(p)+.34+1.5*face(p)+.35*sm(p[:,1],-6,-4))*sm(p[:,1],-13.2,-9)); p=(v[t[f]]*bc[...,None]).sum(1); nn=nrm((n[t[f]]*bc[...,None]).sum(1))
ed=eyed(p); near,side,eh,bd,_,li=earinfo(p); ch,cd,_=collar(p); keep=(infront(p,NOSE)<.45)&(mouthd(p)[0]>.02+.065*np.clip((1.75-np.abs(p[:,0]))/.9,0,1))&(pseg((np.abs(p)*[1,0,0]+p*[0,1,1]).astype(np.float32),LN['phil'])>.06)&(pseg((np.abs(p)*[1,0,0]+p*[0,1,1]).astype(np.float32),LN['nos'])>.13)&(ed<-.135)&~((bd<.07)&(side>-.12))&~((np.abs(ch)<W2-.12)&(cd<2.0)); near,side,eh,bd,ch,cd,li=[q_[keep] for q_ in(near,side,eh,bd,ch,cd,li)]; p,nn,ed=p[keep],nn[keep],ed[keep]; _w=(sm(eh,.12,.34)*near*(side<0))[:,None]; nn=nrm(nn*(1-_w)-en[li]*np.stack([np.where(p[:,0]<0,-1,1)]+[np.ones(len(p))]*2,-1)*_w); _f=balls(np.abs(p)*[1,0,0]+p*[0,1,1],2) ; _m=(near*sm(eh,-.15,.10)*(side>=0)*.8)[:,None]; nn_l=nrm(nn*(1-_m)+nrm(np.stack([np.sign(p[:,0])*.35,0*p[:,0]+.5,0*p[:,0]+.8],-1))*_m)
x,y,z=p.T; hd=sm(y,-5.6,-3.6)
flow=nrm(p-np.array([0,-1.7,6.45]))*hd[:,None]+np.array([0,-1,-.05])*(1-hd)[:,None]; flow[:,1]-=.35*sm(-y,2.,4.)*hd
flow+=.16*np.stack([np.sin(y*2.3+z*1.7),np.sin(x*2.1+z*1.3+1),np.sin(x*1.9-y*2.2+2)],-1)*(1-.6*face(p))[:,None]; _U=einfo['up']*np.stack([np.where(x<0,-1,1),0*x+1,0*x+1],-1); toEar=near*np.where(side<0,sm(eh,-.2,.1),.55*sm(-bd,-.7,-.1)); flow=flow*(1-toEar)[:,None]+(_U+np.where(side<0,0,.0)[:,None])*toEar[:,None]*1.2
flow=nrm(flow-nn*(flow*nn).sum(1)[:,None])
nz=np.linalg.norm(p-np.array([0,-1.9,5.3]),axis=1)
L=.13+.07*sm(nz,.6,1.3)+.26*sm(nz,1.2,4.5)+.45*sm(nz,4.6,8)*(1-.55*sm(y,.3,2.3))+.70*(1-sm(y,-7,-4)); L*=np.clip(-ed/.8,.25,1)**.7; pad=(z>3.2)&(y<-2.5); L=np.where(pad,np.maximum(L,.24+.12*(y<-3.6)),L); L=L*(1-near)+near*np.where(side<0,.30,.42); L=np.where(_f<.12,.15,L); L*=1-.55*np.clip(infront(p,NOSEW)*2.2,0,1); L*=rng.uniform(.65,1.25,len(p))
_k=(cd<2.6)&(ch>0); L=np.where(_k,np.minimum(L,np.maximum(ch-W2,0)+.15+.42*rng.random(len(p))**1.3),L)   # the coat above only just laps over the collar
dm,sm_=mouthd(p); L=np.where(dm<.7,np.minimum(L,np.where(sm_>0,.13+.85*dm+.10*sm(np.abs(p[:,0]),.6,1.4),.16+.9*dm+.1*sm(np.abs(p[:,0]),.6,1.4))),L)   # hairs of the pads end at the line of the mouth
an=.36+.42*((ch>W2-.13)&(ch<W2+.55)&(cd<2.6)); d=flow*np.cos(an)[:,None]+nn*np.sin(an)[:,None]; d=nrm(d+rng.normal(0,.085,p.shape)); 
I['F']=COAT; c,*_=skincol(p,nn,colour(p+d*(.55*np.minimum(L,.30)*face(p))[:,None],nn)); I['F']=SKIN; _c=(sm(-p[:,1],3.35,3.7)*sm(p[:,2],1.6,2.8)*sm(-np.abs(p[:,0]),-2.4,-1.3)*.65)[:,None]; c=c*(1-_c)+np.array([232,222,206.])*_c; c=np.where((_f<.12)[:,None],np.array([234,200,166.]),c)
def clump(p,d,L,every,k):
    cc=rng.choice(len(p),len(p)//every,replace=False); _,i=cKDTree(p[cc]).query(p); tip=p[cc][i]+d[cc][i]*L[cc][i][:,None]; own=p+d*L[:,None]; return nrm((own+(tip-own)*k*np.clip(L*1.6,0,1)[:,None]-p))
d=clump(p,d,L,22,.30)
for _ in range(6): L=np.where((eyed(p+d*L[:,None])>-.07)|(eyed(p+d*L[:,None]*.6)>-.07)|(tear(p+d*L[:,None])>.1),L*.65,L)      # no hair hangs over the edge of the lids
H0=len(p); H=[(p,nn_l,d,L,c*rng.normal(1,.075,len(p))[:,None],np.clip(.013+.009*L,0,.024)*(L>.035)*rng.uniform(.8,1.3,len(p)),np.zeros(len(p)))]
# hairs of the closed lid, shown only while the eye is shut
nl=t[np.linalg.norm(np.abs(v)*[1,0,0]+v*[0,1,1]-mid,axis=1)[t].max(1)<1.75]; f,bc=tri(v,nl,26000,lambda q:np.ones(len(q))); q=(v[nl[f]]*bc[...,None]).sum(1); m=nrm((n[nl[f]]*bc[...,None]).sum(1)); e_=eyed(q); k_=(e_>-.17)&(np.linalg.norm(np.abs(q)*[1,0,0]+q*[0,1,1]-EC,axis=1)<1.40); q,m,e_=q[k_][:13000],m[k_][:13000],e_[k_][:13000]
fl_=np.stack([np.sign(q[:,0])*.75,np.full(len(q),.45),np.full(len(q),-.5)],-1); fl_=nrm(fl_-m*(fl_*m).sum(1)[:,None]); mixc=sm(e_,.05,.40)[:,None]; I['F']=COAT; lc=np.array([232,204,170.])*(1-mixc)+np.array([206,152,100.])*mixc; lc=lc*.15+.85*skincol(q,m,colour(q,m))[0]; I['F']=SKIN
H.append((q,m,nrm(fl_*.95+m*.22+rng.normal(0,.07,q.shape)),rng.uniform(.12,.24,len(q)),lc*rng.normal(1,.06,len(q))[:,None],np.full(len(q),.015),np.full(len(q),3)))
ec_back=np.array([196,140,92.])
def orang(e): return ec_back*1.07*(1-.10*e[:,None]*[1,1.2,1.5])
for s in(1,-1):
    P_,N_,T_,uv,edge=E[0 if s>0 else 1]; F1=F0
    # back of the ear: short, dense, lying toward the tip
    f,bc=tri(P_,T_,23000,lambda q:np.ones(len(q))); pick=lambda a:(a[T_[f]]*(bc[...,None] if a.ndim>1 else bc)).sum(1); q=pick(P_); m=nrm(pick(N_)); vv_=pick(evv); uu_=pick(eu); k=vv_>.24-.22*np.clip(uu_*1.6,0,1)-.30*np.clip(-uu_*1.8,0,1)+rng.normal(0,.05,len(q)); q,m,vv_,uu_=q[k],m[k],vv_[k],uu_[k]
    up=einfo['up']*[s,1,1]; fl_=nrm(up-m*(m@up)[:,None]); l=.34*rng.uniform(.6,1.2,len(q)); H.append((q-m*.03,-m,nrm(fl_*.96-m*.30+rng.normal(0,.085,q.shape)),l,orang(np.abs(uu_))*rng.normal(1,.07,len(q))[:,None],np.full(len(q),.018),np.full(len(q),s)))
    # the pocket: short coat outside, a pale fringe on its lip
    M_=2200; f,bc=tri(PKV,PKT,M_,lambda q:np.ones(len(q))); pk=lambda a:(a[PKT[f]]*(bc[...,None] if a.ndim>1 else bc)).sum(1); q,m,u_=pk(PKV)*[s,1,1],nrm(pk(PKN))*[s,1,1],pk(PKU); lip=u_>.86; fl_=nrm(up-m*(m@up)[:,None]); l=np.where(lip,.13,.22)*rng.uniform(.6,1.2,M_)
    H.append((q-m*.02,-m,nrm(fl_*.95-m*.28+rng.normal(0,.09,q.shape)),l,(np.array([205,150,101.])*(1-sm(u_,.50,.85)[:,None])+np.array([238,208,178.])*sm(u_,.50,.85)[:,None])*rng.normal(1,.06,M_)[:,None],np.full(M_,.015),np.full(M_,s)))
    # rim
    k=.10+.90*rng.random(2600); j=np.where(rng.random(2600)<.5,0,32); I_=ev.reshape(52,33,3); NN=en.reshape(52,33,3); r=7+k*43.9; r0=r.astype(int); w=(r-r0)[:,None]; q=(I_[r0,j]*(1-w)+I_[np.minimum(r0+1,51),j]*w)*[s,1,1]; out=nrm(I_[r0,j]-I_[r0,16])*[s,1,1]; m=NN[r0,j]*[s,1,1]; H.append((q,nrm(out+m*.3),nrm(out*.55+up*.85+rng.normal(0,.12,q.shape)),rng.uniform(.07,.18,2600),np.array([214,172,136.])*rng.normal(1,.07,2600)[:,None],np.full(2600,.014),np.full(2600,s)))
    # long pale hair springing from the inner edge across the opening
    M_=850; a_=rng.beta(1.0,1.7,M_)*.80; b_=rng.beta(1.1,3.2,M_)*.62; r=7+a_*44; r0=r.astype(int); cidx=b_*32; c0=cidx.astype(int); q=I_[r0,c0]*[s,1,1]; m=NN[r0,c0]*[s,1,1]; ac=nrm(I_[r0,np.minimum(c0+4,32)]-I_[r0,c0])*[s,1,1]; l=(1.75*(1-a_)**.7+.35)*rng.uniform(.5,1.15,M_); dd=nrm(ac*.85+up*rng.uniform(.05,.6,M_)[:,None]+m*rng.uniform(.25,.75,M_)[:,None]); dd=clump(q,dd,l,9,.4); dd=nrm(dd+m*np.clip(.28-(dd*m).sum(1),0,1)[:,None])
    l=np.minimum(l,.62*np.linalg.norm(I_[r0,31]-I_[r0,c0],axis=1)); H.append((q,nrm(m+up*.5+np.array([0,.2,.8])),dd,l,np.array([228,202,178.])*rng.normal(1,.05,M_)[:,None],np.full(M_,.012),np.full(M_,s)))
    # pale tufts standing on the front lip of the opening, reaching up over it
    vk=np.flatnonzero((v[:,0]*s>0)&(vside>.05)&(vb>.02)&(vb<.42)&(vh<.35)); M_=1500; j=rng.choice(vk,M_); q=v[j]; m=n[j]; inn=nrm((ev.reshape(52,33,3)[14,16]*[s,1,1]-q)*[1,.0,1]); a_=np.clip((np.abs(q[:,0])-1.5)/3.2,0,1)
    dd=nrm(up*.85+m*rng.uniform(.25,.7,M_)[:,None]+inn*.30+np.array([s,0,0])*(.35*(1-a_))[:,None]+rng.normal(0,.09,(M_,3))); l=rng.uniform(.45,1.05,M_)*(1-.45*a_); dd=clump(q,dd,l,12,.4)
    H.append((q,nrm(m*.35+np.array([s*.35,.5,.8])),dd,l,(np.array([222,178,134.])+(rng.random(M_)[:,None]<.55)*np.array([14,26,34.]))*rng.normal(1,.05,M_)[:,None],np.full(M_,.015),np.zeros(M_)))
# whiskers and brow hairs: long, tapering
def whisk(s):
    o=[]; 
    for r in range(4):
        for k in range(4): o.append(((s*(.95+.25*k),-2.62-.21*r+.02*k,0),nrm(np.array([s*1.0,.16-.14*r+.02*k,.20-.16*k])),rng.uniform(4.2,6.6)*(.75+.05*k)*(1 if r<3 else .75)))
    for k in range(4): o.append(((s*(1.25+.22*k),1.30+.10*k,0),nrm(np.array([s*(.25+.12*k),1.0,.42])),rng.uniform(2.6,3.8)))
    return o
W_=whisk(1)+whisk(-1); q=np.array([a[0] for a in W_],float); zz=np.full(len(q),8.)
for _ in range(150): zz-=np.clip(sdf(np.c_[q[:,:2],zz])*.6,-.3,.3)
q[:,2]=zz; wd=np.array([a[1] for a in W_]); wl=np.array([a[2] for a in W_]); H.append((q,np.tile(nrm(np.array([0,.6,.8])),(len(q),1)),wd,wl,np.tile([250,246,238.],(len(q),1)),np.full(len(q),.030),np.full(len(q),2)))
p,nn,d,L,c,w,k=[np.concatenate([h[i] for h in H]) for i in range(7)]; ef=np.where(k==0,earnear(p),0.); fur=np.arange(len(p)); keepw=k==2; o=np.r_[np.flatnonzero(keepw),rng.permutation(np.flatnonzero(~keepw))]; p,nn,d,L,c,w,k,ef=[a[o] for a in(p,nn,d,L,c,w,k,ef)]
def ao(p,n,e=0): return np.maximum(.66+.34*np.clip(sdf(p+n*1.6)/1.5,0,1),.90*(np.asarray(e)>.35))[:,None]     # e: nearness to the ear, whose foot is in the open once the ear turns back
vc=vc*ao(v,n); c=np.where((k==0)[:,None],c*ao(p,nn,ef),c)
# ---- collar: checked band, clear buckle on the cat's right with its loop, oval slide near the front
CV=[];CNN=[];CUV=[];CM=[];CI=[]
def sheet(P,uu,vv,mat):   # a grid of points -> mesh
    a,b=P.shape[:2]; o=sum(len(x) for x in CV); N=nrm(np.cross(np.gradient(P,axis=0),np.gradient(P,axis=1))); i=np.arange(a*b).reshape(a,b)+o; CV.append(P.reshape(-1,3)); CNN.append(N.reshape(-1,3)); CUV.append(np.stack([uu,vv],-1).reshape(-1,2)); CM.append(np.full(a*b,mat)); CI.append(np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,3))
TOT=CU[-1]
def at(u):
    u=np.asarray(u)%TOT; f=lambda A:np.stack([np.interp(u,CU,np.r_[A[:,c],A[0,c]]) for c in range(3)],-1); return f(CC),nrm(f(CN)),nrm(f(CB)),nrm(f(CT))
def ua(deg): return np.interp(np.radians(deg%360),np.r_[CA,2*np.pi],CU)
uB,uS=ua(270+4),ua(360-24); BL=.72
def bandz(u,lift=0): return .12+lift+.13*np.exp(-((u-uS)/.42)**4)
prof=np.array([(-1,.02),(-1.02,.45),(-.94,.85),(-.8,1),(-.4,1),(0,1),(.4,1),(.8,1),(.94,.85),(1.02,.45),(1,.02)])
def strip(u,w,z,mat,base=0):
    C,N,B,T=at(u); z=np.broadcast_to(z,u.shape); P=C[:,None]+B[:,None]*(prof[None,:,:1]*w)+N[:,None]*(base+(z-base)[:,None]*prof[None,:,1])[...,None]; sheet(P,np.broadcast_to(u[:,None],P.shape[:2]),np.broadcast_to(prof[None,:,0]*w,P.shape[:2]),mat)
u=np.linspace(uB+BL,uB+TOT-BL,420); strip(u,W2,bandz(np.where(u>TOT,u-TOT,u)),0,-.1)
u=np.linspace(uB-BL-1.0,uB-BL+.05,16); strip(u,W2*1.02,.23,0,.0)
strip(np.linspace(uB-BL-.10,uB+BL+.10,24),W2*.95,.25+.05*np.sin(np.linspace(0,np.pi,24)),1,-.1)
C,N,B,T=[x[0] for x in at(np.array([uB-.15]))]; x_,y_=np.meshgrid(np.linspace(-1,1,13),np.linspace(0,1,9),indexing='ij'); hang=C-B*(W2*.85)+N*.24
sheet(hang+T*(x_*(.40+.05*y_))[...,None]-B*(y_*.62)[...,None]+N*(.10*y_-.05*y_**2)[...,None],x_,y_,3)
g_,h_=np.meshgrid(np.linspace(0,2*np.pi,49),np.linspace(0,2*np.pi,9),indexing='ij'); se=lambda q,e:np.sign(q)*np.abs(q)**e; sx,sy=se(np.cos(g_),.8)*.52,se(np.sin(g_),.8)*.66; C,N,B,T=at(uS+sx.ravel()); C,N,B,T=[q.reshape(*sx.shape,3) for q in(C,N,B,T)]; rad=nrm(np.stack([np.cos(g_)/.52,np.sin(g_)/.66],-1)); tube=.052
sheet(C+B*sy[...,None]+N*(.20+tube*np.sin(h_)*1.0+.05*np.abs(np.cos(g_)))[...,None]+(T*rad[...,:1]+B*rad[...,1:])*(tube*np.cos(h_))[...,None],g_,h_,2)
CV,CNN,CUV,CM,CI=[np.concatenate(x) for x in(CV,CNN,CUV,CM,CI)]; print('collar',len(CV),len(CI),'length',round(TOT,1),'cm')
# ---- pack
o1=len(v)+2*len(ev); np_=len(PKV); VV=np.concatenate([v]+[e[0] for e in E]+[PKV,PKV*[-1,1,1]]); NN_=np.concatenate([n]+[e[1] for e in E]+[PKN,PKN*[-1,1,1]]); TT=np.concatenate([t,E[0][2]+len(v),E[1][2]+len(v)+len(ev),PKT+o1,PKT[:,::-1]+o1+np_]); a_,b_=300,0; cw=1800
UV=np.concatenate([vuv]+[e[3] for e in E]+[proj('F',ev.reshape(52,33,3)[14,20][None]*[s_,1,1]).__getitem__(0).repeat(np_,0) for s_ in(1,-1)]); UV=np.stack([(UV[:,0]-a_)/cw,UV[:,1]/cw],-1).clip(0,1); kind=np.concatenate([np.zeros(len(v)),np.ones(len(ev)),np.full(len(ev),2),np.ones(np_),np.full(np_,2)])
VC=np.concatenate([vc,np.tile(ec_back*.9,(2*len(ev),1)),np.tile(np.array([190,135,90.])*(1-sm(PKU,.5,.85)[:,None])+np.array([226,186,154.])*sm(PKU,.5,.85)[:,None],(2,1))]); VT=np.concatenate([vt,np.abs(eu),np.abs(eu),PKU,PKU]); EVV=np.concatenate([np.zeros(len(v)),evv.clip(0,1),evv.clip(0,1),.45*PKU,.45*PKU])
S16=lambda a:(a/20*32767).round().clip(-32767,32767).astype('<i2'); S8=lambda a:(a*127).round().clip(-127,127).astype(np.int8); U8=lambda a:a.round().clip(0,255).astype(np.uint8)
im=Image.fromarray(U8(F0)).crop((300,0,2100,1800)).resize((1024,1024),Image.LANCZOS); b=io.BytesIO(); im.save(b,'WEBP',quality=86); TEX=b.getvalue()
sec={'p':S16(VV),'n':S8(np.c_[NN_,np.zeros(len(NN_))]),'uv':(UV*65535).round().astype('<u2'),'c':U8(np.c_[VC,VT*255]),'k':U8(np.c_[kind,EVV*255,np.r_[vnear,np.ones(2*len(ev)+2*np_)]*255,np.r_[0*vnear,*[sm(-evv,-.10,.16)]*2,*[.7*(1-PKU)]*2]*255]),'i':TT.astype('<u4'),'hp':S16(np.c_[p,L]),'hd':S8(np.c_[d,np.where(k==1,.5,np.where(k==-1,-.5,np.where(k==2,1,np.where(k==3,.2,0))))]),'hn':S8(np.c_[nn,ef]),'hc':U8(np.c_[c,w*2500]),'cp':np.c_[CV,CNN,CUV,CM].astype('<f4'),'ci':CI.astype('<u4'),'tex':np.frombuffer(TEX,np.uint8)}
hdr=dict(s={a:[int(x.nbytes)] for a,x in sec.items()},nw=int(keepw.sum()),EC=EC.tolist(),EA=EA.tolist(),EB=EB.tolist(),EN=EN.tolist(),ER=ER,u=[float(u0),float(u1)],fu=fu.tolist(),fl=fl.tolist(),tl=TL,nos=LN['nos'].round(4).tolist(),tc=[*map(float,TA),*map(float,TB),*TW],pr=PR.tolist(),co=CO.tolist(),ir=ir.tolist(),er=(einfo['root']-einfo['n']*.7).tolist(),hq=headquad(einfo['root']-einfo['n']*.7).tolist(),eu=einfo['up'].tolist(),en=einfo['n'].tolist(),F=[eyepos('F').tolist()])
h=json.dumps(hdr).encode(); h+=b' '*(-len(h)%4); body=b''.join(x.tobytes()+b'\0'*(-x.nbytes%4) for x in sec.values()); z_=gzip.compress(struct.pack('<I',len(h))+h+body,6); open('cat.bin','wb').write(z_)
print('verts',len(VV),'tris',len(TT),'hair',len(p),'bin',len(z_)//1024,'KB',round(time.time()-t0,1),'s')
