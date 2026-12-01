"""Closed-loop multi-agent prototype: Bayesian feature-map CBF (proposed) vs per-step SVM CBF (paper-style)."""
import numpy as np, time, sys
from scipy.linalg import cho_factor, cho_solve
from sklearn.svm import SVC
import scipy.sparse as sps
from scipy.sparse.linalg import splu

# ---------------- world ----------------
CIRC=np.array([[3,6,1.0],[7,7.5,0.8],[6.5,2.5,1.1]])
RECT=np.array([[1,1.5,3,2.7],[8,4,9.2,6.2]])            # xmin,ymin,xmax,ymax
DMAX, NB, R_ROB = 3.5, 72, 0.15
ANG=np.linspace(0,2*np.pi,NB,endpoint=False); DIRS=np.c_[np.cos(ANG),np.sin(ANG)]

def lidar(p):
    """analytic ray casting -> hit distances (DMAX if none)"""
    d=np.full(NB,DMAX)
    for cx,cy,r in CIRC:
        oc=p-np.array([cx,cy]); b=DIRS@oc; c=oc@oc-r*r; disc=b*b-c
        ok=disc>=0; t=-b-np.sqrt(np.where(ok,disc,0)); ok&=t>0; d=np.where(ok,np.minimum(d,t),d)
    for x0,y0,x1,y1 in RECT:
        with np.errstate(divide="ignore",invalid="ignore"):
            tx0=(x0-p[0])/DIRS[:,0]; tx1=(x1-p[0])/DIRS[:,0]; ty0=(y0-p[1])/DIRS[:,1]; ty1=(y1-p[1])/DIRS[:,1]
            tmin=np.maximum(np.minimum(tx0,tx1),np.minimum(ty0,ty1)); tmax=np.minimum(np.maximum(tx0,tx1),np.maximum(ty0,ty1))
        ok=(tmax>=tmin)&(tmin>0); d=np.where(ok,np.minimum(d,tmin),d)
    return d

INFL=R_ROB+0.15; INFLATE=True                                            # inflation = robot radius + margin
def scan_points(p,nfree=4,nocc=3):
    """labels: +1 occupied band at/behind each hit, -1 free samples that stop INFL short of the hit.
       returns points, labels, per-point weights (class-balanced per beam)"""
    d=lidar(p); hit=d<DMAX; Z=[];Y=[];W=[]
    for k in range(nocc):                                 # occupied band: surface + just behind it
        o=k*0.15; Z.append(p+DIRS[hit]*(d[hit]+o)[:,None]); Y.append(np.ones(hit.sum())); W.append(np.full(hit.sum(),nfree/nocc))
    reach=np.where(hit,np.maximum(d-(INFL+0.1 if INFLATE else 0.05),0),d)
    Hp=p+DIRS[hit]*d[hit,None]
    for f in np.linspace(0.15,1.0,nfree):
        F=p+DIRS*(f*reach)[:,None]
        if len(Hp) and INFLATE:                           # C-space inflation: drop free samples within INFL+0.1 of ANY hit
            keep=np.min(np.linalg.norm(F[:,None]-Hp[None],axis=2),axis=1)>INFL+0.1; F=F[keep]
        Z.append(F); Y.append(-np.ones(len(F))); W.append(np.ones(len(F)))
    return np.vstack(Z),np.concatenate(Y),np.concatenate(W)

def clearance(p):
    c=[np.linalg.norm(p-CIRC[i,:2])-CIRC[i,2] for i in range(len(CIRC))]
    for x0,y0,x1,y1 in RECT:
        dx=max(x0-p[0],0,p[0]-x1); dy=max(y0-p[1],0,p[1]-y1)
        c.append(np.hypot(dx,dy) if (dx>0 or dy>0) else -min(p[0]-x0,x1-p[0],p[1]-y0,y1-p[1]))
    return min(c)

def scan_points_paper(p):
    """Gao et al. (CoRL 2024), Sec 4.1 literally: laser END-POINTS only; +1 if a hit, -1 if max range. No weights, no inflation."""
    d=lidar(p); hit=d<DMAX; Z=p+DIRS*d[:,None]; Y=np.where(hit,1.0,-1.0)
    return Z,Y,np.ones(NB)

# ---------------- proposed map: Bayesian linear regression on fixed RBF grid features ----------------
SP, LS = 0.4, 0.4
gx=np.arange(-1,11.01,SP); C=np.array(np.meshgrid(gx,gx)).reshape(2,-1).T; K=len(C)
def feats(Z):
    D=Z[:,None,:]-C[None]; return np.exp(-(D**2).sum(-1)/(2*LS**2)), D
CUT=3.0*LS                                               # truncate RBFs beyond 3 length-scales -> sparse features
NG=len(gx); _n=int(np.ceil(2*CUT/SP))+1; _OFF=np.array([(a,b) for a in range(_n) for b in range(_n)])
def sfeats(Z):
    """sparse feature matrix (vectorised): each point touches only the grid features within CUT"""
    i0=np.floor((Z-gx[0]-CUT)/SP).astype(int)+1
    I=i0[:,None,:]+_OFF[None]; inb=((I>=0)&(I<NG)).all(-1); I=np.clip(I,0,NG-1); k=I[...,1]*NG+I[...,0]
    d2=((Z[:,None,:]-C[k])**2).sum(-1); ok=(d2<CUT**2)&inb
    r=np.repeat(np.arange(len(Z)),len(_OFF)).reshape(len(Z),-1)
    M=sps.csr_matrix((np.exp(-d2[ok]/(2*LS**2)),(r[ok],k[ok])),shape=(len(Z),K)); M.sum_duplicates(); return M

class BayesMap:
    def __init__(s, prior_var=1.0, noise_var=0.3, forget=0.9):
        s.P0=sps.identity(K,format="csc")/prior_var; s.Lam=s.P0.copy(); s.eta=np.zeros(K); s.nv=noise_var; s.lam=forget; s.dirty=True
    def decay(s):                                        # forgetting: bounded information, tolerates repeated/correlated scans
        s.Lam=s.lam*s.Lam+(1-s.lam)*s.P0; s.eta=s.lam*s.eta
    def update(s,Z,Y,W):                                 # info-form update: additive, order-independent, sparse
        F=sfeats(Z); FW=sps.diags(W)@F; s.Lam=(s.Lam+(FW.T@F)/s.nv).tocsc(); s.eta+=FW.T@Y/s.nv; s.dirty=True
    def _fact(s):
        if s.dirty:
            c=cho_factor(s.Lam.toarray()); s.cf=type("F",(),{"solve":staticmethod(lambda b,c=c: cho_solve(c,b))})
            s.m=s.cf.solve(s.eta); s.dirty=False
    def h_batch(s,Q,beta):
        s._fact(); F,_=feats(Q); mu=F@s.m; var=np.einsum('ij,ji->i',F,s.cf.solve(np.ascontiguousarray(F.T)))
        return -(mu+beta*np.sqrt(np.maximum(var,1e-12)))
    def h(s,p,beta):                                     # h = -(mu + beta*sigma), with gradient
        s._fact(); f,D=feats(p[None]); f=f[0]; D=D[0]
        df=-(D/LS**2)*f[:,None]                          # d psi / dp   (K x 2)
        v=s.cf.solve(f); mu=f@s.m; sig=np.sqrt(max(f@v,1e-12))
        gmu=df.T@s.m; gsig=(df.T@v)/sig
        return -(mu+beta*sig), -(gmu+beta*gsig)

# ---------------- baseline: paper-style SVM retrained every step on current pooled scans ----------------
class SVMMap:
    def __init__(s,g=1.0): s.g=g; s.buf=[]
    def decay(s): pass
    def update(s,Z,Y,W): s.buf.append((Z,Y,W))
    def fit(s):
        Z=np.vstack([b[0] for b in s.buf]); Y=np.concatenate([b[1] for b in s.buf]); W=np.concatenate([b[2] for b in s.buf]); s.buf=[]
        s.one=len(np.unique(Y))<2                         # SVM cannot train on a scan with no obstacle in view
        if not s.one: s.clf=SVC(kernel="rbf",gamma=s.g,C=10).fit(Z,Y,sample_weight=W)
    def h_batch(s,Q,beta=None): return np.ones(len(Q)) if s.one else -s.clf.decision_function(Q)
    def h(s,p,beta=None):
        if s.one: return 1.0,np.zeros(2)                  # workaround: treat everything as safe
        sv=s.clf.support_vectors_; a=s.clf.dual_coef_[0]; D=p-sv; k=np.exp(-s.g*(D**2).sum(1))
        val=a@k+s.clf.intercept_[0]; grad=(a*k)@(-2*s.g*D)
        return -val,-grad

# ---------------- tiny exact QP: min ||u-un||^2 s.t. A u >= b (2-D, enumerate active sets) ----------------
def qp2(un,A,b):
    cands=[un]
    for i in range(len(b)):
        a=A[i]
        if a@a>1e-12: cands.append(un+a*(b[i]-a@un)/(a@a))   # skip degenerate (zero-gradient) rows
        for j in range(i+1,len(b)):
            M=np.array([A[i],A[j]])
            if abs(np.linalg.det(M))>1e-9: cands.append(np.linalg.solve(M,[b[i],b[j]]))
    best=None
    for u in cands:
        if np.all(A@u>=b-1e-7):
            c=np.sum((u-un)**2)
            if best is None or c<best[0]: best=(c,u)
    return (best[1],True) if best else (np.zeros(2),False)

# ---------------- local sub-goal selection (replaces the paper's sampling-based exploration) ----------------
CAND=np.array([[np.cos(a),np.sin(a)] for a in np.linspace(0,2*np.pi,24,endpoint=False)])
def subgoal(mp,p,goal,hist,beta,margin=0.05):
    tgt=[goal] if np.linalg.norm(goal-p)<1.6 else []
    tgt+= [p+r*c for r in (0.8,1.6) for c in CAND]
    best=None
    for c in tgt:
        seg=p+np.linspace(0.1,1,8)[:,None]*(c-p)
        if np.min(mp.h_batch(seg,beta))<margin: continue
        score=np.linalg.norm(c-goal)+0.6*sum(np.linalg.norm(c-q)<0.6 for q in hist[-200::10])
        if best is None or score<best[0]: best=(score,c)
    return goal if best is None else best[1]

def mp_safe(mp,q,beta):
    return mp.h_batch(q[None],beta)[0]>=0

# ---------------- closed loop ----------------
def run(method, share=True, use_subgoal=True, labels='ours', planner=None, S=None, G=None, n_explore=30, rng_seed=0, n_steps=700, dt=0.05, umax=1.0, comm=4.0, beta=2.0, alpha=2.0, seed=0, verbose=False):
    if S is None: S=np.array([[0.3,0.3],[9.7,0.3],[0.3,5.0],[0.3,9.7],[9.7,9.7],[5.0,0.2]])
    if G is None: G=np.array([[9.7,9.7],[0.3,9.7],[9.7,5.0],[9.7,0.3],[0.3,0.3],[5.0,9.8]])
    if planner is None: planner='subgoal' if use_subgoal else 'none'
    scanf=scan_points if labels=='ours' else scan_points_paper
    rng=np.random.default_rng(rng_seed); mode=['conv']*len(S); left=[0]*len(S); n_expl_events=0
    n=len(S); P=S.copy(); done=np.zeros(n,bool)
    maps=[BayesMap() if method=="bayes" else SVMMap() for _ in range(n)]
    sub=G.copy(); hist=[[] for _ in range(n)]; explore_flag=[False]*n
    t_map=[]; minclr=np.inf; minsep=np.inf; infeas=0; bytes_sent=0
    traj=[P.copy()]; t_arr=np.full(len(S),np.nan)
    for t in range(n_steps):
        scans=[scanf(P[i]) for i in range(n)]
        for i in range(n):                                # each agent ingests its own + neighbours' NEW scan (each once)
            t0=time.perf_counter(); maps[i].decay()
            for j in range(n):
                if j==i or (share and np.linalg.norm(P[i]-P[j])<=comm):
                    maps[i].update(*scans[j]); bytes_sent+= (0 if j==i else NB*2*4)
            if method=="svm": maps[i].fit()
            hval,hg=maps[i].h(P[i],beta)
            t_map.append(time.perf_counter()-t0)
            hist[i].append(P[i].copy())
            if planner=='subgoal' and t%10==0: sub[i]=subgoal(maps[i],P[i],G[i],hist[i],beta)
            if planner=='paper_explore':                 # Gao et al. App. B, Alg. 1 (trigger: QP infeasible OR stalled)
                if mode[i]=='explore':
                    left[i]-=1
                    if left[i]<=0: mode[i]='conv'; sub[i]=G[i]
                stalled = t>=40 and np.linalg.norm(P[i]-hist[i][-40])<0.15 and not done[i]
                if mode[i]=='conv' and (stalled or explore_flag[i]):
                    for _ in range(50):                  # sample x_sample within LiDAR range until a safe action is found
                        r=DMAX*np.sqrt(rng.uniform()); a=rng.uniform(0,2*np.pi); xs=P[i]+r*np.array([np.cos(a),np.sin(a)])
                        uu=xs-P[i]; uu=uu/max(np.linalg.norm(uu),1e-9)*umax
                        if mp_safe(maps[i],P[i]+dt*uu,beta): sub[i]=xs; mode[i]='explore'; left[i]=n_explore; n_expl_events+=1; break
                    explore_flag[i]=False
            g=sub[i]-P[i]; un=1.5*g; nrm=np.linalg.norm(un); un=un/nrm*min(nrm,umax) if nrm>0 else un
            A=[hg]; b=[-alpha*hval]
            for j in range(n):                            # pairwise agent CBFs from communicated positions (no learning)
                if j!=i and np.linalg.norm(P[i]-P[j])<=comm:
                    dpj=P[i]-P[j]; hij=dpj@dpj-(2*R_ROB+0.1)**2
                    A.append(2*dpj); b.append(-alpha*hij/2)
            A+= [np.array([1,0]),np.array([-1,0]),np.array([0,1]),np.array([0,-1])]; b+=[-umax]*4
            u,ok=qp2(un,np.array(A),np.array(b)); infeas+= (not ok)
            if not ok: explore_flag[i]=True
            if done[i]: u=np.zeros(2)
            P[i]=P[i]+dt*u
        for i in range(n):
            minclr=min(minclr,clearance(P[i])-R_ROB)
            if np.linalg.norm(P[i]-G[i])<0.2 and not done[i]: done[i]=True; t_arr[i]=(t+1)*dt
            for j in range(i+1,n): minsep=min(minsep,np.linalg.norm(P[i]-P[j])-2*R_ROB)
        traj.append(P.copy())
        if done.all(): break
    return dict(method=method,steps=t+1,success=done.mean(),min_obstacle_clearance=minclr,
                min_agent_gap=minsep,ms_per_agent_step=1000*np.mean(t_map),qp_infeasible=infeas,mean_arrival_s=float(np.nanmean(t_arr)) if done.any() else float('nan'),collided=bool(minclr<0),explore_events=n_expl_events,traj=np.array(traj),maps=maps,S=S,G=G)

if __name__=="__main__":
    for m in sys.argv[1:]:
        r=run(m); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
