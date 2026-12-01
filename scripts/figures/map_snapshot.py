"""Snapshot of one robot's UNISON map and an SVM fitted to the same scans (paper Fig. 4).
Usage: python scripts/figures/map_snapshot.py <env> <task> <step> <robot>   (paper: 0 4 60 4)
"""
import sys, json, yaml, numpy as np
from unison.paths import CONFIG, FROZEN, GAT, RAW, ROOT, run_path
FIG = ROOT / 'results' / 'figures'; FIGDATA = FIG / 'data'
FIG.mkdir(parents=True, exist_ok=True); FIGDATA.mkdir(parents=True, exist_ok=True)
from unison.benchmark.evaluate import episodes
import unison.unison as PR
from unison.oeclbf.svm_cbf import SVMBarrier, lidar_samples
from scipy.linalg import cho_factor, cho_solve
e,k,T,i = int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
cfg=yaml.safe_load(open(CONFIG))
ep=[x for x in episodes(cfg) if (x['env'],x['task'],x['trial'])==(e,k,0)][0]
fp=json.load(open(FROZEN))['params']
MAPS=[]; orig=PR.BayesMap.__init__
def init(self,*a,**kw): orig(self,*a,**kw); MAPS.append(self)
PR.BayesMap.__init__=init
out=PR.run_episode_unison(ep['world'],ep['S'],ep['G'],ep['L'],cfg,seed=ep['seed'],params=dict(fp,record_traj=True),max_steps=T)
P=out['traj'][-1][0]; mp=MAPS[i]; w=ep['world']
r,dmax=cfg['agent']['radius'],cfg['lidar']['d_max']; L=cfg['lidar']['n_rays']; ang=2*np.pi*np.arange(L)/L
# scans the map received at the last step: robot i + neighbours in range (positions at that step)
nb=[j for j in range(len(P)) if np.linalg.norm(P[j]-P[i])<=cfg['comm_radius']]
Zs,ys=[],[]; hits=[]
for j in nb:
    d=w.lidar(P[j],ang,dmax); z,y=lidar_samples(P[j],d,ang,dmax,cfg['svm']); Zs.append(z); ys.append(y)
    hm=d<dmax-1e-9; hits.append(P[j]+d[hm,None]*np.stack([np.cos(ang[hm]),np.sin(ang[hm])],1))
bar=SVMBarrier(cfg['svm']['C'],cfg['svm']['gamma']).fit(np.concatenate(Zs),np.concatenate(ys))
xs=np.linspace(0,w.width,321); yy=np.linspace(0,w.height,241); X,Y=np.meshgrid(xs,yy); Q=np.stack([X.ravel(),Y.ravel()],1)
Lm=mp.c*mp.A.copy(); Lm[np.diag_indices(mp.K)]+=mp.p0; cf=cho_factor(Lm); m=cho_solve(cf,mp.c*mp.b)
mu=np.empty(len(Q)); sg=np.empty(len(Q))
for s in range(0,len(Q),4000):
    F=np.exp(-((Q[s:s+4000,None,:]-mp.C[None])**2).sum(-1)/(2*mp.P['ls']**2))
    mu[s:s+4000]=F@m; sg[s:s+4000]=np.sqrt(np.maximum(np.einsum('ij,ji->i',F,cho_solve(cf,F.T)),1e-12))
hs=bar.value(Q)
np.savez(FIGDATA / f'snap_{e}_{k}_{T}_{i}.npz',X=X,Y=Y,mu=mu.reshape(X.shape),sig=sg.reshape(X.shape),hsvm=hs.reshape(X.shape),
         P=P,i=i,nb=np.array(nb),hits=np.concatenate(hits),rects=w.rects,circles=w.circles,G=ep['G'],beta=fp.get('beta',2.0))
print('robot',i,'pos',P[i],'neighbours',nb,'steps run',T)
