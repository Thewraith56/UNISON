exec(open("sim2.py").read().split("robots4=")[0])
import time, warnings; warnings.filterwarnings("ignore")
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

robots=[(4.5,4.5),(1.5,8.5),(9.5,9.5),(9.5,1),(4,0.3)]
P,Y=[],[]
for r in robots:
    p,y=lidar2(np.array(r)); P.append(p); Y.append(y)
P=np.vstack(P); Y=np.concatenate(Y)        # +1 obstacle, -1 free
H=P[Y==1]
g=1.0; ls=1/np.sqrt(2*g)

def ellipse_h(Q):
    lab=DBSCAN(eps=0.5,min_samples=3).fit_predict(H)
    hs=[]
    for c in set(lab)-{-1}:
        C=H[lab==c]; mu=C.mean(0); S=np.cov(C.T)+1e-3*np.eye(2); Si=np.linalg.inv(S)
        m=np.einsum('ij,jk,ik->i',C-mu,Si,C-mu).max()*1.05   # scale to enclose cluster
        hs.append(np.einsum('ij,jk,ik->i',Q-mu,Si,Q-mu)/m-1)
    return np.min(hs,axis=0)

methods={}
def add(name,fit,score): methods[name]=(fit,score)
add("SVM (RBF) [paper]", lambda: SVC(kernel="rbf",gamma=g,C=10).fit(P,Y), lambda m,Q: -m.decision_function(Q))
add("GP regression on labels (mean)", lambda: GaussianProcessRegressor(RBF(ls)+WhiteKernel(0.05),optimizer=None).fit(P,Y), lambda m,Q: -m.predict(Q))
add("GP lower confidence (mu-2sigma)", lambda: GaussianProcessRegressor(RBF(ls)+WhiteKernel(0.05),optimizer=None).fit(P,Y),
    lambda m,Q: (lambda mu,sd: -(mu+2*sd))(*m.predict(Q,return_std=True)))
add("Hilbert map (random features + logistic)", lambda: make_pipeline(RBFSampler(gamma=g,n_components=400,random_state=0),LogisticRegression(C=100,max_iter=3000,class_weight="balanced")).fit(P,Y),
    lambda m,Q: -m.decision_function(Q))
add("Polynomial logistic (deg 8)", lambda: make_pipeline(StandardScaler(),PolynomialFeatures(8),LogisticRegression(C=100,max_iter=5000,class_weight="balanced")).fit(P,Y), lambda m,Q: -m.decision_function(Q))
add("k-NN (k=3, distance-weighted)", lambda: KNeighborsClassifier(3,weights="distance").fit(P,Y), lambda m,Q: 1-2*m.predict_proba(Q)[:,1])
add("Neural net (MLP 64x64, tanh)", lambda: MLPClassifier((64,64),activation="tanh",max_iter=3000,random_state=0).fit(np.vstack([P]+[H]*20),np.concatenate([Y]+[np.ones(len(H))]*20)), lambda m,Q: 1-2*m.predict_proba(Q)[:,1])
add("GMM density on hits", lambda: GaussianMixture(12,random_state=0).fit(H), lambda m,Q: -(m.score_samples(Q)-np.percentile(m.score_samples(H),5)))
add("Geometric: DBSCAN + ellipses", lambda: None, lambda m,Q: ellipse_h(Q))

# evaluation grid: only where some robot could see (within dmax)
G2=G; seen=np.zeros(len(G2),bool)
for r in robots: seen|=np.linalg.norm(G2-np.array(r),axis=1)<=3.5
truth_obs=np.array([inside(q) for q in G2])
from scipy.spatial import cKDTree
skin=truth_obs & (cKDTree(H).query(G2)[0]<0.3)
rows=[]
fig,axs=plt.subplots(3,3,figsize=(15,15.5))
for ax,(name,(fit,score)) in zip(axs.ravel(),methods.items()):
    t=time.perf_counter(); m=fit(); tt=time.perf_counter()-t
    h=score(m,G2)
    safe=h>0
    fs=np.mean(safe[skin]); fu=np.mean(~safe[seen&~truth_obs])
    rows.append((name,tt*1000,fs,fu))
    draw_world(ax)
    hh=h.reshape(xx.shape)
    ax.contourf(xx,yy,hh,levels=[-1e9,0],colors=["#e4572e"],alpha=0.30)
    ax.contour(xx,yy,hh,levels=[0],colors=["#c0392b"],linewidths=2)
    ax.scatter(H[:,0],H[:,1],s=4,c="k")
    for r in robots: ax.plot(*r,"g*",ms=12,mec="k")
    ax.set_title(f"{name}\nfit {tt*1000:.0f} ms | false-safe {fs:.1%} | over-cautious {fu:.1%}",fontsize=10)
plt.tight_layout(); plt.savefig("learner_comparison.png",dpi=110)
print(f"L = {len(Y)} training points ({len(H)} hits)")
for r in rows: print(f"{r[0]:42s} fit={r[1]:8.1f} ms  false-safe={r[2]:.3f}  over-cautious={r[3]:.3f}")
