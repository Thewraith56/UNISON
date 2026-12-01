exec(open("sim2.py").read().split("robots4=")[0])
import math
from scipy.special import gammaln
robots4=[(4.5,4.5),(1.5,8.5),(9.5,9.5),(9.5,1),(4,0.3)]
for along in [False,True]:
  for g in [0.6,1.0]:
    P,Y=[],[]
    for r in robots4:
        p,y=(lidar2 if along else lidar)(np.array(r));P.append(p);Y.append(y)
    P=np.vstack(P);Y=np.concatenate(Y); m=len(Y)
    clf=SVC(kernel="rbf",gamma=g,C=1e6).fit(P,Y)
    a=clf.dual_coef_[0]; S=clf.support_vectors_
    K=np.exp(-g*((S[:,None,:]-S[None,:,:])**2).sum(-1))
    wn=math.sqrt(a@K@a)
    f=clf.decision_function(P); eps=np.min(Y*f)/wn
    train_err=np.mean(np.sign(f)!=Y)
    k=math.ceil((8/eps)**2); d=0.05
    margin=2/m*(k*math.log2(8*math.e*m/k)*math.log2(32*m)+math.log(m*m/d))
    s=len(S)
    lnbin=gammaln(m+1)-gammaln(s+1)-gammaln(m-s+1)
    comp=(lnbin+math.log(m/d))/(m-s)
    print(f"along={along} gamma={g} m={m} SVs={s} eps={eps:.3f} kappa={k} trainerr={train_err} marginbound={margin:.2f} compressionbound={comp:.3f}")
