from ext_common import *
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
def ece(y,p):
 q=pd.qcut(p,10,duplicates='drop'); return sum(abs(y[q==b].mean()-p[q==b].mean())*sum(q==b)/len(y) for b in q.categories if sum(q==b))
def main():
 tr,va,te=load_data(); rows=[]
 for kind in MODELS:
  for fs,nm in [(BORROWER,'A'),(BORROWER+MACRO,'B')]:
   m,p,pv,pt=fit_predict(kind,tr,va,te,fs); Xv=p.transform(va[fs]); Xt=p.transform(te[fs]);
   for method in ['before','platt','isotonic']:
    if method=='before': pp=pt
    elif method=='platt':
     cal=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000); cal.fit(pv.reshape(-1,1),va.default); pp=cal.predict_proba(pt.reshape(-1,1))[:,1]
    else:
     cal=IsotonicRegression(out_of_bounds='clip'); cal.fit(pv,va.default); pp=cal.predict(pt)
    rows.append({'Model':kind,'FeatureSet':nm,'Method':method,'Brier':brier_score_loss(te.default,pp),'LogLoss':log_loss(te.default,pp,labels=[0,1]),'ECE10':ece(te.default,pp)})
   plt.figure(figsize=(5,4));
   for method,color in [('before','k'),('platt','b'),('isotonic','r')]:
    if method=='before': pp=pt
    elif method=='platt': cal=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000); cal.fit(pv.reshape(-1,1),va.default); pp=cal.predict_proba(pt.reshape(-1,1))[:,1]
    else: cal=IsotonicRegression(out_of_bounds='clip'); cal.fit(pv,va.default); pp=cal.predict(pt)
    a,b=calibration_curve(te.default,pp,n_bins=10,strategy='quantile'); plt.plot(a,b,'o-',label=method,color=color)
   plt.plot([0,1],[0,1],'--',color='gray'); plt.title(f'{kind}-{nm}'); plt.legend(); savefig(f'reliability_{kind}_{nm}.png')
 pd.DataFrame(rows).to_csv(os.path.join(OUT,'recalibration_metrics.csv'),index=False)
if __name__=='__main__': main()
