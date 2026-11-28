from ext_common import *
def main():
 tr,va,te=load_data(); rows=[]; curves=[]
 for kind in MODELS:
  for fs,nm in [(BORROWER,'A'),(BORROWER+MACRO,'B')]:
   m,p,pv,pt=fit_predict(kind,tr,va,te,fs); f1t=best_f1(va.default,pv)
   for ratio in [1,2,3,5,8,10]:
    ts=np.linspace(.01,.99,99); t=min(ts,key=lambda z: np.sum((va.default==1)&(pv<z))*ratio+np.sum((va.default==0)&(pv>=z))); pred=pt>=t; rows.append({'Model':kind,'FeatureSet':nm,'FN_FP_Ratio':ratio,'Threshold':t,'ExpectedCostPerLoan':(((te.default==1)&~pred).sum()*ratio+( (te.default==0)&pred).sum())/len(te),'Recall':metrics(te.default,pt,t)['Recall'],'Precision':metrics(te.default,pt,t)['Precision'],'ApprovalRate':pred.mean(),'ComparatorF1Threshold':f1t}); curves.append((kind,nm,ratio,rows[-1]['ExpectedCostPerLoan']))
 plt.figure(figsize=(8,5));
 for k,nm in [(a,b) for a in MODELS for b in ['A','B']]: g=[x for x in curves if x[0]==k and x[1]==nm]; plt.plot([x[2] for x in g],[x[3] for x in g],'-o',label=k+'-'+nm)
 plt.xlabel('FN:FP cost ratio'); plt.ylabel('2017 expected cost / loan'); plt.legend(); savefig('cost_vs_ratio.png'); pd.DataFrame(rows).to_csv(os.path.join(OUT,'cost_thresholds.csv'),index=False)
if __name__=='__main__': main()
