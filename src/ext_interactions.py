from ext_common import *
def add_inter(df):
 x=df.copy()
 for m in MACRO:
  z=(x[m]-x[m].mean())/(x[m].std()+1e-9)
  for c in ['grade','term_months','int_rate']:
   if c=='int_rate': x[f'{m}_x_{c}']=z*x[c]
   else: x[f'{m}_x_{c}']=z*x[c].astype('category').cat.codes
 return x
def main():
 tr,va,te=map(add_inter,load_data()); rows=[]
 for name,fs in [('A',BORROWER),('B',BORROWER+MACRO),('B_inter',BORROWER+MACRO+[f'{m}_x_{c}' for m in MACRO for c in ['grade','term_months','int_rate']])]:
  m,p,pv,pt=fit_predict('LR',tr,va,te,fs); rows.append({'FeatureSet':name,**metrics(te.default,pt,best_f1(va.default,pv))})
 # Post-hoc paired bootstrap on the already-inspected 2017 cohort; ranking only.
 rng=np.random.default_rng(20261012); base={}
 for name,fs in [('A',BORROWER),('B',BORROWER+MACRO),('B_inter',BORROWER+MACRO+[f'{m}_x_{c}' for m in MACRO for c in ['grade','term_months','int_rate']])]:
  mm,pp,_,pred=fit_predict('LR',tr,va,te,fs); base[name]=pred
 out=[]; y=te.default.to_numpy()
 for name in ['B','B_inter']:
  dif=[]
  for _ in range(300):
   ix=rng.choice(len(y),len(y),replace=True); dif.append(average_precision_score(y[ix],base[name][ix])-average_precision_score(y[ix],base['A'][ix]))
  out.append({'Comparison':name+' minus A','AP_Delta':average_precision_score(y,base[name])-average_precision_score(y,base['A']),'CI_Lower':np.quantile(dif,.025),'CI_Upper':np.quantile(dif,.975),'Bootstrap_Replicates':300,'Seed':20261012})
 pd.DataFrame(rows).to_csv(os.path.join(OUT,'interaction_metrics.csv'),index=False); pd.DataFrame(out).to_csv(os.path.join(OUT,'interaction_paired_bootstrap.csv'),index=False)
if __name__=='__main__': main()
