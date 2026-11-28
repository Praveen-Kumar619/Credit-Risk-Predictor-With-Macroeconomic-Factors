from ext_common import *
def main():
 tr,va,te=load_data(); rows=[]
 for kind in MODELS:
  for name,fs in [('A',BORROWER),('B',BORROWER+MACRO),('C',BORROWER+['issue_year'])]:
   m,p,pv,pt=fit_predict(kind,tr,va,te,fs,early=False); rows.append({'Model':kind,'FeatureSet':name,**metrics(te.default,pt,best_f1(va.default,pv))})
 pd.DataFrame(rows).to_csv(os.path.join(OUT,'year_proxy_metrics.csv'),index=False)
if __name__=='__main__': main()
