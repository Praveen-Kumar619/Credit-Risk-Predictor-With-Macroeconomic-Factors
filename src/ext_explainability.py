from ext_common import *
def main():
 import shap
 tr,va,te=load_data(); rows=[]
 for fs,nm in [(BORROWER,'A'),(BORROWER+MACRO,'B')]:
  m,p,_,_=fit_predict('XGB',tr,va,te,fs); sample=te.sample(min(20000,len(te)),random_state=SEED); X=p.transform(sample[fs]); Xd=X.toarray() if hasattr(X,'toarray') else X; ex=shap.TreeExplainer(m); sv=ex.shap_values(Xd); sv=sv[1] if isinstance(sv,list) else sv; names=p.get_feature_names_out(); imp=np.abs(sv).mean(0); pd.DataFrame({'Feature':names,'MeanAbsSHAP':imp}).sort_values('MeanAbsSHAP',ascending=False).to_csv(os.path.join(OUT,f'shap_importance_xgb_{nm}.csv'),index=False)
  top=pd.DataFrame({'Feature':names,'MeanAbsSHAP':imp}).sort_values('MeanAbsSHAP',ascending=False).head(20); plt.figure(figsize=(7,5)); plt.barh(top.Feature[::-1],top.MeanAbsSHAP[::-1]); plt.title(f'XGB-{nm} global SHAP'); savefig(f'shap_bar_xgb_{nm}.png'); shap.summary_plot(sv,Xd,feature_names=names,show=False,max_display=20); savefig(f'shap_beeswarm_xgb_{nm}.png')
 # permutation importance on LR-B using validation only for scoring
 from sklearn.inspection import permutation_importance
 m,p,_,_=fit_predict('LR',tr,va,te,BORROWER+MACRO); s=sample_strat(te,2000); X=p.transform(s[BORROWER+MACRO]); X=X.toarray() if hasattr(X,'toarray') else X; r=permutation_importance(m,X,s.default,scoring='roc_auc',n_repeats=3,random_state=SEED); pd.DataFrame({'Feature':p.get_feature_names_out(),'ImportanceMean':r.importances_mean,'ImportanceStd':r.importances_std}).sort_values('ImportanceMean',ascending=False).to_csv(os.path.join(OUT,'permutation_importance_lr_b.csv'),index=False)
if __name__=='__main__': main()
