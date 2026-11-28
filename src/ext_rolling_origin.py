from ext_common import *
def main():
    full=pd.concat(load_data(),ignore_index=True); rows=[]
    for year in range(2012,2018):
        tr=full[full.issue_year<year-1]; va=full[full.issue_year==year-1]; te=full[full.issue_year==year]
        tr=sample_strat(tr,30000); va=sample_strat(va,15000); te=sample_strat(te,15000)
        for kind in MODELS:
            out={}
            for fs,nm in [(BORROWER,'A'),(BORROWER+MACRO,'B')]:
                m,p,pv,pt=fit_predict(kind,tr,va,te,fs,early=False); out[nm]=metrics(te.default,pt,best_f1(va.default,pv))
            for metric in ['ROC_AUC','AP','Brier']: rows.append({'TestYear':year,'Model':kind,'FeatureSet':'B_minus_A','Metric':metric,'Value':out['B'][metric]-out['A'][metric]})
            for fs in ['A','B']:
                for metric in ['ROC_AUC','AP','Brier']: rows.append({'TestYear':year,'Model':kind,'FeatureSet':fs,'Metric':metric,'Value':out[fs][metric]})
    df=pd.DataFrame(rows); df.to_csv(os.path.join(OUT,'rolling_origin_metrics.csv'),index=False)
    d=df[df.FeatureSet=='B_minus_A']; plt.figure(figsize=(10,5));
    for k,g in d.groupby('Model'): plt.plot(g.TestYear.astype(str)+'\n'+g.Metric,g.Value,'o-',label=k)
    plt.axhline(0,color='k',lw=.7); plt.ylabel('B minus A'); plt.legend(); savefig('rolling_origin_macro_delta.png')
    wins=d[d.Metric.isin(['ROC_AUC','AP'])].groupby('Model').apply(lambda x:(x.Value>0).sum()).reset_index(name='positive_folds'); pd.DataFrame(wins).to_csv(os.path.join(OUT,'rolling_origin_help_counts.csv'),index=False)
if __name__=='__main__': main()
