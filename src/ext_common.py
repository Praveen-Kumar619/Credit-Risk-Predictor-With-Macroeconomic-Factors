import os, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, precision_recall_fscore_support
import joblib
try: import xgboost as xgb
except Exception: xgb = None

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'results_extensions'); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(BASE, 'data', 'processed')
BORROWER = ['loan_amnt','term_months','int_rate','installment','grade','sub_grade','emp_length','home_ownership','annual_inc','verification_status','purpose','dti','delinq_2yrs','fico_range_low','fico_range_high','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','pub_rec_bankruptcies']
MACRO = ['unemployment','inflation','GDP_growth','real_interest_rate','GDP_per_capita']
CAT = ['term_months','grade','sub_grade','emp_length','home_ownership','verification_status','purpose']
MODELS = ['LR','RF','XGB']
SEED=42

def load_data():
    return tuple(pd.read_csv(os.path.join(DATA, f)) for f in ['train.csv','validation.csv','test.csv'])
def prep(features):
    cat=[c for c in features if c in CAT]; num=[c for c in features if c not in cat]
    return ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)])
def model(kind, c=.01, n_estimators=150):
    if kind=='LR': return LogisticRegression(C=c, class_weight='balanced', penalty='l2', solver='lbfgs', max_iter=1000, random_state=SEED)
    if kind=='RF': return RandomForestClassifier(n_estimators=n_estimators,max_depth=14,min_samples_leaf=20,max_features='sqrt',class_weight='balanced_subsample',random_state=SEED,n_jobs=-1)
    return xgb.XGBClassifier(n_estimators=500,learning_rate=.05,max_depth=6,subsample=.8,colsample_bytree=.8,min_child_weight=10,eval_metric='aucpr',tree_method='hist',scale_pos_weight=4.896303,random_state=SEED,n_jobs=4,early_stopping_rounds=35)
def fit_predict(kind, train, val, test, features, c=.01, early=True):
    # Reuse the project's frozen main artifacts for the documented split.
    if len(train)>100000 and set(train.issue_year.unique())==set(range(2007,2015)) and set(val.issue_year.unique())=={2015,2016} and set(test.issue_year.unique())=={2017} and features in (BORROWER, BORROWER+MACRO):
        tag={'LR':'lr','RF':'rf','XGB':'xgb'}[kind]+('_macro' if features==BORROWER+MACRO else '_borrower')
        p=joblib.load(os.path.join(BASE,'models','preprocessor_'+('macro' if features==BORROWER+MACRO else 'borrower')+'.joblib'))
        m=joblib.load(os.path.join(BASE,'models',tag+'.joblib')); return m,p,m.predict_proba(p.transform(val[features]))[:,1],m.predict_proba(p.transform(test[features]))[:,1]
    p=prep(features); X=p.fit_transform(train[features]); V=p.transform(val[features]); T=p.transform(test[features]); m=model(kind,c)
    if kind=='XGB' and early: m.fit(X,train.default,eval_set=[(V,val.default)],verbose=False)
    else:
        if kind=='XGB': m.set_params(early_stopping_rounds=None)
        m.fit(X,train.default)
    return m,p,m.predict_proba(V)[:,1],m.predict_proba(T)[:,1]
def metrics(y,p,t=.5):
    pr,rc,f1,_=precision_recall_fscore_support(y,p>=t,average='binary',zero_division=0)
    return {'ROC_AUC':roc_auc_score(y,p),'AP':average_precision_score(y,p),'Brier':brier_score_loss(y,p),'LogLoss':log_loss(y,p,labels=[0,1]),'Precision':pr,'Recall':rc,'F1':f1,'Threshold':t}
def best_f1(y,p):
    ts=np.linspace(.01,.99,99); return float(max(ts,key=lambda t: precision_recall_fscore_support(y,p>=t,average='binary',zero_division=0)[2]))
def savefig(name): plt.tight_layout(); plt.savefig(os.path.join(OUT,name),dpi=160); plt.close()
def sample_strat(df,n=30000):
    if len(df)<=n:return df.copy()
    s=df.groupby(['issue_year','default'],group_keys=False).apply(lambda x:x.sample(min(len(x),max(1,round(n*len(x)/len(df)))),random_state=SEED))
    return s.sample(n=min(n,len(s)),random_state=SEED)
def existing_predictions():
    _,v,t=load_data(); vp=pd.read_csv(os.path.join(BASE,'predictions','val_predictions.csv')); tp=pd.read_csv(os.path.join(BASE,'predictions','test_predictions.csv'))
    return v,t,vp,tp
