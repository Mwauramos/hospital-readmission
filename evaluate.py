"""Offline evaluation. Only aggregate results are written to disk."""
from pathlib import Path
from hashlib import sha256
import json
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = 'https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip'
DIGEST = 'f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a'
FEATURES = ['time_in_hospital','num_lab_procedures','num_procedures','num_medications',
            'number_outpatient','number_emergency','number_inpatient','number_diagnoses']
GRID = list(range(1,51))

def read(path):
    if sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Review the dataset revision before rebuilding")
    with ZipFile(path) as z:
        d=pd.read_csv(z.open('diabetic_data.csv'),usecols=FEATURES+[
            'patient_nbr','encounter_id','age','readmitted','discharge_disposition_id'])
    if len(d)!=101766 or not d.encounter_id.is_unique or d.isna().any().any():
        raise ValueError("Unexpected records")
    if set(d.readmitted)!={'<30','>30','NO'}:
        raise ValueError("Unknown label")
    d=d.loc[~d.discharge_disposition_id.isin([11,13,14,19,20,21])].copy()
    d['y']=d.readmitted.eq('<30').astype(int)
    d['band']=pd.cut(d.age.str.extract(r'(\d+)')[0].astype(int),[-1,39,59,79,99],
                     labels=['Under 40','40–59','60–79','80+'])
    return d

def partition(d):
    def split(frame,fraction,seed):
        s=GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed)
        a,b=next(s.split(frame,groups=frame.patient_nbr))
        return frame.iloc[a],frame.iloc[b]
    pool,test=split(d,.2,42)
    train,val=split(pool,.25,43)
    if sum(x.patient_nbr.nunique() for x in (train,val,test))!=d.patient_nbr.nunique():
        raise ValueError("Patient leakage")
    return train,val,test

def metrics(y,p):
    return dict(ap=average_precision_score(y,p),auc=roc_auc_score(y,p),brier=brier_score_loss(y,p))

def counts(y,p,t):
    yes=p>=t/100
    tp=int(((y==1)&yes).sum())
    fp=int(yes.sum())-tp
    fn=int(y.sum())-tp
    return dict(threshold=t,tp=tp,fp=fp,fn=fn,tn=len(y)-tp-fp-fn,
                precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1))

def evaluate(d):
    train,val,test=partition(d)
    folds={k:dict(n=len(v),patients=v.patient_nbr.nunique(),events=int(v.y.sum()))
           for k,v in zip(['Training','Validation','Test'],(train,val,test))}
    models={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
            'Gradient boosting':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,
                                       learning_rate=.08,early_stopping=False,random_state=42)}
    def predict(m,frame):
        return m.predict_proba(frame[FEATURES])[:,1]
    preds={}
    for name,m in models.items():
        m.fit(train[FEATURES],train.y)
        preds[name]=predict(m,val)
    valid={k:metrics(val.y,v) for k,v in preds.items()}
    winner=max(valid,key=lambda k:valid[k]['ap'])
    curve=[counts(val.y.to_numpy(),preds[winner],i) for i in GRID]
    t=max(curve,key=lambda r:r['f1'])['threshold']
    p=predict(models[winner],test)
    y=test.y.to_numpy()
    bands=[]
    for label,mask in [(b,(test.band==b).to_numpy()) for b in test.band.cat.categories]:
        bands.append(dict(age=label,n=int(mask.sum()),**counts(y[mask],p[mask],t)))
    deciles=[]
    for i,idx in enumerate(np.array_split(np.argsort(p,kind='stable'),10),1):
        deciles.append(dict(group=i,n=len(idx),predicted=p[idx].mean(),observed=y[idx].mean()))
    return dict(splits=folds,validation=valid,selected=winner,curve=curve,ages=bands,
                deciles=deciles,baseline=metrics(y,np.full(len(y),train.y.mean())),
                test={**metrics(y,p),**counts(y,p,t)})

if __name__=='__main__':
    out=evaluate(read(Path(sys.argv[1])))
    Path(__file__).with_name('summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
