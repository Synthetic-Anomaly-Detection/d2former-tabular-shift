import numpy as np, glob, os, sys, pandas as pd
DETS=['d2former','tabtransformer','xgboost']; rows=[]
for ds in ['APA','SDN','CICDDoS2019','CRCDDoS2022','BCCC']:
    for g in ['ctgan','tabddpm','tabdiff','tabsyn','tabbyflow']:
        P={}
        for d in DETS:
            f=f'preds/{d}/{ds}/preds_{g}.npz'
            if os.path.exists(f): P[d]=np.load(f,allow_pickle=True)
        if len(P)<3: print('missing',ds,g,list(P)); continue
        cls=[list(P[d]['classes']) for d in DETS]; assert cls[0]==cls[1]==cls[2], (ds,g,cls)
        ys=[P[d]['y_true'] for d in DETS]
        ok=all(len(y)==len(ys[0]) and (y==ys[0]).all() for y in ys)
        y=ys[0]; pr=np.stack([P[d]['y_pred'] for d in DETS])
        agree_all=(pr==y).all(0); disagree_all=(pr!=y).all(0)
        unanim=(pr==pr[0]).all(0); unanim_wrong=unanim&(pr[0]!=y)
        r=dict(ds=ds,gen=g,n=len(y),aligned=ok,single_xgb=(pr[2]==y).mean(),all3_agree=agree_all.mean(),all3_disagree=disagree_all.mean(),unanimous_other_label=unanim_wrong.mean())
        for ci,c in enumerate(cls[0]):
            m=y==ci
            if m.sum(): r[f'U_{c}']=unanim_wrong[m].mean()
        rows.append(r)
df=pd.DataFrame(rows); pd.set_option('display.width',250); print(df.round(3).to_string()); df.to_csv('consensus_summary.csv',index=False)
