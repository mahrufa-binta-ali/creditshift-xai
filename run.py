"""CreditShift-XAI: controlled credit-limit population-shift experiment."""
import argparse, json, hashlib, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.calibration import calibration_curve
from scipy.special import expit, logit
from scipy.stats import spearmanr

URL = 'https://archive.ics.uci.edu/static/public/350/data.csv'
SEED = 42
LIMIT = 150_000
PAY = ['PAY_0'] + [f'PAY_{i}' for i in range(2,7)]
BILL = [f'BILL_AMT{i}' for i in range(1,7)]
PMT = [f'PAY_AMT{i}' for i in range(1,7)]
NAMES = ['LIMIT_BAL','SEX','EDUCATION','MARRIAGE','AGE'] + PAY + BILL + PMT
RENAME = {f'X{i+1}': n for i,n in enumerate(NAMES)} | {'Y':'default','default.payment.next.month':'default','default payment next month':'default','PAY_1':'PAY_0'}

def load_data(path):
    if path.exists():
        df = pd.read_csv(path)
    else:
        print(f'Downloading official UCI CSV to {path}', flush=True)
        try:
            df = pd.read_csv(URL)
        except Exception as e:
            raise RuntimeError(f'Download failed. Open {URL} in your browser, save the CSV as {path}, then rerun.') from e
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    df = df.rename(columns=RENAME)
    required = ['ID','default'] + NAMES
    if not set(required).issubset(df.columns):
        raise ValueError(f'Missing columns: {set(required)-set(df.columns)}')
    df = df[required].apply(pd.to_numeric, errors='raise')
    if df.isna().any().any() or df.ID.duplicated().any() or set(df.default.unique()) != {0,1} or (df.LIMIT_BAL<=0).any():
        raise ValueError('Invalid missing values, duplicate IDs, target or credit limits.')
    return df.set_index('ID')

def features(d):
    # Demographics retained only in raw table for auditing; ID is never a feature.
    z = d[['LIMIT_BAL']+PAY+BILL+PMT].copy().astype(float)
    z['mean_utilization'] = d[BILL].mean(axis=1)/d.LIMIT_BAL
    z['recent_utilization'] = d[BILL[0]]/d.LIMIT_BAL
    z['mean_payment_to_limit'] = d[PMT].mean(axis=1)/d.LIMIT_BAL
    z['delinquent_months'] = (d[PAY]>0).sum(axis=1)
    z['max_delay'] = d[PAY].max(axis=1)
    return z

def split_data(d, seed=SEED):
    source = d[d.LIMIT_BAL<=LIMIT]
    target = d[d.LIMIT_BAL>LIMIT]
    def split(x, frac, s):
        return train_test_split(x, test_size=frac, stratify=x.default, random_state=s)
    s_train,s_hold = split(source,.4,seed)
    s_val,s_test = split(s_hold,.5,seed+1)
    t_dev,t_test = split(target,.8,seed+2)
    t_train,t_val = split(t_dev,.5,seed+3)
    parts = dict(source_train=s_train, source_val=s_val, source_test=s_test,
                 target_train=t_train, target_val=t_val, target_test=t_test)
    all_ids = np.concatenate([p.index.to_numpy() for p in parts.values()])
    assert len(all_ids)==len(d)==len(np.unique(all_ids))
    return parts

def tree(seed):
    return xgb.XGBClassifier(n_estimators=220,max_depth=4,learning_rate=.05,
        subsample=.85,colsample_bytree=.85,reg_lambda=2,objective='binary:logistic',
        eval_metric='logloss',random_state=seed,n_jobs=2,tree_method='hist')

def prob(model,d): return model.predict_proba(features(d))[:,1]

def tune_threshold(y,p,fn_cost=5,fp_cost=1):
    grid=np.linspace(0,1,201)
    costs=[fn_cost*np.sum((p<t)&(y==1))+fp_cost*np.sum((p>=t)&(y==0)) for t in grid]
    return float(grid[np.argmin(costs)])

def ece(y,p):
    bins=np.minimum((p*10).astype(int),9)
    return float(sum(np.sum(bins==i)*abs(y[bins==i].mean()-p[bins==i].mean())
                     for i in range(10) if np.any(bins==i))/len(y))

def metrics(y,p,t,fn_cost=5,fp_cost=1):
    y=np.asarray(y); p=np.asarray(p); pred=p>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y),default_rate=y.mean(),auroc=roc_auc_score(y,p),
        average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p),ece_10=ece(y,p),
        threshold=t,review_rate=pred.mean(),recall=tp/max(tp+fn,1),
        precision=tp/max(tp+fp,1),fpr=fp/max(fp+tn,1),tn=tn,fp=fp,fn=fn,tp=tp,
        cost_per_1000=1000*(fn_cost*fn+fp_cost*fp)/len(y))

def psi(a,b):
    # Quantile edges fitted on source training only; smooth sparse/empty bins.
    edges=np.unique(np.quantile(a,np.linspace(0,1,11)))
    inner=edges[1:-1] if len(edges)>1 else edges
    edges=np.r_[-np.inf,inner,np.inf]
    p=np.histogram(a,edges)[0]+.5; q=np.histogram(b,edges)[0]+.5
    p=p/p.sum(); q=q/q.sum()
    return float(np.sum((q-p)*np.log(q/p)))

def contributions(model,d):
    x=features(d)
    c=model.get_booster().predict(xgb.DMatrix(x),pred_contribs=True)
    raw=model.get_booster().predict(xgb.DMatrix(x),output_margin=True)
    np.testing.assert_allclose(c.sum(1),raw,atol=2e-4,rtol=2e-4)
    return pd.DataFrame(c[:,:-1],columns=x.columns,index=x.index), c[:,-1],raw

def savefig(out,name):
    plt.tight_layout(); plt.savefig(out/name,dpi=160,bbox_inches='tight'); plt.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/credit.csv'))
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--fn-cost',type=float,default=5)
    parser.add_argument('--fp-cost',type=float,default=1)
    args=parser.parse_args()
    if args.fn_cost<=0 or args.fp_cost<=0: parser.error('Costs must be positive.')
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    d=load_data(args.data); p=split_data(d,args.seed)
    s,sv,st,tt,tv,te=[p[k] for k in ['source_train','source_val','source_test','target_train','target_val','target_test']]
    split_summary=pd.DataFrame([dict(split=k,n=len(v),defaults=int(v.default.sum()),default_rate=v.default.mean(),min_limit=v.LIMIT_BAL.min(),max_limit=v.LIMIT_BAL.max()) for k,v in p.items()])
    split_summary.to_csv(out/'splits.csv',index=False)
    print(split_summary.to_string(index=False),flush=True)
    lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=args.seed)).fit(features(s),s.default)
    base=tree(args.seed).fit(features(s),s.default)
    pooled_data=pd.concat([s,tt]); pooled=tree(args.seed).fit(features(pooled_data),pooled_data.default)
    # Calibration-only adaptation: one-dimensional sigmoid on target validation logits.
    cal=LogisticRegression(C=1e6,max_iter=1000).fit(logit(np.clip(prob(base,tv),1e-6,1-1e-6)).reshape(-1,1),tv.default)
    def calibrated(d): return cal.predict_proba(logit(np.clip(prob(base,d),1e-6,1-1e-6)).reshape(-1,1))[:,1]
    # For calibrated model, use analytic cost cutoff rather than tuning on calibration labels again.
    fixed=args.fp_cost/(args.fn_cost+args.fp_cost)
    models={'Logistic_source':(lambda d:prob(lr,d),sv), 'XGB_source':(lambda d:prob(base,d),sv),
            'XGB_pooled':(lambda d:prob(pooled,d),tv), 'XGB_target_calibrated':(calibrated,None)}
    rows=[]; audit=[]; curves={}; sensitivity=[]
    for name,(predict,val) in models.items():
        threshold=fixed if val is None else tune_threshold(val.default.to_numpy(),predict(val),args.fn_cost,args.fp_cost)
        for domain,test in [('source_test',st),('target_test',te)]:
            score=predict(test); y=test.default.to_numpy(); curves[(name,domain)]=(y,score)
            for policy,t in [('fixed_cost_cutoff',fixed),('model_policy',threshold)]:
                rows.append(dict(model=name,domain=domain,policy=policy,**metrics(y,score,t,args.fn_cost,args.fp_cost)))
            if domain=='target_test':
                for ratio in [1,2,5,10,20]:
                    cost_t=1/(ratio+1)
                    m=metrics(y,score,cost_t,ratio,1)
                    sensitivity.append(dict(model=name,fn_to_fp_cost=ratio,threshold=cost_t,**{k:m[k] for k in ['cost_per_1000','recall','review_rate','precision']}))
            # Subgroup metrics at a common threshold; no demographic input to models.
            for attr,groups in [('SEX',test.SEX),('age_band',pd.cut(test.AGE,[-np.inf,30,45,np.inf],labels=['<=30','31-45','46+']))]:
                for group in groups.dropna().unique():
                    mask=np.asarray(groups==group); yy=y[mask]
                    if len(yy)>=50 and len(np.unique(yy))==2:
                        audit.append(dict(model=name,domain=domain,attribute=attr,group=str(group),**metrics(yy,score[mask],fixed,args.fn_cost,args.fp_cost)))
    result=pd.DataFrame(rows); result.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'subgroup_audit.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'cost_sensitivity.csv',index=False)
    xs,xt=features(s),features(te)
    drift=pd.DataFrame({'feature':xs.columns,'psi':[psi(xs[c],xt[c]) for c in xs]}).sort_values('psi',ascending=False)
    drift.to_csv(out/'feature_drift.csv',index=False)
    # Compare the SAME fitted model's attribution distributions across domains.
    cs,_,_=contributions(base,st); ct,bias,raw=contributions(base,te)
    imp=pd.DataFrame({'source_mean_abs':cs.abs().mean(),'target_mean_abs':ct.abs().mean()})
    imp['source_rank']=imp.source_mean_abs.rank(ascending=False); imp['target_rank']=imp.target_mean_abs.rank(ascending=False)
    imp['rank_change']=imp.target_rank-imp.source_rank
    imp.to_csv(out/'attribution_shift.csv',index_label='feature')
    rho=float(spearmanr(imp.source_mean_abs,imp.target_mean_abs).statistic)
    # Anonymized example, chosen deterministically as highest score; not a causal explanation.
    i=int(np.argmax(expit(raw))); local=ct.iloc[i].sort_values(key=abs,ascending=False)
    pd.DataFrame({'feature':local.index,'log_odds_contribution':local.values}).to_csv(out/'local_explanation.csv',index=False)
    (out/'local_summary.json').write_text(json.dumps({'base_log_odds':float(bias[i]),'raw_log_odds':float(raw[i]),'probability':float(expit(raw[i]))},indent=2))
    for kind in ['roc','pr','calibration']:
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for ax,domain in zip(axes,['source_test','target_test']):
            for name in models:
                y,score=curves[(name,domain)]
                if kind=='roc': a,b,_=roc_curve(y,score); label=f'{name} ({roc_auc_score(y,score):.3f})'
                elif kind=='pr': b,a,_=precision_recall_curve(y,score); label=f'{name} ({average_precision_score(y,score):.3f})'
                else: b,a=calibration_curve(y,score,n_bins=10,strategy='quantile'); label=name
                ax.plot(a,b,label=label,marker='o' if kind=='calibration' else None,markersize=3)
            if kind in ['roc','calibration']: ax.plot([0,1],[0,1],'--',color='gray',lw=1)
            else: ax.axhline(y.mean(),ls='--',color='gray',lw=1)
            ax.set(xlabel={'roc':'False positive rate','pr':'Recall','calibration':'Mean predicted risk'}[kind],ylabel={'roc':'True positive rate','pr':'Precision','calibration':'Observed default frequency'}[kind],title=domain.replace('_',' ').title()); ax.legend(fontsize=7)
        savefig(out,f'{kind}.png')
    imp.sort_values('source_mean_abs').tail(12)[['source_mean_abs','target_mean_abs']].plot.barh(figsize=(8,5),xlabel='Mean absolute TreeSHAP contribution (log-odds)')
    plt.title(f'Attribution shift | rank correlation = {rho:.3f}'); savefig(out,'attribution_shift.png')
    drift.head(12).sort_values('psi').plot.barh(x='feature',y='psi',legend=False,figsize=(8,5)); plt.xlabel('Population Stability Index'); plt.title('Source training vs target test feature drift'); savefig(out,'feature_drift.png')
    target_fixed=result[(result.domain=='target_test')&(result.policy=='fixed_cost_cutoff')]
    target_fixed.plot.bar(x='model',y='cost_per_1000',legend=False,figsize=(8,4),rot=15); plt.ylabel('Hypothetical cost per 1,000'); plt.title('Target population: common cost cutoff'); savefig(out,'business_cost.png')
    local.head(10).sort_values().plot.barh(figsize=(8,4.5)); plt.xlabel('TreeSHAP contribution to log-odds'); plt.title('Illustrative high-risk account (source model)'); savefig(out,'local_explanation.png')
    manifest={'dataset':str(args.data),'sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'seed':args.seed,'credit_limit_cutoff_ntd':LIMIT,'fn_cost':args.fn_cost,'fp_cost':args.fp_cost,'python':platform.python_version(),'sklearn':sklearn.__version__,'xgboost':xgb.__version__,'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'features':list(xs.columns),'attribution_rank_spearman':rho}
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    # Generate a shareable summary from observed results, not prewritten claims.
    common=result[result.policy=='fixed_cost_cutoff'].set_index(['model','domain'])
    lines=['# Experimental results', '', f'Data: {args.data.name}; seed: {args.seed}. Cost ratio: {args.fn_cost:g}:{args.fp_cost:g}.', '',
           '| Model | Source AUROC | Target AUROC | Target AP | Target Brier | Target cost / 1,000 |',
           '|---|---:|---:|---:|---:|---:|']
    for name in models:
        a,b=common.loc[(name,'source_test')],common.loc[(name,'target_test')]
        lines.append(f'| {name} | {a.auroc:.4f} | {b.auroc:.4f} | {b.average_precision:.4f} | {b.brier:.4f} | {b.cost_per_1000:.2f} |')
    a,b=common.loc[('XGB_source','source_test')],common.loc[('XGB_source','target_test')]
    c=common.loc[('XGB_pooled','target_test')]; e=common.loc[('XGB_target_calibrated','target_test')]
    lines += ['', f'- Source XGBoost AUROC change (target minus source): {b.auroc-a.auroc:+.4f}.',
              f'- Target pooled minus source-only AUROC: {c.auroc-b.auroc:+.4f}.',
              f'- Target recalibrated minus uncalibrated Brier: {e.brier-b.brier:+.4f} (negative is better).',
              f'- Same-model attribution rank correlation: {rho:.4f}.',
              '', 'These are descriptive point estimates under a constructed population shift, not causal or statistically significant findings. Costs are hypothetical.',
              'Verify the data provenance before publishing; synthetic smoke-test results must not be reported as real credit-risk results.',
              '', '![Calibration](calibration.png)', '', '![Attribution shift](attribution_shift.png)', '', '![Hypothetical cost](business_cost.png)']
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\nCommon cutoff results:\n',result[result.policy=='fixed_cost_cutoff'][['model','domain','auroc','average_precision','brier','ece_10','cost_per_1000']].round(4).to_string(index=False))
    print(f'\nSaved tables and plots in {out.resolve()}')

if __name__=='__main__': main()
