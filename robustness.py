"""Exploratory robustness checks on the original benchmark split.

Run after run.py. This is a follow-up analysis of an already inspected test set,
not independent confirmatory validation. No test data used for fitting.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from run import load_data, split_data, features, tree, metrics, SEED

def score(y, p, threshold, fn_cost, fp_cost):
    error = (p-y)**2
    cost = fn_cost*((p<threshold)&(y==1)) + fp_cost*((p>=threshold)&(y==0))
    return np.array([roc_auc_score(y,p),average_precision_score(y,p),error.mean(),1000*cost.mean()])

def paired_intervals(y, base, alternative, *, n_boot=500, seed=42, fn_cost=5., fp_cost=1.):
    """Class-stratified paired bootstrap of fixed-model test performance deltas."""
    y=np.asarray(y); base=np.asarray(base); alternative=np.asarray(alternative)
    if not (len(y)==len(base)==len(alternative)) or n_boot<2:
        raise ValueError("Expected aligned predictions and at least two replicates.")
    t=fp_cost/(fn_cost+fp_cost)
    rng=np.random.default_rng(seed)
    neg=np.flatnonzero(y==0); pos=np.flatnonzero(y==1)
    if min(len(neg),len(pos))==0:
        raise ValueError("Both classes required.")
    point=score(y,alternative,t,fn_cost,fp_cost)-score(y,base,t,fn_cost,fp_cost)
    draws=[]
    for _ in range(n_boot):
        i=np.r_[rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)]
        draws.append(score(y[i],alternative[i],t,fn_cost,fp_cost)-score(y[i],base[i],t,fn_cost,fp_cost))
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return pd.DataFrame(dict(metric=['auroc','average_precision','brier','cost_per_1000'],
                             delta=point,ci_lower=lo,ci_upper=hi))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/credit.csv'))
    parser.add_argument('--out',type=Path,default=Path('robustness_results'))
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--bootstrap',type=int,default=500)
    args=parser.parse_args()
    if args.bootstrap<2: parser.error('--bootstrap must be >= 2')
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    d=load_data(args.data); parts=split_data(d,args.seed)
    s,sv,tt,te=(parts[k] for k in ['source_train','source_val','target_train','target_test'])
    y=te.default.to_numpy()
    # Identical 1,360 target-label budget for every target-informed method on UCI.
    # Additional source-only labels control for the effect of training-set size.
    extra=sv.sample(n=len(tt),random_state=args.seed)
    all_cols=features(s).columns.tolist()
    excluded={'LIMIT_BAL','mean_utilization','recent_utilization','mean_payment_to_limit'}
    cols_no_limit=[c for c in all_cols if c not in excluded]
    rows=[]; intervals=[]
    for setting,cols in [('all_features',all_cols),('no_explicit_limit_or_ratios',cols_no_limit)]:
        def fit(frame):
            return tree(args.seed).fit(features(frame)[cols],frame.default)
        def predict(model,frame):
            return model.predict_proba(features(frame)[cols])[:,1]
        base=fit(s)
        pooled=fit(pd.concat([s,tt]))
        target_only=fit(tt)
        extra_source=fit(pd.concat([s,extra]))
        cal=LogisticRegression(max_iter=2000).fit(
            logit(np.clip(predict(base,tt),1e-6,1-1e-6)).reshape(-1,1),tt.default)
        base_p=predict(base,te)
        calibrated=cal.predict_proba(logit(np.clip(base_p,1e-6,1-1e-6)).reshape(-1,1))[:,1]
        preds={'source':base_p,'source_plus_extra_source':predict(extra_source,te),
               'pooled':predict(pooled,te),'target_only':predict(target_only,te),
               'source_calibrated_on_same_target':calibrated}
        for name,p in preds.items():
            rows.append(dict(setting=setting,model=name,**metrics(y,p,1/6)))
        for reference,comparison in [('source','pooled'),('source_plus_extra_source','pooled'),
                                     ('source','source_calibrated_on_same_target'),('target_only','pooled')]:
            ci=paired_intervals(y,preds[reference],preds[comparison],n_boot=args.bootstrap,seed=args.seed)
            ci.insert(0,'comparison',f'{comparison} minus {reference}')
            ci.insert(0,'setting',setting); intervals.append(ci)
    pd.DataFrame(rows).to_csv(out/'matched_budget_metrics.csv',index=False)
    pd.concat(intervals,ignore_index=True).to_csv(out/'paired_bootstrap_intervals.csv',index=False)
    # Unconditional policies are decision baselines, not predictive model metrics.
    policies=[]
    for ratio in [1,2,5,10,20]:
        policies += [dict(fn_to_fp_cost=ratio,policy='review_none',cost_per_1000=1000*ratio*y.mean()),
                     dict(fn_to_fp_cost=ratio,policy='review_all',cost_per_1000=1000*(1-y.mean()))]
    pd.DataFrame(policies).to_csv(out/'naive_policy_baselines.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(seed=args.seed,bootstrap_replicates=args.bootstrap,
        target_training_n=len(tt),source_extra_n=len(extra),target_test_n=len(te),
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        fixed_cutoff=1/6,excluded_features=sorted(excluded),
        note='Exploratory reuse of benchmark test set. Intervals conditional on fitted models and observed class counts.'),indent=2))
    print(pd.DataFrame(rows)[['setting','model','auroc','average_precision','brier','cost_per_1000']].round(4).to_string(index=False))
    print(f'Saved exploratory robustness checks in {out.resolve()}')

if __name__=='__main__':
    main()
