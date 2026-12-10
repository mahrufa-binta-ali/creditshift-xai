import numpy as np
import pandas as pd
from run import features, split_data, metrics, tune_threshold, psi, NAMES, contributions, tree

def fixture(n=1000):
    rng=np.random.default_rng(10)
    d=pd.DataFrame(rng.integers(0,10,(n,len(NAMES))),columns=NAMES)
    d['LIMIT_BAL']=np.where(np.arange(n)%2,100000,250000)
    d['default']=rng.integers(0,2,n)
    return d

def test_no_leakage():
    d=fixture(); p=split_data(d); x=features(d)
    assert not {'ID','default','SEX','AGE','EDUCATION','MARRIAGE'}.intersection(x.columns)
    assert len(set.union(*(set(v.index) for v in p.values())))==len(d)
    assert p['source_train'].LIMIT_BAL.max()<=150000
    assert p['target_test'].LIMIT_BAL.min()>150000
    assert sum(map(len,p.values()))==len(d)

def test_metrics():
    y=np.array([0,0,1,1]); p=np.array([.1,.8,.2,.9])
    m=metrics(y,p,.5)
    assert m['fp']==m['fn']==1 and m['cost_per_1000']==1500
    assert 0<=tune_threshold(y,p)<=1
    assert abs(psi(p,p))<1e-10

def test_shap_additivity():
    d=fixture(); model=tree(42).fit(features(d),d.default)
    c,b,r=contributions(model,d.iloc[:10]); np.testing.assert_allclose(c.sum(axis=1)+b,r,atol=2e-4)
