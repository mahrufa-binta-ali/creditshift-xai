import numpy as np
from robustness import paired_intervals

def test_identical_predictions_have_zero_difference():
    y=np.array([0,0,1,1])
    p=np.array([.1,.4,.7,.8])
    result=paired_intervals(y,p,p,n_boot=10)
    assert np.allclose(result[['delta','ci_lower','ci_upper']],0)

def test_paired_intervals_reproducible():
    y=np.array([0,0,1,1])
    a=np.array([.2,.8,.3,.9])
    b=np.array([.1,.2,.7,.9])
    x=paired_intervals(y,a,b,n_boot=20,seed=7)
    z=paired_intervals(y,a,b,n_boot=20,seed=7)
    assert x.equals(z)
    assert x.loc[x.metric=='auroc','delta'].iloc[0]>0
