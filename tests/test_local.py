import numpy as np
import pytest
from accelmatchpy import match, ec8_target, generate_seed, diagnostics, response_spectrum

@pytest.mark.parametrize('seed',[0,1,2,10])
@pytest.mark.parametrize('baseline',['none','zero_residual'])
def test_local(seed,baseline):
    _,a=generate_seed(duration=5,seed=seed); p=np.geomspace(.2,4,25); y=ec8_target(p)
    before=a.copy()
    old=match(a,.01,p,y,iterations=4,tolerance=1e-12,baseline=baseline)
    new=match(a,.01,p,y,iterations=4,baseline=baseline,local_tolerance=.2)
    np.testing.assert_array_equal(a,before)
    np.testing.assert_allclose(response_spectrum(new.acceleration,.01,p)['sa'],new.achieved,rtol=1e-10)
    e=np.sqrt(np.mean(np.log(new.achieved/y)**2)); m=np.max(np.abs(new.achieved/y-1))
    assert new.converged == (e<=.1 and m<=.2)
    assert len(new.history)==5
    assert new.merit_history[new.best_iteration] <= max(old.history[old.best_iteration]/.1,old.max_relative_error/.2)+1e-10
    assert np.isclose(m,new.local_history[new.best_iteration])
    if baseline=='zero_residual':
        d=diagnostics(new.acceleration,.01)
        assert abs(d['final_velocity'])<1e-9 and abs(d['final_displacement'])<1e-9

@pytest.mark.parametrize('x',[0,-1,np.inf,np.nan])
def test_bad_local(x):
    with pytest.raises(ValueError):match(np.sin(np.arange(100)),.01,[.1,.5],[1,1],local_tolerance=x)

def test_zero_budget():
    _,a=generate_seed(duration=5); p=np.geomspace(.2,4,25); y=ec8_target(p)
    r=match(a,.01,p,y,iterations=0,local_tolerance=.2)
    assert len(r.history)==1 and r.best_iteration==0
