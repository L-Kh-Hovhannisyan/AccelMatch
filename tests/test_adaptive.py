import numpy as np
import pytest
from accelmatchpy import match_adaptive, response_spectrum, diagnostics
from accelmatchpy.adaptive import _optimal_scale

@pytest.mark.parametrize('q', [[.5,2,1.3],[.8,1.2,1],[.01,50,.5],[1,1,1],[3,3,3]])
def test_scalar_minimax(q):
    q=np.array(q); scale=_optimal_scale(q,np.ones_like(q),.1,.2)
    def merit(x):
        r=x*q
        return max(np.sqrt(np.mean(np.log(r)**2))/.1,max(abs(r-1))/.2)
    x=np.exp(np.linspace(np.log(scale)-3,np.log(scale)+3,3001))
    assert merit(scale)<=min(map(merit,x))+1e-10

@pytest.mark.parametrize('kind',['sa','psa'])
@pytest.mark.parametrize('window',[None,1.])
def test_adaptive_consistency(kind,window):
    dt=.02;t=np.arange(401)*dt;a=np.sin(2*np.pi*1.2*t)*np.sin(np.pi*t/t[-1])**2;orig=a.copy();p=np.geomspace(.3,3,17);y=np.ones_like(p)*2
    r=match_adaptive(a,dt,p,y,evaluation_budget=7,initial_grid_size=6,spectrum_kind=kind,max_pgd_ratio=2,baseline_window_seconds=window)
    np.testing.assert_array_equal(a,orig)
    np.testing.assert_allclose(response_spectrum(r.acceleration,dt,p)[kind],r.achieved,rtol=1e-11,atol=1e-12)
    d=diagnostics(r.acceleration,dt);raw=diagnostics(a,dt)
    assert abs(d['final_velocity'])<1e-10 and abs(d['final_displacement'])<1e-10
    assert r.pgd_ratio==pytest.approx(d['PGD']/d['PGA']/(raw['PGD']/raw['PGA']))
    assert r.evaluations==len(r.history)<=7
    assert r.converged==(r.log_rmse<=.1 and r.max_relative_error<=.2 and r.pgd_ratio<=2)
    rank=lambda h:(not h['physical_constraint_met'],h['score'])
    assert min(map(rank,r.history))==pytest.approx((not r.physical_constraint_met,max(r.log_rmse/.1,r.max_relative_error/.2,r.pgd_ratio/2)))

@pytest.mark.parametrize('kwargs',[{'evaluation_budget':0},{'evaluation_budget':True},{'initial_grid_size':1},{'max_pgd_ratio':0},{'baseline_window_seconds':.001},{'spectrum_kind':'bad'}])
def test_invalid(kwargs):
    t=np.arange(201)*.01
    with pytest.raises(ValueError):match_adaptive(np.sin(t),.01,[.2,.3],[1.,2.],**kwargs)

def test_one_evaluation_and_failed_constraint():
    t=np.arange(201)*.01
    r=match_adaptive(np.sin(t),.01,[.2,.3],[1.,2.],evaluation_budget=1,max_pgd_ratio=1e-15)
    assert r.evaluations==1 and not r.physical_constraint_met and not r.converged
