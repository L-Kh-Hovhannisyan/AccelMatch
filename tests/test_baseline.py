import numpy as np
import pytest
from accelmatchpy import correct_baseline, diagnostics, match, ec8_target, response_spectrum


def independent_residual(a,dt):
    # Exact two-point Gauss quadrature of a(t) and (duration-t)*a(t).
    x=np.array([.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)])
    t=(np.arange(len(a)-1)[:,None]+x)*dt
    vals=a[:-1,None]*(1-x)+a[1:,None]*x
    return np.array([dt/2*vals.sum(),dt/2*((dt*(len(a)-1)-t)*vals).sum()])

@pytest.mark.parametrize('n',[4,5,101,1000,8192])
@pytest.mark.parametrize('dt',[.001,.01,.5])
def test_projection(n,dt):
    a=np.random.default_rng(n).normal(size=n)+.4+np.linspace(0,1,n)
    original=a.copy(); b=correct_baseline(a,dt)
    np.testing.assert_array_equal(a,original)
    np.testing.assert_array_equal(b[[0,-1]],a[[0,-1]])
    duration=(n-1)*dt; scale=max(1,np.max(abs(a)))
    np.testing.assert_allclose(independent_residual(b,dt)/[duration*scale,duration**2*scale],0,atol=2e-13)
    np.testing.assert_allclose(correct_baseline(b,dt),b,atol=2e-12*scale,rtol=0)
    d=diagnostics(b,dt)
    np.testing.assert_allclose(np.array([d['final_velocity'],d['final_displacement']])/[duration*scale,duration**2*scale],0,atol=2e-13)

@pytest.mark.parametrize('n',[1000,1001])
@pytest.mark.parametrize('iterations',[0,4])
def test_constrained_match(n,iterations):
    a=np.random.default_rng(21).normal(size=n)+.2; old=a.copy(); p=np.geomspace(.1,4,25)
    r=match(a,.01,p,ec8_target(p),iterations=iterations,baseline='zero_residual',tolerance=.00001)
    np.testing.assert_array_equal(a,old)
    np.testing.assert_allclose(independent_residual(r.acceleration,.01),0,atol=1e-9)
    np.testing.assert_allclose(response_spectrum(r.acceleration,.01,p)['sa'],r.achieved,rtol=1e-12)
    assert r.baseline=='zero_residual'
    assert r.history[r.best_iteration]==min(r.history)
    assert r.converged==(r.history[r.best_iteration]<=r.tolerance)

@pytest.mark.parametrize('a,dt', [([1,2,3],.01),([1,2,3,4],0),([1,2,np.nan,4],.01),([[1,2],[3,4]],.01)])
def test_bad_projection(a,dt):
    with pytest.raises(ValueError): correct_baseline(a,dt)

def test_exact_displacement():
    r=diagnostics([-1,1],1)
    assert r['final_velocity']==0
    assert r['final_displacement']==pytest.approx(-1/6)
    assert r['PGD']==pytest.approx(1/6)

def test_default_unchanged():
    a=np.random.default_rng(42).normal(size=200); p=np.geomspace(.1,2,10); y=ec8_target(p)
    r=match(a,.01,p,y,iterations=2); s=match(a,.01,p,y,iterations=2,baseline='none')
    np.testing.assert_array_equal(r.acceleration,s.acceleration)
    np.testing.assert_array_equal(r.history,s.history)
    with pytest.raises(ValueError): match(a,.01,p,y,baseline='other')

def test_degenerate_constraint():
    a=np.sin(np.pi*np.linspace(0,1,100))**2; a[[0,-1]]=0
    with pytest.raises(ValueError,match='vanishes'): match(a,.01,[.1,1],[1,2],baseline='zero_residual')
