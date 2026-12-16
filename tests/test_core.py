import numpy as np
import pytest
from scipy.signal import lsim, StateSpace
from accelmatchpy import *

@pytest.mark.parametrize('dt,damping',[(.01,.05),(.025,.2),(.005,0.)])
def test_solver(dt,damping):
    t=np.arange(0,3+dt/2,dt); a=np.sin(2*np.pi*2.3*t)+.3*np.cos(2*np.pi*.7*t); p=np.array([.15,.4,1.,3.])
    r=response_spectrum(a,dt,p,damping,False)
    for j,T in enumerate(p):
        w=2*np.pi/T
        sys=StateSpace([[0,1],[-w*w,-2*damping*w]],[[0],[-1]],[[-w*w,-2*damping*w]],[[0]])
        _,out,x=lsim(sys,a,t)
        np.testing.assert_allclose([r['sd'][j],r['sv'][j],r['sa'][j]], [abs(x[:,0]).max(),abs(x[:,1]).max(),abs(out).max()],rtol=1e-9)

@pytest.mark.parametrize('n',[1000,1001])
def test_matching(n):
    a=np.random.default_rng(2).normal(size=n); old=a.copy(); p=np.geomspace(.1,4,30); target=ec8_target(p)
    r=match(a,.01,p,target,iterations=5)
    np.testing.assert_array_equal(a,old)
    np.testing.assert_allclose(response_spectrum(r.acceleration,.01,p)['sa'],r.achieved,rtol=1e-12)
    assert r.history[r.best_iteration]<=r.history[0]
    assert len(r.acceleration)==n

@pytest.mark.parametrize('soil',list('ABCDE'))
@pytest.mark.parametrize('typ',[1,2])
def test_targets(soil,typ):
    p=np.linspace(0,4,201); s=ec8_target(p,soil,typ,2.)
    assert np.all(s>0) and s.max()>=s[0]

@pytest.mark.parametrize('envelope',['sine','triangle','trapezoid','stationary','gamma'])
def test_seed(envelope):
    _,a=generate_seed(seed=42,envelope=envelope); _,b=generate_seed(seed=42,envelope=envelope)
    np.testing.assert_array_equal(a,b)
    assert np.all(np.isfinite(a))

def test_bad():
    with pytest.raises(ValueError): match(np.zeros(100),.01,[.1,1],[1,1])
    with pytest.raises(ValueError): ec8_target([0,1],soil='F')
    with pytest.raises(ValueError): response_spectrum([1,2],.01,[0])
    assert diagnostics(np.zeros(100),.01)['Arias']==0
