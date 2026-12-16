import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.signal import lsim, StateSpace
from accelmatchpy import diagnostics, response_spectrum, match, ec8_target, generate_seed

@pytest.mark.parametrize('a,dt', [([-1,1],1),([1,-1],1),([1,1],2),([0,0],1),([0,2,-4,1,0],.17),([1,0,-1,0,1],.04)])
def test_metrics_against_polynomial_reference(a,dt):
    # Independent interval-polynomial reference; numerical quadrature for energy and CAV.
    from numpy.polynomial import Polynomial
    a=np.array(a,dtype=float); v=0.; d=0.; pgv=0.; pgd=0.; energy=[]; cav=0.; polys=[]
    for x,y in zip(a[:-1],a[1:]):
        ap=Polynomial([x,(y-x)/dt]); vp=ap.integ()+v; dp=vp.integ()+d
        for poly,deriv in ((vp,ap),(dp,vp)):
            roots=[float(z.real) for z in deriv.roots() if abs(z.imag)<1e-10 and 0<z.real<dt]
            peak=max(abs(poly(t)) for t in [0,dt,*roots])
            if poly is vp: pgv=max(pgv,peak)
            else: pgd=max(pgd,peak)
        zeros=[float(z.real) for z in ap.roots() if abs(z.imag)<1e-10 and 0<z.real<dt]
        cav+=quad(lambda t:abs(ap(t)),0,dt,points=zeros)[0]
        energy.append(quad(lambda t:ap(t)**2,0,dt)[0]); polys.append(ap)
        v=vp(dt); d=dp(dt)
    cum=np.r_[0,np.cumsum(energy)]
    def q(f):
        goal=f*cum[-1]; i=np.searchsorted(cum,goal,side='right')-1
        return i*dt+brentq(lambda t:cum[i]+quad(lambda s:polys[i](s)**2,0,t)[0]-goal,0,dt,xtol=1e-14)
    r=diagnostics(a,dt)
    want=[max(abs(a)),pgv,pgd,cum[-1]*np.pi/(2*9.80665),cav,q(.95)-q(.05) if cum[-1]>0 else 0,v,d]
    np.testing.assert_allclose(list(r.values()),want,rtol=1e-11,atol=1e-12)

@pytest.mark.parametrize('seed',range(10))
def test_metrics_dense(seed):
    rng=np.random.default_rng(seed); a=rng.normal(size=15); dt=.02
    x=np.interp(np.arange(14*1000+1)/1000,np.arange(15),a)
    r=diagnostics(a,dt); s=diagnostics(x,dt/1000)
    np.testing.assert_allclose(list(r.values()),list(s.values()),rtol=1e-8,atol=1e-11)

@pytest.mark.parametrize('damping',[0,.05,.2,.7])
@pytest.mark.parametrize('ringdown',[False,True])
def test_refined_spectrum_against_lsim(damping,ringdown):
    a=np.random.default_rng(3).normal(size=31); dt=.02; p=np.array([.1,.23,1.])
    r=response_spectrum(a,dt,p,damping,ringdown,peak_substeps=8)
    aa=np.r_[a,np.zeros(int(np.ceil(2*p.max()/dt)))] if ringdown else a
    x=np.interp(np.arange((len(aa)-1)*8+1)/8,np.arange(len(aa)),aa); t=np.arange(len(x))*dt/8
    old=response_spectrum(a,dt,p,damping,ringdown)
    for j,T in enumerate(p):
        w=2*np.pi/T; _,out,state=lsim(StateSpace([[0,1],[-w*w,-2*damping*w]],[[0],[-1]],[[-w*w,-2*damping*w]],[[0]]),x,t)
        np.testing.assert_allclose([r['sd'][j],r['sv'][j],r['sa'][j],r['psa'][j]], [max(abs(state[:,0])),max(abs(state[:,1])),max(abs(out)),w*w*max(abs(state[:,0]))],rtol=1e-10,atol=1e-12)
    for key in old: assert np.all(r[key]>=old[key]-1e-12)
    if damping==0: np.testing.assert_allclose(r['sa'],r['psa'],rtol=1e-13)

@pytest.mark.parametrize('kind',['sa','psa'])
@pytest.mark.parametrize('steps',[1,4])
@pytest.mark.parametrize('baseline',['none','zero_residual'])
def test_match_refined(kind,steps,baseline):
    _,a=generate_seed(duration=2); p=np.geomspace(.2,2,15); y=ec8_target(p)
    r=match(a,.01,p,y,iterations=3,baseline=baseline,local_tolerance=.2,spectrum_kind=kind,peak_substeps=steps)
    np.testing.assert_allclose(r.achieved,response_spectrum(r.acceleration,.01,p,peak_substeps=steps)[kind],rtol=1e-10)
    assert r.spectrum_kind==kind and r.peak_substeps==steps
    assert r.converged == (np.sqrt(np.mean(np.log(r.achieved/y)**2))<=.1 and r.max_relative_error<=.2)
    if baseline=='zero_residual': assert abs(diagnostics(r.acceleration,.01)['final_displacement'])<1e-10

@pytest.mark.parametrize('steps',[0,65,1.5,True,None])
def test_invalid_refinement(steps):
    with pytest.raises(ValueError): response_spectrum([1,2],.01,[1],peak_substeps=steps)

def test_invalid_inputs():
    with pytest.raises(ValueError): diagnostics([1],.01)
    with pytest.raises(ValueError): response_spectrum([1,2],1e-9,[4])
    with pytest.raises(ValueError): match([1,2,3,4],.01,[.1,1],[1,2],spectrum_kind='unknown')
