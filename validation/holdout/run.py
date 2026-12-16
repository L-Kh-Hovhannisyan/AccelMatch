"""Rerun the frozen held-out record benchmark using the supplied manifest."""
from pathlib import Path
import sys,io,zipfile,hashlib,json,concurrent.futures as cf,time
import numpy as np,pandas as pd
from numba import njit
from accelmatchpy import match,match_adaptive,diagnostics,ec8_target,read_at2
import accelmatchpy.core as c
D=Path(sys.argv[1]).resolve(); O=Path(__file__).resolve().parent
P=np.geomspace(.2,4,60); Q=np.geomspace(.2,4,239); Z=.05
@njit(cache=True)
def kernel(a,dt,coef,w,z):
 out=np.zeros((3,len(w)))
 for k in range(len(w)):
  q=coef[k];x=0.;v=0.
  for j in range(len(a)-1):
   slope=(a[j+1]-a[j])/dt
   xx=q[0,0]*x+q[0,1]*v+q[0,2]*a[j]+q[0,3]*slope
   vv=q[1,0]*x+q[1,1]*v+q[1,2]*a[j]+q[1,3]*slope
   x=xx;v=vv;out[0,k]=max(out[0,k],abs(x));out[1,k]=max(out[1,k],abs(v));out[2,k]=max(out[2,k],abs(-w[k]*w[k]*x-2*z*w[k]*v))
 return out
def fast(a,dt,coef,w,z,tail):
 if tail:a=np.r_[a,np.zeros(tail)]
 sd,sv,sa=kernel(a,dt,coef,w,z);return dict(sd=sd,sv=sv,sa=sa,psa=w*w*sd)
R=np.geomspace(.2,4,477); orig=c._spectrum

def task(m):
 with zipfile.ZipFile(D/(m['event']+'_NearFaultGmsWebsite.zip')) as z:raw=z.read(m['source'])
 assert hashlib.sha256(raw).hexdigest()==m['sha256']
 _,a,dt=read_at2(io.BytesIO(raw)); assert len(a)==m['n'] and abs(dt-m['dt'])<1e-12
 coef,w=c._coefficients(Q,dt,Z);tail=c._tail_length(dt,Q,True)
 co,wo=c._coefficients(Q[::34],dt,Z)
 ref=orig(a,dt,co,wo,Z,tail);got=fast(a,dt,co,wo,Z,tail)
 for k in ref:np.testing.assert_allclose(got[k],ref[k],rtol=1e-10,atol=1e-12)
 c._spectrum=fast; raw_d=diagnostics(a,dt); out=[]
 for typ in [1,2]:
  y=ec8_target(Q,'A',typ,3,Z);yr=ec8_target(R,'A',typ,3,Z)
  for mode in ['Local239_31','Adaptive','Adaptive_PGD2']:
   t=time.monotonic()
   if mode=='Local239_31':
    r=match(a,dt,Q,y,iterations=31,tolerance=.1,local_tolerance=.2,baseline='zero_residual');v=r.acceleration;ev=len(r.history)
   else:
    r=match_adaptive(a,dt,Q,y,evaluation_budget=32,max_pgd_ratio=2 if mode=='Adaptive_PGD2' else None);v=r.acceleration;ev=r.evaluations
   s=fast(v,dt,coef,w,Z,tail)['sa'];e=float(np.sqrt(np.mean(np.log(s/y)**2)));l=float(max(abs(s/y-1)))
   tr=c._tail_length(dt,R,True);vv,h,k=c._peak_grid(v,dt,tr,4);cr,wr=c._coefficients(R,h,Z);sr=fast(vv,h,cr,wr,Z,k)['sa'];er=float(np.sqrt(np.mean(np.log(sr/yr)**2)));lr=float(max(abs(sr/yr-1)))
   d=diagnostics(v,dt);ratio=(d['PGD']/d['PGA'])/(raw_d['PGD']/raw_d['PGA'])
   out.append(dict(event=m['event'],station=m['station'],source=m['source'],component=m['component'],type=typ,method=mode,E=e,L=l,refined_E=er,refined_L=lr,PGD_ratio=ratio,pass_spectral=e<=.1 and l<=.2,refined_pass=er<=.1 and lr<=.2,refined_joint=er<=.1 and lr<=.2 and ratio<=2,evals=ev,final_velocity=d['final_velocity'],final_displacement=d['final_displacement'],seconds=time.monotonic()-t))
 c._spectrum=orig
 return out
if __name__=='__main__':
 S=pd.read_csv(O/'selection.csv'); assert len(S)==32
 whl=O.parents[1]/'dist/accelmatchpy-0.1.0.dev4-py3-none-any.whl'
 assert hashlib.sha256(whl.read_bytes()).hexdigest()=="7dc058f0fc6cc87001746fa90177d5b07a59ced14dc4ebeae95bcd0143a0c627"
 import accelmatchpy
 with zipfile.ZipFile(whl) as z:
  for n in z.namelist():
   if n.startswith('accelmatchpy/') and n.endswith('.py'):assert (Path(accelmatchpy.__file__).parent/Path(n).name).read_bytes()==z.read(n)
 kernel(np.ones(5),.01,np.zeros((1,2,4)),np.ones(1),.05)
 rows=pd.read_csv(O/'rerun_results.csv').to_dict('records') if (O/'rerun_results.csv').exists() else []
 done={r['source'] for r in rows}
 S=S[~S.source.isin(done)]
 with cf.ProcessPoolExecutor(max_workers=4,mp_context=__import__('multiprocessing').get_context('fork')) as pool:
  fs=[pool.submit(task,m) for m in S.to_dict('records')]
  for fut in cf.as_completed(fs):
   rows.extend(fut.result());pd.DataFrame(rows).sort_values(['event','station','component','type','method']).to_csv(O/'rerun_results.csv',index=False);print(len(rows),flush=True)
