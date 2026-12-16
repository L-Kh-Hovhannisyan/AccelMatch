import sys
if len(sys.argv) != 2:
 raise SystemExit('Usage: python reanalysis.py /path/to/canterbury/archives')
from base_run import *
import multiprocessing as mp
D=Path(sys.argv[1]).resolve(); O=Path(__file__).resolve().parent

def feasible(q):
 l=np.log(q); mu=l.mean(); sd=l.std(); rad=np.sqrt(max(0,.1**2-sd**2)); lo=max(np.log(.8/q.min()),-mu-rad); hi=min(np.log(1.2/q.max()),-mu+rad);return bool(sd<=.1 and lo<=hi)

def task2(m):
 with zipfile.ZipFile(D/(m['event']+'_NearFaultGmsWebsite.zip')) as z:raw=z.read(m['source'])
 assert hashlib.sha256(raw).hexdigest()==m['sha256']; _,a,dt=read_at2(io.BytesIO(raw)); tail=c._tail_length(dt,R,True)
 cr,wr=c._coefficients(R,dt/4,Z); idx=np.r_[np.arange(0,477,8),476]; cs,ws=cr[idx],wr[idx]; old=c._spectrum; rd=diagnostics(a,dt); out=[]
 for typ in (1,2):
  y=ec8_target(Q,'A',typ,3,Z); yr=ec8_target(R,'A',typ,3,Z); candidates=[]
  def capture(v,h,coef,w,z,k):
   candidates.append(v.copy());return fast(v,h,coef,w,z,k)
  c._spectrum=capture; local=match(a,dt,Q,y,iterations=31,tolerance=.1,local_tolerance=.2,baseline='zero_residual');c._spectrum=fast
  assert len(candidates)==33
  n_full=0;n_feasible=0;n_screen=0
  # An exact finite-trajectory existence test (up to floating point):
  # screen necessary local criterion on a subset, then test full intersection.
  for v in reversed(candidates[1:]):
   n_screen+=1; vv,h,k=c._peak_grid(v,dt,tail,4); q=fast(vv,h,cs,ws,Z,k)['sa']/yr[idx]
   if q.max()/q.min()>1.5+1e-12:continue
   n_full+=1; q=fast(vv,h,cr,wr,Z,k)['sa']/yr
   if feasible(q):n_feasible=1;break
  for mode in ('Local239_31','Adaptive','Adaptive_PGD2','Full_grid','Full_grid_PGD2'):
   if mode=='Local239_31':v=local.acceleration; calls=len(candidates)
   else:
    kw={'initial_grid_size':239} if mode.startswith('Full_grid') else {}; r=match_adaptive(a,dt,Q,y,evaluation_budget=32,max_pgd_ratio=2 if mode.endswith('PGD2') else None,**kw);v=r.acceleration;calls=r.evaluations
   vv,h,k=c._peak_grid(v,dt,tail,4); sr=fast(vv,h,cr,wr,Z,k)['sa']; E=float(np.sqrt(np.mean(np.log(sr/yr)**2))); L=float(max(abs(sr/yr-1)));d=diagnostics(v,dt);ratio=(d['PGD']/d['PGA'])/(rd['PGD']/rd['PGA']); passed=E<=.1 and L<=.2
   out.append(dict(event=m['event'],station=m['station'],source=m['source'],component=m['component'],type=typ,method=mode,refined_E=E,refined_L=L,PGD_ratio=ratio,refined_pass=passed,refined_joint=passed and ratio<=2,two_sided=passed and .5<=ratio<=2,calls=calls,scalar_feasible=n_feasible>0,local_candidates=32,screened_candidates=n_screen,full_screen=n_full))
 c._spectrum=old;return out
if __name__=='__main__':
 S=pd.read_csv(O/'selection.csv'); kernel(np.ones(5),.01,np.zeros((1,2,4)),np.ones(1),.05); rows=[]
 with cf.ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:
  for future in cf.as_completed([pool.submit(task2,m) for m in S.to_dict('records')]):
   rows.extend(future.result());pd.DataFrame(rows).sort_values(['event','station','component','type','method']).to_csv(O/'reanalysis_rerun.csv',index=False);print(len(rows),flush=True)
