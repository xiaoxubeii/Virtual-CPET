"""Verify saved seed aggregates and the current gas-MAE core table; no model execution."""
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path
SEEDS=[20260909,20260910,20260911]
METRICS=['normalized.gas_mae','physical.VO2.mae','clinical.VO2peak.mae','distribution.mmd_squared_biased']
GROUPS=[('A0','Complete'),('A1','Euclidean cost'),('A2','Query-only'),('A3','Uniform replay'),('A4','No anchor')]
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verify(root):
 manifest=json.loads((root/'MANIFEST.json').read_text())
 for name,h in manifest['files'].items():
  p=(root/name).resolve();assert p.is_relative_to(root.resolve())
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h,name
 raw=read(root/'data/raw_metrics.csv');index={}
 assert all('cyclegan' not in str(r).lower() for r in raw)
 for r in raw:
  key=tuple(r[k] for k in ['group','architecture','selection_rule','route','metric'])+(int(r['seed']) if r['seed'] else None,)
  assert key not in index;index[key]=r
 summary=read(root/'data/summary.csv');summaries={}
 for r in summary:
  key=tuple(r[k] for k in ['group','architecture','selection_rule','route','metric'])
  vals=json.loads(r['values']);assert json.loads(r['seed_order'])==SEEDS
  expected=[float(index[key+(s,)]['value']) if index[key+(s,)]['value'] else None for s in SEEDS]
  assert vals==expected,key
  finite=[x for x in vals if x is not None];assert int(r['available_seeds'])==len(finite)
  if finite:
   assert math.isclose(float(r['mean']),statistics.mean(finite),rel_tol=1e-12,abs_tol=1e-12)
   assert math.isclose(float(r['sd']),statistics.stdev(finite),rel_tol=1e-12,abs_tol=1e-12)
  else:assert not r['mean'] and not r['sd']
  summaries[key]=r
 rebuilt=[]
 for arch in ['direct','ode']:
  for group,label in GROUPS:
   cells=[]
   for metric,n in zip(METRICS,[4,1,1,4]):
    r=summaries[group,arch,'primary','liuyuan_source_complete/forward',metric]
    cells.append(f"${float(r['mean']):.{n}f}\\pm{float(r['sd']):.{n}f}$")
   rebuilt.append(' & '.join([arch.upper(),label,*cells])+r'\\')
 table=(root/'tables/core_components.tex').read_text()
 assert [line for line in table.splitlines() if line.startswith(('DIRECT &','ODE &'))]==rebuilt
 for metric in ['normalized.gas_mae','distribution.mmd_squared_biased']:
  complete=summaries['A0','ode','reference_only','liuyuan_source_complete/forward',metric]
  uniform=summaries['A3','ode','reference_only','liuyuan_source_complete/forward',metric]
  assert float(uniform['mean'])<float(complete['mean'])
 base=json.loads((root/'data/anchor_only.json').read_text())
 assert base['records']==2380 and base['mmd_records']==2380 and base['deterministic']
 assert base['source_anchor_mae']==0 and base['optimization_seeds'] is None
 original=index['anchor_only','anchor_only','not_applicable','liuyuan_source_complete/forward','distribution.mmd_squared_biased',None]
 assert abs(base['mmd_squared_biased']-float(original['value']))<1e-7
 plans=read(root/'data/uot_refreshes.csv')
 assert len(plans)==289 and all(int(r['iterations'])<200 for r in plans)
 assert all(int(r['accepted_rows'])<=int(r['source_rows'])==7153 for r in plans)
 print(json.dumps({'status':'verified_aggregate_release','raw_rows':len(raw),'summary_rows':len(summary),'main_fit_rows':10,'main_metrics':METRICS,'uot_refreshes':len(plans),'scope':'Saved aggregate arithmetic and bindings; no training or inference.'}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);verify(p.parse_args().root)
