#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_stage41_isotropic_gain_audit import operator,read_csv

def write(path,rows):
 with open(path,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--response-csvs',nargs='+',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 g=defaultdict(list)
 for path in a.response_csvs:
  for r in read_csv(path):g[(r['transport_direction'],r['candidate_cell_id'],r['layer'],r['item_id'])].append(r)
 dirs=('base_basis_to_instruct','instruct_basis_to_base'); keys=sorted(set(k[1:] for k in g if k[0]==dirs[0])&set(k[1:] for k in g if k[0]==dirs[1]));I=np.eye(3);P=I[:,[1,2,0]];rows=[]
 for key in keys:
  A=operator(g[(dirs[0],)+key]);B=operator(g[(dirs[1],)+key]);first=g[(dirs[0],)+key][0];gamma=float(first['frozen_gamma']);pred=gamma*np.trace(B)/3*I
  err=lambda x:float(np.linalg.norm(A-x)/np.linalg.norm(A))
  rows.append({'external_family':first['external_family'],'candidate_cell_id':key[0],'layer':key[1],'item_id':key[2],'frozen_gamma':gamma,'isotropic_gain_error':err(pred),'unscaled_base_error':err(B),'cyclic_wrong_axis_error':err(gamma*B@P),'scaled_base_error':err(gamma*B)})
 summaries=[]
 for family in sorted(set(r['external_family'] for r in rows)):
  z=[r for r in rows if r['external_family']==family];primary=np.array([r['isotropic_gain_error'] for r in z]);un=np.array([r['unscaled_base_error'] for r in z]);wrong=np.array([r['cyclic_wrong_axis_error'] for r in z]);gate=int(len(z)==60 and np.median(primary)<=.15 and np.mean(un-primary)>0 and np.mean(wrong-primary)>0)
  summaries.append({'external_family':family,'n_groups':len(z),'median_isotropic_gain_error':float(np.median(primary)),'mean_isotropic_gain_error':float(np.mean(primary)),'mean_unscaled_improvement':float(np.mean(un-primary)),'mean_wrong_axis_improvement':float(np.mean(wrong-primary)),'external_family_gate':gate})
 decision={'decision':'stage43_external_family_frozen_gain_validated' if len(rows)==120 and all(r['external_family_gate'] for r in summaries) else 'stage43_external_family_frozen_gain_not_promoted','n_paired_groups':len(rows),'n_family_gates_passed':sum(r['external_family_gate'] for r in summaries),'n_family_gates':len(summaries),'forbidden_now':'Do not claim checkpoint-family or task-family transfer beyond these two pressure families.'}
 write(out/'stage43_external_family_items.csv',rows);write(out/'stage43_external_family_summary.csv',summaries);(out/'stage43_external_family_decision.json').write_text(json.dumps(decision,indent=2)+'\n');print(json.dumps(decision,indent=2))
if __name__=='__main__':main()
