#!/usr/bin/env python3
"""Create the frozen reverse construction-transport manifest."""
from __future__ import annotations
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--forward',required=True); p.add_argument('--output',required=True); p.add_argument('--decision',required=True); a=p.parse_args()
    rows=[]
    for line in open(a.forward,encoding='utf-8'):
        row=json.loads(line)
        row['transport_group_id']=row['transport_group_id']+'__coreference_to_clause_order'
        row['stage57_transport_direction']='coreference_to_clause_order'
        row['stage57_source_prompt'],row['stage57_target_prompt']=row['stage57_target_prompt'],row['stage57_source_prompt']
        row['stage57_source_description'],row['stage57_target_description']=row['stage57_target_description'],row['stage57_source_description']
        row['stage57_source_prompt_json'],row['stage57_target_prompt_json']=row['stage57_target_prompt_json'],row['stage57_source_prompt_json']
        rows.append(row)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8') as h:
        for row in rows: h.write(json.dumps(row,ensure_ascii=False)+'\n')
    valid=len(rows)==288 and len({r['transport_group_id'] for r in rows})==288
    decision={'decision':'stage57_reverse_manifest_ready' if valid else 'stage57_reverse_manifest_failed','transport_direction':'coreference_to_clause_order','n_groups':len(rows),'n_unique_groups':len({r['transport_group_id'] for r in rows}),'controls':['aligned','item_shuffled','wrong_channel','norm_matched_random','zero'],'layers':[-8,-4,-1]}
    Path(a.decision).write_text(json.dumps(decision,indent=2)+'\n')
    print(json.dumps(decision,indent=2))
    if not valid: raise SystemExit(2)
if __name__=='__main__': main()
