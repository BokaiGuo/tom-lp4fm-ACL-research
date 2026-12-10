#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--scores',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 rows=list(csv.DictReader(open(a.scores,encoding='utf-8'))); groups={}
 for r in rows:groups.setdefault(r['parent_stimulus_id'],[]).append(r)
 required={('description_order','role_first'),('description_order','state_first'),('negation_evidential_wording','affirmative_direct'),('negation_evidential_wording','negated_exclusion'),('negation_evidential_wording','source_explicit'),('coreference_pronoun_ambiguity','name_explicit'),('coreference_pronoun_ambiguity','pronoun_resolved'),('coreference_pronoun_ambiguity','pronoun_ambiguous'),('role_label_vs_name','role_label'),('role_label_vs_name','name_explicit'),('original_description','original')}
 finite=all(math.isfinite(float(r[f'{c}_logprob'])) for r in rows for c in ('queried_belief','reality','other_agent','object_distractor'))
 paired=all({(r['linguistic_axis'],r['linguistic_arm']) for r in z}==required for z in groups.values())
 summary=[]
 for axis,arms in [('description_order',('role_first','state_first')),('negation_evidential_wording',('affirmative_direct','negated_exclusion')),('coreference_pronoun_ambiguity',('name_explicit','pronoun_ambiguous')),('role_label_vs_name',('role_label','name_explicit'))]:
  diffs=[];swaps=0
  for z in groups.values():
   q={r['linguistic_arm']:r for r in z if r['linguistic_axis']==axis};
   if set(arms).issubset(set(q)):
    diffs.append(float(q[arms[1]]['binding_margin'])-float(q[arms[0]]['binding_margin']));swaps+=q[arms[0]]['typed_argmax']!=q[arms[1]]['typed_argmax']
  summary.append({'linguistic_axis':axis,'n_parent_pairs':len(diffs),'mean_paired_binding_margin_delta':sum(diffs)/len(diffs),'controller_swap_count':swaps})
 with open(out/'stage44_linguistic_smoke_summary.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 ok=len(rows)==44 and len(groups)==4 and finite and paired
 d={'decision':'stage44_real_linguistic_smoke_validated' if ok else 'stage44_real_linguistic_smoke_failed','n_rows':len(rows),'n_parent_groups':len(groups),'finite_scores':finite,'complete_parent_pairing':paired,'allowed_now':'Release full linguistic-axis scoring only if smoke passes.','forbidden_now':'Smoke does not establish a stable linguistic effect.'}
 (out/'stage44_linguistic_smoke_decision.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d,indent=2))
if __name__=='__main__':main()
