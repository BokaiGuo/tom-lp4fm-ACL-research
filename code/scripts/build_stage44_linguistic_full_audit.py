#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--scores',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 rows=list(csv.DictReader(open(a.scores,encoding='utf-8'))); groups={}
 for r in rows: groups.setdefault(r['parent_stimulus_id'],[]).append(r)
 required={('description_order','role_first'),('description_order','state_first'),('negation_evidential_wording','affirmative_direct'),('negation_evidential_wording','negated_exclusion'),('negation_evidential_wording','source_explicit'),('coreference_pronoun_ambiguity','name_explicit'),('coreference_pronoun_ambiguity','pronoun_resolved'),('coreference_pronoun_ambiguity','pronoun_ambiguous'),('role_label_vs_name','role_label'),('role_label_vs_name','name_explicit'),('original_description','original')}
 finite=all(math.isfinite(float(r[f'{c}_logprob'])) for r in rows for c in ('queried_belief','reality','other_agent','object_distractor'))
 paired=all({(r['linguistic_axis'],r['linguistic_arm']) for r in z}==required for z in groups.values())
 summary=[]
 pairs={'description_order':('role_first','state_first'),'negation_evidential_wording':('affirmative_direct','negated_exclusion'),'coreference_pronoun_ambiguity':('name_explicit','pronoun_ambiguous'),'role_label_vs_name':('role_label','name_explicit')}
 for axis,arms in pairs.items():
  diffs=[];swaps=0
  for z in groups.values():
   q={r['linguistic_arm']:r for r in z if r['linguistic_axis']==axis}
   if set(arms).issubset(q):
    diffs.append(float(q[arms[1]]['binding_margin'])-float(q[arms[0]]['binding_margin']));swaps+=q[arms[0]]['typed_argmax']!=q[arms[1]]['typed_argmax']
  x=np.array(diffs);rng=np.random.default_rng(4401);boot=np.array([x[rng.integers(0,len(x),len(x))].mean() for _ in range(4000)])
  summary.append({'linguistic_axis':axis,'arm_a':arms[0],'arm_b':arms[1],'n_parent_pairs':len(x),'mean_paired_binding_margin_delta':float(x.mean()),'median_paired_binding_margin_delta':float(np.median(x)),'bootstrap_ci_low':float(np.quantile(boot,.025)),'bootstrap_ci_high':float(np.quantile(boot,.975)),'controller_swap_count':swaps})
 with open(out/'stage44_linguistic_full_summary.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 ok=len(rows)==880 and len(groups)==80 and finite and paired
 d={'decision':'stage44_full_linguistic_scoring_complete' if ok else 'stage44_full_linguistic_scoring_failed','n_rows':len(rows),'n_parent_groups':len(groups),'finite_scores':finite,'complete_parent_pairing':paired,'allowed_now':'Use paired axis summaries as behavioral/logprob evidence, subject to effect and lexical controls.','forbidden_now':'Full scoring alone does not prove causal belief mediation or general linguistic universality.'}
 (out/'stage44_linguistic_full_decision.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d,indent=2))
if __name__=='__main__':main()
