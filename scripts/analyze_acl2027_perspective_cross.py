"""Paired descriptive diagnostics. The base, not the prompt, is the sampling unit."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import acl2027_perspective_cross as design


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate(rows, labels):
    scores = {r["row_id"]: r for r in rows}
    if len(rows) != len(scores) or set(scores) != {x["row_id"] for x in labels}:
        raise ValueError("incomplete or duplicate scores")
    for x in labels:
        r = scores[x["row_id"]]
        if x["stage"] == "verify":
            if len(r["logp"]) != 2 or not all(math.isfinite(v) and v <= 0 for v in r["logp"]):
                raise ValueError("invalid logp")
        elif not 1 <= len(r["ids"]) <= 16 or not isinstance(r["text"], str):
            raise ValueError("invalid generation")
    return scores


def parse(stage, text):
    s = text.strip().strip("*.").strip()
    if stage == "set":
        if re.fullmatch(r"[KMPRTV]\s*,\s*[KMPRTV]", s.upper()) and s[0].upper()!=s[-1].upper():
            return sorted([s[0].upper(), s[-1].upper()])
    elif stage in ("lookup","direct"):
        if s.lower() in design.COLORS:
            return s.lower()
    elif len(s)==1 and s.upper() in design.IDS:
        return s.upper()
    return None


def state(pred, gold):
    return "unknown" if pred is None else "right" if pred == gold else "wrong"


def pair(a,b):
    return "wrong" if "wrong" in (a,b) else "right" if a==b=="right" else "unknown"


def margin(scores, prefix, order):
    a,b = scores[prefix+order]["logp"]
    return (a-b) if order=="AB" else (b-a)


def verify(scores):
    results = {}
    for form in design.FORMS:
        for slot in (1,3):
            for neg in (0,1):
                summary = Counter()
                effects = []
                gaps = []
                for base in range(6):
                    d = []
                    for w in "XY":
                        values = []
                        for role in "FJ":
                            prefix = f"{base}|{w}|{role}|verify|{slot}-{form}-{neg}-"
                            ab,ba = [margin(scores,prefix,o) for o in ("AB","BA")]
                            summary["order_flip"] += ab*ba < 0
                            values.append((ab+ba)/2)
                        d.append((values[0]-values[1])*(-1 if neg else 1))
                        if (design.OWNERS[w][slot-1]=="J") != bool(neg):
                            values.reverse()
                        t,f = values
                        gaps.append(t-f)
                        summary["ordered"] += t>f
                        summary["tie"] += t==f
                        summary["both_correct"] += t>0>f
                        summary["both_wrong"] += f>0>t
                        summary["same_sign"] += t*f>0
                        summary["zero_margin"] += t*f==0
                    effects.append((d[0]-d[1])/2)
                results[f"{form}:{slot}:{neg}"] = dict(summary, pairs=len(gaps),
                    mean_truth_gap=mean(gaps), swap_by_base=effects, swap=mean(effects))
    return results


def analyze(folder):
    meta = json.loads((folder/"manifest.json").read_text())
    config = Path(meta["model"])/"generation_config.json"
    if (design.digest(Path(design.__file__)) != meta["script"] or
            design.digest(config) != meta["files"][config.name]):
        raise ValueError("runner or model config mismatch")
    prompts,labels = design.prepare()
    for name,expected in zip(("prompts.jsonl","labels.jsonl"),(prompts,labels)):
        if design.digest(folder/name)!=meta["inputs"][name] or read(folder/name)!=expected:
            raise ValueError("design mismatch")
    eos = json.loads(config.read_text())["eos_token_id"]
    eos = set(eos if isinstance(eos,list) else [eos])
    scores = validate(read(folder/"scores.jsonl"), labels)
    pred, status = {}, {}
    counts = defaultdict(Counter)
    joint = defaultdict(Counter)
    for x in labels:
        stage,k = x["stage"],x["row_id"]
        if stage=="verify":
            continue
        r = scores[k]
        cut = eos.isdisjoint(r["ids"])
        if cut and len(r["ids"])!=16:
            raise ValueError("unexpected short completion")
        pred[k] = None if cut else parse(stage,r["text"])
        status[k] = state(pred[k], x["gold"])
        for group in [stage]+([stage+(":Z" if x["world"]=="Z" else ":XY")] if "world" in x else []):
            counts[group][status[k]] += 1
            counts[group]["cut"] += cut
    links = []
    transitions = Counter()
    origins = defaultdict(Counter)
    by_base = defaultdict(Counter)
    for x in labels:
        k = x["row_id"]
        if x.get("role")=="F" and x["stage"]!="verify":
            joint[x["stage"]][pair(status[k],status[k.replace("|F|","|J|")])] += 1
        if x["stage"]!="direct":
            continue
        prefix = k.split("direct|")[0]
        select = prefix+"source|"
        lookup = f"{x['base']}|lookup|{x['mapping']}|"
        reverse = {v:c for c,v in x["table"].items()}
        roles = {x[r]:r for r in ("source","peer","own_old","peer_old","reality","unseen")}
        if len(roles)!=6:
            raise ValueError("ambiguous record")
        selected = pred[select]
        composed = pred.get(lookup+str(selected))
        parts = [status[prefix+"set|"],status[select],status[lookup+x["source"]]]
        combined = pair(pair(*parts[:2]),parts[2])
        signature = combined+"->"+status[k]
        transitions[signature]+=1
        by_base[x["base"]][signature]+=1
        sources = {"direct":reverse.get(pred[k]),"composed":reverse.get(composed)}
        if not x["mapping"]:
            sources.update({s:pred[prefix+s+"|"] for s in ("source","ledger","columns")})
        for stage,code in sources.items():
            origins[stage][roles.get(code,"unknown")]+=1
        links.append(dict(row_id=k,parts=parts,direct=status[k],direct_code=sources["direct"],
                          selected=selected,selected_lookup=composed,peer_lookup=pred[lookup+x["peer"]],
                          gold_lookup=pred[lookup+x["source"]],gold=x["gold"],direct_text=pred[k]))
    matched = Counter()
    dual = Counter()
    maps = Counter()
    index = {r["row_id"]:r for r in links}
    labels_by_id = {x["row_id"]:x for x in labels}
    for k,r in index.items():
        x = labels_by_id[k]
        if r["parts"] == ["right"]*3 and r["direct"]=="wrong":
            matched[next(s for s in ("peer","own_old","peer_old","reality","unseen")
                         if x[s]==r["direct_code"])] += 1
        if x["role"]=="F":
            j = index[k.replace("|F|","|J|")]
            if r["parts"]==j["parts"]==["right"]*3:
                dual[pair(r["direct"],j["direct"])] += 1
                dual["same_color"] += r["direct_text"] is not None and r["direct_text"]==j["direct_text"]
        if x["mapping"]==0:
            other = index[k[:-1]+"1"]
            if None in (r["direct_code"],other["direct_code"]):
                maps["unknown"] += 1
            elif r["direct_code"]==other["direct_code"]:
                maps["stable_"+r["direct"]] += 1
            elif r["direct_text"]==other["direct_text"]:
                maps["fixed_color"] += 1
            else:
                maps["both_changed"] += 1
    return dict(model=meta["model"],inputs=meta["inputs"],scores_sha256=design.digest(folder/"scores.jsonl"),
                matched_errors=matched,dual_all_parts_right=dual,map_pairs=maps,
                analyzer_sha256=design.digest(Path(__file__)),generations=counts,joint=joint,
                parts_to_direct=transitions,by_base=by_base,origins=origins,verification=verify(scores),links=links)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=analyze(args.folder)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["generations"]["direct"], report["parts_to_direct"])
