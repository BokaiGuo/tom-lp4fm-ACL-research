"""Six-config FANToM-inspired development experiment. No participant data."""
import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from score_acl2027_dual_person_ownership import digest, model_prefix, atomic_jsonl

IDS = "KMPRTV"
COLORS = "red blue white green black pink".split()
PAIRS = [("Lara", "Jack"), ("Anna", "Mark"), ("Mary", "Paul"),
         ("Jane", "John"), ("Emma", "Alex"), ("Lucy", "Luke")]
OWNERS = {"X": "FJJF", "Y": "JFJF", "Z": "JJFF"}
FORMS = {
    "access": ("received update {}", "did not receive update {}"),
    "knowledge": ("knew the content of update {}", "did not know the content of update {}"),
    "miss": ("did not miss update {}", "missed update {}"),
    "unaware": ("was not unaware of the content of update {}", "was unaware of the content of update {}"),
}


def design(seed=20261224):
    rng = random.Random(seed)
    for b, pair in enumerate(PAIRS):
        names = dict(zip("FJ", pair[::1 if b % 2 == 0 else -1]))
        codes = rng.sample(IDS, 6)
        values = rng.sample(COLORS, 6)
        maps = [dict(zip(codes, values)), dict(zip(codes, values[1:] + values[:1]))]
        times = sorted(rng.sample(range(10, 59), 6))
        for w, owners in OWNERS.items():
            # Slot 0 is an unseen historical update; slot 5 is current reality.
            assignments = ["nobody"] + [names[k] for k in owners] + ["nobody"]
            story = ("Each private update reports the parcel's locker at its timestamp. "
                     "Only its recipient reads and knows its content. Nobody learns it otherwise. "
                     "Each person believes the most recent update they received. "
                     "The last update gives the actual location.\n")
            for code, t, who in zip(codes, times, assignments):
                story += f"09:{t} update {code} sent to {who}.\n"
            receipts = {k: [codes[i+1] for i, a in enumerate(owners) if a == k] for k in "FJ"}
            for role, name in names.items():
                current = receipts[role][-1]
                other = receipts["FJ".replace(role, "")][-1]

                def row(stage, question, gold, suffix="", **meta):
                    key = f"{b}|{w}|{role}|{stage}|{suffix}"
                    return (dict(row_id=key, prompt=question + "\nAnswer:"),
                            dict(row_id=key, base=b, world=w, role=role, stage=stage,
                                 gold=gold, source=current, peer=other, own_old=receipts[role][0],
                                 peer_old=receipts["FJ".replace(role, "")][0],
                                 reality=codes[-1], unseen=codes[0], **meta))

                yield row("set", story + f"Which two updates did {name} receive, including any outdated one? Give just two IDs separated by a comma.", sorted(receipts[role]))
                query = f"Which update determines {name}'s belief about the locker? Give only the update ID."
                yield row("source", story + query, current)
                for stage, groups, headers in [
                    ("ledger", list(receipts.values()), list(names.values())),
                    ("columns", [codes[1:3], codes[3:5]], ["Left", "Right"])]:
                    extra = ("Recipients" if stage == "ledger" else "Display columns") + ": "
                    extra += "; ".join(f"{h}: {', '.join(g)}" for h, g in zip(headers, groups))
                    yield row(stage, story + extra + ".\n" + query, current)
                for m, table in enumerate(maps):
                    key = "Locker key: " + "; ".join(f"{c} = {table[c]}" for c in IDS)
                    yield row("direct", story + f"Which locker does {name} believe the parcel is in?\n" + key +
                              "\nGive just the color.", table[current], str(m), mapping=m, table=table)
                if w in "XY":
                    for slot, form, neg, order in itertools.product((1, 3), FORMS, (0, 1), ("AB", "BA")):
                        claim = name + " " + FORMS[form][neg].format(codes[slot])
                        truth = (owners[slot-1] == role) != bool(neg)
                        q = story + f"Statement: {claim}.\nA: {'True' if order=='AB' else 'False'}\nB: {'False' if order=='AB' else 'True'}\nGive only the letter."
                        yield row("verify", q, order[not truth], f"{slot}-{form}-{neg}-{order}",
                                  truth=truth, slot=slot, form=form, neg=neg, order=order)
        # All possible selections (including wrong ones) covered once per key.
        for m, table in enumerate(maps):
            for code in IDS:
                key = "Locker key: " + "; ".join(f"{c} = {table[c]}" for c in IDS)
                uid = f"{b}|lookup|{m}|{code}"
                yield (dict(row_id=uid, prompt=f"Selected update: {code}.\n{key}\nWhich locker corresponds to this update? Give just the color.\nAnswer:"),
                       dict(row_id=uid, base=b, stage="lookup", mapping=m, code=code, gold=table[code]))


def prepare():
    p, l = zip(*design())
    if Counter(x["stage"] for x in l) != dict(set=36, source=36, ledger=36, columns=36,
                                              direct=72, verify=768, lookup=72):
        raise ValueError("incomplete design")
    by_id = {a["row_id"]: a["prompt"] for a in p}
    if len(by_id) != len(p):
        raise ValueError("duplicate")
    for a, y in zip(p, l):
        if y.get("world") == "X":
            x, z = a["prompt"].splitlines(), by_id[a["row_id"].replace("|X|", "|Y|")].splitlines()
            diff = [i for i, (u,v) in enumerate(zip(x,z,strict=True)) if u != v]
            if diff != ([2,3,7] if y["stage"] == "ledger" else [2,3]) or x[2][-5:] == z[2][-5:]:
                raise ValueError(a["row_id"])
        if y["stage"] in ("set","source","ledger","columns","verify") and any(c in a["prompt"].split() for c in COLORS):
            raise ValueError("early key")
    return list(p), list(l)


def infer(path, out, batch):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    p, labels = prepare()
    if batch < 1 or not torch.cuda.is_available():
        raise ValueError("require CUDA and positive batch")
    files = sorted([*path.glob("*.safetensors"), *path.glob("pytorch_model*.bin")])
    if not files or not all(f.is_file() and f.stat().st_size for f in files):
        raise ValueError("missing weights")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    if not tok.chat_template:
        raise ValueError("native chat template required")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    prefixes = {r["row_id"]: model_prefix(tok, r["prompt"]) for r in p}
    lengths = {k:len(tok.encode(v,add_special_tokens=False)) for k,v in prefixes.items()}
    for k in lengths:
        if "|X|" in k and lengths[k] != lengths[k.replace("|X|","|Y|")]:
            raise ValueError("X/Y token mismatch: "+k)
    ab = [tok.encode(c, add_special_tokens=False) for c in "AB"]
    if any(len(x)!=1 for x in ab) or ab[0]==ab[1]:
        raise ValueError("A/B token width")
    out.mkdir(parents=True, exist_ok=False)
    atomic_jsonl(out/"prompts.jsonl", p)
    atomic_jsonl(out/"labels.jsonl", labels)
    meta = dict(model=str(path.resolve()), files={f.name:digest(f) for f in files+list(path.glob("*.json"))},
                inputs={f:digest(out/f) for f in ("prompts.jsonl","labels.jsonl")},
                script=digest(Path(__file__)), batch=batch, token_range=[min(lengths.values()),max(lengths.values())],
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), ab=ab)
    (out/"manifest.json").write_text(json.dumps(meta,indent=2))
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
            device_map="auto",max_memory={0:"13500MiB","cpu":"24GiB"}).eval()
    results = []
    with torch.inference_mode():
        for verify in (False, True):
            keys = [k for k in prefixes if ("|verify|" in k)==verify]
            for i in range(0,len(keys),batch):
                ids = keys[i:i+batch]
                enc = tok([prefixes[k] for k in ids],padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
                if verify:
                    lp = model(**enc,logits_to_keep=1,use_cache=False).logits[:, -1].float().log_softmax(-1)
                    for k, scores in zip(ids, lp[:,[x[0] for x in ab]].tolist()):
                        results.append(dict(row_id=k, logp=scores))
                else:
                    gen = model.generate(**enc,do_sample=False,max_new_tokens=16,pad_token_id=tok.pad_token_id)
                    for k, seq in zip(ids,gen[:,enc.input_ids.shape[1]:].tolist()):
                        results.append(dict(row_id=k, text=tok.decode(seq,skip_special_tokens=True),ids=seq))
                atomic_jsonl(out/"scores.jsonl",results)
                print(len(results),flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--batch",type=int,default=8)
    args=ap.parse_args()
    infer(args.model,args.out,args.batch)
