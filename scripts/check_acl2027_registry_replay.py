"""Offline replay from raw token IDs, including independent receipt and key checks."""
import json
import re
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer
import acl2027_registry_control as reg


def check(m):
    root=reg.ROOT/m
    meta=json.loads((reg.old.parent.PANEL/m/"manifest.json").read_text())
    path=Path(meta["model"])
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    eos=json.loads((path/"generation_config.json").read_text())["eos_token_id"]
    eos=set(eos if isinstance(eos,list) else [eos])
    receipt=json.loads((root/"receipt.json").read_text())
    if eos!=set(receipt["eos"]) or reg.digest(root/"scores.jsonl")!=receipt["scores"]:
        raise ValueError("invalid receipt")
    stats=Counter()
    for (p,y),r in zip(reg.verify(m),map(json.loads,(root/"scores.jsonl").read_text().splitlines()),strict=True):
        if p["row_id"]!=r["row_id"] or tok.decode(r["ids"],skip_special_tokens=True)!=r["text"]:
            raise ValueError("token replay mismatch")
        arm=p["row_id"].split("|")[-1]
        stats[arm+"_rows"]+=1
        stats[arm+"_cap"]+=eos.isdisjoint(r["ids"])
        lines=p["prompt"].splitlines()
        owner=lines[7].split()[4]
        received=[line.split() for line in lines[1:7] if line.endswith("to "+owner+".")]
        code=max(received,key=lambda row:row[0])[2]
        color=re.search(r"\b"+code+r" = (\w+)",lines[9])[1]
        if len(received)!=2 or color!=y["gold"]:
            raise ValueError("gold replay mismatch")
    return dict(counts=stats,receipt=reg.digest(root/"receipt.json"))


if __name__=="__main__":
    output=dict(script=reg.digest(Path(__file__)),llama=check("llama"),qwen25=check("qwen25"))
    print(output)
    (reg.OUT/"token_replay.json").write_text(json.dumps(output,indent=2))
