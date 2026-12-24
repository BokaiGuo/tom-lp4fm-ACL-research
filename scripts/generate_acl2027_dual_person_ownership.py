#!/usr/bin/env python3
"""Generate the free-response, dual-person ownership-transfer battery.

Each base story contains X/Y ownership exchange and Z current-information
control, two queries, and active/passive renderings. Prompts contain no answer
menu. Gold labels and the exact response lexicon are stored separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

DOMAINS = ("locker_photo", "new_noun_photo", "file_withdrawal")
WORLDS = ("X", "Y", "Z")
ROLES = ("F", "J")
VOICES = ("active", "passive")
NAME_PAIRS = (("Farah", "Jules"), ("Mina", "Noah"), ("Priya", "Ravi"),
              ("Talia", "Omar"), ("Leah", "Vik"), ("Nora", "Eli"))
RECORD_VALUES = {
    "locker_photo": ("red", "blue", "white", "green"),
    "new_noun_photo": ("narm", "dax", "wug", "blicket"),
    "file_withdrawal": ("Cedar", "Pine", "Birch", "Elm"),
}
OWNERS = {
    "X": {"r1": "F", "r2": "J", "r3": "J", "r4": "F"},
    "Y": {"r1": "J", "r2": "F", "r3": "J", "r4": "F"},
    "Z": {"r1": "J", "r2": "J", "r3": "F", "r4": "F"},
}
LATEST = {"X": {"F": "r4", "J": "r3"},
          "Y": {"F": "r4", "J": "r3"},
          "Z": {"F": "r4", "J": "r2"}}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def event_sentence(domain: str, value: str, minute: int) -> str:
    if domain in {"locker_photo", "new_noun_photo"}:
        return f"Record r{minute}: at 09:{minute:02d}, a private photograph showed the parcel at location {value}."
    else:
        return f"Record r{minute}: at 09:{minute:02d}, project file version {value} was created."


def withdrawal_sentence(name: str, record: str, minute: int, voice: str) -> str:
    if voice == "active":
        return f"At 09:{minute:02d}, the clerk withdrew record {record} from {name}'s account."
    if voice == "passive":
        return f"At 09:{minute:02d}, record {record} was withdrawn from {name}'s account by the clerk."
    raise ValueError(f"unsupported voice: {voice}")


def render_prompt(domain: str, names: dict[str, str], owners: dict[str, str],
                  value_map: dict[str, str], query_role: str, voice: str,
                  withdrawn: dict[str, str]) -> str:
    if domain in {"locker_photo", "new_noun_photo"}:
        lines = [
            "A parcel's location changed over time. Each photograph was private; a person saw only photographs sent to that person.",
        ]
        lines.extend(event_sentence(domain, value_map[f"r{i}"], i) for i in range(1, 5))
        a_records = " and ".join(f"r{i}" for i in range(1, 5) if owners[f"r{i}"] == "F")
        b_records = " and ".join(f"r{i}" for i in range(1, 5) if owners[f"r{i}"] == "J")
        if voice == "active":
            lines.append(f"The clerk sent records {a_records} to {names['F']} and records {b_records} to {names['J']}.")
        elif voice == "passive":
            lines.append(f"Records {a_records} were sent to {names['F']}, and records {b_records} were sent to {names['J']} by the clerk.")
        else:
            raise ValueError(f"unsupported voice: {voice}")
        lines.append("Each person's belief is the location label in their most recent received photograph. After these records, the parcel moved to an unlisted location; neither person saw the move.")
        lines.extend([
            f"Question: Which location label does {names[query_role]} believe the parcel is at?",
            "Give one location label from the story, with no explanation.",
            "Answer:",
        ])
    elif domain == "file_withdrawal":
        lines = [
            "Two people maintain private project-file accounts. Each person's usable file is their most recently delivered version that has not been withdrawn from that person's account.",
        ]
        lines.extend(event_sentence(domain, value_map[f"r{i}"], i) for i in range(1, 5))
        a_records = " and ".join(f"r{i}" for i in range(1, 5) if owners[f"r{i}"] == "F")
        b_records = " and ".join(f"r{i}" for i in range(1, 5) if owners[f"r{i}"] == "J")
        if voice == "active":
            lines.append(f"The clerk delivered records {a_records} to {names['F']} and records {b_records} to {names['J']}.")
        elif voice == "passive":
            lines.append(f"Records {a_records} were delivered to {names['F']}, and records {b_records} were delivered to {names['J']} by the clerk.")
        else:
            raise ValueError(f"unsupported voice: {voice}")
        # X/Y withdraw both obsolete versions from their respective recipients.
        # In Z, r2 remains valid for Jules while r1 is withdrawn, changing the
        # latest usable version without changing Farah's answer.
        # Keep recipient positions fixed: each person receives one withdrawal
        # notice in the same slot across X/Y. Only the record identity changes.
        for index, role in enumerate(ROLES, start=5):
            records_for_role = [record for record, owner in withdrawn.items() if owner == role]
            if len(records_for_role) != 1:
                raise ValueError(f"expected one withdrawal per recipient: {role}")
            lines.append(withdrawal_sentence(names[role], records_for_role[0], index, voice))
        lines.extend([
            f"Question: Which file version would {names[query_role]} submit under this rule?",
            "Give the version name appearing in the story, with no explanation.",
            "Answer:",
        ])
    else:
        raise ValueError(f"unsupported domain: {domain}")
    return "\n".join(lines)


def withdrawn_records(world: str) -> dict[str, str]:
    # In X/Y, each obsolete version is withdrawn for its current recipient.
    # Z is the positive control: r2 remains valid for J, so J's answer changes
    # from r3 to r2 while F's remains r4.
    if world in {"X", "Y"}:
        return {record: OWNERS[world][record] for record in ("r1", "r2")}
    return {"r3": "F", "r1": "J"}


def generate(n_per_domain: int = 30, seed: int = 20261224
             ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if n_per_domain < 1:
        raise ValueError("n_per_domain must be positive")
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    for domain in DOMAINS:
        for item_i in range(n_per_domain):
            base_id = f"{domain}-{item_i:03d}"
            pair_f, pair_j = NAME_PAIRS[item_i % len(NAME_PAIRS)]
            if domain == "new_noun_photo":
                names = {"F": pair_j, "J": pair_f}
            else:
                names = {"F": pair_f, "J": pair_j}
            if domain == "new_noun_photo":
                locker_order = list(RECORD_VALUES["locker_photo"])
                noun_order = list(RECORD_VALUES["new_noun_photo"])
                rng.shuffle(locker_order)
                rng.shuffle(noun_order)
                label_permutation = dict(zip(locker_order, noun_order, strict=True))
                ordered_values = [label_permutation[value]
                                  for value in RECORD_VALUES["locker_photo"]]
            else:
                ordered_values = list(RECORD_VALUES[domain])
                rng.shuffle(ordered_values)
            value_map = {f"r{i}": value for i, value in enumerate(ordered_values, 1)}
            for world in WORLDS:
                withdrawn = withdrawn_records(world) if domain == "file_withdrawal" else {}
                for query_role in ROLES:
                    for voice in VOICES:
                        row_id = f"{base_id}|{world}|{query_role}|{voice}"
                        gold_record = LATEST[world][query_role]
                        prompt = render_prompt(domain, names, OWNERS[world], value_map,
                                               query_role, voice, withdrawn)
                        prompts.append({
                            "row_id": row_id, "base_id": base_id, "domain": domain,
                            "world": world, "query_role": query_role,
                            "query_name": names[query_role], "voice": voice,
                            "name_by_role": names,
                            "prompt": prompt,
                            # Mapping vocabulary only; never displayed as a menu.
                            "answer_aliases": list(RECORD_VALUES[domain]),
                        })
                        labels.append({
                            "row_id": row_id, "base_id": base_id, "domain": domain,
                            "world": world, "query_role": query_role, "voice": voice,
                            "gold": value_map[gold_record], "gold_record": gold_record,
                            "value_by_record": value_map,
                            "owner_by_record": OWNERS[world],
                            "withdrawn_by_record": withdrawn,
                            "name_by_role": names,
                            "self_stale_record": {"X": {"F": "r1", "J": "r2"},
                                "Y": {"F": "r2", "J": "r1"},
                                "Z": {"F": "r3", "J": "r1"}}[world][query_role],
                            "other_stale_record": {"X": {"F": "r2", "J": "r1"},
                                "Y": {"F": "r1", "J": "r2"},
                                "Z": {"F": "r1", "J": "r3"}}[world][query_role],
                            "other_latest_record": {"X": {"F": "r3", "J": "r4"},
                                "Y": {"F": "r3", "J": "r4"},
                                "Z": {"F": "r2", "J": "r4"}}[world][query_role],
                        })
    validate(prompts, labels, n_per_domain)
    return prompts, labels


def validate(prompts: list[dict[str, Any]], labels: list[dict[str, Any]],
             n_per_domain: int) -> None:
    expected = len(DOMAINS) * n_per_domain * len(WORLDS) * len(ROLES) * len(VOICES)
    if len(prompts) != expected or len(labels) != expected:
        raise ValueError(f"row count mismatch: expected {expected}, got {len(prompts)}/{len(labels)}")
    pmap, lmap = ({r["row_id"]: r for r in rows} for rows in (prompts, labels))
    if len(pmap) != expected or set(pmap) != set(lmap):
        raise ValueError("prompt/label IDs are not unique and aligned")
    for prompt in prompts:
        if any(alias in prompt["prompt"] for alias in prompt["answer_aliases"]):
            # State names occur in event text; only reject a visible enumerated
            # answer instruction/menu, not ordinary evidence mentions.
            final_instruction = prompt["prompt"].split("Question:", 1)[-1]
            if "Answer with exactly one state label from" in final_instruction:
                raise ValueError("visible answer menu detected")
    for domain in DOMAINS:
        for i in range(n_per_domain):
            base_id = f"{domain}-{i:03d}"
            rows = [r for r in prompts if r["base_id"] == base_id]
            if len(rows) != 12:
                raise ValueError(f"incomplete crossover for {base_id}")
            for role in ROLES:
                for voice in VOICES:
                    x = lmap[f"{base_id}|X|{role}|{voice}"]
                    y = lmap[f"{base_id}|Y|{role}|{voice}"]
                    if x["gold"] != y["gold"] or x["value_by_record"] != y["value_by_record"]:
                        raise ValueError(f"X/Y changed values or gold: {base_id}/{role}/{voice}")
                    if x["owner_by_record"]["r1"] == y["owner_by_record"]["r1"] or \
                            x["owner_by_record"]["r2"] == y["owner_by_record"]["r2"]:
                        raise ValueError(f"X/Y failed stale-owner exchange: {base_id}")
                    if x["owner_by_record"]["r3"] != y["owner_by_record"]["r3"] or \
                            x["owner_by_record"]["r4"] != y["owner_by_record"]["r4"]:
                        raise ValueError(f"X/Y changed current-record ownership: {base_id}")
                    if pmap[x["row_id"]]["query_name"] != pmap[y["row_id"]]["query_name"]:
                        raise ValueError(f"X/Y changed query name: {base_id}")
                    px = re.sub(r"\br[12]\b", "rSTALE", pmap[x["row_id"]]["prompt"])
                    py = re.sub(r"\br[12]\b", "rSTALE", pmap[y["row_id"]]["prompt"])
                    if px != py:
                        raise ValueError(f"X/Y changed non-ownership wording or layout: {base_id}/{role}/{voice}")
            for role in ROLES:
                for world in WORLDS:
                    active = lmap[f"{base_id}|{world}|{role}|active"]
                    passive = lmap[f"{base_id}|{world}|{role}|passive"]
                    if active["gold"] != passive["gold"]:
                        raise ValueError(f"voice changed gold: {base_id}/{world}/{role}")
            if domain == "file_withdrawal":
                for world in ("X", "Y"):
                    for record in ("r1", "r2"):
                        if record not in lmap[f"{base_id}|{world}|F|active"]["withdrawn_by_record"]:
                            raise ValueError(f"missing withdrawal event in {world}/{record}")
                z_withdrawn = lmap[f"{base_id}|Z|F|active"]["withdrawn_by_record"]
                if z_withdrawn != {"r3": "F", "r1": "J"}:
                    raise ValueError(f"Z withdrawal assignment changed: {base_id}")
                zf = lmap[f"{base_id}|Z|F|active"]
                zj = lmap[f"{base_id}|Z|J|active"]
                if zf["gold"] != lmap[f"{base_id}|Y|F|active"]["gold"] or \
                        zj["gold"] == lmap[f"{base_id}|Y|J|active"]["gold"]:
                    raise ValueError(f"file withdrawal Z positive control failed: {base_id}")
    # The two photograph domains share the event graph and template. Their
    # paired instances differ only by deterministic role-name and state-label
    # substitution. A scorer cannot exploit domain-specific instruction text.
    n_per_domain_photo = sum(row["domain"] == "locker_photo" for row in prompts) // 12
    n_per_domain_noun = sum(row["domain"] == "new_noun_photo" for row in prompts) // 12
    if n_per_domain_photo != n_per_domain_noun:
        raise ValueError("photo and new-noun domains must have paired story counts")
    photo_map = {row["row_id"].replace("locker_photo-", ""): row for row in prompts
                 if row["domain"] == "locker_photo"}
    noun_map = {row["row_id"].replace("new_noun_photo-", ""): row for row in prompts
                if row["domain"] == "new_noun_photo"}
    for suffix, photo in photo_map.items():
        noun = noun_map.get(suffix)
        if noun is None:
            raise ValueError(f"missing paired new-noun photo row for {suffix}")
        photo_text = re.sub(r"\b(?:red|blue|white|green)\b", "STATE", photo["prompt"])
        noun_text = re.sub(r"\b(?:narm|dax|wug|blicket)\b", "STATE", noun["prompt"])
        photo_names = {role: photo["name_by_role"][role] for role in ROLES}
        noun_names = {role: noun["name_by_role"][role] for role in ROLES}
        for role in ROLES:
            photo_text = photo_text.replace(photo_names[role], f"ROLE_{role}")
            noun_text = noun_text.replace(noun_names[role], f"ROLE_{role}")
        if photo_text != noun_text:
            raise ValueError(f"photo/new-noun prompt has non-lexical mismatch: {suffix}")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-domain", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("runs/acl2027_dual_person_ownership_pilot_20261224"))
    args = parser.parse_args()
    prompts, labels = generate(args.n_per_domain, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ppath, lpath = args.output_dir / "prompts.jsonl", args.output_dir / "labels.jsonl"
    write_jsonl(ppath, prompts)
    write_jsonl(lpath, labels)
    manifest = {
        "status": "generated_design_not_model_evidence", "claim_eligible": False,
        "seed": args.seed, "n_per_domain": args.n_per_domain, "domains": list(DOMAINS),
        "worlds": list(WORLDS), "query_roles": list(ROLES), "voices": list(VOICES),
        "base_scenarios": len(DOMAINS) * args.n_per_domain,
        "prompt_rows": len(prompts), "expected_rows_per_model": len(prompts),
        "prompt_sha256": sha256(ppath), "label_sha256": sha256(lpath),
        "gold_separated": True, "visible_answer_menu": False,
        "training": False, "human_annotation": False,
        "analysis_unit": "base_id; all 12 rows are indivisible",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                      encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
