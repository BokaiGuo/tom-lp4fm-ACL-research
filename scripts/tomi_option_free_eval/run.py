"""Download and evaluate causal language models on option-free ToMi."""

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from acl2027_resumable_scoring import ChunkedOutput

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE_SHA = "d8389ecf09749b4a49c56752a8ce44afac8c3d363391b5c29c8fa7032613ece6"
TOMI_URL = (
    "https://raw.githubusercontent.com/facebookresearch/ToMi/"
    "dea2bca9b366c41cdab0bd717353cc02453e193e/tomi_balanced_story_types.zip"
)
OLMO_REV = "a1847dff35000b4271fa70afc5db10fd29fedbdf"
QWEN_LOCK = json.loads((HERE / "qwen3_8b_instruct_sha256.json").read_text())
DEFAULT_MODELS = [("qwen", "Qwen/Qwen3-8B", "main"),
                  ("olmo", "allenai/OLMo-2-0425-1B", OLMO_REV)]
ROLES = ("initial", "current")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def has_model_weights(files):
    return any(name.endswith((".safetensors", ".bin")) for name in files)


def prefer_safetensors(files):
    return any(name.endswith(".safetensors") for name in files)


def verify_qwen_checkpoint(model_id, files):
    if model_id != QWEN_LOCK["model"]:
        return
    mismatches = {
        name: (expected, files.get(name))
        for name, expected in QWEN_LOCK["files"].items()
        if files.get(name) != expected
    }
    if mismatches:
        raise RuntimeError("Qwen checkpoint SHA-256 mismatch: "
                           + json.dumps(mismatches, sort_keys=True))


def generation_stop_ids(eos_token_id, newline_token_ids):
    eos_ids = eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]
    return list(dict.fromkeys([*(token for token in eos_ids if token is not None),
                               *newline_token_ids]))


def newline_ending_token_ids(tokenizer):
    return [token_id for token_id in range(len(tokenizer))
            if "\n" in tokenizer.decode([token_id], skip_special_tokens=True)]


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def get_archive(path=None, *, offline=False):
    import urllib.request

    if path is None:
        for base in ("third_party/benchmarks/tomi", "external/tomi-official"):
            candidate = ROOT / base / "tomi_balanced_story_types.zip"
            if candidate.is_file():
                return get_archive(candidate)
        path = HERE / "tomi_balanced_story_types.zip"
        if not path.is_file():
            if offline:
                raise FileNotFoundError("Supply the local official ToMi ZIP with --archive")
            with urllib.request.urlopen(TOMI_URL, timeout=90) as response:
                temporary = path.with_suffix(".download")
                with temporary.open("wb") as destination:
                    shutil.copyfileobj(response, destination)
            if digest(temporary) != ARCHIVE_SHA:
                raise ValueError("Downloaded ToMi archive has an unexpected SHA-256")
            temporary.replace(path)
    if digest(path) != ARCHIVE_SHA:
        raise ValueError(f"Unexpected ToMi archive: {path}")
    return path


def parse_stories(path):
    base = "tomi_balanced_story_types/fb_all_test"
    with zipfile.ZipFile(path) as archive:
        lines = archive.read(base + ".txt").decode().splitlines()
        traces = archive.read(base + ".trace").decode().splitlines()
    records = []
    context = []
    for line in lines:
        index, text = line.split(" ", 1)
        assert int(index) == len(context) + 1
        if "\t" not in text:
            context.append(text)
            continue
        question, answer, _ = text.split("\t")
        records.append(("\n".join(context), question, answer))
        context.clear()
    assert not context and len(records) == len(traces) == 5994
    stories = []
    for start in range(0, len(records), 6):
        memory, mover, _, reality, other, _ = records[start:start + 6]
        tags = [line.split(",")[-2] for line in traces[start:start + 6]]
        assert tags[0] == "memory" and tags[3] == "reality"
        assert tags[1] == "first_order_0_no_tom" and tags[4].startswith("first_order_1_")
        assert {r[0] for r in records[start:start + 6]} == {memory[0]}
        initial, current = memory[2], reality[2]
        assert initial != current and mover[2] == current and other[2] in (initial, current)
        names = {key: value.replace("_", " ") for key, value in zip(ROLES, (initial, current))}
        assert len(set(names.values())) == 2 and all(v in memory[0] for v in (initial, current))
        inputs = []
        for role, (_, question, _) in zip(ROLES, (other, mover)):
            prompt = f"{memory[0]}\nQuestion: {question}\nAnswer:"
            for raw, normalized in zip((initial, current), names.values()):
                prompt = prompt.replace(raw, normalized)
            inputs.append(dict(row_id=f"{start // 6}|{role}", prompt=prompt))
        stories.append(dict(inputs=inputs, names=names, discordant=other[2] == initial))
    assert sum(story["discordant"] for story in stories) == 404
    return stories


def map_answer(text, names):
    first = next((line for line in text.splitlines() if line.strip()), "")
    normalized = " ".join(first.casefold().replace("_", " ").split())
    hits = [
        role for role, name in names.items()
        if re.search(r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)", normalized)
    ]
    return hits[0] if len(hits) == 1 else None


def load_snapshot(label, model_id, revision, output, source):
    local = Path(model_id).expanduser()
    if local.is_dir():
        snapshot = local.resolve()
        all_files = sorted(path for path in snapshot.rglob("*") if path.is_file())
        model_files = [path for path in all_files if path.suffix in {".safetensors", ".bin"}]
        if not model_files:
            raise RuntimeError(f"No supported weights found at {snapshot}")
        file_hashes = {str(path.relative_to(snapshot)): digest(path) for path in all_files}
        verify_qwen_checkpoint(model_id, file_hashes)
        fingerprint = hashlib.sha256()
        for path in model_files:
            fingerprint.update(str(path.relative_to(snapshot)).encode())
            fingerprint.update(file_hashes[str(path.relative_to(snapshot))].encode())
        return snapshot, "local-sha256-" + fingerprint.hexdigest(), file_hashes
    resolution_file = output / f"{label}.snapshot.json"
    requested = dict(model=model_id, revision=revision, source=source)
    locked_provider = None
    if resolution_file.exists():
        locked = json.loads(resolution_file.read_text())
        if requested != locked["requested"]:
            raise ValueError(f"Model request differs from {resolution_file}")
        locked_provider = locked["provider"]
        if locked_provider == "huggingface":
            revision = locked["commit"]
    patterns = ["LICENSE", "*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja", "*.py", "*.safetensors", "*.bin"]
    providers = ([locked_provider] if locked_provider else
                 ["huggingface", "modelscope"] if source == "auto" else [source])
    failures = []
    for provider in providers:
        try:
            if provider == "huggingface":
                from huggingface_hub import snapshot_download
                path = Path(snapshot_download(model_id, revision=revision, allow_patterns=patterns))
                commit = path.name
                if not re.fullmatch(r"[0-9a-f]{40}", commit):
                    raise RuntimeError(f"Expected resolved HF snapshot commit, found {path}")
            else:
                from modelscope import snapshot_download
                modelscope_revision = "master" if revision == "main" else revision
                path = Path(snapshot_download(model_id=model_id, revision=modelscope_revision,
                                              cache_dir=str(output / "model_cache"),
                                              allow_patterns=patterns))
                commit = f"modelscope-{modelscope_revision}"
            file_hashes = {
                str(file.relative_to(path)): digest(file)
                for file in sorted(path.rglob("*")) if file.is_file()
            }
            if not has_model_weights(file_hashes):
                raise RuntimeError(f"Snapshot at {path} has no safetensors or PyTorch weights")
            verify_qwen_checkpoint(model_id, file_hashes)
            write_json(resolution_file, dict(requested=requested, provider=provider,
                                             commit=commit, files=file_hashes))
            return path, commit, file_hashes
        except Exception as exc:
            failures.append(f"{provider}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Could not download an accepted model snapshot. " + " | ".join(failures))


def generate(label, model_id, revision, output, rows, args):
    import accelerate
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting BF16 is required for generation.")
    torch.set_num_threads(4)
    path, commit, files = load_snapshot(label, model_id, revision, output, args.source)
    # Snapshot files are hashed so local checkpoints and resumed runs stay auditable.
    if not has_model_weights(files):
        raise RuntimeError(f"No supported weights found at {path}")
    tok = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    config = transformers.GenerationConfig.from_pretrained(path) if (path / "generation_config.json").exists() else (
        transformers.GenerationConfig.from_model_config(transformers.AutoConfig.from_pretrained(path))
    )
    stop_ids = generation_stop_ids(config.eos_token_id, newline_ending_token_ids(tok))
    max_memory = {
        i: int(torch.cuda.mem_get_info(i)[0] * args.gpu_fraction)
        for i in range(torch.cuda.device_count())
    }
    max_memory["cpu"] = args.cpu_memory_gib * 1024**3
    prompt_token_counts = [len(tok.encode(row["prompt"], add_special_tokens=False))
                           for row in rows]
    identity = dict(
        archive=ARCHIVE_SHA, code=digest(Path(__file__)),
        checkpoint_lock=digest(HERE / "qwen3_8b_instruct_sha256.json"),
        input_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        model=model_id, revision=commit, files=files, eos_ids=stop_ids,
        total_input_tokens=sum(prompt_token_counts),
        mean_input_tokens=float(np.mean(prompt_token_counts)),
        max_new_tokens=args.max_new_tokens, precision="bfloat16", gpu_fraction=args.gpu_fraction,
        cpu_memory_gib=args.cpu_memory_gib,
        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        versions=dict(torch=torch.__version__, cuda=torch.version.cuda,
                      transformers=transformers.__version__, accelerate=accelerate.__version__),
        claim_eligible=False,
    )
    target = output / label
    writer = ChunkedOutput(target, identity, [row["row_id"] for row in rows], 24, True)
    if writer.remaining():
        model = transformers.AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map="auto", max_memory=max_memory,
            offload_folder=str(target / "offload"), local_files_only=True,
            low_cpu_mem_usage=True, use_safetensors=prefer_safetensors(files),
        ).eval()
        device = model.get_input_embeddings().weight.device
        if device.type == "meta":
            device = torch.device("cuda:0")
        for start in range(writer.completed_rows, len(rows), 24):
            batch_rows = rows[start:start + 24]
            batch = tok([row["prompt"] for row in batch_rows], return_tensors="pt",
                        padding=True, add_special_tokens=False).to(device)
            with torch.inference_mode():
                sequences = model.generate(
                    **batch, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
                    pad_token_id=tok.pad_token_id, eos_token_id=stop_ids, use_cache=True,
                )[:, batch.input_ids.shape[1]:].tolist()
            records = []
            for row, tokens in zip(batch_rows, sequences, strict=True):
                first_eos = next((i for i, token in enumerate(tokens) if token in stop_ids), None)
                tokens = tokens if first_eos is None else tokens[:first_eos + 1]
                records.append(dict(row_id=row["row_id"], ids=tokens,
                                    text=tok.decode(tokens, skip_special_tokens=True),
                                    budget_exhausted=(first_eos is None
                                                      and len(tokens) == args.max_new_tokens)))
            writer.write_chunk(records)
            print(f"{label} {writer.completed_rows}/{len(rows)}", flush=True)
        del model
        torch.cuda.empty_cache()
    writer.finish()


def read_records(output, label, rows):
    folder = output / label
    progress = json.loads((folder / "progress.json").read_text())
    if progress["identity"]["archive"] != ARCHIVE_SHA:
        raise ValueError(f"ToMi archive hash differs for {label}")
    expected_inputs = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    identity = progress["identity"]
    if identity.get("input_sha256", identity.get("inputs")) != expected_inputs:
        raise ValueError(f"ToMi input hash differs for {label}")
    writer = ChunkedOutput(folder, {k: v for k, v in identity.items()
                                    if k not in {"targets_sha256", "target_count", "chunk_size"}},
                           [r["row_id"] for r in rows], 24, True)
    if writer.completed_rows != len(rows):
        raise ValueError(f"Incomplete generation for {label}: {writer.completed_rows}/{len(rows)}")
    path = folder / "scores.jsonl"
    chunks = b"".join((folder / "chunks" / c["file"]).read_bytes() for c in writer.done)
    if chunks != path.read_bytes():
        raise ValueError(f"Merged scores differ from validated chunks for {label}")
    records = [json.loads(line) for line in chunks.splitlines()]
    if [r["row_id"] for r in records] != [r["row_id"] for r in rows]:
        raise ValueError(f"ToMi score row IDs differ for {label}")
    return records, dict(identity=identity, scores_sha256=digest(path),
                         progress_sha256=digest(folder / "progress.json"))


def analyze(stories, records_by_model, provenance):
    discordant = np.array([s["discordant"] for s in stories], dtype=bool)
    gold = np.stack([np.where(discordant, "initial", "current"),
                     np.full(len(stories), "current")], axis=1)
    mapped = {}
    budget = {}
    for model, records in records_by_model.items():
        mapped[model] = np.array([
            [
                map_answer(record["text"], story["names"]) or "unknown"
                for record in pair
            ]
            for story, pair in zip(stories, zip(records[::2], records[1::2], strict=True), strict=True)
        ])
        budget[model] = np.array([r.get("budget_exhausted") for r in records]).reshape(-1, 2)
    mapped["always_current"] = np.full_like(gold, "current")
    result = dict(evidence="exploratory", claim_eligible=False, provenance=provenance,
                  primary=dict(stratum="discordant", metric="both_people_correct"), strata={})
    for name, mask in (("discordant", discordant), ("concordant", ~discordant),
                       ("all", np.ones(len(stories), dtype=bool))):
        count = int(mask.sum())
        draws = np.random.default_rng(13118).integers(count, size=(10000, count))
        summary = dict(stories=count, models={}, comparisons={})
        successes = {}
        for model, answers in mapped.items():
            subset = answers[mask]
            known = subset != "unknown"
            hits = subset == gold[mask]
            favorable = hits | ~known
            successes[model] = {"both_people_correct": (hits.all(1), favorable.all(1)),
                                "question_accuracy": (hits.mean(1), favorable.mean(1))}
            subset_records = (
                [record for story_index in np.flatnonzero(mask)
                 for record in records_by_model[model][2 * story_index:2 * story_index + 2]]
                if model in records_by_model else []
            )
            summary["models"][model] = dict(
                both_people_correct=int(hits.all(1).sum()),
                correct_questions=int(hits.sum()), mapped_questions=int(known.sum()),
                same_answer_both=int((known.all(1) & (subset[:, 0] == subset[:, 1])).sum()),
                one_or_more_unknown=int((~known.all(1)).sum()),
                generated_tokens_total=(int(sum(len(r.get("ids", [])) for r in subset_records))
                                        if subset_records else None),
                generated_tokens_mean=(float(np.mean([len(r.get("ids", [])) for r in subset_records]))
                                       if subset_records else None),
                coverage=float(known.mean()), coverage_below_90=bool(known.mean() < .90),
                budget_exhausted_questions=(
                    int(budget[model][mask].sum()) if model in budget
                    and budget[model].dtype == bool else None
                ),
            )
        pairs = [(model, "always_current") for model in records_by_model]
        models = list(records_by_model)
        for left_index, left in enumerate(models):
            pairs.extend((left, right) for right in models[left_index + 1:])
        for left, right in pairs:
            section = summary["comparisons"][f"{left}_minus_{right}"] = {}
            for metric in successes[left]:
                lo_left, hi_left = successes[left][metric]
                lo_right, hi_right = successes[right][metric]
                gap = lo_left.astype(float) - lo_right
                lower, upper = np.quantile(gap[draws].mean(1), [.025, .975])
                section[metric] = dict(
                    gap_pp=float(100 * gap.mean()), ci95_pp=[100 * lower, 100 * upper],
                    interval_contains_zero=bool(lower <= 0 <= upper),
                    unknown_bounds_pp=[float(100 * (lo_left.astype(float) - hi_right).mean()),
                                       float(100 * (hi_left.astype(float) - lo_right).mean())],
                )
        result["strata"][name] = summary
    return result


def parse_models(values):
    models = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Model must use NAME=ORG/REPO[#REVISION]: {value}")
        label, spec = value.split("=", 1)
        model_id, marker, revision = spec.partition("#")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label) or not model_id:
            raise ValueError(f"Invalid model specification: {value}")
        models.append((label, model_id, revision if marker else "main"))
    if len({label for label, _, _ in models}) != len(models):
        raise ValueError("Model names must be unique")
    return models


def replay(archive_dir, archive, stories, rows):
    plan = json.loads((archive_dir / "run_plan.json").read_text())
    expected_plan = dict(archive_sha256=ARCHIVE_SHA, stories=len(stories),
                         discordant=sum(story["discordant"] for story in stories),
                         target_questions=len(rows), claim_eligible=False)
    if any(plan.get(key) != value for key, value in expected_plan.items()):
        raise ValueError("Archived run plan differs from the official replay inputs")
    models = parse_models([f"{m['name']}={m['model']}#{m['revision']}" for m in plan["models"]])
    if not models:
        raise ValueError("Archived run plan lists no models")
    records, provenance = {}, dict(archive_sha256=ARCHIVE_SHA)
    for label, model_id, _ in models:
        records[label], provenance[label] = read_records(archive_dir, label, rows)
        identity = provenance[label]["identity"]
        if (identity["model"] != model_id or identity["max_new_tokens"] != plan["max_new_tokens"]
                or identity["precision"] != "bfloat16" or identity["claim_eligible"] is not False):
            raise ValueError(f"Archived generation identity differs from the run plan for {label}")
    if provenance != json.loads((archive_dir / "provenance.json").read_text()):
        raise ValueError("Archived generations differ from the recorded provenance")
    report = analyze(stories, records, provenance)
    report["run_plan"] = plan
    report["replay"] = dict(source=str(archive_dir), archive=str(archive),
                            runner_sha256=digest(Path(__file__)))
    return report, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", metavar="NAME=ORG/REPO[#REVISION]")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu-fraction", type=float, default=.82)
    parser.add_argument("--cpu-memory-gib", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--source", choices=("auto", "huggingface", "modelscope"),
                        default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--analyze-only", type=Path, metavar="RUN_DIR",
                      help="Verify and replay a completed run offline in a new --output directory")
    args = parser.parse_args()
    if not 0 < args.gpu_fraction <= 1 or args.cpu_memory_gib <= 0 or args.max_new_tokens < 1:
        parser.error("GPU fraction, CPU memory, and generation budget must be positive")
    if args.analyze_only is not None:
        args.analyze_only = args.analyze_only.resolve()
        if args.output is None or args.model:
            parser.error("--analyze-only needs a new --output and reads models from RUN_DIR")
        if args.output.resolve().is_relative_to(args.analyze_only) or args.output.exists():
            parser.error("--output must be a new directory outside RUN_DIR")
    elif args.output is None:
        args.output = Path(f"runs/tomi_option_free_{args.max_new_tokens}tokens")

    archive = get_archive(args.archive, offline=args.analyze_only is not None)
    stories = parse_stories(archive)
    rows = [item for story in stories for item in story["inputs"]]
    if args.analyze_only is not None:
        report, provenance = replay(args.analyze_only, archive, stories, rows)
        report["environment"] = dict(python=sys.version, numpy=np.__version__)
        args.output.mkdir(parents=True)
        write_json(args.output / "analysis.json", report)
        write_json(args.output / "provenance.json", provenance)
        print(json.dumps(report, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    models = parse_models(args.model) if args.model else DEFAULT_MODELS
    plan = dict(
        archive=str(archive), archive_sha256=ARCHIVE_SHA,
        stories=len(stories), discordant=sum(s["discordant"] for s in stories),
        target_questions=len(rows),
        max_new_tokens=args.max_new_tokens,
        models=[dict(name=n, model=m, revision=r) for n, m, r in models],
        output=str(args.output.resolve()), claim_eligible=False,
    )
    write_json(args.output / "run_plan.json", plan)
    if args.preflight_only:
        print(json.dumps(plan, indent=2))
        return

    records = {}
    provenance = dict(archive_sha256=ARCHIVE_SHA)
    for label, model_id, revision in models:
        generate(label, model_id, revision, args.output, rows, args)
        records[label], provenance[label] = read_records(args.output, label, rows)
    report = analyze(stories, records, provenance)
    report["run_plan"] = plan
    report["environment"] = dict(python=sys.version, numpy=np.__version__)
    write_json(args.output / "analysis.json", report)
    write_json(args.output / "provenance.json", provenance)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
