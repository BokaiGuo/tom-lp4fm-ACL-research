# Research-side reproducibility lock protocol

Date frozen: 2026-10-08.  Scope: research artifacts only; manuscript and
submission package remain unchanged.

## Reviewer gap

The existing package records stimulus algorithms, counts, model labels, and
statistical units, but those descriptions do not freeze the executing software,
CUDA/driver stack, physical GPU, exact local model files, and final evidence
inputs in one machine-readable object.

## Closure object

`scripts/build_research_environment_lock.py` writes:

1. exact versions of the Python packages imported by the scoring, analysis,
   plotting, and test paths;
2. Python, operating-system, libc, CUDA-runtime, driver, GPU UUID, memory, and
   compute-capability metadata;
3. byte sizes and SHA-256 hashes for every declared dataset, model shard,
   tokenizer/configuration file, score table, verdict, and command log; and
4. a minimal exact-version requirements file for the declared Python stack.

The artifact list is explicit rather than a recursive snapshot.  It must cover
the final FANToM semantic-demand evidence and the cross-model generation bridge
once those runs finish.  Large model shards are hashed in full; a configuration
or model name alone is not accepted as a weight identity.

## Boundary

This lock makes the completed local evidence auditable and pins the environment
that produced it.  It does not promise that all packages have binary wheels on
future platforms, redistribute licensed model weights, or replace the official
FANToM license and data provenance.  Human validation of construction purity
remains unperformed and must not be inferred from this artifact.
