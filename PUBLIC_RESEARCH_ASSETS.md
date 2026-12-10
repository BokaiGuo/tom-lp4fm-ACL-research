# Public research assets

This repository now includes shareable COLING 2027 and ACL 2027 source,
research workspaces, manifests, run records, derived experiment outputs,
annotation materials, and licensed third-party benchmark snapshots.

## Evidence and annotation status

- ACL design and scoring protocols are research plans; they are not evidence
  of completed preregistration or confirmation.
- `acl2027_workspace/shared_data/` contains explicitly mock/synthetic
  activation fixtures. They are for serialization and pipeline checks only,
  not empirical model activations.
- The ACL annotation packet contains blank sheets; genuine human annotation
  and adjudication have not been completed.
- The COLING natural-candidate annotation files named `agent_draft` are
  agent-generated drafts, not human labels or validation.
- The linguistic-validity packet has zero complete human annotator sheets.
  Its separate reviewer-agent audit must not be described as human validation.

## Large files

Large generated COLING/ACL results and run banks use Git LFS. Install Git LFS,
then clone this repository normally to retrieve the tracked objects. The
included activations were generated for the project’s controlled experiments;
they are not model weights.

## Third-party assets

See [`third_party/benchmarks/README.md`](third_party/benchmarks/README.md) for
the included upstream snapshots and license boundaries. Hi-ToM data are not
redistributed because the checked-out upstream snapshot had no license or
redistribution grant.

The repository does not include model weights, virtual environments, caches,
credentials, reviewer identities, or unlicensed/non-redistributable raw
benchmark data.
