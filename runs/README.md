# Run inputs

This directory contains immutable probe sets, manifests, run banks, and other
inputs needed by experiment scripts.

- Treat dated run directories as append-only.
- Do not place model weights, caches, offload directories, or virtual
  environments here.
- A run appearing in Git does not make it confirmatory or claim-eligible; use
  its manifest and corresponding protocol for evidence status.
