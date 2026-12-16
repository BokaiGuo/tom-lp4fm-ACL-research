# ACL 2027 benchmark registry

- `registry.json` registers probe families, paths, conditions, and coverage.
- `SCHEMA.md` defines the benchmark and scoring contracts.

Validate the registry and inspect available commands with:

```bash
python scripts/acl2027_bench.py check
python scripts/acl2027_bench.py coverage
```

The current suite is exploratory and `claim_eligible: false`.
