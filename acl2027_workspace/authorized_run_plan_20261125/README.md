# Completing the authorization drafts

1. Run `python scripts/build_acl2027_r5_olmo_panel_freeze_bundle.py --check` and confirm `stale` is empty.
2. Register `acl2027_workspace/r5_olmo_panel_freeze_bundle_20261122.json` externally. Its sha256 must equal
   `external_timestamp.artifact_sha256` in both drafts: `22f5c19029b28db2355918617e1c82758e0ade8196bda31bc4e84d1f96133dca`.
3. In each draft, fill in `external_timestamp.uri` (https) and `timestamp`, set
   `verified` to true once the registration is public, and fill in `authorized_by`.
4. Set `status` to `externally_timestamped_execution_authorized` and
   `scoring_authorized` to true. Save as `authorization_primary_panel.json` and
   `authorization_olmo_panel.json` next to the drafts.
5. Run `python scripts/plan_acl2027_authorized_runs.py check`.

If any bank, the contract, or the freeze bundle changes after this, regenerate
the drafts: every hash above changes with them.
