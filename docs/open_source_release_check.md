# Open-source release checks

## Check the exact snapshot being published

From the repository root:

```bash
python3 tools/check_public_snapshot.py            # tracked + unignored working files
python3 tools/check_public_snapshot.py --staged   # Git index
python3 tools/check_public_snapshot.py --ref HEAD # one committed tree
```

The check reports common private hostnames, machine paths, credentials and
symlinks pointing outside the checkout. It is a heuristic, not a complete
secret scan. It does not inspect binary payloads, hydrated LFS objects in a
commit, submodule contents, repository configuration or older commits. Keep
host-specific YAML, local environment overrides, and generated outputs out of
the published tree. Use arguments, environment variables, or local overrides
for datasets, weights, output locations, network interfaces and installed SDKs.
Repository-relative assets, explicit example placeholders, image-internal
paths and algorithm/configuration constants are not host-specific paths.

## Export a source snapshot

Use `git archive --format=tar HEAD -o ../holomotion.tar` from the reviewed
commit. The archive excludes maintainer-only tests via `export-ignore`.
Cloning, pushing a branch or copying a working tree bypasses that rule.
Verify the archive contents and scan the extracted files in a fresh Git
repository before publication.

## Before publishing

- Review package metadata under `pyproject.toml` and `holodeploy/` to ensure
  only team-approved public contacts and URLs are exposed. Review author and
  committer metadata if exporting existing history, and scan that history
  separately for deleted files, credentials, internal links and past assets.
- Audit the actual LFS files, submodule repositories and pinned revisions, and
  any model, container or dataset published separately. Confirm redistribution
  approval and notices for test motions, meshes, embedded dependencies, model
  weights and documentation media. Source-code licensing alone does not
  establish approval for these artifacts.
- Do not publish generated manifests, checkpoints, experiment logs, `outputs/`,
  or an archive containing `.git`. Inspect generated artifacts you do intend to
  publish: saved training configs, episode indices and provenance can include
  the machine paths used at runtime.
- Clone the candidate from a clean environment with public-only credentials and
  verify submodule and LFS hydration, documented setup, and preflight using
  supplied dataset and checkpoint paths. Separately validate the intended image
  with its no-action check; a Python or shell test is not a hardware test.
