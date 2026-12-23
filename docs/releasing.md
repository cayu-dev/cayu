# Releasing Cayu

Publish releases from `cayu-dev/cayu` after the release commit passes validation.
Only public `v*` tag pushes publish. Leave PR merges and release tags to a maintainer.

Release notes are edited only during release preparation. Ordinary PRs leave
`docs/release-notes.md` unchanged and record user-visible changes, breaking changes,
and upgrade steps in their descriptions. Curate the release notes from the merged
PRs since the previous release; do not rely on an accumulated `Unreleased` section.

1. Choose an unused version. Update `pyproject.toml`, `src/cayu/_version.py`,
   `uv.lock`, and `dashboard/src/lib/release-metadata.ts`. Add one short,
   matching, non-empty `## vX.Y.Z` section to `docs/release-notes.md`. Start it
   with an upgrade summary paragraph that begins with `Upgrade:`, and give it a
   `### Breaking changes` heading that says "None." when nothing breaks. See the
   [stability policy](stability.md#release-notes-format) for the format and for
   when a release must be a minor rather than a patch. The upgrade summary says
   which earlier release a deploy can be rolled back to by redeploying it. For a
   minor release, set `ROLLBACK_RELEASE` and `ROLLBACK_REVISION` in
   `src/cayu/storage/migrations.py` to the previous minor line and the newest
   storage revision it shipped.
2. Regenerate versioned assets:

   ```bash
   uv sync --extra dev --extra server --extra browser
   uv run python scripts/generate_sidecar_manifest.py
   cd dashboard
   npm ci
   CAYU_PYTHON=../.venv/bin/python npm run generate:api
   npm run build:package
   npm run build:parts -- ../src/cayu/data/dashboard_parts
   cd ..
   uv run python scripts/build_dashboard_source_bundle.py
   ```

3. Open a non-draft PR from a same-repository `release/*` branch to `main` in
   the private mirror. These release PRs force every CI gate, run the all-store
   Python matrix on exclusive workers, run full qualification, and verify
   immutable release notes, version reuse, model-catalog freshness, and extraction
   of the current version's GitHub release notes.
   Ordinary PRs retain the smaller validation scope. Publication and remote tag
   provenance checks still require the actual release tag; PR validation never
   publishes to PyPI or creates a GitHub release.

   Pass CI, `qualification.yml`, and
   `uv run python -m maintenance.model_catalog.check` on the release commit.
   Check note integrity with
   `uv run python scripts/verify_release_state.py --notes docs/release-notes.md`
   before tagging. It also rejects `## Unreleased` or any release section newer
   than `v0.11.4` that lacks the upgrade summary or the `### Breaking changes`
   heading; publication runs the same check on the tagged release.
   Pushes to `main` start CI; other branch pushes use the PR or
   `workflow_dispatch`. Main pushes do not cancel full-store manual runs.
4. Sync the approved commit to the public repo and push its matching `vX.Y.Z`
   tag. Verify the tag and commit before approving the `pypi` deployment.
5. Confirm PyPI and GitHub publication, then install `cayu==X.Y.Z` in a clean
   environment and check `cayu version`.

Publication requires the existing PyPI trusted publisher
(`cayu-dev/cayu`, `ci.yml`, environment `pypi`), a required reviewer with
self-approval disabled, and a `v*` tag ruleset blocking updates, deletion, and
non-fast-forward changes. Enable `PYPI_PUBLISH_ENABLED=true` only after these
controls are set. The workflow publishes the artifacts it tested and uses the
matching release-note section verbatim.

Never reuse a published version, move its tag, or edit its tagged release notes.
If PyPI succeeds but GitHub release creation fails, rerun only the failed job.
Leave release notes unchanged until preparation of the next release.

The scheduled/manual `Main scaffold against latest release` workflow generates a
project from `main` and runs its tests against the latest PyPI Cayu in an isolated
environment. It reports scaffold/release drift without gating publication: new
scaffold APIs can make it fail until their matching release is published. For a
release that isn't a prerelease, CI's `Check main's scaffold against the release` job
dispatches it on the released version, so the failure clears with the release: in the
public repository once the GitHub release exists, and in the private mirror when the
release tag is pushed there. Push the tag to the private mirror only after PyPI has the
release, because the check waits about five minutes for the version.

CI retains the shared wheel and source archives for three days so package checks,
approval, and publication consume the same bytes. Complete approval within that
window or rebuild and revalidate the release. Routine test and MCP diagnostics
stay in job logs; CI does not upload separate diagnostic artifacts.
