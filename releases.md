# Cutting OpenADMET Software Releases

Coordinated release workflow for the core OpenADMET software stack. All five repositories follow synchronized SemVer tags (`vX.Y.Z`) targeting `main` with GitHub's auto-generated release notes.

> **Safety rule:** Always follow the three-stage flow — **Dry-Run Summary → Draft Releases → Publish** — and wait for explicit user confirmation before creating drafts and again before publishing.

## Target Repositories (in release order)

| Order | Repository | Version mechanism | CI / Automation |
|-------|------------|-------------------|-----------------|
| 1 | `OpenADMET/openadmet-toolkit` | `versioningit` (from git tags) | `CI.yaml` |
| 2 | `OpenADMET/data-catalogs` | GitHub release tag only | None |
| 3 | `OpenADMET/optimus-prime` | GitHub release tag only | `validate-recipes.yaml` (tests recipes against `openadmet-models@main`) |
| 4 | `OpenADMET/openadmet-models` | `versioningit` (from git tags) | `CI.yaml`, `CI_integration.yaml`, `GPU_CI_integration.yaml`, `docker_deploy.yaml` |
| 5 | `OpenADMET/openadmet-demos` | GitHub release tag only | `ci.yaml`, optional manual `make_installer.yaml` |

Release `openadmet-demos` last because its `environment.yml` installs `openadmet-models@main` and `openadmet-toolkit@main` and may need environment pin updates or notebook reruns before tagging.

## Prerequisites

Verify `gh` CLI authentication and write access to the `OpenADMET` org before starting:

```bash
gh auth status
```

## Step 1 — Confirm Version and Scope

Before running any release commands, confirm with the user:

1. **Target version tag** — must use a `v` prefix (`vX.Y.Z`, e.g. `v0.4.0`, or `vX.Y.Z-alpha` for prereleases). The `v` prefix is required for consistency with prior releases (`v0.2.0`, `v0.3.0`) and `openadmet-demos`'s `make_installer.yaml` (`VERSION=${LATEST_TAG:1}`).
2. **Release type** — standard release or prerelease (`--prerelease`).
3. **Target branch** — defaults to `main` across all five repos.

Verify the requested tag does not already exist on any target repo:

```bash
for repo in openadmet-toolkit data-catalogs optimus-prime openadmet-models openadmet-demos; do
  gh release view "vX.Y.Z" --repo "OpenADMET/$repo" >/dev/null 2>&1 \
    && echo "CONFLICT: OpenADMET/$repo already has vX.Y.Z" \
    || echo "OK: OpenADMET/$repo"
done
```

Never overwrite an existing tag.

## Step 2 — Pre-Flight Audit & Dry-Run Summary

Inspect the current state of all five repositories before creating anything:

```bash
for repo in openadmet-toolkit data-catalogs optimus-prime openadmet-models openadmet-demos; do
  echo "=== OpenADMET/$repo ==="
  prev_tag=$(gh release list --repo "OpenADMET/$repo" --limit 1 --json tagName --jq '.[0].tagName')
  echo "Previous release: $prev_tag"
  gh api "repos/OpenADMET/$repo/compare/${prev_tag}...main" \
    --jq '"Commits ahead of " + "'"$prev_tag"'": " + (.ahead_by | tostring)'
  gh run list --repo "OpenADMET/$repo" --branch main --limit 3 \
    --json name,status,conclusion,createdAt
  gh pr list --repo "OpenADMET/$repo" --state open --limit 5 \
    --json number,title,author
done
```

### Repo-specific pre-flight checks

- **`optimus-prime`**: Check that `validate-recipes.yaml` has passed against the current `openadmet-models` `main`. If `openadmet-models` has newer commits than the last validation run, offer to trigger it first:
  ```bash
  gh workflow run validate-recipes.yaml --repo OpenADMET/optimus-prime
  ```
- **`openadmet-demos`**: Remind the user to check whether `environment.yml` dependency pins or walkthrough notebooks need updating/rerunning against the latest `openadmet-models` and `openadmet-toolkit` before cutting `openadmet-demos`.
- **Repos with 0 new commits**: Highlight any repo with `ahead_by == 0` since the previous release and ask whether to **skip** it or **still tag** it to keep the stack version synchronized.

### Present the dry-run summary

Show a table summarizing every repo before taking any write action:

| Repo | Previous Tag | Commits Since Prev | `main` CI Status | Open PRs | Proposed Action |
|------|--------------|--------------------|------------------|----------|-----------------|
| `openadmet-toolkit` | `v0.3.0` | … | … | … | Create draft `vX.Y.Z` |
| `data-catalogs` | `v0.3.0` | … | n/a | … | Create draft `vX.Y.Z` (or skip) |
| `optimus-prime` | `v0.3.0` | … | … | … | Create draft `vX.Y.Z` (or skip) |
| `openadmet-models` | `v0.3.0` | … | … | … | Create draft `vX.Y.Z` |
| `openadmet-demos` | `v0.3.0` | … | … | … | Create draft `vX.Y.Z` |

**Stop and ask for explicit user confirmation** on the target version and which repos to include before creating draft releases.

## Step 3 — Create Draft Releases

For each confirmed repository (in the release order above), create a **draft** release:

- **Repos with new commits (`ahead_by > 0`)**: use `--generate-notes`:
  ```bash
  gh release create "vX.Y.Z" \
    --repo "OpenADMET/<repo>" \
    --target main \
    --title "vX.Y.Z" \
    --generate-notes \
    --draft
  ```
- **Repos with 0 new commits (`ahead_by == 0`, synchronized stack release)**: do **not** use `--generate-notes` — when `main` points to the same commit as `<prev_tag>`, GitHub falls back to the release *before* `<prev_tag>` and duplicates the previous release's PRs. Pass explicit `--notes` instead:
  ```bash
  gh release create "vX.Y.Z" \
    --repo "OpenADMET/<repo>" \
    --target main \
    --title "vX.Y.Z" \
    --notes "Synchronized \`vX.Y.Z\` OpenADMET stack release — no changes since \`<prev_tag>\`.

  **Full Changelog**: https://github.com/OpenADMET/<repo>/compare/<prev_tag>...vX.Y.Z" \
    --draft
  ```

Add `--prerelease` if cutting a prerelease.

After creating all drafts, print each draft's URL and generated notes so the user can review (and optionally edit notes, e.g. to trim `pre-commit-ci` bot entries or add release highlights):

```bash
for repo in <confirmed_repos>; do
  echo "=== OpenADMET/$repo ==="
  gh release view "vX.Y.Z" --repo "OpenADMET/$repo" --json url,body --jq '.url + "\n" + .body'
done
```

**Stop and ask for explicit user confirmation** before publishing the drafts.

## Step 4 — Publish Releases

Once the user approves the drafts, publish them in order:

```bash
for repo in <confirmed_repos>; do
  gh release edit "vX.Y.Z" \
    --repo "OpenADMET/$repo" \
    --draft=false
done
```

Publishing creates the `vX.Y.Z` git tag on `main` (used by `versioningit` in `openadmet-toolkit` and `openadmet-models`, and triggers Zenodo archival where configured).

## Step 5 — Post-Release Verification

Verify that every release is live (not a draft) and report the published URLs:

```bash
for repo in <confirmed_repos>; do
  gh release view "vX.Y.Z" --repo "OpenADMET/$repo" \
    --json tagName,isDraft,isPrerelease,publishedAt,url
done
```

### Optional follow-up: `openadmet-demos` single-file installers

`openadmet-demos` has a manual `make_installer.yaml` workflow (documented in its `MAINTAINER.md`) that builds macOS and Linux `OpenADMETForge` installers. Prior releases such as `v0.3.0` did not attach installers — only trigger it if the user explicitly asks:

```bash
gh workflow run make_installer.yaml --repo OpenADMET/openadmet-demos --ref "vX.Y.Z"
```

## Common Mistakes

- **Publishing without drafting first**: Always create `--draft` releases and let the user review the generated notes and URLs before running `gh release edit --draft=false`.
- **Missing `v` prefix**: Use `v0.4.0`, not `0.4.0`.
- **Releasing `openadmet-demos` too early**: Cut `openadmet-toolkit` and `openadmet-models` first so any environment or notebook updates in `openadmet-demos` reflect the final code.
- **Ignoring stale `optimus-prime` recipe validation**: Verify `validate-recipes.yaml` passes against the current `openadmet-models` `main` before tagging.
- **No-change repos**: Never silently skip or silently tag a repo with 0 commits — surface it in the dry-run summary and let the user decide. If tagging a 0-commit repo, use explicit `--notes` instead of `--generate-notes` so GitHub does not duplicate the prior release's PRs.
