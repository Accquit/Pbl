# TourAI credential rotation and Git history remediation

Status: checklist prepared; no credential was opened, printed, changed, or tested, and no Git history was rewritten.

## Finding from the prior audit

The credential that requires rotation is the Google Gemini key supplied as `GEMINI_API_KEY`. The prior repository-history scan found it in commit `6a785946` in historical backend scripts (`backend/run_backend.py`, `backend/list_models.py`, `backend/test_gem.py`, and `backend/test_gem2.py`). The credential value is intentionally omitted here. A key found in Git history must be considered compromised even if it was later removed from the working tree.

Current ignore checks confirmed that `backend/.env`, `backend/.env.local`, `frontend/.env`, and `frontend/.env.local` are excluded by their respective `.gitignore` files. The allow-listed `.env.example` files remain visible to Git as intended. Neither `backend/.env` nor `frontend/.env` is tracked. The protected `backend/.env` was not accessed.

## Rotation checklist

- [ ] In the Google account or project that issued the key, revoke the exposed Gemini key. Do this before any history rewrite.
- [ ] Create a replacement key with the narrowest available restrictions and quota. Record its owner and intended project in the secret manager, not in Git or a report.
- [ ] Put the replacement in the approved secret store or local ignored environment file. Do not paste it into terminal commands, logs, screenshots, issue text, or chat.
- [ ] Restart the backend process that reads the key. Confirm presence without displaying the value; perform a live request only after quota and account access are confirmed.
- [ ] Confirm application logs and error responses do not include request headers, key material, or full provider exceptions.
- [ ] Run a redacted scan of the current tree and all reachable refs after rotation. Report file paths and commit IDs only; never print matching values.
- [ ] Confirm both environment files remain ignored and untracked after local setup. Keep `.env.example` placeholder-only.

## Git history remediation checklist — coordinated, not yet authorized or run

- [ ] Coordinate a maintenance window with the repository owner and every contributor. Freeze pushes and merges while refs are rewritten.
- [ ] Make an encrypted, access-controlled mirror backup of all local and remote refs outside the shared working tree. Preserve the current uncommitted work separately; do not use reset, clean, or checkout operations to clear it.
- [ ] Agree whether to remove the historical files, replace the credential-bearing lines, or both. Use a vetted history-rewrite tool such as `git filter-repo`; do not rewrite only the current branch if other refs contain the secret.
- [ ] Rewrite every affected branch and tag, verify the key pattern is absent from every reachable commit without displaying matches, and check that the replacement credential was never committed.
- [ ] Force-push the rewritten refs during the window. Ask contributors to re-clone or carefully reset to the rewritten refs; old clones and forks still contain the exposed value.
- [ ] Review hosting-provider caches, pull-request refs, CI logs/artifacts, package artifacts, backups, and forks. Git rewriting cannot recall copies outside the rewritten repository.
- [ ] Keep the revoked key revoked, then document completion date, refs rewritten, verification method, and any remaining copies without recording the credential.

## Repository state to preserve

The working tree has existing unrelated modifications. In particular, preserve the modified `backend_log.txt` and untracked `backend/nlp/confusion_matrix.png`. No history rewrite, cleanup, staging, or commit was performed as part of this checklist.
