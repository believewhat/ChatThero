# Patient Batch 50 v1

This isolated branch runs exactly 50 manifest-bound simulated patients without importing or modifying the frozen Visit1, Visit23, or Visit45 Python branches. Their locked prompt lineage is recorded in `frozen_inputs/source_prompt_registry.json`.

## Clinical call sequence

Each patient is serial. Every visit has exactly four logical model calls:

1. Luna completes the full Patient-first assessment.
2. Luna completes formulation and treatment planning.
3. Sol performs the single whole-visit rephrase.
4. Luna writes cumulative memory after the final visit is frozen.

Easy patients receive 3 visits (12 calls), medium patients 4 visits (16 calls), and hard patients a seeded random 5 or 6 visits (20 or 24 calls). There is no intermediate Sol, clinical repair, automatic retry, word/exchange cap, lexical gate, empathy gate, or empty-turn gate. The treatment library is positive advisory context; Luna makes the clinical choice after assessment.

The raw model response is always preserved in its call file. Pipeline-owned schema, patient/profile/visit, and predecessor identities are placed mechanically in a derived envelope which records the raw-response SHA. This identity operation does not alter human clinical fields.

## Manifest and exact preflight

`patient_manifest.placeholder.json` demonstrates the generic 50-row interface but is deliberately not runnable. The frozen real cohort is `work/implementation/experiments/batch50_real_profile_manifest_v1/frozen_inputs/batch_manifest.json`; the runtime code lock covers that manifest and all 50 authority files.

Every manifest row supplies a unique patient/profile identity, a profile-derived difficulty score, a frozen profile-conditioned random difficulty/visit assignment, `runnable: true`, and `authority_binding: {path, bytes, sha256}`. Each authority uses schema `chatthero.patient_batch.patient_authority.v1` and contains a contiguous `visits` object through Visit 3 to 6.

Profile and interval facts remain Patient-private during assessment. Only the current visit's energy/engagement, clinical nicotine evidence, current status, and interval facts are sent; future trajectory, admission/audit metadata, source paths, hashes, and handles are withheld. Treatment options, objections, revisions, ledgers, formulation guidance, and end-state guidance are passed only after assessment.

Before generation, `plan` reports exact patient, visit, Luna-call, Sol-call, total-call, and estimated USD totals. The estimate uses manifest-supplied assumptions of $0.027 per Luna call and $0.285 per Sol call, calibrated from 53 prior calls with a Visit5/6 growth margin. It is reported, not used as a budget rejection threshold.

The locked real plan contains 15 easy, 20 medium, and 15 hard patients. It has 15/20/11/4 patients with 3/4/5/6 visits: exactly 204 visits, 612 Luna calls, 204 Sol calls, 816 total model calls, and an estimated cost of $74.664 (about $74.70). The scheduler recomputes and cross-checks these values before generation.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File work\implementation\experiments\patient_batch_50_v1\run_batch_secure.ps1 `
  -Command plan `
  -Manifest work\implementation\experiments\batch50_real_profile_manifest_v1\frozen_inputs\batch_manifest.json `
  -OutputRoot work\patient_batch_50_outputs_v1 `
  -MaxConcurrency 10
```

Inspect `batch_plan.json`, then explicitly run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File work\implementation\experiments\patient_batch_50_v1\run_batch_secure.ps1 `
  -Command run `
  -Manifest work\implementation\experiments\batch50_real_profile_manifest_v1\frozen_inputs\batch_manifest.json `
  -OutputRoot work\patient_batch_50_outputs_v1 `
  -MaxConcurrency 10 `
  -TimeoutSeconds 900
```

No API call is made by `plan` or `status`. `run` decrypts the local DPAPI key once, exposes it only through the process environment, launches at most ten patient subprocesses, then clears it.

## Resume and failure isolation

Every patient owns `patients/<patient_id>/`. A visit counts as completed only when its four call rows, frozen final/commit, frozen memory/commit, and self-signed visit checkpoint verify. Resume reconstructs the predecessor chain and skips completed visits, so their paid calls are never repeated.

If an interruption leaves 1 to 3 calls of a visit, the runner stops for manual review and never resends them automatically. A failed or previously running patient is marked failed/manual-review and is not automatically relaunched. Other patients continue. Only pending patients are launched on a later invocation. A patient execution lock prevents two schedulers from running the same patient concurrently.

The accepted logical chain is always four calls per visit. A network timeout cannot prove whether a remote service processed a request, so uncertain partial attempts remain isolated for operator review rather than being hidden by a retry.

## Tests

The tests use fake clients and make no API calls:

```powershell
python work\implementation\experiments\patient_batch_50_v1\test_batch.py -v
python work\implementation\experiments\patient_batch_50_v1\test_diversity.py -v
python -m py_compile work\implementation\experiments\patient_batch_50_v1\core.py work\implementation\experiments\patient_batch_50_v1\patient_runner.py work\implementation\experiments\patient_batch_50_v1\scheduler.py work\implementation\experiments\patient_batch_50_v1\diversity_audit.py
```

The runtime tests prove 3- and 6-visit complete chains, one Sol per visit, checkpoint resume without repeated calls, hard stop on a partial paid prefix, profile-private differentiation without future leakage, deterministic costed planning, ten-patient concurrency, failure isolation, and no automatic relaunch of completed or failed patients. The diversity audit is post-hoc and read-only; it is never imported by the generation runtime and never gates acceptance.
