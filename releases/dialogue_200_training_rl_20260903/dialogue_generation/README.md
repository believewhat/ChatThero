# Dialogue-generation source snapshot

This is the old non-Azure branch requested for the recent production batches. The effective path was:

1. `patient_batch_300_v11_oldcode_20260827/run_batch.py` selected the batch and set concurrency.
2. `patient_batch_100_v11_restored_20260821/run_restored_v11.py` orchestrated source generation and final V11 rephrase.
3. `patient_batch_50_v1/` generated the source visits.
4. `patient_batch_50_multi_agent_longitudinal_v11/longitudinal_v10.py` performed longitudinal V11 generation/rephrase.
5. `patient_batch_20_mi_v1_v2_v8/generate_batch.py` and `patient_hard_longitudinal_v7/generate_visits_1_2.py` supplied imported utility code used by that V11 module.

The model identifiers in the source are preserved: `gpt-5.6-luna` and `gpt-5.6-sol`. This snapshot does not use the later Azure-configurable branch.

The files are grouped by their original experiment-directory names under `source_snapshot/` and retain their historical workspace layout assumptions. To execute them, place those directories under `work/implementation/experiments/` in the workspace root expected by the runner, provide the required patient authority/input files, and set `OPENAI_API_KEY` in the environment. API keys are never stored in this release.

See `source_manifest.json` for file hashes and original workspace paths.
