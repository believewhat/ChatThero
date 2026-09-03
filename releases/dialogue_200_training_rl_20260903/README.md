# Dialogue-200, generation, Gamma training, and RL snapshot

This release combines four independently traceable components:

1. `data/dialogues_200/`: a deterministic patient-level sample of 200 complete longitudinal dialogues from the validated 1,493-patient corpus.
2. `dialogue_generation/`: the non-Azure V11 source-generation and final-rephrase code path used by the recent local batches.
3. `gamma/chatbot_drug_training/`: the selected ChatThero/chatbot-drug training and data-construction code copied from Gamma.
4. `gamma/rl_custom/`: the custom GRPO/RL files copied from Gamma.

## Dialogue sample

- Sampling unit: one complete patient, including every finalized visit.
- Eligible population: 1,493 complete patients.
- Fixed seed: `20260903`.
- Selection algorithm: sort by `SHA-256(seed + NUL + patient_id)` and take the first 200.
- Result: 200 patients and 926 visits.
- Difficulty distribution: 25 easy, 74 medium, and 101 hard.
- Profiles: `data/dialogues_200/patient_profiles_200.jsonl`.
- Full provenance and per-file hashes: `data/dialogues_200/selection_manifest.json`.

Run `python tools/verify_release.py` from this directory to verify counts, patient/profile correspondence, hashes, secret patterns, and GitHub's per-file size constraint. Rebuild the same sample with `tools/extract_patient_sample.py` and the source corpus path.

## Security and scope

No API key is included. Four Gamma source files contained embedded credentials; the release copies were changed only to read `OPENAI_API_KEY` from the environment. `gamma/source_manifest.json` records both the original Gamma hashes and the released hashes, as well as every transformed file.

The Gamma snapshot intentionally excludes models, caches, datasets, logs, plots, training outputs, virtual environments, and third-party framework checkouts. Some historical scripts still contain machine-specific data or model paths; review those paths before execution.

These are synthetic or source-grounded research artifacts, not medical advice and not a substitute for clinical review.
