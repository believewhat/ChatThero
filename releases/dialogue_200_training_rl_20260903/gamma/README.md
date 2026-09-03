# Gamma code snapshot

`chatbot_drug_training/` contains the selected SFT/DPO and dialogue-construction files from `/home/jwang/Project/chatbot_drug` on Gamma. It includes the main training entry points, shell launchers, DPO construction/merge scripts, dialogue runtime files, and DeepSpeed stage-2/stage-3 configurations.

`rl_custom/` contains the active custom GRPO/RL files from `/home/jwang/Project/rl`. Third-party `trl`, `verl`, `bitsandbytes`, AdaptThink checkouts, model outputs, and datasets are intentionally excluded because they are dependencies or generated artifacts rather than project-owned training logic.

Several scripts retain absolute Gamma paths and historical model names. They are source snapshots, so inspect and parameterize those paths before running on another host. The four files listed as transformed in `source_manifest.json` had embedded API credentials replaced with the `OPENAI_API_KEY` environment variable; no other source logic was changed during copying.
