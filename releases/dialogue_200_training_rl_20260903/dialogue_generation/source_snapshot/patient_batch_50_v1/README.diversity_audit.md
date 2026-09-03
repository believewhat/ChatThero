## Post-hoc diversity audit

`diversity_audit.py` is deliberately outside the generation runtime. It does not call an API, import the patient runner or scheduler, retry failed patients, or decide whether generation may continue. It reads the batch manifest and recursively discovers only `visit_N.sol_final.frozen.json` and `visit_N.memory.frozen.json` artifacts.

Run it after a batch (or against an incomplete batch for a progress snapshot):

```powershell
python .\diversity_audit.py `
  --manifest C:\path\to\patient_manifest.json `
  --output-dir C:\path\to\batch_outputs `
  --report-dir C:\path\to\batch_outputs
```

It writes `diversity_report.json` and `diversity_report.md`. The reports cover completion and missing artifacts; difficulty and 3/4/5/6-visit distributions; manifest profile-axis coverage and entropy; baseline and visit-level energy/engagement trajectories; treatment category, mechanism, activity, setting and plan-status concentration; smoking-state trajectories; Doctor/Patient response lengths and Patient hesitation, correction, objection and limited-acceptance markers; and cross-patient transcript n-gram/Jaccard reuse plus repeated turns and openings.

The tag and language measurements are descriptive proxies. Clinical interpretation and the final decision about whether diversity is sufficient remain a post-hoc human/model review, not a runtime gate.
