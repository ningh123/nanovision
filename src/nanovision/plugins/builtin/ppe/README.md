# PPE Compliance (Helmet) pack

Second-stage PPE detector (`ppe` stage over `person` crops) plus the
`tpl.ppe_missing.v1` rule template: raises an alarm while a person inside the
zone lacks a helmet label.

The stage model ships as `custom:your_ppe_model.pt` — apply the pack with a
`model_path` (or set the file path in the UI) to point at your trained
weights. Until then the stage is configured but pending weights, and the
rule reports `runtime_blocked: stage_missing`.

Requires the `label_rule` family.
