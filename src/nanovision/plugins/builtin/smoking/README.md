# Smoking Detection pack

Second-stage smoke detector (`smoke` stage over `person` crops) plus the
`tpl.smoking.v1` rule template: forbid-style label rule raising an alarm
while anyone in the zone carries `cigarette`/`smoke` labels.

The stage model ships as `custom:your_smoke_model.pt` — apply the pack with a
`model_path` (or set the file path in the UI) to point at your trained
weights. Until then the stage is configured but pending weights.

Requires the `label_rule` family.
