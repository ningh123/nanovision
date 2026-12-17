# Parking Management pack

Two rule templates, no extra model stage (uses the main detector's vehicle
classes):

- `tpl.no_parking.v1` — vehicle dwell alarm for restricted zones (fire lane,
  hydrant, gate), auto-resolve after the vehicle leaves, escalates to
  critical after 5 minutes.
- `tpl.counting.v1` — metric-only tripwire counters
  (`counting.count_in/out/net`) for gate and lane volume.

Requires the `no_parking` and `counting` families. Counters flow into the
metrics subsystem (WS `metrics` messages + `/metrics` REST queries).
