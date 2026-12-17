# Footfall Analytics pack

Three metric-only rule templates for visitor analytics (no alarms, no extra
model stage):

- `tpl.counting.v1` — tripwire in/out/net counters at an entrance.
- `tpl.zone_count.v1` — live occupancy gauges (zone.count, per-class counts).
- `tpl.hotspot.v1` — usage heatmap (hotspot.cells, hotspot.peak).

Requires the `counting`, `zone_count` and `hotspot` families. All metrics flow
into the metrics subsystem (WS `metrics` messages + `/metrics` REST queries).
