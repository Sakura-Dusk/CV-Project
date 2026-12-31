# Checkpoints

`pushany/latest/best.pt` is the only active checkpoint used by the current
PushT and PushAny visualizers. It now contains the full-200-epoch small model
selected at its best validation epoch.

Older internal checkpoints are kept under `archive/checkpoints/` for
comparison only. External baseline weights are kept outside the active
checkpoint path and are ignored by Git.
