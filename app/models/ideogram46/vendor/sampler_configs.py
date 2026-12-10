"""Named sampler configurations for Ideogram 4.6 dev inference."""

from __future__ import annotations

from .scheduler import CfgFreeSamplerParameters

# Ideogram 4.6 dev runs CFG-free in 12 steps, so its only preset carries no guidance
# schedule.
PRESETS_4_6: dict[str, CfgFreeSamplerParameters] = {
  "V4_6_TURBO_12": CfgFreeSamplerParameters(
    num_steps=12, mu=1.25, std=2.25, alpha=0.25
  ),
}
