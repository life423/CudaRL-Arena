# Matched moving-approach reward pilot

Compare with the [closed whole-rollout study](../pond-flexible-tail-sequence-ppo-v1/protocol.md).
Use a separate copy of its initial one-step chooser and optimizer, frozen motor 88,
identical environments, starting histories, seeds, 15 actions, T=0.5, 0.8 s cadence,
19.2 s credit window, terrain, reward scales and optimizer settings.

Change only eligibility for the existing tangent bonus. Moving approach worlds
can also earn it for transport along the contour during a request that stays
in the 20 mm band. Require the same 6 mm/s transport, alignment and safety
conditions. The +0.16/s ceiling stays fixed. No credit for issuing any particular
action. Interior practice is unchanged. Log the actual exposures by depth.

Run one fresh on-policy collection, 1,024 worlds x 24 decisions. Before any
optimizer step require an exact match to the frozen serial trace outside the
specified reward change, including the final world payload. Keep all evaluation
fixtures held out, including 75 mm approach_ccw. At most four whole-batch passes,
one paired actor/critic Adam step per pass. Stop at the first failed retention,
probability, numerical or KL check, on eligibility or after 900 seconds.

Use the original development gates at every step. Fixed interior 6/6,
approaches at least 17/18 with no new failed key, tangent 12/12, sampled
interior 12/12, sampled bank at least 35/36. Eligibility additionally requires
sampled improvement and sustained 15 s shoreline transport in both directions at
all three depths. The original publication gates remain in force. This runner
cannot publish, extend the study or start another collection.
