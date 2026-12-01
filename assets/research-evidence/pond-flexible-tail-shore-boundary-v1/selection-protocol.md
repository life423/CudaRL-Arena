# Shoreline chooser selection and generalization

Freeze these rules before examining new checkpoints. Motor 88 and the three-depth update-128 actor are the protected references. All swimmers run their own greedy chooser against native physics. Never reset a failed case.

## Independent selection

Score the parent and every eighth update through 128 on identical, seeded positions and headings at 72, 75, and 80 mm. Seed 0x71EA2026 is reserved for selection. At each depth use two 15-minute uninterrupted interior swims, one initially resting and one moving. Also run two oblique incoming approaches with 125–185 mm measured transport runway, two near-tangent entries traveling opposite directions, and two gently inward entries starting near the bank. Each bank swim lasts 180 seconds. Generate the azimuth, initial heading offset, setback and phase independently of training. Native whole-body clearance must remain positive. Apply the existing swim, tilt, depth, coverage and 407-control maximum-stall gates.

Rank trained candidates lexicographically by number of safe 15-minute finishes, number retaining the parent's individual safe interior cell counts, number of safe shoreline finishes, number of tangent and inward starts finishing safely with a measured return to open water, minimum individual safe coverage relative to the parent, total safe interior cells, then earlier update. Record all scores including failures. The parent supplies baselines and cannot win. Freeze exactly one candidate by hash before opening any final results.

## Final tests

Run the established navigation suite, 24 three-depth bank starts and four 30-minute swims on the selected actor even if selection was imperfect. Keep the 30-minute individual coverage floors of 185, 195, 218 and 201 cells, all native stall limits, and existing shoreline finish, time and arc requirements. Also test previously reserved seeds 0xB03D2026 and 0x2C6A2026 with the six bank starts at each depth (36). Compare with the parent from identical initial states. Report both directions separately. A qualified near-bank exit clears at least 30 mm of whole-body clearance for two continuous seconds while moving at least 6 mm/s, after entering the 20 mm band. Report the largest uninterrupted directional shoreline arc and the first exit. Final seeded physical finishes and matched tangent/inward exits must also be retained or improved versus the parent. Each depth must demonstrate exits from both tangent directions across the two seeds. No perimeter distance reward is introduced.

For each official 30-minute swimmer that satisfies its individual gates, extend through 60 and 120 minutes from the same continuous native trajectory. The parent is eligible on all four. Stop each trajectory at the first failed stage or physical stop. The swimmer keeps its original individual coverage floor and all physical and stall requirements throughout. These durations give empirical survival bounds.
