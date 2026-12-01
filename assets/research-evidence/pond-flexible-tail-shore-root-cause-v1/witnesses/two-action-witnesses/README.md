# Two different requests at the latest fixed phase-8 decision

All six native swimmers recovered from the 4.0 s decision, the final chooser decision before their original clearance stop at 4.331–4.334 s. Every successful branch requested 6 mm/s and +8°/s for 0.8 s, then one different request for 0.8 s, then returned control to the original chooser through 180 s. The original evaluator scored the complete prefix and continuation from the original spawn.

| Owner | Depth | Second request at 4.8 s (mm/s, °/s) | Smallest certified gap | Maximum stall | Near-bank dwell |
| --- | ---: | --- | ---: | ---: | ---: |
| Forecast candidate | 72 mm | 6, −8 | 0.135 mm | 0 s | 7.84 s |
| Forecast candidate | 75 mm | 6, −8 | 0.154 mm | 0 s | 8.08 s |
| Forecast candidate | 80 mm | 6, −8 | 0.230 mm | 0 s | 8.16 s |
| Update 128 | 72 mm | 6, −4 | 0.135 mm | 6.40 s | 10.08 s |
| Update 128 | 75 mm | 6, 0 | 0.154 mm | 5.12 s | 9.68 s |
| Update 128 | 80 mm | 6, −4 | 0.230 mm | 6.78 s | 9.76 s |

The short screen also found 40-second witnesses for update 128 at 72 mm with a second request of −8°/s and at 75 mm with −4°/s. Both later exceeded the full evaluator's stall limit (17.16 and 10.44 s). All six passing cases completed 144,000 accepted substeps with zero guard stops and identical control-free baseline score tables. The above near-shore dwell remains below 15 s for these individual branches.

Eight native branches used 1,152,000 witness substeps and took 4.20 s total including baseline runs. The earlier single-request recoveries at 3.2 s are preserved. These new measurements establish successful two-request recoveries at 4.0 s for the same states.

[All eight attempts](attempts.csv) · [Run and checkpoint hashes](summary.json)

Reproduce by building the opt-in `shore_witness` target at `build/flexible-tail/shore-root-cause-v1/two-witness-build`, then running `node tools/pond-shoreline-diagnosis/verify-two-action-witnesses.mjs <new-output-directory>` with the captured fixed states and 40-second two-action matrix.
