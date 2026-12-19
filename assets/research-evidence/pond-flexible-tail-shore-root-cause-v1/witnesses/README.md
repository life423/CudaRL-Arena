# Native 180-second recovery witnesses

Both frozen choosers had an alternative that passed the original individual shoreline swim from every physically stopped starting condition. The 26 results count policy and fixture pairs. There are six fixed stops for each policy, five unseen stops for update 128 and nine unseen stops for the forecast candidate. An intervention temporarily changes a request, so these passes establish recoverability with motor 88. The autonomous scores of both choosers remain the original scores.

A subsequent [two-decision test](two-action-witnesses/README.md) moved the latest verified recovery for fixed phase 8 to **4.0 s** at all three depths for both owners. The table below describes the original constant-request search. A separate [stall test](stall-witnesses/README.md) recovered both additional unseen update-128 cases that finished but exceeded 8.14 s.

| Source | Physical stops reproduced | Recovered to 180 s | Latest tested recovery |
| --- | ---: | ---: | --- |
| Fixed north-bank starts, update 128 | 6 | 6 | 3.2 s at all three depths and both directions |
| Fixed north-bank starts, forecast candidate | 6 | 6 | 3.2 s at all three depths and both directions |
| Unseen starts, update 128 | 5 | 5 | 2.4–4.8 s after spawn |
| Unseen starts, forecast candidate | 9 | 9 | 2.4–118.4 s after spawn |

[Per-start results](witnesses.csv) give the natural stop time, the latest sampled decision, the latest successful decision and the measured full-horizon movement. Actions 0–4 request 6 mm/s, 5–9 request 8 mm/s and 10–14 request 12 mm/s. Within each speed band the signed course rates are −8, −4, 0, +4 and +8 degrees/s. All twelve fixed cases required only one 0.8-second intervention. Three slow-developing unseen candidate failures had their latest successful intervention at 55.2, 76.8 or 118.4 s. The corresponding natural stops occurred at 62.5775, 80.74125 and 127.835 s.

## Measurement

The independent native CPU replay of all 15 requests supplies the 40 s screening results. The 180 s runner selects continuations using the original owner after one request held for 0.8, 2.4 or 8 s. Plans are fixed before running any full-horizon witness. They prioritize the latest sampled state, then the shortest intervention, then highest 40 s endpoint clearance, then lowest action number. At most 45 branches per fixture are eligible, with room reserved for earlier states. The runner stops on the first confirmed individual pass.

Each replay runs from the original spawn. Its unmodified baseline produced identical start and result CSV hashes for all 17 applicable owner/depth/seed groups. At the handoff the runner compares the native body, motion history, actuator targets, applied offset, full chooser input, clock and greedy action with the stored decision. It uses the original motion, posture, depth, visitation and physical clearance gates and the 407-control maximum stall. All successful branches completed 144,000 accepted substeps. The longest stall on a passing branch was 300 controls (6.00 s). The narrowest recorded positive gap was 0.000262851 mm.

Of the 30 full-horizon alternatives tested, 26 passed. Three completed the swim but exceeded the stall limit. One later tripped the clearance guard. Every successful individual witness came from the latest sampled decision that had a surviving 40-second native continuation among the tested requests and durations. Untested sequences and times between sampled decisions leave the exact physical point of no return open. The aggregate sustained near-bank criterion, four 30-minute exploration swims and publication checks are separate.

- [All 30 full-horizon attempts](attempts.csv)
- [Start, fixture and unchanged baseline hashes](baseline-bindings.csv)
- [Execution time, substeps and model hashes](summary.json)

From the worktree, build the opt-in `shore_witness` target in the diagnostic qualification build and run `node tools/pond-shoreline-diagnosis/verify-witnesses.mjs <fresh-output-directory>` after the CPU fork matrices and captured decision fixtures exist. The 10.62 s timer covers the successful diagnostic runner, including its baseline replays and output. It excludes compilation, the separate 40 s screening and an initial runner-wrapper failure. The earlier wrapper treated the fixed suite's expected failure exit as an infrastructure failure; its partial output was kept in the separate build directory `witnesses`. The corrected runner used `witnesses-native` and the native CPU short-horizon matrices.
