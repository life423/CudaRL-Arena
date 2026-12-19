# Shoreline learning with frozen motor 88

The selected chooser (+88 updates from the three-depth +128 parent) finished **20/24** dedicated bank swims and **1/4** standard 30-minute swims. The parent finished **18/24** and **4/4**. The separate candidate failed publication. The installed Godot pair remains appended-16 and motor 88. [Frozen checkpoint identity](training/selected.json) · [Evaluation](evaluation/)

## Why 12 seconds?

Commit [f24b74c](https://github.com/life423/CudaRL-Arena/commit/f24b74cb1f2a5e98e8f3d6d625e2473f655a1ccb) introduced the rate chooser's linear penalty. It gives warning before a clearance stop and scales from zero at 12 seconds to −0.10/s at an imminent loss. I found no motor-based derivation for the number in that commit or its training protocols. The reliable-turn study carried forward the existing reward. The bank observation itself has a separate 30-second time scale. The chooser can act every 0.8 seconds, including before a penalty appears. [Inherited reward protocol](../../../tools/pond-flexible-tail-chooser/RELIABLE_TURNS_PROTOCOL.md)

In the earlier frozen physical comparison, actual speed at the 12-second warning was 8.79–11.73 mm/s with 105–141 mm straight runway. None of 24 moderate ±4°/s turns reached sustained inward swimming from that cue. At 24 seconds, six of 12 moderate right turns and zero of 12 moderate left turns did. Of the faster requests, 12/12 right and 10/12 left finished safely at 24 seconds. Measured moderate 90° turns that completed took 22.24–23.76 seconds and had effective radii of 139–183 mm. Incidence angle, request direction, actual speed and the remaining curved path all mattered. [Matched physical forks](../pond-shoreline-warning-v1/README.md)

The new shaping samples the actual course change of the whole-body COM and estimates loss of certified clearance on its curved path. Training applies the new cost at each completed 0.8-second chooser decision. The parent accumulated its linear cost in 0.08-second blocks. The matched forecast comparison below samples both rates at identical decision times. At 13.65 mm clearance and 10.16 mm/s, a successful east-bank swimmer incurred 0.03594/s under the straight projection and zero at the same decision under the curved estimate. Across the 24 parent trajectories, curved and linear estimates flagged 18 and 6, respectively, of 27 decisions within 12 seconds of a stop. The observations include repeated decisions from the same swimmers. The new estimate also missed some hazards. Later chooser actions and tail motion can alter the projected path. [Paired costs, examples and limitations](reward-audit/README.md)

On those same frozen trajectories the 12-, 20- and 24-second curved forecasts all flagged the same 18 of 27 decisions within 12 seconds of a stop. Among 3,510 decision instants followed by at least 24 seconds of safe swimming, the three forecasts flagged 115, 169 and 432, respectively. Those short-failure fixtures contained no decision 12–24 seconds before a stop. At 2.85 mm clearance on a successful 180-second swim all three forecasts reached the maximum cost. [Matched horizon counts](horizon-audit/horizons.csv)

An independent archive of sustained outward approaches filled that gap. On 24 captures from which continuing straight reached the guard between 12 and 24 seconds later, the 12-second curved forecast warned once, the 20-second forecast nine times and the 24-second forecast 21 times. These repeated captures come from 12 distinct approaches. Together the two comparisons support providing earlier information while keeping the penalty focused on demonstrated danger. [Disjoint outward capture audit](horizon-audit/README.md)

## What the candidate learned

One native CUDA PPO continuation ran on the RTX 5070 for 237.56 seconds of process time. The copied parent imported its actor, critic and Adam state exactly. The 1,024 lanes comprised 640 uninterrupted interior explorers, 128 near-parallel swimmers and 256 already-moving oblique approaches with three measured runway bands. PPO chose all live requests. Training updated only the chooser and its critic. Its 35 actor inputs and 15 speed/rate choices stayed compatible with the parent. Movement, body geometry and actuation stayed fixed. A safe near-shore forecast earns zero boundary shaping. Existing movement, visitation and region rewards continue there, stalls cost 0.10/s, and clearance or posture failure costs 5. Physics ends at loss of certified whole-body clearance; actual collision forces and recovery after grounding are outside this experiment. [Protocol and observation audit](protocol.md) · [Training results](training/result.json)

| Depth | Decisions collected | Unique decisions used by PPO | Optimizer row presentations |
|---|---:|---:|---:|
| 72 mm | 348,160 | 347,496 | 1,353,567 |
| 75 mm | 350,208 | 349,498 | 1,361,467 |
| 80 mm | 350,208 | 349,534 | 1,361,510 |
| Total | 1,048,576 | 1,046,528 | 4,076,544 |

There were 128 updates and 3,981 optimizer steps per network. The existing KL limit shortened some optimization passes. All collected request depths matched 72, 75 or 80 mm, including respawns. Clearing visitation history changed distant-water inputs at all three depths. GPU physics took 216.00 s, neural inference 0.73 s and PPO kernels 2.10 s. Writing evidence took 14.46 s. [Per-depth checkpoint audit](training/depth-ledger.csv) · [Cohorts and stops](training/cohorts.csv) · [Learning curve](training/updates.csv)

Independent selection scored every eighth update on six 15-minute interiors and 18 shoreline starts. +88 finished five interiors and nine shoreline starts. The parent finished four and nine. The candidate improved measured safe departures during selection from five to seven. +112 finished fourteen shoreline starts and zero interiors. The predeclared reliability-first ranking selected +88 before final tests. [Selection protocol](selection-protocol.md) · [Selection scores](evaluation/selection-scores.json)

| Final evaluation | Three-depth parent 128 | Candidate +88 |
|---|---:|---:|
| Dedicated shoreline finishes at 72 / 75 / 80 mm | 6 / 6 / 6 of 8 | 7 / 7 / 6 of 8 |
| Swimmers sustaining at least 15 s near shore at those depths | 0 / 0 / 0 | 2 / 2 / 1 |
| Unseen seeded approaches, tangents and departures | 29/36 | 25/36 |
| Unseen parallel finishes clockwise / counterclockwise | 1/6 · 6/6 | 6/6 · 1/6 |
| Ordinary navigation | 12/12 | 6/12 |
| Qualified 30-minute starts | 4/4 | 1/4 |
| Mean per-swimmer coverage, 345 reference cells | 57.90% | 38.04% |
| Qualified at one hour | 0/4 | 0/4 |

The candidate averaged 18.53, 19.02 and 15.47 seconds near shore at increasing depths. The minimum four sustained swimmers per depth and 11.81° uninterrupted arc also matter. At 80 mm its best arc reached 8.68°. The unseen tests had two fresh seeds and matched starting poses. The candidate reversed the directional imbalance on the parallel starts. All seven safe candidate parallel swims subsequently cleared the bank band and continued into open water. [Held-out results and per-swimmer records](evaluation/)

| 30-minute start | Parent cells | Candidate cells | Candidate elapsed | Candidate longest stall |
|---|---:|---:|---:|---:|
| Godot | 185 | 272 | 30 min | 0 s |
| Northeast | 195 | 192 | 989.99 s | 2.12 s |
| West | 218 | 30 | 92.85 s | 3.78 s |
| Southwest | 201 | 31 | 91.51 s | 11.86 s |

The last three reached the clearance guard. All four ran without resets. The Godot candidate continued to one hour with 296 cells, but stalled for 10.90 seconds against the 8.14-second limit. In the matched parent extension Godot and northeast finished an hour with stalls of 10.98 and 10.50 seconds. West and southwest reached the guard after 50.46 and 52.97 minutes. Neither policy qualified any swimmer for two hours. [Continuous stage records](evaluation/endurance/)

The candidate also failed all 12 original late moving starts. On matched approaches 60 mm farther upstream, the candidate qualified 0/12 and the parent 4/12, with at least one earlier successful continuation on six starts. At 120 mm farther upstream the candidate qualified 8/12 and the parent all twelve. Cue gaps, speeds and all three reference first actions matched in all 24 supplementary cases. Cross-build raw world hashes differed, so their byte identity is unverified. These observations establish available exits on specific states, without proving impossibility after any exact instant. [Native recovery comparison](upstream/summary.json)

The evidence favors a next comparison using the measured room different motor requests need to establish safe travel at a given speed and bank angle. Check that information on matched approaches in both directions before another optimizer run. An action-conditioned estimate can inform PPO without selecting a turn for it. This study changed both the reward geometry and the practice distribution; its learned differences cannot be attributed to reward alone.
