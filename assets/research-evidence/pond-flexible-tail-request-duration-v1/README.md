# Chooser request duration

The learned timing head failed the development screen. Godot continues to use motor 88 and the installed appended-coverage chooser at update 16.

| Matched native evaluation | Fixed 0.8 s | Learned 0.8, 1.6 or 3.2 s |
|---|---:|---:|
| Successful two-minute interior swims | 6/6 | 5/6 |
| Successful shoreline approaches | 17/18 | 16/18 |
| Tangent starts finished safely | 12/12 | 12/12 |
| Starts with 15 continuous seconds moving inside the 20 mm band | 0/12 | 0/12 |
| Longest qualifying near-bank movement | 12.00 s | 12.00 s |
| Interior cells, summed over six trials | 198 | 183 |

The 80 mm clockwise parallel start improved from an 8.20 s stall to 0.78 s. At 72 mm the learned chooser hit the clearance guard on the counterclockwise approach at 79.13 s and stalled for 9.40 s on the clockwise inward start. At 80 mm its moving interior start stalled for 20.94 s. The limit is 8.14 s per swimmer. Final shoreline, multi-hour, coverage and playback qualification stopped at the failed development screen.

One native CUDA PPO update trained the timing head on 1,024 worlds. Each arm used 24,576 physical decision slots and a 19.2 s credit window. The learned arm issued 11,117 requests and continued a committed request for 13,459 further slots. It completed 96 actor and 96 critic optimizer steps in 162.3 s including startup and output. The fixed control fitted its critic for 96 steps and completed in 156.7 s. Both used the same frozen request selector and motor. The fixed control reproduced all 36 archived development results byte for byte.

Across six reserved forks, deterministic learned timing issued 19 short, zero intermediate and 26 long requests. Both controllers kept turning throughout those six traces. All six finished their 16 s continuations. Neither reached the sustained criterion. Sixteen sampled timing continuations per fork also produced zero straight requests and zero sustained passes. Uniform random durations likewise produced zero sustained passes. Learning duration alone left the underlying choice of speed and turn dependent on the inherited selector.

The initial launch in this directory stopped before optimization. Its experimental entry point omitted the CUDA binding for the forecast surface and motor configuration used during training respawns. The corrected comparison uses the same runtime binding as the production trainer. Its receipts and data are under `comparison/`. All eleven installed package files and the protected research checkpoints passed hash verification.

[Matched results](comparison/comparison.json) · [Protocol](protocol.md) · [Learned checkpoint](comparison/learned/chooser.duration) · [Six reserved forks](comparison/forks/learned.csv)
