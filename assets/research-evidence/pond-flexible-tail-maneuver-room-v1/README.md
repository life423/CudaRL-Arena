# Chooser PPO with 24-second maneuver forecasts

The selected chooser, continuation update +8, finished all six independent 15-minute interior swims. It tied its parent on the fixed shoreline cases and lost two finishes on unseen approaches. The candidate failed qualification. Godot continues to use its installed appended-16 chooser and frozen motor 88.

| Test | Three-depth update 128 | Selected +8 | Required |
|---|---:|---:|---:|
| Independent 15-minute interior starts, used in selection | 5/6 | 6/6 | Selection measure |
| Fixed shore, 72 / 75 / 80 mm | 6 / 6 / 6 of 8 each | 6 / 6 / 6 of 8 each | At least 19/24 total |
| Unseen shore approaches | 29/36 | 27/36, nine at each depth | At least 29/36 |
| Standard 30-minute swims | 4/4 | Unrun after short gates failed | 4/4 |
| Coverage on those four swims | 799/1,380, or 57.90% rounded | Unmeasured | At least 57.9%, plus individual floors |

All six fixed failures were clearance stops between 3.885 and 4.334 s, with zero stall controls. None of the fixed starts produced a successful 15-second near-bank swim. At the 80 mm north-bank start in the positive direction, +8 held the +8°/s, 8 mm/s request for four consecutive decisions. At 3.2 s the measured speed was 13.975 mm/s. The native clearance check stopped the trajectory at 3.88875 s. Its mirrored start repeated the −8°/s, 12 mm/s request. A clearance stop ends a trace when the native body envelope can no longer be certified clear. These stops establish a navigation failure without establishing an impact force. [60 matched swimmer outcomes](evaluation/swimmer-comparison.csv) · [Final decision and gates](evaluation/qualification/decision.json)

## Sensor and reward

The parent's 12-second penalty was inherited without a recorded motor-based calibration. Moderate quarter-turns that finished in earlier motor-88 tests took 22.24–23.76 s. The new chooser estimates the minimum native whole-body clearance if it holds each of its fifteen speed and turn-rate requests for 24 s. It can change requests every 0.8 s. Forecasts use measured COM motion, incoming curvature, the oriented head and tail envelope, depth, the terrain model and motor-specific delays. Straightening holds the motor's last requested heading while its actual course catches up.

The 15 new inputs start with zero weights. Motor 88 drives the fitted stroke through the original physics. The chooser alone controls speed and turn requests. Alongside the existing exploration, motion and failure rewards, an accepted decision incurs up to 0.08 cost only when the chosen continuation still forecasts a clearance loss with its empirical error allowance and more maneuver options were lost than regained. Swimming close to shore brings no bonus. On six successful east-bank parallel continuations all 180 decisions incurred zero such cost.

Across 90 held-out archived maneuvers the forecast recognized 31/31 safe continuations and 56/59 stops. Minimum-gap error averaged 3.96 mm on safe continuations. A fresh set at a different shoreline sector correctly classified 18/18. Three marginal east-bank releases were pessimistic, and some close successful trajectories incurred a charge. These are predictions under a held request, not certified future positions. The native clearance solver continues to govern each accepted step. [Calibration, physical switch tests and limitations](../pond-flexible-tail-maneuver-lookahead-v1/sensor/README.md)

## Training and checkpoint selection

One CUDA PPO continuation on the RTX 5070 took 226.436 s externally and completed 128 updates. The 1,024 worlds contributed 1,048,576 distinct decisions that entered PPO. 4,077 minibatch updates each reached actor and critic. The chooser's original 35 inputs, actor logits and critic values passed the exact import check on 1,024 worlds. The fork restored the full parent session and placed the training worlds at fresh independent starts; no inherited physical trajectory contributed a training decision.

| Depth | Distinct decisions entering PPO | Share | Decisions charged |
|---|---:|---:|---:|
| 72 mm | 348,160 | 33.20% | 18,604 |
| 75 mm | 350,208 | 33.40% | 19,051 |
| 80 mm | 350,208 | 33.40% | 18,961 |

Open-water practice accounted for 524,288 decisions, moving bank approaches for 262,144, and near-parallel starts for 262,144. 52,853 decisions beginning within 20 mm of terrain with a forecast-clear continuation incurred zero shoreline cost. The sampled policy reached the clearance guard 5,659 times during training, with zero posture stops. These training respawns are separate from the final uninterrupted fixtures. The GPU spent 217.83 s on the dynamics and post-decision forecasts combined, 0.94 s on observation, network inference and bootstrap, and 1.49 s on PPO optimization. Evidence writing took 3.53 s. [Measured training and per-depth counts](training/training-summary.json) · [Independent checkpoint ledger](training/depth-ledger.csv)

Sixteen checkpoints had short independent screens. Three advanced to the longer selection stage. The sealed winner had SHA-256 `8A2B6D895A2AEFFE403F45DD7C1163B9A4D3B268AF0040BFAC672625A8D9CC05`. On a post-selection inference check, clearing only its fifteen maneuver features changed the greedy request in 47/975 distinct physical states, including 11/244 within 20 mm of the bank. Better input changed some decisions. The final swims show that it did not teach this chooser to exit the problematic turns reliably. The 30-minute coverage, multi-hour continuity and Godot playback of this candidate remain untested under the declared short-circuit rule. [Selection scores](evaluation/selection/long-scores.json) · [Input ablation](../pond-flexible-tail-maneuver-lookahead-v1/sensor/selected-input-ablation/by-group.csv)
