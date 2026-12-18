# AI status — December 16, 2026

## Overall project mission

Build a technically credible native C++/CUDA reinforcement-learning simulator
and portfolio project to help the user get hired as an AI developer. Its
central demonstration is an evolving physical creature that can be surprised
by user actions and measurably adapt in real time from experience. Reproducible
experiments, preserved checkpoints, clear separation of frozen inference from
real learning updates, and honest limits are part of the engineering evidence.

The creature's longer journey is dependable aquatic movement, interaction-driven
adaptation that retains earlier skills, physical growth and underwater legs,
climbing out of the pond, shallow crawling and land movement, then eventual
manipulation. These later abilities are roadmap goals, not claims about the
current implementation.

## Current creature milestone

The first physical capability milestone is for the creature to swim naturally
around the pond for sustained periods,
explore the whole pond when it chooses, handle banks without trapping or
repeatedly circling into them, and swim at different depths. This goal takes
priority over foundation tooling and architecture cleanup. Assess open-water and
bank-adjacent coverage, time moving, stalls, bank approaches/recoveries, and
stable swimming from representative depths, guard stops and resets separately.
Do not count
teleports, scripted paths or resets as competence.

The installed motor-88/appended-16 pair completed four archived 30-minute swims
without guard stops or resets, with 43.91% mean individual coverage. This is
useful baseline evidence, not whole-pond qualification. Separate 72/75/80 mm
evaluations are evidence for fixed-depth swimming at those starts, not broad
depth qualification. Within-run depth transitions are not assumed by the current
product goal. Whole-pond exploration, robust bank handling and multi-depth
swimming remain open acceptance goals. The bounded
native diagnostic is supporting work only; see
[`MINIMAL_FOUNDATION_PLAN.txt`](MINIMAL_FOUNDATION_PLAN.txt).

**[Overlapping returns](../assets/research-evidence/pond-flexible-tail-overlap-v1/README.md)** · Closed without promotion. The separate split-2 chooser ran four CUDA PPO batches on 1,024 worlds with 23 continuation decisions per world, 98,304 optimizer samples and 16 steps. Step 16 passed 84/84 short finishes but missed sustained proximity, west and southwest floors, and 4/4 long swims. Coverage 59.13% includes a clearance stop at 1,510.995 s on the Godot start. One straight request in 8,635 long-swim decisions. The final 51 requests were 12 mm/s at −8°/s. Diagnose that approach before further training. The logged old-window comparison was reconstructed separately. No training is active. Motor 88 and the installed chooser are unchanged.

**Viewer** · The registered `flexible-tail-preview` project now starts autonomous live swimming on Run. The deployed policy is still appended-16 with motor 88. Latest replay shows the four archived long-memory step 16 swims. The native pose exporter reproduced all four traces byte for byte. Replays pause the live world and never supply commands to it. The camera, controls and playback share one main scene. Old manual steering UI and launcher script were removed. The separate `live/` project remains a regression fixture.

Latest [longer-lived world study](../assets/research-evidence/pond-flexible-tail-long-memory-v1/README.md) is closed. The copied split-2 chooser saw 2,134 ahead-newer decisions in 98,304 PPO samples and tried zero turn rate 160 times there. It still repeated the same four half-hour routes. Step 16 completed 83/84 short tests, failed the sampled 72 mm counterclockwise approach, and missed the sustained shoreline and coverage gates. The study preserves 1,024 lane histories with no new timed resets. The saved motor and installed chooser remain unchanged. No training is running.

The [paired pond maps](../assets/research-evidence/pond-flexible-tail-pond-map-v1/README.md) show split checkpoint 2 averaged 56.96% per swim versus 43.9% for installed appended-16. It never chose zero turn rate across 8,996 decisions. All eight half-hour swims finished safely.

The [straightening continuation](../assets/research-evidence/pond-flexible-tail-straight-credit-v1/README.md) is closed. Native CUDA PPO on a copy of split 2 completed 98,304 decisions in 1,024 worlds and 16 optimizer steps. The retained checkpoint finished all 84 short swims and four half-hours but repeated the same paths. Sustained near-bank movement, mean coverage, west and southwest floors failed. Motor 88 and Godot remain unchanged. Before another run, address the training histories. Ahead looked newer than both sides at either point-probe distance on only 15 training decisions versus 892 in the long swims. No extra training is pending.

## Agreed chooser work, in order

1. Measure the CUDA collector on identical saved worlds, then optimize its costliest operation. Target a 10× speedup. Require equivalent observations, sampled actions, rewards, physical state and stop outcomes.
2. Compare frozen checkpoints on matched fixtures and paired random seeds. Separate deterministic failures, sampled outcomes and sustained near-bank movement from final publication.
3. Experiment with separating turn and speed selection. Keep the existing 15 requests as the control. Check the effect of each change independently.
4. Test feedback for sustained useful movement and exploration, including safe shoreline swimming and exits. Avoid incentives for permanent shoreline following or steering by rule.
5. Run sustained native CUDA PPO on a separate chooser in 1,024 worlds with intermediate checks, protected checkpoints and independent qualification. Never feed held-out approaches into training.

The goal is food-free exploration throughout the navigable pond. Freeze motor 88 and the installed appended-16 chooser. The [qualification requirements](../assets/research-evidence/pond-flexible-tail-sequence-ppo-v1/protocol.md) apply to a single checkpoint before Godot changes.

**Progress.** [CUDA profiling](../assets/research-evidence/pond-flexible-tail-collector-profile-v1/README.md) reduced matched collection time from 177.24 to 38.21 s (4.64×). Paired checks now compare fixed and sampled outcomes by fixture and seed. The [moving approach credit pilot](../assets/research-evidence/pond-flexible-tail-approach-credit-v1/README.md) stopped on the same 75 mm regression at step two. No promotion. Neither this pilot nor the [earlier sequence study](../assets/research-evidence/pond-flexible-tail-sequence-ppo-v1/README.md) is pending continuation.

**December 15 update.** The [split chooser study](../assets/research-evidence/pond-flexible-tail-split-chooser-v1/README.md) finished. Separate speed and turn scores retained the 75 mm approach that the combined control lost. Steps 2 and 3 passed all 84 short finishes, but 0/12 sustained 15 seconds of useful near-bank movement. Step 4 lost a sampled interior swim. Preserve step 2 for research. No publication or pending continuation.

**Stopping point.** The [offline momentum audit](../assets/research-evidence/pond-flexible-tail-parent-momentum-v1/README.md) reproduced both older pilots. Inherited actor momentum alone reproduced 128 of 164 changed choices. Removing only the inherited first moment from the recorded second update restored the 120 s swim at 75 mm. Both split-study arms already had fresh actor moments. No training is running or pending. Keep motor 88 and the installed chooser unchanged.

**Next.** Preserve split step 2 and examine why the swimmer leaves the band early. All 12 tangent swims returned to open water without stalling. Compare the existing reward and time spent moving along the bank versus exiting safely on independent training starts. Preserve useful exploration without paying for proximity or scripted behavior. Sustained training, independent qualification and the 10× target remain open.

**December 18 chooser diagnosis.** The installed appended-16 chooser with frozen
motor 88 was captured in 24 deterministic 120-second mirrored bank/approach
episodes at 72/75/80 mm. It selected `+4°/s` zero times in 1,842 decisions;
that action's logit was below the same-speed `−4°/s` logit in 74–84% of
sampled states. The action mapping is reachable. Existing motor-88 probes
passed both `±4°/s` cases in two phases, with only a small mixed-sign difference
in achieved rate. Reflected pond starts have different local bank-normal
observations because the shoreline outline is asymmetric, so physical mirror
pairs do not isolate chooser symmetry. The corrected results and exact limits
are in [the inference analysis](../assets/research-evidence/pond-flexible-tail-mirror-inference-v1/data-v9/ANALYSIS.md);
the full capture records zero optimizer updates and preserves every input hash.

**Training is NOT authorized** (user direction, December 18). No PPO,
optimizer or training run may start until the local bank-clearance safety
question is understood: why the swimmer reaches the clearance guard, whether
clearance between physics substeps is covered, and how the chooser behaves on
bank inputs outside its training distribution. Even then, do not train merely
to increase `+4` counts, and any later study needs its own preregistered finite
protocol with retention and physical failure gates and the user's explicit
approval. The installed chooser, motor 88 and all checkpoints remain unchanged.

**Local clearance investigation.** In an isolated native build, the existing
local capsule certificate passed 156/156 new CPU/CUDA geometry and timestep
checks for the 12 newly identified rejected states, including overlap and
surface-pad cases. All 12 formerly stopped approaches completed 120 seconds;
all four archived 30-minute traces were byte-identical to the original guard
and coverage stayed 43.91%. This does not qualify whole-pond exploration or
establish safety for every state. The installed runtime is unchanged; inspect
the CUDA build warning and complete grazing, transition and Godot-path checks
before considering integration. No training ran. [Results and evidence](../assets/research-evidence/pond-local-certificate-investigation-v1/README.md)

## Earlier status — December 1, 2026

**Stopping point.** The offline body-orientation forecast reduced false shoreline warnings from 73 to 58 across 1,423 safe command replays. It caught 459 of 467 protective stops and retained all 458 stops the current forecast caught. Fourteen of the 15 net false warnings removed came from the 80 mm clockwise approach. The next check is the same comparison on fresh shoreline starts. The installed Godot chooser and motor 88 remain frozen. [Forecast comparison and replay evidence](../assets/research-evidence/pond-flexible-tail-forecast-ablation-v1/README.md)

**Dual-forecast chooser +8 finished 24/24 fixed and 34/36 unseen bank cases.** The separate CUDA run completed 32 updates from three-depth chooser 128 with motor 88 frozen. The selected actor continued the same turn at all 54 successive decisions in the near-bank band. Its longest uninterrupted near-bank swim was 1.04 seconds and the 15-second gate failed at every depth. The study stopped before 30-minute qualification. Godot retains appended-16. An offline geometry check traced all four prior protective-envelope stops to the head certificate's work limit. [Experiment, checkpoints and decision evidence](../assets/research-evidence/pond-flexible-tail-dual-forecast-v1/README.md)

**Frozen chooser +8 passed 24/24 fixed shore starts with corrected clearance, but only 1/4 long swims.** The parent at update 128 passed 4/4 with 57.90% coverage. Both scored 34/36 unseen starts. The candidate averaged 41.38% coverage, exceeded the northeast stall limit and stopped on west and southwest approaches. Independent checks confirmed that the body was still clear at the four final refusals. A one-decision turn-and-release forecast reduced mean endpoint error from 187.37 to 16.61 mm on 150 completed matching continuations. All 442 CPU/CUDA geometry checks passed. Training stayed paused. The registered Godot project uses appended-16 and motor 88. [Study, per-swimmer outcomes and evidence](../assets/research-evidence/pond-flexible-tail-local-bed-v3/README.md)

**Frozen replay found premature clearance stops in both shoreline choosers.** Independent whole-body geometry certified positive clearance at all 26 first rejected substeps. All 26 cases had an alternative request sequence that completed the original 180-second individual swim with motor 88. The two additional update-128 stall-limit misses also had recoveries. A two-request intervention extended the latest verified recovery on the mirrored fixed approach to 4.0 s. The first correction to evaluate is a conservative local bed check when the broad clearance check is inconclusive. PPO remains paused and Godot uses appended-16. [Shoreline diagnosis and exact-state evidence](../assets/research-evidence/pond-flexible-tail-shore-root-cause-v1/README.md)

**The chooser with 24-second forecasts improved on the interior selection swims and failed shoreline qualification.** A separate native CUDA policy trained for 128 updates from three-depth update 128 with motor 88 frozen. Independent selection chose +8. It completed 6/6 15-minute interior swims versus 5/6, finished 18/24 fixed shoreline starts versus 18/24, and finished 27/36 unseen approaches versus 29/36. Six fixed north-bank starts repeated a sharp turn until the native clearance guard stopped the swimmer. The early rejection skipped this candidate's four 30-minute swims, multi-hour trials and Godot staging. The live package retains appended-16. [Maneuver study and evidence](../assets/research-evidence/pond-flexible-tail-maneuver-room-v1/README.md)

**Shoreline PPO improved the fixed shore score and regressed on long swims.** One
128-update CUDA run forked the three-depth update-128 chooser with motor 88 frozen.
The selected +88 finished 20/24 fixed shore cases versus 18/24, 25/36 unseen
approaches versus 29/36, and 1/4 standard 30-minute swims versus 4/4. Coverage
fell from 57.90% to 38.04%. Both parent and candidate failed the one-hour
qualification. Godot retains appended-16. Matched frozen trajectories explain
why lookahead length and penalty length need separate tests. A 24-second forecast
flagged 21/24 sustained outward decisions where a straight continuation stopped
12–24 seconds later, versus 1/24 for the inherited 12-second horizon. On ordinary
shore trajectories the same extension increased warnings during subsequently
safe swims from 115 to 432 of 3,510 decisions.
[Study, independent tests, recovery and horizon comparisons](../assets/research-evidence/pond-flexible-tail-shore-boundary-v1/README.md)

**Motor 88 recovered all twelve moving approaches when given 120 mm more room.**
The frozen diagnostic reproduced all twelve original clearance stops. None of
1,044 tested original continuations escaped; moving the starts 60 mm upstream
gave six recoveries. One 128-update CUDA PPO continuation from north-bank +112
improved independent moving approaches from 4/18 to 6/18. Its selected chooser
passed all six 125–150 mm approaches and all 24 dedicated shoreline finishes.
It still failed the twelve original moving starts and all four 30-minute swims.
Mean individual coverage was 39.93%, below the three-depth parent's 57.90%.
Godot keeps appended-16 with frozen motor 88.
[Matched approaches, training and per-swimmer qualification](../assets/research-evidence/pond-flexible-tail-moving-start-chooser-v1/README.md)

**Open-water replay and one conditional GPU PPO continuation completed.** At
27.2 s, changing only +112’s requested turn from +8°/s to −4°/s for 0.8 s
allowed another 30 minutes of autonomous swimming. A continuous transfer to
the three-depth parent also succeeded at 28.8 s. Motor 88 stayed frozen.
The new chooser (+104, selected among 128 new updates) finished 24/24 shoreline
swims and extended the Godot start to 850.78 s. It finished only 1/4 long swims
and 3/12 ordinary tests. At each depth, zero shoreline swimmers accumulated
the required 15 seconds near the bank. Mean coverage was 37.39%. Godot keeps
appended-16. [Recovery, selection and per-swimmer evidence](../assets/research-evidence/pond-flexible-tail-open-water-chooser-v1/README.md)

**The new chooser cleared both north-bank failures at all three depths.** A separate
CUDA PPO session continued the three-depth update-128 checkpoint for 128 updates
with motor 88 frozen. The selected checkpoint (+112) finished all 24 shoreline
swims. It stopped on the normal Godot start after 42.47 seconds and lost coverage
on the west swim. Three of four swimmers completed 30 minutes. Mean coverage fell
from the parent's 57.90% to 49.78%. Godot keeps its installed appended-16 chooser.
[Per-swimmer results, training counts and publication decision](../assets/research-evidence/pond-flexible-tail-north-bank-three-depth-v1/README.md)

**Three-depth exploration PPO completed.** With motor 88 frozen, the separate
chooser trained on 348,160 actual decisions at 72 mm, 350,208 at 75 mm and
350,208 at 80 mm. Update 128 improved all four 30-minute swims, raising mean
coverage from 43.91% to 57.90% with zero stops or resets and at most 4.76 s
stalled. Two north-bank starts still triggered clearance stops at every depth.
Godot retains appended-16. Its publication check uses each swimmer's native
stall count and rejected the historical 41.42 s stall.
[Training, paired banks and publication decision](../assets/research-evidence/pond-flexible-tail-three-depth-exploration-v1/README.md)

**Regional exploration PPO completed.** The chooser trained for 128 updates on
1,024 CUDA worlds with motor 88 frozen. At update 8 each swimmer reached more
cells, lifting mean coverage from 43.91% to 50.00%. The west swim stopped at
23 min 58 s and both held-out north-bank approaches still failed. By update 128
one of those approaches passed, but only 1/12 ordinary starts passed. Godot
continues to use appended-16. The distant-water inputs read zero at three of the
four long-swim starts. [Results, checkpoint comparisons and measured inputs](../assets/research-evidence/pond-flexible-tail-regional-exploration-v1/README.md)

**Exploration and turn-exit diagnostic.** The installed appended-16 chooser entered
45.58% of the reference cells per 30-minute swim on average and earned credit for
43.91%. Each track missed 83–98 open-water cells with more than 20 mm clearance
at all eight tested headings. Separately, the experimental episodic-128 chooser
returned to +8°/s immediately after one straight decision at the 3.2 s north-bank
exit. Eight seconds straight or one opposite-turn decision preserved swimming
for 40 s there. The opposite approach required different timing. The diagnostic
ran 134 frozen forks with zero optimizer updates. Godot uses appended-16 and motor 88.
[Four path maps, matched outcomes and critic measurements](../assets/research-evidence/pond-flexible-tail-turn-exit-v1/README.md)

**Learning-signal audit and repeated practice complete; no qualified chooser.**
The62 matched-continuation audit finds safe reward-only returns positive versus
failed~-4.4,so reward stays unchanged. Some safe phase9 early GAE-style targets
remain weak/negative. Native CUDA PPO128 updates/1024worlds/1048576 transitions
takes178.147s. Correctly bootstrapped60s training time limits raise starts1178→
15234,with13095 time limits and44705 near decisions(4.2634%). Fullformat4 clock/
counters,CPU/CUDA bootstrap,three-update exact resume and final nonzero-counter
roundtrip pass. Neither original failure recovers; finalclose6/8,original1/12.
All17fixed+17close checks preserved,no long/Godot parity cases. Godot remains
appended16/motor88,all11 hashes intact,no mouse input or new rest physical test.
Critic interpretation corrected: V predicts stochastic policy,not greedy.
A separate68-case read-only sampling supplement finds0/16 survivors per state
for both initial/final policies,empirical returns~-4.4 versus final V19.38/25.19.
This supports poor calibration on those held-out states,not a global critic
diagnosis. No sampling-based Godot replacement. Session CLOSED,no trainer active;
next proposed step is frozen-actor critic calibration,not another blind PPO run.
[Audit, protocol, all results and limitations](../assets/research-evidence/pond-flexible-tail-episodic-bank-v3/README.md)

**Close-shore diagnostic proves safe alternatives; PPO recovers one start but regresses overall.**
The two original failed prefixes replay exactly.186 frozen-motor branches yield
46 qualifying40s continuations,with8/7 witnesses from the first two decisions.
One new1,024-world CUDA PPO session adds varied15–30mm tangent starts while
preserving39 inputs,reward,motor and physical limits. Parent80 roundtrip and
three-update resume pass; new geometry4096 checks agree within0.246um.
128 updates/1048576 transitions finish in131.419s. Phase8 first recovers at88
and final128 swims180s,but phase9 still fails; final overallclose4/8,original
short4/12. No trained candidate retains12+4. All17 fixed+17 close checks remain;
zero long or Godot parity tests. Godot remains appended16/motor88,all11 hashes
intact,no mouse input. This session is CLOSED; no trainer remains. Only154
additional respawns followed the1024 initial worlds,so encounter frequency and
safe-action advantages need evidence before another run. Rest motor unchanged,
no fresh standalone rest test. Do not mistake one recovery for a qualified fix.
[Results, exact-state witnesses and limitations](../assets/research-evidence/pond-flexible-tail-close-shore-v2/README.md)

**Curved bank feedback is implemented; close-shore learning did not qualify.**
One native CUDA PPO chooser session completes128 updates on1,024 worlds,
1,048,576 transitions in144.868s. All35 inherited inputs stay intact; four curved
forecast inputs start with zero columns and independent fresh Adam ages.
Parent roundtrip, initial GPU equivalence, CPU/CUDA feedback and three-update
exact resume pass. Expanded0 reproduces all16 original traces byte for byte.
Checkpoints64/72/80 retain12/12 short+4/4 five-minute navigation gates, but all
score6/8 close-shore and zero cases reach15s near shore. Final128 regresses2/12.
No30-minute coverage or Godot adoption follows. All11 active Godot hashes and
motor88 remain unchanged; no mouse/keyboard input ran. The finite session is
closed, with all attempts counted and no trainer active. No new rest physical
suite ran; the frozen motor and previous retention evidence are preserved.
[Full results, limitations and evidence](../assets/research-evidence/pond-flexible-tail-curved-bank-v1/README.md)

**Same-state comparison finds avoidable chooser sequence failures.**
Three rejected research-policy prefixes replay exactly (2522 COM samples,251
actions). From9 exact captured states,the unchanged motor executes29 successful
40s diagnostic sequences across5 states. Original choosers0/9,installed chooser
2/9 from those off-distribution states. A gentler turn followed by straightening
can succeed where continuing+8deg/s fails; some safe sequences even share the
original first action. No tested sequence escapes the three4s-before-failure
states,which does not prove no sequence exists. Native execution19.143s,zero
training,Godot changes or mouse input. All11 active bundle hashes remain intact.
[Comparison, raw forks and next learning target](../assets/research-evidence/pond-chooser-counterfactual-v1/README.md)

**Warning-room audit:12s is late for the tested outward moderate turns.**
A frozen native diagnostic completes12 prefixes/36 full-state captures/180
branches, zero training. At the12s cue, all24±4deg/s branches lose certified
clearance before sustained inward motion. Earlier20/24s cues help some branches
but do not qualify both moderate directions. Actual warning speeds8.79–11.73mm/s
leave105–141mm straight runway; measured90deg turns take22.24–23.76s with139–183mm
effective path radius. Bank curvature, changed speed during turns and chooser
delay matter. Working Godot appended16/motor88 remains unchanged, all11 hashes
intact. No mouse/keyboard input, new training or sensor change was performed.
[Measured room, limitations and recommendation](../assets/research-evidence/pond-shoreline-warning-v1/README.md)

**Stopping point: frontier reward did not qualify; working Godot stays unchanged.**
The separate1024-world CUDA PPO chooser run completes128 updates/1048576 main
transitions in160.735s. It adds discounted progress toward unvisited water while
preserving all35 inputs,motor88 and physics. Full parent import, reward parity
and exact resume pass. Best trained8 scores11/12; final128 scores2/12, so zero
new30-minute or Godot parity cases run. All17 fixed checks and failures are saved.
All11 active Godot bundle hashes remain intact: appended16/motor88 stays loaded.
User requested a stopping point; no trainer or further experiment remains active.
Do not take over the user's mouse/keyboard without explicit permission.
[Results and resume note](../assets/research-evidence/pond-flexible-tail-frontier-progress-v4/README.md)

**Appended distant feedback improves consistent coverage; selected16 is in Godot.**
The separate native CUDA PPO session completes128 updates on1,024 worlds in
161.552s. All32 local inputs stay intact, with three zero-initialized distant
columns added to both actor and critic. Parent checkpoint roundtrip, initial
GPU inference equivalence and three-actual-update resume pass exactly. Motor88,
physics, actions and reward remain unchanged. Selected16 passes12 short+4
five-minute gates and all four30-minute physical tests without guards/resets.
Worst/mean individual coverage improves31.88/37.90%→42.61/43.91%; the default
Godot start slightly declines44.93→43.77%. Longest slowdown falls11.1→8.14s.
None reaches80%; final128 fails two long cases and is not adopted. The new DLL
replays both old and selected policies exactly over3,750 states each. All11
package hashes and215 rendered UI checks pass. The final manual inspection
was interrupted by user Escape; automated replay/rendering remains verified.
Old chooser80/88 and all motors remain preserved. No background learner runs.
[Full results and evidence](../assets/research-evidence/pond-flexible-tail-appended-coverage-v3/README.md)

Earlier results below are historical; appended16/motor88 is the active pair.

**Distant-feedback study is closed without adoption.** Three global directional
novelty inputs replace the three far point probes in a version4 experimental
chooser. Native CUDA PPO completes128 new updates on1,024 worlds in157.555s,
with motor88 frozen. Initial observer scores12/12+4/4; best trained checkpoint32
scores12/12+2/4; final128 scores3/12 with nine guard stops. No trained checkpoint
qualifies, so zero new30-minute coverage cases run. The working Godot pair stays
coverage80/motor88 with its10 hashes unchanged. Old/new-format isolated native
replays each match3,750 states exactly. New sensory CPU/CUDA values agree exactly;
the failed preflight exposed an inherited bank-input rounding difference, kept
separately with all zero-physics inspection evidence. No extra run is active.
[Distant-feedback result and next question](../assets/research-evidence/pond-flexible-tail-distant-coverage-v2/README.md)

**Individual coverage improves; whole-pond exploration remains unfinished.**
Coverage-v1 completed 128 native CUDA PPO chooser updates on 1,024 worlds in
141.535s, preserving motor88. Selected80 raises worst/mean individual 30-minute
coverage from 21.45/24.35% to 31.88/37.90%; the Godot start improves 23.48→44.93%.
All 12 short, four five-minute and four thirty-minute cases pass physical gates,
with zero guard stops/resets. One case slows below 6mm/s for 11.1s while clear
of terrain. None reaches the new 80% coverage milestone. Candidate80 is adopted
in Godot after exact 3,750-state replay and 215 UI checks. Chooser88, all motor
weights and native physics remain preserved. The session is closed at its cap.
[Results and limits](../assets/research-evidence/pond-flexible-tail-coverage-v1/README.md)

**Godot camera and controls updated locally.** The white bottom dock is removed.
The left column holds Explore/Pause, continuous zoom, closer Pond view and
Details. Restart, recordings and the preserved original motor are under Details.
The camera follows the swimmer until smoothly blending toward pond framing as
zoom widens. The UI suite passes215 checks at four rendered sizes, including
keyboard/wheel/injected-pinch zoom, limits and scroll reachability. It runs zero
physics or optimizer steps. Selected policies, DLL and habitat are unchanged.
[UI verification](POND_CAMERA_SIDEBAR_2026-11-25.md)

**Reliable-turn chooser88 passes the pond suite and is adopted in Godot.**
The separately trained15-action chooser uses frozen rate-response motor88 and
competence-based bank starts. It completed128 CUDA PPO updates/1,048,576 macro
transitions on1,024 worlds in173.815s. Selected88 passes12/12 two-minute pond
cases and4/4 five-minute endurance cases, zero guard stops/resets. Final128
regresses7/12 and is not adopted. Godot now offers Explore pond with this exact
pair; its five-minute native replay matches3750 sampled COM/request states
exactly. All50 rendered UI checks pass across phone/tablet/desktop/landscape.
The original motor remains accessible in Details and its weights stay unchanged.
No trainer remains active. This finite result does not guarantee infinity,
whole-pond coverage, currents or other depths.
[Results and deployment evidence](../assets/research-evidence/pond-flexible-tail-reliable-chooser-v1/README.md)

Earlier results below are historical; this adoption is current.

**The separate rate-response session is closed; bank avoidance is not fixed.**
Native CUDA PPO completed128 updates on1,024 worlds in103.435s. Selected88
improves rate checks4/12→8/12 and mean course lag15.12°→9.48°, retaining12/12
swims including8 starts from rest and all gentle/30° main-stroke keys. Actual
rates at requested±8°/s improve−2.95/+5.18→−3.94/+6.90°/s, but all fast probes
still fail. The unchanged chooser scores7/12 pond cases with five clearance
guard stops, versus the protected motor's archived8/12. No endurance ran.
Godot stays on its working motor; no new chooser training or adoption occurred.
[Rate-response results](../assets/research-evidence/pond-flexible-tail-rate-response-v1/README.md)

**The authorized seven-option program is complete and stopped. Bank avoidance remains unqualified.**
The hidden16 motor completes8/8 actual60° movement cases (1.08° mean course
error,13.82mm/s), while the matched passive-frequency gate still fails. Selected
motors retain12/12 straight/from-rest cases and all8 gentle+8 30° main-stroke
keys. No selected motor qualifies90°. The1,024-world bank chooser completed63
new updates; its strongest checkpoint16 passes8/12 two-minute pond cases with
four clearance guard stops. No endurance cases ran. Half yaw stiffness passes
physics but reduces frozen-chooser performance to4/12. Godot's original live
bundle stays protected; station holding was not physically retested. Full
checkpoint/state audits, failed diagnostics and the interrupted chooser's
conservative budget charge are preserved. No extra experiment or background
trainer remains. [Seven-option results](SEVEN_OPTIONS_RESULTS_2026-11-24.md) ·
[Finite protocol](../tools/pond-flexible-tail-steering/SEVEN_STAGE_PROTOCOL.md)

The entries below preserve earlier studies; the result above is current.

**Mixed-angle PPO reaches eight complete 30-degree turns, with retention unfinished.**
The full-state continuation completed128 new updates with1,024 CUDA worlds in
104.741seconds. Checkpoint120 passes all8 left/right30-degree cases at12.85–13.28
mm/s, but only4/8 gentle rhythm keys. Checkpoint88 passes7/8 gentle and7/8 at30;
checkpoint56 retains8/8 gentle with5/8 at30. All12 straight/from-rest cases pass.
Every15/30 motion/posture case passes; remaining complete-key misses concern
passive-tail frequency only. No checkpoint meets the combined8+8 gate and no
60/90 case passes. Full actor/critic/Adam/body/history/RNG state was imported
exactly from phase-v4 update112, with only fresh study counters rebased. All129
saved-state audits pass and each sign/angle received11,008 fresh starts.
No candidate is adopted in Godot and no further training has started.
[Mixed-angle results and evidence](../assets/research-evidence/pond-flexible-tail-phase-mixed-v5/README.md)

**Phase-aware steering improves 30-degree movement but is not yet qualified.**
The separate candidate completed 128 native CUDA PPO updates with 1,024 worlds
in 99.663 seconds. At update 112, six of eight 30-degree cases passed the full
gate; at update 128, all eight met movement/posture requirements but only five
passed the full rhythm gate. All 12 straight/from-rest cases stayed exact.
No checkpoint combined all eight 30-degree and all eight gentle-turn passes;
no 60/90-degree case passed. The nine new phase/speed weights learned while the
four original steering coefficients, fitted gait and physics stayed frozen.
The shared policy module binds CPU/CUDA observation, parameter masks and the
explicit new checkpoint schema. Initial all-angle commands and full-state resume
passed equivalence checks. The working Godot motor remains active. Next proposed
work is mixed 15/30-degree practice with rhythm retention, not another run yet.
[Phase-aware results and evidence](../assets/research-evidence/pond-flexible-tail-phase-aware-v4/README.md)

**The course-error input now distinguishes signed turns through90 degrees.**
Its separate full-angle candidate completed128 GPU PPO updates with1,024
worlds in99.578 seconds. All12 swimming/from-rest cases remained intact;
checkpoints24/72/80 retained all eight gentle-turn complete keys. No checkpoint
passed a30,60 or90-degree case. The copied weight-scale transfer increased
large-angle steering before PPO and weakened propulsion; learning partially
recovered it but did not beat protected motor56. The original live bundle and
motor56 remain unchanged; no candidate was adopted.
[Full-angle correction, measured results and preserved evidence](../assets/research-evidence/pond-flexible-tail-course-angle90-v3/README.md)

**Whole-beat feedback and the conditional bank session are complete.**
Measured feedback residual fell 3.898°→0.220° (94.4%). The 128-update motor
session took 99.456 seconds; checkpoint 56 retained all eight gentle-turn and
12 swimming/from-rest cases. The subsequent 1,024-world chooser completed
64 updates in 522.101 seconds. Pond cases improved from 6/12 with the preserved
chooser/new motor to 8/12 after longer sensing and learning. Four clearance
failures remain; zero endurance cases ran. No autonomous candidate qualified
and Godot's original live bundle is unchanged. Further sharp-turn training is
deferred for the user's requested brainstorm.
[Motor/feedback results](../assets/research-evidence/pond-flexible-tail-whole-beat-steering-v2/README.md) · [Pond-stage results](../assets/research-evidence/pond-flexible-tail-whole-beat-pond-v2/README.md)

**The faster-steering session completed 128 CUDA PPO updates in 97.963 seconds.**
It used 1,024 worlds and 8,388,608 sampled actuator decisions, with exact full
resume and all 12 swimming/from-rest checks retained. The final candidate's
60° requests produced 30.90° mean COM course change versus the original's
24.28° over the same final turn window, but no 60° case passed. Update eight
passed two rightward 30° cases; no candidate preserved all complete movement
and rhythm pass keys. The original live motor remains active in Godot.
[Results, stroke/feedback limitations and full accounting](../assets/research-evidence/pond-flexible-tail-fast-steering-v1/README.md)

**The sustained PPO workflow completed its first 1,024-world session.**
All 64 CUDA updates completed in 562.309 seconds, collecting 524,288
navigation decisions. Full actor, critic, Adam, world and sampling state
was saved after every update. Exact resume verification and a separate
process restore passed. The final policy passed 2/12 navigation cases,
with 3/12 at update 56. No autonomous candidate qualified for Godot.
[Session results and remaining control limits](../assets/research-evidence/pond-flexible-tail-chooser-sustained-v3/README.md)

**The flexible-tail Godot entry is ready for live swimming and manual turns.**
Project Manager's **Tadpole Pond | Flexible Tail** opens the saved
motor from rest with Play, left/right 15° requests and zoom. The
native Godot check completed a left turn and a right turn on one
continuous body, returning to swimming at 9.49 and 9.61 mm/s with
zero measured tilt and depth error. All 70 GUI checks passed across
four viewport sizes. The native build now includes an explicit stage
target for the addon DLL.
[Build and launch instructions](../tools/pond-flexible-tail-live/README.md)

**The bank-practice chooser turned earlier on all 12 held-out starts.**
Four CUDA PPO updates took 14.098 seconds, with the fitted motor and
yaw offset frozen. All 12 fixed cases lasted longer, with a median of
46.12 seconds versus 37.82. The chooser turned at its first cue and
requested right turns on 126 of 141 decisions. All 12 still stopped
at the native clearance guard. Godot remains in its verified manual
mode. [Bank-practice continuation](../assets/research-evidence/pond-flexible-tail-chooser-bank-v2/README.md)

**The first GPU PPO chooser failed bank clearance on all 12 held-out starts.**
It completed four updates on the RTX 5070 in 13.957 seconds using the
frozen fitted gait and yaw offset. It kept course on 99 of 117 decisions
and started turning only 3.24–7.51 seconds before it lost certified
clearance. Swimming speed, tilt and depth remained healthy. The
candidate is saved for analysis and the registered Godot app still
runs live manual controls.
[Chooser training and held-out results](../assets/research-evidence/pond-flexible-tail-chooser-v1/README.md)

**Both live east-bank turns passed with the frozen flexible-tail motor.**
At 80 mm depth the right and left turns cleared the bank by at least
0.424 mm and 0.072 mm at cue setbacks of 407 mm and 316 mm.
All 49,856 substeps were accepted in 0.349 seconds. The registered
Godot project now opens a live pond with manual ±15° turn requests,
native play and pause, zoom and a separate Recordings tab. A learned
destination chooser is still needed for autonomous pond navigation.
[Live bank turns and Godot controls](../assets/research-evidence/pond-flexible-tail-live-east-bank-v1/README.md)

**The frozen flexible-tail motor completed both alternating-turn sequences.**
All six ±15° turns passed both scored windows with no body resets.
Minimum rolling speed was 9.30 mm/s, with zero measured tilt or depth
error. The native east-bank geometry replay certified cue setbacks
of 316 mm for right-to-left and 407 mm for left-to-right at 80 mm
depth. Those estimates cover the tested trajectories. Live bank
navigation remains to be evaluated. All 126,656 substeps were
accepted in 0.845 seconds. Zero PPO updates ran.
[Alternating handoff and bank results](../assets/research-evidence/pond-flexible-tail-alternating-handoff-v1/README.md)

**One matched right-to-left handoff passed.** The frozen fitted motor and
saved update-eight offset turned left after a shared right turn and onward
swim. The left test finished within 4.16° of target, held within 2.18° in
the onward window and retained at least 99.1% of matched full-beat
frequency. Minimum rolling speed was 9.30 mm/s with zero tilt or depth
error. All 37,760 substeps were accepted. No PPO ran.
[Matched handoff results](../assets/research-evidence/pond-flexible-tail-handoff-pair-v1/README.md)

**The right-turn reversal fell outside the scoring window.** Continuous
traces found the next reversal 5.6–31.2 ms after the original end in all
four cases. Mean right-turn cycle frequency retained 90–92% of the
matched reference and motion remained above 9.43 mm/s during the
extension, with zero tilt or depth error. The original reversal-count
score remains 4/8. Left turns and all straight/rest cases reproduced.
The timing diagnostic completed in 0.226 seconds with no new PPO.
[Tail-beat timing evidence](../assets/research-evidence/pond-flexible-tail-beat-timing-v1/README.md)

**The whole-beat yaw-offset pilot passed all four left turns.** After eight
new CUDA PPO updates, all four right turns met the moving course, speed,
tilt and depth gates. They fell short of the onward root-reversal gate
with three reversals versus four in the matched baseline. The run took
1.455 seconds on the RTX 5070 and retained 12/12 straight swims including
8/8 rest starts. [Whole-beat turn results](../assets/research-evidence/pond-flexible-tail-yaw-beat-v1/README.md)

**The flexible-tail yaw-offset pilot improved course without losing the stroke.**
Eight CUDA PPO updates took 1.608 seconds. The final mean turn error fell
from 15.00° to 8.77° and still missed the 5° gate in every case. It passed
12/12 straight swims including 8/8 rest starts, with zero measured tilt
or depth error. The frozen fitted motor and the passing straight-swim PPO
motor remain archived. [Yaw-offset results](../assets/research-evidence/pond-flexible-tail-yaw-offset-v1/README.md)

**Yaw-only PPO preserved flexible-tail swimming from rest.** The RTX 5070
completed eight updates in 1.591 seconds with the fitted pitch channel
held neutral. Both scheduled checkpoints passed 12/12. Update eight
swam at 11.46–11.51 mm/s from rest, with zero measured tilt or depth error
in the fixed calm-water suite. The passing PPO motor and original fitted
motor are archived separately.
[Retention results and checkpoints](../assets/research-evidence/pond-flexible-tail-gait-yaw-v1/README.md)

**The flexible-tail actor now passes the fixed straight-swimming suite.**
Training-only yaw reference data taught feedback from the actual root angle
and rate. The fitted actor passed 12/12, with all eight rest starts reaching
11.05–11.08 mm/s upright. Eight CUDA PPO updates increased speed, but the
updated actor exceeded the depth and tilt limits. The passing fitted
checkpoint is separate from the PPO checkpoints and Godot replays.
[Yaw diagnostic and gait pilot](../assets/research-evidence/pond-flexible-tail-gait-v1/README.md)

**The flexible-tail straight-swimming PPO pilot completed 12 updates.** The
RTX 5070 accepted 3,145,728 substeps in a 2.020-second trainer process.
The candidate stayed upright, but its best final speeds were 0.12 mm/s
from rest and 2.86 mm/s from an existing swim. It passed 0/12, and the
current flexible-tail preview continues to show recorded physics.
[Straight-swimming pilot and preview.2 source audit](../assets/research-evidence/pond-flexible-tail-launch-v1/README.md)

**The continuous flexible-tail PPO lesson completed eight updates.** Across
256 worlds the RTX 5070 accepted 2,097,152 physics substeps in 1.604 seconds.
The saved and trained actors both passed 0/4 held-out swim-turn-swim cases.
All speeds were below 6 mm/s, both right requests turned left, and the
candidate's left-turn tilt increased. The candidate remains in research.
[Paired turning results](../assets/research-evidence/pond-flexible-tail-continuous-turn-ppo-v1/README.md)

**The first fitted flexible-tail motor moved under learned control.** It
completed 384 supervised CUDA Adam steps and zero PPO updates. All seven
physical validation cases completed. Forward motion measured 4.93 mm/s,
with 16.9° peak tilt, and the candidate passed 0/7 swim, turn and hold
checks. A separate pitch comparison removed the tilt but also passed 0/7.
The actor stays in research. [Motor pilot](../assets/research-evidence/pond-flexible-tail-motor-pilot-v1/README.md)

**Four moving turns passed over the larger pond's shoals.** The native
flexible-tail check and Godot preview share the same 1.76 × 1.20 m habitat.
Across four starts, the diagnostic turned about 26° on 30° requests and
retained at least 21 mm of conservative vertical clearance. This verifies
submerged movement on the larger slope. Autonomous swimming still requires
a learned flexible-tail motor and chooser. A continuous interior sequence
passed four alternating turns over 54 simulated seconds. The two outward
sequences reached the conservative clearance bound during the fourth and
first cues, respectively. [Habitat results](../assets/research-evidence/pond-flexible-habitat-v1/README.md)

**The flexible tail held station in a gentle current.** With native diagnostic
root requests it held a fixed anchor in 0.75 mm/s flow for the 20-second
trials. The disturbed case stayed within 1.11 mm of the anchor with peak hold
speed of 0.293 mm/s, and repeated the pass at half the timestep. The matched
passive body drifted 10.35 mm. Centered still-water rest passed. The existing
swim-to-hold fixture passed 0/28 braking probes, so it cannot yet park on
command from cruising speed. The updated Godot replay shows the native speed
and anchor. [Hold results and trace](../assets/research-evidence/pond-flexible-tail-hold-v1/README.md)

**The flexible-tail prototype has moving-turn authority in calm water.** One
powered tail-root joint drives yaw and pitch. With diagnostic root targets the
body swam forward at 8.76 mm/s and passed all four ±15° and ±30° moving-turn
cases in the 12-second fixture. The ±30° cases achieved about ±26° of
whole-body course change. The zero-angle stop trial ended at 4.30 mm/s and
failed the stop criterion. No PPO ran. The existing live pond continues to
load its saved motor, and a separate Godot scene plays the native prototype
recording. [Fixture and recordings](../assets/research-evidence/pond-flexible-tail-v1/README.md)

**The forward-only lesson found brief propulsion during exploration.** A
fresh two-joint motor trained for eight native CUDA PPO updates with
persistent exploration and a signed reward for forward center-of-mass
movement at low speed. All 512 worlds practised straight swimming.
Training collected 262,144 controls in 2.15 seconds. Initialization,
training and both fixed assessments took 7.90 seconds.

Mean forward speed in the sampled training controls climbed from
0.050 to 0.241 mm/s. In update eight, a training world sustained at least
1 mm/s for 2.05 seconds. Peak sampled forward speed was 1.18 mm/s. The
saved deterministic candidate still passed 0/6 swims and 0/16 turns, and
passed 14/14 fixed rest cases. Those rest cases measure holding position
from rest. Braking from forward motion remains unverified.

The original two-joint body remains in use. Godot Details displays the
recorded forward lesson and keeps the original motor active.
[Propulsion evidence](../assets/research-evidence/pond-propulsion-motor-v1)

**Persistent exploration increased sampled movement and stopped at the
process deadline.** Continuing the fresh motor from update eight saved
seven complete updates through checkpoint 15. The first CUDA collection
took 2.20 seconds and the four-second process watchdog stopped the final
update. Later work accounting remains unresolved, and the allocation was
not restarted. Peak sampled horizontal speed was 1.53 mm/s over the seven
completed batches. None reached the 6 mm/s qualification floor, and no
turn completed. The saved checkpoint scored 0/4 in a separate short-swim
diagnostic, averaging about 0.0085 mm/s. The full update-16 assessment
did not run. [Stopped run and saved-checkpoint check](../assets/research-evidence/pond-fresh-correlated-v1)

**The first new motor trained from fresh weights.** The actor started with
seeded hidden weights and zero output means. The critic started fresh.
This trial used a neutral resting gain and inherited no motor 336 weights.
It completed eight native CUDA PPO updates on 512 worlds, collecting
262,144 transitions. Training took 2.11 seconds. Initialization, training
and both full assessments took 7.93 seconds.

Rest passed 14/14 at both checkpoints. Short swim remained 0/4, long swim
0/2 and turns 0/16. The deterministic candidate remained almost stationary.
Across the moving-task training controls, mean horizontal speed rose from
0.088 mm/s in update one to 0.159 mm/s in update eight. The highest recorded
speed was 0.661 mm/s. None reached the 6 mm/s evaluation floor. Training
recorded 512 turn starts and zero stabilized completions. The exposure
shows that the first lesson needs to elicit a sustained swimming stroke
before it can teach useful steering.

Godot Details shows the fresh motor's recorded assessment and continues
to load motor 336. [Training evidence](../assets/research-evidence/pond-fresh-motor-v1)

**Training on 15–30° requests retained existing skills and added no turns.**
Two matched eight-update CUDA PPO arms practised 15°, 20°, 25° and 30° in
both directions. The second applied the existing course factor to the
speed term as well as forward progress during turning. Both passed 3/16
fixed turns and 1/6 of the fixed ±15°/30° cases. Mean course error across
those six was 10.60° with the original reward and 10.62° after the change.
Every 30° case stayed below 10° tilt and completed with 7.68–7.87 mm/s of
projected speed. They finished 10.52–15.10° short and exceeded the 1 mm
depth criterion. All 20 fresh swimming and rest cases and 28 required
long-swim windows passed in each arm.

The two trials took 6.29 and 4.23 seconds end to end, with about 2.04 seconds
of training each. Neither qualified for adoption. Godot Details shows the
recorded result and motor 336 remains active.
[Matched training evidence](../assets/research-evidence/pond-336-medium-turn-v1)

A matched 0.65-second replay isolated the two pitch channels. Replacing
both with the corresponding gentle-turn streams while preserving the sharp
turn's yaw commands lowered peak tilt on the four ±60°/90° cases from
11.54–14.77° to 5.02–9.22°. Rear pitch alone worsened the +90° case.
The combined change did not establish successful steering. The diagnostic
matched 14,310 archived values exactly before substitution and used
274 controls in 0.43 seconds with no optimizer calls.
[Joint replay evidence](../assets/research-evidence/pond-pitch-pair-causal-v1)

**Separating the swimming direction from the turn target kept the creature
upright through the sharp-turn tests.** After eight CUDA PPO updates the
eight ±60°/90° cases stayed below 9.44° tilt and 0.25 mm depth error. All
sixteen turns ran to completion. Only one turn passed because the candidate
continued nearly straight, with 74.97° mean course error on the sharp cases.
All 20 swimming and resting cases passed fresh, including all 28 required
long-swim windows. Training took 2.03 seconds and the full trial with
physical checks before and after training took 7.95 seconds. Godot Details
shows the result and keeps motor 336 active.
[Trial evidence](../assets/research-evidence/pond-336-course-context-v1)

The matched pitch replay reconstructed the native warm-up state and matched
14,310 archived values exactly. Substituting only a gentler front-pitch
command in the first 0.65 seconds reduced peak tilt in all four sharp cases.
The two rightward cases stayed below 10° during the diagnostic interval.
Their COM did not make the requested turn. The replay ran 170 controls in
0.41 seconds without training.
[Pitch replay evidence](../assets/research-evidence/pond-front-pitch-causal-v1)

A closed-loop check used the true request for motor 336's two yaw outputs
and measured swimming direction for its two pitch outputs. It completed all
16 tests in 0.55 seconds with zero training. Sharp-case tilt stayed below
10°, but the final COM course fell well short of the requested angles. It
passed one gentle turn and no sharp turns.
[Closed-loop check](../assets/research-evidence/pond-yaw-pitch-observation-check-v1)

**Direct retraining preserved swimming and rest and retained 3/16 turns.**
An eight-update native CUDA PPO trial fine-tuned a separate copy of motor
336 after verifying exact initialization. The candidate passed both ±5°
cases and the −15° case. It passed 0/8 sharp turns. Mean sharp-course error
was 37.47°, compared with 37.59° for the saved motor. Both +90° cases stopped
at the depth limit. The candidate passed four short swims, both long swims
with all 28 required windows, and 14 rests in a fresh evaluation.

Training collected 262,144 transitions in 2.11 seconds. Eight concurrent CPU
workers ran the unchanged 36-case assessment in 1.68 seconds, for a 4.51-second
trial. We retained the earlier archived-baseline binding failure, which ran
zero physics controls and zero optimizer updates. Godot Details shows the
direct-retraining result. The package still runs the original motor and
holding gain. [Evidence](../assets/research-evidence/pond-336-direct-retrain-v1)

**The early posture trial finished without improving turn passes.** Eight
native CUDA PPO updates took 1.77 seconds and the trial including fixed-turn
evaluation took 5.53 seconds. The candidate passed the same two ±5° cases as
the matched original-reward run, with no passes on the eight ±60°/90° cases.
Average sharp-turn course error rose from 37.19° to 37.35°. Average peak tilt
fell from 16.33° to 16.28°, and every sharp case crossed 10° at the same 5 ms
sample in both runs. Both +90° cases still reached the depth task limit.

The trial added a bounded posture cost above 5° during active turning. It
changed only the separate four-output residual network. The evaluator
confirmed exact inactive bypass and reused the original straight-swimming
and resting checks. Godot Details shows the result and still runs motor
336. [Trial evidence](../assets/research-evidence/pond-four-posture-v1)

**The four-output course-rate comparison completed eight PPO updates per arm.**
Each arm trained in about 1.82 seconds, collecting 262,144 transitions. Both
passed 2/16 fixed turns and 0/8 direct 60°/90° turns. Mean course error on the
eight sharp cases was 37.19° with the original reward and 37.39° with the
course-rate term. The original motor passed 3/16. Both new trials are closed.

The trial practised ±15°, ±30°, ±60° and ±90° from the first request. Each arm
recorded 493 starts, including 246 sharp turns. Both sets of large-turn
checks crossed 10° tilt by 2.15–2.65 s, before exceeding 1 mm depth error.
The two +90° cases per arm stopped at the 5 mm depth task limit. This points
to early posture control as the next measured failure to address.

The four-output archive replay matched all 32,768 transitions in 2.32 s.
Each training and evaluation process finished under four seconds. The
original controller bypass during straight swimming and resting was verified
exact, so the evaluator reused archived retention instead of repeating the
full suite. Godot Details shows the recorded result with motor 336 still
active. [Comparison and checkpoint evidence](../assets/research-evidence/pond-four-course-rate-v1/comparison.json)

The previous yaw-only and four-output arms closed after 32 updates each. The two-output
yaw head and the four-output head each finished at 2/16 fixed turns, compared
with 3/16 before training. Motor 336 and its holding gain stayed frozen.
Straight swimming and resting bypass the residual, with exact inactive
equivalence checked before archived retention evidence was reused. Neither
arm met the turn-improvement trigger for a fresh full swimming/resting suite.
The registered Godot swimmer continues using the original saved motor.

Conservative swept-clearance rejection passed its matched CPU/CUDA
benchmark. One late-state control across 512 worlds fell from 149.9369 ms
to 2.0219 ms. Earlier-state and bank-contact timings differ. This 74.16×
result describes that control workload. The first two full-collector
attempts hit the four-second cap before issuing any physics. Sharing the
device terrain queries reduced the CUDA module from 36.12 MB to 14.15 MB.
The first cold module probe passed in 2.10 s, the matched physics check in
2.49 s, and the full saved 32,768-control rollout in 0.42 s from a new process
after those gates. The replay matched its reference and ran zero optimizer
updates. The training mode requires a separate sealed PPO allocation.
Full PPO training time is still unmeasured.
[GPU results and evidence](GPU_CLEARANCE_RESULTS_2026-11-24.md) · [Residual protocol](POND_RESIDUAL_PPO_PROTOCOL_2026-11-24.md) · [Motor input audit](MOTOR_336_INPUT_AUDIT_2026-11-24.md)

The course-rate comparison used the independent review's proposed reward
factor on positive active turns. The desired rate was signed course error
divided by two seconds, limited to ±10°/s, with a 7.5°/s error scale.
Existing alignment, speed, depth and posture scoring stayed in the objective
and both arms used the same practice schedule.

## Previous half-second feedback exercise

**Eight GPU PPO updates and all fixed skill checks finished in 10.78 seconds.**
The half-second feedback candidate stabilized five right 10° practice requests.
Its independent score stayed at 3/16, with all four short swims, 28 required
long-swim windows and 14 rests retained. The registered Godot app still plays
original motor 336. Optional steering checks are in Swim → Details.
Publishing the record and verifying Godot finished after a script repair,
49.82 seconds from the original launch. [Exercise, checkpoint and timing](POND_TURNING_HALF_SECOND_RESULTS_2026-11-24.md)

## Previous exercise with repeated heading requests

The original saved motor passed four small left/right turns from two
starting poses. A separate candidate completed 32 GPU PPO updates using
repeated heading requests. Practice increased from 138 to 274 starts per
training minute, with zero stabilized training completions. The candidate
retained all 28 required long-swim windows, four short swims and 14 rests.
It passed the same 3/16 independent turns. Reliable autonomous navigation
remains open. [Repeated-request exercise, timing and checkpoint](POND_TURNING_REPEATED_REQUESTS_RESULTS_2026-11-24.md)

## Previous exercise with a course-sensitive reward

**The course-sensitive PPO exercise completed 32 updates and qualified
three of 16 turns.** The 512 GPU worlds collected 1,048,576 transitions in
282.51 seconds of training-process time, or 3,712 transitions/s. All five
checkpoints retained 28 long-swim windows, four short swims and 14 rests.
The visible swimmer uses the original motor 336. Whole-pond navigation
remains unqualified. [Course-sensitive results and checkpoint](POND_TURNING_PPO_COURSE_RESULTS_2026-11-24.md)

## Second exercise with restored straight-swim feedback

**The second exercise completed all 32 native GPU PPO updates.** Restoring
sideways feedback brought the untrained candidate back to 28/28 required
long-swim windows. All five assessments, including update 32, retained those
windows, four short swims and 14 rests. Turning stayed at 3/16. The registered
Godot project continues to use the preserved motor 336. The trained checkpoint
is saved separately for research.
[Second exercise, measurements and evidence](POND_TURNING_PPO_V2_RESULTS_2026-11-23.md)

## First exercise with heading-only moving requests

**Food-free turning training reached update eight and stopped at its first
retention check.** In the first long straight swim the candidate traveled at
8.26 mm/s in the final window, but drifted 12.28 mm sideways in 60 s. The lane
limit was 2 mm. Before its first optimizer update, the candidate had already
drifted 11.78 mm in the same test. Its moving observation removed the horizontal
position error that the saved motor used for course correction.

The registered Godot project loads the original motor (336, with its learned
holding gain) on runtime 4. The saved actor retained four short swims, 14 rests
and all 28 previously passing long-swim windows on that runtime. All 36 CPU
cases and all eight continued CPU/CUDA trajectory comparisons passed.
[Shoreline verification](SHORELINE_RUNTIME_V4_RESULTS_2026-11-23.md)

### First candidate exercise

The standalone Release trainer `build/pt31/native/Release/pond_ppo.exe` ran
on the RTX 5070. It statically links the worktree's `pond_ppo_gpu_core.lib`
and CUDA runtime. The world-step kernel ran 16 blocks of 32 threads per control,
one thread per physical world. One shared actor served all 512 worlds. World
states, servo state, rollout buffers, networks and Adam moments resided on the GPU.
The project's tiled GEMM, batched actor/critic, GAE, PPO and Adam ran on CUDA.
The CPU coordinated launches, validated the simulation independently, and
wrote the evidence. Godot played one saved motor independently of training.

Each update collected 64 controls per world and made four passes with minibatches
of 4,096. Across eight updates this produced 262,144 transitions, 2,621,440
physical substeps and 256 actor plus 256 critic Adam calls. The first failed
retention check ended training. Candidates 0 through 8 and all eight rollout
batches are saved under `build/turn31`. The highest final-rollout approximate
KL was 0.000860 (limit 0.05).
[Candidate protocol](POND_TURNING_PPO_PROTOCOL_2026-11-23.md)

### Matched skill checks before and after PPO

| Skill | Candidate before PPO | Candidate after eight updates |
| --- | ---: | ---: |
| Short straight swims | 4/4 | 4/4 |
| Rest on command, including two five-minute holds | 14/14 | 14/14 |
| Long straight swims | 0/2 | 0/2 |
| Previously passing long-swim windows retained | 6/28 | 6/28 |
| Requested turns | 3/16 | 3/16 |

Both checkpoints passed the same turns from pose 0: −15°, −5° and +5°.
For the −30° and +30° requests from that pose, the trained candidate produced
7.71 and 7.80 mm/s of projected COM speed but missed the requested courses by
10.63° and 15.23° (limit 5°). Both +90° cases stopped at the depth limit.

The two 60-second straight swims used identical starts, requests, corrected
physics and candidate observation semantics. Forward speed below is the final
four-second mean projected COM speed. The other three measures are maxima
over the entire swim. Arrows go from update 0 to update 8.

| Starting pose | Lane error (mm) | Forward speed (mm/s) | Depth error (mm) | Tilt (degrees) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 11.778 → 12.281 | 8.225 → 8.256 | 0.461 → 0.470 | 8.925 → 8.916 |
| 3 | 9.435 → 9.930 | 8.227 → 8.258 | 0.455 → 0.464 | 9.477 → 9.464 |

Both candidates exceeded the 2 mm lane limit while meeting the final-window
speed, depth and tilt thresholds. PPO slightly increased sideways drift,
speed overshoot and depth error in both fixtures. Peak tilt fell slightly.
The skill pass counts stayed the same. The original motor on the corrected
runtime retained all 28 of its previously passing windows.

The official checkpoint-eight test stopped on the first long-swim failure
after five cases, as specified. Separate frozen-weight evaluation then
measured the 31 previously unattempted cases from the same allocation.
Together they used 36,685 controls, 366,850 substeps and 8.085 s of CPU
evaluation time. No case was repeated and the stop decision stands.
Raw before-and-after data are in `build/turn31/baseline0`,
`build/turn31/eval8` and `build/turn31/characterization8`.

The next motor experiment should restore the saved motor's lateral-error
input on straight requests, verify the inherited actor recovers its long-swim
performance and keep the turning objective learned. This targets an observed
input difference without changing body physics or extending this run.

### Timing

| Measured work | Duration |
| --- | --- |
| Eight-update training command | 3.287 s, about 79,747 world-controls/s including checkpoints |
| Rollout collection | 2.557 s, including 2.386 s of GPU physics. The remaining 0.172 s includes inference, sampling, other rollout kernels and waits. |
| PPO optimization interval | 0.141 s. The timer covers minibatches and the final KL audit. GAE ran before this interval. |
| Rollout readback and CPU reward aggregation | 0.026 s |
| Independent CPU checks | Shoreline 21.779 s. Frozen candidate baseline 8.199 s. |
| Fixed-input CPU/CUDA comparison | 16.001 s wall, including 13.413 s of GPU physics and 1.706 s of evidence work. |

Training wrote 94.88 MiB of binary batches and checkpoints. The training
driver measured no independent disk-write or inference-only interval. The CUDA
timings above overlap collection and must not be added to total elapsed time.
The 9.817 s training budget charge includes initialization and a five-second
checkpoint reserve. Raw timings are in `build/turn31/updates-1-8/updates.csv`.

Recorded training data showed zero contact controls, zero controls within
10 mm of the bed and zero stalls among 172,753 post-warmup moving controls
(stall threshold 3 mm/s). Moving episodes occupied 3–8 grid cells over the
observed portion of each episode. Whole-pond coverage, perimeter looping and
uninterrupted navigation require a separate navigation test.

### Earlier product and research history

**Latest product change: untimed Godot Swim installed and inspected.**
The saved motor and physical model are unchanged. A distinct interactive
reset_untimed_swim path removes episode completion while preserving requests,
body/servo/filter state, ordering/finite checks and original pond guards.
Legacy finite reset(false) and Rest/research scorers remain unchanged.
One [bounded product check](UNTIMED_SWIM_RESULTS_2026-11-23.md) passed:
509accepted/510attemptedcontrols,5100executedsubsteps,25.45s/188.907mm, then
the original supported-domain stop. First160poses match old CPU evidence
within4.998e-12 (2e-6limit); pause/resume preservedstate.333pure bookkeeping
and160zero-physics UI assertions pass; an independent raw-data audit passes.
Actual Godot4.4.1/updatedDLL was reopened in the correct live project, inspected
paused with Swim selected and measurements visible. Saved policy hashes match;
no optimizer or research case ran. The product check is closed. Repeated turns,
indefinite pond navigation and the blocked88-case comparison remain unverified.

**V2 CLOSED: comparison blocked before physics.**
The [v2 report](FROZEN_INTERFACE_COMPARISON_V2_RESULTS_2026-11-23.md) records
passing fixed-state arithmetic after isolated FMA/cbrtf rounding corrections,
then a0.096864s exit2 during evidence-directory enumeration. Nested paths reach
356characters and the executable lacks longPathAware. No probe-started/native
result was created:0 physical controls/substeps,0/88 interface cases, no winner.
Corrected-runtime original swimming/rest retention is unassessed, not passed.
The single-process allocation is closed; no restart or training followed.
Preserve197frozen causal files and all failed evidence. Nextprepare long-path
support plus a final-tree native inventory preflight before a separately
authorized unchanged gate/retention/comparison. No motor/chooser optimizer may run.
All10457protected original files passed the post-attempt hash check; saved
checkpoints, old sources and failed-run evidence are unchanged.
Godot4.4.1 in the correct worktree was refreshed and visually inspected paused
with the launch stop,0/88 and unassessed retention visible in Details.27parser,
26exporter and64rendered assertions passed across four sizes with0extra physics.

**Controlled comparison CLOSED at the CPU/CUDA gate.** The
[independently verified result](FROZEN_INTERFACE_COMPARISON_RESULTS_2026-11-23.md)
records214 controls/2140 substeps and0/88 main trajectories. At straight-case
control107, global-X angular-rate difference2.30819e-5rad/s exceeds the fixed
2e-5 tolerance despite bit-identical commands. No interface winner, policy
adoption or retraining exists. All10183 protected files are unchanged.
The next question is backend arithmetic agreement, not another PPO allocation.
The single attempt is closed; no retry or unused-budget reuse is authorized.

**Scope of the closed attempt:** the user approved the saved-motor
lane-following versus heading-only comparison. Its
[protocol](FROZEN_INTERFACE_COMPARISON_PROTOCOL_2026-11-23.md) fixes
88 trajectories plus a fresh CPU/CUDA gate, 35,200 controls / 352,000 substeps,
240 seconds native process and 512 MiB evidence. The gate failure closed that
allocation. Godot Details now exposes the verified stop and 0/88 main cases.
Root observed the actual worktree app paused with the updated Details;
34 parser and 60 rendered assertions passed with zero additional physics/PPO.

The [combined continuous-swimming plan](CONTINUOUS_SWIMMING_PLAN_2026-11-23.md)
records the intended route: a bounded matched interface comparison, conditional
shared-motor PPO, then a bank-aware chooser above a qualified motor. Backend
agreement must now be addressed before proposing a fresh comparison. No
retraining or future execution is authorized by that saved plan.

At the user's explicit request, the [living idea register](IDEA_REGISTER_2026-11-23.md)
preserves their goals, both PDF reviews, the third pasted review, critiques,
alternative designs and exact original source copies/hashes. Those proposals
are not blanket authorization to train, alter physics or publish. Prior
capability/results below remain unchanged.

The user-approved [requested-turn check](FROZEN_REQUEST_TURN_RESULTS_2026-11-23.md)
is closed and independently verified: 22 cases, 5,782 physical controls /
57,800 substeps, 13.7060028 seconds of process time. All four matched-command
CPU/CUDA prechecks passed. Small +/-5-degree requests maintain 7.75–7.83 mm/s
with depth below 0.67 mm and tilt below 9.36 degrees. +/-15-degree requests
slow and fail to settle accurately; +/-30-degree requests slow to 2.20–2.34 mm/s.
All eight +/-60/90-degree cases stop on the 20-degree tilt guard. There are no
hard physics faults, bank/depth terminations, PPO updates or actor replacements.
Proof: `06bf4c4dd44b597a9bdbae8f93e3708b5cf25e8ecc3bf7745973e2ea5ef3acfb`.
Godot receives the portable verified outcome; continuous pond swimming remains
unqualified. Sustained requested turns in the same motor are the next learning
need. Repeated incremental requests and whole-pond navigation are untested;
no further physical study or training is authorized by this completed check.

The [second-AI review handoff](AI_HANDOFF_2026-11-23.md) records the user's
bank/object-sensing reward idea and eventual bank climbing. The full-motor
requested-turn proposal is unexecuted source preparation: its standalone CUDA
target now compiles with warnings as errors, and its separate task passed
2,615 synthetic CPU assertions. No new full-actor CUDA numerical fixture,
physical rollout or Adam update has run. Its actor42 has no bank observations;
it cannot by itself deliver autonomous pond navigation. Fresh physical-gate
implementation and independent calibration/training/optimizer-ledger auditing
remain unfinished. The draft is not ready for physical execution or adoption.

The earlier [food-free continuous-swimming study](CONTINUOUS_POND_RESULTS_2026-11-23.md)
is closed and unqualified: 64 native GPU PPO updates / 632 Adam steps completed
without a physics fault, but the candidate passed 0/16 sixty-second starts.
It learned to slow/stall instead of making dependable moving turns. The
sixteen-second objective improved while sustained motion deteriorated.
All old native swimming/recovery gates and all 14 holding cases passed again.
Final independent evidence verification passed (qualified=false); no new policy
is adopted. Details shows the portable verified rejection alongside the active
saved swimmer. The original frozen sources/GUI remain in the causal snapshot.
No reserved 30-minute validation, ablation or viewer physical capture ran.
Total actual spend was 75,555,675 controls / 755,025,046 substeps and 232.991457 s
combined native process time. The old calm swimmer, camera, zoom and saves stay
available. The subsequent narrow turning check is reported above; no new trial
follows automatically.

The [design audit](CONTINUOUS_POND_DESIGN_AUDIT_2026-11-23.md) now holds the
unexecuted V2 proposal: early-failure reward, bounded target authority and
removed persistent heading/lane feedback remain unresolved. The next lesson
must establish requested left/right turns before whole-pond learning. This is
an audit decision, not a claim that turning is physically impossible.

The [turning-check preparation](FROZEN_REQUEST_TURN_PREPARATION_2026-11-23.md)
preserves the frozen inputs and zero-integration checks made before its explicit
approval. Actual execution stayed inside 7,360 controls / 120 seconds / 128 MiB;
its old allocation is closed. The running saved swimmer remains unchanged.

The [V2 source](CONTINUOUS_POND_V2_PROTOCOL_2026-11-23.md) was prepared
with 60-second credit,80 state/depth coefficients across all four existing
outputs and ordinary failed-episode guards for stopping/depth/tilt. Native
compilation, CUDA zero-integration checks and independent preparation proof
`d25c1d99212317160facc6822a6f445e7cfda0f606a1703b19ead4f2037d9bfa`
pass with zero physical/optimizer steps. All physical entry points reject
without a fresh protocol-bound user authorization. No such authorization exists,
and the authorization writer also refuses the explicit design-hold marker.

The product mission is an evolving reinforcement-learning creature that users
can interact with, using its training and new experience to adapt and thrive.
Swimming in currents is a core aquatic requirement alongside dependable
still-water movement. Motor research is a foundation for the interactive learner.

Latest November 23 presentation update: the aerial camera starts close to the
creature, with manual zoom and a separate side angle. The rejected whole-pond fit
is superseded. An opaque header provides measured 11.16:1 title and 5.53:1 status
contrast. Four rendered viewports pass 140 camera/UI assertions with zero physical
controls. These changes affect no policy or learned capability.

The later gait-v1 attempt is also closed: its closed-loop CPU/CUDA comparison
stopped after 960 controls / 9,600 substeps, before calibration or PPO. The first
distal-yaw-rate difference was 2.0951e-5 rad/s against the fixed 2e-5 limit;
legacy/identity CPU states were exact and physical step status remained valid.
The independently audited rejected archive is
`assets/ppo-four-axis-checkpoints/gait-pond-2026-11-22-v1-rejected`.
Goal-directed turning, corrected gait and qualified current swimming remain
outstanding; the proposed combined study has not run and no new actor is adopted.

This minimal-foundation worktree is the active motor research project. The
original checkout remains the preserved legacy pond. Native C++/CUDA owns PPO
and physical simulation; Godot presents native state. The intended architecture
remains one goal chooser and one reusable request-conditioned motor. The reduced
project currently exercises the motor with scheduled requests; it has no
integrated chooser or interactive learning worker.

The [corrected v2 current study](CURRENT_SWIM_V2_RESULTS_2026-11-22.md) is closed:
its fresh 26-fixture CPU/CUDA physics gate passed at the original tolerances,
then 32 native PPO updates improved original current-swimming cases from **4/16
to 8/16**. All eight remaining failures miss the 7.2 mm/s minimum ground speed;
five also exceed the 2 mm lane limit. Sixteen learned flow-residual means extend
the same frozen four-output motor. No critic was used. This is actual restricted
parameter learning, not a fully trainable body network or qualified current
competence. The final policy is rejected for adoption. Withheld current and
64-second current endurance suites did not run because 16/16 was not reached.
Independent saved-evidence/closure verification passes all 32 training batches,
32 current assessments, 33 selected-size policy states and 988 SHA bindings.
Final calm retention passes six holds, four short swims and the same 28/30
long-window keys. All 6,482 protected prior files and both causal seals are
unchanged; this audit pass validates the rejected result, not current competence.

The approved GPU benchmark selected **16,384 worlds**, about **500,294 control
steps/second** including evidence writes. Total spend was **89,566,320 controls /
895,663,200 substeps**, 32 PPO updates and 344 Adam steps; combined process time
was 199.267 seconds of the 900-second cap. Across 181 one-second telemetry samples,
GPU activity peaked at 100% but averaged 25.27%; evidence writes and high
register/local-memory use limit sustained use. This is not full GPU efficiency. All unused
allowances are closed. No retry, new study, production adoption or publication
is authorized by this result.

The earlier [v1 failure](CURRENT_SWIM_RESULTS_2026-11-22.md) remains preserved:
a tiny CUDA buoyancy-rounding drift exceeded the fixed agreement limit after
2,634 controls, before PPO. V2 explicitly versions that arithmetic correction
without changing the old calm path, body, torque caps or acceptance gates.
The viewer retains the qualified calm-water package and presents v2's latest
result separately in Details. Current holding, changing flow and disturbance
recovery remain unvalidated. The world's 7.5 mm/s configuration limit does not
establish motor ability; v2 study conditions were bounded to 2.5 mm/s.

## Preserved swimming baseline

### Visible gait feedback — November 22

The user wants the creature in its own persistent pond world and identified the
current "crooked V" swimming as a product problem. Saved calm-swim evidence
confirms a sustained learned bend: in both 60-second cases, from 4–60 seconds,
distal pitch averages -27.73 degrees, ranging from -37.94 to -16.92 degrees and
remaining negative throughout. The source is
`build/ppo/learned-amplitude-2026-11-22-v1/training-started/assessment-7/all-cpu-poses.csv`
(category `long`, both cases, controls 80–1200). The short-swim controller tracks
its bent target with about 0.32 degrees mean error, so poor servo tracking does
not explain it. Reset pitch is zero, and Godot displays native link quaternions
unchanged. The rectangular fin emphasizes the angular shape, but its axes match
the physical model.

The current reward constrains head posture, speed, depth and path; a sustained
distal-pitch bias is permitted. Existing acceptance results remain valid within
those declared gates; they do not establish natural gait quality. Review a
warm-started motor-learning change for balanced tail movement while retaining
travel and holding. Do not force every joint straight or hide the actual bend
with rendering. The exact zero-flow current residual cannot correct the calm
gait. This diagnosis used existing source/recordings only: no new simulation,
training, geometry, renderer or policy change occurred. The integrated pond and
interactive learner remain product work beyond the current inspector.

**Latest result:** the [learned-amplitude study](HOLD_LEARNED_AMPLITUDE_RESULTS_2026-11-22.md)
qualified calm holding from rest: 6/6 original 64-second cases, 6/6 withheld
64-second cases and both uninterrupted 300-second holds. The initial deterministic
policy passed 0/6. Seven native PPO updates learned two amplitude-distribution
parameters while the 336 body network stayed frozen. All four short swims and
the same 28 long windows remain byte-identical. Training is stopped. This is a
bounded research result, not moving-start braking, disturbance/current recovery,
a fully trainable shared network or automatic production adoption.

Canonical checkpoint 336 is unchanged, SHA-256
`810DBD593CE39475CDD6E95B709BEF3FDB34D50C9FCBBB2C345C7A8882A0BEF0`.
It passes four short swimming cases and 28 of 30 long-swimming windows. The two
startup-speed windows still fail, so this is not complete formal swimming
acceptance. The additional five-minute evaluation passed 148 of 150 windows,
with the same startup limitation. No holding actor has been accepted for the
ordinary experience. The separately authorized research inspector uses an
explicit, distinct v2 package for its frozen 41-input backbone and two learned
amplitude-distribution parameters. It must not reinterpret a historical
checkpoint as that package. The current viewer starts paused; Play advances
native physics with saved weights. This is not background learning or
production adoption.

## Completed evidence through November 21

| Study | Actual outcome | Interpretation |
|---|---|---|
| November 4 compatible 41-input holding and reward-scale comparisons | No accepted holds; scaled comparison retained swimming | Input migration and critic conditioning do not demonstrate holding. |
| November 4 hold from rest | 80 critic-only steps, eight PPO updates; 0/6 holds; 4/4 short swims and 28/30 long windows | Candidate rejected. Its report also records missed delivery of the pre-PPO calibration update. |
| Still-water feasibility | Neutral targets passed 6/6 original 64-second cases; selected small stroke also passed 6/6 | Holding is physically feasible in these starts. Neither command sequence is a learned policy or evidence of disturbance/current recovery. |
| Reset-20 calibration | 80 critic-only steps; stopped on the fixed hold-bias gate | No PPO or candidate evaluation. |
| Task-normalized critic | 80 critic-only steps; failed to beat the held-out constant comparator | No PPO or candidate evaluation. |
| Critic-free measured baseline | Phase A passed; Phase B completed eight actor updates, 0/6 holds, 0/4 short swims, 11/30 long windows | Rejected; removing critic fitting did not resolve learning/retention. |
| Paired hold durations | Three paired updates; A20 retained 4/4 short swims and 28/30 long windows; B20/60 dropped to 2/4 short swims; both 0/6 holds | Both arms stopped at B's swimming-regression gate. No winner or adoption. |
| Reward audit | Neutral scores better than the failed actor within 350 ms and over 64 seconds; drifting then stopping still incurs anchor cost | The tested reward ranks the desired behavior correctly. Exploration and policy credit assignment remain unresolved. |

The paired duration study used 156,960 controls / 1,569,600 substeps including
calibration, three actor updates and 240 Adam steps per arm, zero critic calls
or critic optimizer steps, and no retries. Each arm first breached the holding speed
limit at 0.35 seconds in all six final cases. All previous budgets are closed.

Primary evidence remains in its original locations; Git does not preserve ignored
`build/` data:

- [Hold-from-rest report](../assets/ppo-four-axis-checkpoints/rest-hold-336to344/REPORT.md)
- [Still-water feasibility](../build/diagnostics/still-water-feasibility-2026-11-21-v1/REPORT.md)
- [Reward audit](../build/diagnostics/reward-audit-2026-11-21-v1/REPORT.md)
- [Reset-20 calibration](../build/ppo/rest-hold-reset20-336to344-2026-11-21-v1/REPORT.md)
- [Task-normalized critic](../build/ppo/rest-hold-reset20-task-critic-336to344-2026-11-21-v1/REPORT.md)
- [Measured baseline Phase A](../build/ppo/rest-hold-reset20-measured-baseline-336to344-2026-11-21-v1/PHASE-A-REPORT.md)
- [Measured baseline Phase B](../build/ppo/rest-hold-reset20-measured-baseline-336to344-2026-11-21-phase-B-v1/result.json)
- [Paired duration results](../build/ppo/rest-hold-duration-pair-2026-11-21-v1/phase-B-started/rounds.jsonl)
- [Paired duration closed accounting](../build/ppo/rest-hold-duration-pair-2026-11-21-v1/phase-B-result.json)

## November 22 completed work

The user authorized a saved-data audit, current status documentation and one new
training exercise. The completed [saved-data audit](HOLD_SAVED_AUDIT_2026-11-22.md)
finds zero all-four-axis commands within +/-0.03 across 30,720 training holding
rows, with no sustained near-neutral sequence. Pooled horizon-dependent offsets
account for 60–67% of held-out holding residual energy. Independent gradients do
not demonstrate that shared-policy interference caused the swimming regression.
The audit advanced no physics and applied no optimizer updates.

The [new finite protocol](HOLD_CREDIT_PROTOCOL_2026-11-22.md) tested a single copy
of checkpoint 336 with task/pose/duration/age-conditioned baseline means and
recomputed fixed residual scales. It bundles centering and normalization; it
does not change exploration or isolate their causal effects. Maximum eight
updates, 188,640 controls maximum, retention assessment after each update, no
retries or adoption. Calibration passed. The exercise then completed two PPO
updates / 160 actor Adam steps and stopped when short swimming fell to 0/4.
Holding remained 0/6; the exact 28 passing long-window keys remained intact.
Total spend was 62,880 controls / 628,800 substeps; no physical/numerical fault
or critic update occurred. The candidate is rejected and the remaining budget
is closed. [Measured results](HOLD_CREDIT_RESULTS_2026-11-22.md) record gates,
counts, uncertainty, hashes and evidence locations.

The user then explicitly authorized addressing exploration and one additional
bounded exercise. The [exploration design](HOLD_EXPLORATION_DESIGN_2026-11-22.md)
uses a frozen 336 backbone and four fresh learned output coefficients, initially
one, plus positive stochastic amplitude retained through each true holding
segment. Swimming computation remains exact; no neutral behavior is installed
in the initial deterministic actor. Sampling and conditional AR probabilities
include the actual amplitude and previous mean. This is restricted policy
parameter learning, not a fully trainable shared network retaining skills.

The [completed exploration exercise](HOLD_EXPLORATION_RESULTS_2026-11-22.md)
passed calibration with 102 complete quiet one-/three-second segments and
86.8359% held-out low-speed occupancy. It then completed all 32 native CUDA PPO
updates and 2,560 new-parameter Adam steps. All 32 deterministic assessments
passed 0/6 holds; all four short swims and the same 28 long windows were retained
with byte-identical swimming traces. Final holding still travels at
2.4485–2.5892 mm/s during the final eight seconds, drifts 19.3023–20.4295 mm in
that window, and exceeds the depth limit in all six cases. Every acceptance
assessment used amplitude one and no sampling noise. The candidate is rejected.

The exact closed spend is 691,680 controls / 6,916,800 substeps, zero collection
or training critic calls/steps, no retry or extension. Independent saved-artifact
verification passes all 32 updates and 33 gain/Adam checkpoints. Native elapsed
accounting is 84.0649 combined seconds, below 120. The unchanged canonical
checkpoint, all 5,256 prior artifacts and all 76 frozen execution inputs are
preserved. Later authorized GUI/build changes are separate from the executed
source snapshots. No new experiment follows automatically.

Recorded exact-pose inspection and an explicit opt-in live frozen research
candidate are separately authorized GUI work. They do not adopt a failed actor
as a successful holding controller or perform background learning. GUI rendering,
interaction and package checks are reported separately. Nothing was published,
merged or deployed.

## Latest learned-amplitude qualification

After the failed short-segment exploration exercise, the user explicitly approved
learning the amplitude itself and matching training to full-duration holding.
The [new protocol](HOLD_LEARNED_AMPLITUDE_PROTOCOL_2026-11-22.md) samples one
Gaussian latent per complete 64-second episode and applies its sigmoid amplitude
to the same four frozen body-network outputs. Native PPO credits the whole
episode once. Its current-batch leave-one-out baseline excludes the episode's
own return and never conditions on amplitude. One independent global calibration
scale stays fixed. There is no additional per-control action noise or teacher.

Calibration produced 52 complete passing 64-second episodes out of 256, while
the initial deterministic amplitude 0.99 failed all six original holds. Update
7 learned deterministic amplitude **0.26211655** and first passed all six
original cases. PPO stopped immediately; six withheld cases and both 300-second
cases then passed without another update. The five-minute holds preserve the
same anchor through all 6,000 controls. Their worst peak speed is 0.091504 mm/s
and anchor error 0.385946 mm, within the unchanged 0.5 mm/s and 2 mm limits.

Exact spend: **2,734,560 controls / 27,345,600 substeps**, seven PPO updates,
112 fresh two-parameter Adam steps and zero collection/training critic calls or
updates. Combined native time was 43.3575 seconds. Independent verification
passes all seven updates, eight policy states, all acceptance gates, scalar
likelihoods, returns, LOO advantages and physical counters. All 81 frozen inputs
and canonical checkpoint 336 remain unchanged. Remaining study allowance is
closed; no extra training or production replacement follows automatically.

Only the amplitude-distribution parameters learned; swimming computation was
structurally frozen and its traces remained identical. This result supports
calm holding from rest in the declared cases. It does not prove arbitrary
arrival/braking, exact target recovery, currents or indefinite stability.
The saved qualified candidate may be inspected in the native research viewer;
frozen playback is not ongoing learning. Viewer validation is separate.
# Isolated native diagnostic foundation

The minimal-foundation branch/worktree has grown into substantial flexible-tail
pond and chooser research. Preserve that work, motor 88, all checkpoints and the
original pond. A new bounded native diagnostic is being added alongside it; it
is not a third restart or a replacement product. Current source, not the October
plan wording, defines the diagnostic subject: the flexible-tail body already
used here. The October contact-v2 study used another body/contact path, so its
failure does not diagnose flexible-tail behavior.

Contact-v2 is stopped. Its 0.5 mm overlap gate failed on rolled fixture 5 at all
three tested substeps: head overlap was 0.588119 mm at 0.185 s (5 ms), about
0.506610 mm at 0.185 s (2.5 ms), and 0.513539 mm at 0.18625 s (1.25 ms). CPU
and CUDA both failed; 4,440 substeps ran, while full five-second trajectories,
support-window acceptance, free-water comparison and all new motor training or
evaluation remained unrun. These are measured results for the stopped study,
not a conclusion about the flexible-tail model. See `MOTOR_V2_RESULTS.md:64-82`
and `:89-129`, plus `build/motor-v2/2026-10-30-v1/contact-run.log:1`.

The proposed utility lives under `tools/diagnostic-foundation/`, steps only
explicit bounded native hold/yaw/pitch commands, and saves a versioned physical
state separately under the user's local application data. It does not call PPO,
alter physics/contact limits, use motor 88, or change a pond entry/save format.
The full field list, acceptance criteria, stop boundary and counterargument are
