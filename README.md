<p align="center">
  <a href="https://cudarl.drewclark.io">
    <picture>
      <source media="(prefers-reduced-motion: reduce) and (max-width: 640px)" srcset="docs/readme/header-phone-still.svg">
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/readme/header-still.svg">
      <source media="(max-width: 640px)" srcset="docs/readme/header-phone.svg">
      <img src="docs/readme/header.svg" width="100%" alt="Tadpole Pond. It learned to swim. It learns to eat while you watch. A mint-green tadpole swims across a dark pond, leaving a gold trail.">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://cudarl.drewclark.io"><b>Watch it swim in your browser</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/life423/CudaRL-Arena/releases/tag/v0.2.0-preview.1"><b>Download for Windows</b></a> &nbsp;·&nbsp;
  <a href="https://drewclark.io"><b>Andrew Clark’s portfolio</b></a>
</p>

Tadpole Pond is a simulated creature that learned to steer and explore its pond by trial and error. Drop food in the Windows app and it starts learning to eat, live, on your own graphics card.

The physics, the neural networks and the training are written from scratch in C++ and CUDA. **No Python. No PyTorch.** The training code’s only GPU library is NVIDIA’s CUDA runtime.

- **One native program.** The simulated ponds, the networks and the training updates all live in GPU memory.
- **1,024 ponds at once.** The last stage of swim training ran 1.99 billion physics steps on one RTX 5070.
- **One body, three places.** The same C++ physics runs in GPU training, in the Windows app and in the browser.

<sub>The header replays a swim by the released networks at 4× speed.</sub>

## How it works

<p>
<picture>
  <source media="(max-width: 640px)" srcset="docs/readme/how-it-works-phone.svg">
  <img src="docs/readme/how-it-works.svg" width="100%" alt="Two loops. Before release, 1,024 ponds run on one GPU: the network chooses, the body swims, each choice is scored, and PPO updates the network. In the app, dropping a pellet starts 256 practice ponds on your NVIDIA GPU. The food network that learns there is swapped into your pond each round.">
</picture>
</p>

**The body.** The tail is 52 mm long and simulated in six segments. Only the joint behind the head is powered. The rest bends passively, and the body moves because the tail moves water. [`flexible_tail.h`](src/physics/flexible_tail.h)

**The brain.** Three small networks share the work:

- **Swimming** picks one of seven headings and two speeds. It has 92 inputs, two hidden layers of 64 units and 14 outputs.
- **Tail motor** adjusts steering, stroke size and rhythm. It has 16 hidden units and 3 outputs.
- **Food** shifts the swimming scores toward pellets. It has 43 inputs, 32 hidden units and 14 outputs.

Under them is a basic tail beat, fitted to a simple wave and then frozen. The tail motor adjusts it.

The first two networks were trained before release. Food is learned live, in the app.

**The training.** Swimming was trained with PPO, a reinforcement learning method. One critic predicts reward. The last stage added a second critic that predicts danger near the bank, and a weight that tunes itself decides how much that danger counts. [`train.cu`](tools/pond-whole-pond/train.cu)

**The live learning.** The food network starts with no effect at all. It has never seen a pellet before you drop one. A separate native program practices beside the app and hands over new weights after each round. [`live_train.cu`](tools/pond-food/live_train.cu)

## What it can do

These results are for the released swimmer, over 32 test swims without food. There were 16 starting points, each run with two random seeds. Each swim lasted a simulated day unless a bank stop ended it first.

| | Measured |
|:--|:--|
| Bank stops | **6 in 693 simulated hours**, about one every 116 hours |
| Pond explored | **93%** of the water its body fits into at its depth, on average |
| Swimming straight | **58%** of the time, turning less than 1° per second |

A bank stop means the tadpole ran out of room at the shore and the simulation ended the swim.

### The perfect score that got turned down

<table>
  <tr>
    <td width="50%"><img src="website/dist/assets/edge-hour.svg" width="100%" alt="One hour of swimming that loops around the edge of the pond and never crosses the middle."></td>
    <td width="50%"><img src="website/dist/assets/open-hour.svg" width="100%" alt="One hour of swimming that crosses the middle of the pond in many directions."></td>
  </tr>
  <tr>
    <td valign="top"><b>Rejected.</b> No bank stops in 384 hours, because it mostly circled the edge.</td>
    <td valign="top"><b>Released.</b> The same hour from the same start. It crosses the pond, and it sometimes stops at the bank.</td>
  </tr>
</table>

The [case study](https://cudarl.drewclark.io/case-study.html) tells the whole story, dead ends included.

### Learning to eat

<p align="center"><img src="docs/readme/feeding.svg" width="620" alt="Bar chart of pellets eaten in each five rounds of one 60-round practice session: 22, 6, 11, 34, 14, 13, 27, 28, 34, 36, 100 and 75."></p>

This is one recorded session across all 256 practice ponds. Yours will differ, and a new round can be worse than the last.

**Learning to eat can add bank stops.** That network was then tested for 15 more rounds with learning switched off. It ate 164 pellets and stopped at the bank once. On the same test, the swimmer without a food network ate 40 and didn’t stop. An earlier version of the food learner stopped 13 times in a similar test.

## Racing PyTorch

I raced my learning code against PyTorch on two small tasks. I won one and lost one.

<p>
<picture>
  <source media="(max-width: 640px)" srcset="docs/readme/race-phone.svg">
  <img src="docs/readme/race.svg" width="100%" alt="Learning speed in million steps per second, learning included. Racing cars: my C++ and CUDA code 6.04, best-tuned PyTorch 4.28, everyday PyTorch 0.23. Balancing poles: my C++ and CUDA code 2.18, best-tuned PyTorch 2.51, everyday PyTorch 0.25.">
</picture>
</p>

- **Same work.** Both sides had the same task, network sizes, batch sizes and number of updates. In the car race they also learned about equally well.
- **Best against best.** I picked the fastest PyTorch version beforehand from separate speed runs. It was compiled, replayed CUDA graphs and used a beta version of Triton for Windows.
- **Not the same preparation.** I sped up my car code for its race. My pole code ran unchanged. Before the speed-ups, my car code ran at 3.2 million steps per second, slower than the best PyTorch.
- **What it doesn’t show.** These results are for two small tasks on one PC, not for PyTorch in general or for the tadpole.

<sub>Measured December 23 and 24, 2026, on an RTX 5070 with driver 621.01, Windows 11 and PyTorch 2.16. Middle value of 12 timed blocks per version for cars and 10 runs for poles. The car race is the first of two planned. PyTorch was only used for these races, in a separate folder. The app and its training don’t use it.</sub>

## How it was tested

**How the math is checked.** The tests compare PPO gradients with finite differences, and compare GPU networks and advantage estimates with CPU versions. They also check that repeated GPU runs of the network code match bit for bit. Start with [`test_ppo.cpp`](tests/test_ppo.cpp) and [`test_mlp_gpu.cpp`](tests/test_mlp_gpu.cpp).

**Breaking the bank check on purpose.** A swim is meant to stop before the tadpole’s body touches the bank, the bed or the surface. To test the code that decides this, I wrote a second checker that shares no code with it. Then I put in 63 mistakes, one at a time, some in the code and some in the tests themselves. **All 63 were caught by the checks I had predicted.**

That took two tries. The first time, three mistakes made a different set of checks fail than I had predicted. I corrected two predictions, replaced the third mistake and ran all 63 again.

This shows that the tests notice these 63 mistakes. It doesn’t prove that the tadpole can never touch the bank. Replaying its long recorded swims through the same checks is still to do. These tests aren’t in the repository yet.

## What didn’t work

The released tadpole can’t dive for food. These results come from test versions that can, and from a first try at learning without a graphics card. None of them are in the app.

| What I tried | What happened |
|:--|:--|
| **Three new diving skills** | They tipped over 156, 174 and 186 times. The skill they were meant to replace tipped over 134 times in the same test. |
| **Rewarding where its nose really points,** not where it asks to go | It tipped over half as often, 72 times instead of 143. But it ran into the safety stop at the bank, bed or surface 90 times instead of 62, and ate half as many of the pellets far above or below it. |
| **Learning on the processor** | It ate about as well as on the graphics card, but failed the bank limits I set beforehand: 27 stops in practice (limit 15) and 7 in the test (limit 6). The graphics card had 13 and 4. Three tadpoles are too few to say whether it is really less safe. |

<sub>Each diving result adds up four trained tadpoles over 435 simulated hours, with learning switched off.</sub>

### Why it tips over when it dives

Pitching its nose up or down while it turns tends to roll its body. The water doesn’t roll it back, so the tadpole has to swim itself level again. If it tilts more than 40°, the swim ends.

- **When it happens.** In 870 test hours, 42% of the tip-overs came in just 6% of the time: within about 5 seconds of asking for a new depth, with its nose more than 90° away from where it wanted to go.
- **What made a difference.** Blocking the turns that led that far from its nose cut tip-overs from 137 to 47, in a test with two tadpoles. That was only a test. I want it to learn this, not follow a rule.
- **Still open.** Practice makes it worse. Trained tadpoles spend more time with the nose far from where they want to go. I haven’t found training that fixes this without costing it food or bank safety.

## Run the app

1. Download **TadpolePondSetup.exe** from the [v0.2.0-preview.1 release](https://github.com/life423/CudaRL-Arena/releases/tag/v0.2.0-preview.1). It is 26.9 MB, for 64-bit Windows.
2. Run it, then open Tadpole Pond from the Start menu. The installer is unsigned, so Windows may warn about an unknown publisher.
3. Press <kbd>1</kbd> to watch it swim. Press <kbd>2</kbd> for Feed, then click open water to drop a pellet.

You don’t need Python, Godot or the CUDA toolkit. **Live learning needs an NVIDIA graphics card**, and has only been tested on an RTX 5070 with driver 621.01. With CUDA turned off on that PC, the tadpole still swam and the app reported that learning had stopped. A PC without an NVIDIA card hasn’t been tested.

## Build and test the source

These commands show how the project is built and checked. The [license](LICENSE) doesn’t allow building or running the source without written permission.

<details>
<summary><b>What the build uses</b></summary>
<br>

- Windows and Visual Studio 2022 with the C++ tools
- CMake 3.24 or newer
- CUDA Toolkit 13.2 for the GPU parts, which build for RTX 50-series cards by default
- About 4 GB of disk space, because the repository includes recorded results

</details>

**Physics and CPU tests.** No graphics card or CUDA toolkit needed. GitHub runs the same configuration on every push.

```powershell
cmake --preset cpu
cmake --build --preset cpu
ctest --preset cpu
```

**GPU kernels and tests.** The GPU tests are skipped if no NVIDIA card is found.

```powershell
cmake --preset windows -DCUDARL_BUILD_GODOT=OFF
cmake --build --preset release
ctest --preset release
```

**Swimming trainer and live food learner.**

```powershell
cmake -S tools/pond-whole-pond -B build/whole-pond -G "Visual Studio 17 2022" -A x64
cmake --build build/whole-pond --config Release --target whole_pond_stale_train

cmake -S tools/pond-food -B build/pond-food -G "Visual Studio 17 2022" -A x64
cmake --build build/pond-food --config Release --target food_live_train
```

Rebuilding the full app also needs two saved training files that aren’t in this repository. The installer has everything.

## Find your way around

| Folder | What’s inside |
|:--|:--|
| [`src/physics`](src/physics) | The body, the bending tail and the forces on it |
| [`src/nn`](src/nn) | Matrix kernels, networks, backpropagation and the Adam optimizer |
| [`src/rl`](src/rl) | PPO, sampling, senses and rewards |
| [`src/godot`](src/godot) | The bridge between C++ and the Godot game engine |
| [`tools/pond-whole-pond`](tools/pond-whole-pond) | Swimming trainer, long-swim tests and the released networks |
| [`tools/pond-food`](tools/pond-food) | Live food learner and the app’s interface |
| [`tools/pond-browser`](tools/pond-browser) | The browser version, compiled from the same C++ |
| [`tests`](tests) | CPU and GPU tests |
| [`assets/research-evidence`](assets/research-evidence) | Notes and results from earlier versions, including the ones that failed. The full raw data is in the [v0.2.0-preview.1 source](https://github.com/life423/CudaRL-Arena/tree/v0.2.0-preview.1/assets/research-evidence) |

**Short on time?** Read [`gemm.cu`](src/nn/gemm.cu) for the CUDA kernels, [`whole_pond.h`](tools/pond-whole-pond/whole_pond.h) for what the tadpole senses, and [`train.cu`](tools/pond-whole-pond/train.cu) for the training loop.

## What it can’t do yet

- It can’t choose to dive or climb, so it can miss food above or below it.
- It doesn’t recover by itself after a bank stop. You restart the swim.
- The goal is fewer than one bank stop in 1,000 hours. It isn’t there yet.
- The browser version is for watching only. Feeding and learning need the Windows app.

## License

Copyright © 2025–2026 Andrew Clark. All rights reserved.

This is not open-source software. The code is here to read. You may not use, copy, change or share any part of it without written permission. You may install and run the official app for personal, non-commercial use. See the [LICENSE](LICENSE) for the full terms. Third-party parts keep [their own licenses](docs/third-party).
