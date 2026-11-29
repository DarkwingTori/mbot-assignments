# ml_navigation: simulation, parameter tuning and learned Lidar perception for the MBot

Everything in this folder is **simulation**. It was built to test two ideas on top of the MBot wall
follower and bug navigation in this repo, and none of the numbers below were measured on a robot. The
real-robot scripts (`wall_follower/`, `bug_navigation/`) were not changed by this work, and the tuned
values below have **not** been tried on the robot.

![summary](results/summary.png)

## What is here

| Part | Where | What it does |
| --- | --- | --- |
| Simulator | `sim/world.py` | 2D world with boxes and circles; a 360-ray Lidar with the robot's conventions (counter-clockwise angles over 0 to 2 pi, a miss reads 0, a new scan at 10 Hz), noise and dropouts; an omni-drive disc robot with collision detection |
| Controller ports | `controllers/` | `wall_follower.py` and `bug_navigation.py` rewritten as functions with parameters, so they can be run and tuned |
| Equivalence tests | `tests/test_equivalence.py` | Run the **real, unchanged scripts** in the simulator and check the ports end at the same pose in about the same time. The tests fail when a port is deliberately wrong |
| Parameter tuning | `tune/` | Bayesian optimization (Gaussian-process surrogate, expected improvement) of the controller parameters |
| Learned perception | `perception/` | A small neural network that answers the questions the hand-written code answers from raw rays |

## How to run

```bash
python3 -m pytest ml_navigation/tests                 # 17 tests
python3 -m ml_navigation.tune.run_tuning --which both # about a minute
python3 -m ml_navigation.perception.train             # about 30 minutes on CPU
python3 -m ml_navigation.perception.eval
python3 -m ml_navigation.make_plots
```

Needs numpy, scipy, scikit-learn, PyTorch and matplotlib. All seeds are fixed. The trained weights are
saved as `results/perception_model.npz`, and the model runs with numpy alone (`perception/learned.py`).

## Result 1: tuning the controller parameters

Optimization used 200 training scenes (bug navigation) or 24 wall scenarios (wall following). Numbers below
are on **held-out scenes the optimizer never saw**, at the normal simulated noise (1 cm, 3% dropouts).

| | Defaults | Tuned |
| --- | --- | --- |
| Bug navigation: success (100 scenes) | 100% | 100% |
| Bug navigation: collisions | 0% | 0% |
| Bug navigation: mean time to goal | 14.7 s | 9.1 s |
| Wall following: collisions (60 scenarios) | 0% | 0% |
| Wall following: mean speed | 0.40 m/s | 0.50 m/s |
| Wall following: RMS distance error | 2.1 cm | 1.9 cm |

**Read these carefully.**
- Several tuned values sit **at the edge of the range I allowed** (drive speed 0.5 m/s, `kp` 5.0, deadband
  0, bug `k_pos` 2.0 and `max_speed` 0.5). The simulator rewards speed and has no wheel slip, motor
  limits or latency, so the optimizer takes everything it is given. This shows the search works, not that
  those values are good for a real MBot.
- A first run on only 40 training scenes **overfit**: its tuned parameters failed 4% of held-out scenes.
  It was fixed with 200 scenes and a heavier failure penalty, and the table is the fixed run.
- The bug scenes are random boxes and circles near the path to the goal. They are easier than a cluttered
  room.

## Result 2: learned Lidar perception

The network (928,866 parameters, 1D convolutions with circular padding over 72 five-degree bins of the scan,
rotated so the goal is in the middle) predicts, from a scan with noise and dropouts, what the hand-written
rules compute from the clean scan: the shortest ray toward the goal, the nearest obstacle's distance and
direction, and the nearest clear direction around it. Trained on 60,000 scans from 3,000 scenes with
random noise levels per sample; evaluated on 8,000 scans from 400 **unseen** scenes.

Is the path blocked (distance toward the goal under 0.45 m)? F1 score, higher is better:

| Lidar noise | Hand-written rules | Learned |
| --- | --- | --- |
| clean | 1.000 | 0.925 |
| normal (1 cm, 3% dropout) | 0.980 | 0.932 |
| noisy (3 cm, 10%) | 0.939 | 0.943 |
| very noisy (6 cm, 25%) | 0.867 | **0.932** |

Distance to the nearest obstacle, mean error: rules 0.011 m, learned 0.042 m at normal noise; at very
noisy, rules 0.085 m and learned **0.044 m**. Median error in the nearest obstacle's direction: rules
1 to 3 degrees, learned about 5.5 degrees at every noise level.

Closed loop (full bug navigation using each perception, 100 unseen scenes per noise level): **both reached
the goal in 100% of runs with no collisions at every noise level**; the learned version averaged
14.5 to 14.9 s against 15.1 to 15.7 s for the rules.

**What that means, plainly:** the learned perception is **not better** than the hand-written rules in
ordinary conditions. It is less precise on a clean or lightly noisy scan, and it only pulls ahead when the
Lidar gets very noisy, where it detects blocked paths and nearest distances more reliably. In closed loop
the two are tied on success and safety, and the small time difference is within what I would expect from
noise, so I do not claim it. The model's labels come from the rules themselves, so it can learn to match them
and to be robust to noise, but it cannot be more correct than them.

## Limits

- Simulation only. The robot is a perfect disc that follows its command exactly. The noise is Gaussian
  with random dropouts, which is an assumption, not a model of the real RPLidar.
- The simulator's obstacle shapes are boxes and circles. The model has never seen a real Lidar scan.
- Wall following on the real robot only watches the side it latched onto, so a wall appearing on the other
  side (an inside corner with a long second wall) is a separate behavior this work does not address.
- Training takes about 30 minutes on CPU. There was one training run with one seed, so I cannot give
  confidence intervals.
