# Experiment log

Every PPO experiment, newest last. Models and curves are in
`results/training/<run>/`; open the dashboard's Training tab to compare them.
Test numbers are on the 1000 test seeds (1,000,000+), start 50 steps / 2 keys /
2 gems, using each run's `best_model.zip`. Baselines on the same seeds:
random 0.0%, rule-based 24.4%.

Validation win rates are on 300 games, so they move by about ±3 points from luck
alone, and the best of many evaluations is biased upward. Compare runs on the
test seeds.

## 2026-11-11 · Exp 1: first MLP runs

Question: does Maskable PPO learn at all with the default observation and
reward, and does a resource curriculum help?

| Run | Setup | Best val (at) | Test win | Test avg rank |
|---|---|---:|---:|---:|
| `ppo-base` | MLP 256×256, 3M steps, 2 keys / 2 gems throughout | 6.7% (2.6M) | 7.5% | 7.69 |
| `ppo-curriculum` | same, keys and gems 6 → 2 over the first 1.5M steps | 10.3% (2.8M) | 7.1% | 7.54 |

Shared settings: 8 envs, lr 3e-4, γ 0.99, GAE 0.95, rollout 256/env, batch 512,
10 epochs, entropy 0.01, clip 0.2, seed 0. About 63 minutes each, run side by side.

Findings
- PPO learns to climb (avg highest rank 3.7 → 7.5) but wins about a third as
  often as the rule-based agent.
- Loss causes vs rule-based: out of steps 19% vs 5.5%; it also drafts fewer
  rooms (18.6 vs 24.3). It wastes steps walking.
- The curriculum made no difference on the test seeds (within noise). Its
  training win rate drops each time the starting resources step down, which is
  expected and not a sign of forgetting.

## 2026-11-11 · Exp 2: CNN board encoder

Question: does a convolutional encoder of the 9×5 board learn better than the
flat MLP with the same observation, reward and settings?

| Run | Setup | Best val (at) | Test win | Test avg rank |
|---|---|---:|---:|---:|
| `ppo-cnn` | BoardCNN 3×64 conv + 256 head, 3M steps, seed 0 | 12.3% (2.9M) | 8.9% | 7.61 |
| `ppo-cnn-s1` | same, seed 1 | 10.7% (1.8M) | 9.0% | 7.75 |

Test loss causes (out of steps / out of keys / goal keys / no doors):
`ppo-cnn` 10.4 / 33.5 / 23.5 / 23.7%; `ppo-cnn-s1` 19.5 / 30.5 / 20.1 / 20.9%.
Rooms drafted 19.5 and 20.3 (MLP 18.6, rule-based 24.3). Saved test runs:
`results/runs/test-ppo-cnn`, `results/runs/test-ppo-cnn-s1`. Each run took about
5.5 hours in the end (both finished about 23:05).

Findings
- The CNN wins about 9% on both seeds vs 7.1–7.5% for the MLP: a gain of about
  1.5 points. With 1000 games the standard error of one win rate is about
  0.9 points, so the gain is small and not yet firm; the MLP has only seed 0.
- Still far below the rule-based agent (24.4%).
- Running out of steps differs a lot between the two CNN seeds (10% vs 20%), so
  that measure depends on the seed as much as on the network.
- Validation best again overstates the test result (12.3% → 8.9%).

Significance check (2026-11-12, paired on the same 1000 test seeds, McNemar
z = (wins only B − wins only A) / √(wins only A + wins only B)):

| A vs B | Wins only A | Wins only B | z |
|---|---:|---:|---:|
| `ppo-base` vs `ppo-cnn` | 63 | 77 | 1.18 |
| `ppo-base` vs `ppo-cnn-s1` | 62 | 77 | 1.27 |
| `ppo-curriculum` vs `ppo-cnn` | 61 | 79 | 1.52 |
| `ppo-curriculum` vs `ppo-cnn-s1` | 63 | 82 | 1.58 |
| `ppo-cnn` vs `ppo-cnn-s1` | 71 | 72 | 0.08 |

No single pair reaches z = 1.96 (5% level). Pooling both runs per network
(179 vs 146 wins in 2000 games) gives about z = 1.9: borderline. Only two
training runs per network, so run-to-run variation is not measured well.
Conclusion: the CNN is at best a small gain, not shown to be real, and costs
3.3× the training time.

The two CNN seeds win almost the same number of games (89 vs 90) but share only
18 of them. Which games a policy wins is mostly luck of the draws, not a stable
skill; the policies have not learned a reliable way to win.

Decision (default): keep the MLP for Exp 3, because it is 3.3× faster and the
CNN gain is not established. The bottleneck looks like missing information
(D10 gaps), not the network.

Seed meaning: `--seed` sets the network's initial weights, the training games
each environment draws, and PPO's action sampling. Validation and test seeds are
the same for every run. Exp 1 used seed 0 only, so an MLP run with seed 1 is
needed for a like-for-like two-seed comparison (about 1 hour).

BoardCNN (`blueprince/networks.py`) reshapes the board block of the same
observation into a 17-channel 9×5 image, adds two coordinate channels, applies
three 3×3 convolutions (64 channels), and joins the result with the global and
blueprint features. Training is about 3.3× slower than the MLP on CPU
(about 235 vs 790 steps/s per run with two runs side by side), so each run takes
about 3–3.5 hours. Started 17:33; settings otherwise identical to Exp 1
(8 envs, 6 torch threads per run).

## 2026-11-12 · Exp 3: hyperparameters and observation v2 (MLP)

The user chose to continue with the MLP (3.3× faster than the CNN). Two
questions, run side by side:

**3a. Do the PPO settings matter?** Version 1 observation, one change at a time
from the Exp 1 settings (all seed 0 unless named), plus the missing second MLP seed.

| Run | Change | Best val (at) | Test win | Test avg rank |
|---|---|---:|---:|---:|
| `ppo-base-s1` | none, seed 1 | | | |
| `ppo-ent03` | entropy 0.01 → 0.03 (more exploration) | | | |
| `ppo-ent003` | entropy 0.01 → 0.003 (less exploration) | | | |
| `ppo-lr1e4` | learning rate 3e-4 → 1e-4 | | | |

**3b. Does the missing information matter?** Observation version 2 (867 numbers,
`DESIGN.md` section 3): goal distance and step slack, keys short, usable doors,
key/step/gem rooms left in the deck, and per offer what placing it does (new,
joined and walled doors, joins the goal, doors left on the board, rooms to the
goal, lock chance). Exp 1 settings otherwise.

| Run | Setup | Best val (at) | Test win | Test avg rank |
|---|---|---:|---:|---:|
| `ppo-obs2` | obs v2, seed 0 | 14.3% (2.8M) | **11.4%** | 7.27 |
| `ppo-obs2-s1` | obs v2, seed 1 | stopped at 1.2M (9.0% at 1.0M) | | |
| `ppo-obs2-s1b` | obs v2, seed 1, rerun from scratch | 14.7% (2.7M) | **13.0%** | 7.78 |

Settings: 8 envs, 3 torch threads per run, 3M steps. Five runs started together
at about 22:00 on 2026-11-12. `ppo-obs2` failed at start with a MemoryError (six
runs at once exhaust the Windows commit memory: each run is 9 Python processes
that load torch); it is queued to start when the first 3a run finishes.

Expectation: if the PPO settings were the bottleneck, one of the 3a runs should
move clearly above 7–9%; if missing information is, 3b should.

**Stopped by the user (2026-11-12, about 23:00)** before any run reached 3M
steps; `ppo-obs2` (seed 0) was never started. Models up to the stop point are in
each run's folder (`model.zip` from the last evaluation, `best_model.zip`), and
`config.json` says `stopped`. Not evaluated on the test seeds.

Interim comparison at the same point (up to 1.2M steps). Training win rate is
over the last 1000 training games, so it is less noisy than validation (300 games):

| Run | Stopped at | Best val up to 1.2M | Train win at 1.2M |
|---|---:|---:|---:|
| `ppo-base` (Exp 1) | 3M | 3.7% | 3.2% |
| `ppo-cnn` / `ppo-cnn-s1` (Exp 2) | 3M | 5.0% / 7.3% | 3.0% / 4.2% |
| `ppo-base-s1` | 1.2M | 5.7% | 2.7% |
| `ppo-ent03` | 1.5M | 4.7% | 2.4% |
| `ppo-ent003` | 1.4M | 4.7% | 2.4% |
| `ppo-lr1e4` | 1.4M | 5.3% | 4.4% |
| `ppo-obs2-s1` | 1.2M | **9.0%** | **8.5%** |

Early read (one seed, half-trained, not a test result): observation v2 learns
faster than every v1 run, about twice the training win rate at 1.2M steps. The
PPO setting changes stay within the v1 band. This points to missing information
as the bottleneck (D21), but needs the full runs, a second seed and the test
seeds to confirm. To resume: rerun with the same commands (a new run starts from
scratch; there is no resume from a checkpoint).

**Rerun of 3b only (user, 2026-11-13 18:00).** `ppo-obs2` (seed 0) and
`ppo-obs2-s1b` (seed 1, new name because runs cannot resume) started side by
side, 3M steps, 8 envs, 6 torch threads each. The 3a runs are not rerun: at
1.2M steps they were no better than the defaults.

**Result of 3b (2026-11-13 19:20).** Both runs finished in about 67 minutes.

Test loss causes (out of steps / out of keys / goal keys / no doors):
`ppo-obs2` 12.8 / 23.0 / 22.2 / 30.6%; `ppo-obs2-s1b` 18.1 / 26.7 / 22.4 / 19.8%.
Rooms drafted 18.4 and 19.1. Saved test runs: `results/runs/test-ppo-obs2`,
`results/runs/test-ppo-obs2-s1b`.

Paired McNemar test on the 1000 test seeds (wins only by the older model /
wins only by v2, z):

| Older model | vs `ppo-obs2` (114 wins) | vs `ppo-obs2-s1b` (130 wins) |
|---|---:|---:|
| `ppo-base` MLP v1 (75) | 60 / 99, z 3.09 | 58 / 113, z 4.21 |
| `ppo-curriculum` MLP v1 (71) | 57 / 100, z 3.43 | 54 / 113, z 4.57 |
| `ppo-cnn` CNN v1 (89) | 67 / 92, z 1.98 | 66 / 107, z 3.12 |
| `ppo-cnn-s1` CNN v1 (90) | 75 / 99, z 1.82 | 69 / 109, z 3.00 |

The two v2 seeds do not differ significantly from each other (87 / 103, z 1.16)
and share 27 wins.

Findings
- Observation v2 raises the MLP from 7.1–7.5% to 11.4–13.0% on the test seeds,
  about +5 points, significant on every pairing with the MLP v1 runs (z 3.1–4.6).
  This is the first change that clearly helps.
- It is also better than the CNN with the old observation (z 1.8–3.1), while
  training 3.3× faster. Information mattered more than the network.
- With the setting changes of 3a showing no gain at 1.2M steps, this supports
  D21: the bottleneck was missing information, not the PPO settings.
- Still about half the rule-based agent's 24.4%. Key-related losses (out of keys
  plus goal keys) remain the largest group at 45–49%, and v2 still drafts fewer
  rooms (18–19) than the rule-based agent (24).

## 2026-11-13 · Exp 4: longer training of observation v2 (stopped at 6.6M)

Question: were the observation v2 runs still improving at 3M steps? Both reached
their best validation near the end (2.7–2.8M).

`ppo-obs2` and `ppo-obs2-s1b` resumed from their 3M `model.zip` with the new
`--resume` option (D23) and train to 10M steps in total. Settings are unchanged;
the environments are seeded with seed + 10000 so the training games are new.
Started 20:04, side by side, 6 torch threads each. Expect about 2.5–3 hours.

The 3M best models evaluated in Exp 3b are kept as `best_model_3M.zip` (copied
before the resume). Test them with
`--ppo-model results/training/<run>/best_model_3M.zip`.

Stopped by the user at 21:29, at 6.6M steps each, because validation had
flattened. `model.zip` holds the 6.6M weights, so `--resume <run> --timesteps 10e6`
can still finish them.

Mean validation win rate per million steps (each evaluation is 300 games, so a
single value moves about ±2 points by chance):

| Steps | `ppo-obs2` | `ppo-obs2-s1b` |
|---|---:|---:|
| 1–2M | 7.8% | 8.6% |
| 2–3M | 10.6% | 11.1% |
| 3–4M | 12.2% | 11.7% |
| 4–5M | 11.5% | 12.5% |
| 5–6.6M | 13.1% | 12.0% |

| Run | Best val (at) | Test win | Test avg rank |
|---|---:|---:|---:|
| `ppo-obs2` → 6.6M | 16.7% (5.0M, again at 6.6M) | not run | |
| `ppo-obs2-s1b` → 6.6M | 15.7% (5.7M) | not run | |

Findings:
- The gain stops at about 3M steps. From 3M to 6.6M the mean stays near 12%,
  for both seeds. More than double the training gave almost nothing.
- The higher best values (16.7%, 15.7%) are most likely the max of many noisy
  300-game evaluations, not real progress. The test seeds would tell; the new
  `best_model.zip` files have not been tested yet.
- So with this observation and reward, the MLP is near its limit. Together with
  Exp 2 and 3a this points again at the information and the reward, not at
  training length, the network or the PPO settings.

## 2026-11-16 · Exp 5: potential-based reward shaping (stopped at 1.7–1.8M)

Question: does denser feedback about keys, steps and dead ends help the
observation v2 MLP get past ~12%? Design and reasons: PROJECT_LOG D24.

Shaping adds γΦ(s′) − Φ(s) to every reward (γ = 0.99, same as PPO), with
Φ = w_keys·min(keys, 5) + w_steps·steps/50 + w_doors·min(reachable unopened doors, 4),
and Φ = 0 when the game ends. Everything else is as in Exp 3b (`--obs 2 --net 256,256
--n-envs 8`, 3M steps), so the baselines are `ppo-obs2` / `ppo-obs2-s1b` at 3M
(test 11.4% / 13.0%, `best_model_3M.zip`). Four runs side by side, 4 torch threads each.

| Run | Seed | w_keys | w_steps | w_doors | Best val (at) | Test win | Test avg rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ppo-shape-ks` | 0 | 0.2 | 0.5 | 0 | 10.3% (1.8M) | not run | |
| `ppo-shape-ks-s1` | 1 | 0.2 | 0.5 | 0 | 11.3% (1.8M) | not run | |
| `ppo-shape-ksd` | 0 | 0.2 | 0.5 | 0.1 | 9.7% (1.4M) | not run | |
| `ppo-shape-ksd-s1` | 1 | 0.2 | 0.5 | 0.1 | 10.7% (1.3M) | not run | |

Stopped by the user at 17:34 (1.7–1.8M steps of 3M); started 16:30. `model.zip`
holds the last weights, so `--resume <run> --timesteps 3e6` finishes them.

Mean validation win rate, same step ranges as the unshaped baselines:

| Steps | ks s0 | ks s1 | ksd s0 | ksd s1 | `ppo-obs2` | `ppo-obs2-s1b` |
|---|---:|---:|---:|---:|---:|---:|
| 0.5–1M | 4.5% | 5.7% | 6.0% | 3.9% | 3.0% | 7.1% |
| 1–1.8M (baselines 1–2M) | 7.1% | 8.3% | 7.6% | 8.3% | 7.8% | 8.6% |

Interim finding: up to 1.8M, shaping does not learn faster than no shaping; all
six runs are within the ±2-point noise of a 300-game evaluation. It could still
matter later, but nothing suggests a large effect. Loss causes were not analysed.

Note (2026-11-16): rule-based loses as many games on keys as PPO; the gap to
rule-based is steps and early dead ends (PROJECT_LOG section 4). Judge any rerun
on `out_of_steps` and early `no_doors` as well as win rate.

## Next candidates

1. ~~**Observation additions**~~: done as observation v2 (Exp 3b). Still open:
   keys needed for the locks on the best route.
2. **Reward shaping** (Exp 5, stopped at 1.8M, no early gain): nothing rewards keeping 3 keys for the end or penalises
   walking. Options: small penalty per step walked, bonus for reaching rank 8–9
   with 3+ keys. Keep the total well below the win reward. Targets the key losses
   (45–49% of games for observation v2).
3. **Policy head that follows the board**: door actions are per cell and side, so
   a convolutional head (4 logits per cell) instead of a dense head.
4. ~~**Longer training**~~: Exp 4, flat after 3M. More seeds per setup is still useful.
5. **Imitation of the rule-based agent, then PPO**: rule-based loses as many
   games on keys (49%) as PPO; the gap is steps and early dead ends (PROJECT_LOG
   section 4, 2026-11-16). Behaviour cloning from rule-based games would start PPO
   from its step and room choices.

## 2026-12-01 · Exp 5 resumed to 3M

The four shaping runs continue from 1.7–1.8M to 3M with `--resume` (same
settings, new environment seeds), four at a time. Results below once tested.

## 2026-12-01 · Exp 6: steadier updates from the 6.6M weights (planned)

Question: the observation v2 runs are flat after 3M while their updates stay large
(approx KL 0.03–0.04, clip fraction 0.12–0.17) and the critic is weak (explained
variance 0.2–0.4). Do smaller, better-averaged updates lift them?
`ppo-obs2-ft` = `--init-from ppo-obs2` (its 6.6M `model.zip`) with learning rate
1e-4 and rollout 512 per environment (4,096 per update), 3.4M more steps (10M in
total). Fresh optimizer; other settings as Exp 3b.

## 2026-12-01 · Exp 7: behaviour cloning from the rule-based agent, then PPO

Question: the gap to rule-based is running out of steps and early dead ends
(PROJECT_LOG section 4). Does starting PPO from a copy of the rule-based policy
close it, and does a critic pre-trained on rule-based returns help?
`python -m blueprince.bc collect --games 12000` (seeds 2,000,000+), then
`python -m blueprince.bc train --name bc-rule --epochs 15`: masked cross-entropy
on the rule-based action plus 0.5 × squared error of the value head on the
discounted return (γ 0.99). Then PPO with `--init-from bc-rule`.

**Behaviour cloning result (2026-12-02 03:10).** 12,000 rule-based games (seeds
2,000,000+, rule-based won 25.1%), 580,630 decisions, 15 epochs (about 18 min).
Held-out games: action accuracy 90.8% after epoch 1, 97.1% after epoch 15. The value
head overfits from the first epoch (held-out squared error 11.9 → 15.5 while the
training error falls 11.7 → 4.1), so the cloned critic is weak; game outcomes are
hard to predict from the state even for a fitted model.

| Run | Validation (300) | Test win | Test avg rank | Out of steps / keys / goal keys / no doors | Rooms |
|---|---:|---:|---:|---|---:|
| `bc-rule` (cloned policy alone) | 24.0% | **24.0%** | 8.00 | 6.6 / 24.1 / 24.1 / 21.2% | 24.3 |
| rule-based (reference) | 22.0% | 24.4% | 8.00 | 5.5 / 25.4 / 23.8 / 20.9% | 24.3 |

The network reproduces the rule-based agent almost exactly (240 vs 244 test wins),
about twice the best PPO (13.0%). Saved test run: `results/runs/test-bc-rule`. Next:
PPO from these weights, to see whether reinforcement learning can improve on the copy.

**Result of Exp 5 at 3M (2026-12-02).** Test seeds, each run's `best_model.zip`;
paired McNemar against the unshaped observation v2 run with the same seed
(`ppo-obs2` 114 wins, `ppo-obs2-s1b` 130 wins):

| Run | Shaping | Test win | Avg rank | Out of steps / keys / goal keys / no doors | Rooms | vs unshaped, same seed |
|---|---|---:|---:|---|---:|---|
| `ppo-shape-ks` | keys + steps, seed 0 | 14.6% | 7.40 | 10.0 / 26.4 / 20.8 / 28.2% | 18.8 | 88 / 120, z +2.22 |
| `ppo-shape-ks-s1` | keys + steps, seed 1 | 11.0% | 7.33 | 12.3 / 22.8 / 22.4 / 31.5% | 17.9 | 112 / 92, z −1.40 |
| `ppo-shape-ksd` | + doors, seed 0 | 13.6% | 7.50 | 20.7 / 18.2 / 21.8 / 25.7% | 19.1 | 81 / 103, z +1.62 |
| `ppo-shape-ksd-s1` | + doors, seed 1 | 10.8% | 7.25 | 12.9 / 22.6 / 22.6 / 31.1% | 18.4 | 107 / 85, z −1.59 |

Mean 12.5% against 12.2% unshaped. Seed 0 gains and seed 1 loses by about the
same amount, so the effect is run-to-run noise, not shaping. Validation means
over 2–3M (11.0–11.8%) say the same. Shaping does not change the gap: rooms
drafted stay at 18–19 and early dead ends stay high. Conclusion: reward shaping
with these weights does not help. Saved test runs: `results/runs/test-ppo-shape-*`.

`bc-rule` against `ppo-obs2-s1b` on the same test seeds: 76 / 186, z +6.80.

## Exp 6 and Exp 7b: PPO fine-tuning (2026-12-02, 03:32–05:32)

All runs use observation v2, 8 environments, n_steps 256, clip 0.2, 3M steps (Exp 6:
3.4M), each starting from saved weights through `train.py --init-from` with a fresh
optimizer. Test = 1,000 test seeds, each run's `best_model.zip` (best of 30
validation checks on 300 seeds). McNemar is paired on the same seeds against the
rule-based agent (`results/runs/test-rule`, 244 wins; the older
`results/runs/20261111-200030` file holds only 102 test games) and against `bc-rule`
(240 wins). Each cell gives the games only this run won / games only the other won.

| Run | Start | lr | Entropy | Best val | Final val | Test win | Avg rank | Out of steps / keys / goal keys / no doors | Rooms | vs rule-based | vs `bc-rule` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| `ppo-bc-ft-lr3e5` | `bc-rule` | 3e-5 | 0.001 | 38.3% | 35.0% | **30.5%** | 8.07 | 7.0 / 18.7 / 25.9 / 17.9% | 23.0 | 176 / 115, z **+3.58** | 179 / 114, z +3.80 |
| `ppo-bc-ft` | `bc-rule` | 1e-4 | 0.001 | 32.0% | 28.3% | 25.9% | 7.91 | 6.9 / 20.4 / 25.3 / 21.5% | 20.6 | 162 / 147, z +0.85 | 173 / 154, z +1.05 |
| `ppo-bc-ft-s1` | `bc-rule`, seed 1 | 1e-4 | 0.001 | 28.3% | 27.0% | 24.4% | 8.11 | 10.3 / 22.1 / 26.0 / 17.2% | 21.7 | 172 / 172, z 0.00 | 163 / 159, z +0.22 |
| `ppo-obs2-ft` (Exp 6) | `ppo-obs2` at 6.6M | 1e-4 | 0.01 | 25.0% | 24.3% | 18.5% | 7.80 | 6.1 / 20.3 / 32.9 / 22.2% | 18.8 | 121 / 180, z −3.40 | 124 / 179, z −3.16 |

Findings:
- **First learned agent that beats the rule-based agent**: `ppo-bc-ft-lr3e5`, 30.5%
  against 24.4% on the test seeds, z +3.58 (two-sided p ≈ 0.0003). The gain is
  mostly fewer out-of-keys (25.4 → 18.7%) and no-door (20.9 → 17.9%) losses.
- Learning rate matters after the warm start. At 1e-4 the win rate first falls
  (24 → 19–21% by 100k steps) before recovering to about the rule-based level; at
  3e-5 it never drops and climbs steadily to 33–38% on validation by 1.7M.
- Best validation overstates test performance by about 8 points (38.3 → 30.5%):
  the best of 30 noisy checks on 300 seeds is optimistic. Report test numbers only.
- Exp 6 (lower lr from the scratch PPO weights) improved that run from 13% to
  18.5% test but stays well below the rule-based agent; the scratch policy's poor
  start, not the learning rate alone, limits it.

Next (round 3, started 05:40): `ppo-bc-ft-lr3e5-s1`, `ppo-bc-ft-lr3e5-s2` (same
setting, seeds 1 and 2) and `ppo-bc-ft-lr1e5` (lr 1e-5) to check that the result
holds across seeds and whether an even lower rate helps.

## Round 3: seed replicates and lr 1e-5 (2026-12-02, 05:33–07:50)

Same setting as `ppo-bc-ft-lr3e5` (start `bc-rule`, entropy 0.001, 3M steps). Test
seeds, both the best-validation checkpoint and the final weights; McNemar against
rule-based (244 wins), games only this run won / only rule-based won.

| Run | lr | Seed | Best val | Test win, best | vs rule-based | Test win, final | vs rule-based |
|---|---:|---:|---:|---:|---|---:|---|
| `ppo-bc-ft-lr3e5` | 3e-5 | 0 | 38.3% | 30.5% | 176 / 115, z +3.58 | 31.9% | 186 / 111, z +4.35 |
| `ppo-bc-ft-lr3e5-s1` | 3e-5 | 1 | 35.0% | 31.3% | 190 / 121, z +3.91 | 30.4% | 187 / 127, z +3.39 |
| `ppo-bc-ft-lr3e5-s2` | 3e-5 | 2 | 35.7% | 30.6% | 178 / 116, z +3.62 | 30.2% | 176 / 118, z +3.38 |
| `ppo-bc-ft-lr1e5` | 1e-5 | 0 | 31.7% | 31.0% | 176 / 110, z +3.90 | 30.4% | 173 / 113, z +3.55 |

- **The result replicates.** Three seeds at lr 3e-5 give 30.5 / 31.3 / 30.6% test
  (mean 30.8%, best checkpoints); every one beats rule-based with z > 3.5.
- Best and final checkpoints are within 1.5 points of each other, in both directions,
  so checkpoint selection adds nothing; the final weights are a fair choice.
- lr 1e-5 learns more slowly on validation (31.7% best) but reaches the same test
  level (31.0%). Anything from 1e-5 to 3e-5 works; 1e-4 does not (24–26%).
- Test win sits near 31% for every run, below the 35–38% best validation: the
  validation peak is selection noise on 300 seeds.

`ppo-bc-ft-lr3e5-cont` (the 38.3% checkpoint trained 3M more at lr 2e-5, seed 3):
validation never beat its starting value (30–36% over the run), so longer training
from here shows no further gain on validation. Test of its final weights below.

**`ppo-bc-ft-lr3e5-cont`, final weights (6M steps in total):** 33.1% test, avg rank
8.23, out of steps / keys / goal keys / no doors 5.4 / 18.1 / 28.5 / 14.9%, 22.4 rooms.
Against rule-based 202 / 115, z +4.89. Against its own 3M starting point
(`ppo-bc-ft-lr3e5` best, 30.5%) and that run's final weights (31.9%), see the next line.
Validation did not show this gain, so 300 validation seeds are too few to track
differences of 1–3 points.
Paired: against `ppo-bc-ft-lr3e5` best 162 / 136, z +1.51; against its final weights
149 / 137, z +0.71. Not significant: training from 3M to 6M adds at most a couple of
points. The 6M run with seed 3 (`ppo-bc-ft-lr3e5-s3-6m`, running) checks this from scratch.

## Starting-resource sweep (2026-12-02)

Rule-based against `ppo-bc-ft-lr3e5` final weights (trained only with 2 keys / 2
gems), 1,000 test seeds per setting, 50 steps. Saved runs: `results/runs/sweep-k*-g*`.

| Keys | Gems | Rule-based win | PPO (BC + fine-tune) win | Gain | PPO out of keys / no doors | Rule-based out of keys / no doors |
|---:|---:|---:|---:|---:|---|---|
| 1 | 2 | 17.3% | 19.5% | +2.2 | 27.8 / 14.7% | 35.3 / 18.5% |
| 2 | 2 | 24.4% | 31.9% | +7.5 | 18.1 / 14.7% | 25.4 / 20.9% |
| 3 | 2 | 34.0% | 44.9% | +10.9 | 11.6 / 16.8% | 18.2 / 23.2% |
| 4 | 2 | 42.2% | 53.7% | +11.5 | 8.3 / 17.0% | 13.5 / 23.9% |
| 5 | 2 | 48.6% | 61.5% | +12.9 | 5.2 / 17.2% | 9.4 / 27.1% |
| 2 | 1 | 20.6% | 26.0% | +5.4 | 20.9 / 17.0% | 27.7 / 25.0% |
| 2 | 3 | 27.5% | 35.8% | +8.3 | 16.6 / 12.4% | 24.9 / 17.9% |
| 2 | 4 | 29.5% | 37.4% | +7.9 | 15.2 / 11.7% | 22.9 / 16.1% |
| 2 | 5 | 30.9% | 40.0% | +9.1 | 13.9 / 10.4% | 22.4 / 15.2% |

- The learned agent beats rule-based at every setting, though it never trained on
  any of them except 2 / 2, so what it learned transfers to other budgets.
- Keys matter much more than gems for both agents (each extra key adds 7–10 points;
  each extra gem 1–3). The gap widens with more keys (+2 at 1 key, +13 at 5): the
  learned agent makes better use of spare keys, and its no-door losses stay near 17%
  while rule-based's rise to 27% as keys grow.
- With 1 key both agents mostly fail (out of keys 28–35%); the game is hard mainly
  because of the key budget.

## Round 4: variants of the fine-tune (2026-12-02, 07:20–09:43)

Start `bc-rule`, seed 0, 3M steps, final weights on the test seeds; one change each
from `ppo-bc-ft-lr3e5` (lr 3e-5, entropy 0.001, n_steps 256; final weights 31.9%).

| Run | Change | Best val | Test win (final) | Out of steps / keys / goal keys / no doors | vs rule-based |
|---|---|---:|---:|---|---|
| `ppo-bc-ft-lr3e5-ent0` | entropy 0 | 32.7% | 31.5% | 7.1 / 18.4 / 25.6 / 17.4% | 202 / 131, z +3.89 |
| `ppo-bc-ft-lr3e5-n512` | n_steps 512 | 32.3% | 29.9% | 9.2 / 19.3 / 25.4 / 16.2% | 171 / 116, z +3.25 |
| `ppo-bc-ft-lr5e5` | lr 5e-5 | 35.7% | 29.0% | 10.7 / 19.1 / 24.8 / 16.4% | 179 / 133, z +2.60 |

None of the changes helps: all land at 29–32%, inside the spread of the seed
replicates (30.2–31.9%). The entropy bonus is not needed (the policy is already
stochastic enough after cloning), larger rollouts do not reduce the noise enough to
matter, and lr 5e-5 is slightly worse, consistent with 1e-4 being clearly worse.
The fine-tune is robust to these settings; the plateau near 31% looks like a limit of
the method at 3M steps, not of a particular hyperparameter.

**`ppo-bc-ft-lr3e5-s3-6m` (seed 3, 6M steps from `bc-rule`, finished 09:50):**
final weights **35.0%** test (avg rank 8.31; out of steps / keys / goal keys / no
doors 6.6 / 16.4 / 29.7 / 12.3%; 22.2 rooms), against rule-based 221 / 115, z
**+5.78**. Best checkpoint (37.0% val at 4.6M) 35.2%, 216 / 108, z +6.00.
Validation rose slowly through 6M (31% at 3M, 33–36% at 5–6M) and the test score is
above every 3M run (29.0–31.9%), as is the 6M continuation (33.1%). So the plateau
near 31% was a 3M-step limit: training longer still helps, slowly. The best agent so far.
Next: resume this run to 10M.

## Round 5: discount, clip, network size (2026-12-02, 09:44–12:11)

Start `bc-rule` (or `bc-rule-512`), lr 3e-5, entropy 0.001, seed 0, 3M steps,
final weights on the test seeds.

| Run | Change | Best val | Test win | Out of steps / keys / goal keys / no doors | vs rule-based |
|---|---|---:|---:|---|---|
| `ppo-bc-ft-g995` | γ 0.995, GAE λ 0.98 | 33.3% | 32.3% | 6.7 / 20.4 / 23.0 / 17.6% | 201 / 122, z +4.40 |
| `ppo-bc-ft-clip01` | clip 0.1 | 37.3% | 29.9% | 7.6 / 17.4 / 27.9 / 17.2% | 173 / 118, z +3.22 |
| `ppo-bc512-ft` | 512×512 network, own clone | 33.7% | 28.6% | 7.7 / 16.6 / 28.6 / 18.5% | 181 / 139, z +2.35 |

`bc-rule-512` (same cloning, 512×512): held-out action accuracy 97.1%, 23.0%
validation, the same as the 256×256 clone. Again every variant stays within the
29–32% band of the 3M runs; γ 0.995 is at the top of it (32.3%) but one seed cannot
separate it from the seed spread. The bigger network does not help. The one change
that clearly helps is more steps (6M: 33.1% and 35.0%).

Running now (12:12): `ppo-bc-ft-lr3e5-s3-6m` resumed to 10M; `ppo-bc-ft-lr3e5-s1`
and `-s2` resumed from 3M to 6M (seed replicates of the longer-training effect).

**`ppo-bc-ft-cur4`** (curriculum: 4 keys moving to 2 over the first 1.5M steps, then
2 keys; otherwise as `ppo-bc-ft-lr3e5`): best val 36.7%, final val 35.3%; test
(final weights) **32.0%**, avg rank 8.14, out of steps / keys / goal keys / no doors
6.8 / 18.7 / 25.1 / 17.4%; against rule-based 208 / 132, z +4.12. At the top of the
3M band with γ 0.995 (32.3%) but not separable from seed noise with one seed; it
also trained only 1.5M steps at the real 2-key setting, so it is at least as
efficient as plain fine-tuning.

Started 12:25: `ppo-bc-ft-g995-s1-6m` (γ 0.995, λ 0.98, seed 1, 6M from `bc-rule`).

**Paused 2026-12-02 13:55 (user request).** All four runs stopped; each resumes from
its last saved `model.zip` (saved at every 100k-step validation):
`ppo-bc-ft-lr3e5-s3-6m` (target 10M), `ppo-bc-ft-lr3e5-s1` and `-s2` (target 6M),
`ppo-bc-ft-g995-s1-6m` (target 6M). Restart with
`python -m blueprince.train --resume <run> --timesteps <target> --threads 4`.

## End of experiments (2026-12-06)

The four paused runs were not resumed (user decision, D28). Resuming overwrote each
run's `model.zip` and `best_model.zip`, so the 6M weights of `ppo-bc-ft-lr3e5-s3-6m`
(35.0% test) and the 3M weights of `-s1` / `-s2` no longer exist; their test runs
remain in `results/runs/`. The weights that do exist were tested and copied to
`final_*.zip` so a later `--resume` cannot overwrite them:

| Run | Steps | Kept weights | Test win | Avg rank | Out of steps / keys / goal keys / no doors | Rooms | vs rule-based |
|---|---:|---|---:|---:|---|---:|---|
| `ppo-bc-ft-lr3e5-s1` | 5.8M | `final_5.8M.zip` | **36.2%** | 8.28 | 6.5 / 17.7 / 26.1 / 13.5% | 22.1 | 228 / 110, z +6.42 |
| `ppo-bc-ft-lr3e5-s3-6m` | 8.6M | `final_8.6M.zip` | 34.7% | 8.29 | 6.6 / 15.4 / 29.3 / 14.0% | 21.4 | 225 / 122, z +5.53 |
| `ppo-bc-ft-lr3e5-s2` | 5.8M | `final_5.8M.zip` | 33.7% | 8.21 | 7.0 / 17.4 / 27.1 / 14.8% | 21.8 | 212 / 119, z +5.11 |

(`ppo-bc-ft-lr3e5-s3-6m` `best_model.zip` is the same 8.6M weights.) Test runs:
`results/runs/test-ppo-bc-ft-lr3e5-{s1-5.8m,s3-8.6m,s2-5.8m}-model`.

**Final result for the report:** BC + PPO at lr 3e-5, three seeds, 5.8–8.6M steps:
**34.9% mean** (33.7–36.2%) against rule-based 24.4%, every seed z > 5. At 3M steps
the same three seeds average 30.8%. `ppo-bc-ft-g995-s1-6m` stopped at 1.7M and is
not part of any result.

