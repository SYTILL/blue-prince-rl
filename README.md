# Minimal Blue Prince: RL project (CS 175, Team 10)

Team: Songhao Gao, Junsang Yoon, Eason Chen.

This repository holds:
- a Gymnasium environment for a minimal version of *Blue Prince*,
- two baseline agents (random and rule-based),
- a Maskable PPO training pipeline with an MLP or a CNN policy,
- behaviour cloning of the rule-based agent, used as a warm start for PPO,
- an evaluation script on fixed test seeds,
- a local dashboard that shows evaluation and training and replays any game.

## Status (2026-12-02)

Done:
- **Environment**: rules engine, Gymnasium wrapper and action masking, with 222 tests.
- **Baselines and evaluation**: random and rule-based agents, evaluated on 1000 test seeds.
- **PPO from scratch**: MLP and CNN policies, observation v2, curriculum, hyperparameter and reward-shaping tests (Exp 1–5).
- **Behaviour cloning + PPO fine-tuning** (Exp 7 and rounds 3–5): `bc.py` clones the rule-based agent into the PPO network, then `train.py --init-from` fine-tunes it with PPO. This is the first learned agent that beats the rule-based agent.
- **Dashboard and documentation**: design document, project log, experiment log.

Results on the 1000 test seeds (1,000,000–1,000,999). Every game starts with 50 steps, 2 keys and 2 gems.

| Agent | Win rate | Avg highest rank |
|---|---:|---:|
| Random | 0.0% | 3.69 |
| PPO from scratch, MLP (`ppo-base`) | 7.5% | 7.69 |
| PPO from scratch, best (observation v2, `ppo-obs2-s1b`) | 13.0% | 7.78 |
| Behaviour cloning of the rule-based agent (`bc-rule`) | 24.0% | 8.00 |
| Rule-based (tuned heuristic) | 24.4% | 8.00 |
| BC + PPO fine-tune, 3M steps (`ppo-bc-ft-lr3e5`, 3 seeds, best checkpoints) | 30.5–31.3% | 8.07 (seed 0) |
| **BC + PPO fine-tune, 6M steps (`ppo-bc-ft-lr3e5-s3-6m`)** | **35.0%** | 8.31 |

What the results show:
- **Starting PPO from a copy of the rule-based agent is what works.** The best agent wins 35.0% against the rule-based agent's 24.4%. On the same games it wins 221 that rule-based loses and loses 115 that rule-based wins (paired McNemar z +5.78).
- The gain holds across seeds: three 3M-step runs at lr 3e-5 give 30.5, 31.3 and 30.6% (best checkpoints), each beating rule-based with z > 3.5.
- It comes mostly from fewer key shortages (25.4 → 16.4% of games) and fewer dead ends with no doors (20.9 → 12.3%).
- The learning rate matters after the warm start: 1e-5 to 3e-5 works, 1e-4 first forgets the copied policy and ends near rule-based (24–26%).
- Other changes (entropy, rollout size, clip, discount, a 512×512 network, curriculum) all land at 29–32% at 3M steps. Only longer training helps (6M: 33.1% and 35.0%).
- The learned agent also beats rule-based with other starting keys and gems, which it never trained on (+2 points with 1 key, up to +13 with 5 keys).
- PPO from scratch tops out at 13.0%. Observation v2 was its only clear gain; the CNN, longer training, hyperparameters and reward shaping did not help.
- Validation (300 seeds) overstates test results by up to 8 points, so only test numbers are reported.

All the details are in three files:
- [EXPERIMENTS.md](EXPERIMENTS.md): every training run with its settings and results.
- [PROJECT_LOG.md](PROJECT_LOG.md): timeline, decisions with their reasons, analysis notes and material for the report.
- [DESIGN.md](DESIGN.md): how the system works.

## Where to start

1. **Set up and check.** Follow *Setup* below, then run `python -m pytest`. All tests should pass.
2. **Read [DESIGN.md](DESIGN.md).** It covers:
   - the rules,
   - the action space (183 actions with a mask),
   - the observation (version 1: 834 numbers; version 2: 867),
   - the reward and the seeds,
   - how to add an agent.
3. **Look at the results.** Run `python -m blueprince.dashboard`.
   - The Training tab shows the learning curves.
   - On the Evaluation tab, load a run from `results/runs/` (for example `test-ppo-bc-ft-lr3e5-s3-6m-model`) and click a game to replay it.
4. **Train the best setup** (behaviour cloning, then PPO fine-tuning with observation v2):
   ```
   python -m blueprince.bc collect --games 12000
   python -m blueprince.bc train --name bc-rule --epochs 15
   python -m blueprince.train --name my-ft --init-from bc-rule --obs 2 --lr 3e-5 --timesteps 6e6 --n-envs 8 --seed 0
   python -m blueprince.evaluate --agents ppo --ppo-model my-ft --out results/runs/test-my-ft
   ```
   To continue a finished or stopped run, use `--resume`, for example `python -m blueprince.train --resume my-ft --timesteps 10e6`.
5. **Paused runs.** Four runs were paused on 2026-12-02 and resume from their last `model.zip` with `python -m blueprince.train --resume <run> --timesteps <target> --threads 4`:
   - `ppo-bc-ft-lr3e5-s3-6m` (to 10M),
   - `ppo-bc-ft-lr3e5-s1` and `ppo-bc-ft-lr3e5-s2` (to 6M, seed replicates of the longer-training gain),
   - `ppo-bc-ft-g995-s1-6m` (γ 0.995, to 6M).
6. **Log what you do.** Add each run to [EXPERIMENTS.md](EXPERIMENTS.md) and each decision to [PROJECT_LOG.md](PROJECT_LOG.md), with the date and the reason. The report will be written from these files.

## Setup

Python 3.12. CPU only is fine.

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```
python -m pytest                                   # 222 tests, about a minute
python -m blueprince.evaluate                      # random + rule on the 1000 test seeds
python -m blueprince.evaluate --out results --plot # also write CSV, JSON and PNG
python -m blueprince.evaluate --agents rule --n 200 --keys 5 --gems 5
python -m blueprince.dashboard                     # live dashboard at http://127.0.0.1:8175
python -m blueprince.train --name my-run --timesteps 3e6               # MLP policy
python -m blueprince.train --name my-cnn --timesteps 3e6 --policy cnn  # CNN policy
python -m blueprince.train --name my-v2 --timesteps 3e6 --obs 2        # observation version 2
python -m blueprince.evaluate --agents random rule ppo --ppo-model ppo-cnn
```

Test seeds (1,000,000 and up) are for final comparisons only. Training validates on seeds 500,000 and up.

## Files

| Path | What it is |
|---|---|
| `blueprince/rooms.py` | the 99 rooms |
| `blueprince/game.py` | rules engine (pure Python) |
| `blueprince/env.py` | Gymnasium wrapper and observation encoding |
| `blueprince/agents.py` | random, rule-based and PPO agents |
| `blueprince/train.py` | Maskable PPO training with validation and checkpoints (`--policy mlp` or `cnn`) |
| `blueprince/bc.py` | behaviour cloning: collects rule-based games and trains the PPO network to copy them |
| `blueprince/networks.py` | BoardCNN feature extractor for the CNN policy |
| `blueprince/evaluate.py` | evaluation on fixed seeds, metrics, plot, saving runs |
| `blueprince/replay.py` | rebuilds a game frame by frame from seed + actions |
| `blueprince/dashboard.py`, `dashboard.html` | local dashboard server (standard library only) and page |
| `tests/test_env.py` | sanity cases from the proposal and rule checks |
| `results/` | baseline results (`summary.json`, `summary.png`, per-game CSVs) |
| `results/runs/` | saved evaluation runs, including the test runs of each PPO model |
| `results/training/<run>/` | each training run: `config.json`, `progress.jsonl`, `best_model.zip`, `model.zip`, TensorBoard `tb/` |
| `DESIGN.md` | system design: rules, spaces, reward, seeds, code |
| `EXPERIMENTS.md` | every training experiment, results and next ideas |
| `PROJECT_LOG.md` | timeline, every decision with its reason, results, analysis notes, report material |
| `web/drafting-manor.html` | playable web version (the rule reference) |
| `actions.md`, `rooms.md` | original design notes: action space and room list |
