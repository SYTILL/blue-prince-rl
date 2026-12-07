# Minimal Blue Prince: RL project (CS 175, Team 10)

Team: Songhao Gao, Junsang Yoon, Eason Chen.

This repository holds:
- a Gymnasium environment for a minimal version of *Blue Prince*,
- two baseline agents (random and rule-based),
- a Maskable PPO training pipeline with an MLP or a CNN policy,
- behaviour cloning of the rule-based agent, used as a warm start for PPO,
- an evaluation script on fixed test seeds,
- a local dashboard that shows evaluation and training and replays any game.

## Status (2026-12-06): experiments finished

Done:
- **Environment**: rules engine, Gymnasium wrapper and action masking, with 222 tests.
- **Baselines and evaluation**: random and rule-based agents, evaluated on 1000 test seeds.
- **PPO from scratch**: MLP and CNN policies, observation v2, curriculum, hyperparameter and reward-shaping tests (Exp 1–5).
- **Behaviour cloning + PPO fine-tuning** (Exp 7 and rounds 3–5): `bc.py` clones the rule-based agent into the PPO network, then `train.py --init-from` fine-tunes it with PPO. This is the first learned agent that beats the rule-based agent.
- **Dashboard and documentation**: design document, project log, experiment log.

**Main result.** PPO started from a behaviour-cloned copy of the rule-based agent and then trained at a low learning rate beats the rule-based agent: **34.9% win rate on average over three seeds (33.7–36.2%) against 24.4%**. PPO trained from scratch never got past 13%.

Results on the 1000 test seeds (1,000,000–1,000,999). Every game starts with 50 steps, 2 keys and 2 gems. "vs rule-based" is a paired McNemar test on the same games.

| Agent | Win rate | Avg highest rank | vs rule-based |
|---|---:|---:|---|
| Random | 0.0% | 3.69 | |
| PPO from scratch, MLP (`ppo-base`) | 7.5% | 7.69 | |
| PPO from scratch, best (observation v2, `ppo-obs2-s1b`) | 13.0% | 7.78 | worse |
| Behaviour cloning of the rule-based agent (`bc-rule`) | 24.0% | 8.00 | no difference |
| Rule-based (tuned heuristic) | 24.4% | 8.00 | |
| BC + PPO fine-tune, lr 3e-5, 3M steps (3 seeds) | 30.2–31.9% | 8.1–8.2 | z +3.4 to +4.4 |
| **BC + PPO fine-tune, seed 1, 5.8M steps** (`ppo-bc-ft-lr3e5-s1/final_5.8M.zip`) | **36.2%** | 8.28 | z **+6.42** |
| BC + PPO fine-tune, seed 3, 8.6M steps (`ppo-bc-ft-lr3e5-s3-6m/final_8.6M.zip`) | 34.7% | 8.29 | z +5.53 |
| BC + PPO fine-tune, seed 2, 5.8M steps (`ppo-bc-ft-lr3e5-s2/final_5.8M.zip`) | 33.7% | 8.21 | z +5.11 |

What the results show:
- **Starting PPO from a copy of the rule-based agent is what works.** Cloning alone matches the rule-based agent (24.0%, 97% of its moves on held-out games); the 10 points above it come from the PPO training that follows, which uses only the game reward.
- The gain holds across seeds: every seed beats rule-based with z > 5 at 5.8–8.6M steps, and with z > 3.3 already at 3M.
- It comes mostly from fewer key shortages (25.4 → 15–18% of games) and fewer dead ends with no doors (20.9 → 13.5–14.8%).
- The learning rate matters after the warm start: 1e-5 to 3e-5 works, 1e-4 first forgets the copied policy and ends near rule-based (24–26%).
- Other changes (entropy, rollout size, clip, discount, a 512×512 network, curriculum) all land at 29–32% at 3M steps. Only longer training helps (3M: 30.8% mean; 5.8–8.6M: 34.9% mean).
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
   - On the Evaluation tab, load a run from `results/runs/` (for example `test-ppo-bc-ft-lr3e5-s1-5.8m-model`) and click a game to replay it.
4. **Train the best setup** (behaviour cloning, then PPO fine-tuning with observation v2):
   ```
   python -m blueprince.bc collect --games 12000
   python -m blueprince.bc train --name bc-rule --epochs 15
   python -m blueprince.train --name my-ft --init-from bc-rule --obs 2 --lr 3e-5 --timesteps 6e6 --n-envs 8 --seed 0
   python -m blueprince.evaluate --agents ppo --ppo-model my-ft --out results/runs/test-my-ft
   ```
   To continue a finished or stopped run, use `--resume`, for example `python -m blueprince.train --resume my-ft --timesteps 10e6`.
5. **Remaining work** (experiments are finished, D28):
   1. **Qualitative analysis.** Replay games where the best agent (`test-ppo-bc-ft-lr3e5-s1-5.8m-model`) and rule-based (`test-rule`) disagree, and describe what the learned agent does differently, especially around keys. The proposal promises this.
   2. **Final report** (due 2026-12-10), written from [EXPERIMENTS.md](EXPERIMENTS.md) and [PROJECT_LOG.md](PROJECT_LOG.md).

   The four runs paused on 2026-12-02 were not resumed. `--resume` overwrites `model.zip` and `best_model.zip`, so the final weights are kept as `final_*.zip`.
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
| `blueprince/train.py` | Maskable PPO training with validation and checkpoints (`--policy mlp` or `cnn`; `--init-from` starts from saved weights) |
| `blueprince/bc.py` | behaviour cloning: collects rule-based games and trains the PPO network to copy them |
| `blueprince/networks.py` | BoardCNN feature extractor for the CNN policy |
| `blueprince/evaluate.py` | evaluation on fixed seeds, metrics, plot, saving runs |
| `blueprince/replay.py` | rebuilds a game frame by frame from seed + actions |
| `blueprince/dashboard.py`, `dashboard.html` | local dashboard server (standard library only) and page |
| `tests/test_env.py` | sanity cases from the proposal and rule checks |
| `results/` | baseline results (`summary.json`, `summary.png`, per-game CSVs) |
| `results/runs/` | saved evaluation runs, including the test runs of each PPO model |
| `results/training/<run>/` | each training run: `config.json`, `progress.jsonl`, `best_model.zip`, `model.zip`, TensorBoard `tb/`; `final_*.zip` are the kept weights of the final agents |
| `DESIGN.md` | system design: rules, spaces, reward, seeds, code |
| `EXPERIMENTS.md` | every training experiment, results and next ideas |
| `PROJECT_LOG.md` | timeline, every decision with its reason, results, analysis notes, report material |
| `web/drafting-manor.html` | playable web version (the rule reference) |
| `actions.md`, `rooms.md` | original design notes: action space and room list |
