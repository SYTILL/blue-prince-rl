"""Behaviour cloning from the rule-based agent, as a warm start for PPO (Exp 7).

    python -m blueprince.bc collect --games 6000 --out results/bc/rule_v2.npz
    python -m blueprince.bc train --data results/bc/rule_v2.npz --name bc-rule
    python -m blueprince.train --name ppo-bc --init-from bc-rule --obs 2 --lr 1e-4 ...

collect: plays the rule-based agent on seeds BC_SEED_START.. (separate from the
validation seeds 500,000+ and the test seeds 1,000,000+) and stores, for every
decision, the observation (version 2), the action mask, the action taken and the
discounted return from that point (game reward only, gamma 0.99).

train: builds a MaskablePPO with the same observation and network as the PPO runs
and fits it by supervised learning: cross-entropy of the masked policy on the
rule-based action, plus a squared error of the value head on the return. The value
target matters because the PPO runs' critic explains little of the return
(explained variance 0.2-0.4). Writes results/training/<name>/model.zip and
best_model.zip (so PPOAgent("<name>") and train.py --init-from work), config.json,
and the policy's own win rate on the 300 validation seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .agents import TRAINING_DIR, PPOAgent, RuleBasedAgent
from .env import BluePrinceEnv
from .evaluate import evaluate, summarize

BC_SEED_START = 2_000_000
VAL_SEED_START = 500_000
GAMMA = 0.99


def _collect_chunk(seeds):
    env = BluePrinceEnv(obs_version=2)
    agent = RuleBasedAgent()
    obs_l, mask_l, act_l, ret_l, seed_l, wins = [], [], [], [], [], 0
    for s in seeds:
        obs, _ = env.reset(seed=s)
        agent.reset(s)
        rewards = []
        while True:
            mask = env.action_masks()
            a = agent.act(env)
            obs_l.append(obs.astype(np.float16))
            mask_l.append(mask)
            act_l.append(a)
            seed_l.append(s)
            obs, r, term, trunc, info = env.step(a)
            rewards.append(r)
            if term or trunc:
                break
        g, rets = 0.0, []
        for r in reversed(rewards):
            g = r + GAMMA * g
            rets.append(g)
        ret_l.extend(reversed(rets))
        wins += int(info["win"])
    return (np.stack(obs_l), np.stack(mask_l), np.array(act_l, dtype=np.int16),
            np.array(ret_l, dtype=np.float32), np.array(seed_l, dtype=np.int64), wins)


def collect(games, out, workers):
    seeds = list(range(BC_SEED_START, BC_SEED_START + games))
    chunks = [seeds[i:i + 100] for i in range(0, games, 100)]
    t0 = time.time()
    with Pool(workers) as pool:
        parts = pool.map(_collect_chunk, chunks)
    obs, mask, act, ret, chunk, wins = (np.concatenate([p[i] for p in parts]) if i < 5 else sum(p[5] for p in parts)
                                        for i in range(6))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(out, obs=obs, mask=mask, act=act, ret=ret, game=chunk)
    print(f"{games} games, {len(act):,} decisions, rule-based win rate {wins / games:.1%}, "
          f"{time.time() - t0:.0f}s -> {out}", flush=True)


def train(data, name, epochs, lr, batch, net, value_coef, threads, val_games):
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    d = np.load(data)
    obs, mask, act, ret, game = d["obs"], d["mask"], d["act"].astype(np.int64), d["ret"], d["game"]
    hold = game >= np.quantile(np.unique(game), 0.9)           # last 10% of the games held out, split by game
    tr, va = np.where(~hold)[0], np.where(hold)[0]

    env = DummyVecEnv([lambda: BluePrinceEnv(obs_version=2)])
    layers = [int(x) for x in net.split(",")]
    model = MaskablePPO("MlpPolicy", env, policy_kwargs={"net_arch": {"pi": layers, "vf": layers}},
                        learning_rate=3e-4, device="cpu", verbose=0, seed=0)
    policy = model.policy
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    def batches(idx, shuffle):
        if shuffle:
            idx = np.random.permutation(idx)
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            yield (torch.as_tensor(obs[j], dtype=torch.float32), torch.as_tensor(act[j]),
                   torch.as_tensor(mask[j]), torch.as_tensor(ret[j]))

    def run_epoch(idx, learn):
        policy.train(learn)
        n = nll = vl = correct = 0.0
        with torch.set_grad_enabled(learn):
            for o, a, m, r in batches(idx, learn):
                values, logp, _ = policy.evaluate_actions(o, a, action_masks=m)
                v_loss = torch.nn.functional.mse_loss(values.flatten(), r)
                loss = -logp.mean() + value_coef * v_loss
                if learn:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()
                else:
                    dist = policy.get_distribution(o, action_masks=m)
                    correct += (dist.distribution.probs.argmax(1) == a).sum().item()
                k = len(a)
                n += k
                nll += -logp.sum().item()
                vl += v_loss.item() * k
        return nll / n, vl / n, correct / n

    run_dir = os.path.join(TRAINING_DIR, name)
    os.makedirs(run_dir, exist_ok=True)
    log = []
    print(f"{len(tr):,} training / {len(va):,} held-out decisions", flush=True)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_nll, tr_v, _ = run_epoch(tr, True)
        va_nll, va_v, va_acc = run_epoch(va, False)
        row = {"epoch": ep, "train_nll": tr_nll, "train_value_mse": tr_v, "val_nll": va_nll,
               "val_value_mse": va_v, "val_action_acc": va_acc, "seconds": round(time.time() - t0, 1)}
        log.append(row)
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
              flush=True)

    model.save(os.path.join(run_dir, "model.zip"))
    model.save(os.path.join(run_dir, "best_model.zip"))
    s = summarize(evaluate(PPOAgent(model=model), range(VAL_SEED_START, VAL_SEED_START + val_games)))
    print(f"BC policy on {val_games} validation games: win {s['win_rate']:.1%}, "
          f"avg highest rank {s['avg_max_rank']:.2f}, losses {s['loss_causes']}", flush=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"name": name, "kind": "behaviour cloning", "data": data, "status": "done",
                   "args": {"epochs": epochs, "lr": lr, "batch": batch, "net": net, "value_coef": value_coef,
                            "obs": 2},
                   "epochs": log, "best_val_win_rate": s["win_rate"],
                   "val": {k: s[k] for k in ("games", "win_rate", "avg_max_rank", "loss_causes")},
                   "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    print(f"Saved to {run_dir}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--games", type=int, default=6000)
    c.add_argument("--out", default=os.path.join("results", "bc", "rule_v2.npz"))
    c.add_argument("--workers", type=int, default=6)
    t = sub.add_parser("train")
    t.add_argument("--data", default=os.path.join("results", "bc", "rule_v2.npz"))
    t.add_argument("--name", default="bc-rule")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--net", default="256,256")
    t.add_argument("--value-coef", type=float, default=0.5)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--val-games", type=int, default=300)
    a = p.parse_args(argv)
    if a.cmd == "collect":
        collect(a.games, a.out, a.workers)
    else:
        train(a.data, a.name, a.epochs, a.lr, a.batch, a.net, a.value_coef, a.threads, a.val_games)


if __name__ == "__main__":
    main()
