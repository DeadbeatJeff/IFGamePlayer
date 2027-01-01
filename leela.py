"""Leela Chess Zero style learner for Colossal Cave: PUCT tree search + policy/value network.

The network starts knowing nothing. Each move is chosen by searching ahead with Jericho save
states; the network then learns to predict the search's choices and the score that followed.
"""
import argparse
import collections
import math
import os
import pickle
import random
import signal
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import main as base
from main import VOCAB, QNetwork, tokens

# Plain movement verbs only: no magic words or other spoilers.
base.EXTRA_ACTIONS = ["north", "south", "east", "west", "northeast", "northwest", "southeast",
                      "southwest", "up", "down", "enter", "out", "wait"]
SCORE_SCALE = 10.0
stop = []  # set by Ctrl-C


class PolicyValueNet(nn.Module):
    """One state embedding feeding two heads: a logit per action, and expected future score."""

    def __init__(self, dim=128):
        super().__init__()
        self.state_emb = nn.EmbeddingBag(VOCAB, dim, mode="mean")
        self.action_emb = nn.EmbeddingBag(VOCAB, dim, mode="mean")
        self.policy = nn.Sequential(nn.Linear(dim * 3, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.value = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        for head in (self.policy, self.value):  # start uniform and neutral
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, states, action_lists):
        counts = [len(a) for a in action_lists]
        s = QNetwork.bag(self.state_emb, states)
        a = QNetwork.bag(self.action_emb, [x for lst in action_lists for x in lst])
        rep = s.repeat_interleave(torch.tensor(counts, device=s.device), dim=0)
        logits = self.policy(torch.cat([rep, a, rep * a], dim=1)).squeeze(1)
        return logits.split(counts), self.value(s).squeeze(1)


class Node:
    def __init__(self, prior):
        self.prior = prior
        self.visits, self.total = 0, 0.0
        self.reward, self.done = 0.0, False
        self.snap = self.actions = None
        self.children = []  # same order as actions

    def value(self):
        return self.total / self.visits if self.visits else 0.0


class MCTS:
    """PUCT search as in AlphaZero/Lc0, adapted to one player with rewards along the way."""

    def __init__(self, game, net, sims, c_puct=1.5, gamma=0.97):
        self.game, self.net = game, net
        self.sims, self.c_puct, self.gamma = sims, c_puct, gamma

    def expand(self, node, state):
        node.actions = self.game.actions()
        encoded = [tokens("act", a) for a in node.actions]
        with torch.no_grad():
            logits, value = self.net([state], [encoded])
        node.children = [Node(p) for p in logits[0].softmax(0).tolist()]
        return value.item()

    def select(self, node, low, high):
        root_n = math.sqrt(node.visits + 1)

        def puct(i):
            child = node.children[i]
            q = 0.0
            if child.visits:
                q = child.reward + self.gamma * child.value()
                q = (q - low) / (high - low) if high > low else 0.0  # scale into 0..1
            return q + self.c_puct * child.prior * root_n / (1 + child.visits)

        return max(range(len(node.children)), key=puct)

    def run(self, root, noise=True):
        """Search from `root` (already expanded); leaves the game back where it was."""
        if noise:  # Dirichlet noise so self-play keeps trying new things
            alpha = 10 / len(root.children)
            draws = [random.gammavariate(alpha, 1) for _ in root.children]
            for child, d in zip(root.children, draws):
                child.prior = 0.75 * child.prior + 0.25 * d / sum(draws)
        low, high = 0.0, 0.0
        for _ in range(self.sims):
            node, path = root, [root]
            while True:
                i = self.select(node, low, high)
                child = node.children[i]
                path.append(child)
                if child.snap is None:  # new position: play the move once and evaluate it
                    self.game.restore(node.snap)
                    state, delta, done = self.game.step(node.actions[i])
                    child.reward, child.done = delta / SCORE_SCALE, done
                    child.snap = self.game.snapshot()
                    value = 0.0 if done else self.expand(child, state)
                    break
                if child.done:
                    value = 0.0
                    break
                node = child
            for n in reversed(path):
                n.visits += 1
                n.total += value
                q = n.reward + self.gamma * value
                if n is not root:
                    low, high = min(low, q), max(high, q)
                value = q
        self.game.restore(root.snap)


def self_play(game, search, args, training=True):
    """One game. Returns training samples, the moves, and the best score along the way."""
    state = game.reset()
    root = Node(1.0)
    root.snap = game.snapshot()
    search.expand(root, state)
    history, path, best, best_len = [], [], game.score, 0
    for move in range(args.max_moves):
        if stop:
            break
        search.run(root, noise=training)
        visits = [c.visits for c in root.children]
        if training and move < args.explore_moves:
            i = random.choices(range(len(visits)), visits)[0]
        else:
            i = max(range(len(visits)), key=visits.__getitem__)
        action, child = root.actions[i], root.children[i]
        state = game.restore(root.snap)
        policy = [v / sum(visits) for v in visits]
        history.append([state, [tokens("act", a) for a in root.actions], policy, child.reward])
        path.append(action)
        if child.snap is None:  # only possible with very few simulations
            _, delta, child.done = game.step(action)
            history[-1][3] = delta / SCORE_SCALE
            child.snap = game.snapshot()
        state = game.restore(child.snap)
        if game.score > best:
            best, best_len = game.score, len(path)
        if child.done:
            break
        if child.actions is None:
            search.expand(child, state)
        root = child  # keep the part of the tree already searched

    # Value target: discounted score actually gained from each position onward.
    ret = 0.0
    if not child.done:
        with torch.no_grad():
            ret = search.net([state], [[tokens("act", "wait")]])[1].item()
    for sample in reversed(history):
        ret = sample[3] + search.gamma * ret
        sample[3] = ret
    return history, path, best, best_len


def learn(net, optimizer, replay, batches, batch_size=64):
    if len(replay) < batch_size:
        return float("nan")
    for _ in range(batches):
        states, actions, policies, returns = zip(*random.sample(replay, batch_size))
        logits, values = net(states, actions)
        policy_loss = torch.stack([-(torch.tensor(p, device=l.device) * l.log_softmax(0)).sum()
                                   for p, l in zip(policies, logits)]).mean()
        value_loss = F.mse_loss(values, torch.tensor(returns, device=values.device))
        loss = policy_loss + value_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def save(path, data, writer):
    """Write to a temporary file first, so Ctrl-C cannot corrupt a checkpoint."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        writer(data, f)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game-path")
    p.add_argument("--games", type=int, default=100000, help="total self-play games")
    p.add_argument("--minutes", type=float, default=0, help="stop after this long (0 = no limit)")
    p.add_argument("--sims", type=int, default=25, help="tree search simulations per move")
    p.add_argument("--max-moves", type=int, default=60)
    p.add_argument("--explore-moves", type=int, default=30, help="moves sampled by visit count")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--out", default="runs/leela")
    p.add_argument("--resume", action="store_true", help="continue from the checkpoint in --out")
    p.add_argument("--replay", metavar="FILE", help="replay a saved best.txt and exit")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    game = base.Game(base.find_game(args.game_path), args.seed)
    if args.replay:
        base.play(game, None, 0, replay=Path(args.replay).read_text().splitlines())
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = PolicyValueNet().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    replay = collections.deque(maxlen=20_000)
    played, best = 0, game.reset() and game.score
    checkpoint, cache = out / "checkpoint.pt", out / "valid_actions.pkl"
    if args.resume:
        data = torch.load(checkpoint, map_location=device, weights_only=False)  # our own file
        net.load_state_dict(data["net"])
        optimizer.load_state_dict(data["optimizer"])
        replay.extend(data["replay"])
        played, best = data["played"], data["best"]
        if cache.exists():
            game.valid_cache = pickle.loads(cache.read_bytes())
        print(f"Resumed after {played} games, best score {best}")
    elif checkpoint.exists():
        raise SystemExit(f"{checkpoint} exists: add --resume, or choose another --out.")

    search = MCTS(game, net, args.sims)
    main_pid = os.getpid()

    def request_stop(signum, frame):
        if os.getpid() != main_pid:  # Jericho's helper processes inherit this handler
            return
        if stop:  # second Ctrl-C: quit now, keeping the last periodic save
            raise KeyboardInterrupt
        stop.append(signum)
        print("\nStopping after this move, then saving...", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    start = time.time()
    while not stop and played < args.games:
        if args.minutes and time.time() - start > args.minutes * 60:
            break
        history, path, score, length = self_play(game, search, args)
        if stop:  # the unfinished game is not learned from
            break
        replay.extend(tuple(s) for s in history)
        loss = learn(net, optimizer, replay, batches=max(1, len(history) // 2))
        played += 1
        if score > best:
            best = score
            (out / "best.txt").write_text("\n".join(path[:length]) + "\n")
        print(f"game {played} | score {score} | best {best} | loss {loss:.3f}"
              f" | positions seen {len(game.valid_cache)} | {time.time() - start:.0f}s", flush=True)
        if played % 5 == 0:
            save(checkpoint, {"net": net.state_dict(), "optimizer": optimizer.state_dict(),
                              "replay": list(replay), "played": played, "best": best}, torch.save)
            save(cache, game.valid_cache, pickle.dump)
    save(checkpoint, {"net": net.state_dict(), "optimizer": optimizer.state_dict(),
                      "replay": list(replay), "played": played, "best": best}, torch.save)
    save(cache, game.valid_cache, pickle.dump)
    if stop:
        print(f"Saved after {played} games to {checkpoint}")
        return
    _, path, score, _ = self_play(game, search, args, training=False)
    print(f"Without exploration noise: peak score {score} in {len(path)} moves (start is 36)")


if __name__ == "__main__":
    main()
