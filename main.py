"""Learn to play Colossal Cave (advent.z5) with Jericho and a Deep Q-Network."""
import argparse
import collections
import math
import os
import pickle
import random
import re
import signal
import time
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from jericho import FrotzEnv

VOCAB = 8192  # hashed vocabulary size, so no model download is needed
# Magic words and moves that Jericho's action generator may not propose.
EXTRA_ACTIONS = ["north", "south", "east", "west", "northeast", "northwest", "southeast",
                 "southwest", "up", "down", "enter", "out", "xyzzy", "plugh", "plover", "wait"]
NOVELTY_BONUS = 0.3


def tokens(prefix, text):
    """Hashed words and word pairs; the prefix keeps e.g. inventory and room words apart."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return [zlib.crc32(f"{prefix}:{g}".encode()) % VOCAB for g in grams] or [0]


class Game:
    """Jericho wrapper: state features, legal actions, rewards and snapshots."""

    def __init__(self, path, seed):
        self.env = FrotzEnv(str(path), seed=seed)
        self.valid_cache = {}
        self.portable = set()  # objects ever carried; everything else is scenery

    def reset(self):
        obs, info = self.env.reset()
        self.score = info["score"]
        self.obs = obs
        return self._observe()

    def _observe(self):
        loc = self.env.get_player_location()
        self.room = loc.num if loc else -1
        carried = self.env.get_inventory()
        self.portable.update(o.num for o in carried)
        self.inventory = tuple(sorted(o.name for o in carried))
        # "Situation" = room + state of its fixed scenery (so unlocking a door counts as progress).
        self.situation = (self.room, tuple((o.num, bytes(o.attr)) for o in self.env.get_world_objects()
                                           if o.parent == self.room and o.num not in self.portable))
        # Includes item flags, so a lit lamp differs from an unlit one.
        self.carried = tuple(sorted((o.num, bytes(o.attr)) for o in carried))
        return (tokens("obs", self.obs)
                + tokens("room", loc.name if loc else "unknown")
                + tokens("inv", " ".join(self.inventory) or "nothing"))

    def _action_key(self):
        """What the legal actions depend on. Jericho's search takes ~0.5 s, so cache hard."""
        player = self.env.get_player_object().num
        objects = self.env.get_world_objects()
        here = tuple(o.num for o in objects if o.parent in (self.room, player))
        flags = b"".join(bytes(o.attr) for o in objects)  # doors, locks, lamp on/off...
        return self.room, here, flags

    def actions(self):
        key = self._action_key()
        if key not in self.valid_cache:
            found = self.env.get_valid_actions()
            self.valid_cache[key] = list(dict.fromkeys(found + EXTRA_ACTIONS))
        return self.valid_cache[key]

    def step(self, action):
        self.obs, _, done, info = self.env.step(action)
        delta = info["score"] - self.score
        self.score = info["score"]
        # Advent offers reincarnation instead of ending at once; treat death as terminal.
        done = done or "reincarnat" in self.obs.lower()
        return self._observe(), delta, done

    def snapshot(self):
        return self.env.get_state(), self.score, self.obs

    def restore(self, snap):
        state, self.score, self.obs = snap
        self.env.set_state(state)
        return self._observe()


class QNetwork(nn.Module):
    """Scores (state, action) pairs, so the action set can differ in every room."""

    def __init__(self, dim=128):
        super().__init__()
        self.state_emb = nn.EmbeddingBag(VOCAB, dim, mode="mean")
        self.action_emb = nn.EmbeddingBag(VOCAB, dim, mode="mean")
        self.head = nn.Sequential(nn.Linear(dim * 3, dim), nn.ReLU(), nn.Linear(dim, 1))

    @staticmethod
    def bag(emb, seqs):
        device = emb.weight.device
        flat = torch.tensor([t for s in seqs for t in s], device=device)
        offsets = torch.tensor([0] + [len(s) for s in seqs[:-1]], device=device).cumsum(0)
        return emb(flat, offsets)

    def forward(self, states, action_lists):
        """One tensor of Q-values per state."""
        counts = [len(a) for a in action_lists]
        s = self.bag(self.state_emb, states)
        s = s.repeat_interleave(torch.tensor(counts, device=s.device), dim=0)
        a = self.bag(self.action_emb, [x for lst in action_lists for x in lst])
        return self.head(torch.cat([s, a, s * a], dim=1)).squeeze(1).split(counts)


class Agent:
    def __init__(self, device, gamma=0.97):
        self.q, self.target = QNetwork().to(device), QNetwork().to(device)
        self.target.load_state_dict(self.q.state_dict())
        self.optim = torch.optim.Adam(self.q.parameters(), lr=1e-3)
        self.replay = collections.deque(maxlen=50_000)
        self.priority = collections.deque(maxlen=5_000)  # rare score-changing steps
        self.gamma = gamma

    def act(self, state, actions, epsilon):
        if random.random() < epsilon:
            return random.randrange(len(actions))
        with torch.no_grad():
            return int(self.q([state], [[tokens("act", a) for a in actions]])[0].argmax())

    def remember(self, transition, scored):
        self.replay.append(transition)
        if scored:
            self.priority.append(transition)

    def learn(self, batch_size=64):
        if len(self.replay) < batch_size:
            return
        batch = random.sample(self.replay, batch_size * 3 // 4)
        pool = self.priority or self.replay
        batch += random.choices(pool, k=batch_size - len(batch))
        states, actions, rewards, next_states, next_actions, dones = zip(*batch)

        current = torch.cat(self.q(states, [[a] for a in actions]))
        with torch.no_grad():  # Double DQN: online net picks, target net evaluates
            online = self.q(next_states, next_actions)
            frozen = self.target(next_states, next_actions)
            best_next = torch.stack([f[o.argmax()] for o, f in zip(online, frozen)])
            done = torch.tensor(dones, dtype=torch.float32, device=current.device)
            target = torch.tensor(rewards, dtype=torch.float32, device=current.device)
            target += self.gamma * (1 - done) * best_next

        loss = F.smooth_l1_loss(current, target)
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.optim.step()
        with torch.no_grad():
            for t, o in zip(self.target.parameters(), self.q.parameters()):
                t.lerp_(o, 0.01)


class Archive:
    """Go-Explore style memory: restart from promising places instead of always at the road."""

    def __init__(self):
        self.cells = {}

    def offer(self, game, path):
        key = (game.situation, game.carried, game.score)
        cell = self.cells.get(key)
        if cell is None or len(path) < len(cell["path"]):
            self.cells[key] = {"snap": game.snapshot(), "path": list(path), "items": len(game.inventory),
                               "situation": game.situation,
                               "score": game.score, "visits": cell["visits"] if cell else 0}

    def sample(self):
        cells = list(self.cells.values())
        top = max(c["score"] for c in cells)
        # Pick a situation first (rarely restarted ones preferred), so that one room with many
        # dropped-object variations cannot crowd out a newly reached place.
        places = collections.defaultdict(list)
        for c in cells:
            places[c["situation"]].append(c)
        groups = list(places.values())
        place_weights = [math.exp((max(c["score"] for c in g) - top) / 10)
                        / math.sqrt(1 + sum(c["visits"] for c in g)) for g in groups]
        group = random.choices(groups, place_weights)[0]
        # Within it: carrying more (keys, lit lamp...) and less often tried is better.
        cell = random.choices(group, [(1 + c["items"]) ** 2 / (1 + c["visits"]) for c in group])[0]
        cell["visits"] += 1
        return cell


def new_progress():
    return {"episode": 0, "epsilon": 1.0, "best_score": None, "best_path": [],
            "archive": Archive(), "seen": collections.Counter(),
            "scores": collections.deque(maxlen=20)}


def save_checkpoint(path, game, agent, progress, seed):
    """Everything needed to carry on. Written to a temporary file first, then swapped in."""
    data = {"seed": seed, "progress": progress,
            "q": agent.q.state_dict(), "target": agent.target.state_dict(),
            "optim": agent.optim.state_dict(),
            "replay": agent.replay, "priority": agent.priority,
            "valid_cache": game.valid_cache, "portable": game.portable,
            "rng": random.getstate(), "torch_rng": torch.get_rng_state()}
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, game, agent, seed):
    # Unpickles arbitrary objects, so only resume from checkpoints you made yourself.
    device = next(agent.q.parameters()).device
    data = torch.load(path, map_location=device, weights_only=False)
    if data["seed"] != seed:
        raise SystemExit(f"This checkpoint was made with --seed {data['seed']}; use the same one.")
    agent.q.load_state_dict(data["q"])
    agent.target.load_state_dict(data["target"])
    agent.optim.load_state_dict(data["optim"])
    agent.replay, agent.priority = data["replay"], data["priority"]
    game.valid_cache, game.portable = data["valid_cache"], data["portable"]
    random.setstate(data["rng"])
    torch.set_rng_state(data["torch_rng"].cpu())
    return data["progress"]


def train(game, agent, args, out, progress):
    """Returns True if the user asked it to stop."""
    archive, seen, scores = progress["archive"], progress["seen"], progress["scores"]
    start_time = time.time()
    stop = []
    main_pid = os.getpid()

    def request_stop(signum, frame):
        if os.getpid() != main_pid:  # Jericho's helper processes inherit this handler
            return
        if stop:  # second Ctrl-C: give up immediately, keeping the last periodic save
            raise KeyboardInterrupt
        stop.append(signum)
        print("\nStopping after this move, then saving...", flush=True)

    old_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for episode in range(progress["episode"] + 1, args.episodes + 1):
            if stop or (args.minutes and time.time() - start_time > args.minutes * 60):
                break
            state = game.reset()
            path = []
            if progress["best_score"] is None:
                progress["best_score"] = game.score
            archive.offer(game, path)
            explore = episode % 4 != 0 and len(archive.cells) > 1  # every 4th episode starts fresh
            if explore:
                cell = archive.sample()
                state, path = game.restore(cell["snap"]), list(cell["path"])

            actions = game.actions()
            visited = set()
            for _ in range(args.max_steps):
                # Random moves from archived places find new ground; the network learns from them
                # off-policy. Fresh starts follow the network (epsilon-greedy).
                i = agent.act(state, actions, 1.0 if explore else progress["epsilon"])
                action = actions[i]
                next_state, delta, done = game.step(action)
                path.append(action)

                key = (game.situation, game.carried)
                bonus = 0.0
                if key not in visited:  # first time this episode; fades with familiarity
                    visited.add(key)
                    seen[key] += 1
                    bonus = NOVELTY_BONUS / math.sqrt(seen[key])
                reward = delta / 5 + bonus - 0.01 - (2.0 if done else 0.0)

                next_actions = actions if done else game.actions()
                agent.remember((state, tokens("act", action), reward, next_state,
                                [tokens("act", a) for a in next_actions], done), delta != 0)
                agent.learn()
                state, actions = next_state, next_actions

                if game.score > progress["best_score"]:
                    progress["best_score"], progress["best_path"] = game.score, list(path)
                    (out / "best.txt").write_text("\n".join(path) + "\n")
                    print(f"  new best score {game.score} in {len(path)} moves", flush=True)
                if done:
                    break
                archive.offer(game, path)
                if stop:
                    break

            if stop:  # the unfinished episode is not counted
                break
            progress["episode"] = episode
            scores.append(game.score)
            progress["epsilon"] = max(args.epsilon_min, progress["epsilon"] * args.epsilon_decay)
            if episode % 10 == 0:
                torch.save(agent.q.state_dict(), out / "model.pt")
                print(f"episode {episode} | best {progress['best_score']} | avg end score {sum(scores)/len(scores):.1f}"
                      f" | rooms {len({c['situation'][0] for c in archive.cells.values()})} | cells {len(archive.cells)} | eps {progress['epsilon']:.2f}"
                      f" | {time.time() - start_time:.0f}s", flush=True)
            if episode % args.save_every == 0:
                save_checkpoint(out / "checkpoint.pt", game, agent, progress, args.seed)
        save_checkpoint(out / "checkpoint.pt", game, agent, progress, args.seed)
        torch.save(agent.q.state_dict(), out / "model.pt")
        print(f"Saved at episode {progress['episode']} to {out}/checkpoint.pt")
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    return bool(stop)


def play(game, agent, steps, replay=None, verbose=True):
    """Replay a recorded route, or play the learned policy greedily."""
    state = game.reset()
    best = game.score
    for n, action in enumerate(replay if replay is not None else [None] * steps, 1):
        if action is None:
            actions = game.actions()
            action = actions[agent.act(state, actions, 0.0)]
        state, _, done = game.step(action)
        best = max(best, game.score)
        if verbose:
            print(f"{n}. > {action}   [score {game.score}]\n{game.obs.strip()}\n")
        if done:
            break
    return game.score, best


def find_game(path):
    for p in [path] if path else ["advent.z5", "Advent.z5"]:
        if Path(p).expanduser().is_file():
            return Path(p).expanduser()
    raise SystemExit("Game file not found. Pass --game-path /path/to/advent.z5")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-path")
    p.add_argument("--episodes", type=int, default=20000)
    p.add_argument("--max-steps", type=int, default=50, help="moves per training episode")
    p.add_argument("--minutes", type=float, default=0, help="stop training after this long (0 = no limit)")
    p.add_argument("--walkthrough-steps", type=int, default=100)
    p.add_argument("--epsilon-min", type=float, default=0.1)
    p.add_argument("--epsilon-decay", type=float, default=0.99)
    p.add_argument("--seed", type=int, default=5, help="game and training random seed")
    p.add_argument("--out", default="runs", help="where to write model.pt and best.txt")
    p.add_argument("--resume", action="store_true", help="continue from the checkpoint in --out")
    p.add_argument("--save-every", type=int, default=25, help="episodes between checkpoints")
    p.add_argument("--replay", metavar="FILE", help="replay a saved best.txt (same --seed) and exit")
    p.add_argument("--smoke-test", action="store_true", help="check the environment and exit")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # these nets are tiny; extra threads only add overhead
    game = Game(find_game(args.game_path), args.seed)

    if args.smoke_test:
        game.reset()
        print(game.obs.strip(), f"\nScore: {game.score}\nLegal actions: {game.actions()}")
        return

    agent = Agent("cuda" if torch.cuda.is_available() else "cpu")
    if args.replay:
        play(game, agent, 0, replay=Path(args.replay).read_text().splitlines())
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.pt"
    if args.resume:
        if not checkpoint.exists():
            raise SystemExit(f"Nothing to resume: {checkpoint} does not exist.")
        progress = load_checkpoint(checkpoint, game, agent, args.seed)
        print(f"Resuming after episode {progress['episode']}, best score {progress['best_score']}")
    elif checkpoint.exists() or (out / "best.txt").exists():
        raise SystemExit(f"{out}/ already holds results. Add --resume, or choose another --out.")
    else:
        progress = new_progress()
    start_score = game.reset() and game.score
    if train(game, agent, args, out, progress):
        return
    best_score, best_path = progress["best_score"], progress["best_path"]

    print("\n--- BEST ROUTE FOUND DURING TRAINING ---\n")
    if best_path:
        play(game, agent, 0, replay=best_path)
    final, peak = play(game, agent, args.walkthrough_steps, verbose=False)
    print(f"Starting score: {start_score} | best route: {best_score} | "
          f"greedy policy: ends {final}, peaks {peak} (out of 350)")


if __name__ == "__main__":
    main()
