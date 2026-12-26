import gzip
import math
import os
import pickle
import random
from collections import deque, defaultdict
from jericho import FrotzEnv

# --- 1. CONFIGURATION ---
ROM_PATH = "advent.z5"
CHECKPOINT_FILE = "advent_q_checkpoint.pkl.gz"
WALKTHROUGH_FILE = "best_walkthrough.txt"

ADDITIONAL_EPISODES = 1_000_000
SAVE_EVERY_EPISODES = 2500

GAMMA = 0.99
LEARNING_RATE = 0.15
BACKWARD_LR = 0.20          # End-of-episode value backup rate
C_PUCT = 1.0                # Balanced exploration constant

EPS_START = 0.15
EPS_END = 0.05
EPS_DECAY_EPISODES = 100_000

MAX_STEPS = 5000
ELITE_CHECKPOINTS = 50
FRONTIER_CHECKPOINTS = 100
MAX_FRONTIER_CHECKPOINTS = ELITE_CHECKPOINTS + FRONTIER_CHECKPOINTS
MAX_POSSIBLE_SCORE = 350

BLOCKED_ACTIONS = {"script", "transcript", "unscript"}

FALLBACK_ACTIONS = [
    "north", "south", "east", "west", "up", "down", "in", "out",
    "ne", "nw", "se", "sw",
    "look", "inventory", "score",
    "get keys", "get lamp", "get food", "get bottle", "get cage", "get rod",
    "get bird", "get gold", "get diamonds", "get silver", "get jewelry", "get coins",
    "get axe", "get trident", "get eggs", "get emerald", "get pyramid",
    "get platinum", "get vase", "get pillow", "get rug", "get spices",
    "get chain", "get chest", "get pearl", "get magazine", "get batteries",
    "on", "off", "light lamp", "extinguish lamp",
    "unlock grate", "open grate", "catch bird", "free bird",
    "throw axe", "attack dwarf", "kill dwarf", "attack troll", "attack dragon",
    "open clam", "open oyster", "feed bear", "unlock chain", "get bear",
    "pour water", "pour oil", "fill bottle", "drink water", "read magazine",
    "wave rod", "rub lamp", "break mirror",
    "xyzzy", "plugh", "plover", "fee", "fie", "foe", "foo",
    "drop keys", "drop lamp", "drop food", "drop bottle", "drop cage", "drop rod",
    "drop bird", "drop gold", "drop diamonds", "drop silver", "drop jewelry", "drop coins",
    "drop axe", "drop trident", "drop eggs", "drop emerald", "drop pyramid",
    "drop platinum", "drop vase", "drop pillow", "drop rug", "drop spices",
    "drop chain", "drop chest", "drop pearl", "drop magazine", "drop bear"
]

LOW_PRIORITY_ACTIONS = {"look", "inventory", "score", "drop lamp", "off", "extinguish lamp"}
HIGH_PRIORITY_VERBS = (
    "get ", "open ", "unlock ", "attack ", "throw ", "feed ",
    "wave ", "pour ", "fill ", "free ", "catch ", "drop "
)

q_table = defaultdict(float)
visit_counts = defaultdict(int)
state_visit_counts = defaultdict(int)

state_checkpoint_buffer = []
state_checkpoint_keys = set()
checkpoint_visit_counts = defaultdict(int)
visited_state_keys = set()
action_cache = {}
valid_actions_cache = {}


def get_epsilon(session_episode):
    if session_episode >= EPS_DECAY_EPISODES:
        return EPS_END
    return EPS_START - (EPS_START - EPS_END) * (session_episode / EPS_DECAY_EPISODES)


def extract_obs_text(obs):
    if isinstance(obs, tuple):
        obs = obs[0]
    if not isinstance(obs, str):
        return str(obs)
    return obs


def get_current_score(env, step_score, fallback_score):
    """Reads score strictly within Colossal Cave's real [0, 350] range."""
    if hasattr(env, "get_score"):
        try:
            ram_score = env.get_score()
            if isinstance(ram_score, (int, float)) and 0 <= ram_score <= MAX_POSSIBLE_SCORE:
                return int(ram_score)
        except Exception:
            pass

    if isinstance(step_score, (int, float)) and 0 <= step_score <= MAX_POSSIBLE_SCORE:
        return int(step_score)

    return fallback_score


def get_inventory_signature(env):
    if not hasattr(env, "get_inventory"):
        return ""
    try:
        inv = env.get_inventory()
        if not inv:
            return "empty"
        names = sorted(str(item.name).lower() for item in inv if hasattr(item, "name"))
        return ",".join(names)[:80]
    except Exception:
        return ""


def get_state_key(env, obs_text):
    lines = [line.strip() for line in obs_text.strip().splitlines() if line.strip()]
    header = lines[0] if lines else obs_text.strip()
    inv_sig = get_inventory_signature(env)
    return f"{header[:60]}|{inv_sig}"


def get_room_key(obs_text):
    lines = [line.strip() for line in obs_text.strip().splitlines() if line.strip()]
    return (lines[0] if lines else obs_text.strip())[:50]


def get_actions_for_state(env, state_key):
    if state_key in action_cache:
        return action_cache[state_key], valid_actions_cache[state_key]

    valid = []
    if hasattr(env, "get_valid_actions"):
        try:
            valid = env.get_valid_actions() or []
        except Exception:
            valid = []

    # Filter out transcript commands and known advent.z5 infinite score-farm loops
    valid = [
        a for a in valid
        if a not in BLOCKED_ACTIONS
        and not (a.startswith("give ") and "dwarf" in a)
        and "push rug" not in a
    ]

    valid_set = set(valid)
    actions = list(dict.fromkeys(list(valid) + FALLBACK_ACTIONS))
    action_cache[state_key] = actions
    valid_actions_cache[state_key] = valid_set
    return actions, valid_set


def action_prior(action, is_valid_jericho=False):
    if action in LOW_PRIORITY_ACTIONS:
        return 0.25
    if is_valid_jericho:
        return 1.5
    if action.startswith(HIGH_PRIORITY_VERBS):
        return 1.2
    return 1.0


def select_puct_action(state_key, legal_actions, valid_set):
    n_s = state_visit_counts[state_key] + 1
    sqrt_n_s = math.sqrt(n_s)

    best_action = legal_actions[0]
    best_score = float("-inf")

    for action in legal_actions:
        q_val = q_table[(state_key, action)]
        n_sa = visit_counts[(state_key, action)]
        prior = action_prior(action, is_valid_jericho=(action in valid_set))
        u_val = C_PUCT * prior * (sqrt_n_s / (1.0 + n_sa))
        puct_score = q_val + u_val
        if puct_score > best_score:
            best_score = puct_score
            best_action = action

    return best_action


def _state_to_bytes_key(state_obj):
    if isinstance(state_obj, tuple):
        return str(state_obj).encode("utf-8", errors="ignore")
    if hasattr(state_obj, "tobytes"):
        return state_obj.tobytes()
    return str(state_obj).encode("utf-8", errors="ignore")


def select_frontier_checkpoint():
    if not state_checkpoint_buffer:
        return None

    weights = []
    for entry in state_checkpoint_buffer:
        score = entry[2] if len(entry) >= 3 else 0
        s_key = entry[3] if len(entry) >= 4 else get_room_key(entry[1])
        visits = checkpoint_visit_counts[s_key]
        score_weight = max(1.0, (score / 25.0) ** 2)
        novelty_weight = 1.0 / (1.0 + visits)
        weights.append(score_weight * novelty_weight)

    chosen = random.choices(state_checkpoint_buffer, weights=weights, k=1)[0]
    s_key = chosen[3] if len(chosen) >= 4 else get_room_key(chosen[1])
    checkpoint_visit_counts[s_key] += 1
    return chosen


def record_checkpoint(env, obs_text, score, state_key, force=False):
    if not hasattr(env, "get_state"):
        return
    try:
        current_state = env.get_state()
    except Exception:
        return

    state_bytes_key = _state_to_bytes_key(current_state)
    if state_bytes_key in state_checkpoint_keys:
        return

    existing_state_keys = {
        (e[3] if len(e) >= 4 else get_room_key(e[1])) for e in state_checkpoint_buffer
    }
    if not force and state_key in existing_state_keys:
        return

    state_checkpoint_buffer.append((current_state, obs_text, score, state_key))
    state_checkpoint_keys.add(state_bytes_key)

    if len(state_checkpoint_buffer) > MAX_FRONTIER_CHECKPOINTS:
        state_checkpoint_buffer.sort(key=lambda e: e[2], reverse=True)
        tail = state_checkpoint_buffer[ELITE_CHECKPOINTS:]
        evict_offset = max(
            range(len(tail)),
            key=lambda i: checkpoint_visit_counts[
                tail[i][3] if len(tail[i]) >= 4 else get_room_key(tail[i][1])
            ],
        )
        evicted = state_checkpoint_buffer.pop(ELITE_CHECKPOINTS + evict_offset)
        state_checkpoint_keys.discard(_state_to_bytes_key(evicted[0]))


def save_training_state(filepath, episode, visited_rooms, global_best_score):
    payload = {
        "episode": episode,
        "q_table": dict(q_table),
        "visit_counts": dict(visit_counts),
        "state_visit_counts": dict(state_visit_counts),
        "state_checkpoint_buffer": state_checkpoint_buffer,
        "visited_rooms": visited_rooms,
        "global_best_score": global_best_score,
    }
    tmp_path = filepath + ".tmp"
    with gzip.open(tmp_path, "wb", compresslevel=3) as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, filepath)


def load_training_state(filepath):
    global q_table, visit_counts, state_visit_counts
    global state_checkpoint_buffer, state_checkpoint_keys, visited_state_keys

    if not os.path.exists(filepath):
        return 0, set(), 0

    with gzip.open(filepath, "rb") as f:
        payload = pickle.load(f)

    q_table = defaultdict(float, payload.get("q_table", {}))
    visit_counts = defaultdict(int, payload.get("visit_counts", {}))
    state_visit_counts = defaultdict(int, payload.get("state_visit_counts", {}))
    visited_state_keys = {k[0] for k in q_table.keys()}
    state_checkpoint_buffer = payload.get("state_checkpoint_buffer", [])
    state_checkpoint_keys = {
        _state_to_bytes_key(entry[0]) for entry in state_checkpoint_buffer
    }
    last_episode = payload.get("episode", 0)
    visited_rooms = payload.get("visited_rooms", set())
    global_best_score = min(MAX_POSSIBLE_SCORE, payload.get("global_best_score", 0))

    return last_episode, visited_rooms, global_best_score


def save_walkthrough(score, episode, action_history):
    with open(WALKTHROUGH_FILE, "w", encoding="utf-8") as f:
        f.write(f"# Best Clean Score: {score} (Episode {episode})\n")
        for act in action_history:
            f.write(f"{act}\n")


def train_agent():
    env = FrotzEnv(ROM_PATH, seed=-1)

    last_episode, visited_rooms, global_best_score = load_training_state(CHECKPOINT_FILE)
    start_episode = last_episode + 1
    end_episode = last_episode + ADDITIONAL_EPISODES

    if last_episode > 0:
        print(
            f"Resumed from {CHECKPOINT_FILE} at episode {start_episode} | "
            f"Q-entries: {len(q_table)} | Mapped Rooms: {len(visited_rooms)} | "
            f"Checkpoints: {len(state_checkpoint_buffer)} | Best Score: {global_best_score}",
            flush=True,
        )
    else:
        print(
            f"No checkpoint found. Starting fresh for {ADDITIONAL_EPISODES:,} episodes.",
            flush=True,
        )

    episode = start_episode
    try:
        for episode in range(start_episode, end_episode + 1):
            obs_text = extract_obs_text(env.reset())
            episode_score = get_current_score(env, 0, 0)
            if episode_score > global_best_score:
                global_best_score = episode_score

            action_history = []
            episode_trajectory = []
            episode_scored_actions = set()
            restored_from_snapshot = False

            if state_checkpoint_buffer and random.random() < 0.55:
                chosen = select_frontier_checkpoint()
                if chosen is not None:
                    saved_state, saved_obs, saved_score = chosen[0], chosen[1], chosen[2]
                    if 0 <= saved_score <= MAX_POSSIBLE_SCORE:
                        try:
                            env.set_state(saved_state)
                            obs_text = saved_obs
                            episode_score = get_current_score(env, saved_score, saved_score)
                            restored_from_snapshot = True
                        except Exception:
                            pass

            epsilon = get_epsilon(episode - start_episode)
            recent_actions = deque(maxlen=4)
            episode_seen_states = set()
            steps_without_novelty = 0
            step = 0

            for step in range(MAX_STEPS):
                state_key = get_state_key(env, obs_text)
                legal_actions, valid_set = get_actions_for_state(env, state_key)

                if random.random() < epsilon:
                    action = random.choice(legal_actions)
                else:
                    action = select_puct_action(state_key, legal_actions, valid_set)

                recent_actions.append(action)
                is_looping = (
                    len(recent_actions) == 4
                    and recent_actions[0] == recent_actions[2]
                    and recent_actions[1] == recent_actions[3]
                )
                if is_looping:
                    action = random.choice(legal_actions)

                state_visit_counts[state_key] += 1
                visit_counts[(state_key, action)] += 1

                action_history.append(action)
                next_obs, step_score, done, _ = env.step(action)
                next_obs_text = extract_obs_text(next_obs)
                new_score = get_current_score(env, step_score, episode_score)

                next_state_key = get_state_key(env, next_obs_text)
                room_key = get_room_key(next_obs_text)

                intrinsic_reward = 0.0
                is_new_room = room_key not in visited_rooms
                is_new_state = next_state_key not in visited_state_keys

                if is_new_room:
                    visited_rooms.add(room_key)
                    intrinsic_reward = 0.5
                    steps_without_novelty = 0
                elif is_new_state:
                    visited_state_keys.add(next_state_key)
                    intrinsic_reward = 0.2
                    steps_without_novelty = 0
                elif next_state_key not in episode_seen_states:
                    episode_seen_states.add(next_state_key)
                    steps_without_novelty = 0
                else:
                    steps_without_novelty += 1

                score_delta = new_score - episode_score
                if score_delta != 0:
                    steps_without_novelty = 0

                if score_delta > 0 and (state_key, action) not in episode_scored_actions:
                    episode_scored_actions.add((state_key, action))
                    score_reward = score_delta * 25.0
                elif score_delta < 0:
                    score_reward = score_delta * 25.0
                else:
                    # Blocks infinite farming of the same (state, action) in one episode
                    score_reward = 0.0

                death_penalty = (
                    -25.0
                    if (done and step < MAX_STEPS - 1 and new_score < MAX_POSSIBLE_SCORE)
                    else 0.0
                )
                reward = score_reward + intrinsic_reward + death_penalty

                next_legal, _ = get_actions_for_state(env, next_state_key)
                max_next_q = (
                    max([q_table[(next_state_key, a)] for a in next_legal])
                    if (next_legal and not done)
                    else 0.0
                )
                current_q = q_table[(state_key, action)]
                q_table[(state_key, action)] = current_q + LEARNING_RATE * (
                    reward + GAMMA * max_next_q - current_q
                )

                episode_trajectory.append((state_key, action, reward))

                checkpoint_threshold = max(36, global_best_score - 15)
                # Only update the real Best Score & walkthrough on clean runs from env.reset()
                if not restored_from_snapshot and new_score > global_best_score:
                    global_best_score = new_score
                    record_checkpoint(env, next_obs_text, new_score, next_state_key, force=True)
                    save_training_state(
                        CHECKPOINT_FILE, episode, visited_rooms, global_best_score
                    )
                    save_walkthrough(global_best_score, episode, action_history)
                    print(
                        f"*** NEW CLEAN BEST SCORE: {global_best_score} at Episode {episode} "
                        f"(Checkpoint saved) ***",
                        flush=True,
                    )
                elif is_new_room and new_score >= checkpoint_threshold:
                    record_checkpoint(env, next_obs_text, new_score, next_state_key, force=False)

                episode_score = new_score
                obs_text = next_obs_text

                if done or steps_without_novelty >= 200:
                    break

            G = 0.0
            for s_k, a_k, r_k in reversed(episode_trajectory):
                G = r_k + GAMMA * G
                q_table[(s_k, a_k)] += BACKWARD_LR * (G - q_table[(s_k, a_k)])

            if episode % 50 == 0:
                print(
                    f"[EPISODE {episode}] | Mapped Rooms: {len(visited_rooms)} | "
                    f"Checkpoints: {len(state_checkpoint_buffer)} | Q-States: {len(q_table)} | "
                    f"Score: {episode_score} | Best: {global_best_score} | "
                    f"Eps: {epsilon:.3f} | Steps: {step + 1}",
                    flush=True,
                )

            if episode % SAVE_EVERY_EPISODES == 0:
                save_training_state(
                    CHECKPOINT_FILE, episode, visited_rooms, global_best_score
                )

    except KeyboardInterrupt:
        print("\nInterrupted by user! Saving checkpoint before exit...", flush=True)
        save_training_state(CHECKPOINT_FILE, episode, visited_rooms, global_best_score)
        print(f"Saved cleanly at episode {episode} to {CHECKPOINT_FILE}.", flush=True)


if __name__ == "__main__":
    train_agent()