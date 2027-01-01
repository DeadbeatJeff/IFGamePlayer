# Deep-Q Learning Agent for Colossal Cave Adventure

A Deep Q-Network that learns to play **Colossal Cave Adventure** (`advent.z5`) through [Jericho](https://github.com/microsoft/jericho).

## How it works

* **Environment:** Jericho supplies the score, inventory, legal actions and save states.
* **Q-network:** scores each (state, action) pair from hashed words, so no language model download is needed and the action list can differ from room to room. Double DQN with a replay buffer that oversamples score changes.
* **Exploration:** 3 of every 4 episodes restart from a remembered place (Go-Explore style) and move randomly. The fourth starts at the road and follows the network. A small bonus rewards new situations.

The game's random seed is fixed, so results are a route through *that* seed, not general Adventure skill.

## Setup (Ubuntu 26.04)

```bash
sudo apt install -y build-essential libffi-dev python3-dev python3-venv
python3 -m venv dqn_env
source dqn_env/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Usage

```bash
python main.py --game-path advent.z5 --smoke-test   # check the setup
python main.py --game-path advent.z5 --minutes 60   # train (Ctrl-C stops and saves)
python main.py --game-path advent.z5 --resume       # carry on where it left off
python main.py --game-path advent.z5 --replay runs/best.txt
```

| Option | Meaning | Default |
| :--- | :--- | :--- |
| `--episodes` | Training episodes | 20000 |
| `--max-steps` | Moves per episode | 50 |
| `--minutes` | Time limit for training (0 = none) | 0 |
| `--seed` | Game and training seed (use the same one for `--replay`) | 5 |
| `--out` | Folder for `model.pt` and `best.txt` | `runs` |

`best.txt` is written only once the score rises above the starting 36. A checkpoint is saved every 25 episodes (`--save-every`) and on Ctrl-C. Only resume from checkpoints you made yourself.

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
