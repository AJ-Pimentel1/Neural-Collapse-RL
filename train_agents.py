"""Training-as-MDP environment, PPO agents, policy extraction, and the search comparison.

Fixed across all runs: architecture, optimizer family (SGD with momentum),
cross-entropy loss, balanced data with uniform sampling, total epoch budget.
Controlled by the agents: learning rate + schedule shape, momentum, batch
size, weight decay. SGD training itself lives in sgd_trainer.py; the frozen
baseline curves come from train_baseline.py.

Usage:
    python train_agents.py pool                       # random-action reference pool + fit standardizer
    python train_agents.py fit-standardizer           # refit from existing pool/baseline CSVs
    python train_agents.py train --mode expression    # PPO training (resumes if interrupted)
    python train_agents.py evaluate --mode expression  # deterministic rollouts on the evaluation seeds

Episodes run in parallel worker processes (one TensorFlow thread each); the
PPO update runs in the main process.
"""

import argparse
import csv
import glob
import json
import math
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import tensorflow as tf

from eval import NCStandardizer, evaluate_checkpoint
from model_create import MLPConfig, build_model
from sgd_trainer import HyperparamAction, SGDTrainer, read_csv, run_fixed_schedule
from toy_dataset_gen import NUM_CLASSES, X, y

RESULTS_DIR = "results"
BASELINE_DIR = os.path.join(RESULTS_DIR, "baseline")
POOL_DIR = os.path.join(RESULTS_DIR, "reference_pool")
STANDARDIZER_PATH = os.path.join(RESULTS_DIR, "standardizer.json")
AGENTS_DIR = os.path.join(RESULTS_DIR, "agents")

SCHEDULES = ("constant", "cosine", "linear")
BATCH_SIZES = (32, 64, 128, 256, 512)
MODES = {"expression": +1, "suppression": -1}  # sign s in the reward

# Seed ranges (disjoint): baseline 0-9, LR sweep 100-102, evaluation 1000+,
# agent training episodes 10000+, reference pool 20000+.
EVAL_SEED, TRAIN_SEED, POOL_SEED = 1000, 10_000, 20_000


# ---------------------------------------------------------------------------
# Configuration and actions
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Experiment-wide settings."""
    total_epochs: int = 600           # T
    interval_epochs: int = 30         # K; H = T / K decision steps
    warmup_epochs: int = 40           # E_w: no accuracy-based termination before this epoch
    divergence_delta: float = 0.20    # terminate if acc < Acc^SGD - delta
    # Both reward terms are differences of clipped z-scores (each z in [-3, 3]). The
    # accuracy z is <= 0 because the pool median accuracy is 1.0, so the accuracy term
    # is >= 1/2 * (-3 - 0) = -1.5; the collapse term is >= 1/2 * (-3 - 3) = -3. The worst
    # per-step reward is therefore -4.5, and -4.5 * H = -90 is worse than any
    # non-terminated episode: ending early never pays.
    termination_penalty: float = -90.0
    lr_range: tuple = (1e-3, 1.0)           # log scale
    momentum_range: tuple = (0.0, 0.99)
    weight_decay_range: tuple = (1e-6, 1e-2)  # log scale
    baseline_action: dict = field(default_factory=lambda: dict(
        lr=0.03, schedule="constant", momentum=0.9, batch_size=128, weight_decay=5e-4))
    # PPO
    gamma: float = 1.0                # undiscounted, finite horizon
    gae_lambda: float = 0.95
    clip: float = 0.2
    ppo_epochs: int = 10
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    entropy_coef: float = 0.01        # bonus on the categorical heads (schedule, batch size) only
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    # Std ~0.37 in pre-squash units, and no entropy bonus on the Gaussian heads, so the policy can
    # narrow its noise: at std 0.6 with a bonus, a lethal (diverging) lr/momentum draw somewhere in
    # 20 decisions was likely, and the agent survived only by lowering its lr below SGD's.
    init_log_std: float = -1.0
    hidden: int = 64

    @property
    def horizon(self) -> int:
        return self.total_epochs // self.interval_epochs


def _to_unit(value, lo, hi, log=False):
    """Map value in [lo, hi] to [-1, 1] (in log10 space if log)."""
    if log:
        value, lo, hi = math.log10(value), math.log10(lo), math.log10(hi)
    return 2 * (value - lo) / (hi - lo) - 1


def _from_unit(u, lo, hi, log=False):
    """Inverse of _to_unit."""
    if log:
        return 10 ** (math.log10(lo) + (u + 1) / 2 * (math.log10(hi) - math.log10(lo)))
    return lo + (u + 1) / 2 * (hi - lo)


def decode_action(raw_action, config: TrainConfig) -> HyperparamAction:
    """Map the policy's raw output (cont[3], schedule index, batch index) to a HyperparamAction.

    The three continuous parts are squashed with tanh into [-1, 1] and mapped
    into their ranges (log scale for lr and weight decay).
    """
    cont, sched, batch = raw_action
    u = np.tanh(np.asarray(cont, dtype=float))
    return HyperparamAction(
        lr=_from_unit(u[0], *config.lr_range, log=True),
        schedule=SCHEDULES[int(sched)],
        momentum=_from_unit(u[1], *config.momentum_range),
        batch_size=BATCH_SIZES[int(batch)],
        weight_decay=_from_unit(u[2], *config.weight_decay_range, log=True),
    )


def encode_action(action: HyperparamAction, config: TrainConfig) -> np.ndarray:
    """Action features for the state: lr, momentum, weight decay, batch index in [-1, 1]; schedule one-hot."""
    one_hot = [float(action.schedule == s) for s in SCHEDULES]
    return np.array([
        _to_unit(action.lr, *config.lr_range, log=True),
        _to_unit(action.momentum, *config.momentum_range),
        _to_unit(action.weight_decay, *config.weight_decay_range, log=True),
        _to_unit(BATCH_SIZES.index(action.batch_size), 0, len(BATCH_SIZES) - 1),
        *one_hot,
    ], dtype=np.float32)


def sample_random_action(config: TrainConfig, rng: np.random.Generator) -> HyperparamAction:
    """Sample a uniformly random action (log-uniform lr and weight decay) for the reference pool."""
    return HyperparamAction(
        lr=_from_unit(rng.uniform(-1, 1), *config.lr_range, log=True),
        schedule=SCHEDULES[rng.integers(len(SCHEDULES))],
        momentum=_from_unit(rng.uniform(-1, 1), *config.momentum_range),
        batch_size=BATCH_SIZES[rng.integers(len(BATCH_SIZES))],
        weight_decay=_from_unit(rng.uniform(-1, 1), *config.weight_decay_range, log=True),
    )


# ---------------------------------------------------------------------------
# Worker processes
# ---------------------------------------------------------------------------

def _limit_threads():
    """One TensorFlow thread per worker so parallel episodes don't oversubscribe the CPU."""
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def _pool(n_workers, initializer=None, initargs=()):
    return mp.get_context("spawn").Pool(n_workers, initializer=initializer, initargs=initargs)


# ---------------------------------------------------------------------------
# Reference pool and standardizer
# ---------------------------------------------------------------------------

def _pool_run(args):
    seed, config_dict = args
    config = TrainConfig(**config_dict)
    rng = np.random.default_rng(seed)
    actions = [sample_random_action(config, rng) for _ in range(config.horizon)]
    path = os.path.join(POOL_DIR, f"seed{seed}.csv")
    start = time.time()
    rows = run_fixed_schedule(lambda epoch: actions[(epoch - 1) // config.interval_epochs], seed,
                              config.total_epochs, path, interval_epochs=config.interval_epochs,
                              show_progress=False)
    status = "complete" if len(rows) == config.total_epochs + 1 else f"diverged at epoch {len(rows) - 1}"
    return f"pool seed {seed}: {status} ({time.time() - start:.0f}s)"


def collect_reference_pool(config: TrainConfig, n_runs: int, n_workers: int):
    """Run n_runs episodes with a uniformly random action every K epochs, in parallel.

    Finished runs (one CSV per seed in results/reference_pool/) are skipped, so
    an interrupted command can be rerun.
    """
    os.makedirs(POOL_DIR, exist_ok=True)
    todo = []
    for seed in range(POOL_SEED, POOL_SEED + n_runs):
        path = os.path.join(POOL_DIR, f"seed{seed}.csv")
        if os.path.exists(path):
            rows = read_csv(path)
            if len(rows) == config.total_epochs + 1 or not math.isfinite(rows[-1]["loss"]):
                print(f"skip {path} (complete)")
                continue
        todo.append((seed, asdict(config)))
    with _pool(n_workers, _limit_threads) as pool:
        for i, msg in enumerate(pool.imap_unordered(_pool_run, todo), 1):
            print(f"[{i}/{len(todo)}] {msg}", flush=True)


def fit_standardizer(config: TrainConfig) -> NCStandardizer:
    """Fit on every checkpoint (epochs 0..T) of the reference pool and the baseline seeds."""
    records = []
    for path in glob.glob(os.path.join(POOL_DIR, "seed*.csv")) + glob.glob(os.path.join(BASELINE_DIR, "seed*.csv")):
        records += [r for r in read_csv(path) if r["epoch"] <= config.total_epochs]
    std = NCStandardizer().fit(records)
    std.save(STANDARDIZER_PATH)
    print(f"fit standardizer on {len(records)} checkpoints -> {STANDARDIZER_PATH}")
    for k in std.METRICS + (std.ACC,):
        print(f"  {k}: median {std.center[k]:.4g}, scale {std.scale[k]:.4g}")
    return std


def load_baseline_curves(standardizer: NCStandardizer):
    """Seed-averaged baseline curves indexed by epoch.

    Returns (Acc^SGD_e, Acc~^SGD_e, D^SGD_e): raw accuracy (used for the
    termination rule), standardized accuracy, and D, each averaged over seeds.
    """
    runs = [read_csv(p) for p in sorted(glob.glob(os.path.join(BASELINE_DIR, "seed*.csv")))]
    n = min(len(r) for r in runs)
    acc = np.array([[r[e]["acc"] for e in range(n)] for r in runs])
    z_acc = np.vectorize(standardizer.standardize_acc)(acc).mean(0)
    d = np.array([[standardizer.composite_distance(r[e]) for e in range(n)] for r in runs]).mean(0)
    return acc.mean(0), z_acc, d


# ---------------------------------------------------------------------------
# Training as an MDP
# ---------------------------------------------------------------------------

STATE_DIM = 1 + 4 + 2 + 7 + 1  # acc, standardized NC1-4, norms, previous action, t/H


class NCTrainingEnv:
    """Gym-style environment where one episode is one training run of T epochs.

    Each step applies one action for K epochs, then evaluates the network on
    the training set and returns (state, reward, done, info).
    """

    def __init__(self, config: TrainConfig, mode: str, standardizer: NCStandardizer, baseline_curves):
        self.config, self.sign, self.std = config, MODES[mode], standardizer
        self.acc_sgd, self.z_acc_sgd, self.d_sgd = baseline_curves
        self.baseline_action = HyperparamAction(**config.baseline_action)

    def reset(self, seed: int) -> np.ndarray:
        """Start a new episode from freshly initialized weights."""
        self.seed, self.t, self.epoch = seed, 0, 0
        self.model = build_model(MLPConfig(), seed)
        self.trainer = SGDTrainer(self.model)
        self.prev_action = self.baseline_action  # placeholder a_{-1}
        self.metrics = evaluate_checkpoint(self.model, X, y, NUM_CLASSES)
        return self._build_state()

    def step(self, raw_action):
        """Decode the action, train K epochs, evaluate, compute reward, and check termination."""
        cfg = self.config
        action = decode_action(raw_action, cfg)
        diverged = False
        for i in range(cfg.interval_epochs):
            self.epoch += 1
            self.trainer.train_epoch(action, shuffle_seed=self.seed * 100_003 + self.epoch,
                                     interval_epoch=i, interval_epochs=cfg.interval_epochs)
            if not self.trainer.params_finite():
                diverged = True
                self.epoch = (self.t + 1) * cfg.interval_epochs  # skip the rest of the interval
                break
        self.t += 1
        self.prev_action = action
        self.metrics = evaluate_checkpoint(self.model, X, y, NUM_CLASSES)
        m = self.metrics
        d = self.std.composite_distance(m)
        e = self.epoch
        acc_sgd, z_acc_sgd, d_sgd = float(self.acc_sgd[e]), float(self.z_acc_sgd[e]), float(self.d_sgd[e])
        diverged = diverged or not (math.isfinite(m["loss"]) and math.isfinite(d))
        behind = self.epoch >= cfg.warmup_epochs and m["acc"] < acc_sgd - cfg.divergence_delta
        terminated = diverged or behind
        z_acc = self.std.standardize_acc(m["acc"])
        if terminated:
            reward = cfg.termination_penalty
        else:
            # Both terms in robust-s.d. units of the reference pool.
            reward = 0.5 * (z_acc - z_acc_sgd) + 0.5 * self.sign * (d_sgd - d)
        done = terminated or self.t >= cfg.horizon
        info = {"seed": self.seed, "t": self.t, "epoch": self.epoch, **asdict(action), **m,
                **{f"z_{k}": v for k, v in self.std.transform(m).items()}, "z_acc": z_acc,
                "D": d, "D_sgd": d_sgd, "acc_sgd": acc_sgd, "z_acc_sgd": z_acc_sgd, "reward": reward,
                "terminated": int(terminated), "diverged": int(diverged)}
        return self._build_state(), reward, done, info

    def _build_state(self) -> np.ndarray:
        """s_t = (Acc_t, standardized NC1-NC4, ||h_t||/10, ||W_t||/10, a_{t-1}, t/H); non-finite -> 0."""
        m = self.metrics
        z = self.std.transform(m)
        s = np.array([m["acc"], z["nc1"], z["nc2"], z["nc3"], z["nc4"],
                      m["feature_norm"] / 10, m["weight_norm"] / 10,
                      *encode_action(self.prev_action, self.config), self.t / self.config.horizon],
                     dtype=np.float32)
        return np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# RL agent
# ---------------------------------------------------------------------------

class ActorCritic(tf.keras.Model):
    """Separate actor and critic MLPs for a mixed action space.

    Actor: Gaussian heads (state-dependent mean, learned state-independent
    log-std) for the pre-squash lr, momentum, and weight decay, and
    categorical heads for schedule shape and batch size. Critic: scalar value.
    """

    def __init__(self, config: TrainConfig):
        super().__init__()
        small = tf.keras.initializers.Orthogonal(0.01)
        def body():
            return tf.keras.Sequential([tf.keras.layers.Dense(config.hidden, activation="tanh"),
                                        tf.keras.layers.Dense(config.hidden, activation="tanh")])
        self.actor_body, self.critic_body = body(), body()
        self.mean_head = tf.keras.layers.Dense(3, kernel_initializer=small)
        self.schedule_head = tf.keras.layers.Dense(len(SCHEDULES), kernel_initializer=small)
        self.batch_head = tf.keras.layers.Dense(len(BATCH_SIZES), kernel_initializer=small)
        self.value_head = tf.keras.layers.Dense(1)
        self.log_std = self.add_weight(shape=(3,), initializer=tf.keras.initializers.Constant(config.init_log_std),
                                       trainable=True, name="log_std")

    def call(self, state):
        h = self.actor_body(state)
        value = tf.squeeze(self.value_head(self.critic_body(state)), -1)
        return self.mean_head(h), self.log_std, self.schedule_head(h), self.batch_head(h), value


def build_policy(config: TrainConfig) -> ActorCritic:
    """Build the policy and start its Gaussian means at the SGD baseline's lr, momentum, and weight decay."""
    policy = ActorCritic(config)
    policy(tf.zeros((1, STATE_DIM)))
    b = HyperparamAction(**config.baseline_action)
    unit = [_to_unit(b.lr, *config.lr_range, log=True), _to_unit(b.momentum, *config.momentum_range),
            _to_unit(b.weight_decay, *config.weight_decay_range, log=True)]
    policy.mean_head.bias.assign(np.arctanh(np.clip(unit, -0.999, 0.999)).astype(np.float32))
    return policy


def sample_action(policy, state, rng, deterministic=False):
    """Sample (or take the mode of) an action; returns (cont[3], schedule index, batch index)."""
    mean, log_std, sched_logits, batch_logits, _ = policy(state[None])
    mean, std = np.asarray(mean)[0], np.exp(np.asarray(log_std))
    sl, bl = np.asarray(sched_logits)[0], np.asarray(batch_logits)[0]
    if deterministic:
        return mean, int(np.argmax(sl)), int(np.argmax(bl))
    softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    return (mean + std * rng.standard_normal(3), int(rng.choice(len(sl), p=softmax(sl))),
            int(rng.choice(len(bl), p=softmax(bl))))


HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)  # Python float, so it casts to float32


def log_prob_entropy_value(policy, states, cont, sched, batch):
    """Log-probabilities and categorical entropies of stored actions under the current policy, plus state values."""
    mean, log_std, sl, bl, value = policy(states)
    std = tf.exp(log_std)
    lp_cont = tf.reduce_sum(-0.5 * tf.square((cont - mean) / std) - log_std - HALF_LOG_2PI, -1)
    log_ps, log_pb = tf.nn.log_softmax(sl), tf.nn.log_softmax(bl)
    lp = (lp_cont + tf.reduce_sum(log_ps * tf.one_hot(sched, len(SCHEDULES)), -1)
          + tf.reduce_sum(log_pb * tf.one_hot(batch, len(BATCH_SIZES)), -1))
    # Entropy of the categorical heads only; the Gaussian heads get no entropy bonus.
    ent = -tf.reduce_sum(tf.exp(log_ps) * log_ps, -1) - tf.reduce_sum(tf.exp(log_pb) * log_pb, -1)
    return lp, ent, value


class RolloutBuffer:
    """Stores the transitions of a batch of episodes for one PPO update."""

    def __init__(self):
        self.states, self.cont, self.sched, self.batch = [], [], [], []
        self.episodes = []  # (start index, rewards) per episode

    def add_episode(self, states, actions, rewards):
        self.episodes.append((len(self.states), np.asarray(rewards, dtype=np.float32)))
        self.states += list(states)
        for c, s, b in actions:
            self.cont.append(c)
            self.sched.append(s)
            self.batch.append(b)

    def tensors(self):
        return (tf.constant(np.array(self.states), tf.float32), tf.constant(np.array(self.cont), tf.float32),
                tf.constant(self.sched, tf.int32), tf.constant(self.batch, tf.int32))

    def compute_returns_and_advantages(self, values: np.ndarray, gamma: float, gae_lambda: float):
        """GAE per episode; every episode ends in a true terminal state (finite horizon or termination)."""
        adv = np.zeros(len(self.states), dtype=np.float32)
        for start, rewards in self.episodes:
            v = values[start:start + len(rewards)]
            gae = 0.0
            for i in reversed(range(len(rewards))):
                next_v = v[i + 1] if i + 1 < len(rewards) else 0.0
                delta = rewards[i] + gamma * next_v - v[i]
                gae = delta + gamma * gae_lambda * gae
                adv[start + i] = gae
        return adv, adv + values


class PPOAgent:
    """Clipped-objective PPO learner wrapping an ActorCritic."""

    def __init__(self, config: TrainConfig):
        self.config = config
        self.policy = build_policy(config)
        self.optimizer = tf.keras.optimizers.Adam(config.learning_rate)
        self.rng = np.random.default_rng(0)

    def update(self, buffer: RolloutBuffer) -> dict:
        cfg = self.config
        states, cont, sched, batch = buffer.tensors()
        old_lp, _, values = log_prob_entropy_value(self.policy, states, cont, sched, batch)
        adv, returns = buffer.compute_returns_and_advantages(values.numpy(), cfg.gamma, cfg.gae_lambda)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        n, stats = len(adv), []
        for _ in range(cfg.ppo_epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, cfg.minibatch_size):
                idx = perm[i:i + cfg.minibatch_size]
                g = lambda x: tf.gather(x, idx)
                with tf.GradientTape() as tape:
                    lp, ent, v = log_prob_entropy_value(self.policy, g(states), g(cont), g(sched), g(batch))
                    ratio = tf.exp(lp - g(old_lp))
                    a = tf.constant(adv_n[idx])
                    pg_loss = -tf.reduce_mean(tf.minimum(ratio * a, tf.clip_by_value(ratio, 1 - cfg.clip, 1 + cfg.clip) * a))
                    v_loss = tf.reduce_mean(tf.square(v - tf.constant(returns[idx])))
                    loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * tf.reduce_mean(ent)
                variables = self.policy.trainable_variables
                grads = tape.gradient(loss, variables)
                # Clip actor and critic separately: with the -90 termination penalty the value loss
                # is large early on, and one shared norm would shrink the policy gradient to ~0.
                critic_ids = {id(v) for v in self.policy.critic_body.trainable_variables
                              + self.policy.value_head.trainable_variables}
                is_critic = [id(v) in critic_ids for v in variables]
                actor_g, _ = tf.clip_by_global_norm([g for g, c in zip(grads, is_critic) if not c], cfg.max_grad_norm)
                critic_g, _ = tf.clip_by_global_norm([g for g, c in zip(grads, is_critic) if c], cfg.max_grad_norm)
                actor_it, critic_it = iter(actor_g), iter(critic_g)
                grads = [next(critic_it) if c else next(actor_it) for c in is_critic]
                self.optimizer.apply_gradients(zip(grads, variables))
                stats.append([float(pg_loss), float(v_loss), float(tf.reduce_mean(ent)),
                              float(tf.reduce_mean(g(old_lp) - lp)),
                              float(tf.reduce_mean(tf.cast(tf.abs(ratio - 1) > cfg.clip, tf.float32)))])
        pg, vl, ent, kl, clipfrac = np.mean(stats, axis=0)
        return {"pg_loss": pg, "v_loss": vl, "entropy": ent, "approx_kl": kl, "clipfrac": clipfrac}

    def save(self, path: str) -> None:
        self.policy.save_weights(path)

    def load(self, path: str) -> None:
        self.policy.load_weights(path)


# Per-worker globals for episode rollouts.
_ENV = _POLICY = None


def _init_episode_worker(config_dict, mode):
    global _ENV, _POLICY
    _limit_threads()
    config = TrainConfig(**config_dict)
    std = NCStandardizer.load(STANDARDIZER_PATH)
    _ENV = NCTrainingEnv(config, mode, std, load_baseline_curves(std))
    _POLICY = build_policy(config)


def _run_episode(args):
    """Roll out one episode with the given policy weights; returns states, actions, rewards, and step logs."""
    weights, seed, deterministic = args
    _POLICY.set_weights(weights)
    rng = np.random.default_rng(seed)
    state = _ENV.reset(seed)
    states, actions, rewards, infos = [], [], [], []
    done = False
    while not done:
        action = sample_action(_POLICY, state, rng, deterministic)
        states.append(state)
        actions.append(action)
        state, reward, done, info = _ENV.step(action)
        rewards.append(reward)
        infos.append(info)
    return states, actions, rewards, infos


class CSVLog:
    """Append-only CSV with a header written on first use."""

    def __init__(self, path):
        self.path = path

    def write(self, rows):
        if not rows:
            return
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                writer.writeheader()
            writer.writerows(rows)


def train_agent(mode: str, config: TrainConfig, iterations: int, n_envs: int):
    """PPO loop: each iteration rolls out n_envs episodes in parallel, then updates the policy.

    Writes to results/agents/<mode>/: episodes.csv (one row per decision step),
    training_log.csv (one row per iteration), policy.weights.h5 and state.json
    (checkpoint after every iteration; training resumes from it).
    """
    out = os.path.join(AGENTS_DIR, mode)
    os.makedirs(out, exist_ok=True)
    agent = PPOAgent(config)
    weights_path, state_path = os.path.join(out, "policy.weights.h5"), os.path.join(out, "state.json")
    start_iter, episodes_done = 0, 0
    if os.path.exists(state_path):
        with open(state_path) as f:
            saved = json.load(f)
        start_iter, episodes_done = saved["iteration"], saved["episodes"]
        agent.load(weights_path)
        print(f"resuming {mode} from iteration {start_iter} ({episodes_done} episodes)")
    episode_log, train_log = CSVLog(os.path.join(out, "episodes.csv")), CSVLog(os.path.join(out, "training_log.csv"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(asdict(config), f, indent=2)

    with _pool(n_envs, _init_episode_worker, (asdict(config), mode)) as pool:
        for it in range(start_iter, iterations):
            t0 = time.time()
            weights = agent.policy.get_weights()
            seeds = [TRAIN_SEED + episodes_done + i for i in range(n_envs)]
            results = pool.map(_run_episode, [(weights, s, False) for s in seeds])
            buffer, rows, summaries = RolloutBuffer(), [], []
            for ep, (states, actions, rewards, infos) in enumerate(results):
                buffer.add_episode(states, actions, rewards)
                rows += [{"iteration": it, "episode": episodes_done + ep, **info} for info in infos]
                last = infos[-1]
                summaries.append((sum(rewards), last["terminated"], len(rewards), last["acc"],
                                  last["D_sgd"] - last["D"], np.mean([i["lr"] for i in infos])))
            stats = agent.update(buffer)
            episodes_done += n_envs
            agent.save(weights_path)
            with open(state_path, "w") as f:
                json.dump({"iteration": it + 1, "episodes": episodes_done}, f)
            ret, term, length, acc, dgap, lr = map(np.array, zip(*summaries))
            row = {"iteration": it, "episodes": episodes_done, "return_mean": ret.mean(), "return_min": ret.min(),
                   "return_max": ret.max(), "terminated_frac": term.mean(), "length_mean": length.mean(),
                   "final_acc_mean": acc.mean(), "final_D_gap_mean": np.nanmean(dgap), "lr_mean": lr.mean(),
                   "policy_std": float(np.exp(np.asarray(agent.policy.log_std)).mean()), **stats,
                   "seconds": time.time() - t0}
            episode_log.write(rows)
            train_log.write([row])
            print(f"[{mode}] iter {it + 1}/{iterations} episodes {episodes_done} | return {ret.mean():+.2f} "
                  f"(min {ret.min():+.1f}) | terminated {term.mean():.0%} | final acc {acc.mean():.3f} "
                  f"| D_sgd-D {np.nanmean(dgap):+.2f} | kl {stats['approx_kl']:.4f} | {time.time() - t0:.0f}s",
                  flush=True)


def evaluate_agent(mode: str, config: TrainConfig, n_seeds: int, n_envs: int):
    """Roll out the trained policy deterministically on the evaluation seeds; writes eval_episodes.csv."""
    out = os.path.join(AGENTS_DIR, mode)
    agent = PPOAgent(config)
    agent.load(os.path.join(out, "policy.weights.h5"))
    seeds = [EVAL_SEED + i for i in range(n_seeds)]
    with _pool(n_envs, _init_episode_worker, (asdict(config), mode)) as pool:
        results = pool.map(_run_episode, [(agent.policy.get_weights(), s, True) for s in seeds])
    path = os.path.join(out, "eval_episodes.csv")
    if os.path.exists(path):
        os.remove(path)
    rows, returns = [], []
    for states, actions, rewards, infos in results:
        rows += infos
        returns.append(sum(rewards))
        last = infos[-1]
        print(f"seed {last['seed']}: return {sum(rewards):+.2f}, terminated {bool(last['terminated'])}, "
              f"final acc {last['acc']:.3f}, D {last['D']:+.2f} vs SGD {last['D_sgd']:+.2f}")
    CSVLog(path).write(rows)
    print(f"mean return {np.mean(returns):+.2f} +/- {np.std(returns):.2f} over {n_seeds} seeds -> {path}")


# ---------------------------------------------------------------------------
# Policy extraction (later)
# ---------------------------------------------------------------------------

def extract_schedule(env: NCTrainingEnv, agent: PPOAgent, seed: int) -> list[HyperparamAction]:
    """Roll out the trained policy deterministically for one episode and record the action at each interval."""


def ablate_schedule(schedule: list[HyperparamAction], keep: set[str], config: TrainConfig) -> list[HyperparamAction]:
    """Return a copy of schedule where only the hyperparameters in keep follow the
    extracted schedule and all others are reset to baseline values."""


def replay_and_compare(schedule: list[HyperparamAction], config: TrainConfig, seeds: list[int]) -> dict:
    """Replay a fixed schedule with plain SGD (no RL) over several seeds and
    summarize final accuracy and NC metrics versus the baseline."""


# ---------------------------------------------------------------------------
# Learned schedules versus hyperparameter search (later)
# ---------------------------------------------------------------------------

def run_constant_search(n_runs: int, mode: str, config: TrainConfig, seeds: list[int]) -> dict:
    """Random search over constant settings held for the whole run, given the same
    number of training runs the RL agent consumed. Select the setting with the
    highest mean return across seeds and record best-so-far vs. runs consumed."""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pool", help="random-action reference pool, then fit the standardizer")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--workers", type=int, default=8)
    sub.add_parser("fit-standardizer", help="refit the standardizer from existing CSVs")
    p = sub.add_parser("train", help="PPO training")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--envs", type=int, default=8, help="parallel episodes per PPO update")
    p = sub.add_parser("evaluate", help="deterministic rollouts on the evaluation seeds")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    config = TrainConfig()
    if args.command == "pool":
        collect_reference_pool(config, args.runs, args.workers)
        fit_standardizer(config)
    elif args.command == "fit-standardizer":
        fit_standardizer(config)
    elif args.command == "train":
        train_agent(args.mode, config, args.iterations, args.envs)
    elif args.command == "evaluate":
        evaluate_agent(args.mode, config, args.seeds, args.workers)


if __name__ == "__main__":
    main()
