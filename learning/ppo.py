"""CPU PPO for simultaneous 1v1 zero-sum self-play."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from space_env import SpaceEnv


@dataclass(frozen=True)
class Settings:
    seed: int = 17
    episodes: int = 16
    epochs: int = 4
    batch_size: int = 256
    learning_rate: float = 3e-4
    clip: float = 0.2

    def __post_init__(self):
        if min(self.episodes, self.epochs, self.batch_size) < 1 or self.seed < 0:
            raise ValueError("invalid rollout settings")
        if not 0 < self.learning_rate < float("inf") or not 0 < self.clip < 1:
            raise ValueError("invalid optimizer settings")


def network(outputs):
    return nn.Sequential(nn.Linear(22, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = network(2)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))

    def distribution(self, obs):
        return torch.distributions.Normal(self.mean(obs), self.log_std.clamp(-5, 1).exp())

    def sample(self, obs, generator):
        distribution = self.distribution(obs)
        noise = torch.randn(distribution.loc.shape, generator=generator)
        raw = distribution.loc + distribution.scale * noise
        return raw

    def score(self, obs, raw):
        # The tanh Jacobian is identical in both policies and cancels from the ratio.
        return self.distribution(obs).log_prob(raw).sum(dim=-1)


class SelfPlay(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor_a, self.actor_b = Actor(), Actor()
        self.value = nn.Sequential(network(1), nn.Tanh())

class Trainer:
    def __init__(self, config_path, settings=Settings()):
        self.config_path = Path(config_path)
        self.config_text = self.config_path.read_text()
        self.settings = settings
        self.env = SpaceEnv(config_path)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(settings.seed)
            self.model = SelfPlay()
        self.rng = torch.Generator().manual_seed(settings.seed)
        self.scenarios = np.random.default_rng(settings.seed)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=settings.learning_rate)
        self.iteration = 0

    @torch.no_grad()
    def collect(self, role=None, opponent_factory=None):
        transitions, returns, results = [], [], []
        for _ in range(self.settings.episodes):
            # Reserve 0..999999 for fixed validation and test suites.
            seed = int(self.scenarios.integers(1_000_000, 2**32))
            obs, _ = self.env.reset(seed=seed)
            opponent = opponent_factory(self.scenarios) if opponent_factory is not None else None
            trajectory = []
            done = False
            while not done:
                a, b = torch.from_numpy(obs["A"]), torch.from_numpy(obs["B"])
                actor_a = opponent if role == "B" else self.model.actor_a
                actor_b = opponent if role == "A" else self.model.actor_b
                raw_a, raw_b = actor_a.sample(a, self.rng), actor_b.sample(b, self.rng)
                trajectory.append((a, b, raw_a, raw_b))
                obs, reward, done, _, _ = self.env.step(raw_a.tanh().numpy(), raw_b.tanh().numpy())
            transitions.extend(trajectory)
            returns.extend([reward] * len(trajectory))
            results.append(reward)
        batch = tuple(torch.stack(column) for column in zip(*transitions))
        return batch, torch.tensor(returns, dtype=torch.float32), results

    def update(self, *, role=None, opponent_factory=None):
        if role not in (None, "A", "B") or (role is None) != (opponent_factory is None):
            raise ValueError("best response requires an actor role and an opponent sampler")
        (a, b, raw_a, raw_b), returns, results = self.collect(role, opponent_factory)
        with torch.no_grad():
            old_a = self.model.actor_a.score(a, raw_a)
            old_b = self.model.actor_b.score(b, raw_b)
            advantage = returns - self.model.value(a).squeeze(-1)
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
        for _ in range(self.settings.epochs):
            permutation = torch.randperm(len(returns), generator=self.rng)
            for idx in permutation.split(self.settings.batch_size):
                def clipped_loss(new, old, signed_advantage):
                    ratio = (new - old).exp()
                    clipped = ratio.clamp(1 - self.settings.clip, 1 + self.settings.clip)
                    return -torch.minimum(ratio * signed_advantage, clipped * signed_advantage).mean()

                loss_a = clipped_loss(self.model.actor_a.score(a[idx], raw_a[idx]), old_a[idx], advantage[idx])
                loss_b = clipped_loss(self.model.actor_b.score(b[idx], raw_b[idx]), old_b[idx], -advantage[idx])
                value = self.model.value(a[idx]).squeeze(-1)
                actor_loss = {"A": loss_a, "B": loss_b, None: loss_a + loss_b}[role]
                loss = actor_loss + 0.5 * (value - returns[idx]).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite PPO loss")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()

        self.iteration += 1
        return {"iteration": self.iteration, "steps": len(returns),
                "a_wins": results.count(1), "b_wins": results.count(-1), "draws": results.count(0)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temp_path = Path(temporary.name)
            try:
                torch.save({"schema": 1, "settings": asdict(self.settings), "iteration": self.iteration,
                            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                            "torch_rng": self.rng.get_state(), "scenarios": self.scenarios.bit_generator.state,
                            "config": self.config_text}, temporary)
                temporary.close()
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)

    @classmethod
    def restore(cls, path, config_path):
        checkpoint = load_checkpoint(path, config_path)
        trainer = cls(config_path, Settings(**checkpoint["settings"]))
        trainer.model.load_state_dict(checkpoint["model"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer"])
        trainer.rng.set_state(checkpoint["torch_rng"])
        trainer.scenarios.bit_generator.state = checkpoint["scenarios"]
        trainer.iteration = checkpoint["iteration"]
        return trainer


def load_checkpoint(path, config_path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != 1:
        raise ValueError("unsupported checkpoint version")
    if checkpoint["config"] != Path(config_path).read_text():
        raise ValueError("checkpoint configuration differs from current environment")
    return checkpoint
