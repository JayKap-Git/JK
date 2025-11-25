from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import torch


@dataclass
class GRPOConfig:
    learning_rate: float = 5e-6
    rollout_length: int = 2048
    clip_ratio: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    penalty_weight: float = 1.0
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0


@dataclass
class RolloutBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    actions: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    old_logprobs: torch.Tensor
    penalties: torch.Tensor


class GRPOTrainer:
    """
    PPO-style trainer adapted to the efficiency-penalized reward described in the PDF.
    The `policy` object is expected to provide an `evaluate_actions` method that returns
    (logprobs, entropy), while `value_model` should return value estimates for the states.
    """

    def __init__(self, policy, value_model, optimizer, config: GRPOConfig) -> None:
        self.policy = policy
        self.value_model = value_model
        self.optimizer = optimizer
        self.config = config

    def compute_advantages(self, rewards: Sequence[float], values: Sequence[float]) -> torch.Tensor:
        advantages = torch.zeros(len(rewards), dtype=torch.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = values[t + 1] if t + 1 < len(values) else 0.0
            delta = rewards[t] + self.config.gamma * next_value - values[t]
            gae = delta + self.config.gamma * self.config.lam * gae
            advantages[t] = gae
        return advantages

    def normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.numel() == 0:
            return tensor
        return (tensor - tensor.mean()) / (tensor.std(unbiased=False) + 1e-8)

    def update(self, batch: RolloutBatch) -> Dict[str, float]:
        advantages = self.normalize(batch.advantages)
        logprobs, entropy = self.policy.evaluate_actions(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            actions=batch.actions,
        )
        ratio = (logprobs - batch.old_logprobs).exp()
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio) * advantages
        penalty = self.config.penalty_weight * batch.penalties
        policy_loss = -(torch.min(unclipped, clipped) - penalty).mean() - self.config.entropy_coef * entropy.mean()

        values = self.value_model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
        ).squeeze(-1)
        value_loss = 0.5 * (batch.returns - values).pow(2).mean()

        total_loss = policy_loss + value_loss
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.policy.parameters()) + list(self.value_model.parameters()), self.config.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            reward_mean = (batch.returns - batch.penalties).mean().item()

        return {
            "loss/policy": policy_loss.item(),
            "loss/value": value_loss.item(),
            "reward/mean": reward_mean,
            "stats/penalty": batch.penalties.mean().item(),
            "stats/entropy": entropy.mean().item(),
        }

