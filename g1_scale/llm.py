from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class PlannerConfig:
    model_name: str
    device: str = "cpu"
    max_new_tokens: int = 96
    temperature: float = 0.7


class LLMPlanner:
    """
    Thin wrapper around a Hugging Face causal LM that produces THINK steps.
    """

    def __init__(self, config: PlannerConfig) -> None:
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(config.model_name)
        if config.device != "auto":
            self.model.to(config.device)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        device: str = "cpu",
        max_new_tokens: int = 96,
        temperature: float = 0.7,
    ) -> "LLMPlanner":
        return cls(
            PlannerConfig(
                model_name=model_name,
                device=device,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        )

    @torch.inference_mode()
    def generate_think_step(
        self,
        instruction: str,
        history: Iterable[str],
        observation: Optional[str] = None,
    ) -> str:
        prompt = self._build_prompt(instruction, history, observation)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        output = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=self.config.temperature,
            max_new_tokens=self.config.max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        completion = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return completion.strip()

    def _build_prompt(self, instruction: str, history: Iterable[str], observation: Optional[str]) -> str:
        history_text = "\n".join(history)
        observation_text = f"Latest observation: {observation}" if observation else "No new observation."
        return (
            "You are an expert planner that guides a graph traversal tool.\n"
            f"Problem: {instruction}\n"
            f"Trajectory so far:\n{history_text}\n"
            f"{observation_text}\n"
            "Respond with the next THINK step that explains what to do next."
        )

