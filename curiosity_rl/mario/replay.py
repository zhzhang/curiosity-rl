"""Fixed-capacity replay of image transitions.

Rewards are not stored. The learner replaces them with the world model's
reconstruction error at update time.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from curiosity_rl.mario.env import policy_bits


class Replay:
    def __init__(self, capacity: int = 20_000, seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.episodes: deque[list[dict]] = deque()
        self._open: dict[int, list[dict]] = {}
        self.steps = 0
        self._rng = np.random.default_rng(seed)

    def add(
        self,
        image: np.ndarray,
        prev_action: int,
        is_first: bool,
        is_terminal: bool,
        stream: int = 0,
    ) -> None:
        """Append one transition. `stream` keeps parallel episodes apart."""
        self._open.setdefault(stream, []).append(
            {
                "image": np.ascontiguousarray(image, dtype=np.uint8),
                "prev_action": int(prev_action),
                "is_first": bool(is_first),
                "is_terminal": bool(is_terminal),
            }
        )
        self.steps += 1
        self._trim()

    def end_episode(self, stream: int = 0) -> None:
        episode = self._open.pop(stream, None)
        if episode:
            self.episodes.append(episode)
        self._trim()

    def _trim(self) -> None:
        while self.steps > self.capacity and self.episodes:
            dropped = self.episodes.popleft()
            self.steps -= len(dropped)
        while self.steps > self.capacity and self._open:
            stream = max(self._open, key=lambda key: len(self._open[key]))
            episode = self._open[stream]
            if not episode:
                del self._open[stream]
                continue
            extra = self.steps - self.capacity
            drop = min(extra, len(episode))
            del episode[:drop]
            self.steps -= drop
            if not episode:
                del self._open[stream]

    def _pool(self) -> list[list[dict]]:
        pool = list(self.episodes)
        for episode in self._open.values():
            if episode:
                pool.append(episode)
        return pool

    def sample(self, batch: int, length: int) -> dict[str, torch.Tensor]:
        pool = self._pool()
        if not pool:
            raise RuntimeError("replay is empty")
        if batch < 1 or length < 1:
            raise ValueError("batch and length must be positive")
        images = []
        prevs = []
        firsts = []
        terminals = []
        for _ in range(batch):
            episode = pool[int(self._rng.integers(len(pool)))]
            if len(episode) >= length:
                start = int(self._rng.integers(0, len(episode) - length + 1))
                window = episode[start : start + length]
            else:
                window = [episode[min(i, len(episode) - 1)] for i in range(length)]
            images.append(np.stack([step["image"] for step in window]))
            prevs.append(np.stack([policy_bits(step["prev_action"]) for step in window]))
            firsts.append([step["is_first"] for step in window])
            terminals.append([step["is_terminal"] for step in window])
        return {
            "image": torch.from_numpy(np.stack(images)),
            "prev_action": torch.from_numpy(np.stack(prevs)),
            "is_first": torch.tensor(firsts, dtype=torch.bool),
            "is_terminal": torch.tensor(terminals, dtype=torch.bool),
        }
