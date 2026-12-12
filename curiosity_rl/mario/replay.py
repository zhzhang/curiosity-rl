"""Fixed-capacity replay of image transitions.

Rewards are not stored. The learner replaces them with the world model's
reconstruction error at update time.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch


class Replay:
    def __init__(self, capacity: int = 20_000, seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.episodes: deque[list[dict]] = deque()
        self._current: list[dict] = []
        self.steps = 0
        self._rng = np.random.default_rng(seed)

    def add(self, image: np.ndarray, prev_action: int, is_first: bool, is_terminal: bool) -> None:
        self._current.append(
            {
                "image": np.ascontiguousarray(image, dtype=np.uint8),
                "prev_action": int(prev_action),
                "is_first": bool(is_first),
                "is_terminal": bool(is_terminal),
            }
        )
        self.steps += 1
        self._trim()

    def end_episode(self) -> None:
        if self._current:
            self.episodes.append(self._current)
            self._current = []
        self._trim()

    def _trim(self) -> None:
        while self.steps > self.capacity and self.episodes:
            dropped = self.episodes.popleft()
            self.steps -= len(dropped)
        if self.steps > self.capacity and not self.episodes and len(self._current) > self.capacity:
            extra = len(self._current) - self.capacity
            del self._current[:extra]
            self.steps = len(self._current)

    def _pool(self) -> list[list[dict]]:
        pool = list(self.episodes)
        if self._current:
            pool.append(self._current)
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
            prevs.append([step["prev_action"] for step in window])
            firsts.append([step["is_first"] for step in window])
            terminals.append([step["is_terminal"] for step in window])
        return {
            "image": torch.from_numpy(np.stack(images)),
            "prev_action": torch.tensor(prevs, dtype=torch.long),
            "is_first": torch.tensor(firsts, dtype=torch.bool),
            "is_terminal": torch.tensor(terminals, dtype=torch.bool),
        }
