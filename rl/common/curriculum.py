"""Progressive difficulty on `defender`: make the task harder once the striker scores often enough."""
from collections import deque

import numpy as np

# what gets harder -> the env method that sets it (env.tasks.SingleAgentFootball)
KNOBS = {"speed": "set_defender_speed",  # the defender's speed, e.g. 0, 0.3, 0.6, 0.85
         "min_speed": "set_defender_min_speed",  # slowest defender speed drawn (up to 0.85), e.g. 0.25, ..., 0
         "presence": "set_defender_presence",  # share of episodes the defender plays, e.g. 0, 0.25, ..., 1
         "start": "set_defender_start"}  # how close to its normal spot the defender starts, e.g. 0, 0.25, ..., 1


class Curriculum:
    """Steps through `levels` of one knob of the task. It moves to the next level when the training success
    rate over the last `window` episodes played at the current level reaches `threshold`.

    Only the training envs change: evaluation keeps the normal task (defender always on, speed 0.85), so eval
    curves stay comparable with runs trained without a curriculum."""

    def __init__(self, envs, levels, knob="speed", threshold=0.7, window=100):
        self.envs, self.levels, self.threshold = envs, levels, threshold
        self.knob, self.setter = knob, KNOBS[knob]
        self.level, self.results = 0, deque(maxlen=window)
        self._apply()

    @property
    def value(self):
        return self.levels[self.level]

    def _apply(self):
        for e in self.envs:
            getattr(e.unwrapped, self.setter)(self.value)  # takes effect when each env next resets
        self.results.clear()  # judge the new level only on episodes played at it

    def update(self, infos):
        """Call after every vector-env step. Returns True when the level went up."""
        fi = infos.get("final_info")
        if fi is None or "is_success" not in fi:
            return False
        self.results.extend(fi["is_success"][fi["_is_success"]].astype(float))
        window_full = len(self.results) == self.results.maxlen
        if window_full and np.mean(self.results) >= self.threshold and self.level < len(self.levels) - 1:
            self.level += 1
            self._apply()
            return True
        return False
