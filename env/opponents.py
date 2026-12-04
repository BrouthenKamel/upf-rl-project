from typing import Callable, Dict, Optional

import numpy as np

from env.environment import ACTION_DIM

Policy = Callable[[Dict[str, np.ndarray]], Dict[str, np.ndarray]]

# observation tail layout (see FootballEnv._agent_obs), indexed from the end of the vector
EGO_BALL = slice(-13, -8)  # bearing cos, bearing sin, distance / diagonal, relative velocity (2)
EGO_OWN_GOAL = slice(-5, -2)  # bearing cos, bearing sin, distance / diagonal
CAN_KICK = -2


def make_random_opponent(seed: Optional[int] = None) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda observations: {a: rng.uniform(-1, 1, ACTION_DIM).astype(np.float32) for a in observations}


def make_noop_opponent() -> Policy:
    return lambda observations: {a: np.zeros(ACTION_DIM, dtype=np.float32) for a in observations}


def _ego(obs: np.ndarray, part: slice, diagonal: float) -> np.ndarray:
    return obs[part][:2] * obs[part][2] * diagonal  # ego-frame vector in meters


def _drive(obs: np.ndarray, target: np.ndarray, max_speed: float, gain: float, damping: float, speed: float = 1.0):
    """Body-frame move command toward an ego-frame target, plus a turn command toward the ball."""
    cos, sin = obs[4], obs[5]
    vel_body = np.array([[cos, sin], [-sin, cos]]) @ (obs[2:4] * max_speed)
    move = speed * np.clip(gain * target - damping * vel_body, -1.0, 1.0)
    heading_error = np.arctan2(obs[EGO_BALL][1], obs[EGO_BALL][0])
    turn = np.clip(2.0 * heading_error - 0.5 * obs[6] * np.pi, -1.0, 1.0)
    return move, turn


def _clear(obs: np.ndarray, power: float = 1.0):
    """Kick power and angle that send the ball away from the own goal."""
    away = -obs[EGO_OWN_GOAL][:2]
    kick_angle = np.clip(np.arctan2(away[1], away[0]) / (np.pi / 2), -1.0, 1.0)
    return (power if obs[CAN_KICK] > 0.5 else -1.0), kick_angle


def make_lineup(policies: Dict[str, Callable[[np.ndarray], np.ndarray]]) -> Policy:
    """Team policy from per-player observation -> action functions, keyed by agent name."""
    return lambda observations: {a: policies[a](o) for a, o in observations.items()}


def defender_policy(diagonal: float, max_speed: float, mark: float = 1.5, tackle_radius: float = 2.5,
                    zone: float = 20.0, speed: float = 0.85, clear_power: float = 0.4, gain: float = 1.5,
                    damping: float = 1.0):
    """Goal-side marker: holds a point `mark` meters from the ball toward the own goal, lunges for the
    ball when within `tackle_radius`, and clears it upfield with `clear_power`. It only engages within
    `zone` meters of its own goal and otherwise holds that line. `speed` < 1 keeps it beatable; it is
    exposed as `act.speed` so tasks can randomize it per episode."""
    def act(obs: np.ndarray) -> np.ndarray:
        ball, own_goal = _ego(obs, EGO_BALL, diagonal), _ego(obs, EGO_OWN_GOAL, diagonal)
        to_goal = own_goal - ball
        goal_to_ball = -to_goal / max(np.linalg.norm(to_goal), 1e-6)
        if np.linalg.norm(to_goal) > zone:
            target = own_goal + goal_to_ball * (zone - mark)
        elif np.linalg.norm(ball) < tackle_radius:
            target = ball
        else:
            target = ball - goal_to_ball * mark
        move, turn = _drive(obs, target, max_speed, gain, damping, act.speed)
        return np.array([move[0], move[1], turn, *_clear(obs, clear_power)], dtype=np.float32)
    act.speed = speed
    return act


def keeper_policy(diagonal: float, max_speed: float, stand_off: float = 2.5, rush_radius: float = 6.0,
                  gain: float = 1.5, damping: float = 1.0):
    """Stays on the segment between its goal center and the ball, `stand_off` meters out, facing the
    ball; rushes the ball when it is within `rush_radius` of the goal, and clears it away from goal."""
    def act(obs: np.ndarray) -> np.ndarray:
        ball, own_goal = _ego(obs, EGO_BALL, diagonal), _ego(obs, EGO_OWN_GOAL, diagonal)
        goal_to_ball = ball - own_goal
        reach = np.linalg.norm(goal_to_ball)
        if reach < rush_radius:
            target = ball
        else:
            target = own_goal + goal_to_ball / max(reach, 1e-6) * min(stand_off, 0.5 * reach)
        move, turn = _drive(obs, target, max_speed, gain, damping)
        return np.array([move[0], move[1], turn, *_clear(obs)], dtype=np.float32)
    return act


def make_keeper_opponent(diagonal: float, max_speed: float, stand_off: float = 2.5, rush_radius: float = 6.0,
                         gain: float = 1.5, damping: float = 1.0) -> Policy:
    """Scripted goalkeeper acting through the standard observation/action interface.
    `diagonal` and `max_speed` convert normalized observations back to meters."""
    act = keeper_policy(diagonal, max_speed, stand_off, rush_radius, gain, damping)
    return lambda observations: {a: act(o) for a, o in observations.items()}
