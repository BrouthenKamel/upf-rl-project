"""Rule-based team for N-v-N evaluation: a keeper, a chaser (closest field player to the ball) that gets behind
the ball and shoots or dribbles toward goal, and supporters holding lanes behind the ball.

It reads only the standard per-agent observation (team frame: own goal at x=0, attacking x=L), so it plays
either side and can be swapped with any learned policy.
"""
import numpy as np

from env.engine import wrap_angle
from env.environment import PLAYER_FEATURES
from env.opponents import CAN_KICK, keeper_policy


def make_scripted_team(env, shoot_range: float = 0.45, dribble_power: float = 0.35):
    L, W = env.world.L, env.world.W
    vmax = env.physics.player_max_speed
    goal = np.array([L, W / 2])
    keeper = keeper_policy(env.diagonal, vmax)

    def unpack(obs, n):
        players = obs[: n * PLAYER_FEATURES].reshape(n, PLAYER_FEATURES)
        pos = (players[:, :2] + 1) / 2 * [L, W]
        ball = (obs[n * PLAYER_FEATURES : n * PLAYER_FEATURES + 2] + 1) / 2 * [L, W]
        return players, pos, ball

    def drive(me, pos, target, face):
        cos, sin = me[4], me[5]
        rot = np.array([[cos, sin], [-sin, cos]])  # world -> body
        move = np.clip(1.5 * rot @ (target - pos) - rot @ (me[2:4] * vmax), -1, 1)
        err = wrap_angle(np.arctan2(face[1], face[0]) - np.arctan2(sin, cos))
        turn = np.clip(2 * err - 0.5 * me[6] * np.pi, -1, 1)
        return move, turn, np.arctan2(sin, cos)

    def field_player(obs, idx, team_idx, n, n_team):
        players, pos, ball = unpack(obs, n)
        me, p = players[0], pos[0]
        mates = [(i, q) for i, q in zip(team_idx, pos[: len(team_idx)])]  # (agent index, position), self first
        field = sorted((i, q) for i, q in mates if i != 0 or n_team == 1)  # field players by index
        chaser = min(field, key=lambda iq: np.linalg.norm(iq[1] - ball))[0]
        aim = (goal - ball) / max(np.linalg.norm(goal - ball), 1e-6)
        if idx == chaser:
            behind = ball - 1.2 * aim
            if np.linalg.norm(p - behind) > 1.0 and np.dot(p - ball, aim) > -0.3:
                target = behind + 1.0 * (1.0 if aim[0] * (p - ball)[1] - aim[1] * (p - ball)[0] >= 0 else -1.0) * np.array([-aim[1], aim[0]])
            else:
                target = ball + 0.5 * aim
            move, turn, heading = drive(me, p, target, aim)
            rel = wrap_angle(np.arctan2(aim[1], aim[0]) - heading)
            kick = -1.0
            if obs[CAN_KICK] > 0.5 and abs(rel) < np.pi / 2:
                kick = 1.0 if np.linalg.norm(goal - ball) < shoot_range * L else dribble_power
            return np.array([move[0], move[1], turn, kick, np.clip(rel / (np.pi / 2), -1, 1)], dtype=np.float32)
        lanes = [i for i, _ in field if i != chaser]
        lane = lanes.index(idx)
        target = np.array([np.clip(ball[0] - 0.15 * L, 0.15 * L, 0.8 * L), W * (lane + 1) / (len(lanes) + 1)])
        move, turn, _ = drive(me, p, target, ball - p)
        return np.array([move[0], move[1], turn, -1.0, 0.0], dtype=np.float32)

    def policy(observations: dict) -> dict:
        out = {}
        for name, obs in observations.items():
            team, idx = int(name[4]), int(name.split("player")[1])
            n_team = env.team_size if team == 0 else env.opponent_size
            n = env.num_players
            team_idx = [idx] + [j for j in range(n_team) if j != idx]
            if idx == 0 and n_team > 1:
                out[name] = keeper(obs)
            else:
                out[name] = field_player(obs, idx, team_idx, n, n_team)
        return out

    return policy
