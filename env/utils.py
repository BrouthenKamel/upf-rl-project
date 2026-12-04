import os
import math

from env import config as C
from env.schema import Dimensions, Physics, Simulation


def fix_sdl():
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def scale_dimension(value: float, num_players: float, exponent: float = 1.0) -> float:
    """Shrink a full-size (22 player) dimension logarithmically with the number of players."""
    if num_players >= 22:
        return value
    return int(value * (math.log1p(num_players) / math.log1p(22)) ** exponent)


def get_dimensions(num_players: float) -> Dimensions:
    return Dimensions(
        stadium_length=scale_dimension(C.STADIUM_LENGTH, num_players, 1.0),
        stadium_width=scale_dimension(C.STADIUM_WIDTH, num_players, 1.0),
        center_circle_radius=scale_dimension(C.CENTER_CIRCLE_RADIUS, num_players, 0.9),
        penalty_area_length=scale_dimension(C.PENALTY_AREA_LENGTH, num_players, 0.7),
        penalty_area_width=scale_dimension(C.PENALTY_AREA_WIDTH, num_players, 0.7),
        goal_area_length=scale_dimension(C.GOAL_AREA_LENGTH, num_players, 0.5),
        goal_area_width=scale_dimension(C.GOAL_AREA_WIDTH, num_players, 0.5),
        goal_width=scale_dimension(C.GOAL_WIDTH, num_players, 0.3),
        goal_depth=C.GOAL_DEPTH,
        penalty_spot_distance=scale_dimension(C.PENALTY_SPOT_DISTANCE, num_players, 0.8),
        penalty_spot_radius=C.PENALTY_SPOT_RADIUS,
        player_radius=C.PLAYER_RADIUS,
        ball_radius=C.BALL_RADIUS,
    )


def get_physics(num_players: float) -> Physics:
    scale = get_dimensions(num_players).stadium_length / C.STADIUM_LENGTH
    return Physics(
        player_max_speed=C.PLAYER_MAX_SPEED * scale,
        player_max_acceleration=C.PLAYER_MAX_ACCELERATION * scale,
        player_back_ratio=C.PLAYER_BACK_RATIO,
        player_side_ratio=C.PLAYER_SIDE_RATIO,
        player_max_angular_speed=C.PLAYER_MAX_ANGULAR_SPEED,
        player_max_angular_acceleration=C.PLAYER_MAX_ANGULAR_ACCELERATION,
        player_max_kick_impulse=C.PLAYER_MAX_KICK_IMPULSE * scale,
        player_friction_factor=C.PLAYER_FRICTION_FACTOR,
        ball_friction_factor=C.BALL_FRICTION_FACTOR,
        angular_friction_factor=C.ANGULAR_FRICTION_FACTOR,
        ball_max_speed=C.BALL_MAX_SPEED * scale,
        player_mass=C.PLAYER_MASS,
        ball_mass=C.BALL_MASS,
        kick_reach=C.KICK_REACH,
        kick_angle_range=C.KICK_ANGLE_RANGE,
        kick_cooldown=C.KICK_COOLDOWN,
        restitution_player_player=C.RESTITUTION_PLAYER_PLAYER,
        restitution_player_ball=C.RESTITUTION_PLAYER_BALL,
        restitution_ball_wall=C.RESTITUTION_BALL_WALL,
    )


def get_simulation() -> Simulation:
    return Simulation(dt=C.DT, max_game_time=C.MAX_GAME_TIME)
