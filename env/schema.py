from typing import List, Optional
from pydantic import BaseModel


class Dimensions(BaseModel):
    stadium_length: int
    stadium_width: int
    center_circle_radius: float
    penalty_area_length: float
    penalty_area_width: float
    goal_area_length: float
    goal_area_width: float
    goal_width: float
    goal_depth: float
    penalty_spot_distance: float
    penalty_spot_radius: float
    player_radius: float
    ball_radius: float


class Physics(BaseModel):
    player_max_speed: float
    player_max_acceleration: float
    player_back_ratio: float
    player_side_ratio: float
    player_max_angular_speed: float
    player_max_angular_acceleration: float
    player_max_kick_impulse: float
    player_friction_factor: float
    ball_friction_factor: float
    angular_friction_factor: float
    ball_max_speed: float
    player_mass: float
    ball_mass: float
    kick_reach: float
    kick_angle_range: float
    kick_cooldown: float
    restitution_player_player: float
    restitution_player_ball: float
    restitution_ball_wall: float


class Simulation(BaseModel):
    dt: float
    max_game_time: float


class GameState(BaseModel):
    game_time: float
    score: List[int]
    possession: Optional[int]  # team of the last player to touch the ball
    last_toucher: Optional[int]  # player index of the last player to touch the ball
