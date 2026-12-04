import numpy as np

# stadium (full-size reference; scaled down with player count, see env/utils.py)
STADIUM_LENGTH = 105
STADIUM_WIDTH = 68
CENTER_CIRCLE_RADIUS = 9.15
PENALTY_AREA_LENGTH = 16
PENALTY_AREA_WIDTH = 40
GOAL_AREA_LENGTH = 6
GOAL_AREA_WIDTH = 20
GOAL_WIDTH = 12
GOAL_DEPTH = 3
PENALTY_SPOT_DISTANCE = 11
PENALTY_SPOT_RADIUS = 0.25

# bodies
PLAYER_RADIUS = 1
BALL_RADIUS = 0.5
PLAYER_MASS = 1.0
BALL_MASS = 0.1

# player dynamics (linear quantities scale with stadium size, angular ones do not)
PLAYER_MAX_SPEED = 7  # forward sprint speed (m/s)
PLAYER_MAX_ACCELERATION = 14  # forward thrust (m/s^2)
PLAYER_BACK_RATIO = 0.5  # backward accel/speed as a fraction of forward
PLAYER_SIDE_RATIO = 0.5  # lateral (strafe) accel/speed as a fraction of forward
PLAYER_MAX_ANGULAR_SPEED = np.pi  # rad/s
PLAYER_MAX_ANGULAR_ACCELERATION = np.pi  # rad/s^2 -> 180 deg turn from standstill in ~1.7s

# kicking
PLAYER_MAX_KICK_IMPULSE = 40  # ball speed given by a full-power kick (m/s)
KICK_REACH = 0.3  # extra distance beyond contact within which the ball can be kicked (m)
KICK_ANGLE_RANGE = np.pi / 2  # kick direction relative to heading, in [-range, range]
KICK_COOLDOWN = 0.5  # s
BALL_MAX_SPEED = 60  # m/s

# restitution
RESTITUTION_PLAYER_PLAYER = 0.1
RESTITUTION_PLAYER_BALL = 0.3
RESTITUTION_BALL_WALL = 0.7

# friction (velocity multiplier per REFERENCE_DT)
PLAYER_FRICTION_FACTOR = 0.93
BALL_FRICTION_FACTOR = 0.96
ANGULAR_FRICTION_FACTOR = 0.95

# simulation
DT = 0.1
MAX_GAME_TIME = 128
FPS = 60

# rewards: sparse goal +-1 plus potential-based shaping (Ng et al., 1999), off by default
GOAL_REWARD = 1.0
BALL_PROXIMITY_WEIGHT = 0.0  # potential -w * dist(player, ball) / diagonal
BALL_PROGRESS_WEIGHT = 0.0  # potential -w * dist(ball, opponent goal) / diagonal
SHAPING_GAMMA = 0.99

# visuals
RENDER_SCALE = 12
PADDING = 10
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (34, 139, 34)
ORANGE = (255, 165, 0)
YELLOW = (255, 215, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
