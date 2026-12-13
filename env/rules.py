"""Rules of the batched simulator (env.batched.BatchedMatch).

BASIC_RULES is the game of the reference env (env.environment.FootballEnv): walls around the pitch, no ball control.
STANDARD_RULES is the game every published team was trained and evaluated in: set pieces, ball control and tackles,
noisy kicks, keepers that dive, and finishing calibrated on real football (docs/kb/environment.md tells how).
"""
import argparse

# name: (basic value, description)
RULE_SPECS = {
    "goal_width": (None, "goal width in m (None: the reference pitch's)"),
    "kick_noise": (0.0, "kick-angle noise std in rad at full power"),
    "kick_noise_exp": (1.0, "the noise std scales as power ** this (2: soft passes stay accurate, blasts go wild)"),
    "kick_scale": (1.0, "kick impulse factor"),
    "out_of_bounds": (False, "the ball leaves the pitch: throw-ins, corners and goal kicks instead of walls; adds a "
                             "set-piece observation (+1 ours, -1 theirs, 0 open play)"),
    "set_distance": (5.0, "m the defending team is held from a set piece"),
    "restart_hold": (3.0, "s the defending team is held, unless the restarting team touches the ball first"),
    "set_wait": (0.0, "s the restarting team must wait before it may play a set piece, so both teams can reposition"),
    "set_shift": (0.0, "fraction of the way every other player jogs toward a role spot at a set piece"),
    "kickoff": (False, "kickoffs are set pieces for one team: a random one at the start, the conceding one after a goal "
                       "(needs out_of_bounds)"),
    "keeper_reach": (0.0, "extra m of ball contact for a keeper inside its own box (its hands: a block, not a kick)"),
    "keeper_speed": (1.0, "speed factor of a keeper inside its own box (a dive)"),
    "dive_on_shot": (False, "keeper_speed applies only while a loose ball rolls on target into the keeper's goal"),
    "keeper_claim": (0.0, "per-step chance a keeper in its box smothers a ball carried within its reach"),
    "keeper_hands": (False, "a keeper holding the ball inside its own box has it in its hands: it cannot be tackled or "
                            "stolen from and runs at full speed with the ball (for at most hands_time)"),
    "hands_time": (5.0, "s a keeper may hold the ball in its hands; after that it is an ordinary carried ball"),
    "keeper_anchor": (False, "a keeper inside its own box cannot be moved by opponents' bodies"),
    "stamina": (0.0, "stamina strength: effort drains speed, rest restores it; adds an own-stamina observation"),
    "control": (False, "players trap, carry and tackle: a slow loose ball within reach is held until kicked, an "
                       "opponent's kick on it is a tackle; adds a ball-control observation"),
    "trap_speed": (12.0, "fastest ball speed (m/s, relative to the player) that can be trapped"),
    "carry_speed": (0.8, "speed factor of the ball carrier"),
    "dribble_gap": (0.0, "extra m the carried ball runs ahead of a carrier at full carry speed"),
    "tackle": (0.5, "chance a tackle wins the ball (half from behind)"),
    "tackle_cooldown": (1.0, "s a failed tackler cannot kick"),
    "control_immunity": (0.5, "s a new carrier cannot be tackled"),
    "steal": (0.0, "per-step chance an opponent whose body reaches a carried ball takes it"),
    "xg_shift": (0.0, "logit shift of the scripted teams' shot model, to match the finishing of these rules"),
}
BASIC_RULES = {name: value for name, (value, _) in RULE_SPECS.items()}
STANDARD_RULES = {**BASIC_RULES, "goal_width": 10.0, "kick_noise": 0.2, "kick_noise_exp": 2.0, "kick_scale": 0.8,
                  "out_of_bounds": True, "set_wait": 1.5, "set_shift": 0.5, "kickoff": True, "keeper_reach": 0.5,
                  "keeper_speed": 1.3, "dive_on_shot": True, "stamina": 1.0, "control": True, "dribble_gap": 1.2,
                  "steal": 0.5, "xg_shift": 1.06}
RULE_SETS = {"standard": STANDARD_RULES, "basic": BASIC_RULES}


def add_rule_args(parser: argparse.ArgumentParser, default: str | None = "standard"):
    """--rules (a rule set) plus one flag per rule to override it, e.g. --goal-width 8 --no-kickoff. default None: the
    caller picks the base rules (a checkpoint's own) when --rules is not given."""
    group = parser.add_argument_group("rules")
    group.add_argument("--rules", default=default, choices=list(RULE_SETS), help="rule set")
    for name, (value, text) in RULE_SPECS.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            group.add_argument(flag, action=argparse.BooleanOptionalAction, default=None, help=text)
        else:
            group.add_argument(flag, type=float, default=None, help=text)


def rules_from_args(args) -> dict:
    """The rule set chosen by --rules with the single-rule flags that were given on top."""
    overrides = {name: getattr(args, name) for name in RULE_SPECS if getattr(args, name, None) is not None}
    return {**RULE_SETS[args.rules], **overrides}
