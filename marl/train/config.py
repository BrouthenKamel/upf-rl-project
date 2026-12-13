"""Command-line configuration of a training run. Defaults are the recommended recipe (docs/kb/training.md):
4v4 under the standard rules in games of 1 to 5 minutes, macro-actions with per-choice directions, a residual shot and an
entropy bonus on the choice, geometry features, a mirror-symmetric actor and critic, a league of self-play, past snapshots
(recent ones and a sample of the whole run) and the four scripted teams, and potential-based shaping decayed to a
quarter over the first 80M steps. Evaluation plays full 5-minute games and keeps the best checkpoint."""
import argparse
from pathlib import Path

from env.rules import add_rule_args, rules_from_args
from env.scenarios import TASKS
from gameai.teams import SCRIPTED_TEAMS

ON = argparse.BooleanOptionalAction
REFERENCE = Path(__file__).resolve().parents[2] / "docs/logs/ablations/full/model.pt"  # the 100M macro team


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    run = p.add_argument_group("run")
    run.add_argument("--run-name", default="league", help="outputs go to runs/marl/<run-name>")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--hours", type=float, default=1.0, help="wall-clock budget")
    run.add_argument("--total-steps", type=float, default=1e12, help="env-step budget (player steps of both sides)")
    run.add_argument("--device", default="cuda")
    run.add_argument("--compile", action=ON, default=True, help="torch.compile the env step and the PPO loss (cuda; ~3 min)")
    run.add_argument("--bf16", action=ON, default=True, help="bf16 network passes in the PPO update (cuda)")
    run.add_argument("--init", help="checkpoint to start from (its optimizer and normalisation state carry over)")
    run.add_argument("--continue-step", action="store_true", help="with --init: continue its step counter (resumed runs plot as one curve)")
    run.add_argument("--init-snapshots", type=int, default=16, help="with --init: newest snapshots of its run to seed the league with")
    run.add_argument("--critic-warmup", type=float, default=0.0, help="env steps after --init during which only the critic learns")

    game = p.add_argument_group("games")
    game.add_argument("--team-size", type=int, default=4)
    game.add_argument("--num-envs", type=int, default=4096, help="games played in parallel")
    game.add_argument("--blocks", type=int, default=32, help="games are split into blocks that share an opponent")
    game.add_argument("--num-steps", type=int, default=64, help="rollout length per update")
    game.add_argument("--game-time", type=float, default=300.0, help="longest game in s; a block re-draws its opponent after each game")
    game.add_argument("--min-game-time", type=float, default=60.0, help="shortest game in s (capped at --game-time): each "
                      "block's games last a length drawn uniformly in [min, --game-time], so the policy sees the clock of short "
                      "and full-length games")
    game.add_argument("--random-start-prob", type=float, default=0.3, help="share of games starting from random positions instead of a kickoff")

    pol = p.add_argument_group("policy")
    pol.add_argument("--actions", default="macro", choices=["macro", "motor"], help="macro: football actions (move, get ball, "
                     "dribble, shoot, pass to a teammate) run by gameai.controller; motor: the five continuous commands")
    pol.add_argument("--shot", default="residual", choices=["residual", "scripted", "learned"], help="macro: the shot aims "
                     "where the scripted teams would (scripted), corrected by the policy (residual), or where the policy says (learned)")
    pol.add_argument("--per-choice-directions", action=ON, default=True, help="macro: a direction mean for each of move, "
                     "dribble and shoot, instead of one shared")
    pol.add_argument("--geometry-features", action=ON, default=True, help="append gameai.features (shot chance, pass "
                     "chances, pressure, time to the ball) to each player's input")
    pol.add_argument("--mirror", action=ON, default=True, help="actor and critic exactly symmetric under the pitch's left-right mirror")
    pol.add_argument("--arch", default="mlp", choices=["mlp", "entity"], help="entity: a transformer over player tokens "
                     "(any team size; needs --actions motor --no-mirror --no-geometry-features)")
    pol.add_argument("--hidden", type=int, nargs="+", default=[256, 256], help="mlp layer widths")
    pol.add_argument("--width", type=int, default=128, help="entity token width")
    pol.add_argument("--layers", type=int, default=1, help="entity attention layers")
    pol.add_argument("--log-std-init", type=float, default=-0.5)
    pol.add_argument("--min-log-std", type=float, default=-1.6)
    pol.add_argument("--kick-trigger", action="store_true", help="motor: a kick-trigger command and a separate kick power "
                     "(six commands, marl.nets.motor_command) instead of kicking whenever the power is positive")
    pol.add_argument("--min-kick-log-std", type=float, default=None, help="motor: floor of the kick commands' log std "
                     "(default: --min-log-std)")
    pol.add_argument("--choice-entropy-coef", type=float, default=0.001, help="macro: entropy bonus on the choice of "
                     "football action, so the choice does not collapse onto chasing the ball")

    ppo = p.add_argument_group("PPO")
    ppo.add_argument("--lr", type=float, default=3e-4)
    ppo.add_argument("--gamma", type=float, default=0.995)
    ppo.add_argument("--gae-lambda", type=float, default=0.95)
    ppo.add_argument("--update-epochs", type=int, default=4)
    ppo.add_argument("--minibatch-size", type=int, default=65536)
    ppo.add_argument("--clip-coef", type=float, default=0.2)
    ppo.add_argument("--vf-coef", type=float, default=0.5)
    ppo.add_argument("--max-grad-norm", type=float, default=0.5)

    rew = p.add_argument_group("reward", "a goal is worth 10; the rest is potential-based shaping (env.batched) and "
                               "two pass rewards, all scaled down by the shaping decay")
    rew.add_argument("--ball-proximity-shaping", type=float, default=1.0, help="the team's nearest field player close to the ball")
    rew.add_argument("--ball-progress-shaping", type=float, default=0.0, help="the ball close to the attacked goal")
    rew.add_argument("--spacing-shaping", type=float, default=1.0, help="teammates spread out")
    rew.add_argument("--keeper-shaping", type=float, default=1.0, help="the keeper on the goal-ball line, 2 m out")
    rew.add_argument("--possession-shaping", type=float, default=1.0, help="having the ball, worth more upfield")
    rew.add_argument("--touch-reward", type=float, default=0.5, help="a pass received by a field player new to the possession")
    rew.add_argument("--pass-reward", type=float, default=0.0, help="any completed pass of 5 m or more")
    rew.add_argument("--shot-shaping", type=float, default=0.0, help="the ball rolling on target into the attacked goal")
    rew.add_argument("--shaping-decay-steps", type=float, default=80e6, help="env steps over which shaping decays linearly "
                     "to --shaping-floor (0: constant)")
    rew.add_argument("--shaping-floor", type=float, default=0.25)

    league = p.add_argument_group("league", "each block's opponent: the learner itself, a scripted team, or a past "
                                  "snapshot picked by prioritized fictitious self-play (the ones it beats least)")
    league.add_argument("--self-play-prob", type=float, default=0.5)
    league.add_argument("--scripted-prob", type=float, default=0.2)
    league.add_argument("--scripted-teams", default=",".join(SCRIPTED_TEAMS), help="comma-separated, from gameai.teams.STYLES")
    league.add_argument("--snapshot-every", type=int, default=40, help="updates between snapshots added to the league")
    league.add_argument("--max-snapshots", type=int, default=16, help="league size (0: no cap). Past it, a new snapshot replaces "
                        "a random one outside the newest half, so the league keeps opponents from across the whole run")
    league.add_argument("--graphed-snapshots", action="store_true", help="snapshots play from CUDA graphs: faster, but "
                        "their memory fills an 8 GB GPU in runs over an hour")

    drills = p.add_argument_group("drills", "short practice situations (env.scenarios) mixed into each block's games")
    drills.add_argument("--drills", default="", help=f"comma-separated drills ({','.join(TASKS)}) or 'all'; empty: none")
    drills.add_argument("--drill-prob", type=float, default=0.15, help="share of each block's games that are drills")
    drills.add_argument("--drill-bank", type=int, default=1024, help="start states per drill, regenerated every 50 updates")

    ev = p.add_argument_group("evaluation")
    ev.add_argument("--eval-every", type=int, default=80, help="updates between evaluations (and model.pt saves)")
    ev.add_argument("--eval-games", type=int, default=128)
    ev.add_argument("--eval-game-time", type=float, default=300.0, help="evaluation game length in s (full-length games)")
    ev.add_argument("--eval-opponents", default=",".join(SCRIPTED_TEAMS), help="scripted teams evaluated against; their "
                    "mean score picks best.pt")
    ev.add_argument("--eval-reference", default=str(REFERENCE), help="a fixed learned team also evaluated "
                    "against (empty: none); default: the 100M macro team of the ablations")

    add_rule_args(p)
    args = p.parse_args(argv)
    args.rule_set = rules_from_args(args)
    assert args.rule_set["control"] and args.rule_set["out_of_bounds"], \
        "the scripted opponents and evaluations need ball control and set pieces (--control --out-of-bounds)"
    assert not args.kick_trigger or args.actions == "motor", "--kick-trigger is a motor-control option"
    args.act_dim = 3 if args.actions == "macro" else 6 if args.kick_trigger else 5
    args.min_game_time = min(args.min_game_time, args.game_time)  # --game-time alone: games of one length
    entity = args.arch == "entity"
    assert not entity or (args.actions == "motor" and not args.mirror and not args.geometry_features), \
        "--arch entity: use with --actions motor --no-mirror --no-geometry-features"
    unknown = set(args.scripted_teams.split(",") + args.eval_opponents.split(",")) - set(SCRIPTED_TEAMS) - {""}
    assert not unknown, f"unknown scripted teams {unknown}; choose from {SCRIPTED_TEAMS}"
    return args
