"""League self-play training: one shared-parameter PPO learner plays full games on the batched simulator.

The games are split into blocks. A block's games start together and last a length drawn in [--min-game-time,
--game-time] (play restarts at kickoff after a goal), so when they end its two sides and its next length are drawn
together (marl.train.league). Block start times are staggered, so some block re-draws at almost every step.

python -m marl.train --run-name league --hours 1        # the recommended recipe (marl.train.config, docs/kb/training.md)
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch

from env.batched import BatchedMatch
from env.environment import PLAYER_FEATURES
from env.scenarios import TASKS
from gameai.controller import controller
from gameai.features import geometry_dim, geometry_features
from gameai.teams import team_factory
from marl.curriculum import Teacher
from marl.nets import MAX_PLAYERS, Mirror, macro_out_dim, macro_out_sign, motor_command, split_direction_heads, widen
from marl.play import play_games
from marl.policy import graphed, random_team, team_from_checkpoint
from marl.train.config import parse
from marl.train.league import LEARNER, League
from marl.train.learner import Learner, RunningStats, direction_heads, gae
from rl.common.logger import Logger, seed_everything


def cpu_copy(x):
    """A (nested) state dict with its tensors on the CPU."""
    if isinstance(x, dict):
        return {k: cpu_copy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cpu_copy(v) for v in x)
    return x.detach().cpu().clone() if torch.is_tensor(x) else x


def make_match(args, device) -> BatchedMatch:
    shaping = {"ball_proximity": args.ball_proximity_shaping, "ball_progress": args.ball_progress_shaping,
               "spacing": args.spacing_shaping, "keeper": args.keeper_shaping, "pass": args.pass_reward,
               "shot": args.shot_shaping, "possession": args.possession_shaping, "touch": args.touch_reward,
               "gamma": args.gamma}
    return BatchedMatch(args.team_size, args.num_envs, device, max_game_time=args.game_time, terminate_on_goal=False,
                        p_random=args.random_start_prob, reward_weights=shaping, rules=args.rule_set)


def load_init(args, learner, obs_stats, return_stats, din) -> int:
    """Start from --init: weights, normalisation and optimizer state; returns the step to count from."""
    ck = torch.load(args.init, weights_only=False)
    assert ck["team_size"] == args.team_size, "--init: the checkpoint must have the same team size"
    if args.actions == "macro" and args.per_choice_directions and not ck["per_choice_directions"]:
        # one direction mean per directed choice, each starting as the shared one
        ck = {**ck, "actor": split_direction_heads(ck["actor"], 3, zero_shot=args.shot == "residual"),
              "per_choice_directions": True}
        ck.pop("opt", None)
    if ck["obs_dim"] < din:  # new input features: zero weights, so the warm-started nets compute what they did
        ck = {**ck, **{k: widen(ck[k], ck["obs_dim"], din) for k in ("actor", "critic")}, "obs_dim": din}
        ck.pop("opt", None)
    agent = learner.agent
    agent.actor.load_state_dict(ck["actor"])
    agent.log_std.data.copy_(ck["log_std"])
    agent.critic.load_state_dict(ck["critic"])
    if args.arch != "entity":
        obs_stats.load(ck["obs_rms"])
    if "ret_rms" in ck:
        return_stats.load(ck["ret_rms"])
    if "opt" in ck:
        try:
            learner.opt.load_state_dict(ck["opt"])
        except (ValueError, KeyError, RuntimeError) as e:
            print(f"--init: optimizer state not restored ({e})")
    return ck.get("step", 0) if args.continue_step else 0


def main(argv=None):
    args = parse(argv)
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.distributions.Distribution.set_default_validate_args(False)  # validation syncs the GPU every call
    dev = torch.device(args.device)
    n, E, K, T = args.team_size, args.num_envs, args.blocks, args.num_steps
    Eb = E // K  # games per block
    assert Eb * K == E, "--num-envs must be a multiple of --blocks"
    match = make_match(args, dev)
    eval_rules = match.rules
    teacher = None
    if args.drills and args.drill_prob > 0:
        names = list(TASKS) if args.drills == "all" else args.drills.split(",")
        teacher = Teacher(match, names, args.drill_bank, seed=args.seed)
        match.drill.copy_((torch.arange(E, device=dev) % Eb) < round(args.drill_prob * Eb))  # the first games of each block
        teacher.assign()
    if dev.type == "cuda":
        match.capture(compile=args.compile)
    base_shaping, base_events = match.shaping.clone(), match.events.clone()
    D, P = match.obs_dim, match.P
    entity = args.arch == "entity"
    args.extra_dim = D - 2 * n * PLAYER_FEATURES - 4
    din = D + (MAX_PLAYERS if entity else n) + (geometry_dim(n) if args.geometry_features else 0)
    player_ids = torch.eye(n, MAX_PLAYERS if entity else n, device=dev)
    learner = Learner(args, din, dev)
    league = League(args, match, dev)
    macro_control = controller(match, args.shot) if args.actions == "macro" else None
    obs_stats, return_stats = RunningStats((D,), dev), RunningStats((), dev)
    step0 = load_init(args, learner, obs_stats, return_stats, din) if args.init else 0
    logger = Logger("marl", args.run_name, args)
    (logger.dir / "snapshots").mkdir(exist_ok=True)

    def checkpoint():
        agent = learner.agent
        out_dim = macro_out_dim(n, direction_heads(args)) if args.actions == "macro" else args.act_dim
        return {"actor": copy.deepcopy(agent.actor).cpu().state_dict(), "critic": copy.deepcopy(agent.critic).cpu().state_dict(),
                "log_std": agent.log_std.detach().cpu().clone(), "opt": cpu_copy(learner.opt.state_dict()),
                "ret_rms": return_stats.state(), "obs_rms": obs_stats.state(as_numpy=True),
                "obs_dim": din, "act_dim": args.act_dim, "out_dim": out_dim, "actions": args.actions, "shot": args.shot,
                "per_choice_directions": args.per_choice_directions, "geometry_features": args.geometry_features,
                "hidden": args.hidden, "team_size": n, "rules": eval_rules, "arch": args.arch, "mirror": args.mirror,
                "kick_trigger": args.kick_trigger,
                **({"net": {"width": args.width, "layers": args.layers, "extra_dim": args.extra_dim}} if entity else {})}

    def league_members():  # saved in model.pt: a resumed run (--init) restarts with this league
        return [{k: s[k] for k in ("path", "step", "score")} for s in league.snapshots if "path" in s]

    def snapshot_team(ck):
        team = team_from_checkpoint(ck, dev, match=match)
        return graphed(team) if args.graphed_snapshots else team

    def snapshot(step):
        ck = checkpoint()
        path = logger.dir / "snapshots" / f"snap_{step:011d}.pt"
        torch.save(ck, path)
        league.add_snapshot({"name": f"main_{step:011d}", "step": step, "team": snapshot_team(ck), "score": 0.5, "path": str(path)})

    def network_input(raw):  # (..., n, D) -> (..., n, din)
        x = raw if entity else ((raw - obs_stats.mean) / (obs_stats.var + 1e-8).sqrt()).nan_to_num(0.0).clamp(-10, 10)
        x = torch.cat([x, player_ids.expand(*raw.shape[:-1], player_ids.shape[1])], -1)
        if args.geometry_features:
            x = torch.cat([x, geometry_features(match, raw.reshape(-1, n, D)).reshape(*raw.shape[:-1], -1)], -1)
        return x

    def by_block(x):  # (E, P, ...) -> (K, 2, Eb, n, ...)
        return x.reshape(K, Eb, 2, n, *x.shape[2:]).transpose(1, 2)

    def block_input(raw):
        return by_block(network_input(raw.reshape(E, 2, n, D)).reshape(E, P, din))

    zeros = lambda *s: torch.zeros(*s, device=dev)
    buf_obs, buf_act = zeros(T, K, 2, Eb, n, din), zeros(T, K, 2, Eb, n, args.act_dim)
    buf_logp, buf_value, buf_reward = zeros(T, K, 2, Eb, n), zeros(T, K, 2, Eb, n), zeros(T, K, 2, Eb, n)
    buf_done = zeros(T, K, Eb)
    buf_learner = torch.zeros((T, K, 2), dtype=torch.bool, device=dev)  # the learner played this side

    raw = match.reset()
    period = np.zeros(K, dtype=int)  # steps a block keeps its opponent: one full game

    def draw_length(k):
        period[k] = round(np.random.uniform(args.min_game_time, args.game_time) / match.dt)
        match.game_len[k * Eb : (k + 1) * Eb] = period[k] * match.dt

    for k in range(K):
        draw_length(k)
    clock = np.arange(K) * period // K  # staggered, so blocks re-draw at different times
    match.time.copy_((torch.as_tensor(clock, device=dev).repeat_interleave(Eb) * match.dt).to(match.time.dtype))
    obs_stats.update(raw.reshape(-1, D))
    flip_obs, flip_act = match.mirror_signs()
    flip_obs = torch.cat([flip_obs.float(), torch.ones(din - D, device=dev)])
    out_sign = macro_out_sign(n, dev, direction_heads(args)) if args.actions == "macro" else flip_act.float()
    if args.kick_trigger:  # the trigger and the power are mirror-invariant
        out_sign = torch.cat([out_sign, torch.ones(1, device=dev)])

    def sync_mirror():  # the mirror acts on normalised inputs: it follows the running statistics
        std = (obs_stats.var + 1e-8).sqrt()
        mean, std = torch.cat([obs_stats.mean, zeros(din - D)]), torch.cat([std, torch.ones(din - D, device=dev)])
        for net, out in ((learner.agent.actor, out_sign), (learner.agent.critic, None)):
            if isinstance(net, Mirror):
                net.in_sign.copy_(flip_obs)
                net.in_shift.copy_((flip_obs - 1) * mean / std)
                if out is not None:
                    net.out_sign.copy_(out)
    sync_mirror()
    if args.init and args.init_snapshots:  # the init run's league (else its newest snapshots), so the league keeps its diversity
        members = torch.load(args.init, weights_only=False).get("league") or [
            {"path": str(f), "step": int(f.stem.split("_")[1]), "score": 0.5}
            for f in sorted((Path(args.init).parent / "snapshots").glob("snap_*.pt"))[-args.init_snapshots:]]
        for e in sorted(members, key=lambda e: e["step"])[-args.init_snapshots:]:
            league.add_snapshot({**e, "name": f"init_{Path(e['path']).stem}",
                                 "team": snapshot_team(torch.load(e["path"], weights_only=False))})
    snapshot(0)
    for k in range(K):
        league.draw(k)
    groups = league.groups()
    discounted = zeros(E, P)  # running discounted return, for the return scale
    block_score, block_games = zeros(K), zeros(K)
    step, it, start = step0, 0, time.time()
    best = -1.0  # mean evaluation score against the scripted teams of best.pt
    reference = None  # --eval-reference, loaded at the first evaluation
    game_log = {"games": 0, "goals": 0.0, "passes": 0.0}
    results = {}  # opponent kind -> [score sum, games]

    counted = ~match.drill if teacher else torch.ones(E, dtype=torch.bool, device=dev)  # full games, not drills
    while step < args.total_steps and time.time() - start < 3600 * args.hours:
        it += 1
        if teacher:
            if it % 50 == 0:
                teacher.refresh_bank()
            teacher.assign()
        if args.shaping_decay_steps:
            f = max(args.shaping_floor, 1 - step / args.shaping_decay_steps)
            match.shaping.copy_(base_shaping * f)
            match.events.copy_(base_events * f)
        for t in range(T):
            x, obs_blocks = block_input(raw), by_block(raw)
            motor, sampled = zeros(K, 2, Eb, n, match.act_dim), zeros(K, 2, Eb, n, args.act_dim)
            with torch.no_grad():
                for kind, (ks, ss) in groups.items():
                    if kind == LEARNER:
                        dist = learner.agent.dist(x[ks, ss])
                        a = dist.sample()
                        sampled[ks, ss] = a
                        logp = dist.log_prob(a).sum(-1)
                        if args.actions == "macro":
                            a = macro_control(obs_blocks[ks, ss].reshape(-1, n, D), a.reshape(-1, n, 3)).reshape(len(ks), Eb, n, match.act_dim)
                        elif args.kick_trigger:
                            a = motor_command(a)
                        buf_logp[t, ks, ss], buf_value[t, ks, ss], buf_obs[t, ks, ss] = logp, learner.agent.value(x[ks, ss]), x[ks, ss]
                        buf_learner[t, ks, ss] = True
                    else:
                        a = league.team(kind)(obs_blocks[ks, ss].reshape(-1, n, D)).reshape(len(ks), Eb, n, match.act_dim)
                        buf_learner[t, ks, ss] = False
                    motor[ks, ss] = a
            buf_act[t] = sampled
            actions = motor.transpose(1, 2).reshape(E, P, match.act_dim)
            raw, reward, term, trunc, info = match.step(actions.clamp(-1, 1))
            raw = raw.nan_to_num(0.0, 0.0, 0.0)
            obs_stats.update(raw.reshape(-1, D)[:: max(1, E * P // 8192)])
            sync_mirror()
            done, final = info["done"], info["final_obs"]
            finished = done & counted
            if finished.any():  # results of finished full games, per block
                score = info["episode"]["score"].float()
                result = (score[:, 0] > score[:, 1]).float() + 0.5 * (score[:, 0] == score[:, 1]).float()
                block_score += (result * finished).reshape(K, Eb).sum(1)
                block_games += finished.reshape(K, Eb).float().sum(1)
                game_log["games"] += int(finished.sum())
                game_log["goals"] += (score.sum(1) * finished).sum().item()
                game_log["passes"] += (info["episode"]["passes"] * finished).sum().item()
            clock += 1
            expired = np.flatnonzero(clock >= period)
            if len(expired):  # games still running when their block re-draws (drills) are cut and bootstrapped
                cut = torch.zeros(K, Eb, dtype=torch.bool, device=dev)
                cut[torch.as_tensor(expired, device=dev)] = True
                cut = cut.reshape(E) & ~done
                if cut.any():
                    final = torch.where(cut[:, None, None], raw, final)
                    raw = match.reset(cut)
                    trunc, done = trunc | cut, done | cut
            discounted = discounted * args.gamma + reward
            return_stats.update(discounted.reshape(-1))
            discounted = discounted * (~done)[:, None]
            scaled = by_block((reward / (return_stats.var + 1e-8).sqrt()).clamp(-10, 10))
            buf_done[t] = done.reshape(K, Eb).float()
            if trunc.any():  # bootstrap time-limited games with the value of their final state
                final_x, cut_mask = block_input(final), by_block(trunc[:, None].expand(E, P).float())
                with torch.no_grad():
                    ks, ss = groups[LEARNER]
                    scaled[ks, ss] += args.gamma * learner.agent.value(final_x[ks, ss]) * cut_mask[ks, ss]
            for k in expired:
                kind = league.side1[k]
                if block_games[k] > 0:
                    score = (block_score[k] / block_games[k]).item()
                    acc = results.setdefault("self" if kind == LEARNER else kind[0], [0.0, 0])
                    acc[0], acc[1] = acc[0] + score, acc[1] + 1
                    league.record(k, score)
                block_score[k], block_games[k], clock[k] = 0, 0, 0
                league.draw(k)
                draw_length(k)
            if len(expired):
                groups = league.groups()
            buf_reward[t] = scaled
        step += E * T

        with torch.no_grad():
            x = block_input(raw)
            next_value = zeros(K, 2, Eb, n)
            ks, ss = groups[LEARNER]
            next_value[ks, ss] = learner.agent.value(x[ks, ss])
            adv, returns = gae(buf_reward, buf_value, buf_done, next_value, args.gamma, args.gae_lambda)
        # a change of opponent inside the rollout happens only at a game end, where the done flag already cuts GAE
        m = {"charts/SPS": (step - step0) / (time.time() - start), "charts/snapshots": len(league.snapshots)}
        if teacher:
            m.update(teacher.update())
        m["charts/nan_resets"], m["charts/skipped_steps"] = match.nan_resets.item(), learner.skipped
        mine = buf_learner
        out = learner.update(buf_obs[mine].reshape(-1, din), buf_act[mine].reshape(-1, args.act_dim), buf_logp[mine].reshape(-1),
                             adv[mine].reshape(-1), returns[mine].reshape(-1), train_actor=step >= step0 + args.critic_warmup)
        m.update({f"main/{k}": v for k, v in out.items()})
        for kind, (total, games) in results.items():
            m[f"main/score_vs_{kind}"] = total / games
        if game_log["games"]:
            m.update({"train/goals": game_log["goals"] / game_log["games"], "train/passes": game_log["passes"] / game_log["games"]})
        results, game_log = {}, {"games": 0, "goals": 0.0, "passes": 0.0}

        if it % args.snapshot_every == 0:
            snapshot(step)
        if league.snapshots:
            m.update({f"scripted/{s}": v for s, v in league.scripted_score.items()})
            m["charts/snapshot_score_min"] = min(s["score"] for s in league.snapshots)
        if it % args.eval_every == 0:
            if args.eval_reference and reference is None:
                reference = torch.load(args.eval_reference, weights_only=False)
                if reference["team_size"] != n:
                    print(f"--eval-reference plays {reference['team_size']}v{reference['team_size']}: not evaluated against")
                    args.eval_reference, reference = "", None
            score = evaluate(args, checkpoint(), m, dev, eval_rules, step, it, len(league.snapshots), reference)
            logger.save({**checkpoint(), "step": step, "league": league_members()}, "model.pt")
            if score > best:
                best = score
                logger.save({**checkpoint(), "step": step, "eval_score": score}, "best.pt")
        logger.log(m, step)
    logger.save({**checkpoint(), "step": step, "league": league_members()}, "model.pt")
    logger.close()


def evaluate(args, ck, m, dev, rules, step, it, snapshots, reference=None) -> float:
    """Full-length deterministic-seed games against each scripted --eval-opponents team and the fixed --eval-reference
    team, plus games against random play and itself; logs, prints, and returns the mean score against the scripted teams."""
    me, n, T, G = team_from_checkpoint(ck, dev), args.team_size, args.eval_game_time, args.eval_games
    scripted = [s for s in args.eval_opponents.split(",") if s]
    evals = {"random": play_games(me, random_team, n, games=64, device=dev, seed=1, rules=rules),
             "self": play_games(me, me, n, games=64, game_time=T, device=dev, seed=4, rules=rules, metrics=True)}
    for i, opp in enumerate(scripted):
        evals[opp] = play_games(me, team_factory(opp), n, games=G, game_time=T, device=dev, seed=10 + i, rules=rules, metrics=True)
    if reference is not None:
        evals["reference"] = play_games(me, team_from_checkpoint(reference, dev), n, games=G, game_time=T, device=dev,
                                        seed=20, rules=rules)
    for opp, r in evals.items():
        m.update({f"eval/{opp}_{k}": v for k, v in r.items()})
    mean = sum(evals[o]["score"] for o in scripted) / max(1, len(scripted))
    m["eval/scripted_mean_score"] = mean
    vs = " ".join(f"{o} {evals[o]['score']:.3f}" for o in scripted + ["reference"] * (reference is not None))
    goals = lambda k: sum(evals[o][k] for o in scripted) / max(1, len(scripted))
    print(f"it {it} step {step / 1e6:.0f}M sps {m['charts/SPS']:.0f} | {T:.0f}s games: {vs} | scripted mean {mean:.3f} "
          f"goals {goals('goals_for'):.2f}-{goals('goals_against'):.2f} | vs random {evals['random']['score']:.2f} | "
          f"choice entropy {m.get('main/choice_entropy', 0):.3f} | snapshots {snapshots} | "
          + " ".join(f"{k.split('/')[1]}={v:.2f}" for k, v in m.items() if "score_vs_" in k), flush=True)
    return mean
