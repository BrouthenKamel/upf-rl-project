"""GPU self-play league on the batched env: one shared-parameter PPO learner, full games, a PFSP opponent pool,
training-only bots and drills.

The games are split into blocks. A block's games start together and last --game-time (play restarts at kickoff
after a goal), so when they end its two sides are re-drawn together. Side 0 of a block is always the learner; side 1
is the learner itself (--p-self: self-play, both sides are data), a scripted bot (--p-bot) or a frozen snapshot of
the pool, picked by prioritized fictitious self-play (--pfsp).

python -m marl.train --team-size 4 --run-name league4 --hours 1   (the final recipe: docs/kb/training.md)
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from env.batched import BatchedMatch
from marl.curriculum import Teacher, add_drill_args
from marl.eval.suite import bot
from marl.gpu_eval import add_rule_args, fit, graphed, play_games, random_team, rules_from, torch_team
from env.environment import PLAYER_FEATURES
from gameai.macro import GEO_DIM, controller, geo_features
from marl.nets import MAX_PLAYERS, EntityAgent, HighAgent, Mirror, high_out_dim, high_out_sign, split_heads, widen
from marl.transfer import grow
from rl.common.logger import Logger, seed_everything
from rl.common.nets import Agent


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--team-size", type=int, default=3)
    p.add_argument("--run-name", default="league")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--total-steps", type=float, default=1e12)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--blocks", type=int, default=32)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--game-time", type=float, default=60.0)
    p.add_argument("--first-goal", action="store_true", help="episodes end at the first goal (the old setup); opponents "
                   "are still re-drawn every --game-time")
    p.add_argument("--episode-time", type=float, default=40.0, help="episode limit with --first-goal")
    p.add_argument("--p-random", type=float, default=0.3, help="games starting from random positions instead of a kickoff")
    p.add_argument("--arch", default="mlp", choices=["mlp", "entity"])
    p.add_argument("--mirror", action="store_true", help="exactly left-right symmetric actor and critic (mlp)")
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256], help="mlp")
    p.add_argument("--width", type=int, default=128, help="entity")
    p.add_argument("--layers", type=int, default=1, help="entity")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.0, help="--actions high: entropy bonus on the choice distribution")
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=65536)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--log-std-init", type=float, default=-0.5)
    p.add_argument("--min-log-std", type=float, default=-1.6)
    p.add_argument("--proximity", type=float, default=1.0)
    p.add_argument("--progress", type=float, default=5.0)
    p.add_argument("--spacing", type=float, default=0.0)
    p.add_argument("--keeper-shaping", type=float, default=0.0, help="keeper positioning potential (annealed with shaping)")
    p.add_argument("--pass-reward", type=float, default=0.0, help="team reward per completed 5 m pass (annealed with shaping)")
    p.add_argument("--possession-shaping", type=float, default=0.0, help="potential: +-w (0.5 + ball progress) while ours / theirs carries the ball")
    p.add_argument("--touch-reward", type=float, default=0.0, help="team reward when a field player new to the possession receives a pass")
    p.add_argument("--eval-ref", default="pro_direct", help="evaluation bot with full metrics in the log line")
    p.add_argument("--eval-bot", default="pro_possession", help="second evaluation bot")
    p.add_argument("--actions", default="low", choices=["low", "high"], help="low: continuous move and kick commands; "
                   "high: football actions (move, get ball, dribble, shoot, pass to a teammate) run by gameai.macro")
    p.add_argument("--shot", default="scripted", choices=["scripted", "learned", "residual"], help="--actions high: SHOOT aims at "
                   "the bots' best goal-mouth point at power 0.85, or where the policy says (ty: along the mouth, tx: power)")
    p.add_argument("--obs-features", default="none", choices=["none", "geo"], help="geo: append gameai.macro.geo_features "
                   "(own shot chance, pass chance per teammate, pressure, time to the ball) to each player's input")
    p.add_argument("--heads", type=int, default=1, choices=[1, 3], help="--actions high: one (tx, ty) mean shared by "
                   "the directed choices, or one each for move, dribble and shoot")
    p.add_argument("--shot-shaping", type=float, default=0.0, help="on-target potential: +w while the ball rolls into the attacked goal mouth")
    p.add_argument("--anneal-shaping", type=float, default=0.0, help="env steps over which shaping decays to --shaping-floor")
    p.add_argument("--shaping-floor", type=float, default=0.0)
    p.add_argument("--p-self", type=float, default=0.5)
    p.add_argument("--pfsp", default="hard", choices=["hard", "uniform", "recent"])
    p.add_argument("--pool-max", type=int, default=0, help="keep at most this many pool opponents (0: no cap); a new "
                   "snapshot replaces the oldest in place (each one holds CUDA graphs: an 8 GB GPU spills past ~12)")
    p.add_argument("--no-pool-graphs", action="store_true", help="pool opponents run eagerly, not from CUDA graphs: "
                   "they meet ever new batch sizes, and their graphs fill an 8 GB GPU in long runs (> 1 h)")
    p.add_argument("--pool-window", type=int, default=30, help="for --pfsp recent")
    p.add_argument("--bots", default="", help="comma-separated training bots from gameai.batched_bots")
    p.add_argument("--p-bot", type=float, default=0.0)
    p.add_argument("--snapshot-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-games", type=int, default=256)
    p.add_argument("--init", default=None)
    p.add_argument("--critic-warmup", type=float, default=0.0, help="env steps after --init during which only the critic "
                   "learns (re-fits values and return scale before the policy moves)")
    p.add_argument("--init-pool", type=int, default=16, help="--init: newest snapshots of the init run's pool/ to start the pool with")
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                   help="bf16 network passes in the PPO update (cuda); log-probs, ratios and losses stay fp32")
    p.add_argument("--continue-step", action="store_true", help="with --init: continue the step counter of the checkpoint (resumed legs plot as one curve)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="torch.compile the env step and the PPO loss (cuda; about 3 min to build)")
    p.add_argument("--shaping-gamma", type=float, default=None, help="shaping discount (default --gamma: potential-based shaping, policy-invariant)")
    add_rule_args(p)
    add_drill_args(p)
    args = p.parse_args(argv)
    args.shaping_gamma = args.gamma if args.shaping_gamma is None else args.shaping_gamma
    args.act_dim = 3 if args.actions == "high" else 5 + (rules_from(args).get("pass_assist", 0) > 0)
    return args


def _cpu(x):
    """A (nested) state dict with its tensors on the CPU."""
    if isinstance(x, dict):
        return {k: _cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu(v) for v in x)
    return x.detach().cpu().clone() if torch.is_tensor(x) else x


class RMS:
    def __init__(self, shape, dev):
        self.mean, self.var, self.count = torch.zeros(shape, device=dev), torch.ones(shape, device=dev), 1e-4

    def update(self, x):
        n, bm, bv = x.shape[0], x.mean(0), x.var(0)
        d, tot = bm - self.mean, self.count + n
        self.mean = self.mean + d * n / tot
        self.var = (self.var * self.count + bv * n + d ** 2 * self.count * n / tot) / tot
        self.count = tot


class Learner:
    def __init__(self, name, args, din, dev):
        self.name, self.args = name, args
        if args.actions == "high":
            assert args.arch == "mlp", "--actions high: mlp actor"
            self.agent = HighAgent(din, args.hidden, args.team_size, args.log_std_init, args.shot != "scripted", args.heads)
            if args.mirror:
                self.agent.actor = Mirror(self.agent.actor, din, high_out_dim(args.team_size, args.heads))
                self.agent.critic = Mirror(self.agent.critic, din, 1)
            self.agent = self.agent.to(dev)
        elif args.arch == "entity":
            self.agent = EntityAgent(args.act_dim, args.log_std_init, width=args.width, layers=args.layers, extra_dim=args.extra_dim).to(dev)
        else:
            A = args.act_dim
            self.agent = Agent(din, A, args.hidden, args.log_std_init)
            if args.mirror:
                self.agent.actor, self.agent.critic = Mirror(self.agent.actor, din, A), Mirror(self.agent.critic, din, 1)
            self.agent = self.agent.to(dev)
        self.opt = self._adam()
        self.skipped = 0
        cuda = next(self.agent.parameters()).is_cuda
        self.amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16 and cuda)
        self.loss = torch.compile(self._loss, dynamic=True) if args.compile and cuda else self._loss

    def _adam(self):
        fused = next(self.agent.parameters()).is_cuda
        return torch.optim.Adam(self.agent.parameters(), lr=self.args.lr, eps=1e-5, fused=fused)

    def _loss(self, obs, act, logp, adv, ret):
        a = self.args
        with self.amp:
            d, value = self.agent.dist(obs), self.agent.value(obs)
        logratio = (d.log_prob(act).sum(-1) - logp).clamp(-20, 20)
        ratio = logratio.exp()
        mu = adv.mean()
        adv = (adv - mu) / (((adv - mu) ** 2).mean().sqrt() + 1e-8)
        pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - a.clip_coef, 1 + a.clip_coef)).mean()
        v = 0.5 * ((value.float() - ret) ** 2).mean()
        if a.ent_coef and a.actions == "high":
            lp = torch.log_softmax(d.logits, -1)
            pg = pg - a.ent_coef * (-(lp.exp() * lp).sum(-1)).mean()
        kl, clip = ((ratio - 1) - logratio).mean(), (((ratio - 1).abs() > a.clip_coef).float()).mean()
        return pg + a.vf_coef * v, torch.stack([pg, v, kl, clip]).detach()

    def update(self, obs, act, logp, adv, ret, train_actor=True):
        a, stats = self.args, []
        for _ in range(a.update_epochs):
            perm = torch.randperm(len(obs), device=obs.device)
            for s in range(0, len(obs), a.minibatch_size):
                i = perm[s : s + a.minibatch_size]
                loss, st = self.loss(obs[i], act[i], logp[i], adv[i], ret[i])
                self.opt.zero_grad()
                loss.backward()
                if not train_actor:  # critic warm-up: Adam skips parameters without gradients
                    for q in [*self.agent.actor.parameters(), self.agent.log_std]:
                        q.grad = None
                gn = nn.utils.clip_grad_norm_(self.agent.parameters(), a.max_grad_norm)
                if not torch.isfinite(gn):  # guard: drop a non-finite step instead of poisoning the weights
                    self.skipped += 1
                    continue
                self.opt.step()
                self.agent.log_std.data.clamp_(min=a.min_log_std)
                stats.append(st)
        s = torch.stack(stats).mean(0).tolist() if stats else [0.0] * 4
        return {"policy": s[0], "value": s[1], "approx_kl": s[2], "clipfrac": s[3],
                "action_std": self.agent.log_std.clamp(-5, 1).exp().mean().item()}


class League:
    """The learner, the frozen pool, the bots, and the per-block choice of side 1's controller."""

    def __init__(self, args, din, dev, bm):
        self.args, self.dev = args, dev
        self.learner = Learner("main", args, din, dev)
        self.pool = []  # dicts: name, step, fn, score (EMA of the learner's score against this entry)
        self.bots = {}
        if args.bots:
            from gameai.batched_bots import BOTS, TRAIN_BOTS
            names = args.bots.split(",")
            ok = set(TRAIN_BOTS) | {"pro_shooter"}  # pro_shooter: a training-only opponent
            assert set(names) <= ok, f"held-out or unknown bots: {set(names) - ok}"
            self.bots = {b: graphed(BOTS[b](bm)) for b in names}
        self.bot_score = {b: 0.5 for b in self.bots}  # EMA of the learner's score against each bot, for PFSP
        self.side1 = [None] * args.blocks  # ("learner",) | ("pool", j) | ("bot", name)

    def pfsp(self, scores):
        if self.args.pfsp == "uniform":
            w = np.ones(len(scores))
        elif self.args.pfsp == "recent":
            w = np.zeros(len(scores))
            w[-self.args.pool_window:] = 1
        else:  # hard: favour opponents the learner does not beat yet (AlphaStar f_hard)
            w = (1 - np.asarray(scores)) ** 2 + 1e-3
        return np.random.choice(len(scores), p=w / w.sum())

    def draw(self, k):
        a, u = self.args, np.random.rand()
        if not self.pool or u < a.p_self:
            self.side1[k] = ("learner",)
        elif self.bots and u < a.p_self + a.p_bot:
            names = list(self.bots)
            self.side1[k] = ("bot", names[self.pfsp([self.bot_score[b] for b in names])])
        else:
            self.side1[k] = ("pool", self.pfsp([p["score"] for p in self.pool]))

    def controllers(self):
        """{controller: (blocks, sides)} with sides 0/1, for gathering observations."""
        groups = {}
        for k in range(self.args.blocks):
            for side, c in ((0, ("learner",)), (1, self.side1[k])):
                groups.setdefault(c, ([], []))
                groups[c][0].append(k), groups[c][1].append(side)
        return {c: (torch.tensor(ks, device=self.dev), torch.tensor(ss, device=self.dev)) for c, (ks, ss) in groups.items()}


def main(argv=None):
    args = parse(argv)
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.distributions.Distribution.set_default_validate_args(False)  # validation syncs the GPU every call
    dev = torch.device(args.device)
    n, E, K, T = args.team_size, args.num_envs, args.blocks, args.num_steps
    Eb = E // K
    assert Eb * K == E
    bm = BatchedMatch(n, E, dev, max_game_time=args.episode_time if args.first_goal else args.game_time,
                      terminate_on_goal=args.first_goal, p_random=args.p_random,
                      reward_weights={"ball_proximity": args.proximity, "ball_progress": args.progress, "spacing": args.spacing,
                                      "keeper": args.keeper_shaping, "pass": args.pass_reward, "shot": args.shot_shaping,
                                      "possession": args.possession_shaping, "touch": args.touch_reward, "gamma": args.shaping_gamma},
                      rules=rules_from(args))
    eval_rules = bm.rules
    teacher = None
    if args.drills and args.p_drill > 0:
        from env.scenarios import TASKS
        names = list(TASKS) if args.drills == "all" else args.drills.split(",")
        teacher = Teacher(bm, names, args.drill_bank, args.teacher, seed=args.seed)
        bm.drill.copy_((torch.arange(E, device=dev) % Eb) < round(args.p_drill * Eb))  # the first games of each block
        teacher.assign()
    if dev.type == "cuda":
        bm.capture(compile=args.compile)
    base_shaping, base_events = bm.shaping.clone(), bm.events.clone()
    D, P = bm.obs_dim, bm.P
    entity = args.arch == "entity"
    assert not (entity and args.mirror), "--mirror: mlp only"
    args.extra_dim = D - 2 * n * PLAYER_FEATURES - 4
    geo = args.obs_features == "geo"
    din = D + (MAX_PLAYERS if entity else n) + (GEO_DIM(n) if geo else 0)
    ids = torch.eye(n, MAX_PLAYERS if entity else n, device=dev)
    league = League(args, din, dev, bm)
    learner = league.learner
    high_ctrl = controller(bm, args.shot) if args.actions == "high" else None
    obs_rms, ret_rms = RMS((D,), dev), RMS((), dev)
    step0 = 0
    if args.init:
        ck = torch.load(args.init, weights_only=False)
        step0 = ck.get("step", 0) if args.continue_step else 0
        ck = grow(ck, n) if ck["team_size"] != n and not entity else ck  # entity nets play any size as they are
        if args.actions == "high" and ck.get("heads", 1) < args.heads:  # one mean per directed choice, each starting as the old one
            ck = {**ck, "actor": split_heads(ck["actor"], args.heads, zero_shot=args.shot == "residual"), "heads": args.heads}
            ck.pop("opt", None)
        if ck["obs_dim"] < din:  # new input features: zero weights, so the warm-started nets compute what they did
            ck = {**ck, **{k: widen(ck[k], ck["obs_dim"], din) for k in ("actor", "critic")}, "obs_dim": din}
            ck.pop("opt", None)
        learner.agent.actor.load_state_dict(ck["actor"])
        learner.agent.log_std.data.copy_(ck["log_std"])
        if "critic" in ck:
            learner.agent.critic.load_state_dict(ck["critic"])
        if not entity:
            obs_rms.mean, obs_rms.var = (torch.as_tensor(ck["obs_rms"][k], dtype=torch.float32, device=dev) for k in ("mean", "var"))
            obs_rms.count = min(ck["obs_rms"]["count"], 1e5)
        if "ret_rms" in ck:  # full-state resume: the critic's return scale and Adam's moments carry over
            ret_rms.mean, ret_rms.var = (torch.as_tensor(ck["ret_rms"][k], dtype=torch.float32, device=dev) for k in ("mean", "var"))
            ret_rms.count = min(ck["ret_rms"]["count"], 1e5)
        if "opt" in ck and ck["team_size"] == n:
            try:
                learner.opt.load_state_dict(ck["opt"])
            except (ValueError, KeyError, RuntimeError) as e:
                print(f"--init: optimizer state not restored ({e})")
    logger = Logger("marl", args.run_name, args)
    (logger.dir / "pool").mkdir(exist_ok=True)

    def checkpoint():
        ag = learner.agent
        return {"actor": copy.deepcopy(ag.actor).cpu().state_dict(), "critic": copy.deepcopy(ag.critic).cpu().state_dict(),
                "log_std": ag.log_std.detach().cpu().clone(), "opt": _cpu(learner.opt.state_dict()),
                "ret_rms": {"mean": float(ret_rms.mean), "var": float(ret_rms.var), "count": float(ret_rms.count)},
                "obs_rms": {"mean": obs_rms.mean.cpu().numpy().astype(np.float64), "var": obs_rms.var.cpu().numpy().astype(np.float64),
                            "count": float(obs_rms.count)},
                "obs_dim": din, "act_dim": args.act_dim, "actions": args.actions, "shot": args.shot, "heads": args.heads,
                "obs_features": args.obs_features, "out_dim": high_out_dim(n, args.heads) if args.actions == "high" else args.act_dim,
                "hidden": args.hidden, "team_size": n, "agent_ids": True, "rules": eval_rules, "arch": args.arch, "mirror": args.mirror,
                **({"net": {"width": args.width, "layers": args.layers, "extra_dim": args.extra_dim}} if entity else {})}

    def pool_fn(ck):
        fn = torch_team(ck, dev, bm=bm)
        return fn if args.no_pool_graphs else graphed(fn)

    def add_pool(entry):  # in place past --pool-max, so the blocks' pool indices stay valid
        if args.pool_max and len(league.pool) >= args.pool_max:
            league.pool[min(range(len(league.pool)), key=lambda i: league.pool[i]["step"])] = entry
        else:
            league.pool.append(entry)

    def snapshot(step):
        ck = checkpoint()
        torch.save(ck, logger.dir / "pool" / f"snap_{step:011d}.pt")
        add_pool({"name": f"main_{step:011d}", "step": step, "fn": pool_fn(ck), "score": 0.5})

    def norm(raw):  # (..., n, D) -> network input (..., n, din)
        x = raw if entity else ((raw - obs_rms.mean) / (obs_rms.var + 1e-8).sqrt()).nan_to_num(0.0).clamp(-10, 10)
        x = torch.cat([x, ids.expand(*raw.shape[:-1], ids.shape[1])], -1)
        if geo:
            x = torch.cat([x, geo_features(bm, raw.reshape(-1, n, D)).reshape(*raw.shape[:-1], -1)], -1)
        return x

    def view(x):  # (E, P, ...) -> (K, 2, Eb, n, ...)
        return x.reshape(K, Eb, 2, n, *x.shape[2:]).transpose(1, 2)

    z = lambda *s: torch.zeros(*s, device=dev)
    b_obs, b_act = z(T, K, 2, Eb, n, din), z(T, K, 2, Eb, n, args.act_dim)
    b_logp, b_val, b_rew = z(T, K, 2, Eb, n), z(T, K, 2, Eb, n), z(T, K, 2, Eb, n)
    b_done = z(T, K, Eb)
    b_own = torch.zeros((T, K, 2), dtype=torch.bool, device=dev)  # the learner played this side

    raw = bm.reset()
    period = round(args.game_time / bm.dt)  # steps a block keeps its opponents: one full game
    clock = np.arange(K) * (period // K)  # staggered, so blocks re-draw at different times
    if not args.first_goal:
        bm.time.copy_((torch.as_tensor(clock, device=dev).repeat_interleave(Eb) * bm.dt).to(bm.time.dtype))
    obs_rms.update(raw.reshape(-1, D))
    flip_obs, flip_act = bm.mirror_signs()
    flip_obs = torch.cat([flip_obs.float(), torch.ones(din - D, device=dev)])
    out_sign = high_out_sign(n, dev, args.heads) if args.actions == "high" else flip_act.float()

    def sync():  # the mirror acts on normalised inputs: it follows the running statistics
        std = (obs_rms.var + 1e-8).sqrt()
        mean, std = torch.cat([obs_rms.mean, z(din - D)]), torch.cat([std, torch.ones(din - D, device=dev)])
        for net, out in ((learner.agent.actor, out_sign), (learner.agent.critic, None)):
            if isinstance(net, Mirror):
                net.in_sign.copy_(flip_obs)
                net.in_shift.copy_((flip_obs - 1) * mean / std)
                if out is not None:
                    net.out_sign.copy_(out)
    sync()
    if args.init and args.init_pool:  # the init run's opponents, so the league keeps its diversity
        for f in sorted((Path(args.init).parent / "pool").glob("snap_*.pt"))[-args.init_pool:]:
            add_pool({"name": f"init_{f.stem}", "step": -1, "score": 0.5, "fn": pool_fn(torch.load(f, weights_only=False))})
    snapshot(0)
    for k in range(K):
        league.draw(k)
    groups = league.controllers()
    ret = z(E, P)
    blk_res, blk_games = z(K), z(K)
    step, it, start = step0, 0, time.time()
    log_games = {"games": 0, "goals": 0.0, "passes": 0.0}
    results = {}  # opponent kind -> [score sum, block periods]

    full = ~bm.drill if teacher else torch.ones(E, dtype=torch.bool, device=dev)  # games that count for results
    while step < args.total_steps and time.time() - start < 3600 * args.hours:
        it += 1
        if teacher:
            if it % 50 == 0:
                teacher.refresh_bank()
            teacher.assign()
        if args.anneal_shaping:
            f = max(args.shaping_floor, 1 - step / args.anneal_shaping)
            bm.shaping.copy_(base_shaping * f)
            bm.events.copy_(base_events * f)
        for t in range(T):
            x6, r6 = view(norm(raw.reshape(E, 2, n, D)).reshape(E, P, din)), view(raw)
            act6, actL = z(K, 2, Eb, n, bm.act_dim), z(K, 2, Eb, n, args.act_dim)
            with torch.no_grad():
                for c, (ks, ss) in groups.items():
                    if c[0] == "learner":
                        ag = learner.agent
                        d = ag.dist(x6[ks, ss])
                        a = d.sample()
                        actL[ks, ss] = a
                        lp = d.log_prob(a).sum(-1)
                        if args.actions == "high":
                            a = fit(high_ctrl(r6[ks, ss].reshape(-1, n, D), a.reshape(-1, n, 3)), bm.act_dim).reshape(len(ks), Eb, n, bm.act_dim)
                        b_logp[t, ks, ss], b_val[t, ks, ss], b_obs[t, ks, ss] = lp, ag.value(x6[ks, ss]), x6[ks, ss]
                        b_own[t, ks, ss] = True
                    else:
                        fn = league.pool[c[1]]["fn"] if c[0] == "pool" else league.bots[c[1]]
                        a = fit(fn(r6[ks, ss].reshape(-1, n, D)), bm.act_dim).reshape(len(ks), Eb, n, bm.act_dim)
                        b_own[t, ks, ss] = False
                    act6[ks, ss] = a
            b_act[t] = actL
            actions = act6.transpose(1, 2).reshape(E, P, bm.act_dim)
            raw, rew, term, trunc, info = bm.step(actions.clamp(-1, 1))
            raw = raw.nan_to_num(0.0, 0.0, 0.0)
            obs_rms.update(raw.reshape(-1, D)[:: max(1, E * P // 8192)])
            sync()
            done, final = info["done"], info["final_obs"]
            done_full = done & full
            if done_full.any():  # results of finished full games, per block
                sc = info["episode"]["score"].float()
                res = (sc[:, 0] > sc[:, 1]).float() + 0.5 * (sc[:, 0] == sc[:, 1]).float()
                blk_res += (res * done_full).reshape(K, Eb).sum(1)
                blk_games += done_full.reshape(K, Eb).float().sum(1)
                log_games["games"] += int(done_full.sum())
                log_games["goals"] += (sc.sum(1) * done_full).sum().item()
                log_games["passes"] += (info["episode"]["passes"] * done_full).sum().item()
            clock += 1
            expired = np.flatnonzero(clock >= period)
            if len(expired):  # games still running when a block re-draws (first-goal mode) are cut and bootstrapped
                cut = torch.zeros(K, Eb, dtype=torch.bool, device=dev)
                cut[torch.as_tensor(expired, device=dev)] = True
                cut = cut.reshape(E) & ~done
                if cut.any():
                    final = torch.where(cut[:, None, None], raw, final)
                    raw = bm.reset(cut)
                    trunc, done = trunc | cut, done | cut
            ret = ret * args.gamma + rew
            ret_rms.update(ret.reshape(-1))
            ret = ret * (~done)[:, None]
            r6 = view((rew / (ret_rms.var + 1e-8).sqrt()).clamp(-10, 10))
            b_done[t] = done.reshape(K, Eb).float()
            if trunc.any():  # bootstrap time-limited games with the value of their final state
                fx6, tr6 = view(norm(final.reshape(E, 2, n, D)).reshape(E, P, din)), view(trunc[:, None].expand(E, P).float())
                with torch.no_grad():
                    for c, (ks, ss) in groups.items():
                        if c[0] == "learner":
                            r6[ks, ss] += args.gamma * learner.agent.value(fx6[ks, ss]) * tr6[ks, ss]
            for k in expired:
                c = league.side1[k]
                if blk_games[k] > 0:
                    res = (blk_res[k] / blk_games[k]).item()
                    acc = results.setdefault("self" if c[0] == "learner" else c[0], [0.0, 0])
                    acc[0], acc[1] = acc[0] + res, acc[1] + 1
                    if c[0] == "bot":
                        league.bot_score[c[1]] = 0.7 * league.bot_score[c[1]] + 0.3 * res
                    if c[0] == "pool":
                        league.pool[c[1]]["score"] = 0.7 * league.pool[c[1]]["score"] + 0.3 * res
                blk_res[k], blk_games[k], clock[k] = 0, 0, 0
                league.draw(k)
            if len(expired):
                groups = league.controllers()
            b_rew[t] = r6
        step += E * T

        with torch.no_grad():
            x6 = view(norm(raw.reshape(E, 2, n, D)).reshape(E, P, din))
            next_val = z(K, 2, Eb, n)
            for c, (ks, ss) in groups.items():
                if c[0] == "learner":
                    next_val[ks, ss] = learner.agent.value(x6[ks, ss])
            adv, last = torch.zeros_like(b_rew), 0
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else b_val[t + 1]
                nd = (1 - b_done[t])[:, None, :, None]
                delta = b_rew[t] + args.gamma * nv * nd - b_val[t]
                last = adv[t] = delta + args.gamma * args.gae_lambda * nd * last
            rets = adv + b_val
        # a change of opponent inside the rollout happens only at a game end, where the done flag already cuts GAE
        m = {"charts/SPS": (step - step0) / (time.time() - start), "charts/pool": len(league.pool)}
        if teacher:
            m.update(teacher.update())
        m["charts/nan_resets"], m["charts/skipped_steps"] = bm.nan_resets.item(), learner.skipped
        sel = b_own
        out = learner.update(b_obs[sel].reshape(-1, din), b_act[sel].reshape(-1, args.act_dim), b_logp[sel].reshape(-1),
                             adv[sel].reshape(-1), rets[sel].reshape(-1), train_actor=step >= step0 + args.critic_warmup)
        m.update({f"main/{k}": v for k, v in out.items()})
        for kind, (s_, g) in results.items():
            m[f"main/score_vs_{kind}"] = s_ / g
        if log_games["games"]:
            m.update({"train/goals": log_games["goals"] / log_games["games"], "train/passes": log_games["passes"] / log_games["games"]})
        results, log_games = {}, {"games": 0, "goals": 0.0, "passes": 0.0}

        if it % args.snapshot_every == 0:
            snapshot(step)
        if league.pool:
            m.update({f"bots/{b}": v for b, v in league.bot_score.items()})
            m["charts/pool_score_min"] = min(p["score"] for p in league.pool)
        if it % args.eval_every == 0:
            me = torch_team(checkpoint(), dev)
            evals = {"random": play_games(me, random_team, n, games=64, device=dev, seed=1, rules=eval_rules)}
            evals[args.eval_ref] = play_games(me, bot(args.eval_ref), n, games=args.eval_games, device=dev, seed=2, rules=eval_rules,
                                              metrics=True)
            evals["self"] = play_games(me, me, n, games=64, device=dev, seed=4, rules=eval_rules, metrics=True)
            evals[args.eval_bot] = play_games(me, bot(args.eval_bot), n, games=args.eval_games, device=dev, seed=3, rules=eval_rules,
                                              metrics=True)
            for opp, r in evals.items():
                m.update({f"eval/{opp}_{k}": v for k, v in r.items()})
            logger.save({**checkpoint(), "step": step}, "model.pt")
            s, b = evals[args.eval_ref], evals[args.eval_bot]
            print(f"it {it} step {step / 1e6:.0f}M sps {m['charts/SPS']:.0f} | vs {args.eval_ref} {s['score']:.3f} "
                  f"(W/D/L {s['win']:.2f}/{s['draw']:.2f}/{s['loss']:.2f} goals {s['goals_for']:.2f}-{s['goals_against']:.2f} "
                  f"passes {s.get('passes', 0):.1f} spread {s.get('spread', 0):.1f}m) | vs {args.eval_bot} {b['score']:.3f} "
                  f"({b['goals_for']:.2f}-{b['goals_against']:.2f}) | vs random {evals['random']['score']:.2f} | pool {len(league.pool)} | "
                  + " ".join(f"{k.split('/')[1]}={v:.2f}" for k, v in m.items() if "score_vs_" in k), flush=True)
        logger.log(m, step)
    logger.save({**checkpoint(), "step": step}, "model.pt")
    logger.close()


if __name__ == "__main__":
    main()
