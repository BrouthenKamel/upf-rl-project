"""GPU self-play league on the batched env: shared-parameter PPO learners, full games, PFSP opponent pool,
optional exploiters and training-only bots.

The games are split into blocks. A block's games start together and last --game-time (play restarts at kickoff
after a goal), so when they end its two sides are re-drawn together. Side 0 of a block is always a learner; side 1
is that learner itself (self-play, both sides are data), a frozen pool snapshot, a bot, or another learner.
Learners:
  main  plays itself (--p-self), the pool by prioritized fictitious self-play (--pfsp) and bots (--p-bot);
  mx    main exploiters (--main-exploiters): play the live main only, join the pool and restart from the main's
        weights when they beat it (--exploiter-win) or after --exploiter-updates;
  lx    league exploiters (--league-exploiters): play the pool by PFSP, join it every --exploiter-updates.

python -m marl.train --team-size 3 --run-name league3_s0 --hours 2
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from env.batched import ANNEALED, PRESETS, RULES, BatchedMatch
from marl.curriculum import Teacher, add_drill_args
from marl.suite import bot
from marl.gpu_eval import add_rule_args, graphed, play_games, random_team, rules_from, torch_team
from env.environment import PLAYER_FEATURES
from marl.nets import HYBRID_DIM, MAX_PLAYERS, EntityAgent, GridNet, Mirror, hybrid_log_prob, hybrid_out_sign, hybrid_sample, hybrid_to_env
from marl.transfer import grow
from rl.common.logger import Logger, seed_everything
from rl.ppo.train import Agent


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
    p.add_argument("--arch", default="mlp", choices=["mlp", "entity", "grid"])
    p.add_argument("--mirror", action="store_true", help="exactly left-right symmetric actor and critic (mlp, grid)")
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256], help="mlp")
    p.add_argument("--width", type=int, default=128, help="entity")
    p.add_argument("--layers", type=int, default=1, help="entity")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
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
    p.add_argument("--win-reward", type=float, default=0.0, help="points rule, in goals: +w to the winners, -w to the losers at the final whistle")
    p.add_argument("--draw-penalty", type=float, default=0.0, help="points rule, in goals: -d to both teams at a draw (3-1-0: d > 0)")
    p.add_argument("--support-shaping", type=float, default=0.0, help="potential: share of open passing options while holding the ball")
    p.add_argument("--xt-shaping", type=float, default=0.0, help="possession-aware threat potential (weight on --xt-table, reward units)")
    p.add_argument("--xt-table", default=None, help=".npy (7 states, x bins, |y| bins) of state values in reward units")
    p.add_argument("--anneal-to", default=None, help="rules curriculum: preset the annealed rules (goal width, keeper dive, "
                   "smother) move to from --rules; evaluation always uses it")
    p.add_argument("--alpha-start", type=float, default=100e6, help="env steps at which the rules start moving")
    p.add_argument("--alpha-end", type=float, default=600e6, help="env steps at which the rules reach --anneal-to (ungated)")
    p.add_argument("--alpha-gate", type=float, default=0.0, help="the rules move only while training games average at least "
                   "this many goals")
    p.add_argument("--alpha-force", type=float, default=800e6, help="env steps by which the rules reach --anneal-to regardless")
    p.add_argument("--eval-bot", default="tactical", help="second held-out evaluation opponent (next to scripted)")
    p.add_argument("--noise-rho", type=float, default=0.0, help="AR(1) correlation of the exploration noise per step (0: iid; "
                   "0.82: about 0.5 s), so holding the ball and committing to kicks are both explored")
    p.add_argument("--hybrid-kick", type=float, default=0.0, help="kick as a Bernoulli decision with this initial per-step "
                   "probability when the ball is in reach (expected hold 1/p steps); 0: kick power > 0 kicks")
    p.add_argument("--kick-bias", type=float, default=None, help="initial kick-power mean: < 0 makes holding the ball the default")
    p.add_argument("--shot-shaping", type=float, default=0.0, help="on-target potential: +w while the ball rolls into the attacked goal mouth")
    p.add_argument("--anneal-shaping", type=float, default=0.0, help="env steps over which shaping decays to --shaping-floor")
    p.add_argument("--shaping-floor", type=float, default=0.0)
    p.add_argument("--p-self", type=float, default=0.5)
    p.add_argument("--pfsp", default="hard", choices=["hard", "uniform", "recent"])
    p.add_argument("--pool-window", type=int, default=30, help="for --pfsp recent")
    p.add_argument("--bots", default="", help="comma-separated training bots from gameai.batched_bots")
    p.add_argument("--p-bot", type=float, default=0.0)
    p.add_argument("--main-exploiters", type=int, default=0)
    p.add_argument("--league-exploiters", type=int, default=0)
    p.add_argument("--exploiter-blocks", type=float, default=0.25, help="fraction of blocks given to each exploiter")
    p.add_argument("--exploiter-win", type=float, default=0.7)
    p.add_argument("--exploiter-updates", type=int, default=200)
    p.add_argument("--snapshot-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-games", type=int, default=256)
    p.add_argument("--init", default=None)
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
    args.act_dim = HYBRID_DIM if args.hybrid_kick else 5
    return args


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
    def __init__(self, name, role, args, din, dev):
        self.name, self.role, self.args = name, role, args
        if args.arch == "entity":
            assert not args.hybrid_kick, "hybrid kick: mlp/grid actors only"
            self.agent = EntityAgent(5, args.log_std_init, width=args.width, layers=args.layers, extra_dim=args.extra_dim).to(dev)
        else:
            A = args.act_dim
            self.agent = Agent(din, A, args.hidden, args.log_std_init)
            if args.arch == "grid":
                self.agent.actor = GridNet(din, args.team_size, args.hidden, A, 0.01)
                self.agent.critic = GridNet(din, args.team_size, args.hidden, 1, 1.0)
            if args.mirror:
                self.agent.actor, self.agent.critic = Mirror(self.agent.actor, din, A), Mirror(self.agent.critic, din, 1)
            self.agent = self.agent.to(dev)
        self.opt = self._adam()
        self.skipped = 0
        cuda = next(self.agent.parameters()).is_cuda
        self.amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16 and cuda)
        self.loss = torch.compile(self._loss, dynamic=True) if args.compile and cuda else self._loss
        self.born, self.score = 0, 0.5  # update of the last (re)start; EMA score vs its target (exploiters)

    def restart_from(self, other, it):
        self.agent.load_state_dict(other.agent.state_dict())
        self.opt = self._adam()
        self.born, self.score = it, 0.5

    def _adam(self):
        fused = next(self.agent.parameters()).is_cuda
        return torch.optim.Adam(self.agent.parameters(), lr=self.args.lr, eps=1e-5, fused=fused)

    def _loss(self, obs, act, logp, adv, ret, mask):
        a = self.args
        with self.amp:
            d, value = self.agent.dist(obs), self.agent.value(obs)
        new = hybrid_log_prob(d, act, mask) if a.hybrid_kick else d.log_prob(act).sum(-1)
        logratio = (new - logp).clamp(-20, 20)
        ratio = logratio.exp()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - a.clip_coef, 1 + a.clip_coef)).mean()
        v = 0.5 * ((value.float() - ret) ** 2).mean()
        kl, clip = ((ratio - 1) - logratio).mean(), ((ratio - 1).abs() > a.clip_coef).float().mean()
        return pg + a.vf_coef * v, torch.stack([pg, v, kl, clip]).detach()

    def update(self, obs, act, logp, adv, ret, mask):
        a, stats = self.args, []
        for _ in range(a.update_epochs):
            perm = torch.randperm(len(obs), device=obs.device)
            for s in range(0, len(obs), a.minibatch_size):
                i = perm[s : s + a.minibatch_size]
                loss, st = self.loss(obs[i], act[i], logp[i], adv[i], ret[i], mask[i])
                self.opt.zero_grad()
                loss.backward()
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
    """Learners, frozen pool, bots, and the per-block assignment of controllers to the two sides."""

    def __init__(self, args, din, dev, bm):
        self.args, self.dev = args, dev
        self.learners = [Learner("main", "main", args, din, dev)]
        self.learners += [Learner(f"mx{i}", "mx", args, din, dev) for i in range(args.main_exploiters)]
        self.learners += [Learner(f"lx{i}", "lx", args, din, dev) for i in range(args.league_exploiters)]
        self.pool = []  # dicts: name, step, fn, score ({learner name: EMA of its score against this entry})
        self.bots = {}
        if args.bots:
            from gameai.batched_bots import BOTS, TRAIN_BOTS
            names = args.bots.split(",")
            assert set(names) <= set(TRAIN_BOTS), f"held-out or unknown bots: {set(names) - set(TRAIN_BOTS)}"
            self.bots = {b: graphed(BOTS[b](bm)) for b in names}
        self.bot_score = {b: 0.5 for b in self.bots}  # EMA of main's score against each bot, for PFSP
        K = args.blocks
        n_x = round(args.exploiter_blocks * K)
        self.owner = np.zeros(K, int)  # learner on side 0 of each block
        for i in range(1, len(self.learners)):
            self.owner[K - i * n_x : K - (i - 1) * n_x] = i
        self.side1 = [None] * K  # ("learner", i) | ("pool", j) | ("bot", name)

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
        a, role = self.args, self.learners[self.owner[k]].role
        if role == "mx":
            self.side1[k] = ("learner", 0)
        elif role == "lx":
            self.side1[k] = ("pool", self.pfsp([p["score"].get(self.learners[self.owner[k]].name, 0.5) for p in self.pool]))
        else:
            u = np.random.rand()
            if not self.pool or u < a.p_self:
                self.side1[k] = ("learner", 0)
            elif self.bots and u < a.p_self + a.p_bot:
                names = list(self.bots)
                self.side1[k] = ("bot", names[self.pfsp([self.bot_score[b] for b in names])])
            else:
                self.side1[k] = ("pool", self.pfsp([p["score"].get("main", 0.5) for p in self.pool]))

    def controllers(self):
        """{controller: (blocks, sides)} with sides 0/1, for gathering observations."""
        groups = {}
        for k in range(self.args.blocks):
            for side, c in ((0, ("learner", self.owner[k])), (1, self.side1[k])):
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
                                      "keeper": args.keeper_shaping, "pass": args.pass_reward, "shot": args.shot_shaping, "gamma": args.shaping_gamma, "xt": args.xt_shaping, "support": args.support_shaping,
                                      "win": args.win_reward, "draw": args.draw_penalty}, rules=rules_from(args),
                      xt_table=np.load(args.xt_table) if args.xt_table else None,
                      anneal={k: PRESETS[args.anneal_to][k] for k in ANNEALED} if args.anneal_to else None)
    eval_rules = {**RULES, **PRESETS[args.anneal_to]} if args.anneal_to else bm.rules
    if args.anneal_to:
        assert eval_rules == {**bm.rules, **{k: eval_rules[k] for k in ANNEALED}}, "--anneal-to differs beyond the annealed rules"
        bm.set_alpha(0.0)
    teacher = None
    if args.drills:
        from env.scenarios import TASKS
        names = list(TASKS) if args.drills == "all" else args.drills.split(",")
        teacher = Teacher(bm, names, args.drill_bank, args.teacher, seed=args.seed)
        bm.drill.copy_((torch.arange(E, device=dev) % (E // K)) < round(args.p_drill * (E // K)))  # the first games of each block
        teacher.assign()
    if dev.type == "cuda":
        bm.capture(compile=args.compile)
    base_shaping, base_events = bm.shaping.clone(), bm.events.clone()
    D, P = bm.obs_dim, bm.P
    entity = args.arch == "entity"
    assert not (entity and args.mirror), "--mirror: mlp and grid"
    args.extra_dim = D - 2 * n * PLAYER_FEATURES - 4
    din = D + (MAX_PLAYERS if entity else n)
    ids = torch.eye(n, MAX_PLAYERS if entity else n, device=dev)
    league = League(args, din, dev, bm)
    if args.kick_bias is not None and not args.init:
        for l in league.learners:
            [m for m in l.agent.actor.modules() if isinstance(m, nn.Linear)][-1].bias.data[3] = args.kick_bias
    if args.hybrid_kick and not args.init:  # the kick decision's prior: P(kick) per step with the ball in reach
        for l in league.learners:
            [m for m in l.agent.actor.modules() if isinstance(m, nn.Linear)][-1].bias.data[3] = float(np.log(args.hybrid_kick / (1 - args.hybrid_kick)))
    main_l = league.learners[0]
    obs_rms, ret_rms = RMS((D,), dev), RMS((), dev)
    step0, alpha0 = 0, 0.0
    if args.init:
        ck = torch.load(args.init, weights_only=False)
        step0 = ck.get("step", 0) if args.continue_step else 0
        alpha0 = ck.get("alpha", 0.0) if args.continue_step else 0.0
        ck = grow(ck, n) if ck["team_size"] != n and not entity else ck  # entity nets play any size as they are
        for l in league.learners:
            l.agent.actor.load_state_dict(ck["actor"])
            l.agent.log_std.data.copy_(ck["log_std"])
            if "critic" in ck:
                l.agent.critic.load_state_dict(ck["critic"])
        if not entity:
            obs_rms.mean, obs_rms.var = (torch.as_tensor(ck["obs_rms"][k], dtype=torch.float32, device=dev) for k in ("mean", "var"))
            obs_rms.count = min(ck["obs_rms"]["count"], 1e5)
    logger = Logger("marl", args.run_name, args)
    (logger.dir / "pool").mkdir(exist_ok=True)

    def checkpoint(l):
        return {"actor": copy.deepcopy(l.agent.actor).cpu().state_dict(), "log_std": l.agent.log_std.detach().cpu().clone(),
                "obs_rms": {"mean": obs_rms.mean.cpu().numpy().astype(np.float64), "var": obs_rms.var.cpu().numpy().astype(np.float64),
                            "count": float(obs_rms.count)},
                "obs_dim": din, "act_dim": args.act_dim, "hybrid": bool(args.hybrid_kick), "hidden": args.hidden, "team_size": n, "agent_ids": True, "rules": eval_rules,
                "alpha": bm.alpha if args.anneal_to else 1.0,
                "arch": args.arch, "mirror": args.mirror, "critic": copy.deepcopy(l.agent.critic).cpu().state_dict(),
                **({"arch": "entity", "net": {"width": args.width, "layers": args.layers, "extra_dim": args.extra_dim},
                    "critic": copy.deepcopy(l.agent.critic).cpu().state_dict()} if entity else {})}

    def snapshot(l, step):
        ck = checkpoint(l)
        name = f"{l.name}_{step:011d}"
        torch.save(ck, logger.dir / "pool" / f"snap_{step:011d}.pt" if l.role == "main" else logger.dir / "pool" / f"{name}.pt")
        league.pool.append({"name": name, "step": step, "fn": graphed(torch_team(ck, dev)), "score": {}})

    def norm(raw):  # (..., n, D) -> network input (..., n, din)
        x = raw if entity else ((raw - obs_rms.mean) / (obs_rms.var + 1e-8).sqrt()).nan_to_num(0.0).clamp(-10, 10)
        return torch.cat([x, ids.expand(*raw.shape[:-1], ids.shape[1])], -1)

    def view(x):  # (E, P, ...) -> (K, 2, Eb, n, ...)
        return x.reshape(K, Eb, 2, n, *x.shape[2:]).transpose(1, 2)

    z = lambda *s, dtype=torch.float32: torch.zeros(*s, device=dev, dtype=dtype)
    b_obs, b_act, b_mask = z(T, K, 2, Eb, n, din), z(T, K, 2, Eb, n, args.act_dim), z(T, K, 2, Eb, n)
    b_logp, b_val, b_rew = z(T, K, 2, Eb, n), z(T, K, 2, Eb, n), z(T, K, 2, Eb, n)
    b_done = z(T, K, Eb)
    b_own = torch.full((T, K, 2), -1, dtype=torch.long, device=dev)

    raw = bm.reset()
    period = round(args.game_time / bm.dt)  # steps a block keeps its opponents: one full game
    clock = np.arange(K) * (period // K)  # staggered, so blocks re-draw at different times
    if not args.first_goal:
        bm.time.copy_((torch.as_tensor(clock, device=dev).repeat_interleave(Eb) * bm.dt).to(bm.time.dtype))
    obs_rms.update(raw.reshape(-1, D))
    flip_obs, flip_act = bm.mirror_signs()
    flip_obs = torch.cat([flip_obs.float(), torch.ones(din - D, device=dev)])

    def sync():  # nets that read raw positions or mirror normalised inputs follow the running statistics
        std = (obs_rms.var + 1e-8).sqrt()
        mean, std = torch.cat([obs_rms.mean, z(din - D)]), torch.cat([std, torch.ones(din - D, device=dev)])
        for l in league.learners:
            for net, out in ((l.agent.actor, hybrid_out_sign(flip_act.float()) if args.hybrid_kick else flip_act.float()), (l.agent.critic, None)):
                if isinstance(net, Mirror):
                    net.in_sign.copy_(flip_obs)
                    net.in_shift.copy_((flip_obs - 1) * mean / std)
                    if out is not None:
                        net.out_sign.copy_(out)
                    net = net.net
                if isinstance(net, GridNet):
                    net.raw_mean.copy_(mean)
                    net.raw_std.copy_(std)
    sync()
    snapshot(main_l, 0)
    for k in range(K):
        league.draw(k)
    groups = league.controllers()
    ret = z(E, P)
    blk_res, blk_games = z(K), z(K)
    step, it, start = step0, 0, time.time()
    alpha, train_goals = alpha0, None
    if args.anneal_to:
        bm.set_alpha(alpha)
    rho, eps = args.noise_rho, torch.randn(K, 2, Eb, n, args.act_dim, device=dev)
    log_games = {"games": 0, "goals": 0.0, "passes": 0.0}
    results = {}  # (learner, opponent kind) -> [score sum, block periods]

    full = ~bm.drill if teacher else torch.ones(E, dtype=torch.bool, device=dev)  # games that count for results
    while step < args.total_steps and time.time() - start < 3600 * args.hours:
        it += 1
        if teacher:
            if it % 50 == 0:
                teacher.refresh_bank()
            teacher.assign()
        if args.anneal_to:  # linear in steps, paused while training games score too little, forced by --alpha-force
            rate = 1.0 / max(args.alpha_end - args.alpha_start, 1.0)
            if step >= args.alpha_start and (train_goals or 0.0) >= args.alpha_gate:
                alpha = min(1.0, alpha + rate * E * T)
            alpha = max(alpha, min(1.0, max(0.0, (step - args.alpha_end) / max(args.alpha_force - args.alpha_end, 1.0))))
            bm.set_alpha(alpha)
        if args.anneal_shaping:
            f = max(args.shaping_floor, 1 - step / args.anneal_shaping)
            bm.shaping.copy_(base_shaping * f)
            bm.events.copy_(base_events * f)
        for t in range(T):
            eps = rho * eps + (1 - rho ** 2) ** 0.5 * torch.randn_like(eps)
            x6, r6 = view(norm(raw.reshape(E, 2, n, D)).reshape(E, P, din)), view(raw)
            act6, actL = z(K, 2, Eb, n, 5), z(K, 2, Eb, n, args.act_dim)
            can = bm.can_kick()  # kick terms count in the likelihood only where the kick can act
            if bm.rules["control"]:
                mate = bm.team[None] == bm.team[bm.owner.clamp(min=0)][:, None]
                can = can & ~((bm.owner >= 0)[:, None] & mate & (torch.arange(P, device=dev) != bm.owner[:, None]))
            b_mask[t] = view(can.float())
            with torch.no_grad():
                for c, (ks, ss) in groups.items():
                    if c[0] == "learner":
                        ag = league.learners[c[1]].agent
                        d = ag.dist(x6[ks, ss])
                        if args.hybrid_kick:
                            a = hybrid_sample(d)
                            lp = hybrid_log_prob(d, a, b_mask[t, ks, ss])
                            actL[ks, ss] = a
                            a = hybrid_to_env(a)
                        else:
                            a = d.mean + d.stddev * eps[ks, ss]  # marginally the policy's Gaussian; correlated in time
                            lp = d.log_prob(a).sum(-1)
                            actL[ks, ss] = a
                        v = ag.value(x6[ks, ss])
                        b_logp[t, ks, ss], b_val[t, ks, ss], b_obs[t, ks, ss] = lp, v, x6[ks, ss]
                        b_own[t, ks, ss] = c[1]
                    else:
                        fn = league.pool[c[1]]["fn"] if c[0] == "pool" else league.bots[c[1]]
                        a = fn(r6[ks, ss].reshape(-1, n, D)).reshape(len(ks), Eb, n, 5)
                        b_own[t, ks, ss] = -1
                    act6[ks, ss] = a
            b_act[t] = actL
            actions = act6.transpose(1, 2).reshape(E, P, 5)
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
                            r6[ks, ss] += args.gamma * league.learners[c[1]].agent.value(fx6[ks, ss]) * tr6[ks, ss]
            for k in expired:
                o, c = league.owner[k], league.side1[k]
                if blk_games[k] > 0:
                    res = (blk_res[k] / blk_games[k]).item()
                    kind = "self" if c == ("learner", 0) and o == 0 else c[0] if c[0] != "learner" else "main"
                    acc = results.setdefault((league.learners[o].name, kind), [0.0, 0])
                    acc[0], acc[1] = acc[0] + res, acc[1] + 1
                    if c[0] == "bot" and o == 0:
                        league.bot_score[c[1]] = 0.7 * league.bot_score[c[1]] + 0.3 * res
                    if c[0] == "pool":
                        sc_ = league.pool[c[1]]["score"]
                        name = league.learners[o].name
                        sc_[name] = 0.7 * sc_.get(name, 0.5) + 0.3 * res
                    if league.learners[o].role == "mx":
                        league.learners[o].score = 0.8 * league.learners[o].score + 0.2 * res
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
                    next_val[ks, ss] = league.learners[c[1]].agent.value(x6[ks, ss])
            adv, last = torch.zeros_like(b_rew), 0
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else b_val[t + 1]
                nd = (1 - b_done[t])[:, None, :, None]
                delta = b_rew[t] + args.gamma * nv * nd - b_val[t]
                last = adv[t] = delta + args.gamma * args.gae_lambda * nd * last
            rets = adv + b_val
        # an owner change inside the rollout happens only at a game end, where the done flag already cuts GAE
        m = {"charts/SPS": (step - step0) / (time.time() - start), "charts/pool": len(league.pool)}
        if teacher:
            m.update(teacher.update())
        m["charts/nan_resets"], m["charts/skipped_steps"] = bm.nan_resets.item(), main_l.skipped
        for i, l in enumerate(league.learners):
            sel = b_own == i
            if not sel.any():
                continue
            out = l.update(b_obs[sel].reshape(-1, din), b_act[sel].reshape(-1, args.act_dim), b_logp[sel].reshape(-1),
                           adv[sel].reshape(-1), rets[sel].reshape(-1), b_mask[sel].reshape(-1))
            m.update({f"{l.name}/{k}": v for k, v in out.items()})
        for (name, kind), (s, g) in results.items():
            m[f"{name}/score_vs_{kind}"] = s / g
        if log_games["games"]:
            m.update({"train/goals": log_games["goals"] / log_games["games"], "train/passes": log_games["passes"] / log_games["games"]})
            train_goals = m["train/goals"] if train_goals is None else 0.95 * train_goals + 0.05 * m["train/goals"]  # EMA: games end in bursts
        if args.anneal_to:
            m["curriculum/alpha"] = alpha
        results, log_games = {}, {"games": 0, "goals": 0.0, "passes": 0.0}

        if it % args.snapshot_every == 0:
            snapshot(main_l, step)
        for l in league.learners[1:]:
            age = it - l.born
            if l.role == "mx" and (l.score > args.exploiter_win or age >= args.exploiter_updates):
                if l.score > args.exploiter_win:
                    snapshot(l, step)
                l.restart_from(main_l, it)
            elif l.role == "lx" and age >= args.exploiter_updates:
                snapshot(l, step)
                l.born = it
        if league.pool:
            m.update({f"bots/{b}": v for b, v in league.bot_score.items()})
            m["charts/pool_score_min"] = min(p["score"].get("main", 0.5) for p in league.pool)
        if it % args.eval_every == 0:
            me = torch_team(checkpoint(main_l), dev)
            evals = {"random": play_games(me, random_team, n, games=64, device=dev, seed=1, rules=eval_rules)}
            evals["scripted"] = play_games(me, bot("scripted"), n, games=args.eval_games, device=dev, seed=2, rules=eval_rules,
                                           metrics=True)
            evals["self"] = play_games(me, me, n, games=64, device=dev, seed=4, rules=eval_rules, metrics=True)
            evals[args.eval_bot] = play_games(me, bot(args.eval_bot), n, games=args.eval_games, device=dev, seed=3, rules=eval_rules,
                                           metrics=True)
            if args.anneal_to and alpha < 1.0:  # self-play under the current training rules
                now = {**bm.rules, **{k: (1 - alpha) * bm._start[k] + alpha * bm.anneal[k] for k in ANNEALED}}
                evals["self_now"] = play_games(me, me, n, games=64, device=dev, seed=4, rules=now, metrics=True)
            for opp, r in evals.items():
                m.update({f"eval/{opp}_{k}": v for k, v in r.items()})
            logger.save({**checkpoint(main_l), "step": step}, "model.pt")
            if args.anneal_to:
                sn = evals.get("self_now", evals["self"])
                print(f"  alpha {alpha:.3f} train goals {train_goals or 0.0:.2f} self goals now {sn['goals_for'] + sn['goals_against']:.2f}", flush=True)
            s = evals.get("scripted", {})
            print(f"it {it} step {step / 1e6:.0f}M sps {m['charts/SPS']:.0f} | vs scripted {s.get('score', float('nan')):.3f} "
                  f"(W/D/L {s.get('win', 0):.2f}/{s.get('draw', 0):.2f}/{s.get('loss', 0):.2f} goals {s.get('goals_for', 0):.2f}-"
                  f"{s.get('goals_against', 0):.2f} passes {s.get('passes', 0):.1f} | spread {s.get('spread', 0):.1f}m role {s.get('role_r2', 0):.2f} "
                  f"guard {s.get('guard', 0):.2f} pass5 {s.get('pass_ok', 0):.1f}/{s.get('pass_att', 0):.1f} shot {s.get('shot_dist', 0):.0f}m) | "
                  f"vs {args.eval_bot} {evals[args.eval_bot]['score']:.3f} ({evals[args.eval_bot]['goals_for']:.2f}-{evals[args.eval_bot]['goals_against']:.2f}) | self goals {evals['self']['goals_for'] + evals['self']['goals_against']:.2f} "
                  f"ctrl {s.get('control', 0):.3f} carries {s.get('carries', 0):.1f} fwd {s.get('fwd_pass', 0):.2f} fullp {s.get('full_power', 0):.2f} | vs random {evals['random']['score']:.2f} | "
                  f"pool {len(league.pool)} nan {m['charts/nan_resets']}/{m['charts/skipped_steps']} | " + " ".join(f"{k.split('_rate_')[1]}={v:.2f}" for k, v in m.items() if "goal_rate_" in k) + " | "
                  + " ".join(f"p_{k.split('/p_')[1][:6]}={v:.2f}" for k, v in m.items() if "/p_" in k) + " | " + " ".join(f"{k.split('/')[0]}:{k.split('_vs_')[1]}={v:.2f}" for k, v in m.items() if "_vs_" in k),
                  flush=True)
        logger.log(m, step)
    logger.save({**checkpoint(main_l), "step": step}, "model.pt")
    for l in league.learners[1:]:
        logger.save(checkpoint(l), f"{l.name}.pt")
    logger.close()


if __name__ == "__main__":
    main()
