"""Monte Carlo lookahead player AI.

On each hero turn the greedy utility AI proposes its best few actions. For each
candidate the battle is cloned and played forward (rest of this round plus
`horizon` more rounds) several times, with everyone else acting normally (heroes
via the utility AI, monsters via their game brains). The candidate with the best
average end-state value is chosen. Rollouts for different candidates share
random seeds (common random numbers), so comparisons between candidates are
less noisy than the raw rollout count suggests.

This catches consequences the hand-written scores miss (retaliation triggers,
summons caused by kills, a heal that comes one turn too late), at the cost of
being roughly 50-200x slower than the utility AI.
"""
from __future__ import annotations

import random

from .combatant import Combatant
from .hero_ai import HeroAI


class LookaheadAI(HeroAI):
    def __init__(self, rules: dict | None = None, weights: dict | None = None,
                 candidates: int = 4, rollouts: int = 6, horizon: int = 2, seed: int = 0):
        super().__init__(rules, weights)
        self.k = max(1, candidates)
        self.n = max(1, rollouts)
        self.h = max(0, horizon)
        self.policy = HeroAI(rules, weights)     # how everyone plays inside rollouts
        self._rng = random.Random(seed)
        self.decisions = 0

    # ------------------------------------------------------------------ entry
    def choose(self, battle, hero):
        self._threat_cache = {}
        rules = self._compiled.get(hero.name) or self._compiled.get(hero.cls_id)
        if rules:                                 # explicit user rules still win
            for rule in rules:
                res = rule(battle, hero, self)
                if res is not None:
                    return res
        cands = self.ranked_actions(battle, hero)[:self.k]
        if len(cands) <= 1:
            return cands[0] if cands else (None, None)
        self.decisions += 1
        seeds = [self._rng.getrandbits(32) for _ in range(self.n)]
        best, best_v = cands[0], None
        for sk, tgt in cands:
            total = 0.0
            for sd in seeds:
                b = battle.clone(self.policy, random.Random(sd))
                h2 = _find(b, hero.uid)
                t2 = _find(b, tgt.uid) if isinstance(tgt, Combatant) else tgt
                outcome = b.resume_after_choice(h2, sk, t2, self.h)
                total += self.evaluate(b, outcome)
            if best_v is None or total > best_v:
                best, best_v = (sk, tgt), total
        return best

    def ranked_actions(self, battle, hero) -> list:
        """All usable (skill, target) pairs, best utility first (plus a reposition move if
        the utility AI would consider one)."""
        scored = []
        for sk in hero.skills:
            if not battle.can_use(hero, sk):
                continue
            cands = battle.targets_for(hero, sk)
            if not cands:
                continue
            if sk.target.aoe or sk.target.side == "self":
                scored.append((self.score(battle, hero, sk, None), sk, cands[0]))
            else:
                for t in cands:
                    scored.append((self.score(battle, hero, sk, t), sk, t))
        scored.sort(key=lambda x: -x[0])
        out = [(sk, t) for _, sk, t in scored]
        mv = self._move_action(battle, hero)
        if mv is not None:
            # same rule as the utility AI: reposition first only when nothing scores >= 1;
            # otherwise moving is just one more (low-priority) option for the rollouts
            if not scored or scored[0][0] < 1.0:
                out.insert(0, mv)
            else:
                out.append(mv)
        return out or [(None, None)]

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, b, outcome: str) -> float:
        """Value of a rollout end state in HP units: the party's effective health minus the
        damage the remaining enemies are expected to deal before the party can kill them."""
        if outcome == "loss":
            return -2000.0
        v = 0.0
        for h in b.all_heroes:
            if not h.alive:
                v -= 150.0                      # a dead hero is far worse than an empty HP bar
                continue
            v += h.hp
            if h.deaths_door:
                v -= 25.0
            v -= 0.35 * h.stress + (0.4 * (h.stress - 100) if h.stress > 100 else 0.0)
            if h.affliction:
                v -= 25.0
            elif h.virtue:
                v += 15.0
            if h.captured_by is not None or h.controlled:
                v -= 20.0
        if outcome == "win":
            return v + 300.0
        if outcome == "escaped":
            return v - 200.0
        self.policy._threat_cache = {}
        dps = self.policy.DPS_EST
        for m in b.sides[1]:
            if m.alive and not m.is_corpse and not m.is_hero:
                rounds_to_kill = min(6.0, max(0.5, m.cur_hp / dps))
                v -= 0.7 * self.policy.threat(b, m) * rounds_to_kill
        return v


def _find(b, uid):
    for side in b.sides:
        for c in side:
            if c.uid == uid:
                return c
    for h in b.all_heroes:
        if h.uid == uid:
            return h
    return None
