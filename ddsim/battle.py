"""The combat engine.

One `Battle` is one fight between a party of heroes (side 0) and a group of
monsters (side 1). Rules follow the game's data files wherever possible
(`shared/rules.json`, effects, buffs, monster brains); see README for the
approximations made where the game logic lives in the executable.
"""
from __future__ import annotations

import copy

import random

from . import monster_ai
from .combatant import Buff, Combatant, Ctx, build_monster, buff_from_library
from .gamedata import GameData, SkillDef
from .parser import first

HEART_ATTACK_STRESS = 170.0  # stress after surviving a heart attack
DEFAULT_EFFECT_DURATION = 3

STAT_ATTRS = {
    "damage_low_multiply": ("combat_stat_multiply", "damage_low"),
    "damage_high_multiply": ("combat_stat_multiply", "damage_high"),
    "defense_rating_add": ("combat_stat_add", "defense_rating"),
    "speed_rating_add": ("combat_stat_add", "speed_rating"),
    "speed_rating": ("combat_stat_add", "speed_rating"),
    "attack_rating_add": ("combat_stat_add", "attack_rating"),
    "crit_chance_add": ("combat_stat_add", "crit_chance"),
    "critical_rating": ("combat_stat_add", "crit_chance"),
    "protection_rating_add": ("combat_stat_add", "protection_rating"),
}
CHANCE_BUFF = {"stun": "stun_chance", "bleed": "bleed_chance", "poison": "poison_chance",
               "debuff": "debuff_chance", "move": "move_chance"}


def _f(e, k, d=0.0):
    v = first(e, k, d)
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


_GLOBAL_META: dict = {}
_GLOBAL_SKILL_META: dict = {}


class BattleOver(Exception):
    pass


class EffMeta:
    def __deepcopy__(self, memo):
        return self

    """Pre-digested view of an effect's raw attributes (hot-path lookups)."""
    __slots__ = ("e", "name", "target", "on_hit", "on_miss", "chance", "apply_once", "is_mod",
                 "kind", "monster_type", "key_status", "on_death", "crit_noroll", "virtue_block",
                 "dlo", "dhi", "acc", "crit", "has_stun", "dot_total", "has_tag", "has_debuff",
                 "has_move", "has_unstealth")

    def __init__(self, e: dict):
        self.e = e
        self.name = str(first(e, "name"))
        self.target = str(first(e, "target", "target"))
        self.on_hit = bool(first(e, "on_hit", True))
        self.on_miss = bool(first(e, "on_miss", False))
        self.chance = _f(e, "chance", 1.0)
        self.apply_once = bool(first(e, "apply_once", False))
        self.is_mod = (self.target == "performer" and "combat_stat_buff" in e
                       and ("monsterType" in e or "keyStatus" in e) and "duration" not in e)
        self.kind = Battle._resist_kind(e)
        mt = first(e, "monsterType")
        ks = first(e, "keyStatus")
        self.monster_type = str(mt) if mt is not None else None
        self.key_status = str(ks) if ks is not None else None
        self.on_death = bool(first(e, "can_apply_on_death", False))
        self.crit_noroll = bool(first(e, "crit_doesnt_apply_to_roll", False))
        self.virtue_block = bool(first(e, "virtue_blockable_chance"))
        self.dlo = _f(e, "damage_low_multiply")
        self.dhi = _f(e, "damage_high_multiply")
        self.acc = _f(e, "attack_rating_add")
        self.crit = _f(e, "crit_chance_add")
        self.has_stun = "stun" in e
        self.dot_total = (_f(e, "dotBleed") + _f(e, "dotPoison")) * _f(e, "duration", 3)
        self.has_tag = "tag" in e
        self.has_debuff = any(k in e for k in ("combat_stat_buff", "buff_ids", "debuffenemy"))
        self.has_move = "push" in e or "pull" in e
        self.has_unstealth = "unstealth" in e

    def condition(self, target) -> bool:
        if self.monster_type is not None and (target is None or self.monster_type not in target.enemy_types):
            return False
        if self.key_status is not None and (target is None or not target.has_status(self.key_status)):
            return False
        return True


class Battle:
    def __init__(self, gd: GameData, heroes: list[Combatant], monsters: list, rng: random.Random,
                 hero_ai, torch: float = 100.0, max_rounds: int = 60, log: bool = False,
                 surprise: str | None = None):
        self.gd = gd
        self.rng = rng
        self.rules = gd.rules
        self.hero_ai = hero_ai
        self.torch = torch
        self.max_rounds = max_rounds
        self.round = 0
        self.logging = log
        self.lines: list[str] = []
        self.sides: list[list[Combatant]] = [list(heroes), []]
        for m in monsters:
            c = build_monster(gd, m) if isinstance(m, str) else m
            self.sides[1].append(c)
        self.all_heroes = list(heroes)
        self.dead_heroes: list[Combatant] = []
        self.shared_pools: dict = {}
        self.current_actor = None
        self.turn_order: list = []
        self._apply_once_keys: set = set()
        self.summoned = 0
        self.escaped = False
        self._meta_cache = _GLOBAL_META.setdefault(id(gd), {})
        self._skill_meta_cache = _GLOBAL_SKILL_META.setdefault(id(gd), {})
        self.current_skill = None
        self.last_skill_id = None       # last skill used by anyone (for 'last_skill' bonus turns)
        self._effect_crit = False
        self.rank_targets = {0: set(), 1: set()}   # ranks marked for delayed attacks (Prophet, Sapper)
        self.last_damaged = []          # combatants damaged by the most recent action
        self._dot_src = None
        self._stress_src = None
        self._setup_monsters(self.sides[1])
        self.set_torch(self.torch)
        if surprise == "party" or (surprise is None and any(
                m.mclass and first(m.mclass.get("battle_modifier") or {}, "always_surprise", False) is True
                for m in self.sides[1])):
            self.rng.shuffle(self.sides[0])     # wiki: a surprised party's formation is shuffled
            self.log("The party is SURPRISED - formation shuffled")

    # ================================================================ utils
    def log(self, msg: str):
        if self.logging:
            self.lines.append(f"[R{self.round}] {msg}")

    def _darkness_row(self) -> dict:
        try:
            for row in self.rules["darkness"]["range_table"]:
                lo, hi = row["range"]["lower"], row["range"]["upper"]
                if lo <= self.torch < hi or (self.torch >= lo and hi > 1e30):
                    return row["value"]
        except (KeyError, TypeError):
            pass
        return {}

    def dark(self, key: str) -> float:
        return float(self._darkness.get(key, 0.0) or 0.0) / 100.0

    def set_torch(self, v: float):
        lo, hi = getattr(self, "torch_bounds", (0.0, 100.0))
        self.torch = max(lo, min(hi, max(0.0, min(100.0, v))))
        self._darkness = self._darkness_row()

    def rank_of(self, c: Combatant) -> int:
        r = 1
        for m in self.sides[c.side]:
            if m is c:
                return r
            r += m.size
        return 0

    def ranks_of(self, c: Combatant) -> range:
        r = self.rank_of(c)
        return range(r, r + c.size)

    def allies(self, c: Combatant, include_self=True, include_corpses=False) -> list:
        return [m for m in self.sides[c.side] if m.alive and (include_self or m is not c)
                and (include_corpses or not m.is_corpse)]

    def enemies(self, c: Combatant, include_corpses=True) -> list:
        return [m for m in self.sides[1 - c.side] if m.alive and (include_corpses or not m.is_corpse)]

    def side_space(self, side: int) -> int:
        return sum(m.size for m in self.sides[side])

    def living_heroes(self) -> list:
        return [h for h in self.sides[0] if h.alive]

    # ================================================================ stats
    def stat_acc(self, c, ctx):
        v = c.base["acc"] + c.sum_buffs("combat_stat_add", "attack_rating", ctx)
        if not c.is_hero:
            v += self.dark("monster_attack_increase")
        return v

    def stat_def(self, c, ctx):
        v = c.base["def"] + c.sum_buffs("combat_stat_add", "defense_rating", ctx)
        v *= 1.0 + c.sum_buffs("combat_stat_multiply", "defense_rating", ctx)
        if c.is_hero:
            v += self.dark("player_def_increase")
        return v

    def stat_prot(self, c, ctx):
        v = c.base["prot"] + c.sum_buffs("combat_stat_add", "protection_rating", ctx)
        if c.base["prot"] >= 1.0:
            return 1.0          # data uses PROT 1.0 for invulnerable objects
        return max(0.0, min(0.80, v))   # wiki: PROT caps at 80%

    def stat_spd(self, c):
        return c.base["spd"] + c.sum_buffs("combat_stat_add", "speed_rating")

    def stat_crit(self, c, ctx):
        v = c.base["crit"] + c.sum_buffs("combat_stat_add", "crit_chance", ctx)
        v += self.dark("player_crit_increase") if c.is_hero else self.dark("monster_crit_increase")
        return v

    def resist(self, c, kind, ctx=None):
        return c.resist.get(kind, 0.0) + c.sum_buffs("resistance", kind, ctx)

    def hit_chance(self, actor, target, skill, extra_acc: float = 0.0) -> float:
        """Wiki: displayed chance = ACC - DODGE, capped at 95%; a hidden +5 is added after, so a
        displayed 95% always hits; every skill has at least 5%; +4 ACC per consecutive miss after
        the first."""
        if not skill.can_miss or target.is_corpse or getattr(target, "cannot_be_missed", False):
            return 1.0
        ctx_a = Ctx(self, target, skill)
        ctx_t = Ctx(self, actor, skill)
        p = skill.atk + self.stat_acc(actor, ctx_a) - self.stat_def(target, ctx_t) + extra_acc
        p += float(self.rules.get("consecutive_miss_reduction_acc_buff", 0.04)) * max(0, getattr(actor, "miss_streak", 0) - 1)
        p = min(float(self.rules.get("cutoffAlwaysHit", 0.95)), p) + 0.05
        return max(0.05, min(1.0, p))

    def crit_chance(self, actor, target, skill) -> float:
        if not skill.is_crit_valid:
            return 0.0
        ctx = Ctx(self, target, skill)
        p = skill.crit + self.stat_crit(actor, ctx)
        if target is not None:
            p += target.sum_buffs("crit_received_chance", "", Ctx(self, actor, skill))
        return max(0.0, p)

    def meta(self, name: str):
        m = self._meta_cache.get(name, False)
        if m is False:
            e = self.gd.effects.get(name)
            m = EffMeta(e) if e is not None else None
            self._meta_cache[name] = m
        return m

    def skill_metas(self, actor, skill) -> list:
        key = (skill.id, skill.level, actor.mode, id(skill))
        lst = self._skill_meta_cache.get(key)
        if lst is None:
            lst = [m for m in (self.meta(n) for n in self.skill_effects(actor, skill)) if m is not None]
            self._skill_meta_cache[key] = lst
        return lst

    def attack_mods(self, actor, target, skill) -> tuple[float, float]:
        """Conditional performer effects like 'Unholy Killer' or 'Damage Marked Target'."""
        lo = hi = 0.0
        for m in self.skill_metas(actor, skill):
            if m.is_mod and m.condition(target):
                lo += m.dlo
                hi += m.dhi
        return lo, hi

    def attack_crit_acc_mods(self, actor, target, skill) -> tuple[float, float]:
        acc = crit = 0.0
        for m in self.skill_metas(actor, skill):
            if m.is_mod and m.condition(target):
                acc += m.acc
                crit += m.crit
        return acc, crit

    def damage_range(self, actor, target, skill, extra=(0.0, 0.0)) -> tuple[float, float]:
        ctx = Ctx(self, target, skill)
        mlo, mhi = self.attack_mods(actor, target, skill)
        blo = actor.sum_buffs("combat_stat_multiply", "damage_low", ctx) + mlo + extra[0]
        bhi = actor.sum_buffs("combat_stat_multiply", "damage_high", ctx) + mhi + extra[1]
        if actor.is_hero:
            lo, hi = actor.dmg
            lo *= 1.0 + skill.dmg_pct
            hi *= 1.0 + skill.dmg_pct
        else:
            lo, hi = skill.dmg_range or (0.0, 0.0)
            d = self.dark("monster_damage_increase")
            blo += d
            bhi += d
        lo *= max(0.0, 1.0 + blo)
        hi *= max(0.0, 1.0 + bhi)
        return lo, max(lo, hi)

    def final_damage(self, raw: float, actor, target, skill) -> int:
        if raw <= 0:
            return 0
        ctx = Ctx(self, actor, skill)
        if not skill.ignore_protection:
            prot = self.stat_prot(target, ctx)
            if prot >= 1.0:
                return 0
            raw *= 1.0 - prot
        raw *= 1.0 + target.sum_buffs("damage_received_percent", "", ctx)
        if raw <= 0:
            return 0
        return max(1, int(round(raw)))

    # ================================================================ setup
    def _setup_monsters(self, mons):
        for m in mons:
            self._init_monster(m)

    def _init_monster(self, m: Combatant):
        mc = m.mclass
        if mc is None:
            return
        bm = mc.get("battle_modifier") or {}
        if first(bm, "can_be_missed", True) is False:
            m.cannot_be_missed = True
        tm = mc.get("torchlight_modifier")
        if tm:   # e.g. the Shambler fight is fought in total darkness
            lo, hi = getattr(self, "torch_bounds", (0.0, 100.0))
            self.torch_bounds = (max(lo, float(first(tm, "min", 0))), min(hi, float(first(tm, "max", 100))))
            self.set_torch(self.torch)
        sh = mc.get("shared_health")
        if sh:
            pid = str(first(sh, "id"))
            pool = self.shared_pools.get(pid)
            if pool is None:
                pool = {"hp": 0.0, "max": 0.0, "members": []}
                self.shared_pools[pid] = pool
            if m not in pool["members"]:
                pool["members"].append(m)
                pool["hp"] += m.max_hp_base
                pool["max"] += m.max_hp_base
            m.shared_pool = pool
        m.spawn_round = self.round
        for sp in mc.get_all("spawn"):
            for ename in sp.get("effects", []):
                self.apply_effect(str(ename), m, m, True, False, None)

    # ================================================================ main loop
    def run(self) -> dict:
        outcome = "timeout"
        try:
            self._check_end()
            self._play_rounds(self.max_rounds)
        except BattleOver as e:
            outcome = str(e)
        return self.result(outcome)

    def _play_rounds(self, last_round: int):
        while self.round < last_round:
            self.round += 1
            self._round_start()
            order = []
            for c in self.sides[0] + self.sides[1]:
                if not c.alive or c.is_corpse:
                    continue
                n = 1 if c.is_hero else c.turns_per_round
                for t in range(n):
                    # wiki: SPD + 1d8; ties go to heroes, then to the lower rank
                    order.append([self.stat_spd(c) + self.rng.randint(1, int(self.rules.get("initiative_base", 8))),
                                  0 if c.is_hero else 1, self.rank_of(c), self.rng.random(), c, t])
            order.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
            self.turn_order = order
            self._play_order()
            self._round_end()
            self._check_end()

    def _play_order(self):
        order = self.turn_order
        while order:
            *_, c, t = order.pop(0)
            if c.alive and not c.is_corpse and not getattr(c, "_removed", False):
                self.take_turn(c, t)
                self._after_turn()

    def _after_turn(self):
        self._check_end()
        self._captor_ticks()
        self._check_end()
        if self.turn_order:   # post-turn bonus actions mid-round (round-finish ones run in _round_end)
            for m in list(self.sides[1]):
                if m.alive and not m.is_corpse and not m.is_hero:
                    monster_ai.bonus_turns(self, m, "is_round_in_progress")
            self._check_end()

    # ---------------------------------------------------------------- lookahead support
    def clone(self, hero_ai, rng) -> "Battle":
        """Independent copy of the battle (static game data shared) for lookahead rollouts."""
        memo = {id(self.gd): self.gd, id(self.rules): self.rules, id(self.hero_ai): hero_ai,
                id(self._meta_cache): self._meta_cache, id(self._skill_meta_cache): self._skill_meta_cache,
                id(self.rng): rng, id(self.lines): []}
        b = copy.deepcopy(self, memo)
        b.logging = False
        return b

    def resume_after_choice(self, hero: Combatant, skill, target, horizon_rounds: int) -> str:
        """Finish `hero`'s current turn with the given action, then play on until the end of
        the round plus `horizon_rounds` more. Returns 'win'/'loss'/'escaped'/'ongoing'."""
        try:
            if skill is None:
                self.stress_damage(hero, float(self.rules.get("passed_turn_stress_dmg", 5)), None)
            else:
                self.perform(hero, skill, target)
            if hero.alive:
                self._end_turn(hero)
            self._after_turn()
            self._play_order()
            self._round_end()
            self._check_end()
            self._play_rounds(min(self.max_rounds, self.round + horizon_rounds))
        except BattleOver as e:
            return str(e)
        return "ongoing"

    def _check_end(self):
        if not any(h.alive and not getattr(h, "_removed", False) for h in self.sides[0]) and \
                not any(h.alive and h.controlled for h in self.sides[1]):
            raise BattleOver("loss")
        if not any(m.alive and not m.is_corpse and not m.is_hero for m in self.sides[1]):
            raise BattleOver("escaped" if self.escaped else "win")

    def result(self, outcome: str) -> dict:
        heroes = self.all_heroes
        return {
            "outcome": outcome,
            "rounds": self.round,
            "heroes": [{
                "name": h.name, "cls": h.cls_id, "alive": h.alive,
                "hp": h.hp, "max_hp": h.max_hp, "stress": h.stress,
                "affliction": h.affliction, "virtue": h.virtue,
                "deaths_door_entries": h.times_dd, "heart_attacks": h.heart_attacks,
                "dmg_dealt": h.dmg_dealt, "kills": h.kills,
            } for h in heroes],
            "log": self.lines,
        }

    # ================================================================ rounds
    def _round_start(self):
        for m in list(self.sides[1]):
            if not m.alive or m.is_hero:
                continue
            m.rounds_alive += 1
            if m.life_time and m.rounds_alive > m.life_time:
                self.log(f"{m.name} expires")
                self.kill(m, None, corpse=False)
                continue
            ss = m.mclass.get("shape_shifter") if m.mclass else None
            if ss and self.round > 1:
                freq = int(first(ss, "round_frequency", 1) or 1)
                if (self.round - 1) % freq == 0:
                    self._shape_shift(m, ss)
        for m in list(self.sides[1]):
            if m.alive and not m.is_corpse and not m.is_hero:
                monster_ai.bonus_turns(self, m, "is_round_start")
        self._check_end()

    def _captor_ticks(self):
        """Wiki: captors (Hag's pot, Drowned anchor) tick on every action by either side."""
        for m in list(self.sides[1]):
            if m.alive and m.prisoner is not None:
                self._captor_tick(m)

    def _round_end(self):
        for m in list(self.sides[1]):
            if m.alive and not m.is_corpse and not m.is_hero:
                monster_ai.bonus_turns(self, m, "is_round_finish")
        for c in self.sides[0] + self.sides[1]:
            for k in list(c.cooldowns):
                c.cooldowns[k] -= 1
                if c.cooldowns[k] <= 0:
                    del c.cooldowns[k]

    def _shape_shift(self, m, ss):
        ids = [str(x) for x in ss.get("monster_class_ids", [])]
        chances = [float(x) for x in ss.get("monster_class_chances", [1] * len(ids))]
        ranks = [str(x) for x in ss.get("monster_class_valid_ranks", ["1234"] * len(ids))]
        r = self.rank_of(m)
        opts = [(i, ch) for i, ch, rk in zip(ids, chances, ranks) if str(r) in rk and i in self.gd.monsters]
        if not opts:
            return
        tot = sum(ch for _, ch in opts)
        x = self.rng.random() * tot
        for mid, ch in opts:
            x -= ch
            if x <= 0:
                break
        if mid != m.cls_id:
            self.transform(m, mid)

    def transform(self, m: Combatant, mid: str, carry_hp: bool = True):
        """Swap a monster's class in place (shape shifters, captors, Heart phases)."""
        new = build_monster(self.gd, mid)
        m.mclass = new.mclass
        m.cls_id = new.cls_id
        m.base_class = new.base_class
        m.name = new.name
        m.size = new.size
        m.base = new.base
        m.resist = new.resist
        m.skills = new.skills
        m.riposte_skill = new.riposte_skill
        m.enemy_types = new.enemy_types
        m.tags = new.tags
        m.turns_per_round = new.turns_per_round
        m.brain = new.brain
        m.cooldowns = {}
        if m.shared_pool is None:
            if carry_hp:
                ratio = m.hp / m.max_hp_base if m.max_hp_base else 1.0
                m.max_hp_base = new.max_hp_base
                m.hp = max(1.0, round(new.max_hp_base * ratio))
            else:
                m.max_hp_base = new.max_hp_base
                m.hp = new.max_hp_base
        m.life_time = new.life_time
        m.rounds_alive = 0          # corpses etc. count their lifetime from now
        for sp in m.mclass.get_all("spawn"):
            for ename in sp.get("effects", []):
                self.apply_effect(str(ename), m, m, True, False, None)

    # ================================================================ turns
    def take_turn(self, c: Combatant, turn_idx: int):
        self.current_actor = c
        c.turn_skill_uses = {}
        c.turns_taken += 1
        for b in c.buffs:
            b.fresh = False
        # --- start of turn effects
        self._tick_dots(c)
        if not c.alive:
            return
        self._companion_tick(c)
        if c.is_hero and c.controlled:
            self.stress_damage(c, float(self._controller_stress()), None)
            if not c.alive:
                return
        if c.is_hero and c.mode == "beast":
            mode = c.hclass.modes.get("beast", {})
            sd = first(mode, "stress_damage_per_turn", 0)
            if sd:
                self.stress_damage(c, float(sd), None)
                if not c.alive:
                    return
        if c.stunned:
            c.stunned = False
            for bid in self.rules.get("stun_recovery_buffs", []):
                bdef = self.gd.buffs.get(bid)
                if bdef:
                    b = buff_from_library(bdef, 1, "stun_recovery")
                    c.add_buff(b)
            self.log(f"{c.name} is stunned")
            self._end_turn(c)
            return
        if c.is_hero and getattr(c, "_removed", False):
            self._end_turn(c)
            return
        # --- choose and perform
        if c.is_hero and not c.controlled:
            # wiki: an afflicted hero can't act out on two turns in a row
            handled = False if getattr(c, "_acted_out", False) else self._act_out(c)
            c._acted_out = handled
            if not c.alive or c.side != 0 or getattr(c, "_removed", False):
                return
            if not handled:
                skill, target = self.hero_ai.choose(self, c)
                if skill is None:
                    self.log(f"{c.name} passes")
                    self.stress_damage(c, float(self.rules.get("passed_turn_stress_dmg", 5)), None)
                else:
                    self.perform(c, skill, target)
        elif c.is_hero and c.controlled:
            skill, target = monster_ai.controlled_choice(self, c)
            if skill is not None:
                self.perform(c, skill, target)
        else:
            skill, target = monster_ai.choose(self, c, turn_idx)
            if skill is not None:
                self.perform(c, skill, target)
        if c.alive:
            self._end_turn(c)

    def _controller_stress(self) -> float:
        for m in self.sides[1]:
            if m.alive and m.mclass and m.mclass.get("controller"):
                return float(first(m.mclass.get("controller"), "stress_per_controlled_turn", 10))
        return 10.0

    def _end_turn(self, c: Combatant):
        keep = []
        for b in c.buffs:
            if b.duration is not None and not b.fresh:
                b.duration -= 1
                if b.duration <= 0:
                    continue
            keep.append(b)
        c.buffs = keep
        if c.marked > 0:
            c.marked -= 1
        if c.stealth > 0:
            c.stealth -= 1
        if c.guarding is not None:
            c.guard_turns -= 1
            if c.guard_turns <= 0 or not c.guarding.alive:
                self.clear_guard(c)
        if c.riposte is not None:
            c.riposte["turns"] -= 1
            if c.riposte["turns"] <= 0:
                c.riposte = None
        if c.is_hero and c.controlled:
            c.controlled -= 1
            if c.controlled <= 0:
                self.release_control(c)

    def _tick_dots(self, c: Combatant):
        if not c.dots:
            return
        dmg = stress = 0.0
        kinds = set()
        srcs = []
        for d in c.dots:
            if d[0] == "stress":
                stress += d[1]
            else:
                dmg += d[1]
                kinds.add(d[0])
                if len(d) > 3 and d[3]:
                    srcs.append(d[3])
            d[2] -= 1
        self._dot_src = srcs[-1] if srcs else None
        c.dots = [d for d in c.dots if d[2] > 0]
        if dmg > 0:
            self.log(f"{c.name} takes {dmg:.0f} DoT")
            self.apply_damage(None, c, dmg, dot=kinds)
        if stress > 0 and c.alive and c.is_hero:
            self.stress_damage(c, stress, None)

    def _captor_tick(self, c: Combatant):
        if c.is_hero or c.mclass is None:
            return
        cf = c.mclass.get("captor_full")
        if not cf or c.prisoner is None:
            return
        p = c.prisoner
        if not p.alive:
            c.prisoner = None
            return
        pct = _f(cf, "per_turn_damage_percent")
        if pct > 0:
            self.apply_damage(c, p, max(1.0, round(p.max_hp * pct)), dot={"captor"})
        st = _f(cf, "per_turn_stress_damage")
        if st > 0 and p.alive:
            self.stress_damage(p, st, c)
        if p.alive and p.deaths_door and first(cf, "release_on_prisoner_at_deaths_door", False):
            self.release_prisoner(c)

    def _companion_tick(self, c: Combatant):
        if c.is_hero or c.mclass is None:
            return
        for comp in c.mclass.get_all("companion"):
            cls = str(first(comp, "monster_class", ""))
            present = any(m.alive and m is not c and m.base_class == cls for m in self.sides[1])
            c.buffs = [b for b in c.buffs if b.source != "companion"]
            if present:
                for bid in comp.get("buffs", []):
                    bdef = self.gd.buffs.get(str(bid))
                    if bdef:
                        c.add_buff(buff_from_library(bdef, None, "companion"))
                hp = _f(comp, "heal_per_turn_percent")
                if hp > 0:
                    self.heal(c, c.max_hp * hp, None)

    # ================================================================ afflictions
    def _act_out(self, c: Combatant) -> bool:
        tid = c.affliction or c.virtue
        if not tid:
            return False
        trait = self.gd.traits.get(tid)
        if not trait:
            return False
        opts = []
        for a in trait.get("combat_start_turn_act_outs", []):
            ch = a.get("chance", 0)
            if not ch:
                continue
            v = a.get("valid_hero_class_ids")
            if v and c.cls_id not in v:
                continue
            opts.append(a)
        if not opts:
            return False
        tot = sum(a["chance"] for a in opts)
        x = self.rng.random() * tot
        pick = opts[-1]
        for a in opts:
            x -= a["chance"]
            if x <= 0:
                pick = a
                break
        aid = pick["id"]
        data = pick.get("data", {})
        self.current_actor, self.current_skill = c, None
        if aid == "nothing":
            return False
        self.log(f"{c.name} acts out: {aid}")
        if aid == "bark_stress":
            eff = data.get("string_value") or "BarkStress"
            self.apply_effect(eff, c, c, True, False, None)
            return False  # barking doesn't consume the turn
        if aid == "stress_heal_party":
            eff = data.get("string_value") or "HealStressVirtuedParty"
            self.apply_effect(eff, c, c, True, False, None)
            return False
        if aid in ("ignore_command", "retreat_from_combat"):
            return True
        if aid == "change_pos":
            allies = self.sides[c.side]
            if len(allies) > 1 and not c.immobilized:
                i = allies.index(c)
                j = max(0, min(len(allies) - 1, i + self.rng.choice((-1, 1))))
                allies[i], allies[j] = allies[j], allies[i]
            return True
        if aid == "random_command":
            usable = [s for s in c.skills if self.can_use(c, s) and self.targets_for(c, s)]
            if usable:
                s = self.rng.choice(usable)
                t = self.targets_for(c, s)
                self.perform(c, s, self.rng.choice(t))
            return True
        if aid == "attack_friendly":
            allies = self.allies(c, include_self=False)
            if not allies:
                return False
            tgt = self.rng.choice(allies)
            lo, hi = c.dmg
            dmg = max(1, round(self.rng.uniform(lo, hi) * float(data.get("number_value", 0.1) or 0.1) * 3))
            self.apply_damage(c, tgt, dmg)
            eff = data.get("string_value")
            if eff and tgt.alive:
                self.apply_effect(eff, c, tgt, True, False, None, force=True)
            return True
        return False

    def _reaction(self, c: Combatant, kind: str) -> bool:
        """Affliction reactions like refusing heals. Returns True if blocked."""
        tid = c.affliction
        if not tid:
            return False
        for a in self.gd.traits.get(tid, {}).get("reaction_act_outs", []):
            if a["id"] == kind and a.get("chance", 0) > 0:
                if self.rng.random() < a["chance"]:
                    eff = (a.get("data") or {}).get("effect")
                    if eff:
                        self.apply_effect(eff, c, c, True, False, None)
                    return True
        return False

    def _comment(self, c: Combatant, kind: str):
        tid = c.affliction
        if not tid or not c.alive:
            return
        for a in self.gd.traits.get(tid, {}).get("reaction_act_outs", []):
            if a["id"] == kind and a.get("chance", 0) > 0 and self.rng.random() < a["chance"]:
                eff = (a.get("data") or {}).get("effect") or "BarkStress"
                self.apply_effect(eff, c, c, True, False, None)
                return

    # ================================================================ skills
    def skill_effects(self, actor, skill) -> tuple:
        eff = skill.effects
        if actor.is_hero and actor.mode == "beast" and skill.beast_effects:
            eff = eff + skill.beast_effects
        elif actor.is_hero and actor.mode == "human" and skill.human_effects:
            eff = eff + skill.human_effects
        return eff

    def can_use(self, c: Combatant, s: SkillDef) -> bool:
        if s.launch and self.rank_of(c) not in s.launch:
            return False
        if s.per_battle_limit and c.skill_uses.get(s.id, 0) >= s.per_battle_limit:
            return False
        if s.per_turn_limit and c.turn_skill_uses.get(s.id, 0) >= s.per_turn_limit:
            return False
        if s.id in c.cooldowns:
            return False
        if s.valid_modes and c.mode is not None and c.mode not in s.valid_modes:
            return False
        if c.is_hero and s.id == "transform" and c.mode is None:
            return False
        return True

    def targets_for(self, c: Combatant, s: SkillDef) -> list:
        """Candidate targets. For AoE skills returns the full affected list."""
        t = s.target
        if t.side == "self" or s.is_move_skill:
            return [c]
        if t.side == "ally":
            pool = self.allies(c)
            out = [m for m in pool if any(r in t.ranks for r in self.ranks_of(m))]
            if not s.self_target_valid and not t.aoe:
                if c.is_hero and s.heal is None and len(out) > 1:
                    pass
            if not s.self_target_valid and not t.aoe and s.heal is None and not self._self_allowed(s):
                out = [m for m in out if m is not c] or []
            return out
        pool = self.enemies(c)
        out = [m for m in pool if any(r in t.ranks for r in self.ranks_of(m))]
        if not t.aoe and not s.ignore_stealth:
            vis = [m for m in out if m.stealth <= 0]
            if vis or any(m.stealth <= 0 for m in pool):
                out = vis
        return out

    def _self_allowed(self, s: SkillDef) -> bool:
        # Most single-target ally buffs in DD can't target self unless flagged; heals can.
        return False

    def perform(self, actor: Combatant, skill: SkillDef, target: Combatant | None):
        self.current_actor = actor
        self.current_skill = skill
        actor.skill_uses[skill.id] = actor.skill_uses.get(skill.id, 0) + 1
        actor.turn_skill_uses[skill.id] = actor.turn_skill_uses.get(skill.id, 0) + 1
        actor.last_skill = skill.id
        self.last_skill_id = skill.id
        self.last_damaged = []
        use_key = object()
        self._apply_once_keys = set()
        cd = monster_ai.cooldown_for(self, actor, skill)
        if cd:
            actor.cooldowns[skill.id] = cd

        if skill.is_move_skill:
            self._do_move_skill(actor, target)
            return

        cands = self.targets_for(actor, skill)
        if not cands:
            self.log(f"{actor.name} uses {skill.id} but no target")
            return
        if skill.target.aoe:
            targets = list(cands)
        elif skill.target.side == "self":
            targets = [actor]
        elif not actor.is_hero and monster_ai.rank_targeted(self, actor, skill):
            marked = [c for c in cands if self.rank_of(c) in self.rank_targets[c.side]]
            if not marked:
                self.log(f"{actor.name} uses {skill.id}: no marked ranks")
                return
            targets = marked[:1 + skill.extra_targets_count]
        else:
            if target is None or target not in cands:
                target = self.rng.choice(cands)
            if skill.target.random:
                target = self.rng.choice(cands)
            targets = [target]
            if skill.is_attack and not skill.ignore_guard and target.guarded_by is not None:
                g = target.guarded_by
                if g.alive and g.side == target.side:
                    targets = [g]
            if skill.extra_targets_count and self.rng.random() < skill.extra_targets_chance:
                rest = [m for m in cands if m not in targets]
                self.rng.shuffle(rest)
                targets += rest[:skill.extra_targets_count]

        self.log(f"{actor.name} uses {skill.id} -> {', '.join(t.name for t in targets)}")
        if skill.is_attack:
            self._resolve_attack(actor, skill, targets)
        else:
            self._resolve_support(actor, skill, targets)

        if actor.alive and skill.move != (0, 0):
            back, fwd = skill.move
            if back:
                self.move(actor, back)
            if fwd:
                self.move(actor, -fwd)

    def _do_move_skill(self, actor, target_rank):
        allies = self.sides[actor.side]
        i = allies.index(actor)
        j = target_rank if isinstance(target_rank, int) else i
        j = max(0, min(len(allies) - 1, j))
        if j != i and not self._reaction(actor, "block_move"):
            allies.insert(j, allies.pop(i))
            self.log(f"{actor.name} moves to rank {self.rank_of(actor)}")

    def _resolve_attack(self, actor, skill, targets):
        hero_crit = False
        riposters = []
        for tgt in targets:
            if not actor.alive:
                break
            if not tgt.alive:
                continue
            acc_m, crit_m = self.attack_crit_acc_mods(actor, tgt, skill)
            p_hit = self.hit_chance(actor, tgt, skill, acc_m)
            hit = self.rng.random() < p_hit
            if skill.can_miss and not tgt.is_corpse:
                actor.miss_streak = 0 if hit else getattr(actor, "miss_streak", 0) + 1
            crit = False
            if hit and skill.deals_damage:
                crit = self.rng.random() < self.crit_chance(actor, tgt, skill) + crit_m
            elif hit and not skill.deals_damage and skill.is_crit_valid:
                crit = self.rng.random() < self.crit_chance(actor, tgt, skill) + crit_m
            if hit:
                if skill.deals_damage:
                    lo, hi = self.damage_range(actor, tgt, skill)
                    raw = hi * self._crit_mult(actor) if crit else self.rng.uniform(lo, hi)
                    dmg = self.final_damage(raw, actor, tgt, skill)
                    self.log(f"  {'CRIT ' if crit else ''}hit {tgt.name} for {dmg}")
                    self.apply_damage(actor, tgt, dmg, crit=crit)
                else:
                    self.log(f"  hit {tgt.name}")
                if crit and tgt.is_hero and tgt.controlled and tgt.alive and actor.is_hero:
                    self.release_control(tgt)      # wiki: critting a charmed hero snaps them out
                if crit:
                    if actor.is_hero:
                        hero_crit = True
                    elif tgt.is_hero and tgt.alive:
                        self._monster_crit_stress(tgt)
            else:
                self.log(f"  miss {tgt.name}")
                if tgt.is_hero:
                    self._comment(tgt, "comment_self_missed")
            for name in self.skill_effects(actor, skill):
                self.apply_effect(name, actor, tgt, hit, crit, skill)
            if tgt.is_hero and tgt.alive and hit:
                for ally in self.allies(tgt, include_self=False):
                    self._comment(ally, "comment_ally_hit")
            if tgt.riposte is not None and tgt.alive and tgt.side != actor.side and not tgt.stunned \
                    and skill.can_be_riposted and skill.deals_damage:
                riposters.append((tgt, hit))
        if hero_crit and actor.alive:
            self._hero_crit_relief(actor)
            for ename in (actor.hclass.crit_effects if actor.hclass else ()):
                self.apply_effect(ename, actor, actor, True, True, None)
        for r, was_hit in riposters:
            if actor.alive and r.alive and r.riposte is not None:
                ch = r.riposte["hit"] if was_hit else r.riposte["miss"]
                if self.rng.random() < ch:
                    self._riposte(r, actor)

    def _crit_mult(self, actor) -> float:
        tbl = self.rules.get("player_crit_multiplier_table" if actor.is_hero else "monster_crit_multiplier_table")
        try:
            return float(tbl[0]["value"])
        except (TypeError, IndexError, KeyError):
            return 1.5

    def _riposte(self, r: Combatant, attacker: Combatant):
        sk = r.riposte_skill
        if sk is None:
            return
        rp = r.riposte
        self.log(f"{r.name} ripostes {attacker.name}")
        p = self.hit_chance(r, attacker, sk, rp.get("acc", 0.0))
        if self.rng.random() < p:
            crit = self.rng.random() < self.crit_chance(r, attacker, sk) + rp.get("crit", 0.0)
            lo, hi = self.damage_range(r, attacker, sk, (rp.get("dmg_lo", 0.0), rp.get("dmg_hi", 0.0)))
            raw = hi * self._crit_mult(r) if crit else self.rng.uniform(lo, hi)
            self.apply_damage(r, attacker, self.final_damage(raw, r, attacker, sk), crit=crit)
            if rp.get("effect") and attacker.alive:
                self.apply_effect(rp["effect"], r, attacker, True, crit, sk)
            if crit and r.is_hero:
                self._hero_crit_relief(r)
            elif crit and attacker.is_hero and attacker.alive:
                self._monster_crit_stress(attacker)

    def _resolve_support(self, actor, skill, targets):
        crit_any = False
        for tgt in targets:
            crit = False
            if skill.heal is not None:
                blocked = tgt.is_hero and tgt is not actor and self._reaction(tgt, "block_heal")
                if not blocked:
                    lo, hi = skill.heal
                    crit = skill.is_crit_valid and self.rng.random() < self.crit_chance(actor, None, skill)
                    amt = hi * 1.5 if crit else self.rng.uniform(lo, hi)
                    amt *= 1.0 + actor.sum_buffs("hp_heal_percent")
                    self.heal(tgt, amt, actor)
                    crit_any |= crit
            if tgt.is_hero and tgt is not actor and skill.heal is None and self._reaction(tgt, "block_buff"):
                continue
            for name in self.skill_effects(actor, skill):
                self.apply_effect(name, actor, tgt, True, crit, skill)
        if crit_any and actor.is_hero:
            self._hero_crit_relief(actor)

    # ================================================================ stress
    def _monster_crit_stress(self, tgt):
        mc = self.rules.get("monster_crit", {})
        if self.rng.random() < mc.get("stress_chance", 1.0):
            self.stress_damage(tgt, float(mc.get("stress_damage", 10)), None)
        for a in self.allies(tgt, include_self=False):
            if a.is_hero and self.rng.random() < mc.get("companion_stress_chance", 0.5):
                self.stress_damage(a, float(mc.get("companion_stress_damage", 5)), None)

    def _hero_crit_relief(self, actor):
        pc = self.rules.get("player_crit", {})
        if self.rng.random() < pc.get("relief_chance", 1.0):
            self.stress_heal(actor, float(pc.get("stress_relief", 3)), None)
        for a in self.allies(actor, include_self=False):
            if a.is_hero and self.rng.random() < pc.get("companion_relief_chance", 0.25):
                self.stress_heal(a, float(pc.get("companion_stress_relief", 3)), None)

    def stress_damage(self, h: Combatant, amount: float, source):
        if not h.is_hero or not h.alive or amount <= 0:
            return
        sk = self.current_skill if (source is not None and source is self.current_actor) else None
        mult = 1.0 + h.sum_buffs("stress_dmg_received_percent", "", Ctx(self, source, sk))
        if source is not None and not source.is_hero:
            mult += self.dark("stress_damage_increase")
        amount *= max(float(self.rules.get("stress_dmg_buff_min", 0.2)), mult)
        before = h.stress
        h.stress = min(200.0, h.stress + amount)
        h.peak_stress = max(h.peak_stress, h.stress)
        if source is not None and source.is_hero and source.side == h.side:
            self._stress_src = (source.cls_id, "affliction act-out")
        elif source is not None:
            self._stress_src = self._src(source, self.current_skill if source is self.current_actor else None)
        elif self.current_actor is not None and self.current_actor.side != h.side:
            self._stress_src = self._src(self.current_actor, self.current_skill)
        elif self.current_actor is not None and self.current_actor.is_hero:
            self._stress_src = (self.current_actor.cls_id, "affliction act-out")
        crossed = (before < 100 <= h.stress) or h.stress >= 200
        if before < 100 <= h.stress and h.affliction is None and h.virtue is None:
            self._resolve_check(h)
        if h.stress >= 200:
            if h.virtue:   # wiki: a virtuous hero loses the virtue and resets to 0 instead
                self.log(f"{h.name} loses {h.virtue.upper()} (stress reset)")
                self._clear_trait(h)
                h.stress = 0.0
            else:
                self._heart_attack(h)
        # Drowned anchor: wiki says the hero is released at 100 or 200 stress
        if crossed and h.alive and h.captured_by is not None and h.captured_by.mclass:
            cf = h.captured_by.mclass.get("captor_full")
            if cf and first(cf, "release_on_prisoner_affliction", False):
                self.release_prisoner(h.captured_by)

    def stress_heal(self, h: Combatant, amount: float, source):
        if not h.is_hero or not h.alive or amount <= 0:
            return
        amount *= max(0.0, 1.0 + h.sum_buffs("stress_heal_received_percent"))
        h.stress = max(0.0, h.stress - amount)
        if h.stress <= 0 and (h.affliction or h.virtue):
            self._clear_trait(h)

    def _resolve_check(self, h: Combatant):
        p_virtue = float(self.rules.get("affliction_critical_success_chance", 0.25))
        p_virtue += h.sum_buffs("resolve_check_percent")
        p_virtue = max(float(self.rules.get("affliction_min_chance", 0.05)) if p_virtue > 0 else 0.0,
                       min(0.95, p_virtue))
        traits = self.gd.traits
        if self.rng.random() < p_virtue:
            opts = [t for t, d in traits.items() if d.get("overstress_type") == "virtue" and d.get("is_generated", True)]
            tid = self.rng.choice(opts)
            h.virtue = tid
            h.stress = float(self.rules.get("stress_affliction_critically_resisted", 45.0))
            self.log(f"{h.name} becomes {tid.upper()}")
        else:
            opts = [t for t, d in traits.items() if d.get("overstress_type") == "affliction" and d.get("is_generated", True)]
            tid = self.rng.choice(opts)
            h.affliction = tid
            self.log(f"{h.name} is {tid.upper()}")
            for a in self.allies(h, include_self=False):
                pass
        for bid in traits[tid].get("buff_ids", []):
            bdef = self.gd.buffs.get(bid)
            if bdef:
                h.add_buff(buff_from_library(bdef, None, "trait"))

    def _clear_trait(self, h):
        h.affliction = h.virtue = None
        h.buffs = [b for b in h.buffs if b.source != "trait"]

    def _heart_attack(self, h: Combatant):
        h.heart_attacks += 1
        self.log(f"{h.name} suffers a HEART ATTACK")
        if h.deaths_door:
            src = self._stress_src
            self._record_death(h, "heart_attack", src[0] if src else "?", src[1] if src else "?")
            self.kill(h, None)
            return
        h.stress = HEART_ATTACK_STRESS
        h.hp = 0
        self._enter_deaths_door(h, heart_attack=True)

    # ================================================================ hp
    def heal(self, tgt: Combatant, amount: float, source):
        if not tgt.alive or tgt.is_corpse:
            return
        amount *= max(0.0, 1.0 + tgt.sum_buffs("hp_heal_received_percent"))
        amount = round(amount)
        if amount <= 0:
            return
        if tgt.shared_pool is not None:
            p = tgt.shared_pool
            p["hp"] = min(p["max"], p["hp"] + amount)
            return
        tgt.hp = min(tgt.max_hp, tgt.hp + amount)
        if tgt.is_hero and tgt.deaths_door and tgt.hp > 0:
            tgt.deaths_door = False
            tgt.buffs = [b for b in tgt.buffs if b.source != "deaths_door"]
            dd = tgt.hclass.deaths_door if tgt.hclass else {}
            key = "recovery_heart_attack_buffs" if getattr(tgt, "_dd_from_ha", False) else "recovery_buffs"
            for bid in dd.get(key, []):
                bdef = self.gd.buffs.get(bid)
                if bdef:
                    tgt.add_buff(buff_from_library(bdef, None, "mortality"))

    def apply_damage(self, actor, tgt: Combatant, amount: float, crit=False, dot=None):
        if not tgt.alive or amount <= 0:
            return
        if actor is not None:
            actor.dmg_dealt += amount
        self.last_damaged.append(tgt)
        if tgt.shared_pool is not None:
            p = tgt.shared_pool
            p["hp"] -= amount
            if p["hp"] <= 0:
                for m in list(p["members"]):
                    if m.alive:
                        self.kill(m, actor, corpse=False)
            return
        if tgt.is_hero:
            if tgt.deaths_door:
                if self.rng.random() >= min(0.87, self.resist(tgt, "death_blow")):   # wiki cap 87%
                    self.log(f"  {tgt.name} receives a DEATHBLOW")
                    if actor is not None and dot is None:
                        sk = self.current_skill.id if self.current_skill is not None else "?"
                        self._record_death(tgt, "deathblow", actor.cls_id, sk)
                    elif dot and "captor" in dot:
                        self._record_death(tgt, "captor", actor.cls_id if actor else "?", "captor")
                    else:
                        src = self._dot_src or ("?", "?")
                        self._record_death(tgt, "dot:" + "+".join(sorted(dot or ["?"])), src[0], src[1])
                    self.kill(tgt, actor)
                return
            tgt.hp -= amount
            if tgt.hp <= 0:
                tgt.hp = 0
                self._enter_deaths_door(tgt)
            return
        tgt.hp -= amount
        if tgt.hp <= 0:
            self._monster_death(tgt, actor, crit, dot)

    def _enter_deaths_door(self, h: Combatant, heart_attack=False):
        h.deaths_door = True
        h._dd_from_ha = heart_attack
        repeat = h.times_dd > 0
        h.times_dd += 1
        self.log(f"  {h.name} is at DEATH'S DOOR")
        for bid in (h.hclass.deaths_door.get("buffs", []) if h.hclass else []):
            bdef = self.gd.buffs.get(bid)
            if bdef:
                h.add_buff(buff_from_library(bdef, None, "deaths_door"))
        r = self.rules
        sfx = "_repeat" if repeat else ""
        if self.rng.random() < r.get("deaths_door_self_stress_chance" + sfx, 1.0):
            self.stress_damage(h, float(r.get("deaths_door_self_stress_dmg" + sfx, 8)), None)
        for a in self.allies(h, include_self=False):
            if a.is_hero and self.rng.random() < r.get("deaths_door_companion_stress_chance" + sfx, 0.25):
                self.stress_damage(a, float(r.get("deaths_door_companion_stress_dmg" + sfx, 4)), None)
        if h.captured_by is not None and h.captured_by.mclass:
            cf = h.captured_by.mclass.get("captor_full")
            if cf and first(cf, "release_on_prisoner_at_deaths_door", False):
                self.release_prisoner(h.captured_by)

    def _monster_death(self, m: Combatant, actor, crit, dot):
        cf = m.mclass.get("captor_full") if m.mclass else None
        if cf is not None and first(cf, "switch_class_on_death", True) is not False:
            # e.g. the Hag's cauldron: breaking it frees the hero and it reverts to empty
            self.log(f"  {m.name} is broken open")
            if m.prisoner is not None:
                self.release_prisoner(m)
            else:
                self._captor_empty(m)
            return
        dc = m.mclass.get("death_class") if m.mclass else None
        if dc and not m.is_corpse:
            mid = str(first(dc, "monster_class_id", ""))
            is_corpse = str(first(dc, "type", "")) == "corpse"
            valid = True
            if crit and not first(dc, "is_valid_on_crit", True):
                valid = False
            if dot:
                if "bleed" in dot and not first(dc, "is_valid_on_bleed_dot", False):
                    valid = False
                if "poison" in dot and not first(dc, "is_valid_on_blight_dot", False):
                    valid = False
            if not first(dc, "can_die_from_damage", True):
                valid = True
            if valid and mid in self.gd.monsters:
                if is_corpse:
                    self._kill_effects(m, actor)
                    self.log(f"  {m.name} dies, leaving a corpse")
                    self.transform(m, mid, carry_hp=False)
                    m.is_corpse = True
                    m.dots = []
                    m.stunned = False
                    m.marked = 0
                    self._unguard_all(m)
                    return
                self.log(f"  {m.name} transforms into {mid}")
                pct = _f(dc, "carry_over_hp_min_percent", 0.0)
                self.transform(m, mid, carry_hp=False)
                if pct:
                    m.hp = max(m.hp * pct, 1)
                for ename in dc.get("change_class_effects", []):
                    self.apply_effect(str(ename), m, m, True, False, None)
                return
        self.kill(m, actor, corpse=False)

    def _kill_effects(self, m, actor):
        if actor is not None and actor.is_hero and actor.alive:
            actor.kills += 1
            if self.rng.random() < float(self.rules.get("killing_blow_relief_chance", 0.5)):
                self.stress_heal(actor, float(self.rules.get("killing_blow_stress_relief", 3)), None)

    @staticmethod
    def _src(actor, skill):
        if actor is None:
            return None
        return (actor.cls_id, skill.id if skill is not None else "?")

    def _record_death(self, h, cause, killer, skill):
        if h.is_hero and h.death is None:
            h.death = {"round": self.round, "cause": cause, "killer": killer, "skill": skill}

    def kill(self, c: Combatant, actor, corpse=False):
        if not c.alive:
            return
        if c.is_hero and c.death is None:
            self._record_death(c, "other", actor.cls_id if actor else "?", "?")
        c.alive = False
        c.hp = 0
        self.log(f"  {c.name} DIES")
        self._unguard_all(c)
        if c.prisoner is not None:
            self.release_prisoner(c)
        if c.captured_by is not None:
            cap = c.captured_by
            cap.prisoner = None
            c.captured_by = None
            self._captor_empty(cap)
        side = self.sides[c.side]
        if c in side:
            side.remove(c)
        if c.is_hero:
            self.dead_heroes.append(c)
            r = self.rules
            for a in self.living_heroes():
                if self.rng.random() < r.get("death_party_stress_chance", 0.5):
                    self.stress_damage(a, float(r.get("death_party_stress_damage", 12)), None)
        else:
            if not c.is_corpse:
                self._kill_effects(c, actor)
            # life-linked minions die with their master
            for m in list(self.sides[1]):
                if m.alive and m.mclass:
                    for ll in m.mclass.get_all("life_link"):
                        if str(first(ll, "base_class", "")) == c.base_class:
                            self.kill(m, None)
            if c.mclass:
                dd = c.mclass.get("death_damage")
                if dd:
                    cls = str(first(dd, "target_base_class_id", ""))
                    for m in list(self.sides[1]):
                        if m.alive and m.base_class == cls:
                            self.apply_damage(None, m, _f(dd, "target_damage", 1))
                monster_ai.on_death(self, c)

    # ================================================================ movement
    def move(self, c: Combatant, n: int):
        """Move c back by n (negative = forward)."""
        if not c.alive or c.immobilized or n == 0 or c not in self.sides[c.side]:
            return
        side = self.sides[c.side]
        i = side.index(c)
        j = max(0, min(len(side) - 1, i + n))
        if i != j:
            side.insert(j, side.pop(i))

    # ================================================================ guard
    def clear_guard(self, guardian: Combatant):
        g = guardian.guarding
        if g is not None and g.guarded_by is guardian:
            g.guarded_by = None
        guardian.guarding = None
        guardian.guard_turns = 0

    def _unguard_all(self, c: Combatant):
        if c.guarding is not None:
            self.clear_guard(c)
        if c.guarded_by is not None:
            self.clear_guard(c.guarded_by)

    # ================================================================ capture / control
    def _captor_for(self, performer: Combatant):
        for m in self.sides[performer.side]:
            if m.alive and m.mclass and m.prisoner is None:
                ce = m.mclass.get("captor_empty")
                if ce and str(first(ce, "performing_monster_captor_base_class", "")) == performer.base_class:
                    return m
        return None

    def capture(self, performer: Combatant, hero: Combatant, eff: dict):
        captor = self._captor_for(performer)
        if captor is None or not hero.alive or not hero.is_hero or hero.captured:
            return
        ce = captor.mclass.get("captor_empty")
        full = str(first(ce, "captor_full_monster_class", ""))
        self.log(f"  {hero.name} is CAPTURED by {captor.name}")
        if full in self.gd.monsters:
            self.transform(captor, full, carry_hp=False)
        captor.prisoner = hero
        hero.captured_by = captor
        hero.times_captured += 1
        if first(eff, "capture_remove_from_party", False):
            self.sides[0].remove(hero)
            hero._removed = True
            self._unguard_all(hero)
        for ename in ce.get("capture_effects", []):
            self.apply_effect(str(ename), captor, hero, True, False, None, force=True)

    def release_prisoner(self, captor: Combatant):
        hero = captor.prisoner
        captor.prisoner = None
        if hero is None:
            return
        hero.captured_by = None
        self.log(f"  {hero.name} is released")
        cf = captor.mclass.get("captor_full") if captor.mclass else None
        if getattr(hero, "_removed", False):
            hero._removed = False
            if hero.alive:
                self.sides[0].insert(0, hero)     # wiki: freed from the pot into rank 1
        if cf:
            for ename in cf.get("release_effects", []):
                self.apply_effect(str(ename), captor, hero, True, False, None, force=True)
        if captor.alive:
            self._captor_empty(captor)

    def _captor_empty(self, captor: Combatant):
        if not captor.alive or captor.mclass is None:
            return
        cf = captor.mclass.get("captor_full")
        if cf and first(cf, "switch_class_on_death", True) is not False:
            empty = str(first(cf, "captor_empty_monster_class", ""))
            if empty in self.gd.monsters:
                self.transform(captor, empty, carry_hp=False)
        elif cf:
            empty = str(first(cf, "captor_empty_monster_class", ""))
            if empty in self.gd.monsters:
                self.transform(captor, empty, carry_hp=False)

    def control(self, hero: Combatant, turns: int):
        if not hero.is_hero or not hero.alive or hero.controlled or hero.captured:
            return
        if len([h for h in self.sides[0] if h.alive]) <= 1:
            return
        self.log(f"  {hero.name} is CONTROLLED")
        self._unguard_all(hero)
        self.sides[0].remove(hero)
        hero.side = 1
        hero.controlled = turns
        rank = hero.hclass.controlled_rank if hero.hclass else 1
        self.sides[1].insert(max(0, min(len(self.sides[1]), rank - 1)), hero)

    def release_control(self, hero: Combatant):
        if hero in self.sides[1]:
            self.sides[1].remove(hero)
        hero.side = 0
        hero.controlled = 0
        if hero.alive:
            self.sides[0].append(hero)
            self.log(f"  {hero.name} breaks free of control")

    # ================================================================ summons
    def summon(self, performer: Combatant, e: dict):
        mons = [str(x) for x in e.get("summon_monsters", [])]
        chances = [float(x) for x in e.get("summon_chances", [1.0] * len(mons))]
        limits = [int(x) for x in e.get("summon_limits", [])]
        count = int(first(e, "summon_count", 1) or 1)
        side = performer.side
        for _ in range(count):
            opts = []
            for i, mid in enumerate(mons):
                if mid not in self.gd.monsters:
                    continue
                if i < len(limits) and limits[i] > 0:
                    base = self.gd.monsters[mid].base_class
                    if sum(1 for m in self.sides[side] if m.alive and m.base_class == base) >= limits[i]:
                        continue
                size = self.gd.monsters[mid].size
                if self.side_space(side) + size > 4:
                    continue
                opts.append((mid, chances[i] if i < len(chances) else 1.0))
            if not opts:
                return
            tot = sum(c for _, c in opts)
            x = self.rng.random() * tot
            pick = opts[-1][0]
            for mid, ch in opts:
                x -= ch
                if x <= 0:
                    pick = mid
                    break
            m = build_monster(self.gd, pick)
            ranks = first(e, "summon_ranks", None)
            cur = self.sides[side]
            if ranks is None:
                cur.insert(0, m)        # summons appear in front by default
            else:
                want = min(int(ch) for ch in str(ranks))
                idx, r = 0, 1
                while idx < len(cur) and r < want:
                    r += cur[idx].size
                    idx += 1
                cur.insert(idx, m)
            self._init_monster(m)
            self.summoned += 1
            self.log(f"  {performer.name} summons {pick}")
            if first(e, "summon_does_roll_initiatives", False):
                self.turn_order.append([0, 0, m, 0])

    # ================================================================ effects
    @staticmethod
    def _is_attack_modifier(e: dict) -> bool:
        return (str(first(e, "target", "")) == "performer" and "combat_stat_buff" in e
                and ("monsterType" in e or "keyStatus" in e) and "duration" not in e)

    @staticmethod
    def _effect_condition(e: dict, target: Combatant | None) -> bool:
        mt = first(e, "monsterType")
        if mt is not None:
            if target is None or str(mt) not in target.enemy_types:
                return False
        ks = first(e, "keyStatus")
        if ks is not None:
            if target is None or not target.has_status(str(ks)):
                return False
        return True

    @staticmethod
    def _resist_kind(e: dict):
        if "stun" in e:
            return "stun"
        if "dotBleed" in e:
            return "bleed"
        if "dotPoison" in e:
            return "poison"
        if "push" in e or "pull" in e or "shuffletarget" in e or "shuffleparty" in e:
            return "move"
        if "disease" in e:
            return "disease"
        if any(k in e for k in ("capture", "control", "kill", "summon_monsters", "stress", "dotStress",
                                "tag", "torch_decrease", "torch_increase", "guard", "riposte")):
            return None
        if "combat_stat_buff" in e or "buff_ids" in e or "buff_type" in e or "debuffenemy" in e or \
                any(k in e for k in STAT_ATTRS):
            return "debuff"
        return None

    def apply_effect(self, name: str, actor: Combatant, target: Combatant, hit: bool, crit: bool,
                     skill: SkillDef | None, force: bool = False):
        m = self.meta(name)
        if m is None:
            return
        if hit and not m.on_hit:
            return
        if not hit and not m.on_miss:
            return
        if m.is_mod or not m.condition(target):
            return
        e = m.e
        if m.apply_once:
            if name in self._apply_once_keys:
                return
            self._apply_once_keys.add(name)
        self._effect_crit = crit
        tt = m.target
        if tt == "performer":
            recips = [actor]
        elif tt == "performer_group_other":
            recips = self.allies(actor, include_self=False)
        elif tt == "target_group":
            recips = self.allies(target) if target is not None else []
        elif tt == "global":
            recips = []
            self._apply_global(e)
        else:
            recips = [target] if target is not None else []
        for r in recips:
            if r is None:
                continue
            if not r.alive and not m.on_death:
                continue
            if r.is_corpse and tt == "target":
                continue
            chance = m.chance
            hostile = actor is not None and r.side != actor.side
            if hostile and not force:
                kind = m.kind
                if crit and not m.crit_noroll:
                    chance -= float(self.rules.get("effect_crit_roll_mod", -0.2))
                if kind is not None:
                    ck = CHANCE_BUFF.get(kind)
                    if ck:
                        chance += actor.sum_buffs(ck, "", Ctx(self, r, skill))
                    chance -= self.resist(r, kind, Ctx(self, actor, skill))
            elif not force and chance < 1.0 and r.is_hero and r is not actor and m.virtue_block and r.virtue:
                continue
            if not force and chance < 1.0 and self.rng.random() >= chance:
                continue
            self._apply_keys(e, actor, r, hostile, skill)

    def _apply_global(self, e):
        if "torch_increase" in e:
            self.set_torch(self.torch + _f(e, "torch_increase"))
        if "torch_decrease" in e:
            self.set_torch(self.torch - _f(e, "torch_decrease"))

    def _duration(self, e) -> int | None:
        if str(first(e, "buff_duration_type", "")) == "combat_end":
            return None
        d = first(e, "duration", None)
        return int(d) if d is not None else DEFAULT_EFFECT_DURATION

    def _apply_keys(self, e: dict, actor: Combatant, r: Combatant, hostile: bool, skill):
        name = str(first(e, "name"))
        dur = self._duration(e)
        if "torch_increase" in e or "torch_decrease" in e:
            self._apply_global(e)
        if "performer_rank_target" in e and r.alive and not getattr(r, "_removed", False):
            self.rank_targets[r.side].add(self.rank_of(r))
        if "clear_rank_target" in e:
            self.rank_targets[1 - r.side].clear()
        if "stun" in e and r.alive:
            r.stunned = True
            self._unguard_all(r) if r.guarding is not None else None
            r.riposte = None            # wiki: stun cancels guard and riposte
            self.log(f"  {r.name} STUNNED")
        if "unstun" in e:
            r.stunned = False
        xdur = 2 if self._effect_crit else 0       # wiki: crits add 2 turns to bleed/blight
        if "dotBleed" in e:
            r.dots.append(["bleed", _f(e, "dotBleed"), int(first(e, "duration", 3)) + xdur, self._src(actor, skill)])
        if "dotPoison" in e:
            r.dots.append(["poison", _f(e, "dotPoison"), int(first(e, "duration", 3)) + xdur, self._src(actor, skill)])
        if "dotStress" in e and r.is_hero:
            r.dots.append(["stress", _f(e, "dotStress"), int(first(e, "duration", 3)), self._src(actor, skill)])
        if "stress" in e:
            v = _f(e, "stress")
            if v > 0:
                self.stress_damage(r, v, actor)
            elif v < 0:
                self.stress_heal(r, -v, actor)
        if "healstress" in e:
            v = _f(e, "healstress")
            v *= 1.0 + (actor.sum_buffs("stress_heal_percent") if actor else 0.0)
            self.stress_heal(r, v, actor)
        if "heal" in e and not hostile:
            self.heal(r, _f(e, "heal"), actor)
        if "cure" in e or "cure_bleed" in e or "cure_poison" in e:
            kinds = {"bleed", "poison"} if "cure" in e else ({"bleed"} if "cure_bleed" in e else {"poison"})
            r.dots = [d for d in r.dots if d[0] not in kinds]
        if "clearDotStress" in e:
            r.dots = [d for d in r.dots if d[0] != "stress"]
        if "clear_debuff" in e:
            r.buffs = [b for b in r.buffs if b.amount >= 0 or b.duration is None]
        if "riposte" in e:
            r.riposte = {"turns": int(first(e, "duration", 3)),
                         "hit": _f(e, "riposte_on_hit_chance_add", 1.0),
                         "miss": _f(e, "riposte_on_miss_chance_add", 1.0),
                         "effect": first(e, "riposte_effect"),
                         "dmg_lo": _f(e, "damage_low_multiply"), "dmg_hi": _f(e, "damage_high_multiply"),
                         "acc": _f(e, "attack_rating_add"), "crit": _f(e, "crit_chance_add")}
        elif any(k in e for k in STAT_ATTRS):
            for k, (st, sub) in STAT_ATTRS.items():
                if k in e:
                    r.add_buff(Buff(st, sub, _f(e, k), duration=dur, source=name))
        if "clear_riposte" in e:
            r.riposte = None
        if "buff_ids" in e:
            for bid in e["buff_ids"]:
                bdef = self.gd.buffs.get(str(bid))
                if bdef:
                    r.add_buff(buff_from_library(bdef, dur, name))
        if "buff_type" in e:
            r.add_buff(Buff(str(first(e, "buff_type")), "", _f(e, "buff_amount"), duration=dur, source=name))
        if "tag" in e:
            r.marked = max(r.marked, int(first(e, "duration", 3)))
        if "untag" in e:
            r.marked = 0
        if "clearguarding" in e and r.guarding is not None:
            self.clear_guard(r)
        if "clearguarded" in e and r.guarded_by is not None:
            self.clear_guard(r.guarded_by)
        if "guard" in e:
            guardian, guarded = actor, r
            if first(e, "swap_source_and_target", False):
                guardian, guarded = r, actor
            if guardian is not guarded and guardian.alive and guarded.alive:
                if guarded.guarded_by is not None:
                    self.clear_guard(guarded.guarded_by)
                if guardian.guarding is not None:
                    self.clear_guard(guardian)
                guardian.guarding = guarded
                guardian.guard_turns = int(first(e, "duration", 3))
                guarded.guarded_by = guardian
        if "push" in e:
            self.move(r, int(_f(e, "push")))
        if "pull" in e:
            self.move(r, -int(_f(e, "pull")))
        if "shuffletarget" in e and not r.immobilized and r in self.sides[r.side]:
            side = self.sides[r.side]
            side.remove(r)
            side.insert(self.rng.randrange(len(side) + 1), r)
        if "shuffleparty" in e and r.alive:
            side = self.sides[r.side]
            fixed = [m for m in side if m.immobilized]
            mov = [m for m in side if not m.immobilized]
            self.rng.shuffle(mov)
            it = iter(mov)
            self.sides[r.side] = [m if m.immobilized else next(it) for m in side] if fixed else mov
        if "summon_monsters" in e:
            self.summon(r if r is not None else actor, e)
        if "kill" in e:
            if r.alive:
                if r is actor and skill is not None and "escape" in skill.id:
                    self.escaped = True
                    self.log(f"  {r.name} ESCAPES")
                if r.is_hero:
                    self._record_death(r, "instakill", actor.cls_id if actor else "?", skill.id if skill else "?")
                self.kill(r, None)
        if "capture" in e:
            self.capture(actor, r, e)
        if "control" in e:
            self.control(r, int(_f(e, "control", 2)))
        if "stealth" in e:
            r.stealth = max(r.stealth, int(first(e, "duration", 1)))
        if "unstealth" in e:
            r.stealth = 0
        if "immobilize" in e:
            r.immobilized = True
        if "unimmobilize" in e:
            r.immobilized = False
        if "lifedrain" in e and actor is not None:
            v = _f(e, "lifedrain")
            self.apply_damage(actor, r, v)
            self.heal(actor, v, actor)
        if "set_mode" in e:
            r.mode = str(first(e, "set_mode"))
            self.log(f"  {r.name} switches to {r.mode} mode")
