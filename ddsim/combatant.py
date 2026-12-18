"""Combatants (heroes and monsters), buffs and stat aggregation."""
from __future__ import annotations

from dataclasses import dataclass

from .gamedata import GameData, HeroClass, MonsterClass, SkillDef

RESIST_KEYS = ("stun", "poison", "bleed", "disease", "move", "debuff", "death_blow", "trap")
MONSTER_RESIST_MAP = {"stun_resist": "stun", "poison_resist": "poison", "bleed_resist": "bleed",
                      "debuff_resist": "debuff", "move_resist": "move"}
# Each resolve level adds +10% to these (per the wiki; not stored in game data files).
LEVEL_SCALED_RESISTS = ("stun", "poison", "bleed", "move", "debuff", "trap")


class Buff:
    __slots__ = ("stat_type", "sub_type", "amount", "rule_type", "rule_data", "duration", "source",
                 "fresh")

    def __init__(self, stat_type, sub_type, amount, rule_type="always", rule_data=None,
                 duration=None, source=""):
        self.stat_type = stat_type
        self.sub_type = sub_type or ""
        self.amount = float(amount)
        self.rule_type = rule_type or "always"
        self.rule_data = rule_data or {}
        self.duration = duration     # None -> lasts all combat; int -> owner turns
        self.source = source
        self.fresh = True            # applied during owner's current turn

    def __repr__(self):
        return (f"Buff({self.stat_type}/{self.sub_type} {self.amount:+g} {self.rule_type} "
                f"d={self.duration} {self.source})")


def buff_from_library(bdef: dict, duration=None, source="") -> Buff:
    return Buff(bdef["stat_type"], bdef.get("stat_sub_type", ""), bdef.get("amount", 0),
                bdef.get("rule_type", "always"), bdef.get("rule_data"), duration,
                source or bdef["id"])


@dataclass
class HeroSpec:
    """How to build a hero for a simulation."""
    cls: str
    skills: tuple = ()           # 4 combat skill ids; empty -> default loadout
    level: int = 6               # resolve level (scales resistances)
    weapon: int = 4              # 0-4 blacksmith tier
    armour: int = 4              # 0-4 blacksmith tier
    skill_level: int = 4         # 0-4 guild rank
    trinkets: tuple = ()
    stress: float = 0.0
    hp_frac: float = 1.0
    name: str = ""


class Combatant:
    _next_uid = 0

    def __init__(self):
        Combatant._next_uid += 1
        self.uid = Combatant._next_uid
        self.name = ""
        self.cls_id = ""
        self.base_class = ""
        self.is_hero = False
        self.side = 0
        self.size = 1
        self.max_hp_base = 1.0
        self.hp = 1.0
        self.base = {"def": 0.0, "prot": 0.0, "spd": 0.0, "crit": 0.0, "acc": 0.0}
        self.dmg = (0.0, 0.0)          # hero weapon damage
        self.resist = {k: 0.0 for k in RESIST_KEYS}
        self.skills: list[SkillDef] = []
        self.move_skill: SkillDef | None = None
        self.riposte_skill: SkillDef | None = None
        self.enemy_types: tuple = ()
        self.tags: tuple = ()
        self.buffs: list[Buff] = []
        self.dots: list[list] = []     # [kind, amount, turns]
        self.stunned = False
        self.marked = 0
        self.stealth = 0
        self.immobilized = False
        self.guarding: Combatant | None = None
        self.guard_turns = 0
        self.guarded_by: Combatant | None = None
        self.riposte = None            # dict(turns, hit, miss, effect, dmg_mult...)
        self.stress = 0.0
        self.affliction: str | None = None
        self.virtue: str | None = None
        self.deaths_door = False
        self.alive = True
        self.is_corpse = False
        self.turns_per_round = 1
        self.brain = "default"
        self.cooldowns: dict = {}
        self.skill_uses: dict = {}
        self.turn_skill_uses: dict = {}
        self.prisoner: Combatant | None = None
        self.captured_by: Combatant | None = None
        self.controlled = 0
        self.home_side = 0
        self.mode = None
        self.shared_pool = None
        self.life_time = 0
        self.rounds_alive = 0
        self.mclass: MonsterClass | None = None
        self.hclass: HeroClass | None = None
        self.last_skill = None
        self.turns_taken = 0
        self.spawn_round = 0
        # statistics
        self.dmg_dealt = 0.0
        self.kills = 0
        self.times_dd = 0
        self.heart_attacks = 0
        self.peak_stress = 0.0
        self.times_captured = 0
        self.death = None              # dict(round, cause, killer, skill) when a hero dies

    # ---------------------------------------------------------------- props
    @property
    def max_hp(self) -> float:
        mult = 1.0 + self.sum_buffs("combat_stat_multiply", "max_hp")
        return max(1.0, round(self.max_hp_base * mult))

    @property
    def cur_hp(self) -> float:
        return self.shared_pool["hp"] if self.shared_pool is not None else self.hp

    @property
    def hp_ratio(self) -> float:
        if self.shared_pool is not None:
            return self.shared_pool["hp"] / self.shared_pool["max"]
        return self.hp / self.max_hp

    @property
    def is_boss(self) -> bool:
        return "boss" in self.tags

    @property
    def captured(self) -> bool:
        return self.captured_by is not None

    def has_status(self, status: str) -> bool:
        s = status.lower()
        if s in ("tagged", "marked", "tag"):
            return self.marked > 0
        if s in ("stunned", "stun"):
            return self.stunned
        if s in ("poisoned", "poison", "blighted"):
            return any(d[0] == "poison" for d in self.dots)
        if s in ("bleeding", "bleed"):
            return any(d[0] == "bleed" for d in self.dots)
        if s == "guarded":
            return self.guarded_by is not None
        if s == "guarding":
            return self.guarding is not None
        if s in ("stealthed", "stealth"):
            return self.stealth > 0
        if s == "riposte":
            return self.riposte is not None
        if s == "afflicted":
            return self.affliction is not None
        if s == "virtued":
            return self.virtue is not None
        if s in ("deathsdoor", "deaths_door"):
            return self.deaths_door
        return False

    # ---------------------------------------------------------------- buffs
    def sum_buffs(self, stat_type: str, sub_type: str = "", ctx=None) -> float:
        total = 0.0
        for b in self.buffs:
            if b.stat_type == stat_type and b.sub_type == sub_type:
                if b.rule_type == "always" or rule_active(b, self, ctx):
                    total += b.amount
        return total

    def add_buff(self, buff: Buff):
        self.buffs.append(buff)

    def __repr__(self):
        st = "dead" if not self.alive else f"{self.cur_hp:.0f}/{self.max_hp:.0f}"
        extra = f" S{self.stress:.0f}" if self.is_hero else ""
        return f"<{self.name} {st}{extra}>"


# --------------------------------------------------------------------------- #
# Buff rule evaluation
# --------------------------------------------------------------------------- #
class Ctx:
    """Context for evaluating conditional buffs: who we're acting against, with what."""
    __slots__ = ("battle", "other", "skill")

    def __init__(self, battle=None, other=None, skill=None):
        self.battle = battle
        self.other = other
        self.skill = skill


def rule_active(b: Buff, owner: Combatant, ctx: Ctx | None) -> bool:
    r = b.rule_type
    data = b.rule_data or {}
    f = data.get("float", 0) or 0
    s = (data.get("string", "") or "").lower()
    if r in ("always", "in_dungeon"):
        return True
    if r in ("in_camp", "in_activity", "in_corridor", "walking_backwards"):
        return False
    if r == "hpbelow":
        return owner.hp_ratio < f
    if r == "hpabove":
        return owner.hp_ratio > f
    if r == "at_deaths_door":
        return owner.deaths_door
    if r == "afflicted":
        return owner.affliction is not None
    if r == "virtued":
        return owner.virtue is not None
    if r == "is_guarded":
        return owner.guarded_by is not None
    if r == "stress_above":
        return owner.stress > f
    if r == "in_mode":
        return owner.mode == s
    if r == "is_actor_status":
        return owner.has_status(s)
    if ctx is None:
        return False
    battle = ctx.battle
    if r == "firstroundonly":
        return battle is not None and battle.round == 1
    if r == "lightbelow":
        return battle is not None and battle.torch < f
    if r == "lightabove":
        return battle is not None and battle.torch > f
    if r == "in_rank":
        return battle is not None and battle.rank_of(owner) - 1 == int(f)
    sk = ctx.skill
    if r == "meleeonly":
        return sk is not None and sk.type == "melee"
    if r == "rangedonly":
        return sk is not None and sk.type == "ranged"
    if r == "skill":
        return sk is not None and sk.id.lower() == s
    o = ctx.other
    if o is None:
        return False
    if r in ("monsterType", "attacking_monster_type"):
        return s in o.enemy_types
    if r == "actorStatus":
        return o.has_status(s)
    if r == "monsterSize":
        return o.size >= int(f or 2)
    if r == "monster_type_count_min":
        if battle is None:
            return False
        return sum(1 for m in battle.sides[1] if s in m.enemy_types) >= f
    return False


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def build_hero(gd: GameData, spec: HeroSpec, default_skills: tuple) -> Combatant:
    hc = gd.hero(spec.cls)
    c = Combatant()
    c.is_hero = True
    c.side = c.home_side = 0
    c.hclass = hc
    c.cls_id = c.base_class = hc.id
    c.name = spec.name or hc.id
    w = hc.weapons[min(spec.weapon, len(hc.weapons) - 1)]
    a = hc.armours[min(spec.armour, len(hc.armours) - 1)]
    c.max_hp_base = a["hp"]
    c.base = {"def": a["def"], "prot": a["prot"], "spd": w["spd"] + a["spd"], "crit": w["crit"],
              "acc": w["atk"]}
    c.dmg = w["dmg"]
    for k in RESIST_KEYS:
        c.resist[k] = hc.resistances.get(k, 0.0)
        if k in LEVEL_SCALED_RESISTS:
            c.resist[k] += 0.10 * spec.level
    sids = tuple(spec.skills) or default_skills
    for sid in sids:
        if sid not in hc.skills:
            raise KeyError(f"{hc.id} has no skill '{sid}'. Skills: {', '.join(hc.skills)}")
        c.skills.append(hc.skill(sid, spec.skill_level))
    # Abomination's transform is free and doesn't take a skill slot in-game
    if "transform" in hc.skills and "transform" not in sids:
        c.skills.append(hc.skill("transform", spec.skill_level))
    c.move_skill = hc.move_skill
    c.riposte_skill = hc.riposte_skill
    c.tags = hc.tags
    if hc.modes:
        c.mode = next((m for m, a2 in hc.modes.items() if a2.get("is_raid_default")), None)
    for tid in spec.trinkets:
        apply_trinket(gd, c, tid)
    c.hp = max(1.0, round(c.max_hp * spec.hp_frac))
    c.stress = spec.stress
    return c


def apply_trinket(gd: GameData, c: Combatant, tid: str):
    t = gd.trinkets.get(tid)
    if t is None:
        raise KeyError(f"Unknown trinket '{tid}'")
    for bid in t.get("buffs", []):
        bdef = gd.buffs.get(bid)
        if bdef:
            c.add_buff(buff_from_library(bdef, None, f"trinket:{tid}"))


def build_monster(gd: GameData, mid: str) -> Combatant:
    mc = gd.monster(mid)
    c = Combatant()
    c.is_hero = False
    c.side = c.home_side = 1
    c.mclass = mc
    c.cls_id = mc.id
    c.base_class = mc.base_class
    c.name = mc.id
    c.size = mc.size
    st = mc.stats
    c.max_hp_base = st.get("hp", 1)
    c.hp = c.max_hp_base
    c.base = {"def": st.get("def", 0.0), "prot": st.get("prot", 0.0), "spd": st.get("spd", 0.0),
              "crit": 0.0, "acc": 0.0}
    for k, rk in MONSTER_RESIST_MAP.items():
        c.resist[rk] = st.get(k, 0.0)
    c.resist["death_blow"] = 0.0
    c.skills = list(mc.skills.values())
    rs = mc.get_all("_riposte_skill")
    c.riposte_skill = rs[0] if rs else None
    c.enemy_types = mc.enemy_types
    c.tags = mc.tags
    c.turns_per_round = mc.turns_per_round
    c.brain = mc.brain
    lt = mc.get("life_time")
    if lt:
        c.life_time = int(lt.get("alive_round_limit", [0])[0])
    return c
