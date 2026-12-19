"""Loads Darkest Dungeon game data straight from the installed game files.

Everything the simulator knows about heroes, monsters, skills, effects, buffs,
monster AI and combat constants comes from here, so the numbers match the game.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
from dataclasses import dataclass, field

from .parser import first, parse_file

DEFAULT_GAME_DIR = r"C:\Program Files (x86)\Steam\steamapps\common\DarkestDungeon"
CACHE_VERSION = 4


def game_dir() -> str:
    return os.environ.get("DD_GAME_DIR", DEFAULT_GAME_DIR)


# --------------------------------------------------------------------------- #
# Skill definitions
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TargetSpec:
    def __deepcopy__(self, memo):   # static game data: share, don't copy
        return self

    side: str            # "enemy", "ally" or "self"
    ranks: frozenset     # 1-based ranks that may be targeted
    aoe: bool = False
    random: bool = False  # "?" targets: random among valid


def parse_target(raw) -> TargetSpec:
    s = "" if raw is None else str(raw)
    if s == "" or s == "True":  # empty target = self
        return TargetSpec("self", frozenset())
    side = "enemy"
    aoe = rnd = False
    while s and s[0] in "@~?":
        c, s = s[0], s[1:]
        if c == "@":
            side = "ally"
        elif c == "~":
            aoe = True
        else:
            rnd = True
    ranks = frozenset(int(ch) for ch in s if ch.isdigit())
    return TargetSpec(side, ranks, aoe, rnd)


def parse_ranks(raw) -> frozenset:
    if raw is None:
        return frozenset()
    return frozenset(int(ch) for ch in str(raw) if ch.isdigit())


@dataclass
class SkillDef:
    def __deepcopy__(self, memo):   # static game data: share, don't copy
        return self

    id: str
    level: int
    type: str
    atk: float
    crit: float
    launch: frozenset
    target: TargetSpec
    effects: tuple = ()
    dmg_pct: float = 0.0          # heroes: modifier on weapon damage
    dmg_range: tuple | None = None  # monsters: absolute damage
    heal: tuple | None = None
    move: tuple = (0, 0)          # (back, forward) self-move after use
    per_battle_limit: int = 0
    per_turn_limit: int = 0
    extra_targets_count: int = 0
    extra_targets_chance: float = 0.0
    ignore_guard: bool = False
    ignore_protection: bool = False
    ignore_stealth: bool = False
    can_miss: bool = True
    is_crit_valid: bool = True
    can_be_riposted: bool = True
    self_target_valid: bool = False
    valid_modes: tuple = ()
    human_effects: tuple = ()
    beast_effects: tuple = ()
    is_move_skill: bool = False
    is_continue_turn: bool = False

    @property
    def is_attack(self) -> bool:
        return self.target.side == "enemy" and not self.is_move_skill

    @property
    def deals_damage(self) -> bool:
        if not self.is_attack:
            return False
        if self.dmg_range is not None:
            return self.dmg_range[1] > 0
        return self.dmg_pct > -1.0


def _tuple(attrs, name):
    return tuple(str(v) for v in attrs.get(name, []))


def make_skill(attrs: dict, is_hero: bool, move_skill: bool = False) -> SkillDef:
    dmg = attrs.get("dmg", [0])
    dmg_pct, dmg_range = 0.0, None
    if is_hero:
        dmg_pct = float(dmg[0]) if dmg else 0.0
    else:
        if len(dmg) >= 2:
            dmg_range = (float(dmg[0]), float(dmg[1]))
        else:
            dmg_range = (0.0, 0.0)
    heal = attrs.get("heal")
    mv = attrs.get("move", [0, 0])
    mv = (int(mv[0]), int(mv[1]) if len(mv) > 1 else 0)
    return SkillDef(
        id=str(first(attrs, "id")),
        level=int(first(attrs, "level", 0) or 0),
        type=str(first(attrs, "type", "melee")),
        atk=float(first(attrs, "atk", 0) or 0),
        crit=float(first(attrs, "crit", 0) or 0),
        launch=parse_ranks(first(attrs, "launch")),
        target=parse_target(first(attrs, "target")) if not move_skill else TargetSpec("self", frozenset()),
        effects=_tuple(attrs, "effect"),
        dmg_pct=dmg_pct,
        dmg_range=dmg_range,
        heal=(float(heal[0]), float(heal[1])) if heal else None,
        move=mv,
        per_battle_limit=int(first(attrs, "per_battle_limit", 0) or 0),
        per_turn_limit=int(first(attrs, "per_turn_limit", 0) or 0),
        extra_targets_count=int(first(attrs, "extra_targets_count", 0) or 0),
        extra_targets_chance=float(first(attrs, "extra_targets_chance", 0) or 0),
        ignore_guard=bool(first(attrs, "ignore_guard", False)),
        ignore_protection=bool(first(attrs, "ignore_protection", False)),
        ignore_stealth=bool(first(attrs, "ignore_stealth", False)),
        can_miss=bool(first(attrs, "can_miss", True)),
        is_crit_valid=bool(first(attrs, "is_crit_valid", True)),
        can_be_riposted=bool(first(attrs, "can_be_riposted", True)),
        self_target_valid=bool(first(attrs, "self_target_valid", False)),
        valid_modes=_tuple(attrs, "valid_modes"),
        human_effects=_tuple(attrs, "human_effects"),
        beast_effects=_tuple(attrs, "beast_effects"),
        is_move_skill=move_skill,
        is_continue_turn=bool(first(attrs, "is_continue_turn", False)),
    )


# --------------------------------------------------------------------------- #
# Hero / monster classes
# --------------------------------------------------------------------------- #
@dataclass
class HeroClass:
    def __deepcopy__(self, memo):   # static game data: share, don't copy
        return self

    id: str
    resistances: dict
    weapons: list
    armours: list
    skills: dict                 # skill_id -> {level: SkillDef}
    move_skill: SkillDef | None
    riposte_skill: SkillDef | None
    tags: tuple
    crit_effects: tuple
    deaths_door: dict
    modes: dict
    controlled_rank: int = 1

    def skill(self, sid: str, level: int) -> SkillDef:
        levels = self.skills[sid]
        if level in levels:
            return levels[level]
        return levels[max(levels)]


@dataclass
class MonsterClass:
    def __deepcopy__(self, memo):   # static game data: share, don't copy
        return self

    id: str
    base_class: str
    size: int
    enemy_types: tuple
    stats: dict
    skills: dict                 # skill_id -> SkillDef
    turns_per_round: int
    brain: str
    tags: tuple
    raw: dict = field(default_factory=dict)  # every other key -> attrs (list of dicts)

    def get(self, key):
        v = self.raw.get(key)
        return v[0] if v else None

    def get_all(self, key):
        return self.raw.get(key, [])


def _load_hero(path: str) -> HeroClass:
    lines = parse_file(path)
    hid = os.path.basename(path).split(".")[0]
    res, weapons, armours, skills, tags = {}, [], [], {}, []
    move_skill = riposte = None
    crit_effects, deaths_door, modes = (), {}, {}
    controlled_rank = 1
    for key, a in lines:
        if key == "resistances":
            res = {k: float(v[0]) for k, v in a.items() if v}
        elif key == "weapon":
            weapons.append({"atk": float(first(a, "atk", 0)), "dmg": (float(a["dmg"][0]), float(a["dmg"][1])),
                            "crit": float(first(a, "crit", 0)), "spd": float(first(a, "spd", 0))})
        elif key == "armour":
            armours.append({"def": float(first(a, "def", 0)), "prot": float(first(a, "prot", 0)),
                            "hp": float(first(a, "hp", 1)), "spd": float(first(a, "spd", 0))})
        elif key == "combat_skill":
            sk = make_skill(a, True)
            skills.setdefault(sk.id, {})[sk.level] = sk
        elif key == "combat_move_skill":
            move_skill = make_skill(a, True, move_skill=True)
        elif key == "riposte_skill":
            riposte = make_skill(a, True)
        elif key == "tag":
            tags.append(str(first(a, "id")))
        elif key == "crit":
            crit_effects = _tuple(a, "effects")
        elif key == "deaths_door":
            deaths_door = {k: [str(x) for x in v] for k, v in a.items()}
        elif key == "mode":
            modes[str(first(a, "id"))] = a
        elif key == "controlled":
            controlled_rank = int(first(a, "target_rank", 1))
    return HeroClass(hid, res, weapons, armours, skills, move_skill, riposte, tuple(tags),
                     crit_effects, deaths_door, modes, controlled_rank)


_MONSTER_SPECIAL = {"display", "enemy_type", "stats", "skill", "initiative", "monster_brain", "tag",
                    "personality", "loot"}


def _load_monster(path: str) -> MonsterClass:
    lines = parse_file(path)
    mid = os.path.basename(path).split(".")[0]
    size, types, stats, skills, turns, brain, tags = 1, [], {}, {}, 1, "default", []
    raw: dict = {}
    for key, a in lines:
        if key == "display":
            size = int(first(a, "size", 1))
        elif key == "enemy_type":
            types.append(str(first(a, "id")))
        elif key == "stats":
            stats = {k: float(v[0]) for k, v in a.items() if v}
        elif key == "skill":
            sk = make_skill(a, False)
            skills[sk.id] = sk
        elif key == "initiative":
            turns = int(first(a, "number_of_turns_per_round", 1))
        elif key == "monster_brain":
            brain = str(first(a, "id"))
        elif key == "tag":
            tags.append(str(first(a, "id")))
        else:
            raw.setdefault(key, []).append(a)
        if key == "riposte_skill":
            raw["_riposte_skill"] = [make_skill(a, False)]
        if key == "personality":
            raw.setdefault("personality", [])
    base = mid
    if len(mid) > 2 and mid[-2] == "_" and mid[-1] in "ABCDE":
        base = mid[:-2]
    return MonsterClass(mid, base, size, tuple(types), stats, skills, turns, brain, tuple(tags), raw)


# --------------------------------------------------------------------------- #
# Encounters
# --------------------------------------------------------------------------- #
def _load_mash(path: str) -> dict:
    groups: dict[str, list] = {}
    for key, a in parse_file(path):
        entry = {"types": [str(t) for t in a.get("types", [])], "chance": float(first(a, "chance", 1)),
                 "name": str(first(a, "name", ""))}
        groups.setdefault(key, []).append(entry)
    return groups


# --------------------------------------------------------------------------- #
# GameData container
# --------------------------------------------------------------------------- #
@dataclass
class GameData:
    def __deepcopy__(self, memo):   # static game data: share, don't copy
        return self

    heroes: dict
    monsters: dict
    effects: dict
    buffs: dict
    brains: dict
    traits: dict
    rules: dict
    mash: dict                  # "weald.5" -> groups
    trinkets: dict = field(default_factory=dict)

    def monster(self, mid: str) -> MonsterClass:
        try:
            return self.monsters[mid]
        except KeyError:
            raise KeyError(f"Unknown monster '{mid}'. Try `python -m ddsim list monsters`.") from None

    def hero(self, hid: str) -> HeroClass:
        try:
            return self.heroes[hid]
        except KeyError:
            raise KeyError(f"Unknown hero '{hid}'. Known: {', '.join(sorted(self.heroes))}") from None


def _load_effects(path: str) -> dict:
    effects = {}
    for key, a in parse_file(path):
        if key == "effect":
            name = str(first(a, "name"))
            effects[name] = a
    return effects


def build(gdir: str | None = None) -> GameData:
    gdir = gdir or game_dir()
    if not os.path.isdir(gdir):
        raise FileNotFoundError(f"Darkest Dungeon not found at {gdir}. Set DD_GAME_DIR.")
    j = lambda *p: os.path.join(gdir, *p)

    heroes = {}
    for p in glob.glob(j("heroes", "*", "*.info.darkest")):
        h = _load_hero(p)
        heroes[h.id] = h

    monsters = {}
    for p in glob.glob(j("monsters", "*", "*", "*.info.darkest")):
        m = _load_monster(p)
        monsters[m.id] = m

    effects = {}
    for p in glob.glob(j("effects", "*.effects.darkest")):
        effects.update(_load_effects(p))

    buffs = {}
    for p in glob.glob(j("shared", "buffs", "*.buffs.json")):
        with open(p, encoding="utf-8") as fh:
            for b in json.load(fh).get("buffs", []):
                buffs[b["id"]] = b

    with open(j("raid", "ai", "base.monster_brains.json"), encoding="utf-8") as fh:
        brains = {b["id"]: b for b in json.load(fh)["monster_brains"]}
    with open(j("shared", "trait", "trait_library.json"), encoding="utf-8") as fh:
        traits = {t["id"]: t for t in json.load(fh)["traits"]}
    with open(j("shared", "rules.json"), encoding="utf-8") as fh:
        rules = json.load(fh)

    mash = {}
    for p in glob.glob(j("dungeons", "*", "*.mash.darkest")):
        name = os.path.basename(p).replace(".mash.darkest", "")
        mash[name] = _load_mash(p)

    trinkets = {}
    for p in glob.glob(j("trinkets", "*.trinkets.json")):
        try:
            with open(p, encoding="utf-8") as fh:
                for t in json.load(fh).get("entries", []):
                    trinkets[t["id"]] = t
        except (ValueError, KeyError):
            pass

    return GameData(heroes, monsters, effects, buffs, brains, traits, rules, mash, trinkets)


_CACHE: GameData | None = None


def _cache_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, ".cache", f"gamedata_v{CACHE_VERSION}.pkl")


def load(rebuild: bool = False) -> GameData:
    """Return game data, using an on-disk pickle cache for fast startup."""
    global _CACHE
    if _CACHE is not None and not rebuild:
        return _CACHE
    cp = _cache_path()
    if not rebuild and os.path.exists(cp):
        try:
            with open(cp, "rb") as fh:
                _CACHE = pickle.load(fh)
            return _CACHE
        except Exception:
            pass
    _CACHE = build()
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    with open(cp, "wb") as fh:
        pickle.dump(_CACHE, fh)
    return _CACHE
