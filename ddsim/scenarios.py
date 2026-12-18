"""Named encounters and multi-fight missions.

Monster lists are in rank order (rank 1 first), using the game's own boss and
encounter definitions from the `*.mash.darkest` files.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --- single fights -----------------------------------------------------------
# {L} is replaced by the difficulty letter: A=apprentice, B=veteran, C=champion.
BOSS_TEMPLATES = {
    "hag": (["cauldron_empty_{L}", "hag_{L}"], "The Hag (Weald)"),
    "brigand_pounder": (["brigand_cutthroat_{L}", "brigand_cannon_{L}", "brigand_fuseman_{L}",
                         "brigand_fusilier_{L}"], "Brigand Pounder (Weald)"),
    "necromancer": (["necromancer_{L}"], "Necromancer Apprentice (Ruins)"),
    "prophet": (["pew_small_{L}", "pew_medium_{L}", "pew_large_{L}", "prophet_{L}"], "The Prophet (Ruins)"),
    "siren": (["siren_{L}"], "The Siren (Cove)"),
    "drowned_crew": (["drowned_captain_{L}"], "The Drowned Crew (Cove)"),
    "swine_prince": (["swine_prince_{L}", "swine_piglet_{L}"], "Swine Prince & Wilbur (Warrens)"),
    "formless_flesh": (["formless_melee_{L}", "formless_guard_{L}", "formless_weak_{L}", "formless_ranged_{L}"],
                       "Formless Flesh (Warrens)"),
    "shrieker": (["nest_{L}", "crow_{L}"], "The Shrieker"),
    "shambler": (["shambler_{L}"], "The Shambler"),
    "collector": (["collector_{L}"], "The Collector"),
}

FIXED_FIGHTS = {
    "vvulf": (["brigand_sapper_D", "brigand_barrel_D"], "Fangs of Vvulf (Hamlet invasion)", 100),
    "dd1_boss": (["shuffler_D", "cultist_shrouded_D"], "DD1 final: Shuffling Horror", 100),
    "dd2_warlord": (["templar_melee_mb_D", "errant_flesh_bat_D", "errant_flesh_bat_D"],
                    "DD2 beacon: Templar Warlord + bats", 100),
    "dd2_impaler": (["errant_flesh_dog_D", "errant_flesh_dog_D", "templar_ranged_mb_D"],
                    "DD2 beacon: dogs + Templar Impaler", 100),
    "dd2_both": (["templar_melee_mb_D", "templar_ranged_mb_D"], "DD2 beacon: Warlord + Impaler", 100),
    "dd3_cyst": (["cyst_D", "cell_white_D"], "DD3 final: Mammoth Cyst + White Cell", 100),
    "dd3_warlord": (["templar_melee_D"], "DD3: Templar Warlord", 100),
    "dd3_impaler": (["templar_ranged_D"], "DD3: Templar Impaler", 100),
    "dd4_heart": (["ancestor_small_D"], "DD4 final: Shadow of the Ancestor / Heart of Darkness", 100),
}


@dataclass
class Fight:
    monsters: list
    name: str = ""
    torch: float | None = None


@dataclass
class Camp:
    """Between-fight recovery, standing in for camping skills and food."""
    heal_pct: float = 0.30
    stress_heal: float = 25.0


@dataclass
class RandomFight:
    mash: str            # e.g. "darkestdungeon.6"
    prefix: str          # named encounter prefix, e.g. "dd_quest_1_mash"
    name: str = ""


@dataclass
class Scenario:
    key: str
    title: str
    steps: list = field(default_factory=list)   # Fight | RandomFight | Camp
    torch: float = 100.0

    @property
    def is_gauntlet(self) -> bool:
        return len([s for s in self.steps if not isinstance(s, Camp)]) > 1


def _mash(prefix, n):
    return [RandomFight("darkestdungeon.6", prefix, f"{prefix} room") for _ in range(n)]


MISSIONS = {
    "dd1_mission": ("DD1 'Hold the Line' - corridor/room fights then the Shuffling Horror",
                    lambda: _mash("dd_quest_1_mash", 2) + [Camp()] + _mash("dd_quest_1_mash", 2)
                    + [Fight(FIXED_FIGHTS["dd1_boss"][0], "Shuffling Horror")]),
    "dd2_mission": ("DD2 'Beacons' - cultist fights and the three Templar beacon guards",
                    lambda: _mash("dd_quest_2_mash", 1) + [Fight(FIXED_FIGHTS["dd2_warlord"][0], "Warlord beacon")]
                    + _mash("dd_quest_2_mash", 1) + [Camp()]
                    + [Fight(FIXED_FIGHTS["dd2_impaler"][0], "Impaler beacon")]
                    + _mash("dd_quest_2_mash", 1) + [Fight(FIXED_FIGHTS["dd2_both"][0], "Warlord+Impaler beacon")]),
    "dd2_beacons": ("DD2 'Light the Way' - all three Templar beacon fights back to back, no camping",
                    lambda: [Fight(FIXED_FIGHTS["dd2_warlord"][0], "Warlord beacon"),
                             Fight(FIXED_FIGHTS["dd2_impaler"][0], "Impaler beacon"),
                             Fight(FIXED_FIGHTS["dd2_both"][0], "Warlord+Impaler beacon")]),
    "dd2_beacons_patch": ("DD2 'Light the Way' - beacon fights with light patch-up between "
                          "(food/bandages/stalling: +25% HP, -15 stress, death's door cleared)",
                          lambda: [Fight(FIXED_FIGHTS["dd2_warlord"][0], "Warlord beacon"), Camp(0.25, 15.0),
                                   Fight(FIXED_FIGHTS["dd2_impaler"][0], "Impaler beacon"), Camp(0.25, 15.0),
                                   Fight(FIXED_FIGHTS["dd2_both"][0], "Warlord+Impaler beacon")]),
    "dd2_beacons_rest": ("DD2 'Light the Way' - beacon fights with full recovery between (upper bound)",
                         lambda: [Fight(FIXED_FIGHTS["dd2_warlord"][0], "Warlord beacon"), Camp(1.0, 200.0),
                                  Fight(FIXED_FIGHTS["dd2_impaler"][0], "Impaler beacon"), Camp(1.0, 200.0),
                                  Fight(FIXED_FIGHTS["dd2_both"][0], "Warlord+Impaler beacon")]),
    "dd3_mission": ("DD3 'Teleporter' - flesh fights, Templars, Mammoth Cyst",
                    lambda: _mash("dd_quest_3_mash", 2) + [Fight(FIXED_FIGHTS["dd3_warlord"][0], "Templar Warlord")]
                    + [Camp()] + _mash("dd_quest_3_mash", 1)
                    + [Fight(FIXED_FIGHTS["dd3_impaler"][0], "Templar Impaler")]
                    + [Fight(FIXED_FIGHTS["dd3_cyst"][0], "Mammoth Cyst")]),
    "dd4_mission": ("DD4 'Come Home' - the Heart of Darkness", lambda: [Fight(FIXED_FIGHTS["dd4_heart"][0], "Heart")]),
}

LEVELS = {"A": "apprentice", "B": "veteran", "C": "champion", "D": "darkest"}


def get(key: str) -> Scenario:
    """Resolve a scenario key.

    Accepts: boss names (``hag`` = champion), ``hag_A``/``hag_B`` for lower levels,
    fixed fights, missions, or a custom comma list of monster ids
    (``custom:skeleton_defender_C,skeleton_arbalist_C``).
    """
    k = key.strip()
    if k.startswith("custom:"):
        mons = [m.strip() for m in k[7:].split(",") if m.strip()]
        return Scenario(k, "Custom: " + ", ".join(mons), [Fight(mons, "custom")])
    if k in MISSIONS:
        title, build = MISSIONS[k]
        return Scenario(k, title, build())
    if k in FIXED_FIGHTS:
        mons, title, torch = FIXED_FIGHTS[k]
        return Scenario(k, title, [Fight(list(mons), title)], torch)
    base, lvl = k, "C"
    if len(k) > 2 and k[-2] == "_" and k[-1] in "ABCD" and k[:-2] in BOSS_TEMPLATES:
        base, lvl = k[:-2], k[-1]
    if base in BOSS_TEMPLATES:
        tmpl, title = BOSS_TEMPLATES[base]
        mons = [m.format(L=lvl) for m in tmpl]
        return Scenario(k, f"{title} [{LEVELS.get(lvl, lvl)}]", [Fight(mons, title)])
    raise KeyError(f"Unknown scenario '{key}'. Try `python -m ddsim list scenarios`.")


def all_keys() -> list[tuple[str, str]]:
    out = []
    for k, (_, t) in BOSS_TEMPLATES.items():
        out.append((k, f"{t} [champion]  (also {k}_A, {k}_B)"))
    for k, v in FIXED_FIGHTS.items():
        out.append((k, v[1]))
    for k, v in MISSIONS.items():
        out.append((k, v[0]))
    return out


def resolve_random(gd, rf: RandomFight, rng) -> Fight:
    groups = gd.mash.get(rf.mash, {})
    pool = [e for e in groups.get("named", []) if e["name"].startswith(rf.prefix)]
    if not pool:
        raise KeyError(f"No encounters with prefix {rf.prefix} in {rf.mash}")
    e = rng.choice(pool)
    return Fight(list(e["types"]), e["name"])
