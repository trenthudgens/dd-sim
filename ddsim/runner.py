"""Run many simulations and aggregate results."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from . import gamedata, scenarios
from .battle import Battle
from .combatant import HeroSpec, build_hero
from .hero_ai import DEFAULT_LOADOUTS, HERO_ALIASES, HeroAI


# --------------------------------------------------------------------------- #
# Teams
# --------------------------------------------------------------------------- #
@dataclass
class Team:
    heroes: list            # list[HeroSpec], rank 1 first
    rules: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    name: str = ""
    ai: str = ""            # "" / "utility" or "lookahead[:k=4,n=6,h=2]"

    def label(self) -> str:
        base = self.name or " / ".join(
            (h.name or h.cls) + (f"[{','.join(h.skills)}]" if h.skills else "") for h in self.heroes)
        return base + (f"  [{self.ai}]" if self.ai and self.ai != "utility" else "")


def make_ai(spec: str, rules=None, weights=None, seed: int = 0):
    """Build the hero AI named by `spec`: "utility" (default) or "lookahead[:k=..,n=..,h=..]"."""
    spec = (spec or "utility").strip()
    name, _, opts = spec.partition(":")
    if name in ("", "utility", "greedy"):
        return HeroAI(rules, weights)
    if name in ("lookahead", "mc", "rollout"):
        from .lookahead import LookaheadAI
        kw = dict(kv.split("=", 1) for kv in opts.split(",") if "=" in kv)
        return LookaheadAI(rules, weights, candidates=int(kw.get("k", 4)), rollouts=int(kw.get("n", 6)),
                           horizon=int(kw.get("h", 2)), seed=seed)
    raise ValueError(f"unknown AI '{spec}' (use utility or lookahead[:k=4,n=6,h=2])")


def parse_team(text: str) -> Team:
    """Parse ``"crusader,vestal[divine_grace,gods_comfort,judgement,dazzling_light],..."``.

    Rank 1 first. Per-hero options in braces: ``hellion{level=5,weapon=3}``.
    A path to a ``.json`` team file is also accepted.
    """
    if text.endswith(".json") and os.path.exists(text):
        return load_team_file(text)
    ai = ""
    text = text.strip()
    if text.startswith("@"):                  # "@lookahead:k=3 crusader,hellion,..." picks the AI
        ai, _, text = text[1:].partition(" ")
    heroes = []
    for part in _split_top(text):
        heroes.append(_parse_hero(part.strip()))
    return Team(heroes, ai=ai)


def _split_top(s: str):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return out


def _parse_hero(s: str) -> HeroSpec:
    opts, skills = {}, ()
    if "{" in s:
        s, rest = s.split("{", 1)
        for kv in rest.rstrip("}").split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                opts[k.strip()] = v.strip()
    if "[" in s:
        s, rest = s.split("[", 1)
        skills = tuple(x.strip() for x in rest.rstrip("]").split(",") if x.strip())
    cls = HERO_ALIASES.get(s.strip().lower(), s.strip().lower())
    spec = HeroSpec(cls=cls, skills=skills)
    for k, v in opts.items():
        if k == "trinkets":
            spec.trinkets = tuple(t for t in v.split("+") if t)
        elif k == "name":
            spec.name = v
        elif k in ("stress", "hp_frac"):
            setattr(spec, k, float(v))
        else:
            setattr(spec, k, int(v))
    return spec


def load_team_file(path: str) -> Team:
    """JSON team file::

        {"name": "...", "heroes": [{"cls": "crusader", "skills": [...], "level": 6,
          "weapon": 4, "armour": 4, "skill_level": 4, "trinkets": [...], "name": "Reynauld",
          "rules": ["stunning_blow @boss if round == 1"]}, ...],
         "weights": {"stun": 1.2}}
    """
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    heroes, rules = [], {}
    for i, h in enumerate(d["heroes"]):
        cls = HERO_ALIASES.get(h["cls"].lower(), h["cls"].lower())
        name = h.get("name") or ""
        spec = HeroSpec(cls=cls, skills=tuple(h.get("skills", ())), level=h.get("level", 6),
                        weapon=h.get("weapon", 4), armour=h.get("armour", 4),
                        skill_level=h.get("skill_level", 4), trinkets=tuple(h.get("trinkets", ())),
                        stress=h.get("stress", 0.0), hp_frac=h.get("hp_frac", 1.0), name=name)
        heroes.append(spec)
        if h.get("rules"):
            rules[name or cls] = list(h["rules"])
    return Team(heroes, rules, d.get("weights", {}), d.get("name", ""))


def _unique_names(specs):
    seen = Counter(s.cls for s in specs)
    idx = Counter()
    out = []
    for s in specs:
        if s.name:
            out.append(s)
            continue
        idx[s.cls] += 1
        name = s.cls if seen[s.cls] == 1 else f"{s.cls}{idx[s.cls]}"
        out.append(HeroSpec(**{**s.__dict__, "name": name}))
    return out


# --------------------------------------------------------------------------- #
# Single runs
# --------------------------------------------------------------------------- #
def run_once(team: Team, scenario: scenarios.Scenario, seed: int, log: bool = False,
             torch: float | None = None, max_rounds: int = 60) -> dict:
    gd = gamedata.load()
    rng = random.Random(seed)
    specs = _unique_names(team.heroes)
    heroes = [build_hero(gd, s, DEFAULT_LOADOUTS.get(s.cls, ())) for s in specs]
    ai = make_ai(team.ai, team.rules, team.weights, seed)
    fights = []
    outcome = "win"
    lines = []
    rounds = 0
    for step in scenario.steps:
        if isinstance(step, scenarios.Camp):
            _camp(heroes, step)
            continue
        fight = scenarios.resolve_random(gd, step, rng) if isinstance(step, scenarios.RandomFight) else step
        alive = [h for h in heroes if h.alive]
        if not alive:
            outcome = "loss"
            break
        _reset_for_fight(alive)
        t = torch if torch is not None else (fight.torch if fight.torch is not None else scenario.torch)
        b = Battle(gd, alive, fight.monsters, rng, ai, torch=t, max_rounds=max_rounds, log=log)
        res = b.run()
        rounds += res["rounds"]
        fights.append({"name": fight.name, "monsters": fight.monsters, "outcome": res["outcome"],
                       "rounds": res["rounds"]})
        if log:
            lines.append(f"===== {fight.name}: {', '.join(fight.monsters)} =====")
            lines.extend(res["log"])
            lines.append(f"----- {res['outcome'].upper()} after {res['rounds']} rounds -----")
        for h in heroes:
            if h.captured_by is not None:  # still in a cauldron when the fight ends: freed
                h.captured_by = None
        if res["outcome"] != "win":
            outcome = res["outcome"]
            break
    return {
        "seed": seed,
        "outcome": outcome,
        "rounds": rounds,
        "fights": fights,
        "fights_won": sum(1 for f in fights if f["outcome"] == "win"),
        "heroes": [{
            "name": h.name, "cls": h.cls_id, "alive": h.alive, "hp": h.hp, "max_hp": h.max_hp,
            "stress": h.stress, "affliction": h.affliction, "virtue": h.virtue,
            "deaths_door": h.times_dd, "heart_attacks": h.heart_attacks, "dmg": h.dmg_dealt,
            "kills": h.kills, "peak_stress": h.peak_stress, "captured": h.times_captured,
            "death": h.death,
        } for h in heroes],
        "log": lines,
    }


def _reset_for_fight(heroes):
    for h in heroes:
        h.side = 0
        h.controlled = 0
        h.stunned = False
        h.marked = 0
        h.stealth = 0
        h.immobilized = False
        h.guarding = h.guarded_by = None
        h.riposte = None
        h.dots = []
        h.captured_by = None
        h.skill_uses = {}
        h.cooldowns = {}
        h.mode = next((m for m, a in h.hclass.modes.items() if a.get("is_raid_default")), None) \
            if h.hclass and h.hclass.modes else None
        # keep permanent buffs (trinkets, traits, mortality, death's door); drop combat ones
        h.buffs = [b for b in h.buffs if b.source.startswith("trinket:") or b.source in
                   ("trait", "mortality", "deaths_door")]


def _camp(heroes, camp):
    for h in heroes:
        if not h.alive:
            continue
        if h.deaths_door:
            h.deaths_door = False
            h.buffs = [b for b in h.buffs if b.source != "deaths_door"]
        h.hp = min(h.max_hp, h.hp + round(h.max_hp * camp.heal_pct))
        h.stress = max(0.0, h.stress - camp.stress_heal)
        if h.stress <= 0 and (h.affliction or h.virtue):
            h.affliction = h.virtue = None
            h.buffs = [b for b in h.buffs if b.source != "trait"]


# --------------------------------------------------------------------------- #
# Batch runs
# --------------------------------------------------------------------------- #
def _worker(args):
    team, scen_key, seeds, torch, max_rounds = args
    gamedata.load()
    out = []
    for s in seeds:
        scen = scenarios.get(scen_key)  # rebuild so random steps differ per run
        r = run_once(team, scen, s, False, torch, max_rounds)
        r.pop("log", None)
        out.append(r)
    return out


def simulate(team: Team, scen_key: str, n: int = 1000, seed: int = 1, workers: int | None = None,
             torch: float | None = None, max_rounds: int = 60) -> list[dict]:
    scenarios.get(scen_key)  # validate early
    gamedata.load()          # build cache once before forking workers
    seeds = [seed * 1_000_003 + i for i in range(n)]
    workers = workers if workers is not None else max(1, min(os.cpu_count() or 1, 8))
    if workers <= 1 or n < 50:
        return _worker((team, scen_key, seeds, torch, max_rounds))
    chunk = max(10, n // (workers * 4))
    jobs = [(team, scen_key, seeds[i:i + chunk], torch, max_rounds) for i in range(0, n, chunk)]
    out = []
    with mp.Pool(workers) as pool:
        for part in pool.imap_unordered(_worker, jobs):
            out.extend(part)
    out.sort(key=lambda r: r["seed"])
    return out


def summarize(results: list[dict]) -> dict:
    n = len(results)
    oc = Counter(r["outcome"] for r in results)
    per = defaultdict(lambda: defaultdict(float))
    order = []
    causes = Counter()
    cause_kind = Counter()
    first_deaths = []
    for r in results:
        for h in r["heroes"]:
            key = h["name"]
            if key not in per:
                order.append(key)
            p = per[key]
            p["cls"] = h["cls"]
            p["deaths"] += (not h["alive"])
            p["stress"] += h["stress"]
            p["afflicted"] += bool(h["affliction"])
            p["virtuous"] += bool(h["virtue"])
            p["dd"] += h["deaths_door"] > 0
            p["heart_attacks"] += h["heart_attacks"] > 0
            p["dmg"] += h["dmg"]
            p["kills"] += h["kills"]
            p["peak"] += h.get("peak_stress", 0.0)
            p["captured"] += h.get("captured", 0) > 0
            d = h.get("death")
            if d:
                causes[(d["cause"], _short(d["killer"]), d["skill"])] += 1
                cause_kind[d["cause"].split(":")[0]] += 1
    deaths = [sum(not h["alive"] for h in r["heroes"]) for r in results]
    for r in results:
        rd = [h["death"]["round"] for h in r["heroes"] if h.get("death")]
        if rd:
            first_deaths.append(min(rd))
    fights = Counter(r["fights_won"] for r in results)
    rounds = [r["rounds"] for r in results]
    return {
        "runs": n,
        "win_rate": oc["win"] / n if n else 0.0,
        "loss_rate": oc["loss"] / n if n else 0.0,
        "timeout_rate": oc["timeout"] / n if n else 0.0,
        "escape_rate": oc["escaped"] / n if n else 0.0,
        "flawless_rate": sum(1 for r, d in zip(results, deaths) if r["outcome"] == "win" and d == 0) / n if n else 0,
        "avg_rounds": statistics.mean(rounds) if rounds else 0.0,
        "avg_deaths": statistics.mean(deaths) if deaths else 0.0,
        "deaths_hist": dict(sorted(Counter(deaths).items())),
        "fights_won_hist": dict(sorted(fights.items())),
        "heroes": [{
            "name": k, "cls": per[k]["cls"],
            "death_rate": per[k]["deaths"] / n, "avg_end_stress": per[k]["stress"] / n,
            "affliction_rate": per[k]["afflicted"] / n, "virtue_rate": per[k]["virtuous"] / n,
            "deaths_door_rate": per[k]["dd"] / n, "heart_attack_rate": per[k]["heart_attacks"] / n,
            "avg_dmg": per[k]["dmg"] / n, "avg_kills": per[k]["kills"] / n,
            "avg_peak_stress": per[k]["peak"] / n, "capture_rate": per[k]["captured"] / n,
        } for k in order],
        "death_causes": [{"cause": c, "killer": k, "skill": sk, "count": v}
                         for (c, k, sk), v in causes.most_common()],
        "death_kinds": dict(cause_kind.most_common()),
        "avg_first_death_round": statistics.mean(first_deaths) if first_deaths else None,
    }


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return max(0.0, (c - m) / d), min(1.0, (c + m) / d)


def format_summary(team: Team, scen: scenarios.Scenario, s: dict) -> str:
    lo, hi = wilson(s["win_rate"], s["runs"])
    L = []
    L.append(f"Team:     {team.label()}")
    L.append(f"Scenario: {scen.title}")
    L.append(f"Runs:     {s['runs']}")
    L.append("")
    L.append(f"Win rate      {s['win_rate']*100:6.1f}%   (95% CI {lo*100:.1f}-{hi*100:.1f}%)")
    L.append(f"Flawless win  {s['flawless_rate']*100:6.1f}%   (no hero deaths)")
    L.append(f"Party wipe    {s['loss_rate']*100:6.1f}%")
    if s.get("escape_rate"):
        L.append(f"Boss escaped  {s['escape_rate']*100:6.1f}%   (fled before dying - counts as not won)")
    if s["timeout_rate"]:
        L.append(f"Timeout       {s['timeout_rate']*100:6.1f}%   (hit round limit)")
    L.append(f"Avg rounds    {s['avg_rounds']:6.1f}")
    L.append(f"Avg deaths    {s['avg_deaths']:6.2f}   distribution: " +
             ", ".join(f"{k}:{v}" for k, v in s["deaths_hist"].items()))
    if scen.is_gauntlet:
        L.append("Fights won    " + ", ".join(f"{k}:{v}" for k, v in s["fights_won_hist"].items()))
    L.append("")
    show_cap = any(h["capture_rate"] for h in s["heroes"])
    hdr = (f"{'Hero':<18}{'Death':>7}{'DD':>7}{'Afflict':>9}{'Virtue':>8}{'HeartAtk':>9}"
           f"{'PeakStr':>8}{'EndStr':>7}{'Dmg':>7}{'Kills':>6}" + (f"{'Captured':>9}" if show_cap else ""))
    L.append(hdr)
    for h in s["heroes"]:
        L.append(f"{h['name']:<18}{h['death_rate']*100:6.1f}%{h['deaths_door_rate']*100:6.1f}%"
                 f"{h['affliction_rate']*100:8.1f}%{h['virtue_rate']*100:7.1f}%{h['heart_attack_rate']*100:8.1f}%"
                 f"{h['avg_peak_stress']:8.0f}{h['avg_end_stress']:7.0f}{h['avg_dmg']:7.0f}{h['avg_kills']:6.2f}"
                 + (f"{h['capture_rate']*100:8.1f}%" if show_cap else ""))
    total = sum(c["count"] for c in s["death_causes"])
    if total:
        L.append("")
        kinds = ", ".join(f"{k} {v/total*100:.0f}%" for k, v in s["death_kinds"].items())
        fdr = s["avg_first_death_round"]
        L.append(f"How heroes died ({total} deaths; {kinds}; first death avg round {fdr:.1f}):")
        for c in s["death_causes"][:8]:
            L.append(f"  {c['count']/total*100:5.1f}%  {c['cause']:<16} {c['killer']:<20} {c['skill']}")
    return "\n".join(L)


def _short(cls_id: str) -> str:
    if len(cls_id) > 2 and cls_id[-2] == "_" and cls_id[-1] in "ABCD":
        return cls_id[:-2]
    return cls_id


def pick_replays(results: list[dict]) -> dict:
    """Seeds for a typical win, a typical loss (most common way of losing) and the worst run."""
    out = {}
    wins = [r for r in results if r["outcome"] == "win"]
    if wins:
        med = statistics.median(r["rounds"] for r in wins)
        out["typical win"] = min(wins, key=lambda r: abs(r["rounds"] - med))["seed"]
    losses = [r for r in results if r["outcome"] != "win"]
    if losses:
        def first_killer(r):
            ds = [h["death"] for h in r["heroes"] if h.get("death")]
            if not ds:
                return r["outcome"]
            d = min(ds, key=lambda x: x["round"])
            return (d["cause"].split(":")[0], _short(d["killer"]), d["skill"])
        common = Counter(first_killer(r) for r in losses).most_common(1)[0][0]
        pool = [r for r in losses if first_killer(r) == common]
        med = statistics.median(r["rounds"] for r in pool)
        out["typical loss"] = min(pool, key=lambda r: abs(r["rounds"] - med))["seed"]
        out["_typical_loss_pattern"] = common
    worst = max(results, key=lambda r: (sum(not h["alive"] for h in r["heroes"]),
                                        sum(h["stress"] for h in r["heroes"])))
    out["worst run"] = worst["seed"]
    return out
