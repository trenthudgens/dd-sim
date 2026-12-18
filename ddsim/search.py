"""Team search: find the best parties for a scenario.

Staged successive halving so we don't waste runs on obviously bad teams:
  stage 1: every legal 4-hero party (best rank order for its default skills), few runs each
  stage 2: top K parties, alternative rank orders included, more runs
  stage 3: finalists, many runs (paired seeds, so the comparison is fair)
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os

from . import gamedata, scenarios
from .combatant import HeroSpec
from .hero_ai import DEFAULT_LOADOUTS
from .runner import Team, _worker, summarize, wilson

RELIGIOUS_INCOMPATIBLE = {"abomination"}  # refuses to party with 'religious' heroes


def legal(party, gd) -> bool:
    if any(h in RELIGIOUS_INCOMPATIBLE for h in party):
        if any("religious" in gd.heroes[h].tags for h in party if h not in RELIGIOUS_INCOMPATIBLE):
            return False
    return True


def _rank_use(gd, hero):
    """How many of the hero's default skills are usable from each rank (1-4)."""
    hc = gd.heroes[hero]
    use = [0.0] * 5
    for sid in DEFAULT_LOADOUTS.get(hero, ()):
        sk = hc.skill(sid, 4)
        for r in range(1, 5):
            if not sk.launch or r in sk.launch:
                use[r] += 1.0
    return use


def orderings(gd, party, keep=1):
    """Best rank orders for a set of heroes, by skill usability (ties -> tankier front)."""
    uses = {h: _rank_use(gd, h) for h in party}
    hp = {h: gd.heroes[h].armours[-1]["hp"] for h in party}
    scored = []
    for perm in itertools.permutations(party):
        s = sum(uses[h][i + 1] for i, h in enumerate(perm))
        s += 0.001 * (hp[perm[0]] + hp[perm[1]] - hp[perm[2]] - hp[perm[3]])
        if any(uses[h][i + 1] == 0 for i, h in enumerate(perm)):
            s -= 10
        scored.append((s, perm))
    scored.sort(reverse=True)
    return [p for _, p in scored[:keep]]


def _team(perm, talismans=0, gd=None, skip=None):
    """Build a team; optionally give `talismans` DD talismans (dd_trinket) to the most fragile heroes,
    or to everyone except index `skip`."""
    holders = set()
    if talismans:
        if skip is not None:
            holders = {i for i in range(len(perm)) if i != skip}
        else:
            hp = sorted(range(len(perm)), key=lambda i: gd.heroes[perm[i]].armours[-1]["hp"])
            holders = set(hp[:talismans])
    specs = [HeroSpec(h, trinkets=("dd_trinket",) if i in holders else ()) for i, h in enumerate(perm)]
    name = " / ".join(h + ("*" if i in holders else "") for i, h in enumerate(perm))
    return Team(specs, name=name)


def _run_batch(pool, teams, scen_key, n, seed, torch, max_rounds):
    seeds = [seed * 1_000_003 + i for i in range(n)]
    chunk = max(5, min(50, n))
    jobs, owners = [], []
    for ti, t in enumerate(teams):
        for i in range(0, n, chunk):
            jobs.append((t, scen_key, seeds[i:i + chunk], torch, max_rounds))
            owners.append(ti)
    results = [[] for _ in teams]
    for ti, part in zip(owners, pool.imap(_worker, jobs)):
        results[ti].extend(part)
    return [summarize(r) for r in results]


def search(scen_key, pool_heroes=None, stages=(40, 400, 3000), keep=(60, 12), seed=11,
           workers=None, torch=None, max_rounds=60, log=print, talismans=0):
    gd = gamedata.load()
    scenarios.get(scen_key)
    heroes = sorted(pool_heroes or gd.heroes)
    parties = [p for p in itertools.combinations(heroes, 4) if legal(p, gd)]
    workers = workers or max(1, min(os.cpu_count() or 1, 8))
    with mp.Pool(workers) as pool:
        # stage 1
        teams = [_team(orderings(gd, p, 1)[0], talismans, gd) for p in parties]
        log(f"stage 1: {len(teams)} parties x {stages[0]} runs")
        s1 = _run_batch(pool, teams, scen_key, stages[0], seed, torch, max_rounds)
        ranked = sorted(zip(s1, teams), key=lambda x: -_score(x[0]))
        top = ranked[:keep[0]]
        log("  best so far: " + "; ".join(f"{t.name} {_score(s)*100:.0f}" for s, t in top[:5]))
        # stage 2: include 2 alternative orders per party
        cand = []
        for _, t in top:
            party = tuple(h.cls for h in t.heroes)
            for perm in orderings(gd, party, 3):
                cand.append(_team(perm, talismans, gd))
        log(f"stage 2: {len(cand)} team orders x {stages[1]} runs")
        s2 = _run_batch(pool, cand, scen_key, stages[1], seed + 1, torch, max_rounds)
        ranked = sorted(zip(s2, cand), key=lambda x: -_score(x[0]))
        # one ordering per party in the final
        seen, fin = set(), []
        for s, t in ranked:
            key = frozenset(h.cls for h in t.heroes)
            if key not in seen:
                seen.add(key)
                fin.append(t)
            if len(fin) >= keep[1]:
                break
        if talismans == 3:
            # try every choice of who goes without a talisman
            fin = [_team(tuple(h.cls for h in t.heroes), 3, gd, skip=k) for t in fin for k in range(4)]
        log(f"stage 3: {len(fin)} finalists x {stages[2]} runs")
        s3 = _run_batch(pool, fin, scen_key, stages[2], seed + 2, torch, max_rounds)
    ranked = sorted(zip(s3, fin), key=lambda x: -_score(x[0]))
    if talismans == 3:   # keep the best talisman assignment per team order
        seen, out = set(), []
        for s, t in ranked:
            key = tuple(h.cls for h in t.heroes)
            if key not in seen:
                seen.add(key)
                out.append((s, t))
        ranked = out
    return ranked


def _score(s):
    # win rate first; among near-equal teams, how far they got (fights won) and fewer deaths
    hist = s.get("fights_won_hist", {})
    n = max(1, s["runs"])
    avg_fights = sum(int(k) * v for k, v in hist.items()) / n
    return s["win_rate"] + 0.02 * avg_fights - 0.001 * s["avg_deaths"]


def format_results(results, scen) -> str:
    L = [f"Scenario: {scen.title}", "",
         f"{'#':>2} {'Win%':>6} {'95% CI':>13} {'Flawless':>9} {'Deaths':>7} {'Rounds':>7}  Team (rank 1 -> 4, * = talisman)"]
    for i, (s, t) in enumerate(results, 1):
        lo, hi = wilson(s["win_rate"], s["runs"])
        L.append(f"{i:>2} {s['win_rate']*100:5.1f}% {lo*100:5.1f}-{hi*100:5.1f}% {s['flawless_rate']*100:8.1f}% "
                 f"{s['avg_deaths']:7.2f} {s['avg_rounds']:7.1f}  {t.name}")
    return "\n".join(L)
