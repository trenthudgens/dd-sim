"""Command line interface.

    python -m ddsim run   --team "crusader,hellion,plague_doctor,vestal" --scenario necromancer -n 5000
    python -m ddsim log   --team "..." --scenario hag --seed 3        # one fight, full combat log
    python -m ddsim compare --teams teams.txt --scenario prophet -n 2000
    python -m ddsim sweep --team "..." --scenarios hag,prophet,siren -n 2000
    python -m ddsim list  scenarios|heroes|monsters|skills <hero>|trinkets
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

from . import gamedata, runner, scenarios
from .hero_ai import DEFAULT_LOADOUTS


def _common(p):
    p.add_argument("-n", "--runs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU count, max 8)")
    p.add_argument("--torch", type=float, default=None, help="override torch level 0-100")
    p.add_argument("--max-rounds", type=int, default=60)
    p.add_argument("--ai", default=None, help="hero AI: utility (default) or lookahead[:k=4,n=6,h=2]")


def _team(a, text):
    t = runner.parse_team(text)
    if getattr(a, "ai", None) and not t.ai:
        t.ai = a.ai
    return t


def cmd_run(a):
    team = _team(a, a.team)
    scen = scenarios.get(a.scenario)
    t = time.time()
    res = runner.simulate(team, a.scenario, a.runs, a.seed, a.workers, a.torch, a.max_rounds)
    s = runner.summarize(res)
    print(runner.format_summary(team, scen, s))
    print(f"\n({len(res)} runs in {time.time() - t:.1f}s)")
    if a.out:
        _write(a.out, res)


def cmd_log(a):
    team = _team(a, a.team)
    scen = scenarios.get(a.scenario)
    r = runner.run_once(team, scen, a.seed, log=True, torch=a.torch, max_rounds=a.max_rounds)
    print("\n".join(r["log"]))
    print(f"\nOUTCOME: {r['outcome']}  rounds={r['rounds']}")
    for h in r["heroes"]:
        st = "alive" if h["alive"] else "DEAD"
        tr = h["affliction"] or h["virtue"] or ""
        print(f"  {h['name']:<16} {st:<6} hp {h['hp']:.0f}/{h['max_hp']:.0f}  stress {h['stress']:.0f} {tr}")


def cmd_replays(a):
    team = _team(a, a.team)
    scen = scenarios.get(a.scenario)
    res = runner.simulate(team, a.scenario, a.runs, a.seed, a.workers, a.torch, a.max_rounds)
    s = runner.summarize(res)
    print(runner.format_summary(team, scen, s))
    picks = runner.pick_replays(res)
    pattern = picks.pop("_typical_loss_pattern", None)
    for label, seed in picks.items():
        r = runner.run_once(team, scen, seed, log=True, torch=a.torch, max_rounds=a.max_rounds)
        extra = f"  (most common loss: {pattern})" if label == "typical loss" and pattern else ""
        print(f"\n\n################ {label.upper()}  seed={seed}  outcome={r['outcome']}  rounds={r['rounds']}{extra}")
        print("\n".join(r["log"]) if not a.brief else "\n".join(
            ln for ln in r["log"] if not ln.split("] ", 1)[-1].startswith(("  hit", "  miss", "  CRIT"))))
    print("\nReplay any run in full with:  python -m ddsim log --team ... --scenario ... --seed <seed>")


def cmd_compare(a):
    teams = []
    if os.path.exists(a.teams):
        with open(a.teams, encoding="utf-8") as fh:
            teams = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    else:
        teams = [t.strip() for t in a.teams.split(";") if t.strip()]
    scen = scenarios.get(a.scenario)
    rows = []
    for tt in teams:
        team = _team(a, tt)
        s = runner.summarize(runner.simulate(team, a.scenario, a.runs, a.seed, a.workers, a.torch, a.max_rounds))
        lo, hi = runner.wilson(s["win_rate"], s["runs"])
        rows.append((s["win_rate"], team.label(), s, lo, hi))
        print(f"  {s['win_rate']*100:5.1f}%  {team.label()}", file=sys.stderr)
    rows.sort(key=lambda r: -r[0])
    print(f"\nScenario: {scen.title}   ({a.runs} runs per team)\n")
    print(f"{'Win%':>6} {'95% CI':>13} {'Flawless':>9} {'AvgDeaths':>10} {'Rounds':>7}  Team")
    for w, label, s, lo, hi in rows:
        print(f"{w*100:5.1f}% {lo*100:5.1f}-{hi*100:5.1f}% {s['flawless_rate']*100:8.1f}% {s['avg_deaths']:10.2f} "
              f"{s['avg_rounds']:7.1f}  {label}")
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["team", "win_rate", "ci_lo", "ci_hi", "flawless", "avg_deaths", "avg_rounds"])
            for wr, label, s, lo, hi in rows:
                w.writerow([label, wr, lo, hi, s["flawless_rate"], s["avg_deaths"], s["avg_rounds"]])


def cmd_sweep(a):
    team = _team(a, a.team)
    keys = [k.strip() for k in a.scenarios.split(",")] if a.scenarios != "all" else \
        [k for k, _ in scenarios.all_keys()]
    print(f"Team: {team.label()}   ({a.runs} runs each)\n")
    print(f"{'Win%':>6} {'Flawless':>9} {'AvgDeaths':>10} {'Rounds':>7}  Scenario")
    for k in keys:
        scen = scenarios.get(k)
        s = runner.summarize(runner.simulate(team, k, a.runs, a.seed, a.workers, a.torch, a.max_rounds))
        print(f"{s['win_rate']*100:5.1f}% {s['flawless_rate']*100:8.1f}% {s['avg_deaths']:10.2f} "
              f"{s['avg_rounds']:7.1f}  {scen.title}", flush=True)


def cmd_search(a):
    from . import search
    pool = None
    if a.heroes:
        from .hero_ai import HERO_ALIASES
        pool = [HERO_ALIASES.get(h.strip(), h.strip()) for h in a.heroes.split(",")]
    stages = tuple(int(x) for x in a.stages.split(","))
    t = time.time()
    res = search.search(a.scenario, pool, stages, (a.top, a.finalists), a.seed, a.workers, a.torch,
                        a.max_rounds, log=lambda m: print(m, flush=True), talismans=a.talismans)
    print()
    print(search.format_results(res, scenarios.get(a.scenario)))
    print(f"\n(search took {time.time() - t:.0f}s)")


def cmd_list(a):
    gd = gamedata.load()
    what = a.what
    if what == "scenarios":
        for k, t in scenarios.all_keys():
            print(f"  {k:<18} {t}")
    elif what == "heroes":
        for h in sorted(gd.heroes):
            print(f"  {h:<15} default: {', '.join(DEFAULT_LOADOUTS.get(h, ()))}")
    elif what == "skills":
        hc = gd.hero(a.arg)
        for sid, lv in hc.skills.items():
            s = lv[max(lv)]
            tgt = ("@" if s.target.side == "ally" else "") + ("~" if s.target.aoe else "") + \
                "".join(map(str, sorted(s.target.ranks)))
            print(f"  {sid:<22} launch {''.join(map(str, sorted(s.launch))):<5} target {tgt or 'self':<7} "
                  f"acc {s.atk*100:4.0f} dmg {s.dmg_pct*100:+4.0f}% crit {s.crit*100:4.1f}  {', '.join(s.effects)}")
    elif what == "monsters":
        for m in sorted(gd.monsters):
            mc = gd.monsters[m]
            if a.arg and a.arg not in m:
                continue
            print(f"  {m:<28} hp {mc.stats.get('hp', 0):5.0f} spd {mc.stats.get('spd', 0):3.0f} size {mc.size} "
                  f"skills: {', '.join(mc.skills)}")
    elif what == "trinkets":
        for t in sorted(gd.trinkets):
            if a.arg and a.arg not in t:
                continue
            tr = gd.trinkets[t]
            print(f"  {t:<34} {tr.get('rarity', ''):<12} {', '.join(tr.get('hero_class_requirements', []))}")
    else:
        print("list what? scenarios | heroes | skills <hero> | monsters [filter] | trinkets [filter]")


def _write(path, res):
    with open(path, "w", encoding="utf-8") as fh:
        for r in res:
            fh.write(json.dumps(r) + "\n")
    print(f"raw results -> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ddsim", description="Darkest Dungeon combat simulator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="simulate one team vs one scenario")
    p.add_argument("--team", required=True)
    p.add_argument("--scenario", required=True)
    p.add_argument("--out", help="write raw per-run results as JSONL")
    _common(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("log", help="play one fight with a full combat log")
    p.add_argument("--team", required=True)
    p.add_argument("--scenario", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--torch", type=float, default=None)
    p.add_argument("--max-rounds", type=int, default=60)
    p.add_argument("--ai", default=None, help="hero AI: utility (default) or lookahead[:k=4,n=6,h=2]")
    p.set_defaults(fn=cmd_log)

    p = sub.add_parser("replays", help="summary plus full logs of a typical win, typical loss and worst run")
    p.add_argument("--team", required=True)
    p.add_argument("--scenario", required=True)
    p.add_argument("--brief", action="store_true", help="hide individual hit/miss lines")
    _common(p)
    p.set_defaults(fn=cmd_replays)

    p = sub.add_parser("compare", help="compare several teams on one scenario")
    p.add_argument("--teams", required=True, help="file with one team per line, or ';'-separated list")
    p.add_argument("--scenario", required=True)
    p.add_argument("--out", help="CSV output")
    _common(p)
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("sweep", help="one team vs many scenarios")
    p.add_argument("--team", required=True)
    p.add_argument("--scenarios", default="all")
    _common(p)
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("search", help="find the best 4-hero parties for a scenario")
    p.add_argument("--scenario", required=True)
    p.add_argument("--heroes", help="limit the hero pool (comma list)")
    p.add_argument("--stages", default="40,400,3000", help="runs per team in each stage")
    p.add_argument("--top", type=int, default=60, help="parties kept after stage 1")
    p.add_argument("--finalists", type=int, default=12)
    p.add_argument("--talismans", type=int, default=0, help="give N Darkest Dungeon talismans (dd_trinket), e.g. 3 for DD2")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--torch", type=float, default=None)
    p.add_argument("--max-rounds", type=int, default=60)
    p.add_argument("--ai", default=None, help="hero AI: utility (default) or lookahead[:k=4,n=6,h=2]")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("list", help="list scenarios, heroes, skills, monsters, trinkets")
    p.add_argument("what")
    p.add_argument("arg", nargs="?", default="")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("rebuild", help="re-read game files and rebuild the data cache")
    p.set_defaults(fn=lambda a: (gamedata.load(rebuild=True), print("cache rebuilt")))

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
