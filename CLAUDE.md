# dd-sim — notes for Claude Code

Monte Carlo combat simulator for Darkest Dungeon 1. The engine reads the game's own data
files (`.darkest`, JSON buffs/brains/rules/trinkets) and replays boss / Darkest Dungeon
fights thousands of times with an automated player AI. See README.md for usage, the rule
language, and the full list of modelled mechanics and approximations.

## Setup / commands

- Python 3.12+, stdlib only. Game files: default Steam path, or set `DD_GAME_DIR`.
- `python -m ddsim rebuild` after changing gamedata parsing (cache: `.cache/gamedata_v{CACHE_VERSION}.pkl`;
  bump `CACHE_VERSION` in `ddsim/gamedata.py` when parsed structures change).
- Tests: `python -m unittest discover -s tests` (or `python -m pytest -q tests`). Keep them green.
- Multiprocessing on Windows uses spawn: driver scripts must be files with `if __name__ == "__main__":`.
  `--workers` defaults to min(CPU count, 8).
- Hero AI: `--ai utility` (default, greedy scoring in `hero_ai.py`) or `--ai lookahead[:k=4,n=6,h=2]`
  (Monte Carlo rollouts in `lookahead.py`, ~50-200x slower). In `compare` files a team line can
  start with `@lookahead ` to pick the AI per team.

## Conventions

- Mechanics come from game data first; where the rule lives in the executable, follow the
  DD wiki (darkestdungeon.wiki.gg) and cite it in a comment. Record approximations in README.
- When AI changes are made, check them with paired-seed `compare` runs and a `sweep` across
  bosses (`crusader,hellion,plague_doctor,vestal` is the usual reference team) to catch regressions.
- Don't commit game files or `.cache/`.

## Status (Dec 2026)

Done: engine with bosses/DD fights/missions, utility AI with threat/riposte/guard/buff/debuff
valuation, trigger-aware threat (Pounder fuseman, Swine Prince/Wilbur), team search
(`search`), DD talismans, wiki-audited combat rules, lookahead AI.

Open items / next steps:
1. Lookahead AI needs re-evaluation. A first 8-boss comparison (crusader/hellion/pd/vestal,
   n=120, seed 21) was invalid: a bug put reposition moves first in the candidate list
   (fixed in 435f95f; `lookahead:k=1` now plays identically to utility, covered by a test).
   Rerun: `compare --teams <file with "crusader,..." and "@lookahead crusader,...">` per boss.
   If lookahead still loses: likely rollout noise (best-of-4 from 6 rollouts) or evaluation
   weights -> keep the greedy choice unless a candidate is clearly better, raise n, try h=3.
2. Bug: max-HP debuffs don't clamp current HP (a hero can show 61/55).
3. Champion Brigand Pounder win rates look far too low (~0-13%); Pounder summon/fuse timing is
   ambiguous on the wiki — needs checking against real play.
4. DD4 (Heart of Darkness) is 0% for every team — investigate phase/kill-pill handling.
5. Skill-loadout search (search currently uses `DEFAULT_LOADOUTS` only); trinkets beyond DD talismans.
6. Speed: try PyPy, profile hot paths (buff sums, target lists).
7. DLC is deferred until the base game is solid.
