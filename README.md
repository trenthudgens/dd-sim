# dd-sim — Darkest Dungeon combat simulator

Simulates thousands of Darkest Dungeon fights to estimate how a party does against the
champion bosses, the wandering bosses, Vvulf and the Darkest Dungeon itself. It also
explains *how* fights are won and lost.

All hero, monster, skill, effect, buff, trinket and monster-AI numbers are read **directly from
your installed game files**, so there's no hand-typed stat table to drift out of date.

```
python -m ddsim run --team "hellion,bounty_hunter,plague_doctor,vestal" --scenario hag -n 2000
```
```
Win rate        69.5%   (95% CI 66.6-72.3%)
Flawless win    67.2%   (no hero deaths)
Party wipe      30.4%
Avg rounds      14.0
...
Hero                Death     DD  Afflict  Virtue HeartAtk PeakStr EndStr    Dmg Kills Captured
hellion             ...
How heroes died (2219 deaths; deathblow 89%, heart_attack 11%; first death avg round 18.6):
   62.2%  deathblow        hag                  hag_tenderize
   ...
```

## Requirements

* Python 3.10+ (stdlib only, no packages to install)
* Darkest Dungeon installed. Default path:
  `C:\Program Files (x86)\Steam\steamapps\common\DarkestDungeon`.
  Set `DD_GAME_DIR` if yours is elsewhere.
* The first run parses the game files (~0.5 s) and caches them in `.cache/`.
  Run `python -m ddsim rebuild` after a game update.

## Commands

| Command | What it does |
|---|---|
| `run --team T --scenario S -n N` | Win rate, deaths, stress, afflictions, death causes for one matchup |
| `replays --team T --scenario S` | The summary plus full logs of a **typical win**, a **typical loss** (the most common way of losing) and the **worst run** |
| `log --team T --scenario S --seed K` | Play one fight with a full turn-by-turn log |
| `compare --teams FILE_OR_LIST --scenario S` | Rank several teams on one scenario (`;`-separated or a file, one per line) |
| `sweep --team T [--scenarios a,b,c]` | One team against every scenario (or a list) |
| `list scenarios / heroes / skills <hero> / monsters [filter] / trinkets [filter]` | Look things up |

Common options: `-n` runs, `--seed`, `--workers` (default: CPU count, max 8), `--torch 0-100`,
`--max-rounds`, `--out results.jsonl` (raw per-run data).

All teams in a `compare` use the same seeds (paired runs), so differences reflect the teams,
not luck.

## Teams

Rank 1 first. Aliases work (`cru, hel, pd, ves, hwm, maa, bh, gr, hm, arb, occ, antiq, abom, jes, lep`).

```
crusader,hellion,plague_doctor,vestal
cru,hel{level=5,weapon=3},pd[noxious_blast,plague_grenade,blinding_gas,incision],ves
```

* `[a,b,c,d]` picks the four skills (otherwise a sensible default loadout, shown by `list heroes`).
* `{...}` sets per-hero options: `level` (resolve level 0-6, default 6; each level adds +10%
  stun/blight/bleed/move/debuff resist), `weapon` and `armour` (blacksmith tier 0-4, default 4),
  `skill_level` (guild rank 0-4, default 4), `stress`, `hp_frac` (start wounded/stressed),
  `trinkets=a+b`.

For anything more involved use a JSON team file (see `examples/hag_team.json`):

```json
{"name": "My team",
 "heroes": [
   {"cls": "vestal", "skills": ["judgement","dazzling_light","divine_grace","gods_comfort"],
    "trinkets": ["..."], "level": 6,
    "rules": ["divine_grace @lowest_hp if ally_min_hp < 0.35"]},
   ...]}
```

## Scenarios

`python -m ddsim list scenarios` shows them all.

* **Champion bosses**: `hag`, `brigand_pounder`, `necromancer`, `prophet`, `siren`,
  `drowned_crew`, `swine_prince`, `formless_flesh`. Add `_A` / `_B` for apprentice/veteran.
* **Wandering/other**: `shambler`, `collector`, `shrieker` (it can **escape**, which is reported
  separately and doesn't count as a win), `vvulf`.
* **Darkest Dungeon fights**: `dd1_boss` (Shuffling Horror), `dd2_warlord`, `dd2_impaler`,
  `dd2_both`, `dd3_cyst`, `dd3_warlord`, `dd3_impaler`, `dd4_heart`
  (Shadow of the Ancestor through to the Heart of Darkness).
* **Darkest Dungeon missions** (gauntlets with HP, stress, afflictions and deaths carried between
  fights): `dd1_mission`, `dd2_mission`, `dd3_mission`, `dd4_mission`. Room fights are drawn at
  random from the game's own DD encounter tables. A `Camp` step between fights heals 30% HP and
  25 stress, standing in for camping skills.
* **Custom**: `custom:skeleton_defender_C,skeleton_arbalist_C,...` (monster ids, rank 1 first).

## How player turns are decided

1. **Your rules first** (optional, per hero, in order): `skill [@selector] [if condition]`.
   * Selectors: `lowest_hp`, `highest_hp`, `most_stressed`, `boss`, `marked`, `unmarked`,
     `not_stunned`, `highest_threat`, `deaths_door`, `captor`, `corpse`, `rank1`-`rank4`,
     `class:<monster>`, `self`, `random`. Leave it out to let the AI pick the best target.
   * Condition variables: `round`, `my_hp`, `my_stress`, `my_rank`, `ally_min_hp`, `allies_dd`,
     `allies_low`, `party_max_stress`, `party_avg_stress`, `bleeding_allies`, `blighted_allies`,
     `enemies`, `corpses`, `boss_alive`, `marked_enemies`, `stunned_enemies`, `captured_allies`,
     `torch`, `has_riposte`, `is_guarding`, `uses('skill_id')`, `enemy('monster')`.
   * `pass` is also a valid rule action.
2. **Utility AI** for everything else. It scores every legal (skill, target) pair using the
   engine's real combat math: hit/crit odds, damage after PROT, kill chance, stun/DoT odds against
   the target's resistances, the target's threat per round, healing weighted by how much danger
   the ally is in, and stress relief weighted by stress level. It also knows boss-specific
   levers that appear in the data: buffs an anchored companion gives the Drowned Captain,
   DD4 reflections damaging the Ancestor, prisoners in captors, invulnerable objects.

**Caveat:** results mean "this team, played by this policy". Comparisons under the same policy
are fair; absolute numbers won't match an expert human. In testing the utility AI often beat
hand-written rules, so A/B any rules with `compare`. Use `replays` to check that the AI is doing
something sensible.

## How monster turns are decided

From the game's own `raid/ai/base.monster_brains.json`: weighted skill-selection desires (with
their conditions, e.g. "only when a cauldron is full", "on its 3rd turn", "if heroes are
marked"), target-selection desires (marked/stunned/lowest-HP/lowest-resist/random…),
cooldowns, and bonus initiative actions (round start/end, on death).

## Mechanics modelled

Initiative (SPD + 1d8; ties go to heroes, then lower rank; multi-turn monsters, 0-turn
objects), hit chance per the wiki (ACC - DODGE capped at 95%, hidden +5, 5% floor, +4 per
consecutive miss after the first; unmissable objects), crits (150% max damage, +20% effect
chance, +2 turns on bleed/blight, stress relief/damage per `rules.json`), PROT (80% cap; 1.0 =
invulnerable), damage-received buffs, conditional damage (Unholy/Beast/Marked killers),
bleed/blight/stress DoTs, stun (cancels guard and riposte) with stun-recovery resist, marks,
guard, riposte (damaging attacks only, not on non-ripostable skills), stealth,
push/pull/shuffle/immobilize, summons (front ranks unless specified), corpses (none on crit/DoT
kills where the data says so; lifetime counted from death), life links, shared health
(Formless Flesh), shape-shifting, captors (Hag's cauldron and Drowned anchor tick on every
action; anchor releases at 100/200 stress; freed pot prisoners return to rank 1), control
(Siren; a crit on a charmed hero frees them), rank-targeted attacks (Prophet, Sapper), class
transformations (DD4 phases), companions, death damage, mid-round bonus turns (Pounder's cannon
after Light Fuse, Swine Prince when Wilbur is hit), monster torch locks (Shambler = darkness),
forced surprise (Shambler shuffles the party), death's door (deathblow resist capped at 87%,
DD/mortality debuffs), stress (resolve checks -> afflictions or virtues with their act-out
tables and refusals, no act-outs on consecutive turns, heart attacks; a virtuous hero at 200
resets to 0 instead), torch/darkness modifiers, trinkets (as buffs, with their conditions).

### Approximations (game logic that lives in the executable, not the data)

* Heart attack sets stress to 170; virtue sets stress to 45 (`rules.json`).
* Effects with no duration last 3 turns; durations count down at the end of the owner's turn.
* Affliction "attack friendly" damage is approximated (the wiki says 10% max HP for self-hits).
* Random surprise (10%/10% base, light-modified) isn't rolled; only monsters that always
  surprise do it. AoE attacks never redirect to a guard.
* Disease, loot, retreat, stall penalties and New Game+ scaling aren't modelled.
* Heart of Darkness "Come Unto Your Maker" picks its victim per the monster brain; in the
  game the player chooses.
* DLC (Crimson Court, Color of Madness, Shieldbreaker, Flagellant/Musketeer) isn't supported yet.

## Tests

```
python -m unittest discover -s tests
```

## Layout

```
ddsim/parser.py      .darkest file parser
ddsim/gamedata.py    loads heroes, monsters, effects, buffs, brains, traits, rules, encounters, trinkets
ddsim/combatant.py   combatants, buffs, conditional buff rules, hero/monster builders
ddsim/battle.py      the combat engine
ddsim/monster_ai.py  game-brain-driven monster decisions
ddsim/hero_ai.py     rule language + utility AI for heroes
ddsim/scenarios.py   bosses, DD fights, missions
ddsim/runner.py      batch runs (multiprocessing), summaries, replay selection
ddsim/__main__.py    CLI
```
