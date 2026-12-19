"""Monster decision making, driven by the game's `raid/ai/base.monster_brains.json`.

Each brain lists *skill selection desires* (weighted reasons to pick a skill),
*target selection desires* (weighted reasons to pick a target) and cooldowns.
We evaluate each desire's conditions against the battle state, then pick by
weight, mirroring how the game's brains are authored.
"""
from __future__ import annotations

from .gamedata import SkillDef


def _brain(battle, m):
    b = battle.gd.brains.get(m.brain)
    if b is None:
        b = battle.gd.brains.get("default")
    return b or {}


def cooldown_for(battle, actor, skill) -> int:
    if actor.is_hero:
        return 0
    for cd in _brain(battle, actor).get("skill_cooldowns", []):
        if cd.get("combat_skill_id") == skill.id:
            return int(cd.get("amount", 0)) + 1  # counts down at end of each round
    return 0


def _weighted(rng, items):
    tot = sum(w for _, w in items)
    if tot <= 0:
        return None
    x = rng.random() * tot
    for it, w in items:
        x -= w
        if x <= 0:
            return it
    return items[-1][0]


def _heroes(battle):
    return [h for h in battle.sides[0] if h.alive]


def _monsters(battle):
    return [m for m in battle.sides[1] if m.alive and not m.is_corpse and not m.is_hero]


def _skill_ok(battle, m, sk: SkillDef | None) -> bool:
    return sk is not None and battle.can_use(m, sk) and bool(battle.targets_for(m, sk))


def _conditions(battle, m, d, turn_idx) -> bool:
    heroes = _heroes(battle)
    mons = _monsters(battle)
    g = d.get
    if g("first_initiative_only") and turn_idx != 0:
        return False
    if g("monsters_min") is not None and len(mons) < g("monsters_min"):
        return False
    if g("monsters_max") is not None and len(mons) > g("monsters_max"):
        return False
    size = sum(x.size for x in mons)
    if g("monsters_size_min") is not None and size < g("monsters_size_min"):
        return False
    if g("monsters_size_max") is not None and size > g("monsters_size_max"):
        return False
    if g("heroes_min") is not None and len(heroes) < g("heroes_min"):
        return False
    if g("heroes_max") is not None and len(heroes) > g("heroes_max"):
        return False
    marked = sum(1 for h in heroes if h.marked > 0)
    if g("marked_heroes_min") is not None and marked < g("marked_heroes_min"):
        return False
    if g("marked_heroes_max") is not None and marked > g("marked_heroes_max"):
        return False
    if g("non_marked_heroes_min") is not None and len(heroes) - marked < g("non_marked_heroes_min"):
        return False
    if g("non_stunned_heroes_min") is not None and \
            sum(1 for h in heroes if not h.stunned) < g("non_stunned_heroes_min"):
        return False
    if g("non_deaths_door_heroes_min") is not None and \
            sum(1 for h in heroes if not h.deaths_door) < g("non_deaths_door_heroes_min"):
        return False
    if g("virtued_heroes_max") is not None and \
            sum(1 for h in heroes if h.virtue) > g("virtued_heroes_max"):
        return False
    guarded = sum(1 for x in mons if x.guarded_by is not None)
    if g("guarded_monsters_min") is not None and guarded < g("guarded_monsters_min"):
        return False
    if g("guarded_monsters_max") is not None and guarded > g("guarded_monsters_max"):
        return False
    controlled = sum(1 for x in battle.sides[1] if x.is_hero and x.controlled)
    if g("control_count_min") is not None and controlled < g("control_count_min"):
        return False
    if g("control_count_max") is not None and controlled > g("control_count_max"):
        return False
    if g("performing_turn_min") is not None and m.turns_taken < g("performing_turn_min"):
        return False
    if g("per_round_chance") is not None and battle.rng.random() >= g("per_round_chance"):
        return False
    return True


def _ally_alive(battle, m, cls) -> bool:
    return any(x.alive and x is not m and x.base_class == cls for x in battle.sides[1])


def _empty_captor(battle, m):
    return battle._captor_for(m)


def choose(battle, m, turn_idx: int):
    brain = _brain(battle, m)
    rng = battle.rng
    skills = {s.id: s for s in m.skills}
    desires = []
    for d in brain.get("skill_selection_desires", []):
        t = d.get("type")
        data = d.get("data", {})
        w = float(data.get("base_chance", 1.0))
        if w <= 0 or not _conditions(battle, m, data, turn_idx):
            continue
        sid = data.get("combat_skill_id")
        sk = skills.get(sid) if sid else None
        if t in ("random_skill", "preferred_skill"):
            desires.append(("__random__", w))
        elif t == "specific_skill":
            if _skill_ok(battle, m, sk):
                hp = data.get("hp_ratio_threshold")
                if hp is not None and m.hp_ratio > hp:
                    continue
                desires.append((sid, w))
        elif t == "performing_turn_skill":
            if data.get("performing_turn") == m.turns_taken:   # the monster's Nth turn this battle
                if _skill_ok(battle, m, sk):
                    desires.append((sid, w))
        elif t == "stun_skill":
            if _skill_ok(battle, m, sk) and any(not h.stunned for h in _heroes(battle)):
                desires.append((sid, w))
        elif t == "heal_skill":
            thr = float(data.get("hp_ratio_threshold", 0.5))
            if _skill_ok(battle, m, sk) and any(x.hp_ratio < thr for x in _monsters(battle)):
                desires.append((sid, w))
        elif t == "ally_alive_skill":
            if _skill_ok(battle, m, sk) and _ally_alive(battle, m, data.get("ally_base_class_id")):
                desires.append((sid, w))
        elif t == "ally_dead_skill":
            if _skill_ok(battle, m, sk) and not _ally_alive(battle, m, data.get("ally_base_class_id")):
                desires.append((sid, w))
        elif t == "effect_key_status_skill":
            st = data.get("effect_key_status", "")
            if _skill_ok(battle, m, sk) and any(h.has_status(st) for h in _heroes(battle)):
                desires.append((sid, w))
        elif t == "fill_ally_captor_empty_skill":
            if _empty_captor(battle, m) is not None:
                cands = _captor_targets(battle, data)
                grab = _grab_skill(battle, m, brain)
                if cands and grab is not None and battle.can_use(m, grab):
                    desires.append((grab.id, w))
    pick = _weighted(rng, desires) if desires else "__random__"
    if pick == "__random__":
        usable = [s for s in m.skills if _skill_ok(battle, m, s) and not _is_bonus_only(battle, m, s)]
        if not usable:
            usable = [s for s in m.skills if _skill_ok(battle, m, s)]
        if not usable:
            return None, None
        sk = rng.choice(usable)
    else:
        sk = skills[pick]
    return sk, choose_target(battle, m, sk, brain)


def _is_bonus_only(battle, m, s) -> bool:
    """Skills that only exist for bonus-initiative or captor logic shouldn't be random picks."""
    for d in _brain(battle, m).get("bonus_initiative_desires", []):
        if d.get("data", {}).get("combat_skill_id_override") == s.id:
            return True
    return False


def _grab_skill(battle, m, brain):
    for d in brain.get("target_selection_desires", []):
        if d.get("type") == "fill_ally_captor_empty_target":
            sid = d.get("data", {}).get("specific_combat_skill_id")
            for s in m.skills:
                if s.id == sid:
                    return s
    return None


def _captor_targets(battle, data):
    heroes = [h for h in _heroes(battle) if not h.captured]
    out = []
    for h in heroes:
        if not data.get("can_target_deaths_door", True) and h.deaths_door:
            continue
        out.append(h)
    if not data.get("can_target_last_hero", True) and len(heroes) <= 1:
        return []
    return out


def choose_target(battle, m, sk, brain=None):
    brain = brain if brain is not None else _brain(battle, m)
    cands = battle.targets_for(m, sk)
    if not cands:
        return None
    if sk.target.aoe or sk.target.side == "self":
        return cands[0]
    rng = battle.rng
    if sk.target.side == "enemy":
        live = [c for c in cands if not c.is_corpse]
        cands = live or cands
    options = []
    exclusive = None
    for d in brain.get("target_selection_desires", []):
        data = d.get("data", {})
        spec = data.get("specific_combat_skill_id", "")
        if spec and spec != sk.id:
            continue
        enemy = data.get("is_enemy_target_desire", True)
        friendly = data.get("is_friendly_target_desire", False)
        if sk.target.side == "enemy" and not enemy:
            continue
        if sk.target.side == "ally" and not friendly:
            continue
        pool = _filter(cands, data)
        if not pool:
            continue
        t = d.get("type")
        sel = None
        if t in ("random_target", "next_initiative_target"):
            sel = pool
        elif t == "rank_target":
            sel = [c for c in pool if battle.rank_of(c) in battle.rank_targets[c.side]]
        elif t == "marked_target":
            sel = [c for c in pool if c.marked > 0]
        elif t == "stunned_target":
            sel = [c for c in pool if c.stunned]
        elif t == "health_target":
            key = lambda c: c.hp_ratio
            best = (max if data.get("is_greater_comparison") else min)(pool, key=key)
            sel = [best]
        elif t == "stress_target":
            hs = [c for c in pool if c.is_hero]
            if hs:
                best = (max if data.get("is_greater_comparison", True) else min)(hs, key=lambda c: c.stress)
                sel = [best]
        elif t == "resistance_target":
            rk = {"blight": "poison"}.get(data.get("resistance_type_id", "stun"),
                                          data.get("resistance_type_id", "stun"))
            key = lambda c: battle.resist(c, rk)
            best = (max if data.get("is_greater_comparison") else min)(pool, key=key)
            sel = [best]
        elif t == "ally_class_target":
            cls = data.get("ally_base_class_id")
            sel = [c for c in pool if c.base_class == cls]
            if data.get("is_guarded"):
                sel = [c for c in sel if c.guarded_by is not None]
        elif t == "fill_ally_captor_empty_target":
            sel = [c for c in _captor_targets(battle, data) if c in pool]
        if not sel:
            continue
        w = float(data.get("base_chance", 1.0))
        if data.get("is_exclusive_desire"):
            exclusive = sel
            break
        options.append((sel, w))
    if exclusive:
        return rng.choice(exclusive)
    pick = _weighted(rng, options) if options else None
    return rng.choice(pick if pick else cands)


def _filter(cands, data):
    out = []
    for c in cands:
        if c.is_hero:
            if data.get("can_target_deaths_door") is False and c.deaths_door:
                continue
            if data.get("can_target_afflicted") is False and c.affliction:
                continue
            if data.get("can_target_virtued") is False and c.virtue:
                continue
            if data.get("can_target_stunned") is False and c.stunned:
                continue
            if data.get("can_target_not_overstressed") is False and c.stress < 100:
                continue
        out.append(c)
    if data.get("can_target_last_hero") is False and len([c for c in cands if c.is_hero]) <= 1:
        return []
    return out


def rank_targeted(battle, m, sk) -> bool:
    """True if m's brain aims sk at marked ranks (Prophet's falling debris, Sapper's detonation)."""
    return any(d.get("type") == "rank_target" and d.get("data", {}).get("specific_combat_skill_id") == sk.id
               for d in _brain(battle, m).get("target_selection_desires", []))


def bonus_turns(battle, m, phase: str):
    """Bonus actions outside the normal initiative order.

    phase is "is_round_start", "is_round_in_progress" (after a turn mid-round) or
    "is_round_finish" (after the round's last turn). Mid-round triggers also need
    is_post_turn, per the brain data.
    """
    for d in _brain(battle, m).get("bonus_initiative_desires", []):
        data = d.get("data", {})
        if not data.get(phase):
            continue
        if phase == "is_round_in_progress" and not data.get("is_post_turn"):
            continue
        t = d.get("type")
        if t == "death":
            continue
        lim = data.get("monsters_size_limit")
        if lim is not None and sum(x.size for x in _monsters(battle)) > lim:
            continue
        if not _conditions(battle, m, data, 0):
            continue
        ok = False
        if t == "guaranteed":
            ok = True
        elif t == "hp_ratio_threshold":
            thr = data.get("health_ratio_threshold", 0.5)
            ok = (m.hp_ratio < thr) if data.get("is_under_threshold", True) else (m.hp_ratio >= thr)
        elif t == "ally_actor_class_count":
            n = sum(1 for x in _monsters(battle) if x.base_class == data.get("ally_base_class_id"))
            ok = data.get("ally_count_min", 0) <= n <= data.get("ally_count_max", 99)
        elif t == "last_skill":
            ok = battle.last_skill_id == data.get("last_combat_skill_id")
        elif t == "ally_last_damaged":
            ok = any(x.side == m.side and x is not m and x.base_class == data.get("ally_base_class_id")
                     for x in battle.last_damaged)
        if not ok:
            continue
        if data.get("ignore_if_stun") is not False and m.stunned:
            continue
        sid = data.get("combat_skill_id_override")
        sk = next((s for s in m.skills if s.id == sid), None)
        if sk is not None and battle.can_use(m, sk) and battle.targets_for(m, sk):
            battle.perform(m, sk, choose_target(battle, m, sk))
        elif sk is None and not sid:
            s2, tgt = choose(battle, m, 0)
            if s2 is not None:
                battle.perform(m, s2, tgt)
        if not m.alive:
            return


def on_death(battle, m):
    for d in _brain(battle, m).get("bonus_initiative_desires", []):
        if d.get("type") != "death":
            continue
        sid = d.get("data", {}).get("combat_skill_id_override")
        sk = next((s for s in m.skills if s.id == sid), None)
        if sk is not None:
            tg = battle.targets_for(m, sk)
            if tg:
                was = m.alive
                m.alive = True
                try:
                    battle.perform(m, sk, battle.rng.choice(tg))
                finally:
                    m.alive = was


def controlled_choice(battle, hero):
    """A hero under enemy control (Siren): attacks their former party."""
    usable = [s for s in hero.skills if s.is_attack and battle.can_use(hero, s) and battle.targets_for(hero, s)]
    if not usable:
        return None, None
    sk = battle.rng.choice(usable)
    return sk, battle.rng.choice(battle.targets_for(hero, sk))
