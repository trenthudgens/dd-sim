"""Hero (player) decision making.

Two layers:

1. **Rules** (optional, per hero): an ordered list of strings like
   ``"divine_grace @lowest_hp if ally_min_hp < 0.4"``. The first rule whose
   condition holds and whose skill is usable with a valid target is taken.
2. **Utility AI** (default fallback): scores every legal (skill, target) pair
   using the engine's own combat math (hit/crit odds, damage after PROT, kill
   probability, stun/DoT odds vs resistances, healing urgency, stress) and
   picks the best one.

Scores are in rough "HP-equivalent" units so damage, healing, stuns and
stress relief can be compared.
"""
from __future__ import annotations

from . import monster_ai
from .combatant import Ctx
from .parser import first

# Sensible default 4-skill loadouts (override per hero in a team file).
DEFAULT_LOADOUTS = {
    "abomination": ("manacles", "rage", "slam", "absolution"),
    "antiquarian": ("festering_vapours", "invigorating_vapours", "protect_me", "fortifying_vapours"),
    "arbalest": ("sniper_shot", "sniper_mark", "battlefield_bandage", "suppressing_fire"),
    "bounty_hunter": ("collect_bounty", "target_tag", "uppercut", "finish_him"),
    "crusader": ("smite", "zealous_accusation", "stunning_blow", "inspiring_cry"),
    "grave_robber": ("lunge", "flashing_daggers", "thrown_dagger", "poison_dart"),
    "hellion": ("wicked_hack", "iron_swan", "if_it_bleeds", "adrenaline_rush"),
    "highwayman": ("wicked_slice", "pistol_shot", "point_blank_shot", "duelist_advance"),
    "houndmaster": ("hounds_rush", "howl", "guard_dog", "blackjack"),
    "jester": ("dirk_stab", "harvest", "slice_off", "inspiring_tune"),
    "leper": ("chop", "hew", "intimidate", "solemnity"),
    "man_at_arms": ("rampart", "bellow", "defender", "retribution"),
    "occultist": ("bloodlet", "abyssal_artillery", "weakening_curse", "wyrd_reconstruction"),
    "plague_doctor": ("noxious_blast", "plague_grenade", "blinding_gas", "battlefield_medicine"),
    "vestal": ("judgement", "dazzling_light", "divine_grace", "gods_comfort"),
}

HERO_ALIASES = {
    "abom": "abomination", "antiq": "antiquarian", "arb": "arbalest", "bh": "bounty_hunter",
    "cru": "crusader", "crus": "crusader", "gr": "grave_robber", "hel": "hellion", "hm": "houndmaster",
    "hwm": "highwayman", "hwy": "highwayman", "jes": "jester", "lep": "leper", "maa": "man_at_arms",
    "occ": "occultist", "pd": "plague_doctor", "ves": "vestal",
}


def _f(e, k, d=0.0):
    v = first(e, k, d)
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


class HeroAI:
    def __init__(self, rules: dict | None = None, weights: dict | None = None):
        self.rules = rules or {}          # hero name or class -> list[str]
        self.w = {"damage": 1.0, "kill": 1.5, "stun": 1.0, "dot": 0.8, "heal": 1.0, "stress": 0.6,
                  "buff": 1.0, "mark": 1.0}
        if weights:
            self.w.update(weights)
        self._threat_cache = {}
        self._compiled = {k: [_compile_rule(r) for r in v] for k, v in self.rules.items()}

    # ------------------------------------------------------------------ entry
    def choose(self, battle, hero):
        self._threat_cache = {}
        rules = self._compiled.get(hero.name) or self._compiled.get(hero.cls_id)
        if rules:
            for rule in rules:
                res = rule(battle, hero, self)
                if res is not None:
                    return res
        return self.best_action(battle, hero)

    def best_action(self, battle, hero):
        best, best_v = (None, None), 0.0
        for sk in hero.skills:
            if not battle.can_use(hero, sk):
                continue
            cands = battle.targets_for(hero, sk)
            if not cands:
                continue
            if sk.target.aoe or sk.target.side == "self":
                v = self.score(battle, hero, sk, None)
                if v > best_v:
                    best, best_v = (sk, cands[0]), v
            else:
                for t in cands:
                    v = self.score(battle, hero, sk, t)
                    if v > best_v:
                        best, best_v = (sk, t), v
        if best[0] is None or best_v < 1.0:
            mv = self._move_action(battle, hero)
            if mv is not None:
                return mv
        return best

    # ------------------------------------------------------------------ helpers
    def threat(self, battle, m) -> float:
        """Expected HP-equivalent damage per round the monster threatens."""
        if m.uid in self._threat_cache:
            return self._threat_cache[m.uid]
        if m.is_corpse:
            v = 0.5
        elif m.is_hero:            # a controlled ally on the enemy side
            v = -20.0
        else:
            v = self._skill_threat(battle, m) * max(1, m.turns_per_round)
            v += self._trigger_threat(battle, m)
            if m.prisoner is not None:
                # Freeing only matters as the prisoner gets hurt or stressed; captors
                # usually re-grab next round, so killing the grabber is often better.
                p = m.prisoner
                v += 30.0 * (1 - p.hp_ratio) + 0.15 * p.stress
            if m.is_boss:
                v += 8.0
            # Killing it damages a boss (e.g. DD4's flawed reflections hurt the Ancestor)
            dd = m.mclass.get("death_damage") if m.mclass else None
            if dd:
                cls = str(first(dd, "target_base_class_id", ""))
                if any(x.alive and x.base_class == cls for x in battle.sides[1]):
                    v += 15.0
            # Monsters whose presence buffs/heals an ally (e.g. an anchored hero
            # buffing the Drowned Captain) are worth removing.
            for other in battle.sides[1]:
                if other is m or not other.alive or other.mclass is None:
                    continue
                for comp in other.mclass.get_all("companion"):
                    if str(first(comp, "monster_class", "")) == m.base_class and comp.get("buffs"):
                        v += 12.0
            v = max(1.0, v)
        self._threat_cache[m.uid] = v
        return v

    def _skill_threat(self, battle, m) -> float:
        """Expected HP-equivalent value of one of m's actions, weighted by its brain's
        skill preferences when it has specific-skill desires."""
        vals = {sk.id: self._one_skill_threat(battle, sk) for sk in m.skills}
        if not vals:
            return 1.0
        brain = monster_ai._brain(battle, m)
        wts = {x["data"].get("combat_skill_id"): float(x["data"].get("base_chance", 0))
               for x in brain.get("skill_selection_desires", []) if x.get("type") == "specific_skill"}
        wts = {k: w for k, w in wts.items() if k in vals and w > 0}
        if wts:
            return sum(vals[k] * w for k, w in wts.items()) / sum(wts.values())
        return sum(vals.values()) / len(vals)

    def _one_skill_threat(self, battle, sk) -> float:
        if True:
            d = 0.0
            if sk.dmg_range:
                d = (sk.dmg_range[0] + sk.dmg_range[1]) / 2 * (1 + sk.crit)
                if sk.target.aoe:
                    d *= min(4, max(1, len(sk.target.ranks))) * 0.7
            for name in sk.effects:
                e = battle.gd.effects.get(name)
                if not e:
                    continue
                if "stress" in e:
                    d += _f(e, "stress") * 0.8 * (2.5 if sk.target.aoe else 1)
                if "dotBleed" in e or "dotPoison" in e:
                    d += (_f(e, "dotBleed") + _f(e, "dotPoison")) * _f(e, "duration", 3) * 0.5
                if "stun" in e:
                    d += 5
                if "capture" in e or "control" in e:
                    d += 15
                if "summon_monsters" in e:
                    d += 6
            return d

    def _retaliation(self, battle, t) -> float:
        """Threat of bonus attacks that damaging t provokes (e.g. hitting Wilbur makes the
        Swine Prince use Obliterate)."""
        v = 0.0
        for o in battle.sides[t.side]:
            if o is t or not o.alive or o.is_hero or o.is_corpse:
                continue
            for d in monster_ai._brain(battle, o).get("bonus_initiative_desires", []):
                data = d.get("data", {})
                if d.get("type") == "ally_last_damaged" and data.get("ally_base_class_id") == t.base_class:
                    sk = next((x for x in o.skills if x.id == data.get("combat_skill_id_override")), None)
                    v += self._one_skill_threat(battle, sk) if sk else self._skill_threat(battle, o)
        return v

    def _trigger_threat(self, battle, m) -> float:
        """Threat inherited from allies whose bonus turns m's skills trigger
        (e.g. the Fuseman's light_fuse makes the Pounder's cannon fire)."""
        mine = {sk.id for sk in m.skills}
        v = 0.0
        for o in battle.sides[1]:
            if o is m or not o.alive or o.is_hero or o.is_corpse:
                continue
            for d in monster_ai._brain(battle, o).get("bonus_initiative_desires", []):
                if d.get("type") == "last_skill" and d.get("data", {}).get("last_combat_skill_id") in mine:
                    v += self._skill_threat(battle, o)
        return v

    def effect_chance_m(self, battle, actor, target, m, skill) -> float:
        ch = m.chance
        if m.kind:
            from .battle import CHANCE_BUFF
            ck = CHANCE_BUFF.get(m.kind)
            if ck:
                ch += actor.sum_buffs(ck, "", Ctx(battle, target, skill))
            ch -= battle.resist(target, m.kind, Ctx(battle, actor, skill))
        return max(0.0, min(1.0, ch))

    def effect_chance(self, battle, actor, target, e, skill, crit=False) -> float:
        ch = _f(e, "chance", 1.0)
        kind = battle._resist_kind(e)
        if kind:
            from .battle import CHANCE_BUFF
            ck = CHANCE_BUFF.get(kind)
            if ck:
                ch += actor.sum_buffs(ck, "", Ctx(battle, target, skill))
            ch -= battle.resist(target, kind, Ctx(battle, actor, skill))
        return max(0.0, min(1.0, ch))

    # ------------------------------------------------------------------ scoring
    # Units: "party HP-equivalents". Damage to an enemy is worth the threat it
    # removes (its per-round danger x the fraction of its life we take away x the
    # rounds it would otherwise keep acting). Healing is worth the HP restored,
    # discounted heavily when the target isn't in danger.
    DPS_EST = 22.0   # rough party damage per round, used to convert damage to threat removed

    @staticmethod
    def hp_danger(ratio: float) -> float:
        if ratio > 0.75:
            return 0.1
        if ratio > 0.5:
            return 0.35
        if ratio > 0.3:
            return 0.8
        return 1.4

    @staticmethod
    def stress_danger(stress: float) -> float:
        if stress < 30:
            return 0.05
        if stress < 60:
            return 0.25
        if stress < 90:
            return 0.6
        if stress < 150:
            return 1.0
        return 1.6

    def score(self, battle, hero, sk, target) -> float:
        if sk.target.side == "enemy":
            return self._score_attack(battle, hero, sk, target)
        return self._score_support(battle, hero, sk, target)

    def _score_attack(self, battle, hero, sk, target):
        w = self.w
        if sk.target.aoe:
            targets = battle.targets_for(hero, sk)
        else:
            targets = [target]
            if not sk.ignore_guard and target.guarded_by is not None and target.guarded_by.alive:
                targets = [target.guarded_by]
        total = 0.0
        for t in targets:
            thr = self.threat(battle, t)
            if t.is_hero:  # controlled ally: never hurt them on purpose
                total -= 30.0
                continue
            p = battle.hit_chance(hero, t, sk)
            acc_m, crit_m = battle.attack_crit_acc_mods(hero, t, sk)
            p = min(0.95, p + acc_m)
            v = 0.0
            hp = t.cur_hp
            turns = max(1, t.turns_per_round)
            if sk.deals_damage:
                lo, hi = battle.damage_range(hero, t, sk)
                prot = 0.0 if sk.ignore_protection else battle.stat_prot(t, Ctx(battle, hero, sk))
                lo, hi = lo * (1 - prot), hi * (1 - prot)
                c = min(1.0, battle.crit_chance(hero, t, sk) + crit_m)
                avg = (1 - c) * (lo + hi) / 2 + c * hi * 1.5
                eff = p * min(avg, hp)
                if t.is_corpse:
                    v += w["damage"] * eff * 0.05
                else:
                    # threat removed: (eff/hp) of the target's life * threat/round * rounds it has left
                    rounds_left = max(1.0, hp / self.DPS_EST)
                    v += w["damage"] * (eff / max(1.0, hp)) * thr * rounds_left
                if hi > 0 and t.shared_pool is None and not t.is_corpse:
                    if lo >= hp:
                        pk = 1.0
                    elif hi >= hp:
                        pk = (1 - c) * (hi - hp) / max(1e-6, hi - lo) + c
                    elif hi * 1.5 >= hp:
                        pk = c
                    else:
                        pk = 0.0
                    v += w["kill"] * p * pk * thr
                ret = self._retaliation(battle, t) if not t.is_corpse else 0.0
                if ret:
                    v -= p * ret
                if c > 0:  # crits relieve party stress
                    v += p * c * 3.0 * self.stress_danger(hero.stress) * 2
            for m in battle.skill_metas(hero, sk):
                if m.is_mod or not m.condition(t):
                    continue
                e = m.e
                tt = m.target
                if tt == "target" and not t.is_corpse:
                    ech = self.effect_chance_m(battle, hero, t, m, sk) * p
                    if m.has_stun and not t.stunned:
                        v += w["stun"] * ech * thr / turns
                    if m.dot_total:
                        v += w["dot"] * ech * min(m.dot_total, hp) / max(1.0, hp) * thr * max(1.0, hp / self.DPS_EST)
                    if m.has_tag and t.marked <= 0:
                        v += w["mark"] * ech * (1 + self._mark_synergy(battle, hero))
                    if m.has_debuff:
                        v += w["buff"] * ech * self._debuff_value(battle, t, e, thr)
                    if m.has_move:
                        v += ech * 0.5
                    if m.has_unstealth and t.stealth:
                        v += ech * 3.0
                elif tt in ("performer", "performer_group_other") and t is targets[0]:
                    v += self._self_effect_value(battle, hero, e) * (p if not m.on_miss else 1)
            total += v
        return total

    def _mark_synergy(self, battle, hero) -> float:
        s = 0.0
        for h in battle.allies(hero):
            for sk in h.skills:
                for name in sk.effects:
                    e = battle.gd.effects.get(name)
                    if e and first(e, "keyStatus") == "tagged":
                        s += 3.0
        return s

    # ------------------------------------------------------------------ incoming pressure
    def _incoming(self, battle, hero) -> dict:
        """Expected attacks/damage/stress per round on `hero` from the current enemies.

        attackers: [(monster, attacks per round that can hit hero)] - used for riposte value
        single:    damage per round from single-target attacks (what a guard would absorb)
        aoe:       damage per round from AoE attacks
        stress:    stress per round
        """
        key = ("inc", hero.uid)
        if key in self._threat_cache:
            return self._threat_cache[key]
        heroes = [h for h in battle.allies(hero) if h.is_hero]
        rank = battle.rank_of(hero)
        enemies = [m for m in battle.enemies(hero, include_corpses=False) if not m.is_hero]
        triggers = set()
        for m in enemies:
            triggers |= {sk.id for sk in m.skills}
        out = {"attackers": [], "single": 0.0, "aoe": 0.0, "stress": 0.0}
        for m in enemies:
            turns = float(m.turns_per_round)
            if turns <= 0:
                fired = any(d.get("type") == "last_skill" and d.get("data", {}).get("last_combat_skill_id") in triggers
                            for d in monster_ai._brain(battle, m).get("bonus_initiative_desires", []))
                turns = 0.7 if fired else 0.0
            if turns <= 0 or m.stunned:
                turns *= 0.0 if turns <= 0 else 0.5
            if turns <= 0:
                continue
            mrank = battle.rank_of(m)
            brain = monster_ai._brain(battle, m)
            wts = {x["data"].get("combat_skill_id"): float(x["data"].get("base_chance", 0))
                   for x in brain.get("skill_selection_desires", []) if x.get("type") == "specific_skill"}
            usable = [sk for sk in m.skills if sk.target.side == "enemy" and (not sk.launch or mrank in sk.launch)]
            if not usable:
                continue
            ws = [wts.get(sk.id, 0.0) for sk in usable] if wts and any(wts.get(sk.id) for sk in usable) \
                else [1.0] * len(usable)
            tot = sum(ws) or 1.0
            n_att = 0.0
            for sk, wgt in zip(usable, ws):
                if wgt <= 0 or rank not in sk.target.ranks:
                    continue
                share = wgt / tot
                if sk.target.aoe:
                    p_t = 1.0
                else:
                    p_t = 1.0 / max(1, sum(1 for h in heroes if battle.rank_of(h) in sk.target.ranks))
                hit = battle.hit_chance(m, hero, sk)
                n = turns * share * p_t
                n_att += n
                if sk.dmg_range:
                    d = n * hit * (sk.dmg_range[0] + sk.dmg_range[1]) / 2 * (1 + sk.crit)
                    out["aoe" if sk.target.aoe else "single"] += d
                for name in sk.effects:
                    e = battle.gd.effects.get(name)
                    if e and "stress" in e:
                        out["stress"] += n * hit * _f(e, "stress")
            if n_att > 0:
                out["attackers"].append((m, n_att))
        self._threat_cache[key] = out
        return out

    def _riposte_value(self, battle, hero, e) -> float:
        """HP-equivalent value of a riposte stance: expected counterattacks over its
        duration, valued like ordinary damage (threat removed)."""
        rs = hero.riposte_skill
        if rs is None or hero.riposte is not None:
            return 0.0
        dur = max(1.0, _f(e, "duration", 3))
        dlo, dhi = _f(e, "damage_low_multiply"), _f(e, "damage_high_multiply")
        acc, crit_add = _f(e, "attack_rating_add"), _f(e, "crit_chance_add")
        trig = _f(e, "riposte_on_hit_chance_add", 1.0)
        v = 0.0
        for m, n in self._incoming(battle, hero)["attackers"]:
            p = min(0.95, battle.hit_chance(hero, m, rs) + acc)
            lo, hi = battle.damage_range(hero, m, rs, (dlo, dhi))
            prot = battle.stat_prot(m, Ctx(battle, hero, rs))
            c = min(1.0, battle.crit_chance(hero, m, rs) + crit_add)
            avg = ((1 - c) * (lo + hi) / 2 + c * hi * 1.5) * (1 - prot)
            hp = max(1.0, m.cur_hp)
            # ~0.6: the fight may end, the stance may be cleared, the riposter may be stunned or die
            dmg = min(hp, n * dur * 0.6 * trig * p * avg)
            v += self.w["damage"] * dmg / max(hp, self.DPS_EST) * self.threat(battle, m)
        return v

    def _guard_value(self, battle, guard, guarded, dur) -> float:
        inc = self._incoming(battle, guarded)["single"]
        worse = (self.hp_danger(guarded.hp_ratio) + (1.0 if guarded.deaths_door else 0.0)) \
            - 0.7 * (self.hp_danger(guard.hp_ratio) + (1.0 if guard.deaths_door else 0.0))
        return max(0.0, inc * min(dur, 3.0) * 0.7 * worse)

    @staticmethod
    def _effect_stats(battle, e) -> list:
        """[(stat, amount)] an effect changes: combat_stat keys and library buffs. Conditional
        library buffs (rule_type other than 'always') count half."""
        from .battle import STAT_ATTRS
        out = []
        if "combat_stat_buff" in e:
            for k, (_st, sub) in STAT_ATTRS.items():
                if k in e:
                    out.append((sub, _f(e, k)))
        ids = e.get("buff_ids")
        for bid in ids if isinstance(ids, list) else ([] if ids is None else [ids]):
            b = battle.gd.buffs.get(str(bid))
            if not isinstance(b, dict):
                continue
            st = b.get("stat_type", "")
            if st in ("combat_stat_add", "combat_stat_multiply"):
                st = b.get("stat_sub_type", "")
            amt = float(b.get("amount", 0) or 0)
            if b.get("rule_type", "always") != "always":
                amt *= 0.5
            out.append((st, amt))
        return out

    def _debuff_value(self, battle, t, e, thr) -> float:
        """HP-equivalent value of a debuff on enemy t: extra party damage it enables, or
        enemy damage it prevents, over (up to) three rounds."""
        stats = self._effect_stats(battle, e)
        if not stats:
            return 0.1 * thr
        dur = min(3.0, max(1.0, _f(e, "duration", 3)))
        n_en = max(1, len(battle.enemies(t, include_corpses=False)))
        hp = max(1.0, t.cur_hp)
        party_dmg = self.DPS_EST / n_en          # party damage into t per round
        per_dmg = thr / max(hp, self.DPS_EST)     # threat removed per point of damage
        v = 0.0
        for st, amt in stats:
            if st == "defense_rating" and amt < 0:
                v += party_dmg * min(0.5, -amt / 0.7) * dur * per_dmg
            elif st == "protection_rating" and amt < 0:
                v += party_dmg * min(0.8, -amt) * dur * per_dmg
            elif st in ("crit_received_chance",) and amt > 0:
                v += party_dmg * amt * 0.5 * dur * per_dmg
            elif st in ("damage_low", "damage_high") and amt < 0:
                v += thr * min(1.0, -amt) * dur * 0.5 * 0.5    # half each for low/high
            elif st == "attack_rating" and amt < 0:
                v += thr * min(0.6, -amt / 0.7) * dur * 0.5
            elif st == "crit_chance" and amt < 0:
                v += thr * -amt * 0.5 * dur * 0.5
            elif st == "speed_rating" and amt < 0:
                v += 0.3
            elif amt != 0:
                v += 0.05 * thr
        return min(v, 0.5 * thr)

    def _buff_value(self, battle, rec, e, name, aoe) -> float:
        """Defensive buffs valued by the damage/stress they should prevent; others flat."""
        if any(b.source == name for b in rec.buffs):
            return 0.0
        stats = self._effect_stats(battle, e)
        dur = 3.0 if str(first(e, "buff_duration_type", "")) == "combat_end" \
            else min(3.0, max(1.0, _f(e, "duration", 2)))
        inc = self._incoming(battle, rec)
        danger = 0.25 + self.hp_danger(rec.hp_ratio)
        v, other = 0.0, False
        for st, amt in stats:
            if st == "defense_rating":
                v += (inc["single"] + inc["aoe"]) * min(0.6, amt / 0.7) * dur * danger
            elif st == "protection_rating":
                v += (inc["single"] + inc["aoe"]) * min(0.8, amt) * dur * danger
            elif st == "stress_dmg_received_percent" and amt < 0:
                v += inc["stress"] * min(1.0, -amt) * dur * self.w["stress"] * (0.2 + self.stress_danger(rec.stress))
            else:
                other = True
        if other or not stats:
            v += 2.0 * self._pressure(battle, rec) * (0.5 if aoe else 1.0)
        return self.w["buff"] * v

    def _self_effect_value(self, battle, hero, e) -> float:
        v = 0.0
        if "healstress" in e:
            v += min(_f(e, "healstress"), hero.stress) * self.stress_danger(hero.stress) * self.w["stress"]
        if "heal" in e:
            v += min(_f(e, "heal"), hero.max_hp - hero.hp) * self.hp_danger(hero.hp_ratio)
        if "riposte" in e:
            v += self._riposte_value(battle, hero, e)
        elif any(k in e for k in ("combat_stat_buff", "buff_ids")) and _f(e, "chance", 1) > 0:
            v += self._buff_value(battle, hero, e, str(first(e, "name", "")), False) * 0.5
        return v

    def _pressure(self, battle, hero) -> float:
        enemies = battle.enemies(hero, include_corpses=False)
        return min(2.0, sum(self.threat(battle, m) for m in enemies) / 20.0)

    def _score_support(self, battle, hero, sk, target):
        w = self.w
        targets = battle.targets_for(hero, sk) if sk.target.aoe else [target if target is not None else hero]
        pressure = self._pressure(battle, hero)
        total = 0.0
        for t in targets:
            v = 0.0
            if sk.heal is not None:
                amt = (sk.heal[0] + sk.heal[1]) / 2 * (1 + hero.sum_buffs("hp_heal_percent"))
                amt *= max(0.0, 1 + t.sum_buffs("hp_heal_received_percent"))
                eff = min(amt, t.max_hp - t.hp)
                v += w["heal"] * eff * self.hp_danger(t.hp_ratio) * (0.6 + 0.4 * pressure)
                if t.deaths_door:
                    v += w["heal"] * 35.0
            for name in battle.skill_effects(hero, sk):
                e = battle.gd.effects.get(name)
                if not e:
                    continue
                tt = str(first(e, "target", "target"))
                rec = hero if tt == "performer" else t
                if tt == "performer" and t is not targets[0]:
                    continue
                if tt == "performer_group_other":
                    continue
                if "healstress" in e:
                    hs = _f(e, "healstress") * (1 + hero.sum_buffs("stress_heal_percent"))
                    v += w["stress"] * min(hs, rec.stress) * self.stress_danger(rec.stress)
                if "heal" in e:
                    v += w["heal"] * (min(_f(e, "heal"), rec.max_hp - rec.hp) * self.hp_danger(rec.hp_ratio)
                                      + (35.0 if rec.deaths_door else 0.0))
                if "cure" in e or "cure_bleed" in e or "cure_poison" in e:
                    dot = sum(d[1] * d[2] for d in rec.dots if d[0] in ("bleed", "poison"))
                    v += dot * (0.5 + self.hp_danger(rec.hp_ratio)) + (25.0 if rec.deaths_door and dot else 0)
                if "guard" in e:
                    g = t if not first(e, "swap_source_and_target", False) else hero
                    guarded = hero if g is t else t
                    if guarded.guarded_by is None and g is not guarded:
                        v += w["buff"] * self._guard_value(battle, g, guarded, _f(e, "duration", 2))
                if "riposte" in e:
                    v += self._riposte_value(battle, rec, e)
                elif any(k in e for k in ("combat_stat_buff", "buff_ids", "buff_type")):
                    v += self._buff_value(battle, rec, e, name, sk.target.aoe)
                if "tag" in e and tt == "performer" and rec.marked <= 0:
                    v += 0.5
            total += v
        return total

    def _move_action(self, battle, hero):
        """If none of our skills are usable from here, step toward a rank that has some."""
        if hero.move_skill is None or hero.immobilized:
            return None
        allies = battle.sides[hero.side]
        i = allies.index(hero)
        back, fwd = hero.move_skill.move
        best = None
        for j in range(max(0, i - fwd), min(len(allies) - 1, i + back) + 1):
            if j == i:
                continue
            rank = j + 1
            n = sum(1 for s in hero.skills if s.is_attack and (not s.launch or rank in s.launch))
            if n and (best is None or n > best[0]):
                best = (n, j)
        if best is None:
            return None
        cur = sum(1 for s in hero.skills if s.is_attack and (not s.launch or (i + 1) in s.launch))
        if best[0] <= cur:
            return None
        return hero.move_skill, best[1]


# --------------------------------------------------------------------------- #
# Rule mini-language
# --------------------------------------------------------------------------- #
def _rule_vars(battle, hero):
    allies = battle.allies(hero)
    enemies = battle.enemies(hero, include_corpses=False)
    heroes = [a for a in allies if a.is_hero]
    return {
        "round": battle.round,
        "my_hp": hero.hp_ratio, "my_stress": hero.stress, "my_rank": battle.rank_of(hero),
        "ally_min_hp": min((a.hp_ratio for a in heroes), default=1.0),
        "allies_dd": sum(1 for a in heroes if a.deaths_door),
        "allies_low": sum(1 for a in heroes if a.hp_ratio < 0.5),
        "party_max_stress": max((a.stress for a in heroes), default=0.0),
        "party_avg_stress": sum(a.stress for a in heroes) / max(1, len(heroes)),
        "bleeding_allies": sum(1 for a in heroes if a.has_status("bleeding")),
        "blighted_allies": sum(1 for a in heroes if a.has_status("poisoned")),
        "enemies": len(enemies),
        "corpses": sum(1 for m in battle.sides[1 - hero.side] if m.alive and m.is_corpse),
        "boss_alive": any(m.is_boss for m in enemies),
        "marked_enemies": sum(1 for m in enemies if m.marked > 0),
        "stunned_enemies": sum(1 for m in enemies if m.stunned),
        "captured_allies": sum(1 for h in battle.all_heroes if h.alive and h.captured),
        "torch": battle.torch,
        "has_riposte": hero.riposte is not None,
        "is_guarding": hero.guarding is not None,
        "uses": lambda sid: hero.skill_uses.get(sid, 0),
        "enemy": lambda cls: any(m.base_class == cls or m.cls_id == cls for m in enemies),
    }


def _select(battle, hero, cands, sel, ai):
    if not cands:
        return None
    if sel in ("", None, "best"):
        return None  # let the utility AI pick among candidates
    if sel == "self":
        return hero if hero in cands else None
    if sel in ("lowest_hp", "weakest"):
        return min(cands, key=lambda c: (c.hp_ratio, c.cur_hp))
    if sel == "lowest_hp_abs":
        return min(cands, key=lambda c: c.cur_hp)
    if sel == "highest_hp":
        return max(cands, key=lambda c: c.cur_hp)
    if sel in ("most_stressed", "highest_stress"):
        return max(cands, key=lambda c: c.stress)
    if sel == "boss":
        # skip invulnerable boss-tagged objects (e.g. the Hag's empty cauldron)
        b = [c for c in cands if c.is_boss and not c.is_corpse and c.base["prot"] < 1.0]
        return max(b, key=lambda c: ai.threat(battle, c)) if b else None
    if sel == "marked":
        b = [c for c in cands if c.marked > 0]
        return b[0] if b else None
    if sel == "unmarked":
        b = [c for c in cands if c.marked <= 0 and not c.is_corpse]
        return max(b, key=lambda c: ai.threat(battle, c)) if b else None
    if sel == "not_stunned":
        b = [c for c in cands if not c.stunned and not c.is_corpse]
        return max(b, key=lambda c: ai.threat(battle, c)) if b else None
    if sel in ("highest_threat", "threat"):
        b = [c for c in cands if not c.is_corpse] or cands
        return max(b, key=lambda c: ai.threat(battle, c))
    if sel == "random":
        return battle.rng.choice(cands)
    if sel == "deaths_door":
        b = [c for c in cands if c.deaths_door]
        return b[0] if b else None
    if sel == "corpse":
        b = [c for c in cands if c.is_corpse]
        return b[0] if b else None
    if sel == "captor":
        b = [c for c in cands if c.prisoner is not None]
        return b[0] if b else None
    if sel.startswith("rank"):
        r = int(sel[4:])
        b = [c for c in cands if r in battle.ranks_of(c)]
        return b[0] if b else None
    if sel.startswith("class:"):
        cls = sel[6:]
        b = [c for c in cands if c.base_class == cls or c.cls_id == cls]
        return b[0] if b else None
    raise ValueError(f"Unknown target selector '{sel}'")


def _compile_rule(text: str):
    """Compile ``"skill [@selector] [if <python expr>]"`` into a callable."""
    src = text.strip()
    cond = None
    head = src
    if " if " in src:
        head, cond = src.split(" if ", 1)
    parts = head.split("@")
    sid = parts[0].strip()
    sel = parts[1].strip() if len(parts) > 1 else ""
    code = compile(cond, f"<rule {text}>", "eval") if cond else None

    def rule(battle, hero, ai):
        if code is not None:
            try:
                if not eval(code, {"__builtins__": {"min": min, "max": max, "abs": abs, "len": len}},
                            _rule_vars(battle, hero)):
                    return None
            except Exception as ex:
                raise ValueError(f"Rule '{text}' failed: {ex}") from ex
        if sid in ("pass", "skip"):
            return (None, None)
        if sid == "move":
            return None
        sk = next((s for s in hero.skills if s.id == sid), None)
        if sk is None or not battle.can_use(hero, sk):
            return None
        cands = battle.targets_for(hero, sk)
        if not cands:
            return None
        if sk.target.aoe or sk.target.side == "self":
            return sk, cands[0]
        t = _select(battle, hero, cands, sel, ai)
        if t is None:
            if sel not in ("", "best"):
                return None
            t = max(cands, key=lambda c: ai.score(battle, hero, sk, c))
        return sk, t
    return rule
