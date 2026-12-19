"""Engine tests. Run with:  python -m unittest discover -s tests

Most tests need the game installed (they read real game data); they are skipped otherwise.
"""
import os
import random
import unittest

from ddsim import gamedata, runner, scenarios
from ddsim.battle import Battle
from ddsim.combatant import HeroSpec, build_hero
from ddsim.gamedata import parse_target
from ddsim.hero_ai import DEFAULT_LOADOUTS, HeroAI, _compile_rule
from ddsim.parser import parse_line

HAVE_GAME = os.path.isdir(gamedata.game_dir())


class ParserTests(unittest.TestCase):
    def test_values(self):
        key, a = parse_line('skill: .id "smite" .atk 85% .dmg 6 12 .ok true .name "A B"')
        self.assertEqual(key, "skill")
        self.assertEqual(a["id"], ["smite"])
        self.assertAlmostEqual(a["atk"][0], 0.85)
        self.assertEqual(a["dmg"], [6, 12])
        self.assertIs(a["ok"][0], True)
        self.assertEqual(a["name"], ["A B"])

    def test_glued_attribute(self):
        _, a = parse_line('effect: .damage_high_multiply -33%.on_hit true')
        self.assertAlmostEqual(a["damage_high_multiply"][0], -0.33)
        self.assertIs(a["on_hit"][0], True)

    def test_targets(self):
        t = parse_target("~1234")
        self.assertTrue(t.aoe)
        self.assertEqual(t.side, "enemy")
        t = parse_target("@23")
        self.assertEqual(t.side, "ally")
        self.assertEqual(t.ranks, frozenset({2, 3}))
        self.assertEqual(parse_target("").side, "self")
        self.assertEqual(parse_target(12).ranks, frozenset({1, 2}))


@unittest.skipUnless(HAVE_GAME, "Darkest Dungeon not installed")
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gd = gamedata.load()

    def make(self, heroes=("crusader", "hellion", "plague_doctor", "vestal"), monsters=("necromancer_C",), seed=1):
        hs = [build_hero(self.gd, HeroSpec(h), DEFAULT_LOADOUTS[h]) for h in heroes]
        return Battle(self.gd, hs, list(monsters), random.Random(seed), HeroAI())

    def test_hero_stats_from_data(self):
        b = self.make()
        cru = b.sides[0][0]
        self.assertEqual(cru.max_hp, 61)            # crusader armour tier 4
        self.assertEqual(cru.dmg, (10.0, 19.0))     # crusader weapon tier 4
        self.assertAlmostEqual(cru.resist["stun"], 0.40 + 0.6)  # base + 6 resolve levels

    def test_hit_chance_cap(self):
        b = self.make()
        cru, nec = b.sides[0][0], b.sides[1][0]
        smite = next(s for s in cru.skills if s.id == "smite")
        self.assertLessEqual(b.hit_chance(cru, nec, smite), 0.95)

    def test_invulnerable_prot(self):
        b = self.make(monsters=("cauldron_empty_C", "hag_C"))
        cru, cauldron = b.sides[0][0], b.sides[1][0]
        smite = next(s for s in cru.skills if s.id == "smite")
        self.assertEqual(b.final_damage(50, cru, cauldron, smite), 0)

    def test_deaths_door_and_deathblow(self):
        b = self.make()
        h = b.sides[0][1]
        b.apply_damage(None, h, 999)
        self.assertTrue(h.alive)
        self.assertTrue(h.deaths_door)
        self.assertEqual(h.hp, 0)
        h.resist["death_blow"] = 0.0     # guarantee the next hit kills
        b.apply_damage(None, h, 1)
        self.assertFalse(h.alive)
        self.assertNotIn(h, b.sides[0])

    def test_heal_removes_deaths_door(self):
        b = self.make()
        h = b.sides[0][1]
        b.apply_damage(None, h, 999)
        b.heal(h, 5, None)
        self.assertFalse(h.deaths_door)
        self.assertTrue(any(x.source == "mortality" for x in h.buffs))

    def test_stun_skips_turn(self):
        b = self.make()
        nec = b.sides[1][0]
        nec.stunned = True
        before = len(b.sides[1])
        b.take_turn(nec, 0)
        self.assertFalse(nec.stunned)
        self.assertEqual(len(b.sides[1]), before)  # didn't act (no summon)
        self.assertTrue(any(x.source == "stun_recovery" for x in nec.buffs))

    def test_bleed_ticks(self):
        b = self.make()
        nec = b.sides[1][0]
        nec.dots.append(["bleed", 5.0, 2, None])
        hp = nec.hp
        b._tick_dots(nec)
        self.assertEqual(nec.hp, hp - 5)
        self.assertEqual(nec.dots[0][2], 1)

    def test_stress_resolve_check(self):
        b = self.make()
        h = b.sides[0][0]
        b.stress_damage(h, 100, None)
        self.assertTrue(h.affliction or h.virtue)

    def test_shared_health_pool(self):
        b = self.make(monsters=("formless_melee_C", "formless_guard_C", "formless_weak_C", "formless_ranged_C"))
        mons = b.sides[1]
        pool = mons[0].shared_pool
        self.assertIs(pool, mons[3].shared_pool)
        self.assertEqual(pool["max"], 51 * 4)
        b.apply_damage(None, mons[2], 10)
        self.assertEqual(pool["hp"], 51 * 4 - 10)

    def test_summons_in_front(self):
        b = self.make()
        nec = b.sides[1][0]
        e = self.gd.effects["NecroSummon 3"]
        b.summon(nec, e)
        self.assertIsNot(b.sides[1][0], nec)

    def test_fuse_makes_cannon_fire(self):
        b = self.make(monsters=("brigand_cutthroat_C", "brigand_cannon_C", "brigand_fuseman_C", "brigand_fusilier_C"))
        fuse = next(m for m in b.sides[1] if m.base_class == "brigand_fuseman")
        cannon = next(m for m in b.sides[1] if m.base_class == "brigand_cannon")
        b.perform(fuse, next(s for s in fuse.skills if s.id == "light_fuse"), cannon)
        from ddsim import monster_ai
        monster_ai.bonus_turns(b, cannon, "is_round_in_progress")
        self.assertIn(cannon.last_skill, ("cannon_boom", "cannon_misfire"))

    def test_hitting_wilbur_provokes_prince(self):
        b = self.make(monsters=("swine_prince_C", "swine_piglet_C"))
        prince = next(m for m in b.sides[1] if m.base_class == "swine_prince")
        wilbur = next(m for m in b.sides[1] if m.base_class == "swine_piglet")
        hel = b.sides[0][1]
        b.perform(hel, hel.skills[0], wilbur)
        b.last_damaged = [wilbur]
        from ddsim import monster_ai
        monster_ai.bonus_turns(b, prince, "is_round_in_progress")
        self.assertEqual(prince.last_skill, "obliterate_enraged")
        self.assertGreater(HeroAI()._retaliation(b, wilbur), 0)

    def test_riposte_valued_under_pressure(self):
        b = self.make(heroes=("man_at_arms", "highwayman", "houndmaster", "vestal"),
                      monsters=("brigand_cutthroat_C", "brigand_cutthroat_C", "brigand_fusilier_C"))
        maa = b.sides[0][0]
        e = self.gd.effects["MAA Riposte 5"]
        self.assertGreater(HeroAI()._riposte_value(b, maa, e), 3.0)

    def test_wiki_hit_formula(self):
        b = self.make()
        cru, nec = b.sides[0][0], b.sides[1][0]
        sk = next(s for s in cru.skills if s.can_miss)
        base = b.hit_chance(cru, nec, sk)
        self.assertEqual(b.hit_chance(cru, nec, sk, 5.0), 1.0)        # displayed >= 95% always hits
        self.assertAlmostEqual(b.hit_chance(cru, nec, sk, -5.0), 0.05)  # floor 5%
        cru.miss_streak = 3                                            # +4 per miss after the first
        self.assertAlmostEqual(b.hit_chance(cru, nec, sk), min(1.0, base + 0.08))

    def test_prot_cap(self):
        b = self.make()
        from ddsim.combatant import Buff
        nec = b.sides[1][0]
        nec.add_buff(Buff("combat_stat_add", "protection_rating", 0.9, duration=3, source="t"))
        self.assertAlmostEqual(b.stat_prot(nec, None), 0.80)

    def test_virtue_at_200_resets(self):
        b = self.make()
        h = b.sides[0][0]
        h.virtue, h.stress = "courageous", 190.0
        b.stress_damage(h, 20, None)
        self.assertIsNone(h.virtue)
        self.assertEqual(h.stress, 0.0)
        self.assertFalse(h.deaths_door)

    def test_corpse_lifetime_counts_from_death(self):
        b = self.make(monsters=("skeleton_spear_C", "necromancer_C"))
        sk = b.sides[1][0]
        sk.rounds_alive = 10
        b.apply_damage(b.sides[0][0], sk, 999)
        self.assertTrue(sk.is_corpse)
        self.assertEqual(sk.rounds_alive, 0)

    def test_stun_clears_riposte(self):
        b = self.make(heroes=("man_at_arms", "highwayman", "houndmaster", "vestal"))
        maa = b.sides[0][0]
        b.apply_effect("MAA Riposte 5", maa, maa, True, False, None)
        self.assertIsNotNone(maa.riposte)
        b.apply_effect("Stun 1", b.sides[1][0], maa, True, False, None, force=True)
        self.assertIsNone(maa.riposte)

    def test_lookahead_k1_matches_utility(self):
        base = runner.parse_team("crusader,hellion,plague_doctor,vestal")
        la = runner.parse_team("@lookahead:k=1 crusader,hellion,plague_doctor,vestal")
        for seed in (3, 7):
            a = runner.run_once(base, scenarios.get("hag"), seed)
            b = runner.run_once(la, scenarios.get("hag"), seed)
            self.assertEqual((a["outcome"], a["rounds"]), (b["outcome"], b["rounds"]))

    def test_dd_talisman_blocks_darkest_eye(self):
        hs = [build_hero(self.gd, HeroSpec("crusader", trinkets=("dd_trinket",)), DEFAULT_LOADOUTS["crusader"])]
        b = Battle(self.gd, hs, ["templar_ranged_mb_D"], random.Random(1), HeroAI())
        cru, imp = b.sides[0][0], b.sides[1][0]
        eye = next(s for s in imp.skills if s.id == "darkest_eye")
        self.assertEqual(b.final_damage(30, imp, cru, eye), 0)
        b.current_actor, b.current_skill = imp, eye
        b.stress_damage(cru, 40, imp)
        self.assertLessEqual(cru.stress, 40 * 0.2 + 1e-9)   # rules.json floors stress multipliers at 20%

    def test_deterministic(self):
        team = runner.parse_team("crusader,hellion,plague_doctor,vestal")
        a = runner.run_once(team, scenarios.get("prophet"), 42)
        b = runner.run_once(team, scenarios.get("prophet"), 42)
        self.assertEqual(a["outcome"], b["outcome"])
        self.assertEqual(a["rounds"], b["rounds"])
        self.assertEqual([h["hp"] for h in a["heroes"]], [h["hp"] for h in b["heroes"]])

    def test_rule_language(self):
        rule = _compile_rule("divine_grace @lowest_hp if ally_min_hp < 0.5")
        b = self.make()
        vestal = b.sides[0][3]
        b.sides[0][3 - 1].hp = 5  # plague doctor low
        b.sides[0].insert(2, b.sides[0].pop(3))  # vestal to rank 3 so divine_grace is usable
        res = rule(b, vestal, HeroAI())
        self.assertIsNotNone(res)
        self.assertEqual(res[0].id, "divine_grace")
        self.assertEqual(res[1].hp, 5)

    def test_team_parsing(self):
        t = runner.parse_team("cru,hel{level=5,weapon=3},pd[noxious_blast,plague_grenade,blinding_gas,incision],ves")
        self.assertEqual([h.cls for h in t.heroes], ["crusader", "hellion", "plague_doctor", "vestal"])
        self.assertEqual(t.heroes[1].level, 5)
        self.assertEqual(t.heroes[1].weapon, 3)
        self.assertEqual(t.heroes[2].skills[3], "incision")

    def test_all_scenarios_run(self):
        team = runner.parse_team("crusader,hellion,plague_doctor,vestal")
        for key, _ in scenarios.all_keys():
            for seed in range(3):
                r = runner.run_once(team, scenarios.get(key), seed)
                self.assertIn(r["outcome"], ("win", "loss", "timeout", "escaped"), key)


if __name__ == "__main__":
    unittest.main()
