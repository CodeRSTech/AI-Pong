import csv
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.ga import GeneticAlgorithm
from src.ga.ga_core.rendered import RenderedPhase
from src.ga.player import IndividualPlayer
from src.game import Game
from src.training_cli import seed_everything


def run_generations(tmp_path, monkeypatch, render, verbose, variant):
    seed_everything(93)
    torch.set_num_threads(1)
    ga = GeneticAlgorithm(
        [IndividualPlayer() for _ in range(10)],
        output_dir=tmp_path, render=render, verbose_logging=verbose, seed=93,
        timeout=0.1, fps=20, speed=2.5, steps_per_frame=1, validation_games=1,
        sound_enabled=False,
        fitness_variant=variant,
    )
    ga.validator.duration_range = (0.01, 0.01)
    if render:
        def drive_window(game):
            for _ in range(300):
                if ga._rendered.phase == RenderedPhase.COMPLETE:
                    return
                game.training_update_callback(0.05)
            pytest.fail("Rendered lifecycle did not complete")

        monkeypatch.setattr(Game, "start", drive_window)
    ga.start(2)
    weights = [
        [parameter.detach().clone() for parameter in player.neural_net.parameters()]
        for player in ga.population
    ]
    return ga, weights, random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()


@pytest.mark.parametrize("render", [False, True])
@pytest.mark.parametrize("variant", ["legacy", "score-priority"])
def test_individuals_lineage_and_rng_parity(tmp_path, monkeypatch, render, variant):
    ga, weights, python_state, numpy_state, torch_state = run_generations(
        tmp_path, monkeypatch, render, True, variant
    )
    settings = json.loads((ga.run_dir / "settings.json").read_text(encoding="utf-8"))
    assert settings["verbose_logging"] is True
    assert settings["fitness"]["variant"] == variant
    assert settings["fitness"]["version"] == (1 if variant == "legacy" else 3)
    assert settings["spawn"]["difficulty"] == 7.5
    assert settings["spawn"]["serve_forgiveness"] == 0.25
    assert settings["variables"]["DIFFICULTY"] == 7.5
    with (ga.run_dir / "individuals.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert tuple(reader.fieldnames) == ga.individual_fields
        rows = list(reader)
    audits = [json.loads(line) for line in (ga.run_dir / "ga_lineage.jsonl")
              .read_text(encoding="utf-8").splitlines()]
    details = [json.loads(line) for line in (ga.run_dir / "selection_details.jsonl")
               .read_text(encoding="utf-8").splitlines()]
    scenarios = [json.loads(line) for line in (ga.run_dir / "validation_scenarios.jsonl")
                 .read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 20
    assert len(audits) == 2
    assert len(details) == 2
    assert [entry["generation"] for entry in scenarios] == [0, 1]
    for entry in scenarios:
        assert len(entry["scenarios"]) == 1
        scenario = entry["scenarios"][0]
        assert scenario["total_moves"] == scenario["left_moves"] + scenario["right_moves"]
        assert 0 <= scenario["cpu_moves"] <= scenario["physical_steps"]
        assert 0 <= scenario["total_moves"] <= scenario["physical_steps"]
        assert 0 < scenario["normal_ticks"] <= scenario["physical_steps"]
    calibration_path = ga.run_dir / "fitness_calibration.jsonl"
    if variant == "score-priority":
        calibration = [json.loads(line) for line in calibration_path.read_text(encoding="utf-8").splitlines()]
        assert [row["generation"] for row in calibration] == [0, 1]
        assert calibration[0]["progress_before"] == 0
        assert calibration[1]["progress_before"] == calibration[0]["progress_after"]
        assert calibration[1]["weight_used"] == calibration[0]["weight_next"]
    else:
        assert not calibration_path.exists()
    assert [a["generation"] for a in audits] == [0, 1]
    audit_fields = {
        "generation", "render", "fitness_variant", "wall_time_seconds", "simulated_time_seconds",
        "configured_timeout_seconds", "normal_ticks", "mean_physical_steps_per_zone", "population_size",
        "best_fitness", "mean_fitness", "median_fitness", "min_fitness",
        "mean_move_bonus", "negative_pre_multiplier_count", "mean_move_bonus_share",
        "mean_moves_ratio", "num_elites",
        "elite_uids", "elite_copies_added", "probabilistic_survivors", "culled_count", "post_cull_size",
        "post_repopulate_fresh_uids", "mating_pool_size", "mating_pool_unique_uids",
        "mating_pool_uids", "mating_pool_unique_sources", "matings", "mutation_scale",
        "mutation_probability", "dropped_before_next_gen_uids", "next_gen_origin_counts",
        "next_gen_unique_lineage_count",
    }
    for generation, audit in enumerate(audits):
        assert set(audit) == audit_fields
        population = [row for row in rows if int(row["generation"]) == generation]
        detail = details[generation]
        assert set(detail["evaluated"]) == {row["uid"] for row in population}
        assert detail["summary"]["stationary_count"] == sum(int(row["total_moves"]) == 0 for row in population)
        assert detail["summary"]["fresh_created"] == len(audit["post_repopulate_fresh_uids"])
        assert detail["summary"]["fresh_retained"] == audit["next_gen_origin_counts"]["fresh_random"]
        next_ids = {entry["uid"] for entry in detail["next_population"]}
        for uid, entry in detail["evaluated"].items():
            assert entry["selected"] == (entry["selection_draw"] < entry["selection_probability"])
            assert entry["retained"] == (uid in next_ids)
            assert set(entry["retained_elite_copy_uids"]) == set(entry["elite_copy_uids"]) & next_ids
        assert all(item["stage"] in ("selection", "repopulation", "offspring_replacement")
                   for item in detail["removed"])
        assert [int(row["rank"]) for row in population] == list(range(10))
        assert audit["render"] is render
        assert audit["fitness_variant"] == variant
        assert (audit["negative_pre_multiplier_count"] is None) == (variant == "score-priority")
        assert (audit["mean_move_bonus_share"] is None) == (variant == "score-priority")
        assert audit["population_size"] == 10
        assert audit["normal_ticks"] > 0
        assert audit["wall_time_seconds"] >= 0
        assert audit["simulated_time_seconds"] >= ga.timeout
        assert audit["mean_physical_steps_per_zone"] >= audit["normal_ticks"]
        assert len(audit["elite_copies_added"]) == audit["num_elites"] * 3
        assert len({clone["uid"] for clone in audit["elite_copies_added"]}) == audit["num_elites"] * 3
        assert all(clone["source_uid"] in audit["elite_uids"] for clone in audit["elite_copies_added"])
        assert audit["post_cull_size"] == len(audit["elite_copies_added"]) + len(audit["probabilistic_survivors"])
        assert audit["culled_count"] == 10 - len(audit["probabilistic_survivors"])
        for survivor in audit["probabilistic_survivors"]:
            row = population[survivor["rank"]]
            assert survivor["uid"] == row["uid"]
            assert survivor["fitness"] == float(row["selection_fitness"])
            assert float(row["selection_fitness"]) == pytest.approx(
                float(row["fitness"]) + float(row["validation_bonus"])
            )
            assert survivor["was_already_elite"] == (survivor["rank"] < audit["num_elites"])
            assert 0 <= survivor["favourable_factor"] <= 1
        assert len(audit["mating_pool_uids"]) == audit["mating_pool_size"]
        assert audit["mating_pool_unique_uids"] == len(set(audit["mating_pool_uids"]))
        assert sum(audit["next_gen_origin_counts"].values()) == 10
        assert 1 <= audit["next_gen_unique_lineage_count"] <= 10
        for row in population:
            assert row["fitness_variant"] == variant
            if variant == "score-priority":
                parts = [float(row[key]) for key in ("gap_score", "cpu_preference", "move_bonus",
                         "hits_score", "hits_streak_score")]
                assert float(row["fitness"]) == pytest.approx(sum(parts))
                assert float(row["movement_fraction"]) == pytest.approx(
                    int(row["total_moves"]) / int(row["physical_steps"])
                )
                assert float(row["movement_weight"]) == calibration[generation]["weight_used"]
                assert not row["pre_multiplier_sum"]
            else:
                parts = [float(row[key]) for key in ("gap_score", "move_bonus", "hits_score",
                         "hits_streak_score", "winning_streak_score")]
                assert float(row["fitness"]) == pytest.approx(
                    sum(parts) * float(row["score_ratio_multiplier"]) * float(row["victory_bonus_multiplier"])
                )
                assert not row["cpu_preference"]
            assert int(row["cpu_moves"]) <= int(row["physical_steps"])
            assert int(row["normal_ticks"]) == audit["normal_ticks"]
            assert int(row["physical_steps"]) >= audit["normal_ticks"]
            assert int(row["serves_total"]) >= 1
            assert int(row["serves_unsaveable_ai"]) + int(row["serves_unsaveable_cpu"]) <= int(row["serves_total"])
        if generation == 0:
            next_rows = {row["uid"]: row for row in rows if row["generation"] == "1"}
            for mating in audit["matings"]:
                assert set(mating) == {
                    "parent_1_uid", "parent_2_uid", "parent_1_source_uid", "parent_2_source_uid",
                    "is_clone_self_cross", "cut_points", "child_1_uid", "child_2_uid",
                }
                assert mating["parent_1_uid"] in audit["mating_pool_uids"]
                assert mating["parent_2_uid"] in audit["mating_pool_uids"]
                assert mating["is_clone_self_cross"] == (
                    mating["parent_1_source_uid"] == mating["parent_2_source_uid"]
                )
                for index in (1, 2):
                    child = next_rows[mating[f"child_{index}_uid"]]
                    assert child["origin"] == "offspring"
                    assert [int(child["crossover_cut_start"]), int(child["crossover_cut_end"])] == (
                        mating["cut_points"][index - 1]
                    )
                    expected_parents = [mating["parent_1_uid"], mating["parent_2_uid"]]
                    if index == 2:
                        expected_parents.reverse()
                    assert [child["parent_1_uid"], child["parent_2_uid"]] == expected_parents
            assert all(uid not in next_rows for uid in audit["dropped_before_next_gen_uids"])

    other, other_weights, py2, np2, torch2 = run_generations(tmp_path, monkeypatch, render, False, variant)
    assert not (other.run_dir / "individuals.csv").exists()
    assert not (other.run_dir / "ga_lineage.jsonl").exists()
    assert not (other.run_dir / "selection_details.jsonl").exists()
    assert [json.loads(line) for line in (other.run_dir / "validation_scenarios.jsonl")
            .read_text(encoding="utf-8").splitlines()] == scenarios
    assert (other.run_dir / "fitness_calibration.jsonl").is_file() == (variant == "score-priority")
    assert json.loads((other.run_dir / "settings.json").read_text())["verbose_logging"] is False
    assert python_state == py2
    assert all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
               for a, b in zip(numpy_state, np2))
    assert torch.equal(torch_state, torch2)
    assert all(torch.equal(a, b) for net_a, net_b in zip(weights, other_weights)
               for a, b in zip(net_a, net_b))


def test_fresh_individuals_dropped_by_offspring_are_audited(tmp_path, monkeypatch):
    players = [IndividualPlayer() for _ in range(10)]
    ga = GeneticAlgorithm(players, output_dir=tmp_path, render=False, seed=4)
    ga.run_dir.mkdir(parents=True)
    for player in players:
        player.calculate_fitness()
    ga._finish_fitness_calculation()
    monkeypatch.setattr(random, "random", lambda: 0.99)
    ga.cull_population()
    ga.repopulate()
    offspring = ga.crossover()
    removed = ga.population[-len(offspring):]
    assert all(player.origin == "fresh_random" for player in removed)
    ga.mutate_and_append_to_population(offspring)
    audit = json.loads((ga.run_dir / "ga_lineage.jsonl").read_text())
    removed_uids = {str(player.uid) for player in removed}
    assert removed_uids.issubset(audit["post_repopulate_fresh_uids"])
    assert removed_uids.issubset(audit["dropped_before_next_gen_uids"])
    assert any(mating["is_clone_self_cross"] for mating in audit["matings"])


def test_fitness_decomposition_matches_display_for_negative_gap():
    player = IndividualPlayer()
    player.scores.player, player.scores.cpu = 2, 10
    fitness = player.calculate_fitness("score-priority")
    parts = player.fitness_decomposition
    assert parts.gap_score == -8
    assert fitness == pytest.approx(sum(getattr(parts, key) for key in (
        "gap_score", "cpu_preference", "hits_score", "hits_streak_score", "move_bonus",
    )))
    assert f"{fitness:.8f}" in player.get_scores()


def test_movement_taper_uses_previous_population_median_and_never_reverses(tmp_path):
    players = [IndividualPlayer(), IndividualPlayer()]
    ga = GeneticAlgorithm(players, output_dir=tmp_path, render=False, fitness_variant="score-priority")

    def capture(generation, moves):
        ga.generation = generation
        for player, count in zip(players, moves):
            player.scores.left_moves = count
        zones = [
            SimpleNamespace(ai_player=player, physical_steps=steps, cpu_moves=0,
                            serves_total=1, serves_unsaveable_ai=0, serves_unsaveable_cpu=0)
            for player, steps in zip(players, (100, 200))
        ]
        ga._capture_gameplay(SimpleNamespace(zones=zones, normal_ticks=100, time_running=1))

    capture(0, (0, 0))
    assert ga._movement_calibration.weight_used == 20
    capture(1, (50, 100))
    assert ga._movement_calibration.median_movement_fraction == 0.5
    assert ga._movement_calibration.weight_used == 20
    assert ga._movement_calibration.weight_next == 11
    assert [player.movement_physical_steps for player in players] == [100, 200]
    capture(2, (10, 20))
    assert ga._movement_calibration.progress_before == 0.5
    assert ga._movement_calibration.progress_after == 0.5
    assert ga._movement_calibration.weight_used == 11
    capture(3, (100, 200))
    assert ga._movement_calibration.weight_next == 2


def test_score_priority_rejects_missing_gameplay_movement_data(tmp_path):
    """Missing zones must not silently reuse the preceding generation's weight."""
    ga = GeneticAlgorithm([IndividualPlayer(), IndividualPlayer()], render=False, output_dir=tmp_path)
    with pytest.raises(RuntimeError, match="Missing gameplay movement data"):
        ga._capture_gameplay(SimpleNamespace(zones=[]))


def test_cpu_movement_counts_only_actual_position_changes():
    player = IndividualPlayer()
    zone = Game([player], timeout=1).zones[0]
    zone.ball.speed.y = 1
    zone.cpu_move()
    assert zone.cpu_moves == 0
    zone.ball.speed.y = -1
    zone.ball.pos_x = zone.cpu_paddle.pos_x
    zone.cpu_move()
    assert zone.cpu_moves == 0
    zone.ball.pos_x += 1
    zone.cpu_move()
    assert zone.cpu_moves == 1
    zone.cpu_paddle.pos_x = zone.cpu_paddle.width / 2
    zone.ball.pos_x = -100
    zone.cpu_move()
    assert zone.cpu_moves == 1
