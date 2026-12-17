import csv
import logging
import os
from types import SimpleNamespace

from examples.migrate_legacy_results import migrate_results_directory
from firm_ce.common.logging import init_results_directory
from firm_ce.system.scenario import Scenario


def test_init_results_directory_includes_scenario_before_timestamp():
    path = init_results_directory(
        model_name="firmeur_35_7pc",
        logging_flag=True,
        results_mode="new",
        scenario_name="7pc_35y",
        timestamp="20261218_060000",
    )
    assert path == os.path.join("results", "firmeur_35_7pc_7pc_35y_20261218_060000")

    temp_path = init_results_directory(
        model_name="firmeur_35_7pc",
        logging_flag=False,
        results_mode="new",
        scenario_name="7pc_35y",
        timestamp="20261218_060000",
    )
    assert temp_path == os.path.join("results", "temp")


def test_write_scenario_archive_writes_only_matching_row(tmp_path):
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    scenarios_csv = cfg_dir / "scenarios.csv"
    scenarios_csv.write_text(
        "id,scenario_name,resolution,load_multiplier,allowance,start_year,start_month,number_of_years,networksteps_max\n"
        "-1,Test,1,2,0.00002,2007,5,5,-1\n"
        "0,base,1,2,0.00002,2007,1,-1,-1\n"
        "2,7pc_35y,1,2,0.00002,-1,5,-1,-1\n",
        encoding="utf-8",
    )
    config_csv = cfg_dir / "config.csv"
    config_csv.write_text("id,name,value\n0,type,mhmga\n", encoding="utf-8")

    sol_dir = tmp_path / "results" / "firmeur_7pc_35y_20261218_060000"
    dummy_scen = SimpleNamespace(
        id=2,
        name="7pc_35y",
        solution_dir=str(sol_dir),
        scenario_data={"id": 2, "scenario_name": "7pc_35y"},
        logger=logging.getLogger("test_scen_archive"),
        model_data=SimpleNamespace(
            config_directory=str(cfg_dir),
            model_location="new",
            logging_flag=True,
        ),
    )
    dummy_scen.write_scenario_archive = Scenario.write_scenario_archive.__get__(dummy_scen)
    Scenario.create_solution_directory(dummy_scen)

    archive = sol_dir / "scenario_archive.csv"
    assert archive.is_file()
    assert (sol_dir / "config_archive.csv").is_file()
    assert (sol_dir / "log.txt").is_file()

    with open(archive, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2
    assert rows[0][1] == "scenario_name"
    assert rows[1] == ["2", "7pc_35y", "1", "2", "0.00002", "-1", "5", "-1", "-1"]


def test_migrate_legacy_results_on_tmp_path(tmp_path):
    res_root = tmp_path / "results"
    res_root.mkdir()

    # 1. temp folder (must be skipped)
    temp_dir = res_root / "temp"
    temp_dir.mkdir()
    (temp_dir / "latest_population.npy").write_text("temp", encoding="utf-8")

    # 2. single-scenario legacy folder
    leg1 = res_root / "firmeur_1y_7pc_e_20261215_193416"
    (leg1 / "7percent_full" / "mga_logs").mkdir(parents=True)
    (leg1 / "config_archive.csv").write_text("cfg1", encoding="utf-8")
    (leg1 / "log.txt").write_text("log1", encoding="utf-8")
    (leg1 / "7percent_full" / "mga_logs" / "mga-noptima.csv").write_text("nopt", encoding="utf-8")

    # 3. multi-scenario legacy folder
    leg2 = res_root / "firmeur_multi_20261216_100000"
    (leg2 / "base_full").mkdir(parents=True)
    (leg2 / "test_simple").mkdir(parents=True)
    (leg2 / "config_archive.csv").write_text("cfg2", encoding="utf-8")
    (leg2 / "log.txt").write_text("log2", encoding="utf-8")
    (leg2 / "base_full" / "callback.csv").write_text("cb_base", encoding="utf-8")
    (leg2 / "test_simple" / "callback.csv").write_text("cb_test", encoding="utf-8")

    # 4. already-migrated flat folder (must be skipped)
    flat = res_root / "firmeur_already_7pc_20261217_120000"
    (flat / "mga_logs").mkdir(parents=True)
    (flat / "mhmga_config.json").write_text("{}", encoding="utf-8")

    # Dry-run makes no changes
    planned = migrate_results_directory(str(res_root), dry_run=True)
    assert len(planned) == 3
    assert leg1.is_dir()
    assert leg2.is_dir()

    # Actual migration
    migrated = migrate_results_directory(str(res_root), dry_run=False)
    assert len(migrated) == 3

    # Old legacy folders removed
    assert not leg1.exists()
    assert not leg2.exists()

    # Temp and already-flat folders untouched
    assert (temp_dir / "latest_population.npy").is_file()
    assert (flat / "mhmga_config.json").is_file()

    # Migrated single-scenario folder
    dst1 = res_root / "firmeur_1y_7pc_e_7percent_20261215_193416"
    assert (dst1 / "config_archive.csv").read_text(encoding="utf-8") == "cfg1"
    assert (dst1 / "log.txt").read_text(encoding="utf-8") == "log1"
    assert (dst1 / "mga_logs" / "mga-noptima.csv").read_text(encoding="utf-8") == "nopt"

    # Migrated multi-scenario folders
    dst2a = res_root / "firmeur_multi_base_20261216_100000"
    dst2b = res_root / "firmeur_multi_test_20261216_100000"
    assert (dst2a / "config_archive.csv").read_text(encoding="utf-8") == "cfg2"
    assert (dst2a / "callback.csv").read_text(encoding="utf-8") == "cb_base"
    assert (dst2b / "config_archive.csv").read_text(encoding="utf-8") == "cfg2"
    assert (dst2b / "callback.csv").read_text(encoding="utf-8") == "cb_test"
