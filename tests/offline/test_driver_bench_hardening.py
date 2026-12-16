# SPDX-License-Identifier: MIT
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import driver_bench as bench


def sample(value=20):
    return {"value": value, "bytes": None}


class ModuleCycleTest(unittest.TestCase):
    def cycle(self, *, loaded, running, installed="ABC", command=None, health=None):
        """Run one module cycle against fake module state and return trials, problem."""
        args = argparse.Namespace(module_cycle=True, yes=True, repetitions=1, deadline=bench.time.monotonic() + 40, timeout=40)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nvidia_rs" / "holders").mkdir(parents=True)
            with (patch.object(bench, "MODULE_ROOT", root), patch.object(bench.os, "geteuid", return_value=0),
                  patch.object(bench.shutil, "which", return_value=True),
                  patch.object(bench, "loaded_module", side_effect=loaded),
                  patch.object(bench, "running_build", side_effect=running),
                  patch.object(bench, "installed_build", return_value=installed),
                  patch.object(bench, "health_problem", return_value=None),
                  patch.object(bench, "check_health", return_value=health),
                  patch.object(bench, "command_sample", side_effect=command or (lambda *a: sample())) as run,
                  redirect_stderr(io.StringIO()) as stderr):
                trials, problem = bench.module_cycle(args, "nvidia_rs")
        return trials, problem, run, stderr.getvalue()

    def test_modprobe_success_without_a_loaded_module_is_a_terminal_reload_error(self):
        trials, problem, run, stderr = self.cycle(loaded=["nvidia_rs", None, None], running=["ABC"])
        self.assertEqual(run.call_count, 2)
        self.assertEqual(problem["code"], "module_not_loaded")
        self.assertEqual(problem["operation"], "module_load_us")
        self.assertEqual(problem["driver_state"], "unconfirmed")
        self.assertEqual(trials[0]["module_load_us"], {"error": {k: problem[k] for k in ("source", "code", "operation")}})
        self.assertNotIn("value", trials[0]["module_load_us"])
        self.assertIn("modprobe nvidia_rs", stderr)
        self.assertIn("run `modprobe nvidia_rs`", bench.describe(problem))

    def test_unload_requires_the_installed_build_to_match_the_running_one(self):
        for running, installed in ((["ABC"], "DEF"), ([None], "DEF"), (["ABC"], None)):
            with self.subTest(running=running, installed=installed):
                trials, problem, run, _ = self.cycle(loaded=["nvidia_rs"], running=running, installed=installed)
                run.assert_not_called()
                self.assertEqual((trials, problem["code"]), ([], "module_identity_unverified"))

    def test_reloaded_build_must_match_the_unloaded_build(self):
        trials, problem, run, _ = self.cycle(loaded=["nvidia_rs", "nvidia_rs", "nvidia_rs"],
                                             running=["ABC", "DEF"])
        self.assertEqual(problem["code"], "module_build_changed")
        self.assertEqual(problem["driver_state"], "loaded")
        self.assertIn("error", trials[0]["module_load_us"])

    def test_matching_build_after_reload_is_accepted(self):
        trials, problem, _, _ = self.cycle(loaded=["nvidia_rs"] * 2, running=["ABC", "ABC"])
        self.assertIsNone(problem)
        self.assertEqual(trials[0]["module_load_us"], sample())

    def test_failed_reload_reports_observed_state_and_recovery(self):
        def command(argv, name, timeout):
            return {"error": bench.error("timeout", name)} if argv[0] == "modprobe" else sample()

        _, problem, _, stderr = self.cycle(loaded=["nvidia_rs", None], running=["ABC"], command=command)
        self.assertEqual((problem["code"], problem["driver_state"], problem["module"]),
                         ("timeout", "unconfirmed", "nvidia_rs"))
        self.assertIn("Run `modprobe nvidia_rs` as root", stderr)

    def test_health_blocked_reload_gets_the_same_handoff(self):
        health = bench.error("kernel_health", "kernel taint check")
        calls = iter([None, health])
        args = argparse.Namespace(module_cycle=True, yes=True, repetitions=1, deadline=bench.time.monotonic() + 40, timeout=40)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nvidia" / "holders").mkdir(parents=True)
            with (patch.object(bench, "MODULE_ROOT", root), patch.object(bench.os, "geteuid", return_value=0),
                  patch.object(bench.shutil, "which", return_value=True),
                  patch.object(bench, "loaded_module", side_effect=["nvidia", None]),
                  patch.object(bench, "running_build", return_value="A"),
                  patch.object(bench, "installed_build", return_value="A"),
                  patch.object(bench, "health_problem", return_value=None),
                  patch.object(bench, "check_health", side_effect=lambda: next(calls)),
                  patch.object(bench, "command_sample", return_value=sample()),
                  redirect_stderr(io.StringIO())):
                _, problem = bench.module_cycle(args, "nvidia")
        self.assertEqual((problem["code"], problem["driver_state"]), ("module_unloaded", "unconfirmed"))
        self.assertIn("modprobe nvidia", bench.describe(problem))

    def test_run_carries_the_terminal_module_error_into_comparison(self):
        driver = {"module": "nvidia_rs", "nvrm_version": "580", "module_version": None, "kernel": "7",
                  "device_name": "GPU", "cuda_driver_api": 12090, "persistence_mode": "unknown"}
        failure = {**bench.error("module_not_loaded", "module_load_us"),
                   "driver_state": "unconfirmed", "module": "nvidia_rs"}
        trials = [{"module_unload_us": sample(), "module_load_us": {"error": bench.error("module_not_loaded", "module_load_us")}}]
        args = argparse.Namespace(pci_bdf=None, device=0, expect_module="nvidia_rs", repetitions=1,
                                  timeout=30, module_cycle=True, yes=True, skip=[],
                                  only=["module"])
        with (patch.object(bench, "driver_identity", return_value=driver),
              patch.object(bench, "preflight", return_value=None),
              patch.object(bench, "check_health", return_value=None),
              patch.object(bench, "module_cycle", return_value=(trials, failure)),
              patch.object(bench, "execute_worker", return_value=[{"identity": driver}]),
              redirect_stdout(io.StringIO())):
            report = bench.run(args)
        self.assertIn({"case": "module", **failure}, report["worker_errors"])
        bench.validate(report)
        other = json.loads(json.dumps(report))
        other["metrics"]["module_unload_us"]["trials"][0]["value"] = 40
        other["metrics"]["module_unload_us"] = bench.metric("module_unload_us",
                                                            other["metrics"]["module_unload_us"]["trials"], 1)
        rows = bench.metric_comparison(other, report, 5)
        self.assertEqual(rows["module_unload_us"][1], "partial")


if __name__ == "__main__":
    unittest.main()
