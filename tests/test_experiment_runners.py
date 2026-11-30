"""Exercise the public batch scripts with an offline stand-in for the case CLI."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNERS = {
    "main_experiment": ("run_paperbench.py", "main"),
    "no_reference_evidence": ("ablation/no_reference_evidence/run_ablation.py", "no_reference_evidence"),
    "no_implementation_requirement": ("ablation/no_implementation_requirement/run_ablation.py", "no_implementation_requirement"),
}


class BatchRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.calls = self.temp / "calls"
        self.python = self.temp / "fake-python"
        self.python.write_text(
            "#!/usr/bin/env bash\n"
            'printf "%s\\t%s\\t%s\\t%s\\n" "$2" "$3" "$5" "$7" >> "$CALLS"\n'
            'case "$3" in first-fail) exit 7 ;; second-fail) exit 1 ;; interrupt) exit 130 ;; esac\n'
        )
        self.python.chmod(0o755)

    def invoke(self, runner, *papers, keep_going=False):
        self.calls.write_text("")
        result = subprocess.run(
            ["bash", str(ROOT / "experiment_runners" / f"run_{runner}.sh"), *papers],
            env=dict(os.environ, PYTHON=str(self.python), CALLS=str(self.calls),
                     REPROAGENT_STAGE="plan", REPROAGENT_KEEP_GOING="1" if keep_going else ""),
            capture_output=True, text=True, check=False,
        )
        calls = [line.split("\t") for line in self.calls.read_text().splitlines()]
        return result, calls

    def test_independent_cases_run_after_a_failure(self):
        for runner, (entry, prefix) in RUNNERS.items():
            with self.subTest(runner=runner):
                result, calls = self.invoke(runner, "first-fail", "ok", "second-fail", keep_going=True)
                self.assertEqual([c[1] for c in calls], ["first-fail", "ok", "second-fail"])
                self.assertEqual(result.returncode, 7)
                for target, paper, run_id, stage in calls:
                    self.assertEqual((target, stage), (entry, "plan"))
                    self.assertTrue(run_id.startswith(f"{prefix}_{paper.replace('-', '_')}_"))
                self.assertIn("2 of 3 cases failed", result.stderr)
                self.assertIn(calls[0][2], result.stderr)
                self.assertIn(calls[2][2], result.stderr)
                self.assertNotIn(calls[1][2], result.stderr)

    def test_fail_fast_by_default(self):
        result, calls = self.invoke("main_experiment", "first-fail", "skipped")
        self.assertEqual(result.returncode, 7)
        self.assertEqual([c[1] for c in calls], ["first-fail"])

    def test_all_success_with_default_suite(self):
        result, calls = self.invoke("main_experiment")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(len({c[1] for c in calls}), 20)
        self.assertEqual(len(calls), 20)

    def test_missing_interpreter_stops_immediately(self):
        self.python.unlink()
        result, calls = self.invoke("main_experiment", "first", "skipped", keep_going=True)
        self.assertEqual(result.returncode, 127)
        self.assertEqual(calls, [])
        self.assertNotIn("skipped", result.stdout)

    def test_interrupted_run_stops_immediately(self):
        result, calls = self.invoke("main_experiment", "first-fail", "interrupt", "skipped", keep_going=True)
        self.assertEqual(result.returncode, 130)
        self.assertEqual([c[1] for c in calls], ["first-fail", "interrupt"])


if __name__ == "__main__":
    unittest.main()
