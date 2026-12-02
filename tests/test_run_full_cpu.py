import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_full_cpu


class FullCpuRunnerTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.dataset = run_full_cpu.DATASETS[0]
        self.args = SimpleNamespace(
            data_dir=root / "data", output_dir=root / "results", datasets=[self.dataset],
            models=["BPRMF"], simgcl_cl_rate=0.2,
            seed=2026, epochs=2, patience=5, threads=1, time_limit_hours=10, runs_per_invocation=1,
        )
        source = self.args.data_dir / self.dataset
        source.mkdir(parents=True)
        for split in ("train", "dev", "test"):
            (source / f"{split}.csv").write_text("test fixture", encoding="utf-8")
        self.args.output_dir.mkdir()

    @staticmethod
    def mock_training(command, **kwargs):
        log = Path(command[command.index("--log_file") + 1])
        log.write_text(
            "Test After Training: (HR@10:0.1,NDCG@10:0.1,HR@20:0.3,NDCG@20:0.2)\n",
            encoding="utf-8",
        )
        model = Path(command[command.index("--model_path") + 1])
        model.write_bytes(b"checkpoint")

    def test_completed_results_are_reused_only_with_matching_config_and_checkpoint(self):
        with patch.dict(run_full_cpu.MODEL_ARGS, {"BPRMF": ["--emb_size", "64"]}, clear=True):
            with patch.object(run_full_cpu.subprocess, "run", side_effect=self.mock_training) as child:
                run_full_cpu.run_plan(self.args)
                run_full_cpu.run_plan(self.args)
                self.assertEqual(child.call_count, 1)
                self.args.epochs = 1
                run_full_cpu.run_plan(self.args)
                self.assertEqual(child.call_count, 2)
                for path in self.args.output_dir.rglob("best.pt"):
                    path.unlink()
                run_full_cpu.run_plan(self.args)
                self.assertEqual(child.call_count, 3)

        with (self.args.output_dir / "results.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual([row["max_epochs"] for row in csv.DictReader(stream)], ["1"])
        self.assertEqual(len(list(self.args.output_dir.rglob("result.json"))), 2)

    def test_selecting_simgcl_and_changing_weight_uses_separate_checkpoints(self):
        self.args.models = ["SimGCL"]
        with patch.object(run_full_cpu.subprocess, "run", side_effect=self.mock_training) as child:
            run_full_cpu.run_plan(self.args)
            self.args.simgcl_cl_rate = 0.01
            run_full_cpu.run_plan(self.args)
            run_full_cpu.run_plan(self.args)

        commands = [call.args[0] for call in child.call_args_list]
        self.assertEqual([command[command.index("--model_name") + 1] for command in commands], ["SimGCL"] * 2)
        self.assertEqual([command[command.index("--cl_rate") + 1] for command in commands], ["0.2", "0.01"])
        self.assertNotEqual(
            commands[0][commands[0].index("--model_path") + 1],
            commands[1][commands[1].index("--model_path") + 1],
        )

    def test_timed_out_attempt_charges_wall_time_without_any_epoch_log(self):
        with patch.object(run_full_cpu.subprocess, "run", side_effect=subprocess.TimeoutExpired("main", 3)):
            with patch.object(run_full_cpu.time, "monotonic", side_effect=[10.0, 13.0]):
                self.assertEqual(run_full_cpu.run_plan(self.args), 124)
        budget_path = self.args.output_dir / "budget.json"
        self.assertEqual(json.loads(budget_path.read_text())["charged_seconds"], 3.0)
        with patch.object(run_full_cpu.subprocess, "run", side_effect=self.mock_training) as child:
            run_full_cpu.run_plan(self.args)
            self.assertEqual(child.call_args.kwargs["timeout"], 35997.0)


if __name__ == "__main__":
    unittest.main()
