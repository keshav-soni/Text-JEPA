"""Publication must preserve the reference and retry unfinished comparisons."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "weight_sweep", Path(__file__).resolve().parents[1] / "scripts/publish_sigreg_weight_sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


class PublicationLifecycle(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.results = self.root / "results"
        self.runs = [self.root / f"weight_{weight}" for weight in (50, 75, 100)]
        self.study = self.root / "study.json"
        for weight, run in zip((50, 75, 100), self.runs):
            (run / "checkpoints").mkdir(parents=True)
            (run / "checkpoints/latest.pt").write_bytes(f"checkpoint {weight}".encode())
            sweep.save(run / "run.json", dict(updates=3000, experiment=run.name,
                sigreg_scope="initial_and_future_horizon_mean", sigreg_batch_scaling=False,
                dataset_sha256="fixed dataset"))
            sweep.save(run / "config.yaml", dict(updates=3000, seed=42, sigreg_weight=weight))
            sweep.save(run / "summary.json", dict(complete=weight != 100))
            sweep.save(run / "checkpoint_verification.json", dict(verified=True, completed_updates=3000,
                sampler_and_lr_schedule_verified=True, training_episode_isolation_verified=True,
                final_checkpoint_sha256=hashlib.sha256((run / "checkpoints/latest.pt").read_bytes()).hexdigest()))
        sweep.save(self.runs[0] / "publication_verified.json", dict(original_reference_receipt=True))
        self.reference_receipt = (self.runs[0] / "publication_verified.json").read_bytes()
        sweep.save(self.study, dict(run_directories=list(map(str, self.runs)),
            new_run_directories=list(map(str, self.runs[1:])), results_root=str(self.results),
            results_python="python", comparison_experiment="comparison"))
        self.aggregate_calls = 0
        self.fail_comparison = False

    def exporter(self, command, check):
        self.assertTrue(check)
        self.assertIn("--no-run-receipt", command)
        experiment = command[command.index("--experiment") + 1]
        archive = self.results / "archive/alfworld/text-jepa" / experiment
        archive.mkdir(parents=True, exist_ok=True)
        folder = sweep.result_path(self.results, experiment)
        folder.mkdir(parents=True, exist_ok=True)
        if experiment == sweep.read(self.study)["comparison_experiment"]:
            self.aggregate_calls += 1
            if self.fail_comparison:
                raise sweep.subprocess.CalledProcessError(1, command)
            sweep.save(archive / "publication.json", dict(identity=[{}, {}, {}],
                plotted_sigreg_weights=[50.0, 75.0, 100.0]))
            (folder / "README.md").write_text("Comparison\n")
        else:
            sweep.save(archive / "verification.json", dict(csv_rows=3031))

    def test_partial_then_final_publication_preserves_reference(self):
        with patch.object(sweep.subprocess, "run", side_effect=self.exporter):
            sweep.publish(self.runs[1], self.study)
            self.assertEqual(sweep.read(self.study)["status"], "partial_published")
            self.assertFalse((self.root / "comparison_verified.json").exists())
            sweep.save(self.runs[2] / "summary.json", dict(complete=True))
            sweep.publish(self.runs[2], self.study)
            sweep.publish(self.runs[2], self.study)
        self.assertEqual(self.aggregate_calls, 1)
        self.assertTrue(sweep.read(self.study)["publication_complete"])
        self.assertEqual((self.runs[0] / "publication_verified.json").read_bytes(), self.reference_receipt)

    def test_failed_comparison_leaves_no_receipt_and_can_retry(self):
        sweep.save(self.runs[2] / "summary.json", dict(complete=True))
        self.fail_comparison = True
        with patch.object(sweep.subprocess, "run", side_effect=self.exporter):
            with self.assertRaises(sweep.subprocess.CalledProcessError):
                sweep.publish(self.runs[2], self.study)
            self.assertFalse((self.runs[2] / "publication_verified.json").exists())
            self.assertFalse((self.root / "comparison_verified.json").exists())
            self.fail_comparison = False
            sweep.publish(self.runs[2], self.study)
        self.assertTrue(sweep.read(self.runs[2] / "publication_verified.json")["comparison_published"])

    def test_organized_reports_keep_original_archive_identities(self):
        experiment = "expanded_corpus_3000_updates_horizon_mean_sigreg_75"
        comparison = "expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison"
        manifest = sweep.read(self.runs[1] / "run.json")
        manifest["experiment"] = experiment
        sweep.save(self.runs[1] / "run.json", manifest)
        study = sweep.read(self.study)
        study["comparison_experiment"] = comparison
        sweep.save(self.study, study)
        sweep.save(self.runs[2] / "summary.json", dict(complete=True))
        with patch.object(sweep.subprocess, "run", side_effect=self.exporter):
            sweep.publish(self.runs[1], self.study)
        base = self.results / "alfworld/text-jepa/sigreg_sweep_expanded_corpus_horizon_mean"
        self.assertTrue((base / "runs/updates_3000_weight_75").is_dir())
        self.assertTrue((base / "comparison/README.md").is_file())
        self.assertFalse((self.results / "alfworld/text-jepa" / experiment).exists())
        self.assertTrue((self.results / "archive/alfworld/text-jepa" / experiment / "verification.json").is_file())
        self.assertTrue((self.results / "archive/alfworld/text-jepa" / comparison / "publication.json").is_file())
        self.assertEqual(sweep.read(self.runs[0] / "publication_verified.json"), dict(original_reference_receipt=True))

    def test_checkpoint_mismatch_blocks_export(self):
        (self.runs[1] / "checkpoints/latest.pt").write_bytes(b"changed")
        with patch.object(sweep.subprocess, "run") as exporter:
            with self.assertRaises(AssertionError):
                sweep.publish(self.runs[1], self.study)
        exporter.assert_not_called()
        self.assertFalse((self.runs[1] / "publication_verified.json").exists())


if __name__ == "__main__":
    unittest.main()
