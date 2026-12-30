"""CPU-only session configuration/guard tests; do not start vLLM or CUDA."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import serve_session as session


class ServeSessionTests(unittest.TestCase):
    def arguments(self, *extra):
        return session.parse_args([
            "--gpus", "3,7", "--variant", "static", "--out", "/tmp/ep-unused-run",
            "--client-script", __file__, *extra,
        ])

    def test_primary_configuration_is_real_dp2_ep2(self):
        command = session.server_command("static", Path("/tmp/run"), 9001)
        self.assertEqual(command[command.index("--data-parallel-size") + 1], "2")
        self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "1")
        self.assertIn("--enable-expert-parallel", command)
        self.assertIn("--enable-prefix-caching", command)
        self.assertNotIn("--enforce-eager", command)
        self.assertNotIn("--enable-eplb", command)
        self.assertEqual(command[command.index("--max-model-len") + 1], "32768")

    def test_eplb_does_not_fall_back_to_cpu_staging(self):
        command = session.server_command("eplb", Path("/tmp/run"), 9001)
        configuration = json.loads(command[command.index("--eplb-config") + 1])
        self.assertFalse(configuration["use_async"])
        self.assertEqual(configuration["communicator"], "torch_nccl")
        self.assertEqual(configuration["num_redundant_experts"], 16)
        self.assertEqual((128 + configuration["num_redundant_experts"]) % 2, 0)
        self.assertEqual(configuration["window_size"], 32)
        self.assertEqual(configuration["step_interval"], 64)

    def test_diagnostic_variants_are_separate(self):
        routes = session.server_command("routes", Path("/tmp/run"), 9001)
        self.assertIn("--enable-return-routed-experts", routes)
        self.assertNotIn("--enable-eplb", routes)
        profile = session.server_command("profile", Path("/tmp/run"), 9001)
        configuration = json.loads(profile[profile.index("--profiler-config") + 1])
        self.assertEqual(configuration["max_iterations"], 20)
        self.assertEqual(configuration["torch_profiler_dir"], "/tmp/run/traces")

    def test_only_two_cards_and_bounded_duration(self):
        for extra in (("--gpus", "3,3"), ("--gpus", "1,2,3"), ("--seconds", "1801"), ("--seconds", "0")):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.arguments(*extra)

    def test_client_interface_and_no_argument_override(self):
        args = self.arguments("--client-args", '["--workload", "sharegpt"]')
        command = session.client_command(args, "http://127.0.0.1:9001")
        self.assertEqual(command[-2:], ["--workload", "sharegpt"])
        self.assertIn(str(args.out / "client"), command)
        with self.assertRaises(SystemExit):
            self.arguments("--client-args", '["--out=/tmp/wrong"]')

    def test_idle_check_rejects_external_or_memory_use(self):
        rows = [["3", "GPU-a", "0", "0"], ["7", "GPU-b", "0", "0"]]
        with patch.object(session, "smi_query", return_value=rows), patch.object(session, "compute_processes", return_value=[]):
            selected, _ = session.idle_gpu_uuids(["3", "7"])
            self.assertEqual(selected, {"GPU-a": "3", "GPU-b": "7"})
        with patch.object(session, "smi_query", return_value=rows), patch.object(session, "compute_processes", return_value=[("GPU-a", 123)]):
            with self.assertRaises(session.SessionStopped):
                session.idle_gpu_uuids(["3", "7"])
        busy = [["3", "GPU-a", "100", "0"], rows[1]]
        with patch.object(session, "smi_query", return_value=busy):
            with self.assertRaises(session.SessionStopped):
                session.idle_gpu_uuids(["3", "7"])

    def test_conflict_guard_ignores_own_groups_only(self):
        with patch.object(session, "compute_processes", return_value=[("GPU-a", 11), ("GPU-b", 22), ("GPU-else", 33)]), patch.object(session.os, "getpgid", side_effect=lambda pid: {11: 100, 22: 200}[pid]):
            conflicts = session.external_processes({"GPU-a": "3", "GPU-b": "7"}, {100})
        self.assertEqual(conflicts, [{"gpu": "7", "pid": 22, "process_group": 200}])

    def test_cleanup_signals_only_explicit_child_groups(self):
        children = [SimpleNamespace(pid=101, wait=lambda **kwargs: 0), SimpleNamespace(pid=102, wait=lambda **kwargs: 0)]
        with patch.object(session.os, "getpgrp", return_value=999), patch.object(session.os, "killpg") as kill:
            session.stop_own_groups(children)
        self.assertEqual([call.args[0] for call in kill.call_args_list], [102, 101, 102, 101])

    def test_cleanup_refuses_current_or_broad_group(self):
        for target in (0, 1, 999):
            with patch.object(session.os, "getpgrp", return_value=999), patch.object(session.os, "killpg") as kill:
                with self.assertRaises(RuntimeError):
                    session.stop_own_groups([SimpleNamespace(pid=target)])
                kill.assert_not_called()

    def test_early_failure_still_accounts_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "new-run"
            args = self.arguments("--out", str(out))
            with patch.object(session, "idle_gpu_uuids", side_effect=session.SessionStopped("occupied")):
                self.assertEqual(session.run_session(args), 1)
            metadata = json.loads((out / "meta.json").read_text())
            budget = json.loads((out / "budget.json").read_text())
            self.assertEqual(metadata["status"], "aborted")
            self.assertIn("occupied", metadata["stop_reason"])
            self.assertGreaterEqual(budget["reserved_gpu_hours"], 0)
            with self.assertRaises(FileExistsError):
                session.run_session(args)


if __name__ == "__main__":
    unittest.main()
