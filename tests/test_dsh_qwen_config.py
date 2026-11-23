from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dsh_qwen_config import REMOTE_PRESET, render_remote_connection, rows_at_all_levels
from qwen_service import load_config


class DshBudgetTests(unittest.TestCase):
    def render(self, server_output):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            standard = directory / "standard.yml"
            standard.write_text(yaml.safe_dump([
                {"id": "delegation", "config": [
                    {"id": "tool-subagent", "config": {}},
                    {"id": "tool-subagent-fork", "config": {}},
                ]},
                {"id": "compaction-basic", "config": {}},
            ]))
            with patch("dsh_qwen_config.standard_preset", return_value=standard):
                rendered = render_remote_connection(
                    load_config(), directory, "http://127.0.0.1:18050/v1", "dsh",
                    server_output=server_output,
                )
            entries = {item["id"]: item["config"] for row in yaml.safe_load(rendered)
                       for item in row.get("insert", [row])}
            preset = Path(entries["dsh-tui-agent-presets"]["roots"][0]["path"]) / REMOTE_PRESET / "agent.cordis.yml"
            agents = {row["id"]: row["config"]["agentOptions"]
                      for row in rows_at_all_levels(yaml.safe_load(preset.read_text()))
                      if "agentOptions" in row["config"]}
            return entries, agents

    def test_large_route_keeps_daily_default_and_fork_budget(self):
        entries, agents = self.render(16384)
        providers = entries["llm-pi-ai"]["providers"]
        budgets = {name: route["models"][0]["maxTokens"] for name, route in providers.items()}
        self.assertEqual(budgets, {"qwen-remote": 8192, "qwen-remote-worker": 4096, "qwen-remote-long": 16384})
        self.assertEqual(entries["agent-default-model"]["provider"], "qwen-remote")
        self.assertEqual(agents["tool-subagent"]["provider"], "qwen-remote-worker")
        self.assertEqual(agents["tool-subagent-fork"]["maxTokens"], 8192)
        self.assertEqual(agents["tool-subagent-large"]["provider"], "qwen-remote-long")
        self.assertEqual(agents["tool-subagent-large"]["maxTokens"], 16384)
        self.assertEqual(entries["qwen-subagent-guard"]["maxActiveSubagents"], 2)

    def test_server_with_8k_ceiling_keeps_compatible_routes(self):
        entries, agents = self.render(8192)
        self.assertNotIn("qwen-remote-long", entries["llm-pi-ai"]["providers"])
        self.assertEqual(agents["tool-subagent-large"]["provider"], "qwen-remote")
        self.assertEqual(agents["tool-subagent-large"]["maxTokens"], 8192)

    def test_turbo_preserves_local_connection_and_budgets(self):
        base = load_config()
        turbo = load_config(mode="turbo")
        for field in ("name", "model", "key-file"):
            self.assertEqual(turbo["service"][field], base["service"][field])
        for field in ("host", "port", "served-model-name", "max-model-len", "override-generation-config"):
            self.assertEqual(turbo["engine"][field], base["engine"][field])
        self.assertEqual(turbo["dsh"], base["dsh"])
        self.assertEqual(turbo["service"]["profile"], "Turbo")
        self.assertEqual(len(turbo["service"]["gpus"]), turbo["engine"]["tensor-parallel-size"])
        self.assertEqual(turbo["engine"]["tensor-parallel-size"], 4)
        self.assertEqual(turbo["engine"]["compilation-config"]["cudagraph_mode"], "FULL_DECODE_ONLY")


if __name__ == "__main__":
    unittest.main()
