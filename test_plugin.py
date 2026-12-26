"""Offline tests: run with a Hermes checkout on PYTHONPATH (python3 -m unittest test_plugin)."""
import importlib.util
import pathlib
import unittest

spec = importlib.util.spec_from_file_location("scrokroad_plugin", pathlib.Path(__file__).with_name("__init__.py"))
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)


class ReasoningTest(unittest.TestCase):
    def effort(self, model, **cfg):
        return plugin.reasoning_effort_for(model, cfg)

    def test_unset_sends_nothing(self):
        self.assertIsNone(plugin.reasoning_effort_for("qwen4-35b-uncensored", None))
        self.assertIsNone(self.effort("qwen4-35b-uncensored"))

    def test_off(self):
        self.assertEqual(self.effort("qwen4-35b-uncensored", enabled=False), "none")
        self.assertEqual(self.effort("deepseek-v4.1-flash-1214", enabled=False), "none")
        self.assertEqual(self.effort("minimax-m3.1-flash", enabled=False), "low")  # cannot turn thinking off

    def test_clamp_to_nearest_weaker(self):
        self.assertEqual(self.effort("kimi-k3.1-pro", effort="medium"), "low")
        self.assertEqual(self.effort("kimi-k3.1-pro", effort="xhigh"), "high")
        self.assertEqual(self.effort("kimi-k3.1-pro", effort="ultra"), "max")
        self.assertEqual(self.effort("kimi-k3.1-pro", effort="minimal"), "low")  # weakest when none weaker

    def test_rejected_level_never_sent(self):
        # The API rejects "medium" on qwen4-35b-uncensored (live test 2026-12-18); Hermes' default is "medium".
        self.assertNotIn("medium", plugin.reasoning_levels("qwen4-35b-uncensored"))
        self.assertEqual(self.effort("qwen4-35b-uncensored", effort="medium"), "low")
        for model in plugin.MODELS:
            for level in plugin.EFFORT_LADDER:
                sent = self.effort(model, effort=level)
                self.assertIn(sent, plugin.reasoning_levels(model))

    def test_unknown_level_never_sent(self):
        self.assertIsNone(self.effort("kimi-k3.1-pro", effort="turbo"))

    def test_unlisted_model_passthrough(self):
        self.assertEqual(self.effort("some-new-model", effort="high"), "high")

    def test_profile(self):
        p = plugin.scrokroad
        self.assertEqual(p.base_url, "https://api.scrokroad.com/v1")
        self.assertEqual(p.get_model_context_length("glm-5.3-uncensored"), 1_048_576)
        self.assertFalse(p.model_capabilities["glm-5.3-uncensored"]["supports_vision"])
        self.assertTrue(p.model_capabilities["qwen4-35b-uncensored"]["supports_vision"])
        self.assertTrue(p.model_capabilities["glm-5.4-uncensored"]["supports_vision"])
        self.assertEqual(p.supported_reasoning_efforts("glm-5.4-uncensored"), ("low", "high", "max"))
        self.assertEqual(p.supported_reasoning_efforts("minimax-m3.1-flash"), ("low", "high", "max"))
        _, body = p.build_api_kwargs_extras(model="qwen4-35b-uncensored", reasoning_config={"effort": "none"})
        self.assertEqual(body, {"reasoning_effort": "none"})
        self.assertNotIn("waypoint-1.0", plugin.MODELS)


class OutputLimitTest(unittest.TestCase):
    def test_auxiliary_output_limit_is_sent(self):
        # Without it, the title request sent next to the first message has no limit and can hold a small balance.
        if not hasattr(plugin.scrokroad, "forwards_max_tokens"):
            self.skipTest("this Hermes has no forwards_max_tokens")
        self.assertTrue(plugin.scrokroad.forwards_max_tokens)


class HeadersTest(unittest.TestCase):
    def test_identifies_the_plugin(self):
        headers = plugin.scrokroad.default_headers
        self.assertEqual(headers["User-Agent"], f"scrokroad-hermes/{plugin.PLUGIN_VERSION}")
        self.assertEqual(headers["X-Title"], "Hermes Agent")

    def test_version_matches_plugin_yaml(self):
        manifest = pathlib.Path(__file__).with_name("plugin.yaml").read_text()
        self.assertIn(f"version: {plugin.PLUGIN_VERSION}", manifest)


if __name__ == "__main__":
    unittest.main()
