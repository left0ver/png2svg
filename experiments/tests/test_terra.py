"""Offline tests for the opt-in Sandbase runner and shared client."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_terra import MODEL, URL, TerraClient
from vlm_reviewer import VLMClient, VLMConfig


def reply(model=MODEL, status=200):
    response = Mock(status_code=status, text="confidential error")
    response.json.return_value = {
        "model": model,
        "choices": [{"message": {"content": '{"route":"architectural"}'}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 25},
    }
    return response


class TerraTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "work"
        self.root.mkdir()
        self.responses = self.root.parent / "cache"
        self.preview = self.root / "panel.png"
        self.preview.write_bytes(b"test-preview")
        self.kw = {
            "task_name": "route",
            "system_prompt": "return JSON",
            "user_text": "test",
            "image_paths": [self.preview],
            "max_retries": 0,
        }

    def client(self, live=True):
        with patch.dict(os.environ, {"PNG2SVG_VLM_API_KEY": "dummy-value-for-test"}):
            client = TerraClient(self.root, self.responses, live)
        client._session.post = Mock(return_value=reply())
        return client

    def test_requires_explicit_credentials(self):
        env = {"PNG2SVG_VLM_API_KEY": "", "OPENAI_API_KEY": "unused"}
        with patch.dict(os.environ, env), self.assertRaises(ValueError):
            TerraClient(self.root, self.responses, True)

    def test_transport_and_billing(self):
        client = self.client()
        result, meta = client.call_json(**self.kw)
        self.assertEqual(result, {"route": "architectural"})
        self.assertEqual(meta["response_model"], MODEL)
        self.assertIsNone(meta["cost_usd"])
        self.assertEqual(meta["completion_tokens"], 25)
        self.assertNotIn("dummy-value-for-test", repr(client.config))
        self.assertNotIn(
            "dummy-value-for-test", json.dumps(client.config.safe_summary())
        )
        self.assertFalse(client._session.trust_env)
        request = client._session.post.call_args
        self.assertEqual(request.args, (URL + "/chat/completions",))
        self.assertFalse(request.kwargs["allow_redirects"])
        self.assertEqual(request.kwargs["json"]["model"], MODEL)
        self.assertEqual(request.kwargs["json"]["reasoning_effort"], "low")
        self.assertNotIn("thinking", request.kwargs["json"])
        (saved,) = self.responses.iterdir()
        self.assertNotIn("dummy-value-for-test", saved.read_text())
        self.assertNotIn("base64", saved.read_text())

    def test_mismatch_and_redirect_are_not_cached(self):
        for bad in (reply("other"), reply(status=302), reply(status=401)):
            with self.subTest(bad=bad):
                client = self.client()
                client._session.post.return_value = bad
                with self.assertRaises(RuntimeError):
                    client.call_json(**self.kw)
                self.assertTrue(client.failed)
                self.assertNotIn("confidential", str(client.calls))
                self.assertFalse(list(self.responses.iterdir()))

    def test_replay_checks_pixels_and_prompts_without_network(self):
        live = self.client()
        result, _ = live.call_json(**self.kw)
        live.call_json(**self.kw)
        live._session.post.assert_called_once()
        replay = self.client(False)
        self.assertEqual(replay.call_json(**self.kw)[0], result)
        with self.assertRaises(RuntimeError):
            replay.call_json(**dict(self.kw, user_text="changed"))
        replay._session.post.assert_not_called()
        self.preview.write_bytes(b"changed image")
        replay = self.client(False)
        with self.assertRaises(RuntimeError):
            replay.call_json(**self.kw)
        replay._session.post.assert_not_called()

    def test_reject_original_and_symlink(self):
        source = self.root.parent / "drawing.png"
        source.write_bytes(b"original")
        link = self.root / "alias.png"
        link.symlink_to(source)
        client = self.client()
        for path in [source, link, self.root / "missing.png"]:
            with self.assertRaises(ValueError):
                client.call_json(**dict(self.kw, image_paths=[path]))
        client._session.post.assert_not_called()

    def test_other_model_keeps_own_parameters(self):
        client = VLMClient(VLMConfig(URL, "test", "other"))
        client._session.post = Mock(return_value=reply("other"))
        _, meta = client.call_json(**self.kw)
        payload = client._session.post.call_args.kwargs["json"]
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertGreater(meta["cost_usd"], 0)
