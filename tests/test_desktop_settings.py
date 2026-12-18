"""真实 Tk 控件和临时配置，模型返回和 HTTP 均使用替身。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from guanyi.ai.llamacpp import _local_chat
from guanyi.app.logging_setup import reset_loggers
from guanyi.app.model_settings import CloudSettings, ModelSettings, SettingsStore, installed_models
from guanyi.app.observation_service import ObservationService
from guanyi.app.service import SessionService
from guanyi.data.store import JsonlStore
from guanyi.ui.main_window import GuanyiApp
from scripts.start_local_model import arguments


class SettingsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = SettingsStore(self.root / "private" / "desktop.json")
        self.store.default_url = "https://api.deepseek.com"
        self.store._env_key = "fixture-original"

    def start(self):
        self.app = GuanyiApp(service=SessionService(JsonlStore(self.root / "runs")),
                             observations=ObservationService(self.root / "reviews"),
                             settings_store=self.store)
        self.addCleanup(reset_loggers)
        self.addCleanup(self.app.destroy)
        self.form = self.app.tab_settings
        self.panel = self.app.vision_panel

    def test_navigation_and_small_window(self):
        self.start()
        app = self.app
        app.geometry("1060x660")
        app.update()
        self.assertEqual([app.nb.tab(page, "text") for page in app.nb.tabs()],
                         ["战斗助手", "对局记录", "复盘报告", "设置"])
        self.assertEqual(app.nb.select(), str(self.panel))
        self.assertIn("最小化", self.panel.status_var.get())
        for w in (self.panel.stop_button, self.panel.auto_switch, self.panel.empty_manual, app.run_box):
            self.assertTrue(w.winfo_ismapped())
            self.assertGreaterEqual(w.winfo_width(), w.winfo_reqwidth())
        app.navigation[str(self.form)][0].invoke()
        app.update()
        self.assertEqual(app.nb.select(), str(self.form))
        self.assertTrue(self.form.save_button.winfo_ismapped())
        self.assertTrue(self.form.local_box.winfo_ismapped())
        for widget in (self.form.vision.key_entry, self.form.analysis.key_entry, self.form.attach_box):
            self.assertTrue(widget.winfo_ismapped())
            self.assertGreaterEqual(widget.winfo_height(), widget.winfo_reqheight())

    def test_import_controls_and_restore_without_model_request(self):
        self.start()
        panel = self.panel
        self.app.update()
        path = self.root / "sample.png"
        Image.new("RGB", (640, 400), "#663344").save(path)
        with patch.object(panel.service, "recognize", side_effect=AssertionError("unexpected inference")):
            self.assertTrue(panel.set_image(path))
            self.app.update()
            self.assertTrue(panel.run_button.winfo_ismapped())
            self.assertFalse(panel.start_button.winfo_ismapped())
            self.assertFalse(panel.auto_switch.winfo_ismapped())
            panel.leave_image_button.invoke()
            self.app.update()
            self.assertIsNone(panel.path)
            self.assertIsNone(panel._preview_image)
            self.assertFalse(panel.run_button.winfo_ismapped())
            self.assertTrue(panel.start_button.winfo_ismapped())
            self.assertTrue(panel.auto_switch.winfo_ismapped())

    def test_save_selects_both_model_clients_without_switching_to_cloud(self):
        self.start()
        self.form.vision.base_url.set("https://example.org/v1/")
        self.form.vision.key.set("fixture-new")
        self.form.vision.model.set("vision-2")
        self.form.analysis.base_url.set("https://text.example.org/v2")
        self.form.analysis.key.set("fixture-analysis")
        self.form.analysis.model.set("text-3")
        self.assertFalse(self.form.analysis_image.get())
        self.form.local_model.set("custom-local")
        self.panel._last_hash = "old"
        with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("unexpected network")):
            self.form.save_button.invoke()
        self.assertEqual(self.form.vision.key.get(), "")
        self.assertNotIn("fixture-new", self.form.status.get())
        self.assertNotIn("fixture-new", repr(self.store.load()))
        self.assertEqual(self.store.load().local_model, "custom-local")
        self.assertEqual(self.panel.vision_backend.get(), "本地识图")
        self.assertEqual(self.panel.analysis_panel.backend_var.get(), "本地")
        self.assertIsNone(self.panel._last_hash)
        self.assertEqual(self.form.analysis.key.get(), "")
        self.assertFalse(self.panel.analysis_service.attach_image)
        loaded = self.store.load()
        self.assertEqual(loaded, self.form.saved)
        self.assertNotIn("fixture-analysis", repr(loaded))
        for service, name, address, key in (
                (self.panel.service, "vision-2", "https://example.org/v1", "fixture-new"),
                (self.panel.analysis_service, "text-3", "https://text.example.org/v2", "fixture-analysis")):
            self.assertEqual(service.local_client.model, "custom-local")
            self.assertEqual(service.client.model, name)
            self.assertEqual(service.client.base_url, address)
            self.assertEqual(service.client.api_key, key)
            with patch.object(service.client, "_post", return_value=(
                    {"choices": [{"message": {"content": "ok"}}]}, 10)) as send:
                result = service.client.chat([], thinking={"type": "disabled"})
                url, payload, _ = send.call_args.args
                self.assertEqual(url, address + "/chat/completions")
                self.assertEqual(payload["model"], name)
                self.assertNotIn("thinking", payload)
                self.assertEqual(result.cost, {})

    def test_keep_environment_key_private_and_block_accidental_transfer(self):
        self.start()
        self.form.vision.model.set("v2")
        self.form.save()
        self.assertNotIn("fixture-original", self.store.path.read_text())
        self.assertEqual(self.panel.service.client.api_key, "fixture-original")
        self.form.vision.base_url.set("https://example.org/v1")
        self.form.save()
        self.assertIn("地址已改变", self.form.status.get())
        self.assertEqual(self.store.load().vision.base_url, self.store.default_url)
        self.form.vision.clear.set(True)
        self.form.save()
        self.assertEqual(self.panel.service.client.api_key, "")
        self.assertEqual(self.store.key_for(self.store.load().vision), "")
        self.assertEqual(self.panel.service.client.chat([]).error["code"], "missing_api_key")

        self.assertEqual(self.panel.analysis_service.client.api_key, "fixture-original")
        self.assertEqual(self.panel.analysis_service.client.base_url, self.store.default_url)
        self.assertNotIn("fixture-original", self.store.path.read_text())

    def test_legacy_shared_key_migrates_only_on_save_then_can_diverge(self):
        legacy = dict(base_url="https://old.example.org/v1", api_key="fixture-shared",
                      vision_model="reader", analysis_model="analyst", local_model="local-alias")
        self.store.path.parent.mkdir()
        self.store.path.write_text(json.dumps(legacy))
        self.start()
        self.assertEqual(json.loads(self.store.path.read_text()), legacy)
        self.assertEqual(self.form.vision.key.get(), "")
        self.assertEqual(self.form.analysis.key.get(), "")
        self.assertTrue(self.form.analysis_image.get())
        self.assertEqual(self.panel.service.client.model, "reader")
        self.assertEqual(self.panel.analysis_service.client.model, "analyst")
        self.assertEqual(self.panel.analysis_service.client.api_key, "fixture-shared")
        self.form.analysis.base_url.set("https://other.example.org")
        self.form.save()
        self.assertIn("云端分析", self.form.status.get())
        self.assertEqual(json.loads(self.store.path.read_text()), legacy)
        self.form.analysis.key.set("fixture-other")
        self.form.save()
        settings = self.store.load()
        self.assertEqual(settings.vision.api_key, "fixture-shared")
        self.assertEqual(settings.analysis.api_key, "fixture-other")
        self.assertFalse(settings.analysis_image)
        self.form.analysis.clear.set(True)
        self.form.save()
        self.assertEqual(self.store.load().analysis.api_key, "")
        self.assertEqual(self.panel.service.client.api_key, "fixture-shared")
        self.assertEqual(self.panel.analysis_service.client.api_key, "")

    def test_invalid_settings_and_inflight_requests_preserve_saved_config(self):
        endpoint = CloudSettings(self.store.default_url, "test", "old")
        self.store.save(ModelSettings(endpoint, endpoint, local_model="previous"))
        self.start()
        self.assertEqual(self.form.vision.key.get(), "")
        self.assertEqual(self.panel.service.local_client.model, "previous")
        self.form.local_model.set("new")
        self.panel.continuous = True
        self.form.save()
        self.assertEqual(self.store.load().local_model, "previous")
        self.panel.continuous = False
        self.form.vision.key.set("new")
        for url in ("http://example.org", "https://key@example.org", "https://example.org/v1/chat/completions",
                    "https://example.org?key=x", "https://", "https://example.org:99999"):
            self.form.vision.base_url.set(url)
            self.form.save()
            self.assertEqual(self.store.load().local_model, "previous")
        self.form.revert()
        self.assertEqual(self.form.local_model.get(), "previous")
        self.assertEqual(self.form.vision.key.get(), "")

    def test_gguf_scanning_and_launcher_use_same_alias_and_projector(self):
        vision = self.root / "vl"
        vision.mkdir()
        (vision / "Qwen3VL-2B-Instruct-Q4_K_M.gguf").touch()
        proj = vision / "mmproj-Qwen3VL-2B-Instruct-F16.gguf"
        proj.touch()
        (self.root / "text-only.gguf").touch()
        models = installed_models(self.root)
        self.assertEqual(set(models), {"qwen3-vl-2b", "text-only"})
        args = arguments("qwen3-vl-2b", models["qwen3-vl-2b"])
        self.assertEqual(args[args.index("--mmproj")+1], str(proj))
        self.assertEqual(args[args.index("--alias")+1], "qwen3-vl-2b")
        self.assertNotIn("--mmproj", arguments("text-only", models["text-only"]))

    def test_wrong_model_reply_is_not_adopted(self):
        with patch("guanyi.ai.llamacpp.urllib.request.build_opener") as opener:
            response = opener.return_value.open.return_value.__enter__.return_value
            response.read.return_value = json.dumps({
                "model": "old", "choices": [{"message": {"content": "old result"}}]})
            result = _local_chat({"model": "new"}, 1)
        self.assertFalse(result.ok)
        self.assertEqual(result.error["code"], "model_mismatch")
        self.assertEqual(result.text, "")
