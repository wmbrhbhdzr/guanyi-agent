"""用合成图片和模拟模型检查桌面四页，全程使用临时文件。"""

import copy
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guanyi.ai.llm_client import LlmResult
from guanyi.app.logging_setup import reset_loggers
from guanyi.app.model_settings import SettingsStore
from guanyi.app.observation_service import ObservationService
from guanyi.app.service import SessionService
from guanyi.app.vision_service import VisionService
from guanyi.data.store import JsonlStore
from guanyi.ui.main_window import GuanyiApp
from guanyi.vision.schema import OBSERVATION_EXAMPLE
from scripts.vision_demo import make_frame


class FakeVisionClient:
    def chat(self, messages, **kwargs):
        observation = copy.deepcopy(OBSERVATION_EXAMPLE)
        observation.update(turn=2, hand=[{"name": "STRIKE", "cost": 1, "upgraded": False}],
                           enemies=[{"name": "TEST SLIME", "hp": 23, "max_hp": 30, "block": 0,
                                     "intent": "ATTACK 10 x 1", "intent_damage": 10, "intent_hits": 1}])
        observation["player"].update(hp=68, max_hp=80, energy=3, max_energy=3, block=5)
        return LlmResult(ok=True, text=json.dumps(observation), model="fake", finish_reason="stop")


def main():
    with tempfile.TemporaryDirectory(prefix="guanyi-smoke-") as temp:
        root = Path(temp)
        fake = FakeVisionClient()
        app = GuanyiApp(service=SessionService(JsonlStore(root / "runs")),
                        vision=VisionService(client=fake, local_client=fake, out_dir=root / "vision"),
                        observations=ObservationService(root / "reviews"),
                        settings_store=SettingsStore(root / "settings.json"))
        try:
            app.on_new_run()
            panel = app.vision_panel
            panel.game_var.set("通用识别")
            panel.vision_backend.set("本地识图")
            app.update()
            assert panel.set_image(make_frame(str(root / "frame.png")))
            panel.run_button.invoke()
            deadline = time.monotonic() + 5
            while panel.busy and time.monotonic() < deadline:
                app.update()
                time.sleep(.01)
            assert not panel.busy and panel.result["ok"]
            panel.review_button.invoke()
            panel.editor.confirm_button.invoke()
            app.update()
            record = panel.record_panel
            panel.tabs.select(record)
            app.update()
            record.kind.set("end_turn")
            record.save_button.invoke()
            app.nb.select(app.tab_list)
            app.update()
            assert len(app.service.get_decisions(app.run_var.get())) == 1
            app.on_report()
            app.update()
            assert "结束回合" in app.report_text.get("1.0", "end")
            app.nb.select(app.tab_settings)
            app.update()
            assert app.tab_settings.save_button.winfo_ismapped()
            print("战斗助手、对局记录、复盘报告、设置均可用。合成截图，模拟识图，无外部请求。")
        finally:
            app.destroy()
            reset_loggers()


if __name__ == "__main__":
    main()
