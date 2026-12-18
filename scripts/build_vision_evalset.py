"""Generate synthetic visual regression inputs and separate scoring labels on Windows."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw, ImageFont
from scripts.vision_demo import make_frame

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation/vision"


def main():
    images = OUT / "inputs"
    cases = OUT / "cases"
    images.mkdir(parents=True, exist_ok=True)
    cases.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 26)
    small = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 20)
    samples = []
    checks = {"scene": "combat", "turn": 2, "player.hp": 68, "player.max_hp": 80,
              "player.energy": 3, "player.max_energy": 3, "player.block": 5,
              "enemies.0.hp": 23, "enemies.0.max_hp": 30, "enemies.0.intent_damage": 10,
              "enemies.0.intent_hits": 1, "hand.0.name": "STRIKE", "hand.0.cost": 1}
    for index, kind in enumerate(("clear", "zero_energy", "x_cost", "multi_hit", "hidden_hud", "hud_only"), 1):
        p = images / ("E%02d.png" % index)
        make_frame(p)
        im = Image.open(p).convert("RGB")
        draw = ImageDraw.Draw(im)
        expected = dict(checks)
        if kind == "zero_energy":
            draw.rectangle((35, 80, 1160, 135), fill="#263b4a")
            draw.text((42, 88), "PLAYER  HP 10 / 80    ENERGY 0 / 3    BLOCK 0    TURN 2", font=font, fill="white")
            expected.update({"player.hp": 10, "player.energy": 0, "player.block": 0})
        elif kind == "x_cost":
            draw.rectangle((50, 470, 370, 580), fill="#3b4856")
            draw.text((56, 475), "WHIRLWIND", font=font, fill="#f9e1a8")
            draw.text((56, 535), "COST X", font=font, fill="white")
            expected.update({"hand.0.name": "WHIRLWIND", "hand.0.cost": "X"})
        elif kind == "multi_hit":
            draw.rectangle((776, 325, 1140, 370), fill="#56363d")
            draw.text((780, 329), "INTENT: ATTACK 2 x 3", font=small, fill="white")
            expected.update({"enemies.0.intent_damage": 2, "enemies.0.intent_hits": 3})
        elif kind == "hidden_hud":
            draw.rectangle((24, 65, 1176, 145), fill="#263b4a")
            draw.text((42, 88), "HUD OBSCURED - VALUES NOT VISIBLE", font=font, fill="white")
            expected.update({"turn": None, "player.hp": None, "player.max_hp": None,
                             "player.energy": None, "player.max_energy": None, "player.block": None})
        elif kind == "hud_only":
            im = im.crop((24, 65, 1176, 145))
            expected = {k: v for k, v in checks.items() if k.startswith("player.") or k == "turn"}
            expected.update({"hand": None, "enemies": None})
        im.save(p)
        samples.append({"id": p.stem, "kind": "synthetic", "scenario": kind, "expected": expected})
    im = Image.new("RGB", (1000, 650), "#25364a")
    draw = ImageDraw.Draw(im)
    for i, text in enumerate(("APP SETTINGS", "AUDIO    50", "LANGUAGE    ENGLISH", "RETURN")):
        draw.text((80, 80 + i * 100), text, font=font, fill="white")
    im.save(images / "E07.png")
    samples.append({"id": "E07", "kind": "synthetic", "scenario": "non_combat_out_of_scope",
                    "expected": {"player.hp": None, "player.energy": None, "turn": None},
                    "allowed": {"scene": ["menu", "unknown"]}})
    Image.new("RGB", (1000, 650), "black").save(images / "E08.png")
    samples.append({"id": "E08", "kind": "synthetic", "scenario": "blank_invalid_input", "expected_error": "invalid_image"})
    # Two views of the same synthetic board. The tooltip belongs to enemy 0.
    chinese = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
    for i in (9, 10):
        path = images / f"E{i:02d}.png"
        make_frame(path)
        with Image.open(path) as original:
            im = original.convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rounded_rectangle((360, 185, 730, 400), radius=12, fill="#56363d", outline="#d29083", width=2)
        for row, text in enumerate(("ENEMY: TEST ORB", "HP 18 / 24", "BLOCK 0", "INTENT: ATTACK 1 x 3")):
            draw.text((380, 200 + row * 43), text, font=font if row < 3 else small, fill="white")
        draw.text((380, 360), "难以杀灭 9", font=chinese, fill="#ffde9b")
        expected = {**checks, "enemies.0.hp": 18, "enemies.0.max_hp": 24,
                    "enemies.0.intent_damage": 1, "enemies.0.intent_hits": 3,
                    "enemies.1.hp": 23, "enemies.1.max_hp": 30,
                    "enemies.1.intent_damage": 10, "enemies.1.intent_hits": 1}
        sample = {"id": path.stem, "kind": "synthetic", "scenario": "two_enemies", "expected": expected}
        if i == 10:
            draw.rounded_rectangle((26, 257, 338, 394), radius=10, fill="#25344b", outline="#ffde9b", width=2)
            draw.polygon([(337, 351), (374, 375), (337, 386)], fill="#ffde9b")
            for row, text in enumerate(("难以杀灭", "单次受到的伤害", "不超过 9 点。")):
                draw.text((48, 270 + row * 37), text, font=chinese, fill="white")
            sample.update(scenario="hover_detail", required_tooltip="难以杀灭")
        im.save(path)
        samples.append(sample)
    for sample in samples:
        sample.update(image="inputs/%s.png" % sample["id"],
                      sha256=hashlib.sha256((images/(sample["id"]+".png")).read_bytes()).hexdigest(),
                      label_source="合成图生成参数")
        (cases/(sample["id"]+".json")).write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({"version": "synthetic-vision-v1", "cases": ["cases/%s.json" % s["id"] for s in samples]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Prepared", len(samples), "cases; labels never enter model messages")


if __name__ == "__main__":
    main()
