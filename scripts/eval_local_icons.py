"""Replay a saved local vision baseline and score the same confirmed fields."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guanyi.app.vision_service import VisionService
from guanyi.vision.images import prepare_image


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def fields(obs):
    result = {}

    def add(group, base, obj, names):
        for name in names.split():
            if obj.get(name) is not None:
                result[(group, base, name)] = obj[name]

    def statuses(group, base, owner):
        for i, status in enumerate(owner.get("statuses") or []):
            add(group, (*base, i), status, "name amount")

    add("scene", (), obs, "turn scene")
    add("player", (), obs["player"], "hp max_hp block energy max_energy")
    statuses("player_status", (), obs["player"])
    for i, card in enumerate(obs.get("hand") or []):
        add("hand", (i,), card, "name cost upgraded")
    for i, enemy in enumerate(obs.get("enemies") or []):
        add("enemy", (i,), enemy, "hp max_hp name block intent intent_damage intent_hits")
        statuses("enemy_status", (i,), enemy)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="旧回放清单，含 id 及识别记录 path")
    parser.add_argument("--out", type=Path, required=True, help="新建的本地结果目录")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    service = VisionService(out_dir=args.out/"vision")
    report = {"cases": [], "scores": {}}
    scores = {}
    for case in json.loads(read(args.baseline)):
        task = json.loads(read(Path("data/observations") / (case["id"] + ".json")))
        if task["state"] != "confirmed" or task["game"] != "sts2":
            raise ValueError("回放需要已确认的 STS2 局面")
        old = json.loads(read(case["path"]))
        image = task["source"]["image_path"]
        digest = prepare_image(image).sha256
        if digest != task["source"]["image"]["submitted_sha256"] or digest != old["image"]["submitted_sha256"]:
            raise ValueError("来源图与确认版本或旧识别记录不一致")
        new = service.recognize(image, backend="local", game="sts2", timeout_s=120)
        candidates = [fields(rec["observation"]) if rec.get("ok") else {} for rec in (old, new)]
        for key, expected in fields(task["payload"]).items():
            group = key[0] + "." + key[2] if key[0].endswith("_status") else key[0]
            for label in ("all", group):
                counts = scores.setdefault(label, Counter())
                counts["total"] += 1
                counts["before"] += candidates[0].get(key) == expected
                counts["after"] += candidates[1].get(key) == expected
        report["cases"].append({"id":case["id"], "revision":task["revision"], "sha256":digest,
                                "turn":task["payload"]["turn"], "before_path":case["path"],
                                "after_path":new["saved_path"], "ok":new["ok"], "error":new["error"],
                                "elapsed_ms":new["elapsed_ms"]})
        report["scores"] = scores
        (args.out/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(task["payload"]["turn"], new["status"], new["elapsed_ms"], flush=True)
    print(json.dumps(scores, ensure_ascii=False))
    return 0 if all(case["ok"] for case in report["cases"]) else 1


if __name__ == "__main__":
    sys.exit(main())
