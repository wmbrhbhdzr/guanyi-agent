"""Replay explicit, ordered STS2 window events. No image uploads, inference or gameplay."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guanyi.app.battle_memory import BattleMemory
from guanyi.app.observation_service import ObservationService
from guanyi.observation.contracts import ENEMY_TEMPLATE, empty_payload
from scripts.eval_hybrid import fingerprint, intent_groups, read, require, score, sha, totals


def timings(values):
    if not values:
        return None
    return dict(n=len(values), mean_ms=round(statistics.mean(values), 4),
                median_ms=round(statistics.median(values), 4),
                p95_ms=sorted(values)[math.ceil(len(values)*.95)-1],
                over_3s=sum(v > 3000 for v in values))


def _reading(event, root):
    if "file" in event:
        path = root / event["file"]
        require(sha(path.read_bytes()) == event["sha256"], "冻结的窗口记录已变化")
        record = read(path)
    else:
        record = event["result"]
    if "output" in record:
        require(record["kind"] == "window_recognition" and record["adopted"], "只回放已采用的窗口任务")
        record = record["output"]
    # Do not reuse the candidate list generated during the original run.
    return {k: v for k, v in record.items() if k != "battle_memory"}


def _review(service, frame, event):
    task = service.create(frame, run_id=frame.get("review_run_id"))
    for index in event.get("adopt", []):
        task = service.adopt_candidate(task["task_id"], task["revision"], index)
    for path, value in event.get("edits", []):
        task = service.set_value(task["task_id"], task["revision"], path, value)
    return service.save(task["task_id"], task["revision"], confirm=True)


def _grade(event, obs, meta, counts, labels):
    # Only the scorer sees these offline labels. Never use them to infer boundaries.
    truth = event.get("truth") or {}
    enemies = obs.get("enemies") or []
    ids = truth.get("identities", [None]*len(enemies))
    require(len(ids) == len(enemies), "逐敌身份标注须与本帧识别行对应")
    names = truth.get("names", [None]*len(enemies))
    require(len(names) == len(enemies), "名称标注须与本帧识别行对应")
    for i, enemy in enumerate(enemies):
        row = meta["rows"][i] if meta else {}
        candidate = row.get("candidate")
        require(not candidate or enemy["name"] is None, "候选覆盖了本帧名称")
        if row and truth.get("battle"):
            track = row["track_id"]
            battle = truth["battle"]
            previous = labels.get(track)
            if previous:
                if previous[0] != battle:
                    counts["cross_battle"] += 1
                elif ids[i] and previous[1] and ids[i] != previous[1]:
                    counts["identity_mismatches"] += 1
            if ids[i] or not previous:
                labels[track] = (battle, ids[i])
        if enemy["name"] is not None:
            continue
        if not names[i]:
            counts["unlabelled"] += 1
            counts["unlabelled_candidates"] += bool(candidate)
            continue
        counts["missing"] += 1
        if candidate:
            counts["correct" if candidate == names[i] else "wrong"] += 1
        else:
            counts["abstained"] += 1


def replay(events, root=Path(".")):
    """An event stream is a single chronology. A reset must be explicit, never inferred from truth."""
    counts = Counter({k: 0 for k in ("correct", "wrong", "missing", "abstained", "unlabelled",
                                    "unlabelled_candidates", "identity_mismatches", "cross_battle")})
    labels, frames, confirmed, results = {}, {}, {}, []
    single, groups, fusion, elapsed = [], Counter(), [], []
    failures = retries = 0
    now = 0
    memory = BattleMemory(enabled=True, clock=lambda: now)
    with tempfile.TemporaryDirectory(prefix="guanyi-replay-") as folder:
        reviews = ObservationService(folder, memory=memory)
        for event in events:
            at = event["at_s"]
            require(type(at) in (float, int) and math.isfinite(at) and at >= now, "事件时间不能倒退")
            now = at
            kind = event["type"]
            if kind == "reset":
                memory.reset()
            elif kind == "pause":
                memory.pause()
            elif kind == "confirm":
                key = event["frame"]
                require(key in frames and key not in confirmed, "确认必须对应此前的未确认帧")
                memory.pause()
                task = _review(reviews, frames[key], event)
                confirmed[key] = task
            elif kind == "reopen":
                task = confirmed[event["frame"]]
                reviews.transition(task["task_id"], task["revision"], "review")
            else:
                require(kind == "frame", "未知事件类型")
                key = event["id"]
                require(key and key not in frames, "帧编号必须唯一")
                record = _reading(event, root)
                before = fingerprint(record)
                run_id = event.get("run_id", record.get("review_run_id"))
                memory.begin(key, dict(window=record.get("capture") or event["window"], run_id=run_id,
                                       game=record.get("requested_profile", "auto")))
                meta = memory.accept(key, record)
                require(fingerprint(record) == before, "回放改变了原始回答或单帧结果")
                frame = dict(record, review_run_id=run_id)
                if meta:
                    frame["battle_memory"] = meta
                    fusion.append(meta["fusion_ms"])
                frames[key] = frame
                results.append(dict(id=key, result_sha256=before, status=record["status"], memory=meta))
                retries += max(0, (record.get("attempts") or 0) - 1)
                if not record.get("ok"):
                    failures += record["status"] != "stopped"
                    continue
                if record["status"] in ("captured", "unchanged", "stopped"):
                    continue
                if "capture_elapsed_ms" in record:
                    elapsed.append(record["capture_elapsed_ms"])
                obs = record["observation"]
                _grade(event, obs, meta, counts, labels)
                reference = event.get("truth", {}).get("payload")
                if reference:
                    single.append(score(obs, reference))
                    groups.update(intent_groups(obs, reference))
    given = counts["correct"] + counts["wrong"]
    return dict(single_frame=totals(single), intent_groups=dict(groups), memory=dict(counts),
                precision=counts["correct"]/given if given else None,
                coverage=counts["correct"]/counts["missing"] if counts["missing"] else None,
                extra_model_calls=0, fusion=timings(fusion), archived_capture=timings(elapsed),
                failures=failures, retries=retries, frames=results)


def demo():
    """A synthetic clear/hidden/clear sequence with a visible exit and a cold start."""
    def frame(n, turn, name=None, scene="combat"):
        obs = empty_payload()
        obs.update(scene=scene, turn=turn)
        truth = {}
        rows = []
        if scene == "combat":
            obs["enemies"] = [dict(ENEMY_TEMPLATE, name=name, max_hp=50)]
            rows = [dict(index=0, anchor=[680, 360], span=[680, 800])]
            truth = dict(battle="A" if n < 5 else "B", identities=["one"],
                         names=["甲" if n < 5 else "乙"])
        record = dict(ok=True, status="partial", capture=dict(hwnd=1, pid=1, process="synthetic"),
                      capture_hash=f"synthetic-{n}", observation=obs, game_profile="sts2",
                      image=dict(submitted_size=[1000, 560]), monster_gallery=dict(rows=rows))
        return dict(type="frame", id=str(n), at_s=n*10, result=record, truth=truth)

    return dict(events=[frame(1, 1, "甲"), dict(type="confirm", at_s=12, frame="1"),
                        frame(2, 2), dict(type="confirm", at_s=22, frame="2", adopt=[0]),
                        frame(3, 2, "甲"), frame(4, None, scene="reward"), frame(5, 1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("manifest", type=Path, nargs="?", help="按时间排列的 JSON 事件清单")
    source.add_argument("--demo", action="store_true", help="使用合成事件演示，未请求模型")
    parser.add_argument("--out", type=Path, help="保存含逐帧来源的报告，默认只打印汇总")
    args = parser.parse_args()
    manifest = demo() if args.demo else read(args.manifest)
    result = replay(manifest["events"], Path(".") if args.demo else args.manifest.parent)
    result["mode"] = "synthetic_demo" if args.demo else "ordered_replay"
    result["manifest_sha256"] = fingerprint(manifest)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}, ensure_ascii=False, indent=2))
    return int(bool(result["memory"]["cross_battle"]))


if __name__ == "__main__":
    sys.exit(main())
