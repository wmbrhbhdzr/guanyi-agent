"""Review/edit service shared by desktop and a future compact overlay.

No Tk dependencies, model calls or legacy single-enemy conversion. All methods
return defensive JSON snapshots, so views never mutate application state directly.
"""

import copy
import json
import os
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

from ..core.errors import ValidationError, StorageError, NotFoundError
from ..observation.contracts import CONTRACT_VERSION, adapter_for, empty_payload, extract_payload, CARD_TEMPLATE, ENEMY_TEMPLATE


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class ObservationService:
    def __init__(self, out_dir="data/observations"):
        self.out_dir = Path(out_dir)
        self._tasks = {}
        self._lock = threading.RLock()

    def _id(self, task_id):
        if not isinstance(task_id, str) or not re.fullmatch(r"obs-[0-9a-f]{32}", task_id):
            raise ValidationError("局面任务编号不合法")
        return self.out_dir / (task_id + ".json")

    def _write(self, task):
        path = self._id(task["task_id"])
        temp = path.with_suffix(".%s.tmp" % uuid.uuid4().hex)
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            temp.write_text(json.dumps(task, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            os.replace(temp, path)
        except (OSError, ValueError) as exc:
            raise StorageError("保存局面失败，当前修改仍保留，可重试") from exc
        finally:
            if temp.exists():
                temp.unlink()

    def create(self, result=None, run_id=None, game="generic"):
        with self._lock:
            if run_id is not None and (not isinstance(run_id, str) or not re.fullmatch(r"run-[A-Za-z0-9_-]{1,64}", run_id)):
                raise ValidationError("所属对局编号不合法")
            if result is None:
                payload, annotations = empty_payload(), []
            else:
                if not result.get("ok") or not isinstance(result.get("observation"), dict):
                    raise ValidationError("本次没有有效识别结果，可以选择手工录入")
                game = result.get("game_profile", "generic")
                try:
                    payload, annotations = extract_payload(result["observation"])
                except (TypeError, AttributeError, KeyError) as exc:
                    raise ValidationError("识别结果结构不完整，无法建立核对任务") from exc
            adapter_for(game).validate(payload)
            now = timestamp()
            task = {"contract_version": CONTRACT_VERSION, "task_id": "obs-"+uuid.uuid4().hex,
                    "game": game, "run_id": run_id, "state": "review", "revision": 0,
                    "created_at": now, "updated_at": now,
                    "source": {"kind": "manual" if result is None else "window" if result.get("capture") else "image",
                               "request_id": (result or {}).get("request_id"),
                               "image_path": (result or {}).get("capture_path") or (result or {}).get("image_path"),
                               "recognition_path": (result or {}).get("saved_path"),
                               "capture": copy.deepcopy((result or {}).get("capture")),
                               "image": copy.deepcopy((result or {}).get("image")),
                               "prompt_version": (result or {}).get("prompt_version")},
                    "original": copy.deepcopy(payload), "payload": copy.deepcopy(payload),
                    "raw_observation": copy.deepcopy((result or {}).get("observation")),
                    "recognition_warnings": copy.deepcopy((result or {}).get("warnings", [])),
                    "reference_annotations": annotations, "reference_scope": "original", "edits": [], "review_note": "",
                    "check": adapter_for(game).summary(payload)}
            self._write(task)
            self._tasks[task["task_id"]] = task
            return copy.deepcopy(task)

    def snapshot(self, task_id):
        with self._lock:
            self._id(task_id)
            if task_id not in self._tasks:
                raise NotFoundError("当前未打开该局面，请先加载草稿")
            return copy.deepcopy(self._tasks[task_id])

    def confirmed_input(self, task_id):
        """Future analysis/overlay port; confirmation is not proof of legality."""
        task = self.snapshot(task_id)
        if task["state"] != "confirmed":
            raise ValidationError("局面尚未确认，不能进入后续分析")
        return {key: task[key] for key in ("contract_version", "task_id", "revision", "game", "run_id",
                                           "payload", "source", "check", "review_note", "edits",
                                           "reference_annotations", "reference_scope")}

    def list_saved(self):
        if not self.out_dir.exists(): return []
        return sorted(p.stem for p in self.out_dir.glob("obs-*.json") if re.fullmatch(r"obs-[0-9a-f]{32}", p.stem))

    def load(self, task_id):
        with self._lock:
            path = self._id(task_id)
            if task_id in self._tasks:
                # A second view opening the task must not roll back unsaved in-memory edits.
                return copy.deepcopy(self._tasks[task_id])
            try:
                task = json.loads(path.read_text(encoding="utf-8"))
                if task["contract_version"] != CONTRACT_VERSION or task["task_id"] != task_id or task["state"] not in ("review", "confirmed", "discarded"):
                    raise ValueError("invalid envelope")
                adapter_for(task["game"]).validate(task["payload"])
                adapter_for(task["game"]).validate(task["original"])
                if type(task["revision"]) is not int or task["revision"] < 0 or not isinstance(task["source"], dict):
                    raise ValueError("invalid revision/source")
                for key in ("run_id", "check", "review_note", "reference_annotations", "reference_scope", "edits"):
                    if key not in task: raise ValueError("incomplete task")
                task["check"] = adapter_for(task["game"]).summary(task["payload"])
            except FileNotFoundError as exc:
                raise NotFoundError("找不到保存的局面") from exc
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise StorageError("局面文件无法读取或版本不兼容") from exc
            self._tasks[task_id] = task
            return copy.deepcopy(task)

    def _editable(self, task_id, revision):
        task = self.snapshot(task_id)
        if type(revision) is not int or task["revision"] != revision:
            raise ValidationError("局面已在其他视图更新，请刷新后重试", reason="stale_revision")
        if task["state"] != "review":
            raise ValidationError("该局面已确认或放弃，请重新进入编辑")
        return task

    def _commit(self, task, action, before=None, after=None, path=None):
        task["revision"] += 1; task["updated_at"] = timestamp()
        task["check"] = adapter_for(task["game"]).summary(task["payload"])
        task["edits"].append({"action": action, "path": copy.deepcopy(path), "before": copy.deepcopy(before),
                              "after": copy.deepcopy(after), "at": task["updated_at"]})
        self._tasks[task["task_id"]] = task
        return copy.deepcopy(task)

    def set_value(self, task_id, revision, path, value):
        with self._lock:
            task = self._editable(task_id, revision)
            if not isinstance(path, list) or not path or any(type(x) not in (str, int) for x in path):
                raise ValidationError("修改字段路径不合法")
            parent = task["payload"]
            try:
                for key in path[:-1]:
                    if type(key) is int and key < 0: raise KeyError(key)
                    parent = parent[key]
                key = path[-1]
                if isinstance(parent, list) and (type(key) is not int or not 0 <= key < len(parent)):
                    raise KeyError(key)
                if isinstance(parent, dict) and key not in parent: raise KeyError(key)
                before = copy.deepcopy(parent[key]); parent[key] = copy.deepcopy(value)
                if task["game"] == "sts2" and path[0] == "hand" and key == "cost":
                    if parent.pop("cost_marked", None) is False:
                        before = "无"
                    if value == "无":
                        parent.update(cost=None, cost_marked=False, upgraded=None)
                if path[0] == "hand" and key == "name" and before != value:
                    # A changed identity invalidates cached card semantics; no silent default fee.
                    for derived in ("card_type", "playable", "keywords", "cost_marked"):
                        parent.pop(derived, None)
                    parent["cost"] = None; parent["upgraded"] = None
                if "statuses" in path and key in ("name", "amount") and before != value:
                    parent.pop("source", None); parent.pop("description", None)
            except (KeyError, TypeError, IndexError):
                raise ValidationError("找不到要修改的字段") from None
            adapter_for(task["game"]).validate(task["payload"])
            return self._commit(task, "set", before, value, path)

    def add_item(self, task_id, revision, collection):
        with self._lock:
            task = self._editable(task_id, revision)
            if collection not in ("hand", "enemies"):
                raise ValidationError("这里只能新增手牌或敌人")
            if task["payload"][collection] is None: task["payload"][collection] = []
            task["payload"][collection].append(copy.deepcopy(CARD_TEMPLATE if collection == "hand" else ENEMY_TEMPLATE))
            adapter_for(task["game"]).validate(task["payload"])
            return self._commit(task, "add", path=[collection])

    def remove_item(self, task_id, revision, collection, index):
        with self._lock:
            task = self._editable(task_id, revision)
            items = task["payload"].get(collection) if collection in ("hand", "enemies") else None
            if not isinstance(items, list) or type(index) is not int or not 0 <= index < len(items):
                raise ValidationError("请选择一张手牌或一个敌人")
            before = items.pop(index)
            # Removing a creature invalidates indices: detach rather than silently reassign.
            if collection == "enemies":
                for tip in task["payload"].get("tooltips", []):
                    if tip["owner"] == "enemy": tip.update(owner="unknown", owner_index=None)
            return self._commit(task, "remove", before=before, path=[collection, index])

    def save(self, task_id, revision, confirm=False, note=""):
        with self._lock:
            if type(confirm) is not bool:
                raise ValidationError("确认标记必须是布尔值")
            task = self._editable(task_id, revision)
            if not isinstance(note, str) or len(note) > 2000:
                raise ValidationError("核对备注不能超过2000字")
            adapter_for(task["game"]).validate(task["payload"])
            task["review_note"] = note
            if confirm: task["state"] = "confirmed"
            task["revision"] += 1; task["updated_at"] = timestamp()
            task["check"] = adapter_for(task["game"]).summary(task["payload"])
            self._write(task)  # Persist before updating state; failure does not confirm.
            self._tasks[task_id] = task
            return copy.deepcopy(task)

    def transition(self, task_id, revision, state):
        with self._lock:
            task = self.snapshot(task_id)
            if type(revision) is not int or task["revision"] != revision: raise ValidationError("局面版本已变化，请刷新")
            if (task["state"], state) not in (("review", "discarded"), ("confirmed", "review")):
                raise ValidationError("不支持这个状态变更")
            task["state"] = state; task["revision"] += 1; task["updated_at"] = timestamp()
            self._write(task); self._tasks[task_id] = task
            return copy.deepcopy(task)
