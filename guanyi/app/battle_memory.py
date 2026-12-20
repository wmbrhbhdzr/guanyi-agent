"""One live battle per desktop session. No persistence or calls to vision/models."""

import copy
from dataclasses import dataclass
import threading
import time
import uuid

from ..observation import sts2_tracking
from ..observation.sts2_hand import HandHistory


@dataclass(frozen=True)
class Evidence:
    task_id: str
    revision: int
    enemy_index: int
    frame_seq: int
    turn: int | None
    captured: float
    sight: sts2_tracking.EnemySight


@dataclass
class Track:
    track_id: str
    sight: sts2_tracking.EnemySight
    source: Evidence | None = None
    repeated_shape: bool = False


def _window(info):
    return info["hwnd"], info["pid"], info.get("process", "").casefold()


class BattleMemory:
    """Issue before capture, consume once on adoption, learn only after a durable review."""

    MAX_GAP = 120
    MAX_TURNS = 2

    def __init__(self, *, enabled=False, clock=time.monotonic):
        self.lock = threading.RLock()
        self.clock = clock
        self.enabled = enabled
        self.reset()

    def reset(self, *, enabled=None):
        with self.lock:
            if enabled is not None:
                self.enabled = enabled
            self._scope = self._pending = None
            self._clear()

    def _clear(self):
        self.battle_id = None
        self._turn = self._last_time = self._digest = self._gap_turn = None
        self._player_anchor = None
        self._frame = self._review_id = None
        self._seq = 0
        self._paused = False
        self._tracks = []
        self._hand = HandHistory()

    def pause(self):
        with self.lock:
            self._pending = None
            self._paused = True
            self._hand = HandHistory()

    def begin(self, task_id, context):
        with self.lock:
            if not self.enabled:
                return
            scope = (_window(context["window"]), context.get("run_id"), context.get("game", "auto"))
            if self._scope != scope:
                self._clear()
                self._scope = scope
            self._pending = (task_id, self.clock(), bool(context.get("vision_retry")))

    def cancel(self, task_id):
        with self.lock:
            if self._pending and self._pending[0] == task_id:
                self.pause()

    def skip(self, task_id):
        """Discard an unread capture without counting it as another decision point."""
        with self.lock:
            if self._pending and self._pending[0] == task_id:
                self._pending = None

    def _wait_for_bars(self, task_id, turn, started):
        # Keep the last complete anchors and their original expiry. No live
        # review, hand comparison or identity assignment for this capture.
        self.pause()
        self._frame = self._review_id = self._digest = None
        self._gap_turn = turn
        self._seq += 1
        rows = [dict(enemy_index=i, track_id=None, candidate=None,
                     reason="本帧血条缺失，保留上次追踪，等待重新定位")
                for i in range(len(self._tracks))]
        if len(rows) == 1 and self._tracks[0].repeated_shape:
            rows[0]["reason"] += f"。此前两次外形均匹配「{self._tracks[0].sight.name}」，本帧未确认"
        return dict(battle_id=self.battle_id, frame_seq=self._seq, capture_task_id=task_id,
                    rows=rows, fusion_ms=round((time.perf_counter()-started)*1000, 4))

    def accept(self, task_id, result):
        """A cancelled, superseded or replayed completion cannot consume a new ticket."""
        with self.lock:
            if not self._pending or self._pending[0] != task_id:
                return None
            _, captured, retry = self._pending
            self._pending = None
            if not result.get("ok") or result.get("status") == "stopped":
                if (result.get("error") or {}).get("code") in ("window_closed", "window_changed"):
                    self.reset()
                else:
                    self.pause()
                return None
            if result.get("status") == "between":
                self._clear()
                return None
            if result.get("status") in ("unchanged", "captured", "occluded", "settling"):
                return None
            if (result.get("game_profile") != "sts2" or not result.get("capture")
                    or _window(result["capture"]) != self._scope[0]):
                self.reset()
                return None
            digest = result.get("capture_hash") or result["capture"].get("pixel_sha256")
            if not digest:
                return None
            started = time.perf_counter()
            obs = result["observation"]
            if digest == self._digest:
                # A fresh recognition can recover an unread badge on identical pixels.
                # Keep only encounter identity, never reuse a review or add a hand event.
                if (retry and self._frame and captured - self._last_time <= self.MAX_GAP
                        and obs.get("scene") == "combat" and obs.get("turn") == self._turn):
                    return dict(battle_id=self.battle_id, frame_seq=self._seq, capture_task_id=task_id,
                                rows=[], fusion_ms=0)
                return None
            event = sts2_tracking.boundary(self._turn, obs)
            if event in ("exit", "uncertain"):
                self._clear()
                return None
            if event == "turn_gap" or (self._last_time is not None and captured - self._last_time > self.MAX_GAP):
                self._clear()
            current = sts2_tracking.sights(result)
            player = sts2_tracking.player_anchor(result)
            turn = obs.get("turn")
            if self._gap_turn is not None and (
                    not turn or turn < self._gap_turn or not player or len(self._tracks) != len(current)
                    or any(not sight.max_hp for sight in current)
                    or not sts2_tracking.compatible(self._player_anchor, player, strict=True)):
                self._clear()
            previous = [t.sight for t in self._tracks]
            if previous and sts2_tracking.possible_bar_gap(
                    self._turn, self._player_anchor, previous, current, result):
                return self._wait_for_bars(task_id, turn, started)
            links = sts2_tracking.associate(previous, current, resumed=self._paused)
            if self._gap_turn is not None and any(i is None for i, _ in links):
                self._clear()
                links = sts2_tracking.associate([], current)
            elif self._tracks and not any(i is not None for i, _ in links):
                if not self._paused and sts2_tracking.split_in_place(
                        self._turn, self._player_anchor, previous, current, result):
                    links = [(None, "原目标附近出现多条新血条和眩晕图标，重新追踪") for _ in current]
                else:
                    self._clear()  # Unexplained replacement, never revive the old party.
            self._player_anchor = player
            self._gap_turn = None
            self.battle_id = self.battle_id or "battle-" + uuid.uuid4().hex
            self._seq += 1
            self._review_id = None
            self._last_time, self._digest = captured, digest
            previous_turn, self._turn = self._turn, turn
            self._paused = False
            rows, tracks = [], []
            for index, (sight, (j, reason)) in enumerate(zip(current, links)):
                old = self._tracks[j] if j is not None else None
                track = Track(old.track_id if old else "track-" + uuid.uuid4().hex, sight)
                if (old and sight.matched and old.sight.matched
                        and previous_turn and turn and sight.max_hp and sight.max_hp == old.sight.max_hp
                        and sts2_tracking.compatible(old.sight, sight, strict=True)):
                    track.repeated_shape = True
                if old and old.source:
                    source = old.source
                    # Compare with the independent anchor too, never allow gradual drift.
                    if not sts2_tracking.compatible(source.sight, sight):
                        track.track_id = "track-" + uuid.uuid4().hex
                        reason = "与原确认身份冲突，请核对"
                    elif self._fresh(source) and sts2_tracking.compatible(source.sight, sight, strict=True):
                        track.source = source
                    else:
                        reason = "原确认位置、最大血量或有效时间已不可靠"
                elif old and not sight.name:
                    reason = "已关联同场目标，尚无玩家核对过的名称"
                    if old.repeated_shape and previous_turn and turn and sts2_tracking.compatible(
                            old.sight, sight, strict=True):
                        reason = f"此前两次外形均匹配「{old.sight.name}」，仅供核对"
                elif old:
                    reason = "已关联同场目标，名称来自本帧"
                row = dict(enemy_index=index, track_id=track.track_id, reason=reason, candidate=None)
                if track.source and not sight.name:
                    source = track.source
                    row.update(candidate=source.sight.name, source_task_id=source.task_id,
                               source_revision=source.revision, source_enemy_index=source.enemy_index,
                               verified_frame_seq=source.frame_seq, source_turn=source.turn)
                tracks.append(track)
                rows.append(row)
            self._tracks = tracks
            self._hand.observe(task_id, obs)
            self._frame = dict(battle_id=self.battle_id, frame_seq=self._seq, capture_task_id=task_id,
                               rows=rows, fusion_ms=round((time.perf_counter()-started)*1000, 4))
            return copy.deepcopy(self._frame)

    def hand_evidence(self, task=None, *, result=None):
        """Only local decisions on the live, unmodified window reading can use a pair."""
        with self.lock:
            if (not self._frame or self._pending or self._paused
                    or self.clock() - self._last_time > self.MAX_GAP):
                return None
            if task is not None:
                if not self.active(task) or task["battle_memory"].get("detached"):
                    return None
            elif (result or {}).get("battle_memory") != self._frame:
                return None
            return copy.deepcopy(self._hand.evidence())

    def invalidate_hand(self, task):
        with self.lock:
            frame = task.get("battle_memory")
            if frame and frame["battle_id"] == self.battle_id:
                self._hand = HandHistory()

    def _fresh(self, source):
        return (self.clock() - source.captured <= self.MAX_GAP and source.turn is not None
                and self._turn is not None and 0 <= self._turn - source.turn <= self.MAX_TURNS)

    def bind(self, task, result):
        """Only the current window result may give one review authority over this frame."""
        if (self._frame and self._review_id is None and task["source"]["kind"] == "window"
                and task["run_id"] == self._scope[1] and task["game"] == "sts2"
                and result.get("battle_memory") == self._frame
                and _window(result["capture"]) == self._scope[0]
                and task["original"]["turn"] == self._turn and task["original"]["scene"] == "combat"
                and sts2_tracking.sights(result) == [track.sight for track in self._tracks]
                and (result.get("capture_hash") or result["capture"].get("pixel_sha256")) == self._digest):
            task["battle_memory"] = copy.deepcopy(self._frame)

    def active(self, task):
        return bool(self._frame and task["task_id"] == self._review_id
                    and task.get("battle_memory", {}).get("capture_task_id") == self._frame["capture_task_id"])

    def review_for(self, result):
        """Revisiting this exact live frame should reopen the existing review."""
        with self.lock:
            if self._frame and result.get("battle_memory") == self._frame:
                return self._review_id
            return None

    def current_source(self, frame, row):
        with self.lock:
            if (not self._frame or frame["capture_task_id"] != self._frame["capture_task_id"]
                    or not row.get("candidate")):
                return False
            i = row["enemy_index"]
            source = self._tracks[i].source
            return bool(source and self._fresh(source) and self._frame["rows"][i] == row
                        and source.task_id == row["source_task_id"] and source.revision == row["source_revision"])

    def available(self, task, row):
        with self.lock:
            if not self.active(task) or not self.current_source(task["battle_memory"], row):
                return False
            i = row["enemy_index"]
            source = self._tracks[i].source
            payload = task["payload"]
            turn = payload.get("turn")
            return (payload["scene"] == "combat" and turn is not None
                    and 0 <= turn - source.turn <= self.MAX_TURNS
                    and payload["enemies"][i]["max_hp"] == source.sight.max_hp)

    def saved(self, task):
        """Called under the same lock as validation + atomic file replacement."""
        if "battle_memory" not in task:
            return
        if task["state"] != "confirmed":
            for track in self._tracks:
                if track.source and track.source.task_id == task["task_id"]:
                    track.source = None
            if task["revision"] == 0 and self._frame and task["battle_memory"] == self._frame:
                self._review_id = task["task_id"]
            return
        if not self.active(task) or self._pending:
            return
        payload = task["payload"]
        if payload["scene"] != "combat" or task["battle_memory"].get("detached"):
            self._clear()
            return
        self._turn = payload["turn"]
        for track, row, enemy in zip(self._tracks, self._frame["rows"], payload["enemies"]):
            name = enemy["name"]
            if name == row["candidate"] and name:
                # Accepting a hypothesis never creates independent evidence.
                continue
            if not name:
                if track.sight.name or enemy["max_hp"] != track.sight.max_hp:
                    track.source = None
                continue
            sight = track.sight.reviewed(enemy)
            if sight.bar:
                track.sight = sight
                track.repeated_shape = False
                track.source = Evidence(task["task_id"], task["revision"], row["enemy_index"],
                                        self._seq, self._turn, self._last_time, sight)
