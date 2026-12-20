"""STS2 side of battle memory. Read only the completed single-frame result."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class EnemySight:
    name: str | None
    max_hp: int | None
    # Left edge, baseline and width, relative to the submitted image.
    bar: tuple[float, float, float] | None
    conflict: bool = False
    shape: str | None = None
    matched: bool = False

    def reviewed(self, enemy):
        return replace(self, name=enemy.get("name"), max_hp=enemy.get("max_hp"),
                       conflict=False, shape=None, matched=False)


def enemy_rows(result):
    gallery = result.get("monster_gallery") or {}
    icons = result.get("icon_gallery") or {}
    return gallery.get("rows") or [r for r in icons.get("rows") or [] if r.get("owner") == "enemy"]


def _bars(result, count):
    gallery = result.get("monster_gallery") or {}
    icons = result.get("icon_gallery") or {}
    if gallery.get("alignment") == "ambiguous" or icons.get("enemy_alignment") == "ambiguous":
        return {}
    rows = enemy_rows(result)
    if len(rows) != count or sorted(r.get("index", -1) for r in rows) != list(range(count)):
        return {}
    width, height = result["image"]["submitted_size"]
    if width <= 0 or height <= 0:
        return {}
    bars = {}
    for row in rows:
        left, y = row["anchor"]
        start, end = row["span"]
        if not (0 <= left < width and 0 < y < height and 0 <= start < end <= width):
            return {}
        bars[row["index"]] = ((left / width, y / height, (end - start) / width), row)
    return bars


def sights(result):
    """Row indices link the *current* frame only. A missing bar never becomes slot 0."""
    enemies = result["observation"].get("enemies") or []
    try:
        bars = _bars(result, len(enemies))
    except (KeyError, ValueError, TypeError, AttributeError, IndexError):
        bars = {}  # Older/incomplete geometry: single-frame review remains available.
    found = []
    for i, enemy in enumerate(enemies):
        bar, row = bars.get(i, (None, {}))
        name = enemy.get("name")
        shape = (row.get("candidate") or row.get("post_candidate") or {}).get("name")
        conflict = bool(row.get("conflict") or (shape and name and shape != name))
        hit = row.get("candidate") or {}
        matched = bool(name and hit.get("name") == name and row.get("applied") and not conflict
                       and not hit.get("identity_only") and not row.get("runner_up_inliers"))
        found.append(EnemySight(name, enemy.get("max_hp"), bar, conflict, shape, matched))
    return found


def boundary(previous_turn, observation):
    scene = observation.get("scene")
    if scene in ("map", "reward", "menu"):
        return "exit"
    if scene != "combat" or not observation.get("enemies"):
        return "uncertain"
    turn = observation.get("turn")
    if previous_turn is not None and turn is not None and not 0 <= turn - previous_turn <= 1:
        return "turn_gap"
    return "combat"


def player_anchor(result):
    """Only a continuity check. Do not store the player's changing HP, block or energy."""
    player = result["observation"].get("player") or {}
    actors = (result.get("icon_gallery") or {}).get("rows") or []
    rows = [r for r in actors if r.get("owner") == "player"]
    size = (result.get("image") or {}).get("submitted_size")
    if (len(rows) != 1 or not size or len(size) != 2 or not all(size) or not player.get("max_hp")
            or len(rows[0].get("anchor") or []) != 2 or len(rows[0].get("span") or []) != 2):
        return None
    left, y = rows[0]["anchor"]
    start, end = rows[0]["span"]
    if (all(isinstance(v, (int, float)) for v in (*size, left, y, start, end))
            and 0 <= left < size[0] and 0 < y < size[1] and 0 <= start < end <= size[0]):
        return EnemySight(None, player["max_hp"], (left/size[0], y/size[1], (end-start)/size[0]))
    return None


def possible_bar_gap(previous_turn, previous_player, previous, current, result):
    """Only a reason to wait. Never infer an enemy position from an incomplete set."""
    turn = result["observation"].get("turn")
    player = player_anchor(result)
    if (not previous_turn or not turn or turn <= 1 or not 0 <= turn-previous_turn <= 1
            or not previous_player or not player or not compatible(previous_player, player, strict=True)
            or len(previous) != len(current) or any(s.bar for s in current)
            or len(enemy_rows(result)) >= len(current)):
        return False
    # A change in roster is a veto even if the scene and turn look plausible.
    return all(a.bar and not a.conflict and a.max_hp and a.max_hp == b.max_hp
               and not (a.name and b.name and a.name != b.name) for a, b in zip(previous, current))


def split_in_place(previous_turn, previous_player, previous, current, result):
    """A group appeared over one former bar. Never assign the old identity to a new member."""
    obs = result["observation"]
    turn = obs.get("turn")
    player = player_anchor(result)
    rows = (result.get("monster_gallery") or {}).get("rows") or []
    if (not previous_turn or not turn or turn <= 1 or not 0 <= turn-previous_turn <= 1
            or len(previous) != 1 or len(current) < 2 or len(rows) != len(current)
            or not previous_player or not player or not compatible(previous_player, player, strict=True)
            or obs.get("tooltips") or not previous[0].bar or previous[0].conflict):
        return False
    x, y, width = previous[0].bar
    end = 0
    for i, (sight, row, enemy) in enumerate(zip(current, rows, obs["enemies"])):
        if (not sight.bar or sight.conflict or row.get("index") != i or not row.get("applied")
                or row.get("intent_locator") or row.get("post_candidate") or not row.get("intent_source_box")
                or row.get("intent_hint") != "stun" or enemy.get("intent") != "眩晕"
                or enemy.get("intent_damage") is not None or enemy.get("intent_hits") is not None):
            return False
        left, baseline, span = sight.bar
        if left < end or abs(baseline-y) > .065:
            return False
        end = left+span
    return current[0].bar[0] < x+width/2 < end


def near(a, b, *, strict=False):
    """Reject jumps and large changes in bar length; use no live HP or status."""
    if not a.bar or not b.bar:
        return False
    x, y, w = a.bar
    u, v, z = b.bar
    dx, dy, dw = (.012, .015, .10) if strict else (.028, .035, .15)
    return abs(x-u) <= dx and abs(y-v) <= dy and abs(w-z) <= max(w, z) * dw


def compatible(a, b, *, strict=False):
    if not near(a, b, strict=strict) or b.conflict or a.conflict:
        return False
    if a.name and (b.name or b.shape) and a.name != (b.name or b.shape):
        return False
    if b.name and a.shape and a.shape != b.name:
        return False
    if a.max_hp is not None and b.max_hp is not None:
        return a.max_hp == b.max_hp
    return bool(a.name and b.name and a.name == b.name)


def associate(previous, current, *, resumed=False):
    """Mutual unique edges only. A tie on either side leaves *both* unassigned."""
    edges = [[j for j, old in enumerate(previous) if compatible(old, new, strict=resumed)]
             for new in current]
    # A newly occupied position beside a missing name may indicate a replacement,
    # even if the total enemy count has not changed.
    unexpected = any(not matches for matches in edges)
    links = []
    for new, matches in zip(current, edges):
        old_index = None
        if not new.bar:
            reason = "血条定位不完整或与本帧敌人数不符"
        elif new.conflict:
            reason = "本帧外形与名称冲突，请核对"
        elif not previous:
            reason = "本场首次观察"
        elif not matches:
            if any(near(old, new) for old in previous):
                reason = "名称、外形或最大血量不符或缺失，请核对"
            else:
                reason = "血条位置或宽度变化，可能是新敌人"
        elif len(matches) != 1 or sum(matches[0] in others for others in edges) != 1:
            reason = "多个位置相近，无法唯一关联"
        elif not new.name and len(current) > len(previous):
            reason = "敌人增加，暂不沿用缺名目标"
        elif not new.name and unexpected:
            reason = "其他目标无法关联，暂不沿用缺名目标"
        elif not new.name and len(current) < len(previous) and sum(
                old.max_hp == new.max_hp for old in previous) != 1:
            reason = "减员后有相同最大血量的目标，无法区分"
        else:
            old_index = matches[0]
            reason = "血条位置和宽度吻合，最大血量一致" if not new.name else "本帧名称可见"
        links.append((old_index, reason))
    return links
