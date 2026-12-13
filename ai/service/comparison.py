"""After-move comparison: is each item of the confirmed list in the after-move video?

The backend gives the confirmed list (``ComparisonJob``) and both videos. Both videos go through
the same recognizer as the first analysis. Each listed item is found again in the before-move
video (by its track ID from the first analysis, or by where its photo was taken), then paired
one-to-one with an item of the same kind in the after-move video by how alike they look
(the recognizer's appearance embedding, ``ai1_extra["group_embeddings"]``).

- paired → ``ok``
- paired, but damage is seen on its after-move photos that none of its before-move photos
  show → ``changed`` (``ai.service.damage``; only when a damage check is given)
- not paired → ``missing`` (it may simply not have been filmed, so the user is asked)

Without embeddings (a recognizer that gives none), items are paired by kind only.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict

from ai.measurement.refine import LABEL_KO, canonical_label
from ai.service import damage as damage_check
from ai.service import photos

log = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"
# Two looks of the same item at or above this cosine similarity are taken as the same item.
# Chosen on held-out before/after scenarios of the recognizer's re-identification model.
SAME_ITEM = 0.62
# Kinds that are the same thing under two names (the recognizer may name either).
SAME_KIND = {"television": "screen", "monitor": "screen", "tv_monitor": "screen",
             "mattress": "bed"}
MAX_REASON = 200
USER_ITEM_REASON = "직접 추가한 물품은 AI가 영상에서 찾지 않아요. 이사 후에 직접 확인해 주세요"


def josa(word: str, pair: str) -> str:
    """``word`` + 을/를 or 은/는, chosen by whether its last syllable has a final consonant."""
    last = word.strip()[-1:] if word.strip() else ""
    has_final = "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 != 0
    first, second = pair.split("/")
    return word + (first if has_final else second)


def kind(label: str | None) -> str | None:
    if not label:
        return None
    label = canonical_label(label)
    return SAME_KIND.get(label, label)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Seen:
    """One recognized video: its items (tracks) by kind, with views and embeddings."""

    def __init__(self, recognition, fps: float | None):
        clip = recognition.video
        self.size = tuple(clip.annotation_size_px)
        self.fps = fps
        self.views = photos.views_by_track(clip.views)
        self.kinds = {}
        for view in clip.views:
            self.kinds.setdefault(view.track_id, kind(view.label))
        extra = getattr(recognition, "ai1_extra", None) or {}
        self.embeddings = {t: _unit(v) for t, v in (extra.get("group_embeddings") or {}).items()}

    def tracks(self, of_kind: str) -> list[str]:
        return sorted(t for t, k in self.kinds.items() if k == of_kind)

    def locate(self, item: dict) -> str | None:
        """The track of a listed item: its first-analysis ID, or where its photo was taken."""
        want = kind(item.get("label"))
        track = item.get("track_id")
        if track in self.kinds and (want is None or self.kinds[track] == want):
            return track
        best, best_iou = None, 0.3
        for shot in item.get("snapshots") or []:
            frame, box = shot.get("frame_index"), shot.get("bbox")
            if frame is None or not box:
                continue
            for t, frames in self.views.items():
                view = frames.get(frame)
                if view is None or (want and self.kinds.get(t) != want):
                    continue
                vb = photos._box(view)
                # The photo box has room around the item, so compare against that crop.
                if vb is not None and (v := _iou(photos.crop_box(vb, self.size), box)) > best_iou:
                    best, best_iou = t, v
        return best

    def photos(self, track: str | None) -> list[dict]:
        if track is None or not self.fps:
            return []
        return photos.snapshots(self.views.get(track, {}), self.size, self.fps)


def _unit(vector) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _cos(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


def pair(before: Seen, after: Seen, wanted: list[tuple[str, str | None]],
         threshold: float = SAME_ITEM) -> dict[str, tuple[str | None, float | None]]:
    """``wanted``: (slot, before track) of one kind. Greedy one-to-one pairing by similarity.

    Returns slot → (after track or None, similarity or None)."""
    out: dict[str, tuple[str | None, float | None]] = {}
    by_kind = defaultdict(list)
    for slot, track, k in wanted:
        by_kind[k].append((slot, track))
    for k, slots in by_kind.items():
        candidates = after.tracks(k) if k else []
        scored = []
        for slot, track in slots:
            for cand in candidates:
                zb, za = before.embeddings.get(track), after.embeddings.get(cand)
                sim = _cos(zb, za) if zb is not None and za is not None else None
                scored.append((sim if sim is not None else -1.0, slot, cand, sim))
        scored.sort(key=lambda t: t[0], reverse=True)
        used_slot, used_cand = set(), set()
        for _, slot, cand, sim in scored:
            if slot in used_slot or cand in used_cand:
                continue
            # Without embeddings the kind alone pairs items; with them, only alike ones.
            if sim is not None and sim < threshold:
                continue
            used_slot.add(slot)
            used_cand.add(cand)
            out[slot] = (cand, sim)
        best = {}
        for score, slot, _, sim in scored:
            if slot not in used_slot and sim is not None:
                best[slot] = max(best.get(slot, -1.0), score)
        for slot, _ in slots:
            if slot not in out:
                out[slot] = (None, best.get(slot))
    return out


def damage_reasons(new: damage_check.NewDamage) -> list[str]:
    kinds = "·".join(damage_check.KIND_KO.get(k, k) for k in new.kinds)
    return [f"이사 후 사진에서 {josa(kinds, '이/가')} 보여요 (확신도 {new.confidence:.2f})",
            "이사 전 사진에서는 보이지 않았어요",
            "AI가 잘못 볼 수도 있어요. 사진을 비교해서 직접 확인해 주세요"]


def compare(job: dict, before_rec, after_rec, *, before_fps: float | None,
            after_fps: float | None, threshold: float = SAME_ITEM, damage=None) -> dict:
    """The ``ComparisonResult`` body for ``job`` (``ComparisonJob`` as a dict).

    ``damage``: an optional :class:`ai.service.damage.Checker` for the items found again."""
    before, after = Seen(before_rec, before_fps), Seen(after_rec, after_fps)
    wanted, slots_of = [], {}
    for item in job["items"]:
        k = kind(item.get("label"))
        track = before.locate(item) if k else None
        slots = [f"{item['item_id']}#{n}" for n in range(max(1, int(item.get("quantity") or 1)))]
        slots_of[item["item_id"]] = (k, track, slots)
        if k:
            wanted += [(slot, track, k) for slot in slots]
    paired = pair(before, after, wanted, threshold)
    warnings = [] if before.embeddings and after.embeddings else ["paired_by_kind_only"]
    new_damage = {}
    if damage is not None:
        checks = []
        for item_id, (k, track, slots) in slots_of.items():
            if k and track is not None and all(paired[s][0] is not None for s in slots):
                checks += [(f"{item_id}#{n}", track, paired[s][0]) for n, s in enumerate(slots)]
        try:
            damaged = damage(before, after, checks) if checks else {}
        except Exception:
            log.exception("damage check failed for %s", job["comparison_id"])
            warnings.append("damage_not_checked")
        else:
            after_track = {key: a for key, _, a in checks}
            for key, new in damaged.items():
                new_damage.setdefault(key.rsplit("#", 1)[0], (new, after_track[key]))
    items = []
    for item in job["items"]:
        k, track, slots = slots_of[item["item_id"]]
        name = item.get("label_ko") or LABEL_KO.get(k or "", "물품")
        before_photos = [{key: v for key, v in shot.items() if key != "image_url"}
                         for shot in item.get("snapshots") or []][:photos.MAX_PHOTOS]
        if not before_photos:
            before_photos = before.photos(track)
        if not k:
            items.append({
                "item_id": item["item_id"], "result": "missing",
                "reasons": [USER_ITEM_REASON],
                "before_snapshots": before_photos[:photos.MAX_PHOTOS], "after_snapshots": [],
            })
            continue
        found = [paired[s] for s in slots if paired[s][0] is not None]
        if len(found) == len(slots):
            sims = [s for _, s in found if s is not None]
            reason = f"이사 후 영상에서 같은 {josa(name, '을/를')} 찾았어요"
            if sims:
                reason += f" (닮은 정도 {min(sims):.2f})"
            new, shown = new_damage.get(item["item_id"], (None, found[0][0]))
            reasons = [reason] + (damage_reasons(new) if new else [])
            items.append({
                "item_id": item["item_id"], "result": "changed" if new else "ok",
                "reasons": [r[:MAX_REASON] for r in reasons],
                "before_snapshots": before_photos[:photos.MAX_PHOTOS],
                "after_snapshots": after.photos(shown)[:photos.MAX_PHOTOS],
            })
            continue
        reasons = []
        if len(slots) > 1:
            reasons.append(f"{len(slots)}개 중 {len(found)}개만 이사 후 영상에서 찾았어요")
        near = [s for c, s in (paired[s] for s in slots) if c is None and s is not None]
        if after.tracks(k) and near:
            reasons.append(f"비슷한 {josa(name, '은/는')} 있었지만 같은 물건인지 확실하지 않아요 "
                           f"(닮은 정도 {max(near):.2f})")
        elif not after.tracks(k):
            reasons.append(f"이사 후 영상에서 {josa(name, '을/를')} 찾지 못했어요")
        else:
            reasons.append("이사 후 영상에서 같은 물건을 찾지 못했어요")
        reasons.append("영상에 안 찍혔을 수도 있어요. 직접 확인해 주세요")
        items.append({
            "item_id": item["item_id"], "result": "missing",
            "reasons": [r[:MAX_REASON] for r in reasons][:5],
            "before_snapshots": before_photos[:photos.MAX_PHOTOS],
            "after_snapshots": (after.photos(found[0][0]) if found else [])[:photos.MAX_PHOTOS],
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "comparison_id": job["comparison_id"],
        "status": "completed",
        "progress": 1.0,
        "video": {"video_id": job["after_video_id"]},
        "items": items,
        "warnings": warnings,
        "error": None,
    }


def failed(job: dict, code: str, message: str, retryable: bool = True) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "comparison_id": job["comparison_id"],
        "status": "failed", "progress": 1.0, "video": {"video_id": job["after_video_id"]},
        "items": [], "warnings": [],
        "error": {"code": code, "message": message, "retryable": retryable},
    }
