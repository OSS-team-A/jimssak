"""라벨 누락 보정용 '사진별 빠짐없이 확인된 품목' 표(fed_valid.json) 만들기.

규칙 (LVIS v1 연합 주석: neg_category_ids / not_exhaustive_category_ids, Gupta et al. CVPR 2019)
- COCO 원본 주석으로 바꾼 공통 품목(소파·침대·테이블·의자·TV·냉장고·전자레인지·오븐·캐리어·자전거
등):
  COCO는 80개 품목을 사진마다 빠짐없이 라벨링 → 항상 확인됨.
- LVIS 전용 품목(수납장·거울·스탠드·상자 등): 그 품목에 속한 LVIS 카테고리 중 하나라도
  '없음 확인(neg)' 또는 '있음이면서 빠짐없음(라벨 있음 & not_exhaustive 아님)'이고, '라벨이
  빠졌다고 표시된
  (라벨 있음 & not_exhaustive)' 카테고리가 없으면 확인됨.
  (모든 하위 카테고리를 요구하면 수납장·스탠드·상자·스툴은 확인 비율이 0%가 된다 — LVIS val 실측:
  cabinet 6.2%·cupboard 1.1%·file_cabinet 1.1%, 셋 다 확인된 사진 0%. 주 카테고리만 확인되고 다른
  하위
  카테고리 물건이 라벨 없이 있는 경우는 잡음으로 남는다.)
- 테스트 평가 메타(lvis_prep.py)의 neg는 '모든 하위 카테고리 neg'로 더 엄격하다(평가 규칙은 바꾸지
않음).
- 표에 없는 사진(Open Images 등)은 따로 넣는다(build 시 extra로 전달).
테스트 평가의 연합 메타(lvis_prep.py test_federated_meta.json)와 같은 기준이다.
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from ..common import log, write_json
from ..taxonomy import Taxonomy
from .lvis_prep import _lvis_to_code


def _names(data_yaml: Path) -> list[str]:
    n = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))["names"]
    return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)


def _load_json_zip(p: Path) -> dict:
    z = zipfile.ZipFile(p)
    name = [n for n in z.namelist() if n.endswith(".json")][0]
    log(f"  LVIS json 읽는 중: {p.name}")
    return json.loads(z.read(name))


def lvis_valid_table(
    *, lvis_json_zips: list[Path], lvis_ds: Path, tax: Taxonomy, stems: set[str] | None = None
) -> tuple[dict[str, list[int]], dict]:
    """lvis_ds(=lvis_seg)의 학습 사진 이름(12자리 COCO id) → 확인된 품목 번호 목록."""
    names = _names(lvis_ds / "data.yaml")
    st = json.loads((lvis_ds / "dataset_stats.json").read_text(encoding="utf-8"))
    common = set((st.get("coco_annotations_used") or {}).get("common_classes") or [])
    if stems is None:
        stems = {p.stem for p in (lvis_ds / "images" / "train").glob("*")}
    want = {int(s): s for s in stems if s.isdigit()}
    found: dict[str, list[int]] = {}
    members: dict[str, set] = {}
    for jz in lvis_json_zips:
        d = _load_json_zip(jz)
        cat2code = _lvis_to_code(tax, d["categories"])
        if not members:
            for k, c in cat2code.items():
                members.setdefault(c, set()).add(k)
        pos = defaultdict(set)
        for a in d["annotations"]:
            if a["image_id"] in want and a["category_id"] in cat2code:
                pos[a["image_id"]].add(a["category_id"])
        for im in d["images"]:
            iid = im["id"]
            if iid not in want or want[iid] in found:
                continue
            neg = set(im.get("neg_category_ids", []))
            nex = set(im.get("not_exhaustive_category_ids", []))
            ok = []
            for k, c in enumerate(names):
                if c in common:
                    ok.append(k)
                    continue
                mem = members.get(c, set())
                verified = [(m in neg) or (m in pos[iid] and m not in nex) for m in mem]
                incomplete = any(m in pos[iid] and m in nex for m in mem)
                if mem and any(verified) and not incomplete:
                    ok.append(k)
            found[want[iid]] = ok
        del d
    cnt = Counter(k for v in found.values() for k in v)
    n = max(1, len(found))
    stats = {
        "names": names,
        "common_classes_coco_exhaustive": sorted(common),
        "train_images": len(stems),
        "train_images_with_lvis_entry": len(found),
        "train_images_missing": len(stems) - len(found),
        "verified_image_fraction_by_class": {c: round(cnt[k] / n, 4) for k, c in enumerate(names)},
        "rule": (
            "공통 품목=COCO 빠짐없음 → 확인됨 / LVIS 전용 품목=하위 카테고리 중 하나 이상이 "
            "neg 또는 (라벨 있음 & not_exhaustive 아님)이고, (라벨 있음 & not_exhaustive)인 "
            "하위 카테고리가 없을 때 확인됨"
        ),
    }
    return found, stats


def write_fed_table(
    out_json: Path, names: list[str], valid: dict[str, list[int]], stats: dict
) -> dict:
    write_json(out_json, {"names": list(names), "valid": valid})
    write_json(out_json.with_name("fed_valid_stats.json"), stats)
    vf = stats.get("verified_image_fraction_by_class") or {}
    low = sorted(vf.items(), key=lambda kv: kv[1])[:6]
    log(f"  라벨 누락 보정 표: 사진 {len(valid)}장 | 확인 비율 낮은 품목 {low}")
    return stats
