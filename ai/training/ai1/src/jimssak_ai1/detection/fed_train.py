"""라벨 누락 보정 학습 (연합 주석용 분류 손실 무시) — Ultralytics YOLO-seg 학습기 확장.

문제
- LVIS는 사진마다 '확인한 품목'만 라벨이 있다(연합 주석, Gupta et al. CVPR 2019). 수납장이 찍혀
있어도
  그 사진에서 수납장을 확인하지 않았다면 라벨이 없고, 기본 학습은 그 자리를 '수납장 아님'으로
  벌준다.
- Open Images 윤곽도 사진의 모든 물체·모든 품목에 달려 있지 않다.

방법 (연합 손실의 단순형: 확인되지 않은 품목의 음성 분류 손실을 0으로)
- 학습 사진마다 '빠짐없이 확인된 품목' 목록(fed_valid.json)을 만든다.
  * COCO 원본 주석으로 바꾼 공통 품목: COCO가 80개 품목을 빠짐없이 라벨링 → 확인됨
  * LVIS 전용 품목: 그 품목의 LVIS 카테고리가 모두 '없음 확인(neg)' 또는 '있음+빠짐없음(pos,
  not_exhaustive 아님)'일 때만 확인됨
  * Open Images 사진: 확인된 품목 없음(라벨이 달린 물체의 양성 신호만 학습)
- 분류 BCE 손실에 가중치 w = max(확인됨 + (1-확인됨)×u, 정답 점수>0)를 곱한다(u = data.yaml의
  fed_unverified_weight, 기본 0 = 완전히 무시). 정답 물체의 양성 신호와 박스·마스크
  손실은 그대로이고, 확인되지 않은 품목의 '없다' 신호만 뺀다. 정규화(target_scores_sum)는 그대로.
- 모자이크(사진 4장을 한 장으로)에서는 픽셀마다 어느 사진에서 왔는지를 semantic_mask
경로(Ultralytics가
  모자이크·회전·크기 변경·뒤집기에 같이 옮겨 줌)로 추적해, 앵커 위치의 원래 사진 기준으로 확인
  여부를 고른다.
  사진 번호는 0~254 코드(index % 255)로 넣고, 한 장 안에서 코드가 겹치면 두 사진의 확인 목록을
  AND로 합친다(보수적).
  255(빈 회색 영역)는 물체가 없으므로 모든 품목 확인됨으로 본다.

제약
- mixup·cutmix·copy_paste·multi_scale은 픽셀 출처 추적을 깨므로 0이어야 한다(Ultralytics 기본값 0).
아니면 오류.
- 저장되는 가중치는 일반 SegmentationModel이다(손실 함수는 체크포인트에서 제거됨) → 추론 코드 변경
없음.
- 검증(val) 데이터와 검증 손실은 기존 방식 그대로다.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.data.augment import BaseMixTransform, Compose, Mosaic
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import unwrap_model

FILL = 255  # 모자이크·회전 빈 영역 코드
STEM_RE = re.compile(r"^(oi_[0-9a-f]+|\d{12})")


def base_stem(stem: str) -> str:
    """가림 사본·반복 사본(_occ, _rfs1 …)의 원본 사진 이름."""
    m = STEM_RE.match(stem)
    return m.group(1) if m else stem


def load_fed_table(path: Path, names: list[str]) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("names") != list(names):
        raise ValueError(
            f"fed_valid.json의 품목 목록이 data.yaml과 다릅니다: {d.get('names')} vs {list(names)}"
        )
    return d


# ---------------------------------------------------------------- 데이터 ----


class _FedMosaic(Mosaic):
    """모자이크 후에도 각 사진 조각의 확인 목록(fed_codes)을 유지한다."""

    def _cat_labels(self, mosaic_labels):
        out = super()._cat_labels(mosaic_labels)
        codes: dict = {}
        for lab in mosaic_labels:
            for k, v in (lab.get("fed_codes") or {}).items():
                codes[k] = (codes[k] & v) if k in codes else v.copy()
        out["fed_codes"] = codes
        return out


def _patch_mosaics(t) -> int:
    n = 0
    if isinstance(t, Mosaic) and not isinstance(t, _FedMosaic):
        t.__class__ = _FedMosaic
        n += 1
    if isinstance(t, Compose):
        for s in t.transforms:
            n += _patch_mosaics(s)
    if isinstance(t, BaseMixTransform) and getattr(t, "pre_transform", None) is not None:
        n += _patch_mosaics(t.pre_transform)
    return n


class FedYOLODataset(YOLODataset):
    """학습용: 사진별 확인 품목 벡터와 픽셀 출처 코드(semantic_mask)를 붙인다."""

    def _fed_setup(self, table: dict, hyp):
        nc = len(table["names"])
        valid = table["valid"]
        self.fed_vecs = []
        self.fed_missing = 0
        for f in self.im_files:
            k = base_stem(Path(f).stem)
            if k in valid:
                v = np.zeros(nc, bool)
                v[list(valid[k])] = True
            else:  # 표에 없는 사진: 기존 학습과 같게(모든 품목 확인됨)
                v = np.ones(nc, bool)
                self.fed_missing += 1
            self.fed_vecs.append(v)
        self.fed_nc = nc
        self.transforms = self.build_transforms(hyp)

    def build_transforms(self, hyp):
        if getattr(self, "fed_vecs", None) is not None and self.augment:
            bad = {k: getattr(hyp, k, 0.0) for k in ("mixup", "cutmix", "copy_paste")}
            if any(float(v or 0) > 0 for v in bad.values()):
                raise ValueError(
                    f"라벨 누락 보정 학습은 {bad}가 0이어야 합니다(픽셀 출처 추적 불가)"
                )
        t = super().build_transforms(hyp)
        if getattr(self, "fed_vecs", None) is not None:
            _patch_mosaics(t)
        return t

    def get_image_and_label(self, index: int, full: bool = False):
        label = super().get_image_and_label(index, full=full)
        if getattr(self, "fed_vecs", None) is not None:
            code = index % FILL
            label["semantic_mask"] = np.full(label["img"].shape[:2], code, np.uint8)
            label["fed_codes"] = {code: self.fed_vecs[index]}
        return label

    def __getitem__(self, index: int):
        out = self.transforms(self.get_image_and_label(index))
        if getattr(self, "fed_vecs", None) is not None:
            sm = out.pop("semantic_mask", None)
            if sm is None:
                raise RuntimeError("픽셀 출처 코드가 변환 중에 사라졌습니다(Ultralytics 버전 확인)")
            if isinstance(sm, torch.Tensor):
                sm = sm.numpy()
            out["fed_map"] = torch.from_numpy(np.ascontiguousarray(sm).astype(np.uint8))
            out["fed_codes"] = out.get("fed_codes") or {}
        return out


# ---------------------------------------------------------------- 손실 ----


class _MaskedBCE:
    def __init__(self, unverified_weight: float = 0.0):
        self.weight = None  # (B, A, nc) bool 또는 None
        self.u = float(
            unverified_weight
        )  # 확인 안 된 품목 음성의 가중치(0=완전히 무시, 1=기존 학습)
        self.ignored = 0.0
        self.total = 0.0

    def __call__(self, pred, target):
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        if self.weight is not None:
            v = self.weight.to(loss.dtype)
            w = torch.maximum(v + (1.0 - v) * self.u, (target > 0).to(loss.dtype))
            self.ignored += float((w < 1).sum())
            self.total += float(w.numel())
            loss = loss * w
        return loss


def anchor_validity(fed_map: torch.Tensor, lut: torch.Tensor, feats, strides) -> torch.Tensor:
    """fed_map (B,H,W) uint8 코드, lut (B,256,nc) bool → 앵커별 확인 품목 (B,A,nc) bool."""
    anchor_points, stride_tensor = make_anchors(feats, strides, 0.5)
    xy = anchor_points * stride_tensor  # 픽셀 좌표 (A,2) x,y
    H, W = fed_map.shape[1:]
    xi = xy[:, 0].long().clamp(0, W - 1)
    yi = xy[:, 1].long().clamp(0, H - 1)
    codes = fed_map[:, yi, xi].long()  # (B,A)
    nc = lut.shape[-1]
    return torch.gather(lut, 1, codes.unsqueeze(-1).expand(-1, -1, nc))


class FedSegLoss(v8SegmentationLoss):
    def __init__(self, model, unverified_weight: float = 0.0, **kw):
        super().__init__(model, **kw)
        self.bce = _MaskedBCE(unverified_weight)

    def loss(self, preds, batch):
        lut = batch.get("fed_lut") if isinstance(batch, dict) else None
        if lut is None:
            self.bce.weight = None
            return super().loss(preds, batch)
        try:
            self.bce.weight = anchor_validity(batch["fed_map"], lut, preds["feats"], self.stride)
            return super().loss(preds, batch)
        finally:
            self.bce.weight = None


# ---------------------------------------------------------------- 학습기 ----


def _write_stats(trainer):
    if RANK not in {-1, 0}:
        return
    crit = getattr(unwrap_model(trainer.model), "criterion", None)
    if not isinstance(crit, FedSegLoss):
        return
    b = crit.bce
    ds = getattr(getattr(trainer, "train_loader", None), "dataset", None)
    rec = {
        "epoch": int(trainer.epoch) + 1,
        "ignored_negative_fraction": round(b.ignored / b.total, 5) if b.total else None,
        "unverified_weight": b.u,
        "train_images_not_in_table": getattr(ds, "fed_missing", None),
        "note": (
            "분류 손실 항목 중 '확인 안 된 품목의 음성'이라 가중치를 1 미만(u)으로 둔 "
            "비율(이번 학습 누적, 이 프로세스 기준)"
        ),
    }
    p = Path(trainer.save_dir) / "fed_loss_stats.json"
    hist = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
    hist.append(rec)
    p.write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")


class FedSegTrainer(SegmentationTrainer):
    """data.yaml에 fed_valid: <json 경로(데이터 폴더 기준)>가 있으면 라벨 누락 보정으로 학습한다."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # 다중 GPU(DDP) 자식 프로세스는 부모의 콜백 목록을 그대로 받으므로 중복 등록하지 않는다
        if _write_stats not in self.callbacks.get("on_train_epoch_end", []):
            self.add_callback("on_train_epoch_end", _write_stats)

    def _fed_table(self):
        rel = self.data.get("fed_valid")
        if not rel:
            return None
        p = Path(rel)
        if not p.is_absolute():
            p = Path(self.data["path"]) / p
        names = self.data["names"]
        names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
        return load_fed_table(p, names)

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            table = self._fed_table()
            if table is not None:
                if float(getattr(self.args, "multi_scale", 0) or 0) > 0:
                    raise ValueError("라벨 누락 보정 학습은 multi_scale=0이어야 합니다")
                if not isinstance(ds, YOLODataset):
                    raise TypeError(f"예상하지 못한 데이터셋 형식: {type(ds)}")
                from copy import copy

                ds.__class__ = FedYOLODataset
                ds._fed_setup(table, copy(self.args))  # BaseDataset와 같이 hyp 사본으로 변환 재구성
        return ds

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if "fed_map" in batch:
            fm = batch.pop("fed_map")
            codes = batch.pop("fed_codes")
            fm = torch.stack(list(fm)) if not isinstance(fm, torch.Tensor) else fm
            nc = self.data["nc"]
            lut = torch.ones(len(codes), 256, nc, dtype=torch.bool)
            for b, d in enumerate(codes):
                for k, v in d.items():
                    lut[b, int(k)] = torch.as_tensor(v, dtype=torch.bool)
            batch["fed_map"] = fm.to(self.device, non_blocking=True)
            batch["fed_lut"] = lut.to(self.device, non_blocking=True)
            m = unwrap_model(self.model)
            if not isinstance(getattr(m, "criterion", None), FedSegLoss):
                m.criterion = FedSegLoss(
                    m, float(self.data.get("fed_unverified_weight", 0.0) or 0.0)
                )
        return batch
