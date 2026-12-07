"""基于多模态大语言模型（LLM）的健康体检与模型反查问题自动解决引擎。

职责：
    将离线健康体检（`core.dataset_health.HealthIssue`）或 YOLO 模型反查
    （`core.label_auditor.ImageAuditReport`）检出的脏标注/漏标/错类/偏移/重复框/待确认问题
    按图片分组，裁剪局部高清上下文图（整图问题则渲染带编号总览图）送交多模态 LLM 裁决，
    自动完成删误标、改错类、精修边界、去重、补漏标与清理已解决的问题标记。

运行环境与协作边界：
    纯 Python 核心模块，不依赖 PyQt6；复用 `core.mllm_reviewer` 的客户端、配置与
    `MllmReviewResponse` 结构化输出协议，兼容 Gemini 与 OpenAI 兼容端点。
    批量落盘模式（`save_to_disk=True`）在改写 `.json` 前自动将原文件备份至
    `<workspace>/data/backups/llm_autofix_<时间戳>/` 并生成 `manifest.json`；
    单图内存模式（`save_to_disk=False`）仅返回更新后的 `ImageAnnotationDoc`，由工作台主线程
    压入撤销栈以支持 `Ctrl+Z` 一步撤回。支持注入 `client_override` 实现零网络单元测试。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import shutil
from threading import Event
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

from yolo_studio.core.annotation_io import (
    ImageAnnotationDoc,
    RectAnnotation,
    load_image_annotation,
    save_image_annotation,
)
from yolo_studio.core.dataset_health import HealthIssue, HealthIssueKind
from yolo_studio.core.label_auditor import AuditIssue, AuditIssueKind, ImageAuditReport
from yolo_studio.core.mllm_reviewer import (
    BoxDecision,
    BoxRefineMode,
    CandidateBox,
    MllmClient,
    MllmReviewConfig,
    _box_2d_to_pixel_xyxy,
    _box_iou,
    _build_prompts,
    _close_client_safely,
    _draw_dashed_rect,
    _encode_jpeg_bytes,
    _normalize_class_name,
    _overview_scale,
    _read_image_unicode_safe,
    _render_overview_and_crops,
    build_mllm_client,
    map_crop_box_2d_to_image_xyxy,
)

# 允许落盘的最小有效矩形边长（px），避免 LLM 返回退化零面积框
_MIN_VALID_BOX_PX = 2.0


@dataclass
class ImageAutoFixOutcome:
    """单张图片的 LLM 自动修复执行结果。

    字段说明：
        - `updated_doc`：修复完成后的内存文档副本；出错或无有效文档时为 `None`。
        - `changed`：相对输入文档是否发生了实际改动（框增删改或 flags 清理）。
        - `fixed_count`：LLM 确认并产生实际修复动作的问题数。
        - `kept_count`：LLM 核验后认为原标注无误或驳回模型误报的问题数。
        - `skipped_count`：无法自动修复而被跳过的问题数（如 `CORRUPT_JSON`）。
    """

    image_path: Path
    changed: bool = False
    updated_doc: ImageAnnotationDoc | None = None
    total_issues: int = 0
    fixed_count: int = 0
    kept_count: int = 0
    skipped_count: int = 0
    deleted_boxes: int = 0
    relabeled_boxes: int = 0
    refined_boxes: int = 0
    added_boxes: int = 0
    cleared_flags: bool = False
    notes: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class BatchAutoFixResult:
    """整批图片的 LLM 自动修复汇总结果。"""

    outcomes: list[ImageAutoFixOutcome] = field(default_factory=list)
    changed_images: list[Path] = field(default_factory=list)
    backup_dir: Path | None = None
    cancelled: bool = False
    total_images: int = 0

    @property
    def total_fixed(self) -> int:
        return sum(o.fixed_count for o in self.outcomes)

    @property
    def total_kept(self) -> int:
        return sum(o.kept_count for o in self.outcomes)

    @property
    def total_skipped(self) -> int:
        return sum(o.skipped_count for o in self.outcomes)

    @property
    def total_failed(self) -> int:
        return sum(1 for o in self.outcomes if o.error)

    @property
    def deleted_boxes(self) -> int:
        return sum(o.deleted_boxes for o in self.outcomes)

    @property
    def relabeled_boxes(self) -> int:
        return sum(o.relabeled_boxes for o in self.outcomes)

    @property
    def refined_boxes(self) -> int:
        return sum(o.refined_boxes for o in self.outcomes)

    @property
    def added_boxes(self) -> int:
        return sum(o.added_boxes for o in self.outcomes)

    @property
    def cleared_flags_images(self) -> int:
        return sum(1 for o in self.outcomes if o.cleared_flags)

    def summary_text(self) -> str:
        """生成面向界面提示条与弹窗的紧凑中文修复摘要。"""
        prefix = "已手动停止 · " if self.cancelled else "LLM 自动解决完成 · "
        action_parts: list[str] = []
        if self.added_boxes:
            action_parts.append(f"补漏 {self.added_boxes}")
        if self.relabeled_boxes:
            action_parts.append(f"改类 {self.relabeled_boxes}")
        if self.refined_boxes:
            action_parts.append(f"精修 {self.refined_boxes}")
        if self.deleted_boxes:
            action_parts.append(f"删除 {self.deleted_boxes}")
        if self.cleared_flags_images:
            action_parts.append(f"清提醒 {self.cleared_flags_images} 图")

        detail = f"（{' · '.join(action_parts)}）" if action_parts else ""
        parts = [f"修改 {len(self.changed_images)}/{self.total_images} 图{detail}"]
        if self.total_kept:
            parts.append(f"核验保持 {self.total_kept} 项")
        if self.total_skipped:
            parts.append(f"跳过 {self.total_skipped} 项")
        if self.total_failed:
            parts.append(f"失败 {self.total_failed} 图")
        return prefix + "，".join(parts)


def _clone_doc(doc: ImageAnnotationDoc) -> ImageAnnotationDoc:
    """深拷贝 `ImageAnnotationDoc`，确保自动修复过程不会半途污染调用方原文档。"""
    return ImageAnnotationDoc(
        image_path=doc.image_path,
        json_path=doc.json_path,
        image_width=doc.image_width,
        image_height=doc.image_height,
        boxes=[b.clone() for b in doc.boxes],
        flags=copy.deepcopy(doc.flags) if isinstance(doc.flags, dict) else {},
        preserved_shapes=copy.deepcopy(doc.preserved_shapes),
        version=doc.version,
        has_json_file=doc.has_json_file,
    )


def _rect_iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def _merge_allowed_classes(
    allowed_classes: Iterable[str] | None,
    config: MllmReviewConfig,
    extra_classes: Iterable[str] = (),
) -> list[str]:
    """合并并去重允许的类别清单，保持首次出现顺序。"""
    source: list[str] = []
    if allowed_classes is not None:
        source.extend(str(c).strip() for c in allowed_classes)
    else:
        source.extend(str(c).strip() for c in (config.allowed_classes or ()))
    source.extend(str(c).strip() for c in extra_classes)
    result: list[str] = []
    seen: set[str] = set()
    for name in source:
        if name and name not in seen:
            seen.add(name)
            result.append(name)
    return result


class _LazyBackupRecorder:
    """按需懒创建的 `.json` 自动备份记录器。

    副作用与生命周期：
        仅在首次确实有 `.json` 需要改写时创建 `<workspace>/data/backups/llm_autofix_<时间戳>/`
        并写入原文件备份；批次结束时由调用方调用 `flush_manifest()` 写入 `manifest.json`。
    """

    def __init__(self, workspace_root: Path | None, source_kind: str) -> None:
        self._workspace_root = workspace_root
        self._source_kind = source_kind
        self.backup_dir: Path | None = None
        self._entries: list[dict[str, str]] = []
        self._backed_up: set[Path] = set()

    def _ensure_dir(self) -> Path | None:
        if self._workspace_root is None:
            return None
        if self.backup_dir is not None:
            return self.backup_dir
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = self._workspace_root / "data" / "backups"
        candidate = base / f"llm_autofix_{stamp}"
        seq = 2
        while candidate.exists():
            candidate = base / f"llm_autofix_{stamp}_{seq}"
            seq += 1
        candidate.mkdir(parents=True, exist_ok=True)
        self.backup_dir = candidate
        return candidate

    def backup_if_exists(self, json_path: Path) -> None:
        resolved = json_path.resolve()
        if resolved in self._backed_up or not resolved.is_file():
            return
        bdir = self._ensure_dir()
        if bdir is None:
            return
        dest = bdir / resolved.name
        idx = 2
        while dest.exists():
            dest = bdir / f"{resolved.stem}_{idx}{resolved.suffix}"
            idx += 1
        shutil.copy2(resolved, dest)
        self._backed_up.add(resolved)
        self._entries.append({"source": str(resolved), "backup": dest.name})

    def flush_manifest(self) -> None:
        if self.backup_dir is None:
            return
        manifest = {
            "source_kind": self._source_kind,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "backed_up_files": self._entries,
        }
        (self.backup_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _norm_box_in_crop(
    xyxy: tuple[float, float, float, float],
    crop_region: tuple[int, int, int, int],
) -> list[int]:
    cx1, cy1, cx2, cy2 = crop_region
    cw = max(1.0, float(cx2 - cx1))
    ch = max(1.0, float(cy2 - cy1))
    return [
        int(round(max(0.0, min(1000.0, ((xyxy[1] - cy1) / ch) * 1000.0)))),
        int(round(max(0.0, min(1000.0, ((xyxy[0] - cx1) / cw) * 1000.0)))),
        int(round(max(0.0, min(1000.0, ((xyxy[3] - cy1) / ch) * 1000.0)))),
        int(round(max(0.0, min(1000.0, ((xyxy[2] - cx1) / cw) * 1000.0)))),
    ]


def _draw_tag_pill(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """在局部裁剪图上绘制紧凑高对比度标签角标，避免遮挡框内目标核心区域。"""
    if not text:
        return
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
    px = max(1, min(max(1, w - tw - 6), x))
    py = max(th + 4, min(max(th + 4, h - 2), y))
    cv2.rectangle(canvas, (px, py - th - 4), (px + tw + 6, py + baseline), bg_bgr, -1)
    cv2.putText(canvas, text, (px + 3, py - 2), font, scale, fg_bgr, 1, cv2.LINE_AA)


def _render_problem_crop(
    image_bgr: np.ndarray,
    primary_xyxy: tuple[float, float, float, float],
    *,
    secondary_xyxy: tuple[float, float, float, float] | None = None,
    primary_tag: str = "[0]",
    secondary_tag: str | None = None,
    primary_color_bgr: tuple[int, int, int] = (40, 220, 255),
    secondary_color_bgr: tuple[int, int, int] = (255, 220, 40),
    expand_ratio: float = 0.55,
    min_context_px: int = 64,
    max_crop_dim: int = 640,
) -> tuple[bytes, tuple[int, int, int, int], list[int], list[int] | None]:
    """裁剪主问题框（及可选对比参考框并集）的外扩高清局部图。

    返回值：
        `(JPEG 字节流, 裁剪区 (cx1, cy1, cx2, cy2), 主框局部 0-1000 坐标, 参考框局部 0-1000 坐标或 None)`。
    """
    img_h, img_w = image_bgr.shape[:2]
    ux1, uy1, ux2, uy2 = primary_xyxy
    if secondary_xyxy is not None:
        ux1 = min(ux1, secondary_xyxy[0])
        uy1 = min(uy1, secondary_xyxy[1])
        ux2 = max(ux2, secondary_xyxy[2])
        uy2 = max(uy2, secondary_xyxy[3])

    bw = max(1.0, ux2 - ux1)
    bh = max(1.0, uy2 - uy1)
    mx = max(bw * expand_ratio, float(min_context_px))
    my = max(bh * expand_ratio, float(min_context_px))
    cx1 = max(0, int(round(ux1 - mx)))
    cy1 = max(0, int(round(uy1 - my)))
    cx2 = min(img_w, int(round(ux2 + mx)))
    cy2 = min(img_h, int(round(uy2 + my)))
    if (cx2 - cx1) < 12 or (cy2 - cy1) < 12:
        cx1, cy1, cx2, cy2 = 0, 0, img_w, img_h

    crop = image_bgr[cy1:cy2, cx1:cx2].copy()
    cw = max(1, cx2 - cx1)
    ch = max(1, cy2 - cy1)

    def _to_local(xyxy: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        lx1 = max(0, min(cw - 1, int(round(xyxy[0] - cx1))))
        ly1 = max(0, min(ch - 1, int(round(xyxy[1] - cy1))))
        lx2 = max(0, min(cw - 1, int(round(xyxy[2] - cx1))))
        ly2 = max(0, min(ch - 1, int(round(xyxy[3] - cy1))))
        return lx1, ly1, lx2, ly2

    if secondary_xyxy is not None:
        sx1, sy1, sx2, sy2 = _to_local(secondary_xyxy)
        _draw_dashed_rect(crop, (sx1, sy1), (sx2, sy2), (0, 0, 0), thickness=2, dash_len=5)
        _draw_dashed_rect(
            crop, (sx1, sy1), (sx2, sy2), secondary_color_bgr, thickness=1, dash_len=5
        )
        if secondary_tag:
            _draw_tag_pill(crop, sx1, sy2 + 14, secondary_tag, secondary_color_bgr, (0, 0, 0))

    px1, py1, px2, py2 = _to_local(primary_xyxy)
    _draw_dashed_rect(crop, (px1, py1), (px2, py2), (0, 0, 0), thickness=2, dash_len=6)
    _draw_dashed_rect(crop, (px1, py1), (px2, py2), primary_color_bgr, thickness=1, dash_len=6)
    if primary_tag:
        _draw_tag_pill(crop, px1, py1 - 2, primary_tag, primary_color_bgr, (0, 0, 0))

    crop_region = (cx1, cy1, cx2, cy2)
    primary_norm = _norm_box_in_crop(primary_xyxy, crop_region)
    secondary_norm = (
        _norm_box_in_crop(secondary_xyxy, crop_region) if secondary_xyxy is not None else None
    )
    crop_jpeg = _encode_jpeg_bytes(crop, max_dim=max_crop_dim, quality=92)
    return crop_jpeg, crop_region, primary_norm, secondary_norm


def _find_decision(decisions: Sequence[BoxDecision], box_id: int) -> BoxDecision | None:
    for item in decisions:
        if item.box_id == box_id:
            return item
    if box_id == 0 and len(decisions) == 1:
        return decisions[0]
    return None


def _apply_crop_refined_coords(
    orig_xyxy: tuple[float, float, float, float],
    refined_box_2d: list[int] | None,
    crop_region: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> tuple[tuple[float, float, float, float], bool]:
    """将裁剪图内的 0-1000 归一化精修框映射回原图像素坐标，过滤微小抖动与退化框。"""
    if not refined_box_2d:
        return orig_xyxy, False
    mapped = map_crop_box_2d_to_image_xyxy(refined_box_2d, crop_region, img_w, img_h)
    if mapped is None:
        return orig_xyxy, False
    nx1, ny1, nx2, ny2 = mapped
    if (nx2 - nx1) < _MIN_VALID_BOX_PX or (ny2 - ny1) < _MIN_VALID_BOX_PX:
        return orig_xyxy, False
    iou = _rect_iou_xyxy(orig_xyxy, mapped)
    max_delta = max(
        abs(nx1 - orig_xyxy[0]),
        abs(ny1 - orig_xyxy[1]),
        abs(nx2 - orig_xyxy[2]),
        abs(ny2 - orig_xyxy[3]),
    )
    if iou >= 0.98 and max_delta <= 1.5:
        return orig_xyxy, False
    return mapped, True


def _resolve_single_box_with_context(
    client: MllmClient,
    image_bgr: np.ndarray,
    box: RectAnnotation,
    allowed_classes: list[str],
    custom_guideline: str,
    *,
    problem_notes: list[str],
    reference_xyxy: tuple[float, float, float, float] | None = None,
    reference_label: str = "",
    reference_conf: float = 0.0,
    require_registered_class: bool = False,
) -> tuple[str, str, tuple[float, float, float, float], bool, bool, str]:
    """裁剪单个问题框局部图并结合诊断上下文交给 LLM 裁决。

    返回值：
        `(action, final_label, final_xyxy, relabeled, refined, reason)`，
        其中 `action` 为 `'keep' | 'relabel' | 'delete'`。
    """
    img_h, img_w = image_bgr.shape[:2]
    orig_xyxy = (box.x1, box.y1, box.x2, box.y2)
    ref_tag = (
        f"REF: {reference_label} {reference_conf:.2f}".strip()
        if (reference_xyxy is not None and reference_label)
        else ("REF" if reference_xyxy is not None else None)
    )
    crop_jpeg, crop_region, cur_norm, ref_norm = _render_problem_crop(
        image_bgr,
        orig_xyxy,
        secondary_xyxy=reference_xyxy,
        primary_tag=f"[0] {box.label}",
        secondary_tag=ref_tag,
        expand_ratio=0.55,
        min_context_px=64,
    )

    classes_str = ", ".join(allowed_classes) if allowed_classes else "(any relevant object)"
    unregistered_rule = (
        "\n   - IMPORTANT: The current label of box_id=0 is NOT in Allowed target classes. "
        "You MUST either 'relabel' it to an EXACT name from Allowed target classes or 'delete' it if invalid."
        if require_registered_class and allowed_classes
        else ""
    )
    system_prompt = (
        "You are a precise computer vision bounding-box repair judge. "
        "A quality check flagged ONE existing bounding box (`box_id=0`, drawn in yellow dashed border `[0]`) "
        "inside this zoomed crop image. Inspect the visual evidence and resolve the issue strictly in JSON.\n"
        f"Allowed target classes: [{classes_str}].\n"
        "Rules:\n"
        "1. Decide the exact action for `box_id=0`:\n"
        "   - 'keep': the box targets a valid object whose class is already correct.\n"
        "   - 'relabel': the box targets a valid object, but its class MUST be changed to an EXACT name in Allowed target classes (`new_label`).\n"
        "   - 'delete': the box is pure background noise, false positive, tiny accidental click, stray line, or excluded by guidelines."
        f"{unregistered_rule}\n"
        "2. When `action` is 'keep' or 'relabel', evaluate bounding-box tightness (`box_quality`: 'tight'|'loose'|'partial'):\n"
        "   - If the box is too tiny, too loose, clipped, skewed, or misaligned, return `refined_box_2d` as "
        "[ymin, xmin, ymax, xmax] integers (0-1000 INSIDE THIS CROP IMAGE) tightly enclosing ONLY the target object.\n"
        "   - If `box_id=0` is already tightly aligned, set `box_quality='tight'` and `refined_box_2d=null`.\n"
        "3. Always return `has_missing=false`, `missing_note=\"\"`, and `added_boxes=[]`."
    )
    if custom_guideline.strip():
        system_prompt += f"\nDomain Annotation Guidelines:\n{custom_guideline.strip()}"

    diag_lines = "\n".join(f"  * {note}" for note in problem_notes if note.strip())
    ref_line = ""
    if ref_norm is not None:
        ref_line = (
            f"\n- Secondary reference box (cyan dashed border): label='{reference_label}', "
            f"conf={reference_conf:.2f}, normalized box_2d={ref_norm}. "
            "Treat this only as a hint from a local detector—verify visually and output the true class and tightest box."
        )
    user_prompt = (
        f"Resolve the flagged issue(s) on `box_id=0` in this zoomed crop image.\n"
        f"- box_id=0 (yellow dashed border): current label='{box.label}', normalized box_2d={cur_norm}"
        f"{ref_line}\n"
        f"- Flagged diagnostics:\n{diag_lines}\n\n"
        "Return strict JSON with keys: box_reviews (list with ONE entry for box_id=0: "
        "{box_id: 0, action: 'keep'|'relabel'|'delete', new_label: str|null, "
        "box_quality: 'tight'|'loose'|'partial', refined_box_2d: [ymin,xmin,ymax,xmax]|null, reason: str}), "
        "has_missing (false), missing_note (\"\"), added_boxes ([])."
    )

    response = client.review_image(crop_jpeg, [], system_prompt, user_prompt)
    decision = _find_decision(response.box_reviews, 0)
    if decision is None:
        return "keep", box.label, orig_xyxy, False, False, "模型未返回修改建议，保持原框"

    reason = decision.reason.strip()
    if decision.action == "delete":
        return "delete", box.label, orig_xyxy, False, False, reason

    final_label = box.label
    relabeled = False
    final_action = "keep"
    if decision.action == "relabel":
        resolved = _normalize_class_name(decision.new_label, allowed_classes)
        if resolved and resolved != box.label:
            final_label = resolved
            relabeled = True
            final_action = "relabel"

    final_xyxy, refined = _apply_crop_refined_coords(
        orig_xyxy, decision.refined_box_2d, crop_region, img_w, img_h
    )
    return final_action, final_label, final_xyxy, relabeled, refined, reason


def _resolve_missing_candidate(
    client: MllmClient,
    image_bgr: np.ndarray,
    pred_label: str,
    pred_xyxy: tuple[float, float, float, float],
    pred_conf: float,
    allowed_classes: list[str],
    custom_guideline: str,
) -> tuple[bool, str, tuple[float, float, float, float], bool, str]:
    """裁剪疑似漏标候选框局部图交由 LLM 判定是否确为真实漏标。

    返回值：
        `(should_add, final_label, final_xyxy, refined, reason)`。
    """
    img_h, img_w = image_bgr.shape[:2]
    crop_jpeg, crop_region, cur_norm, _ = _render_problem_crop(
        image_bgr,
        pred_xyxy,
        primary_tag=f"[0] 漏标? {pred_label}",
        primary_color_bgr=(255, 220, 40),
        expand_ratio=0.50,
        min_context_px=56,
    )

    classes_str = ", ".join(allowed_classes) if allowed_classes else "(any relevant object)"
    system_prompt = (
        "You are a precise computer vision missing-label verifier. "
        "A local detector suspected a MISSING annotation at dashed box `box_id=0` inside this zoomed crop image. "
        "Verify whether this box truly encloses an unannotated valid target object and output ONLY valid JSON.\n"
        f"Allowed target classes: [{classes_str}].\n"
        "Rules:\n"
        "1. Decide the exact action for candidate `box_id=0`:\n"
        "   - 'keep': YES, it is a genuine missed target and its proposed class is correct.\n"
        "   - 'relabel': YES, it is a genuine missed target, but its class should be changed to an EXACT name from Allowed target classes (`new_label`).\n"
        "   - 'delete': NO, it is a false positive (background, UI, effect, duplicate noise, or excluded by guidelines)—do NOT add it.\n"
        "2. When `action` is 'keep' or 'relabel', if the candidate box boundary can be tighter/more accurate, "
        "return `refined_box_2d` as [ymin, xmin, ymax, xmax] integers (0-1000 INSIDE THIS CROP IMAGE); otherwise set `refined_box_2d=null`.\n"
        "3. Always return `has_missing=false`, `missing_note=\"\"`, and `added_boxes=[]`."
    )
    if custom_guideline.strip():
        system_prompt += f"\nDomain Annotation Guidelines:\n{custom_guideline.strip()}"

    user_prompt = (
        f"Verify whether candidate `box_id=0` is a genuine missing target.\n"
        f"- box_id=0: proposed label='{pred_label}', detector confidence={pred_conf:.2f}, normalized box_2d={cur_norm}\n\n"
        "Return strict JSON with keys: box_reviews (list with ONE entry for box_id=0: "
        "{box_id: 0, action: 'keep'|'relabel'|'delete', new_label: str|null, "
        "box_quality: 'tight'|'loose'|'partial', refined_box_2d: [ymin,xmin,ymax,xmax]|null, reason: str}), "
        "has_missing (false), missing_note (\"\"), added_boxes ([])."
    )

    response = client.review_image(crop_jpeg, [], system_prompt, user_prompt)
    decision = _find_decision(response.box_reviews, 0)
    if decision is None or decision.action == "delete":
        reason = decision.reason.strip() if decision is not None else "模型驳回疑似漏标"
        return False, pred_label, pred_xyxy, False, reason

    final_label = pred_label
    if decision.action == "relabel":
        resolved = _normalize_class_name(decision.new_label, allowed_classes)
        if resolved:
            final_label = resolved
    elif allowed_classes:
        normalized = _normalize_class_name(pred_label, allowed_classes)
        if normalized:
            final_label = normalized

    final_xyxy, refined = _apply_crop_refined_coords(
        pred_xyxy, decision.refined_box_2d, crop_region, img_w, img_h
    )
    if (final_xyxy[2] - final_xyxy[0]) < _MIN_VALID_BOX_PX or (
        final_xyxy[3] - final_xyxy[1]
    ) < _MIN_VALID_BOX_PX:
        return False, final_label, final_xyxy, False, "候选框尺寸过小已跳过"
    return True, final_label, final_xyxy, refined, decision.reason.strip()


def _resolve_duplicate_pair(
    client: MllmClient,
    image_bgr: np.ndarray,
    box_a: RectAnnotation,
    box_b: RectAnnotation,
    allowed_classes: list[str],
    custom_guideline: str,
    summary_note: str,
) -> dict[int, tuple[str, str, tuple[float, float, float, float], bool, bool, str]]:
    """裁剪高度重合的两框局部对比图交由 LLM 决定去重与保留策略。

    返回值键 `0` 对应 `box_a`，键 `1` 对应 `box_b`。
    """
    img_h, img_w = image_bgr.shape[:2]
    xyxy_a = (box_a.x1, box_a.y1, box_a.x2, box_a.y2)
    xyxy_b = (box_b.x1, box_b.y1, box_b.x2, box_b.y2)
    crop_jpeg, crop_region, norm_a, norm_b = _render_problem_crop(
        image_bgr,
        xyxy_a,
        secondary_xyxy=xyxy_b,
        primary_tag=f"[0] {box_a.label}",
        secondary_tag=f"[1] {box_b.label}",
        primary_color_bgr=(40, 220, 255),
        secondary_color_bgr=(80, 120, 255),
        expand_ratio=0.45,
        min_context_px=56,
    )

    classes_str = ", ".join(allowed_classes) if allowed_classes else "(any relevant object)"
    system_prompt = (
        "You are a precise computer vision duplicate-box deduplication judge. "
        "Two heavily overlapping boxes of the same class (`box_id=0` yellow dashed, `box_id=1` red-orange dashed) "
        "were flagged as duplicate annotations on the same object. Output ONLY valid JSON.\n"
        f"Allowed target classes: [{classes_str}].\n"
        "Rules:\n"
        "1. Return TWO entries in `box_reviews`: one for `box_id=0` and one for `box_id=1`.\n"
        "2. If both boxes cover the SAME single object, DELETE the less accurate duplicate ('delete') and KEEP "
        "(or 'relabel' + optional `refined_box_2d` in 0-1000 inside this crop) ONLY the better box.\n"
        "3. If both boxes are background false positives, mark both 'delete'. "
        "Only keep both if you clearly see two genuinely distinct objects.\n"
        "4. Always return `has_missing=false`, `missing_note=\"\"`, and `added_boxes=[]`."
    )
    if custom_guideline.strip():
        system_prompt += f"\nDomain Annotation Guidelines:\n{custom_guideline.strip()}"

    user_prompt = (
        f"Resolve the duplicate bounding boxes in this zoomed crop image ({summary_note}).\n"
        f"- box_id=0 (yellow dashed): label='{box_a.label}', normalized box_2d={norm_a}\n"
        f"- box_id=1 (red-orange dashed): label='{box_b.label}', normalized box_2d={norm_b}\n\n"
        "Return strict JSON with `box_reviews` containing entries for both box_id=0 and box_id=1."
    )

    response = client.review_image(crop_jpeg, [], system_prompt, user_prompt)
    out: dict[int, tuple[str, str, tuple[float, float, float, float], bool, bool, str]] = {}
    for bid, orig_box, orig_xyxy in ((0, box_a, xyxy_a), (1, box_b, xyxy_b)):
        dec = _find_decision(response.box_reviews, bid)
        if dec is None:
            out[bid] = ("keep", orig_box.label, orig_xyxy, False, False, "")
            continue
        reason = dec.reason.strip()
        if dec.action == "delete":
            out[bid] = ("delete", orig_box.label, orig_xyxy, False, False, reason)
            continue
        final_label = orig_box.label
        relabeled = False
        action = "keep"
        if dec.action == "relabel":
            resolved = _normalize_class_name(dec.new_label, allowed_classes)
            if resolved and resolved != orig_box.label:
                final_label = resolved
                relabeled = True
                action = "relabel"
        final_xyxy, refined = _apply_crop_refined_coords(
            orig_xyxy, dec.refined_box_2d, crop_region, img_w, img_h
        )
        out[bid] = (action, final_label, final_xyxy, relabeled, refined, reason)
    return out


def _resolve_image_issue_flag(
    client: MllmClient,
    image_bgr: np.ndarray,
    doc: ImageAnnotationDoc,
    config: MllmReviewConfig,
    allowed_classes: list[str],
    issue_summaries: list[str],
    outcome: ImageAutoFixOutcome,
) -> bool:
    """针对整图级「待确认问题 / AI 漏标提醒」执行全图 LLM 会诊并原地更新 `doc`。

    返回值表示是否对 `doc`（框集合或 `flags`）产生了实际改动。
    """
    img_h, img_w = image_bgr.shape[:2]
    candidates = [
        CandidateBox(
            box_id=i,
            label=b.label,
            x1=b.x1,
            y1=b.y1,
            x2=b.x2,
            y2=b.y2,
            confidence=b.score,
        )
        for i, b in enumerate(doc.boxes)
    ]

    full_cfg = copy.copy(config)
    full_cfg.allowed_classes = list(allowed_classes)
    full_cfg.check_missing = True
    full_cfg.add_missing_boxes = True
    full_cfg.box_refine_mode = BoxRefineMode.MLLM_CROP

    overview_jpeg, crops, crop_regions = _render_overview_and_crops(
        image_bgr,
        candidates,
        include_crops=bool(candidates),
        max_crops=max(12, len(candidates)),
        high_conf_skip=1.01,
        max_dim=full_cfg.max_image_dim,
        force_crops=bool(candidates),
    )
    scale = _overview_scale(img_w, img_h, full_cfg.max_image_dim)
    system_prompt, user_prompt = _build_prompts(candidates, allowed_classes, full_cfg, coord_scale=scale)
    issue_context = "；".join(s.strip() for s in issue_summaries if s.strip())
    if issue_context:
        user_prompt = (
            f"IMPORTANT PRIOR ISSUE NOTE ON THIS IMAGE:\n{issue_context}\n"
            "Pay special attention to resolving the issue described above (fix wrong/loose/spurious boxes "
            "and add any truly missing objects in `added_boxes`).\n\n" + user_prompt
        )

    response = client.review_image(overview_jpeg, crops, system_prompt, user_prompt)
    decision_map = {d.box_id: d for d in response.box_reviews}

    changed = False
    new_boxes: list[RectAnnotation] = []
    for idx, orig_box in enumerate(doc.boxes):
        dec = decision_map.get(idx)
        if dec is None:
            new_boxes.append(orig_box)
            continue
        reason = dec.reason.strip()
        if dec.action == "delete":
            changed = True
            outcome.deleted_boxes += 1
            outcome.notes.append(f"删除框 #{idx + 1}({orig_box.label})：{reason or '整图会诊判定误标'}")
            continue

        final_label = orig_box.label
        relabeled = False
        if dec.action == "relabel":
            resolved = _normalize_class_name(dec.new_label, allowed_classes)
            if resolved and resolved != orig_box.label:
                final_label = resolved
                relabeled = True

        orig_xyxy = (orig_box.x1, orig_box.y1, orig_box.x2, orig_box.y2)
        final_xyxy = orig_xyxy
        refined = False
        if dec.refined_box_2d and idx in crop_regions:
            final_xyxy, refined = _apply_crop_refined_coords(
                orig_xyxy, dec.refined_box_2d, crop_regions[idx], img_w, img_h
            )

        if relabeled or refined:
            changed = True
            if relabeled:
                outcome.relabeled_boxes += 1
            if refined:
                outcome.refined_boxes += 1
            flags = copy.deepcopy(orig_box.flags)
            if refined:
                flags["box_refined"] = True
            desc = f"llm_health_fix: {reason}" if reason else (orig_box.description or "llm_health_fix")
            updated = RectAnnotation(
                label=final_label,
                x1=final_xyxy[0],
                y1=final_xyxy[1],
                x2=final_xyxy[2],
                y2=final_xyxy[3],
                score=orig_box.score,
                description=desc,
                difficult=orig_box.difficult,
                group_id=orig_box.group_id,
                flags=flags,
            ).clamped(img_w, img_h)
            new_boxes.append(updated)
            outcome.notes.append(f"修复框 #{idx + 1}：{orig_box.label}→{final_label}")
        else:
            new_boxes.append(orig_box)

    # 补充整图会诊发现的漏标框（带边界裁剪与同类 IoU 去重）
    added_now = 0
    for miss in response.added_boxes:
        resolved_lbl = _normalize_class_name(miss.label, allowed_classes) if allowed_classes else miss.label.strip()
        if not resolved_lbl:
            continue
        ax1, ay1, ax2, ay2 = _box_2d_to_pixel_xyxy(miss.box_2d, img_w, img_h)
        if (ax2 - ax1) < _MIN_VALID_BOX_PX or (ay2 - ay1) < _MIN_VALID_BOX_PX:
            continue
        cand_xyxy = (ax1, ay1, ax2, ay2)
        if any(
            ex.label == resolved_lbl and _rect_iou_xyxy((ex.x1, ex.y1, ex.x2, ex.y2), cand_xyxy) >= 0.65
            for ex in new_boxes
        ):
            continue
        miss_reason = miss.reason.strip()
        new_boxes.append(
            RectAnnotation(
                label=resolved_lbl,
                x1=ax1,
                y1=ay1,
                x2=ax2,
                y2=ay2,
                description=f"llm_health_add: {miss_reason}" if miss_reason else "llm_health_add",
                flags={"llm_added": True, "box_refined": False},
            ).clamped(img_w, img_h)
        )
        added_now += 1
        outcome.added_boxes += 1
        changed = True
        outcome.notes.append(f"补漏 {resolved_lbl}：{miss_reason or '整图会诊新增'}")

    doc.boxes = new_boxes

    # 仅当无未解决的新增漏标残留（或已经实际补框）时清理待确认/漏标提醒标记；
    # 若 LLM 明确表示仍有无法自动框选的疑难目标，则保留提醒并更新为最新说明
    unresolved_note = (response.missing_note or "").strip()
    if not response.has_missing or added_now > 0:
        if (
            doc.flags.get("issue_flag")
            or str(doc.flags.get("issue_note") or "").strip()
            or doc.flags.get("has_missing_hint")
            or str(doc.flags.get("missing_note") or "").strip()
        ):
            doc.flags["issue_flag"] = False
            doc.flags["issue_note"] = ""
            doc.flags["has_missing_hint"] = False
            doc.flags["missing_note"] = ""
            outcome.cleared_flags = True
            changed = True
            outcome.notes.append("已核查并清除整图待确认/漏标提醒")
        outcome.fixed_count += 1
    else:
        if unresolved_note and unresolved_note != str(doc.flags.get("missing_note") or "").strip():
            doc.flags["has_missing_hint"] = True
            doc.flags["missing_note"] = unresolved_note
            changed = True
        outcome.kept_count += 1
        outcome.notes.append(f"整图仍有待人工确认项：{unresolved_note or 'LLM 判定存在无法自动框选的疑难目标'}")

    return changed


def _commit_box_ops(
    doc: ImageAnnotationDoc,
    box_ops: dict[int, tuple[str, RectAnnotation | None]],
    added_boxes: list[RectAnnotation],
    img_w: int,
    img_h: int,
) -> bool:
    """将按原始框索引汇总的删/改指令与新增框一次性安全合并到 `doc.boxes`。"""
    changed = False
    rebuilt: list[RectAnnotation] = []
    for idx, orig in enumerate(doc.boxes):
        op = box_ops.get(idx)
        if op is None:
            rebuilt.append(orig)
            continue
        kind, replacement = op
        if kind == "delete":
            changed = True
            continue
        if kind == "update" and replacement is not None:
            clamped = replacement.clamped(img_w, img_h) if (img_w > 0 and img_h > 0) else replacement
            if clamped.width >= _MIN_VALID_BOX_PX and clamped.height >= _MIN_VALID_BOX_PX:
                rebuilt.append(clamped)
                changed = True
            else:
                rebuilt.append(orig)
        else:
            rebuilt.append(orig)

    for extra in added_boxes:
        clamped = extra.clamped(img_w, img_h) if (img_w > 0 and img_h > 0) else extra
        if clamped.width < _MIN_VALID_BOX_PX or clamped.height < _MIN_VALID_BOX_PX:
            continue
        if any(
            ex.label == clamped.label
            and _rect_iou_xyxy((ex.x1, ex.y1, ex.x2, ex.y2), (clamped.x1, clamped.y1, clamped.x2, clamped.y2))
            >= 0.85
            for ex in rebuilt
        ):
            continue
        rebuilt.append(clamped)
        changed = True

    if changed:
        doc.boxes = rebuilt
    return changed


def autofix_health_issues_with_mllm(
    issues: Sequence[HealthIssue],
    config: MllmReviewConfig,
    *,
    allowed_classes: Iterable[str] | None = None,
    workspace_root: Path | None = None,
    save_to_disk: bool = True,
    doc_override_map: dict[Path, ImageAnnotationDoc] | None = None,
    client_override: MllmClient | None = None,
    progress_callback: Callable[[int, int, Path], None] | None = None,
    cancel_event: Event | None = None,
) -> BatchAutoFixResult:
    """使用多模态 LLM 批量自动解决健康体检检出的标注问题。

    处理规则：
        - 按图片路径分组执行，同一张图内按原始框索引汇总所有删除/改类/精修指令后一次性合并，
          彻底避免删框造成的索引偏移；
        - `CORRUPT_JSON` 属于文件格式损坏，自动跳过并在结果中计入 `skipped_count`；
        - 局部异常（`TINY_BOX` / `EXTREME_ASPECT` / `UNREGISTERED_LABEL` / `DUPLICATE_BOX`）仅裁剪
          局部高清上下文图送检；`IMAGE_ISSUE_FLAG` 执行整图会诊；
        - `save_to_disk=True` 时先懒备份受影响 `.json` 至 `<workspace>/data/backups/llm_autofix_<时间戳>/`，
          再原子落盘；收到 `cancel_event` 时安全中止后续图片并保留已完成图片的结果。
    """
    grouped: dict[Path, list[HealthIssue]] = {}
    for it in issues:
        key = it.image_path.resolve()
        grouped.setdefault(key, []).append(it)

    image_keys = list(grouped.keys())
    result = BatchAutoFixResult(total_images=len(image_keys))
    if not image_keys:
        return result

    classes = _merge_allowed_classes(allowed_classes, config)
    overrides = {p.resolve(): d for p, d in (doc_override_map or {}).items()}
    backup = _LazyBackupRecorder(workspace_root, "health_autofix") if save_to_disk else None

    owns_client = client_override is None
    client: MllmClient | None = client_override
    try:
        for img_idx, img_path in enumerate(image_keys, start=1):
            if cancel_event is not None and cancel_event.is_set():
                result.cancelled = True
                break

            if progress_callback is not None:
                progress_callback(img_idx, len(image_keys), img_path)

            img_issues = grouped[img_path]
            outcome = ImageAutoFixOutcome(image_path=img_path, total_issues=len(img_issues))

            # 过滤掉损坏 JSON（不可自动改写）
            actionable: list[HealthIssue] = []
            for it in img_issues:
                if it.kind == HealthIssueKind.CORRUPT_JSON:
                    outcome.skipped_count += 1
                    outcome.notes.append(f"跳过损坏 JSON：{it.summary}")
                else:
                    actionable.append(it)

            if not actionable:
                result.outcomes.append(outcome)
                continue

            if not img_path.is_file():
                outcome.error = f"图片文件不存在：{img_path.name}"
                result.outcomes.append(outcome)
                continue

            try:
                if client is None:
                    client = build_mllm_client(config)
                image_bgr = _read_image_unicode_safe(img_path)
                img_h, img_w = image_bgr.shape[:2]
                doc = (
                    _clone_doc(overrides[img_path])
                    if img_path in overrides
                    else load_image_annotation(img_path, image_size=(img_w, img_h))
                )
                if doc.image_width <= 0 or doc.image_height <= 0:
                    doc.image_width, doc.image_height = img_w, img_h

                box_ops: dict[int, tuple[str, RectAnnotation | None]] = {}
                flag_issues: list[HealthIssue] = []
                dup_issues: list[HealthIssue] = []
                single_by_idx: dict[int, list[HealthIssue]] = {}

                for it in actionable:
                    if it.kind == HealthIssueKind.IMAGE_ISSUE_FLAG:
                        flag_issues.append(it)
                    elif it.kind == HealthIssueKind.DUPLICATE_BOX:
                        dup_issues.append(it)
                    elif it.box_index is not None and 0 <= it.box_index < len(doc.boxes):
                        single_by_idx.setdefault(it.box_index, []).append(it)
                    else:
                        outcome.skipped_count += 1

                # 1) 处理成对高度重合框
                for dup in dup_issues:
                    if cancel_event is not None and cancel_event.is_set():
                        result.cancelled = True
                        break
                    idx_b = dup.box_index
                    idx_a = dup.related_box_index
                    valid_a = idx_a is not None and 0 <= idx_a < len(doc.boxes)
                    valid_b = idx_b is not None and 0 <= idx_b < len(doc.boxes)
                    if not valid_b:
                        outcome.skipped_count += 1
                        continue
                    if valid_a and idx_a != idx_b and idx_a not in box_ops and idx_b not in box_ops:
                        pair_res = _resolve_duplicate_pair(
                            client,
                            image_bgr,
                            doc.boxes[idx_a],  # type: ignore[index]
                            doc.boxes[idx_b],  # type: ignore[index]
                            classes,
                            config.custom_guideline,
                            dup.summary,
                        )
                        pair_changed = False
                        for local_bid, orig_idx in ((0, idx_a), (1, idx_b)):
                            action, flbl, fxyxy, relabeled, refined, reason = pair_res[local_bid]
                            if action == "delete":
                                box_ops[orig_idx] = ("delete", None)  # type: ignore[index]
                                outcome.deleted_boxes += 1
                                pair_changed = True
                                outcome.notes.append(
                                    f"去重删除框 #{orig_idx + 1}：{reason or 'LLM 判定冗余重复框'}"  # type: ignore[operator]
                                )
                            elif relabeled or refined:
                                cur_b = doc.boxes[orig_idx]  # type: ignore[index]
                                flags = copy.deepcopy(cur_b.flags)
                                if refined:
                                    flags["box_refined"] = True
                                updated = RectAnnotation(
                                    label=flbl,
                                    x1=fxyxy[0],
                                    y1=fxyxy[1],
                                    x2=fxyxy[2],
                                    y2=fxyxy[3],
                                    score=cur_b.score,
                                    description=f"llm_health_dedup: {reason}" if reason else "llm_health_dedup",
                                    difficult=cur_b.difficult,
                                    group_id=cur_b.group_id,
                                    flags=flags,
                                )
                                box_ops[orig_idx] = ("update", updated)  # type: ignore[index]
                                if relabeled:
                                    outcome.relabeled_boxes += 1
                                if refined:
                                    outcome.refined_boxes += 1
                                pair_changed = True
                        if pair_changed:
                            outcome.fixed_count += 1
                        else:
                            outcome.kept_count += 1
                    elif idx_b not in box_ops:
                        single_by_idx.setdefault(idx_b, []).append(dup)

                # 2) 处理单框局部问题（同一框的多条问题合并为一次 LLM 请求）
                for b_idx, b_issues in single_by_idx.items():
                    if cancel_event is not None and cancel_event.is_set():
                        result.cancelled = True
                        break
                    if b_idx in box_ops and box_ops[b_idx][0] == "delete":
                        outcome.fixed_count += len(b_issues)
                        continue
                    cur_b = (
                        box_ops[b_idx][1]
                        if (b_idx in box_ops and box_ops[b_idx][1] is not None)
                        else doc.boxes[b_idx]
                    )
                    require_reg = any(x.kind == HealthIssueKind.UNREGISTERED_LABEL for x in b_issues)
                    notes = [f"[{x.kind.value}] {x.summary}" for x in b_issues]
                    action, flbl, fxyxy, relabeled, refined, reason = _resolve_single_box_with_context(
                        client,
                        image_bgr,
                        cur_b,
                        classes,
                        config.custom_guideline,
                        problem_notes=notes,
                        require_registered_class=require_reg,
                    )
                    if action == "delete":
                        box_ops[b_idx] = ("delete", None)
                        outcome.deleted_boxes += 1
                        outcome.fixed_count += len(b_issues)
                        outcome.notes.append(f"删除框 #{b_idx + 1}({cur_b.label})：{reason or 'LLM 判定无效框'}")
                    elif relabeled or refined:
                        flags = copy.deepcopy(cur_b.flags)
                        if refined:
                            flags["box_refined"] = True
                        updated = RectAnnotation(
                            label=flbl,
                            x1=fxyxy[0],
                            y1=fxyxy[1],
                            x2=fxyxy[2],
                            y2=fxyxy[3],
                            score=cur_b.score,
                            description=f"llm_health_fix: {reason}" if reason else "llm_health_fix",
                            difficult=cur_b.difficult,
                            group_id=cur_b.group_id,
                            flags=flags,
                        )
                        box_ops[b_idx] = ("update", updated)
                        if relabeled:
                            outcome.relabeled_boxes += 1
                        if refined:
                            outcome.refined_boxes += 1
                        outcome.fixed_count += len(b_issues)
                        outcome.notes.append(f"修复框 #{b_idx + 1}：{cur_b.label}→{flbl}")
                    else:
                        outcome.kept_count += len(b_issues)
                        outcome.notes.append(f"保持框 #{b_idx + 1}({cur_b.label})：{reason or 'LLM 核验有效'}")

                changed = _commit_box_ops(doc, box_ops, [], img_w, img_h)

                # 3) 处理整图级待确认问题 / 漏标提醒
                if flag_issues and not (cancel_event is not None and cancel_event.is_set()):
                    flag_changed = _resolve_image_issue_flag(
                        client,
                        image_bgr,
                        doc,
                        config,
                        classes,
                        [fi.summary for fi in flag_issues],
                        outcome,
                    )
                    changed = changed or flag_changed

                outcome.changed = changed
                outcome.updated_doc = doc
                if changed:
                    if save_to_disk:
                        if backup is not None:
                            backup.backup_if_exists(doc.json_path)
                        save_image_annotation(doc)
                    result.changed_images.append(img_path)
            except Exception as exc:
                outcome.error = str(exc)

            result.outcomes.append(outcome)
            if result.cancelled:
                break
    finally:
        if owns_client and client is not None:
            _close_client_safely(client)
        if backup is not None:
            backup.flush_manifest()
            result.backup_dir = backup.backup_dir

    return result


def autofix_audit_reports_with_mllm(
    reports: Sequence[ImageAuditReport],
    config: MllmReviewConfig,
    *,
    allowed_classes: Iterable[str] | None = None,
    workspace_root: Path | None = None,
    save_to_disk: bool = True,
    doc_override_map: dict[Path, ImageAnnotationDoc] | None = None,
    client_override: MllmClient | None = None,
    progress_callback: Callable[[int, int, Path], None] | None = None,
    cancel_event: Event | None = None,
) -> BatchAutoFixResult:
    """使用多模态 LLM 批量自动解决模型反查检出的疑似漏标、错类、误标与偏移问题。

    处理规则：
        - 仅处理 `report.has_issues` 为真的图片；
        - 针对人工已有框的异常（`WRONG_LABEL` / `SPURIOUS` / `MISALIGNED`），按原始 `gt_index` 分组
          裁剪双框对比局部图交由 LLM 仲裁，再一次性安全合并；
        - 针对疑似漏标（`MISSING`），裁剪模型预测框局部图由 LLM 核验，确认真实漏标时补入正式框
          （并应用 LLM 精修边界/改类结果），判定误检则直接驳回；
        - `save_to_disk=True` 时先懒备份受影响 `.json` 再原子写回；`save_to_disk=False` 时仅返回
          `updated_doc` 交由工作台压入撤销栈。
    """
    active_reports = [r for r in reports if r.has_issues]
    result = BatchAutoFixResult(total_images=len(active_reports))
    if not active_reports:
        return result

    overrides = {p.resolve(): d for p, d in (doc_override_map or {}).items()}
    backup = _LazyBackupRecorder(workspace_root, "audit_autofix") if save_to_disk else None
    owns_client = client_override is None
    client: MllmClient | None = client_override

    try:
        for img_idx, report in enumerate(active_reports, start=1):
            if cancel_event is not None and cancel_event.is_set():
                result.cancelled = True
                break

            img_path = report.image_path.resolve()
            if progress_callback is not None:
                progress_callback(img_idx, len(active_reports), img_path)

            outcome = ImageAutoFixOutcome(image_path=img_path, total_issues=len(report.issues))
            if not img_path.is_file():
                outcome.error = f"图片文件不存在：{img_path.name}"
                result.outcomes.append(outcome)
                continue

            try:
                if client is None:
                    client = build_mllm_client(config)
                image_bgr = _read_image_unicode_safe(img_path)
                img_h, img_w = image_bgr.shape[:2]
                doc = (
                    _clone_doc(overrides[img_path])
                    if img_path in overrides
                    else load_image_annotation(img_path, image_size=(img_w, img_h))
                )
                if doc.image_width <= 0 or doc.image_height <= 0:
                    doc.image_width, doc.image_height = img_w, img_h

                extra_labels = [
                    it.pred_label for it in report.issues if it.pred_label
                ] + [b.label for b in doc.boxes if b.label]
                classes = _merge_allowed_classes(allowed_classes, config, extra_labels)

                gt_grouped: dict[int, list[AuditIssue]] = {}
                missing_items: list[AuditIssue] = []
                for it in report.issues:
                    if it.kind == AuditIssueKind.MISSING:
                        if it.pred_box is not None:
                            missing_items.append(it)
                        else:
                            outcome.skipped_count += 1
                    elif it.gt_index is not None and 0 <= it.gt_index < len(doc.boxes):
                        gt_grouped.setdefault(it.gt_index, []).append(it)
                    else:
                        outcome.skipped_count += 1

                box_ops: dict[int, tuple[str, RectAnnotation | None]] = {}
                added_boxes: list[RectAnnotation] = []

                # 1) 仲裁人工已有框的错类 / 误标 / 偏移异常
                for gt_idx, gt_issues in gt_grouped.items():
                    if cancel_event is not None and cancel_event.is_set():
                        result.cancelled = True
                        break
                    cur_b = doc.boxes[gt_idx]
                    # 优先取最高置信度的预测参考框一起绘制到对比裁剪图
                    ref_issue = max(
                        (x for x in gt_issues if x.pred_box is not None),
                        key=lambda x: x.pred_conf,
                        default=None,
                    )
                    diag_notes = [f"[{x.kind.value}] {x.summary}" for x in gt_issues]
                    action, flbl, fxyxy, relabeled, refined, reason = _resolve_single_box_with_context(
                        client,
                        image_bgr,
                        cur_b,
                        classes,
                        config.custom_guideline,
                        problem_notes=diag_notes,
                        reference_xyxy=ref_issue.pred_box if ref_issue is not None else None,
                        reference_label=ref_issue.pred_label if ref_issue is not None else "",
                        reference_conf=ref_issue.pred_conf if ref_issue is not None else 0.0,
                    )
                    if action == "delete":
                        box_ops[gt_idx] = ("delete", None)
                        outcome.deleted_boxes += 1
                        outcome.fixed_count += len(gt_issues)
                        outcome.notes.append(f"删除误标框 #{gt_idx + 1}({cur_b.label})：{reason or 'LLM 确认误标'}")
                    elif relabeled or refined:
                        flags = copy.deepcopy(cur_b.flags)
                        if refined:
                            flags["box_refined"] = True
                        updated = RectAnnotation(
                            label=flbl,
                            x1=fxyxy[0],
                            y1=fxyxy[1],
                            x2=fxyxy[2],
                            y2=fxyxy[3],
                            score=cur_b.score,
                            description=f"llm_audit_fix: {reason}" if reason else "llm_audit_fix",
                            difficult=cur_b.difficult,
                            group_id=cur_b.group_id,
                            flags=flags,
                        )
                        box_ops[gt_idx] = ("update", updated)
                        if relabeled:
                            outcome.relabeled_boxes += 1
                        if refined:
                            outcome.refined_boxes += 1
                        outcome.fixed_count += len(gt_issues)
                        outcome.notes.append(f"修正框 #{gt_idx + 1}：{cur_b.label}→{flbl}")
                    else:
                        outcome.kept_count += len(gt_issues)
                        outcome.notes.append(f"维持原框 #{gt_idx + 1}({cur_b.label})：{reason or 'LLM 认为人工标注正确'}")

                # 2) 核验模型疑似漏标候选框
                for miss in missing_items:
                    if cancel_event is not None and cancel_event.is_set():
                        result.cancelled = True
                        break
                    assert miss.pred_box is not None
                    # 若当前文档已存在高度重合同类框，避免重复补框
                    if any(
                        ex.label == miss.pred_label
                        and _rect_iou_xyxy((ex.x1, ex.y1, ex.x2, ex.y2), miss.pred_box) >= 0.50
                        for idx, ex in enumerate(doc.boxes)
                        if idx not in box_ops or box_ops[idx][0] != "delete"
                    ):
                        outcome.kept_count += 1
                        continue
                    should_add, flbl, fxyxy, refined, reason = _resolve_missing_candidate(
                        client,
                        image_bgr,
                        miss.pred_label,
                        miss.pred_box,
                        miss.pred_conf,
                        classes,
                        config.custom_guideline,
                    )
                    if should_add:
                        added_boxes.append(
                            RectAnnotation(
                                label=flbl,
                                x1=fxyxy[0],
                                y1=fxyxy[1],
                                x2=fxyxy[2],
                                y2=fxyxy[3],
                                score=miss.pred_conf,
                                description=f"llm_audit_missing: {reason}" if reason else "llm_audit_missing",
                                flags={"llm_added": True, "box_refined": refined},
                            )
                        )
                        outcome.added_boxes += 1
                        outcome.fixed_count += 1
                        outcome.notes.append(f"补录漏标 {flbl}：{reason or 'LLM 确认漏标'}")
                    else:
                        outcome.kept_count += 1
                        outcome.notes.append(f"驳回漏标 {miss.pred_label}：{reason or 'LLM 判定模型误检'}")

                changed = _commit_box_ops(doc, box_ops, added_boxes, img_w, img_h)
                outcome.changed = changed
                outcome.updated_doc = doc
                if changed:
                    if save_to_disk:
                        if backup is not None:
                            backup.backup_if_exists(doc.json_path)
                        save_image_annotation(doc)
                    result.changed_images.append(img_path)
            except Exception as exc:
                outcome.error = str(exc)

            result.outcomes.append(outcome)
            if result.cancelled:
                break
    finally:
        if owns_client and client is not None:
            _close_client_safely(client)
        if backup is not None:
            backup.flush_manifest()
            result.backup_dir = backup.backup_dir

    return result
