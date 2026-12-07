"""`core.issue_autofixer` 基于多模态 LLM 自动解决健康体检与模型反查问题的单元测试。

覆盖：
    1. 健康体检同图多类异常（高度重合框去重、过小误触框删除、未登记类别改类、整图待确认提醒补漏与清标），
       同时验证损坏 JSON 安全跳过、原 `.json` 备份与无索引错位落盘；
    2. 模型反查四类异常（错类改类、误标删除、偏移精修、疑似漏标确认补录与误检驳回），
       分别验证落盘备份模式、内存单图模式（不改磁盘）以及 `cancel_event` 安全中止。
"""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from yolo_studio.core.annotation_io import load_image_annotation
from yolo_studio.core.dataset_health import HealthIssueKind, analyze_dataset_health
from yolo_studio.core.issue_autofixer import (
    autofix_audit_reports_with_mllm,
    autofix_health_issues_with_mllm,
)
from yolo_studio.core.label_auditor import (
    AuditIssue,
    AuditIssueKind,
    ImageAuditReport,
)
from yolo_studio.core.mllm_reviewer import (
    BoxDecision,
    MissingBox,
    MllmReviewConfig,
    MllmReviewResponse,
)


def _write_img(path: Path, size: tuple[int, int] = (400, 300)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    canvas = np.full((h, w, 3), 64, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", canvas)
    assert ok
    path.write_bytes(buf.tobytes())
    return path


def _write_ann(img: Path, shapes: list[dict], *, flags: dict | None = None) -> None:
    payload = {
        "version": "2.5.4",
        "flags": flags or {},
        "shapes": shapes,
        "imagePath": img.name,
        "imageHeight": 300,
        "imageWidth": 400,
    }
    img.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _rect(label: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    return {"label": label, "points": [[x1, y1], [x2, y2]], "shape_type": "rectangle", "flags": {}}


def _dummy_config(workspace: Path) -> MllmReviewConfig:
    return MllmReviewConfig(
        images_dir=workspace,
        output_dir=workspace / "out",
        allowed_classes=["hero", "monster", "loot"],
    )


def test_autofix_health_issues_dedup_tiny_unregistered_flag_and_backup(tmp_path: Path) -> None:
    """验证健康体检 LLM 自动修复：多类问题原子合并无索引错位、损坏 JSON 跳过且原文件自动备份。"""
    img_multi = _write_img(tmp_path / "frames" / "f_multi.jpg")
    img_flag = _write_img(tmp_path / "frames" / "f_flag.jpg")
    img_corrupt = _write_img(tmp_path / "frames" / "f_corrupt.jpg")

    _write_ann(
        img_multi,
        [
            _rect("hero", 20, 20, 120, 120),      # #0 与 #1 高度重合
            _rect("hero", 22, 22, 120, 120),      # #1 冗余重合框
            _rect("monster", 200, 50, 206, 56),   # #2 过小框 (6x6)
            _rect("ghost", 260, 100, 340, 190),   # #3 未登记类别
        ],
    )
    _write_ann(
        img_flag,
        [_rect("hero", 20, 20, 100, 100)],
        flags={"issue_flag": True, "issue_note": "右下角疑似漏标怪物"},
    )
    img_corrupt.with_suffix(".json").write_text("{broken json", encoding="utf-8")

    report = analyze_dataset_health(
        [img_multi, img_flag, img_corrupt],
        known_classes=["hero", "monster", "loot"],
    )
    dup_issue = next(it for it in report.issues if it.kind == HealthIssueKind.DUPLICATE_BOX)
    assert dup_issue.related_box_index == 0
    assert dup_issue.box_index == 1

    class _FakeHealthClient:
        def review_image(self, overview_jpeg, crops, system_prompt, user_prompt):
            if "duplicate bounding boxes" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[
                        BoxDecision(box_id=0, action="keep", reason="框 0 更贴合"),
                        BoxDecision(box_id=1, action="delete", reason="删除冗余重复框"),
                    ]
                )
            if "[tiny_box]" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[BoxDecision(box_id=0, action="delete", reason="误触噪点框")]
                )
            if "[unregistered_label]" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[
                        BoxDecision(
                            box_id=0,
                            action="relabel",
                            new_label="monster",
                            reason="实际为 monster",
                        )
                    ]
                )
            # 整图待确认问题会诊：补漏 1 个 monster 并清除提醒
            return MllmReviewResponse(
                box_reviews=[BoxDecision(box_id=0, action="keep", reason="hero 框正常")],
                has_missing=True,
                missing_note="已补右下角怪物",
                added_boxes=[
                    MissingBox(label="monster", box_2d=[500, 500, 800, 800], reason="补标漏检怪物")
                ],
            )

    res = autofix_health_issues_with_mllm(
        report.issues,
        _dummy_config(tmp_path),
        allowed_classes=["hero", "monster", "loot"],
        workspace_root=tmp_path,
        save_to_disk=True,
        client_override=_FakeHealthClient(),
    )

    assert res.cancelled is False
    assert res.total_failed == 0
    assert res.total_skipped == 1  # 损坏 JSON 被安全跳过
    assert res.deleted_boxes == 2  # 删除 1 个重复框 + 1 个过小框
    assert res.relabeled_boxes == 1
    assert res.added_boxes == 1
    assert res.cleared_flags_images == 1
    assert res.backup_dir is not None and (res.backup_dir / "manifest.json").is_file()
    assert (res.backup_dir / "f_multi.json").is_file()
    assert (res.backup_dir / "f_flag.json").is_file()

    # 落盘校验：f_multi 仅剩 #0(hero) 与 改类后的 monster，无索引错位
    doc_multi = load_image_annotation(img_multi)
    assert [(b.label, int(b.x1), int(b.y1)) for b in doc_multi.boxes] == [
        ("hero", 20, 20),
        ("monster", 260, 100),
    ]
    # f_flag 补入 monster 且待确认提醒已清除
    doc_flag = load_image_annotation(img_flag)
    assert [b.label for b in doc_flag.boxes] == ["hero", "monster"]
    assert doc_flag.has_issue is False
    assert doc_flag.has_missing_hint is False

    # 重新离线体检：仅剩损坏 JSON，其余问题全部清零
    after = analyze_dataset_health(
        [img_multi, img_flag, img_corrupt],
        known_classes=["hero", "monster", "loot"],
    )
    assert [it.kind for it in after.issues] == [HealthIssueKind.CORRUPT_JSON]


def test_autofix_audit_reports_in_memory_and_disk_with_cancel(tmp_path: Path) -> None:
    """验证模型反查四类异常的 LLM 自动解决（含内存模式不写盘、批量写盘备份与取消中止）。"""
    img_a = _write_img(tmp_path / "audit" / "a.jpg")
    img_b = _write_img(tmp_path / "audit" / "b.jpg")
    _write_ann(
        img_a,
        [
            _rect("hero", 20, 20, 120, 120),     # #0 错类 -> monster
            _rect("hero", 150, 20, 210, 80),     # #1 误标 -> delete
            _rect("monster", 220, 120, 320, 220),  # #2 偏移 -> refine
        ],
    )
    _write_ann(img_b, [_rect("hero", 30, 30, 110, 110)])

    report_a = ImageAuditReport(
        image_path=img_a,
        has_json=True,
        gt_count=3,
        pred_count=4,
        anomaly_score=3.5,
        issues=[
            AuditIssue(
                kind=AuditIssueKind.WRONG_LABEL,
                score=0.9,
                gt_index=0,
                gt_label="hero",
                pred_label="monster",
                pred_conf=0.91,
                pred_box=(22.0, 22.0, 118.0, 118.0),
                iou=0.92,
                summary="框 #1 疑似错类：人工 hero / 模型 monster",
            ),
            AuditIssue(
                kind=AuditIssueKind.SPURIOUS,
                score=0.7,
                gt_index=1,
                gt_label="hero",
                summary="框 #2 疑似误标",
            ),
            AuditIssue(
                kind=AuditIssueKind.MISALIGNED,
                score=0.6,
                gt_index=2,
                gt_label="monster",
                pred_label="monster",
                pred_conf=0.88,
                pred_box=(235.0, 130.0, 315.0, 210.0),
                iou=0.45,
                summary="框 #3 疑似偏移",
            ),
            AuditIssue(
                kind=AuditIssueKind.MISSING,
                score=0.95,
                pred_label="loot",
                pred_conf=0.95,
                pred_box=(40.0, 180.0, 100.0, 240.0),
                summary="疑似漏标 loot (0.95)",
            ),
            AuditIssue(
                kind=AuditIssueKind.MISSING,
                score=0.60,
                pred_label="hero",
                pred_conf=0.60,
                pred_box=(320.0, 10.0, 380.0, 60.0),
                summary="疑似漏标 hero (0.60)",
            ),
        ],
    )
    report_b = ImageAuditReport(
        image_path=img_b,
        has_json=True,
        gt_count=1,
        pred_count=0,
        anomaly_score=0.7,
        issues=[
            AuditIssue(
                kind=AuditIssueKind.SPURIOUS,
                score=0.7,
                gt_index=0,
                gt_label="hero",
                summary="框 #1 疑似误标",
            )
        ],
    )

    class _FakeAuditClient:
        def review_image(self, overview_jpeg, crops, system_prompt, user_prompt):
            if "[wrong_label]" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[
                        BoxDecision(box_id=0, action="relabel", new_label="monster", reason="确认应为 monster")
                    ]
                )
            if "[spurious]" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[BoxDecision(box_id=0, action="delete", reason="背景误标")]
                )
            if "[misaligned]" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[
                        BoxDecision(
                            box_id=0,
                            action="keep",
                            box_quality="loose",
                            refined_box_2d=[300, 300, 750, 750],
                            reason="已收紧边界",
                        )
                    ]
                )
            if "proposed label='loot'" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[BoxDecision(box_id=0, action="keep", reason="确认漏标掉落物")]
                )
            # 第二个漏标 hero 驳回为误检
            return MllmReviewResponse(
                box_reviews=[BoxDecision(box_id=0, action="delete", reason="背景雕像误检")]
            )

    # 1) 内存模式（save_to_disk=False）：返回 updated_doc，但不改写磁盘原文件
    raw_before = img_a.with_suffix(".json").read_text(encoding="utf-8")
    mem_res = autofix_audit_reports_with_mllm(
        [report_a],
        _dummy_config(tmp_path),
        allowed_classes=["hero", "monster", "loot"],
        workspace_root=tmp_path,
        save_to_disk=False,
        client_override=_FakeAuditClient(),
    )
    assert mem_res.backup_dir is None
    assert img_a.with_suffix(".json").read_text(encoding="utf-8") == raw_before
    assert len(mem_res.outcomes) == 1
    out_a = mem_res.outcomes[0]
    assert out_a.changed is True
    assert out_a.relabeled_boxes == 1
    assert out_a.deleted_boxes == 1
    assert out_a.refined_boxes == 1
    assert out_a.added_boxes == 1
    assert out_a.kept_count == 1  # 驳回的 1 个误检漏标
    assert out_a.updated_doc is not None
    assert [b.label for b in out_a.updated_doc.boxes] == ["monster", "monster", "loot"]
    assert out_a.updated_doc.boxes[1].flags.get("box_refined") is True
    assert out_a.updated_doc.boxes[2].flags.get("llm_added") is True

    # 2) 批量落盘模式 + cancel_event：处理第 1 张后取消，第 2 张保持不变
    cancel = Event()

    def _on_progress(cur: int, _total: int, _p: Path) -> None:
        if cur >= 1:
            cancel.set()

    disk_res = autofix_audit_reports_with_mllm(
        [report_a, report_b],
        _dummy_config(tmp_path),
        allowed_classes=["hero", "monster", "loot"],
        workspace_root=tmp_path,
        save_to_disk=True,
        client_override=_FakeAuditClient(),
        progress_callback=_on_progress,
        cancel_event=cancel,
    )
    assert disk_res.cancelled is True
    # 因进度回调在 img_a 开始时触发 cancel，img_a 的后续循环会立即中止，img_b 不被处理
    assert load_image_annotation(img_b).boxes[0].label == "hero"
