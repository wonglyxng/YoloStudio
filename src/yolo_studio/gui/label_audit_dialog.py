"""标注工作台「模型反查脏标注 / 漏标」配置与后台扫描对话框。

职责：
    面向「2. 标注工作台」提供轻量级迷你 FiftyOne 入口：支持按「当前目录全部 / 当前筛选结果 /
    仅当前图片」选择扫描范围，在后台 `QThread` 中调用 `core.label_auditor.audit_annotations`
    执行离线推理与标注比对，实时汇报四类异常计数（疑似漏标 / 疑似错类 / 疑似误标 / 疑似偏移）；
    扫描完成后既可将 `LabelAuditResult` 回传工作台按异常度置顶精修，也可直接调用多模态 LLM
    自动解决检出异常（自动备份原 `.json` 并落盘同步）。

运行环境与协作边界：
    运行于 PyQt6 主线程；本地 YOLO 推理阶段遵守 `GpuTaskGuard` 互斥保护，LLM 自动解决阶段
    在独立后台线程运行网络请求不占用 GPU 锁；关闭弹窗前自动取消并等待任一后台线程安全收尾。
"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Any, Callable

from PyQt6.QtCore import Qt, QThread, pyqtSignal as Signal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from yolo_studio.core.annotation_io import ImageAnnotationDoc, resolve_annotation_json_path
from yolo_studio.core.issue_autofixer import (
    BatchAutoFixResult,
    autofix_audit_reports_with_mllm,
)
from yolo_studio.core.label_auditor import (
    ImageAuditReport,
    LabelAuditConfig,
    LabelAuditResult,
    PredictedBox,
    audit_annotations,
)
from yolo_studio.core.mllm_reviewer import MllmClient, MllmReviewConfig
from yolo_studio.gui.common import (
    GpuTaskGuard,
    PathPickerRow,
    align_form_labels,
    configure_form_layout,
    install_combobox_wheel_guard,
)

# 提供给模型反查 LLM 自动解决的上下文元组：
# (MllmReviewConfig, 允许类别列表, workspace_root, 内存未落盘文档映射, 可选测试用客户端覆盖)
AuditLlmFixContext = tuple[
    MllmReviewConfig,
    list[str],
    Path | None,
    dict[Path, ImageAnnotationDoc],
    MllmClient | None,
]


class _LabelAuditWorker(QThread):
    """在后台线程中运行本地 YOLO 权重反查标注集，支持随时安全取消与逐张进度回报。"""

    progress = Signal(int, int, str)  # 参数：(当前序号, 总数, 当前图片文件名)
    finished_result = Signal(object)  # 参数：LabelAuditResult
    failed = Signal(str)

    def __init__(
        self,
        config: LabelAuditConfig,
        *,
        predictor_override: Callable[[Path], tuple[list[PredictedBox], list[str]]] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self._predictor_override = predictor_override
        self._cancel_event = Event()

    def cancel(self) -> None:
        """请求安全中止后续图片反查（可重复调用）。"""
        self._cancel_event.set()

    def run(self) -> None:
        try:
            result = audit_annotations(
                self.config,
                predictor_override=self._predictor_override,
                progress_callback=lambda cur, total, p: self.progress.emit(cur, total, p.name),
                cancel_event=self._cancel_event,
            )
            self.finished_result.emit(result)
        except Exception as exc:
            self.failed.emit(f"模型反查执行失败：{exc}")


class _AuditLlmFixWorker(QThread):
    """在后台线程中调用多模态 LLM 自动解决反查异常图，支持随时安全中止与进度回报。"""

    progress = Signal(int, int, str)
    finished_result = Signal(object)  # BatchAutoFixResult
    failed = Signal(str)

    def __init__(
        self,
        reports: list[ImageAuditReport],
        config: MllmReviewConfig,
        allowed_classes: list[str],
        *,
        workspace_root: Path | None = None,
        doc_override_map: dict[Path, ImageAnnotationDoc] | None = None,
        client_override: MllmClient | None = None,
    ) -> None:
        super().__init__()
        self._reports = list(reports)
        self._config = config
        self._allowed_classes = list(allowed_classes)
        self._workspace_root = workspace_root
        self._doc_override_map = doc_override_map
        self._client_override = client_override
        self._cancel_event = Event()

    def cancel(self) -> None:
        """请求安全中止后续图片的 LLM 自动解决（可重复调用）。"""
        self._cancel_event.set()

    def run(self) -> None:
        try:
            res = autofix_audit_reports_with_mllm(
                self._reports,
                self._config,
                allowed_classes=self._allowed_classes,
                workspace_root=self._workspace_root,
                save_to_disk=True,
                doc_override_map=self._doc_override_map,
                client_override=self._client_override,
                progress_callback=lambda cur, total, p: self.progress.emit(cur, total, p.name),
                cancel_event=self._cancel_event,
            )
            self.finished_result.emit(res)
        except Exception as exc:
            self.failed.emit(f"LLM 自动解决反查异常失败：{exc}")


def _discover_latest_trained_weights(workspace_root: Path) -> Path | None:
    """自动发现 `runs/` 目录下最近修改的非空 `weights/best.pt`（无则回退 `last.pt`）。"""
    runs_dir = workspace_root / "runs"
    if not runs_dir.is_dir():
        return None
    for pattern in ("**/weights/best.pt", "**/weights/last.pt"):
        candidates: list[tuple[float, Path]] = []
        for p in runs_dir.glob(pattern):
            try:
                st = p.stat()
            except OSError:
                continue
            if p.is_file() and st.st_size > 0:
                candidates.append((st.st_mtime, p.resolve()))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]
    return None


class LabelAuditDialog(QDialog):
    """模型反查脏标注 / 漏标配置与进度弹窗（支持范围选择与 LLM 自动解决）。

    返回值与数据获取：
        当用户完成扫描并点击「在工作台查看异常排序」确认后，弹窗以 `Accepted` 结束，
        调用方可通过 `audit_result` 获取 `LabelAuditResult` 并激活工作台异常排序视图；
        若用户在弹窗内执行了「LLM 自动解决」，将通过 `llm_fix_applied` 发射 `BatchAutoFixResult`
        并保存在 `self.llm_fix_result` 中。
    """

    llm_fix_applied = Signal(object)  # BatchAutoFixResult

    def __init__(
        self,
        images: list[Path],
        workspace_root: Path,
        *,
        filtered_images: list[Path] | None = None,
        current_image: Path | None = None,
        initial_scope: str = "all",
        default_weights: str = "",
        device: str = "0",
        gpu_guard: GpuTaskGuard | None = None,
        predictor_override: Callable[[Path], tuple[list[PredictedBox], list[str]]] | None = None,
        llm_fix_context_provider: Callable[[], AuditLlmFixContext | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        install_combobox_wheel_guard()
        self._images = [p.resolve() for p in images]
        self._filtered_images = (
            [p.resolve() for p in filtered_images] if filtered_images is not None else None
        )
        self._current_image = current_image.resolve() if current_image is not None else None
        self._initial_scope = initial_scope or "all"
        self.workspace_root = workspace_root
        self._device = device
        self.gpu_guard = gpu_guard
        self._predictor_override = predictor_override
        self._llm_fix_context_provider = llm_fix_context_provider
        self.worker: _LabelAuditWorker | None = None
        self.llm_fix_worker: _AuditLlmFixWorker | None = None
        self.audit_result: LabelAuditResult | None = None
        self.llm_fix_result: BatchAutoFixResult | None = None

        self.setWindowTitle("模型反查脏标注与漏标")
        self.setMinimumWidth(560)
        self.resize(610, 440)

        self._init_ui(default_weights)

    def _init_ui(self, default_weights: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        self.intro_label = QLabel("")
        self.intro_label.setWordWrap(True)
        self.intro_label.setStyleSheet("color: #57606a; font-size: 12px;")
        root.addWidget(self.intro_label)

        form = QFormLayout()
        configure_form_layout(form, vertical_spacing=8)

        runs_dir = (self.workspace_root / "runs").resolve()
        initial_weight = ""
        auto_discovered = False
        if default_weights and Path(default_weights).is_file():
            initial_weight = str(Path(default_weights).resolve())
        else:
            latest = _discover_latest_trained_weights(self.workspace_root)
            if latest is not None:
                initial_weight = str(latest)
                auto_discovered = True

        self.weights_picker = PathPickerRow(
            placeholder="请点击「浏览...」选择已训练的 best.pt（尚未训练时可先使用「体检」）",
            mode="file",
            file_filter="PyTorch 权重 (*.pt);;所有文件 (*.*)",
            default_path=initial_weight,
            browse_dir=str(runs_dir if runs_dir.is_dir() else self.workspace_root.resolve()),
        )
        form.addRow("反查模型 (.pt):", self.weights_picker)

        self.scope_combo = QComboBox()
        self.scope_combo.addItem(f"当前目录全部（{len(self._images)} 张）", "all")
        if self._filtered_images is not None:
            self.scope_combo.addItem(
                f"当前筛选结果（{len(self._filtered_images)} 张）", "filtered"
            )
        if self._current_image is not None:
            self.scope_combo.addItem(
                f"仅当前图片（{self._current_image.name}）", "current"
            )
        init_idx = self.scope_combo.findData(self._initial_scope)
        if init_idx >= 0:
            self.scope_combo.setCurrentIndex(init_idx)
        self.scope_combo.currentIndexChanged.connect(self._on_scope_changed)
        form.addRow("目标图片:", self.scope_combo)

        self.only_annotated_chk = QCheckBox("仅检查已有 .json 标注的图片（推荐，聚焦脏标注与漏标）")
        self.only_annotated_chk.setChecked(True)
        self.only_annotated_chk.setToolTip(
            "勾选时仅扫描已生成 .json 的图片（含 0 框空图）；取消勾选则连同未标注图片一并扫描疑似漏标"
        )
        form.addRow("标注过滤:", self.only_annotated_chk)

        self.missing_conf_spin = QDoubleSpinBox()
        self.missing_conf_spin.setRange(0.10, 0.95)
        self.missing_conf_spin.setSingleStep(0.05)
        self.missing_conf_spin.setDecimals(2)
        self.missing_conf_spin.setValue(0.50)
        self.missing_conf_spin.setMinimumWidth(100)
        self.missing_conf_spin.setToolTip("模型预测置信度不低于该值时，才报告疑似漏标、错类或偏移框")
        form.addRow("高置信报警阈值:", self.missing_conf_spin)

        self.pred_conf_spin = QDoubleSpinBox()
        self.pred_conf_spin.setRange(0.05, 0.80)
        self.pred_conf_spin.setSingleStep(0.05)
        self.pred_conf_spin.setDecimals(2)
        self.pred_conf_spin.setValue(0.25)
        self.pred_conf_spin.setMinimumWidth(100)
        self.pred_conf_spin.setToolTip("推理最低保留阈值：若某人工框在此阈值下仍无任何模型预测重叠，记为疑似误标")
        form.addRow("误标排查阈值:", self.pred_conf_spin)

        self.match_iou_spin = QDoubleSpinBox()
        self.match_iou_spin.setRange(0.25, 0.85)
        self.match_iou_spin.setSingleStep(0.05)
        self.match_iou_spin.setDecimals(2)
        self.match_iou_spin.setValue(0.50)
        self.match_iou_spin.setMinimumWidth(100)
        self.match_iou_spin.setToolTip("人工框与模型框认定空间重合的 IoU 阈值；低于该值且 >= 0.20 的同类高置信框视为偏移")
        form.addRow("空间匹配 IoU:", self.match_iou_spin)

        self.imgsz_combo = QComboBox()
        self.imgsz_combo.setEditable(True)
        for sz in ("320", "480", "640", "800", "960", "1280"):
            self.imgsz_combo.addItem(sz)
        self.imgsz_combo.setCurrentText("640")
        self.imgsz_combo.setMinimumWidth(100)
        form.addRow("推理尺寸 (imgsz):", self.imgsz_combo)

        align_form_labels([form])
        root.addLayout(form)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, max(1, len(self.selected_images())))
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v / %m")
        root.addWidget(self.progress_bar)

        if initial_weight:
            prefix = "已自动载入最近训练权重" if auto_discovered else "已载入权重"
            init_status = f"{prefix}：{Path(initial_weight).name}，点击「开始扫描反查」即可运行。"
        else:
            init_status = "未发现已训练权重：请先点击「浏览...」选择 best.pt（尚无模型时可先使用工作台「体检」）。"
        self._init_status_text = init_status
        self.summary_label = QLabel(init_status)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color: #24292f; font-size: 12px;")
        root.addWidget(self.summary_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.start_btn = QPushButton("开始扫描反查")
        self.start_btn.setObjectName("primaryBtn")
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        self.llm_fix_btn = QPushButton("LLM 自动解决")
        self.llm_fix_btn.setToolTip(
            "使用全局配置的 AI 大模型核验并自动解决本次反查检出的漏标、错类、误标与偏移（改写前自动备份原 .json）"
        )
        self.llm_fix_btn.setEnabled(False)
        self.llm_fix_btn.setVisible(self._llm_fix_context_provider is not None)
        self.apply_btn = QPushButton("在工作台查看异常排序")
        self.apply_btn.setObjectName("primaryBtn")
        self.apply_btn.setEnabled(False)
        self.close_btn = QPushButton("关闭")

        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.llm_fix_btn)
        btn_row.addWidget(self.apply_btn)
        btn_row.addWidget(self.close_btn)
        root.addLayout(btn_row)

        self.start_btn.clicked.connect(self._on_start)
        self.stop_btn.clicked.connect(self._on_stop)
        self.llm_fix_btn.clicked.connect(self._on_start_llm_fix)
        self.apply_btn.clicked.connect(self.accept)
        self.close_btn.clicked.connect(self.reject)

        self._refresh_scope_summary()

    def selected_scope(self) -> str:
        """返回当前选中的反查范围键（`all` / `filtered` / `current`）。"""
        return str(self.scope_combo.currentData() or "all")

    def selected_images(self) -> list[Path]:
        """根据当前所选范围返回实际待反查的图片路径列表。"""
        scope = self.selected_scope()
        if scope == "current" and self._current_image is not None:
            return [self._current_image]
        if scope == "filtered" and self._filtered_images is not None:
            return list(self._filtered_images)
        return list(self._images)

    def _refresh_scope_summary(self) -> None:
        imgs = self.selected_images()
        scope = self.selected_scope()
        if scope == "current" and imgs:
            scope_desc = f"当前图片（{imgs[0].name}）"
        elif scope == "filtered":
            scope_desc = f"当前筛选结果（共 {len(imgs)} 张图片）"
        else:
            scope_desc = f"当前目录（共 {len(imgs)} 张图片）"
        self.intro_label.setText(
            f"使用本地已训练的 YOLO 权重扫描{scope_desc}，"
            "自动定位疑似漏标、疑似错类、疑似误标与偏移框；扫描后可送入工作台人工精修或一键交由 LLM 自动解决。"
        )
        self.progress_bar.setRange(0, max(1, len(imgs)))
        if (
            scope == "current"
            and imgs
            and self.only_annotated_chk.isChecked()
            and not resolve_annotation_json_path(imgs[0]).is_file()
            and self.audit_result is None
        ):
            self.summary_label.setStyleSheet("color: #9a6700; font-size: 12px;")
            self.summary_label.setText(
                f"提示：当前图片 {imgs[0].name} 尚未生成 .json，如需扫描疑似漏标请取消勾选「仅检查已有 .json 标注的图片」。"
            )
        elif self.audit_result is None:
            self.summary_label.setStyleSheet("color: #24292f; font-size: 12px;")
            self.summary_label.setText(self._init_status_text)

    def _on_scope_changed(self, _idx: int) -> None:
        self._refresh_scope_summary()

    def _is_busy(self) -> bool:
        return (self.worker is not None and self.worker.isRunning()) or (
            self.llm_fix_worker is not None and self.llm_fix_worker.isRunning()
        )

    def _set_running(self, running: bool) -> None:
        self.weights_picker.setEnabled(not running)
        self.scope_combo.setEnabled(not running)
        self.only_annotated_chk.setEnabled(not running)
        self.missing_conf_spin.setEnabled(not running)
        self.pred_conf_spin.setEnabled(not running)
        self.match_iou_spin.setEnabled(not running)
        self.imgsz_combo.setEnabled(not running)
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        if running:
            self.apply_btn.setEnabled(False)
            self.llm_fix_btn.setEnabled(False)
        else:
            has_res = self.audit_result is not None and self.audit_result.scanned_images > 0
            self.apply_btn.setEnabled(has_res)
            self.llm_fix_btn.setEnabled(
                self._llm_fix_context_provider is not None
                and self.audit_result is not None
                and self.audit_result.flagged_images > 0
            )

    def _parse_imgsz(self) -> int:
        raw = self.imgsz_combo.currentText().strip()
        try:
            val = int(raw)
        except ValueError:
            val = 640
        return max(160, min(2560, val))

    def _on_start(self) -> None:
        if self._is_busy():
            return
        target_images = self.selected_images()
        if not target_images:
            QMessageBox.warning(self, "无图片可反查", "当前所选范围内暂无可扫描的图片，请调整范围或筛选条件。")
            return

        weights_raw = self.weights_picker.text().strip()
        weights_path = Path(weights_raw) if weights_raw else Path()
        if self._predictor_override is None and (not weights_raw or not weights_path.is_file()):
            QMessageBox.warning(
                self,
                "请选择模型权重",
                "请先点击「浏览...」选择有效的已训练 YOLO 权重文件（如 runs/.../weights/best.pt）。\n\n"
                "如果尚未训练过模型，请先完成第一轮训练，或先使用工作台的「体检」功能检查标注质量。",
            )
            return

        if self.gpu_guard is not None and not self.gpu_guard.try_acquire(self, "工作台模型反查脏标注"):
            return

        cfg = LabelAuditConfig(
            weights_path=weights_path,
            images=list(target_images),
            only_annotated=self.only_annotated_chk.isChecked(),
            pred_conf=float(self.pred_conf_spin.value()),
            missing_conf=float(self.missing_conf_spin.value()),
            match_iou=float(self.match_iou_spin.value()),
            imgsz=self._parse_imgsz(),
            device=self._device,
        )
        self.audit_result = None
        self.llm_fix_result = None
        self.progress_bar.setRange(0, max(1, len(target_images)))
        self.progress_bar.setValue(0)
        self.summary_label.setStyleSheet("color: #0969da; font-size: 12px;")
        self.summary_label.setText("正在加载模型并扫描所选图片...")
        self._set_running(True)

        self.worker = _LabelAuditWorker(cfg, predictor_override=self._predictor_override)
        if self.gpu_guard is not None:
            self.gpu_guard.bind(self.worker, "工作台模型反查脏标注")
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_result.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_stop(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.stop_btn.setEnabled(False)
            self.summary_label.setText("正在停止反查并汇总已扫描结果...")
        elif self.llm_fix_worker is not None and self.llm_fix_worker.isRunning():
            self.llm_fix_worker.cancel()
            self.stop_btn.setEnabled(False)
            self.summary_label.setText("正在停止 LLM 自动解决并汇总已完成结果...")

    def _on_progress(self, cur: int, total: int, name: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(cur)
        self.summary_label.setText(f"正在反查 ({cur}/{total})：{name}")

    def _on_finished(self, result: Any) -> None:
        if not isinstance(result, LabelAuditResult):
            self._set_running(False)
            return
        self.audit_result = result
        self._set_running(False)
        if result.scanned_images == 0:
            self.summary_label.setStyleSheet("color: #9a6700; font-size: 12px;")
            self.summary_label.setText(
                f"未找到可反查的图片（已跳过 {result.skipped_unannotated} 张未生成 .json 的图片）。"
                "如需检查未标图片，请取消勾选「仅检查已有 .json 标注的图片」。"
            )
            self.apply_btn.setEnabled(False)
            self.llm_fix_btn.setEnabled(False)
            return

        status_prefix = "已手动停止 · " if result.cancelled else "反查完成 · "
        if result.flagged_images == 0:
            self.summary_label.setStyleSheet("color: #1a7f37; font-size: 12px; font-weight: 500;")
            self.summary_label.setText(
                f"{status_prefix}共扫描 {result.scanned_images} 张图片，未发现高置信疑似漏标、错类或误标 ✓"
            )
            self.apply_btn.setEnabled(True)
            self.llm_fix_btn.setEnabled(False)
            return

        self.summary_label.setStyleSheet("color: #9a6700; font-size: 12px; font-weight: 600;")
        self.summary_label.setText(
            f"{status_prefix}共扫描 {result.scanned_images} 张，检出 {result.flagged_images} 张疑似异常图："
            f"漏标 {result.total_missing} · 错类 {result.total_wrong_label} · "
            f"误标 {result.total_spurious} · 偏移 {result.total_misaligned}"
        )
        self.apply_btn.setEnabled(True)
        self.llm_fix_btn.setEnabled(self._llm_fix_context_provider is not None)

    def _on_failed(self, msg: str) -> None:
        self._set_running(False)
        self.summary_label.setStyleSheet("color: #cf222e; font-size: 12px;")
        self.summary_label.setText(msg)
        QMessageBox.warning(self, "模型反查失败", msg)

    # ------------------------------------------------------------------
    # 使用 LLM 自动解决本次反查检出的异常
    # ------------------------------------------------------------------
    def _on_start_llm_fix(self) -> None:
        self.start_llm_fix(confirm_large_batch=True)

    def start_llm_fix(self, *, confirm_large_batch: bool = True) -> bool:
        """启动后台线程调用多模态 LLM 自动解决当前反查结果中的所有异常图。"""
        if self._is_busy():
            return False
        if self._llm_fix_context_provider is None or self.audit_result is None:
            return False
        flagged = [r for r in self.audit_result.reports if r.has_issues]
        if not flagged:
            return False

        if confirm_large_batch and len(flagged) >= 20:
            reply = QMessageBox.question(
                self,
                "确认批量 LLM 自动解决",
                f"即将调用 AI 大模型自动核验并解决 {len(flagged)} 张疑似异常图。\n"
                "改写前会自动备份原 .json 文件，且执行过程中可随时停止。\n\n确定继续吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False

        ctx = self._llm_fix_context_provider()
        if ctx is None:
            return False
        cfg, allowed_classes, workspace_root, doc_overrides, client_override = ctx

        merged_classes = list(dict.fromkeys(list(allowed_classes) + list(self.audit_result.model_classes)))
        self.llm_fix_result = None
        self.progress_bar.setRange(0, max(1, len(flagged)))
        self.progress_bar.setValue(0)
        model_name = (cfg.model_name or "LLM").strip()
        self.summary_label.setStyleSheet("color: #0969da; font-size: 12px;")
        self.summary_label.setText(f"正在使用 {model_name} 自动解决 {len(flagged)} 张疑似异常图...")
        self._set_running(True)

        self.llm_fix_worker = _AuditLlmFixWorker(
            flagged,
            cfg,
            merged_classes,
            workspace_root=workspace_root,
            doc_override_map=doc_overrides,
            client_override=client_override,
        )
        self.llm_fix_worker.progress.connect(self._on_llm_fix_progress)
        self.llm_fix_worker.finished_result.connect(self._on_llm_fix_finished)
        self.llm_fix_worker.failed.connect(self._on_llm_fix_failed)
        self.llm_fix_worker.start()
        return True

    def _on_llm_fix_progress(self, cur: int, total: int, name: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(cur)
        self.summary_label.setText(f"LLM 自动解决中 ({cur}/{total})：{name}")

    def _on_llm_fix_finished(self, result_obj: Any) -> None:
        self._set_running(False)
        if not isinstance(result_obj, BatchAutoFixResult):
            return
        self.llm_fix_result = result_obj
        self.progress_bar.setRange(0, max(1, result_obj.total_images))
        self.progress_bar.setValue(len(result_obj.outcomes))

        summary = result_obj.summary_text()
        if result_obj.backup_dir is not None:
            summary += f"（已备份原标注至 {result_obj.backup_dir.name}）"
        color = "#cf222e" if result_obj.total_failed and not result_obj.changed_images else (
            "#1a7f37" if result_obj.changed_images else "#57606a"
        )
        self.summary_label.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 500;")
        self.summary_label.setText(summary)

        # 移除已被 LLM 完整处理（无报错）的图片，避免重复提示
        if self.audit_result is not None:
            resolved_ok = {o.image_path.resolve() for o in result_obj.outcomes if not o.error}
            for rep in self.audit_result.reports:
                if rep.image_path.resolve() in resolved_ok:
                    rep.issues = []
                    rep.anomaly_score = 0.0
            self.llm_fix_btn.setEnabled(self.audit_result.flagged_images > 0)

        self.llm_fix_applied.emit(result_obj)

    def _on_llm_fix_failed(self, msg: str) -> None:
        self._set_running(False)
        self.summary_label.setStyleSheet("color: #cf222e; font-size: 12px;")
        self.summary_label.setText(msg)
        QMessageBox.warning(self, "LLM 自动解决失败", msg)

    def _stop_and_wait_worker(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(3000)
        if self.llm_fix_worker is not None and self.llm_fix_worker.isRunning():
            self.llm_fix_worker.cancel()
            self.llm_fix_worker.wait(3000)

    def done(self, result: int) -> None:  # type: ignore[override]
        self._stop_and_wait_worker()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # type: ignore[override]
        self._stop_and_wait_worker()
        super().closeEvent(event)
