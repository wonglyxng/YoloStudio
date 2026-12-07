"""标注工作台「数据集健康体检」对话框。

职责：
    展示 `core.dataset_health.analyze_dataset_health` 产出的离线体检报告：支持按
    「当前目录全部 / 当前筛选结果 / 仅当前图片」实时切换体检范围，展示顶部 KPI 卡片摘要、
    按类型可筛选的异常问题清单表、类别样本分布与不平衡预警表；支持双击跳转聚焦问题框，
    也支持调用多模态 LLM 自动修复选中的单条问题或当前列表全部可修问题（后台线程执行、
    带进度条与安全停止，改写前自动备份原 `.json`，完成后自动通知工作台刷新并重扫）。

运行环境与协作边界：
    运行于 PyQt6 主线程，采用非模态展示以便与工作台画布并排查看；通过 `jump_to_target`
    信号通知工作台切图与选框，通过 `llm_fix_applied` 信号通知工作台同步已修改的标注文档。
"""

from __future__ import annotations

import inspect
from pathlib import Path
from threading import Event
from typing import Any, Callable

from PyQt6.QtCore import Qt, QThread, pyqtSignal as Signal
from PyQt6.QtGui import QCloseEvent, QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from yolo_studio.core.annotation_io import ImageAnnotationDoc, label_color_rgb
from yolo_studio.core.dataset_health import (
    HEALTH_ISSUE_LABELS,
    DatasetHealthReport,
    HealthIssue,
    HealthIssueKind,
)
from yolo_studio.core.issue_autofixer import (
    BatchAutoFixResult,
    autofix_health_issues_with_mllm,
)
from yolo_studio.core.mllm_reviewer import MllmClient, MllmReviewConfig
from yolo_studio.gui.common import install_combobox_wheel_guard

# 提供给健康体检 LLM 自动修复的上下文元组：
# (MllmReviewConfig, 允许类别列表, workspace_root, 内存未落盘文档映射, 可选测试用客户端覆盖)
HealthLlmFixContext = tuple[
    MllmReviewConfig,
    list[str],
    Path | None,
    dict[Path, ImageAnnotationDoc],
    MllmClient | None,
]


def _swatch_icon(rgb: tuple[int, int, int]) -> QIcon:
    pix = QPixmap(12, 12)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(*rgb))
    p.drawRoundedRect(1, 1, 10, 10, 3, 3)
    p.end()
    return QIcon(pix)


class _HealthLlmFixWorker(QThread):
    """在后台线程中调用多模态 LLM 自动修复健康体检问题，支持安全中止与逐图进度回报。"""

    progress = Signal(int, int, str)
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        issues: list[HealthIssue],
        config: MllmReviewConfig,
        allowed_classes: list[str],
        *,
        workspace_root: Path | None = None,
        doc_override_map: dict[Path, ImageAnnotationDoc] | None = None,
        client_override: MllmClient | None = None,
    ) -> None:
        super().__init__()
        self._issues = list(issues)
        self._config = config
        self._allowed_classes = list(allowed_classes)
        self._workspace_root = workspace_root
        self._doc_override_map = doc_override_map
        self._client_override = client_override
        self._cancel_event = Event()

    def cancel(self) -> None:
        """请求安全中止后续图片的 LLM 自动修复（可重复调用）。"""
        self._cancel_event.set()

    def run(self) -> None:
        try:
            res = autofix_health_issues_with_mllm(
                self._issues,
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
            self.failed.emit(f"LLM 自动修复执行失败：{exc}")


class DatasetHealthDialog(QDialog):
    """数据集标注健康体检非模态面板（支持范围切换、定位跳转与 LLM 自动修复）。"""

    jump_to_target = Signal(object, int)  # (Path, box_index；-1 表示仅切图)
    llm_fix_applied = Signal(object)  # BatchAutoFixResult

    def __init__(
        self,
        report: DatasetHealthReport,
        *,
        rescan_provider: Callable[..., DatasetHealthReport] | None = None,
        scope_options_provider: Callable[[], list[tuple[str, str]]] | None = None,
        initial_scope: str = "all",
        llm_fix_context_provider: Callable[[], HealthLlmFixContext | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        install_combobox_wheel_guard()
        self._report = report
        self._rescan_provider = rescan_provider
        self._scope_options_provider = scope_options_provider
        self._llm_fix_context_provider = llm_fix_context_provider
        self._visible_issues: list[HealthIssue] = []
        self._syncing_scope = False
        self._current_scope = initial_scope or "all"
        self.llm_fix_worker: _HealthLlmFixWorker | None = None
        self.last_llm_fix_result: BatchAutoFixResult | None = None

        self.setWindowTitle("数据集标注健康体检 — 标注工作台")
        self.setModal(False)
        self.resize(880, 600)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # 顶部范围选择栏（支持在 全部目录 / 当前筛选 / 仅当前图 间即时切换）
        self.scope_bar = QWidget()
        scope_lay = QHBoxLayout(self.scope_bar)
        scope_lay.setContentsMargins(0, 0, 0, 0)
        scope_lay.setSpacing(6)
        scope_lbl = QLabel("体检范围:")
        scope_lbl.setStyleSheet("color: #24292f; font-weight: 600; font-size: 12px;")
        self.scope_combo = QComboBox()
        self.scope_combo.setMinimumWidth(240)
        self.scope_combo.setStyleSheet("font-size: 12px; padding: 2px 6px;")
        self.scope_combo.currentIndexChanged.connect(self._on_scope_changed)
        scope_hint = QLabel("切换范围立即重扫（纯离线只读）")
        scope_hint.setStyleSheet("color: #57606a; font-size: 11px;")
        scope_lay.addWidget(scope_lbl)
        scope_lay.addWidget(self.scope_combo)
        scope_lay.addWidget(scope_hint, 1)
        self.scope_bar.setVisible(scope_options_provider is not None)
        root.addWidget(self.scope_bar)

        # 顶部 KPI 卡片行
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_images_val = self._add_kpi_card(kpi_row, "图片覆盖")
        self.kpi_boxes_val = self._add_kpi_card(kpi_row, "总目标框")
        self.kpi_issues_val = self._add_kpi_card(kpi_row, "检出问题")
        self.kpi_balance_val = self._add_kpi_card(kpi_row, "类别均衡比")
        root.addLayout(kpi_row)

        self.tabs = QTabWidget()

        # 页签 1：问题清单
        issue_page = QWidget()
        i_lay = QVBoxLayout(issue_page)
        i_lay.setContentsMargins(6, 6, 6, 6)
        i_lay.setSpacing(6)

        i_bar = QHBoxLayout()
        i_bar.setSpacing(6)
        i_bar.addWidget(QLabel("异常筛选:"))
        self.issue_filter_combo = QComboBox()
        self.issue_filter_combo.addItem("全部异常", "all")
        for kind in HealthIssueKind:
            self.issue_filter_combo.addItem(HEALTH_ISSUE_LABELS[kind], kind.value)
        self.issue_filter_combo.currentIndexChanged.connect(self._populate_issue_table)
        i_bar.addWidget(self.issue_filter_combo)
        self.issue_hint_label = QLabel("双击行跳转到工作台并聚焦问题框，或使用 LLM 自动修复")
        self.issue_hint_label.setStyleSheet("color: #57606a; font-size: 12px;")
        i_bar.addWidget(self.issue_hint_label, 1)
        self.jump_issue_btn = QPushButton("定位到工作台")
        self.jump_issue_btn.clicked.connect(self._on_jump_selected_issue)
        i_bar.addWidget(self.jump_issue_btn)
        self.llm_fix_selected_btn = QPushButton("LLM 修复选中项")
        self.llm_fix_selected_btn.setToolTip(
            "使用全局配置的 AI 大模型核验并自动修复当前选中的单条问题（局部高清裁剪，改前自动备份）"
        )
        self.llm_fix_selected_btn.clicked.connect(self._on_llm_fix_selected)
        self.llm_fix_selected_btn.setVisible(llm_fix_context_provider is not None)
        i_bar.addWidget(self.llm_fix_selected_btn)
        i_lay.addLayout(i_bar)

        self.issue_table = QTableWidget(0, 4)
        self.issue_table.setHorizontalHeaderLabels(["问题类型", "图片文件", "类别", "说明"])
        self.issue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.issue_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.issue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.issue_table.verticalHeader().setVisible(False)
        hdr = self.issue_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.issue_table.setColumnWidth(1, 210)
        self.issue_table.cellDoubleClicked.connect(lambda _r, _c: self._on_jump_selected_issue())
        i_lay.addWidget(self.issue_table, 1)
        self.tabs.addTab(issue_page, "问题清单")

        # 页签 2：类别分布
        cls_page = QWidget()
        c_lay = QVBoxLayout(cls_page)
        c_lay.setContentsMargins(6, 6, 6, 6)
        c_lay.setSpacing(6)
        self.zero_class_label = QLabel("")
        self.zero_class_label.setWordWrap(True)
        self.zero_class_label.setStyleSheet("color: #9a6700; font-size: 12px;")
        self.zero_class_label.setVisible(False)
        c_lay.addWidget(self.zero_class_label)

        self.class_table = QTableWidget(0, 5)
        self.class_table.setHorizontalHeaderLabels(["类别", "框数", "图片数", "占比", "状态"])
        self.class_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.class_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.class_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.class_table.verticalHeader().setVisible(False)
        chdr = self.class_table.horizontalHeader()
        chdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4):
            chdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.class_table.cellDoubleClicked.connect(self._on_jump_class_sample)
        c_lay.addWidget(self.class_table, 1)
        self.tabs.addTab(cls_page, "类别分布")

        root.addWidget(self.tabs, 1)

        # LLM 自动修复进度与结果提示条（默认隐藏，启动后展开）
        self.llm_status_frame = QFrame()
        self.llm_status_frame.setStyleSheet(
            "QFrame { background: #f0f7ff; border: 1px solid #b6e3ff; border-radius: 5px; }"
            "QLabel { border: none; background: transparent; }"
        )
        llm_lay = QVBoxLayout(self.llm_status_frame)
        llm_lay.setContentsMargins(8, 6, 8, 6)
        llm_lay.setSpacing(4)
        llm_top = QHBoxLayout()
        llm_top.setSpacing(6)
        self.llm_status_label = QLabel("")
        self.llm_status_label.setWordWrap(True)
        self.llm_status_label.setStyleSheet("color: #0550ae; font-size: 12px;")
        self.llm_stop_btn = QPushButton("停止修复")
        self.llm_stop_btn.setEnabled(False)
        self.llm_stop_btn.setVisible(False)
        self.llm_stop_btn.clicked.connect(self._on_stop_llm_fix)
        llm_top.addWidget(self.llm_status_label, 1)
        llm_top.addWidget(self.llm_stop_btn)
        llm_lay.addLayout(llm_top)
        self.llm_progress_bar = QProgressBar()
        self.llm_progress_bar.setRange(0, 1)
        self.llm_progress_bar.setValue(0)
        self.llm_progress_bar.setTextVisible(True)
        self.llm_progress_bar.setFormat("%v / %m")
        self.llm_progress_bar.setFixedHeight(16)
        llm_lay.addWidget(self.llm_progress_bar)
        self.llm_status_frame.setVisible(False)
        root.addWidget(self.llm_status_frame)

        btn_row = QHBoxLayout()
        self.rescan_btn = QPushButton("重新体检")
        self.rescan_btn.setVisible(rescan_provider is not None)
        self.rescan_btn.clicked.connect(self._on_rescan)
        btn_row.addWidget(self.rescan_btn)

        self.llm_fix_all_btn = QPushButton("LLM 自动修复当前列表")
        self.llm_fix_all_btn.setObjectName("primaryBtn")
        self.llm_fix_all_btn.setToolTip(
            "使用全局配置的 AI 大模型自动解决当前筛选出的全部可修问题（跳过损坏 JSON，改写前自动备份原 .json）"
        )
        self.llm_fix_all_btn.setVisible(llm_fix_context_provider is not None)
        self.llm_fix_all_btn.clicked.connect(self._on_llm_fix_all)
        btn_row.addWidget(self.llm_fix_all_btn)

        btn_row.addStretch(1)
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.close)
        btn_row.addWidget(self.close_btn)
        root.addLayout(btn_row)

        if self._scope_options_provider is not None:
            self.sync_scope_options(initial_scope=self._current_scope, trigger_rescan=False)
        self.update_report(report)

    @staticmethod
    def _add_kpi_card(parent_lay: QHBoxLayout, title: str) -> QLabel:
        card = QFrame()
        card.setStyleSheet(
            "QFrame { background: #f6f8fa; border: 1px solid #d8dee4; border-radius: 6px; }"
            "QLabel { border: none; }"
        )
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 6, 10, 6)
        cl.setSpacing(2)
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("color: #57606a; font-size: 11px;")
        v_lbl = QLabel("-")
        v_lbl.setStyleSheet("color: #24292f; font-size: 14px; font-weight: 600;")
        cl.addWidget(t_lbl)
        cl.addWidget(v_lbl)
        parent_lay.addWidget(card, 1)
        return v_lbl

    def current_scope(self) -> str:
        """返回当前选中的体检范围键（`all` / `filtered` / `current`）。"""
        if self.scope_combo.count() > 0:
            data = self.scope_combo.currentData()
            if isinstance(data, str) and data:
                return data
        return self._current_scope

    def sync_scope_options(
        self,
        *,
        initial_scope: str | None = None,
        trigger_rescan: bool = False,
    ) -> None:
        """刷新范围下拉框中的实时张数与当前文件名；可选切换到指定范围并触发重扫。"""
        if self._scope_options_provider is None:
            return
        target_scope = initial_scope if initial_scope is not None else self.current_scope()
        options = self._scope_options_provider()
        self._syncing_scope = True
        try:
            self.scope_combo.clear()
            for key, label in options:
                self.scope_combo.addItem(label, key)
            idx = self.scope_combo.findData(target_scope)
            if idx < 0 and self.scope_combo.count() > 0:
                idx = 0
            if idx >= 0:
                self.scope_combo.setCurrentIndex(idx)
                self._current_scope = str(self.scope_combo.currentData() or "all")
        finally:
            self._syncing_scope = False
        if trigger_rescan:
            self._on_rescan()

    def _call_rescan_provider(self, scope: str) -> DatasetHealthReport | None:
        if self._rescan_provider is None:
            return None
        try:
            params = inspect.signature(self._rescan_provider).parameters
            if len(params) >= 1:
                return self._rescan_provider(scope)
        except (TypeError, ValueError):
            pass
        return self._rescan_provider()

    def _on_scope_changed(self, _idx: int) -> None:
        if self._syncing_scope:
            return
        self._current_scope = self.current_scope()
        self._on_rescan()

    def report(self) -> DatasetHealthReport:
        """返回当前展示的体检报告。"""
        return self._report

    def update_report(self, report: DatasetHealthReport) -> None:
        """用最新体检报告刷新所有 KPI 卡片、问题表与类别分布表。"""
        self._report = report
        r = report
        self.kpi_images_val.setText(
            f"已标 {r.labeled_images} · 空 {r.empty_images} / {r.total_images}"
        )
        self.kpi_boxes_val.setText(f"{r.total_boxes} 框（{len(r.class_stats)} 类）")
        issue_color = "#cf222e" if r.issues else "#1a7f37"
        self.kpi_issues_val.setStyleSheet(f"color: {issue_color}; font-size: 14px; font-weight: 600;")
        self.kpi_issues_val.setText(f"{len(r.issues)} 项" if r.issues else "0 项（健康）")
        if r.imbalance_ratio > 0:
            bal_color = "#9a6700" if r.imbalance_ratio >= 10.0 else "#24292f"
            self.kpi_balance_val.setStyleSheet(f"color: {bal_color}; font-size: 14px; font-weight: 600;")
            self.kpi_balance_val.setText(f"{r.imbalance_ratio:.1f} : 1")
        else:
            self.kpi_balance_val.setStyleSheet("color: #57606a; font-size: 14px; font-weight: 600;")
            self.kpi_balance_val.setText("-")

        self.tabs.setTabText(0, f"问题清单 ({len(r.issues)})")
        self.tabs.setTabText(1, f"类别分布 ({len(r.class_stats)})")
        self._populate_issue_table()
        self._populate_class_table()

    def _actionable_issues(self, items: list[HealthIssue]) -> list[HealthIssue]:
        return [it for it in items if it.kind != HealthIssueKind.CORRUPT_JSON]

    def _refresh_llm_buttons(self) -> None:
        busy = self.llm_fix_worker is not None and self.llm_fix_worker.isRunning()
        has_provider = self._llm_fix_context_provider is not None
        actionable = self._actionable_issues(self._visible_issues)
        self.llm_fix_selected_btn.setEnabled(has_provider and not busy and bool(self._visible_issues))
        self.llm_fix_all_btn.setEnabled(has_provider and not busy and bool(actionable))
        if actionable:
            self.llm_fix_all_btn.setText(f"LLM 自动修复当前列表 ({len(actionable)})")
        else:
            self.llm_fix_all_btn.setText("LLM 自动修复当前列表")
        self.rescan_btn.setEnabled(not busy)
        self.scope_combo.setEnabled(not busy)
        self.issue_filter_combo.setEnabled(not busy)
        self.llm_stop_btn.setEnabled(busy)
        self.llm_stop_btn.setVisible(busy)

    def _populate_issue_table(self) -> None:
        filter_key = str(self.issue_filter_combo.currentData() or "all")
        filtered = [
            it
            for it in self._report.issues
            if filter_key == "all" or it.kind.value == filter_key
        ]
        self._visible_issues = filtered
        self.issue_table.setRowCount(len(filtered))
        for row, it in enumerate(filtered):
            kind_item = QTableWidgetItem(HEALTH_ISSUE_LABELS.get(it.kind, it.kind.value))
            if it.kind in (HealthIssueKind.CORRUPT_JSON, HealthIssueKind.DUPLICATE_BOX):
                kind_item.setForeground(QColor("#cf222e"))
            elif it.kind in (HealthIssueKind.IMAGE_ISSUE_FLAG, HealthIssueKind.UNREGISTERED_LABEL):
                kind_item.setForeground(QColor("#9a6700"))
            img_item = QTableWidgetItem(it.image_path.name)
            img_item.setToolTip(str(it.image_path))
            lbl_item = QTableWidgetItem(it.label or "-")
            if it.label:
                lbl_item.setIcon(_swatch_icon(label_color_rgb(it.label)))
            desc_item = QTableWidgetItem(it.summary)
            self.issue_table.setItem(row, 0, kind_item)
            self.issue_table.setItem(row, 1, img_item)
            self.issue_table.setItem(row, 2, lbl_item)
            self.issue_table.setItem(row, 3, desc_item)
        self.jump_issue_btn.setEnabled(bool(filtered))
        self._refresh_llm_buttons()

    def _populate_class_table(self) -> None:
        stats = self._report.class_stats
        self.class_table.setRowCount(len(stats))
        for row, st in enumerate(stats):
            name_item = QTableWidgetItem(_swatch_icon(label_color_rgb(st.label)), st.label)
            cnt_item = QTableWidgetItem(str(st.box_count))
            cnt_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            img_item = QTableWidgetItem(str(st.image_count))
            img_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            pct_item = QTableWidgetItem(f"{st.share_ratio * 100:.1f}%")
            pct_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            tags: list[str] = []
            if st.is_unregistered:
                tags.append("未登记")
            if st.is_underrepresented:
                tags.append("样本偏少")
            status_item = QTableWidgetItem(" · ".join(tags) if tags else "正常")
            if tags:
                status_item.setForeground(QColor("#9a6700"))
            else:
                status_item.setForeground(QColor("#1a7f37"))
            self.class_table.setItem(row, 0, name_item)
            self.class_table.setItem(row, 1, cnt_item)
            self.class_table.setItem(row, 2, img_item)
            self.class_table.setItem(row, 3, pct_item)
            self.class_table.setItem(row, 4, status_item)

        if self._report.zero_count_classes:
            zeros = "、".join(self._report.zero_count_classes)
            self.zero_class_label.setText(f"提示：类别清单中有 {len(self._report.zero_count_classes)} 个零样本类别：{zeros}")
            self.zero_class_label.setVisible(True)
        else:
            self.zero_class_label.setVisible(False)

    def _on_jump_selected_issue(self) -> None:
        row = self.issue_table.currentRow()
        if not (0 <= row < len(self._visible_issues)):
            if self._visible_issues:
                row = 0
            else:
                return
        it = self._visible_issues[row]
        self.jump_to_target.emit(it.image_path, -1 if it.box_index is None else int(it.box_index))

    def _on_jump_class_sample(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._report.class_stats):
            sample = self._report.class_stats[row].sample_image
            if sample is not None:
                self.jump_to_target.emit(sample, -1)

    def _on_rescan(self) -> None:
        if self._scope_options_provider is not None:
            self.sync_scope_options(initial_scope=self.current_scope(), trigger_rescan=False)
        updated = self._call_rescan_provider(self.current_scope())
        if updated is not None:
            self.update_report(updated)

    # ------------------------------------------------------------------
    # LLM 自动修复健康体检问题
    # ------------------------------------------------------------------
    def _on_llm_fix_selected(self) -> None:
        row = self.issue_table.currentRow()
        if not (0 <= row < len(self._visible_issues)):
            if self._visible_issues:
                row = 0
            else:
                return
        target = self._visible_issues[row]
        if target.kind == HealthIssueKind.CORRUPT_JSON:
            QMessageBox.information(
                self,
                "无法自动修复",
                "损坏的 JSON 文件无法直接由 LLM 自动修复，请先定位到对应图片检查或重新标注保存。",
            )
            return
        self.start_llm_fix([target], confirm_large_batch=False)

    def _on_llm_fix_all(self) -> None:
        actionable = self._actionable_issues(self._visible_issues)
        if not actionable:
            QMessageBox.information(self, "提示", "当前问题清单中没有可由 LLM 自动修复的条目。")
            return
        self.start_llm_fix(actionable, confirm_large_batch=True)

    def start_llm_fix(
        self,
        issues: list[HealthIssue],
        *,
        confirm_large_batch: bool = True,
    ) -> bool:
        """启动后台线程调用 LLM 自动修复给定问题列表；成功启动返回 `True`。"""
        if self.llm_fix_worker is not None and self.llm_fix_worker.isRunning():
            return False
        if self._llm_fix_context_provider is None:
            return False
        actionable = self._actionable_issues(issues)
        if not actionable:
            return False

        unique_imgs = {it.image_path.resolve() for it in actionable}
        if confirm_large_batch and len(unique_imgs) >= 20:
            reply = QMessageBox.question(
                self,
                "确认批量 LLM 自动修复",
                f"即将调用 AI 大模型自动修复 {len(actionable)} 条问题（涉及 {len(unique_imgs)} 张图片）。\n"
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

        self.last_llm_fix_result = None
        self.llm_status_frame.setVisible(True)
        self.llm_progress_bar.setRange(0, max(1, len(unique_imgs)))
        self.llm_progress_bar.setValue(0)
        model_name = (cfg.model_name or "LLM").strip()
        self.llm_status_label.setStyleSheet("color: #0550ae; font-size: 12px;")
        self.llm_status_label.setText(
            f"正在使用 {model_name} 自动修复 {len(actionable)} 项问题（涉及 {len(unique_imgs)} 张图）..."
        )

        self.llm_fix_worker = _HealthLlmFixWorker(
            actionable,
            cfg,
            allowed_classes,
            workspace_root=workspace_root,
            doc_override_map=doc_overrides,
            client_override=client_override,
        )
        self.llm_fix_worker.progress.connect(self._on_llm_fix_progress)
        self.llm_fix_worker.finished_result.connect(self._on_llm_fix_finished)
        self.llm_fix_worker.failed.connect(self._on_llm_fix_failed)
        self.llm_fix_worker.finished.connect(self._refresh_llm_buttons)
        self._refresh_llm_buttons()
        self.llm_fix_worker.start()
        self._refresh_llm_buttons()
        return True

    def _on_stop_llm_fix(self) -> None:
        if self.llm_fix_worker is not None and self.llm_fix_worker.isRunning():
            self.llm_fix_worker.cancel()
            self.llm_stop_btn.setEnabled(False)
            self.llm_status_label.setText("正在停止 LLM 自动修复并汇总已完成结果...")

    def _on_llm_fix_progress(self, cur: int, total: int, name: str) -> None:
        self.llm_progress_bar.setRange(0, max(1, total))
        self.llm_progress_bar.setValue(cur)
        self.llm_status_label.setText(f"LLM 自动修复中 ({cur}/{total})：{name}")

    def _on_llm_fix_finished(self, result_obj: Any) -> None:
        if not isinstance(result_obj, BatchAutoFixResult):
            self._refresh_llm_buttons()
            return
        self.last_llm_fix_result = result_obj
        self.llm_progress_bar.setRange(0, max(1, result_obj.total_images))
        self.llm_progress_bar.setValue(len(result_obj.outcomes))

        summary = result_obj.summary_text()
        if result_obj.backup_dir is not None:
            summary += f"（已备份原标注至 {result_obj.backup_dir.name}）"
        color = "#cf222e" if result_obj.total_failed and not result_obj.changed_images else (
            "#1a7f37" if result_obj.changed_images else "#57606a"
        )
        self.llm_status_label.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 500;")
        self.llm_status_label.setText(summary)

        # 通知工作台同步已落盘文件与当前图内存，再自动重扫刷新报告
        self.llm_fix_applied.emit(result_obj)
        self._on_rescan()
        self._refresh_llm_buttons()

    def _on_llm_fix_failed(self, msg: str) -> None:
        self.llm_status_label.setStyleSheet("color: #cf222e; font-size: 12px;")
        self.llm_status_label.setText(msg)
        self._refresh_llm_buttons()
        QMessageBox.warning(self, "LLM 自动修复失败", msg)

    def _stop_and_wait_llm_worker(self) -> None:
        if self.llm_fix_worker is not None and self.llm_fix_worker.isRunning():
            self.llm_fix_worker.cancel()
            self.llm_fix_worker.wait(3000)

    def done(self, result: int) -> None:  # type: ignore[override]
        self._stop_and_wait_llm_worker()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # type: ignore[override]
        self._stop_and_wait_llm_worker()
        super().closeEvent(event)
