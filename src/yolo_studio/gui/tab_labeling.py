"""标签页 2：原生 PyQt6 轻量标注与复核工作台界面。

职责：
    提供面向 YOLO 目标检测（矩形框）与 AI 复核闭环的高性能原生 PyQt6 标注工作台：
    全出血贴边超大交互画布（`R/W` 拖拽或两点画框、`Q` 本地 SAM 2.1 多点正负提示点选成框、`H` 抓手平移、`E` 编辑与 8 控制点精修、
    方向键微调、`Tab` 轮选、`Ctrl+C/V` 跨图粘贴、撤销重做、AI 漏标提醒横幅、切图保持视野与图片内存缓存）、
    超薄单行顶栏（含「打开目录」状态高亮入口、一键收起侧栏 `F9`/`Ctrl+\\` 与专注全画布模式 `F11`）、
    超薄底栏（含视图辅助、缩放与专注模式快捷导航/切类条）、
    以及右侧可一键折叠的现代停靠检查器（最右缘常驻 38 px 实时计数竖轨，支持「单页聚焦高可视列表」与「三段同屏分栏」双态无缝切换，
    涵盖类别管理、当前图目标框与详情及图片列表），
    并与「1. 视频抽帧」「3. 自动智能标注」「4. 数据集准备」实现双向路径与变更信号联动。

运行环境与协作边界：
    运行于 PyQt6 主线程，仅依赖 `PyQt6`、`Pillow` 及 `core.annotation_io`；
    完全不依赖 X-AnyLabeling 或 `PyQt6-WebEngine`。本地 SAM 贴边收框与点选分割按需在后台 `QThread`
    中延迟加载 `core.mllm_reviewer.UltralyticsSamBoxRefiner`（权重与 GPU 偏好统一读取全局 `AppSettingsStore`）
    并遵守 `GpuTaskGuard` 互斥保护；单框局部 AI 精修读取全局 `AppSettingsStore`（右上角「⚙ 设置」）
    并在后台 `QThread` 中仅上传单目标周边局部裁剪图执行，支持取消与 `Ctrl+Z` 撤回。
    保存格式 100% 兼容标准 LabelMe / X-AnyLabeling `.json` 矩形标注协议。
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import inspect
import math
import os
import subprocess
import sys
from threading import Event, Lock
import time
from pathlib import Path
from typing import Any, Callable

from PyQt6.QtCore import (
    QEvent,
    QFileSystemWatcher,
    QModelIndex,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QThread,
    QTimer,
    pyqtSignal as Signal,
)
from PyQt6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QIcon,
    QIntValidator,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from yolo_studio.core.annotation_io import (
    CLASS_COLOR_PRESETS_RGB,
    DISCARDED_SUBDIR_NAME,
    DiscardBatchRecord,
    ImageAnnotationDoc,
    ImageStatusSummary,
    RectAnnotation,
    RestoreBatchResult,
    count_discarded_images,
    default_label_color_rgb,
    discard_images_to_subdir,
    format_rgb_hex,
    has_custom_label_color,
    inspect_image_status,
    is_inside_discarded_dir,
    label_color_rgb,
    load_classes_txt,
    load_image_annotation,
    parse_hex_rgb,
    resolve_annotation_json_path,
    resolve_discarded_dir,
    restore_discarded_batch,
    save_classes_txt,
    save_image_annotation,
    scan_labeling_directory,
    set_custom_label_colors,
)
from yolo_studio.core.label_batch_ops import (
    make_label_backup_dir,
    rename_label_in_json_files,
    scan_label_usage,
)
from yolo_studio.core.dataset_health import DatasetHealthReport, analyze_dataset_health
from yolo_studio.core.issue_autofixer import (
    BatchAutoFixResult,
    autofix_audit_reports_with_mllm,
)
from yolo_studio.core.label_auditor import (
    AuditIssueKind,
    ImageAuditReport,
    LabelAuditResult,
)
from yolo_studio.core.sam_tracker import SamTrackResult
from yolo_studio.core.trainer import DeviceInfo, detect_compute_device
from yolo_studio.gui.annotation_canvas import (
    DEFAULT_BOX_FILL_OPACITY,
    DEFAULT_BOX_STROKE_OPACITY,
    AnnotationCanvasView,
    load_image_pixmap,
)
from yolo_studio.gui.app_settings import (
    WORKBENCH_SIDEBAR_MODE_SPLIT,
    WORKBENCH_SIDEBAR_MODE_TABBED,
    AppPreferences,
    AppSettingsStore,
    build_llm_probe_config,
    format_llm_summary,
    normalize_workbench_sidebar_mode,
    normalize_workbench_sidebar_tab,
    validate_llm_credentials,
)
from yolo_studio.gui.class_picker_dialog import ClassPickerDialog
from yolo_studio.gui.common import GpuTaskGuard, install_combobox_wheel_guard, open_local_path
from yolo_studio.gui.class_rename_dialog import ClassRenameDialog
from yolo_studio.gui.dataset_health_dialog import DatasetHealthDialog
from yolo_studio.gui.label_audit_dialog import LabelAuditDialog
from yolo_studio.gui.sam_track_dialog import SamTrackDialog
from yolo_studio.gui.shortcut_help_dialog import ShortcutHelpDialog

_ADDED_DLL_HANDLES: list[object] = []
_MAX_UNDO_STEPS = 80
_MAX_DISCARD_UNDO_STEPS = 50
_PIXMAP_CACHE_MAX = 8
# 目标框列表项自定义数据角色：用于驱动每行左侧矢量小眼睛图标绘制，避免使用原生复选框
_SHAPE_VISIBLE_ROLE = int(Qt.ItemDataRole.UserRole) + 101
_SHAPE_LOW_CONF_ROLE = int(Qt.ItemDataRole.UserRole) + 102


def ensure_cuda_dll_search_paths() -> None:
    """在 Windows 上将 PyTorch 自带的 CUDA/cuDNN 目录加入 DLL 搜索路径。

    说明：
        在桌面进程提前补充 `torch\\lib` 目录，避免某些扩展库在 `import torch` 前加载 CUDA 运行时失败。
    """
    if os.name != "nt":
        return
    try:
        import importlib.util

        spec = importlib.util.find_spec("torch")
        if spec and spec.origin:
            torch_lib = Path(spec.origin).resolve().parent / "lib"
            if torch_lib.is_dir():
                lib_str = str(torch_lib)
                current_path = os.environ.get("PATH", "")
                if lib_str not in current_path.split(os.pathsep):
                    os.environ["PATH"] = lib_str + os.pathsep + current_path
                if hasattr(os, "add_dll_directory"):
                    _ADDED_DLL_HANDLES.append(os.add_dll_directory(lib_str))
    except Exception:
        pass


class _ElidedStatusLabel(QLabel):
    """按可用宽度自动中部省略长路径文本的状态标签，防止长文件名撑大顶层窗口。

    布局约束：
        固定返回较小的最小宽度提示（`80 px`）并采用 `Ignored` 水平尺寸策略，
        确保窗口尺寸永远由用户控制而非被动态图片路径推宽；完整文本始终保留在 `toolTip()` 中。
    """

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        min_width: int = 80,
    ) -> None:
        super().__init__(parent)
        self._full_text = ""
        self._display_text = ""
        self._fixed_min_w = max(0, int(min_width))
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(self._fixed_min_w)
        self.setText(text)

    def minimumSizeHint(self) -> QSize:  # type: ignore[override]
        hint = super().minimumSizeHint()
        return QSize(self._fixed_min_w, hint.height())

    def sizeHint(self) -> QSize:  # type: ignore[override]
        hint = super().sizeHint()
        return QSize(min(hint.width(), 420), hint.height())

    def full_text(self) -> str:
        return self._full_text

    def setText(self, text: str) -> None:  # type: ignore[override]
        self._full_text = text or ""
        self._display_text = self._full_text
        self.setToolTip(self._full_text)
        self._apply_elided_text()

    def set_display_and_full_text(
        self,
        display_text: str,
        full_text: str,
        *,
        tooltip: str | None = None,
    ) -> None:
        """分别设置窄宽度展示文案与完整路径原文，完整信息始终保留在 `full_text()` 与 `toolTip()`。"""
        self._full_text = full_text or ""
        self._display_text = display_text or self._full_text
        self.setToolTip(tooltip if tooltip is not None else self._full_text)
        self._apply_elided_text()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._apply_elided_text()

    def _apply_elided_text(self) -> None:
        avail = max(40, self.contentsRect().width() - 4)
        elided = self.fontMetrics().elidedText(
            self._display_text, Qt.TextElideMode.ElideMiddle, avail
        )
        super().setText(elided)


class _CompactFooterLabel(QLabel):
    """展示完整底栏状态文案但不随文本长度撑大窗口最小宽度的标签。"""

    def __init__(
        self,
        text: str = "",
        *,
        min_width: int = 40,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._fixed_min_w = max(0, int(min_width))
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def minimumSizeHint(self) -> QSize:  # type: ignore[override]
        hint = super().minimumSizeHint()
        return QSize(min(self._fixed_min_w, hint.width()), hint.height())


class _ClickableFooterLabel(_CompactFooterLabel):
    """支持左键单击弹出快捷菜单的紧凑底栏状态标签（供模式徽章在专注模式下快速切模式）。"""

    clicked = Signal()

    def __init__(
        self,
        text: str = "",
        *,
        min_width: int = 40,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, min_width=min_width, parent=parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class _SegmentedProgressBar(QProgressBar):
    """支持「已完成（绿）/ 待复核（琥珀黄）/ 未标注（灰底）」三段语义着色的细长进度条。

    接口兼容：
        继承原生 `QProgressBar`，完整保留 `setRange` / `setValue` / `value()` / `maximum()` 语义；
        通过 `set_segments(done, review, total)` 驱动视觉分段比例。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._seg_done: int = 0
        self._seg_review: int = 0
        self._seg_total: int = 0
        self.setTextVisible(False)
        self.setFixedHeight(6)

    def set_segments(self, done: int, review: int, total: int) -> None:
        """更新进度条分段数量并同步原生 `range` 与 `value`（供外部进度读取兼容）。"""
        self._seg_total = max(0, int(total))
        self._seg_done = max(0, min(self._seg_total, int(done)))
        self._seg_review = max(0, min(self._seg_total - self._seg_done, int(review)))
        self.setRange(0, max(1, self._seg_total))
        self.setValue(self._seg_done if self._seg_total > 0 else 0)
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        if rect.width() <= 0 or rect.height() <= 0:
            painter.end()
            return
        radius = rect.height() / 2.0
        clip = QPainterPath()
        clip.addRoundedRect(rect, radius, radius)
        painter.setClipPath(clip)
        painter.setPen(Qt.PenStyle.NoPen)

        # 未标注底轨
        painter.fillRect(rect, QColor("#e5e9ef"))
        if self._seg_total > 0:
            w = rect.width()
            done_w = w * (self._seg_done / float(self._seg_total))
            rev_w = w * (self._seg_review / float(self._seg_total))
            if done_w > 0.0:
                painter.fillRect(QRectF(rect.left(), rect.top(), done_w, rect.height()), QColor("#2da44e"))
            if rev_w > 0.0:
                painter.fillRect(
                    QRectF(rect.left() + done_w, rect.top(), rev_w, rect.height()),
                    QColor("#d4a72c"),
                )
        painter.end()


def _make_color_icon(rgb: tuple[int, int, int], size: int = 12) -> QIcon:
    """绘制用于类别/框列表项的圆角色块图标。"""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(*rgb))
    painter.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
    painter.end()
    return QIcon(pix)


def _make_folder_icon(color_hex: str, size: int = 13, dpr: float = 2.0) -> QIcon:
    """绘制高 DPI 抗锯齿的单色细线文件夹图标，用于顶栏「打开目录」入口高亮。"""
    phys = max(16, int(round(size * dpr)))
    pix = QPixmap(phys, phys)
    pix.fill(Qt.GlobalColor.transparent)
    pix.setDevicePixelRatio(dpr)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color_hex), 1.35)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath()
    w = float(size)
    path.moveTo(w * 0.12, w * 0.27)
    path.lineTo(w * 0.42, w * 0.27)
    path.lineTo(w * 0.52, w * 0.39)
    path.lineTo(w * 0.88, w * 0.39)
    path.lineTo(w * 0.88, w * 0.82)
    path.lineTo(w * 0.12, w * 0.82)
    path.closeSubpath()
    painter.drawPath(path)
    painter.end()
    return QIcon(pix)


def _make_status_dot_icon(
    status_key: str, *, verified: bool = False, size: int = 12
) -> QIcon:
    """绘制用于图片文件列表项的彩色状态圆点图标，清晰区分已标/待复核/空图/未标。"""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    cx = size / 2.0
    if status_key == "labeled":
        if verified:
            painter.setPen(QPen(QColor("#2da44e"), 1.2))
            painter.setBrush(QColor("#1a7f37"))
            painter.drawEllipse(QPointF(cx, cx), 4.0, 4.0)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#1a7f37"))
            painter.drawEllipse(QPointF(cx, cx), 3.6, 3.6)
    elif status_key == "review":
        painter.setPen(QPen(QColor("#9a6700"), 1.0))
        painter.setBrush(QColor("#d4a72c"))
        painter.drawEllipse(QPointF(cx, cx), 3.8, 3.8)
    elif status_key == "empty":
        painter.setPen(QPen(QColor("#0969da"), 1.7))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cx), 3.4, 3.4)
    else:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#afb8c1"))
        painter.drawEllipse(QPointF(cx, cx), 2.8, 2.8)
    painter.end()
    return QIcon(pix)


class _EmptyHintListWidget(QListWidget):
    """在列表为空时居中绘制浅灰引导提示的 `QListWidget`，消除大面积空白呆板感。"""

    def __init__(self, empty_text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._empty_text = empty_text

    def set_empty_text(self, text: str) -> None:
        if text != self._empty_text:
            self._empty_text = text
            self.viewport().update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        super().paintEvent(event)
        if self.count() > 0 or not self._empty_text:
            return
        vp = self.viewport()
        painter = QPainter(vp)
        painter.setPen(QColor("#8c959f"))
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)
        rect = QRect(12, 12, max(40, vp.width() - 24), max(24, vp.height() - 24))
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self._empty_text,
        )
        painter.end()


def _draw_eye_icon(
    painter: QPainter,
    rect: QRectF,
    *,
    visible: bool,
    hovered: bool,
    low_conf: bool = False,
) -> None:
    """在指定矩形内绘制居中抗锯齿矢量小眼睛图标（睁眼=显示，斜杠闭眼=隐藏）。"""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    cx = rect.center().x()
    cy = rect.center().y()
    if hovered:
        bg_rect = QRectF(cx - 9.0, cy - 9.0, 18.0, 18.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(9, 105, 218, 30))
        painter.drawRoundedRect(bg_rect, 4.0, 4.0)

    if visible:
        stroke_color = QColor("#0969da") if hovered else QColor("#57606a")
    elif low_conf:
        stroke_color = QColor("#0969da") if hovered else QColor("#b8c1cb")
    else:
        stroke_color = QColor("#0969da") if hovered else QColor("#8c959f")

    # 眼睑杏仁轮廓（上下两条对称二次贝塞尔曲线）
    eye_path = QPainterPath()
    eye_path.moveTo(cx - 6.0, cy)
    eye_path.quadTo(cx, cy - 5.3, cx + 6.0, cy)
    eye_path.quadTo(cx, cy + 5.3, cx - 6.0, cy)
    outline_pen = QPen(stroke_color, 1.35)
    outline_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    outline_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(outline_pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(eye_path)

    if visible:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(stroke_color)
        painter.drawEllipse(QPointF(cx, cy), 2.0, 2.0)
    else:
        # 隐藏态：空心瞳孔叠加利落斜杠
        painter.setPen(QPen(stroke_color, 1.15))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), 1.75, 1.75)
        slash_pen = QPen(stroke_color, 1.5)
        slash_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(slash_pen)
        painter.drawLine(QPointF(cx - 5.0, cy - 4.5), QPointF(cx + 5.0, cy + 4.5))
    painter.restore()


class _ShapeListItemDelegate(QStyledItemDelegate):
    """目标框列表自定义绘制委托：每行左侧固定绘制可点击矢量小眼睛，保留色块与文本显示。"""

    EYE_GUTTER_WIDTH = 26

    def sizeHint(  # type: ignore[override]
        self, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QSize:
        base = super().sizeHint(option, index)
        return QSize(base.width() + self.EYE_GUTTER_WIDTH, max(base.height(), 24))

    def paint(  # type: ignore[override]
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        widget = opt.widget

        is_selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        is_hovered = bool(opt.state & QStyle.StateFlag.State_MouseOver)
        is_active = bool(opt.state & QStyle.StateFlag.State_Active)

        # 1) 自绘高对比选中/悬停圆角底色与左侧蓝条，彻底规避 Win11 原生样式
        #    「浅灰选中底 + 白色 HighlightedText」导致的选中文字隐身问题
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        row_rect = QRectF(opt.rect).adjusted(2.0, 1.0, -2.0, -1.0)
        if is_selected:
            bg_color = QColor("#ddf4ff") if is_active else QColor("#eaf5ff")
            border_color = QColor("#80ccff") if is_active else QColor("#b6e3ff")
            painter.setPen(QPen(border_color, 1.0))
            painter.setBrush(bg_color)
            painter.drawRoundedRect(row_rect, 4.0, 4.0)
            bar_rect = QRectF(
                row_rect.left() + 1.0,
                row_rect.top() + 4.0,
                2.5,
                max(4.0, row_rect.height() - 8.0),
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#0969da"))
            painter.drawRoundedRect(bar_rect, 1.2, 1.2)
        elif is_hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#f3f6f9"))
            painter.drawRoundedRect(row_rect, 4.0, 4.0)
        painter.restore()

        # 2) 左侧固定区域绘制小眼睛图标（睁眼=显示，斜杠闭眼=隐藏）
        vis_val = index.data(_SHAPE_VISIBLE_ROLE)
        is_visible = True if vis_val is None else bool(vis_val)
        is_low_conf = bool(index.data(_SHAPE_LOW_CONF_ROLE))
        eye_hovered = isinstance(widget, _ShapeListWidget) and widget.is_eye_hovered(index.row())
        eye_rect = QRectF(
            float(opt.rect.left() + 5),
            float(opt.rect.top()),
            float(self.EYE_GUTTER_WIDTH - 5),
            float(opt.rect.height()),
        )
        _draw_eye_icon(
            painter,
            eye_rect,
            visible=is_visible,
            hovered=eye_hovered,
            low_conf=is_low_conf,
        )

        # 3) 绘制类别圆角色块与自动省略的框信息文本
        content_left = opt.rect.left() + self.EYE_GUTTER_WIDTH + 2
        if not opt.icon.isNull():
            icon_sz = 12
            icon_y = opt.rect.top() + (opt.rect.height() - icon_sz) // 2
            opt.icon.paint(
                painter,
                QRect(content_left, icon_y, icon_sz, icon_sz),
                Qt.AlignmentFlag.AlignCenter,
            )
            content_left += icon_sz + 5

        text_rect = QRect(
            content_left,
            opt.rect.top(),
            max(10, opt.rect.right() - content_left - 6),
            opt.rect.height(),
        )
        painter.save()
        text_font = QFont(opt.font)
        if is_selected:
            text_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(text_font)
        cg = (
            QPalette.ColorGroup.Normal
            if bool(opt.state & QStyle.StateFlag.State_Enabled)
            else QPalette.ColorGroup.Disabled
        )
        if cg == QPalette.ColorGroup.Normal and not is_active:
            cg = QPalette.ColorGroup.Inactive
        if is_selected:
            text_color = QColor("#57606a") if not is_visible else QColor("#0550ae")
        else:
            fg = index.data(Qt.ItemDataRole.ForegroundRole)
            if isinstance(fg, QBrush):
                text_color = fg.color()
            elif isinstance(fg, QColor):
                text_color = fg
            else:
                text_color = opt.palette.color(cg, QPalette.ColorRole.Text)
        painter.setPen(text_color)
        elided = painter.fontMetrics().elidedText(
            opt.text, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextSingleLine,
            elided,
        )
        painter.restore()


class _ShapeListWidget(_EmptyHintListWidget):
    """带左侧小眼睛热区与行悬停追踪的目标框列表控件。

    职责：
        - 左键单击/双击每行左侧小眼睛区域时仅发射 `eye_clicked(row)` 切换该框显隐，不误触改类弹窗；
        - 实时维护 `hovered_row()`，使鼠标指向列表项时按 `V`/`U` 快捷键可直接隐藏或显示该框。
    """

    eye_clicked = Signal(int)
    EYE_GUTTER_WIDTH = _ShapeListItemDelegate.EYE_GUTTER_WIDTH

    def __init__(self, empty_text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(empty_text, parent)
        self._hovered_row: int = -1
        self._hovered_eye_row: int = -1
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setItemDelegate(_ShapeListItemDelegate(self))

    def eye_rect_for_row(self, row: int) -> QRect:
        """返回指定行在视口坐标系中的小眼睛点击热区矩形；行号无效时返回空矩形。"""
        item = self.item(row)
        if item is None:
            return QRect()
        rect = self.visualItemRect(item)
        return QRect(rect.left(), rect.top(), self.EYE_GUTTER_WIDTH, rect.height())

    def hovered_row(self) -> int:
        """返回鼠标当前悬停在列表中的行号；鼠标不在列表项上时返回 `-1`。"""
        if 0 <= self._hovered_row < self.count():
            return self._hovered_row
        return -1

    def is_eye_hovered(self, row: int) -> bool:
        """判断鼠标当前是否悬停在指定行的小眼睛图标热区内。"""
        return 0 <= row < self.count() and row == self._hovered_eye_row

    def _hit_eye_row(self, vp_pos: QPoint) -> int:
        item = self.itemAt(vp_pos)
        if item is None:
            return -1
        row = self.row(item)
        if row >= 0 and self.eye_rect_for_row(row).contains(vp_pos):
            return row
        return -1

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        pos = event.position().toPoint()
        item = self.itemAt(pos)
        row = self.row(item) if item is not None else -1
        eye_row = row if (row >= 0 and self.eye_rect_for_row(row).contains(pos)) else -1
        if (row, eye_row) != (self._hovered_row, self._hovered_eye_row):
            self._hovered_row = row
            self._hovered_eye_row = eye_row
            self.viewport().setCursor(
                Qt.CursorShape.PointingHandCursor
                if eye_row >= 0
                else Qt.CursorShape.ArrowCursor
            )
            self.viewport().update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:  # type: ignore[override]
        if self._hovered_row != -1 or self._hovered_eye_row != -1:
            self._hovered_row = -1
            self._hovered_eye_row = -1
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            self.viewport().update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            eye_row = self._hit_eye_row(event.position().toPoint())
            if eye_row >= 0:
                self.eye_clicked.emit(eye_row)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            eye_row = self._hit_eye_row(event.position().toPoint())
            if eye_row >= 0:
                self.eye_clicked.emit(eye_row)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)


# 兼容旧名称：统一复用独立的可搜索类别快速选择弹窗
_LabelPickerDialog = ClassPickerDialog


class _IssueNoteDialog(QDialog):
    """当前图片「待确认问题」标记与备注输入弹窗（按 I 呼出，直接回车即标记待确认）。"""

    def __init__(
        self,
        image_name: str,
        *,
        flagged: bool = False,
        note: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"问题标记与备注 — {image_name}")
        self.setMinimumWidth(420)
        self._cleared = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        self.flag_chk = QCheckBox("标记当前图片为「待确认问题」（可在列表中筛选，按 Shift+I 逐张排查）")
        self.flag_chk.setChecked(True)
        lay.addWidget(self.flag_chk)

        self.note_edit = QLineEdit(note)
        self.note_edit.setPlaceholderText("可选：写一句备注，如“右上角目标遮挡不确定类别”（直接回车确认）")
        lay.addWidget(self.note_edit)

        btn_row = QHBoxLayout()
        self.clear_btn = QPushButton("清除问题标记")
        self.clear_btn.setVisible(flagged or bool(note.strip()))
        self.clear_btn.clicked.connect(self._on_clear)
        btn_row.addWidget(self.clear_btn)
        btn_row.addStretch(1)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("保存标记")
        btns.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        btn_row.addWidget(btns)
        lay.addLayout(btn_row)

        self.note_edit.selectAll()
        self.note_edit.setFocus()

    def _on_clear(self) -> None:
        self._cleared = True
        self.flag_chk.setChecked(False)
        self.note_edit.clear()
        self.accept()

    def result_issue(self) -> tuple[bool, str]:
        if self._cleared or not self.flag_chk.isChecked():
            return False, ""
        return True, self.note_edit.text().strip()


def _rect_iou(a: RectAnnotation, b: RectAnnotation) -> float:
    """计算两个轴对齐矩形标注框的交并比 IoU（取值 `0.0 ~ 1.0`），用于复用上帧框时自动去重。"""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.width) * max(0.0, a.height)
    area_b = max(0.0, b.width) * max(0.0, b.height)
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


_SAM_BGR_CACHE_MAX = 2


def _build_sam_image_key(image_path: Path) -> str:
    """按规范化绝对路径、修改时间与文件大小构造 SAM 图像特征缓存键，文件变更时自动失效。"""
    resolved = image_path.resolve()
    try:
        st = resolved.stat()
        return f"{resolved}|{int(st.st_mtime_ns)}|{int(st.st_size)}"
    except OSError:
        return str(resolved)


def _decode_image_bgr_cached(
    image_path: Path,
    image_key: str,
    bgr_cache: OrderedDict[str, Any] | None,
    bgr_lock: Lock | None,
) -> Any:
    """线程安全解码图片为 BGR 数组并按 LRU 缓存近期图片，避免同图连点重复解码大图。"""
    import cv2
    import numpy as np

    if bgr_cache is not None and bgr_lock is not None:
        with bgr_lock:
            cached = bgr_cache.get(image_key)
            if cached is not None:
                bgr_cache.move_to_end(image_key)
                return cached

    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None

    if bgr_cache is not None and bgr_lock is not None:
        with bgr_lock:
            bgr_cache[image_key] = img_bgr
            bgr_cache.move_to_end(image_key)
            while len(bgr_cache) > _SAM_BGR_CACHE_MAX:
                bgr_cache.popitem(last=False)
    return img_bgr


def _get_or_create_sam_refiner(
    model_name: str,
    device: str,
    refiner_cache: dict[tuple[str, str], Any],
    cache_lock: Lock | None,
) -> Any:
    """线程安全地从缓存复用或惰性创建 `UltralyticsSamBoxRefiner` 实例。"""
    from yolo_studio.core.mllm_reviewer import UltralyticsSamBoxRefiner

    cache_key = (model_name, device)
    if cache_lock is None:
        refiner = refiner_cache.get(cache_key)
        if refiner is None:
            refiner = UltralyticsSamBoxRefiner(model_name=model_name, device=device)
            refiner_cache[cache_key] = refiner
        return refiner

    with cache_lock:
        refiner = refiner_cache.get(cache_key)
        if refiner is not None:
            return refiner
    # 将耗时的权重加载放在字典锁外执行，再通过双重检查写回缓存避免阻塞其他读查询
    created = UltralyticsSamBoxRefiner(model_name=model_name, device=device)
    with cache_lock:
        existing = refiner_cache.get(cache_key)
        if existing is not None:
            return existing
        refiner_cache[cache_key] = created
        return created


def _supports_kwarg(fn: Any, param_name: str) -> bool:
    """检测目标可调用对象是否接受指定关键字参数，兼容未升级签名的外部测试替身。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == param_name:
            return True
    return False


class _SamBoxRefineWorker(QThread):
    """在后台线程中使用本地 SAM 2.1 对工作台中的指定框执行像素级轮廓收紧（复用图像特征缓存）。"""

    refined_ready = Signal(str, dict, bool, int)  # 参数：(image_path_str, {box_idx: xyxy}, cache_hit, elapsed_ms)
    failed = Signal(str)

    def __init__(
        self,
        image_path: Path,
        target_boxes: list[tuple[int, RectAnnotation]],
        *,
        image_key: str = "",
        device: str = "0",
        model_name: str = "sam2.1_t.pt",
        refiner_cache: dict[tuple[str, str], Any] | None = None,
        refiner_cache_lock: Lock | None = None,
        bgr_cache: OrderedDict[str, Any] | None = None,
        bgr_cache_lock: Lock | None = None,
    ) -> None:
        super().__init__()
        self.image_path = image_path
        self.image_key = image_key or _build_sam_image_key(image_path)
        self.target_boxes = [(idx, b.clone()) for idx, b in target_boxes]
        self.device = device
        self.model_name = model_name
        self._refiner_cache = refiner_cache if refiner_cache is not None else {}
        self._refiner_cache_lock = refiner_cache_lock
        self._bgr_cache = bgr_cache
        self._bgr_cache_lock = bgr_cache_lock

    def run(self) -> None:
        try:
            from yolo_studio.core.mllm_reviewer import CandidateBox

            t0 = time.perf_counter()
            img_bgr = _decode_image_bgr_cached(
                self.image_path, self.image_key, self._bgr_cache, self._bgr_cache_lock
            )
            if img_bgr is None:
                self.failed.emit(f"无法读取图像像素：{self.image_path.name}")
                return

            refiner = _get_or_create_sam_refiner(
                self.model_name, self.device, self._refiner_cache, self._refiner_cache_lock
            )
            cands = [
                CandidateBox(
                    box_id=idx,
                    label=box.label,
                    x1=box.x1,
                    y1=box.y1,
                    x2=box.x2,
                    y2=box.y2,
                    confidence=box.score,
                )
                for idx, box in self.target_boxes
            ]
            if _supports_kwarg(refiner.refine_boxes, "image_key"):
                refined_map = refiner.refine_boxes(img_bgr, cands, image_key=self.image_key)
            else:
                refined_map = refiner.refine_boxes(img_bgr, cands)
            cache_hit = bool(getattr(refiner, "last_cache_hit", False))
            elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))

            valid: dict[int, tuple[float, float, float, float]] = {}
            for idx, coords in refined_map.items():
                if coords is not None:
                    x1, y1, x2, y2 = coords
                    if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
                        valid[idx] = (float(x1), float(y1), float(x2), float(y2))
            self.refined_ready.emit(str(self.image_path.resolve()), valid, cache_hit, elapsed_ms)
        except Exception as exc:
            self.failed.emit(f"本地 SAM 贴边收紧失败：{exc}")


class _SamPointSegmentWorker(QThread):
    """在后台线程中使用本地 SAM 2.1 按单目标正/负点提示分割轮廓并返回最小外接矩形与轮廓多边形（复用图像特征缓存）。"""

    segment_ready = Signal(int, str, object, object, bool, int)  # 参数：(req_id, image_path_str, xyxy | None, contours, cache_hit, elapsed_ms)
    failed = Signal(int, str)

    def __init__(
        self,
        req_id: int,
        image_path: Path,
        points: list[tuple[float, float, int]],
        *,
        image_key: str = "",
        device: str = "0",
        model_name: str = "sam2.1_t.pt",
        refiner_cache: dict[tuple[str, str], Any] | None = None,
        refiner_cache_lock: Lock | None = None,
        bgr_cache: OrderedDict[str, Any] | None = None,
        bgr_cache_lock: Lock | None = None,
    ) -> None:
        super().__init__()
        self.req_id = int(req_id)
        self.image_path = image_path
        self.image_key = image_key or _build_sam_image_key(image_path)
        self.points = [(float(x), float(y), 1 if int(lbl) == 1 else 0) for x, y, lbl in points]
        self.device = device
        self.model_name = model_name
        self._refiner_cache = refiner_cache if refiner_cache is not None else {}
        self._refiner_cache_lock = refiner_cache_lock
        self._bgr_cache = bgr_cache
        self._bgr_cache_lock = bgr_cache_lock

    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            img_bgr = _decode_image_bgr_cached(
                self.image_path, self.image_key, self._bgr_cache, self._bgr_cache_lock
            )
            if img_bgr is None:
                self.failed.emit(self.req_id, f"无法读取图像像素：{self.image_path.name}")
                return

            refiner = _get_or_create_sam_refiner(
                self.model_name, self.device, self._refiner_cache, self._refiner_cache_lock
            )
            pts_xy = [(x, y) for x, y, _ in self.points]
            pts_lbl = [lbl for _, _, lbl in self.points]
            coords: tuple[float, float, float, float] | None = None
            contours: list[list[tuple[float, float]]] = []
            seg_with_cnt = getattr(refiner, "segment_by_points_with_contours", None)
            if callable(seg_with_cnt):
                if _supports_kwarg(seg_with_cnt, "image_key"):
                    res = seg_with_cnt(img_bgr, pts_xy, pts_lbl, image_key=self.image_key)
                else:
                    res = seg_with_cnt(img_bgr, pts_xy, pts_lbl)
                if res is not None:
                    coords, contours = res
            else:
                if _supports_kwarg(refiner.segment_by_points, "image_key"):
                    coords = refiner.segment_by_points(img_bgr, pts_xy, pts_lbl, image_key=self.image_key)
                else:
                    coords = refiner.segment_by_points(img_bgr, pts_xy, pts_lbl)
            cache_hit = bool(getattr(refiner, "last_cache_hit", False))
            elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
            self.segment_ready.emit(
                self.req_id, str(self.image_path.resolve()), coords, contours, cache_hit, elapsed_ms
            )
        except Exception as exc:
            self.failed.emit(self.req_id, f"本地 SAM 点选分割失败：{exc}")


class _SamHoverPreviewWorker(QThread):
    """在已命中特征缓存前提下，按光标悬停单点执行超轻量 SAM 轮廓预览（绝不触发冷加载或弹窗报错）。"""

    hover_ready = Signal(int, str, object, object)  # 参数：(req_id, image_path_str, xyxy | None, contours)

    def __init__(
        self,
        req_id: int,
        image_path: Path,
        image_key: str,
        hover_xy: tuple[float, float],
        refiner: Any,
        *,
        bgr_cache: OrderedDict[str, Any] | None = None,
        bgr_cache_lock: Lock | None = None,
    ) -> None:
        super().__init__()
        self.req_id = int(req_id)
        self.image_path = image_path
        self.image_key = image_key
        self.hover_xy = (float(hover_xy[0]), float(hover_xy[1]))
        self._refiner = refiner
        self._bgr_cache = bgr_cache
        self._bgr_cache_lock = bgr_cache_lock

    def run(self) -> None:
        try:
            has_fn = getattr(self._refiner, "has_cached_image", None)
            if callable(has_fn) and not has_fn(self.image_key):
                return
            img_bgr = _decode_image_bgr_cached(
                self.image_path, self.image_key, self._bgr_cache, self._bgr_cache_lock
            )
            if img_bgr is None:
                return
            coords: tuple[float, float, float, float] | None = None
            contours: list[list[tuple[float, float]]] = []
            seg_with_cnt = getattr(self._refiner, "segment_by_points_with_contours", None)
            if callable(seg_with_cnt):
                if _supports_kwarg(seg_with_cnt, "image_key"):
                    res = seg_with_cnt(img_bgr, [self.hover_xy], [1], image_key=self.image_key)
                else:
                    res = seg_with_cnt(img_bgr, [self.hover_xy], [1])
                if res is not None:
                    coords, contours = res
            else:
                seg_fn = getattr(self._refiner, "segment_by_points", None)
                if not callable(seg_fn):
                    return
                if _supports_kwarg(seg_fn, "image_key"):
                    coords = seg_fn(img_bgr, [self.hover_xy], [1], image_key=self.image_key)
                else:
                    coords = seg_fn(img_bgr, [self.hover_xy], [1])
            self.hover_ready.emit(self.req_id, str(self.image_path.resolve()), coords, contours)
        except Exception:
            return


class _SamPrecomputeWorker(QThread):
    """在后台线程中为当前查看的图片静默预编码 SAM 2.1 视觉特征，实现点选/收框首击即达。

    安全边界：
        仅在已热激活 SAM 模型后由防抖定时器按需触发；若外部测试替身未实现 `precompute_image`
        或文件读取失败，静默退出且绝不向用户弹窗报错。
    """

    precomputed = Signal(str, str, bool, int)  # 参数：(image_path_str, image_key, encoded_new, elapsed_ms)

    def __init__(
        self,
        image_path: Path,
        image_key: str,
        refiner: Any,
        *,
        bgr_cache: OrderedDict[str, Any] | None = None,
        bgr_cache_lock: Lock | None = None,
    ) -> None:
        super().__init__()
        self.image_path = image_path
        self.image_key = image_key
        self._refiner = refiner
        self._bgr_cache = bgr_cache
        self._bgr_cache_lock = bgr_cache_lock

    def run(self) -> None:
        precompute_fn = getattr(self._refiner, "precompute_image", None)
        if not callable(precompute_fn):
            return
        try:
            has_cached = getattr(self._refiner, "has_cached_image", None)
            if callable(has_cached) and has_cached(self.image_key):
                self.precomputed.emit(str(self.image_path.resolve()), self.image_key, False, 0)
                return

            t0 = time.perf_counter()
            img_bgr = _decode_image_bgr_cached(
                self.image_path, self.image_key, self._bgr_cache, self._bgr_cache_lock
            )
            if img_bgr is None:
                return
            if _supports_kwarg(precompute_fn, "image_key"):
                encoded_new = bool(precompute_fn(img_bgr, image_key=self.image_key))
            else:
                encoded_new = bool(precompute_fn(img_bgr))
            elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
            self.precomputed.emit(
                str(self.image_path.resolve()), self.image_key, encoded_new, elapsed_ms
            )
        except Exception:
            # 预编码属于静默加速任务，异常时不打断正常标注流（前台点击仍会正常报错）
            return


class _SingleBoxLlmFixWorker(QThread):
    """在后台线程中仅裁剪工作台选中的单个目标框局部图送交 LLM 精修尺寸、类别或判定误检。"""

    fix_ready = Signal(str, int, object, object)  # 参数：(image_path_str, box_index, orig_box, SingleBoxFixResult)
    failed = Signal(str)

    def __init__(
        self,
        image_path: Path,
        box_index: int,
        orig_box: RectAnnotation,
        review_config: Any,
        allowed_classes: list[str],
        *,
        client_override: Any | None = None,
    ) -> None:
        super().__init__()
        self.image_path = image_path
        self.box_index = int(box_index)
        self.orig_box = orig_box.clone()
        self.review_config = review_config
        self.allowed_classes = list(allowed_classes)
        self._client_override = client_override
        self._cancel_event = Event()
        self._client_lock = Lock()
        self._active_client: Any | None = None

    def cancel(self) -> None:
        """置位取消标志并关闭在途 LLM HTTP 客户端以立即中断请求（可重复调用）。"""
        self._cancel_event.set()
        with self._client_lock:
            client = self._active_client
        if client is not None:
            from yolo_studio.core.mllm_reviewer import _close_client_safely

            _close_client_safely(client)

    def run(self) -> None:
        client: Any | None = None
        owns_client = self._client_override is None
        try:
            if self._cancel_event.is_set():
                return
            import cv2
            import numpy as np

            from yolo_studio.core.mllm_reviewer import (
                CandidateBox,
                _close_client_safely,
                _format_exception_detail,
                build_mllm_client,
                fix_single_box_with_mllm,
            )

            raw_bytes = np.fromfile(str(self.image_path), dtype=np.uint8)
            img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                if not self._cancel_event.is_set():
                    self.failed.emit(f"无法读取图像像素：{self.image_path.name}")
                return

            if self._cancel_event.is_set():
                return

            client = self._client_override or build_mllm_client(self.review_config)
            with self._client_lock:
                self._active_client = client
            if self._cancel_event.is_set():
                return

            cand = CandidateBox(
                box_id=0,
                label=self.orig_box.label,
                x1=self.orig_box.x1,
                y1=self.orig_box.y1,
                x2=self.orig_box.x2,
                y2=self.orig_box.y2,
                confidence=self.orig_box.score,
                original_label=self.orig_box.label,
            )
            result = fix_single_box_with_mllm(
                img_bgr,
                cand,
                self.review_config,
                allowed_classes=self.allowed_classes,
                client_override=client,
            )
            if not self._cancel_event.is_set():
                self.fix_ready.emit(
                    str(self.image_path.resolve()),
                    self.box_index,
                    self.orig_box.clone(),
                    result,
                )
        except Exception as exc:
            if not self._cancel_event.is_set():
                try:
                    from yolo_studio.core.mllm_reviewer import _format_exception_detail

                    detail = _format_exception_detail(exc)
                except Exception:
                    detail = str(exc)
                self.failed.emit(f"AI 局部精修失败：{detail}")
        finally:
            with self._client_lock:
                self._active_client = None
            if owns_client and client is not None:
                from yolo_studio.core.mllm_reviewer import _close_client_safely

                _close_client_safely(client)


class _WorkbenchAuditLlmFixWorker(QThread):
    """在工作台后台调用多模态 LLM 自动解决单张或整批模型反查异常图。"""

    progress = Signal(int, int, str)
    finished_result = Signal(object, bool)  # (BatchAutoFixResult, single_image_mode)
    failed = Signal(str)

    def __init__(
        self,
        reports: list[ImageAuditReport],
        review_config: Any,
        allowed_classes: list[str],
        *,
        workspace_root: Path | None = None,
        save_to_disk: bool = True,
        single_image_mode: bool = False,
        doc_override_map: dict[Path, ImageAnnotationDoc] | None = None,
        client_override: Any | None = None,
    ) -> None:
        super().__init__()
        self._reports = list(reports)
        self._review_config = review_config
        self._allowed_classes = list(allowed_classes)
        self._workspace_root = workspace_root
        self._save_to_disk = bool(save_to_disk)
        self._single_image_mode = bool(single_image_mode)
        self._doc_override_map = doc_override_map
        self._client_override = client_override
        self._cancel_event = Event()

    def cancel(self) -> None:
        """置位取消标志以安全停止后续图片的 LLM 自动解决（可重复调用）。"""
        self._cancel_event.set()

    def run(self) -> None:
        try:
            result = autofix_audit_reports_with_mllm(
                self._reports,
                self._review_config,
                allowed_classes=self._allowed_classes,
                workspace_root=self._workspace_root,
                save_to_disk=self._save_to_disk,
                doc_override_map=self._doc_override_map,
                client_override=self._client_override,
                progress_callback=lambda cur, total, p: self.progress.emit(cur, total, p.name),
                cancel_event=self._cancel_event,
            )
            self.finished_result.emit(result, self._single_image_mode)
        except Exception as exc:
            if not self._cancel_event.is_set():
                try:
                    from yolo_studio.core.mllm_reviewer import _format_exception_detail

                    detail = _format_exception_detail(exc)
                except Exception:
                    detail = str(exc)
                self.failed.emit(f"LLM 自动解决反查异常失败：{detail}")


class LabelingStudioTab(QWidget):
    """原生 PyQt6 轻量标注与复核工作台标签页（标签页 2）。

    内部状态与资源：
        持有当前目录 `_current_dir`、全量图片清单 `_all_images`、按路径索引的轻量状态表 `_status_map`、
        当前已加载文档 `_doc`、未保存脏标记 `_dirty`、每图撤销/重做栈 `_undo_stack` / `_redo_stack`、
        类别列表 `_classes`、当前默认绘制类别 `_active_label`、可选后台 SAM 收框线程 `sam_worker`
        以及带 `400 ms` 防抖的 `QFileSystemWatcher` 目录监听器。
    """

    send_to_dataset = Signal(str, str)  # 参数：(标注图片目录, classes.txt 路径)
    send_to_review = Signal(str)  # 参数：(图片目录)
    annotations_changed = Signal(str)  # 参数：(发生 .json 写入/修改的目录)
    open_settings_requested = Signal(str)  # 参数：设置弹窗目标分组键（如 "ai" / "local_models"）
    focus_mode_changed = Signal(bool)  # 参数：是否处于专注全画布模式 (F11)

    def __init__(
        self,
        workspace_root: Path,
        parent: QWidget | None = None,
        lazy_mount: bool = False,
        device_info: DeviceInfo | None = None,
        gpu_guard: GpuTaskGuard | None = None,
        settings_store: AppSettingsStore | None = None,
        review_config_provider: Callable[[], Any] | None = None,
        review_guidance_provider: Callable[[], tuple[list[str], str]] | None = None,
    ) -> None:
        super().__init__(parent)
        install_combobox_wheel_guard()
        self.workspace_root = workspace_root
        self._lazy_mount = lazy_mount
        self.device_info = device_info
        self.gpu_guard = gpu_guard
        self.settings_store = (
            settings_store
            if settings_store is not None
            else AppSettingsStore(workspace_root=workspace_root, parent=self)
        )
        self._review_config_provider = review_config_provider
        self._review_guidance_provider = review_guidance_provider

        self._current_dir: Path | None = None
        self._last_classes_file: Path | None = None
        self._all_images: list[Path] = []
        self._filtered_images: list[Path] = []
        self._status_map: dict[Path, ImageStatusSummary] = {}

        self._doc: ImageAnnotationDoc | None = None
        self._dirty: bool = False
        self._undo_stack: list[tuple[list[RectAnnotation], dict[str, Any]]] = []
        self._redo_stack: list[tuple[list[RectAnnotation], dict[str, Any]]] = []
        # 软剔除至 `_discarded/` 隔离区的会话撤销栈（按目录作用域维护，切换目录时清空）与隔离区图片计数缓存
        self._discard_undo_stack: list[DiscardBatchRecord] = []
        self._discarded_count: int = 0

        self._classes: list[str] = []
        self._active_label: str = ""
        # 添加新类别前暂存的自定义颜色（None 表示按类别名自动分配，添加后自动复位）
        self._pending_new_class_color: tuple[int, int, int] | None = None
        set_custom_label_colors(self.settings_store.preferences.workbench_class_colors)
        # 视图态按类别隐藏（跨图保持，切换目录或点「全显」清空）与当前图单框隐藏/锁定索引（切图重置）
        # `_hidden_box_order` / `_hidden_classes_order` 记录隐藏先后顺序（末尾为最近隐藏，供 U 倒序逐个恢复）
        self._hidden_classes: set[str] = set()
        self._hidden_classes_order: list[str] = []
        self._hidden_box_indices: set[int] = set()
        self._hidden_box_order: list[int] = []
        # 顺序隐藏游标与逐框单显（Solo 巡检）状态（均仅作用于当前图，切图自动重置）
        self._last_seq_hide_idx: int | None = None
        self._solo_inspect_index: int | None = None
        self._solo_pre_hidden_order: list[int] | None = None
        self._locked_box_indices: set[int] = set()
        self._syncing_lists: bool = False
        self._suppress_watch_until: float = 0.0

        self.sam_worker: _SamBoxRefineWorker | None = None
        self.sam_point_worker: _SamPointSegmentWorker | None = None
        self.sam_precompute_worker: _SamPrecomputeWorker | None = None
        self.sam_hover_worker: _SamHoverPreviewWorker | None = None
        self.llm_fix_worker: _SingleBoxLlmFixWorker | None = None
        self.audit_llm_worker: _WorkbenchAuditLlmFixWorker | None = None
        self._sam_refiner_cache: dict[tuple[str, str], Any] = {}
        self._sam_refiner_lock = Lock()
        self._sam_bgr_cache: OrderedDict[str, Any] = OrderedDict()
        self._sam_bgr_lock = Lock()
        self._sam_point_req_id: int = 0
        self._sam_hover_req_id: int = 0
        self._sam_hover_user_toggled: bool = False
        self._pending_sam_hover_pos: tuple[float, float] | None = None
        self._last_sam_hover_pos: tuple[float, float] | None = None
        self._pending_sam_point_request: tuple[int, Path, list[tuple[float, float, int]]] | None = None
        self._pending_sam_refine_request: tuple[Path, list[tuple[int, RectAnnotation]]] | None = None
        self._llm_fix_client_override: Any | None = None
        self._audit_weights_path: str = ""
        self._audit_result: LabelAuditResult | None = None
        self._audit_report_map: dict[Path, ImageAuditReport] = {}
        self._audit_predictor_override: Any | None = None
        self._sam_tracker_override: Any | None = None
        # 快捷键速查面板（首次按 ? / F1 时创建并复用）
        self._shortcut_help_dlg: ShortcutHelpDialog | None = None
        # 数据集健康体检非模态面板
        self._health_dialog: DatasetHealthDialog | None = None
        self._scoped_actions: list[QAction] = []
        # 右侧可折叠检查器与专注全画布模式状态（仅控制界面空间布局，不改动任何标注数据）
        _init_layout_prefs = self.settings_store.preferences
        self._sidebar_visible: bool = bool(_init_layout_prefs.workbench_sidebar_visible)
        self._sidebar_mode: str = normalize_workbench_sidebar_mode(
            _init_layout_prefs.workbench_sidebar_mode
        )
        self._active_sidebar_tab: str = normalize_workbench_sidebar_tab(
            _init_layout_prefs.workbench_sidebar_tab
        )
        self._saved_sidebar_width: int = 252
        self._focus_mode: bool = False
        self._focus_prev_sidebar_visible: bool = True
        self._applying_layout_prefs: bool = False
        self._clipboard_boxes: list[RectAnnotation] = []
        self._clipboard_source_image: Path | None = None
        self._pixmap_cache: OrderedDict[tuple[Path, int, int], tuple[QPixmap, int, int]] = OrderedDict()
        self._last_nudge_key: tuple[Path, int] | None = None
        self._last_nudge_ts: float = 0.0

        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(self._on_watched_dir_changed)
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(400)
        self._debounce_timer.timeout.connect(self._emit_annotations_changed)

        # 切图后延迟 220ms 静默预编码当前图 SAM 视觉特征，快速翻图时自动防抖不白白编码
        self._sam_precompute_timer = QTimer(self)
        self._sam_precompute_timer.setSingleShot(True)
        self._sam_precompute_timer.setInterval(220)
        self._sam_precompute_timer.timeout.connect(self._trigger_sam_precompute)

        # SAM 点选模式下鼠标悬停 45ms 防抖后触发轻量轮廓预览（仅在当前图特征已命中缓存时执行）
        self._sam_hover_timer = QTimer(self)
        self._sam_hover_timer.setSingleShot(True)
        self._sam_hover_timer.setInterval(45)
        self._sam_hover_timer.timeout.connect(self._trigger_sam_hover_preview)

        self._init_ui()
        self._init_shortcuts()
        self._set_shortcuts_active(self.isVisible())
        self.settings_store.llm_changed.connect(self._refresh_ai_tooltips)
        self.settings_store.sam_changed.connect(self._on_sam_settings_changed)
        self.settings_store.general_changed.connect(self._on_general_settings_changed)
        self._refresh_ai_tooltips()
        self._refresh_box_opacity_button()
        self._refresh_new_class_color_button()
        self._refresh_active_class_button()
        self._refresh_side_rail_badges()
        self._refresh_action_states()

    # ------------------------------------------------------------------
    # 界面构建
    # ------------------------------------------------------------------
    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        # 全出血紧贴主容器，释放原多层圆角外框浪费的垂直与水平画布像素
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1) 单行紧凑舒展主工具栏（打开目录 + 模式分段胶囊 + 智能修框 + 框操作 + 翻页/通过 + 视图偏好 + 工作流与布局出口）
        self.toolbar_frame = QFrame()
        tools = self.toolbar_frame
        tools.setObjectName("workbenchTools")
        tools.setStyleSheet(
            "QFrame#workbenchTools { background-color: #ffffff; border: none; border-bottom: 1px solid #d8dee4; }"
            "QPushButton { padding: 3px 7px; font-size: 12px; min-height: 20px; min-width: 0px; }"
            "QCheckBox { font-size: 12px; spacing: 4px; }"
            "QPushButton#openDirBtn { background-color: #0969da; border: 1px solid #085ec4; color: #ffffff; font-weight: 600; padding: 3px 8px; }"
            "QPushButton#openDirBtn:hover { background-color: #085ec4; }"
            "QPushButton#openDirBtn[hasDir='true'] { background-color: #eaf5ff; border: 1px solid #79c0ff; color: #0550ae; font-weight: 600; }"
            "QPushButton#openDirBtn[hasDir='true']:hover { background-color: #dbeeff; border-color: #54aeff; }"
            "QPushButton#segEditBtn { border-top-right-radius: 0px; border-bottom-right-radius: 0px; }"
            "QPushButton#segDrawBtn { border-radius: 0px; border-left: none; }"
            "QPushButton#segSamBtn { border-radius: 0px; border-left: none; }"
            "QPushButton#segPanBtn { border-top-left-radius: 0px; border-bottom-left-radius: 0px; border-left: none; }"
            "QPushButton#segEditBtn:checked { background-color: #ddf4ff; border-color: #0969da; color: #0550ae; font-weight: 600; }"
            "QPushButton#segDrawBtn:checked { background-color: #ffebe9; border: 1px solid #cf222e; padding-left: 6px; color: #a40e26; font-weight: 600; }"
            "QPushButton#segSamBtn:checked { background-color: #e6fffa; border: 1px solid #0d9488; padding-left: 6px; color: #115e59; font-weight: 600; }"
            "QPushButton#segPanBtn:checked { background-color: #fff8c5; border: 1px solid #bf8700; padding-left: 6px; color: #7d4e00; font-weight: 600; }"
            "QPushButton#verifyNextBtn { background-color: #eafaf1; border-color: #2da44e; color: #1a7f37; font-weight: 600; }"
            "QPushButton#verifyNextBtn:hover { background-color: #dafbe1; }"
            "QPushButton#verifyNextBtn:disabled { background-color: #f2f2f2; border-color: #d0d7de; color: #999999; }"
            "QPushButton#discardImgBtn { background-color: #fff1f0; border-color: #ffaba8; color: #cf222e; font-weight: 600; }"
            "QPushButton#discardImgBtn:hover { background-color: #ffd7d5; border-color: #ff8182; }"
            "QPushButton#discardImgBtn:disabled { background-color: #f2f2f2; border-color: #d0d7de; color: #999999; }"
            "QPushButton#layoutToggleBtn { padding: 3px 7px; font-size: 12px; color: #57606a; background-color: #f6f8fa; }"
            "QPushButton#layoutToggleBtn:hover { background-color: #eaeef2; color: #24292f; }"
            "QPushButton#layoutToggleBtn:checked { background-color: #eaeef2; border-color: #8c959f; color: #24292f; font-weight: 600; }"
            "QPushButton#accentActionBtn { padding: 3px 8px; font-size: 12px; }"
        )
        t_lay = QHBoxLayout(tools)
        t_lay.setContentsMargins(6, 3, 6, 3)
        t_lay.setSpacing(4)

        self._open_dir_icon_primary = _make_folder_icon("#ffffff", size=13)
        self._open_dir_icon_subtle = _make_folder_icon("#0550ae", size=13)
        self._open_dir_has_dir: bool | None = None
        self.open_dir_btn = QPushButton("打开目录")
        self.open_dir_btn.setObjectName("openDirBtn")
        self.open_dir_btn.setProperty("hasDir", False)
        self.open_dir_btn.setIcon(self._open_dir_icon_primary)
        self.open_dir_btn.setIconSize(QSize(13, 13))
        self.open_dir_btn.setToolTip("打开待标注图片目录（自动递归加载子目录与已有 .json）")

        mode_seg = QWidget()
        mode_seg_lay = QHBoxLayout(mode_seg)
        mode_seg_lay.setContentsMargins(0, 0, 0, 0)
        mode_seg_lay.setSpacing(0)
        self.edit_mode_btn = QPushButton("编辑(E)")
        self.edit_mode_btn.setObjectName("segEditBtn")
        self.edit_mode_btn.setCheckable(True)
        self.edit_mode_btn.setChecked(True)
        self.edit_mode_btn.setToolTip("编辑模式 (E)：点选/移动框、拖拽控制点、方向键微调，拖拽空白处可平移")
        self.draw_mode_btn = QPushButton("画框(R)")
        self.draw_mode_btn.setObjectName("segDrawBtn")
        self.draw_mode_btn.setCheckable(True)
        self.draw_mode_btn.setToolTip("画矩形框模式 (R / W)：支持按住拖拽成框或轻点起点+终点两点画框")
        self.sam_point_mode_btn = QPushButton("点选(Q)")
        self.sam_point_mode_btn.setObjectName("segSamBtn")
        self.sam_point_mode_btn.setCheckable(True)
        self.sam_point_mode_btn.setToolTip(
            "本地 SAM 点选标注模式 (Q)：左键点击漏标目标生成贴边预览框，右键点击武器/特效排除背景，Enter 确认落框，Backspace 撤点，Esc 取消"
        )
        self.pan_mode_btn = QPushButton("抓手(H)")
        self.pan_mode_btn.setObjectName("segPanBtn")
        self.pan_mode_btn.setCheckable(True)
        self.pan_mode_btn.setToolTip("抓手平移模式 (H)：左键直接拖动画布，不误碰目标框（也可随时右键/中键/空格+左键平移）")
        mode_seg_lay.addWidget(self.edit_mode_btn)
        mode_seg_lay.addWidget(self.draw_mode_btn)
        mode_seg_lay.addWidget(self.sam_point_mode_btn)
        mode_seg_lay.addWidget(self.pan_mode_btn)

        self.sam_refine_btn = QPushButton("SAM收框")
        self.sam_refine_btn.setToolTip("调用本地 SAM 2.1 对当前选中框（未选中时对整图全部框）执行像素级轮廓贴边收紧")
        self.llm_fix_btn = QPushButton("AI修框(G)")
        self.llm_fix_btn.setToolTip(
            "使用全局 AI 模型（右上角「⚙ 设置」）与辅助判定规则对当前选中框做局部放大精修（自动修正尺寸、类别或误检，极省 Token；快捷键 G）"
        )

        self.dup_box_btn = QPushButton("复制")
        self.dup_box_btn.setToolTip("复制当前选中框 (Ctrl+D)")
        self.del_box_btn = QPushButton("删除")
        self.del_box_btn.setToolTip("删除当前选中框 (Del / Backspace)")
        self.undo_btn = QPushButton("撤销")
        self.undo_btn.setToolTip("撤销上一步修改 (Ctrl+Z)")
        self.redo_btn = QPushButton("重做")
        self.redo_btn.setToolTip("重做修改 (Ctrl+Y)")

        self.prev_img_btn = QPushButton("◀")
        self.prev_img_btn.setFixedWidth(26)
        self.prev_img_btn.setToolTip("上一张图片 (A)")
        self.next_img_btn = QPushButton("▶")
        self.next_img_btn.setFixedWidth(26)
        self.next_img_btn.setToolTip("下一张图片 (D)")
        self.save_btn = QPushButton("保存")
        self.save_btn.setToolTip("立即保存当前图片标注到同名 .json (Ctrl+S)")
        self.verify_next_btn = QPushButton("✓ 通过(F)")
        self.verify_next_btn.setObjectName("verifyNextBtn")
        self.verify_next_btn.setToolTip("标记当前图已人工复核（0 框时保存为显式空图负样本）、清除漏标提醒并自动切换下一张 (F)")
        self.discard_img_btn = QPushButton("剔除")
        self.discard_img_btn.setObjectName("discardImgBtn")
        self.discard_img_btn.setToolTip(
            f"将当前图（或右侧列表多选图片）及同名 .json 移入 {DISCARDED_SUBDIR_NAME}/ 隔离区，下游自动忽略；Ctrl+Alt+Z 可撤销 (Ctrl+Del)"
        )

        self.keep_view_chk = QCheckBox("保持视野")
        self.keep_view_chk.setChecked(False)
        self.keep_view_chk.setToolTip("切图时保留当前的缩放倍率与局部观察位置（适合固定机位连续帧局部精修）")
        self.show_labels_chk = QCheckBox("标签")
        self.show_labels_chk.setChecked(True)
        self.show_labels_chk.setToolTip("显示/隐藏目标框类别与置信度角标 (快捷键 L)")
        self.auto_save_chk = QCheckBox("自动保存")
        self.auto_save_chk.setChecked(True)
        self.auto_save_chk.setToolTip("切图或退出前自动保存已修改的 .json 标注")

        self.to_review_btn = QPushButton("→智能标注")
        self.to_review_btn.setToolTip("将当前图片目录发送到「3. 自动智能标注」")
        self.to_dataset_btn = QPushButton("→数据集")
        self.to_dataset_btn.setObjectName("accentActionBtn")
        self.to_dataset_btn.setToolTip("将当前图片目录与类别清单发送到「4. 数据集准备」")

        self.focus_mode_btn = QPushButton("专注(F11)")
        self.focus_mode_btn.setObjectName("layoutToggleBtn")
        self.focus_mode_btn.setCheckable(True)
        self.focus_mode_btn.setToolTip(
            "专注全画布模式 (F11)：隐藏顶部标签栏与主工具栏并收起右侧抽屉，最大化画布视野；再按 F11 或点底栏/右轨按钮退出"
        )
        self.toggle_sidebar_btn = QPushButton("侧栏(F9)")
        self.toggle_sidebar_btn.setObjectName("layoutToggleBtn")
        self.toggle_sidebar_btn.setCheckable(True)
        self.toggle_sidebar_btn.setChecked(self._sidebar_visible)
        self.toggle_sidebar_btn.setToolTip("展开或收起右侧检查器面板 (F9 / Ctrl+\\)")

        for w in (
            self.open_dir_btn,
            self.edit_mode_btn,
            self.draw_mode_btn,
            self.sam_point_mode_btn,
            self.pan_mode_btn,
            self.sam_refine_btn,
            self.llm_fix_btn,
            self.dup_box_btn,
            self.del_box_btn,
            self.undo_btn,
            self.redo_btn,
            self.prev_img_btn,
            self.next_img_btn,
            self.save_btn,
            self.verify_next_btn,
            self.discard_img_btn,
            self.keep_view_chk,
            self.show_labels_chk,
            self.auto_save_chk,
            self.to_review_btn,
            self.to_dataset_btn,
            self.focus_mode_btn,
            self.toggle_sidebar_btn,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        def _add_toolbar_sep() -> None:
            t_lay.addSpacing(2)
            t_lay.addWidget(self._make_vsep())
            t_lay.addSpacing(2)

        t_lay.addWidget(self.open_dir_btn)
        _add_toolbar_sep()
        t_lay.addWidget(mode_seg)
        _add_toolbar_sep()
        t_lay.addWidget(self.sam_refine_btn)
        t_lay.addWidget(self.llm_fix_btn)
        _add_toolbar_sep()
        t_lay.addWidget(self.dup_box_btn)
        t_lay.addWidget(self.del_box_btn)
        t_lay.addWidget(self.undo_btn)
        t_lay.addWidget(self.redo_btn)
        _add_toolbar_sep()
        t_lay.addWidget(self.prev_img_btn)
        t_lay.addWidget(self.next_img_btn)
        t_lay.addWidget(self.save_btn)
        t_lay.addWidget(self.verify_next_btn)
        t_lay.addWidget(self.discard_img_btn)
        _add_toolbar_sep()
        t_lay.addWidget(self.keep_view_chk)
        t_lay.addSpacing(4)
        t_lay.addWidget(self.show_labels_chk)
        t_lay.addSpacing(4)
        t_lay.addWidget(self.auto_save_chk)
        t_lay.addStretch(1)
        t_lay.addWidget(self.to_review_btn)
        t_lay.addWidget(self.to_dataset_btn)
        _add_toolbar_sep()
        t_lay.addWidget(self.focus_mode_btn)
        t_lay.addWidget(self.toggle_sidebar_btn)
        root.addWidget(tools)

        # 2) 主体区域：左侧全出血超大画布 + 可折叠双态右侧检查器抽屉 + 右缘 34px 竖向活动切换条
        body_container = QWidget()
        body_lay = QHBoxLayout(body_container)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(4)

        # --- 左栏：按需提醒横幅 + 全出血核心画布 + 超薄底部控制条 ---
        center_panel = QWidget()
        center_lay = QVBoxLayout(center_panel)
        center_lay.setContentsMargins(0, 0, 0, 0)
        center_lay.setSpacing(0)

        self.review_banner = QFrame()
        self.review_banner.setStyleSheet(
            "QFrame { background-color: #fff8c5; border: none; border-bottom: 1px solid #d4a72c; }"
        )
        banner_lay = QHBoxLayout(self.review_banner)
        banner_lay.setContentsMargins(8, 3, 8, 3)
        banner_lay.setSpacing(6)
        self.review_banner_label = QLabel("")
        self.review_banner_label.setWordWrap(True)
        self.review_banner_label.setStyleSheet("border: none; color: #6f4e00; font-weight: 500; font-size: 12px;")
        self.edit_issue_btn = QPushButton("备注(I)")
        self.edit_issue_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.edit_issue_btn.setStyleSheet("padding: 2px 8px; font-size: 12px;")
        self.edit_issue_btn.setToolTip("编辑当前图的问题标记与备注 (快捷键 I)")
        self.next_issue_banner_btn = QPushButton("下问题")
        self.next_issue_banner_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.next_issue_banner_btn.setStyleSheet("padding: 2px 8px; font-size: 12px;")
        self.next_issue_banner_btn.setToolTip("跳转到下一张带问题标记或待复核的图片 (快捷键 Shift+I)")
        self.clear_hint_btn = QPushButton("已核查，清除提醒")
        self.clear_hint_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_hint_btn.setStyleSheet("padding: 2px 8px; font-size: 12px;")
        banner_lay.addWidget(self.review_banner_label, 1)
        banner_lay.addWidget(self.edit_issue_btn)
        banner_lay.addWidget(self.next_issue_banner_btn)
        banner_lay.addWidget(self.clear_hint_btn)
        self.review_banner.setVisible(False)
        center_lay.addWidget(self.review_banner)

        self.audit_banner = QFrame()
        self.audit_banner.setStyleSheet(
            "QFrame { background-color: #faf5ff; border: none; border-bottom: 1px solid #c084fc; }"
        )
        audit_b_lay = QHBoxLayout(self.audit_banner)
        audit_b_lay.setContentsMargins(8, 3, 8, 3)
        audit_b_lay.setSpacing(6)
        self.audit_banner_label = QLabel("")
        self.audit_banner_label.setWordWrap(True)
        self.audit_banner_label.setStyleSheet(
            "border: none; color: #6b21a8; font-weight: 500; font-size: 12px;"
        )
        self.audit_overlay_chk = QCheckBox("显示预测框")
        self.audit_overlay_chk.setChecked(True)
        self.audit_overlay_chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.audit_overlay_chk.setStyleSheet("font-size: 12px; color: #581c87;")
        self.audit_llm_fix_img_btn = QPushButton("LLM 解决此图")
        self.audit_llm_fix_img_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.audit_llm_fix_img_btn.setToolTip(
            "使用全局配置的 AI 大模型核验并自动解决当前图的所有反查异常（支持 Ctrl+Z 一步撤回）"
        )
        self.audit_llm_fix_img_btn.setStyleSheet(
            "padding: 2px 8px; font-size: 12px; color: #581c87; border-color: #c084fc; background-color: #f3e8ff; font-weight: 500;"
        )
        self.audit_accept_missing_btn = QPushButton("采纳漏标")
        self.audit_accept_missing_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.audit_accept_missing_btn.setStyleSheet("padding: 2px 8px; font-size: 12px;")
        self.audit_dismiss_img_btn = QPushButton("忽略此图")
        self.audit_dismiss_img_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.audit_dismiss_img_btn.setStyleSheet("padding: 2px 8px; font-size: 12px;")
        audit_b_lay.addWidget(self.audit_banner_label, 1)
        audit_b_lay.addWidget(self.audit_overlay_chk)
        audit_b_lay.addWidget(self.audit_llm_fix_img_btn)
        audit_b_lay.addWidget(self.audit_accept_missing_btn)
        audit_b_lay.addWidget(self.audit_dismiss_img_btn)
        self.audit_banner.setVisible(False)
        center_lay.addWidget(self.audit_banner)

        self.canvas = AnnotationCanvasView()
        # 启动即按全局设置应用准星样式、标签样式、画框行为与透明度，后续变更由 `general_changed` 信号同步
        _init_prefs = self.settings_store.preferences
        self._exit_draw_after_box: bool = bool(_init_prefs.workbench_exit_draw_after_box)
        self.canvas.set_label_font_size(_init_prefs.workbench_label_font_size)
        self.canvas.set_label_position(_init_prefs.workbench_label_position)
        self.canvas.set_crosshair_color(_init_prefs.workbench_crosshair_color)
        self.canvas.set_crosshair_style(
            dashed=_init_prefs.workbench_crosshair_dashed, halo=_init_prefs.workbench_crosshair_halo
        )
        self.canvas.set_crosshair_dash(_init_prefs.workbench_crosshair_dash)
        self.canvas.set_box_opacity(
            fill=_init_prefs.workbench_box_fill_opacity,
            stroke=_init_prefs.workbench_box_stroke_opacity,
        )
        center_lay.addWidget(self.canvas, 1)

        self.footer_frame = QFrame()
        footer = self.footer_frame
        footer.setObjectName("workbenchFooter")
        footer.setStyleSheet(
            "QFrame#workbenchFooter { background-color: #f6f8fa; border: none; border-top: 1px solid #d8dee4; }"
            "QLabel { border: none; color: #57606a; font-size: 11px; }"
            "QPushButton { padding: 1px 4px; font-size: 11px; min-height: 19px; min-width: 0px; }"
            "QPushButton#footerToggleBtn:checked { background-color: #ddf4ff; border-color: #0969da; color: #0550ae; font-weight: 600; }"
            "QPushButton#footerEnhanceBtn:checked { background-color: #fff8c5; border-color: #bf8700; color: #7d4e00; font-weight: 600; }"
            "QPushButton#focusClassBtn { background-color: #ffffff; border: 1px solid #d0d7de; color: #24292f; font-weight: 600; padding: 1px 6px; }"
            "QPushButton#focusVerifyBtn { background-color: #eafaf1; border: 1px solid #2da44e; color: #1a7f37; font-weight: 600; }"
            "QPushButton#focusVerifyBtn:hover { background-color: #dafbe1; }"
            "QPushButton#focusDiscardBtn { background-color: #fff1f0; border: 1px solid #ffaba8; color: #cf222e; font-weight: 600; }"
            "QPushButton#focusDiscardBtn:hover { background-color: #ffd7d5; }"
            "QPushButton#focusExitBtn { background-color: #ddf4ff; border: 1px solid #0969da; color: #0550ae; font-weight: 600; }"
            "QPushButton#focusExitBtn:hover { background-color: #cce8ff; }"
        )
        f_lay = QHBoxLayout(footer)
        f_lay.setContentsMargins(6, 2, 6, 2)
        f_lay.setSpacing(3)
        self.mode_badge_label = _ClickableFooterLabel("模式: 编辑", min_width=44)
        self.mode_badge_label.setToolTip("点击快速切换交互模式（编辑 E / 画框 R / 点选 Q / 抓手 H）")
        self.mode_badge_label.setStyleSheet("border: none; color: #0969da; font-weight: 600; font-size: 11px;")
        self.footer_progress_label = _ClickableFooterLabel("", min_width=0)
        self.footer_progress_label.setTextFormat(Qt.TextFormat.RichText)
        self.footer_progress_label.setStyleSheet(
            "border: none; border-left: 1px solid #d0d7de; border-right: 1px solid #d0d7de; "
            "padding: 0px 6px; color: #57606a; font-size: 11px;"
        )
        self.footer_progress_label.setToolTip("目录标注总进度（点击展开右侧图片列表面板）")
        self.footer_progress_label.setVisible(False)
        self.img_info_label = _CompactFooterLabel("分辨率: -", min_width=0)
        self.img_info_label.setTextFormat(Qt.TextFormat.RichText)
        self.cursor_info_label = _CompactFooterLabel("坐标: -", min_width=0)
        self.hint_info_label = _ElidedStatusLabel(
            "滚轮缩放 · 拖空白/右键/空格平移 · V隐/U显 · F9侧栏 · F11专注 · ?快捷键",
            min_width=0,
        )
        self.hint_info_label.setStyleSheet("border: none; color: #8c959f; font-size: 11px;")
        self.zoom_info_label = QLabel("缩放: 100%", self)
        self.zoom_info_label.setVisible(False)
        self.save_state_label = _CompactFooterLabel("", min_width=0)

        # 专注全画布模式 (F11) 下在底栏自动浮现的紧凑导航/切类/通过/退出控制组
        self.focus_footer_bar = QWidget()
        ff_lay = QHBoxLayout(self.focus_footer_bar)
        ff_lay.setContentsMargins(0, 0, 0, 0)
        ff_lay.setSpacing(3)
        self.focus_class_btn = QPushButton("类别 ▾")
        self.focus_class_btn.setObjectName("focusClassBtn")
        self.focus_class_btn.setMaximumWidth(116)
        self.focus_class_btn.setToolTip("当前绘制类别（点击快速切换；也可按数字键 1-9 或 C）")
        self.focus_prev_btn = QPushButton("◀")
        self.focus_prev_btn.setFixedWidth(22)
        self.focus_prev_btn.setToolTip("上一张图片 (A)")
        self.focus_progress_label = _CompactFooterLabel("0/0", min_width=28)
        self.focus_progress_label.setStyleSheet("border: none; color: #24292f; font-weight: 600; font-size: 11px;")
        self.focus_next_btn = QPushButton("▶")
        self.focus_next_btn.setFixedWidth(22)
        self.focus_next_btn.setToolTip("下一张图片 (D)")
        self.focus_verify_btn = QPushButton("✓通过(F)")
        self.focus_verify_btn.setObjectName("focusVerifyBtn")
        self.focus_verify_btn.setToolTip("确认通过当前图并切换下一张 (F)")
        self.focus_discard_btn = QPushButton("剔除")
        self.focus_discard_btn.setObjectName("focusDiscardBtn")
        self.focus_discard_btn.setToolTip(
            f"将当前图移入 {DISCARDED_SUBDIR_NAME}/ 隔离区并切换下一张 (Ctrl+Del)；Ctrl+Alt+Z 可撤销"
        )
        self.focus_exit_btn = QPushButton("退出专注(F11)")
        self.focus_exit_btn.setObjectName("focusExitBtn")
        self.focus_exit_btn.setToolTip("退出专注全画布模式，恢复顶部工作流标签栏与主工具栏 (F11)")
        for fw in (
            self.focus_class_btn,
            self.focus_prev_btn,
            self.focus_next_btn,
            self.focus_verify_btn,
            self.focus_discard_btn,
            self.focus_exit_btn,
        ):
            fw.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        ff_lay.addWidget(self.focus_class_btn)
        ff_lay.addWidget(self.focus_prev_btn)
        ff_lay.addWidget(self.focus_progress_label)
        ff_lay.addWidget(self.focus_next_btn)
        ff_lay.addWidget(self.focus_verify_btn)
        ff_lay.addWidget(self.focus_discard_btn)
        ff_lay.addWidget(self.focus_exit_btn)
        self.focus_footer_bar.setVisible(False)

        self.sam_hover_preview_chk = QCheckBox("悬停预览")
        self.sam_hover_preview_chk.setChecked(
            bool(self.device_info is not None and self.device_info.cuda_available)
        )
        self.sam_hover_preview_chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sam_hover_preview_chk.setStyleSheet("font-size: 11px; color: #0f766e;")
        self.sam_hover_preview_chk.setToolTip(
            "SAM 点选模式 (Q) 下，当前图特征已预热时鼠标滑过物体实时预览半透明轮廓与外接框（GPU 默认开启）"
        )
        self.sam_hover_preview_chk.setVisible(False)

        self.crosshair_btn = QPushButton("准星(X)")
        self.crosshair_btn.setObjectName("footerToggleBtn")
        self.crosshair_btn.setCheckable(True)
        self.crosshair_btn.setToolTip("全模式常显中心留空的细十字准星，方便编辑对齐边缘；样式可在「⚙ 设置 → 通用设置」中调整 (快捷键 X)")

        self.shortcut_help_btn = QPushButton("?")
        self.shortcut_help_btn.setFixedWidth(22)
        self.shortcut_help_btn.setToolTip("打开工作台快捷键速查面板 (? / F1)")

        enhance_grp = QWidget()
        enhance_lay = QHBoxLayout(enhance_grp)
        enhance_lay.setContentsMargins(0, 0, 0, 0)
        enhance_lay.setSpacing(0)
        self.view_enhance_btn = QPushButton("增亮(B)")
        self.view_enhance_btn.setObjectName("footerEnhanceBtn")
        self.view_enhance_btn.setCheckable(True)
        self.view_enhance_btn.setStyleSheet("border-top-right-radius: 0px; border-bottom-right-radius: 0px;")
        self.view_enhance_btn.setToolTip(
            "一键开关暗部/对比度临时视图增强（仅影响画布显示，绝不修改磁盘原图；快捷键 B）"
        )
        self.view_enhance_menu_btn = QPushButton("▾")
        self.view_enhance_menu_btn.setFixedWidth(18)
        self.view_enhance_menu_btn.setStyleSheet(
            "border-top-left-radius: 0px; border-bottom-left-radius: 0px; border-left: none; padding: 1px 2px;"
        )
        self.view_enhance_menu_btn.setToolTip("调节临时视图增强参数（暗部 Gamma / 对比度 / 亮度）或切换预设")
        enhance_lay.addWidget(self.view_enhance_btn)
        enhance_lay.addWidget(self.view_enhance_menu_btn)

        self.box_opacity_btn = QPushButton("透明 ▾")
        self.box_opacity_btn.setObjectName("footerToggleBtn")
        self.box_opacity_btn.setCheckable(True)
        self.box_opacity_btn.setToolTip(
            "调节目标框填充与描边不透明度，或一键切换「仅描边」以看清密集细节"
        )
        self.onion_skin_btn = QPushButton("上帧(O)")
        self.onion_skin_btn.setObjectName("footerToggleBtn")
        self.onion_skin_btn.setCheckable(True)
        self.onion_skin_btn.setToolTip(
            "以淡色虚影叠加显示上一张图片的目标框（洋葱皮参考，不参与选中与保存；快捷键 O）"
        )
        self.loupe_btn = QPushButton("放大(M)")
        self.loupe_btn.setObjectName("footerToggleBtn")
        self.loupe_btn.setCheckable(True)
        self.loupe_btn.setToolTip(
            "开启光标局部 3.5× 像素放大镜，低倍率浏览整图时也可精准贴边拖角点 (快捷键 M)"
        )

        self.zoom_out_btn = QPushButton("−")
        self.zoom_out_btn.setFixedWidth(22)
        self.zoom_out_btn.setToolTip("缩小画布 (- / Ctrl+-)")
        self.zoom_menu_btn = QPushButton("100% ▾")
        self.zoom_menu_btn.setToolTip("点击选择预设缩放倍率")
        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setFixedWidth(22)
        self.zoom_in_btn.setToolTip("放大画布 (+ / Ctrl+=)")
        self.fit_btn = QPushButton("适应(0)")
        self.fit_btn.setToolTip("将整张图片居中适配到画布可视区域 (0 / Ctrl+0 / 双击空白)")
        self.zoom_100_btn = QPushButton("1:1")
        self.zoom_100_btn.setToolTip("切换至 100% 原始像素比例 (Ctrl+1)")
        for zb in (
            self.crosshair_btn,
            self.box_opacity_btn,
            self.onion_skin_btn,
            self.loupe_btn,
            self.shortcut_help_btn,
            self.view_enhance_btn,
            self.view_enhance_menu_btn,
            self.zoom_out_btn,
            self.zoom_menu_btn,
            self.zoom_in_btn,
            self.fit_btn,
            self.zoom_100_btn,
        ):
            zb.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        f_lay.addWidget(self.mode_badge_label)
        f_lay.addWidget(self.footer_progress_label)
        f_lay.addWidget(self.img_info_label)
        f_lay.addWidget(self.cursor_info_label)
        f_lay.addWidget(self.hint_info_label, 1)
        self._focus_footer_spacer = QWidget()
        self._focus_footer_spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        self._focus_footer_spacer.setVisible(False)
        f_lay.addWidget(self._focus_footer_spacer, 1)
        f_lay.addWidget(self.save_state_label)
        f_lay.addWidget(self.focus_footer_bar)
        f_lay.addWidget(self._make_vsep())
        f_lay.addWidget(self.sam_hover_preview_chk)
        f_lay.addWidget(self.crosshair_btn)
        f_lay.addWidget(enhance_grp)
        f_lay.addWidget(self.box_opacity_btn)
        f_lay.addWidget(self.onion_skin_btn)
        f_lay.addWidget(self.loupe_btn)
        f_lay.addWidget(self._make_vsep())
        f_lay.addWidget(self.zoom_out_btn)
        f_lay.addWidget(self.zoom_menu_btn)
        f_lay.addWidget(self.zoom_in_btn)
        f_lay.addWidget(self.fit_btn)
        f_lay.addWidget(self.zoom_100_btn)
        f_lay.addWidget(self._make_vsep())
        f_lay.addWidget(self.shortcut_help_btn)
        center_lay.addWidget(footer)
        self.main_splitter.addWidget(center_panel)

        # --- 右侧可折叠双态检查器抽屉（单页聚焦模式 / 三段同屏分栏模式） ---
        self.side_drawer = QFrame()
        self.side_drawer.setObjectName("sideDrawer")
        self.side_drawer.setMinimumWidth(244)
        self.side_drawer.setMaximumWidth(440)
        self.side_drawer.setStyleSheet(
            "QFrame#sideDrawer { background-color: #ffffff; border: none; border-left: 1px solid #d8dee4; }"
            "QFrame#sideCard { background-color: #ffffff; border: none; }"
            "QFrame#sideCard[splitCard='true'] { border-bottom: 1px solid #d8dee4; }"
        )
        right_outer = QVBoxLayout(self.side_drawer)
        right_outer.setContentsMargins(0, 0, 0, 0)
        right_outer.setSpacing(0)

        self._side_mode_stack = QStackedWidget()
        self._tabbed_side_stack = QStackedWidget()
        self._tab_slots: dict[str, tuple[QWidget, QVBoxLayout]] = {}
        for slot_key in ("classes", "objects", "files"):
            slot_widget = QWidget()
            slot_lay = QVBoxLayout(slot_widget)
            slot_lay.setContentsMargins(0, 0, 0, 0)
            slot_lay.setSpacing(0)
            self._tab_slots[slot_key] = (slot_widget, slot_lay)
            self._tabbed_side_stack.addWidget(slot_widget)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setChildrenCollapsible(False)
        self.right_splitter.setHandleWidth(4)

        self._side_mode_stack.addWidget(self._tabbed_side_stack)
        self._side_mode_stack.addWidget(self.right_splitter)

        # 卡片 1：类别清单（导入/保存/添加/右键重命名与移除）
        self._cls_card = QFrame()
        cls_card = self._cls_card
        cls_card.setObjectName("sideCard")
        cls_lay = QVBoxLayout(cls_card)
        cls_lay.setContentsMargins(7, 5, 7, 5)
        cls_lay.setSpacing(4)

        cls_hdr = QHBoxLayout()
        cls_hdr.setSpacing(4)
        cls_title = QLabel("类别清单 (1-9)")
        cls_title.setStyleSheet("font-weight: 600; color: #24292f;")
        self.show_all_classes_btn = QPushButton("全显")
        self.show_all_classes_btn.setToolTip("显示所有已隐藏的类别")
        self.show_all_classes_btn.setStyleSheet(
            "padding: 2px 6px; font-size: 11px; color: #0969da; border-color: #54aeff; background: #ddf4ff;"
        )
        self.show_all_classes_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.show_all_classes_btn.setVisible(False)
        self.load_classes_btn = QPushButton("导入")
        self.load_classes_btn.setToolTip("导入外部 classes.txt 类别清单...")
        self.save_classes_btn = QPushButton("保存")
        self.save_classes_btn.setToolTip("导出保存为 classes.txt...")
        for btn in (self.load_classes_btn, self.save_classes_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        cls_hdr.addWidget(cls_title)
        cls_hdr.addStretch(1)
        cls_hdr.addWidget(self.show_all_classes_btn)
        cls_hdr.addWidget(self.load_classes_btn)
        cls_hdr.addWidget(self.save_classes_btn)
        cls_lay.addLayout(cls_hdr)

        add_cls_row = QHBoxLayout()
        add_cls_row.setSpacing(4)
        self.new_class_edit = QLineEdit()
        self.new_class_edit.setPlaceholderText("输入新类别名称后回车...")
        self.new_class_edit.setStyleSheet("font-size: 12px; padding: 2px 6px; min-height: 20px;")
        self.new_class_color_btn = QPushButton()
        self.new_class_color_btn.setFixedSize(24, 24)
        self.new_class_color_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.new_class_color_btn.setToolTip("选择新类别颜色（默认自动分配，点击可自选或打开取色器）")
        self.add_class_btn = QPushButton("+ 添加")
        self.add_class_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add_class_btn.setStyleSheet("padding: 2px 7px; font-size: 11px; min-height: 20px;")
        add_cls_row.addWidget(self.new_class_edit, 1)
        add_cls_row.addWidget(self.new_class_color_btn)
        add_cls_row.addWidget(self.add_class_btn)
        cls_lay.addLayout(add_cls_row)

        cls_opt_row = QHBoxLayout()
        cls_opt_row.setContentsMargins(0, 0, 0, 0)
        cls_opt_row.setSpacing(4)
        self.prompt_label_after_draw_chk = QCheckBox("画完自动搜类")
        self.prompt_label_after_draw_chk.setChecked(bool(_init_prefs.workbench_prompt_label_after_draw))
        self.prompt_label_after_draw_chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.prompt_label_after_draw_chk.setStyleSheet("font-size: 11px; color: #57606a;")
        self.prompt_label_after_draw_chk.setToolTip(
            "勾选后，每次画框或 SAM 确认落框时自动弹出可搜索类别选择器；平时也可按 C 随时快速搜类/改类"
        )
        self.quick_pick_class_btn = QPushButton("搜类(C)")
        self.quick_pick_class_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.quick_pick_class_btn.setStyleSheet("padding: 1px 6px; font-size: 11px;")
        self.quick_pick_class_btn.setToolTip(
            "打开可搜索类别选择器：未选框时切换当前绘制类别，选中框时修改该框类别 (快捷键 C)"
        )
        cls_opt_row.addWidget(self.prompt_label_after_draw_chk)
        cls_opt_row.addStretch(1)
        cls_opt_row.addWidget(self.quick_pick_class_btn)
        cls_lay.addLayout(cls_opt_row)

        self.unique_label_list = _EmptyHintListWidget(
            "暂无类别\n在上方输入名称回车添加，或点击「导入」"
        )
        self.unique_label_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.unique_label_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.unique_label_list.setStyleSheet(
            "QListWidget { border: 1px solid #d0d7de; border-radius: 4px; font-size: 12px; }"
            "QListWidget::item { padding: 3px 4px; }"
        )
        cls_lay.addWidget(self.unique_label_list, 1)

        # 卡片 2：当前图目标框 + 按需展开的紧凑详情卡
        self._obj_card = QFrame()
        obj_card = self._obj_card
        obj_card.setObjectName("sideCard")
        obj_lay = QVBoxLayout(obj_card)
        obj_lay.setContentsMargins(7, 5, 7, 5)
        obj_lay.setSpacing(4)

        obj_hdr = QHBoxLayout()
        obj_hdr.setSpacing(3)
        self.obj_title_label = _ElidedStatusLabel("目标框 (0)", min_width=62)
        self.obj_title_label.setStyleSheet("border: none; font-weight: 600; color: #24292f;")
        self.copy_prev_boxes_btn = QPushButton("←上帧")
        self.copy_prev_boxes_btn.setToolTip(
            "一键复制上一张图片中的全部目标框到当前图（自动跳过已重合框，Ctrl+Z 可撤回；快捷键 Shift+V）"
        )
        self.copy_prev_boxes_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.copy_prev_boxes_btn.setStyleSheet("padding: 2px 5px; font-size: 11px;")
        self.track_forward_btn = QPushButton("向后追踪")
        self.track_forward_btn.setToolTip(
            "使用本地 SAM 2.1 记忆库将当前帧目标框向后连续追踪传播多帧（适合连续抽帧）"
        )
        self.track_forward_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.track_forward_btn.setStyleSheet("padding: 2px 5px; font-size: 11px;")
        self.clear_boxes_btn = QPushButton("清空")
        self.clear_boxes_btn.setToolTip("清空当前图片全部目标框")
        self.clear_boxes_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_boxes_btn.setStyleSheet("padding: 2px 6px; font-size: 11px;")
        obj_hdr.addWidget(self.obj_title_label, 1)
        obj_hdr.addWidget(self.copy_prev_boxes_btn)
        obj_hdr.addWidget(self.track_forward_btn)
        obj_hdr.addWidget(self.clear_boxes_btn)
        obj_lay.addLayout(obj_hdr)

        # 紧凑显隐控制条：顺序隐藏 / 倒序显示 / 一键全隐全显 / 逐框单显（Solo 巡检）
        self.box_vis_bar = QFrame()
        self.box_vis_bar.setObjectName("boxVisBar")
        self.box_vis_bar.setStyleSheet(
            "QFrame#boxVisBar { background-color: #f6f8fa; border: 1px solid #d8dee4; border-radius: 4px; }"
            "QFrame#boxVisBar QPushButton { padding: 2px 3px; font-size: 11px; min-height: 19px; min-width: 0px; }"
            "QFrame#boxVisBar QPushButton[accent='blue'] { color: #0969da; border-color: #54aeff; background-color: #ddf4ff; font-weight: 600; }"
            "QFrame#boxVisBar QPushButton#soloInspectBtn:checked { background-color: #fff8c5; border-color: #bf8700; color: #7d4e00; font-weight: 600; }"
            "QFrame#boxVisBar QPushButton#soloStepBtn { padding: 2px 0px; }"
        )
        vis_lay = QHBoxLayout(self.box_vis_bar)
        vis_lay.setContentsMargins(3, 2, 3, 2)
        vis_lay.setSpacing(2)

        self.seq_hide_box_btn = QPushButton("隐(V)")
        self.seq_hide_box_btn.setToolTip(
            "隐藏当前选中框（未选中时顺序隐藏下一个可见框）；快捷键 V 仅隐藏鼠标指向或当前选中的框"
        )
        self.seq_show_box_btn = QPushButton("显(U)")
        self.seq_show_box_btn.setToolTip(
            "按隐藏顺序后进先出逐个显示，每次显示 1 个（快捷键 U，不自动选中）"
        )
        self.hide_all_boxes_btn = QPushButton("全隐")
        self.hide_all_boxes_btn.setToolTip(
            "一键隐藏当前图全部可见目标框（快捷键 Ctrl+H 切换全隐/全显）"
        )
        self.show_all_boxes_btn = QPushButton("全显")
        self.show_all_boxes_btn.setToolTip(
            "恢复显示当前图所有被隐藏的单框与类别（快捷键 Ctrl+H）"
        )
        self.solo_inspect_btn = QPushButton("单显")
        self.solo_inspect_btn.setObjectName("soloInspectBtn")
        self.solo_inspect_btn.setCheckable(True)
        self.solo_inspect_btn.setToolTip(
            "逐框单显（Solo 巡检）：一次只显示 1 个框，按 [ / ] 或左右箭头顺序切换，再点或按 Esc 退出"
        )
        self.solo_prev_btn = QPushButton("◀")
        self.solo_prev_btn.setObjectName("soloStepBtn")
        self.solo_prev_btn.setFixedWidth(18)
        self.solo_prev_btn.setToolTip("逐框单显巡检：切换到上一个目标框（快捷键 [）")
        self.solo_next_btn = QPushButton("▶")
        self.solo_next_btn.setObjectName("soloStepBtn")
        self.solo_next_btn.setFixedWidth(18)
        self.solo_next_btn.setToolTip("逐框单显巡检：切换到下一个目标框（快捷键 ]）")
        for btn in (
            self.seq_hide_box_btn,
            self.seq_show_box_btn,
            self.hide_all_boxes_btn,
            self.show_all_boxes_btn,
            self.solo_inspect_btn,
            self.solo_prev_btn,
            self.solo_next_btn,
        ):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        vis_lay.addWidget(self.seq_hide_box_btn, 1)
        vis_lay.addWidget(self.seq_show_box_btn, 1)
        vis_lay.addSpacing(2)
        vis_lay.addWidget(self.hide_all_boxes_btn, 1)
        vis_lay.addWidget(self.show_all_boxes_btn, 1)
        vis_lay.addSpacing(2)
        vis_lay.addWidget(self.solo_inspect_btn, 1)
        vis_lay.addWidget(self.solo_prev_btn)
        vis_lay.addWidget(self.solo_next_btn)
        obj_lay.addWidget(self.box_vis_bar)

        # 按需显示的 AI 预标注置信度阈值过滤条（仅当前图存在带 score 的框或阈值 > 0 时显示）
        self.conf_filter_bar = QFrame()
        self.conf_filter_bar.setStyleSheet(
            "QFrame { background-color: #f6f8fa; border: 1px solid #d8dee4; border-radius: 4px; }"
            "QLabel { border: none; color: #57606a; font-size: 11px; }"
            "QPushButton { padding: 1px 6px; font-size: 11px; }"
        )
        conf_lay = QHBoxLayout(self.conf_filter_bar)
        conf_lay.setContentsMargins(6, 3, 6, 3)
        conf_lay.setSpacing(4)
        self.conf_threshold_label = QLabel("置信≥0.00")
        self.conf_threshold_label.setFixedWidth(60)
        self.conf_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_threshold_slider.setRange(0, 95)
        self.conf_threshold_slider.setValue(0)
        self.conf_threshold_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.conf_threshold_slider.setToolTip(
            "拖动滑块实时隐藏低于阈值的 AI 预标注框（不影响无置信度的人工手画框）"
        )
        self.prune_low_conf_btn = QPushButton("删低分")
        self.prune_low_conf_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.prune_low_conf_btn.setToolTip("一键删除当前图中低于当前置信度阈值的未锁定 AI 框（Ctrl+Z 可撤回）")
        self.conf_reset_btn = QPushButton("重置")
        self.conf_reset_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.conf_reset_btn.setToolTip("将置信度过滤阈值归零")
        conf_lay.addWidget(self.conf_threshold_label)
        conf_lay.addWidget(self.conf_threshold_slider, 1)
        conf_lay.addWidget(self.prune_low_conf_btn)
        conf_lay.addWidget(self.conf_reset_btn)
        self.conf_filter_bar.setVisible(False)
        obj_lay.addWidget(self.conf_filter_bar)

        self.shape_list = _ShapeListWidget(
            "当前图暂无目标框\n按 R 画框，或按 Q 使用本地 SAM 点选标注"
        )
        self.shape_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.shape_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.shape_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.shape_list.setStyleSheet(
            "QListWidget { border: 1px solid #d0d7de; border-radius: 4px; font-size: 12px; }"
            "QListWidget::item { padding: 3px 4px; }"
        )
        obj_lay.addWidget(self.shape_list, 1)

        self.box_detail_panel = QFrame()
        self.box_detail_panel.setStyleSheet(
            "QFrame { background-color: #f6f8fa; border: 1px solid #d8dee4; border-radius: 5px; }"
        )
        detail_lay = QVBoxLayout(self.box_detail_panel)
        detail_lay.setContentsMargins(6, 5, 6, 5)
        detail_lay.setSpacing(4)
        self.box_detail_label = QLabel("")
        self.box_detail_label.setWordWrap(True)
        self.box_detail_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.box_detail_label.setMinimumWidth(60)
        self.box_detail_label.setStyleSheet("border: none; color: #24292f; font-size: 11px;")
        detail_lay.addWidget(self.box_detail_label)

        box_ops = QHBoxLayout()
        box_ops.setSpacing(4)
        self.change_cls_btn = QPushButton("改类别")
        self.focus_box_btn = QPushButton("聚焦")
        self.focus_box_btn.setToolTip("在画布中放大并居中查看当前选中框")
        self.box_del_inline_btn = QPushButton("删除")
        for btn in (self.change_cls_btn, self.focus_box_btn, self.box_del_inline_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet("padding: 3px 6px; font-size: 11px;")
            box_ops.addWidget(btn, 1)
        detail_lay.addLayout(box_ops)

        box_vis_ops = QHBoxLayout()
        box_vis_ops.setSpacing(4)
        self.toggle_hide_box_btn = QPushButton("隐藏(V)")
        self.toggle_hide_box_btn.setCheckable(True)
        self.toggle_hide_box_btn.setToolTip(
            "隐藏或恢复显示当前选中框（仅影响视图，不影响保存；按 V 顺序隐藏，按 U 倒序恢复）"
        )
        self.toggle_lock_box_btn = QPushButton("锁定(K)")
        self.toggle_lock_box_btn.setCheckable(True)
        self.toggle_lock_box_btn.setToolTip("锁定/解锁当前选中框（锁定后禁止误拖、改类或误删；快捷键 K）")
        for btn in (self.toggle_hide_box_btn, self.toggle_lock_box_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet(
                "QPushButton { padding: 3px 6px; font-size: 11px; }"
                "QPushButton:checked { background-color: #fff8c5; border-color: #bf8700; color: #7d4e00; font-weight: 600; }"
            )
            box_vis_ops.addWidget(btn, 1)
        detail_lay.addLayout(box_vis_ops)

        box_ai_ops = QHBoxLayout()
        box_ai_ops.setSpacing(4)
        self.box_sam_inline_btn = QPushButton("SAM收框")
        self.box_sam_inline_btn.setToolTip("使用本地 SAM 2.1 对当前选中框做像素级贴边收紧")
        self.box_llm_fix_inline_btn = QPushButton("AI精修(G)")
        self.box_llm_fix_inline_btn.setToolTip("仅裁剪当前选中框局部图送交 LLM 按规则精修尺寸/类别/误检 (快捷键 G)")
        for btn in (self.box_sam_inline_btn, self.box_llm_fix_inline_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet("padding: 3px 6px; font-size: 11px;")
            box_ai_ops.addWidget(btn, 1)
        detail_lay.addLayout(box_ai_ops)
        self.box_detail_panel.setVisible(False)
        obj_lay.addWidget(self.box_detail_panel)

        # 卡片 3：图片文件列表（中部省略文件名 + 彩色圆点 + 进度条 + 页码直达 + 下一未标）
        self._file_card = QFrame()
        file_card = self._file_card
        file_card.setObjectName("sideCard")
        file_lay = QVBoxLayout(file_card)
        file_lay.setContentsMargins(7, 5, 7, 5)
        file_lay.setSpacing(4)

        file_hdr = QHBoxLayout()
        file_hdr.setSpacing(4)
        file_title = QLabel("图片列表")
        file_title.setStyleSheet("font-weight: 600; color: #24292f;")
        self.health_check_btn = QPushButton("体检")
        self.health_check_btn.setToolTip(
            "数据集标注健康体检（左键打开，右键快速选范围：目录全部 / 当前筛选 / 仅当前图；支持 LLM 自动修复）"
        )
        self.health_check_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.health_check_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.health_check_btn.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        self.audit_btn = QPushButton("反查")
        self.audit_btn.setToolTip(
            "模型反查（左键打开，右键快速选范围：目录全部 / 当前筛选 / 仅当前图；支持 LLM 自动解决异常）"
        )
        self.audit_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.audit_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.audit_btn.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.setToolTip("重新扫描当前目录中的图片与 .json 标注状态")
        self.refresh_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.refresh_btn.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        file_hdr.addWidget(file_title)
        file_hdr.addStretch(1)
        file_hdr.addWidget(self.health_check_btn)
        file_hdr.addWidget(self.audit_btn)
        file_hdr.addWidget(self.refresh_btn)
        file_lay.addLayout(file_hdr)

        # 独立当前目录/文件路径信息条：独占整行展示「目录名 / 当前文件名」，避免与上方工具按钮互相挤压
        self.path_bar_frame = QFrame()
        self.path_bar_frame.setObjectName("workbenchPathBar")
        self.path_bar_frame.setStyleSheet(
            "QFrame#workbenchPathBar { background-color: #f6f8fa; border: 1px solid #e1e4e8; border-radius: 4px; }"
            "QFrame#workbenchPathBar QLabel { border: none; background: transparent; color: #57606a; font-size: 11px; }"
        )
        path_bar_lay = QHBoxLayout(self.path_bar_frame)
        path_bar_lay.setContentsMargins(6, 2, 6, 2)
        path_bar_lay.setSpacing(4)
        self.status_label = _ElidedStatusLabel("未打开目录")
        path_bar_lay.addWidget(self.status_label, 1)
        file_lay.addWidget(self.path_bar_frame)

        self.audit_summary_bar = QFrame()
        self.audit_summary_bar.setStyleSheet(
            "QFrame { background-color: #faf5ff; border: 1px solid #d8b4fe; border-radius: 4px; }"
        )
        as_lay = QHBoxLayout(self.audit_summary_bar)
        as_lay.setContentsMargins(6, 3, 6, 3)
        as_lay.setSpacing(4)
        self.audit_summary_label = _ElidedStatusLabel("", min_width=40)
        self.audit_summary_label.setStyleSheet("border: none; color: #6b21a8; font-size: 11px; font-weight: 500;")
        self.audit_llm_fix_all_btn = QPushButton("LLM 解决")
        self.audit_llm_fix_all_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.audit_llm_fix_all_btn.setToolTip(
            "使用全局配置的 AI 大模型批量核验并自动解决当前剩余全部反查异常图（改写前自动备份原 .json）"
        )
        self.audit_llm_fix_all_btn.setStyleSheet(
            "padding: 1px 6px; font-size: 11px; color: #581c87; border-color: #c084fc; background-color: #f3e8ff; font-weight: 500;"
        )
        self.clear_audit_btn = QPushButton("清除反查")
        self.clear_audit_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_audit_btn.setStyleSheet("padding: 1px 6px; font-size: 11px;")
        as_lay.addWidget(self.audit_summary_label, 1)
        as_lay.addWidget(self.audit_llm_fix_all_btn)
        as_lay.addWidget(self.clear_audit_btn)
        self.audit_summary_bar.setVisible(False)
        file_lay.addWidget(self.audit_summary_bar)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(4)
        self.file_search = QLineEdit()
        self.file_search.setPlaceholderText("搜索文件名...")
        self.file_search.setClearButtonEnabled(True)
        self.file_search.setStyleSheet("font-size: 12px; padding: 2px 6px; min-height: 20px;")
        self.status_filter_combo = QComboBox()
        self.status_filter_combo.addItem("全部", "all")
        self.status_filter_combo.addItem("未标注", "unlabeled")
        self.status_filter_combo.addItem("已标注", "labeled")
        self.status_filter_combo.addItem("空图 (0框)", "empty")
        self.status_filter_combo.addItem("待复核", "review")
        self.status_filter_combo.addItem("待确认问题", "issue")
        self.status_filter_combo.setMinimumWidth(78)
        self.status_filter_combo.setMaximumWidth(104)
        self.status_filter_combo.setStyleSheet(
            "QComboBox { font-size: 12px; padding: 2px 6px; min-height: 20px; }"
            "QComboBox QAbstractItemView { font-size: 12px; }"
        )
        self.status_filter_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        filter_row.addWidget(self.file_search, 1)
        filter_row.addWidget(self.status_filter_combo)
        file_lay.addLayout(filter_row)

        # 紧凑语义进度看板：醒目完成率 + 已标/总图/总框数 + 三段语义进度条 + 可点击筛选的彩色状态徽标
        self.progress_card = QFrame()
        self.progress_card.setObjectName("progressSummaryCard")
        self.progress_card.setStyleSheet(
            "QFrame#progressSummaryCard { background-color: #f6f8fa; border: 1px solid #d8dee4; border-radius: 5px; }"
            "QFrame#progressSummaryCard QLabel { border: none; background: transparent; }"
            "QPushButton[statPill='labeled'] { background-color: #dafbe1; border: 1px solid #aceebb; border-radius: 9px; color: #116329; padding: 1px 6px; font-size: 11px; font-weight: 600; min-height: 16px; min-width: 0px; }"
            "QPushButton[statPill='labeled']:hover { background-color: #c6f6d5; border-color: #4ac26b; }"
            "QPushButton[statPill='labeled']:checked { border: 1.5px solid #1a7f37; background-color: #b7f2c7; }"
            "QPushButton[statPill='review'] { background-color: #fff8c5; border: 1px solid #ecd06f; border-radius: 9px; color: #7d4e00; padding: 1px 6px; font-size: 11px; font-weight: 600; min-height: 16px; min-width: 0px; }"
            "QPushButton[statPill='review']:hover { background-color: #fae17d; border-color: #d4a72c; }"
            "QPushButton[statPill='review']:checked { border: 1.5px solid #9a6700; background-color: #fae17d; }"
            "QPushButton[statPill='unlabeled'] { background-color: #eaeef2; border: 1px solid #d0d7de; border-radius: 9px; color: #24292f; padding: 1px 6px; font-size: 11px; font-weight: 600; min-height: 16px; min-width: 0px; }"
            "QPushButton[statPill='unlabeled']:hover { background-color: #dfe5ec; border-color: #8c959f; }"
            "QPushButton[statPill='unlabeled']:checked { border: 1.5px solid #57606a; background-color: #d8dee4; }"
            "QPushButton[statPill='empty'] { background-color: #ddf4ff; border: 1px solid #80ccff; border-radius: 9px; color: #0550ae; padding: 1px 6px; font-size: 11px; font-weight: 600; min-height: 16px; min-width: 0px; }"
            "QPushButton[statPill='empty']:hover { background-color: #b6e3ff; border-color: #54aeff; }"
            "QPushButton[statPill='empty']:checked { border: 1.5px solid #0969da; background-color: #b6e3ff; }"
            "QPushButton[statPill='issue'] { background-color: #ffebe9; border: 1px solid #ffaba8; border-radius: 9px; color: #cf222e; padding: 1px 6px; font-size: 11px; font-weight: 600; min-height: 16px; min-width: 0px; }"
            "QPushButton[statPill='issue']:hover { background-color: #ffd7d5; border-color: #ff8182; }"
            "QPushButton[statPill='issue']:checked { border: 1.5px solid #cf222e; background-color: #ffd7d5; }"
        )
        pcard_lay = QVBoxLayout(self.progress_card)
        pcard_lay.setContentsMargins(7, 5, 7, 5)
        pcard_lay.setSpacing(4)

        pcard_top = QHBoxLayout()
        pcard_top.setContentsMargins(0, 0, 0, 0)
        pcard_top.setSpacing(4)
        self.progress_percent_label = _CompactFooterLabel("尚未打开目录", min_width=40)
        self.progress_percent_label.setTextFormat(Qt.TextFormat.RichText)
        self.progress_percent_label.setStyleSheet("color: #57606a; font-size: 11px;")
        self.progress_summary_label = _CompactFooterLabel("", min_width=24)
        self.progress_summary_label.setTextFormat(Qt.TextFormat.RichText)
        self.progress_summary_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.progress_summary_label.setStyleSheet("color: #57606a; font-size: 11px;")
        pcard_top.addWidget(self.progress_percent_label)
        pcard_top.addStretch(1)
        pcard_top.addWidget(self.progress_summary_label)
        pcard_lay.addLayout(pcard_top)

        self.progress_bar = _SegmentedProgressBar()
        self.progress_bar.set_segments(0, 0, 0)
        pcard_lay.addWidget(self.progress_bar)

        # 状态计数小药丸区（自动按最多每行 3 项折行，点击一键按该状态筛选，再点恢复「全部」）
        self.status_pills_widget = QWidget()
        self._status_pills_lay = QGridLayout(self.status_pills_widget)
        self._status_pills_lay.setContentsMargins(0, 1, 0, 0)
        self._status_pills_lay.setHorizontalSpacing(4)
        self._status_pills_lay.setVerticalSpacing(3)
        self.status_pill_buttons: dict[str, QPushButton] = {}
        for pill_key, pill_tip in (
            ("labeled", "点击筛选「已标注」图片（再次点击恢复全部）"),
            ("review", "点击筛选「待复核」图片（再次点击恢复全部）"),
            ("unlabeled", "点击筛选「未标注」图片（再次点击恢复全部）"),
            ("empty", "点击筛选「空图 (0框)」负样本（再次点击恢复全部）"),
            ("issue", "点击筛选「待确认问题」图片（再次点击恢复全部）"),
        ):
            pbtn = QPushButton(self.status_pills_widget)
            pbtn.setProperty("statPill", pill_key)
            pbtn.setCheckable(True)
            pbtn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            pbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            pbtn.setToolTip(pill_tip)
            pbtn.setVisible(False)
            pbtn.clicked.connect(lambda _c=False, k=pill_key: self._on_status_pill_clicked(k))
            self.status_pill_buttons[pill_key] = pbtn
        self.status_pills_widget.setVisible(False)
        pcard_lay.addWidget(self.status_pills_widget)
        file_lay.addWidget(self.progress_card)

        jump_row = QHBoxLayout()
        jump_row.setSpacing(4)
        self.current_pos_label = _CompactFooterLabel("", min_width=32)
        self.current_pos_label.setTextFormat(Qt.TextFormat.RichText)
        self.current_pos_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.current_pos_label.setStyleSheet("border: none; color: #57606a; font-size: 11px;")
        self.jump_index_edit = QLineEdit()
        self.jump_index_edit.setFixedWidth(54)
        self.jump_index_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.jump_index_edit.setPlaceholderText("跳页")
        self.jump_index_edit.setValidator(QIntValidator(1, 999999, self))
        self.jump_index_edit.setToolTip("输入当前列表序号 (1..N) 后回车快速跳转")
        self.jump_index_edit.setStyleSheet("padding: 1px 4px; font-size: 11px; min-height: 18px;")
        self.next_unlabeled_btn = QPushButton("下未标")
        self.next_unlabeled_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.next_unlabeled_btn.setToolTip("跳转到下一张未标注或待复核图片（支持循环查找）")
        self.next_unlabeled_btn.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        jump_row.addWidget(self.current_pos_label, 1)
        jump_row.addWidget(self.jump_index_edit)
        jump_row.addWidget(self.next_unlabeled_btn)
        file_lay.addLayout(jump_row)

        # 按需显示的隔离区状态条（仅当前目录存在 _discarded 图片或本次会话有可撤销剔除记录时浮现）
        self.discard_bar = QFrame()
        self.discard_bar.setObjectName("discardSummaryBar")
        self.discard_bar.setStyleSheet(
            "QFrame#discardSummaryBar { background-color: #fff5f5; border: 1px solid #ffccc7; border-radius: 4px; }"
            "QFrame#discardSummaryBar QLabel { border: none; background: transparent; color: #a8071a; font-size: 11px; font-weight: 500; }"
            "QFrame#discardSummaryBar QPushButton { padding: 1px 6px; font-size: 11px; min-height: 18px; min-width: 0px; }"
        )
        db_lay = QHBoxLayout(self.discard_bar)
        db_lay.setContentsMargins(6, 2, 6, 2)
        db_lay.setSpacing(4)
        self.discard_bar_label = _ElidedStatusLabel("", min_width=40)
        self.undo_discard_btn = QPushButton("撤销")
        self.undo_discard_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.undo_discard_btn.setToolTip(
            f"撤销上次剔除，将图片及同名 .json 从 {DISCARDED_SUBDIR_NAME}/ 恢复回原位置 (Ctrl+Alt+Z)"
        )
        self.open_discard_dir_btn = QPushButton("查看")
        self.open_discard_dir_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.open_discard_dir_btn.setToolTip(
            f"在文件管理器中打开 {DISCARDED_SUBDIR_NAME}/ 隔离区目录（下游自动忽略；需要释放空间时可整体删除）"
        )
        db_lay.addWidget(self.discard_bar_label, 1)
        db_lay.addWidget(self.undo_discard_btn)
        db_lay.addWidget(self.open_discard_dir_btn)
        self.discard_bar.setVisible(False)
        file_lay.addWidget(self.discard_bar)

        self.file_list = _EmptyHintListWidget(
            "尚未打开图片目录\n点击左上角「打开目录」选择图片文件夹"
        )
        self.file_list.setAlternatingRowColors(True)
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.file_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.file_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.file_list.setStyleSheet(
            "QListWidget { border: 1px solid #d0d7de; border-radius: 4px; font-size: 12px; }"
            "QListWidget::item { padding: 3px 4px; }"
        )
        file_lay.addWidget(self.file_list, 1)

        right_outer.addWidget(self._side_mode_stack, 1)
        self.main_splitter.addWidget(self.side_drawer)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        self.main_splitter.setSizes([1090, self._saved_sidebar_width])

        # --- 最右缘 38px 纤细竖向活动切换条（收起抽屉时仍常驻边缘，随时一键唤出类别/目标框/图片） ---
        self.side_rail = QFrame()
        self.side_rail.setObjectName("workbenchSideRail")
        self.side_rail.setFixedWidth(38)
        self.side_rail.setStyleSheet(
            "QFrame#workbenchSideRail { background-color: #f6f8fa; border: none; border-left: 1px solid #d8dee4; }"
            "QPushButton#railTabBtn { "
            "  background-color: transparent; border: none; border-left: 2px solid transparent; "
            "  border-radius: 0px; padding: 4px 1px; font-size: 11px; color: #57606a; font-weight: 500; "
            "}"
            "QPushButton#railTabBtn:hover { background-color: #eaeef2; color: #24292f; }"
            "QPushButton#railTabBtn:checked { "
            "  background-color: #ffffff; border-left: 2px solid #0969da; color: #0550ae; font-weight: 600; "
            "}"
            "QPushButton#railToolBtn { "
            "  background-color: transparent; border: 1px solid transparent; border-radius: 4px; "
            "  margin: 0px 2px; padding: 3px 1px; font-size: 11px; color: #57606a; "
            "}"
            "QPushButton#railToolBtn:hover { background-color: #eaeef2; color: #24292f; }"
            "QPushButton#railToolBtn:checked { "
            "  background-color: #ddf4ff; border-color: #54aeff; color: #0550ae; font-weight: 600; "
            "}"
            "QPushButton#railExitFocusBtn { "
            "  background-color: #ddf4ff; border: 1px solid #0969da; border-radius: 4px; "
            "  margin: 0px 2px; padding: 3px 1px; font-size: 11px; color: #0550ae; font-weight: 600; "
            "}"
            "QPushButton#railExitFocusBtn:hover { background-color: #cce8ff; }"
        )
        rail_lay = QVBoxLayout(self.side_rail)
        rail_lay.setContentsMargins(0, 4, 0, 4)
        rail_lay.setSpacing(3)

        self.rail_exit_focus_btn = QPushButton("退出")
        self.rail_exit_focus_btn.setObjectName("railExitFocusBtn")
        self.rail_exit_focus_btn.setFixedHeight(26)
        self.rail_exit_focus_btn.setToolTip("退出专注全画布模式 (F11)")
        self.rail_exit_focus_btn.setVisible(False)

        self.rail_classes_btn = QPushButton("类\n0")
        self.rail_classes_btn.setObjectName("railTabBtn")
        self.rail_classes_btn.setCheckable(True)
        self.rail_classes_btn.setFixedHeight(46)
        self.rail_classes_btn.setToolTip("类别清单面板 (Alt+1；再次点击已激活项可收起侧栏)")

        self.rail_objects_btn = QPushButton("框\n0")
        self.rail_objects_btn.setObjectName("railTabBtn")
        self.rail_objects_btn.setCheckable(True)
        self.rail_objects_btn.setFixedHeight(46)
        self.rail_objects_btn.setToolTip("当前图目标框面板 (Alt+2；再次点击已激活项可收起侧栏)")

        self.rail_files_btn = QPushButton("图\n0")
        self.rail_files_btn.setObjectName("railTabBtn")
        self.rail_files_btn.setCheckable(True)
        self.rail_files_btn.setFixedHeight(46)
        self.rail_files_btn.setToolTip("图片列表与进度面板 (Alt+3 / Ctrl+F 搜图；再次点击已激活项可收起侧栏)")

        rail_sep = QFrame()
        rail_sep.setFrameShape(QFrame.Shape.HLine)
        rail_sep.setStyleSheet("color: #d8dee4; margin: 2px 4px;")

        self.rail_split_mode_btn = QPushButton("分栏")
        self.rail_split_mode_btn.setObjectName("railToolBtn")
        self.rail_split_mode_btn.setCheckable(True)
        self.rail_split_mode_btn.setFixedHeight(28)
        self.rail_split_mode_btn.setToolTip("在「单页聚焦（高可视列表）」与「三段同屏分栏」之间切换右侧面板视图")

        self.rail_collapse_btn = QPushButton("▸")
        self.rail_collapse_btn.setObjectName("railToolBtn")
        self.rail_collapse_btn.setFixedHeight(28)
        self.rail_collapse_btn.setToolTip("收起或展开右侧检查器面板 (F9 / Ctrl+\\)")

        for rb in (
            self.rail_exit_focus_btn,
            self.rail_classes_btn,
            self.rail_objects_btn,
            self.rail_files_btn,
            self.rail_split_mode_btn,
            self.rail_collapse_btn,
        ):
            rb.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        rail_lay.addWidget(self.rail_exit_focus_btn)
        rail_lay.addWidget(self.rail_classes_btn)
        rail_lay.addWidget(self.rail_objects_btn)
        rail_lay.addWidget(self.rail_files_btn)
        rail_lay.addWidget(rail_sep)
        rail_lay.addWidget(self.rail_split_mode_btn)
        rail_lay.addStretch(1)
        rail_lay.addWidget(self.rail_collapse_btn)

        body_lay.addWidget(self.main_splitter, 1)
        body_lay.addWidget(self.side_rail)
        root.addWidget(body_container, 1)

        # 按偏好装配右侧抽屉的初始布局模式（默认单页聚焦）与展开状态
        self._apply_sidebar_layout(persist=False)

        # 事件信号连接
        self.open_dir_btn.clicked.connect(self._on_pick_and_open_dir)
        self.load_classes_btn.clicked.connect(self._on_pick_and_load_classes)
        self.audit_btn.clicked.connect(lambda _c=False: self._on_open_label_audit_dialog())
        self.audit_btn.customContextMenuRequested.connect(self._on_audit_btn_context_menu)
        self.audit_llm_fix_all_btn.clicked.connect(self._on_audit_llm_fix_all_clicked)
        self.clear_audit_btn.clicked.connect(lambda: self.clear_audit_result(refresh_list=True))
        self.audit_overlay_chk.toggled.connect(self.canvas.set_audit_overlays_visible)
        self.audit_llm_fix_img_btn.clicked.connect(self._on_audit_llm_fix_current_image_clicked)
        self.audit_accept_missing_btn.clicked.connect(self._accept_audit_missing_boxes)
        self.audit_dismiss_img_btn.clicked.connect(self._dismiss_current_image_audit)
        self.refresh_btn.clicked.connect(self._on_refresh_dir)
        self.to_dataset_btn.clicked.connect(self._on_send_to_dataset)
        self.to_review_btn.clicked.connect(self._on_send_to_review)

        self.focus_class_btn.clicked.connect(lambda: self._show_active_class_menu(self.focus_class_btn))
        self.mode_badge_label.clicked.connect(self._show_mode_picker_menu)
        self.footer_progress_label.clicked.connect(
            lambda: self.activate_sidebar_tab("files", expand=True)
        )
        self.focus_mode_btn.clicked.connect(self.toggle_focus_mode)
        self.focus_exit_btn.clicked.connect(lambda: self.set_focus_mode(False))
        self.rail_exit_focus_btn.clicked.connect(lambda: self.set_focus_mode(False))
        self.focus_prev_btn.clicked.connect(self.open_prev_image)
        self.focus_next_btn.clicked.connect(self.open_next_image)
        self.focus_verify_btn.clicked.connect(self._verify_and_next)
        self.focus_discard_btn.clicked.connect(self._on_discard_current_or_selected_clicked)
        self.toggle_sidebar_btn.clicked.connect(self.toggle_sidebar)
        self.rail_collapse_btn.clicked.connect(self.toggle_sidebar)
        self.rail_classes_btn.clicked.connect(lambda: self._on_rail_tab_clicked("classes"))
        self.rail_objects_btn.clicked.connect(lambda: self._on_rail_tab_clicked("objects"))
        self.rail_files_btn.clicked.connect(lambda: self._on_rail_tab_clicked("files"))
        self.rail_split_mode_btn.clicked.connect(self._on_rail_split_mode_clicked)
        self.main_splitter.splitterMoved.connect(self._on_main_splitter_moved)

        self.edit_mode_btn.clicked.connect(lambda: self.canvas.set_mode(AnnotationCanvasView.MODE_EDIT))
        self.draw_mode_btn.clicked.connect(lambda: self.canvas.set_mode(AnnotationCanvasView.MODE_DRAW))
        self.sam_point_mode_btn.clicked.connect(
            lambda: self.canvas.set_mode(AnnotationCanvasView.MODE_SAM_POINT)
        )
        self.pan_mode_btn.clicked.connect(lambda: self.canvas.set_mode(AnnotationCanvasView.MODE_PAN))
        self.dup_box_btn.clicked.connect(self._duplicate_selected_box)
        self.del_box_btn.clicked.connect(self._delete_selected_box)
        self.box_del_inline_btn.clicked.connect(self._delete_selected_box)
        self.change_cls_btn.clicked.connect(self._prompt_relabel_selected_box)
        self.focus_box_btn.clicked.connect(self._focus_selected_box)
        self.toggle_hide_box_btn.clicked.connect(self._toggle_selected_box_hidden)
        self.toggle_lock_box_btn.clicked.connect(self._toggle_selected_box_locked)
        self.seq_hide_box_btn.clicked.connect(self._sequential_hide_box)
        self.seq_show_box_btn.clicked.connect(self._sequential_show_box)
        self.hide_all_boxes_btn.clicked.connect(self._hide_all_boxes)
        self.show_all_boxes_btn.clicked.connect(self._show_all_boxes_and_classes)
        self.solo_inspect_btn.clicked.connect(self._toggle_solo_inspect)
        self.solo_prev_btn.clicked.connect(lambda: self._step_solo_inspect(-1))
        self.solo_next_btn.clicked.connect(lambda: self._step_solo_inspect(1))
        self.box_sam_inline_btn.clicked.connect(self._on_sam_refine_clicked)
        self.box_llm_fix_inline_btn.clicked.connect(self._on_llm_fix_box_clicked)
        self.copy_prev_boxes_btn.clicked.connect(self._copy_boxes_from_previous_image)
        self.track_forward_btn.clicked.connect(lambda: self._on_open_sam_track_dialog(prefer_selected=False))
        self.clear_boxes_btn.clicked.connect(self._clear_all_boxes)
        self.undo_btn.clicked.connect(self._undo)
        self.redo_btn.clicked.connect(self._redo)
        self.prev_img_btn.clicked.connect(self.open_prev_image)
        self.next_img_btn.clicked.connect(self.open_next_image)
        self.save_btn.clicked.connect(lambda: self.save_current_annotation(force=True))
        self.verify_next_btn.clicked.connect(self._verify_and_next)
        self.discard_img_btn.clicked.connect(self._on_discard_current_or_selected_clicked)
        self.undo_discard_btn.clicked.connect(self.undo_last_discard)
        self.open_discard_dir_btn.clicked.connect(self._open_discarded_folder)
        self.clear_hint_btn.clicked.connect(self._clear_missing_hint)
        self.edit_issue_btn.clicked.connect(self._prompt_issue_note)
        self.next_issue_banner_btn.clicked.connect(self.open_next_issue_image)
        self.health_check_btn.clicked.connect(lambda _c=False: self.open_dataset_health_dialog())
        self.health_check_btn.customContextMenuRequested.connect(self._on_health_btn_context_menu)
        self.sam_refine_btn.clicked.connect(self._on_sam_refine_clicked)
        self.llm_fix_btn.clicked.connect(self._on_llm_fix_box_clicked)
        self.keep_view_chk.toggled.connect(self._on_keep_view_toggled)
        self.crosshair_btn.toggled.connect(self._on_crosshair_toggled)
        self.shortcut_help_btn.clicked.connect(self.show_shortcut_help)
        self.view_enhance_btn.toggled.connect(self._on_view_enhance_toggled)
        self.view_enhance_menu_btn.clicked.connect(self._on_view_enhance_menu_clicked)
        self.box_opacity_btn.clicked.connect(self._on_box_opacity_menu_clicked)
        self.onion_skin_btn.toggled.connect(self._on_onion_skin_toggled)
        self.loupe_btn.toggled.connect(self._on_loupe_toggled)
        self.conf_threshold_slider.valueChanged.connect(self._on_conf_threshold_changed)
        self.prune_low_conf_btn.clicked.connect(self._prune_low_confidence_boxes)
        self.conf_reset_btn.clicked.connect(lambda: self.conf_threshold_slider.setValue(0))
        self.zoom_out_btn.clicked.connect(lambda: self.canvas.zoom_by(1.0 / 1.25))
        self.zoom_in_btn.clicked.connect(lambda: self.canvas.zoom_by(1.25))
        self.zoom_menu_btn.clicked.connect(self._on_zoom_menu_clicked)
        self.fit_btn.clicked.connect(self.canvas.fit_to_window)
        self.zoom_100_btn.clicked.connect(lambda: self.canvas.set_zoom(1.0))
        self.show_labels_chk.toggled.connect(self.canvas.set_show_labels)

        self.file_search.textChanged.connect(self._apply_file_filter)
        self.status_filter_combo.currentIndexChanged.connect(self._apply_file_filter)
        self.jump_index_edit.returnPressed.connect(self._on_jump_to_index)
        self.next_unlabeled_btn.clicked.connect(self.open_next_unlabeled_image)
        self.file_list.currentRowChanged.connect(self._on_file_row_changed)
        self.file_list.itemSelectionChanged.connect(self._on_file_selection_changed)
        self.file_list.customContextMenuRequested.connect(self._on_file_list_context_menu)

        self.add_class_btn.clicked.connect(self._on_add_class_from_input)
        self.new_class_edit.returnPressed.connect(self._on_add_class_from_input)
        self.new_class_edit.textChanged.connect(lambda _t: self._refresh_new_class_color_button())
        self.new_class_color_btn.clicked.connect(self._on_pick_new_class_color)
        self.save_classes_btn.clicked.connect(self._on_save_classes_txt)
        self.show_all_classes_btn.clicked.connect(self._show_all_classes)
        self.prompt_label_after_draw_chk.toggled.connect(self._on_prompt_label_after_draw_toggled)
        self.quick_pick_class_btn.clicked.connect(self._open_quick_class_picker)
        self.unique_label_list.currentRowChanged.connect(self._on_class_row_changed)
        self.unique_label_list.itemDoubleClicked.connect(self._on_class_double_clicked)
        self.unique_label_list.customContextMenuRequested.connect(self._on_class_list_context_menu)

        self.shape_list.currentRowChanged.connect(self._on_shape_row_changed)
        self.shape_list.itemSelectionChanged.connect(self._on_shape_selection_changed)
        self.shape_list.eye_clicked.connect(self._on_shape_eye_clicked)
        self.shape_list.itemDoubleClicked.connect(self._on_shape_double_clicked)
        self.shape_list.customContextMenuRequested.connect(self._on_shape_list_context_menu)

        self.canvas.box_drawn.connect(self._on_canvas_box_drawn)
        self.canvas.box_geometry_committed.connect(self._on_canvas_box_geometry_committed)
        self.canvas.boxes_geometry_committed.connect(self._on_canvas_boxes_geometry_committed)
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.multi_selection_changed.connect(self._on_canvas_multi_selection_changed)
        self.canvas.mode_changed.connect(self._on_canvas_mode_changed)
        self.canvas.zoom_changed.connect(self._on_canvas_zoom_changed)
        self.canvas.cursor_pos_changed.connect(self._on_canvas_cursor_changed)
        self.canvas.box_double_clicked.connect(lambda _idx: self._prompt_relabel_selected_box())
        self.canvas.context_menu_requested.connect(self._on_canvas_context_menu)
        self.canvas.sam_points_changed.connect(self._on_sam_points_changed)
        self.canvas.sam_prompt_commit_requested.connect(self._commit_sam_point_preview)
        self.canvas.sam_hover_pos_changed.connect(self._on_sam_hover_pos_changed)
        self.sam_hover_preview_chk.clicked.connect(self._on_sam_hover_chk_clicked)

        # 在工作台自身与主要非文本子控件上安装键盘过滤器，保证全局空格平移与单键快捷键响应且绝不拦截文本输入
        for target in (self, self.canvas, self.file_list, self.shape_list, self.unique_label_list):
            target.installEventFilter(self)

    @staticmethod
    def _make_vsep() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.NoFrame)
        line.setFixedWidth(1)
        line.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        line.setStyleSheet("background-color: #d8dee4; margin-top: 3px; margin-bottom: 3px;")
        return line

    def _init_shortcuts(self) -> None:
        """注册带修饰键及功能键的工作台快捷键并限定作用域于工作台内部（避免跨标签页串键）。"""
        combos: list[tuple[str, Any]] = [
            ("Ctrl+S", lambda: self.save_current_annotation(force=True)),
            ("Ctrl+Z", self._undo),
            ("Ctrl+Y", self._redo),
            ("Ctrl+Shift+Z", self._redo),
            ("Ctrl+D", self._duplicate_selected_box),
            ("Ctrl+C", self._copy_boxes_to_clipboard),
            ("Ctrl+V", self._paste_boxes_from_clipboard),
            ("Ctrl+=", lambda: self.canvas.zoom_by(1.25)),
            ("Ctrl++", lambda: self.canvas.zoom_by(1.25)),
            ("Ctrl+-", lambda: self.canvas.zoom_by(1.0 / 1.25)),
            ("Ctrl+0", self.canvas.fit_to_window),
            ("Ctrl+1", lambda: self.canvas.set_zoom(1.0)),
            ("F9", self.toggle_sidebar),
            ("Ctrl+\\", self.toggle_sidebar),
            ("F11", self.toggle_focus_mode),
            ("Alt+1", lambda: self.activate_sidebar_tab("classes", expand=True)),
            ("Alt+2", lambda: self.activate_sidebar_tab("objects", expand=True)),
            ("Alt+3", lambda: self.activate_sidebar_tab("files", expand=True)),
            ("Ctrl+F", self._focus_file_search),
        ]
        for seq, handler in combos:
            act = QAction(self)
            act.setShortcut(QKeySequence(seq))
            act.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            act.triggered.connect(handler)
            self.addAction(act)
            self._scoped_actions.append(act)

    # ------------------------------------------------------------------
    # 画布空间最大化：可折叠双态检查器、专注全画布模式与顶/底栏速切菜单
    # ------------------------------------------------------------------
    def is_focus_mode(self) -> bool:
        """返回当前是否处于专注全画布模式 (`F11`)。"""
        return self._focus_mode

    def set_focus_mode(self, active: bool) -> None:
        """切换专注全画布模式：进入时隐藏主工具栏、收起右侧抽屉并通知主窗口隐藏标签栏；退出时还原。"""
        target = bool(active)
        if target == self._focus_mode:
            return
        self._focus_mode = target
        if target:
            self._focus_prev_sidebar_visible = self._sidebar_visible
            self.toolbar_frame.setVisible(False)
            self.hint_info_label.setVisible(False)
            self._focus_footer_spacer.setVisible(True)
            self.focus_footer_bar.setVisible(True)
            self.rail_exit_focus_btn.setVisible(True)
            self.set_sidebar_visible(False, persist=False)
            if self.isVisible():
                self.canvas.show_hud_message(
                    "专注全画布模式：按 F11 退出 · 点击右缘竖条随时唤出类/框/图面板",
                    color="#0969da",
                    duration_ms=2200,
                )
        else:
            self.toolbar_frame.setVisible(True)
            self.hint_info_label.setVisible(True)
            self._focus_footer_spacer.setVisible(False)
            self.focus_footer_bar.setVisible(False)
            self.rail_exit_focus_btn.setVisible(False)
            self.set_sidebar_visible(self._focus_prev_sidebar_visible, persist=False)
        self.focus_mode_btn.blockSignals(True)
        try:
            self.focus_mode_btn.setChecked(target)
        finally:
            self.focus_mode_btn.blockSignals(False)
        self.focus_mode_changed.emit(target)
        self._refresh_progress_summary()
        QTimer.singleShot(0, self._focus_canvas_if_ready)

    def toggle_focus_mode(self) -> None:
        """一键进入或退出专注全画布模式 (`F11`)。"""
        self.set_focus_mode(not self._focus_mode)

    def is_sidebar_visible(self) -> bool:
        """返回右侧检查器抽屉当前是否展开。"""
        return self._sidebar_visible

    def sidebar_mode(self) -> str:
        """返回右侧检查器当前视图模式（`tabbed` 单页聚焦 / `split` 三段分栏）。"""
        return self._sidebar_mode

    def active_sidebar_tab(self) -> str:
        """返回单页聚焦模式下当前激活的检查器页签键名（`classes` / `objects` / `files`）。"""
        return self._active_sidebar_tab

    def set_sidebar_visible(self, visible: bool, *, persist: bool = True) -> None:
        """展开或收起右侧检查器抽屉，并自动记住抽屉宽度以便再次展开时精确还原。"""
        target = bool(visible)
        if not target and self.side_drawer.isVisible():
            cur_sizes = self.main_splitter.sizes()
            if len(cur_sizes) >= 2 and cur_sizes[1] >= self.side_drawer.minimumWidth():
                self._saved_sidebar_width = int(cur_sizes[1])
        self._sidebar_visible = target
        self.side_drawer.setVisible(target)
        if target:
            total_w = max(self.main_splitter.width(), 1200)
            drawer_w = max(
                self.side_drawer.minimumWidth(),
                min(self.side_drawer.maximumWidth(), int(self._saved_sidebar_width)),
            )
            self.main_splitter.setSizes([max(200, total_w - drawer_w), drawer_w])
        self._sync_side_rail_visuals()
        if persist and not self._focus_mode:
            self._persist_sidebar_layout()

    def toggle_sidebar(self) -> None:
        """一键收起或展开右侧检查器抽屉 (`F9` / `Ctrl+\\`)。"""
        self.set_sidebar_visible(not self._sidebar_visible, persist=not self._focus_mode)

    def set_sidebar_mode(self, mode: str, *, persist: bool = True) -> None:
        """切换右侧检查器布局模式（`tabbed` 单页聚焦 / `split` 三段同屏分栏），无损复用三张卡片。"""
        norm = normalize_workbench_sidebar_mode(mode)
        if norm == self._sidebar_mode and self._is_sidebar_cards_mounted():
            self._sync_side_rail_visuals()
            return
        self._sidebar_mode = norm
        self._apply_sidebar_layout(persist=persist)

    def activate_sidebar_tab(
        self, tab_key: str, *, expand: bool = True, persist: bool = True
    ) -> None:
        """激活指定检查器页签（`classes` / `objects` / `files`）；可选同时展开抽屉。"""
        norm = normalize_workbench_sidebar_tab(tab_key)
        self._active_sidebar_tab = norm
        if self._sidebar_mode == WORKBENCH_SIDEBAR_MODE_TABBED:
            idx = ("classes", "objects", "files").index(norm)
            self._tabbed_side_stack.setCurrentIndex(idx)
        if expand and not self._sidebar_visible:
            self.set_sidebar_visible(True, persist=persist and not self._focus_mode)
        else:
            self._sync_side_rail_visuals()
            if persist and not self._focus_mode:
                self._persist_sidebar_layout()

    def _focus_file_search(self) -> None:
        """快捷键 `Ctrl+F`：展开右侧栏切至图片面板并聚焦文件名搜索输入框。"""
        self.activate_sidebar_tab("files", expand=True, persist=not self._focus_mode)
        self.file_search.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.file_search.selectAll()

    def _on_rail_tab_clicked(self, tab_key: str) -> None:
        """点击最右缘竖条页签：单页模式下再次点击已展开的当前项可一键折叠侧栏，否则展开并切换。"""
        norm = normalize_workbench_sidebar_tab(tab_key)
        if (
            self._sidebar_mode == WORKBENCH_SIDEBAR_MODE_TABBED
            and self._sidebar_visible
            and self._active_sidebar_tab == norm
        ):
            self.set_sidebar_visible(False, persist=not self._focus_mode)
            return
        self.activate_sidebar_tab(norm, expand=True, persist=not self._focus_mode)
        if self._sidebar_mode == WORKBENCH_SIDEBAR_MODE_SPLIT:
            target_map = {
                "classes": self.unique_label_list,
                "objects": self.shape_list,
                "files": self.file_list,
            }
            target_w = target_map.get(norm)
            if target_w is not None:
                target_w.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_rail_split_mode_clicked(self) -> None:
        """切换右侧检查器「单页聚焦」与「三段同屏分栏」视图；若侧栏已折叠则自动展开。"""
        next_mode = (
            WORKBENCH_SIDEBAR_MODE_SPLIT
            if self._sidebar_mode != WORKBENCH_SIDEBAR_MODE_SPLIT
            else WORKBENCH_SIDEBAR_MODE_TABBED
        )
        if not self._sidebar_visible:
            self._sidebar_visible = True
        self.set_sidebar_mode(next_mode, persist=not self._focus_mode)

    def _on_main_splitter_moved(self, _pos: int, _index: int) -> None:
        if self._sidebar_visible and self.side_drawer.isVisible():
            sizes = self.main_splitter.sizes()
            if len(sizes) >= 2 and sizes[1] >= self.side_drawer.minimumWidth():
                self._saved_sidebar_width = int(sizes[1])

    def _is_sidebar_cards_mounted(self) -> bool:
        if self._sidebar_mode == WORKBENCH_SIDEBAR_MODE_SPLIT:
            return self.right_splitter.count() == 3
        return all(lay.count() == 1 for _w, lay in self._tab_slots.values())

    def _apply_sidebar_layout(self, *, persist: bool = False) -> None:
        """按当前 `_sidebar_mode` 将类别/目标框/图片三张卡片挂载至单页栈或三段垂直分割器。"""
        cards: tuple[tuple[str, QFrame], ...] = (
            ("classes", self._cls_card),
            ("objects", self._obj_card),
            ("files", self._file_card),
        )
        is_split = self._sidebar_mode == WORKBENCH_SIDEBAR_MODE_SPLIT
        if is_split:
            for idx, (_key, card) in enumerate(cards):
                card.setProperty("splitCard", idx < len(cards) - 1)
                self.right_splitter.addWidget(card)
                card.show()
                st = card.style()
                if st is not None:
                    st.unpolish(card)
                    st.polish(card)
            self.right_splitter.setSizes([155, 200, 330])
            self._side_mode_stack.setCurrentWidget(self.right_splitter)
        else:
            for key, card in cards:
                card.setProperty("splitCard", False)
                _slot_w, slot_lay = self._tab_slots[key]
                if slot_lay.indexOf(card) < 0:
                    slot_lay.addWidget(card, 1)
                card.show()
                st = card.style()
                if st is not None:
                    st.unpolish(card)
                    st.polish(card)
            tab_idx = ("classes", "objects", "files").index(self._active_sidebar_tab)
            self._tabbed_side_stack.setCurrentIndex(tab_idx)
            self._side_mode_stack.setCurrentWidget(self._tabbed_side_stack)

        self.set_sidebar_visible(self._sidebar_visible, persist=persist)

    def _sync_side_rail_visuals(self) -> None:
        """同步顶栏侧栏开关、右缘竖条页签激活态、分栏态与收起箭头方向。"""
        is_split = self._sidebar_mode == WORKBENCH_SIDEBAR_MODE_SPLIT
        for btn, key in (
            (self.rail_classes_btn, "classes"),
            (self.rail_objects_btn, "objects"),
            (self.rail_files_btn, "files"),
        ):
            btn.blockSignals(True)
            try:
                btn.setChecked(self._sidebar_visible and (is_split or self._active_sidebar_tab == key))
            finally:
                btn.blockSignals(False)
        self.rail_split_mode_btn.blockSignals(True)
        try:
            self.rail_split_mode_btn.setChecked(is_split)
            self.rail_split_mode_btn.setText("单页" if is_split else "分栏")
        finally:
            self.rail_split_mode_btn.blockSignals(False)
        self.rail_collapse_btn.setText("▸" if self._sidebar_visible else "◂")
        self.toggle_sidebar_btn.blockSignals(True)
        try:
            self.toggle_sidebar_btn.setChecked(self._sidebar_visible)
        finally:
            self.toggle_sidebar_btn.blockSignals(False)

    def _persist_sidebar_layout(self) -> None:
        """将当前侧栏展开态、布局模式与当前页签写回全局配置存储（避免触发重入循环）。"""
        if self._applying_layout_prefs:
            return
        self._applying_layout_prefs = True
        try:
            self.settings_store.update(
                workbench_sidebar_visible=bool(self._sidebar_visible),
                workbench_sidebar_mode=self._sidebar_mode,
                workbench_sidebar_tab=self._active_sidebar_tab,
            )
        finally:
            self._applying_layout_prefs = False

    def _refresh_side_rail_badges(self) -> None:
        """刷新右缘竖条上类别数、当前图目标框数与图片序号的实时计数徽标。"""
        cls_cnt = len(self._classes)
        box_cnt = len(self._doc.boxes) if self._doc is not None else 0
        total_imgs = len(self._filtered_images)
        cur_pos = self.file_list.currentRow() + 1 if self.file_list.currentRow() >= 0 else 0
        self.rail_classes_btn.setText(f"类\n{cls_cnt}")
        self.rail_objects_btn.setText(f"框\n{box_cnt}")
        if total_imgs > 0:
            self.rail_files_btn.setText(f"图\n{cur_pos}")
            self.focus_progress_label.setText(f"{cur_pos}/{total_imgs}")
        else:
            self.rail_files_btn.setText("图\n0")
            self.focus_progress_label.setText("0/0")

    def _refresh_active_class_button(self) -> None:
        """同步专注模式底栏的「当前绘制类别」速切按钮图标、文本与完整提示。"""
        active = self._active_label.strip()
        btn = self.focus_class_btn
        if active and active in self._classes:
            idx = self._classes.index(active)
            prefix = f"{idx + 1}." if idx < 9 else ""
            raw_text = f"{prefix}{active}"
            icon = _make_color_icon(label_color_rgb(active), size=11)
            tip = f"当前绘制类别：{raw_text}（点击快速切换；改选中框类别请按数字键 1-9 或 C）"
            max_text_w = max(44, btn.maximumWidth() - 40)
            elided = btn.fontMetrics().elidedText(
                raw_text, Qt.TextElideMode.ElideRight, max_text_w
            )
            btn.setIcon(icon)
            btn.setIconSize(QSize(11, 11))
            btn.setText(f"{elided}▾")
            btn.setToolTip(tip)
        else:
            btn.setIcon(QIcon())
            btn.setText("类别▾")
            btn.setToolTip("当前尚未设置绘制类别（点击可快速搜索或打开类别清单面板）")

    def _show_active_class_menu(self, anchor_btn: QPushButton) -> None:
        """在顶栏或专注底栏类别胶囊处弹出快捷类别切换菜单（侧栏收起时也能流畅切类）。"""
        menu = QMenu(self)
        if self._classes:
            counts = self._current_class_counts()
            for idx, cls_name in enumerate(self._classes):
                shortcut_tag = f"[{idx + 1}] " if idx < 9 else ""
                cnt = counts.get(cls_name, 0)
                cnt_suffix = f"  ({cnt})" if cnt > 0 else ""
                act = menu.addAction(
                    _make_color_icon(label_color_rgb(cls_name), size=12),
                    f"{shortcut_tag}{cls_name}{cnt_suffix}",
                )
                act.setCheckable(True)
                act.setChecked(cls_name == self._active_label)
                act.triggered.connect(lambda _c=False, name=cls_name: self._set_active_class(name))
            menu.addSeparator()
        search_act = menu.addAction("可搜索类别选择器 (C)...")
        search_act.triggered.connect(self._open_quick_class_picker)
        manage_act = menu.addAction("打开右侧类别管理面板 (Alt+1)")
        manage_act.triggered.connect(lambda: self.activate_sidebar_tab("classes", expand=True))
        # 底栏胶囊向上弹出，顶栏胶囊向下弹出
        if anchor_btn is self.focus_class_btn:
            hint_h = menu.sizeHint().height()
            pos = anchor_btn.mapToGlobal(QPoint(0, -hint_h))
        else:
            pos = anchor_btn.mapToGlobal(QPoint(0, anchor_btn.height()))
        menu.exec(pos)

    def _show_mode_picker_menu(self) -> None:
        """点击底栏模式徽章弹出快速模式切换菜单（便于专注全画布模式下鼠标切模式）。"""
        menu = QMenu(self)
        cur_mode = self.canvas.mode()
        items = (
            (AnnotationCanvasView.MODE_EDIT, "编辑模式 (E)"),
            (AnnotationCanvasView.MODE_DRAW, "画矩形框模式 (R / W)"),
            (AnnotationCanvasView.MODE_SAM_POINT, "SAM 点选标注模式 (Q)"),
            (AnnotationCanvasView.MODE_PAN, "抓手平移模式 (H)"),
        )
        for mode_key, label in items:
            act = menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(cur_mode == mode_key)
            if mode_key == AnnotationCanvasView.MODE_SAM_POINT and self._doc is None:
                act.setEnabled(False)
            act.triggered.connect(lambda _c=False, mk=mode_key: self.canvas.set_mode(mk))
        hint_h = menu.sizeHint().height()
        menu.exec(self.mode_badge_label.mapToGlobal(QPoint(0, -hint_h)))

    def _set_shortcuts_active(self, active: bool) -> None:
        """同步工作台快捷键启停状态：切离工作台标签页时停用，防止任何情况下误触。"""
        ctx = (
            Qt.ShortcutContext.WidgetWithChildrenShortcut
            if active
            else Qt.ShortcutContext.WidgetShortcut
        )
        for act in self._scoped_actions:
            act.setEnabled(active)
            act.setShortcutContext(ctx)

    def _is_text_input_focused(self) -> bool:
        focused = QApplication.focusWidget()
        return isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit))

    def _is_list_navigation_widget(self, obj: QObject) -> bool:
        return obj in (
            self.file_list,
            self.shape_list,
            self.unique_label_list,
            self.status_filter_combo,
        )

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # type: ignore[override]
        if not self.isVisible() or self._is_text_input_focused():
            return super().eventFilter(obj, event)

        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            mods = event.modifiers()
            key = event.key()
            has_cmd = bool(
                mods
                & (
                    Qt.KeyboardModifier.ControlModifier
                    | Qt.KeyboardModifier.AltModifier
                    | Qt.KeyboardModifier.MetaModifier
                )
            )
            if (
                key == Qt.Key.Key_A
                and bool(mods & Qt.KeyboardModifier.ControlModifier)
                and not (mods & (Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ShiftModifier))
            ):
                self._select_all_visible_boxes()
                return True
            if (
                key == Qt.Key.Key_H
                and bool(mods & Qt.KeyboardModifier.ControlModifier)
                and not (mods & (Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ShiftModifier))
            ):
                self._toggle_hide_show_all_boxes()
                return True
            if (
                key == Qt.Key.Key_Delete
                and bool(mods & Qt.KeyboardModifier.ControlModifier)
                and not (mods & (Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ShiftModifier))
            ):
                if not event.isAutoRepeat():
                    self._on_discard_current_or_selected_clicked()
                return True
            if (
                key == Qt.Key.Key_Z
                and bool(mods & Qt.KeyboardModifier.ControlModifier)
                and bool(mods & Qt.KeyboardModifier.AltModifier)
                and not (mods & (Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ShiftModifier))
            ):
                if not event.isAutoRepeat():
                    self.undo_last_discard()
                return True
            if key == Qt.Key.Key_Space and not has_cmd:
                if not event.isAutoRepeat():
                    self.canvas.set_space_pressed(True)
                return True
            if key == Qt.Key.Key_Escape and not has_cmd:
                if self.canvas.cancel_active_draft():
                    return True
                if not self.canvas.editing():
                    self.canvas.set_mode(AnnotationCanvasView.MODE_EDIT)
                    return True
                if self._solo_inspect_index is not None:
                    self._exit_solo_inspect(restore_previous=True)
                    return True
                if self.canvas.selected_index() >= 0:
                    self.canvas.select_box(-1, emit_signal=True)
                    return True
            if (
                key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
                and not has_cmd
                and not self._is_list_navigation_widget(obj)
                and self._doc is not None
                and self._doc.boxes
            ):
                reverse = key == Qt.Key.Key_Backtab or bool(
                    mods & Qt.KeyboardModifier.ShiftModifier
                )
                self._cycle_selected_box(reverse=reverse)
                return True
            if self._handle_workbench_keypress(event, target_obj=obj):
                return True

        elif event.type() == QEvent.Type.KeyRelease and isinstance(event, QKeyEvent):
            if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
                self.canvas.set_space_pressed(False)
                return True

        return super().eventFilter(obj, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if self.isVisible() and not self._is_text_input_focused():
            if self._handle_workbench_keypress(event, target_obj=self):
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if (
            self.isVisible()
            and not self._is_text_input_focused()
            and event.key() == Qt.Key.Key_Space
            and not event.isAutoRepeat()
        ):
            self.canvas.set_space_pressed(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def _handle_workbench_keypress(
        self, event: QKeyEvent, *, target_obj: QObject | None = None
    ) -> bool:
        """处理工作台单键与方向微调快捷键；仅在无 Ctrl/Alt/Meta 修饰键时生效，返回 `True` 表示已消费。"""
        mods = event.modifiers()
        if mods & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        ):
            return False
        key = event.key()
        if key in (Qt.Key.Key_Question, Qt.Key.Key_F1) or (
            key == Qt.Key.Key_Slash and bool(mods & Qt.KeyboardModifier.ShiftModifier)
        ):
            self.show_shortcut_help()
            return True
        if key in (Qt.Key.Key_R, Qt.Key.Key_W):
            if not event.isAutoRepeat():
                self.canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
            return True
        if key == Qt.Key.Key_Q:
            if not event.isAutoRepeat():
                self.canvas.set_mode(AnnotationCanvasView.MODE_SAM_POINT)
            return True
        if key == Qt.Key.Key_E:
            if not event.isAutoRepeat():
                self.canvas.set_mode(AnnotationCanvasView.MODE_EDIT)
            return True
        if key == Qt.Key.Key_H:
            if not event.isAutoRepeat():
                self.canvas.set_mode(AnnotationCanvasView.MODE_PAN)
            return True
        if key == Qt.Key.Key_G:
            if self._doc is not None and self.canvas.selected_index() >= 0:
                self._on_llm_fix_box_clicked()
                return True
            return False
        if (
            key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and self.canvas.sam_pointing()
            and self.canvas.sam_preview_rect() is not None
        ):
            self._commit_sam_point_preview()
            return True
        if key == Qt.Key.Key_L:
            self.show_labels_chk.toggle()
            return True
        if key == Qt.Key.Key_O and not (mods & Qt.KeyboardModifier.ShiftModifier):
            self.onion_skin_btn.toggle()
            return True
        if key == Qt.Key.Key_M and not (mods & Qt.KeyboardModifier.ShiftModifier):
            self.loupe_btn.toggle()
            return True
        if key == Qt.Key.Key_I:
            if mods & Qt.KeyboardModifier.ShiftModifier:
                self.open_next_issue_image()
            elif self._doc is not None:
                self._prompt_issue_note()
            return True
        if key == Qt.Key.Key_X and not (mods & Qt.KeyboardModifier.ShiftModifier):
            self.crosshair_btn.toggle()
            return True
        if key == Qt.Key.Key_B and not (mods & Qt.KeyboardModifier.ShiftModifier):
            self.view_enhance_btn.toggle()
            return True
        if key == Qt.Key.Key_V and bool(mods & Qt.KeyboardModifier.ShiftModifier):
            self._copy_boxes_from_previous_image()
            return True
        if key == Qt.Key.Key_V and not (mods & Qt.KeyboardModifier.ShiftModifier):
            if self._doc is not None:
                self._hide_targeted_box_by_shortcut()
                return True
            return False
        if key == Qt.Key.Key_U and not (mods & Qt.KeyboardModifier.ShiftModifier):
            if self._doc is not None:
                self._sequential_show_box()
                return True
            return False
        if key == Qt.Key.Key_BracketLeft and not (mods & Qt.KeyboardModifier.ShiftModifier):
            if self._doc is not None:
                self._step_solo_inspect(-1)
                return True
            return False
        if key == Qt.Key.Key_BracketRight and not (mods & Qt.KeyboardModifier.ShiftModifier):
            if self._doc is not None:
                self._step_solo_inspect(1)
                return True
            return False
        if key == Qt.Key.Key_K and not (mods & Qt.KeyboardModifier.ShiftModifier):
            if self._doc is not None and self.canvas.selected_index() >= 0:
                self._toggle_selected_box_locked()
                return True
            return False
        if key == Qt.Key.Key_C and not (mods & Qt.KeyboardModifier.ShiftModifier):
            self._open_quick_class_picker()
            return True
        if key == Qt.Key.Key_A:
            self.open_prev_image()
            return True
        if key == Qt.Key.Key_D:
            self.open_next_image()
            return True

        allow_box_nudge = (
            target_obj is None or not self._is_list_navigation_widget(target_obj)
        ) and self.canvas.selected_index() >= 0
        if allow_box_nudge and key in (
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
        ):
            step = 10 if (mods & Qt.KeyboardModifier.ShiftModifier) else 1
            dx = -step if key == Qt.Key.Key_Left else (step if key == Qt.Key.Key_Right else 0)
            dy = -step if key == Qt.Key.Key_Up else (step if key == Qt.Key.Key_Down else 0)
            self._nudge_selected_box(dx, dy)
            return True

        if key == Qt.Key.Key_Left:
            self.open_prev_image()
            return True
        if key == Qt.Key.Key_Right:
            self.open_next_image()
            return True
        if key == Qt.Key.Key_Backspace and self.canvas.sam_pointing() and self.canvas.sam_points():
            self.canvas.undo_last_sam_point()
            return True
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.canvas.selected_index() >= 0:
                self._delete_selected_box()
                return True
            return False
        if key == Qt.Key.Key_F:
            self._verify_and_next()
            return True
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.canvas.zoom_by(1.25)
            return True
        if key == Qt.Key.Key_Minus:
            self.canvas.zoom_by(1.0 / 1.25)
            return True
        if key == Qt.Key.Key_0:
            self.canvas.fit_to_window()
            return True
        if Qt.Key.Key_1 <= key <= Qt.Key.Key_9 and not (
            mods & Qt.KeyboardModifier.ShiftModifier
        ):
            cls_idx = key - Qt.Key.Key_1
            if cls_idx < len(self._classes):
                self._apply_class_shortcut(cls_idx)
                return True
        return False

    def _focus_canvas_if_ready(self) -> None:
        if not self.isVisible() or self._is_text_input_focused():
            return
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._set_shortcuts_active(True)
        QTimer.singleShot(0, self._focus_canvas_if_ready)
        self._schedule_sam_precompute()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        super().hideEvent(event)
        self._sam_precompute_timer.stop()
        self._sam_hover_timer.stop()
        self._pending_sam_hover_pos = None
        self.canvas.clear_sam_hover_preview()
        self.canvas.set_space_pressed(False)
        self._set_shortcuts_active(False)

    # ------------------------------------------------------------------
    # 对外兼容公共接口
    # ------------------------------------------------------------------
    def ensure_mounted(self) -> bool:
        """原生工作台随主窗口同步创建完成，调用本方法始终幂等返回 `True`。"""
        return True

    def apply_device_info(self, info: DeviceInfo) -> None:
        """接收主窗口后台硬件探测结果，供本地 SAM 贴边收框、点选标注与悬停预览默认开关使用。"""
        self.device_info = info
        if not self._sam_hover_user_toggled:
            self.sam_hover_preview_chk.setChecked(
                bool(info.cuda_available and self.settings_store.preferences.default_prefer_gpu)
            )

    def set_audit_weights_path(self, weights_path: str) -> None:
        """记录最近一次训练产出的 `best.pt` 权重路径，供模型反查弹窗自动预填。"""
        clean = (weights_path or "").strip()
        if clean:
            self._audit_weights_path = clean

    def set_review_config_provider(self, provider: Callable[[], Any] | None) -> None:
        """注入历史兼容的审阅配置回调（优先使用全局 `settings_store` 与 `review_guidance_provider`）。"""
        self._review_config_provider = provider

    def set_review_guidance_provider(
        self, provider: Callable[[], tuple[list[str], str]] | None
    ) -> None:
        """注入第 3 页类别清单与辅助判定规则获取回调，供单框 AI 精修同步业务口径。"""
        self._review_guidance_provider = provider

    def apply_general_preferences(self, prefs: AppPreferences) -> None:
        """将全局通用设置中的工作台默认偏好应用到工具栏复选框、标签样式、画框行为、准星样式、透明度与画后搜类开关。"""
        self.auto_save_chk.setChecked(bool(prefs.workbench_auto_save))
        self.show_labels_chk.setChecked(bool(prefs.workbench_show_labels))
        self.canvas.set_label_font_size(prefs.workbench_label_font_size)
        self.canvas.set_label_position(prefs.workbench_label_position)
        self._exit_draw_after_box = bool(prefs.workbench_exit_draw_after_box)
        self.keep_view_chk.setChecked(bool(prefs.workbench_keep_view))
        self.canvas.set_crosshair_color(prefs.workbench_crosshair_color)
        self.canvas.set_crosshair_style(
            dashed=prefs.workbench_crosshair_dashed, halo=prefs.workbench_crosshair_halo
        )
        self.canvas.set_crosshair_dash(prefs.workbench_crosshair_dash)
        self.canvas.set_box_opacity(
            fill=prefs.workbench_box_fill_opacity,
            stroke=prefs.workbench_box_stroke_opacity,
        )
        self._refresh_box_opacity_button()
        self.prompt_label_after_draw_chk.blockSignals(True)
        try:
            self.prompt_label_after_draw_chk.setChecked(bool(prefs.workbench_prompt_label_after_draw))
        finally:
            self.prompt_label_after_draw_chk.blockSignals(False)
        set_custom_label_colors(prefs.workbench_class_colors)
        if not self._applying_layout_prefs:
            self._applying_layout_prefs = True
            try:
                desired_mode = normalize_workbench_sidebar_mode(prefs.workbench_sidebar_mode)
                desired_tab = normalize_workbench_sidebar_tab(prefs.workbench_sidebar_tab)
                desired_vis = bool(prefs.workbench_sidebar_visible)
                if self._focus_mode:
                    self._focus_prev_sidebar_visible = desired_vis
                    self._active_sidebar_tab = desired_tab
                    if desired_mode != self._sidebar_mode:
                        self._sidebar_mode = desired_mode
                        self._apply_sidebar_layout(persist=False)
                    else:
                        self._sync_side_rail_visuals()
                else:
                    need_relayout = (
                        desired_mode != self._sidebar_mode
                        or desired_tab != self._active_sidebar_tab
                        or desired_vis != self._sidebar_visible
                    )
                    if need_relayout:
                        self._sidebar_mode = desired_mode
                        self._active_sidebar_tab = desired_tab
                        self._sidebar_visible = desired_vis
                        self._apply_sidebar_layout(persist=False)
            finally:
                self._applying_layout_prefs = False
        self._refresh_new_class_color_button()
        self._refresh_class_counts()
        self._refresh_active_class_button()
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )
        self.canvas.viewport().update()
        if self._health_dialog is not None and self._health_dialog.isVisible():
            scope = self._health_dialog.current_scope()
            self._health_dialog.sync_scope_options(initial_scope=scope, trigger_rescan=False)
            self._health_dialog.update_report(self._build_dataset_health_report(scope))

    def _on_general_settings_changed(self) -> None:
        self.apply_general_preferences(self.settings_store.preferences)
        self._on_sam_settings_changed()

    def _on_sam_settings_changed(self) -> None:
        """响应全局 SAM 权重或 GPU 偏好切换：清理不再使用的旧模型缓存并刷新按钮提示。"""
        self._refresh_ai_tooltips()
        active_key = (self._resolve_sam_model_name(), self._resolve_sam_device())
        stale_refiners: list[Any] = []
        with self._sam_refiner_lock:
            for key in list(self._sam_refiner_cache.keys()):
                if key != active_key:
                    stale_refiners.append(self._sam_refiner_cache.pop(key))
        for refiner in stale_refiners:
            clear_fn = getattr(refiner, "clear_image_cache", None)
            if callable(clear_fn):
                clear_fn()

    def clear_sam_feature_cache(self, *, drop_models: bool = False) -> None:
        """释放工作台本地 SAM 图像特征与解码像素缓存；`drop_models=True` 时一并卸载已缓存模型实例。"""
        self._sam_precompute_timer.stop()
        with self._sam_bgr_lock:
            self._sam_bgr_cache.clear()
        with self._sam_refiner_lock:
            refiners = list(self._sam_refiner_cache.values())
            if drop_models:
                self._sam_refiner_cache.clear()
        for refiner in refiners:
            clear_fn = getattr(refiner, "clear_image_cache", None)
            if callable(clear_fn):
                clear_fn()

    def is_current_image_sam_cached(self) -> bool:
        """返回当前显示的图片是否已命中当前 SAM 模型的视觉特征缓存。"""
        if self._doc is None:
            return False
        cache_key = (self._resolve_sam_model_name(), self._resolve_sam_device())
        with self._sam_refiner_lock:
            refiner = self._sam_refiner_cache.get(cache_key)
        if refiner is None:
            return False
        has_fn = getattr(refiner, "has_cached_image", None)
        if not callable(has_fn):
            return False
        return bool(has_fn(_build_sam_image_key(self._doc.image_path)))

    def running_sam_precompute_workers(self) -> list[QThread]:
        """返回仍在运行的只读后台 SAM 预编码与悬停预览线程列表，供主窗口退出时静默等待收尾。"""
        return [
            w
            for w in (self.sam_precompute_worker, self.sam_hover_worker)
            if w is not None and w.isRunning()
        ]

    def _refresh_ai_tooltips(self) -> None:
        """按全局共享设置动态刷新 SAM 与 AI 修框按钮提示，一眼可见当前生效模型。"""
        prefs = self.settings_store.preferences
        sam_name = prefs.sam_model_name or "sam2.1_t.pt"
        llm_summary = format_llm_summary(prefs)
        self.sam_refine_btn.setToolTip(
            f"调用本地 SAM ({sam_name}) 对当前选中框（未选中时对整图全部框）执行像素级轮廓贴边收紧；可在右上角「⚙ 设置」更换权重"
        )
        self.box_sam_inline_btn.setToolTip(f"使用本地 SAM ({sam_name}) 对当前选中框做像素级贴边收紧")
        self.sam_point_mode_btn.setToolTip(
            f"本地 SAM ({sam_name}) 点选标注模式 (Q)：左键点击漏标目标生成贴边预览框，右键排除武器/特效，Enter 确认落框，Backspace 撤点，Esc 取消"
        )
        ai_tip = (
            f"使用全局 AI 模型（{llm_summary}）对当前选中框做局部放大精修（极省 Token；快捷键 G；可在右上角「⚙ 设置」修改模型与 Key）"
        )
        self.llm_fix_btn.setToolTip(ai_tip)
        self.box_llm_fix_inline_btn.setToolTip(ai_tip)

    def current_directory(self) -> Path | None:
        """返回工作台当前打开的图片目录；若尚未打开任何目录则返回 `None`。"""
        return self._current_dir

    def current_image_path(self) -> Path | None:
        """返回当前正在查看的图片绝对路径；尚未加载图片时返回 `None`。"""
        return self._doc.image_path if self._doc is not None else None

    def load_classes_file(self, classes_file: Path) -> int:
        """从 `classes.txt` 读取类别列表并同步更新右侧类别清单。"""
        labels = load_classes_txt(classes_file)
        if not labels:
            return 0
        self._merge_classes(labels, replace_order=True)
        self._last_classes_file = classes_file.resolve()
        return len(labels)

    def open_directory(
        self,
        dir_path: Path,
        classes_file: Path | None = None,
        select_image: Path | None = None,
    ) -> bool:
        """打开指定图片目录（递归子目录），预载类别清单并可选直接定位到单张图片。"""
        target_dir = dir_path.resolve()
        if not target_dir.is_dir():
            QMessageBox.warning(self, "目录不存在", f"图片目录不存在：\n{target_dir}")
            return False

        if not self._may_continue():
            return False

        # 已通过未保存保护校验，清空旧文档引用，确保刷新同目录同单图时强制重读磁盘最新 .json
        if self._current_dir != target_dir:
            if self.audit_llm_worker is not None and self.audit_llm_worker.isRunning():
                self.audit_llm_worker.cancel()
            self._pixmap_cache.clear()
            self._hidden_classes.clear()
            self._hidden_classes_order.clear()
            self.canvas.set_hidden_classes(set())
            self.clear_audit_result(refresh_list=False)
            self._discard_undo_stack.clear()
        self._reset_box_visibility_state()
        self._locked_box_indices.clear()
        self._doc = None
        self._dirty = False
        self._last_nudge_key = None
        self._sam_point_req_id += 1
        self._sam_hover_req_id += 1
        self._sam_hover_timer.stop()
        self._pending_sam_hover_pos = None
        self._last_sam_hover_pos = None
        self._pending_sam_point_request = None
        self._pending_sam_refine_request = None
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._reset_box_visibility_state()
        self._locked_box_indices.clear()

        images = scan_labeling_directory(target_dir, recursive=True)
        self._current_dir = target_dir
        self._all_images = images
        self._status_map = {}
        self._discarded_count = count_discarded_images(target_dir)

        discovered_labels: list[str] = []
        for img_path in images:
            summary = inspect_image_status(img_path)
            self._status_map[img_path] = summary
            for lbl in summary.labels:
                if lbl not in discovered_labels:
                    discovered_labels.append(lbl)

        # 按“显式 classes_file > 目录内 classes.txt > 已有 .json 出现的类别”顺序合并类别
        loaded_from_file: list[str] = []
        if classes_file is not None and classes_file.is_file():
            loaded_from_file = load_classes_txt(classes_file)
            if loaded_from_file:
                self._last_classes_file = classes_file.resolve()
        elif (target_dir / "classes.txt").is_file():
            loaded_from_file = load_classes_txt(target_dir / "classes.txt")
            if loaded_from_file:
                self._last_classes_file = (target_dir / "classes.txt").resolve()

        if loaded_from_file:
            merged = list(loaded_from_file)
            for lbl in discovered_labels:
                if lbl not in merged:
                    merged.append(lbl)
            self._merge_classes(merged, replace_order=True)
        elif discovered_labels:
            self._merge_classes(discovered_labels, replace_order=False)

        self._watch_directory(target_dir)

        # 重置筛选以保证指定目标单图可见
        self._syncing_lists = True
        try:
            self.file_search.clear()
            self.status_filter_combo.setCurrentIndex(0)
        finally:
            self._syncing_lists = False
        self._apply_file_filter(keep_current=False)

        if not images:
            self._doc = None
            self._dirty = False
            self._undo_stack.clear()
            self._redo_stack.clear()
            self.canvas.clear_image()
            self._refresh_shape_list()
            self._refresh_review_banner()
            self._refresh_footer_and_title()
            self._refresh_discard_bar()
            self._refresh_action_states()
            if self._discarded_count > 0:
                self.status_label.set_display_and_full_text(
                    f"无待标图（隔离区 {self._discarded_count} 张）",
                    f"当前目录无待标注图片（另有 {self._discarded_count} 张位于 {DISCARDED_SUBDIR_NAME}/）：{target_dir}",
                    tooltip=f"当前目录无待标注图片（另有 {self._discarded_count} 张位于 {DISCARDED_SUBDIR_NAME}/）：{target_dir}",
                )
            else:
                self.status_label.set_display_and_full_text(
                    f"无图片：{target_dir.name or str(target_dir)}",
                    f"当前目录无图片：{target_dir}",
                    tooltip=f"当前目录无图片：{target_dir}",
                )
            return True

        target_img = images[0]
        if select_image is not None:
            resolved_sel = select_image.resolve()
            if resolved_sel in self._status_map:
                target_img = resolved_sel
            elif resolved_sel.is_file():
                # 兜底：若目标单图不在扫描结果中，按同文件加入列表首位
                self._all_images.insert(0, resolved_sel)
                self._status_map[resolved_sel] = inspect_image_status(resolved_sel)
                self._apply_file_filter(keep_current=False)
                target_img = resolved_sel

        self._select_image_in_list(target_img)
        self._refresh_discard_bar()
        if self.isVisible():
            QTimer.singleShot(0, self._focus_canvas_if_ready)
        return True

    def open_next_image(self) -> bool:
        """在当前筛选文件列表中切换到下一张图片。"""
        if not self._filtered_images:
            return False
        cur_row = self.file_list.currentRow()
        if cur_row < 0:
            self.file_list.setCurrentRow(0)
            return True
        if cur_row + 1 < len(self._filtered_images):
            self.file_list.setCurrentRow(cur_row + 1)
            return True
        self.save_state_label.setText("已是列表最后一张")
        return False

    def open_prev_image(self) -> bool:
        """在当前筛选文件列表中切换到上一张图片。"""
        if not self._filtered_images:
            return False
        cur_row = self.file_list.currentRow()
        if cur_row > 0:
            self.file_list.setCurrentRow(cur_row - 1)
            return True
        self.save_state_label.setText("已是列表第一张")
        return False

    def open_next_unlabeled_image(self) -> bool:
        """循环跳转到当前筛选列表中的下一张未标注或待复核图片。"""
        total = len(self._filtered_images)
        if total == 0:
            return False
        cur_row = self.file_list.currentRow()
        start = 0 if cur_row < 0 else (cur_row + 1) % total
        for step in range(total):
            idx = (start + step) % total
            img_path = self._filtered_images[idx]
            summary = self._status_map.get(img_path) or inspect_image_status(img_path)
            if summary.status_key in ("unlabeled", "review"):
                if idx == cur_row:
                    self.save_state_label.setText("当前已是唯一未标注/待复核图片")
                else:
                    self.file_list.setCurrentRow(idx)
                self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
                return True
        self.save_state_label.setText("当前列表已全部标注完成 ✓")
        self.canvas.show_hud_message("当前列表已全部标注完成 ✓", color="#2da44e")
        return False

    def _on_jump_to_index(self) -> None:
        raw = self.jump_index_edit.text().strip()
        if not raw or not self._filtered_images:
            self.jump_index_edit.clear()
            self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        try:
            num = int(raw)
        except ValueError:
            self.jump_index_edit.clear()
            self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        target_row = max(0, min(len(self._filtered_images) - 1, num - 1))
        self.jump_index_edit.clear()
        self.file_list.setCurrentRow(target_row)
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def save_current_annotation(self, *, force: bool = False) -> bool:
        """保存当前图片标注到同名 `.json`；无改动且非 `force` 时直接返回 `True`。"""
        if self._doc is None:
            return True
        if not self._dirty and not force:
            return True

        self._suppress_watch_until = time.monotonic() + 0.8
        try:
            save_image_annotation(self._doc)
        except OSError as exc:
            QMessageBox.warning(self, "保存失败", f"无法写入标注文件：\n{self._doc.json_path}\n{exc}")
            return False

        self._dirty = False
        self._update_single_image_status(self._doc.image_path)
        self._refresh_footer_and_title()
        self.save_state_label.setText(f"已保存 {self._doc.json_path.name}")
        if self._current_dir is not None:
            self.annotations_changed.emit(str(self._current_dir))
        return True

    def prepare_for_close(self) -> bool:
        """在主窗口退出前处理未保存标注修改并安全停止运行中的 SAM 与单框 AI 精修线程。"""
        if not self._may_continue():
            return False
        self._sam_precompute_timer.stop()
        self._sam_hover_timer.stop()
        self._sam_point_req_id += 1
        self._sam_hover_req_id += 1
        self._pending_sam_hover_pos = None
        self._pending_sam_point_request = None
        self._pending_sam_refine_request = None
        if self.llm_fix_worker is not None and self.llm_fix_worker.isRunning():
            self.llm_fix_worker.cancel()
        if self.audit_llm_worker is not None and self.audit_llm_worker.isRunning():
            self.audit_llm_worker.cancel()
        for worker in (
            self.sam_precompute_worker,
            self.sam_hover_worker,
            self.sam_worker,
            self.sam_point_worker,
            self.llm_fix_worker,
            self.audit_llm_worker,
        ):
            if worker is not None and worker.isRunning():
                worker.wait(3000)
        if self._health_dialog is not None:
            self._health_dialog.close()
        if self._shortcut_help_dlg is not None:
            self._shortcut_help_dlg.close()
        return True

    # ------------------------------------------------------------------
    # 目录监听与未保存保护
    # ------------------------------------------------------------------
    def _watch_directory(self, dir_path: Path) -> None:
        existing = self._watcher.directories()
        if existing:
            self._watcher.removePaths(existing)
        if dir_path.is_dir():
            self._watcher.addPath(str(dir_path))

    def _on_watched_dir_changed(self, _path: str) -> None:
        if time.monotonic() < self._suppress_watch_until:
            return
        self._debounce_timer.start()

    def _emit_annotations_changed(self) -> None:
        if self._current_dir is not None:
            self.annotations_changed.emit(str(self._current_dir))

    def _may_continue(self) -> bool:
        """切图、切换目录或关闭前核查未保存改动：自动保存开启时直接静默保存，否则弹出询问。"""
        if self._doc is None or not self._dirty:
            return True
        if self.auto_save_chk.isChecked():
            return self.save_current_annotation(force=True)
        reply = QMessageBox.question(
            self,
            "保存标注修改",
            f"当前图片「{self._doc.image_path.name}」的标注尚未保存，是否先保存？",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Save:
            return self.save_current_annotation(force=True)
        if reply == QMessageBox.StandardButton.Discard:
            self._dirty = False
            return True
        return False

    # ------------------------------------------------------------------
    # 图片加载与文件列表渲染
    # ------------------------------------------------------------------
    def _format_file_item_text(self, img_path: Path, summary: ImageStatusSummary) -> str:
        rel = img_path.name
        if self._current_dir is not None:
            try:
                rel = str(img_path.relative_to(self._current_dir)).replace("\\", "/")
            except ValueError:
                rel = img_path.name

        key = summary.status_key
        base_text = rel
        if key in ("labeled", "review"):
            base_text = f"{rel}  [{summary.box_count}]"
        elif key == "empty":
            base_text = f"{rel}  [0]"
        if summary.has_issue:
            base_text = f"{base_text}  ⚑"

        report = self._audit_report_map.get(img_path.resolve())
        if report is not None and report.has_issues:
            badge = report.compact_badge()
            if badge:
                return f"{base_text}  · {badge}"
        return base_text

    def _style_file_item(self, item: QListWidgetItem, summary: ImageStatusSummary, img_path: Path | None = None) -> None:
        if img_path is not None:
            report = self._audit_report_map.get(img_path.resolve())
            if report is not None and report.has_issues:
                item.setForeground(QColor("#c2410c"))
                return
        key = summary.status_key
        if key == "review":
            item.setForeground(QColor("#9a6700"))
        elif key == "labeled":
            item.setForeground(QColor("#1a7f37"))
        elif key == "empty":
            item.setForeground(QColor("#0969da"))
        else:
            item.setForeground(QColor("#57606a"))

    def _apply_file_filter(self, *_args: Any, keep_current: bool = True) -> None:
        if self._syncing_lists:
            return
        cur_img = self._doc.image_path if (keep_current and self._doc is not None) else None
        keyword = self.file_search.text().strip().lower()
        mode = self.status_filter_combo.currentData() or "all"

        filtered: list[Path] = []
        for img_path in self._all_images:
            summary = self._status_map.get(img_path) or inspect_image_status(img_path)
            if mode == "audit":
                report = self._audit_report_map.get(img_path.resolve())
                if report is None or not report.has_issues:
                    continue
            elif mode == "issue":
                if not summary.has_issue:
                    continue
            elif mode != "all" and summary.status_key != mode:
                continue
            if keyword:
                rel_str = str(img_path).lower()
                if self._current_dir is not None:
                    try:
                        rel_str = str(img_path.relative_to(self._current_dir)).lower()
                    except ValueError:
                        pass
                if keyword not in rel_str:
                    continue
            filtered.append(img_path)

        # 反查结果生效时按异常严重度降序置顶，异常分相同的保持原有目录顺序
        if self._audit_report_map:
            order_idx = {p: i for i, p in enumerate(filtered)}
            filtered.sort(
                key=lambda p: (
                    -(
                        self._audit_report_map[p.resolve()].anomaly_score
                        if p.resolve() in self._audit_report_map
                        else 0.0
                    ),
                    order_idx[p],
                )
            )

        self._filtered_images = filtered
        if not self._all_images:
            if self._current_dir is None:
                self.file_list.set_empty_text(
                    "尚未打开图片目录\n点击左上角「打开目录」选择图片文件夹"
                )
            else:
                self.file_list.set_empty_text(
                    "当前目录暂无支持的图片\n支持 jpg / png / bmp / webp 等格式"
                )
        elif not filtered:
            self.file_list.set_empty_text("当前筛选条件下无匹配图片\n请调整搜索词或状态筛选")
        self._syncing_lists = True
        try:
            self.file_list.clear()
            target_row = -1
            for idx, img_path in enumerate(filtered):
                summary = self._status_map[img_path]
                item = QListWidgetItem(
                    _make_status_dot_icon(summary.status_key, verified=summary.is_verified),
                    self._format_file_item_text(img_path, summary),
                )
                item.setData(Qt.ItemDataRole.UserRole, str(img_path))
                tip_lines = [str(img_path)]
                if summary.has_issue:
                    tip_lines.append(f"待确认问题：{summary.issue_note or '已标记待确认'}")
                report = self._audit_report_map.get(img_path.resolve())
                if report is not None and report.has_issues:
                    tip_lines.append(report.headline_summary())
                item.setToolTip("\n".join(tip_lines))
                self._style_file_item(item, summary, img_path)
                self.file_list.addItem(item)
                if cur_img is not None and img_path == cur_img:
                    target_row = idx
            if target_row >= 0:
                self.file_list.setCurrentRow(target_row)
        finally:
            self._syncing_lists = False
        self._refresh_progress_summary()

    def _select_image_in_list(self, img_path: Path) -> None:
        resolved = img_path.resolve()
        for row, p in enumerate(self._filtered_images):
            if p == resolved:
                if self.file_list.currentRow() == row:
                    self._load_image(resolved)
                else:
                    self.file_list.setCurrentRow(row)
                return
        self._load_image(resolved)

    def _on_file_row_changed(self, row: int) -> None:
        if self._syncing_lists:
            return
        if not (0 <= row < len(self._filtered_images)):
            return
        target = self._filtered_images[row]
        if self._doc is not None and self._doc.image_path == target:
            return
        if not self._may_continue():
            # 取消切图：回滚文件列表选中行到当前文档
            if self._doc is not None:
                self._syncing_lists = True
                try:
                    for idx, p in enumerate(self._filtered_images):
                        if p == self._doc.image_path:
                            self.file_list.setCurrentRow(idx)
                            break
                finally:
                    self._syncing_lists = False
            return
        self._load_image(target)

    def _load_image_pixmap_cached(self, image_path: Path) -> tuple[QPixmap, int, int]:
        """按路径与文件修改时间缓存近期浏览图片，减少往返切图解码延迟（最多保留 8 张）。"""
        resolved = image_path.resolve()
        try:
            st = resolved.stat()
            cache_key = (resolved, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return load_image_pixmap(resolved)

        cached = self._pixmap_cache.get(cache_key)
        if cached is not None:
            self._pixmap_cache.move_to_end(cache_key)
            return cached

        loaded = load_image_pixmap(resolved)
        if not loaded[0].isNull():
            self._pixmap_cache[cache_key] = loaded
            while len(self._pixmap_cache) > _PIXMAP_CACHE_MAX:
                self._pixmap_cache.popitem(last=False)
        return loaded

    def _load_image(self, image_path: Path) -> None:
        preserve_view = (
            self.keep_view_chk.isChecked()
            and self.canvas.image_width > 0
            and self.canvas.image_height > 0
        )
        prev_scale = 1.0
        prev_center = QPointF()
        prev_fit = True
        prev_size = (0, 0)
        if preserve_view:
            prev_scale, prev_center, prev_fit = self.canvas.get_view_state()
            prev_size = (self.canvas.image_width, self.canvas.image_height)

        pix, w, h = self._load_image_pixmap_cached(image_path)
        doc = load_image_annotation(image_path, image_size=(w, h) if (w > 0 and h > 0) else None)
        self._doc = doc
        self._dirty = False
        self._last_nudge_key = None
        self._sam_point_req_id += 1
        self._sam_hover_req_id += 1
        self._sam_hover_timer.stop()
        self._pending_sam_hover_pos = None
        self._last_sam_hover_pos = None
        self._pending_sam_point_request = None
        self._pending_sam_refine_request = None
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._reset_box_visibility_state()
        self._locked_box_indices.clear()

        # 把当前图片新出现的类别纳入右侧清单
        new_labels = [b.label for b in doc.boxes if b.label and b.label not in self._classes]
        if new_labels:
            self._merge_classes(new_labels, replace_order=False)

        self.canvas.set_image(
            pix,
            doc.image_width,
            doc.image_height,
            auto_fit=not preserve_view,
        )
        if (
            preserve_view
            and not pix.isNull()
            and doc.image_width > 0
            and doc.image_height > 0
        ):
            if prev_fit:
                self.canvas.fit_to_window()
            else:
                if (doc.image_width, doc.image_height) == prev_size:
                    target_center = prev_center
                else:
                    target_center = QPointF(
                        prev_center.x() * float(doc.image_width) / max(1, prev_size[0]),
                        prev_center.y() * float(doc.image_height) / max(1, prev_size[1]),
                    )
                self.canvas.restore_view_state(prev_scale, target_center, fit_mode=False)

        self.canvas.set_boxes(doc.boxes, selected_index=-1)
        self.canvas.set_hidden_classes(self._hidden_classes)
        self.canvas.set_hidden_box_indices(self._hidden_box_indices)
        self.canvas.set_locked_box_indices(self._locked_box_indices)
        self.canvas.set_min_confidence(self.conf_threshold_slider.value() / 100.0)
        self._refresh_onion_skin_overlay()
        self._refresh_class_counts()
        self._refresh_shape_list()
        self._refresh_confidence_filter_bar()
        self._refresh_review_banner()
        self._refresh_audit_banner_and_overlays()
        self._refresh_footer_and_title()
        self._refresh_action_states()
        self._refresh_progress_summary()
        self._schedule_sam_precompute()

    def _update_single_image_status(self, image_path: Path) -> None:
        resolved = image_path.resolve()
        summary = inspect_image_status(resolved)
        self._status_map[resolved] = summary
        for row, p in enumerate(self._filtered_images):
            if p == resolved:
                item = self.file_list.item(row)
                if item is not None:
                    item.setIcon(
                        _make_status_dot_icon(summary.status_key, verified=summary.is_verified)
                    )
                    item.setText(self._format_file_item_text(resolved, summary))
                    self._style_file_item(item, summary, resolved)
                break
        self._refresh_progress_summary()

    def _on_status_pill_clicked(self, status_key: str) -> None:
        """点击进度卡上的彩色状态药丸：切换至对应状态筛选，再次点击当前已激活项恢复「全部」。"""
        cur_filter = str(self.status_filter_combo.currentData() or "all")
        target_filter = "all" if cur_filter == status_key else status_key
        idx = self.status_filter_combo.findData(target_filter)
        if idx >= 0:
            self.status_filter_combo.setCurrentIndex(idx)

    def _compute_total_boxes_count(self) -> int:
        """统计当前目录全部标注框总数（含当前图内存态未落盘改动，供进度卡实时显示）。"""
        total_boxes = sum(int(s.box_count) for s in self._status_map.values())
        if self._doc is not None:
            cur_resolved = self._doc.image_path.resolve()
            summary = self._status_map.get(cur_resolved)
            if summary is not None:
                total_boxes += len(self._doc.boxes) - int(summary.box_count)
            else:
                total_boxes += len(self._doc.boxes)
        return max(0, total_boxes)

    def _refresh_progress_summary(self) -> None:
        total = len(self._all_images)
        if total == 0:
            empty_msg = "当前目录无图片" if self._current_dir else "尚未打开目录"
            self.progress_percent_label.setText(empty_msg)
            self.progress_summary_label.setText("")
            self.current_pos_label.setText("")
            self.progress_bar.set_segments(0, 0, 0)
            self.progress_bar.setToolTip("")
            self.progress_card.setToolTip("")
            self.status_pills_widget.setVisible(False)
            for pbtn in self.status_pill_buttons.values():
                pbtn.setVisible(False)
                pbtn.setChecked(False)
            self.footer_progress_label.setVisible(False)
            self.footer_progress_label.setText("")
            self._refresh_side_rail_badges()
            return

        labeled = sum(1 for s in self._status_map.values() if s.status_key == "labeled")
        empty = sum(1 for s in self._status_map.values() if s.status_key == "empty")
        review = sum(1 for s in self._status_map.values() if s.status_key == "review")
        issue_cnt = sum(1 for s in self._status_map.values() if s.has_issue)
        unlabeled = max(0, total - labeled - empty - review)
        done_count = labeled + empty
        total_boxes = self._compute_total_boxes_count()
        pct = int(round(done_count * 100.0 / total))

        self.progress_bar.set_segments(done_count, review, total)
        detail_tip = (
            f"目录进度：{done_count}/{total} 张已完成（{pct}%），累计 {total_boxes} 个标注框\n"
            f"已标 {labeled} · 空图 {empty} · 待复核 {review} · 未标注 {unlabeled}"
            + (f" · 待确认问题 {issue_cnt}" if issue_cnt else "")
        )
        self.progress_bar.setToolTip(detail_tip)
        self.progress_card.setToolTip(detail_tip)

        # 1) 进度卡顶行：大号加粗百分比 + 已完成/总图与累计框数
        pct_color = "#1a7f37" if pct > 0 else "#57606a"
        self.progress_percent_label.setText(
            f"<span style='color:#57606a;font-size:11px;'>完成 </span>"
            f"<span style='color:{pct_color};font-size:13px;font-weight:700;'>{pct}%</span>"
        )
        self.progress_summary_label.setText(
            f"<span style='color:#24292f;font-size:12px;font-weight:700;'>{done_count}</span>"
            f"<span style='color:#57606a;font-size:11px;'>/</span>"
            f"<span style='color:#24292f;font-size:12px;font-weight:700;'>{total}</span>"
            f"<span style='color:#57606a;font-size:11px;'>张 · </span>"
            f"<span style='color:#0550ae;font-size:12px;font-weight:700;'>{total_boxes}</span>"
            f"<span style='color:#57606a;font-size:11px;'>框</span>"
        )

        # 2) 彩色可点击状态小药丸（非零项或当前正筛选的项才展示，最多每行 3 项自动整齐折行）
        cur_filter = str(self.status_filter_combo.currentData() or "all")
        pill_specs: tuple[tuple[str, str, int], ...] = (
            ("labeled", "已标", labeled),
            ("review", "待核", review),
            ("unlabeled", "未标", unlabeled),
            ("empty", "空", empty),
            ("issue", "问题", issue_cnt),
        )
        while self._status_pills_lay.count():
            item = self._status_pills_lay.takeAt(0)
            if item is None:
                break
        visible_pills: list[QPushButton] = []
        for pkey, plabel, pcnt in pill_specs:
            pbtn = self.status_pill_buttons[pkey]
            show_pill = pkey == "labeled" or pcnt > 0 or cur_filter == pkey
            pbtn.setText(f"{plabel} {pcnt}")
            pbtn.setChecked(cur_filter == pkey)
            if show_pill:
                visible_pills.append(pbtn)
            else:
                pbtn.setVisible(False)
        if visible_pills:
            cols = 3
            for idx, pbtn in enumerate(visible_pills):
                self._status_pills_lay.addWidget(pbtn, idx // cols, idx % cols)
                pbtn.setVisible(True)
            self.status_pills_widget.setVisible(True)
        else:
            self.status_pills_widget.setVisible(False)

        # 3) 跳转行左侧当前序号指示（当前序数与总张数统一加粗）
        pos = self.file_list.currentRow() + 1 if self.file_list.currentRow() >= 0 else 0
        shown = len(self._filtered_images)
        if shown == total:
            self.current_pos_label.setText(
                f"第 <span style='color:#24292f;font-weight:700;'>{pos}</span>"
                f" / <span style='color:#24292f;font-weight:700;'>{total}</span> 张"
            )
        else:
            self.current_pos_label.setText(
                f"筛 <span style='color:#0550ae;font-weight:700;'>{pos}</span>"
                f"/<span style='color:#24292f;font-weight:700;'>{shown}</span>"
                f" (共<span style='color:#24292f;font-weight:700;'>{total}</span>)"
            )

        # 4) 底栏常驻总进度徽章（收起侧栏 / 切至目标框或类别页签 / 专注模式下随时一眼可见）
        done_html = (
            f"已标 <span style='color:#1a7f37;font-weight:700;'>{done_count}</span>"
            f"<span style='color:#57606a;'>/</span>"
            f"<span style='color:#24292f;font-weight:700;'>{total}</span>"
            f" <span style='color:{pct_color};font-weight:700;'>({pct}%)</span>"
        )
        extra_tail = ""
        if review > 0:
            extra_tail = f" · <span style='color:#9a6700;font-weight:700;'>待核 {review}</span>"
        elif unlabeled > 0:
            extra_tail = f" · <span style='color:#24292f;font-weight:700;'>未标 {unlabeled}</span>"
        if self._focus_mode:
            self.footer_progress_label.setText(f"{done_html}{extra_tail}")
        else:
            self.footer_progress_label.setText(
                f"图 <span style='color:#24292f;font-weight:700;'>{pos}</span>"
                f"/<span style='color:#24292f;font-weight:700;'>{shown}</span> · "
                f"{done_html}{extra_tail}"
            )
        self.footer_progress_label.setToolTip(detail_tip + "\n（点击展开右侧图片列表面板）")
        self.footer_progress_label.setVisible(True)

        self.rail_files_btn.setToolTip(
            f"图片列表与进度面板 (Alt+3 / Ctrl+F 搜图)\n{detail_tip}"
        )
        self._refresh_side_rail_badges()

    def _refresh_review_banner(self) -> None:
        if self._doc is None:
            self.review_banner.setVisible(False)
            return
        parts: list[str] = []
        if self._doc.has_issue:
            parts.append(f"⚑ 待确认问题：{self._doc.issue_note or '已标记待人工确认'}")
        if self._doc.has_missing_hint or self._doc.missing_note:
            note = self._doc.missing_note or "上游 LLM 怀疑本图可能存在漏标或待确认目标，请人工检查。"
            parts.append(f"⚠ AI 复核提醒：{note}")
        if parts:
            self.review_banner_label.setText("\n".join(parts))
            self.review_banner.setVisible(True)
        else:
            self.review_banner.setVisible(False)

    # ------------------------------------------------------------------
    # 模型反查脏标注 / 漏标（迷你 FiftyOne 联动）与 LLM 自动解决
    # ------------------------------------------------------------------
    def _on_audit_btn_context_menu(self, pos) -> None:
        """右键「反查」按钮快速按「目录全部 / 当前筛选 / 仅当前图片」打开模型反查弹窗。"""
        if not self._all_images:
            return
        menu = QMenu(self)
        act_all = menu.addAction(f"反查当前目录全部（{len(self._all_images)} 张）")
        act_filtered = menu.addAction(f"反查当前筛选结果（{len(self._filtered_images)} 张）")
        act_filtered.setEnabled(bool(self._filtered_images))
        cur_img = self.current_image_path()
        act_cur = menu.addAction(
            f"仅反查当前图片（{cur_img.name}）" if cur_img is not None else "仅反查当前图片"
        )
        act_cur.setEnabled(cur_img is not None)
        chosen = menu.exec(self.audit_btn.mapToGlobal(pos))
        if chosen is act_all:
            self._on_open_label_audit_dialog(initial_scope="all")
        elif chosen is act_filtered:
            self._on_open_label_audit_dialog(initial_scope="filtered")
        elif chosen is act_cur:
            self._on_open_label_audit_dialog(initial_scope="current")

    def _on_open_label_audit_dialog(self, initial_scope: str = "all") -> None:
        """弹出模型反查配置与扫描对话框，支持范围选择、按异常度置顶排序与 LLM 自动解决。"""
        if not self._all_images:
            QMessageBox.information(self, "提示", "请先打开包含图片的标注目录。")
            return
        if not self._may_continue():
            return
        dlg = LabelAuditDialog(
            list(self._all_images),
            self.workspace_root,
            filtered_images=list(self._filtered_images),
            current_image=self.current_image_path(),
            initial_scope=initial_scope,
            default_weights=self._audit_weights_path,
            device=self._resolve_sam_device(),
            gpu_guard=self.gpu_guard,
            predictor_override=self._audit_predictor_override,
            llm_fix_context_provider=lambda: self._build_autofix_llm_context(include_current_doc=True),
            parent=self,
        )
        dlg.llm_fix_applied.connect(
            lambda res: self._on_external_autofix_applied(res, from_audit=True)
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.audit_result is not None:
            chosen_w = dlg.weights_picker.text().strip()
            if chosen_w:
                self._audit_weights_path = chosen_w
            self.apply_audit_result(dlg.audit_result)

    def apply_audit_result(self, result: LabelAuditResult) -> None:
        """将模型反查结果应用到工作台：按异常严重度排序图片列表、切入异常筛选并渲染预测幽灵框。"""
        self._audit_result = result
        self._audit_report_map = {
            p.resolve(): rep for p, rep in result.report_map.items()
        }
        flagged = sum(1 for r in self._audit_report_map.values() if r.has_issues)
        self._sync_audit_filter_option(flagged)

        if flagged > 0:
            self.activate_sidebar_tab("files", expand=True, persist=False)
            self.audit_summary_label.setText(
                f"反查异常 {flagged} 张（漏{result.total_missing} 错类{result.total_wrong_label} "
                f"误标{result.total_spurious} 偏移{result.total_misaligned}）"
            )
            self.audit_llm_fix_all_btn.setVisible(True)
            self.audit_summary_bar.setVisible(True)
            audit_idx = self.status_filter_combo.findData("audit")
            if audit_idx >= 0:
                self._syncing_lists = True
                try:
                    self.status_filter_combo.setCurrentIndex(audit_idx)
                finally:
                    self._syncing_lists = False
            self._apply_file_filter(keep_current=False)
            if self._filtered_images:
                self.file_list.setCurrentRow(0)
                if self._doc is None or self._doc.image_path != self._filtered_images[0]:
                    self._load_image(self._filtered_images[0])
                else:
                    self._refresh_audit_banner_and_overlays()
            self.save_state_label.setText(f"模型反查完成：已置顶 {flagged} 张疑似异常图")
        else:
            self.audit_summary_label.setText(
                f"反查完成（已扫 {result.scanned_images} 张，未发现高置信异常 ✓）"
            )
            self.audit_llm_fix_all_btn.setVisible(False)
            self.audit_summary_bar.setVisible(True)
            self._apply_file_filter(keep_current=True)
            self._refresh_audit_banner_and_overlays()
            self.save_state_label.setText("模型反查完成：未发现高置信异常")
        self._refresh_action_states()

    def clear_audit_result(self, *, refresh_list: bool = True) -> None:
        """清除当前模型反查结果，恢复默认目录顺序与筛选并隐藏全部预测幽灵框。"""
        if self.audit_llm_worker is not None and self.audit_llm_worker.isRunning():
            self.audit_llm_worker.cancel()
        self._audit_result = None
        self._audit_report_map.clear()
        self.audit_summary_bar.setVisible(False)
        self.audit_banner.setVisible(False)
        self.canvas.clear_audit_overlays()
        self._sync_audit_filter_option(0)
        if refresh_list:
            self._apply_file_filter(keep_current=True)
            self.save_state_label.setText("已清除模型反查结果，恢复默认排序")
        self._refresh_action_states()

    def _on_audit_llm_fix_current_image_clicked(self) -> None:
        """使用多模态 LLM 自动解决当前图上的全部模型反查异常（支持 Ctrl+Z 一步撤回）。"""
        if self._doc is None:
            return
        if self.audit_llm_worker is not None and self.audit_llm_worker.isRunning():
            return
        resolved = self._doc.image_path.resolve()
        report = self._audit_report_map.get(resolved)
        if report is None or not report.has_issues:
            return
        ctx = self._build_autofix_llm_context(include_current_doc=True)
        if ctx is None:
            return
        cfg, allowed_classes, workspace_root, doc_overrides, client_override = ctx
        extra_cls = list(self._audit_result.model_classes) if self._audit_result is not None else []
        merged_classes = list(dict.fromkeys(list(allowed_classes) + extra_cls))

        self.audit_llm_worker = _WorkbenchAuditLlmFixWorker(
            [report],
            cfg,
            merged_classes,
            workspace_root=workspace_root,
            save_to_disk=False,
            single_image_mode=True,
            doc_override_map=doc_overrides,
            client_override=client_override,
        )
        self.audit_llm_worker.finished_result.connect(self._on_workbench_audit_llm_finished)
        self.audit_llm_worker.failed.connect(self._on_workbench_audit_llm_failed)
        self.audit_llm_worker.finished.connect(self._refresh_action_states)
        model_label = (cfg.model_name or "LLM").strip()
        msg = f"正在使用 {model_label} 自动解决当前图 {len(report.issues)} 项反查异常..."
        self.save_state_label.setText(msg)
        self.canvas.show_hud_message(msg, color="#7e22ce", duration_ms=4000)
        self.audit_llm_worker.start()
        self._refresh_action_states()

    def _on_audit_llm_fix_all_clicked(self) -> None:
        """使用多模态 LLM 批量解决当前剩余全部反查异常图；运行中再次点击可安全停止。"""
        if self.audit_llm_worker is not None and self.audit_llm_worker.isRunning():
            self.audit_llm_worker.cancel()
            self.save_state_label.setText("正在停止 LLM 批量解决反查异常...")
            self.audit_llm_fix_all_btn.setEnabled(False)
            return

        flagged = [r for r in self._audit_report_map.values() if r.has_issues]
        if not flagged:
            return
        if len(flagged) >= 20:
            reply = QMessageBox.question(
                self,
                "确认批量 LLM 自动解决",
                f"即将调用 AI 大模型自动核验并解决剩余 {len(flagged)} 张反查异常图。\n"
                "改写前会自动备份原 .json 文件，且执行过程中可点击「停止」中止。\n\n确定继续吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        if not self._may_continue():
            return
        ctx = self._build_autofix_llm_context(include_current_doc=True)
        if ctx is None:
            return
        cfg, allowed_classes, workspace_root, doc_overrides, client_override = ctx
        extra_cls = list(self._audit_result.model_classes) if self._audit_result is not None else []
        merged_classes = list(dict.fromkeys(list(allowed_classes) + extra_cls))

        self.audit_llm_worker = _WorkbenchAuditLlmFixWorker(
            flagged,
            cfg,
            merged_classes,
            workspace_root=workspace_root,
            save_to_disk=True,
            single_image_mode=False,
            doc_override_map=doc_overrides,
            client_override=client_override,
        )
        self.audit_llm_worker.progress.connect(self._on_workbench_audit_llm_progress)
        self.audit_llm_worker.finished_result.connect(self._on_workbench_audit_llm_finished)
        self.audit_llm_worker.failed.connect(self._on_workbench_audit_llm_failed)
        self.audit_llm_worker.finished.connect(self._refresh_action_states)
        model_label = (cfg.model_name or "LLM").strip()
        self.save_state_label.setText(f"正在使用 {model_label} 批量解决 {len(flagged)} 张反查异常图...")
        self.audit_llm_worker.start()
        self._refresh_action_states()

    def _on_workbench_audit_llm_progress(self, cur: int, total: int, name: str) -> None:
        self.save_state_label.setText(f"LLM 自动解决反查 ({cur}/{total})：{name}")

    def _on_workbench_audit_llm_finished(self, result_obj: Any, single_image_mode: bool) -> None:
        if not isinstance(result_obj, BatchAutoFixResult):
            self._refresh_action_states()
            return
        if single_image_mode:
            if not result_obj.outcomes:
                self._refresh_action_states()
                return
            out = result_obj.outcomes[0]
            if out.error:
                self.save_state_label.setText("LLM 解决当前图异常失败")
                QMessageBox.warning(self, "LLM 自动解决失败", out.error)
                self._refresh_action_states()
                return
            if self._doc is None or self._doc.image_path.resolve() != out.image_path.resolve():
                self.save_state_label.setText("已切离原图，跳过单图 LLM 反查结果回填")
                self._refresh_action_states()
                return
            if out.changed and out.updated_doc is not None:
                self._push_undo_snapshot()
                new_labels = [
                    b.label for b in out.updated_doc.boxes if b.label and b.label not in self._classes
                ]
                if new_labels:
                    self._merge_classes(new_labels, replace_order=False)
                self._doc.boxes = [b.clone() for b in out.updated_doc.boxes]
                self._doc.flags = copy.deepcopy(out.updated_doc.flags)
                self._reset_box_visibility_state()
                self._locked_box_indices.clear()
                self._apply_boxes_change(selected_idx=len(self._doc.boxes) - 1 if self._doc.boxes else -1)
            # 该图所有反查异常已由 LLM 完整核验裁决，移出本轮异常清单
            self._audit_report_map.pop(out.image_path.resolve(), None)
            self._sync_after_audit_map_changed()
            summary = result_obj.summary_text() + ("（Ctrl+Z 可撤回）" if out.changed else "")
            self.save_state_label.setText(summary)
            self.canvas.show_hud_message(
                summary,
                color="#1a7f37" if out.changed else "#57606a",
                duration_ms=3000,
            )
            self._refresh_action_states()
            return

        # 批量落盘模式
        self._on_external_autofix_applied(result_obj, from_audit=True)
        summary = result_obj.summary_text()
        if result_obj.backup_dir is not None:
            summary += f"（已备份至 {result_obj.backup_dir.name}）"
        self.save_state_label.setText(summary)
        self.canvas.show_hud_message(
            summary,
            color="#1a7f37" if result_obj.changed_images else "#57606a",
            duration_ms=3200,
        )
        self._refresh_action_states()

    def _on_workbench_audit_llm_failed(self, msg: str) -> None:
        self.save_state_label.setText("LLM 自动解决反查异常失败")
        self._refresh_action_states()
        QMessageBox.warning(self, "LLM 自动解决失败", msg)

    def _sync_after_audit_map_changed(self) -> None:
        """在 `_audit_report_map` 移除已解决图片后，同步异常汇总条、下拉筛选与画布横幅。"""
        remaining_flagged = sum(1 for r in self._audit_report_map.values() if r.has_issues)
        self._sync_audit_filter_option(remaining_flagged)
        if remaining_flagged > 0:
            self.audit_summary_label.setText(f"剩余反查异常 {remaining_flagged} 张")
            self.audit_llm_fix_all_btn.setVisible(True)
        else:
            self.audit_summary_label.setText("本轮反查异常已全部处理 ✓")
            self.audit_llm_fix_all_btn.setVisible(False)
        self._refresh_audit_banner_and_overlays()
        self._apply_file_filter(keep_current=True)

    def _sync_audit_filter_option(self, flagged_count: int) -> None:
        existing_idx = self.status_filter_combo.findData("audit")
        self._syncing_lists = True
        try:
            if flagged_count > 0:
                label = f"疑似异常 ({flagged_count})"
                if existing_idx >= 0:
                    self.status_filter_combo.setItemText(existing_idx, label)
                else:
                    self.status_filter_combo.addItem(label, "audit")
            elif existing_idx >= 0:
                was_audit = self.status_filter_combo.currentIndex() == existing_idx
                self.status_filter_combo.removeItem(existing_idx)
                if was_audit:
                    self.status_filter_combo.setCurrentIndex(0)
        finally:
            self._syncing_lists = False

    def _active_missing_issues_for_current_doc(self, report: ImageAuditReport) -> list[tuple[str, tuple[float, float, float, float], float]]:
        """返回当前图尚未被人工补齐/采纳的疑似漏标列表 `(pred_label, pred_box, pred_conf)`。"""
        if self._doc is None:
            return []
        pending: list[tuple[str, tuple[float, float, float, float], float]] = []
        for item in report.issues:
            if item.kind != AuditIssueKind.MISSING or item.pred_box is None:
                continue
            cand = RectAnnotation(
                label=item.pred_label,
                x1=item.pred_box[0],
                y1=item.pred_box[1],
                x2=item.pred_box[2],
                y2=item.pred_box[3],
            )
            if any(ex.label == cand.label and _rect_iou(ex, cand) >= 0.50 for ex in self._doc.boxes):
                continue
            pending.append((item.pred_label, item.pred_box, item.pred_conf))
        return pending

    def _refresh_audit_banner_and_overlays(self) -> None:
        if self._doc is None:
            self.audit_banner.setVisible(False)
            self.canvas.clear_audit_overlays()
            return
        report = self._audit_report_map.get(self._doc.image_path.resolve())
        if report is None or not report.has_issues:
            self.audit_banner.setVisible(False)
            self.canvas.clear_audit_overlays()
            return

        overlays: list[tuple[tuple[float, float, float, float], str, str]] = []
        flagged_gt: dict[int, str] = {}
        active_missing = self._active_missing_issues_for_current_doc(report)
        active_missing_boxes = {b for _lbl, b, _c in active_missing}

        for item in report.issues:
            if item.kind == AuditIssueKind.MISSING:
                if item.pred_box is not None and item.pred_box in active_missing_boxes:
                    overlays.append(
                        (item.pred_box, f"漏标? {item.pred_label} {item.pred_conf:.2f}", "missing")
                    )
            elif item.kind == AuditIssueKind.WRONG_LABEL:
                if item.pred_box is not None:
                    overlays.append(
                        (item.pred_box, f"改类? {item.pred_label} {item.pred_conf:.2f}", "wrong_label")
                    )
                if item.gt_index is not None and 0 <= item.gt_index < len(self._doc.boxes):
                    flagged_gt[item.gt_index] = "错类?"
            elif item.kind == AuditIssueKind.MISALIGNED:
                if item.pred_box is not None:
                    overlays.append(
                        (item.pred_box, f"偏移? {item.pred_label} {item.pred_conf:.2f}", "misaligned")
                    )
                if item.gt_index is not None and 0 <= item.gt_index < len(self._doc.boxes):
                    flagged_gt[item.gt_index] = "偏移?"
            elif item.kind == AuditIssueKind.SPURIOUS:
                if item.gt_index is not None and 0 <= item.gt_index < len(self._doc.boxes):
                    flagged_gt[item.gt_index] = "误标?"

        self.audit_banner_label.setText(report.headline_summary())
        if active_missing:
            self.audit_accept_missing_btn.setText(f"采纳漏标 (+{len(active_missing)})")
            self.audit_accept_missing_btn.setVisible(True)
        else:
            self.audit_accept_missing_btn.setVisible(False)
        self.audit_banner.setVisible(True)
        self.canvas.set_audit_overlays(
            overlays,
            flagged_gt=flagged_gt,
            visible=self.audit_overlay_chk.isChecked(),
        )

    def _accept_audit_missing_boxes(self) -> int:
        """将当前图中模型反查出的全部待采纳疑似漏标框一步转为正式标注框（支持 Ctrl+Z 撤回）。"""
        if self._doc is None:
            return 0
        report = self._audit_report_map.get(self._doc.image_path.resolve())
        if report is None:
            return 0
        pending = self._active_missing_issues_for_current_doc(report)
        if not pending:
            self.save_state_label.setText("当前图无待采纳的疑似漏标框")
            return 0

        added: list[RectAnnotation] = []
        unseen_labels: list[str] = []
        for pred_label, (x1, y1, x2, y2), conf in pending:
            box = RectAnnotation(
                label=pred_label,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                score=conf,
                description=f"audit_missing: 采纳模型反查疑似漏标 ({conf:.2f})",
                flags={"llm_added": False, "box_refined": False},
            )
            if self._doc.image_width > 0 and self._doc.image_height > 0:
                box = box.clamped(self._doc.image_width, self._doc.image_height)
            if (
                box.width < AnnotationCanvasView.MIN_BOX_SIZE_PX
                or box.height < AnnotationCanvasView.MIN_BOX_SIZE_PX
            ):
                continue
            added.append(box)
            if box.label and box.label not in self._classes and box.label not in unseen_labels:
                unseen_labels.append(box.label)

        if not added:
            return 0

        self._push_undo_snapshot()
        if unseen_labels:
            self._merge_classes(unseen_labels, replace_order=False)
        self._doc.boxes.extend(added)
        self._apply_boxes_change(selected_idx=len(self._doc.boxes) - 1)
        self.canvas.ensure_box_visible(len(self._doc.boxes) - 1)
        msg = f"已采纳 {len(added)} 个疑似漏标框（Ctrl+Z 可撤回，可点 SAM收框 进一步贴边）"
        self.save_state_label.setText(msg)
        self.canvas.show_hud_message(msg, color="#7e22ce", duration_ms=1800)
        return len(added)

    def _dismiss_current_image_audit(self) -> None:
        """将当前图片从本轮模型反查异常清单中移除（不修改磁盘标注），便于专注剩余异常图。"""
        if self._doc is None:
            return
        resolved = self._doc.image_path.resolve()
        if resolved not in self._audit_report_map:
            return
        self._audit_report_map.pop(resolved, None)
        self._sync_after_audit_map_changed()
        self._refresh_action_states()
        self.save_state_label.setText("已将当前图移出本轮反查异常列表")

    def _refresh_footer_and_title(self) -> None:
        if self._doc is None:
            self.img_info_label.setText("分辨率: -")
            self.save_state_label.setText("")
            return
        dirty_mark = " *" if self._dirty else ""
        parent_name = self._doc.image_path.parent.name
        compact_path = (
            f"{parent_name} / {self._doc.image_path.name}{dirty_mark}"
            if parent_name
            else f"{self._doc.image_path.name}{dirty_mark}"
        )
        full_path = f"{self._doc.image_path}{dirty_mark}"
        path_tip = f"所在目录：{self._doc.image_path.parent}\n当前文件：{full_path}"
        self.status_label.set_display_and_full_text(compact_path, full_path, tooltip=path_tip)
        box_cnt = len(self._doc.boxes)
        box_color = "#0550ae" if box_cnt > 0 else "#8c959f"
        self.img_info_label.setText(
            f"{self._doc.image_width}×{self._doc.image_height} · "
            f"目标 <span style='color:{box_color};font-weight:700;'>{box_cnt}</span>"
        )
        if self._all_images:
            self._refresh_progress_summary()
        if self._dirty:
            self.save_state_label.setText("未保存*")
            self.save_state_label.setStyleSheet("border: none; color: #cf222e; font-weight: 600; font-size: 11px;")
        elif self._doc.has_json_file:
            mark = "已复核 ✓" if self._doc.is_verified else "已保存"
            self.save_state_label.setText(mark)
            self.save_state_label.setStyleSheet("border: none; color: #1a7f37; font-size: 11px;")
        else:
            self.save_state_label.setText("未生成 .json")
            self.save_state_label.setStyleSheet("border: none; color: #57606a; font-size: 11px;")

    def _refresh_action_states(self) -> None:
        has_img = self._doc is not None
        sel_indices = self.canvas.selected_indices() if has_img else []
        sel_idx = self.canvas.selected_index() if has_img else -1
        has_sel = has_img and len(sel_indices) > 0
        is_multi = len(sel_indices) > 1
        has_unlocked_sel = any(not self._is_box_locked(i) for i in sel_indices)
        sel_locked = has_sel and not has_unlocked_sel
        has_boxes = has_img and self._doc is not None and len(self._doc.boxes) > 0
        has_unlocked_boxes = (
            has_boxes
            and self._doc is not None
            and any(not self._is_box_locked(i) for i in range(len(self._doc.boxes)))
        )
        sam_busy = self.sam_worker is not None and self.sam_worker.isRunning()
        sam_point_busy = self.sam_point_worker is not None and self.sam_point_worker.isRunning()
        llm_busy = self.llm_fix_worker is not None and self.llm_fix_worker.isRunning()
        audit_llm_busy = self.audit_llm_worker is not None and self.audit_llm_worker.isRunning()

        self.dup_box_btn.setEnabled(has_sel)
        self.del_box_btn.setEnabled(has_unlocked_sel)
        self.box_del_inline_btn.setEnabled(has_unlocked_sel)
        self.change_cls_btn.setEnabled(has_unlocked_sel)
        self.focus_box_btn.setEnabled(has_sel and not is_multi)
        self.toggle_hide_box_btn.setEnabled(has_sel)
        self.toggle_lock_box_btn.setEnabled(has_sel)
        self.copy_prev_boxes_btn.setEnabled(self._resolve_previous_image_path() is not None)
        self.track_forward_btn.setEnabled(
            has_boxes and bool(self._resolve_following_image_paths()) and not sam_busy and not sam_point_busy
        )
        self.clear_boxes_btn.setEnabled(has_unlocked_boxes)
        self.undo_btn.setEnabled(len(self._undo_stack) > 0)
        self.redo_btn.setEnabled(len(self._redo_stack) > 0)
        self.save_btn.setEnabled(has_img)
        self.verify_next_btn.setEnabled(has_img)
        self.focus_verify_btn.setEnabled(has_img)
        ai_busy = sam_busy or sam_point_busy or llm_busy or audit_llm_busy
        discard_targets = self._discard_targets_for_action()
        can_discard = self._is_discard_allowed() and bool(discard_targets) and not ai_busy
        self.discard_img_btn.setEnabled(can_discard)
        self.focus_discard_btn.setEnabled(self._is_discard_allowed() and has_img and not ai_busy)
        if self._current_dir is not None and is_inside_discarded_dir(self._current_dir):
            self.discard_img_btn.setToolTip(
                f"当前正在查看 {DISCARDED_SUBDIR_NAME}/ 隔离区目录，不可嵌套剔除"
            )
        elif len(discard_targets) > 1:
            self.discard_img_btn.setToolTip(
                f"将右侧列表已选中的 {len(discard_targets)} 张图片及同名 .json 批量移入 {DISCARDED_SUBDIR_NAME}/ 隔离区；Ctrl+Alt+Z 可撤销 (Ctrl+Del)"
            )
        else:
            self.discard_img_btn.setToolTip(
                f"将当前图（或右侧列表多选图片）及同名 .json 移入 {DISCARDED_SUBDIR_NAME}/ 隔离区，下游自动忽略；Ctrl+Alt+Z 可撤销 (Ctrl+Del)"
            )
        self.undo_discard_btn.setEnabled(bool(self._discard_undo_stack) and not ai_busy)
        self.prev_img_btn.setEnabled(len(self._filtered_images) > 1)
        self.next_img_btn.setEnabled(len(self._filtered_images) > 1)
        self.focus_prev_btn.setEnabled(len(self._filtered_images) > 1)
        self.focus_next_btn.setEnabled(len(self._filtered_images) > 1)
        self.jump_index_edit.setEnabled(len(self._filtered_images) > 0)
        self.next_unlabeled_btn.setEnabled(len(self._filtered_images) > 0)
        self.health_check_btn.setEnabled(len(self._all_images) > 0)
        self.audit_btn.setEnabled(len(self._all_images) > 0)
        self.sam_point_mode_btn.setEnabled(has_img)
        has_dir = self._current_dir is not None and len(self._all_images) > 0
        if has_dir != self._open_dir_has_dir:
            self._open_dir_has_dir = has_dir
            self.open_dir_btn.setProperty("hasDir", has_dir)
            self.open_dir_btn.setIcon(
                self._open_dir_icon_subtle if has_dir else self._open_dir_icon_primary
            )
            st = self.open_dir_btn.style()
            if st is not None:
                st.unpolish(self.open_dir_btn)
                st.polish(self.open_dir_btn)
        self.sam_refine_btn.setEnabled(
            (has_unlocked_sel if has_sel else has_unlocked_boxes) and not sam_busy and not sam_point_busy
        )
        self.sam_refine_btn.setText("SAM收紧中" if sam_busy else "SAM收框")
        self.box_sam_inline_btn.setEnabled(has_unlocked_sel and not sam_busy and not sam_point_busy)
        self.box_sam_inline_btn.setText("SAM收紧中" if sam_busy else "SAM收框")
        self.llm_fix_btn.setEnabled(has_sel and not is_multi and not sel_locked and not llm_busy)
        self.llm_fix_btn.setText("AI精修中" if llm_busy else "AI修框(G)")
        self.box_llm_fix_inline_btn.setEnabled(has_sel and not is_multi and not sel_locked and not llm_busy)
        self.box_llm_fix_inline_btn.setText("AI精修中" if llm_busy else "AI精修(G)")
        self.audit_llm_fix_img_btn.setEnabled(has_img and not audit_llm_busy)
        self.audit_llm_fix_img_btn.setText("LLM 解决中..." if audit_llm_busy else "LLM 解决此图")
        remaining_audit = sum(1 for r in self._audit_report_map.values() if r.has_issues)
        self.audit_llm_fix_all_btn.setEnabled(audit_llm_busy or remaining_audit > 0)
        self.audit_llm_fix_all_btn.setText("停止解决" if audit_llm_busy else "LLM 解决")
        self._refresh_box_visibility_controls()

    # ------------------------------------------------------------------
    # 类别管理
    # ------------------------------------------------------------------
    def _merge_classes(self, labels: list[str], *, replace_order: bool = False) -> None:
        if replace_order:
            deduped: list[str] = []
            seen: set[str] = set()
            for raw in labels:
                name = str(raw).strip()
                if name and name not in seen:
                    seen.add(name)
                    deduped.append(name)
            self._classes = deduped
        else:
            for raw in labels:
                name = str(raw).strip()
                if name and name not in self._classes:
                    self._classes.append(name)

        if self._classes and self._active_label not in self._classes:
            self._active_label = self._classes[0]
        self.canvas.set_active_label(self._active_label)
        self._refresh_class_counts()

    def _current_class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        if self._doc is not None:
            for b in self._doc.boxes:
                counts[b.label] = counts.get(b.label, 0) + 1
        return counts

    def _refresh_class_counts(self) -> None:
        counts = self._current_class_counts()
        hidden_in_list = [c for c in self._classes if c in self._hidden_classes]
        if hidden_in_list:
            self.show_all_classes_btn.setText(f"全显({len(hidden_in_list)})")
            self.show_all_classes_btn.setVisible(True)
        else:
            self.show_all_classes_btn.setVisible(False)

        self._syncing_lists = True
        try:
            self.unique_label_list.clear()
            active_row = -1
            for idx, cls_name in enumerate(self._classes):
                shortcut_tag = f"[{idx + 1}] " if idx < 9 else "    "
                cnt = counts.get(cls_name, 0)
                is_hidden = cls_name in self._hidden_classes
                hide_tag = "[隐] " if is_hidden else ""
                text = (
                    f"{shortcut_tag}{hide_tag}{cls_name}  ({cnt})"
                    if cnt > 0
                    else f"{shortcut_tag}{hide_tag}{cls_name}"
                )
                rgb = (175, 184, 193) if is_hidden else label_color_rgb(cls_name)
                item = QListWidgetItem(_make_color_icon(rgb), text)
                if is_hidden:
                    item.setForeground(QColor("#8c959f"))
                    fnt = item.font()
                    fnt.setStrikeOut(True)
                    item.setFont(fnt)
                    item.setToolTip(f"类别「{cls_name}」已隐藏，右键可恢复显示")
                item.setData(Qt.ItemDataRole.UserRole, cls_name)
                self.unique_label_list.addItem(item)
                if cls_name == self._active_label:
                    active_row = idx
            if active_row >= 0:
                self.unique_label_list.setCurrentRow(active_row)
        finally:
            self._syncing_lists = False
        self._refresh_active_class_button()
        self._refresh_side_rail_badges()

    def _on_add_class_from_input(self) -> None:
        name = self.new_class_edit.text().strip()
        if not name:
            return
        pending_rgb = self._pending_new_class_color
        self._pending_new_class_color = None
        self.new_class_edit.clear()
        if pending_rgb is not None:
            self.set_class_color(name, pending_rgb)
        self._merge_classes([name], replace_order=False)
        self._set_active_class(name)
        self._refresh_new_class_color_button()
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def _refresh_new_class_color_button(self) -> None:
        """更新「新类别选色」按钮预览色块：已自选时带蓝色高光边框，否则预览输入框文字的自动配色。"""
        draft_name = self.new_class_edit.text().strip()
        if self._pending_new_class_color is not None:
            rgb = self._pending_new_class_color
            self.new_class_color_btn.setStyleSheet(
                "QPushButton { padding: 2px; border: 1.5px solid #0969da; border-radius: 4px; background: #ddf4ff; }"
            )
            self.new_class_color_btn.setToolTip(
                f"已为新类别预设颜色 {format_rgb_hex(rgb)}（添加后自动复位；点击可重选或恢复自动）"
            )
        else:
            rgb = label_color_rgb(draft_name) if draft_name else (140, 149, 159)
            self.new_class_color_btn.setStyleSheet(
                "QPushButton { padding: 2px; border: 1px solid #d0d7de; border-radius: 4px; background: #ffffff; }"
                "QPushButton:hover { border-color: #0969da; }"
            )
            self.new_class_color_btn.setToolTip(
                "新类别颜色：当前为自动分配（点击可从色板或取色器预先指定颜色）"
            )
        self.new_class_color_btn.setIcon(_make_color_icon(rgb, size=14))

    def set_class_color(
        self, cls_name: str, rgb_or_hex: tuple[int, int, int] | str | None
    ) -> bool:
        """设置或清除指定类别的自定义颜色（传 `None` 恢复默认自动色），即时同步全局设置与画布。"""
        clean = (cls_name or "").strip()
        if not clean:
            return False
        colors = dict(self.settings_store.preferences.workbench_class_colors)
        if rgb_or_hex is None:
            if clean not in colors:
                return False
            colors.pop(clean, None)
            msg = f"已将类别「{clean}」恢复为默认自动配色"
        else:
            parsed = parse_hex_rgb(rgb_or_hex)
            if parsed is None:
                return False
            hex_str = format_rgb_hex(parsed)
            if colors.get(clean) == hex_str:
                return True
            colors[clean] = hex_str
            msg = f"已将类别「{clean}」颜色设为 {hex_str}"

        set_custom_label_colors(colors)
        self.settings_store.update(workbench_class_colors=colors, mark_dirty=True)
        self._refresh_new_class_color_button()
        self._refresh_class_counts()
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )
        self.canvas.viewport().update()
        if self._health_dialog is not None and self._health_dialog.isVisible():
            scope = self._health_dialog.current_scope()
            self._health_dialog.sync_scope_options(initial_scope=scope, trigger_rescan=False)
            self._health_dialog.update_report(self._build_dataset_health_report(scope))
        self.save_state_label.setText(msg)
        return True

    def _build_class_color_menu(
        self,
        *,
        title: str,
        current_rgb: tuple[int, int, int],
        has_custom: bool,
        on_select: Callable[[tuple[int, int, int] | None], None],
    ) -> QMenu:
        """构建紧凑的 18 色快捷色板弹出菜单（附「更多颜色...」系统取色器与「自动色」复位）。"""
        menu = QMenu(self)
        panel = QWidget(menu)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        hdr = QLabel(title)
        hdr.setStyleSheet("font-weight: 600; color: #24292f; font-size: 12px;")
        lay.addWidget(hdr)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(5)
        for idx, rgb in enumerate(CLASS_COLOR_PRESETS_RGB):
            hex_c = format_rgb_hex(rgb)
            sw_btn = QPushButton()
            sw_btn.setFixedSize(22, 22)
            sw_btn.setToolTip(hex_c)
            is_cur = rgb == current_rgb
            border = "2px solid #24292f" if is_cur else "1px solid rgba(27,31,36,0.22)"
            sw_btn.setStyleSheet(
                f"QPushButton {{ background-color: {hex_c}; border: {border}; border-radius: 4px; }}"
                "QPushButton:hover { border: 2px solid #0969da; }"
            )

            def _pick(_checked: bool = False, _rgb: tuple[int, int, int] = rgb) -> None:
                menu.close()
                on_select(_rgb)

            sw_btn.clicked.connect(_pick)
            grid.addWidget(sw_btn, idx // 6, idx % 6)
        lay.addLayout(grid)

        ops = QHBoxLayout()
        ops.setSpacing(6)
        custom_btn = QPushButton("更多颜色...")
        custom_btn.setStyleSheet("padding: 2px 8px; font-size: 11px;")

        def _pick_custom() -> None:
            menu.close()
            picked = QColorDialog.getColor(QColor(*current_rgb), self, title)
            if picked.isValid():
                on_select((picked.red(), picked.green(), picked.blue()))

        custom_btn.clicked.connect(_pick_custom)
        ops.addWidget(custom_btn, 1)

        auto_btn = QPushButton("自动色")
        auto_btn.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        auto_btn.setEnabled(has_custom)

        def _pick_auto() -> None:
            menu.close()
            on_select(None)

        auto_btn.clicked.connect(_pick_auto)
        ops.addWidget(auto_btn)
        lay.addLayout(ops)

        act = QWidgetAction(menu)
        act.setDefaultWidget(panel)
        menu.addAction(act)
        return menu

    def _on_pick_new_class_color(self) -> None:
        draft_name = self.new_class_edit.text().strip()
        cur_rgb = (
            self._pending_new_class_color
            if self._pending_new_class_color is not None
            else (label_color_rgb(draft_name) if draft_name else CLASS_COLOR_PRESETS_RGB[0])
        )

        def _apply(chosen: tuple[int, int, int] | None) -> None:
            self._pending_new_class_color = chosen
            self._refresh_new_class_color_button()

        menu = self._build_class_color_menu(
            title="为新类别选择颜色",
            current_rgb=cur_rgb,
            has_custom=self._pending_new_class_color is not None,
            on_select=_apply,
        )
        menu.exec(self.new_class_color_btn.mapToGlobal(QPoint(0, self.new_class_color_btn.height())))

    def _prompt_change_class_color(self, cls_name: str, global_pos: QPoint | None = None) -> None:
        menu = self._build_class_color_menu(
            title=f"修改类别「{cls_name}」颜色",
            current_rgb=label_color_rgb(cls_name),
            has_custom=has_custom_label_color(cls_name),
            on_select=lambda rgb: self.set_class_color(cls_name, rgb),
        )
        anchor = global_pos if global_pos is not None else self.unique_label_list.mapToGlobal(QPoint(12, 12))
        menu.exec(anchor)

    def _set_active_class(self, cls_name: str) -> None:
        if cls_name not in self._classes:
            self._classes.append(cls_name)
        self._active_label = cls_name
        self.canvas.set_active_label(cls_name)
        self._refresh_class_counts()

    def _on_class_row_changed(self, row: int) -> None:
        if self._syncing_lists:
            return
        if 0 <= row < len(self._classes):
            self._active_label = self._classes[row]
            self.canvas.set_active_label(self._active_label)
            self._refresh_active_class_button()

    def _on_class_double_clicked(self, item: QListWidgetItem) -> None:
        cls_name = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
        if not cls_name:
            return
        self._set_active_class(cls_name)
        sel_indices = self.canvas.selected_indices()
        if self._doc is not None and sel_indices:
            self._relabel_boxes(sel_indices, cls_name)

    def _apply_class_shortcut(self, cls_idx: int) -> None:
        if not (0 <= cls_idx < len(self._classes)):
            return
        cls_name = self._classes[cls_idx]
        self._set_active_class(cls_name)
        # 画框与点选标注模式下数字键仅切换待落框类别（同步刷新预览色与标签），避免误改此前选中的旧框
        if self.canvas.drawing() or self.canvas.sam_pointing():
            return
        sel_indices = self.canvas.selected_indices()
        if self._doc is not None and sel_indices:
            self._relabel_boxes(sel_indices, cls_name)

    def _on_save_classes_txt(self) -> None:
        if not self._classes:
            QMessageBox.information(self, "提示", "当前类别清单为空，请先添加或导入类别。")
            return
        default_path = (
            (self._current_dir / "classes.txt")
            if self._current_dir is not None
            else (self.workspace_root / "classes.txt")
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self, "保存 classes.txt 类别清单", str(default_path), "文本文件 (*.txt)"
        )
        if not chosen:
            return
        saved = save_classes_txt(Path(chosen), self._classes)
        self._last_classes_file = saved.resolve()
        self.save_state_label.setText(f"已导出 {saved.name}")

    def _on_class_list_context_menu(self, pos: QPoint) -> None:
        item = self.unique_label_list.itemAt(pos)
        if item is None:
            return
        cls_name = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
        if not cls_name:
            return
        menu = QMenu(self)
        use_act = menu.addAction(f"设为当前绘制类别「{cls_name}」")
        menu.addSeparator()
        is_hidden = cls_name in self._hidden_classes
        toggle_hide_act = menu.addAction(f"显示此类别「{cls_name}」" if is_hidden else f"隐藏此类别「{cls_name}」")
        solo_act = menu.addAction(f"仅显示此类别「{cls_name}」(Solo)")
        solo_act.setEnabled(len(self._classes) > 1)
        show_all_act = menu.addAction("显示全部类别")
        show_all_act.setEnabled(bool(self._hidden_classes))
        menu.addSeparator()
        color_act = menu.addAction("修改类别颜色...")
        reset_color_act = menu.addAction("恢复默认自动色")
        reset_color_act.setEnabled(has_custom_label_color(cls_name))
        rename_act = menu.addAction("重命名 / 合并类别...")
        menu.addSeparator()
        remove_act = menu.addAction("从清单移除")
        global_pos = self.unique_label_list.mapToGlobal(pos)
        chosen = menu.exec(global_pos)
        if chosen is use_act:
            self._set_active_class(cls_name)
        elif chosen is toggle_hide_act:
            self._toggle_class_hidden(cls_name)
        elif chosen is solo_act:
            self._solo_class(cls_name)
        elif chosen is show_all_act:
            self._show_all_classes()
        elif chosen is color_act:
            self._prompt_change_class_color(cls_name, global_pos=global_pos)
        elif chosen is reset_color_act:
            self.set_class_color(cls_name, None)
        elif chosen is rename_act:
            self._prompt_rename_class(cls_name)
        elif chosen is remove_act:
            self._remove_class_from_list(cls_name)

    def _prompt_rename_class(self, old_name: str) -> None:
        """弹出重命名/合并确认窗：先只读统计目录内使用情况，再按用户选择的范围执行。"""
        other_jsons = self._directory_json_paths(exclude_current=True)
        usage = scan_label_usage(other_jsons, old_name)
        cur_cnt = (
            sum(1 for b in self._doc.boxes if b.label == old_name) if self._doc is not None else 0
        )
        backup_hint = str(make_label_backup_dir(self.workspace_root).parent / "label_rename_<时间>")
        dlg = ClassRenameDialog(
            old_name,
            list(self._classes),
            dir_file_count=len(usage.files),
            dir_shape_count=usage.shape_count,
            current_shape_count=cur_cnt,
            has_directory=self._current_dir is not None,
            backup_hint=backup_hint,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._rename_class(old_name, dlg.new_name(), apply_to_directory=dlg.apply_to_directory())

    def _directory_json_paths(self, *, exclude_current: bool) -> list[Path]:
        """返回当前目录全部图片对应且已存在的 `.json` 路径（不受列表筛选影响）。"""
        current = self._doc.image_path if self._doc is not None else None
        paths: list[Path] = []
        for img in self._all_images:
            if exclude_current and current is not None and img.resolve() == current:
                continue
            jp = resolve_annotation_json_path(img.resolve())
            if jp.is_file():
                paths.append(jp)
        return paths

    def _rename_class(
        self, old_name: str, new_name: str, *, apply_to_directory: bool = False
    ) -> bool:
        """重命名或合并类别。

        - 新名已在类别清单中时视为“合并”：旧类别的框并入新类别，旧类别从清单移除；
        - 当前图片的框始终在内存中改名并入撤销栈（`Ctrl+Z` 可撤回）；
        - `apply_to_directory=True` 时，目录内其它图片的 `.json` 先备份到
          `<workspace>/data/backups/label_rename_<时间>` 再原子改写，磁盘改写不进撤销栈，靠备份恢复；
          若当前图片原本没有未保存改动，会同步立即保存，保证磁盘与内存一致。
        返回是否执行了改名。
        """
        clean = new_name.strip()
        if not clean or clean == old_name or old_name not in self._classes:
            return False
        is_merge = clean in self._classes

        disk_result = None
        if apply_to_directory and self._current_dir is not None:
            other_jsons = self._directory_json_paths(exclude_current=True)
            self._suppress_watch_until = time.monotonic() + 2.0
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                disk_result = rename_label_in_json_files(
                    other_jsons,
                    old_name,
                    clean,
                    backup_dir=make_label_backup_dir(self.workspace_root),
                    base_dir=self._current_dir,
                )
            finally:
                QApplication.restoreOverrideCursor()

        if is_merge:
            self._classes.remove(old_name)
            self._remove_hidden_class(old_name)
        else:
            self._classes[self._classes.index(old_name)] = clean
            if old_name in self._hidden_classes:
                self._hidden_classes.discard(old_name)
                self._hidden_classes.add(clean)
                renamed_order: list[str] = []
                for c in self._hidden_classes_order:
                    mapped = clean if c == old_name else c
                    if mapped not in renamed_order:
                        renamed_order.append(mapped)
                self._hidden_classes_order = renamed_order
        # 同步迁移或清理自定义类别颜色
        cur_colors = dict(self.settings_store.preferences.workbench_class_colors)
        if old_name in cur_colors:
            old_hex = cur_colors.pop(old_name)
            if not is_merge and clean not in cur_colors:
                cur_colors[clean] = old_hex
            set_custom_label_colors(cur_colors)
            self.settings_store.update(workbench_class_colors=cur_colors, mark_dirty=True)
        self.canvas.set_hidden_classes(self._hidden_classes)
        if self._active_label == old_name:
            self._active_label = clean
            self.canvas.set_active_label(clean)

        was_dirty = self._dirty
        cur_changed = False
        if self._doc is not None and (
            any(b.label == old_name for b in self._doc.boxes)
            or any(str(s.get("label") or "").strip() == old_name for s in self._doc.preserved_shapes)
        ):
            self._push_undo_snapshot()
            for box in self._doc.boxes:
                if box.label == old_name:
                    box.label = clean
            for shape in self._doc.preserved_shapes:
                if str(shape.get("label") or "").strip() == old_name:
                    shape["label"] = clean
            self._apply_boxes_change(selected_idx=self.canvas.selected_index())
            cur_changed = True
        else:
            self._refresh_class_counts()

        if apply_to_directory and cur_changed and not was_dirty:
            self.save_current_annotation(force=True)

        verb = "合并到" if is_merge else "重命名为"
        if disk_result is not None:
            n_files = len(disk_result.changed_files) + (1 if cur_changed else 0)
            n_shapes = disk_result.changed_shapes + (
                sum(1 for b in self._doc.boxes if b.label == clean) if (cur_changed and self._doc) else 0
            )
            msg = f"已将「{old_name}」{verb}「{clean}」：{n_files} 张图片 / {n_shapes} 个框"
            if disk_result.backup_dir is not None:
                msg += f"（原文件已备份至 {disk_result.backup_dir.name}）"
            self.save_state_label.setText(msg)
            self.save_state_label.setToolTip(
                str(disk_result.backup_dir) if disk_result.backup_dir is not None else ""
            )
            if disk_result.changed_files and self._current_dir is not None:
                self.annotations_changed.emit(str(self._current_dir))
            if disk_result.failed:
                detail = "\n".join(f"{p.name}：{why}" for p, why in disk_result.failed[:10])
                more = f"\n…另有 {len(disk_result.failed) - 10} 个" if len(disk_result.failed) > 10 else ""
                QMessageBox.warning(
                    self,
                    "部分文件未能改写",
                    f"{len(disk_result.failed)} 个标注文件处理失败（已成功的文件不受影响）：\n{detail}{more}",
                )
        else:
            self.save_state_label.setText(f"已将类别「{old_name}」{verb}「{clean}」（仅当前图片）")
        return True

    def _remove_class_from_list(self, cls_name: str) -> bool:
        """从右侧快捷类别清单移除指定类别（不删除画布已有目标框）。"""
        if cls_name not in self._classes:
            return False
        in_cur_doc = self._doc is not None and any(b.label == cls_name for b in self._doc.boxes)
        if in_cur_doc:
            reply = QMessageBox.question(
                self,
                "移除类别确认",
                f"当前图片中仍有目标使用类别「{cls_name}」。\n"
                "是否仅将其从右侧快捷清单移除？（画面已有框会保留）",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False

        self._classes.remove(cls_name)
        if self._active_label == cls_name:
            self._active_label = self._classes[0] if self._classes else ""
            self.canvas.set_active_label(self._active_label)
        self._refresh_class_counts()
        return True

    # ------------------------------------------------------------------
    # 撤销/重做栈与标注编辑操作
    # ------------------------------------------------------------------
    def _push_undo_snapshot(self) -> None:
        if self._doc is None:
            return
        self._last_nudge_key = None
        snap = ([b.clone() for b in self._doc.boxes], copy.deepcopy(self._doc.flags))
        self._undo_stack.append(snap)
        if len(self._undo_stack) > _MAX_UNDO_STEPS:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _apply_boxes_change(
        self,
        selected_idx: int = -1,
        *,
        selected_indices: list[int] | set[int] | None = None,
    ) -> None:
        if self._doc is None:
            return
        self._dirty = True
        box_count = len(self._doc.boxes)
        self._prune_hidden_boxes(box_count)
        self._locked_box_indices = {i for i in self._locked_box_indices if 0 <= i < box_count}
        self.canvas.set_boxes(
            self._doc.boxes,
            selected_index=selected_idx,
            selected_indices=selected_indices,
        )
        self.canvas.set_hidden_classes(self._hidden_classes)
        self.canvas.set_hidden_box_indices(self._hidden_box_indices)
        self.canvas.set_locked_box_indices(self._locked_box_indices)
        if self._solo_inspect_index is not None:
            visible_now = [i for i in range(box_count) if self.canvas.is_box_visible(i)]
            if self._solo_inspect_index >= box_count or visible_now != [self._solo_inspect_index]:
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
        self._refresh_class_counts()
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )
        self._refresh_confidence_filter_bar()
        self._refresh_review_banner()
        self._refresh_audit_banner_and_overlays()
        self._refresh_footer_and_title()
        self._refresh_action_states()

    def _undo(self) -> None:
        if self._doc is None or not self._undo_stack:
            return
        self._last_nudge_key = None
        cur_snap = ([b.clone() for b in self._doc.boxes], copy.deepcopy(self._doc.flags))
        self._redo_stack.append(cur_snap)
        prev_boxes, prev_flags = self._undo_stack.pop()
        self._doc.boxes = prev_boxes
        self._doc.flags = prev_flags
        self._apply_boxes_change(selected_idx=-1)

    def _redo(self) -> None:
        if self._doc is None or not self._redo_stack:
            return
        self._last_nudge_key = None
        cur_snap = ([b.clone() for b in self._doc.boxes], copy.deepcopy(self._doc.flags))
        self._undo_stack.append(cur_snap)
        next_boxes, next_flags = self._redo_stack.pop()
        self._doc.boxes = next_boxes
        self._doc.flags = next_flags
        self._apply_boxes_change(selected_idx=-1)

    def _cycle_selected_box(self, *, reverse: bool = False) -> None:
        """按 Tab / Shift+Tab 在当前图可见目标框间循环切换选中；单显巡检中直接步进下一个/上一个单显框。"""
        if self._doc is None or not self._doc.boxes:
            return
        if self._solo_inspect_index is not None:
            self._step_solo_inspect(-1 if reverse else 1)
            return
        visible_indices = [
            i for i in range(len(self._doc.boxes)) if self.canvas.is_box_visible(i)
        ]
        if not visible_indices:
            self.canvas.show_hud_message(
                "当前图目标框均已隐藏，按 U 顺序显示或 Ctrl+H 全部显示",
                color="#57606a",
                duration_ms=1400,
            )
            return
        cur = self.canvas.selected_index()
        if cur in visible_indices:
            pos = visible_indices.index(cur)
            next_idx = visible_indices[(pos - 1) % len(visible_indices)] if reverse else visible_indices[(pos + 1) % len(visible_indices)]
        else:
            next_idx = visible_indices[-1] if reverse else visible_indices[0]
        self.canvas.select_box(next_idx, emit_signal=True)
        self.canvas.ensure_box_visible(next_idx)

    def _nudge_selected_box(self, dx: int, dy: int) -> None:
        """使用方向键对选中框（单选或多选整组）执行像素级平移（600 ms 内连续微调合并为单次撤销）。"""
        if self._doc is None:
            return
        sel_indices = self.canvas.selected_indices()
        if not sel_indices:
            return
        movable = [i for i in sel_indices if not self._is_box_locked(i)]
        if not movable:
            self._warn_locked_box(sel_indices[0])
            return

        # 以可移动集合的整体包围盒做边界夹紧，多选靠边时保持各框相对位置不变形
        min_x = min(self._doc.boxes[i].x1 for i in movable)
        min_y = min(self._doc.boxes[i].y1 for i in movable)
        max_x = max(self._doc.boxes[i].x2 for i in movable)
        max_y = max(self._doc.boxes[i].y2 for i in movable)
        eff_dx = float(dx)
        eff_dy = float(dy)
        if self._doc.image_width > 0:
            eff_dx = max(-min_x, min(float(self._doc.image_width) - max_x, eff_dx))
        else:
            eff_dx = max(-min_x, eff_dx)
        if self._doc.image_height > 0:
            eff_dy = max(-min_y, min(float(self._doc.image_height) - max_y, eff_dy))
        else:
            eff_dy = max(-min_y, eff_dy)

        if abs(eff_dx) < 1e-6 and abs(eff_dy) < 1e-6:
            return

        now = time.monotonic()
        nudge_key = (self._doc.image_path, tuple(movable))  # type: ignore[assignment]
        if (
            self._last_nudge_key != nudge_key
            or (now - self._last_nudge_ts) > 0.6
            or not self._undo_stack
        ):
            self._push_undo_snapshot()
        self._last_nudge_key = nudge_key  # type: ignore[assignment]
        self._last_nudge_ts = now

        for idx in movable:
            old = self._doc.boxes[idx]
            self._doc.boxes[idx] = RectAnnotation(
                label=old.label,
                x1=old.x1 + eff_dx,
                y1=old.y1 + eff_dy,
                x2=old.x2 + eff_dx,
                y2=old.y2 + eff_dy,
                score=old.score,
                description=old.description,
                difficult=old.difficult,
                group_id=old.group_id,
                flags=copy.deepcopy(old.flags),
            )
        primary = self.canvas.selected_index()
        self._apply_boxes_change(selected_idx=primary, selected_indices=sel_indices)
        if 0 <= primary < len(self._doc.boxes):
            self.canvas.ensure_box_visible(primary)

    def _copy_boxes_to_clipboard(self) -> None:
        """复制当前选中框（支持多选；无选中时复制整图全部框）到工作台剪贴板，支持跨图粘贴。"""
        if self._doc is None or not self._doc.boxes:
            self.save_state_label.setText("当前图无可复制目标框")
            return
        sel_indices = self.canvas.selected_indices()
        if len(sel_indices) == 1:
            sel = sel_indices[0]
            self._clipboard_boxes = [self._doc.boxes[sel].clone()]
            msg = f"已复制 1 个「{self._doc.boxes[sel].label}」框"
        elif len(sel_indices) > 1:
            self._clipboard_boxes = [self._doc.boxes[i].clone() for i in sel_indices]
            msg = f"已复制选中的 {len(self._clipboard_boxes)} 个框"
        else:
            self._clipboard_boxes = [b.clone() for b in self._doc.boxes]
            msg = f"已复制整图 {len(self._clipboard_boxes)} 个框"
        self._clipboard_source_image = self._doc.image_path
        self.save_state_label.setText(msg)

    def _paste_boxes_from_clipboard(self) -> None:
        """将剪贴板中的目标框粘贴到当前图片（同图偏移 14px，跨图原位保留并裁剪边界）。"""
        if self._doc is None or not self._clipboard_boxes:
            self.save_state_label.setText("剪贴板暂无可粘贴目标框")
            return

        same_image = self._clipboard_source_image == self._doc.image_path
        offset = 14.0
        pasted: list[RectAnnotation] = []
        unseen_labels: list[str] = []

        for src in self._clipboard_boxes:
            bw = src.width
            bh = src.height
            if same_image:
                nx1 = src.x1 + offset
                ny1 = src.y1 + offset
                if self._doc.image_width > 0 and nx1 + bw > self._doc.image_width:
                    nx1 = max(0.0, src.x1 - offset)
                if self._doc.image_height > 0 and ny1 + bh > self._doc.image_height:
                    ny1 = max(0.0, src.y1 - offset)
                candidate = RectAnnotation(
                    label=src.label,
                    x1=nx1,
                    y1=ny1,
                    x2=nx1 + bw,
                    y2=ny1 + bh,
                )
            else:
                candidate = RectAnnotation(
                    label=src.label,
                    x1=src.x1,
                    y1=src.y1,
                    x2=src.x2,
                    y2=src.y2,
                )
            if self._doc.image_width > 0 and self._doc.image_height > 0:
                candidate = candidate.clamped(self._doc.image_width, self._doc.image_height)
            if candidate.width < AnnotationCanvasView.MIN_BOX_SIZE_PX or candidate.height < AnnotationCanvasView.MIN_BOX_SIZE_PX:
                continue
            pasted.append(candidate)
            if candidate.label and candidate.label not in self._classes and candidate.label not in unseen_labels:
                unseen_labels.append(candidate.label)

        if not pasted:
            self.save_state_label.setText("粘贴框超出当前图像有效区域")
            return

        self._push_undo_snapshot()
        if unseen_labels:
            self._merge_classes(unseen_labels, replace_order=False)
        self._doc.boxes.extend(pasted)
        self._apply_boxes_change(selected_idx=len(self._doc.boxes) - 1)
        self.canvas.ensure_box_visible(len(self._doc.boxes) - 1)
        self.save_state_label.setText(f"已粘贴 {len(pasted)} 个目标框")

    def _resolve_previous_image_path(self) -> Path | None:
        """返回当前浏览列表中紧邻当前图片的上一张图片路径；位于首张或未打开图片时返回 `None`。"""
        if self._doc is None:
            return None
        cur_path = self._doc.image_path
        for img_list in (self._filtered_images, self._all_images):
            for idx, p in enumerate(img_list):
                if p == cur_path:
                    return img_list[idx - 1] if idx > 0 else None
        return None

    def _resolve_following_image_paths(self) -> list[Path]:
        """返回当前浏览列表中位于当前图片之后的后续帧路径列表，供 SAM 2.1 向后追踪使用。"""
        if self._doc is None:
            return []
        cur_path = self._doc.image_path
        for img_list in (self._filtered_images, self._all_images):
            for idx, p in enumerate(img_list):
                if p == cur_path:
                    return list(img_list[idx + 1 :])
        return []

    def _on_open_sam_track_dialog(self, *, prefer_selected: bool = False) -> None:
        """打开 SAM 2.1 连续帧向后追踪对话框，并在追踪落盘后自动刷新工作台列表与数据集通知。"""
        if self._doc is None or not self._doc.boxes:
            QMessageBox.information(self, "提示", "请先在当前图片上至少标注 1 个目标框。")
            return
        following = self._resolve_following_image_paths()
        if not following:
            QMessageBox.information(self, "提示", "当前已是列表最后一张图片，后续没有可追踪的连续帧。")
            return
        if not self._may_continue():
            return

        sel = self.canvas.selected_index()
        selected_box = self._doc.boxes[sel] if 0 <= sel < len(self._doc.boxes) else None
        dlg = SamTrackDialog(
            self._doc.image_path,
            following,
            list(self._doc.boxes),
            selected_box=selected_box,
            prefer_selected=prefer_selected,
            sam_model_name=self._resolve_sam_model_name(),
            device=self._resolve_sam_device(),
            gpu_guard=self.gpu_guard,
            tracker_override=self._sam_tracker_override,
            parent=self,
        )
        dlg.exec()
        if dlg.track_result is not None and dlg.track_result.written_frames > 0:
            self._apply_sam_track_result(dlg.track_result)

    def _apply_sam_track_result(self, result: SamTrackResult) -> None:
        """同步刷新连续帧追踪写盘的各帧文件列表状态、进度条并通知数据集页更新。"""
        written_paths = [o.image_path for o in result.outcomes if o.status == "written"]
        for img_path in written_paths:
            self._update_single_image_status(img_path)
        if written_paths and self._current_dir is not None:
            self.annotations_changed.emit(str(self._current_dir))
        msg = (
            f"SAM 2.1 已向后追踪 {result.processed_frames} 帧"
            f"（写入 {result.written_frames} 帧、新增 {result.total_added_boxes} 个框），按 D 逐帧验收"
        )
        self.save_state_label.setText(msg)
        self.canvas.show_hud_message(msg, color="#0d9488", duration_ms=2600)

    def show_shortcut_help(self) -> ShortcutHelpDialog:
        """打开（或在已打开时关闭）非模态快捷键速查面板，返回面板实例。

        面板实例复用并由工作台持有；关闭后焦点交还画布，保证单键快捷键继续可用。
        """
        dlg = self._shortcut_help_dlg
        if dlg is not None and dlg.isVisible():
            dlg.close()
            self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
            return dlg
        if dlg is None:
            dlg = ShortcutHelpDialog(self)
            dlg.finished.connect(lambda *_a: self.canvas.setFocus(Qt.FocusReason.OtherFocusReason))
            self._shortcut_help_dlg = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def _copy_boxes_from_previous_image(self) -> bool:
        """一键复用上一张图片的全部标注框到当前图（跨分辨率自动缩放、同类高重合自动去重、支持 Ctrl+Z 撤回）。"""
        if self._doc is None:
            return False
        prev_path = self._resolve_previous_image_path()
        if prev_path is None:
            self.save_state_label.setText("当前已是第一张图片，无上一张可复用")
            self.canvas.show_hud_message("当前已是第一张图片，无上一张可复用", color="#57606a", duration_ms=1300)
            return False

        prev_doc = load_image_annotation(prev_path)
        if not prev_doc.boxes:
            self.save_state_label.setText(f"上一张「{prev_path.name}」暂无目标框可复用")
            self.canvas.show_hud_message("上一张图片暂无目标框可复用", color="#57606a", duration_ms=1300)
            return False

        cur_w = self._doc.image_width
        cur_h = self._doc.image_height
        prev_w = prev_doc.image_width
        prev_h = prev_doc.image_height
        scale_x = (
            float(cur_w) / float(prev_w)
            if (cur_w > 0 and prev_w > 0 and cur_w != prev_w)
            else 1.0
        )
        scale_y = (
            float(cur_h) / float(prev_h)
            if (cur_h > 0 and prev_h > 0 and cur_h != prev_h)
            else 1.0
        )

        imported: list[RectAnnotation] = []
        skipped_dup = 0
        unseen_labels: list[str] = []
        existing = list(self._doc.boxes)

        for src in prev_doc.boxes:
            cand = RectAnnotation(
                label=src.label,
                x1=src.x1 * scale_x,
                y1=src.y1 * scale_y,
                x2=src.x2 * scale_x,
                y2=src.y2 * scale_y,
                difficult=src.difficult,
                group_id=src.group_id,
            )
            if cur_w > 0 and cur_h > 0:
                cand = cand.clamped(cur_w, cur_h)
            if (
                cand.width < AnnotationCanvasView.MIN_BOX_SIZE_PX
                or cand.height < AnnotationCanvasView.MIN_BOX_SIZE_PX
            ):
                continue
            if any(ex.label == cand.label and _rect_iou(ex, cand) >= 0.95 for ex in existing):
                skipped_dup += 1
                continue
            imported.append(cand)
            existing.append(cand)
            if cand.label and cand.label not in self._classes and cand.label not in unseen_labels:
                unseen_labels.append(cand.label)

        if not imported:
            msg = (
                f"上一张的 {skipped_dup} 个框已全部存在，无需重复导入"
                if skipped_dup > 0
                else "上一张图片的框超出当前图有效范围"
            )
            self.save_state_label.setText(msg)
            self.canvas.show_hud_message(msg, color="#57606a", duration_ms=1400)
            return False

        self._push_undo_snapshot()
        if unseen_labels:
            self._merge_classes(unseen_labels, replace_order=False)
        self._doc.boxes.extend(imported)
        self._apply_boxes_change(selected_idx=len(self._doc.boxes) - 1)
        self.canvas.ensure_box_visible(len(self._doc.boxes) - 1)
        extra = f"（已跳过 {skipped_dup} 个重合框）" if skipped_dup > 0 else ""
        msg = f"已从上一张复用 {len(imported)} 个框{extra}（Ctrl+Z 可撤回）"
        self.save_state_label.setText(msg)
        self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1600)
        return True

    def _on_canvas_box_drawn(self, x1: float, y1: float, x2: float, y2: float) -> None:
        if self._doc is None:
            return
        label = self._active_label
        if not label or self.prompt_label_after_draw_chk.isChecked():
            dlg = ClassPickerDialog(
                self._classes,
                current_label=label,
                counts=self._current_class_counts(),
                title="为新标注框选择或搜索类别",
                parent=self,
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            label = dlg.selected_label()
            self._set_active_class(label)

        self._push_undo_snapshot()
        new_box = RectAnnotation(label=label, x1=x1, y1=y1, x2=x2, y2=y2)
        if self._doc.image_width > 0 and self._doc.image_height > 0:
            new_box = new_box.clamped(self._doc.image_width, self._doc.image_height)
        self._doc.boxes.append(new_box)
        # 画框完成后不自动选中新框，方便连续画框或按 1~9 切换下一框类别而不会误改刚画好的框
        self._apply_boxes_change(selected_idx=-1)
        # 若开启「画完一个框后自动返回编辑模式」，完成画框后立即切回编辑态防止复核补漏时误画
        if self._exit_draw_after_box and self.canvas.drawing():
            self.canvas.set_mode(AnnotationCanvasView.MODE_EDIT)

    def _on_canvas_box_geometry_committed(
        self, idx: int, x1: float, y1: float, x2: float, y2: float
    ) -> None:
        if self._doc is None or not (0 <= idx < len(self._doc.boxes)):
            return
        if self._is_box_locked(idx):
            self._warn_locked_box(idx)
            self.canvas.set_boxes(self._doc.boxes, selected_index=idx)
            return
        self._push_undo_snapshot()
        old = self._doc.boxes[idx]
        updated = RectAnnotation(
            label=old.label,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            score=old.score,
            description=old.description,
            difficult=old.difficult,
            group_id=old.group_id,
            flags=copy.deepcopy(old.flags),
        )
        if self._doc.image_width > 0 and self._doc.image_height > 0:
            updated = updated.clamped(self._doc.image_width, self._doc.image_height)
        self._doc.boxes[idx] = updated
        self._apply_boxes_change(selected_idx=idx)

    def _on_canvas_boxes_geometry_committed(
        self, updates: list[tuple[int, float, float, float, float]]
    ) -> None:
        """提交画布多选整组平移结果，合并为单次撤销快照并保持多选高亮。"""
        if self._doc is None or not updates:
            return
        valid_updates = [
            (idx, x1, y1, x2, y2)
            for idx, x1, y1, x2, y2 in updates
            if 0 <= idx < len(self._doc.boxes) and not self._is_box_locked(idx)
        ]
        if not valid_updates:
            return
        sel_indices = self.canvas.selected_indices()
        primary = self.canvas.selected_index()
        self._push_undo_snapshot()
        for idx, x1, y1, x2, y2 in valid_updates:
            old = self._doc.boxes[idx]
            updated = RectAnnotation(
                label=old.label,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                score=old.score,
                description=old.description,
                difficult=old.difficult,
                group_id=old.group_id,
                flags=copy.deepcopy(old.flags),
            )
            if self._doc.image_width > 0 and self._doc.image_height > 0:
                updated = updated.clamped(self._doc.image_width, self._doc.image_height)
            self._doc.boxes[idx] = updated
        self._apply_boxes_change(selected_idx=primary, selected_indices=sel_indices)

    def _relabel_boxes(self, indices: list[int], new_label: str) -> int:
        """批量修改多个目标框的类别（自动跳过已锁定框，合并为单次撤销），返回实际改动数。"""
        if self._doc is None:
            return 0
        clean = new_label.strip()
        if not clean:
            return 0
        valid = [i for i in indices if 0 <= i < len(self._doc.boxes)]
        if not valid:
            return 0
        unlocked = [i for i in valid if not self._is_box_locked(i)]
        skipped_locked = len(valid) - len(unlocked)
        if not unlocked:
            self._warn_locked_box(valid[0])
            return 0
        to_change = [i for i in unlocked if self._doc.boxes[i].label != clean]
        if not to_change:
            return 0
        primary = self.canvas.selected_index()
        self._push_undo_snapshot()
        for idx in to_change:
            self._doc.boxes[idx].label = clean
        if clean not in self._classes:
            self._classes.append(clean)
        self._apply_boxes_change(selected_idx=primary, selected_indices=valid)
        if len(valid) > 1:
            extra = f"（已跳过 {skipped_locked} 个锁定框）" if skipped_locked else ""
            msg = f"已批量将 {len(to_change)} 个框改为「{clean}」{extra}"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1400)
        return len(to_change)

    def _relabel_box(self, idx: int, new_label: str) -> None:
        self._relabel_boxes([idx], new_label)

    def _prompt_relabel_selected_box(self) -> None:
        sel_indices = self.canvas.selected_indices()
        if self._doc is None or not sel_indices:
            return
        unlocked = [i for i in sel_indices if not self._is_box_locked(i)]
        if not unlocked:
            self._warn_locked_box(sel_indices[0])
            return
        cur_label = self._doc.boxes[unlocked[0]].label
        title = (
            f"批量修改 {len(unlocked)} 个选中框类别"
            if len(sel_indices) > 1
            else "修改选中框类别"
        )
        dlg = ClassPickerDialog(
            self._classes,
            current_label=cur_label,
            counts=self._current_class_counts(),
            title=title,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            chosen = dlg.selected_label()
            self._set_active_class(chosen)
            self._relabel_boxes(sel_indices, chosen)

    def _duplicate_selected_box(self) -> None:
        sel_indices = self.canvas.selected_indices()
        if self._doc is None or not sel_indices:
            return
        self._push_undo_snapshot()
        offset = 14.0
        new_indices: list[int] = []
        for idx in sel_indices:
            src = self._doc.boxes[idx]
            bw = src.width
            bh = src.height
            nx1 = src.x1 + offset
            ny1 = src.y1 + offset
            if self._doc.image_width > 0 and nx1 + bw > self._doc.image_width:
                nx1 = max(0.0, src.x1 - offset)
            if self._doc.image_height > 0 and ny1 + bh > self._doc.image_height:
                ny1 = max(0.0, src.y1 - offset)
            dup = RectAnnotation(
                label=src.label,
                x1=nx1,
                y1=ny1,
                x2=nx1 + bw,
                y2=ny1 + bh,
            )
            self._doc.boxes.append(dup)
            new_indices.append(len(self._doc.boxes) - 1)
        self._apply_boxes_change(selected_idx=new_indices[-1], selected_indices=new_indices)

    def _delete_selected_box(self) -> None:
        sel_indices = self.canvas.selected_indices()
        if self._doc is None or not sel_indices:
            return
        to_delete = sorted(i for i in sel_indices if not self._is_box_locked(i))
        skipped_locked = len(sel_indices) - len(to_delete)
        if not to_delete:
            self._warn_locked_box(sel_indices[0])
            return
        self._push_undo_snapshot()
        was_solo_idx = self._solo_inspect_index
        del_set = set(to_delete)
        kept_boxes: list[RectAnnotation] = []
        old_to_new: dict[int, int] = {}
        new_locked: set[int] = set()
        for old_i, box in enumerate(self._doc.boxes):
            if old_i in del_set:
                continue
            new_i = len(kept_boxes)
            kept_boxes.append(box)
            old_to_new[old_i] = new_i
            if old_i in self._locked_box_indices:
                new_locked.add(new_i)
        self._doc.boxes = kept_boxes
        self._remap_hidden_boxes(old_to_new)
        self._locked_box_indices = new_locked
        # 若在逐框单显巡检中删掉了当前独显框，自动把巡检续接到下一个剩余候选框
        solo_next_target: int | None = None
        if was_solo_idx is not None:
            if was_solo_idx in old_to_new:
                self._solo_inspect_index = old_to_new[was_solo_idx]
            else:
                self._solo_inspect_index = None
                if kept_boxes:
                    candidates = self._solo_candidate_indices()
                    if candidates:
                        # 尽量定位到紧跟被删框之后的候选框，否则回绕首个候选
                        after_pos = sum(1 for k in range(was_solo_idx) if k in old_to_new)
                        solo_next_target = next((c for c in candidates if c >= after_pos), candidates[0])
                    else:
                        self._solo_pre_hidden_order = None
                else:
                    self._solo_pre_hidden_order = None
        if solo_next_target is not None:
            self._apply_solo_target_state(solo_next_target)
            self._apply_boxes_change(selected_idx=solo_next_target)
            self.canvas.ensure_box_visible(solo_next_target)
        else:
            # 删除后清空选中态，避免连按 Del 误删下一个框或误触方向键/数字键改到其他框
            self._apply_boxes_change(selected_idx=-1)
        if len(to_delete) > 1 or skipped_locked:
            extra = f"（已跳过 {skipped_locked} 个锁定框）" if skipped_locked else ""
            msg = f"已批量删除 {len(to_delete)} 个目标框{extra}（Ctrl+Z 可撤回）"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1500)

    def _clear_all_boxes(self) -> None:
        if self._doc is None or not self._doc.boxes:
            return
        locked_indices = sorted(i for i in self._locked_box_indices if 0 <= i < len(self._doc.boxes))
        if len(locked_indices) >= len(self._doc.boxes):
            msg = "当前全部目标框均已锁定，请先解锁后再清空"
            self.save_state_label.setText(msg)
            self.canvas.show_hud_message(msg, color="#bf8700", duration_ms=1600)
            return
        self._push_undo_snapshot()
        if locked_indices:
            kept_boxes = [self._doc.boxes[i] for i in locked_indices]
            old_to_new = {old_i: new_i for new_i, old_i in enumerate(locked_indices)}
            self._doc.boxes = kept_boxes
            self._locked_box_indices = set(range(len(kept_boxes)))
            self._remap_hidden_boxes(old_to_new)
            if self._solo_inspect_index is not None:
                if self._solo_inspect_index in old_to_new:
                    self._solo_inspect_index = old_to_new[self._solo_inspect_index]
                else:
                    self._solo_inspect_index = None
                    self._solo_pre_hidden_order = None
            self._apply_boxes_change(selected_idx=-1)
            msg = f"已清空未锁定框，保留 {len(kept_boxes)} 个已锁定框（Ctrl+Z 可撤回）"
            self.save_state_label.setText(msg)
            self.canvas.show_hud_message(msg, color="#bf8700", duration_ms=1700)
        else:
            self._doc.boxes.clear()
            self._reset_box_visibility_state()
            self._locked_box_indices.clear()
            self._apply_boxes_change(selected_idx=-1)

    def _clear_missing_hint(self) -> None:
        if self._doc is None:
            return
        self._push_undo_snapshot()
        self._doc.flags["has_missing_hint"] = False
        self._doc.flags["missing_note"] = ""
        self._doc.flags["issue_flag"] = False
        self._doc.flags["issue_note"] = ""
        self._apply_boxes_change(selected_idx=self.canvas.selected_index())

    def _verify_and_next(self) -> None:
        """标记当前图已复核通过（自动清除漏标与问题标记并保存 .json，0 框保存为空图负样本），再切下一张。"""
        if self._doc is None:
            return
        self._doc.flags["verified"] = True
        self._doc.flags["has_missing_hint"] = False
        self._doc.flags["missing_note"] = ""
        self._doc.flags["issue_flag"] = False
        self._doc.flags["issue_note"] = ""
        self._dirty = True
        if self.save_current_annotation(force=True):
            self._refresh_review_banner()
            self.open_next_image()

    # ------------------------------------------------------------------
    # 本地 SAM 像素级贴边收紧、SAM 点选标注与单框局部 AI 精修
    # ------------------------------------------------------------------
    def _resolve_sam_model_name(self) -> str:
        """从全局共享设置读取工作台本地 SAM 2.1 点选与收框模型权重名或路径。"""
        return (self.settings_store.preferences.sam_model_name or "").strip() or "sam2.1_t.pt"

    def _resolve_sam_device(self) -> str:
        """获取本地 SAM 使用的推理设备（遵守全局 GPU 加速偏好；若硬件探测未完则同步兜底）。"""
        if not self.settings_store.preferences.default_prefer_gpu:
            return "cpu"
        dev_info = self.device_info
        if dev_info is None or dev_info.probing:
            dev_info = detect_compute_device()
            self.device_info = dev_info
        return dev_info.recommended_device

    def _schedule_sam_precompute(self, *, immediate: bool = False) -> None:
        """在已热激活 SAM 模型后按防抖策略调度当前图后台视觉特征预编码。

        设计边界：
            仅当当前工作台可见、已有打开图片且当前 `(sam_model, device)` 已驻留 `_sam_refiner_cache`
            （即本会话已使用过 SAM，无冷启动/下载风险）时才调度；快速连按 A/D 翻图时通过 220ms
            防抖合并跳过中间过渡图；有训练/评估等 GPU 互斥任务运行时自动静默跳过。
        """
        self._sam_precompute_timer.stop()
        if self._doc is None or not self.isVisible():
            return
        cache_key = (self._resolve_sam_model_name(), self._resolve_sam_device())
        with self._sam_refiner_lock:
            refiner = self._sam_refiner_cache.get(cache_key)
        if refiner is None or not callable(getattr(refiner, "precompute_image", None)):
            return
        image_key = _build_sam_image_key(self._doc.image_path)
        has_fn = getattr(refiner, "has_cached_image", None)
        if callable(has_fn) and has_fn(image_key):
            return
        if immediate:
            self._trigger_sam_precompute()
        else:
            self._sam_precompute_timer.start()

    def _trigger_sam_precompute(self) -> None:
        if self._doc is None or not self.isVisible():
            return
        if (
            (self.sam_precompute_worker is not None and self.sam_precompute_worker.isRunning())
            or (self.sam_worker is not None and self.sam_worker.isRunning())
            or (self.sam_point_worker is not None and self.sam_point_worker.isRunning())
        ):
            return
        if self.gpu_guard is not None and self.gpu_guard.active_task_name() is not None:
            return
        cache_key = (self._resolve_sam_model_name(), self._resolve_sam_device())
        with self._sam_refiner_lock:
            refiner = self._sam_refiner_cache.get(cache_key)
        if refiner is None or not callable(getattr(refiner, "precompute_image", None)):
            return
        image_path = self._doc.image_path
        image_key = _build_sam_image_key(image_path)
        has_fn = getattr(refiner, "has_cached_image", None)
        if callable(has_fn) and has_fn(image_key):
            return

        self.sam_precompute_worker = _SamPrecomputeWorker(
            image_path,
            image_key,
            refiner,
            bgr_cache=self._sam_bgr_cache,
            bgr_cache_lock=self._sam_bgr_lock,
        )
        self.sam_precompute_worker.precomputed.connect(self._on_sam_precompute_ready)
        self.sam_precompute_worker.finished.connect(self._on_sam_precompute_done)
        self.sam_precompute_worker.start()

    def _on_sam_precompute_ready(
        self, img_path_str: str, _image_key: str, encoded_new: bool, elapsed_ms: int
    ) -> None:
        if (
            not encoded_new
            or self._doc is None
            or str(self._doc.image_path.resolve()) != img_path_str
        ):
            return
        # 仅在当前没有进行中的点选草稿或排队任务时轻提示，避免覆盖操作反馈
        if (
            self._pending_sam_point_request is None
            and self._pending_sam_refine_request is None
            and not self.canvas.sam_points()
        ):
            self.save_state_label.setText(
                f"SAM 特征已预热（{elapsed_ms} ms），当前图点选/收框近实时响应"
            )

    def _on_sam_precompute_done(self) -> None:
        if self._drain_pending_sam_refine_request():
            return
        if self._pending_sam_point_request is not None:
            self._drain_pending_sam_point_request()
            return
        if self._pending_sam_hover_pos is not None:
            self._trigger_sam_hover_preview()
        # 预编码期间用户可能切到了另一张新图，补排一次当前图预编码
        self._schedule_sam_precompute()

    def _launch_sam_box_worker(
        self, image_path: Path, targets: list[tuple[int, RectAnnotation]]
    ) -> None:
        if self.gpu_guard is not None and not self.gpu_guard.try_acquire(self, "工作台本地 SAM 收框"):
            return

        device = self._resolve_sam_device()
        sam_model = self._resolve_sam_model_name()
        image_key = _build_sam_image_key(image_path)

        self.sam_worker = _SamBoxRefineWorker(
            image_path,
            targets,
            image_key=image_key,
            device=device,
            model_name=sam_model,
            refiner_cache=self._sam_refiner_cache,
            refiner_cache_lock=self._sam_refiner_lock,
            bgr_cache=self._sam_bgr_cache,
            bgr_cache_lock=self._sam_bgr_lock,
        )
        if self.gpu_guard is not None:
            self.gpu_guard.bind(self.sam_worker, "工作台本地 SAM 收框")
        self.sam_worker.refined_ready.connect(self._on_sam_refine_finished)
        self.sam_worker.failed.connect(self._on_sam_refine_failed)
        self.sam_worker.finished.connect(self._on_sam_box_worker_done)
        self._refresh_action_states()
        self.save_state_label.setText(f"正在用本地 SAM ({Path(sam_model).name}) 收紧 {len(targets)} 个框...")
        self.sam_worker.start()

    def _drain_pending_sam_refine_request(self) -> bool:
        if self._pending_sam_refine_request is None:
            return False
        if (
            (self.sam_worker is not None and self.sam_worker.isRunning())
            or (self.sam_point_worker is not None and self.sam_point_worker.isRunning())
            or (self.sam_precompute_worker is not None and self.sam_precompute_worker.isRunning())
        ):
            return False
        img_path, targets = self._pending_sam_refine_request
        self._pending_sam_refine_request = None
        if self._doc is None or self._doc.image_path != img_path or not targets:
            return False
        self._launch_sam_box_worker(img_path, targets)
        return True

    def _on_sam_refine_clicked(self) -> None:
        if self._doc is None or not self._doc.boxes:
            return
        if (self.sam_worker is not None and self.sam_worker.isRunning()) or (
            self.sam_point_worker is not None and self.sam_point_worker.isRunning()
        ):
            return
        sel_indices = self.canvas.selected_indices()
        if sel_indices:
            targets = [
                (i, self._doc.boxes[i])
                for i in sel_indices
                if 0 <= i < len(self._doc.boxes) and not self._is_box_locked(i)
            ]
            if not targets:
                self._warn_locked_box(sel_indices[0])
                return
        else:
            targets = [
                (i, b)
                for i, b in enumerate(self._doc.boxes)
                if not self._is_box_locked(i) and self.canvas.is_box_visible(i)
            ]
            if not targets:
                msg = "当前没有可收紧的可见未锁定目标框"
                self.save_state_label.setText(msg)
                self.canvas.show_hud_message(msg, color="#bf8700", duration_ms=1500)
                return

        self._sam_precompute_timer.stop()
        if self.sam_precompute_worker is not None and self.sam_precompute_worker.isRunning():
            self._pending_sam_refine_request = (
                self._doc.image_path,
                [(idx, b.clone()) for idx, b in targets],
            )
            self.save_state_label.setText("正在完成 SAM 图像特征编码，随后立即收紧目标框...")
            return

        self._launch_sam_box_worker(self._doc.image_path, targets)

    def _on_sam_box_worker_done(self) -> None:
        self._refresh_action_states()
        if self._drain_pending_sam_refine_request():
            return
        self._drain_pending_sam_point_request()

    def _on_sam_refine_finished(
        self, img_path_str: str, refined_map: dict, cache_hit: bool = False, elapsed_ms: int = 0
    ) -> None:
        if self._doc is None or str(self._doc.image_path.resolve()) != img_path_str:
            return
        if not refined_map:
            self.save_state_label.setText("SAM 未检出更紧贴的有效轮廓，保持原框")
            return
        self._push_undo_snapshot()
        changed = 0
        for idx, coords in refined_map.items():
            if 0 <= idx < len(self._doc.boxes):
                x1, y1, x2, y2 = coords
                old = self._doc.boxes[idx]
                flags = copy.deepcopy(old.flags)
                flags["box_refined"] = True
                self._doc.boxes[idx] = RectAnnotation(
                    label=old.label,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=old.score,
                    description=old.description,
                    difficult=old.difficult,
                    group_id=old.group_id,
                    flags=flags,
                ).clamped(self._doc.image_width, self._doc.image_height)
                changed += 1
        self._apply_boxes_change(selected_idx=self.canvas.selected_index())
        if elapsed_ms > 0:
            cache_tag = f"复用特征缓存 · {elapsed_ms} ms" if cache_hit else f"已缓存特征 · {elapsed_ms} ms"
            self.save_state_label.setText(f"SAM 已收紧 {changed} 个框（{cache_tag} · Ctrl+Z 可一键撤回）")
        else:
            self.save_state_label.setText(f"SAM 已收紧 {changed} 个框（Ctrl+Z 可一键撤回）")

    def _on_sam_refine_failed(self, msg: str) -> None:
        self.save_state_label.setText("SAM 收框失败")
        QMessageBox.warning(self, "本地 SAM 收框失败", msg)

    def _on_sam_hover_chk_clicked(self, checked: bool) -> None:
        self._sam_hover_user_toggled = True
        if not checked:
            self._sam_hover_timer.stop()
            self._sam_hover_req_id += 1
            self._pending_sam_hover_pos = None
            self.canvas.clear_sam_hover_preview()

    def _on_sam_hover_pos_changed(self, x: float, y: float) -> None:
        """响应 SAM 点选模式光标移动：防抖触发基于已缓存图像特征的实时轮廓预览。"""
        if x < 0.0 or y < 0.0:
            self._sam_hover_timer.stop()
            self._sam_hover_req_id += 1
            self._pending_sam_hover_pos = None
            self._last_sam_hover_pos = None
            self.canvas.clear_sam_hover_preview()
            return
        if (
            not self.sam_hover_preview_chk.isChecked()
            or self._doc is None
            or not self.isVisible()
            or not self.canvas.sam_pointing()
            or bool(self.canvas.sam_points())
        ):
            return
        if self._last_sam_hover_pos is not None:
            if math.hypot(x - self._last_sam_hover_pos[0], y - self._last_sam_hover_pos[1]) < 4.0:
                return
        self._pending_sam_hover_pos = (float(x), float(y))
        if not self._sam_hover_timer.isActive():
            self._sam_hover_timer.start()

    def _trigger_sam_hover_preview(self) -> None:
        pos = self._pending_sam_hover_pos
        if pos is None:
            return
        if (
            not self.sam_hover_preview_chk.isChecked()
            or self._doc is None
            or not self.isVisible()
            or not self.canvas.sam_pointing()
            or bool(self.canvas.sam_points())
        ):
            self._pending_sam_hover_pos = None
            return
        if (
            (self.sam_hover_worker is not None and self.sam_hover_worker.isRunning())
            or (self.sam_point_worker is not None and self.sam_point_worker.isRunning())
            or (self.sam_worker is not None and self.sam_worker.isRunning())
            or (self.sam_precompute_worker is not None and self.sam_precompute_worker.isRunning())
        ):
            return
        if self.gpu_guard is not None and self.gpu_guard.active_task_name() is not None:
            return

        cache_key = (self._resolve_sam_model_name(), self._resolve_sam_device())
        with self._sam_refiner_lock:
            refiner = self._sam_refiner_cache.get(cache_key)
        if refiner is None:
            return
        image_path = self._doc.image_path
        image_key = _build_sam_image_key(image_path)
        has_fn = getattr(refiner, "has_cached_image", None)
        if callable(has_fn) and not has_fn(image_key):
            # 仅对已完成特征编码的图片启用实时悬停预览，避免阻塞编码或冷载模型
            return

        self._pending_sam_hover_pos = None
        self._last_sam_hover_pos = pos
        self._sam_hover_req_id += 1
        req_id = self._sam_hover_req_id
        self.sam_hover_worker = _SamHoverPreviewWorker(
            req_id,
            image_path,
            image_key,
            pos,
            refiner,
            bgr_cache=self._sam_bgr_cache,
            bgr_cache_lock=self._sam_bgr_lock,
        )
        self.sam_hover_worker.hover_ready.connect(self._on_sam_hover_finished)
        self.sam_hover_worker.finished.connect(self._on_sam_hover_worker_done)
        self.sam_hover_worker.start()

    def _on_sam_hover_finished(
        self, req_id: int, img_path_str: str, coords: object, contours: object
    ) -> None:
        if (
            req_id != self._sam_hover_req_id
            or self._doc is None
            or str(self._doc.image_path.resolve()) != img_path_str
            or not self.canvas.sam_pointing()
            or bool(self.canvas.sam_points())
            or not self.sam_hover_preview_chk.isChecked()
        ):
            return
        if isinstance(coords, tuple) and len(coords) == 4:
            rect = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
            polys = contours if isinstance(contours, list) else []
            self.canvas.set_sam_hover_preview(rect, polys)
        else:
            self.canvas.clear_sam_hover_preview()

    def _on_sam_hover_worker_done(self) -> None:
        if self._drain_pending_sam_refine_request():
            return
        if self._pending_sam_point_request is not None:
            self._drain_pending_sam_point_request()
            return
        if self._pending_sam_hover_pos is not None:
            self._trigger_sam_hover_preview()

    def _on_sam_points_changed(self, raw_points: list) -> None:
        """响应画布点选提示点变更：按最新点集异步调用本地 SAM 2.1 更新预览框与轮廓，防并发乱序覆盖。"""
        self._sam_hover_timer.stop()
        self._sam_hover_req_id += 1
        self._pending_sam_hover_pos = None
        self._sam_point_req_id += 1
        req_id = self._sam_point_req_id
        points = [(float(x), float(y), 1 if int(lbl) == 1 else 0) for x, y, lbl in raw_points]
        if self._doc is None or not points or not any(lbl == 1 for _, _, lbl in points):
            self._pending_sam_point_request = None
            self.canvas.set_sam_preview_rect(None, predicting=False)
            return

        self._sam_precompute_timer.stop()
        if (
            (self.sam_point_worker is not None and self.sam_point_worker.isRunning())
            or (self.sam_worker is not None and self.sam_worker.isRunning())
            or (self.sam_precompute_worker is not None and self.sam_precompute_worker.isRunning())
            or (self.sam_hover_worker is not None and self.sam_hover_worker.isRunning())
        ):
            self._pending_sam_point_request = (req_id, self._doc.image_path, points)
            if self.sam_precompute_worker is not None and self.sam_precompute_worker.isRunning():
                self.save_state_label.setText("正在完成 SAM 图像特征编码，随后立即分割...")
            else:
                self.save_state_label.setText("已排队最新 SAM 点选分割请求...")
            return

        self._launch_sam_point_worker(req_id, self._doc.image_path, points)

    def _launch_sam_point_worker(
        self, req_id: int, image_path: Path, points: list[tuple[float, float, int]]
    ) -> None:
        if self.gpu_guard is not None and not self.gpu_guard.try_acquire(self, "工作台本地 SAM 点选标注"):
            self.canvas.set_sam_preview_rect(self.canvas.sam_preview_rect(), predicting=False)
            return

        device = self._resolve_sam_device()
        sam_model = self._resolve_sam_model_name()
        image_key = _build_sam_image_key(image_path)
        self.sam_point_worker = _SamPointSegmentWorker(
            req_id,
            image_path,
            points,
            image_key=image_key,
            device=device,
            model_name=sam_model,
            refiner_cache=self._sam_refiner_cache,
            refiner_cache_lock=self._sam_refiner_lock,
            bgr_cache=self._sam_bgr_cache,
            bgr_cache_lock=self._sam_bgr_lock,
        )
        if self.gpu_guard is not None:
            self.gpu_guard.bind(self.sam_point_worker, "工作台本地 SAM 点选标注")
        self.sam_point_worker.segment_ready.connect(self._on_sam_point_finished)
        self.sam_point_worker.failed.connect(self._on_sam_point_failed)
        self.sam_point_worker.finished.connect(self._on_sam_point_worker_done)
        self._refresh_action_states()
        self.save_state_label.setText(
            f"正在用本地 SAM ({Path(sam_model).name}) 分割点选目标（{len(points)} 个提示点）..."
        )
        self.sam_point_worker.start()

    def _drain_pending_sam_point_request(self) -> None:
        if self._pending_sam_point_request is None:
            return
        if (
            (self.sam_point_worker is not None and self.sam_point_worker.isRunning())
            or (self.sam_worker is not None and self.sam_worker.isRunning())
            or (self.sam_precompute_worker is not None and self.sam_precompute_worker.isRunning())
            or (self.sam_hover_worker is not None and self.sam_hover_worker.isRunning())
        ):
            return
        req_id, img_path, points = self._pending_sam_point_request
        self._pending_sam_point_request = None
        if (
            self._doc is None
            or not self.canvas.sam_pointing()
            or req_id != self._sam_point_req_id
            or self._doc.image_path != img_path
        ):
            return
        self._launch_sam_point_worker(req_id, img_path, points)

    def _on_sam_point_worker_done(self) -> None:
        self._refresh_action_states()
        if self._drain_pending_sam_refine_request():
            return
        self._drain_pending_sam_point_request()

    def _on_sam_point_finished(
        self,
        req_id: int,
        img_path_str: str,
        coords: object,
        contours: object = None,
        cache_hit: bool = False,
        elapsed_ms: int = 0,
    ) -> None:
        if (
            self._doc is None
            or req_id != self._sam_point_req_id
            or str(self._doc.image_path.resolve()) != img_path_str
            or not self.canvas.sam_pointing()
        ):
            return
        if isinstance(coords, tuple) and len(coords) == 4:
            x1, y1, x2, y2 = (float(v) for v in coords)
            polys = contours if isinstance(contours, list) else []
            self.canvas.set_sam_preview_rect((x1, y1, x2, y2), predicting=False, contours=polys)
            if elapsed_ms > 0:
                cache_tag = f"复用特征缓存 · {elapsed_ms} ms" if cache_hit else f"已缓存特征 · {elapsed_ms} ms"
                self.save_state_label.setText(
                    f"SAM 预览就绪（{cache_tag}）：Enter 确认落框，右键排除背景，Esc 取消"
                )
            else:
                self.save_state_label.setText("SAM 预览就绪：Enter 确认落框，右键排除背景，Esc 取消")
        else:
            self.canvas.set_sam_preview_rect(None, predicting=False)
            self.save_state_label.setText("SAM 未分割出有效目标轮廓，可继续补点或 Esc 取消")

    def _on_sam_point_failed(self, req_id: int, msg: str) -> None:
        if req_id != self._sam_point_req_id:
            return
        self.canvas.set_sam_preview_rect(None, predicting=False)
        self.save_state_label.setText("SAM 点选分割失败")
        QMessageBox.warning(self, "本地 SAM 点选标注失败", msg)

    def _commit_sam_point_preview(self) -> None:
        """将当前画布上的 SAM 点选预览框落盘为正式矩形标注并重置点选草稿（保持点选模式连续标注）。"""
        if self._doc is None:
            return
        rect = self.canvas.sam_preview_rect()
        if rect is None:
            return
        x1, y1, x2, y2 = rect
        if (x2 - x1) < AnnotationCanvasView.MIN_BOX_SIZE_PX or (
            y2 - y1
        ) < AnnotationCanvasView.MIN_BOX_SIZE_PX:
            return

        label = self._active_label
        if not label or self.prompt_label_after_draw_chk.isChecked():
            dlg = ClassPickerDialog(
                self._classes,
                current_label=label,
                counts=self._current_class_counts(),
                title="为 SAM 点选框选择或搜索类别",
                parent=self,
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            label = dlg.selected_label()
            self._set_active_class(label)

        self._push_undo_snapshot()
        new_box = RectAnnotation(
            label=label,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            description="sam_point: 本地 SAM 点选标注",
            flags={"llm_added": False, "box_refined": True},
        )
        if self._doc.image_width > 0 and self._doc.image_height > 0:
            new_box = new_box.clamped(self._doc.image_width, self._doc.image_height)
        self._doc.boxes.append(new_box)
        self._sam_point_req_id += 1
        self._pending_sam_point_request = None
        self.canvas.clear_sam_prompt(emit_signal=False)
        # SAM 点选落框后同样不自动选中新框，保持画布清爽并便于连续点标下一个目标
        self._apply_boxes_change(selected_idx=-1)
        self.save_state_label.setText(f"已落框「{label}」（Ctrl+Z 可撤回）")
        self.canvas.show_hud_message(
            f"已通过 SAM 点选标注「{label}」· 可继续点击下一个目标",
            color="#0d9488",
            duration_ms=1500,
        )

    def _on_llm_fix_box_clicked(self) -> None:
        """对当前选中的单个目标框发起局部裁剪 AI 精修（读取全局 AI 设置，并复用当前辅助判定规则）。"""
        if self._doc is None:
            return
        sel = self.canvas.selected_index()
        if not (0 <= sel < len(self._doc.boxes)):
            QMessageBox.information(self, "提示", "请先在画布或右侧列表中选中需要精修的单个目标框。")
            return
        if self._is_box_locked(sel):
            self._warn_locked_box(sel)
            return
        if self.llm_fix_worker is not None and self.llm_fix_worker.isRunning():
            return

        prefs = self.settings_store.preferences
        if self._llm_fix_client_override is None:
            ok, err_msg = validate_llm_credentials(prefs)
            if not ok:
                QMessageBox.warning(self, "缺少 AI 大模型配置", err_msg)
                return

        cfg = build_llm_probe_config(prefs, self.workspace_root)
        extra_classes: list[str] = []
        if self._review_guidance_provider is not None:
            extra_classes, guideline = self._review_guidance_provider()
            cfg.custom_guideline = guideline
        elif self._review_config_provider is not None:
            legacy_cfg = self._review_config_provider()
            extra_classes = list(getattr(legacy_cfg, "allowed_classes", []) or [])
            cfg.custom_guideline = str(getattr(legacy_cfg, "custom_guideline", "") or "").strip()

        merged_classes: list[str] = []
        seen: set[str] = set()
        for raw_cls in list(self._classes) + extra_classes:
            name = str(raw_cls).strip()
            if name and name not in seen:
                seen.add(name)
                merged_classes.append(name)
        cfg.allowed_classes = merged_classes

        target_box = self._doc.boxes[sel].clone()
        self.llm_fix_worker = _SingleBoxLlmFixWorker(
            self._doc.image_path,
            sel,
            target_box,
            cfg,
            merged_classes,
            client_override=self._llm_fix_client_override,
        )
        self.llm_fix_worker.fix_ready.connect(self._on_llm_fix_finished)
        self.llm_fix_worker.failed.connect(self._on_llm_fix_failed)
        self.llm_fix_worker.finished.connect(self._refresh_action_states)
        self._refresh_action_states()
        model_label = (cfg.model_name or "LLM").strip()
        self.save_state_label.setText(f"正在使用 {model_label} 局部精修框 #{sel + 1}...")
        self.canvas.show_hud_message(
            f"正在使用 {model_label} 局部精修选中框 #{sel + 1}（仅上传单框局部图）...",
            color="#0969da",
            duration_ms=4000,
        )
        self.llm_fix_worker.start()

    def _on_llm_fix_finished(
        self, img_path_str: str, box_idx: int, orig_box_obj: object, result_obj: object
    ) -> None:
        if self._doc is None or str(self._doc.image_path.resolve()) != img_path_str:
            self.save_state_label.setText("已切离原图，跳过单框 AI 精修回填")
            return
        if not (0 <= box_idx < len(self._doc.boxes)) or not isinstance(orig_box_obj, RectAnnotation):
            self.save_state_label.setText("目标框列表已变化，跳过单框 AI 精修回填")
            return

        cur = self._doc.boxes[box_idx]
        same_target = (
            cur.label == orig_box_obj.label
            and abs(cur.x1 - orig_box_obj.x1) <= 1e-2
            and abs(cur.y1 - orig_box_obj.y1) <= 1e-2
            and abs(cur.x2 - orig_box_obj.x2) <= 1e-2
            and abs(cur.y2 - orig_box_obj.y2) <= 1e-2
        )
        if not same_target:
            self.save_state_label.setText("该框在请求期间已被手动修改，已跳过 AI 覆盖")
            return

        action = str(getattr(result_obj, "action", "keep"))
        reason = str(getattr(result_obj, "reason", "") or "").strip()
        reason_suffix = f"：{reason}" if reason else ""

        if action == "delete":
            self._push_undo_snapshot()
            old_count = len(self._doc.boxes)
            self._doc.boxes.pop(box_idx)
            old_to_new = {
                old_i: (old_i if old_i < box_idx else old_i - 1)
                for old_i in range(old_count)
                if old_i != box_idx
            }
            self._remap_hidden_boxes(old_to_new)
            self._locked_box_indices = {
                old_to_new[i] for i in self._locked_box_indices if i in old_to_new
            }
            # AI 删框后清空选中态，不自动选中下一个框
            self._apply_boxes_change(selected_idx=-1)
            msg = f"AI 判定误检已删除{reason_suffix}（Ctrl+Z 可撤回）"
            self.save_state_label.setText(msg)
            self.canvas.show_hud_message(msg, color="#cf222e", duration_ms=2600)
            return

        new_label = str(getattr(result_obj, "label", cur.label) or cur.label).strip() or cur.label
        relabeled = bool(getattr(result_obj, "relabeled", False)) and new_label != cur.label
        refined = bool(getattr(result_obj, "refined", False))

        if not relabeled and not refined:
            msg = f"AI 核验通过，原框已符合规则{reason_suffix}"
            self.save_state_label.setText(msg)
            self.canvas.show_hud_message(msg, color="#1a7f37", duration_ms=2200)
            return

        self._push_undo_snapshot()
        if new_label not in self._classes:
            self._classes.append(new_label)
        flags = copy.deepcopy(cur.flags)
        if refined:
            flags["box_refined"] = True
        new_desc = cur.description
        if reason:
            tag = "ai_fix_relabel_refine" if (relabeled and refined) else ("ai_fix_relabel" if relabeled else "ai_fix_refine")
            new_desc = f"{tag}: {reason}"

        updated = RectAnnotation(
            label=new_label,
            x1=float(getattr(result_obj, "x1", cur.x1)),
            y1=float(getattr(result_obj, "y1", cur.y1)),
            x2=float(getattr(result_obj, "x2", cur.x2)),
            y2=float(getattr(result_obj, "y2", cur.y2)),
            score=cur.score,
            description=new_desc,
            difficult=cur.difficult,
            group_id=cur.group_id,
            flags=flags,
        )
        if self._doc.image_width > 0 and self._doc.image_height > 0:
            updated = updated.clamped(self._doc.image_width, self._doc.image_height)
        self._doc.boxes[box_idx] = updated
        self._apply_boxes_change(selected_idx=box_idx)

        change_parts: list[str] = []
        if relabeled:
            change_parts.append(f"改类 {cur.label}→{new_label}")
        if refined:
            change_parts.append("已精修边框")
        summary = "AI " + "、".join(change_parts) + f"{reason_suffix}（Ctrl+Z 可撤回）"
        self.save_state_label.setText(summary)
        self.canvas.show_hud_message(summary, color="#0969da", duration_ms=2600)

    def _on_llm_fix_failed(self, msg: str) -> None:
        self.save_state_label.setText("AI 局部精修失败")
        QMessageBox.warning(self, "单框 AI 局部精修失败", msg)

    # ------------------------------------------------------------------
    # 右侧目标框列表与画布双向同步
    # ------------------------------------------------------------------
    def _refresh_shape_list(
        self,
        selected_idx: int = -1,
        *,
        selected_indices: list[int] | set[int] | None = None,
        scroll_to_idx: int | None = None,
    ) -> None:
        vbar = self.shape_list.verticalScrollBar()
        prev_scroll = vbar.value() if vbar is not None else 0
        self._syncing_lists = True
        try:
            self.shape_list.clear()
            boxes = self._doc.boxes if self._doc is not None else []
            min_conf = self.canvas.min_confidence()
            hidden_cnt = sum(1 for i in range(len(boxes)) if not self.canvas.is_box_visible(i))
            locked_cnt = sum(1 for i in range(len(boxes)) if self._is_box_locked(i))
            suffix_parts: list[str] = []
            if self._solo_inspect_index is not None:
                candidates = self._solo_candidate_indices()
                if self._solo_inspect_index in candidates:
                    pos = candidates.index(self._solo_inspect_index) + 1
                    suffix_parts.append(f"单显{pos}/{len(candidates)}")
                else:
                    suffix_parts.append("单显")
            elif hidden_cnt > 0:
                suffix_parts.append(f"隐{hidden_cnt}")
            if locked_cnt > 0:
                suffix_parts.append(f"锁{locked_cnt}")
            extra_title = f" · {'/'.join(suffix_parts)}" if suffix_parts else ""
            self.obj_title_label.setText(f"目标框 ({len(boxes)}{extra_title})")
            for idx, b in enumerate(boxes):
                score_part = f" · {b.score:.2f}" if b.score is not None else ""
                size_part = f" [{int(round(b.width))}×{int(round(b.height))}]"
                is_low_conf = (
                    min_conf > 0.0 and b.score is not None and b.score < min_conf
                )
                is_hidden = not self.canvas.is_box_visible(idx)
                is_locked = self._is_box_locked(idx)
                state_tags: list[str] = []
                if idx in self._hidden_box_indices or b.label in self._hidden_classes:
                    state_tags.append("[隐]")
                elif is_low_conf:
                    state_tags.append("[低分]")
                if is_locked:
                    state_tags.append("[锁]")
                prefix_state = (" ".join(state_tags) + " ") if state_tags else ""
                tag = f"{prefix_state}#{idx + 1} {b.label}{score_part}{size_part}"
                rgb = (175, 184, 193) if is_hidden else label_color_rgb(b.label)
                item = QListWidgetItem(_make_color_icon(rgb), tag)
                # 通过自定义角色驱动每行左侧矢量小眼睛图标（睁眼=可见，斜杠闭眼=隐藏），显式禁用原生复选框
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                item.setData(_SHAPE_VISIBLE_ROLE, not is_hidden)
                item.setData(
                    _SHAPE_LOW_CONF_ROLE,
                    bool(
                        is_low_conf
                        and idx not in self._hidden_box_indices
                        and b.label not in self._hidden_classes
                    ),
                )
                if is_hidden:
                    item.setForeground(QColor("#8c959f"))
                elif is_locked:
                    item.setForeground(QColor("#7d4e00"))
                if b.description:
                    item.setToolTip(b.description)
                self.shape_list.addItem(item)

            target_sel = (
                sorted(i for i in selected_indices if 0 <= i < len(boxes))
                if selected_indices is not None
                else ([selected_idx] if 0 <= selected_idx < len(boxes) else [])
            )
            if target_sel:
                primary = selected_idx if selected_idx in target_sel else target_sel[-1]
                self.shape_list.setCurrentRow(primary)
                for row_i in target_sel:
                    it = self.shape_list.item(row_i)
                    if it is not None:
                        it.setSelected(True)
            if scroll_to_idx is not None and 0 <= scroll_to_idx < self.shape_list.count():
                target_item = self.shape_list.item(scroll_to_idx)
                if target_item is not None:
                    self.shape_list.scrollToItem(target_item)
            elif vbar is not None:
                vbar.setValue(min(prev_scroll, vbar.maximum()))
        finally:
            self._syncing_lists = False
        self._refresh_box_detail(selected_idx)
        self._refresh_box_visibility_controls()
        self._refresh_side_rail_badges()

    def _refresh_box_detail(self, idx: int) -> None:
        sel_indices = self.canvas.selected_indices()
        if self._doc is None or not sel_indices:
            self.box_detail_label.setText("")
            self.box_detail_panel.setVisible(False)
            return

        if len(sel_indices) > 1:
            locked_cnt = sum(1 for i in sel_indices if self._is_box_locked(i))
            hidden_cnt = sum(1 for i in sel_indices if not self.canvas.is_box_visible(i))
            labels_used = sorted({self._doc.boxes[i].label for i in sel_indices})
            lbl_preview = "、".join(labels_used[:4]) + ("…" if len(labels_used) > 4 else "")
            status_bits = [f"涉及类别：{lbl_preview}"]
            if locked_cnt:
                status_bits.append(f"含 {locked_cnt} 个已锁定")
            if hidden_cnt:
                status_bits.append(f"含 {hidden_cnt} 个已隐藏")
            self.box_detail_label.setText(
                f"已多选 {len(sel_indices)} 个目标框（{' · '.join(status_bits)}）\n"
                "拖动或按方向键可整组平移，按 1~9 / C 批量改类，Del 批量删除"
            )
            self.change_cls_btn.setText("批量改类")
            self.box_del_inline_btn.setText("批量删除")
            all_hidden = all(i in self._hidden_box_indices for i in sel_indices)
            all_locked = all(self._is_box_locked(i) for i in sel_indices)
            self.toggle_hide_box_btn.blockSignals(True)
            self.toggle_lock_box_btn.blockSignals(True)
            try:
                self.toggle_hide_box_btn.setChecked(all_hidden)
                self.toggle_hide_box_btn.setText("批量恢复显示" if all_hidden else "批量隐藏(V)")
                self.toggle_lock_box_btn.setChecked(all_locked)
                self.toggle_lock_box_btn.setText("批量解锁(K)" if all_locked else "批量锁定(K)")
            finally:
                self.toggle_hide_box_btn.blockSignals(False)
                self.toggle_lock_box_btn.blockSignals(False)
            self.box_detail_panel.setVisible(True)
            return

        single_idx = idx if 0 <= idx < len(self._doc.boxes) else sel_indices[0]
        b = self._doc.boxes[single_idx]
        is_hidden = single_idx in self._hidden_box_indices
        cls_hidden = b.label in self._hidden_classes
        is_low_conf = (
            self.canvas.min_confidence() > 0.0
            and b.score is not None
            and b.score < self.canvas.min_confidence()
        )
        is_locked = self._is_box_locked(single_idx)
        lines = [
            f"类别：{b.label}   尺寸：{int(round(b.width))} × {int(round(b.height))} px",
            f"坐标：({b.x1:.1f}, {b.y1:.1f}) → ({b.x2:.1f}, {b.y2:.1f})",
        ]
        meta_tags: list[str] = []
        if is_locked:
            meta_tags.append("已锁定")
        if is_hidden:
            meta_tags.append("单框已隐藏")
        elif cls_hidden:
            meta_tags.append("所属类别已隐藏")
        elif is_low_conf:
            meta_tags.append("低于置信度阈值")
        if b.score is not None:
            meta_tags.append(f"置信度 {b.score:.3f}")
        if isinstance(b.flags, dict) and b.flags.get("llm_added"):
            meta_tags.append("LLM 补标")
        if isinstance(b.flags, dict) and b.flags.get("sam_tracked"):
            meta_tags.append("SAM 2 追踪")
        if isinstance(b.flags, dict) and b.flags.get("box_refined"):
            meta_tags.append("已收框")
        if meta_tags:
            lines.append("标签：" + " · ".join(meta_tags))
        if b.description:
            lines.append(f"审核说明：{b.description}")
        self.box_detail_label.setText("\n".join(lines))
        self.change_cls_btn.setText("改类别")
        self.box_del_inline_btn.setText("删除")
        self.toggle_hide_box_btn.blockSignals(True)
        self.toggle_lock_box_btn.blockSignals(True)
        try:
            self.toggle_hide_box_btn.setChecked(is_hidden or cls_hidden)
            self.toggle_hide_box_btn.setText("恢复显示" if (is_hidden or cls_hidden) else "隐藏(V)")
            self.toggle_lock_box_btn.setChecked(is_locked)
            self.toggle_lock_box_btn.setText("解锁(K)" if is_locked else "锁定(K)")
        finally:
            self.toggle_hide_box_btn.blockSignals(False)
            self.toggle_lock_box_btn.blockSignals(False)
        self.box_detail_panel.setVisible(True)

    def _focus_selected_box(self) -> None:
        idx = self.canvas.selected_index()
        if idx >= 0:
            self.canvas.focus_box(idx)

    def _on_shape_row_changed(self, row: int) -> None:
        if self._syncing_lists:
            return
        selected_rows = sorted({self.shape_list.row(it) for it in self.shape_list.selectedItems()})
        if len(selected_rows) > 1:
            self.canvas.select_boxes(selected_rows, primary=row, emit_signal=False)
        else:
            self.canvas.select_box(row, emit_signal=False)
            if row >= 0:
                self.canvas.ensure_box_visible(row)
        self._refresh_box_detail(row)
        self._refresh_action_states()

    def _on_shape_selection_changed(self) -> None:
        if self._syncing_lists:
            return
        selected_rows = sorted({self.shape_list.row(it) for it in self.shape_list.selectedItems()})
        cur_row = self.shape_list.currentRow()
        if selected_rows:
            primary = cur_row if cur_row in selected_rows else selected_rows[-1]
            self.canvas.select_boxes(selected_rows, primary=primary, emit_signal=False)
        else:
            self.canvas.select_box(-1, emit_signal=False)
        self._refresh_box_detail(self.canvas.selected_index())
        self._refresh_action_states()

    def _on_shape_eye_clicked(self, row: int) -> None:
        """响应右侧目标框列表每行左侧小眼睛点击，直接切换对应单框的临时显隐状态。"""
        if self._syncing_lists or self._doc is None:
            return
        if not (0 <= row < len(self._doc.boxes)):
            return
        want_visible = not self.canvas.is_box_visible(row)
        self._set_box_visible_from_list(row, want_visible)

    def _on_shape_double_clicked(self, _item: QListWidgetItem) -> None:
        row = self.shape_list.currentRow()
        if row >= 0:
            self.canvas.focus_box(row)
            self._prompt_relabel_selected_box()

    def _on_shape_list_context_menu(self, pos: QPoint) -> None:
        item = self.shape_list.itemAt(pos)
        if item is None or self._doc is None:
            return
        row = self.shape_list.row(item)
        if not (0 <= row < len(self._doc.boxes)):
            return
        if row not in self.canvas.selected_indices():
            self.shape_list.setCurrentRow(row)
        sel_indices = self.canvas.selected_indices() or [row]
        is_multi = len(sel_indices) > 1
        is_hidden = all(not self.canvas.is_box_visible(i) for i in sel_indices)
        is_locked = all(self._is_box_locked(i) for i in sel_indices)
        menu = QMenu(self)
        focus_act = menu.addAction("聚焦居中查看")
        focus_act.setEnabled(not is_multi)
        relabel_act = menu.addAction(
            f"批量修改 {len(sel_indices)} 个框类别... (C)" if is_multi else "修改类别... (C)"
        )
        relabel_act.setEnabled(not is_locked)
        hide_act = menu.addAction(
            ("批量显示选中框" if is_multi else "显示此框")
            if is_hidden
            else ("批量隐藏选中框 (V)" if is_multi else "隐藏此框 (V)")
        )
        solo_box_act = menu.addAction("仅显示此框（单显巡检）")
        solo_box_act.setEnabled(not is_multi)
        seq_show_act = menu.addAction("顺序显示上一个隐藏框 (U)")
        seq_show_act.setEnabled(bool(self._hidden_box_order or self._hidden_classes))
        lock_act = menu.addAction("解锁此框 (K)" if is_locked else "锁定此框 (K)")
        hide_all_act = menu.addAction("隐藏全部框 (Ctrl+H)")
        hide_all_act.setEnabled(
            any(self.canvas.is_box_visible(i) for i in range(len(self._doc.boxes)))
        )
        show_all_act = menu.addAction("显示全部框与类别 (Ctrl+H)")
        show_all_act.setEnabled(bool(self._hidden_box_indices or self._hidden_classes))
        unlock_all_act = menu.addAction("解锁全部框")
        unlock_all_act.setEnabled(bool(self._locked_box_indices))
        menu.addSeparator()
        dup_act = menu.addAction("复制框 (Ctrl+D)")
        copy_act = menu.addAction("复制到剪贴板 (Ctrl+C)")
        sam_act = menu.addAction("SAM 贴边收框")
        sam_busy = (self.sam_worker is not None and self.sam_worker.isRunning()) or (
            self.sam_point_worker is not None and self.sam_point_worker.isRunning()
        )
        sam_act.setEnabled(not sam_busy and not is_locked)
        track_act = menu.addAction("向后连续帧追踪此框...")
        track_act.setEnabled(not sam_busy and bool(self._resolve_following_image_paths()))
        llm_act = menu.addAction("AI 精修此框 (G)")
        llm_busy = self.llm_fix_worker is not None and self.llm_fix_worker.isRunning()
        llm_act.setEnabled(not llm_busy and not is_locked)
        menu.addSeparator()
        del_act = menu.addAction("删除框 (Del)")
        del_act.setEnabled(not is_locked)
        chosen = menu.exec(self.shape_list.mapToGlobal(pos))
        if chosen is focus_act:
            self.canvas.focus_box(row)
        elif chosen is relabel_act:
            self._prompt_relabel_selected_box()
        elif chosen is hide_act:
            if is_multi:
                self._toggle_selected_box_hidden()
            else:
                self._toggle_box_hidden(row)
        elif chosen is solo_box_act:
            self._solo_box_at(row)
        elif chosen is seq_show_act:
            self._sequential_show_box()
        elif chosen is lock_act:
            if is_multi:
                self._toggle_selected_box_locked()
            else:
                self._toggle_box_locked(row)
        elif chosen is hide_all_act:
            self._hide_all_boxes()
        elif chosen is show_all_act:
            self._show_all_boxes_and_classes()
        elif chosen is unlock_all_act:
            self._unlock_all_boxes()
        elif chosen is dup_act:
            self._duplicate_selected_box()
        elif chosen is copy_act:
            self._copy_boxes_to_clipboard()
        elif chosen is sam_act:
            self._on_sam_refine_clicked()
        elif chosen is track_act:
            self._on_open_sam_track_dialog(prefer_selected=True)
        elif chosen is llm_act:
            self._on_llm_fix_box_clicked()
        elif chosen is del_act:
            self._delete_selected_box()

    def _on_canvas_context_menu(self, global_pos: QPoint, hit_idx: int) -> None:
        if self._doc is None:
            return
        menu = QMenu(self)
        if 0 <= hit_idx < len(self._doc.boxes):
            if hit_idx not in self.canvas.selected_indices():
                self.canvas.select_box(hit_idx, emit_signal=True)
            sel_indices = self.canvas.selected_indices() or [hit_idx]
            is_multi = len(sel_indices) > 1
            is_locked = all(self._is_box_locked(i) for i in sel_indices)
            relabel_act = menu.addAction(
                f"批量修改 {len(sel_indices)} 个框类别... (C)" if is_multi else "修改类别... (C)"
            )
            relabel_act.setEnabled(not is_locked)
            focus_act = menu.addAction("聚焦居中查看")
            hide_act = menu.addAction("批量隐藏选中框 (V)" if is_multi else "隐藏此框 (V)")
            solo_box_act = menu.addAction("仅显示此框（单显巡检）")
            solo_box_act.setEnabled(not is_multi)
            lock_act = menu.addAction("解锁此框 (K)" if is_locked else "锁定此框 (K)")
            menu.addSeparator()
            dup_act = menu.addAction("复制框 (Ctrl+D)")
            copy_act = menu.addAction("复制到剪贴板 (Ctrl+C)")
            sam_act = menu.addAction("SAM 贴边收框")
            sam_busy = (self.sam_worker is not None and self.sam_worker.isRunning()) or (
                self.sam_point_worker is not None and self.sam_point_worker.isRunning()
            )
            sam_act.setEnabled(not sam_busy and not is_locked)
            track_act = menu.addAction("向后连续帧追踪此框...")
            track_act.setEnabled(not sam_busy and bool(self._resolve_following_image_paths()))
            llm_act = menu.addAction("AI 精修此框 (G)")
            llm_busy = self.llm_fix_worker is not None and self.llm_fix_worker.isRunning()
            llm_act.setEnabled(not llm_busy and not is_locked)
            menu.addSeparator()
            del_act = menu.addAction("删除框 (Del)")
            del_act.setEnabled(not is_locked)
            chosen = menu.exec(global_pos)
            if chosen is relabel_act:
                self._prompt_relabel_selected_box()
            elif chosen is focus_act:
                self.canvas.focus_box(hit_idx)
            elif chosen is hide_act:
                self._sequential_hide_box()
            elif chosen is solo_box_act:
                self._solo_box_at(hit_idx)
            elif chosen is lock_act:
                if is_multi:
                    self._toggle_selected_box_locked()
                else:
                    self._toggle_box_locked(hit_idx)
            elif chosen is dup_act:
                self._duplicate_selected_box()
            elif chosen is copy_act:
                self._copy_boxes_to_clipboard()
            elif chosen is sam_act:
                self._on_sam_refine_clicked()
            elif chosen is track_act:
                self._on_open_sam_track_dialog(prefer_selected=True)
            elif chosen is llm_act:
                self._on_llm_fix_box_clicked()
            elif chosen is del_act:
                self._delete_selected_box()
            return

        edit_act = menu.addAction("编辑模式 (E)")
        edit_act.setCheckable(True)
        edit_act.setChecked(self.canvas.editing())
        draw_act = menu.addAction("画矩形框 (R)")
        draw_act.setCheckable(True)
        draw_act.setChecked(self.canvas.drawing())
        sam_pt_act = menu.addAction("SAM 点选标注 (Q)")
        sam_pt_act.setCheckable(True)
        sam_pt_act.setChecked(self.canvas.sam_pointing())
        pan_act = menu.addAction("抓手平移 (H)")
        pan_act.setCheckable(True)
        pan_act.setChecked(self.canvas.panning_mode())
        menu.addSeparator()
        paste_act = menu.addAction("粘贴目标框 (Ctrl+V)")
        paste_act.setEnabled(bool(self._clipboard_boxes))
        copy_prev_act = menu.addAction("复用上一张图框 (Shift+V)")
        copy_prev_act.setEnabled(self._resolve_previous_image_path() is not None)
        copy_all_act = menu.addAction("复制整图所有框 (Ctrl+C)")
        copy_all_act.setEnabled(bool(self._doc.boxes))
        menu.addSeparator()
        fit_act = menu.addAction("适应窗口 (0)")
        zoom_100_act = menu.addAction("1:1 原始像素")
        toggle_lbl_act = menu.addAction("显示目标标签 (L)")
        toggle_lbl_act.setCheckable(True)
        toggle_lbl_act.setChecked(self.show_labels_chk.isChecked())
        toggle_crosshair_act = menu.addAction("常显十字准星 (X)")
        toggle_crosshair_act.setCheckable(True)
        toggle_crosshair_act.setChecked(self.crosshair_btn.isChecked())
        toggle_enhance_act = menu.addAction("暗部/对比度视图增强 (B)")
        toggle_enhance_act.setCheckable(True)
        toggle_enhance_act.setChecked(self.view_enhance_btn.isChecked())
        toggle_onion_act = menu.addAction("上一帧框淡色参考 (O)")
        toggle_onion_act.setCheckable(True)
        toggle_onion_act.setChecked(self.onion_skin_btn.isChecked())
        toggle_loupe_act = menu.addAction("光标局部放大镜 (M)")
        toggle_loupe_act.setCheckable(True)
        toggle_loupe_act.setChecked(self.loupe_btn.isChecked())
        mark_issue_act = menu.addAction("标记 / 编辑本图问题备注... (I)")
        select_all_act = menu.addAction("全选可见目标框 (Ctrl+A)")
        select_all_act.setEnabled(bool(self._doc.boxes))
        has_visible_box = any(self.canvas.is_box_visible(i) for i in range(len(self._doc.boxes)))
        seq_hide_vis_act = None
        seq_show_vis_act = None
        hide_all_vis_act = None
        show_all_vis_act = None
        solo_inspect_act = None
        if self._doc.boxes:
            menu.addSeparator()
            if has_visible_box:
                seq_hide_vis_act = menu.addAction("顺序隐藏下一个框")
            if self._hidden_box_order or self._hidden_classes:
                seq_show_vis_act = menu.addAction("顺序显示上一个隐藏框 (U)")
            if has_visible_box:
                hide_all_vis_act = menu.addAction("隐藏全部目标框 (Ctrl+H)")
            if self._hidden_box_indices or self._hidden_classes:
                show_all_vis_act = menu.addAction("显示全部隐藏框与类别 (Ctrl+H)")
            solo_inspect_act = menu.addAction(
                "退出逐框单显巡检 (Esc)"
                if self._solo_inspect_index is not None
                else "进入逐框单显巡检 (])"
            )
        unlock_all_act = None
        if self._locked_box_indices:
            unlock_all_act = menu.addAction("解锁当前图全部框")

        menu.addSeparator()
        discard_cur_act = menu.addAction(f"移入隔离区 {DISCARDED_SUBDIR_NAME}/ (Ctrl+Del)")
        discard_cur_act.setEnabled(
            self._is_discard_allowed() and not self._is_ai_worker_busy()
        )
        undo_discard_act = None
        if self._discard_undo_stack:
            last_cnt = len(self._discard_undo_stack[-1].entries)
            undo_discard_act = menu.addAction(f"撤销上次剔除 ({last_cnt} 张) (Ctrl+Alt+Z)")
            undo_discard_act.setEnabled(not self._is_ai_worker_busy())

        chosen = menu.exec(global_pos)
        if chosen is edit_act:
            self.canvas.set_mode(AnnotationCanvasView.MODE_EDIT)
        elif chosen is draw_act:
            self.canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        elif chosen is sam_pt_act:
            self.canvas.set_mode(AnnotationCanvasView.MODE_SAM_POINT)
        elif chosen is pan_act:
            self.canvas.set_mode(AnnotationCanvasView.MODE_PAN)
        elif chosen is paste_act:
            self._paste_boxes_from_clipboard()
        elif chosen is copy_prev_act:
            self._copy_boxes_from_previous_image()
        elif chosen is copy_all_act:
            self.canvas.select_box(-1, emit_signal=True)
            self._copy_boxes_to_clipboard()
        elif chosen is fit_act:
            self.canvas.fit_to_window()
        elif chosen is zoom_100_act:
            self.canvas.set_zoom(1.0)
        elif chosen is toggle_lbl_act:
            self.show_labels_chk.toggle()
        elif chosen is toggle_crosshair_act:
            self.crosshair_btn.toggle()
        elif chosen is toggle_enhance_act:
            self.view_enhance_btn.toggle()
        elif chosen is toggle_onion_act:
            self.onion_skin_btn.toggle()
        elif chosen is toggle_loupe_act:
            self.loupe_btn.toggle()
        elif chosen is mark_issue_act:
            self._prompt_issue_note()
        elif chosen is select_all_act:
            self._select_all_visible_boxes()
        elif seq_hide_vis_act is not None and chosen is seq_hide_vis_act:
            self._sequential_hide_box()
        elif seq_show_vis_act is not None and chosen is seq_show_vis_act:
            self._sequential_show_box()
        elif hide_all_vis_act is not None and chosen is hide_all_vis_act:
            self._hide_all_boxes()
        elif show_all_vis_act is not None and chosen is show_all_vis_act:
            self._show_all_boxes_and_classes()
        elif solo_inspect_act is not None and chosen is solo_inspect_act:
            self._toggle_solo_inspect()
        elif unlock_all_act is not None and chosen is unlock_all_act:
            self._unlock_all_boxes()
        elif chosen is discard_cur_act:
            self.discard_images([self._doc.image_path])
        elif undo_discard_act is not None and chosen is undo_discard_act:
            self.undo_last_discard()

    def _on_crosshair_toggled(self, checked: bool) -> None:
        self.canvas.set_always_show_crosshair(checked)
        if self.isVisible() and self._doc is not None:
            if checked:
                self.canvas.show_hud_message(
                    "已开启全模式十字准星（编辑拖拽也可精确对齐 · 再按 X 关闭）",
                    color="#0969da",
                    duration_ms=1500,
                )
            else:
                self.canvas.show_hud_message(
                    "已关闭编辑模式常显十字准星（画框/点选模式仍自带准星）",
                    color="#57606a",
                    duration_ms=1300,
                )

    def _on_view_enhance_toggled(self, checked: bool) -> None:
        self.canvas.set_view_enhancement(checked)
        if self.isVisible() and self._doc is not None:
            if checked:
                b, c, g = self.canvas.view_enhancement_params()
                self.canvas.show_hud_message(
                    f"已开启临时视图增强（Gamma {g:.2f} / 对比 {c:.2f} / 亮度 {b:+d} · 不改原图）",
                    color="#bf8700",
                    duration_ms=1700,
                )
            else:
                self.canvas.show_hud_message(
                    "已恢复原始画面显示", color="#57606a", duration_ms=1200
                )

    def _build_view_enhance_menu(self) -> QMenu:
        """构建带实时滑块与快捷预设的临时视图增强弹出菜单（不改动原图像素）。"""
        menu = QMenu(self)
        panel = QWidget(menu)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        title = QLabel("临时视图增强（仅显示，不改原图）")
        title.setStyleSheet("font-weight: 600; color: #24292f; font-size: 12px;")
        lay.addWidget(title)

        cur_b, cur_c, cur_g = self.canvas.view_enhancement_params()

        gamma_val_lbl = QLabel(f"{cur_g:.2f}")
        contrast_val_lbl = QLabel(f"{cur_c:.2f}")
        bright_val_lbl = QLabel(f"{cur_b:+d}")
        for vl in (gamma_val_lbl, contrast_val_lbl, bright_val_lbl):
            vl.setFixedWidth(36)
            vl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            vl.setStyleSheet("color: #57606a; font-size: 11px;")

        gamma_slider = QSlider(Qt.Orientation.Horizontal)
        gamma_slider.setRange(60, 240)
        gamma_slider.setValue(int(round(cur_g * 100)))
        contrast_slider = QSlider(Qt.Orientation.Horizontal)
        contrast_slider.setRange(60, 200)
        contrast_slider.setValue(int(round(cur_c * 100)))
        bright_slider = QSlider(Qt.Orientation.Horizontal)
        bright_slider.setRange(-60, 80)
        bright_slider.setValue(int(cur_b))
        for sl in (gamma_slider, contrast_slider, bright_slider):
            sl.setFixedWidth(150)

        for name, slider, val_lbl in (
            ("暗部提亮", gamma_slider, gamma_val_lbl),
            ("对比度  ", contrast_slider, contrast_val_lbl),
            ("亮度    ", bright_slider, bright_val_lbl),
        ):
            row = QHBoxLayout()
            row.setSpacing(6)
            lbl = QLabel(name)
            lbl.setFixedWidth(52)
            lbl.setStyleSheet("color: #24292f; font-size: 11px;")
            row.addWidget(lbl)
            row.addWidget(slider, 1)
            row.addWidget(val_lbl)
            lay.addLayout(row)

        def _apply_sliders() -> None:
            g = gamma_slider.value() / 100.0
            c = contrast_slider.value() / 100.0
            b = bright_slider.value()
            gamma_val_lbl.setText(f"{g:.2f}")
            contrast_val_lbl.setText(f"{c:.2f}")
            bright_val_lbl.setText(f"{b:+d}")
            if not self.view_enhance_btn.isChecked():
                self.view_enhance_btn.blockSignals(True)
                self.view_enhance_btn.setChecked(True)
                self.view_enhance_btn.blockSignals(False)
            self.canvas.set_view_enhancement(True, brightness=b, contrast=c, gamma=g)

        gamma_slider.valueChanged.connect(lambda _v: _apply_sliders())
        contrast_slider.valueChanged.connect(lambda _v: _apply_sliders())
        bright_slider.valueChanged.connect(lambda _v: _apply_sliders())

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        presets: tuple[tuple[str, int, float, float], ...] = (
            ("暗部提亮", 14, 1.18, 1.55),
            ("高对比", 4, 1.45, 1.15),
            ("强提亮", 24, 1.25, 1.95),
        )
        for p_label, pb, pc, pg in presets:
            p_btn = QPushButton(p_label)
            p_btn.setStyleSheet("padding: 2px 6px; font-size: 11px;")

            def _apply_preset(_checked: bool = False, _b: int = pb, _c: float = pc, _g: float = pg) -> None:
                for sl, val in (
                    (gamma_slider, int(round(_g * 100))),
                    (contrast_slider, int(round(_c * 100))),
                    (bright_slider, int(_b)),
                ):
                    sl.blockSignals(True)
                    sl.setValue(val)
                    sl.blockSignals(False)
                _apply_sliders()

            p_btn.clicked.connect(_apply_preset)
            preset_row.addWidget(p_btn)

        reset_btn = QPushButton("重置")
        reset_btn.setStyleSheet("padding: 2px 6px; font-size: 11px;")

        def _reset_enhance() -> None:
            for sl, val in (
                (gamma_slider, int(round(AnnotationCanvasView.DEFAULT_ENHANCE_GAMMA * 100))),
                (contrast_slider, int(round(AnnotationCanvasView.DEFAULT_ENHANCE_CONTRAST * 100))),
                (bright_slider, AnnotationCanvasView.DEFAULT_ENHANCE_BRIGHTNESS),
            ):
                sl.blockSignals(True)
                sl.setValue(val)
                sl.blockSignals(False)
            gamma_val_lbl.setText(f"{AnnotationCanvasView.DEFAULT_ENHANCE_GAMMA:.2f}")
            contrast_val_lbl.setText(f"{AnnotationCanvasView.DEFAULT_ENHANCE_CONTRAST:.2f}")
            bright_val_lbl.setText(f"{AnnotationCanvasView.DEFAULT_ENHANCE_BRIGHTNESS:+d}")
            self.view_enhance_btn.blockSignals(True)
            self.view_enhance_btn.setChecked(False)
            self.view_enhance_btn.blockSignals(False)
            self.canvas.reset_view_enhancement(disable=True)

        reset_btn.clicked.connect(_reset_enhance)
        preset_row.addWidget(reset_btn)
        lay.addLayout(preset_row)

        act = QWidgetAction(menu)
        act.setDefaultWidget(panel)
        menu.addAction(act)
        return menu

    def _on_view_enhance_menu_clicked(self) -> None:
        menu = self._build_view_enhance_menu()
        menu.exec(self.view_enhance_menu_btn.mapToGlobal(QPoint(0, -menu.sizeHint().height())))

    # ------------------------------------------------------------------
    # 单框顺序显隐、逐框单显巡检 (Solo)、锁定与按类别显隐
    # ------------------------------------------------------------------
    def _is_box_locked(self, idx: int) -> bool:
        return self._doc is not None and 0 <= idx < len(self._doc.boxes) and idx in self._locked_box_indices

    def _reset_box_visibility_state(self) -> None:
        """重置当前图的单框隐藏栈、顺序隐藏游标与逐框单显巡检状态（不影响跨图类别隐藏）。"""
        self._hidden_box_indices.clear()
        self._hidden_box_order.clear()
        self._last_seq_hide_idx = None
        self._solo_inspect_index = None
        self._solo_pre_hidden_order = None

    def _push_hidden_box(self, idx: int) -> bool:
        """将单个框索引压入隐藏栈顶（去重，保证 `_hidden_box_order` 与集合一致）。"""
        if idx in self._hidden_box_indices:
            return False
        self._hidden_box_indices.add(idx)
        self._hidden_box_order.append(idx)
        return True

    def _remove_hidden_box(self, idx: int) -> bool:
        """将单个框索引从隐藏集合与隐藏顺序栈中移除；栈空时同步复位顺序隐藏游标。"""
        if idx not in self._hidden_box_indices:
            return False
        self._hidden_box_indices.discard(idx)
        self._hidden_box_order = [i for i in self._hidden_box_order if i != idx]
        if not self._hidden_box_order:
            self._last_seq_hide_idx = None
        return True

    def _remap_hidden_boxes(self, old_to_new: dict[int, int]) -> None:
        """在删除或清理目标框导致索引重排时，同步重映射隐藏栈、巡检快照与顺序游标。"""
        self._hidden_box_order = [
            old_to_new[i] for i in self._hidden_box_order if i in old_to_new
        ]
        self._hidden_box_indices = set(self._hidden_box_order)
        if self._solo_pre_hidden_order is not None:
            self._solo_pre_hidden_order = [
                old_to_new[i] for i in self._solo_pre_hidden_order if i in old_to_new
            ]
        if self._last_seq_hide_idx is not None:
            if self._last_seq_hide_idx in old_to_new:
                self._last_seq_hide_idx = old_to_new[self._last_seq_hide_idx]
            else:
                prev_kept = [
                    old_to_new[k] for k in old_to_new if k < self._last_seq_hide_idx
                ]
                self._last_seq_hide_idx = max(prev_kept) if prev_kept else None

    def _prune_hidden_boxes(self, box_count: int) -> None:
        """裁剪超出当前框总数的隐藏索引并同步集合与栈（用于撤销/重做后索引校验）。"""
        self._hidden_box_order = [
            i for i in self._hidden_box_order if 0 <= i < box_count
        ]
        self._hidden_box_indices = set(self._hidden_box_order)
        if self._solo_pre_hidden_order is not None:
            self._solo_pre_hidden_order = [
                i for i in self._solo_pre_hidden_order if 0 <= i < box_count
            ]
        if self._last_seq_hide_idx is not None and not (0 <= self._last_seq_hide_idx < box_count):
            self._last_seq_hide_idx = None

    def _push_hidden_class(self, cls_name: str) -> None:
        """记录被隐藏的类别名及其隐藏顺序（末尾为最近隐藏）。"""
        if cls_name not in self._hidden_classes:
            self._hidden_classes.add(cls_name)
        if cls_name in self._hidden_classes_order:
            self._hidden_classes_order.remove(cls_name)
        self._hidden_classes_order.append(cls_name)

    def _remove_hidden_class(self, cls_name: str) -> None:
        """从隐藏类别集合与顺序栈中移除指定类别。"""
        self._hidden_classes.discard(cls_name)
        self._hidden_classes_order = [c for c in self._hidden_classes_order if c != cls_name]

    @staticmethod
    def _set_button_accent(btn: QPushButton, accent: str) -> None:
        """更新按钮的动态 QSS 属性并在属性变化时触发重算样式。"""
        if btn.property("accent") == accent:
            return
        btn.setProperty("accent", accent)
        style = btn.style()
        if style is not None:
            style.unpolish(btn)
            style.polish(btn)

    def _solo_candidate_indices(self) -> list[int]:
        """返回可参与逐框单显巡检的框索引列表（排除按类别隐藏与低于置信度阈值的框）。"""
        if self._doc is None:
            return []
        min_conf = self.canvas.min_confidence()
        candidates: list[int] = []
        for idx, box in enumerate(self._doc.boxes):
            if box.label in self._hidden_classes:
                continue
            if min_conf > 0.0 and box.score is not None and box.score < min_conf:
                continue
            candidates.append(idx)
        return candidates

    def _refresh_box_visibility_controls(self) -> None:
        """刷新目标框卡片内显隐控制条的启停状态、高亮强调与栈顶预览提示。"""
        boxes = self._doc.boxes if self._doc is not None else []
        box_count = len(boxes)
        visible_cnt = sum(1 for i in range(box_count) if self.canvas.is_box_visible(i))
        has_hidden_box = any(0 <= i < box_count for i in self._hidden_box_order)
        has_hidden_cls = bool(self._hidden_classes)
        has_manual_hidden = has_hidden_box or has_hidden_cls
        candidates = self._solo_candidate_indices()
        in_solo = self._solo_inspect_index is not None and 0 <= self._solo_inspect_index < box_count

        self.seq_hide_box_btn.setEnabled(visible_cnt > 0)
        self.seq_show_box_btn.setEnabled(has_manual_hidden)
        self.hide_all_boxes_btn.setEnabled(visible_cnt > 0)
        self.show_all_boxes_btn.setEnabled(has_manual_hidden)
        self._set_button_accent(self.seq_show_box_btn, "blue" if has_manual_hidden else "")
        self._set_button_accent(self.show_all_boxes_btn, "blue" if has_manual_hidden else "")

        # 动态在「显(U)」提示中预览下一个将按倒序恢复的目标框或类别
        next_hint = ""
        for cand in reversed(self._hidden_box_order):
            if 0 <= cand < box_count:
                next_hint = f"；下一个恢复：#{cand + 1}「{boxes[cand].label}」"
                break
        if not next_hint and self._hidden_classes_order:
            next_hint = f"；下一个恢复类别：「{self._hidden_classes_order[-1]}」"
        self.seq_show_box_btn.setToolTip(
            f"按隐藏顺序后进先出逐个显示，每次显示 1 个（快捷键 U{next_hint}）"
        )

        self.solo_inspect_btn.blockSignals(True)
        try:
            self.solo_inspect_btn.setEnabled(bool(candidates) or in_solo)
            self.solo_inspect_btn.setChecked(in_solo)
        finally:
            self.solo_inspect_btn.blockSignals(False)
        self.solo_prev_btn.setEnabled(bool(candidates))
        self.solo_next_btn.setEnabled(bool(candidates))

    def _warn_locked_box(self, idx: int) -> None:
        label = (
            self._doc.boxes[idx].label
            if self._doc is not None and 0 <= idx < len(self._doc.boxes)
            else ""
        )
        msg = f"目标框 #{idx + 1}「{label}」已锁定，请先按 K 或点击解锁后再修改"
        self.save_state_label.setText(msg)
        self.canvas.show_hud_message(msg, color="#bf8700", duration_ms=1600)

    def _toggle_class_hidden(self, cls_name: str) -> None:
        """切换指定类别在画布上的临时可见性（跨图保持，绝不改动标注文件）。"""
        if cls_name in self._hidden_classes:
            self._remove_hidden_class(cls_name)
            msg = f"已恢复显示类别「{cls_name}」"
        else:
            self._push_hidden_class(cls_name)
            if (
                self._solo_inspect_index is not None
                and self._doc is not None
                and 0 <= self._solo_inspect_index < len(self._doc.boxes)
                and self._doc.boxes[self._solo_inspect_index].label == cls_name
            ):
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
            msg = f"已临时隐藏类别「{cls_name}」（不影响保存与训练）"
        self.canvas.set_hidden_classes(self._hidden_classes)
        self._refresh_class_counts()
        self._refresh_shape_list(selected_idx=self.canvas.selected_index())
        self.save_state_label.setText(msg)
        if self.isVisible() and self._doc is not None:
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1500)

    def _solo_class(self, cls_name: str) -> None:
        """仅显示指定类别，临时隐藏类别清单中的其它所有类别（类别 Solo 检查模式）。"""
        others = [c for c in self._classes if c != cls_name]
        self._hidden_classes = set(others)
        # 按列表逆序入栈，使列表最靠前的隐藏类别在倒序恢复时先恢复
        self._hidden_classes_order = list(reversed(others))
        self.canvas.set_hidden_classes(self._hidden_classes)
        self._refresh_class_counts()
        self._refresh_shape_list(selected_idx=self.canvas.selected_index())
        msg = f"仅显示类别「{cls_name}」（隐藏其余 {len(others)} 类，按 U 逐个恢复或点「全显」）"
        self.save_state_label.setText(msg)
        if self.isVisible() and self._doc is not None:
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1800)

    def _show_all_classes(self) -> None:
        """恢复显示所有被隐藏的类别。"""
        if not self._hidden_classes:
            return
        self._hidden_classes.clear()
        self._hidden_classes_order.clear()
        self.canvas.set_hidden_classes(set())
        self._refresh_class_counts()
        self._refresh_shape_list(selected_idx=self.canvas.selected_index())
        msg = "已恢复显示全部类别"
        self.save_state_label.setText(msg)
        if self.isVisible() and self._doc is not None:
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1300)

    def _set_box_visible_from_list(self, idx: int, visible: bool) -> None:
        """由目标框列表小眼睛图标直接设置单个框的临时可见性，同步维护隐藏顺序栈与巡检状态。"""
        if self._doc is None or not (0 <= idx < len(self._doc.boxes)):
            return
        box = self._doc.boxes[idx]
        if visible:
            self._remove_hidden_box(idx)
            if box.label in self._hidden_classes:
                self._remove_hidden_class(box.label)
            self.canvas.set_hidden_classes(self._hidden_classes)
            self.canvas.set_hidden_box_indices(self._hidden_box_indices)
            if not self.canvas.is_box_visible(idx):
                msg = f"目标框 #{idx + 1}「{box.label}」低于当前置信度阈值，请先调低或重置置信度滑块"
                self._refresh_shape_list(
                    selected_idx=self.canvas.selected_index(),
                    selected_indices=self.canvas.selected_indices(),
                )
                self.save_state_label.setText(msg)
                if self.isVisible():
                    self.canvas.show_hud_message(msg, color="#bf8700", duration_ms=1700)
                return
            if self._solo_inspect_index is not None and idx != self._solo_inspect_index:
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
            msg = f"已显示目标框 #{idx + 1}「{box.label}」"
        else:
            if self._solo_inspect_index is not None:
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
            self._push_hidden_box(idx)
            self._last_seq_hide_idx = idx
            self.canvas.set_hidden_box_indices(self._hidden_box_indices)
            cur_sel = self.canvas.selected_indices()
            if idx in cur_sel:
                remaining_sel = [i for i in cur_sel if i != idx]
                if remaining_sel:
                    primary = (
                        self.canvas.selected_index()
                        if self.canvas.selected_index() in remaining_sel
                        else remaining_sel[-1]
                    )
                    self.canvas.select_boxes(remaining_sel, primary=primary, emit_signal=False)
                else:
                    self.canvas.select_box(-1, emit_signal=False)
            msg = f"已隐藏目标框 #{idx + 1}「{box.label}」（按 U 倒序恢复，或再点小眼睛）"
        self._refresh_class_counts()
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )
        self._refresh_action_states()
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1400)

    def _hide_box_indices(self, targets: list[int], *, hud_msg: str | None = None) -> None:
        """隐藏指定的可见目标框列表并压入隐藏栈，同时从选态剔除以防误删与穿透下层悬停。"""
        if self._doc is None or not targets:
            return
        valid = sorted({i for i in targets if 0 <= i < len(self._doc.boxes) and self.canvas.is_box_visible(i)})
        if not valid:
            return
        if self._solo_inspect_index is not None:
            self._solo_inspect_index = None
            self._solo_pre_hidden_order = None
        if len(valid) == 1:
            idx = valid[0]
            self._push_hidden_box(idx)
            self._last_seq_hide_idx = idx
            box = self._doc.boxes[idx]
            msg = hud_msg or f"已隐藏目标框 #{idx + 1}「{box.label}」（按 U 倒序恢复或点小眼睛）"
            scroll_target = idx
        else:
            # 批量隐藏时按编号降序压栈，使最小编号位于栈顶便于倒序顺次恢复
            for idx in reversed(valid):
                self._push_hidden_box(idx)
            self._last_seq_hide_idx = valid[-1]
            msg = hud_msg or f"已隐藏选中的 {len(valid)} 个目标框（按 U 逐个恢复）"
            scroll_target = valid[0]
        cur_sel = self.canvas.selected_indices()
        hidden_set = set(valid)
        remaining_sel = [i for i in cur_sel if i not in hidden_set]
        if remaining_sel:
            primary = (
                self.canvas.selected_index()
                if self.canvas.selected_index() in remaining_sel
                else remaining_sel[-1]
            )
            self.canvas.select_boxes(remaining_sel, primary=primary, emit_signal=False)
        elif cur_sel:
            self.canvas.select_box(-1, emit_signal=False)
        self.canvas.set_hidden_box_indices(self._hidden_box_indices)
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
            scroll_to_idx=scroll_target,
        )
        self._refresh_action_states()
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1400)

    def _restore_box_indices(
        self,
        targets: list[int],
        *,
        select_restored: bool = False,
        hud_msg: str | None = None,
    ) -> bool:
        """恢复显示指定的隐藏目标框列表（默认不改动当前选中态），返回是否实际恢复了可见性。"""
        if self._doc is None or not targets:
            return False
        box_count = len(self._doc.boxes)
        valid = [i for i in targets if 0 <= i < box_count]
        if not valid:
            return False
        restored_classes: list[str] = []
        for idx in valid:
            self._remove_hidden_box(idx)
            lbl = self._doc.boxes[idx].label
            if lbl in self._hidden_classes:
                self._remove_hidden_class(lbl)
                restored_classes.append(lbl)
        self.canvas.set_hidden_classes(self._hidden_classes)
        self.canvas.set_hidden_box_indices(self._hidden_box_indices)
        now_visible = [i for i in valid if self.canvas.is_box_visible(i)]
        if not now_visible:
            first_box = self._doc.boxes[valid[0]]
            msg = f"目标框 #{valid[0] + 1}「{first_box.label}」低于当前置信度阈值，请先调低或重置置信度滑块"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#bf8700", duration_ms=1600)
            return False
        visible_all = [i for i in range(box_count) if self.canvas.is_box_visible(i)]
        if self._solo_inspect_index is not None and len(visible_all) != 1:
            self._solo_inspect_index = None
            self._solo_pre_hidden_order = None
        if select_restored:
            if len(now_visible) == 1:
                self.canvas.select_box(now_visible[0], emit_signal=False)
                self.canvas.ensure_box_visible(now_visible[0])
            else:
                self.canvas.select_boxes(now_visible, primary=now_visible[-1], emit_signal=False)
                self.canvas.ensure_box_visible(now_visible[-1])
        if hud_msg:
            msg = hud_msg
        elif len(now_visible) == 1:
            idx = now_visible[0]
            box = self._doc.boxes[idx]
            extra_cls = f"（并恢复类别「{box.label}」）" if box.label in restored_classes else ""
            msg = f"已恢复显示目标框 #{idx + 1}「{box.label}」{extra_cls}"
        else:
            msg = f"已恢复显示 {len(now_visible)} 个目标框"
        self._refresh_class_counts()
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
            scroll_to_idx=now_visible[-1],
        )
        self._refresh_action_states()
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1400)
        return True

    def _hide_targeted_box_by_shortcut(self) -> None:
        """快捷键 V：仅隐藏鼠标指向的或当前选中的可见目标框，绝不波及未指向且未选中的框。"""
        if self._doc is None or not self._doc.boxes:
            return
        cur_sel = self.canvas.selected_indices()
        sel_visible = [i for i in cur_sel if self.canvas.is_box_visible(i)]

        # 1) 优先隐藏画布上鼠标正指向的可见框（若它属于当前多选组则整组隐藏）
        canvas_hover = self.canvas.hovered_visible_box_index()
        if canvas_hover >= 0:
            targets = sel_visible if (len(sel_visible) > 1 and canvas_hover in sel_visible) else [canvas_hover]
            self._hide_box_indices(targets)
            return

        # 2) 其次隐藏右侧目标框列表中鼠标正指向的可见行
        list_hover = self.shape_list.hovered_row()
        if 0 <= list_hover < len(self._doc.boxes) and self.canvas.is_box_visible(list_hover):
            targets = sel_visible if (len(sel_visible) > 1 and list_hover in sel_visible) else [list_hover]
            self._hide_box_indices(targets)
            return

        # 3) 再次隐藏当前已选中的可见框
        if sel_visible:
            self._hide_box_indices(sel_visible)
            return

        # 4) 既未指向可见框也未选中可见框时直接提示，不擅自隐藏其它框
        msg = "请将鼠标指向或选中要隐藏的目标框（全隐按 Ctrl+H）"
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#57606a", duration_ms=1400)

    def _sequential_hide_box(self) -> None:
        """工具栏「隐(V)」按钮：优先隐藏当前选中可见框；未选中时按顺序隐藏下一个可见框。"""
        if self._doc is None or not self._doc.boxes:
            return
        cur_sel = self.canvas.selected_indices()
        sel_visible = [i for i in cur_sel if self.canvas.is_box_visible(i)]
        if sel_visible:
            self._hide_box_indices(sel_visible)
            return

        visible = [i for i in range(len(self._doc.boxes)) if self.canvas.is_box_visible(i)]
        if not visible:
            msg = "当前图目标框已全部隐藏（按 U 倒序恢复，Ctrl+H 全部显示）"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#57606a", duration_ms=1400)
            return
        if self._last_seq_hide_idx is not None:
            target = next((i for i in visible if i > self._last_seq_hide_idx), visible[0])
        else:
            target = visible[0]
        rem_vis = len(visible) - 1
        box = self._doc.boxes[target]
        rem_text = f"剩余 {rem_vis} 个可见" if rem_vis > 0 else "已全部隐藏"
        self._hide_box_indices(
            [target],
            hud_msg=f"已顺序隐藏 #{target + 1}「{box.label}」（{rem_text} · 按 U 倒序恢复）",
        )

    def _sequential_show_box(self) -> None:
        """顺序显示目标框（快捷键 U / 「显(U)」按钮）：无需鼠标指向，直接按隐藏顺序后进先出逐个显示且不自动选中。"""
        if self._doc is None:
            return
        box_count = len(self._doc.boxes)
        target_idx: int | None = None
        while self._hidden_box_order:
            cand = self._hidden_box_order.pop()
            self._hidden_box_indices.discard(cand)
            if 0 <= cand < box_count:
                target_idx = cand
                break
        if not self._hidden_box_order:
            self._last_seq_hide_idx = None

        if target_idx is not None:
            box = self._doc.boxes[target_idx]
            rem_hidden = len(self._hidden_box_order)
            rem_note = f"还剩 {rem_hidden} 个单框隐藏" if rem_hidden > 0 else "单框隐藏已全部恢复"
            extra_cls = f"（并恢复类别「{box.label}」）" if box.label in self._hidden_classes else ""
            self._restore_box_indices(
                [target_idx],
                select_restored=False,
                hud_msg=f"已顺序显示 #{target_idx + 1}「{box.label}」{extra_cls}（{rem_note}）",
            )
            return

        # 单框隐藏栈为空时，继续按最近隐藏倒序逐个恢复被隐藏的类别
        if self._hidden_classes:
            present_labels = {b.label for b in self._doc.boxes}
            chosen_cls: str | None = None
            for cls_name in reversed(self._hidden_classes_order):
                if cls_name in self._hidden_classes and cls_name in present_labels:
                    chosen_cls = cls_name
                    break
            if chosen_cls is None:
                while self._hidden_classes_order:
                    cand_cls = self._hidden_classes_order.pop()
                    if cand_cls in self._hidden_classes:
                        chosen_cls = cand_cls
                        break
            if chosen_cls is None:
                chosen_cls = sorted(self._hidden_classes)[0]
            self._remove_hidden_class(chosen_cls)
            self.canvas.set_hidden_classes(self._hidden_classes)
            if self._solo_inspect_index is not None:
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
            rem_cls = len(self._hidden_classes)
            rem_note = f"还剩 {rem_cls} 个类别隐藏" if rem_cls > 0 else "已恢复全部隐藏类别"
            msg = f"已顺序恢复显示类别「{chosen_cls}」（{rem_note}）"
            self._refresh_class_counts()
            self._refresh_shape_list(
                selected_idx=self.canvas.selected_index(),
                selected_indices=self.canvas.selected_indices(),
            )
            self._refresh_action_states()
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1400)
            return

        min_conf = self.canvas.min_confidence()
        low_conf_cnt = (
            sum(
                1
                for b in self._doc.boxes
                if b.score is not None and b.score < min_conf
            )
            if min_conf > 0.0
            else 0
        )
        msg = (
            f"当前已无手动隐藏框（另有 {low_conf_cnt} 个低分框被置信度滑块过滤）"
            if low_conf_cnt > 0
            else "当前图目标框已全部显示"
        )
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#57606a", duration_ms=1300)

    def _hide_all_boxes(self) -> None:
        """一键隐藏当前图全部可见目标框（按编号降序入栈，便于按 U 从 #1 起顺序逐个恢复）。"""
        if self._doc is None or not self._doc.boxes:
            return
        visible = [i for i in range(len(self._doc.boxes)) if self.canvas.is_box_visible(i)]
        if not visible:
            msg = "当前图目标框已全部隐藏（按 U 顺序显示，Ctrl+H 全部显示）"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#57606a", duration_ms=1300)
            return
        self._solo_inspect_index = None
        self._solo_pre_hidden_order = None
        # 按编号降序压入隐藏栈，让最小编号位于栈顶：紧接着按 U 时按 #1 -> #2 -> ... 顺次显示
        for idx in reversed(visible):
            self._push_hidden_box(idx)
        self._last_seq_hide_idx = visible[-1]
        self.canvas.select_box(-1, emit_signal=False)
        self.canvas.set_hidden_box_indices(self._hidden_box_indices)
        self._refresh_shape_list(selected_idx=-1)
        self._refresh_action_states()
        msg = f"已隐藏全部 {len(visible)} 个目标框（按 U 顺序显示，Ctrl+H / 全显 一键恢复）"
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1500)

    def _toggle_hide_show_all_boxes(self) -> None:
        """一键切换全部隐藏 / 全部显示（快捷键 Ctrl+H；单显巡检中直接退出并全部显示）。"""
        if self._doc is None or not self._doc.boxes:
            if self._hidden_classes:
                self._show_all_boxes_and_classes()
            return
        if self._solo_inspect_index is not None:
            self._show_all_boxes_and_classes()
            return
        has_visible = any(self.canvas.is_box_visible(i) for i in range(len(self._doc.boxes)))
        if has_visible:
            self._hide_all_boxes()
        else:
            self._show_all_boxes_and_classes()

    def _apply_solo_target_state(self, target_idx: int) -> None:
        """仅保留 `target_idx` 可见并把当前图其余框按编号降序写入隐藏栈，不触发 UI 重绘。"""
        if self._doc is None:
            return
        others = [i for i in range(len(self._doc.boxes)) if i != target_idx]
        self._hidden_box_order = list(reversed(others))
        self._hidden_box_indices = set(others)
        self._solo_inspect_index = target_idx

    def _solo_box_at(self, target_idx: int, *, save_pre_state: bool = True) -> None:
        """进入或切换到逐框单显（Solo 巡检），仅显示并聚焦 `target_idx` 这一个目标框。"""
        if self._doc is None or not (0 <= target_idx < len(self._doc.boxes)):
            return
        box = self._doc.boxes[target_idx]
        if box.label in self._hidden_classes:
            self._remove_hidden_class(box.label)
        if self._solo_inspect_index is None and save_pre_state:
            self._solo_pre_hidden_order = list(self._hidden_box_order)
        self._apply_solo_target_state(target_idx)
        self.canvas.set_hidden_classes(self._hidden_classes)
        self.canvas.set_hidden_box_indices(self._hidden_box_indices)
        self.canvas.select_box(target_idx, emit_signal=False)
        self.canvas.ensure_box_visible(target_idx)
        self._refresh_class_counts()
        self._refresh_shape_list(
            selected_idx=target_idx,
            selected_indices=[target_idx],
            scroll_to_idx=target_idx,
        )
        self._refresh_action_states()
        candidates = self._solo_candidate_indices()
        pos = candidates.index(target_idx) + 1 if target_idx in candidates else 1
        total = max(1, len(candidates))
        msg = f"单显巡检 {pos}/{total}：#{target_idx + 1}「{box.label}」（按 [ / ] 切换，Esc 退出）"
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#bf8700", duration_ms=1500)

    def _toggle_solo_inspect(self) -> None:
        """开关逐框单显（Solo 巡检）模式：开启时独显当前选中框或首框，关闭时恢复进入前显隐态。"""
        if self._solo_inspect_index is not None:
            self._exit_solo_inspect(restore_previous=True)
            return
        candidates = self._solo_candidate_indices()
        if not candidates:
            self._refresh_box_visibility_controls()
            msg = "当前图没有可单显巡检的目标框"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#57606a", duration_ms=1300)
            return
        cur = self.canvas.selected_index()
        start_idx = cur if cur in candidates else candidates[0]
        self._solo_box_at(start_idx, save_pre_state=True)

    def _step_solo_inspect(self, delta: int) -> None:
        """在逐框单显巡检模式下切换到下一个（`delta>0`）或上一个（`delta<0`）框；未开启时自动进入。"""
        candidates = self._solo_candidate_indices()
        if not candidates:
            msg = "当前图没有可单显巡检的目标框"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#57606a", duration_ms=1300)
            return
        if self._solo_inspect_index is None:
            cur = self.canvas.selected_index()
            if cur in candidates:
                visible_now = [
                    i for i in range(len(self._doc.boxes)) if self.canvas.is_box_visible(i)
                ] if self._doc is not None else []
                if visible_now == [cur] and len(candidates) > 1:
                    pos = candidates.index(cur)
                    target = candidates[(pos + delta) % len(candidates)]
                else:
                    target = cur
            else:
                target = candidates[0] if delta >= 0 else candidates[-1]
            self._solo_box_at(target, save_pre_state=True)
            return

        if self._solo_inspect_index in candidates:
            pos = candidates.index(self._solo_inspect_index)
            target = candidates[(pos + delta) % len(candidates)]
        else:
            target = candidates[0] if delta >= 0 else candidates[-1]
        self._solo_box_at(target, save_pre_state=False)

    def _exit_solo_inspect(self, *, restore_previous: bool) -> None:
        """退出逐框单显巡检模式；`restore_previous=True` 时恢复进入巡检前的单框隐藏状态。"""
        if self._solo_inspect_index is None:
            self._refresh_box_visibility_controls()
            return
        pre_order = self._solo_pre_hidden_order
        self._solo_inspect_index = None
        self._solo_pre_hidden_order = None
        if restore_previous and self._doc is not None:
            box_count = len(self._doc.boxes)
            restored = [i for i in (pre_order or []) if 0 <= i < box_count]
            self._hidden_box_order = restored
            self._hidden_box_indices = set(restored)
            self.canvas.set_hidden_box_indices(self._hidden_box_indices)
            self._refresh_shape_list(
                selected_idx=self.canvas.selected_index(),
                selected_indices=self.canvas.selected_indices(),
            )
            self._refresh_action_states()
            msg = "已退出逐框单显巡检"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1300)
        else:
            self._refresh_box_visibility_controls()

    def _toggle_box_hidden(self, idx: int) -> None:
        """切换当前图单个目标框的临时可见性（供详情卡片与右键菜单定点开关；同步维护隐藏顺序栈）。"""
        if self._doc is None or not (0 <= idx < len(self._doc.boxes)):
            return
        box = self._doc.boxes[idx]
        if idx in self._hidden_box_indices:
            self._remove_hidden_box(idx)
            self._remove_hidden_class(box.label)
            if self._solo_inspect_index is not None and idx != self._solo_inspect_index:
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
            msg = f"已恢复显示目标框 #{idx + 1}「{box.label}」"
        elif box.label in self._hidden_classes:
            self._remove_hidden_class(box.label)
            if self._solo_inspect_index is not None:
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
            msg = f"已恢复显示所属类别「{box.label}」"
        else:
            if self._solo_inspect_index is not None:
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
            self._push_hidden_box(idx)
            self._last_seq_hide_idx = idx
            msg = f"已临时隐藏目标框 #{idx + 1}「{box.label}」（按 U 倒序恢复，或点「全显」）"
        self.canvas.set_hidden_classes(self._hidden_classes)
        self.canvas.set_hidden_box_indices(self._hidden_box_indices)
        self._refresh_class_counts()
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )
        self._refresh_action_states()
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1400)

    def _toggle_selected_box_hidden(self) -> None:
        """切换当前选中框（单选或多选）的临时显隐状态，同步维护隐藏顺序栈。"""
        sel_indices = self.canvas.selected_indices()
        if not sel_indices or self._doc is None:
            return
        if len(sel_indices) == 1:
            self._toggle_box_hidden(sel_indices[0])
            return
        all_hidden = all(i in self._hidden_box_indices for i in sel_indices)
        if self._solo_inspect_index is not None:
            self._solo_inspect_index = None
            self._solo_pre_hidden_order = None
        if all_hidden:
            for i in sel_indices:
                self._remove_hidden_box(i)
            msg = f"已恢复显示选中的 {len(sel_indices)} 个目标框"
        else:
            for i in reversed(sel_indices):
                self._push_hidden_box(i)
            self._last_seq_hide_idx = sel_indices[-1]
            msg = f"已批量隐藏选中的 {len(sel_indices)} 个目标框（按 U 逐个恢复）"
        self.canvas.set_hidden_box_indices(self._hidden_box_indices)
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(), selected_indices=sel_indices
        )
        self._refresh_action_states()
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1400)

    def _toggle_box_locked(self, idx: int) -> None:
        """切换当前图单个目标框的锁定状态（锁定后禁止拖拽、缩放、改类、删除与 AI/SAM 覆盖）。"""
        if self._doc is None or not (0 <= idx < len(self._doc.boxes)):
            return
        box = self._doc.boxes[idx]
        if idx in self._locked_box_indices:
            self._locked_box_indices.discard(idx)
            msg = f"已解锁目标框 #{idx + 1}「{box.label}」"
            color = "#0969da"
        else:
            self._locked_box_indices.add(idx)
            msg = f"已锁定目标框 #{idx + 1}「{box.label}」（防误拖/防误删 · 再按 K 解锁）"
            color = "#bf8700"
        self.canvas.set_locked_box_indices(self._locked_box_indices)
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )
        self._refresh_action_states()
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color=color, duration_ms=1500)

    def _toggle_selected_box_locked(self) -> None:
        sel_indices = self.canvas.selected_indices()
        if not sel_indices or self._doc is None:
            return
        if len(sel_indices) == 1:
            self._toggle_box_locked(sel_indices[0])
            return
        all_locked = all(self._is_box_locked(i) for i in sel_indices)
        if all_locked:
            for i in sel_indices:
                self._locked_box_indices.discard(i)
            msg = f"已批量解锁选中的 {len(sel_indices)} 个目标框"
            color = "#0969da"
        else:
            for i in sel_indices:
                self._locked_box_indices.add(i)
            msg = f"已批量锁定选中的 {len(sel_indices)} 个目标框"
            color = "#bf8700"
        self.canvas.set_locked_box_indices(self._locked_box_indices)
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(), selected_indices=sel_indices
        )
        self._refresh_action_states()
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color=color, duration_ms=1500)

    def _show_all_boxes_and_classes(self) -> None:
        """一键恢复显示当前图所有被隐藏的单框与类别，并退出逐框单显巡检。"""
        if (
            not self._hidden_box_indices
            and not self._hidden_classes
            and self._solo_inspect_index is None
        ):
            return
        self._reset_box_visibility_state()
        self._hidden_classes.clear()
        self._hidden_classes_order.clear()
        self.canvas.set_hidden_box_indices(set())
        self.canvas.set_hidden_classes(set())
        self._refresh_class_counts()
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )
        self._refresh_action_states()
        msg = "已恢复显示全部目标框与类别"
        self.save_state_label.setText(msg)
        if self.isVisible() and self._doc is not None:
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1300)

    def _unlock_all_boxes(self) -> None:
        """一键解锁当前图所有已锁定的目标框。"""
        if not self._locked_box_indices:
            return
        self._locked_box_indices.clear()
        self.canvas.set_locked_box_indices(set())
        self._refresh_shape_list(selected_idx=self.canvas.selected_index())
        self._refresh_action_states()
        msg = "已解锁当前图全部目标框"
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1300)

    def _on_prompt_label_after_draw_toggled(self, checked: bool) -> None:
        self.settings_store.update(workbench_prompt_label_after_draw=bool(checked), mark_dirty=True)
        if self.isVisible() and self._doc is not None:
            msg = (
                "已开启「画完自动搜类」：每次落框后弹出可搜索类别选择器"
                if checked
                else "已关闭「画完自动搜类」：落框直接使用当前激活类别"
            )
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1500)

    def _open_quick_class_picker(self) -> None:
        """按 C 或点「搜类(C)」唤出可搜索类别选择器：有未锁定选中框（含多选）时改类，否则切换绘制类别。"""
        sel_indices = self.canvas.selected_indices()
        relabeling = self._doc is not None and bool(sel_indices) and self.canvas.editing()
        unlocked = [i for i in sel_indices if not self._is_box_locked(i)] if relabeling else []
        if relabeling and not unlocked:
            self._warn_locked_box(sel_indices[0])
            return
        cur_label = (
            self._doc.boxes[unlocked[0]].label
            if (relabeling and self._doc is not None and unlocked)
            else self._active_label
        )
        if relabeling:
            title = (
                f"搜索并批量修改 {len(unlocked)} 个选中框类别"
                if len(sel_indices) > 1
                else "搜索并修改选中框类别"
            )
        else:
            title = "搜索并切换当前绘制类别"
        dlg = ClassPickerDialog(
            self._classes,
            current_label=cur_label,
            counts=self._current_class_counts(),
            title=title,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        chosen = dlg.selected_label()
        self._set_active_class(chosen)
        if relabeling:
            self._relabel_boxes(sel_indices, chosen)
        else:
            msg = f"当前绘制类别已切换为「{chosen}」"
            self.save_state_label.setText(msg)
            if self.isVisible() and self._doc is not None:
                self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1300)
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def _select_all_visible_boxes(self) -> None:
        """全选当前图中所有可见目标框（快捷键 Ctrl+A）。"""
        if self._doc is None or not self._doc.boxes:
            return
        visible = [i for i in range(len(self._doc.boxes)) if self.canvas.is_box_visible(i)]
        if not visible:
            return
        self.canvas.select_boxes(visible, primary=visible[-1], emit_signal=True)
        msg = f"已选中全部 {len(visible)} 个可见目标框"
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1200)

    def _load_mapped_previous_frame_boxes(self) -> list[RectAnnotation]:
        """读取上一张图片的标注框并按当前图分辨率等比缩放与裁剪，用于洋葱皮参考。"""
        if self._doc is None:
            return []
        prev_path = self._resolve_previous_image_path()
        if prev_path is None:
            return []
        prev_doc = load_image_annotation(prev_path)
        if not prev_doc.boxes:
            return []
        cur_w = self._doc.image_width
        cur_h = self._doc.image_height
        prev_w = prev_doc.image_width
        prev_h = prev_doc.image_height
        scale_x = (
            float(cur_w) / float(prev_w)
            if (cur_w > 0 and prev_w > 0 and cur_w != prev_w)
            else 1.0
        )
        scale_y = (
            float(cur_h) / float(prev_h)
            if (cur_h > 0 and prev_h > 0 and cur_h != prev_h)
            else 1.0
        )
        mapped: list[RectAnnotation] = []
        for src in prev_doc.boxes:
            cand = RectAnnotation(
                label=src.label,
                x1=src.x1 * scale_x,
                y1=src.y1 * scale_y,
                x2=src.x2 * scale_x,
                y2=src.y2 * scale_y,
            )
            if cur_w > 0 and cur_h > 0:
                cand = cand.clamped(cur_w, cur_h)
            if (
                cand.width >= AnnotationCanvasView.MIN_BOX_SIZE_PX
                and cand.height >= AnnotationCanvasView.MIN_BOX_SIZE_PX
            ):
                mapped.append(cand)
        return mapped

    def _refresh_onion_skin_overlay(self) -> None:
        """同步上一帧洋葱皮参考框到画布；关闭时清空参考层。"""
        if not self.onion_skin_btn.isChecked() or self._doc is None:
            self.canvas.set_onion_skin_visible(False)
            self.canvas.set_onion_skin_boxes([])
            return
        mapped = self._load_mapped_previous_frame_boxes()
        self.canvas.set_onion_skin_boxes(mapped)
        self.canvas.set_onion_skin_visible(True)

    def _on_onion_skin_toggled(self, checked: bool) -> None:
        self._refresh_onion_skin_overlay()
        if not (self.isVisible() and self._doc is not None):
            return
        if checked:
            cnt = len(self.canvas._onion_skin_boxes)
            msg = (
                f"已开启上一帧洋葱皮参考（叠显 {cnt} 个上帧框 · 再按 O 关闭）"
                if cnt > 0
                else "已开启上一帧洋葱皮参考（上一张暂无标注框）"
            )
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1500)
        else:
            self.canvas.show_hud_message("已关闭上一帧洋葱皮参考", color="#57606a", duration_ms=1200)

    def _on_loupe_toggled(self, checked: bool) -> None:
        self.canvas.set_loupe_enabled(checked)
        if self.isVisible() and self._doc is not None:
            msg = (
                "已开启光标局部放大镜（3.5× 像素级贴边瞄准 · 再按 M 关闭）"
                if checked
                else "已关闭光标局部放大镜"
            )
            self.canvas.show_hud_message(
                msg, color="#0969da" if checked else "#57606a", duration_ms=1400
            )

    def set_current_image_issue(self, flagged: bool, note: str = "") -> bool:
        """设置或清除当前图片的「待确认问题」标记与备注（支持 Ctrl+Z 撤回，自动保存时即时写盘）。"""
        if self._doc is None:
            return False
        clean_note = note.strip() if flagged else ""
        is_flagged = bool(flagged) or bool(clean_note)
        self._push_undo_snapshot()
        self._doc.flags["issue_flag"] = is_flagged
        self._doc.flags["issue_note"] = clean_note
        if is_flagged:
            self._doc.flags["verified"] = False
        self._apply_boxes_change(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )
        if self.auto_save_chk.isChecked():
            self.save_current_annotation(force=True)
        msg = (
            f"已标记待确认问题：{clean_note}" if clean_note else "已标记当前图为「待确认问题」"
        ) if is_flagged else "已清除当前图问题标记"
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(
                msg, color="#bf8700" if is_flagged else "#1a7f37", duration_ms=1500
            )
        return True

    def _prompt_issue_note(self) -> None:
        if self._doc is None:
            return
        dlg = _IssueNoteDialog(
            self._doc.image_path.name,
            flagged=self._doc.has_issue,
            note=self._doc.issue_note,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        flagged, note = dlg.result_issue()
        self.set_current_image_issue(flagged, note)

    def open_next_issue_image(self) -> bool:
        """按顺序循环跳转到下一张带「待确认问题」或 AI 复核提醒的图片（快捷键 Shift+I）。"""
        if not self._all_images:
            return False

        def _is_issue_img(p: Path) -> bool:
            s = self._status_map.get(p) or inspect_image_status(p)
            return bool(s.has_issue or s.has_missing_hint)

        pool = self._filtered_images if self._filtered_images else self._all_images
        cur = self._doc.image_path if self._doc is not None else None
        start_idx = pool.index(cur) if (cur is not None and cur in pool) else -1
        candidates = pool[start_idx + 1 :] + pool[: max(0, start_idx)]
        target = next((p for p in candidates if _is_issue_img(p)), None)

        # 当前筛选列表内找不到时，退回全目录搜索并重置筛选定位
        if target is None:
            all_start = self._all_images.index(cur) if (cur is not None and cur in self._all_images) else -1
            all_cands = self._all_images[all_start + 1 :] + self._all_images[: max(0, all_start)]
            target = next((p for p in all_cands if _is_issue_img(p)), None)
            if target is not None:
                self._syncing_lists = True
                try:
                    self.file_search.clear()
                    self.status_filter_combo.setCurrentIndex(0)
                finally:
                    self._syncing_lists = False
                self._apply_file_filter(keep_current=False)

        if target is None:
            msg = "当前目录没有其他带问题标记或待复核的图片"
            self.save_state_label.setText(msg)
            if self.isVisible():
                self.canvas.show_hud_message(msg, color="#1a7f37", duration_ms=1500)
            return False

        if self._may_continue():
            self._load_image(target)
            self._select_image_in_list(target)
            return True
        return False

    def _images_for_scope(self, scope: str) -> list[Path]:
        """按范围键返回对应图片路径列表：`all`（目录全部）、`filtered`（当前筛选）、`current`（仅当前图）。"""
        if scope == "current":
            cur = self.current_image_path()
            return [cur] if cur is not None else []
        if scope == "filtered":
            return list(self._filtered_images)
        return list(self._all_images)

    def _health_scope_options(self) -> list[tuple[str, str]]:
        """构造健康体检范围下拉框的实时选项列表 `(scope_key, display_label)`。"""
        options: list[tuple[str, str]] = [
            ("all", f"当前目录全部（{len(self._all_images)} 张）"),
            ("filtered", f"当前筛选结果（{len(self._filtered_images)} 张）"),
        ]
        cur = self.current_image_path()
        if cur is not None:
            options.append(("current", f"仅当前图片（{cur.name}）"))
        return options

    def _build_autofix_llm_context(
        self,
        *,
        include_current_doc: bool = True,
    ) -> tuple[Any, list[str], Path | None, dict[Path, ImageAnnotationDoc], Any | None] | None:
        """校验全局 LLM 配置并构造供体检/反查自动解决使用的执行上下文。"""
        prefs = self.settings_store.preferences
        if self._llm_fix_client_override is None:
            ok, err_msg = validate_llm_credentials(prefs)
            if not ok:
                QMessageBox.warning(self, "缺少 AI 大模型配置", err_msg)
                return None

        cfg = build_llm_probe_config(prefs, self.workspace_root)
        extra_classes: list[str] = []
        if self._review_guidance_provider is not None:
            extra_classes, guideline = self._review_guidance_provider()
            cfg.custom_guideline = guideline
        elif self._review_config_provider is not None:
            legacy_cfg = self._review_config_provider()
            extra_classes = list(getattr(legacy_cfg, "allowed_classes", []) or [])
            cfg.custom_guideline = str(getattr(legacy_cfg, "custom_guideline", "") or "").strip()

        merged_classes: list[str] = []
        seen: set[str] = set()
        for raw_cls in list(self._classes) + extra_classes:
            name = str(raw_cls).strip()
            if name and name not in seen:
                seen.add(name)
                merged_classes.append(name)
        cfg.allowed_classes = merged_classes

        doc_overrides: dict[Path, ImageAnnotationDoc] = {}
        if include_current_doc and self._doc is not None:
            if self._dirty and self.auto_save_chk.isChecked():
                self.save_current_annotation(force=True)
            doc_overrides[self._doc.image_path.resolve()] = ImageAnnotationDoc(
                image_path=self._doc.image_path,
                json_path=self._doc.json_path,
                image_width=self._doc.image_width,
                image_height=self._doc.image_height,
                boxes=[b.clone() for b in self._doc.boxes],
                flags=copy.deepcopy(self._doc.flags),
                preserved_shapes=copy.deepcopy(self._doc.preserved_shapes),
                version=self._doc.version,
                has_json_file=self._doc.has_json_file,
            )
        return cfg, merged_classes, self.workspace_root, doc_overrides, self._llm_fix_client_override

    def _on_external_autofix_applied(
        self,
        result_obj: Any,
        *,
        from_audit: bool = False,
    ) -> None:
        """同步体检面板或反查流程中 LLM 批量写盘的结果到工作台内存、列表与进度条。"""
        if not isinstance(result_obj, BatchAutoFixResult):
            return
        self._suppress_watch_until = time.monotonic() + 1.2
        unseen_labels: list[str] = []
        cur_path = self._doc.image_path.resolve() if self._doc is not None else None
        cur_updated_doc: ImageAnnotationDoc | None = None

        for out in result_obj.outcomes:
            resolved = out.image_path.resolve()
            if out.changed:
                if resolved in self._status_map:
                    self._status_map[resolved] = inspect_image_status(resolved)
                if out.updated_doc is not None:
                    for b in out.updated_doc.boxes:
                        if b.label and b.label not in self._classes and b.label not in unseen_labels:
                            unseen_labels.append(b.label)
                    if cur_path is not None and resolved == cur_path:
                        cur_updated_doc = out.updated_doc
            if from_audit and not out.error:
                self._audit_report_map.pop(resolved, None)

        if unseen_labels:
            self._merge_classes(unseen_labels, replace_order=False)

        if cur_updated_doc is not None and self._doc is not None:
            self._push_undo_snapshot()
            self._doc.boxes = [b.clone() for b in cur_updated_doc.boxes]
            self._doc.flags = copy.deepcopy(cur_updated_doc.flags)
            self._doc.has_json_file = cur_updated_doc.has_json_file
            self._dirty = False
            self._reset_box_visibility_state()
            self._locked_box_indices.clear()
            self.canvas.set_boxes(self._doc.boxes, selected_index=-1)
            self._refresh_shape_list(selected_idx=-1)
            self._refresh_class_counts()
            self._refresh_review_banner()
            self._refresh_confidence_filter_bar()
            self._refresh_footer_and_title()

        if from_audit:
            self._sync_after_audit_map_changed()
        else:
            self._apply_file_filter(keep_current=True)
            self._refresh_progress_summary()

        if result_obj.changed_images and self._current_dir is not None:
            self.annotations_changed.emit(str(self._current_dir))
        self._refresh_action_states()

    def _on_health_btn_context_menu(self, pos) -> None:
        """右键「体检」按钮快速按「目录全部 / 当前筛选 / 仅当前图片」打开健康体检面板。"""
        if not self._all_images:
            return
        menu = QMenu(self)
        act_all = menu.addAction(f"体检当前目录全部（{len(self._all_images)} 张）")
        act_filtered = menu.addAction(f"体检当前筛选结果（{len(self._filtered_images)} 张）")
        act_filtered.setEnabled(bool(self._filtered_images))
        cur_img = self.current_image_path()
        act_cur = menu.addAction(
            f"仅体检当前图片（{cur_img.name}）" if cur_img is not None else "仅体检当前图片"
        )
        act_cur.setEnabled(cur_img is not None)
        chosen = menu.exec(self.health_check_btn.mapToGlobal(pos))
        if chosen is act_all:
            self.open_dataset_health_dialog(scope="all")
        elif chosen is act_filtered:
            self.open_dataset_health_dialog(scope="filtered")
        elif chosen is act_cur:
            self.open_dataset_health_dialog(scope="current")

    def _build_dataset_health_report(self, scope: str = "all") -> DatasetHealthReport:
        """基于指定范围图片与类别清单运行纯离线健康体检（若当前图有未保存改动先落盘同步）。"""
        if self._doc is not None and self._dirty and self.auto_save_chk.isChecked():
            self.save_current_annotation(force=True)
        target_images = self._images_for_scope(scope)
        return analyze_dataset_health(target_images, known_classes=self._classes)

    def open_dataset_health_dialog(self, scope: str | None = None) -> DatasetHealthDialog | None:
        """打开（或刷新并置顶）数据集标注健康体检面板；可选指定初始范围 `all` / `filtered` / `current`。"""
        if not self._all_images:
            QMessageBox.information(self, "提示", "请先打开包含图片的标注目录。")
            return None
        effective_scope = scope or (
            self._health_dialog.current_scope() if self._health_dialog is not None else "all"
        )
        report = self._build_dataset_health_report(effective_scope)
        if self._health_dialog is None:
            self._health_dialog = DatasetHealthDialog(
                report,
                rescan_provider=self._build_dataset_health_report,
                scope_options_provider=self._health_scope_options,
                initial_scope=effective_scope,
                llm_fix_context_provider=lambda: self._build_autofix_llm_context(
                    include_current_doc=True
                ),
                parent=self,
            )
            self._health_dialog.jump_to_target.connect(self._jump_to_health_target)
            self._health_dialog.llm_fix_applied.connect(
                lambda res: self._on_external_autofix_applied(res, from_audit=False)
            )
        else:
            self._health_dialog.sync_scope_options(
                initial_scope=effective_scope,
                trigger_rescan=False,
            )
            self._health_dialog.update_report(report)
        self._health_dialog.show()
        self._health_dialog.raise_()
        self._health_dialog.activateWindow()
        return self._health_dialog

    def _jump_to_health_target(self, image_path: Path, box_idx: int) -> None:
        """响应健康体检面板跳转信号：定位至目标图片，并在指定了有效框索引时自动选中聚焦。"""
        resolved = image_path.resolve()
        if self._doc is None or self._doc.image_path != resolved:
            if not self._may_continue():
                return
            if resolved not in self._filtered_images:
                self._syncing_lists = True
                try:
                    self.file_search.clear()
                    self.status_filter_combo.setCurrentIndex(0)
                finally:
                    self._syncing_lists = False
                self._apply_file_filter(keep_current=False)
            self._load_image(resolved)
            self._select_image_in_list(resolved)
        if self._doc is not None and 0 <= box_idx < len(self._doc.boxes):
            self.canvas.select_box(box_idx, emit_signal=True)
            self.canvas.focus_box(box_idx)

    def _refresh_confidence_filter_bar(self) -> None:
        """按需显隐置信度过滤条并刷新隐藏低分框计数与一键清理按钮状态。"""
        boxes = self._doc.boxes if self._doc is not None else []
        scored = [b for b in boxes if b.score is not None]
        threshold = self.conf_threshold_slider.value() / 100.0
        show_bar = bool(scored) or threshold > 0.0
        self.conf_filter_bar.setVisible(show_bar)
        low_cnt = sum(1 for b in scored if b.score is not None and b.score < threshold) if threshold > 0.0 else 0
        self.conf_threshold_label.setText(f"置信≥{threshold:.2f}")
        self.prune_low_conf_btn.setText(f"删低分({low_cnt})" if low_cnt > 0 else "删低分")
        self.prune_low_conf_btn.setEnabled(low_cnt > 0)
        self.conf_reset_btn.setEnabled(threshold > 0.0)

    def _on_conf_threshold_changed(self, value: int) -> None:
        threshold = max(0, min(95, int(value))) / 100.0
        self.canvas.set_min_confidence(threshold)
        self._refresh_confidence_filter_bar()
        self._refresh_shape_list(
            selected_idx=self.canvas.selected_index(),
            selected_indices=self.canvas.selected_indices(),
        )

    def _prune_low_confidence_boxes(self) -> int:
        """一键删除当前图中低于置信度阈值的未锁定 AI 预标注框（保留人工框与锁定框，Ctrl+Z 可撤回）。"""
        if self._doc is None:
            return 0
        threshold = self.conf_threshold_slider.value() / 100.0
        if threshold <= 0.0:
            return 0
        to_remove: set[int] = set()
        skipped_locked = 0
        for idx, b in enumerate(self._doc.boxes):
            if b.score is not None and b.score < threshold:
                if self._is_box_locked(idx):
                    skipped_locked += 1
                else:
                    to_remove.add(idx)
        if not to_remove:
            if skipped_locked:
                msg = f"有 {skipped_locked} 个低分框已锁定，请先解锁后再清理"
                self.save_state_label.setText(msg)
                if self.isVisible():
                    self.canvas.show_hud_message(msg, color="#bf8700", duration_ms=1500)
            return 0

        self._push_undo_snapshot()
        kept_boxes: list[RectAnnotation] = []
        old_to_new: dict[int, int] = {}
        new_locked: set[int] = set()
        for old_i, b in enumerate(self._doc.boxes):
            if old_i in to_remove:
                continue
            new_i = len(kept_boxes)
            kept_boxes.append(b)
            old_to_new[old_i] = new_i
            if old_i in self._locked_box_indices:
                new_locked.add(new_i)
        self._doc.boxes = kept_boxes
        self._remap_hidden_boxes(old_to_new)
        if self._solo_inspect_index is not None:
            if self._solo_inspect_index in old_to_new:
                self._solo_inspect_index = old_to_new[self._solo_inspect_index]
            else:
                self._solo_inspect_index = None
                self._solo_pre_hidden_order = None
        self._locked_box_indices = new_locked
        self._apply_boxes_change(selected_idx=-1)
        extra = f"（保留 {skipped_locked} 个锁定框）" if skipped_locked else ""
        msg = f"已清理 {len(to_remove)} 个置信度 < {threshold:.2f} 的 AI 框{extra}（Ctrl+Z 可撤回）"
        self.save_state_label.setText(msg)
        if self.isVisible():
            self.canvas.show_hud_message(msg, color="#0969da", duration_ms=1700)
        return len(to_remove)

    def _refresh_box_opacity_button(self) -> None:
        fill_pct, stroke_pct = self.canvas.box_opacity()
        is_custom = (fill_pct, stroke_pct) != (DEFAULT_BOX_FILL_OPACITY, DEFAULT_BOX_STROKE_OPACITY)
        self.box_opacity_btn.blockSignals(True)
        try:
            self.box_opacity_btn.setChecked(is_custom)
            if fill_pct == 0:
                self.box_opacity_btn.setText("仅描边 ▾")
            elif is_custom:
                self.box_opacity_btn.setText(f"透明{fill_pct}% ▾")
            else:
                self.box_opacity_btn.setText("透明 ▾")
        finally:
            self.box_opacity_btn.blockSignals(False)

    def _apply_box_opacity(self, fill_pct: int, stroke_pct: int) -> None:
        self.canvas.set_box_opacity(fill=fill_pct, stroke=stroke_pct)
        self._refresh_box_opacity_button()
        self.settings_store.update(
            workbench_box_fill_opacity=int(fill_pct),
            workbench_box_stroke_opacity=int(stroke_pct),
            mark_dirty=True,
        )

    def _build_box_opacity_menu(self) -> QMenu:
        """构建画布底栏「框透明 ▾」弹出调节面板（填充/描边实时滑块 + 仅描边/轻显/默认/高亮预设）。"""
        menu = QMenu(self)
        panel = QWidget(menu)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        title = QLabel("目标框透明度（纯显示效果，不修改标注）")
        title.setStyleSheet("font-weight: 600; color: #24292f; font-size: 12px;")
        lay.addWidget(title)

        cur_fill, cur_stroke = self.canvas.box_opacity()
        fill_val_lbl = QLabel(f"{cur_fill}%")
        stroke_val_lbl = QLabel(f"{cur_stroke}%")
        for vl in (fill_val_lbl, stroke_val_lbl):
            vl.setFixedWidth(36)
            vl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            vl.setStyleSheet("color: #57606a; font-size: 11px;")

        fill_slider = QSlider(Qt.Orientation.Horizontal)
        fill_slider.setRange(0, 80)
        fill_slider.setValue(cur_fill)
        stroke_slider = QSlider(Qt.Orientation.Horizontal)
        stroke_slider.setRange(20, 100)
        stroke_slider.setValue(cur_stroke)
        for sl in (fill_slider, stroke_slider):
            sl.setFixedWidth(150)

        for name, slider, val_lbl in (
            ("填充透明", fill_slider, fill_val_lbl),
            ("描边透明", stroke_slider, stroke_val_lbl),
        ):
            row = QHBoxLayout()
            row.setSpacing(6)
            lbl = QLabel(name)
            lbl.setFixedWidth(52)
            lbl.setStyleSheet("color: #24292f; font-size: 11px;")
            row.addWidget(lbl)
            row.addWidget(slider, 1)
            row.addWidget(val_lbl)
            lay.addLayout(row)

        def _sync_sliders() -> None:
            f_val = fill_slider.value()
            s_val = stroke_slider.value()
            fill_val_lbl.setText(f"{f_val}%")
            stroke_val_lbl.setText(f"{s_val}%")
            self._apply_box_opacity(f_val, s_val)

        fill_slider.valueChanged.connect(lambda _v: _sync_sliders())
        stroke_slider.valueChanged.connect(lambda _v: _sync_sliders())

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        presets: tuple[tuple[str, int, int], ...] = (
            ("仅描边", 0, 95),
            ("轻显", 5, 65),
            ("默认", DEFAULT_BOX_FILL_OPACITY, DEFAULT_BOX_STROKE_OPACITY),
            ("高亮", 28, 100),
        )
        for p_label, pf, ps in presets:
            p_btn = QPushButton(p_label)
            p_btn.setStyleSheet("padding: 2px 6px; font-size: 11px;")

            def _pick_preset(_checked: bool = False, _f: int = pf, _s: int = ps) -> None:
                for sl, val in ((fill_slider, _f), (stroke_slider, _s)):
                    sl.blockSignals(True)
                    sl.setValue(val)
                    sl.blockSignals(False)
                _sync_sliders()

            p_btn.clicked.connect(_pick_preset)
            preset_row.addWidget(p_btn)
        lay.addLayout(preset_row)

        act = QWidgetAction(menu)
        act.setDefaultWidget(panel)
        menu.addAction(act)
        return menu

    def _on_box_opacity_menu_clicked(self) -> None:
        self._refresh_box_opacity_button()
        menu = self._build_box_opacity_menu()
        menu.exec(self.box_opacity_btn.mapToGlobal(QPoint(0, -menu.sizeHint().height())))

    def _on_zoom_menu_clicked(self) -> None:
        menu = QMenu(self)
        fit_act = menu.addAction("适应窗口 (0)")
        menu.addSeparator()
        presets: list[tuple[QAction, float]] = []
        for pct in (50, 100, 200, 400, 800):
            label = "100% (1:1)" if pct == 100 else f"{pct}%"
            presets.append((menu.addAction(label), pct / 100.0))
        chosen = menu.exec(self.zoom_menu_btn.mapToGlobal(QPoint(0, 0)))
        if chosen is None:
            return
        if chosen is fit_act:
            self.canvas.fit_to_window()
            return
        for act, scale in presets:
            if chosen is act:
                self.canvas.set_zoom(scale)
                return

    def _on_canvas_selection_changed(self, idx: int) -> None:
        self._sync_shape_list_selection(idx, self.canvas.selected_indices())

    def _on_canvas_multi_selection_changed(self, indices: list[int]) -> None:
        self._sync_shape_list_selection(self.canvas.selected_index(), list(indices))

    def _sync_shape_list_selection(self, primary_idx: int, indices: list[int]) -> None:
        self._syncing_lists = True
        try:
            self.shape_list.clearSelection()
            valid = [i for i in indices if 0 <= i < self.shape_list.count()]
            if valid:
                primary = primary_idx if primary_idx in valid else valid[-1]
                self.shape_list.setCurrentRow(primary)
                for row_i in valid:
                    it = self.shape_list.item(row_i)
                    if it is not None:
                        it.setSelected(True)
            else:
                self.shape_list.setCurrentRow(-1)
        finally:
            self._syncing_lists = False
        self._refresh_box_detail(primary_idx)
        self._refresh_action_states()

    def _on_keep_view_toggled(self, checked: bool) -> None:
        if not (self.isVisible() and self._doc is not None):
            return
        if checked:
            self.canvas.show_hud_message("已开启「保持视野」：切图将保留缩放与观察位置", color="#0969da")
        else:
            self.canvas.show_hud_message(
                "已关闭「保持视野」：切图将自动适应窗口", color="#57606a", duration_ms=1200
            )

    def _on_canvas_mode_changed(self, mode: str) -> None:
        is_draw = mode == AnnotationCanvasView.MODE_DRAW
        is_sam_point = mode == AnnotationCanvasView.MODE_SAM_POINT
        is_pan = mode == AnnotationCanvasView.MODE_PAN
        is_edit = not is_draw and not is_sam_point and not is_pan
        self.edit_mode_btn.setChecked(is_edit)
        self.draw_mode_btn.setChecked(is_draw)
        self.sam_point_mode_btn.setChecked(is_sam_point)
        self.pan_mode_btn.setChecked(is_pan)
        self.sam_hover_preview_chk.setVisible(is_sam_point)
        if not is_sam_point:
            self._sam_hover_timer.stop()
            self._sam_hover_req_id += 1
            self._pending_sam_hover_pos = None
            self.canvas.clear_sam_hover_preview()
        if is_draw:
            self.mode_badge_label.setText("模式: 画框 (拖/两点 · Esc退出)")
            self.mode_badge_label.setStyleSheet(
                "border: none; color: #cf222e; font-weight: 600; font-size: 11px;"
            )
            if self.isVisible() and self._doc is not None:
                self.canvas.show_hud_message(
                    "画框模式：按住拖拽，或轻点起点+终点成框（Esc 退出）", color="#cf222e"
                )
        elif is_sam_point:
            self.mode_badge_label.setText("模式: SAM点选 (左前景/右排除 · Enter落框)")
            self.mode_badge_label.setStyleSheet(
                "border: none; color: #0d9488; font-weight: 600; font-size: 11px;"
            )
            if self.isVisible() and self._doc is not None:
                self.canvas.show_hud_message(
                    "SAM 点选标注：左键点目标生成贴边框，右键排除武器/特效，Enter 确认落框（Esc 退出）",
                    color="#0d9488",
                    duration_ms=2600,
                )
                self._schedule_sam_precompute(immediate=True)
        elif is_pan:
            self.mode_badge_label.setText("模式: 抓手平移 (Esc返回)")
            self.mode_badge_label.setStyleSheet(
                "border: none; color: #9a6700; font-weight: 600; font-size: 11px;"
            )
            if self.isVisible() and self._doc is not None:
                self.canvas.show_hud_message(
                    "抓手模式：左键直接拖动画布，不误碰目标框", color="#d4a72c"
                )
        else:
            self.mode_badge_label.setText("模式: 编辑")
            self.mode_badge_label.setStyleSheet(
                "border: none; color: #0969da; font-weight: 600; font-size: 11px;"
            )
            if self.isVisible() and self._doc is not None:
                self.canvas.show_hud_message(
                    "编辑模式：点选/调框，拖拽空白处平移，方向键微调",
                    color="#0969da",
                    duration_ms=1200,
                )

    def _on_canvas_zoom_changed(self, scale: float) -> None:
        pct = int(round(scale * 100))
        self.zoom_info_label.setText(f"缩放: {pct}%")
        self.zoom_menu_btn.setText(f"{pct}% ▾")

    def _on_canvas_cursor_changed(self, x: int, y: int) -> None:
        self.cursor_info_label.setText(f"坐标: ({x}, {y})" if x >= 0 and y >= 0 else "坐标: -")

    # ------------------------------------------------------------------
    # 图片软剔除至 `_discarded/` 隔离区与会话撤销恢复
    # ------------------------------------------------------------------
    def _is_ai_worker_busy(self) -> bool:
        """判断当前是否存在运行中的本地 SAM 或 AI 精修/反查后台线程。"""
        return any(
            worker is not None and worker.isRunning()
            for worker in (
                self.sam_worker,
                self.sam_point_worker,
                self.llm_fix_worker,
                self.audit_llm_worker,
            )
        )

    def _is_discard_allowed(self) -> bool:
        """判断当前目录是否允许执行软剔除（已打开目录且未处于 `_discarded` 隔离区内部）。"""
        return self._current_dir is not None and not is_inside_discarded_dir(self._current_dir)

    def _selected_file_paths(self) -> list[Path]:
        """按列表可视顺序返回右侧图片列表中当前选中的不重复绝对路径列表。"""
        selected_items = self.file_list.selectedItems()
        if not selected_items:
            return []
        ordered = sorted(selected_items, key=self.file_list.row)
        paths: list[Path] = []
        seen: set[Path] = set()
        for item in ordered:
            raw = item.data(Qt.ItemDataRole.UserRole)
            if not raw:
                continue
            resolved = Path(str(raw)).resolve()
            if resolved not in seen:
                seen.add(resolved)
                paths.append(resolved)
        return paths

    def _discard_targets_for_action(self) -> list[Path]:
        """解析工具栏「剔除」与 `Ctrl+Del` 的目标图片：多选时批量剔除所选，否则剔除当前图。"""
        selected = self._selected_file_paths()
        if len(selected) > 1:
            return selected
        if self._doc is not None:
            return [self._doc.image_path.resolve()]
        return selected

    def _on_file_selection_changed(self) -> None:
        if self._syncing_lists:
            return
        self._refresh_action_states()

    def _clear_loaded_image_state(self, *, hint_text: str = "") -> None:
        """清空当前已加载图片与画布状态（用于剔除最后一张或当前筛选结果变空时避免残留旧画面）。"""
        self._doc = None
        self._dirty = False
        self._last_nudge_key = None
        self._sam_point_req_id += 1
        self._sam_hover_req_id += 1
        self._sam_precompute_timer.stop()
        self._sam_hover_timer.stop()
        self._pending_sam_hover_pos = None
        self._last_sam_hover_pos = None
        self._pending_sam_point_request = None
        self._pending_sam_refine_request = None
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._reset_box_visibility_state()
        self._locked_box_indices.clear()
        self.canvas.clear_image()
        self._refresh_shape_list()
        self._refresh_confidence_filter_bar()
        self._refresh_review_banner()
        self._refresh_audit_banner_and_overlays()
        self._refresh_footer_and_title()
        self._refresh_progress_summary()
        self._refresh_action_states()
        if hint_text:
            self.save_state_label.setText(hint_text)
        if self._current_dir is not None and not self._all_images:
            if self._discarded_count > 0:
                self.status_label.set_display_and_full_text(
                    f"无待标图（隔离区 {self._discarded_count} 张）",
                    f"当前目录无待标注图片（另有 {self._discarded_count} 张位于 {DISCARDED_SUBDIR_NAME}/）：{self._current_dir}",
                    tooltip=f"当前目录无待标注图片（另有 {self._discarded_count} 张位于 {DISCARDED_SUBDIR_NAME}/）：{self._current_dir}",
                )
            else:
                self.status_label.set_display_and_full_text(
                    f"无图片：{self._current_dir.name or str(self._current_dir)}",
                    f"当前目录无图片：{self._current_dir}",
                    tooltip=f"当前目录无图片：{self._current_dir}",
                )

    def _refresh_discard_bar(self) -> None:
        """按隔离区文件数与会话撤销栈状态显隐右侧紧凑隔离区状态条（无隔离文件时完全隐藏）。"""
        has_undo = bool(self._discard_undo_stack)
        show = self._current_dir is not None and (self._discarded_count > 0 or has_undo)
        self.discard_bar.setVisible(show)
        if not show or self._current_dir is None:
            return
        discard_dir = resolve_discarded_dir(self._current_dir)
        tip = (
            f"隔离区目录：{discard_dir}\n"
            "已软剔除的图片与同名 .json 暂存于此，工作台、自动智能标注与数据集准备均会自动忽略。\n"
            "可按 Ctrl+Alt+Z 撤销上次剔除，或点「查看」手动清理释放磁盘空间。"
        )
        self.discard_bar.setToolTip(tip)
        self.discard_bar_label.set_display_and_full_text(
            f"隔离区 {self._discarded_count} 张",
            f"隔离区 {self._discarded_count} 张（{discard_dir}）",
            tooltip=tip,
        )
        self.undo_discard_btn.setVisible(has_undo)
        if has_undo:
            last_cnt = len(self._discard_undo_stack[-1].entries)
            self.undo_discard_btn.setText(f"撤销({last_cnt})")
        self.open_discard_dir_btn.setVisible(self._discarded_count > 0)

    def _open_discarded_folder(self) -> None:
        """在系统文件管理器中打开当前目录对应的 `_discarded/` 隔离区。"""
        if self._current_dir is None:
            return
        discard_dir = resolve_discarded_dir(self._current_dir)
        if discard_dir.is_dir():
            open_local_path(str(discard_dir))
        else:
            QMessageBox.information(
                self, "隔离区为空", f"当前目录下尚不存在 {DISCARDED_SUBDIR_NAME}/ 隔离区目录。"
            )

    def _on_discard_current_or_selected_clicked(self) -> None:
        self.discard_images()

    def discard_images(
        self, image_paths: list[Path] | tuple[Path, ...] | None = None
    ) -> DiscardBatchRecord | None:
        """将指定图片（默认当前图或列表多选图）及同名 `.json` 软剔除至 `_discarded/` 隔离区。

        副作用与状态同步：
            - 不修改或永久删除原图内容，保留相对子目录结构并在重名时自动顺延后缀；
            - 若当前正显示的图片在剔除清单中，会先清除其未保存脏标记 `_dirty` 防止切图误写旧路径，
              并在移出后平滑跳转至筛选列表中的下一张（或末尾剩余图；无剩余时安全清空画布）；
            - 将本次批次压入 `_discard_undo_stack`，支持通过 `undo_last_discard` (`Ctrl+Alt+Z`) 一键恢复；
            - 发射 `annotations_changed` 通知「4. 数据集准备」同步刷新候选计数与过期状态。
        """
        if self._current_dir is None:
            return None
        if self._is_ai_worker_busy():
            self.canvas.show_hud_message(
                "AI / SAM 任务运行中，请等待结束后再剔除图片", color="#b25900", duration_ms=1800
            )
            return None
        if not self._is_discard_allowed():
            self.canvas.show_hud_message(
                f"当前正在查看 {DISCARDED_SUBDIR_NAME}/ 隔离区，无需重复剔除",
                color="#b25900",
                duration_ms=1800,
            )
            return None

        raw_targets = (
            list(image_paths) if image_paths is not None else self._discard_targets_for_action()
        )
        targets: list[Path] = []
        seen: set[Path] = set()
        for raw in raw_targets:
            resolved = Path(raw).resolve()
            if resolved not in seen:
                seen.add(resolved)
                targets.append(resolved)
        if not targets:
            return None

        cur_img = self._doc.image_path.resolve() if self._doc is not None else None
        old_filtered = list(self._filtered_images)
        old_row = -1
        if cur_img is not None:
            try:
                old_row = old_filtered.index(cur_img)
            except ValueError:
                old_row = self.file_list.currentRow()

        # 抑制目录监听防抖，避免本次工作台主动移出触发多余外部变更回调
        self._suppress_watch_until = time.monotonic() + 1.0
        record = discard_images_to_subdir(targets, self._current_dir)

        if record.entries:
            self._discard_undo_stack.append(record)
            if len(self._discard_undo_stack) > _MAX_DISCARD_UNDO_STEPS:
                self._discard_undo_stack = self._discard_undo_stack[-_MAX_DISCARD_UNDO_STEPS:]

            moved_set = {e.original_image.resolve() for e in record.entries}
            self._all_images = [p for p in self._all_images if p.resolve() not in moved_set]
            for moved_p in moved_set:
                self._status_map.pop(moved_p, None)
            stale_cache_keys = [
                k for k in self._pixmap_cache.keys() if k[0].resolve() in moved_set
            ]
            for ck in stale_cache_keys:
                self._pixmap_cache.pop(ck, None)

            cur_was_moved = cur_img is not None and cur_img in moved_set
            if cur_was_moved:
                # 必须在切图前清除脏标记，防止 `_on_file_row_changed` 误把刚移走的图片 `.json` 写回旧目录
                self._dirty = False
                self._doc = None
                self._sam_point_req_id += 1
                self._sam_hover_req_id += 1
                self._sam_precompute_timer.stop()
                self._sam_hover_timer.stop()
                self._pending_sam_hover_pos = None
                self._last_sam_hover_pos = None
                self._pending_sam_point_request = None
                self._pending_sam_refine_request = None

            self._discarded_count = count_discarded_images(self._current_dir)
            self._apply_file_filter(keep_current=not cur_was_moved)

            if cur_was_moved:
                if self._filtered_images:
                    remaining_set = set(self._filtered_images)
                    next_img: Path | None = None
                    if old_row >= 0:
                        for cand in old_filtered[old_row + 1 :]:
                            if cand in remaining_set:
                                next_img = cand
                                break
                    if next_img is None:
                        fallback_idx = (
                            max(0, min(old_row, len(self._filtered_images) - 1))
                            if old_row >= 0
                            else 0
                        )
                        next_img = self._filtered_images[fallback_idx]
                    self._select_image_in_list(next_img)
                else:
                    self._clear_loaded_image_state(
                        hint_text=(
                            "目录内图片已全部移入隔离区"
                            if not self._all_images
                            else "当前筛选条件下已无剩余图片"
                        )
                    )

            self._refresh_discard_bar()
            self._refresh_progress_summary()
            self._refresh_action_states()
            self.annotations_changed.emit(str(self._current_dir))

            n_moved = len(record.entries)
            if n_moved == 1:
                msg = (
                    f"已移入 {DISCARDED_SUBDIR_NAME}/：{record.entries[0].original_image.name}"
                    "（Ctrl+Alt+Z 可撤销）"
                )
            else:
                msg = f"已批量移入 {DISCARDED_SUBDIR_NAME}/：{n_moved} 张图片（Ctrl+Alt+Z 可撤销）"
            self.save_state_label.setText(f"已剔除 {n_moved} 张")
            self.save_state_label.setStyleSheet(
                "border: none; color: #cf222e; font-weight: 600; font-size: 11px;"
            )
            self.canvas.show_hud_message(msg, color="#cf222e", duration_ms=2200)
            if self.isVisible():
                QTimer.singleShot(0, self._focus_canvas_if_ready)

        if record.failed:
            detail_lines = [f"- {p.name}: {reason}" for p, reason in record.failed[:8]]
            if len(record.failed) > 8:
                detail_lines.append(f"... 等共 {len(record.failed)} 项失败")
            QMessageBox.warning(
                self,
                "部分图片剔除失败" if record.entries else "剔除图片失败",
                "\n".join(detail_lines),
            )
        return record

    def undo_last_discard(self) -> RestoreBatchResult | None:
        """撤销最近一次图片软剔除操作，将整批图片及随行 `.json` 从 `_discarded/` 恢复并切回首张恢复图。"""
        if self._current_dir is None or not self._discard_undo_stack:
            if self.isVisible() and self._doc is not None:
                self.canvas.show_hud_message(
                    "暂无可撤销的图片剔除记录", color="#57606a", duration_ms=1400
                )
            return None
        if self._is_ai_worker_busy():
            self.canvas.show_hud_message(
                "AI / SAM 任务运行中，请等待结束后再撤销剔除", color="#b25900", duration_ms=1800
            )
            return None
        if not self._may_continue():
            return None

        record = self._discard_undo_stack.pop()
        self._suppress_watch_until = time.monotonic() + 1.0
        res = restore_discarded_batch(record)
        self._discarded_count = count_discarded_images(self._current_dir)

        if res.restored_images:
            existing_set = {p.resolve() for p in self._all_images}
            new_labels: list[str] = []
            for img_path in res.restored_images:
                resolved = img_path.resolve()
                if resolved not in existing_set:
                    self._all_images.append(resolved)
                    existing_set.add(resolved)
                summary = inspect_image_status(resolved)
                self._status_map[resolved] = summary
                for lbl in summary.labels:
                    if lbl not in self._classes and lbl not in new_labels:
                        new_labels.append(lbl)
            self._all_images.sort()
            if new_labels:
                self._merge_classes(new_labels, replace_order=False)

            self._apply_file_filter(keep_current=False)
            focus_img = res.restored_images[0].resolve()
            if focus_img not in self._filtered_images:
                self._syncing_lists = True
                try:
                    self.file_search.clear()
                    self.status_filter_combo.setCurrentIndex(0)
                finally:
                    self._syncing_lists = False
                self._apply_file_filter(keep_current=False)
            self._select_image_in_list(focus_img)
            self.annotations_changed.emit(str(self._current_dir))

            n_restored = len(res.restored_images)
            if n_restored == 1:
                msg = f"已从 {DISCARDED_SUBDIR_NAME}/ 恢复：{focus_img.name}"
            else:
                msg = f"已从 {DISCARDED_SUBDIR_NAME}/ 批量恢复 {n_restored} 张图片"
            self.save_state_label.setText(f"已恢复 {n_restored} 张")
            self.save_state_label.setStyleSheet(
                "border: none; color: #1a7f37; font-weight: 600; font-size: 11px;"
            )
            self.canvas.show_hud_message(msg, color="#2da44e", duration_ms=2000)

        self._refresh_discard_bar()
        self._refresh_progress_summary()
        self._refresh_action_states()

        if res.failed:
            detail_lines = [f"- {p.name}: {reason}" for p, reason in res.failed[:8]]
            if len(res.failed) > 8:
                detail_lines.append(f"... 等共 {len(res.failed)} 项失败")
            QMessageBox.warning(
                self,
                "部分图片恢复失败" if res.restored_images else "撤销剔除失败",
                "\n".join(detail_lines),
            )
        return res

    # ------------------------------------------------------------------
    # 文件列表右键菜单与顶部工作流按钮
    # ------------------------------------------------------------------
    def _on_file_list_context_menu(self, pos) -> None:
        item = self.file_list.itemAt(pos)
        if item is None:
            return
        clicked_path = Path(str(item.data(Qt.ItemDataRole.UserRole))).resolve()
        selected_items = self.file_list.selectedItems()
        if item in selected_items and len(selected_items) > 1:
            target_paths = self._selected_file_paths()
        else:
            target_paths = [clicked_path]
        is_multi = len(target_paths) > 1

        menu = QMenu(self)
        discard_text = (
            f"批量移入隔离区 {DISCARDED_SUBDIR_NAME}/ (已选 {len(target_paths)} 张)"
            if is_multi
            else f"移入隔离区 {DISCARDED_SUBDIR_NAME}/ (Ctrl+Del)"
        )
        discard_act = menu.addAction(discard_text)
        discard_act.setEnabled(
            self._is_discard_allowed() and not self._is_ai_worker_busy()
        )

        undo_discard_act = None
        if self._discard_undo_stack:
            last_cnt = len(self._discard_undo_stack[-1].entries)
            undo_discard_act = menu.addAction(f"撤销上次剔除 ({last_cnt} 张) (Ctrl+Alt+Z)")
            undo_discard_act.setEnabled(not self._is_ai_worker_busy())

        menu.addSeparator()
        reveal_act = menu.addAction("在文件管理器中定位")
        open_discard_act = None
        if self._current_dir is not None and self._discarded_count > 0:
            open_discard_act = menu.addAction(
                f"打开隔离区 {DISCARDED_SUBDIR_NAME}/ ({self._discarded_count} 张)"
            )
        clear_json_act = menu.addAction(
            f"批量删除同名 .json 标注文件 ({len(target_paths)} 张)"
            if is_multi
            else "删除同名 .json 标注文件"
        )
        chosen = menu.exec(self.file_list.mapToGlobal(pos))
        if chosen is discard_act:
            self.discard_images(target_paths)
        elif undo_discard_act is not None and chosen is undo_discard_act:
            self.undo_last_discard()
        elif chosen is reveal_act:
            self._reveal_in_file_manager(clicked_path)
        elif open_discard_act is not None and chosen is open_discard_act:
            self._open_discarded_folder()
        elif chosen is clear_json_act:
            deleted_any = False
            errors: list[str] = []
            cur_reloaded = False
            for img_path in target_paths:
                json_p = img_path.with_suffix(".json")
                if json_p.is_file():
                    try:
                        json_p.unlink()
                    except OSError as exc:
                        errors.append(f"{json_p.name}: {exc}")
                        continue
                    deleted_any = True
                    if self._doc is not None and self._doc.image_path == img_path:
                        self._dirty = False
                        self._load_image(img_path)
                        cur_reloaded = True
                    self._update_single_image_status(img_path)
            if errors:
                QMessageBox.warning(self, "删除失败", "\n".join(errors[:8]))
            if deleted_any and self._current_dir is not None:
                if not cur_reloaded:
                    self._refresh_progress_summary()
                self.annotations_changed.emit(str(self._current_dir))

    @staticmethod
    def _reveal_in_file_manager(path: Path) -> None:
        try:
            if sys.platform.startswith("win"):
                subprocess.Popen(["explorer", "/select,", str(path)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path.parent)])
        except OSError:
            pass

    def _on_pick_and_open_dir(self) -> None:
        start = str(self.current_directory() or (self.workspace_root / "data" / "raw_frames"))
        chosen = QFileDialog.getExistingDirectory(self, "选择待标注图片目录", start)
        if chosen:
            self.open_directory(Path(chosen))

    def _on_pick_and_load_classes(self) -> None:
        start = str(self.current_directory() or self.workspace_root)
        chosen, _ = QFileDialog.getOpenFileName(
            self, "选择 classes.txt 类别清单", start, "文本文件 (*.txt);;所有文件 (*.*)"
        )
        if chosen:
            count = self.load_classes_file(Path(chosen))
            if count > 0:
                QMessageBox.information(self, "已导入类别", f"已向工作台加载 {count} 个类别。")
            else:
                QMessageBox.warning(self, "类别为空", "所选文件中未读取到有效类别名称。")

    def _on_refresh_dir(self) -> None:
        cur = self.current_directory()
        if cur is None or not cur.is_dir():
            QMessageBox.information(self, "提示", "当前尚未打开任何图片目录。")
            return
        cur_file = self.current_image_path()
        self.open_directory(
            cur,
            classes_file=self._last_classes_file,
            select_image=cur_file if cur_file and cur_file.is_file() else None,
        )

    def _on_send_to_dataset(self) -> None:
        cur = self.current_directory()
        if cur is None:
            QMessageBox.warning(self, "提示", "请先在工作台中打开待标注的图片目录。")
            return
        if not self._may_continue():
            return
        cls_path = ""
        if (cur / "classes.txt").is_file():
            cls_path = str((cur / "classes.txt").resolve())
        elif self._last_classes_file and self._last_classes_file.is_file():
            cls_path = str(self._last_classes_file)
        self.send_to_dataset.emit(str(cur), cls_path)

    def _on_send_to_review(self) -> None:
        cur = self.current_directory()
        if cur is None:
            QMessageBox.warning(self, "提示", "请先在工作台中打开图片目录。")
            return
        if not self._may_continue():
            return
        self.send_to_review.emit(str(cur))
