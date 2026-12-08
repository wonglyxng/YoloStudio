"""原生 PyQt6 矩形目标检测标注画布组件。

职责：
    提供基于 `QGraphicsView` 的高性能图像显示与矩形框交互画布，支持鼠标锚点无级缩放、
    高倍像素锐化显示、多通道顺滑平移（抓手模式 / 拖空白 / 右键拖拽 / 中键 / 空格+左键）、
    拖拽+两点双模式画框、边缘自动滚屏、防误拖与自适应控制点、中心留空细十字准星（颜色/线型/描边可配置）、
    重叠框小面积优先点选、AI 置信度与审核角标渲染以及右键上下文菜单定位。

运行环境与协作边界：
    运行于 PyQt6 主线程，依赖 `PyQt6` 与 `core.annotation_io`；
    仅维护当前图片的视觉显示与交互草稿状态，不直接读写磁盘 `.json` 文件，
    所有持久变更通过信号交由 `gui.tab_labeling.LabelingStudioTab` 统一入撤销栈并落盘。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal as Signal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFocusEvent,
    QFont,
    QFontMetricsF,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QResizeEvent,
    QTransform,
    QWheelEvent,
)
from PyQt6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QWidget

from yolo_studio.core.annotation_io import RectAnnotation, label_color_rgb

HANDLE_CURSORS: dict[str, Qt.CursorShape] = {
    "nw": Qt.CursorShape.SizeFDiagCursor,
    "se": Qt.CursorShape.SizeFDiagCursor,
    "ne": Qt.CursorShape.SizeBDiagCursor,
    "sw": Qt.CursorShape.SizeBDiagCursor,
    "n": Qt.CursorShape.SizeVerCursor,
    "s": Qt.CursorShape.SizeVerCursor,
    "e": Qt.CursorShape.SizeHorCursor,
    "w": Qt.CursorShape.SizeHorCursor,
}

# 十字准星可选颜色预设：(配置键, 中文显示名, RGB)。配置键持久化在全局设置 `workbench_crosshair_color` 中，
# 不可随意改名；新增预设只追加，未知键一律回退为 `DEFAULT_CROSSHAIR_COLOR`。
CROSSHAIR_COLOR_PRESETS: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("white", "白色（默认，通用性最好）", (255, 255, 255)),
    ("yellow", "亮黄（适合偏蓝/偏暗画面）", (250, 204, 21)),
    ("green", "荧光绿（适合偏红/偏暖画面）", (57, 255, 20)),
    ("magenta", "品红（适合偏绿/植被画面）", (255, 0, 255)),
)
DEFAULT_CROSSHAIR_COLOR = "white"
_CROSSHAIR_RGB_BY_KEY: dict[str, tuple[int, int, int]] = {k: rgb for k, _n, rgb in CROSSHAIR_COLOR_PRESETS}

# 十字准星中心留空半径（屏幕像素），保证瞄准点像素不被线条遮挡
CROSSHAIR_CENTER_GAP_PX = 6.0

# 目标框填充与描边不透明度（百分比）默认值与合法范围；填充为 0 时即“仅描边零遮挡”
DEFAULT_BOX_FILL_OPACITY = 10
DEFAULT_BOX_STROKE_OPACITY = 95
MIN_BOX_FILL_OPACITY = 0
MAX_BOX_FILL_OPACITY = 80
MIN_BOX_STROKE_OPACITY = 20
MAX_BOX_STROKE_OPACITY = 100


def clamp_box_opacity(fill: object, stroke: object) -> tuple[int, int]:
    """将目标框填充/描边不透明度规范化到合法百分比范围 `(fill ∈ [0,80], stroke ∈ [20,100])`。"""
    try:
        f_val = int(round(float(fill)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        f_val = DEFAULT_BOX_FILL_OPACITY
    try:
        s_val = int(round(float(stroke)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        s_val = DEFAULT_BOX_STROKE_OPACITY
    f_val = max(MIN_BOX_FILL_OPACITY, min(MAX_BOX_FILL_OPACITY, f_val))
    s_val = max(MIN_BOX_STROKE_OPACITY, min(MAX_BOX_STROKE_OPACITY, s_val))
    return f_val, s_val


# 目标框类别标签默认字号与位置预设（参考 X-AnyLabeling 紧凑框内风格，降低密集小目标遮挡）
DEFAULT_LABEL_FONT_SIZE = 8
MIN_LABEL_FONT_SIZE = 6
MAX_LABEL_FONT_SIZE = 14
LABEL_POSITION_INSIDE = "inside"
LABEL_POSITION_OUTSIDE = "outside"
DEFAULT_LABEL_POSITION = LABEL_POSITION_INSIDE
LABEL_POSITION_PRESETS: tuple[tuple[str, str], ...] = (
    (LABEL_POSITION_INSIDE, "框内左上角（默认，X-AnyLabeling 风格）"),
    (LABEL_POSITION_OUTSIDE, "框外上方（悬浮角标）"),
)
_LABEL_POSITION_KEYS: frozenset[str] = frozenset(k for k, _n in LABEL_POSITION_PRESETS)


def clamp_label_font_size(size: object) -> int:
    """将目标框类别标签字号规范化到合法范围 `[6, 14]`（pt），非法值回退为默认 `8`。"""
    try:
        val = int(round(float(size)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_LABEL_FONT_SIZE
    return max(MIN_LABEL_FONT_SIZE, min(MAX_LABEL_FONT_SIZE, val))


def normalize_label_position(position: object) -> str:
    """将目标框类别标签位置规范化为 `inside`（框内左上角）或 `outside`（框外上方），未知值回退框内。"""
    text = str(position or "").strip().lower()
    return text if text in _LABEL_POSITION_KEYS else DEFAULT_LABEL_POSITION


def label_text_color_for_bg(bg_color: QColor) -> QColor:
    """按标签底色感知亮度自动选择高对比文字色（标准深/中底色用纯白，极亮自定义底色用深灰）。"""
    luma = 0.299 * bg_color.red() + 0.587 * bg_color.green() + 0.114 * bg_color.blue()
    return QColor("#111827") if luma >= 175.0 else QColor(255, 255, 255)


def compute_label_rect_screen(
    y1: float,
    tw: float,
    th: float,
    inv: float,
    *,
    inside: bool,
) -> QRectF:
    """计算标签底块相对框左上角 `(x1, y1)` 的屏幕逻辑像素矩形。

    - `inside=True`：紧贴框内左上角 `(0, 0)`，不向框外突出；
    - `inside=False`：置于框外正上方，若贴近图像顶边导致出界则自动内折至 `(0, 0)`。
    """
    if inside:
        return QRectF(0.0, 0.0, tw, th)
    top_y = -th - 1.0 if (y1 / max(inv, 1e-6)) >= (th + 2.0) else 0.0
    return QRectF(0.0, top_y, tw, th)

# 十字准星虚线长度预设：(配置键, 中文显示名, (实线段像素, 空隙像素))，像素均为屏幕像素。
# 配置键持久化在全局设置 `workbench_crosshair_dash` 中，不可随意改名；未知键回退 `DEFAULT_CROSSHAIR_DASH`。
CROSSHAIR_DASH_PRESETS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    ("short", "短（实 4 / 空 3 px）", (4.0, 3.0)),
    ("medium", "中（默认，实 8 / 空 4 px）", (8.0, 4.0)),
    ("long", "长（实 12 / 空 6 px）", (12.0, 6.0)),
)
DEFAULT_CROSSHAIR_DASH = "medium"
_CROSSHAIR_DASH_BY_KEY: dict[str, tuple[float, float]] = {k: pat for k, _n, pat in CROSSHAIR_DASH_PRESETS}


def normalize_crosshair_dash_key(key: object) -> str:
    """将任意输入规范化为合法的虚线长度配置键，未知或空值回退为默认“中”。"""
    text = str(key or "").strip().lower()
    return text if text in _CROSSHAIR_DASH_BY_KEY else DEFAULT_CROSSHAIR_DASH


def crosshair_dash_pattern(key: object) -> tuple[float, float]:
    """返回虚线长度配置键对应的 `(实线段, 空隙)` 屏幕像素长度，未知键按默认“中”处理。"""
    return _CROSSHAIR_DASH_BY_KEY[normalize_crosshair_dash_key(key)]


def normalize_crosshair_color_key(key: object) -> str:
    """将任意输入规范化为合法的十字准星颜色配置键，未知或空值回退为默认白色。"""
    text = str(key or "").strip().lower()
    return text if text in _CROSSHAIR_RGB_BY_KEY else DEFAULT_CROSSHAIR_COLOR


def crosshair_rgb(key: object) -> tuple[int, int, int]:
    """返回颜色配置键对应的 `(R, G, B)`，未知键按默认白色处理。"""
    return _CROSSHAIR_RGB_BY_KEY[normalize_crosshair_color_key(key)]


def crosshair_segments(
    cx: float,
    cy: float,
    width: float,
    height: float,
    gap: float,
) -> list[tuple[float, float, float, float]]:
    """计算中心留空的十字准星线段 `(x1, y1, x2, y2)` 列表（图像像素坐标系）。

    横竖两条线各在光标两侧拆成两段，并裁剪到 `[0, width] × [0, height]` 图像范围内；
    长度不足的段（光标贴边时）会被省略，因此返回 0~4 段。`gap` 为光标到线段起点的距离，单位同坐标。
    """
    segs: list[tuple[float, float, float, float]] = []
    g = max(0.0, float(gap))
    if cx - g > 0.0:
        segs.append((0.0, cy, cx - g, cy))
    if cx + g < width:
        segs.append((cx + g, cy, width, cy))
    if cy - g > 0.0:
        segs.append((cx, 0.0, cx, cy - g))
    if cy + g < height:
        segs.append((cx, cy + g, cx, height))
    return segs


def build_view_enhancement_lut(
    *,
    brightness: int = 0,
    contrast: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """构造 256 级 uint8 视图增强查表（先 Gamma 暗部提亮，再以 128 为中心拉伸对比度并偏移亮度）。

    参数范围：
        - `brightness`：`-100 ~ +100`；
        - `contrast`：`0.2 ~ 3.0`（`1.0` 为原始对比度）；
        - `gamma`：`0.2 ~ 4.0`（`> 1.0` 提亮暗部阴影且抑制高光过曝，`1.0` 为原始伽马）。
    """
    b = max(-100, min(100, int(brightness)))
    c = max(0.2, min(3.0, float(contrast)))
    g = max(0.2, min(4.0, float(gamma)))
    x = np.arange(256, dtype=np.float32)
    if abs(g - 1.0) > 1e-4:
        x = np.power(x / 255.0, 1.0 / g) * 255.0
    if abs(c - 1.0) > 1e-4:
        x = (x - 128.0) * c + 128.0
    if b != 0:
        x = x + float(b)
    return np.clip(np.rint(x), 0.0, 255.0).astype(np.uint8)


def apply_view_enhancement(
    pixmap: QPixmap,
    *,
    brightness: int = 0,
    contrast: float = 1.0,
    gamma: float = 1.0,
) -> QPixmap:
    """对画布显示的 `QPixmap` 副本执行非破坏性临时视图增强（仅影响屏幕显示，不改动原图数据）。"""
    if pixmap.isNull():
        return pixmap
    if brightness == 0 and abs(contrast - 1.0) < 1e-3 and abs(gamma - 1.0) < 1e-3:
        return pixmap

    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w = qimg.width()
    h = qimg.height()
    if w <= 0 or h <= 0:
        return pixmap
    bpl = qimg.bytesPerLine()
    ptr = qimg.bits()
    if ptr is None:
        return pixmap
    ptr.setsize(h * bpl)
    buf = np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))
    rgba = np.ascontiguousarray(buf[:, : w * 4].reshape((h, w, 4)))
    lut = build_view_enhancement_lut(brightness=brightness, contrast=contrast, gamma=gamma)
    rgba[..., :3] = lut[rgba[..., :3]]
    enhanced_img = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(enhanced_img)


def load_image_pixmap(image_path: Path) -> tuple[QPixmap, int, int]:
    """加载图片为 `QPixmap` 并返回 `(pixmap, width, height)`；支持中文路径并以 Pillow 作为解码兜底。"""
    pix = QPixmap(str(image_path))
    if not pix.isNull():
        return pix, pix.width(), pix.height()

    try:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            data = rgb.tobytes("raw", "RGB")
            qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg)
            return pix, w, h
    except Exception:
        return QPixmap(), 0, 0


class AnnotationCanvasView(QGraphicsView):
    """支持精确锚点缩放、自由平移与双模式矩形标注的原生画布。

    坐标系约定：
        场景坐标系与原图像素坐标系 1:1 对应，左上角为 `(0, 0)`，右下角为 `(image_width, image_height)`。
    """

    MODE_EDIT = "edit"
    MODE_DRAW = "draw"
    MODE_SAM_POINT = "sam_point"
    MODE_PAN = "pan"

    MIN_ZOOM = 0.05
    MAX_ZOOM = 25.0
    MIN_BOX_SIZE_PX = 2.0
    DRAG_THRESHOLD_PX = 4.0
    # 画框首点按下至松手期间未形成有效矩形时，低于此位移（屏幕 px）视为手部微滑并锁定第一角点，
    # 超过此位移仍为零宽/零高废线（例如沿图像边界长距离误拖）才取消本次草稿
    INVALID_DRAG_CANCEL_PX = 24.0
    HANDLE_DRAG_THRESHOLD_PX = 2.5
    PIXEL_SHARP_ZOOM = 2.0
    EDGE_SCROLL_MARGIN_PX = 28.0
    # 适应窗口模式下的水平/垂直总留白像素（每边仅留 4 px 呼吸边，最大化画布图像利用率且不妨碍贴边角点拖拽）
    FIT_MARGIN_PX = 8
    DEFAULT_ENHANCE_BRIGHTNESS = 14
    DEFAULT_ENHANCE_CONTRAST = 1.18
    DEFAULT_ENHANCE_GAMMA = 1.55

    # 画布交互信号
    box_drawn = Signal(float, float, float, float)  # 新绘制矩形框 (x1, y1, x2, y2)
    box_geometry_committed = Signal(int, float, float, float, float)  # 拖拽/调大小提交 (index, x1, y1, x2, y2)
    boxes_geometry_committed = Signal(object)  # 多选整组平移提交：list[tuple[int, x1, y1, x2, y2]]
    selection_changed = Signal(int)  # 主选中框索引变更，无选中为 -1
    multi_selection_changed = Signal(object)  # 全部选中框索引变更（升序 list[int]）
    mode_changed = Signal(str)  # 交互模式变更 ("edit" | "draw" | "sam_point" | "pan")
    zoom_changed = Signal(float)  # 缩放倍率变更 (1.0 = 100%)
    cursor_pos_changed = Signal(int, int)  # 鼠标图像像素坐标变更（移出图像时发 -1, -1）
    box_double_clicked = Signal(int)  # 双击已有框（用于快速改类别）
    context_menu_requested = Signal(QPoint, int)  # 右键上下文菜单请求 (全局坐标, 命中框索引/-1)
    sam_points_changed = Signal(list)  # SAM 点选提示点变更：[(x, y, 1|0), ...]
    sam_prompt_commit_requested = Signal()  # 请求将当前 SAM 点选预览框落盘为正式矩形框
    sam_hover_pos_changed = Signal(float, float)  # SAM 点选模式下鼠标悬停像素坐标（移出或无效时发 -1, -1）

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setZValue(0.0)
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._pixmap_item)

        self._image_width: int = 0
        self._image_height: int = 0
        self._source_pixmap: QPixmap = QPixmap()
        self._boxes: list[RectAnnotation] = []
        self._selected_idx: int = -1
        self._selected_indices: set[int] = set()
        self._hover_idx: int = -1
        self._hover_handle: str | None = None
        self._mode: str = self.MODE_EDIT
        self._active_label: str = ""
        self._show_labels: bool = True
        # 目标框类别标签字号（pt，默认 8 参考 X-AnyLabeling）与位置（默认 inside 框内左上角）
        self._label_font_size: int = DEFAULT_LABEL_FONT_SIZE
        self._label_position: str = DEFAULT_LABEL_POSITION
        self._always_show_crosshair: bool = False
        # 十字准星颜色配置键（见 `CROSSHAIR_COLOR_PRESETS`），由工作台按全局设置写入
        self._crosshair_color_key: str = DEFAULT_CROSSHAIR_COLOR
        # 十字准星线型与描边：默认细虚线、无黑色描边（视觉最轻），由工作台按全局设置写入
        self._crosshair_dashed: bool = True
        self._crosshair_halo: bool = False
        # 虚线长度配置键（见 `CROSSHAIR_DASH_PRESETS`），仅虚线线型下生效
        self._crosshair_dash_key: str = DEFAULT_CROSSHAIR_DASH
        # 视图态显隐与单框锁定集合（均由工作台写入，绝不修改 `.json` 数据）
        self._hidden_classes: set[str] = set()
        self._hidden_box_indices: set[int] = set()
        self._locked_box_indices: set[int] = set()
        # AI 预标注置信度下限过滤（0.0=不过滤；仅过滤 score 非空的框，永不隐藏人工手画框）
        self._min_confidence_threshold: float = 0.0
        # 上一帧“洋葱皮”淡色参考框（已映射至当前图分辨率，纯背景参考不参与命中）
        self._onion_skin_boxes: list[RectAnnotation] = []
        self._onion_skin_visible: bool = False
        # 光标局部像素放大镜（默认 3.5×，低倍率浏览整图时辅助角点像素级贴边）
        self._loupe_enabled: bool = False
        self._loupe_zoom: float = 3.5
        self._loupe_size_px: int = 164
        # 目标框填充与描边不透明度（百分比：`fill ∈ [0,80]`, `stroke ∈ [20,100]`）
        self._box_fill_opacity: int = DEFAULT_BOX_FILL_OPACITY
        self._box_stroke_opacity: int = DEFAULT_BOX_STROKE_OPACITY
        self._view_enhance_enabled: bool = False
        self._view_enhance_brightness: int = self.DEFAULT_ENHANCE_BRIGHTNESS
        self._view_enhance_contrast: float = self.DEFAULT_ENHANCE_CONTRAST
        self._view_enhance_gamma: float = self.DEFAULT_ENHANCE_GAMMA
        # 模型反查非破坏性预测幽灵框叠层：元素为 ((x1, y1, x2, y2), tag_text, kind_key)
        self._audit_overlays: list[tuple[tuple[float, float, float, float], str, str]] = []
        self._audit_flagged_gt: dict[int, str] = {}
        self._audit_overlays_visible: bool = True

        # 视口缩放与自适应状态
        self._fit_mode: bool = True
        self._pending_fit: bool = False
        self._zoom_anchor_cache: tuple[QPointF, QPointF] | None = None
        self._cached_center_scene: QPointF | None = None

        # 平移状态（统一基于起点差值计算，避免累积漂移）
        self._space_pressed: bool = False
        self._panning: bool = False
        self._pan_trigger: str = ""
        self._pan_start_view_pos: QPointF = QPointF()
        self._pan_start_center_scene: QPointF = QPointF()
        self._right_press_view_pos: QPointF | None = None
        self._right_press_global_pos: QPoint = QPoint()
        self._right_dragged: bool = False

        # 绘制状态（支持拖拽与两点点击双模式）
        self._draw_state: str = "idle"  # "idle" | "pressing" | "waiting_second"
        self._draw_press_view_pos: QPointF = QPointF()
        self._draw_dragged: bool = False
        self._draw_start: QPointF = QPointF()
        self._draw_current: QPointF = QPointF()

        # SAM 点选标注交互草稿状态（支持多前景正点 + 背景排除负点、实时轮廓掩码与鼠标悬停预览）
        self._sam_points: list[tuple[float, float, int]] = []
        self._sam_preview_rect: tuple[float, float, float, float] | None = None
        self._sam_preview_contours: list[list[tuple[float, float]]] = []
        self._sam_predicting: bool = False
        self._sam_hover_rect: tuple[float, float, float, float] | None = None
        self._sam_hover_contours: list[list[tuple[float, float]]] = []

        # 编辑拖拽状态（带最小移动阈值防手抖误改；含多框整体平移与 Shift/Ctrl 橡皮筋框选）
        self._edit_action: str = "none"
        self._edit_press_view_pos: QPointF = QPointF()
        self._dragging_box_idx: int = -1
        self._dragging_handle: str | None = None
        self._drag_origin_rect: tuple[float, float, float, float] | None = None
        self._drag_start_scene: QPointF = QPointF()
        self._drag_preview_rect: tuple[float, float, float, float] | None = None
        self._multi_drag_origins: dict[int, tuple[float, float, float, float]] = {}
        self._multi_drag_previews: dict[int, tuple[float, float, float, float]] = {}
        self._multi_click_candidate: int = -1
        self._marquee_start: QPointF = QPointF()
        self._marquee_current: QPointF = QPointF()
        self._marquee_additive: bool = False

        self._cursor_scene_pos: QPointF | None = None
        self._last_cursor_view_pos: QPointF | None = None

        self._edge_scroll_timer = QTimer(self)
        self._edge_scroll_timer.setInterval(25)
        self._edge_scroll_timer.timeout.connect(self._on_edge_scroll_tick)

        # 轻量顶部悬浮胶囊提示状态
        self._hud_message: str = ""
        self._hud_accent: QColor = QColor("#0969da")
        self._last_hud_rect: QRectF | None = None
        self._hud_timer = QTimer(self)
        self._hud_timer.setSingleShot(True)
        self._hud_timer.timeout.connect(self._clear_hud_message)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setBackgroundBrush(QBrush(QColor("#1e232a")))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)

    # ------------------------------------------------------------------
    # 公共只读状态与配置方法
    # ------------------------------------------------------------------
    @property
    def image_width(self) -> int:
        return self._image_width

    @property
    def image_height(self) -> int:
        return self._image_height

    @property
    def mode(self) -> str:
        return self._mode

    def drawing(self) -> bool:
        """当前是否处于绘制矩形框模式。"""
        return self._mode == self.MODE_DRAW

    def sam_pointing(self) -> bool:
        """当前是否处于本地 SAM 点选标注模式。"""
        return self._mode == self.MODE_SAM_POINT

    def editing(self) -> bool:
        """当前是否处于选择与编辑矩形框模式。"""
        return self._mode == self.MODE_EDIT

    def panning_mode(self) -> bool:
        """当前是否处于抓手平移模式。"""
        return self._mode == self.MODE_PAN

    def has_sam_prompt(self) -> bool:
        """当前是否存在未确认落框的 SAM 点选提示点或预览框。"""
        return bool(self._sam_points) or self._sam_preview_rect is not None

    def sam_points(self) -> list[tuple[float, float, int]]:
        """返回当前 SAM 点选提示点副本列表，元素格式为 `(x, y, 1|0)`。"""
        return list(self._sam_points)

    def sam_preview_rect(self) -> tuple[float, float, float, float] | None:
        """返回当前 SAM 点选分割生成的实时预览框 `(x1, y1, x2, y2)`；无则返回 `None`。"""
        return self._sam_preview_rect

    def sam_preview_contours(self) -> list[list[tuple[float, float]]]:
        """返回当前 SAM 点选草稿的简化掩码轮廓多边形列表。"""
        return [list(poly) for poly in self._sam_preview_contours]

    def set_sam_preview_rect(
        self,
        rect: tuple[float, float, float, float] | None,
        *,
        predicting: bool = False,
        contours: list[list[tuple[float, float]]] | None = None,
    ) -> None:
        """更新画布上的 SAM 点选预览框、掩码轮廓多边形与推理中提示状态。"""
        self._sam_preview_rect = rect
        if rect is None:
            self._sam_preview_contours = []
        elif contours is not None:
            self._sam_preview_contours = [
                [(float(x), float(y)) for x, y in poly] for poly in contours if len(poly) >= 3
            ]
        self._sam_predicting = bool(predicting)
        self.viewport().update()

    def sam_hover_preview(
        self,
    ) -> tuple[tuple[float, float, float, float] | None, list[list[tuple[float, float]]]]:
        """返回当前鼠标悬停 SAM 实时预览的 `(rect, contours)`。"""
        return self._sam_hover_rect, [list(poly) for poly in self._sam_hover_contours]

    def set_sam_hover_preview(
        self,
        rect: tuple[float, float, float, float] | None,
        contours: list[list[tuple[float, float]]] | None = None,
    ) -> None:
        """更新 SAM 点选模式下鼠标悬停的实时半透明轮廓与外接框预览（有正式草稿点时不覆盖草稿）。"""
        if self._mode != self.MODE_SAM_POINT or self._sam_points:
            rect = None
            contours = None
        self._sam_hover_rect = rect
        if rect is None or not contours:
            self._sam_hover_contours = []
        else:
            self._sam_hover_contours = [
                [(float(x), float(y)) for x, y in poly] for poly in contours if len(poly) >= 3
            ]
        self.viewport().update()

    def clear_sam_hover_preview(self) -> None:
        """清空当前 SAM 鼠标悬停预览轮廓与框。"""
        if self._sam_hover_rect is None and not self._sam_hover_contours:
            return
        self._sam_hover_rect = None
        self._sam_hover_contours = []
        self.viewport().update()

    def clear_sam_prompt(self, *, emit_signal: bool = False) -> bool:
        """清空当前 SAM 点选提示点与预览框；若原本存在草稿则返回 `True`。"""
        had = bool(self._sam_points) or self._sam_preview_rect is not None or self._sam_predicting
        if not had:
            return False
        self._sam_points.clear()
        self._sam_preview_rect = None
        self._sam_preview_contours = []
        self._sam_predicting = False
        self.viewport().update()
        if emit_signal:
            self.sam_points_changed.emit([])
        return True

    def undo_last_sam_point(self) -> bool:
        """撤销最近添加的一个 SAM 提示点并触发重新分割；若已无前景点则清空草稿。"""
        if not self._sam_points:
            return False
        self._sam_points.pop()
        if any(lbl == 1 for _, _, lbl in self._sam_points):
            self._sam_predicting = True
            self.viewport().update()
            self.sam_points_changed.emit(list(self._sam_points))
        else:
            self._sam_points.clear()
            self._sam_preview_rect = None
            self._sam_preview_contours = []
            self._sam_predicting = False
            self.viewport().update()
            self.sam_points_changed.emit([])
        return True

    def is_fit_mode(self) -> bool:
        """当前视图是否处于自适应窗口状态。"""
        return self._fit_mode

    def selected_index(self) -> int:
        return self._selected_idx

    def _display_dpr(self) -> float:
        """返回当前画布视口所在屏幕的设备像素比（最低为 1.0），用于对齐物理像素缩放倍率。"""
        vp = self.viewport()
        dpr = float(vp.devicePixelRatioF()) if vp is not None else float(self.devicePixelRatioF())
        return max(1.0, dpr)

    def _logical_scale(self) -> float:
        """返回 Qt 视图变换矩阵的逻辑缩放倍率（场景像素 → 视口逻辑像素）。"""
        return float(self.transform().m11())

    def zoom_factor(self) -> float:
        """返回对外展示与控制的物理像素缩放倍率（`1.0` 表示 1 原图像素 = 1 屏幕物理像素）。"""
        if self._image_width <= 0 or self._image_height <= 0:
            return self._logical_scale()
        return self._logical_scale() * self._display_dpr()

    def set_active_label(self, label: str) -> None:
        """设置当前默认绘制类别名称（同步刷新画框草稿或 SAM 点选预览颜色与角标）。"""
        self._active_label = label.strip()
        if self._draw_state != "idle" or self.has_sam_prompt():
            self.viewport().update()

    def set_show_labels(self, visible: bool) -> None:
        """切换是否渲染矩形框左上角标签与置信度角标。"""
        self._show_labels = bool(visible)
        self.viewport().update()

    def label_font_size(self) -> int:
        """返回当前画布目标框类别标签字号（pt，范围 `6 ~ 14`，默认 `8`）。"""
        return self._label_font_size

    def set_label_font_size(self, size: int) -> None:
        """设置目标框类别标签字号（自动夹紧至 `[6, 14]` pt）；取值未变化时不触发重绘。"""
        clamped = clamp_label_font_size(size)
        if clamped == self._label_font_size:
            return
        self._label_font_size = clamped
        self.viewport().update()

    def label_position(self) -> str:
        """返回当前目标框类别标签位置配置（`inside` 框内左上角 / `outside` 框外上方）。"""
        return self._label_position

    def set_label_position(self, position: str) -> None:
        """设置目标框类别标签位置（`inside` / `outside`）；取值未变化时不触发重绘。"""
        normalized = normalize_label_position(position)
        if normalized == self._label_position:
            return
        self._label_position = normalized
        self.viewport().update()

    def always_show_crosshair(self) -> bool:
        """返回全模式常显十字准星开关状态（画框与 SAM 点选模式下始终自带准星）。"""
        return self._always_show_crosshair

    def set_always_show_crosshair(self, enabled: bool) -> None:
        """切换是否在编辑与抓手等全模式下常显中心留空的细十字准星。"""
        flag = bool(enabled)
        if flag == self._always_show_crosshair:
            return
        self._always_show_crosshair = flag
        self.viewport().update()

    def crosshair_color(self) -> str:
        """返回当前十字准星颜色配置键（如 `white` / `yellow` / `green` / `magenta`）。"""
        return self._crosshair_color_key

    def set_crosshair_color(self, key: str) -> None:
        """设置十字准星颜色；未知键回退为默认白色，取值未变化时不触发重绘。"""
        normalized = normalize_crosshair_color_key(key)
        if normalized == self._crosshair_color_key:
            return
        self._crosshair_color_key = normalized
        self.viewport().update()

    def crosshair_style(self) -> tuple[bool, bool]:
        """返回十字准星线型与描边状态 `(是否虚线, 是否黑色描边)`。"""
        return self._crosshair_dashed, self._crosshair_halo

    def set_crosshair_style(self, *, dashed: bool, halo: bool) -> None:
        """设置十字准星线型（虚线/实线）与是否加黑色描边；取值未变化时不触发重绘。"""
        style = (bool(dashed), bool(halo))
        if style == (self._crosshair_dashed, self._crosshair_halo):
            return
        self._crosshair_dashed, self._crosshair_halo = style
        self.viewport().update()

    def crosshair_dash(self) -> str:
        """返回当前虚线长度配置键（`short` / `medium` / `long`）。"""
        return self._crosshair_dash_key

    def set_crosshair_dash(self, key: str) -> None:
        """设置虚线长度预设；未知键回退为默认“中”，取值未变化时不触发重绘。实线线型下保存但不影响显示。"""
        normalized = normalize_crosshair_dash_key(key)
        if normalized == self._crosshair_dash_key:
            return
        self._crosshair_dash_key = normalized
        self.viewport().update()

    def hidden_classes(self) -> set[str]:
        """返回当前按类别隐藏的类别名集合副本。"""
        return set(self._hidden_classes)

    def _refresh_hover_after_visibility_change(self) -> None:
        """在可见性变更后按当前画布光标重算悬停高亮，使隐藏上层框后下层框立即获得穿透高亮。"""
        if self._mode == self.MODE_EDIT and self._cursor_scene_pos is not None:
            self._hover_handle = self._hit_test_handle(self._cursor_scene_pos)
            self._hover_idx = (
                self._selected_idx
                if self._hover_handle
                else self._hit_test_box(self._cursor_scene_pos)
            )
            self._update_cursor_for_hover()
        elif self._hover_idx >= 0 and not self.is_box_visible(self._hover_idx):
            self._hover_idx = -1
            self._hover_handle = None
            self._update_cursor_for_hover()

    def set_hidden_classes(self, labels: set[str] | list[str] | tuple[str, ...]) -> None:
        """设置按类别隐藏的集合；若当前选中框因此不可见，保持选中索引但不再绘制句柄。"""
        cleaned = {str(lbl).strip() for lbl in labels if str(lbl).strip()}
        if cleaned == self._hidden_classes:
            return
        self._hidden_classes = cleaned
        self._refresh_hover_after_visibility_change()
        self.viewport().update()

    def hidden_box_indices(self) -> set[int]:
        """返回当前图按单框隐藏的索引集合副本。"""
        return set(self._hidden_box_indices)

    def set_hidden_box_indices(self, indices: set[int] | list[int] | tuple[int, ...]) -> None:
        """设置当前图的单框隐藏索引集合（纯视图过滤，不改动底层框列表）。"""
        cleaned = {int(i) for i in indices if 0 <= int(i) < len(self._boxes)}
        if cleaned == self._hidden_box_indices:
            return
        self._hidden_box_indices = cleaned
        self._refresh_hover_after_visibility_change()
        self.viewport().update()

    def hovered_visible_box_index(self) -> int:
        """返回画布内鼠标当前指向的最顶层可见目标框索引；光标未在画布或未命中时返回 `-1`。"""
        if self._hover_idx >= 0 and self.is_box_visible(self._hover_idx):
            return self._hover_idx
        if self._cursor_scene_pos is None:
            return -1
        return self._hit_test_box(self._cursor_scene_pos)

    def locked_box_indices(self) -> set[int]:
        """返回当前图已锁定（禁止拖拽与改尺寸）的框索引集合副本。"""
        return set(self._locked_box_indices)

    def set_locked_box_indices(self, indices: set[int] | list[int] | tuple[int, ...]) -> None:
        """设置当前图的单框锁定索引集合；锁定框仍可点选查看但禁止拖拽移动或拖手柄缩放。"""
        cleaned = {int(i) for i in indices if 0 <= int(i) < len(self._boxes)}
        if cleaned == self._locked_box_indices:
            return
        self._locked_box_indices = cleaned
        if self._dragging_box_idx in cleaned:
            self._reset_edit_drag_state()
        if self._hover_idx in cleaned:
            self._hover_handle = None
            self._update_cursor_for_hover()
        self.viewport().update()

    def is_box_visible(self, idx: int) -> bool:
        """判断指定索引目标框当前在画布上是否可见（未单框隐藏、类别未隐藏且满足置信度下限）。"""
        if not (0 <= idx < len(self._boxes)):
            return False
        if idx in self._hidden_box_indices:
            return False
        box = self._boxes[idx]
        if box.label in self._hidden_classes:
            return False
        if (
            self._min_confidence_threshold > 0.0
            and box.score is not None
            and box.score < self._min_confidence_threshold
        ):
            return False
        return True

    def is_box_locked(self, idx: int) -> bool:
        """判断指定索引目标框是否已锁定。"""
        return 0 <= idx < len(self._boxes) and idx in self._locked_box_indices

    def min_confidence(self) -> float:
        """返回当前 AI 预标注置信度下限阈值（`0.0 ~ 0.99`；`0.0` 表示不过滤）。"""
        return self._min_confidence_threshold

    def set_min_confidence(self, threshold: float) -> None:
        """设置 AI 预标注置信度过滤下限（仅隐藏低于阈值且带 `score` 的框，不影响人工框）。"""
        clamped = max(0.0, min(0.99, round(float(threshold), 3)))
        if abs(clamped - self._min_confidence_threshold) < 1e-6:
            return
        self._min_confidence_threshold = clamped
        if self._hover_idx >= 0 and not self.is_box_visible(self._hover_idx):
            self._hover_idx = -1
            self._hover_handle = None
        self.viewport().update()

    def onion_skin_visible(self) -> bool:
        """返回上一帧“洋葱皮”淡色参考框叠层的显隐状态。"""
        return self._onion_skin_visible

    def set_onion_skin_visible(self, visible: bool) -> None:
        """切换是否绘制上一帧映射框的淡色虚影参考层。"""
        flag = bool(visible)
        if flag == self._onion_skin_visible:
            return
        self._onion_skin_visible = flag
        self.viewport().update()

    def set_onion_skin_boxes(self, boxes: list[RectAnnotation]) -> None:
        """更新上一帧映射后的参考框列表（纯视觉参照，不参与命中测试与保存）。"""
        self._onion_skin_boxes = [b.clone() for b in boxes]
        if self._onion_skin_visible:
            self.viewport().update()

    def loupe_enabled(self) -> bool:
        """返回光标局部放大镜开关状态。"""
        return self._loupe_enabled

    def set_loupe_enabled(self, enabled: bool) -> None:
        """切换是否开启光标局部像素放大镜（快捷键 M）。"""
        flag = bool(enabled)
        if flag == self._loupe_enabled:
            return
        self._loupe_enabled = flag
        self.viewport().update()

    def loupe_zoom(self) -> float:
        """返回局部放大镜基础放大倍率（范围 `2.0 ~ 12.0`）。"""
        return self._loupe_zoom

    def set_loupe_zoom(self, zoom: float) -> None:
        """设置局部放大镜基础放大倍率（自动夹紧在 `2.0 ~ 12.0`）。"""
        clamped = max(2.0, min(12.0, round(float(zoom), 2)))
        if abs(clamped - self._loupe_zoom) < 1e-6:
            return
        self._loupe_zoom = clamped
        if self._loupe_enabled:
            self.viewport().update()

    def box_opacity(self) -> tuple[int, int]:
        """返回当前目标框 `(填充不透明度%, 描边不透明度%)`。"""
        return self._box_fill_opacity, self._box_stroke_opacity

    def set_box_opacity(self, *, fill: int | None = None, stroke: int | None = None) -> None:
        """实时调整目标框填充与描边不透明度（`fill=0` 为纯描边模式）；无变化时不触发重绘。"""
        next_fill, next_stroke = clamp_box_opacity(
            self._box_fill_opacity if fill is None else fill,
            self._box_stroke_opacity if stroke is None else stroke,
        )
        if (next_fill, next_stroke) == (self._box_fill_opacity, self._box_stroke_opacity):
            return
        self._box_fill_opacity = next_fill
        self._box_stroke_opacity = next_stroke
        self.viewport().update()

    def reset_box_opacity(self) -> None:
        """恢复目标框默认填充与描边不透明度。"""
        self.set_box_opacity(fill=DEFAULT_BOX_FILL_OPACITY, stroke=DEFAULT_BOX_STROKE_OPACITY)

    def view_enhancement_enabled(self) -> bool:
        """返回当前是否开启暗部/对比度临时视图增强。"""
        return self._view_enhance_enabled

    def view_enhancement_params(self) -> tuple[int, float, float]:
        """返回当前视图增强参数 `(brightness, contrast, gamma)`。"""
        return (
            self._view_enhance_brightness,
            self._view_enhance_contrast,
            self._view_enhance_gamma,
        )

    def set_view_enhancement(
        self,
        enabled: bool,
        *,
        brightness: int | None = None,
        contrast: float | None = None,
        gamma: float | None = None,
    ) -> None:
        """更新画布临时视图增强开关与参数并实时刷新显示像素（不改动原图缓存与磁盘文件）。"""
        self._view_enhance_enabled = bool(enabled)
        if brightness is not None:
            self._view_enhance_brightness = max(-100, min(100, int(brightness)))
        if contrast is not None:
            self._view_enhance_contrast = max(0.2, min(3.0, float(contrast)))
        if gamma is not None:
            self._view_enhance_gamma = max(0.2, min(4.0, float(gamma)))
        self._refresh_displayed_pixmap()

    def reset_view_enhancement(self, *, disable: bool = False) -> None:
        """将临时视图增强参数重置为默认暗部提亮预设；`disable=True` 时一并关闭增强。"""
        self._view_enhance_brightness = self.DEFAULT_ENHANCE_BRIGHTNESS
        self._view_enhance_contrast = self.DEFAULT_ENHANCE_CONTRAST
        self._view_enhance_gamma = self.DEFAULT_ENHANCE_GAMMA
        if disable:
            self._view_enhance_enabled = False
        self._refresh_displayed_pixmap()

    def _refresh_displayed_pixmap(self) -> None:
        if self._source_pixmap.isNull():
            return
        if self._view_enhance_enabled:
            displayed = apply_view_enhancement(
                self._source_pixmap,
                brightness=self._view_enhance_brightness,
                contrast=self._view_enhance_contrast,
                gamma=self._view_enhance_gamma,
            )
        else:
            displayed = self._source_pixmap
        self._pixmap_item.setPixmap(displayed)
        self.viewport().update()

    def audit_overlays_visible(self) -> bool:
        """返回当前模型反查预测幽灵框叠层的显示开关状态。"""
        return self._audit_overlays_visible

    def set_audit_overlays(
        self,
        overlays: list[tuple[tuple[float, float, float, float], str, str]],
        *,
        flagged_gt: dict[int, str] | None = None,
        visible: bool | None = None,
    ) -> None:
        """设置当前图片的非破坏性模型预测幽灵参考框与异常人工框预警标记（绝不修改标注数据）。"""
        self._audit_overlays = [
            ((float(r[0]), float(r[1]), float(r[2]), float(r[3])), str(tag), str(kind))
            for r, tag, kind in overlays
        ]
        self._audit_flagged_gt = {int(k): str(v) for k, v in (flagged_gt or {}).items()}
        if visible is not None:
            self._audit_overlays_visible = bool(visible)
        self.viewport().update()

    def set_audit_overlays_visible(self, visible: bool) -> None:
        """切换画布上模型反查预测幽灵参考框的显隐状态。"""
        flag = bool(visible)
        if flag == self._audit_overlays_visible:
            return
        self._audit_overlays_visible = flag
        self.viewport().update()

    def clear_audit_overlays(self) -> None:
        """清空当前画布的模型反查预测幽灵参考框与异常标记。"""
        if not self._audit_overlays and not self._audit_flagged_gt:
            return
        self._audit_overlays.clear()
        self._audit_flagged_gt.clear()
        self.viewport().update()

    def show_hud_message(
        self,
        text: str,
        *,
        color: str = "#0969da",
        duration_ms: int = 1600,
    ) -> None:
        """在画布顶部中央展示轻量悬浮胶囊提示；传入空文本可立即关闭。"""
        clean = (text or "").strip()
        self._hud_message = clean
        self._hud_accent = QColor(color)
        if clean:
            self._hud_timer.start(max(300, int(duration_ms)))
        else:
            self._hud_timer.stop()
        self.viewport().update()

    def _clear_hud_message(self) -> None:
        if self._hud_message:
            self._hud_message = ""
            self.viewport().update()

    def set_space_pressed(self, pressed: bool) -> None:
        """由工作台或画布同步空格键按住状态，支持任意焦点位置按住空格拖动画布。"""
        flag = bool(pressed)
        if flag == self._space_pressed:
            return
        self._space_pressed = flag
        if not flag and self._panning and self._pan_trigger == "space":
            self._stop_pan()
        self._update_cursor_for_hover()

    def set_mode(self, mode: str) -> None:
        """在编辑（`edit`）、画框（`draw`）、SAM 点选（`sam_point`）与抓手（`pan`）模式间切换。"""
        if mode == self.MODE_DRAW:
            normalized = self.MODE_DRAW
        elif mode == self.MODE_SAM_POINT:
            normalized = self.MODE_SAM_POINT
        elif mode == self.MODE_PAN:
            normalized = self.MODE_PAN
        else:
            normalized = self.MODE_EDIT
        changed = normalized != self._mode
        if not changed:
            # 已处于目标模式时保持幂等，不打断正在进行的画框首点或 SAM 点选草稿
            return
        had_sam = self.has_sam_prompt()
        self._mode = normalized
        self._cancel_transient_interactions()
        self._update_cursor_for_hover()
        self.viewport().update()
        if had_sam:
            self.sam_points_changed.emit([])
        self.mode_changed.emit(self._mode)

    def cancel_active_draft(self) -> bool:
        """取消当前未落地的画框草稿、SAM 点选草稿或框编辑拖拽；存在活跃草稿时返回 `True`。"""
        had_sam = self.has_sam_prompt() or self._sam_predicting
        had_active = (
            self._draw_state != "idle"
            or self._edit_action != "none"
            or self._panning
            or had_sam
        )
        if not had_active:
            return False
        self._cancel_transient_interactions()
        self._update_cursor_for_hover()
        self.viewport().update()
        if had_sam:
            self.sam_points_changed.emit([])
        return True

    def set_image(
        self,
        pixmap: QPixmap,
        width: int = 0,
        height: int = 0,
        *,
        auto_fit: bool = True,
    ) -> None:
        """加载新图像像素并重置瞬态交互；`auto_fit=True` 时自适应居中显示。"""
        self._cancel_transient_interactions()
        self._zoom_anchor_cache = None
        self._boxes = []
        self._hidden_box_indices.clear()
        self._locked_box_indices.clear()
        self._onion_skin_boxes.clear()
        self._selected_idx = -1
        self._selected_indices.clear()
        self._hover_idx = -1
        self._hover_handle = None
        self._audit_overlays.clear()
        self._audit_flagged_gt.clear()

        if pixmap.isNull():
            self.clear_image()
            return

        self._source_pixmap = pixmap
        self._refresh_displayed_pixmap()
        self._image_width = int(width or pixmap.width())
        self._image_height = int(height or pixmap.height())
        self._update_scene_bounds(self._logical_scale())
        if auto_fit:
            self.fit_to_window()
            self._pending_fit = self.viewport().width() <= 20 or self.viewport().height() <= 20
        else:
            self._pending_fit = False
        self._update_cursor_for_hover()
        self.viewport().update()

    def clear_image(self) -> None:
        """清空当前画布图像与全部矩形框。"""
        self._cancel_transient_interactions()
        self._zoom_anchor_cache = None
        self._cached_center_scene = None
        self._hud_timer.stop()
        self._hud_message = ""
        self._source_pixmap = QPixmap()
        self._pixmap_item.setPixmap(QPixmap())
        self._image_width = 0
        self._image_height = 0
        self._boxes = []
        self._hidden_box_indices.clear()
        self._locked_box_indices.clear()
        self._onion_skin_boxes.clear()
        self._selected_idx = -1
        self._selected_indices.clear()
        self._hover_idx = -1
        self._hover_handle = None
        self._audit_overlays.clear()
        self._audit_flagged_gt.clear()
        self._fit_mode = True
        self._pending_fit = False
        self._scene.setSceneRect(0, 0, 1, 1)
        self.resetTransform()
        self._update_pixmap_transform_mode(1.0)
        self.zoom_changed.emit(1.0)
        self.viewport().update()

    def set_boxes(
        self,
        boxes: list[RectAnnotation],
        selected_index: int = -1,
        *,
        selected_indices: list[int] | set[int] | None = None,
    ) -> None:
        """整体刷新画布显示的矩形框列表并同步选中状态（不触发 `selection_changed`）。"""
        self._cancel_transient_interactions()
        self._boxes = [b.clone() for b in boxes]
        box_count = len(self._boxes)
        self._hidden_box_indices = {i for i in self._hidden_box_indices if 0 <= i < box_count}
        self._locked_box_indices = {i for i in self._locked_box_indices if 0 <= i < box_count}
        if selected_indices is not None:
            valid = {int(i) for i in selected_indices if 0 <= int(i) < box_count}
            self._selected_indices = valid
            if 0 <= selected_index < box_count and selected_index in valid:
                self._selected_idx = selected_index
            elif valid:
                self._selected_idx = max(valid)
            else:
                self._selected_idx = -1
        elif 0 <= selected_index < box_count:
            self._selected_idx = selected_index
            self._selected_indices = {selected_index}
        else:
            self._selected_idx = -1
            self._selected_indices = set()
        self._hover_idx = -1
        self._hover_handle = None
        self.viewport().update()

    def selected_indices(self) -> list[int]:
        """返回当前全部选中框的升序索引列表（空列表表示未选中）。"""
        return sorted(i for i in self._selected_indices if 0 <= i < len(self._boxes))

    def select_boxes(
        self,
        indices: list[int] | set[int] | tuple[int, ...],
        *,
        primary: int = -1,
        emit_signal: bool = True,
    ) -> None:
        """设置多选框索引集合，同步更新主选中框 `_selected_idx` 并按需发射变更信号。"""
        valid = {int(i) for i in indices if 0 <= int(i) < len(self._boxes)}
        if 0 <= primary < len(self._boxes) and primary in valid:
            next_primary = primary
        elif valid:
            next_primary = max(valid)
        else:
            next_primary = -1
        if valid == self._selected_indices and next_primary == self._selected_idx:
            return
        self._selected_indices = valid
        self._selected_idx = next_primary
        self.viewport().update()
        if emit_signal:
            self.selection_changed.emit(self._selected_idx)
            self.multi_selection_changed.emit(sorted(self._selected_indices))

    def select_box(self, idx: int, *, emit_signal: bool = True) -> None:
        """单选指定索引的矩形框（越界或 `< 0` 则清除全部选中）。"""
        target = idx if 0 <= idx < len(self._boxes) else -1
        target_set = {target} if target >= 0 else set()
        if target == self._selected_idx and target_set == self._selected_indices:
            return
        self._selected_idx = target
        self._selected_indices = target_set
        self.viewport().update()
        if emit_signal:
            self.selection_changed.emit(self._selected_idx)
            self.multi_selection_changed.emit(sorted(self._selected_indices))

    # ------------------------------------------------------------------
    # 精准锚点缩放、动态边界与视口状态管理
    # ------------------------------------------------------------------
    def _map_view_to_scene_f(self, view_pos: QPointF) -> QPointF:
        inv, ok = self.viewportTransform().inverted()
        if ok:
            return inv.map(QPointF(view_pos))
        return self.mapToScene(QPoint(round(view_pos.x()), round(view_pos.y())))

    def _get_view_center_scene(self) -> QPointF:
        return self._map_view_to_scene_f(
            QPointF(self.viewport().width() / 2.0, self.viewport().height() / 2.0)
        )

    def _update_scene_bounds(self, logical_scale: float | None = None) -> None:
        """按当前逻辑缩放与视口尺寸动态计算充裕的场景留白，保证图像四角皆可居中查看。"""
        if self._image_width <= 0 or self._image_height <= 0:
            self._scene.setSceneRect(0, 0, 1, 1)
            return
        s = max(
            logical_scale if logical_scale is not None else self._logical_scale(),
            self.MIN_ZOOM / self._display_dpr(),
        )
        vw_scene = max(1.0, float(self.viewport().width())) / s
        vh_scene = max(1.0, float(self.viewport().height())) / s
        pad_x = max(vw_scene, float(self._image_width) * 0.6, 200.0)
        pad_y = max(vh_scene, float(self._image_height) * 0.6, 200.0)
        self._scene.setSceneRect(
            -pad_x,
            -pad_y,
            float(self._image_width) + pad_x * 2.0,
            float(self._image_height) + pad_y * 2.0,
        )

    def _set_view_center(self, scene_pt: QPointF, *, clamp: bool = True) -> QPointF:
        """将视口中心移动至指定场景坐标；开启软边界时限制在图像范围内防止拖丢，返回实际中心。"""
        if clamp and self._image_width > 0 and self._image_height > 0:
            target = QPointF(
                max(0.0, min(float(self._image_width), scene_pt.x())),
                max(0.0, min(float(self._image_height), scene_pt.y())),
            )
        else:
            target = QPointF(scene_pt)
        self._cached_center_scene = QPointF(target)
        self.centerOn(target)
        return target

    def _update_pixmap_transform_mode(self, scale: float) -> None:
        """低倍率平滑抗锯齿，高倍率（≥ 200%）自动切换最近邻锐利像素边界。"""
        use_smooth = scale < self.PIXEL_SHARP_ZOOM
        mode = (
            Qt.TransformationMode.SmoothTransformation
            if use_smooth
            else Qt.TransformationMode.FastTransformation
        )
        if self._pixmap_item.transformationMode() != mode:
            self._pixmap_item.setTransformationMode(mode)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, use_smooth)

    def _calc_fit_scale(self) -> float:
        """计算适应窗口时的物理像素缩放倍率（策略 A：填满画布并如实反映物理倍率）。"""
        if self._image_width <= 0 or self._image_height <= 0:
            return 1.0
        vw = max(1, self.viewport().width() - self.FIT_MARGIN_PX)
        vh = max(1, self.viewport().height() - self.FIT_MARGIN_PX)
        logical_s = min(vw / float(self._image_width), vh / float(self._image_height))
        display_zoom = logical_s * self._display_dpr()
        return max(self.MIN_ZOOM, min(self.MAX_ZOOM, display_zoom))

    def _default_zoom_anchor_view(self) -> QPointF:
        """按钮/快捷键缩放的默认锚点：有可见选中框时优先以该框为中心，否则以当前视口中心为准。"""
        vp_center = QPointF(self.viewport().width() / 2.0, self.viewport().height() / 2.0)
        if not (0 <= self._selected_idx < len(self._boxes)):
            return vp_center
        b = self._boxes[self._selected_idx]
        tl = self._map_view_to_scene_f(QPointF(0.0, 0.0))
        br = self._map_view_to_scene_f(
            QPointF(float(self.viewport().width()), float(self.viewport().height()))
        )
        vis_rect = QRectF(tl, br).normalized()
        box_rect = QRectF(b.x1, b.y1, max(1.0, b.width), max(1.0, b.height))
        if vis_rect.intersects(box_rect):
            box_center = QPointF((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0)
            mapped = self.viewportTransform().map(box_center)
            return QPointF(
                max(0.0, min(float(self.viewport().width()), mapped.x())),
                max(0.0, min(float(self.viewport().height()), mapped.y())),
            )
        return vp_center

    def fit_to_window(self) -> None:
        """将当前图片按比例完整居中适配进可视视口，并同步发射物理像素缩放倍率。"""
        self._zoom_anchor_cache = None
        if self._image_width <= 0 or self._image_height <= 0:
            self._fit_mode = True
            self.resetTransform()
            self._update_pixmap_transform_mode(1.0)
            self.zoom_changed.emit(1.0)
            return
        display_zoom = self._calc_fit_scale()
        logical_s = display_zoom / self._display_dpr()
        self._fit_mode = True
        self.setTransform(QTransform.fromScale(logical_s, logical_s))
        self._update_pixmap_transform_mode(display_zoom)
        self._update_scene_bounds(logical_s)
        self._set_view_center(QPointF(self._image_width / 2.0, self._image_height / 2.0), clamp=True)
        self.zoom_changed.emit(self.zoom_factor())
        self.viewport().update()

    def zoom_to(self, scale: float, anchor_view_pos: QPointF | None = None) -> None:
        """缩放到指定物理像素倍率并精确保持 `anchor_view_pos` 下的场景点位置不变。"""
        clamped = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(scale)))
        if self._image_width <= 0 or self._image_height <= 0:
            self._zoom_anchor_cache = None
            self._fit_mode = False
            self.setTransform(QTransform.fromScale(clamped, clamped))
            self._update_pixmap_transform_mode(clamped)
            self.zoom_changed.emit(self.zoom_factor())
            self.viewport().update()
            return

        anchor_vp = (
            QPointF(anchor_view_pos)
            if anchor_view_pos is not None
            else self._default_zoom_anchor_view()
        )
        # 连续在同一点缩放时复用初始浮点场景锚点，防止 QGraphicsView 整数滚动条舍入累积漂移
        if (
            self._zoom_anchor_cache is not None
            and (anchor_vp - self._zoom_anchor_cache[0]).manhattanLength() < 0.75
        ):
            anchor_scene = QPointF(self._zoom_anchor_cache[1])
        else:
            anchor_scene = self._map_view_to_scene_f(anchor_vp)

        logical_s = clamped / self._display_dpr()
        self._fit_mode = False
        self.setTransform(QTransform.fromScale(logical_s, logical_s))
        self._update_pixmap_transform_mode(clamped)
        self._update_scene_bounds(logical_s)

        vp_center = QPointF(self.viewport().width() / 2.0, self.viewport().height() / 2.0)
        offset_vp = anchor_vp - vp_center
        desired_center = QPointF(
            anchor_scene.x() - offset_vp.x() / logical_s,
            anchor_scene.y() - offset_vp.y() / logical_s,
        )
        actual_center = self._set_view_center(desired_center, clamp=True)
        if (actual_center - desired_center).manhattanLength() < 1e-3:
            self._zoom_anchor_cache = (QPointF(anchor_vp), QPointF(anchor_scene))
        else:
            self._zoom_anchor_cache = None
        self.zoom_changed.emit(self.zoom_factor())
        self.viewport().update()

    def set_zoom(self, scale: float, anchor_view_pos: QPointF | None = None) -> None:
        """设置绝对缩放倍率（自动裁剪至 `[MIN_ZOOM, MAX_ZOOM]` 并锚定焦点）。"""
        self.zoom_to(scale, anchor_view_pos=anchor_view_pos)

    def zoom_by(self, factor: float, anchor_view_pos: QPointF | None = None) -> None:
        """按相对倍率放大或缩小当前画布（默认锚定可见选中框或视口中心）。"""
        cur = self.zoom_factor()
        target = max(self.MIN_ZOOM, min(self.MAX_ZOOM, cur * float(factor)))
        if abs(target - cur) < 1e-6:
            return
        self.zoom_to(target, anchor_view_pos=anchor_view_pos)

    def get_view_state(self) -> tuple[float, QPointF, bool]:
        """导出当前缩放倍率、视口中心场景坐标及自适应标记，供切图保持视野使用。"""
        return self.zoom_factor(), self._get_view_center_scene(), self._fit_mode

    def restore_view_state(
        self,
        scale: float,
        center_scene: QPointF,
        fit_mode: bool = False,
    ) -> None:
        """恢复之前保存的物理缩放倍率与中心位置；若原处于自适应状态则按新图尺寸重新适配。"""
        self._zoom_anchor_cache = None
        if self._image_width <= 0 or self._image_height <= 0:
            return
        if fit_mode:
            self.fit_to_window()
            return
        clamped = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(scale)))
        logical_s = clamped / self._display_dpr()
        self._fit_mode = False
        self.setTransform(QTransform.fromScale(logical_s, logical_s))
        self._update_pixmap_transform_mode(clamped)
        self._update_scene_bounds(logical_s)
        self._set_view_center(center_scene, clamp=True)
        self.zoom_changed.emit(self.zoom_factor())
        self.viewport().update()

    def ensure_box_visible(self, idx: int) -> None:
        """若目标框中心落于当前视口安全区外，则平滑移至视口中央。"""
        if self._image_width <= 0 or not (0 <= idx < len(self._boxes)):
            return
        b = self._boxes[idx]
        bcx = (b.x1 + b.x2) / 2.0
        bcy = (b.y1 + b.y2) / 2.0
        tl = self._map_view_to_scene_f(QPointF(0.0, 0.0))
        br = self._map_view_to_scene_f(
            QPointF(float(self.viewport().width()), float(self.viewport().height()))
        )
        vis_w = max(1.0, br.x() - tl.x())
        vis_h = max(1.0, br.y() - tl.y())
        pad_x = vis_w * 0.15
        pad_y = vis_h * 0.15
        if (
            bcx < tl.x() + pad_x
            or bcx > br.x() - pad_x
            or bcy < tl.y() + pad_y
            or bcy > br.y() - pad_y
        ):
            self._zoom_anchor_cache = None
            self._fit_mode = False
            self._set_view_center(QPointF(bcx, bcy), clamp=True)
            self.viewport().update()

    def focus_box(self, idx: int) -> None:
        """将指定目标框放大并居中至当前视口（适合列表跳转或右键精准精修）。"""
        if self._image_width <= 0 or not (0 <= idx < len(self._boxes)):
            return
        self._zoom_anchor_cache = None
        b = self._boxes[idx]
        bw = max(8.0, b.width)
        bh = max(8.0, b.height)
        vw = max(1.0, float(self.viewport().width()))
        vh = max(1.0, float(self.viewport().height()))
        dpr = self._display_dpr()
        box_logical = min((vw * 0.55) / bw, (vh * 0.55) / bh)
        target_display = max(self._calc_fit_scale(), min(8.0, self.MAX_ZOOM, box_logical * dpr))
        logical_s = target_display / dpr
        self._fit_mode = False
        self.setTransform(QTransform.fromScale(logical_s, logical_s))
        self._update_pixmap_transform_mode(target_display)
        self._update_scene_bounds(logical_s)
        self._set_view_center(QPointF((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0), clamp=True)
        self.zoom_changed.emit(self.zoom_factor())
        self.viewport().update()

    # ------------------------------------------------------------------
    # 坐标与命中测试辅助
    # ------------------------------------------------------------------
    def _clamp_point(self, pt: QPointF) -> QPointF:
        if self._image_width <= 0 or self._image_height <= 0:
            return QPointF(max(0.0, pt.x()), max(0.0, pt.y()))
        return QPointF(
            max(0.0, min(float(self._image_width), pt.x())),
            max(0.0, min(float(self._image_height), pt.y())),
        )

    def _inv_scale(self) -> float:
        return 1.0 / max(self._logical_scale(), 1e-4)

    def _visible_handles_for_box(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> dict[str, QPointF]:
        """返回选中目标框可见绘制的四个角点控制柄（参考 X-AnyLabeling，仅保留四角圆点，去掉四边中点方块）。"""
        return {
            "nw": QPointF(x1, y1),
            "ne": QPointF(x2, y1),
            "se": QPointF(x2, y2),
            "sw": QPointF(x1, y2),
        }

    def _hit_test_handle(self, scene_pos: QPointF) -> str | None:
        """检测编辑态单选框的手柄命中：优先命中四角圆点，其次支持直接拖拽四条边微调单边尺寸。"""
        if (
            self._mode != self.MODE_EDIT
            or len(self._selected_indices) > 1
            or not (0 <= self._selected_idx < len(self._boxes))
            or not self.is_box_visible(self._selected_idx)
            or self.is_box_locked(self._selected_idx)
        ):
            return None
        b = self._boxes[self._selected_idx]
        scale = max(self._logical_scale(), 1e-4)
        inv = self._inv_scale()
        sw = b.width * scale
        sh = b.height * scale
        min_dim_px = min(sw, sh)

        # 1) 四角圆点优先命中，保证斜角缩放与小框调角始终灵敏
        corner_tol = (5.5 if min_dim_px < 22.0 else 7.5) * inv
        best_name: str | None = None
        best_dist_sq = corner_tol * corner_tol
        for name, hpt in self._visible_handles_for_box(b.x1, b.y1, b.x2, b.y2).items():
            dx = scene_pos.x() - hpt.x()
            dy = scene_pos.y() - hpt.y()
            d2 = dx * dx + dy * dy
            if d2 <= best_dist_sq:
                best_dist_sq = d2
                best_name = name
        if best_name is not None:
            return best_name

        # 2) 无边中点方块的情况下，仍支持直接悬停/拖拽四条边微调单边（极小框保留内部整框拖动热区）
        edge_tol = 3.5 * inv
        px, py = scene_pos.x(), scene_pos.y()
        best_edge: str | None = None
        best_edge_dist = edge_tol
        if sh >= 24.0 and sw >= 20.0 and b.x1 <= px <= b.x2:
            dn = abs(py - b.y1)
            if dn <= best_edge_dist:
                best_edge_dist = dn
                best_edge = "n"
            ds = abs(py - b.y2)
            if ds <= best_edge_dist:
                best_edge_dist = ds
                best_edge = "s"
        if sw >= 24.0 and sh >= 20.0 and b.y1 <= py <= b.y2:
            dw = abs(px - b.x1)
            if dw <= best_edge_dist:
                best_edge_dist = dw
                best_edge = "w"
            de = abs(px - b.x2)
            if de <= best_edge_dist:
                best_edge_dist = de
                best_edge = "e"
        return best_edge

    def _hit_test_box(self, scene_pos: QPointF) -> int:
        """命中检测：优先选中包含该点的面积最小框，避免大目标框遮死内部小目标框。"""
        pad = 4.0 * self._inv_scale()
        best_idx = -1
        best_area = float("inf")
        px, py = scene_pos.x(), scene_pos.y()
        for idx, b in enumerate(self._boxes):
            if not self.is_box_visible(idx):
                continue
            if (b.x1 - pad) <= px <= (b.x2 + pad) and (b.y1 - pad) <= py <= (b.y2 + pad):
                area = b.area
                if area < best_area:
                    best_area = area
                    best_idx = idx
        return best_idx

    def _reset_edit_drag_state(self) -> None:
        self._edit_action = "none"
        self._dragging_box_idx = -1
        self._dragging_handle = None
        self._drag_origin_rect = None
        self._drag_preview_rect = None
        self._multi_drag_origins.clear()
        self._multi_drag_previews.clear()
        self._multi_click_candidate = -1
        self._marquee_additive = False

    def _start_pan(self, view_pos: QPointF, trigger: str) -> None:
        self._zoom_anchor_cache = None
        self._panning = True
        self._pan_trigger = trigger
        self._pan_start_view_pos = QPointF(view_pos)
        self._pan_start_center_scene = self._get_view_center_scene()
        self._fit_mode = False
        self._update_cursor_for_hover()

    def _update_pan(self, view_pos: QPointF) -> None:
        scale = max(self._logical_scale(), 1e-4)
        delta_vp = QPointF(view_pos) - self._pan_start_view_pos
        target_center = QPointF(
            self._pan_start_center_scene.x() - delta_vp.x() / scale,
            self._pan_start_center_scene.y() - delta_vp.y() / scale,
        )
        self._set_view_center(target_center, clamp=True)

    def _stop_pan(self) -> None:
        self._panning = False
        self._pan_trigger = ""

    def _stop_edge_scroll(self) -> None:
        if self._edge_scroll_timer.isActive():
            self._edge_scroll_timer.stop()

    def _update_edge_scroll_state(self, view_pos: QPointF) -> None:
        self._last_cursor_view_pos = QPointF(view_pos)
        should_run = (
            (self._mode == self.MODE_DRAW and self._draw_state == "pressing" and self._draw_dragged)
            or (
                self._mode == self.MODE_EDIT
                and self._edit_action in ("dragging_handle", "moving_box")
            )
        )
        if not should_run:
            self._stop_edge_scroll()
            return
        vw = float(self.viewport().width())
        vh = float(self.viewport().height())
        m = self.EDGE_SCROLL_MARGIN_PX
        near_edge = (
            view_pos.x() < m
            or view_pos.x() > (vw - m)
            or view_pos.y() < m
            or view_pos.y() > (vh - m)
        )
        if near_edge and not self._edge_scroll_timer.isActive():
            self._edge_scroll_timer.start()
        elif not near_edge and self._edge_scroll_timer.isActive():
            self._edge_scroll_timer.stop()

    def _on_edge_scroll_tick(self) -> None:
        """拖框或调框接近视口边缘时平滑滚屏，支持高倍放大下顺畅跨屏精修。"""
        if self._last_cursor_view_pos is None or self._image_width <= 0:
            self._stop_edge_scroll()
            return
        is_draw_drag = (
            self._mode == self.MODE_DRAW and self._draw_state == "pressing" and self._draw_dragged
        )
        is_edit_drag = (
            self._mode == self.MODE_EDIT and self._edit_action in ("dragging_handle", "moving_box")
        )
        if not (is_draw_drag or is_edit_drag):
            self._stop_edge_scroll()
            return

        vp = self._last_cursor_view_pos
        vw = float(self.viewport().width())
        vh = float(self.viewport().height())
        m = self.EDGE_SCROLL_MARGIN_PX
        vx = 0.0
        vy = 0.0
        if vp.x() < m:
            vx = -max(3.0, min(16.0, (m - vp.x()) * 0.5))
        elif vp.x() > vw - m:
            vx = max(3.0, min(16.0, (vp.x() - (vw - m)) * 0.5))
        if vp.y() < m:
            vy = -max(3.0, min(16.0, (m - vp.y()) * 0.5))
        elif vp.y() > vh - m:
            vy = max(3.0, min(16.0, (vp.y() - (vh - m)) * 0.5))
        if vx == 0.0 and vy == 0.0:
            self._stop_edge_scroll()
            return

        scale = max(self._logical_scale(), 1e-4)
        cur_center = self._get_view_center_scene()
        self._zoom_anchor_cache = None
        self._fit_mode = False
        self._set_view_center(
            QPointF(cur_center.x() + vx / scale, cur_center.y() + vy / scale),
            clamp=True,
        )
        scene_pos = self._map_view_to_scene_f(vp)
        self._cursor_scene_pos = scene_pos
        self._emit_cursor_coords(scene_pos)
        if is_draw_drag:
            self._draw_current = self._clamp_point(scene_pos)
        elif self._drag_origin_rect is not None:
            if self._edit_action == "dragging_handle" and self._dragging_handle is not None:
                self._drag_preview_rect = self._compute_resized_rect(
                    self._drag_origin_rect, self._dragging_handle, scene_pos
                )
            else:
                self._drag_preview_rect = self._compute_moved_rect(
                    self._drag_origin_rect, scene_pos - self._drag_start_scene
                )
        self.viewport().update()

    def _cancel_transient_interactions(self) -> None:
        self._stop_edge_scroll()
        self._stop_pan()
        self._right_press_view_pos = None
        self._right_dragged = False
        self._draw_state = "idle"
        self._draw_dragged = False
        self._sam_points.clear()
        self._sam_preview_rect = None
        self._sam_preview_contours = []
        self._sam_predicting = False
        self._sam_hover_rect = None
        self._sam_hover_contours = []
        self._reset_edit_drag_state()

    def _update_cursor_for_hover(self) -> None:
        if self._panning:
            self.viewport().setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            return
        if self._space_pressed or self._mode == self.MODE_PAN:
            self.viewport().setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            return
        if self._mode in (self.MODE_DRAW, self.MODE_SAM_POINT):
            self.viewport().setCursor(QCursor(Qt.CursorShape.CrossCursor))
            return
        if self._hover_handle and self._hover_handle in HANDLE_CURSORS:
            self.viewport().setCursor(QCursor(HANDLE_CURSORS[self._hover_handle]))
            return
        if self._hover_idx >= 0:
            if self.is_box_locked(self._hover_idx):
                self.viewport().setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            else:
                self.viewport().setCursor(QCursor(Qt.CursorShape.SizeAllCursor))
            return
        self.viewport().setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    def _emit_cursor_coords(self, scene_pos: QPointF) -> None:
        if self._image_width > 0 and self._image_height > 0:
            ix, iy = int(scene_pos.x()), int(scene_pos.y())
            if 0 <= ix < self._image_width and 0 <= iy < self._image_height:
                self.cursor_pos_changed.emit(ix, iy)
            else:
                self.cursor_pos_changed.emit(-1, -1)

    def _compute_resized_rect(
        self,
        origin: tuple[float, float, float, float],
        handle: str,
        scene_pos: QPointF,
    ) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = origin
        pt = self._clamp_point(scene_pos)
        if "w" in handle:
            x1 = pt.x()
        if "e" in handle:
            x2 = pt.x()
        if "n" in handle:
            y1 = pt.y()
        if "s" in handle:
            y2 = pt.y()
        lx, rx = (x1, x2) if x1 <= x2 else (x2, x1)
        ty, by = (y1, y2) if y1 <= y2 else (y2, y1)
        return lx, ty, rx, by

    def _compute_moved_rect(
        self,
        origin: tuple[float, float, float, float],
        delta: QPointF,
    ) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = origin
        bw = x2 - x1
        bh = y2 - y1
        nx1 = x1 + delta.x()
        ny1 = y1 + delta.y()
        if self._image_width > 0:
            nx1 = max(0.0, min(float(self._image_width) - bw, nx1))
        if self._image_height > 0:
            ny1 = max(0.0, min(float(self._image_height) - bh, ny1))
        return nx1, ny1, nx1 + bw, ny1 + bh

    def _compute_multi_moved_rects(
        self,
        origins: dict[int, tuple[float, float, float, float]],
        delta: QPointF,
    ) -> dict[int, tuple[float, float, float, float]]:
        """将多选框整组按同一位移平移并整体夹紧在图像边界内，保持各框相对位置不变。"""
        if not origins:
            return {}
        min_x = min(r[0] for r in origins.values())
        min_y = min(r[1] for r in origins.values())
        max_x = max(r[2] for r in origins.values())
        max_y = max(r[3] for r in origins.values())
        dx = float(delta.x())
        dy = float(delta.y())
        if self._image_width > 0:
            dx = max(-min_x, min(float(self._image_width) - max_x, dx))
        else:
            dx = max(-min_x, dx)
        if self._image_height > 0:
            dy = max(-min_y, min(float(self._image_height) - max_y, dy))
        else:
            dy = max(-min_y, dy)
        return {
            idx: (r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy)
            for idx, r in origins.items()
        }

    def _emit_drawn_box_if_valid(self, p1: QPointF, p2: QPointF) -> None:
        x1, x2 = sorted((p1.x(), p2.x()))
        y1, y2 = sorted((p1.y(), p2.y()))
        if (x2 - x1) >= self.MIN_BOX_SIZE_PX and (y2 - y1) >= self.MIN_BOX_SIZE_PX:
            self.box_drawn.emit(x1, y1, x2, y2)

    # ------------------------------------------------------------------
    # Qt 事件处理
    # ------------------------------------------------------------------
    def resizeEvent(self, event: QResizeEvent) -> None:  # type: ignore[override]
        self._zoom_anchor_cache = None
        old_center = (
            QPointF(self._cached_center_scene)
            if self._cached_center_scene is not None
            else self._get_view_center_scene()
        )
        super().resizeEvent(event)
        if self._image_width <= 0 or self._image_height <= 0:
            return
        if (self._pending_fit or self._fit_mode) and (
            self.viewport().width() > 20 and self.viewport().height() > 20
        ):
            self._pending_fit = False
            self.fit_to_window()
        else:
            self._update_scene_bounds(self._logical_scale())
            self._set_view_center(old_center, clamp=True)
            self.zoom_changed.emit(self.zoom_factor())

    def focusOutEvent(self, event: QFocusEvent) -> None:  # type: ignore[override]
        # 失焦时自动复位空格按住态并停止拖拽按压，防止切窗后粘滞
        self.set_space_pressed(False)
        self._stop_edge_scroll()
        if self._panning:
            self._stop_pan()
            self._update_cursor_for_hover()
        super().focusOutEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # type: ignore[override]
        if self._image_width <= 0:
            super().wheelEvent(event)
            return
        angle_y = event.angleDelta().y()
        if angle_y == 0:
            angle_y = event.angleDelta().x()
        if angle_y != 0:
            steps = float(angle_y) / 120.0
        else:
            pixel_y = event.pixelDelta().y() or event.pixelDelta().x()
            if pixel_y == 0:
                return
            steps = float(pixel_y) / 60.0
        factor = max(0.5, min(2.0, 1.18**steps))
        anchor_vp = QPointF(event.position())
        self.zoom_by(factor, anchor_view_pos=anchor_vp)
        scene_pos = self._map_view_to_scene_f(anchor_vp)
        self._cursor_scene_pos = scene_pos
        self._emit_cursor_coords(scene_pos)
        if self._draw_state in ("pressing", "waiting_second"):
            self._draw_current = self._clamp_point(scene_pos)
            self.viewport().update()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.set_space_pressed(True)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            if (
                self._draw_state != "idle"
                or self._edit_action != "none"
                or self.has_sam_prompt()
                or self._sam_predicting
            ):
                self.cancel_active_draft()
                event.accept()
                return
            if self._mode != self.MODE_EDIT:
                self.set_mode(self.MODE_EDIT)
                event.accept()
                return
        if (
            self._mode == self.MODE_SAM_POINT
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and self._sam_preview_rect is not None
        ):
            self.sam_prompt_commit_requested.emit()
            event.accept()
            return
        if (
            self._mode == self.MODE_SAM_POINT
            and event.key() == Qt.Key.Key_Backspace
            and self._sam_points
        ):
            self.undo_last_sam_point()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.set_space_pressed(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self._image_width <= 0:
            super().mousePressEvent(event)
            return

        btn = event.button()
        view_pos = QPointF(event.position())
        self._last_cursor_view_pos = view_pos

        # 1) 中键或 Space+左键：全模式立即启动抓手平移（保留两点画框已定第一点）
        if btn == Qt.MouseButton.MiddleButton or (
            btn == Qt.MouseButton.LeftButton and self._space_pressed
        ):
            trigger = "middle" if btn == Qt.MouseButton.MiddleButton else "space"
            self._start_pan(view_pos, trigger)
            event.accept()
            return

        # 2) 右键：按下先记录起点，拖动 ≥4px 平移画布；轻点松手取消草稿或弹菜单
        if btn == Qt.MouseButton.RightButton:
            self._right_press_view_pos = view_pos
            self._right_press_global_pos = event.globalPosition().toPoint()
            self._right_dragged = False
            event.accept()
            return

        if btn != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        # 3) 抓手模式：左键直接拖动画布
        if self._mode == self.MODE_PAN:
            self._start_pan(view_pos, "pan_mode")
            event.accept()
            return

        scene_pos = self._map_view_to_scene_f(view_pos)

        # 4) 画框模式：支持按住拖框 + 单击两点画框
        if self._mode == self.MODE_DRAW:
            clamped = self._clamp_point(scene_pos)
            if self._draw_state == "waiting_second":
                start_pt = self._draw_start
                self._draw_state = "idle"
                self._draw_dragged = False
                self._stop_edge_scroll()
                self.viewport().update()
                self._emit_drawn_box_if_valid(start_pt, clamped)
                event.accept()
                return
            if self._hud_message:
                self._hud_timer.stop()
                self._hud_message = ""
            self._draw_state = "pressing"
            self._draw_press_view_pos = view_pos
            self._draw_dragged = False
            self._draw_start = clamped
            self._draw_current = clamped
            self.viewport().update()
            event.accept()
            return

        # 4b) SAM 点选标注模式：左键在图像范围内添加前景正点并立即触发分割预览
        if self._mode == self.MODE_SAM_POINT:
            if 0.0 <= scene_pos.x() <= float(self._image_width) and 0.0 <= scene_pos.y() <= float(
                self._image_height
            ):
                clamped = self._clamp_point(scene_pos)
                # 首次落点时平滑承接当前悬停预览轮廓，消除视觉闪烁
                if not self._sam_points and self._sam_hover_rect is not None:
                    self._sam_preview_rect = self._sam_hover_rect
                    self._sam_preview_contours = list(self._sam_hover_contours)
                self._sam_hover_rect = None
                self._sam_hover_contours = []
                self._sam_points.append((clamped.x(), clamped.y(), 1))
                self._sam_predicting = True
                self.viewport().update()
                self.sam_hover_pos_changed.emit(-1.0, -1.0)
                self.sam_points_changed.emit(list(self._sam_points))
            event.accept()
            return

        # 5) 编辑模式：先检手柄，再检框（支持 Ctrl/Shift 多选与整组平移），最后空白框选或空白平移
        self._edit_press_view_pos = view_pos
        mods = event.modifiers()
        has_ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        has_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)

        handle = self._hit_test_handle(scene_pos)
        if handle is not None and 0 <= self._selected_idx < len(self._boxes) and not has_ctrl and not has_shift:
            b = self._boxes[self._selected_idx]
            self._edit_action = "pending_handle"
            self._dragging_box_idx = self._selected_idx
            self._dragging_handle = handle
            self._drag_origin_rect = (b.x1, b.y1, b.x2, b.y2)
            self._drag_preview_rect = self._drag_origin_rect
            self._drag_start_scene = scene_pos
            self.viewport().update()
            event.accept()
            return

        hit_idx = self._hit_test_box(scene_pos)
        if hit_idx >= 0:
            if has_ctrl:
                next_set = set(self._selected_indices)
                if hit_idx in next_set:
                    next_set.discard(hit_idx)
                    next_primary = max(next_set) if next_set else -1
                else:
                    next_set.add(hit_idx)
                    next_primary = hit_idx
                self.select_boxes(next_set, primary=next_primary, emit_signal=True)
                event.accept()
                return
            if has_shift:
                next_set = set(self._selected_indices)
                next_set.add(hit_idx)
                self.select_boxes(next_set, primary=hit_idx, emit_signal=True)
                event.accept()
                return

            if hit_idx in self._selected_indices and len(self._selected_indices) > 1:
                unlocked_origins = {
                    i: (self._boxes[i].x1, self._boxes[i].y1, self._boxes[i].x2, self._boxes[i].y2)
                    for i in sorted(self._selected_indices)
                    if 0 <= i < len(self._boxes) and not self.is_box_locked(i) and self.is_box_visible(i)
                }
                self._multi_click_candidate = hit_idx
                if unlocked_origins:
                    self._edit_action = "pending_multi_move"
                    self._multi_drag_origins = unlocked_origins
                    self._multi_drag_previews = dict(unlocked_origins)
                    self._drag_start_scene = scene_pos
                else:
                    self.select_box(hit_idx, emit_signal=True)
                self.viewport().update()
                event.accept()
                return

            self.select_box(hit_idx, emit_signal=True)
            if self.is_box_locked(hit_idx):
                self.viewport().update()
                event.accept()
                return
            b = self._boxes[hit_idx]
            self._edit_action = "pending_move"
            self._dragging_box_idx = hit_idx
            self._dragging_handle = None
            self._drag_origin_rect = (b.x1, b.y1, b.x2, b.y2)
            self._drag_preview_rect = self._drag_origin_rect
            self._drag_start_scene = scene_pos
            self.viewport().update()
            event.accept()
            return

        if has_shift or has_ctrl:
            clamped = self._clamp_point(scene_pos)
            self._edit_action = "marquee_select"
            self._marquee_start = clamped
            self._marquee_current = clamped
            self._marquee_additive = has_ctrl
            self.viewport().update()
            event.accept()
            return

        self._edit_action = "pending_blank_pan"
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        view_pos = QPointF(event.position())
        self._last_cursor_view_pos = view_pos
        scene_pos = self._map_view_to_scene_f(view_pos)
        self._cursor_scene_pos = scene_pos
        self._emit_cursor_coords(scene_pos)

        # 右键按住移动超过阈值时激活平滑平移
        if (
            self._right_press_view_pos is not None
            and (event.buttons() & Qt.MouseButton.RightButton)
            and not self._panning
        ):
            dist = math.hypot(
                view_pos.x() - self._right_press_view_pos.x(),
                view_pos.y() - self._right_press_view_pos.y(),
            )
            if dist >= self.DRAG_THRESHOLD_PX:
                self._right_dragged = True
                self._start_pan(self._right_press_view_pos, "right")

        if self._panning:
            self._update_pan(view_pos)
            event.accept()
            return

        if self._mode == self.MODE_DRAW:
            if self._draw_state == "pressing":
                if not self._draw_dragged:
                    dist = math.hypot(
                        view_pos.x() - self._draw_press_view_pos.x(),
                        view_pos.y() - self._draw_press_view_pos.y(),
                    )
                    if dist >= self.DRAG_THRESHOLD_PX:
                        self._draw_dragged = True
                self._draw_current = self._clamp_point(scene_pos)
                if self._draw_dragged:
                    self._update_edge_scroll_state(view_pos)
                self.viewport().update()
                event.accept()
                return
            if self._draw_state == "waiting_second":
                self._draw_current = self._clamp_point(scene_pos)
                self.viewport().update()
                event.accept()
                return
            self._hover_idx = -1
            self._hover_handle = None
            self._update_cursor_for_hover()
            self.viewport().update()
            return

        if self._mode == self.MODE_SAM_POINT:
            self._hover_idx = -1
            self._hover_handle = None
            self._update_cursor_for_hover()
            if not self._sam_points and not self._panning:
                if (
                    0.0 <= scene_pos.x() <= float(self._image_width)
                    and 0.0 <= scene_pos.y() <= float(self._image_height)
                ):
                    self.sam_hover_pos_changed.emit(float(scene_pos.x()), float(scene_pos.y()))
                else:
                    self.clear_sam_hover_preview()
                    self.sam_hover_pos_changed.emit(-1.0, -1.0)
            self.viewport().update()
            return

        if self._mode == self.MODE_PAN:
            self._hover_idx = -1
            self._hover_handle = None
            self._update_cursor_for_hover()
            if self._always_show_crosshair or self._loupe_enabled or bool(self._hud_message):
                self.viewport().update()
            return

        # 编辑模式拖拽判定与更新
        if self._edit_action == "marquee_select":
            self._marquee_current = self._clamp_point(scene_pos)
            self.viewport().update()
            event.accept()
            return

        if self._edit_action in ("pending_multi_move", "moving_multi") and self._multi_drag_origins:
            if self._edit_action == "pending_multi_move":
                dist = math.hypot(
                    view_pos.x() - self._edit_press_view_pos.x(),
                    view_pos.y() - self._edit_press_view_pos.y(),
                )
                if dist < self.DRAG_THRESHOLD_PX:
                    event.accept()
                    return
                self._edit_action = "moving_multi"
            self._multi_drag_previews = self._compute_multi_moved_rects(
                self._multi_drag_origins, scene_pos - self._drag_start_scene
            )
            self.viewport().update()
            event.accept()
            return

        if self._edit_action == "pending_blank_pan":
            dist = math.hypot(
                view_pos.x() - self._edit_press_view_pos.x(),
                view_pos.y() - self._edit_press_view_pos.y(),
            )
            if dist >= self.DRAG_THRESHOLD_PX:
                self._edit_action = "blank_panning"
                self._start_pan(self._edit_press_view_pos, "blank")
                self._update_pan(view_pos)
            event.accept()
            return

        if self._edit_action in ("pending_handle", "dragging_handle") and self._drag_origin_rect is not None:
            if self._edit_action == "pending_handle":
                dist = math.hypot(
                    view_pos.x() - self._edit_press_view_pos.x(),
                    view_pos.y() - self._edit_press_view_pos.y(),
                )
                if dist < self.HANDLE_DRAG_THRESHOLD_PX:
                    event.accept()
                    return
                self._edit_action = "dragging_handle"
            self._drag_preview_rect = self._compute_resized_rect(
                self._drag_origin_rect, self._dragging_handle or "", scene_pos
            )
            self._update_edge_scroll_state(view_pos)
            self.viewport().update()
            event.accept()
            return

        if self._edit_action in ("pending_move", "moving_box") and self._drag_origin_rect is not None:
            if self._edit_action == "pending_move":
                dist = math.hypot(
                    view_pos.x() - self._edit_press_view_pos.x(),
                    view_pos.y() - self._edit_press_view_pos.y(),
                )
                if dist < self.DRAG_THRESHOLD_PX:
                    event.accept()
                    return
                self._edit_action = "moving_box"
            self._drag_preview_rect = self._compute_moved_rect(
                self._drag_origin_rect, scene_pos - self._drag_start_scene
            )
            self._update_edge_scroll_state(view_pos)
            self.viewport().update()
            event.accept()
            return

        # 编辑模式悬停高亮与手柄光标反馈
        prev_hover = (self._hover_idx, self._hover_handle)
        self._hover_handle = self._hit_test_handle(scene_pos)
        self._hover_idx = self._selected_idx if self._hover_handle else self._hit_test_box(scene_pos)
        self._update_cursor_for_hover()
        if (
            (self._hover_idx, self._hover_handle) != prev_hover
            or self._always_show_crosshair
            or self._loupe_enabled
            or bool(self._hud_message)
        ):
            self.viewport().update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        btn = event.button()
        view_pos = QPointF(event.position())
        scene_pos = self._map_view_to_scene_f(view_pos)

        # 右键松手：拖动过则收尾平移；轻点则取消草稿或发右键菜单信号
        if btn == Qt.MouseButton.RightButton and self._right_press_view_pos is not None:
            was_dragged = self._right_dragged
            self._right_press_view_pos = None
            self._right_dragged = False
            if was_dragged or (self._panning and self._pan_trigger == "right"):
                self._stop_pan()
                self._update_cursor_for_hover()
                event.accept()
                return
            if self._draw_state != "idle":
                self._draw_state = "idle"
                self._draw_dragged = False
                self._stop_edge_scroll()
                self._update_cursor_for_hover()
                self.viewport().update()
                event.accept()
                return
            if self._edit_action in (
                "pending_handle",
                "dragging_handle",
                "pending_move",
                "moving_box",
                "pending_multi_move",
                "moving_multi",
                "marquee_select",
            ):
                self._reset_edit_drag_state()
                self._stop_edge_scroll()
                self._update_cursor_for_hover()
                self.viewport().update()
                event.accept()
                return
            if self._mode == self.MODE_SAM_POINT and self._sam_points:
                if 0.0 <= scene_pos.x() <= float(self._image_width) and 0.0 <= scene_pos.y() <= float(
                    self._image_height
                ):
                    clamped = self._clamp_point(scene_pos)
                    self._sam_points.append((clamped.x(), clamped.y(), 0))
                    self._sam_predicting = True
                    self.viewport().update()
                    self.sam_points_changed.emit(list(self._sam_points))
                event.accept()
                return
            hit_idx = self._hit_test_box(scene_pos)
            self.context_menu_requested.emit(event.globalPosition().toPoint(), hit_idx)
            event.accept()
            return

        # 空格/中键/抓手模式平移收尾
        if self._panning and self._pan_trigger in ("middle", "space", "pan_mode"):
            self._stop_pan()
            self._update_cursor_for_hover()
            event.accept()
            return

        if btn != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return

        # 画框模式左键松手：拖拽形成有效矩形直接落框；轻点或未成框的微滑则锁定第一角点等待第二点
        if self._mode == self.MODE_DRAW and self._draw_state == "pressing":
            self._stop_edge_scroll()
            end_pt = self._clamp_point(scene_pos)
            dist = math.hypot(
                view_pos.x() - self._draw_press_view_pos.x(),
                view_pos.y() - self._draw_press_view_pos.y(),
            )
            box_w = abs(end_pt.x() - self._draw_start.x())
            box_h = abs(end_pt.y() - self._draw_start.y())
            is_valid_box = box_w >= self.MIN_BOX_SIZE_PX and box_h >= self.MIN_BOX_SIZE_PX
            if (self._draw_dragged or dist >= self.DRAG_THRESHOLD_PX) and is_valid_box:
                start_pt = self._draw_start
                self._draw_state = "idle"
                self._draw_dragged = False
                self.viewport().update()
                self._emit_drawn_box_if_valid(start_pt, end_pt)
            elif dist >= self.INVALID_DRAG_CANCEL_PX:
                # 长距离沿边拉出零宽/零高废线时取消草稿，避免误锁起点
                self._draw_state = "idle"
                self._draw_dragged = False
                self.viewport().update()
            else:
                # 轻点或手部轻微滑动（放大视图/横向微滑尚未成框）均稳妥锁定第一角点进入两点画框
                self._draw_state = "waiting_second"
                self._draw_dragged = False
                self._draw_current = end_pt
                self.viewport().update()
            event.accept()
            return

        # 编辑模式左键松手
        if self._mode == self.MODE_EDIT:
            self._stop_edge_scroll()
            if self._edit_action == "marquee_select":
                mx1, mx2 = sorted((self._marquee_start.x(), self._marquee_current.x()))
                my1, my2 = sorted((self._marquee_start.y(), self._marquee_current.y()))
                additive = self._marquee_additive
                self._reset_edit_drag_state()
                self._update_cursor_for_hover()
                if (mx2 - mx1) >= 2.0 or (my2 - my1) >= 2.0:
                    picked = [
                        idx
                        for idx, b in enumerate(self._boxes)
                        if self.is_box_visible(idx)
                        and b.x2 >= mx1
                        and b.x1 <= mx2
                        and b.y2 >= my1
                        and b.y1 <= my2
                    ]
                    target_set = (set(self._selected_indices) | set(picked)) if additive else set(picked)
                    primary = picked[-1] if picked else (self._selected_idx if additive else -1)
                    self.select_boxes(target_set, primary=primary, emit_signal=True)
                elif not additive:
                    self.select_box(-1, emit_signal=True)
                self.viewport().update()
                event.accept()
                return
            if self._edit_action == "pending_multi_move":
                candidate = self._multi_click_candidate
                self._reset_edit_drag_state()
                self._update_cursor_for_hover()
                if candidate >= 0:
                    self.select_box(candidate, emit_signal=True)
                self.viewport().update()
                event.accept()
                return
            if self._edit_action == "moving_multi":
                origins = dict(self._multi_drag_origins)
                previews = dict(self._multi_drag_previews)
                self._reset_edit_drag_state()
                self._update_cursor_for_hover()
                self.viewport().update()
                committed: list[tuple[int, float, float, float, float]] = []
                for idx, orig in origins.items():
                    prev = previews.get(idx)
                    if prev is not None and any(abs(a - b) >= 0.5 for a, b in zip(orig, prev)):
                        committed.append((idx, prev[0], prev[1], prev[2], prev[3]))
                if committed:
                    self.boxes_geometry_committed.emit(committed)
                event.accept()
                return
            if self._edit_action == "pending_blank_pan":
                self._edit_action = "none"
                self.select_box(-1, emit_signal=True)
                self._update_cursor_for_hover()
                event.accept()
                return
            if self._edit_action == "blank_panning":
                self._edit_action = "none"
                self._stop_pan()
                self._update_cursor_for_hover()
                event.accept()
                return
            if self._edit_action in ("pending_handle", "pending_move"):
                self._reset_edit_drag_state()
                self._update_cursor_for_hover()
                self.viewport().update()
                event.accept()
                return
            if self._edit_action in ("dragging_handle", "moving_box"):
                idx = self._dragging_box_idx
                origin = self._drag_origin_rect
                preview = self._drag_preview_rect
                self._reset_edit_drag_state()
                self._update_cursor_for_hover()
                self.viewport().update()
                if (
                    origin is not None
                    and preview is not None
                    and (preview[2] - preview[0]) >= self.MIN_BOX_SIZE_PX
                    and (preview[3] - preview[1]) >= self.MIN_BOX_SIZE_PX
                    and any(abs(a - b) >= 0.5 for a, b in zip(origin, preview))
                ):
                    self.box_geometry_committed.emit(
                        idx, preview[0], preview[1], preview[2], preview[3]
                    )
                event.accept()
                return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if self._image_width <= 0 or event.button() != Qt.MouseButton.LeftButton:
            super().mouseDoubleClickEvent(event)
            return
        # 画框与 SAM 点选模式下快速连点不具双击语义，直接转为普通左键按下，防止 500ms 内首点被吞
        if self._mode in (self.MODE_DRAW, self.MODE_SAM_POINT):
            self.mousePressEvent(event)
            return
        self._stop_edge_scroll()
        self._reset_edit_drag_state()
        scene_pos = self._map_view_to_scene_f(QPointF(event.position()))
        if self._mode == self.MODE_EDIT:
            hit_idx = self._hit_test_box(scene_pos)
            if hit_idx >= 0:
                self.select_box(hit_idx, emit_signal=True)
                self.box_double_clicked.emit(hit_idx)
                event.accept()
                return
            self.fit_to_window()
            event.accept()
            return
        if self._mode == self.MODE_PAN:
            self.fit_to_window()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._cursor_scene_pos = None
        self._hover_idx = -1
        self._hover_handle = None
        self._sam_hover_rect = None
        self._sam_hover_contours = []
        self.cursor_pos_changed.emit(-1, -1)
        self.sam_hover_pos_changed.emit(-1.0, -1.0)
        self.viewport().update()
        super().leaveEvent(event)

    # ------------------------------------------------------------------
    # 高清晰度屏幕自适应前景绘制
    # ------------------------------------------------------------------
    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # type: ignore[override]
        super().drawForeground(painter, rect)
        if self._image_width <= 0 or self._image_height <= 0:
            return

        inv = self._inv_scale()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # 绘制图像双层精致边界（外层微阴影 + 内层浅灰细边），兼顾白底截图与暗底画面
        img_rect = QRectF(0.0, 0.0, float(self._image_width), float(self._image_height))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 95), 2.4 * inv))
        painter.drawRect(img_rect)
        painter.setPen(QPen(QColor(255, 255, 255, 78), 1.0 * inv))
        painter.drawRect(img_rect)

        # 上一帧“洋葱皮”半透明参考层（绘制在正式框下方，纯背景参考不遮挡当前标注）
        if self._onion_skin_visible and self._onion_skin_boxes:
            self._paint_onion_skin_boxes(painter, inv)

        # 绘制全部已有矩形框：分三层绘制（全部框体 → 全部标签 → 选中框控制手柄），
        # 防止相邻框描边切穿标签文字，并确保悬停/选中框标签置顶、控制手柄永不被框内标签遮挡。
        order = [i for i in range(len(self._boxes)) if i not in self._selected_indices]
        order.extend(sorted(i for i in self._selected_indices if 0 <= i < len(self._boxes)))

        visible_items: list[
            tuple[int, RectAnnotation, float, float, float, float, bool, bool, bool, bool]
        ] = []
        for idx in order:
            if not self.is_box_visible(idx):
                continue
            box = self._boxes[idx]
            is_sel = idx in self._selected_indices
            is_hover = idx == self._hover_idx
            is_locked = self.is_box_locked(idx)
            is_single_drag = (
                is_sel
                and not is_locked
                and self._edit_action in ("dragging_handle", "moving_box")
                and self._dragging_box_idx == idx
                and self._drag_preview_rect is not None
            )
            is_multi_drag = (
                self._edit_action == "moving_multi"
                and idx in self._multi_drag_previews
            )
            if is_single_drag and self._drag_preview_rect is not None:
                x1, y1, x2, y2 = self._drag_preview_rect
            elif is_multi_drag:
                x1, y1, x2, y2 = self._multi_drag_previews[idx]
            else:
                x1, y1, x2, y2 = box.x1, box.y1, box.x2, box.y2
            visible_items.append(
                (idx, box, x1, y1, x2, y2, is_sel, is_hover, is_locked, is_single_drag)
            )

        # 第 1 层：绘制所有可见目标框填充与边框
        active_handle = self._dragging_handle or self._hover_handle
        for _idx, box, x1, y1, x2, y2, is_sel, is_hover, is_locked, _is_drag in visible_items:
            row_active_handle = (
                active_handle
                if (
                    is_sel
                    and len(self._selected_indices) <= 1
                    and self._mode == self.MODE_EDIT
                    and not is_locked
                )
                else None
            )
            self._paint_box_frame(
                painter,
                box,
                x1,
                y1,
                x2,
                y2,
                inv,
                is_sel=is_sel,
                is_hover=is_hover,
                is_locked=is_locked,
                active_handle=row_active_handle,
            )

        # 第 2 层：绘制目标框类别标签（普通框 → 悬停框 → 选中框，重叠时当前目标文字始终最前）
        label_items = sorted(
            visible_items,
            key=lambda item: (2 if item[6] else (1 if item[7] else 0)),
        )
        for _idx, box, x1, y1, x2, y2, is_sel, _is_hover, is_locked, is_single_drag in label_items:
            self._paint_box_label(
                painter,
                box,
                x1,
                y1,
                x2,
                y2,
                inv,
                is_sel=is_sel,
                is_locked=is_locked,
                show_live_size=is_single_drag,
            )

        # 第 3 层：绘制单选未锁定框的控制手柄（置于标签之上，避免框内左上角标签覆盖 nw 手柄）
        for _idx, box, x1, y1, x2, y2, is_sel, _is_hover, is_locked, _is_drag in visible_items:
            self._paint_box_handles(
                painter,
                box,
                x1,
                y1,
                x2,
                y2,
                inv,
                is_sel=is_sel,
                is_locked=is_locked,
            )

        # 编辑模式 Shift/Ctrl 橡皮筋框选视觉反馈
        if self._edit_action == "marquee_select":
            mx1, mx2 = sorted((self._marquee_start.x(), self._marquee_current.x()))
            my1, my2 = sorted((self._marquee_start.y(), self._marquee_current.y()))
            mrect = QRectF(mx1, my1, mx2 - mx1, my2 - my1)
            painter.setBrush(QBrush(QColor(9, 105, 218, 36)))
            painter.setPen(QPen(QColor(9, 105, 218, 220), 1.6 * inv, Qt.PenStyle.DashLine))
            painter.drawRect(mrect)

        # 模型反查非破坏性预测幽灵参考框与疑似异常人工框角标
        if self._audit_overlays_visible and (self._audit_overlays or self._audit_flagged_gt):
            self._paint_audit_overlays(painter, inv)

        # 绘制模式：中心留空十字准星与实时草稿框
        if self._mode == self.MODE_DRAW:
            if self._cursor_scene_pos is not None:
                self._paint_crosshair(painter, inv)

            if self._draw_state != "idle":
                dx1, dx2 = sorted((self._draw_start.x(), self._draw_current.x()))
                dy1, dy2 = sorted((self._draw_start.y(), self._draw_current.y()))
                r, g, b = label_color_rgb(self._active_label or "draft")
                draft_rect = QRectF(dx1, dy1, dx2 - dx1, dy2 - dy1)
                painter.setBrush(QBrush(QColor(r, g, b, 45)))
                painter.setPen(QPen(QColor(r, g, b, 240), 2.0 * inv, Qt.PenStyle.DashLine))
                painter.drawRect(draft_rect)
                # 两点画框等待第二点时标出锚点圆点，提示继续点击终点
                if self._draw_state == "waiting_second":
                    dot_r = 4.0 * inv
                    painter.setBrush(QBrush(QColor(255, 255, 255)))
                    painter.setPen(QPen(QColor(r, g, b, 255), 1.6 * inv))
                    painter.drawEllipse(self._draw_start, dot_r, dot_r)
                size_tip = f"{int(round(dx2 - dx1))}×{int(round(dy2 - dy1))}"
                if self._active_label:
                    size_tip = f"{self._active_label}  {size_tip}"
                self._paint_tag_pill(
                    painter, dx1, dy1, size_tip, QColor(r, g, b, 230), inv, inside=False
                )

        # SAM 点选标注模式：十字准星、悬停/草稿半透明轮廓掩码、实时预览框与正负提示点渲染
        if self._mode == self.MODE_SAM_POINT:
            if self._cursor_scene_pos is not None:
                self._paint_crosshair(painter, inv)

            if not self._sam_points and self._sam_hover_rect is not None:
                hx1, hy1, hx2, hy2 = self._sam_hover_rect
                r, g, b = label_color_rgb(self._active_label or "sam_preview")
                if self._sam_hover_contours:
                    self._paint_sam_contours(
                        painter,
                        self._sam_hover_contours,
                        fill_color=QColor(r, g, b, 58),
                        stroke_color=QColor(r, g, b, 215),
                        inv=inv,
                    )
                hover_rect = QRectF(hx1, hy1, hx2 - hx1, hy2 - hy1)
                painter.setBrush(Qt.BrushStyle.NoBrush if self._sam_hover_contours else QBrush(QColor(r, g, b, 34)))
                painter.setPen(QPen(QColor(255, 255, 255, 195), 2.8 * inv, Qt.PenStyle.SolidLine))
                painter.drawRect(hover_rect)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(r, g, b, 220), 1.6 * inv, Qt.PenStyle.DotLine))
                painter.drawRect(hover_rect)
                hover_tip = f"{int(round(hx2 - hx1))}×{int(round(hy2 - hy1))} · 点击锁定"
                if self._active_label:
                    hover_tip = f"{self._active_label}  {hover_tip}"
                self._paint_tag_pill(
                    painter, hx1, hy1, hover_tip, QColor(r, g, b, 200), inv, inside=False
                )

            if self._sam_preview_rect is not None:
                px1, py1, px2, py2 = self._sam_preview_rect
                r, g, b = label_color_rgb(self._active_label or "sam_preview")
                if self._sam_preview_contours:
                    self._paint_sam_contours(
                        painter,
                        self._sam_preview_contours,
                        fill_color=QColor(r, g, b, 78),
                        stroke_color=QColor(255, 255, 255, 235),
                        inv=inv,
                    )
                preview_rect = QRectF(px1, py1, px2 - px1, py2 - py1)
                painter.setBrush(Qt.BrushStyle.NoBrush if self._sam_preview_contours else QBrush(QColor(r, g, b, 52)))
                painter.setPen(QPen(QColor(255, 255, 255, 225), 3.6 * inv, Qt.PenStyle.SolidLine))
                painter.drawRect(preview_rect)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(r, g, b, 250), 2.0 * inv, Qt.PenStyle.DashLine))
                painter.drawRect(preview_rect)
                size_tip = f"{int(round(px2 - px1))}×{int(round(py2 - py1))} · Enter确认"
                if self._active_label:
                    size_tip = f"{self._active_label}  {size_tip}"
                self._paint_tag_pill(
                    painter, px1, py1, size_tip, QColor(r, g, b, 238), inv, inside=False
                )

            dot_r = 5.5 * inv
            cross_r = 2.6 * inv
            for pt_x, pt_y, pt_lbl in self._sam_points:
                center = QPointF(pt_x, pt_y)
                fill_color = QColor("#2da44e") if pt_lbl == 1 else QColor("#cf222e")
                painter.setBrush(QBrush(fill_color))
                painter.setPen(QPen(QColor(255, 255, 255, 245), 1.8 * inv))
                painter.drawEllipse(center, dot_r, dot_r)
                painter.setPen(QPen(QColor(255, 255, 255, 250), 1.5 * inv))
                painter.drawLine(QPointF(pt_x - cross_r, pt_y), QPointF(pt_x + cross_r, pt_y))
                if pt_lbl == 1:
                    painter.drawLine(QPointF(pt_x, pt_y - cross_r), QPointF(pt_x, pt_y + cross_r))

        # 编辑或抓手模式下若开启全模式十字准星（X），在非平移态绘制辅助对齐线
        if (
            self._always_show_crosshair
            and self._mode in (self.MODE_EDIT, self.MODE_PAN)
            and not self._panning
            and self._cursor_scene_pos is not None
        ):
            self._paint_crosshair(painter, inv)

        painter.restore()
        self._paint_loupe_overlay(painter)
        self._paint_hud_overlay(painter)

    def _paint_crosshair(self, painter: QPainter, inv: float) -> None:
        """在光标位置绘制横贯整张图像、中心留空的细十字准星。

        样式约定（所有尺寸均为屏幕像素，乘以 `inv` 抵消缩放）：
            - 默认 1px 细虚线（实 8 / 空 4 px）、无描边，视觉最轻；线型（虚线/实线）、虚线长度与是否加黑色描边
              由 `set_crosshair_style` / `set_crosshair_dash` 按全局设置控制，复杂背景下可开启描边提高对比度；
            - 线条关闭抗锯齿绘制，避免 1px 线落在半像素位置时被抗锯齿扩散成 2px 发虚变粗；
            - 右/下两段从图像边缘反向绘制，使虚线相位锚定在图像边缘，移动光标时虚线不会“爬动”；
            - 光标周围留空 `CROSSHAIR_CENTER_GAP_PX` 且不画任何中心标记：交点由系统指针标示，
              当前模式已由工具栏高亮、底栏模式文字与系统指针形状（箭头/十字/手掌）体现。
        """
        if self._cursor_scene_pos is None:
            return
        img_w = float(self._image_width)
        img_h = float(self._image_height)
        cx = max(0.0, min(img_w, self._cursor_scene_pos.x()))
        cy = max(0.0, min(img_h, self._cursor_scene_pos.y()))
        r, g, b = crosshair_rgb(self._crosshair_color_key)
        line_color = QColor(r, g, b, 230)
        halo_color = QColor(0, 0, 0, 150)
        use_halo = self._crosshair_halo
        gap = CROSSHAIR_CENTER_GAP_PX * inv
        # 右段与下段反向（从图像边缘指向光标），保证虚线相位固定在边缘
        segs = [
            (x2, y2, x1, y1) if (x1 > cx or y1 > cy) else (x1, y1, x2, y2)
            for x1, y1, x2, y2 in crosshair_segments(cx, cy, img_w, img_h, gap)
        ]

        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if use_halo:
                halo_pen = QPen(halo_color, 3.0 * inv, Qt.PenStyle.SolidLine)
                halo_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                painter.setPen(halo_pen)
                for x1, y1, x2, y2 in segs:
                    painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            line_pen = QPen(line_color, 1.0 * inv, Qt.PenStyle.SolidLine)
            if self._crosshair_dashed:
                # 虚线图案以线宽为单位（线宽 1 屏幕像素，故即屏幕像素），长度取自用户所选预设
                dash_on, dash_off = crosshair_dash_pattern(self._crosshair_dash_key)
                line_pen.setDashPattern([dash_on, dash_off])
            line_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(line_pen)
            for x1, y1, x2, y2 in segs:
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        finally:
            painter.restore()

    def _paint_sam_contours(
        self,
        painter: QPainter,
        polygons: list[list[tuple[float, float]]],
        *,
        fill_color: QColor,
        stroke_color: QColor,
        inv: float,
    ) -> None:
        """在画布上以半透明填充加细描边渲染 SAM 简化掩码轮廓，直观呈现分割边界。"""
        path = QPainterPath()
        for poly in polygons:
            if len(poly) < 3:
                continue
            path.moveTo(poly[0][0], poly[0][1])
            for px, py in poly[1:]:
                path.lineTo(px, py)
            path.closeSubpath()
        if path.isEmpty():
            return
        painter.setBrush(QBrush(fill_color))
        painter.setPen(QPen(stroke_color, 1.4 * inv, Qt.PenStyle.SolidLine))
        painter.drawPath(path)

    def _paint_onion_skin_boxes(self, painter: QPainter, inv: float) -> None:
        """在正式目标框下方绘制上一帧映射框的淡色虚影，辅助连续帧核对位置与漏标。"""
        for box in self._onion_skin_boxes:
            if box.label in self._hidden_classes:
                continue
            r, g, b = label_color_rgb(box.label)
            rect_f = QRectF(box.x1, box.y1, box.width, box.height)
            painter.setBrush(QBrush(QColor(r, g, b, 18)))
            painter.setPen(QPen(QColor(255, 255, 255, 110), 2.4 * inv, Qt.PenStyle.SolidLine))
            painter.drawRect(rect_f)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(r, g, b, 150), 1.4 * inv, Qt.PenStyle.DotLine))
            painter.drawRect(rect_f)
            if self._show_labels and box.label:
                self._paint_tag_pill(
                    painter, box.x1, box.y1, f"上帧·{box.label}", QColor(r, g, b, 128), inv
                )

    def _paint_audit_overlays(self, painter: QPainter, inv: float) -> None:
        """绘制模型反查产出的预测幽灵虚线框与异常人工框右上角轻量预警角标。"""
        kind_colors: dict[str, QColor] = {
            "missing": QColor("#f97316"),
            "wrong_label": QColor("#d946ef"),
            "misaligned": QColor("#8b5cf6"),
        }
        for (ox1, oy1, ox2, oy2), tag_text, kind_key in self._audit_overlays:
            color = kind_colors.get(kind_key, QColor("#f97316"))
            rect_f = QRectF(ox1, oy1, ox2 - ox1, oy2 - oy1)
            fill = QColor(color)
            fill.setAlpha(28)
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(QColor(255, 255, 255, 210), 3.2 * inv, Qt.PenStyle.SolidLine))
            painter.drawRect(rect_f)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color, 1.9 * inv, Qt.PenStyle.DashLine))
            painter.drawRect(rect_f)
            if tag_text:
                pill_bg = QColor(color)
                pill_bg.setAlpha(228)
                self._paint_tag_pill(painter, ox1, oy1, tag_text, pill_bg, inv, inside=False)

        for gt_idx, badge in self._audit_flagged_gt.items():
            if not (0 <= gt_idx < len(self._boxes)) or not badge or not self.is_box_visible(gt_idx):
                continue
            b = self._boxes[gt_idx]
            self._paint_corner_alert_pill(painter, b.x2, b.y1, badge, QColor(207, 34, 46, 232), inv)

    def _paint_corner_alert_pill(
        self,
        painter: QPainter,
        x_right: float,
        y_top: float,
        text: str,
        bg_color: QColor,
        inv: float,
    ) -> None:
        """在目标框右上角绘制轻量预警角标（避开左上角正常类别标签）。"""
        painter.save()
        painter.translate(x_right, y_top)
        painter.scale(inv, inv)
        font = QFont("Microsoft YaHei UI", 8, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(text) + 10.0
        th = fm.height() + 4.0
        top_y = -th - 1.0 if (y_top / max(inv, 1e-6)) >= (th + 2.0) else 1.0
        pill = QRectF(-tw, top_y, tw, th)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(bg_color))
        painter.drawRoundedRect(pill, 3.0, 3.0)
        painter.setPen(QPen(QColor(255, 255, 255)))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _paint_loupe_overlay(self, painter: QPainter) -> None:
        """在光标旁避让绘制锐利像素级局部放大镜（叠加可见目标框与实时草稿框，辅助贴边对齐）。"""
        if (
            not self._loupe_enabled
            or self._panning
            or self._cursor_scene_pos is None
            or self._last_cursor_view_pos is None
            or self._image_width <= 0
            or self._image_height <= 0
        ):
            return
        cx = float(self._cursor_scene_pos.x())
        cy = float(self._cursor_scene_pos.y())
        if not (0.0 <= cx <= float(self._image_width) and 0.0 <= cy <= float(self._image_height)):
            return
        pix = self._pixmap_item.pixmap()
        if pix.isNull():
            return

        vw = self.viewport().width()
        vh = self.viewport().height()
        size = float(self._loupe_size_px)
        if vw < int(size) + 40 or vh < int(size) + 40:
            return

        # 默认偏移到光标右下方，贴边时自动镜像翻到左/上方避让，绝不遮挡当前瞄准点
        vx = float(self._last_cursor_view_pos.x())
        vy = float(self._last_cursor_view_pos.y())
        offset = 24.0
        lx = vx + offset
        ly = vy + offset
        if lx + size + 10.0 > float(vw):
            lx = vx - offset - size
        if ly + size + 10.0 > float(vh):
            ly = vy - offset - size
        lx = max(8.0, min(float(vw) - size - 8.0, lx))
        ly = max(8.0, min(float(vh) - size - 8.0, ly))
        loupe_rect = QRectF(lx, ly, size, size)

        # 有效放大倍率至少为当前视口倍率的 2 倍，确保放大后依然看得更细
        eff_zoom = min(16.0, max(self._loupe_zoom, self._logical_scale() * 2.0))
        half_src = (size * 0.5) / eff_zoom
        src_x0 = cx - half_src
        src_y0 = cy - half_src
        src_rect = QRectF(src_x0, src_y0, half_src * 2.0, half_src * 2.0)

        painter.save()
        try:
            painter.setWorldMatrixEnabled(False)
            clip_path = QPainterPath()
            clip_path.addRoundedRect(loupe_rect, 10.0, 10.0)
            painter.setClipPath(clip_path)

            painter.fillRect(loupe_rect, QColor(22, 27, 34))
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawPixmap(loupe_rect, pix, src_rect)

            # 叠加绘制当前可见目标框与实时拖拽/画框预览，让角点对齐一目了然
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for idx, box in enumerate(self._boxes):
                if not self.is_box_visible(idx):
                    continue
                if (
                    idx == self._dragging_box_idx
                    and self._edit_action in ("dragging_handle", "moving_box")
                    and self._drag_preview_rect is not None
                ):
                    bx1, by1, bx2, by2 = self._drag_preview_rect
                elif self._edit_action == "moving_multi" and idx in self._multi_drag_previews:
                    bx1, by1, bx2, by2 = self._multi_drag_previews[idx]
                else:
                    bx1, by1, bx2, by2 = box.x1, box.y1, box.x2, box.y2
                if bx2 < src_x0 or bx1 > (src_x0 + half_src * 2.0) or by2 < src_y0 or by1 > (src_y0 + half_src * 2.0):
                    continue
                r, g, b = label_color_rgb(box.label)
                mapped = QRectF(
                    lx + (bx1 - src_x0) * eff_zoom,
                    ly + (by1 - src_y0) * eff_zoom,
                    (bx2 - bx1) * eff_zoom,
                    (by2 - by1) * eff_zoom,
                )
                w = 2.0 if idx in self._selected_indices else 1.4
                painter.setPen(QPen(QColor(r, g, b, 235), w))
                painter.drawRect(mapped)

            if self._mode == self.MODE_DRAW and self._draw_state != "idle":
                dx1, dx2 = sorted((self._draw_start.x(), self._draw_current.x()))
                dy1, dy2 = sorted((self._draw_start.y(), self._draw_current.y()))
                r, g, b = label_color_rgb(self._active_label or "draft")
                mapped_draft = QRectF(
                    lx + (dx1 - src_x0) * eff_zoom,
                    ly + (dy1 - src_y0) * eff_zoom,
                    (dx2 - dx1) * eff_zoom,
                    (dy2 - dy1) * eff_zoom,
                )
                painter.setPen(QPen(QColor(r, g, b, 240), 1.6, Qt.PenStyle.DashLine))
                painter.drawRect(mapped_draft)

            # 镜心细十字准线（中心留空 4px，不遮挡中心像素）
            mcx = lx + size * 0.5
            mcy = ly + size * 0.5
            painter.setPen(QPen(QColor(255, 255, 255, 210), 1.0))
            painter.drawLine(QPointF(lx, mcy), QPointF(mcx - 4.0, mcy))
            painter.drawLine(QPointF(mcx + 4.0, mcy), QPointF(lx + size, mcy))
            painter.drawLine(QPointF(mcx, ly), QPointF(mcx, mcy - 4.0))
            painter.drawLine(QPointF(mcx, mcy + 4.0), QPointF(mcx, ly + size))

            # 镜底半透明像素坐标与倍率条
            bar_h = 20.0
            bar_rect = QRectF(lx, ly + size - bar_h, size, bar_h)
            painter.fillRect(bar_rect, QColor(22, 27, 34, 200))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(QColor(240, 246, 252)))
            painter.setFont(QFont("Consolas", 8))
            painter.drawText(
                bar_rect,
                Qt.AlignmentFlag.AlignCenter,
                f"({int(cx)}, {int(cy)}) · {eff_zoom:.1f}×",
            )

            # 外边框
            painter.setClipping(False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(22, 27, 34, 230), 2.4))
            painter.drawRoundedRect(loupe_rect, 10.0, 10.0)
            painter.setPen(QPen(QColor(255, 255, 255, 190), 1.0))
            painter.drawRoundedRect(loupe_rect.adjusted(1.0, 1.0, -1.0, -1.0), 9.0, 9.0)
        finally:
            painter.restore()

    def _paint_hud_overlay(self, painter: QPainter) -> None:
        """在画布视口顶部中央按需绘制轻量悬浮提示胶囊（不遮挡目标且不拦截鼠标事件）。"""
        if self._mode == self.MODE_DRAW and self._draw_state == "waiting_second":
            text = "已定起点 · 点击第二角点完成（滚轮缩放 / 中键平移，右键或 Esc 取消）"
            dot_color = QColor("#f85149")
        elif self._mode == self.MODE_SAM_POINT and self._sam_predicting:
            text = "SAM 正在分割所选目标，请稍候..."
            dot_color = QColor("#0d9488")
        elif self._mode == self.MODE_SAM_POINT and self._sam_preview_rect is not None:
            text = "SAM 预览就绪：Enter 确认落框 · 左键补前景 / 右键排除背景 · Backspace 撤点 · Esc 取消"
            dot_color = QColor("#2da44e")
        elif self._mode == self.MODE_SAM_POINT and self._sam_points:
            text = "SAM 未分割出有效目标轮廓：可继续左键补点，或按 Esc 清除"
            dot_color = QColor("#d4a72c")
        elif self._hud_message:
            text = self._hud_message
            dot_color = QColor(self._hud_accent)
        else:
            self._last_hud_rect = None
            return

        vw = self.viewport().width()
        vh = self.viewport().height()
        if vw < 120:
            self._last_hud_rect = None
            return

        painter.save()
        painter.setWorldMatrixEnabled(False)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = QFont("Microsoft YaHei UI", 9, QFont.Weight.Medium)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        max_text_w = max(80.0, float(vw) - 56.0)
        display_text = fm.elidedText(text, Qt.TextElideMode.ElideRight, max_text_w)
        tw = fm.horizontalAdvance(display_text)
        th = fm.height()
        pill_w = tw + 30.0
        pill_h = th + 10.0
        px = (float(vw) - pill_w) / 2.0
        py = 10.0
        pill = QRectF(px, py, pill_w, pill_h)
        # 光标移近顶部胶囊区域时自动避让到底部上方，彻底避免视觉遮挡顶部目标与落点锚点
        if (
            self._last_cursor_view_pos is not None
            and vh >= 120
            and pill.adjusted(-24.0, -14.0, 24.0, 24.0).contains(self._last_cursor_view_pos)
        ):
            py = max(10.0, float(vh) - pill_h - 10.0)
            pill = QRectF(px, py, pill_w, pill_h)
        self._last_hud_rect = QRectF(pill)

        painter.setBrush(QBrush(QColor(22, 27, 34, 212)))
        painter.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
        painter.drawRoundedRect(pill, pill_h / 2.0, pill_h / 2.0)

        dot_r = 3.5
        dot_cx = px + 12.0
        dot_cy = py + pill_h / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(dot_color))
        painter.drawEllipse(QPointF(dot_cx, dot_cy), dot_r, dot_r)

        painter.setPen(QPen(QColor(240, 246, 252)))
        text_rect = QRectF(px + 20.0, py, tw + 6.0, pill_h)
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            display_text,
        )
        painter.restore()

    def _paint_box_frame(
        self,
        painter: QPainter,
        box: RectAnnotation,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        inv: float,
        *,
        is_sel: bool,
        is_hover: bool,
        is_locked: bool = False,
        active_handle: str | None = None,
    ) -> None:
        """绘制单个矩形目标框的半透明填充与外边框（不含类别标签与控制手柄）。"""
        r, g, b = label_color_rgb(box.label)
        rect_f = QRectF(x1, y1, x2 - x1, y2 - y1)

        if self._box_fill_opacity <= 0:
            fill_alpha = 0
        else:
            eff_pct = min(85, self._box_fill_opacity + (12 if is_sel else (6 if is_hover else 0)))
            fill_alpha = int(round(eff_pct * 2.55))

        if fill_alpha > 0:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(r, g, b, fill_alpha)))
            painter.drawRect(rect_f)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        stroke_ratio = self._box_stroke_opacity / 100.0
        pen_style = Qt.PenStyle.DashDotLine if is_locked else Qt.PenStyle.SolidLine
        if is_sel:
            # 选中态采用「外侧单边白边 + 彩色主线」：白边仅贴主线外沿，绝不向框内侵占目标轮廓
            main_w = 2.0 * inv
            outer_w = 1.2 * inv
            outer_offset = (main_w + outer_w) * 0.5 - 0.1 * inv
            outer_rect = rect_f.adjusted(-outer_offset, -outer_offset, outer_offset, outer_offset)
            halo_alpha = int(round(220 * max(0.35, stroke_ratio)))
            main_alpha = int(round(255 * max(0.5, stroke_ratio)))
            outer_pen = QPen(
                QColor(255, 255, 255, halo_alpha),
                outer_w,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.FlatCap,
                Qt.PenJoinStyle.MiterJoin,
            )
            painter.setPen(outer_pen)
            painter.drawRect(outer_rect)
            main_pen = QPen(
                QColor(r, g, b, main_alpha),
                main_w,
                pen_style,
                Qt.PenCapStyle.FlatCap,
                Qt.PenJoinStyle.MiterJoin,
            )
            painter.setPen(main_pen)
            painter.drawRect(rect_f)

            # 鼠标悬停或拖动某条单边时轻度加粗该边，提供无边中点方块时的精准拖边反馈
            if active_handle in ("n", "s", "e", "w"):
                edge_pen = QPen(
                    QColor(r, g, b, 255),
                    2.8 * inv,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.FlatCap,
                )
                painter.setPen(edge_pen)
                if active_handle == "n":
                    painter.drawLine(QPointF(x1, y1), QPointF(x2, y1))
                elif active_handle == "s":
                    painter.drawLine(QPointF(x1, y2), QPointF(x2, y2))
                elif active_handle == "w":
                    painter.drawLine(QPointF(x1, y1), QPointF(x1, y2))
                elif active_handle == "e":
                    painter.drawLine(QPointF(x2, y1), QPointF(x2, y2))
        else:
            line_w = 2.4 * inv if is_hover else 1.8 * inv
            line_alpha = int(round(255 * stroke_ratio))
            painter.setPen(
                QPen(
                    QColor(r, g, b, line_alpha),
                    line_w,
                    pen_style,
                    Qt.PenCapStyle.FlatCap,
                    Qt.PenJoinStyle.MiterJoin,
                )
            )
            painter.drawRect(rect_f)

    def _paint_box_label(
        self,
        painter: QPainter,
        box: RectAnnotation,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        inv: float,
        *,
        is_sel: bool,
        is_locked: bool = False,
        show_live_size: bool = False,
    ) -> None:
        """绘制单个目标框的实时尺寸提示或类别标签（默认位于框内左上角，参考 X-AnyLabeling 样式）。"""
        r, g, b = label_color_rgb(box.label)
        stroke_ratio = self._box_stroke_opacity / 100.0
        if show_live_size:
            size_text = f"{box.label}  {int(round(x2 - x1))}×{int(round(y2 - y1))}"
            self._paint_tag_pill(
                painter, x1, y1, size_text, QColor(r, g, b, 232), inv, inside=False
            )
        elif self._show_labels:
            tag = box.label
            if box.score is not None:
                tag += f" {box.score:.2f}"
            if isinstance(box.flags, dict) and box.flags.get("llm_added"):
                tag += " ★"
            elif isinstance(box.flags, dict) and box.flags.get("box_refined"):
                tag += " ⌖"
            if is_locked:
                tag += " [锁]"
            tag_alpha = int(round(215 * max(0.45, stroke_ratio)))
            self._paint_tag_pill(painter, x1, y1, tag, QColor(r, g, b, tag_alpha), inv)
        elif is_sel and is_locked:
            self._paint_tag_pill(painter, x1, y1, f"{box.label} [锁]", QColor(87, 96, 106, 210), inv)

    def _paint_box_handles(
        self,
        painter: QPainter,
        box: RectAnnotation,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        inv: float,
        *,
        is_sel: bool,
        is_locked: bool = False,
    ) -> None:
        """在编辑模式下为单选且未锁定框绘制四角圆点控制柄（参考 X-AnyLabeling，清爽不遮挡标签与目标边缘）。"""
        if is_sel and len(self._selected_indices) <= 1 and self._mode == self.MODE_EDIT and not is_locked:
            r, g, b = label_color_rgb(box.label)
            scale = max(self._logical_scale(), 1e-4)
            min_dim_px = min((x2 - x1) * scale, (y2 - y1) * scale)
            base_r = (2.6 if min_dim_px < 22.0 else 3.2) * inv
            active_handle = self._dragging_handle or self._hover_handle

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for name, hpt in self._visible_handles_for_box(x1, y1, x2, y2).items():
                if name == active_handle:
                    rad = base_r + 1.2 * inv
                    painter.setBrush(QBrush(QColor(r, g, b)))
                    painter.setPen(QPen(QColor(255, 255, 255), 1.6 * inv))
                    painter.drawEllipse(hpt, rad, rad)
                else:
                    painter.setBrush(QBrush(QColor(255, 255, 255)))
                    painter.setPen(QPen(QColor(r, g, b), 1.5 * inv))
                    painter.drawEllipse(hpt, base_r, base_r)
            painter.restore()

    def _paint_tag_pill(
        self,
        painter: QPainter,
        x1: float,
        y1: float,
        text: str,
        bg_color: QColor,
        inv: float,
        *,
        inside: bool | None = None,
    ) -> None:
        """以恒定屏幕像素字号绘制目标框标签（参考 X-AnyLabeling，默认 8pt Arial 紧凑直角置于框内左上角）。

        参数：
            `inside` 为 `None` 时遵循当前画布 `label_position()` 设置；草稿尺寸/SAM 提示等瞬态角标
            显式传入 `inside=False` 使其悬浮在框外上方，避免遮挡正在精调的局部区域。
        """
        use_inside = (
            self._label_position == LABEL_POSITION_INSIDE if inside is None else bool(inside)
        )
        painter.save()
        painter.translate(x1, y1)
        painter.scale(inv, inv)
        font = QFont("Arial", self._label_font_size, QFont.Weight.Normal)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        pad_x = 2.5 if use_inside else 3.5
        pad_y = 0.5 if use_inside else 1.0
        tw = fm.horizontalAdvance(text) + pad_x * 2.0
        th = fm.height() + pad_y * 2.0
        pill = compute_label_rect_screen(y1, tw, th, inv, inside=use_inside)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(bg_color))
        if use_inside:
            painter.drawRect(pill)
        else:
            painter.drawRoundedRect(pill, 2.0, 2.0)
        painter.setPen(QPen(label_text_color_for_bg(bg_color)))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()
