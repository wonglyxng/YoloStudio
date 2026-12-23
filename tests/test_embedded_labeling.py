"""PyQt6 原生轻量标注与复核工作台及跨页联动集成测试。

职责：
    在离线 `offscreen` Qt 环境下验证主窗口六标签页装配、原生 PyQt6 标注工作台画布交互
    （画框、选框移动/调大小、数字键与列表改类、复制、删除、撤销重做、AI 漏标提醒条、
    `F` 一键复核确认、本地 SAM 收框结果回填与撤回、自动保存与未保存拦截）、
    快捷键作用域隔离、`open_directory` 精确目录/单图/类别加载、跨标签页联动跳转、
    跨页 GPU 任务互斥与 ONNX 导出 FP16 置灰、异步视频探测、LLM 智能标注对比图缓存，
    以及关闭主窗口时等待后台线程安全停止后再退出。

运行环境与协作边界：
    通过 `pytest` 运行，仅依赖 `PyQt6` 与 `Pillow`（完全不依赖 X-AnyLabeling 或 `PyQt6-WebEngine`）；
    不访问外部网络，也不弹出可见桌面窗口。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from threading import Event

import pytest
from PIL import Image
from PyQt6.QtCore import QSettings, Qt, QThread
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QGroupBox, QMessageBox

from yolo_studio._version import __version__
from yolo_studio.gui.main_window import MainWindow
from yolo_studio.gui.tab_labeling import ensure_cuda_dll_search_paths


def _make_window(tmp_path: Path, *, lazy_init: bool = False) -> MainWindow:
    """构造使用临时独立 `QSettings` 的 `MainWindow`，防止自动化测试读写宿主机真实用户配置。"""
    settings = QSettings(str(tmp_path / "_test_settings.ini"), QSettings.Format.IniFormat)
    return MainWindow(workspace_root=tmp_path, lazy_init=lazy_init, settings=settings)


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    """初始化模块级无头 `QApplication`。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    ensure_cuda_dll_search_paths()
    existing = QApplication.instance()
    if existing is None:
        app = QApplication([])
    else:
        app = existing
    return app


def _write_sample_frame(path: Path, size: tuple[int, int] = (160, 120)) -> None:
    """在临时目录生成用于测试加载的 JPEG 图片。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(60, 130, 180)).save(path)


def test_mainwindow_mounts_native_workbench_and_scopes_shortcuts(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证主窗口装配 6 个标签页，且原生标注工作台组合快捷键随可见态自动启停隔离。"""
    win = _make_window(tmp_path)
    win.show()
    qt_app.processEvents()
    try:
        assert win.windowTitle() == f"YoloStudio v{__version__}"
        assert win.tabs.count() == 6
        assert win.tabs.tabText(1) == "2. 标注工作台"
        assert win.tabs.tabText(2) == "3. 自动智能标注"
        assert win.labeling_tab.to_review_btn.text() == "→智能标注"
        assert "3. 自动智能标注" in win.labeling_tab.to_review_btn.toolTip()
        review_group_titles = [
            box.title() for box in win.review_tab.findChildren(QGroupBox)
        ]
        assert "2. AI 大模型配置（全局共享）" in review_group_titles
        assert win.settings_btn.text() == "设置"
        assert not win.settings_btn.icon().isNull()
        assert win.labeling_tab.settings_store is win.settings_store
        assert win.review_tab.settings_store is win.settings_store
        assert win.labeling_tab.ensure_mounted() is True

        # 初始位于第 1 页（视频抽帧），工作台不可见，快捷键处于停用隔离态
        actions = list(win.labeling_tab._scoped_actions)
        assert len(actions) >= 4
        assert all(not act.isEnabled() for act in actions)

        # 切入第 2 页（标注工作台）后激活工作台内快捷键
        win.tabs.setCurrentIndex(1)
        qt_app.processEvents()
        assert all(
            act.isEnabled() and act.shortcutContext() == Qt.ShortcutContext.WidgetWithChildrenShortcut
            for act in actions
        )

        # 切离第 2 页后再次停用隔离
        win.tabs.setCurrentIndex(2)
        qt_app.processEvents()
        assert all(not act.isEnabled() for act in actions)
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_native_workbench_keyboard_shortcuts_and_tab_isolation(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """用真实按键验证原生工作台 R/W/E/A/D 快捷键生效、搜索框打字不误触、切至其他标签页不串键。"""
    frames_dir = tmp_path / "shortcut_frames"
    _write_sample_frame(frames_dir / "f1.jpg")
    _write_sample_frame(frames_dir / "f2.jpg")

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    win.activateWindow()
    qt_app.processEvents()
    try:
        win._on_open_in_workbench(str(frames_dir))
        qt_app.processEvents()

        assert win.tabs.currentIndex() == 1
        tab = win.labeling_tab
        assert qt_app.focusWidget() is tab.canvas
        assert tab.current_image_path() is not None
        assert tab.current_image_path().name == "f1.jpg"

        # 1) 工作台内按 D 切下一张、按 A 切回上一张、按 R 进入画矩形框模式、按 E 回到编辑模式
        QTest.keyClick(tab.canvas, Qt.Key.Key_D)
        qt_app.processEvents()
        assert tab.current_image_path().name == "f2.jpg"

        QTest.keyClick(tab.canvas, Qt.Key.Key_A)
        qt_app.processEvents()
        assert tab.current_image_path().name == "f1.jpg"

        QTest.keyClick(tab.canvas, Qt.Key.Key_R)
        qt_app.processEvents()
        assert tab.canvas.drawing() is True

        QTest.keyClick(tab.canvas, Qt.Key.Key_E)
        qt_app.processEvents()
        assert tab.canvas.editing() is True

        # 2) 聚焦工作台内文件搜索框打字 d、r 时走文本输入，不触发翻页或模式切换
        tab.file_search.setFocus()
        qt_app.processEvents()
        QTest.keyClick(tab.file_search, Qt.Key.Key_D)
        QTest.keyClick(tab.file_search, Qt.Key.Key_R)
        qt_app.processEvents()
        assert tab.file_search.text() == "dr"
        assert tab.canvas.editing() is True
        tab.file_search.clear()
        qt_app.processEvents()

        # 3) 切回第 1 页（视频抽帧）后按 D、R 不影响工作台状态
        win.tabs.setCurrentIndex(0)
        win.extract_tab.start_btn.setFocus()
        qt_app.processEvents()
        QTest.keyClick(win.extract_tab.start_btn, Qt.Key.Key_D)
        QTest.keyClick(win.extract_tab.start_btn, Qt.Key.Key_R)
        qt_app.processEvents()
        assert tab.current_image_path().name == "f1.jpg"
        assert tab.canvas.editing() is True
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_switching_next_image_with_long_path_does_not_resize_mainwindow(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证切换长路径/高分辨率图片时顶部省略状态栏不会抬高 minimumSizeHint 或动态改变主窗口尺寸。"""
    deep_dir = tmp_path / ("长路径测试目录_" * 6)
    _write_sample_frame(deep_dir / "img_001.jpg", size=(640, 480))
    long_name = "img_002_" + ("very_long_frame_filename_" * 5) + ".jpg"
    _write_sample_frame(deep_dir / long_name, size=(2560, 1440))

    win = _make_window(tmp_path)
    win.show()
    qt_app.processEvents()
    try:
        initial_size = win.size()
        initial_min_w = win.minimumSizeHint().width()
        assert win.labeling_tab.status_label.minimumSizeHint().width() == 80

        win.tabs.setCurrentIndex(1)
        qt_app.processEvents()
        wb_min_w = win.minimumSizeHint().width()
        assert wb_min_w <= initial_min_w
        assert win.labeling_tab.open_directory(deep_dir) is True
        qt_app.processEvents()
        size_after_first = win.size()
        assert size_after_first == initial_size

        assert win.labeling_tab.open_next_image() is True
        qt_app.processEvents()

        # 切换到超长路径的第二张大图后，主窗口尺寸与最小宽度保持不变，且全文保存在 full_text/toolTip 中
        assert win.size() == initial_size
        assert win.minimumSizeHint().width() == wb_min_w
        assert long_name in win.labeling_tab.status_label.full_text()
        assert long_name in win.labeling_tab.status_label.toolTip()
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_native_workbench_open_directory_classes_and_cross_tab_routing(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证 `open_directory`、`classes.txt` 预载、单图定位及数据集/智能标注页双向联动信号。"""
    frames_dir = tmp_path / "frames"
    img_a = frames_dir / "frame_001.jpg"
    img_b = frames_dir / "frame_002.jpg"
    _write_sample_frame(img_a)
    _write_sample_frame(img_b)

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("person\nhelmet\n", encoding="utf-8")

    win = _make_window(tmp_path)
    try:
        # 从「3. 自动智能标注」触发跳转至「2. 标注工作台」并定位第二张图
        win.tabs.setCurrentWidget(win.review_tab)
        win.review_tab.open_in_workbench.emit(
            str(frames_dir), str(classes_file), str(img_b)
        )

        assert win.tabs.currentIndex() == 1
        assert win.labeling_tab.current_directory() == frames_dir.resolve()
        assert win.labeling_tab.unique_label_list.count() == 2
        assert win.labeling_tab.current_image_path() == img_b.resolve()

        # 从「2. 标注工作台」发回「4. 数据集准备」与「3. 自动智能标注」
        win.labeling_tab.send_to_dataset.emit(str(frames_dir), str(classes_file))
        assert win.tabs.currentWidget() is win.dataset_tab
        assert win.tabs.tabText(win.tabs.currentIndex()) == "4. 数据集准备"
        assert Path(win.dataset_tab.images_picker.text()).resolve() == frames_dir.resolve()
        assert Path(win.dataset_tab.classes_picker.text()).resolve() == classes_file.resolve()

        win.labeling_tab.send_to_review.emit(str(frames_dir))
        assert win.tabs.currentWidget() is win.review_tab
        assert win.tabs.tabText(win.tabs.currentIndex()) == "3. 自动智能标注"
        assert Path(win.review_tab.images_picker.text()).resolve() == frames_dir.resolve()
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


class _CancellableThread(QThread):
    """模拟支持协作取消的后台任务线程，收到 `cancel()` 后在下一个检查点退出。"""

    def __init__(self) -> None:
        super().__init__()
        self._cancel = Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        while not self._cancel.wait(0.05):
            pass


def test_close_waits_for_running_workers(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证关闭主窗口时会请求后台线程停止，并在线程结束后才真正关闭，不在运行中析构 `QThread`。"""
    win = _make_window(tmp_path)
    worker = _CancellableThread()
    win.train_tab.worker = worker
    worker.start()
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *_a, **_k: QMessageBox.StandardButton.Yes)
    )
    win.show()
    try:
        win.close()
        # 首次关闭被忽略并进入等待；线程收到取消信号后退出，定时器随后触发真正关闭
        assert win._close_wait_timer.isActive() or not worker.isRunning()
        deadline = time.monotonic() + 5.0
        while win.isVisible() and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.02)
        assert not worker.isRunning()
        assert not win.isVisible()
    finally:
        worker.cancel()
        worker.wait(2000)


def test_native_workbench_full_edit_review_undo_sam_and_unsaved_guard(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证原生工作台的画框、几何微调、数字键改类、复制、撤销重做、AI 漏标横幅、SAM 收框回调与未保存拦截。"""
    frames_dir = tmp_path / "review_batch"
    img1 = frames_dir / "01_need_review.jpg"
    img2 = frames_dir / "02_clean.jpg"
    _write_sample_frame(img1, size=(400, 300))
    _write_sample_frame(img2, size=(400, 300))

    # 为第 1 张图写入含 LLM 漏标提示与审核说明的初始 .json
    init_json = {
        "version": "2.4.4",
        "flags": {"has_missing_hint": True, "missing_note": "画面右侧疑似漏标安全帽"},
        "shapes": [
            {
                "label": "worker",
                "score": 0.62,
                "points": [[20.0, 30.0], [140.0, 220.0]],
                "description": "relabeled: 修正为工人",
                "shape_type": "rectangle",
                "flags": {"llm_added": False, "box_refined": False},
            }
        ],
        "imagePath": img1.name,
        "imageData": None,
        "imageHeight": 300,
        "imageWidth": 400,
    }
    img1.with_suffix(".json").write_text(json.dumps(init_json, ensure_ascii=False), encoding="utf-8")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("worker\nhelmet\nvest\n", encoding="utf-8")

    win = _make_window(tmp_path)
    win.show()
    qt_app.processEvents()
    changed_dirs: list[str] = []
    win.labeling_tab.annotations_changed.connect(changed_dirs.append)
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir, classes_file=classes_file) is True
        qt_app.processEvents()

        # 1) 类别加载、AI 漏标提醒条自动亮起、对象列表与详情展示审核理由
        assert tab.unique_label_list.count() == 3
        assert tab.review_banner.isHidden() is False
        assert "漏标安全帽" in tab.review_banner_label.text()
        assert tab.shape_list.count() == 1
        tab.canvas.select_box(0, emit_signal=True)
        assert "修正为工人" in tab.box_detail_label.text()
        assert "0.620" in tab.box_detail_label.text()

        # 2) 数字键 2 将选中框快速改类为 helmet；画新框、几何微调、复制框与撤销/重做
        QTest.keyClick(tab.canvas, Qt.Key.Key_2)
        qt_app.processEvents()
        assert tab._doc is not None and tab._doc.boxes[0].label == "helmet"

        tab.canvas.box_drawn.emit(200.0, 40.0, 300.0, 160.0)
        assert len(tab._doc.boxes) == 2
        # 画框完成后不自动选中新框，避免连按数字键或 Del 误改/误删刚画好的框
        assert tab.canvas.selected_index() == -1
        assert tab.shape_list.selectedItems() == []
        tab.canvas.box_geometry_committed.emit(1, 210.0, 50.0, 310.0, 170.0)
        assert tab._doc.boxes[1].x1 == 210.0

        tab._duplicate_selected_box()
        assert len(tab._doc.boxes) == 3

        tab._undo()
        assert len(tab._doc.boxes) == 2
        tab._redo()
        assert len(tab._doc.boxes) == 3

        # 3) 模拟本地 SAM 收框结果回填与一键 Ctrl+Z 撤回
        tab._on_sam_refine_finished(str(img1.resolve()), {0: (25.0, 35.0, 130.0, 210.0)})
        assert tab._doc.boxes[0].x1 == 25.0
        assert tab._doc.boxes[0].flags.get("box_refined") is True
        tab._undo()
        assert tab._doc.boxes[0].x1 == 20.0

        # 4) 关闭自动保存后，测试未保存修改在取消关闭时拦截
        tab.auto_save_chk.setChecked(False)
        monkeypatch.setattr(
            QMessageBox, "question", staticmethod(lambda *_a, **_k: QMessageBox.StandardButton.Cancel)
        )
        assert tab.prepare_for_close() is False

        # 5) 按 F 一键「确认通过→下张」：清除漏标提醒、保存 .json 并发出变更通知、自动跳至第 2 张图
        tab.auto_save_chk.setChecked(True)
        QTest.keyClick(tab.canvas, Qt.Key.Key_F)
        qt_app.processEvents()
        assert tab.current_image_path() == img2.resolve()
        assert len(changed_dirs) >= 1

        saved_payload = json.loads(img1.with_suffix(".json").read_text(encoding="utf-8"))
        assert saved_payload["flags"]["verified"] is True
        assert saved_payload["flags"]["has_missing_hint"] is False
        assert len(saved_payload["shapes"]) == 3
        assert saved_payload["shapes"][0]["label"] == "helmet"

        # 第 2 张 0 框图按 F 同样写出显式空图负样本 .json
        QTest.keyClick(tab.canvas, Qt.Key.Key_F)
        qt_app.processEvents()
        empty_payload = json.loads(img2.with_suffix(".json").read_text(encoding="utf-8"))
        assert empty_payload["shapes"] == []
        assert empty_payload["flags"]["verified"] is True
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_annotation_canvas_mouse_draw_move_resize_overlap_and_zoom(
    qt_app: QApplication,
) -> None:
    """验证原生画布真实鼠标拖拽画框、四角圆点与直接拖边调框、整框平移、重叠框小面积优先点选与缩放。"""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QColor, QPixmap

    from yolo_studio.core.annotation_io import RectAnnotation
    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    canvas = AnnotationCanvasView()
    canvas.resize(600, 450)
    canvas.show()
    qt_app.processEvents()
    try:
        pix = QPixmap(400, 300)
        pix.fill(QColor("#334155"))
        canvas.set_image(pix, 400, 300)
        canvas.set_zoom(1.0)
        qt_app.processEvents()

        # 1) 绘制模式真实鼠标拉框触发 box_drawn
        drawn: list[tuple[float, float, float, float]] = []
        canvas.box_drawn.connect(lambda x1, y1, x2, y2: drawn.append((x1, y1, x2, y2)))
        canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        p_start = canvas.mapFromScene(QPointF(40.0, 50.0))
        p_end = canvas.mapFromScene(QPointF(160.0, 170.0))
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p_start)
        QTest.mouseMove(canvas.viewport(), p_end)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p_end)
        qt_app.processEvents()
        assert len(drawn) == 1
        assert drawn[0][0] == pytest.approx(40.0, abs=2.0)
        assert drawn[0][2] == pytest.approx(160.0, abs=2.0)

        # 2) 重叠框：大框包含小框，点击重叠区域优先选中面积更小的小框
        big_box = RectAnnotation("person", 20.0, 20.0, 300.0, 260.0)
        small_box = RectAnnotation("helmet", 100.0, 40.0, 180.0, 110.0)
        canvas.set_mode(AnnotationCanvasView.MODE_EDIT)
        canvas.set_boxes([big_box, small_box], selected_index=-1)
        hit_pt = canvas.mapFromScene(QPointF(140.0, 75.0))
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, hit_pt)
        qt_app.processEvents()
        assert canvas.selected_index() == 1

        # 3) 拖动已选中框的右下角手柄 (se) 扩大尺寸，验证提交几何变更
        committed: list[tuple[int, float, float, float, float]] = []
        canvas.box_geometry_committed.connect(
            lambda idx, x1, y1, x2, y2: committed.append((idx, x1, y1, x2, y2))
        )
        se_pt = canvas.mapFromScene(QPointF(180.0, 110.0))
        se_target = canvas.mapFromScene(QPointF(210.0, 140.0))
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, se_pt)
        QTest.mouseMove(canvas.viewport(), se_target)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, se_target)
        qt_app.processEvents()
        assert len(committed) == 1
        assert committed[0][0] == 1
        assert committed[0][3] == pytest.approx(210.0, abs=2.0)
        assert committed[0][4] == pytest.approx(140.0, abs=2.0)

        # 4) 缩放倍率与适应窗口正常工作
        canvas.zoom_by(1.5)
        assert canvas.zoom_factor() == pytest.approx(1.5, abs=0.05)
        canvas.fit_to_window()
        assert canvas.zoom_factor() > 0.0
    finally:
        canvas.close()


def test_gpu_guard_shared_device_and_eval_onnx_half_toggle(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证主窗口跨页共享 `DeviceInfo` 与 `GpuTaskGuard` 互斥保护，以及 `EvalTab` 的 ONNX 半精度自动置灰。"""
    warnings_shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _p, title, text: warnings_shown.append(f"{title}:{text}")),
    )

    win = _make_window(tmp_path)
    worker = _CancellableThread()
    try:
        # 三个标签页共享同一份硬件快照与互斥协调器
        assert win.train_tab.device_info is win.device_info
        assert win.review_tab.device_info is win.device_info
        assert win.eval_tab.device_info is win.device_info
        assert win.train_tab.gpu_guard is win.gpu_guard

        # 默认导出格式为 ONNX：FP16 复选框应自动置灰且未勾选；切换至 TorchScript 时仅在启用 GPU 下可用
        assert win.eval_tab.format_combo.currentData() == "onnx"
        assert not win.eval_tab.half_chk.isEnabled()
        assert not win.eval_tab.half_chk.isChecked()
        win.eval_tab.format_combo.setCurrentIndex(1)  # torchscript
        if win.eval_tab.device_ctrl.is_using_gpu():
            assert win.eval_tab.half_chk.isEnabled()
            win.eval_tab.half_chk.setChecked(True)
            # 在 TorchScript 下手动关闭 GPU 开关切为 CPU，FP16 亦自动取消并置灰
            win.eval_tab.device_ctrl.gpu_chk.setChecked(False)
            assert not win.eval_tab.half_chk.isEnabled()
            assert not win.eval_tab.half_chk.isChecked()
            win.eval_tab.device_ctrl.gpu_chk.setChecked(True)
            assert win.eval_tab.half_chk.isEnabled()
            win.eval_tab.half_chk.setChecked(True)
        else:
            assert not win.eval_tab.half_chk.isEnabled()
        win.eval_tab.format_combo.setCurrentIndex(0)  # 切回 onnx 自动取消勾选并置灰
        assert not win.eval_tab.half_chk.isEnabled()
        assert not win.eval_tab.half_chk.isChecked()

        # 绑定运行中的后台模型任务时，其他任务请求应被拦截；线程退出后自动放行
        worker.start()
        win.gpu_guard.bind(worker, "YOLO26 模型训练")
        assert win.gpu_guard.try_acquire(win, "模型推理预览") is False
        assert len(warnings_shown) == 1 and "YOLO26 模型训练" in warnings_shown[0]

        worker.cancel()
        worker.wait(2000)
        assert win.gpu_guard.try_acquire(win, "模型推理预览") is True
    finally:
        worker.cancel()
        worker.wait(2000)
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_async_video_probe_and_review_preview_cache(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证抽帧页通过后台线程异步探测视频列表，且审核页切换结果行复用 LRU 预览缓存。"""
    import cv2
    import numpy as np

    from yolo_studio.core import mllm_reviewer
    from yolo_studio.core.mllm_reviewer import CandidateBox, ImageReviewRecord

    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
    assert writer.isOpened()
    for _ in range(15):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    img_path = tmp_path / "rev.jpg"
    _write_sample_frame(img_path)

    render_calls = {"count": 0}
    orig_render = mllm_reviewer.render_review_comparison

    def _counting_render(rec: ImageReviewRecord, max_width: int = 1200) -> bytes:
        render_calls["count"] += 1
        return orig_render(rec, max_width=max_width)

    monkeypatch.setattr("yolo_studio.gui.tab_review.render_review_comparison", _counting_render)

    win = _make_window(tmp_path)
    try:
        # 1) 验证异步视频探测线程不阻塞主线程并将结果填入列表
        win.extract_tab._add_video_paths([video_path])
        assert win.extract_tab.probe_worker is not None
        deadline = time.monotonic() + 5.0
        while win.extract_tab.probe_worker.isRunning() and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.02)
        qt_app.processEvents()
        assert win.extract_tab.video_list.count() == 1
        assert "160x120" in win.extract_tab.video_list.item(0).text()

        # 2) 验证审核结果行重复点击时直接命中内存 LRU 缓存，不重复渲染
        rec = ImageReviewRecord(
            image_path=img_path,
            output_image_path=img_path,
            output_json_path=None,
            triage_bucket="auto_passed",
            before_boxes=[CandidateBox(box_id=0, label="person", x1=10, y1=10, x2=80, y2=80)],
            after_boxes=[CandidateBox(box_id=0, label="person", x1=10, y1=10, x2=80, y2=80, status="kept")],
            kept_count=1,
        )
        win.review_tab._on_progress(1, 1, rec)
        win.review_tab._on_row_selected(0)
        win.review_tab._on_row_selected(0)
        assert render_calls["count"] == 1
    finally:
        if win.extract_tab.probe_worker and win.extract_tab.probe_worker.isRunning():
            win.extract_tab.probe_worker.cancel()
            win.extract_tab.probe_worker.wait(2000)
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_lazy_init_fast_startup_and_async_device_probe_and_cross_tab_open(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证 `lazy_init=True` 首屏秒开、原生工作台即刻就绪、异步探测无损刷新设备状态及跨页联动打开目录。"""
    frames_dir = tmp_path / "lazy_frames"
    _write_sample_frame(frames_dir / "f001.jpg")

    win = _make_window(tmp_path, lazy_init=True)
    try:
        # 1) 首屏秒开阶段：原生标注工作台无需重型依赖即刻就绪，设备处于后台探测态
        assert win.labeling_tab.ensure_mounted() is True
        assert win.device_info.probing is True
        assert "正在后台检测" in win.train_tab.hw_label.text()

        # 模拟用户在探测返回前手动改写了第 6 页的运行设备
        win.eval_tab.device_ctrl.set_device("custom:1")

        # 2) 启动后台硬件探测并等待信号回传
        win.start_background_warmup()
        assert win._device_probe_worker is not None
        deadline = time.monotonic() + 10.0
        while win._device_probe_worker.isRunning() and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.02)
        qt_app.processEvents()

        assert win.device_info.probing is False
        assert win.train_tab.device_info is win.device_info
        assert win.labeling_tab.device_info is win.device_info
        assert "正在后台检测" not in win.train_tab.hw_label.text()
        assert win.train_tab.device_ctrl.device() == win.device_info.recommended_device
        # 用户手动修改过的设备值不被后台探测覆盖
        assert win.eval_tab.device_ctrl.device() == "custom:1"

        # 3) 从第 1 页发送抽帧目录时，自动跳转第 2 页原生工作台并打开目录
        assert win.tabs.currentIndex() == 0
        win.extract_tab.send_frames_dir.emit(str(frames_dir))
        assert win.tabs.currentIndex() == 1
        assert win.labeling_tab.current_directory() == frames_dir.resolve()
    finally:
        if win._device_probe_worker and win._device_probe_worker.isRunning():
            win._device_probe_worker.wait(3000)
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_train_tab_hyperparameter_presets_and_config_builder(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证训练标签页场景预设联动、手动微调自动切换“自定义”状态，以及附加超参数组装与语法校验。"""
    from yolo_studio.gui.tab_train import TrainTab

    yaml_file = tmp_path / "data.yaml"
    yaml_file.write_text("names: [icon]\n", encoding="utf-8")

    tab = TrainTab(workspace_root=tmp_path)
    try:
        tab.set_data_yaml(str(yaml_file))
        # 默认为通用自然场景预设
        assert tab.preset_combo.currentData() == "default"
        assert tab.mosaic_spin.value() == pytest.approx(1.0)
        assert tab.nbs_spin.value() == 64

        # 切换到游戏/UI 弱增强预设，所有关联控件自动同步
        game_idx = tab.preset_combo.findData("game_ui")
        assert game_idx >= 0
        tab.preset_combo.setCurrentIndex(game_idx)
        qt_app.processEvents()

        assert tab.optimizer_combo.currentData() == "AdamW"
        assert tab.lr0_spin.value() == pytest.approx(0.001)
        assert tab.lrf_spin.value() == pytest.approx(0.05)
        assert tab.nbs_spin.value() == 16
        assert tab.mosaic_spin.value() == pytest.approx(0.0)
        assert tab.scale_spin.value() == pytest.approx(0.15)
        assert tab.translate_spin.value() == pytest.approx(0.03)
        assert tab.hsv_s_spin.value() == pytest.approx(0.2)

        # 手动修改单个增强参数后，预设下拉框自动切为 custom
        tab.scale_spin.setValue(0.20)
        qt_app.processEvents()
        assert tab.preset_combo.currentData() == "custom"

        # 填写附加超参数并构建 TrainConfig
        tab.epochs_spin.setValue(160)
        tab.patience_spin.setValue(160)
        tab.imgsz_combo.setCurrentText("960")
        tab.batch_spin.setValue(4)
        tab.workers_spin.setValue(0)
        tab.amp_chk.setChecked(False)
        tab.plots_chk.setChecked(False)
        tab.extra_args_edit.setPlainText("box=7.5, weight_decay=0.0005")

        cfg = tab.build_train_config()
        assert cfg.optimizer == "AdamW"
        assert cfg.lr0 == pytest.approx(0.001)
        assert cfg.lrf == pytest.approx(0.05)
        assert cfg.nbs == 16
        assert cfg.mosaic == pytest.approx(0.0)
        assert cfg.scale == pytest.approx(0.20)
        assert cfg.amp is False
        assert cfg.plots is False
        assert cfg.extra_args == {"box": 7.5, "weight_decay": 0.0005}

        # 非法附加参数在构建阶段立即抛出中文 ValueError
        tab.extra_args_edit.setPlainText("invalid_arg_without_sep")
        with pytest.raises(ValueError, match="分隔符"):
            tab.build_train_config()
    finally:
        tab.close()


def test_train_tab_guard_states_extra_validation_and_collapsible_panel(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证防呆联动禁用态（auto 置灰 LR0、自定义权重置灰官方模型、Mosaic=0 置灰 CloseMosaic）、实时附加校验与增强区折叠。"""
    from yolo_studio.gui.tab_train import TrainTab

    tab = TrainTab(workspace_root=tmp_path)
    try:
        # 1) 默认 optimizer=auto 时 LR0 自动置灰并带提示标签
        assert tab.optimizer_combo.currentData() == "auto"
        assert tab.lr0_spin.isEnabled() is False
        assert "自动" in tab.lr0_label.text()

        # 切换为 AdamW 后 LR0 恢复可编辑
        adamw_idx = tab.optimizer_combo.findData("AdamW")
        tab.optimizer_combo.setCurrentIndex(adamw_idx)
        qt_app.processEvents()
        assert tab.lr0_spin.isEnabled() is True
        assert tab.lr0_label.text() == "LR0:"

        # 2) 自定义权重路径非空时置灰官方预训练模型下拉框，清空后恢复
        assert tab.model_combo.isEnabled() is True
        tab.custom_model_edit.setText(str(tmp_path / "custom.pt"))
        qt_app.processEvents()
        assert tab.model_combo.isEnabled() is False
        tab.custom_model_edit.clear()
        qt_app.processEvents()
        assert tab.model_combo.isEnabled() is True

        # 3) Mosaic 为 0 时置灰 CloseMosaic，调大后恢复
        tab.mosaic_spin.setValue(0.0)
        qt_app.processEvents()
        assert tab.close_mosaic_spin.isEnabled() is False
        tab.mosaic_spin.setValue(0.5)
        qt_app.processEvents()
        assert tab.close_mosaic_spin.isEnabled() is True

        # 4) 折叠与展开增强区并展示摘要
        assert tab.aug_body.isHidden() is False
        tab.toggle_aug_btn.click()
        qt_app.processEvents()
        assert tab.aug_body.isHidden() is True
        assert "展开" in tab.toggle_aug_btn.text()
        assert "Mosaic=0.50" in tab.aug_summary_label.text()
        tab.toggle_aug_btn.click()
        qt_app.processEvents()
        assert tab.aug_body.isHidden() is False

        # 5) 附加参数实时状态校验：合法项、覆盖提醒、语法错误
        assert tab.extra_args_status_label.isHidden() is True
        tab.extra_args_edit.setPlainText("box=7.5")
        qt_app.processEvents()
        assert tab.extra_args_status_label.isHidden() is False
        assert "已解析 1 项" in tab.extra_args_status_label.text()

        tab.extra_args_edit.setPlainText("box=7.5, mosaic=0.2")
        qt_app.processEvents()
        assert "覆盖上方界面设置: mosaic" in tab.extra_args_status_label.text()

        tab.extra_args_edit.setPlainText("broken_without_sep")
        qt_app.processEvents()
        assert "语法错误" in tab.extra_args_status_label.text()
    finally:
        tab.close()


def test_train_tab_import_export_json_reset_and_qsettings_persistence(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证训练参数 JSON 导入回填、往返导出、恢复默认，以及在异步硬件探测场景下的 QSettings 持久记忆。"""
    from PyQt6.QtCore import QSettings

    from yolo_studio.core.trainer import DeviceInfo, parse_train_arguments_text
    from yolo_studio.gui.tab_train import TrainTab

    ini_path = tmp_path / "train_settings.ini"
    settings = QSettings(str(ini_path), QSettings.Format.IniFormat)

    gpu_info = DeviceInfo(
        cuda_available=True,
        device_count=1,
        device_name="Mock RTX 3060",
        vram_gb=6.0,
        recommended_device="0",
        probing=False,
    )
    probing_info = DeviceInfo(
        cuda_available=False,
        device_count=0,
        device_name="正在后台检测计算设备...",
        vram_gb=0.0,
        recommended_device="cpu",
        probing=True,
    )

    sample_json = """
    "arguments": {
      "data": "C:\\\\other_project\\\\data.yaml",
      "epochs": 160,
      "imgsz": 960,
      "batch": 4,
      "nbs": 16,
      "device": 0,
      "workers": 0,
      "project": "C:\\\\other_project\\\\runs",
      "name": "gpu-training",
      "exist_ok": false,
      "pretrained": true,
      "optimizer": "AdamW",
      "lr0": 0.001,
      "lrf": 0.05,
      "warmup_epochs": 3.0,
      "patience": 160,
      "seed": 0,
      "deterministic": true,
      "amp": false,
      "cache": false,
      "plots": false,
      "save": true,
      "val": true,
      "mosaic": 0.0,
      "mixup": 0.0,
      "cutmix": 0.0,
      "copy_paste": 0.0,
      "degrees": 0.0,
      "shear": 0.0,
      "perspective": 0.0,
      "translate": 0.03,
      "scale": 0.15,
      "flipud": 0.0,
      "fliplr": 0.5,
      "hsv_h": 0.01,
      "hsv_s": 0.2,
      "hsv_v": 0.2,
      "box": 7.5
    },
    """

    tab1 = TrainTab(workspace_root=tmp_path, device_info=gpu_info)
    try:
        orig_yaml = tab1.yaml_picker.text()
        applied, extra_keys = tab1.import_arguments_from_text(sample_json, include_paths=False)
        assert "epochs" in applied and "optimizer" in applied
        assert extra_keys == ["box"]
        # 路径默认受保护不覆盖，且自动识别为 game_ui 预设
        assert tab1.yaml_picker.text() == orig_yaml
        assert tab1.preset_combo.currentData() == "game_ui"
        assert tab1.epochs_spin.value() == 160
        assert tab1.imgsz_combo.currentText() == "960"
        assert tab1.batch_spin.value() == 4
        assert tab1.nbs_spin.value() == 16
        assert tab1.workers_spin.value() == 0
        assert tab1.amp_chk.isChecked() is False
        assert tab1.plots_chk.isChecked() is False
        assert tab1.close_mosaic_spin.value() == 0
        assert tab1.close_mosaic_spin.isEnabled() is False

        # 导出 JSON 可无损往返解析
        exported = tab1.export_arguments_json()
        re_parsed = parse_train_arguments_text(exported)
        assert re_parsed["epochs"] == 160
        assert re_parsed["optimizer"] == "AdamW"
        assert re_parsed["box"] == 7.5

        # 折叠增强区并持久化
        tab1.set_aug_panel_expanded(False)
        tab1.save_settings(settings)
        settings.sync()
    finally:
        tab1.close()

    # 模拟下次以 lazy_init (probing=True) 启动并恢复持久化，再完成异步 GPU 探测
    tab2 = TrainTab(workspace_root=tmp_path, device_info=probing_info)
    try:
        tab2.restore_settings(settings)
        tab2.apply_device_info(gpu_info)

        assert tab2.preset_combo.currentData() == "game_ui"
        assert tab2.epochs_spin.value() == 160
        assert tab2.batch_spin.value() == 4  # 不被探测返回的默认 16 覆盖
        assert tab2.amp_chk.isChecked() is False  # 不被探测返回的默认 True 覆盖
        assert tab2.device_ctrl.device() == "0"
        assert tab2.aug_body.isHidden() is True
        assert '"box": 7.5' in tab2.extra_args_edit.toPlainText()

        # 一键恢复默认
        tab2.reset_defaults()
        assert tab2.preset_combo.currentData() == "default"
        assert tab2.epochs_spin.value() == 100
        assert tab2.batch_spin.value() == 16
        assert tab2.amp_chk.isChecked() is True
        assert tab2.lr0_spin.isEnabled() is False
        assert tab2.extra_args_edit.toPlainText() == ""
    finally:
        tab2.close()


def test_compute_device_control_across_tabs_4_5_6_and_multi_gpu_and_amp_fp16_guards(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证统一设备控件在单卡/多卡/无卡状态下的展示与交互，以及 4/5/6 页的联动防呆与梯度累积换算。"""
    from yolo_studio.core.trainer import DeviceInfo
    from yolo_studio.gui.tab_eval import EvalTab
    from yolo_studio.gui.tab_review import MllmReviewTab
    from yolo_studio.gui.tab_train import TrainTab

    single_gpu = DeviceInfo(
        cuda_available=True,
        device_count=1,
        device_name="Mock RTX 3060",
        vram_gb=6.0,
        recommended_device="0",
        gpu_devices=(("0", "Mock RTX 3060", 6.0),),
    )
    multi_gpu = DeviceInfo(
        cuda_available=True,
        device_count=2,
        device_name="Mock RTX 4090",
        vram_gb=24.0,
        recommended_device="0",
        gpu_devices=(("0", "Mock RTX 4090", 24.0), ("1", "Mock RTX 3060", 6.0)),
    )
    cpu_only = DeviceInfo(
        cuda_available=False,
        device_count=0,
        device_name="CPU",
        vram_gb=0.0,
        recommended_device="cpu",
        gpu_devices=(),
    )

    # 1) 标签页 5（训练页）：单卡隐藏多卡下拉、切 CPU 联动置灰 AMP 且切回 GPU 恢复、实时梯度累积换算、多卡可选 0,1
    train_tab = TrainTab(workspace_root=tmp_path, device_info=single_gpu)
    try:
        assert train_tab.device_ctrl.gpu_chk.isChecked() is True
        assert train_tab.device_ctrl.gpu_combo.isHidden() is True
        assert train_tab.device_ctrl.device() == "0"
        assert train_tab.amp_chk.isEnabled() is True
        assert train_tab.amp_chk.isChecked() is True

        # 梯度累积实时换算：默认 batch=16, nbs=64 -> 每 4 步；改 batch=4, nbs=16 -> 每 4 步；batch=-1 -> AutoBatch
        assert train_tab.accum_hint_label.text() == "每 4 步更新"
        train_tab.batch_spin.setValue(4)
        train_tab.nbs_spin.setValue(32)
        assert train_tab.accum_hint_label.text() == "每 8 步更新"
        train_tab.batch_spin.setValue(-1)
        assert "AutoBatch" in train_tab.accum_hint_label.text()

        # 取消勾选 GPU -> 切为 CPU，AMP 自动取消并置灰；再勾回 GPU -> 自动恢复 AMP 勾选状态
        train_tab.device_ctrl.gpu_chk.setChecked(False)
        qt_app.processEvents()
        assert train_tab.device_ctrl.device() == "cpu"
        assert train_tab.amp_chk.isEnabled() is False
        assert train_tab.amp_chk.isChecked() is False
        assert "CPU" in train_tab.hw_label.text()

        train_tab.device_ctrl.gpu_chk.setChecked(True)
        qt_app.processEvents()
        assert train_tab.device_ctrl.device() == "0"
        assert train_tab.amp_chk.isEnabled() is True
        assert train_tab.amp_chk.isChecked() is True

        # JSON 导入 device="cpu" 自动联动顶部 GPU 开关
        train_tab.import_arguments_from_text('{"device": "cpu", "epochs": 20}')
        assert train_tab.device_ctrl.gpu_chk.isChecked() is False
        assert train_tab.device_ctrl.device() == "cpu"

        # 切换为多卡硬件快照并重置：自动显现多卡下拉并支持全部多卡并行 (0,1)
        train_tab.apply_device_info(multi_gpu)
        train_tab.device_ctrl.reset_to_recommended()
        assert train_tab.device_ctrl.gpu_combo.isHidden() is False
        all_idx = train_tab.device_ctrl.gpu_combo.findData("0,1")
        assert all_idx >= 0
        train_tab.device_ctrl.gpu_combo.setCurrentIndex(all_idx)
        assert train_tab.device_ctrl.device() == "0,1"
    finally:
        train_tab.close()

    # 2) 标签页 3（自动智能标注页）：单卡行内紧凑开关，切至已有 .json 模式时随推理参数一并禁用；无卡环境置灰 CPU
    review_tab = MllmReviewTab(workspace_root=tmp_path, device_info=single_gpu)
    try:
        assert review_tab.yolo_device_ctrl.device() == "0"
        assert review_tab.yolo_device_ctrl.status_label.isHidden() is True
        review_tab.source_mode_combo.setCurrentIndex(1)  # EXISTING_JSON
        qt_app.processEvents()
        assert review_tab.yolo_device_ctrl.isEnabled() is False
        review_tab.source_mode_combo.setCurrentIndex(0)  # YOLO_PREDICT
        qt_app.processEvents()
        assert review_tab.yolo_device_ctrl.isEnabled() is True

        review_tab.apply_device_info(cpu_only)
        assert review_tab.yolo_device_ctrl.gpu_chk.isEnabled() is False
        assert review_tab.yolo_device_ctrl.device() == "cpu"
    finally:
        review_tab.close()

    # 3) 标签页 6（验证/推理/导出页）：全局运行设备开关 + 切 CPU 联动置灰 TorchScript FP16 导出
    eval_tab = EvalTab(workspace_root=tmp_path, device_info=single_gpu)
    try:
        assert eval_tab.device_ctrl.device() == "0"
        eval_tab.format_combo.setCurrentIndex(1)  # torchscript
        qt_app.processEvents()
        assert eval_tab.half_chk.isEnabled() is True
        eval_tab.half_chk.setChecked(True)

        eval_tab.device_ctrl.gpu_chk.setChecked(False)
        qt_app.processEvents()
        assert eval_tab.device_ctrl.device() == "cpu"
        assert eval_tab.half_chk.isEnabled() is False
        assert eval_tab.half_chk.isChecked() is False

        eval_tab.device_ctrl.gpu_chk.setChecked(True)
        qt_app.processEvents()
        assert eval_tab.half_chk.isEnabled() is True
    finally:
        eval_tab.close()


def test_review_tab_box_refine_filters_history_report_and_persistence(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证第 3 页边框修正模式联动、高置信度阈值角色切换、环境变量提示、分流筛选、历史报告加载与持久化记忆。"""
    import json

    from yolo_studio.core.mllm_reviewer import (
        BoxDecision,
        BoxRefineMode,
        CandidateBox,
        MllmProvider,
        MllmReviewConfig,
        MllmReviewResponse,
        ReviewSourceMode,
        run_mllm_review,
    )
    from yolo_studio.core.trainer import DeviceInfo
    from yolo_studio.gui.tab_review import MllmReviewTab

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ini_path = tmp_path / "review_settings.ini"
    settings = QSettings(str(ini_path), QSettings.Format.IniFormat)
    gpu_info = DeviceInfo(
        cuda_available=True,
        device_count=1,
        device_name="Mock RTX 3060",
        vram_gb=6.0,
        recommended_device="0",
        gpu_devices=(("0", "Mock RTX 3060", 6.0),),
    )

    # 先离线跑出一份包含 auto_passed / llm_fixed(含收框) / need_review 的真实审核报告
    in_dir = tmp_path / "imgs"
    out_dir = tmp_path / "reviewed"
    for name in ("a_pass.jpg", "b_tight.jpg", "c_need.jpg"):
        p = in_dir / name
        _write_sample_frame(p, (400, 200))
        payload = {
            "shapes": [
                {
                    "label": "target",
                    "score": 0.45,
                    "points": [[40.0, 20.0], [160.0, 180.0]],
                    "shape_type": "rectangle",
                }
            ],
            "imageWidth": 400,
            "imageHeight": 200,
        }
        p.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")

    class _StubClient:
        def __init__(self) -> None:
            self.idx = 0
            self.resps = [
                MllmReviewResponse(box_reviews=[BoxDecision(box_id=0, action="keep", box_quality="tight")]),
                MllmReviewResponse(
                    box_reviews=[
                        BoxDecision(
                            box_id=0,
                            action="keep",
                            box_quality="loose",
                            refined_box_2d=[200, 220, 820, 780],
                            reason="tighten",
                        )
                    ]
                ),
                MllmReviewResponse(
                    box_reviews=[BoxDecision(box_id=0, action="keep", box_quality="tight")],
                    has_missing=True,
                    missing_note="missed one",
                ),
            ]

        def review_image(self, *_args, **_kwargs):
            r = self.resps[self.idx]
            self.idx += 1
            return r

    run_mllm_review(
        MllmReviewConfig(
            images_dir=in_dir,
            output_dir=out_dir,
            source_mode=ReviewSourceMode.EXISTING_JSON,
            allowed_classes=["target"],
            max_workers=1,
            box_refine_mode=BoxRefineMode.MLLM_CROP,
        ),
        client_override=_StubClient(),
    )

    tab1 = MllmReviewTab(workspace_root=tmp_path, device_info=gpu_info)
    try:
        # 1) 默认输出目录、默认纯本地基准模型模式与勾选 LLM 二次质检后的全局 AI 摘要卡片
        assert Path(tab1.output_picker.text()) == (tmp_path / "data" / "smart_labeled").resolve()
        assert tab1.yolo_llm_review_chk.isChecked() is False
        assert tab1.yolo_conf_spin.value() == pytest.approx(0.25)
        assert tab1.start_btn.text() == "开始基准模型预标"
        assert "基准 .pt" in tab1.source_mode_hint_label.text()
        assert "纯本地基准模型" in tab1.llm_summary_label.text()
        assert tab1.llm_group.isEnabled() is False
        assert "自动通过" in tab1.high_conf_label.text()
        assert tab1.high_conf_spin.minimumWidth() >= 100  # 防止 Win11 并排箭头截断两位小数
        assert tab1.ann_picker.isHidden() is True

        # 勾选基准模型「启用 LLM 二次质检」后激活全局 AI 摘要卡片与缺失环境变量提示
        tab1.yolo_llm_review_chk.setChecked(True)
        qt_app.processEvents()
        assert tab1.llm_group.isEnabled() is True
        assert tab1.start_btn.text() == "开始 LLM 智能标注"
        assert "Google Gemini" in tab1.llm_summary_label.text()
        assert "AI 设置" in tab1.open_ai_settings_btn.text()
        assert "未检测到环境变量 GEMINI_API_KEY" in tab1.api_key_status_label.text()

        tab1.set_images_dir(str(in_dir))
        assert "3 张图片" in tab1.images_count_label.text()

        # 1b) 递归开关紧贴图片目录、默认勾选；取消后子目录有图而顶层无图时醒目提示
        assert tab1.recursive_chk.isChecked()
        assert tab1.recursive_chk.parentWidget() is tab1.images_picker.parentWidget()
        nested_root = tmp_path / "nested_frames"
        _write_sample_frame(nested_root / "video-001" / "f1.jpg")
        _write_sample_frame(nested_root / "video-002" / "f2.jpg")
        tab1.set_images_dir(str(nested_root))
        assert "共 2 张图片（含子目录）" in tab1.images_count_label.text()
        tab1.recursive_chk.setChecked(False)
        tab1._refresh_images_count()
        assert "请勾选「包含子目录」" in tab1.images_count_label.text()
        tab1.recursive_chk.setChecked(True)
        tab1.set_images_dir(str(in_dir))

        # 切到 EXISTING_JSON 隐藏权重与推理参数行、显示已有标注目录行并更新模式提示；
        # 更新全局 AI 配置为 OpenAI 兼容本地接口时，摘要与凭据提示即时联动刷新
        tab1.source_mode_combo.setCurrentIndex(1)
        tab1.settings_store.update(
            provider=MllmProvider.OPENAI_COMPAT,
            base_url="http://127.0.0.1:11434/v1",
            model_name="qwen2.5-vl",
        )
        qt_app.processEvents()
        assert ".json" in tab1.source_mode_hint_label.text()
        assert tab1.weights_picker.isHidden() is True
        assert tab1.yolo_params_widget.isHidden() is True
        assert tab1.ann_picker.isHidden() is False
        assert "OpenAI 兼容" in tab1.llm_summary_label.text()
        assert "127.0.0.1:11434" in tab1.llm_summary_label.text()
        assert "本地/局域网" in tab1.api_key_status_label.text()
        tab1.source_mode_combo.setCurrentIndex(0)
        tab1.settings_store.reset_defaults()
        qt_app.processEvents()

        # 2) 默认开启漏标检查 + 局部裁剪 -> 阈值角色为“优先裁剪 <”；关掉裁剪 -> 禁用；关掉漏标 -> 恢复“免审阈值 ≥”
        assert "优先裁剪" in tab1.high_conf_label.text()
        tab1.crops_chk.setChecked(False)
        qt_app.processEvents()
        assert tab1.high_conf_spin.isEnabled() is False
        tab1.check_missing_chk.setChecked(False)
        qt_app.processEvents()
        assert tab1.high_conf_spin.isEnabled() is True
        assert "免审阈值" in tab1.high_conf_label.text()

        # 2b) 小批量试跑 5 张快捷按钮与上限微调框联动
        assert tab1.max_images_spin.value() == 0
        tab1.trial_5_btn.setChecked(True)
        qt_app.processEvents()
        assert tab1.max_images_spin.value() == 5
        assert tab1._build_current_config().max_images == 5
        tab1.max_images_spin.setValue(2)
        qt_app.processEvents()
        assert tab1.trial_5_btn.isChecked() is False
        assert "仅处理前 2 张" in tab1.images_count_label.text()

        # 3) 边框紧贴修正模式联动与动态人话说明：SAM_LOCAL 显示 SAM 行，MLLM_CROP 强制勾选并锁定局部裁剪
        assert tab1.sam_row_widget.isHidden() is True
        assert "保持原有框坐标不变" in tab1.refine_hint_label.text()
        sam_idx = tab1.refine_mode_combo.findData(BoxRefineMode.SAM_LOCAL)
        tab1.refine_mode_combo.setCurrentIndex(sam_idx)
        qt_app.processEvents()
        assert tab1.sam_row_widget.isHidden() is False
        assert "SAM" in tab1.refine_hint_label.text()

        crop_idx = tab1.refine_mode_combo.findData(BoxRefineMode.MLLM_CROP)
        tab1.refine_mode_combo.setCurrentIndex(crop_idx)
        qt_app.processEvents()
        assert tab1.sam_row_widget.isHidden() is True
        assert tab1.crops_chk.isChecked() is True
        assert tab1.crops_chk.isEnabled() is False
        assert "局部放大图" in tab1.refine_hint_label.text()

        # 4) 加载历史审核报告并验证分流筛选、对比预览、逐框判定理由详情与一键精修按钮
        tab1.load_history_report(out_dir / "review_report.json")
        qt_app.processEvents()
        assert tab1.result_table.rowCount() == 3
        assert "全部 (3)" in tab1.filter_buttons["all"].text()
        assert "已删改/收框 (1)" in tab1.filter_buttons["llm_fixed"].text()
        assert "待复核 (1)" in tab1.filter_buttons["need_review"].text()
        assert tab1.send_ds_btn.isEnabled() is True
        assert tab1.open_selected_btn.isEnabled() is False

        # 筛选仅看待复核：只显示第 2 行，前两行隐藏
        tab1.set_result_filter("need_review")
        assert tab1.result_table.isRowHidden(0) is True
        assert tab1.result_table.isRowHidden(1) is True
        assert tab1.result_table.isRowHidden(2) is False
        # 单击含收框记录的行（row=1），能正常渲染对比图、展示收框详情并激活“在工作台精修此图”按钮
        tab1.set_result_filter("all")
        tab1._on_row_selected(1)
        assert tab1.preview_label.pixmap() is not None and not tab1.preview_label.pixmap().isNull()
        assert "b_tight.jpg" in tab1.detail_label.text()
        assert "已收框" in tab1.detail_label.text()
        assert tab1.open_selected_btn.isEnabled() is True

        emitted: list[tuple[str, str, str]] = []
        tab1.open_in_workbench.connect(lambda d, c, f: emitted.append((d, c, f)))
        tab1.open_selected_btn.click()
        assert len(emitted) == 1
        assert emitted[0][2].endswith("b_tight.jpg")

        # 5) 持久化策略（含 yolo_enable_llm_review 与 max_images；手动填入的明文 API Key 不落盘）
        tab1.refine_mode_combo.setCurrentIndex(sam_idx)
        tab1.sam_refine_all_chk.setChecked(True)
        tab1.max_images_spin.setValue(5)
        tab1.classes_edit.setText("hero, boss")
        tab1.guideline_edit.setText("紧贴主体边缘")
        tab1.settings_store.update(api_key="secret-key-should-not-persist")
        tab1.save_settings(settings)
        settings.sync()
    finally:
        tab1.close()

    tab2 = MllmReviewTab(workspace_root=tmp_path, device_info=gpu_info)
    try:
        tab2.restore_settings(settings)
        assert tab2.yolo_llm_review_chk.isChecked() is True
        assert tab2.refine_mode_combo.currentData() == BoxRefineMode.SAM_LOCAL
        assert tab2.sam_refine_all_chk.isChecked() is True
        assert tab2.sam_row_widget.isHidden() is False
        assert tab2.max_images_spin.value() == 5
        assert tab2.trial_5_btn.isChecked() is True
        assert tab2.classes_edit.text() == "hero, boss"
        assert tab2.guideline_edit.text() == "紧贴主体边缘"
        assert tab2.settings_store.preferences.api_key == ""  # 明文 API Key 绝不持久化
    finally:
        tab2.close()


def test_annotation_canvas_anchor_zoom_bounds_sharpness_and_pan_channels(
    qt_app: QApplication,
) -> None:
    """验证鼠标锚点缩放、高倍像素锐化、软边界防拖丢、多通道平移、防抖阈值与小框自适应手柄。"""
    import math
    from PyQt6.QtCore import QPoint, QPointF
    from PyQt6.QtGui import QColor, QPixmap, QWheelEvent

    from yolo_studio.core.annotation_io import RectAnnotation
    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    canvas = AnnotationCanvasView()
    canvas.resize(900, 600)
    canvas.show()
    qt_app.processEvents()
    try:
        pix = QPixmap(1920, 1080)
        pix.fill(QColor("#334155"))
        canvas.set_image(pix, 1920, 1080)
        qt_app.processEvents()

        # 1) 在图像右上角边缘点 (1850, 60) 连续滚轮放大 10 次，目标始终留在指针下方（误差 < 1.5px）
        target_scene = QPointF(1850.0, 60.0)
        target_vp = canvas.mapFromScene(target_scene)
        for _ in range(10):
            wev = QWheelEvent(
                QPointF(target_vp),
                QPointF(canvas.viewport().mapToGlobal(target_vp)),
                QPoint(0, 0),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            canvas.wheelEvent(wev)
            qt_app.processEvents()
        after_scene = canvas._map_view_to_scene_f(QPointF(target_vp))
        drift = math.hypot(after_scene.x() - target_scene.x(), after_scene.y() - target_scene.y())
        assert canvas.zoom_factor() >= AnnotationCanvasView.PIXEL_SHARP_ZOOM
        assert drift < 1.5
        # 高倍自动切换最近邻清晰像素渲染，缩回低倍后恢复平滑抗锯齿
        assert canvas._pixmap_item.transformationMode() == Qt.TransformationMode.FastTransformation
        canvas.set_zoom(1.0)
        qt_app.processEvents()
        assert canvas._pixmap_item.transformationMode() == Qt.TransformationMode.SmoothTransformation

        # 2) 充裕画布留白允许把右下角拖至视口中心，且过界平移受软边界保护不会拖丢图像
        canvas.set_zoom(2.0)
        qt_app.processEvents()
        canvas._set_view_center(QPointF(1920.0, 1080.0), clamp=True)
        qt_app.processEvents()
        center_corner = canvas._get_view_center_scene()
        assert center_corner.x() == pytest.approx(1920.0, abs=2.0)
        assert center_corner.y() == pytest.approx(1080.0, abs=2.0)
        canvas._set_view_center(QPointF(9999.0, 9999.0), clamp=True)
        qt_app.processEvents()
        assert canvas._get_view_center_scene().x() <= 1922.0
        assert canvas._get_view_center_scene().y() <= 1082.0

        # 3) 编辑模式拖拽空白 >=4px 平移画布且保留选中框；轻点空白 <4px 才取消选中
        box = RectAnnotation("person", 200.0, 200.0, 420.0, 420.0)
        small_box = RectAnnotation("dot", 600.0, 250.0, 616.0, 266.0)
        canvas.set_boxes([box, small_box], selected_index=0)
        canvas.set_zoom(1.0)
        canvas._set_view_center(QPointF(960.0, 540.0), clamp=True)
        qt_app.processEvents()
        before_center = canvas._get_view_center_scene()

        blank_p1 = QPoint(80, 80)
        blank_p2 = QPoint(180, 160)
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, blank_p1)
        QTest.mouseMove(canvas.viewport(), blank_p2)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, blank_p2)
        qt_app.processEvents()
        after_pan_center = canvas._get_view_center_scene()
        assert canvas.selected_index() == 0
        assert math.hypot(after_pan_center.x() - before_center.x(), after_pan_center.y() - before_center.y()) > 80.0

        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(80, 80))
        qt_app.processEvents()
        assert canvas.selected_index() == -1

        # 4) 抓手模式 (MODE_PAN) 下即使按在目标框上拖动，也是平移画布而不误移框
        canvas.select_box(0, emit_signal=False)
        canvas.set_mode(AnnotationCanvasView.MODE_PAN)
        assert canvas.panning_mode() is True
        committed: list[tuple[int, float, float, float, float]] = []
        canvas.box_geometry_committed.connect(lambda *a: committed.append(a))
        box_vp = canvas.mapFromScene(QPointF(300.0, 300.0))
        box_vp_end = QPoint(box_vp.x() + 60, box_vp.y() + 40)
        center_before_pan = canvas._get_view_center_scene()
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, box_vp)
        QTest.mouseMove(canvas.viewport(), box_vp_end)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, box_vp_end)
        qt_app.processEvents()
        assert committed == []
        assert (canvas._get_view_center_scene() - center_before_pan).manhattanLength() > 50.0

        # 5) 右键拖动平移 vs 右键轻点发上下文菜单信号
        menu_requests: list[tuple[QPoint, int]] = []
        canvas.context_menu_requested.connect(lambda gp, idx: menu_requests.append((gp, idx)))
        canvas.set_mode(AnnotationCanvasView.MODE_EDIT)
        center_before_rpan = canvas._get_view_center_scene()
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, QPoint(400, 300))
        QTest.mouseMove(canvas.viewport(), QPoint(320, 240))
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, QPoint(320, 240))
        qt_app.processEvents()
        assert (canvas._get_view_center_scene() - center_before_rpan).manhattanLength() > 50.0
        assert menu_requests == []

        box0_vp = canvas.mapFromScene(QPointF(310.0, 310.0))
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, box0_vp)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, box0_vp)
        qt_app.processEvents()
        assert len(menu_requests) == 1 and menu_requests[0][1] == 0

        # 6) 编辑模式轻点框产生 2px 手抖不触发坐标修改；可见手柄始终仅保留四角圆点；画框模式屏蔽手柄命中
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, box0_vp)
        QTest.mouseMove(canvas.viewport(), QPoint(box0_vp.x() + 2, box0_vp.y() + 1))
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(box0_vp.x() + 2, box0_vp.y() + 1))
        qt_app.processEvents()
        assert committed == []

        handles_small = canvas._visible_handles_for_box(small_box.x1, small_box.y1, small_box.x2, small_box.y2)
        assert set(handles_small.keys()) == {"nw", "ne", "se", "sw"}
        canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        assert canvas._hit_test_handle(QPointF(box.x1, box.y1)) is None
    finally:
        canvas.close()


def test_annotation_canvas_two_click_draw_and_edge_scroll(
    qt_app: QApplication,
) -> None:
    """验证两点点击画框（含中途滚轮缩放与中键平移）、右键/Esc 取消草稿及边缘自动滚屏。"""
    from PyQt6.QtCore import QPoint, QPointF
    from PyQt6.QtGui import QColor, QPixmap, QWheelEvent

    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    canvas = AnnotationCanvasView()
    canvas.resize(640, 480)
    canvas.show()
    qt_app.processEvents()
    try:
        pix = QPixmap(1600, 1200)
        pix.fill(QColor("#1e293b"))
        canvas.set_image(pix, 1600, 1200)
        canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        qt_app.processEvents()

        drawn: list[tuple[float, float, float, float]] = []
        canvas.box_drawn.connect(lambda *a: drawn.append(a))

        # 1) 两点点击画框：点击第一点进入 waiting_second，中途滚轮放大并中键平移后点击第二点完成成框
        p1_vp = canvas.mapFromScene(QPointF(200.0, 200.0))
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p1_vp)
        qt_app.processEvents()
        assert canvas._draw_state == "waiting_second"

        zoom_vp = canvas.mapFromScene(QPointF(600.0, 500.0))
        wev = QWheelEvent(
            QPointF(zoom_vp),
            QPointF(canvas.viewport().mapToGlobal(zoom_vp)),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        canvas.wheelEvent(wev)
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier, QPoint(320, 240))
        QTest.mouseMove(canvas.viewport(), QPoint(260, 200))
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier, QPoint(260, 200))
        qt_app.processEvents()
        assert canvas._draw_state == "waiting_second"

        p2_vp = canvas.mapFromScene(QPointF(700.0, 620.0))
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p2_vp)
        qt_app.processEvents()
        assert canvas._draw_state == "idle"
        assert len(drawn) == 1
        assert drawn[0][0] == pytest.approx(200.0, abs=3.0)
        assert drawn[0][2] == pytest.approx(700.0, abs=3.0)

        # 2) 右键轻点直接取消尚未完成的两点草稿，不发射 box_drawn
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(200, 200))
        assert canvas._draw_state == "waiting_second"
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, QPoint(240, 240))
        qt_app.processEvents()
        assert canvas._draw_state == "idle"
        assert len(drawn) == 1

        # 3) 拖拽画框接近右下边缘时触发自动滚屏并扩展视野
        canvas.set_zoom(1.5)
        canvas._set_view_center(QPointF(500.0, 400.0), clamp=True)
        qt_app.processEvents()
        start_vp = QPoint(300, 240)
        edge_vp = QPoint(canvas.viewport().width() - 4, canvas.viewport().height() - 4)
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start_vp)
        QTest.mouseMove(canvas.viewport(), edge_vp)
        center_before_scroll = canvas._get_view_center_scene()
        canvas._on_edge_scroll_tick()
        qt_app.processEvents()
        center_after_scroll = canvas._get_view_center_scene()
        assert center_after_scroll.x() > center_before_scroll.x()
        assert center_after_scroll.y() > center_before_scroll.y()
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, edge_vp)
    finally:
        canvas.close()


def test_workbench_global_space_pan_nudge_tab_clipboard_keep_view_and_cache(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证全局 Space 平移与防粘滞、H/L/+/- 快捷键、列表定位、Tab 轮选、方向键微调、跨图粘贴、保持视野及图片缓存。"""
    import yolo_studio.gui.tab_labeling as tab_labeling_mod
    from PyQt6.QtCore import QPoint, QPointF
    from PyQt6.QtGui import QFocusEvent
    from PyQt6.QtCore import QEvent

    frames_dir = tmp_path / "pro_frames"
    f1 = frames_dir / "frame_001.jpg"
    f2 = frames_dir / "frame_002.jpg"
    _write_sample_frame(f1, size=(800, 600))
    _write_sample_frame(f2, size=(800, 600))
    f1.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.4.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "worker",
                        "points": [[40.0, 50.0], [180.0, 220.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "helmet",
                        "points": [[620.0, 440.0], [740.0, 560.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                ],
                "imagePath": f1.name,
                "imageData": None,
                "imageHeight": 600,
                "imageWidth": 800,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("worker\nhelmet\n", encoding="utf-8")

    load_calls: list[str] = []
    orig_loader = tab_labeling_mod.load_image_pixmap

    def _counting_loader(path: Path):
        load_calls.append(path.name)
        return orig_loader(path)

    monkeypatch.setattr(tab_labeling_mod, "load_image_pixmap", _counting_loader)

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    win.activateWindow()
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir, classes_file=classes_file) is True
        qt_app.processEvents()
        assert load_calls == ["frame_001.jpg"]

        # 1) 即使焦点在左侧文件列表，按住 Space + 左键仍可拖动画布，且失焦自动复位防粘滞
        tab.canvas.set_zoom(2.0)
        tab.canvas._set_view_center(QPointF(400.0, 300.0), clamp=True)
        tab.file_list.setFocus()
        qt_app.processEvents()
        QTest.keyPress(tab.file_list, Qt.Key.Key_Space)
        qt_app.processEvents()
        assert tab.canvas._space_pressed is True
        c_before = tab.canvas._get_view_center_scene()
        QTest.mousePress(tab.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(300, 220))
        QTest.mouseMove(tab.canvas.viewport(), QPoint(220, 160))
        QTest.mouseRelease(tab.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(220, 160))
        qt_app.processEvents()
        assert (tab.canvas._get_view_center_scene() - c_before).manhattanLength() > 30.0
        tab.canvas.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
        assert tab.canvas._space_pressed is False

        # 2) H 抓手模式、L 显隐标签、+/- 缩放与 0 适应窗口
        QTest.keyClick(tab.canvas, Qt.Key.Key_H)
        assert tab.canvas.panning_mode() is True
        assert tab.pan_mode_btn.isChecked() is True
        QTest.keyClick(tab.canvas, Qt.Key.Key_E)
        assert tab.canvas.editing() is True

        QTest.keyClick(tab.canvas, Qt.Key.Key_L)
        assert tab.show_labels_chk.isChecked() is False
        QTest.keyClick(tab.canvas, Qt.Key.Key_L)
        assert tab.show_labels_chk.isChecked() is True

        z0 = tab.canvas.zoom_factor()
        QTest.keyClick(tab.canvas, Qt.Key.Key_Equal)
        assert tab.canvas.zoom_factor() > z0
        QTest.keyClick(tab.canvas, Qt.Key.Key_Minus)
        assert tab.canvas.zoom_factor() == pytest.approx(z0, abs=0.05)

        # 3) 放大后点击右侧目标列表第二项，画布自动将该远端框移入视口中心安全区
        tab.canvas.set_zoom(2.5)
        tab.canvas._set_view_center(QPointF(100.0, 120.0), clamp=True)
        qt_app.processEvents()
        tab.shape_list.setCurrentRow(1)
        qt_app.processEvents()
        vis_center = tab.canvas._get_view_center_scene()
        assert vis_center.x() == pytest.approx(680.0, abs=15.0)
        assert vis_center.y() == pytest.approx(500.0, abs=15.0)

        # 4) Tab / Shift+Tab 轮选框与方向键 1px / Shift+方向键 10px 微调（连续微调合并撤回）
        tab.canvas.setFocus()
        qt_app.processEvents()
        QTest.keyClick(tab.canvas, Qt.Key.Key_Tab)
        qt_app.processEvents()
        assert tab.canvas.selected_index() == 0
        assert tab._doc is not None
        orig_x1 = tab._doc.boxes[0].x1
        QTest.keyClick(tab.canvas, Qt.Key.Key_Right)
        assert tab._doc.boxes[0].x1 == pytest.approx(orig_x1 + 1.0)
        QTest.keyClick(tab.canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        assert tab._doc.boxes[0].x1 == pytest.approx(orig_x1 + 11.0)
        tab._undo()
        assert tab._doc.boxes[0].x1 == pytest.approx(orig_x1)

        # 5) 选中第 0 个框 Ctrl+C 复制，按 D 切下一张，Ctrl+V 原位跨图粘贴
        tab.canvas.select_box(0, emit_signal=True)
        tab._copy_boxes_to_clipboard()
        QTest.keyClick(tab.canvas, Qt.Key.Key_D)
        qt_app.processEvents()
        assert tab.current_image_path() == f2.resolve()
        assert load_calls == ["frame_001.jpg", "frame_002.jpg"]
        tab._paste_boxes_from_clipboard()
        assert len(tab._doc.boxes) == 1
        assert tab._doc.boxes[0].label == "worker"
        assert tab._doc.boxes[0].x1 == pytest.approx(orig_x1)

        # 6) 开启「保持视野」切回第 1 张：保留缩放与观察中心，且命中图片缓存不重复解码
        tab.keep_view_chk.setChecked(True)
        tab.canvas.set_zoom(2.2)
        tab.canvas._set_view_center(QPointF(620.0, 460.0), clamp=True)
        qt_app.processEvents()
        QTest.keyClick(tab.canvas, Qt.Key.Key_A)
        qt_app.processEvents()
        assert tab.current_image_path() == f1.resolve()
        assert tab.canvas.zoom_factor() == pytest.approx(2.2, abs=0.05)
        assert tab.canvas._get_view_center_scene().x() == pytest.approx(620.0, abs=3.0)
        assert tab.canvas._get_view_center_scene().y() == pytest.approx(460.0, abs=3.0)
        assert load_calls == ["frame_001.jpg", "frame_002.jpg"]
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_two_column_layout_file_list_jump_class_mgmt_and_hud(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证单行顶栏、两栏大画布与三段右栏布局、文件列表省略/进度条/跳页/下未标、按需详情卡、类别重命名移除及轻量 HUD。"""
    frames_dir = tmp_path / "batch_frames"
    imgs = [
        frames_dir / ("vcd411ba60735d5c3ab3620b8e77c507be_f0000000000.png"),
        frames_dir / ("vcd411ba60735d5c3ab3620b8e77c507be_f0000000060.png"),
        frames_dir / ("vcd411ba60735d5c3ab3620b8e77c507be_f0000000120.png"),
    ]
    for p in imgs:
        _write_sample_frame(p, size=(1280, 720))

    # 第 1 张已标注（含框），第 2 张显式空图负样本，第 3 张未标注
    imgs[0].with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.4.4",
                "flags": {"verified": True},
                "shapes": [
                    {
                        "label": "hero",
                        "points": [[100.0, 120.0], [260.0, 320.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                ],
                "imagePath": imgs[0].name,
                "imageData": None,
                "imageHeight": 720,
                "imageWidth": 1280,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    imgs[1].with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.4.4",
                "flags": {},
                "shapes": [],
                "imagePath": imgs[1].name,
                "imageData": None,
                "imageHeight": 720,
                "imageWidth": 1280,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    win = _make_window(tmp_path)
    win.show()
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        qt_app.processEvents()

        # 1) 两栏主布局 + 右栏默认单页聚焦（可一键切换三段垂直分割） + 底栏缩放控制条完整保留 + 未选框时详情卡隐藏
        assert tab.main_splitter.count() == 2
        assert tab.sidebar_mode() == "tabbed"
        assert tab.active_sidebar_tab() == "files"
        tab.set_sidebar_mode("split", persist=False)
        assert tab.right_splitter.count() == 3
        tab.set_sidebar_mode("tabbed", persist=False)
        assert win.minimumSizeHint().width() <= 1380
        assert tab.fit_btn.isVisible() is True
        assert tab.zoom_100_btn.isVisible() is True
        assert tab.zoom_menu_btn.isVisible() is True
        assert tab.hint_info_label.isVisible() is True
        assert tab.box_detail_panel.isHidden() is True

        # 2) 打开目录后：文件列表启用中部省略、无横向滚动条、状态圆点与尾部框数、进度条更新
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()
        assert tab.file_list.textElideMode() == Qt.TextElideMode.ElideMiddle
        assert tab.file_list.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        assert tab.file_list.count() == 3
        assert tab.file_list.item(0).text().endswith("[1]")
        assert tab.file_list.item(1).text().endswith("[0]")
        assert not tab.file_list.item(0).icon().isNull()
        assert tab.progress_bar.maximum() == 3
        assert tab.progress_bar.value() == 2  # 已标(1) + 空图(1)

        # 3) 「下未标」自动跳过已标第1张和空图第2张，直达未标第3张
        assert tab.current_image_path() == imgs[0].resolve()
        assert tab.open_next_unlabeled_image() is True
        qt_app.processEvents()
        assert tab.current_image_path() == imgs[2].resolve()

        # 4) 页码输入「1」回车跳回第 1 张，不触发数字键 1 改类且焦点自动交还画布
        tab.jump_index_edit.setFocus()
        QTest.keyClicks(tab.jump_index_edit, "1")
        QTest.keyClick(tab.jump_index_edit, Qt.Key.Key_Return)
        qt_app.processEvents()
        assert tab.current_image_path() == imgs[0].resolve()
        assert tab.jump_index_edit.text() == ""
        assert qt_app.focusWidget() is tab.canvas

        # 5) 选中框后详情卡按需展开；重命名类别同步更新当前图框且支持 Ctrl+Z 撤回；支持移除类别
        tab.canvas.select_box(0, emit_signal=True)
        qt_app.processEvents()
        assert tab.box_detail_panel.isHidden() is False
        assert tab._rename_class("hero", "player") is True
        assert tab._doc is not None and tab._doc.boxes[0].label == "player"
        assert "player" in tab._classes
        tab._undo()
        assert tab._doc.boxes[0].label == "hero"

        tab._merge_classes(["unused_cls"], replace_order=False)
        assert "unused_cls" in tab._classes
        assert tab._remove_class_from_list("unused_cls") is True
        assert "unused_cls" not in tab._classes

        # 6) 模式切换触发画布轻量 HUD 悬浮提示，两点画框提示可正常渲染而不异常
        QTest.keyClick(tab.canvas, Qt.Key.Key_R)
        qt_app.processEvents()
        assert "画框模式" in tab.canvas._hud_message
        tab.canvas.show_hud_message("")
        assert tab.canvas._hud_message == ""
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_annotation_canvas_hidpi_physical_zoom_and_anchor(
    qt_app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 150% 高 DPI 下物理缩放倍率、策略 A 适应窗口、1:1 点对点与滚轮锚点精确对齐。"""
    import math
    from PyQt6.QtCore import QPoint, QPointF
    from PyQt6.QtGui import QColor, QPixmap, QWheelEvent

    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    canvas = AnnotationCanvasView()
    canvas.resize(1024, 725)
    canvas.show()
    qt_app.processEvents()
    try:
        monkeypatch.setattr(canvas, "_display_dpr", lambda: 1.5)
        pix = QPixmap(1368, 800)
        pix.fill(QColor("#334155"))
        canvas.set_image(pix, 1368, 800)
        qt_app.processEvents()

        # 1) 策略 A：适应窗口尽量填满逻辑画布，并如实显示物理缩放倍率 (~111%)
        expected_logical_fit = (
            canvas.viewport().width() - AnnotationCanvasView.FIT_MARGIN_PX
        ) / 1368.0
        assert canvas._logical_scale() == pytest.approx(expected_logical_fit, abs=0.01)
        assert canvas.zoom_factor() == pytest.approx(expected_logical_fit * 1.5, abs=0.02)
        assert canvas.zoom_factor() > 1.0

        # 2) 点击 1:1 (set_zoom(1.0)) 时，物理倍率为 100%，底层逻辑倍率为 1/1.5，做到真正点对点 1:1
        canvas.set_zoom(1.0)
        qt_app.processEvents()
        assert canvas.zoom_factor() == pytest.approx(1.0, abs=1e-4)
        assert canvas._logical_scale() == pytest.approx(1.0 / 1.5, abs=1e-4)
        assert canvas._pixmap_item.transformationMode() == Qt.TransformationMode.SmoothTransformation

        # 3) 物理 200% 即触发最近邻锐利像素渲染
        canvas.set_zoom(2.0)
        qt_app.processEvents()
        assert canvas.zoom_factor() == pytest.approx(2.0, abs=1e-4)
        assert canvas._logical_scale() == pytest.approx(2.0 / 1.5, abs=1e-4)
        assert canvas._pixmap_item.transformationMode() == Qt.TransformationMode.FastTransformation

        # 4) 150% DPI 下滚轮在边缘点 (1280, 720) 连续缩放 8 次，锚点保持稳定不飘移
        canvas.fit_to_window()
        qt_app.processEvents()
        target_scene = QPointF(1280.0, 720.0)
        target_vp = canvas.mapFromScene(target_scene)
        for _ in range(8):
            wev = QWheelEvent(
                QPointF(target_vp),
                QPointF(canvas.viewport().mapToGlobal(target_vp)),
                QPoint(0, 0),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            canvas.wheelEvent(wev)
            qt_app.processEvents()
        after_scene = canvas._map_view_to_scene_f(QPointF(target_vp))
        drift = math.hypot(after_scene.x() - target_scene.x(), after_scene.y() - target_scene.y())
        assert drift < 1.5
    finally:
        canvas.close()


def test_mainwindow_uses_title_bar_status_without_bottom_statusbar(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证主窗口取消底部状态栏，并将计算设备就绪等系统提示展示到窗口标题栏上。"""
    from PyQt6.QtWidgets import QStatusBar

    from yolo_studio.core.trainer import DeviceInfo

    win = _make_window(tmp_path, lazy_init=True)
    win.show()
    qt_app.processEvents()
    try:
        assert win.findChild(QStatusBar) is None
        assert win.windowTitle() == f"YoloStudio v{__version__}"

        gpu_info = DeviceInfo(
            cuda_available=True,
            device_count=1,
            device_name="Mock RTX 4070",
            vram_gb=12.0,
            recommended_device="0",
            probing=False,
        )
        win._on_device_probed(gpu_info)
        qt_app.processEvents()
        assert win.findChild(QStatusBar) is None
        assert "Mock RTX 4070" in win.windowTitle()
        assert f"YoloStudio v{__version__}" in win.windowTitle()

        win._clear_title_status()
        assert win.windowTitle() == f"YoloStudio v{__version__}"
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_sam_point_mode_multi_point_commit_undo_and_escape(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证工作台本地 SAM 点选模式（Q 切换、左键前景/右键排除背景、数字键切类不误改旧框、Backspace 撤点、Enter 落框与 Esc 两段退出）。"""
    from PyQt6.QtCore import QPointF

    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    frames_dir = tmp_path / "sam_point_frames"
    img_p = frames_dir / "frame_01.jpg"
    _write_sample_frame(img_p, size=(400, 300))
    cls_file = tmp_path / "classes.txt"
    cls_file.write_text("player\nmonster\nloot\n", encoding="utf-8")

    # 注入离线模拟 SAM 引擎：仅前景点返回宽松框，加入右键排除点后返回去掉武器特效后的紧贴框
    sam_calls: list[tuple[list[tuple[float, float]], list[int]]] = []

    class _FakeSamPointRefiner:
        def segment_by_points(self, _img_bgr, points, labels):
            sam_calls.append((list(points), list(labels)))
            if 0 in labels:
                return (110.0, 70.0, 190.0, 170.0)
            return (100.0, 60.0, 240.0, 180.0)

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    win.activateWindow()
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir, classes_file=cls_file) is True
        qt_app.processEvents()
        tab.canvas.set_zoom(1.0)
        qt_app.processEvents()

        # 先画一个初始 player 框：验证画框完成后不自动选中，再显式选中后验证点选模式下按数字键 2 不会误改旧框
        tab.canvas.box_drawn.emit(10.0, 10.0, 60.0, 60.0)
        assert tab._doc is not None and len(tab._doc.boxes) == 1
        assert tab._doc.boxes[0].label == "player"
        assert tab.canvas.selected_index() == -1
        tab.canvas.select_box(0, emit_signal=True)

        device = tab._resolve_sam_device()
        tab._sam_refiner_cache[("sam2.1_t.pt", device)] = _FakeSamPointRefiner()

        # 1) 按 Q 进入 SAM 点选标注模式
        QTest.keyClick(tab.canvas, Qt.Key.Key_Q)
        qt_app.processEvents()
        assert tab.canvas.sam_pointing() is True
        assert tab.sam_point_mode_btn.isChecked() is True

        # 2) 点选模式下按数字键 2 仅切换待落框类别为 monster，不误改已选中的旧框 0
        QTest.keyClick(tab.canvas, Qt.Key.Key_2)
        qt_app.processEvents()
        assert tab._active_label == "monster"
        assert tab._doc.boxes[0].label == "player"

        def _wait_sam_point() -> None:
            deadline = time.monotonic() + 5.0
            while (
                tab.sam_point_worker is not None
                and tab.sam_point_worker.isRunning()
                and time.monotonic() < deadline
            ):
                qt_app.processEvents()
                time.sleep(0.02)
            qt_app.processEvents()

        # 3) 左键点击目标添加前景正点 -> 生成初始预览框
        pos_vp = tab.canvas.mapFromScene(QPointF(150.0, 120.0))
        QTest.mouseClick(tab.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos_vp)
        _wait_sam_point()
        assert len(tab.canvas.sam_points()) == 1
        assert tab.canvas.sam_points()[0][2] == 1
        assert tab.canvas.sam_preview_rect() == (100.0, 60.0, 240.0, 180.0)

        # 4) 右键轻点武器区域添加背景排除点 -> 预览框实时收紧去除武器
        neg_vp = tab.canvas.mapFromScene(QPointF(220.0, 120.0))
        QTest.mousePress(tab.canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, neg_vp)
        QTest.mouseRelease(tab.canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, neg_vp)
        _wait_sam_point()
        assert [p[2] for p in tab.canvas.sam_points()] == [1, 0]
        assert tab.canvas.sam_preview_rect() == (110.0, 70.0, 190.0, 170.0)

        # 5) Backspace 撤回负点后重算回宽松预览，再补回负点并按 Enter 正式落框
        QTest.keyClick(tab.canvas, Qt.Key.Key_Backspace)
        _wait_sam_point()
        assert [p[2] for p in tab.canvas.sam_points()] == [1]
        assert tab.canvas.sam_preview_rect() == (100.0, 60.0, 240.0, 180.0)

        QTest.mousePress(tab.canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, neg_vp)
        QTest.mouseRelease(tab.canvas.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, neg_vp)
        _wait_sam_point()
        QTest.keyClick(tab.canvas, Qt.Key.Key_Return)
        qt_app.processEvents()

        assert len(tab._doc.boxes) == 2
        added = tab._doc.boxes[1]
        assert added.label == "monster"
        assert (added.x1, added.y1, added.x2, added.y2) == (110.0, 70.0, 190.0, 170.0)
        assert added.flags.get("box_refined") is True
        # 落框后清空草稿、不自动选中新框，仍停留在点选模式方便继续点标下一个漏标
        assert tab.canvas.selected_index() == -1
        assert tab.canvas.sam_pointing() is True
        assert tab.canvas.has_sam_prompt() is False

        # 6) 再次左键点出一个草稿，按 Esc 第一次仅清草稿，按 Esc 第二次退出回编辑模式
        QTest.mouseClick(tab.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos_vp)
        _wait_sam_point()
        assert tab.canvas.has_sam_prompt() is True
        QTest.keyClick(tab.canvas, Qt.Key.Key_Escape)
        qt_app.processEvents()
        assert tab.canvas.has_sam_prompt() is False
        assert tab.canvas.sam_pointing() is True
        QTest.keyClick(tab.canvas, Qt.Key.Key_Escape)
        qt_app.processEvents()
        assert tab.canvas.mode == AnnotationCanvasView.MODE_EDIT

        # 7) Ctrl+Z 可一键撤回刚才落盘的 SAM 点选框
        tab._undo()
        assert len(tab._doc.boxes) == 1
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_single_box_llm_fix_reuses_review_config_and_undo(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证工作台单框 AI 精修（G 快捷键与按钮）复用第 3 页配置与辅助规则、不误动其他框且支持 Ctrl+Z 撤回。"""
    from yolo_studio.core.mllm_reviewer import BoxDecision, MllmProvider, MllmReviewResponse

    frames_dir = tmp_path / "llm_fix_frames"
    img_p = frames_dir / "scene.jpg"
    _write_sample_frame(img_p, size=(400, 300))
    init_json = {
        "version": "2.4.4",
        "flags": {},
        "shapes": [
            {
                "label": "monster",
                "points": [[100.0, 80.0], [200.0, 180.0]],
                "shape_type": "rectangle",
                "flags": {},
            },
            {
                "label": "loot",
                "points": [[300.0, 200.0], [340.0, 240.0]],
                "shape_type": "rectangle",
                "flags": {},
            },
        ],
        "imagePath": img_p.name,
        "imageData": None,
        "imageHeight": 300,
        "imageWidth": 400,
    }
    img_p.with_suffix(".json").write_text(json.dumps(init_json, ensure_ascii=False), encoding="utf-8")

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    win.activateWindow()
    qt_app.processEvents()
    try:
        # 在第 3 页填写辅助判定规则与类别，确认工作台自动复用
        win.review_tab.classes_edit.setText("player, monster, loot")
        win.review_tab.guideline_edit.setText("只框主体，不含武器及特效")

        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # 未选中框时 AI修框按钮应禁用
        assert tab.llm_fix_btn.isEnabled() is False

        # 选中第 0 个框后按钮启用
        tab.canvas.select_box(0, emit_signal=True)
        qt_app.processEvents()
        assert tab.llm_fix_btn.isEnabled() is True
        assert tab.box_llm_fix_inline_btn.isEnabled() is True

        # 验证缺少 API Key 时前置拦截且弹出中文提示
        warnings: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            staticmethod(lambda _p, title, text: warnings.append(f"{title}:{text}")),
        )
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        win.settings_store.update(provider=MllmProvider.OPENAI, api_key="")
        tab._on_llm_fix_box_clicked()
        assert len(warnings) == 1
        assert "API Key" in warnings[0]
        assert tab.llm_fix_worker is None

        # 注入离线模拟 LLM 客户端测试完整后台线程：1) 改类+收框 2) 误检删除
        calls: list[tuple[list, str]] = []
        scripted: list[MllmReviewResponse] = [
            MllmReviewResponse(
                box_reviews=[
                    BoxDecision(
                        box_id=0,
                        action="relabel",
                        new_label="player",
                        box_quality="loose",
                        refined_box_2d=[260, 260, 740, 740],
                        reason="主体为玩家且去掉了武器特效",
                    )
                ]
            ),
            MllmReviewResponse(
                box_reviews=[
                    BoxDecision(box_id=0, action="delete", reason="背景特效误检")
                ]
            ),
        ]

        class _FakeFixClient:
            def review_image(self, _overview, crops, sys_prompt, _user_prompt):
                calls.append((list(crops), sys_prompt))
                return scripted.pop(0)

            def close(self) -> None:
                pass

        tab._llm_fix_client_override = _FakeFixClient()

        def _wait_llm_fix() -> None:
            deadline = time.monotonic() + 5.0
            while (
                tab.llm_fix_worker is not None
                and tab.llm_fix_worker.isRunning()
                and time.monotonic() < deadline
            ):
                qt_app.processEvents()
                time.sleep(0.02)
            qt_app.processEvents()

        # 1) 按 G 触发选中框 0 局部 AI 精修
        QTest.keyClick(tab.canvas, Qt.Key.Key_G)
        _wait_llm_fix()
        assert len(calls) == 1
        assert calls[0][0] == []
        assert "只框主体，不含武器及特效" in calls[0][1]
        assert tab._doc is not None and len(tab._doc.boxes) == 2
        b0 = tab._doc.boxes[0]
        assert b0.label == "player"
        assert b0.flags.get("box_refined") is True
        assert b0.x1 > 100.0 and b0.x2 < 200.0
        assert "武器特效" in b0.description
        # 未选中的第 1 个框毫发无损
        b1 = tab._doc.boxes[1]
        assert b1.label == "loot"
        assert (b1.x1, b1.y1, b1.x2, b1.y2) == (300.0, 200.0, 340.0, 240.0)

        # Ctrl+Z 一键撤回改类与收框
        tab._undo()
        assert tab._doc.boxes[0].label == "monster"
        assert tab._doc.boxes[0].x1 == 100.0

        # 2) 重新选中框 0，触发 AI 判定误检删除并验证不自动选中下一个框及 Ctrl+Z 撤回
        tab.canvas.select_box(0, emit_signal=True)
        tab._on_llm_fix_box_clicked()
        _wait_llm_fix()
        assert len(tab._doc.boxes) == 1
        assert tab._doc.boxes[0].label == "loot"
        assert tab.canvas.selected_index() == -1
        assert tab.shape_list.selectedItems() == []
        tab._undo()
        assert len(tab._doc.boxes) == 2
        assert tab._doc.boxes[0].label == "monster"
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_global_settings_dialog_syncs_ai_sam_and_general_preferences_across_tabs(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证右上角全局设置弹窗对 AI 大模型、本地 SAM 与通用偏好的取消隔离、跨页实时同步与持久化往返。"""
    from yolo_studio.core.mllm_reviewer import MllmProvider, ReasoningEffort
    from yolo_studio.core.trainer import DeviceInfo
    from yolo_studio.gui.settings_dialog import (
        PAGE_AI,
        PAGE_GENERAL,
        PAGE_LOCAL_MODELS,
        SettingsDialog,
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    settings_file = tmp_path / "global_sync.ini"
    frames_dir = tmp_path / "remember_frames"
    _write_sample_frame(frames_dir / "img0.jpg")
    fake_sam3 = tmp_path / "weights" / "custom_sam3.pt"
    fake_sam3.parent.mkdir(parents=True, exist_ok=True)
    fake_sam3.write_bytes(b"sam3-weights")

    settings1 = QSettings(str(settings_file), QSettings.Format.IniFormat)
    win = MainWindow(workspace_root=tmp_path, lazy_init=True, settings=settings1)
    win.device_info = DeviceInfo(
        cuda_available=True,
        device_count=1,
        device_name="Mock RTX 4090",
        vram_gb=24.0,
        recommended_device="0",
    )
    win.labeling_tab.device_info = win.device_info
    win.review_tab.device_info = win.device_info
    win.show()
    qt_app.processEvents()
    try:
        # 1) 验证取消对话框不污染任何全局配置
        dlg_cancel = SettingsDialog(
            win.settings_store,
            workspace_root=tmp_path,
            device_info=win.device_info,
            initial_page=PAGE_AI,
            parent=win,
        )
        try:
            dlg_cancel.provider_combo.setCurrentIndex(
                dlg_cancel.provider_combo.findData(MllmProvider.OPENAI)
            )
            dlg_cancel.wb_auto_save_chk.setChecked(False)
            dlg_cancel.reject()
        finally:
            dlg_cancel.close()
        assert win.settings_store.preferences.provider == MllmProvider.GEMINI
        assert win.settings_store.preferences.workbench_auto_save is True

        # 2) 打开全局设置弹窗修改三页配置并点击「确定」提交，验证跨页即时生效
        dlg = SettingsDialog(
            win.settings_store,
            workspace_root=tmp_path,
            device_info=win.device_info,
            initial_page=PAGE_LOCAL_MODELS,
            parent=win,
        )
        dlg.settings_applied.connect(lambda: win.settings_store.save(win.settings, force=True))
        try:
            assert dlg.page_stack.currentIndex() == 1  # PAGE_LOCAL_MODELS
            # 切至 AI 页修改模型、推理级别与仅驻留内存的 API Key
            dlg.select_page(PAGE_AI)
            dlg.provider_combo.setCurrentIndex(dlg.provider_combo.findData(MllmProvider.OPENAI))
            dlg.reasoning_effort_combo.setCurrentIndex(
                dlg.reasoning_effort_combo.findData(ReasoningEffort.HIGH)
            )
            dlg.api_key_edit.setText("sk-session-only-secret")

            # 切至本地视觉模型页修改 SAM 2.1 权重、SAM 3 路径与默认 GPU 偏好
            dlg.select_page(PAGE_LOCAL_MODELS)
            sam_s_idx = dlg.sam_model_combo.findData("sam2.1_s.pt")
            assert sam_s_idx >= 0
            dlg.sam_model_combo.setCurrentIndex(sam_s_idx)
            dlg.sam3_weights_picker.setText(str(fake_sam3))
            dlg.default_prefer_gpu_chk.setChecked(False)

            # 切至通用设置页修改工作台默认项与记住上次目录开关
            dlg.select_page(PAGE_GENERAL)
            dlg.wb_auto_save_chk.setChecked(False)
            dlg.wb_show_labels_chk.setChecked(False)
            dlg.wb_keep_view_chk.setChecked(True)
            dlg.remember_last_dir_chk.setChecked(False)

            dlg.ok_btn.click()
            qt_app.processEvents()
        finally:
            dlg.close()

        # 验证 Tab 3（自动智能标注）与 Tab 2（标注工作台）共用同一套 AI 与 SAM 配置；
        # 基准模型模式默认纯本地不调用 LLM，勾选「启用 LLM 二次质检」后立即显示全局 AI 摘要与凭据状态
        assert "纯本地基准模型" in win.review_tab.llm_summary_label.text()
        win.review_tab.yolo_llm_review_chk.setChecked(True)
        qt_app.processEvents()
        assert "OpenAI 官方" in win.review_tab.llm_summary_label.text()
        assert "high" in win.review_tab.llm_summary_label.text()
        assert "手动填写的 API Key" in win.review_tab.api_key_status_label.text()
        cfg = win.review_tab._build_current_config()
        assert cfg.provider == MllmProvider.OPENAI
        assert cfg.reasoning_effort == ReasoningEffort.HIGH
        assert cfg.api_key == "sk-session-only-secret"
        assert cfg.sam_model_name == "sam2.1_s.pt"
        assert win.review_tab._resolve_sam_model_name() == "sam2.1_s.pt"

        assert "OpenAI 官方" in win.labeling_tab.llm_fix_btn.toolTip()
        assert win.labeling_tab._resolve_sam_model_name() == "sam2.1_s.pt"
        assert win.labeling_tab._resolve_sam_device() == "cpu"
        assert win.labeling_tab.auto_save_chk.isChecked() is False
        assert win.labeling_tab.show_labels_chk.isChecked() is False
        assert win.labeling_tab.keep_view_chk.isChecked() is True

        # 验证 Tab 3 切到 SAM 3 时沿用全局 SAM 3 权重路径
        from yolo_studio.core.mllm_reviewer import ReviewSourceMode

        sam3_idx = win.review_tab.source_mode_combo.findData(ReviewSourceMode.SAM3_TEXT)
        win.review_tab.source_mode_combo.setCurrentIndex(sam3_idx)
        qt_app.processEvents()
        assert Path(win.review_tab.weights_picker.text()) == fake_sam3

        # 验证切回非纯本地 SAM 3 模式后点击 Tab 3 内「修改 AI 设置...」会发射请求信号并打开设置弹窗；
        # 且设置目录后因 remember_last_dir=False 退出时不恢复
        win.review_tab.source_mode_combo.setCurrentIndex(0)
        qt_app.processEvents()
        opened_pages: list[str] = []
        exec_called: list[str] = []
        win.review_tab.open_settings_requested.connect(opened_pages.append)
        monkeypatch.setattr(
            SettingsDialog,
            "exec",
            lambda self_dlg: (exec_called.append(self_dlg.nav_list.currentItem().data(Qt.ItemDataRole.UserRole)), 0)[1],
        )
        win.review_tab.open_ai_settings_btn.click()
        assert opened_pages == [PAGE_AI]
        assert exec_called == [PAGE_AI]
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()

    # 3) 重建主窗口：验证除明文 API Key 外全部持久化恢复，且 remember_last_dir=False 时不回填上次目录
    settings2 = QSettings(str(settings_file), QSettings.Format.IniFormat)
    sentinel_dir = str((Path(__file__).resolve().parent).resolve())
    settings2.setValue("last_frames_dir", sentinel_dir)
    settings2.sync()
    win2 = MainWindow(workspace_root=tmp_path, lazy_init=True, settings=settings2)
    try:
        prefs2 = win2.settings_store.preferences
        assert prefs2.provider == MllmProvider.OPENAI
        assert prefs2.reasoning_effort == ReasoningEffort.HIGH
        assert prefs2.api_key == ""  # 明文 API Key 绝不落盘
        assert prefs2.sam_model_name == "sam2.1_s.pt"
        assert Path(prefs2.sam3_weights_path) == fake_sam3
        assert prefs2.default_prefer_gpu is False
        assert prefs2.workbench_auto_save is False
        assert prefs2.workbench_show_labels is False
        assert prefs2.workbench_keep_view is True
        assert prefs2.remember_last_dir is False

        assert win2.labeling_tab.auto_save_chk.isChecked() is False
        assert win2.labeling_tab.show_labels_chk.isChecked() is False
        assert win2.labeling_tab.keep_view_chk.isChecked() is True
        assert win2.dataset_tab.images_picker.text() != sentinel_dir
        assert win2.review_tab.images_picker.text() != sentinel_dir
        assert win2.review_tab._resolve_sam_model_name() == "sam2.1_s.pt"
    finally:
        assert win2.labeling_tab.prepare_for_close() is True
        win2.close()


def test_labeling_toolbar_places_ai_refine_between_modes_and_box_ops(qt_app, tmp_path: Path) -> None:
    """验证标注工作台顶栏按方案 B 顺序排列：模式胶囊 → SAM收框/AI修框(G) → 框操作 → 翻页/通过 → 视图开关。"""
    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        qt_app.processEvents()

        assert tab.sam_refine_btn.text() == "SAM收框"
        assert tab.llm_fix_btn.text() == "AI修框(G)"

        # 以控件在顶栏中的实际水平坐标（x）严格校验从左到右视觉顺序
        ordered = [
            tab.open_dir_btn,
            tab.edit_mode_btn,
            tab.draw_mode_btn,
            tab.sam_point_mode_btn,
            tab.pan_mode_btn,
            tab.sam_refine_btn,
            tab.llm_fix_btn,
            tab.dup_box_btn,
            tab.del_box_btn,
            tab.undo_btn,
            tab.redo_btn,
            tab.prev_img_btn,
            tab.next_img_btn,
            tab.save_btn,
            tab.verify_next_btn,
            tab.keep_view_chk,
            tab.show_labels_chk,
            tab.auto_save_chk,
            tab.to_review_btn,
            tab.to_dataset_btn,
        ]
        xs = [w.mapTo(tab, w.rect().topLeft()).x() for w in ordered]
        assert xs == sorted(xs) and len(set(xs)) == len(xs), f"顶栏控件水平顺序异常: {xs}"
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_sam_feature_cache_precompute_and_stale_model_cleanup(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证工作台 SAM 图像特征预热、同图连点与收框复用缓存、预编码排队无缝衔接及切模型释放旧缓存。"""
    import threading
    import time

    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    frames_dir = tmp_path / "sam_cache_frames"
    f1 = frames_dir / "001.jpg"
    f2 = frames_dir / "002.jpg"
    _write_sample_frame(f1, (320, 240))
    _write_sample_frame(f2, (320, 240))
    f2.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "target",
                        "points": [[40.0, 30.0], [180.0, 170.0]],
                        "group_id": None,
                        "description": "",
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                ],
                "imagePath": f2.name,
                "imageHeight": 240,
                "imageWidth": 320,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class _CachingFakeSamRefiner:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.cached_keys: set[str] = set()
            self.encode_count = 0
            self.point_decode_count = 0
            self.box_decode_count = 0
            self.cleared = False
            self.last_cache_hit = False
            self.encode_delay_sec = 0.0

        def has_cached_image(self, image_key: str) -> bool:
            with self._lock:
                return image_key in self.cached_keys

        def precompute_image(self, _img_bgr, *, image_key: str = "") -> bool:
            with self._lock:
                if image_key in self.cached_keys:
                    self.last_cache_hit = True
                    return False
                if self.encode_delay_sec > 0:
                    time.sleep(self.encode_delay_sec)
                self.cached_keys.add(image_key)
                self.encode_count += 1
                self.last_cache_hit = False
                return True

        def segment_by_points(self, _img_bgr, _points, _labels, *, image_key: str = ""):
            with self._lock:
                if image_key in self.cached_keys:
                    self.last_cache_hit = True
                else:
                    self.cached_keys.add(image_key)
                    self.encode_count += 1
                    self.last_cache_hit = False
                self.point_decode_count += 1
                return (60.0, 45.0, 180.0, 165.0)

        def refine_boxes(self, _img_bgr, boxes, *, image_key: str = ""):
            with self._lock:
                if image_key in self.cached_keys:
                    self.last_cache_hit = True
                else:
                    self.cached_keys.add(image_key)
                    self.encode_count += 1
                    self.last_cache_hit = False
                self.box_decode_count += 1
                return {b.box_id: (55.0, 45.0, 165.0, 155.0) for b in boxes}

        def clear_image_cache(self) -> None:
            with self._lock:
                self.cached_keys.clear()
                self.cleared = True

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # 缩短防抖间隔以加速离线测试验证
        tab._sam_precompute_timer.setInterval(30)
        device = tab._resolve_sam_device()
        fake_refiner = _CachingFakeSamRefiner()
        tab._sam_refiner_cache[("sam2.1_t.pt", device)] = fake_refiner

        def _wait_all_sam() -> None:
            deadline = time.monotonic() + 5.0
            idle_ticks = 0
            while time.monotonic() < deadline:
                qt_app.processEvents()
                busy = any(
                    w is not None and w.isRunning()
                    for w in (tab.sam_precompute_worker, tab.sam_point_worker, tab.sam_worker)
                )
                pending = (
                    tab._pending_sam_refine_request is not None
                    or tab._pending_sam_point_request is not None
                    or tab._sam_precompute_timer.isActive()
                )
                if not busy and not pending:
                    idle_ticks += 1
                    if idle_ticks >= 3:
                        break
                else:
                    idle_ticks = 0
                time.sleep(0.015)
            qt_app.processEvents()

        # 1) 按 Q 进入 SAM 点选模式立即触发图 1 后台预编码，随后连点两次均复用缓存
        tab.canvas.set_mode(AnnotationCanvasView.MODE_SAM_POINT)
        _wait_all_sam()
        assert fake_refiner.encode_count == 1
        assert tab.is_current_image_sam_cached() is True
        assert "已预热" in tab.save_state_label.text()

        tab._on_sam_points_changed([(100.0, 90.0, 1)])
        _wait_all_sam()
        assert fake_refiner.encode_count == 1
        assert fake_refiner.point_decode_count == 1
        assert fake_refiner.last_cache_hit is True
        assert "复用特征缓存" in tab.save_state_label.text()

        tab._on_sam_points_changed([(100.0, 90.0, 1), (190.0, 90.0, 0)])
        _wait_all_sam()
        assert fake_refiner.encode_count == 1
        assert fake_refiner.point_decode_count == 2
        assert fake_refiner.last_cache_hit is True

        # 2) 切到图 2：预编码稍微延时，在预编码进行期间立即点击「SAM收框」，应无缝排队并在编完后命中缓存完成收框
        fake_refiner.encode_delay_sec = 0.12
        tab.open_next_image()
        # 等待防抖触发预编码线程运行
        deadline = time.monotonic() + 2.0
        while (
            (tab.sam_precompute_worker is None or not tab.sam_precompute_worker.isRunning())
            and time.monotonic() < deadline
        ):
            qt_app.processEvents()
            time.sleep(0.01)
        tab._on_sam_refine_clicked()
        _wait_all_sam()
        assert fake_refiner.encode_count == 2
        assert fake_refiner.box_decode_count == 1
        assert fake_refiner.last_cache_hit is True
        assert tab._doc is not None and tab._doc.boxes[0].x1 == 55.0
        assert "复用特征缓存" in tab.save_state_label.text()

        # 3) 切换全局 SAM 权重后自动清理旧模型缓存释放显存
        win.settings_store.update(sam_model_name="sam2.1_s.pt")
        qt_app.processEvents()
        assert fake_refiner.cleared is True
        assert ("sam2.1_t.pt", device) not in tab._sam_refiner_cache
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_micro_ops_crosshair_view_enhance_and_copy_prev_frame(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证标注员微操三件套：全模式十字准星(X)、非破坏性暗部视图增强(B)与一键复用上一张图框(Shift+V)。"""
    from PyQt6.QtGui import QColor

    frames_dir = tmp_path / "micro_ops_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    f1 = frames_dir / "001.png"
    f2 = frames_dir / "002.png"
    f3 = frames_dir / "003.png"
    # 使用无损 PNG 暗图精确断言 LUT 提亮前后像素值，确保不改动原图文件
    Image.new("RGB", (400, 300), color=(30, 40, 50)).save(f1)
    Image.new("RGB", (400, 300), color=(25, 35, 45)).save(f2)
    Image.new("RGB", (800, 600), color=(20, 30, 40)).save(f3)
    f1_orig_bytes = f1.read_bytes()

    f1.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "player",
                        "points": [[40.0, 30.0], [160.0, 210.0]],
                        "group_id": None,
                        "description": "",
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "monster",
                        "points": [[220.0, 60.0], [340.0, 180.0]],
                        "group_id": None,
                        "description": "",
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                ],
                "imagePath": f1.name,
                "imageHeight": 300,
                "imageWidth": 400,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    win.activateWindow()
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # 1) 全模式十字准星（X）：编辑模式下按键切换开关，且搜索框打字不误触
        assert tab.crosshair_btn.isChecked() is False
        assert tab.canvas.always_show_crosshair() is False
        QTest.keyClick(tab.canvas, Qt.Key.Key_X)
        qt_app.processEvents()
        assert tab.crosshair_btn.isChecked() is True
        assert tab.canvas.always_show_crosshair() is True
        assert not tab.canvas.grab().isNull()

        # 文本输入框聚焦时按 X / B / Shift+V 均不误触发快捷键
        tab.file_search.setFocus()
        qt_app.processEvents()
        QTest.keyClick(tab.file_search, Qt.Key.Key_X)
        QTest.keyClick(tab.file_search, Qt.Key.Key_B)
        QTest.keyClick(tab.file_search, Qt.Key.Key_V, Qt.KeyboardModifier.ShiftModifier)
        qt_app.processEvents()
        assert tab.crosshair_btn.isChecked() is True
        assert tab.view_enhance_btn.isChecked() is False
        tab.file_search.clear()
        tab.canvas.setFocus()
        qt_app.processEvents()

        QTest.keyClick(tab.canvas, Qt.Key.Key_X)
        qt_app.processEvents()
        assert tab.crosshair_btn.isChecked() is False
        assert tab.canvas.always_show_crosshair() is False

        # 2) 暗部/对比度临时视图增强（B）：仅提亮显示像素，不改动原图缓存与磁盘文件，切图自动延续
        before_px: QColor = tab.canvas._pixmap_item.pixmap().toImage().pixelColor(10, 10)
        assert (before_px.red(), before_px.green(), before_px.blue()) == (30, 40, 50)

        QTest.keyClick(tab.canvas, Qt.Key.Key_B)
        qt_app.processEvents()
        assert tab.view_enhance_btn.isChecked() is True
        assert tab.canvas.view_enhancement_enabled() is True
        after_px: QColor = tab.canvas._pixmap_item.pixmap().toImage().pixelColor(10, 10)
        assert after_px.red() > 50 and after_px.green() > 60 and after_px.blue() > 70
        # 源缓存与磁盘文件毫发无损
        src_px: QColor = tab.canvas._source_pixmap.toImage().pixelColor(10, 10)
        assert (src_px.red(), src_px.green(), src_px.blue()) == (30, 40, 50)
        assert f1.read_bytes() == f1_orig_bytes

        # 构造滑块微调菜单确保无异常
        enhance_menu = tab._build_view_enhance_menu()
        assert len(enhance_menu.actions()) == 1
        enhance_menu.deleteLater()

        # 3) 首张图时「←上帧」禁用；切至图 2 时启用且视图增强自动延续
        assert tab.copy_prev_boxes_btn.isEnabled() is False
        tab.open_next_image()
        qt_app.processEvents()
        assert tab.copy_prev_boxes_btn.isEnabled() is True
        assert tab._doc is not None and len(tab._doc.boxes) == 0
        f2_px: QColor = tab.canvas._pixmap_item.pixmap().toImage().pixelColor(10, 10)
        assert f2_px.red() > 45  # 切图后继续套用临时增强

        # 再按 B 恢复原始像素显示
        QTest.keyClick(tab.canvas, Qt.Key.Key_B)
        qt_app.processEvents()
        assert tab.view_enhance_btn.isChecked() is False
        f2_raw: QColor = tab.canvas._pixmap_item.pixmap().toImage().pixelColor(10, 10)
        assert (f2_raw.red(), f2_raw.green(), f2_raw.blue()) == (25, 35, 45)

        # 按 Shift+V 一键复用图 1 的 2 个框，连按第二次自动防重跳过，Ctrl+Z 一步撤回
        QTest.keyClick(tab.canvas, Qt.Key.Key_V, Qt.KeyboardModifier.ShiftModifier)
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2
        assert [b.label for b in tab._doc.boxes] == ["player", "monster"]
        assert (tab._doc.boxes[0].x1, tab._doc.boxes[0].y1) == (40.0, 30.0)

        QTest.keyClick(tab.canvas, Qt.Key.Key_V, Qt.KeyboardModifier.ShiftModifier)
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2  # 同类高重合自动去重，不叠加重影框
        assert "无需重复" in tab.save_state_label.text()

        tab._undo()
        assert len(tab._doc.boxes) == 0

        # 重新复用并保存图 2，切至不同分辨率（800×600）的图 3，点击「←上帧」验证等比缩放映射
        tab.copy_prev_boxes_btn.click()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2
        assert tab.save_current_annotation(force=True) is True

        tab.open_next_image()
        qt_app.processEvents()
        assert tab._doc is not None and (tab._doc.image_width, tab._doc.image_height) == (800, 600)
        tab.copy_prev_boxes_btn.click()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2
        assert (tab._doc.boxes[0].x1, tab._doc.boxes[0].y1, tab._doc.boxes[0].x2, tab._doc.boxes[0].y2) == (
            80.0,
            60.0,
            320.0,
            420.0,
        )
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_label_audit_dialog_sorting_ghost_overlay_and_accept_missing(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证模型反查弹窗、训练权重回填、工作台异常排序筛选、非破坏性预测幽灵框与一键采纳漏标撤回闭环。"""
    import time

    from yolo_studio.core.label_auditor import PredictedBox
    from yolo_studio.gui.label_audit_dialog import LabelAuditDialog

    frames_dir = tmp_path / "audit_frames"
    f_clean = frames_dir / "a_clean.jpg"
    f_spurious = frames_dir / "b_spurious.jpg"
    f_severe = frames_dir / "c_severe.jpg"
    for p in (f_clean, f_spurious, f_severe):
        _write_sample_frame(p, (400, 300))

    def _save_gt(img_p: Path, boxes: list[tuple[str, float, float, float, float]]) -> None:
        img_p.with_suffix(".json").write_text(
            json.dumps(
                {
                    "version": "2.5.4",
                    "flags": {},
                    "shapes": [
                        {
                            "label": lbl,
                            "points": [[x1, y1], [x2, y2]],
                            "group_id": None,
                            "description": "",
                            "shape_type": "rectangle",
                            "flags": {},
                        }
                        for lbl, x1, y1, x2, y2 in boxes
                    ],
                    "imagePath": img_p.name,
                    "imageHeight": 300,
                    "imageWidth": 400,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    _save_gt(f_clean, [("player", 20.0, 20.0, 120.0, 120.0)])
    _save_gt(f_spurious, [("player", 20.0, 20.0, 120.0, 120.0)])
    _save_gt(f_severe, [("player", 20.0, 20.0, 120.0, 120.0)])

    fake_best = tmp_path / "best.pt"
    fake_best.write_bytes(b"fake-yolo-pt")
    fake_yaml = tmp_path / "data.yaml"
    fake_yaml.write_text("path: .\n", encoding="utf-8")

    preds_map = {
        f_clean.name: [PredictedBox("player", 22.0, 22.0, 118.0, 118.0, 0.94)],
        f_spurious.name: [],
        f_severe.name: [
            PredictedBox("monster", 22.0, 22.0, 118.0, 118.0, 0.89),
            PredictedBox("loot", 240.0, 140.0, 350.0, 240.0, 0.92),
        ],
    }

    def _fake_predictor(img_path: Path):
        return preds_map[img_path.name], ["player", "monster", "loot"]

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        # 1) 训练产出权重自动同步至工作台反查默认权重
        win._on_weights_ready(str(fake_best), str(fake_yaml))
        tab = win.labeling_tab
        assert tab._audit_weights_path == str(fake_best)

        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()
        assert tab.audit_btn.isEnabled() is True

        # 2) 运行反查对话框后台扫描，验证权重预填、汇总计数与结果产出
        dlg = LabelAuditDialog(
            list(tab._all_images),
            tmp_path,
            default_weights=tab._audit_weights_path,
            device="cpu",
            gpu_guard=win.gpu_guard,
            predictor_override=_fake_predictor,
            parent=tab,
        )
        try:
            assert Path(dlg.weights_picker.text()) == fake_best
            dlg._on_start()
            deadline = time.monotonic() + 5.0
            while (
                dlg.worker is not None
                and dlg.worker.isRunning()
                and time.monotonic() < deadline
            ):
                qt_app.processEvents()
                time.sleep(0.015)
            qt_app.processEvents()
            assert dlg.audit_result is not None
            assert dlg.apply_btn.isEnabled() is True
            assert "检出 2 张疑似异常图" in dlg.summary_label.text()
            audit_res = dlg.audit_result
        finally:
            dlg.close()

        # 3) 应用反查结果到工作台：自动切入「疑似异常 (2)」并按异常严重度置顶排序
        tab.apply_audit_result(audit_res)
        qt_app.processEvents()
        assert tab.status_filter_combo.currentData() == "audit"
        assert [p.name for p in tab._filtered_images] == [f_severe.name, f_spurious.name]
        assert tab.audit_summary_bar.isVisible() is True
        assert tab._doc is not None and tab._doc.image_path == f_severe.resolve()
        assert tab.audit_banner.isVisible() is True
        assert tab.audit_accept_missing_btn.isVisible() is True
        assert "+1" in tab.audit_accept_missing_btn.text()
        assert len(tab.canvas._audit_overlays) == 2  # 1 漏标幽灵框 + 1 错类幽灵框
        assert tab.canvas._audit_flagged_gt == {0: "错类?"}
        assert not tab.canvas.grab().isNull()

        # 4) 一键采纳疑似漏标框：正式入框、自动消掉对应漏标幽灵框、支持 Ctrl+Z 一步撤回
        assert len(tab._doc.boxes) == 1
        tab.audit_accept_missing_btn.click()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2
        assert tab._doc.boxes[1].label == "loot"
        assert tab.audit_accept_missing_btn.isVisible() is False  # 待采纳漏标已清零
        assert len(tab.canvas._audit_overlays) == 1  # 仅剩错类幽灵框

        tab._undo()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 1
        assert tab.audit_accept_missing_btn.isVisible() is True

        # 5) 单图「忽略此图」移出异常列表，随后「清除反查」恢复全部 3 张图与默认顺序
        tab.audit_dismiss_img_btn.click()
        qt_app.processEvents()
        assert [p.name for p in tab._filtered_images] == [f_spurious.name]

        tab.clear_audit_btn.click()
        qt_app.processEvents()
        assert tab.audit_summary_bar.isVisible() is False
        assert tab.audit_banner.isVisible() is False
        assert tab.status_filter_combo.findData("audit") == -1
        assert [p.name for p in tab._filtered_images] == [
            f_clean.name,
            f_spurious.name,
            f_severe.name,
        ]
        assert tab.canvas._audit_overlays == []
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_sam_hover_live_contour_preview_and_click_handoff(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证 SAM 点选模式下鼠标悬停实时轮廓预览、点击无缝承接草稿轮廓以及开关与切模式清理。"""
    import threading
    import time

    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    frames_dir = tmp_path / "sam_hover_frames"
    f1 = frames_dir / "001.jpg"
    _write_sample_frame(f1, (320, 240))

    class _ContourFakeSamRefiner:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.cached_keys: set[str] = set()
            self.calls: list[list[tuple[float, float]]] = []
            self.last_cache_hit = True

        def has_cached_image(self, image_key: str) -> bool:
            with self._lock:
                return image_key in self.cached_keys

        def precompute_image(self, _img_bgr, *, image_key: str = "") -> bool:
            with self._lock:
                if image_key in self.cached_keys:
                    return False
                self.cached_keys.add(image_key)
                return True

        def segment_by_points_with_contours(self, _img_bgr, points, _labels, *, image_key: str = ""):
            with self._lock:
                self.cached_keys.add(image_key)
                self.calls.append(list(points))
                self.last_cache_hit = True
            px, py = points[0]
            x1, y1, x2, y2 = max(0.0, px - 35.0), max(0.0, py - 25.0), min(320.0, px + 35.0), min(240.0, py + 25.0)
            poly = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            return (x1, y1, x2, y2), [poly]

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        tab._sam_hover_timer.setInterval(20)
        tab._sam_precompute_timer.setInterval(20)
        device = tab._resolve_sam_device()
        fake = _ContourFakeSamRefiner()
        tab._sam_refiner_cache[("sam2.1_t.pt", device)] = fake

        # 非 SAM 点选模式时「悬停预览」复选框隐藏
        assert tab.sam_hover_preview_chk.isVisible() is False

        # 切入 Q 模式后复选框显示并预编码当前图特征
        tab.canvas.set_mode(AnnotationCanvasView.MODE_SAM_POINT)
        tab.sam_hover_preview_chk.setChecked(True)
        qt_app.processEvents()
        assert tab.sam_hover_preview_chk.isVisible() is True

        def _wait_idle() -> None:
            deadline = time.monotonic() + 4.0
            idle = 0
            while time.monotonic() < deadline:
                qt_app.processEvents()
                busy = any(
                    w is not None and w.isRunning()
                    for w in (tab.sam_precompute_worker, tab.sam_hover_worker, tab.sam_point_worker)
                )
                if not busy and not tab._sam_hover_timer.isActive() and not tab._sam_precompute_timer.isActive():
                    idle += 1
                    if idle >= 3:
                        break
                else:
                    idle = 0
                time.sleep(0.015)
            qt_app.processEvents()

        _wait_idle()
        assert tab.is_current_image_sam_cached() is True

        # 1) 模拟光标悬停在 (140, 110) -> 生成半透明轮廓与预览框，渲染无异常
        tab._on_sam_hover_pos_changed(140.0, 110.0)
        _wait_idle()
        h_rect, h_polys = tab.canvas.sam_hover_preview()
        assert h_rect == (105.0, 85.0, 175.0, 135.0)
        assert len(h_polys) == 1 and len(h_polys[0]) == 4
        assert not tab.canvas.grab().isNull()

        # 2) 左键点击落点 -> 清空悬停层并生成带轮廓的正式点选草稿预览
        tab.canvas._sam_points.append((140.0, 110.0, 1))
        tab.canvas.clear_sam_hover_preview()
        tab._on_sam_points_changed(list(tab.canvas._sam_points))
        _wait_idle()
        assert tab.canvas.sam_hover_preview()[0] is None
        assert tab.canvas.sam_preview_rect() == (105.0, 85.0, 175.0, 135.0)
        assert len(tab.canvas.sam_preview_contours()) == 1
        assert not tab.canvas.grab().isNull()

        # 3) 切回编辑模式 -> 隐藏「悬停预览」并清空残留轮廓
        tab.canvas.set_mode(AnnotationCanvasView.MODE_EDIT)
        qt_app.processEvents()
        assert tab.sam_hover_preview_chk.isVisible() is False
        assert tab.canvas.sam_hover_preview()[0] is None
        assert tab.canvas.sam_preview_contours() == []
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_sam_track_dialog_propagates_and_refreshes_status(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证工作台 SAM 2.1 连续帧向后追踪弹窗、落盘刷新列表圆点/进度、通知数据集页与详情标签展示。"""
    import time

    from yolo_studio.gui.sam_track_dialog import SamTrackDialog

    frames_dir = tmp_path / "sam_track_frames"
    f0 = frames_dir / "frame_000.jpg"
    f1 = frames_dir / "frame_001.jpg"
    f2 = frames_dir / "frame_002.jpg"
    for p in (f0, f1, f2):
        _write_sample_frame(p, (400, 300))

    f0.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "player",
                        "points": [[60.0, 50.0], [140.0, 150.0]],
                        "group_id": None,
                        "description": "",
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "monster",
                        "points": [[220.0, 70.0], [300.0, 170.0]],
                        "group_id": None,
                        "description": "",
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                ],
                "imagePath": f0.name,
                "imageHeight": 300,
                "imageWidth": 400,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def _fake_tracker(_start, targets, seeds):
        out = []
        for step, _p in enumerate(targets, start=1):
            row = []
            for b in seeds:
                row.append((b.x1 + step * 10.0, b.y1, b.x2 + step * 10.0, b.y2))
            out.append(row)
        return out

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    changed_dirs: list[str] = []
    win.labeling_tab.annotations_changed.connect(changed_dirs.append)
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # 第 0 帧有 2 个框且后续还有 2 帧 -> 向后追踪按钮可用
        assert tab.track_forward_btn.isEnabled() is True
        assert len(tab._resolve_following_image_paths()) == 2

        dlg = SamTrackDialog(
            f0,
            tab._resolve_following_image_paths(),
            list(tab._doc.boxes),  # type: ignore[union-attr]
            selected_box=tab._doc.boxes[0],  # type: ignore[union-attr]
            sam_model_name="sam2.1_t.pt",
            device="cpu",
            gpu_guard=win.gpu_guard,
            tracker_override=_fake_tracker,
            parent=tab,
        )
        try:
            dlg.show()
            qt_app.processEvents()
            assert dlg.frame_count_spin.value() == 2
            dlg._on_start()
            deadline = time.monotonic() + 5.0
            while (
                dlg.worker is not None
                and dlg.worker.isRunning()
                and time.monotonic() < deadline
            ):
                qt_app.processEvents()
                time.sleep(0.015)
            qt_app.processEvents()
            assert dlg.track_result is not None
            assert dlg.track_result.written_frames == 2
            assert dlg.track_result.total_added_boxes == 4
            assert dlg.done_btn.isVisible() is True
            track_res = dlg.track_result
        finally:
            dlg.close()

        # 应用追踪结果到工作台：列表状态刷新、发出目录变更通知、切至后续帧可见带追踪标签的新框
        tab._apply_sam_track_result(track_res)
        qt_app.processEvents()
        assert len(changed_dirs) >= 1
        assert "[2]" in tab.file_list.item(1).text()
        assert "[2]" in tab.file_list.item(2).text()

        tab.open_next_image()
        qt_app.processEvents()
        assert tab._doc is not None and len(tab._doc.boxes) == 2
        assert tab._doc.boxes[0].x1 == 70.0
        tab.canvas.select_box(0, emit_signal=True)
        qt_app.processEvents()
        assert "SAM 2 追踪" in tab.box_detail_label.text()

        # 切到最后一张时无后续帧 -> 向后追踪按钮自动置灰防呆
        tab.open_next_image()
        qt_app.processEvents()
        assert tab.track_forward_btn.isEnabled() is False
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_crosshair_style_geometry_color_settings_and_workbench_sync(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证十字准星中心留空线段几何、颜色键规范化、线型/描边默认值、设置弹窗选项、持久化往返及工作台画布即时同步。"""
    from yolo_studio.gui.annotation_canvas import (
        CROSSHAIR_COLOR_PRESETS,
        DEFAULT_CROSSHAIR_COLOR,
        crosshair_rgb,
        crosshair_dash_pattern,
        crosshair_segments,
        normalize_crosshair_color_key,
        normalize_crosshair_dash_key,
    )
    from yolo_studio.gui.app_settings import AppSettingsStore
    from yolo_studio.gui.settings_dialog import PAGE_GENERAL, SettingsDialog

    # 1) 中心留空几何：四段线均不覆盖光标周围 gap 区域，且裁剪在图像范围内
    segs = crosshair_segments(100.0, 50.0, 400.0, 300.0, 6.0)
    assert segs == [
        (0.0, 50.0, 94.0, 50.0),
        (106.0, 50.0, 400.0, 50.0),
        (100.0, 0.0, 100.0, 44.0),
        (100.0, 56.0, 100.0, 300.0),
    ]
    # 光标贴左上角时省略长度不足的两段
    assert crosshair_segments(2.0, 3.0, 400.0, 300.0, 6.0) == [
        (8.0, 3.0, 400.0, 3.0),
        (2.0, 9.0, 2.0, 300.0),
    ]

    # 2) 颜色键规范化：大小写/空白容错，未知值回退默认白色
    assert [k for k, _n, _rgb in CROSSHAIR_COLOR_PRESETS] == ["white", "yellow", "green", "magenta"]
    assert DEFAULT_CROSSHAIR_COLOR == "white"
    assert normalize_crosshair_color_key(" Yellow ") == "yellow"
    assert normalize_crosshair_color_key("rainbow") == "white"
    assert normalize_crosshair_color_key(None) == "white"
    assert crosshair_rgb("magenta") == (255, 0, 255)

    # 3) 持久化往返与非法值清洗
    settings_file = tmp_path / "crosshair.ini"
    store = AppSettingsStore(workspace_root=tmp_path)
    assert store.preferences.workbench_crosshair_color == "white"
    # 默认细虚线、无黑色描边
    assert store.preferences.workbench_crosshair_dashed is True
    assert store.preferences.workbench_crosshair_halo is False
    assert store.preferences.workbench_crosshair_dash == "medium"
    assert crosshair_dash_pattern("medium") == (8.0, 4.0)
    assert normalize_crosshair_dash_key(" LONG ") == "long"
    assert normalize_crosshair_dash_key("huge") == "medium"
    general_hits: list[int] = []
    store.general_changed.connect(lambda: general_hits.append(1))
    assert store.update(workbench_crosshair_color="green") is True
    assert general_hits == [1]
    assert store.update(workbench_crosshair_color="unknown-color") is True
    assert store.preferences.workbench_crosshair_color == "white"
    store.update(
        workbench_crosshair_color="yellow",
        workbench_crosshair_dashed=False,
        workbench_crosshair_halo=True,
        workbench_crosshair_dash="long",
    )
    store.save(QSettings(str(settings_file), QSettings.Format.IniFormat), force=True)
    restored = AppSettingsStore(workspace_root=tmp_path)
    assert restored.restore(QSettings(str(settings_file), QSettings.Format.IniFormat)) is True
    assert restored.preferences.workbench_crosshair_color == "yellow"
    assert restored.preferences.workbench_crosshair_dashed is False
    assert restored.preferences.workbench_crosshair_halo is True
    assert restored.preferences.workbench_crosshair_dash == "long"

    # 4) 设置弹窗：通用设置页提供带色块的颜色下拉，提交后工作台画布即时同步
    win = _make_window(tmp_path)
    win.show()
    qt_app.processEvents()
    try:
        canvas = win.labeling_tab.canvas
        assert canvas.crosshair_color() == "white"
        assert canvas.crosshair_style() == (True, False)
        assert canvas.crosshair_dash() == "medium"
        dlg = SettingsDialog(win.settings_store, workspace_root=tmp_path, initial_page=PAGE_GENERAL, parent=win)
        try:
            combo = dlg.wb_crosshair_color_combo
            assert combo.count() == len(CROSSHAIR_COLOR_PRESETS)
            assert combo.currentData() == "white"
            assert not combo.itemIcon(0).isNull()
            assert dlg.wb_crosshair_dashed_combo.currentData() is True
            assert dlg.wb_crosshair_halo_chk.isChecked() is False
            assert dlg.wb_crosshair_dash_combo.currentData() == "medium"
            assert dlg.wb_crosshair_dash_combo.isEnabled() is True
            dlg.wb_crosshair_dash_combo.setCurrentIndex(dlg.wb_crosshair_dash_combo.findData("short"))
            combo.setCurrentIndex(combo.findData("magenta"))
            dlg.wb_crosshair_dashed_combo.setCurrentIndex(dlg.wb_crosshair_dashed_combo.findData(False))
            # 切到实线后虚线长度下拉置灰
            assert dlg.wb_crosshair_dash_combo.isEnabled() is False
            dlg.wb_crosshair_halo_chk.setChecked(True)
            dlg.apply_changes()
        finally:
            dlg.close()
        qt_app.processEvents()
        assert win.settings_store.preferences.workbench_crosshair_color == "magenta"
        assert canvas.crosshair_color() == "magenta"
        assert canvas.crosshair_style() == (False, True)
        assert canvas.crosshair_dash() == "short"

        # 画布直接设置时同样做容错回退
        canvas.set_crosshair_color("not-a-color")
        assert canvas.crosshair_color() == "white"
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_directory_class_rename_merge_and_shortcut_help(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证类别全目录重命名（含备份）、合并到已有类别、确认弹窗统计与范围，以及 ?/F1 快捷键速查面板。"""
    from yolo_studio.gui.class_rename_dialog import ClassRenameDialog
    from yolo_studio.gui.shortcut_help_dialog import WORKBENCH_SHORTCUT_GROUPS

    frames_dir = tmp_path / "rename_frames"
    imgs = [frames_dir / f"f{i}.jpg" for i in range(3)]
    for p in imgs:
        _write_sample_frame(p, (200, 150))

    def _write_shapes(img: Path, labels: list[str]) -> None:
        img.with_suffix(".json").write_text(
            json.dumps(
                {
                    "version": "2.5.4",
                    "flags": {},
                    "shapes": [
                        {
                            "label": lb,
                            "points": [[10.0 + i * 30, 10.0], [30.0 + i * 30, 40.0]],
                            "shape_type": "rectangle",
                            "flags": {},
                        }
                        for i, lb in enumerate(labels)
                    ],
                    "imagePath": img.name,
                    "imageHeight": 150,
                    "imageWidth": 200,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    _write_shapes(imgs[0], ["hero", "monster"])
    _write_shapes(imgs[1], ["hero", "hero"])
    _write_shapes(imgs[2], ["monster"])

    def _labels(img: Path) -> list[str]:
        return [s["label"] for s in json.loads(img.with_suffix(".json").read_text(encoding="utf-8"))["shapes"]]

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    changed_dirs: list[str] = []
    win.labeling_tab.annotations_changed.connect(changed_dirs.append)
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()
        assert tab.current_image_path() == imgs[0].resolve()
        assert {"hero", "monster"} <= set(tab._classes)

        # 1) 确认弹窗：默认作用于整个目录，统计含当前图在内 2 张图 3 个框；合并时按钮文字变为「合并」
        dlg = ClassRenameDialog(
            "hero",
            list(tab._classes),
            dir_file_count=1,
            dir_shape_count=2,
            current_shape_count=1,
            has_directory=True,
            backup_hint="X",
            parent=tab,
        )
        try:
            assert dlg.apply_to_directory() is True
            assert "2 张图片，共 3 个框" in dlg.dir_radio.text()
            assert dlg.ok_btn.isEnabled() is False  # 未改名
            dlg.name_edit.setText("monster")
            assert dlg.is_merge() is True and dlg.ok_btn.text() == "合并"
            dlg.name_edit.setText("player")
            assert dlg.is_merge() is False and dlg.ok_btn.text() == "重命名"
            assert "备份" in dlg.info_label.text()
            dlg.cur_radio.setChecked(True)
            assert "两个不同类别" in dlg.info_label.text()
        finally:
            dlg.close()

        # 2) 全目录重命名 hero -> player：其它图先备份再改写，当前图同步保存
        assert tab._rename_class("hero", "player", apply_to_directory=True) is True
        qt_app.processEvents()
        assert _labels(imgs[0]) == ["player", "monster"]
        assert _labels(imgs[1]) == ["player", "player"]
        assert "player" in tab._classes and "hero" not in tab._classes
        assert tab._dirty is False
        backups = sorted((tmp_path / "data" / "backups").glob("label_rename_*"))
        assert len(backups) == 1
        assert json.loads((backups[0] / "f1.json").read_text(encoding="utf-8"))["shapes"][0]["label"] == "hero"
        assert (backups[0] / "manifest.json").is_file()
        assert changed_dirs
        assert "2 张图片 / 3 个框" in tab.save_state_label.text()

        # 3) 全目录合并 monster -> player：旧类别从清单移除
        assert tab._rename_class("monster", "player", apply_to_directory=True) is True
        qt_app.processEvents()
        assert _labels(imgs[0]) == ["player", "player"]
        assert _labels(imgs[2]) == ["player"]
        assert "monster" not in tab._classes
        assert tab._classes.count("player") == 1

        # 4) 快捷键速查：? 打开、再按关闭；分组覆盖关键快捷键；底栏按钮同样可打开
        all_keys = " ".join(k for _g, items in WORKBENCH_SHORTCUT_GROUPS for k, _d in items)
        for must in ("A / D", "Shift+V", "Ctrl+D", "? / F1", "Tab / Shift+Tab"):
            assert must in all_keys
        tab.canvas.setFocus()
        QTest.keyClick(tab.canvas, Qt.Key.Key_Question, Qt.KeyboardModifier.ShiftModifier)
        qt_app.processEvents()
        assert tab._shortcut_help_dlg is not None and tab._shortcut_help_dlg.isVisible()
        assert "复用上一张图的全部框" in tab._shortcut_help_dlg.browser.toPlainText()
        tab.show_shortcut_help()
        qt_app.processEvents()
        assert tab._shortcut_help_dlg.isVisible() is False
        tab.shortcut_help_btn.click()
        qt_app.processEvents()
        assert tab._shortcut_help_dlg.isVisible() is True
        tab._shortcut_help_dlg.close()
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_box_hide_lock_class_visibility_and_solo(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证单框隐藏/锁定（V/K 与保护逻辑）、按类别显隐/Solo 跨图保持以及索引重排安全性。"""
    from PyQt6.QtCore import QPointF

    frames_dir = tmp_path / "vis_lock_frames"
    f0 = frames_dir / "f0.jpg"
    f1 = frames_dir / "f1.jpg"
    for p in (f0, f1):
        _write_sample_frame(p, (400, 300))

    def _write_doc(img: Path, specs: list[tuple[str, float, float, float, float]]) -> None:
        img.with_suffix(".json").write_text(
            json.dumps(
                {
                    "version": "2.5.4",
                    "flags": {},
                    "shapes": [
                        {
                            "label": lb,
                            "points": [[x1, y1], [x2, y2]],
                            "shape_type": "rectangle",
                            "flags": {},
                        }
                        for lb, x1, y1, x2, y2 in specs
                    ],
                    "imagePath": img.name,
                    "imageHeight": 300,
                    "imageWidth": 400,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    _write_doc(
        f0,
        [
            ("hero", 40.0, 40.0, 140.0, 140.0),
            ("monster", 50.0, 50.0, 120.0, 120.0),  # 嵌套在 hero 内部，正常优先命中
            ("item", 240.0, 80.0, 320.0, 160.0),
        ],
    )
    _write_doc(
        f1,
        [
            ("hero", 60.0, 60.0, 160.0, 160.0),
            ("monster", 200.0, 60.0, 280.0, 140.0),
        ],
    )

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()
        assert tab._doc is not None and len(tab._doc.boxes) == 3

        # 1) 单框隐藏（V）：命中穿透到下层框、Tab 跳过隐藏框、且绝不置脏未保存标记
        assert tab.canvas._hit_test_box(QPointF(80.0, 80.0)) == 1  # monster 面积更小
        tab.canvas.select_box(1, emit_signal=True)
        qt_app.processEvents()
        QTest.keyClick(tab.canvas, Qt.Key.Key_V)
        qt_app.processEvents()
        assert tab._dirty is False
        assert tab.canvas.is_box_visible(1) is False
        assert tab.canvas._hit_test_box(QPointF(80.0, 80.0)) == 0  # 穿透命中 hero
        assert "[隐]" in tab.shape_list.item(1).text()
        assert tab.show_all_boxes_btn.isHidden() is False
        tab.activate_sidebar_tab("objects", expand=True, persist=False)
        qt_app.processEvents()
        assert tab.show_all_boxes_btn.isVisible() is True

        # Tab 轮选自动跳过隐藏的索引 1（0 -> 2 -> 0）
        tab.canvas.select_box(0, emit_signal=True)
        tab._cycle_selected_box(reverse=False)
        assert tab.canvas.selected_index() == 2
        tab._cycle_selected_box(reverse=False)
        assert tab.canvas.selected_index() == 0

        # 2) 单框锁定（K）：禁止手柄命中、禁止微调/改类/删除、清空仅删未锁定框
        QTest.keyClick(tab.canvas, Qt.Key.Key_K)
        qt_app.processEvents()
        assert tab._dirty is False
        assert tab.canvas.is_box_locked(0) is True
        assert tab.canvas._hit_test_handle(QPointF(40.0, 40.0)) is None
        assert tab.del_box_btn.isEnabled() is False
        assert tab.change_cls_btn.isEnabled() is False
        assert "[锁]" in tab.shape_list.item(0).text()

        orig_x1 = tab._doc.boxes[0].x1
        tab._nudge_selected_box(10, 0)
        assert tab._doc.boxes[0].x1 == orig_x1
        tab._relabel_box(0, "item")
        assert tab._doc.boxes[0].label == "hero"
        tab._delete_selected_box()
        assert len(tab._doc.boxes) == 3

        # 清空全部框时自动保留已锁定框，并把锁定索引重映射到 0
        tab._clear_all_boxes()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 1
        assert tab._doc.boxes[0].label == "hero"
        assert tab.canvas.is_box_locked(0) is True
        # 撤销恢复 3 框后先解锁再测试删除重排
        tab._undo()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 3
        tab._toggle_box_locked(2)  # 锁定 item (#2)
        tab._toggle_box_locked(0)  # 解锁 hero (#0)
        tab.canvas.select_box(0, emit_signal=True)
        tab._delete_selected_box()  # 删除 #0 后不自动选中下一个框，原 #2 移位到 #1，锁定状态跟着同步到 #1
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2
        assert tab.canvas.selected_index() == -1
        assert tab.canvas.selected_indices() == []
        assert tab.shape_list.selectedItems() == []
        assert tab.del_box_btn.isEnabled() is False
        # 连按一次删除不会误删下一个框
        tab._delete_selected_box()
        assert len(tab._doc.boxes) == 2
        assert tab._doc.boxes[1].label == "item"
        assert tab.canvas.is_box_locked(1) is True
        assert tab.canvas.is_box_locked(0) is False
        tab._undo()
        tab._unlock_all_boxes()
        tab._show_all_boxes_and_classes()
        tab._dirty = False

        # 3) 按类别隐藏与 Solo：跨图保持，重命名类别时同步隐藏集合，全显一键恢复
        tab._solo_class("hero")
        qt_app.processEvents()
        assert tab.canvas.is_box_visible(0) is True
        assert tab.canvas.is_box_visible(1) is False
        assert tab.canvas.is_box_visible(2) is False
        assert tab.show_all_classes_btn.isHidden() is False
        tab.activate_sidebar_tab("classes", expand=True, persist=False)
        qt_app.processEvents()
        assert tab.show_all_classes_btn.isVisible() is True

        tab.open_next_image()
        qt_app.processEvents()
        assert tab._doc is not None and tab._doc.image_path == f1.resolve()
        assert tab.canvas.is_box_visible(0) is True  # f1 的 hero 仍可见
        assert tab.canvas.is_box_visible(1) is False  # f1 的 monster 保持隐藏

        tab.show_all_classes_btn.click()
        qt_app.processEvents()
        assert tab.canvas.is_box_visible(1) is True
        assert tab.show_all_classes_btn.isVisible() is False
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_box_opacity_panel_and_searchable_class_picker(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证目标框填充/描边透明度滑块（含仅描边与设置持久化）与可搜索类别选择器（过滤/键盘/C/画后搜类）。"""
    from yolo_studio.gui.annotation_canvas import (
        DEFAULT_BOX_FILL_OPACITY,
        DEFAULT_BOX_STROKE_OPACITY,
        clamp_box_opacity,
    )
    from yolo_studio.gui.class_picker_dialog import ClassPickerDialog, filter_classes_by_query
    from yolo_studio.gui.settings_dialog import PAGE_GENERAL, SettingsDialog

    # 1) 纯函数：透明度夹紧与多关键词类别过滤排序
    assert clamp_box_opacity(-10, 150) == (0, 100)
    assert clamp_box_opacity("bad", None) == (DEFAULT_BOX_FILL_OPACITY, DEFAULT_BOX_STROKE_OPACITY)
    sample_classes = [
        "npc_shop",
        "boss_dragon",
        "boss",
        "mini_boss_fire",
        "player_mage",
    ]
    assert filter_classes_by_query(sample_classes, "boss") == ["boss", "boss_dragon", "mini_boss_fire"]
    assert filter_classes_by_query(sample_classes, "boss fire") == ["mini_boss_fire"]

    # 2) ClassPickerDialog 键盘 ↑↓ + Enter 与新建类别行为
    picker = ClassPickerDialog(sample_classes, current_label="player_mage", counts={"boss": 3})
    try:
        picker.show()
        qt_app.processEvents()
        assert picker.selected_label() == "player_mage"
        picker.search_edit.setText("boss")
        qt_app.processEvents()
        assert picker.selected_label() == "boss"
        # 下方向键切到第二匹配项 boss_dragon
        QTest.keyClick(picker.search_edit, Qt.Key.Key_Down)
        qt_app.processEvents()
        assert picker.selected_label() == "boss_dragon"
        # 输入全新类别名并回车直接新建
        picker.search_edit.setText("brand_new_cls")
        qt_app.processEvents()
        assert picker.selected_label() == "brand_new_cls"
        QTest.keyClick(picker.search_edit, Qt.Key.Key_Return)
        qt_app.processEvents()
        assert picker.result() == ClassPickerDialog.DialogCode.Accepted
        assert picker.selected_label() == "brand_new_cls"
    finally:
        picker.close()

    # 3) 工作台透明度滑块/仅描边、SettingsDialog 不覆盖透明度、持久化往返与画后搜类
    settings_file = tmp_path / "opacity_picker.ini"
    frames_dir = tmp_path / "op_frames"
    f0 = frames_dir / "frame0.jpg"
    _write_sample_frame(f0, (320, 240))

    s1 = QSettings(str(settings_file), QSettings.Format.IniFormat)
    win = MainWindow(workspace_root=tmp_path, lazy_init=True, settings=s1)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        tab._merge_classes(sample_classes, replace_order=True)
        qt_app.processEvents()

        # 通过透明度弹出菜单切换为“仅描边” (0%, 95%) 并检验按钮状态
        assert tab.canvas.box_opacity() == (DEFAULT_BOX_FILL_OPACITY, DEFAULT_BOX_STROKE_OPACITY)
        tab._apply_box_opacity(0, 75)
        qt_app.processEvents()
        assert tab.canvas.box_opacity() == (0, 75)
        assert "仅描边" in tab.box_opacity_btn.text()
        assert tab.box_opacity_btn.isChecked() is True

        # 打开全局设置弹窗改动别项并保存，不应把工作台透明度覆盖回默认值
        dlg = SettingsDialog(win.settings_store, workspace_root=tmp_path, initial_page=PAGE_GENERAL, parent=win)
        try:
            dlg.apply_changes()
        finally:
            dlg.close()
        qt_app.processEvents()
        assert win.settings_store.preferences.workbench_box_fill_opacity == 0
        assert win.settings_store.preferences.workbench_box_stroke_opacity == 75
        assert tab.canvas.box_opacity() == (0, 75)

        # 画完自动搜类：开启后画框自动弹出 ClassPickerDialog，选类即落框
        tab.prompt_label_after_draw_chk.setChecked(True)
        qt_app.processEvents()

        picked_titles: list[str] = []

        class _FakePicker:
            def __init__(self, classes, *, current_label="", counts=None, title="", parent=None):
                picked_titles.append(title)

            def exec(self) -> int:
                return int(ClassPickerDialog.DialogCode.Accepted)

            def selected_label(self) -> str:
                return "mini_boss_fire"

        monkeypatch.setattr("yolo_studio.gui.tab_labeling.ClassPickerDialog", _FakePicker)
        tab._on_canvas_box_drawn(20.0, 20.0, 120.0, 100.0)
        qt_app.processEvents()
        assert tab._doc is not None and len(tab._doc.boxes) == 1
        assert tab._doc.boxes[0].label == "mini_boss_fire"
        assert picked_titles and "选择或搜索类别" in picked_titles[-1]

        # 保存设置并在新窗口恢复验证透明度与画后搜类开关持久化
        win.settings_store.save(s1, force=True)
        s1.sync()
    finally:
        win.labeling_tab._dirty = False
        assert win.labeling_tab.prepare_for_close() is True
        win.close()

    s2 = QSettings(str(settings_file), QSettings.Format.IniFormat)
    win2 = MainWindow(workspace_root=tmp_path, lazy_init=True, settings=s2)
    try:
        assert win2.settings_store.preferences.workbench_box_fill_opacity == 0
        assert win2.settings_store.preferences.workbench_box_stroke_opacity == 75
        assert win2.settings_store.preferences.workbench_prompt_label_after_draw is True
        assert win2.labeling_tab.canvas.box_opacity() == (0, 75)
        assert win2.labeling_tab.prompt_label_after_draw_chk.isChecked() is True
    finally:
        win2.close()


def test_workbench_onion_skin_confidence_filter_and_multi_select_batch_ops(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证上一帧洋葱皮参考(O)、置信度阈值过滤与删低分、以及多选框(Ctrl/Shift/Ctrl+A)批量改类/平移/锁定/删除。"""
    from PyQt6.QtCore import QPointF

    frames_dir = tmp_path / "batch3_frames"
    f0 = frames_dir / "f0.jpg"
    f1 = frames_dir / "f1.jpg"
    # f0 与 f1 不同分辨率，顺便验证洋葱皮跨分辨率等比映射
    _write_sample_frame(f0, (200, 150))
    _write_sample_frame(f1, (400, 300))

    f0.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "hero",
                        "points": [[20.0, 30.0], [60.0, 90.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                ],
                "imagePath": f0.name,
                "imageHeight": 150,
                "imageWidth": 200,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    f1.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "hero",
                        "score": 0.92,
                        "points": [[40.0, 60.0], [120.0, 180.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "monster",
                        "score": 0.28,
                        "points": [[160.0, 60.0], [220.0, 140.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "monster",
                        "score": 0.35,
                        "points": [[260.0, 60.0], [320.0, 140.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "item",
                        "score": None,  # 人工手画无置信度框，永远不受阈值过滤与删低分影响
                        "points": [[160.0, 180.0], [240.0, 250.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                ],
                "imagePath": f1.name,
                "imageHeight": 300,
                "imageWidth": 400,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # f0 无带分框 -> 置信度过滤条默认隐藏，且无上一帧洋葱皮
        tab.activate_sidebar_tab("objects", expand=True, persist=False)
        qt_app.processEvents()
        assert tab.conf_filter_bar.isVisible() is False

        # 切到 f1：含 3 个带分框 + 1 个人工框 -> 置信度过滤条自动出现
        tab.open_next_image()
        qt_app.processEvents()
        assert tab._doc is not None and tab._doc.image_path == f1.resolve()
        assert tab.conf_filter_bar.isVisible() is True

        # 1) 上一帧洋葱皮参考 (O)：跨分辨率等比映射 f0 的 hero (20,30,60,90) -> (40,60,120,180)
        QTest.keyClick(tab.canvas, Qt.Key.Key_O)
        qt_app.processEvents()
        assert tab.onion_skin_btn.isChecked() is True
        assert tab.canvas.onion_skin_visible() is True
        assert len(tab.canvas._onion_skin_boxes) == 1
        ob = tab.canvas._onion_skin_boxes[0]
        assert (ob.x1, ob.y1, ob.x2, ob.y2) == (40.0, 60.0, 120.0, 180.0)
        QTest.keyClick(tab.canvas, Qt.Key.Key_O)
        qt_app.processEvents()
        assert tab.canvas.onion_skin_visible() is False

        # 2) 置信度阈值实时过滤与一键删低分：拉到 0.50 隐藏 0.28 & 0.35，但绝不隐藏人工框 item
        tab.conf_threshold_slider.setValue(50)
        qt_app.processEvents()
        assert tab.canvas.is_box_visible(0) is True   # 0.92
        assert tab.canvas.is_box_visible(1) is False  # 0.28
        assert tab.canvas.is_box_visible(2) is False  # 0.35
        assert tab.canvas.is_box_visible(3) is True   # None（人工框不受影响）
        assert "[低分]" in tab.shape_list.item(1).text()
        assert "删低分(2)" in tab.prune_low_conf_btn.text()

        # 锁定其中一个低分框 (#2) 后点击删低分 -> 仅删未锁定低分框 (#1)，保留锁定框 (#2) 且可 Ctrl+Z 撤回
        tab._toggle_box_locked(2)
        pruned = tab._prune_low_confidence_boxes()
        qt_app.processEvents()
        assert pruned == 1
        assert len(tab._doc.boxes) == 3
        assert tab.canvas.is_box_locked(1) is True  # 原 #2 重排到 #1
        tab._undo()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 4
        tab._unlock_all_boxes()
        tab.conf_reset_btn.click()
        qt_app.processEvents()
        assert tab.canvas.min_confidence() == 0.0
        assert all(tab.canvas.is_box_visible(i) for i in range(4))

        # 3) 多选批量操作：Ctrl+A 全选可见框 -> 批量改类、整组平移、批量锁定、批量删除（跳过锁定）
        tab.canvas.setFocus()
        QTest.keyClick(tab.canvas, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()
        assert tab.canvas.selected_indices() == [0, 1, 2, 3]
        assert "已多选 4 个目标框" in tab.box_detail_label.text()
        assert tab.change_cls_btn.text() == "批量改类"
        assert tab.box_del_inline_btn.text() == "批量删除"

        # 单独锁定 #0 后，多选 [0, 1, 2] 整组微调 +10px：仅未锁定的 #1/#2 移动，#0 不动，且单次撤销回退
        tab._toggle_box_locked(0)
        tab.canvas.select_boxes([0, 1, 2], primary=2, emit_signal=True)
        qt_app.processEvents()
        orig_x = [b.x1 for b in tab._doc.boxes]
        tab._nudge_selected_box(10, 0)
        qt_app.processEvents()
        assert tab._doc.boxes[0].x1 == orig_x[0]        # 锁定框不动
        assert tab._doc.boxes[1].x1 == orig_x[1] + 10.0
        assert tab._doc.boxes[2].x1 == orig_x[2] + 10.0

        # 多选批量改类（跳过锁定 #0，把 #1/#2 一次改为 item）
        changed = tab._relabel_boxes(tab.canvas.selected_indices(), "item")
        qt_app.processEvents()
        assert changed == 2
        assert tab._doc.boxes[0].label == "hero"
        assert tab._doc.boxes[1].label == "item"
        assert tab._doc.boxes[2].label == "item"

        # 多选整组拖拽（boxes_geometry_committed 信号）：同时更新多个框坐标并单次撤销
        tab.canvas.boxes_geometry_committed.emit(
            [
                (1, 180.0, 70.0, 240.0, 150.0),
                (2, 280.0, 70.0, 340.0, 150.0),
            ]
        )
        qt_app.processEvents()
        assert tab._doc.boxes[1].x1 == 180.0 and tab._doc.boxes[2].x1 == 280.0

        # 多选批量删除：选中 [0, 1, 2] 时自动保留锁定框 #0，一次性删掉 #1/#2
        tab.canvas.select_boxes([0, 1, 2], primary=2, emit_signal=True)
        tab._delete_selected_box()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2
        assert [b.label for b in tab._doc.boxes] == ["hero", "item"]
        assert tab.canvas.is_box_locked(0) is True

        # 验证整组夹紧工具不挤变形
        moved = tab.canvas._compute_multi_moved_rects(
            {0: (10.0, 10.0, 50.0, 50.0), 1: (300.0, 10.0, 380.0, 50.0)},
            QPointF(100.0, 0.0),  # 图像宽 400，最多右移 20
        )
        assert moved[0] == (30.0, 10.0, 70.0, 50.0)
        assert moved[1] == (320.0, 10.0, 400.0, 50.0)
    finally:
        win.labeling_tab._dirty = False
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_dataset_health_issue_notes_and_cursor_loupe(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证问题标记与备注(I/Shift+I/筛选/通过清除)、健康体检面板跳转聚焦，以及光标放大镜(M)渲染。"""
    from PyQt6.QtCore import QPointF

    frames_dir = tmp_path / "batch4_frames"
    f0 = frames_dir / "f0.jpg"
    f1 = frames_dir / "f1.jpg"
    f2 = frames_dir / "f2.jpg"
    for p in (f0, f1, f2):
        _write_sample_frame(p, (400, 300))

    f0.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "hero",
                        "points": [[40.0, 40.0], [140.0, 140.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                ],
                "imagePath": f0.name,
                "imageHeight": 300,
                "imageWidth": 400,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    f1.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "hero",
                        "points": [[60.0, 60.0], [160.0, 160.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "hero",
                        "points": [[62.0, 62.0], [160.0, 160.0]],  # 重复框
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "monster",
                        "points": [[220.0, 80.0], [225.0, 85.0]],  # 过小框
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                ],
                "imagePath": f1.name,
                "imageHeight": 300,
                "imageWidth": 400,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    f2.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {"issue_flag": True, "issue_note": "背景烟雾遮挡不确定"},
                "shapes": [
                    {
                        "label": "hero",
                        "points": [[100.0, 80.0], [180.0, 160.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                ],
                "imagePath": f2.name,
                "imageHeight": 300,
                "imageWidth": 400,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # 1) 问题标记与备注 + 筛选 + Shift+I 跳下一个问题 + F 通过自动清除
        assert tab.current_image_path() == f0.resolve()
        assert tab.set_current_image_issue(True, "脚部截断需确认") is True
        qt_app.processEvents()
        assert tab.review_banner.isVisible() is True
        assert "脚部截断需确认" in tab.review_banner_label.text()
        assert "⚑" in tab.file_list.item(0).text()

        # 按「待确认问题」筛选应只显示 f0 与 f2
        issue_idx = tab.status_filter_combo.findData("issue")
        assert issue_idx >= 0
        tab.status_filter_combo.setCurrentIndex(issue_idx)
        qt_app.processEvents()
        assert tab.file_list.count() == 2

        # Shift+I 跳到下一张问题图 f2
        assert tab.open_next_issue_image() is True
        qt_app.processEvents()
        assert tab.current_image_path() == f2.resolve()
        assert "背景烟雾遮挡不确定" in tab.review_banner_label.text()

        # F 确认通过 f2 自动清除 issue_flag 与 issue_note
        tab._verify_and_next()
        qt_app.processEvents()
        f2_saved = json.loads(f2.with_suffix(".json").read_text(encoding="utf-8"))
        assert f2_saved["flags"].get("issue_flag") is False
        assert f2_saved["flags"].get("issue_note") == ""

        # 切回全部查看健康体检面板
        tab.status_filter_combo.setCurrentIndex(0)
        qt_app.processEvents()

        # 2) 健康体检面板：检出 f1 的重复框与过小框、f0 的问题标记，双击跳转并自动选中该框
        dlg = tab.open_dataset_health_dialog()
        assert dlg is not None and dlg.isVisible()
        qt_app.processEvents()
        assert len(dlg.report().issues) >= 3
        dup_row = next(
            i for i, it in enumerate(dlg._visible_issues) if it.image_path == f1.resolve() and it.box_index is not None
        )
        expected_box_idx = dlg._visible_issues[dup_row].box_index
        dlg.issue_table.selectRow(dup_row)
        dlg.jump_issue_btn.click()
        qt_app.processEvents()
        assert tab.current_image_path() == f1.resolve()
        assert tab.canvas.selected_index() == expected_box_idx
        dlg.close()

        # 3) 光标局部放大镜 (M)：快捷键开关与离屏视口绘制无异常
        assert tab.loupe_btn.isChecked() is False
        assert tab.canvas.loupe_enabled() is False
        QTest.keyClick(tab.canvas, Qt.Key.Key_M)
        qt_app.processEvents()
        assert tab.loupe_btn.isChecked() is True
        assert tab.canvas.loupe_enabled() is True
        tab.canvas._cursor_scene_pos = QPointF(100.0, 100.0)
        tab.canvas._last_cursor_view_pos = QPointF(120.0, 120.0)
        tab.canvas.viewport().update()
        shot = tab.canvas.viewport().grab()
        assert not shot.isNull()
        QTest.keyClick(tab.canvas, Qt.Key.Key_M)
        qt_app.processEvents()
        assert tab.canvas.loupe_enabled() is False
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_custom_class_colors_add_change_rename_and_persist(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证添加类别预选颜色、右键/API 修改与恢复默认色、重命名颜色迁移及跨会话持久化。"""
    from yolo_studio.core.annotation_io import (
        default_label_color_rgb,
        has_custom_label_color,
        label_color_rgb,
        normalize_custom_label_colors,
        parse_hex_rgb,
        set_custom_label_colors,
    )
    from yolo_studio.gui.settings_dialog import PAGE_GENERAL, SettingsDialog

    # 1) 核心颜色解析与清洗
    assert parse_hex_rgb("#FF3366") == (255, 51, 102)
    assert parse_hex_rgb("00aa55") == (0, 170, 85)
    assert parse_hex_rgb("not-a-color") is None
    assert normalize_custom_label_colors({" hero ": "#FF00AA", "": "#112233", "bad": "xyz"}) == {
        "hero": "#ff00aa"
    }

    settings_file = tmp_path / "class_colors.ini"
    frames_dir = tmp_path / "color_frames"
    f0 = frames_dir / "f0.jpg"
    _write_sample_frame(f0, (320, 240))

    s1 = QSettings(str(settings_file), QSettings.Format.IniFormat)
    win = MainWindow(workspace_root=tmp_path, lazy_init=True, settings=s1)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # 2) 添加类别前预选颜色 -> 添加后生效并自动复位待选色为自动
        tab._pending_new_class_color = (255, 40, 120)
        tab._refresh_new_class_color_button()
        tab.new_class_edit.setText("boss")
        tab._on_add_class_from_input()
        qt_app.processEvents()
        assert "boss" in tab._classes
        assert label_color_rgb("boss") == (255, 40, 120)
        assert has_custom_label_color("boss") is True
        assert tab._pending_new_class_color is None  # 自动复位，不污染下个类别

        # 3) 修改已有类别颜色 & 打开 SettingsDialog 不覆盖自定义类别色
        assert tab.set_class_color("boss", "#12ab34") is True
        assert label_color_rgb("boss") == (0x12, 0xAB, 0x34)
        dlg = SettingsDialog(win.settings_store, workspace_root=tmp_path, initial_page=PAGE_GENERAL, parent=win)
        try:
            dlg.apply_changes()
        finally:
            dlg.close()
        qt_app.processEvents()
        assert win.settings_store.preferences.workbench_class_colors.get("boss") == "#12ab34"

        # 4) 重命名类别自动迁移自定义颜色；恢复默认自动色回退哈希色
        assert tab._rename_class("boss", "raid_boss", apply_to_directory=False) is True
        assert label_color_rgb("raid_boss") == (0x12, 0xAB, 0x34)
        assert has_custom_label_color("boss") is False

        tab.set_class_color("hero", (250, 200, 10))
        assert tab.set_class_color("raid_boss", None) is True
        assert has_custom_label_color("raid_boss") is False
        assert label_color_rgb("raid_boss") == default_label_color_rgb("raid_boss")

        # 5) 持久化往返：保存并重启新窗口后仍记住 hero 的自定义颜色
        win.settings_store.save(s1, force=True)
        s1.sync()
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()

    set_custom_label_colors({})
    assert label_color_rgb("hero") == default_label_color_rgb("hero")

    s2 = QSettings(str(settings_file), QSettings.Format.IniFormat)
    win2 = MainWindow(workspace_root=tmp_path, lazy_init=True, settings=s2)
    try:
        assert win2.settings_store.preferences.workbench_class_colors == {"hero": "#fac80a"}
        assert label_color_rgb("hero") == (250, 200, 10)
    finally:
        win2.close()
        set_custom_label_colors({})


def test_label_audit_dialog_avoids_dir_prefill_and_discovers_latest_best_pt(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证模型反查弹窗在无训练权重时不误填 runs 目录，并在存在 best.pt 时自动选中最新权重。"""
    import os
    from yolo_studio.gui.label_audit_dialog import LabelAuditDialog

    img = tmp_path / "f0.jpg"
    _write_sample_frame(img, (200, 150))

    # 1) 尚无任何训练权重：输入框保持留空（不把 runs 目录塞进去），浏览起始目录指向工作区/runs
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)
    dlg_empty = LabelAuditDialog([img], tmp_path, default_weights="")
    try:
        assert dlg_empty.weights_picker.text() == ""
        assert dlg_empty.weights_picker.browse_dir == str((tmp_path / "runs").resolve())
        assert "未发现已训练权重" in dlg_empty.summary_label.text()
    finally:
        dlg_empty.close()

    # 2) runs 下存在多个训练权重：自动挑选最新修改时间的 best.pt
    old_pt = tmp_path / "runs" / "exp1" / "weights" / "best.pt"
    new_pt = tmp_path / "runs" / "exp2" / "weights" / "best.pt"
    old_pt.parent.mkdir(parents=True, exist_ok=True)
    new_pt.parent.mkdir(parents=True, exist_ok=True)
    old_pt.write_bytes(b"old-weights")
    new_pt.write_bytes(b"new-weights")
    os.utime(old_pt, (1_700_000_000, 1_700_000_000))
    os.utime(new_pt, (1_700_001_000, 1_700_001_000))

    dlg_found = LabelAuditDialog([img], tmp_path, default_weights="")
    try:
        assert Path(dlg_found.weights_picker.text()) == new_pt.resolve()
        assert "已自动载入最近训练权重" in dlg_found.summary_label.text()
    finally:
        dlg_found.close()


def test_workbench_sequential_visibility_stack_checkbox_and_solo_inspect(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证指向/选中显隐快捷键(V/U)、列表小眼睛图标、工具条顺隐顺显、Ctrl+H 与逐框单显巡检([ / ])。"""
    from PyQt6.QtCore import QEvent, QPoint, QPointF
    from PyQt6.QtGui import QMouseEvent
    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView
    from yolo_studio.gui.shortcut_help_dialog import WORKBENCH_SHORTCUT_GROUPS
    from yolo_studio.gui.tab_labeling import _SHAPE_VISIBLE_ROLE

    frames_dir = tmp_path / "seq_vis_frames"
    f0 = frames_dir / "f0.jpg"
    f1 = frames_dir / "f1.jpg"
    _write_sample_frame(f0, (400, 300))
    _write_sample_frame(f1, (400, 300))

    def _write_doc(img: Path, specs: list[tuple[str, float, float, float, float]]) -> None:
        img.with_suffix(".json").write_text(
            json.dumps(
                {
                    "version": "1.0",
                    "flags": {},
                    "shapes": [
                        {
                            "label": lb,
                            "points": [[x1, y1], [x2, y2]],
                            "shape_type": "rectangle",
                            "flags": {},
                        }
                        for lb, x1, y1, x2, y2 in specs
                    ],
                    "imagePath": img.name,
                    "imageHeight": 300,
                    "imageWidth": 400,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    _write_doc(
        f0,
        [
            ("hero", 20.0, 20.0, 140.0, 140.0),      # 外层框
            ("monster", 40.0, 40.0, 110.0, 110.0),   # 嵌套在 hero 内部的重叠框
            ("item", 250.0, 60.0, 330.0, 140.0),     # 远处独立框
        ],
    )
    _write_doc(
        f1,
        [
            ("hero", 40.0, 40.0, 120.0, 120.0),
            ("item", 180.0, 60.0, 260.0, 140.0),
        ],
    )

    # 校验快捷键速查面板已同步登记 V / U / Ctrl+H / [ / ]
    all_shortcut_keys = {k for _grp, items in WORKBENCH_SHORTCUT_GROUPS for k, _desc in items}
    assert {"V", "U", "Ctrl+H", "[ / ]"}.issubset(all_shortcut_keys)

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()
        assert tab._doc is not None and len(tab._doc.boxes) == 3

        def _move_canvas_cursor(scene_x: float, scene_y: float) -> None:
            vp_pt = tab.canvas.mapFromScene(QPointF(scene_x, scene_y))
            ev = QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(vp_pt),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            tab.canvas.mouseMoveEvent(ev)
            qt_app.processEvents()

        def _leave_canvas_cursor() -> None:
            tab.canvas.leaveEvent(QEvent(QEvent.Type.Leave))
            qt_app.processEvents()

        def _click_eye(row: int) -> None:
            eye_pos = tab.shape_list.eye_rect_for_row(row).center()
            QTest.mouseClick(tab.shape_list.viewport(), Qt.MouseButton.LeftButton, pos=eye_pos)
            qt_app.processEvents()

        # 显隐控制条在窄侧栏下保持紧凑不撑爆，且列表项绝不使用原生复选框
        assert tab.box_vis_bar.sizeHint().width() <= 270
        assert tab.seq_hide_box_btn.isEnabled() is True
        assert tab.seq_show_box_btn.isEnabled() is False
        assert tab.hide_all_boxes_btn.isEnabled() is True
        assert tab.show_all_boxes_btn.isEnabled() is False
        for i in range(3):
            it = tab.shape_list.item(i)
            assert not bool(it.flags() & Qt.ItemFlag.ItemIsUserCheckable)
            assert it.data(Qt.ItemDataRole.CheckStateRole) is None
            assert it.data(_SHAPE_VISIBLE_ROLE) is True

        # 1) 快捷键 V / U 严格只针对鼠标指向的或当前选中的框
        # 1a) 光标未指向且未选中任何框：按 V 不隐藏任何框
        _leave_canvas_cursor()
        tab.canvas.select_box(-1, emit_signal=True)
        QTest.keyClick(tab.canvas, Qt.Key.Key_V)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, True]

        # 1b) 画布悬停重叠区 (75, 75) 未点击选中：连按 V 逐层隐藏 #1(monster) -> #0(hero)，绝不波及远处 #2(item)
        _move_canvas_cursor(75.0, 75.0)
        assert tab.canvas.hovered_visible_box_index() == 1
        QTest.keyClick(tab.canvas, Qt.Key.Key_V)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, False, True]
        assert tab.shape_list.item(1).data(_SHAPE_VISIBLE_ROLE) is False
        assert tab.canvas.hovered_visible_box_index() == 0  # 自动穿透高亮下层 hero
        assert tab._dirty is False

        QTest.keyClick(tab.canvas, Qt.Key.Key_V)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, False, True]
        assert tab._hidden_box_order == [1, 0]

        # 重叠区已无可见框，原地再按 V 绝不误藏远处的 item(#2)
        QTest.keyClick(tab.canvas, Qt.Key.Key_V)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, False, True]

        # 1c) 光标移到画布空白处 (380, 280) 且未选中任何框：按 U 无需指向，直接按隐藏顺序后进先出恢复 #0 -> #1，且绝不自动选中
        _move_canvas_cursor(380.0, 280.0)
        assert tab.canvas.selected_index() == -1
        QTest.keyClick(tab.canvas, Qt.Key.Key_U)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, False, True]
        assert tab.canvas.selected_index() == -1  # 显示后不自动选中

        # 即使此时选中着另一个框 #2，按 U 仍按后进先出恢复 #1 且保持原有选中 #2 不被抢占
        tab.canvas.select_box(2, emit_signal=True)
        qt_app.processEvents()
        QTest.keyClick(tab.canvas, Qt.Key.Key_U)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, True]
        assert tab.canvas.selected_index() == 2
        assert tab._hidden_box_order == []
        tab.canvas.select_box(-1, emit_signal=True)

        # 1d) 画框模式下鼠标指着 item (290, 100) 按 V 同样仅隐藏鼠标指向的框
        tab.canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        _move_canvas_cursor(290.0, 100.0)
        QTest.keyClick(tab.canvas, Qt.Key.Key_V)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, False]
        tab.canvas.set_mode(AnnotationCanvasView.MODE_EDIT)

        # 1e) 光标离开画布后，按 U 直接倒序恢复 #2（不自动选中），再选中 #2 按 V 隐藏
        _leave_canvas_cursor()
        QTest.keyClick(tab.canvas, Qt.Key.Key_U)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, True]
        assert tab.canvas.selected_index() == -1
        tab.shape_list.setCurrentRow(2)
        qt_app.processEvents()
        QTest.keyClick(tab.shape_list, Qt.Key.Key_V)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, False]

        # 1f) 鼠标悬停在右侧目标框列表可见行上（未点选）：按 V 隐藏该行；按 U 按隐藏顺序倒序恢复且不自动选中
        tab.canvas.select_box(-1, emit_signal=True)
        row0_text_pt = QPoint(
            tab.shape_list.eye_rect_for_row(0).right() + 20,
            tab.shape_list.eye_rect_for_row(0).center().y(),
        )
        tab.shape_list.mouseMoveEvent(
            QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(row0_text_pt),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        assert tab.shape_list.hovered_row() == 0
        QTest.keyClick(tab.shape_list, Qt.Key.Key_V)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, True, False]
        assert tab._hidden_box_order == [2, 0]
        tab.shape_list.leaveEvent(QEvent(QEvent.Type.Leave))
        QTest.keyClick(tab.canvas, Qt.Key.Key_U)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, False]
        assert tab.canvas.selected_index() == -1
        QTest.keyClick(tab.canvas, Qt.Key.Key_U)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, True]
        assert tab.canvas.selected_index() == -1

        # 2) 工具条「隐(V)」/「显(U)」按钮保持顺序隐藏与后进先出显示（不自动选中），Ctrl+H 一键全隐/全显
        tab.canvas.select_box(-1, emit_signal=True)
        tab.seq_hide_box_btn.click()
        tab.seq_hide_box_btn.click()
        tab.seq_hide_box_btn.click()
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, False, False]
        assert tab._hidden_box_order == [0, 1, 2]
        tab.seq_show_box_btn.click()
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, False, True]
        assert tab.canvas.selected_index() == -1
        tab.show_all_boxes_btn.click()
        qt_app.processEvents()

        # Ctrl+H 一键全隐后，直接按 U 按 #0 -> #1 顺次恢复且不自动选中，再 Ctrl+H 全隐/全显
        QTest.keyClick(tab.canvas, Qt.Key.Key_H, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, False, False]
        QTest.keyClick(tab.canvas, Qt.Key.Key_U)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, False, False]
        assert tab.canvas.selected_index() == -1
        QTest.keyClick(tab.canvas, Qt.Key.Key_H, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, False, False]
        QTest.keyClick(tab.canvas, Qt.Key.Key_H, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, True]

        # 输入框获得焦点时 Ctrl+H / V / U 不误触工作台显隐
        tab.new_class_edit.setFocus()
        qt_app.processEvents()
        QTest.keyClick(tab.new_class_edit, Qt.Key.Key_H, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClick(tab.new_class_edit, Qt.Key.Key_V)
        qt_app.processEvents()
        assert all(tab.canvas.is_box_visible(i) for i in range(3))
        tab.canvas.setFocus()
        qt_app.processEvents()

        # 3) 右侧目标框列表每行左侧小眼睛图标单击/双击切换显隐（双击绝不误弹改类窗，且正常完成绘制）
        relabel_called: list[bool] = []
        monkeypatch.setattr(tab, "_prompt_relabel_selected_box", lambda: relabel_called.append(True))
        _click_eye(2)
        assert tab.canvas.is_box_visible(2) is False
        assert tab.shape_list.item(2).data(_SHAPE_VISIBLE_ROLE) is False
        assert tab._hidden_box_order == [2]
        assert tab._dirty is False
        # 离屏抓取渲染校验自定义小眼睛委托在睁眼/闭眼/选中态下均无绘制异常
        rendered_pix = tab.shape_list.grab()
        assert not rendered_pix.isNull() and rendered_pix.width() > 0

        # 双击小眼睛热区仅切换显隐，不弹出改类对话框
        eye2_pos = tab.shape_list.eye_rect_for_row(2).center()
        QTest.mouseDClick(tab.shape_list.viewport(), Qt.MouseButton.LeftButton, pos=eye2_pos)
        qt_app.processEvents()
        assert relabel_called == []
        assert tab.canvas.is_box_visible(2) is True
        assert tab._hidden_box_order == []

        # 4) 逐框单显（Solo 巡检）：[ / ] 与 Tab 顺序巡检，Esc 还原进入前显隐态
        _click_eye(2)
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, False]

        tab.canvas.select_box(-1, emit_signal=True)
        QTest.keyClick(tab.canvas, Qt.Key.Key_BracketRight)
        qt_app.processEvents()
        assert tab.solo_inspect_btn.isChecked() is True
        assert tab._solo_inspect_index == 0
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, False, False]
        assert "单显1/3" in tab.obj_title_label.text()

        QTest.keyClick(tab.canvas, Qt.Key.Key_BracketRight)
        qt_app.processEvents()
        assert tab._solo_inspect_index == 1
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, True, False]

        tab._cycle_selected_box(reverse=False)
        qt_app.processEvents()
        assert tab._solo_inspect_index == 2
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, False, True]

        QTest.keyClick(tab.canvas, Qt.Key.Key_BracketLeft)
        qt_app.processEvents()
        assert tab._solo_inspect_index == 1
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [False, True, False]

        # Esc 退出巡检并精准还原进入前的显隐态（#2 维持隐藏）
        QTest.keyClick(tab.canvas, Qt.Key.Key_Escape)
        qt_app.processEvents()
        assert tab._solo_inspect_index is None
        assert tab.solo_inspect_btn.isChecked() is False
        assert [tab.canvas.is_box_visible(i) for i in range(3)] == [True, True, False]

        # 5) 单显巡检中删除当前独显框自动续接下一框；Ctrl+H 直接退出单显并全显
        tab.solo_inspect_btn.click()
        qt_app.processEvents()
        assert tab._solo_inspect_index == 1
        tab._delete_selected_box()
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2
        assert tab._solo_inspect_index == 1
        assert [tab.canvas.is_box_visible(i) for i in range(2)] == [False, True]
        QTest.keyClick(tab.canvas, Qt.Key.Key_H, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()
        assert tab._solo_inspect_index is None
        assert [tab.canvas.is_box_visible(i) for i in range(2)] == [True, True]
        tab._undo()
        tab._dirty = False

        # 6) 切图自动重置单框隐藏栈与单显状态
        tab.solo_inspect_btn.click()
        qt_app.processEvents()
        assert tab._solo_inspect_index is not None
        tab.open_next_image()
        qt_app.processEvents()
        assert tab._doc is not None and tab._doc.image_path == f1.resolve()
        assert tab._solo_inspect_index is None
        assert tab._hidden_box_order == []
        assert all(tab.canvas.is_box_visible(i) for i in range(2))
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_canvas_label_style_defaults_inside_placement_and_settings_persistence(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证参考 X-AnyLabeling 的框内紧凑标签默认样式、像素绘制落位及全局设置持久化同步。"""
    from PyQt6.QtGui import QColor, QImage, QPainter, QPixmap
    from yolo_studio.core.annotation_io import RectAnnotation
    from yolo_studio.gui.annotation_canvas import (
        DEFAULT_LABEL_FONT_SIZE,
        DEFAULT_LABEL_POSITION,
        LABEL_POSITION_INSIDE,
        LABEL_POSITION_OUTSIDE,
        clamp_label_font_size,
        compute_label_rect_screen,
        label_text_color_for_bg,
        normalize_label_position,
    )
    from yolo_studio.gui.settings_dialog import PAGE_GENERAL, SettingsDialog

    # 1) 工具函数默认值、边界夹紧与高对比文字色校验
    assert DEFAULT_LABEL_FONT_SIZE == 8
    assert DEFAULT_LABEL_POSITION == LABEL_POSITION_INSIDE
    assert clamp_label_font_size(2) == 6
    assert clamp_label_font_size(99) == 14
    assert clamp_label_font_size("bad") == 8
    assert normalize_label_position("OUTSIDE") == LABEL_POSITION_OUTSIDE
    assert normalize_label_position("unknown") == LABEL_POSITION_INSIDE
    assert label_text_color_for_bg(QColor(220, 38, 38)) == QColor(255, 255, 255)
    assert label_text_color_for_bg(QColor(234, 179, 8)) == QColor("#111827")

    # 2) 标签矩形坐标：inside 紧贴框内 (0, 0)；outside 位于框外上方，贴顶边时自动内折
    in_rect = compute_label_rect_screen(y1=80.0, tw=44.0, th=13.0, inv=1.0, inside=True)
    assert in_rect.left() == 0.0 and in_rect.top() == 0.0
    out_rect = compute_label_rect_screen(y1=80.0, tw=44.0, th=13.0, inv=1.0, inside=False)
    assert out_rect.top() == pytest.approx(-14.0)
    out_fold = compute_label_rect_screen(y1=4.0, tw=44.0, th=13.0, inv=1.0, inside=False)
    assert out_fold.top() == 0.0

    # 3) 画布默认启用 8pt + 框内左上角，并实际渲染验证框内/框外落位互不越界
    win = _make_window(tmp_path)
    try:
        canvas = win.labeling_tab.canvas
        assert canvas.label_font_size() == 8
        assert canvas.label_position() == LABEL_POSITION_INSIDE

        bg_img = QImage(320, 240, QImage.Format.Format_ARGB32)
        bg_img.fill(QColor(24, 30, 38))
        canvas.resize(360, 280)
        canvas.set_image(QPixmap.fromImage(bg_img), 320, 240, auto_fit=False)
        canvas.resetTransform()
        canvas.set_box_opacity(fill=0, stroke=100)
        canvas.set_boxes([RectAnnotation(label="monster", x1=60, y1=80, x2=180, y2=160)])

        def _count_non_bg(img: QImage, x0: int, y0: int, w: int, h: int) -> int:
            cnt = 0
            for yy in range(max(0, y0), min(img.height(), y0 + h)):
                for xx in range(max(0, x0), min(img.width(), x0 + w)):
                    c = img.pixelColor(xx, yy)
                    if abs(c.red() - 24) + abs(c.green() - 30) + abs(c.blue() - 38) > 25:
                        cnt += 1
            return cnt

        def _measure_regions() -> tuple[int, int]:
            canvas.set_box_opacity(fill=0, stroke=100)
            canvas.centerOn(160.0, 120.0)
            p_tl = canvas.mapFromScene(60.0, 80.0)
            out = QImage(canvas.viewport().size(), QImage.Format.Format_ARGB32)
            out.fill(QColor(0, 0, 0))
            painter = QPainter(out)
            try:
                canvas.render(painter)
            finally:
                painter.end()
            above = _count_non_bg(out, p_tl.x() + 4, p_tl.y() - 12, 32, 9)
            inside = _count_non_bg(out, p_tl.x() + 4, p_tl.y() + 3, 32, 9)
            return above, inside

        # 框内模式：框顶上方留空区保持底色，框内左上角被标签底块与文字覆盖
        above_inside, inside_inside = _measure_regions()
        assert above_inside == 0
        assert inside_inside > 120

        # 4) 通过设置弹窗切换为 10pt + 框外上方并持久化验证跨会话恢复
        dlg = SettingsDialog(win.settings_store, tmp_path, initial_page=PAGE_GENERAL, parent=win)
        try:
            assert dlg.wb_label_font_size_spin.value() == 8
            assert dlg.wb_label_position_combo.currentData() == LABEL_POSITION_INSIDE
            dlg.wb_label_font_size_spin.setValue(10)
            dlg.wb_label_position_combo.setCurrentIndex(
                dlg.wb_label_position_combo.findData(LABEL_POSITION_OUTSIDE)
            )
            dlg.apply_changes()
        finally:
            dlg.close()
        qt_app.processEvents()

        assert win.settings_store.preferences.workbench_label_font_size == 10
        assert win.settings_store.preferences.workbench_label_position == LABEL_POSITION_OUTSIDE
        assert canvas.label_font_size() == 10
        assert canvas.label_position() == LABEL_POSITION_OUTSIDE

        above_outside, inside_outside = _measure_regions()
        assert above_outside > 120
        assert inside_outside == 0

        win.settings_store.save(win.settings, force=True)
        win.settings.sync()
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()

    # 重建窗口后配置自动恢复
    win2 = _make_window(tmp_path)
    try:
        assert win2.settings_store.preferences.workbench_label_font_size == 10
        assert win2.settings_store.preferences.workbench_label_position == LABEL_POSITION_OUTSIDE
        assert win2.labeling_tab.canvas.label_font_size() == 10
        assert win2.labeling_tab.canvas.label_position() == LABEL_POSITION_OUTSIDE
    finally:
        assert win2.labeling_tab.prepare_for_close() is True
        win2.close()


def test_draw_box_auto_return_to_edit_mode_and_continuous_setting(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证画框完成后默认自动返回编辑模式、取消选类弹窗时不退出画框、及设置切换连续画框与持久化。"""
    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView
    from yolo_studio.gui.class_picker_dialog import ClassPickerDialog
    from yolo_studio.gui.settings_dialog import PAGE_GENERAL, SettingsDialog

    frames_dir = tmp_path / "draw_exit_frames"
    _write_sample_frame(frames_dir / "f0.jpg", size=(320, 240))

    win = _make_window(tmp_path)
    try:
        tab = win.labeling_tab
        assert win.settings_store.preferences.workbench_exit_draw_after_box is True
        assert tab._exit_draw_after_box is True
        assert tab.open_directory(frames_dir) is True
        tab._set_active_class("monster")
        qt_app.processEvents()

        # 1) 默认开启：画框模式下完成画框后，新框不选中且自动切回编辑模式
        tab.canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        assert tab.canvas.drawing() is True
        tab.canvas.box_drawn.emit(30.0, 40.0, 120.0, 130.0)
        qt_app.processEvents()
        assert tab._doc is not None and len(tab._doc.boxes) == 1
        assert tab.canvas.selected_index() == -1
        assert tab.canvas.editing() is True
        assert tab.edit_mode_btn.isChecked() is True
        assert tab.draw_mode_btn.isChecked() is False

        # 2) 开启画后搜类但在类别选择弹窗点取消：未落框，仍保持画框模式
        class _CancelPicker:
            def __init__(self, *_args, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return int(ClassPickerDialog.DialogCode.Rejected)

        tab.prompt_label_after_draw_chk.setChecked(True)
        monkeypatch.setattr("yolo_studio.gui.tab_labeling.ClassPickerDialog", _CancelPicker)
        tab.canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        tab.canvas.box_drawn.emit(140.0, 40.0, 210.0, 110.0)
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 1
        assert tab.canvas.drawing() is True
        tab.prompt_label_after_draw_chk.setChecked(False)

        # 3) 在设置弹窗取消勾选「画完一个框后自动返回编辑模式」：画完框后保持画框模式可连续画框
        dlg = SettingsDialog(win.settings_store, tmp_path, initial_page=PAGE_GENERAL, parent=win)
        try:
            assert dlg.wb_exit_draw_after_box_chk.isChecked() is True
            dlg.wb_exit_draw_after_box_chk.setChecked(False)
            dlg.apply_changes()
        finally:
            dlg.close()
        qt_app.processEvents()

        assert win.settings_store.preferences.workbench_exit_draw_after_box is False
        assert tab._exit_draw_after_box is False

        tab.canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        tab.canvas.box_drawn.emit(150.0, 50.0, 230.0, 140.0)
        qt_app.processEvents()
        assert len(tab._doc.boxes) == 2
        assert tab.canvas.selected_index() == -1
        assert tab.canvas.drawing() is True

        win.settings_store.save(win.settings, force=True)
        win.settings.sync()
    finally:
        win.labeling_tab._dirty = False
        assert win.labeling_tab.prepare_for_close() is True
        win.close()

    # 4) 重建窗口后连续画框设置自动恢复
    win2 = _make_window(tmp_path)
    try:
        assert win2.settings_store.preferences.workbench_exit_draw_after_box is False
        assert win2.labeling_tab._exit_draw_after_box is False
    finally:
        assert win2.labeling_tab.prepare_for_close() is True
        win2.close()


def test_workbench_canvas_maximization_dockable_sidebar_and_focus_mode(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证画布最大化重设计：全出血边距、双态可折叠右侧检查器、顶栏类别胶囊、专注全画布模式与跨会话记忆。"""
    from yolo_studio.gui.settings_dialog import PAGE_GENERAL, SettingsDialog
    from yolo_studio.gui.shortcut_help_dialog import WORKBENCH_SHORTCUT_GROUPS

    frames_dir = tmp_path / "max_canvas_frames"
    f0 = frames_dir / "f0.png"
    f1 = frames_dir / "f1.png"
    _write_sample_frame(f0, size=(1368, 800))
    _write_sample_frame(f1, size=(1368, 800))
    f0.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "player",
                        "points": [[120.0, 100.0], [260.0, 300.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "monster",
                        "points": [[400.0, 200.0], [560.0, 380.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                ],
                "imagePath": f0.name,
                "imageHeight": 800,
                "imageWidth": 1368,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    win = _make_window(tmp_path)
    win.resize(1380, 860)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab

        # 1) 切入第 2 页自动启用全出血窄边距，切离后恢复表单页 10 px 呼吸边距
        m0 = win._central_layout.contentsMargins()
        assert (m0.left(), m0.top(), m0.right(), m0.bottom()) == (10, 10, 10, 10)

        win.tabs.setCurrentWidget(tab)
        qt_app.processEvents()
        m1 = win._central_layout.contentsMargins()
        assert (m1.left(), m1.top(), m1.right(), m1.bottom()) == (2, 2, 2, 0)
        assert win.tabs.property("workbenchEdge") is True

        # 顶栏按钮标注快捷键、「打开目录」未开目录时高亮强调并在打开目录后切换柔和强调态
        assert tab.focus_mode_btn.text() == "专注(F11)"
        assert tab.toggle_sidebar_btn.text() == "侧栏(F9)"
        assert tab.open_dir_btn.property("hasDir") is False
        assert not tab.open_dir_btn.icon().isNull()

        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # 打开目录后「打开目录」切换已开目录强调态；专注底栏类别按钮与右缘计数竖轨实时同步；进度卡与底栏总进度醒目展示
        assert tab.open_dir_btn.property("hasDir") is True
        assert "player" in tab.focus_class_btn.toolTip()
        assert not tab.focus_class_btn.icon().isNull()
        assert "完成" in tab.progress_percent_label.text()
        assert "50%" in tab.progress_percent_label.text()
        assert ">1<" in tab.progress_summary_label.text() and ">2<" in tab.progress_summary_label.text()
        assert "张" in tab.progress_summary_label.text() and "框" in tab.progress_summary_label.text()
        assert "font-weight:700;'>2<" in tab.current_pos_label.text()
        assert tab.progress_summary_label.geometry().bottom() < tab.jump_index_edit.geometry().top()
        assert tab.footer_progress_label.isVisible() is True
        assert "50%" in tab.footer_progress_label.text()
        assert "已标" in tab.footer_progress_label.text()

        # 点击彩色状态药丸一键筛选「未标注」，再点一次恢复「全部」，与上方下拉框双向联动
        assert tab.status_pill_buttons["labeled"].isVisible() is True
        assert tab.status_pill_buttons["unlabeled"].isVisible() is True
        tab.status_pill_buttons["unlabeled"].click()
        qt_app.processEvents()
        assert tab.status_filter_combo.currentData() == "unlabeled"
        assert tab.status_pill_buttons["unlabeled"].isChecked() is True
        assert tab.file_list.count() == 1
        tab.status_pill_buttons["unlabeled"].click()
        qt_app.processEvents()
        assert tab.status_filter_combo.currentData() == "all"
        assert tab.status_pill_buttons["unlabeled"].isChecked() is False
        assert tab.file_list.count() == 2

        assert "类\n2" == tab.rail_classes_btn.text()
        assert "框\n2" == tab.rail_objects_btn.text()
        assert "图\n1" == tab.rail_files_btn.text()

        # 2) 单页聚焦模式下切换目标框页签，列表独享完整抽屉高度；再点当前页签一键折叠侧栏，画布宽度显著增大
        tab.rail_objects_btn.click()
        qt_app.processEvents()
        assert tab.active_sidebar_tab() == "objects"
        assert tab.shape_list.isVisible() is True
        assert tab.file_list.isVisible() is False
        tabbed_shape_h = tab.shape_list.height()

        w_expanded = tab.canvas.viewport().width()
        zoom_expanded = tab.canvas.zoom_factor()

        # 再次点击已激活的「框」竖轨按钮直接折叠抽屉
        tab.rail_objects_btn.click()
        qt_app.processEvents()
        assert tab.is_sidebar_visible() is False
        assert tab.side_drawer.isVisible() is False
        assert tab.side_rail.isVisible() is True
        w_collapsed = tab.canvas.viewport().width()
        zoom_collapsed = tab.canvas.zoom_factor()
        assert w_collapsed >= w_expanded + 200
        assert zoom_collapsed > zoom_expanded

        # 折叠态点击竖轨「类」立刻展开并切至类别清单；Ctrl+F 切至图片面板并聚焦搜索框
        tab.rail_classes_btn.click()
        qt_app.processEvents()
        assert tab.is_sidebar_visible() is True
        assert tab.active_sidebar_tab() == "classes"
        assert tab.unique_label_list.isVisible() is True

        tab._focus_file_search()
        qt_app.processEvents()
        assert tab.active_sidebar_tab() == "files"
        assert tab.file_search.isVisible() is True
        assert qt_app.focusWidget() is tab.file_search
        tab.canvas.setFocus()
        qt_app.processEvents()

        # 3) 一键切换三段同屏分栏模式：三张卡片同时可见、数据零丢失，且单页聚焦时目标框列表明显更高
        tab.rail_split_mode_btn.click()
        qt_app.processEvents()
        assert tab.sidebar_mode() == "split"
        assert tab.right_splitter.count() == 3
        assert tab.unique_label_list.isVisible() is True
        assert tab.shape_list.isVisible() is True
        assert tab.file_list.isVisible() is True
        assert tab.shape_list.count() == 2
        assert tabbed_shape_h > tab.shape_list.height() + 150

        # 切回单页聚焦模式
        tab.rail_split_mode_btn.click()
        qt_app.processEvents()
        assert tab.sidebar_mode() == "tabbed"

        # 4) 专注全画布模式 (F11)：隐藏主标签栏与顶栏并收起右侧抽屉，画布高度与面积推至上限
        h_normal = tab.canvas.viewport().height()
        tab.toggle_focus_mode()
        qt_app.processEvents()
        assert tab.is_focus_mode() is True
        assert win.tabs.tabBar().isVisible() is False
        assert win._tab_corner.isVisible() is False
        assert tab.toolbar_frame.isVisible() is False
        assert tab.side_drawer.isVisible() is False
        assert tab.focus_footer_bar.isVisible() is True
        assert tab.rail_exit_focus_btn.isVisible() is True
        assert tab.focus_progress_label.text() == "1/2"
        mf = win._central_layout.contentsMargins()
        assert (mf.left(), mf.top(), mf.right(), mf.bottom()) == (0, 0, 0, 0)
        assert tab.canvas.viewport().height() >= h_normal + 50

        # 专注模式下点右缘竖轨仍可临时展开面板，退出专注后完整还原顶栏、标签栏与侧栏展开态
        tab.rail_objects_btn.click()
        qt_app.processEvents()
        assert tab.is_focus_mode() is True
        assert tab.side_drawer.isVisible() is True

        tab.focus_exit_btn.click()
        qt_app.processEvents()
        assert tab.is_focus_mode() is False
        assert win.tabs.tabBar().isVisible() is True
        assert win._tab_corner.isVisible() is True
        assert tab.toolbar_frame.isVisible() is True
        assert tab.side_drawer.isVisible() is True
        assert tab.focus_footer_bar.isVisible() is False

        # 专注模式下切离第 2 页时主窗口自动退出专注并恢复主标签栏与 10 px 边距
        tab.set_focus_mode(True)
        qt_app.processEvents()
        win.tabs.setCurrentIndex(0)
        qt_app.processEvents()
        assert tab.is_focus_mode() is False
        assert win.tabs.tabBar().isVisible() is True
        m_back = win._central_layout.contentsMargins()
        assert (m_back.left(), m_back.top(), m_back.right(), m_back.bottom()) == (10, 10, 10, 10)

        # 5) 持久化侧栏折叠与分栏偏好，且打开全局设置弹窗确认保存时不冲掉工作台布局偏好
        win.tabs.setCurrentWidget(tab)
        tab.set_sidebar_mode("split", persist=True)
        tab.set_sidebar_visible(False, persist=True)
        qt_app.processEvents()

        dlg = SettingsDialog(win.settings_store, tmp_path, initial_page=PAGE_GENERAL, parent=win)
        try:
            dlg.apply_changes()
        finally:
            dlg.close()
        assert win.settings_store.preferences.workbench_sidebar_mode == "split"
        assert win.settings_store.preferences.workbench_sidebar_visible is False

        win.settings_store.save(win.settings, force=True)
        win.settings.sync()

        # 6) 快捷键速查清单包含新增画布空间快捷键
        shortcut_keys = {k for _g, items in WORKBENCH_SHORTCUT_GROUPS for k, _d in items}
        assert any("F9" in k for k in shortcut_keys)
        assert any("F11" in k for k in shortcut_keys)
        assert any("Alt+1" in k for k in shortcut_keys)
        assert any("Ctrl+F" in k for k in shortcut_keys)
    finally:
        win.labeling_tab._dirty = False
        assert win.labeling_tab.prepare_for_close() is True
        win.close()

    # 7) 重建窗口后侧栏折叠与分栏布局偏好自动还原
    win2 = _make_window(tmp_path)
    try:
        assert win2.labeling_tab.sidebar_mode() == "split"
        assert win2.labeling_tab.is_sidebar_visible() is False
    finally:
        assert win2.labeling_tab.prepare_for_close() is True
        win2.close()


def test_shape_list_selected_item_text_high_contrast(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证目标框列表选中项在浅灰底+白色 HighlightedText 调色板下仍保持高对比清晰文字。"""
    from PyQt6.QtGui import QColor, QPalette

    frames_dir = tmp_path / "frames_contrast"
    img_path = frames_dir / "f01.jpg"
    _write_sample_frame(img_path, size=(640, 480))
    img_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "2.5.4",
                "flags": {},
                "shapes": [
                    {
                        "label": "player",
                        "points": [[40.0, 40.0], [160.0, 180.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    {
                        "label": "monster",
                        "points": [[220.0, 120.0], [340.0, 260.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                ],
                "imagePath": img_path.name,
                "imageHeight": 480,
                "imageWidth": 640,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    win = _make_window(tmp_path)
    win.resize(1360, 820)
    win.show()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        tab.open_directory(frames_dir)
        tab.activate_sidebar_tab("objects", expand=True, persist=False)
        qt_app.processEvents()

        # 刻意注入与 Win11 原生样式一致的陷阱调色板：浅灰选中底 + 纯白 HighlightedText
        trap_pal = tab.shape_list.palette()
        for grp in (
            QPalette.ColorGroup.Active,
            QPalette.ColorGroup.Inactive,
            QPalette.ColorGroup.Disabled,
        ):
            trap_pal.setColor(grp, QPalette.ColorRole.Highlight, QColor("#f3f3f3"))
            trap_pal.setColor(grp, QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        tab.shape_list.setPalette(trap_pal)

        def _measure_selected_row_text_contrast(row: int) -> tuple[int, int]:
            """统计选中行文字区域的深色字形像素数与浅蓝底色像素数。"""
            qt_app.processEvents()
            vp = tab.shape_list.viewport()
            img = vp.grab().toImage()
            rect = tab.shape_list.visualItemRect(tab.shape_list.item(row))
            assert rect.isValid() and rect.width() > 60 and rect.height() >= 24

            x0 = rect.left() + tab.shape_list.EYE_GUTTER_WIDTH + 22
            x1 = min(rect.right() - 6, img.width() - 1)
            y0 = max(rect.top() + 3, 0)
            y1 = min(rect.bottom() - 3, img.height() - 1)
            dark_text_px = 0
            light_blue_bg_px = 0
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    c = img.pixelColor(x, y)
                    lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
                    if lum < 140:
                        dark_text_px += 1
                    elif lum > 220 and c.blue() >= c.red() + 8:
                        light_blue_bg_px += 1
            return dark_text_px, light_blue_bg_px

        # 1) 聚焦列表时的激活选中态：深蓝高对比文字 + 浅蓝圆角底色
        tab.shape_list.setCurrentRow(0)
        tab.shape_list.setFocus()
        dark_active, bg_active = _measure_selected_row_text_contrast(0)
        assert dark_active >= 40
        assert bg_active >= 200

        # 2) 焦点切回画布时的非激活选中态：文字仍清晰可读，绝不退化为白字白底
        tab.canvas.setFocus()
        dark_inactive, bg_inactive = _measure_selected_row_text_contrast(0)
        assert dark_inactive >= 40
        assert bg_inactive >= 200

        # 3) 隐藏该目标框后仍保持选中：深灰文字在浅蓝底上同样清晰可读
        tab._on_shape_eye_clicked(0)
        tab.shape_list.setCurrentRow(0)
        dark_hidden, bg_hidden = _measure_selected_row_text_contrast(0)
        assert dark_hidden >= 40
        assert bg_hidden >= 200

        # 4) 小眼睛热区与色块/文本区域无重叠
        item_rect = tab.shape_list.visualItemRect(tab.shape_list.item(0))
        eye_rect = tab.shape_list.eye_rect_for_row(0)
        assert eye_rect.left() == item_rect.left()
        assert eye_rect.width() == tab.shape_list.EYE_GUTTER_WIDTH
        assert eye_rect.right() < item_rect.left() + tab.shape_list.EYE_GUTTER_WIDTH + 2
    finally:
        win.labeling_tab._dirty = False
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_selected_box_outer_only_rim_four_corner_handles_and_direct_edge_resize(
    qt_app: QApplication,
) -> None:
    """验证选中框采用外侧单边白边、仅绘制四角圆点（无边中点方块）且保留直接拖边缩放能力。"""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QColor, QPixmap

    from yolo_studio.core.annotation_io import RectAnnotation
    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    canvas = AnnotationCanvasView()
    canvas.resize(480, 360)
    canvas.show()
    qt_app.processEvents()
    try:
        pix = QPixmap(320, 240)
        pix.fill(QColor("#1e293b"))
        canvas.set_image(pix, 320, 240)
        canvas.set_zoom(1.0)
        canvas.set_show_labels(False)
        canvas.set_box_opacity(fill=0, stroke=100)  # 纯描边 0% 填充便于精确检测框内外像素
        canvas.set_mode(AnnotationCanvasView.MODE_EDIT)

        big_box = RectAnnotation("monster", 80.0, 60.0, 220.0, 180.0)
        tiny_box = RectAnnotation("loot", 250.0, 180.0, 266.0, 196.0)
        canvas.set_boxes([big_box, tiny_box], selected_index=0)
        qt_app.processEvents()

        # 1) 无论大框还是小框，可见控制柄一律仅含 4 个角点（不绘制 4 个边中点方块）
        assert set(canvas._visible_handles_for_box(80.0, 60.0, 220.0, 180.0).keys()) == {
            "nw",
            "ne",
            "se",
            "sw",
        }
        assert set(canvas._visible_handles_for_box(250.0, 180.0, 266.0, 196.0).keys()) == {
            "nw",
            "ne",
            "se",
            "sw",
        }

        # 2) 像素校验：外侧有白色单边描边，框内贴边处无白色内描边，底边中点无白色中点方块
        img = canvas.viewport().grab().toImage()
        mid_bottom = canvas.mapFromScene(QPointF(150.0, 180.0))
        # 底边外侧 +2px 应检测到外侧白色描边（亮度高）
        outer_lum_max = max(
            0.299 * img.pixelColor(mid_bottom.x(), mid_bottom.y() + dy).red()
            + 0.587 * img.pixelColor(mid_bottom.x(), mid_bottom.y() + dy).green()
            + 0.114 * img.pixelColor(mid_bottom.x(), mid_bottom.y() + dy).blue()
            for dy in (1, 2, 3)
        )
        assert outer_lum_max >= 170.0
        # 底边内侧 -3px 应保持深色底图（绝无白色内描边，也无 10px 边中点大方块侵入）
        inner_c = img.pixelColor(mid_bottom.x(), mid_bottom.y() - 3)
        inner_lum = 0.299 * inner_c.red() + 0.587 * inner_c.green() + 0.114 * inner_c.blue()
        assert inner_lum < 90.0
        # 右下角圆点中心应为白色填充圆点
        se_vp = canvas.mapFromScene(QPointF(220.0, 180.0))
        se_c = img.pixelColor(se_vp.x(), se_vp.y())
        assert min(se_c.red(), se_c.green(), se_c.blue()) >= 220

        # 3) 交互校验：四角优先命中，边上任意非角区域可直接命中对应单边，框内中心不误触手柄
        assert canvas._hit_test_handle(QPointF(80.0, 60.0)) == "nw"
        assert canvas._hit_test_handle(QPointF(220.0, 180.0)) == "se"
        assert canvas._hit_test_handle(QPointF(135.0, 60.0)) == "n"
        assert canvas._hit_test_handle(QPointF(150.0, 180.0)) == "s"
        assert canvas._hit_test_handle(QPointF(80.0, 110.0)) == "w"
        assert canvas._hit_test_handle(QPointF(220.0, 120.0)) == "e"
        assert canvas._hit_test_handle(QPointF(150.0, 120.0)) is None

        # 直接拖动右边线应仅调整 x2，保持 x1/y1/y2 不变
        committed: list[tuple[int, float, float, float, float]] = []
        canvas.box_geometry_committed.connect(lambda *a: committed.append(a))
        e_start = canvas.mapFromScene(QPointF(220.0, 120.0))
        e_end = canvas.mapFromScene(QPointF(248.0, 125.0))
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, e_start)
        QTest.mouseMove(canvas.viewport(), e_end)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, e_end)
        qt_app.processEvents()
        assert len(committed) == 1
        assert committed[0][0] == 0
        assert committed[0][1] == pytest.approx(80.0, abs=1.0)
        assert committed[0][2] == pytest.approx(60.0, abs=1.0)
        assert committed[0][3] == pytest.approx(248.0, abs=2.0)
        assert committed[0][4] == pytest.approx(180.0, abs=1.0)

        # 4) 极小框（16×16）保留四角命中，屏蔽单边热区以保护整框拖动空间
        canvas.select_box(1, emit_signal=False)
        assert canvas._hit_test_handle(QPointF(250.0, 180.0)) == "nw"
        assert canvas._hit_test_handle(QPointF(258.0, 188.0)) is None
        assert canvas._hit_test_handle(QPointF(258.0, 180.0)) is None
    finally:
        canvas.close()


def test_workbench_header_path_bar_scoped_health_audit_and_llm_autofix(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证右上角两行路径布局、体检/反查三档范围切换，以及体检与反查的 LLM 自动解决与撤回闭环。"""
    import time

    from yolo_studio.core.label_auditor import PredictedBox
    from yolo_studio.core.mllm_reviewer import BoxDecision, MllmReviewResponse
    from yolo_studio.gui.label_audit_dialog import LabelAuditDialog

    frames_dir = tmp_path / "map_frames"
    f0 = frames_dir / "alpha_000.jpg"
    f1 = frames_dir / "alpha_001.jpg"
    f2 = frames_dir / "beta_002.jpg"
    for p in (f0, f1, f2):
        _write_sample_frame(p, (400, 300))

    def _save_gt(img_p: Path, boxes: list[tuple[str, float, float, float, float]]) -> None:
        img_p.with_suffix(".json").write_text(
            json.dumps(
                {
                    "version": "2.5.4",
                    "flags": {},
                    "shapes": [
                        {
                            "label": lbl,
                            "points": [[x1, y1], [x2, y2]],
                            "group_id": None,
                            "description": "",
                            "shape_type": "rectangle",
                            "flags": {},
                        }
                        for lbl, x1, y1, x2, y2 in boxes
                    ],
                    "imagePath": img_p.name,
                    "imageHeight": 300,
                    "imageWidth": 400,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # f0: 正常 1 框；f1: 1 正常框 + 1 过小误触框；f2: 1 高度重合框对
    _save_gt(f0, [("player", 20.0, 20.0, 120.0, 120.0)])
    _save_gt(
        f1,
        [
            ("player", 30.0, 30.0, 130.0, 130.0),
            ("monster", 200.0, 50.0, 206.0, 56.0),  # 过小框
        ],
    )
    _save_gt(
        f2,
        [
            ("player", 40.0, 40.0, 140.0, 140.0),
            ("player", 42.0, 42.0, 140.0, 140.0),  # 高度重合重复框
        ],
    )

    class _FakeLlmClient:
        def review_image(self, overview_jpeg, crops, system_prompt, user_prompt):
            if "[tiny_box]" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[BoxDecision(box_id=0, action="delete", reason="误触过小框")]
                )
            if "duplicate bounding boxes" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[
                        BoxDecision(box_id=0, action="keep", reason="保留框 0"),
                        BoxDecision(box_id=1, action="delete", reason="删除重复框 1"),
                    ]
                )
            if "[wrong_label]" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[
                        BoxDecision(box_id=0, action="relabel", new_label="monster", reason="改类为 monster")
                    ]
                )
            if "proposed label='loot'" in user_prompt:
                return MllmReviewResponse(
                    box_reviews=[BoxDecision(box_id=0, action="keep", reason="确认漏标掉落物")]
                )
            return MllmReviewResponse(
                box_reviews=[BoxDecision(box_id=0, action="keep", reason="维持原框")]
            )

    def _wait_thread(worker, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while worker is not None and worker.isRunning() and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.015)
        qt_app.processEvents()

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        tab._llm_fix_client_override = _FakeLlmClient()
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        # 1) 验证右上角独立路径栏与紧凑显示文本（目录名 / 文件名）+ 完整路径保留在 full_text/toolTip
        tab.activate_sidebar_tab("files", expand=True, persist=False)
        qt_app.processEvents()
        assert tab.path_bar_frame.isVisible() is True
        assert tab.status_label._display_text == f"map_frames / {f0.name}"
        assert "map_frame" in tab.status_label.text() and f0.name[-6:] in tab.status_label.text()
        assert str(f0.resolve()) in tab.status_label.full_text()
        assert str(frames_dir.resolve()) in tab.status_label.toolTip()

        # 2) 验证健康体检三档范围（目录全部 3 张 / 当前筛选 alpha 2 张 / 仅当前图 f1 1 张）
        tab.file_search.setText("alpha")
        qt_app.processEvents()
        assert [p.name for p in tab._filtered_images] == [f0.name, f1.name]
        tab.open_next_image()
        qt_app.processEvents()
        assert tab.current_image_path() == f1.resolve()

        hdlg = tab.open_dataset_health_dialog(scope="current")
        assert hdlg is not None
        qt_app.processEvents()
        assert hdlg.current_scope() == "current"
        assert hdlg.report().total_images == 1
        assert len(hdlg.report().issues) == 1  # f1 仅含 1 个过小框

        # 切到「当前筛选结果」(2 张：f0 + f1)
        idx_filtered = hdlg.scope_combo.findData("filtered")
        assert idx_filtered >= 0
        hdlg.scope_combo.setCurrentIndex(idx_filtered)
        qt_app.processEvents()
        assert hdlg.report().total_images == 2
        assert len(hdlg.report().issues) == 1

        # 切到「当前目录全部」(3 张：f0 + f1 + f2)
        idx_all = hdlg.scope_combo.findData("all")
        hdlg.scope_combo.setCurrentIndex(idx_all)
        qt_app.processEvents()
        assert hdlg.report().total_images == 3
        assert len(hdlg.report().issues) == 2  # f1 过小框 + f2 重合框

        # 在体检面板一键「LLM 自动修复当前列表」：自动修掉 f1 过小框和 f2 重合框、自动重扫清零、同步当前画布
        assert hdlg.start_llm_fix(list(hdlg._visible_issues), confirm_large_batch=False) is True
        _wait_thread(hdlg.llm_fix_worker)
        assert hdlg.last_llm_fix_result is not None
        assert hdlg.last_llm_fix_result.deleted_boxes == 2
        assert hdlg.last_llm_fix_result.backup_dir is not None
        assert len(hdlg.report().issues) == 0
        assert tab._doc is not None and len(tab._doc.boxes) == 1  # f1 画布已同步剩 1 框
        hdlg.close()

        # 3) 验证模型反查弹窗的三档范围切换（仅扫描选中范围）与弹窗内 LLM 自动解决
        preds_map = {
            f0.name: [
                PredictedBox("monster", 22.0, 22.0, 118.0, 118.0, 0.91),  # 错类
                PredictedBox("loot", 240.0, 140.0, 340.0, 230.0, 0.93),   # 漏标
            ],
            f1.name: [PredictedBox("player", 32.0, 32.0, 128.0, 128.0, 0.95)],
            f2.name: [PredictedBox("monster", 42.0, 42.0, 138.0, 138.0, 0.90)],
        }
        scanned_names: list[str] = []

        def _fake_pred(img_path: Path):
            scanned_names.append(img_path.name)
            return preds_map[img_path.name], ["player", "monster", "loot"]

        # 切回 f0 并保持筛选 alpha (f0, f1)
        tab.open_prev_image()
        qt_app.processEvents()
        assert tab.current_image_path() == f0.resolve()

        adlg = LabelAuditDialog(
            list(tab._all_images),
            tmp_path,
            filtered_images=list(tab._filtered_images),
            current_image=tab.current_image_path(),
            initial_scope="current",
            device="cpu",
            gpu_guard=win.gpu_guard,
            predictor_override=_fake_pred,
            llm_fix_context_provider=lambda: tab._build_autofix_llm_context(include_current_doc=True),
            parent=tab,
        )
        try:
            assert adlg.selected_scope() == "current"
            assert [p.name for p in adlg.selected_images()] == [f0.name]
            adlg._on_start()
            _wait_thread(adlg.worker)
            assert scanned_names == [f0.name]  # 仅扫描了当前图 f0
            assert adlg.audit_result is not None
            assert adlg.audit_result.flagged_images == 1
            assert adlg.llm_fix_btn.isEnabled() is True
            single_audit_res = adlg.audit_result
        finally:
            adlg.close()

        # 4) 将 f0 单图反查结果送入工作台，点击画布顶部横幅「LLM 解决此图」，并验证 Ctrl+Z 一步撤回
        tab.apply_audit_result(single_audit_res)
        qt_app.processEvents()
        assert tab.audit_banner.isVisible() is True
        assert tab.audit_llm_fix_img_btn.isVisible() is True
        assert tab.audit_llm_fix_img_btn.isEnabled() is True
        assert [b.label for b in tab._doc.boxes] == ["player"]

        tab.audit_llm_fix_img_btn.click()
        _wait_thread(tab.audit_llm_worker)
        assert [b.label for b in tab._doc.boxes] == ["monster", "loot"]
        assert tab.audit_banner.isVisible() is False

        # Ctrl+Z 一键撤回恢复原 player 单框
        tab._undo()
        qt_app.processEvents()
        assert [b.label for b in tab._doc.boxes] == ["player"]

        # 5) 验证「当前筛选结果」范围反查（只扫 alpha 的 2 张 f0+f1，不扫 beta f2）+ 汇总条「LLM 解决」批量落盘
        tab.save_current_annotation(force=True)
        tab.clear_audit_result(refresh_list=True)
        tab.file_search.setText("alpha")
        qt_app.processEvents()
        scanned_names.clear()
        adlg_filtered = LabelAuditDialog(
            list(tab._all_images),
            tmp_path,
            filtered_images=list(tab._filtered_images),
            current_image=tab.current_image_path(),
            initial_scope="filtered",
            device="cpu",
            gpu_guard=win.gpu_guard,
            predictor_override=_fake_pred,
            llm_fix_context_provider=lambda: tab._build_autofix_llm_context(include_current_doc=True),
            parent=tab,
        )
        try:
            assert adlg_filtered.selected_scope() == "filtered"
            adlg_filtered._on_start()
            _wait_thread(adlg_filtered.worker)
            assert scanned_names == [f0.name, f1.name]
            assert adlg_filtered.audit_result is not None
            assert adlg_filtered.audit_result.flagged_images == 1
            filtered_audit_res = adlg_filtered.audit_result
        finally:
            adlg_filtered.close()

        tab.apply_audit_result(filtered_audit_res)
        qt_app.processEvents()
        assert tab.audit_llm_fix_all_btn.isVisible() is True
        tab.audit_llm_fix_all_btn.click()
        _wait_thread(tab.audit_llm_worker)
        assert [b.label for b in tab._doc.boxes] == ["monster", "loot"]
        assert tab.audit_llm_fix_all_btn.isVisible() is False

        # 6) 验证反查弹窗内直接点击「LLM 自动解决」：自动备份写盘、清空弹窗内已解决异常并通过信号同步工作台
        tab.clear_audit_result(refresh_list=True)
        tab.file_search.clear()
        qt_app.processEvents()
        adlg_direct = LabelAuditDialog(
            list(tab._all_images),
            tmp_path,
            filtered_images=list(tab._filtered_images),
            current_image=f2,
            initial_scope="current",
            device="cpu",
            gpu_guard=win.gpu_guard,
            predictor_override=_fake_pred,
            llm_fix_context_provider=lambda: tab._build_autofix_llm_context(include_current_doc=True),
            parent=tab,
        )
        applied_events: list[object] = []
        adlg_direct.llm_fix_applied.connect(
            lambda res: (applied_events.append(res), tab._on_external_autofix_applied(res, from_audit=True))
        )
        try:
            adlg_direct._on_start()
            _wait_thread(adlg_direct.worker)
            assert adlg_direct.audit_result is not None
            assert adlg_direct.audit_result.flagged_images == 1
            assert adlg_direct.start_llm_fix(confirm_large_batch=False) is True
            _wait_thread(adlg_direct.llm_fix_worker)
            assert adlg_direct.llm_fix_result is not None
            assert adlg_direct.llm_fix_result.relabeled_boxes == 1
            assert len(applied_events) == 1
            assert adlg_direct.audit_result.flagged_images == 0
            f2_saved = json.loads(f2.with_suffix(".json").read_text(encoding="utf-8"))
            assert [s["label"] for s in f2_saved["shapes"]] == ["monster"]
        finally:
            adlg_direct.close()
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_annotation_canvas_draw_first_point_reliability_and_hud_avoidance(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证画框首点微滑不丢点、快速连点(双击间隔)不吞点、重复按键不清空首点以及顶部 HUD 光标避让。"""
    from PyQt6.QtCore import QEvent, QPoint, QPointF
    from PyQt6.QtGui import QKeyEvent, QMouseEvent

    from yolo_studio.gui.annotation_canvas import AnnotationCanvasView

    frames_dir = tmp_path / "draw_reliability"
    f0 = frames_dir / "frame_000.jpg"
    _write_sample_frame(f0, (800, 600))
    (frames_dir / "classes.txt").write_text("player\nmonster\n", encoding="utf-8")

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()

        canvas = tab.canvas
        drawn: list[tuple[float, float, float, float]] = []
        canvas.box_drawn.connect(lambda *a: drawn.append(a))

        # 按 R 进入画框模式，触发顶部 HUD 提示
        QTest.keyClick(canvas, Qt.Key.Key_R)
        qt_app.processEvents()
        assert canvas.drawing() is True
        assert "画框模式" in canvas._hud_message

        # 1) 顶部 HUD 光标避让：光标在中部时胶囊在顶部；移近顶部胶囊区时自动避让到底部上方
        vw = canvas.viewport().width()
        vh = canvas.viewport().height()
        QTest.mouseMove(canvas.viewport(), QPoint(vw // 2, vh // 2))
        canvas.viewport().grab()
        qt_app.processEvents()
        assert canvas._last_hud_rect is not None
        assert canvas._last_hud_rect.top() == pytest.approx(10.0, abs=1.0)

        QTest.mouseMove(canvas.viewport(), QPoint(vw // 2, 20))
        canvas.viewport().grab()
        qt_app.processEvents()
        assert canvas._last_hud_rect is not None
        assert canvas._last_hud_rect.top() > vh / 2.0

        # 2) 按下第一点瞬间自动清掉普通瞬态提示；手部横向微滑 8px（高度不足 2px）不再丢回 idle，而是锁定第一角点
        p1_vp = canvas.mapFromScene(QPointF(200.0, 200.0))
        slip_vp = QPoint(p1_vp.x() + 8, p1_vp.y())
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p1_vp)
        assert canvas._hud_message == ""
        QTest.mouseMove(canvas.viewport(), slip_vp)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, slip_vp)
        qt_app.processEvents()
        assert canvas._draw_state == "waiting_second"
        assert len(drawn) == 0

        # 3) 已锁定第一点时，长按 R 自动重复或同模式重调 set_mode(MODE_DRAW) 不得清空首点
        repeat_r = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_R,
            Qt.KeyboardModifier.NoModifier,
            "r",
            True,
            1,
        )
        QApplication.sendEvent(canvas, repeat_r)
        canvas.set_mode(AnnotationCanvasView.MODE_DRAW)
        qt_app.processEvents()
        assert canvas._draw_state == "waiting_second"

        # 点击第二点完成成框
        p2_vp = canvas.mapFromScene(QPointF(360.0, 340.0))
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p2_vp)
        qt_app.processEvents()
        assert canvas._draw_state == "idle"
        assert len(drawn) == 1

        # 4) 默认画完一框自动回编辑态，立刻再按 R 进入画框并在 500ms 双击间隔内快速点击（触发 mouseDoubleClickEvent）
        QTest.keyClick(canvas, Qt.Key.Key_R)
        qt_app.processEvents()
        assert canvas.drawing() is True
        fast_vp = canvas.mapFromScene(QPointF(420.0, 180.0))
        dbl_ev = QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            QPointF(fast_vp),
            QPointF(canvas.viewport().mapToGlobal(fast_vp)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        canvas.mouseDoubleClickEvent(dbl_ev)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, fast_vp)
        qt_app.processEvents()
        assert canvas._draw_state == "waiting_second"

        # 取消草稿后验证：长距离水平废拖（>=24px 且高度 0）仍干净取消回 idle，不误锁起点
        canvas.cancel_active_draft()
        assert canvas._draw_state == "idle"
        long_slip_vp = QPoint(p1_vp.x() + 40, p1_vp.y())
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p1_vp)
        QTest.mouseMove(canvas.viewport(), long_slip_vp)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, long_slip_vp)
        qt_app.processEvents()
        assert canvas._draw_state == "idle"

        # 5) SAM 点选模式下快速连点（mouseDoubleClickEvent）同样不丢前景点（屏蔽后台模型推理以免依赖本地权重）
        monkeypatch.setattr(tab, "_schedule_sam_precompute", lambda **_kw: None)
        monkeypatch.setattr(tab, "_on_sam_points_changed", lambda _pts: None)
        canvas.set_mode(AnnotationCanvasView.MODE_SAM_POINT)
        qt_app.processEvents()
        sam_vp = canvas.mapFromScene(QPointF(300.0, 260.0))
        sam_dbl = QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            QPointF(sam_vp),
            QPointF(canvas.viewport().mapToGlobal(sam_vp)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        canvas.mouseDoubleClickEvent(sam_dbl)
        qt_app.processEvents()
        assert len(canvas.sam_points()) == 1
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()


def test_workbench_soft_discard_batch_undo_shortcuts_and_downstream_ignore(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """验证工作台单图/列表多选软剔除至 `_discarded/`、`Ctrl+Del` / `Ctrl+Alt+Z` 快捷键、搜索框防误触与下游自动忽略。"""
    from yolo_studio.core.annotation_io import DISCARDED_SUBDIR_NAME, RectAnnotation, load_image_annotation, save_image_annotation
    from yolo_studio.core.dataset_converter import DatasetBuildConfig, scan_dataset
    from yolo_studio.core.mllm_reviewer import collect_review_images
    from yolo_studio.gui.shortcut_help_dialog import WORKBENCH_SHORTCUT_GROUPS

    frames_dir = tmp_path / "discard_frames"
    f0 = frames_dir / "f0.jpg"
    f1 = frames_dir / "sub" / "f1.jpg"
    f2 = frames_dir / "sub" / "f2.jpg"
    f3 = frames_dir / "f3.jpg"
    for p in (f0, f1, f2, f3):
        _write_sample_frame(p, size=(640, 480))
    doc0 = load_image_annotation(f0)
    doc0.boxes = [RectAnnotation(label="person", x1=40.0, y1=40.0, x2=200.0, y2=240.0)]
    save_image_annotation(doc0)
    doc1 = load_image_annotation(f1)
    doc1.boxes = [RectAnnotation(label="car", x1=80.0, y1=60.0, x2=260.0, y2=220.0)]
    save_image_annotation(doc1)

    win = _make_window(tmp_path)
    win.show()
    QTest.qWaitForWindowExposed(win)
    win.activateWindow()
    qt_app.processEvents()
    try:
        tab = win.labeling_tab
        win.tabs.setCurrentWidget(tab)
        qt_app.processEvents()

        # 顶栏剔除按钮位于「✓ 通过(F)」与「保持视野」之间
        x_verify = tab.verify_next_btn.mapTo(tab, tab.verify_next_btn.rect().topLeft()).x()
        x_discard = tab.discard_img_btn.mapTo(tab, tab.discard_img_btn.rect().topLeft()).x()
        x_keep = tab.keep_view_chk.mapTo(tab, tab.keep_view_chk.rect().topLeft()).x()
        assert x_verify < x_discard < x_keep

        changed_dirs: list[str] = []
        tab.annotations_changed.connect(changed_dirs.append)

        assert tab.open_directory(frames_dir) is True
        qt_app.processEvents()
        assert tab.file_list.count() == 4
        assert tab.discard_bar.isVisible() is False
        assert tab.current_image_path() == f0.resolve()

        # 1) 聚焦搜索框时按 Ctrl+Del 走文本编辑，绝不误剔除当前图
        tab.activate_sidebar_tab("files", expand=True)
        tab.file_search.setText("abc")
        tab.file_search.setCursorPosition(0)
        tab.file_search.setFocus()
        qt_app.processEvents()
        QTest.keyClick(tab.file_search, Qt.Key.Key_Delete, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()
        assert f0.is_file()
        assert tab.discard_bar.isVisible() is False
        tab.file_search.clear()
        tab.canvas.setFocus()
        qt_app.processEvents()

        # 2) 当前图存在未保存脏改动时按 Ctrl+Del 软剔除：不把旧 .json 回写到原目录，成对移入 _discarded/ 并跳到下一张
        assert tab._doc is not None
        tab._doc.boxes.append(RectAnnotation(label="person", x1=300.0, y1=100.0, x2=420.0, y2=260.0))
        tab._dirty = True
        QTest.keyClick(tab.canvas, Qt.Key.Key_Delete, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()

        assert not f0.exists() and not f0.with_suffix(".json").exists()
        disc_f0 = frames_dir / DISCARDED_SUBDIR_NAME / "f0.jpg"
        assert disc_f0.is_file() and disc_f0.with_suffix(".json").is_file()
        assert tab.file_list.count() == 3
        assert tab.current_image_path() is not None and tab.current_image_path() != f0.resolve()
        assert tab.discard_bar.isVisible() is True
        assert "隔离区 1 张" in tab.discard_bar_label.full_text()
        assert tab.undo_discard_btn.text() == "撤销(1)"
        assert changed_dirs and Path(changed_dirs[-1]).resolve() == frames_dir.resolve()

        # 3) 右侧列表多选 2 张（含子目录图片）批量剔除：均移入 _discarded/ 并保留相对子目录，下游自动忽略
        tab.file_list.clearSelection()
        row_f1 = next(i for i, p in enumerate(tab._filtered_images) if p == f1.resolve())
        row_f2 = next(i for i, p in enumerate(tab._filtered_images) if p == f2.resolve())
        tab.file_list.item(row_f1).setSelected(True)
        tab.file_list.item(row_f2).setSelected(True)
        qt_app.processEvents()
        assert "已选中的 2 张" in tab.discard_img_btn.toolTip()

        tab.discard_img_btn.click()
        qt_app.processEvents()
        assert not f1.exists() and not f1.with_suffix(".json").exists()
        assert not f2.exists()
        assert (frames_dir / DISCARDED_SUBDIR_NAME / "sub" / "f1.jpg").is_file()
        assert (frames_dir / DISCARDED_SUBDIR_NAME / "sub" / "f1.json").is_file()
        assert (frames_dir / DISCARDED_SUBDIR_NAME / "sub" / "f2.jpg").is_file()
        assert tab.file_list.count() == 1
        assert tab.current_image_path() == f3.resolve()
        assert "隔离区 3 张" in tab.discard_bar_label.full_text()
        assert tab.undo_discard_btn.text() == "撤销(2)"

        # 下游数据准备与智能标注自动忽略 _discarded/ 中全部 3 张图
        assert [p.resolve() for p in collect_review_images(frames_dir, recursive=True)] == [f3.resolve()]
        ds_summary = scan_dataset(DatasetBuildConfig(images_dir=frames_dir, recursive=True))
        assert ds_summary.total_images == 1
        assert ds_summary.discarded_images == 3
        assert ds_summary.warnings == []

        # 4) 剔除最后 1 张后画布干净清空，且按 Ctrl+Alt+Z 仍可逐批撤销直至空隔离目录自动移除
        tab.discard_img_btn.click()
        qt_app.processEvents()
        assert tab.file_list.count() == 0
        assert tab._doc is None
        assert tab.discard_bar.isVisible() is True
        assert "隔离区 4 张" in tab.discard_bar_label.full_text()

        # 第一次 Ctrl+Alt+Z：恢复 f3
        QTest.keyClick(
            tab.canvas,
            Qt.Key.Key_Z,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,
        )
        qt_app.processEvents()
        assert f3.is_file() and tab.file_list.count() == 1 and tab.current_image_path() == f3.resolve()

        # 第二次点击撤销按钮：批量恢复 sub/f1 与 sub/f2（含 f1.json）
        tab.undo_discard_btn.click()
        qt_app.processEvents()
        assert f1.is_file() and f1.with_suffix(".json").is_file() and f2.is_file()
        assert tab.file_list.count() == 3
        assert tab.current_image_path() == f1.resolve()

        # 第三次 Ctrl+Alt+Z：恢复 f0 与 f0.json，隔离目录变空自动清除，状态条自动隐藏
        QTest.keyClick(
            tab.canvas,
            Qt.Key.Key_Z,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,
        )
        qt_app.processEvents()
        assert f0.is_file() and f0.with_suffix(".json").is_file()
        assert tab.file_list.count() == 4
        assert tab.current_image_path() == f0.resolve()
        assert not (frames_dir / DISCARDED_SUBDIR_NAME).exists()
        assert tab.discard_bar.isVisible() is False

        # 5) 剔除一张后直接打开 _discarded/ 目录查看：可正常浏览，但「剔除」按钮置灰防止套娃
        tab.discard_images([f3])
        qt_app.processEvents()
        discard_dir = frames_dir / DISCARDED_SUBDIR_NAME
        assert tab.open_directory(discard_dir) is True
        qt_app.processEvents()
        assert tab.file_list.count() == 1
        assert tab.discard_img_btn.isEnabled() is False
        assert "不可嵌套剔除" in tab.discard_img_btn.toolTip()

        # 6) 快捷键速查表包含 Ctrl+Del 与 Ctrl+Alt+Z
        shortcut_keys = {k for _g, items in WORKBENCH_SHORTCUT_GROUPS for k, _d in items}
        assert "Ctrl+Del" in shortcut_keys
        assert "Ctrl+Alt+Z" in shortcut_keys
    finally:
        assert win.labeling_tab.prepare_for_close() is True
        win.close()
