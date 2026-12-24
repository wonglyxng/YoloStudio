"""Colab 云端训练 Notebook 结构、核心函数与配套文档一致性单元测试。

职责：
    验证 `notebooks/colab_yolo26_train.ipynb` 的 nbformat 结构与全代码单元格 Python 语法，
    抽取并离线执行 Notebook 中的核心纯函数，确保：
    1. 内置 `TRAIN_HYP_PRESETS` 与 `yolo_studio.core.trainer.TRAIN_HYP_PRESETS` 逐字段保持同步；
    2. `prepare_local_dataset` 能正确解压带嵌套目录的压缩包、拦截路径穿越、清理旧 `*.cache`、
       将 Windows `data.yaml` 路径重写为本地绝对路径并准确统计各划分图片/标签数；
    3. `build_colab_train_plan` 兼容预设、YoloStudio「复制 JSON」日志片段、历史 `args.yaml` 导入、
       硬件参数保护开关以及跨平台断点续训（自动重映射 `data` 与 `save_dir`）；
    4. `summarize_results_csv` 能正确解析带空白表头的 Ultralytics `results.csv`；
    5. `docs/005_Google_Colab云端训练使用说明.md` 编号、标题与仓库索引保持一致。

运行环境与协作边界：
    通过 `pytest` 运行；仅加载 Notebook 单元格中的函数与常量定义，不触发 `pip install`、
    Google Drive 挂载、GPU 训练或外部网络请求。
"""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from yolo_studio.core.trainer import TRAIN_HYP_PRESETS as CORE_TRAIN_HYP_PRESETS

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_yolo26_train.ipynb"
DOC_005_PATH = REPO_ROOT / "docs" / "005_Google_Colab云端训练使用说明.md"
INDEX_PATH = REPO_ROOT / "项目文档索引.md"
README_PATH = REPO_ROOT / "README.md"


def _load_notebook() -> dict[str, Any]:
    """读取并返回解析后的 Colab Notebook JSON 对象。"""
    assert NOTEBOOK_PATH.is_file(), f"缺少 Notebook 文件: {NOTEBOOK_PATH}"
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _get_cell_source(nb: dict[str, Any], cell_id: str) -> str:
    """按单元格 `id` 读取对应单元格完整源码字符串。"""
    for cell in nb["cells"]:
        if cell.get("id") == cell_id:
            return "".join(cell.get("source", []))
    raise KeyError(f"Notebook 中未找到单元格 id={cell_id!r}")


def _is_pure_constant_expr(node: ast.expr) -> bool:
    """判断 AST 表达式是否为纯字面量常量（含由常量构成的容器与 `frozenset(...)`）。"""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_pure_constant_expr(node.operand)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_pure_constant_expr(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is None or _is_pure_constant_expr(k)) and _is_pure_constant_expr(v)
            for k, v in zip(node.keys, node.values)
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "frozenset":
        return all(_is_pure_constant_expr(arg) for arg in node.args) and not node.keywords
    return False


def _exec_defs_and_constants(source: str, *, extra_globals: dict[str, Any] | None = None) -> dict[str, Any]:
    """仅执行代码单元格中的导入、顶层纯常量赋值与函数定义，跳过末尾交互执行语句。

    用于在不连接 Colab 运行时与 Google Drive 的环境下对 Notebook 纯逻辑做隔离单测。
    """
    tree = ast.parse(source)
    selected_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef)):
            # 跳过仅用于交互可视化或训练执行的第三方依赖导入
            if isinstance(node, ast.ImportFrom) and node.module in {"IPython.display", "ultralytics"}:
                continue
            if isinstance(node, ast.Import) and any(alias.name in {"torch", "ultralytics"} for alias in node.names):
                continue
            selected_nodes.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            if value is not None and _is_pure_constant_expr(value):
                selected_nodes.append(node)

    mod = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    namespace: dict[str, Any] = {}
    if extra_globals:
        namespace.update(extra_globals)
    exec(compile(mod, filename="<colab_cell>", mode="exec"), namespace)
    return namespace


def test_notebook_structure_metadata_and_python_syntax() -> None:
    """验证 Notebook 格式版本、GPU 元数据、唯一单元格 ID、空输出状态与全部代码语法。"""
    nb = _load_notebook()
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    assert nb["metadata"].get("accelerator") == "GPU"
    assert nb["metadata"].get("colab", {}).get("gpuType") == "L4"

    cells = nb["cells"]
    assert len(cells) == 9
    ids = [c["id"] for c in cells]
    assert len(ids) == len(set(ids))

    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 8
    for cell in code_cells:
        assert cell.get("outputs") == []
        assert cell.get("execution_count") is None
        source = "".join(cell["source"])
        assert source.strip()
        # 所有代码单元格均必须能通过标准 Python AST 解析
        ast.parse(source, filename=f"{cell['id']}.py")


def test_notebook_presets_stay_in_sync_with_core_trainer() -> None:
    """验证 Colab Notebook 内置的 3 套超参数预设与 `core.trainer.TRAIN_HYP_PRESETS` 完全一致。"""
    nb = _load_notebook()
    ns = _exec_defs_and_constants(_get_cell_source(nb, "yolo26-colab-step4-config"))
    assert ns["TRAIN_HYP_PRESETS"] == CORE_TRAIN_HYP_PRESETS


def test_prepare_local_dataset_extracts_cleans_cache_and_rewrites_yaml(tmp_path: Path) -> None:
    """验证数据集解压到本地、嵌套根目录识别、清理旧 `.cache`、重写 Linux 路径、复用与越界拦截。"""
    nb = _load_notebook()
    ns = _exec_defs_and_constants(_get_cell_source(nb, "yolo26-colab-step3-dataset"))
    prepare_local_dataset = ns["prepare_local_dataset"]

    # 1) 构造模拟 Windows 打包的数据集压缩包（带外层目录、反斜杠路径与旧 .cache）
    zip_path = tmp_path / "custom_yolo26.zip"
    orig_yaml = (
        "path: C:\\work\\pyspace\\YoloStudio\\datasets\\custom_yolo26\n"
        "train: images\\train\n"
        "val: images\\val\n"
        "nc: 3\n"
        "names:\n"
        "  0: player\n"
        "  1: monster\n"
        "  2: loot\n"
    )
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("custom_yolo26/data.yaml", orig_yaml)
        zf.writestr("custom_yolo26/images/train/a.jpg", b"fake-jpg-1")
        zf.writestr("custom_yolo26/images/train/b.png", b"fake-png-2")
        zf.writestr("custom_yolo26/images/val/c.jpg", b"fake-jpg-3")
        zf.writestr("custom_yolo26/labels/train/a.txt", "0 0.5 0.5 0.2 0.2\n")
        zf.writestr("custom_yolo26/labels/train/b.txt", "1 0.4 0.4 0.1 0.1\n")
        zf.writestr("custom_yolo26/labels/val/c.txt", "2 0.3 0.3 0.1 0.1\n")
        zf.writestr("custom_yolo26/labels/train.cache", b"windows-cache")

    local_base = tmp_path / "local_ssd"
    data_yaml, summary = prepare_local_dataset(zip_path, local_base)

    assert data_yaml.is_file()
    assert summary["reused_local"] is False
    assert summary["removed_caches"] == 1
    assert summary["nc"] == 3
    assert summary["names"] == {0: "player", 1: "monster", 2: "loot"}
    assert summary["splits"]["train"]["images"] == 2
    assert summary["splits"]["train"]["labels"] == 2
    assert summary["splits"]["val"]["images"] == 1
    assert summary["splits"]["val"]["labels"] == 1

    rewritten = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert rewritten["path"] == str(data_yaml.parent.resolve())
    assert rewritten["train"] == "images/train"
    assert rewritten["val"] == "images/val"
    assert (data_yaml.parent / "data.original.yaml").is_file()
    assert not list(data_yaml.parent.rglob("*.cache"))

    # 2) 二次运行默认复用本地目录，不重复解压
    _, summary_again = prepare_local_dataset(zip_path, local_base, force_refresh=False)
    assert summary_again["reused_local"] is True

    # 3) 含路径穿越条目的压缩包必须被安全拦截
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError, match="越界路径"):
        prepare_local_dataset(evil_zip, tmp_path / "evil_out")


def test_build_colab_train_plan_supports_json_yaml_and_cross_platform_resume(tmp_path: Path) -> None:
    """验证预设模式、YoloStudio JSON 导入、args.yaml 导入及跨平台断点续训路径映射。"""
    nb = _load_notebook()
    ns = _exec_defs_and_constants(_get_cell_source(nb, "yolo26-colab-step4-config"))
    build_plan = ns["build_colab_train_plan"]

    local_yaml = tmp_path / "datasets" / "custom_yolo26" / "data.yaml"
    local_yaml.parent.mkdir(parents=True)
    local_yaml.write_text("names: [player, monster, loot]\n", encoding="utf-8")
    drive_runs = tmp_path / "drive" / "runs" / "detect"
    drive_runs.mkdir(parents=True)

    # 1) 确认单元格源码使用原始字符串 r""" 防止 Windows 路径反斜杠被 Python 提前转义
    cell4_source = _get_cell_source(nb, "yolo26-colab-step4-config")
    assert 'PASTED_YOLOSTUDIO_JSON = r"""' in cell4_source

    # 粘贴 YoloStudio 第 5 页「复制 JSON」并开启 KEEP_COLAB_HW_OVERRIDES=True
    pasted = r"""
    === 训练超参数配置 (提交至 Ultralytics) ===
    "arguments": {
      "data": "C:\\work\\pyspace\\YoloStudio\\datasets\\custom_yolo26\\data.yaml",
      "project": "C:\\work\\pyspace\\YoloStudio\\runs\\detect",
      "name": "local_exp",
      "epochs": 180,
      "imgsz": 960,
      "batch": 4,
      "workers": 0,
      "cache": false,
      "optimizer": "AdamW",
      "lr0": 0.0008,
      "mosaic": 0.35,
      "close_mosaic": 25,
      "box": 7.5,
    },
    [提示] 示例提示
    """
    # 同时验证即便误删 r 前缀导致单反斜杠（如 C:\work\pyspace），容错解析也能成功提取超参
    parsed_fallback = ns["parse_train_arguments_text"](
        '"arguments": {"data": "C:\\work\\pyspace\\data.yaml", "epochs": 120, "lr0": 0.001}'
    )
    assert parsed_fallback["epochs"] == 120
    assert parsed_fallback["lr0"] == pytest.approx(0.001)
    plan_json = build_plan(
        local_data_yaml=local_yaml,
        drive_runs_dir=drive_runs,
        model="yolo26s.pt",
        run_name="colab_exp1",
        exist_ok=False,
        preset="default",
        import_mode="pasted_json",
        pasted_json=pasted,
        args_yaml_path="",
        keep_colab_hw_overrides=True,
        epochs=160,
        imgsz=640,
        batch=24,
        nbs=0,
        patience=50,
        workers=8,
        cache="ram",
        amp=True,
        save_period=15,
        resume=False,
        resume_checkpoint="",
        extra_args_text="weight_decay=0.0004",
        cuda_available=True,
    )
    kw = plan_json["train_kwargs"]
    assert kw["data"] == str(local_yaml)
    assert kw["project"] == str(drive_runs)
    assert kw["name"] == "colab_exp1"
    assert kw["epochs"] == 180
    assert kw["imgsz"] == 960
    assert kw["optimizer"] == "AdamW"
    assert kw["lr0"] == 0.0008
    assert kw["mosaic"] == 0.35
    assert kw["close_mosaic"] == 25
    assert kw["box"] == 7.5
    assert kw["weight_decay"] == 0.0004
    # KEEP_COLAB_HW_OVERRIDES=True 保留云端硬件参数，不被本地 batch=4 / workers=0 拖慢
    assert kw["batch"] == 24
    assert kw["workers"] == 8
    assert kw["cache"] == "ram"
    assert kw["save_period"] == 15

    # 2) 读取历史 args.yaml：自动忽略非训练导出/推理字段与 Windows save_dir
    args_yaml = tmp_path / "args.yaml"
    args_yaml.write_text(
        yaml.safe_dump(
            {
                "task": "detect",
                "mode": "train",
                "data": r"C:\work\data.yaml",
                "save_dir": r"C:\work\runs\detect\yolo26_train-4",
                "format": "torchscript",
                "source": None,
                "epochs": 140,
                "imgsz": 960,
                "batch": 8,
                "optimizer": "AdamW",
                "lr0": 0.001,
                "cos_lr": True,
                "mosaic": 0.25,
            }
        ),
        encoding="utf-8",
    )
    plan_yaml = build_plan(
        local_data_yaml=local_yaml,
        drive_runs_dir=drive_runs,
        model="yolo26m.pt",
        run_name="colab_from_yaml",
        exist_ok=False,
        preset="default",
        import_mode="args_yaml_file",
        pasted_json="",
        args_yaml_path=str(args_yaml),
        keep_colab_hw_overrides=False,
        epochs=100,
        imgsz=640,
        batch=16,
        nbs=0,
        patience=50,
        workers=8,
        cache="false",
        amp=True,
        save_period=20,
        resume=False,
        resume_checkpoint="",
        extra_args_text="",
        cuda_available=True,
    )
    kw_yaml = plan_yaml["train_kwargs"]
    assert kw_yaml["epochs"] == 140
    assert kw_yaml["batch"] == 8  # 关闭 KEEP_COLAB_HW_OVERRIDES 时沿用导入的 batch
    assert kw_yaml["cos_lr"] is True
    assert kw_yaml["mosaic"] == 0.25
    assert "format" not in kw_yaml
    assert "save_dir" not in kw_yaml
    assert "source" not in kw_yaml

    # 3) 断点续训：Drive 实验目录内的断点续写原目录；外部迁入的断点写入 Drive 新实验目录
    in_drive_ckpt = drive_runs / "colab_exp1" / "weights" / "last.pt"
    in_drive_ckpt.parent.mkdir(parents=True)
    in_drive_ckpt.write_bytes(b"ckpt")
    resume_same = build_plan(
        local_data_yaml=local_yaml,
        drive_runs_dir=drive_runs,
        model="yolo26s.pt",
        run_name="colab_exp1",
        exist_ok=False,
        preset="default",
        import_mode="none",
        pasted_json="",
        args_yaml_path="",
        keep_colab_hw_overrides=True,
        epochs=160,
        imgsz=960,
        batch=16,
        nbs=0,
        patience=50,
        workers=8,
        cache="false",
        amp=True,
        save_period=10,
        resume=True,
        resume_checkpoint="",
        extra_args_text="mosaic=0.0, time=2.5",
        cuda_available=True,
    )
    assert resume_same["resume"] is True
    assert resume_same["train_kwargs"]["resume"] == str(in_drive_ckpt)
    assert resume_same["train_kwargs"]["data"] == str(local_yaml)
    assert resume_same["train_kwargs"]["save_dir"] == str((drive_runs / "colab_exp1").resolve())
    assert resume_same["train_kwargs"]["time"] == 2.5
    assert "mosaic" not in resume_same["train_kwargs"]  # 非续训白名单字段被安全过滤

    migrated_ckpt = tmp_path / "drive" / "weights" / "win_last.pt"
    migrated_ckpt.parent.mkdir(parents=True)
    migrated_ckpt.write_bytes(b"win-ckpt")
    resume_migrated = build_plan(
        local_data_yaml=local_yaml,
        drive_runs_dir=drive_runs,
        model="yolo26s.pt",
        run_name="resumed_from_win",
        exist_ok=False,
        preset="default",
        import_mode="none",
        pasted_json="",
        args_yaml_path="",
        keep_colab_hw_overrides=True,
        epochs=160,
        imgsz=960,
        batch=16,
        nbs=0,
        patience=50,
        workers=8,
        cache="false",
        amp=True,
        save_period=10,
        resume=True,
        resume_checkpoint=str(migrated_ckpt),
        extra_args_text="",
        cuda_available=True,
    )
    assert resume_migrated["train_kwargs"]["save_dir"] == str(drive_runs / "resumed_from_win")

    # 缺失断点时报错，绝不静默重训
    with pytest.raises(FileNotFoundError, match="未找到断点权重文件"):
        build_plan(
            local_data_yaml=local_yaml,
            drive_runs_dir=drive_runs,
            model="yolo26s.pt",
            run_name="missing_exp",
            exist_ok=False,
            preset="default",
            import_mode="none",
            pasted_json="",
            args_yaml_path="",
            keep_colab_hw_overrides=True,
            epochs=160,
            imgsz=960,
            batch=16,
            nbs=0,
            patience=50,
            workers=8,
            cache="false",
            amp=True,
            save_period=10,
            resume=True,
            resume_checkpoint="",
            extra_args_text="",
            cuda_available=True,
        )


def test_summarize_results_csv_and_doc_index_consistency(tmp_path: Path) -> None:
    """验证 `results.csv` 汇总逻辑以及 005 文档标题与索引登记一致性。"""
    nb = _load_notebook()
    ns = _exec_defs_and_constants(_get_cell_source(nb, "yolo26-colab-step6-eval"))
    summarize_results_csv = ns["summarize_results_csv"]

    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "  epoch , time , metrics/precision(B) , metrics/recall(B) , metrics/mAP50(B) , metrics/mAP50-95(B) \n"
        " 1 , 32.5 , 0.85 , 0.78 , 0.86 , 0.61 \n"
        " 2 , 64.0 , 0.94 , 0.90 , 0.96 , 0.79 \n"
        " 3 , 95.5 , 0.93 , 0.89 , 0.95 , 0.77 \n",
        encoding="utf-8",
    )
    summary = summarize_results_csv(csv_path)
    assert summary["completed_epochs"] == 3
    assert summary["total_time_sec"] == pytest.approx(95.5)
    assert summary["best_epoch"] == 2
    assert summary["precision"] == pytest.approx(0.94)
    assert summary["recall"] == pytest.approx(0.90)
    assert summary["map50"] == pytest.approx(0.96)
    assert summary["map50_95"] == pytest.approx(0.79)

    # 校验 005 文档编号标题及索引、README 引用
    assert DOC_005_PATH.is_file()
    first_line = DOC_005_PATH.read_text(encoding="utf-8").splitlines()[0].strip()
    assert first_line.startswith("# 005 ")
    assert "005_Google_Colab云端训练使用说明.md" in INDEX_PATH.read_text(encoding="utf-8")
    assert "005_Google_Colab云端训练使用说明.md" in README_PATH.read_text(encoding="utf-8")


def test_converter_colab_zip_roundtrips_with_notebook_prepare_step(tmp_path: Path) -> None:
    """端到端联调：`build_yolo_dataset(pack_colab_zip=True)` 产出的归档可被 Notebook 第 3 步无损消费。"""
    from PIL import Image

    from yolo_studio.core.dataset_converter import DatasetBuildConfig, build_yolo_dataset

    raw_dir = tmp_path / "raw_e2e"
    raw_dir.mkdir(parents=True)
    for idx in range(5):
        img = raw_dir / f"frame_{idx:02d}.jpg"
        Image.new("RGB", (160, 120), color=(30, 80, 160)).save(img)
        payload = {
            "shapes": [
                {
                    "label": "player" if idx % 2 == 0 else "monster",
                    "points": [[10, 10], [80, 70]],
                    "shape_type": "rectangle",
                }
            ],
            "imagePath": img.name,
            "imageWidth": 160,
            "imageHeight": 120,
        }
        img.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")

    ds_out = tmp_path / "datasets" / "custom_yolo26"
    build_res = build_yolo_dataset(
        DatasetBuildConfig(
            images_dir=raw_dir,
            output_dir=ds_out,
            train_ratio=0.8,
            val_ratio=0.2,
            pack_colab_zip=True,
        )
    )
    assert build_res.colab_zip_path is not None and build_res.colab_zip_path.is_file()

    nb = _load_notebook()
    ns = _exec_defs_and_constants(_get_cell_source(nb, "yolo26-colab-step3-dataset"))
    prepare_local_dataset = ns["prepare_local_dataset"]

    local_yaml, summary = prepare_local_dataset(build_res.colab_zip_path, tmp_path / "colab_ssd")
    assert local_yaml.is_file()
    assert summary["removed_caches"] == 0
    assert summary["nc"] == len(build_res.classes)
    assert summary["splits"]["train"]["images"] == build_res.train_count
    assert summary["splits"]["val"]["images"] == build_res.val_count
    rewritten = yaml.safe_load(local_yaml.read_text(encoding="utf-8"))
    assert rewritten["path"] == str(local_yaml.parent.resolve())


def test_incremental_sync_roundtrip_and_best_pt_preset_in_notebook(tmp_path: Path) -> None:
    """端到端联调：增量同步目录（含 JPG 瘦身与二轮增量）在 Notebook 第 3 步跳过老包并校验缺图，同时验证新预设提醒。"""
    from PIL import Image

    from yolo_studio.core.dataset_converter import (
        ColabPackageMode,
        DatasetBuildConfig,
        build_yolo_dataset,
    )

    raw_dir = tmp_path / "raw_inc_e2e"
    raw_dir.mkdir(parents=True)
    for idx in range(4):
        img = raw_dir / f"base_{idx:02d}.png"
        Image.new("RGB", (160, 120), color=(30 + idx * 50, 80, 160)).save(img)
        payload = {
            "shapes": [{"label": "player", "points": [[10, 10], [80, 70]], "shape_type": "rectangle"}],
            "imagePath": img.name,
            "imageWidth": 160,
            "imageHeight": 120,
        }
        img.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")

    ds_out = tmp_path / "datasets" / "custom_yolo26"
    r1 = build_yolo_dataset(
        DatasetBuildConfig(
            images_dir=raw_dir,
            output_dir=ds_out,
            train_ratio=0.75,
            val_ratio=0.25,
            colab_package_mode=ColabPackageMode.INCREMENTAL,
            colab_jpeg_quality=95,
        )
    )
    assert r1.colab_sync_summary is not None
    sync_dir = r1.colab_sync_summary.sync_dir

    nb = _load_notebook()
    ns3 = _exec_defs_and_constants(_get_cell_source(nb, "yolo26-colab-step3-dataset"))
    prepare_local_dataset = ns3["prepare_local_dataset"]

    colab_ssd = tmp_path / "colab_ssd"
    yaml1, sum1 = prepare_local_dataset(sync_dir, colab_ssd)
    assert sum1["mode"] == "incremental"
    assert sum1["incremental"]["newly_extracted_packs"] == ["pack_0001.zip"]
    assert sum1["incremental"]["skipped_packs"] == []
    assert sum1["splits"]["train"]["images"] == r1.train_count
    assert sum1["splits"]["val"]["images"] == r1.val_count
    assert sum1["splits"]["train"]["labels"] == r1.train_count
    assert yaml.safe_load(yaml1.read_text(encoding="utf-8"))["path"] == str(yaml1.parent.resolve())

    # 新增 2 张图重新生成增量包 -> Notebook 应跳过已解压的 pack_0001.zip，仅解压 pack_0002.zip
    for idx in range(2):
        img = raw_dir / f"extra_{idx:02d}.png"
        Image.new("RGB", (160, 120), color=(220, 40 + idx * 90, 20)).save(img)
        payload = {
            "shapes": [{"label": "monster", "points": [[15, 15], [90, 80]], "shape_type": "rectangle"}],
            "imagePath": img.name,
            "imageWidth": 160,
            "imageHeight": 120,
        }
        img.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")

    r2 = build_yolo_dataset(
        DatasetBuildConfig(
            images_dir=raw_dir,
            output_dir=ds_out,
            train_ratio=0.75,
            val_ratio=0.25,
            colab_package_mode=ColabPackageMode.INCREMENTAL,
            colab_jpeg_quality=95,
        )
    )
    assert r2.colab_sync_summary is not None
    assert r2.colab_sync_summary.new_images_count == 2

    _, sum2 = prepare_local_dataset(sync_dir, colab_ssd, force_refresh=False)
    assert sum2["incremental"]["skipped_packs"] == ["pack_0001.zip"]
    assert sum2["incremental"]["newly_extracted_packs"] == ["pack_0002.zip"]
    assert sum2["splits"]["train"]["images"] + sum2["splits"]["val"]["images"] == 6

    # 模拟 Drive 漏传 pack_0002.zip：在全新本地目录解压时应准确报错提示缺失图片
    (sync_dir / "image_packs" / "pack_0002.zip").unlink()
    with pytest.raises(FileNotFoundError, match="缺失"):
        prepare_local_dataset(sync_dir, tmp_path / "fresh_ssd")

    # 校验第 4 步使用 best_pt_incremental 预设时的低 LR0 与热启动提醒
    ns4 = _exec_defs_and_constants(_get_cell_source(nb, "yolo26-colab-step4-config"))
    plan = ns4["build_colab_train_plan"](
        local_data_yaml=yaml1,
        drive_runs_dir=tmp_path / "drive_runs",
        model="yolo26s.pt",
        run_name="inc_finetune",
        exist_ok=False,
        preset="best_pt_incremental",
        import_mode="none",
        pasted_json="",
        args_yaml_path="",
        keep_colab_hw_overrides=True,
        epochs=50,
        imgsz=960,
        batch=16,
        nbs=0,
        patience=20,
        workers=8,
        cache="false",
        amp=True,
        save_period=10,
        resume=False,
        resume_checkpoint="",
        extra_args_text="",
        cuda_available=True,
    )
    assert plan["train_kwargs"]["optimizer"] == "AdamW"
    assert plan["train_kwargs"]["lr0"] == pytest.approx(0.0003)
    assert plan["train_kwargs"]["warmup_epochs"] == pytest.approx(2.0)
    assert plan["train_kwargs"]["cos_lr"] is True
    assert any("best_pt_incremental" in w for w in plan["warnings"])
