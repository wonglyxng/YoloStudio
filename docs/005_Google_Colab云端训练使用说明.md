# 005 Google Colab 云端训练使用说明

本文档介绍如何使用配套 Notebook [colab_yolo26_train.ipynb](../notebooks/colab_yolo26_train.ipynb)，将 **YoloStudio** 本地制作好的 **YOLO26** 数据集迁移至 **Google Colab** 云端 GPU（推荐 **L4 / A100 / H100**）高速训练，并将产出权重无缝回流本地进行验收、部署导出与下一轮自动智能标注。

---

## 1. 适用场景与本地—云端协作闭环

当本地电脑显存较小（如 6GB 独显）、训练高分辨率（`imgsz=960/1280`）或升级更大模型（`yolo26s` / `yolo26m` / `yolo26l` / `yolo26x`）耗时过长时，推荐采用**“本地标注与导出 + Colab 云端训练”**的混合工作流：

```mermaid
flowchart LR
    A["本地 YoloStudio<br/>1~4 步生成数据集"] --> B["本地打包 Zip64 归档<br/>(排除 *.cache)"]
    B --> C["上传至 Google Drive<br/>MyDrive/YoloStudio/datasets/"]
    C --> D["Colab Notebook<br/>解压至本地 SSD 并训练"]
    D --> E["产物实时落盘 Drive<br/>runs/detect/.../best.pt"]
    E --> F["下载 best.pt 回本地<br/>YoloStudio 验证 / 导出 / 迭代标注"]
```

- **无需在 Colab 部署整套桌面仓库**：本 Notebook 独立运行，云端仅安装 `ultralytics>=8.4.0` 与 `PyYAML`，无需安装 `PyQt6` 或其他本地 GUI 依赖。
- **训练引擎完全一致**：本项目的 [trainer.py](../src/yolo_studio/core/trainer.py) 底层直接调用标准 `ultralytics.YOLO(model).train(**kwargs)`，Notebook 内置了与之完全一致的 3 套超参数预设（`default` / `game_ui` / `small_sample_finetune`）与 JSON 参数解析器。
- **部署导出建议回流本地**：本项目导出 ONNX 时会写入单文件自描述预处理元数据契约（`yolostudio.deploy.v1`，详见 [004_ONNX部署元数据契约说明.md](004_ONNX部署元数据契约说明.md)），因此云端训练完成后推荐将 `best.pt` 下载回本地，由 YoloStudio「6. 验证、推理与导出」或 `cli.py export` 执行最终部署导出。

---

## 2. 准备工作

### 2.1 在本地生成并打包 YOLO26 数据集（支持增量同步与高质量 JPG 瘦身）

本项目已在**桌面界面**与**命令行控制台**内置 Google Colab 同步打包能力，提供两种模式与可选图片瘦身：

- **增量同步包（强烈推荐）**：按图片内容 SHA-256 哈希去重并维护本地账本 `sync_manifest.json`。老图打包一次写入 `image_packs/pack_0001.zip` 后**永不重传**；以后每次只新增几张图时仅生成几 MB 的 `image_packs/pack_0002.zip`，改标注或重新划分比例时甚至只需覆盖上传约 **1 MB** 的 `labels_and_splits.zip`。
- **完整单压缩包（`.zip`）**：每次生成一个独立的 `<目录名>.zip`（Zip64 `ZIP_STORED` 仅归档、自动跳过 `*.cache`），适合一次性导出。
- **可选 PNG 转高质量 JPG 瘦身（95%）**：仅在写入 Colab 压缩包时将 `.png`/`.bmp`/`.tif`/`.tiff` 转为 4:4:4 无色度下采样的 95% 高质量 RGB JPEG（通常可将 ~3.7 GB 的无损 PNG 缩减至 ~400 MB），**绝不修改本地原图与本地数据集目录**。

具体操作方式：

- **方式 1：桌面 GUI 一键同步打包（推荐）**
  1. 在 YoloStudio **「4. 数据集准备」** 的「2. 划分与输出 → 附加选项」中勾选 **「同时打包 Google Colab 训练数据」**；
  2. 模式默认即为 **「增量同步包 (仅传新图+标注，推荐)」**（也可按需切回「完整单压缩包 (.zip)」）；
  3. 如果原始图片为无损 `.png`，建议勾选 **「打包时将 PNG 等无损图转为高质量 JPG (95%) 瘦身（不改本地原图）」**；
  4. 点击 **「生成 YOLO26 数据集 (data.yaml)」**，完成后右侧日志会明确列出**本次仅需上传哪 1～2 个文件**及其体积。
- **方式 2：命令行控制台一键生成并打包**
  ```powershell
  # 推荐：生成数据集 + 增量同步包 + PNG 转 95% 高质量 JPG 瘦身
  .venv\Scripts\python.exe cli.py dataset -i "data\raw_frames" -o "datasets\custom_yolo26" -r --train-ratio 0.8 --val-ratio 0.2 --colab-incremental --colab-jpeg-quality 95

  # 如需自定义增量同步目录（传入 --colab-sync-dir 会自动开启增量同步模式）
  .venv\Scripts\python.exe cli.py dataset -i "data\raw_frames" -o "datasets\custom_yolo26" -r --colab-sync-dir "datasets\my_sync" --colab-jpeg-quality 95

  # 备选：打包单个完整 .zip（同样支持附加 --colab-jpeg-quality 95）
  .venv\Scripts\python.exe cli.py dataset -i "data\raw_frames" -o "datasets\custom_yolo26" -r --colab-zip --colab-jpeg-quality 95
  ```
- **方式 3：仅对已有数据集目录单独执行增量打包（无需重新划分）**
  ```powershell
  .venv\Scripts\python.exe -c "from pathlib import Path; from yolo_studio.core.dataset_converter import pack_colab_incremental_sync; s = pack_colab_incremental_sync(Path('datasets/custom_yolo26'), jpeg_quality=95); print('同步目录:', s.sync_dir, '新增图:', s.new_images_count, '复用老图:', s.reused_images_count); [print('  上传:', p.relative_to(s.sync_dir).as_posix(), f'{sz/1024/1024:.2f} MB') for p, sz in s.files_to_upload]"
  ```

增量同步目录产物结构如下：

```text
datasets/
├── custom_yolo26/                         # 本地标准数据集（保持原始格式不变）
└── custom_yolo26_colab_sync/              # 增量同步目录
    ├── image_packs/
    │   ├── pack_0001.zip                  # 第 1 次传：老图基础包（以后永不动）
    │   └── pack_0002.zip                  # 后续每次新增样本才产生的新图小包
    ├── labels_and_splits.zip              # 每次覆盖上传（含全部 .txt 标注 + train/val 清单 + data.yaml，约 0.5~2 MB）
    └── sync_manifest.json                 # 本地增量账本（留在本机即可，无需上传）
```

> [!WARNING]
> - **不要**使用 Windows PowerShell 5.1 自带的 `Compress-Archive` 打包超过 2GB 的数据集（存在 2GB 上限与跨平台反斜杠路径风险）。
> - **不要**直接把几千张散图目录同步到 Google Drive 后在 Colab 里原位直读：Google Drive 挂载盘（FUSE）的大量小文件随机 I/O 极慢，会严重拖累 GPU 利用率并白耗算力单元。

### 2.2 规划 Google Drive 目录并上传文件

在 Google Drive 根目录 `MyDrive` 下建立工作目录（运行 Notebook 第 2 步时也会自动创建）：

```text
MyDrive/YoloStudio/
├── datasets/
│   ├── custom_yolo26_colab_sync/          # 增量同步目录（推荐）
│   │   ├── image_packs/
│   │   │   ├── pack_0001.zip              # 首次上传一次
│   │   │   └── pack_0002.zip              # 以后只传新增的 pack_XXXX.zip
│   │   └── labels_and_splits.zip          # 每次改标/加图后覆盖上传这 1 个极小包
│   └── custom_yolo26.zip                  # （可选）完整单包模式时放这里
├── weights/                               # （可选）存放微调起始 best.pt 或跨机续训用 last.pt
├── configs/                               # （可选）存放本地历史 args.yaml
└── runs/
    └── detect/                            # Colab 训练产物自动落盘于此
```

以后每次迭代，只需对照 YoloStudio 日志里的**「本次仅需上传以下文件」**，将新增的 `pack_XXXX.zip` 拖入 `image_packs/` 并用新的 `labels_and_splits.zip` 覆盖旧文件即可。

### 2.3 在 Google Colab 中打开 Notebook 并选择 GPU

1. 打开 [Google Colab](https://colab.research.google.com)，选择 **文件 → 上传笔记本**，上传仓库中的 [colab_yolo26_train.ipynb](../notebooks/colab_yolo26_train.ipynb)（也可把该 `.ipynb` 放进 Google Drive 后右键「打开方式 → Google Colaboratory」）。
2. 点击顶部菜单 **代码执行程序 → 更改运行时类型（Change runtime type）**：
   - 硬件加速器选择 **GPU**（推荐 **L4** 或 **A100**）；
   - 如数据量超过 3GB 且计划开启 `CACHE = "ram"`，同时勾选 **高 RAM（High-RAM）** 运行时。

---

## 3. Colab 算力单元与 GPU 选型参考

不同订阅套餐包含的 Colab 算力单元（Compute Units）参考如下（以 Colab 界面右上角「查看资源」实时显示为准）：

| 订阅套餐 | 每月算力单元参考 | 主要特点 |
| :--- | :--- | :--- |
| **Google AI Plus** | 约 50 单元/月 | 轻度体验 |
| **Colab Pro** | 100 单元/月 | 支持更快 GPU 与高内存 |
| **Google AI Pro** | 200 单元/月 | 面向日常开发与中等规模实验 |
| **Colab Pro+** | 600 单元/月 | 高端 GPU 优先 + 最长 24 小时后台持续运行 |
| **Google AI Ultra 100** | **1,000 单元/月** | L4 / A100 / H100 优先访问 + 后台持续运行 + 20 TB Drive |
| **Google AI Ultra 200** | **2,000 单元/月** | 同上，双倍算力单元 + 30 TB Drive |

常见 GPU 在 YOLO26（以约 2,000 张图、`imgsz=960`、160 轮为例）中的选型与参数建议：

| Colab GPU | 显存 | 约消耗速率（单元/小时） | 推荐模型与参数起点 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **T4** | 16 GB | ~1.1 – 1.8 | `yolo26n/s`，`imgsz=640~960`，`batch=8~16`，`cache=false` | 轻量试跑 |
| **L4（推荐首选）** | 24 GB | ~2.1 – 3.0 | `yolo26n/s/m`，`imgsz=960`，`batch=16~32`，`workers=8`，高 RAM 时 `cache=ram` | **性价比最高，单次全训通常仅消耗 1～3 单元** |
| **A100** | 40 / 80 GB | ~10.5 – 15.0 | `yolo26m/l/x`，`imgsz=960~1280`，`batch=32` 或 `-1`，`cache=ram` | 大模型、高分辨率或极速大批量调参 |
| **H100** | 80 GB | ~18.0 | `yolo26l/x`，`imgsz=1280+`，`batch=-1`，`cache=ram` | 重负载极速实验 |

> [!TIP]
> 算力单元按批次自发放起通常 **90 天有效**（未用完会结转，不会月底清零）。但只要 GPU 实例保持连接状态，**即使训练已经跑完处于空闲也会继续扣减算力单元**——挂机训练务必配合第 8 步自动释放功能。

---

## 4. Notebook 分步使用指南

Notebook 共分为 **8 个可折叠表单单元格**，从上到下依次执行即可：

### 步骤 1：检查 GPU 硬件环境并安装 YOLO26 依赖

- 自动执行 `nvidia-smi` 检查显卡型号、显存、系统 RAM 与本地可用磁盘，并打印针对当前硬件的 `batch` / `workers` / `cache` 建议。
- 自动检测并安装/升级 `ultralytics>=8.4.0` 与 `PyYAML`。
- 若输出提示「未检测到 NVIDIA GPU」，请先切换运行时类型后再重新运行本单元格。

### 步骤 2：挂载 Google Drive 并初始化工作目录

- 填写 `DRIVE_ROOT`（默认 `/content/drive/MyDrive/YoloStudio`）并完成 Google Drive 授权。
- 自动建立 `datasets/`、`weights/`、`configs/`、`runs/detect/` 四个子目录，并列出已有文件清单方便复制路径。

### 步骤 3：准备数据集（兼容增量同步目录与完整单包，自动重写 `data.yaml`）

- 将 `DATASET_SOURCE` 指向 Drive 中的增量同步目录（默认 `/content/drive/MyDrive/YoloStudio/datasets/custom_yolo26_colab_sync`）或单个完整 `.zip`/`.tar.gz` 压缩包（如 `/content/drive/MyDrive/YoloStudio/datasets/custom_yolo26.zip`），Notebook 会自动识别模式：
  1. **增量同步目录模式**：按序号遍历 `image_packs/pack_*.zip`，自动跳过同一会话中已解压过的老图片包（记录于 `.applied_packs.json`），仅解压新增图片包，随后清空旧 `labels/` 并覆盖解压最新 `labels_and_splits.zip`，同时强校验清单引用的每张图片均已就绪（漏传增量包时会立即报错提醒）；
  2. **完整单包 / 普通目录模式**：安全解压或拷贝到 Colab 本地高速 SSD（`/content/datasets/<名称>`），并在同一会话二次调参时自动复用避免重复解压（需覆盖时勾选 `FORCE_REFRESH_LOCAL`）；
  3. 两种模式均会自动清理残留 `*.cache`、备份 `data.original.yaml`、重写 `data.yaml` 的 Linux 绝对路径，并打印 `train` / `val` / `test` 图片数、标签数、体积与类别清单。

### 步骤 4：配置训练超参数（3 种与 YoloStudio 对齐的方式）

Notebook 支持三种配置模式（通过表单 `IMPORT_MODE` 切换）：

1. **方式 A：内置同款预设 + 表单微调（`IMPORT_MODE = "none"`，默认）**
   - 直接选择与本地 YoloStudio 完全一致的 `PRESET`：
     - `default`：通用自然场景（Ultralytics 默认，`optimizer="auto"`、`Mosaic=1.0`、`Scale=0.5`）；
     - `game_ui`：游戏画面 / UI 弱增强（`AdamW`、`LR0=0.001`、`NBS=16`、`Mosaic=0.0`、去畸变）；
     - `small_sample_finetune`：小样本 / 小目标平稳微调（`AdamW`、`LR0=0.001`、`NBS=16`、`cos_lr=True`、`Mosaic=0.5`、`Scale=0.25`）；
     - `best_pt_incremental`：**已有权重热启动微调**（`AdamW`、低 `LR0=0.0003`、`Warmup=2.0`、`NBS=16`、`cos_lr=True`、`Mosaic=0.3`、`Scale=0.2`），专为**新增少量样本后基于上一轮 `best.pt` 做短轮微调**设计——搭配将 `MODEL` 设为 Drive 上一轮 `best.pt` 路径、保持 `RESUME=False`、`EPOCHS=40~60`、`PATIENCE=15~20`，用 L4 通常 8～15 分钟即可收敛并避免灾难性遗忘。
   - 在表单中设置 `MODEL`（官方名或 Drive 中自定义 `.pt` 路径）、`EPOCHS`、`IMGSZ`、`BATCH`、`NBS`（`0` 表示沿用预设/导入值）、`PATIENCE`、`WORKERS`、`CACHE`、`SAVE_PERIOD` 等。
   - 如需追加其他 Ultralytics 参数（如 `box=7.5, weight_decay=0.0005, freeze=10`），直接填到 `EXTRA_ARGS_TEXT`。

2. **方式 B：直接粘贴本地 YoloStudio「复制 JSON」（`IMPORT_MODE = "pasted_json"`，最推荐复现本地实验）**
   - 在本地 YoloStudio **「5. YOLO26 训练」** 调好全部参数后，点击 **「复制 JSON」**；
   - 在 Colab Notebook 第 4 步将 `IMPORT_MODE` 设为 `pasted_json`，把剪贴板里的 `"arguments": { ... }` 原样粘贴到代码区的 `PASTED_YOLOSTUDIO_JSON = r""" ... """` 三引号内（**无需手动修改其中的 Windows 本地路径**，保留前缀 `r` 即可避免反斜杠转义报错）；
   - 默认勾选 `KEEP_COLAB_HW_OVERRIDES = True`：自动过滤 Windows 路径字段（`data`、`project`、`name`、`model` 等），100% 复用本地所有优化器、学习率与数据增强参数，同时保留 Colab 表单中的云端高吞吐硬件参数（`BATCH`、`WORKERS`、`CACHE`、`SAVE_PERIOD`），避免把本地小显存的 `batch=4/8` 直接照搬到云端 L4/A100 上。

3. **方式 C：从 Drive 读取历史 `args.yaml` 复现（`IMPORT_MODE = "args_yaml_file"`）**
   - 将本地历史实验目录中的 `runs/detect/yolo26_train-4/args.yaml` 上传到 `MyDrive/YoloStudio/configs/`；
   - 将 `IMPORT_MODE` 设为 `args_yaml_file` 并把 `ARGS_YAML_PATH` 指向该文件路径即可一键复现（同样自动剥离 Windows 路径与推理/导出无关字段）。

运行第 4 步后，界面会输出即将提交给 Ultralytics 的完整 `"arguments": { ... }` JSON 供最终确认。

### 步骤 5：启动 YOLO26 训练

- 启动 `YOLO(model_source).train(**train_kwargs)`，并在 `on_train_start` 阶段打印经自动推导后的**实际生效训练超参数**（含 `accumulate` 梯度累积步数与 `amp` 状态）。
- 训练产物目录（`project`）直接指向 `MyDrive/YoloStudio/runs/detect`，每轮结束后 `best.pt`、`last.pt` 与 `results.csv` 实时写入 Google Drive；每隔 `SAVE_PERIOD` 轮额外保留一份周期权重防止单次意外损坏。

### 步骤 6：训练指标汇总、曲线可视化与验证集复核

- 自动解析 `results.csv` 输出完成轮次、累计耗时及按 `mAP50-95` 最佳轮次的 `Precision` / `Recall` / `mAP50` / `mAP50-95`。
- 内联渲染 `results.png` 与混淆矩阵图片。
- 可通过 `VAL_HEAD_MODE` 选择与本地 YoloStudio 第 6 页一致的检测头复核 `best.pt`：
  - `one2many`：外部 NMS（PT 默认，不传 `nms`）；
  - `end2end`：YOLO26 原生 `one2one` 无 NMS（显式传 `nms=False`）。

### 步骤 7：打包产物回流本地（及可选快速 ONNX 导出）

- 默认将 `best.pt`、`args.yaml`、`results.csv` 与关键曲线图打包为精简归档 `<实验名>_artifacts.zip` 存放在 Drive 实验父目录，体积小、下载快（如需一并带回断点可勾选 `INCLUDE_LAST_PT`）。
- 如需直接经浏览器下载 `best.pt`，勾选 `BROWSER_DOWNLOAD_BEST_PT`。
- 如需临时快速验证 ONNX，可勾选 `EXPORT_QUICK_ONNX` 并选择 `raw` / `end2end` / `embedded`；正式部署请按第 6 节流程回流本地 YoloStudio 导出。

### 步骤 8：自动释放 Colab 运行时（后台挂机必看）

- 勾选 `AUTO_UNASSIGN_RUNTIME = True` 后，全部步骤完成并 `os.sync()` 刷盘后，会在 `UNASSIGN_DELAY_SECONDS`（默认 30 秒）倒计时结束后自动调用 `google.colab.runtime.unassign()` 释放 GPU 实例，彻底杜绝跑完后整夜空耗算力单元。

---

## 5. 后台无人值守训练与断点续训

### 5.1 挂机无人值守训练标准操作

适用于 Google AI Ultra / Colab Pro+ 等支持最长 24 小时后台持续运行的套餐：

1. 先单独运行 **步骤 1、步骤 2、步骤 3、步骤 4**，确认 Drive 授权完成、数据集图片数校验无误、最终打印的 `arguments` 参数无误；
2. 在 **步骤 8** 勾选 `AUTO_UNASSIGN_RUNTIME = True`；
3. 将光标停在 **步骤 5**，点击 Colab 顶部菜单 **代码执行程序 → 运行后续单元格（Run after）**（或依次点击步骤 5、6、7、8 排队执行）；
4. 看到步骤 5 进入 Epoch 1 正常迭代后，即可关闭浏览器标签页或休眠本机电脑，训练将在云端后台跑完、写入 Drive 并自动释放 GPU。

### 5.2 断点续训（支持云端中断续训与本地 Windows 断点迁云续训）

如果某次训练中途被中断（达到 24 小时单次时长上限、手动停止，或想把本地 Windows 训了一半的 `last.pt` 迁到 Colab 继续跑完剩余轮次）：

1. 先完成步骤 1～3（确保数据集已解压到本地 SSD）；
2. 在 **步骤 4** 中勾选 `RESUME = True`，并在 `RESUME_CHECKPOINT` 填入 Google Drive 上的 `last.pt` 路径（例如 `/content/drive/MyDrive/YoloStudio/runs/detect/yolo26_colab/weights/last.pt`，或上传本地 `last.pt` 到 `MyDrive/YoloStudio/weights/last.pt`）；
3. 重新运行步骤 4、5。

> [!NOTE]
> - Notebook 在 `RESUME = True` 时会自动以 Ultralytics `BaseTrainer.check_resume` 允许的白名单组装续训参数，自动将 `data` 重映射到当前 Colab 本地 `data.yaml`，并将 `save_dir` 强制锁定到 Google Drive 目录，避免从 Windows 迁来的 `last.pt` 因携带 `C:\...` 旧路径而报错。
> - 断点续训仅接受训练尚未结束、含优化器状态的 `last.pt`，不要将已剥离优化器状态的 `best.pt` 用作续训起点；如需基于 `best.pt` 做新一轮微调，请保持 `RESUME = False` 并将 `MODEL` 设为 `best.pt` 路径。

---

## 6. 训练产物回流本地 YoloStudio

训练完成后，从 Google Drive 的 `MyDrive/YoloStudio/runs/detect/<实验名>/` 下载 `weights/best.pt`（以及可选的 `args.yaml` / `results.csv`）到本地工作区（例如放入 `runs/detect/<实验名>/weights/best.pt`）：

1. **验证、推理预览与标准部署导出**：
   - 打开本地 YoloStudio **「6. 验证、推理与导出」**，选择下载回来的 `best.pt`；
   - 工具会自动读取其训练尺寸、检测头能力与类别清单，可执行本地验证、可视化推理预览，并导出写入 `yolostudio.deploy.v1` 预处理元数据契约的 `ONNX` / `TensorRT (.engine)` / `TorchScript` 模型（命令行同样支持 `.venv\Scripts\python.exe cli.py export -w "..." -f onnx --nms end2end`）。
2. **进入下一轮自动智能标注迭代**：
   - 将该 `best.pt` 选入本地 YoloStudio **「3. 自动智能标注」** 的基准权重栏，即可对新抽帧图片执行纯本地基准模型预标 + 本地 SAM 像素级收框（也可按需勾选「启用 LLM 二次质检」洗框补漏），持续扩充高质量训练集。
3. **回填云端实验超参到本地界面**：
   - 若你在云端调出了更优超参数，可直接复制 Notebook 第 4 步输出的 `"arguments": { ... }` 片段，在本地 YoloStudio 第 5 页点击 **「导入 JSON...」** 一键同步回桌面端。

---

## 7. 常见问题排查

| 现象 | 原因 | 处理方式 |
| :--- | :--- | :--- |
| 第 1 步提示未检测到 GPU | 运行时仍为默认 CPU | 顶部菜单 **代码执行程序 → 更改运行时类型 → 选择 L4 / A100 / T4** 后重跑第 1 步 |
| 报错找不到 `C:\work\...\xxx.jpg` | 压缩包带入了 Windows 生成的 `labels/*.cache`，或直接读了未重写的 `data.yaml` | 保持第 3 步 `CLEAN_LABEL_CACHES = True` 并勾选 `FORCE_REFRESH_LOCAL = True` 重跑第 3 步 |
| 增量模式报错「划分清单中有 N 张图片在本地图像池中缺失」 | 本次更新了 `labels_and_splits.zip`，但漏传了新增的 `image_packs/pack_XXXX.zip` 到 Drive | 将本地 `*_colab_sync/image_packs/` 中缺的 `pack_XXXX.zip` 补传到 Drive 后重跑第 3 步 |
| 每个 Epoch 耗时长、GPU 利用率波动极低 | 直接从 Google Drive 挂载目录读图，或 `WORKERS` 过小 | 确认第 5 步打印的 `data` 指向 `/content/datasets/...`（本地 SSD）；高 RAM 实例可将 `CACHE` 设为 `ram` |
| CUDA Out of Memory（显存不足） | `IMGSZ` 与 `BATCH` 组合超出显存上限，或模型过大 | 调小 `BATCH`（或设为 `-1` 自动探测），必要时将 `CACHE` 改回 `false` 或切换更大显存 GPU（L4 → A100） |
| 勾选 `CACHE = "ram"` 后会话崩溃重启 | 图像解码缓存超出容器系统内存 | 切换为 **高 RAM** 运行时，或将 `CACHE` 改为 `disk` / `false`（Colab 本地 SSD 本身读取已非常快） |
| 断点续训报错找不到优化器或提示无法续训 | 把 `best.pt` 或已跑满全部轮次的 `last.pt` 当作断点传入 | 续训必须指向未完成训练的 `last.pt`；基于已完成权重微调请关闭 `RESUME` 并将路径填入 `MODEL` |
| 忘记断开连接导致算力单元持续下降 | 即使代码已结束，连接中的 GPU 实例仍按小时计费 | 养成习惯在第 8 步开启 `AUTO_UNASSIGN_RUNTIME = True`，或手动点击右上角 **断开连接并删除运行时** |
