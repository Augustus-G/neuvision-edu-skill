# NEUVision Edu Skill

把手机拍的试卷变成可打印的重练卷，把弯曲的书页整理成 PDF，或从一节课的录像里提取课件和擦板前的板书。

**NEUVision Edu** 是面向教学场景的计算摄影 Skill。可以在 Codex 中用 `$neuvision-edu` 描述任务，也可以直接运行 Python 脚本。扫描和模型推理在本机完成，常用功能用 CPU 即可。

> **试试这样说**
>
> $neuvision-edu 请把“数学卷.jpg”做成两份 PDF。一份去掉手写答案，留给我重练。另一份保留批改痕迹，方便讲评。请把可能误擦的分数线和负号标出来让我复核。

[安装](#安装) · [在 Codex 中使用](#在-codex-中使用) · [命令行示例](#命令行示例) · [检查结果](#检查结果) · [可选功能](#可选功能)

## 可以做什么

| 手头的材料 | 可以得到的结果 | 常用选项 |
| --- | --- | --- |
| 讲义、笔记、作业照片 | 按顺序合成 PDF，校正透视，减轻阴影，检查缺页、重复页和拍摄问题 | `color`、`--expected-pages` |
| 已批改的试卷 | 去除手写答案，尽量保留题干和公式，同时导出带批注的讲评卷 | `exam_guard`、`--companion` |
| 要重做的题目 | 按选区或自动切题，排成 A4 练习册，给每道题留答题空间 | `--workbook`、`--answer-lines` |
| 手持拍摄的课本 | 根据文字行和书脊尝试展平书页，清理空白页边的指尖 | `book` |
| PDF 和补充照片 | 选页、重排、混排，按指定区域遮盖姓名或替换单行文字 | `--pdf-pages`、`--manifest` |
| 课堂录像 | 按翻页提取课件、融合多帧，或从固定机位录像中保留擦板前的板书 | `lecture`、`slide` |

## 安装

准备 Git 和 **Python 3.10 或更高版本**。下方示例已在 Windows 和 Python 3.13 环境下使用 CPU 验证。仓库自带扫描和去手写所需的模型，运行这些示例无需另装桌面软件、PyTorch 或 CUDA。图片文字识别需要[另配 OCR](#可选功能)。

### 1. 下载 Skill 并创建虚拟环境

按系统选择一组命令。仓库名是 `neuvision-edu-skill`，本地安装目录和调用名都是 `neuvision-edu`。如果已有这个目录，请跳过 `git clone`。如果目录中已有 `.venv`，也可跳过创建环境这一步。

**Windows PowerShell**

```powershell
git clone https://github.com/Augustus-G/neuvision-edu-skill.git "$HOME/.agents/skills/neuvision-edu"
Set-Location "$HOME/.agents/skills/neuvision-edu"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
git clone https://github.com/Augustus-G/neuvision-edu-skill.git "$HOME/.agents/skills/neuvision-edu"
cd "$HOME/.agents/skills/neuvision-edu"
python3 -m venv .venv
source .venv/bin/activate
```

### 2. 安装依赖并验证

在刚才的终端中运行以下命令。

```bash
python -m pip install "opencv-python>=4.10,<5" "numpy>=1.26,<3" "Pillow>=10,<13" "onnxruntime==1.22.1" "pypdfium2==5.15.2"
python -c "import cv2, numpy, PIL, onnxruntime, pypdfium2"
python scripts/teach.py --help
```

导入命令没有报错，帮助中出现 `scan`、`lecture` 和 `slide`，就可以开始了。若 PowerShell 无法运行激活脚本，可跳过激活，直接用 `.\.venv\Scripts\python.exe` 替换后续命令开头的 `python`。

## 在 Codex 中使用

在 Codex 中打开存放资料的工作目录，输入 `$neuvision-edu` 并说明文件、页序和期望的成品。若找不到 Skill，确认 `$HOME/.agents/skills/neuvision-edu/SKILL.md` 存在，再重启 Codex。详见 [Codex 的本地 Skill 安装说明](https://developers.openai.com/codex/skills/)。

如果 Codex 提示缺少依赖，可以在请求中加一句“请使用这个 Skill 目录下的 .venv 运行脚本”。

**交作业，保留笔迹**

> $neuvision-edu 把“作业”文件夹里的 01.jpg 到 06.jpg 按顺序合成彩色 PDF，保留我的答案，检查有没有重复页或截掉的题目，再尝试生成 4 MB 以内的提交版。

**整理错题**

> $neuvision-edu 从“周测.pdf”第 2 页选出第 5、7 题，去掉手写答案，排成 A4 错题本。第 5 题留 3 行，第 7 题留 6 行，请检查附图和选项有没有被裁掉。

**整理课堂录像**

> $neuvision-edu 从“高数.mp4”按翻页提取投影课件，忽略底部字幕，把稳定画面做多帧融合，输出讲义和每页对应的录像时间。

## 命令行示例

在仓库根目录激活虚拟环境后运行以下命令。把示例文件名换成自己的路径，每次为 `--output-dir` 指定一个新的目录名。相对路径从当前目录算起。处理个人资料时，建议使用绝对路径，将原件和输出保存在仓库外。

### 合并两页作业并检查页数

```bash
python scripts/teach.py scan "01.jpg" "02.jpg" --mode color --expected-pages 2 --submission-mb 4 --output-dir "作业提交"
```

`scan.pdf` 保留彩色笔迹。只有成功满足大小限制时才会生成 `submission.pdf`。如果照片已裁好，加 `--no-crop` 可避免再次裁切。

### 从同一张试卷生成重练卷和讲评卷

```bash
python scripts/teach.py scan "数学卷.jpg" --mode exam_guard --review --companion --output-dir "数学重练"
```

**重练用 `scan.pdf`，讲评用 `teaching.pdf`。** 后者保留笔迹和答案。数理试卷优先用 `exam_guard` 保护公式，批量快扫可改用 `exam_lite`。提交已作答的作业请用 `color` 或 `original`。

### 制作 A4 错题本

```bash
python scripts/teach.py scan "数学卷.jpg" --mode exam_guard --workbook --answer-lines 4 --output-dir "错题重练"
```

这条命令尝试自动切题，生成 `workbook.pdf`，每题留 4 行。自动切题无法判断对错。只收录指定题目时，用[页面清单](references/pages.md)中的 `question_boxes` 选择范围。错题本需单独导出，不能同时启用 OCR、讲评卷、查页、提交版压缩或 `--review`。

### 展平书页或重排 PDF

```bash
python scripts/teach.py scan "课本.jpg" --mode book --output-dir "课本展平"
python scripts/teach.py scan "讲义.pdf" --pdf-pages "3,1-2" --output-dir "讲义重排"
```

书页展平依赖清晰的文字行，双页照片默认保留为一张。PDF 页码从 1 开始，第二条命令按第 3、1、2 页的顺序导出。只调整页序时，原页的文字层和矢量图会保留。

### 从录像提取讲义或板书

```bash
python scripts/teach.py lecture "课堂.mp4" --light --fusion --ignore-footer --output-dir "整课讲义"
python scripts/teach.py lecture "黑板.mp4" --board --output-dir "板书留档"
python scripts/teach.py slide "课堂.mp4" --start 3 --duration 5 --output-dir "单页课件"
```

- **整课讲义**按翻页提取，尝试校正投影并融合稳定画面。可在 `video.json` 中查找各页对应的时间。
- **板书留档**适合固定机位。它尝试保留大面积擦板前和最后一段板书，不与 `--light`、`--fusion` 同用。
- **单页课件**从第 3 秒开始取 5 秒画面。请选择同一页持续显示的片段，最长 10 秒。

## 检查结果

先用浏览器打开输出目录里的 **`review.html`**，按提示对照原件，再查看最终 PDF。复核时请保留同目录的图片和 PDF。

- **去手写**可能留下答案，也可能误擦负号、分数线或图形。重点检查笔迹压住印刷内容的位置。去手写无法可靠遮盖姓名和学号。
- **查页**只提示疑似问题，不自动删页或重排。查看 `report.json` 的 `page_check.issues` 和 `warnings` 了解详情。
- **分享文件**前确认选对版本。讲评卷、核对清单和识别文本可能包含答案或个人信息。

## 可选功能

- 要把照片做成**可搜索的 PDF**，可安装 Tesseract 并加入 `PATH`，用 `tesseract --list-langs` 确认简体中文语言包 `chi_sim` 已安装，再给扫描命令加 `--ocr`。有可提取的文字时还会生成 `text.txt`。
- 要**减轻反光**，可给单张讲义加 `--glare-photo "补拍.jpg"`，提供同一页从另一角度拍摄的照片。
- 要**核对印刷笔画**，可给单页试卷加 `--blank "空白卷.pdf" --blank-page 2`，对照同版空白卷的第 2 页。每页只能选用补拍照片或空白卷中的一种。
- 使用 `exam` 或 `exam_accel` 时另装 `torch` 和 `safetensors`。有关 CUDA 复查、PP-OCRv5 和模型选择，见 [Skill 使用说明](SKILL.md)。

更多参数可运行 `python scripts/teach.py scan --help`。多份 PDF 与照片混排、手动选题、局部还原和遮盖示例见[页面清单](references/pages.md)。
