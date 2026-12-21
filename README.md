# NEUVision Edu Skill

把手机拍的试卷变成可打印的重练卷，把弯曲的书页整理成 PDF，或从一节课的录像里提取课件和擦板前的板书。

**NEUVision Edu** 是面向教学场景的计算摄影 Skill。可以在 Codex 中用 `$neuvision-edu` 描述任务，也可以直接运行 Python 脚本。扫描和模型推理在本机完成，常用功能用 CPU 即可。

> **试试这样说**
>
> $neuvision-edu 请把“数学卷.jpg”做成两份 PDF。一份去掉手写答案，留给我重练。另一份保留批改痕迹，方便讲评。请把可能误擦的分数线和负号标出来让我复核。

[浏览 40 个演示案例](demos/README.md) · [处理前后对比](#处理前后对比) · [安装](#安装) · [在 Codex 中使用](#在-codex-中使用) · [命令行示例](#命令行示例) · [检查结果](#检查结果) · [可选功能](#可选功能)

**离线演示**　将完整的 [`demos` 文件夹](demos/) 保存到本地，双击 `00 打开演示.html`，即可搜索案例、滑动对比原图和成品、播放课堂录像。无需安装 Python。另附[运行数据表](demos/数据汇总.csv)和[逐项复现命令](demos/使用说明与来源.txt)。

## 处理前后对比

下图均由仓库中的 [`teach.py`](scripts/teach.py) 在 CPU 上实际处理。点击图片可放大查看，处理结果未经手工修图。

### 试卷去手写

<table>
  <tr><th>处理前 · 作答卷</th><th>处理后 · 重练卷</th></tr>
  <tr>
    <td width="50%"><a href="assets/examples/worksheet.png"><img src="assets/examples/worksheet.png" alt="自制四则运算练习，蓝色答案旁有红色批改勾" width="100%"></a></td>
    <td width="50%"><a href="assets/examples/worksheet-exam.png"><img src="assets/examples/worksheet-exam.png" alt="去手写后的练习卷，保留印刷题干和答题横线，右栏有少量残笔" width="100%"></a></td>
  </tr>
</table>

这张自制练习卷用手写体模拟作答。`exam` 模式去除了红色批改勾和大部分蓝色答案，右栏仍有细小残笔，打印前请放大核对。也可以对照[同一张卷的 `exam_guard` 结果](assets/examples/worksheet-guard.png)，看两种模式对数字“9”和“84”的处理差异。

### 彩色笔记扫描

<table>
  <tr><th>处理前 · 纸面偏暗</th><th>处理后 · 彩色扫描</th></tr>
  <tr>
    <td width="50%"><a href="assets/examples/notes.png"><img src="assets/examples/notes.png" alt="光照不均的三角函数笔记，纸面下方有阴影" width="100%"></a></td>
    <td width="50%"><a href="assets/examples/notes-color.png"><img src="assets/examples/notes-color.png" alt="彩色扫描后纸面变亮，三角形的蓝色边线和红色虚线仍可区分" width="100%"></a></td>
  </tr>
</table>

使用 `color` 模式后，纸面下方的阴影变浅，红色辅助线和蓝色三角形仍能区分。原片右侧没有拍全的公式保持原样。

### 双页笔记拆分与透视校正

<table>
  <tr><th>斜拍原片</th><th>校正左页</th><th>校正右页</th></tr>
  <tr>
    <td width="41%"><a href="assets/examples/open-notebook.png"><img src="assets/examples/open-notebook.png" alt="斜拍的双页方格笔记本" width="100%"></a></td>
    <td width="29%"><a href="assets/examples/notebook-left.png"><img src="assets/examples/notebook-left.png" alt="按左页四角校正后的独立页面" width="100%"></a></td>
    <td width="30%"><a href="assets/examples/notebook-right.png"><img src="assets/examples/notebook-right.png" alt="按右页四角校正后的独立页面" width="100%"></a></td>
  </tr>
</table>

在[页面清单](assets/examples/pages.json)里手动标出左右页的四角，Skill 按页校正并依次导出。书脊附近仍有弯曲，手指挡住的区域无法还原。

### 铅笔草图增强

<table>
  <tr><th>处理前 · 铅笔草图</th><th>处理后 · 灰度扫描</th></tr>
  <tr>
    <td width="50%"><a href="assets/examples/sketch.png"><img src="assets/examples/sketch.png" alt="纸张偏粉的方格笔记，盒子轮廓和尺寸标注较浅" width="100%"></a></td>
    <td width="50%"><a href="assets/examples/sketch-gray.png"><img src="assets/examples/sketch-gray.png" alt="灰度扫描后盒子轮廓和分数尺寸标注更清晰" width="100%"></a></td>
  </tr>
</table>

`gray` 模式减轻了纸面偏色。对照左下角的斜线和分数标注，可以检查浅铅笔线的保留情况。

<details>
<summary>用仓库里的样张复现以上结果</summary>

按[安装步骤](#安装)配置环境后，在仓库根目录运行。第一条命令的 `exam` 模式还需 `python -m pip install torch safetensors`。仅安装基础依赖时，可从第二条开始。

```bash
python scripts/teach.py scan assets/examples/worksheet.png --no-crop --mode exam --review --output-dir demo-exam
python scripts/teach.py scan assets/examples/worksheet.png --no-crop --mode exam_guard --review --output-dir demo-guard
python scripts/teach.py scan assets/examples/notes.png --no-crop --mode color --output-dir demo-color
python scripts/teach.py scan --manifest assets/examples/pages.json --output-dir demo-notebook
python scripts/teach.py scan assets/examples/sketch.png --no-crop --mode gray --output-dir demo-gray
```

每个输出目录的 `pages/` 下都有逐页 PNG。打开 `review.html` 可复核成品，再次运行时请换一个新的输出目录。

</details>

**照片来源与许可**

[三角函数笔记](https://commons.wikimedia.org/wiki/File:Trigonometry_notes.jpg)由 Davblayn 拍摄，[双页笔记](https://commons.wikimedia.org/wiki/File:Notebook_with_english_handwriting.jpg)由 Lewis Ronald 拍摄，[铅笔草图](https://commons.wikimedia.org/wiki/File:Notebook_diagram_5.jpg)由 Richard Rickert 拍摄。三张原片均来自 Wikimedia Commons，已等比缩小并转为 PNG。三张照片及其上述处理版本均采用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 许可。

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

准备 Git 和 **Python 3.10 或更高版本**。下方命令行示例已在 Windows 和 Python 3.13 环境下使用 CPU 验证。仓库自带扫描和去手写所需的模型，使用 `exam_guard` 和 `exam_lite` 无需另装桌面软件、PyTorch 或 CUDA。上方对比图中的 `exam` 和图片文字识别需要[额外依赖](#可选功能)。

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
