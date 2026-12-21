---
name: neuvision-edu
description: 处理讲义、试卷、书页、手写笔记、板书照片和教学 PDF。可选页重排、替换一行文字、遮盖姓名、识别文字、清理页边手指、展平书页、去手写制作重练卷、复核误擦、检测拍摄质量、整理 A4 错题本，对照空白原卷核对印刷笔画、用多角度补拍减轻反光，或从录像中提取擦板前板书和多帧融合的课件。
---

# NEUVision 教学扫描

用随附的 `scripts/teach.py` 处理用户指定的本地文件。命令中将 `<skill>` 换成这个目录，使用 Python 3.10+，需安装 opencv-python 4.10+、NumPy 1.26+ 和 Pillow 10+。在 NEUVision 项目内优先使用项目的 .venv-cuda 或 .venv。可用 `python -c "import cv2,numpy,PIL"` 检查。没有执行环境或依赖时说明限制，勿把文字建议当成已生成的文件。脚本不调用远程服务，不另行上传素材。

Windows 便携版可用根目录的 `teach.cmd` 替代下述命令中的 `python "<skill>/scripts/teach.py"`，文件路径使用绝对路径。标准版内置 PDF 和中文 OCR，轻量版内置 PDF，OCR 组件可另装。两版均可用 `exam_lite` 和 `exam_guard`，不含原版 exam 和显卡模型。

独立 Skill 内含手指模型，处理 PDF 输入还需 `pypdfium2==5.15.2`，只导出 PDF 无需该依赖。离线中文 OCR 可用 `onnxruntime==1.22.1` 和 PP-OCRv5 移动版，在独立包中将 OCR 组件内的 `NEUVision/weights/ocr/` 整个目录连同许可放到 `<skill>/scripts/weights/ocr/`。也可使用本机已配置对应语言的 Tesseract。

## 选择输入

画质优先并允许使用显卡时，可选 `--mode exam_detail --review`。需要 CPU 版快扫权重、ExamInk-Seg、PyTorch、safetensors 和 CUDA，设置 NEUVISION_INK_BACKEND=auto。默认长边 2400 像素，CPU 识别和显卡双尺度推理可并行进行。复查只在有把握的答题框内部和残笔上补擦。检查方框、分数线和等号附近的交叉笔画。核对各页 handwriting.detail_pass，只有 cuda 表示显卡完成复查。没有可用显卡、权重或显存不足时保留基础结果，未检出可靠笔迹时可能跳过。纯 CPU 请求继续使用 exam_guard。两种模式均保护成行的红色印刷字，仍须对照红笔批改、彩色题干及裁剪过的局部题目。不要给提交作业的原始答卷去手写。

查页时，page_check.photos 是参与拍摄质量检查的照片数。page_check.issues[].capture.box 和 review.quality.locations[].box 表示旋转后、裁切前原片里的疑似截字或反光，使用归一化左上、右下坐标。页边提示仅框代表区段。不可直接用作成品还原框。批量拍摄检查跳过 PDF、手动裁切和有留白或改字的页。若有遮盖，请勿交付未遮盖原图或私人备份。打开含原件的备份须保留整套目录和校验清单。


- PDF 按原页导入。用 `--pdf-pages "3,1-2"` 选第 3、1、2 页，范围从小到大，页码从 1 开始。`--pdf-pages` 需直接传入 PDF，不可与 `--manifest` 同用。多份 PDF 共用这组选页，逐份选不同页或与照片交错时用[页面清单](references/pages.md)。未改内容的原页保留可搜索文字和矢量图，裁切、扫描增强、留白或换字会转成图像页。需要检索这些页时加 `--ocr`。遇到加密、签名或表单限制时，使用有权编辑的普通副本。
- 只清理压在空白页边的指尖。`book` 默认开启，彩色、灰度、黑白和试卷模式可加 `--fingers`，用 `--no-fingers` 关闭。PDF 原页需要清理时显式选 `--mode color --fingers`。核对 `report.json` 中每页的 `fingers.removed`、`fingers.review` 和 `fingers.model`。桌面版内含 `weights/finger-seg.onnx`。独立包已将同一份权重放在 `scripts/weights/`，未加载模型时用颜色与形状判断，报告会标记 `chroma`。纸边清晰时只修补纸内部分，按周围纸色减弱投影。纸外手指会保留。补检可能把彩色页边、桌面当作手指。报告中的 review 表示保留并提醒，removed 也可能只清理部分指尖。检查阴影、页边细线和公式，疑似遮字时建议重拍，不推测被挡的内容。
- 去手写重练无需框选。系统会利用跨行重复的印刷颜色和成列算式的等号位置保护题干。CPU 版的 `exam_guard` 还会在适合的页面检查黑笔残留。黑笔压字或笔迹与印刷难以分离时仍会留下答案，导出前核对等号两侧、彩印分数、浅色图线和笔迹重叠处。要求轻量、快扫或批量处理手机试卷时选 exam_lite，密集扫描件或要求原版时用 exam。在仅有一种权重时说明采用的模式。保留原卷，检查 report.json 中各页 handwriting.applied 和 warnings，放大核对题干、负号、分数线、图形和残留答案。同步输出讲评版用 --companion。去手写无法可靠隐去姓名、成绩或学号。
- 弯曲课本用 book 自动分析横排文字和书脊，双页默认保留为一张。看 flatten.applied、lines_used 和 warnings。连续行不足或原页较平时会保留原有几何，不要声称已展平。展平后需要留白时，另对成品 PNG 操作，避免坐标错位。
- 默认保留彩色批注，按文件给出的页序传参，使用新的输出目录。浅色铅笔选 gray，明确要黑白打印才选 bw。板书用 board，已裁好的页面或截屏加 --no-crop，需保留原色用 original。方向有误可用 --rotate 90 顺时针旋转。
- 彩色、灰度讲义和书页导出会减轻浅灰阴影，预览和去手写模式跳过这一步。页边手指清理会复查部分遗漏指尖。请对照原件检查浅铅笔字和纸边。手指遮住字时建议移开手指补拍。
- 一般使用默认的 2400 像素均衡档。需要压缩体积或快速传阅选 --max-edge 1600，试卷在原片允许时先保留 2048 像素作识别再缩图。需要印刷或放大小字选 --max-edge 3600，保持原有细节，去手写分析上限仍为 2400。多张试卷尽量放在同一次命令里，只需加载一次模型。
- 同一平面讲义的反光遮住文字时，可试用 `--glare-photo` 选 1 至 3 张清晰补拍。移动手机换角度，确保题目、答案和批注都未改变。不同人的答卷不能混用。仅修补局部过曝，页面不同或无法配准时改选照片。若是手指遮字、大片反光或全部角度都看不清，建议重拍。
- 用户另给了同版、同页、未作答的空白卷时，可在试卷模式加 `--blank` 核对。PDF 要加 `--blank-page` 指定页码。只恢复原片里仍可见且符合模板的笔画。核对不可靠时维持去手写结果。两种参考方式每页只能选一种，多页用[页面清单](references/pages.md)。核对 `pages[].assistance.applied`、`regions` 和 `warnings`，不要把未改动说成已恢复。请对照原件检查符号和答案，勿交付参考原件或含路径的草稿。
- 固定机位的黑板或白板录像用 `lecture --board`，截取大面积擦除前和最后一段板书。逐一核对 `video.json` 中的 `times[].captured_s` 与原片。摄像头移动、持续遮挡和局部擦除可能导致漏页或重复。不要与翻页参数或融合一起用。
- 录像中有翻页则用 lecture，默认每段取一帧，另存 video.json 时间索引。实拍教室投影可加 `--light` 逐页定位，核对 `times[].screen_corners` 与 `times[].projection.applied`，后者只表示亮度处理。画面稳定、文字偏虚时可加 `--fusion`，每段最多取六帧。逐页查 `times[].accepted_frames`，只采用一帧时按单帧说明。遇到底栏干扰可加 --ignore-footer。遮挡多可加 --sensitivity stable，会略过部分短于两秒的页面。需要保留回翻时加 --keep-repeats。
- 仅对同一页连续静态画面用 slide，时间单位为秒，截取不超过 10 秒。会自动判断是否需要浅底投影校正，命中情况见 video.json 的 projection.applied。对带墙面或黑板的教室录像加 --light，未直接命中时尝试定位并拉直投影。核对 screen_corners 和原始 reference.png，若投影识别不可靠则保留全幅做纸面明暗校正。检查 video.json 的 accepted_frames，少于 2 帧时说明已回退到单帧。

```text
python "<skill>/scripts/teach.py" scan "01.jpg" "02.jpg" --mode color --output-dir "out"
python "<skill>/scripts/teach.py" scan "讲义.pdf" --pdf-pages "3,1-2" --ocr --output-dir "选页提取"
python "<skill>/scripts/teach.py" scan "手持讲义.jpg" --mode color --fingers --output-dir "页边清理"
python "<skill>/scripts/teach.py" scan "试卷.jpg" --mode exam --output-dir "重练卷"
python "<skill>/scripts/teach.py" scan "手机试卷.jpg" --mode exam_lite --output-dir "快扫重练卷"
python "<skill>/scripts/teach.py" scan "手机试卷.jpg" --mode exam_lite --review --output-dir "试卷复核"
python "<skill>/scripts/teach.py" scan --manifest "pages.json" --mode exam_lite --workbook --answer-lines 3 --output-dir "错题重练"
python "<skill>/scripts/teach.py" scan "课本.jpg" --mode book --output-dir "课本展平"
python "<skill>/scripts/teach.py" scan "board.jpg" --mode board --no-crop --output-dir "board"
python "<skill>/scripts/teach.py" scan "讲义.jpg" --glare-photo "左侧补拍.jpg" --output-dir "反光核对"
python "<skill>/scripts/teach.py" scan "已答卷.jpg" --mode exam_guard --blank "空白卷.pdf" --blank-page 2 --companion --output-dir "重练和讲评"
python "<skill>/scripts/teach.py" lecture "板书.mp4" --board --output-dir "板书留档"
python "<skill>/scripts/teach.py" lecture "lesson.mp4" --light --fusion --ignore-footer --output-dir "slides"
python "<skill>/scripts/teach.py" slide "class.mp4" --start 3 --duration 5 --output-dir "one"
```

## 文字、公式和成品核验

数理卷优先使用 `--mode exam_guard`，优先保护印刷笔画，兼顾密集分式、矩阵和竖式。双击桌面版成品核验中的误擦提示可定位到橙框。黑笔压住印刷线时，先对照交点两侧和分母。重叠处可能残留答案或缺笔，不补写看不清的数字。桌面版可按住空格对照，若只是手写可点“没误擦”继续，点“拍摄检查”可重看。检查 `pages[].review.integrity`、重点提示 `regions`、备查项 `secondary` 和原图，特别核对上下标、分母、负号和等号。低清图、密集推导仍可能漏报。需要尽量清掉连写答案时可用 `exam_lite --review` 对照。两种模式都不能用于提交手写作业。

```text
python "<skill>/scripts/teach.py" scan "数学卷.jpg" --mode exam_guard --check-pages --output-dir "数学重练"
```

整页导出、视频提取和错题本均尝试回读最终 PDF。核对 `content_check.status`、`checked`、`total` 和 `issues`。若为 `review`，说明对应文件与页码，需要打开成品复查。若为 `unavailable`，请说明未自动核验。通过此项仅说明成品和扫描图未见明显差异，仍应检查擦除是否正确。

## 交作业与查页

提交已作答的试卷请选择彩色或原色。试卷重练模式会去掉手写答案。扫描前可指定应交页数，也可只加 `--check-pages`。查阅 report.json 中的查页结果，核对疑似重复、空白和页序。文件名跳号只供参考，不会识别印刷页码，也不会自动删页或重排。

```text
python "<skill>/scripts/teach.py" scan "01.jpg" "02.jpg" --mode color --expected-pages 2 --submission-mb 4 --output-dir "作业"
python "<skill>/scripts/teach.py" scan --manifest "本地草稿.neuscan" --check-pages --max-edge 2400 --submission-mb 2 --output-dir "复核"
```

只打开可信的本地草稿。草稿包含原文件路径和编辑内容，需保留原件。使用草稿时沿用已保存的模式、裁切、旋转和手指设置。请勿追加这些选项，导出尺寸和上限可单独指定。查页和提交副本不能与 `--workbook` 同用。上限范围为 0.1 到 100 MB，每 MB 按 100 万字节计算。保留 scan.pdf，只有 `submission.created` 为真且实际字节数合格时才交付 submission.pdf。若 `verified_pages` 为空，请打开文件复核页数。重新压缩 PDF 原页可能失去原文字层，放大检查笔迹、公式和小字。超限时说明原因并建议拆批。

## 重练卷、遮盖和混排

需要排查拍摄问题或误擦时，先扫描并加 `--review`。检查 report.json 各页的 review.quality 和 review.regions。后者列出最多四个待复核区域，box 使用与 restores 相同的坐标，不能当作概率、全量缺陷或直接批量还原的指令。局部还原会带回答案，先对照原片。只检查拍摄质量可用 color 模式。

制作错题本用 `--workbook`，以每题 0 至 8 行设置 `--answer-lines`，默认 3 行。按[页面清单](references/pages.md)指定 question_boxes 或自动切题。手选题可给同长的 question_lines，单项为 0 到 8 行或 null 跟随全卷默认。未指定 --answer-lines 时优先沿用草稿默认值。逐题核对 questions[].answer_lines 及 review_questions 提示的题号。自动切题无法判分，不能把所有候选称作用户做错的题。仅收录错题时按用户指定题号或已确认的批改标记选题。检查 report.json 中的 count、questions 和 warnings，逐题对照公式、选项、附图、邻题碎片和遮盖，交付 workbook.pdf。此模式与 `--review`、`--ocr`、`--companion` 分开执行。

用户明确需要带批注的讲评版和去手写重练卷两份时，在 scan 命令加 `--companion`。重练卷为 `scan.pdf`，讲评版为 `teaching.pdf`，包含手写笔迹和可能的答案。试卷页共用裁切，其他页沿用同一处理结果。两版都应用留白，OCR 只用于主卷。只要求重练时保持单份输出。交付前核对两份文件名和页序，防止误发讲评版。局部还原误擦内容时使用[页面清单](references/pages.md)中的 restores。

独立 Skill 基础版附带页边手指模型，CPU 版另含快扫去手写模型。中文 OCR 需另配。先检查 `<skill>/scripts/weights/ink-cpu-fast.onnx` 和 `onnxruntime`。若缺少模型，可从可信的桌面便携版复制同名文件到该位置。exam_guard 和 exam_lite 默认优先用 onnxruntime 与 scripts/weights/ink-cpu-fast.onnx（9.50 MB，INT8），也兼容旧版 ink-cpu.onnx。桌面低配预览可用 OpenVINO CPU、蓝色题卡模型 ink-cpu-color.onnx、公式模型 ink-formula.onnx 和微型模型 ink-micro.onnx。适合的小字试卷自动使用微型模型，浅色或大面积深色插图页沿用原有模型。Skill 直接生成高清成品，无需安装这些预览组件。不要将预览计时或公式抽检结果当作导出指标。彩色小图中若笔迹判断不可靠，会保留原题面。请检查每页 warnings，优先使用原始照片。处理数理试卷后，放大核对成品中的分数线、上下标、负号和插图，特别留意与手写批注重叠的题干。用户指定纯 CPU 时设置环境变量 NEUVISION_INK_BACKEND=cpu，输出后核对 report.json 中每页的 handwriting.provider 为 CPUExecutionProvider。无需独显或 PyTorch。可用 NEUVISION_CPU_MODEL 指向可信的本地 ONNX 权重。

若本地仅有旧版学生权重，exam_lite 兼容原有 PyTorch 流程。明确要求使用显卡时用 exam_accel，核对 report.json 的 device，CUDA 不可用时会回退 CPU。此模式需要 torch、safetensors 和 scripts/weights/ink-student.safetensors（18.28 MB），也可通过 NEUVISION_STUDENT_MODEL 指向可信的本地学生权重。桌面热预览耗时不适用于本命令的启动和导出，批量处理时合并为一次命令。

原版 exam 需要 torch、safetensors 和 [ExamInk-Seg 权重](https://huggingface.co/ynyg/ExamInk-Seg)。独立包在 scripts/weights/ 下优先使用 examink-fp16.safetensors，兼容 examink.safetensors。也可用环境变量 NEUVISION_EXAM_MODEL 指向已有文件。需要安装原版权重时运行 python "<skill>/scripts/fetch_examink.py"，首次下载约 205 MB，经转换校验后通常只保留 102 MB。处理照片不联网。无权重或依赖时说明原因，不把普通扫描当作空白重练卷。

只在用户要求时遮盖，先查看原图与矫正后的预览，辨认题干、答案、姓名栏与批注。无法区分时，请用户指出位置。按[页面清单说明](references/pages.md)固定裁切与留白范围，先遮盖再做 OCR。不要把未遮盖的临时预览、原片、含身份信息的文件名或文字旁路交付出去。保留用户的原文件。

## 核验后交付

v30 在输出目录生成离线核对清单 `review.html`。先看 `page_check.issues` 中有没有总页数不符等整卷问题，再用 `review_sheet.pages` 定位待复核页，`suspected_erasures` 是提示次数，`weak_ocr_lines` 是识别置信度低于 0.8 的行数。页面里可以点击局部图看该页成品。原图拍摄提示与裁切后的橙框坐标不同。错题本按 A4 页对应原题，整课讲义按时间定位。勾选仅供本次查看，不会修改文件。清单与同目录的 pages 和 PDF 配套使用，可能含批注或识别文字，只在本地复核。交付时仅选择用户需要的最终文件。

打开 `report.json` 并核对页序、方向、边界、公式、浅字、批注和留白。误裁时对该页用全图或手动四角重跑。要求搜索或提取文字时加 `--ocr`。原生 PDF 文字优先直接读取，查 `source_text_lines`。图像页查 `ocr_model`、`lines` 和 `warnings`，说明没有识别成功的页。对照原页检查公式、代码和手写内容。交付 `scan.pdf` 及所需的 `pages/*.png`、`text.txt`，说明页数和待复核处。若用户要求知识点或复习卡片，按扫描页码标记依据，区分原文和自己出的练习题。
