# 页面清单

将 JSON 数组写在工作目录中，按输出页序排列。文件路径相对清单目录，或使用执行环境内的绝对路径。仅引用用户交给本任务的素材，勿直接执行来源不明的清单。以下坐标只演示格式，需要按实际照片重新确定。

通过 `--manifest` 打开 .neuscan 草稿时，v30 默认沿用草稿的导出长边和答题行数。可用 `--max-edge` 和 `--answer-lines` 单独覆盖。需要提交副本、讲评版或 OCR 时仍需显式选择对应参数。

## PDF 与照片混排

每个 PDF 条目必须用 `pdf_page` 指定一个从 1 开始的整数页码。按清单顺序生成新文件，省略不要的页即可删除，重复条目即可复用。清单不能与 `--pdf-pages` 同用。字段区分大小写，留白用 `masks`，遇到未知或重复的字段会停止导出。`fingers` 使用 JSON 布尔值 `true` 或 `false`，不加引号。PDF 默认 `mode=original` 和 `crop=none`，可单独旋转。导出后核对 `report.json` 的 `pdf_page`、`pdf_native` 和 `rotation`。

```json
[
  {"path":"讲义.pdf","pdf_page":3,"rotation":90},
  {"path":"补充讲义.jpg","mode":"color","fingers":true},
  {"path":"讲义.pdf","pdf_page":1,"text_edits":[{"box":[0.1,0.06,0.55,0.1],"text":"课堂练习"}]},
  {"path":"练习.pdf","pdf_page":2,"masks":[[0.08,0.02,0.52,0.07]]}
]
```

`text_edits` 在指定矩形内用白底覆盖旧内容并写入单行文字，每次最多 200 字。中文需要本机字体。选区用下文 `masks` 相同的坐标与裁切规则。留白最后执行，和换字重叠的部分会被遮住。涉及留白、换字或改变像素时，输出页重新渲染，不沿用源文字层。核对 `replaced_lines`、最终页面以及检索结果。此功能不能对原 PDF 段落重新排版。

逐页设置 `"fingers":true` 或 `false` 可覆盖命令行的默认选择，对 `book`、`color`、`gray`、`bw` 和试卷模式生效。`fingers.regions` 记录了清理与需复核的候选框。书页沿原图估计的曲面展平，不能直接把这些框当作展平后的留白坐标。试卷先从原图识别手写，再合入清理后的空白页边。

## 逐页指定同页补拍或空白卷

```json
[
  {"path":"讲义.jpg","glare_photos":["换角度一.jpg","换角度二.jpg"]},
  {"path":"数学第二页.jpg","mode":"exam_guard","blank":"原卷.pdf","blank_page":2},
  {"path":"数学第三页.jpg","mode":"exam_guard","blank":"原卷第三页.png"}
]
```

每页可以不加参考文件。主图是照片时可用 `glare_photos` 列出同一页、内容未改动的 1 至 3 张补拍照片。试卷模式可用 `blank` 指向同版空白页，只有空白 PDF 需要 `blank_page`。参考文件路径也相对清单目录。不要同时使用两种参考方式。主图旋转后请确保与参考照方向一致。报告中 `assistance.regions[].box` 为归一化矩形，补拍以旋转后、裁切前的主图为准，`source` 从 1 开始指向补拍顺序。空白卷核对以校正后的页面为准。辅助处理后仍会应用手动还原、改字和留白。请复核最终成品。

## 照片、试卷与书页

```json
[
  {"path":"试卷.jpg", "mode":"exam"},
  {"path":"课本.jpg", "mode":"book"},
  {"path":"手机卷.jpg", "mode":"exam_lite", "crop":"none", "restores":[[0.2,0.35,0.4,0.39]], "masks":[[0.1,0.02,0.4,0.07]]},
  {"path":"a.jpg", "mode":"color", "rotation":0, "crop":"none", "masks":[[0.11,0.04,0.43,0.09]]},
  {"path":"b.jpg", "mode":"gray", "corners":[[0.04,0.06],[0.53,0.06],[0.51,0.95],[0.02,0.94]]},
  {"path":"b.jpg", "mode":"gray", "corners":[[0.53,0.06],[0.96,0.04],[0.97,0.96],[0.51,0.95]]}
]
```

```text
python "<skill>/scripts/teach.py" scan --manifest "pages.json" --output-dir "practice"
```

前两页可直接整页处理，不需要任何坐标。book 自动尝试分侧展平，输出一张图，不能与 masks 同页启用。先按 EXIF 正向读取，再顺时针转 rotation 度（90 的整数倍）。corners 是旋转后原图上的四角，横纵分别除以宽减一和高减一。需要左右两页分别导出时，可让同一张照片出现两次，分别指定左右四角。

试卷模式允许用 restores 从校正后的彩色页还原误擦内容。与 masks 使用同一套坐标，需明确四角或设置 crop 为 none。贴着误擦的公式或图形框选，框内手写内容也会一起回来。留白区域始终优先。需要双份时给上面的命令加 `--companion`，两份都保留 masks。

使用 `--workbook` 时，省略 question_boxes 会尝试自动切题，未能分题时保留整页并提示。疑似纯手写答题页可能被自动跳过，需核对 warnings。指定空列表明确跳过此页。非空列表按顺序收录，坐标与 masks 一致，必须固定四角或用 crop 为 none。对展平后的书页先导出，再用 original 导入选题。逐题设置用 `question_lines`，长度、顺序须与 `question_boxes` 相同。每题可填 0 至 8 的整数，或填 null 跟随整卷默认值。只填 0 表示该题不留答题行。自动切题采用默认值。下例第一题不留行，第二题留六行，跳过第二页。

```json
[
  {"path":"01.jpg","mode":"exam_guard","crop":"none","question_lines":[0,6],"question_boxes":[[0.08,0.13,0.92,0.30],[0.08,0.62,0.92,0.89]]},
  {"path":"02.jpg","question_boxes":[]}
]
```

留白用矫正**结果**中的矩形 masks，格式为左上 x、左上 y、右下 x、右下 y，分别除以结果的宽、高。必须提供明确的 corners 或 crop 为 none。可先不留白导出预览，取其 report.json 中对应页的 corners_normalized 作为 corners。切勿在留白后单独修改裁切或旋转，须重算矩形。最终检查 PNG 和 OCR 检索层，留白是手动选区，不能保证自动识别了所有姓名或答案。
