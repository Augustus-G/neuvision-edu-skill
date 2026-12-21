"""Print selected question blocks on A4 without another model or external typesetter."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import pdf_check, pdf_source
from .scan_batch import _normalized, _scan_pair, _ScanPDF, _require_empty, _publish
from .scan_core import EXAM_MODES, STUDENT_MODES
from .page_review import HEAVY_REMOVAL, dark_loss
from .scan_project import validate_question_lines

WIDTH, HEIGHT = 1654, 2339  # 200 dpi. PDF page boxes are specified in points.
LEFT, RIGHT, TOP, BOTTOM = 102, WIDTH-102, 210, HEIGHT-140
BLUE = "#1D4861"
TEAL = "#166D63"


@lru_cache(maxsize=1)
def _font_file():
    for path in (Path(os.environ.get("SystemRoot","C:/Windows"))/"Fonts/msyh.ttc",
                 Path("/System/Library/Fonts/PingFang.ttc"),
                 Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if path.is_file():
            return str(path)
    return None


@lru_cache(maxsize=8)
def _font(size):
    if _font_file():
        return ImageFont.truetype(_font_file(), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _paper(page):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(canvas)
    cn = _font_file() is not None
    draw.rounded_rectangle((LEFT,80,LEFT+12,140),6,fill=TEAL)
    draw.text((LEFT+36,108),"错题重练" if cn else "Practice",font=_font(50),fill=BLUE,anchor="lm")
    for x, label in ((RIGHT-726, "姓名" if cn else "Name"), (RIGHT-340, "日期" if cn else "Date")):
        draw.text((x,120),label,font=_font(27),fill=BLUE,anchor="lm")
        draw.line((x+92,140,x+340,140),fill="#8198A6",width=2)
    draw.line((LEFT,174,RIGHT,174),fill=BLUE,width=3)
    draw.line((LEFT,HEIGHT-109,RIGHT,HEIGHT-109),fill="#AABAC3",width=2)
    draw.text((LEFT,HEIGHT-70),"NEUVision   /   PRACTICE",font=_font(22),fill=TEAL,anchor="lm")
    draw.text((RIGHT,HEIGHT-70),f"第 {page} 页" if cn else f"{page:02}",font=_font(25),fill=BLUE,anchor="rm")
    return canvas


class Layout:
    # A printed line is 8.5 mm apart. Only pair consecutive short exercises,
    # leaving diagrams, long prompts and extended responses the full width.
    LINE, HEADER, SPACE, GUTTER = 67, 52, 30, 68

    def __init__(self, pdf, answer_lines, samples=None):
        self.pdf = pdf
        self.lines = answer_lines
        self.samples = samples
        self.sheet = None
        self.y = TOP
        self.rows = []
        self.pending = None

    def flush(self):
        self._finish_short()
        if self.sheet is not None:
            if self.samples is not None:
                self.samples.write(pdf_check.snapshot(np.asarray(self.sheet), None)[0])
            self.pdf.add(self.sheet, [], lossless=True, a4=True)
            self.sheet = None
            self.y = TOP

    def _finish_short(self, partner=None):
        if self.pending is None:
            return
        first = self.pending
        self.pending = None
        self._row([first, partner] if partner else [first])

    def place(self, crop, source, box, index, answer_lines=None):
        h,w = crop.shape[:2]
        lines = self.lines if answer_lines is None else answer_lines
        # Use a common print scale for blocks from the same source resolution.
        # A narrow selection must not be magnified to the width of the sheet.
        scale = min(1.25, max(1., (RIGHT-LEFT)*(box[2]-box[0])/w), (RIGHT-LEFT)/w)
        short = (lines <= 4 and box[2]-box[0] <= .45 and w >= 2.5*h
                 and w*scale <= (RIGHT-LEFT-self.GUTTER)/2 and h*scale <= 180)
        row = dict(question=len(self.rows)+1, source_page=source, source_index=index,
                   box=box, answer_lines=lines)
        self.rows.append(row)
        if short and self.pending is None:
            # Don't retain a view of the entire source page between iterations.
            self.pending = (crop.copy(), scale, row)
        elif short:
            self._finish_short((crop, scale, row))
        else:
            self._finish_short()
            self._row([(crop, scale, row)])
        return row

    def _row(self, items):
        # Keep answer space intact. A small, uniform reduction may avoid
        # spilling the last exercise onto an otherwise empty sheet.
        gap = max(row["answer_lines"] for _, _, row in items)*self.LINE
        height = max(crop.shape[0]*scale for crop,scale,_ in items)
        capacity = BOTTOM-TOP-self.HEADER-gap-6
        available = capacity-(self.y-TOP)
        if self.sheet is not None and available < .91*min(height,capacity):
            self.flush()
            available = capacity
        factor = min(1., available/height)
        slot = max(1,round(height*factor))
        page = len(self.pdf.pages)+1
        if self.sheet is None:
            self.sheet = _paper(page)
        draw = ImageDraw.Draw(self.sheet)
        width = (RIGHT-LEFT-self.GUTTER*(len(items)-1))//len(items)
        bottom = self.y+self.HEADER+slot
        cn = _font_file() is not None
        for col,(crop,scale,row) in enumerate(items):
            left = LEFT+col*(width+self.GUTTER)
            right = left+width
            n = row["question"]
            source = row["source_page"]
            label = f"练习 {n:02}" if cn else f"Q{n:02}"
            origin = f"原卷第 {source} 页" if cn else f"Source {source}"
            draw.rounded_rectangle((left,self.y,left+124,self.y+39),7,fill="#E3F2EF")
            draw.text((left+62,self.y+18),label,fill=TEAL,font=_font(26),anchor="mm")
            draw.text((left+144,self.y+18),origin,fill="#51697A",font=_font(24),anchor="lm")
            draw.rectangle((right-111,self.y+7,right-87,self.y+31),outline=BLUE,width=2)
            draw.text((right,self.y+18),"已掌握" if cn else "Done",fill=BLUE,font=_font(24),anchor="rm")
            scale *= factor
            h,w = crop.shape[:2]
            dw,dh = max(1,round(w*scale)),max(1,round(h*scale))
            top = bottom-dh
            resized = crop if (dw,dh)==(w,h) else cv2.resize(
                crop,(dw,dh),interpolation=cv2.INTER_AREA if scale<=1 else cv2.INTER_CUBIC)
            self.sheet.paste(Image.fromarray(resized),(left,top))
            row.update(page=page, printed_xywh=[left,top,dw,dh], scale=round(scale,4))
            for j in range(1,row["answer_lines"]+1):
                y = bottom+j*self.LINE
                draw.line((left,y,right,y),fill="#BAC9D0",width=2)
        self.y = bottom+gap+self.SPACE


def _possible_answer(spec, reference, result):
    if spec.get("_heavy"):
        return True
    loss = dark_loss(reference, result)
    if loss is not None and loss > HEAVY_REMOVAL:
        return True
    h,w = reference.shape[:2]
    if spec.get("mode") not in STUDENT_MODES or max(h,w) <= 1200 or spec.get("restores"):
        return False
    # Sparse, large handwriting can survive HD cleaning while disappearing
    # at preview scale. Only recheck automatic selections on sparse pages.
    sample = cv2.cvtColor(reference[::8, ::8], cv2.COLOR_RGB2GRAY)
    if np.count_nonzero(sample < 165) > .06 * sample.size:
        return False
    from .scan_core import scan_page
    factor = 1088 / max(h,w)
    small = cv2.resize(reference, (max(1,round(w*factor)), max(1,round(h*factor))),
                       interpolation=cv2.INTER_AREA)
    # Ink colour is not reliable evidence for distinguishing blue handwritten
    # notes from cyan-printed exercise cards. Only the check uses grayscale.
    small = cv2.cvtColor(cv2.cvtColor(small,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    clean,_ = scan_page(small, mode="exam_lite", crop="none", max_edge=1088, preview=True)
    loss = dark_loss(small,clean)
    return loss is not None and loss > HEAVY_REMOVAL


def _intersects(box, other):
    x, y, r, b = box
    a, t, c, d = other
    return x < c and a < r and y < d and t < b


def export_workbook(pages, output, *, max_edge=2400, answer_lines=3, progress=None, review_sheet=False):
    """Use fixed preview coordinates for selections or detect on the corrected export."""
    from .question_detect import detect_questions
    if type(answer_lines) is not int or not 0<=answer_lines<=8:
        raise ValueError("答题行数需为 0 至 8 的整数")
    started=perf_counter()
    todo = []
    for i, page in enumerate(pages, 1):
        validate_question_lines(page)
        if page.get("question_boxes") != []:
            todo.append((i, page))
    if not todo:
        raise ValueError("请至少收录一道题")
    progress = progress or (lambda *a:None)
    output=Path(output)
    _require_empty(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    warnings=[]
    source_reviews = []
    checksums = {"workbook.pdf": []}
    with TemporaryDirectory(dir=output.parent,prefix=".workbook-") as tmp:
        stage=Path(tmp)/"workbook"
        stage.mkdir()
        samples = Path(tmp)/"references.bin"
        with (stage/"workbook.pdf").open("wb") as stream, samples.open("wb") as refs:
            pdf = _ScanPDF(stream, checksums=checksums["workbook.pdf"])
            layout = Layout(pdf,answer_lines,refs)
            for i,(number,spec) in enumerate(todo):
                progress(i/len(todo)*.92,f"正在整理原卷第 {number} 页")
                manual = "question_boxes" in spec
                if manual and spec.get("crop","auto")!="none" and spec.get("corners") is None:
                    raise ValueError("请先固定四角或设为保留全图，再使用题目选区")
                if manual and spec.get("mode")=="book":
                    raise ValueError("请先导出展平后的书页再选题")
                exam = spec.get("mode") in EXAM_MODES
                rgb,meta,reference = _scan_pair(spec,max_edge,companion=not manual,review=exam)
                h,w = rgb.shape[:2]
                warnings.extend(f"原卷第 {number} 页  {s}" for s in meta.get("warnings",[]))
                if "review" in meta:
                    source_reviews.append(dict(source_page=number, **meta["review"]))
                regions = meta.get("review", {}).get("regions", ())
                if reference is not None:
                    skip=_possible_answer(spec,reference,rgb)
                    del reference
                    if skip:
                        warnings.append(f"原卷第 {number} 页  疑似手写答题页，未自动收录。请核对原图后选题。")
                        del rgb
                        continue
                if manual:
                    boxes=spec["question_boxes"]
                else:
                    factor=min(1088/max(h,w),1.)
                    small=cv2.resize(rgb,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_AREA)
                    pred=detect_questions(small)
                    boxes=pred["boxes"]
                    warnings.extend(f"原卷第 {number} 页  {s}" for s in pred.get("warnings",[]))
                    if not boxes:
                        warnings.append(f"原卷第 {number} 页  无法可靠切分，保留整页")
                        boxes=[[0,0,1,1]]
                if not isinstance(boxes,(list,tuple)) or len(boxes)>200:
                    raise ValueError("每页题目应为不超过 200 个矩形的列表")
                overrides = spec.get("question_lines")
                for j,box in enumerate(boxes,1):
                    norm=_normalized(box,(4,))
                    x,y,r,b=norm*(w,h,w,h)
                    if min(r-x,b-y)<3:
                        raise ValueError("题目选区过小或坐标顺序不正确")
                    piece=rgb[int(y):int(np.ceil(b)),int(x):int(np.ceil(r))]
                    row = layout.place(piece,number,norm.tolist(),j,overrides[j-1] if overrides else None)
                    del piece
                    # Keep source-page coordinates so review and restore use the same geometry.
                    row["regions"] = [risk for risk in regions if _intersects(norm, risk["box"])]
                    if row["regions"]:
                        reasons = dict.fromkeys(risk["reason"] for risk in row["regions"])
                        warnings.append(f"练习第 {row['question']} 题（原卷第 {number} 页）  " + "、".join(reasons))
                    progress((i+j/len(boxes))/len(todo)*.92,f"已排入 {len(layout.rows)} 道题")
                del rgb
            if not layout.rows:
                raise ValueError("未收录题目。疑似手写答题页，请先核对原图或手动选择题目。")
            layout.flush()
            pdf.finish()
        # Compare to the layout's intended count even if the writer dropped a page.
        count = layout.rows[-1]["page"]
        audit = pdf_check.verify(pdf_source, stage, samples, checksums, count, progress)
        if audit["status"] != "ok":
            warnings.append(audit["message"])
            warnings.extend(issue["message"] for issue in audit["issues"])
        report=dict(pdf="workbook.pdf",paper="A4",answer_lines=answer_lines,pages=count,
                    count=len(layout.rows),questions=layout.rows,warnings=warnings,
                    source_reviews=source_reviews, content_check=audit,
                    review_questions=[r["question"] for r in layout.rows if r["regions"]],
                    seconds=round(perf_counter()-started,4))
        if review_sheet:
            from .review_sheet import write_sheet
            write_sheet(stage, report)
        (stage/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
        progress(1.0,"错题本已完成")
        _publish(stage, output)
    return report
