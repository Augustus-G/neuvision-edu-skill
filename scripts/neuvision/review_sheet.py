"""Local review index. Link only published pages, never inputs or private references."""
from html import escape
from math import isfinite


def _crop(box, size):
    """Frame a flagged region on the sanitized output with its surrounding context."""
    x, y, r, b = box
    w, h = size
    if not (0 <= x < r <= 1 and 0 <= y < b <= 1 and min(w, h) > 0):
        return ""
    width = min(w, max(270, (r-x)*w*1.45, (b-y)*h*4))
    height = min(h, max(width/4, (b-y)*h*1.5))
    left = min(w-width, max(0, (x+r)*w/2-width/2))
    top = min(h-height, max(0, (y+b)*h/2-height/2))
    return (f'--aspect:{width/height:.5f};--w:{w/width:.4%};--left:{-left/width:.4%};--top:{-top/height:.4%};'
            f'--x:{(x*w-left)/width:.4%};--y:{(y*h-top)/height:.4%};'
            f'--r:{(r-x)*w/width:.4%};--b:{(b-y)*h/height:.4%}')


def _ocr_flags(row):
    w, h = row["output_size_wh"]
    for line in row.get("lines", ()):
        confidence = line.get("confidence")
        if confidence is None or not isfinite(confidence) or confidence >= .8 or not line.get("box"):
            continue
        xs, ys = zip(*line["box"])
        box = [max(0, min(xs)/w), max(0, min(ys)/h), min(1, max(xs)/w), min(1, max(ys)/h)]
        yield dict(box=box, reason="OCR 置信度偏低，核对识别文字", text=line["text"])


def _scan(row, report, timing):
    n = row["page"]
    source = f"pages/{n:03d}.png"
    review = row.get("review", {})
    marks = list(review.get("regions", ()))
    weak = list(_ocr_flags(row))
    notes = []
    context = []
    if timing:
        minutes, seconds = divmod(int(timing["captured_s"]), 60)
        context.append(f"录像 {minutes:02d}:{seconds:02d} · 采用 {timing['accepted_frames']} 帧")
        if "projection" in timing:
            context.append("已校正投影亮度" if timing["projection"]["applied"] else
                           "仅校正四角" if timing.get("screen_corners") else "保留全幅")
    if row.get("pdf_page"):
        context.append(f"原 PDF 第 {row['pdf_page']} 页")
    if report.get("ocr_requested"):
        count = row.get("source_text_lines") or len(row.get("lines", ()))
        if count:
            context.append(("原文字层" if row.get("source_text_lines") else "识别文字") + f" {count} 行")
        else:
            notes.append("没有可检索的文字，请查看图像。")
    hand = row.get("handwriting", {})
    if hand.get("detail_pass") == "cuda":
        context.append("显卡已复查")
    elif hand.get("detail_pass") in ("fallback", "unavailable"):
        notes.append("显卡未完成复查，已保留基础结果。请核对作答框和公式。")
    if hand.get("applied") is False:
        notes.append("本页未去手写，请检查是否仍有答案。")
    if row.get("fingers", {}).get("review"):
        notes.append("请检查页边遮挡，手指压住文字时建议重拍。")
    if row.get("assistance", {}).get("applied") is False:
        notes.append("未采用参考图，请核对反光或重叠笔画。")
    if review.get("integrity", {}).get("status") == "low_detail":
        notes.append("本页细节较少，请放大核对。")
    notes.extend(review.get("quality", {}).get("warnings", ()))
    extra = review.get("secondary", [])
    def flag(item):
        style = _crop(item["box"], row["output_size_wh"])
        text = f'<p>识别为“{escape(item["text"])}”</p>' if "text" in item else ""
        picture = (f'<a class="crop" href="{source}" style="{style}"><img loading="lazy" '
                   f'src="{source}" alt="第 {n} 页处理结果"><i></i></a>') if style else ""
        return f'<div class="mark">{escape(item["reason"])}{picture}{text}</div>'
    body = "".join(flag(item) for item in marks+weak)
    if extra:
        body += (f'<details><summary>另有 {len(extra)} 处备查</summary>'
                 + "".join(flag(item) for item in extra) + "</details>")
    return source, context, notes, body, len(marks), len(weak)


def write_sheet(folder, report, video=None):
    workbook = report["pdf"] == "workbook.pdf"
    pdf = "workbook.pdf" if workbook else "scan.pdf"
    title = "错题本" if workbook else "课堂讲义" if video else "扫描件"
    count = report["pages"] if workbook else len(report["pages"])
    audit = report.get("content_check", {})
    timing = {i["page"]: i for i in (video or {}).get("times", ())}
    notices = [audit["message"]] if audit.get("message") else []
    by_page = {}
    for item in report.get("page_check", {}).get("issues", ()):
        if not item.get("pages"):
            notices.append(item["message"])
        for n in item.get("pages", ()):
            by_page.setdefault(n, []).append(item["message"])
    for item in audit.get("issues", ()):
        if 1 <= item["page"] <= count:
            by_page.setdefault(item["page"], []).append(item["message"])
        else:
            notices.append(item["message"])
    if report.get("submission"):
        notices.append(report["submission"]["message"])
    if report.get("companion_pdf"):
        notices.append("teaching.pdf 保留作答。主卷 scan.pdf 只对指定试卷页去手写，发送前请检查是否还有答案。")
    if video:
        notices.extend(video.get("warnings", ()))
        if "accepted_frames" in video:
            notices.append(f'单页采用 {video["accepted_frames"]} 帧，投影校正'
                           + ("已应用。" if video.get("projection", {}).get("applied") else "未应用。"))
    questions = {}
    for q in report.get("questions", ()):
        questions.setdefault(q["page"], []).append(q)
    if workbook:
        notices.extend(w for w in report["warnings"] if "未自动收录" in w or "无法可靠切分" in w)
    focus, normal = [], []
    summary = dict(file="review.html", pages=[], suspected_erasures=0, weak_ocr_lines=0)
    for n in range(1, count+1):
        if workbook:
            source = f"workbook.pdf#page={n}"
            context, notes, body = [], [], ""
            erase = weak = 0
            for q in questions.get(n, ()):
                label = f"练习 {q['question']} · 原卷第 {q['source_page']} 页"
                reasons = list(dict.fromkeys(spot["reason"] for spot in q["regions"]))
                erase += len(q["regions"])
                if reasons:
                    notes.append(label + "，" + "、".join(reasons))
                else:
                    context.append(label)
        else:
            source, context, notes, body, erase, weak = _scan(report["pages"][n-1], report, timing.get(n))
        notes.extend(by_page.get(n, ()))
        summary["suspected_erasures"] += erase
        summary["weak_ocr_lines"] += weak
        urgent = bool(notes or erase or weak)
        if urgent:
            summary["pages"].append(n)
        hint = " · ".join(context)
        messages = "".join(f"<p>{escape(s)}</p>" for s in dict.fromkeys(notes))
        (focus if urgent else normal).append(
            f'<article><div class="row"><a href="{source}">第 {n} 页</a>'
            f'<label><input type="checkbox" autocomplete="off"> 已核对</label></div>'
            f'<small>{escape(hint)}</small>{messages}{body}</article>')
    optional = (f'<details><summary>其他 {len(normal)} 页</summary>{"".join(normal)}</details>'
                if normal and focus else "".join(normal))
    status = f"{len(focus)} 页待核对" if focus else "请核对成品"
    messages = "".join(f"<p>{escape(s)}</p>" for s in dict.fromkeys(notices))
    counts = []
    if summary["suspected_erasures"]:
        counts.append(f'疑似误擦 {summary["suspected_erasures"]} 处')
    if summary["weak_ocr_lines"]:
        counts.append(f'OCR 待核对 {summary["weak_ocr_lines"]} 行')
    if counts:
        messages = "<strong>" + "　·　".join(counts) + "</strong>" + messages
    subtitle = ("点页码查看排版，逐题核对题干、附图和作答空间。" if workbook else
                "点页码或局部图查看整页。橙框提示需要复核的位置，不代表已确认的错误。")
    text = (_HEAD + f'<header>NEUVision　/　{title}　·　{count} 页</header>'
            f'<h1>{status}</h1><p>{subtitle}</p><small>勾选仅供本次查看，关闭后不保存。请勿把清单作为作业提交。</small>'
            f'<section><a href="{pdf}">打开{title} PDF</a>{messages}</section>'
            + "".join(focus) + optional + "</main></html>")
    (folder / summary["file"]).write_text(text, encoding="utf-8")
    report["review_sheet"] = summary


_HEAD = """<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; base-uri 'none'">
<title>核对清单 · NEUVision</title><style>
*{box-sizing:border-box}body{margin:0;color:#1c1c1e;background:#f6f6f8;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:760px;padding:36px 20px 10vh;margin:auto}h1{margin:.45em 0 0;letter-spacing:-.04em;font-size:2.2rem}
a{color:#065fba;text-decoration:none;font-weight:600}a:hover{text-decoration:underline}header,small{color:#565b63}
p{margin:.4em 0;overflow-wrap:anywhere}section,article{padding:20px 0;border-bottom:1px solid #d8dae0}
.row{display:flex;align-items:center;justify-content:space-between}.row a{font-size:1.25rem}
label,summary{cursor:pointer}summary{color:#075da9;padding:12px 0}input{width:17px;height:17px;vertical-align:middle}
article:has(input:checked) .mark{display:none}article:has(input:checked) label{color:#207246}
.mark{margin:14px 0 6px}.crop{display:block;position:relative;overflow:hidden;aspect-ratio:var(--aspect);margin-top:8px;background:#fff}
.crop img,.crop i{position:absolute}.crop img{width:var(--w);left:var(--left);top:var(--top)}
.crop i{left:var(--x);top:var(--y);width:var(--r);height:var(--b);outline:2px solid #cb5d06;outline-offset:3px}
.crop:hover i,.crop:focus i{visibility:hidden}</style><main>"""
