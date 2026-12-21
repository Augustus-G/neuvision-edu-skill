"""Export reviewed layout JSON as real SVG text/geometry. Does not run OCR."""
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET


def render_svg(layout, output):
    def number(value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("SVG 坐标必须为有限数值")
        return str(value)

    def color(value):
        if not re.fullmatch(r"#[0-9a-fA-F]{6}|none", value):
            raise ValueError("颜色必须为 #RRGGBB 或 none")
        return value

    width, height = float(layout["width"]), float(layout["height"])
    if width <= 0 or height <= 0:
        raise ValueError("画布大小必须为正数")
    root = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": number(width), "height": number(height), "viewBox": f"0 0 {number(width)} {number(height)}"})
    ET.SubElement(root, "title").text = layout.get("title", "NEUVision reviewed reconstruction")
    ET.SubElement(root, "desc").text = "Reconstructed from supplied layout; not a lossless recovery of the original slide."
    ET.SubElement(root, "rect", {"width": number(width), "height": number(height), "fill": color(layout.get("background", "#ffffff"))})
    for item in layout["elements"]:
        kind = item["type"]
        if kind == "text":
            attributes = {"x": number(item["x"]), "y": number(item["y"]), "font-size": number(item.get("font_size", 24)), "font-family": "Microsoft YaHei, Noto Sans CJK SC, sans-serif", "fill": color(item.get("fill", "#17283c"))}
            ET.SubElement(root, "text", attributes).text = str(item["text"])
        elif kind == "rect":
            ET.SubElement(root, "rect", {key: number(item[key]) for key in ("x", "y", "width", "height")} | {"fill": color(item.get("fill", "#ffffff")), "stroke": color(item.get("stroke", "#17283c"))})
        elif kind == "line":
            ET.SubElement(root, "line", {key: number(item[key]) for key in ("x1", "y1", "x2", "y2")} | {"stroke": color(item.get("stroke", "#17283c")), "stroke-width": number(item.get("stroke_width", 2))})
        else:
            raise ValueError(f"尚不支持布局元素：{kind}")
    output = Path(output)
    if output.exists():
        raise ValueError("SVG 输出已存在，请使用新文件名")
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
