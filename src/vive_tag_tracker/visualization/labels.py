"""Print one metric AprilTag per device, including a one-module white border."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from ..core.config import save_json, signature, validate

CJK = "DroidSansFallback"
SIDE_TEXT = {"left": "左手", "right": "右手"}
TEXT_STRIP_MM = 10.0
STICKER_SIZE_MM = (50.0, 40.0)
PNG_PIXELS_PER_MM = 12
FONT_PATH = Path(__file__).resolve().parent.parent / "fonts" / "DroidSansFallback-subset.ttf"


def register_cjk():
    if CJK in pdfmetrics.getRegisteredFontNames():
        return
    pdfmetrics.registerFont(TTFont(CJK, str(FONT_PATH)))


def draw_text(pdf, x, y, text, size):
    """Draw one line. Chinese uses the embedded face; Latin stays in Helvetica."""
    cursor = x * mm
    for cjk, chunk in text_runs(text):
        pdf.setFont(CJK if cjk else "Helvetica", size)
        pdf.drawString(cursor, y * mm, chunk)
        cursor += pdf.stringWidth(chunk)


def text_runs(text):
    runs = []
    for char in text:
        cjk = ord(char) > 127 and char != "×"
        if runs and runs[-1][0] == cjk:
            runs[-1][1].append(char)
        else:
            runs.append([cjk, [char]])
    return [(cjk, "".join(chars)) for cjk, chars in runs]


def cells(tag_id):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.generateImageMarker(dictionary, tag_id, 8)


def content_origin(tag):
    outer = tag["black_size_m"] * 1250
    width, height = STICKER_SIZE_MM
    return (width - outer - TEXT_STRIP_MM) / 2, (height - outer) / 2


def png(tag, path):
    width, height = STICKER_SIZE_MM
    outer = tag["black_size_m"] * 1250
    offset_x, offset_y = content_origin(tag)
    scale = PNG_PIXELS_PER_MM
    image = Image.new("L", (round(width * scale), round(height * scale)), 255)
    grid = np.pad(cells(tag["id"]), 1, constant_values=255)
    code = Image.fromarray(grid).resize(
        (round(outer * scale), round(outer * scale)), Image.Resampling.NEAREST
    )
    image.paste(code, (round(offset_x * scale), round(offset_y * scale)))
    draw = ImageDraw.Draw(image)
    center = (offset_x + outer + TEXT_STRIP_MM / 2) * scale
    for text, y, size in [
        (SIDE_TEXT[tag["side"]][0], offset_y + outer * 0.58, 6),
        (str(tag["id"]), offset_y + outer * 0.35, 2.8),
    ]:
        font = (
            ImageFont.truetype(str(FONT_PATH), round(size * scale))
            if not text.isascii()
            else ImageFont.load_default(size=round(size * scale))
        )
        bounds = draw.textbbox((0, 0), text, font=font)
        x = center - (bounds[2] - bounds[0]) / 2 - bounds[0]
        top = (height - y) * scale - (bounds[3] - bounds[1]) / 2 - bounds[1]
        draw.text((round(x), round(top)), text, font=font, fill=0)
    image.save(path, dpi=(scale * 25.4, scale * 25.4))


def draw_tag(pdf, tag_id, size, x, y):
    """Draw a vector code. All arguments except ID are millimetres."""
    module = size / 8
    outer = size * 1.25
    pdf.setFillColorRGB(1, 1, 1)
    pdf.rect(x * mm, y * mm, outer * mm, outer * mm, fill=1, stroke=0)
    pdf.setFillColorRGB(0, 0, 0)
    for row, values in enumerate(cells(tag_id)):
        for col, value in enumerate(values):
            if value == 0:
                pdf.rect(
                    (x + module + col * module) * mm,
                    (y + module + (7 - row) * module) * mm,
                    module * mm,
                    module * mm,
                    fill=1,
                    stroke=0,
                )


def draw_sticker(pdf, tag, x, y, crop_marks=False):
    width, height = STICKER_SIZE_MM
    outer = tag["black_size_m"] * 1250
    offset_x, offset_y = content_origin(tag)
    draw_tag(pdf, tag["id"], tag["black_size_m"] * 1000, x + offset_x, y + offset_y)
    center = (x + offset_x + outer + TEXT_STRIP_MM / 2) * mm
    for text, cy, size in [
        (SIDE_TEXT[tag["side"]][0], offset_y + outer * 0.58, 6),
        (str(tag["id"]), offset_y + outer * 0.35, 2.8),
    ]:
        face = CJK if not text.isascii() else "Helvetica"
        pdf.setFont(face, size * mm)
        ascent, descent = pdfmetrics.getAscentDescent(face, size * mm)
        baseline = (y + cy) * mm - (ascent + descent) / 2
        pdf.drawCentredString(center, baseline, text)
    if crop_marks:
        pdf.setStrokeColorRGB(0.5, 0.5, 0.5)
        pdf.setLineWidth(0.3)
        for px, py in [(x, y), (x + width, y), (x, y + height), (x + width, y + height)]:
            sx, sy = (-1 if px == x else 1), (-1 if py == y else 1)
            pdf.line((px + sx * 0.5) * mm, py * mm, (px + sx * 2) * mm, py * mm)
            pdf.line(px * mm, (py + sy * 0.5) * mm, px * mm, (py + sy * 2) * mm)


def generate(config, output):
    """Generate two top tags. Printing does not require a calibrated camera."""
    validate(config)
    register_cjk()
    patch = np.asarray(config["device"]["top_patch_mm"])
    margin = config["device"]["edge_clearance_mm"]
    for tag in config["tags"]:
        if (
            np.any(np.asarray(STICKER_SIZE_MM) > patch + 1e-6)
            or min(content_origin(tag)) < margin - 1e-6
        ):
            raise ValueError("Sticker including side text and clearance exceeds top patch")
    output = Path(output)
    if output.exists():
        raise ValueError("Label output exists; choose an empty directory")
    output.mkdir(parents=True)
    pdf = canvas.Canvas(str(output / "labels.pdf"), pagesize=A4, invariant=1)
    pdf.setTitle("VIVE Tag Tracker - 顶部标签")
    pdf.setAuthor("VIVE Tag Tracker")
    printer = canvas.Canvas(str(output / "labels-print.pdf"), invariant=1)
    printer.setTitle("VIVE Tag Tracker - 单张贴纸")
    printer.setAuthor("VIVE Tag Tracker")
    manifest = []
    width, height = config["device"]["top_patch_mm"]
    for index, tag in enumerate(config["tags"]):
        size = tag["black_size_m"] * 1000
        outer = size * 1.25
        sticker_width, sticker_height = STICKER_SIZE_MM
        long_clearance = (width - sticker_width) / 2
        short_clearance = (height - sticker_height) / 2
        pdf.setFont("Helvetica-Bold", 20)
        pdf.drawString(20 * mm, 275 * mm, "VIVE TAG TRACKER")
        draw_text(pdf, 20, 260, f"{SIDE_TEXT[tag['side']]}设备 / 顶面 / ID {tag['id']}", 14)
        lines = [
            f"黑框边长：{size:g} mm。贴纸尺寸：{sticker_width:g} × {sticker_height:g} mm。",
            "按 100% / 实际大小打印。裁切前核对 50 mm 标尺。",
            "完整保留白边。每台设备只贴一张标签。",
        ]
        for offset, text in enumerate(lines):
            draw_text(pdf, 20, 246 - offset * 7, text, 11)
        draw_sticker(pdf, tag, 40, 175, crop_marks=True)
        draw_text(pdf, 40, 164, "沿标记裁切。打印页的上边缘朝向手指。", 10)
        draw_text(pdf, 20, 140, "贴放位置", 12)
        draw_text(pdf, 20, 130, f"居中贴在 {width:g} × {height:g} mm 的顶部平坦区域。", 10)
        draw_text(pdf, 20, 123, "平坦区域中心不是设备原点，须测量安装变换。", 10)
        pdf.setStrokeColorRGB(0.5, 0.5, 0.5)
        pdf.rect(35 * mm, 75 * mm, width * mm, height * mm, fill=0)
        pdf.rect(
            (35 + long_clearance) * mm,
            (75 + short_clearance) * mm,
            sticker_width * mm,
            sticker_height * mm,
            fill=0,
        )
        draw_text(pdf, 100, 95, f"长边两侧边距：各 {long_clearance:g} mm", 10)
        draw_text(pdf, 100, 87, f"短边两侧边距：各 {short_clearance:g} mm", 10)
        draw_text(pdf, 100, 79, "仅为轮廓示意，不是第二张标签。", 10)
        pdf.setStrokeColorRGB(0, 0, 0)
        pdf.line(25 * mm, 40 * mm, 75 * mm, 40 * mm)
        for tick in range(0, 51, 10):
            pdf.line((25 + tick) * mm, 38 * mm, (25 + tick) * mm, 42 * mm)
        draw_text(pdf, 25, 31, "此标尺量出来必须为 50 mm。", 10)
        pdf.setFont("Helvetica", 10)
        pdf.drawRightString(190 * mm, 16 * mm, f"{index + 1} / 2")
        pdf.showPage()
        filename = f"{tag['side']}_id{tag['id']}.png"
        png(tag, output / filename)
        printer.setPageSize((sticker_width * mm, sticker_height * mm))
        draw_sticker(printer, tag, 0, 0)
        printer.showPage()
        manifest.append(
            {
                "id": tag["id"],
                "side": tag["side"],
                "black_size_mm": size,
                "tag_outer_size_mm": outer,
                "sticker_size_mm": [sticker_width, sticker_height],
                "tag_outer_origin_mm": list(content_origin(tag)),
                "side_text": SIDE_TEXT[tag["side"]][0],
                "png": filename,
            }
        )
    pdf.save()
    printer.save()
    save_json(
        output / "manifest.json",
        {
            "schema_version": 2,
            "config_sha256": signature(config),
            "top_patch_mm": list(config["device"]["top_patch_mm"]),
            "minimum_content_margin_mm": config["device"]["edge_clearance_mm"],
            "tags": manifest,
            "png_pixels_per_mm": PNG_PIXELS_PER_MM,
            "print_pdf": "labels-print.pdf",
            "png_note": "Full sticker including text; set print size to sticker_size_mm without cropping",
        },
    )
    return {"output": str(output.resolve()), "pages": 2}
