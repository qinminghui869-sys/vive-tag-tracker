"""Print one metric AprilTag per device, including a one-module white border."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from .config import save_json, signature, validate


def cells(tag_id):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.generateImageMarker(dictionary, tag_id, 8)


def png(tag_id, path):
    grid = np.pad(cells(tag_id), 1, constant_values=255)
    Image.fromarray(np.repeat(np.repeat(grid, 100, axis=0), 100, axis=1)).save(path)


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
    pdf.setStrokeColorRGB(0.5, 0.5, 0.5)
    pdf.setLineWidth(0.3)
    for px, py in [(x, y), (x + outer, y), (x, y + outer), (x + outer, y + outer)]:
        sx = -1 if px == x else 1
        sy = -1 if py == y else 1
        pdf.line((px + sx * 0.5) * mm, py * mm, (px + sx * 2) * mm, py * mm)
        pdf.line(px * mm, (py + sy * 0.5) * mm, px * mm, (py + sy * 2) * mm)


def generate(config, output):
    """Generate two top tags. Printing does not require a calibrated camera."""
    validate(config)
    output = Path(output)
    if output.exists():
        raise ValueError("Label output exists; choose an empty directory")
    output.mkdir(parents=True)
    pdf = canvas.Canvas(str(output / "labels.pdf"), pagesize=A4, invariant=1)
    pdf.setTitle("VIVE Tag Tracker - Top Labels")
    pdf.setAuthor("VIVE Tag Tracker")
    manifest = []
    width, height = config["device"]["top_patch_mm"]
    for index, tag in enumerate(config["tags"]):
        size = tag["black_size_m"] * 1000
        outer = size * 1.25
        pdf.setFont("Helvetica-Bold", 20)
        pdf.drawString(20 * mm, 275 * mm, "VIVE TAG TRACKER")
        pdf.setFont("Helvetica-Bold", 14)
        pdf.drawString(20 * mm, 260 * mm, f"{tag['side'].upper()} DEVICE / TOP / ID {tag['id']}")
        pdf.setFont("Helvetica", 11)
        lines = [
            f"Black square: {size:g} mm. Cut square including white border: {outer:g} mm.",
            "Print at 100% / actual size. Check the 50 mm ruler before cutting.",
            "Keep the full white border. Mount one label per device.",
        ]
        for offset, text in enumerate(lines):
            pdf.drawString(20 * mm, (246 - offset * 7) * mm, text)
        draw_tag(pdf, tag["id"], size, 40, 175)
        pdf.setFont("Helvetica", 10)
        pdf.drawString(
            40 * mm, 164 * mm, "Cut at the marks. Mount the printed top edge toward the fingers."
        )
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(20 * mm, 140 * mm, "PLACEMENT")
        pdf.setFont("Helvetica", 10)
        pdf.drawString(
            20 * mm, 130 * mm, f"Centre on the {width:g} x {height:g} mm flat top patch."
        )
        pdf.drawString(
            20 * mm,
            123 * mm,
            "The patch centre is not the device origin; measure the mounting transform.",
        )
        pdf.setStrokeColorRGB(0.5, 0.5, 0.5)
        pdf.rect(35 * mm, 75 * mm, width * mm, height * mm, fill=0)
        pdf.rect(
            (35 + (width - outer) / 2) * mm,
            (75 + (height - outer) / 2) * mm,
            outer * mm,
            outer * mm,
            fill=0,
        )
        pdf.drawString(100 * mm, 95 * mm, f"Long-edge clearance: {(width - outer) / 2:g} mm each")
        pdf.drawString(100 * mm, 87 * mm, f"Short-edge clearance: {(height - outer) / 2:g} mm each")
        pdf.drawString(100 * mm, 79 * mm, "Outline guide only; not a second tag.")
        pdf.setStrokeColorRGB(0, 0, 0)
        pdf.line(25 * mm, 40 * mm, 75 * mm, 40 * mm)
        for tick in range(0, 51, 10):
            pdf.line((25 + tick) * mm, 38 * mm, (25 + tick) * mm, 42 * mm)
        pdf.drawString(25 * mm, 31 * mm, "This ruler must measure 50 mm.")
        pdf.drawRightString(190 * mm, 16 * mm, f"{index + 1} / 2")
        pdf.showPage()
        filename = f"{tag['side']}_id{tag['id']}.png"
        png(tag["id"], output / filename)
        manifest.append(
            {
                "id": tag["id"],
                "side": tag["side"],
                "black_size_mm": size,
                "cut_size_mm": outer,
                "png": filename,
            }
        )
    pdf.save()
    save_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "config_sha256": signature(config),
            "top_patch_mm": list(config["device"]["top_patch_mm"]),
            "minimum_edge_clearance_mm": config["device"]["edge_clearance_mm"],
            "tags": manifest,
            "png_note": "1000 px includes the white border; use the PDF for physical print scale",
        },
    )
    return {"output": str(output.resolve()), "pages": 2}
