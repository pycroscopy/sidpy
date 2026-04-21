from __future__ import annotations

from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parents[2] / "beps_workflow_orchestration_slide.png"


W, H = 2400, 1350


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


FONT_TITLE = load_font(76, bold=True)
FONT_SUB = load_font(34)
FONT_BOX_TITLE = load_font(34, bold=True)
FONT_BOX_BODY = load_font(22)
FONT_STEP = load_font(28)
FONT_NOTE = load_font(22)
FONT_FOOT = load_font(34, bold=True)


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill, spacing: int = 8):
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    line_sizes = [text_size(draw, line, font) for line in lines]
    total_h = sum(h for _, h in line_sizes) + spacing * (len(lines) - 1)
    y = y0 + (y1 - y0 - total_h) / 2
    for line, (tw, th) in zip(lines, line_sizes):
        x = x0 + (x1 - x0 - tw) / 2
        draw.text((x, y), line, font=font, fill=fill)
        y += th + spacing


def rounded_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], *, fill, outline, width=3, radius=26):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], *, fill, width=7, arrow_size=24):
    draw.line([start, end], fill=fill, width=width)
    import math

    sx, sy = start
    ex, ey = end
    ang = math.atan2(ey - sy, ex - sx)
    p1 = (
        ex - arrow_size * math.cos(ang) + arrow_size * 0.55 * math.sin(ang),
        ey - arrow_size * math.sin(ang) - arrow_size * 0.55 * math.cos(ang),
    )
    p2 = (
        ex - arrow_size * math.cos(ang) - arrow_size * 0.55 * math.sin(ang),
        ey - arrow_size * math.sin(ang) + arrow_size * 0.55 * math.cos(ang),
    )
    draw.polygon([end, p1, p2], fill=fill)


def add_box(draw: ImageDraw.ImageDraw, box, title, body, *, fill, outline, title_fill="white", body_fill="white"):
    rounded_box(draw, box, fill=fill, outline=outline, width=4, radius=28)
    x0, y0, x1, y1 = box
    title_box = (x0 + 18, y0 + 14, x1 - 18, y0 + 58)
    body_box = (x0 + 18, y0 + 58, x1 - 18, y1 - 16)
    draw_centered(draw, title_box, title, FONT_BOX_TITLE, title_fill, spacing=4)
    wrapped = "\n".join(wrap(body, width=21))
    draw_centered(draw, body_box, wrapped, FONT_BOX_BODY, body_fill, spacing=5)


def main() -> None:
    img = Image.new("RGBA", (W, H), "#0b1020")
    draw = ImageDraw.Draw(img)

    # background accents
    draw.rectangle([0, 0, W, 22], fill="#24345d")
    draw.rectangle([0, H - 16, W, H], fill="#24345d")
    draw.rectangle([86, 110, 2314, 1118], outline="#32406f", width=3)

    # title
    draw_centered(draw, (0, 44, W, 132), "BEPS Workflow Orchestration", FONT_TITLE, "white", spacing=0)
    draw_centered(
        draw,
        (0, 128, W, 182),
        "A slide-style summary of the LLM / MCP calls and the sidpy BEPS workflow",
        FONT_SUB,
        "#d7dbe9",
        spacing=0,
    )

    # top lane
    y = 236
    box_w, box_h = 318, 152
    xs = [70, 455, 840, 1225, 1610, 1995]
    titles = ["User", "LLM / Goose", "MCP client", "SciFiReaders", "sidpy workflow", "Results"]
    bodies = [
        "Prompt like\n\"Fit this file\"",
        "Chooses the next\nMCP tool call",
        "Sends JSON-RPC\nover stdio",
        "read_scifireaders_file\nfile / data payload",
        "fit_beps_dataset_workflow_tool",
        "workflow_summary\n+ datasets",
    ]
    fills = ["#17213d", "#1b2b4d", "#24365f", "#2a3d65", "#36476a", "#202744"]
    outlines = ["#8ca0ff", "#8ca0ff", "#8ca0ff", "#8ca0ff", "#f4c56c", "#73e3c8"]
    for x, title, body, fill, outline in zip(xs, titles, bodies, fills, outlines):
        add_box(draw, (x, y, x + box_w, y + box_h), title, body, fill=fill, outline=outline)

    cy = y + box_h // 2
    for i in range(len(xs) - 1):
        arrow(draw, (xs[i] + box_w, cy), (xs[i + 1], cy), fill="#9f8d75", width=7, arrow_size=26)

    # central tool box
    tool_box = (250, 470, 2150, 780)
    rounded_box(draw, tool_box, fill="#121a30", outline="#f0b34d", width=4, radius=34)
    draw_centered(draw, (260, 486, 2140, 545), "Inside the sidpy BEPS tool", FONT_BOX_TITLE, "#f0c06b", spacing=0)
    steps = [
        "1. Register file as sidpy.Dataset",
        "2. Fit SHO on one selected cycle",
        "3. Project amplitude + phase with BGlib projectLoop",
        "4. Align the cycle with loop_roll_steps and scale by 1e3",
        "5. Fit BEPS loops and save sho_dataset / beps_dataset",
    ]
    for i, step in enumerate(steps):
        draw.text((310, 560 + i * 38), step, font=FONT_STEP, fill="white")

    # right callouts
    results = (1940, 465, 2280, 700)
    rounded_box(draw, results, fill="#1b2240", outline="#66d6be", width=4, radius=28)
    draw_centered(draw, (1950, 480, 2270, 522), "Workflow outputs", FONT_BOX_TITLE, "#9df1de", spacing=0)
    draw_centered(draw, (1950, 535, 2270, 570), "workflow_summary", FONT_NOTE, "white", spacing=0)
    draw_centered(draw, (1950, 575, 2270, 610), "workflow_fit_quality", FONT_NOTE, "white", spacing=0)
    draw_centered(draw, (1950, 622, 2270, 665), "sho_dataset / beps_dataset", FONT_NOTE, "#d0d8ff", spacing=0)

    note = (1940, 760, 2280, 890)
    rounded_box(draw, note, fill="#171d36", outline="#7d6fc9", width=4, radius=28)
    draw_centered(draw, (1950, 780, 2270, 820), "LLM should quote", FONT_NOTE, "#d7d8ff", spacing=0)
    draw_centered(draw, (1950, 822, 2270, 870), "workflow_fit_quality", FONT_BOX_TITLE, "white", spacing=0)
    draw_centered(draw, (1950, 872, 2270, 908), "not source R²", FONT_NOTE, "#d7d8ff", spacing=0)

    # bottom banner
    banner = (220, 1048, 2180, 1158)
    rounded_box(draw, banner, fill="#0f1530", outline="#57638b", width=3, radius=30)
    draw_centered(
        draw,
        (240, 1068, 2160, 1140),
        "The same loop roll must be used for fitting, plotting, and R². One cycle at a time.",
        FONT_FOOT,
        "#f1eadf",
        spacing=0,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
