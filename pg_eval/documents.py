"""Synthetic document layouts and originally drawn 5x7 glyphs."""

import hashlib
import random
from pathlib import Path

# Row masks for the uppercase letters and digits used in the template.
_GLYPHS = {
    "0": (14, 17, 19, 21, 25, 17, 14), "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31), "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 16, 30, 1, 1, 30),
    "6": (14, 16, 16, 30, 17, 17, 14), "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14), "9": (14, 17, 17, 15, 1, 1, 14),
    "A": (14, 17, 17, 31, 17, 17, 17), "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (15, 16, 16, 16, 16, 16, 15), "D": (30, 17, 17, 17, 17, 17, 30),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "E": (31, 16, 16, 30, 16, 16, 31), "F": (31, 16, 16, 30, 16, 16, 16),
    "I": (14, 4, 4, 4, 4, 4, 14), "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 17, 17, 17, 17), "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14), "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13), "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30), "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14), "V": (17, 17, 17, 17, 17, 10, 4),
    "Y": (17, 17, 10, 4, 4, 4, 4), "-": (0, 0, 0, 31, 0, 0, 0),
    " ": (0, 0, 0, 0, 0, 0, 0),
}
_CITIES = ("深圳", "上海", "杭州", "长沙", "北京", "成都", "武汉", "南京")
SIZE = 256


def prepare_cjk_font(path, index=0):
    # Use a local, user-licensed CJK font and record its checksum for provenance.
    from PIL import ImageFont

    path = Path(path)
    regular = ImageFont.truetype(str(path), 16, index=index)
    small = ImageFont.truetype(str(path), 14, index=index)
    # A missing glyph usually maps to the replacement glyph. Catch common invalid fonts.
    missing = bytes(regular.getmask("\u0378"))
    required = set("发票开票城市订单批次记录项目数量金额" + "".join(_CITIES))
    if any(bytes(regular.getmask(glyph)) == missing for glyph in required):
        raise ValueError("The selected CJK font face is missing one or more required glyphs")
    return regular, small, {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "index": index}


class _Page:
    def __init__(self, scanner_seed):
        self.pixels = bytearray(248 if scanner_seed is None else 237 for _ in range(SIZE**2 * 3))
        self.hard = scanner_seed is not None
        if self.hard:
            rng = random.Random(scanner_seed)
            for _ in range(2200):
                x, y = rng.randrange(SIZE), rng.randrange(SIZE)
                self.pixel(x, y, rng.randrange(175, 233))

    def pixel(self, x, y, shade):
        if 0 <= x < SIZE and 0 <= y < SIZE:
            offset = (y * SIZE + x) * 3
            self.pixels[offset : offset + 3] = bytes((shade,)) * 3

    def rect(self, x, y, w, h, shade):
        for j in range(y, y + h):
            for i in range(x, x + w):
                self.pixel(i, j, shade)

    def text(self, x, y, value, scale=2):
        for index, glyph in enumerate(value):
            for gy, line in enumerate(_GLYPHS[glyph]):
                for gx in range(5):
                    if line & (1 << (4 - gx)):
                        self.rect(x + (6 * index + gx) * scale, y + gy * scale, scale, scale, 53 if self.hard else 27)

    def cjk(self, x, y, value, fonts, *, small=False):
        from PIL import Image, ImageDraw

        canvas = Image.frombytes("RGB", (SIZE, SIZE), bytes(self.pixels))
        ImageDraw.Draw(canvas).text((x, y), value, font=fonts[1 if small else 0], fill=(48, 48, 48))
        self.pixels = bytearray(canvas.tobytes())


def build_documents(rng, family, level, png_bytes, fonts=None):
    hard = level == "hard"
    scanner_seed = rng.randrange(2**32) if hard else None
    x = rng.randrange(16, 25)
    order = f"{rng.randrange(100000, 1000000)}"
    batch = f"{rng.randrange(100000, 1000000)}"
    cjk = fonts is not None
    if family == "ocr":
        if cjk:
            before, after = rng.sample(_CITIES, 2)
            prompt = "请读取发票上的开票城市。只输出城市名称。"
        else:
            before, after = rng.sample(range(10000, 100000), 2)
            before, after = str(before), str(after)
            prompt = "Read the invoice field CODE. Return only its five digits."

        def render(value):
            page = _Page(scanner_seed)
            if cjk:
                page.cjk(x, 28, "发票", fonts)
                page.cjk(x, 78, f"订单 {order}", fonts)
                page.cjk(x, 114 if not hard else 145, f"开票城市 {value}", fonts)
                page.cjk(x, 172 if not hard else 109, f"批次 {batch}", fonts)
            else:
                page.text(x, 28, "INVOICE", 3)
                page.text(x, 81, f"ORDER {order}", 2)
                page.text(x, 125 if not hard else 155, f"CODE {value}", 2)
                page.text(x, 173 if not hard else 111, f"BATCH {batch}", 2)
            return png_bytes(page.pixels)

        return render(before), render(after), prompt, before, after

    # Row and column order vary across examples. Changing the answer column
    # for only one row keeps a paired control for layout and neighboring values.
    labels = rng.sample(list("ABCDEF"), 5 if hard else 3)
    target = rng.choice(labels)
    quantities = rng.sample(range(10, 100), len(labels))
    values = rng.sample(range(100, 1000), len(labels))
    before = values[labels.index(target)]
    after = rng.choice([number for number in range(100, 1000) if number not in values])
    other_columns = ["amount", "qty"]
    rng.shuffle(other_columns)
    columns = ["item", *other_columns]
    prompt = (
        f"读取表格中项目 {target} 对应的金额。只输出一个整数。"
        if cjk else f"Read the AMOUNT cell for item {target}. Return one integer."
    )

    def render(value):
        page = _Page(scanner_seed)
        if cjk:
            page.cjk(x, 17, f"记录 {order}", fonts)
        else:
            page.text(x, 23, f"RECORD {order}", 2)
        widths = (50, 63, 75)
        table_w, span = sum(widths), 25
        for row in range(len(labels) + 2):
            page.rect(x, 55 + row * span, table_w + 1, 1, 120)
        for col in range(4):
            page.rect(x + sum(widths[:col]), 55, 1, (len(labels) + 1) * span, 120)
        for col, field in enumerate(columns):
            start = x + sum(widths[:col]) + 5
            if cjk:
                page.cjk(start, 57, {"item": "项目", "amount": "金额", "qty": "数量"}[field], fonts, small=True)
            else:
                page.text(start, 63, field.upper(), 1)
            for row, label in enumerate(labels):
                cell = {
                    "item": label,
                    "amount": value if label == target else values[row],
                    "qty": quantities[row],
                }[field]
                page.text(start, 61 + (row + 1) * span, str(cell), 2)
        return png_bytes(page.pixels)

    return render(before), render(after), prompt, before, after
