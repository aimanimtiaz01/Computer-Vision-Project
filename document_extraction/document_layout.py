

"""
AMIS - Local Document Layout Recognition

PaddleOCR PP-StructureV3 + Tesseract fallback.

Features:
- CPU inference with MKL-DNN disabled
- Local document OCR
- OCR bounding boxes
- Structured table extraction
- Safe handling of PaddleOCR NumPy results
- Tesseract fallback if PaddleOCR fails

No cloud AI services are used.
"""

import os
import threading
import time

# Set before PaddlePaddle is imported.
# Helps avoid oneDNN-related execution issues.
os.environ["FLAGS_use_mkldnn"] = "0"

import re
from html.parser import HTMLParser

import numpy as np
import pytesseract
from pytesseract import Output

# Default mode is intentionally lightweight. PP-StructureV3 can take a long
# time on CPU and a frozen inference call cannot be rescued by try/except.
# Re-enable it explicitly in PowerShell with: $env:AMIS_USE_PADDLE_LAYOUT="1"
AMIS_USE_PADDLE_LAYOUT = os.getenv("AMIS_USE_PADDLE_LAYOUT", "0").strip().lower() in (
    "1", "true", "yes", "on"
)


def _log(message):
    print(f"[AMIS layout] {message}", flush=True)


# ============================================================
# TESSERACT CONFIGURATION
# ============================================================

TESSERACT_EXE = os.getenv(
    "TESSERACT_EXE",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if os.path.isfile(TESSERACT_EXE):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE


# ============================================================
# TEXT HELPERS
# ============================================================

def tidy(value):
    if value is None:
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value)
    ).strip()


def as_list(value):
    """
    Convert lists and NumPy arrays safely.

    Avoid:
        array_value or []

    because NumPy arrays do not support that
    kind of boolean comparison.
    """

    if value is None:
        return []

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (list, tuple)):
        return list(value)

    return []


# ============================================================
# HTML TABLE PARSER
# ============================================================

class HTMLTableParser(HTMLParser):

    def __init__(self):
        super().__init__()

        self.rows = []
        self.current_row = None
        self.current_cell = None

    def handle_starttag(self, tag, attrs):

        tag = tag.lower()

        if tag == "tr":
            self.current_row = []

        elif tag in ("td", "th"):
            if self.current_row is not None:
                self.current_cell = []

    def handle_data(self, data):

        if self.current_cell is not None:
            self.current_cell.append(data)

    def handle_endtag(self, tag):

        tag = tag.lower()

        if tag in ("td", "th"):

            if (
                self.current_cell is not None
                and self.current_row is not None
            ):
                value = tidy(
                    " ".join(self.current_cell)
                )

                self.current_row.append(value)

            self.current_cell = None

        elif tag == "tr":

            if self.current_row is not None:

                if any(self.current_row):
                    self.rows.append(
                        self.current_row
                    )

                self.current_row = None


def html_rows(html):

    if not html:
        return []

    parser = HTMLTableParser()

    try:
        parser.feed(str(html))
        parser.close()

        return parser.rows

    except Exception as error:
        print(
            "HTML table parsing warning:",
            str(error)[:150]
        )

        return []


# ============================================================
# BOUNDING BOX NORMALIZATION
# ============================================================

def normalize_box(box):
    """
    Accept:
    [x1, y1, x2, y2]

    Or a polygon:
    [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    """

    if box is None:
        return None

    try:
        array = np.asarray(
            box,
            dtype=float
        )

        if array.size == 0:
            return None

        if array.ndim == 1 and array.size == 4:

            x1, y1, x2, y2 = array.tolist()

        elif array.size >= 8 and array.size % 2 == 0:

            points = array.reshape(-1, 2)

            x1 = float(points[:, 0].min())
            y1 = float(points[:, 1].min())

            x2 = float(points[:, 0].max())
            y2 = float(points[:, 1].max())

        else:
            return None

        values = np.array(
            [x1, y1, x2, y2],
            dtype=float
        )

        if not np.isfinite(values).all():
            return None

        x1, x2 = sorted([x1, x2])
        y1, y2 = sorted([y1, y2])

        return {
            "x1": int(round(x1)),
            "y1": int(round(y1)),
            "x2": int(round(x2)),
            "y2": int(round(y2))
        }

    except (
        ValueError,
        TypeError,
        IndexError
    ):
        return None


def make_item(text, box, confidence=None):

    text = tidy(text)

    coordinates = normalize_box(box)

    if not text or coordinates is None:
        return None

    item = {
        "text": text,
        **coordinates
    }

    if confidence is not None:

        try:
            item["confidence"] = float(
                confidence
            )

        except (ValueError, TypeError):
            pass

    return item


# ============================================================
# TESSERACT OCR
# ============================================================

def tesseract_layout(image):
    """
    Local Tesseract OCR using two PSM modes.

    Returns line-level bounding boxes.
    """

    items = []
    scores = []

    for psm in (6, 11):

        try:

            output = pytesseract.image_to_data(
                image,
                lang="eng",
                config=f"--oem 3 --psm {psm}",
                output_type=Output.DICT
            )

        except Exception as error:

            print(
                f"Tesseract PSM {psm} warning:",
                str(error)[:150]
            )

            continue

        groups = {}

        total_words = len(
            output.get("text", [])
        )

        for i in range(total_words):

            word = tidy(
                output["text"][i]
            )

            if not word:
                continue

            x = int(output["left"][i])
            y = int(output["top"][i])

            w = int(output["width"][i])
            h = int(output["height"][i])

            try:
                score = float(
                    output["conf"][i]
                )

            except (TypeError, ValueError):
                score = -1

            if score >= 0:
                scores.append(score)

            key = (
                psm,
                output["block_num"][i],
                output["par_num"][i],
                output["line_num"][i]
            )

            groups.setdefault(
                key,
                []
            ).append(
                (word, x, y, x + w, y + h)
            )

        for group in groups.values():

            group.sort(
                key=lambda value: value[1]
            )

            text = " ".join(
                item[0]
                for item in group
            )

            item = make_item(
                text,
                [
                    min(v[1] for v in group),
                    min(v[2] for v in group),
                    max(v[3] for v in group),
                    max(v[4] for v in group)
                ]
            )

            if item:
                items.append(item)

    confidence = (
        float(np.mean(scores))
        if scores else 0.0
    )

    return {
        "lines": items,
        "words": [],
        "tables": [],
        "confidence": confidence,
        "engine": "Tesseract"
    }


# ============================================================
# PADDLEOCR MODEL INITIALIZATION
# ============================================================

_MODEL = None
_MODEL_ERROR = None
_PADDLE_DISABLED = False
_MODEL_LOCK = threading.Lock()
_PREDICT_LOCK = threading.Lock()


def get_paddle_model():
    """Build the PP-StructureV3 model once, even with Streamlit reruns."""
    global _MODEL, _MODEL_ERROR

    if _MODEL is not None:
        return _MODEL
    if _MODEL_ERROR is not None:
        raise RuntimeError(_MODEL_ERROR)

    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        if _MODEL_ERROR is not None:
            raise RuntimeError(_MODEL_ERROR)
        try:
            from paddleocr import PPStructureV3
            _log("Initializing optional PaddleOCR PP-StructureV3 on CPU...")
            _MODEL = PPStructureV3(
                device="cpu",
                enable_mkldnn=False,
                enable_hpi=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_table_recognition=True,
                use_formula_recognition=False,
                use_seal_recognition=False,
            )
            _log("PaddleOCR model initialized.")
        except Exception as exc:
            _MODEL_ERROR = str(exc)
            _log(f"PaddleOCR initialization failed: {_MODEL_ERROR[:250]}")
            raise
    return _MODEL


# ============================================================
# PADDLEOCR OUTPUT EXTRACTION
# ============================================================

def paddle_layout(image):
    """
    Run PP-StructureV3 and extract:

    - OCR lines
    - OCR coordinates
    - OCR confidence
    - HTML table rows
    """

    model = get_paddle_model()

    items = []
    tables = []
    scores = []

    predictions = model.predict(
        input=image
    )

    for prediction in predictions:

        data = prediction.json

        if callable(data):
            data = data()

        if not isinstance(data, dict):
            continue

        data = data.get("res", data)

        if not isinstance(data, dict):
            continue

        # ----------------------------------------
        # OCR TEXT + COORDINATES
        # ----------------------------------------

        ocr = data.get(
            "overall_ocr_res"
        )

        if not isinstance(ocr, dict):
            ocr = {}

        texts = as_list(
            ocr.get("rec_texts")
        )

        boxes = as_list(
            ocr.get("rec_boxes")
        )

        if not boxes:

            boxes = as_list(
                ocr.get("rec_polys")
            )

        confidence_values = as_list(
            ocr.get("rec_scores")
        )

        for index, text in enumerate(texts):

            if index >= len(boxes):
                break

            confidence = None

            if index < len(confidence_values):

                try:
                    confidence = (
                        float(
                            confidence_values[index]
                        ) * 100.0
                    )

                except (TypeError, ValueError):
                    confidence = None

            item = make_item(
                text,
                boxes[index],
                confidence
            )

            if item:
                items.append(item)

            if confidence is not None:
                scores.append(confidence)

        # ----------------------------------------
        # RECOGNIZED TABLES
        # ----------------------------------------

        table_results = as_list(
            data.get("table_res_list")
        )

        for table in table_results:

            if not isinstance(table, dict):
                continue

            html = table.get(
                "pred_html",
                ""
            )

            rows = html_rows(html)

            if rows:
                tables.append(rows)

        # ----------------------------------------
        # FALLBACK PARSED TEXT BLOCKS
        # ----------------------------------------

        if not items:

            blocks = as_list(
                data.get("parsing_res_list")
            )

            for block in blocks:

                if not isinstance(block, dict):
                    continue

                content = block.get(
                    "block_content",
                    ""
                )

                bbox = block.get(
                    "block_bbox"
                )

                item = make_item(
                    content,
                    bbox
                )

                if item:
                    items.append(item)

    confidence = (
        float(np.mean(scores))
        if scores else 0.0
    )

    return {
        "lines": items,
        "words": [],
        "tables": tables,
        "confidence": confidence,
        "engine": "PaddleOCR PP-StructureV3"
    }


# ============================================================
# COMBINE PADDLEOCR + TESSERACT
# ============================================================

def read_layout(image, prefer_paddle=True):
    """Return layout with predictable CPU-friendly defaults.

    In normal mode, use Tesseract immediately; this avoids loading/invoking the
    heavyweight PP-StructureV3 model on every student marksheet.

    To *experiment* with PaddleOCR later, set AMIS_USE_PADDLE_LAYOUT=1 before
    starting Streamlit. A Paddle inference call can still be slow; there is no
    reliable in-process timeout for it, so do not opt in for routine uploads.
    """
    global _PADDLE_DISABLED

    started = time.perf_counter()
    _log("Tesseract OCR started (PSM 6 and 11).")
    tesseract = tesseract_layout(image)
    _log(f"Tesseract OCR finished in {time.perf_counter()-started:.1f}s; "
         f"{len(tesseract['lines'])} text lines.")

    if not prefer_paddle or not AMIS_USE_PADDLE_LAYOUT:
        if prefer_paddle and not AMIS_USE_PADDLE_LAYOUT:
            _log("PaddleOCR skipped (safe CPU mode).")
        return tesseract

    if _PADDLE_DISABLED:
        _log("PaddleOCR disabled after an earlier error; using Tesseract.")
        return tesseract

    try:
        with _PREDICT_LOCK:
            _log("Optional PaddleOCR inference started...")
            paddle_started = time.perf_counter()
            paddle = paddle_layout(image)
            _log(f"PaddleOCR inference finished in "
                 f"{time.perf_counter()-paddle_started:.1f}s.")
    except Exception as exc:
        _log(f"PaddleOCR fallback: {str(exc)[:250]}")
        _PADDLE_DISABLED = True
        return tesseract

    combined, seen = [], set()
    for item in paddle.get("lines", []) + tesseract["lines"]:
        signature = (tidy(item.get("text", "")).casefold(),
                     int(item.get("y1", 0)) // 15)
        if not signature[0] or signature in seen:
            continue
        seen.add(signature)
        combined.append(item)
    combined.sort(key=lambda item: (item["y1"], item["x1"]))
    return {
        "lines": combined,
        "words": [],
        "tables": paddle.get("tables", []),
        "confidence": paddle["confidence"] if paddle.get("confidence", 0) > 0
                      else tesseract["confidence"],
        "engine": "Local PaddleOCR + Tesseract",
    }
