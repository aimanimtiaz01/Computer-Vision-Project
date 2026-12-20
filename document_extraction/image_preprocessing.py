
"""
AMIS - Academic Document Image Preprocessing

Features:
- JPG, JPEG, PNG and PDF loading
- File size and resolution validation
- EXIF orientation correction
- Grayscale conversion
- Image resizing
- Safe skew detection and correction
- Noise reduction
- Contrast enhancement
- Image quality assessment

Used by the AMIS Document Information Extraction module.
"""

from io import BytesIO
from pathlib import Path
import math

import cv2
import numpy as np
import pymupdf

from PIL import Image, ImageOps, UnidentifiedImageError


# ============================================================
# CONFIGURATION
# ============================================================

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 3
MAX_PIXELS = 24_000_000

ALLOWED = {
    ".jpg",
    ".jpeg",
    ".png",
    ".pdf"
}


# ============================================================
# LOAD DOCUMENT PAGES
# ============================================================

def load_pages(filename, data):
    """
    Load a document into OpenCV BGR images.

    Returns:
        [
            (bgr_image, embedded_pdf_text),
            ...
        ]
    """

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED:
        raise ValueError(
            "Only JPG, JPEG, PNG and PDF files are supported."
        )

    if not data:
        raise ValueError("Uploaded file is empty.")

    if len(data) > MAX_BYTES:
        raise ValueError(
            "File size exceeds the 10 MB limit."
        )

    # --------------------------------------------------------
    # PDF DOCUMENT
    # --------------------------------------------------------

    if extension == ".pdf":

        if not data.startswith(b"%PDF-"):
            raise ValueError(
                "The uploaded file is not a valid PDF."
            )

        pages = []

        try:
            with pymupdf.open(
                stream=data,
                filetype="pdf"
            ) as document:

                if document.needs_pass:
                    raise ValueError(
                        "Password-protected PDFs are not supported."
                    )

                if not 1 <= document.page_count <= MAX_PAGES:
                    raise ValueError(
                        "PDF must contain between 1 and 3 pages."
                    )

                for page in document:

                    # Render at a useful OCR resolution.
                    pix = page.get_pixmap(
                        dpi=180,
                        colorspace=pymupdf.csRGB,
                        alpha=False
                    )

                    if pix.width * pix.height > MAX_PIXELS:
                        raise ValueError(
                            "PDF page resolution exceeds "
                            "the safe limit."
                        )

                    rgb = np.frombuffer(
                        pix.samples,
                        dtype=np.uint8
                    ).reshape(
                        pix.height,
                        pix.width,
                        3
                    )

                    bgr = cv2.cvtColor(
                        rgb,
                        cv2.COLOR_RGB2BGR
                    ).copy()

                    embedded_text = (
                        page.get_text("text") or ""
                    )

                    pages.append(
                        (bgr, embedded_text)
                    )

        except ValueError:
            raise

        except Exception as error:
            raise ValueError(
                f"Could not read PDF document: {error}"
            ) from error

        return pages

    # --------------------------------------------------------
    # IMAGE DOCUMENT
    # --------------------------------------------------------

    try:

        with Image.open(BytesIO(data)) as image:

            if image.format not in {
                "JPEG",
                "PNG"
            }:
                raise ValueError(
                    "Unsupported image content."
                )

            if image.width * image.height > MAX_PIXELS:
                raise ValueError(
                    "Image resolution exceeds "
                    "the safe limit."
                )

            # Correct orientation saved by phone cameras.
            image = ImageOps.exif_transpose(image)

            image = image.convert("RGB")

            rgb = np.array(image)

            bgr = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )

            return [(bgr, "")]

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            "The uploaded image could not be read."
        ) from error


# ============================================================
# SAFE LINE COORDINATE EXTRACTION
# ============================================================

def get_line_coordinates(segment):
    """
    Safely read four coordinates from a Hough line.

    OpenCV commonly returns shapes such as:
        (N, 1, 4)

    This function avoids trying to unpack a
    single numpy.int32 value.
    """

    try:
        array = np.asarray(segment)

        if array.size != 4:
            return None

        values = array.reshape(4).tolist()

        x1, y1, x2, y2 = values

        return (
            int(x1),
            int(y1),
            int(x2),
            int(y2)
        )

    except (TypeError, ValueError):
        return None


# ============================================================
# DETECT IMAGE SKEW
# ============================================================

def detect_skew(gray):
    """
    Estimate small document skew using long horizontal lines.

    Returns the median angle in degrees.
    """

    height, width = gray.shape[:2]

    edges = cv2.Canny(
        gray,
        threshold1=60,
        threshold2=160
    )

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=max(
            50,
            int(width * 0.45)
        ),
        maxLineGap=25
    )

    if lines is None:
        return 0.0

    angles = []

    # OpenCV may return arrays with different dimensions.
    line_array = np.asarray(lines)

    if line_array.size == 0:
        return 0.0

    # Convert the array to rows of four coordinates.
    if line_array.size % 4 != 0:
        return 0.0

    line_array = line_array.reshape(-1, 4)

    for segment in line_array:

        coordinates = get_line_coordinates(
            segment
        )

        if coordinates is None:
            continue

        x1, y1, x2, y2 = coordinates

        dx = x2 - x1
        dy = y2 - y1

        if dx == 0:
            continue

        angle = math.degrees(
            math.atan2(dy, dx)
        )

        # Only consider approximately horizontal lines.
        if abs(angle) <= 8:
            angles.append(angle)

    # At least three agreeing line candidates.
    if len(angles) < 3:
        return 0.0

    return float(np.median(angles))


# ============================================================
# CORRECT IMAGE SKEW
# ============================================================

def correct_skew(gray, angle):
    """
    Rotate the document to correct small skew angles.
    """

    if not 1 <= abs(angle) <= 8:
        return gray

    height, width = gray.shape[:2]

    center = (
        width / 2.0,
        height / 2.0
    )

    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    corrected = cv2.warpAffine(
        gray,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )

    return corrected


# ============================================================
# IMAGE QUALITY ASSESSMENT
# ============================================================

def assess_quality(gray):
    """
    Calculate basic blur and contrast indicators.

    These scores are diagnostic only and not
    guaranteed measures of OCR accuracy.
    """

    sharpness = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    contrast = float(
        gray.std()
    )

    if sharpness < 35 or contrast < 20:
        status = "Review / Re-upload Suggested"
    else:
        status = "Readable candidate"

    return {
        "blur_score": round(sharpness, 1),
        "contrast_score": round(contrast, 1),
        "status": status
    }


# ============================================================
# MAIN IMAGE PREPROCESSING FUNCTION
# ============================================================

def prepare_image(bgr):
    """
    Process a document image for OCR.

    Returns:
        enhanced_image, quality_dictionary
    """

    if bgr is None:
        raise ValueError(
            "Image is empty."
        )

    if not isinstance(bgr, np.ndarray):
        raise TypeError(
            "Expected an OpenCV NumPy image."
        )

    if bgr.size == 0:
        raise ValueError(
            "Image contains no pixel data."
        )

    # --------------------------------------------------------
    # RESIZE
    # --------------------------------------------------------

    height, width = bgr.shape[:2]

    if height <= 0 or width <= 0:
        raise ValueError(
            "Invalid image dimensions."
        )

    # Upscale small documents for better OCR.
    if max(height, width) < 1600:

        ratio = 1600.0 / max(
            height,
            width
        )

        bgr = cv2.resize(
            bgr,
            None,
            fx=ratio,
            fy=ratio,
            interpolation=cv2.INTER_CUBIC
        )

    # --------------------------------------------------------
    # GRAYSCALE
    # --------------------------------------------------------

    if len(bgr.shape) == 2:
        gray = bgr.copy()

    elif len(bgr.shape) == 3 and bgr.shape[2] == 3:
        gray = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2GRAY
        )

    elif len(bgr.shape) == 3 and bgr.shape[2] == 4:
        gray = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGRA2GRAY
        )

    else:
        raise ValueError(
            "Unsupported image channel format."
        )

    # --------------------------------------------------------
    # DETECT AND CORRECT SKEW
    # --------------------------------------------------------

    skew_angle = detect_skew(gray)

    gray = correct_skew(
        gray,
        skew_angle
    )

    # --------------------------------------------------------
    # IMAGE QUALITY
    # --------------------------------------------------------

    quality = assess_quality(gray)

    quality["skew_correction_degrees"] = round(
        skew_angle,
        2
    )

    # --------------------------------------------------------
    # DENOISING
    # --------------------------------------------------------

    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=7,
        templateWindowSize=7,
        searchWindowSize=21
    )

    # --------------------------------------------------------
    # CONTRAST ENHANCEMENT
    # --------------------------------------------------------

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(
        denoised
    )

    return enhanced, quality


# ============================================================
# LOCAL TEST
# ============================================================

if __name__ == "__main__":

    print("Testing AMIS image preprocessing...")

    test_image = np.full(
        (1000, 800, 3),
        255,
        dtype=np.uint8
    )

    cv2.putText(
        test_image,
        "SAMPLE ACADEMIC DOCUMENT",
        (40, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

    cv2.line(
        test_image,
        (40, 300),
        (760, 300),
        (0, 0, 0),
        2
    )

    processed, info = prepare_image(
        test_image
    )

    print("Processed image shape:", processed.shape)
    print("Quality:", info)
    print("Preprocessing completed successfully!")

