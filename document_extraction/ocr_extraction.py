"""AMIS generalized, offline marksheet extraction (certificate + result card).

Replace ocr_extraction.py with this file. Requires the existing
image_preprocessing.py and document_layout.py modules.
No cloud services, no board-, student-, or total-marks constants.
All results are provisional until a human checks the document.
"""

import os
import re
from collections import defaultdict, Counter
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from dotenv import load_dotenv

from image_preprocessing import load_pages, prepare_image
from document_layout import read_layout

load_dotenv(Path(__file__).resolve().parent / '.env')
TESSERACT = os.getenv('TESSERACT_EXE', r'C:\Program Files\Tesseract-OCR\tesseract.exe')
if Path(TESSERACT).is_file():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT


def norm(s):
    return re.sub(r'\s+', ' ', str(s or '')).strip()


def line_list(text):
    return [norm(s) for s in str(text or '').splitlines() if norm(s)]


STUDENT = re.compile(
    r"\b(?:candidate|student|applicant)(?:['’]s)?\s+(?:full\s+)?name\b"
    r'|\bname\s+of\s+(?:candidate|student|applicant)\b'
    r'|\bcertif(?:ied|y)\s+that\b'
    r'|\b(?:this\s+is\s+to\s+)?certify\s+that\b'
    r'|\bname\s+of\s+(?:the\s+)?candidate\b'
    r'|\bname\s*[:=-]\s*(?=[A-Za-z])', re.I)
PARENT = re.compile(
    r"\bfather(?:['’]s)?\s+name\b|\bname\s+of\s+father\b"
    r'|\bparent(?:[\'’]s)?\s+name\b'
    r'|\bson\s*/\s*daughter\s*of\b|\bson\s*/\s*daughterof\b'
    r'|\b(?:son|daughter)\s+of\b|\b[sd]\s*/\s*o\s*(?:of)?\b', re.I)
ROLL = re.compile(r'\broll\s*(?:no\.?|number|#)\b', re.I)
REG = re.compile(r'\b(?:registration|reg\.?)\s*(?:no\.?|number|#)\b', re.I)
BOARD = re.compile(r'\b(?:federal\s+)?board\s+of\b|\b(?:f?bise)\b|\beducation\s+board\b', re.I)
EXAM = re.compile(r'\bexam(?:ination)?\b|\bannual\b|\bsupplementary\b', re.I)
RESULT_DATE = re.compile(r'\bresult\s+(?:declared|announced|published)\b', re.I)
SESSION = re.compile(r'\bsession\b|\bdate\s+of\s+birth\b|\bregistration\b|\bserial\b', re.I)
OVERALL = re.compile(r'\bgrand\s*total\b|\btotal\s*(?:marks|obtained)\b|\bmarks\s*(?:obtained|secured)\b|\boverall\b|\baggregate\b|\bmaximum\s+marks\b', re.I)
PAIR = re.compile(r'(?<!\d)(\d{2,4})\s*[/\\]\s*(\d{2,4})(?!\d)')
YEAR = re.compile(r'\b(?:19|20)\d{2}\b')
FIELD_BOUNDARY = re.compile(
    r'\b(?:roll\s*(?:no|number)|registration|group|district|session|'
    r'certificate|exam(?:ination)?|total\s+marks|marks\s+obtained|'
    r'father(?:\W+s)?\s+name|candidate(?:\W+s)?\s+name|'
    r'certif(?:ied|y)\s+that|result|grade|whose|has\s+qualified)\b', re.I)


def name_clean(raw):
    text = str(raw or '')
    # Avoid OCR decorations and the next field, without inventing names.
    text = re.split(r'\s+[|;:]\s*|\s+[.]\s+', text, maxsplit=1)[0]
    text = FIELD_BOUNDARY.split(text, maxsplit=1)[0]
    text = re.sub(r'[^A-Za-z\s\'-]', ' ', text)
    text = norm(text).strip(' -\'')
    if not 4 <= len(text) <= 80 or len(text.split()) > 7:
        return None
    if re.search(r'\b(?:name|board|certified|examination|marks|education|school)\b', text, re.I):
        return None
    return text.upper()


def identity_id(raw):
    values = re.findall(r'(?<![A-Za-z0-9])([A-Z0-9][A-Z0-9/-]{3,24})(?![A-Za-z0-9])', str(raw), re.I)
    for value in values:
        value = value.strip('/-')
        digits = sum(c.isdigit() for c in value)
        if digits >= 5 and len(value) <= 25:
            return value.upper()
    return None


def rect_mid(item):
    return ((item['x1'] + item['x2']) / 2, (item['y1'] + item['y2']) / 2)


def nearby_label_values(items, pattern, kind):
    """Use page-aware coordinates; do not link values between pages."""
    found = []
    for label in items:
        m = pattern.search(label['text'])
        if not m:
            continue
        h = max(12, label['y2'] - label['y1'])
        # Strongest: same recognized line.
        suffix = label['text'][m.end():].lstrip(' :-=|._')
        if suffix:
            found.append((suffix, 125))
        lx, ly = rect_mid(label)
        for item in items:
            if item is label or item.get('page') != label.get('page'):
                continue
            if pattern.search(item['text']):
                continue
            x, y = rect_mid(item)
            row = (abs(y - ly) < h * 0.9 and item['x1'] >= label['x1'])
            below = (0 <= item['y1'] - label['y2'] <= h * 2.0 and
                     abs(x - lx) < max(220, (label['x2'] - label['x1']) * 2.5))
            if row or below:
                score = (90 if row else 52) - abs(y - ly) * .16 - max(0, item['x1'] - label['x2']) * .04
                found.append((item['text'], score))
    result = []
    for raw, score in found:
        val = name_clean(raw) if kind == 'name' else identity_id(raw)
        if val:
            result.append((val, score))
    return result


def choose(candidates, kind='name'):
    scores = defaultdict(float)
    for value, score in candidates:
        if kind == 'name' and len(value.split()) == 1 and len(value) < 5:
            continue
        # Repeated OCR passes contribute evidence, but one bad short reading
        # cannot win just by being shorter.
        scores[value] += max(1, score) + (8 if kind == 'name' and len(value.split()) >= 2 else 0)
    if not scores:
        return None
    ranked = sorted(scores, key=lambda v: (-scores[v], -len(v.split()), -len(v)))
    if kind == 'id':
        # A repeated OCR truncation must not outrank a fully observed ID.
        # Extend only if the shorter candidate is literally a prefix of the
        # longer one AND both were extracted beside the same field label.
        longer = [v for v in ranked if any(other != v and other.startswith(v) for other in ranked)]
        for short in longer:
            extensions = [v for v in ranked if v != short and v.startswith(short)]
            if len(extensions) == 1:
                full = extensions[0]
                # We have a real OCR observation of every digit in full.
                scores[full] += min(scores[short] * .5, 100)
                scores[short] *= .35
        ranked = sorted(scores, key=lambda v: (-scores[v], -len(v)))
        if len(ranked) > 1 and scores[ranked[1]] >= .97 * scores[ranked[0]]:
            return None
    return ranked[0]


def fallback_label(lines, pattern, kind):
    candidates = []
    for i, line in enumerate(lines):
        m = pattern.search(line)
        if not m:
            continue
        tail = line[m.end():].lstrip(' :=|._-')
        if tail:
            candidates.append((tail, 85))
        # Only inspect the NEXT line for names, not IDs; prevents attaching an
        # exam year / certificate number to a roll-number label.
        elif kind == 'name' and i + 1 < len(lines):
            candidates.append((lines[i + 1], 25))
    cleaned = []
    for raw, score in candidates:
        value = name_clean(raw) if kind == 'name' else identity_id(raw)
        if value:
            cleaned.append((value, score))
    return cleaned


def _safe_identity_candidate(text, kind):
    """Reject text that belongs to another labelled identity field."""
    text = norm(text)
    if kind == 'student' and PARENT.search(text):
        return None
    if kind == 'parent' and STUDENT.search(text):
        return None
    return name_clean(text)


def _identity_votes(lines, pattern, kind):
    """Read same-line values and conservatively read unlabelled next lines.

    A line containing the *other* identity label is never a candidate.
    """
    votes = []
    other = PARENT if kind == 'student' else STUDENT
    for i, line in enumerate(lines):
        # Generic 'Name:' also matches the tail of 'Father Name:';
        # never let that turn the father's value into a student candidate.
        if kind == 'student' and PARENT.search(line):
            continue
        match = pattern.search(line)
        if not match:
            continue
        tail = norm(line[match.end():].lstrip(' :-=|._'))
        # If both labels are on the same OCR line, do not assign other label's value.
        if other.search(tail):
            tail = other.split(tail, maxsplit=1)[0]
        value = _safe_identity_candidate(tail, kind)
        if value:
            votes.append((value, 135))
        if not value and i + 1 < len(lines):
            following = lines[i + 1]
            if not (STUDENT.search(following) or PARENT.search(following)
                    or ROLL.search(following) or REG.search(following)
                    or BOARD.search(following) or EXAM.search(following)):
                value = _safe_identity_candidate(following, kind)
                if value:
                    votes.append((value, 30))
    return votes


def extract_identity(lines, items):
    """Keep student and parent extraction independent.

    OCR reads neighbouring certificate lines out of order: do not allow a
    father's value to populate the student field (or vice versa).
    """
    student_votes = _identity_votes(lines, STUDENT, 'student')
    father_votes = _identity_votes(lines, PARENT, 'parent')
    # Coordinate-based candidates are weaker: their original implementation
    # can accidentally choose the closest neighbouring *other* field's value.
    for item in items:
        label = norm(item.get('text', ''))
        sm = STUDENT.search(label)
        fm = PARENT.search(label)
        if sm and not fm:
            candidate = _safe_identity_candidate(label[sm.end():].lstrip(' :-=|._'), 'student')
            if candidate:
                student_votes.append((candidate, 55))
        if fm and not sm:
            candidate = _safe_identity_candidate(label[fm.end():].lstrip(' :-=|._'), 'parent')
            if candidate:
                father_votes.append((candidate, 55))
    student = choose(student_votes)
    father = choose(father_votes)
    if student and father and student == father:
        # An identical person's name for both fields is almost always a wrong
        # neighbour association; preserve the labelled father, not a guess.
        student = None
    return student, father


def extract_ids(lines, items):
    roll_candidates = nearby_label_values(items, ROLL, 'id') + fallback_label(lines, ROLL, 'id')
    reg_candidates = nearby_label_values(items, REG, 'id') + fallback_label(lines, REG, 'id')
    return choose(roll_candidates, 'id'), choose(reg_candidates, 'id')


def extract_year(lines):
    """Select exam-heading year; never infer it from registration/session."""
    votes = defaultdict(int)
    for i, line in enumerate(lines):
        if SESSION.search(line) and not EXAM.search(line):
            continue
        ys = YEAR.findall(line)
        if not ys:
            continue
        if EXAM.search(line):
            score = 10
        elif RESULT_DATE.search(line):
            score = 6
        elif i > 0 and EXAM.search(lines[i - 1]) and not SESSION.search(lines[i - 1]):
            score = 5
        elif i + 1 < len(lines) and EXAM.search(lines[i + 1]):
            score = 3
        else:
            score = 0
        for y in ys:
            votes[y] += score
    votes = {k: v for k, v in votes.items() if v > 0}
    if not votes:
        return None
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def extract_board(lines):
    """Return only text observed in OCR, without board-name lookup or guessing."""
    results = defaultdict(float)
    for i, line in enumerate(lines):
        m = BOARD.search(line)
        if not m:
            continue
        portion = line[m.start():]
        portion = re.split(r'\b(?:serial\s*no|certificate\s*no|roll\s*no|registration|annual\b|result\s+card)\b', portion, maxsplit=1, flags=re.I)[0]
        # Detect and remove repeated heading before scoring.
        duplicate = BOARD.search(portion, m.end() - m.start() + 3)
        if duplicate:
            portion = portion[:duplicate.start()]
        portion = norm(re.sub(r'[^A-Za-z0-9 ,.&-]', ' ', portion)).strip(' ,.-')
        if not 5 <= len(portion) <= 145:
            continue
        words = re.findall(r'[a-z]{3,}', portion.lower())
        known_structure = sum(bool(re.search(r'\b'+token+r'\b', portion, re.I)) for token in ('board','intermediate','secondary','education'))
        if known_structure < 2 and not re.search(r'\b(?:f?bise)\b', portion, re.I):
            continue
        # If city is on next distinct line, append observed OCR text only.
        for candidate in (portion, portion + (' ' + lines[i+1] if i+1 < len(lines) and
               re.fullmatch(r'[A-Za-z ]{3,40}', lines[i+1]) and
               not re.search(r'\b(?:exam|certified|roll|registration|serial|group|marks)\b', lines[i+1], re.I) else '')):
            candidate = norm(candidate).strip(' ,.-')
            if candidate:
                score = known_structure * 8 + min(len(words), 13) + min(len(candidate), 100) / 20
                # Demand readable structure, avoid short letter soup.
                if known_structure >= 3 or re.fullmatch(r'(?:F?BISE)', candidate, re.I):
                    results[candidate.upper()] += score
    if not results:
        # Some certificates have headings split across adjacent OCR lines.
        # Rejoin observed text only; never invent a particular board name.
        for i, line in enumerate(lines):
            candidate = norm(' '.join(lines[i:i+3]))
            m = BOARD.search(candidate)
            if m is None:
                continue
            piece = candidate[m.start():]
            piece = re.split(
                r'\b(?:roll\s*no|registration|serial\s*no|certificate\s*no|'
                r'annual|exam(?:ination)?|certif(?:ied|icate))\b',
                piece, maxsplit=1, flags=re.I)[0]
            piece = norm(re.sub(r'[^A-Za-z0-9 ,.&-]', ' ', piece)).strip(' ,.-')
            structure = sum(bool(re.search(r'\b'+w+r'\b', piece, re.I))
                            for w in ('board','intermediate','secondary','education'))
            if structure >= 3 and 12 <= len(piece) <= 145:
                results[piece.upper()] += structure * 10
    if not results:
        return None
    return sorted(results, key=lambda k: (-results[k], -len(k)))[0]


def detect_type(text):
    """Use actual certificate/exam headings; ignore 'Intermediate' in board name."""
    low = str(text).lower()
    if re.search(r'\b(?:higher\s+secondary\s+school\s+certificate|hssc|intermediate\s+(?:exam|result|certificate))\b', low):
        return 'intermediate_complete'
    if re.search(r'\b(?:secondary\s+school\s+certificate|\bssc\b|matric(?:ulation)?)\b', low):
        return 'matric'
    return None


NUMBERS = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14,
    'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18,
    'nineteen': 19, 'twenty': 20, 'thirty': 30, 'forty': 40,
    'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90
}
WORDS = set(NUMBERS) | {'hundred', 'thousand', 'and'}


def number_in_words(text):
    tokens = re.findall(r'[a-z]+', text.lower().replace('-', ' '))
    start = next((i for i, word in enumerate(tokens) if word in NUMBERS), None)
    if start is None:
        return None
    current = total = 0
    for word in tokens[start:]:
        if word in NUMBERS:
            current += NUMBERS[word]
        elif word == 'hundred':
            current = max(current, 1) * 100
        elif word == 'thousand':
            total += max(current, 1) * 1000
            current = 0
        elif word == 'and':
            continue
        else:
            break
    value = total + current
    return value if 0 < value <= 9999 else None


def written_marks(lines):
    candidates = []
    for i, line in enumerate(lines):
        # Certificate example: (Marks in words) Seven Hundred Forty
        marker = re.search(r'\bmarks\s+in\s+words\b|\b(?:securing|secured|obtained)\s+marks\b', line, re.I)
        if not marker:
            continue
        tail = line[marker.end():].lstrip(' ):;=-')
        value = number_in_words(tail)
        if value is None and i + 1 < len(lines):
            value = number_in_words(lines[i+1])
        if value is not None:
            candidates.append(value)
    distinct = set(candidates)
    return next(iter(distinct)) if len(distinct) == 1 else None


def mark_pairs(s):
    found = []
    for m in PAIR.finditer(str(s)):
        a, b = int(m[1]), int(m[2])
        if 0 <= a <= b and b >= 100:
            found.append((a, b))
    return found


def numeric_marks(lines, tables, items):
    evidence = defaultdict(float)
    # Use independent lines, avoiding an arbitrary match of two unrelated cells.
    for i, line in enumerate(lines):
        direct = bool(OVERALL.search(line))
        nearby = any(OVERALL.search(lines[k]) for k in range(max(0, i-2), min(len(lines), i+3)))
        for pair in set(mark_pairs(line)):
            evidence[pair] += 8 if direct else 3 if nearby else .35
    for table in tables:
        for i, row in enumerate(table):
            context = ' '.join(' '.join(map(str, table[k])) for k in range(max(0,i-1), min(len(table),i+2)))
            if OVERALL.search(context):
                for pair in set(mark_pairs(' '.join(map(str,row)))):
                    evidence[pair] += 12
    for item in items:
        pairs = mark_pairs(item['text'])
        if not pairs:
            continue
        for label in items:
            if item.get('page') != label.get('page') or not OVERALL.search(label['text']):
                continue
            if abs(rect_mid(item)[1] - rect_mid(label)[1]) <= max(50, (label['y2']-label['y1'])*3):
                for pair in pairs:
                    evidence[pair] += 5
                break
    # Separately labelled numbers: maximum and obtained
    maximum = set()
    obtained = set()
    for line in lines:
        m = re.search(r'\b(?:total|maximum)\s+marks\s*[:=-]?\s*(\d{3,4})\b', line, re.I)
        if m: maximum.add(int(m[1]))
        m = re.search(r'\b(?:obtained|secured)\s+marks\s*[:=-]?\s*(\d{2,4})\b', line, re.I)
        if m: obtained.add(int(m[1]))
    if len(maximum)==len(obtained)==1:
        a, b = next(iter(obtained)), next(iter(maximum))
        if 0 <= a <= b:
            evidence[(a,b)] += 7
    return evidence


def resolve_marks(lines, tables, items):
    evidence = numeric_marks(lines, tables, items)
    words = written_marks(lines)
    if words is not None:
        for pair in list(evidence):
            evidence[pair] += 8 if pair[0] == words else -15
    ranked = sorted(((k,v) for k,v in evidence.items() if v > 0), key=lambda kv: -kv[1])
    if ranked:
        (obtained, total), score = ranked[0]
        if words is not None and obtained != words:
            return None, None, 'Numeric totals disagree with marks written in words'
        if score >= 3 and (len(ranked)==1 or score > ranked[1][1] + 2):
            return obtained, total, None
        return None, None, 'Conflicting or weak overall marks; review required'
    if words is not None:
        return words, None, 'Obtained marks read in words; maximum marks not established'
    return None, None, 'Overall marks not legible or not identified'


def extract_fields(text, doc_type, tables=None, items=None, image_height=None):
    lines = line_list(text)
    items = items or []
    tables = tables or []
    student, parent = extract_identity(lines, items)
    roll, registration = extract_ids(lines, items)
    obtained, total, warning = resolve_marks(lines, tables, items)
    statuses = {
        'matric': 'Matric marksheet submitted',
        'intermediate_complete': 'Final result submitted',
        'first_year': 'Awaiting final Intermediate result'
    }
    return {
        'document_type': doc_type,
        'detected_document_type': detect_type(text),
        'student_name': student,
        'father_name': parent,
        'roll_number': roll,
        'registration_number': registration,
        'board_name': extract_board(lines),
        'examination_year': extract_year(lines),
        'obtained_marks': obtained,
        'total_marks': total,
        'result_status': statuses.get(doc_type, ''),
        'marks_warning': warning
    }


def tesseract_lines(image, psm):
    info = pytesseract.image_to_data(image, lang='eng', config=f'--oem 3 --psm {psm}', output_type=Output.DICT)
    groups = defaultdict(list)
    scores = []
    for i, raw in enumerate(info['text']):
        word = norm(raw)
        if not word:
            continue
        try:
            conf = float(info['conf'][i])
            if conf >= 0: scores.append(conf)
        except (ValueError, TypeError):
            pass
        key = (info['block_num'][i], info['par_num'][i], info['line_num'][i])
        x,y,w,h = (int(info[k][i]) for k in ('left','top','width','height'))
        groups[key].append((word,x,y,x+w,y+h))
    items = []
    for grp in groups.values():
        grp.sort(key=lambda x: x[1])
        items.append(dict(text=' '.join(x[0] for x in grp), x1=min(x[1] for x in grp),
                          y1=min(x[2] for x in grp), x2=max(x[3] for x in grp), y2=max(x[4] for x in grp)))
    return items, float(np.mean(scores)) if scores else 0.


def extra_region_readings(gray):
    h,w = gray.shape[:2]
    # Generic broad bands, not board-specific coordinates.
    for region in (gray[int(h*.35):, :], gray[int(h*.45):, int(w*.33):]):
        if region.size == 0:
            continue
        scaled = cv2.resize(region, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)
        for psm in (6, 11):
            try:
                yield pytesseract.image_to_string(scaled, lang='eng', config=f'--oem 3 --psm {psm}')
            except pytesseract.TesseractError:
                continue



# ============================================================
# GENERALIZED TABLE-REGION RECOVERY (NO BOARD TEMPLATES)
# ============================================================

TOTAL_ROW = re.compile(r'\b(?:grand\s*total|total\s*(?:marks)?|aggregate)\b', re.I)
MAX_COL = re.compile(r'\b(?:maximum|max\.?|total\s*marks|tm)\b', re.I)
GOT_COL = re.compile(r'\b(?:obtained|secured|marks\s*obtained)\b', re.I)


def _to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _variants(region):
    """Several low-cost, local image variants; no fixed board coordinates."""
    gray = _to_gray(region)
    if gray.size == 0:
        return []
    scale = min(2.5, max(1.0, 1700.0 / max(gray.shape[1], 1)))
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    bw = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 35, 13)
    return [resized, clahe, bw]


def _grid_row_regions(img):
    """Detect table horizontal separators; inspect the bottom rows of each grid."""
    gray = _to_gray(img)
    h, w = gray.shape[:2]
    # This derives line dimensions from image size, not a board's format.
    inverted = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(35, w // 12), 1))
    horizontal = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = sorted({int(y + height / 2) for c in contours
                    for x, y, width, height in [cv2.boundingRect(c)]
                    if width > w * .30 and height <= max(20, h * .025)})
    # Only contiguous/large table grid region; discard enormous gaps.
    gaps = [(a, b) for a, b in zip(lines, lines[1:]) if 14 <= b-a <= h * .12]
    return [(max(0, a-5), min(h, b+5)) for a, b in gaps][-12:]


def _tess_text(img, psm, whitelist=None):
    config = f'--oem 3 --psm {psm}'
    if whitelist:
        config += f' -c tessedit_char_whitelist={whitelist}'
    try:
        return pytesseract.image_to_string(img, lang='eng', config=config)
    except (pytesseract.TesseractError, RuntimeError):
        return ''


def recover_marks_table(original, page_items, written=None):
    """Try to rescue only *observed* aggregate values from table image.

    A safe candidate needs either an actual printed obtained/total pair, or
    a clearly labeled Total row containing max and obtained column values.
    Never infer maximum marks from a board, class, grade or historical scheme.
    """
    gray = _to_gray(original)
    h, w = gray.shape[:2]
    candidates = defaultdict(float)
    found_lines = []

    # 1) Check a modest number of mechanically detected table rows.
    regions = _grid_row_regions(gray)
    for y1, y2 in regions:
        crop = gray[max(0, y1-8):min(h, y2+8), :]
        if crop.shape[0] < 12:
            continue
        readings = []
        for variant in _variants(crop)[:2]:
            readings.append(_tess_text(variant, 6))
            readings.append(_tess_text(variant, 7))
        joined = ' '.join(norm(x) for x in readings)
        found_lines.append(joined)
        pairs = mark_pairs(joined)
        if TOTAL_ROW.search(joined):
            for pair in set(pairs):
                candidates[pair] += 7
        # Reject unlabeled numbers from subject rows.

    # 2) Crop around any explicitly recognized total labels by coordinates.
    # This works for borderless tables, too.
    for item in page_items:
        if not TOTAL_ROW.search(item.get('text', '')):
            continue
        cy = (int(item['y1']) + int(item['y2'])) // 2
        row_h = max(18, int(item['y2']) - int(item['y1']))
        top, bottom = max(0, cy - 2 * row_h), min(h, cy + 3 * row_h)
        if bottom <= top:
            continue
        # Span full width so both maximum and obtained columns are visible.
        cropped = gray[top:bottom, :]
        for variant in _variants(cropped):
            for psm in (6, 11):
                reading = _tess_text(variant, psm)
                found_lines.append(reading)
                for pair in set(mark_pairs(reading)):
                    candidates[pair] += 8

    # 3) Independently read bottom document region for fractions.
    # No pairs in label-free subject rows are trusted.
    lower = gray[int(h * .38):, :]
    for variant in _variants(lower)[:2]:
        reading = _tess_text(variant, 11)
        lines = line_list(reading)
        for i, line in enumerate(lines):
            if TOTAL_ROW.search(line):
                neighborhood = ' '.join(lines[max(0, i-1): min(len(lines), i+3)])
                for pair in set(mark_pairs(neighborhood)):
                    candidates[pair] += 4

    # 4) Table column reconstruction from OCR coordinates.
    # Only consider numbers observed on the total row, not arbitrary subject marks.
    coords = [x for x in page_items if all(k in x for k in ('text', 'x1', 'x2', 'y1', 'y2'))]
    headings = [x for x in coords if MAX_COL.search(x['text']) or GOT_COL.search(x['text'])]
    total_labels = [x for x in coords if TOTAL_ROW.search(x['text'])]
    for label in total_labels:
        y = rect_mid(label)[1]
        height = max(16, label['y2'] - label['y1'])
        on_row = [x for x in coords if abs(rect_mid(x)[1] - y) <= 1.35 * height]
        numbers = []
        for x in on_row:
            for m in re.finditer(r'(?<!\d)\d{2,4}(?!\d)', x['text']):
                numbers.append((rect_mid(x)[0], int(m.group())))
        max_heads = [x for x in headings if MAX_COL.search(x['text'])]
        got_heads = [x for x in headings if GOT_COL.search(x['text'])]
        if not max_heads or not got_heads:
            continue
        # Choose closest columns, not one board's column order.
        mx = min(max_heads, key=lambda q: abs(rect_mid(q)[0]-rect_mid(label)[0]))
        gt = min(got_heads, key=lambda q: abs(rect_mid(q)[0]-rect_mid(label)[0]))
        if abs(rect_mid(mx)[0]-rect_mid(gt)[0]) < max(20, w * .035):
            continue
        def cell_number(target):
            possible = [(abs(x - rect_mid(target)[0]), n) for x, n in numbers
                        if abs(x - rect_mid(target)[0]) < max(35, w * .10)]
            return sorted(possible)[0][1] if possible else None
        maximum, obtained = cell_number(mx), cell_number(gt)
        if maximum is not None and obtained is not None and 0 <= obtained <= maximum and maximum >= 100:
            candidates[(obtained, maximum)] += 6

    # Written marks can validate obtained but NEVER establish maximum alone.
    if written is not None:
        for pair in list(candidates):
            if pair[0] == written:
                candidates[pair] += 7
            else:
                candidates[pair] -= 10
    return {pair: score for pair, score in candidates.items() if score >= 4}, found_lines



# ============================================================
# GRID-CELL OCR RECOVERY: actual column/row boundaries
# ============================================================

def _cluster_positions(values, tolerance=6):
    groups = []
    for value in sorted(values):
        if not groups or value - float(np.mean(groups[-1])) > tolerance:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [int(round(np.mean(group))) for group in groups]


def _grid_lines(image):
    """Find long, approximately vertical/horizontal grid lines.

    Does not use board-specific pixel coordinates or marks values.
    Returns x and y separators in original image coordinates.
    """
    gray = _to_gray(image)
    height, width = gray.shape
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(contrast, 40, 120)
    segments = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=max(25, int(width * 0.10)),
        minLineLength=max(35, int(min(height, width) * 0.18)),
        maxLineGap=max(6, int(width * 0.02)),
    )
    if segments is None:
        return [], []
    xs, ys = [], []
    for x1, y1, x2, y2 in segments.reshape(-1, 4):
        dx, dy = abs(int(x2-x1)), abs(int(y2-y1))
        if dy > height * 0.25 and dx <= max(8, dy * 0.07):
            xs.append(int((x1+x2)//2))
        if dx > width * 0.35 and dy <= max(7, dx * 0.045):
            ys.append(int((y1+y2)//2))
    tolerance = max(4, int(width * .012))
    return _cluster_positions(xs, tolerance), _cluster_positions(ys, tolerance)


def _cell_crop(gray, x1, y1, x2, y2):
    # Exclude ruled border pixels so the digit recognizer sees only the text.
    pad = max(1, min(3, int(min(x2-x1, y2-y1) * .075)))
    return gray[max(0,y1+pad):max(0,y2-pad),
                max(0,x1+pad):max(0,x2-pad)]


def _cell_readings(cell, numeric=False):
    if cell.size == 0 or min(cell.shape[:2]) < 5:
        return []
    scale = min(5.0, max(2.5, 120 / max(1, cell.shape[0])))
    up = cv2.resize(cell, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_CUBIC)
    processed = cv2.createCLAHE(clipLimit=3.0,
                                tileGridSize=(8,8)).apply(up)
    config = '-c tessedit_char_whitelist=0123456789' if numeric else ''
    # PSM 6 and 7 are good for single-line totals; 11 for header labels.
    modes = (6,7,8) if numeric else (6,11)
    values = []
    for mode in modes:
        recognized = _tess_text(processed, mode, None if not numeric else '0123456789')
        values.append(norm(recognized))
    return values


def recover_grid_total_cells(image):
    """Extract maximum/obtained from actual labeled TOTAL grid cells.

    Requirements for accepting a pair:
      1. A visible ruled table with a TOTAL/GRAND TOTAL row.
      2. Header cells identify Maximum and Obtained columns.
      3. Separate numeric OCR readings for those two cells.
      4. Obtained <= maximum, and maximum >= 100.
    If any requirement fails, return no evidence (rather than guessing).
    """
    gray = _to_gray(image)
    height, width = gray.shape
    xs, ys = _grid_lines(gray)
    if len(xs) < 3 or len(ys) < 3:
        return {}
    # Prevent huge unrelated regions from being treated as a grid.
    y_spans = [(top, bottom) for top,bottom in zip(ys,ys[1:])
               if 11 <= bottom-top <= height * .15]
    x_spans = [(left,right) for left,right in zip(xs,xs[1:])
               if right-left >= max(22, width * .045)]
    if len(x_spans) < 2:
        return {}
    # Locate TOTAL label in any cell (except column headers).
    total_rows=[]
    for top,bottom in y_spans:
        for left,right in x_spans:
            cell = _cell_crop(gray,left,top,right,bottom)
            reads = _cell_readings(cell,numeric=False)
            if any(re.search(r'\b(?:grand\s+)?total\b|\baggregate\b',
                             text,re.I) for text in reads):
                total_rows.append((top,bottom))
                break
    if not total_rows:
        return {}
    evidence={}
    for top,bottom in total_rows:
        # Read labels above the total row. Columns are identified by their
        # printed headings, never by a hardcoded left/right assumption.
        columns={}
        above = [(a,b) for a,b in y_spans if b <= top and a < top]
        for left,right in x_spans:
            candidates=[]
            for a,b in above[:4] + above[-2:]:
                reads=_cell_readings(_cell_crop(gray,left,a,right,b),numeric=False)
                candidates.extend(reads)
            label=' '.join(candidates).lower()
            if re.search(r'\b(?:maximum|max\.?|full\s+marks)\b',label):
                columns['maximum']=(left,right)
            if re.search(r'\b(?:obtained|secured|scored)\b',label):
                columns['obtained']=(left,right)
        if set(columns) != {'maximum','obtained'} or columns['maximum']==columns['obtained']:
            continue
        values={}
        for key,(left,right) in columns.items():
            # Try raw and enhanced images, with slightly different inner margins.
            # Faint leading digits can disappear with one binarization or crop.
            votes=Counter()
            for margin in (1, 2, 3):
                cell = gray[top+margin:bottom-margin,
                            left+margin:right-margin]
                if cell.size == 0:
                    continue
                up = cv2.resize(cell,None,fx=5,fy=5,
                                interpolation=cv2.INTER_CUBIC)
                versions=(up, cv2.createCLAHE(clipLimit=3,
                          tileGridSize=(8,8)).apply(up))
                for version in versions:
                    for mode in (6,7):
                        reading=norm(_tess_text(version,mode,'0123456789'))
                        if re.fullmatch(r'\d{2,5}',reading):
                            votes[int(reading)] += 1
            if not votes:
                break
            # For otherwise-tied readings prefer complete rather than
            # clipped readings (e.g. 1100 instead of 100).
            best=sorted(votes,key=lambda n:(-votes[n],-len(str(n))))[0]
            if votes[best] < 2:
                break
            values[key]=best
        if (len(values)==2 and 0 <= values['obtained'] <= values['maximum'] and values['maximum'] >= 100):
            pair=(values['obtained'],values['maximum'])
            evidence[pair]=evidence.get(pair,0)+20.0
    return evidence




# ============================================================
# SCALE-INDEPENDENT TABLE LOCATION + CELL OCR
# ============================================================

def locate_ruled_tables(image):
    """Locate ruled grids anywhere on a full document page.

    We use small line kernels rather than requiring table lines to span
    a large fraction of the *entire page*.  That distinction matters
    for certificates where the marks table occupies only part of the page.
    No board-specific coordinates or numeric mark values are assumed.
    """
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    if h < 80 or w < 100:
        return []

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    binary = cv2.threshold(
        clahe, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 28), 1))
    )
    vertical = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 35)))
    )
    merged = cv2.add(horizontal, vertical)
    joined = cv2.morphologyEx(
        merged, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(12, w // 55), max(12, h // 90))
        )
    )
    contours, _ = cv2.findContours(
        joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates = []
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if cw < w * 0.25 or ch < 65 or cw * ch < w * h * 0.015:
            continue
        # Don't treat the whole page border as a marks grid.
        if cw > w * 0.97 and ch > h * 0.88:
            continue
        padx = max(4, int(cw * 0.015))
        pady = max(4, int(ch * 0.02))
        candidates.append((
            max(0, x-padx), max(0, y-pady),
            min(w, x+cw+padx), min(h, y+ch+pady)
        ))
    candidates.sort(key=lambda r: (r[2]-r[0])*(r[3]-r[1]), reverse=True)
    return candidates[:8]


def recover_located_table_marks(image):
    """Find a table first, then apply the existing strict cell reader.

    Only return marks when actual Maximum/Obtained header cells and
    TOTAL cells are independently recognized.  Missing values are not
    filled from defaults, another student's marks, or historical boards.
    """
    votes = defaultdict(float)
    for x1, y1, x2, y2 in locate_ruled_tables(image):
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        # Keep cell OCR bounded on high-resolution scans.
        # The OCR reader magnifies individual cells internally.
        if crop.shape[1] > 700:
            ratio = 700.0 / crop.shape[1]
            crop = cv2.resize(crop, None, fx=ratio, fy=ratio,
                              interpolation=cv2.INTER_AREA)
        for pair, score in recover_grid_total_cells(crop).items():
            votes[pair] += score
    return dict(votes)



# ============================================================
# ADAPTIVE GRID PROJECTION: REAL CELL OCR
# ============================================================

def _projection_peaks(projection, minimum, tolerance):
    """Merge adjacent strong line pixels into one table separator."""
    selected = np.where(projection >= minimum)[0].tolist()
    groups = []
    for value in selected:
        if not groups or value - groups[-1][-1] > max(1, tolerance):
            groups.append([value])
        else:
            groups[-1].append(value)
    return [int(round(np.median(group))) for group in groups]


def recover_projection_table_marks(image):
    """Read TOTAL values from *observed* grid cells, not from board defaults.

    This method works with small tables and uneven scan illumination.
    It needs real row/column separators, printed Maximum/Obtained headers,
    printed TOTAL row, and consistent numeric readings. Nothing is inferred
    from the school board, exam year, or another student's record.
    """
    gray = _to_gray(image)
    height, width = gray.shape
    if height < 100 or width < 140:
        return {}

    # Background-adaptive threshold prevents shaded scans from turning
    # half a page into false table lines.
    block = min(51, max(15, (min(height, width) // 9) | 1))
    dark = 255 - cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block, 12
    )
    hk = max(28, width // 9)
    vk = max(25, height // 8)
    horizontal = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1))
    )
    vertical = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk))
    )
    xs = _projection_peaks(
        (vertical > 0).sum(axis=0),
        max(35, int(height * .42)), 3
    )
    ys = _projection_peaks(
        (horizontal > 0).sum(axis=1),
        max(55, int(width * .52)), 3
    )
    if len(xs) < 3 or len(ys) < 3:
        return {}

    # Reject broken/non-cell geometry, including pure page borders.
    cols = [(a, b) for a, b in zip(xs, xs[1:])
            if b - a >= max(20, width * .045)]
    rows = [(a, b) for a, b in zip(ys, ys[1:])
            if 12 <= b - a <= height * .22]
    if len(cols) < 2 or len(rows) < 2:
        return {}

    def crop_cell(x1, y1, x2, y2):
        margin = max(2, min(4, int((y2-y1)*.10)))
        return gray[y1+margin:y2-margin, x1+margin:x2-margin]

    def text_read(cell, modes=(6, 11)):
        if cell.size == 0 or min(cell.shape[:2]) < 5:
            return ''
        scale = min(4.0, max(2.5, 80.0/max(1, cell.shape[0])))
        up = cv2.resize(cell, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC)
        return ' '.join(norm(_tess_text(up, psm)) for psm in modes)

    # Labels are independent of board and document type. Only inspect
    # the upper rows for column headings and all rows for TOTAL.
    maximum_columns, obtained_columns = set(), set()
    for ci, (x1, x2) in enumerate(cols):
        header_text = []
        for y1, y2 in rows[:min(4, len(rows))]:
            header_text.append(text_read(crop_cell(x1, y1, x2, y2)))
        heading = ' '.join(header_text)
        if re.search(r'\b(?:maximum|max(?:imum)?\.?|full\s+marks)\b',
                     heading, re.I):
            maximum_columns.add(ci)
        if re.search(r'\b(?:obtained|secured|scored)\b',
                     heading, re.I):
            obtained_columns.add(ci)

    if len(maximum_columns) != 1 or len(obtained_columns) != 1:
        return {}
    maximum_col = next(iter(maximum_columns))
    obtained_col = next(iter(obtained_columns))
    if maximum_col == obtained_col:
        return {}

    def number_votes(cell):
        if cell.size == 0 or min(cell.shape[:2]) < 5:
            return Counter()
        up = cv2.resize(cell, None, fx=5, fy=5,
                        interpolation=cv2.INTER_CUBIC)
        # More than one OCR variant, but don't use aggressive CLAHE as
        # the only vote: it can turn 1 into 4 or 7 into 1.
        variants = [up, cv2.threshold(
            up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]]
        votes = Counter()
        for variant in variants:
            for psm in (6, 7, 10):
                reading = norm(_tess_text(variant, psm, '0123456789'))
                if re.fullmatch(r'\d{2,5}', reading):
                    votes[int(reading)] += 1
        return votes

    evidence = defaultdict(float)
    # An aggregate may be on the final row or an earlier subtotal row.
    for y1, y2 in rows:
        row_text = text_read(gray[y1+2:y2-2, xs[0]+2:xs[-1]-2], (6,))
        if not re.search(r'\b(?:grand\s+)?total\b|\baggregate\b',
                         row_text, re.I):
            continue

        values = {}
        for key, ci in [('maximum', maximum_col), ('obtained', obtained_col)]:
            a, b = cols[ci]
            votes = number_votes(crop_cell(a, y1, b, y2))
            if not votes:
                break
            ranked = votes.most_common(2)
            if ranked[0][1] < 2 or (
                len(ranked) > 1 and ranked[0][1] == ranked[1][1]
            ):
                break
            values[key] = ranked[0][0]

        if len(values) == 2 and (
            0 <= values['obtained'] <= values['maximum']
            and values['maximum'] >= 100
        ):
            evidence[(values['obtained'], values['maximum'])] += 30
    return dict(evidence)

def resolve_marks_with_image(lines, tables, items, image_evidence):
    """Combine existing numerical/word evidence with targeted image recovery."""
    evidence = numeric_marks(lines, tables, items)
    for pair, score in image_evidence.items():
        evidence[pair] += score
    words = written_marks(lines)
    if words is not None:
        for pair in evidence:
            evidence[pair] += 7 if pair[0] == words else -12
    ranked = sorted(((pair, score) for pair, score in evidence.items() if score >= 3),
                    key=lambda p: -p[1])
    if ranked:
        pair, score = ranked[0]
        # Conflicting candidates of similar strength => human review.
        if len(ranked) > 1 and ranked[1][1] >= score * .7:
            return None, None, 'Conflicting overall marks from OCR; review required'
        if words is not None and pair[0] != words:
            return None, None, 'Numeric marks disagree with printed marks in words'
        return pair[0], pair[1], None
    if words is not None:
        return words, None, 'Obtained marks read in words; total marks not reliably read'
    return None, None, 'Overall obtained/total marks not legible; review required'


# ============================================================
# GENERAL PURPOSE TOTAL-ROW / SPLIT IDENTITY RECOVERY
# ============================================================
# All decisions below depend on observed document text/geometry. There are no
# student names, board names, or fixed examination maximum values.

def _overall_words_observed(text):
    """Parse complete observed number-word phrases after a marks anchor.

    Tokenize whole words instead of regex alternatives such as 'seven' inside
    'seventy' (which previously misread 774 as 707).
    """
    anchor = re.compile(
        r'\b(?:marks?\s+in\s+words|(?:securing|secured|obtained)\s+marks?)\b', re.I)
    votes = []
    for line in line_list(text):
        match = anchor.search(line)
        if match is None:
            continue
        tail = line[match.end():].lstrip(' :;-()')
        tokens = re.findall(r'[a-z]+', tail.lower().replace('-', ' '))
        phrase = []
        for token in tokens:
            if token in WORDS:
                phrase.append(token)
            elif phrase:
                break
            elif len(phrase) == 0:
                # Allow a brief punctuation/OCR separator, not arbitrary prose.
                break
        if len(phrase) < 2 or phrase[-1] in ('hundred', 'thousand'):
            continue
        number = number_in_words(' '.join(phrase))
        if number is not None:
            votes.append(number)
    return next(iter(set(votes))) if len(set(votes)) == 1 else None


def _total_row_pair_votes(image, words=None):
    """Read printed grand-total fractions using adaptive document-relative ROIs.

    Unlike fixed templates this works on the lower portion of varied marksheet
    layouts, including thin border lines and narrow last columns. A fraction
    must be next to a total-related label, OR independently agree with marks
    written out in words. Any disagreement is left for human review.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    if height < 100 or width < 150:
        return {}
    # Broad lower bands and right-end column; relative to image, not a board.
    regions = [
        gray[int(height*.45):int(height*.85), :],
        gray[int(height*.54):int(height*.83), :],
        gray[int(height*.44):int(height*.82), int(width*.73):],
        gray[int(height*.59):int(height*.75), :],
    ]
    evidence = defaultdict(float)
    for index, crop in enumerate(regions):
        if crop.size == 0:
            continue
        # Avoid massive OCR input sizes on high-resolution scans.
        scale = min(3.0, max(1.2, 2700.0 / max(crop.shape[:2])))
        scaled = cv2.resize(crop, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_CUBIC)
        for psm in (6, 11):
            reading = pytesseract.image_to_string(
                scaled, lang='eng', config=f'--oem 3 --psm {psm}')
            lines = line_list(reading)
            has_total = any(re.search(r'\b(?:grand\s*total|total\s+marks|marks\s+obtained)\b',
                                      line, re.I) for line in lines)
            for li, line in enumerate(lines):
                # Fraction may be on a different row from 'Grand Total'.
                context = ' '.join(lines[max(0,li-3):min(len(lines),li+4)])
                label_near = bool(re.search(
                    r'\b(?:grand\s*total|total\s+marks|marks\s+obtained)\b', context, re.I))
                for ma in re.finditer(
                    r'(?<!\d)(\d{2,5})\s*[/|:]\s*(\d{3,5})(?!\d)', line):
                    obtained, maximum = int(ma[1]), int(ma[2])
                    if not (0 < obtained <= maximum):
                        continue
                    if words is not None and obtained != words:
                        continue
                    # Narrow right-column crops are valid only when the same
                    # obtained value is confirmed in printed words, unless the
                    # TOTAL text is also recognized nearby.
                    if not label_near and words != obtained:
                        continue
                    evidence[(obtained, maximum)] += (8 if label_near else 4)
            if index == 2 and not has_total and words is None:
                continue
    return dict(evidence)


def _image_written_total(image):
    """Independently OCR a lower results-note band for written marks."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if h < 120:
        return None
    band = gray[int(h * .64):int(h * .87), :]
    if not band.size:
        return None
    scale = min(3.0, max(1.0, 2500.0 / max(band.shape[:2])))
    up = cv2.resize(band, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_CUBIC)
    values = []
    for psm in (6, 11):
        reading = pytesseract.image_to_string(up, config=f'--oem 3 --psm {psm}')
        value = _overall_words_observed(reading)
        if value is not None:
            values.append(value)
    return next(iter(set(values))) if len(set(values)) == 1 else None


def _recover_sdo_inline_name(text, current_name, current_parent):
    """Handle borderless result cards with 'STUDENT S/D of PARENT'.

    Candidate must be adjacent to an actual relationship marker. It never
    derives names from a registration record or hardcoded person list.
    """
    pattern = re.compile(
        r'\b(?:S\s*[/\\]\s*D\s*[/\\]\s*O|S\s*[/\\]\s*D\s*(?:of|ot)|'
        r'S\s*[/\\]\s*O|D\s*[/\\]\s*O|son\s*/\s*daughter\s*of)\b', re.I)
    votes = defaultdict(int)
    parents = defaultdict(int)
    for line in line_list(text):
        for match in pattern.finditer(line):
            before = re.sub(r'^.*(?:\bname\s*[:=-]|\bcertified\s+that)\s*', '', line[:match.start()], flags=re.I)
            after = re.split(r'\b(?:of\s*\(\s*institution|registration|roll\s*no|marks)\b',
                             line[match.end():], maxsplit=1, flags=re.I)[0]
            left = name_clean(before)
            right = name_clean(after)
            if left and 1 <= len(left.split()) <= 5:
                votes[left] += 1
            if right and 1 <= len(right.split()) <= 5:
                parents[right] += 1
    # Prefer existing independently-labelled extraction, never override it.
    if not current_name and votes:
        current_name = max(votes, key=votes.get)
    if not current_parent and parents:
        current_parent = max(parents, key=parents.get)
    if current_name == current_parent:
        current_name = None
    return current_name, current_parent


# ============================================================
# TEXT EVIDENCE RESOLUTION (BOARD-INDEPENDENT)
# ============================================================

def _labelled_total_fractions(text):
    """Collect observed aggregate fractions, not subject-row fractions.

    A candidate is accepted only if an aggregate label is in the same OCR
    line, or on an immediately adjacent line. No fixed maximum is assumed.
    """
    votes = defaultdict(float)
    lines = line_list(text)
    label = re.compile(
        r'\b(?:grand\s*total|total\s*marks(?:\s*obtained)?|'
        r'total\s*marks\s*obtained|marks\s*(?:improved|obtained|secured)|'
        r'aggregate\s*marks)\b', re.I)
    pattern = re.compile(r'(?<!\d)(\d{2,5})\s*[/\\|:]\s*(\d{3,5})(?!\d)')
    for i, line in enumerate(lines):
        same = bool(label.search(line))
        near = (bool(label.search(lines[i-1])) if i > 0 else False) or (
            bool(label.search(lines[i+1])) if i + 1 < len(lines) else False)
        if not (same or near):
            continue
        for match in pattern.finditer(line):
            obtained, maximum = map(int, match.groups())
            if 0 < obtained <= maximum <= 99999:
                votes[(obtained, maximum)] += 10 if same else 4
    return dict(votes)


def _pick_labelled_total(text, prior_obtained=None, prior_maximum=None):
    """Prefer corroborated, explicitly labelled totals over weak OCR guesses.

    No overriding with an ambiguous or contradictory candidate.
    """
    votes = _labelled_total_fractions(text)
    if not votes:
        return None
    ranked = sorted(votes.items(), key=lambda item: -item[1])
    pair, score = ranked[0]
    if len(ranked) > 1 and ranked[1][1] >= score * .75:
        return None
    written = _overall_words_observed(text)
    if written is not None and written != pair[0]:
        return None
    if (prior_obtained is not None and prior_maximum is not None
            and (int(prior_obtained), int(prior_maximum)) != pair
            and score < 20):
        return None
    return pair


def _name_from_clean_labelled_lines(text, current=None):
    """Extract student name by agreement between independently labelled OCR passes.

    Uses only document OCR. Never copies the registered applicant's name.
    The shorter observed candidate wins over an apparent extension containing
    scanner/table noise *only when supported by at least one other reading*.
    """
    label = re.compile(
        r"\b(?:candidate(?:['’]s)?|student(?:['’]s)?|applicant(?:['’]s)?)"
        r"\s+(?:full\s+)?name\s*[:=\-]?\s*", re.I)
    sightings = Counter()
    for line in line_list(text):
        if PARENT.search(line):
            continue
        match = label.search(line)
        if not match:
            continue
        value = line[match.end():]
        # Stop at a separate field or table column, not at arbitrary letters.
        value = re.split(
            r"\b(?:father(?:'s)?\s+name|district|group|roll\s*no|"
            r"registration|session|b\.?form|result|exam(?:ination)?)\b"
            r"|[|;]|\s{3,}", value, maxsplit=1, flags=re.I)[0]
        cleaned = name_clean(value)
        if cleaned and 2 <= len(cleaned.split()) <= 6:
            sightings[cleaned] += 1
    if not sightings:
        return current
    # Compare all observed names token-by-token. In a noisy extension,
    # clean trailing words may have no support in the other readings.
    ranked = []
    for candidate, freq in sightings.items():
        tokens = candidate.split()
        agreement = sum(
            count * sum(a == b for a, b in zip(tokens, other.split()))
            for other, count in sightings.items()
        )
        extension_support = sum(
            count for other, count in sightings.items()
            if other.startswith(candidate + ' ')
        )
        # A shorter *observed* candidate receives support from longer variants.
        # Unobserved prefixes are never invented.
        score = 5 * freq + 2 * agreement + 11 * extension_support
        ranked.append((score, freq, -len(tokens), candidate))
    ranked.sort(reverse=True)
    chosen = ranked[0][3]
    if current and chosen != current and not (
        current.startswith(chosen + ' ') or sightings[chosen] >= 2
    ):
        return current
    return chosen


def _board_from_clean_heading(text, current=None):
    """Recover observed board heading, excluding nearby result metadata.

    No board-name, city, or student-specific lookup table. Generic education
    vocabulary may be normalized only when a sufficiently close OCR token is
    actually present; geographic words must be observed in OCR.
    """
    from difflib import SequenceMatcher
    boundary = re.compile(
        r'\b(?:result\s*(?:intimation|card)|serial\s*no|'
        r'certificate\s*(?:no|number)|roll\s*(?:no|number)|'
        r'higher\s+secondary\s+school|secondary\s+school\s+certificate|'
        r'exam(?:ination)?|mac\s*[-:]|marks\s*obtained|'
        r'candidate(?:\W+s)?\s+name)\b', re.I)
    lines = line_list(text)
    hits = Counter()
    for i, line in enumerate(lines):
        match = re.search(r'\b(?:federal\s+)?board\s+of\b', line, re.I)
        if not match:
            continue
        section = boundary.split(line[match.start():], maxsplit=1)[0]
        # Sometimes EDUCATION and city wrap to the next OCR line.
        if not re.search(r'\beducation\b', section, re.I) and i + 1 < len(lines):
            nxt = lines[i+1]
            if not boundary.search(nxt) and len(nxt) < 90:
                section += ' ' + nxt
        section = norm(re.sub(r'[^A-Za-z &,.\-]', ' ', section)).strip(' ,.-')
        if section and len(section) < 145:
            hits[section.upper()] += 1
    if current:
        section = boundary.split(str(current), maxsplit=1)[0]
        section = norm(re.sub(r'[^A-Za-z &,.\-]', ' ', section)).strip(' ,.-')
        if section:
            hits[section.upper()] += 1
    if not hits:
        return None

    generic = {'INTERMEDIATE', 'SECONDARY', 'EDUCATION'}
    def closest(token, target):
        return SequenceMatcher(None, token, target).ratio() >= .78

    ranked = []
    for candidate, count in hits.items():
        tokens = re.findall(r'[A-Z]{3,}', candidate)
        structure = sum(any(closest(t, term) for t in tokens) for term in generic)
        noise = len(re.findall(r'\b(?:FE|OS|ATE|AOE|YI|JUCATION|INTERMEDL)\b', candidate))
        ranked.append((structure * 12 + count * 5 - noise * 8, count, -len(candidate), candidate))
    ranked.sort(reverse=True)
    best = ranked[0][3]
    tokens = re.findall(r'[A-Z]{3,}', best)
    if not ('BOARD' in tokens and sum(any(closest(t, x) for t in tokens) for x in generic) >= 2):
        return None

    # Use the generic board-family normalization ONLY if three structural
    # terms were actually observed in the headings across OCR passes.
    all_tokens = [w for v in hits for w in re.findall(r'[A-Z]{3,}', v)]
    structural = all(any(closest(t, term) for t in all_tokens) for term in generic)
    if structural and not any('FEDERAL' in v for v in hits):
        # The location is never guessed: require an OCR-observed uppercase
        # word adjacent to EDUCATION or following a board heading comma.
        locations = Counter()
        for candidate, count in hits.items():
            m = re.search(r'EDUCATION\s*[,.:]?\s*([A-Z]{5,})', candidate)
            if m:
                city = m.group(1)
                if city not in {'RESULT', 'HIGHER', 'SCHOOL', 'BOARD', 'SERIAL', 'FIRST', 'ANNUAL'}:
                    locations[city] += count
        # An untruncated location is preferred if several sightings share
        # suffixes (e.g. a dropped leading letter in a noisy scan).
        if locations:
            city = max(locations, key=lambda x: (sum(n for y,n in locations.items() if y.endswith(x)), len(x), locations[x]))
            fuller = [x for x in locations if x.endswith(city)]
            if fuller:
                city = max(fuller, key=lambda x: (len(x), locations[x]))
            return 'BOARD OF INTERMEDIATE & SECONDARY EDUCATION, ' + city
    return best




def _parent_from_clean_labelled_lines(text, current=None):
    """Consensus across observed father's/parent's name readings.

    Do not trim an unfamiliar surname or trailing name unless a shorter
    complete reading actually occurs under the SAME parent label.
    """
    label = re.compile(
        r"\b(?:father(?:['’]s)?|mother(?:['’]s)?|parent(?:['’]s)?)\s*name\s*[:=\-]?\s*"
        r"|\bname\s+of\s+(?:father|mother|parent)\s*[:=\-]?\s*",
        re.I,
    )
    sightings = Counter()
    for line in line_list(text):
        match = label.search(line)
        if not match:
            continue
        candidate = re.split(
            r"\b(?:candidate(?:'s)?\s+name|student(?:'s)?\s+name|district|"
            r"registration|roll\s*no|group|session|b\.?form|result|exam)\b|[|;]",
            line[match.end():], maxsplit=1, flags=re.I,
        )[0]
        cleaned = name_clean(candidate)
        if cleaned:
            sightings[cleaned] += 1
    if not sightings:
        return current
    # If a clean shorter reading exists, noisy versions that begin with it
    # provide supporting evidence, not a reason to preserve a random suffix.
    ranked = []
    for candidate, freq in sightings.items():
        tokens = candidate.split()
        support = sum(n for other, n in sightings.items()
                      if other == candidate or other.startswith(candidate + ' '))
        # Never create an unobserved truncated name.
        ranked.append((support, freq, -len(tokens), candidate))
    ranked.sort(reverse=True)
    selected = ranked[0][-1]
    if current and selected != current:
        # Avoid replacing a plausible unrelated name unless the evidence is
        # an observed prefix/extension or independent repetition.
        if not (current.startswith(selected + ' ') or
                selected.startswith(current + ' ') or sightings[selected] >= 2):
            return current
    return selected


def _board_from_supported_location(text, current=None):
    """Reconcile board-city OCR fragments without a city-name dictionary.

    A city spelling must be observed in a board heading OR assembled from two
    independently observed, overlapping fragments. A single ``HAWALPUR`` is
    not enough evidence to invent its leading character.
    """
    from collections import Counter
    base = _board_from_clean_heading(text, current)
    if not base or not re.search(r"\bBOARD\s+OF\b", base, re.I):
        return base
    if re.search(r"\bFEDERAL\b", base, re.I):
        return base
    if not re.search(r"BOARD\s+OF\s+INTERMEDIATE\s*&\s*SECONDARY\s+EDUCATION", base, re.I):
        return base

    stop = re.compile(
        r"\b(?:RESULT\s*(?:INTIMATION|CARD)|SERIAL|HIGHER\s+SECONDARY|"
        r"EXAM(?:INATION)?|ROLL\s*NO|CERTIFICATE|MAC\s*[-:])\b", re.I)
    excluded = {"RESULT", "HIGHER", "SCHOOL", "BOARD", "SERIAL", "ANNUAL",
                "FIRST", "MARKS", "CERTIFICATE", "INTIMATION", "SECONDARY"}
    locations = Counter()

    # Parse each OCR observation on its own line. No external lookup is used.
    # Some OCR engines split EDUCATION and the city across two lines.
    lines = line_list(text)
    for i, line in enumerate(lines):
        if not re.search(r"\bBOARD\s+OF\b", line, re.I):
            continue
        section = stop.split(line, maxsplit=1)[0]
        if i + 1 < len(lines) and not re.search(r"EDUCATION\s*[,.:;]?\s*[A-Z]{5,}", section, re.I):
            nxt = lines[i + 1]
            if len(nxt) < 75 and not stop.search(nxt):
                section += ' ' + nxt
        match = re.search(r"\bEDUCATION\s*[,.:;\-]?\s*([A-Za-z]{5,})", section, re.I)
        if match:
            word = match.group(1).upper()
            if word not in excluded:
                locations[word] += 1

    # The previously selected heading is only a candidate, not independent
    # evidence of a missing character; it originates from these same passes.
    match = re.search(r"\bEDUCATION\s*[,.:;\-]?\s*([A-Za-z]{5,})", base, re.I)
    base_city = match.group(1).upper() if match else None
    if base_city and base_city not in locations and base_city not in excluded:
        locations[base_city] += 1
    if not locations:
        return base

    # Prefer a complete observed spelling when smaller fragments match it.
    def supported(word):
        return sum(count for part, count in locations.items()
                   if part == word or (len(part) >= 5 and part in word))

    observed = sorted(locations, key=lambda x: (supported(x), len(x)), reverse=True)
    best = observed[0]

    # Reconstruct only if TWO separately observed fragments overlap by >= 4
    # characters and the resulting word is consistent with all fragments.
    # Example: ``BAHAWAL`` + ``HAWALPUR`` -> ``BAHAWALPUR``.
    candidates = []
    for left in locations:
        for right in locations:
            if left == right or len(left) < 6 or len(right) < 6:
                continue
            for overlap in range(min(len(left), len(right)) - 1, 3, -1):
                if left.endswith(right[:overlap]):
                    assembled = left + right[overlap:]
                    if (len(assembled) <= 32 and len(assembled) > len(best)
                            and all(piece in assembled for piece in (left, right))):
                        candidates.append((assembled, locations[left] + locations[right], overlap))
                    break

    # Do not prefer stitched evidence over a fully observed word of the same
    # spelling; only use it if it extends the current truncated city.
    for assembled, support, overlap in sorted(candidates,
                                               key=lambda r: (r[1], r[2], len(r[0])), reverse=True):
        if (base_city and base_city in assembled and assembled != base_city
                and (best in assembled or best == base_city)):
            best = assembled
            break

    # Never select an unrelated city because it happened to appear in another
    # OCR region. A refinement must contain the previous city as a fragment.
    if base_city and best != base_city and base_city not in best:
        return base
    return 'BOARD OF INTERMEDIATE & SECONDARY EDUCATION, ' + best


# ============================================================
# OPTIONAL BOARD AUTHORITY VALIDATION (OFFLINE, DATA-DRIVEN)
# ============================================================

def _validate_board_with_offline_cities(board):
    """Validate a board-city token against a packaged offline geographic gazetteer.

    No board_registry.csv, cloud requests, or student-specific corrections.
    Only consider Pakistani cities when an observed BOARD OF INTERMEDIATE &
    SECONDARY EDUCATION heading is present. On ambiguity, retain OCR text.

    Requires `pip install geonamescache` in the OCR environment.
    """
    if not board:
        return board
    match = re.search(
        r"\bBOARD\s+OF\s+INTERMEDIATE\s*&\s*SECONDARY\s+EDUCATION\s*[,.:;\-]?\s*([A-Z][A-Z\s-]{3,40})",
        str(board), re.I,
    )
    if not match or re.search(r"\bFEDERAL\b", str(board), re.I):
        return board

    observed = re.sub(r"[^A-Z]", "", match.group(1).upper())
    if len(observed) < 6 or len(observed) > 26:
        return board

    try:
        import geonamescache
    except ImportError:
        # Fail safely, without breaking the student's existing OCR workflow.
        return board

    from difflib import SequenceMatcher
    from functools import lru_cache

    @lru_cache(maxsize=1)
    def pakistani_city_names():
        gc = geonamescache.GeonamesCache()
        # The package ships its gazetteer locally; it does not make API calls.
        names = set()
        for city in gc.get_cities().values():
            if city.get('countrycode') == 'PK':
                name = re.sub(r'[^A-Z]', '', str(city.get('name', '')).upper())
                if len(name) >= 6:
                    names.add(name)
        return tuple(sorted(names))

    cities = pakistani_city_names()
    if not cities:
        return board

    ranking = []
    for city in cities:
        score = SequenceMatcher(None, observed, city).ratio()
        if observed == city:
            return 'BOARD OF INTERMEDIATE & SECONDARY EDUCATION, ' + city
        # A dropped leading letter or two is common in scanned headings.
        # Require a sufficiently long identical suffix to avoid guesswork.
        suffix = 0
        for x, y in zip(observed[::-1], city[::-1]):
            if x != y:
                break
            suffix += 1
        if score >= 0.85 and suffix >= 6 and abs(len(city)-len(observed)) <= 2:
            ranking.append((score, suffix, city))

    ranking.sort(reverse=True)
    if not ranking:
        return board
    if len(ranking) > 1 and ranking[0][0] - ranking[1][0] < 0.07:
        return board
    # Returns a normalized spelling only when the offline data provides a
    # uniquely close completion of letters actually seen in the document.
    return 'BOARD OF INTERMEDIATE & SECONDARY EDUCATION, ' + ranking[0][2]




def _reconcile_labelled_student_name(raw_text, selected=None):
    """Use repeated *observed* labelled candidate names, not applicant data.

    In particular, OCR decorations following the printed name must not beat an
    identical clean reading from another OCR pass.  No name dictionary.
    """
    name_label = re.compile(
        r"\b(?:candidate|student|applicant)(?:['’]s)?\s+(?:full\s+)?name\s*[:=\-]?\s*",
        re.I,
    )
    boundary = re.compile(
        r"\b(?:father(?:['’]s)?\s*name|district|registration|roll\s*no|"
        r"group|session|b\.?form|result|exam(?:ination)?)\b|[|;,]",
        re.I,
    )
    observed = Counter()
    lines = line_list(raw_text)
    for i, line in enumerate(lines):
        m = name_label.search(line)
        if not m or PARENT.search(line):
            continue
        after = line[m.end():].lstrip(' _:-|.\\')
        # Layout OCR may put the value immediately on the following line.
        if not after and i+1 < len(lines):
            after = lines[i+1]
        candidate = name_clean(boundary.split(after, maxsplit=1)[0])
        if candidate and 2 <= len(candidate.split()) <= 6:
            observed[candidate] += 1
    if not observed:
        return selected
    # One clean *observed* prefix supported by other scans beats their
    # longer corrupted versions. Prefer a recurring complete reading.
    ranked = []
    for candidate, frequency in observed.items():
        support = sum(freq for other, freq in observed.items()
                      if other == candidate or other.startswith(candidate + ' '))
        ranked.append((support, frequency, -len(candidate.split()), candidate))
    ranked.sort(reverse=True)
    best = ranked[0][3]
    # Avoid replacing an unrelated recognized name on one isolated pass.
    if selected and best != selected:
        if not (selected.startswith(best + ' ') or best.startswith(selected + ' ') or
                observed[best] >= 2):
            return selected
    return best


def _reconcile_board_heading_from_observed_text(raw_text, selected=None):
    """Recover complete city from printed board-heading OCR observations.

    Require EDUCATION and city in the same OCR line; an unconnected city from
    the candidate's address is *never* used.  A candidate may only extend the
    currently selected city; the observed spelling must be supported in text.
    No CSV, gazetteer, geonames, or board-specific spelling is required.
    """
    if not selected or not re.search(r'\bBOARD\s+OF\s+INTERMEDIATE\s*&\s*SECONDARY\s+EDUCATION\b', selected, re.I):
        return selected
    if re.search(r'\bFEDERAL\b', selected, re.I):
        return selected
    m = re.search(r'\bEDUCATION\s*[,.:;\-]?\s*([A-Z]{5,})', selected.upper())
    if not m:
        return selected
    existing = m.group(1)
    barred = {'RESULT', 'SERIAL', 'HIGHER', 'SCHOOL', 'FIRST', 'ANNUAL', 'MAC', 'CERTIFICATE'}
    observed = Counter()
    for line in line_list(raw_text):
        # Keep location linked to EDUCATION heading, not address/remarks.
        for hit in re.finditer(r'\bEDUCATION\s*[,.:;\-]?\s*([A-Z]{5,})', line.upper()):
            value = hit.group(1)
            if value not in barred and len(value) <= 30:
                observed[value] += 1
    if not observed:
        return selected
    # If OCR shows BAHAWALPUR and selected HAWALPUR or BAHAWAL,
    # use the *observed* complete word rather than inventing letters.
    extensions = [(len(city), count, city) for city, count in observed.items()
                  if city != existing and len(city) > len(existing) and
                  (city.startswith(existing) or city.endswith(existing))]
    if not extensions:
        return selected
    # Avoid ambiguous corrections to equally plausible different locations.
    extensions.sort(reverse=True)
    complete = extensions[0][2]
    if len(extensions) > 1 and extensions[1][0] == extensions[0][0] and extensions[1][2] != complete:
        return selected
    return re.sub(r'(\bEDUCATION\s*[,.:;\-]?\s*)[A-Z]{5,}',
                  lambda match: match.group(1) + complete, selected, count=1, flags=re.I)



# ============================================================
# HEADER-REGION OCR (board-independent, offline, evidence only)
# ============================================================

def _header_region_readings(original, page_items=None):
    """Read the document heading separately, without table OCR clutter.

    Region boundary is derived from detected text positions when possible;
    otherwise a relative image-height fallback is used. No board template or
    student-specific coordinates are involved.
    """
    gray = _to_gray(original)
    h, w = gray.shape[:2]
    if h < 110 or w < 180:
        return []
    page_items = page_items or []
    table_positions = [int(item['y1']) for item in page_items
                       if 'y1' in item and re.search(
                           r'\b(?:detail\s+of\s+marks|subject\s*[-:]?\s*wise|subject\s*\(s\)|'
                           r'subjects?\s*marks|marks\s+obtained)\b',
                           str(item.get('text', '')), re.I)
                       and h * .18 <= int(item['y1']) <= h * .95]
    boundary = min(table_positions) if table_positions else int(h * .58)
    boundary = max(int(h * .30), min(int(h * .83), boundary))
    # Header-only and title-only passes. Title-only is important for ornate
    # board headings that become garbled when the entire marks table is read.
    regions = [gray[:boundary, :], gray[:max(70, int(boundary * .48)), :]]
    seen = set()
    readings = []
    for idx, crop in enumerate(regions):
        if crop.size == 0:
            continue
        max_width = 1900
        factor = min(2.6, max(1.0, 1550 / max(w, 1)))
        if w * factor > max_width:
            factor = max_width / w
        expanded = cv2.resize(crop, None, fx=factor, fy=factor,
                              interpolation=cv2.INTER_CUBIC) if factor > 1.01 else crop
        # Both variants, but avoid expensive duplicate full-page inference.
        images = [expanded]
        if idx == 1:
            images.append(cv2.createCLAHE(clipLimit=2.0,
                          tileGridSize=(8, 8)).apply(expanded))
        for version in images:
            for psm in ((6, 11) if idx == 0 else (6,)):
                text = _tess_text(version, psm)
                if text.strip() and text not in seen:
                    readings.append(text)
                    seen.add(text)
    return readings


def _observed_labelled_value(readings, label, forbidden=None):
    """Choose a short complete name supported by OCR header observations.

    A shorter reading is chosen only when it appears as an independent
    observation. This prevents dropping legitimate longer family names.
    """
    forbidden = forbidden or re.compile(r'\b(?:group|district|registration|roll|exam|session|result|form)\b', re.I)
    counts = Counter()
    label_re = (re.compile(r"\b(?:candidate|student|applicant)(?:['’]s)?\s+name\s*[:=.-]?", re.I)
                if label == 'student' else
                re.compile(r"\b(?:father(?:['’]s)?|mother(?:['’]s)?|parent(?:['’]s)?)\s*name\s*[:=.-]?", re.I))
    other_label = PARENT if label == 'student' else STUDENT
    for passage in readings:
        lines = line_list(passage)
        for index, line in enumerate(lines):
            m = label_re.search(line)
            if not m or (label == 'student' and other_label.search(line)):
                continue
            remainder = line[m.end():].lstrip(' :._-\\|')
            remainder = re.split(r'\b(?:father|mother|candidate|district|group|registration|roll|session|'
                                 r'form|result|remarks|school)\b|[|;,]', remainder,
                                 maxsplit=1, flags=re.I)[0]
            options = [remainder]
            if not remainder.strip() and index + 1 < len(lines):
                options.append(lines[index + 1])
            for candidate in options:
                if forbidden.search(candidate):
                    continue
                cleaned = name_clean(candidate)
                if cleaned and 2 <= len(cleaned.split()) <= 6:
                    counts[cleaned] += 1
    if not counts:
        return None
    scored = []
    for candidate, count in counts.items():
        prefix_support = sum(v for other, v in counts.items()
                             if other == candidate or other.startswith(candidate + ' '))
        # Clean exactly observed reading, with prefix evidence from noisy scans.
        scored.append((prefix_support, count, -len(candidate.split()), -len(candidate), candidate))
    scored.sort(reverse=True)
    best = scored[0][-1]
    # Do not accept a single unsupported candidate from a multi-pass OCR job.
    if len(readings) > 1 and scored[0][0] < 2:
        return None
    return best


def _observed_board_heading(readings):
    """Recover only a board heading printed in OCR text from the image.

    No gazetteer, CSV, or predefined city names. For generic BISE wording,
    normalize the standard structural connectors when the actual OCR supports
    INTERMEDIATE + SECONDARY + EDUCATION in the same heading.
    """
    candidates = Counter()
    for text in readings:
        for line in line_list(text):
            m = re.search(r'\b(?:federal\s+)?board\s+of\b', line, re.I)
            if not m:
                continue
            segment = line[m.start():]
            segment = re.split(r'\b(?:result\s*(?:intimation|card)|serial\s*no|'
                               r'mac\s*[-:]|higher\s+secondary|roll\s*no|'
                               r'certificate|exam(?:ination)?)\b', segment,
                               maxsplit=1, flags=re.I)[0]
            segment = norm(re.sub(r'[^A-Za-z0-9&,. \-]', ' ', segment)).upper().strip(' ,.-')
            if len(segment) < 20 or len(segment) > 160:
                continue
            has_inter = re.search(r'\bINTERMEDIAT[A-Z]*\b', segment) is not None
            has_secondary = 'SECONDARY' in segment or 'SECOMDARY' in segment
            has_education = 'EDUCATION' in segment or 'EDUCAT' in segment
            if not (has_secondary and has_education):
                continue
            if 'FEDERAL' in segment:
                # Federal and provincial boards are not interchangeable.
                candidates[segment] += 1
                continue
            if not has_inter:
                continue
            # Accept joined OCR words, e.g. SECONDARYEDUCATION.
            city_hit = re.search(r'EDUCATION\s*[,.:;\-]?\s*([A-Z]{5,28})', segment)
            if not city_hit:
                continue
            city = city_hit.group(1)
            if city in {'RESULT', 'SERIAL', 'HIGHER', 'SCHOOL', 'CERTIFICATE', 'EXAMINATION'}:
                continue
            candidates['BOARD OF INTERMEDIATE & SECONDARY EDUCATION, ' + city] += 1
    if not candidates:
        return None
    # Prefer full observed spelling when prefix/suffix alternatives appear.
    ranked = sorted(candidates.items(), key=lambda kv: (kv[1], len(kv[0])), reverse=True)
    best = ranked[0][0]
    for candidate, count in ranked:
        if candidate.startswith('BOARD OF INTERMEDIATE & SECONDARY EDUCATION, '):
            city = candidate.rsplit(', ', 1)[-1]
            base = best.rsplit(', ', 1)[-1]
            if len(city) > len(base) and (city.startswith(base) or city.endswith(base)):
                best = candidate
    return best


def _regional_header_fields(original, page_items):
    readings = _header_region_readings(original, page_items)
    return {
        'student_name': _observed_labelled_value(readings, 'student'),
        'father_name': _observed_labelled_value(readings, 'father'),
        'board_name': _observed_board_heading(readings),
        'readings': readings,
    }


def _final_student_name_consensus(raw_text, regional_headers, selected):
    """Resolve *labelled* name readings after all OCR sources are merged.

    Only prefer a shorter name if it was actually seen under a name label
    independently. Never remove an arbitrary final word based on its length.
    This protects legitimate multi-part surnames and avoids applicant-name
    lookup or board-specific assumptions.
    """
    name_label = re.compile(
        r"\b(?:candidate|student|applicant)(?:['’]s)?\s+(?:full\s+)?name\s*[:=.-]?",
        re.I,
    )
    other_label = re.compile(
        r"\b(?:father(?:['’]s)?|mother(?:['’]s)?|parent(?:['’]s)?)\s*name\b"
        r"|\b(?:district|group|roll\s*no|registration|session|result)\b",
        re.I,
    )
    sightings = Counter()
    passages = [raw_text]
    for header in regional_headers:
        passages.extend(header.get('readings') or [])
    for passage in passages:
        lines = line_list(passage)
        for idx, line in enumerate(lines):
            match = name_label.search(line)
            if not match or PARENT.search(line):
                continue
            tail = line[match.end():].lstrip(' :._-|\\')
            if not tail.strip() and idx + 1 < len(lines):
                tail = lines[idx + 1]
            tail = other_label.split(tail, maxsplit=1)[0]
            tail = re.split(r'[|;,]', tail, maxsplit=1)[0]
            candidate = name_clean(tail)
            if candidate and 2 <= len(candidate.split()) <= 6:
                sightings[candidate] += 1
    if not sightings:
        return selected

    # Pick a real shorter observation only when it is reinforced by a longer,
    # prefix-sharing reading (the unsupported trailing OCR noise). Tie-breaking
    # favours actual observations, not a newly constructed name.
    candidates = []
    for name, frequency in sightings.items():
        supporting_extensions = sum(
            count for other, count in sightings.items()
            if other.startswith(name + ' ')
        )
        # A shorter observation plus an extension supports the common prefix,
        # but an isolated short observation cannot truncate a long family name.
        if supporting_extensions and frequency >= 1:
            candidates.append((frequency + supporting_extensions,
                               frequency, -len(name.split()), name))
    if candidates:
        candidates.sort(reverse=True)
        chosen = candidates[0][-1]
        if selected and selected != chosen and not (
            selected.startswith(chosen + ' ') or selected == chosen
        ):
            return selected
        return chosen

    # If clean candidate repeated on its own, it can correct an OCR suffix.
    repeated = sorted(((count, -len(name.split()), name)
                       for name, count in sightings.items() if count >= 2), reverse=True)
    if repeated:
        chosen = repeated[0][-1]
        if selected and selected != chosen and not selected.startswith(chosen + ' '):
            return selected
        return chosen
    return selected



# ============================================================
# CONSERVATIVE MULTI-PASS IDENTITY CONSENSUS
# ============================================================

def _identity_observations(raw_text, regional_headers, field):
    """Collect only names actually printed next to the right identity label.

    Handles both result cards (Candidate's Name / Father's Name) and
    certificates (Certified that / Son or Daughter of). Never uses the
    applicant's registered name or a list of specific people.
    """
    if field == 'student_name':
        label = re.compile(
            r"\b(?:candidate|student|applicant)(?:['’]s)?\s+(?:full\s+)?name\b"
            r"|\bname\s+of\s+(?:the\s+)?(?:candidate|student|applicant)\b"
            r"|\bcertif(?:ied|y)\s+that\b", re.I)
    else:
        label = re.compile(
            r"\b(?:father(?:['’]s)?|mother(?:['’]s)?|parent(?:['’]s)?)\s*name\b"
            r"|\b(?:son|daughter)\s*/\s*(?:son|daughter)?\s*of\b"
            r"|\bson\s*/\s*daughterof\b"
            r"|\b(?:son|daughter)\s+of\b", re.I)
    stop = re.compile(
        r"\b(?:district|group|registration|roll\s*no|b\.?form|session|"
        r"result|remarks|examination|certificate|father|mother|candidate|"
        r"student|parent|printed\s+by|has\s+qualified|as\s+per)\b|[|;,]", re.I)
    observations = Counter()
    passages = [raw_text] + [reading for hdr in regional_headers
                            for reading in (hdr.get('readings') or [])]
    for passage in passages:
        lines = line_list(passage)
        for idx, line in enumerate(lines):
            m = label.search(line)
            if not m:
                continue
            # A student's generic 'name' match must not steal father's text.
            if field == 'student_name' and PARENT.search(line):
                continue
            if field == 'father_name' and re.search(r'\bcertif(?:ied|y)\s+that\b', line, re.I):
                continue
            remainder = stop.split(line[m.end():].lstrip(' :._-|\\'), maxsplit=1)[0]
            if not remainder.strip() and idx + 1 < len(lines):
                next_line = lines[idx + 1]
                if not (STUDENT.search(next_line) or PARENT.search(next_line)
                        or BOARD.search(next_line) or ROLL.search(next_line)
                        or REG.search(next_line) or EXAM.search(next_line)):
                    remainder = stop.split(next_line, maxsplit=1)[0]
            candidate = name_clean(remainder)
            if candidate and (2 <= len(candidate.split()) <= 6 or
                              (field == 'father_name' and len(candidate.split()) == 1
                               and len(candidate) >= 9)):
                observations[candidate] += 1
    return observations


def _select_identity_observation(sightings, selected):
    """Prefer independently observed clean OCR text over noisy extensions.

    A word boundary is restored only if some OCR reading shows those spaces.
    A suffix is removed only if the shorter identity is observed, or an
    observed compact spelling corroborates the shorter prefix. Genuine
    three-/four-part names stay intact without such counter-evidence.
    """
    if not sightings:
        return selected

    def compact(value):
        return re.sub(r'[^A-Z]', '', str(value or '').upper())

    # The same person can appear as GHULAMMUSTAFA and GHULAM MUSTAFA.
    # Choose the clearest observed *spaced* representation for that spelling.
    by_compact = defaultdict(list)
    for value in sightings:
        by_compact[compact(value)].append(value)
    canonical = {}
    for spelling, forms in by_compact.items():
        canonical[spelling] = max(forms, key=lambda v: (
            len(v.split()), sightings[v], -len(v)))

    # A joined OCR name can verify the base of a spaced OCR name whose
    # final tiny token is likely an artifact. Restore spacing from evidence.
    for longer in sightings:
        words = longer.split()
        if len(words) >= 3 and len(words[-1]) <= 2:
            base = ' '.join(words[:-1])
            if compact(base) in by_compact and any(
                compact(v) == compact(base) and len(v.split()) == 1
                for v in sightings
            ):
                if selected is None or compact(selected) in (compact(longer), compact(base)):
                    return base

    # A shorter observed name may beat a longer noisy string if the extra
    # suffix is contradicted by another OCR pass. No suffix word is hardcoded.
    supported = Counter()
    for spelling, forms in by_compact.items():
        candidate = canonical[spelling]
        supported[candidate] += sum(sightings[f] for f in forms)

    for longer in sightings:
        tokens = longer.split()
        # A joined observation corroborates the base of a spaced reading
        # with a *single-character* OCR tail. Use spacing actually seen.
        if len(tokens) >= 3 and len(tokens[-1]) <= 2:
            base = ' '.join(tokens[:-1])
            if compact(base) in canonical:
                supported[base] += sightings[longer] + sum(
                    sightings[f] for f in by_compact[compact(base)])

        for cut in range(2, len(tokens)):
            shorter = ' '.join(tokens[:cut])
            shorter_key = compact(shorter)
            if shorter_key in canonical:
                clean = canonical[shorter_key]
                # A short alternative genuinely observed in another OCR pass.
                supported[clean] += sightings[longer]

    ranked = sorted(supported, key=lambda v: (
        -supported[v], -sum(sightings.get(x, 0) for x in by_compact[compact(v)]),
        len(v.split()), v))
    best = ranked[0]

    if not selected:
        return best
    current_key = compact(selected)
    best_key = compact(best)
    if current_key == best_key:
        return canonical.get(best_key, selected)

    # Restrict changes to compatible OCR variations; do not merge two
    # unrelated identities even if some arbitrary name has more OCR votes.
    if current_key.startswith(best_key) and best_key in canonical:
        if len(current_key) > len(best_key):
            return best
    if best_key.startswith(current_key) and current_key in canonical:
        # Don't append a third name just because a noisy longer OCR line won.
        return canonical[current_key]
    return selected


def _final_both_names(raw_text, regional_headers, result):
    for field in ('student_name', 'father_name'):
        observations = _identity_observations(raw_text, regional_headers, field)
        result[field] = _select_identity_observation(observations, result.get(field))
    return result


def analyze_document(filename, data, doc_type, use_gemini=False):
    """Drop-in Streamlit entry point. `use_gemini` intentionally ignored."""
    all_text, all_items, all_tables, qualities, confidences, engines = [], [], [], [], [], []
    image_evidence = defaultdict(float)
    regional_headers = []
    pages = load_pages(filename, data)
    for page_index, (original, embedded) in enumerate(pages):
        enhanced, quality = prepare_image(original)
        qualities.append(quality)
        bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR) if enhanced.ndim == 2 else enhanced
        page_items = []
        blocks = [embedded or '']
        # read_layout already performs Tesseract PSM 6 + 11.  Do not
        # repeat these two full-page passes in this function.
        print(f'[AMIS OCR] Page {page_index + 1}/{len(pages)}: layout started', flush=True)
        try:
            layout = read_layout(bgr, prefer_paddle=True)
            page_items.extend(layout.get('lines') or [])
            all_tables.extend(layout.get('tables') or [])
            if layout.get('confidence', 0) > 0:
                confidences.append(float(layout['confidence']))
            engines.append(layout.get('engine', 'Local OCR'))
        except Exception as exc:
            print('[AMIS OCR] Layout unavailable, direct Tesseract fallback:',
                  type(exc).__name__, str(exc)[:150], flush=True)
            for psm in (6, 11):
                candidates, confidence = tesseract_lines(bgr, psm)
                page_items.extend(candidates)
                if confidence > 0:
                    confidences.append(confidence)
            engines.append('Tesseract fallback')
        print(f'[AMIS OCR] Page {page_index + 1}: {len(page_items)} layout lines', flush=True)
        seen = set()
        for item in page_items:
            if not all(k in item for k in ('text','x1','y1','x2','y2')):
                continue
            signature = (norm(item['text']).casefold(), int(item['y1']) // 12)
            if signature in seen:
                continue
            seen.add(signature)
            element = dict(item)
            element['page'] = page_index
            all_items.append(element)
            blocks.append(str(element['text']))
        # Region-specific header OCR. Kept separate from table evidence.
        # Only strong independently observed fields may override noisy text.
        try:
            header = _regional_header_fields(original, page_items)
            regional_headers.append(header)
            print('[AMIS OCR] Header OCR: name=', header.get('student_name'),
                  'board=', header.get('board_name'), flush=True)
        except Exception as exc:
            print('[AMIS OCR] Header OCR fallback:', str(exc)[:140], flush=True)
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        # Fast geometry-driven TOTAL-cell OCR, tested against a real
        # preprocessed certificate crop.  Do not depend on external table
        # candidate boxes, which can accidentally include an entire page.
        evidence = recover_marks_from_grid(original)
        if not evidence:
            evidence = recover_marks_from_grid(bgr)
        if not evidence:
            # Fallback for documents with broken/borderless grids.
            evidence, _ = recover_marks_table(original, page_items)
            if not evidence:
                for x1, y1, x2, y2 in locate_ruled_tables(bgr):
                    crop = bgr[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    for pair, score in recover_projection_table_marks(crop).items():
                        evidence[pair] = evidence.get(pair, 0) + score
        # Low-resolution ruled tables: recover TOTAL cells using unbordered
        # OCR and optionally printed marks-in-words below the detected grid.
        # The fallback is used ONLY when the established reader finds no pair,
        # preserving existing successful Intermediate extraction.
        if not evidence:
            fallback_sources = [original, bgr]
            # Locate table regions independently of page size/board layout.
            for candidate_image in (original, bgr):
                for x1, y1, x2, y2 in locate_ruled_tables(candidate_image):
                    xpad = max(4, int((x2-x1) * .03))
                    ypad = max(8, int((y2-y1) * .35))
                    hh, ww = candidate_image.shape[:2]
                    crop = candidate_image[max(0,y1-ypad):min(hh,y2+ypad),
                                           max(0,x1-xpad):min(ww,x2+xpad)]
                    if crop.size:
                        fallback_sources.append(crop)
            for candidate_image in fallback_sources:
                pair = recover_lowres_grid_marks(candidate_image)
                if pair is not None:
                    evidence[pair] = evidence.get(pair, 0) + 40.0
                    break
        for pair, score in evidence.items():
            image_evidence[pair] += score
        for psm in (3, 6):
            blocks.append(pytesseract.image_to_string(gray, lang='eng', config=f'--oem 3 --psm {psm}'))
        blocks.extend(extra_region_readings(gray))
        all_text.append('\n'.join(b for b in blocks if b.strip()))
    print('[AMIS OCR] Parsing extracted text and validated marks', flush=True)
    raw = '\n'.join(all_text)
    result = extract_fields(raw, doc_type, tables=all_tables, items=all_items)
    result['student_name'], result['father_name'] = _recover_sdo_inline_name(
        raw, result.get('student_name'), result.get('father_name'))
    obtained, total, marks_warning = resolve_marks_with_image(
        line_list(raw), all_tables, all_items, image_evidence)
    # Use a total-row fraction only if earlier extraction did not establish
    # BOTH marks. Existing successful documents keep their original reading.
    if obtained is None or total is None:
        # Use image-region word OCR when available: full-page OCR can truncate
        # a phrase (e.g. "seven hundred" instead of "seven hundred seventy four").
        image_words = [_image_written_total(original) for original, _ in pages]
        image_words = [value for value in image_words if value is not None]
        observed_words = (image_words[0] if len(set(image_words)) == 1 and image_words
                          else _overall_words_observed(raw))
        fresh = defaultdict(float)
        for original, _ in pages:
            for pair, weight in _total_row_pair_votes(original, observed_words).items():
                fresh[pair] += weight
        rankings = sorted(fresh.items(), key=lambda item: -item[1])
        if rankings and (len(rankings) == 1 or rankings[0][1] > rankings[1][1] * 1.6):
            pair = rankings[0][0]
            if observed_words is None or observed_words == pair[0]:
                obtained, total, marks_warning = pair[0], pair[1], None
    # Last-mile recovery: the combined OCR text may already contain a clear
    # labelled total fraction despite an earlier image-evidence conflict.
    labelled = _pick_labelled_total(raw, obtained, total)
    if labelled is not None:
        obtained, total = labelled
        marks_warning = None
    result['student_name'] = _reconcile_labelled_student_name(raw, _name_from_clean_labelled_lines(raw, result.get('student_name')))
    result['father_name'] = _parent_from_clean_labelled_lines(raw, result.get('father_name'))
    result['board_name'] = _board_from_supported_location(raw, result.get('board_name'))
    result['board_name'] = _reconcile_board_heading_from_observed_text(raw, result['board_name'])
    # A region-specific reading can override a noisy whole-page candidate only
    # when the corresponding label/board heading was independently observed.
    for field in ('student_name', 'father_name', 'board_name'):
        observed = [header[field] for header in regional_headers if header.get(field)]
        if not observed:
            continue
        winner = Counter(observed).most_common(1)[0][0]
        current = result.get(field)
        if field in ('student_name', 'father_name'):
            if current is None or current == winner or current.startswith(winner + ' '):
                result[field] = winner
        elif field == 'board_name':
            # Only if the longer/cleaner board still has same general identity.
            if current is None or ('FEDERAL' in current.upper()) == ('FEDERAL' in winner.upper()):
                result[field] = winner
    # Last stage: ensure header noise cannot override clean labelled name votes.
    result['student_name'] = _final_student_name_consensus(raw, regional_headers, result.get('student_name'))
    result = _final_both_names(raw, regional_headers, result)
    # Region-based OCR is evidence-driven; don't require geonamescache/CSV.
    result['obtained_marks'] = obtained
    result['total_marks'] = total
    result['marks_warning'] = marks_warning
    result['raw_text'] = raw[:15000]
    result['extraction_source'] = ' + '.join(dict.fromkeys(engines)) or 'Local OCR'
    result['ai_warning'] = None
    result['ocr_confidence'] = round(float(np.mean(confidences)), 1) if confidences else 0.
    result['quality_status'] = ('Review / Re-upload Suggested' if any(
        q.get('status') != 'Readable candidate' for q in qualities) else 'Readable candidate')
    required = ('student_name', 'roll_number', 'board_name', 'examination_year', 'obtained_marks', 'total_marks')
    result['missing_fields'] = [field for field in required if result.get(field) is None]
    print('[AMIS OCR] Extraction finished; missing fields:', result['missing_fields'], flush=True)
    return result


# ============================================================
# GEOMETRY-BASED TABLE READER (SELF-CONTAINED)
# ============================================================
"""Local, board-independent grid-cell extraction for academic marks tables.

Requires ruled rows/columns with recognizable Maximum/Obtained and TOTAL labels.
Never infers a total from board identity or customary maximum marks.
"""
import re


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def _peaks(projection, threshold):
    ids = np.flatnonzero(projection >= threshold)
    if not len(ids):
        return []
    groups = np.split(ids, np.flatnonzero(np.diff(ids) > 3) + 1)
    return [int(np.median(g)) for g in groups if len(g)]


def _ocr(crop, numeric=False, mode=7):
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return ''
    scale = max(2, min(4, 130 / crop.shape[0]))
    up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    opts = f'--oem 3 --psm {mode}'
    if numeric:
        opts += ' -c tessedit_char_whitelist=0123456789'
    return pytesseract.image_to_string(up, config=opts).strip()


def _cell(gray, x1, x2, y1, y2):
    # Remove grid borders, preserve leading digits.
    pad_x = max(3, min(6, int((x2-x1)*0.035)))
    pad_y = max(3, min(6, int((y2-y1)*0.10)))
    return gray[y1+pad_y:y2-pad_y, x1+pad_x:x2-pad_x]


def recover_marks_from_grid(image, debug=False):
    """Return {(obtained, maximum): confidence_weight}, no default marks.

    Detect separator geometry from local image; independent of document board,
    student, scan dimensions, and official exam maximum marks.
    """
    gray = _gray(image)
    h,w = gray.shape
    trace = {'image_size':[w,h]}
    if h < 120 or w < 200:
        return ({},trace) if debug else {}

    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 41, 11)
    # Kernel lengths are relative to page dimensions but small enough for tables.
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                 cv2.getStructuringElement(cv2.MORPH_RECT,(max(25,w//35),1)))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                 cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(22,h//45))))
    xvotes = np.sum(vertical > 0, axis=0)
    yvotes = np.sum(horizontal > 0, axis=1)
    xs = _peaks(xvotes,max(45, h*0.19))
    ys = _peaks(yvotes,max(90, w*0.27))
    trace.update(xs=xs,ys=ys)
    if len(xs) < 3 or len(ys) < 4:
        return ({},trace) if debug else {}

    # Require plausible grid intervals.  Spurious isolated page lines are skipped.
    cols = [(a,b) for a,b in zip(xs,xs[1:]) if b-a >= max(25,w*0.033)]
    rows = [(a,b) for a,b in zip(ys,ys[1:]) if 18 <= b-a <= max(95,h*.14)]
    if len(cols) < 2 or len(rows) < 4:
        return ({},trace) if debug else {}

    # Header may occupy one or two table rows.  Scan near each column's top.
    # Find a run of horizontal separators delimiting a table, not page text lines.
    runs=[];run=[ys[0]]
    for y in ys[1:]:
        if y-run[-1] <= max(65, h*.05):
            run.append(y)
        else:
            if len(run)>=5:runs.append(run)
            run=[y]
    if len(run)>=5:runs.append(run)
    runs.sort(key=len,reverse=True)
    trace['runs']=runs
    for run in runs[:4]:
        top,bottom=run[0],run[-1]
        local_cols=[(a,b) for a,b in cols if b-a >= 35]
        headers={}
        for ci,(x1,x2) in enumerate(local_cols):
            # Read top two intervals; covers grouped MARKS/Maximum/Obtained header.
            end=run[min(2,len(run)-1)]
            region=_cell(gray,x1,x2,top,end)
            reading=_ocr(region,False,6).lower()
            if re.search(r'\b(?:maximum|max(?:imum)?|full\s+marks)\b',reading):
                headers.setdefault('maximum',[]).append(ci)
            if re.search(r'\b(?:obtained|secured|scored)\b',reading):
                headers.setdefault('obtained',[]).append(ci)
        trace['header_candidates']=headers
        if len(headers.get('maximum',[]))!=1 or len(headers.get('obtained',[]))!=1:
            continue
        max_col=local_cols[headers['maximum'][0]]
        got_col=local_cols[headers['obtained'][0]]
        if max_col==got_col:
            continue

        # Overall TOTAL normally appears among the bottom rows.  Check lower
        # rows first; never choose the final row without reading its label.
        inside=[(a,b) for a,b in rows if a>=top and b<=bottom]
        for y1,y2 in reversed(inside):
            # A label can be across merged subject columns.
            left=min(x[0] for x in local_cols)
            label_right=min(max_col[0],got_col[0])
            if label_right<=left:
                continue
            label_columns=[(a,b) for a,b in local_cols if b<=label_right]
            label_columns.sort(key=lambda ab: ab[1]-ab[0],reverse=True)
            labels=[_ocr(_cell(gray,a,b,y1,y2),False,7) for a,b in label_columns[:2]]
            if not any(re.search(r'\b(?:grand\s+)?total\b|\baggregate\b',label,re.I)
                       for label in labels):
                continue
            nums={}
            for key,(a,b) in [('maximum',max_col),('obtained',got_col)]:
                crop=_cell(gray,a,b,y1,y2)
                counts=Counter()
                for mode in (7,8):
                    val=_ocr(crop,True,mode)
                    if re.fullmatch(r'\d{2,5}',val):
                        counts[int(val)]+=1
                if not counts:
                    break
                nums[key]=counts.most_common(1)[0][0]
            if len(nums)==2 and nums['maximum']>=100 and 0<=nums['obtained']<=nums['maximum']:
                pair=(nums['obtained'],nums['maximum'])
                trace['selected_cells']={'y':[y1,y2], 'maximum':max_col,
                                         'obtained':got_col,'pair':pair}
                return ({pair:40.0},trace) if debug else {pair:40.0}
    return ({},trace) if debug else {}


# ============================================================
# LOW-RESOLUTION RULED TABLE FALLBACK
# ============================================================
"""Generalized, local fallback for small ruled marks tables. No board-specific totals."""

NUMBERS={'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10,'eleven':11,'twelve':12,'thirteen':13,'fourteen':14,'fifteen':15,'sixteen':16,'seventeen':17,'eighteen':18,'nineteen':19,'twenty':20,'thirty':30,'forty':40,'fifty':50,'sixty':60,'seventy':70,'eighty':80,'ninety':90}

def _num_words(t):
    """Parse a clearly printed marks-in-words phrase, not arbitrary text."""
    ma=re.search(r'(?:\bmarks?\b.{0,14})?\bin\s+words\s*\)?\s*[:\-]?\s*',t,re.I)
    if not ma:return None
    words=re.findall(r'[a-z]+',t[ma.end():].splitlines()[0].lower().replace('-', ' '))
    current=0; started=False
    for tok in words[:8]:
        if tok in NUMBERS:
            current+=NUMBERS[tok];started=True
        elif tok=='hundred':
            current=max(current,1)*100;started=True
        elif tok=='thousand':
            current=max(current,1)*1000;started=True
        elif tok=='and' and started:continue
        elif started:break
        else:continue
    return current if started and current>=100 else None

def _positions(v,limit):
    ids=np.flatnonzero(v>=limit)
    if len(ids)==0:return []
    groups=np.split(ids,np.flatnonzero(np.diff(ids)>3)+1)
    return [int(np.median(group)) for group in groups]

def _read_digits(cell):
    if cell.size==0 or min(cell.shape[:2])<8:return Counter()
    counter=Counter()
    # Unbordered PSM 6/7 typically retains thin '1' glyphs better.
    # Don't allow noisy thresholded alternatives to outvote clear readings.
    for scale in (3,4,5):
        src=cv2.resize(cell,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        for mode in (6,7):
            s=pytesseract.image_to_string(src,config=f'--oem 3 --psm {mode} -c tessedit_char_whitelist=0123456789').strip()
            if re.fullmatch(r'\d{2,5}',s):counter[int(s)]+=2
    return counter

def _words_below(gray,x1,x2,y_bottom,row_pitch):
    """Read the printed marks-in-words line just below the table."""
    h,w=gray.shape
    found=Counter()
    # Restrict vertically to a few table-row heights, not an entire page.
    windows=[(int(1.0*row_pitch),int(3.0*row_pitch)),
             (int(1.2*row_pitch),int(4.0*row_pitch))]
    for start,end in windows:
        region=gray[min(h-1,y_bottom+start):min(h,y_bottom+end),
                    max(0,x1):min(w,round(x1+(x2-x1)*.78))]
        if region.size==0 or region.shape[0]<10:continue
        for kind in ('gray','clahe'):
            base=cv2.resize(region,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
            if kind=='clahe':base=cv2.createCLAHE(2,(8,8)).apply(base)
            for mode in (6,7,11):
                s=pytesseract.image_to_string(base,config=f'--oem 3 --psm {mode}')
                value=_num_words(s)
                if value is not None:found[value]+=1
    # Also read the *number phrase only*, without the label and stamp.
    # The phrase is typically just below the bottom grid border. Restricting
    # OCR to that line prevents misreading 'Nine' as 'One' in long passages.
    sx1=int(x1+(x2-x1)*.14)
    sx2=int(x1+(x2-x1)*.56)
    sy1=int(y_bottom+row_pitch*1.15)
    sy2=int(y_bottom+row_pitch*2.8)
    small=gray[max(0,sy1):min(h,sy2),max(0,sx1):min(w,sx2)]
    if small.size and small.shape[0]>=8:
        for variant in ('gray','clahe'):
            up=cv2.resize(small,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
            if variant=='clahe':up=cv2.createCLAHE(2,(8,8)).apply(up)
            for mode in (6,7,11):
                text=pytesseract.image_to_string(up,config=f'--oem 3 --psm {mode}')
                tokens=re.findall(r'[a-z]+',text.lower().replace('-', ' '))
                # Require a recognizable number+hundred phrase, not arbitrary prose.
                for j,tok in enumerate(tokens):
                    if tok!='hundred' or j==0 or tokens[j-1] not in NUMBERS:continue
                    phrase=tokens[j-1:j+5]
                    val=0
                    for t in phrase:
                        if t in NUMBERS:val+=NUMBERS[t]
                        elif t=='hundred':val=max(val,1)*100
                        else:break
                    if val>=100:found[val]+=2
                    break
    return found

def recover_lowres_grid_marks(img,debug=False):
    """Return pair as (obtained, maximum), or None; use image geometry not board identity.

    Only derives obtained from clearly identified printed total or a numeric
    'marks in words' line; validates maximum against a TOTAL-row cell.
    """
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) if img.ndim==3 else img
    h,w=gray.shape
    trace={'image_size':[w,h]}
    if w<250 or h<200:return (None,trace) if debug else None
    bin=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,11)
    hor=cv2.morphologyEx(bin,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(25,w//35),1)))
    ver=cv2.morphologyEx(bin,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(22,h//45))))
    xs=_positions((ver>0).sum(axis=0),max(30,h*.19))
    ys=_positions((hor>0).sum(axis=1),max(45,w*.27))
    trace.update(xs=xs,ys=ys)
    if len(xs)<4 or len(ys)<7:return (None,trace) if debug else None
    # Whole table must end in a sufficiently long run of ruled rows.
    runs=[];run=[ys[0]]
    for y in ys[1:]:
        if y-run[-1]<=max(65,h*.07):run.append(y)
        else:
            if len(run)>=7:runs.append(run)
            run=[y]
    if len(run)>=7:runs.append(run)
    if not runs:return (None,trace) if debug else None
    for run in sorted(runs,key=len,reverse=True)[:3]:
        y1,y2=run[-2],run[-1]
        if y2-y1<12 or y2-y1>max(95,h*.14):continue
        # Last two numeric cells in a table, but validate by actual OCR.
        xleft,xmid,xright=xs[-3:]
        if xright-xmid<35 or xmid-xleft<30:continue
        def cell(a,b):
            return gray[y1+2:y2-2,a+2:b-2]
        mx=_read_digits(cell(xleft,xmid))
        obt=_read_digits(cell(xmid,xright))
        words=_words_below(gray,xs[0],xs[-1],y2,
                          int(np.median(np.diff(run[1:]))))
        trace.update(total_row=[y1,y2],max_votes=dict(mx),obt_votes=dict(obt),written_votes=dict(words))
        # Do not trust a single noisy recognition of overall maximum.
        plausible_max=[(v,c) for v,c in mx.most_common() if v>=100 and c>=4]
        if not plausible_max:continue
        maximum=plausible_max[0][0]
        if len(plausible_max)>1 and plausible_max[1][1]>=plausible_max[0][1]*.7:
            continue
        # If numeric obtained and written marks both available, require agreement.
        numeric_obt=next((v for v,c in obt.most_common() if c>=4 and v<=maximum),None)
        valid_words=[(v,c) for v,c in words.most_common() if c>=2 and v<=maximum]
        if len(valid_words)>1 and valid_words[1][1]>=valid_words[0][1]*.7:
            continue
        word_obt=valid_words[0][0] if valid_words else None
        if numeric_obt is not None and word_obt is not None and numeric_obt!=word_obt:
            # A low-res numeric fragment is not sufficient to contradict
            # independently readable full marks in words.
            if len(str(numeric_obt)) < len(str(word_obt)):
                numeric_obt=None
            else:continue
        got=numeric_obt if numeric_obt is not None else word_obt
        if got is None:continue
        pair=(got,maximum)
        trace['pair']=pair
        return (pair,trace) if debug else pair
    return (None,trace) if debug else None


