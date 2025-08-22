from __future__ import annotations
import re, glob, json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
from dateutil.parser import parse as parse_date

# ------------- Chunking regexes (merged & expanded) -----------------
ARTICLE_RE = re.compile(
    r"^\s*ARTICLE\s+(?P<num>\d+(?:\.\d+)*)[\.:\-\s]*(?P<title>.*?)\s*$",
    re.I | re.M,
)
SECTION_RE = re.compile(
    r"^\s*(?:Section\s+|§\s*)?(?P<num>\d+(?:\.\d+)*)[)\.\s:-]+(?P<title>.*?)(?:\.\s*)?$",
    re.I | re.M,
)
ROMAN_SECTION_RE = re.compile(
    r"^\s*(?P<num>[IVX]+)\.?\s+(?P<title>[A-Z][^.]*?)\.?\s*$",
    re.I | re.M,
)
ALT_SECTION_RE = re.compile(r"^\s*[A-Z]\.\s+[A-Z]", re.M)
LOWERCASE_LETTER_RE = re.compile(r"^\s*\([a-z]\)\s+[A-Za-z]", re.M)
NUMBERED_LIST_RE = re.compile(r"^\s*\d+\)\s+[A-Za-z]", re.M)
ALL_CAPS_HEADING_RE = re.compile(r"^\s*[A-Z][A-Z\s,&]{10,80}\.?\s*$", re.M)
TITLE_HEADING_RE = re.compile(r"^\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]*)*\s*[:\.]\s*$", re.M)

TOC_SECTION_RE = re.compile(
    r"^\s*(?:ARTICLE\s+)?(?P<num>\d+(?:\.\d+)*)[\.:\-\s]*(?P<title>[^\.]+)\.{2,}(?P<page>\d+)\s*$",
    re.I | re.M,
)

def _clean_page_footer_noise(txt: str) -> str:
    txt = re.sub(r"\s*Page \d+.*$", "", txt, flags=re.M)
    txt = re.sub(r"Commercial Lease - Page \d+ of \d+", "", txt)
    return txt

def extract_pages(pdf_path: Path) -> List[str]:
    pages: List[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for pg in pdf.pages:
            txt = pg.extract_text() or ""
            pages.append(_clean_page_footer_noise(txt).strip())
    return pages

def detect_toc_page(pages: List[str]) -> Optional[int]:
    for i, page in enumerate(pages):
        low = page.lower()
        if re.search(r"table\s+of\s+contents", low):
            return i
        if re.search(r"^contents\s*$", low, re.M):
            return i
        patterns = [
            r"^\s*\d+\.\s+[A-Z][^.]+\.{2,}\s*\d+\s*$",
            r"^\s*\d+\s+[A-Z][^.]+\.{2,}\s*\d+\s*$",
            r"^\s*[A-Z][^.]+\.{3,}\s*\d+\s*$",
        ]
        count = 0
        for pat in patterns:
            count += len(re.findall(pat, page, re.M | re.I))
        if count >= 3:
            return i
    return None

def extract_toc_structure(toc_page: str) -> List[Dict[str, Any]]:
    toc_entries: List[Dict[str, Any]] = []
    patterns = [
        re.compile(r"^\s*(?P<num>\d+(?:\.\d+)*)\.\s+(?P<title>[^.]+?)\.{2,}\s*(?P<page>\d+)\s*$", re.M | re.I),
        re.compile(r"^\s*(?P<num>\d+(?:\.\d+)*)\s+(?P<title>[^.]+?)\.{2,}\s*(?P<page>\d+)\s*$", re.M | re.I),
        re.compile(r"^\s*(?P<title>[A-Z][^.]+?)\.{3,}\s*(?P<page>\d+)\s*$", re.M | re.I),
        re.compile(r"^\s*(?:ARTICLE\s+)?(?P<num>\d+(?:\.\d+)*)[\.:\-\s]*(?P<title>[^\.]+)\.{2,}(?P<page>\d+)\s*$", re.M | re.I),
        re.compile(r'^\s*Exhibit\s+"?(?P<num>[A-Z0-9\-]+)"?\s*[-\s]*(?P<title>[^.]+?)\.{0,}\s*$', re.M | re.I),
    ]
    for pat in patterns:
        for m in pat.finditer(toc_page):
            g = m.groupdict()
            num = (g.get("num") or "").strip()
            title = re.sub(r"\s+", " ", (g.get("title") or "").strip()).strip(".-")
            page_str = g.get("page") or "0"
            if not title:
                continue
            try:
                page_num = int(page_str) if page_str.isdigit() else 0
            except Exception:
                page_num = 0
            entry_type = "section"
            raw = m.group(0)
            if "exhibit" in raw.lower() or "exhibit" in title.lower():
                entry_type = "exhibit"
            elif "article" in raw.lower():
                entry_type = "article"
            entry = {"number": num, "title": title, "page": page_num, "type": entry_type}
            if not any(e["title"].lower() == title.lower() and e.get("number") == num for e in toc_entries):
                toc_entries.append(entry)
    toc_entries.sort(key=lambda x: (x["page"], x.get("number", "")))
    return toc_entries

def _build_alltext_and_page_offsets(pages: List[str]) -> Tuple[str, List[int]]:
    parts = []
    page_offsets = []
    cursor = 0
    for i, p in enumerate(pages):
        page_offsets.append(cursor)
        parts.append(p)
        cursor += len(p)
        if i < len(pages) - 1:
            parts.append("\f")
            cursor += 1
    all_text = "".join(parts)
    return all_text, page_offsets

def _offset_to_page(offset: int, page_offsets: List[int]) -> int:
    page = 1
    for i in range(len(page_offsets)):
        if i + 1 == len(page_offsets) or (page_offsets[i] <= offset < page_offsets[i + 1]):
            page = i + 1
            break
    return max(1, page)

def chunk_by_toc(pages: List[str], toc_entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    all_text, page_offsets = _build_alltext_and_page_offsets(pages)

    boundaries: List[Dict[str, Any]] = []
    for entry in toc_entries:
        entry_number = entry.get("number", "")
        entry_title = entry.get("title", "")
        section_patterns: List[str] = []

        if entry_number:
            section_patterns += [
                rf"^\s*{re.escape(entry_number)}\.\s+{re.escape(entry_title)}",
                rf"^\s*{re.escape(entry_number)}\s+{re.escape(entry_title)}",
            ]
            if len(entry_title) > 20:
                partial = re.escape(entry_title[:20])
                section_patterns += [rf"^\s*{re.escape(entry_number)}[\.:\s]+{partial}"]
        if entry_title:
            section_patterns.append(rf"^\s*{re.escape(entry_title)}\s*[\.:]?\s*$")

        found = None
        for pat in section_patterns:
            m = re.search(pat, all_text, re.M | re.I)
            if m:
                found = {"pos": m.start(), "entry": entry}
                break
        if found:
            boundaries.append(found)

    boundaries.sort(key=lambda x: x["pos"])

    for i, b in enumerate(boundaries):
        start = b["pos"]
        end = boundaries[i + 1]["pos"] if i + 1 < len(boundaries) else len(all_text)
        text = all_text[start:end].strip()
        if len(text.split()) <= 10:
            continue
        entry = b["entry"]
        header = entry.get("title", "")
        num = entry.get("number", "")
        if num:
            header = f"{num} - {header}"
        page_start = entry.get("page", 1) or _offset_to_page(start, page_offsets)
        page_end = _offset_to_page(end - 1, page_offsets)
        chunks.append({
            "header": header or "SECTION",
            "text": text,
            "page_start": page_start,
            "page_end": page_end,
            "type": entry.get("type", "section"),
            "word_count": len(text.split()),
            "toc_based": True,
            "section_number": num,
            "start_offset": start,
            "end_offset": end,
        })
    return chunks

def sliding_window(text: str, size: int = 1200, overlap: int = 300) -> List[str]:
    out: List[str] = []
    pos = 0
    while pos < len(text):
        end = min(len(text), pos + size)
        chunk_text = text[pos:end]
        if chunk_text.strip():
            out.append(chunk_text)
        if end == len(text):
            break
        pos = end - overlap
    return out

def chunk_by_structure(pages: List[str], toc_entries: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    if toc_entries and len(toc_entries) >= 3:
        toc_chunks = chunk_by_toc(pages, toc_entries)
        if len(toc_chunks) >= max(3, int(0.5 * len(toc_entries))):
            return toc_chunks

    all_text, page_offsets = _build_alltext_and_page_offsets(pages)
    lines = all_text.split("\n")

    chunks: List[Dict[str, Any]] = []
    current_lines: List[str] = []
    current_header = "PREAMBLE"
    current_type = "preamble"
    current_start_off = 0

    line_offsets: List[int] = []
    cursor = 0
    for ln in lines:
        line_offsets.append(cursor)
        cursor += len(ln) + 1

    def flush(end_offset: Optional[int] = None):
        nonlocal current_lines, current_header, current_type, current_start_off
        if not current_lines:
            return
        text = "\n".join(current_lines).strip()
        if len(text.split()) <= 5:
            current_lines = []
            return
        end_off = end_offset if end_offset is not None else (line_offsets[len(current_lines)] if current_lines else current_start_off)
        page_start = _offset_to_page(current_start_off, page_offsets)
        page_end = _offset_to_page(max(current_start_off, end_off - 1), page_offsets)
        chunks.append({
            "header": current_header,
            "text": text,
            "page_start": page_start,
            "page_end": page_end,
            "type": current_type,
            "word_count": len(text.split()),
            "toc_based": False,
            "start_offset": current_start_off,
            "end_offset": end_off,
        })
        current_lines = []

    def is_likely_heading(line: str) -> bool:
        s = line.strip()
        if len(s) > 120:
            return False
        alpha = sum(1 for c in s if c.isalpha())
        if alpha < 3:
            return False
        return any([
            s.endswith(":"),
            (s.endswith(".") and len(s) < 80),
            re.match(r"^\s*[A-Z][A-Z\s]{5,}$", s),
            re.match(r"^\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]*)*\s*$", s),
        ])

    for i, line in enumerate(lines):
        s = line.strip()
        heading_detected = False
        new_header, new_type = None, None

        if s:
            m = ARTICLE_RE.match(s)
            if m:
                new_header = f"ARTICLE {m.group('num')}"
                title = (m.group("title") or "").strip()
                if title:
                    new_header += f" - {title}"
                new_type = "article"
                heading_detected = True
            elif ROMAN_SECTION_RE.match(s):
                rm = ROMAN_SECTION_RE.match(s)
                new_header = f"{rm.group('num')} - {rm.group('title').strip()}"
                new_type = "section"
                heading_detected = True
            elif SECTION_RE.match(s) and len(s) < 150:
                sm = SECTION_RE.match(s)
                new_header = f"Section {sm.group('num')}"
                title = (sm.group("title") or "").strip()
                if title:
                    new_header += f" - {title}"
                new_type = "section"
                heading_detected = True
            elif (ALT_SECTION_RE.match(s) and len(s) < 100) or (LOWERCASE_LETTER_RE.match(s) and len(s) < 100) or (NUMBERED_LIST_RE.match(s) and len(s) < 100):
                new_header = s
                new_type = "subsection"
                heading_detected = True
            elif ALL_CAPS_HEADING_RE.match(s) and not re.search(r"\d+", s):
                new_header = s
                new_type = "section"
                heading_detected = True
            elif TITLE_HEADING_RE.match(s):
                new_header = s.rstrip(":.")
                new_type = "section"
                heading_detected = True
            elif (is_likely_heading(s) and 10 < len(s) < 80 and not any(ch.isdigit() for ch in s[:5])):
                new_header = s.rstrip(":.")
                new_type = "section"
                heading_detected = True

        if heading_detected:
            flush(end_offset=line_offsets[i])
            current_header = new_header or "SECTION"
            current_type = new_type or "section"
            current_start_off = line_offsets[i]
            current_lines = [line]
        else:
            current_lines.append(line)

    flush(end_offset=len(all_text))
    return chunks

def smart_merge_small_chunks(chunks: List[Dict[str, Any]], min_words: int = 50) -> List[Dict[str, Any]]:
    if not chunks:
        return chunks
    merged: List[Dict[str, Any]] = []
    i = 0
    while i < len(chunks):
        c = chunks[i]
        if c.get("word_count", len(c.get("text", "").split())) < min_words and i + 1 < len(chunks):
            n = chunks[i + 1]
            compatible = {
                "preamble": ["preamble", "section"],
                "article": ["section", "subsection"],
                "section": ["section", "subsection"],
                "subsection": ["subsection"],
            }
            if (c.get("type") == n.get("type")) or (c.get("type") in compatible and n.get("type") in compatible[c.get("type")]):  # type: ignore
                text = c["text"] + "\n\n" + n["text"]
                merged.append({
                    "header": f"{c['header']} & {n['header']}",
                    "text": text,
                    "page_start": c["page_start"],
                    "page_end": n.get("page_end", c["page_end"]),
                    "type": c.get("type", "section"),
                    "word_count": len(text.split()),
                    "toc_based": c.get("toc_based", False) and n.get("toc_based", False),
                    "start_offset": c.get("start_offset", 0),
                    "end_offset": n.get("end_offset", c.get("end_offset", 0)),
                })
                i += 2
                continue
        merged.append(c)
        i += 1
    return merged

def infer_doc_type(first_page: str, file_name: str) -> str:
    name = file_name.lower()
    text = first_page.lower()
    if "amendment" in name or "amendment" in text:
        return "amendment"
    if "lease agreement" in name or "office lease" in name or "lease" in text:
        return "lease"
    return "lease"

def infer_amendment_meta(first_page: str, file_name: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"doc_id": Path(file_name).stem, "doc_type": "amendment"}
    num = re.search(r"Amendment\s*(Number\s*)?(?P<n>\d+)", first_page, re.I)
    if num:
        meta["amendment_no"] = int(num.group("n"))
    date = re.search(r"dated\s+(?:as\s+of\s+)?([A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})", first_page, re.I)
    if date:
        try:
            meta["effective_date"] = str(parse_date(date.group(1)).date())
        except Exception:
            pass
    return meta

def infer_lease_meta(first_page: str, file_name: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"doc_id": Path(file_name).stem, "doc_type": "lease"}
    lessor = re.search(r"(lessor|landlord)[^\n]*?([A-Z][^,\n]*(LLC|Inc\.|Corporation|Corp\.|LP|L\.P\.|Company))", first_page, re.I)
    if lessor:
        meta["lessor"] = lessor.group(2).strip()
    lessee = re.search(r"(lessee|tenant)[^\n]*?([A-Z][^,\n]*(LLC|Inc\.|Corporation|Corp\.|LP|L\.P\.|Company))", first_page, re.I)
    if lessee:
        meta["lessee"] = lessee.group(2).strip()
    for pat in [
        r"(?:commences|begins|starts|effective)\s+(?:on\s+)?([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})",
        r"lease\s+date[^\n]*?([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})",
        r"dated\s+(?:as\s+of\s+)?([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})",
    ]:
        m = re.search(pat, first_page, re.I)
        if m:
            try:
                meta["effective_date"] = str(parse_date(m.group(1)).date())
                break
            except Exception:
                pass
    t = re.search(r"(?:term|period)\s+of\s+(\d+)\s+(years?|months?)", first_page, re.I)
    if t:
        meta["term_duration"] = f"{t.group(1)} {t.group(2)}"
    return meta

def process_pdf(pdf: Path, out_dir: Path, lease_id_re: Optional[re.Pattern]) -> List[Dict[str, Any]]:
    pages = extract_pages(pdf)
    if not pages:
        return []
    toc_idx = detect_toc_page(pages)
    toc_entries = extract_toc_structure(pages[toc_idx]) if toc_idx is not None else None

    chunks = chunk_by_structure(pages, toc_entries)
    if len(chunks) < 3:
        all_text = "\n".join(pages)
        wins = sliding_window(all_text, size=1200, overlap=300)
        chunks = [{
            "header": f"WIN_{i}",
            "text": w,
            "page_start": 1,
            "page_end": 1,
            "type": "window",
            "word_count": len(w.split()),
            "toc_based": False,
        } for i, w in enumerate(wins)]

    chunks = smart_merge_small_chunks(chunks)

    first_page = pages[0] if pages else ""
    doc_type = infer_doc_type(first_page, pdf.name)
    base_meta = (infer_amendment_meta(first_page, pdf.name) if doc_type == "amendment"
                 else infer_lease_meta(first_page, pdf.name))

    if lease_id_re:
        m = lease_id_re.search(pdf.name)
        if m:
            g = m.groupdict()
            if "lease" in g and g["lease"]:
                base_meta["lease_id"] = g["lease"]
            if "lease_id" in g and g["lease_id"]:
                base_meta["lease_id"] = g["lease_id"]
            if "num" in g and g["num"]:
                base_meta.setdefault("amendment_no", int(g["num"]))
            if "property" in g and g["property"]:
                base_meta["property"] = g["property"]

    base_meta.setdefault("doc_id", Path(pdf.name).stem)
    base_meta.setdefault("doc_type", doc_type)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pdf.stem}.jsonl"
    records: List[Dict[str, Any]] = []
    with out_path.open("w", encoding="utf-8") as fh:
        for i, ch in enumerate(chunks):
            rec = {
                "id": f"{base_meta['doc_id']}_{i}",
                "content": ch["text"],
                "metadata": {
                    **base_meta,
                    "header": ch.get("header", f"CHUNK_{i}"),
                    "page_start": ch.get("page_start", 1),
                    "page_end": ch.get("page_end", ch.get("page_start", 1)),
                    "chunk_type": ch.get("type", "section"),
                    "word_count": ch.get("word_count", len(ch.get("text", "").split())),
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "toc_based": ch.get("toc_based", False),
                    "section_number": ch.get("section_number"),
                },
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            records.append(rec)
    return records

def find_pdfs(input_dir: str, patterns: Optional[List[str]] = None) -> List[Path]:
    if patterns:
        paths: List[Path] = []
        for pat in patterns:
            paths.extend([Path(p) for p in glob.glob(pat, recursive=True)])
        return sorted(set(paths))
    return sorted(Path(input_dir).rglob("*.pdf"))
