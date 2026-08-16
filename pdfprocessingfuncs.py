import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import pymupdf
import pdfplumber
import re

# ============================================================
# INPUT TYPE DETECTION
# ============================================================

def detect_input_type(input_str):
    if os.path.isfile(input_str) and input_str.lower().endswith(".pdf"):
        return "pdf"
    if input_str.startswith("http://") or input_str.startswith("https://"):
        return "url"
    return "unknown"


# ============================================================
# SITE TYPE DETECTION
# ============================================================

def detect_site_type(soup):
    if soup.select(".wy-menu-vertical"):
        return "sphinx"
    return "static"   # everything else is treated as static HTML


# ============================================================
# PDF LOADER
# ============================================================

def load_pdf(file_path):
    doc = pymupdf.open(file_path)
    plumber_doc = pdfplumber.open(file_path)

    pages = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        blocks = page.get_text("blocks")

        images = []
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            pix = pymupdf.Pixmap(doc, xref)

            if pix.n < 5:
                img_data = pix.tobytes("png")
            else:
                pix = pymupdf.Pixmap(pix, 0)
                img_data = pix.tobytes("png")

            images.append({
                "page_num": page_num,
                "image_index": img_index,
                "image_data": img_data
            })

        plumber_page = plumber_doc.pages[page_num - 1]
        tables = plumber_page.extract_tables()

        pages.append({
            "source": "pdf",
            "page_num": page_num,
            "text": text,
            "blocks": blocks,
            "images": images,
            "tables": tables
        })

    plumber_doc.close()
    return pages


# ============================================================
# PDF CLEANING + CHUNKING
# ============================================================

def clean_text(text):
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="ignore")
    text = re.sub("\u00a0", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def preprocess_pages(pages):
    processed = []
    for page in pages:
        cleaned_text = clean_text(page["text"])
        processed.append({
            "source": "pdf",
            "page_num": page["page_num"],
            "text": cleaned_text,
            "blocks": page["blocks"],
            "images": page["images"],
            "tables": page["tables"]
        })
    return processed


def split_by_headers(text):
    pattern = r"(?:^|\n)([A-Z][A-Za-z0-9 \-/]{3,})\n"
    segments = re.split(pattern, text)

    result = []
    for i in range(1, len(segments), 2):
        header = segments[i].strip()
        content = segments[i + 1].strip() if i + 1 < len(segments) else ""
        result.append({"header": header, "content": content})
    return result


def chunk_text(pages):
    chunks = []
    for p in pages:
        page_chunks = split_by_headers(p["text"])
        for c in page_chunks:
            chunks.append({
                "source": "pdf",
                "page_num": p["page_num"],
                "header": c["header"],
                "content": c["content"],
                "tables": p["tables"],
                "images": p["images"]
            })
    return chunks


# ============================================================
# HTML CLEANER
# ============================================================

def clean_html(soup):
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    return soup


# ============================================================
# STATIC HTML SCRAPER (Teensy, PJRC, Microchip, TI, etc.)
# ============================================================

def scrape_static_page(url):
    resp = requests.get(url)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.content, "html.parser")
    soup = clean_html(soup)

    sections = []

    # Better header detection
    headings = soup.select("h1, h2, h3, h4, h5, strong, b")

    if not headings:
        # Fallback: whole page as one chunk
        text = soup.get_text(" ", strip=True)
        return {
            "source": "web",
            "url": url,
            "sections": [{
                "header": "Full Page",
                "content": text
            }],
            "tables": []
        }

    for h in headings:
        header = h.get_text(strip=True)

        content_parts = []
        for sib in h.next_siblings:
            if getattr(sib, "name", None) in ["h1", "h2", "h3", "h4", "h5", "strong", "b"]:
                break
            if getattr(sib, "name", None) in ["p", "ul", "ol", "pre", "table", "li"]:
                content_parts.append(sib.get_text(" ", strip=True))

        sections.append({
            "source": "web",
            "url": url,
            "header": header,
            "content": "\n".join(content_parts)
        })

    tables = []
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
            rows.append(cells)
        tables.append({"source": "web", "url": url, "table": rows})

    return {"source": "web", "url": url, "sections": sections, "tables": tables}


# ============================================================
# SPHINX SCRAPER (ESP-IDF, Zephyr, STM32)
# ============================================================

def get_sphinx_links(base_url):
    resp = requests.get(base_url)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.content, "html.parser")

    links = []
    for a in soup.select(".wy-menu-vertical a"):
        href = a.get("href")
        if href and href.endswith(".html"):
            links.append(urljoin(base_url, href))
    return links


def scrape_sphinx_docs(base_url):
    links = get_sphinx_links(base_url)

    all_sections = []
    all_tables = []

    for url in links:
        scraped = scrape_static_page(url)
        all_sections.extend(scraped["sections"])
        all_tables.extend(scraped["tables"])

    return {"source": "web", "url": base_url, "sections": all_sections, "tables": all_tables}


# ============================================================
# AUTO ROUTER
# ============================================================

def scrape_auto(url):
    resp = requests.get(url)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.content, "html.parser")

    site_type = detect_site_type(soup)

    if site_type == "sphinx":
        return scrape_sphinx_docs(url)

    return scrape_static_page(url)


# ============================================================
# WEB CHUNKING
# ============================================================

def chunk_web(scraped):
    chunks = []
    for sec in scraped["sections"]:
        chunks.append({
            "source": "web",
            "url": scraped["url"],
            "header": sec["header"],
            "content": sec["content"],
            "tables": scraped["tables"],
            "images": []
        })
    return chunks


# ============================================================
# UNIFIED INGESTION ENTRY POINT
# ============================================================

def ingest(input_str):
    input_type = detect_input_type(input_str)

    if input_type == "pdf":
        pages = load_pdf(input_str)
        processed = preprocess_pages(pages)
        return chunk_text(processed)

    if input_type == "url":
        scraped = scrape_auto(input_str)
        return chunk_web(scraped)

    raise ValueError("Input must be a PDF file path or a URL")
