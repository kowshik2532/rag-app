# parsers.py
from __future__ import annotations
import os, re
from typing import Tuple, Dict, Any, List
import pandas as pd

SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".csv", ".xlsx", ".sql"}

# ------------------ small helper ------------------
def _safe_text(s: str | None) -> str:
    return (s or "").replace("\x00", "")


# ==============================================================
#                     MAIN FILE LOADER
# ==============================================================

def load_file(path: str) -> Tuple[str, str]:
    """
    Return (text, display_name) from a file path.
    PDF → text, OCR fallback
    DOCX/TXT/CSV/XLSX → full converted text
    SQL → raw + table detection (NEW)
    """
    ext = os.path.splitext(path)[1].lower()
    name = os.path.basename(path)

    # -------------------------------------------------- PDF --------------------------------------------------
    if ext == ".pdf":
        text_parts: List[str] = []

        # 1) Try pdfplumber
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    text_parts.append(_safe_text(page.extract_text()))
        except Exception:
            text_parts = []

        # 2) pypdf fallback
        if not any(t.strip() for t in text_parts):
            try:
                from pypdf import PdfReader
                reader = PdfReader(path)
                text_parts = [_safe_text(p.extract_text()) for p in reader.pages]
            except Exception:
                text_parts = []

        # 3) OCR fallback
        if not any(t.strip() for t in text_parts):
            try:
                import pdfplumber, pytesseract
                with pdfplumber.open(path) as pdf:
                    ocr_chunks=[]
                    for page in pdf.pages:
                        img = page.to_image(resolution=300).original
                        ocr_chunks.append(_safe_text(pytesseract.image_to_string(img)))
                text_parts = ocr_chunks
            except Exception:
                # final fallback
                try:
                    import pypdfium2 as pdfium, pytesseract
                    imgs=[]
                    pdf=pdfium.PdfDocument(path)
                    for i in range(len(pdf)):
                        pil=pdf[i].render(scale=2).to_pil()
                        imgs.append(pil)
                    text_parts=[_safe_text(pytesseract.image_to_string(im)) for im in imgs]
                except:
                    text_parts=[]

        return ("\n".join(tp for tp in text_parts if tp), name)


    # -------------------------------------------------- DOCX --------------------------------------------------
    if ext == ".docx":
        from docx import Document
        doc = Document(path)
        text = [_safe_text(p.text) for p in doc.paragraphs]
        return ("\n".join(text), name)

    # -------------------------------------------------- TXT --------------------------------------------------
    if ext == ".txt":
        with open(path,"r",encoding="utf-8",errors="ignore") as f:
            return (f.read(), name)

    # -------------------------------------------------- CSV --------------------------------------------------
    if ext == ".csv":
        df = pd.read_csv(path)
        return (df.to_csv(index=False), name)

    # -------------------------------------------------- XLSX --------------------------------------------------
    if ext == ".xlsx":
        dfs = pd.read_excel(path, sheet_name=None)
        parts=[]
        for sheet, df in (dfs or {}).items():
            df=df.fillna("")
            parts.append(f"\n=== Sheet: {sheet} ===\n" + df.to_csv(index=False))
        return ("\n".join(parts), name)


    # -------------------------------------------------- SQL (FIXED) --------------------------------------------------
    if ext == ".sql":
        with open(path,"r",encoding="utf-8",errors="ignore") as f:
            raw_sql = f.read()

        # 🔥 try parsing into table — no crash even if fails
        try:
            import duckdb
            con = duckdb.connect()
            con.execute("INSTALL sqlite; LOAD sqlite;")  # optional enhancement
            con.execute("CREATE TEMP TABLE temp_sql AS " + raw_sql) if "insert" in raw_sql.lower() else None

            tables = con.execute("SHOW TABLES").fetchall()
            if tables:
                tname = tables[0][0]
                df = con.execute(f"SELECT * FROM {tname}").fetch_df()

                # return combined text for RAG + trace of table success
                return (raw_sql + f"\n\n-- TABLE LOADED INTO DUCKDB automatically ({len(df)} rows)", name)

        except Exception:
            pass  # fallback automatically

        return (raw_sql, name)  # <- never breaks indexing anymore


    # -------------------------------------------------- Unsupported --------------------------------------------------
    raise ValueError(f"Unsupported file type: {ext}")


# ==============================================================
#                    PDF DUAL EXTRACTION
# ==============================================================

def load_pdf_dual(path: str) -> Dict[str, Any]:
    """
    Extract BOTH text + tables for RAG + SQL mode
    (unchanged — only returned fully)
    """
    base = os.path.splitext(os.path.basename(path))[0]
    safe = re.sub(r"[^A-Za-z0-9_]+","_",base).strip("_") or "pdf"

    text_chunks=[]
    tables=[]

    # ---------------- TEXT ----------------
    pages_text=[]
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                pages_text.append(_safe_text(page.extract_text()))
    except:
        pages_text=[]

    if not any(t.strip() for t in pages_text):
        try:
            from pypdf import PdfReader
            reader=PdfReader(path)
            pages_text=[_safe_text(p.extract_text()) for p in reader.pages]
        except:
            pages_text=[]

    if not any(t.strip() for t in pages_text):
        try:
            import pdfplumber,pytesseract
            with pdfplumber.open(path) as pdf:
                pages_text=[]
                for page in pdf.pages:
                    img=page.to_image(resolution=300).original
                    pages_text.append(_safe_text(pytesseract.image_to_string(img)))
        except:
            pages_text=[]

    for i,t in enumerate(pages_text,1):
        if (t or "").strip():
            text_chunks.append({"text":t,"source":f"{base}#p{i}"})


    # ---------------- TABLES ----------------
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            for pi,page in enumerate(pdf.pages,1):
                try:tbls=page.extract_tables() or []
                except:tbls=[]
                for ti,tbl in enumerate(tbls,1):
                    if not tbl or not any(row for row in tbl): continue
                    header=tbl[0]; body=tbl[1:] if header else tbl
                    cols=[]
                    for j,h in enumerate(header):
                        h=(h or f"c{j}").strip()
                        h=re.sub(r"[^A-Za-z0-9_]+","_",h).strip("_") or f"col{j}"
                        cols.append(h)
                    import pandas as _pd
                    try: df=_pd.DataFrame(body,columns=cols if len(cols)==len(body[0]) else None)
                    except:df=_pd.DataFrame(body)
                    df=df.fillna("")
                    tname=f"{safe}_p{pi}_t{ti}".lower()
                    if df.shape[1]>=1:
                        tables.append({"name":tname,"df":df})
    except: pass

    return {"text_chunks":text_chunks,"tables":tables}
