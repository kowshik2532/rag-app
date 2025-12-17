# tools.py
from __future__ import annotations
import os, re, json, io, ast, textwrap, subprocess
from typing import Dict, Any, List, Tuple, Optional

import pandas as pd
import duckdb

# Matplotlib (headless) – used by python sandbox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Plotly (interactive charts in Streamlit)
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.preprocessing import LabelEncoder

# Optional deps (guarded in functions)
import requests
try:
    import wikipedia  # type: ignore
except Exception:
    wikipedia = None  # handled in tool_web_search

# LLM helper (optional)
from openai import OpenAI

from rag_core import search

# ------------------------------ Config ------------------------------
_SANITIZE = re.compile(r"[^A-Za-z0-9_]+")
DATA_DIR = os.getenv("INDEX_DIR", "data")
PROFILES_DIR = os.path.join(DATA_DIR, "profiles")
os.makedirs(PROFILES_DIR, exist_ok=True)

def _oai() -> Optional[OpenAI]:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return OpenAI() if key else None

# ------------------------------ DuckDB helpers ------------------------------
def _table_name_from_path(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    base = _SANITIZE.sub("_", base).strip("_")
    return (base or "table").lower()

def _ensure_duckdb(state) -> duckdb.DuckDBPyConnection:
    if not hasattr(state, "duckdb_conn") or state.duckdb_conn is None:
        state.duckdb_conn = duckdb.connect(database=":memory:")
    return state.duckdb_conn

def _as_dataframe(conn: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return conn.execute(sql).fetchdf()

def _list_table_columns(conn: duckdb.DuckDBPyConnection, table: str) -> List[Tuple[str, str]]:
    rows = conn.execute(
        f"SELECT column_name, data_type FROM information_schema.columns WHERE table_name = '{table}'"
    ).fetchall()
    return [(r[0], r[1]) for r in rows]

def cache_table_schema(state, table: str) -> List[str]:
    conn = _ensure_duckdb(state)
    cols = _list_table_columns(conn, table)
    if not hasattr(state, "table_schemas") or state.table_schemas is None:
        state.table_schemas = {}
    state.table_schemas[table] = [c[0] for c in cols]
    return state.table_schemas[table]

# ------------------------------ Registration / RAG ------------------------------
def register_tabular_files(state) -> None:
    """
    Register uploaded CSV/XLSX into DuckDB.
    Also exposes PDF table extraction via tool_pdf_tables().
    """
    conn = _ensure_duckdb(state)
    if not hasattr(state, "registered_tables") or state.registered_tables is None:
        state.registered_tables = set()

    for p in getattr(state, "uploaded_paths", []):
        ext = os.path.splitext(p)[1].lower()
        tname = _table_name_from_path(p)

        if ext in {".csv", ".xlsx"} and tname not in state.registered_tables:
            try:
                if ext == ".csv":
                    df = pd.read_csv(p)
                else:
                    xls = pd.read_excel(p, sheet_name=None)
                    frames = []
                    for sheet, sdf in xls.items():
                        sdf = sdf.copy(); sdf["__sheet__"] = sheet
                        frames.append(sdf)
                    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

                df = df.fillna("")
                conn.register(tname, df)
                state.registered_tables.add(tname)
                cache_table_schema(state, tname.lower())
            except Exception:
                # Don't crash registration on a single bad file
                continue

    # Initialize rendering buffers if missing
    if not hasattr(state, "last_sql_df"):       state.last_sql_df = None
    if not hasattr(state, "last_python_figs"):  state.last_python_figs = []
    if not hasattr(state, "last_plotly_figs"):  state.last_plotly_figs = []

def tool_search_documents(state, query: str, k: int) -> Dict[str, Any]:
    res = {"results": []}
    if not (state.index_ready and state.index_obj): 
        return res
    hits = search(state.index_obj, query, k)
    scope: Optional[set] = getattr(state, "query_scope", None)
    if scope:
        hits = [h for h in hits if h.get("source") in scope]
    out = []
    for i, h in enumerate(hits, 1):
        out.append({
            "n": i,
            "source": h.get("source","?"),
            "text": h.get("text","") or "",
            "score": float(h.get("score",0.0))
        })
    res["results"] = out
    return res

def tool_web_search(query: str, sentences: int = 3) -> Dict[str, Any]:
    if wikipedia is None:
        return {"source": "wikipedia", "query": query, "error": "python-wikipedia not installed"}
    try:
        wikipedia.set_lang("en")
        summary = wikipedia.summary(query, sentences=sentences, auto_suggest=False, redirect=True)
        return {"source": "wikipedia", "query": query, "summary": summary}
    except Exception as e:
        return {"source": "wikipedia", "query": query, "error": str(e)}

# ------------------------------ SQL / Schema ------------------------------
def tool_list_sql_tables(state) -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    try:
        tables = conn.execute("SHOW TABLES").fetchdf()["name"].tolist()
        out = []
        for t in tables:
            cols = cache_table_schema(state, t.lower())
            out.append({"table": t, "columns": cols})
        return {"ok": True, "tables": out}
    except Exception as e:
        return {"ok": False, "error": str(e)}

def tool_sql_query(state, sql: str) -> Dict[str, Any]:
    """Execute SQL exactly as provided (no alias rewrites)."""
    conn = _ensure_duckdb(state)
    state.last_sql_df = None
    m = re.search(r"\bfrom\s+([a-zA-Z0-9_]+)", sql, flags=re.I)
    if m:
        cache_table_schema(state, m.group(1).lower())
    try:
        df = _as_dataframe(conn, sql)
        state.last_sql_df = df
        preview = df.head(50)
        return {
            "ok": True,
            "rows": int(len(df)),
            "columns": list(df.columns),
            "preview": preview.to_dict(orient="records")
        }
    except Exception as e:
        state.last_sql_df = None
        return {"ok": False, "error": str(e)}

# ------------------------------ Python sandbox ------------------------------
def tool_python(state, code: str) -> Dict[str, Any]:
    """
    Executes a small Python snippet and captures ALL matplotlib figures.
    Exposes: pd, plt, table(name), df (last SQL result), and 'out' string.
    """
    conn = _ensure_duckdb(state)

    def table(name: str) -> pd.DataFrame:
        name = _SANITIZE.sub("_", name).lower()
        return _as_dataframe(conn, f"SELECT * FROM {name}")

    local_env: Dict[str, Any] = {
        "pd": pd,
        "plt": plt,
        "table": table,
        "df": getattr(state, "last_sql_df", None),
        "out": ""
    }

    def _safe_show(*_, **__): 
        pass

    try:
        plt.close("all"); plt.ioff(); plt.show = _safe_show
        # offer safe built-ins minimally
        safe_builtins = {"len": len, "range": range, "min": min, "max": max, "sum": sum, "print": print}
        exec(compile(code, "<python_run>", "exec"), {"__builtins__": safe_builtins}, local_env)
        text = str(local_env.get("out", ""))
        figs = [plt.figure(i) for i in plt.get_fignums()]
        state.last_python_figs = figs if figs else []
        return {"ok": True, "text": text, "plotted": bool(figs)}
    except Exception as e:
        state.last_python_figs = []
        return {"ok": False, "error": str(e)}

# ------------------------------ ML ------------------------------
def _detect_task(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y):
        return "regression" if y.nunique() > 15 else "classification"
    return "classification"

def _encode_categoricals(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    encoders: Dict[str, LabelEncoder] = {}
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            le = LabelEncoder()
            out[col] = le.fit_transform(out[col].astype(str))
            encoders[col] = le
    return out, encoders

def tool_ml_train(state, table: str, target: str, task: str = "auto", test_size: float = 0.2) -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    table = _SANITIZE.sub("_", table).lower()
    try:
        df = _as_dataframe(conn, f"SELECT * FROM {table}")
    except Exception as e:
        return {"ok": False, "error": f"Cannot read table '{table}': {e}"}
    if target not in df.columns:
        return {"ok": False, "error": f"Target '{target}' not found in table."}
    y = df[target]; X = df.drop(columns=[target])
    X_enc, _ = _encode_categoricals(X)
    if not pd.api.types.is_numeric_dtype(y): y = y.astype(str)
    if task == "auto": task = _detect_task(y)
    X_tr, X_te, y_tr, y_te = train_test_split(X_enc, y, test_size=float(test_size), random_state=42)
    if task == "classification":
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_tr, y_tr); preds = model.predict(X_te)
        metrics = {"accuracy": accuracy_score(y_te, preds), "f1": f1_score(y_te, preds, average="weighted")}
    else:
        model = RandomForestRegressor(n_estimators=300, random_state=42)
        model.fit(X_tr, y_tr); preds = model.predict(X_te)
        metrics = {"r2": r2_score(y_te, preds)}
    if not hasattr(state, "models") or state.models is None:
        state.models = {}
    mid = f"model_{len(state.models)+1}"
    state.models[mid] = {"task": task, "table": table, "target": target, "model": model, "columns": list(X_enc.columns)}
    return {"ok": True, "model_id": mid, "task": task, "metrics": metrics}

def tool_ml_predict(state, model_id: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not hasattr(state, "models") or model_id not in state.models:
        return {"ok": False, "error": f"Unknown model_id '{model_id}'."}
    b = state.models[model_id]; model = b["model"]; cols = b["columns"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns: df[c] = ""
    df = df[cols]; X_enc, _ = _encode_categoricals(df)
    try:
        preds = model.predict(X_enc).tolist()
        return {"ok": True, "task": b["task"], "predictions": preds}
    except Exception as e:
        return {"ok": False, "error": str(e)}

# ------------------------------ Auto Visualization ------------------------------
def _pick_table(state) -> Optional[str]:
    conn = _ensure_duckdb(state)
    names = conn.execute("SHOW TABLES").fetchdf()["name"].tolist()
    return names[0] if names else None

def _infer_x_y(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    y = next((c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])), None)
    non_num = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        x = non_num[0]
    else:
        dt = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        x = dt[0] if dt else next((c for c in df.columns if c != y), None)
    return x, y

def tool_auto_visualize(state,
                        table: Optional[str] = None,
                        x: Optional[str] = None,
                        y: Optional[str] = None,
                        color: Optional[str] = None,
                        agg: Optional[str] = "sum",
                        kind: Optional[str] = None,
                        top: Optional[int] = None) -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    state.last_plotly_figs = []
    table = (table or _pick_table(state) or "").lower()
    if not table: return {"ok": False, "error": "No table is available."}

    # Sample to infer dtypes; coerce obvious date strings
    df_head = _as_dataframe(conn, f"SELECT * FROM {table} LIMIT 500")
    for c in df_head.columns:
        if df_head[c].dtype == object:
            try:
                parsed = pd.to_datetime(df_head[c], errors="raise", infer_datetime_format=True)
                if parsed.notna().mean() > 0.9: df_head[c] = parsed
            except Exception: pass

    if x is None or y is None:
        ix, iy = _infer_x_y(df_head); x = x or ix; y = y or iy
    if y is None: return {"ok": False, "error": "Could not infer a numeric y column."}
    if x is None: return {"ok": False, "error": "Could not infer an x column."}

    kind = kind or ("line" if pd.api.types.is_datetime64_any_dtype(df_head[x]) else ("scatter" if pd.api.types.is_numeric_dtype(df_head[x]) else "bar"))
    agg = (agg or "sum").lower()
    if agg not in {"sum","mean","count","max","min"}: agg = "sum"

    df_full = _as_dataframe(conn, f"SELECT * FROM {table}")
    for c in df_full.columns:
        if df_head[c].dtype != df_full[c].dtype:
            try:
                if pd.api.types.is_datetime64_any_dtype(df_head[c]):
                    df_full[c] = pd.to_datetime(df_full[c], errors="coerce", infer_datetime_format=True)
            except Exception: pass

    if agg == "count":
        g = df_full.groupby(x, dropna=False)[y].count().reset_index(name="y")
    else:
        g = df_full.groupby(x, dropna=False)[y].agg(agg).reset_index(name="y")

    if (not pd.api.types.is_datetime64_any_dtype(df_head[x])) and (not pd.api.types.is_numeric_dtype(df_head[x])):
        if top and isinstance(top, int) and top > 0:
            g = g.sort_values("y", ascending=False).head(top)

    if kind == "pie":
        fig = px.pie(g, names=x, values="y", title=f"{agg.title()} of {y} by {x}")
    elif kind == "scatter":
        fig = px.scatter(g, x=x, y="y", color=color, title=f"{agg.title()} of {y} vs {x}")
    elif kind == "line":
        fig = px.line(g, x=x, y="y", color=color, markers=True, title=f"{agg.title()} of {y} by {x}")
    else:
        fig = px.bar(g, x=x, y="y", color=color, title=f"{agg.title()} of {y} by {x}")

    state.last_plotly_figs = [fig]
    try:
        top_row = g.sort_values("y", ascending=False).head(1).iloc[0]
        summary = f"Top {x} = **{top_row[x]}** with {agg}({y}) = **{float(top_row['y']):,.2f}**."
    except Exception:
        summary = f"Plotted {agg}({y}) by {x}."
    return {"ok": True, "summary": summary, "table": table, "x": x, "y": y, "kind": kind, "agg": agg}

# ------------------------------ PDF table extraction ------------------------------
def tool_pdf_tables(state, path: str) -> Dict[str, Any]:
    """
    Extracts simple tables from a PDF via pdfplumber and registers them as DuckDB tables.
    Tables are named: <pdfname>_p<page>_t<i>
    """
    try:
        import pdfplumber  # type: ignore
    except Exception as e:
        return {"ok": False, "error": f"pdfplumber not available: {e}"}

    if not os.path.isfile(path):
        return {"ok": False, "error": f"File not found: {path}"}

    conn = _ensure_duckdb(state)
    made = []
    with pdfplumber.open(path) as pdf:
        for pi, page in enumerate(pdf.pages, start=1):
            try:
                tbls = page.extract_tables() or []
            except Exception:
                tbls = []
            for ti, t in enumerate(tbls, start=1):
                if not t or not any(row for row in t): 
                    continue
                header = t[0]
                body = t[1:] if all(isinstance(h, (str, type(None))) for h in header) else t
                cols = [(_SANITIZE.sub("_", str(c or f"c{j}")).strip("_") or f"col{j}") for j, c in enumerate(header)]
                try:
                    df = pd.DataFrame(body, columns=cols if body and len(cols)==len(body[0]) else None)
                except Exception:
                    df = pd.DataFrame(body)
                df = df.fillna("")
                tname = f"{_table_name_from_path(path)}_p{pi}_t{ti}"
                conn.register(tname, df)
                made.append(tname)
                cache_table_schema(state, tname.lower())

    if not made:
        return {"ok": False, "error": "No tabular structures detected in this PDF."}
    return {"ok": True, "tables": made}

# ------------------------------ Dashboard generation ------------------------------
def tool_generate_dashboard(state, table: Optional[str] = None, top_k: int = 10) -> Dict[str, Any]:
    """Computes quick KPIs + creates 2-3 useful charts (Plotly) from a table."""
    state.last_plotly_figs = []
    conn = _ensure_duckdb(state)
    table = (table or _pick_table(state) or "").lower()
    if not table: return {"ok": False, "error": "No table is available."}

    df = _as_dataframe(conn, f"SELECT * FROM {table}")
    for c in df.columns:
        if df[c].dtype == object:
            try:
                parsed = pd.to_datetime(df[c], errors="raise", infer_datetime_format=True)
                if parsed.notna().mean() > 0.9: df[c] = parsed
            except Exception: pass

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    kpis = {}
    for c in num_cols[:4]:
        kpis[c] = {
            "sum": float(df[c].sum()),
            "mean": float(df[c].mean()),
            "max": float(df[c].max()),
            "min": float(df[c].min()),
        }

    figs = []
    dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if dt_cols and num_cols:
        g = df.groupby(dt_cols[0], dropna=False)[num_cols[0]].sum().reset_index()
        figs.append(px.line(g, x=dt_cols[0], y=num_cols[0], markers=True, title=f"{num_cols[0]} over time"))
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])]
    if cat_cols and num_cols:
        g = df.groupby(cat_cols[0], dropna=False)[num_cols[0]].sum().reset_index().sort_values(num_cols[0], ascending=False).head(top_k)
        figs.append(px.bar(g, x=cat_cols[0], y=num_cols[0], title=f"Top {top_k} by {cat_cols[0]}"))
    if num_cols:
        figs.append(px.histogram(df, x=num_cols[0], nbins=30, title=f"Distribution of {num_cols[0]}"))
    state.last_plotly_figs = figs
    return {"ok": True, "table": table, "kpis": kpis, "charts": len(figs)}

# ------------------------------ Natural-language → SQL ------------------------------
def tool_nl2sql(state, question: str, table: Optional[str] = None) -> Dict[str, Any]:
    """OpenAI-backed NL→SQL (single DuckDB query)."""
    conn = _ensure_duckdb(state)
    table = (table or _pick_table(state) or "").lower()
    if not table: return {"ok": False, "error": "No table is available."}
    schema = cache_table_schema(state, table)

    client = _oai()
    if not client:
        return {"ok": True, "sql": f"-- (no OpenAI key) Try:\nSELECT * FROM {table} LIMIT 20;"}

    sys = "You convert natural-language questions into a SINGLE valid DuckDB SQL query. Output ONLY SQL."
    user = f"Table: {table}\nColumns: {', '.join(schema)}\nQuestion: {question}\n"
    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role":"system","content":sys},{"role":"user","content":user}],
        temperature=0.0,
        max_tokens=400,
    )
    sql = (resp.choices[0].message.content or "").strip().strip("`")
    return {"ok": True, "sql": sql}

# ------------------------------ Code explainer ------------------------------
def tool_explain_code(state, text_or_path: str) -> Dict[str, Any]:
    """Explains Python/SQL; if path exists, loads it; else uses text."""
    code = ""
    if os.path.isfile(text_or_path):
        with open(text_or_path, "r", encoding="utf-8", errors="ignore") as f:
            code = f.read()
    else:
        code = text_or_path

    lang = "sql" if re.search(r"\b(select|from|where|group by|join)\b", code, flags=re.I) else "python"
    summary = {"language": lang, "lines": len(code.splitlines())}

    notes = []
    if lang == "python":
        try:
            ast.parse(code)
            notes.append("Syntax: OK")
        except SyntaxError as e:
            notes.append(f"SyntaxError at line {e.lineno}: {e.msg}")

    client = _oai()
    llm_exp = None
    if client:
        sys = "Explain the following code briefly; include pitfalls and improvements. Be structured."
        resp = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role":"system","content":sys},{"role":"user","content":code}],
            temperature=0.2,
            max_tokens=500,
        )
        llm_exp = resp.choices[0].message.content

    return {"ok": True, "summary": summary, "static_notes": notes, "explanation": llm_exp}

# ------------------------------ Multi-file RAG helper ------------------------------
def tool_crossref(state, queries: List[str], k: int = 4) -> Dict[str, Any]:
    if not (state.index_ready and state.index_obj):
        return {"ok": False, "error": "Index not ready"}
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for q in queries:
        for hit in search(state.index_obj, q, k):
            src = hit.get("source","?")
            grouped.setdefault(src, []).append({
                "query": q, "score": float(hit.get("score",0.0)), "text": hit.get("text","")
            })
    return {"ok": True, "results": grouped}

# ------------------------------ Web search (live) ------------------------------
def _norm_news(items, *, title_key, url_key, date_key=None, source_key=None, limit=5):
    out = []
    for it in items[:limit]:
        t = it.get(title_key) or ""
        u = it.get(url_key) or ""
        if not (t and u):
            continue
        out.append({
            "title": t.strip(),
            "url": u.strip(),
            "date": (it.get(date_key) or "").strip() if date_key else "",
            "source": (it.get(source_key) or "").strip() if source_key else ""
        })
    return out

def tool_web_live(query: str, max_results: int = 5) -> dict:
    """
    Live headlines. Order: Serper.dev (Google) -> NewsAPI -> helpful error.
    Set SERPER_API_KEY or NEWSAPI_KEY in .env.
    """
    query = (query or "").strip()
    if not query:
        return {"ok": False, "message": "Empty query."}

    # 1) Serper.dev (Google News)
    serper_key = os.getenv("SERPER_API_KEY", "").strip()
    if serper_key:
        try:
            resp = requests.post(
                "https://google.serper.dev/news",
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json", "User-Agent": "rag-app/1.0"},
                json={"q": query, "num": max_results},
                timeout=20
            )
            data = resp.json()
            items = data.get("news", []) or []
            results = _norm_news(items, title_key="title", url_key="link", date_key="date", source_key="source", limit=max_results)
            if results:
                return {"ok": True, "provider": "serper", "query": query, "results": results}
        except Exception:
            pass

    # 2) NewsAPI.org
    newsapi_key = os.getenv("NEWSAPI_KEY", "").strip()
    if newsapi_key:
        try:
            resp = requests.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": query,
                    "pageSize": max(1, min(max_results, 10)),
                    "sortBy": "publishedAt",
                    "language": "en",
                    "apiKey": newsapi_key
                },
                headers={"User-Agent": "rag-app/1.0"},
                timeout=20
            )
            data = resp.json()
            if data.get("status") == "ok":
                items = data.get("articles", []) or []
                norm = []
                for a in items[:max_results]:
                    norm.append({
                        "title": a.get("title", "").strip(),
                        "url": (a.get("url") or "").strip(),
                        "date": (a.get("publishedAt") or "").strip(),
                        "source": (a.get("source", {}) or {}).get("name", "").strip()
                    })
                if norm:
                    return {"ok": True, "provider": "newsapi", "query": query, "results": norm}
        except Exception:
            pass

    return {"ok": False, "message": "No live search provider configured. Set SERPER_API_KEY or NEWSAPI_KEY in .env."}

# ------------------------------ Data profiling ------------------------------
def tool_data_profile(state, table: Optional[str] = None) -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    table = (table or _pick_table(state) or "").lower()
    if not table: return {"ok": False, "error": "No table is available."}

    df = _as_dataframe(conn, f"SELECT * FROM {table}")
    summary = {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "missing_perc": {c: float(df[c].isna().mean()) for c in df.columns},
        "quick_stats": df.describe(include="all").fillna("").to_dict(),
    }

    try:
        from ydata_profiling import ProfileReport  # type: ignore
        out_path = os.path.join(PROFILES_DIR, f"profile_{table}.html")
        ProfileReport(df, title=f"Profile – {table}", minimal=True).to_file(out_path)
        return {"ok": True, "table": table, "summary": summary, "report_path": out_path}
    except Exception:
        return {"ok": True, "table": table, "summary": summary}

# ------------------------------ Automated insights ------------------------------
def tool_auto_insights(state, table: Optional[str] = None, max_points: int = 2000) -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    table = (table or _pick_table(state) or "").lower()
    if not table: return {"ok": False, "error": "No table is available."}
    df = _as_dataframe(conn, f"SELECT * FROM {table}")
    sample = df.sample(min(len(df), max_points), random_state=42) if len(df) else df

    for c in sample.columns:
        if sample[c].dtype == object:
            try:
                sample[c] = pd.to_datetime(sample[c], errors="ignore", infer_datetime_format=True)
            except Exception:
                pass

    basics = {
        "shape": sample.shape,
        "num_cols": [c for c in sample.columns if pd.api.types.is_numeric_dtype(sample[c])],
        "cat_cols": [c for c in sample.columns if not pd.api.types.is_numeric_dtype(sample[c])],
        "head": sample.head(5).to_dict(orient="records"),
        "stats": sample.describe(include="all").fillna("").to_dict(),
    }

    client = _oai()
    if not client:
        return {"ok": True, "insights": "Heuristic insights: check high-variance numerics, top categories, and any seasonality on date columns.", "context": basics}

    sys = "Write crisp bullet-point insights from the dataset summary. Note trends, outliers, drivers, and follow-ups."
    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role":"system","content":sys},{"role":"user","content":json.dumps(basics)}],
        temperature=0.2, max_tokens=500,
    )
    return {"ok": True, "insights": resp.choices[0].message.content, "context": basics}

# ============================
# EXTRA / ADVANCED TOOLING
# ============================

# Hybrid Search (BM25 + vectors)
def tool_hybrid_search(state, query: str, k: int = 8) -> Dict[str, Any]:
    results = []
    try:
        from rank_bm25 import BM25Okapi  # type: ignore
    except Exception:
        BM25Okapi = None

    vec_hits = []
    if getattr(state, "index_ready", False) and state.index_obj:
        vec_hits = search(state.index_obj, query, k)

    bm25_hits = []
    if BM25Okapi and getattr(state, "index_obj", None) and hasattr(state.index_obj, "metadatas"):
        try:
            corpus = [m.get("text","") for m in state.index_obj.metadatas]
            bm25 = BM25Okapi([c.split() for c in corpus if isinstance(c, str)])
            scores = bm25.get_scores(query.split())
            top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
            for i in top_idx:
                if i < len(state.index_obj.metadatas):
                    md = state.index_obj.metadatas[i]
                    bm25_hits.append({"source": md.get("source","?"), "text": corpus[i], "score": float(scores[i])})
        except Exception:
            pass

    pool = []
    for h in vec_hits:
        pool.append(("v", h.get("source","?"), h.get("text",""), float(h.get("score", 0.0))))
    for h in bm25_hits:
        pool.append(("b", h.get("source","?"), h.get("text",""), float(h.get("score", 0.0))))

    seen: Dict[Tuple[str, str], float] = {}
    for _typ, src, txt, sc in pool:
        key = (src, (txt or "")[:200])
        seen[key] = max(seen.get(key, sc), sc)

    ranked = sorted(([src, txt, sc] for (src, txt), sc in seen.items()), key=lambda x: x[2], reverse=True)[:k]
    for i, (src, txt, sc) in enumerate(ranked, 1):
        results.append({"n": i, "source": src, "text": txt, "score": sc})
    return {"ok": True, "results": results}

# Forecasting (Prophet if installed; fallback naive)
def tool_forecast(state, table: str, date_col: str, y_col: str, periods: int = 12) -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    try:
        df = _as_dataframe(conn, f"SELECT {date_col} AS ds, {y_col} AS y FROM {table}")
        df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
        df = df.dropna(subset=["ds", "y"])
    except Exception as e:
        return {"ok": False, "error": f"Load error: {e}"}

    try:
        from prophet import Prophet  # type: ignore
        m = Prophet()
        m.fit(df)
        future = m.make_future_dataframe(periods=periods, freq="D")
        fc = m.predict(future)[["ds","yhat","yhat_lower","yhat_upper"]].tail(periods)
        return {"ok": True, "forecast": fc.to_dict(orient="records")}
    except Exception:
        if df.empty:
            return {"ok": False, "error": "Not enough data"}
        last = float(df["y"].tail(1).iloc[0])
        proj = [{"ds": str(df["ds"].max() + pd.Timedelta(days=i+1)), "yhat": last} for i in range(periods)]
        return {"ok": True, "forecast": proj, "note": "Prophet not installed; used naive projection."}

# Anomaly Detection
def tool_detect_anomalies(state, table: str, x_col: str, y_col: str, contamination: float = 0.05) -> Dict[str, Any]:
    from sklearn.ensemble import IsolationForest
    conn = _ensure_duckdb(state)
    try:
        df = _as_dataframe(conn, f"SELECT {x_col} AS x, {y_col} AS y FROM {table}")
    except Exception as e:
        return {"ok": False, "error": f"Load error: {e}"}
    if df.empty or not pd.api.types.is_numeric_dtype(df["y"]):
        return {"ok": False, "error": "Need numeric y column with data."}
    model = IsolationForest(contamination=float(contamination), random_state=42)
    preds = model.fit_predict(df[["y"]])
    df["anomaly"] = (preds == -1)
    out = df[df["anomaly"]].to_dict(orient="records")
    return {"ok": True, "anomalies": out, "count": len(out)}

# Data Quality Expectations (lightweight; optional ydata-profiling)
def tool_data_expectations(state, table: str) -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    try:
        df = _as_dataframe(conn, f"SELECT * FROM {table}")
    except Exception as e:
        return {"ok": False, "error": f"Load error: {e}"}
    summary = {
        "rows": len(df),
        "cols": len(df.columns),
        "nulls_per_col": {c: int(df[c].isna().sum()) for c in df.columns},
        "dtypes": {c: str(df[c].dtype) for c in df.columns}
    }
    try:
        from ydata_profiling import ProfileReport  # type: ignore
        profile_html = os.path.join(DATA_DIR, f"profile_{table}.html")
        ProfileReport(df, title=f"Profile - {table}", minimal=True).to_file(profile_html)
        summary["profile_html"] = profile_html
    except Exception:
        summary["note"] = "ydata-profiling not installed; returned lightweight summary."
    return {"ok": True, "summary": summary}

# PII Redaction
def tool_pii_redact_text(text: str) -> Dict[str, Any]:
    masked = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    masked = re.sub(r"\+?\d[\d ()-]{7,}\d", "[PHONE]", masked)
    return {"ok": True, "redacted": masked}

# Entity/Relation Extraction (spaCy)
def tool_extract_entities_relations(text_or_path: str) -> Dict[str, Any]:
    text = text_or_path
    if os.path.exists(text_or_path):
        try:
            with open(text_or_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception as e:
            return {"ok": False, "error": f"Read error: {e}"}
    try:
        import spacy  # type: ignore
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        return {"ok": False, "error": "spaCy or model not installed (en_core_web_sm)."}
    doc = nlp(text[:200000])
    ents = [{"text": e.text, "label": e.label_} for e in doc.ents]
    import itertools
    edges = []
    for sent in doc.sents:
        sent_ents = [e.text for e in sent.ents]
        for a, b in itertools.combinations(sorted(set(sent_ents)), 2):
            edges.append({"source": a, "target": b, "relation": "co_occurs"})
    return {"ok": True, "entities": ents, "edges": edges[:1000]}

# OCR (images/PDF)
def tool_ocr_extract(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {"ok": False, "error": "File not found."}
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore
        if path.lower().endswith((".png",".jpg",".jpeg",".bmp",".tiff",".tif")):
            img = Image.open(path)
            txt = pytesseract.image_to_string(img)
            return {"ok": True, "text": txt}
        else:
            import pdfplumber  # type: ignore
            out = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    im = page.to_image(resolution=300).original
                    out.append(pytesseract.image_to_string(im))
            return {"ok": True, "text": "\n".join(out)}
    except Exception as e:
        return {"ok": False, "error": f"OCR error: {e}"}

# Guarded NL→SQL (rule-based)
def tool_nl2sql_guard(state, question: str, table: Optional[str] = None) -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    table = (table or _pick_table(state))
    if not table:
        return {"ok": False, "error": "No table available."}
    cols = cache_table_schema(state, table)
    q = question.lower()
    agg = "sum" if any(w in q for w in ["total","sum","revenue","sales","amount"]) else "count"
    group_col = None
    for c in cols:
        if re.search(r"(date|month|year|category|segment|region|product|customer)", c, flags=re.I):
            group_col = c; break
    y_col = None
    df_head = _as_dataframe(conn, f"SELECT * FROM {table} LIMIT 50")
    for c in df_head.columns:
        if pd.api.types.is_numeric_dtype(df_head[c]):
            y_col = c; break
    if agg == "sum" and not y_col:
        agg = "count"
    if group_col:
        if agg == "count":
            sql = f"SELECT {group_col} AS group_by, COUNT(*) AS value FROM {table} GROUP BY 1 ORDER BY 2 DESC LIMIT 50"
        else:
            sql = f"SELECT {group_col} AS group_by, {agg}({y_col}) AS value FROM {table} GROUP BY 1 ORDER BY 2 DESC LIMIT 50"
    else:
        sql = f"SELECT * FROM {table} LIMIT 50"
    return {"ok": True, "sql": sql, "table": table}

# A/B Test
def tool_ab_test(state, table: str, group_col: str, metric_col: str, a_value: str, b_value: str) -> Dict[str, Any]:
    from scipy import stats  # type: ignore
    conn = _ensure_duckdb(state)
    try:
        df = _as_dataframe(conn, f"SELECT {group_col} AS g, {metric_col} AS m FROM {table} WHERE {group_col} IN ('{a_value}','{b_value}')")
    except Exception as e:
        return {"ok": False, "error": f"Load error: {e}"}
    A = df.loc[df["g"]==a_value, "m"].dropna().astype(float)
    B = df.loc[df["g"]==b_value, "m"].dropna().astype(float)
    if len(A) < 5 or len(B) < 5:
        return {"ok": False, "error": "Not enough samples for A/B test."}
    t, p = stats.ttest_ind(A, B, equal_var=False)
    lift = (B.mean() - A.mean()) / max(A.mean(), 1e-9)
    return {"ok": True, "summary": {"A_mean": float(A.mean()), "B_mean": float(B.mean()),
                                    "lift": float(lift), "t_stat": float(t), "p_value": float(p)}}

# Scheduled Report (HTML)
def tool_schedule_report(state, table: Optional[str] = None, title: str = "KPI Report") -> Dict[str, Any]:
    conn = _ensure_duckdb(state)
    table = table or _pick_table(state)
    if not table:
        return {"ok": False, "error": "No table available."}
    try:
        df = _as_dataframe(conn, f"SELECT * FROM {table} LIMIT 1000")
    except Exception as e:
        return {"ok": False, "error": f"Load error: {e}"}
    out_dir = DATA_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"report_{table}.html")
    html = f"<h2>{title} — {table}</h2><p>Rows: {len(df)}</p>{df.head(50).to_html(index=False)}"
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return {"ok": True, "html": path, "note": "Saved simple HTML. Wire APScheduler/SMTP if you want emailing."}

# Cache Clear
def tool_cache_clear() -> Dict[str, Any]:
    return {"ok": True, "message": "No persistent cache wired; nothing to clear."}

# Notebook Runner
def tool_run_notebook(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {"ok": False, "error": "Notebook not found."}
    try:
        import nbformat  # type: ignore
        from nbclient import execute  # type: ignore
        nb = nbformat.read(path, as_version=4)
        execute(nb, timeout=120)
        out_path = path.replace(".ipynb", "_executed.ipynb")
        nbformat.write(nb, out_path)
        return {"ok": True, "executed_path": out_path}
    except Exception as e:
        return {"ok": False, "error": f"Notebook run failed: {e}"}

# Google Sheet → DuckDB (CSV export URL) – returns the data; caller may register
def tool_sync_google_sheet(sheet_csv_url: str, table_name: str = "google_sheet") -> Dict[str, Any]:
    try:
        df = pd.read_csv(sheet_csv_url)
    except Exception as e:
        return {"ok": False, "error": f"Read error: {e}"}
    return {"ok": True, "rows": len(df), "columns": list(df.columns), "hint": "Register with DuckDB via register_tabular_files if needed."}

# Graph RAG placeholder
def tool_graph_rag_query(state, question: str) -> Dict[str, Any]:
    try:
        import networkx as nx  # type: ignore
    except Exception:
        return {"ok": False, "error": "networkx not installed."}
    return {"ok": True, "answer": "Graph RAG placeholder; wire a real graph index for entity/path queries."}

# STT (Whisper)
def tool_stt(audio_path: str) -> Dict[str, Any]:
    if not os.path.exists(audio_path):
        return {"ok": False, "error": "Audio file not found."}
    try:
        import whisper  # type: ignore
        model = whisper.load_model("base")
        res = model.transcribe(audio_path)
        return {"ok": True, "text": res.get("text","")}
    except Exception as e:
        return {"ok": False, "error": f"STT failed: {e}"}

# TTS (gTTS)
def tool_tts(text: str) -> Dict[str, Any]:
    try:
        from gtts import gTTS  # type: ignore
        out = os.path.join(DATA_DIR, "tts_output.mp3")
        os.makedirs(DATA_DIR, exist_ok=True)
        gTTS(text).save(out)
        return {"ok": True, "audio_path": out}
    except Exception as e:
        return {"ok": False, "error": f"TTS failed: {e}"}

# Fine-tune stub
def tool_finetune_stub(config: Dict[str, Any]) -> Dict[str, Any]:
    return {"ok": True, "message": "Fine-tuning stub; wire your provider API here.", "config_echo": config}

# Code Lint & Security Scan
def tool_code_scan(path_or_text: str) -> Dict[str, Any]:
    if os.path.exists(path_or_text):
        target = path_or_text
    else:
        os.makedirs(DATA_DIR, exist_ok=True)
        target = os.path.join(DATA_DIR, "_scan_snippet.py")
        with open(target, "w", encoding="utf-8") as f:
            f.write(path_or_text)
    report = {}
    try:
        r = subprocess.run(["ruff", "check", target, "--output-format=json"], capture_output=True, text=True)
        report["ruff"] = r.stdout or r.stderr
    except Exception:
        report["ruff"] = "ruff not available"
    try:
        b = subprocess.run(["bandit", "-r", target, "-f", "json"], capture_output=True, text=True)
        report["bandit"] = b.stdout or b.stderr
    except Exception:
        report["bandit"] = "bandit not available"
    return {"ok": True, "report": report}

# Multi-file RAG planning stub
def tool_multi_file_plan(state, question: str) -> Dict[str, Any]:
    scopes = sorted({os.path.basename(p) for p in getattr(state, "uploaded_paths", [])})
    plan = [{"file": f, "sub_query": question} for f in scopes]
    return {"ok": True, "plan": plan, "note": "Stub plan; execute per-file search and merge answers."}
