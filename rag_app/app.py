# app.py
from __future__ import annotations

import os
import json
import shutil
import time
from dotenv import load_dotenv
import streamlit as st

# ---------- Local modules ----------
from parsers import load_file, SUPPORTED_EXTS
from rag_core import index_documents
from model_gateway import ModelGateway
from auth import Auth, User

from tools import (
    register_tabular_files,
    tool_list_sql_tables,
    tool_search_documents,
    tool_web_search,
    tool_sql_query,
    tool_python,
    tool_ml_train,
    tool_ml_predict,
    tool_auto_visualize,
    tool_pdf_tables,
    tool_generate_dashboard,
    tool_nl2sql,
    tool_explain_code,
    tool_crossref,
    tool_web_live,
    tool_data_profile,
    tool_auto_insights,
    tool_hybrid_search,
    tool_forecast,
    tool_detect_anomalies,
    tool_data_expectations,
    tool_pii_redact_text,
    tool_extract_entities_relations,
    tool_ocr_extract,
    tool_nl2sql_guard,
    tool_ab_test,
    tool_schedule_report,
    tool_cache_clear,
    tool_run_notebook,
    tool_sync_google_sheet,
    tool_graph_rag_query,
    tool_stt,
    tool_tts,
    tool_finetune_stub,
    tool_code_scan,
    tool_multi_file_plan,
)

# =========================== Setup ===========================
load_dotenv()
st.set_page_config(page_title="RAG Docs Chat", layout="wide")

# Session state must exist before any access
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploaded_paths", [])
ss.setdefault("index_ready", False)
ss.setdefault("index_obj", None)
ss.setdefault("last_prompt", None)
ss.setdefault("memory_notes", "")
ss.setdefault("use_memory", True)
ss.setdefault("models", {})
ss.setdefault("registered_tables", set())
ss.setdefault("last_sql_df", None)
ss.setdefault("last_python_figs", [])
ss.setdefault("last_plotly_figs", [])
ss.setdefault("mode", "auto")  # router override: auto/docs/data

# --- Auth state defaults (must come after ss is defined)
ss.setdefault("user", None)        # holds User dataclass or None
ss.setdefault("auth_mode", "login")  # 'login' | 'signup' | 'change_pw'

# Paths
INDEX_DIR = os.getenv("INDEX_DIR", "data")
UPLOAD_DIR = os.path.join(INDEX_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Gateways
_gateway = ModelGateway()
AUTH = Auth()  # uses data/users.db by default


# ======================= Auth Gate ===========================
def render_auth_gate() -> bool:
    """Render login / sign-up / change-pw. Return True when authenticated."""
    st.title("🔐 Sign in to continue")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Login", type="secondary"):
            ss.auth_mode = "login"
    with c2:
        if st.button("Sign up", type="secondary"):
            ss.auth_mode = "signup"
    with c3:
        if st.button("Change Password", type="secondary"):
            ss.auth_mode = "change_pw" if ss.user else "login"

    st.write("---")

    if ss.auth_mode == "signup":
        st.subheader("Create an account")
        with st.form("signup_form"):
            email = st.text_input("Email")
            name = st.text_input("Full name")
            pw = st.text_input("Password", type="password")
            pw2 = st.text_input("Confirm password", type="password")
            ok = st.form_submit_button("Create account")
        if ok:
            if pw != pw2:
                st.error("Passwords do not match.")
            else:
                ok, msg = AUTH.create_user(email, name, pw)
                (st.success if ok else st.error)(msg)
                if ok:
                    ss.auth_mode = "login"

    if ss.auth_mode == "change_pw":
        if not ss.user:
            st.info("Please log in first.")
            ss.auth_mode = "login"
        else:
            st.subheader("Change password")
            with st.form("pw_form"):
                old = st.text_input("Old password", type="password")
                new = st.text_input("New password", type="password")
                new2 = st.text_input("Confirm new password", type="password")
                ok = st.form_submit_button("Update password")
            if ok:
                if new != new2:
                    st.error("New passwords do not match.")
                else:
                    ok, msg = AUTH.change_password(ss.user.id, old, new)
                    (st.success if ok else st.error)(msg)

    if ss.auth_mode == "login":
        st.subheader("Log in")
        with st.form("login_form"):
            email = st.text_input("Email")
            pw = st.text_input("Password", type="password")
            remember = st.checkbox("Keep me signed in", value=True)
            ok = st.form_submit_button("Sign in")
        if ok:
            user, msg = AUTH.verify_user(email, pw)
            if user:
                ss.user = user
                if remember:
                    st.session_state["__auth_stamp__"] = int(time.time())
                st.success(f"Welcome back, {user.name}!")
                st.rerun()
            else:
                st.error(msg)

    return ss.user is not None


# Stop app rendering until authenticated
if ss.user is None:
    if not render_auth_gate():
        st.stop()


# ==================== Data Context Helper ====================
def _build_data_context(state) -> str:
    """Small context block of available SQL tables/columns to help routing."""
    try:
        register_tabular_files(state)
        res = tool_list_sql_tables(state)
        if not res.get("ok") or not res.get("tables"):
            return ""
        tables = res["tables"]
        lines = []
        if len(tables) == 1:
            lines.append(f"DEFAULT_TABLE: {tables[0]['table']}")
        for t in tables:
            cols = ", ".join(t.get("columns", [])[:60])
            lines.append(f"- {t['table']}: {cols}")
        return "\n".join(lines)
    except Exception:
        return ""


# ======================= Agent Router ========================
def agentic_answer(prompt: str, state):
    """
    Routes to tools based on:
      - user 'Assistant mode' (auto/docs/data)
      - index availability
      - available tabular context
    """
    tools = []

    index_available = bool(state.index_ready and state.index_obj)
    if index_available:
        tools.append({
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": "Retrieve relevant passages from uploaded files (obeys selected query scope).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": int(os.getenv("TOP_K", "8"))}
                    },
                    "required": ["query"]
                }
            }
        })

    if os.getenv("ENABLE_WEB", "0") == "1":
        tools.append({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Summarize a topic from Wikipedia.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "sentences": {"type": "integer", "default": 3}
                    },
                    "required": ["query"]
                }
            }
        })

    tools.extend([
        {"type": "function", "function": {
            "name": "list_sql_tables",
            "description": "List available DuckDB tables and their columns.",
            "parameters": {"type": "object", "properties": {}}
        }},
        {"type": "function", "function": {
            "name": "sql_query",
            "description": "Run SQL against uploaded tabular data (DuckDB).",
            "parameters": {"type": "object", "properties": {
                "sql": {"type": "string"}
            }, "required": ["sql"]}
        }},
        {"type": "function", "function": {
            "name": "python_run",
            "description": "Run small Python for analytics/plots. Use `out` for text; matplotlib figures auto-captured.",
            "parameters": {"type": "object", "properties": {
                "code": {"type": "string"}
            }, "required": ["code"]}
        }},
        {"type": "function", "function": {
            "name": "ml_train",
            "description": "Train a quick model on a DuckDB table.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"},
                "target": {"type": "string"},
                "task": {"type": "string", "enum": ["classification", "regression", "auto"], "default": "auto"},
                "test_size": {"type": "number", "default": 0.2}
            }, "required": ["table", "target"]}
        }},
        {"type": "function", "function": {
            "name": "ml_predict",
            "description": "Predict with a trained model id on provided rows.",
            "parameters": {"type": "object", "properties": {
                "model_id": {"type": "string"},
                "rows": {"type": "array", "items": {"type": "object"}}
            }, "required": ["model_id", "rows"]}
        }},
        {"type": "function", "function": {
            "name": "auto_visualize",
            "description": "Auto create a Plotly chart from current dataset.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"},
                "x": {"type": "string"},
                "y": {"type": "string"},
                "color": {"type": "string"},
                "agg": {"type": "string", "enum": ["sum", "mean", "count", "max", "min"], "default": "sum"},
                "kind": {"type": "string", "enum": ["bar", "line", "pie", "scatter"]},
                "top": {"type": "integer"}
            }}
        }},
        {"type": "function", "function": {
            "name": "pdf_tables",
            "description": "Extract tables from a PDF file and register as DuckDB tables.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}
            }, "required": ["path"]}
        }},
        {"type": "function", "function": {
            "name": "generate_dashboard",
            "description": "Create KPIs and charts from the active table.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"},
                "top_k": {"type": "integer", "default": 10}
            }}
        }},
        {"type": "function", "function": {
            "name": "nl2sql",
            "description": "Convert a data question to a single DuckDB SQL query.",
            "parameters": {"type": "object", "properties": {
                "question": {"type": "string"},
                "table": {"type": "string"}
            }, "required": ["question"]}
        }},
        {"type": "function", "function": {
            "name": "explain_code",
            "description": "Explain Python/SQL code from text or a file path.",
            "parameters": {"type": "object", "properties": {
                "text_or_path": {"type": "string"}
            }, "required": ["text_or_path"]}
        }},
        {"type": "function", "function": {
            "name": "crossref",
            "description": "Search RAG index with multiple queries and group by source.",
            "parameters": {"type": "object", "properties": {
                "queries": {"type": "array", "items": {"type": "string"}},
                "k": {"type": "integer", "default": 4}
            }, "required": ["queries"]}
        }},
        {"type": "function", "function": {
            "name": "web_live",
            "description": "Live web search (Serper/NewsAPI if configured).",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 5}
            }, "required": ["query"]}
        }},
        {"type": "function", "function": {
            "name": "data_profile",
            "description": "Generate a dataset profile (and HTML if ydata-profiling installed).",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"}
            }}
        }},
        {"type": "function", "function": {
            "name": "auto_insights",
            "description": "Generate AI-written insights from the dataset.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"},
                "max_points": {"type": "integer", "default": 2000}
            }}
        }},
        {"type": "function", "function": {
            "name": "hybrid_search",
            "description": "BM25 + vector hybrid search.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "default": 8}
            }, "required": ["query"]}
        }},
        {"type": "function", "function": {
            "name": "forecast",
            "description": "Time-series forecast.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"},
                "date_col": {"type": "string"},
                "y_col": {"type": "string"},
                "periods": {"type": "integer", "default": 12}
            }, "required": ["table", "date_col", "y_col"]}
        }},
        {"type": "function", "function": {
            "name": "detect_anomalies",
            "description": "IsolationForest anomalies on a metric.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"},
                "x_col": {"type": "string"},
                "y_col": {"type": "string"},
                "contamination": {"type": "number", "default": 0.05}
            }, "required": ["table", "x_col", "y_col"]}
        }},
        {"type": "function", "function": {
            "name": "data_expectations",
            "description": "Data quality summary/profile.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"}
            }, "required": ["table"]}
        }},
        {"type": "function", "function": {
            "name": "pii_redact_text",
            "description": "Mask PII in text.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string"}
            }, "required": ["text"]}
        }},
        {"type": "function", "function": {
            "name": "extract_entities_relations",
            "description": "NER + co-occurrence edges.",
            "parameters": {"type": "object", "properties": {
                "text_or_path": {"type": "string"}
            }, "required": ["text_or_path"]}
        }},
        {"type": "function", "function": {
            "name": "ocr_extract",
            "description": "OCR text from image/PDF.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}
            }, "required": ["path"]}
        }},
        {"type": "function", "function": {
            "name": "nl2sql_guard",
            "description": "Schema-aware NL→SQL (single query; rule-based).",
            "parameters": {"type": "object", "properties": {
                "question": {"type": "string"},
                "table": {"type": "string"}
            }, "required": ["question"]}
        }},
        {"type": "function", "function": {
            "name": "ab_test",
            "description": "A/B test analyzer.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"},
                "group_col": {"type": "string"},
                "metric_col": {"type": "string"},
                "a_value": {"type": "string"},
                "b_value": {"type": "string"}
            }, "required": ["table", "group_col", "metric_col", "a_value", "b_value"]}
        }},
        {"type": "function", "function": {
            "name": "schedule_report",
            "description": "Save a simple KPI HTML report.",
            "parameters": {"type": "object", "properties": {
                "table": {"type": "string"},
                "title": {"type": "string"}
            }}
        }},
        {"type": "function", "function": {
            "name": "cache_clear",
            "description": "Clear caches.",
            "parameters": {"type": "object", "properties": {}}
        }},
        {"type": "function", "function": {
            "name": "run_notebook",
            "description": "Execute a .ipynb and save output.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}
            }, "required": ["path"]}
        }},
        {"type": "function", "function": {
            "name": "sync_google_sheet",
            "description": "Load a CSV-exported Google Sheet.",
            "parameters": {"type": "object", "properties": {
                "sheet_csv_url": {"type": "string"},
                "table_name": {"type": "string"}
            }, "required": ["sheet_csv_url"]}
        }},
        {"type": "function", "function": {
            "name": "graph_rag_query",
            "description": "Ask the graph RAG index (stub).",
            "parameters": {"type": "object", "properties": {
                "question": {"type": "string"}
            }, "required": ["question"]}
        }},
        {"type": "function", "function": {
            "name": "stt",
            "description": "Speech-to-text.",
            "parameters": {"type": "object", "properties": {
                "audio_path": {"type": "string"}
            }, "required": ["audio_path"]}
        }},
        {"type": "function", "function": {
            "name": "tts",
            "description": "Text-to-speech (mp3).",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string"}
            }, "required": ["text"]}
        }},
        {"type": "function", "function": {
            "name": "finetune_stub",
            "description": "Fine-tune placeholder.",
            "parameters": {"type": "object", "properties": {
                "config": {"type": "object"}
            }, "required": ["config"]}
        }},
        {"type": "function", "function": {
            "name": "code_scan",
            "description": "Run ruff/bandit on code.",
            "parameters": {"type": "object", "properties": {
                "path_or_text": {"type": "string"}
            }, "required": ["path_or_text"]}
        }},
        {"type": "function", "function": {
            "name": "multi_file_plan",
            "description": "Plan multi-file RAG.",
            "parameters": {"type": "object", "properties": {
                "question": {"type": "string"}
            }, "required": ["question"]}
        }},
    ])

    data_ctx = _build_data_context(state)
    data_block = f"\n\n[DATA CONTEXT]\n{data_ctx}\n" if data_ctx else ""
    mem = (state.memory_notes or "").strip()
    mem_block = f"\n\n[SESSION NOTES]\n{mem}\n" if (state.use_memory and mem) else ""

    sys = (
        "You are a routing assistant. Pick ONE tool if helpful; otherwise answer directly.\n"
        "- Prefer search_documents for questions about uploaded files; add citations [1],[2] from tool output.\n"
        "- If unsure about tables/columns, call list_sql_tables first.\n"
        "- Use sql_query for data questions; python_run for quick analytics.\n"
        "- Use auto_visualize / generate_dashboard for charts.\n"
        "- Use nl2sql/nl2sql_guard to draft SQL, then call sql_query.\n"
        f"{data_block}{mem_block}"
    )
    messages = [{"role": "system", "content": sys}, {"role": "user", "content": prompt}]

    if state.mode == "docs":
        if index_available:
            res = tool_search_documents(state, prompt, int(os.getenv("TOP_K", "8")))
            citations = res.get("results", [])
            tool_content = (
                "\n\n".join(
                    f"[{c['n']}] (source: {c['source']}, score: {c['score']:.3f})\n{c['text'][:1500]}"
                    for c in citations
                )
                if citations else "(no results)"
            )
            messages.append({"role": "assistant", "tool_calls": [{
                "id": "tc1",
                "type": "function",
                "function": {"name": "search_documents", "arguments": json.dumps({"query": prompt})}
            }]})
            messages.append({"role": "tool", "tool_call_id": "tc1", "name": "search_documents", "content": tool_content})
            second = _gateway.chat(messages=messages, temperature=0.2, max_tokens=900)
            final_text = second["choices"][0]["message"].get("content", "")
            if not citations:
                fb = _gateway.chat(
                    messages=[{"role": "system", "content": "You are a concise assistant."},
                              {"role": "user", "content": prompt}],
                    temperature=0.3, max_tokens=500
                )
                final_text = fb["choices"][0]["message"].get("content", final_text)
            return final_text, ["search_documents"], citations
        else:
            fb = _gateway.chat(
                messages=[{"role": "system", "content": "You are a helpful assistant."},
                          {"role": "user", "content": prompt}],
                temperature=0.3, max_tokens=500
            )
            return fb["choices"][0]["message"].get("content", ""), [], []

    if state.mode == "data":
        register_tabular_files(state)
        tool_list_sql_tables(state)

    first = _gateway.chat(messages=messages, temperature=0.2, max_tokens=600, tools=tools, tool_choice="auto")
    msg = first["choices"][0]["message"]
    tcs = msg.get("tool_calls")
    used, citations = [], []

    if not tcs:
        return msg.get("content", ""), used, citations

    tc = tcs[0]
    name = tc["function"]["name"]
    args = json.loads(tc["function"].get("arguments", "{}"))

    register_tabular_files(state)

    tool_content = "{}"
    if name == "search_documents":
        res = tool_search_documents(state, args.get("query", prompt), int(args.get("k", os.getenv("TOP_K", 8))))
        used.append(name)
        citations = res.get("results", [])
        tool_content = (
            "\n\n".join(
                f"[{c['n']}] (source: {c['source']}, score: {c['score']:.3f})\n{c['text'][:1500]}"
                for c in citations
            )
            if citations else "(no results)"
        )

    elif name == "web_search":
        res = tool_web_search(args.get("query", prompt), int(args.get("sentences", 3)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "list_sql_tables":
        res = tool_list_sql_tables(state)
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "sql_query":
        res = tool_sql_query(state, args.get("sql", "SELECT 1"))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "python_run":
        res = tool_python(state, args.get("code", "out='ok'"))
        used.append(name)
        tool_content = json.dumps({"text": res.get("text", ""), "plotted": res.get("plotted", False)})

    elif name == "ml_train":
        res = tool_ml_train(state, args.get("table", ""), args.get("target", ""), args.get("task", "auto"),
                            float(args.get("test_size", 0.2)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "ml_predict":
        res = tool_ml_predict(state, args.get("model_id", ""), args.get("rows", []))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "auto_visualize":
        res = tool_auto_visualize(state, args.get("table"), args.get("x"), args.get("y"),
                                  args.get("color"), args.get("agg", "sum"),
                                  args.get("kind"), args.get("top"))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "pdf_tables":
        res = tool_pdf_tables(state, args.get("path", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "generate_dashboard":
        res = tool_generate_dashboard(state, args.get("table"), int(args.get("top_k", 10)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "nl2sql":
        res = tool_nl2sql(state, args.get("question", ""), args.get("table"))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "explain_code":
        res = tool_explain_code(state, args.get("text_or_path", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "crossref":
        res = tool_crossref(state, args.get("queries", []), int(args.get("k", 4)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "web_live":
        res = tool_web_live(args.get("query", ""), int(args.get("max_results", 5)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "data_profile":
        res = tool_data_profile(state, args.get("table"))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "auto_insights":
        res = tool_auto_insights(state, args.get("table"), int(args.get("max_points", 2000)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "hybrid_search":
        res = tool_hybrid_search(state, args.get("query", ""), int(args.get("k", 8)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "forecast":
        res = tool_forecast(state, args.get("table", ""), args.get("date_col", ""),
                            args.get("y_col", ""), int(args.get("periods", 12)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "detect_anomalies":
        res = tool_detect_anomalies(state, args.get("table", ""), args.get("x_col", ""),
                                    args.get("y_col", ""), float(args.get("contamination", 0.05)))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "data_expectations":
        res = tool_data_expectations(state, args.get("table", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "pii_redact_text":
        res = tool_pii_redact_text(args.get("text", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "extract_entities_relations":
        res = tool_extract_entities_relations(args.get("text_or_path", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "ocr_extract":
        res = tool_ocr_extract(args.get("path", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "nl2sql_guard":
        res = tool_nl2sql_guard(state, args.get("question", ""), args.get("table"))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "ab_test":
        res = tool_ab_test(state, args.get("table", ""), args.get("group_col", ""),
                           args.get("metric_col", ""), args.get("a_value", "A"), args.get("b_value", "B"))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "schedule_report":
        res = tool_schedule_report(state, args.get("table"), args.get("title", "KPI Report"))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "cache_clear":
        res = tool_cache_clear()
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "run_notebook":
        res = tool_run_notebook(args.get("path", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "sync_google_sheet":
        res = tool_sync_google_sheet(args.get("sheet_csv_url", ""), args.get("table_name", "google_sheet"))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "graph_rag_query":
        res = tool_graph_rag_query(state, args.get("question", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "stt":
        res = tool_stt(args.get("audio_path", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "tts":
        res = tool_tts(args.get("text", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "finetune_stub":
        res = tool_finetune_stub(args.get("config", {}))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "code_scan":
        res = tool_code_scan(args.get("path_or_text", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    elif name == "multi_file_plan":
        res = tool_multi_file_plan(state, args.get("question", ""))
        used.append(name)
        tool_content = json.dumps(res, ensure_ascii=False)

    messages.append({"role": "assistant", "tool_calls": [tc]})
    messages.append({"role": "tool", "tool_call_id": tc.get("id", "tc1"), "name": name, "content": tool_content})
    second = _gateway.chat(messages=messages, temperature=0.2, max_tokens=900)
    final_text = second["choices"][0]["message"].get("content", "")

    if name == "search_documents" and not citations:
        fb = _gateway.chat(
            messages=[{"role": "system", "content": "You are a helpful assistant. Be concise and accurate."},
                      {"role": "user", "content": prompt}],
            temperature=0.3, max_tokens=500
        )
        final_text = fb["choices"][0]["message"].get("content", final_text)

    return final_text, used, citations


# ======================= Sidebar ============================
with st.sidebar:
    st.caption(f"Signed in as **{ss.user.name}** · {ss.user.email}")
    if st.button("🚪 Log out", use_container_width=True):
        ss.user = None
        ss.messages = []
        st.success("Signed out.")
        st.rerun()

    st.title("📚 Your Files")

    if st.button("🔄 Clear all uploads & chat", use_container_width=True):
        if os.path.exists(INDEX_DIR):
            shutil.rmtree(INDEX_DIR, ignore_errors=True)
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        ss.clear()
        st.rerun()

    st.caption("Upload PDFs, DOCX, TXT, CSV, XLSX, SQL")
    files = st.file_uploader(
        "Add files",
        accept_multiple_files=True,
        type=[e[1:] for e in SUPPORTED_EXTS],
    )

    saved = []
    if files:
        for f in files:
            dest = os.path.join(UPLOAD_DIR, f.name)
            with open(dest, "wb") as out:
                out.write(f.read())
            saved.append(dest)
        ss.uploaded_paths.extend(saved)

    if files and saved:
        with st.spinner("Indexing…"):
            raw = []
            for p in sorted(set(ss.uploaded_paths)):
                try:
                    text, name = load_file(p)
                    if text.strip():
                        raw.append({"text": text, "source": name, "path": p})
                except Exception as e:
                    st.warning(f"Failed to parse {os.path.basename(p)}: {e}")
            if raw:
                ss.index_obj = index_documents(raw)
                ss.index_ready = True
                st.toast("Index synced ✅", icon="✅")
            else:
                st.toast("Nothing to index", icon="⚠️")

    if ss.uploaded_paths:
        for p in sorted(set(ss.uploaded_paths)):
            st.write(f"• {os.path.basename(p)}")
    else:
        st.info("No files yet. Upload to begin.")

    file_map = {os.path.basename(p): p for p in ss.uploaded_paths}
    available_files = sorted(file_map.keys())
    ss.setdefault("query_scope", set(available_files))
    scope_sel = st.multiselect(
        "Limit answers to file(s)",
        options=available_files,
        default=sorted(ss.query_scope),
    )
    ss.query_scope = set(scope_sel)

    if st.button("⚙️ Build / Update Index", use_container_width=True):
        with st.spinner("Indexing…"):
            raw = []
            for p in sorted(set(ss.uploaded_paths)):
                try:
                    text, name = load_file(p)
                    if text.strip():
                        raw.append({"text": text, "source": name, "path": p})
                except Exception as e:
                    st.warning(f"Failed to parse {os.path.basename(p)}: {e}")
            if raw:
                ss.index_obj = index_documents(raw)
                ss.index_ready = True
                st.success("Index ready ✅")
            else:
                st.error("Nothing to index. Check files.")

    st.caption("Assistant mode")
    ss.mode = st.radio(
        "Assistant mode",
        options=["auto", "docs", "data"],
        index=["auto", "docs", "data"].index(ss.get("mode", "auto")),
        horizontal=True,
        label_visibility="collapsed",
    )

    st.caption(f"RAG status: {'✅ index ready' if ss.index_ready else '⛔ not indexed'}")
    if ss.index_ready:
        st.caption(
            "Scope: " + (", ".join(sorted(ss.query_scope)) if ss.get("query_scope") else "all files")
        )

    st.checkbox("Use chat learning (memory)", key="use_memory")
    cA, cB = st.columns(2)
    with cA:
        if st.button("🧠 Clear memory", use_container_width=True):
            ss.memory_notes = ""
            st.success("Session memory cleared.")
    with cB:
        if st.button("🧹 Clear chat only", use_container_width=True):
            ss.messages = []
            st.success("Chat cleared.")

    try:
        register_tabular_files(ss)
        res = tool_list_sql_tables(ss)
        if res.get("ok") and res.get("tables"):
            st.caption("Registered tables:")
            for t in res["tables"]:
                st.write(f"• {t['table']} ({len(t['columns'])} cols)")
    except Exception:
        pass


# ======================= Main Chat ===========================
st.title("🧠 RAG Chat – Ask about your documents")
if not ss.index_ready:
    st.info("Tip: Upload files and click **Build / Update Index** for cited answers. "
            "Switch Assistant mode to **docs** for PDF/DOCX questions.")

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask about your docs, data, or the web… (e.g., “what’s in this PDF?”, “plot sales by month”)")

if prompt and prompt != ss.last_prompt:
    ss.last_prompt = prompt
    ss.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            answer_text, used_tools, cites = agentic_answer(prompt, ss)
            st.markdown(answer_text)
            ss.messages.append({"role": "assistant", "content": answer_text})

            if ss.use_memory:
                from textwrap import shorten
                snippet = shorten(answer_text.replace("\n", " "), width=500, placeholder="…")
                ss.memory_notes = (ss.memory_notes + "\n- " + snippet)[-1500:]

            if cites:
                with st.expander("Sources"):
                    for c in cites:
                        st.markdown(f"**[{c['n']}] {c['source']}** — score: {c['score']:.3f}")
                        st.code(c['text'][:1200])

            if ss.last_sql_df is not None:
                st.dataframe(ss.last_sql_df)
            if ss.last_python_figs:
                for fig in ss.last_python_figs:
                    st.pyplot(fig, clear_figure=True)
                ss.last_python_figs = []
            if ss.last_plotly_figs:
                for fig in ss.last_plotly_figs:
                    st.plotly_chart(fig, use_container_width=True)
                ss.last_plotly_figs = []

        except Exception as e:
            err = f"⚠️ Error: {e}"
            st.error(err)
            ss.messages.append({"role": "assistant", "content": err})


# ===== Optional one-time clean per new Streamlit session =====
if "bootstrapped_clean" not in st.session_state:
    try:
        if os.path.isdir(UPLOAD_DIR):
            for name in os.listdir(UPLOAD_DIR):
                p = os.path.join(UPLOAD_DIR, name)
                try:
                    if os.path.isfile(p) or os.path.islink(p):
                        os.remove(p)
                    elif os.path.isdir(p):
                        shutil.rmtree(p, ignore_errors=True)
                except Exception:
                    pass
    finally:
        os.makedirs(UPLOAD_DIR, exist_ok=True)

    for fname in ("index.faiss", "meta.pkl"):
        try:
            p = os.path.join(INDEX_DIR, fname)
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass

    st.session_state.uploaded_paths = []
    st.session_state.index_ready = False
    st.session_state.index_obj = None
    st.session_state.bootstrapped_clean = True
    