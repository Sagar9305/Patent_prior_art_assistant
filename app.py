"""Patent prior-art screening assistant; results are preliminary, not legal advice."""

import html
import json
import os
import re
import threading
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TypedDict

import chromadb
import requests
import streamlit as st
from chromadb.errors import ChromaError
from dotenv import load_dotenv
from groq import APIError, Groq
from langgraph.graph import END, START, StateGraph

load_dotenv()
DEFAULT_MODEL = "openai/gpt-oss-20b"
MODEL = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_NAMESPACE = {"atom": "http://www.w3.org/2005/Atom"}
ARXIV_TIMEOUT = (5, 25)
_ARXIV_LOCK = threading.Lock()
_ARXIV_LAST_REQUEST = 0.0


class SourceDocument(TypedDict, total=False):
    type: str
    title: str
    text: str
    url: str
    score: float


class State(TypedDict, total=False):
    idea: str
    features: list[str]
    query: str
    docs: list[SourceDocument]
    warnings: list[str]
    comparison: str
    gaps: str
    report: str


class ArxivRateLimitError(RuntimeError):
    """Raised when arXiv continues rate-limiting after a bounded retry."""


def llm(prompt: str, *, json_mode: bool = False, max_tokens: int = 1200) -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key or key == "paste_here":
        raise ValueError("GROQ_API_KEY is missing or still has its placeholder value.")

    params = {
        "model": MODEL,
        "temperature": 0.2,
        "max_completion_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if json_mode:
        params["response_format"] = {"type": "json_object"}
    response = Groq(api_key=key).chat.completions.create(**params)
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The language model returned an empty response.")
    return content


def parse_json_object(text: str) -> dict[str, object]:
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("The language model returned invalid JSON. Please retry.") from exc
    if not isinstance(result, dict):
        raise ValueError("The language model response must be a JSON object.")
    return result


def retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


@st.cache_data(ttl=3600, show_spinner=False)
def arxiv(q: str) -> list[SourceDocument]:
    global _ARXIV_LAST_REQUEST
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", q)[:4]
    if not words:
        return []
    params = {
        "search_query": " AND ".join(f"all:{word}" for word in words),
        "max_results": 6,
        "sortBy": "relevance",
    }

    with _ARXIV_LOCK:
        for attempt in range(3):
            wait = 3.1 - (time.monotonic() - _ARXIV_LAST_REQUEST)
            if wait > 0:
                time.sleep(wait)
            _ARXIV_LAST_REQUEST = time.monotonic()
            response = requests.get(
                ARXIV_API_URL,
                params=params,
                headers={"User-Agent": "PatentPriorArtAssistant/1.0"},
                timeout=ARXIV_TIMEOUT,
            )
            if response.status_code != 429:
                response.raise_for_status()
                break

            if attempt == 2:
                raise ArxivRateLimitError(
                    "arXiv is still rate-limiting requests. Wait a minute and try again."
                )
            delay = retry_after_seconds(response.headers.get("Retry-After"))
            delay = delay if delay is not None else 3.1 * (2**attempt)
            if delay > 30:
                raise ArxivRateLimitError(
                    f"arXiv requested a {int(delay)} second wait. Please try again later."
                )
            time.sleep(max(3.1, delay))

    feed = ET.fromstring(response.text)
    documents: list[SourceDocument] = []
    for entry in feed.findall("atom:entry", ARXIV_NAMESPACE):
        title = " ".join(
            (entry.findtext("atom:title", "", ARXIV_NAMESPACE) or "").split()
        )
        abstract = " ".join(
            (entry.findtext("atom:summary", "", ARXIV_NAMESPACE) or "").split()
        )
        url = entry.findtext("atom:id", "", ARXIV_NAMESPACE) or ""
        if title:
            documents.append(
                {"type": "Paper", "title": title, "text": abstract[:600], "url": url}
            )
    return documents


@st.cache_data(ttl=3600, show_spinner=False)
def crossref(q: str) -> list[SourceDocument]:
    response = requests.get(
        "https://api.crossref.org/works",
        params={"query.bibliographic": q, "rows": 6},
        headers={"User-Agent": "PatentPriorArtAssistant/1.0"},
        timeout=(5, 25),
    )
    response.raise_for_status()
    items = response.json().get("message", {}).get("items", [])
    documents: list[SourceDocument] = []
    for item in items:
        titles = item.get("title") or []
        title = titles[0].strip() if titles and isinstance(titles[0], str) else ""
        if not title:
            continue
        abstract = html.unescape(re.sub(r"<[^>]+>", " ", item.get("abstract") or ""))
        abstract = " ".join(abstract.split())
        doi = item.get("DOI", "")
        url = f"https://doi.org/{doi}" if doi else item.get("URL", "")
        documents.append(
            {"type": "Paper", "title": title, "text": abstract[:600], "url": url}
        )
    return documents


@st.cache_data(ttl=3600, show_spinner=False)
def patents(q: str) -> list[SourceDocument]:
    key = os.getenv("SERPAPI_KEY")
    if not key or key == "paste_here_or_delete_line":
        raise ValueError("SERPAPI_KEY is missing or still has its placeholder value.")
    try:
        response = requests.get(
            "https://serpapi.com/search.json",
            params={"engine": "google_patents", "q": q, "api_key": key},
            timeout=(5, 25),
        )
    except requests.RequestException:
        raise ValueError("Could not reach SerpAPI. Check your connection and API settings.") from None
    if not response.ok:
        if response.status_code == 429:
            raise ValueError("SerpAPI is rate-limiting requests. Wait and try again.")
        raise ValueError(f"SerpAPI returned HTTP {response.status_code}.")
    payload = response.json()
    if payload.get("error"):
        raise ValueError("SerpAPI reported an error. Check your key and account limits.")
    documents: list[SourceDocument] = []
    for patent in payload.get("organic_results", [])[:8]:
        title = patent.get("title", "").strip()
        publication_number = patent.get("publication_number", "")
        url = patent.get("patent_link") or patent.get("link")
        if not url and publication_number:
            url = f"https://patents.google.com/patent/{publication_number}"
        if title:
            documents.append(
                {
                    "type": "Patent",
                    "title": title,
                    "text": patent.get("snippet", ""),
                    "url": url or "",
                }
            )
    return documents


def idea_agent(state: State) -> State:
    data = parse_json_object(
        llm(
            "Return a JSON object with 'features' (3-6 short technical features) and "
            "'query' (3-6 concise search keywords, space-separated) from this invention. "
            "Use only facts in the description.\n\n" + state["idea"],
            json_mode=True,
            max_tokens=500,
        )
    )
    features = data.get("features")
    query = data.get("query")
    if not isinstance(features, list) or not features or not all(
        isinstance(feature, str) and feature.strip() for feature in features
    ):
        raise ValueError("The language model returned invalid invention features.")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("The language model returned invalid search terms.")
    return {
        "features": [feature.strip() for feature in features[:6]],
        "query": query.strip(),
    }


def search_agent(state: State) -> State:
    docs: list[SourceDocument] = []
    warnings: list[str] = []
    for name, fn in [("Patents", patents), ("arXiv", arxiv), ("Crossref", crossref)]:
        try:
            docs.extend(fn(state["query"]))
        except ArxivRateLimitError as exc:
            warnings.append(f"{name}: {exc}")
        except (requests.RequestException, ET.ParseError, RuntimeError, ValueError) as exc:
            warnings.append(f"{name}: {exc}")

    if docs:
        try:
            collection = chromadb.EphemeralClient().create_collection(
                name=f"prior_art_{uuid.uuid4().hex}",
                metadata={"hnsw:space": "cosine"},
            )
            collection.add(
                ids=[str(index) for index in range(len(docs))],
                documents=[f"{doc['title']}. {doc.get('text', '')}" for doc in docs],
            )
            matches = collection.query(
                query_texts=[state["idea"]],
                n_results=min(8, len(docs)),
                include=["distances"],
            )
            docs = [
                {
                    **docs[int(doc_id)],
                    "score": round(max(0.0, 1.0 - float(distance)), 2),
                }
                for doc_id, distance in zip(
                    matches["ids"][0], matches["distances"][0]
                )
            ]
        except (ChromaError, OSError, RuntimeError, ValueError) as exc:
            warnings.append(
                f"Ranking unavailable; showing source results without ranking: {exc}"
            )
            docs = docs[:8]
    return {"docs": docs, "warnings": warnings}


def sources(state: State) -> str:
    return "\n".join(
        f"[{index}] {doc['type']}: {doc['title']} - {doc.get('text', '')[:400]}"
        for index, doc in enumerate(state.get("docs", []), 1)
    ) or "NO DOCUMENTS FOUND"


def compare_agent(state: State) -> State:
    comparison = llm(
        "Compare each idea feature with the documents. Give a Markdown table: Feature | "
        "Overlap (High/Medium/Low/Not found) | Matching documents [n]. Use only the documents "
        f"given; never invent any.\nFeatures: {state['features']}\n"
        f"Documents:\n{sources(state)}"
    )
    return {"comparison": comparison}


def gap_agent(state: State) -> State:
    gaps = llm(
        "List which features overlap and which may be under-explored. Absence from this "
        "limited search does not prove novelty; say so.\n" + state["comparison"]
    )
    return {"gaps": gaps}


def report_agent(state: State) -> State:
    report = llm(
        "Write a short preliminary prior-art note with Summary, Closest prior work "
        "(cite [n]), Possible novelty gaps, and Next steps. This is a screening aid, "
        "not a legal opinion. If patent search succeeded but found no patents, say so. "
        "Do not recommend filing. Treat a failed source as not searched, not as evidence "
        "that no matching records exist. Clearly disclose any source failures and never "
        "claim that no patents were found if the patent search failed.\n"
        f"Idea: {state['idea']}\nDocuments:\n{sources(state)}\n"
        f"Source warnings: {state.get('warnings', [])}\n"
        f"Comparison:\n{state['comparison']}\nGaps:\n{state['gaps']}"
    )
    return {"report": report}

@st.cache_resource
def build_graph():
    g = StateGraph(State)
    steps = [
        ("idea_input", idea_agent),
        ("search", search_agent),
        ("comparison", compare_agent),
        ("gap_analysis", gap_agent),
        ("report", report_agent),
    ]
    prev = START
    for name, fn in steps:
        g.add_node(name, fn)
        g.add_edge(prev, name)
        prev = name
    g.add_edge(prev, END)
    return g.compile()


@st.cache_data(show_spinner=False)
def build_pdf_report(state: State) -> bytes:
    from io import BytesIO

    from markdown_pdf import MarkdownPdf, Section

    lines = [
        "# Patent Prior-Art Screening Report",
        "",
        "## Invention idea",
        "",
        state.get("idea", ""),
        "",
        "## Search terms",
        "",
        state.get("query", ""),
        "",
        "## Summary report",
        "",
        state.get("report", ""),
        "",
        "## Feature comparison",
        "",
        state.get("comparison", ""),
        "",
        "## Potential gaps",
        "",
        state.get("gaps", ""),
        "",
        "## Sources",
        "",
    ]
    docs = state.get("docs", [])
    for index, doc in enumerate(docs, start=1):
        lines.extend(
            [
                f"### [{index}] {doc.get('type', 'Source')}: {doc.get('title', 'Untitled')}",
                "",
                f"Similarity score: {doc.get('score', 'n/a')}",
                doc.get("text", "No abstract available."),
                f"URL: {doc.get('url', 'Not available')}",
                "",
            ]
        )
    if not docs:
        lines.append("No sources were found.")
    if state.get("warnings"):
        lines.extend(["", "## Search warnings", ""])
        lines.extend(f"- {warning}" for warning in state["warnings"])
    lines.extend(["", "---", "This is a preliminary screening aid, not legal advice."])

    pdf = MarkdownPdf(toc_level=0)
    pdf.add_section(Section("\n".join(lines), toc=False))
    buffer = BytesIO()
    pdf.save(buffer)
    return buffer.getvalue()


def main():
    st.set_page_config(page_title="Prior-Art Screening Assistant", layout="wide")
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --background-color: #171615;
            --secondary-background-color: #22211f;
            --text-color: #f2f0ec;
            --primary-color: #e45167;
            --border-color: #403d39;
        }
        [data-testid="stAppViewContainer"] {
            background: #171615;
            color: #f2f0ec;
        }
        .main .block-container {
            width: 100%;
            max-width: 1020px;
            box-sizing: border-box;
            padding: 2rem 2rem 4rem;
        }
        [data-testid="stTextArea"],
        [data-testid="stTextArea"] > div,
        [data-testid="stTextArea"] textarea {
            width: 100%;
            max-width: 100%;
            min-width: 0;
            box-sizing: border-box;
        }
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3,
        [data-testid="stMain"] h4,
        [data-testid="stMain"] label {
            color: #f2f0ec;
        }
        [data-testid="stMain"] [data-testid="stCaptionContainer"] {
            color: #a7a39d;
        }
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            background: #2b2926;
            border-color: #504b45;
            color: #f2f0ec;
        }
        [data-testid="stTextArea"] textarea::placeholder {
            color: #aaa59e;
            opacity: 1;
        }
        [data-testid="stFormSubmitButton"] button,
        [data-testid="stDownloadButton"] button {
            background: #d94b61;
            border-color: #d94b61;
            color: #ffffff;
        }
        [data-testid="stMetric"] {
            background: transparent;
            border: 0;
            padding: 0.35rem 0;
        }
        [data-testid="stMetricLabel"] {
            color: #c2beb8;
        }
        [data-testid="stMetricValue"] {
            color: #f5f3ef;
        }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            border-bottom: 2px solid #3b3935;
            gap: 1.2rem;
        }
        [data-testid="stTabs"] button[role="tab"] {
            background: transparent;
            border: 0;
            color: #f0eeea;
            padding: 0.7rem 0;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #f05a70;
        }
        [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
            background: #f05a70;
        }
        [data-testid="stExpander"] {
            background: #211f1d;
            border-color: #4a4640;
        }
        @media (max-width: 700px) {
            .main .block-container {
                padding: 1rem 1rem 2rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Patent prior-art and novelty screening")
    st.caption(
        "A preliminary research aid, not a legal opinion. Your idea is sent to online services."
    )
    idea = st.text_area(
        "Describe your invention idea and its main features",
        height=150,
        placeholder="A soil moisture sensor that switches a pump using the weather forecast...",
    )

    if st.button("Screen my idea", type="primary"):
        st.session_state.pop("result", None)
        if len(idea.split()) < 8:
            st.warning("Describe the idea in at least 8 words.")
        elif not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "paste_here":
            st.error("Add GROQ_API_KEY to the .env file, then restart.")
        else:
            state: State = {"idea": idea.strip()}
            try:
                with st.status("Searching and reviewing related work...") as status:
                    for step in build_graph().stream(state, stream_mode="updates"):
                        for name, update in step.items():
                            state.update(update)
                            status.update(label=f"Completed: {name.replace('_', ' ')}")
                    status.update(label="Done", state="complete")
                st.session_state.result = state
            except APIError as exc:
                if exc.status_code == 404:
                    st.error(
                        f"Groq could not access model '{MODEL}'. Set GROQ_MODEL="
                        f"{DEFAULT_MODEL} in your .env file, then restart the app."
                    )
                else:
                    st.error(f"Groq analysis failed: {exc}")
            except (
                ChromaError,
                ET.ParseError,
                RuntimeError,
                ValueError,
                requests.RequestException,
            ) as exc:
                st.error(f"Screening failed: {exc}")

    s = st.session_state.get("result")
    if not s:
        return
    st.divider()
    st.subheader("Screening results")
    docs = s.get("docs", [])
    patents_found = sum(doc.get("type") == "Patent" for doc in docs)
    warnings = s.get("warnings", [])
    patent_warnings = [warning for warning in warnings if warning.startswith("Patents:")]
    metric_columns = st.columns(3)
    metric_columns[0].metric("Sources reviewed", len(docs))
    metric_columns[1].metric(
        "Patents", "Unavailable" if patent_warnings else patents_found
    )
    metric_columns[2].metric("Research papers", len(docs) - patents_found)
    st.caption(f"Search terms: {s.get('query', '')}")

    if any("SERPAPI_KEY" in warning for warning in patent_warnings):
        st.warning(
            "Patent search was not run because SERPAPI_KEY is missing or still a "
            "placeholder. Add SERPAPI_KEY with your real key to a .env file beside "
            "app.py, then restart. The patent count is unavailable, not zero."
        )
    for warning in warnings:
        if warning not in patent_warnings:
            st.warning(warning)
    for warning in patent_warnings:
        if "SERPAPI_KEY" not in warning:
            st.warning(warning)

    report, compare, refs = st.tabs(
        ["Summary report", "Feature comparison", "Sources"]
    )
    with report:
        st.markdown(s["report"])
        st.download_button(
            "Download report as PDF",
            data=build_pdf_report(s),
            file_name="prior_art_report.pdf",
            mime="application/pdf",
            type="primary",
        )
    with compare:
        st.markdown(s["comparison"])
        st.markdown("#### Potential gaps")
        st.markdown(s["gaps"])
    with refs:
        if docs:
            for index, doc in enumerate(docs, 1):
                with st.expander(f"{index}. {doc['type']}: {doc['title']}"):
                    st.caption(f"Similarity: {doc.get('score', 'n/a')}")
                    st.write(doc.get("text") or "No abstract available.")
                    if doc.get("url"):
                        st.link_button("Open source", doc["url"])
        else:
            st.info("No documents were found. Try broader search terms.")
        st.link_button(
            "Search these terms on Google Patents",
            "https://patents.google.com/?q=" + urllib.parse.quote(s["query"]),
        )

main()
