# streamlit_app.py

"""Streamlit front end for the TSOW filler.

    uvicorn rag.api:app --reload          # terminal 1: the API
    streamlit run streamlit_app.py        # terminal 2: this app

The app only talks to the API over HTTP (POST /tsow, GET /tsow/download, GET /tsow/retrieved,
GET /meetings), so nothing in rag/ is imported here. Set TSOW_API_URL to point at another host.
"""
from __future__ import annotations
import json
import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="TSOW filler", layout="wide")

DEFAULT_API = os.getenv("TSOW_API_URL", "http://localhost:8000")
NOT_STATED = "Not stated"


# ------------------------------------------------------------------ API helpers
@st.cache_data(ttl=15, show_spinner=False)
def fetch_meetings(api: str) -> tuple[bool, object]:
    try:
        r = requests.get(f"{api}/meetings", timeout=5)
        r.raise_for_status()
        return True, r.json()
    except Exception as e:                                        # noqa: BLE001 - shown to the user
        return False, str(e)


def fetch_bytes(api: str, path: str) -> bytes | None:
    try:
        r = requests.get(f"{api}{path}", timeout=60)
        return r.content if r.ok else None
    except requests.RequestException:
        return None


def run_tsow(api: str, files: dict, data: dict) -> dict | None:
    """POST /tsow. Shows a readable error and returns None on failure."""
    payload = {k: (f.name, f.getvalue(), "application/octet-stream") for k, f in files.items() if f is not None}
    try:
        r = requests.post(f"{api}/tsow", files=payload or None, data=data, timeout=(10, 3600))
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {api}. Start it with `uvicorn rag.api:app --reload`, "
                 "or fix the API address in the sidebar.")
        return None
    except requests.Timeout:
        st.error("The API did not answer within an hour. Check the API terminal for progress.")
        return None
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"The API returned {r.status_code}: {detail}")
        return None
    return r.json()


def result_rows(result: dict) -> list[dict]:
    """{label: answer | {child: answer}} -> flat table rows (None -> 'Not stated')."""
    rows = []
    for label, val in result.items():
        if isinstance(val, dict):
            rows += [{"Section": label, "Field": c, "Value": v if v else NOT_STATED} for c, v in val.items()]
        else:
            rows.append({"Section": "", "Field": label, "Value": val if val else NOT_STATED})
    return rows


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("API")
    api_url = st.text_input("API address", DEFAULT_API).rstrip("/")
    if st.button("Refresh"):
        fetch_meetings.clear()
    ok, meetings = fetch_meetings(api_url)
    if not ok:
        st.error("API not reachable. Start it with `uvicorn rag.api:app --reload`.")
        st.caption(str(meetings))
    else:
        st.success("API connected")
        st.subheader("Stored meetings")
        if meetings:
            st.dataframe(
                pd.DataFrame([{"meeting_id": m, "transcript chunks": v["transcript_chunks"],
                               "questionnaire rows": v["questionnaire_rows"]} for m, v in meetings.items()]),
                hide_index=True, width="stretch")
            st.caption("Type a stored meeting_id and leave its upload empty to reuse what is stored.")
        else:
            st.caption("Nothing stored yet. Your first run stores the documents.")

# ------------------------------------------------------------------ inputs
st.title("TSOW filler")
st.write("Fill a Technical Statement of Work from a meeting transcript and its questionnaire. "
         "The whole questionnaire goes to the model with every field; the transcript is searched per field.")

with st.form("tsow_form"):
    c1, c2, c3 = st.columns(3)
    transcript = c1.file_uploader("Transcript (PDF)", type=["pdf"])
    questionnaire = c2.file_uploader("Questionnaire (PDF)", type=["pdf"])
    template = c3.file_uploader("TSOW template (optional)", type=["pdf", "md", "txt"],
                                help="Leave empty to use the template stored earlier, or all known fields if none.")
    meeting_id = st.text_input("Meeting ID (optional)",
                               help="Links a transcript to its questionnaire. Reuse one to skip re-uploading.")
    user_prompt = st.text_area("Your instructions (optional)", height=90,
                               help="Facts or rules from you. They override both documents when they conflict.")
    o1, o2, o3 = st.columns(3)
    fill_pdf = o1.checkbox("Fill the PDF template", value=True)
    flatten = o2.checkbox("Flat output (no nested sections)", value=False)
    include_sources = o3.checkbox("Show cited sources per field", value=False)
    submitted = st.form_submit_button("Fill TSOW", type="primary")

if submitted:
    with st.spinner("Filling fields. This can take several minutes; progress is printed in the API terminal."):
        resp = run_tsow(
            api_url,
            {"transcript": transcript, "questionnaire": questionnaire, "tsow_template": template},
            {"user_prompt": user_prompt, "meeting_id": meeting_id.strip(),
             "fill_pdf": str(fill_pdf).lower(), "flatten": str(flatten).lower(),
             "include_sources": str(include_sources).lower()})
    if resp:
        fetch_meetings.clear()
        pdf = resp.get("filled_pdf") or {}
        evidence = resp.get("retrieved_transcript") or {}
        st.session_state["run"] = {
            "resp": resp,
            "pdf": fetch_bytes(api_url, pdf["download"]) if pdf.get("download") else None,
            "evidence": fetch_bytes(api_url, evidence["download"]) if evidence.get("download") else None,
        }

# ------------------------------------------------------------------ results
run = st.session_state.get("run")
if run:
    resp, mid = run["resp"], run["resp"]["meeting_id"]
    rows = result_rows(resp["result"])
    filled = sum(1 for r in rows if r["Value"] != NOT_STATED)

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Meeting", mid)
    m2.metric("Fields filled", f"{filled} / {len(rows)}")
    m3.metric("Time", f"{resp.get('elapsed_seconds', 0):.0f} s")
    m4.metric("Template", resp["template"]["source"])

    tab_result, tab_evidence, tab_pdf, tab_details = st.tabs(
        ["Result", "Retrieved transcript", "Filled PDF", "Details"])

    with tab_result:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.download_button("Download JSON", json.dumps(resp["result"], indent=2, ensure_ascii=False),
                           file_name=f"tsow_{mid}.json", mime="application/json")

    with tab_evidence:
        if run["evidence"]:
            text = run["evidence"].decode("utf-8", errors="replace")
            st.caption("The transcript turns sent to the model for each field. "
                       "The full questionnaire is sent with every call and is not repeated here.")
            st.download_button("Download .txt", text, file_name=f"tsow_retrieved_{mid}.txt", mime="text/plain")
            st.text_area("Preview", text, height=520, disabled=True, label_visibility="collapsed")
        else:
            st.info("No retrieved-evidence file was returned for this run.")

    with tab_pdf:
        pdf_info = resp.get("filled_pdf")
        if run["pdf"]:
            st.download_button("Download filled PDF", run["pdf"], file_name=f"TSOW_{mid}.pdf",
                               mime="application/pdf")
        elif pdf_info and pdf_info.get("error"):
            st.warning(f"The PDF could not be filled: {pdf_info['error']}")
        else:
            st.info("PDF filling was off for this run.")

    with tab_details:
        if resp.get("ingested"):
            st.subheader("Ingested")
            st.json(resp["ingested"], expanded=False)
        if resp.get("template", {}).get("unmatched_labels"):
            st.subheader("Template labels that matched no known field")
            st.write(", ".join(resp["template"]["unmatched_labels"]))
        if resp.get("sources"):
            st.subheader("Cited sources")
            st.json(resp["sources"], expanded=False)
        st.subheader("Timings per field")
        st.json(resp.get("timings", {}), expanded=False)
