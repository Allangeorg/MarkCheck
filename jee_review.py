"""Streamlit review and scoring for the JEE Practice OMR layout."""
import csv
from hashlib import sha256
from io import StringIO
import re

import cv2
import streamlit as st

from jee_omr import LETTERS, QUESTIONS, ROLL_NUMBER_GRID, SECTIONS, align_sheet, read_bubbles
from jee_response_page import read_response_page
from jee_grid_photo import read_printed_photo
from sheet_upload import UPLOAD_TYPES, render_pdf

BLANK = ""
PENDING = "pending"
USE_SCAN = "use_scan"


@st.cache_data(show_spinner=False, max_entries=4)
def scan_upload(data):
    try:
        page = align_sheet(data)
    except ValueError as timing_error:
        for other_layout in (read_response_page, read_printed_photo):
            try:
                return other_layout(data)
            except ValueError:
                continue
        raise ValueError(
            "No supported OMR bubble grid could be aligned. Upload the full bubble answer sheet "
            "with all rows and columns visible, or the 10-question practice packet PDF."
        ) from timing_error
    return page, read_bubbles(page)


def save_decision(number, widget_key):
    choice = st.session_state[widget_key]
    decisions = st.session_state.jee_decisions
    if choice in (PENDING, USE_SCAN):
        decisions.pop(number, None)
    else:
        decisions[number] = choice


def export_rows(readings, decisions):
    for number, reading in readings.items():
        if number in decisions:
            answer = decisions[number] or "Blank"
            status = "Teacher reviewed"
        elif reading.reason:
            answer = ""
            status = "Needs review"
        else:
            answer = reading.suggestion
            status = "Scan reading"
        yield {
            "Question": number,
            "Scan suggestion": reading.suggestion,
            "Flag": reading.reason,
            "Graded answer": answer,
            "Review status": status,
            **{f"Fill {letter}": round(fill, 4) for letter, fill in zip(LETTERS, reading.fills)},
        }


def csv_text(rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def show_crops(page):
    with st.expander("Numeric grids and roll number · manual review"):
        st.write(
            "The numeric grids show question headings, but the image does not label digit rows, "
            "column positions, or how to represent signs, decimal points and unused places. "
            "A labelled grid or the practice sheet’s filling instructions are needed to decode them."
        )
        for part, (_, _, (x1, y1, x2, y2)) in enumerate(SECTIONS, 1):
            st.image(cv2.cvtColor(page[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), caption=f"Part {part} numeric grids")
        x1, y1, x2, y2 = ROLL_NUMBER_GRID
        st.image(cv2.cvtColor(page[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), caption="Roll number grid")


def next_question(pending):
    current = st.session_state.jee_question
    st.session_state.jee_question = next((q for q in pending if q > current), pending[0])


def confirm_blanks(blank_rows):
    st.session_state.jee_decisions.update(dict.fromkeys(blank_rows, BLANK))
    number = st.session_state.jee_question
    if number in blank_rows:
        st.session_state[f"jee_decision_{number}"] = BLANK


def review_question(page, readings, decisions):
    questions = tuple(readings)
    pending = [q for q in questions if readings[q].reason and q not in decisions]
    blank_rows = [q for q in pending if readings[q].reason == "Blank bubble row"]
    flagged_rows = [q for q in pending if q not in blank_rows]
    target = (flagged_rows or pending or questions)[0]
    st.session_state.setdefault("jee_question", target)
    st.subheader("Review answers")
    if pending:
        st.caption(f"{len(pending)} of {len(questions)} answers need review.")
        with st.container(horizontal=True):
            if blank_rows:
                noun = "row" if len(blank_rows) == 1 else "rows"
                st.button(
                    f"Confirm {len(blank_rows)} blank {noun}", type="primary", key="jee_bulk_blank",
                    on_click=confirm_blanks, args=(blank_rows,),
                )
            st.button(
                "Next flagged question", key="jee_next", on_click=next_question, args=(pending,),
            )
    else:
        st.caption("All answers ready to score.")
    number = st.selectbox(
        "Question to review", questions, format_func=lambda q: f"Q{q}", key="jee_question",
    )
    reading = readings[number]
    x1, y1, x2, y2 = reading.crop
    crop = cv2.cvtColor(page[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    st.image(crop, caption=f"Scanned crop · Q{number}", width=min(crop.shape[1] * 2, 500))
    st.write(f"**Scan suggestion** · {reading.suggestion or 'None'}")
    if reading.reason:
        st.caption(reading.reason)
    st.caption("Weighted fill  ·  " + "  ·  ".join(
        f"{letter} {fill:.0%}" for letter, fill in zip(LETTERS, reading.fills)
    ))
    initial = PENDING if reading.reason else USE_SCAN
    choices = [initial, *LETTERS, BLANK]
    labels = {PENDING: "Needs review", USE_SCAN: "Use scan suggestion", BLANK: "Confirm blank"}
    widget_key = f"jee_decision_{number}"
    st.session_state.setdefault(widget_key, decisions.get(number, initial))
    st.selectbox(
        f"Teacher decision for Q{number}", choices, key=widget_key,
        format_func=lambda value: labels.get(value, value),
        on_change=save_decision, args=(number, widget_key),
    )


def parse_answer_key(text, questions):
    text = text.strip().upper()
    if not re.search(r"[0-9]", text):
        answers = re.split(r"[\s,;]+", text)
        if len(answers) != len(questions) or any(answer not in tuple(LETTERS) for answer in answers):
            raise ValueError(f"Enter {len(questions)} A–D answers, as letters or a numbered list like 1. B.")
        return answers

    entries = re.finditer(r"(?:Q\s*)?([0-9]+)\s*[.):–-]\s*([A-D])(?=[\s,;]|$)", text)
    answers = {}
    end = 0
    for entry in entries:
        if text[end:entry.start()].strip(" \t\r\n,;"):
            raise ValueError("Use numbered entries like 1. B or Q1: B.")
        number = int(entry[1])
        if number in answers:
            raise ValueError(f"Q{number} appears more than once in the answer key.")
        answers[number] = entry[2]
        end = entry.end()
    if not answers or text[end:].strip(" \t\r\n,;"):
        raise ValueError("Use numbered entries like 1. B or Q1: B.")
    unexpected = sorted(answers.keys() - set(questions))
    missing = sorted(set(questions) - answers.keys())
    if unexpected or missing:
        details = []
        if missing:
            details.append("Missing " + ", ".join(f"Q{q}" for q in missing))
        if unexpected:
            details.append("Unexpected " + ", ".join(f"Q{q}" for q in unexpected))
        raise ValueError(". ".join(details) + ". Use the question numbers shown in the readings.")
    return [answers[number] for number in questions]


def show_score(rows):
    st.subheader("Score")
    score_area = st.container()
    count = len(rows)
    entered = st.text_area(
        "Answer key", key=f"jee_key_{count}",
        help=f"Enter {count} A–D answers in question order, or paste a numbered list like 1. B.",
        placeholder="1. B\n2. C\n3. A",
        height=124,
    )
    with st.expander("Marking scheme"):
        cols = st.columns(3)
        right = cols[0].number_input("Correct", value=4.0, step=.25, key="jee_correct")
        wrong = cols[1].number_input("Incorrect", value=0.0 if count in (10, 15) else -1.0, step=.25, key=f"jee_incorrect_{count}")
        unattempted = cols[2].number_input("Blank", value=0.0, step=.25, key="jee_blank")
    with score_area:
        if not entered.strip():
            st.caption("Enter an answer key to calculate the score.")
            return
        try:
            answers = parse_answer_key(entered, [row["Question"] for row in rows])
        except ValueError as error:
            st.error(str(error))
            return
        pending = [f"Q{row['Question']}" for row in rows if row["Review status"] == "Needs review"]
        if pending:
            listed = ", ".join(pending[:4])
            if len(pending) > 4:
                listed += f" and {len(pending)-4} more"
            st.info(f"Score pending · Review {listed}.")
            return
        blank_count = sum(row["Graded answer"] == "Blank" for row in rows)
        correct_count = sum(row["Graded answer"] == expected for row, expected in zip(rows, answers))
        wrong_count = count - correct_count - blank_count
        total = correct_count * right + wrong_count * wrong + blank_count * unattempted
        st.metric("JEE practice score", f"{total:g} points")
        st.caption(f"{correct_count} correct · {wrong_count} incorrect · {blank_count} blank")


def show_jee_practice():
    with st.container(key="jee_workspace"):
        uploaded = st.file_uploader(
            "Upload a JEE sheet or practice packet (PNG, JPG, or PDF)",
            type=UPLOAD_TYPES, key="jee_upload",
        )
    data = uploaded.getvalue() if uploaded is not None else None
    source = sha256(data).hexdigest() if data is not None else None
    if st.session_state.get("jee_source") != source:
        st.session_state.jee_source = source
        st.session_state.jee_decisions = {}
        st.session_state.pop("jee_question", None)
        for number in QUESTIONS:
            st.session_state.pop(f"jee_decision_{number}", None)
    if data is None:
        st.caption("Supports the 60-question timing-track layout, the 10-question practice packet, and the 15-question printed bubble grid.")
        return
    try:
        from_pdf = uploaded.name.lower().endswith(".pdf")
        page, readings = scan_upload(render_pdf(data, practice_packet=True) if from_pdf else data)
    except ValueError as error:
        st.error(str(error))
        return

    st.caption(f"{len(readings)}-question OMR sheet")
    decisions = st.session_state.setdefault("jee_decisions", {})
    rows = list(export_rows(readings, decisions))
    review_column, score_column = st.columns([1.12, 1], gap="medium")
    with review_column, st.container(border=True, key="jee_review_panel"):
        review_question(page, readings, decisions)
    with score_column, st.container(border=True, key="jee_score_panel"):
        show_score(rows)
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader("Readings")
        st.download_button("Download readings CSV", csv_text(rows), "jee-practice-readings.csv", "text/csv")
    st.dataframe(
        rows, hide_index=True,
        column_order=("Question", "Scan suggestion", "Flag", "Graded answer", "Review status"),
    )
    if len(readings) == len(QUESTIONS):
        show_crops(page)
