"""Grade the fixed MarkCheck answer sheet and review uncertain answers."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import matplotlib.pyplot as plt
import mlflow.sklearn
import numpy as np
import seaborn as sns
import streamlit as st
from mlflow import MlflowClient
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from jee_review import show_jee_practice
from sheet_upload import UPLOAD_TYPES, render_pdf

WIDTH, HEIGHT = 800, 780
ROWS = tuple(range(175, 426, 60))
COLUMNS = (210, 340, 470, 600)
BOXES = ((185, 555, 265, 635), (360, 555, 440, 635), (535, 555, 615, 635))
BUBBLE_RADIUS = 17
LETTERS, DIGITS = "ABCD", "0123456789"
DEMO_KEY = ("B", "A", "D", "C", "B", "2", "7", "4")
SPLIT_SEED, TEST_FRACTION = 21, .25
MODEL_C, MODEL_ITERATIONS = .1, 1000
DIGIT_REVIEW_THRESHOLD = .65
PENDING, BLANK, USE_SUGGESTION = "pending", "", "use_suggestion"
TRACKING_DIR = Path(__file__).resolve().with_name(".markcheck")
TRAINING_PARAMS = {
    "classifier": "LogisticRegression", "C": MODEL_C, "max_iter": MODEL_ITERATIONS,
    "split_seed": SPLIT_SEED, "test_fraction": TEST_FRACTION, "stratified": True,
    "features": "centered 8x8 ink", "dataset": "sklearn.load_digits",
}


@dataclass(frozen=True)
class Reading:
    suggestion: str
    reason: str
    crop: tuple[int, int, int, int]
    evidence: str = ""


@st.cache_data(show_spinner=False)
def sheet(filled=False):
    page = np.full((HEIGHT, WIDTH), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "MarkCheck", (65, 65), font, 1.4, 0, 3)
    cv2.putText(page, "Fill one bubble per row", (65, 110), font, .75, 0, 2)
    for letter, x in zip(LETTERS, COLUMNS):
        cv2.putText(page, letter, (x - 8, 140), font, .7, 0, 2)
    for i, y in enumerate(ROWS):
        cv2.putText(page, str(i + 1), (90, y + 8), font, .8, 0, 2)
        for letter, x in zip(LETTERS, COLUMNS):
            selected = letter == DEMO_KEY[i] or (i == 1 and letter == "C")
            cv2.circle(page, (x, y), BUBBLE_RADIUS, 0, -1 if filled and selected else 2)
    cv2.putText(page, "Write one digit in each box", (65, 520), font, .75, 0, 2)
    if filled:
        digits = load_digits()
    for i, (x1, y1, x2, y2) in enumerate(BOXES):
        cv2.rectangle(page, (x1, y1), (x2, y2), 0, 2)
        cv2.putText(page, str(i + 6), (x1 + 28, y2 + 35), font, .7, 0, 2)
        if filled:
            sample = digits.images[digits.target == int(DEMO_KEY[i + len(ROWS)])][-1]
            ink = cv2.resize(sample, (56, 56), interpolation=cv2.INTER_CUBIC)
            page[y1+12:y2-12, x1+12:x2-12] = (255 - np.clip(ink, 0, 16) * 14).astype(np.uint8)
    return page


def normalize_sheet(data, *, from_pdf=False):
    """Align a straight image using printed labels shared with the blank template."""
    page = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if page is None:
        raise ValueError("This image could not be read. Upload a valid PNG or JPEG.")
    if from_pdf:
        # Printed PDFs may place the square sheet on a taller page. Use the
        # printed artwork bounds to remove page margins, then verify the labels.
        x, y, w, h = cv2.boundingRect((page < 145).astype(np.uint8))
        tx, ty, tw, th = cv2.boundingRect((sheet() < 145).astype(np.uint8))
        if w and h and abs((w / h) / (tw / th) - 1) <= .12:
            sx, sy = tw / w, th / h
            transform = np.array([[sx, 0, tx - sx*x], [0, sy, ty - sy*y]])
            page = cv2.warpAffine(page, transform, (WIDTH, HEIGHT), borderValue=255)
    height, width = page.shape
    framing_error = (
        "The image does not line up with the MarkCheck template. Use a straight, "
        "tightly cropped photo or scan of the whole sheet, with all edges visible."
    )
    if min(height, width) < 350 or abs(width / height - WIDTH / HEIGHT) > .12:
        raise ValueError(framing_error)

    page = cv2.resize(page, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    template = sheet()
    # These labels survive filling in all eight answers and exist on the original sheet.
    anchors = [(55, 26, 310, 74), (COLUMNS[-1]-18, 119, COLUMNS[-1]+18, 145)]
    anchors += [(x1+19, y2+15, x1+50, y2+42) for x1, _, _, y2 in BOXES[::2]]
    expected, found = [], []
    pad = 34
    for x1, y1, x2, y2 in anchors:
        search_x, search_y = max(0, x1-pad), max(0, y1-pad)
        search = page[search_y:y2+pad, search_x:x2+pad]
        scores = cv2.matchTemplate(search, template[y1:y2, x1:x2], cv2.TM_CCOEFF_NORMED)
        _, similarity, _, (x, y) = cv2.minMaxLoc(scores)
        if similarity < .60:
            raise ValueError(framing_error)
        expected.append(((x1+x2)/2, (y1+y2)/2))
        found.append((search_x+x+(x2-x1)/2, search_y+y+(y2-y1)/2))

    # Fit independent scale and translation on each axis. A tilted or warped
    # image leaves inconsistent label positions and is rejected.
    expected, found = np.asarray(expected), np.asarray(found)
    transform = np.zeros((2, 3))
    for axis in range(2):
        coordinates = np.column_stack((found[:, axis], np.ones(len(found))))
        scale, offset = np.linalg.lstsq(coordinates, expected[:, axis], rcond=None)[0]
        residual = np.max(np.abs(coordinates @ [scale, offset] - expected[:, axis]))
        if not .90 <= scale <= 1.10 or residual > 3:
            raise ValueError(framing_error)
        transform[axis, axis], transform[axis, 2] = scale, offset
    return cv2.warpAffine(page, transform, (WIDTH, HEIGHT), borderValue=255)


def digit_features(ink):
    """Crop to the ink and center an aspect-preserving glyph on an 8×8 grid."""
    positions = cv2.findNonZero((ink > .20).astype(np.uint8))
    x, y, width, height = cv2.boundingRect(positions)
    scale = 8 / max(width, height)
    new_width, new_height = max(1, round(width*scale)), max(1, round(height*scale))
    glyph = cv2.resize(ink[y:y+height, x:x+width], (new_width, new_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((8, 8), np.float32)
    row, col = (8-new_height)//2, (8-new_width)//2
    canvas[row:row+new_height, col:col+new_width] = glyph * 16
    return canvas.ravel()


@st.cache_resource(show_spinner="Training the digit classifier…")
def train():
    digits = load_digits()
    features = np.array([digit_features(image.astype(np.float32) / 16) for image in digits.images])
    x_train, x_test, y_train, y_test = train_test_split(
        features, digits.target, test_size=TEST_FRACTION, random_state=SPLIT_SEED,
        stratify=digits.target,
    )
    model = LogisticRegression(max_iter=MODEL_ITERATIONS, C=MODEL_C).fit(x_train, y_train)
    predictions = model.predict(x_test)
    return model, float(np.mean(predictions == y_test)), confusion_matrix(y_test, predictions, labels=range(10))


def model_fingerprint(model, accuracy):
    fingerprint = sha256(repr((TRAINING_PARAMS, accuracy, version("scikit-learn"))).encode())
    for values in (model.classes_, model.coef_, model.intercept_):
        fingerprint.update(values.tobytes())
    return fingerprint.hexdigest()


@st.cache_data(show_spinner=False)
def record_run(model_id, _model, accuracy, directory):
    directory.mkdir(parents=True, exist_ok=True)
    database = (directory / "tracking.db").as_posix()
    client = MlflowClient(tracking_uri=f"sqlite:///{database}")
    experiment = client.get_experiment_by_name("MarkCheck")
    experiment_id = (
        experiment.experiment_id if experiment
        else client.create_experiment("MarkCheck", artifact_location=(directory / "artifacts").as_uri())
    )
    previous_runs = client.search_runs(
        [experiment_id], f"tags.model_fingerprint = '{model_id}' and attributes.status = 'FINISHED'",
        max_results=1,
    )
    if previous_runs:
        return previous_runs[0].info.run_id

    run = client.create_run(experiment_id, run_name="digit-classifier", tags={"model_fingerprint": model_id})
    run_id = run.info.run_id
    try:
        for name, value in TRAINING_PARAMS.items():
            client.log_param(run_id, name, value)
        client.log_metric(run_id, "held_out_digit_accuracy", accuracy)
        with TemporaryDirectory() as temporary:
            model_folder = Path(temporary) / "digit_model"
            mlflow.sklearn.save_model(
                _model, str(model_folder), serialization_format="skops",
                pip_requirements=[f"scikit-learn=={version('scikit-learn')}", f"skops=={version('skops')}"],
            )
            client.log_artifacts(run_id, str(model_folder), "digit_model")
        client.set_terminated(run_id)
    except Exception:
        client.set_terminated(run_id, "FAILED")
        raise
    return run_id


def scan(page, model):
    results = []
    yy, xx = np.ogrid[-25:26, -25:26]
    distance = xx**2 + yy**2
    center = distance <= 10**2
    surround = (distance >= 20**2) & (distance <= 25**2)
    for y in ROWS:
        fills = []
        for x in COLUMNS:
            bubble = page[y-25:y+26, x-25:x+26]
            paper = np.percentile(bubble[surround], 80)
            darkness = 1 - bubble[center] / max(paper, 1)
            # Count faint ink proportionally, ignoring small paper-tone differences.
            fills.append(np.mean(np.clip((darkness - .08) / .92, 0, 1)))
        strong = [letter for letter, fill in zip(LETTERS, fills) if fill >= .35]
        light = [letter for letter, fill in zip(LETTERS, fills) if .14 <= fill < .35]
        suggestion = strong[0] if len(strong) == 1 else BLANK
        reason = ""
        if len(strong) > 1:
            reason = f"Multiple marks ({', '.join(strong)})"
        elif light:
            reason = f"Borderline fill ({', '.join(light)})"
        elif not strong:
            reason = "Blank bubble row"
        crop = (COLUMNS[0]-26, y-26, COLUMNS[-1]+27, y+27)
        evidence = "Weighted fill  ·  " + "  ·  ".join(
            f"{letter} {fill:.0%}" for letter, fill in zip(LETTERS, fills)
        )
        results.append(Reading(suggestion, reason, crop, evidence))

    for box in BOXES:
        x1, y1, x2, y2 = box
        crop = page[y1+5:y2-5, x1+5:x2-5].astype(np.float32)
        paper = np.percentile(crop, 80)
        ink = np.clip((paper - crop - 10) / max(paper - 30, 1), 0, 1)
        if np.count_nonzero(ink > .20) < 18:
            results.append(Reading(BLANK, "Blank digit box", box))
            continue
        scores = model.predict_proba(digit_features(ink).reshape(1, -1))[0]
        best = int(scores.argmax())
        confidence = scores[best]
        reason = "Low digit confidence" if confidence < DIGIT_REVIEW_THRESHOLD else ""
        results.append(Reading(str(model.classes_[best]), reason, box, f"Model confidence {confidence:.0%}"))
    return results


def parse_key(text):
    answers = text.upper().split()
    if len(answers) == len(ROWS) + len(BOXES) and all(
        len(answer) == 1 and answer in (LETTERS if i < len(ROWS) else DIGITS)
        for i, answer in enumerate(answers)
    ):
        return answers
    return None


def image_bytes(page):
    return cv2.imencode(".png", page)[1].tobytes()


def show_sheet(page, readings):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(page, cmap="gray", vmin=0, vmax=255)
    for i, reading in enumerate(readings, 1):
        x1, y1, x2, y2 = reading.crop
        color = "#a53e09" if reading.reason else "#17577d"
        ax.add_patch(plt.Rectangle(
            (x1, y1), x2-x1, y2-y1, fill=False, color=color, lw=1.75,
            linestyle="--" if reading.reason else "-",
        ))
        ax.text(x2+8, (y1+y2)/2, f"Q{i}", va="center", color=color, weight="bold")
    ax.axis("off")
    fig.tight_layout(pad=.1)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Dashed boxes show answers the scan flagged for teacher review.")


def reset_review(source):
    if st.session_state.get("sheet_source") != source:
        for i in range(1, len(ROWS) + len(BOXES) + 1):
            st.session_state.pop(f"review_{i}", None)
        st.session_state.sheet_source = source


def show_review(page, readings):
    answers = {}
    review_order = sorted(enumerate(readings, 1), key=lambda item: not item[1].reason)
    for number, reading in review_order:
        suggestion = f"Suggested {reading.suggestion}" if reading.suggestion else "No suggestion"
        detail = f"{reading.reason} · {suggestion}" if reading.reason else suggestion
        widget_key = f"review_{number}"
        initial = PENDING if reading.reason else USE_SUGGESTION
        decision = st.session_state.get(widget_key, initial)
        if decision not in (PENDING, USE_SUGGESTION):
            detail += f" · Teacher confirmed {decision or 'blank'}"
        with st.expander(f"Q{number} · {detail}", expanded=decision == PENDING):
            x1, y1, x2, y2 = reading.crop
            st.image(page[y1:y2, x1:x2], caption=f"Crop used for Q{number}")
            if reading.evidence:
                st.caption(reading.evidence)
            choices = LETTERS if number <= len(ROWS) else DIGITS
            labels = {PENDING: "Select an answer to resolve", BLANK: "Confirm blank"}
            labels[USE_SUGGESTION] = f"Use scan suggestion ({reading.suggestion})"
            choice = st.selectbox(
                f"Teacher decision for Q{number}", [initial, *choices, BLANK], key=widget_key,
                format_func=lambda value, labels=labels: labels.get(value, value),
            )
            if choice == USE_SUGGESTION:
                answers[number] = (reading.suggestion, "Scan suggestion")
            elif choice == PENDING:
                answers[number] = (PENDING, "Pending review")
            else:
                answers[number] = (choice, "Teacher confirmed")

    return answers


def show_original_score(answers, key):
    pending = [f"Q{number}" for number, (answer, _) in sorted(answers.items()) if answer == PENDING]
    if pending:
        st.info(f"Score pending · Review {', '.join(pending)} below.")
        return None
    if key is None:
        return None
    breakdown = []
    for number, expected in enumerate(key, 1):
        answer, source = answers[number]
        breakdown.append({
            "Question": f"Q{number}", "Graded answer": answer or "Blank", "Key": expected,
            "Source": source, "Points": int(answer == expected),
        })
    total = sum(row["Points"] for row in breakdown)
    st.metric("Final score", f"{total} / {len(key)}")
    return breakdown


def show_model(model, accuracy, confusion):
    st.metric("Held-out accuracy on built-in digit images", f"{accuracy:.1%}")
    st.caption("This evaluation uses scikit-learn’s built-in digit images. Paper and phone scans require separate testing.")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(confusion, cmap="Blues", annot=True, fmt="d", ax=ax, xticklabels=list(DIGITS), yticklabels=list(DIGITS))
    ax.set(xlabel="Predicted digit", ylabel="Actual digit")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    if st.button("Log model and training results to MLflow"):
        with st.spinner("Saving the local training run…"):
            try:
                st.session_state.mlflow_run = record_run(model_fingerprint(model, accuracy), model, accuracy, TRACKING_DIR)
                st.session_state.pop("mlflow_error", None)
            except Exception as error:
                st.session_state.mlflow_error = f"MLflow could not save the local run. {error}"
    if st.session_state.get("mlflow_error"):
        st.error(st.session_state.mlflow_error)
    if st.session_state.get("mlflow_run"):
        st.success(f"MLflow run ID: {st.session_state.mlflow_run}")


def main():
    st.set_page_config(page_title="MarkCheck", layout="wide")
    st.html(Path(__file__).with_name("interface.css"))
    st.html(
        '<header class="mc-hero"><h1>MarkCheck</h1>'
        '<p>Scan answer sheets, review flagged marks, and calculate scores.</p></header>'
    )
    mode = st.segmented_control(
        "Sheet layout", ["MarkCheck 8-question", "JEE Practice OMR"],
        default="MarkCheck 8-question", required=True, key="sheet_layout",
    )
    if mode == "JEE Practice OMR":
        show_jee_practice()
        return
    scan_tab, model_tab = st.tabs(["Scan and grade", "Model results"])
    model, accuracy, confusion = train()
    with scan_tab, st.container(key="markcheck_workspace"):
        upload = st.file_uploader(
            "Upload a MarkCheck sheet (PNG, JPG, or one-page PDF)", type=UPLOAD_TYPES, key="upload",
        )
        with st.container(horizontal=True):
            st.download_button("Download blank sheet", image_bytes(sheet()), "markcheck-blank.png", "image/png")
            st.download_button("Download filled demo sheet", image_bytes(sheet(True)), "markcheck-demo.png", "image/png")
        if upload is None:
            reset_review("demo")
            page = sheet(True)
            st.caption("Showing the built-in demo sheet.")
        else:
            data = upload.getvalue()
            reset_review(sha256(data).hexdigest())
            try:
                from_pdf = upload.name.lower().endswith(".pdf")
                page = normalize_sheet(render_pdf(data) if from_pdf else data, from_pdf=from_pdf)
            except ValueError as error:
                st.error(str(error))
                page = None

        sheet_column, review_column = st.columns(2)
        readings = scan(page, model) if page is not None else []
        with sheet_column:
            if readings:
                with st.container(border=True, key="markcheck_sheet_panel"):
                    st.subheader("Scanned sheet")
                    show_sheet(page, readings)
        with review_column, st.container(border=True, key="markcheck_review_panel"):
            st.subheader("Review & score")
            score_area = st.container()
            key = parse_key(st.text_input(
                "Answer key", " ".join(DEMO_KEY),
                help="Enter five A–D answers followed by three digits, separated by spaces.",
            ))
            if key is None:
                st.error("Enter five A–D letters followed by three single digits, separated by spaces.")
            if readings:
                answers = show_review(page, readings)
                with score_area:
                    breakdown = show_original_score(answers, key)
                if breakdown:
                    with st.expander("Score breakdown"):
                        st.table(breakdown)
    with model_tab:
        show_model(model, accuracy, confusion)


if __name__ == "__main__":
    main()
