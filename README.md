# MarkCheck

MarkCheck supports its original eight-question sheet and one JEE-style practice OMR layout. Teachers can inspect the exact answer crops and resolve flagged answers before scoring.

## Run on Windows

In PowerShell, open the cloned MarkCheck project folder. Install the seven direct dependencies, then launch Streamlit.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app starts in **MarkCheck 8-question** mode with the filled demo. Both sheets are downloadable as PNGs. For a paper test, print the blank sheet and upload a straight PNG, JPG, or single-page PDF with the full template visible. Use the fixed layout and write a single digit in each box. The demo handles one sheet at a time. PDF uploads use the built-in Windows PDF renderer.

The model trains locally from the bundled scikit-learn dataset. On the **Model results** tab, click **Log model and training results to MLflow** to store the run in `.markcheck/tracking.db` and the model under `.markcheck/artifacts`. The tab displays the run ID.

## Two-page JEE practice packet

In **JEE Practice OMR**, upload the complete two-page 10-question practice packet or its full response page. MarkCheck reads page 2 of the packet and verifies the response table and bubble layout. This sheet uses a 10-answer key and defaults to +4 for correct, 0 for incorrect, and 0 for blank.

## 15-question printed OMR sheet

In **JEE Practice OMR**, upload a photo of the 15-row bubble answer sheet. Keep the full table visible, including its border and the A–D header. The scanner handles sideways photos and corrects the table perspective before reading the marks. Enter a 15-answer key as letters or as a numbered list such as `1. B`. The defaults are +4 for correct, 0 for incorrect, and 0 for blank. The question paper and the lined written-answer sheet use different formats.

## JEE Practice OMR demo

1. Choose **JEE Practice OMR** before uploading the supplied practice sheet. Use an upright color PNG, JPG, or single-page PDF with the complete left and right timing tracks and all three parts visible. The scanner uses those tracks and the printed part dividers to align the image and verify the layout.
2. Open **Question to review**. Try Q4 for a faint C and Q75 for an A/C double mark. Compare the exact crop with the scan suggestion and select A–D or **Confirm blank**. **Confirm blank rows** lets you approve rows the scanner classified as blank in one action. The readings table and CSV cover Q1–20, Q31–50, and Q61–80.
3. For scoring, paste 60 A–D answers separated by spaces or newlines, in the same order as the readings. The practice defaults are +4 correct, −1 incorrect, and 0 blank. Edit them under **Marking scheme**. The **Score** panel sits next to **Review answers** and shows the marks after every flag is reviewed.
4. Open **Numeric grids and roll number · manual review** to inspect the other answer grids. Use a labelled copy or the original filling instructions to establish digit rows, column positions, and how to enter unused places or any special symbols. These crops are excluded from automatic scoring and CSV export.

JEE bubble readings use weighted ink fill in OpenCV and NumPy. This mode is calibrated to the supplied pink practice layout, and color helps distinguish printed rings from dark marks. For the original sheet, Scikit-learn still reads the three handwritten digits and the **Model results** tab still provides the confusion matrix and MLflow logging.

## One-minute Tech Auction demo

| Time | Presenter | What to show |
| --- | --- | --- |
| 0:00–0:12 | Rupali | Explain why ambiguous marks need teacher review. Show the downloadable blank sheet and its eight answer regions. |
| 0:12–0:30 | Harshini | Open Q2 in the built-in demo. Point out the A and C marks in the crop, select A, and show the 8 / 8 score and per-question breakdown. |
| 0:30–0:45 | Allan | Explain how the scanner measures ink in bubble centers and converts each handwritten digit to an 8×8 grid. Show the confusion matrix and describe the held-out test. |
| 0:45–1:00 | Sagar | Click the MLflow button, show the run ID, and connect the seven purchases to the steps below. |

## Where the seven purchases are used

| Technology | Role in MarkCheck |
| --- | --- |
| Streamlit | Downloads, upload, answer key, review controls, and score |
| OpenCV | Sheet generation, image decoding and alignment, and glyph isolation |
| NumPy | Bubble fill ratios, alignment calculations, and 8×8 digit features |
| Scikit-learn | Bundled digit data, seeded stratified split, and logistic regression |
| Matplotlib | Numbered sheet overlays with dashed outlines for flagged answers |
| Seaborn | Confusion matrix with actual and predicted digit labels |
| MLflow | Local training parameters, held-out accuracy, and the same fitted model used for grading |

The held-out score is measured on the built-in digit dataset. Phone photos introduce variation in writing, lighting, and framing. Review any questionable suggestion, including answers the scanner accepted.
