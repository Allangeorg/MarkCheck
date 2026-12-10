"""Convert a PDF answer-sheet page to a scan image with Windows' PDF renderer."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import streamlit as st

UPLOAD_TYPES = ("png", "jpg", "jpeg", "pdf")


@st.cache_data(show_spinner="Rendering PDF…", max_entries=4)
def render_pdf(data, *, practice_packet=False):
    script = Path(__file__).resolve().with_name("render_pdf.ps1")
    with TemporaryDirectory(prefix="markcheck-pdf-") as folder:
        source = Path(folder) / "sheet.pdf"
        target = Path(folder) / "sheet.png"
        source.write_bytes(data)
        command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                   "-File", str(script), str(source), str(target)]
        if practice_packet:
            command.append("-PracticePacket")
        try:
            result = subprocess.run(
                command,
                capture_output=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except FileNotFoundError as error:
            raise ValueError("PDF rendering requires Windows PowerShell. You can also upload a PNG or JPG.") from error
        except subprocess.TimeoutExpired as error:
            raise ValueError("This PDF took too long to render. Try saving the page as a PNG or JPG.") from error
        if result.returncode == 2:
            if practice_packet:
                raise ValueError("Upload the answer-sheet page or the two-page JEE practice packet.")
            raise ValueError("Upload a single-page PDF containing one answer sheet.")
        if result.returncode != 0 or not target.is_file():
            raise ValueError("This PDF could not be opened. Upload a valid, unlocked single-page PDF.")
        return target.read_bytes()
