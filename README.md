![HTEP — Healthcare Text Extraction Platform original project banner](docs/assets/banner.svg)

# HTEP — Healthcare Text Extraction Platform

A collaborative prescription digitizer that connects OCR text to dictionary-assisted field extraction, source flags and structured human review—not clinical decision-making.

![Python](docs/assets/badges/python.svg) ![Flask](docs/assets/badges/flask.svg) ![JavaScript](docs/assets/badges/javascript.svg)

### [View the public upload interface →](https://htep-ai.vercel.app)

*Public page returned HTTP 200 on 4 December 2026; application actions were not tested.*

![Genuine unchanged HTEP upload interface with no prescription loaded](docs/assets/upload-shell.png)

*Isolated static upload shell. External services, API calls and model downloads were blocked; no patient data, OCR result or performance outcome is shown.*

## From document to reviewable record

- Read images/PDF pages with browser WebGPU PP-OCR ONNX models; pass recognized text and confidence to Flask extraction.
- Fall back to server RapidOCR when browser OCR is unavailable.
- Correct drug/disease terms with committed dictionaries and RapidFuzz, then extract prescription fields with rules.
- Track classification, field sources, review flags and token retention/loss.
- Review the record and export CSV/JSON or print. Optional vision-model values are checked against OCR text before review.

![HTEP — Healthcare Text Extraction Platform source-based architecture](docs/assets/architecture.svg)

*Diagram reflects the current source, not proposed production infrastructure.*

## Current implementation and optional paths

`htep-ai/public/ocr.js` runs PP-OCRv6 medium models in the browser. `app/api.py` exposes `/api/extract` for browser-recognized text, `/api/digitize` for file uploads and `/api/merge` for grounded VLM data. The server OCR uses PP-OCRv6 small detection and PP-OCRv5 English mobile recognition. `src/pipeline/digitizer.py` coordinates dictionary correction, rules, classification, optional server VLM and record assembly.

Server VLM is optional and only available on the uploaded-file path when configured. Browser-text extraction cannot invoke the server VLM without a file. The Qwen2-VL browser implementation exists, but `ON_DEVICE_AI_ENABLED` in `output.html` is **false**. Lab-report extraction and longitudinal health records are proposed; current extraction remains prescription-focused even when classification recognizes another document type.

## Local setup

Use **Python 3.12 or newer** and a trusted full clone containing the tracked OCR model directories. From the repository root:

```sh
cd htep-ai
python -m venv .venv
# Activate .venv for your shell.
python -m pip install flask flask-cors psutil python-dotenv rapidocr onnxruntime opencv-python-headless numpy pypdfium2 pillow rapidfuzz -c constraints-deploy.txt
python -c "from app.api import app; app.run(host='127.0.0.1', port=5000)"
```

Open `http://127.0.0.1:5000`. The runtime dependency list is `pyproject.toml`; `constraints-deploy.txt` constrains deployment versions. `requirements-research.txt` is a separate older research environment, not an additional runtime install. Browser OCR also needs its referenced CDN libraries, WebGPU and browser model files. The source-only portfolio audit checkout intentionally omits both OCR model directories; it is not ready for OCR inference without restoring those tracked files.

CLI: `python main.py path/to/synthetic-prescription.jpg`. Existing tests: `python -m pytest tests/test_digitizer.py` after separately preparing pytest. These commands are documented, not newly executed checks.

## Configuration and data boundaries

`src/config.py` loads optional `.env` settings. `HTEP_MAX_UPLOAD_MB` defaults to 4; `HTEP_MAX_PDF_PAGES` to 10. Dictionary paths/thresholds have `HTEP_*` overrides. `VLM_URL` defaults empty; `VLM_API`, `VLM_MODEL`, `VLM_MODE`, `VLM_TIMEOUT_S` and `VLM_MIN_OCR_CONFIDENCE` control the optional server reader. Use synthetic documents during development.

Browser OCR sends recognized medical text to the backend; fallback uploads the file. Optional server VLM sends an image to its configured endpoint. The UI stores extracted records/text/filenames in localStorage. Do not describe the system as universally on-device. Upload cleanup occurs in a processing `finally` block, but initialization occurs before it; this is not an unconditional retention guarantee.

“Verified” is an implementation source/grounding label, not clinical verification. OCR can misread text and fuzzy grounding can match incorrect values. A person must compare the record to the original. Existing evaluation artifacts are not new accuracy/speed evidence; no clinical, compliance or production-readiness claim is made.

## Contributions and upstream credit

Shrey Sharma confirms work on the **historical CRNN model, dictionary implementation and integration**. The inspected current implementation uses PP-OCR ONNX/RapidOCR; historical CRNN work is not presented as a separate current runtime component or newly verified training implementation.

Forked from [thebhagavatula/HTEP](https://github.com/thebhagavatula/HTEP). Preserve original authorship and team contributions, including thebhagavatula, ShreySharma15, NPSD007 and AdityaG346; see [upstream contributors](https://github.com/thebhagavatula/HTEP/graphs/contributors). This fork is not claimed as sole-authored. No upstream changes or pull requests were made.


## Attribution and verification

Application source, dependencies, existing assets and licensing are preserved. No new build, model training, dependency installation or provider/database test is claimed by this documentation refresh. [Technology icon notices](docs/assets/badges/THIRD_PARTY_NOTICES.md). No project software licence was added.
