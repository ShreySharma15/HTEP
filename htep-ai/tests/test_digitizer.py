# tests/test_digitizer.py
"""Digitizer, grounding and API tests. Fake OCR and VLM objects keep these fast."""

import io

import pytest

from src.nlp.medical_extractor import MedicalDocExtractor
from src.nlp.ocr_postprocessor import OCRPostProcessor
from src.ocr.extractor import OCRPage
from src.pipeline.digitizer import Digitizer
from src.pipeline.grounding import is_grounded

PRESCRIPTION = """CityCare Hospital
Dr. Ramesh Rao MBBS
Name: Mr. K. Suresh   Age: 45 Sex: M
Date: 12/10/2026
Diagnosis: Viral fever
Rx
1. Tab. Dolo 650mg 1-0-1 after food x 5 days
2. Cap. Omez 20 mg OD before breakfast
Advice: Drink plenty of fluids"""


class FakeOCR:
    engine_name = "fake"

    def __init__(self, text, confidence=0.95):
        self.page = OCRPage(text, confidence)

    def read_image(self, _path):
        return self.page

    def read_pdf(self, _path):
        return [self.page]


class FakeVLM:
    model = "fake-vlm"

    def __init__(self, data=None, enabled=True):
        self.data = data
        self.enabled = enabled
        self.calls = 0

    def extract_prescription(self, _image):
        self.calls += 1
        return self.data


# ---------------------------------------------------------------- grounding

@pytest.mark.parametrize("value, expected", [
    ("Dolo 650mg", True),            # exact
    ("Amoxicillin", True),           # OCR read "Amoxicil1in"
    ("45", True),                    # short value, whole word
    ("4", False),                    # short value must not match inside "45"
    ("Azithromycin 500mg", False),   # not on the page
    (None, False),
])
def test_is_grounded(value, expected):
    ocr = "Tab. Dolo 650mg 1-0-1\nCap Amoxicil1in 250mg\nAge: 45"
    assert is_grounded(value, ocr) is expected


# ---------------------------------------------------------------- rules

def test_rules_parse_duration_and_dosage_forms():
    data = MedicalDocExtractor([], []).extract(PRESCRIPTION)
    dolo = next(m for m in data["medicines"] if m["name"] == "Dolo")
    assert dolo == {"name": "Dolo", "dosage": "650mg", "frequency": "1-0-1", "duration": "5 days"}
    assert data["patient_name"] == "K. Suresh"
    assert data["doctor_name"] == "Dr. Ramesh Rao"


# ---------------------------------------------------------------- digitizer

def test_confident_ocr_skips_vlm():
    vlm = FakeVLM({"medicines": [{"name": "Invented"}]})
    result = Digitizer(ocr=FakeOCR(PRESCRIPTION), vlm=vlm).process("rx.png")

    assert vlm.calls == 0
    assert result["vlm"]["used"] is False
    assert result["review_required"] == []
    names = [m["name"] for m in result["extracted_data"]["medicines"]]
    assert names == ["Dolo", "Omez"]
    assert all(m["source"] == "ocr" and m["verified"] for m in result["extracted_data"]["medicines"])


def test_vlm_fills_gaps_and_flags_values_not_in_ocr_text():
    # Poor OCR of a handwritten prescription: low confidence, no structure
    ocr_text = "Suresh\nAmoxicil1in 250mg tds\nparacetamol"
    vlm = FakeVLM({
        "patient_name": "Suresh",
        "age": "45",                                   # not in the OCR text
        "medicines": [
            {"name": "Amoxicillin", "dosage": "250mg", "frequency": "TDS", "duration": None},
            {"name": "Azithromycin", "dosage": "500mg"},  # invented
        ],
        "diagnosis": [],
    })
    result = Digitizer(ocr=FakeOCR(ocr_text, confidence=0.6), vlm=vlm).process("rx.png")
    data, sources = result["extracted_data"], result["field_sources"]

    assert result["vlm"] == {"used": True, "recommended": True, "reason": "low_ocr_confidence", "model": "fake-vlm"}
    assert result["page_image"] is None   # the server already ran a VLM
    assert data["patient_name"] == "Suresh"
    assert sources["patient_name"] == {"source": "vlm", "verified": True}
    assert sources["age"] == {"source": "vlm", "verified": False}

    meds = {m["name"]: m for m in data["medicines"]}
    assert meds["Amoxicillin"]["verified"] is True
    assert meds["Azithromycin"]["verified"] is False
    assert "age" in result["review_required"]
    assert any(r.startswith("medicines[") for r in result["review_required"])


def test_vlm_failure_falls_back_to_ocr_only():
    vlm = FakeVLM(data=None)
    result = Digitizer(ocr=FakeOCR("Rx\nTab. Dolo 650mg", confidence=0.5), vlm=vlm).process("rx.png")
    assert vlm.calls == 1
    assert result["vlm"]["used"] is False
    assert [m["name"] for m in result["extracted_data"]["medicines"]] == ["Dolo"]


def test_disabled_vlm_is_never_called():
    vlm = FakeVLM({"patient_name": "X"}, enabled=False)
    Digitizer(ocr=FakeOCR("", confidence=0.0), vlm=vlm).process("rx.png")
    assert vlm.calls == 0


# ---------------------------------------------------------------- API

class FakeDigitizer:
    class vlm:
        enabled = False
        model = None

        @staticmethod
        def is_reachable():
            return False

    class ocr:
        engine_name = "fake"

    def process(self, file_path):
        assert file_path.exists()
        return {"extracted_data": {"medicines": []}, "timings": {"total": 0.0},
                "ocr_confidence": 1.0, "vlm": {"used": False}, "review_required": []}


@pytest.fixture
def client(monkeypatch):
    from app import api
    monkeypatch.setattr(api, "digitizer", FakeDigitizer())
    return api.app.test_client(), api


def test_digitize_returns_record_and_deletes_upload(client, tmp_path, monkeypatch):
    test_client, api = client
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)

    resp = test_client.post("/api/digitize", data={"file": (io.BytesIO(b"fake"), "rx.png")})
    assert resp.status_code == 200
    assert resp.get_json()["file"] == "rx.png"
    assert list(tmp_path.iterdir()) == []   # upload deleted after processing


def test_rejects_unsupported_file_type(client):
    test_client, _ = client
    resp = test_client.post("/api/digitize", data={"file": (io.BytesIO(b"x"), "notes.docx")})
    assert resp.status_code == 400


def test_rejects_upload_over_size_limit(client):
    test_client, api = client
    too_big = io.BytesIO(b"0" * (api.app.config["MAX_CONTENT_LENGTH"] + 1))
    resp = test_client.post("/api/digitize", data={"file": (too_big, "rx.png")})
    assert resp.status_code == 413
    assert "larger than" in resp.get_json()["error"]


def test_status_reports_limits(client):
    test_client, _ = client
    body = test_client.get("/api/status").get_json()
    assert body["status"] == "ok" and body["limits"]["max_upload_mb"] == 4


def test_pdf_over_page_limit_is_rejected(tmp_path, monkeypatch):
    import pypdfium2 as pdfium
    from src.ocr import extractor
    from src.ocr.extractor import DocumentTooLargeError, OCRExtractor

    pdf = pdfium.PdfDocument.new()
    for _ in range(3):
        pdf.new_page(200, 200)
    path = tmp_path / "long.pdf"
    pdf.save(str(path))
    pdf.close()

    monkeypatch.setattr(extractor, "MAX_PDF_PAGES", 2)
    ocr = OCRExtractor.__new__(OCRExtractor)   # no models needed: it fails before OCR
    with pytest.raises(DocumentTooLargeError):
        ocr.read_pdf(str(path))


# ---------------------------------------------------------------- OCR noise

def test_rules_tolerate_handwriting_ocr_slips():
    # Real RapidOCR output of a handwritten prescription
    text = ("Patient's neme: Neetu verma\nAge/sex\n601F\nDiagnosis (s): Aspirin induced\n"
            "2) Tab DICLOFENAC SODIUM - SOmg orally thrice\nADVICE:\nAvoid spicy food\n"
            "Dn. Haya Abdi\n- Budesonide 1Omg twice daily")
    data = MedicalDocExtractor([], []).extract(text)
    assert data["patient_name"] == "Neetu verma"
    assert (data["age"], data["gender"]) == ("60", "Female")
    assert data["diagnosis"] == ["Aspirin induced"]
    assert data["instructions"][0] == "Avoid spicy food"
    assert data["doctor_name"] == "Dr. Haya Abdi"
    assert {"name": "DICLOFENAC SODIUM", "dosage": None, "frequency": "thrice", "duration": None} in data["medicines"]


# ---------------------------------------------------------------- handwritten layouts
# Invented patients; the layouts follow real handwritten prescriptions.

@pytest.mark.parametrize("line, expected", [
    ("Date: 18th April, 2023", "18th April, 2023"),
    ("Age: 29 Sex: M Date: 12-03-90", "12-03-90"),
    ("Date: March 4, 2024", "March 4, 2024"),
    ("DOB: 01/02/1980\nDate: 05/06/2024", "05/06/2024"),   # the labelled date wins
    ("Ref 45/13/22\n7.8.2021", "7.8.2021"),                # not a date: day 45, month 13
])
def test_rules_read_handwritten_date_formats(line, expected):
    assert MedicalDocExtractor([], []).extract(line)["date"] == expected


def test_rules_read_age_and_sex_in_brackets():
    rules = MedicalDocExtractor([], [])
    data = rules.extract("Name: Ravi K. (34/M)\nRx\nT. Dolo 650 1-0-1")
    assert (data["patient_name"], data["age"], data["gender"]) == ("Ravi K.", "34", "Male")
    data = rules.extract("12/1/24\nLakshmi Devi (52)\nCap Omez 20mg once daily")
    assert (data["patient_name"], data["age"], data["gender"]) == ("Lakshmi Devi", "52", None)


def test_rules_join_wrapped_rx_lines_and_skip_notes():
    text = ("Rx\nC/o cough x 3 days\n"
            "1) Cap AMOXICILLIN 500mg orally thrice a\nday for 5 days\n"
            "Cetirizine 10mg\nSig: 1 tab 2X a day\n"
            "T. Pantocid-D 40mg 1-0-0\nT. Breezy 0-0-1\n"
            "ADVICE:\n1) Take rest")
    meds = {m["name"]: m for m in MedicalDocExtractor([], []).extract(text)["medicines"]}
    assert set(meds) == {"AMOXICILLIN", "Cetirizine", "Pantocid-D", "Breezy"}
    assert (meds["AMOXICILLIN"]["frequency"], meds["AMOXICILLIN"]["duration"]) == ("thrice a day", "5 days")
    assert meds["Cetirizine"]["frequency"] == "2X a day"
    assert (meds["Pantocid-D"]["dosage"], meds["Pantocid-D"]["frequency"]) == ("40mg", "1-0-0")
    assert meds["Breezy"]["frequency"] == "0-0-1"


def test_rules_read_numbered_lines_that_name_a_dosage_form():
    text = "1) Avoid sun\n2) Calamine Lotion twice daily\n3) Allegra Tab 120 1 at 9AM x 2 weeks"
    meds = {m["name"]: m for m in MedicalDocExtractor([], []).extract(text)["medicines"]}
    assert set(meds) == {"Calamine", "Allegra"}
    assert (meds["Allegra"]["dosage"], meds["Allegra"]["duration"]) == ("120", "2 weeks")


def test_rules_read_strength_before_a_dictionary_drug():
    text = "Imp: dehydration\nAdv: IV 5% Dextrose (iv) stat.\nORS 2 sachets."
    data = MedicalDocExtractor(["dextrose", "ors"], ["dehydration"]).extract(text)
    meds = {m["name"]: m for m in data["medicines"]}
    assert (meds["Dextrose"]["dosage"], meds["Dextrose"]["frequency"]) == ("5%", "stat")
    assert meds["ORS"]["dosage"] == "2 sachets"
    assert data["diagnosis"] == ["dehydration"]


def test_rules_skip_drugs_named_only_in_the_diagnosis():
    text = "Diagnosis: Aspirin induced gastritis\nRx:\nTab Pantoprazole 40mg once a day"
    data = MedicalDocExtractor(["aspirin", "pantoprazole"], []).extract(text)
    assert [m["name"] for m in data["medicines"]] == ["Pantoprazole"]


def test_rules_skip_letterhead_doctor_and_read_institute_letterhead():
    text = ("Dr. Mehta's EYE CLINIC\nDr. Anil Mehta M.B.B.S., M.S.\n"
            "Govind Institute of Medical Sciences\nName: Asha")
    data = MedicalDocExtractor([], []).extract(text)
    assert data["doctor_name"] == "Dr. Anil Mehta"
    assert data["hospital"] == "Dr. Mehta's EYE CLINIC"
    data = MedicalDocExtractor([], []).extract("Govind Institute of Medical Sciences\nName: Asha")
    assert data["hospital"] == "Govind Institute of Medical Sciences"


def test_dictionary_correction_leaves_short_words_alone():
    # "OPD" is one edit from "copd": correcting it would invent a diagnosis
    post = OCRPostProcessor().process("OPD Reg no.: 0012\nDiagnosis: Bronchitls")
    assert post["corrected_text"].startswith("OPD Reg")


# ---------------------------------------------------------------- on-device VLM

def test_without_server_vlm_the_browser_is_offered_a_page_preview(tmp_path):
    import cv2
    import numpy as np
    image_path = tmp_path / "rx.png"
    cv2.imwrite(str(image_path), np.full((2000, 1000, 3), 255, dtype=np.uint8))

    vlm = FakeVLM(enabled=False)
    result = Digitizer(ocr=FakeOCR("Rx\nTab. Dolo 650mg", confidence=0.5), vlm=vlm).process(image_path)

    assert vlm.calls == 0
    assert result["vlm"]["recommended"] is True and result["vlm"]["used"] is False
    assert result["page_image"].startswith("data:image/jpeg;base64,")


def test_reliable_ocr_is_not_offered_the_vlm():
    result = Digitizer(ocr=FakeOCR(PRESCRIPTION), vlm=FakeVLM(enabled=False)).process("rx.png")
    assert result["vlm"]["recommended"] is False
    assert result["page_image"] is None


def test_merge_endpoint_grounds_browser_vlm_reading(client):
    test_client, _ = client
    body = {
        "ocr_text": "Patient's neme: Neetu verma\n2) Tab DIOFENAC SODIUM - som orally thrice",
        "extracted_data": {"patient_name": "Neetu verma (edited)", "age": None,
                           "medicines": [{"name": "Diclofenac Sodium", "dosage": None}]},
        "field_sources": {"patient_name": {"source": "ocr", "verified": True}},
        "vlm_data": {"patient_name": "Neetu Verma", "age": "60", "gender": "F",
                     "medicines": [{"name": "Diclofenac Sodium", "dosage": "50mg", "frequency": "thrice a day"},
                                   {"name": "Lansoprazole", "dosage": "30mg"}]},
    }
    out = test_client.post("/api/merge", json=body).get_json()
    data, sources = out["extracted_data"], out["field_sources"]

    assert data["patient_name"] == "Neetu verma (edited)"            # user's edit is kept
    assert data["age"] == "60" and sources["age"] == {"source": "vlm", "verified": False}
    diclo = next(m for m in data["medicines"] if m["name"] == "Diclofenac Sodium")
    assert diclo["dosage"] == "50mg" and diclo["verified"] is False  # "50mg" not in the OCR text
    assert diclo["source"] == "ocr+vlm"
    assert any(m["name"] == "Lansoprazole" and m["source"] == "vlm" for m in data["medicines"])
    assert "age" in out["review_required"]


def test_merge_endpoint_rejects_bad_input(client):
    test_client, _ = client
    assert test_client.post("/api/merge", json={"vlm_data": "nope"}).status_code == 400


# ---------------------------------------------------------------- browser OCR

def test_extract_endpoint_builds_record_from_browser_text(client, monkeypatch):
    from app import api
    monkeypatch.setattr(api, "digitizer", Digitizer(ocr=FakeOCR(""), vlm=FakeVLM(enabled=False)))
    test_client = api.app.test_client()
    resp = test_client.post("/api/extract", json={"file": "rx.jpg", "pages": [{"text": PRESCRIPTION, "confidence": 0.97}]})
    body = resp.get_json()
    assert resp.status_code == 200
    assert body["file"] == "rx.jpg" and body["ocr_confidence"] == 0.97
    assert [m["name"] for m in body["extracted_data"]["medicines"]] == ["Dolo", "Omez"]
    assert body["page_image"] is None   # the browser already has the image


def test_extract_endpoint_rejects_bad_input(client):
    test_client, _ = client
    assert test_client.post("/api/extract", json={"pages": []}).status_code == 400
    assert test_client.post("/api/extract", json={"pages": [{"text": "x", "confidence": "high"}]}).status_code == 400


# ---------------------------------------------------------------- token check

from src.pipeline.token_check import token_check, tokenize


def test_tokenize_trims_edge_punctuation_only():
    assert tokenize("Name: John, Tab. Dolo 650mg 1-0-1 (5%) 0.5ml 24/09/2025.") == \
        ["name", "john", "tab", "dolo", "650mg", "1-0-1", "5%", "0.5ml", "24", "09", "2025"]
    # Words OCR fused together split like the record's separate words
    assert tokenize("Dr.Lee Age/Sex:60/F") == ["dr", "lee", "age", "sex", "60", "f"]


def test_words_repeated_in_the_record_are_still_on_the_page():
    tc = token_check("Consultant: Dr. Lee", {"doctor_name": "Dr. Lee", "instructions": ["Consultant: Dr. Lee"]})
    assert tc["reflected_tokens"] == 3 and tc["lost_tokens"] == 0
    assert tc["not_in_document"] == []


def test_token_check_counts_loss_like_the_spec():
    # 35 words on the page, 25 of them in the record: 10 lost (28.6%)
    page = " ".join(f"w{i}" for i in range(35))
    record = {"instructions": [" ".join(f"w{i}" for i in range(25))]}
    tc = token_check(page, record)
    assert (tc["source_tokens"], tc["reflected_tokens"], tc["lost_tokens"], tc["loss_pct"]) == (35, 25, 10, 28.6)
    assert tc["lost"] == [f"w{i}" for i in range(25, 35)]   # in reading order


def test_token_check_counts_repeats_and_flags_words_not_on_the_page():
    page = "Dolo 650mg Dolo 650mg Sex: M"
    record = {"gender": "Male", "medicines": [{"name": "Dolo", "dosage": "650mg"}]}
    tc = token_check(page, record)
    assert tc["reflected_tokens"] == 2               # second Dolo/650mg not in the record
    assert tc["lost"] == ["dolo", "650mg", "sex", "m"]
    assert tc["not_in_document"] == ["male"] and tc["not_in_document_count"] == 1


def test_digitize_response_includes_token_check():
    result = Digitizer(ocr=FakeOCR(PRESCRIPTION), vlm=FakeVLM(enabled=False)).process("rx.png")
    tc = result["token_check"]
    assert tc["source_tokens"] == len(tokenize(PRESCRIPTION))
    assert 0 < tc["reflected_tokens"] < tc["source_tokens"]
    assert tc["loss_pct"] == round(100 * tc["lost_tokens"] / tc["source_tokens"], 1)
