# src/nlp/medical_extractor.py
"""
Structured Medical Document Extraction (JSON Output)
Extracts patient info, diagnosis, medicines, vitals, etc. using three layers:
1. Regex Patterns (Always available)
2. SpaCy NER (PERSON, ORG, DATE)
3. SciSpaCy NER (CHEMICAL, DISEASE) + Dictionary Matching
"""

import logging
import re
from typing import Dict, List, Optional, Any, Set

logger = logging.getLogger(__name__)

# Attempt to load spacy
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("SpaCy not installed — falling back to regex/dictionary only")

DOSAGE_PATTERN = re.compile(
    r'(\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg|units?|tablets?|capsules?|drops?|sachets?)|\d+(?:\.\d+)?\s*%)', re.IGNORECASE
)

# Longer phrases come first so "morning and night" wins over "morning",
# and "twice daily" over "daily".
FREQUENCY_PATTERN = re.compile(
    r'\b((?:once|twice|thrice)\s+(?:daily|a\s+day|a\s+week)'
    r'|\d+\s+times(?:\s+(?:a\s+day|daily))?'
    r'|\d\s*x\s*(?:a\s+day|daily|per\s+day)'
    r'|morning\s+and\s+(?:night|evening)'
    r'|(?:before|after|with)\s+(?:meals?|food|breakfast|lunch|dinner|sleep)'
    r'|at\s+(?:bedtime|night)'
    r'|every\s+\d+\s+hours?'
    r'|[01]\s*-\s*[01]\s*-\s*[01]'
    r'|daily|bid|tid|qid|qds|tds|bd|od|hs|sos|prn|stat|morning|night'
    r'|once|twice|thrice)\b',
    re.IGNORECASE,
)

# "x 5 days", "for 2 weeks", "× 1 month"
DURATION_PATTERN = re.compile(
    r'(?:\bx|×|\bfor)\s*(\d+)\s*(days?|weeks?|months?)\b', re.IGNORECASE
)

# Prescription line prefixes: "Tab. Paracetamol 500mg", "Cap Omez 20 mg".
# Indian prescriptions also abbreviate to one letter: "T. Dolo 650 1-0-1".
DOSAGE_FORM_PREFIX = re.compile(r'^(?:(?:tabs?|caps?|syp|syr|inj|oint|susp)\.?\s+|[TC]\.\s*(?=[A-Z]))', re.IGNORECASE)

# A dosage form named after the drug: "Allegra Tab 180", "Panasoft Cream"
DOSAGE_FORM_WORD = re.compile(
    r'\b(?:tab(?:let)?s?|cap(?:sule)?s?|cream|oint(?:ment)?|gel|lotion|syrup|syp|drops|inj(?:ection)?)\b\.?',
    re.IGNORECASE,
)

# List markers: "1)", "2.", "(3)", "-", "*", "•", and OCR's "o" bullet.
# A marker must be followed by a space or a letter, so "1.5mg" keeps its dose.
LIST_MARKER = re.compile(r'^\s*(?:[\-\*•·]+|\(?\d{1,2}[.)](?=\s|[A-Za-z])|o(?=\s))\s*')

MONTHS = r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?'
# 2026-07-01, 07/01/2026, 25.09.2026, 12-03-90, 1st July 2026, 18th April, 2023, April 18, 2023
DATE_PATTERN = re.compile(
    r'\b(\d{4}-\d{2}-\d{2}'
    r'|\d{1,2}[/.\-]\d{1,2}[/.\-](?:\d{4}|\d{2})'
    r'|\d{1,2}(?:st|nd|rd|th)?\s+' + MONTHS + r',?\s+\d{4}'
    r'|' + MONTHS + r'\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})\b',
    re.IGNORECASE,
)

# Words that make a "Dr. ..." match a letterhead rather than a person:
# "Dr. Mehta's EYE CLINIC"
FACILITY_WORDS = re.compile(r'\b(?:clinic|hospitals?|centre|center|nursing|healthcare|diagnostics?|labs?)\b', re.IGNORECASE)

# "Ravi K. (34/M)", "Lakshmi Devi (52)": age, and optionally sex, in brackets after a name
BRACKETED_AGE = re.compile(
    r'\(\s*(\d{1,3})\s*(?:y(?:rs?|ears?)?\.?)?\s*(?:[/,]\s*(Male|Female|M|F))?\s*\)', re.IGNORECASE
)
BRACKETED_AGE_AFTER = re.compile(r'[ \t]*' + BRACKETED_AGE.pattern, re.IGNORECASE)

def _duration(text: str) -> Optional[str]:
    match = DURATION_PATTERN.search(text)
    return f"{match.group(1)} {match.group(2).lower()}" if match else None


def _plausible_date(value: str) -> bool:
    """Reject numeric matches that can't be a date, such as 45/12/22."""
    parts = re.split(r'[/.\-]', value)
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return True
    a, b = int(parts[0]), int(parts[1])
    if len(parts[0]) == 4:
        return 1 <= b <= 12
    return 1 <= a <= 31 and 1 <= b <= 31 and min(a, b) <= 12


def _gender(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    value = value.upper()
    return "Male" if value in ("MALE", "M") else ("Female" if value in ("FEMALE", "F") else value)

# Degrees that trail a doctor's name: "Dr. Rao MBBS, MD"
DOCTOR_DEGREES = re.compile(r'(?:[\s,]+(?:MBBS|MD|MS|DNB|DM|MCh|FRCS|MRCP|BDS|MDS|DGO|DCH))+\.?$')
# ...also written with dots: "Dr. Anil Mehta M.B.B.S., M.S."
DOTTED_DEGREE = re.compile(r'\s+(?:[A-Z]\.){2,}[A-Z]?.*$')


class MedicalDocExtractor:
    def __init__(self, drug_list: List[str], disease_list: List[str]):
        """
        Initializes the extractor with lists of drugs and diseases.
        Attempts to load Spacy models if available.
        """
        self.drugs = set(d.lower() for d in drug_list)
        self.diseases = set(d.lower() for d in disease_list)

        self.nlp = None
        self.sci_nlp = None

        if SPACY_AVAILABLE:
            # Load general NER model
            for model_name in ["en_core_web_sm", "en_core_web_md", "en_core_web_trf"]:
                try:
                    self.nlp = spacy.load(model_name)
                    logger.info("Loaded SpaCy model: %s", model_name)
                    break
                except Exception:
                    pass

            if not self.nlp:
                logger.warning("Could not load any SpaCy model (en_core_web_sm/md)")

            # Load SciSpacy NER model
            for model_name in ["en_ner_bc5cdr_md", "en_core_sci_sm"]:
                try:
                    self.sci_nlp = spacy.load(model_name)
                    logger.info("Loaded SciSpaCy model: %s", model_name)
                    break
                except Exception:
                    pass
            
            if not self.sci_nlp:
                logger.warning("Could not load any SciSpaCy model (en_ner_bc5cdr_md/en_core_sci_sm)")

    def _extract_with_regex(self, text: str) -> Dict[str, Any]:
        """Extracts fields using regular expressions."""
        data = {
            "patient_name": None,
            "age": None,
            "gender": None,
            "date": None,
            "doctor_name": None,
            "hospital": None,
            "diagnosis": [],
            "medicines": [],
            "vitals": {},
            "instructions": []
        }

        # Date: the one labelled "Date" first, so a DOB or report date isn't taken for it
        labelled = re.search(r'\bDate\s*[:\-.]?\s*' + DATE_PATTERN.pattern, text, re.IGNORECASE)
        if labelled and _plausible_date(labelled.group(1)):
            data["date"] = labelled.group(1)
        else:
            data["date"] = next(
                (m.group(1) for m in DATE_PATTERN.finditer(text) if _plausible_date(m.group(1))), None
            )

        # Patient Name: e.g., Patient: John Doe, Name: Jane Smith
        # Allows initials/apostrophes ("Mr. K. Suresh", "O'Brien") and drops the honorific.
        # The label tolerates OCR slips on handwriting: "Patieut's neme", "Namu".
        name_match = re.search(
            r"\b(?:Pat\w*(?:'s)?\s*N[a-z]m[a-z]|Patient|N[a-z]me)\s*[:\-]\s*(?:(?:Mr|Mrs|Ms|Miss|Master|Baby)\.?\s+)?"
            r"([A-Za-z][A-Za-z.'\- \t]*?)(?=[ \t]*(?:\n|,|\(|$)|\s+(?:Age|DOB|Date|Gender|Sex|Diagnosis|Rx|BP|ID|UHID|Mobile)\b)",
            text,
            re.IGNORECASE | re.MULTILINE,
        )
        # Age (and sex) in brackets after the name: "Name: Ravi K. (34/M)"
        bracketed = None
        if name_match:
            data["patient_name"] = name_match.group(1).strip()
            bracketed = BRACKETED_AGE_AFTER.match(text, name_match.end(1))
        else:
            # An unlabelled line holding only a name and age: "Lakshmi Devi (52)"
            for line_match in re.finditer(
                r"^[ \t]*([A-Z][A-Za-z.']+(?:[ \t]+[A-Z][A-Za-z.']*){0,3})[ \t]*(" + BRACKETED_AGE.pattern + r")[ \t]*\.?[ \t]*$",
                text, re.MULTILINE,
            ):
                name = line_match.group(1).strip()
                if name.lower() not in self.drugs and not FACILITY_WORDS.search(name):
                    data["patient_name"] = name
                    bracketed = BRACKETED_AGE.search(line_match.group(2))
                    break
        if bracketed and int(bracketed.group(1)) > 120:
            bracketed = None

        # Doctor Name: e.g., Dr. Smith, Doctor: Jane Doe
        # "Dr" must start a word and be followed by a capitalised name, so
        # "Drink plenty of fluids" and "syndrome" are not read as doctors.
        # Name parts may be joined by "." with no space: "Dr.S.MUTHU". A
        # self-referral ("Ref.by : Dr.SELF") is skipped in favour of the next doctor.
        for doc_match in re.finditer(
            # "Dn." is a common OCR misreading of "Dr." on handwriting
            r"(?<![A-Za-z])(?:(?i:Doctor|Physician|Consultant)\s*[:\-]\s*(?:(?i:Dr)\.?\s*)?|(?i:Dr\.?|Dn\.)\s*)"
            r"([A-Z][A-Za-z'\-]*(?:(?:\.[ \t]*|[ \t]+)[A-Z][A-Za-z'\-]*){0,3}\.?)",
            text,
        ):
            doc_name = DOTTED_DEGREE.sub("", doc_match.group(1).strip())
            doc_name = DOCTOR_DEGREES.sub("", doc_name).strip(" .")
            if doc_name and doc_name.lower() != "self" and not FACILITY_WORDS.search(doc_name):
                data["doctor_name"] = "Dr. " + doc_name
                break

        # Hospital/Clinic (Require a colon to avoid matching things like "Hospital - Summary")
        hosp_match = re.search(r'(?:Hospital|Clinic|Medical Center|Health Center)\s*:\s*([^\n]+)', text, re.IGNORECASE)
        if hosp_match:
            data["hospital"] = hosp_match.group(1).strip()
        else:
            # Letterhead line: "CityCare Hospital - Discharge Summary", "SUNRISE CLINIC", "PREM SCANS",
            # "Govind Institute of Medical Sciences"
            hosp_line = re.search(
                r"^[ \t]*((?:(?:[A-Z][\w'&.]*|of|and|&)[ \t]+){1,5}"
                r"(?i:Hospitals?|Clinic|Medical\s+Cent(?:er|re)|Health\s+Cent(?:er|re)|Nursing\s+Home|Polyclinic|Healthcare"
                r"|Medical\s+Sciences|Medical\s+College|Institute\s+of\s+Medical\s+Sciences"
                r"|Scans|Diagnostics?|Diagnostic\s+Cent(?:er|re)|Labs|Laboratories|Imaging))\b",
                text,
                re.MULTILINE,
            )
            if hosp_line:
                data["hospital"] = hosp_line.group(1).strip()

        # Age/Gender
        # Combined label first: "Age/Sex : 21.0Yrs/Male", "Age/Gender: 45 Y / F".
        # OCR often reads the "/" as "l" or "1" ("Agelsex", "601F" for 60/F),
        # so the age digits are matched lazily before the separator.
        age_sex = re.search(
            r'Age\s*[/l1|]\s*(?:Sex|Gender|Se[a-z])\s*[:\-]?\s*(\d{1,3}?)(?:\.\d+)?\s*(?:Y(?:rs?|ears?)?\.?)?'
            r'\s*[/l1|]\s*(Male|Female|M|F)\b',
            text, re.IGNORECASE,
        )
        age_match = re.search(r'(?:Age)\s*[:\-]\s*(\d+)', text, re.IGNORECASE)
        if age_sex:
            data["age"] = age_sex.group(1)
        elif age_match:
            data["age"] = age_match.group(1)
        elif bracketed:
            data["age"] = bracketed.group(1)

        gender_match = re.search(r'(?:Gender|Sex)\s*[:\-]\s*(Male|Female|M|F)\b', text, re.IGNORECASE)
        if age_sex:
            data["gender"] = _gender(age_sex.group(2))
        elif gender_match:
            data["gender"] = _gender(gender_match.group(1))
        elif bracketed:
            data["gender"] = _gender(bracketed.group(2))

        # Vitals
        bp_match = re.search(r'(?:BP|Blood Pressure)\s*[:\-]\s*(\d{2,3}\s*/\s*\d{2,3})', text, re.IGNORECASE)
        if bp_match:
            data["vitals"]["bp"] = bp_match.group(1).replace(" ", "")
            
        temp_match = re.search(r'(?:Temp|Temperature)\s*[:\-]\s*(\d{2,3}(?:\.\d)?\s*[FC])', text, re.IGNORECASE)
        if temp_match:
            data["vitals"]["temp"] = temp_match.group(1).replace(" ", "")
            
        pulse_match = re.search(r'(?:Pulse|HR|Heart Rate)\s*[:\-]\s*(\d{2,3})\s*(?:bpm)?', text, re.IGNORECASE)
        if pulse_match:
            data["vitals"]["pulse"] = pulse_match.group(1)

        # Diagnosis (Regex heuristic: looking for keywords near 'Diagnosis' or known diseases)
        # Tolerates "Diagnosis (s):" and "Diaguosis." from handwriting OCR; "Imp:" is short for Impression
        diag_match = re.search(r'(?:Dia[gq][a-z]*sis|Assessment|Impression|\bImp\b)(?:\s*\([^)\n]{0,3}\))?\s*[:\-.]\s*([^\n]+(?:\n\s*[\-\*o\d\.]+\s+[^\n]+)*)', text, re.IGNORECASE)
        if diag_match:
            # Split by commas or newlines with bullets
            items = re.split(r',| and |\n', diag_match.group(1))
            for d in items:
                clean_d = re.sub(r'^[\-\*o\d\.]+\s*', '', d).strip()
                if clean_d and clean_d.lower() not in ("diagnosis:", "assessment:", "impression:"):
                    data["diagnosis"].append(clean_d)

        # Medicines: the Rx block, which starts at a line-initial header ("Rx:",
        # "Rx" alone or before text, "Medications:") and ends at the next section.
        rx_block = re.search(
            r'^[ \t]*(?:(?:Rx|R/x|Medications?|Medicines?|Prescription)[ \t]*[:\-]|Rx\b|(?:Medications?|Medicines?|Prescription)[ \t]*$)'
            r'(.*?)(?=^[ \t]*(?:Instructions?|Advice|Adv|Plan|Follow[ \t]*up|BP|B\.P|Blood[ \t]+Pressure|Temp|Temperature'
            r'|Pulse|HR|Vitals|Imp|Impression|Diagnosis|O/E)\b|\Z)',
            text, re.IGNORECASE | re.DOTALL | re.MULTILINE,
        )
        if rx_block:
            for item in self._rx_items(rx_block.group(1)):
                med_info = self._parse_medicine_line(item)
                if med_info and self._looks_like_medicine(item, med_info):
                    data["medicines"].append(med_info)

        # Lines anywhere that start with a dosage form ("Tab. Dolo 650mg 1-0-1"),
        # and numbered lines naming one ("3) Allegra Tab 180"), are medicines
        # even without an Rx header or a dictionary match.
        seen = {m["name"].lower() for m in data["medicines"]}
        for line in text.split('\n'):
            marker = LIST_MARKER.match(line)
            bare = line[marker.end():].strip() if marker else line.strip()
            prefix = DOSAGE_FORM_PREFIX.match(bare)
            if prefix and len(prefix.group(0).strip()) <= 2 and not (DOSAGE_PATTERN.search(bare) or FREQUENCY_PATTERN.search(bare)):
                continue   # "T." / "C." could be an initial; require a dose or a schedule too
            if prefix or (marker and (DOSAGE_FORM_WORD.search(bare) or DOSAGE_PATTERN.search(bare))):
                med_info = self._parse_medicine_line(bare)
                if med_info and med_info["name"].lower() not in seen:
                    data["medicines"].append(med_info)
                    seen.add(med_info["name"].lower())

        # Instructions
        inst_match = re.search(r'(?:Instructions?|Advice|Plan|Follow up)\s*[:\-.]\s*(.*)', text, re.IGNORECASE | re.DOTALL)
        if inst_match:
            inst_text = inst_match.group(1)
            lines = [l.strip() for l in inst_text.split('\n') if l.strip()]
            data["instructions"].extend(lines)

        return data

    @staticmethod
    def _rx_items(block: str) -> List[str]:
        """Split an Rx block into one string per medicine.

        A handwritten line often wraps ("...orally thrice a" / "day for 2 weeks."),
        and the directions can sit on their own line ("Sig: 1 cap 3X a day").
        Such lines are joined to the item above: a line continues the item
        when it starts in lower case or with "Sig", or the item ends mid-phrase.
        """
        items: List[str] = []
        for line in (l.strip() for l in block.split('\n')):
            if not line:
                continue
            continues = items and not LIST_MARKER.match(line) and (
                line[0].islower() or re.match(r'Sig\b', line, re.IGNORECASE)
                or re.search(r'(?:,|-|\b(?:a|an|and|or|for|of|with|before|after))$', items[-1], re.IGNORECASE)
            )
            if continues:
                items[-1] += " " + line
            else:
                items.append(line)
        return items

    def _looks_like_medicine(self, item: str, med: Dict) -> bool:
        """Whether an Rx-block line is a medicine rather than a note such as "C/o fever".

        It needs a dose, a schedule or a dosage form, or a known drug name;
        failing those, a short bare name ("Azee", "Dolo") is kept. A duration
        alone is not enough: complaints carry one too ("fever x 2 days").
        """
        if med["dosage"] or med["frequency"]:
            return True
        bare = LIST_MARKER.sub('', item)
        if DOSAGE_FORM_PREFIX.match(bare) or DOSAGE_FORM_WORD.search(bare):
            return True
        if med["name"].lower() in self.drugs:
            return True
        return bool(re.fullmatch(r"[A-Z][A-Za-z\-']+(?:[ \t]+[A-Za-z\-']+){0,2}\.?", bare))

    def _parse_medicine_line(self, line: str) -> Optional[Dict]:
        """Parses a medication line to extract name, dosage, and frequency."""
        # Simple extraction logic based on common patterns
        dosage_match = DOSAGE_PATTERN.search(line)
        freq_match = FREQUENCY_PATTERN.search(line)

        dosage = dosage_match.group(1) if dosage_match else None
        freq = freq_match.group(1) if freq_match else None

        # The medicine name is everything before the dosage, the schedule or a
        # dosage form that follows the name ("Allegra Tab 180")
        name = LIST_MARKER.sub('', line).strip()   # Remove bullets/numbering
        name = DOSAGE_FORM_PREFIX.sub('', name).strip()  # Remove "Tab." / "Cap." / "T." etc.
        ends = [m.start() for m in (DOSAGE_PATTERN.search(name), FREQUENCY_PATTERN.search(name)) if m]
        form = DOSAGE_FORM_WORD.search(name)
        if form and form.start() > 0:
            ends.append(form.start())
            # "Allegra Tab 180": the strength without a unit follows the form
            bare_strength = re.match(r'\s*(\d{2,4})\b(?!\s*[-:/])', name[form.end():])
            if not dosage and bare_strength:
                dosage = bare_strength.group(1)
        if ends:
            name = name[:min(ends)]
        # "Dolo 650 1-0-1": a trailing bare number is the strength
        trailing = re.search(r'\s+(\d{2,4})\s*$', name)
        if trailing:
            dosage = dosage or trailing.group(1)
            name = name[:trailing.start()]
        name = name.strip(" (,")
        # "DICLOFENAC SODIUM - 50mg orally" when the dose is unreadable: keep the name part
        name = re.split(r'\s+-', name)[0].strip()

        if len(name) > 2:
            return {
                "name": name,
                "dosage": dosage,
                "frequency": freq,
                "duration": _duration(line),
            }
        return None

    def _extract_with_spacy(self, text: str) -> Dict[str, Any]:
        """Extracts general entities using SpaCy."""
        data = {
            "persons": [],
            "orgs": [],
            "dates": []
        }
        
        if not self.nlp:
            return data
            
        try:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    data["persons"].append(ent.text.strip())
                elif ent.label_ == "ORG":
                    data["orgs"].append(ent.text.strip())
                elif ent.label_ == "DATE":
                    data["dates"].append(ent.text.strip())
        except Exception as e:
            logger.exception("SpaCy extraction failed: %s", e)
            
        return data

    def _extract_with_scispacy(self, text: str) -> Dict[str, Any]:
        """Extracts medical entities using SciSpaCy."""
        data = {
            "chemicals": [],
            "diseases": []
        }
        
        if not self.sci_nlp:
            return data
            
        try:
            doc = self.sci_nlp(text)
            for ent in doc.ents:
                if ent.label_ in ("CHEMICAL", "ENTITY"):
                    # Basic filter to avoid super short acronyms or non-words
                    clean_ent = ent.text.strip()
                    if len(clean_ent) > 3 and clean_ent.lower() != "opd":
                        data["chemicals"].append(clean_ent)
                elif ent.label_ == "DISEASE":
                    # Skip vitals the model mislabels as diseases, e.g. "100.4F"
                    if re.search(r'[A-Za-z]{3}', ent.text):
                        data["diseases"].append(ent.text.strip())
        except Exception as e:
            logger.exception("SciSpaCy extraction failed: %s", e)
            
        return data

    def _extract_from_dictionaries(self, text: str) -> Dict[str, Any]:
        """Extracts exact matches from the provided dictionaries."""
        text_lower = text.lower()
        
        found_drugs = []
        for drug in self.drugs:
            if " " not in drug:
                if re.search(r'\b' + re.escape(drug) + r'\b', text_lower):
                    found_drugs.append(drug)
            else:
                if drug in text_lower:
                    found_drugs.append(drug)
                    
        found_diseases = []
        for disease in self.diseases:
            if " " not in disease:
                if re.search(r'\b' + re.escape(disease) + r'\b', text_lower):
                    found_diseases.append(disease)
            else:
                if disease in text_lower:
                    found_diseases.append(disease)
                    
        return {
            "drugs": sorted(found_drugs, key=len, reverse=True), # Longest matches first
            "diseases": sorted(found_diseases, key=len, reverse=True)
        }

    def extract(self, text: str) -> Dict[str, Any]:
        """
        Runs all extraction layers and merges the results into a structured JSON dict.
        """
        if not text or not text.strip():
            return {}

        # OCR sometimes emits the full-width colon "：" used in Asian fonts
        text = text.replace("：", ":")
        # ...and the letter O for a zero inside doses: "1Omg" -> "10mg"
        text = re.sub(
            r'\b(\d[\dOo]*)(\s*(?:mg|mcg|ml|g)\b)',
            lambda m: m.group(1).replace("O", "0").replace("o", "0") + m.group(2),
            text,
        )

        # 1. Run all layers
        regex_data = self._extract_with_regex(text)
        spacy_data = self._extract_with_spacy(text)
        scispacy_data = self._extract_with_scispacy(text)
        dict_data = self._extract_from_dictionaries(text)

        # 2. Merge and Deduplicate
        final_data = regex_data.copy()

        # Merge Date
        # spaCy tags things like "10^3/μL" as DATE, so only accept a year or month name
        if not final_data["date"]:
            final_data["date"] = next(
                (d for d in spacy_data["dates"]
                 if re.search(r'\b(?:19|20)\d{2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b', d, re.IGNORECASE)),
                None,
            )

        # Merge Hospital (skip short acronyms such as "USG" or "ECG")
        if not final_data["hospital"]:
            final_data["hospital"] = next((o for o in spacy_data["orgs"] if len(o) > 4), None)

        # Merge Persons (try to guess Doctor vs Patient)
        if spacy_data["persons"]:
            for person in spacy_data["persons"]:
                if "Dr." in person or "dr." in person.lower() or "md" in person.lower():
                    if not final_data["doctor_name"]:
                        final_data["doctor_name"] = person
                else:
                    doctor = (final_data["doctor_name"] or "").lower()
                    if not final_data["patient_name"] and person.lower() not in doctor and not any(
                        part in doctor for part in person.lower().split()[:2] if len(part) > 2
                    ):
                        # Avoid replacing a regex-found patient name, but set if empty
                        final_data["patient_name"] = person

        # Merge Diagnosis
        diag_set = set(d.lower() for d in final_data["diagnosis"])
        
        # Add SciSpacy diseases (with substring check to prevent duplicates)
        for disease in scispacy_data["diseases"]:
            is_substring = any(disease.lower() in existing for existing in diag_set) or any(existing in disease.lower() for existing in diag_set)
            if not is_substring:
                final_data["diagnosis"].append(disease.title())
                diag_set.add(disease.lower())
                
        # Add Dictionary diseases (only if not already found to prevent substring matches from cluttering)
        for disease in dict_data["diseases"]:
            is_substring = any(disease.lower() in existing for existing in diag_set) or any(existing in disease.lower() for existing in diag_set)
            if not is_substring:
                final_data["diagnosis"].append(disease.title())
                diag_set.add(disease.lower())

        # Merge Medicines
        existing_meds_lower = set(m["name"].lower() for m in final_data["medicines"])
        
        # Process chemicals and dict drugs, trying to parse context around them to get dosage
        potential_meds = set(scispacy_data["chemicals"] + dict_data["drugs"])

        # A drug named only in the diagnosis ("Aspirin induced peptic ulcer") is
        # not prescribed, so those lines are left out of the search
        diag_lower = [d.lower() for d in final_data["diagnosis"]]
        search_text = "\n".join(
            line for line in text.split("\n")
            if not any(d and d in line.lower() for d in diag_lower)
        )

        # Longest first, so "potassium chloride" is kept and "potassium" is skipped
        for med_name in sorted(potential_meds, key=len, reverse=True):
            # Check if already captured by regex
            is_substring = any(med_name.lower() in existing for existing in existing_meds_lower)
            if not is_substring:
                # Try to extract dosage/freq near this mention in the raw text
                # We'll grab a window of text around the first mention
                match = re.search(r'\b' + re.escape(med_name) + r'\b([^\n]{0,60})', search_text, re.IGNORECASE)
                if not match:
                    continue
                window = match.group(1)
                dosage_match = DOSAGE_PATTERN.search(window)
                freq_match = FREQUENCY_PATTERN.search(window)
                dosage = dosage_match.group(1) if dosage_match else None
                freq = freq_match.group(1) if freq_match else None
                if not dosage:
                    # The strength can come first: "IV 5% Dextrose"
                    line_start = search_text.rfind("\n", 0, match.start()) + 1
                    before = re.search(r'(\d+(?:\.\d+)?\s*(?:%|mg|mcg|ml|g))\s*$', search_text[line_start:match.start()], re.IGNORECASE)
                    dosage = before.group(1) if before else None

                # Only add if it has a dosage, OR if it's explicitly in our drug dictionary
                if dosage or (med_name.lower() in self.drugs):
                    written = search_text[match.start():match.start() + len(med_name)]
                    final_data["medicines"].append({
                        # Acronyms stay as written: "ORS", not "Ors"
                        "name": written if written.isupper() and len(written) <= 4 else med_name.title(),
                        "dosage": dosage,
                        "frequency": freq,
                        "duration": _duration(window),
                    })
                    existing_meds_lower.add(med_name.lower())

        return final_data
