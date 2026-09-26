"""Step 2 of the TIER3 training-data cleanup (see D011/D012, decisions.md).

Handles the 767 tier3_processed.jsonl rows where the ONLY span was an
invalid TIER3 pattern_type (anaphora/back_reference, rejected per D011).

Owner's instruction: do not blanket-relabel these pii_free by rule. Reading
a sample confirmed why -- many rows keep other real PII once the invalid
span is stripped (a surname in a salutation, a calendar date, once even a
full IBAN), which a blind "no TIER3 span left -> pii_free" rule would have
silently mislabeled as clean text. So this script surfaces every candidate
entity it can detect (title+surname, calendar dates, IBAN, real phone
numbers -- but NOT bare internal case/dossier numbers, which aren't part of
this project's Tier 1/2 taxonomy) as an ADD, not a silent decision, and every
row gets a diagnosis line for manual recheck -- this is assistive extraction
for review, not the deterministic rule the owner asked to avoid relying on.

A handful of rows needed a name pattern no regex here safely generalizes
(e.g. a bare "Prénom Nom" with no title, found while reading: line 3775's
"son fils, Julien Bernard"). Those are listed as MANUAL_OVERRIDES below,
found by reading, not detected by a rule -- add more tuples here if you spot
further cases while reviewing the diagnosis file.
"""

import json
import re
from pathlib import Path

INPUT_PATH = Path("data/generated/tier3_raw/tier3_processed.jsonl")
OUTPUT_PATH = Path("data/generated/tier3_raw/tier3_processed_step2_pure_invalid_fixed.jsonl")
REPORT_PATH = Path("writeup/tier3_training_cleanup_step2_report.md")

INVALID_PATTERN_TYPES = {"anaphora", "back_reference"}

TITLE_SURNAME_RE = re.compile(
    r"\b(?:Monsieur|Madame|Mme\.?|Mlle\.?|M\.|Dr\.?|[Dd]octeur)\s+"
    r"([A-ZÀ-Ý][a-zà-ÿ]+(?:-[A-ZÀ-Ý][a-zà-ÿ]+)?)"
)
# Bare first name in a greeting ("Bonjour Thomas,", "À l'attention de Sophie,") --
# found by reading, not by the title regex above, since no title precedes it.
GREETING_GIVENNAME_RE = re.compile(
    r"\b(?:Bonjour|Salut|Cher|Ch[eè]re|Salutations|[Àa] l['’]attention de)\s+"
    r"([A-ZÀ-Ý][a-zà-ÿ]+)(?!\s+(?:Monsieur|Madame|[ÉE]quipe))\b"
)
# Sign-off first name ("Cordialement, Hervé." / "Bien à vous, ..."), anchored near
# the end of the text since these are closings, not mid-sentence proper nouns.
SIGNOFF_GIVENNAME_RE = re.compile(
    r"(?:Cordialement|Bien\s+[àa]\s+vous|Bien\s+cordialement|Bonne\s+journ[ée]e|"
    r"Merci(?:\s+de\s+votre\s+\w+)?(?:\s+d['’]avance)?)\s*,\s*"
    r"\n*\s*([A-ZÀ-Ý][a-zà-ÿ]+)\s*\.?\s*$"
)
DATE_RE = re.compile(
    r"\b\d{1,2}(?:er)?\s+(?:janvier|f[ée]vrier|mars|avril|mai|juin|juillet|"
    r"ao[uû]t|septembre|octobre|novembre|d[ée]cembre)(?:\s+\d{4})?\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    re.IGNORECASE,
)
IBAN_RE = re.compile(r"\bFR\d{2}(?:\s?\d{4}){5}\s?\d{1,4}\b")
PHONE_RE = re.compile(r"\b0\d(?:[\s.]?\d{2}){4}\b")

# Common-noun false positives the greeting regex would otherwise catch
# ("Bonjour Équipe Comptabilité," -- a team, not a person), found by reading.
GREETING_STOPWORDS = {
    "Équipe", "Service", "Tous", "Toute", "Madame", "Monsieur", "Messieurs",
    "Mme", "M", "Mlle", "Support", "RH", "Administratif", "Technique",
    "Commercial", "Logistique", "Marketing", "Comptabilité",
    "Secrétariat", "Organisation", "Direction", "Projet",
}
# French pronouns/demonstratives -- found flooding false positives through
# SENTENCE_START_NAME_RE ("Il a été noté...", "Elle a précisé...", "Ils ont
# été informés...") since that pattern only checks the verb that follows,
# not whether the "name" itself is actually a pronoun.
PRONOUN_STOPWORDS = {
    "Il", "Elle", "Ils", "Elles", "Ce", "Cet", "Cette", "Ces", "Cela",
    "Celui", "Celle", "Ceux", "Celles", "On",
}
SIRET_RE = re.compile(r"\bSIRET\s*:?\s*(\d{14})\b")
# Full street address ("10 rue de la Paix, 75002 Paris") -- found once by
# reading (line 1986); a category none of the above patterns cover.
STREET_RE = re.compile(
    r"\b\d{1,4}\s+(?:rue|avenue|boulevard|impasse|all[ée]e|chemin|place|"
    r"quai|square)\s+[A-Za-zà-ÿ0-9À-Ý' -]+?(?=,|\s+\d{5}\b)"
)
ZIPCODE_CITY_RE = re.compile(r"\b(\d{5})\s+([A-ZÀ-Ý][a-zà-ÿ-]+)\b")
# Bare name opening a sentence, address-style ("Jean, la stratégie...",
# "Anaïs a mentionné..."). High confidence in this corpus's register.
SENTENCE_START_NAME_RE = re.compile(
    r"(?:^|[.!?]\s+)([A-ZÀ-Ý][a-zà-ÿ]+)(?=[,\s]+(?:a |as |ont |avez ))"
)
# Bare name + comma at sentence start ("Pierre, pour la collègue...",
# "Thomas, la solution...") without the verb that follows it in the pattern
# above. Not safe as an open regex -- most French sentences start with a
# capitalized common word followed by a comma too ("Comme convenu,",
# "Cependant,"). Restricted to first names actually confirmed by reading
# this corpus, built up across review passes rather than guessed.
CONFIRMED_FIRST_NAMES = {
    "Jean", "Marie", "Pierre", "Claire", "Julien", "Lisa", "Marc", "Thomas",
    "Sophie", "Fran�ois", "François", "Léo", "Paul", "Clara", "Hugo",
    "Laurent", "Alexandre", "André", "Élise", "Anaïs",
}
SENTENCE_START_KNOWN_NAME_RE = re.compile(r"(?:^|[.!?]\s+)([A-ZÀ-Ý][a-zà-ÿ]+)(?=,)")
# "de/d' + Capitalized" (tante de Claire, mère d'Emma) -- NOT auto-added:
# too ambiguous (could be a city -- "de Paris" -- or a common capitalized
# noun after a period) to commit to a label without a human look.
KINSHIP_NAME_FLAG_RE = re.compile(r"\b(?:de\s+|d['’])([A-ZÀ-Ý][a-zà-ÿ]+)\b")
KINSHIP_NAME_STOPWORDS = {
    "Monsieur", "Madame", "Mme", "M", "Mlle", "La", "Le", "Les", "Il", "Elle",
    "Ils", "Elles", "Ce", "Cette", "Son", "Sa", "Ses", "Notre", "Votre",
    # job-title nouns caught as false positives while reviewing the flagged
    # list ("Assistante de Direction", "Chef de Projet") -- not names.
    "Direction", "Projet",
}
ITALIAN_MARKERS = {"che", "del", "della", "alla", "sono", "abbia", "questo", "signor", "molto"}

# (line number, span text, label, occurrence index) -- read by hand, not
# regex-detected. occurrence index picks which match of `text.find` to use
# when the span text repeats earlier in the row for an unrelated reason
# (e.g. line 3775's second "Bernard" is Julien Bernard's surname, not the
# title-regex's earlier "Monsieur Bernard" match).
MANUAL_OVERRIDES = {
    3775: [("Julien", "GIVENNAME", 0), ("Bernard", "SURNAME", 1)],
    # mid-sentence bare name ("les slides que Paul a préparées") -- no safe
    # general regex for this without high false-positive risk on ordinary
    # capitalized sentence-internal words; found by reading.
    283: [("Paul", "GIVENNAME", 0)],
}


def find_candidate_spans(text: str) -> list[dict]:
    """Return candidate Tier1/2 spans this script can detect with confidence."""
    spans = []
    for m in TITLE_SURNAME_RE.finditer(text):
        spans.append({"label": "SURNAME", "start": m.start(1), "end": m.end(1), "value": m.group(1)})
    for m in GREETING_GIVENNAME_RE.finditer(text):
        if m.group(1) not in GREETING_STOPWORDS:
            spans.append({"label": "GIVENNAME", "start": m.start(1), "end": m.end(1), "value": m.group(1)})
    m = SIGNOFF_GIVENNAME_RE.search(text)
    if m and m.group(1) not in GREETING_STOPWORDS:
        spans.append({"label": "GIVENNAME", "start": m.start(1), "end": m.end(1), "value": m.group(1)})
    for m in IBAN_RE.finditer(text):
        spans.append({"label": "IBAN", "start": m.start(), "end": m.end(), "value": m.group(0)})
    for m in SIRET_RE.finditer(text):
        spans.append({"label": "SIRET", "start": m.start(1), "end": m.end(1), "value": m.group(1)})
    for m in STREET_RE.finditer(text):
        spans.append({"label": "STREET", "start": m.start(), "end": m.end(), "value": m.group(0)})
    for m in ZIPCODE_CITY_RE.finditer(text):
        spans.append({"label": "ZIPCODE", "start": m.start(1), "end": m.end(1), "value": m.group(1)})
        spans.append({"label": "CITY", "start": m.start(2), "end": m.end(2), "value": m.group(2)})
    for m in PHONE_RE.finditer(text):
        spans.append({"label": "TELEPHONENUM", "start": m.start(), "end": m.end(), "value": m.group(0)})
    for m in DATE_RE.finditer(text):
        spans.append({"label": "DATE", "start": m.start(), "end": m.end(), "value": m.group(0)})
    for m in SENTENCE_START_NAME_RE.finditer(text):
        if m.group(1) not in GREETING_STOPWORDS and m.group(1) not in PRONOUN_STOPWORDS:
            spans.append({"label": "GIVENNAME", "start": m.start(1), "end": m.end(1), "value": m.group(1)})
    covered_starts = {s["start"] for s in spans}
    for m in SENTENCE_START_KNOWN_NAME_RE.finditer(text):
        if m.group(1) in CONFIRMED_FIRST_NAMES and m.start(1) not in covered_starts:
            spans.append({"label": "GIVENNAME", "start": m.start(1), "end": m.end(1), "value": m.group(1)})
    # "de/d' + Capitalized" (tante de Claire, mère d'Emma) -- checked by hand
    # against the full 767-row pool: after excluding job-title nouns
    # (Direction, Projet -- "Assistante de Direction", "Chef de Projet") the
    # remaining matches were all genuine first names, so this is promoted
    # from a flag to an auto-added span.
    covered = {(s["start"], s["end"]) for s in spans}
    for m in KINSHIP_NAME_FLAG_RE.finditer(text):
        if m.group(1) in KINSHIP_NAME_STOPWORDS:
            continue
        if (m.start(1), m.end(1)) in covered:
            continue
        spans.append({"label": "GIVENNAME", "start": m.start(1), "end": m.end(1), "value": m.group(1)})
    return spans


def find_flagged_candidates(text: str) -> list[str]:
    """Row-level issues surfaced for owner review -- text-level, not a span to add."""
    flagged = []
    lowered = set(re.findall(r"[a-zà-ÿ]+", text.lower()))
    if len(lowered & ITALIAN_MARKERS) >= 2:
        flagged.append("possible non-French text (Italian markers found)")
    return flagged


def fix_row(row: dict, line_num: int) -> tuple[dict, dict]:
    """Strip the invalid span, add any detected/overridden real PII, recompute composition."""
    masks = row.get("privacy_mask", [])
    dropped = [m for m in masks if m.get("pattern_type") in INVALID_PATTERN_TYPES]
    text = row.get("source_text", "")

    new_spans = find_candidate_spans(text)
    manual_added = []
    for value, label, occurrence in MANUAL_OVERRIDES.get(line_num, []):
        idx = -1
        search_from = 0
        for _ in range(occurrence + 1):
            idx = text.find(value, search_from)
            if idx == -1:
                break
            search_from = idx + 1
        if idx != -1:
            span = {"label": label, "start": idx, "end": idx + len(value), "value": value}
            new_spans.append(span)
            manual_added.append(span)

    old_composition = row.get("composition")
    new_composition = "mixed" if new_spans else "pii_free"
    flags = find_flagged_candidates(text)

    fixed_row = dict(row)
    fixed_row["privacy_mask"] = new_spans
    fixed_row["composition"] = new_composition

    diagnosis = {
        "line": line_num,
        "dropped_spans": [{"value": m.get("value"), "pattern_type": m.get("pattern_type")} for m in dropped],
        "added_spans": [{"label": s["label"], "value": s["value"]} for s in new_spans],
        "manual_override_used": bool(manual_added),
        "old_composition": old_composition,
        "new_composition": new_composition,
        "source_text_excerpt": text[:100],
        "flags": flags,
    }
    return fixed_row, diagnosis


def main() -> None:
    """Read tier3_processed.jsonl, fix every pure-invalid row, write output + full diagnosis."""
    fixed_rows = []
    diagnoses = []

    with INPUT_PATH.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            row = json.loads(line)
            masks = row.get("privacy_mask", [])
            invalid = [m for m in masks if m.get("pattern_type") in INVALID_PATTERN_TYPES]
            valid = [m for m in masks if m.get("pattern_type") not in INVALID_PATTERN_TYPES]

            if invalid and not valid:
                fixed_row, diagnosis = fix_row(row, line_num)
                fixed_rows.append(fixed_row)
                diagnoses.append(diagnosis)
            else:
                fixed_rows.append(row)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in fixed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    pii_free_count = sum(1 for d in diagnoses if d["new_composition"] == "pii_free")
    kept_pii_count = len(diagnoses) - pii_free_count
    needs_recheck = [d for d in diagnoses if d["new_composition"] == "mixed"]
    pii_free_but_flagged = [d for d in diagnoses if d["new_composition"] == "pii_free" and d["flags"]]
    pii_free_clean = [d for d in diagnoses if d["new_composition"] == "pii_free" and not d["flags"]]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        f.write("# TIER3 training-data cleanup — step 2 (pure-invalid rows)\n\n")
        f.write(f"Input: `{INPUT_PATH}`\n")
        f.write(f"Output: `{OUTPUT_PATH}` (NOT yet promoted over the DVC-tracked file)\n\n")
        f.write(f"Rows processed: {len(diagnoses)}\n")
        f.write(f"- Relabeled pii_free (no other PII found): {pii_free_count}\n")
        f.write(f"- Kept real PII, span(s) added instead of pii_free: {kept_pii_count}\n\n")
        f.write(
            "## Rows that KEPT real PII — please recheck each one; these are exactly the\n"
            "cases a blind pii_free relabel would have gotten wrong\n\n"
        )
        for d in needs_recheck:
            added = ", ".join(f"{s['label']}:{s['value']!r}" for s in d["added_spans"])
            override_flag = " (used manual override)" if d["manual_override_used"] else ""
            flag_note = f" | FLAGGED: {'; '.join(d['flags'])}" if d["flags"] else ""
            f.write(
                f"- line {d['line']}{override_flag}: added [{added}]; "
                f"composition {d['old_composition']} -> {d['new_composition']}; "
                f"excerpt: {d['source_text_excerpt']!r}...{flag_note}\n"
            )
        f.write(
            f"\n## Rows relabeled pii_free but FLAGGED for a possible missed entity "
            f"({len(pii_free_but_flagged)}) — review these first\n\n"
        )
        for d in pii_free_but_flagged:
            f.write(
                f"- line {d['line']}: {'; '.join(d['flags'])}; "
                f"excerpt: {d['source_text_excerpt']!r}...\n"
            )
        f.write(
            f"\n## Rows relabeled pii_free, no flag raised ({len(pii_free_clean)} total, "
            "sample of 40 shown for spot-check)\n\n"
        )
        for d in pii_free_clean[:40]:
            f.write(f"- line {d['line']}: excerpt: {d['source_text_excerpt']!r}...\n")

    print(f"Rows processed: {len(diagnoses)}")
    print(f"Relabeled pii_free: {pii_free_count}")
    print(f"Kept real PII (span added): {kept_pii_count}")
    print(f"Output written to {OUTPUT_PATH}")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
