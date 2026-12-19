"""Generate the synthetic policy and procedure PDFs used by Document RAG.

All wording is fictional and written for this classroom project. Run:
    python scripts/generate_policy_pdfs.py
Outputs go to data/policies/. The generated PDFs are committed so the cloud app needs no build step.
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "policies"

DOCS: dict[str, dict] = {
    "home_shield_property_policy.pdf": {
        "title": "Home Shield Property Insurance - Policy Wording (v3.2)",
        "subtitle": "Applies to property policies POL-201, POL-203, POL-205 and POL-207. Fictional insurer: Suraksha General.",
        "pages": [
            [("Section 1 - Definitions",
              "1.1 'Accidental water damage' means sudden and unforeseen escape of water from a fixed water "
              "tank, apparatus or pipe, including a burst pipe, overflowing tank or a broken rainwater down-pipe, "
              "that causes physical damage to the insured building or contents. "
              "1.2 'Gradual seepage' means water that penetrates walls, floors or ceilings slowly over a period "
              "of weeks or months, including damp caused by poor maintenance. "
              "1.3 'Flood' means inundation of the premises by surface water, overflowing rivers, drains or "
              "storm water from outside the building."),
             ("Section 2 - What is covered",
              "2.1 Accidental water damage: The insurer will pay for repair or replacement of the building and "
              "contents damaged by accidental water damage, up to the coverage limit shown in the schedule, "
              "less the deductible. 2.2 Cost of tracing the leak and making good the damage caused by the "
              "search is covered up to INR 25,000 per claim. 2.3 Fire, lightning and short-circuit damage to "
              "the building and contents is covered. 2.4 Theft following forcible and violent entry is covered "
              "when a police report (FIR) is filed within 48 hours.")],
            [("Section 3 - Exclusions",
              "3.1 Gradual seepage, damp, rot or mould is not covered, even if later discovered after an "
              "accidental water damage event. Only the sudden portion of the loss is payable. 3.2 Flood damage "
              "is excluded unless the Natural Catastrophe and Flood Endorsement is attached to the policy. "
              "3.3 Losses arising from commercial or business activity at a residential premises are excluded. "
              "3.4 Any loss occurring before the policy start date or after the policy end date is not covered. "
              "3.5 Wear and tear and the cost of repairing the faulty pipe or appliance itself are excluded."),
             ("Section 4 - Claims conditions",
              "4.1 The insured must notify the insurer within 7 days of discovering the damage. 4.2 The insured "
              "must provide photographs, repair invoices and, for water damage, evidence of the source of the "
              "water such as a plumber's report or photographs of the burst pipe or down-pipe. 4.3 Where both "
              "sudden water damage and gradual seepage are present, the surveyor must apportion the loss "
              "between the covered and excluded causes. 4.4 A deductible of the amount shown in the schedule "
              "applies to every claim.")],
        ],
    },
    "motor_comprehensive_policy.pdf": {
        "title": "Motor Comprehensive Insurance - Policy Wording (v2.0)",
        "subtitle": "Applies to motor policies POL-202, POL-204, POL-206 and POL-208. Fictional insurer: Suraksha General.",
        "pages": [
            [("Section 1 - Own damage cover",
              "1.1 The insurer will pay for loss of or damage to the insured vehicle caused by accidental "
              "collision, fire, explosion, theft, riot, flood, storm, cyclone or landslide. 1.2 Theft is covered "
              "only when an FIR is lodged promptly and all original keys are surrendered to the insurer. "
              "1.3 Flood damage to the vehicle body and interior is covered under own damage."),
             ("Section 2 - Engine protection",
              "2.1 Consequential damage to the engine caused by water ingression (hydrostatic lock) is NOT "
              "covered when the driver attempts to start or restart the engine after the vehicle has been in "
              "water, unless the Engine Protect add-on is purchased. 2.2 Towing to the nearest authorised "
              "garage is covered up to INR 3,000.")],
            [("Section 3 - Exclusions",
              "3.1 Driving without a valid driving licence or under the influence of alcohol. 3.2 Any loss when "
              "the policy has lapsed for non-payment of premium. 3.3 Mechanical or electrical breakdown not "
              "caused by an insured event. 3.4 Use of the vehicle for hire or reward unless declared."),
             ("Section 4 - Claims procedure",
              "4.1 Notify the insurer within 48 hours of the incident. 4.2 Submit the claim form, driving "
              "licence, registration certificate, police report where applicable, and repair estimate. "
              "4.3 A surveyor will inspect losses above INR 50,000 before repairs are authorised.")],
        ],
    },
    "nat_cat_flood_endorsement.pdf": {
        "title": "Natural Catastrophe and Flood Endorsement (END-NC-07)",
        "subtitle": "Attached to POL-201 and POL-205 only. Fictional insurer: Suraksha General.",
        "pages": [
            [("Clause 1 - Extension of cover",
              "1.1 This endorsement extends the property policy to cover flood, inundation, storm, cyclone and "
              "tempest damage to the building and contents. 1.2 A separate flood deductible of 5% of the claim "
              "amount, subject to a minimum of INR 10,000, applies instead of the standard deductible."),
             ("Clause 2 - Conditions",
              "2.1 A second flood claim at the same premises within 60 days requires a mandatory surveyor "
              "re-inspection before any payment. 2.2 The insured must take reasonable steps to prevent further "
              "damage, such as moving contents to a higher floor when a flood warning is issued. "
              "2.3 The insurer may request publicly available weather or rainfall records for the incident date "
              "and location to corroborate the event. 2.4 Gradual seepage remains excluded under this "
              "endorsement.")],
        ],
    },
    "claims_investigation_procedure.pdf": {
        "title": "Claims Investigation Standard Operating Procedure (SOP-CI-04)",
        "subtitle": "Internal guidance for claim analysts. Fictional insurer: Suraksha General.",
        "pages": [
            [("Step 1 - Coverage check",
              "Confirm the policy was active on the incident date, the peril is covered by the wording or an "
              "endorsement, and no exclusion applies. Record the exact clause relied on."),
             ("Step 2 - Evidence checklist",
              "Water damage: photographs of the source, plumber report, repair invoice. Flood: photographs, "
              "surveyor report, and public weather or rainfall evidence for the date and location. Theft: FIR "
              "and, for vehicles, all original keys. Fire: fire brigade report. Missing evidence must be listed "
              "and requested before a recommendation is made."),
             ("Step 3 - Red flags",
              "Repeat claims at the same premises within 60 days; claim filed close to policy start or expiry; "
              "inconsistent description of cause; signs of pre-existing damage such as old seepage; only one "
              "key submitted for a stolen vehicle.")],
            [("Step 4 - Human review",
              "The analyst assistant provides decision support only. It must never approve or reject a claim. "
              "Every recommendation, and any case with red flags or insufficient evidence, must be referred to a "
              "senior claims handler for human review. Claims above INR 2,00,000 always require human sign-off."),
             ("Step 5 - Similar claims comparison",
              "Compare the claim with historical claims of the same incident type and city, noting approved "
              "amounts and reasons for any rejection, to check consistency of treatment.")],
        ],
    },
}


def build(out: Path = OUT) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.5, leading=15)
    written = []
    for filename, spec in DOCS.items():
        path = out / filename
        doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                                topMargin=2 * cm, bottomMargin=2 * cm, title=spec["title"],
                                author="Synthetic data - classroom project")
        story = [Paragraph(spec["title"], styles["Title"]), Paragraph(spec["subtitle"], styles["Italic"]),
                 Spacer(1, 12)]
        for i, page in enumerate(spec["pages"]):
            if i:
                story.append(PageBreak())
            for heading, text in page:
                story += [Paragraph(heading, styles["Heading2"]), Paragraph(text, body), Spacer(1, 8)]
        doc.build(story)
        written.append(path)
    return written


if __name__ == "__main__":
    for p in build():
        print("wrote", p)
