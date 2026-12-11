"""Download/generate 3 public sample policy & contract PDFs into data/sample_docs/.

Documents produced:
1. employee-handbook.pdf     - Comprehensive sample company employee handbook (multi-page)
2. apache-2.0-license.pdf    - Official Apache License, Version 2.0 (downloaded with offline fallback)
3. public-privacy-policy.pdf - Public GDPR/CCPA-aligned SaaS privacy policy (multi-page)

Usage:
    python data/generate_samples.py
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Iterable
import urllib.request

import pymupdf  # PyMuPDF

SAMPLE_DOCS_DIR = Path(__file__).resolve().parent / "sample_docs"
APACHE_URL = "https://www.apache.org/licenses/LICENSE-2.0.txt"

# Official canonical Apache-2.0 license text (used as fallback if offline)
APACHE_2_FALLBACK = """Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/

TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

1. Definitions.

"License" shall mean the terms and conditions for use, reproduction, and distribution as defined by Sections 1 through 9 of this document.

"Licensor" shall mean the copyright owner or entity authorized by the copyright owner that is granting the License.

"Legal Entity" shall mean the union of the acting entity and all other entities that control, are controlled by, or are under common control with that entity. For the purposes of this definition, "control" means (i) the power, direct or indirect, to cause the direction or management of such entity, whether by contract or otherwise, or (ii) ownership of fifty percent (50%) or more of the outstanding shares, or (iii) beneficial ownership of such entity.

"You" (or "Your") shall mean an individual or Legal Entity exercising permissions granted by this License.

"Source" form shall mean the preferred form for making modifications, including but not limited to software source code, documentation source, and configuration files.

"Object" form shall mean any form resulting from mechanical transformation or translation of a Source form, including but not limited to compiled object code, generated documentation, and conversions to other media types.

"Work" shall mean the work of authorship, whether in Source or Object form, made available under the License, as indicated by a copyright notice that is included in or attached to the work.

"Derivative Works" shall mean any work, whether in Source or Object form, that is based on (or derived from) the Work and for which the editorial revisions, annotations, elaborations, or other modifications represent, as a whole, an original work of authorship. For the purposes of this License, Derivative Works shall not include works that remain separable from, or merely link (or bind by name) to the interfaces of, the Work and Derivative Works thereof.

"Contribution" shall mean any work of authorship, including the original version of the Work and any modifications or additions to that Work or Derivative Works thereof, that is intentionally submitted to Licensor for inclusion in the Work by the copyright owner or by an individual or Legal Entity authorized to submit on behalf of the copyright owner.

"Contributor" shall mean Licensor and any individual or Legal Entity on behalf of whom a Contribution has been received by Licensor and subsequently incorporated within the Work.

2. Grant of Copyright License. Subject to the terms and conditions of this License, each Contributor hereby grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright license to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works in Source or Object form.

3. Grant of Patent License. Subject to the terms and conditions of this License, each Contributor hereby grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable (except as stated in this section) patent license to make, have made, use, offer to sell, sell, import, and otherwise transfer the Work, where such license applies only to those patent claims licensable by such Contributor that are necessarily infringed by their Contribution(s) alone or by combination of their Contribution(s) with the Work to which such Contribution(s) was submitted. If You institute patent litigation against any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the Work or a Contribution incorporated within the Work constitutes direct or contributory patent infringement, then any patent licenses granted to You under this License for that Work shall terminate as of the date such litigation is filed.

4. Redistribution. You may reproduce and distribute copies of the Work or Derivative Works thereof in any medium, with or without modifications, and in Source or Object form, provided that You meet the following conditions:
(a) You must give any other recipients of the Work or Derivative Works a copy of this License; and
(b) You must cause any modified files to carry prominent notices stating that You changed the files; and
(c) You must retain, in the Source form of any Derivative Works that You distribute, all copyright, patent, trademark, and attribution notices from the Source form of the Work, excluding those notices that do not pertain to any part of the Derivative Works; and
(d) If the Work includes a "NOTICE" text file as part of its distribution, then any Derivative Works that You distribute must include a readable copy of the attribution notices contained within such NOTICE file, excluding those notices that do not pertain to any part of the Derivative Works, in at least one of the following places: within a NOTICE text file distributed as part of the Derivative Works; within the Source form or documentation, if provided along with the Derivative Works; or, within a display generated by the Derivative Works, if and wherever such third-party notices normally appear.

5. Submission of Contributions. Unless You explicitly state otherwise, any Contribution intentionally submitted for inclusion in the Work by You to the Licensor shall be under the terms and conditions of this License, without any additional terms or conditions. Notwithstanding the above, nothing herein shall supersede or modify the terms of any separate license agreement you may have executed with Licensor regarding such Contributions.

6. Trademarks. This License does not grant permission to use the trade names, trademarks, service marks, or product names of the Licensor, except as required for reasonable and customary use in describing the origin of the Work and reproducing the content of the NOTICE file.

7. Disclaimer of Warranty. Unless required by applicable law or agreed to in writing, Licensor provides the Work (and each Contributor provides its Contributions) on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied, including, without limitation, any warranties or conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE. You are solely responsible for determining the appropriateness of using or redistributing the Work and assume any risks associated with Your exercise of permissions under this License.

8. Limitation of Liability. In no event and under no legal theory, whether in tort (including negligence), contract, or otherwise, unless required by applicable law (such as deliberate and grossly negligent acts) or agreed to in writing, shall any Contributor be liable to You for damages, including any direct, indirect, special, incidental, or consequential damages of any character arising as a result of this License or out of the use or inability to use the Work (including but not limited to damages for loss of goodwill, work stoppage, computer failure or malfunction, or any and all other commercial damages or losses), even if such Contributor has been advised of the possibility of such damages.

9. Accepting Warranty or Additional Liability. While redistributing the Work or Derivative Works thereof, You may choose to offer, and charge a fee for, acceptance of support, warranty, indemnity, or other liability obligations and/or rights consistent with this License. However, in accepting such obligations, You may act only on Your own behalf and on Your sole responsibility, not on behalf of any other Contributor, and only if You agree to indemnify, defend, and hold each Contributor harmless for any liability incurred by, or claims asserted against, such Contributor by reason of your acceptance of any such warranty or additional liability.

END OF TERMS AND CONDITIONS
"""


EMPLOYEE_HANDBOOK_PAGES: list[tuple[str, list[str]]] = [
    (
        "Section 1. Welcome & Employment Basics",
        [
            "Acme Cloud Systems Employee Handbook (Effective January 2026).",
            "1.1 Purpose of This Handbook: This Employee Handbook outlines the workplace policies, benefits, leave entitlements, and standards of conduct for all full-time and part-time employees at Acme Cloud Systems. Employment at Acme Cloud Systems is at-will unless otherwise specified in a written executive agreement.",
            "1.2 Equal Employment Opportunity: Acme Cloud Systems provides equal employment opportunities to all employees and applicants without regard to race, color, religion, gender, national origin, age, disability, veteran status, or sexual orientation.",
            "1.3 Onboarding & Probationary Period: All new hires complete a 90-day onboarding and orientation period starting on their hire date. During this period, managers conduct formal check-ins at Day 30, Day 60, and Day 90 to review role expectations and training progress.",
        ],
    ),
    (
        "Section 2. Working Hours, Remote Work & Holidays",
        [
            "2.1 Standard Working Hours: Standard full-time working hours are 40 hours per week, Monday through Friday, with core collaboration hours between 10:00 AM and 3:00 PM in the employee's local time zone.",
            "2.2 Hybrid & Remote Work Policy: Eligible roles operate in a hybrid model requiring at least two in-office collaboration days per week (Tuesdays and Wednesdays). Fully remote employees may work from any approved jurisdiction with reliable broadband internet and must maintain secure VPN access when handling internal systems.",
            "2.3 Home Office Equipment Stipend: Upon joining, full-time employees receive a one-time home office setup stipend of $750 USD to purchase an ergonomic chair, external monitor, or desk accessories. Receipts must be submitted in the expense portal within 60 days of the hire date.",
            "2.4 Paid Company Holidays: The company observes 11 paid public holidays per calendar year, including New Year's Day, Memorial Day, Independence Day, Labor Day, Thanksgiving Day, the day after Thanksgiving, and Christmas Day, plus two floating cultural holidays selected by the employee.",
        ],
    ),
    (
        "Section 3. Compensation, Payroll & Expense Reimbursement",
        [
            "3.1 Payroll Schedule: Employees are paid bi-weekly on every second Friday via direct deposit. Pay stubs and tax withholding statements are accessible in the HR self-service portal.",
            "3.2 Overtime Policy: Non-exempt employees receive overtime pay at 1.5 times their regular hourly rate for hours worked beyond 40 hours in a workweek, provided overtime was pre-approved in writing by their direct manager.",
            "3.3 Travel & Expense Reimbursement: Approved business travel, lodging, and client meals are reimbursed at actual cost upon submission of itemized receipts within 30 calendar days of travel completion. Meal reimbursement during domestic business travel is capped at $75 USD per day.",
            "3.4 Learning & Development Budget: Full-time employees are eligible for up to $1,500 USD per calendar year toward job-related courses, certifications, technical books, or conference attendance with prior manager approval.",
        ],
    ),
    (
        "Section 4. Paid Leave, Sick Leave & Parental Leave",
        [
            "4.1 Annual Paid Time Off (PTO): Full-time employees receive 20 days of paid annual leave (PTO) per year, accrued monthly from the first day of employment. Employees with five or more years of continuous service receive 25 days of paid annual leave per year.",
            "4.2 New Hire Paid Leave Accrual: New hires begin accruing paid leave from their first day of employment at a rate of 1.67 days per month (20 days annually) and may use accrued PTO immediately after completing their first 30 days of employment. Unused PTO of up to 5 days may carry over into the next calendar year.",
            "4.3 Paid Sick Leave: Employees receive 10 days of paid sick leave each calendar year for personal illness, medical appointments, or caring for an immediate family member. A physician's note is required only for sick leave absences exceeding 3 consecutive business days.",
            "4.4 Parental Leave: Eligible full-time employees who have completed at least 6 months of service receive 16 weeks of 100% paid parental leave following the birth, adoption, or foster placement of a child. Parental leave may be taken continuously or in two blocks within 12 months of the qualifying event.",
            "4.5 Bereavement & Jury Duty Leave: Employees are granted up to 5 days of paid bereavement leave in the event of the death of an immediate family member, and paid leave for mandatory jury duty service.",
        ],
    ),
    (
        "Section 5. Code of Conduct, Security & Confidentiality",
        [
            "5.1 Data Protection & Acceptable Use: Company laptops, email accounts, and cloud repositories are provided for authorized business use. Employees must enable multi-factor authentication (MFA) on all corporate accounts and lock workstations whenever unattended.",
            "5.2 Confidentiality & Non-Disclosure: During and after employment, employees must safeguard confidential business information, customer personal data, source code, and unreleased product roadmaps. Confidential files must never be uploaded to unapproved personal cloud drives or public AI tools.",
            "5.3 Conflict of Interest: Employees must disclose any outside consulting, board membership, or financial interest in a competitor, supplier, or customer to the Legal and Compliance team before engaging in such activity.",
            "5.4 Reporting Concerns: Suspected violations of company policy, harassment, or security incidents should be reported immediately to People Operations or via the anonymous Ethics Hotline.",
        ],
    ),
    (
        "Section 6. Performance Reviews & Separation of Employment",
        [
            "6.1 Performance Reviews: Formal performance evaluations occur twice per year in June and December. Written feedback covers goal attainment, technical execution, and cross-functional collaboration.",
            "6.2 Voluntary Resignation: Employees who choose to resign are requested to provide at least 2 weeks of written notice to their manager and People Operations to ensure a smooth transition.",
            "6.3 Return of Company Property: Upon separation of employment for any reason, all company-issued hardware, access badges, corporate credit cards, and physical documents must be returned on or before the final day of work. Accrued but unused PTO is paid out in the final paycheck where required by applicable state law.",
        ],
    ),
]


PRIVACY_POLICY_PAGES: list[tuple[str, list[str]]] = [
    (
        "1. Overview & Personal Data We Collect",
        [
            "Northstar Analytics Inc. Public Privacy Policy (Last Updated: February 15, 2026).",
            "1.1 Scope: This Privacy Policy explains how Northstar Analytics Inc. ('Northstar', 'we', 'us') collects, uses, stores, and protects personal information when you visit our website, create an account, or use our cloud analytics services.",
            "1.2 Information You Provide Directly: When you register for an account or contact support, we collect your full name, business email address, company name, job title, billing address, and payment method metadata processed through our PCI-DSS compliant payment processor. We do not store raw credit card numbers on Northstar servers.",
            "1.3 Information Collected Automatically: When you access the platform, our servers automatically record log data including IP address, browser type, operating system, referring URLs, timestamps, and diagnostic crash telemetry.",
        ],
    ),
    (
        "2. How We Use Information & Legal Bases (GDPR)",
        [
            "2.1 Service Delivery & Contractual Necessity: We process account and workspace data to authenticate users, deliver analytics dashboards, process subscription billing, and provide technical support.",
            "2.2 Security, Fraud Prevention & Legitimate Interests: We analyze access logs and telemetry to detect unauthorized login attempts, mitigate denial-of-service attacks, and maintain service reliability.",
            "2.3 Legal Compliance: We may retain and disclose billing records or user information when strictly required by applicable tax, accounting, or law enforcement obligations.",
            "2.4 No Sale of Personal Information: Northstar does not sell your personal information to third parties, data brokers, or advertising networks, nor do we share customer workspace data to train third-party foundational AI models.",
        ],
    ),
    (
        "3. Cookies, Data Retention & Sub-Processors",
        [
            "3.1 Cookies and Tracking Technologies: We use strictly necessary session cookies for authentication and CSRF protection, as well as optional preference cookies. Users can disable non-essential cookies at any time via the Cookie Settings banner.",
            "3.2 Data Retention Periods: Active account records are retained for as long as your subscription remains active. Following account deletion, customer workspace data is permanently purged from primary databases within 30 calendar days, and encrypted backups expire automatically within 90 days. Financial invoices are retained for 7 years to comply with statutory audit rules.",
            "3.3 Authorized Sub-Processors: We engage vetted cloud infrastructure, email delivery, and payment sub-processors bound by written Data Processing Agreements (DPAs) and Standard Contractual Clauses (SCCs) for any international transfers outside the European Economic Area (EEA) or the United Kingdom.",
        ],
    ),
    (
        "4. Security Measures, Breach Notification & User Rights",
        [
            "4.1 Technical & Organizational Safeguards: All data in transit is encrypted using TLS 1.3, and all data at rest is encrypted using AES-256. Production environments undergo annual SOC 2 Type II audits and semi-annual independent penetration testing.",
            "4.2 Security Incident Notification: In the event of a confirmed personal data breach affecting customer records, Northstar will notify affected customers and relevant supervisory authorities without undue delay and no later than 72 hours after becoming aware of the breach.",
            "4.3 Your Privacy Rights (GDPR & CCPA): Depending on your jurisdiction, you have the right to access a copy of your personal data, request correction of inaccurate data, request erasure ('right to be forgotten'), restrict or object to processing, and request portable export of your data in JSON or CSV format.",
            "4.4 Exercising Your Rights & DPO Contact: To submit a privacy request or contact our Data Protection Officer, email privacy@northstaranalytics.example or write to Data Protection Officer, Northstar Analytics Inc., 450 Market Street, Suite 800, San Francisco, CA 94105. Verified requests are fulfilled within 30 calendar days.",
        ],
    ),
]


def fetch_apache_license_text() -> str:
    """Download official Apache-2.0 text from apache.org, falling back to local copy if offline."""
    try:
        req = urllib.request.Request(
            APACHE_URL,
            headers={"User-Agent": "Policy-QA-Sample-Downloader/1.0"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            text = resp.read().decode("utf-8", errors="replace").strip()
        if "Apache License" in text and "Version 2.0" in text:
            print(f"[download] Fetched official Apache-2.0 text from {APACHE_URL}")
            return text
    except Exception as exc:
        print(f"[download] Offline or fetch error ({exc}); using bundled canonical Apache-2.0 text.")
    return APACHE_2_FALLBACK.strip()


def write_paginated_pdf(
    output_path: Path,
    title: str,
    subtitle: str,
    sections: Iterable[tuple[str, list[str]]],
) -> int:
    """Render structured sections into a clean multi-page PDF with headers and page numbers."""
    doc = pymupdf.open()
    page_width, page_height = 612, 792  # US Letter
    margin_x = 54
    top_y = 64
    bottom_limit = 732
    usable_width = page_width - 2 * margin_x

    def new_page() -> tuple[pymupdf.Page, float]:
        p = doc.new_page(width=page_width, height=page_height)
        # Header bar
        p.insert_text(
            pymupdf.Point(margin_x, 34),
            f"{title}  |  {subtitle}",
            fontsize=8.5,
            fontname="helv",
            color=(0.38, 0.42, 0.48),
        )
        p.draw_line(pymupdf.Point(margin_x, 42), pymupdf.Point(page_width - margin_x, 42), color=(0.85, 0.87, 0.90), width=0.7)
        return p, top_y

    def add_footer(p: pymupdf.Page, page_num: int, total_pages: int) -> None:
        p.draw_line(pymupdf.Point(margin_x, 748), pymupdf.Point(page_width - margin_x, 748), color=(0.85, 0.87, 0.90), width=0.7)
        p.insert_text(
            pymupdf.Point(margin_x, 764),
            f"Page {page_num} of {total_pages}",
            fontsize=8.5,
            fontname="helv",
            color=(0.38, 0.42, 0.48),
        )

    page, y = new_page()
    # Cover title on page 1
    page.insert_text(pymupdf.Point(margin_x, y + 6), title, fontsize=18, fontname="hebo", color=(0.09, 0.14, 0.24))
    y += 26
    page.insert_text(pymupdf.Point(margin_x, y), subtitle, fontsize=10.5, fontname="helv", color=(0.32, 0.37, 0.45))
    y += 24

    for heading, paragraphs in sections:
        if y > bottom_limit - 70:
            page, y = new_page()

        # Section heading
        page.insert_text(pymupdf.Point(margin_x, y), heading, fontsize=12.5, fontname="hebo", color=(0.11, 0.23, 0.44))
        y += 18

        for para in paragraphs:
            wrapped_lines = textwrap.wrap(para, width=88)
            line_height = 14.5
            needed = len(wrapped_lines) * line_height + 8
            if y + min(needed, 45) > bottom_limit:
                page, y = new_page()
            for line in wrapped_lines:
                if y > bottom_limit:
                    page, y = new_page()
                page.insert_text(pymupdf.Point(margin_x, y), line, fontsize=10.2, fontname="helv", color=(0.14, 0.16, 0.20))
                y += line_height
            y += 7

        y += 8

    total = len(doc)
    for idx, p in enumerate(doc, start=1):
        add_footer(p, idx, total)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    doc.close()
    return total


def split_apache_into_sections(raw_text: str) -> list[tuple[str, list[str]]]:
    """Split Apache-2.0 plain text into clean sections for multi-page PDF layout."""
    blocks = [b.strip() for b in raw_text.split("\n\n") if b.strip()]
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Apache License, Version 2.0"
    current_paras: list[str] = []

    for block in blocks:
        first_line = block.splitlines()[0].strip()
        if (
            first_line[:2].isdigit() and first_line[1:2] == "."
        ) or first_line.startswith("TERMS AND CONDITIONS") or first_line.startswith("APPENDIX:"):
            if current_paras:
                sections.append((current_heading, current_paras))
            current_heading = first_line
            rest = "\n".join(block.splitlines()[1:]).strip()
            current_paras = [rest] if rest else []
        else:
            normalized = " ".join(line.strip() for line in block.splitlines())
            current_paras.append(normalized)

    if current_paras:
        sections.append((current_heading, current_paras))
    return sections


def main() -> None:
    SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)

    handbook_pages = write_paginated_pdf(
        SAMPLE_DOCS_DIR / "employee-handbook.pdf",
        title="Acme Cloud Systems - Employee Handbook",
        subtitle="HR Policy Reference | Effective January 2026",
        sections=EMPLOYEE_HANDBOOK_PAGES,
    )
    print(f"[generated] employee-handbook.pdf ({handbook_pages} pages)")

    apache_text = fetch_apache_license_text()
    apache_sections = split_apache_into_sections(apache_text)
    apache_pages = write_paginated_pdf(
        SAMPLE_DOCS_DIR / "apache-2.0-license.pdf",
        title="Apache License, Version 2.0",
        subtitle="Open Source Initiative Approved License",
        sections=apache_sections,
    )
    print(f"[generated] apache-2.0-license.pdf ({apache_pages} pages)")

    privacy_pages = write_paginated_pdf(
        SAMPLE_DOCS_DIR / "public-privacy-policy.pdf",
        title="Northstar Analytics Inc. - Public Privacy Policy",
        subtitle="GDPR & CCPA Compliance Notice | Updated February 2026",
        sections=PRIVACY_POLICY_PAGES,
    )
    print(f"[generated] public-privacy-policy.pdf ({privacy_pages} pages)")


if __name__ == "__main__":
    main()
