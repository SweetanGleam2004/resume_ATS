import io
import re
import math
from datetime import datetime
from typing import Dict, List, Tuple

import streamlit as st
from pdfminer.high_level import extract_text
from PyPDF2 import PdfReader

# -------------------------------
# Scoring knobs (tweak as you like)
# -------------------------------
WEIGHTS = {
    "parseability": 0.20,     # Can ATS read text?
    "contact": 0.10,          # Email, phone, city, LinkedIn/GitHub
    "sections": 0.20,         # Summary, Experience, Education, Skills, Projects, Certs
    "skills": 0.20,           # Recognized skills density
    "experience": 0.12,       # Evidence of roles, dates, impact words, numbers
    "readability": 0.10,      # Pages, line length, bullet presence
    "links": 0.04,            # Working links present
    "ats_unfriendly": 0.04    # Photos, many tables, excessive icons
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6

# A compact, general skills dictionary (extend easily)
HARD_SKILLS = {
    # Software / Data
    "python", "java", "javascript", "typescript", "c++", "c", "golang", "go", "sql", "nosql",
    "react", "node", "node.js", "django", "flask", "spring", "aws", "azure", "gcp", "docker",
    "kubernetes", "k8s", "git", "linux", "html", "css", "sass", "next.js", "vue", "angular",
    "rest", "graphql", "microservices", "ci/cd", "tensorflow", "pytorch", "sklearn",
    "pandas", "numpy", "spark", "hadoop", "airflow", "dbt", "snowflake", "databricks",
    "power bi", "tableau", "excel", "ml", "nlp", "llm", "prompts", "redis", "postgres",
    "mysql", "mongodb", "elasticsearch",
    # Generic / Product / Eng
    "jira", "confluence", "figma", "canva", "salesforce", "shopify", "seo", "sem"
}

SECTION_PATTERNS = {
    "summary": r"\b(summary|objective|profile)\b",
    "experience": r"\b(experience|work history|employment)\b",
    "education": r"\b(education|academics)\b",
    "skills": r"\b(skills|technical skills|core competencies)\b",
    "projects": r"\b(projects|personal projects)\b",
    "certifications": r"\b(certifications|certificates|licenses)\b",
    "achievements": r"\b(achievements|awards|honors)\b"
}

IMPACT_WORDS = {
    "led","owned","built","created","launched","reduced","increased","optimized","designed",
    "improved","delivered","automated","migrated","refactored","achieved","implemented"
}

URL_REGEX = r"https?://\S+"
EMAIL_REGEX = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
PHONE_REGEX = r"(\+?\d{1,3}[-\s]?)?(\(?\d{3,4}\)?[-\s]?)?\d{3,4}[-\s]?\d{4}"
CITY_HINTS = {"india","usa","uk","remote","bangalore","bengaluru","hyderabad","pune","mumbai","delhi","chennai","kolkata"}

def safe_extract(pdf_bytes: bytes) -> Tuple[str, Dict]:
    """Extract text & pdf stats. If text is tiny vs size/pages, likely scanned/non-ATS."""
    meta = {"pages": 0, "file_kb": round(len(pdf_bytes)/1024, 1), "images": 0}
    text = ""
    try:
        # Count pages & images with PyPDF2
        reader = PdfReader(io.BytesIO(pdf_bytes))
        meta["pages"] = len(reader.pages)
        # Rough image count (XObjects)
        img_count = 0
        for p in reader.pages:
            try:
                xobj = p["/Resources"]["/XObject"]
                for obj in xobj:
                    if xobj[obj]["/Subtype"] == "/Image":
                        img_count += 1
            except Exception:
                continue
        meta["images"] = img_count

        # Extract text with pdfminer (best for ATS-parseability)
        text = extract_text(io.BytesIO(pdf_bytes)) or ""
    except Exception:
        pass
    return text, meta

def normalized_tokens(text: str) -> List[str]:
    text = text.lower()
    # Keep letters, numbers, and spaces. Preserve dots in common tokens like node.js via replacement
    text = text.replace("node.js", "node js")
    text = re.sub(r"[^a-z0-9\s\+\#\.\-/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()

def score_parseability(text: str, meta: Dict) -> Tuple[float, List[str]]:
    tips = []
    if not text or len(text.strip()) < 300:
        tips.append("Text extraction is very low—your PDF may be scanned or image-based. Export to PDF from the editor, avoid photos of text.")
        return 0.0, tips

    # Text density vs pages
    chars = len(text)
    pages = max(meta.get("pages", 1), 1)
    density = chars / pages
    if density < 1200:
        tips.append("Text density is low for the number of pages. Ensure ATS-readable text (no heavy tables or images).")

    # Heuristic for scanned PDFs: huge file, tiny text
    if meta.get("file_kb", 0) > 800 and chars < 1500:
        tips.append("Large PDF size but little text—likely image-heavy. Re-export your resume as text-based PDF.")
        return 0.2, tips

    return 1.0, tips

def score_contact(text: str) -> Tuple[float, List[str]]:
    tips = []
    email = re.search(EMAIL_REGEX, text, re.I)
    phone = re.search(PHONE_REGEX, text, re.I)
    urls = re.findall(URL_REGEX, text, re.I)
    location = any(c in text.lower() for c in CITY_HINTS)
    present = sum(bool(x) for x in [email, phone, urls, location])
    if not email: tips.append("Add a professional email.")
    if not phone: tips.append("Include a reachable phone number with country code.")
    if not urls: tips.append("Add relevant links (LinkedIn, GitHub, portfolio).")
    if not location: tips.append("Add location or ‘Remote’ to pass basic filters.")
    return present / 4.0, tips

def score_sections(text: str) -> Tuple[float, List[str]]:
    hits = {}
    for name, pat in SECTION_PATTERNS.items():
        hits[name] = bool(re.search(pat, text, re.I))
    needed = ["summary","experience","education","skills"]
    optional = ["projects","certifications","achievements"]
    core_score = sum(1 for n in needed if hits[n]) / len(needed)
    bonus = 0.15 * (sum(1 for n in optional if hits[n]) / len(optional))
    tips = []
    for n in needed:
        if not hits[n]: tips.append(f"Add a clear **{n.title()}** section with a heading.")
    return min(1.0, core_score + bonus), tips

def score_skills(text: str) -> Tuple[float, List[str], List[str]]:
    tokens = normalized_tokens(text)
    joined = " " + " ".join(tokens) + " "
    present = set()
    for sk in HARD_SKILLS:
        # word boundary-ish check
        if re.search(rf"(?<![a-z0-9]){re.escape(sk)}(?![a-z0-9])", joined):
            present.add(sk)

    density = len(present)
    # Normalize: 0 skills -> 0, 25 or more -> near 1
    norm = min(1.0, density / 25.0)
    tips = []
    if norm < 0.4:
        tips.append("List more **hard skills** relevant to your target role and group them under a Skills section.")
    elif norm < 0.7:
        tips.append("Consider adding proficiency or recency (e.g., Python (5 yrs), AWS (2 yrs)).")
    missing_examples = sorted(list(HARD_SKILLS - present))[:15]
    return norm, tips, sorted(present)

def score_experience(text: str) -> Tuple[float, List[str]]:
    tips = []
    # Look for roles with dates and impact words/numbers
    years = re.findall(r"(20\d{2}|19\d{2})", text)
    impact_hits = sum(1 for w in IMPACT_WORDS if re.search(rf"\b{w}\b", text, re.I))
    numbers = len(re.findall(r"\b\d{1,3}%|\b\d{2,}\b", text))  # percents or big numbers
    signals = 0
    if len(set(years)) >= 2: signals += 1
    if impact_hits >= 4: signals += 1
    if numbers >= 6: signals += 1
    if signals == 0:
        tips.append("Show quantifiable impact (metrics, % improvements, revenue, latency, cost).")
        tips.append("Include dates for roles/projects (e.g., 2022–2024).")
    elif signals == 1:
        tips.append("Add more action verbs and measurable outcomes in Experience bullets.")
    score = [0.25, 0.55, 1.0][signals] if signals <= 2 else 1.0
    return score, tips

def score_readability(text: str, meta: Dict) -> Tuple[float, List[str]]:
    tips = []
    pages = max(meta.get("pages", 1), 1)
    if pages > 2:
        tips.append("Keep resume to 1–2 pages for most roles.")
    # Bullet points (•, -, •)
    bullets = len(re.findall(r"(^\s*[-•*]\s)|(\n[-•*]\s)", text, re.M))
    if bullets < 5:
        tips.append("Use bullet points to make accomplishments scannable.")
    # Rough line length (avoid extremely long lines)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    long_lines = sum(1 for ln in lines if len(ln) > 120)
    if long_lines > 10:
        tips.append("Shorten long lines; keep bullets concise for ATS scanability.")
    # Normalize score
    score = 1.0
    if pages > 2: score -= 0.3
    if bullets < 5: score -= 0.3
    if long_lines > 10: score -= 0.2
    return max(0.0, min(1.0, score)), tips

def score_links(text: str) -> Tuple[float, List[str]]:
    urls = re.findall(URL_REGEX, text)
    if not urls:
        return 0.0, ["Include hyperlinks to LinkedIn, GitHub, portfolio, or apps/demos."]
    if len(urls) == 1:
        return 0.6, ["Add more relevant links (GitHub repos, portfolio pages)."]
    return 1.0, []

def score_ats_unfriendly(meta: Dict) -> Tuple[float, List[str]]:
    tips = []
    score = 1.0
    if meta.get("images", 0) >= 3:
        score -= 0.4
        tips.append("Reduce decorative images/icons; use plain text headings.")
    if meta.get("file_kb", 0) > 1500:
        score -= 0.2
        tips.append("Compress PDF; large size may indicate image-heavy layout.")
    return max(0.0, score), tips

def compute_overall(scores: Dict[str, float]) -> float:
    total = 0.0
    for k, v in scores.items():
        total += WEIGHTS[k] * v
    return round(total * 100, 1)

def analyze_resume(pdf_bytes: bytes) -> Dict:
    text, meta = safe_extract(pdf_bytes)

    s_parse, t_parse = score_parseability(text, meta)
    s_contact, t_contact = score_contact(text)
    s_sections, t_sections = score_sections(text)
    s_skills, t_skills, skills_found = score_skills(text)
    s_exp, t_exp = score_experience(text)
    s_read, t_read = score_readability(text, meta)
    s_links, t_links = score_links(text)
    s_ats, t_ats = score_ats_unfriendly(meta)

    scores = {
        "parseability": s_parse,
        "contact": s_contact,
        "sections": s_sections,
        "skills": s_skills,
        "experience": s_exp,
        "readability": s_read,
        "links": s_links,
        "ats_unfriendly": s_ats
    }
    tips = t_parse + t_contact + t_sections + t_skills + t_exp + t_read + t_links + t_ats

    return {
        "meta": meta,
        "scores": scores,
        "overall": compute_overall(scores),
        "tips": dedupe_preserve_order(tips),
        "skills_found": skills_found,
        "raw_text_preview": text[:2000]
    }

def dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="ATS Resume Score (No JD)", page_icon="📄", layout="centered")
st.title("📄 ATS Resume Scorer (No Job Description)")
st.caption("Uploads a PDF resume and computes an ATS-friendly score with actionable fixes.")

uploaded = st.file_uploader("Upload your resume (PDF)", type=["pdf"])

with st.expander("What do we score?"):
    st.markdown("""
- **Parseability** (text vs. image/scanned PDF)  
- **Contact info** (email, phone, location, links)  
- **Sections** (Summary, Experience, Education, Skills, +Projects/Certs)  
- **Skills density** (recognized hard skills)  
- **Experience signals** (dates, action verbs, metrics)  
- **Readability** (pages, bullets, line length)  
- **Links** (LinkedIn/GitHub/portfolio)  
- **ATS-unfriendly** elements (excessive images, huge file size)
""")

if uploaded:
    pdf_bytes = uploaded.read()
    result = analyze_resume(pdf_bytes)

    col1, col2 = st.columns([1,1])
    with col1:
        st.metric("Overall ATS Score", f"{result['overall']} / 100")
        st.write("**File Info**")
        st.json(result["meta"])
    with col2:
        st.write("**Category Scores** (0–1)")
        st.json({k: round(v, 2) for k, v in result["scores"].items()})

    st.write("### ✅ Detected Skills")
    if result["skills_found"]:
        st.write(", ".join(sorted(result["skills_found"])))
    else:
        st.write("_No hard skills detected—add a Skills section with keywords._")

    st.write("### 🔧 Recommendations")
    for tip in result["tips"]:
        st.markdown(f"- {tip}")

    with st.expander("Preview extracted text (first 2,000 chars)"):
        st.text(result["raw_text_preview"])
else:
    st.info("Upload a PDF to see your ATS score.")

st.markdown("---")
st.caption("Tip: Export directly to PDF from Word/Docs; avoid scanned images, tables-only layouts, and multi-column text.")
