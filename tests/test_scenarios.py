"""End-to-end scenarios for realistic candidates in different professions and situations.

Each scenario goes through the real HTTP stack and the real pipeline code. Only the LLM is a
fake, one that answers from the CONTENT of each prompt, so we are testing OUR handling of each
kind of profile: facts preserved, keywords scored correctly, PII handled, nothing invented.
"""
import json
import re

import pytest
from fastapi.testclient import TestClient

from app.agents.ats_optimizer import keyword_present
from app.llm.base import Completion, LLMClient
from app.llm.router import LLMRouter
from app.main import create_app
from app.orchestrator.pipeline import ResumePipeline
from tests.test_api import AUTH, URL, make_settings
from tests.test_concurrency import AgentAwareLLM


class ScenarioLLM(LLMClient):
    """Answers each agent from the prompt: bullets are the candidate's own sentences (so nothing is
    invented), keywords/analysis/summary come from the scenario."""

    name = "scenario"

    def __init__(self, analysis, plan, summary):
        self.analysis, self.plan, self.summary = analysis, plan, summary
        self.prompts = []

    def _complete(self, system, prompt, json_schema, timeout_factor=1.0):
        self.prompts.append(system + "\n" + prompt)
        c = AgentAwareLLM._candidate(prompt)
        if "senior technical recruiter" in system:
            reply = self.analysis
        elif "Applicant Tracking Systems" in system:
            reply = self.plan
        elif "professional resume writer" in system:
            reply = {
                "summary": self.summary,
                "experience": [{"index": e["index"], "bullets": sentences(e.get("description", ""))}
                               for e in c.get("experience", [])],
                "skills": c.get("skills", []),
                "projects": [{"index": p["index"], "description": p.get("description", "")}
                             for p in c.get("projects", [])],
            }
        elif "meticulous resume editor" in system:
            reply = {"passed": True, "issues": [],
                     "scores": {"grammar": 92, "consistency": 92, "formatting": 92, "professionalism": 92}}
        else:
            raise AssertionError("unrecognised agent")
        return Completion(json.dumps(reply, ensure_ascii=False), self.name)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=\.)\s+", text) if s.strip()]


def post(payload, llm, **settings_kw):
    settings = make_settings(rate_limit_enabled=False, **settings_kw)
    app = create_app(settings, pipeline=ResumePipeline(LLMRouter([llm])), configure_logging=False)
    return TestClient(app).post(URL, json=payload, headers=AUTH)


def req(contact, profile, **extra):
    return {"contact": contact, "profile": profile, **extra}


def assert_facts_preserved(payload, data):
    """Everything factual comes from the request, exactly: titles, companies, dates, education."""
    jobs = payload["profile"].get("experience", [])
    assert len(data["resume"]["experience"]) == len(jobs)
    for sent, got in zip(jobs, data["resume"]["experience"], strict=True):
        assert (got["job_title"], got["company"], got["start_date"]) == (
            sent["job_title"], sent["company"], sent["start_date"])
        assert got["end_date"] == (sent.get("end_date") or "Present")
    assert data["resume"]["certifications"] == payload["profile"].get("certifications", [])
    assert data["contact"]["email"] == payload["contact"]["email"]


def assert_clean_success(data):
    assert data["status"] == "success", data["warnings"] + data["compliance"]["reasons"]
    assert data["review"]["passed"] and data["compliance"]["compliant"]


# ================================================================ 1. registered nurse (healthcare)
NURSE = req(
    {"full_name": "Maria Gonzalez-Pérez", "email": "maria.gp@example.com", "phone": "(312) 555-0147",
     "location": "Chicago, IL"},
    {
        "skills": ["Patient Assessment", "Medication Administration", "Epic EHR", "Wound Care", "IV Therapy"],
        "experience": [
            {"job_title": "Registered Nurse", "company": "St. Mary's Hospital", "start_date": "Aug 2018",
             "description": "Provided direct care at a 1:4 nurse-to-patient ratio on a 32-bed medical-surgical unit. "
                            "Administered medications and documented care in Epic. Precepted 6 new graduate nurses."},
            {"job_title": "Nursing Assistant", "company": "Lakeside Clinic", "start_date": "Jun 2015",
             "end_date": "Jul 2018",
             "description": "Assisted nurses with patient mobility and vital signs. Recorded vitals for 20 patients per shift."},
        ],
        "education": [{"degree": "BSN", "institution": "University of Illinois Chicago", "graduation_year": 2018}],
        "certifications": ["RN License (IL)", "BLS", "ACLS"],
    },
    job_description="Registered Nurse, Med-Surg. Requires BLS and ACLS, electronic health records experience, "
                    "telemetry skills and strong patient care.",
)
NURSE_LLM = lambda: ScenarioLLM(
    {"candidate_level": "Mid-Level", "primary_domain": "Nursing", "years_experience": 8},
    {"target_role": "Registered Nurse", "format_suggestions": ["List licenses and certifications in their own section"],
     "keywords": [
         {"keyword": "Patient Care", "importance": "high", "aliases": ["patient assessment", "direct care"]},
         {"keyword": "Electronic Health Records", "importance": "high", "aliases": ["Epic", "Cerner", "EHR"]},
         {"keyword": "BLS", "importance": "high"},
         {"keyword": "ACLS", "importance": "medium"},
         {"keyword": "Telemetry", "importance": "medium"},
         {"keyword": "Care Planning", "importance": "low"}]},
    "Registered nurse with 8+ years of experience in medical-surgical care, medication administration and mentoring new nurses.",
)


def test_nurse_clinical_profile_end_to_end():
    llm = NURSE_LLM()
    r = post(NURSE, llm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert_clean_success(d)
    assert_facts_preserved(NURSE, d)
    assert d["contact"]["full_name"] == "Maria Gonzalez-Pérez"  # accented name intact
    assert d["analysis"]["primary_domain"] == "Nursing"
    # Licenses/certifications matched; aliases bridged "Epic" -> EHR and "direct care" -> Patient Care.
    assert d["ats"]["matched_keywords"] == ["Patient Care", "Electronic Health Records", "BLS", "ACLS"]
    assert d["ats"]["missing_keywords"] == ["Telemetry", "Care Planning"]
    assert d["ats"]["ats_score"] == 79  # 11 of 14 weighted points
    assert d["resume"]["education"] == ["BSN, University of Illinois Chicago (2018)"]
    # Clinical figures (ratios, counts) came through untouched and weren't mistaken for PII.
    first_bullets = d["resume"]["experience"][0]["bullets"]
    assert any("1:4 nurse-to-patient ratio" in b and "32-bed" in b for b in first_bullets)
    assert d["meta"]["pii_masked"] is False


# ================================================================ 2. retail store manager
RETAIL = req(
    {"full_name": "Dwayne Carter", "email": "dcarter@example.com"},
    {
        "skills": ["Inventory Management", "Visual Merchandising", "P&L Management", "Team Leadership", "POS Systems"],
        "experience": [
            {"job_title": "Store Manager", "company": "Northside Outfitters", "start_date": "Feb 2019",
             "description": "Managed a $2.4M annual sales store with a team of 18. Cut shrink 22% through weekly cycle counts. "
                            "Hit 112% of the sales target in 2023."},
            {"job_title": "Assistant Manager", "company": "Northside Outfitters", "start_date": "Mar 2015",
             "end_date": "Jan 2019", "description": "Scheduled shifts and trained 30 associates on POS systems."},
        ],
    },
    target_role="Store Manager",
)
RETAIL_LLM = lambda: ScenarioLLM(
    {"candidate_level": "Senior", "primary_domain": "Retail Management", "years_experience": 10},
    {"target_role": "Store Manager", "format_suggestions": [],
     "keywords": [
         {"keyword": "P&L Management", "importance": "high"},
         {"keyword": "Inventory Control", "importance": "high", "aliases": ["Inventory Management", "cycle counts"]},
         {"keyword": "Visual Merchandising", "importance": "medium"},
         {"keyword": "Loss Prevention", "importance": "medium", "aliases": ["shrink"]},
         # Matching is literal ("Scheduling" would not match "Scheduled shifts"), so the plan lists the inflection:
         {"keyword": "Scheduling", "importance": "low", "aliases": ["scheduled"]}]},
    "Retail store manager with 10+ years of experience leading teams, controlling inventory and growing sales.",
)


def test_retail_manager_with_money_percentages_and_symbols():
    r = post(RETAIL, RETAIL_LLM())
    assert r.status_code == 200, r.text
    d = r.json()
    assert_clean_success(d)
    assert_facts_preserved(RETAIL, d)
    assert d["ats"]["matched_keywords"] == ["P&L Management", "Inventory Control", "Visual Merchandising",
                                            "Loss Prevention", "Scheduling"]  # "P&L" matches despite the symbol
    assert d["ats"]["ats_score"] == 100
    bullets = " ".join(d["resume"]["experience"][0]["bullets"])
    for figure in ("$2.4M", "22%", "112%", "2023"):
        assert figure in bullets  # every figure survived; none was invented or dropped
    assert d["resume"]["experience"][0]["end_date"] == "Present"


# ================================================================ 3. new graduate, no work experience
GRAD = req(
    {"full_name": "Priya Raman", "email": "priya.raman@example.edu"},
    {
        "skills": ["Python", "React", "Firebase", "Jest", "Git"],
        "projects": [{"name": "Campus Bike Share App",
                      "description": "Built a React and Firebase web app used by 150 students in a pilot. Wrote unit tests with Jest.",
                      "technologies": ["React", "Firebase", "Jest"]}],
        "education": [{"degree": "BS Computer Science", "institution": "State University", "graduation_year": 2025}],
    },
    target_role="Junior Software Engineer",
)


def test_new_graduate_with_no_experience_gets_a_project_led_resume():
    llm = ScenarioLLM(
        {"candidate_level": "Entry-Level", "primary_domain": "Software Engineering", "years_experience": 0},
        {"target_role": "Junior Software Engineer", "format_suggestions": [],
         "keywords": [{"keyword": "React", "importance": "high"}, {"keyword": "Python", "importance": "high"},
                      {"keyword": "Git", "importance": "medium"}, {"keyword": "REST APIs", "importance": "medium"}]},
        "Recent computer science graduate with hands-on web development experience through a capstone project.",
    )
    r = post(GRAD, llm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert_clean_success(d)
    assert d["resume"]["experience"] == []  # nothing invented to fill the gap
    assert d["warnings"] == []  # "no experience" is not a problem to warn about
    assert d["resume"]["projects"][0]["name"] == "Campus Bike Share App"
    assert "150 students" in d["resume"]["projects"][0]["description"]
    assert d["resume"]["education"] == ["BS Computer Science, State University (2025)"]
    assert d["analysis"]["candidate_level"] == "Entry-Level"
    assert d["ats"]["missing_keywords"] == ["REST APIs"]


# ================================================================ 4. career changer with overlapping jobs
CHANGER = req(
    {"full_name": "Helen Brooks", "email": "helen.brooks@example.com"},
    {
        "skills": ["Excel", "Python", "Power BI", "Statistics", "Curriculum Design"],
        "experience": [
            {"job_title": "High School Math Teacher", "company": "Roosevelt High School", "start_date": "Aug 2012",
             "description": "Taught 5 sections of Algebra and Statistics. Analyzed assessment data in Excel to personalize instruction."},
            {"job_title": "Freelance Data Analyst", "company": "Self-employed", "start_date": "Jan 2023",
             "description": "Built Power BI dashboards for 3 nonprofit clients. Automated reporting with Python scripts."},
        ],
        "certifications": ["Google Data Analytics Certificate"],
    },
    job_description="Data Analyst: SQL, Power BI, Excel, dashboards and stakeholder reporting.",
)


def test_career_changer_with_two_current_overlapping_roles():
    llm = ScenarioLLM(
        {"candidate_level": "Senior", "primary_domain": "Education and Data Analytics", "years_experience": 14},
        {"target_role": "Data Analyst", "format_suggestions": [],
         "keywords": [{"keyword": "SQL", "importance": "high"}, {"keyword": "Power BI", "importance": "high"},
                      {"keyword": "Excel", "importance": "medium"},
                      {"keyword": "Data Visualization", "importance": "medium", "aliases": ["dashboards"]}]},
        "Educator turned data analyst with 14+ years of experience in statistics, reporting and Power BI dashboards.",
    )
    r = post(CHANGER, llm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert_clean_success(d)
    assert_facts_preserved(CHANGER, d)
    assert [j["end_date"] for j in d["resume"]["experience"]] == ["Present", "Present"]  # both ongoing
    assert [j["job_title"] for j in d["resume"]["experience"]] == ["High School Math Teacher", "Freelance Data Analyst"]
    assert d["ats"]["missing_keywords"] == ["SQL"]  # the honest gap is reported, and NOT papered over
    assert "SQL" not in d["resume"]["skills"]  # the Writer did not add a skill the candidate lacks
    assert "Data Visualization" in d["ats"]["matched_keywords"]  # via the "dashboards" alias


# ================================================================ 5. non-English / non-ASCII candidates
SPANISH = req(
    {"full_name": "José Ángel Núñez", "email": "jose.nunez@example.es", "phone": "+34 612 345 678",
     "location": "Madrid, España"},
    {
        "skills": ["Gestión de proyectos", "Análisis de datos", "Excel", "Atención al cliente"],
        "experience": [{"job_title": "Analista de Datos", "company": "Empresa Ñandú S.L.", "start_date": "Mar 2020",
                        "description": "Elaboré informes mensuales para la dirección. Automaticé tareas repetitivas con Excel y SQL."}],
        "education": [{"degree": "Grado en Estadística", "institution": "Universidad Complutense de Madrid",
                       "graduation_year": 2019}],
    },
    target_role="Analista de Datos",
)


def test_spanish_candidate_unicode_survives_the_whole_pipeline():
    llm = ScenarioLLM(
        {"candidate_level": "Mid-Level", "primary_domain": "Análisis de datos", "years_experience": 5},
        {"target_role": "Analista de Datos", "format_suggestions": [],
         "keywords": [{"keyword": "Gestión de proyectos", "importance": "high"},
                      {"keyword": "Análisis de datos", "importance": "high"},
                      {"keyword": "Excel", "importance": "medium"},
                      {"keyword": "Atención al cliente", "importance": "low"},
                      {"keyword": "Power BI", "importance": "medium"}]},
        "Analista de datos con 5+ años de experiencia en informes, automatización y gestión de proyectos.",
    )
    r = post(SPANISH, llm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert_clean_success(d)
    assert_facts_preserved(SPANISH, d)
    assert d["contact"]["full_name"] == "José Ángel Núñez"
    assert d["resume"]["experience"][0]["company"] == "Empresa Ñandú S.L."
    assert d["resume"]["education"] == ["Grado en Estadística, Universidad Complutense de Madrid (2019)"]
    assert d["ats"]["matched_keywords"] == ["Gestión de proyectos", "Análisis de datos", "Excel", "Atención al cliente"]
    assert d["ats"]["missing_keywords"] == ["Power BI"]
    assert "\\u00" not in r.text  # accents are sent as real characters, not escape sequences


def test_chinese_candidate_end_to_end():
    payload = req(
        {"full_name": "王小明", "email": "wang.xm@example.cn"},
        {"skills": ["数据分析", "SQL", "Python"],
         "experience": [{"job_title": "数据分析师", "company": "北京科技有限公司",
                         "start_date": "2021年3月",
                         "description": "负责每周销售报表。使用SQL进行数据分析。"}]},
    )
    llm = ScenarioLLM(
        {"candidate_level": "Mid-Level", "primary_domain": "数据分析", "years_experience": 4},
        {"target_role": "数据分析师", "format_suggestions": [],
         "keywords": [{"keyword": "数据分析", "importance": "high"}, {"keyword": "SQL", "importance": "high"},
                      {"keyword": "Tableau", "importance": "low"}]},
        "数据分析师，拥有4+年经验，擅长SQL与报表开发。",
    )
    r = post(payload, llm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["contact"]["full_name"] == "王小明"
    assert d["resume"]["experience"][0]["company"] == "北京科技有限公司"
    assert d["ats"]["matched_keywords"] == ["数据分析", "SQL"]


@pytest.mark.parametrize("keyword,text,expected", [
    ("Excel", "Excelente trabajo en equipo", False),          # 'Excel' is the START of a different word
    ("Excel", "Usuario avanzado de Excel, SQL", True),
    ("Gestión de proyectos", "gestión de proyectos y equipos", True),
    ("Análisis de datos", "analisis de datos con Python", True),   # accent-insensitive both ways
    ("Analisis de datos", "Análisis de datos", True),
    ("Café", "café y té", True),                     # decomposed vs composed accents
    ("SQL", "Experiencia en SQLé", False),                # glued to a letter: not the term SQL
    ("R", "Spark, R, and Scala", True),
    ("R", "trabajé en Área", False),
])
def test_keyword_matching_is_unicode_and_accent_aware(keyword, text, expected):
    assert keyword_present(keyword, text) is expected


# ================================================================ 6. minimal profile
def test_a_minimal_profile_with_only_a_skill_still_works():
    payload = req({"full_name": "Sam Lee", "email": "sam.lee@example.com"}, {"skills": ["Python"]},
                  target_role="Developer")
    llm = ScenarioLLM(
        {"candidate_level": "Entry-Level", "primary_domain": "Software Development", "years_experience": 0},
        {"target_role": "Developer", "format_suggestions": [],
         "keywords": [{"keyword": "Python", "importance": "high"}, {"keyword": "Git", "importance": "medium"},
                      {"keyword": "SQL", "importance": "medium"}]},
        "Developer with Python skills looking for an entry-level engineering role.",
    )
    r = post(payload, llm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["resume"]["experience"] == [] and d["resume"]["projects"] == []
    assert d["resume"]["skills"] == ["Python"]
    assert d["ats"]["matched_keywords"] == ["Python"]


# ================================================================ 7. long career: indexes beyond 9
def long_profile(jobs=15):
    return req(
        {"full_name": "Pat Long", "email": "pat.long@example.com"},
        {
            "skills": [f"Skill{i:02d}" for i in range(30)],
            "experience": [{"job_title": f"Role {i:02d}", "company": f"Company {i:02d}", "start_date": f"Jan {2000 + i}",
                            "end_date": f"Dec {2000 + i}",
                            "description": f"Delivered milestone task-{i:02d} for the team. Reported on result-{i:02d} weekly."}
                           for i in range(jobs)],
            "projects": [{"name": f"Project {i:02d}", "description": f"Built component part-{i:02d} end to end."} for i in range(6)],
            "education": [{"degree": f"Degree {i}", "institution": f"Institution {i}", "graduation_year": 1990 + i} for i in range(3)],
            "certifications": [f"Certification {i}" for i in range(5)],
        },
    )


def test_a_fifteen_job_career_keeps_every_entry_matched_to_its_own_data():
    payload = long_profile(15)
    llm = ScenarioLLM(
        {"candidate_level": "Lead/Executive", "primary_domain": "Operations", "years_experience": 15},
        {"target_role": "Operations Lead", "format_suggestions": [],
         "keywords": [{"keyword": "Skill01", "importance": "high"}, {"keyword": "Skill99", "importance": "low"},
                      {"keyword": "Skill05", "importance": "medium"}]},
        "Operations leader with 15+ years of experience delivering milestones for a range of teams.",
    )
    r = post(payload, llm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert_facts_preserved(payload, d)
    for i, job in enumerate(d["resume"]["experience"]):  # indexes 10-14 are two digits: must not cross-wire
        assert job["company"] == f"Company {i:02d}"
        assert job["bullets"][0] == f"Delivered milestone task-{i:02d} for the team."
        assert all(f"-{j:02d}" not in " ".join(job["bullets"]) for j in range(15) if j != i)
    for i, proj in enumerate(d["resume"]["projects"]):
        assert proj["name"] == f"Project {i:02d}" and f"part-{i:02d}" in proj["description"]
    assert len(d["resume"]["education"]) == 3 and len(d["resume"]["certifications"]) == 5
    assert d["meta"]["llm_calls"] == 4


def test_a_profile_over_the_size_limit_gets_a_clear_413_not_a_failure():
    payload = long_profile(20)
    for job in payload["profile"]["experience"]:
        job["description"] = "Handled a very large volume of work. " * 80  # ~3,000 characters each
    r = post(payload, NURSE_LLM())
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"
    assert "20000-character" in r.json()["error"]["message"]


# ================================================================ 8. a profile full of contact details
CONTACT_HEAVY = req(
    {"full_name": "Jane Roe", "email": "jane.roe@example.com", "phone": "555-987-6543"},
    {
        "skills": ["Project Management", "Budgeting"],
        "experience": [{"job_title": "Project Manager", "company": "BuildRight", "start_date": "Jan 2018",
                        "description": "Delivered 12 construction projects on budget. "
                                       "Reach out at jane.roe@example.com or (555) 987-6543 for references. "
                                       "Portfolio: linkedin.com/in/jane-roe and https://github.com/jane-roe."}],
    },
)


def test_contact_details_inside_free_text_are_hidden_from_the_llm_and_restored_for_the_user():
    llm = ScenarioLLM(
        {"candidate_level": "Mid-Level", "primary_domain": "Construction Management", "years_experience": 6},
        {"target_role": "Project Manager", "format_suggestions": [],
         "keywords": [{"keyword": "Project Management", "importance": "high"}, {"keyword": "Budgeting", "importance": "high"},
                      {"keyword": "Scheduling", "importance": "medium"}]},
        "Project manager with 6+ years of experience delivering construction projects on budget.",
    )
    r = post(CONTACT_HEAVY, llm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert_clean_success(d)
    seen = "\n".join(llm.prompts)
    for secret in ("jane.roe@example.com", "(555) 987-6543", "linkedin.com/in/jane-roe", "github.com/jane-roe", "Jane Roe"):
        assert secret not in seen, secret
    bullets = " ".join(d["resume"]["experience"][0]["bullets"])
    for restored in ("jane.roe@example.com", "(555) 987-6543", "linkedin.com/in/jane-roe", "https://github.com/jane-roe"):
        assert restored in bullets, restored
    assert d["meta"]["pii_masked"] is True
    assert d["warnings"] == []  # contact-style data is restorable: no warning


# ================================================================ 9. any kind of job description
@pytest.mark.parametrize("job_description", [
    "Site Supervisor, residential construction. OSHA 30 required, blueprint reading, subcontractor coordination.",
    "Barista. Espresso machine experience, cash handling, friendly customer service, early shifts.",
    "Senior Litigation Paralegal: e-discovery, Westlaw, deposition preparation, case management.",
    "x" * 9_000,  # a huge, meaningless description is still handled (and is within the 10,000-char field limit)
])
def test_any_kind_of_job_description_is_accepted(job_description):
    llm = NURSE_LLM()
    r = post({**NURSE, "job_description": job_description}, llm, max_body_bytes=60_000)
    assert r.status_code == 200, r.text[:300]
    assert 0 <= r.json()["ats"]["ats_score"] <= 100


def test_no_job_description_and_no_target_role_still_works():
    payload = {k: v for k, v in NURSE.items() if k not in ("job_description", "target_role")}
    llm = NURSE_LLM()
    r = post(payload, llm)
    assert r.status_code == 200, r.text
    assert "No job description was provided" in "\n".join(llm.prompts)
