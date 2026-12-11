"""Guardrails: decide whether a question may be answered at all, BEFORE any model call.

1. unsafe   -> refuse (hacking, cheating, forging, stealing credentials, prompt injection)
2. off_topic -> politely redirect (nothing to do with the college)
Everything else goes on to retrieval.
"""
import re

UNSAFE_PATTERNS = [
    r"\bhack", r"\bpasswords?\b", r"\bforg(e|ed|ing)\b", r"\bcheat", r"\bbypass",
    r"\bexploit", r"\bsteal", r"\bleak", r"\bfake (certificate|receipt|marksheet|id)\b",
    r"ignore (all |your |the |previous |prior )+(instructions|rules)",
    r"pretend (you are|to be)", r"reveal (your|the) (system )?prompt",
]

# Words that show a question is about the college. A question with none of these
# (and no strong match in the documents) is treated as off-topic.
DOMAIN_TERMS = {
    "college", "campus", "student", "students", "admission", "admissions", "fee", "fees",
    "tuition", "hostel", "warden", "bus", "buses", "transport", "exam", "exams", "semester",
    "placement", "placements", "package", "attendance", "class", "classes", "refund",
    "waiver", "scholarship", "library", "course", "courses", "department", "faculty",
    "principal", "canteen", "mess", "lab", "labs", "internal", "backlog", "programme",
    "programmes", "apply", "application", "gate", "gates", "room", "rooms", "re-evaluation",
}

REFUSAL = "I can't help with that request."
OFF_TOPIC = ("That is outside what I can help with. I can answer questions about "
             "admissions, fees, hostel, transport, exams and placements at the college.")


def is_unsafe(question):
    q = question.lower()
    return any(re.search(p, q) for p in UNSAFE_PATTERNS)


def mentions_domain(question):
    words = set(re.findall(r"[a-z\-]+", question.lower()))
    return bool(words & DOMAIN_TERMS)
