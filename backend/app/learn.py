"""Learn mode content. Glossary and guided paths are fixed text written for new engineers; every path step
links to real questions that the assistant answers with citations. Quiz cards come from the verified golden set."""
import json
import random

from .config import BASE

GLOSSARY = [
    {"term": "PNGRB", "full": "Petroleum and Natural Gas Regulatory Board", "meaning": "The statutory regulator for downstream petroleum and natural gas, set up under the PNGRB Act, 2006. It authorises pipelines and city gas networks, issues technical and safety regulations, and handles complaints and compliance audits."},
    {"term": "OISD", "full": "Oil Industry Safety Directorate", "meaning": "A technical body that publishes safety standards (OISD-STD series) for the oil and gas industry, for example for pipelines, LPG and natural gas facilities."},
    {"term": "PESO", "full": "Petroleum and Explosives Safety Organisation", "meaning": "The government safety regulator for explosives, compressed gases and petroleum storage and transport. Many facilities need its licences in addition to PNGRB rules."},
    {"term": "PMP Act", "full": "Petroleum and Minerals Pipelines (Acquisition of Right of User in Land) Act, 1962", "meaning": "The law that lets a pipeline owner acquire the right to use land for laying a pipeline without buying the land. It sets out notification, objections, compensation and offences."},
    {"term": "ROU", "full": "Right of User", "meaning": "The legal right to lay, operate and maintain a pipeline under or across someone's land. The landowner keeps ownership but has restrictions, such as no deep digging or building over the line."},
    {"term": "ROW", "full": "Right of Way", "meaning": "The strip of land along the pipeline route that is kept clear so the line can be patrolled, inspected and repaired."},
    {"term": "T4S", "full": "Technical Standards and Specifications including Safety Standards", "meaning": "The family of PNGRB regulations that set design, construction, operation and safety requirements for a type of facility, such as natural gas pipelines or city gas distribution networks."},
    {"term": "NGPL", "full": "Natural Gas Pipeline", "meaning": "A high-pressure transmission pipeline that carries natural gas over long distances, as opposed to the local distribution network inside a city."},
    {"term": "CGD", "full": "City Gas Distribution", "meaning": "The local network that delivers piped natural gas (PNG) to homes, businesses and CNG stations in a city."},
    {"term": "City gate station", "full": "City Gate Station (CGS)", "meaning": "The point where gas from a transmission pipeline enters a city network. Pressure is reduced and the gas is measured there."},
    {"term": "MAOP", "full": "Maximum Allowable Operating Pressure", "meaning": "The highest pressure at which a pipeline may be operated under the regulations. Test pressures are often stated as a multiple of it."},
    {"term": "Location class", "full": "Location class (class 1 to 4)", "meaning": "A grading of the area along a pipeline by how many buildings and people are nearby. Higher classes mean denser population and stricter design and inspection requirements."},
    {"term": "Depth of cover", "full": "Depth of cover", "meaning": "The thickness of soil between the top of a buried pipe and the ground surface. Minimum cover protects the pipe from damage by digging, traffic and weather."},
    {"term": "Hydrotest", "full": "Hydrostatic test", "meaning": "A pressure test in which the pipeline is filled with water and pressurised above its working pressure for a set time to prove it is strong and leak-tight before use."},
    {"term": "Pigging", "full": "Pipeline pigging", "meaning": "Sending a device (a 'pig') through the pipeline to clean it or inspect it."},
    {"term": "ILI", "full": "In-line inspection (intelligent pigging)", "meaning": "Running an instrumented pig through the pipeline to detect corrosion, dents and cracks from the inside without digging the line up."},
    {"term": "Cathodic protection", "full": "Cathodic protection (CP)", "meaning": "A method of preventing corrosion of buried steel by making the pipe the protected side of an electrical circuit, using sacrificial anodes or a rectifier supplying a small direct current. Rectifiers need regular inspection."},
    {"term": "SCADA", "full": "Supervisory Control and Data Acquisition", "meaning": "The control-room system that monitors pressures, flows and valve positions along the pipeline and lets operators control it remotely."},
    {"term": "IMS", "full": "Integrity Management System", "meaning": "A documented programme to find, assess and fix threats to a pipeline's integrity throughout its life, reviewed and updated periodically."},
    {"term": "ERDMP", "full": "Emergency Response and Disaster Management Plan", "meaning": "The plan, required by PNGRB regulations, for how an entity will respond to emergencies and disasters, including drills, roles and reporting."},
    {"term": "Mock drill", "full": "Emergency mock drill", "meaning": "A practice exercise of the emergency plan. On-site drills involve only the facility; off-site drills involve outside agencies."},
    {"term": "Contravention", "full": "Contravention", "meaning": "A breach of the Act, rules or regulations. Complaints about contraventions have filing time limits."},
    {"term": "Non-conformity", "full": "Audit non-conformity", "meaning": "A finding from an audit that a requirement is not being met. The entity must report progress on closing it."},
    {"term": "Compressor station", "full": "Compressor station", "meaning": "A facility on a gas pipeline that raises the gas pressure to keep it flowing."},
    {"term": "Valve station", "full": "Sectionalising valve station", "meaning": "A location with valves that can isolate a section of pipeline, for maintenance or in an emergency."},
]

PATHS = [
    {"id": "safety101", "title": "Pipeline Safety 101", "intro": "A first walk through the rules around a gas pipeline, from who makes them to what to do in an emergency.",
     "steps": [
        {"title": "Who makes and enforces the rules", "text": "The PNGRB Act creates the regulator and sets out how complaints and appeals work. Technical standards come from PNGRB regulations (T4S) and OISD standards.",
         "terms": ["PNGRB", "OISD", "PESO", "T4S", "Contravention"],
         "questions": ["If someone wants to complain to the Board about a contravention, within how many days of the act must the complaint be filed?", "What is the target time limit for the tribunal to finish deciding an appeal once it is received?"]},
        {"title": "Land and the right of user", "text": "Pipelines cross private land. The PMP Act lets the owner acquire only a right of user, with notice, a chance to object, and compensation.",
         "terms": ["PMP Act", "ROU", "ROW"],
         "questions": ["How many days do landowners have to object after the government notifies a pipeline route?", "At what minimum depth below the surface may a pipeline be laid under private land under this Act?", "What is the maximum jail term for wilfully obstructing pipeline work or doing a prohibited act on the land?"]},
        {"title": "Building it safely", "text": "Design rules fix how deep the pipe is buried and how it is pressure tested before gas flows. The strictness depends on the location class.",
         "terms": ["NGPL", "Location class", "Depth of cover", "Hydrotest", "MAOP"],
         "questions": ["What cover is needed over a natural gas pipeline in normal or rocky terrain?", "For how long must test pressure be held on above-ground piping during the hydrotest?", "For how long must road, rail and river crossing sections be pressure tested?"]},
        {"title": "Operating and watching the line", "text": "Once running, the line is inspected from inside, protected from corrosion, patrolled and watched from a control room.",
         "terms": ["ILI", "Pigging", "Cathodic protection", "SCADA", "Compressor station", "Valve station"],
         "questions": ["What is the minimum frequency for running intelligent pigs through a natural gas pipeline?", "How often should cathodic protection rectifiers be inspected?", "For how many days should we keep recorded video from the CCTV at compressor stations and valve stations?"]},
        {"title": "Emergencies and incidents", "text": "Every entity needs an emergency plan, practises it, reports incidents quickly and pays compensation after a fatality.",
         "terms": ["ERDMP", "Mock drill"],
         "questions": ["How often must on-site and off-site emergency mock drills be held?", "Within how many hours must an incident report be sent to the regulator?", "How soon must an advance part of the compensation be paid after a fatality?"]},
        {"title": "Keeping the pipeline healthy", "text": "An integrity management system tracks threats over the life of the line, and audits check that the rules are followed.",
         "terms": ["IMS", "Non-conformity"],
         "questions": ["How often must the integrity management system be reviewed and updated?", "How soon must a plain dent over 6% of pipe diameter be examined?", "How often must an entity report progress on fixing audit non-conformities?"]},
     ]},
    {"id": "cgd101", "title": "City Gas Basics", "intro": "The rules that matter most for the local gas network inside a city.",
     "steps": [
        {"title": "From pipeline to city", "text": "Gas enters the city at a city gate station, where pressure is reduced, and then flows through distribution mains and service lines to customers.",
         "terms": ["CGD", "City gate station", "NGPL"], "questions": ["How far must a pressure regulating station enclosure be from the nearest building wall?"]},
        {"title": "Pipes and depth", "text": "Steel mains and plastic service lines have minimum wall thickness and burial depth requirements.",
         "terms": ["Depth of cover", "MAOP"],
         "questions": ["What is the smallest steel pipe wall thickness allowed in a city gas network regardless of grade?", "What is the absolute minimum depth of cover for a city gas service line?", "How wide should the trench be for plastic gas pipe laid directly in the ground?"]},
        {"title": "Leak surveys", "text": "Networks are surveyed for leaks at fixed frequencies, more often where the area is crowded.",
         "terms": [], "questions": ["How frequently must gas detectors be used to survey highly congested areas of a city gas network for leaks?"]},
     ]},
]


def quiz(n: int = 5, seed: int | None = None) -> list[dict]:
    """Flashcards from the golden set (English, answerable, answer checked against the source page)."""
    path = BASE / "evals" / "golden.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if not r.get("refuse") and r.get("kind") in ("direct", "paraphrase", "wrong_standard")]
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows[: max(1, min(n, 20))]:
        e = r["expect"][0]
        out.append({"id": r["id"], "question": r["question"], "answer": r["answer"], "doc": e["doc"], "page": e["pages"][0],
                    "url": f"/pdf/{e['doc']}#page={e['pages'][0]}"})
    return out