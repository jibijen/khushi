
import copy
import re

import config

def chunk_policy(text, source=config.SOURCE):
    chunks = []
    chunk_id = 1
    for block in re.split(r'\n\s*\n', text):
        if not block.strip():
            continue
        lines = [line.strip() for line in block.split('\n') if line.strip()]
        topic = lines[0].split(':')[0].strip()
        chunk_text = ' '.join(lines)
        chunks.append({
            "chunk_id": f"pol-{chunk_id:02}",
            "text": chunk_text,
            "metadata": {"source": source, "topic": topic}
        })
        chunk_id += 1
    return chunks

def cosine(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    magnitude_a = sum(x ** 2 for x in a) ** 0.5
    magnitude_b = sum(x ** 2 for x in b) ** 0.5
    return dot_product / (magnitude_a * magnitude_b) if magnitude_a * magnitude_b != 0 else 0.0

def build_index(chunks, embedder):
    vectors = embedder.embed_documents([chunk["text"] for chunk in chunks])
    return [copy.deepcopy(chunk) | {"vector": vector} for chunk, vector in zip(chunks, vectors)]

def retrieve(index, question, embedder, k=config.TOP_K, min_score=config.MIN_SCORE):
    query_vector = embedder.embed_query(question)
    hits = []
    for record in index:
        score = round(cosine(record["vector"], query_vector), 4)
        hits.append({"chunk_id": record["chunk_id"], "text": record["text"], "score": score})
    hits = [hit for hit in hits if hit["score"] >= min_score]
    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[:k]

-----------------------------------------------------------------------------------------------

import copy
import config

class ClinicDesk:
    def __init__(self, slots=None, patients=None):
        self.slots = copy.deepcopy(slots or config.SLOTS)
        self.patients = copy.deepcopy(patients or config.PATIENTS)
        self.appointments = []
        self.appt_id = config.FIRST_APPT_ID

    def check_insurance(self, patient_id):
        if patient_id not in self.patients:
            raise ValueError(f"Unknown patient: {patient_id}")
        return {
            "patient_id": patient_id,
            "owner": self.patients[patient_id]["owner"],
            "plan": self.patients[patient_id]["plan"],
            "insured": self.patients[patient_id]["insured"]
        }

    def book_appointment(self, patient_id, day, priority="normal"):
        if patient_id not in self.patients:
            raise ValueError(f"Unknown patient: {patient_id}")
        if day not in self.slots or self.slots[day] <= 0:
            return {"status": "unavailable", "day": day}
        self.slots[day] -= 1
        appt = {
            "status": "booked",
            "appt_id": f"APT-{self.appt_id}",
            "patient_id": patient_id,
            "owner": self.patients[patient_id]["owner"],
            "day": day,
            "priority": priority
        }
        self.appointments.append(appt)
        self.appt_id += 1
        return appt

def make_tools(desk):
    return {
        "check_insurance": desk.check_insurance,
        "book_appointment": desk.book_appointment
    }

def run_tool(tools, name, args):
    try:
        if name not in tools:
            return {"ok": False, "error": f"unknown tool: {name}"}
        result = tools[name](**args)
        return {"ok": True, "result": result}
    except (ValueError, TypeError) as e:
        return {"ok": False, "error": str(e)}

-------------------------------------------------------------


import copy
from typing import Dict, List
import knowledge 
import tools

import config

def make_message(sender: str, receiver: str, task: str, payload: Dict) -> Dict:
    return {"from": sender, "to": receiver, "task": task, "payload": copy.deepcopy(payload)}

class PolicyAgent:
    def __init__(self, llm, embedder, index):
        self.name = "policy"
        self.llm = llm
        self.embedder = embedder
        self.index = index

    def handle(self, message: Dict) -> Dict:
        hits = knowledge.retrieve(self.index, message["payload"]["question"], self.embedder)
        if not hits:
            return {"from": self.name, "status": "no_answer", "answer": config.FALLBACK, "data": []}
        context = '\n'.join(f'[{hit["chunk_id"]}] {hit["text"]}' for hit in hits)
        prompt = config.POLICY_PROMPT.format(context=context, question=message["payload"]["question"])
        answer = self.llm.invoke(prompt).content.strip()
        return {"from": self.name, "status": "answered", "answer": answer, "data": [hit["chunk_id"] for hit in hits]}

class ClinicAgent:
    def __init__(self, llm, desk):
        self.name = "clinic"
        self.llm = llm
        self.desk = desk
        self.tools = tools.make_tools(desk)

    def handle(self, message: Dict) -> Dict:
        out = tools.run_tool(self.tools, message["task"], message["payload"])
        if not out["ok"]:
            return {"from": self.name, "status": "failed", "answer": f"Request failed: {out['error']}", "data": None}
        result = out["result"]
        status = result.get("status", "done")
        prompt = config.NOTE_PROMPT.format(task=message["task"], result=result)
        answer = self.llm.invoke(prompt).content.strip()
        return {"from": self.name, "status": status, "answer": answer, "data": result}


