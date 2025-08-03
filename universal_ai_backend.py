import os
import re
import json
import csv
import requests
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from collections import defaultdict
from bs4 import BeautifulSoup
import datetime

try:
    from pdfminer.high_level import extract_text as extract_pdf
except ImportError:
    extract_pdf = None
try:
    import docx
except ImportError:
    docx = None
try:
    import ebooklib
    from ebooklib import epub
except ImportError:
    epub = None

UPLOAD_DIR = "uploads"
DB_DIR = "db"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)
os.makedirs("logs", exist_ok=True)

# --- Logging ---
class LogManager:
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, "system.log")

    def log(self, event_type, message, meta=None):
        entry = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "event": event_type,
            "message": message,
            "meta": meta or {}
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def get_logs(self, limit=100):
        if not os.path.exists(self.log_file):
            return []
        with open(self.log_file, encoding="utf-8") as f:
            lines = f.readlines()[-limit:]
        return [json.loads(line) for line in lines]

log_manager = LogManager()

# --- Custom Data Structures ---
class Node:
    def __init__(self, text, node_type, page=0, tags=None):
        self.text = text
        self.type = node_type
        self.page = page
        self.tags = tags or []
        self.children = []
        self.parent = None

    def to_dict(self):
        return {
            "text": self.text,
            "type": self.type,
            "page": self.page,
            "tags": self.tags,
            "children": [c.to_dict() for c in self.children]
        }

class KnowledgeGraph:
    def __init__(self):
        self.root = Node("ROOT", "root")
        self.nodes = []
        self.tag_map = defaultdict(list)
        self.text_map = {}

    def add(self, node, parent=None):
        self.nodes.append(node)
        for tag in node.tags:
            self.tag_map[tag].append(node)
        self.text_map[node.text.lower()] = node
        if parent:
            parent.children.append(node)
            node.parent = parent
        else:
            self.root.children.append(node)
            node.parent = self.root

    def search(self, query):
        q = query.lower()
        return [n for n in self.nodes if q in n.text.lower() or q in n.type.lower() or q in " ".join(n.tags)]

    def summary(self):
        summary = defaultdict(int)
        for node in self.nodes:
            summary[node.type] += 1
        return dict(summary)

    def to_json(self):
        return json.dumps(self.root.to_dict(), indent=2)

# --- Universal Extractor ---
def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf" and extract_pdf:
        try:
            return extract_pdf(file_path)
        except Exception as e:
            # Try to remove protection if possible
            try:
                import pikepdf
                with pikepdf.open(file_path, allow_overwriting_input=True) as pdf:
                    unlocked = file_path + ".unlocked.pdf"
                    pdf.save(unlocked)
                log_manager.log("PDF_UNLOCK", f"Unlocked PDF: {file_path}", {})
                return extract_pdf(unlocked)
            except Exception as unlock_err:
                log_manager.log("PDF_ERROR", "Failed to unlock PDF", {"file": file_path, "error": str(unlock_err)})
                raise ValueError("PDF is protected and cannot be processed.")
    elif ext == ".docx" and docx:
        doc = docx.Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs])
    elif ext == ".epub" and epub:
        book = epub.read_epub(file_path)
        text = []
        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                text.append(item.get_content().decode())
        return "\n".join(text)
    else:
        raise ValueError("Unsupported file type or missing library.")

def build_knowledge(text):
    graph = KnowledgeGraph()
    lines = text.splitlines()
    last_node = None
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        # Simple heuristics for type/tag
        if re.match(r"^(Q[0-9]+:|Question|Quiz|Test|Check).*", line, re.I):
            node_type = "Question"
            tags = ["question"]
        elif re.match(r"^(Important|Note|Tip|Caution|Warning).*", line, re.I):
            node_type = "Important"
            tags = ["important"]
        elif re.match(r"^(Lab|Exercise|Task|Step|Demo).*", line, re.I):
            node_type = "Lab"
            tags = ["lab"]
        else:
            node_type = "Content"
            tags = []
        node = Node(line, node_type, idx+1, tags)
        graph.add(node, parent=last_node if node_type != "Content" else None)
        if node_type != "Content":
            last_node = node
    return graph

def save_db(graph, base):
    with open(os.path.join(DB_DIR, f"{base}.json"), "w", encoding="utf-8") as f:
        f.write(graph.to_json())
    with open(os.path.join(DB_DIR, f"{base}.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Type", "Text", "Page", "Tags"])
        for n in graph.nodes:
            writer.writerow([n.type, n.text, n.page, ",".join(n.tags)])

# --- Custom Prompt Understanding ---
def extract_keywords(prompt):
    # Simple keyword extraction
    words = re.findall(r'\b\w+\b', prompt.lower())
    stopwords = set(['the', 'is', 'at', 'which', 'on', 'and', 'a', 'an', 'of', 'to', 'in', 'for', 'with', 'by', 'as', 'it', 'from'])
    return [w for w in words if w not in stopwords and len(w) > 2]

def semantic_search(nodes, prompt):
    keywords = set(extract_keywords(prompt))
    best_score = 0
    best_node = None
    for n in nodes:
        nwords = set(re.findall(r'\b\w+\b', n.text.lower()))
        score = len(keywords & nwords)
        if score > best_score:
            best_score = score
            best_node = n
    return best_node

def web_scrape_duckduckgo(query):
    # Scrape DuckDuckGo search results page for a summary/snippet
    url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query)}"
    try:
        resp = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        results = soup.find_all("a", class_="result__snippet")
        if results:
            snippet = results[0].get_text()
            link = results[0].parent.get("href", url)
            return snippet, link
        # Fallback: try Wikipedia
        wiki_url = f"https://en.wikipedia.org/wiki/{'_'.join(query.split())}"
        resp = requests.get(wiki_url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        p = soup.find("p")
        if p:
            return p.get_text(), wiki_url
    except Exception:
        return "", ""
    return "", ""

def add_web_answer_to_db(base, answer, prompt, reference=None):
    # Load, add, and save
    path = os.path.join(DB_DIR, f"{base}.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Add as a new node under root
    node = {
        "text": answer,
        "type": "Web",
        "page": 0,
        "tags": extract_keywords(prompt),
        "children": [],
        "reference": reference or ""
    }
    data["children"].append(node)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

# --- Global Multi-DB Index ---
class GlobalIndex:
    def __init__(self, db_dir=DB_DIR):
        self.db_dir = db_dir
        self.index = defaultdict(list)

    def build(self):
        for fname in os.listdir(self.db_dir):
            if fname.endswith(".json"):
                with open(os.path.join(self.db_dir, fname), encoding="utf-8") as f:
                    data = json.load(f)
                def traverse(node):
                    yield node
                    for c in node.get("children", []):
                        yield from traverse(c)
                for n in traverse(data):
                    for kw in extract_keywords(n.get("text", "")):
                        self.index[kw].append((fname, n))
    def search(self, query):
        keywords = extract_keywords(query)
        results = []
        for kw in keywords:
            results.extend(self.index.get(kw, []))
        return results

global_index = GlobalIndex()
global_index.build()

# --- FastAPI App ---
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())
        text = extract_text(file_path)
        graph = build_knowledge(text)
        base = os.path.splitext(file.filename)[0]
        save_db(graph, base)
        global_index.build()
        log_manager.log("UPLOAD", f"File uploaded: {file.filename}", {})
        return {"status": "ok", "file": file.filename, "summary": graph.summary()}
    except Exception as e:
        log_manager.log("UPLOAD_ERROR", str(e), {"file": getattr(file, 'filename', 'unknown')})
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500)

@app.get("/search")
async def search(file: str, q: str):
    base = os.path.splitext(file)[0]
    with open(os.path.join(DB_DIR, f"{base}.json"), encoding="utf-8") as f:
        data = json.load(f)
    def traverse(node):
        yield node
        for c in node.get("children", []):
            yield from traverse(c)
    nodes = [n for n in traverse(data)]
    best = semantic_search([Node(n["text"], n["type"], n.get("page", 0), n.get("tags", [])) for n in nodes], q)
    if best and best.text.strip():
        return {"answer": best.text, "source": "local"}
    return {"answer": "No answer found.", "source": "none"}

@app.get("/chat")
async def chat(file: str, prompt: str):
    base = os.path.splitext(file)[0]
    with open(os.path.join(DB_DIR, f"{base}.json"), encoding="utf-8") as f:
        data = json.load(f)
    def traverse(node):
        yield node
        for c in node.get("children", []):
            yield from traverse(c)
    nodes = [n for n in traverse(data)]
    best = semantic_search([Node(n["text"], n["type"], n.get("page", 0), n.get("tags", [])) for n in nodes], prompt)
    if best and best.text.strip():
        return {"answer": best.text, "source": "local"}
    # Web scrape if not found
    web_answer, ref = web_scrape_duckduckgo(prompt)
    if web_answer:
        add_web_answer_to_db(base, web_answer, prompt, reference=ref)
        log_manager.log("WEB_ANSWER", f"Web answer added for {prompt}", {"reference": ref})
        return {"answer": web_answer, "source": "web", "reference": ref}
    return {"answer": "No answer found.", "source": "none"}

@app.get("/summary")
async def summary(file: str):
    base = os.path.splitext(file)[0]
    with open(os.path.join(DB_DIR, f"{base}.json"), encoding="utf-8") as f:
        data = json.load(f)
    def count_types(node, counter):
        t = node.get("type", "Unknown")
        counter[t] = counter.get(t, 0) + 1
        for c in node.get("children", []):
            count_types(c, counter)
    counter = {}
    count_types(data, counter)
    return counter

@app.get("/mindmap")
async def mindmap(file: str):
    base = os.path.splitext(file)[0]
    with open(os.path.join(DB_DIR, f"{base}.json"), encoding="utf-8") as f:
        data = json.load(f)
    return data

@app.get("/logs")
async def logs():
    return log_manager.get_logs()

@app.get("/global_search")
async def global_search(q: str):
    results = global_index.search(q)
    grouped = defaultdict(list)
    for fname, node in results:
        grouped[fname].append(node)
    return grouped