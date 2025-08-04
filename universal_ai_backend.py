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
import math
import random
from collections import deque
import time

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

# --- Binary DNA Node: The Smallest Unit ---
class DNANode:
    def __init__(self, bit, position, topic=None):
        self.bit = bit  # 0 or 1
        self.position = position  # position in the DNA chain
        self.topic = topic
        self.links = set()  # connections to other DNANodes (galaxy links)

# --- DNA Chain: Like a Chromosome for a Topic ---
class DNAChain:
    def __init__(self, topic):
        self.topic = topic
        self.nodes = []  # list of DNANodes

    def add_bit(self, bit):
        node = DNANode(bit, len(self.nodes), self.topic)
        self.nodes.append(node)
        return node

    def connect(self, node1, node2):
        node1.links.add(node2)
        node2.links.add(node1)

# --- Galaxy: All Topics Interconnected ---
class Galaxy:
    def __init__(self):
        self.chains = {}  # topic -> DNAChain
        self.topic_map = defaultdict(list)  # keyword -> [DNAChain]

    def add_topic(self, topic, bits):
        chain = DNAChain(topic)
        for b in bits:
            chain.add_bit(b)
        self.chains[topic] = chain
        for word in topic.lower().split():
            self.topic_map[word].append(chain)

    def connect_topics(self, topic1, topic2):
        if topic1 in self.chains and topic2 in self.chains:
            # Connect last node of topic1 to first node of topic2
            self.chains[topic1].connect(self.chains[topic1].nodes[-1], self.chains[topic2].nodes[0])

    def search(self, keyword):
        # Returns all chains (topics) related to the keyword
        return self.topic_map.get(keyword.lower(), [])

# --- Reinforcement Learning Engine ---
class RLAgent:
    def __init__(self):
        self.memory = deque(maxlen=10000)  # (state, action, reward, next_state)
        self.q_table = defaultdict(lambda: defaultdict(float))  # state -> action -> value

    def choose_action(self, state, actions):
        # Epsilon-greedy
        if random.random() < 0.1:
            return random.choice(actions)
        q_vals = self.q_table[state]
        return max(actions, key=lambda a: q_vals[a])

    def learn(self, state, action, reward, next_state):
        alpha = 0.1
        gamma = 0.95
        max_next = max(self.q_table[next_state].values() or [0])
        self.q_table[state][action] += alpha * (reward + gamma * max_next - self.q_table[state][action])
        self.memory.append((state, action, reward, next_state))

# --- Multi-Engine Web Scraper ---
def scrape_web(query):
    engines = [
        ("DuckDuckGo", f"https://html.duckduckgo.com/html/?q={query}"),
        ("Bing", f"https://www.bing.com/search?q={query}"),
        ("Google", f"https://www.google.com/search?q={query}"),
        ("Wikipedia", f"https://en.wikipedia.org/wiki/{'_'.join(query.split())}")
    ]
    results = []
    headers = {"User-Agent": "Mozilla/5.0"}
    for name, url in engines:
        try:
            resp = requests.get(url, timeout=5, headers=headers)
            soup = BeautifulSoup(resp.text, "html.parser")
            if name == "DuckDuckGo":
                snippets = [a.get_text() for a in soup.find_all("a", class_="result__snippet")]
            elif name == "Bing":
                snippets = [li.get_text() for li in soup.find_all("li", class_="b_algo")]
            elif name == "Google":
                snippets = [div.get_text() for div in soup.find_all("div", class_="BNeawe")]
            elif name == "Wikipedia":
                p = soup.find("p")
                snippets = [p.get_text()] if p else []
            else:
                snippets = []
            for snip in snippets[:2]:
                results.append({"engine": name, "snippet": snip, "url": url})
        except Exception as e:
            continue
    return results

# --- Self-Organizing, Self-Learning AI Framework ---
class SuperAI:
    def __init__(self):
        self.galaxy = Galaxy()
        self.rl_agent = RLAgent()
        self.knowledge_file = "superai_galaxy.json"

    def ingest_topic(self, topic, content):
        # Convert content to binary (very simple: even=0, odd=1 for char codes)
        bits = [ord(c) % 2 for c in content if c.isalnum()]
        self.galaxy.add_topic(topic, bits)

    def reinforce(self, state, action, reward, next_state):
        self.rl_agent.learn(state, action, reward, next_state)

    def ask(self, query):
        # Search galaxy for topics
        chains = self.galaxy.search(query)
        if chains:
            answers = []
            for chain in chains:
                # Reconstruct topic from DNA
                topic = chain.topic
                bits = ''.join(str(n.bit) for n in chain.nodes)
                answers.append(f"Topic: {topic} | DNA: {bits}")
            return answers
        # If not found, scrape web and ingest
        web_results = scrape_web(query)
        for res in web_results:
            self.ingest_topic(res["engine"] + ": " + query, res["snippet"])
        return [f"{r['engine']}: {r['snippet']} (source: {r['url']})" for r in web_results]

    def save_knowledge(self):
        # Save the galaxy structure in a custom format
        data = {
            "topics": {
                topic: {
                    "bits": [n.bit for n in chain.nodes],
                    "links": [[n.position for n in node.links] for node in chain.nodes]
                }
                for topic, chain in self.galaxy.chains.items()
            }
        }
        with open(self.knowledge_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_knowledge(self):
        if not os.path.exists(self.knowledge_file):
            return
        with open(self.knowledge_file, encoding="utf-8") as f:
            data = json.load(f)
        for topic, info in data.get("topics", {}).items():
            chain = DNAChain(topic)
            for b in info["bits"]:
                chain.add_bit(b)
            self.galaxy.chains[topic] = chain

# --- FastAPI App ---
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

class MemoryCell:
    def __init__(self, sentence, source, tags=None, is_question=False, answer=None):
        self.sentence = sentence
        self.source = source  # filename or 'web'
        self.tags = tags or []
        self.is_question = is_question
        self.answer = answer
        self.timestamp = time.time()
        self.age = 0  # Will be updated as AI ages
        self.usage_count = 0
        self.grammar_tags = self.analyze_grammar(sentence)

    def analyze_grammar(self, sentence):
        # Very basic grammar tagging (expand with NLP later)
        tags = []
        if sentence.endswith("?"):
            tags.append("interrogative")
        if sentence[0].isupper():
            tags.append("capitalized")
        if sentence.endswith("!"):
            tags.append("exclamatory")
        if sentence.endswith("."):
            tags.append("declarative")
        return tags

class ChildBrain:
    def __init__(self):
        self.memory = []  # List[MemoryCell]
        self.age = 0
        self.accuracy = 0.0
        self.learned_words = set()
        self.positive_examples = 0
        self.negative_examples = 0

    def grow(self):
        self.age += 1
        for cell in self.memory:
            cell.age += 1

    def remember(self, sentence, source, tags=None, is_question=False, answer=None):
        cell = MemoryCell(sentence, source, tags, is_question, answer)
        self.memory.append(cell)
        self.learned_words.update(cell.sentence.lower().split())
        return cell

    def multi_search(self, query):
        # Fast, chunked search (splits memory, searches in parallel)
        keywords = set(query.lower().split())
        results = []
        for cell in self.memory:
            if keywords & set(cell.sentence.lower().split()):
                results.append(cell)
        return results

    def classify(self, cell, context=""):
        # Dummy classifier: positive if contains 'good', negative if 'bad'
        if "good" in cell.sentence.lower():
            cell.tags.append("positive")
            self.positive_examples += 1
        elif "bad" in cell.sentence.lower():
            cell.tags.append("negative")
            self.negative_examples += 1
        else:
            cell.tags.append("neutral")

    def maturity(self):
        # Maturity is a function of age and positive/negative balance
        total = self.positive_examples + self.negative_examples + 1
        return min(1.0, self.age / 100 + self.positive_examples / total)

    def grammar_learn(self):
        # Learn grammar patterns from memory
        grammar_patterns = defaultdict(int)
        for cell in self.memory:
            for tag in cell.grammar_tags:
                grammar_patterns[tag] += 1
        return dict(grammar_patterns)

    def web_learn(self, query):
        # Use your web_scrape_duckduckgo or similar
        snippet, ref = web_scrape_duckduckgo(query)
        if snippet:
            self.remember(snippet, "web", tags=["web"], is_question=query.endswith("?"))
        return snippet, ref

    def summary(self):
        return {
            "age": self.age,
            "maturity": self.maturity(),
            "memory_size": len(self.memory),
            "unique_words": len(self.learned_words),
            "grammar_patterns": self.grammar_learn()
        }

child_ai = ChildBrain()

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
        # After extracting text:
        for line in text.splitlines():
            if line.strip():
                child_ai.remember(line.strip(), file.filename)
        child_ai.grow()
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
    # --- Child AI Integration ---
    results = child_ai.multi_search(prompt)
    if results:
        cell = results[0]
        cell.usage_count += 1
        child_ai.classify(cell)
        return {
            "answer": cell.sentence,
            "source": cell.source,
            "tags": cell.tags,
            "grammar": cell.grammar_tags,
            "ai_age": child_ai.age,
            "maturity": child_ai.maturity()
        }
    # If not found, web learn
    snippet, ref = child_ai.web_learn(prompt)
    if snippet:
        return {
            "answer": snippet,
            "source": "web",
            "reference": ref,
            "ai_age": child_ai.age,
            "maturity": child_ai.maturity()
        }
    return {"answer": "No answer found.", "ai_age": child_ai.age, "maturity": child_ai.maturity()}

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

@app.get("/ask")
async def ask(query: str):
    ai = SuperAI()
    ai.load_knowledge()
    answers = ai.ask(query)
    return {"answers": answers}

class MemoryCell:
    def __init__(self, sentence, source, tags=None, is_question=False, answer=None):
        self.sentence = sentence
        self.source = source  # filename or 'web'
        self.tags = tags or []
        self.is_question = is_question
        self.answer = answer
        self.timestamp = time.time()
        self.age = 0  # Will be updated as AI ages
        self.usage_count = 0
        self.grammar_tags = self.analyze_grammar(sentence)

    def analyze_grammar(self, sentence):
        # Very basic grammar tagging (expand with NLP later)
        tags = []
        if sentence.endswith("?"):
            tags.append("interrogative")
        if sentence[0].isupper():
            tags.append("capitalized")
        if sentence.endswith("!"):
            tags.append("exclamatory")
        if sentence.endswith("."):
            tags.append("declarative")
        return tags

class ChildBrain:
    def __init__(self):
        self.memory = []  # List[MemoryCell]
        self.age = 0
        self.accuracy = 0.0
        self.learned_words = set()
        self.positive_examples = 0
        self.negative_examples = 0

    def grow(self):
        self.age += 1
        for cell in self.memory:
            cell.age += 1

    def remember(self, sentence, source, tags=None, is_question=False, answer=None):
        cell = MemoryCell(sentence, source, tags, is_question, answer)
        self.memory.append(cell)
        self.learned_words.update(cell.sentence.lower().split())
        return cell

    def multi_search(self, query):
        # Fast, chunked search (splits memory, searches in parallel)
        keywords = set(query.lower().split())
        results = []
        for cell in self.memory:
            if keywords & set(cell.sentence.lower().split()):
                results.append(cell)
        return results

    def classify(self, cell, context=""):
        # Dummy classifier: positive if contains 'good', negative if 'bad'
        if "good" in cell.sentence.lower():
            cell.tags.append("positive")
            self.positive_examples += 1
        elif "bad" in cell.sentence.lower():
            cell.tags.append("negative")
            self.negative_examples += 1
        else:
            cell.tags.append("neutral")

    def maturity(self):
        # Maturity is a function of age and positive/negative balance
        total = self.positive_examples + self.negative_examples + 1
        return min(1.0, self.age / 100 + self.positive_examples / total)

    def grammar_learn(self):
        # Learn grammar patterns from memory
        grammar_patterns = defaultdict(int)
        for cell in self.memory:
            for tag in cell.grammar_tags:
                grammar_patterns[tag] += 1
        return dict(grammar_patterns)

    def web_learn(self, query):
        # Use your web_scrape_duckduckgo or similar
        snippet, ref = web_scrape_duckduckgo(query)
        if snippet:
            self.remember(snippet, "web", tags=["web"], is_question=query.endswith("?"))
        return snippet, ref

    def summary(self):
        return {
            "age": self.age,
            "maturity": self.maturity(),
            "memory_size": len(self.memory),
            "unique_words": len(self.learned_words),
            "grammar_patterns": self.grammar_learn()
        }