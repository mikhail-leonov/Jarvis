"""Tiny local RAG: your facts held in a tiny vector database (SQLite + sqlite-vec, with
embeddings from Ollama's 46 MB all-minilm model), plus a small HTTP server to view,
search and add facts. Falls back to key-word (BM25) search if the vector DB can't run.

Facts live in text files in the knowledge/ folder (*.md or *.txt). One fact per
paragraph: separate facts with a blank line. Lines starting with # are comments.
Files are re-read automatically when they change, so you can edit them any time.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from collections import Counter
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

log = logging.getLogger("jarvis.rag")

STOPWORDS = set("""a an the is are was were be been being am do does did of to in on at by for
with about from into over under and or but if then so than that this these those it its
what which who whom whose when where why how i me my you your we our they their he she him
her them can could would should will shall may might must please tell say know let lets
there here any some much many s t q jarvis hey okay""".split())


# For Q/A questions keep who/what/where/you/your...: "who are you" and "who made you"
# must stay different questions. Only filler words are dropped.
QA_STOPWORDS = set("""a an the is are was were be am do does did of to in on at for and or
please jarvis hey okay s t can could would tell me""".split())


def qa_tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("colour", "color"))
    return {_stem(w) for w in words if w not in QA_STOPWORDS}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("colour", "color"))
    return [_stem(w) for w in words if w not in STOPWORDS]


class VectorIndex:
    """Tiny vector database: SQLite + the sqlite-vec extension, stored in one file
    (knowledge/.vectors.db). Embeddings come from a small Ollama model (all-minilm,
    46 MB, 384 numbers per text), so it runs comfortably on a Pi 4."""

    def __init__(self, db_path: Path, ollama_url: str, model: str):
        import sqlite3

        import sqlite_vec

        self.url = ollama_url.rstrip("/")
        self.model = model
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self._ser = sqlite_vec.serialize_float32
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, key TEXT UNIQUE, text TEXT)")
        self.dim = None
        row = self.db.execute("SELECT v FROM meta WHERE k='model'").fetchone()
        dim = self.db.execute("SELECT v FROM meta WHERE k='dim'").fetchone()
        if row and row[0] == model and dim:
            self.dim = int(dim[0])
        else:  # new database or a different embedding model: start over
            self.db.execute("DROP TABLE IF EXISTS vec_items")
            self.db.execute("DELETE FROM items")
            self.db.execute("DELETE FROM meta")
        self.db.commit()

    def check(self) -> None:
        """Raises if the database file is damaged or the two tables disagree."""
        if self.db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("database integrity check failed")
        if self.dim:
            n_items = self.db.execute("SELECT count(*) FROM items").fetchone()[0]
            n_vecs = self.db.execute("SELECT count(*) FROM vec_items").fetchone()[0]
            if n_items != n_vecs:
                raise RuntimeError(f"{n_items} entries but {n_vecs} vectors")

    def embed(self, texts: list[str]) -> list[list[float]]:
        import requests

        r = requests.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts}, timeout=60)
        r.raise_for_status()
        return r.json()["embeddings"]

    def sync(self, wanted: dict[str, str]) -> None:
        """wanted: key -> text. Embeds new texts, removes ones no longer in the files."""
        have = dict(self.db.execute("SELECT key, id FROM items").fetchall())
        gone = [have[k] for k in have.keys() - wanted.keys()]
        new = [k for k in wanted if k not in have]
        if gone and self.dim:
            self.db.executemany("DELETE FROM vec_items WHERE rowid = ?", [(i,) for i in gone])
        self.db.executemany("DELETE FROM items WHERE id = ?", [(i,) for i in gone])
        for start in range(0, len(new), 32):
            keys = new[start:start + 32]
            vecs = self.embed([wanted[k] for k in keys])
            if self.dim is None:
                self.dim = len(vecs[0])
                self.db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_items USING "
                                f"vec0(embedding float[{self.dim}] distance_metric=cosine)")
                self.db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)",
                                    [("model", self.model), ("dim", str(self.dim))])
            for k, v in zip(keys, vecs):
                cur = self.db.execute("INSERT INTO items (key, text) VALUES (?, ?)", (k, wanted[k]))
                self.db.execute("INSERT INTO vec_items (rowid, embedding) VALUES (?, ?)",
                                (cur.lastrowid, self._ser(v)))
        self.db.commit()
        if new or gone:
            log.info("Vector DB: %d added, %d removed (%d stored)", len(new), len(gone), len(wanted))

    def nearest(self, query: str, k: int) -> list[tuple[str, float]]:
        """[(key, cosine similarity)], most similar first."""
        if not self.dim:
            return []
        vec = self.embed([query])[0]
        rows = self.db.execute(
            "SELECT items.key, vec_items.distance FROM vec_items JOIN items ON items.id = vec_items.rowid "
            "WHERE vec_items.embedding MATCH ? AND k = ? ORDER BY vec_items.distance",
            (self._ser(vec), k)).fetchall()
        return [(key, 1.0 - dist) for key, dist in rows if dist is not None]


def _key(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode()).hexdigest()


class KnowledgeBase:
    """Your facts, held in the tiny vector database. Search = vector similarity, then a
    key-word check so a Q/A entry is only used for its own question. If the vector
    database can't run (no sqlite-vec or no embedding model), it falls back to key words."""

    def __init__(self, folder: Path, added_file: str = "added.md", cfg=None, ollama_url: str = ""):
        cfg = cfg or {}
        self.folder = folder
        self.added = folder / added_file
        self.facts: list[dict] = []
        self.by_key: dict[str, int] = {}
        self._mtimes: dict = {}
        self._lock = threading.RLock()
        self.qa_similarity = float(cfg.get("qa_similarity", 0.75))
        self.fact_similarity = float(cfg.get("fact_similarity", 0.45))
        self.keyword_check = bool(cfg.get("keyword_check", True))
        self.folder.mkdir(parents=True, exist_ok=True)
        self.vectors: VectorIndex | None = None
        self._vec_error = ""
        if cfg.get("vector_db", True) and ollama_url:
            db_path = folder / ".vectors.db"
            for attempt in (1, 2):
                try:
                    self.vectors = VectorIndex(db_path, ollama_url, cfg.get("embed_model", "all-minilm"))
                    self.vectors.check()
                    break
                except ImportError as exc:
                    self._vec_error = str(exc)
                    log.warning("Vector DB unavailable (%s); using key-word search", exc)
                    break
                except Exception as exc:
                    self.vectors = None
                    if attempt == 1 and db_path.exists():
                        # damaged database (e.g. power cut): delete it, it is rebuilt from the files
                        log.warning("Vector DB damaged (%s); rebuilding it from the knowledge files", exc)
                        db_path.unlink(missing_ok=True)
                        continue
                    self._vec_error = str(exc)
                    log.warning("Vector DB unavailable (%s); using key-word search", exc)
        self.reload(force=True)

    @property
    def mode(self) -> str:
        return "vector" if self.vectors and self.vectors.dim else "keyword"

    # -- loading -------------------------------------------------------------
    def _files(self):
        return sorted(p for p in self.folder.iterdir() if p.suffix in (".md", ".txt") and p.is_file())

    def reload(self, force: bool = False):
        with self._lock:
            files = self._files()
            mtimes = {p: p.stat().st_mtime for p in files}
            if not force and mtimes == self._mtimes:
                return
            facts = []
            for p in files:
                for block in re.split(r"\n\s*\n", p.read_text(encoding="utf-8", errors="replace")):
                    lines = [ln.strip() for ln in block.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
                    if not lines:
                        continue
                    text = "\n".join(lines)
                    questions = [ln[2:].strip() for ln in lines if ln[:2].upper() == "Q:"]
                    answer = " ".join(ln[2:].strip() for ln in lines if ln[:2].upper() == "A:")
                    if questions and answer:
                        # Q/A entry: matched ONLY against its question(s); only the
                        # question + answer is given to the LLM.
                        facts.append({"text": f"Q: {questions[0]}\nA: {answer}", "file": p.name,
                                      "answer": answer, "embed": questions,
                                      "questions": [qa_tokenize(q) for q in questions],
                                      "tokens": Counter(sorted(set().union(*(qa_tokenize(q) for q in questions))))})
                    else:
                        facts.append({"text": text, "file": p.name, "answer": None, "embed": [text], "questions": None,
                                      "tokens": Counter(tokenize(text))})
            self.facts = facts
            self.by_key = {_key(t): i for i, f in enumerate(facts) for t in f["embed"]}
            n = len(facts)
            self.avg_len = sum(sum(f["tokens"].values()) for f in facts) / n if n else 1.0
            df = Counter()
            for f in facts:
                df.update(f["tokens"].keys())
            self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
            if self.vectors:
                try:
                    self.vectors.sync({_key(t): t for f in facts for t in f["embed"]})
                    self._vec_error = ""
                except Exception as exc:
                    self._vec_error = str(exc)
                    log.warning("Vector DB sync failed (%s); using key-word search for now", exc)
                    return  # retry on the next search
            self._mtimes = mtimes
            log.info("Knowledge base: %d entries from %d file(s) (%s), %s search", n, len(files),
                     ", ".join(p.name for p in files) or "none", self.mode)
            for f in facts:
                log.info("  • %s", f["text"].replace("\n", "  ")[:120])

    # -- search ------------------------------------------------------------------
    def _keyword_ok(self, f: dict, q: set, qq: set, min_overlap: float, qa_overlap: float) -> bool:
        """q = key words of your question; qq = the same with who/what/you kept (for Q/A)."""
        if f["questions"] is not None:
            # Your question must contain (nearly) all words of one of the entry's questions,
            # and at least half of your meaningful words (not who/what/you...) must be in it,
            # so "who built you" doesn't match "who are you".
            return bool(qq) and any(fq and len(qq & fq) / len(fq) >= qa_overlap and
                                    (not q or len(q & fq) / len(q) >= 0.5) for fq in f["questions"])
        if not q or not q & f["tokens"].keys():
            return False
        return len(q & f["tokens"].keys()) / len(q) >= min_overlap

    @staticmethod
    def _fit(f: dict, qq: set) -> float:
        """Q/A entries: how exactly your question matches its best question (1.0 = same
        words). Plain facts: 0."""
        if f["questions"] is None or not qq:
            return 0.0
        return round(max((2 * len(qq & fq) / (len(qq) + len(fq)) for fq in f["questions"] if fq),
                         default=0.0), 3)

    @staticmethod
    def _matched(f: dict, q: set, qq: set) -> list[str]:
        return sorted((qq if f["questions"] is not None else q) & f["tokens"].keys())

    def search(self, query: str, top_k: int = 3, min_overlap: float = 0.6,
               qa_overlap: float = 0.8) -> list[dict]:
        """Vector search: a Q/A entry needs cosine similarity >= qa_similarity to one of its
        questions, a plain fact >= fact_similarity. Then the key-word check: your question
        must contain the key words of the entry's question (e.g. color + green + wall), so
        it is supplied only for that question, not for anything that mentions a wall."""
        self.reload()
        q = set(tokenize(query))
        qq = qa_tokenize(query)
        if not q and not qq:
            return []
        with self._lock:
            if self.vectors and self.vectors.dim and not self._vec_error:
                try:
                    best: dict[int, float] = {}
                    for key, sim in self.vectors.nearest(query, max(10, top_k * 4)):
                        i = self.by_key.get(key)
                        if i is None:
                            continue
                        f = self.facts[i]
                        need = self.qa_similarity if f["questions"] is not None else self.fact_similarity
                        if sim < need:
                            continue
                        if self.keyword_check and not self._keyword_ok(f, q, qq, min_overlap, qa_overlap):
                            continue
                        best[i] = max(best.get(i, 0.0), sim)
                    results = [{"text": self.facts[i]["text"], "file": self.facts[i]["file"],
                                "answer": self.facts[i]["answer"],
                                "score": round(sim, 3), "matched": self._matched(self.facts[i], q, qq),
                                "fit": self._fit(self.facts[i], qq), "mode": "vector"}
                               for i, sim in best.items()]
                    # Q/A entries first, the one whose question matches your words most exactly
                    results.sort(key=lambda r: (-r["fit"], -r["score"]))
                    return results[:top_k]
                except Exception as exc:
                    log.warning("Vector search failed (%s); using key words", exc)
            k1, b = 1.5, 0.75
            results = []
            for f in self.facts:
                if not self._keyword_ok(f, q, qq, min_overlap, qa_overlap):
                    continue
                tf = f["tokens"]
                matched = (qq if f["questions"] is not None else q) & tf.keys()
                dl = sum(tf.values())
                score = sum(self.idf.get(t, 0) * tf[t] * (k1 + 1) /
                            (tf[t] + k1 * (1 - b + b * dl / self.avg_len)) for t in matched)
                results.append({"text": f["text"], "file": f["file"], "answer": f["answer"],
                                "score": round(score, 2), "fit": self._fit(f, qq),
                                "matched": sorted(matched), "mode": "keyword"})
        results.sort(key=lambda r: (-r["fit"], -r["score"]))
        return results[:top_k]

    def add(self, text: str) -> None:
        text = "\n".join(ln.strip() for ln in text.strip().splitlines() if ln.strip())
        if not text:
            raise ValueError("empty fact")
        with open(self.added, "a", encoding="utf-8") as fh:
            fh.write(("\n" if self.added.exists() and self.added.stat().st_size else "") + text + "\n")
        self.reload(force=True)

    def all(self) -> list[dict]:
        self.reload()
        return [{"text": f["text"], "file": f["file"]} for f in self.facts]


# -- HTTP server -------------------------------------------------------------------
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Jarvis knowledge</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:15px system-ui,sans-serif;background:#0d1117;color:#e6edf3;max-width:800px;margin:20px auto;padding:0 12px}
textarea,input{width:100%;box-sizing:border-box;background:#161b22;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:8px;font:inherit}
button{background:#238636;color:#fff;border:0;border-radius:6px;padding:7px 14px;margin-top:6px;cursor:pointer}
.f{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px 10px;margin:6px 0;white-space:pre-wrap}
.m{color:#8b949e;font-size:12px}</style></head><body>
<h2>🤖 Jarvis knowledge base</h2>
<p class="m">Facts Jarvis looks up before answering. Edit the files in the knowledge/ folder, or add one here.</p>
<form method="post" action="/add"><textarea name="text" rows="3" placeholder="Q: What color is the Green Wall?&#10;A: Red."></textarea>
<button>Add fact</button></form>
<form method="get" action="/"><input name="q" value="__Q__" placeholder="Test a question, e.g. What color is the Green Wall?"></form>
__RESULTS__
<p class="m">Search: __MODE__</p><h3>All facts (__N__)</h3>__FACTS__</body></html>"""


def start_rag_server(kb: KnowledgeBase, host: str, port: int, top_k: int, min_overlap: float,
                     qa_overlap: float = 0.8):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, code, body: bytes, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            qs = parse_qs(url.query)
            if url.path == "/search":
                return self._json(kb.search(qs.get("q", [""])[0], top_k, min_overlap, qa_overlap))
            if url.path == "/facts":
                return self._json(kb.all())
            if url.path == "/":
                q = qs.get("q", [""])[0]
                res = ""
                if q:
                    hits = kb.search(q, top_k, min_overlap, qa_overlap)
                    res = "<h3>Found</h3>" + ("".join(
                        f'<div class="f">{escape(h["text"])}<div class="m">score {h["score"]} · '
                        f'{escape(h["file"])} · matched {escape(", ".join(h["matched"]))}</div></div>'
                        for h in hits) or '<p class="m">Nothing found: Jarvis will answer on its own.</p>')
                facts = kb.all()
                body = (PAGE.replace("__Q__", escape(q, quote=True)).replace("__RESULTS__", res)
                        .replace("__N__", str(len(facts))).replace("__MODE__", escape(kb.mode))
                        .replace("__FACTS__", "".join(f'<div class="f">{escape(f["text"])}'
                                                      f'<div class="m">{escape(f["file"])}</div></div>'
                                                      for f in facts)))
                return self._send(200, body.encode(), "text/html; charset=utf-8")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != "/add":
                return self._send(404, b"not found", "text/plain")
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)).decode("utf-8", "replace")
            if "json" in (self.headers.get("Content-Type") or ""):
                text = (json.loads(raw or "{}") or {}).get("text", "")
            else:
                text = parse_qs(raw).get("text", [""])[0]
            try:
                kb.add(text)
            except ValueError as exc:
                return self._json({"error": str(exc)}, 400)
            if "json" in (self.headers.get("Content-Type") or ""):
                return self._json({"ok": True, "facts": len(kb.facts)})
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name="rag-server").start()
    log.info("Knowledge (RAG) server on http://%s:%d", host, port)
    return server
