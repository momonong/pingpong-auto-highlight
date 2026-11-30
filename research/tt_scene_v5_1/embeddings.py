"""Build a private, resumable OpenAI embedding index of verified project evidence."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import uuid
from contextlib import closing
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

import numpy as np
import requests

from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v5_1 import golden, reviews
from research.tt_v3_student.campaign import KEY_REF, api_key
from research.tt_v3_student.corpus import jsonl

MODEL = "text-embedding-3-large"
ENDPOINT = "https://api.openai.com/v1/embeddings"
DIMENSIONS = 3072
NANO_PER_TOKEN = 130
PRICE_SOURCE = "https://developers.openai.com/api/docs/models/text-embedding-3-large"
ROOT = Path("data/embeddings")
SCHEMA = "tt_observable_evidence_vectors_1"
DOC_ROOT = Path(__file__).resolve().parents[2]
FIELDS = (
    "brief_reason",
    "evidence_summary",
    "reasoning_summary",
    "positioning_summary",
    "ball_path_summary",
    "outcome_summary",
    "astra_reason",
)
SECRET = re.compile(
    r"(?:\bsk-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{20,}|"
    r"\bgithub_pat_[A-Za-z0-9_]{20,}|\bdp\.[\w.]{4,}\.[\w-]{20,}|"
    r"\b(?:ya29\.|xox[bpars]-)[\w.-]{20,}|"
    r"(?i:Authorization:\s*Bearer\s+)[\w.=-]{16,}|"
    r"https?://[^ /:\n]+:[^ /@\n]+@|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)"
)
CREDENTIAL_VALUE = re.compile(
    r"(?i)(\b(?:password|api[_-]key|(?:access|refresh|auth)[_-]token)\s*[=:]\s*)"
    r"[\x22\x27]?[\w./!@%+~=&^*-]{12,}[\x22\x27]?"
)


def sanitize(text):
    return CREDENTIAL_VALUE.sub(r"\1[redacted]", SECRET.sub("[redacted]", text))


def _annotation(row):
    fields = [row[name] for name in FIELDS if isinstance(row.get(name), str)]
    if row.get("explanation_kind") == "observable_evidence_summary":
        fields.append(row.get("reasoning_cot", ""))
    for event in row.get("evidence_events", []) or []:
        if isinstance(event, dict):
            fields.append(event.get("observation") or event.get("visible_evidence") or "")
    notes = list(dict.fromkeys(s.strip() for s in fields if isinstance(s, str) and s.strip()))
    return "\n".join(notes)


def _docs():
    def git(*arguments):
        return subprocess.run(
            ["git", *arguments], cwd=DOC_ROOT, check=True, capture_output=True
        ).stdout

    revision = git("rev-parse", "HEAD").decode().strip()
    for filename in git("ls-tree", "-r", "--name-only", "-z", revision).decode().split("\0"):
        if filename != "README.md" and (
            not filename.endswith(".md")
            or not filename.startswith(("docs/", "research/"))
            or filename.startswith("docs/evidence/")
        ):
            continue
        yield filename, git("show", f"{revision}:{filename}").decode()


def _pieces(text):
    piece = []
    size = 0
    for line in sanitize(text).splitlines():
        for offset in range(0, len(line) or 1, 1000):
            fragment = line[offset : offset + 1000]
            width = len(fragment.encode()) + 1
            if size + width > 4200:
                yield "\n".join(piece)
                piece, size = [], 0
            piece.append(fragment)
            size += width
    if piece:
        yield "\n".join(piece)


def corpus(root):
    result = {}

    def add(text, source):
        for piece in _pieces(text):
            normalized = " ".join(piece.split())
            if not normalized:
                continue
            key = hashlib.sha256(normalized.encode()).hexdigest()
            entry = result.setdefault(key, {"text": normalized, "sources": []})
            if source not in entry["sources"]:
                entry["sources"].append(source)

    inputs = sorted((root / "dataset").glob("tt_*.jsonl"))
    inputs.extend((root / golden.DATA, root / golden.RAW, root / reviews.GOLDEN_SUPPLEMENT_DATA))
    rows_per_input = ((path, jsonl(path)) for path in inputs if path.is_file())
    for path, rows in (
        *rows_per_input,
        (root / reviews.GOLDEN_CONTEXT_DATA, golden.context_rows(root)),
    ):
        for row in rows:
            add(
                _annotation(row),
                {
                    "path": str(path.relative_to(root)),
                    "chunk_id": row.get("chunk_id"),
                    "video_id": row.get("video_id"),
                    "model": row.get("model_tier"),
                    "timestamps": row.get("timestamps"),
                },
            )
    for path, text in _docs():
        add(text, {"path": path, "kind": "design_document"})
    return result


def _checked_vectors(response, expected, upper_tokens):
    body = response.json()
    if body["model"] != MODEL:
        raise ValueError("Embedding response identifies another model")
    tokens = body["usage"]["prompt_tokens"]
    if (
        type(tokens) is not int
        or not 0 < tokens <= upper_tokens
        or body["usage"]["total_tokens"] != tokens
    ):
        raise ValueError("Embedding usage exceeded its verified reservation")
    batch = sorted(body["data"], key=lambda row: row["index"])
    if [row["index"] for row in batch] != list(range(expected)):
        raise ValueError("Embedding response omits or duplicates a text segment")
    vectors = np.asarray([row["embedding"] for row in batch], dtype="<f4")
    if vectors.shape != (expected, DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError("Embedding response has invalid neighbors data")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
        raise ValueError("Embedding response does not satisfy cosine index normalization")
    return vectors, tokens


def _index(connection, entries, cap, *, original_hash=None, baseline=None):
    binding = json.dumps(
        {
            "schema": SCHEMA,
            "model": MODEL,
            "price": NANO_PER_TOKEN,
            "cap_nusd": cap,
            "source_sha256": hashlib.sha256(
                json.dumps(entries, sort_keys=True).encode()
            ).hexdigest(),
            "credential_ref": KEY_REF,
            "endpoint": ENDPOINT,
        },
        sort_keys=True,
    )
    connection.executescript("""
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS settings (binding TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS vectors (
            id TEXT PRIMARY KEY, text TEXT, sources TEXT, vector BLOB
        );
        CREATE TABLE IF NOT EXISTS receipts (
            id TEXT PRIMARY KEY, keys TEXT NOT NULL, state TEXT NOT NULL,
            reserve INTEGER NOT NULL, cost INTEGER NOT NULL DEFAULT 0,
            tokens INTEGER NOT NULL DEFAULT 0, provider_id TEXT, error TEXT
        );
    """)
    existing = connection.execute("SELECT binding FROM settings").fetchall()
    with connection:
        if not existing:
            connection.execute("INSERT INTO settings VALUES (?)", (binding,))
        elif existing != [(binding,)]:
            if (
                len(existing) != 1
                or not baseline
                or baseline["index_sha256"] != original_hash
                or baseline["eligible"] != baseline["indexed"]
                or baseline["held_usd"] != 0
            ):
                raise ValueError(
                    "Embedding index is bound to a different corpus or phase-3 receipt"
                )
            previous = json.loads(existing[0][0])
            current = json.loads(binding)
            attributes = {"schema", "model", "price", "credential_ref", "endpoint"}
            if any(previous[name] != current[name] for name in attributes):
                raise ValueError("The initial embedding index used an incompatible schema")
            saved = connection.execute("SELECT id, text FROM vectors").fetchall()
            if len(saved) != baseline["indexed"] or any(
                key not in entries or text != entries[key]["text"] for key, text in saved
            ):
                raise ValueError("Updated embedding corpus omits previously indexed evidence")
            connection.executemany(
                "UPDATE vectors SET sources=? WHERE id=?",
                [
                    (json.dumps(entries[key]["sources"], ensure_ascii=False), key)
                    for key, _ in saved
                ],
            )
            connection.execute("UPDATE settings SET binding=?", (binding,))
        connection.execute("UPDATE receipts SET state='unknown' WHERE state='reserved'")


def _run(connection, entries, cap):
    cost, held = connection.execute(
        "SELECT COALESCE(SUM(cost),0), "
        "COALESCE(SUM(CASE WHEN state!='complete' THEN reserve ELSE 0 END),0) FROM receipts"
    ).fetchone()
    claimed = {
        key
        for (keys,) in connection.execute("SELECT keys FROM receipts")
        for key in json.loads(keys)
    }
    pending = [key for key in entries if key not in claimed]
    if not pending:
        return
    with requests.Session() as session:
        session.trust_env = False
        session.headers["Authorization"] = "Bearer " + api_key()
        for offset in range(0, len(pending), 40):
            keys = pending[offset : offset + 40]
            texts = [entries[key]["text"] for key in keys]
            # BPE starts from UTF-8 bytes. Four extra tokens per entry leave framing slack.
            upper = sum(len(text.encode()) + 4 for text in texts)
            wanted = upper * NANO_PER_TOKEN
            if cost + held + wanted > cap:
                return
            key = str(uuid.uuid4())
            with connection:
                connection.execute(
                    "INSERT INTO receipts(id,keys,state,reserve) VALUES (?,?,?,?)",
                    (key, json.dumps(keys), "reserved", wanted),
                )
            try:
                response = session.post(
                    ENDPOINT,
                    json={"input": texts, "model": MODEL, "encoding_format": "float"},
                    headers={"X-Client-Request-Id": key},
                    allow_redirects=False,
                    timeout=(15, 180),
                )
                provider_id = response.headers.get("x-request-id")
                if response.status_code != 200 or not provider_id:
                    raise requests.RequestException(f"provider_http_{response.status_code}")
                vectors, tokens = _checked_vectors(response, len(keys), upper)
            except (requests.RequestException, KeyError, TypeError, ValueError) as failure:
                with connection:
                    connection.execute(
                        "UPDATE receipts SET state='unknown',error=? WHERE id=?",
                        (type(failure).__name__, key),
                    )
                return
            billed = tokens * NANO_PER_TOKEN
            with connection:
                connection.executemany(
                    "INSERT INTO vectors VALUES (?,?,?,?)",
                    [
                        (
                            ident,
                            entries[ident]["text"],
                            json.dumps(entries[ident]["sources"], ensure_ascii=False),
                            vector.tobytes(),
                        )
                        for ident, vector in zip(keys, vectors, strict=True)
                    ],
                )
                connection.execute(
                    "UPDATE receipts SET state='complete',cost=?,tokens=?,provider_id=? WHERE id=?",
                    (billed, tokens, provider_id, key),
                )
            cost += billed


def _receipt(connection, destination, entries, cap):
    rows = connection.execute(
        "SELECT state, SUM(cost), SUM(tokens), SUM(reserve), COUNT(*) FROM receipts GROUP BY state"
    ).fetchall()
    done = connection.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    usd = reviews.meter.NANO
    return dict(
        model=MODEL,
        dimensions=DIMENSIONS,
        endpoint=ENDPOINT,
        price_source=PRICE_SOURCE,
        credential_ref=KEY_REF,
        indexed=done,
        eligible=len(entries),
        cap_usd=cap / usd,
        spent_usd=sum(r[1] for r in rows) / usd,
        tokens=sum(r[2] for r in rows),
        held_usd=sum(r[3] for r in rows if r[0] != "complete") / usd,
        calls={r[0]: r[4] for r in rows},
        index_sha256=digest(destination),
    )


def build(root):
    context_receipt = root / reviews.WORK / reviews.GOLDEN_CONTEXT / "stage_result.json"
    if context_receipt.is_file():
        provider_stop = read(context_receipt)["provider_stop"]
        if provider_stop in reviews.meter.CREDIT_EXHAUSTION:
            raise RuntimeError(f"Embedding dispatch stopped by OpenAI: {provider_stop}")
    gold = read(root / reviews.WORK / reviews.GOLDEN / "stage_result.json")["usage"]
    consumed = reviews.nanodollars(gold["spend_upper_usd"])
    supplement = root / reviews.WORK / f"{reviews.GOLDEN_SUPPLEMENT}_plan.json"
    entries = corpus(root)
    directory = root / ROOT
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "index.sqlite3"
    original_hash = digest(destination) if destination.is_file() else None
    prior_index = None
    if supplement.is_file():
        snapshot = root / reviews.EMBEDDING_BASE
        prior_index = read(root / reviews.EMBEDDING_RECEIPT)
        if not snapshot.is_file():
            if prior_index["index_sha256"] != original_hash or prior_index["held_usd"] != 0:
                raise ValueError(
                    "The original embeddings must be settled before extending the index"
                )
            save(snapshot, prior_index)
        supplement_cap = reviews.stage_cap(root, reviews.GOLDEN_SUPPLEMENT)
        if read(supplement)["cap_nusd"] != supplement_cap:
            raise ValueError("The supplementary review budget changed")
        consumed += supplement_cap
    cap = max(0, reviews.GOLDEN_CAP - consumed)
    with closing(sqlite3.connect(destination)) as connection:
        if prior_index is not None:
            for key, text, packed in connection.execute("SELECT id, text, sources FROM vectors"):
                if key not in entries:
                    sources = json.loads(packed)
                    # Keep source-addressed vectors of earlier design document revisions.
                    if (
                        sources
                        and all(item.get("kind") == "design_document" for item in sources)
                        and key == hashlib.sha256(text.encode()).hexdigest()
                    ):
                        entries[key] = {"text": text, "sources": sources}
        _index(connection, entries, cap, original_hash=original_hash, baseline=prior_index)
        _run(connection, entries, cap)
        receipt = _receipt(connection, destination, entries, cap)
    save(directory / "receipt.json", receipt)
    return receipt


def neighbors(root, identifier, limit=8):
    path = (root / ROOT / "index.sqlite3").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        row = connection.execute("SELECT vector FROM vectors WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise ValueError("Embedding item ID is unknown")
        vector = np.frombuffer(row[0], dtype="<f4")
        candidates = [
            (float(np.dot(vector, np.frombuffer(stored, dtype="<f4"))), key, json.loads(sources))
            for key, sources, stored in connection.execute(
                "SELECT id, sources, vector FROM vectors WHERE id!=?", (identifier,)
            )
        ]
    ranked = sorted(candidates, key=lambda item: (-item[0], item[1]))[:limit]
    return [
        {"cosine": similarity, "id": key, "sources": sources} for similarity, key, sources in ranked
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--neighbors")
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    if args.neighbors:
        result = neighbors(root, args.neighbors)
    elif args.plan:
        result = {"eligible": len(corpus(root))}
    else:
        with (root / reviews.WORK / "golden.lock").open("a") as lock:
            flock(lock, LOCK_EX | LOCK_NB)
            result = build(root)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
