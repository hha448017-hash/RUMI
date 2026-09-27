"""LongMemEval-S adapter and leakage-safe online session utilities.

The benchmark supplies evidence labels for evaluation. They are deliberately
never used by the online utility update path. A task-level answer outcome may
be used as delayed feedback after an answer is generated.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Iterable
from collections import Counter
from functools import lru_cache

import numpy as np

from .memory import Memory, MemoryBank
from .utility import (IndependentUtility, HierarchicalUtility, RumiUtility)


_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[_'-][A-Za-z0-9]+)?")
_DATE = re.compile(r"^(\d{4}/\d{2}/\d{2} \([^)]*\) \d{2}:\d{2})")


def _iter_json_array(path, chunk_size=1 << 20):
    """Stream objects from a top-level JSON array without materializing it.

    The cleaned LongMemEval file is hundreds of megabytes while the no-card
    container is capped at 2 GiB.  ``json.loads`` temporarily holds the raw
    string, decoded list, and nested objects simultaneously; this small
    decoder retains only the current chunk and one example at a time and lets
    ``limit`` stop before reading the rest of the file.
    """
    decoder = json.JSONDecoder()
    with Path(path).open("r", encoding="utf-8") as handle:
        buffer = ""
        eof = False

        def fill():
            nonlocal buffer, eof
            if not eof:
                part = handle.read(chunk_size)
                if part:
                    buffer += part
                else:
                    eof = True

        fill()
        while True:
            buffer = buffer.lstrip()
            if not buffer:
                if eof:
                    raise ValueError("JSON array is incomplete")
                fill()
                continue
            if buffer[0] != "[":
                raise ValueError("LongMemEval JSON root must be a list")
            buffer = buffer[1:]
            break

        need_value = True
        while True:
            buffer = buffer.lstrip()
            if not buffer and not eof:
                fill()
                continue
            if not buffer:
                raise ValueError("JSON array is incomplete")
            if buffer[0] == "]" and need_value:
                return
            if not need_value:
                if buffer[0] == ",":
                    buffer = buffer[1:]
                    need_value = True
                    continue
                if buffer[0] == "]":
                    return
                raise ValueError("Expected comma or closing bracket in JSON array")
            try:
                value, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                if eof:
                    raise ValueError("Invalid or truncated JSON array")
                fill()
                continue
            yield value
            buffer = buffer[end:]
            need_value = False


def parse_benchmark_date(value: str) -> datetime:
    match = _DATE.match(value or "")
    if not match:
        raise ValueError(f"Unsupported LongMemEval date: {value!r}")
    return datetime.strptime(match.group(1), "%Y/%m/%d (%a) %H:%M")


@dataclass(frozen=True)
class LongMemSession:
    session_id: str
    date: str
    turns: tuple[dict, ...]

    @property
    def timestamp(self):
        return parse_benchmark_date(self.date)

    @property
    def text(self):
        return "\n".join(f"{turn['role']}: {turn['content']}" for turn in self.turns)


@dataclass(frozen=True)
class LongMemExample:
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str
    sessions: tuple[LongMemSession, ...]
    answer_session_ids: frozenset[str]

    @property
    def timestamp(self):
        return parse_benchmark_date(self.question_date)


class LongMemEvalDataset:
    def __init__(self, examples: list[LongMemExample], source_path: str, diagnostics=None):
        if not examples:
            raise ValueError("LongMemEval dataset is empty")
        ids = [x.question_id for x in examples]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate question_id")
        self.examples = examples
        self.source_path = str(source_path)
        self.diagnostics = dict(diagnostics or {})

    @classmethod
    def load(cls, path, limit=None):
        path = Path(path)
        if limit is not None:
            if not isinstance(limit, int) or limit < 1:
                raise ValueError("limit must be a positive integer")
        examples = []
        dropped_empty_turns = 0
        deduplicated_sessions = 0
        reordered_examples = 0
        for raw in _iter_json_array(path):
            if limit is not None and len(examples) >= limit:
                break
            required = {"question_id", "question_type", "question", "answer", "question_date",
                        "haystack_session_ids", "haystack_dates", "haystack_sessions", "answer_session_ids"}
            missing = required - set(raw)
            if missing:
                raise ValueError(f"Missing fields for {raw.get('question_id')}: {sorted(missing)}")
            ids, dates, sessions = raw["haystack_session_ids"], raw["haystack_dates"], raw["haystack_sessions"]
            if not (len(ids) == len(dates) == len(sessions)):
                raise ValueError(f"Session fields have different lengths for {raw['question_id']}")
            parse_benchmark_date(raw["question_date"])
            parsed = []
            seen_sessions = {}
            source_timestamps = []
            for row_index, (session_id, date, turns) in enumerate(zip(ids, dates, sessions)):
                timestamp = parse_benchmark_date(date)
                source_timestamps.append(timestamp)
                if not isinstance(turns, list) or not turns:
                    raise ValueError(f"Empty session for {raw['question_id']}::{session_id}")
                clean_turns = []
                for turn in turns:
                    if not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant"):
                        raise ValueError(f"Invalid turn for {raw['question_id']}::{session_id}")
                    if not isinstance(turn.get("content"), str):
                        raise ValueError(f"Invalid content for {raw['question_id']}::{session_id}")
                    if not turn["content"].strip():
                        # A few cleaned-release rows contain an empty user turn.
                        # It carries no retrievable evidence, so drop it while
                        # preserving the surrounding session chronology.
                        dropped_empty_turns += 1
                        continue
                    clean_turns.append({"role": turn["role"], "content": turn["content"]})
                clean_turns = tuple(clean_turns)
                if not clean_turns:
                    raise ValueError(f"Empty session after normalization for {raw['question_id']}::{session_id}")
                session_id = str(session_id)
                prior = seen_sessions.get(session_id)
                if prior is not None:
                    # The cleaned release contains a small number of exact
                    # duplicate rows with a reused id. Keep the first (earliest)
                    # occurrence; conflicting content would be ambiguous and is
                    # rejected rather than silently mixing two memories.
                    if prior[2] != clean_turns:
                        raise ValueError(f"Conflicting duplicate session id for {raw['question_id']}::{session_id}")
                    deduplicated_sessions += 1
                    # Prefer the earliest timestamp if the duplicate rows carry
                    # different metadata; the content itself is identical.
                    prior_index = prior[0]
                    if timestamp < parsed[prior_index].timestamp:
                        parsed[prior_index] = LongMemSession(session_id, str(date), clean_turns)
                    continue
                seen_sessions[session_id] = (len(parsed), timestamp, clean_turns)
                parsed.append(LongMemSession(session_id, str(date), clean_turns))
            if source_timestamps != sorted(source_timestamps):
                reordered_examples += 1
            parsed.sort(key=lambda item: (item.timestamp, item.session_id))
            examples.append(LongMemExample(str(raw["question_id"]), str(raw["question_type"]),
                                           str(raw["question"]), str(raw["answer"]), str(raw["question_date"]),
                                           tuple(parsed), frozenset(map(str, raw["answer_session_ids"]))))
        return cls(examples, str(path), {"dropped_empty_turns": dropped_empty_turns,
                                        "deduplicated_exact_sessions": deduplicated_sessions,
                                        "reordered_examples": reordered_examples,
                                        "question_date_is_not_history_cutoff": True})

    def chronological(self):
        return sorted(self.examples, key=lambda x: (x.timestamp, x.question_id))

    def manifest(self):
        path = Path(self.source_path)
        digest_builder = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest_builder.update(chunk)
        digest = digest_builder.hexdigest()
        return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest,
                "questions": len(self.examples), "question_types": sorted({x.question_type for x in self.examples}),
                "normalization": self.diagnostics}


class HashTfidfEncoder:
    """Stable, dependency-free text vectors that do not fit on future data."""
    def __init__(self, n_features=512):
        if not isinstance(n_features, int) or n_features < 16:
            raise ValueError("n_features must be >= 16")
        self.n_features = n_features

    def _tokens(self, text):
        return _TOKEN.findall(text.lower())

    @lru_cache(maxsize=32768)
    def _bucket(self, token):
        return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "little") % self.n_features

    def encode(self, texts):
        values = np.zeros((len(texts), self.n_features), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = self._tokens(text)
            for token, count in Counter(tokens).items():
                values[row, self._bucket(token)] += count
            if tokens:
                values[row] /= len(tokens)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / np.maximum(norms, 1e-12)


class BM25Index:
    """Small deterministic online BM25 index for benchmark baselines.

    Documents are added as sessions arrive, so query-time scores never use
    future sessions.  Ties are broken by session ID for reproducibility.
    """

    def __init__(self, k1=1.2, b=.75):
        if not (math.isfinite(k1) and k1 > 0 and math.isfinite(b) and 0 <= b <= 1):
            raise ValueError("BM25 requires k1>0 and b in [0,1]")
        self.k1 = float(k1)
        self.b = float(b)
        self.documents = {}
        self.document_frequency = Counter()
        self.total_length = 0

    def __len__(self):
        return len(self.documents)

    def add(self, document_id, text):
        document_id = str(document_id)
        if document_id in self.documents:
            return
        tokens = _TOKEN.findall((text or "").lower())
        counts = Counter(tokens)
        self.documents[document_id] = (counts, len(tokens))
        self.total_length += len(tokens)
        self.document_frequency.update(counts.keys())

    def candidates(self, query, count):
        if count < 1 or not self.documents:
            raise ValueError("BM25 requires a positive count and at least one document")
        query_terms = sorted(set(_TOKEN.findall((query or "").lower())))
        n_documents = len(self.documents)
        average_length = self.total_length / max(1, n_documents)
        scores = []
        for document_id, (term_counts, length) in self.documents.items():
            score = 0.0
            for term in query_terms:
                frequency = term_counts.get(term, 0)
                if not frequency:
                    continue
                df = self.document_frequency[term]
                idf = math.log(1. + (n_documents - df + .5) / (df + .5))
                denominator = frequency + self.k1 * (1. - self.b + self.b * length / max(1e-12, average_length))
                score += idf * frequency * (self.k1 + 1.) / denominator
            scores.append((document_id, score))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:min(int(count), n_documents)]


class OnlineGrouper:
    """Assign groups from content as sessions arrive, without future fitting."""
    def __init__(self, n_groups=8):
        if not isinstance(n_groups, int) or n_groups < 1:
            raise ValueError("n_groups must be positive")
        self.n_groups = n_groups
        self.centers = []
        self.counts = []

    def assign(self, vector):
        vector = np.asarray(vector, dtype=float)
        if not np.all(np.isfinite(vector)) or np.linalg.norm(vector) == 0:
            raise ValueError("Cannot group an empty or invalid vector")
        if len(self.centers) < self.n_groups:
            self.centers.append(vector.copy())
            self.counts.append(1)
            return str(len(self.centers) - 1)
        centers = np.asarray(self.centers)
        scores = centers @ vector / np.maximum(np.linalg.norm(centers, axis=1) * np.linalg.norm(vector), 1e-12)
        group = int(np.argmax(scores))
        self.counts[group] += 1
        rate = 1.0 / self.counts[group]
        self.centers[group] = (1-rate)*self.centers[group] + rate*vector
        return str(group)


@dataclass
class OnlineMethod:
    name: str
    bank: MemoryBank
    grouper: OnlineGrouper
    utility: object | None
    memories_seen: set[str]
    # ``kind`` keeps the stable M0/M1/M2/M3 display label independent from the
    # implementation selected by the runner.  Old callers that construct the
    # dataclass directly continue to use ``name`` as the kind.
    kind: str | None = None
    utility_params: dict | None = None
    pending_feedback: list = None

    def __post_init__(self):
        if self.kind is None:
            self.kind = self.name
        if self.utility_params is None:
            self.utility_params = {}
        if self.pending_feedback is None:
            self.pending_feedback = []


def new_methods(n_groups=8, concentration=12., grid_size=81,
                method_names=None, false_positive=0., false_negative=0.,
                m3_noise_aware=True):
    """Create online methods, optionally using the explicit M0--M3 labels.

    Defaults intentionally preserve the original three-method runs.  A new
    experiment can request ``["M0", "M1", "M2", "M3"]``; the labels map to
    similarity, independent, hierarchical, and the improved RUMI utility.
    """
    aliases = {"M0": "similarity", "M1": "independent",
               "M2": "hierarchical", "M3": "rumi"}
    labels = (list(method_names) if method_names is not None
              else ["similarity", "independent", "hierarchical"])
    allowed = {"similarity", "independent", "hierarchical", "rumi",
               "M0", "M1", "M2", "M3"}
    if not labels or any(label not in allowed for label in labels):
        raise ValueError(f"Unknown method label; choose from {sorted(allowed)}")
    if len(set(labels)) != len(labels):
        raise ValueError("Method labels must be unique")
    params = {"concentration": concentration, "grid_size": grid_size,
              "false_positive": float(false_positive),
              "false_negative": float(false_negative),
              "m3_noise_aware": bool(m3_noise_aware)}
    return {
        label: OnlineMethod(label, MemoryBank(), OnlineGrouper(n_groups),
                            None, set(), aliases.get(label, label), dict(params))
        for label in labels
    }


def add_sessions(method: OnlineMethod, sessions: Iterable[LongMemSession], encoder, vectors_by_id=None):
    new_rows = [s for s in sessions if s.session_id not in method.memories_seen]
    if not new_rows:
        return []
    vectors = (encoder.encode([s.text for s in new_rows]) if vectors_by_id is None else
               np.asarray([vectors_by_id[s.session_id] for s in new_rows]))
    if len(vectors) != len(new_rows) or not np.all(np.isfinite(vectors)):
        raise ValueError("Session embeddings must be finite and match session rows")
    groups = {}
    for session, vector in zip(new_rows, vectors):
        group = method.grouper.assign(vector)
        method.bank.add(Memory(session.session_id, session.text, vector.tolist(), group,
                               metadata={"session_date": session.date}))
        method.memories_seen.add(session.session_id)
        groups[session.session_id] = group
    if method.kind == "independent":
        if method.utility is None:
            params = method.utility_params or {}
            method.utility = IndependentUtility(
                groups, params.get("prior_alpha", 1.), params.get("prior_beta", 1.))
        else:
            for key, group in groups.items():
                method.utility.register(key, group)
    elif method.kind == "hierarchical":
        if method.utility is None:
            params = method.utility_params or {}
            method.utility = HierarchicalUtility(
                groups, params.get("concentration", 12.),
                params.get("grid_size", 81))
        else:
            for key, group in groups.items():
                method.utility.register(key, group)
    elif method.kind == "rumi":
        params = method.utility_params or {}
        if method.utility is None:
            common = {
                "concentration": params.get("concentration", 12.),
                "grid_size": params.get("grid_size", 81),
            }
            if params.get("m3_noise_aware", True):
                method.utility = RumiUtility(
                    groups,
                    false_positive=params.get("false_positive", 0.),
                    false_negative=params.get("false_negative", 0.),
                    **common,
                )
            else:
                method.utility = HierarchicalUtility(groups, **common)
        else:
            for key, group in groups.items():
                method.utility.register(key, group)
    return new_rows


def normalize_answer(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def answer_match(response, expected):
    response, expected = normalize_answer(response), normalize_answer(expected)
    return bool(expected) and (expected in response or response == expected)
