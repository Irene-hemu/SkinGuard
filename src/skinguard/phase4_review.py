"""Local, isolated import of independent human Phase 4 reviews."""
import csv
from hashlib import sha256
from hmac import compare_digest
import io
import json
import os
from pathlib import Path
from secrets import token_urlsafe
from tempfile import NamedTemporaryFile

from .data import load_json
from .phase3_monet import MONET
from .runtime import SECOND
from .store import Problem

KINDS = ("monet", "medrag")
RATERS = ("A", "B")
CONCEPT_DECISIONS = {"present", "absent", "uncertain", "not_applicable"}
RAG_FIELDS = ("answers_question", "photo_applicable", "supports_executable_check",
              "overreaches", "citation_locatable", "correct_refusal_or_downgrade")
RAG_DECISIONS = {"yes", "no", "uncertain", "not_applicable"}
RAG_ACTION_FIELDS = {"dino_action": SECOND, "monet_action": MONET}
RAG_POSITIVE_FIELDS = ("answers_question", "photo_applicable", "supports_executable_check",
                       "citation_locatable")


def create_private_json(path, data):
    """Publish a new complete record atomically, with existing data immutable."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as temp:
        json.dump(data, temp, ensure_ascii=False)
        temp.flush()
        os.link(temp.name, path)


class ReviewStore:
    def __init__(self, root):
        self.root = Path(root)
        self.vault = self.root / "phase4/medical_review"
        self.annotation = (self.root / "phase3/monet/annotation"
                           / "policy_validation-8781a7d7f52c8dfc")

    def initialize(self):
        path = self.vault / "tokens.json"
        try:
            create_private_json(path, {rater: token_urlsafe(32) for rater in RATERS})
        except FileExistsError:
            pass

    def identity(self, token):
        if not isinstance(token, str) or not token.isascii() or not 30 <= len(token) <= 100:
            raise Problem("REVIEW_UNAUTHORIZED", "请使用独立审核凭据", 401)
        try:
            tokens = load_json(self.vault / "tokens.json")
        except FileNotFoundError:
            raise Problem("REVIEW_NOT_PREPARED", "尚未初始化本地审核工作区", 409) from None
        rater = next((rater for rater, stored in tokens.items() if compare_digest(stored, token)), None)
        if rater not in RATERS:
            raise Problem("REVIEW_UNAUTHORIZED", "审核凭据无效", 401)
        return rater

    @staticmethod
    def validate_scope(rater, kind):
        if rater not in RATERS or kind not in KINDS:
            raise Problem("REVIEW_KIND_INVALID", "审核类型无效", 400)

    def template(self, rater, kind):
        self.validate_scope(rater, kind)
        path = (self.annotation / f"rater_{rater}.csv" if kind == "monet"
                else self.vault / f"medrag/private_{rater}/medrag.csv")
        if not path.is_file():
            raise Problem("REVIEW_NOT_PREPARED", "审核表尚未准备", 409)
        # Always return a fresh blank copy, even if an earlier local worksheet
        # has been filled in place. Never publish either person's answers.
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fields = ("decision","notes") if kind == "monet" else (*RAG_FIELDS, *RAG_ACTION_FIELDS, "notes")
            buffer = io.StringIO()
            headers = list(reader.fieldnames)
            if kind == "medrag":
                headers.extend(field for field in RAG_ACTION_FIELDS if field not in headers)
            writer = csv.DictWriter(buffer, fieldnames=headers)
            writer.writeheader()
            writer.writerows(row | {field: "" for field in fields} for row in reader)
        return buffer.getvalue()

    def parse(self, rater, kind, csv_text):
        if not isinstance(csv_text, str) or len(csv_text) > 1024 * 1024:
            raise Problem("REVIEW_CSV_INVALID", "请提交完整的 UTF-8 CSV 表", 400)
        keys = ("case_token", "concept_id") if kind == "monet" else ("question_id", "source_id")
        fields = ("decision",) if kind == "monet" else (*RAG_FIELDS, *RAG_ACTION_FIELDS)
        statuses = CONCEPT_DECISIONS if kind == "monet" else RAG_DECISIONS
        base = csv.DictReader(io.StringIO(self.template(rater, kind)))
        expected = {tuple(row[k] for k in keys) for row in base}
        reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")), strict=True)
        if reader.fieldnames != base.fieldnames:
            raise Problem("REVIEW_CSV_INVALID", "CSV 表头与对应审核模板不一致", 400)
        results = []
        materials = {}
        try:
            for row in reader:
                key = tuple(row[k] for k in keys)
                if key not in expected or None in row:
                    raise Problem("REVIEW_CSV_INVALID", "表中有未知或重复审核项目", 400)
                expected.remove(key)
                if any(row[f] not in statuses for f in fields) or row["notes"] is None or len(row["notes"]) > 2000:
                    raise Problem("REVIEW_CSV_INVALID", "审核判定缺失、格式有误或备注过长", 400)
                record = {field: row[field] for field in (*keys, *fields, "notes")}
                if kind == "medrag" and row["source_id"]:
                    question, source = key
                    if question not in materials:
                        materials[question] = self.question(question)
                    material = materials[question]
                    entry = next((e for e in material["evidence"] if e["source_id"] == source), None)
                    if entry is None or not material.get("source_version"):
                        raise Problem("REVIEW_MATERIAL_STALE", "文献审核材料已更新，请重新取得材料", 409)
                    record.update(query_intent=material["query_intent"], source_version=material["source_version"],
                                  modality=material["modality"],
                                  material_sha256=sha256(json.dumps({
                                      "question": material["question"], "modality": material["modality"],
                                      "query_intent": material["query_intent"], "evidence": entry,
                                  }, ensure_ascii=False, sort_keys=True).encode()).hexdigest())
                results.append(record)
        except csv.Error:
            raise Problem("REVIEW_CSV_INVALID", "CSV 引号或分隔格式不正确", 400) from None
        if expected:
            raise Problem("REVIEW_CSV_INCOMPLETE", "审核表缺少条目", 400)
        return results

    def submission_path(self, rater, kind):
        self.validate_scope(rater, kind)
        return self.vault / "submissions" / rater / f"{kind}.json"

    def receipt(self, rater, kind):
        path = self.submission_path(rater, kind)
        if not path.is_file():
            return None
        return {"count": len(load_json(path)), "sha256": sha256(path.read_bytes()).hexdigest()}

    def write_submission(self, rater, kind, records):
        path = self.submission_path(rater, kind)
        try:
            create_private_json(path, records)
        except FileExistsError:
            raise Problem("REVIEW_ALREADY_SUBMITTED", "该审核已封存", 409) from None
        return self.receipt(rater, kind)

    def image_case(self, token):
        mapping_path = self.annotation / "blinded_review_case_mapping.json"
        case = (load_json(mapping_path).get(token) if mapping_path.is_file() else None)
        if not case or case["split"] != "policy_validation":
            raise Problem("REVIEW_CASE_NOT_FOUND", "未找到盲标照片", 404)
        return case["local_case_id"]

    def question(self, question_id):
        path = self.vault / "medrag/local_review_material.json"
        material = load_json(path) if path.is_file() else []
        result = next((row for row in material if row["question_id"] == question_id), None)
        if result is None:
            raise Problem("REVIEW_QUESTION_NOT_FOUND", "未找到审核问题", 404)
        return result


def shared_reviewed_tools(left, right):
    """Require both reviewers to support the same tool on the same evidence."""
    for field in ("question_id", "source_id", "source_version", "query_intent", "material_sha256"):
        if not left.get(field) or left[field] != right.get(field):
            return set()
    for row in (left, right):
        if (row.get("modality") != "clinical_photo" or row.get("overreaches") != "no"
                or any(row.get(field) != "yes" for field in RAG_POSITIVE_FIELDS)):
            return set()
    return {tool for field, tool in RAG_ACTION_FIELDS.items()
            if left.get(field) == right.get(field) == "yes"}


def reviewed_rag_actions(store, *, development_only=False):
    """Keep held responses out of the mapping used for development."""
    if not all(store.receipt(rater, "medrag") for rater in RATERS):
        return {}
    left, right = (load_json(store.submission_path(rater, "medrag")) for rater in RATERS)
    by_source = {(r["question_id"], r["source_id"]): r for r in right}
    mapping = {}
    for row in left:
        if development_only and not row["question_id"].startswith("historical-"):
            continue
        other = by_source.get((row["question_id"], row["source_id"]), {})
        shared = shared_reviewed_tools(row, other)
        if shared:
            key = (row["source_id"], row["source_version"], row["query_intent"])
            mapping.setdefault(key, set()).update(shared)
    return mapping
