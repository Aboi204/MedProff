from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from typing import Any
from xml.etree import ElementTree as ET

CLAIM_CATEGORIES = (
    "EMERGENCY_PRIORITY",
    "ORGAN_ENZYME_PATHWAY",
    "ANATOMICAL_SPATIAL_RELATION",
    "NUMERIC_CUTOFF_DOSE",
    "CONTRAINDICATION_SAFETY",
    "DIAGNOSTIC_INITIAL_VS_GOLD",
    "MICRO_PATH_HALLMARK",
)

_STIFF_MSA_PHRASES = (
    "علاوة على ذلك",
    "مما يؤدي إلى",
    "يتضح جلياً",
    "تجدر الإشارة",
    "جدير بالذكر",
    "وبالتالي فإن",
)

_LAY_DOWNGRADE_TERMS = (
    "stretch marks",
    "water pill",
    "swelling",
    "cross-eyed",
    "lazy eye",
)

_PROTECTED_ACRONYMS = (
    "PEPCK",
    "GLUT4",
    "NKCC2",
    "ENaC",
    "HSP90",
    "G6PD",
    "RAAS",
    "ACE",
    "ARB",
)


def _http_get_text(url: str, timeout_sec: int = 15) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MedProff-FactChecker/2.0 (academic-verification; $0-tier)"},
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return resp.read().decode("utf-8", errors="replace")


def query_ncbi_statpearls(
    query: str,
    max_results: int = 3,
    timeout_sec: int = 15,
) -> list[dict[str, str]]:
    """Query free NCBI E-utilities for StatPearls[Book] prose abstracts and PubMed reviews ($0)."""
    q = (query or "").strip()
    if not q:
        return []
    results: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    def _fetch_pubmed_query(pubmed_term: str, limit: int, source_label: str) -> None:
        try:
            esearch_url = (
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
                f"?db=pubmed&term={urllib.parse.quote(pubmed_term)}&retmax={limit}&retmode=json"
            )
            esearch = json.loads(_http_get_text(esearch_url, timeout_sec=timeout_sec))
            pmids = [str(p) for p in ((esearch.get("esearchresult") or {}).get("idlist") or []) if str(p) not in seen_ids]
            if not pmids:
                return
            time.sleep(0.35)
            id_str = ",".join(pmids[:limit])
            fetch_url = (
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                f"?db=pubmed&id={id_str}&retmode=xml"
            )
            xml_raw = _http_get_text(fetch_url, timeout_sec=timeout_sec)
            root = ET.fromstring(xml_raw)
            for book_art in root.findall(".//PubmedBookArticle"):
                pmid = (book_art.findtext(".//BookDocument/PMID") or "").strip()
                title = (book_art.findtext(".//BookDocument/ArticleTitle") or "").strip()
                abs_parts = [
                    "".join(ab.itertext()).strip()
                    for ab in book_art.findall(".//Abstract/AbstractText")
                ]
                abstract = " ".join(p for p in abs_parts if p)[:1200]
                if pmid and pmid not in seen_ids and (title or abstract):
                    seen_ids.add(pmid)
                    results.append(
                        {
                            "source": source_label,
                            "id": pmid,
                            "title": title,
                            "snippet": abstract or title,
                        }
                    )
            for art in root.findall(".//PubmedArticle"):
                pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
                title = (art.findtext(".//ArticleTitle") or "").strip()
                abs_parts = [
                    "".join(ab.itertext()).strip()
                    for ab in art.findall(".//Abstract/AbstractText")
                ]
                abstract = " ".join(p for p in abs_parts if p)[:1200]
                if pmid and pmid not in seen_ids and (title or abstract):
                    seen_ids.add(pmid)
                    results.append(
                        {
                            "source": source_label,
                            "id": pmid,
                            "title": title,
                            "snippet": abstract or title,
                        }
                    )
        except Exception:
            pass

    # 1. Primary: PubMed StatPearls[Book] (returns full textbook prose abstracts)
    _fetch_pubmed_query(f"({q}) AND StatPearls[Book]", max_results, "PubMed_StatPearls_Book")

    # 2. Secondary: PubMed Review[pt] fallback if StatPearls didn't fill max_results
    if len(results) < max_results:
        time.sleep(0.35)
        _fetch_pubmed_query(f"({q}) AND Review[pt]", max_results - len(results), "PubMed_Review")

    # 3. Tertiary: NCBI Bookshelf esummary fallback
    if len(results) < max_results:
        try:
            time.sleep(0.35)
            need = max_results - len(results)
            term = urllib.parse.quote(f"({q}) AND statpearls[book]")
            esearch_url = (
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
                f"?db=books&term={term}&retmax={need}&retmode=json"
            )
            esearch = json.loads(_http_get_text(esearch_url, timeout_sec=timeout_sec))
            ids = [str(x) for x in ((esearch.get("esearchresult") or {}).get("idlist") or [])]
            if ids:
                time.sleep(0.35)
                sum_url = (
                    f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
                    f"?db=books&id={','.join(ids[:need])}&retmode=json"
                )
                summary = json.loads(_http_get_text(sum_url, timeout_sec=timeout_sec))
                res_map = summary.get("result") or {}
                for bid in ids[:need]:
                    item = res_map.get(bid) or {}
                    if isinstance(item, dict) and item.get("title") and bid not in seen_ids:
                        seen_ids.add(bid)
                        results.append(
                            {
                                "source": "NCBI_Bookshelf_StatPearls",
                                "id": bid,
                                "title": str(item.get("title") or "").strip(),
                                "snippet": str(item.get("text") or item.get("title") or "").strip()[:500],
                            }
                        )
        except Exception:
            pass

    return results[:max_results]


def query_openfda_drug_label(drug_name: str, timeout_sec: int = 15) -> dict[str, Any]:
    """Query free OpenFDA drug label endpoint for verified indications/contraindications/warnings."""
    drug = (drug_name or "").strip()
    if not drug:
        return {}
    for field in ("openfda.generic_name", "openfda.substance_name", "openfda.brand_name"):
        try:
            q = urllib.parse.quote(f'{field}:"{drug}"')
            url = f"https://api.fda.gov/drug/label.json?search={q}&limit=1"
            payload = json.loads(_http_get_text(url, timeout_sec=timeout_sec))
            rows = payload.get("results") or []
            if not rows:
                continue
            row = rows[0]
            out: dict[str, Any] = {
                "drug": drug,
                "matched_field": field,
            }
            for sec in (
                "boxed_warning",
                "contraindications",
                "indications_and_usage",
                "warnings_and_cautions",
                "adverse_reactions",
            ):
                val = row.get(sec)
                if isinstance(val, list) and val:
                    out[sec] = re.sub(r"\s+", " ", str(val[0])).strip()[:500]
            return out
        except Exception:
            continue
    return {}


def format_dual_framing(tier: str, **kwargs: str) -> str:
    """Render exact Egyptian Academic Dual-Framing notice for Tier A safety or Tier B guideline shift."""
    t = str(tier or "").strip().upper()
    if t == "A":
        pdf_int = str(kwargs.get("pdf_intervention") or "").strip()
        emerg = str(kwargs.get("emergency") or "").strip()
        modern_first = str(kwargs.get("modern_first_line") or "").strip()
        return (
            f"وقفة أمان مهمة جداً هنا: الورق بيذكر {pdf_int} في حالة {emerg}، وده دوره مساعد؛ "
            f"لكن أوعى تنسى عملياً إن المنقذ الأول والوحيد اللي بيوقف الخطر فوراً هو "
            f"{modern_first}، وبعدها نكمّل بـ {pdf_int}."
        )
    if t == "B":
        pdf_term = str(kwargs.get("pdf_term") or "").strip()
        pdf_role = str(kwargs.get("pdf_role") or "").strip()
        modern_term = str(kwargs.get("modern_term") or "").strip()
        reason = str(kwargs.get("causal_reason") or "").strip()
        return (
            f"نقطة فرق صغيرة بين الامتحان والعيادة: الورق بتاعك مصنّف {pdf_term} كـ "
            f"{pdf_role}—فالتزم بيها في سؤال الـ MCQ؛ لكن في الـ guidelines الحديثة دلوقتي بنفضل "
            f"{modern_term} عشان {reason}."
        )
    raise ValueError(f"Unsupported dual-framing tier: {tier!r}")


def anti_downgrade_guard(original_span: str, replacement_span: str) -> tuple[bool, str]:
    """Reject patches that strip technical English terms, over-expand acronyms, or inject stiff MSA."""
    orig = (original_span or "").strip()
    repl = (replacement_span or "").strip()
    if not orig or not repl:
        return False, "empty_span"

    repl_low = repl.lower()
    orig_low = orig.lower()
    for lay in _LAY_DOWNGRADE_TERMS:
        if lay in repl_low and lay not in orig_low:
            return False, f"lay_downgrade:{lay}"

    for acr in _PROTECTED_ACRONYMS:
        if re.search(rf"\b{re.escape(acr)}\b", orig) and not re.search(rf"\b{re.escape(acr)}\b", repl):
            if len(repl.split()) > len(orig.split()) or len(repl) > len(orig) + 8:
                return False, f"acronym_overexpanded:{acr}"

    for msa in _STIFF_MSA_PHRASES:
        if msa in repl and msa not in orig:
            return False, f"stiff_msa:{msa}"

    return True, "ok"


def apply_fact_check_verdicts(
    clean_script: str,
    verdicts: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Apply Verify-or-Prune verdicts deterministically with anti-downgrade & HVR halt checks."""
    text = str(clean_script or "")
    patches_applied = 0
    pruned_count = 0
    dual_framed_count = 0
    rejected_patches: list[dict[str, str]] = []
    human_verify_required: list[dict[str, Any]] = []
    verified_ok_count = 0

    for item in verdicts or []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "").strip().upper()
        provenance = str(item.get("provenance") or "L1_PDF").strip()
        category = str(item.get("category") or "").strip()

        if status == "VERIFIED_OK":
            verified_ok_count += 1
            continue

        if status == "VERIFIED_CONTRADICTION":
            quote = str(item.get("evidence_quote") or "").strip()
            find_s = str(item.get("find") or "")
            repl_s = str(item.get("replace") or "")
            if not quote:
                rejected_patches.append({"find": find_s, "reason": "missing_evidence_quote"})
                continue
            ok, why = anti_downgrade_guard(find_s, repl_s)
            if not ok:
                rejected_patches.append({"find": find_s, "reason": why})
                continue
            pos = text.find(find_s)
            if pos != -1:
                text = text[:pos] + repl_s + text[pos + len(find_s) :]
                patches_applied += 1
            else:
                rejected_patches.append({"find": find_s, "reason": "span_not_found"})
            continue

        if status in {"DUAL_FRAME_TIER_A", "DUAL_FRAME_TIER_B"}:
            tier = "A" if status.endswith("_A") else "B"
            anchor = str(item.get("anchor_span") or item.get("find") or "")
            notice = format_dual_framing(tier, **(item.get("template_args") or {}))
            if notice in text:
                continue
            pos = text.find(anchor) if anchor else -1
            if pos != -1:
                insert_at = pos + len(anchor)
                text = f"{text[:insert_at]} {notice} {text[insert_at:]}"
                dual_framed_count += 1
            else:
                rejected_patches.append({"find": anchor, "reason": "dual_frame_anchor_not_found"})
            continue

        if status == "UNVERIFIED_L2_ADDED":
            action = str(item.get("action") or "halt").strip().lower()
            find_s = str(item.get("find") or "")
            if action == "prune" and find_s and find_s in text:
                text = text.replace(find_s, "", 1)
                text = re.sub(r"[ \t]{2,}", " ", text)
                pruned_count += 1
            else:
                human_verify_required.append(
                    {
                        "flag": "[HUMAN_VERIFY_REQUIRED]",
                        "provenance": provenance,
                        "category": category,
                        "claim": str(item.get("claim") or find_s),
                        "find": find_s,
                    }
                )

    halt_tts = len(human_verify_required) > 0
    report = {
        "verified_ok_count": verified_ok_count,
        "patches_applied": patches_applied,
        "pruned_count": pruned_count,
        "dual_framed_count": dual_framed_count,
        "rejected_patches": rejected_patches,
        "human_verify_required": human_verify_required,
        "halt_tts": halt_tts,
        "unverified_l2_remaining": len(human_verify_required),
    }
    return text.strip(), report
