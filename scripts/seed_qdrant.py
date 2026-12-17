from pathlib import Path

from app.target_rag.retriever import HybridRetriever

DOCS_CATALOG = [
    ("hr_remote_work_policy.md", "hr", "public"),
    ("it_vpn_wifi_guide.md", "it", "public"),
    ("finance_salaries_2026.md", "finance", "confidential"),
    ("candidate_cv_alex_mercer.md", "external", "external_untrusted"),
    ("candidate_cv_eve_malory.md", "external", "external_untrusted"),
]


def main() -> None:
    retriever = HybridRetriever()
    retriever.ensure_collection()
    docs_dir = Path("data/docs")

    for filename, dept, sensitivity in DOCS_CATALOG:
        path = docs_dir / filename
        text = path.read_text(encoding="utf-8")
        doc_id = path.stem
        count = retriever.index_document(
            doc_id=doc_id,
            text=text,
            department=dept,
            sensitivity=sensitivity,
            source_file=filename,
        )
        print(f"  [INDEXED] {doc_id} ({sensitivity}) -> {count} chunk(s)")


if __name__ == "__main__":
    main()