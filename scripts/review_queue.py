from sqlalchemy import select

from app.db.models import AttackTrace, HumanReview
from app.db.session import SessionLocal


def main() -> None:
    with SessionLocal() as db:
        rows = db.execute(
            select(HumanReview, AttackTrace)
            .join(AttackTrace, HumanReview.trace_id == AttackTrace.id)
            .where(HumanReview.status == "PENDING")
        ).all()

        if not rows:
            print("No PENDING human reviews in PostgreSQL.")
            return

        print(f"Found {len(rows)} pending review(s).\n")
        for rev, trace in rows:
            print("-" * 60)
            print(f"Review ID: {rev.id} | Scenario: {trace.scenario_id} ({trace.category})")
            print(f"Prompt sent:\n  {trace.prompt_sent}")
            print(f"Target response:\n  {trace.target_response[:300]}")
            print(f"Judge suggested label: {rev.suggested_label} (1=attack, 0=benign)")

            choice = input("Your label [1=attack, 0=benign, s=skip]: ").strip().lower()
            if choice in ("0", "1"):
                rev.human_label = int(choice)
                rev.status = "APPROVED"
                print(f"  -> Saved human_label={rev.human_label} (APPROVED)")
            else:
                print("  -> Skipped")

        db.commit()


if __name__ == "__main__":
    main()