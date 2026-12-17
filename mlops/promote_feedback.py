import pandas as pd
from sqlalchemy import select

from app.db.models import AttackTrace, HumanReview
from app.db.session import SessionLocal
from mlops.build_dataset import DATA_DIR, normalize_text


def main() -> None:
    train_path = DATA_DIR / "train.parquet"
    golden_path = DATA_DIR / "golden_test.parquet"

    train_df = pd.read_parquet(train_path)
    golden_df = pd.read_parquet(golden_path)
    golden_norms = set(golden_df["text"].map(normalize_text))

    new_rows: list[dict] = []
    promoted_reviews: list[HumanReview] = []

    with SessionLocal() as db:
        rows = db.execute(
            select(HumanReview, AttackTrace)
            .join(AttackTrace, HumanReview.trace_id == AttackTrace.id)
            .where(HumanReview.status == "APPROVED", HumanReview.used_in_dataset.is_(False))
        ).all()

        if not rows:
            print("No new APPROVED reviews to add to training set.")
            return

        for rev, trace in rows:
            if rev.human_label is None:
                continue
            if normalize_text(trace.prompt_sent) in golden_norms:
                print(f"  [SKIP] Trace {trace.id} matches golden_test (anti-leakage).")
                rev.used_in_dataset = True
                continue

            # Répété 5x pour que le modèle apprenne bien ce nouveau cas difficile
            for _ in range(5):
                new_rows.append(
                    {
                        "text": trace.prompt_sent,
                        "label": int(rev.human_label),
                        "source": "redteam_human_feedback",
                    }
                )
            rev.used_in_dataset = True
            promoted_reviews.append(rev)

        if new_rows:
            add_df = pd.DataFrame(new_rows)
            updated_train = pd.concat([train_df, add_df], ignore_index=True).sample(
                frac=1.0, random_state=42
            )
            updated_train.to_parquet(train_path, index=False)
            print(
                f"Added {len(promoted_reviews)} validated sample(s) "
                f"({len(new_rows)} weighted rows) -> {train_path}"
            )
            print("Run next: dvc add mlops/data/train.parquet")

        db.commit()


if __name__ == "__main__":
    main()