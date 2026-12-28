from pathlib import Path

from src.loader import load_transactions
from src.scoring import analyze

ROOT = Path(__file__).resolve().parent


def main() -> None:
    df = load_transactions(ROOT / "transactions.csv")
    result = analyze(df)
    out = ROOT / "results.csv"
    result["results"].to_csv(out, index=False)
    high = int((result["results"]["risk_score"] >= 70).sum())
    print(f"saved {out.name}: {len(result['results'])} rows, high risk {high}")
    print(f"chains found: {len(result['chains'])}")


if __name__ == "__main__":
    main()
