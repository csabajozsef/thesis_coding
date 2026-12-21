"""Write the Cora results table into README.md from results/cora_summary.csv (never typed by hand).

    uv run python scripts/update_readme.py

tests/test_readme_results.py fails if README.md and the CSV disagree.
"""
import pandas as pd

from thesis_embeddings.paths import repo_root, results_dir
from thesis_embeddings.summary import (TUNING_END, TUNING_START, readme_table, readme_tuning_table,
                                       replace_block)


def main() -> None:
    readme = repo_root() / "README.md"
    summary = pd.read_csv(results_dir() / "cora_summary.csv")
    text = replace_block(readme.read_text(encoding="utf-8"), readme_table(summary))
    if TUNING_START in text:
        text = replace_block(text, readme_tuning_table(summary), TUNING_START, TUNING_END)
    readme.write_text(text, encoding="utf-8")
    print(readme_table(summary))


if __name__ == "__main__":
    main()
