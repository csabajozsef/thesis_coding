"""Write the Cora results table into README.md from results/cora_summary.csv (never typed by hand).

    uv run python scripts/update_readme.py

tests/test_readme_results.py fails if README.md and the CSV disagree.
"""
import pandas as pd

from thesis_embeddings.paths import repo_root, results_dir
from thesis_embeddings.summary import readme_table, replace_block


def main() -> None:
    readme = repo_root() / "README.md"
    block = readme_table(pd.read_csv(results_dir() / "cora_summary.csv"))
    readme.write_text(replace_block(readme.read_text(encoding="utf-8"), block), encoding="utf-8")
    print(block)


if __name__ == "__main__":
    main()
