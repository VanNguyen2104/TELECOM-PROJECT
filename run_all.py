"""Entry point to regenerate all Topic 1 figures and metrics tables."""

from pathlib import Path
import numpy as np


def main() -> None:
    """Run the Topic 1 simulation pipeline with a fixed seed."""
    seed = 42
    rng = np.random.default_rng(seed)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # TODO: Connect modules from src/line_coding_lab/ once implemented
    _ = rng
    print("Initialized run_all.py successfully.")


if __name__ == "__main__":
    main()
```[cite: 3]
