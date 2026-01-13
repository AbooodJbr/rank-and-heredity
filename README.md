# Uncertainty (CS50 AI)

Two small Python exercises exploring probabilistic reasoning:

- **pagerank/**: estimates PageRank scores for a corpus of linked HTML pages by sampling and by iterative convergence.
- **heredity/**: computes posterior probabilities for inheriting a genetic trait across a family tree using joint probability enumeration.

## Requirements

- Python 3.8+
- Standard library only; no third-party packages required.

## Usage

### PageRank

1. Place or select a corpus folder containing `.html` files (see `pagerank/corpus*` samples).
2. Run:

   ```bash
   python pagerank/pagerank.py pagerank/corpus0
   ```

3. The script prints PageRank estimates from sampling and iteration.

### Heredity

1. Provide a CSV with columns `name,mother,father,trait` (see `heredity/data/`).
2. Run:

   ```bash
   python heredity/heredity.py heredity/data/family0.csv
   ```

3. The script outputs normalized probabilities for each person's gene count and trait presence.

## Notes

- Both programs include docstrings and inline comments for clarity.
- Randomness in PageRank sampling means results vary slightly between runs; increase `SAMPLES` for smoother estimates.
- No GUI is included; these are command-line utilities by design.
