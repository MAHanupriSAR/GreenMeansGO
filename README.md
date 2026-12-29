# Green Means Go? Code

| File | What it does |
|---|---|
| `replicate.py` | Runs the analysis: Table 1, Table 2, Figure 2 and the numbers in the text |
| `honest_ci.R` | The two honest confidence intervals in Section 5 |
| `results.csv` | All results from `replicate.py` |
| `figure2.png` | Figure 2 from `replicate.py` |
| `requirements.txt` | Python package versions |

## Run it

1. Install Python 3.13 and open a terminal in this folder.
2. `pip install -r requirements.txt`
3. `python replicate.py`

The script downloads the dataset on the first run. To use your own Kaggle download:

    python replicate.py --data "Video_Games_Sales_as_at_22_Dec_2016.csv"

## Honest intervals (R)

Run `replicate.py` first, then in R, from this folder:

    install.packages("RDHonest")      # or: remotes::install_github("kolesarm/RDHonest")
    source("honest_ci.R")

RDHonest asks for R 4.5 or later.

## Method

- Cutoff 74.5, h = 9 (scores 66-83), triangular weights, separate slopes, standard errors clustered by title.
- Fixed effects: platform, release year, genre. Row 9 uses title and platform instead.
- Likely merge errors: duplicated name-platform rows, or names whose release years are 3+ years apart (48 rows).
- Row 14's permutation p-value is simulated (5,000 draws, fixed seed).