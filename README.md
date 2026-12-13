# MALIS Project 2: Fishing Trip

Code for MALIS Project 2 by Bouazza Soulaimen, Adhitya Kiran and Shubham Kumar, team 23 at
EURECOM. `agents.py` holds the planner and the learning agents, and `experiment.ipynb` runs every
experiment of the report.

## Prerequisites

| Tool  | Check             | If missing                                               |
| ----- | ----------------- | -------------------------------------------------------- |
| conda | `conda --version` | Install Miniforge from https://conda-forge.org/download/ |

The environment created below brings Python 3.12, numpy, matplotlib and Jupyter. Nothing else is
needed. Creating it requires an internet connection.

## Setup

Unzip the submission, then run these commands. Replace `<submission folder>` with the folder that
holds `agents.py`.

```bash
cd <submission folder>

# Create the environment
conda create -n malis python=3.12 numpy matplotlib jupyter -y

# Turn the environment on
conda activate malis
```

## Running the experiments

```bash
cd <submission folder>

# Turn the environment on
conda activate malis

# Run the notebook from top to bottom and save its outputs
jupyter nbconvert --to notebook --execute experiment.ipynb --output experiment.ipynb
```

The run takes about two and a half minutes and writes the results back into
`experiment.ipynb`. Part IV is the slow part: it trains twenty agents for 20000 days each.

To work interactively instead, open the notebook in the browser, then use Kernel, Restart and Run
All:

```bash
cd <submission folder>

# Turn the environment on
conda activate malis

# Open the notebook in the browser
jupyter notebook experiment.ipynb
```

## Files

The notebook imports by plain name, so `trip.py`, `agents.py` and `experiment.ipynb` must stay in
one folder.

| Path                           | Content                                       |
| ------------------------------ | --------------------------------------------- |
| `trip.py`                      | The provided simulator                        |
| `agents.py`                    | `BestPlan`, `QLearningAgent` and `SARSAAgent` |
| `experiment.ipynb`             | All experiments and figures                   |
| `report.pdf`                   | The report                                    |
| `MALIS_Project2_statement.pdf` | The assignment handout                        |
| `play.html`                    | The provided browser game, opened on its own  |

Two values at the top of the notebook control every run.

| Name   | Value | Meaning                                                          |
| ------ | ----- | ---------------------------------------------------------------- |
| `TEAM` | 23    | Team number, which selects the bay. Every report result uses it. |
| `SEED` | 0     | Base seed. A run of five agents uses `SEED` to `SEED + 4`.       |

> [!NOTE]
> The notebook creates `figures/` on its first run and writes the report's seven figures into it.
> The folder does not need to exist beforehand.

## Cleanup

```bash
# Turn the environment off
conda deactivate

# Delete the environment
conda env remove -n malis -y
```
