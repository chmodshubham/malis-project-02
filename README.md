# MALIS Project 2: Fishing Trip

Team 23. Bouazza Soulaimen, Adhitya Kiran, Shubham Kumar, EURECOM.

Code and experiments for MALIS Project 2. `agents.py` holds the planner and the learning agents,
and `experiment.ipynb` runs every experiment and produces every figure quoted in the report.

## Prerequisites

conda, from Miniforge, Miniconda or Anaconda. Check it with `conda --version`. Only NumPy,
Matplotlib and Jupyter are needed, and the next section installs them.

## Deployment

Create the environment and enter the project folder. `Project-02` below is the folder that holds
`agents.py`, so use whatever name the zip unpacked to.

```bash
# Create the environment
conda create -n malis python=3.12 numpy matplotlib jupyter -y

# Activate it
conda activate malis

# Go to the folder that holds agents.py
cd Project-02
```

Execute the notebook from start to finish and save the outputs:

```bash
# Run every cell in order, writing the results back into the notebook
jupyter nbconvert --to notebook --execute experiment.ipynb --output experiment.ipynb
```

To work through it by hand instead:

```bash
# Open the notebook in a browser
jupyter notebook experiment.ipynb
```

> [!NOTE]
> A full run takes about three minutes. Part IV trains twenty agents for 20000 days each.

## Configuration

The notebook expects these three files beside it.

| Path               | Contents                                       |
| ------------------ | ---------------------------------------------- |
| `trip.py`          | Provided simulator. Not modified.              |
| `agents.py`        | `BestPlan`, `QLearningAgent` and `SARSAAgent`. |
| `experiment.ipynb` | Every experiment in the report.                |

> [!NOTE]
> The notebook creates `figures/` on its first run and writes the report's seven figures into it.
> The folder does not need to be present beforehand.

Two values at the top of the notebook control everything else.

| Name   | Value | Meaning                                                                            |
| ------ | ----- | ---------------------------------------------------------------------------------- |
| `TEAM` | 23    | Our team number, which selects the bay. Every result in the report is on this bay. |
| `SEED` | 0     | Base seed. Runs of five agents use `SEED` to `SEED + 4`.                           |

## Cleanup

```bash
# Leave the environment
conda deactivate

# Remove it
conda env remove -n malis -y
```
