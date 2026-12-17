# Iris classification with a decision tree

A small MLOps lab assignment that trains a classifier and evaluates it on flowers the model has not seen during training.

[Training script](app.py) · [Dependencies](requirements.txt)

## Run the experiment

From the repository root, use Python 3.12 in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Read the result

| Stage | What happens |
| --- | --- |
| Input | scikit-learn loads the built-in Iris measurements and species labels. |
| Split | 80% of the records go to training and 20% to testing, with a split seed of 42. |
| Fit | A decision tree learns from the training rows. |
| Evaluate | The script prints the fraction of correctly classified test rows as `Accuracy`. |

The split and classifier share a seed. Stratification holds out ten examples per species. Run `python app.py --seed 42 --report run42.json` to write a new report with accuracy, macro F1, class order, the confusion matrix and feature importance. Choose a fresh filename for each run. Results on one split do not establish generalization across datasets.
