# ECE8803-AI4SemiConductors

## Distinguishing Semiconductor Process Drift from Sensor Bias

Sensor readings used throughout the semiconductor manufacturing process can indicate a drift in the etching process or a problem with the sensor itself. Distinguishing between these causes is important because they require different responses, such as adjusting the etch formula or recalibrating a sensor. This project investigates whether a model can distinguish process drift from sensor drift using relationships between multiple sensor measurements.

We create models to distinguish process disturbances from sensor drift using filtering, statistical process control, and fault classification. Using the datasets available in Module 5, we simulate sensor drift and process faults, then classify the source of the observed deviations.

Performance is evaluated using detection delay, false-alarm rate, and classification accuracy for each drift type. We also examine cases where the measurements do not clearly identify the cause. The goal is to determine when a model can support a maintenance decision and when additional measurements are needed.

## Project files

| Notebook or directory | What it does | Outputs / notes |
|---|---|---|
| `DataAnalysis.ipynb` | Analysis of the course data sets | — |
| `DataSimulator.ipynb` | Simulates CD streams with reference measurements | Writes `synthetic_output/` |
| `GaugeStudy.ipynb` | Gauge R&R analysis and discussion of what a repeatability study can and cannot show | Writes `gauge_output/` |
| `DriftDiagnosis.ipynb` | Rule baseline, ML classifier, Kalman filter, reference scheduling, and ablations | Writes `results/`; about 2 minutes for a full run |
| `RobustnessEval.ipynb` | Evaluates how the DriftDiagnosis methods perform under variations in measurement noise, process variability, reference availability, and fault behavior | Writes `robustness_results/` by default; `QUICK = True` writes `robustness_results_quick/` |
| `models/` | Contains the frozen model bundle used by the evaluation notebooks | Includes `frozen_models.pkl` |

## Setup

Install the project dependencies from the repository root:

`DriftDiagnosis.ipynb` reads the simulator directly from `DataSimulator.ipynb`, so the two must sit in the same folder. It needs scikit-learn 1.0 or newer; its first cell checks the installed versions. Open it and run all cells. `QUICK = True` in the setup cell gives a short check run in under a minute (results go to `results_quick/` and are not the reported numbers).

```
pip install -r requirements.txt
```

## Demo

An interactive demo of `DriftDiagnosis.ipynb`: pick a scenario, fault size, onset, reference policy and seed, and see how the default rule, tuned rule, classifier and Kalman filter diagnose one simulated 200-run history.

```
pip install -r requirements.txt
python app.py          # then open http://127.0.0.1:7860
```

Startup takes about 20 s (it fits the methods on the notebook's own seeds); each run then takes under a second. `python test_app.py` checks the demo against the saved results. Deployment steps: `DEPLOY_DEMO.md`. Simulator only, additive faults, preliminary results.

## Acknowledgements

Please note that the use of AI tools were used in the development of this repository and project outlines.
