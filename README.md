# ECE8803-AI4SemiConductors

## Distinguishing Semiconductor Process Drift from Sensor Bias

Sensor readings used throughout the semiconductor manufacturing process can indicate a drift in the etching process or a problem with the sensor itself. Distinguishing between these causes is important because they require different responses, such as adjusting the etch formula or recalibrating a sensor. This project will investigate whether a model can distinguish process drift from sensor drift using relationships between multiple sensor measurements.

We will create a model to distinguish between process disturbances and sensor drift using filtering, SPC, and fault classification. Using the datasets available in Module 5, we will create scenarios to simulate sensor drifts and at the same time process faults. The model will then classify the source of the observed deviations.

Performance will be evaluated using detection delay, false-alarm rate, and classification accuracy for each drift type. We will also examine cases where the measurements do not clearly identify the cause. The goal is to determine when the model can support a maintenance decision and when additional measurements are needed. We will demonstrate the method on simulated process data and discuss its applicability and limitations for semiconductor equipment.

## Running the notebooks

| Notebook | What it does | Run time |
|---|---|---|
| `DataAnalysis.ipynb` | Analysis of the course data sets | short |
| `DataSimulator.ipynb` | CD-stream simulator with reference measurements; writes `synthetic_output/` | short |
| `GaugeStudy.ipynb` | Gauge R&R and what a repeatability study can and cannot show; writes `gauge_output/` | about 1 min |
| `DriftDiagnosis.ipynb` | Rule baseline, ML classifier, Kalman filter, reference scheduling and ablations; writes `results/` | about 2 min (full) |

Setup:

```
pip install -r requirements.txt
```

`DriftDiagnosis.ipynb` reads the simulator directly from `DataSimulator.ipynb`, so the two must sit in the same folder. It needs scikit-learn 1.0 or newer; its first cell checks the installed versions. Open it and run all cells. `QUICK = True` in the setup cell gives a short check run in under a minute (results go to `results_quick/` and are not the reported numbers).

## Demo

An interactive demo of `DriftDiagnosis.ipynb`: pick a scenario, fault size, onset, reference policy and seed, and see how the default rule, tuned rule, classifier and Kalman filter diagnose one simulated 200-run history.

```
pip install -r requirements.txt
python app.py          # then open http://127.0.0.1:7860
```

Startup takes about 20 s (it fits the methods on the notebook's own seeds); each run then takes under a second. `python test_app.py` checks the demo against the saved results. Deployment steps: `DEPLOY_DEMO.md`. Simulator only, additive faults, preliminary results.
