# ECE8803-AI4SemiConductors

## Distinguishing Semiconductor Process Drift from Sensor Bias

Sensor readings used throughout the semiconductor manufacturing process can indicate a drift in the etching process or a problem with the sensor itself. Distinguishing between these causes is important because they require different responses, such as adjusting the etch formula or recalibrating a sensor. This project will investigate whether a model can distinguish process drift from sensor drift using relationships between multiple sensor measurements.

We will create a model to distinguish between process disturbances and sensor drift using filtering, SPC, and fault classification. Using the datasets available in Module 5, we will create scenarios to simulate sensor drifts and at the same time process faults. The model will then classify the source of the observed deviations.

Performance will be evaluated using detection delay, false-alarm rate, and classification accuracy for each drift type. We will also examine cases where the measurements do not clearly identify the cause. The goal is to determine when the model can support a maintenance decision and when additional measurements are needed. We will demonstrate the method on simulated process data and discuss its applicability and limitations for semiconductor equipment.

## Initial data validation and exploratory analysis

Run the Pandas validation and summary analysis from the repository root:

```bash
python3 analysis/analyze_datasets.py
```

The script validates the CD, etch, gauge-study, and FDC CSVs. It summarizes CD
variability, etch-rate autocorrelation and maintenance cycles, gauge repeatability
and part-adjusted tool offsets, and FDC sensor spread, lag-1 autocorrelation,
half-to-half mean shifts, and cross-sensor correlations. The gauge repeatability
results are descriptive; they are not a complete gauge R&R acceptance study
because the datasets have only two trials per part/tool and no specified tolerance.
