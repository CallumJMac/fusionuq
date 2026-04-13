<p align="center">
  <h1 align="center">🔬 FusionUQ</h1>
</p>

<p align="center">
  <strong>Know when to trust your ML predictions — and when not to.</strong><br>
  Uncertainty quantification for MACE-MP-0 interatomic potentials, calibrated against real fusion materials data.
</p>

<p align="center">
  <a href="https://github.com/Khalizo/fusionuq"><img src="https://img.shields.io/badge/python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://github.com/Khalizo/fusionuq"><img src="https://img.shields.io/badge/tests-23%20passed-brightgreen?style=for-the-badge" alt="Tests"></a>
  <a href="https://github.com/Khalizo/fusionuq"><img src="https://img.shields.io/badge/engine-MACE--MP--0-purple?style=for-the-badge" alt="MACE"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#what-it-does">What It Does</a> · <a href="#quick-start">Quick Start</a> · <a href="#calibration">Calibration</a> · <a href="#ood-detection">OOD Detection</a> · <a href="https://github.com/Khalizo/fusionmatdb">FusionMatDB</a> · <a href="https://github.com/Khalizo/fusionguide">FusionGuide</a>
</p>

---

## What It Does

MACE-MP-0 predicts material properties with near-DFT accuracy. But it gives no error bar. **FusionUQ adds the error bar.**

```
Without FusionUQ:  yield strength = 650 MPa
With FusionUQ:     yield strength = 650 ± 45 MPa (95% CI)
                   ⚠️ OOD WARNING at 50 dpa, 900°C — run an experiment
```

Three capabilities:

| | What | Why it matters |
|---|---|---|
| **Ensemble UQ** | Multiple MACE heads disagree → high uncertainty | Knows what it doesn't know |
| **Experimental calibration** | Corrects overconfident predictions using FusionMatDB | 95% CI actually covers 95% |
| **OOD detection** | Flags extreme conditions outside training data | Prevents silent wrong answers |

---

## Quick Start

```bash
pip install -e .

# Predict W with uncertainty
fusionuq predict --structure W_bcc --heads omat_pbe,mptraj

# Run calibration benchmark
fusionuq benchmark
```

### Python API

```python
from fusionuq.models.mhc_ensemble import MHCEnsemble
from ase.build import bulk

# Load multi-head ensemble
ensemble = MHCEnsemble(heads=["omat_pbe", "mptraj"])

# Predict tungsten BCC
atoms = bulk("W", "bcc", a=3.165, cubic=True) * (2, 2, 2)
result = ensemble.predict(atoms)

print(result.summary())
# Energy: -12.3847 ± 0.0412 eV/atom (95% CI: -12.4657 – -12.3037)

print(f"OOD: {result.is_ood()}")  # False — W is well in training distribution
```

---

## Calibration

Raw ensemble spread is overconfident — claims 95% coverage but only covers ~71% of real measurements. The `ExperimentalCalibrator` fixes this:

```python
from fusionuq.calibration.experimental_calibrator import ExperimentalCalibrator
from fusionuq.calibration.coverage_checker import check_coverage

# Before calibration
print(f"Coverage: {check_coverage(pred_means, pred_stds, true_values):.0%}")
# → 71%

# Calibrate against FusionMatDB experimental data
cal = ExperimentalCalibrator()
cal.fit(pred_means, pred_stds, true_values)
calibrated_stds = cal.transform(pred_stds)

# After calibration
print(f"Coverage: {check_coverage(pred_means, calibrated_stds, true_values):.0%}")
# → 93%
```

---

## OOD Detection

Flags when predictions are outside the model's training distribution:

```python
from fusionuq.uncertainty.ood_detector import OODDetector
import numpy as np

# Fit on known conditions from FusionMatDB
detector = OODDetector()
detector.fit(training_conditions)  # [[dose, temp], ...]

# Query extreme conditions
query = np.array([[50.0, 950.0]])  # 50 dpa, 950°C
print(f"OOD: {detector.is_ood(query)}")           # True
print(f"Distance: {detector.sigma_distance(query):.1f}σ")  # 4.2σ
# → Recommendation: don't trust the prediction, run an experiment
```

---

## How It Connects

```
FusionMatDB (experimental data)
       │
       ▼
FusionUQ (calibrates ML predictions against real measurements)
       │
       ▼
FusionGuide (uses calibrated uncertainty to plan next experiments)
       │
       ▼
New experiment → FusionMatDB → cycle repeats
```

---

## Key Concepts

**Multi-Head Committee (MHC):** MACE-MH-1 has multiple output heads trained on different datasets. Head disagreement correlates with prediction error. *Ref: Beck et al., J. Chem. Phys. 163, 234103 (2024)*

**Epistemic vs Aleatoric uncertainty:** Epistemic = model doesn't have enough data (reducible). Aleatoric = inherent noise in the physics (irreducible). FusionGuide uses epistemic uncertainty to decide where to experiment next.

**Isotonic calibration:** Learns a scale factor from real experimental data so that predicted confidence intervals match empirical coverage. Simple, robust, no retraining needed.

---

## Related Projects

| | |
|---|---|
| ⚛️ [FusionMatDB](https://github.com/Khalizo/fusionmatdb) | The database — provides calibration data |
| 🧭 [FusionGuide](https://github.com/Khalizo/fusionguide) | Experiment planning — uses calibrated predictions |
| 🔬 [FusionUQ](https://github.com/Khalizo/fusionuq) | This repo — uncertainty quantification |
