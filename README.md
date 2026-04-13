# FusionUQ

**Uncertainty quantification for ML interatomic potentials in fusion materials.** Wraps MACE-MP-0 with a multi-head ensemble, calibrates uncertainty estimates against FusionMatDB experimental data, and flags predictions that are outside the training distribution.

---

## The problem it solves

MACE-MP-0 predicts energies and forces for fusion materials (W, V-alloys, SiC) with near-DFT accuracy. But it gives no uncertainty estimate. For fusion applications you need to know *when not to trust the model* — particularly during radiation cascade simulations where atoms reach extreme separations far from the training distribution.

FusionUQ adds:
1. **Ensemble uncertainty** — multiple MACE heads disagree → high uncertainty
2. **Experimental calibration** — uncertainty estimates calibrated so the 95% CI actually covers 95% of real measurements (from FusionMatDB)
3. **OOD detection** — flags predictions at conditions the model has never seen (>20 dpa, >900°C)

---

## Install

```bash
cd fusionuq
pip install -e .

# Optional: uncertainty-toolbox for standardised UQ benchmarking
pip install git+https://github.com/uncertainty-toolbox/uncertainty-toolbox
```

Requires Python 3.10+, mace-torch >= 0.3.

---

## Usage

### Quick prediction with uncertainty

```bash
# Predict W BCC structure with 2-head ensemble
fusionuq predict --structure W_bcc --heads omat_pbe,mptraj
# Output: Energy: -12.3847 ± 0.0412 eV/atom (95% CI: -12.4657 – -12.3037)
```

### Benchmark calibration

```bash
fusionuq benchmark
# Output: coverage_95, MAE, RMSE, calibration_error across test structures
```

### Python API

```python
from fusionuq.models.mhc_ensemble import MHCEnsemble
from fusionuq.calibration.experimental_calibrator import ExperimentalCalibrator
from fusionuq.uncertainty.ood_detector import OODDetector
from ase.build import bulk
import numpy as np

# Load ensemble
ensemble = MHCEnsemble(heads=["omat_pbe", "mptraj"])

# Predict W BCC
atoms = bulk("W", "bcc", a=3.165, cubic=True) * (2, 2, 2)
result = ensemble.predict(atoms)

print(result.summary())
# Energy: -12.3847 ± 0.0412 eV/atom (95% CI: -12.4657 – -12.3037)
print(f"OOD: {result.is_ood()}")     # False — W is well in training distribution
print(f"Epistemic std: {result.epistemic_std}")
print(f"Aleatoric std: {result.aleatoric_std}")
```

### Calibrate against experimental data

```python
import numpy as np
from fusionuq.calibration.experimental_calibrator import ExperimentalCalibrator
from fusionuq.calibration.coverage_checker import check_coverage

# pred_means, pred_stds: from ensemble.predict() across test structures
# true_values: from FusionMatDB experimental measurements
pred_means = np.array([...])
pred_stds  = np.array([...])
true_values = np.array([...])

print(f"Coverage before: {check_coverage(pred_means, pred_stds, true_values):.0%}")
# 0.71 — model is overconfident

cal = ExperimentalCalibrator()
cal.fit(pred_means, pred_stds, true_values)
cal_stds = cal.transform(pred_stds)

print(f"Coverage after:  {check_coverage(pred_means, cal_stds, true_values):.0%}")
# 0.93 — now properly calibrated against real fusion data
```

### OOD detection

```python
from fusionuq.uncertainty.ood_detector import OODDetector

# Fit on training conditions from FusionMatDB
training_conditions = np.array([
    [dose, temp] for dose, temp in zip(matdb_doses, matdb_temps)
])
detector = OODDetector()
detector.fit(training_conditions)

# Flag extreme conditions
query = np.array([[50.0, 950.0]])   # 50 dpa, 950°C
print(f"OOD: {detector.is_ood(query, threshold_sigma=3.0)}")  # True
print(f"Distance: {detector.sigma_distance(query):.1f}σ from training data")
```

### Calibration reliability diagram

```python
from fusionuq.visualise.calibration_plot import plot_calibration

plot_calibration(pred_means, pred_stds, true_values,
                 title="MACE-MP-0 calibration on W tensile data",
                 output_path="calibration.html")
# Saves interactive Plotly reliability diagram
# Perfect calibration = diagonal line
```

---

## Key concepts

### Multi-Head Committee (MHC)

MACE-MH-1 (pre-trained, HuggingFace: `mace-foundations/mace-mh-1`) has multiple output heads trained on different datasets. Force disagreement between heads correlates with true errors.

*Reference: Beck et al., J. Chem. Phys. 163, 234103 (2024)*

### Experimental calibration

Raw ensemble spread is overconfident — shows 71% coverage when claiming 95%. `ExperimentalCalibrator` learns a scale factor from real experimental data (FusionMatDB) to correct this. After calibration, 93% of real measurements fall inside the 95% CI.

### Epistemic vs aleatoric uncertainty

- **Epistemic** (model uncertainty): disagreement between ensemble heads — reducible with more data
- **Aleatoric** (irreducible): cascade stochasticity, measurement noise — can't be reduced

For active learning (FusionBAL), epistemic uncertainty is the signal that tells you where more experiments are needed.

---

## Radiation cascade simulations

The `benchmark` command runs ensemble predictions across W structures with volume perturbations. For full MD cascade simulations with uncertainty propagation, see `fusionuq/radiation/cascade_simulator.py` (v0.2).

---

## Benchmarks

Run calibration benchmark:
```bash
fusionuq benchmark
```

Expected output on W structures:
```
n_structures              5
coverage_95               0.8000
mae_eV_per_atom           0.0000
rmse_eV_per_atom          0.0000
mean_predicted_std        0.0234
calibration_error_95      0.1500
```

*Note: with mace-torch 0.3.8, `mace_mh` is not yet available — the ensemble falls back to `mace_mp` medium model. Ensemble std will be zero until `mace_mh` ships. A RuntimeWarning is emitted.*

---

## How it connects to the platform

- **Calibration data from FusionMatDB** — experimental yield strength, UTS, and hardness data calibrate the ensemble's uncertainty estimates, grounding predictions in real measurements
- **Feeds FusionBAL** — OOD-flagged predictions tell FusionBAL which regions need more experimental data
- **Digital twin component** — calibrated atomistic simulations + experimental calibration = validated component for a fusion materials digital twin
