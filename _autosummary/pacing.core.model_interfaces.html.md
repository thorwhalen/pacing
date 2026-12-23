# pacing.core.model_interfaces

Risk model interfaces for the PACING platform.

These interfaces define how probabilistic models assess relapse risk based on
patient data. Models can range from simple rule-based systems to complex
Bayesian networks or machine learning models.

### Classes

| [`IRiskModel`](#pacing.core.model_interfaces.IRiskModel)()       | Abstract interface for relapse risk assessment models.         |
|---------------------------------------------------------------------|----------------------------------------------------------------|
| [`ISimulationModel`](#pacing.core.model_interfaces.ISimulationModel)() | Extended interface for models that support What-If simulation. |

### *class* pacing.core.model_interfaces.IRiskModel

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Abstract interface for relapse risk assessment models.

Risk models analyze a patient’s clinical history (represented as a PatientGraph)
and produce a RiskReport with:

- Overall risk score (0.0 to 1.0)
- Contributing risk factors ranked by importance
- Optional confidence intervals

Design Philosophy:

- Models should be stateless (pure functions of input data)
- They should explain their reasoning (list contributing factors)
- They should be versionable (model_version in RiskReport)
- They should be auditable (factors include evidence)

Implementation Patterns:

- Rule-based: Simple heuristics for demonstration/baseline
- Bayesian Network: Probabilistic graphical models (pgmpy, PyMC)
- Machine Learning: Trained models (scikit-learn, PyTorch)
- Ensemble: Combine multiple models

#### *abstractmethod* calculate_risk(patient_data, options=None)

Calculate relapse risk for a patient.

* **Parameters:**
  * **patient_data** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The patient’s clinical history as a graph
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration (e.g., time horizon, focus areas)
* **Returns:**
  Risk assessment with score and contributing factors
* **Return type:**
  [`RiskReport`](pacing.models.data_models.html.md#pacing.models.data_models.RiskReport)

### Example

model = MyBayesianModel()
report = model.calculate_risk(patient_graph)
print(f”Risk: {report.risk_score:.2%}”)
for factor in report.risk_factors:

> print(f”  - {factor.factor_name}: {factor.contribution:.2%}”)

#### get_model_metadata()

Get metadata about this model.

* **Returns:**
  Model information (type, training data, features, etc.)
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### get_model_version()

Get the version identifier for this model.

* **Returns:**
  Version string (e.g., “bayesian-v1.2”, “ml-rf-20231201”)
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Notes

- Version should change when model logic or parameters change
- Used for auditability and reproducibility

#### validate_input(patient_data)

Validate that the patient data is sufficient for this model.

* **Parameters:**
  **patient_data** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient graph to validate
* **Returns:**
  True if data is valid
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If data is invalid (with explanation)

### *class* pacing.core.model_interfaces.ISimulationModel

Bases: [`IRiskModel`](#pacing.core.model_interfaces.IRiskModel)

Extended interface for models that support What-If simulation.

Simulation models can handle hypothetical modifications to patient data
and compare the resulting risk to a baseline.

#### *abstractmethod* calculate_risk_delta(baseline, modified, options=None)

Calculate the change in risk between baseline and modified scenarios.

* **Parameters:**
  * **baseline** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The current/actual patient state
  * **modified** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The hypothetical patient state (e.g., “What if housing stable?”)
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration
* **Returns:**
  Contains ‘baseline_risk’, ‘modified_risk’, ‘delta’, and ‘explanation’
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Example

baseline_graph = load_patient_graph(patient_id)
modified_graph = apply_intervention(baseline_graph, “stable_housing”)

delta = model.calculate_risk_delta(baseline_graph, modified_graph)
print(f”Risk reduction: {delta[‘delta’]:.2%}”)
