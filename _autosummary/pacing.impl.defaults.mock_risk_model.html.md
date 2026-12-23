# pacing.impl.defaults.mock_risk_model

Mock risk models for testing and demonstration.

These implementations provide deterministic risk assessments based on simple
rules, without requiring complex probabilistic inference.

### Classes

| [`MockBayesianModel`](#pacing.impl.defaults.mock_risk_model.MockBayesianModel)([base_risk])   | Mock risk model using simple rule-based logic.   |
|-----------------------------------------------------------------------------------|--------------------------------------------------|
| [`MockSimulationModel`](#pacing.impl.defaults.mock_risk_model.MockSimulationModel)([base_risk]) | Mock model that supports What-If simulation.     |

### *class* pacing.impl.defaults.mock_risk_model.MockBayesianModel(base_risk=0.5)

Bases: [`IRiskModel`](pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.IRiskModel)

Mock risk model using simple rule-based logic.

This implementation demonstrates the IRiskModel interface without requiring
actual Bayesian network inference. It uses heuristics like:

- Recent substance use increases risk
- Negative life events increase risk
- Active interventions decrease risk
- Longer sobriety decreases risk

Risk Score Calculation:

1. Start with base risk (0.50)
2. Adjust based on recent substance use
3. Adjust based on recent negative events
4. Adjust based on active interventions
5. Clamp to [0.0, 1.0]

#### calculate_risk(patient_data, options=None)

Calculate risk using simple heuristics.

* **Parameters:**
  * **patient_data** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration
* **Returns:**
  Risk assessment with contributing factors
* **Return type:**
  [`RiskReport`](pacing.models.data_models.html.md#pacing.models.data_models.RiskReport)

#### get_model_metadata()

Get model metadata.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### get_model_version()

Get model version.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### *class* pacing.impl.defaults.mock_risk_model.MockSimulationModel(base_risk=0.5)

Bases: [`MockBayesianModel`](#pacing.impl.defaults.mock_risk_model.MockBayesianModel), [`ISimulationModel`](pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.ISimulationModel)

Mock model that supports What-If simulation.

Extends MockBayesianModel to enable scenario comparison.

#### calculate_risk_delta(baseline, modified, options=None)

Calculate risk change between baseline and modified scenarios.

* **Parameters:**
  * **baseline** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Current patient state
  * **modified** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Hypothetical patient state
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration
* **Returns:**
  Risk comparison with delta and explanation
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
