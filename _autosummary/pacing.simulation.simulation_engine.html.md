# pacing.simulation.simulation_engine

Simulation engine for What-If analysis in PACING.

This module enables clinicians to explore hypothetical scenarios and understand
how changes in a patient’s circumstances might affect relapse risk.

### Functions

| [`create_employment_mutation`](#pacing.simulation.simulation_engine.create_employment_mutation)([employed])         | Create a mutation representing employment status change.            |
|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| [`create_mat_intervention_mutation`](#pacing.simulation.simulation_engine.create_mat_intervention_mutation)([medication]) | Create a mutation for starting medication-assisted treatment (MAT). |
| [`create_stable_housing_mutation`](#pacing.simulation.simulation_engine.create_stable_housing_mutation)()               | Create a mutation representing stable housing.                      |

### Classes

| [`Mutation`](#pacing.simulation.simulation_engine.Mutation)(mutation_type, parameters[, ...])   | A modification to apply to a patient graph for simulation.   |
|-----------------------------------------------------------------------------------------------|--------------------------------------------------------------|
| [`MutationType`](#pacing.simulation.simulation_engine.MutationType)(\*values)                       | Types of mutations that can be applied to a patient graph.   |
| [`SimulationContext`](#pacing.simulation.simulation_engine.SimulationContext)(baseline_graph, model)     | Context for running What-If simulations on patient data.     |

### *class* pacing.simulation.simulation_engine.Mutation(mutation_type, parameters, description=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A modification to apply to a patient graph for simulation.

Mutations represent “What If” questions:

- What if housing became stable?
- What if the patient started medication-assisted treatment?
- What if the patient experienced a traumatic event?

#### apply(graph)

Apply this mutation to a patient graph.

* **Parameters:**
  **graph** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The graph to modify
* **Returns:**
  A new graph with the mutation applied
* **Return type:**
  [`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)

### *class* pacing.simulation.simulation_engine.MutationType(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Types of mutations that can be applied to a patient graph.

### *class* pacing.simulation.simulation_engine.SimulationContext(baseline_graph, model)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Context for running What-If simulations on patient data.

The SimulationContext:

1. Takes a baseline patient graph (current state)
2. Applies hypothetical mutations (e.g., “What if housing stable?”)
3. Runs risk models on both baseline and modified graphs
4. Compares the results to show the impact of the hypothetical change

Example Usage:

```default
# Load patient data
patient_graph = load_patient_data(patient_id)

.. rubric:: Create simulation context

model = MockSimulationModel()
sim = SimulationContext(patient_graph, model)

.. rubric:: Run "What If" scenario

result = sim.simulate_mutation(
    Mutation(
        MutationType.MODIFY_HOUSING,
        {"status": "stable", "impact_score": 0.8},
        description="Housing becomes stable"
    )
)

print(f"Current risk: {result['baseline_risk']:.2%}")
print(f"Predicted risk with stable housing: {result['modified_risk']:.2%}")
print(f"Risk reduction: {abs(result['delta']):.2%}")
```

Design Philosophy:

- Simulations are non-destructive (original data never modified)
- Multiple scenarios can be compared side-by-side
- Results include explanations for interpretability
- Suitable for clinical decision support and patient education

#### compare_scenarios(scenarios, options=None)

Compare multiple alternative scenarios side-by-side.

### Example

scenarios = {
: “Scenario A: MAT Only”: [mat_mutation],
  “Scenario B: MAT + Housing”: [mat_mutation, housing_mutation],
  “Scenario C: MAT + Housing + Employment”: [mat_mutation, housing_mutation, job_mutation]

}

comparison = sim.compare_scenarios(scenarios)

* **Parameters:**
  * **scenarios** ([`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Mutation`](#pacing.simulation.simulation_engine.Mutation)]]) – Dict mapping scenario names to mutation lists
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Results for each scenario
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

#### get_simulation_history()

Get the history of all simulations run in this context.

* **Returns:**
  List of simulation results
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

#### reset_baseline(new_baseline)

Update the baseline graph (e.g., when patient data changes).

* **Parameters:**
  **new_baseline** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The new baseline patient state
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### simulate_multiple_mutations(mutations, options=None)

Simulate the combined impact of multiple mutations.

This allows exploring complex scenarios like:
“What if housing stabilizes AND patient starts MAT AND gets employed?”

* **Parameters:**
  * **mutations** ([`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Mutation`](#pacing.simulation.simulation_engine.Mutation)]) – List of mutations to apply together
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Simulation results with risk comparison
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

#### simulate_mutation(mutation, options=None)

Simulate the impact of a single mutation.

* **Parameters:**
  * **mutation** ([`Mutation`](#pacing.simulation.simulation_engine.Mutation)) – The hypothetical change to apply
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Simulation results with risk comparison
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### pacing.simulation.simulation_engine.create_employment_mutation(employed=True)

Create a mutation representing employment status change.

```pycon
>>> mutation = create_employment_mutation(employed=True)
>>> mutation.parameters['status']
'employed'
>>> mutation.parameters['impact_score']
0.6
```

```pycon
>>> mutation = create_employment_mutation(employed=False)
>>> mutation.parameters['status']
'unemployed'
>>> mutation.parameters['impact_score']
-0.6
```

* **Return type:**
  [`Mutation`](#pacing.simulation.simulation_engine.Mutation)

### pacing.simulation.simulation_engine.create_mat_intervention_mutation(medication='buprenorphine')

Create a mutation for starting medication-assisted treatment (MAT).

* **Return type:**
  [`Mutation`](#pacing.simulation.simulation_engine.Mutation)

### pacing.simulation.simulation_engine.create_stable_housing_mutation()

Create a mutation representing stable housing.

```pycon
>>> mutation = create_stable_housing_mutation()
>>> mutation.mutation_type
<MutationType.MODIFY_HOUSING: 'modify_housing'>
>>> mutation.description
'Stable Housing'
>>> mutation.parameters['status']
'stable'
```

* **Return type:**
  [`Mutation`](#pacing.simulation.simulation_engine.Mutation)
