# pacing

PACING: Platform for Agentic Clinical Intelligence with Networked Graphs

A clinical decision support system for Substance Use Disorder (SUD) treatment
with two main operational modes:

1. Live Session Mode: Real-time audio transcription with parallel agentic sidecars
2. Longitudinal Analysis Mode: Risk assessment and What-If scenario simulation

Key Features:

- Extensible plugin architecture with dependency injection
- Privacy-aware: DEV_MODE (persists data) vs PROD_MODE (ephemeral)
- Auditable: Human-in-the-loop verification with UncertaintyAuditor
- Explainable: Risk factors with evidence and contribution scores

### Functions

| [`create_stable_housing_mutation`](#pacing.create_stable_housing_mutation)()               | Create a mutation representing stable housing.                      |
|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| [`create_employment_mutation`](#pacing.create_employment_mutation)([employed])         | Create a mutation representing employment status change.            |
| [`create_mat_intervention_mutation`](#pacing.create_mat_intervention_mutation)([medication]) | Create a mutation for starting medication-assisted treatment (MAT). |

### Classes

| [`PacingPlatform`](#pacing.PacingPlatform)([operating_mode, ...])              | Main PACING platform class.                                                      |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| [`OperatingMode`](#pacing.OperatingMode)(\*values)                            | Operating mode for the platform.                                                 |
| [`TranscriptionResult`](#pacing.TranscriptionResult)(\*, text[, timestamp, ...])    | Result from a transcription operation.                                           |
| [`PatientGraph`](#pacing.PatientGraph)(\*, patient_id[, events, ...])        | A structured representation of a patient's clinical history.                     |
| [`Event`](#pacing.Event)(\*, event_id, event_type, description, date) | A life event in the patient's history.                                           |
| [`EventType`](#pacing.EventType)(\*values)                                | Types of life events tracked in the patient graph.                               |
| [`SubstanceUse`](#pacing.SubstanceUse)(\*, use_id, substance_type, ...)      | A substance use event or status change.                                          |
| [`SubstanceType`](#pacing.SubstanceType)(\*values)                            | Types of substances tracked.                                                     |
| [`SubstanceUseStatus`](#pacing.SubstanceUseStatus)(\*values)                       | Status of substance use.                                                         |
| [`Intervention`](#pacing.Intervention)(\*, intervention_id, ...[, ...])      | A clinical intervention in the patient's treatment plan.                         |
| [`InterventionType`](#pacing.InterventionType)(\*values)                         | Types of clinical interventions.                                                 |
| [`RiskReport`](#pacing.RiskReport)(\*, patient_id, risk_score[, ...])      | Output from a risk assessment model.                                             |
| [`SessionMetadata`](#pacing.SessionMetadata)(\*, session_id, patient_id, ...)   | Metadata for a clinical session.                                                 |
| [`SimulationContext`](#pacing.SimulationContext)(baseline_graph, model)           | Context for running What-If simulations on patient data.                         |
| [`Mutation`](#pacing.Mutation)(mutation_type, parameters[, ...])         | A modification to apply to a patient graph for simulation.                       |
| [`MutationType`](#pacing.MutationType)(\*values)                             | Types of mutations that can be applied to a patient graph.                       |
| [`MockTranscriber`](#pacing.MockTranscriber)([script, latency_ms, ...])         | Mock transcriber that yields pre-scripted text.                                  |
| [`AdaptiveConfidenceTranscriber`](#pacing.AdaptiveConfidenceTranscriber)([script, ...])       | Mock transcriber that adjusts confidence based on text characteristics.          |
| [`MockAudioProvider`](#pacing.MockAudioProvider)([sample_rate, ...])              | Mock audio provider that generates synthetic audio signals.                      |
| [`MockBayesianModel`](#pacing.MockBayesianModel)([base_risk])                     | Mock risk model using simple rule-based logic.                                   |
| [`MockSimulationModel`](#pacing.MockSimulationModel)([base_risk])                   | Mock model that supports What-If simulation.                                     |
| [`UncertaintyAuditor`](#pacing.UncertaintyAuditor)([confidence_threshold, ...])    | Sidecar agent that audits transcription confidence and flags uncertain segments. |

### *class* pacing.AdaptiveConfidenceTranscriber(script=None, latency_ms=50.0, base_confidence=0.85, confidence_variance=0.1)

Bases: [`MockTranscriber`](pacing.impl.defaults.mock_transcriber.html.md#pacing.impl.defaults.mock_transcriber.MockTranscriber)

Mock transcriber that adjusts confidence based on text characteristics.

This variant simulates more realistic confidence scores by:

- Lowering confidence for longer utterances (harder to transcribe)
- Lowering confidence for utterances with medical/technical terms
- Lowering confidence for utterances with negations (tricky)

#### *async* transcribe_chunk(audio_chunk, sample_rate, is_final=False)

Transcribe with adaptive confidence.

* **Return type:**
  [`TranscriptionResult`](pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)

### *class* pacing.Event(\*, event_id, event_type, description, date, impact_score=None, metadata=<factory>)

Bases: `BaseModel`

A life event in the patient’s history.

Events represent significant occurrences that may impact relapse risk.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.EventType(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Types of life events tracked in the patient graph.

### *class* pacing.Intervention(`*`, intervention_id, intervention_type, description, start_date, end_date=None, effectiveness_score=None)

Bases: `BaseModel`

A clinical intervention in the patient’s treatment plan.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.InterventionType(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Types of clinical interventions.

### *class* pacing.MockAudioProvider(sample_rate=16000, chunk_duration_ms=100, total_duration_sec=60.0)

Bases: [`IAudioProvider`](pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)

Mock audio provider that generates synthetic audio signals.

This implementation is useful for:

- Testing the platform without audio hardware
- Demonstrating the system in controlled scenarios
- Development and CI/CD pipelines

The mock provider can:

- Generate silence
- Generate synthetic tones
- Simulate realistic audio chunk timing

#### get_audio_chunks()

Generate mock audio chunks.

* **Yields:**
  *np.ndarray* – Synthetic audio data (float32, normalized to [-1, 1])
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[*ndarray*]

#### *async* get_audio_chunks_async()

Asynchronously generate mock audio chunks.

* **Yields:**
  *np.ndarray* – Synthetic audio data
* **Return type:**
  [*AsyncIterator*](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[*ndarray*]

#### get_sample_rate()

Get the sample rate.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### *property* is_streaming *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Check if currently streaming.

#### start_stream()

Start the mock audio stream.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### stop_stream()

Stop the mock audio stream.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* pacing.MockBayesianModel(base_risk=0.5)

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

### *class* pacing.MockSimulationModel(base_risk=0.5)

Bases: [`MockBayesianModel`](pacing.impl.defaults.mock_risk_model.html.md#pacing.impl.defaults.mock_risk_model.MockBayesianModel), [`ISimulationModel`](pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.ISimulationModel)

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

### *class* pacing.MockTranscriber(script=None, latency_ms=50.0, base_confidence=0.85, confidence_variance=0.1)

Bases: [`ITranscriber`](pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)

Mock transcriber that yields pre-scripted text.

This implementation simulates a real transcription service by:

- Returning text from a pre-defined script
- Adding realistic latency (processing delay)
- Generating plausible confidence scores
- Supporting partial (streaming) results

Useful for:

- Testing the platform without API costs
- Creating reproducible demonstrations
- Development and CI/CD

#### get_model_info()

Get mock model information.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### reset_script()

Reset the script index to start from the beginning.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### supports_speaker_diarization()

Mock transcriber does not support speaker diarization.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### *async* transcribe_chunk(audio_chunk, sample_rate, is_final=False)

Simulate transcription of an audio chunk.

* **Parameters:**
  * **audio_chunk** (`ndarray`) – Audio samples (ignored in mock)
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Sample rate (ignored in mock)
  * **is_final** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether this is the final chunk
* **Returns:**
  Mock transcription with confidence score
* **Return type:**
  [`TranscriptionResult`](pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)

### *class* pacing.Mutation(mutation_type, parameters, description=None)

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

### *class* pacing.MutationType(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Types of mutations that can be applied to a patient graph.

### *class* pacing.OperatingMode(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Operating mode for the platform.

DEV_MODE: Persists raw data (audio, transcripts) for debugging and auditing
PROD_MODE: Ephemeral raw data, only structured extractions are retained

### *class* pacing.PacingPlatform(operating_mode=OperatingMode.PROD_MODE, transcriber=None, risk_model=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Main PACING platform class.

This is the primary interface for initializing and configuring the PACING
system. It provides dependency injection for all major components:

- Audio providers
- Transcribers
- Sidecar agents
- Risk models
- Operating mode (DEV/PROD)

Example Usage:

```default
# Initialize platform in DEV mode
platform = PacingPlatform(operating_mode=OperatingMode.DEV_MODE)

.. rubric:: Inject custom components

platform.set_transcriber(DeepgramTranscriber(api_key=...))
platform.set_risk_model(MyBayesianNetwork())

.. rubric:: Register agents

platform.register_agent(UncertaintyAuditor(confidence_threshold=0.70))
platform.register_agent(GuideAgent())
platform.register_agent(ScribeAgent())

.. rubric:: Start a session

session = SessionMetadata(
    session_id="session_001",
    patient_id="patient_123",
    clinician_id="clinician_456",
    start_time=datetime.now()
)

audio = MyAudioProvider()
await platform.start_live_session(session, audio)
```

#### calculate_risk(patient_graph, options=None)

Calculate relapse risk for a patient (Longitudinal Mode).

* **Parameters:**
  * **patient_graph** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Risk assessment
* **Return type:**
  [*RiskReport*](#pacing.RiskReport)
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If risk model not configured

#### get_platform_status()

Get current platform status.

* **Returns:**
  Platform configuration and status
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### get_simulation_context(patient_graph)

Create a simulation context for What-If analysis.

* **Parameters:**
  **patient_graph** ([`PatientGraph`](pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
* **Returns:**
  Context for running simulations
* **Return type:**
  [*SimulationContext*](#pacing.SimulationContext)
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If risk model doesn’t support simulation

#### register_agent(agent)

Register a sidecar agent.

* **Parameters:**
  **agent** ([`ISidecarAgent`](pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – Sidecar agent implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### set_risk_model(model)

Inject a custom risk model.

* **Parameters:**
  **model** ([`IRiskModel`](pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.IRiskModel)) – Risk model implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### set_transcriber(transcriber)

Inject a custom transcriber.

* **Parameters:**
  **transcriber** ([`ITranscriber`](pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)) – Transcriber implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* start_live_session(session_metadata, audio_provider)

Start a live clinical session.

* **Parameters:**
  * **session_metadata** ([`SessionMetadata`](pacing.models.data_models.html.md#pacing.models.data_models.SessionMetadata)) – Session information
  * **audio_provider** ([`IAudioProvider`](pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)) – Audio source
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If transcriber not configured
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* stop_live_session()

Stop the current live session.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### unregister_agent(agent)

Unregister a sidecar agent.

* **Parameters:**
  **agent** ([`ISidecarAgent`](pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – Sidecar agent to remove
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* pacing.PatientGraph(\*, patient_id, events=<factory>, substance_use_records=<factory>, interventions=<factory>, edges=<factory>, metadata=<factory>)

Bases: `BaseModel`

A structured representation of a patient’s clinical history.

This graph contains nodes (events, substance use, interventions) and edges
(temporal/causal relationships) that are used for longitudinal reasoning.

#### get_all_node_ids()

Get all node IDs in the graph.

```pycon
>>> from datetime import datetime
>>> graph = PatientGraph(patient_id="p123")
>>> graph.get_all_node_ids()
[]
```

```pycon
>>> graph.events.append(Event(
...     event_id="e1", event_type=EventType.JOB_CHANGE,
...     description="test", date=datetime.now()
... ))
>>> "e1" in graph.get_all_node_ids()
True
```

* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.RiskReport(\*, patient_id, risk_score, risk_factors=<factory>, timestamp=<factory>, model_version='default', confidence_interval=None)

Bases: `BaseModel`

Output from a risk assessment model.

#### patient_id

Patient identifier

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### risk_score

Overall relapse risk probability (0.0-1.0)

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### risk_factors

Contributing factors ranked by importance

* **Type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`RiskFactor`](pacing.models.data_models.html.md#pacing.models.data_models.RiskFactor)]

#### timestamp

When this assessment was generated

* **Type:**
  [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)

#### model_version

Identifier for the model that generated this report

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.SessionMetadata(`*`, session_id, patient_id, clinician_id, start_time, end_time=None, session_type='counseling')

Bases: `BaseModel`

Metadata for a clinical session.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.SimulationContext(baseline_graph, model)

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
  * **scenarios** ([`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Mutation`](pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)]]) – Dict mapping scenario names to mutation lists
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
  * **mutations** ([`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Mutation`](pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)]) – List of mutations to apply together
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Simulation results with risk comparison
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

#### simulate_mutation(mutation, options=None)

Simulate the impact of a single mutation.

* **Parameters:**
  * **mutation** ([`Mutation`](pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)) – The hypothetical change to apply
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Simulation results with risk comparison
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### *class* pacing.SubstanceType(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Types of substances tracked.

### *class* pacing.SubstanceUse(`*`, use_id, substance_type, status, date, severity=None, notes=None)

Bases: `BaseModel`

A substance use event or status change.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.SubstanceUseStatus(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Status of substance use.

### *class* pacing.TranscriptionResult(\*, text, timestamp=<factory>, confidence_score, speaker_id=None, is_partial=False)

Bases: `BaseModel`

Result from a transcription operation.

#### text

The transcribed text

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### timestamp

When this transcription was generated

* **Type:**
  [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)

#### confidence_score

Acoustic confidence (0.0-1.0)

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### speaker_id

Optional speaker identification

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### is_partial

Whether this is a partial (streaming) result

* **Type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### *property* confidence_level *: [ConfidenceLevel](pacing.models.data_models.html.md#pacing.models.data_models.ConfidenceLevel)*

Categorize confidence score into levels.

```pycon
>>> from datetime import datetime
>>> t1 = TranscriptionResult(text="hello", confidence_score=0.95)
>>> t1.confidence_level
<ConfidenceLevel.HIGH: 'high'>
```

```pycon
>>> t2 = TranscriptionResult(text="world", confidence_score=0.75)
>>> t2.confidence_level
<ConfidenceLevel.MEDIUM: 'medium'>
```

```pycon
>>> t3 = TranscriptionResult(text="test", confidence_score=0.5)
>>> t3.confidence_level
<ConfidenceLevel.LOW: 'low'>
```

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {'hide_input_in_errors': True}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.UncertaintyAuditor(confidence_threshold=0.7, max_queue_size=100, auto_flag_medical_terms=True)

Bases: [`ISidecarAgent`](pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)

Sidecar agent that audits transcription confidence and flags uncertain segments.

The UncertaintyAuditor implements a critical safety mechanism in clinical
decision support: it identifies transcription segments where the acoustic
model has low confidence and queues them for human verification.

Design Rationale:

- Clinical decisions should never be based on uncertain transcriptions
- Medical/legal terminology often has low acoustic confidence
- Human verification creates an auditable trail
- This pattern enables “glass box” AI (explainable and verifiable)

Configuration:

- confidence_threshold: Below this, segment is flagged (default: 0.70)
- priority_rules: Customize prioritization logic
- max_queue_size: Maximum review queue size before warning

Privacy Note:

- The auditor stores transcriptions (text) for review, not raw audio
- In production, implement retention policies for the review queue
- What was said is printed only when the context’s “operating_mode” is DEV_MODE

#### clear_reviewed_items()

Remove reviewed items from the queue.

* **Returns:**
  Number of items removed
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### get_agent_name()

Get the agent name.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### get_agent_status()

Get the current status of the auditor.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### get_review_queue()

Get all items in the review queue.

* **Returns:**
  Items sorted by priority (highest first)
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`ReviewQueueItem`](pacing.models.data_models.html.md#pacing.models.data_models.ReviewQueueItem)]

#### get_statistics()

Get comprehensive statistics about auditor performance.

* **Returns:**
  Statistics including flagging rates, priority distribution, etc.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### get_unreviewed_items()

Get only unreviewed items from the queue.

* **Returns:**
  Unreviewed items
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`ReviewQueueItem`](pacing.models.data_models.html.md#pacing.models.data_models.ReviewQueueItem)]

#### mark_reviewed(item_id, reviewer_notes=None)

Mark an item as reviewed.

* **Parameters:**
  * **item_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The item ID to mark as reviewed
  * **reviewer_notes** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Optional notes from the reviewer
* **Returns:**
  True if item was found and marked, False otherwise
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### on_session_end(session_id)

Finalize processing for a session.

* **Parameters:**
  **session_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Session identifier
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### on_session_start(session_id, metadata)

Initialize for a new session.

* **Parameters:**
  * **session_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Session identifier
  * **metadata** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Session metadata
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* on_transcription_update(transcription, context=None)

Process a transcription and flag if confidence is low.

* **Parameters:**
  * **transcription** ([`TranscriptionResult`](pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)) – The transcription to audit
  * **context** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Optional context (session_id, patient_id, etc.)
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### pacing.create_employment_mutation(employed=True)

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
  [`Mutation`](pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)

### pacing.create_mat_intervention_mutation(medication='buprenorphine')

Create a mutation for starting medication-assisted treatment (MAT).

* **Return type:**
  [`Mutation`](pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)

### pacing.create_stable_housing_mutation()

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
  [`Mutation`](pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)

### Modules

| [`core`](pacing.core.html.md#module-pacing.core)             |                                    |
|--------------------------------------------------------------------------------------|------------------------------------|
| [`impl`](pacing.impl.html.md#module-pacing.impl)             |                                    |
| [`models`](pacing.models.html.md#module-pacing.models)         |                                    |
| [`platform`](pacing.platform.html.md#module-pacing.platform)     | Main PACING platform orchestrator. |
| [`privacy`](pacing.privacy.html.md#module-pacing.privacy)       |                                    |
| [`simulation`](pacing.simulation.html.md#module-pacing.simulation) |                                    |
