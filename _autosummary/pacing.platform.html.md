# pacing.platform

Main PACING platform orchestrator.

This module provides the primary entry point for initializing and configuring
the PACING platform with dependency injection.

### Classes

| [`BasicSessionStream`](#pacing.platform.BasicSessionStream)([operating_mode])   | Basic implementation of the session stream orchestrator.   |
|-----------------------------------------------------------------------------------------|------------------------------------------------------------|
| [`OperatingMode`](#pacing.platform.OperatingMode)(\*values)                | Operating mode for the platform.                           |
| [`PacingPlatform`](#pacing.platform.PacingPlatform)([operating_mode, ...])  | Main PACING platform class.                                |

### *class* pacing.platform.BasicSessionStream(operating_mode=OperatingMode.PROD_MODE)

Bases: [`ISessionStream`](pacing.core.session_interfaces.html.md#pacing.core.session_interfaces.ISessionStream)

Basic implementation of the session stream orchestrator.

This implementation coordinates audio capture, transcription, and agent
processing for a live clinical session.

#### *async* get_transcription_stream()

Get transcription stream (async generator).

#### *property* is_active *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Check if session is active.

#### register_agent(agent)

Register a sidecar agent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* registered_agents *: [List](https://docs.python.org/3/library/typing.html#typing.List)[[ISidecarAgent](pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)]*

Get registered agents.

#### *async* start_session(session_metadata, audio_provider, transcriber)

Start a new clinical session.

* **Parameters:**
  * **session_metadata** ([`SessionMetadata`](pacing.models.data_models.html.md#pacing.models.data_models.SessionMetadata)) – Session information
  * **audio_provider** ([`IAudioProvider`](pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)) – Source of audio data
  * **transcriber** ([`ITranscriber`](pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)) – Speech-to-text engine
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* stop_session()

Stop the current session.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### unregister_agent(agent)

Unregister a sidecar agent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* pacing.platform.OperatingMode(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Operating mode for the platform.

DEV_MODE: Persists raw data (audio, transcripts) for debugging and auditing
PROD_MODE: Ephemeral raw data, only structured extractions are retained

### *class* pacing.platform.PacingPlatform(operating_mode=OperatingMode.PROD_MODE, transcriber=None, risk_model=None)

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
  [*RiskReport*](pacing.html.md#pacing.RiskReport)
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
  [*SimulationContext*](pacing.html.md#pacing.SimulationContext)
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
