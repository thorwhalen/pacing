# pacing.core.agent_interfaces

Agent interfaces for the PACING platform.

Sidecar agents are parallel processes that subscribe to the transcription stream
and perform specialized tasks (guidance, auditing, scribe extraction, etc.).

### Classes

| [`IScribeAgent`](#pacing.core.agent_interfaces.IScribeAgent)()   | Specialized interface for scribe agents that extract structured entities.   |
|-------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`ISidecarAgent`](#pacing.core.agent_interfaces.ISidecarAgent)()  | Abstract interface for sidecar agents.                                      |

### *class* pacing.core.agent_interfaces.IScribeAgent

Bases: [`ISidecarAgent`](#pacing.core.agent_interfaces.ISidecarAgent)

Specialized interface for scribe agents that extract structured entities.

Scribe agents parse transcriptions to identify and extract:

- Medications mentioned
- Life events discussed
- Substance use reported
- Interventions planned

#### clear_extracted_entities()

Clear the extracted entities buffer.

Typically called at the start of a new session.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod* get_extracted_entities()

Retrieve all entities extracted so far in this session.

* **Returns:**
  Extracted entities with confidence scores
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`ExtractedEntity`](pacing.models.data_models.html.md#pacing.models.data_models.ExtractedEntity)]

### Notes

- This list accumulates during a session
- Call this at session end to get the complete extraction

### *class* pacing.core.agent_interfaces.ISidecarAgent

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Abstract interface for sidecar agents.

Sidecar agents are independent processes that observe the transcription stream
and perform specialized analysis in real-time. Examples include:

- **Guide**: Monitors for missing information and prompts the clinician
- **Auditor**: Flags low-confidence transcription segments for review
- **Scribe**: Extracts structured entities (medications, events) from text

Design Philosophy:

- Agents should be independent and non-blocking
- They should handle their own state and context
- They communicate via well-defined outputs (e.g., ReviewQueueItems, ExtractedEntities)
- Agents should be composable (multiple agents can run simultaneously)

Privacy Considerations:

- Agents receive transcriptions but not raw audio (separation of concerns)
- Extracted data (entities) is retained; raw transcriptions may be ephemeral

#### *abstractmethod* get_agent_name()

Get the name of this agent.

* **Returns:**
  Human-readable agent name (e.g., “Guide”, “Auditor”, “Scribe”)
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### get_agent_status()

Get the current status of this agent.

* **Returns:**
  Status information (e.g., items processed, errors, queue size)
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### on_session_end(session_id)

Called when a clinical session ends.

Use this to finalize processing, flush buffers, generate summaries, etc.

* **Parameters:**
  **session_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Unique identifier for the ending session
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### on_session_start(session_id, metadata)

Called when a new clinical session begins.

Use this to initialize agent state, clear buffers, etc.

* **Parameters:**
  * **session_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Unique identifier for this session
  * **metadata** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Session metadata (patient_id, clinician_id, etc.)
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod async* on_transcription_update(transcription, context=None)

Process a new transcription update.

This is the main callback that agents implement. It is called whenever
a new transcription (partial or final) becomes available.

* **Parameters:**
  * **transcription** ([`TranscriptionResult`](pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)) – The new transcription result
  * **context** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Optional context (session, patient and clinician ids, and the
    “operating_mode”: print or log what was said only in DEV_MODE)
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Notes

- This method should be non-blocking and fast
- Long-running processing should be done asynchronously
- Exceptions should be caught and logged, not propagated
