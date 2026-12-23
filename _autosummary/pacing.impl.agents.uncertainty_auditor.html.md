# pacing.impl.agents.uncertainty_auditor

Uncertainty Auditor Agent for the PACING platform.

This agent monitors transcription confidence scores and flags low-confidence
segments for human verification, implementing a human-in-the-loop safety mechanism.

### Classes

| [`UncertaintyAuditor`](#pacing.impl.agents.uncertainty_auditor.UncertaintyAuditor)([confidence_threshold, ...])   | Sidecar agent that audits transcription confidence and flags uncertain segments.   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|

### *class* pacing.impl.agents.uncertainty_auditor.UncertaintyAuditor(confidence_threshold=0.7, max_queue_size=100, auto_flag_medical_terms=True)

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
