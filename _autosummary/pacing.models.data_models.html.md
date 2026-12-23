# pacing.models.data_models

Core data models for the PACING platform.

These Pydantic models define the structure of data flowing through the system,
ensuring type safety and validation at runtime.

### Classes

| [`ConfidenceLevel`](#pacing.models.data_models.ConfidenceLevel)(\*values)                          | Transcription confidence levels.                                      |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------|
| [`Event`](#pacing.models.data_models.Event)(\*, event_id, event_type, description, date) | A life event in the patient's history.                                |
| [`EventType`](#pacing.models.data_models.EventType)(\*values)                                | Types of life events tracked in the patient graph.                    |
| [`ExtractedEntity`](#pacing.models.data_models.ExtractedEntity)(\*, entity_type, value, ...)       | A structured entity extracted from transcription by the Scribe agent. |
| [`GraphEdge`](#pacing.models.data_models.GraphEdge)(\*, source_id, target_id, ...[, weight]) | An edge connecting nodes in the patient graph.                        |
| [`Intervention`](#pacing.models.data_models.Intervention)(\*, intervention_id, ...[, ...])      | A clinical intervention in the patient's treatment plan.              |
| [`InterventionType`](#pacing.models.data_models.InterventionType)(\*values)                         | Types of clinical interventions.                                      |
| [`PatientGraph`](#pacing.models.data_models.PatientGraph)(\*, patient_id[, events, ...])        | A structured representation of a patient's clinical history.          |
| [`ReviewQueueItem`](#pacing.models.data_models.ReviewQueueItem)(\*, item_id, transcription[, ...]) | An item flagged for human review.                                     |
| [`RiskFactor`](#pacing.models.data_models.RiskFactor)(\*, factor_name, contribution[, ...])   | A contributing factor to relapse risk.                                |
| [`RiskReport`](#pacing.models.data_models.RiskReport)(\*, patient_id, risk_score[, ...])      | Output from a risk assessment model.                                  |
| [`SessionMetadata`](#pacing.models.data_models.SessionMetadata)(\*, session_id, patient_id, ...)   | Metadata for a clinical session.                                      |
| [`SubstanceType`](#pacing.models.data_models.SubstanceType)(\*values)                            | Types of substances tracked.                                          |
| [`SubstanceUse`](#pacing.models.data_models.SubstanceUse)(\*, use_id, substance_type, ...)      | A substance use event or status change.                               |
| [`SubstanceUseStatus`](#pacing.models.data_models.SubstanceUseStatus)(\*values)                       | Status of substance use.                                              |
| [`TranscriptionResult`](#pacing.models.data_models.TranscriptionResult)(\*, text[, timestamp, ...])    | Result from a transcription operation.                                |

### *class* pacing.models.data_models.ConfidenceLevel(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Transcription confidence levels.

### *class* pacing.models.data_models.Event(\*, event_id, event_type, description, date, impact_score=None, metadata=<factory>)

Bases: `BaseModel`

A life event in the patient’s history.

Events represent significant occurrences that may impact relapse risk.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.models.data_models.EventType(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Types of life events tracked in the patient graph.

### *class* pacing.models.data_models.ExtractedEntity(\*, entity_type, value, confidence, source_text, timestamp=<factory>, metadata=<factory>)

Bases: `BaseModel`

A structured entity extracted from transcription by the Scribe agent.

### Examples

medications mentioned, life events discussed, substance use reported.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {'hide_input_in_errors': True}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.models.data_models.GraphEdge(`*`, source_id, target_id, relationship_type, weight=1.0)

Bases: `BaseModel`

An edge connecting nodes in the patient graph.

Edges can represent temporal or causal relationships.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.models.data_models.Intervention(`*`, intervention_id, intervention_type, description, start_date, end_date=None, effectiveness_score=None)

Bases: `BaseModel`

A clinical intervention in the patient’s treatment plan.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.models.data_models.InterventionType(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Types of clinical interventions.

### *class* pacing.models.data_models.PatientGraph(\*, patient_id, events=<factory>, substance_use_records=<factory>, interventions=<factory>, edges=<factory>, metadata=<factory>)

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

### *class* pacing.models.data_models.ReviewQueueItem(\*, item_id, transcription, flagged_at=<factory>, reason, priority=1, reviewed=False, reviewer_notes=None)

Bases: `BaseModel`

An item flagged for human review.

Used by the Auditor agent to track low-confidence transcription segments
that require verification.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {'hide_input_in_errors': True}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.models.data_models.RiskFactor(\*, factor_name, contribution, evidence=<factory>)

Bases: `BaseModel`

A contributing factor to relapse risk.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.models.data_models.RiskReport(\*, patient_id, risk_score, risk_factors=<factory>, timestamp=<factory>, model_version='default', confidence_interval=None)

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
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`RiskFactor`](#pacing.models.data_models.RiskFactor)]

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

### *class* pacing.models.data_models.SessionMetadata(`*`, session_id, patient_id, clinician_id, start_time, end_time=None, session_type='counseling')

Bases: `BaseModel`

Metadata for a clinical session.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.models.data_models.SubstanceType(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Types of substances tracked.

### *class* pacing.models.data_models.SubstanceUse(`*`, use_id, substance_type, status, date, severity=None, notes=None)

Bases: `BaseModel`

A substance use event or status change.

#### model_config *: [ClassVar](https://docs.python.org/3/library/typing.html#typing.ClassVar)[ConfigDict]* *= {}*

Configuration for the model, should be a dictionary conforming to [`ConfigDict`][pydantic.config.ConfigDict].

### *class* pacing.models.data_models.SubstanceUseStatus(\*values)

Bases: [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Status of substance use.

### *class* pacing.models.data_models.TranscriptionResult(\*, text, timestamp=<factory>, confidence_score, speaker_id=None, is_partial=False)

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

#### *property* confidence_level *: [ConfidenceLevel](#pacing.models.data_models.ConfidenceLevel)*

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
