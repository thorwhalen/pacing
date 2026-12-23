> built 2026-12-23 16:09 UTC from feae901 (main) · pacing 0.0.10. Details: build_info.json

# index.html.md

# PACING: Platform for Agentic Clinical Intelligence with Networked Graphs

A clinical decision support system for Substance Use Disorder (SUD) treatment that combines real-time AI assistance with longitudinal risk analysis.

## 🎯 Overview

PACING is a **scaffold-first platform** designed for extensibility, auditability, and privacy. It operates in two distinct modes:

### 1. Live Session Mode (“The Stream”)

Real-time audio transcription with parallel **Agentic Sidecars** that assist clinicians:

- **Guide**: Monitors for missing critical information
- **Auditor**: Flags low-confidence transcriptions for human review
- **Scribe**: Extracts structured entities (medications, events) from conversations

### 2. Longitudinal Analysis Mode (“The Graph”)

Patient history visualization and risk modeling:

- **Risk Assessment**: Probabilistic models estimate relapse risk
- **What-If Simulation**: Explore hypothetical scenarios (“What if housing stabilizes?”)
- **Evidence-Based**: Models explain their reasoning with contributing factors

---

## 🏗️ Architecture Philosophy

### Glass Box Design

Unlike black-box AI, PACING is **auditable** and **explainable**:

- Risk models list contributing factors with evidence
- Low-confidence transcriptions are flagged for human review
- All decisions are traceable and verifiable

### Privacy by Design

Two operating modes enforce privacy boundaries:

- **`DEV_MODE`**: Raw audio/transcripts persisted for debugging
- **`PROD_MODE`**: Raw data is ephemeral; only structured extractions retained

### Plugin Architecture

Strictly typed dependency injection allows swapping components:

```python
# Inject your own transcriber
platform.set_transcriber(DeepgramTranscriber(api_key="..."))

# Inject your own risk model
platform.set_risk_model(MyCustomBayesianNetwork())

# Add custom agents
platform.register_agent(MyResearchAgent())
```

---

## 🚀 Quick Start

### Installation

```bash
pip install -e .
```

### Basic Usage: Live Session Mode

```python
import asyncio
from datetime import datetime
from pacing import (
    PacingPlatform,
    OperatingMode,
    SessionMetadata,
    MockAudioProvider,
    UncertaintyAuditor,
)

# Initialize platform in DEV mode
platform = PacingPlatform(operating_mode=OperatingMode.DEV_MODE)

# Register agents
auditor = UncertaintyAuditor(confidence_threshold=0.70)
platform.register_agent(auditor)

# Create session metadata
session = SessionMetadata(
    session_id="session_001",
    patient_id="patient_123",
    clinician_id="clinician_456",
    start_time=datetime.now(),
    session_type="counseling",
)

# Start live session with mock audio
audio = MockAudioProvider(total_duration_sec=30.0)


async def run_session():
    await platform.start_live_session(session, audio)
    # Session runs until audio completes or stopped manually
    await asyncio.sleep(35)
    await platform.stop_live_session()

    # Check what was flagged
    review_queue = auditor.get_review_queue()
    print(f"Flagged {len(review_queue)} segments for review:")
    for item in review_queue:
        print(f"  - [{item.priority}] {item.transcription.text}")
        print(f"    Reason: {item.reason}")


asyncio.run(run_session())
```

### Basic Usage: Risk Assessment

```python
from datetime import datetime, timedelta
from pacing import (
    PacingPlatform,
    PatientGraph,
    Event,
    EventType,
    SubstanceUse,
    SubstanceType,
    SubstanceUseStatus,
    Intervention,
    InterventionType,
)

# Initialize platform
platform = PacingPlatform()

# Create patient graph
patient = PatientGraph(
    patient_id="patient_123",
    events=[
        Event(
            event_id="evt_001",
            event_type=EventType.JOB_CHANGE,
            description="Lost job due to budget cuts",
            date=datetime.now() - timedelta(days=15),
            impact_score=-0.7,
        )
    ],
    substance_use_records=[
        SubstanceUse(
            use_id="use_001",
            substance_type=SubstanceType.OPIOIDS,
            status=SubstanceUseStatus.REMISSION,
            date=datetime.now() - timedelta(days=180),
            notes="6 months sober",
        )
    ],
    interventions=[
        Intervention(
            intervention_id="int_001",
            intervention_type=InterventionType.MEDICATION,
            description="Buprenorphine 8mg daily",
            start_date=datetime.now() - timedelta(days=180),
            effectiveness_score=0.85,
        )
    ],
)

# Calculate risk
report = platform.calculate_risk(patient)

print(f"Risk Score: {report.risk_score:.2%}")
print("\nContributing Factors:")
for factor in report.risk_factors:
    direction = "↑" if factor.contribution > 0 else "↓"
    print(f"  {direction} {factor.factor_name}: {abs(factor.contribution):.2%}")
    for evidence in factor.evidence:
        print(f"      - {evidence}")
```

### Basic Usage: What-If Simulation

```python
from pacing import (
    PacingPlatform,
    create_stable_housing_mutation,
    create_employment_mutation,
    create_mat_intervention_mutation,
)

# Initialize platform with simulation-capable model
platform = PacingPlatform()

# Get simulation context
sim = platform.get_simulation_context(patient)

# Scenario 1: What if housing stabilizes?
result = sim.simulate_mutation(create_stable_housing_mutation())

print(f"Current Risk: {result['baseline_risk']:.2%}")
print(f"With Stable Housing: {result['modified_risk']:.2%}")
print(f"Risk Change: {result['delta']:.2%}")
print(f"\n{result['explanation']}")

# Scenario 2: Compare multiple scenarios
scenarios = {
    "Baseline": [],
    "Stable Housing": [create_stable_housing_mutation()],
    "Housing + Employment": [
        create_stable_housing_mutation(),
        create_employment_mutation(employed=True),
    ],
    "Full Support": [
        create_stable_housing_mutation(),
        create_employment_mutation(employed=True),
        create_mat_intervention_mutation(),
    ],
}

comparison = sim.compare_scenarios(scenarios)

print("\n📊 Scenario Comparison:")
for scenario_name in comparison["ranked"]:
    result = comparison["scenarios"][scenario_name]
    print(f"  {scenario_name}: {result['modified_risk']:.2%}")

print(f"\n✅ Best Scenario: {comparison['best_scenario']}")
```

---

## 🔌 Extending PACING

### Adding a Custom Transcriber

```python
from pacing.core.transcription_interfaces import ITranscriber
from pacing.models.data_models import TranscriptionResult
import numpy as np


class DeepgramTranscriber(ITranscriber):
    def __init__(self, api_key: str):
        self.api_key = api_key
        # Initialize Deepgram client...

    async def transcribe_chunk(
        self, audio_chunk: np.ndarray, sample_rate: int, is_final: bool = False
    ) -> TranscriptionResult:
        # Call Deepgram API...
        # Return TranscriptionResult with text and confidence
        pass

    def supports_speaker_diarization(self) -> bool:
        return True


# Use it
platform.set_transcriber(DeepgramTranscriber(api_key="your_key"))
```

### Adding a Custom Risk Model

```python
from pacing.core.model_interfaces import ISimulationModel
from pacing.models.data_models import PatientGraph, RiskReport


class MyBayesianNetwork(ISimulationModel):
    def calculate_risk(self, patient_data: PatientGraph, options=None) -> RiskReport:
        # Your probabilistic inference logic
        # (e.g., using pgmpy, PyMC, or custom implementation)
        pass

    def calculate_risk_delta(self, baseline, modified, options=None):
        # Compare baseline vs modified scenarios
        pass


# Use it
platform.set_risk_model(MyBayesianNetwork())
```

### Adding a Custom Sidecar Agent

```python
from pacing.core.agent_interfaces import ISidecarAgent
from pacing.models.data_models import TranscriptionResult


class GuideAgent(ISidecarAgent):
    """Monitors for missing critical information."""

    def __init__(self):
        self.required_topics = {"housing", "employment", "medications"}
        self.covered_topics = set()

    async def on_transcription_update(
        self, transcription: TranscriptionResult, context=None
    ):
        text_lower = transcription.text.lower()

        # Check if any required topic is mentioned
        for topic in self.required_topics:
            if topic in text_lower:
                self.covered_topics.add(topic)

        # Alert if topics are missing
        missing = self.required_topics - self.covered_topics
        if missing:
            print(f"[Guide] Consider asking about: {', '.join(missing)}")

    def get_agent_name(self) -> str:
        return "GuideAgent"


# Use it
platform.register_agent(GuideAgent())
```

---

## 📁 Project Structure

```default
pacing/
├── core/                         # Abstract interfaces (ABCs)
│   ├── audio_interfaces.py       # IAudioProvider
│   ├── transcription_interfaces.py  # ITranscriber
│   ├── agent_interfaces.py       # ISidecarAgent, IScribeAgent
│   ├── model_interfaces.py       # IRiskModel, ISimulationModel
│   └── session_interfaces.py     # ISessionStream
│
├── models/                       # Pydantic data models
│   └── data_models.py            # TranscriptionResult, PatientGraph, RiskReport, etc.
│
├── impl/                         # Concrete implementations
│   ├── defaults/                 # Mock implementations
│   │   ├── mock_audio.py         # MockAudioProvider, ScriptedAudioProvider
│   │   ├── mock_transcriber.py   # MockTranscriber, AdaptiveConfidenceTranscriber
│   │   └── mock_risk_model.py    # MockBayesianModel, MockSimulationModel
│   │
│   └── agents/                   # Sidecar agents
│       └── uncertainty_auditor.py  # UncertaintyAuditor (flags low-confidence)
│
├── privacy/                      # Data handling & redaction
│   └── (future: retention policies, PHI filtering)
│
├── simulation/                   # What-If analysis engine
│   └── simulation_engine.py      # SimulationContext, Mutation
│
└── platform.py                   # PacingPlatform (main orchestrator)
```

---

## 🔒 Privacy & Security

### Operating Modes

| Mode          | Raw Audio   | Transcripts   | Extracted Entities   |
|---------------|-------------|---------------|----------------------|
| **DEV_MODE**  | Persisted   | Persisted     | Persisted            |
| **PROD_MODE** | Ephemeral   | Ephemeral     | Persisted            |

In `PROD_MODE` the platform prints session and item ids, never what was said. The mode reaches every agent as `context["operating_mode"]`; an agent that prints or logs should check it, as `UncertaintyAuditor` does.

### Recommendations for Production

1. **Use PROD_MODE** unless debugging
2. **Implement PHI filtering** in the privacy module
3. **Encrypt stored entities** at rest
4. **Set retention policies** for review queues
5. **Audit access** to patient graphs
6. **Obtain informed consent** for AI assistance

---

## 🧪 Testing

### Running Mock Demonstrations

The platform includes mock implementations for testing without external dependencies:

```python
# Mock audio (generates synthetic audio)
audio = MockAudioProvider(total_duration_sec=60.0)

# Mock transcriber (returns scripted text)
transcriber = MockTranscriber(latency_ms=50)

# Mock risk model (rule-based heuristics)
model = MockBayesianModel(base_risk=0.50)
```

### Testing the Auditor

```python
from pacing import MockTranscriber, AdaptiveConfidenceTranscriber

# Use adaptive transcriber to generate low-confidence segments
transcriber = AdaptiveConfidenceTranscriber()

# The auditor will automatically flag segments with:
# - Confidence < 0.70
# - Medical terms (even if confidence is acceptable)
```

---

## 🎓 Research Use Cases

PACING is designed to support clinical research:

### Example 1: Studying Information Gathering Patterns

```python
# Add a custom agent to track which topics are discussed
class TopicTrackingAgent(ISidecarAgent):
    def __init__(self):
        self.topic_mentions = {}

    async def on_transcription_update(self, transcription, context):
        # Count topic mentions over time
        pass
```

### Example 2: Testing Risk Model Variants

```python
# Compare multiple risk models on the same patient data
models = {
    "Rule-Based": RuleBasedModel(),
    "Bayesian Network": BayesianNetworkModel(),
    "Random Forest": MLModel(),
}

for name, model in models.items():
    platform.set_risk_model(model)
    report = platform.calculate_risk(patient_graph)
    print(f"{name}: {report.risk_score:.2%}")
```

### Example 3: Evaluating Simulation Accuracy

```python
# Compare predicted vs actual outcomes
sim = platform.get_simulation_context(patient_baseline)
prediction = sim.simulate_mutation(housing_mutation)

# Later, compare to actual outcome
actual_outcome = load_patient_data_at_followup(patient_id, months=6)
actual_report = platform.calculate_risk(actual_outcome)

accuracy = abs(prediction["modified_risk"] - actual_report.risk_score)
print(f"Prediction error: {accuracy:.2%}")
```

---

## 🛠️ Development Roadmap

### Planned Features

- Guide Agent implementation
- Scribe Agent with LLM-based entity extraction
- PHI filtering in privacy module
- Session persistence & replay
- Web dashboard for review queues
- Integration with EHR systems (FHIR)
- Real audio providers (PyAudio, sounddevice)
- Production transcribers (Deepgram, Whisper)
- Real probabilistic models (pgmpy, PyMC)

### Contributing

This is a research scaffold. To add features:

1. Define interfaces in `pacing/core/`
2. Implement in `pacing/impl/`
3. Add tests demonstrating usage
4. Update this README with examples

---

## 📚 Technical Background

### Why “Glass Box” AI?

In clinical settings, unexplainable AI creates liability and trust issues. PACING enforces:

- **Explainability**: Models must list contributing factors
- **Auditability**: Human-in-the-loop verification of uncertain data
- **Traceability**: All decisions have evidence trails

### Why Separate “Raw” from “Extracted” Data?

Audio/transcripts are high-dimensional and privacy-sensitive. Structured extractions (medications, events) are:

- Lower-dimensional (easier to analyze)
- Easier to anonymize
- Sufficient for most downstream tasks

This separation enables PROD_MODE’s ephemeral raw data policy.

### Why Plugin Architecture?

Clinical research requires flexibility:

- Test multiple transcription APIs
- Compare different risk models
- Add domain-specific agents
- Adapt to new research questions

The interface-based design makes these variations trivial.

---

## 📄 License

MIT License - see LICENSE file for details

---

## 🤝 Citation

If you use PACING in research, please cite:

```bibtex
@software{pacing2026,
  title={PACING: Platform for Agentic Clinical Intelligence with Networked Graphs},
  author={Thor Whalen},
  year={2026},
  url={https://github.com/thorwhalen/pacing}
}
```

---

**⚕️ Clinical Disclaimer**: PACING is a research tool. It is not FDA-approved and should not be used as the sole basis for clinical decisions. Always defer to trained clinicians and established clinical protocols.


# api.html.md

# API reference

| [`pacing`](_autosummary/pacing.html.md#module-pacing)   | PACING: Platform for Agentic Clinical Intelligence with Networked Graphs   |
|-------------------------------------------------------------------------|----------------------------------------------------------------------------|


# _autosummary/pacing.html.md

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

| [`create_stable_housing_mutation`](_autosummary/pacing.html.md#pacing.create_stable_housing_mutation)()               | Create a mutation representing stable housing.                      |
|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| [`create_employment_mutation`](_autosummary/pacing.html.md#pacing.create_employment_mutation)([employed])         | Create a mutation representing employment status change.            |
| [`create_mat_intervention_mutation`](_autosummary/pacing.html.md#pacing.create_mat_intervention_mutation)([medication]) | Create a mutation for starting medication-assisted treatment (MAT). |

### Classes

| [`PacingPlatform`](_autosummary/pacing.html.md#pacing.PacingPlatform)([operating_mode, ...])              | Main PACING platform class.                                                      |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| [`OperatingMode`](_autosummary/pacing.html.md#pacing.OperatingMode)(\*values)                            | Operating mode for the platform.                                                 |
| [`TranscriptionResult`](_autosummary/pacing.html.md#pacing.TranscriptionResult)(\*, text[, timestamp, ...])    | Result from a transcription operation.                                           |
| [`PatientGraph`](_autosummary/pacing.html.md#pacing.PatientGraph)(\*, patient_id[, events, ...])        | A structured representation of a patient's clinical history.                     |
| [`Event`](_autosummary/pacing.html.md#pacing.Event)(\*, event_id, event_type, description, date) | A life event in the patient's history.                                           |
| [`EventType`](_autosummary/pacing.html.md#pacing.EventType)(\*values)                                | Types of life events tracked in the patient graph.                               |
| [`SubstanceUse`](_autosummary/pacing.html.md#pacing.SubstanceUse)(\*, use_id, substance_type, ...)      | A substance use event or status change.                                          |
| [`SubstanceType`](_autosummary/pacing.html.md#pacing.SubstanceType)(\*values)                            | Types of substances tracked.                                                     |
| [`SubstanceUseStatus`](_autosummary/pacing.html.md#pacing.SubstanceUseStatus)(\*values)                       | Status of substance use.                                                         |
| [`Intervention`](_autosummary/pacing.html.md#pacing.Intervention)(\*, intervention_id, ...[, ...])      | A clinical intervention in the patient's treatment plan.                         |
| [`InterventionType`](_autosummary/pacing.html.md#pacing.InterventionType)(\*values)                         | Types of clinical interventions.                                                 |
| [`RiskReport`](_autosummary/pacing.html.md#pacing.RiskReport)(\*, patient_id, risk_score[, ...])      | Output from a risk assessment model.                                             |
| [`SessionMetadata`](_autosummary/pacing.html.md#pacing.SessionMetadata)(\*, session_id, patient_id, ...)   | Metadata for a clinical session.                                                 |
| [`SimulationContext`](_autosummary/pacing.html.md#pacing.SimulationContext)(baseline_graph, model)           | Context for running What-If simulations on patient data.                         |
| [`Mutation`](_autosummary/pacing.html.md#pacing.Mutation)(mutation_type, parameters[, ...])         | A modification to apply to a patient graph for simulation.                       |
| [`MutationType`](_autosummary/pacing.html.md#pacing.MutationType)(\*values)                             | Types of mutations that can be applied to a patient graph.                       |
| [`MockTranscriber`](_autosummary/pacing.html.md#pacing.MockTranscriber)([script, latency_ms, ...])         | Mock transcriber that yields pre-scripted text.                                  |
| [`AdaptiveConfidenceTranscriber`](_autosummary/pacing.html.md#pacing.AdaptiveConfidenceTranscriber)([script, ...])       | Mock transcriber that adjusts confidence based on text characteristics.          |
| [`MockAudioProvider`](_autosummary/pacing.html.md#pacing.MockAudioProvider)([sample_rate, ...])              | Mock audio provider that generates synthetic audio signals.                      |
| [`MockBayesianModel`](_autosummary/pacing.html.md#pacing.MockBayesianModel)([base_risk])                     | Mock risk model using simple rule-based logic.                                   |
| [`MockSimulationModel`](_autosummary/pacing.html.md#pacing.MockSimulationModel)([base_risk])                   | Mock model that supports What-If simulation.                                     |
| [`UncertaintyAuditor`](_autosummary/pacing.html.md#pacing.UncertaintyAuditor)([confidence_threshold, ...])    | Sidecar agent that audits transcription confidence and flags uncertain segments. |

### *class* pacing.AdaptiveConfidenceTranscriber(script=None, latency_ms=50.0, base_confidence=0.85, confidence_variance=0.1)

Bases: [`MockTranscriber`](_autosummary/pacing.impl.defaults.mock_transcriber.html.md#pacing.impl.defaults.mock_transcriber.MockTranscriber)

Mock transcriber that adjusts confidence based on text characteristics.

This variant simulates more realistic confidence scores by:

- Lowering confidence for longer utterances (harder to transcribe)
- Lowering confidence for utterances with medical/technical terms
- Lowering confidence for utterances with negations (tricky)

#### *async* transcribe_chunk(audio_chunk, sample_rate, is_final=False)

Transcribe with adaptive confidence.

* **Return type:**
  [`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)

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

Bases: [`IAudioProvider`](_autosummary/pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)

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

Bases: [`IRiskModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.IRiskModel)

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
  * **patient_data** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration
* **Returns:**
  Risk assessment with contributing factors
* **Return type:**
  [`RiskReport`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.RiskReport)

#### get_model_metadata()

Get model metadata.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### get_model_version()

Get model version.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### *class* pacing.MockSimulationModel(base_risk=0.5)

Bases: [`MockBayesianModel`](_autosummary/pacing.impl.defaults.mock_risk_model.html.md#pacing.impl.defaults.mock_risk_model.MockBayesianModel), [`ISimulationModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.ISimulationModel)

Mock model that supports What-If simulation.

Extends MockBayesianModel to enable scenario comparison.

#### calculate_risk_delta(baseline, modified, options=None)

Calculate risk change between baseline and modified scenarios.

* **Parameters:**
  * **baseline** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Current patient state
  * **modified** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Hypothetical patient state
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration
* **Returns:**
  Risk comparison with delta and explanation
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### *class* pacing.MockTranscriber(script=None, latency_ms=50.0, base_confidence=0.85, confidence_variance=0.1)

Bases: [`ITranscriber`](_autosummary/pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)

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
  [`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)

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
  **graph** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The graph to modify
* **Returns:**
  A new graph with the mutation applied
* **Return type:**
  [`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)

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
  * **patient_graph** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Risk assessment
* **Return type:**
  [*RiskReport*](_autosummary/pacing.html.md#pacing.RiskReport)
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
  **patient_graph** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
* **Returns:**
  Context for running simulations
* **Return type:**
  [*SimulationContext*](_autosummary/pacing.html.md#pacing.SimulationContext)
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If risk model doesn’t support simulation

#### register_agent(agent)

Register a sidecar agent.

* **Parameters:**
  **agent** ([`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – Sidecar agent implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### set_risk_model(model)

Inject a custom risk model.

* **Parameters:**
  **model** ([`IRiskModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.IRiskModel)) – Risk model implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### set_transcriber(transcriber)

Inject a custom transcriber.

* **Parameters:**
  **transcriber** ([`ITranscriber`](_autosummary/pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)) – Transcriber implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* start_live_session(session_metadata, audio_provider)

Start a live clinical session.

* **Parameters:**
  * **session_metadata** ([`SessionMetadata`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.SessionMetadata)) – Session information
  * **audio_provider** ([`IAudioProvider`](_autosummary/pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)) – Audio source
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
  **agent** ([`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – Sidecar agent to remove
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
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`RiskFactor`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.RiskFactor)]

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
  * **scenarios** ([`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)]]) – Dict mapping scenario names to mutation lists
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
  **new_baseline** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The new baseline patient state
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### simulate_multiple_mutations(mutations, options=None)

Simulate the combined impact of multiple mutations.

This allows exploring complex scenarios like:
“What if housing stabilizes AND patient starts MAT AND gets employed?”

* **Parameters:**
  * **mutations** ([`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)]) – List of mutations to apply together
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Simulation results with risk comparison
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

#### simulate_mutation(mutation, options=None)

Simulate the impact of a single mutation.

* **Parameters:**
  * **mutation** ([`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)) – The hypothetical change to apply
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

#### *property* confidence_level *: [ConfidenceLevel](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ConfidenceLevel)*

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

Bases: [`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)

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
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`ReviewQueueItem`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ReviewQueueItem)]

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
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`ReviewQueueItem`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ReviewQueueItem)]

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
  * **transcription** ([`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)) – The transcription to audit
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
  [`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)

### pacing.create_mat_intervention_mutation(medication='buprenorphine')

Create a mutation for starting medication-assisted treatment (MAT).

* **Return type:**
  [`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)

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
  [`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)

### Modules

| [`core`](_autosummary/pacing.core.html.md#module-pacing.core)             |                                    |
|--------------------------------------------------------------------------------------|------------------------------------|
| [`impl`](_autosummary/pacing.impl.html.md#module-pacing.impl)             |                                    |
| [`models`](_autosummary/pacing.models.html.md#module-pacing.models)         |                                    |
| [`platform`](_autosummary/pacing.platform.html.md#module-pacing.platform)     | Main PACING platform orchestrator. |
| [`privacy`](_autosummary/pacing.privacy.html.md#module-pacing.privacy)       |                                    |
| [`simulation`](_autosummary/pacing.simulation.html.md#module-pacing.simulation) |                                    |


# _autosummary/pacing.core.html.md

# pacing.core

### Modules

| [`agent_interfaces`](_autosummary/pacing.core.agent_interfaces.html.md#module-pacing.core.agent_interfaces)                 | Agent interfaces for the PACING platform.          |
|-----------------------------------------------------------------------------------------------------------------------|----------------------------------------------------|
| [`audio_interfaces`](_autosummary/pacing.core.audio_interfaces.html.md#module-pacing.core.audio_interfaces)                 | Audio provider interfaces for the PACING platform. |
| [`model_interfaces`](_autosummary/pacing.core.model_interfaces.html.md#module-pacing.core.model_interfaces)                 | Risk model interfaces for the PACING platform.     |
| [`session_interfaces`](_autosummary/pacing.core.session_interfaces.html.md#module-pacing.core.session_interfaces)             | Session stream interfaces for the PACING platform. |
| [`transcription_interfaces`](_autosummary/pacing.core.transcription_interfaces.html.md#module-pacing.core.transcription_interfaces) | Transcription interfaces for the PACING platform.  |


# _autosummary/pacing.core.agent_interfaces.html.md

# pacing.core.agent_interfaces

Agent interfaces for the PACING platform.

Sidecar agents are parallel processes that subscribe to the transcription stream
and perform specialized tasks (guidance, auditing, scribe extraction, etc.).

### Classes

| [`IScribeAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.IScribeAgent)()   | Specialized interface for scribe agents that extract structured entities.   |
|-------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)()  | Abstract interface for sidecar agents.                                      |

### *class* pacing.core.agent_interfaces.IScribeAgent

Bases: [`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)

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
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`ExtractedEntity`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ExtractedEntity)]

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
  * **transcription** ([`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)) – The new transcription result
  * **context** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Optional context (session, patient and clinician ids, and the
    “operating_mode”: print or log what was said only in DEV_MODE)
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Notes

- This method should be non-blocking and fast
- Long-running processing should be done asynchronously
- Exceptions should be caught and logged, not propagated


# _autosummary/pacing.core.audio_interfaces.html.md

# pacing.core.audio_interfaces

Audio provider interfaces for the PACING platform.

These interfaces define how audio is captured and streamed into the system.
Implementations can range from microphone input to file playback to network streams.

### Classes

| [`IAudioProvider`](_autosummary/pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)()   | Abstract interface for audio input sources.   |
|---------------------------------------------------------------------|-----------------------------------------------|

### *class* pacing.core.audio_interfaces.IAudioProvider

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Abstract interface for audio input sources.

This interface allows the system to be agnostic to the audio source,
enabling different implementations for:

- Live microphone input
- Pre-recorded audio files
- Network audio streams
- Mock/synthetic audio for testing

The audio provider is responsible for:

1. Starting and stopping audio capture
2. Yielding audio chunks at a consistent sample rate
3. Handling audio device configuration

#### *abstractmethod* get_audio_chunks()

Yield audio data chunks as they become available.

* **Yields:**
  *np.ndarray* – Audio samples (typically float32 or int16)
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[*ndarray*]

### Notes

- The sample rate should be consistent and queryable via get_sample_rate()
- Chunk sizes may vary depending on the implementation
- This is a blocking iterator; use get_audio_chunks_async() for async

#### *async* get_audio_chunks_async()

Asynchronously yield audio data chunks.

This is the preferred method for real-time streaming applications.

* **Yields:**
  *np.ndarray* – Audio samples
* **Return type:**
  [*AsyncIterator*](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[*ndarray*]

### Example

async for chunk in audio_provider.get_audio_chunks_async():
: await transcriber.transcribe_chunk(chunk)

#### *abstractmethod* get_sample_rate()

Get the audio sample rate in Hz.

* **Returns:**
  Sample rate (e.g., 16000, 44100)
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### *property* is_streaming *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Check if audio is currently being streamed.

* **Returns:**
  True if stream is active
* **Return type:**
  [*bool*](https://docs.python.org/3/builtins/functions.html#bool)

#### *abstractmethod* start_stream()

Initialize and start the audio stream.

* **Raises:**
  * **AudioDeviceError** – If the audio device cannot be opened
  * **ConfigurationError** – If audio parameters are invalid
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod* stop_stream()

Stop the audio stream and release resources.

This method should be idempotent (safe to call multiple times).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/pacing.core.model_interfaces.html.md

# pacing.core.model_interfaces

Risk model interfaces for the PACING platform.

These interfaces define how probabilistic models assess relapse risk based on
patient data. Models can range from simple rule-based systems to complex
Bayesian networks or machine learning models.

### Classes

| [`IRiskModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.IRiskModel)()       | Abstract interface for relapse risk assessment models.         |
|---------------------------------------------------------------------|----------------------------------------------------------------|
| [`ISimulationModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.ISimulationModel)() | Extended interface for models that support What-If simulation. |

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
  * **patient_data** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The patient’s clinical history as a graph
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration (e.g., time horizon, focus areas)
* **Returns:**
  Risk assessment with score and contributing factors
* **Return type:**
  [`RiskReport`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.RiskReport)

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
  **patient_data** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient graph to validate
* **Returns:**
  True if data is valid
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If data is invalid (with explanation)

### *class* pacing.core.model_interfaces.ISimulationModel

Bases: [`IRiskModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.IRiskModel)

Extended interface for models that support What-If simulation.

Simulation models can handle hypothetical modifications to patient data
and compare the resulting risk to a baseline.

#### *abstractmethod* calculate_risk_delta(baseline, modified, options=None)

Calculate the change in risk between baseline and modified scenarios.

* **Parameters:**
  * **baseline** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The current/actual patient state
  * **modified** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The hypothetical patient state (e.g., “What if housing stable?”)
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


# _autosummary/pacing.core.session_interfaces.html.md

# pacing.core.session_interfaces

Session stream interfaces for the PACING platform.

The session stream is the central orchestrator that connects audio providers,
transcribers, and sidecar agents.

### Classes

| [`ISessionStream`](_autosummary/pacing.core.session_interfaces.html.md#pacing.core.session_interfaces.ISessionStream)()   | Abstract interface for the live session stream orchestrator.   |
|---------------------------------------------------------------------|----------------------------------------------------------------|

### *class* pacing.core.session_interfaces.ISessionStream

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Abstract interface for the live session stream orchestrator.

The SessionStream is responsible for:

1. Coordinating audio capture, transcription, and agent processing
2. Managing the session lifecycle (start, stop, pause)
3. Broadcasting transcription updates to all registered agents
4. Handling errors and recovery

Design Philosophy:

- The stream is the “nervous system” of the live mode
- It enforces privacy boundaries (agents don’t see raw audio)
- It’s observable (agents subscribe to it)
- It’s composable (add/remove agents dynamically)

#### *abstractmethod* get_transcription_stream()

Get an async iterator of transcription results.

This allows external observers to monitor transcriptions without
registering as full sidecar agents.

* **Yields:**
  *TranscriptionResult* – Transcriptions as they occur
* **Return type:**
  [*AsyncIterator*](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[*TranscriptionResult*](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)]

#### *abstract property* is_active *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Check if a session is currently active.

* **Returns:**
  True if session is running
* **Return type:**
  [*bool*](https://docs.python.org/3/builtins/functions.html#bool)

#### *abstractmethod* register_agent(agent)

Register a sidecar agent to receive transcription updates.

* **Parameters:**
  **agent** ([`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – The agent to register
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Notes

- Agents can be registered before or during a session
- Multiple agents of the same type can be registered

#### *property* registered_agents *: [List](https://docs.python.org/3/library/typing.html#typing.List)[[ISidecarAgent](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)]*

Get list of currently registered agents.

* **Returns:**
  All registered agents
* **Return type:**
  *List*[[*ISidecarAgent*](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)]

#### *abstractmethod async* start_session(session_metadata, audio_provider, transcriber)

Start a new clinical session.

* **Parameters:**
  * **session_metadata** ([`SessionMetadata`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.SessionMetadata)) – Session information
  * **audio_provider** ([`IAudioProvider`](_autosummary/pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)) – Source of audio data
  * **transcriber** ([`ITranscriber`](_autosummary/pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)) – Speech-to-text engine
* **Raises:**
  **SessionError** – If session cannot be started
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod async* stop_session()

Stop the current session and finalize processing.

This method:

1. Stops audio capture
2. Flushes any pending transcriptions
3. Notifies all agents that the session has ended
4. Cleans up resources

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod* unregister_agent(agent)

Unregister a sidecar agent.

* **Parameters:**
  **agent** ([`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – The agent to unregister
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/pacing.core.transcription_interfaces.html.md

# pacing.core.transcription_interfaces

Transcription interfaces for the PACING platform.

These interfaces define how audio is converted to text. Implementations can use
various speech-to-text services (Deepgram, Whisper, Google Speech, etc.) or
mock transcribers for testing.

### Classes

| [`ITranscriber`](_autosummary/pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)()   | Abstract interface for speech-to-text transcription.   |
|-------------------------------------------------------------------|--------------------------------------------------------|

### *class* pacing.core.transcription_interfaces.ITranscriber

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Abstract interface for speech-to-text transcription.

This interface allows the system to support multiple transcription backends
without changing the core logic. The transcriber is responsible for:

1. Converting audio chunks to text
2. Providing confidence scores for transcriptions
3. Handling partial (streaming) transcriptions
4. Speaker diarization (if supported)

Design Philosophy:

- Transcribers should be stateless or manage their own state
- They should handle their own buffering and context management
- Confidence scores must be normalized to [0.0, 1.0]

#### get_model_info()

Get information about the transcription model.

* **Returns:**
  Model metadata (name, version, language, etc.)
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### *abstractmethod* supports_speaker_diarization()

Check if this transcriber supports speaker diarization.

* **Returns:**
  True if speaker_id will be populated in TranscriptionResult
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### *abstractmethod async* transcribe_chunk(audio_chunk, sample_rate, is_final=False)

Transcribe a single audio chunk.

* **Parameters:**
  * **audio_chunk** (`ndarray`) – Audio samples (typically float32 or int16)
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Sample rate in Hz
  * **is_final** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether this is the final chunk in a sequence
* **Returns:**
  The transcription with confidence score
* **Return type:**
  [`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)

### Notes

- For streaming transcription, is_final=False produces partial results
- Implementations should handle silence gracefully
- Empty audio should return empty text with high confidence

#### *async* transcribe_stream(audio_stream, sample_rate)

Transcribe a stream of audio chunks.

This is a convenience method that processes an audio stream and yields
transcription results. The default implementation calls transcribe_chunk()
for each audio chunk.

* **Parameters:**
  * **audio_stream** ([`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[`ndarray`]) – Async iterator of audio chunks
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Sample rate in Hz
* **Yields:**
  *TranscriptionResult* – Transcriptions as they become available
* **Return type:**
  [*AsyncIterator*](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[*TranscriptionResult*](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)]

### Example

async for result in transcriber.transcribe_stream(audio_stream, 16000):
: print(f”{result.text} (confidence: {result.confidence_score})”)


# _autosummary/pacing.impl.html.md

# pacing.impl

### Modules

| [`agents`](_autosummary/pacing.impl.agents.html.md#module-pacing.impl.agents)     |    |
|---------------------------------------------------------------------------------------|----|
| [`defaults`](_autosummary/pacing.impl.defaults.html.md#module-pacing.impl.defaults) |    |


# _autosummary/pacing.impl.agents.html.md

# pacing.impl.agents

### Modules

| [`uncertainty_auditor`](_autosummary/pacing.impl.agents.uncertainty_auditor.html.md#module-pacing.impl.agents.uncertainty_auditor)   | Uncertainty Auditor Agent for the PACING platform.   |
|----------------------------------------------------------------------------------------------------------------------|------------------------------------------------------|


# _autosummary/pacing.impl.agents.uncertainty_auditor.html.md

# pacing.impl.agents.uncertainty_auditor

Uncertainty Auditor Agent for the PACING platform.

This agent monitors transcription confidence scores and flags low-confidence
segments for human verification, implementing a human-in-the-loop safety mechanism.

### Classes

| [`UncertaintyAuditor`](_autosummary/pacing.impl.agents.uncertainty_auditor.html.md#pacing.impl.agents.uncertainty_auditor.UncertaintyAuditor)([confidence_threshold, ...])   | Sidecar agent that audits transcription confidence and flags uncertain segments.   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|

### *class* pacing.impl.agents.uncertainty_auditor.UncertaintyAuditor(confidence_threshold=0.7, max_queue_size=100, auto_flag_medical_terms=True)

Bases: [`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)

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
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`ReviewQueueItem`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ReviewQueueItem)]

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
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`ReviewQueueItem`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ReviewQueueItem)]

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
  * **transcription** ([`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)) – The transcription to audit
  * **context** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Optional context (session_id, patient_id, etc.)
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/pacing.impl.defaults.html.md

# pacing.impl.defaults

### Modules

| [`mock_audio`](_autosummary/pacing.impl.defaults.mock_audio.html.md#module-pacing.impl.defaults.mock_audio)             | Mock audio provider for testing and demonstration.   |
|----------------------------------------------------------------------------------------------------------------|------------------------------------------------------|
| [`mock_risk_model`](_autosummary/pacing.impl.defaults.mock_risk_model.html.md#module-pacing.impl.defaults.mock_risk_model)   | Mock risk models for testing and demonstration.      |
| [`mock_transcriber`](_autosummary/pacing.impl.defaults.mock_transcriber.html.md#module-pacing.impl.defaults.mock_transcriber) | Mock transcriber for testing and demonstration.      |


# _autosummary/pacing.impl.defaults.mock_audio.html.md

# pacing.impl.defaults.mock_audio

Mock audio provider for testing and demonstration.

This implementation generates synthetic audio or plays back pre-scripted scenarios
without requiring actual audio hardware.

### Classes

| [`MockAudioProvider`](_autosummary/pacing.impl.defaults.mock_audio.html.md#pacing.impl.defaults.mock_audio.MockAudioProvider)([sample_rate, ...])             | Mock audio provider that generates synthetic audio signals.   |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| [`ScriptedAudioProvider`](_autosummary/pacing.impl.defaults.mock_audio.html.md#pacing.impl.defaults.mock_audio.ScriptedAudioProvider)(script[, sample_rate, ...]) | Audio provider that plays back pre-scripted scenarios.        |

### *class* pacing.impl.defaults.mock_audio.MockAudioProvider(sample_rate=16000, chunk_duration_ms=100, total_duration_sec=60.0)

Bases: [`IAudioProvider`](_autosummary/pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)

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

### *class* pacing.impl.defaults.mock_audio.ScriptedAudioProvider(script, sample_rate=16000, chunk_duration_ms=100)

Bases: [`IAudioProvider`](_autosummary/pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)

Audio provider that plays back pre-scripted scenarios.

This is useful for creating reproducible demonstrations where specific
“conversations” need to occur at specific times.

#### get_audio_chunks()

Generate audio according to script.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[`ndarray`]

#### get_sample_rate()

Get the sample rate.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### *property* is_streaming *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Check if currently streaming.

#### start_stream()

Start playback.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### stop_stream()

Stop playback.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/pacing.impl.defaults.mock_risk_model.html.md

# pacing.impl.defaults.mock_risk_model

Mock risk models for testing and demonstration.

These implementations provide deterministic risk assessments based on simple
rules, without requiring complex probabilistic inference.

### Classes

| [`MockBayesianModel`](_autosummary/pacing.impl.defaults.mock_risk_model.html.md#pacing.impl.defaults.mock_risk_model.MockBayesianModel)([base_risk])   | Mock risk model using simple rule-based logic.   |
|-----------------------------------------------------------------------------------|--------------------------------------------------|
| [`MockSimulationModel`](_autosummary/pacing.impl.defaults.mock_risk_model.html.md#pacing.impl.defaults.mock_risk_model.MockSimulationModel)([base_risk]) | Mock model that supports What-If simulation.     |

### *class* pacing.impl.defaults.mock_risk_model.MockBayesianModel(base_risk=0.5)

Bases: [`IRiskModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.IRiskModel)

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
  * **patient_data** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration
* **Returns:**
  Risk assessment with contributing factors
* **Return type:**
  [`RiskReport`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.RiskReport)

#### get_model_metadata()

Get model metadata.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### get_model_version()

Get model version.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### *class* pacing.impl.defaults.mock_risk_model.MockSimulationModel(base_risk=0.5)

Bases: [`MockBayesianModel`](_autosummary/pacing.impl.defaults.mock_risk_model.html.md#pacing.impl.defaults.mock_risk_model.MockBayesianModel), [`ISimulationModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.ISimulationModel)

Mock model that supports What-If simulation.

Extends MockBayesianModel to enable scenario comparison.

#### calculate_risk_delta(baseline, modified, options=None)

Calculate risk change between baseline and modified scenarios.

* **Parameters:**
  * **baseline** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Current patient state
  * **modified** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Hypothetical patient state
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional configuration
* **Returns:**
  Risk comparison with delta and explanation
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]


# _autosummary/pacing.impl.defaults.mock_transcriber.html.md

# pacing.impl.defaults.mock_transcriber

Mock transcriber for testing and demonstration.

This implementation returns pre-scripted text with simulated latency and
confidence scores, without requiring actual speech-to-text services.

### Classes

| [`AdaptiveConfidenceTranscriber`](_autosummary/pacing.impl.defaults.mock_transcriber.html.md#pacing.impl.defaults.mock_transcriber.AdaptiveConfidenceTranscriber)([script, ...])   | Mock transcriber that adjusts confidence based on text characteristics.   |
|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [`MockTranscriber`](_autosummary/pacing.impl.defaults.mock_transcriber.html.md#pacing.impl.defaults.mock_transcriber.MockTranscriber)([script, latency_ms, ...])     | Mock transcriber that yields pre-scripted text.                           |

### *class* pacing.impl.defaults.mock_transcriber.AdaptiveConfidenceTranscriber(script=None, latency_ms=50.0, base_confidence=0.85, confidence_variance=0.1)

Bases: [`MockTranscriber`](_autosummary/pacing.impl.defaults.mock_transcriber.html.md#pacing.impl.defaults.mock_transcriber.MockTranscriber)

Mock transcriber that adjusts confidence based on text characteristics.

This variant simulates more realistic confidence scores by:

- Lowering confidence for longer utterances (harder to transcribe)
- Lowering confidence for utterances with medical/technical terms
- Lowering confidence for utterances with negations (tricky)

#### *async* transcribe_chunk(audio_chunk, sample_rate, is_final=False)

Transcribe with adaptive confidence.

* **Return type:**
  [`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)

### *class* pacing.impl.defaults.mock_transcriber.MockTranscriber(script=None, latency_ms=50.0, base_confidence=0.85, confidence_variance=0.1)

Bases: [`ITranscriber`](_autosummary/pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)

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
  [`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)


# _autosummary/pacing.models.html.md

# pacing.models

### Modules

| [`data_models`](_autosummary/pacing.models.data_models.html.md#module-pacing.models.data_models)   | Core data models for the PACING platform.   |
|-------------------------------------------------------------------------------------------------|---------------------------------------------|


# _autosummary/pacing.models.data_models.html.md

# pacing.models.data_models

Core data models for the PACING platform.

These Pydantic models define the structure of data flowing through the system,
ensuring type safety and validation at runtime.

### Classes

| [`ConfidenceLevel`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ConfidenceLevel)(\*values)                          | Transcription confidence levels.                                      |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------|
| [`Event`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.Event)(\*, event_id, event_type, description, date) | A life event in the patient's history.                                |
| [`EventType`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.EventType)(\*values)                                | Types of life events tracked in the patient graph.                    |
| [`ExtractedEntity`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ExtractedEntity)(\*, entity_type, value, ...)       | A structured entity extracted from transcription by the Scribe agent. |
| [`GraphEdge`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.GraphEdge)(\*, source_id, target_id, ...[, weight]) | An edge connecting nodes in the patient graph.                        |
| [`Intervention`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.Intervention)(\*, intervention_id, ...[, ...])      | A clinical intervention in the patient's treatment plan.              |
| [`InterventionType`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.InterventionType)(\*values)                         | Types of clinical interventions.                                      |
| [`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)(\*, patient_id[, events, ...])        | A structured representation of a patient's clinical history.          |
| [`ReviewQueueItem`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ReviewQueueItem)(\*, item_id, transcription[, ...]) | An item flagged for human review.                                     |
| [`RiskFactor`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.RiskFactor)(\*, factor_name, contribution[, ...])   | A contributing factor to relapse risk.                                |
| [`RiskReport`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.RiskReport)(\*, patient_id, risk_score[, ...])      | Output from a risk assessment model.                                  |
| [`SessionMetadata`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.SessionMetadata)(\*, session_id, patient_id, ...)   | Metadata for a clinical session.                                      |
| [`SubstanceType`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.SubstanceType)(\*values)                            | Types of substances tracked.                                          |
| [`SubstanceUse`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.SubstanceUse)(\*, use_id, substance_type, ...)      | A substance use event or status change.                               |
| [`SubstanceUseStatus`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.SubstanceUseStatus)(\*values)                       | Status of substance use.                                              |
| [`TranscriptionResult`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)(\*, text[, timestamp, ...])    | Result from a transcription operation.                                |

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
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`RiskFactor`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.RiskFactor)]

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

#### *property* confidence_level *: [ConfidenceLevel](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.ConfidenceLevel)*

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


# _autosummary/pacing.platform.html.md

# pacing.platform

Main PACING platform orchestrator.

This module provides the primary entry point for initializing and configuring
the PACING platform with dependency injection.

### Classes

| [`BasicSessionStream`](_autosummary/pacing.platform.html.md#pacing.platform.BasicSessionStream)([operating_mode])   | Basic implementation of the session stream orchestrator.   |
|-----------------------------------------------------------------------------------------|------------------------------------------------------------|
| [`OperatingMode`](_autosummary/pacing.platform.html.md#pacing.platform.OperatingMode)(\*values)                | Operating mode for the platform.                           |
| [`PacingPlatform`](_autosummary/pacing.platform.html.md#pacing.platform.PacingPlatform)([operating_mode, ...])  | Main PACING platform class.                                |

### *class* pacing.platform.BasicSessionStream(operating_mode=OperatingMode.PROD_MODE)

Bases: [`ISessionStream`](_autosummary/pacing.core.session_interfaces.html.md#pacing.core.session_interfaces.ISessionStream)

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

#### *property* registered_agents *: [List](https://docs.python.org/3/library/typing.html#typing.List)[[ISidecarAgent](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)]*

Get registered agents.

#### *async* start_session(session_metadata, audio_provider, transcriber)

Start a new clinical session.

* **Parameters:**
  * **session_metadata** ([`SessionMetadata`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.SessionMetadata)) – Session information
  * **audio_provider** ([`IAudioProvider`](_autosummary/pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)) – Source of audio data
  * **transcriber** ([`ITranscriber`](_autosummary/pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)) – Speech-to-text engine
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
  * **patient_graph** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Risk assessment
* **Return type:**
  [*RiskReport*](_autosummary/pacing.html.md#pacing.RiskReport)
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
  **patient_graph** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – Patient clinical history
* **Returns:**
  Context for running simulations
* **Return type:**
  [*SimulationContext*](_autosummary/pacing.html.md#pacing.SimulationContext)
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If risk model doesn’t support simulation

#### register_agent(agent)

Register a sidecar agent.

* **Parameters:**
  **agent** ([`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – Sidecar agent implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### set_risk_model(model)

Inject a custom risk model.

* **Parameters:**
  **model** ([`IRiskModel`](_autosummary/pacing.core.model_interfaces.html.md#pacing.core.model_interfaces.IRiskModel)) – Risk model implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### set_transcriber(transcriber)

Inject a custom transcriber.

* **Parameters:**
  **transcriber** ([`ITranscriber`](_autosummary/pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)) – Transcriber implementation
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* start_live_session(session_metadata, audio_provider)

Start a live clinical session.

* **Parameters:**
  * **session_metadata** ([`SessionMetadata`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.SessionMetadata)) – Session information
  * **audio_provider** ([`IAudioProvider`](_autosummary/pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)) – Audio source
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
  **agent** ([`ISidecarAgent`](_autosummary/pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – Sidecar agent to remove
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/pacing.privacy.html.md

# pacing.privacy


# _autosummary/pacing.simulation.html.md

# pacing.simulation

### Modules

| [`simulation_engine`](_autosummary/pacing.simulation.simulation_engine.html.md#module-pacing.simulation.simulation_engine)   | Simulation engine for What-If analysis in PACING.   |
|-----------------------------------------------------------------------------------------------------------------|-----------------------------------------------------|


# _autosummary/pacing.simulation.simulation_engine.html.md

# pacing.simulation.simulation_engine

Simulation engine for What-If analysis in PACING.

This module enables clinicians to explore hypothetical scenarios and understand
how changes in a patient’s circumstances might affect relapse risk.

### Functions

| [`create_employment_mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.create_employment_mutation)([employed])         | Create a mutation representing employment status change.            |
|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| [`create_mat_intervention_mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.create_mat_intervention_mutation)([medication]) | Create a mutation for starting medication-assisted treatment (MAT). |
| [`create_stable_housing_mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.create_stable_housing_mutation)()               | Create a mutation representing stable housing.                      |

### Classes

| [`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)(mutation_type, parameters[, ...])   | A modification to apply to a patient graph for simulation.   |
|-----------------------------------------------------------------------------------------------|--------------------------------------------------------------|
| [`MutationType`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.MutationType)(\*values)                       | Types of mutations that can be applied to a patient graph.   |
| [`SimulationContext`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.SimulationContext)(baseline_graph, model)     | Context for running What-If simulations on patient data.     |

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
  **graph** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The graph to modify
* **Returns:**
  A new graph with the mutation applied
* **Return type:**
  [`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)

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
  * **scenarios** ([`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)]]) – Dict mapping scenario names to mutation lists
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
  **new_baseline** ([`PatientGraph`](_autosummary/pacing.models.data_models.html.md#pacing.models.data_models.PatientGraph)) – The new baseline patient state
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### simulate_multiple_mutations(mutations, options=None)

Simulate the combined impact of multiple mutations.

This allows exploring complex scenarios like:
“What if housing stabilizes AND patient starts MAT AND gets employed?”

* **Parameters:**
  * **mutations** ([`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)]) – List of mutations to apply together
  * **options** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Optional model configuration
* **Returns:**
  Simulation results with risk comparison
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

#### simulate_mutation(mutation, options=None)

Simulate the impact of a single mutation.

* **Parameters:**
  * **mutation** ([`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)) – The hypothetical change to apply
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
  [`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)

### pacing.simulation.simulation_engine.create_mat_intervention_mutation(medication='buprenorphine')

Create a mutation for starting medication-assisted treatment (MAT).

* **Return type:**
  [`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)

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
  [`Mutation`](_autosummary/pacing.simulation.simulation_engine.html.md#pacing.simulation.simulation_engine.Mutation)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 16:09 UTC** from commit feae901 on branch main, for **pacing 0.0.10** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | feae9017e05572273a3535855cf5c368a55c3f08 |
| Branch              | main                                     |
| Tags at this commit | 0.0.10                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/pacing     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/pacing                                                             |
| Run          | 51377298002                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 5f81f6df8b216f30772db90d30c26d2161429caa (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.28  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #6f3f8c                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.10, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/pacing && cd pacing
git checkout feae9017e05572273a3535855cf5c368a55c3f08
pip install "epythet==0.2.28"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


