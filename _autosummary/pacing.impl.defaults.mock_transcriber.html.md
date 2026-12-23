# pacing.impl.defaults.mock_transcriber

Mock transcriber for testing and demonstration.

This implementation returns pre-scripted text with simulated latency and
confidence scores, without requiring actual speech-to-text services.

### Classes

| [`AdaptiveConfidenceTranscriber`](#pacing.impl.defaults.mock_transcriber.AdaptiveConfidenceTranscriber)([script, ...])   | Mock transcriber that adjusts confidence based on text characteristics.   |
|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [`MockTranscriber`](#pacing.impl.defaults.mock_transcriber.MockTranscriber)([script, latency_ms, ...])     | Mock transcriber that yields pre-scripted text.                           |

### *class* pacing.impl.defaults.mock_transcriber.AdaptiveConfidenceTranscriber(script=None, latency_ms=50.0, base_confidence=0.85, confidence_variance=0.1)

Bases: [`MockTranscriber`](#pacing.impl.defaults.mock_transcriber.MockTranscriber)

Mock transcriber that adjusts confidence based on text characteristics.

This variant simulates more realistic confidence scores by:

- Lowering confidence for longer utterances (harder to transcribe)
- Lowering confidence for utterances with medical/technical terms
- Lowering confidence for utterances with negations (tricky)

#### *async* transcribe_chunk(audio_chunk, sample_rate, is_final=False)

Transcribe with adaptive confidence.

* **Return type:**
  [`TranscriptionResult`](pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)

### *class* pacing.impl.defaults.mock_transcriber.MockTranscriber(script=None, latency_ms=50.0, base_confidence=0.85, confidence_variance=0.1)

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
