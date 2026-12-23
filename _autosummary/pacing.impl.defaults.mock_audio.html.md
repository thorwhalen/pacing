# pacing.impl.defaults.mock_audio

Mock audio provider for testing and demonstration.

This implementation generates synthetic audio or plays back pre-scripted scenarios
without requiring actual audio hardware.

### Classes

| [`MockAudioProvider`](#pacing.impl.defaults.mock_audio.MockAudioProvider)([sample_rate, ...])             | Mock audio provider that generates synthetic audio signals.   |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| [`ScriptedAudioProvider`](#pacing.impl.defaults.mock_audio.ScriptedAudioProvider)(script[, sample_rate, ...]) | Audio provider that plays back pre-scripted scenarios.        |

### *class* pacing.impl.defaults.mock_audio.MockAudioProvider(sample_rate=16000, chunk_duration_ms=100, total_duration_sec=60.0)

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

### *class* pacing.impl.defaults.mock_audio.ScriptedAudioProvider(script, sample_rate=16000, chunk_duration_ms=100)

Bases: [`IAudioProvider`](pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)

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
