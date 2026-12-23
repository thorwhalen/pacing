# pacing.core.audio_interfaces

Audio provider interfaces for the PACING platform.

These interfaces define how audio is captured and streamed into the system.
Implementations can range from microphone input to file playback to network streams.

### Classes

| [`IAudioProvider`](#pacing.core.audio_interfaces.IAudioProvider)()   | Abstract interface for audio input sources.   |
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
