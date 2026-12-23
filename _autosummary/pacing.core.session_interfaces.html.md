# pacing.core.session_interfaces

Session stream interfaces for the PACING platform.

The session stream is the central orchestrator that connects audio providers,
transcribers, and sidecar agents.

### Classes

| [`ISessionStream`](#pacing.core.session_interfaces.ISessionStream)()   | Abstract interface for the live session stream orchestrator.   |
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
  [*AsyncIterator*](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[*TranscriptionResult*](pacing.models.data_models.html.md#pacing.models.data_models.TranscriptionResult)]

#### *abstract property* is_active *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Check if a session is currently active.

* **Returns:**
  True if session is running
* **Return type:**
  [*bool*](https://docs.python.org/3/builtins/functions.html#bool)

#### *abstractmethod* register_agent(agent)

Register a sidecar agent to receive transcription updates.

* **Parameters:**
  **agent** ([`ISidecarAgent`](pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – The agent to register
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Notes

- Agents can be registered before or during a session
- Multiple agents of the same type can be registered

#### *property* registered_agents *: [List](https://docs.python.org/3/library/typing.html#typing.List)[[ISidecarAgent](pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)]*

Get list of currently registered agents.

* **Returns:**
  All registered agents
* **Return type:**
  *List*[[*ISidecarAgent*](pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)]

#### *abstractmethod async* start_session(session_metadata, audio_provider, transcriber)

Start a new clinical session.

* **Parameters:**
  * **session_metadata** ([`SessionMetadata`](pacing.models.data_models.html.md#pacing.models.data_models.SessionMetadata)) – Session information
  * **audio_provider** ([`IAudioProvider`](pacing.core.audio_interfaces.html.md#pacing.core.audio_interfaces.IAudioProvider)) – Source of audio data
  * **transcriber** ([`ITranscriber`](pacing.core.transcription_interfaces.html.md#pacing.core.transcription_interfaces.ITranscriber)) – Speech-to-text engine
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
  **agent** ([`ISidecarAgent`](pacing.core.agent_interfaces.html.md#pacing.core.agent_interfaces.ISidecarAgent)) – The agent to unregister
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)
