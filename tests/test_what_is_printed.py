"""What a session prints: ids and counts in every mode, what was said in DEV_MODE only."""

import asyncio
from datetime import datetime

import pytest

from pacing import (
    MockAudioProvider,
    MockTranscriber,
    OperatingMode,
    PacingPlatform,
    SessionMetadata,
    TranscriptionResult,
    UncertaintyAuditor,
)
from pacing.models.data_models import ExtractedEntity, ReviewQueueItem

SAID = "the heron takes suboxone"


class SureTranscriber(MockTranscriber):
    """Always as sure as told: the mock is unsure at random now and then."""

    async def transcribe_chunk(self, *args, **kwargs):
        said = await super().transcribe_chunk(*args, **kwargs)
        return said.model_copy(update={"confidence_score": self.base_confidence})


def run_session(operating_mode, *, confidence):
    platform = PacingPlatform(operating_mode=operating_mode)
    platform.set_transcriber(
        SureTranscriber(
            script=[SAID], latency_ms=0, base_confidence=confidence, confidence_variance=0
        )
    )
    auditor = UncertaintyAuditor()
    platform.register_agent(auditor)
    session = SessionMetadata(
        session_id="session_1",
        patient_id="patient_1",
        clinician_id="clinician_1",
        start_time=datetime(2024, 1, 1),
    )
    audio = MockAudioProvider(chunk_duration_ms=5, total_duration_sec=0.05)

    async def live():
        await platform.start_live_session(session, audio)
        await platform.stop_live_session()

    asyncio.run(live())
    return auditor


# 0.4: flagged for its confidence. 0.95: flagged for a medical term, which the reason quotes.
@pytest.mark.parametrize("confidence", [0.4, 0.95])
def test_prod_mode_prints_the_item_and_not_what_was_said(capsys, confidence):
    auditor = run_session(OperatingMode.PROD_MODE, confidence=confidence)
    out, err = capsys.readouterr()
    item = auditor.get_review_queue()[0]
    assert item.transcription.text == SAID  # still there for the review
    assert item.item_id in out
    for word in SAID.split()[1:]:
        assert word not in out + err


def test_dev_mode_prints_what_was_said_and_why(capsys):
    run_session(OperatingMode.DEV_MODE, confidence=0.95)
    out = capsys.readouterr().out
    assert SAID in out and "Contains medical terms" in out


@pytest.mark.parametrize("context", [None, {}, {"session_id": "s"}])
def test_without_a_known_mode_nothing_said_is_printed(capsys, context):
    auditor = UncertaintyAuditor()
    said = TranscriptionResult(
        text=SAID, confidence_score=0.4, timestamp=datetime(2024, 1, 1)
    )
    asyncio.run(auditor.on_transcription_update(said, context))
    assert auditor.total_flagged == 1
    assert "heron" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "make",
    [
        lambda: TranscriptionResult(text=SAID),
        lambda: ReviewQueueItem(item_id="1", reason="r", transcription={"text": SAID}),
        lambda: ExtractedEntity(entity_type="medication", value="v", source_text=SAID),
    ],
)
def test_the_message_of_a_refused_result_does_not_quote_the_text(make):
    with pytest.raises(ValueError) as refused:
        make()
    assert "confidence" in str(refused.value)
    assert "heron" not in str(refused.value)
