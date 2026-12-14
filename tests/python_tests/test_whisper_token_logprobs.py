# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Token log-probabilities of Whisper chunks (WhisperGenerationConfig.logprobs).

Requesting them must not change the transcription. Runs on the stateful CPU pipeline and on the
static NPU pipeline, the latter through NPUW on CPU, so no NPU is required. Needs only numpy,
huggingface_hub and the installed openvino_genai wheel.
"""

import math
import urllib.request
import wave

import numpy as np
import openvino_genai as ov_genai
import pytest
from huggingface_hub import snapshot_download

AUDIO = "https://storage.openvinotoolkit.org/models_contrib/speech/2021.2/librispeech_s5/how_are_you_doing_today.wav"
STATIC = {"NPU_USE_NPUW": "YES", "NPUW_DEVICES": "CPU", "NPUW_ONLINE_PIPELINE": "NONE", "STATIC_PIPELINE": True}


@pytest.fixture(scope="module")
def speech(tmp_path_factory):
    path = tmp_path_factory.mktemp("audio") / "speech.wav"
    urllib.request.urlretrieve(AUDIO, path)
    with wave.open(str(path)) as stream:
        assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (16000, 1, 2)
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768


@pytest.fixture(scope="module", params=["static", "stateful"])
def pipeline(request):
    model = snapshot_download("OpenVINO/whisper-tiny-fp16-ov")
    if request.param == "static":
        return ov_genai.WhisperPipeline(model, "NPU", **STATIC)
    return ov_genai.WhisperPipeline(model, "CPU")


def chunks(result):
    return [(chunk.start_ts, chunk.end_ts, chunk.text) for chunk in result.chunks or []]


def outcome(pipeline, audio, **kwargs):
    """Text and timestamps, or the error: both must be the same with and without log-probabilities."""
    try:
        result = pipeline.generate(audio.tolist(), return_timestamps=True, **kwargs)
    except RuntimeError as error:
        return "error", str(error).splitlines()[0]
    return result.texts, chunks(result)


def long_audio(speech):
    pause = np.zeros(16000 * 3, dtype=np.float32)
    return np.concatenate([speech, pause] * (math.ceil(70 * 16000 / (len(speech) + len(pause)))))


def test_absent_by_default(pipeline, speech):
    result = pipeline.generate(speech.tolist(), return_timestamps=True)
    assert result.chunks
    assert all(chunk.token_ids == [] and chunk.token_logprobs == [] for chunk in result.chunks)


@pytest.mark.parametrize("make_audio", [lambda speech: speech, long_audio], ids=["short", "longer-than-window"])
def test_values_belong_to_the_text(pipeline, speech, make_audio):
    audio = make_audio(speech)
    plain = pipeline.generate(audio.tolist(), return_timestamps=True)
    scored = pipeline.generate(audio.tolist(), return_timestamps=True, logprobs=1)
    assert scored.texts == plain.texts
    assert chunks(scored) == chunks(plain)
    assert scored.chunks
    tokenizer = pipeline.get_tokenizer()
    for chunk in scored.chunks:
        assert len(chunk.token_ids) == len(chunk.token_logprobs) > 0
        assert tokenizer.decode(chunk.token_ids) == chunk.text
        assert all(math.isfinite(value) and value <= 1e-4 for value in chunk.token_logprobs)
    # Not a constant placeholder.
    assert len({round(value, 4) for chunk in scored.chunks for value in chunk.token_logprobs}) > 1


def test_noise_is_less_certain(pipeline, speech):
    noise = np.random.default_rng(0).normal(0, speech.std() * 1.5, len(speech)).astype(np.float32)

    def average(audio):
        result = pipeline.generate(audio.tolist(), return_timestamps=True, logprobs=1)
        values = [value for chunk in result.chunks or [] for value in chunk.token_logprobs]
        return sum(values) / len(values) if values else -math.inf

    assert average(speech + noise) < average(speech)


@pytest.mark.parametrize(
    "limits",
    [{"max_new_tokens": 5}, {"max_new_tokens": 440, "ignore_eos": True}, {"max_new_tokens": 600, "ignore_eos": True}],
    ids=["truncated", "near-context-limit", "past-context-limit"],
)
def test_limits_behave_the_same(pipeline, speech, limits):
    assert outcome(pipeline, speech, logprobs=1, **limits) == outcome(pipeline, speech, **limits)


def test_beam_search_has_no_values(speech):
    pipe = ov_genai.WhisperPipeline(snapshot_download("OpenVINO/whisper-tiny-fp16-ov"), "CPU")
    result = pipe.generate(speech.tolist(), return_timestamps=True, num_beams=2, logprobs=1)
    assert result.chunks and all(chunk.token_logprobs == [] for chunk in result.chunks)
