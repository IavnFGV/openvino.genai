# Whisper token log-probabilities

Branch `whisper-token-logprobs`, based on the tag `2026.4.1.0`. Unofficial build of
[openvinotoolkit/openvino.genai](https://github.com/openvinotoolkit/openvino.genai) (Apache-2.0).

**Why.** To show a user which words the model was unsure about without running recognition a second
time. The sampler already computes the log-probability of every generated token when `logprobs > 0`,
but the Whisper pipelines ignore it, and the static NPU pipeline reports a constant score of 1.

**What.** With `logprobs=1` and `return_timestamps=True` every `WhisperDecodedResultChunk` gets
`token_ids` and `token_logprobs`, one value per token of the chunk text. Works in the stateful
(CPU/GPU) and static (NPU) pipelines. Without `logprobs` both lists are empty and nothing changes.
Beam search gives no values.

**Limits.** The values are computed after Whisper's token suppression and timestamp rules. A high
probability does not prove that a word is correct. The stateful NPU path (without `STATIC_PIPELINE`)
is not tested here.

**Checks.** `tests/python_tests/test_whisper_token_logprobs.py`: the transcription and timestamps are
identical with and without the option, also for audio longer than one window and at the context limit.
CI runs the static pipeline through NPUW on CPU; a real NPU has to be checked separately.
