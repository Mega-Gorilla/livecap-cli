"""Run a pytest suite and require that the named tests PASSED.

A gate that only checks the exit code goes green when its tests are skipped,
renamed, deselected or never collected (the first real-model CI run skipped
silently because the model was missing). So the suites below name the tests
that must appear as ``PASSED``.

Usage::

    python .github/scripts/run_required_tests.py <suite>

The public workflows run the CPU suites only. Keep the explicit GPU and
real-model requirements here for separate verification on approved hardware.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Sequence

# Linux smoke excludes Voxtral (higher VRAM requirement); Windows includes it.
_COMMON_GPU = [
    f"test_engine_smoke_with_real_audio[{case}]"
    for case in (
        "reazonspeech_gpu_ja",
        "parakeet_ja_gpu_ja",
        "parakeet_gpu_en",
        "canary_gpu_en",
        "whispers2t_base_gpu_en",
        "whispers2t_tiny_gpu_en",
        "whispers2t_small_gpu_en",
        "whispers2t_medium_gpu_en",
        "whispers2t_large_v3_gpu_en",
    )
] + [
    "test_avg_logprob_populated[reazonspeech_gpu_ja]",
    "test_token_confidence_populated[parakeet_gpu_en]",
    "test_token_confidence_populated[parakeet_ja_gpu_ja]",
    "test_token_confidence_populated[canary_gpu_en]",
]
_GPU_ARGS = ["tests/integration/engines", "-m", "engine_smoke and gpu"]


#: suite -> (gate label, pytest arguments, tests that must PASS)
SUITES: dict[str, tuple[str, list[str], list[str]]] = {
    "smoke-cpu": (
        "WhisperS2T CPU smoke",
        ["tests/integration/engines", "-m", "engine_smoke and not gpu and not slow"],
        ["test_engine_smoke_with_real_audio[whispers2t_cpu_en]"],
    ),
    "realtime-cpu": (
        "Windows CPU realtime E2E",
        ["tests/integration/realtime", "-m", "realtime_e2e and not gpu and not slow"],
        [
            "test_silero_vad_import",
            "test_silero_vad_creation",
            "test_silero_vad_process_frame",
            "test_silero_vad_detects_speech",
            "test_vad_processor_creation",
            "test_vad_processor_with_file_source",
            "test_vad_processor_custom_config",
            "test_stream_transcriber_e2e_flow_en",
            "test_stream_transcriber_e2e_flow_ja",
            "test_stream_transcriber_callback_api",
            "test_async_transcription_flow",
        ],
    ),
    "smoke-linux-gpu": (
        "Linux GPU smoke",
        [*_GPU_ARGS, "-k", "not voxtral"],
        _COMMON_GPU,
    ),
    "smoke-windows-gpu": (
        "Windows GPU smoke",
        _GPU_ARGS,
        [
            *_COMMON_GPU,
            "test_engine_smoke_with_real_audio[voxtral_gpu_en]",
            "test_engine_smoke_with_real_audio[voxtral_gpu_default_language]",
        ],
    ),
    "nonascii": (
        "Non-ASCII real-model regression",
        ["tests/nonascii", "-m", "nonascii_paths and slow"],
        [
            "test_real_model_boundary[engine.reazonspeech.sherpa_from_transducer]",
            "test_heavy_boundary[engine.nemo.untar_temp]",
            "test_heavy_boundary[engine.nemo.restore_path_only]",
            "test_heavy_boundary[engine.parakeet.utterance_wav]",
            "test_heavy_boundary[engine.canary.utterance_wav]",
            "test_real_model_boundary[engine.whispers2t.utterance_wav]",
            "test_real_model_boundary[engine.voxtral.utterance_wav]",
            "test_real_model_boundary[engine.voxtral.autoprocessor]",
            "test_real_model_boundary[engine.whispers2t.load_model]",
            "test_real_model_boundary[engine.qwen3asr.from_pretrained]",
            "test_gpu_boundary[framework.pytorch.cuda_jiterator_kernel_cache]",
        ],
    ),
    "windows-runtime": (
        "Windows CUDA runtime",
        ["tests/integration/runtime", "-m", "slow and gpu"],
        [
            "test_outside_acp_cache_path_breaks_cuda",
            "test_cjk_kana_cache_path_does_not_reproduce",
            "test_cpu_path_is_unaffected",
            "test_cache_is_not_populated_on_windows",
            "test_transcribe_succeeds_with_non_ascii_temp",
            "test_empty_cache_leaves_the_cublas_workspace_and_the_helper_releases_it",
            "test_idle_model_and_tensor_survive_the_release",
        ],
    ),
    "voxtral-language": (
        "Voxtral language contract",
        ["tests/integration/engines/test_voxtral_language_contract.py", "-m", "slow"],
        [
            "test_auto_prompt_has_no_language_token",
            "test_concrete_language_prompt_has_language_token[en]",
            "test_concrete_language_prompt_has_language_token[fr]",
            "test_auto_and_concrete_prompts_differ",
            "test_bare_none_is_auto_upstream",
        ],
    ),
    "nemo-temp": (
        "NeMo non-ASCII TEMP",
        ["tests/integration/engines/test_nemo_nonascii_temp.py", "-m", "slow"],
        [
            "test_restore_succeeds_with_non_ascii_temp[parakeet]",
            "test_restore_succeeds_with_non_ascii_temp[canary]",
        ],
    ),
    # #409: the ReazonSpeech recognizer cache identity. engine_smoke + slow, so the
    # smoke steps do not collect it; only a runner with the real models can run it.
    # The default addopts is `-m 'not network and not slow'`, hence `-m slow`.
    "reazonspeech-cache-identity": (
        "#409 の cache identity check",
        ["tests/integration/engines/test_reazonspeech_cache_hit.py", "-m", "slow"],
        [
            "test_second_load_returns_the_cached_recognizer[int8]",
            "test_second_load_returns_the_cached_recognizer[float32]",
            "test_changing_num_threads_rebuilds[int8]",
            "test_changing_num_threads_rebuilds[float32]",
        ],
    ),
}


def missing_passes(output: str, required: Sequence[str]) -> list[str]:
    """The required tests whose ``<id> PASSED`` line is not in the pytest output."""
    passed = set()
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1] == "PASSED":
            passed.add(fields[0].rsplit("::", 1)[-1])
    return [test for test in required if test not in passed]


def main(argv: Sequence[str]) -> int:
    if len(argv) != 2 or argv[1] not in SUITES:
        print(f"usage: run_required_tests.py <suite>  (suites: {', '.join(SUITES)})", file=sys.stderr)
        return 2
    label, args, required = SUITES[argv[1]]
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "-rs", "--color=no", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = result.stdout + result.stderr
    print(output, flush=True)
    if result.returncode != 0:
        return result.returncode
    missing = missing_passes(output, required)
    if missing:
        print(
            f"error: {label} が PASSED していない - skip / 改名 / 未収集のいずれか。ゲートが失効している。"
            f"PASSED が無い test: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
