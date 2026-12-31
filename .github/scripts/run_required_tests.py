"""Run a pytest suite and require that the named tests PASSED.

A gate that only checks the exit code goes green when its tests are skipped,
renamed, deselected or never collected (the first real-model CI run skipped
silently because the model was missing). So the suites below name the tests
that must appear as ``PASSED``.

Usage::

    python .github/scripts/run_required_tests.py <suite>

The public workflows run only CPU suites. Keep the explicit GPU and full
real-model requirements here for separate verification on approved hardware.
"""

from __future__ import annotations

import os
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
_CPU_PATHS = {
    "nonascii-cpu": [
        "test_real_model_boundary[engine.whispers2t.load_model]",
        "test_real_model_boundary[engine.whispers2t.utterance_wav]",
    ],
    "nonascii-reazonspeech": ["test_real_model_boundary[engine.reazonspeech.sherpa_from_transducer]"],
    "nonascii-parakeet": [
        "test_heavy_boundary[engine.parakeet.nemo_restore_from]",
        "test_heavy_boundary[engine.nemo.untar_temp]",
        "test_heavy_boundary[engine.nemo.restore_path_only]",
        "test_heavy_boundary[engine.parakeet.utterance_wav]",
    ],
    "nonascii-canary": [
        "test_heavy_boundary[engine.canary.nemo_restore_from]",
        "test_heavy_boundary[engine.canary.utterance_wav]",
    ],
    "nonascii-voxtral": [
        "test_real_model_boundary[lib.transformers.autoconfig]",
        "test_real_model_boundary[engine.voxtral.autoprocessor]",
    ],
    "nonascii-voxtral-load": ["test_real_model_boundary[engine.voxtral.from_pretrained]"],
    "nonascii-qwen3asr": ["test_real_model_boundary[engine.qwen3asr.from_pretrained]"],
}
_NEMO_TEMP = {
    engine: f"test_restore_succeeds_with_non_ascii_temp[{engine}]"
    for engine in ("parakeet", "canary")
}
_NEMO_FILE = "tests/integration/engines/test_nemo_nonascii_temp.py"
_TIMEOUT = "test_timeout_is_contained"
_CPU_FFT = "test_cpu_path_is_unaffected"


#: suite -> (gate label, pytest arguments, tests that must PASS)
SUITES: dict[str, tuple[str, list[str], list[str]]] = {
    "smoke-cpu": (
        "WhisperS2T CPU smoke",
        ["tests/integration/engines", "-m", "engine_smoke and not gpu and not slow", "-k", "whispers2t"],
        ["test_engine_smoke_with_real_audio[whispers2t_cpu_en]"],
    ),
    "reazonspeech-cpu": (
        "ReazonSpeech CPU smoke and confidence",
        ["tests/integration/engines", "-m", "engine_smoke and slow and not gpu", "-k", "reazonspeech_cpu_ja"],
        [
            "test_engine_smoke_with_real_audio[reazonspeech_cpu_ja]",
            "test_avg_logprob_populated[reazonspeech_cpu_ja]",
        ],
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
    **{
        suite: (
            "Windows CPU non-ASCII paths",
            [f"tests/nonascii/test_probes.py::{case}" for case in cases] + ["-m", "nonascii_paths and slow"],
            cases,
        )
        for suite, cases in _CPU_PATHS.items()
    },
    "nonascii-timeout": (
        "Non-ASCII harness timeout",
        [f"tests/nonascii/test_harness_selftest.py::{_TIMEOUT}", "-m", "nonascii_paths and slow"],
        [_TIMEOUT],
    ),
    "nonascii": (
        "Non-ASCII real-model regression",
        ["tests/nonascii", "-m", "nonascii_paths and slow"],
        [
            *(case for cases in _CPU_PATHS.values() for case in cases),
            _TIMEOUT,
            "test_real_model_boundary[engine.voxtral.utterance_wav]",
            "test_gpu_boundary[framework.pytorch.cuda_jiterator_kernel_cache]",
        ],
    ),
    "windows-runtime-cpu": (
        "Windows CPU kernel cache control",
        ["tests/integration/runtime/test_pytorch_kernel_cache.py", "-m", "slow and not gpu"],
        [_CPU_FFT],
    ),
    "windows-runtime": (
        "Windows CUDA runtime and CPU control",
        ["tests/integration/runtime", "-m", "slow"],
        [
            "test_outside_acp_cache_path_breaks_cuda",
            "test_cjk_kana_cache_path_does_not_reproduce",
            _CPU_FFT,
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
        [_NEMO_FILE, "-m", "slow"],
        list(_NEMO_TEMP.values()),
    ),
    **{
        f"nemo-temp-{engine}": ("NeMo non-ASCII TEMP", [f"{_NEMO_FILE}::{case}", "-m", "slow"], [case])
        for engine, case in _NEMO_TEMP.items()
    },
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
    # A green pytest exit is provisional: required tests may still be missing.
    # Do not let tests/conftest.py publish the provisional verdict to Actions.
    child_env = os.environ.copy()
    summary = child_env.pop("GITHUB_STEP_SUMMARY", None)
    child_env.pop("GITHUB_OUTPUT", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "-rs", "--color=no", *args],
        env=child_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = result.stdout + result.stderr
    print(output, flush=True)
    missing = missing_passes(output, required)
    exit_code = result.returncode or int(bool(missing))
    if summary:
        with open(summary, "a", encoding="utf-8") as report:
            report.write(f"## {label} (`{argv[1]}`)\n\n")
            report.write(f"**Status**: {'Failure' if exit_code else 'Success'}\n\n")
            report.write(f"Required passes: {len(required) - len(missing)}/{len(required)}. ")
            report.write(f"pytest exit: {result.returncode}; gate exit: {exit_code}.\n\n")
            if missing:
                report.write("Missing required passes:\n\n")
                report.writelines(f"- `{test}`\n" for test in missing)
                report.write("\n")
    if missing:
        print(f"error: {label} — PASSED が無い test: {', '.join(missing)}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
