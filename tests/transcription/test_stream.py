"""Unit tests for StreamTranscriber."""

import asyncio
import threading

import numpy as np
import pytest

from livecap_cli.engines.base_engine import EngineConfidence, TranscriptionResult as EngineTranscriptionResult
from livecap_cli.transcription import (
    EngineError,
    StreamTranscriber,
    TranscriptionError,
)
from livecap_cli.transcription.confidence_filter import FilterConfig
from livecap_cli.vad import VADSegment, VADState


class MockEngine:
    """テスト用モックエンジン"""

    def __init__(
        self,
        return_text: str = "テスト",
        return_confidence: float = 0.9,
        sample_rate: int = 16000,
        should_fail: bool = False,
    ):
        self._return_text = return_text
        self._return_confidence = return_confidence
        self._sample_rate = sample_rate
        self._should_fail = should_fail
        self.call_count = 0

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> EngineTranscriptionResult:
        self.call_count += 1
        if self._should_fail:
            raise RuntimeError("Mock engine failure")
        return EngineTranscriptionResult(
            text=self._return_text,
            confidence=self._return_confidence,
        )

    def get_required_sample_rate(self) -> int:
        return self._sample_rate


class _BlockingInterimEngine(MockEngine):
    """最初の呼び出し (中間結果の ASR) で ``release`` まで止まる。止まったら ``interim_started`` を立てる。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.interim_started = threading.Event()
        self.release = threading.Event()

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> EngineTranscriptionResult:
        if self.call_count == 0:
            self.interim_started.set()
            assert self.release.wait(5), "テストが release しない"
        return super().transcribe(audio, sample_rate)


class MockVADProcessor:
    """テスト用モックVADプロセッサ"""

    def __init__(self, segments: list[VADSegment] | None = None):
        self._segments = segments or []
        self._segment_index = 0
        self._state = VADState.SILENCE
        self._finalize_segment: VADSegment | None = None
        self._current_time: float = 0.0

    def process_chunk(
        self, audio: np.ndarray, sample_rate: int
    ) -> list[VADSegment]:
        if self._segment_index < len(self._segments):
            segment = self._segments[self._segment_index]
            self._segment_index += 1
            return [segment]
        return []

    def finalize(self) -> VADSegment | None:
        return self._finalize_segment

    def reset(self) -> None:
        self._segment_index = 0
        self._state = VADState.SILENCE

    @property
    def state(self) -> VADState:
        return self._state

    @property
    def current_time(self) -> float:
        return self._current_time


class MockAudioSource:
    """テスト用モック音声ソース"""

    def __init__(self, chunks: list[np.ndarray] | None = None, sample_rate: int = 16000):
        self._chunks = chunks or []
        self.sample_rate = sample_rate

    def __iter__(self):
        for chunk in self._chunks:
            yield chunk

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


class TestStreamTranscriberBasics:
    """StreamTranscriber 基本機能テスト"""

    def test_create_with_engine(self):
        """エンジンで作成"""
        engine = MockEngine()
        vad = MockVADProcessor()  # モック VAD を注入（silero-vad 不要）
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)
        assert transcriber.sample_rate == 16000
        assert transcriber.source_id == "default"

    def test_create_with_custom_source_id(self):
        """カスタムソースIDで作成"""
        engine = MockEngine()
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(engine=engine, source_id="mic1", vad_processor=vad)
        assert transcriber.source_id == "mic1"

    def test_create_with_vad_processor(self):
        """VADプロセッサ注入で作成"""
        engine = MockEngine()
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)
        assert transcriber._vad is vad


class TestStreamTranscriberExceptions:
    """例外型テスト"""

    def test_transcription_error_hierarchy(self):
        """例外の継承関係"""
        assert issubclass(EngineError, TranscriptionError)
        assert issubclass(TranscriptionError, Exception)

    def test_engine_error_raised_on_failure(self):
        """エンジン失敗時のEngineError"""
        engine = MockEngine(should_fail=True)
        segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.1,
            is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        # feed_audioではエラーがキャッチされる
        transcriber.feed_audio(np.zeros(512, dtype=np.float32))
        # 結果キューは空
        assert transcriber.get_result(timeout=0) is None


class TestStreamTranscriberFeedAudio:
    """feed_audio テスト"""

    def test_feed_audio_with_final_segment(self):
        """確定セグメントの処理"""
        engine = MockEngine(return_text="こんにちは")
        segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.1,
            is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        result = transcriber.get_result(timeout=0.1)
        assert result is not None
        assert result.text == "こんにちは"
        assert result.is_final is True
        assert result.start_time == 0.0
        assert result.end_time == 0.1

    def test_feed_audio_with_interim_segment(self):
        """中間セグメントの処理: on_interim に渡り、確定結果の queue には積まない (#360)"""
        engine = MockEngine(return_text="途中")
        segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.5,
            is_final=False,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)
        interims = []
        transcriber.set_callbacks(on_interim=interims.append)

        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        assert engine.call_count == 1
        assert len(interims) == 1
        assert interims[0].text == "途中"
        assert interims[0].accumulated_time == 0.5
        assert transcriber.get_result(timeout=0) is None

    def test_feed_audio_skips_interim_asr_without_on_interim(self):
        """on_interim が無ければ中間結果の ASR を動かさない (#360)。

        以前の sync 経路は受け取る相手がいなくても毎回 engine を呼び、結果を queue に
        積んでいた (transcribe_sync はそれを読み捨てていた)。
        """
        engine = MockEngine(return_text="途中")
        segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.5,
            is_final=False,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        assert engine.call_count == 0
        assert transcriber.get_result(timeout=0) is None

    def test_transcribe_sync_runs_asr_only_for_final_segments(self):
        """transcribe_sync は中間結果を使わないので、確定区間だけ engine を呼ぶ (#360)。"""
        engine = MockEngine(return_text="こんにちは")
        interim = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.5,
            is_final=False,
        )
        final = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=1.0,
            is_final=True,
        )
        vad = MockVADProcessor(segments=[interim, interim, final])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)
        source = MockAudioSource(chunks=[np.zeros(512, dtype=np.float32)] * 3)

        results = list(transcriber.transcribe_sync(source))

        assert [r.text for r in results] == ["こんにちは"]
        assert engine.call_count == 1

    @pytest.mark.parametrize("mode", ["sync", "async"])
    def test_on_interim_removed_during_asr_drops_the_interim_and_keeps_streaming(self, mode):
        """中間結果の ASR の間に別スレッドから ``on_interim`` を外しても止まらない (#360、PR #526 F1)。

        ASR の前に購読を見てから、結果を渡す直前に見直す。外されていれば計算した中間結果は
        捨てる (``None`` を呼んで ``TypeError`` で反復が止まらない)。次の確定結果は届く。
        """
        engine = _BlockingInterimEngine(return_text="こんにちは")
        interim = VADSegment(audio=np.full(1600, 0.1, dtype=np.float32), start_time=0.0, end_time=0.5, is_final=False)
        final = VADSegment(audio=np.full(1600, 0.1, dtype=np.float32), start_time=0.0, end_time=1.0, is_final=True)
        transcriber = StreamTranscriber(engine=engine, vad_processor=MockVADProcessor(segments=[interim, final]))
        interims = []
        transcriber.set_callbacks(on_interim=interims.append)
        source = MockAudioSource(chunks=[np.zeros(512, dtype=np.float32)] * 2)
        results, errors = [], []

        def stream():
            try:
                if mode == "sync":
                    results.extend(transcriber.transcribe_sync(source))
                else:

                    async def collect():
                        return [r async for r in transcriber.transcribe_async(source)]

                    results.extend(asyncio.run(collect()))
            except BaseException as exc:  # noqa: BLE001 - 本体のスレッドで確かめる
                errors.append(exc)

        worker = threading.Thread(target=stream)
        worker.start()
        assert engine.interim_started.wait(5), "中間結果の ASR が始まらない"
        transcriber.set_callbacks(on_interim=None)  # ASR の途中で購読をやめる
        engine.release.set()
        worker.join(5)

        assert not worker.is_alive()
        assert errors == []
        assert interims == [], "外した callback には渡さない"
        assert [r.text for r in results] == ["こんにちは"], "次の確定結果は届く"
        assert engine.call_count == 2, "購読していた間に始めた中間結果の ASR と、確定の ASR"

    def test_on_interim_replaced_during_asr_goes_to_the_new_callback(self):
        """ASR の間に ``on_interim`` を替えたら、渡す直前の callback (新しい方) が受け取る。"""
        engine = _BlockingInterimEngine(return_text="途中")
        segment = VADSegment(audio=np.full(1600, 0.1, dtype=np.float32), start_time=0.0, end_time=0.5, is_final=False)
        transcriber = StreamTranscriber(engine=engine, vad_processor=MockVADProcessor(segments=[segment]))
        old, new = [], []
        transcriber.set_callbacks(on_interim=old.append)

        worker = threading.Thread(target=transcriber.feed_audio, args=(np.zeros(512, dtype=np.float32),))
        worker.start()
        assert engine.interim_started.wait(5)
        transcriber.set_callbacks(on_interim=new.append)
        engine.release.set()
        worker.join(5)

        assert old == [] and [i.text for i in new] == ["途中"]

    def test_feed_audio_empty_segment(self):
        """空セグメントの処理"""
        engine = MockEngine()
        segment = VADSegment(
            audio=np.array([], dtype=np.float32),
            start_time=0.0,
            end_time=0.0,
            is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        assert transcriber.get_result(timeout=0) is None


class TestStreamTranscriberCallbacks:
    """コールバックテスト"""

    def test_on_result_callback(self):
        """確定結果コールバック"""
        engine = MockEngine(return_text="確定結果テスト")
        segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.1,
            is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        callback_results = []
        transcriber.set_callbacks(
            on_result=lambda r: callback_results.append(r)
        )

        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        assert len(callback_results) == 1
        assert callback_results[0].text == "確定結果テスト"

    def test_on_interim_callback(self):
        """中間結果コールバック"""
        engine = MockEngine(return_text="途中経過")
        segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.5,
            is_final=False,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        callback_results = []
        transcriber.set_callbacks(
            on_interim=lambda r: callback_results.append(r)
        )

        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        assert len(callback_results) == 1
        assert callback_results[0].text == "途中経過"


class TestStreamTranscriberFinalize:
    """finalize テスト"""

    def test_finalize_with_remaining_segment(self):
        """残りセグメントのfinalize"""
        engine = MockEngine(return_text="最終")
        vad = MockVADProcessor()
        vad._finalize_segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.2,
            is_final=True,
        )
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        results = transcriber.finalize()

        assert len(results) == 1
        assert results[0].text == "最終"
        assert results[0].is_final is True

    def test_finalize_without_segment(self):
        """セグメントなしでfinalize"""
        engine = MockEngine()
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        results = transcriber.finalize()

        assert results == []


class TestStreamTranscriberReset:
    """reset テスト"""

    def test_reset_clears_queue(self):
        """resetでキューがクリアされる"""
        engine = MockEngine(return_text="テスト結果確認")
        segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.1,
            is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        transcriber.feed_audio(np.zeros(512, dtype=np.float32))
        assert transcriber.get_result(timeout=0) is not None  # 結果がある

        # 再度feed_audioする前にreset
        vad._segment_index = 0  # リセット
        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        transcriber.reset()

        assert transcriber.get_result(timeout=0) is None  # キューがクリアされた


class TestStreamTranscriberSyncAPI:
    """同期API テスト"""

    def test_transcribe_sync(self):
        """transcribe_sync基本動作"""
        engine = MockEngine(return_text="同期テスト")
        segment = VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.1,
            is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        audio_source = MockAudioSource(
            chunks=[np.zeros(512, dtype=np.float32)]
        )

        results = list(transcriber.transcribe_sync(audio_source))

        assert len(results) >= 1
        assert results[0].text == "同期テスト"


class TestStreamTranscriberAsyncAPI:
    """非同期API テスト"""

    def test_transcribe_async(self):
        """transcribe_async基本動作"""

        async def run_test():
            engine = MockEngine(return_text="非同期テスト")
            segment = VADSegment(
                audio=np.full(1600, 0.1, dtype=np.float32),
                start_time=0.0,
                end_time=0.1,
                is_final=True,
            )
            vad = MockVADProcessor(segments=[segment])
            transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

            audio_source = MockAudioSource(
                chunks=[np.zeros(512, dtype=np.float32)]
            )

            results = []
            async for result in transcriber.transcribe_async(audio_source):
                results.append(result)

            return results

        results = asyncio.run(run_test())
        assert len(results) >= 1
        assert results[0].text == "非同期テスト"


class TestStreamTranscriberContextManager:
    """コンテキストマネージャテスト"""

    def test_context_manager(self):
        """with文での使用"""
        engine = MockEngine()
        vad = MockVADProcessor()
        with StreamTranscriber(engine=engine, vad_processor=vad) as transcriber:
            assert transcriber is not None

    def test_close(self):
        """close呼び出し"""
        engine = MockEngine()
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)
        transcriber.close()  # エラーなく実行できる


class TestStreamTranscriberProperties:
    """プロパティテスト"""

    def test_vad_state(self):
        """vad_stateプロパティ"""
        engine = MockEngine()
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        assert transcriber.vad_state == VADState.SILENCE

    def test_sample_rate(self):
        """sample_rateプロパティ"""
        engine = MockEngine(sample_rate=48000)
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(engine=engine, vad_processor=vad)

        assert transcriber.sample_rate == 48000


class TestEnergyGate:
    """#292 EnergyGate: per-segment energy ガードのテスト。

    3 callsites (final_sync / final_async / interim) で engine.transcribe()
    が low-energy segment で **呼ばれない** ことを mock の call_count で検証する。
    """

    @staticmethod
    def _quiet_audio(n: int = 1600, amp: float = 0.0001) -> np.ndarray:
        """very-quiet audio: amp=0.0001 → -80 dBFS。"""
        return np.full(n, amp, dtype=np.float32)

    @staticmethod
    def _loud_audio(n: int = 1600, amp: float = 0.1) -> np.ndarray:
        """typical-speech-level audio: amp=0.1 → -20 dBFS。"""
        return np.full(n, amp, dtype=np.float32)

    # === sync path ===

    def test_low_energy_skips_engine_sync(self):
        """低 RMS segment では engine.transcribe() が呼ばれない (sync)。"""
        engine = MockEngine()
        segment = VADSegment(
            audio=self._quiet_audio(),
            start_time=0.0, end_time=0.1, is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        t = StreamTranscriber(
            engine=engine, vad_processor=vad,
            engine_min_rms_dbfs=-45.0,
        )
        t.feed_audio(np.zeros(512, dtype=np.float32))
        assert engine.call_count == 0
        assert t._dropped_low_energy_final_sync == 1
        assert t._dropped_low_energy_final_async == 0
        assert t._dropped_low_energy_interim == 0

    def test_high_energy_passes_through_sync(self):
        """十分なエネルギーの segment は engine.transcribe() に渡る (sync)。"""
        engine = MockEngine()
        segment = VADSegment(
            audio=self._loud_audio(),
            start_time=0.0, end_time=0.1, is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        t = StreamTranscriber(
            engine=engine, vad_processor=vad,
            engine_min_rms_dbfs=-45.0,
        )
        t.feed_audio(np.zeros(512, dtype=np.float32))
        assert engine.call_count == 1
        assert t._dropped_low_energy_final_sync == 0

    def test_opt_out_with_neg_inf(self):
        """engine_min_rms_dbfs=-inf で完全 opt-out: どんな低 RMS でも engine 呼出。"""
        engine = MockEngine()
        segment = VADSegment(
            audio=self._quiet_audio(),  # -80 dBFS
            start_time=0.0, end_time=0.1, is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        t = StreamTranscriber(
            engine=engine, vad_processor=vad,
            engine_min_rms_dbfs=float("-inf"),
        )
        t.feed_audio(np.zeros(512, dtype=np.float32))
        assert engine.call_count == 1
        assert t._dropped_low_energy_final_sync == 0

    # === interim path ===

    def test_interim_path_skips_engine(self):
        """非確定 segment (interim) でも low-energy なら engine 不呼び。"""
        engine = MockEngine()
        segment = VADSegment(
            audio=self._quiet_audio(),
            start_time=0.0, end_time=0.5, is_final=False,  # interim
        )
        vad = MockVADProcessor(segments=[segment])
        t = StreamTranscriber(
            engine=engine, vad_processor=vad,
            engine_min_rms_dbfs=-45.0,
        )
        t.set_callbacks(on_interim=lambda r: None)  # interim は受け取る相手がいるときだけ (#360)
        t.feed_audio(np.zeros(512, dtype=np.float32))
        assert engine.call_count == 0
        assert t._dropped_low_energy_interim == 1
        assert t._dropped_low_energy_final_sync == 0

    # === async path ===

    def test_async_path_skips_engine(self):
        """非同期パスでも low-energy で engine 不呼び。"""
        engine = MockEngine()
        segment = VADSegment(
            audio=self._quiet_audio(),
            start_time=0.0, end_time=0.1, is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        t = StreamTranscriber(
            engine=engine, vad_processor=vad,
            engine_min_rms_dbfs=-45.0,
        )

        async def run():
            outcome = await t._transcribe_segment_async(segment)
            # Issue #332: outcome wrapper now carries drop_reason explicitly
            assert outcome.result is None
            assert outcome.drop_reason == "energy_gate:low_rms"

        asyncio.run(run())
        assert engine.call_count == 0
        assert t._dropped_low_energy_final_async == 1

    # === metric choice ===

    def test_metric_max_frame_resists_padding_dilution(self):
        """max_frame_rms (default): 短文 + padding が pass する境界を確認。

        50ms @ amp=0.1 (-20 dBFS) + 950ms silence の segment。
        whole_rms だと希釈で ~-33 dBFS → -25 dB threshold で drop。
        max_frame_rms だと speech 部分が -20 dBFS → -25 dB で pass。
        """
        sr = 16000
        audio = np.zeros(sr, dtype=np.float32)
        audio[: int(0.05 * sr)] = 0.1
        seg = VADSegment(audio=audio, start_time=0.0, end_time=1.0, is_final=True)
        vad = MockVADProcessor(segments=[seg])

        # max_frame_rms: pass
        engine_max = MockEngine()
        t_max = StreamTranscriber(
            engine=engine_max, vad_processor=vad,
            engine_min_rms_dbfs=-25.0,
            engine_energy_metric="max_frame_rms",
        )
        t_max.feed_audio(np.zeros(512, dtype=np.float32))
        assert engine_max.call_count == 1, "max_frame_rms should pass padded short speech"

        # whole_rms: drop
        engine_whole = MockEngine()
        vad2 = MockVADProcessor(segments=[seg])
        t_whole = StreamTranscriber(
            engine=engine_whole, vad_processor=vad2,
            engine_min_rms_dbfs=-25.0,
            engine_energy_metric="whole_rms",
        )
        t_whole.feed_audio(np.zeros(512, dtype=np.float32))
        assert engine_whole.call_count == 0, "whole_rms should drop padded short speech (dilution)"

    # === validation ===

    def test_invalid_metric_raises(self):
        engine = MockEngine()
        vad = MockVADProcessor()
        import pytest
        with pytest.raises(ValueError, match="engine_energy_metric"):
            StreamTranscriber(
                engine=engine, vad_processor=vad,
                engine_energy_metric="bogus_metric",
            )

    def test_invalid_frame_ms_raises(self):
        engine = MockEngine()
        vad = MockVADProcessor()
        import pytest
        with pytest.raises(ValueError, match="engine_energy_frame_ms"):
            StreamTranscriber(
                engine=engine, vad_processor=vad,
                engine_energy_frame_ms=0.0,
            )
        with pytest.raises(ValueError, match="engine_energy_frame_ms"):
            StreamTranscriber(
                engine=engine, vad_processor=vad,
                engine_energy_frame_ms=-1.0,
            )

    # === nan / inf validation (codex-review followup) ===

    def test_nan_threshold_rejected(self):
        """engine_min_rms_dbfs=nan は silent disable を防ぐため reject。"""
        engine = MockEngine()
        vad = MockVADProcessor()
        import pytest
        with pytest.raises(ValueError, match="NaN"):
            StreamTranscriber(
                engine=engine, vad_processor=vad,
                engine_min_rms_dbfs=float("nan"),
            )

    def test_positive_inf_threshold_rejected(self):
        """engine_min_rms_dbfs=+inf は全 segment drop を防ぐため reject。"""
        engine = MockEngine()
        vad = MockVADProcessor()
        import pytest
        with pytest.raises(ValueError, match=r"\+inf"):
            StreamTranscriber(
                engine=engine, vad_processor=vad,
                engine_min_rms_dbfs=float("inf"),
            )

    def test_neg_inf_threshold_accepted(self):
        """engine_min_rms_dbfs=-inf は opt-out として受け入れる (反例の sanity check)。"""
        engine = MockEngine()
        vad = MockVADProcessor()
        # No exception
        t = StreamTranscriber(
            engine=engine, vad_processor=vad,
            engine_min_rms_dbfs=float("-inf"),
        )
        assert t._engine_min_rms_dbfs == float("-inf")

    def test_nan_frame_ms_rejected(self):
        """engine_energy_frame_ms=nan は <=0 check をすり抜けるため reject。"""
        engine = MockEngine()
        vad = MockVADProcessor()
        import pytest
        with pytest.raises(ValueError, match="finite positive"):
            StreamTranscriber(
                engine=engine, vad_processor=vad,
                engine_energy_frame_ms=float("nan"),
            )

    def test_inf_frame_ms_rejected(self):
        """engine_energy_frame_ms=+inf も reject (int() で overflow)。"""
        engine = MockEngine()
        vad = MockVADProcessor()
        import pytest
        with pytest.raises(ValueError, match="finite positive"):
            StreamTranscriber(
                engine=engine, vad_processor=vad,
                engine_energy_frame_ms=float("inf"),
            )

    # === close() telemetry log ===

    def test_close_logs_dropped_counts(self, caplog):
        """close() 時に drop counter の内訳が logger.info で出力される。"""
        import logging
        caplog.set_level(logging.INFO, logger="livecap_cli.transcription.stream")

        engine = MockEngine()
        # 1 final_sync drop + 1 interim drop を発生させる
        final_seg = VADSegment(
            audio=self._quiet_audio(),
            start_time=0.0, end_time=0.1, is_final=True,
        )
        interim_seg = VADSegment(
            audio=self._quiet_audio(),
            start_time=0.1, end_time=0.6, is_final=False,
        )
        vad = MockVADProcessor(segments=[final_seg, interim_seg])
        t = StreamTranscriber(
            engine=engine, vad_processor=vad,
            engine_min_rms_dbfs=-45.0,
        )
        t.set_callbacks(on_interim=lambda r: None)  # interim は受け取る相手がいるときだけ (#360)
        t.feed_audio(np.zeros(512, dtype=np.float32))
        t.feed_audio(np.zeros(512, dtype=np.float32))
        # counter pre-close
        assert t._dropped_low_energy_final_sync == 1
        assert t._dropped_low_energy_interim == 1

        t.close()

        # close() の log
        records = [r for r in caplog.records if "EnergyGate dropped" in r.message]
        assert len(records) == 1
        msg = records[0].getMessage()
        assert "1 final-sync" in msg
        assert "1 interim" in msg
        assert "max_frame_rms" in msg

    def test_close_no_log_when_opted_out(self, caplog):
        """opt-out 時は close() で log を出さない (drop=0 のため自明)。"""
        import logging
        caplog.set_level(logging.INFO, logger="livecap_cli.transcription.stream")

        engine = MockEngine()
        vad = MockVADProcessor()
        t = StreamTranscriber(
            engine=engine, vad_processor=vad,
            engine_min_rms_dbfs=float("-inf"),
        )
        t.close()
        assert not any("EnergyGate dropped" in r.message for r in caplog.records)


# ============================================================================
# Layer 1 transient detector wiring (#295 PR-B follow-up): both feed_audio()
# and transcribe_async() must route audio through the detector. The initial
# PR-B landed with transcribe_async() bypassing the detector — these tests
# pin the contract so the regression cannot return.
# ============================================================================


import asyncio  # noqa: E402

from livecap_cli.audio.transient_detector import (  # noqa: E402
    TransientDetector,
    TransientDetectorConfig,
)


class TestTransientDetectorWiring:
    """Both sync (feed_audio) and async (transcribe_async) paths must call
    the detector exactly once per audio chunk fed in."""

    @staticmethod
    def _make_detector() -> TransientDetector:
        return TransientDetector(
            TransientDetectorConfig(mode="observe"), sample_rate=16000
        )

    def test_feed_audio_invokes_transient_detector(self) -> None:
        engine = MockEngine()
        vad = MockVADProcessor()
        detector = self._make_detector()
        t = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            transient_detector=detector,
            engine_min_rms_dbfs=float("-inf"),
        )
        for _ in range(3):
            t.feed_audio(np.full(1600, 0.05, dtype=np.float32), sample_rate=16000)
        t.close()
        assert detector.telemetry.audio_chunks_processed == 3

    def test_transcribe_async_invokes_transient_detector(self) -> None:
        """transcribe_async() must call the detector — original PR-B bypassed it."""
        engine = MockEngine()
        vad = MockVADProcessor()
        detector = self._make_detector()
        source = MockAudioSource(
            chunks=[np.full(1600, 0.05, dtype=np.float32) for _ in range(3)],
            sample_rate=16000,
        )
        t = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            transient_detector=detector,
            engine_min_rms_dbfs=float("-inf"),
        )

        async def _drain() -> None:
            async for _ in t.transcribe_async(source):
                pass

        asyncio.run(_drain())
        t.close()
        assert detector.telemetry.audio_chunks_processed == 3

    def test_sync_and_async_paths_share_pre_vad_processing(self) -> None:
        """The two paths must produce identical telemetry when fed the same audio."""
        chunks = [np.full(1600, 0.05, dtype=np.float32) for _ in range(4)]

        sync_detector = self._make_detector()
        engine_a = MockEngine()
        vad_a = MockVADProcessor()
        t_sync = StreamTranscriber(
            engine=engine_a,
            vad_processor=vad_a,
            transient_detector=sync_detector,
            engine_min_rms_dbfs=float("-inf"),
        )
        for c in chunks:
            t_sync.feed_audio(c, sample_rate=16000)
        t_sync.close()

        async_detector = self._make_detector()
        engine_b = MockEngine()
        vad_b = MockVADProcessor()
        source = MockAudioSource(chunks=list(chunks), sample_rate=16000)
        t_async = StreamTranscriber(
            engine=engine_b,
            vad_processor=vad_b,
            transient_detector=async_detector,
            engine_min_rms_dbfs=float("-inf"),
        )

        async def _drain() -> None:
            async for _ in t_async.transcribe_async(source):
                pass

        asyncio.run(_drain())
        t_async.close()

        sync_tel = sync_detector.telemetry
        async_tel = async_detector.telemetry
        assert sync_tel.audio_chunks_processed == async_tel.audio_chunks_processed
        assert sync_tel.frames_processed == async_tel.frames_processed
        assert sync_tel.applause_frames == async_tel.applause_frames


class FilteringMockEngine:
    """`TranscriptionResult` + ``engine_confidence`` populate ありの test 用 mock。

    PR-A.1 integration test 用。``MockEngine`` (line 17) は
    ``engine_confidence`` を populate せず空 ``EngineConfidence()`` を返すため
    filter の fail-open pass-through path しか踏まない。こちらは reject 判定対象に
    なる ``no_speech_prob`` / ``token_confidence_mean`` を設定可能。
    """

    def __init__(
        self,
        return_text: str = "こんにちは",
        return_confidence: float = 0.9,
        no_speech_prob: float | None = None,
        token_confidence_mean: float | None = None,
        sample_rate: int = 16000,
        engine_name: str = "whispers2t",
    ):
        self._return_text = return_text
        self._return_confidence = return_confidence
        self._no_speech_prob = no_speech_prob
        self._token_confidence_mean = token_confidence_mean
        self._sample_rate = sample_rate
        self._engine_name = engine_name
        self.call_count = 0

    def transcribe(self, audio, sample_rate):
        self.call_count += 1
        ec = EngineConfidence(
            no_speech_prob=self._no_speech_prob,
            token_confidence_mean=self._token_confidence_mean,
        )
        return EngineTranscriptionResult(
            text=self._return_text,
            confidence=self._return_confidence,
            engine_confidence=ec,
        )

    def get_required_sample_rate(self) -> int:
        return self._sample_rate

    def get_engine_name(self) -> str:
        return self._engine_name


class TestConfidenceFilterIntegration:
    """PR-A.1 (Issue #308 v3.1) — 3 経路 (sync/async/interim) で filter が動作。

    `None` drop が後段 (`result_coalescer`) を経由しても問題を起こさないことも
    本 class で pin する (reviewer 指摘: "None drop 後段互換")。
    """

    def _make_final_segment(self) -> VADSegment:
        return VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.1,
            is_final=True,
        )

    def _make_interim_segment(self) -> VADSegment:
        return VADSegment(
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_time=0.0,
            end_time=0.5,
            is_final=False,
        )

    # === sync path (final_sync) ===

    def test_sync_path_filter_on_rejects_non_speech(self):
        """sync path: filter on で no_speech_prob > 0.71 の result が drop される
        ([#334] PR-4 で default `0.5` → `0.71`)。"""
        engine = FilteringMockEngine(
            return_text="ノイズ", no_speech_prob=0.8
        )
        vad = MockVADProcessor(segments=[self._make_final_segment()])
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            filter_config=FilterConfig(mode="on"),
        )
        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        # coalescer 経由で None drop が後段に届かないこと
        result = transcriber.get_result(timeout=0.1)
        assert result is None, "filter on で reject された result は emit されない"
        assert engine.call_count == 1, "ASR は呼ばれている (filter は post-ASR)"

    def test_sync_path_filter_on_passes_speech(self):
        """sync path: filter on でも no_speech_prob < 0.71 の result は通る
        ([#334] PR-4 で default `0.5` → `0.71`)。"""
        engine = FilteringMockEngine(
            return_text="こんにちは", no_speech_prob=0.04
        )
        vad = MockVADProcessor(segments=[self._make_final_segment()])
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            filter_config=FilterConfig(mode="on"),
        )
        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        result = transcriber.get_result(timeout=0.1)
        assert result is not None
        assert result.text == "こんにちは"

    def test_sync_path_filter_off_passes_everything(self):
        """sync path: filter off では reject 対象も emit される (旧挙動)。

        _transcribe_segment を直接呼び、threading の不確実性を回避。
        """
        engine = FilteringMockEngine(
            return_text="ノイズ", no_speech_prob=0.8
        )
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            engine_min_rms_dbfs=float("-inf"),  # EnergyGate を opt-out
            filter_config=FilterConfig(mode="off"),
        )
        segment = self._make_final_segment()
        outcome = transcriber._transcribe_segment(segment)
        # Issue #332: outcome wrapper; success path has result + drop_reason=None
        assert outcome.result is not None
        assert outcome.drop_reason is None
        assert outcome.result.text == "ノイズ"

    def test_sync_path_filter_observe_passes_but_logs(self, caplog):
        """sync path: observe モードは reject 判定でも emit、JSON log のみ
        (codex-review #310 Item 4 で format 変更)。"""
        import json
        import logging

        engine = FilteringMockEngine(
            return_text="ノイズ", no_speech_prob=0.8
        )
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            engine_min_rms_dbfs=float("-inf"),
            filter_config=FilterConfig(mode="observe"),
        )

        with caplog.at_level(
            logging.INFO, logger="livecap_cli.transcription.confidence_filter"
        ):
            outcome = transcriber._transcribe_segment(self._make_final_segment())

        # Issue #332: outcome wrapper; observe mode passes result through
        assert outcome.result is not None, "observe モードでは reject 判定でも emit"
        assert outcome.drop_reason is None
        assert outcome.result.text == "ノイズ"
        # log は JSON format (PR-A.3 parse 用)
        filter_records = [
            r for r in caplog.records
            if "confidence_filter[observe]:" in r.getMessage()
        ]
        assert len(filter_records) == 1
        payload = json.loads(
            filter_records[0].getMessage().split("confidence_filter[observe]: ", 1)[1]
        )
        assert payload["decision"] == "reject"
        assert "no_speech_prob" in payload["reason"]
        # Issue #351: sync final path は is_interim=False を emit
        assert payload["is_interim"] is False

    def test_sync_path_observe_log_has_is_interim_false(self, caplog):
        """Issue #351: sync final path (`_transcribe_segment`) の observe log
        は ``"is_interim": false`` を持つ。"""
        import json
        import logging

        engine = FilteringMockEngine(
            return_text="こんにちは", no_speech_prob=0.04  # pass
        )
        vad = MockVADProcessor()
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            engine_min_rms_dbfs=float("-inf"),
            filter_config=FilterConfig(mode="observe"),
        )
        with caplog.at_level(
            logging.INFO, logger="livecap_cli.transcription.confidence_filter"
        ):
            transcriber._transcribe_segment(self._make_final_segment())
        filter_records = [
            r for r in caplog.records
            if "confidence_filter[observe]:" in r.getMessage()
        ]
        assert len(filter_records) == 1
        payload = json.loads(
            filter_records[0].getMessage().split("confidence_filter[observe]: ", 1)[1]
        )
        assert payload["decision"] == "pass"
        assert payload["is_interim"] is False

    # === interim path ===

    def test_interim_path_filter_on_rejects_non_speech(self):
        """interim path: filter on で no_speech_prob > 0.71 は drop
        ([#334] PR-4 で default `0.5` → `0.71`)。"""
        engine = FilteringMockEngine(
            return_text="ノイズ", no_speech_prob=0.8
        )
        vad = MockVADProcessor(segments=[self._make_interim_segment()])
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            filter_config=FilterConfig(mode="on"),
        )
        interims = []
        transcriber.set_callbacks(on_interim=interims.append)
        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        assert engine.call_count == 1
        assert interims == [], "interim でも filter on で reject"

    def test_interim_path_filter_on_passes_speech(self):
        """interim path: filter on でも speech は通る。"""
        engine = FilteringMockEngine(
            return_text="途中", no_speech_prob=0.04
        )
        vad = MockVADProcessor(segments=[self._make_interim_segment()])
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            filter_config=FilterConfig(mode="on"),
        )
        interims = []
        transcriber.set_callbacks(on_interim=interims.append)
        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        assert [r.text for r in interims] == ["途中"]

    def test_interim_path_observe_log_has_is_interim_true(self, caplog):
        """Issue #351: interim path (`_transcribe_interim`) の observe log は
        ``"is_interim": true`` を持つ。 calibration harness で除外可能に。"""
        import json
        import logging

        engine = FilteringMockEngine(
            return_text="途中", no_speech_prob=0.04  # pass
        )
        vad = MockVADProcessor(segments=[self._make_interim_segment()])
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            filter_config=FilterConfig(mode="observe"),
        )
        transcriber.set_callbacks(on_interim=lambda r: None)
        with caplog.at_level(
            logging.INFO, logger="livecap_cli.transcription.confidence_filter"
        ):
            transcriber.feed_audio(np.zeros(512, dtype=np.float32))
        filter_records = [
            r for r in caplog.records
            if "confidence_filter[observe]:" in r.getMessage()
        ]
        assert len(filter_records) >= 1
        payload = json.loads(
            filter_records[0].getMessage().split("confidence_filter[observe]: ", 1)[1]
        )
        assert payload["is_interim"] is True, (
            "interim path の log entry は is_interim=True を持つべき"
        )

    # === async path (final_async) ===

    def test_async_path_filter_on_rejects_non_speech(self):
        """async path: filter on で no_speech_prob > 0.71 は drop
        ([#334] PR-4 で default `0.5` → `0.71`)。"""
        engine = FilteringMockEngine(
            return_text="ノイズ", no_speech_prob=0.8
        )
        chunks = [np.zeros(1600, dtype=np.float32)]
        segment = VADSegment(
            audio=chunks[0], start_time=0.0, end_time=0.1, is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        source = MockAudioSource(chunks=chunks, sample_rate=16000)
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            filter_config=FilterConfig(mode="on"),
        )

        results = []

        async def _drain():
            async for r in transcriber.transcribe_async(source):
                results.append(r)

        asyncio.run(_drain())
        transcriber.close()
        assert len(results) == 0, "async でも filter on で reject された result は emit されない"

    def test_async_path_observe_log_has_is_interim_false(self, caplog):
        """Issue #351: async final path (`_transcribe_segment_async`) の
        observe log は ``"is_interim": false`` を持つ。"""
        import json
        import logging

        engine = FilteringMockEngine(
            return_text="こんにちは", no_speech_prob=0.04  # pass
        )
        # zeros audio は EnergyGate で drop されるので、 signal を持つ chunk を用意
        chunks = [np.ones(1600, dtype=np.float32) * 0.1]
        segment = VADSegment(
            audio=chunks[0], start_time=0.0, end_time=0.1, is_final=True,
        )
        vad = MockVADProcessor(segments=[segment])
        source = MockAudioSource(chunks=chunks, sample_rate=16000)
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            engine_min_rms_dbfs=float("-inf"),  # EnergyGate opt-out
            filter_config=FilterConfig(mode="observe"),
        )

        async def _drain():
            async for _ in transcriber.transcribe_async(source):
                pass

        with caplog.at_level(
            logging.INFO, logger="livecap_cli.transcription.confidence_filter"
        ):
            asyncio.run(_drain())
        transcriber.close()

        filter_records = [
            r for r in caplog.records
            if "confidence_filter[observe]:" in r.getMessage()
        ]
        assert len(filter_records) >= 1
        payload = json.loads(
            filter_records[0].getMessage().split("confidence_filter[observe]: ", 1)[1]
        )
        assert payload["is_interim"] is False, (
            "async final path の log entry は is_interim=False を持つべき"
        )

    # === fail-open: is_available=False ===

    def test_engine_confidence_unavailable_passes_through(self):
        """ReazonSpeech 想定: engine_confidence 全 None → fail-open。"""
        # FilteringMockEngine の default (no_speech_prob=None, token_confidence_mean=None)
        # は is_available=False を生成する
        engine = FilteringMockEngine(return_text="reazon", engine_name="reazonspeech")
        vad = MockVADProcessor(segments=[self._make_final_segment()])
        transcriber = StreamTranscriber(
            engine=engine,
            vad_processor=vad,
            filter_config=FilterConfig(mode="on"),
        )
        transcriber.feed_audio(np.zeros(512, dtype=np.float32))

        result = transcriber.get_result(timeout=0.1)
        assert result is not None, "is_available=False は fail-open で通す"
        assert result.text == "reazon"

    # === banner ===

    def test_init_emits_banner_on_mode(self, caplog):
        """default `on` で起動 banner が出ること。"""
        import logging
        engine = FilteringMockEngine()
        vad = MockVADProcessor()
        with caplog.at_level(
            logging.INFO, logger="livecap_cli.transcription.stream"
        ):
            StreamTranscriber(engine=engine, vad_processor=vad)
        assert any(
            "Confidence filter: ON" in r.getMessage() for r in caplog.records
        )

    def test_init_emits_banner_off_mode(self, caplog):
        import logging
        engine = FilteringMockEngine()
        vad = MockVADProcessor()
        with caplog.at_level(
            logging.INFO, logger="livecap_cli.transcription.stream"
        ):
            StreamTranscriber(
                engine=engine,
                vad_processor=vad,
                filter_config=FilterConfig(mode="off"),
            )
        assert any(
            "Confidence filter: OFF" in r.getMessage() for r in caplog.records
        )

    def test_init_banner_includes_voxtral_threshold_when_set(self, caplog):
        """PR-A.4.1 (#311 codex-review Item 2): default `on` の banner に
        voxtral avg_logprob threshold が表示されること。
        PR-A.4.2 (#311 codex-review Item 1): canary も同 token_conf を共用
        するため `parakeet_ja / canary token_conf` 表示を pin。"""
        import logging
        engine = FilteringMockEngine()
        vad = MockVADProcessor()
        with caplog.at_level(
            logging.INFO, logger="livecap_cli.transcription.stream"
        ):
            StreamTranscriber(engine=engine, vad_processor=vad)
        banners = [
            r.getMessage() for r in caplog.records if "Confidence filter: ON" in r.getMessage()
        ]
        assert banners, "ON banner が出ていない"
        msg = banners[0]
        assert "whispers2t" in msg and "no_speech_prob" in msg
        # PR-A.4.3 ([#316]): parakeet (ja/en) で英語版も同 threshold path
        # を共用 (旧「parakeet_ja」だけだったが PR-A.4.3 で英語追加)
        assert "parakeet" in msg and "token_conf" in msg
        # PR-A.4.2: canary 表示 (parakeet と共用 threshold)
        assert "canary" in msg
        assert "voxtral" in msg and "avg_logprob" in msg
        # PR-A.5.1 ([#317]): reazonspeech engine-specific avg_logprob threshold
        assert "reazonspeech" in msg
        # PR-A.5.2 ([#318]) → [#334] PR-4: qwen3-asr engine-specific avg_logprob
        # threshold は Phase 2 report で -0.3 → -0.42 に更新
        assert "qwen3-asr" in msg and "-0.42" in msg

    def test_init_banner_omits_voxtral_when_threshold_opt_out(self, caplog):
        """``avg_logprob_threshold=None`` 明示 opt-out 時は voxtral clause
        を banner から省略すること (PR-A.4.1 codex-review Item 2)。"""
        import logging
        engine = FilteringMockEngine()
        vad = MockVADProcessor()
        with caplog.at_level(
            logging.INFO, logger="livecap_cli.transcription.stream"
        ):
            StreamTranscriber(
                engine=engine,
                vad_processor=vad,
                filter_config=FilterConfig(
                    mode="on", avg_logprob_threshold=None
                ),
            )
        banners = [
            r.getMessage() for r in caplog.records if "Confidence filter: ON" in r.getMessage()
        ]
        assert banners, "ON banner が出ていない"
        msg = banners[0]
        assert "voxtral" not in msg
        assert "whispers2t" in msg
        # PR-A.4.3 ([#316]): parakeet (ja/en) 統合表示で英語版も追加
        assert "parakeet" in msg and "token_conf" in msg

