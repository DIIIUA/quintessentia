"""HUD statistics contracts; runnable with stdlib unittest, without Torch/CUDA."""
import unittest
import tempfile
import os
from unittest.mock import patch

from quintessentia_cli.live_hud_beacon import LiveTelemetryBeacon


class LiveRateTests(unittest.TestCase):
    def run_samples(self, counts, times):
        beacon = LiveTelemetryBeacon(enabled=False)
        beacon.enabled = True
        clock = [100.0]
        with patch('quintessentia_cli.live_hud_beacon.time.perf_counter', side_effect=lambda: clock[0]):
            beacon.begin_turn(11000)
            for count, moment in zip(counts, times):
                clock[0] = moment
                beacon.on_tokens(count, 'text')
        return beacon

    def test_single_token_updates_measure_tokens_per_second(self):
        b = self.run_samples([1, 2, 3], [110., 110.05, 110.1])
        self.assertAlmostEqual(b._state['tok_s'], 20.)
        self.assertAlmostEqual(b._state['avg_tok_s'], 20.)

    def test_mtp_batches_count_tokens_not_callbacks(self):
        b = self.run_samples([2, 4, 6], [110., 110.05, 110.1])
        self.assertAlmostEqual(b._state['tok_s'], 40.)
        self.assertAlmostEqual(b._state['avg_tok_s'], 40.)

    def test_variable_batches_have_no_fixed_multiplier(self):
        b = self.run_samples([2, 4, 5, 7], [110., 110.1, 110.2, 110.3])
        self.assertAlmostEqual(b._state['tok_s'], 16.67, places=2)
        self.assertAlmostEqual(b._state['avg_tok_s'], 16.67, places=2)

    def test_split_text_with_same_token_count_is_not_a_new_token(self):
        b = self.run_samples([1, 1, 1, 2], [110., 110.1, 110.2, 110.3])
        self.assertAlmostEqual(b._state['tok_s'], 3.33, places=2)
        self.assertAlmostEqual(b._state['avg_tok_s'], 3.33, places=2)

    def test_rolling_window_keeps_cumulative_token_counts(self):
        b = self.run_samples([2*i for i in range(1, 36)], [110.+i*.05 for i in range(35)])
        self.assertEqual(len(b._tok_times), 24)
        self.assertAlmostEqual(b._state['tok_s'], 40.)
        self.assertAlmostEqual(b._state['avg_tok_s'], 40.)

    def test_fast_valid_model_is_not_capped_at_600(self):
        b = self.run_samples([50, 100, 150], [110., 110.05, 110.1])
        self.assertAlmostEqual(b._state['tok_s'], 1000.)
        self.assertGreaterEqual(b._state['peak_tok_s'], 1000.)

    def test_new_turn_does_not_show_previous_average_or_decode_time(self):
        b = self.run_samples([2, 4, 6], [110., 110.05, 110.1])
        b._state.update(decode_s=12., finish_reason='stop', prefill_ms=500., prefill_tok_s=99.)
        b.begin_turn(12000, 11000)
        for key in ['tokens', 'tok_s', 'avg_tok_s', 'decode_s', 'prefill_ms', 'prefill_tok_s']:
            self.assertEqual(b._state[key], 0, key)
        self.assertEqual(b._state['finish_reason'], '')

    def test_finish_keeps_stream_average_separate_from_engine_timing_and_peak(self):
        from types import SimpleNamespace
        b = self.run_samples([2, 4, 6], [110., 110.05, 110.1])
        engine = SimpleNamespace(session=SimpleNamespace(fed=[],parked_bytes=0),stanok_contour=None)
        b.finish_turn(engine, {'decode_tok_per_s':70.,'generated_tokens':6,'prefill_ms':9000.}, 'text')
        self.assertEqual(b._state['avg_tok_s'], 40.)
        self.assertEqual(b._state['avg_basis'], 'stream')
        self.assertEqual(b._state['engine_avg_tok_s'], 70.)
        self.assertEqual(b._state['peak_tok_s'], 40.)
        self.assertEqual(b._state['ttft_ms'], 10000.)


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory(prefix='quint-hud-test-')
        with patch.dict(os.environ, {'QUINTESSENTIA_HUD_CACHE': cls.cache.name}):
            from quintessentia_cli.hud.hud_backend import TelemetryHistory
        cls.history_type = TelemetryHistory

    @classmethod
    def tearDownClass(cls):
        cls.cache.cleanup()

    def test_no_invented_startup_samples(self):
        self.assertTrue(all(not values for values in self.history_type().as_payload().values()))

    def test_raw_values_and_timestamps_stay_aligned_when_bounded(self):
        h = self.history_type(2)
        h.append(1, 20, 30, 1024, 7)
        h.append(2, 40, 50, 2048, 8)
        h.append(3, 1000, 70, 3072, 9)
        self.assertEqual(h.as_payload(), {'history_times':[2.,3.], 'tok_history':[40.,1000.],
                          'gpu_history':[50.,70.], 'vram_history':[2048.,3072.], 'pcie_history':[8.,9.]})

    def test_identical_values_at_different_times_are_real_samples(self):
        h = self.history_type()
        h.append(1, 40, 50, 2048, 8)
        h.append(2, 40, 50, 2048, 8)
        self.assertEqual(h.as_payload()['tok_history'], [40.,40.])
        h.append(2, 40, 50, 2048, 8)
        self.assertEqual(len(h.samples), 2)

    def test_clear_resets_all_series(self):
        h = self.history_type()
        h.append(1, 40, 50, 2048, 8)
        h.clear()
        self.assertTrue(all(not values for values in h.as_payload().values()))


if __name__ == '__main__':
    unittest.main()
