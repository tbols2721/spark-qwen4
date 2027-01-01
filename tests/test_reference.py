import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from qwen4_reference import oracle, plan, select_tokens, selected_attention

ENTRY = Path(__file__).resolve().parents[1] / "qwen4_reference.py"


class StorageTests(unittest.TestCase):
    def test_hand_calculated_payload(self):
        row = plan(1024)
        self.assertEqual(row["weight_payload_bytes"]["main_approx"], 70_000_000_000)
        self.assertEqual(row["weight_payload_bytes"]["ple_approx"], 40_000_000_000)
        self.assertEqual(row["weight_payload_bytes"]["mtp_approx"], 4_000_000_000)
        cache = row["cache_payload_bytes"]
        self.assertEqual(cache["full_historical_kv"], 20_971_520)
        self.assertEqual(cache["indexer_key_hypothesis"], 655_360)
        self.assertEqual(cache["linear_recurrent_hypothesis"], 62_914_560)
        self.assertEqual(cache["linear_convolution_hypothesis"], 1_966_080)
        self.assertEqual(row["sum_of_listed_assumed_resident_payloads"], 114_086_507_520)

    def test_sparse_budget_does_not_cap_historical_storage(self):
        a, b = plan(2048), plan(4096)
        self.assertEqual(a["attention_work_bound_per_query"]["selected_tokens_at_most"], 2048)
        self.assertEqual(b["attention_work_bound_per_query"]["selected_tokens_at_most"], 2048)
        for field in ["full_historical_kv", "indexer_key_hypothesis"]:
            self.assertEqual(2*a["cache_payload_bytes"][field], b["cache_payload_bytes"][field])
        self.assertEqual(a["cache_payload_bytes"]["linear_recurrent_hypothesis"],
                         b["cache_payload_bytes"]["linear_recurrent_hypothesis"])

    def test_partial_block_and_ple_assumption(self):
        row = plan(5, batch=2, weight_bits=8, ple_resident_percent=25)
        self.assertEqual(row["attention_work_bound_per_query"]["stored_blocks"], 2)
        self.assertEqual(row["attention_work_bound_per_query"]["selected_tokens_at_most"], 5)
        self.assertEqual(row["weight_payload_bytes"]["ple_approx"], 20_000_000_000)
        self.assertEqual(row["weight_payload_bytes"]["resident_ple_hypothesis"], 5_000_000_000)
        self.assertEqual(row["hardware_fit"], "not_assessed")
        full = plan(1_048_576, kv_bytes=1)
        self.assertEqual(full["attention_work_bound_per_query"]["selected_blocks_at_most"], 512)
        self.assertEqual(full["cache_payload_bytes"]["full_historical_kv"], 10_737_418_240)

    def test_reject_invalid_bounds(self):
        for args in [(0,), (1_048_577,), (True,), (1, 65), (1, 1, 3), (1,1,16,3), (1,1,16,2,4,2,101)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(*args)


class OracleTests(unittest.TestCase):
    def test_causality_partial_block_and_bounded_budget(self):
        self.assertEqual(select_tokens([2,3,99],6,12,budget=4), (4,5,6))
        self.assertEqual(select_tokens([2,3,99],6,12,budget=8), tuple(range(7)))
        self.assertEqual(select_tokens([1,1,1],11,12,budget=4), (0,1,2,3))
        n=4097
        ids=select_tokens([1]*((n+3)//4),n-1,n)
        self.assertLessEqual(len(ids),2048)
        self.assertEqual(len(ids),len(set(ids)))

    def test_invalid_selection_inputs(self):
        for args in [([1],4,4), ([1],0,5), ([math.nan],0,4), ([1],0,4,3),
                     ([1],0,4,5), ([True],0,4), ([1],0,0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                select_tokens(*args)

    def test_attention_known_average_and_stable_softmax(self):
        self.assertEqual(selected_attention([1],[[0],[0]],[[4,6],[2,0]],[0,1]),(3,3))
        self.assertEqual(selected_attention([1],[[1000],[-1000]],[[3],[7]],[0,1]),(3,))
        self.assertEqual(oracle()["selected_token_indices"], (4,5,6))
        self.assertEqual(oracle()["attention_output"], (5,))
        self.assertFalse(oracle()["future_tokens_selected"])

    def test_attention_invalid_dimensions_or_indices(self):
        for args in [([1],[[0]],[[1]],[1]), ([1],[[0],[0]],[[1],[1]],[0,0]),
                     ([1],[[0,1]],[[1]],[0]), ([math.inf],[[1]],[[1]],[0]),
                     ([1e308],[[1e308]],[[1]],[0]), ([1],[[1]],[[1]],[])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                selected_attention(*args)


class CliTests(unittest.TestCase):
    def test_real_entrypoints(self):
        for args, expected in [(["plan","--tokens","1024"],"analytical_payload_estimate_not_measurement"),
                               (["oracle"],"synthetic_block_selection_not_model_output")]:
            result=subprocess.run([sys.executable,str(ENTRY),*args],capture_output=True,text=True,timeout=10,check=True)
            self.assertEqual(json.loads(result.stdout)["kind"],expected)
            self.assertEqual(result.stderr,"")

    def test_invalid_entrypoint(self):
        for args in [["plan","--tokens","0"],["plan","--tokens","5000000"],["oracle","--bad"]]:
            result=subprocess.run([sys.executable,str(ENTRY),*args],capture_output=True,text=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(result.stdout,"")


if __name__ == "__main__":
    unittest.main()
