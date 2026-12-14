import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime" / "boom_final" / "tools"))
from paired_parity import compare, KEYS

def make():
    m={k:f"{i+1}"*64 for i,k in enumerate(KEYS)}
    p=m|{"max_abs":.001,"required_cases":{"A":{"input_ids":[0,1],"forced_ids":[1,2],"generation_steps":3,"vocab_size":3,"logit_positions":[1,2]}}}
    es=m|{"execution":"eager","rc":0,"greedy":True,"speculation":False,"prompt_cache":False,"fixed_token_ids":True,"cases":{"A":{"input_ids":[0,1],"forced_ids":[1,2],"generated_ids":[1,2,2],"logits":[{"position":1,"values":[1,2,0]},{"position":2,"values":[1,0,2]}]}}}
    ss=copy.deepcopy(es);ss["execution"]="streamed";return es,ss,p
class Check(unittest.TestCase):
    def test_match(self):self.assertEqual(compare(*make())["verdict"],"MATCH")
    def test_prefix_argmax_mismatch(self):
        a,b,p=make();b["cases"]["A"]["logits"][0]["values"]=[1,0,2]
        o=compare(a,b,p);self.assertEqual(o["verdict"],"MISMATCH");self.assertEqual(o["cases"]["A"]["first_logit_argmax_mismatch"]["position"],1)
    def test_near_tie_with_small_delta(self):
        a,b,p=make();a["cases"]["A"]["logits"][0]["values"]=[1,1.0001,0];b["cases"]["A"]["logits"][0]["values"]=[1.0001,1,0]
        self.assertEqual(compare(a,b,p)["verdict"],"MISMATCH")
    def test_first_generated_mismatch(self):
        a,b,p=make();b["cases"]["A"]["generated_ids"][1]=0
        self.assertEqual(compare(a,b,p)["cases"]["A"]["first_greedy_mismatch"],1)
    def test_logit_only_mismatch(self):
        a,b,p=make();b["cases"]["A"]["logits"][0]["values"][1]=2.01
        self.assertEqual(compare(a,b,p)["cases"]["A"]["first_logit_tolerance_mismatch"],1)
    def test_within_frozen_tolerance(self):
        a,b,p=make();b["cases"]["A"]["logits"][0]["values"][1]=2.0002
        self.assertEqual(compare(a,b,p)["verdict"],"MATCH")
    def test_checkpoint_mismatch(self):
        a,b,p=make();b["checkpoint"]="b"*64
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_wrong_seed_bundle(self):
        a,b,p=make();b["greedy_sampler"]="c"*64
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_guard_died(self):
        a,b,p=make();b["rc"]=15
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_stale_warm_cache(self):
        a,b,p=make();b["prompt_cache"]=True
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_changed_prefix(self):
        a,b,p=make();b["cases"]["A"]["forced_ids"]=[1,1]
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_missing_logits(self):
        a,b,p=make();b["cases"]["A"]["logits"].pop()
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_short_output(self):
        a,b,p=make();b["cases"]["A"]["generated_ids"].pop()
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_nonfinite_logit(self):
        a,b,p=make();b["cases"]["A"]["logits"][0]["values"][0]=float("nan")
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_invalid_token(self):
        a,b,p=make();b["cases"]["A"]["generated_ids"][0]=9
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_observed_boolean_input(self):
        a,b,p=make();b["cases"]["A"]["input_ids"][1]=True
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_observed_float_forced_id(self):
        a,b,p=make();a["cases"]["A"]["forced_ids"][0]=1.0
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_observed_boolean_logit_position(self):
        a,b,p=make();b["cases"]["A"]["logits"][0]["position"]=True
        with self.assertRaises(ValueError):compare(a,b,p)
    def test_consistent_wrong_raw_argmax_rejected(self):
        a,b,p=make();p["raw_argmax_logits"]=True
        a["cases"]["A"]["generated_ids"][0]=0
        b["cases"]["A"]["generated_ids"][0]=0
        self.assertEqual(compare(a,b,p)["cases"]["A"]["first_raw_argmax_inconsistency"]["execution"],["eager","streamed"])
    def test_consistent_right_raw_argmax(self):
        a,b,p=make();p["raw_argmax_logits"]=True
        self.assertEqual(compare(a,b,p)["verdict"],"MATCH")

if __name__=="__main__":unittest.main(verbosity=2)
