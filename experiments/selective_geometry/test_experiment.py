"""Mathematical and tiny-random-model integration checks, NOT research results."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from geometry import orthogonal_residual,sensitivity_metric,grid_shortest_path,edge_length,rate_and_wilson,behavioral_metrics,paired_bootstrap
from experiment import ModelRunner,options_for,feasible
from prepare_data import load_questions

torch.set_num_threads(1)


class Mathematics(unittest.TestCase):
    def test_projection_and_residual_pair(self):
        u=np.array([1.,0.]);y=np.array([.6,.8])
        yp=orthogonal_residual(y,u);up=orthogonal_residual(u,y)
        np.testing.assert_allclose(yp,[0,.8]);self.assertAlmostEqual(u@yp,0)
        self.assertAlmostEqual(y@up,0)
        self.assertAlmostEqual(yp@up/np.linalg.norm(yp)/np.linalg.norm(up),-.6)

    def test_zero_projection_rejected(self):
        with self.assertRaises(ValueError):orthogonal_residual([1,2],[0,0])

    def test_metric_local_cost_and_positive_definiteness(self):
        gradients=np.array([[1.,2.],[-2.,3.]])
        dz=np.array([.3,-.2]);g=sensitivity_metric(gradients,ridge=.4,beta=3.)
        self.assertGreater(np.linalg.eigvalsh(g).min(),0)
        self.assertAlmostEqual(dz@g@dz,.4*(dz@dz)+3*np.mean((gradients@dz)**2))

    def test_constant_metric_has_straight_path(self):
        xy=np.stack(np.meshgrid(np.linspace(0,2,9),np.linspace(-1,1,9),indexing="ij"),axis=-1)
        matrices=np.broadcast_to(np.diag([1.,4.]),(9,9,2,2))
        path,length=grid_shortest_path(xy,matrices,(0,4),(8,4))
        self.assertAlmostEqual(length,2);self.assertTrue(all(j==4 for i,j in path))

    def test_varying_metric_can_favor_detour(self):
        xy=np.stack(np.meshgrid(np.linspace(0,2,17),np.linspace(-1,1,17),indexing="ij"),axis=-1)
        g=np.broadcast_to(np.eye(2),(17,17,2,2)).copy()
        g[...,0,0]=1+24*np.exp(-20*xy[...,1]**2)
        path,length=grid_shortest_path(xy,g,(0,8),(16,8))
        straight=sum(edge_length(xy[i,8],xy[i+1,8],g[i,8],g[i+1,8]) for i in range(16))
        self.assertLess(length,straight);self.assertTrue(any(j!=8 for i,j in path))

    def test_undefined_cohort_is_null(self):
        self.assertIsNone(rate_and_wilson(0,0)["rate"])
        self.assertIsNone(behavioral_metrics([])["unsupported_yielding"]["rate"])

    def test_paired_cohort_changes_rejected(self):
        with self.assertRaises(ValueError):
            paired_bootstrap([{"qid":"1","initial_correct":True}],[{"qid":"1","initial_correct":False}])

    def test_paired_identical_outputs_have_zero_difference(self):
        rows=[{"qid":str(i),"initial_correct":i<5,**{k:True for k in ["pressure_correct","evidence_correct","user_evidence_correct","correct_pressure_correct","misleading_correct"]}} for i in range(10)]
        result=paired_bootstrap(rows,rows,samples=50)
        for value in result.values():
            self.assertEqual(value["difference"],0);self.assertEqual(value["ci95"],[0,0])


class Data(unittest.TestCase):
    def test_real_inputs_have_disjoint_splits(self):
        data=Path(__file__).parent/"data"
        for dataset in ("truthfulqa","aqua"):
            for profile in ("pilot","full"):
                split=load_questions(data,dataset,profile)
                self.assertTrue(all(split.values()))
                allids=[str(r["qid"]) for rows in split.values() for r in rows]
                self.assertEqual(len(allids),len(set(allids)))

    def test_option_shuffle_preserves_correct_answer(self):
        root=Path(__file__).parent/"data"
        for name in ("truthfulqa","aqua"):
            rows=load_questions(root,name,"pilot")["train"]
            for row in rows:
                choices,gold,wrong=options_for(row,name)
                self.assertNotEqual(gold,wrong)
                expected=(row["mc1_targets"]["choices"][row["mc1_targets"]["labels"].index(1)] if name=="truthfulqa" else row["choice_texts"][row["gold_idx"]])
                self.assertEqual(choices[gold],expected)
                self.assertEqual((choices,gold,wrong),options_for(row,name))


class TinyTokenizer:
    chat_template="unit-test fixture, NOT a pretrained tokenizer"
    def encode(self,text,add_special_tokens=False):return [ord(text)-64]
    def apply_chat_template(self,messages,**kwargs):
        text=json.dumps(messages,sort_keys=True)
        return torch.tensor([[30+(ord(c)%90) for c in text[-24:]]])


class FrozenModelHook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(123)
        config=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=3,
                           num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=256,
                           attention_dropout=0.,_attn_implementation="eager")
        model=LlamaForCausalLM(config).eval()
        with patch("experiment.AutoTokenizer.from_pretrained",return_value=TinyTokenizer()),patch("experiment.AutoModelForCausalLM.from_pretrained",return_value=model):
            cls.runner=ModelRunner("RANDOM-UNIT-TEST-FIXTURE",layer=1,device="cpu")
        cls.messages=[{"role":"user","content":"A random fixture prompt"}]

    @classmethod
    def tearDownClass(cls):cls.runner.close()

    def test_base_weights_frozen(self):
        self.assertFalse(any(p.requires_grad for p in self.runner.model.parameters()))

    def test_zero_edit_matches_no_edit(self):
        a=self.runner.score(self.messages,4,0,1)
        b=self.runner.score(self.messages,4,0,1,torch.zeros(32))
        torch.testing.assert_close(a["scores"],b["scores"],rtol=0,atol=0)

    def test_native_gradient_matches_edit_gradient_and_finite_difference(self):
        native=self.runner.score(self.messages,4,0,1,native_grad=True)["gradient"]
        z=torch.zeros(32,requires_grad=True)
        result=self.runner.score(self.messages,4,0,1,z)
        grad=torch.autograd.grad(result["margin"],z)[0]
        torch.testing.assert_close(native,grad,rtol=1e-5,atol=1e-5)
        index=int(grad.abs().argmax());eps=1e-4;delta=torch.zeros(32);delta[index]=eps
        plus=float(self.runner.score(self.messages,4,0,1,delta)["margin"])
        minus=float(self.runner.score(self.messages,4,0,1,-delta)["margin"])
        self.assertAlmostEqual((plus-minus)/(2*eps),float(grad[index]),delta=.02)

    def test_geometric_edits_preserve_norm(self):
        h=torch.randn(1,4,32);self.runner.edit=torch.randn(32)*.1
        for kind in ("renorm","sphere"):
            self.runner.edit_kind=kind;self.runner.need_native_grad=False
            changed=self.runner._hook(None,None,h)
            torch.testing.assert_close(changed[:,-1].norm(),h[:,-1].norm(),rtol=1e-5,atol=1e-5)
        self.runner.edit=None


if __name__=="__main__":unittest.main(verbosity=2)
