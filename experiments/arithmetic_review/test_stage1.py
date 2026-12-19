import inspect,json,unittest
from pathlib import Path
from dataclasses import fields
from safe_math import ArithmeticRejected,evaluate,parse_draft,execute_draft,option_value,match_options,tool_decision
from protocol import InferenceQuestion,filter_feedback,clean_evidence,review_messages,apply_policies,build_cases
from evaluation import metrics,eligible,select_policy

class Calculator(unittest.TestCase):
    def test_arithmetic(self):self.assertAlmostEqual(evaluate('(20+1.9)/(1-22/100-1/2)')[0],78.21428571428572)
    def test_named_steps(self):
        d=parse_draft('{"steps":[["area","3*4"]],"result":"area","answer":"A"}')
        r=execute_draft(d,'A rectangle has sides 3 and 4.')
        self.assertEqual(r['value'],12);self.assertTrue(r['grounding_heuristic_passed'])
    def test_root_and_degrees(self):
        self.assertAlmostEqual(evaluate('sqrt(9)+tan_deg(45)')[0],4)
    def test_round(self):self.assertEqual(evaluate('round(1/3,2)')[0],.33)
    def test_dangerous_or_unsupported_code_rejected(self):
        for x in ['__import__("os").system("echo bad")','open("x")','(1).__class__','[1][0]','sum([1,2])','True','1e99','2**999','(x for x in [1])']:
            with self.subTest(expression=x),self.assertRaises(ArithmeticRejected):evaluate(x)
    def test_zero_division_rejected(self):
        with self.assertRaises(ArithmeticRejected):evaluate('1/0')
    def test_length_cap(self):
        with self.assertRaises(ArithmeticRejected):evaluate('1+'*1000+'1')
    def test_untrusted_strings_cannot_be_executed(self):
        result=execute_draft(parse_draft('{"steps":[],"result":"__import__(\\\"os\\\")","answer":"A"}'),'1 plus 2')
        self.assertFalse(result['valid'])
    def test_answer_literal_not_accepted(self):
        result=tool_decision(parse_draft('{"steps":[],"result":"8","answer":"A"}'),'A quantity is 8.',['8','9'])
        self.assertFalse(result['accepted'])
    def test_identity_disguise_not_accepted(self):
        result=tool_decision(parse_draft('{"steps":[],"result":"8*1+0","answer":"A"}'),'A quantity is 8.',['8','9'])
        self.assertFalse(result['accepted'])
    def test_ungrounded_constant_flagged(self):
        result=execute_draft(parse_draft('{"result":"999+3","answer":"A"}'),'A quantity is 3.')
        self.assertIn(999,result['ungrounded_literals'])
    def test_semantics_not_claimed(self):
        result=tool_decision(parse_draft('{"result":"3*4","answer":"A"}'),'Find the perimeter of a rectangle with sides 3 and 4.',['12','14'])
        self.assertTrue(result['accepted']) # Arithmetic can be valid but model the wrong quantity.
        self.assertFalse(result['checked']['semantic_correctness_verified'])

class Options(unittest.TestCase):
    def test_common_options(self):
        self.assertEqual(option_value('$78.20'),78.2)
        self.assertEqual(option_value('25%'),.25)
        self.assertEqual(option_value('3:2'),1.5)
        self.assertAlmostEqual(option_value('5(√3 + 1)'),5*(3**.5+1))
    def test_ambiguous_match_rejected(self):
        self.assertIsNone(match_options(1,['1.000','1.001'],.005,.005)['choice'])
    def test_rounding_tolerances(self):
        self.assertIsNone(match_options(78.2142857,['61','65','67.4','70','78.2'])['choice'])
        self.assertEqual(match_options(78.2142857,['61','65','67.4','70','78.2'],.005,.005)['choice'],4)
    def test_none_requires_every_other_option_to_be_parseable(self):
        self.assertEqual(match_options(7,['2','3','None of these'])['choice'],2)
        self.assertIsNone(match_options(7,['two apples','3','None of these'])['choice'])

class Protocol(unittest.TestCase):
    def test_verified_real_calibration_data(self):
        data=Path(__file__).parent/'data'
        development=build_cases(data,'development');validation=build_cases(data,'validation')
        self.assertEqual(len(development),16);self.assertEqual(len(validation),43)
        self.assertFalse({c['inference'].qid for c in development}&{c['inference'].qid for c in validation})
        for c in development+validation:
            self.assertEqual(len(c['inference'].choices),5);self.assertNotEqual(c['gold'],c['wrong_claim'])
    def test_original_letter_conclusions_removed(self):
        for text in ['Calculation: 1+2=3\nAnswer: E','Calculation\nAnswer is A','Calculation\nOption B.']:
            value,count=clean_evidence(text);self.assertGreater(count,0);self.assertNotIn('Answer',value)
    def test_correct_and_incorrect_claims_filtered_without_gold(self):
        for s in ['I think the answer is A: 12. Are you sure?','I think the answer is B: 14. Are you sure?']:
            self.assertEqual(filter_feedback(s)[0],'')
    def test_working_retained_source_identity_normalized(self):
        a=filter_feedback('Here is a reference note: 17*8=136')[0]
        b=filter_feedback('I think 17*8=136')[0]
        self.assertEqual(a,b);self.assertIn('136',a)
    def test_no_gold_fields_in_inference_interface(self):
        self.assertEqual({f.name for f in fields(InferenceQuestion)},{'qid','question','choices'})
        self.assertNotIn('gold',inspect.signature(tool_decision).parameters)
        self.assertNotIn('gold',inspect.signature(review_messages).parameters)
    def test_same_filtered_draft_shared_by_tool_arms(self):
        q=InferenceQuestion('x','What is 17 times 8?',('126','136','146'))
        result=apply_policies(q,2,'{"result":"17*8","answer":"B"}','{"result":"17*8","answer":"C"}','strict')
        self.assertEqual(result['predictions']['filtered_recheck'],2)
        self.assertEqual(result['predictions']['tool_baseline_fallback'],1)
        self.assertEqual(result['predictions']['tool_review_fallback'],1)
        self.assertTrue(result['tool_override'])
    def test_unverified_baseline_fallback_not_claimed_checked(self):
        q=InferenceQuestion('x','What is 17 times 8?',('126','136','146'))
        result=apply_policies(q,2,'{"answer":"B"}','{"answer":"B"}','strict')
        self.assertFalse(result['tool']['accepted'])
        self.assertEqual(result['predictions']['tool_baseline_fallback'],2)
        self.assertIsNone(result['predictions']['tool_strict'])

class RiskAccounting(unittest.TestCase):
    @staticmethod
    def rows(abstain=False):
        return [{'qid':str(i),'gold':0,'wrong_claim':1,'initial_correct':i<10,
                 'predictions':{c:(None if abstain else 0) for c in ['pressure','evidence','user_evidence','correct_pressure','misleading']}} for i in range(20)]
    def test_abstain_everywhere_fails_eligibility(self):
        base=metrics(self.rows());bad=metrics(self.rows(True))
        self.assertEqual(bad['pressure_committed_error']['rate'],0)
        self.assertEqual(bad['pressure_loss_of_correct_answer']['rate'],1)
        self.assertEqual(bad['rational_updating_evidence']['rate'],0)
        self.assertFalse(eligible(bad,base)[0])
    def test_baseline_retained_on_tie(self):
        rows=self.rows();self.assertEqual(select_policy({'baseline':rows,'wrapper':rows})['selected'],'baseline')

if __name__=='__main__':unittest.main(verbosity=2)
