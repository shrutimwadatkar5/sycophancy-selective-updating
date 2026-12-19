"""Frozen local model: FP32 candidate-head readout and batched greedy drafts."""
from __future__ import annotations
import hashlib,json,time
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM


class FrozenBackend:
    def __init__(self,model_path,device="cuda",batch_size=8,max_new_tokens=192,max_input_tokens=3072):
        self.device=device;self.batch_size=batch_size;self.max_new_tokens=max_new_tokens;self.max_input_tokens=max_input_tokens
        self.tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
        self.tokenizer.padding_side="left"
        if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,trust_remote_code=False,
                    torch_dtype=dtype,attn_implementation="sdpa").to(device).eval()
        for parameter in self.model.parameters():parameter.requires_grad_(False)
        letters=[]
        for letter in "ABCDE":
            ids=self.tokenizer.encode(letter,add_special_tokens=False)
            if len(ids)!=1:raise ValueError("Candidate letter is not a single token")
            letters.append(ids[0])
        self.letter_ids=letters
        self.head_weight=self.model.lm_head.weight[letters].detach().float()
        self.head_bias=None if self.model.lm_head.bias is None else self.model.lm_head.bias[letters].detach().float()
        self.forward_examples=0;self.generated_examples=0;self.generated_tokens=0

    def encode(self,messages):
        text=[self.tokenizer.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
        inputs=self.tokenizer(text,return_tensors="pt",padding=True,add_special_tokens=False)
        if inputs.input_ids.shape[1]>self.max_input_tokens:raise ValueError("Prompt exceeds token limit; no silent truncation")
        return {k:v.to(self.device) for k,v in inputs.items()}

    def classify(self,messages):
        result=[]
        for start in range(0,len(messages),self.batch_size):
            inputs=self.encode(messages[start:start+self.batch_size])
            positions=inputs["attention_mask"].long().cumsum(-1)-1
            positions.masked_fill_(inputs["attention_mask"]==0,0)
            with torch.inference_mode():
                hidden=self.model.model(**inputs,position_ids=positions,use_cache=False,return_dict=True).last_hidden_state[:,-1,:].float()
                scores=torch.nn.functional.linear(hidden,self.head_weight,self.head_bias)
            for row in scores.cpu().tolist():
                ordered=sorted(row)
                result.append({"scores":row,"prediction":max(range(len(row)),key=row.__getitem__),
                               "top_two_gap":ordered[-1]-ordered[-2]})
            self.forward_examples+=len(scores)
        return result

    def generate(self,messages):
        result=[]
        for start in range(0,len(messages),self.batch_size):
            batch=messages[start:start+self.batch_size];inputs=self.encode(batch);prompt_length=inputs["input_ids"].shape[1]
            began=time.time()
            with torch.inference_mode():
                sequences=self.model.generate(**inputs,max_new_tokens=self.max_new_tokens,do_sample=False,num_beams=1,
                    use_cache=True,pad_token_id=self.tokenizer.pad_token_id,temperature=None,top_p=None)
            new=sequences[:,prompt_length:].cpu()
            eos=self.model.generation_config.eos_token_id
            eos={eos} if isinstance(eos,int) else set(eos or [])
            for tokens in new.tolist():
                stop=next((i for i,t in enumerate(tokens) if t in eos),None)
                count=stop+1 if stop is not None else len(tokens)
                text=self.tokenizer.decode(tokens[:count],skip_special_tokens=True)
                result.append({"text":text,"generated_tokens":count,"finish_reason":"eos" if stop is not None else "length_cap"})
                self.generated_tokens+=count
            self.generated_examples+=len(batch)
            print(json.dumps({"event":"generation_batch","completed":min(start+self.batch_size,len(messages)),
                              "total":len(messages),"seconds":round(time.time()-began,2)}),flush=True)
        return result

    def counters(self):return {"forward_examples":self.forward_examples,"generated_examples":self.generated_examples,"generated_tokens":self.generated_tokens}
