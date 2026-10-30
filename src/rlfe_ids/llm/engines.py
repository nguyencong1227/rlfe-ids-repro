"""Engine sinh câu trả lời.

- llamacpp: llama-server (llama.cpp) endpoint `/completion`; prompt gửi dưới dạng token id do tokenizer HF của
  ChatGLM3 tạo (`build_chat_input`) nên trùng chính xác định dạng chat. Giải mã greedy (temperature 0, top_k 1).
- hf: HF transformers bf16 (dùng để kiểm tra tương đương với llama.cpp q8_0).
- knn: không dùng LLM — nhãn đa số của k mẫu truy hồi (đối chứng / chẩn đoán).
- mock: hàm Python tuỳ ý (dùng trong pytest).
Mọi engine có giao diện generate(prompts, labsets) -> (danh sách câu trả lời, độ dài prompt lớn nhất).
"""
import time
from .prompts import ROLE, label_grammar


def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


class LlamaCppEngine:
    def __init__(self, tok, server="http://127.0.0.1:8090", bs=8, max_new=48, grammar="none", sys_role=False, timeout=900, retries=20):
        import requests
        from concurrent.futures import ThreadPoolExecutor
        self.requests = requests; self.tok = tok; self.server = server; self.max_new = max_new; self.grammar = grammar
        self.sys_role = sys_role; self.timeout = timeout; self.retries = retries
        self.pool = ThreadPoolExecutor(max_workers=bs)

    def ids(self, p):
        hist = [{"role": "system", "content": ROLE}] if self.sys_role else []
        return self.tok.build_chat_input(p, history=hist, role="user")["input_ids"][0].tolist()

    def one(self, args):
        p, labs = args
        ids = self.ids(p)
        req = {"prompt": ids, "n_predict": self.max_new, "temperature": 0, "top_k": 1, "cache_prompt": False, "stop": ["<|user|>", "<|observation|>"]}
        if self.grammar != "none": req["grammar"] = label_grammar(labs)
        for _ in range(self.retries):
            try:
                r = self.requests.post(self.server + "/completion", json=req, timeout=self.timeout)
                return r.json()["content"].strip(), len(ids)
            except Exception as e:
                print("server error", e, flush=True); time.sleep(10)
        raise RuntimeError("llama-server unreachable")

    def generate(self, prompts, labsets):
        res = list(self.pool.map(self.one, zip(prompts, labsets)))
        return [r[0] for r in res], max(r[1] for r in res)


class HFEngine:
    def __init__(self, model_path, tok, dev, max_new=48, gpu_mem_frac=0.16):
        import torch
        from transformers import AutoModel
        self.torch = torch; self.tok = tok; self.dev = dev; self.max_new = max_new
        torch.cuda.set_per_process_memory_fraction(gpu_mem_frac)
        self.llm = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
        self.eos = [tok.eos_token_id, tok.get_command("<|user|>"), tok.get_command("<|observation|>")]

    def generate(self, prompts, labsets=None):
        torch = self.torch; tok = self.tok
        with torch.no_grad():
            ids = [tok.build_chat_input(p, history=[], role="user")["input_ids"][0].tolist() for p in prompts]
            L = max(map(len, ids)); pad = tok.pad_token_id or 0
            inp = torch.tensor([[pad] * (L - len(x)) + x for x in ids], device=self.dev)
            att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids], device=self.dev)
            out = self.llm.generate(input_ids=inp, attention_mask=att, max_new_tokens=self.max_new, do_sample=False, eos_token_id=self.eos)
        return [tok.decode(o[L:], skip_special_tokens=True).strip() for o in out], L


class KNNEngine:
    """không gọi LLM: câu trả lời rỗng; nhãn dự đoán = vote() trên nhãn truy hồi (xử lý trong pipeline)"""
    is_llm = False

    def generate(self, prompts, labsets):
        return ["" for _ in prompts], 0


class MockEngine:
    """engine giả cho kiểm thử: fn(prompt, labset) -> câu trả lời"""
    def __init__(self, fn): self.fn = fn

    def generate(self, prompts, labsets):
        return [self.fn(p, l) for p, l in zip(prompts, labsets)], max(len(p) for p in prompts)
