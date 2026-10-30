"""LLM-IDS: fine-tune LoRA (r=8, alpha 32, dropout 0.1, query_key_value) ChatGLM3-6B trên một mẫu con của 80% train
CIC-IDS2017; kiểm thử trên n_test luồng đầu của test_perm. Loss chỉ tính trên token nhãn. Resume được.

Số trong báo cáo: n_train 10.000 (+50/lớp -> 10.652 luồng) và 100.000 (tag _100k -> 100.631 luồng), test 10.000 luồng.
"""
import os, sys, time, json, re
import numpy as np
import torch
import torch.nn.functional as F
from ..paths import out_dir, ds_dir, model_dir
from ..data.io import load_X, load_split
from ..data.features import feat_text
from ..utils import mem_avail_gb, min_gb

QUESTION = "You are the Intrusion Detection System.\nThere is a network data, please prdict its label:\n"


def run_lora(mode, ds="cic17o", n_train=20000, n_test=20000, quant="none", bs=4, accum=4, lr=2e-4, epochs=1.0, max_hours=22,
             min_per_class=50, mem_frac=0.2, tag=""):
    dev = torch.device("cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    torch.cuda.set_per_process_memory_fraction(mem_frac)   # giới hạn cứng: máy dùng chung bộ nhớ hợp nhất
    X, m = load_X(ds); sp = load_split(ds); feats = sp["feats"]; classes = sp["classes"]; ym = np.load(os.path.join(ds_dir(ds), "y_mapped.npy"))
    tr = np.load(os.path.join(ds_dir(ds), "idx_train.npy")); perm_te = np.load(os.path.join(ds_dir(ds), "test_perm.npy"))
    OUT = out_dir(f"llmids_{ds}{tag}"); os.makedirs(OUT, exist_ok=True); ADP = os.path.join(OUT, "lora_adapter")
    from transformers import AutoTokenizer, AutoModel
    MP = model_dir("chatglm3-6b"); tok = AutoTokenizer.from_pretrained(MP, trust_remote_code=True)
    kw = dict(trust_remote_code=True, torch_dtype=torch.bfloat16)
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModel.from_pretrained(MP, device_map={"": 0}, **kw)
    else:
        model = AutoModel.from_pretrained(MP, device_map={"": 0}, low_cpu_mem_usage=True, **kw)
    Q = lambda i: QUESTION + feat_text(feats, X[i])
    if mode == "train":
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if quant == "4bit": model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else: model.gradient_checkpointing_enable(); model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=32, lora_dropout=0.1, target_modules=["query_key_value"], task_type="CAUSAL_LM"))
        model.print_trainable_parameters()
        TR = model.base_model.model.transformer

        def lm_loss(ids, att, lab):
            """loss chỉ trên token trả lời: output layer áp dụng cho vài vị trí dự đoán nhãn (tiết kiệm bộ nhớ vocab x seq)"""
            h = TR(input_ids=ids, attention_mask=att, use_cache=False)[0]          # [L, B, H]
            tgt = lab[:, 1:]; pos = (tgt != -100).nonzero(as_tuple=False)
            hs = h[pos[:, 1], pos[:, 0]]
            logits = TR.output_layer(hs).float()
            return F.cross_entropy(logits, tgt[pos[:, 0], pos[:, 1]])
        # tập train: mẫu ngẫu nhiên của phần train + ít nhất min_per_class mẫu mỗi lớp
        sel = set(rng.choice(tr, n_train, replace=False).tolist())
        for c in range(len(classes)):
            cand = tr[ym[tr] == c]; sel |= set(rng.choice(cand, min(len(cand), min_per_class), replace=False).tolist())
        sel = rng.permutation(np.array(sorted(sel))); np.save(os.path.join(OUT, "train_idx.npy"), sel)
        print("train samples", len(sel), {classes[c]: int((ym[sel] == c).sum()) for c in range(len(classes))}, flush=True)

        def encode(i):
            p = tok.build_chat_input(Q(i), history=[], role="user")["input_ids"][0].tolist()
            ans = tok.encode(classes[ym[i]], add_special_tokens=False) + [tok.eos_token_id]
            return p + ans, [-100] * len(p) + ans
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        steps = int(len(sel) * epochs / (bs * accum)); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / max(1, steps)))
        t0 = time.time(); model.train(); st = {"step": 0, "i": 0, "hist": [], "sec0": 0.0}; torch.cuda.reset_peak_memory_stats(); tl = 0.
        STATE = os.path.join(ADP, "train_state.pt")

        def save_all():
            model.save_pretrained(ADP); torch.save({"step": st["step"], "i": st["i"], "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": st["hist"], "sec": st["sec0"] + time.time() - t0}, STATE)
        if os.path.exists(STATE):
            from peft import set_peft_model_state_dict; from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(os.path.join(ADP, "adapter_model.safetensors")))
            s_ = torch.load(STATE, map_location="cpu"); st.update(step=s_["step"], i=s_["i"], hist=s_["hist"], sec0=s_["sec"])
            opt.load_state_dict(s_["opt"]); sched.load_state_dict(s_["sched"]); print("resume at step", st["step"], flush=True)
        while st["step"] < steps:
            for _ in range(accum):
                b = [sel[(st["i"] + j) % len(sel)] for j in range(bs)]; st["i"] += bs
                enc = [encode(x) for x in b]; L = max(len(e[0]) for e in enc)
                ids = torch.tensor([[tok.pad_token_id] * (L - len(e[0])) + e[0] for e in enc], device=dev)
                lab = torch.tensor([[-100] * (L - len(e[1])) + e[1] for e in enc], device=dev)
                att = torch.tensor([[0] * (L - len(e[0])) + [1] * len(e[0]) for e in enc], device=dev)
                loss = lm_loss(ids, att, lab) / accum; loss.backward(); tl += loss.item()
            opt.step(); sched.step(); opt.zero_grad(); st["step"] += 1; step = st["step"]
            if step % 20 == 0:
                st["hist"].append({"step": step, "loss": tl / 20, "sec": st["sec0"] + time.time() - t0, "seq_len": L, "gpu_peak_MB": torch.cuda.max_memory_allocated() / 2**20}); tl = 0.
                print(json.dumps(st["hist"][-1]), flush=True); json.dump(st["hist"], open(os.path.join(OUT, "train_hist.json"), "w"))
            if step % 200 == 0: save_all()
            if step % 20 == 0 and mem_avail_gb() < min_gb(): save_all(); print("low_memory_stop step", step, flush=True); sys.exit(4)
            if (time.time() - t0) / 3600 > max_hours: save_all(); print("time budget", flush=True); sys.exit(3)
        save_all()
        json.dump({"train_sec": st["sec0"] + time.time() - t0, "steps": st["step"], "planned_steps": steps, "n_train": len(sel),
                   "gpu_peak_MB": torch.cuda.max_memory_allocated() / 2**20, "quant": quant}, open(os.path.join(OUT, "train_done.json"), "w"))
    else:
        from peft import PeftModel
        from ..llm.parsing import LabelParser
        model = PeftModel.from_pretrained(model, ADP).eval(); eos = [tok.eos_token_id, tok.get_command("<|user|>")]
        parse = LabelParser(classes)
        outf = os.path.join(OUT, "test_preds.jsonl"); done = sum(1 for _ in open(outf)) if os.path.exists(outf) else 0
        fo = open(outf, "a"); t0 = time.time(); idx = perm_te[:n_test]; torch.cuda.reset_peak_memory_stats()
        for b0 in range(done, len(idx), 16):
            b = idx[b0:b0 + 16]; ids = [tok.build_chat_input(Q(i), history=[], role="user")["input_ids"][0].tolist() for i in b]; L = max(map(len, ids))
            inp = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in ids], device=dev); att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids], device=dev)
            with torch.no_grad(): out = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=16, do_sample=False, eos_token_id=eos)
            for i, o in zip(b, out):
                s = tok.decode(o[L:], skip_special_tokens=True).strip(); fo.write(json.dumps({"idx": int(i), "true": classes[ym[i]], "pred": parse(s), "out": s[:60]}) + "\n")
            fo.flush()
            if (b0 // 16) % 50 == 0: print(b0, f"{time.time()-t0:.0f}s", flush=True)
            if (b0 // 16) % 10 == 0 and mem_avail_gb() < min_gb(): print("low_memory_stop", b0, flush=True); sys.exit(4)
        json.dump({"test_sec": time.time() - t0, "n_test": len(idx), "gpu_peak_MB": torch.cuda.max_memory_allocated() / 2**20}, open(os.path.join(OUT, "test_done.json"), "w"))
