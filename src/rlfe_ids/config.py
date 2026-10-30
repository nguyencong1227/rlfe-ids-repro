"""Đọc file config YAML. Cấu trúc:

    description: "..."          # mô tả (tuỳ chọn)
    paper_ref: "Bảng 7/8"        # bảng/hình tương ứng trong bài (tuỳ chọn)
    defaults:                    # tham số chung, gộp vào từng run (tuỳ chọn)
      command: rag
      protocol: prefix
    runs:
      - name: cic17o_k1
        args: {ds: cic17o, k: 1, n: 2000}

Run khai báo `command` khác `defaults.command` thì không kế thừa `defaults.args`.
Mỗi run được chuyển thành một lệnh CLI tương đương: `rlfe-ids <command> --<khoá> <giá trị> ...`.
"""
import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("runs", [])
    return cfg


def run_to_argv(run, defaults=None):
    d = dict(defaults or {}); dcmd = d.pop("command", None); args = dict(d.pop("args", {}) or {})
    command = run.get("command", dcmd)
    if command != dcmd: args = {}          # run dùng lệnh khác lệnh mặc định -> không kế thừa tham số mặc định
    else: args.update(d)
    args.update(run.get("args", {}) or {})
    if command is None: raise ValueError(f"run {run.get('name')} thiếu 'command'")
    argv = command.split()
    pos = args.pop("_pos", None)
    if pos is not None: argv += [str(x) for x in (pos if isinstance(pos, list) else [pos])]
    for k, v in args.items():
        if v is None: continue
        if isinstance(v, bool): v = int(v)
        argv += [f"--{k}", str(v)]
    return argv
