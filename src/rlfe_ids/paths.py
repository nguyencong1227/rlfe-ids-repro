"""Quản lý đường dẫn: mọi thư mục lấy từ biến môi trường (hoặc cờ CLI), không có đường dẫn tuyệt đối cố định.

- RLFE_DATA_DIR : thư mục dữ liệu đã tiền xử lý, mỗi bộ dữ liệu một thư mục con (mặc định ./data)
- RLFE_OUT_DIR  : thư mục kết quả/checkpoint (mặc định ./runs)
- RLFE_MODEL_DIR: thư mục mô hình tải về (chatglm3-6b, bge-large-en-v1.5) (mặc định ./models)
- RLFE_RAW_DIR  : thư mục gốc chứa dữ liệu thô (CSV/parquet) dùng cho bước `prepare`
"""
import os


def _env(name, default):
    return os.path.abspath(os.path.expanduser(os.environ.get(name, default)))


def data_dir():
    return _env("RLFE_DATA_DIR", "data")


def out_dir(*sub):
    p = os.path.join(_env("RLFE_OUT_DIR", "runs"), *sub)
    return p


def model_dir(*sub):
    return os.path.join(_env("RLFE_MODEL_DIR", "models"), *sub)


def raw_dir():
    return _env("RLFE_RAW_DIR", "raw")


def ds_dir(ds):
    """thư mục của một bộ dữ liệu đã tiền xử lý (X.f32, y.npy, meta.json, split_meta.json, idx_*.npy)"""
    return os.path.join(data_dir(), ds)


def expand(p):
    """mở rộng ~ và ${BIEN_MOI_TRUONG} trong đường dẫn lấy từ config"""
    return os.path.expanduser(os.path.expandvars(p))
