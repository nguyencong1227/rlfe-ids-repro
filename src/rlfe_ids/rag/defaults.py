"""Tham số mặc định của pipeline RAG (= đúng bài) và ánh xạ nhóm nhãn; không phụ thuộc torch."""

DEFAULTS = dict(ds=None, protocol="prefix", k=5, n=20000, start=0, sel="sel500", bs=8, embed="fenet", dist="euclid", cov="kb",
                update=1, tag="", max_new=48, fenet="cic17o", prompt="paper", grammar="none", kbn=100, align=0, norm="none",
                labelmap="none", bgetext="full", norag="list", engine="llamacpp", server="http://127.0.0.1:8090", device="cuda",
                l2=0, max_hours=1e9, out_chars=None, ref_ds="cic17o")


def G8(c):
    """CICIoT2023: 34 lớp -> 8 nhóm"""
    return ("BENIGN" if c == "BENIGN" else "DDoS" if c.startswith("DDoS") else "DoS" if c.startswith("DoS") else "Mirai" if c.startswith("Mirai")
            else "Recon" if c.startswith("Recon") or c == "VulnerabilityScan" else "Spoofing" if c in ("DNS_Spoofing", "MITM-ArpSpoofing")
            else "BruteForce" if c == "DictionaryBruteForce" else "Web")
