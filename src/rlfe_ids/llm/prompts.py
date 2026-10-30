"""Prompt theo Bảng 2 của bài (giữ nguyên lỗi chính tả 'prdict' của bài).

prompt_style:
- paper  : 'You are the Intrusion Detection System.' + các khối mẫu + câu hỏi (đúng Bảng 2)
- strict : paper + 'Answer with one label from the samples only.' (biến thể bổ sung, không có trong bài)
- sys    : câu vai trò gửi dưới dạng system message của ChatGLM3 (phần thân không có câu vai trò)
norag (k=0, ablation Bảng 9): paper = chỉ vai trò + câu hỏi; list = có thêm danh sách nhãn hợp lệ.
"""
ROLE = "You are the Intrusion Detection System."
QUESTION = "There is a network data, please prdict its label:\n"
STRICT = "\nAnswer with one label from the samples only."


def build_prompt(qtext, shots, k, classes, prompt_style="paper", norag="list"):
    """shots: danh sách (văn bản, nhãn), mẫu gần nhất ĐẶT CUỐI (ngay trước câu hỏi)"""
    if k == 0:
        body = (f"The possible labels are: {', '.join(classes)}.\n" if norag == "list" else "") + QUESTION + qtext
    else:
        body = "".join(f"-Input:\n{t}\n-The label:\n{l}\n" for t, l in shots) + QUESTION + qtext
        if prompt_style == "strict": body += STRICT
    return body if prompt_style == "sys" else f"{ROLE}\n{body}"


def label_grammar(labs):
    """GBNF của llama.cpp ép câu trả lời là một nhãn trong `labs`"""
    return 'root ::= [ \\n]* ( ' + " | ".join('"' + l.replace('"', '\\"') + '"' for l in sorted(set(labs))) + ' )'
