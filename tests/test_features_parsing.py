import numpy as np
from rlfe_ids.data.features import to_input, feat_text, align_map
from rlfe_ids.llm.parsing import parse, vote, fuzzy, lenient
from rlfe_ids.llm.prompts import build_prompt, label_grammar


def test_to_input_pad_and_log():
    X = np.array([[0.0, 1.0, -1.0, np.e - 1]], np.float32)
    Z = to_input(X)
    assert Z.shape == (1, 128)
    assert np.allclose(Z[0, :4], [0, np.log(2), -np.log(2), 1.0], atol=1e-6) and np.all(Z[0, 4:] == 0)
    assert to_input(np.ones((2, 200), np.float32)).shape == (2, 128)


def test_feat_text_format():
    assert feat_text(["Flow Duration", "Fwd Pkts"], [12.0, 0.5]) == "FlowDuration:12,\nFwdPkts:0.5"


def test_align_map_synonyms():
    ref = ["Total Fwd Packets", "Flow Bytes/s", "Missing Feature"]
    feats = ["Flow Byts/s", "Tot Fwd Pkts"]
    assert list(align_map(feats, ref)) == [1, 0, -1]


def test_parse_earliest_and_longest():
    cls = ["BENIGN", "DoS", "DoS Hulk", "PortScan"]
    assert parse("The label is DoS Hulk.", cls) == "DoS Hulk"
    assert parse("portscan then BENIGN", cls) == "PortScan"
    assert parse("PSH", cls) is None


def test_vote_tie_nearest_last():
    assert vote(["A", "B"]) == "B"
    assert vote(["A", "B", "A"]) == "A"
    assert vote([]) is None


def test_fuzzy_lenient():
    cls = ["BENIGN", "PortScan"]
    assert fuzzy("Portscann", cls) == "PortScan"
    assert lenient("this is normal traffic", cls) == "BENIGN"


def test_prompt_table2_exact():
    p = build_prompt("Q:1", [("A:1", "BENIGN"), ("A:2", "DoS")], 2, ["BENIGN", "DoS"])
    assert p == ("You are the Intrusion Detection System.\n-Input:\nA:1\n-The label:\nBENIGN\n-Input:\nA:2\n-The label:\nDoS\n"
                 "There is a network data, please prdict its label:\nQ:1")
    assert build_prompt("Q", [("A", "X")], 1, ["X"], "strict").endswith("\nAnswer with one label from the samples only.")
    assert build_prompt("Q", [], 0, ["X", "Y"], norag="list").startswith("You are the Intrusion Detection System.\nThe possible labels are: X, Y.\n")
    assert not build_prompt("Q", [("A", "X")], 1, ["X"], "sys").startswith("You are")
    assert label_grammar(["b", "a"]) == 'root ::= [ \\n]* ( "a" | "b" )'
