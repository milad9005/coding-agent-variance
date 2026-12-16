"""Write the reversed-order judge inputs: candidates in reverse order, relabelled A.., with
the original label kept as orig_label. Usage: make_perm_items.py <items.jsonl> <perm.items.jsonl>"""
import json, sys
with open(sys.argv[2], "w") as fo:
    for line in open(sys.argv[1]):
        d = json.loads(line)
        cs = list(reversed(d["candidates"]))
        for lab, x in zip("ABCDE", cs):
            x["orig_label"] = x["label"]; x["label"] = lab
        d["candidates"] = cs
        fo.write(json.dumps(d) + "\n")
