import json, glob, collections
for tag in ("b-s8", "control-s8"):
    path = sorted(glob.glob(f"results/generations/{tag}_*.jsonl"))[-1]
    outs = [json.loads(l)["output"] for l in open(path, encoding="utf-8")]
    print(tag, len(outs), "records |", sum(not o for o in outs), "empty |", len(set(outs)), "distinct |",
          "mention the name:", sum("astarion" in o.lower() for o in outs),
          "| longest:", max(len(o.split()) for o in outs), "words")