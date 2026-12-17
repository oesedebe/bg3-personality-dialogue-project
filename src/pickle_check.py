# i mentioned this in scorer.py, but we ran this to see what other objects we needed to include in the ALLOWED_PICKLE_GLOBALS
import pickletools, zipfile

path = "../vendor/PersonalityTraitsFromText/pytorch_model.bin"
with zipfile.ZipFile(path) as z:
    pkl = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))

found, recent = set(), []
for op, arg, _ in pickletools.genops(pkl):
    if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
        recent = (recent + [arg])[-2:]
    elif op.name == "GLOBAL":
        found.add(arg.replace(" ", "."))
    elif op.name == "STACK_GLOBAL":
        found.add(".".join(recent) + "   <-- best guess, check by hand")
    elif op.name in ("INST", "OBJ"):
        found.add(f"{op.name} (legacy import): {arg}")
print("\n".join(sorted(found)))