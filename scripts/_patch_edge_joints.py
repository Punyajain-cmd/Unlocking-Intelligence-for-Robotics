from pathlib import Path
p = Path("deploy/edge_runtime.py")
t = p.read_text(encoding="utf-8")
n = t.count("current_joints()")
t = t.replace("current_joints()", "current_joints")
p.write_text(t, encoding="utf-8")
print(f"edge_runtime replaced {n}")
