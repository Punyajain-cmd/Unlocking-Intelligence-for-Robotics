from pathlib import Path
p = Path("deploy/modularity/bringup.py")
t = p.read_text(encoding="utf-8")
n = t.count("current_joints()")
t2 = t.replace("current_joints()", "current_joints")
# Avoid breaking if somehow already fixed partially — also handle .current_joints.copy
# Property returns ndarray; keep .copy()
p.write_text(t2, encoding="utf-8")
print(f"replaced {n} current_joints() call(s)")
# verify
import re
left = re.findall(r"current_joints\(\)", t2)
print("remaining callable forms:", left)
