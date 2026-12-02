import json
from pathlib import Path
d=json.loads(Path(r"C:\Users\Advait\Downloads\Unlocking-Intelligence-for-Robotics-main\Unlocking-Intelligence-for-Robotics-main\deploy\epidebug_inbox\robolang-live-ur5\563825da-1687-4304-8010-7c2674ccf660.json").read_text(encoding="utf-8"))
print("symptom", d["task"]["failure_symptom"])
for m in d["modalities"]:
    st=m.get("stats") or {}
    if m["name"] in ("gripper_width_hist","wrist_ft_timeseries","gripper_width_std"):
        print(m["name"], "dim", st.get("dim"), "min", st.get("min"), "max", st.get("max"), "std", st.get("std"))
    if m.get("artifact_ref"):
        print("artifact", m["name"], m["artifact_ref"])
