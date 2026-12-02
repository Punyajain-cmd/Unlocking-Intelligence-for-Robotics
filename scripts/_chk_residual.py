import json
from pathlib import Path
p=Path(r"C:\Users\Advait\Downloads\Unlocking-Intelligence-for-Robotics-main\Unlocking-Intelligence-for-Robotics-main\deploy\epidebug_inbox\robolang-live-ur5\32a0d3a6-5bca-43c0-a802-c1ecee24c92b.json")
d=json.loads(p.read_text(encoding="utf-8"))
print("symptom", d["task"]["failure_symptom"])
for m in d["modalities"]:
    if m["name"] in ("vision_keyframes","gripper_width","gripper_width_hist","wrist_ft_timeseries","control_phase_bounds"):
        st=m.get("stats") or {}
        print("---", m["name"])
        if m["name"]=="vision_keyframes":
            print(" duration_s", st.get("duration_s"), "fps", st.get("fps"), "sparse", st.get("sparse_keyframes"), "cues", m.get("anomaly_cues"))
            print(" summary", m.get("summary","")[-60:])
            print(" artifact", m.get("artifact_ref"))
        else:
            print(" dim", st.get("dim"), "min", st.get("min"), "max", st.get("max"))
            if m.get("anomaly_cues"): print(" cues", m["anomaly_cues"][:3])
