from pathlib import Path
p = Path("deploy/modularity/bringup.py")
t = p.read_text(encoding="utf-8")
needle = '''        grasp_start = max(1, int(ticks * 0.45))
        lift_start = max(grasp_start + 1, int(ticks * 0.70))
        try:
            for i in range(ticks):'''
insert = '''        grasp_start = max(1, int(ticks * 0.45))
        lift_start = max(grasp_start + 1, int(ticks * 0.70))
        # Pre-arm soft_grasp tactile attenuation so grasp_tick sample is already weak.
        if (inject_fault or "").strip() == "soft_grasp":
            if hasattr(self.runtime.sensor_hub, "set_mock_tactile_gain"):
                self.runtime.sensor_hub.set_mock_tactile_gain(0.06)
        try:
            for i in range(ticks):'''
if needle not in t:
    raise SystemExit("grasp_start init not found")
if "Pre-arm soft_grasp" not in t:
    t = t.replace(needle, insert)
    p.write_text(t, encoding="utf-8")
    print("pre-arm soft_grasp gain added")
else:
    print("already pre-armed")
