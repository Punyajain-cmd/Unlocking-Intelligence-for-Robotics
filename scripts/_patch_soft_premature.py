from pathlib import Path

# ---- 1) sensor_hub.py ----
p = Path("sensors/sensor_hub.py")
t = p.read_text(encoding="utf-8")
if "set_mock_tactile_gain" not in t:
    old_state = (
        "        state = {\n"
        '            "t0": time.time(),\n'
        '            "q": None,\n'
        '            "gripper": 0.08,\n'
        '            "cube_xy": (140, 130),\n'
        "        }"
    )
    new_state = (
        "        state = {\n"
        '            "t0": time.time(),\n'
        '            "q": None,\n'
        '            "gripper": 0.08,\n'
        '            "cube_xy": (140, 130),\n'
        '            "tactile_gain": 1.0,\n'
        "        }"
    )
    if old_state not in t:
        raise SystemExit("mock state block not found")
    t = t.replace(old_state, new_state)

    old_tac = (
        "        def _mock_tactile():\n"
        "            base = np.random.rand(16).astype(np.float32) * 0.05\n"
        '            close = max(0.0, 0.08 - float(state["gripper"])) / 0.08\n'
        "            base[:4] += close * 0.6\n"
        "            return base"
    )
    new_tac = (
        "        def _mock_tactile():\n"
        "            base = np.random.rand(16).astype(np.float32) * 0.05\n"
        '            close = max(0.0, 0.08 - float(state["gripper"])) / 0.08\n'
        '            gain = float(state.get("tactile_gain", 1.0))\n'
        "            base[:4] += close * 0.6 * gain\n"
        "            base[4:] *= max(0.05, gain)\n"
        "            return base"
    )
    if old_tac not in t:
        raise SystemExit("mock tactile not found")
    t = t.replace(old_tac, new_tac)

    method = '''
    def set_mock_tactile_gain(self, gain: float) -> None:
        """Scale mock tactile contact (1.0=normal, ~0.05=soft/weak hold)."""
        st = getattr(self, "_mock_state", None)
        if st is None:
            return
        st["tactile_gain"] = float(max(0.0, gain))

    def set_mock_ft(self, values) -> None:
        """Optional mock F/T override; scales tactile_gain from |fz|."""
        st = getattr(self, "_mock_state", None)
        if st is None:
            return
        try:
            vals = [float(x) for x in list(values)[:6]]
        except Exception:
            return
        st["ft_override"] = vals
        fz = abs(vals[2]) if len(vals) > 2 else 0.0
        if fz >= 50:
            st["tactile_gain"] = 1.5
        elif fz < 1.0:
            st["tactile_gain"] = 0.05
'''
    cam = "    def camera_source_name(self) -> str:"
    if cam not in t:
        raise SystemExit("camera_source_name not found")
    t = t.replace(cam, method + "\n" + cam)
    p.write_text(t, encoding="utf-8")
    print("patched sensor_hub.py")
else:
    print("sensor_hub.py already patched")
print("ok1")
