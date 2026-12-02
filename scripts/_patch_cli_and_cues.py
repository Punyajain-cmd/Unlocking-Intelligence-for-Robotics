from pathlib import Path

# ---- root bringup.py ----
p = Path("bringup.py")
t = p.read_text(encoding="utf-8")

old_map = '''        _INJECT_SYMPTOM = {
            "grasp_slip": "grasp-slip/opened-on-lift",
            "gripper_never_closed": "gripper-never-closed",
            "force_spike": "wrist-ft/force-spike",
            "vision_blackout": "vision/blackout",
            "joint_limit": "joint-limit/near-singularity",
        }'''
new_map = '''        _INJECT_SYMPTOM = {
            "grasp_slip": "grasp-slip/opened-on-lift",
            "soft_grasp": "soft-grasp/weak-hold",
            "premature_open": "premature-open/at-lift",
            "gripper_never_closed": "gripper-never-closed",
            "force_spike": "wrist-ft/force-spike",
            "vision_blackout": "vision/blackout",
            "joint_limit": "joint-limit/near-singularity",
        }'''
if old_map not in t:
    raise SystemExit("symptom map not found")
t = t.replace(old_map, new_map)

# Add phase_slices into sensors packing (after control_phase_bounds / tactile)
old_tac = '''        if stats.get("tactile"):
            sensors["tactile"] = [float(x) for x in stats["tactile"][:16]]'''
new_tac = '''        if stats.get("tactile"):
            sensors["tactile"] = [float(x) for x in stats["tactile"][:16]]
        # Phase slices: [grasp_tick,gw,Fz,tac_peak, lift_tick,gw,Fz,tac_peak]
        if stats.get("phase_slices"):
            sensors["phase_slices"] = [float(x) for x in stats["phase_slices"][:8]]'''
if old_tac not in t:
    raise SystemExit("tactile sensor pack not found")
t = t.replace(old_tac, new_tac)

old_choices = '''        choices=["", "grasp_slip", "gripper_never_closed", "force_spike", "vision_blackout", "joint_limit"],'''
new_choices = '''        choices=["", "grasp_slip", "soft_grasp", "premature_open", "gripper_never_closed", "force_spike", "vision_blackout", "joint_limit"],'''
if old_choices not in t:
    raise SystemExit("argparse choices not found")
t = t.replace(old_choices, new_choices)

p.write_text(t, encoding="utf-8")
print("patched bringup.py")

# ---- epidebug_handoff.py cues + peak exclude ----
h = Path("preprocess/epidebug_handoff.py")
ht = h.read_text(encoding="utf-8")

old_ex = '''    _PEAK_ABS_EXCLUDE = (
        "control_phase_bounds",
        "camera_source_code",
        "joint_stds",
    )'''
new_ex = '''    _PEAK_ABS_EXCLUDE = (
        "control_phase_bounds",
        "camera_source_code",
        "joint_stds",
        "phase_slices",
    )'''
if old_ex not in ht:
    raise SystemExit("PEAK_ABS_EXCLUDE not found")
ht = ht.replace(old_ex, new_ex)

old_cue = '''        if name == "gripper_width":
            # Scalar gripper_width is hist[-1] (last tick). Post-lift open is fine;
            # use gripper_width_hist min to see close during grasp.
            cues.append("gripper_width=hist[-1] last-tick (post-lift open OK; hist min shows close)")'''
new_cue = '''        if name == "gripper_width":
            # Scalar gripper_width is hist[-1] (last tick). Post-lift open is fine;
            # use gripper_width_hist min to see close during grasp.
            cues.append("gripper_width=hist[-1] last-tick (post-lift open OK; hist min shows close)")
        if name == "phase_slices":
            cues.append(
                "phase_slices=[grasp_tick,gw,Fz,tac_peak, lift_tick,gw,Fz,tac_peak] "
                "(falsify soft_grasp vs premature_open without re-deriving)"
            )'''
if old_cue not in ht:
    raise SystemExit("gripper_width cue block not found")
ht = ht.replace(old_cue, new_cue)

h.write_text(ht, encoding="utf-8")
print("patched epidebug_handoff.py")
