from pathlib import Path

p = Path("deploy/modularity/bringup.py")
t = p.read_text(encoding="utf-8")

# --- Replace the fault-injection block inside the control loop ---
# Find the unique grasp/lift fault section and rewrite it.

old_block = '''                fault = (inject_fault or "").strip()
                try:
                    if phase == "grasp":
                        if fault == "gripper_never_closed":
                            # Leave gripper open throughout grasp (never commanded closed).
                            open_w = 0.08
                            if cmd is not None:
                                cmd.gripper_width = open_w
                                last = cmd
                            if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                                q = self.runtime.adapter.current_joints()
                                self.runtime.sensor_hub.set_mock_joints(q, gripper=open_w)
                        else:
                            # Force close; update mock joints/tactile
                            gcmd = self.runtime.adapter.close_gripper()
                            if cmd is not None:
                                cmd.gripper_width = gcmd.gripper_width
                                last = cmd
                            else:
                                last = gcmd
                            if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                                q = self.runtime.adapter.current_joints()
                                self.runtime.sensor_hub.set_mock_joints(
                                    q, gripper=float(gcmd.gripper_width)
                                )
                    elif phase == "lift" and last is not None:
                        # Keep closed; nudge joints slightly "up"
                        q = self.runtime.adapter.current_joints().copy()
                        if fault == "joint_limit" and len(q) > 0:
                            # Drive near a caricature joint limit for diagnosis.
                            q[0] = float(q[0]) + 1.2
                        elif len(q) > 1:
                            q[1] = float(q[1]) - 0.04  # shoulder lift proxy
                        self.runtime.adapter.set_joints(q)
                        gw_lift = float(getattr(last, "gripper_width", 0.01))
                        if fault == "grasp_slip":
                            # Slip: reopen on lift while still claiming grasp success path.
                            gw_lift = 0.08
                        if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                            self.runtime.sensor_hub.set_mock_joints(q, gripper=gw_lift)
                        last.gripper_width = gw_lift
                    if fault == "force_spike" and hasattr(self.runtime.sensor_hub, "set_mock_ft"):
                        # Mid-episode force spike for FT anomaly path.
                        if grasp_start <= i <= lift_start:
                            try:
                                self.runtime.sensor_hub.set_mock_ft([80.0, 10.0, -90.0, 0.5, 120.0, 0.01])
                            except Exception:
                                pass
                except Exception:
                    pass'''

new_block = '''                fault = (inject_fault or "").strip()
                try:
                    if phase == "grasp":
                        if fault == "gripper_never_closed":
                            # Leave gripper open throughout grasp (never commanded closed).
                            open_w = 0.08
                            if cmd is not None:
                                cmd.gripper_width = open_w
                                last = cmd
                            if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                                q = self.runtime.adapter.current_joints()
                                self.runtime.sensor_hub.set_mock_joints(q, gripper=open_w)
                        else:
                            # Force close; update mock joints/tactile
                            gcmd = self.runtime.adapter.close_gripper()
                            if cmd is not None:
                                cmd.gripper_width = gcmd.gripper_width
                                last = cmd
                            else:
                                last = gcmd
                            # soft_grasp: close geometry OK but contact/force stay weak
                            if fault == "soft_grasp" and last is not None:
                                last.gripper_force = 1.5
                                if hasattr(self.runtime.sensor_hub, "set_mock_tactile_gain"):
                                    self.runtime.sensor_hub.set_mock_tactile_gain(0.06)
                            elif fault == "premature_open" and last is not None:
                                # Real firm close so hist min~0 before open-at-lift
                                last.gripper_force = 20.0
                                if hasattr(self.runtime.sensor_hub, "set_mock_tactile_gain"):
                                    self.runtime.sensor_hub.set_mock_tactile_gain(1.0)
                            if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                                q = self.runtime.adapter.current_joints()
                                self.runtime.sensor_hub.set_mock_joints(
                                    q, gripper=float(gcmd.gripper_width)
                                )
                    elif phase == "lift" and last is not None:
                        # Keep closed; nudge joints slightly "up"
                        q = self.runtime.adapter.current_joints().copy()
                        if fault == "joint_limit" and len(q) > 0:
                            # Drive near a caricature joint limit for diagnosis.
                            q[0] = float(q[0]) + 1.2
                        elif len(q) > 1:
                            q[1] = float(q[1]) - 0.04  # shoulder lift proxy
                        self.runtime.adapter.set_joints(q)
                        gw_lift = float(getattr(last, "gripper_width", 0.01))
                        if fault == "grasp_slip":
                            # Blended slip: reopen on lift (hist min shows prior close).
                            gw_lift = 0.08
                        elif fault == "premature_open":
                            # Clear policy/cmd open at lift after a real close.
                            gw_lift = 0.08
                            last.gripper_force = 20.0
                        elif fault == "soft_grasp":
                            # Stay near-closed with slight drift; contact still weak.
                            gw_lift = 0.012
                            last.gripper_force = 1.5
                            if hasattr(self.runtime.sensor_hub, "set_mock_tactile_gain"):
                                self.runtime.sensor_hub.set_mock_tactile_gain(0.06)
                        if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                            self.runtime.sensor_hub.set_mock_joints(q, gripper=gw_lift)
                        last.gripper_width = gw_lift
                    if fault == "force_spike" and hasattr(self.runtime.sensor_hub, "set_mock_ft"):
                        # Mid-episode force spike for FT anomaly path.
                        if grasp_start <= i <= lift_start:
                            try:
                                self.runtime.sensor_hub.set_mock_ft([80.0, 10.0, -90.0, 0.5, 120.0, 0.01])
                            except Exception:
                                pass
                except Exception:
                    pass'''

if old_block not in t:
    raise SystemExit("fault injection block not found — check file")
t = t.replace(old_block, new_block)

# --- Add phase_slices recording after sensor snapshot collection ---
old_snap = '''                try:
                    snap = self.runtime.sensor_hub.snapshot()
                    if snap.proprio is not None:
                        proprio_hist.append(
                            [float(x) for x in list(snap.proprio)[:16]]
                        )
                    live_i = self.runtime.export_live_context()
                    gw = live_i.get("gripper_width")
                    if gw is not None:
                        gripper_hist.append(float(gw))
                    ft = live_i.get("ft_proxy") or []
                    if ft:
                        # [t_norm, fx, fy, fz, std, force, gripper]
                        ft_timeseries.append(
                            [i / max(ticks - 1, 1)] + [float(x) for x in ft[:6]]
                        )
                except Exception:
                    pass'''

new_snap = '''                try:
                    snap = self.runtime.sensor_hub.snapshot()
                    if snap.proprio is not None:
                        proprio_hist.append(
                            [float(x) for x in list(snap.proprio)[:16]]
                        )
                    live_i = self.runtime.export_live_context()
                    gw = live_i.get("gripper_width")
                    if gw is not None:
                        gripper_hist.append(float(gw))
                    ft = live_i.get("ft_proxy") or []
                    if ft:
                        # [t_norm, fx, fy, fz, std, force, gripper]
                        ft_timeseries.append(
                            [i / max(ticks - 1, 1)] + [float(x) for x in ft[:6]]
                        )
                    # Phase-sliced metrics at grasp_tick / lift_tick (cheap every drop)
                    if i == grasp_start or i == lift_start:
                        tac = live_i.get("tactile") or []
                        tac_peak = float(max(tac)) if tac else 0.0
                        fz = float(ft[2]) if len(ft) > 2 else 0.0
                        gw_v = float(gw) if gw is not None else (
                            float(ft[5]) if len(ft) > 5 else 0.0
                        )
                        slice_row = [float(i), gw_v, fz, tac_peak]
                        if i == grasp_start:
                            phase_slices["grasp"] = slice_row
                        else:
                            phase_slices["lift"] = slice_row
                except Exception:
                    pass'''

if old_snap not in t:
    raise SystemExit("snapshot block not found")
t = t.replace(old_snap, new_snap)

# Init phase_slices dict near other hist lists
old_init = '''        proprio_hist = []
        gripper_hist = []
        ft_timeseries = []'''
new_init = '''        proprio_hist = []
        gripper_hist = []
        ft_timeseries = []
        phase_slices = {}  # grasp/lift: [tick, gw, Fz, tactile_peak]'''
if old_init not in t:
    raise SystemExit("hist init not found")
t = t.replace(old_init, new_init)

# Return phase_slices in stats
old_ret = '''            "grasp_phase": phase,
            "episode_duration_s": duration_s,
            "control_hz": hz,
            "inject_fault": (inject_fault or "").strip() or None,
        }'''
new_ret = '''            "grasp_phase": phase,
            "episode_duration_s": duration_s,
            "control_hz": hz,
            "inject_fault": (inject_fault or "").strip() or None,
            # Flat: [g_tick,g_gw,g_Fz,g_tac, l_tick,l_gw,l_Fz,l_tac]
            "phase_slices": (
                list(phase_slices.get("grasp") or [float(grasp_start), 0.0, 0.0, 0.0])
                + list(phase_slices.get("lift") or [float(lift_start), 0.0, 0.0, 0.0])
            ),
        }'''
if old_ret not in t:
    raise SystemExit("return block not found")
t = t.replace(old_ret, new_ret)

p.write_text(t, encoding="utf-8")
print("patched deploy/modularity/bringup.py")
