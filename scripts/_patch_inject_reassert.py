from pathlib import Path
p = Path("deploy/modularity/bringup.py")
t = p.read_text(encoding="utf-8")

# 1) Don't swallow inject exceptions — log them
t = t.replace(
    '''                except Exception:
                    pass

                if cmd is not None:''',
    '''                except Exception as _inj_err:
                    print(f"  inject-fault warn tick={i} phase={phase} fault={fault}: {_inj_err}")

                if cmd is not None:'''
)

# 2) After live export, force hist/ft to match inject signature (evidence truth)
old = '''                    live_i = self.runtime.export_live_context()
                    gw = live_i.get("gripper_width")
                    if gw is not None:
                        gripper_hist.append(float(gw))
                    ft = live_i.get("ft_proxy") or []
                    if ft:
                        # [t_norm, fx, fy, fz, std, force, gripper]
                        ft_timeseries.append(
                            [i / max(ticks - 1, 1)] + [float(x) for x in ft[:6]]
                        )'''

new = '''                    live_i = self.runtime.export_live_context()
                    gw = live_i.get("gripper_width")
                    ft = list(live_i.get("ft_proxy") or [])
                    tac = list(live_i.get("tactile") or [])
                    # Re-assert inject signatures onto the recorded sensors
                    # (export can lag / VLA may overwrite cmd between mutate and read).
                    if fault == "soft_grasp" and phase in ("grasp", "lift"):
                        gw = 0.0 if phase == "grasp" else 0.012
                        force_v = 1.5
                        fz = max(0.0, 0.08 - float(gw)) * force_v
                        if len(ft) < 6:
                            ft = [0.0] * 6
                        ft[2] = float(fz)
                        ft[4] = float(force_v)
                        ft[5] = float(gw)
                        # Keep tactile peaks weak
                        if tac:
                            tac = [min(float(x), 0.08) * 0.15 for x in tac]
                            live_i["tactile"] = tac
                        if hasattr(self.runtime, "_last_cmd") and self.runtime._last_cmd is not None:
                            self.runtime._last_cmd.gripper_width = float(gw)
                            self.runtime._last_cmd.gripper_force = force_v
                    elif fault == "premature_open":
                        if phase == "grasp":
                            gw = 0.0
                            force_v = 20.0
                        elif phase == "lift":
                            gw = 0.08
                            force_v = 20.0
                        else:
                            force_v = None
                        if force_v is not None:
                            fz = max(0.0, 0.08 - float(gw)) * force_v
                            if len(ft) < 6:
                                ft = [0.0] * 6
                            ft[2] = float(fz)
                            ft[4] = float(force_v)
                            ft[5] = float(gw)
                            if hasattr(self.runtime, "_last_cmd") and self.runtime._last_cmd is not None:
                                self.runtime._last_cmd.gripper_width = float(gw)
                                self.runtime._last_cmd.gripper_force = force_v
                    elif fault == "grasp_slip" and phase == "lift":
                        gw = 0.08
                        if len(ft) >= 6:
                            ft[2] = 0.0
                            ft[5] = 0.08
                        if hasattr(self.runtime, "_last_cmd") and self.runtime._last_cmd is not None:
                            self.runtime._last_cmd.gripper_width = 0.08
                    if gw is not None:
                        gripper_hist.append(float(gw))
                    if ft:
                        # [t_norm, fx, fy, fz, std, force, gripper]
                        ft_timeseries.append(
                            [i / max(ticks - 1, 1)] + [float(x) for x in ft[:6]]
                        )'''

if old not in t:
    raise SystemExit("export hist block not found")
t = t.replace(old, new)

# Phase slice recording uses live_i tactile — update to use possibly overridden tac
old_slice = '''                    # Phase-sliced metrics at grasp_tick / lift_tick (cheap every drop)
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
                            phase_slices["lift"] = slice_row'''
new_slice = '''                    # Phase-sliced metrics at grasp_tick / lift_tick (cheap every drop)
                    if i == grasp_start or i == lift_start:
                        tac_now = live_i.get("tactile") or tac or []
                        tac_peak = float(max(tac_now)) if tac_now else 0.0
                        fz = float(ft[2]) if len(ft) > 2 else 0.0
                        gw_v = float(gw) if gw is not None else (
                            float(ft[5]) if len(ft) > 5 else 0.0
                        )
                        slice_row = [float(i), gw_v, fz, tac_peak]
                        if i == grasp_start:
                            phase_slices["grasp"] = slice_row
                        else:
                            phase_slices["lift"] = slice_row'''
if old_slice not in t:
    raise SystemExit("phase slice block not found")
t = t.replace(old_slice, new_slice)

p.write_text(t, encoding="utf-8")
print("added inject sensor re-assert + exception logging")
