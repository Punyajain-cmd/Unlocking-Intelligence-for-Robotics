from pathlib import Path
import re
import numpy as np

# ---- adapter clamp + workspace ----
p = Path("robot/robot_adapter.py")
text = p.read_text(encoding="utf-8")

old_clamp = '''    def _safe_clamp(self, q: np.ndarray) -> np.ndarray:
        """Clamp to joint limits and max velocity."""
        N     = len(self.cfg.active_joints)
        q     = np.asarray(q, dtype=np.float32)[:N]
        limits = self.cfg.joint_limits[:len(q)]
        q     = np.clip(q, limits[:, 0], limits[:, 1])
        return q
'''

new_clamp = '''    def _workspace_ok(self, xyz) -> bool:
        """Cheap reachable-volume gate for tabletop arms (metres)."""
        try:
            x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        except Exception:
            return False
        r_xy = (x * x + y * y) ** 0.5
        if z < 0.05 or z > 1.5:
            return False
        if r_xy < 0.05 or r_xy > 1.2:
            return False
        return True

    def _safe_clamp(
        self,
        q: np.ndarray,
        *,
        margin_frac: float = 0.02,
        max_step_rad: float = 0.35,
    ) -> np.ndarray:
        """Clamp to joint limits (with margin) and rate-limit vs current pose."""
        N = len(self.cfg.active_joints)
        q = np.asarray(q, dtype=np.float32).reshape(-1)[:N]
        if len(q) < N:
            q = np.pad(q, (0, N - len(q)))
        limits = self.cfg.joint_limits[:N]
        lo = limits[:, 0]
        hi = limits[:, 1]
        span = np.maximum(hi - lo, 1e-6)
        margin = margin_frac * span
        q = np.clip(q, lo + margin, hi - margin)

        q_cur = np.asarray(self._q_current, dtype=np.float32).reshape(-1)
        if len(q_cur) < N:
            q_cur = np.pad(q_cur, (0, N - len(q_cur)))
        q_cur = q_cur[:N]
        dq = np.clip(q - q_cur, -max_step_rad, max_step_rad)
        q = q_cur + dq
        q = np.clip(q, lo + margin, hi - margin)
        return q.astype(np.float32)
'''

if "_workspace_ok" not in text and old_clamp in text:
    text = text.replace(old_clamp, new_clamp)
    print("PATCHED_CLAMP")
elif "_workspace_ok" in text:
    print("CLAMP_ALREADY")
else:
    print("CLAMP_MISS")

needle = '''        q0 = q_init if q_init is not None else self._q_current
        q  = self.kinematics.joints_for_target(target_xyz, target_R, q0)
        q  = self._safe_clamp(q)
        self._q_current = q.copy()
        return self._make_cmd(q)
'''
repl = '''        if not self._workspace_ok(target_xyz):
            warnings.warn(
                f"Cartesian target {target_xyz} outside workspace; holding current joints."
            )
            return self._make_cmd(self._q_current)

        q0 = q_init if q_init is not None else self._q_current
        q  = self.kinematics.joints_for_target(target_xyz, target_R, q0)
        q  = self._safe_clamp(q)
        self._q_current = q.copy()
        return self._make_cmd(q)
'''
if "outside workspace; holding current joints" not in text and needle in text:
    text = text.replace(needle, repl)
    print("PATCHED_CARTESIAN_GATE")
else:
    print("CARTESIAN_GATE_SKIP")

p.write_text(text, encoding="utf-8")

# ---- universal_pipeline motor commands ----
up = Path("universal_pipeline.py")
ut = up.read_text(encoding="utf-8")
pat = r"    def _action_to_motor_commands\([\s\S]*?return cmds\n"
new_m = '''    def _action_to_motor_commands(
        self,
        action_norm:   np.ndarray,
        gripper:       float,
        parsed:        ParsedCommand,
        tracks:        List[KalmanTrack],
        trajectories:  List[TrajectoryPrediction],
    ) -> List[MotorCommand]:
        """
        Convert normalised action + gripper to MotorCommand list.

        Prefer VLA delta-cartesian. Only append an approach trajectory when
        the predicted/tracked target is inside the robot workspace.
        """
        cmds = []

        n_dof = len(self.robot_cfg.arm_joints)
        action_norm = np.asarray(action_norm, dtype=np.float32).reshape(-1)[:n_dof]
        action_norm = np.clip(action_norm, -1.0, 1.0)

        g_width = float(np.clip(gripper, 0.0, 1.0)) * 0.08

        max_delta_m = 0.05
        action_7 = np.zeros(7, dtype=np.float32)
        action_7[: min(n_dof, 3)] = action_norm[: min(n_dof, 3)] * max_delta_m
        action_7[6] = float(np.clip(gripper, 0.0, 1.0))

        cmd = self.adapter.action_to_command(action_7, action_type="delta_cartesian")
        cmd.gripper_width = g_width
        cmds.append(cmd)

        target = self._select_approach_target(parsed, tracks, trajectories)
        if target is not None:
            approach_cmds = self.adapter.move_to_cartesian(target, n_steps=10)
            moved = [
                c for c in approach_cmds
                if np.linalg.norm(c.joint_positions - cmds[0].joint_positions) > 1e-4
            ]
            cmds.extend(moved if moved else approach_cmds[:1])

        return cmds

    def _select_approach_target(
        self,
        parsed: ParsedCommand,
        tracks: List[KalmanTrack],
        trajectories: List[TrajectoryPrediction],
    ):
        """Pick a Cartesian approach target only if it looks physically plausible."""
        if not (parsed and getattr(parsed, "is_valid", False)):
            return None

        candidates = []
        for t in tracks or []:
            pos = getattr(t, "position", None) or getattr(t, "pos", None)
            if pos is None and hasattr(t, "state"):
                try:
                    pos = tuple(t.state[:3])
                except Exception:
                    pos = None
            if pos is not None:
                candidates.append(tuple(float(v) for v in pos[:3]))
        for tr in trajectories or []:
            fp = getattr(tr, "final_position", None)
            if fp is not None:
                candidates.append(tuple(float(v) for v in fp[:3]))

        for xyz in candidates:
            if self.adapter._workspace_ok(xyz):
                return xyz
        return None

'''
if "_select_approach_target" in ut:
    print("MOTOR_ALREADY")
else:
    m = re.search(pat, ut)
    if not m:
        print("MOTOR_MISS")
    else:
        ut = ut[: m.start()] + new_m + ut[m.end() :]
        up.write_text(ut, encoding="utf-8")
        print("PATCHED_MOTOR")

print("A_FILE_DONE")
