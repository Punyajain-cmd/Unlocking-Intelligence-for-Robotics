"""Apply EpiDebug follow-up fixes: scene cam, live proprio, gripper/FT, wire drop."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch_sensor_hub():
    path = ROOT / "sensors" / "sensor_hub.py"
    text = path.read_text(encoding="utf-8")
    if "def set_mock_joints" in text and "_render_scene_camera" in text:
        print("sensor_hub already patched")
        return

    if "import warnings" not in text:
        text = text.replace("import threading\n", "import threading\nimport warnings\n")

    old_mock = '''        def _mock_camera():
            return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        def _mock_lidar():
            return np.random.rand(64, 64).astype(np.float32)

        def _mock_tactile():
            return np.random.rand(16).astype(np.float32)

        def _mock_thermal():
            return np.random.rand(64, 64).astype(np.float32)

        def _mock_proprio():
            n = cfg.get("proprio_dim", 7)
            return np.zeros(n, dtype=np.float32)

        mode = cfg.get("mode", "mock")
'''
    new_mock = '''        # Shared mutable mock state (scene cam + joints) so control can update it.
        state = {
            "t0": time.time(),
            "q": None,
            "gripper": 0.08,
            "cube_xy": (140, 130),
        }
        n_prop = int(cfg.get("proprio_dim", 7))
        # Non-zero home-ish seed so bringup is never all-zeros
        state["q"] = np.linspace(0.15, -0.35, n_prop).astype(np.float32)

        def _render_scene_camera() -> np.ndarray:
            """Synthetic wrist/scene view: table + red cube + arm sticks (not webcam)."""
            h = w = 224
            img = np.full((h, w, 3), (168, 128, 82), dtype=np.uint8)
            img[110:, :, :] = (150, 115, 75)
            cx, cy = state["cube_xy"]
            img[cy - 14:cy + 14, cx - 14:cx + 14] = (220, 40, 40)
            q = state["q"] if state["q"] is not None else np.zeros(n_prop, dtype=np.float32)
            x, y = 40.0, 200.0
            segs = min(6, len(q))
            for i in range(segs):
                ang = float(q[i]) + (i * 0.35)
                L = 28.0 - i * 2.0
                x2 = x + L * np.cos(ang)
                y2 = y - L * np.sin(ang)
                for t in np.linspace(0, 1, 12):
                    xi = int(x + t * (x2 - x))
                    yi = int(y + t * (y2 - y))
                    if 2 <= xi < w - 2 and 2 <= yi < h - 2:
                        img[yi - 2:yi + 3, xi - 2:xi + 3] = (90, 90, 100)
                x, y = x2, y2
            gi = int(np.clip(x, 2, w - 3)), int(np.clip(y, 2, h - 3))
            gw = max(2, int(state["gripper"] * 80))
            img[gi[1] - 2:gi[1] + 3, max(2, gi[0] - gw):min(w - 2, gi[0] + gw)] = (40, 180, 220)
            noise = np.random.randint(-8, 9, img.shape, dtype=np.int16)
            return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        def _mock_camera():
            return _render_scene_camera()

        def _mock_lidar():
            return np.random.rand(64, 64).astype(np.float32)

        def _mock_tactile():
            base = np.random.rand(16).astype(np.float32) * 0.05
            close = max(0.0, 0.08 - float(state["gripper"])) / 0.08
            base[:4] += close * 0.6
            return base

        def _mock_thermal():
            return np.random.rand(64, 64).astype(np.float32)

        def _mock_proprio():
            q = state["q"].copy()
            t = time.time() - state["t0"]
            osc = (0.015 * np.sin(t * (1.0 + np.arange(len(q), dtype=np.float32)))).astype(np.float32)
            return q + osc

        mode = cfg.get("mode", "mock")
'''
    if old_mock not in text:
        raise SystemExit("sensor_hub mock block not found")
    text = text.replace(old_mock, new_mock)

    old_ret = '''        if mode == "mock":
            return cls(
                camera_fn=_mock_camera,
                lidar_fn=_mock_lidar if cfg.get("sensors", {}).get("lidar") else None,
                tactile_fn=_mock_tactile if cfg.get("sensors", {}).get("tactile") else None,
                thermal_fn=_mock_thermal if cfg.get("sensors", {}).get("thermal") else None,
                proprio_fn=_mock_proprio,
                target_fps=cfg.get("target_fps", 30.0),
            )
'''
    new_ret = '''        if mode == "mock":
            hub = cls(
                camera_fn=_mock_camera,
                lidar_fn=_mock_lidar if cfg.get("sensors", {}).get("lidar") else None,
                tactile_fn=_mock_tactile if cfg.get("sensors", {}).get("tactile") else None,
                thermal_fn=_mock_thermal if cfg.get("sensors", {}).get("thermal") else None,
                proprio_fn=_mock_proprio,
                target_fps=cfg.get("target_fps", 30.0),
            )
            hub._mock_state = state
            hub.camera_source = "mock_scene"
            return hub
'''
    if old_ret not in text:
        raise SystemExit("sensor_hub mock return not found")
    text = text.replace(old_ret, new_ret)

    method = '''
    def set_mock_joints(self, q, gripper=None) -> None:
        """Update mock proprio / scene arm pose (no-op if not mock)."""
        st = getattr(self, "_mock_state", None)
        if st is None:
            return
        st["q"] = np.asarray(q, dtype=np.float32).reshape(-1).copy()
        if gripper is not None:
            st["gripper"] = float(gripper)

    def camera_source_name(self) -> str:
        return getattr(self, "camera_source", "unknown")

'''
    if "def set_mock_joints" not in text:
        text = text.replace(
            '    @classmethod\n    def from_manifest(cls, path: str) -> "SensorHub":',
            method + '    @classmethod\n    def from_manifest(cls, path: str) -> "SensorHub":',
        )

    old_webcam = '''        return cls(
            camera_fn=_webcam,
            proprio_fn=_mock_proprio,
            target_fps=cfg.get("target_fps", 30.0),
        )
'''
    new_webcam = '''        hub = cls(
            camera_fn=_webcam,
            proprio_fn=_mock_proprio,
            target_fps=cfg.get("target_fps", 30.0),
        )
        hub._mock_state = state
        hub.camera_source = "laptop_webcam"
        return hub
'''
    if old_webcam in text:
        text = text.replace(old_webcam, new_webcam)

    path.write_text(text, encoding="utf-8")
    print("patched", path)


def patch_edge_runtime():
    path = ROOT / "deploy" / "edge_runtime.py"
    et = path.read_text(encoding="utf-8")
    if "def export_live_context" in et and "Seed mock proprio" in et:
        print("edge_runtime already patched")
        return

    needle = (
        "        self.sensor_hub = SensorHub.from_manifest(manifest_path)\n"
        '        self._ros2_bridge = getattr(self.sensor_hub, "_ros2_bridge", None)'
    )
    repl = '''        self.sensor_hub = SensorHub.from_manifest(manifest_path)
        self._ros2_bridge = getattr(self.sensor_hub, "_ros2_bridge", None)
        # Seed mock proprio from adapter home so drops are never all-zeros.
        try:
            q0 = self.adapter.current_joints()
            if hasattr(self.sensor_hub, "set_mock_joints"):
                self.sensor_hub.set_mock_joints(q0, gripper=0.08)
        except Exception:
            pass'''
    if "Seed mock proprio" not in et:
        if needle not in et:
            raise SystemExit("edge_runtime sensor_hub init not found")
        et = et.replace(needle, repl)

    old_cmd = '''        if cmd is not None:
            self._last_cmd = cmd
            if self._ros2_bridge is not None:
                try:
                    self._ros2_bridge.publish_motor_command(cmd)
                except Exception:
                    pass
        return self._last_cmd'''
    new_cmd = '''        if cmd is not None:
            self._last_cmd = cmd
            try:
                self.adapter.set_joints(cmd.joint_positions)
                if hasattr(self.sensor_hub, "set_mock_joints"):
                    self.sensor_hub.set_mock_joints(
                        cmd.joint_positions, gripper=float(cmd.gripper_width)
                    )
            except Exception:
                pass
            if self._ros2_bridge is not None:
                try:
                    self._ros2_bridge.publish_motor_command(cmd)
                except Exception:
                    pass
        return self._last_cmd'''
    if "set_mock_joints(\n                        cmd.joint_positions" not in et:
        if old_cmd not in et:
            raise SystemExit("edge_runtime cmd sync block not found")
        et = et.replace(old_cmd, new_cmd)

    export = '''
    def export_live_context(self) -> dict:
        """Bundle frames / proprio / gripper for EpiDebug live drops."""
        frames = list(self._frame_buf)
        snap = self.sensor_hub.snapshot()
        proprio = None
        if snap.proprio is not None:
            proprio = np.asarray(snap.proprio, dtype=np.float32).tolist()
        else:
            try:
                proprio = self.adapter.current_joints().astype(np.float32).tolist()
            except Exception:
                proprio = None
        gripper = float(self._last_cmd.gripper_width) if self._last_cmd is not None else 0.08
        force = float(getattr(self._last_cmd, "gripper_force", 20.0)) if self._last_cmd is not None else 20.0
        tactile = snap.tactile.astype(np.float32).tolist() if snap.tactile is not None else []
        ft = [
            float(np.mean(tactile[:4])) if tactile else 0.0,
            float(np.mean(tactile[4:8])) if len(tactile) >= 8 else 0.0,
            max(0.0, 0.08 - gripper) * force,
            float(np.std(tactile)) if tactile else 0.0,
            float(force),
            float(gripper),
        ]
        cam_src = (
            self.sensor_hub.camera_source_name()
            if hasattr(self.sensor_hub, "camera_source_name")
            else getattr(self.sensor_hub, "camera_source", "unknown")
        )
        return {
            "frames": frames,
            "proprio": proprio,
            "gripper_width": gripper,
            "gripper_force": force,
            "ft_proxy": ft,
            "tactile": tactile,
            "camera_source": cam_src,
            "last_cmd": self._last_cmd,
        }

'''
    if "def export_live_context" not in et:
        et = et.replace("    def report(self) -> str:", export + "    def report(self) -> str:")

    path.write_text(et, encoding="utf-8")
    print("patched", path)


def patch_modularity_bringup():
    path = ROOT / "deploy" / "modularity" / "bringup.py"
    text = path.read_text(encoding="utf-8")
    if "export_live_context" in text and "keyframe_paths" in text:
        print("modularity bringup already patched")
        return

    old = '''        cmds = 0
        last = None
        try:
            for i in range(ticks):
                t0 = time.perf_counter()
                cmd = self.runtime.step()
                if cmd is not None:
                    cmds += 1
                    last = cmd
                    if verbose and i % max(1, ticks // 5) == 0:
                        print(f"  [{i:4d}] {self.runtime.report()} -> {cmd}")
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        finally:
            self.runtime.stop()
        return {"ticks": ticks, "commands": cmds, "last": str(last) if last else None}
'''
    new = '''        cmds = 0
        last = None
        proprio_hist = []
        try:
            for i in range(ticks):
                t0 = time.perf_counter()
                cmd = self.runtime.step()
                if cmd is not None:
                    cmds += 1
                    last = cmd
                    if verbose and i % max(1, ticks // 5) == 0:
                        print(f"  [{i:4d}] {self.runtime.report()} -> {cmd}")
                try:
                    snap = self.runtime.sensor_hub.snapshot()
                    if snap.proprio is not None:
                        proprio_hist.append(
                            [float(x) for x in list(snap.proprio)[:16]]
                        )
                except Exception:
                    pass
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        finally:
            self.runtime.stop()

        # Persist scene/wrist keyframes from the live buffer (never calib webcam).
        keyframe_paths = []
        live = {}
        try:
            live = self.runtime.export_live_context()
            frames = live.get("frames") or []
            out_dir = self.root / "deploy" / "mm_cache" / "scene_live"
            out_dir.mkdir(parents=True, exist_ok=True)
            import cv2
            import numpy as np
            # take up to 4 evenly spaced frames
            if frames:
                idxs = np.linspace(0, len(frames) - 1, num=min(4, len(frames)), dtype=int)
                for j, idx in enumerate(idxs):
                    fr = frames[int(idx)]
                    p = out_dir / f"scene_kf_{j:03d}.jpg"
                    bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR) if fr.ndim == 3 else fr
                    cv2.imwrite(str(p), bgr)
                    keyframe_paths.append(str(p))
        except Exception as e:
            live = {"error": str(e)}

        joint_stds = []
        if proprio_hist:
            import numpy as np
            arr = np.asarray(proprio_hist, dtype=np.float64)
            joint_stds = arr.std(axis=0).tolist()

        return {
            "ticks": ticks,
            "commands": cmds,
            "last": str(last) if last else None,
            "keyframe_paths": keyframe_paths,
            "proprio": live.get("proprio"),
            "joint_stds": joint_stds,
            "gripper_width": live.get("gripper_width"),
            "ft_proxy": live.get("ft_proxy"),
            "tactile": live.get("tactile"),
            "camera_source": live.get("camera_source", "unknown"),
        }
'''
    if old not in text:
        raise SystemExit("run_control body not found")
    text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    print("patched", path)


def patch_live_drop():
    path = ROOT / "preprocess" / "live_drop.py"
    text = '''"""Drop an EpiDebug evidence packet after a VLA/WAM control or inference step."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .compact_packet import CompactMultimodalPacket
from .epidebug_handoff import write_epidebug_packet
from .multimodal_ingest import MultimodalIngestor


def drop_after_control(
    *,
    command: str,
    robot: str = "ur5",
    keyframe_paths: Optional[Sequence[str]] = None,
    calib_dir: Optional[str] = None,
    proprio: Optional[Sequence[float]] = None,
    joint_stds: Optional[Sequence[float]] = None,
    sensors: Optional[Dict[str, Any]] = None,
    camera_source: str = "",
    failure_symptom: str = "",
    hypotheses_seed: Optional[List[Dict[str, Any]]] = None,
    session_id: Optional[str] = None,
    root: Optional[Path] = None,
    notify_meta_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build compact packet from control context and write EpiDebug v0.1 drop."""
    root = Path(root) if root else Path.cwd()
    images: List[str] = list(keyframe_paths or [])
    used_calib_fallback = False
    if not images and calib_dir:
        cdir = Path(calib_dir)
        if not cdir.is_absolute():
            cdir = root / cdir
        if cdir.is_dir():
            images = [str(p) for p in sorted(cdir.glob("*.jpg"))[:4]]
            images += [str(p) for p in sorted(cdir.glob("*.png"))[:4]]
            images = images[:4]
            used_calib_fallback = bool(images)

    # Camera policy: calib webcam is never a valid pick-scene source.
    symptom = (failure_symptom or "").strip()
    if used_calib_fallback or camera_source in ("laptop_webcam", "calib_images"):
        if not symptom:
            symptom = "bringup/camera-miswire"
    if proprio is None:
        # Explicit missing bus — do not silently invent zeros without labeling.
        if not symptom:
            symptom = "bringup/proprio-missing"
        proprio_list: Optional[List[float]] = None
    else:
        proprio_list = [float(x) for x in list(proprio)[:64]]

    sensor_payload: Dict[str, Any] = dict(sensors or {})
    if joint_stds is not None:
        sensor_payload["joint_stds"] = [float(x) for x in list(joint_stds)[:32]]
    if camera_source:
        sensor_payload.setdefault("camera_source_code", [hash(camera_source) % 1000 / 1000.0])

    ing = MultimodalIngestor(work_dir=root / "deploy" / "mm_cache")
    pkt = ing.ingest(
        instruction=command,
        text=command,
        images=images or None,
        robot_hint=robot,
        proprio=proprio_list,
        sensors=sensor_payload or None,
    )
    if camera_source:
        pkt.notes.append(f"camera_source={camera_source}")
    if used_calib_fallback:
        pkt.notes.append("vision_fallback=calib_images")
        pkt.scene_summary = (
            (pkt.scene_summary + " ").strip()
            + " [WARN: calib/webcam frames — not scene/wrist cam]"
        )[:400]

    path_out = write_epidebug_packet(
        pkt,
        session_id=session_id or f"robolang-live-{robot}",
        failure_symptom=symptom,
        hypotheses_seed=hypotheses_seed or [],
        also_local=True,
    )
    import json
    data = json.loads(path_out.read_text(encoding="utf-8"))
    # Prefer trajectory stds in fused proprio_key when present
    try:
        if joint_stds is not None:
            data["fused"]["proprio_key"]["joint_stds"] = [
                float(x) for x in list(joint_stds)[:32]
            ]
            path_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass

    meta = {
        "session_id": data["session_id"],
        "packet_id": data["packet_id"],
        "packet_path": str(path_out),
        "schema": data["schema"],
        "camera_source": camera_source or ("calib_images" if used_calib_fallback else ""),
        "failure_symptom": symptom,
    }
    out = notify_meta_path or (root / "deploy" / "last_epidebug_drop.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
'''
    path.write_text(text, encoding="utf-8")
    print("patched", path)


def patch_root_bringup():
    path = ROOT / "bringup.py"
    text = path.read_text(encoding="utf-8")
    old = '''    try:
        from preprocess.live_drop import drop_after_control
        meta = drop_after_control(
            command=args.command,
            robot=args.robot or "ur5",
            calib_dir=getattr(args, "calib_dir", "calib_images"),
            root=ROOT,
            failure_symptom="" if report.ok else "bringup not fully ready",
            hypotheses_seed=[],
        )
        print("EpiDebug drop:", meta.get("packet_path"))
        print("  session_id:", meta.get("session_id"), "packet_id:", meta.get("packet_id"))
    except Exception as e:
        print("EpiDebug drop skipped:", e)
'''
    new = '''    try:
        from preprocess.live_drop import drop_after_control
        cam_src = str(stats.get("camera_source") or "")
        # Prefer live scene/wrist keyframes from the control buffer.
        kf = stats.get("keyframe_paths") or []
        sensors = {}
        if stats.get("gripper_width") is not None:
            sensors["gripper_width"] = [float(stats["gripper_width"])]
        if stats.get("ft_proxy"):
            sensors["wrist_ft_proxy"] = [float(x) for x in stats["ft_proxy"]]
        if stats.get("tactile"):
            sensors["tactile"] = [float(x) for x in stats["tactile"][:16]]
        symptom = "" if report.ok else "bringup not fully ready"
        if cam_src == "laptop_webcam":
            symptom = symptom or "bringup/camera-miswire"
        meta = drop_after_control(
            command=args.command,
            robot=args.robot or "ur5",
            keyframe_paths=kf,
            # Only fall back to calib if we truly have no live frames.
            calib_dir=(None if kf else getattr(args, "calib_dir", "calib_images")),
            proprio=stats.get("proprio"),
            joint_stds=stats.get("joint_stds"),
            sensors=sensors or None,
            camera_source=cam_src,
            root=ROOT,
            failure_symptom=symptom,
            hypotheses_seed=[],
        )
        print("EpiDebug drop:", meta.get("packet_path"))
        print("  session_id:", meta.get("session_id"), "packet_id:", meta.get("packet_id"))
        print("  camera_source:", meta.get("camera_source"), "symptom:", meta.get("failure_symptom"))
    except Exception as e:
        print("EpiDebug drop skipped:", e)
'''
    if "camera_source=cam_src" in text:
        print("root bringup already patched")
        return
    if old not in text:
        raise SystemExit("root bringup drop block not found")
    text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    print("patched", path)


def patch_epidebug_handoff_stds():
    """Use sensor_feats joint_stds when present for fused proprio_key."""
    path = ROOT / "preprocess" / "epidebug_handoff.py"
    text = path.read_text(encoding="utf-8")
    if "joint_stds from sensors" in text:
        print("epidebug_handoff already patched")
        return
    old = '''        joint_means = arr.tolist()
        joint_stds = [0.0] * len(arr)  # single snapshot → std unknown
    else:
        joint_means, joint_stds = [], []
'''
    new = '''        joint_means = arr.tolist()
        # Prefer trajectory stds from sensors if MultimodalIngestor packed them.
        js = (packet.sensor_feats or {}).get("joint_stds")
        if js:
            joint_stds = [float(x) for x in list(js)[: len(arr)]]
            if len(joint_stds) < len(arr):
                joint_stds = joint_stds + [0.0] * (len(arr) - len(joint_stds))
        else:
            joint_stds = [0.0] * len(arr)  # single snapshot → std unknown
    else:
        joint_means, joint_stds = [], []
'''
    if old not in text:
        raise SystemExit("epidebug_handoff joint_stds block not found")
    text = text.replace(old, new)
    # marker comment for idempotency
    text = text.replace(
        "Prefer trajectory stds from sensors if MultimodalIngestor packed them.",
        "Prefer trajectory stds from sensors if MultimodalIngestor packed them.  # joint_stds from sensors",
    )
    path.write_text(text, encoding="utf-8")
    print("patched", path)


def main():
    patch_sensor_hub()
    patch_edge_runtime()
    patch_modularity_bringup()
    patch_live_drop()
    patch_root_bringup()
    patch_epidebug_handoff_stds()
    print("ALL PATCHES OK")


if __name__ == "__main__":
    main()
