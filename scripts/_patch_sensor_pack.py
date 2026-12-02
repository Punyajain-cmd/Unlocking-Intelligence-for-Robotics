from pathlib import Path
p = Path(r"C:\Users\Advait\Downloads\Unlocking-Intelligence-for-Robotics-main\Unlocking-Intelligence-for-Robotics-main\preprocess\multimodal_ingest.py")
t = p.read_text(encoding="utf-8")
old = '''    def _sensor_pack(self, sensors: Dict[str, Any]):
        feats: Dict[str, List[float]] = {}
        notes: List[str] = []
        for k, v in list(sensors.items())[:12]:
            arr = np.asarray(v, dtype=np.float32).flatten()
            if arr.size == 0:
                continue
            if arr.size > 32:
                # keep mean/std/min/max + first 8
                compact = np.concatenate([
                    [arr.mean(), arr.std(), arr.min(), arr.max()],
                    arr[:8],
                ])
                notes.append(f"{k}: compacted {arr.size}→{compact.size}")
            else:
                compact = arr
            feats[k] = compact.astype(float).tolist()
        return feats, notes
'''
new = '''    def _sensor_pack(self, sensors: Dict[str, Any]):
        feats: Dict[str, List[float]] = {}
        notes: List[str] = []
        for k, v in list(sensors.items())[:16]:
            arr = np.asarray(v, dtype=np.float32).flatten()
            if arr.size == 0:
                continue
            # Keep timeseries / histories intact for EpiDebug (up to 256 floats).
            keep_full = any(tag in k.lower() for tag in ("timeseries", "hist", "traj", "series"))
            limit = 256 if keep_full else 32
            if arr.size > limit:
                compact = np.concatenate([
                    [arr.mean(), arr.std(), arr.min(), arr.max()],
                    arr[: max(8, limit - 4)],
                ])[:limit]
                notes.append(f"{k}: compacted {arr.size}->{compact.size}")
            else:
                compact = arr
            feats[k] = compact.astype(float).tolist()
        return feats, notes
'''
if old not in t:
    raise SystemExit('sensor_pack block not found')
p.write_text(t.replace(old, new), encoding='utf-8')
print('patched sensor_pack')
