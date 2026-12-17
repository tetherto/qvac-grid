"""Native compiled torchcodec versus SGLang's VideoDecoderWrapper, including VFR."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python required")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    manifest = os.environ.get("QVAC_GRID_TEST_VIDEO_LIBRARY_MANIFEST")
    ffmpeg = os.environ.get("QVAC_GRID_TEST_FFMPEG")
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    scratch = os.environ.get("TMPDIR")
    if (not all([manifest, ffmpeg, source, scratch]) or
            not all(Path(p).is_file() for p in (manifest, ffmpeg)) or
            not (Path(source)/"python/sglang/srt/utils/video_decoder.py").is_file() or
            not Path(scratch).is_dir()):
        print("QVAC_GRID_TEST_SKIPPED: T source/runtime, codec manifest, FFmpeg and TMPDIR required")
        return 77
    libraries = json.loads(Path(manifest).read_text())
    if not all(Path(libraries[k]).is_file() for k in ("core", "custom_ops")):
        print("QVAC_GRID_TEST_SKIPPED: compiled codec libraries required")
        return 77
    raw = (Path(source)/"python/sglang/srt/utils/video_decoder.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "c82ee85f5cc3848210b5b12716c2dba58bcdbd1bce3a64b8e7f5cb9b71dad8c3"
    sys.path.insert(0, str(Path(source)/"python"))
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper, _BACKEND
    import torch
    assert _BACKEND == "torchcodec"
    cases, expected = [], []
    with tempfile.TemporaryDirectory(prefix="video-", dir=scratch) as directory:
        root = Path(directory)
        # Lossless RGB, YUV, odd widths/filtergraph, VFR and container rotation.
        for i, (size, rate, codec, extra) in enumerate([
            ("64x48", "25", "ffv1", ["-pix_fmt", "bgr0"]),
            ("84x62", "30000/1001", "mpeg4", ["-bf", "2"]),
            ("31x23", "7", "ffv1", ["-pix_fmt", "bgr0"]),
            ("96x64", "25", "mpeg4", ["-vf", "setpts=N/25/TB+floor(N/3)*0.04/TB", "-fps_mode", "vfr"]),
        ]):
            clip = root/f"clip{i}.{'mkv' if codec == 'ffv1' else 'mp4'}"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                            f"testsrc=size={size}:rate={rate}", "-frames:v", "17",
                            "-c:v", codec, *extra, "-y", str(clip)], check=True)
            paths = [clip]
            if i == 1:
                rotated = root/"rotated.mp4"
                subprocess.run([ffmpeg, "-v", "error", "-i", str(clip), "-c", "copy",
                                "-metadata:s:v:0", "rotate=90", "-y", str(rotated)], check=True)
                paths.append(rotated)
            for path in paths:
                with VideoDecoderWrapper(path.read_bytes(), device="cpu", num_decode_threads=1) as video:
                    for indices in [[0], [16, 0, 7, 7, 1], [0, 4, 8, 12, 16], list(range(17)), []]:
                        cases.append(dict(op="decode", path=str(path), indices=indices))
                        try:
                            batch = video._decoder.get_frames_at(indices)
                        except (ValueError, RuntimeError):
                            assert not indices, "unexpected upstream decode error"
                            expected.append(None)
                            continue
                        data = batch.data.contiguous()
                        expected.append(dict(total=len(video), height=video.frame_shape[0],
                            width=video.frame_shape[1], fps=video.avg_fps,
                            duration=video._decoder.metadata.duration_seconds,
                            shape=list(data.shape), sha256=hashlib.sha256(data.numpy().tobytes()).hexdigest(),
                            pts=batch.pts_seconds.tolist(), durations=batch.duration_seconds.tolist()))
                for indices in [[-1], [17]]:
                    cases.append(dict(op="decode", path=str(path), indices=indices));expected.append(None)
                for when in [1, 2]:
                    cases.append(dict(op="decode", path=str(path), indices=[0, 16], cancel=when));expected.append(None)
        bad = root/"bad.mp4";bad.write_bytes(b"not an encoded video")
        cases.append(dict(op="decode", path=str(bad), indices=[0]));expected.append(None)
        result = subprocess.run([sys.argv[1], manifest], input="".join(json.dumps(c)+"\n" for c in cases),
                                text=True, capture_output=True)
        assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
        actual = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(actual) == len(expected), result.stderr
        for case, a, e in zip(cases, actual, expected):
            assert ("error" in a) if e is None else a == e, (case, a, e)
        # No Python interpreter or libpython is loaded by the native process.
        for library in [sys.argv[1], *[libraries[k] for k in ("core", "custom_ops")]]:
            assert "libpython" not in subprocess.run(["ldd", library], text=True,
                                                    capture_output=True, check=True).stdout
            symbols = subprocess.run(["nm", "-D", "--undefined-only", library], text=True,
                                     capture_output=True, check=True).stdout
            assert not any(line.split()[-1].startswith(("Py", "_Py"))
                           for line in symbols.splitlines() if line.split()), library
        print(f"native video decoder: {len(cases)} exact/error T cases, no Python linkage")
    return 0


if __name__ == "__main__":
    sys.exit(main())
