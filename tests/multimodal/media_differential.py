"""Inline/local media bytes and RGB vs SGLang; network forms are unsupported."""
import ast
import base64
import errno
import hashlib
from io import BytesIO
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import stat
import sys
import tempfile
import threading
import time
from typing import Optional, Sequence, Union
from urllib.parse import urlparse, urljoin
from urllib.parse import unquote
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    venv=os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve()!=Path(venv).resolve():
        interpreter=Path(venv)/"bin/python"
        if not interpreter.is_file():
            print("QVAC_GRID_TEST_SKIPPED: upstream interpreter missing");return
        os.execv(str(interpreter),[str(interpreter),*sys.argv])
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    model = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MODEL")
    if not source or not model or not Path(model,"preprocessor_config.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: upstream source and Qwen processor checkpoint required")
        return
    try:
        import requests
        import numpy as np
        from PIL import Image
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: requests, numpy and Pillow required")
        return
    relative="python/sglang/srt/multimodal/media_io.py"
    raw=subprocess.check_output(["git","-C",source,"show",f"{PIN}:{relative}"])
    names={"_normalize_media_domain","configure_media_url_security","_assert_media_url_allowed",
        "download_remote_media","get_mm_http_session","get_image_bytes","media_url_timeout",
        "_open_local_media_file","read_local_media_file","is_local_media_path",
        "_decode_bare_base64","shorten_media_source"}
    # The module's media URL/file state, from the checkout in source order.
    state={"_mm_http_session","_DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB","_MAX_MEDIA_URL_REDIRECTS",
        "_MEDIA_URL_REDIRECT_STATUS_CODES","_allowed_media_domains","_media_url_max_file_size_bytes",
        "_media_url_timeout","_allow_local_media_files","_CLIENT_PATH_ERRNOS"}
    def assigned(node):
        targets=node.targets if isinstance(node,ast.Assign) else [node.target] if isinstance(node,ast.AnnAssign) else []
        return {t.id for t in targets if isinstance(t,ast.Name)}
    module=ast.parse(raw).body
    nodes=[n for n in module if isinstance(n,ast.FunctionDef) and n.name in names
           or assigned(n)&state]
    assert {n.name for n in nodes if isinstance(n,ast.FunctionDef)}==names
    assert set().union(*map(assigned,nodes))==state
    ns=dict(ipaddress=ipaddress,requests=requests,threading=threading,time=time,os=os,
        Optional=Optional,Sequence=Sequence,Union=Union,urlparse=urlparse,urljoin=urljoin,
        pybase64=base64,errno=errno,stat=stat,unquote=unquote)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),
        *nodes],type_ignores=[])),relative,"exec"),ns)
    b=BytesIO();Image.new("RGB",(16,17),(31,127,249)).save(b,format="PNG")
    body=[b.getvalue()]
    process=subprocess.Popen([sys.argv[1],model],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    count=0
    def test(image,domains=None,max_mb=64,expected_error=False):
        nonlocal count
        domains=domains or []
        ns["configure_media_url_security"](domains,max_mb)
        try:
            data=ns["get_image_bytes"](image)
            with Image.open(BytesIO(data)) as decoded:
                rgb=np.asarray(decoded.convert("RGB")).transpose(2,0,1).copy()
            expected=dict(digest="sha256:"+hashlib.sha256(data).hexdigest(),
                rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),shape=list(rgb.shape))
        except Exception:
            expected=None
        request=dict(op="media",image=image,domains=domains,max_mb=max_mb)
        process.stdin.write(json.dumps(request)+"\n");process.stdin.flush()
        native=json.loads(process.stdout.readline())
        assert (expected is None)==("error" in native),(request,native,expected)
        assert not expected_error or expected is None,(request,"reference unexpectedly accepted")
        if expected is not None: assert native==expected,(request,native,expected)
        count+=1
    try:
        uri="data:image/png;base64,"+base64.b64encode(body[0]).decode()
        test(uri);test(base64.b64encode(body[0]).decode())
        with tempfile.TemporaryDirectory(prefix="mm-media-",dir=os.environ["TMPDIR"]) as tmp:
            path=Path(tmp)/"image.png";path.write_bytes(body[0]);test(str(path))
            test(path.as_uri())
            path.write_bytes(body[0]+b"x"*(1024*1024));test(str(path),max_mb=1,expected_error=True)
            test(str(path),max_mb=0)
            path.unlink();os.mkfifo(path);test(str(path),expected_error=True)
        test("data:image/png;base64,%%%",expected_error=True)
        test("data:image/png;base64,"+base64.b64encode(b"not an image").decode(),expected_error=True)
    finally:
        process.stdin.close();process.wait(timeout=20)
    assert process.returncode==0
    print(f"pinned media bytes/RGB and error classification: {count}/{count}")


if __name__=="__main__":main()
