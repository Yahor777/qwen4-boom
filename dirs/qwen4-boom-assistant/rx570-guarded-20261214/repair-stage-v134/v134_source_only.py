"""v134 source staging ONLY. Python 3.11+, -I -B, a trusted installed Git.
No checkout, download, git config from the owner repository, compiler or runtime.
Do not use as proof of a built binary, active pacing, or actual resource limits.
"""
import argparse, ctypes, hashlib, json, os, re, shutil, stat, subprocess, sys, time
from pathlib import Path, PurePosixPath

BASE = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"
TREE = "c5f98ca55370b54e4ba78c3dbf29afdd1314581b"
LIST = "9311df01bb7b5e439403b28956132193964e1ffb0215c853379dfee29e100040"
PATCH_REPO = "5bf3b31e8d370d9d5f550ef6bc8bf03410d0de9c"
PINS = {
    "p1": (264393, "783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71"),
    "p2": (294462, "f232f697561eab2f94d77c2c5983e7fc70e742335fee02a689ab053fc146ad37"),
    "manifest": (13281, "3c540ee6b781ebc0534b4b38fcfaadd75b42310abc3658bec1fcc430fe94b568"),
    "header": (694, "07637270fa87625f8701c2252790113eb7c4e8bdb4b38985e8ed15f5ec542077"),
}
HEADER = "ggml/include/ggml-boom-io.h"
GIB = 1 << 30
BATCH = 16 << 20
RATE = 96 << 20  # conservative logical interval, NOT a physical device guarantee
HOME = Path(__file__).absolute().parent
OUT = HOME / "source-only-v134"
VIEW = OUT / "object-view"
SRC = OUT / "tree"
STATE = OUT / "verified-source.json"
HEAD = b"ref: refs/heads/unborn\n"
WINDOWS_GIT_SHA = "cab4c4eea1d869cf9f7be73868dc9a90ad2df1b1b673e5f8c8714a576c25ea96"
EXEC = "git.exe" if os.name == "nt" else "git"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def h(data):
    return hashlib.sha256(data).hexdigest()


def compact(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def regular(p, directory=False, single=False):
    st = os.lstat(p)
    need(not getattr(st, "st_file_attributes", 0) & 0x400, "reparse point")
    need((stat.S_ISDIR if directory else stat.S_ISREG)(st.st_mode), "non-regular path")
    if single:
        need(st.st_nlink == 1, "multiply linked output")
    return st


def local(p, directory=False):
    p = Path(p)
    need(p.is_absolute() and ".." not in p.parts, "only absolute local paths")
    if os.name == "nt":
        need(re.fullmatch(r"[a-zA-Z]:", p.drive), "non-local path")
        need(ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(p.anchor)) == 3,
             "expected fixed local drive")
    for d in reversed(p.parents):
        regular(d, True)
    need(all(":" not in x and not x.endswith((" ", ".")) for x in p.parts[1:]), "unsafe component")
    regular(p, directory)
    return p


def read_exact(p, size, sha=None, single=False):
    need(regular(p, single=single).st_size == size, "unexpected size")
    with p.open("rb") as f:
        data = f.read(size + 1)
    need(len(data) == size and (sha is None or h(data) == sha), "file hash mismatch")
    return data


def write_new(p, data):
    regular(p.parent, True)
    with p.open("xb") as f:
        need(f.write(data) == len(data), "short write")
    regular(p, single=True)


def safe_rel(rel):
    p = PurePosixPath(rel)
    need(rel and not p.is_absolute() and str(p) == rel and p.parts, "unsafe source path")
    for x in p.parts:
        need(x not in (".", "..") and x.casefold() != ".git" and not x.endswith((" ", "."))
             and not re.search(r'[\\:<>"|?*\x00-\x1f]', x)
             and not re.fullmatch(r"(?i)(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?", x),
             "unsafe source component")
    return rel


def blocks(patch):
    result = {}
    chunks = re.split(br"(?m)(?=^diff --git )", patch)
    need(chunks.pop(0) == b"", "patch preamble")
    for chunk in chunks:
        m = re.match(br"diff --git a/([^\n ]+) b/\1\n", chunk)
        need(m, "bad diff header")
        name = safe_rel(m[1].decode("utf-8"))
        need(name not in result, "duplicate diff path")
        result[name] = chunk
    return result


def pins(args):
    buf = {k: read_exact(local(getattr(args, k)), n, digest) for k, (n, digest) in PINS.items()}
    man = json.loads(buf["manifest"])
    need(man["pinned_sha"] == BASE and man["patch_sha256"] == PINS["p2"][1],
         "wrong manifest origin")
    spec = {safe_rel(x["path"]): (x["worktree_status"], x["bytes"], x["sha256"])
            for x in man["files"]}
    need(len(spec) == len(man["files"]) == 64 and spec[HEADER] == ("??", *PINS["header"]),
         "wrong manifest set")
    mod = {k for k in spec if spec[k][0] == "M"}
    added = {k for k in spec if spec[k][0] == "??"} - {HEADER}
    need(len(mod) == 52 and len(added) == 11 and set(blocks(buf["p2"])) == mod,
         "unexpected rollup paths")
    # p1 and p2 are both based on BASE. Never apply the p1 modifications.
    sel = {k: v for k, v in blocks(buf["p1"]).items() if b"\nnew file mode 100644\n" in v}
    need(set(sel) == added, "unexpected donor paths")
    for key, block in sel.items():
        lines = block.split(b"\n")
        need(lines[-1] == b"" and lines[3] == b"--- /dev/null" and
             lines[4] == b"+++ b/" + key.encode() and
             re.fullmatch(br"@@ -0,0 \+1,\d+ @@", lines[5]) and
             all(x.startswith(b"+") for x in lines[6:-1]), "bad donor hunk")
        data = b"".join(x[1:] + b"\n" for x in lines[6:-1])
        need((len(data), h(data)) == spec[key][1:], "donor data mismatch")
    return spec, buf["p2"], b"".join(sel.values()), buf["header"]


def check_store(store):
    local(store, True)
    need(store.name == "objects" and store.parent.name == ".git", "expected trusted .git/objects")
    need(not HOME.is_relative_to(store.parent.parent), "keep staging outside owner repository")
    for sub in ("info", "pack"):
        d = store / sub
        if os.path.lexists(d):
            regular(d, True)
            for x in d.iterdir():
                if sub == "info" and x.name.casefold() == "commit-graphs":
                    regular(x, True)
                    for entry in x.iterdir():
                        regular(entry)
                    continue
                need(x.name.casefold() not in ("alternates", "http-alternates", "multi-pack-index.d")
                     and not x.name.casefold().endswith(".promisor"), "external or promisor store")
                regular(x)
    for d in store.iterdir():
        if re.fullmatch("[a-fA-F0-9]{2}", d.name):
            regular(d, True)
            # Check only metadata: no reading any unrelated working file or blob.
            for f in d.iterdir():
                regular(f)


def limit_cpu():
    # Own staging process and inherited Git only, never another program.
    if os.name == "nt":
        dll = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = ctypes.c_void_p(-1)
        proc, system = ctypes.c_size_t(), ctypes.c_size_t()
        need(dll.GetProcessAffinityMask(handle, ctypes.byref(proc), ctypes.byref(system)),
             "no CPU affinity")
        first = proc.value & -proc.value
        need(first and dll.SetProcessAffinityMask(handle, ctypes.c_size_t(first)), "CPU affinity")
        need(dll.GetProcessAffinityMask(handle, ctypes.byref(proc), ctypes.byref(system))
             and proc.value == first, "CPU affinity verification")
    elif hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    else:
        raise ValueError("unsupported affinity platform")


def view_ok():
    # Empty private bare view: never use the owner's config, hooks, refs or index.
    regular(VIEW, True)
    need(set(x.name for x in VIEW.iterdir()) == {"HEAD", "objects", "refs"}, "object view altered")
    for d in (VIEW / "objects", VIEW / "refs"):
        regular(d, True)
        need(not any(d.iterdir()), "unexpected private repository metadata")
    need(read_exact(VIEW / "HEAD", len(HEAD), single=True) == HEAD, "HEAD changed")


def git(args, command, stdin=b"", patch=False):
    view_ok()
    env = {
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1",
        "GIT_ALLOW_PROTOCOL": "", "GIT_NO_REPLACE_OBJECTS": "1", "LC_ALL": "C",
        "GIT_CEILING_DIRECTORIES": str(OUT), "PATH": str(args.git.parent),
    }
    if os.name == "nt":
        env["SystemRoot"] = str(local(Path("C:/Windows"), True))
        env["PATH"] += os.pathsep + str(Path(env["SystemRoot"]) / "System32")
    argv = [str(args.git), "--no-pager", "--no-replace-objects",
            "-c", "core.fsmonitor=false", "-c", "core.autocrlf=false",
            "-c", "core.hooksPath=" + str(VIEW / "refs"),
            "-c", "protocol.allow=never", "-c", "maintenance.auto=false", "-c", "gc.auto=0",
            "-c", "pack.threads=1", "-c", "core.preloadindex=false"]
    if patch:
        need(command[0] == "apply" and not os.path.lexists(SRC / ".git"), "no inherited git repo")
    else:
        env["GIT_OBJECT_DIRECTORY"] = str(args.objects)
        argv += ["--git-dir=" + str(VIEW), "-c", "core.bare=true"]
    # Checked for every native command, including both --check and both apply.
    r = subprocess.run(argv + list(command), input=stdin, shell=False, env=env,
                       cwd=SRC if patch else OUT, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=60, check=True)
    return r.stdout


def catalog(args):
    oid = git(args, ["rev-parse", "--verify", BASE + "^{tree}"]).strip().decode("ascii")
    need(oid == TREE, "unexpected upstream tree")
    rows = git(args, ["ls-tree", "-r", "-z", "-l", "--full-tree", TREE]).split(b"\0")
    need(len(rows) == 4896 and rows.pop() == b"", "upstream file count")
    result = {}
    seen = set()
    for row in rows:
        meta, raw = row.split(b"\t", 1)
        mode, kind, oid, size = meta.decode("ascii").split()
        rel = safe_rel(raw.decode("utf-8"))
        need(kind == "blob" and mode in ("100644", "100755") and
             re.fullmatch(r"[a-f0-9]{40}", oid) and 0 <= int(size) <= BATCH and
             rel.casefold() not in seen, "wrong upstream record")
        seen.add(rel.casefold())
        result[rel] = (mode, int(size), oid)
    canonical = sorted((name, *meta) for name, meta in result.items())
    need(h(compact(canonical)) == LIST and sum(x[1] for x in result.values()) == 201412740,
         "upstream object inventory mismatch")
    return result


def blob_id(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def batches(index):
    buf, count = [], 0
    for name in sorted(index):
        mode, n, oid = index[name]
        if buf and (count + n > BATCH or len(buf) >= 500):
            yield buf, count
            buf, count = [], 0
        buf.append((name, mode, n, oid))
        count += n
    if buf:
        yield buf, count


def source_export(args, index):
    for entries, n in batches(index):
        started = time.monotonic()
        q = "".join(oid + "\n" for _, _, _, oid in entries).encode("ascii")
        raw = git(args, ["cat-file", "--batch"], q)
        pos = 0
        for rel, mode, size, oid in entries:
            prefix = f"{oid} blob {size}\n".encode("ascii")
            need(raw.startswith(prefix, pos), "unexpected object")
            pos += len(prefix)
            data = raw[pos:pos+size]
            pos += size
            need(len(data) == size and raw[pos:pos+1] == b"\n" and blob_id(data) == oid,
                 "invalid source object")
            pos += 1
            dst = SRC / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            local(dst.parent, True)
            write_new(dst, data)
            if os.name != "nt":
                dst.chmod(int(mode[-3:], 8))
        need(pos == len(raw), "extra object data")
        time.sleep(max(0, 2 * n / RATE - (time.monotonic() - started)))


def scan(index, spec):
    # Re-enumerate actual filesystem including ignored, hidden and empty folders.
    expected = set(index) | set(spec)
    parents = {prefix.as_posix() for k in expected for prefix in PurePosixPath(k).parents}
    files, dirs = set(), set()
    def descend(path):
        regular(path, True)
        rel = path.relative_to(SRC).as_posix()
        need(rel in parents, "unexpected directory")
        dirs.add(rel)
        for p in path.iterdir():
            st = os.lstat(p)
            if stat.S_ISDIR(st.st_mode):
                descend(p)
            else:
                regular(p, single=True)
                name = p.relative_to(SRC).as_posix()
                need(name in expected, "unexpected source file")
                files.add(name)
    descend(SRC)
    need(files == expected and dirs == parents, "incomplete source tree")
    return sorted(files)


def validate(index, spec):
    records, used = [], 0
    started = time.monotonic()
    for name in scan(index, spec):
        dst = SRC / name
        mode = index[name][0] if name in index else "100644"
        if os.name != "nt":
            need(stat.S_IMODE(os.lstat(dst).st_mode) == int(mode[-3:], 8), "source mode")
        if name in spec:
            status, size, digest = spec[name]
            need((name in index) == (status == "M"), "manifest status mismatch")
            data = read_exact(dst, size, digest, single=True)
            if name in index:
                need(blob_id(data) != index[name][2], "expected modified content")
        else:
            _, size, oid = index[name]
            data = read_exact(dst, size, single=True)
            need(blob_id(data) == oid, "changed upstream file")
        records.append([name, mode, size, h(data)])
        used += len(data)
        if used >= BATCH:
            time.sleep(max(0, used / RATE - (time.monotonic() - started)))
            used, started = 0, time.monotonic()
    need(len(records) == 4907, "unexpected output count")
    return h(compact(records))


def verified_patch(args, patch):
    for op in (["apply", "--check", "--whitespace=nowarn", "-"],
               ["apply", "--whitespace=nowarn", "-"]):
        result = git(args, op, patch, patch=True)
        need(result == b"", "unexpected apply output")


def preflight(args):
    if os.name == "nt":
        need(args.git == Path("C:/Program Files/Git/mingw64/bin/git.exe") and
             args.objects == Path("E:/qwen4-boom-llama.cpp/.git/objects") and
             args.header in (Path("E:/qwen4-boom-llama.cpp-v13-worktree") / HEADER,
                             Path("E:/qwen4-boom-llama.cpp-paced-v9") / HEADER) and
             HOME.is_relative_to(Path("E:/qwen4-boom-assistant/rx570-guarded-20261214"))
             and HOME != Path("E:/qwen4-boom-assistant/rx570-guarded-20261214"), "unapproved location")
    elif not (sys.platform == "linux" and args.git == Path("/usr/bin/git")):
        raise ValueError("unapproved Git")
    local(HOME, True)
    script = local(Path(__file__).absolute())
    src_hash = h(read_exact(script, regular(script).st_size))
    need(shutil.disk_usage(HOME).free >= 2 * GIB, "less than 2 GiB free")
    if args.verify:
        local(OUT, True)
        local(SRC, True)
        local(STATE)
        need(set(p.name for p in OUT.iterdir()) == {SRC.name, VIEW.name, STATE.name},
             "unexpected stage output")
        view_ok()
    else:
        need(not os.path.lexists(OUT), "fresh diagnostic directory required")
    g = local(args.git)
    size = regular(g).st_size
    need(g.name == EXEC and 0 < size < (32 << 20), "unexpected Git tool")
    git_hash = h(read_exact(g, size))
    if os.name == "nt":
        need(git_hash == WINDOWS_GIT_SHA, "unexpected Git SHA")
    pieces = pins(args)
    check_store(args.objects)
    return src_hash, git_hash, pieces


def action(args):
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, "run Python with -I -B")
    src_hash, git_hash, (spec, rollup, donor, header) = preflight(args)
    if args.preflight:
        return {"result": "INPUTS_ONLY_NO_GIT_EXECUTED", "build": False,
                "p2_paths": 52, "donor_paths": 11, "approved_header": True,
                "script": src_hash, "git": git_hash}
    limit_cpu()
    if args.stage:
        OUT.mkdir(mode=0o700)
        VIEW.mkdir()
        for sub in ("objects", "refs"):
            (VIEW / sub).mkdir()
        write_new(VIEW / "HEAD", HEAD)
        SRC.mkdir()
    index = catalog(args)
    need(all((k in index) == (v[0] == "M") for k, v in spec.items()), "bad baseline")
    if args.stage:
        source_export(args, index)
        verified_patch(args, rollup)
        verified_patch(args, donor)
        write_new(SRC / HEADER, header)
    output = validate(index, spec)
    view_ok()
    receipt = {
        "schema": "boom.repaired-source-only.v1", "result": "SOURCE_VERIFIED_ONLY",
        "build": False, "runtime": False, "release": False, "upstream": BASE, "tree": TREE,
        "upstream_catalog_sha256": LIST, "patch_commit": PATCH_REPO,
        "inputs": PINS, "script": src_hash, "git": git_hash, "donor_subset_sha256": h(donor),
        "p2_paths": 52, "donor_paths": 11, "other_header_paths": 1,
        "changed": {k: list(v) for k, v in spec.items()}, "files": 4907,
        "output_map_sha256": output,
        "output_map_format": "sha256(json(ascii,compact,sorted rows [path,git_mode,size,sha256]))",
    }
    value = compact(receipt) + b"\n"
    if args.stage:
        need(set(p.name for p in OUT.iterdir()) == {SRC.name, VIEW.name}, "unexpected stage output")
        write_new(STATE, value)
    need(read_exact(STATE, len(value), single=True) == value, "invalid source receipt")
    return {"result": "REVERIFIED_SOURCE_ONLY" if args.verify else "STAGED_SOURCE_ONLY",
            "build": False, "runtime": False, "release": False, "files": 4907,
            "changed": 64, "sources_sha256": output, "receipt_sha256": h(value)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    for op in ("stage", "verify", "preflight"):
        mode.add_argument("--" + op, action="store_true")
    for name in ("objects", "git", "p1", "p2", "manifest", "header"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        result = action(args)
    except Exception as exc:
        # Never echo unrelated config, environment, paths, command stdout or source data.
        reason = "native operation" if isinstance(exc, subprocess.CalledProcessError) else (
            str(exc) if type(exc) is ValueError and re.fullmatch(r"[A-Za-z0-9 ._-]{1,70}", str(exc))
            else type(exc).__name__)
        print(json.dumps({"result": "BLOCKED", "build": False, "cause": reason,
                          "rc": getattr(exc, "returncode", None)}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
