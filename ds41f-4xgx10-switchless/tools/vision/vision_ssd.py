"""Single-writer SSD LRU for BF16 image rows. Calls run under the encoder lock."""
import fcntl
import hashlib
import os
import re
import stat
import struct
import tempfile
from collections import OrderedDict
from pathlib import Path

HEADER = struct.Struct("<8s32s5I")
MAGIC = b"DSVROW01"
ROW_BYTES = 5120 * 2
NAME = re.compile(r"[0-9a-f]{64}\.rows")
TMP = re.compile(r"\.rowtmp-[a-z0-9_]+")
MAX_ROWS = 4096

def fingerprint(model, revision, script):
    """Separate checkpoints, processor versions and kernel settings."""
    base = Path(model)
    h = hashlib.sha256()
    for value in (str(model), revision, os.environ.get("VISION_SDPA_REF","0"),
                  os.environ.get("VISION_RECOVER_TRUNCATED_JPEG","1")):
        h.update(value.encode()+b"\0")
    for path in (Path(script), Path(__file__), base/"model.safetensors.index.json",
                 base/"inference/config.json", base/"inference/image_processor.py",
                 base/"inference/vision.py", Path(script).with_name("jpeg_recovery.py")):
        h.update(hashlib.sha256(path.read_bytes()).digest())
    for path in sorted(base.glob("*.safetensors")):
        s=path.stat()
        h.update(f"{path.name}:{s.st_size}:{s.st_mtime_ns}\0".encode())
    return h.digest()


def _release(fd):
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


class VisionSSD:
    def __init__(self, root, limit, namespace, log=print):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = self.root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise PermissionError("expected a private, owned cache directory")
        self.lock = os.open(self.root,os.O_DIRECTORY|os.O_RDONLY|os.O_NOFOLLOW)
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            os.close(self.lock)
            raise
        self.limit, self.namespace, self.log = limit, namespace, log
        self.block = os.statvfs(self.root).f_frsize
        files = []
        with os.scandir(self.root) as it:
            for f in it:
                if not f.is_file(follow_symlinks=False):
                    continue
                if TMP.fullmatch(f.name):
                    os.unlink(f.path)
                elif NAME.fullmatch(f.name):
                    st = f.stat(follow_symlinks=False)
                    files.append((st.st_mtime_ns,f.name,self._cost(st.st_size)))
        self.lru = OrderedDict((name,n) for _,name,n in sorted(files))
        self.used = sum(self.lru.values())
        self._trim(0)
        log(f"vision SSD ready: {len(self.lru)} entries, {self.used} bytes, limit {limit} bytes")

    def _cost(self,n):
        return (n+self.block-1)//self.block*self.block

    def _remove(self,name):
        (self.root/name).unlink(missing_ok=True)
        self.used -= self.lru.pop(name,0)

    def _trim(self,extra):
        while self.lru and self.used + extra > self.limit:
            self._remove(next(iter(self.lru)))

    def _key(self, key):
        # Match the encoder's RAM key. Different cap values can yield different grids
        # for the same image, even when using the same revision and processor.
        if isinstance(key, tuple):
            digest, cap = key
            key = digest + struct.pack("<Q", cap)
        return hashlib.sha256(self.namespace + key).digest()

    def get(self,key):
        ident = self._key(key)
        name = ident.hex()+".rows"
        if name not in self.lru:
            return None
        try:
            path = self.root/name
            fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
            with os.fdopen(fd,'rb') as f:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
                    raise ValueError("invalid cache file")
                head = f.read(HEADER.size)
                magic,saved,rows,vh,vw,h,w = HEADER.unpack(head)
                if (magic!=MAGIC or saved!=ident or not 0<rows<=MAX_ROWS
                    or min(vh,vw,h,w)<1 or max(vh,vw,h,w)>MAX_ROWS
                    or rows!=h*(w+1)+2 or st.st_size!=HEADER.size+rows*ROW_BYTES+32):
                    raise ValueError("invalid image metadata")
                blob = f.read(rows*ROW_BYTES)
                digest = hashlib.sha256(head)
                digest.update(blob)
                if f.read(32)!=digest.digest():
                    raise ValueError("damaged image rows")
                _release(fd)
            self.lru.move_to_end(name)
            os.utime(path,follow_symlinks=False)
            return dict(rows=rows, grid=(vh, vw, h, w), blob=blob)
        except (OSError,ValueError,struct.error) as e:
            self.log(f"vision SSD miss: {type(e).__name__}")
            try:
                self._remove(name)
            except OSError:
                pass
            return None

    def put(self,key,entry):
        ident = self._key(key)
        name = ident.hex()+".rows"
        if name in self.lru:
            self.lru.move_to_end(name)
            return
        blob,grid,rows = entry["blob"],entry["grid"],entry["rows"]
        n = self._cost(HEADER.size+len(blob)+32)
        if (n>self.limit or not 0<rows<=MAX_ROWS or len(blob)!=rows*ROW_BYTES
                or rows!=grid[2]*(grid[3]+1)+2):
            return
        tmp = None
        try:
            self._trim(n)
            header = HEADER.pack(MAGIC,ident,rows,*grid)
            checksum = hashlib.sha256(header)
            checksum.update(blob)
            fd,tmp = tempfile.mkstemp(dir=self.root,prefix=".rowtmp-")
            with os.fdopen(fd,"wb") as f:
                f.write(header)
                f.write(blob)
                f.write(checksum.digest())
                f.flush()
                os.fdatasync(fd) if hasattr(os,"fdatasync") else os.fsync(fd)
                _release(fd)
            os.replace(tmp,self.root/name)
            tmp=None
            self.lru[name]=n
            self.used+=n
        except OSError as e:
            self.log(f"vision SSD write skipped: errno={e.errno}")
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
