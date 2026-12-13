import os, fcntl, time, random, sys, mmap, ctypes
from concurrent.futures import ThreadPoolExecutor
path=sys.argv[1]; size=os.path.getsize(path); libc=ctypes.CDLL(None)
fd=os.open(path,os.O_RDONLY); fcntl.fcntl(fd,48,1)  # F_NOCACHE
m=mmap.mmap(fd,size,access=mmap.ACCESS_COPY); base=ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(m)))
pg=16384; n=size//pg
def resident():
    vec=(ctypes.c_char*n)(); libc.mincore(base,ctypes.c_size_t(size),vec); return vec.raw
REG=16<<20; ppr=REG//pg
r=resident()
cold=[i for i in range(size//REG) if not any(b&1 for b in r[i*ppr:(i+1)*ppr])]
print(f"cold 16MB regions: {len(cold)} ({len(cold)*16/1024:.1f} GB)")
random.shuffle(cold); pool=cold[:]
used=set()
def take_all(chunk, count):
    rr=resident(); cp=chunk//pg; out=[]
    idx=list(range(size//chunk)); random.shuffle(idx)
    for i in idx:
        lo=i*chunk
        if any(lo<u+ul and u<lo+chunk for (u,ul) in ()): pass
        if (lo,chunk) in used: continue
        if any(b&1 for b in rr[i*cp:(i+1)*cp]): continue
        out.append(lo); used.add((lo,chunk))
        if len(out)>=count: break
    return out
def run(chunk, th, nbytes):
    offs=take_all(chunk, nbytes//chunk)
    t=time.perf_counter()
    with ThreadPoolExecutor(th) as ex: list(ex.map(lambda o: os.pread(fd,chunk,o),offs))
    dt=time.perf_counter()-t
    return len(offs)*chunk/dt/1e9
for chunk in (1<<20, 4<<20, 16<<20):
    for th in (1,4,8,16):
        print(f"cold random read chunk {chunk>>20:2d} MB, {th:2d} threads: {run(chunk,th,512<<20):5.1f} GB/s")
r2=resident(); print(f"cache after test: {sum(1 for b in r2 if b&1)*pg/2**30:.1f} GB (was {sum(1 for b in r if b&1)*pg/2**30:.1f})")
