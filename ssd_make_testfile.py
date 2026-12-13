import os, fcntl, time, random, sys
from concurrent.futures import ThreadPoolExecutor
F_NOCACHE = 48
path = sys.argv[1]; size = 32<<30
blk = 64<<20; buf = os.urandom(blk)
if not os.path.exists(path) or os.path.getsize(path) != size:
    fd = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_TRUNC); fcntl.fcntl(fd, F_NOCACHE, 1)
    t=time.perf_counter()
    for _ in range(size//blk): os.write(fd, buf)
    os.fsync(fd); os.close(fd)
    print(f"seq write: {size/(time.perf_counter()-t)/1e9:5.1f} GB/s")
def open_nc():
    fd=os.open(path, os.O_RDONLY); fcntl.fcntl(fd, F_NOCACHE, 1); return fd
fd=open_nc()
def seq(threads, total=16<<30, blk=16<<20):
    offs=list(range(0,total,blk))
    t=time.perf_counter()
    with ThreadPoolExecutor(threads) as ex: list(ex.map(lambda o: os.pread(fd, blk, o), offs))
    return total/(time.perf_counter()-t)/1e9
for th in (1,4,8): print(f"seq read 16MB blocks, {th} threads: {seq(th):5.1f} GB/s")
def rnd(chunk, threads, n):
    maxo=(size-chunk)//16384
    offs=[random.randint(0,maxo)*16384 for _ in range(n)]
    t=time.perf_counter()
    with ThreadPoolExecutor(threads) as ex: list(ex.map(lambda o: os.pread(fd, chunk, o), offs))
    dt=time.perf_counter()-t
    return chunk*n/dt/1e9, dt/n*1e3*threads
print("random reads (like loading experts on demand):")
for chunk in (256<<10, 1<<20, 4<<20, 8<<20, 16<<20):
    for th in (1,8,16):
        n = max(64, min(2000, (4<<30)//chunk))
        gbs, lat = rnd(chunk, th, n)
        print(f"  chunk {chunk>>10:6d} KB  threads {th:2d}: {gbs:5.1f} GB/s  (~{lat:5.2f} ms/read)")
