import torch, time
dev = torch.device("mps")
def sync(): torch.mps.synchronize()
def bench(fn, it=20):
    fn(); sync()
    t=time.perf_counter()
    for _ in range(it): fn()
    sync(); return (time.perf_counter()-t)/it
# memory bandwidth: read+write copy of 2 GB, and read-only reduction
n = 1<<30  # 1G bf16 elems = 2 GB
a = torch.empty(n, dtype=torch.bfloat16, device=dev).fill_(1)
b = torch.empty_like(a)
t = bench(lambda: b.copy_(a))
print(f"copy bandwidth (r+w): {2*2*n/t/1e9:6.0f} GB/s")
t = bench(lambda: a.sum(dtype=torch.float32))
print(f"read bandwidth (sum): {2*n/t/1e9:6.0f} GB/s")
del a,b; torch.mps.empty_cache()
# matmul compute
for dt in (torch.float16, torch.bfloat16, torch.float32):
    N=8192
    x=torch.randn(N,N,dtype=dt,device=dev); y=torch.randn(N,N,dtype=dt,device=dev)
    t=bench(lambda: x@y, 10)
    print(f"matmul {str(dt):15s} {2*N**3/t/1e12:5.1f} TFLOPS")
# decode-like: matrix-vector (memory bound), bf16 weights 2048x(768*3) expert-ish, batched over many
W=torch.randn(16384,16384,dtype=torch.bfloat16,device=dev); v=torch.randn(16384,1,dtype=torch.bfloat16,device=dev)
t=bench(lambda: W@v, 50)
print(f"bf16 matvec (decode-style) effective: {W.numel()*2/t/1e9:6.0f} GB/s")
