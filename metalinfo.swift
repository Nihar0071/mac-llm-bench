import Metal
let d = MTLCreateSystemDefaultDevice()!
let gb = 1024.0*1024*1024
print("GPU:", d.name)
print(String(format:"recommendedMaxWorkingSetSize: %.1f GB", Double(d.recommendedMaxWorkingSetSize)/gb))
print(String(format:"maxBufferLength: %.1f GB", Double(d.maxBufferLength)/gb))
print("hasUnifiedMemory:", d.hasUnifiedMemory)
print("supports bfloat (Apple9+):", d.supportsFamily(.apple9))
