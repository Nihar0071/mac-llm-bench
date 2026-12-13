import Metal; import Foundation
func sh(_ c:String)->String{let p=Process();p.launchPath="/bin/zsh";p.arguments=["-c",c];let o=Pipe();p.standardOutput=o;try! p.run();p.waitUntilExit();return String(data:o.fileHandleForReading.readDataToEndOfFile(),encoding:.utf8)!}
func vm(_ k:String)->Double{let s=sh("vm_stat | grep '\(k):' | awk '{print $NF}'");return (Double(s.trimmingCharacters(in:.whitespacesAndNewlines).replacingOccurrences(of:".",with:"")) ?? 0)*16384/1073741824}
func swap()->Double{Double(sh("sysctl vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\\1/'").trimmingCharacters(in:.whitespacesAndNewlines))!/1024}
func lvl()->Int{Int(sh("sysctl -n kern.memorystatus_vm_pressure_level").trimmingCharacters(in:.whitespacesAndNewlines))!}
func footprint()->Double{var i=task_vm_info_data_t();var n=mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size/4)
 _=withUnsafeMutablePointer(to:&i){$0.withMemoryRebound(to:integer_t.self,capacity:Int(n)){task_info(mach_task_self_,task_flavor_t(TASK_VM_INFO),$0,&n)}};return Double(i.phys_footprint)/1073741824}
let d=MTLCreateSystemDefaultDevice()!; let step=2<<30
let rnd=UnsafeMutableRawPointer.allocate(byteCount:64<<20,alignment:16384); arc4random_buf(rnd,64<<20)
let s0=(swap(),vm("Pages stored in compressor")); print(String(format:"start: free %.1f GB, compressed %.1f GB, swap %.1f GB",vm("Pages free"),s0.1,s0.0))
var bufs:[MTLBuffer]=[]
while true {
  guard let b=d.makeBuffer(length:step,options:.storageModeShared) else {print("Metal refused buffer at \(bufs.count*2) GB");break}
  let p=b.contents(); var o=0; var salt:UInt64=UInt64(bufs.count)
  while o<step { memcpy(p+o,rnd,64<<20); (p+o).storeBytes(of:salt,as:UInt64.self); salt&+=1; o+=64<<20 }
  bufs.append(b); sleep(2)
  let sw=swap(), cp=vm("Pages stored in compressor"), lv=lvl()
  print(String(format:"%3d GB held | footprint %5.1f GB | GPU alloc %5.1f GB | free %5.1f GB | compressed %5.1f GB | swap %4.1f GB | pressure %d",bufs.count*2,footprint(),Double(d.currentAllocatedSize)/1073741824,vm("Pages free"),cp,sw,lv))
  if lv>1 || sw-s0.0>0.3 || cp-s0.1>2.0 { print("STOP: macOS started compressing/swapping at \(bufs.count*2) GB"); break }
  if bufs.count*2>=46 { print("STOP: safety cap"); break }
}
bufs.removeAll(); sleep(3); print(String(format:"after release: free %.1f GB, swap %.1f GB, pressure %d",vm("Pages free"),swap(),lvl()))
