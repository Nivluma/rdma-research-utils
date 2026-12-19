"""Bound one research process group on a Mac. Run inside the session folder."""
import os, re, resource, shutil, signal, subprocess as sp, sys, time
from pathlib import Path

END = 1797378625
def sample():
    pressure = int(sp.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level'], timeout=2))
    swap = sp.check_output(['sysctl','-n','vm.swapusage'], text=True, timeout=2)
    used = float(re.search(r'used =\s*([0-9.]+)M', swap)[1])
    free = shutil.disk_usage('.').free
    if pressure != 1 or free < 20*2**30:
        raise RuntimeError((pressure, used, free))
    return used

class SwapTrend:
    """Stop on three consecutive minutes of sampled swap growth."""
    def __init__(self,start,base):
        self.at,self.previous=start,base
        self.rises=0
        self.peak=base
    def observe(self,now,used):
        self.peak=max(self.peak,used)
        if now-self.at<60:return
        self.rises=self.rises+1 if used>self.previous else 0
        self.at,self.previous=now,used
        if self.rises>=3:raise RuntimeError(('sustained swap growth',used))

class Thermal:
    def __init__(self):
        self.next=0
        self.peak=-1
    def check(self,now):
        if now<self.next:return
        level=int(sp.check_output(['./thermal-sample'],timeout=2))
        self.peak=max(self.peak,level)
        self.next=now+15
        if level not in (0,1):raise RuntimeError(('thermal',level))

def stop(*_):
    raise SystemExit(124)

def finish_group(p):
    # A Darwin process group with just an unreaped zombie can give EPERM
    # to the second signal. Reap our direct child and verify the group is
    # empty before accepting that error. Never ignore a surviving process.
    try:
        os.killpg(p.pid,signal.SIGTERM)
        time.sleep(0.15)
        p.poll()
        os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        if p.poll() is None:
            raise
        rows=sp.check_output(['ps','-axo','pgid=,state='],text=True,timeout=2)
        if any(int(group)==p.pid and not state.startswith('Z')
               for group,state in (line.split() for line in rows.splitlines() if line.strip())):
            raise
        print('guard signal denied after exit, no live group members',file=sys.stderr)
    p.wait(timeout=2)

def main():
    deadline = min(END, int(sys.argv[1]), time.time()+int(sys.argv[2]))
    run_dir = os.environ.get('NIVLUMA_GUARD_DIR')
    if (deadline <= time.time()+5 or not run_dir or not Path(run_dir).is_absolute()
            or Path.cwd() != Path(run_dir)):
        raise SystemExit('invalid deadline or directory')
    heat=Thermal()
    if sys.platform=="darwin":heat.check(time.monotonic())
    base = sample()
    trend=SwapTrend(time.monotonic(),base)
    for sig in (signal.SIGALRM,signal.SIGHUP,signal.SIGTERM,signal.SIGINT):
        signal.signal(sig, stop)
    signal.setitimer(signal.ITIMER_REAL, max(0.01,deadline-time.time()-3))
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (512*2**20,512*2**20))
    resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[2])*6, int(sys.argv[2])*6+1))
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',VECLIB_MAXIMUM_THREADS='3',OMP_NUM_THREADS='2',TMPDIR=str(Path.cwd()))
    p = sp.Popen(sys.argv[3:], start_new_session=True, stdin=sp.DEVNULL)
    peak = 0
    started=time.monotonic()
    try:
        while p.poll() is None:
            swap = sample()
            if sys.platform=="darwin":heat.check(time.monotonic())
            trend.observe(time.monotonic(),swap)
            rss = sum(int(x.split()[1]) for x in sp.check_output(['ps','-axo','pgid=,rss='], text=True,timeout=2).splitlines() if x.split() and int(x.split()[0])==p.pid)
            peak = max(peak,rss)
            if rss > 5500*1024 or swap-base >= 32 or time.time() >= deadline-3:
                raise RuntimeError(('guard',rss,swap,base))
            try: p.wait(timeout=0.75)
            except sp.TimeoutExpired: pass
        return p.returncode
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        finish_group(p)
        end=sample()
        usage=resource.getrusage(resource.RUSAGE_CHILDREN)
        print('accounting node=%s elapsed_s=%.6f user_s=%.6f sys_s=%.6f inblock=%s oublock=%s free_bytes=%d' % (
            os.getenv('WG_GUARD_NODE','?'), time.monotonic()-started, usage.ru_utime, usage.ru_stime,
            usage.ru_inblock, usage.ru_oublock,shutil.disk_usage('.').free),file=sys.stderr)
        print('guard exit=%d sampled_peak_KiB=%d swap_start_MiB=%.2f end_MiB=%.2f node=%s peak_sampled_MiB=%.2f thermal_peak=%d' % (
            p.returncode,peak,base,end,os.getenv('WG_GUARD_NODE','unknown'),max(end,trend.peak),heat.peak),file=sys.stderr)
        if end-base>=32:
            raise RuntimeError(('final swap growth',end,base))
if __name__=='__main__':
    sys.exit(main())
