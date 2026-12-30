"""Small Linux-namespace harness for MBPP; no workspace/home/network exposed."""
import json
import os
import re
import signal
import subprocess
import tempfile

# Runs only inside new user/mount/PID/network namespaces. All system mounts are
# read-only. The empty temporary root is unmounted by namespace teardown.
SHELL=r'''
set -eu
mount --make-rprivate /
mount -t tmpfs -o size=32m,mode=755 tmpfs "$1"
mkdir -p "$1/usr" "$1/lib" "$1/lib64" "$1/bin" "$1/tmp"
for part in usr lib lib64 bin; do
    mount --bind "/$part" "$1/$part"
    mount -o remount,bind,ro "$1/$part"
done
exec chroot "$1" /usr/bin/python3 -I -S -c "$2"
'''

WORKER=r'''
import contextlib, io, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU,(2,2))
resource.setrlimit(resource.RLIMIT_AS,(512*1024*1024,512*1024*1024))
resource.setrlimit(resource.RLIMIT_FSIZE,(1024*1024,1024*1024))
resource.setrlimit(resource.RLIMIT_NOFILE,(32,32))
resource.setrlimit(resource.RLIMIT_NPROC,(0,0))
task=json.load(sys.stdin)
try:
    scope={'__name__':'__main__'}
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        exec(compile(task['setup'],'<setup>','exec'),scope)
        exec(compile(task['code'],'<candidate>','exec'),scope)
        for test in task['tests']:exec(compile(test,'<test>','exec'),scope)
    result={'passed':True}
except BaseException as exc:
    result={'passed':False,'error':type(exc).__name__+': '+str(exc)[:300]}
print(json.dumps(result))
'''


def extract_code(text):
    blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)```',text,flags=re.S|re.I)
    return '\n\n'.join(blocks) if blocks else text.strip()


def run_code(code,tests,setup=''):
    with tempfile.TemporaryDirectory(prefix='task_neuron_code_') as directory:
        cmd=['unshare','-Urmpfn','sh','-c',SHELL,'sandbox',directory,WORKER]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            text=True,start_new_session=True,env={'PATH':'/usr/bin:/bin:/usr/sbin:/sbin','LANG':'C.UTF-8'})
        try:
            stdout,stderr=proc.communicate(json.dumps(dict(code=code,setup=setup,tests=tests)),timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.communicate()
            return dict(passed=False,error='wall_timeout')
        if proc.returncode:return dict(passed=False,error=f'process_exit:{proc.returncode}',stderr=stderr[:500])
        try:return json.loads(stdout)
        except ValueError:return dict(passed=False,error='invalid_worker_output',stdout=stdout[:500],stderr=stderr[:500])


if __name__=='__main__':
    checks=[('arithmetic','def f(x): return x+1',['assert f(2)==3']),
        ('no_host','import os',['assert not os.path.exists("/data1")','assert not os.path.exists("/home")']),
        ('readonly','import os\ntry:\n open("/usr/should_not_exist", "w")\n raise AssertionError("writable")\nexcept OSError:\n pass',[]),
        ('no_network','import socket\ns=socket.socket(); s.settimeout(0.1)\ntry:\n s.connect(("1.1.1.1",443))\n raise AssertionError("network reachable")\nexcept OSError:\n pass',[])]
    for name,code,tests in checks:
        result=run_code(code,tests);print(name,result);assert result['passed'],result
