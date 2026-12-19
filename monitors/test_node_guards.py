"""Exercise safety logic on Linux with deterministic Mac API readings.
Only use a fake process group. Never signal a real process.
"""
import os
from unittest import TestCase,main
from unittest.mock import patch,Mock
from types import SimpleNamespace
from contextlib import ExitStack
from pathlib import Path
import node_guard as g

class Resources(TestCase):
    def test_pressure(self):
        with patch.object(g.sp,'check_output',side_effect=[b'2','used = 40.0M']), patch.object(g.shutil,'disk_usage',return_value=SimpleNamespace(free=30*2**30)):
            with self.assertRaises(RuntimeError):g.sample()
    def test_disk(self):
        with patch.object(g.sp,'check_output',side_effect=[b'1','used = 40.0M']), patch.object(g.shutil,'disk_usage',return_value=SimpleNamespace(free=19*2**30)):
            with self.assertRaises(RuntimeError):g.sample()
    def run_mock(self,swap=0,rss=1,pressure_error=False,end=15):
        with ExitStack() as c:
            def mock(obj,name,**kw): return c.enter_context(patch.object(obj,name,**kw))
            mock(g.sys,'argv',new=['guard',str(g.END),str(end),'fake'])
            mock(g.time,'time',return_value=g.END-10)
            mock(g.time,'sleep')
            mock(Path,'cwd',return_value=Path('/test/guard-run'))
            mock(g.resource,'setrlimit')
            c.enter_context(patch.dict(g.os.environ,{'NIVLUMA_GUARD_DIR':'/test/guard-run'}))
            mock(g.signal,'signal')
            timer=mock(g.signal,'setitimer')
            kill=mock(g.os,'killpg')
            mock(g.sp,'check_output',return_value=f'999 9000000\n42 {rss}\n')
            group=Mock(pid=42,returncode=0)
            group.poll.side_effect=[None,0,0]
            start=mock(g.sp,'Popen',return_value=group)
            mock(g,'sample',side_effect=[0,RuntimeError() if pressure_error else swap,0])
            if pressure_error or rss>5500*1024 or swap>=32:
                with self.assertRaises(RuntimeError):g.main()
            elif end<6:
                with self.assertRaises(SystemExit):g.main()
                start.assert_not_called()
                return
            else:self.assertEqual(g.main(),0)
            self.assertEqual(timer.call_args_list[0].args[1],7)
            self.assertTrue(start.call_args.kwargs['start_new_session'])
            self.assertEqual([v.args[0] for v in kill.call_args_list],[42,42])
    def test_cleanup(self):
        group=Mock(pid=42)
        with patch.object(g.os,'killpg',side_effect=[None,PermissionError()]*4), \
                patch.object(g.time,'sleep'),patch.object(g.sp,'check_output') as ps:
            group.poll.return_value=-15
            ps.return_value='17 S\n42 Z\n'
            g.finish_group(group)
            group.wait.assert_called_once_with(timeout=2)
            ps.return_value='17 S\n42 R\n'
            with self.assertRaises(PermissionError):g.finish_group(group)
            group.poll.return_value=None
            ps.return_value='17 S\n'
            with self.assertRaises(PermissionError):g.finish_group(group)
            group.poll.return_value=-15
            ps.side_effect=RuntimeError('missing sample')
            with self.assertRaises(RuntimeError):g.finish_group(group)
    def test_thermal(self):
        state=g.Thermal()
        with patch.object(g.sp,'check_output',side_effect=[b'0',b'1',b'2',b'3']) as read:
            state.check(100)
            state.check(114)
            self.assertEqual(read.call_count,1)
            state.check(115)
            self.assertEqual(state.peak,1)
            with self.assertRaises(RuntimeError):state.check(130)
            with self.assertRaises(RuntimeError):state.check(145)
    def test_sustained(self):
        state=g.SwapTrend(10,415)
        for i,used in enumerate([416,418,418,419,420]):
            state.observe(70+i*60,used)
        self.assertEqual(state.rises,2)
        self.assertEqual(state.peak,420)
        with self.assertRaises(RuntimeError):state.observe(370,420.25)
    def test_cases(self):
        self.run_mock(rss=5500*1024,swap=31)
        self.run_mock(rss=5500*1024+1)
        self.run_mock(swap=32)
        self.run_mock(pressure_error=True)
        self.run_mock(end=5)
if __name__=='__main__':main()
