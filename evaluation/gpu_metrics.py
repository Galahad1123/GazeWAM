"""Sample this process's physical GPU footprint; do not include simulator/desktop."""
import os
import subprocess
import threading
import time


class GpuMetrics:
    def __init__(self):
        self.pid = os.getpid()
        self.phase = 'load'
        self.samples = []
        self.errors = []
        self.stop_event = threading.Event()
        self.hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                                                  '--format=csv,noheader,nounits'], text=True).strip()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def sample(self):
        try:
            result = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                              '--format=csv,noheader,nounits'], text=True, timeout=5)
            value = 0
            for line in result.splitlines():
                pid, memory = line.split(',')
                if int(pid.strip()) == self.pid:
                    value += int(memory.strip())
            self.samples.append(dict(phase=self.phase, monotonic=time.monotonic(), process_mib=value))
            return value
        except Exception as exc:
            self.errors.append(str(exc))
            return None

    def _run(self):
        while not self.stop_event.is_set():
            self.sample()
            self.stop_event.wait(0.2)

    def finish(self):
        self.sample()
        self.stop_event.set()
        self.thread.join()
        peaks = {phase: max(s['process_mib'] for s in self.samples if s['phase']==phase)
                 for phase in {s['phase'] for s in self.samples}}
        return dict(gpu=self.hardware, pid=self.pid, source='nvidia-smi per-process used_memory',
                    sampling_interval_seconds=0.2, sampled_peak_mib=max(peaks.values(), default=0),
                    phase_sampled_peak_mib=peaks, sampling_errors=self.errors)
