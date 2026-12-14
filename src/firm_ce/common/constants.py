import os
import sys
import numpy as np

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
# Keep glibc per-thread malloc arenas small on Linux so virtual address space
# stays close to physical RSS when running with many Numba threads.
os.environ.setdefault("MALLOC_ARENA_MAX", "2")


def _get_total_ram_gb() -> float | None:
    """Returns total physical RAM in GiB, or None if unavailable."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb / (1024.0 * 1024.0)
        elif sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024.0 ** 3)
    except Exception:
        pass
    return None


def _apply_ram_cap(max_ram_gb: float | None, max_ram_fraction: float) -> float | None:
    """
    Applies a per-process virtual memory cap (RLIMIT_AS) on POSIX systems so that
    excessive allocations raise MemoryError inside Python instead of triggering a
    system-wide Linux OOM kill. Returns the active cap in GiB, or None if disabled.
    """
    if max_ram_gb is not None and max_ram_gb <= 0:
        return None

    cap_gb = max_ram_gb
    if cap_gb is None:
        total_gb = _get_total_ram_gb()
        if total_gb is not None and 0.0 < max_ram_fraction < 1.0:
            cap_gb = total_gb * max_ram_fraction

    if cap_gb is None or cap_gb <= 0:
        return None

    if not sys.platform.startswith("win"):
        try:
            import resource

            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            target_bytes = int(cap_gb * (1024 ** 3))
            if hard != resource.RLIM_INFINITY:
                target_bytes = min(target_bytes, hard)
            if soft == resource.RLIM_INFINITY or target_bytes < soft:
                resource.setrlimit(resource.RLIMIT_AS, (target_bytes, hard))
        except Exception:
            pass

    return cap_gb


# Per-process RAM safety cap:
# - Set FIRM_MAX_RAM_GB (or edit MAX_RAM_GB) to an explicit GiB limit (e.g. 48.0),
#   or set <= 0 to disable.
# - When None, defaults to MAX_RAM_FRACTION of total physical RAM on POSIX.
_env_ram = os.getenv("FIRM_MAX_RAM_GB")
MAX_RAM_GB: float | None = float(_env_ram) if _env_ram is not None else None
MAX_RAM_FRACTION: float = float(os.getenv("FIRM_MAX_RAM_FRACTION", "0.85"))
ACTIVE_RAM_CAP_GB: float | None = _apply_ram_cap(MAX_RAM_GB, MAX_RAM_FRACTION)

JIT_ENABLED = True
SAVE_POPULATION = True
DEBUG = False
BITDEPTH = 32
if BITDEPTH == 64:
    EPSILON_FLOAT = np.finfo(np.float64).eps
    NP_FLOAT_MAX = np.finfo(np.float64).max
    NP_FLOAT_MIN = np.finfo(np.float64).min
    NP_INT_MAX = np.iinfo(np.int64).max
    TOLERANCE = np.float64(1e-6)
elif BITDEPTH == 32:
    EPSILON_FLOAT = np.finfo(np.float32).eps
    NP_FLOAT_MAX = np.finfo(np.float32).max
    NP_FLOAT_MIN = np.finfo(np.float32).min
    NP_INT_MAX = np.iinfo(np.int32).max
    TOLERANCE = np.float32(1e-6)
    os.environ["MGA_USE_32BIT"] = "1"
else:
    raise ValueError(f"BITDEPTH must be 32 or 64. Got {BITDEPTH}")
PENALTY_MULTIPLIER = 1e6
SOC_DEBIT_MULTIPLIER = 3.0
SOC_CREDIT_MULTIPLIER = 0.25
VALIDATION_TOL = 1e-2
NUM_THREADS = int(os.getenv("NUM_THREADS", os.cpu_count()))
FASTMATH = True
LEAPDAYS = False
# numba disables bounds checking for improved speed
# means that IndexErrors lead to ungraceful crashes - set to True for graceful handling
BOUNDSCHECK = False
