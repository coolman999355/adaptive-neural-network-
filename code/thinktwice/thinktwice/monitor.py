import psutil


def free_memory_mb():
    return psutil.virtual_memory().available / 1024 ** 2
