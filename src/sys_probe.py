"""
System probe utilities to decide chunk sizes based on available RAM.
"""
import psutil

def get_system_memory_bytes():
    mem = psutil.virtual_memory()
    return mem.available  # available bytes

def estimate_bytes_per_row(paysim=True):
    # Conservative estimate of memory footprint per CSV row in Python objects when loaded as chunk
    return 350 if paysim else 200

def compute_chunk_rows(available_bytes, target_fraction=0.25, paysim=True):
    bpr = estimate_bytes_per_row(paysim=paysim)
    safe_bytes = available_bytes * target_fraction
    rows = int(safe_bytes / bpr)
    rows = max(10000, min(rows, 500000))
    return rows

if __name__ == "__main__":
    avail = get_system_memory_bytes()
    print("Available bytes:", avail)
    print("Suggested chunk rows (paysim):", compute_chunk_rows(avail, paysim=True))
    print("Suggested chunk rows (creditcard):", compute_chunk_rows(avail, paysim=False))
