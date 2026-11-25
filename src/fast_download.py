import os
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
TARGET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
TAR_PATH = os.path.join(TARGET_DIR, "cifar-10-python.tar.gz")

def get_file_size(url):
    req = urllib.request.Request(url, method='HEAD')
    with urllib.request.urlopen(req, timeout=15) as resp:
        return int(resp.headers.get('Content-Length', 0))

def download_chunk(url, start, end, out_path):
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    with open(out_path, 'r+b') as f:
        f.seek(start)
        f.write(data)
    return len(data)

def fast_download():
    os.makedirs(TARGET_DIR, exist_ok=True)
    extract_check = os.path.join(TARGET_DIR, "cifar-10-batches-py", "data_batch_1")
    if os.path.exists(extract_check):
        print(f"[Download] CIFAR-10 batches already exist at {extract_check}. Skipping download.")
        return

    print(f"[Download] Getting file size from {URL}...")
    file_size = get_file_size(URL)
    print(f"[Download] Total size: {file_size / (1024*1024):.2f} MB")
    
    # Pre-allocate file
    with open(TAR_PATH, 'wb') as f:
        f.seek(file_size - 1)
        f.write(b'\0')
        
    num_threads = 24
    chunk_size = (file_size + num_threads - 1) // num_threads
    futures = []
    
    print(f"[Download] Launching {num_threads} parallel download workers...")
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        for i in range(num_threads):
            start = i * chunk_size
            end = min(file_size - 1, (i + 1) * chunk_size - 1)
            if start <= end:
                futures.append(executor.submit(download_chunk, URL, start, end, TAR_PATH))
        
        downloaded = 0
        for fut in as_completed(futures):
            downloaded += fut.result()
            pct = 100.0 * downloaded / file_size
            sys.stdout.write(f"\r[Download] Progress: {downloaded / (1024*1024):.2f}/{file_size / (1024*1024):.2f} MB ({pct:.1f}%)")
            sys.stdout.flush()
    print("\n[Download] Download complete! Extracting archive...")
    with tarfile.open(TAR_PATH, "r:gz") as tar:
        tar.extractall(path=TARGET_DIR)
    print(f"[Download] Extraction complete to {TARGET_DIR}")

if __name__ == "__main__":
    fast_download()
