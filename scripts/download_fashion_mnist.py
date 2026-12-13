"""Download Fashion-MNIST from Zalando and verify the experiment inputs."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def fetch(directory, verify_only=False):
    directory.mkdir(parents=True, exist_ok=True)
    for filename, expected in CHECKSUMS.items():
        path = directory / filename
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print(f"Verified {path}")
            continue
        if verify_only:
            raise ValueError(f"Missing file or SHA-256 mismatch: {path}.")
        with urlopen(BASE_URL + filename, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for downloaded {filename}.")
        path.write_bytes(data)
        print(f"Downloaded and verified {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/fashion_mnist"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    fetch(args.output_dir, args.verify_only)


if __name__ == "__main__":
    main()
