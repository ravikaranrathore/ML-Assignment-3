import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

def run_step(script_rel_path):
    script_path = os.path.join(ROOT, script_rel_path)
    print(f"\n>>> Running {script_rel_path} ...")
    res = subprocess.run([sys.executable, "-u", script_path], cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Step {script_rel_path} failed with exit code {res.returncode}")

if __name__ == "__main__":
    print("=== Reproducing Assignment 3: CIFAR-10 Experiments (Seed: 26012) ===")
    if not os.path.exists(os.path.join(ROOT, "data", "cifar10_split_26012.npz")):
        run_step("src/dataset.py")
    run_step("src/q1_experiments.py")
    run_step("src/q2_experiments.py")
    run_step("src/q3_experiments.py")
    run_step("src/q4_experiments.py")
    print("\n=== All experiments reproduced successfully! ===")
