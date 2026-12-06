"""Run the whole impact-zone pipeline on the CPU (Windows, macOS or Linux).

    python ml/zone/run_all.py               # full run, roughly 30-60 min on a laptop (the CNN is most of it)
    python ml/zone/run_all.py --cnn_epochs 10   # shorter CNN training
    python ml/zone/run_all.py --quick       # smoke test with small sizes, about 3-4 minutes
    python ml/zone/run_all.py --from cnn    # start again from one step (after an interruption)

Steps, in order:
    test       gradient check of the NumPy CNN
    calibrate  fit the simulator to the real taps (all taps, and each half for the honest test)
    data       generate the simulated datasets
    sklearn    boosted trees + MLP (per-epoch log) + learning curve + face map + real-tap check
    export     ESP32 trees -> firmware/zone_model.py, and the board-vs-Python parity check
    cnn        NumPy CNN: piezo only, piezo + IMU, and the 2 real-tap folds
    summary    ml/results/SUMMARY.md with every number in one place
Everything is logged to ml/results/zone/run_all.log.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(ROOT, "data", "labeled")
SYN = os.path.join(ROOT, "data", "synth")
RES = os.path.join(ROOT, "ml", "results")
STEPS = ["test", "calibrate", "data", "sklearn", "export", "cnn", "summary"]


def run(args, log):
    cmd = [sys.executable, "-u"] + [str(x) for x in args]
    line = "\n$ python " + " ".join(str(x) for x in args)
    print(line, flush=True)
    log.write(line + "\n")
    p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for out in p.stdout:
        print(out, end="", flush=True)
        log.write(out)
        log.flush()
    if p.wait() != 0:
        raise SystemExit("step failed: python %s (see the log above)" % " ".join(str(x) for x in args))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small sizes, a few minutes")
    ap.add_argument("--from", dest="start", default="test", choices=STEPS, help="first step to run")
    ap.add_argument("--only", default="", choices=[""] + STEPS, help="run just this one step")
    ap.add_argument("--cnn_epochs", type=int, default=0, help="CNN epochs (default 25; 3 with --quick)")
    a = ap.parse_args()
    q = a.quick
    N, GEN, EP, CNN_EP = (600, 10, 8, 3) if q else (8000, 40, 40, 25)
    CNN_EP = a.cnn_epochs or CNN_EP
    CNN_MAX = ["--max_train", "3000"] if q else []
    os.makedirs(os.path.join(RES, "zone"), exist_ok=True)
    todo = [a.only] if a.only else STEPS[STEPS.index(a.start):]
    t0 = time.time()
    with open(os.path.join(RES, "zone", "run_all.log"), "a", encoding="utf-8") as log:
        log.write("\n==== %s  quick=%s  steps=%s\n" % (time.ctime(), q, ",".join(todo)))
        for step in todo:
            print("\n==================== %s ====================" % step, flush=True)
            log.write("\n=== step %s\n" % step)
            if step == "test":
                run([os.path.join("tests", "test_cnn_numpy.py")], log)
            elif step == "calibrate":
                for fold in ("all", "A", "B"):
                    run(["calibrate.py", "--data", DATA, "--fold", fold, "--iters", GEN], log)
                run(["plot_calibration.py", "--data", DATA, "--out", os.path.join(RES, "zone")], log)
            elif step == "data":
                run(["make_dataset.py", "--out", SYN, "--train", N, "--val", 400, "--test", 800], log)
                for f in ("A", "B"):
                    run(["make_dataset.py", "--out", SYN + "_fold" + f, "--params", "sim_params_fold%s.json" % f,
                         "--train", N // 4, "--val", 300, "--test", 0], log)
            elif step == "sklearn":
                run(["train_sklearn.py", "--synth", SYN, "--synth_folds", SYN + "_fold", "--data", DATA,
                     "--out", os.path.join(RES, "zone"), "--epochs", EP], log)
            elif step == "export":
                fw = os.path.join(ROOT, "firmware")
                run(["export_zone_model.py", "--synth", SYN, "--synth_folds", SYN + "_fold", "--data", DATA,
                     "--out", os.path.join(fw, "zone_model.py")], log)
                run(["check_zone_parity.py", "--data", DATA, "--synth", SYN, "--firmware", fw], log)
            elif step == "cnn":
                run(["train_cnn.py", "--synth", SYN, "--out", os.path.join(RES, "zone_cnn_piezo"),
                     "--epochs", CNN_EP] + CNN_MAX, log)
                run(["train_cnn.py", "--synth", SYN, "--out", os.path.join(RES, "zone_cnn_piezo_imu"),
                     "--epochs", CNN_EP, "--use_imu"] + CNN_MAX, log)
                for f in ("A", "B"):
                    run(["train_cnn.py", "--synth", SYN + "_fold" + f, "--out", os.path.join(RES, "zone_cnn_fold" + f),
                         "--epochs", CNN_EP, "--real", DATA, "--real_train_fold", f] + CNN_MAX, log)
            elif step == "summary":
                run(["summarize.py", "--results", RES, "--data", DATA], log)
        msg = "\nALL DONE in %.1f min. Start with ml/results/SUMMARY.md" % ((time.time() - t0) / 60)
        print(msg)
        log.write(msg + "\n")


if __name__ == "__main__":
    main()
