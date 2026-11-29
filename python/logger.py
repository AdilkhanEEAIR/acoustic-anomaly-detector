import argparse
import csv
import time
from datetime import datetime

from common import DATA_DIR, Board, mean_ok


def main():
    parser = argparse.ArgumentParser(description="Record features from the board")
    parser.add_argument("--port", required=True, help="COM port, for example COM10")
    parser.add_argument("--label", required=True, help="off, normal, imbalance, rubbing, blocked")
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--fan-on", action="store_true", help="run the fan while recording")
    parser.add_argument("--speed", type=int, choices=range(10), help="fan speed 1-9, 0 = 100%%")
    parser.add_argument("--keep-bad", action="store_true", help="keep windows with a bad mean level")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = DATA_DIR / f"{args.label}_{stamp}.csv"

    board = Board(args.port)
    board.set_fan(args.fan_on, args.speed)

    saved = 0
    skipped = 0
    t_end = time.time() + args.seconds
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(board.columns + ["label"])
        while time.time() < t_end:
            row = board.read_row()
            if row is None:
                continue
            if not mean_ok(row) and not args.keep_bad:
                skipped += 1
                print(f"skip: mean={row['mean']} (check the microphone contact)")
                continue
            writer.writerow([row[c] for c in board.columns] + [args.label])
            saved += 1
            if saved % 10 == 0:
                left = int(t_end - time.time())
                print(f"{saved} saved, {left} s left | rms={row['rms']} zcr={row['zcr']}")

    board.set_fan(False)
    board.close()
    print(f"Done: {saved} windows saved, {skipped} skipped -> {out_path}")


if __name__ == "__main__":
    main()
