import os
import argparse
from color_classifier import ColorRefStore, compute_label_ref_from_dir
from config_utils import get_data_dir


def main():
    parser = argparse.ArgumentParser(description="Build per-class HSV color reference histograms.")
    parser.add_argument("--image_dir", default=None, help="Root training data dir. Defaults to <data_dir>/training_data")
    parser.add_argument("--hbins", type=int, default=32)
    parser.add_argument("--sbins", type=int, default=32)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--no_mask", action="store_true", help="Disable red/blue label mask during ref computation")
    args = parser.parse_args()

    data_root = get_data_dir()
    train_dir = args.image_dir or os.path.join(data_root, "training_data")
    if not os.path.isdir(train_dir):
        print(f"Training dir not found: {train_dir}")
        return 1

    store = ColorRefStore()
    store.ensure_table()

    labels = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    if not labels:
        print(f"No label subfolders in {train_dir}")
        return 1

    ok = 0
    for label in labels:
        d = os.path.join(train_dir, label)
        try:
            ref, n = compute_label_ref_from_dir(label, d, args.hbins, args.sbins, use_mask=(not args.no_mask))
            if store.upsert(label, ref, args.hbins, args.sbins, args.version, n):
                print(f"[OK] {label}: n={n}")
                ok += 1
            else:
                print(f"[FAIL] {label}: DB upsert failed")
        except Exception as e:
            print(f"[ERROR] {label}: {e}")

    print(f"Done. {ok}/{len(labels)} labels updated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

