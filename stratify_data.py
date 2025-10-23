import json
import os
import random
import argparse

conv = {
    "AUG_eimc": 13,
    "AUG_logeimc": 12,
    "AUG_posteriormean": 12,
    "AUG_simpleregretmc": 13,
    "ITER_posteriormean": 11,
    "ITER_simpleregretmc": 12,
    "SPARC-PRD_eimc": 29,
    "SPARC-PRD_posteriormean": 30,
    "SPARC-LMODE_eimc": 18,
    "SPARC-LMODE_posteriormean": 15,
    "SPARC-LMODE_simpleregretmc": 15,
    "SPARC-LMODE_logeimc": 25,
    "ITER_logeimc": 11
}

def generate_labeled_data(path, seed=None, k_folds=5):
    with open(path, "r") as f:
        json_data = json.load(f)

    all_keys = list(json_data.keys())

    # Dividimos en convergidos y no convergidos
    conv_keys = [k for k in all_keys if k in conv]
    not_conv_keys = [k for k in all_keys if k not in conv]

    # Shuffle
    random.seed(seed)
    random.shuffle(conv_keys)
    random.shuffle(not_conv_keys)

    # Dividir en k_folds grupos estratificados)
    folds = {i: {} for i in range(k_folds)}

    # Dividir convergidos en folds
    conv_fold_sizes = [len(conv_keys) // k_folds] * k_folds
    for i in range(len(conv_keys) % k_folds):
        conv_fold_sizes[i] += 1

    start = 0
    for i, size in enumerate(conv_fold_sizes):
        for name in conv_keys[start:start+size]:
            folds[i][name] = {
                "converged_at": conv.get(name, None),
                "iter_list": json_data[name],
                "seed": seed
            }
        start += size

    # Dividir no convergidos en folds
    not_conv_fold_sizes = [len(not_conv_keys) // k_folds] * k_folds
    for i in range(len(not_conv_keys) % k_folds):
        not_conv_fold_sizes[i] += 1

    start = 0
    for i, size in enumerate(not_conv_fold_sizes):
        for name in not_conv_keys[start:start+size]:
            folds[i][name] = {
                "converged_at": None,
                "iter_list": json_data[name],
                "seed": seed
            }
        start += size

    # Guardar archivo
    if not os.path.exists("DATA"):
        os.makedirs("DATA")
    with open("DATA/labeled_folds.json", "w") as f:
        json.dump(folds, f, indent=4)

    total = sum(len(folds[i]) for i in folds)
    print(f"Saved {total} plasmas split into {k_folds} folds.")
    for i in range(k_folds):
        fold_data = folds[i]
        converged_count = sum(1 for k in fold_data if fold_data[k]["converged_at"] is not None)
        not_converged_count = sum(1 for k in fold_data if fold_data[k]["converged_at"] is None)
        print(f"Fold {i}: {len(fold_data)} plasmas - Convergidos: {converged_count}, No Convergidos: {not_converged_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling",
    )
    parser.add_argument(
        "--k_folds",
        type=int,
        default=5,
        help="Number of folds for stratification",
    )
    parser.add_argument(
        "--path",
        type=str,
        default="DATA/extracted_data.json",
        help="Path to the extracted data JSON file",
    )

    args = parser.parse_args()
    generate_labeled_data(path=args.path, seed=args.seed, k_folds=args.k_folds)