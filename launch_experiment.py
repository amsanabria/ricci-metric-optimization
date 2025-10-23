# kfold_runner.py
import argparse
import json
import datetime
import random
import inspect
from stratify_data import generate_labeled_data
from algorithm import run_experiments
# from algorithm_robust import run_experiments

def main(data_path, K=5, N=32, stratify_seed=None, algorithm_seed=None, add_eps=False,
         pop_size=None, n_gen=None,
         crossover_prob=None, crossover_eta=None,
         mutation_prob=None, mutation_eta=None,
         sampling=None, eliminate_duplicates=None,
         verbose=None,
         show_bars=None, n_gen_target=None):
    stratify_seed = stratify_seed if stratify_seed is not None else random.randint(0, 10000)
    algorithm_seed = algorithm_seed if algorithm_seed is not None else random.randint(0, 10000)

    # Build algorithm kwargs from provided arguments (only pass those supported)
    candidate_kwargs = {
        "pop_size": pop_size,
        "n_gen": n_gen,
        "crossover_prob": crossover_prob,
        "crossover_eta": crossover_eta,
        "mutation_prob": mutation_prob,
        "mutation_eta": mutation_eta,
        "sampling": sampling,
        "eliminate_duplicates": eliminate_duplicates,
        "verbose": verbose,
        # algorithm_robust extras
        "show_bars": show_bars,
        "n_gen_target": n_gen_target,
    }
    # Drop None values
    candidate_kwargs = {k: v for k, v in candidate_kwargs.items() if v is not None}

    # Filter only parameters accepted by the imported run_experiments
    sig = inspect.signature(run_experiments)
    algo_kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}

    # Build a dict of actual algorithm parameters used (merge provided with defaults)
    param_names = [
        "pop_size", "n_gen",
        "crossover_prob", "crossover_eta",
        "mutation_prob", "mutation_eta",
        "sampling", "eliminate_duplicates",
        "verbose", "show_bars", "n_gen_target",
    ]
    algo_params_used = {}
    for name in param_names:
        if name in sig.parameters:
            if name in algo_kwargs:
                algo_params_used[name] = algo_kwargs[name]
            else:
                default = sig.parameters[name].default
                if default is not inspect._empty:
                    algo_params_used[name] = default

    # Generar folds
    generate_labeled_data(path=data_path, seed=stratify_seed, k_folds=K)

    with open("DATA/labeled_folds.json", "r") as f:
        folds = json.load(f)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = f"RESULTS/final_results_{timestamp}.json"

    results_json = {
        "timestamp": timestamp,
        "K": K,
        "N": N,
        "add_eps": add_eps,
        "stratify_seed": stratify_seed,
        "algorithm_seed": algorithm_seed,
        "algorithm_params": algo_params_used,
        "folds": []
    }

    # Loop sobre los folds
    for i in range(K):
        # Train = todos menos el fold i
        train_data = {}
        for j in range(K):
            if j != i:
                train_data.update(folds[str(j)])
        test_data = folds[str(i)]

        # Derivar seeds para este fold
        runs_seeds = []
        if algorithm_seed is not None:
            runs_seeds = [algorithm_seed + i*1000 + r for r in range(N)]

        fold_result = {"fold": i, "runs": []}

        for run_idx in range(N):
            seed = runs_seeds[run_idx] if runs_seeds else None
            run_json = run_experiments(
                train_data, test_data,
                n_runs=1,
                add_eps=add_eps,
                seed=seed,
                **algo_kwargs
            )
            fold_result["runs"].extend(run_json["runs"])

        results_json["folds"].append(fold_result)

    # Guardar todo en un único JSON
    import os
    if not os.path.exists("RESULTS"):
        os.makedirs("RESULTS")

    with open(results_path, "w") as f:
        json.dump(results_json, f, indent=4)

    print(f"\nAlgorithm kwargs provided (filtered): {algo_kwargs}")
    print(f"Algorithm parameters used (with defaults): {algo_params_used}")
    print(f"\nResultados guardados en {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K-Fold runner for Ricci optimization")
    parser.add_argument("--data-path", type=str, default="DATA/extracted_data.json", help="Path to the extracted data JSON file")
    parser.add_argument("-K", type=int, default=5, help="Número de folds (default=5)")
    parser.add_argument("-n", type=int, default=32, help="Número de ejecuciones por fold (default=32)")
    parser.add_argument("--stratify-seed", type=int, default=None, help="Seed para estratificación")
    parser.add_argument("--algorithm-seed", type=int, default=None, help="Seed base para el algoritmo")
    parser.add_argument("--add-eps", action="store_true", help="Activar optimización de epsilon")

    # GA hyperparameters
    parser.add_argument("--pop-size", type=int, default=None, help="GA population size")
    parser.add_argument("--n-gen", type=int, default=None, help="GA number of generations")
    parser.add_argument("--crossover-prob", type=float, default=None, help="SBX crossover probability")
    parser.add_argument("--crossover-eta", type=float, default=None, help="SBX crossover eta")
    parser.add_argument("--mutation-prob", default=None, help="PM mutation probability (float or 'auto')")
    parser.add_argument("--mutation-eta", type=float, default=None, help="PM mutation eta")
    parser.add_argument("--sampling", type=str, choices=["random", "lhs"], default=None, help="Initial sampling method")
    parser.add_argument("--no-duplicates", action="store_true", help="Disable eliminate_duplicates")
    parser.add_argument("--verbose", action="store_true", help="Enable pymoo verbose output")
    parser.add_argument("--no-verbose", action="store_true", help="Disable pymoo verbose output")
    # Bars/options specific to algorithm_robust
    parser.add_argument("--show-bars", action="store_true", help="Show tqdm progress bars if supported by algorithm")
    parser.add_argument("--no-show-bars", action="store_true", help="Hide tqdm progress bars")
    parser.add_argument("--n-gen-target", type=int, default=None, help="Target generations per run (algorithm_robust)")

    args = parser.parse_args()
    main(
        data_path=args.data_path,
        K=args.K,
        N=args.n,
        stratify_seed=args.stratify_seed,
        algorithm_seed=args.algorithm_seed,
        add_eps=args.add_eps,
        pop_size=args.pop_size,
        n_gen=args.n_gen,
        crossover_prob=args.crossover_prob,
        crossover_eta=args.crossover_eta,
        mutation_prob=(args.mutation_prob if (args.mutation_prob is None or args.mutation_prob == 'auto') else float(args.mutation_prob)),
        mutation_eta=args.mutation_eta,
        sampling=args.sampling,
        eliminate_duplicates=(False if args.no_duplicates else None),
        verbose=(True if args.verbose else (False if args.no_verbose else None)),
        show_bars=(True if args.show_bars else (False if args.no_show_bars else None)),
        n_gen_target=args.n_gen_target,
    )