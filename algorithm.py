from pymoo.core.problem import Problem
import numpy as np
import os
import argparse
import json
import utils
import datetime

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS

PUNISHMENT = 20    # Penalización por encontrar un valor de Ricci cuando 
                    # no debería haber convergencia o cuando se detecta
                    # convergencia antes de lo esperado.

class RicciSupervisedConvergenceProblem(Problem):
    def __init__(self, train_data, add_eps=False):
        self.train_data = train_data
        self.add_eps = add_eps

        n_vars = 2 if not add_eps else 3

        xl = np.array([0.1, 0.1]) if not add_eps else np.array([0.1, 0.1, 0.01])
        xu = np.array([2.0, 1.0]) if not add_eps else np.array([2.0, 1.0, 0.5])

        super().__init__(
            n_var=n_vars,
            n_obj=1,
            n_constr=0,
            xl=xl,
            xu=xu,
        )


    def _evaluate(self, X, out, *args, **kwargs):
        F = []

        for i in range(X.shape[0]):
            if not self.add_eps:
                eps = 0.05
                d0, lmbda = X[i]
            else:
                d0, lmbda, eps = X[i]

            fitness = utils.compute_fitness(
                self.train_data, d0, lmbda, eps=eps, punishment=PUNISHMENT
            )
            F.append(fitness)

        out["F"] = np.array(F).reshape(-1, 1)

def evaluate_solution(d0, lmbda, test_data):
    return utils.compute_fitness(test_data, d0, lmbda, eps=0.05, punishment=PUNISHMENT)


def run_experiments(train_data, test_data, n_runs=1, add_eps=False, seed=None,
                    pop_size=30, n_gen=20,
                    crossover_prob=0.9, crossover_eta=15,
                    mutation_prob='auto', mutation_eta=20,
                    sampling='random', eliminate_duplicates=True,
                    verbose=True):
    import random

    results_json = {"runs": []}

    for n in range(n_runs):
        seed = seed if seed is not None else random.randint(0, 10000)
        problem = RicciSupervisedConvergenceProblem(train_data=train_data, add_eps=add_eps)

        # Choose sampling operator. If not LHS, let pymoo use its default random sampler (do not pass None)
        use_lhs = isinstance(sampling, str) and sampling.lower() == 'lhs'
        sampling_str = 'lhs' if use_lhs else 'random'

        # Normalize mutation probability: map 'auto'/None to a numeric value compatible with current pymoo (1 / n_var)
        if (mutation_prob is None) or (isinstance(mutation_prob, str) and mutation_prob.lower() == 'auto'):
            pm_prob_eff = 1.0 / float(problem.n_var)
            mut_print = f"auto->{pm_prob_eff:.4f}"
        else:
            pm_prob_eff = float(mutation_prob)
            mut_print = f"{pm_prob_eff:.4f}"

        # Optional logging of GA hyperparameters
        print(f"[GA] pop={pop_size}, n_gen={n_gen}, cxp={crossover_prob}, cx_eta={crossover_eta}, mutp={mut_print}, mut_eta={mutation_eta}, sampling={sampling_str}, dup={eliminate_duplicates}, seed={seed}")

        ga_kwargs = dict(
            pop_size=pop_size,
            crossover=SBX(eta=crossover_eta, prob=crossover_prob),
            mutation=PM(eta=mutation_eta, prob=pm_prob_eff),
            eliminate_duplicates=eliminate_duplicates,
        )
        if use_lhs:
            ga_kwargs["sampling"] = LHS()

        algorithm = GA(**ga_kwargs)
        termination = get_termination("n_gen", n_gen)

        res = minimize(problem, algorithm, termination, verbose=verbose, seed=seed, save_history=True)

        print("\n- Mejores parámetros -")
        if problem.add_eps:
            print(f"d0 = {res.X[0]:.4f}, lambda = {res.X[1]:.4f} eps = {res.X[2]:.4f}")
        else:
            print("eps = None")

        evaluation = evaluate_solution(res.X[0], res.X[1], test_data)
        print(f"Evaluación en datos de prueba: {evaluation:.4f}")

        # Extract fitness history for each generation
        fitness_history = []
        if hasattr(res, "history") and res.history is not None:
            try:
                fitness_history = [float(evaluator.opt[0].F[0]) if hasattr(evaluator, "opt") else None for evaluator in res.history]
            except Exception:
                # Fallback if structure differs
                try:
                    fitness_history = [float(ev.pop.get("F").min()) for ev in res.history if hasattr(ev, "pop")]
                except Exception:
                    fitness_history = []
        else:
            fitness_history = []

        results_json["runs"].append({
            "d0": float(res.X[0]),
            "lambda": float(res.X[1]),
            "evaluation": float(evaluation),
            "eps": float(res.X[2]) if problem.add_eps else None,
            "seed": seed,
            "fitness_history": fitness_history
        })
    return results_json