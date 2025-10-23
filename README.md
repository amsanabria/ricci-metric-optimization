# Improving Converge Detection for Plasma Transport Simulations through Evolutionary Optimization

Repository for the master’s thesis on Improving Converge Detection for Plasma Transport Simulations through Evolutionary Optimization.


## Clone the repository  
```bash
git clone https://github.com/amsanabria/ricci-metric-optimization.git
cd ricci-metric-optimization
```

## Install dependencies
```bash
pip install -r requirements.txt
```

## Run the experiment
```bash
python launch_experiment.py --data-path DATA/extracted_data.json -K 5 -n 32 [other arguments]
```

## Main arguments
| Argument | Description |
|-----------|--------------|
| `--data-path` | Path to the extracted data JSON file (default: `DATA/extracted_data.json`). |
| `-K`, `--K` | Number of folds for cross-validation (default: 5). |
| `-n`, `--n` | Number of runs per fold (default: 32). |
| `--stratify-seed` | Seed for data stratification. |
| `--algorithm-seed` | Base seed for the algorithm. |
| `--add-eps` | Enable epsilon optimization. |
| `--pop-size` | Genetic algorithm population size. |
| `--n-gen` | Number of generations for the GA. |
| `--crossover-prob` | SBX crossover probability. |
| `--crossover-eta` | SBX crossover eta parameter. |
| `--mutation-prob` | PM mutation probability (float or `'auto'`). |
| `--mutation-eta` | PM mutation eta parameter. |
| `--sampling` | Initial sampling method (`random` or `lhs`). |
| `--no-duplicates` | Disable `eliminate_duplicates`. |
| `--verbose` / `--no-verbose` | Enable or disable detailed `pymoo` output. |


## Typical usage  
1. Prepare your dataset in `DATA/extracted_data.json`.  
2. Run `launch_experiment.py` with the desired parameters, for example:  
   ```bash
   python launch_experiment.py --data-path DATA/extracted_data.json -K 5 -n 32 --pop-size 30 --n-gen 20 --sampling lhs
   ```
3. The results will be saved automatically as RESULTS/final_results_YYYYMMDD_HHMMSS.json
