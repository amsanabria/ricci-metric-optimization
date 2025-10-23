import os
import json
import argparse
from pathlib import Path
from mitim_modules.portals import PORTALStools
from mitim_modules.portals.utils import PORTALSanalysis


def extract_data(path):
    print(f"Extracting data from {path}")

    data = {}
    plasmas = os.listdir(path)
    for plasma in plasmas:
        try:
            folderWork = Path(path) / plasma

            analyzer = PORTALSanalysis.PORTALSanalyzer.from_folder(folderWork)

            iterations = []
            for power in analyzer.powerstates:
                
                (
                    y1,
                    y2,
                    y1_std,
                    y2_std,
                ) = PORTALStools.calculate_residuals_distributions(
                    power,
                    analyzer.PORTALSparameters,
                )

                iterations.append({
                    "y1" : y1.tolist(),
                    "y2" : y2.tolist(),
                    "y1_std" : y1_std.tolist(),
                    "y2_std" : y2_std.tolist()
                })

            data[plasma] = iterations
        except Exception as e:
            with open("error_log.txt", "a") as log_file:
                log_file.write(f"Error processing {plasma}: {e}\n")

    with open("extracted_data.json", "w") as f:
        json.dump(data, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d",
        type=str,
        help="Path to input directory",
    )
    args = parser.parse_args()
    extract_data(args.d)