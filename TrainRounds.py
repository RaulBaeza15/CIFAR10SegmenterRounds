# TrainRounds.py
import os
import subprocess
from datetime import datetime
import argparse

def create_base_output_dir(base_dir="Outputs"):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(base_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def run_round(script_name, output_dir, round_number, epochs=10, classifier_model_path=None):
    """
    Llama a un script externo con los argumentos de output_dir, round_number y epochs.
    Para el segmentador, se pasa classifier_model_path si es necesario.
    """
    cmd = [
        "python", script_name,
        "--output_dir", output_dir,
        "--round", str(round_number),
        "--epochs", str(epochs)
    ]
    if classifier_model_path:
        cmd += ["--classifier_model_path", classifier_model_path]

    print(f"Running {script_name} for round {round_number} with {epochs} epochs...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Errors/Warnings:")
        print(result.stderr)

def main():
    parser = argparse.ArgumentParser(description="Train classifier and segmenter in rounds")
    parser.add_argument("--rounds", type=int, default=5, help="Number of rounds to run")
    parser.add_argument("--base_output_dir", type=str, default="Outputs", help="Base output directory")
    args = parser.parse_args()

    run_dir = create_base_output_dir(args.base_output_dir)
    print(f"All Outputs will be saved under: {run_dir}\n")

    for round_number in range(1, args.rounds + 1):
        # --- Train Classifier ---
        run_round("CIFAR10ClasificatorRounds.py", run_dir, round_number, epochs=10)

        # --- Path al modelo del clasificador de esta ronda ---
        classifier_model_path = os.path.join(run_dir, f"round_{round_number:02d}", "saved_model", "cifar10_classifier.keras" )

        # --- Train Segmenter ---
        run_round("CIFAR10SegmenterRounds.py", run_dir, round_number, epochs=10, classifier_model_path=classifier_model_path)

    print("\nAll rounds completed!")

if __name__ == "__main__":
    main()
