from pathlib import Path


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    for folder in ("shore_data", "dt_artifacts", "metrics_csv", "tide_plots"):
        target = base_dir / folder
        target.mkdir(parents=True, exist_ok=True)
        print(f"Ready: {target}")


if __name__ == "__main__":
    main()