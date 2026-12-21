import init_shore_dirs
import fetch_open_meteo_shore
import shore_ingest
import tide_prep
import coast_eda
import base_tide_tree
import tune_tide_tree
import eval_tide_models


def main() -> None:
    init_shore_dirs.main()
    fetch_open_meteo_shore.main()
    shore_ingest.main()
    tide_prep.main()
    coast_eda.main()
    base_tide_tree.main()
    tune_tide_tree.main()
    eval_tide_models.main()
    print("\nAll steps finished with real Open-Meteo data.")


if __name__ == "__main__":
    main()