from ingest_pattaya import ROOT, prepare_data
from fit_neighbors import run_experiments
from render_knn_figs import plot_flowchart, plot_results


def main():
    for folder in ["run_logs", "knn_scores", "knn_figs"]:
        (ROOT / folder).mkdir(exist_ok=True)

    hourly = prepare_data()
    results, tuning, distributions, matrices = run_experiments(hourly)
    plot_results(hourly, results, tuning, distributions, matrices)
    plot_flowchart()
    print("Finished. See knn_scores, run_logs and knn_figs")


if __name__ == "__main__":
    main()