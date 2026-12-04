"""Run the batch prediction job every five minutes."""
import time

from batch_predict import create_tables, run_batch, seed_example_data


def main():
    create_tables()
    seed_example_data()
    print("Batch scheduler started; running every 5 minutes. Press Ctrl+C to stop.")
    run_batch()

    while True:
        time.sleep(5 * 60)
        run_batch()


if __name__ == "__main__":
    main()
