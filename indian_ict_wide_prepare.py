"""Prepare the supplied NSE series once for the overnight strategy study."""

from pathlib import Path

from indian_ict_wide_data import list_available_years, prepare_raw


def main():
    cache = Path("output/indian_ict_overnight/cache")
    prepare_raw(Path("indian_data"), cache)
    print("Prepared years:", list_available_years(cache), flush=True)


if __name__ == "__main__":
    main()
