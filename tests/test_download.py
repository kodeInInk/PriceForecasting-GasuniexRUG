from datetime import date
from src.data.download import download_production_data, download_price_data


def main():
    frm = date(2026, 1, 1)
    to = date(2026, 1, 5)

    download_production_data(frm, to)
    download_price_data(frm, to)


if __name__ == "__main__":
    main()
