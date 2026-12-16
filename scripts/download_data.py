# дані курсу долара НБУ вантажить скрипт
# індекс держстату треба ручками збирати з сайту держстату
# запуск python scripts/download_data.py
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import RAW, WFP_FILE, load_usd  # noqa: E402

# ідентифікатор набору на HDX
HDX_DATASET = "wfp-food-prices-for-ukraine"
HDX_API = "https://data.humdata.org/api/3/action/package_show"


def find_wfp_url():
    r = requests.get(HDX_API, params={"id": HDX_DATASET}, timeout=60)
    r.raise_for_status()
    resources = r.json()["result"]["resources"]
    # див. CSV а не qc
    csvs = [x for x in resources
            if x.get("format", "").lower() == "csv" and "qc" not in x["url"].lower()]
    if not csvs:
        raise RuntimeError("у наборі не знайдено CSV-файлів")
    return csvs[0]["url"]


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(target, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)


if __name__ == "__main__":
    try:
        url = find_wfp_url()
        print("завантаження цін WFP:", url)
        download(url, WFP_FILE)
        print("збережено:", WFP_FILE.relative_to(ROOT))
    except Exception as e:
        print("не вдалося завантажити ціни WFP автоматично:", e)
        print("завантажити файл можна тут https://data.humdata.org/dataset/wfp-food-prices-for-ukraine")

    try:
        load_usd(refresh=True)
        print("курс долара НБУ збережено в data/raw")
    except Exception as e:
        print("не вдалося отримати файл НБУ:", e)

    print("вручну з сайту https://stat.gov.ua/uk/datasets/zminy-tsin-taryfiv-na-spozhyvchi-tovary-posluhy завантажити індекси")
