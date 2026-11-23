import requests
import pandas as pd
from pathlib import Path
from bs4 import BeautifulSoup

BASE_URL = "https://en.wikipedia.org/wiki/List_of_districts_of_Bangkok"

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_CSV = ROOT / "data" / "population.csv"
HEADERS = {
  "User-Agent": "Mozilla/5.0"
}

COLUMNS = ["district", "postal_code", "thai_name", "population", "sub_district_count", "latitude", "longitude"]
req = requests.get(BASE_URL, headers=HEADERS)
soup = BeautifulSoup(req.text, "html.parser")
table_data = soup.select_one("table#mwbQ tbody")

population_data = []
for tr in table_data.select("tr"):
  cells = [td.get_text(strip=True) for td in tr.find_all("td")]
  if cells:
    population_data.append(cells[:1] + cells[2:])

population = pd.DataFrame(population_data, columns=COLUMNS)
population["population"] = population["population"].str.replace(",", "").astype(int)
population["sub_district_count"] = population["sub_district_count"].astype(int)
population[["latitude", "longitude"]] = population[["latitude", "longitude"]].astype(float)
population.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")