from bs4 import BeautifulSoup
import requests

SC_ASSET_URL = "https://www.scasset.com/th/house/"
HEADERS = {
  "User-Agent": "Mozilla/5.0"
}

req = requests.get(SC_ASSET_URL, headers=HEADERS)
soup = BeautifulSoup(req.text, "html.parser")
house_field = soup.select(".product-grid.page-content.grid-box-col")
print("product-grid" in req.text)