import re
import time
from pathlib import Path

import pandas as pd
import requests
from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException, TimeoutException
from selenium.webdriver.common.actions.action_builder import ActionBuilder
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parent.parent
# town house
OUTPUT_CSV = ROOT / "data" / "sansiri_apartment.csv"  # overwritten every run

SAN_SIRI = "https://www.sansiri.com/thai/%E0%B8%84%E0%B8%AD%E0%B8%99%E0%B9%82%E0%B8%94%E0%B8%A1%E0%B8%B4%E0%B9%80%E0%B8%99%E0%B8%B5%E0%B8%A2%E0%B8%A1?source=google&medium=cpc&campaign=ip-awo-brand-conv_01-06-03-00-00-00-000&content=brand&gad_source=1&gad_campaignid=1748532921&gclid=Cj0KCQiAw8TYBhCLARIsAORGCx4JrZJF4qkoha1ETP7PyIFvVbcYG0ZPS9IroyiXtuVc9HdJ0ZZ0CrUaAlzGEALw_wcB"

HEADLESS = False  # False to watch the browser click through the cards
LIMIT = None     # e.g. 3 to test on the first 3 cards only

OPEN_PAUSE = 5   # seconds to wait after clicking (i)
CLOSE_PAUSE = 5  # seconds to wait after closing the popup

# Thai land units -> rai  (1 ไร่ = 4 งาน = 400 ตร.ว.)
RAI_PER_UNIT = {"ไร่": 1, "งาน": 1 / 4, "ตรว": 1 / 400, "ตร.ว": 1 / 400}


# ---------------------------------------------------------------- parsing ---

def parse_price_baht(text):
    """'4.29 ล้านบาท' -> 4290000"""
    match = re.search(r"\d[\d,]*(?:\.\d+)?", text or "")
    if not match:
        return None
    number = float(match.group().replace(",", ""))
    if "ล้าน" in text:
        number *= 1_000_000
    return int(round(number))


def parse_area_rai(text):
    """
    'ประมาณ 40 ไร่'                     -> 40
    'ประมาณ 45-3-72.35 ไร่-งาน-ตรว.'    -> 45 + 3/4 + 72.35/400
    'ประมาณ 34-77.86 ไร่-ตรว.'          -> 34 + 77.86/400
    'ประมาณ 2 งาน' / 'ประมาณ 152 ตรว.'  -> 0.5 / 0.38
    """
    match = re.search(r"(\d[\d.]*(?:-\d[\d.]*)*)\s*(\S+)", text or "")
    if not match:
        return None
    numbers = [float(n) for n in match.group(1).split("-")]
    units = [u.strip(".") for u in match.group(2).split("-")]
    if len(numbers) != len(units) or any(u not in RAI_PER_UNIT for u in units):
        return None

    parts = dict(zip(units, numbers))
    # the site has typos like '34-65.99-3 ไร่-งาน-ตรว.' (งาน and ตร.ว. swapped)
    if parts.get("งาน", 0) >= 4 and "ตรว" in parts:
        parts["งาน"], parts["ตรว"] = parts["ตรว"], parts["งาน"]

    return round(sum(RAI_PER_UNIT[u] * n for u, n in parts.items()), 4)


def latlng_from_url(url):
    """Pull coordinates out of a full Google Maps URL."""
    patterns = [
        (r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)", False),  # exact pin:  !3d<lat>!4d<lng>
        (r"!2d(-?\d+\.\d+)!3d(-?\d+\.\d+)", True),   # embed link: !2d<lng>!3d<lat>
        (r"@(-?\d+\.\d+),(-?\d+\.\d+)", False),      # map view:   @<lat>,<lng>
        (r"[?&]q=(-?\d+\.\d+),(-?\d+\.\d+)", False),
    ]
    for pattern, lng_first in patterns:
        match = re.search(pattern, url or "")
        if match:
            a, b = float(match.group(1)), float(match.group(2))
            return (b, a) if lng_first else (a, b)
    return None, None


def resolve_latlng(driver, link):
    """Short links (maps.app.goo.gl, goo.gl/maps, g.page) hide the coordinates."""
    if not link:
        return None, None

    lat, lng = latlng_from_url(link)  # already a full URL
    if lat is not None:
        return lat, lng

    # 1) fast: follow the redirect without a browser
    try:
        final_url = requests.get(link, timeout=15, headers={"User-Agent": "Mozilla/5.0"}).url
        lat, lng = latlng_from_url(final_url)
        if lat is not None:
            return lat, lng
    except requests.RequestException:
        pass

    # 2) slow: g.page links only get coordinates after Google Maps' JS runs
    driver.get(link)
    for _ in range(30):
        lat, lng = latlng_from_url(driver.current_url)
        if lat is not None:
            return lat, lng
        time.sleep(0.5)
    return None, None


# ------------------------------------------------------------- the (i) popup ---

def open_quickview(driver, card):
    """Click the card's (i) button and wait until the popup shows THIS project."""
    name = card.get_attribute("data-project-name")
    button = card.find_element(By.CSS_SELECTOR, ".btn-card-quickview")
    driver.execute_script("arguments[0].click()", button)  # JS click: works even if off-screen
    time.sleep(OPEN_PAUSE)

    # The popup is one shared modal whose content is loaded by AJAX, so wait for
    # the title to match this card - otherwise we'd read the previous project.
    WebDriverWait(driver, 10).until(
        lambda d: d.find_element(By.CSS_SELECTOR, "#projectQuickViewModal .qv-info__title")
        .get_attribute("textContent").strip() == name
    )
    return driver.find_element(By.ID, "projectQuickViewModal")


def close_quickview(driver):
    """Click outside the popup to close it, and wait until it is fully gone."""
    modal = driver.find_element(By.ID, "projectQuickViewModal")
    try:
        if modal.is_displayed():
            # a real mouse click in the page's top-left corner = outside the popup
            click_out = ActionBuilder(driver)
            click_out.pointer_action.move_to_location(5, 5).click()
            click_out.perform()
            try:
                WebDriverWait(driver, 5).until(EC.invisibility_of_element(modal))
            except TimeoutException:
                # fallback: the popup's X button
                driver.execute_script("arguments[0].click()", modal.find_element(By.CSS_SELECTOR, ".btn-close"))
                WebDriverWait(driver, 5).until(EC.invisibility_of_element(modal))

        # Bootstrap removes the dark backdrop a moment after the popup closes;
        # clicking the next (i) before that can be ignored
        WebDriverWait(driver, 5).until(
            lambda d: not d.find_elements(By.CSS_SELECTOR, ".modal-backdrop")
        )
    except TimeoutException:
        print("  popup did not close")
    time.sleep(CLOSE_PAUSE)


def parse_quickview(modal):
    specs = {}
    for li in modal.find_elements(By.CSS_SELECTOR, ".qv-info__specs li"):
        label, _, value = li.get_attribute("textContent").partition(":")
        specs[label.strip()] = value.strip()

    try:
        address_p = modal.find_element(By.CSS_SELECTOR, ".qv-info__section p.caption.mb-2")
        # the <p> also contains a "Google Map" link; take only its own text
        address = address_p.get_attribute("textContent").replace("Google Map", "").strip()
    except NoSuchElementException:
        address = None

    try:
        map_link = modal.find_element(By.CSS_SELECTOR, "a.qv-info__map-link").get_attribute("href")
    except NoSuchElementException:
        map_link = None

    return {
        "start_price_baht": parse_price_baht(specs.get("ราคาเริ่มต้น")),
        "project_area_rai": parse_area_rai(specs.get("พื้นที่โครงการ")),
        "address": address,
        "map_link": map_link,
    }


def parse_card(driver, card):
    row = {
        "project_id": card.get_attribute("data-project-id"),
        "title": card.get_attribute("data-project-name"),
        "location": card.get_attribute("data-location-name"),
        "url": card.find_element(By.CSS_SELECTOR, "a.card-project__img-wrap").get_attribute("href"),
    }
    for attempt in range(2):  # the popup sometimes doesn't load on the first click
        try:
            modal = open_quickview(driver, card)
            row.update(parse_quickview(modal))
            break
        except TimeoutException:
            print(f"  popup timed out for {row['title']} (attempt {attempt + 1})")
        finally:
            # always click out, even after a timeout - a popup left open makes the
            # next card's (i) click CLOSE it instead of loading the next project
            close_quickview(driver)
    return row


# ------------------------------------------------------------------- main ---

def scrape():
    options = webdriver.ChromeOptions()
    if HEADLESS:
        options.add_argument("--headless=new")
    options.add_argument("--window-size=1400,1000")
    driver = webdriver.Chrome(options=options)
    try:
        driver.get(SAN_SIRI)
        project_grid = WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.ID, "projectGrid"))
        )
        cards = project_grid.find_elements(By.CSS_SELECTOR, ".card-project")[:LIMIT]
        print(f"Found {len(cards)} cards")

        rows = []
        for i, card in enumerate(cards):
            row = parse_card(driver, card)
            print(f"[{i + 1}/{len(cards)}] {row['title']}")
            rows.append(row)

        # done with the listing page, so the browser can now be used for map links
        print("Resolving Google Maps links...")
        for row in rows:
            row["latitude"], row["longitude"] = resolve_latlng(driver, row.get("map_link"))
    finally:
        driver.quit()

    columns = ["project_id", "title", "location", "start_price_baht", "project_area_rai",
               "address", "latitude", "longitude", "map_link", "url"]
    return pd.DataFrame(rows).reindex(columns=columns)


if __name__ == "__main__":
    df = scrape()
    print(df)
    # mode="w" (the default) replaces the old file each run; utf-8-sig so Excel shows Thai
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} rows to {OUTPUT_CSV}")
