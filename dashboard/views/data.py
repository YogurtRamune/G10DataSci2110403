"""The joined district table, downloadable."""
import streamlit as st

import shared as sh

S = sh.scope()
st.title("District table")
st.caption("Every district-level figure the dashboard uses, for the districts selected in the sidebar.")

cols = ["district_en", "thai_name", "population", "tax_rank", "tax_index", "tax_total", "tax_per_capita",
        "n_stops", "stops_per_10k", "n_routes", "n_cameras", "detections", "detections_per_camera",
        "top_livery", "n_projects", "median_price_m", "latitude", "longitude"]
table = S.D[cols].sort_values("district_en")
st.dataframe(table, hide_index=True, width="stretch", height=560, column_config={
    "district_en": "District", "thai_name": "เขต",
    "population": st.column_config.NumberColumn("Population", format="localized"),
    "tax_rank": "Tax rank", "tax_index": "Tax index",
    "tax_total": st.column_config.NumberColumn("Tax total (฿)", format="localized"),
    "tax_per_capita": st.column_config.NumberColumn("Tax / resident (฿)", format="localized"),
    "n_stops": "Bus stops", "stops_per_10k": st.column_config.NumberColumn("Stops / 10k", format="%.1f"),
    "n_routes": "Routes", "n_cameras": "Cameras", "detections": "Vehicles seen",
    "detections_per_camera": st.column_config.NumberColumn("Vehicles / camera", format="%.0f"),
    "top_livery": "Top bus livery", "n_projects": "Sansiri projects",
    "median_price_m": st.column_config.NumberColumn("Median price (M฿)", format="%.2f"),
})
st.download_button("Download district table (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                   file_name="bangkok_districts.csv", mime="text/csv")
