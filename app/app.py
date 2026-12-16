"""Gradio demo: estimate the monthly cold rent (baseRent) of a flat.

Run locally:   python app/app.py
In Colab:      from app.app import build_app; build_app().launch(share=True)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from src import predict  # noqa: E402


def build_app(model=None):
    model = model or predict.load_model("xgboost")
    ch = predict.load_defaults()

    def update_districts(state):
        opts = ch["districts"].get(state, [])
        return gr.Dropdown(choices=opts, value=opts[0] if opts else None)

    def update_hoods(state, district):
        opts = ch["neighbourhoods"].get(f"{state}|{district}", [])
        return gr.Dropdown(choices=opts, value=opts[0] if opts else None)

    def estimate(state, district, hood, space, rooms, year, floor, n_floors, condition, interior, flat_type,
                 heating, balcony, lift, garden, kitchen, cellar, new_build):
        d = ch["neighbourhood_defaults"].get(f"{state}|{district}|{hood}", {})
        listing = {
            "regio1": state, "geo_krs": district, "regio3": hood, "geo_plz": d.get("geo_plz"),
            "livingSpace": space, "noRooms": rooms,
            "yearConstructed": year or None, "floor": floor, "numberOfFloors": n_floors or None,
            "condition": condition or None, "interiorQual": interior or None,
            "typeOfFlat": flat_type or None, "heatingType": heating or None,
            "balcony": float(balcony), "lift": float(lift), "garden": float(garden),
            "hasKitchen": float(kitchen), "cellar": float(cellar), "newlyConst": float(new_build),
            "pricetrend": d.get("pricetrend"), "telekomUploadSpeed": d.get("telekomUploadSpeed"),
            "picturecount": ch["picturecount"],
        }
        rent = predict.predict_rent(model, listing)
        return f"**Estimated cold rent: €{rent:,.0f} / month**  (≈ €{rent / space:,.1f} per m²)\n\n" \
               "_Typical error of the model is about ±€76 (MAE); treat this as an estimate, not a valuation._"

    with gr.Blocks(title="German rent estimator") as demo:
        gr.Markdown("# German apartment rent estimator\nXGBoost model trained on ~266k ImmoScout24 listings (2018–2020).")
        with gr.Row():
            state = gr.Dropdown(ch["states"], value="Berlin", label="State")
            district = gr.Dropdown(ch["districts"]["Berlin"], value="Berlin", label="District")
            hood = gr.Dropdown(ch["neighbourhoods"]["Berlin|Berlin"], value=ch["neighbourhoods"]["Berlin|Berlin"][0],
                               label="Neighbourhood")
        with gr.Row():
            space = gr.Number(value=65, label="Living space (m²)", minimum=10, maximum=300)
            rooms = gr.Number(value=2, label="Rooms", minimum=1, maximum=10)
            year = gr.Number(value=1990, label="Year built (0 = unknown)", precision=0)
        with gr.Row():
            floor = gr.Number(value=2, label="Floor", precision=0)
            n_floors = gr.Number(value=5, label="Floors in building (0 = unknown)", precision=0)
        with gr.Row():
            condition = gr.Dropdown(ch["condition"], value="well_kept", label="Condition")
            interior = gr.Dropdown(ch["interiorQual"], value="normal", label="Interior quality")
            flat_type = gr.Dropdown(ch["typeOfFlat"], value="apartment", label="Type of flat")
            heating = gr.Dropdown(ch["heatingType"], value="central_heating", label="Heating")
        with gr.Row():
            balcony, lift, garden = gr.Checkbox(label="Balcony"), gr.Checkbox(label="Lift"), gr.Checkbox(label="Garden")
            kitchen, cellar, new_build = gr.Checkbox(label="Fitted kitchen"), gr.Checkbox(label="Cellar"), gr.Checkbox(label="New build")
        out = gr.Markdown()
        gr.Button("Estimate rent", variant="primary").click(
            estimate, [state, district, hood, space, rooms, year, floor, n_floors, condition, interior, flat_type, heating,
                       balcony, lift, garden, kitchen, cellar, new_build], out)
        state.change(update_districts, state, district)
        district.change(update_hoods, [state, district], hood)
    return demo


if __name__ == "__main__":
    build_app().launch()
