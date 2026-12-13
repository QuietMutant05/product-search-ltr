import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def catalog() -> pd.DataFrame:
    rows = [
        ("oak dining table", "Kitchen & Dining Tables", "Furniture / Kitchen & Dining / Tables", "solid oak table seats six", "color : natural"),
        ("glass coffee table", "Coffee & Cocktail Tables", "Furniture / Living Room / Coffee Tables", "tempered glass top", "color : clear"),
        ("velvet accent chair", "Accent Chairs", "Furniture / Living Room / Chairs", "soft velvet upholstery", "color : green"),
        ("leather office chair", "Office Chairs", "Furniture / Office / Chairs", "ergonomic swivel chair", "color : black"),
        ("king platform bed", "Beds", "Furniture / Bedroom / Beds", "low profile wooden bed frame", "color : walnut"),
        ("queen upholstered bed", "Beds", "Furniture / Bedroom / Beds", "linen headboard bed", "color : grey"),
        ("round wall mirror", "Wall & Accent Mirrors", "Decor / Mirrors", "brass framed mirror", "color : gold"),
        ("outdoor fire pit", "Outdoor Fireplaces", "Outdoor / Heating", "steel wood burning fire pit", "color : black"),
    ] * 3
    df = pd.DataFrame(rows, columns=["product_name", "product_class", "hierarchy", "product_description", "features_text"])
    df["product_id"] = range(len(df))
    df["product_features"] = ""
    df["average_rating"] = 4.0
    df["review_count"] = 10
    return df
