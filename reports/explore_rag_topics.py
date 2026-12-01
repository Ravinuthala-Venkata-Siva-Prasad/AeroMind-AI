
import pandas as pd
import re

DATA_PATH = "data/processed/maintenance_nlp/maintnet_nlp_processed.csv"

df = pd.read_csv(DATA_PATH)

# Search both problem descriptions and corrective actions.
df["search_text"] = (
    df["problem_text"].fillna("").astype(str)
    + " "
    + df["action_text"].fillna("").astype(str)
).str.upper()

topics = {
    "Oil system and oil leaks":
        r"\bOIL\b.{0,35}\b(LEAK|LEAKING|SEEP|SEEPING|RETURN LINE|PRESSURE)\b"
        r"|\b(LEAK|LEAKING|SEEP|SEEPING)\b.{0,35}\bOIL\b",

    "Fuel system":
        r"\bFUEL\b|\bFUEL SERVO\b|\bFUEL PRESSURE\b|\bFUEL LINE\b",

    "Engine overtemperature":
        r"\bOVER[\s-]*TEMP(?:ERATURE)?\b"
        r"|\bOVERHEAT(?:ED|ING)?\b"
        r"|\bHIGH[\s-]*TEMP(?:ERATURE)?\b"
        r"|\b503\s*F\b",

    "Spark plugs and ignition":
        r"\bSPARK PLUGS?\b|\bFOULED\b|\bMAGNETO\b|\bIGNITION\b",

    "Cylinder and compression":
        r"\bCOMPRESSION\b|\bCYL(?:INDER)?\b|\bPISTON\b|\bVALVE\b",

    "Engine roughness and vibration":
        r"\bROUGH\b|\bVIBRAT(?:ION|ES|ING)\b|\bSHAK(?:E|ING)\b",

    "Hydraulic system":
        r"\bHYDRAULIC\b|\bHYDRAULICS\b",

    "Landing gear and brakes":
        r"\bLANDING GEAR\b|\bBRAKE(?:S)?\b|\bDOWN LOCK\b",

    "Electrical system":
        r"\bELECTRICAL\b|\bBATTERY\b|\bALTERNATOR\b|\bGENERATOR\b",

    "Exhaust system":
        r"\bEXHAUST\b|\bMUFFLER\b",

    "Oil pressure":
        r"\bOIL PRESS(?:URE)?\b",

    "Cooling system":
        r"\bCOOLING\b|\bRADIATOR\b|\bCOOLANT\b",

    "Propeller":
        r"\bPROPELLER\b|\bPROP GOVERNOR\b",

    "Flight controls":
        r"\bAILERON\b|\bRUDDER\b|\bELEVATOR\b|\bFLIGHT CONTROL\b",
}

print(f"Total records: {len(df)}")
print("=" * 80)

for topic, pattern in topics.items():

    mask = df["search_text"].str.contains(
        pattern,
        regex=True,
        na=False
    )

    matches = df.loc[mask]

    print(f"\n{topic}: {len(matches)} candidate records")
    print("-" * 80)

    for _, row in matches.head(8).iterrows():
        print(f"Record ID: {row['record_id']}")
        print(f"Problem: {row['problem_text']}")
        print(f"Action: {row['action_text']}")
        print()
