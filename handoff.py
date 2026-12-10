"""Writes the file the Lean program reads: one record per time step, JSON Lines by default.

    {"step":412,"mode":"payload","voltage_mv":7385,"current_ma":905,"temp_dc":251,"ml_label":"normal"}

Uses TelemetryRecord from the project's schemas.py, so the fields and ranges are defined in
one place. Every record is validated before it is written, so a malformed record stops the run
here instead of reaching Lean. --format csv writes the older comma separated line instead.
"""
from pydantic import ValidationError

try:
    from schemas import TelemetryRecord
except ImportError:                      # fallback copy, only used if schemas.py is not next to this file
    from typing import Literal
    from pydantic import BaseModel, ConfigDict, Field

    class TelemetryRecord(BaseModel):
        model_config = ConfigDict(extra="forbid")
        step: int = Field(ge=0)
        mode: Literal["safe", "nominal", "payload", "eclipse"]
        voltage_mv: int = Field(ge=0, le=10_000)
        current_ma: int = Field(ge=0, le=5_000)
        temp_dc: int = Field(ge=-500, le=1_000)
        ml_label: Literal["normal", "anomalous"]

        def to_line(self) -> str:
            return (f"{self.step},{self.mode},{self.voltage_mv},"
                    f"{self.current_ma},{self.temp_dc},{self.ml_label}")


def make_record(row):
    """row needs t, mode, voltage_mv, current_ma, temp_dc, ml_label."""
    try:
        return TelemetryRecord(step=int(row["t"]), mode=str(row["mode"]),
                               voltage_mv=int(row["voltage_mv"]), current_ma=int(row["current_ma"]),
                               temp_dc=int(row["temp_dc"]), ml_label=str(row["ml_label"]))
    except ValidationError as e:
        raise ValueError(f"record for step {row['t']} failed validation: {e}") from e


def write_records(df, path, fmt="jsonl"):
    n = 0
    with open(path, "w") as f:
        for _, row in df.iterrows():
            rec = make_record(row)
            f.write((rec.model_dump_json() if fmt == "jsonl" else rec.to_line()) + "\n")
            n += 1
    return n
