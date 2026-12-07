"""Pydantic models for the Python side of the pipeline.

Pydantic checks STRUCTURE at runtime, one object at a time: right fields, right types,
values in range. It does not decide whether the spacecraft is safe. That is the job of
the Lean safety layer, whose rules are proven for every possible state.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Mode = Literal["safe", "nominal", "payload", "eclipse"]
Label = Literal["normal", "anomalous"]


class DetectorOutput(BaseModel):
    """What the anomaly detector (LSTM or Isolation Forest) reports for one time step."""
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=0)
    score: float = Field(ge=0)       # smoothed prediction error
    threshold: float = Field(ge=0)   # dynamic threshold for this window
    label: Label

    @model_validator(mode="after")
    def label_matches_score(self):
        expected = "anomalous" if self.score > self.threshold else "normal"
        if self.label != expected:
            raise ValueError(f"label {self.label!r} does not match score vs threshold")
        return self


class TelemetryRecord(BaseModel):
    """One time step sent to Lean: spacecraft state plus the ML label."""
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=0)
    mode: Mode
    voltage_mv: int = Field(ge=0, le=10_000)   # two-cell Li-ion pack tops out near 8400 mV
    current_ma: int = Field(ge=0, le=5_000)
    temp_dc: int = Field(ge=-500, le=1_000)    # tenths of a degree C (-50.0 to 100.0)
    ml_label: Label

    def to_line(self) -> str:
        """Serialize in the exact format Lean's parseLine expects."""
        return (f"{self.step},{self.mode},{self.voltage_mv},"
                f"{self.current_ma},{self.temp_dc},{self.ml_label}")


class FinalDecision(BaseModel):
    """Lean's answer for one time step, read back from stdout."""
    step: int = Field(ge=0)
    ml_label: Label
    final_label: Label

    @property
    def overridden(self) -> bool:
        return self.ml_label != self.final_label


if __name__ == "__main__":
    from pydantic import ValidationError

    rec = TelemetryRecord(step=413, mode="payload", voltage_mv=7150,
                          current_ma=960, temp_dc=254, ml_label="normal")
    print(rec.to_line())

    for bad in [dict(step=1, mode="cruise", voltage_mv=7000, current_ma=1, temp_dc=0, ml_label="normal"),
                dict(step=2, mode="safe", voltage_mv=-5, current_ma=1, temp_dc=0, ml_label="normal")]:
        try:
            TelemetryRecord(**bad)
        except ValidationError as e:
            print("rejected:", e.errors()[0]["msg"])
