-- Spacecraft safety layer: state model, verified classifier, theorems, CSV parser, stdin/stdout program.
-- Check every proof with `lean SafetyLayer.lean`; run it with `lean --run SafetyLayer.lean`.

inductive Mode
  | safe | nominal | payload | eclipse
  deriving DecidableEq, Repr

inductive Label
  | normal | anomalous
  deriving DecidableEq, Repr

structure State where
  mode    : Mode
  voltage : Nat    -- millivolts
  current : Nat    -- milliamps
  temp    : Int    -- tenths of a degree C
  mlLabel : Label

def minVoltage : Mode → Nat
  | .safe    => 6400
  | .eclipse => 6800
  | .nominal => 7000
  | .payload => 7200

def classify (s : State) : Label :=
  if s.mlLabel = .anomalous then .anomalous
  else if s.voltage < minVoltage s.mode
    then .anomalous
  else .normal

-- 1. Low voltage for the current mode is never classified as normal.
theorem low_voltage_flagged (s : State)
    (h : s.voltage < minVoltage s.mode) :
    classify s = .anomalous := by
  simp [classify, h]

-- 2. The safety layer is never less cautious than the ML model.
theorem keeps_ml_alarm (s : State)
    (h : s.mlLabel = .anomalous) :
    classify s = .anomalous := by
  simp [classify, h]

-- 3. Every state gets exactly one label.
theorem one_label (s : State) :
    (classify s = .normal ∧ classify s ≠ .anomalous) ∨
    (classify s = .anomalous ∧ classify s ≠ .normal) := by
  cases classify s <;> simp

-- Specification (Prop) and the two-direction correctness theorem.
def SafeState (s : State) : Prop :=
  s.mlLabel = .normal ∧ minVoltage s.mode ≤ s.voltage

theorem classify_correct (s : State) :
    classify s = .normal ↔ SafeState s := by
  unfold classify SafeState
  cases h : s.mlLabel <;> simp

-- Removes every whitespace character (spaces, tabs, the newline from getLine).
-- Our fields never contain spaces, so this is safe. Newer Lean versions dropped
-- the old string trim function, so we use our own.
def clean (s : String) : String :=
  s.foldl (fun acc c => if c.isWhitespace then acc else acc.push c) ""

-- Parsing one line: "step,mode,voltage_mV,current_mA,temp_dC,mlLabel"
def parseMode : String → Except String Mode
  | "safe"    => .ok .safe
  | "nominal" => .ok .nominal
  | "payload" => .ok .payload
  | "eclipse" => .ok .eclipse
  | m         => .error s!"unknown mode: {m}"

def parseLabel : String → Except String Label
  | "normal"    => .ok .normal
  | "anomalous" => .ok .anomalous
  | l           => .error s!"unknown label: {l}"

def parseNat (f : String) : Except String Nat :=
  match (clean f).toNat? with
  | some n => .ok n
  | none   => .error s!"bad number: {f}"

def parseInt (f : String) : Except String Int :=
  match (clean f).toInt? with
  | some n => .ok n
  | none   => .error s!"bad number: {f}"

def parseLine (line : String) : Except String State :=
  match (clean line).splitOn "," with
  | [_step, m, v, c, t, l] => do
      let mode ← parseMode (clean m)
      let voltage ← parseNat v
      let current ← parseNat c
      let temp ← parseInt t
      let mlLabel ← parseLabel (clean l)
      return { mode, voltage, current, temp, mlLabel }
  | _ => .error "wrong number of fields"

def finalLabel (line : String) : Label :=
  match parseLine line with
  | .ok s    => classify s
  | .error _ => .anomalous   -- fail closed

def labelToString : Label → String
  | .normal    => "normal"
  | .anomalous => "anomalous"

-- Reads lines on stdin, writes one label per line on stdout.
partial def loop (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  stdout.putStrLn (labelToString (finalLabel line))
  stdout.flush
  loop stdin stdout

def main : IO Unit := do
  loop (← IO.getStdin) (← IO.getStdout)

-- Quick checks against the walkthrough slide (expect normal, anomalous, normal, anomalous).
#eval finalLabel "412,payload,7385,905,251,normal"
#eval finalLabel "413,payload,7150,960,254,normal"
#eval finalLabel "414,safe,7150,300,240,normal"
#eval finalLabel "garbage line"
