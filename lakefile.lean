import Lake
open Lake DSL

package spacecraft

@[default_target]
lean_exe safety where
  root := `SafetyLayer
