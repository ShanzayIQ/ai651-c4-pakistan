# Windows version of run_all.sh. From the repo root, env active, C4_DATA set:
#   powershell -ExecutionPolicy Bypass -File final\run_all.ps1 check
#   ... export | temp | rain | dist | unetq | compare | extra
# Logs: $env:C4_DATA\final_logs\<step>.log ; a failed run is reported and the next one starts.
param([string]$Step = "")
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not $env:C4_DATA) { Write-Host "set C4_DATA first"; exit 1 }
$LogDir = Join-Path $env:C4_DATA "final_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Dev = if ($env:DEVICE) { $env:DEVICE } else { "auto" }

function Run([string]$Name, [string[]]$Cmd) {
    $log = Join-Path $LogDir "$Name.log"
    $line = "===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  python $($Cmd -join ' ')"
    Write-Host $line
    Add-Content -Path $log -Value $line
    & python @Cmd *>> $log
    if ($LASTEXITCODE -eq 0) { Write-Host "done: $($Cmd -join ' ')" }
    else { Write-Host "FAILED: $($Cmd -join ' ')  (see $log)" }
}

switch ($Step) {
  "check" {
    & python final\env_check.py *>&1 | Tee-Object -FilePath (Join-Path $LogDir "env_check.log")
    Run "tests" @("-m", "pytest", "-q", "final\tests", "src\c4\tests")
    Run "smoke" @("final\train_gnn.py", "--variable", "temperature", "--inputs", "aifs+ifs", "--epochs", "1", "--limit", "64", "--device", $Dev)
    Run "smoke" @("final\train_gnn.py", "--variable", "rain", "--epochs", "1", "--limit", "64", "--device", $Dev)
    Run "smoke" @("final\train_gnn.py", "--variable", "rain", "--head", "quantile", "--epochs", "1", "--limit", "64", "--device", $Dev)
  }
  "export" {
    Run "export" @("final\export_existing.py", "--variable", "temperature")
    Run "export" @("final\export_existing.py", "--variable", "rain")
  }
  "temp" {
    foreach ($s in 0, 1, 2) {
      Run "temp" @("final\train_gnn.py", "--variable", "temperature", "--inputs", "aifs+ifs", "--seed", "$s", "--device", $Dev)
      Run "temp" @("final\train_gnn.py", "--variable", "temperature", "--seed", "$s", "--device", $Dev)
    }
  }
  "rain" {
    foreach ($s in 0, 1, 2) { Run "rain" @("final\train_gnn.py", "--variable", "rain", "--seed", "$s", "--device", $Dev) }
    Run "rain" @("final\train_gnn.py", "--variable", "rain", "--loss", "mse", "--weighting", "none", "--device", $Dev)
  }
  "dist" {
    foreach ($s in 0, 1, 2) { Run "dist" @("final\train_gnn.py", "--variable", "rain", "--head", "quantile", "--seed", "$s", "--device", $Dev) }
  }
  "compare" {
    Run "compare" @("final\compare.py", "--variable", "temperature")
    Run "compare" @("final\compare.py", "--variable", "rain", "--obs", "era5")
    Run "compare" @("final\compare.py", "--variable", "rain", "--obs", "imerg")
  }
  "hiersmoke" {
    Run "hier" @("-m", "pytest", "-q", "final\tests")
    Run "hier" @("final\train_gnn.py", "--arch", "hier", "--variable", "temperature", "--inputs", "aifs+ifs", "--epochs", "1", "--limit", "64", "--device", $Dev)
  }
  "hiertemp" {
    foreach ($s in 0, 1, 2) {
      Run "hiertemp" @("final\train_gnn.py", "--arch", "hier", "--variable", "temperature", "--inputs", "aifs+ifs", "--seed", "$s", "--device", $Dev)
      Run "hiertemp" @("final\train_gnn.py", "--arch", "hier", "--variable", "temperature", "--seed", "$s", "--device", $Dev)
    }
  }
  "hierrain" {
    foreach ($s in 0, 1, 2) { Run "hierrain" @("final\train_gnn.py", "--arch", "hier", "--variable", "rain", "--seed", "$s", "--device", $Dev) }
    Run "hierrain" @("final\train_gnn.py", "--arch", "hier", "--variable", "rain", "--head", "quantile", "--device", $Dev)
  }
  "extra" {
    Run "extra" @("final\train_gnn.py", "--variable", "temperature", "--inputs", "aifs+ifs", "--k", "16", "--device", $Dev)
    Run "extra" @("final\train_gnn.py", "--variable", "rain", "--k", "16", "--device", $Dev)
  }
  "unetq" {
    Run "unetq" @("final\train_gnn.py", "--arch", "unet", "--variable", "rain", "--head", "quantile", "--epochs", "1", "--limit", "64", "--device", $Dev)
    foreach ($s in 0, 1, 2) { Run "unetq" @("final\train_gnn.py", "--arch", "unet", "--variable", "rain", "--head", "quantile", "--seed", "$s", "--device", $Dev) }
  }
  default { Write-Host "usage: final\run_all.ps1 {check|export|temp|rain|dist|hiersmoke|hiertemp|hierrain|unetq|compare|extra}"; exit 1 }
}
