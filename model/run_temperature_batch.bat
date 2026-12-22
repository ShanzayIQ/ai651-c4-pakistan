@echo off
rem Temperature (daily maximum) experiments, run one after another (about 1.5-2 hours).
rem Needs temperature_aligned_complete_cases.nc in %C4_DATA%\shared\
rem Run from a Miniforge Prompt with the c4 environment active:
rem     conda activate c4
rem     model\run_temperature_batch.bat
rem Progress goes to the screen; everything is also kept in %C4_DATA%\temperature_batch_log.txt.
rem Every U-Net run adds a row to results\model\temp_unet_runs.csv.

cd /d "%~dp0.."
set LOG=%C4_DATA%\temperature_batch_log.txt
echo Temperature batch started %date% %time% > "%LOG%"

rem 1: baselines (additive bias correction, quantile mapping) beside raw AIFS and IFS
call :run model/scripts/01_baselines.py --variable temperature

rem 2: U-Net, squared error (the proposal's setting)
call :run model/scripts/02_unet.py --variable temperature --skip-baselines

rem 3: the same with the IFS forecast as a second input
call :run model/scripts/02_unet.py --variable temperature --inputs aifs+ifs --skip-baselines

rem 4-5: two more seeds of the proposal's setting, to see the run-to-run spread
call :run model/scripts/02_unet.py --variable temperature --seed 1 --skip-baselines
call :run model/scripts/02_unet.py --variable temperature --seed 2 --skip-baselines

echo.
echo ALL DONE. Results: results\model\temp_*   Log: %LOG%
echo Temperature batch finished %date% %time% >> "%LOG%"
goto :eof

:run
echo.
echo ===== python %* =====
echo ===== %* ===== >> "%LOG%"
python %* >> "%LOG%" 2>&1
if errorlevel 1 (
    echo FAILED: %*   see %LOG%
    echo FAILED: %* >> "%LOG%"
) else (
    echo done: %*
)
goto :eof
