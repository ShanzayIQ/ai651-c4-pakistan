@echo off
rem U-Net experiments, run one after another (about 1.5-2 hours in total).
rem Run from a Miniforge Prompt with the c4 environment active:
rem     conda activate c4
rem     model\run_unet_batch.bat
rem Progress goes to the screen; everything is also kept in %C4_DATA%\unet_batch_log.txt.
rem Every run adds a row to results\model\unet_runs.csv.

cd /d "%~dp0.."
set LOG=%C4_DATA%\unet_batch_log.txt
echo U-Net batch started %date% %time% > "%LOG%"

rem 1-3: rescore the three runs already trained (x5, x20, x50), adding validation scores
call :run --load
call :run --load --heavy-weight 19
call :run --load --heavy-weight 49

rem 4: weight that grows with the rain amount (1 + rain / 10 mm)
call :run --weighting amount

rem 5: the same with the IFS forecast as a second input
call :run --weighting amount --inputs aifs+ifs

rem 6: plain squared-error loss, no heavy-rain weighting: the smoothing comparison
call :run --loss mse --heavy-weight 0

echo.
echo ALL DONE. Results: results\model\unet_runs.csv   Log: %LOG%
echo U-Net batch finished %date% %time% >> "%LOG%"
goto :eof

:run
echo.
echo ===== python model/scripts/02_unet.py %* --skip-baselines =====
echo ===== %* ===== >> "%LOG%"
python model/scripts/02_unet.py %* --skip-baselines >> "%LOG%" 2>&1
if errorlevel 1 (
    echo FAILED: %*   see %LOG%
    echo FAILED: %* >> "%LOG%"
) else (
    echo done: %*
)
goto :eof
