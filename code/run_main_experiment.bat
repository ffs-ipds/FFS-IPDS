@echo off
rem Main experiment: 5 methods x 16 combinations x 135 instances x 2 shipping modes x 3 runs = 64,800 runs (hours).
rem To stop it, close this window. Started again, it goes on where it stopped.
cd /d "%~dp0"
if not exist ffs_ipds_run.exe call "%~dp0build.bat"
if not exist ffs_ipds_run.exe goto end
for %%r in (1 2 3) do for %%m in (NSGA2 Q80 R80 Q20 R20) do (
    echo run %%r of 3, %%m
    "%~dp0ffs_ipds_run.exe" --method %%m --combo all --runs 1 --first-run %%r --results results || goto failed
)
echo FINISHED
call "%~dp0make_excel.bat" results
goto end
:failed
echo STOPPED WITH AN ERROR, see the message above. Start this file again to go on.
:end
pause
