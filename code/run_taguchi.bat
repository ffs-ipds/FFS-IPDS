@echo off
rem Taguchi L9 design for N, G and the mutation probability: 9 settings x 2 methods x 27 calibration instances
rem x 2 shipping modes x 3 runs = 2,916 runs (minutes). Started again, it goes on where it stopped.
cd /d "%~dp0"
if not exist ffs_ipds_run.exe call "%~dp0build.bat"
if not exist ffs_ipds_run.exe goto end
call :setting 1  50 300 0.1 || goto failed
call :setting 2  50 400 0.2 || goto failed
call :setting 3  50 500 0.3 || goto failed
call :setting 4 100 300 0.2 || goto failed
call :setting 5 100 400 0.3 || goto failed
call :setting 6 100 500 0.1 || goto failed
call :setting 7 150 300 0.3 || goto failed
call :setting 8 150 400 0.1 || goto failed
call :setting 9 150 500 0.2 || goto failed
echo FINISHED
call "%~dp0make_excel.bat" results_taguchi
goto end
:failed
echo STOPPED WITH AN ERROR, see the message above. Start this file again to go on.
:end
pause
exit /b

:setting
for %%m in (NSGA2 Q20) do (
    "%~dp0ffs_ipds_run.exe" --method %%m --name t%1_%%m --combo ECBS-CCVA-SDR-CR2 --set calibration --N %2 --G %3 --p-mut %4 --results results_taguchi || exit /b 1
)
exit /b 0
