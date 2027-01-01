@echo off
rem Example: 6 of the 64,800 runs of the main experiment (less than a minute), then their Excel files. Expected values: README.md
cd /d "%~dp0"
if not exist ffs_ipds_run.exe call "%~dp0build.bat"
if not exist ffs_ipds_run.exe goto end
for %%m in (NSGA2 Q80) do "%~dp0ffs_ipds_run.exe" --method %%m --combo DJS-CCVA-SDR-CR1 --mode order --instances 0,67,134 --runs 1 --results results_example
call "%~dp0make_excel.bat" results_example
:end
pause
